/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.LockstepKernel
public import OpLean.Compiler.IR.Theorem

/-!
# Multi-wave compiler theorem through the ONE lock-step simulation (`OpLean.Compiler.IR.TheoremWg`)

`HKernel.compile_sound_wg`: the end-to-end statement (`InflightSound` w.r.t. the reference
interpreter, `IR.Spec`) for multi-wave kernels, where the semantic part is the compositional
lock-step theorem (`lowerHKernel_mix_bvWgGStmtWP`, one relation `TMatchesBv`, scalar and matrix
leaves mixed freely) and only the race-freedom certificate is still taken from one of the existing
class-specific race checks (`RaceClass`, the transitional fallback A5). The certificate is
transported to the lock-step trace by determinism of `GTrace` (`LockTraceCert.transfer`), so the
class checks are used ONLY for race freedom, never for the semantics.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false
set_option linter.unusedSectionVars false

variable [OpLean.Lang.HwFp]

/-- Any race certificate of a lowered kernel transfers to every other postcondition established
by a `BvWgGStmtWP` derivation (the lock-step trace is unique). -/
theorem LockTraceCert.transfer {NW W : Nat} (hNW : 0 < NW) {k : GKernel}
    {st : BvWorkgroupState NW W} {P Q : BvWorkgroupState NW W → Prop}
    (hC : LockTraceCert k st P) (hW : BvWgGStmtWP k.body st Q) : LockTraceCert k st Q := by
  obtain ⟨tr, hT, hD, _⟩ := hC
  obtain ⟨tr', hT', hQ⟩ := bvWgGStmtWP_gtrace hW
  obtain rfl := GTrace.det hNW hT hT'
  exact ⟨tr, hT, hD, hQ⟩

/-- Transitional race classes (A5 fallback): the existing class-specific race checks. -/
def RaceClass (hk : HKernel) (NW : Nat) : Prop :=
  hk.laneAsyncCheck NW = true ∨
  (wgMatFragment hk.body = true ∧ (hk.inflightCheck NW = true ∨ hk.asyncCheckG NW = true))

/-- **Decidable gates** of the multi-wave theorem: well-formedness of the (possibly mixed) program
(`MixKernelOk`), def-use and in-flight checks of the compiled code, and a race class. -/
def GatesWg (hk : HKernel) (NW : Nat) : Prop :=
  MixKernelOk hk NW = true ∧ progDefUseOk (compileKernel (lowerHKernel hk)) = true ∧
    (lowerHKernel hk).inflightCheck NW 32 = true ∧ RaceClass hk NW

section Defs


/-- Launch preconditions of the multi-wave theorem. -/
def LaunchOkWg (hk : HKernel) (NW : Nat) (L : KLaunch) : Prop :=
  HKernelKernargMatches hk L.ptrs L.u32s L.kernarg ∧
  (hk.body.run hk NW (initOf hk NW L)).isSome = true ∧
  (sOkOf hk NW = true ∨ hk.laneAsyncCheck NW = true →
    4 * (L.wgX * (NW * 32) + NW * 32) < 2 ^ 32) ∧
  (hk.laneAsyncCheck NW = true → LaneWindowsSeparated hk NW L.ptrs L.wgX) ∧
  (wgMatFragment hk.body = true → HStoreBoundsOk NW hk.body.storeSites L.u32s L.wgX L.wgY)

end Defs

section Sound


/-- `InflightSound` from a race certificate of the lowered kernel. -/
theorem inflightSound_of_lockTraceCert (hk : HKernel) (NW : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk)
    (hI : vk.kernel.inflightCheck NW 32 = true) (hDU : vk.defUseOk = true) (L : KLaunch)
    (P : BvWorkgroupState NW 32 → Prop) (Sp : (BitVec 64 → BitVec 32) → Prop)
    (hPS : ∀ bv, P bv → Sp bv.hbm)
    (hCert0 : LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)) P)
    (stLaunch : BvWorkgroupState NW 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound NW vk noteBytes stLaunch Sp := by
  have habi : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk
    rw [hVk]; rfl
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)) P := by
    rw [habi, hVk]; exact hCert0
  have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi L.hbm (fun _ => 0#32)
      L.kernarg (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch
  have hCertLds : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)) P := by
    simpa using hCert
  refine ⟨fun stF hRun => ?_, ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  · obtain ⟨stF₀, hHbmEq, _, hP⟩ :=
      inflightFt_emitted_anyLaunch_of_lockTraceCert vk hI hDU L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCert hLaunch hRun
    rw [hHbmEq]
    exact hPS _ hP
  · obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_exists vk hI hDU L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCertLds hLds
    exact ⟨stF, hRunEx⟩

/-- **Multi-wave compiler theorem through the unified lock-step simulation.** Semantics: ONE
relation, ONE induction over `HStmt` (mixed scalar / matrix programs); race freedom: a class
certificate (`RaceClass`) transported to the lock-step trace. -/
theorem _root_.OpLean.High.HKernel.compile_sound_wg (hk : HKernel) (n : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk) (hG : GatesWg hk (n + 2))
    (L : KLaunch) (hL : LaunchOkWg hk (n + 2) L) (stLaunch : BvWorkgroupState (n + 2) 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound (n + 2) vk noteBytes stLaunch (Spec hk (n + 2) L) := by
  obtain ⟨hK, hDU0, hI0, hR⟩ := hG
  obtain ⟨hka, hS, hBd, hSep, hSB⟩ := hL
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.1 hS
  have hDU : vk.defUseOk = true := by
    show progDefUseOk (compileKernel vk.kernel) = true
    rw [hVk]; exact hDU0
  have hI : vk.kernel.inflightCheck (n + 2) 32 = true := by rw [hVk]; exact hI0
  have hB : sOkOf hk (n + 2) = true →
      4 * (L.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32 := fun h => hBd (Or.inl h)
  have hWP := lowerHKernel_mix_bvWgGStmtWP hk n hK L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY
    L.wgZ hB t ht
  have hCert : LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun bv => TMatchesBv hk (n + 2) t bv) := by
    rcases hR with hC | ⟨hfr, hM⟩
    · exact lockTraceCert_of_scalar_wp hC L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ
        (hBd (Or.inr hC)) (hSep hC) hWP
    · have ht' := ht
      rw [run_eq_wgEval hk n hk.body hfr, Option.map_eq_some_iff] at ht'
      obtain ⟨m, hm, _⟩ := ht'
      have hE := wgEval_sound hk (n + 2) _ _ _ hm
      rcases hM with hIc | hA
      · exact LockTraceCert.transfer (by omega) (lockTraceCert_of_asyncCheck
          (HKernel.cfgAsyncCheck_sound (HKernel.inflightCheck_sound hIc).1).1
          L.ptrs L.u32s L.wgX L.wgY (hSB hfr) L.kernarg hka L.hbm L.wgZ hE) hWP
      · exact LockTraceCert.transfer (by omega) (lockTraceCert_of_asyncCheckG hA L.ptrs L.u32s L.wgX L.wgY
          (hSB hfr) L.kernarg hka
          L.hbm L.wgZ hE) hWP
  exact inflightSound_of_lockTraceCert hk (n + 2) vk noteBytes hVk hI hDU L _ _
    (fun bv hm => ⟨t, ht, hm.hbm_eq⟩) hCert stLaunch hLaunch

end Sound

end OpLean.Compiler.IR
