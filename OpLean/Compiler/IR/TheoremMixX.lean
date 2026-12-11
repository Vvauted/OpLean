/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.TheoremMix
public import OpLean.High.CrossStruct

/-!
# The compositional compiler theorem with the structured cross-barrier check
(`OpLean.Compiler.IR.TheoremMixX`)

The in-flight theorems need race freedom over flight intervals (`DrfInflightAlongLockstep`), the
proviso of the workgroup link. `GKernel.inflightCheck` discharges it with `crossOk` (a fixpoint
over the compiled CFG). `GKernel.inflightCheckX` accepts, instead, the structured check
`GKernel.xStructOk` of the kernel body (`OpLean.High.CrossStruct`), which is linear in the body
and, for the elaborated tile programs, a theorem (`OpLean.Tile.GateCross`).

* `inflight_of_lockTraceCertX`: the generic in-flight theorem from a lock-step trace certificate
  under `inflightCheckX` (the certificate's structured trace feeds `drfInflight_of_xStruct`).
* `inflightFt_emitted_anyLaunch_of_lockTraceCertX`, `inflightFtRun_emitted_anyLaunch_existsX`,
  `inflightSound_of_lockTraceCertX`: the emitted-program forms.
* **`HKernel.compile_sound_mixX`**: `HKernel.compile_sound_mix` for the phase race gate with
  `inflightCheckX` (`GatesMixX`).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU OpLean.High

/-- `GKernel.inflightCheck` with the cross-barrier proviso discharged by `crossOk` **or** the
structured check `xStructOk`. -/
def GKernel.inflightCheckX (k : GKernel) (NW W : Nat) : Bool :=
  decide (0 < NW) && (compileKernel k).ctrlPure &&
    k.body.checkAll instrCtrlPure (fun _ => true) &&
    progInflightWf (compileKernel k) &&
    (decide (NW = 1) || (wgpOk (compileKernel k) && (crossOk (compileKernel k) || k.xStructOk))) &&
    k.launchOk NW W

/-- The facts certified by `GKernel.inflightCheckX`. -/
structure GKernel.InflightFactsX (k : GKernel) (NW W : Nat) : Prop where
  nwPos : 0 < NW
  ctrlPure : (compileKernel k).ctrlPure = true
  bodyCtrlPure : k.body.checkAll instrCtrlPure (fun _ => true) = true
  wf : progInflightWf (compileKernel k) = true
  multi : NW = 1 ∨ (wgpOk (compileKernel k) = true ∧
    (crossOk (compileKernel k) = true ∨ k.xStructOk = true))
  launch : k.wavefrontSize = W ∧ NW * W = k.abi.reqdWorkgroupSize.1 ∧
    k.abi.reqdWorkgroupSize.2 = (1, 1)

theorem GKernel.inflightCheckX_sound {k : GKernel} {NW W : Nat}
    (h : k.inflightCheckX NW W = true) : k.InflightFactsX NW W := by
  unfold GKernel.inflightCheckX GKernel.launchOk at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hNW, hC⟩, hP⟩, hW⟩, hX⟩, hL⟩ := h
  exact ⟨hNW, hC, hP, hW, hX, hL⟩

theorem GKernel.inflightCheckX_of_inflightCheck {k : GKernel} {NW W : Nat}
    (h : k.inflightCheck NW W = true) : k.inflightCheckX NW W = true := by
  unfold GKernel.inflightCheck at h
  unfold GKernel.inflightCheckX
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h ⊢
  obtain ⟨⟨⟨⟨⟨hNW, hC⟩, hP⟩, hW⟩, hX⟩, hL⟩ := h
  refine ⟨⟨⟨⟨⟨hNW, hC⟩, hP⟩, hW⟩, ?_⟩, hL⟩
  rcases hX with h1 | ⟨h2, h3⟩
  · exact Or.inl h1
  · exact Or.inr ⟨h2, Or.inl h3⟩

/-- Assemble `GKernel.inflightCheckX` for several waves from `wgpOk` and `xStructOk`. -/
theorem GKernel.inflightCheckX_of {k : GKernel} {NW W : Nat} (hNW : 0 < NW)
    (hC : (compileKernel k).ctrlPure = true)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true)
    (hW : progInflightWf (compileKernel k) = true) (hG : wgpOk (compileKernel k) = true)
    (hX : k.xStructOk = true) (hL : k.launchOk NW W = true) :
    k.inflightCheckX NW W = true := by
  unfold GKernel.inflightCheckX
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq]
  exact ⟨⟨⟨⟨⟨hNW, hC⟩, hP⟩, hW⟩, Or.inr ⟨hG, Or.inr hX⟩⟩, hL⟩

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-- **Generic in-flight theorem (compiled CFG) under `inflightCheckX`.** -/
theorem inflight_of_lockTraceCertX {NW : Nat} {k : GKernel} (hI : k.inflightCheckX NW 32 = true)
    (hSafe : CfgSafe (compileKernel k).toSbCfg) {st₀ : BvWorkgroupState NW 32}
    (hU : CtrlUniform st₀) {P : BvWorkgroupState NW 32 → Prop} (hL : LockTraceCert k st₀ P) :
    ∀ stF, InflightRun (compileKernel k) st₀ stF → P stF := by
  intro stF hRun
  have F := GKernel.inflightCheckX_sound hI
  obtain ⟨σ, hW, hEq⟩ := inflightWorkgroupLink NW 32 _ F.nwPos F.ctrlPure hSafe F.wf _ stF hU hRun
  obtain ⟨hDσ, hQ⟩ := walkCert_of_lockTraceCert F.nwPos F.bodyCtrlPure hU hL σ hW
  have hDI : DrfInflightAlongLockstep (compileKernel k).arch σ st₀ := by
    rcases F.multi with rfl | ⟨_, hX | hX⟩
    · exact drfInflight_one _ _ _
    · exact crossOk_drfInflight hX F.ctrlPure F.nwPos hW hDσ
    · obtain ⟨tr, hT, -, -⟩ := hL
      exact drfInflight_of_xStruct F.nwPos k hT F.bodyCtrlPure hU hX hW hDσ
  rw [hEq hDI]
  exact hQ

/-- **Any-launch `LockTraceCert` theorem on `vk.emitted` under `inflightCheckX` (arbitrary
`ldsInit`).** -/
theorem inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCertX {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheckX NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) P) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
        wgX wgY wgZ stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  intro stLaunch stF hL hRun
  have F := GKernel.inflightCheckX_sound hI
  obtain ⟨stF₀, hRun₀, hHbmEq, hLdsEq⟩ :=
    vk.emitted_defTransfer_of_defUseOk hDU F.wf hL hRun
  have hU : CtrlUniform
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) :=
    ctrlUniform_abiInit _ _ _ _ _ _ _ _
  have hP₀ := inflight_of_lockTraceCertX hI vk.compiled_cfgSafe hU hC stF₀ hRun₀
  exact ⟨stF₀, hHbmEq, hLdsEq, hP₀⟩

/-- **Any-launch `LockTraceCert` theorem on `vk.emitted` under `inflightCheckX`.** -/
theorem inflightFt_emitted_anyLaunch_of_lockTraceCertX {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheckX NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) P) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbm kernarg wgX wgY wgZ stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  intro stLaunch stF hL hRun
  have hC' : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm (fun _ => 0#32) kernarg wgX wgY wgZ) P := by
    simpa using hC
  have hL' : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm (fun _ => 0#32)
      kernarg wgX wgY wgZ stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hL
  exact inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCertX vk hI hDU hbm (fun _ => 0#32)
    kernarg wgX wgY wgZ hC' hL' hRun

/-- **Existence of a complete in-flight run of `vk.emitted` under `inflightCheckX`.** -/
theorem inflightFtRun_emitted_anyLaunch_existsX {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheckX NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) P)
    {stLaunch : BvWorkgroupState NW 32}
    (hL : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
      wgX wgY wgZ stLaunch) :
    ∃ stF,
      InflightFtRun vk.emitted stLaunch stF ∧
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  have F := GKernel.inflightCheckX_sound hI
  have hU : CtrlUniform
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) :=
    ctrlUniform_abiInit _ _ _ _ _ _ _ _
  obtain ⟨σ, hW⟩ := lockWalk_of_lockTraceCert F.bodyCtrlPure hU hC
  have hCfg₀ := cfgAsyncRun_of_lockWalk F.nwPos hW
  obtain ⟨cert, hCert⟩ := progDefUseOk_exists_cert hDU
  obtain ⟨stF, hEmitRun, _, _⟩ :=
    inflightFtRun_emitted_anyLaunch_of_cfgAsyncRun vk hCert F.wf hL hCfg₀
  exact ⟨stF, hEmitRun,
    inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCertX vk hI hDU hbm ldsInit kernarg
      wgX wgY wgZ hC hL hEmitRun⟩

end OpLean.High

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- **Decidable gates** of the compositional theorem with the phase race gate and
`inflightCheckX` (structured cross-barrier check accepted). -/
def GatesMixX (hk : HKernel) (NW : Nat) : Prop :=
  MixKernelOk hk NW = true ∧ progDefUseOk (compileKernel (lowerHKernel hk)) = true ∧
    phaseRaceCheck hk NW = true ∧ (lowerHKernel hk).inflightCheckX NW 32 = true

variable [OpLean.Lang.HwFp]

/-- `InflightSound` from a race certificate of the lowered kernel, under `inflightCheckX`. -/
theorem inflightSound_of_lockTraceCertX (hk : HKernel) (NW : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk)
    (hI : vk.kernel.inflightCheckX NW 32 = true) (hDU : vk.defUseOk = true) (L : KLaunch)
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
      inflightFt_emitted_anyLaunch_of_lockTraceCertX vk hI hDU L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCert hLaunch hRun
    rw [hHbmEq]
    exact hPS _ hP
  · obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_existsX vk hI hDU L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCertLds hLds
    exact ⟨stF, hRunEx⟩

/-- **The compositional compiler theorem of the IR, phase race gate, structured cross-barrier
check** (multi-wave). -/
theorem _root_.OpLean.High.HKernel.compile_sound_mixX (hk : HKernel) (n : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk) (hG : GatesMixX hk (n + 2))
    (L : KLaunch) (hL : LaunchOkMix hk (n + 2) L) (stLaunch : BvWorkgroupState (n + 2) 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound (n + 2) vk noteBytes stLaunch (Spec hk (n + 2) L) := by
  obtain ⟨hK, hDU0, hP, hI0⟩ := hG
  obtain ⟨hka, hS, hBd, hSep, hSB⟩ := hL
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.1 hS
  have hDU : vk.defUseOk = true := by
    show progDefUseOk (compileKernel vk.kernel) = true
    rw [hVk]; exact hDU0
  have hB : sOkOf hk (n + 2) = true →
      4 * (L.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32 := fun h => by
    simp only [sOkOf, Bool.and_eq_true] at h
    exact hBd h.2
  have hWP := lowerHKernel_mix_bvWgGStmtWP hk n hK L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY
    L.wgZ hB t ht
  have hI : vk.kernel.inflightCheckX (n + 2) 32 = true := by rw [hVk]; exact hI0
  have hCert := lockTraceCert_of_phases hk n hK hP L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY
    L.wgZ ⟨hBd, hSep, hSB⟩ t ht hWP
  exact inflightSound_of_lockTraceCertX hk (n + 2) vk noteBytes hVk hI hDU L _ _
    (fun bv hm => ⟨t, ht, hm.hbm_eq⟩) hCert stLaunch hLaunch

end OpLean.Compiler.IR
