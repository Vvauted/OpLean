/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.GateCfg
public import OpLean.Tile.GateCross
public import OpLean.Compiler.IR.TheoremMixX

/-!
# The typed tile compiler: universal gates are not evaluated (`OpLean.Tile.GateTyped`)

`Prog.compileT` is the tile compiler in which every gate that is now a *theorem* about elaborated
programs is no longer evaluated: it type-checks the program (`Prog.typeCheck`), checks the syntactic
fragment (`MixFrag`, at least one buffer), elaborates, and evaluates only the **residual gates**
(`ResidualGates`):

* `checkSyncAuto` (scoreboard proof of the synchronised body),
* `progDefUseOk` (def-use certificate of the compiled program),
* `phaseRaceCheck` (same-epoch race freedom of the IR body),
* `wgpOk` (WGP-mode coherence side condition of the compiled CFG; linear-time `wgpTailCheck` first),
* `gfx11EmitCheck` (hazard fixing + encoding of the emitted program).

Gates proved universally and therefore skipped: `MixKernelOk` (`mixKernelOk_of_elab`), layout / ABI /
realisability / CDNA3 (`GateStruct`), `progInflightWf`, compiled and body control purity, `launchOk`
(`GateCfg`), the launch condition `LaunchOkMix` (`launchOkMix_of_elab`), and the cross-barrier
in-flight gate `crossOk`: it is replaced by the structured check `xStructOk`, a theorem for every
elaborated kernel (`xStructOk_of_elab`, `OpLean.Tile.GateCross`: the waits `insertAutoSync`
inserts retire every in-flight memory operation before each barrier), consumed by
`HKernel.compile_sound_mixX` (`inflightCheckX`).

**`Prog.compileT_sound`** (`compile_sound_typed`): for every program with `p.compileT = some vk` —
no separate typing hypothesis — the per-workgroup end-to-end theorem of `Prog.compile_sound` holds.
`Prog.compileT_isSome_of`: completeness relative to the residual gates.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- The gates still evaluated per program by the typed compiler (besides `checkSyncAuto`).
`crossOk` is not among them (`xStructOk_of_elab`). -/
def ResidualGates (hk : HKernel) (NW : Nat) : Bool :=
  progDefUseOk (compileKernel (lowerHKernel hk)) && phaseRaceCheck hk NW &&
    wgpOk (compileKernel (lowerHKernel hk)) &&
    gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel hk)))

/-- Decidable front-end conditions of the typed compiler. -/
def FrontOk (p : Prog) : Prop := p.typeCheck = true ∧ MixFrag p ∧ p.bufs ≠ []

instance (p : Prog) : Decidable (FrontOk p) := by unfold FrontOk; infer_instance

/-- **The typed tile compiler**: universal gates are not evaluated. -/
def Prog.compileT (p : Prog) : Option VerifiedKernel :=
  if hF : FrontOk p then
    match he : p.elab with
    | none => none
    | some hk =>
        match hS : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body with
        | none => none
        | some pst =>
            if hR : ResidualGates hk p.waves = true then
              have hW : WellTyped p := (Prog.typeCheck_iff p).1 hF.1
              have hG : gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel hk))) = true := by
                simp only [ResidualGates, Bool.and_eq_true] at hR; exact hR.2
              some (compileToVerifiedKernel hk pst hS (checkLayoutSafe_of_elab he hW hF.2.1)
                (checkAbiValid_of_elab he hF.2.1 hF.2.2) (checkRealizable_of_elab he hW hF.2.1) True trivial
                hG (cdna3KernelEmitCheck_of_elab he))
            else none
  else none

theorem Prog.compileT_inv {p : Prog} {vk : VerifiedKernel} (h : p.compileT = some vk) :
    FrontOk p ∧ ∃ hk, p.elab = some hk ∧ vk.kernel = lowerHKernel hk ∧ ResidualGates hk p.waves = true := by
  unfold Prog.compileT at h
  split at h
  · rename_i hF
    split at h
    · cases h
    · rename_i hk he
      split at h
      · cases h
      · split at h
        · rename_i hR
          cases h
          exact ⟨hF, hk, he, rfl, hR⟩
        · cases h
  · cases h

/-- **Completeness relative to the residual gates.** -/
theorem Prog.compileT_isSome_of {p : Prog} {hk : HKernel} (hF : FrontOk p) (he : p.elab = some hk)
    (hS : (checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body).isSome = true)
    (hR : ResidualGates hk p.waves = true) : p.compileT.isSome = true := by
  obtain ⟨pst, hpst⟩ := Option.isSome_iff_exists.1 hS
  unfold Prog.compileT
  rw [dif_pos hF]
  split
  · rename_i h; rw [he] at h; cases h
  · rename_i hk' he'
    rw [he] at he'; cases he'
    split
    · rename_i h; rw [h] at hpst; cases hpst
    · rw [dif_pos hR]; rfl

section Sound

variable [HwFp]

/-- **The in-flight check with the structured cross-barrier proviso, from `wgpOk` alone**: every
other conjunct of `inflightCheckX` is a theorem for elaborated kernels. -/
theorem inflightCheckX_of_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) (hW : WellTyped p)
    (hF : MixFrag p) (hWg : wgpOk (compileKernel (lowerHKernel hk)) = true) :
    (lowerHKernel hk).inflightCheckX p.waves 32 = true := by
  obtain ⟨hwf, hcp, hbp⟩ := inflightStruct_of_elab he hW hF
  have hNW : 0 < p.waves := by
    obtain ⟨c, bd, hc, -, -⟩ := elab_inv he; have := (mkCtx_ok hc).waves; omega
  exact GKernel.inflightCheckX_of hNW hcp hbp hwf hWg (xStructOk_of_elab he) (launchOk_of_elab he)

/-- The machine gates of the compositional theorem for a program accepted by the typed compiler:
`MixKernelOk` universally, the race gate from `phaseRaceCheck` and the in-flight check
`inflightCheckX` assembled from its universal conjuncts (including the cross-barrier proviso,
`xStructOk_of_elab`) and the residual `wgpOk`. -/
theorem gatesMix_of_compileT {p : Prog} {vk : VerifiedKernel} (h : p.compileT = some vk) :
    ∃ hk, p.elab = some hk ∧ vk.kernel = lowerHKernel hk ∧ GatesMixX hk p.waves := by
  obtain ⟨hF, hk, he, hvk, hR⟩ := Prog.compileT_inv h
  have hW : WellTyped p := (Prog.typeCheck_iff p).1 hF.1
  simp only [ResidualGates, Bool.and_eq_true] at hR
  obtain ⟨⟨⟨hD, hP⟩, hWg⟩, -⟩ := hR
  exact ⟨hk, he, hvk, mixKernelOk_of_elab he hW hF.2.1, hD, hP,
    inflightCheckX_of_elab he hW hF.2.1 hWg⟩

/-- **End-to-end theorem of the typed compiler (per workgroup)** — `compile_sound_typed`: no
typing hypothesis (the compiler type-checks), the universal gates are theorems. -/
theorem Prog.compileT_sound (p : Prog) (vk : VerifiedKernel) (hc : p.compileT = some vk)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch p (collectLins p) L sz K.hbm K.ptrs K.u32s) (hka : TileKernarg p K)
    (hbx : K.wgX < p.gridX.eval L.P) (hby : K.wgY < p.gridY.eval L.P)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState p.waves 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound p.waves vk noteBytes stLaunch (TileOut p L K) := by
  obtain ⟨hF, -⟩ := Prog.compileT_inv hc
  have hW : WellTyped p := (Prog.typeCheck_iff p).1 hF.1
  obtain ⟨hk, he, hvk, hG⟩ := gatesMix_of_compileT hc
  have hLo := launchOkMix_of_elab p hk he hW L hL sz K hI hka hbx hby
  obtain ⟨st, t, hst, ht, hout, hfr, -⟩ :=
    elab_correct p hk he hW L hL K.wgX K.wgY hbx hby sz K.hbm K.ptrs K.u32s hI K.wgZ
  have hPost : ∀ h, OpLean.Compiler.IR.Spec hk p.waves K h → TileOut p L K h := by
    rintro h ⟨t', ht', rfl⟩
    have : t' = t := Option.some.inj (ht'.symm.trans ht)
    subst this
    exact ⟨st, hst, hout, hfr⟩
  obtain ⟨c, bd, hcx, -, -⟩ := elab_inv he
  obtain ⟨n, hn⟩ : ∃ n, p.waves = n + 2 := ⟨p.waves - 2, by have := (mkCtx_ok hcx).waves; omega⟩
  revert stLaunch hPost hG hLo
  rw [hn]
  intro stLaunch hLaunch hG hLo hPost
  exact InflightSound.mono hPost
    (HKernel.compile_sound_mixX hk n vk noteBytes hvk hG K hLo stLaunch hLaunch)

end Sound

end OpLean.TileLang
