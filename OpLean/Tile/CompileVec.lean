/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabVecCorrect

/-!
# The tile compiler for vector-row programs and its end-to-end theorem (`OpLean.Tile.CompileVec`)

* `Prog.compileV`: vector-row elaboration (`Prog.elabV`), lowering and the verified binary bundle,
  with every gate checked inside (`semGates`, `CertGates`, `checkSyncAuto`, and the structural
  facts `VKernelFacts`: no matrix store sites, no `storeTile`, a workgroup of at most `2^30`
  lanes).
* `Prog.compileV_sound`: every complete free-running in-flight run of the emitted binary at a block
  of the grid writes exactly the block's output of the tile semantics (`TileOut`) and nothing else
  (`HKernel.compile_sound_mix` composed with `elabV_correct`; the launch conditions of the machine
  theorem are discharged).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- Structural facts of a vector-row kernel checked by the compiler: no matrix store sites, no
`storeTile` (so the lane-window separation of the scalar store class is vacuous), and the
workgroup's 32-bit lane byte offsets do not wrap. -/
def VKernelFacts (hk : HKernel) (NW : Nat) : Prop :=
  hk.body.storeSites = [] ∧ hk.body.storeTileTids = [] ∧ 4 * (NW * 32) < 2 ^ 32

instance (hk : HKernel) (NW : Nat) : Decidable (VKernelFacts hk NW) := by
  unfold VKernelFacts; infer_instance

/-- **The tile compiler for vector-row programs.** -/
def Prog.compileV (p : Prog) : Option VerifiedKernel :=
  if p.front = true then
    match p.elabV with
    | none => none
    | some hk =>
        match hS : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body with
        | none => none
        | some pst =>
            if hG : semGates hk p.waves = true ∧ CertGates hk ∧ VKernelFacts hk p.waves then
              some (compileToVerifiedKernel hk pst hS hG.2.1.1 hG.2.1.2.1 hG.2.1.2.2.1 True trivial
                hG.2.1.2.2.2.1 hG.2.1.2.2.2.2)
            else none
  else none

/-- A compiled program is well-typed and fits `gfx1100`. -/
theorem Prog.compileV_front {p : Prog} {vk : VerifiedKernel} (h : p.compileV = some vk) :
    WellTyped p ∧ Fits gfx1100 p := by
  unfold Prog.compileV at h
  split at h
  · rename_i hf; exact (Prog.front_iff p).1 hf
  · cases h

theorem Prog.compileV_inv {p : Prog} {vk : VerifiedKernel} (h : p.compileV = some vk) :
    ∃ hk, p.elabV = some hk ∧ vk.kernel = lowerHKernel hk ∧ GatesMix hk p.waves ∧ CertGates hk ∧
      VKernelFacts hk p.waves := by
  unfold Prog.compileV at h
  split at h
  · split at h
    · cases h
    · rename_i hk he
      split at h
      · cases h
      · split at h
        · rename_i hG
          cases h
          exact ⟨hk, he, rfl, gatesMix_of_semGates hG.1, hG.2.1, hG.2.2⟩
        · cases h
  · cases h

theorem Prog.compileV_isSome_of {p : Prog} {hk : HKernel} (hf : p.front = true) (he : p.elabV = some hk)
    (hS : (checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body).isSome = true)
    (hG : semGates hk p.waves = true) (hC : CertGates hk) (hF : VKernelFacts hk p.waves) :
    p.compileV.isSome = true := by
  obtain ⟨pst, hpst⟩ := Option.isSome_iff_exists.1 hS
  unfold Prog.compileV
  simp only [hf, ↓reduceIte, he]
  split
  · rename_i h; rw [h] at hpst; cases hpst
  · rw [dif_pos ⟨hG, hC, hF⟩]; rfl

theorem kernargV_of_tile {p : Prog} {hk : HKernel} {K : KLaunch} (he : p.elabV = some hk)
    (h : TileKernargR p K) : HKernelKernargMatches hk K.ptrs K.u32s K.kernarg := by
  obtain ⟨-, bd, -, rfl⟩ := elabV_inv he
  have hl : (vKernel p p.«body».rScalars bd).tensors.length = p.bufs.length := by simp [vKernel]
  have hu : (vKernel p p.«body».rScalars bd).u32Params.length =
      (collectLins p).length + p.«body».rScalars := by simp [vKernel]
  exact ⟨fun idx hi => h.1 idx (hl ▸ hi), fun j hj => by rw [hl]; exact h.2 j (hu ▸ hj)⟩

/-! ## The end-to-end theorem -/

section Sound

variable [HwFp]

/-- The launch conditions of the machine theorem hold for elaborated well-typed vector-row
programs. -/
theorem launchOkMixV_of_elab (p : Prog) (hk : HKernel) (he : p.elabV = some hk) (hW : WellTyped p)
    (hF : VKernelFacts hk p.waves)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch p (collectLins p) L sz K.hbm K.ptrs K.u32s) (hRL : RowLaunch p L sz)
    (hka : TileKernargR p K) (hbx : K.wgX < p.gridX.eval L.P) (hby : K.wgY < p.gridY.eval L.P) :
    LaunchOkMix hk p.waves K := by
  obtain ⟨_, t, _, ht, -⟩ :=
    elabV_correct p hk he hW L hL K.wgX K.wgY hbx hby sz K.hbm K.ptrs K.u32s hI hRL K.wgZ
  obtain ⟨hok, bd, hbd, rfl⟩ := elabV_inv he
  have hO := vOk_spec hok
  obtain ⟨hSites, hTids, h32⟩ := hF
  have hx0 : K.wgX = 0 := by rw [hO.gridX, eval_const] at hbx; omega
  refine ⟨kernargV_of_tile he hka, by rw [initOf, ht]; rfl, fun _ => ?_, ?_, ?_⟩
  · rw [hx0]; omega
  · intro t₁ t₂ _ _ _ hmem
    rw [hTids] at hmem
    exact absurd hmem List.not_mem_nil
  · rw [hSites]; exact hsb_nil

/-- **End-to-end theorem of the tile compiler for vector-row programs (per workgroup).** -/
theorem Prog.compileV_sound (p : Prog) (vk : VerifiedKernel) (hc : p.compileV = some vk)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch p (collectLins p) L sz K.hbm K.ptrs K.u32s) (hRL : RowLaunch p L sz)
    (hka : TileKernargR p K)
    (hbx : K.wgX < p.gridX.eval L.P) (hby : K.wgY < p.gridY.eval L.P)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState p.waves 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound p.waves vk noteBytes stLaunch (TileOut p L K) := by
  have hW := (Prog.compileV_front hc).1
  obtain ⟨hk, he, hvk, hG, -, hF⟩ := Prog.compileV_inv hc
  have hLo := launchOkMixV_of_elab p hk he hW hF L hL sz K hI hRL hka hbx hby
  obtain ⟨st, t, hst, ht, hout, hfr, -⟩ :=
    elabV_correct p hk he hW L hL K.wgX K.wgY hbx hby sz K.hbm K.ptrs K.u32s hI hRL K.wgZ
  have hPost : ∀ h, OpLean.Compiler.IR.Spec hk p.waves K h → TileOut p L K h := by
    rintro h ⟨t', ht', rfl⟩
    have : t' = t := Option.some.inj (ht'.symm.trans ht)
    subst this
    exact ⟨st, hst, hout, hfr⟩
  obtain ⟨hok, -, -, -⟩ := elabV_inv he
  obtain ⟨n, hn⟩ : ∃ n, p.waves = n + 2 := ⟨p.waves - 2, by have := (vOk_spec hok).nw; omega⟩
  revert stLaunch hPost hG hLo
  rw [hn]
  intro stLaunch hLaunch hG hLo hPost
  exact InflightSound.mono hPost
    (HKernel.compile_sound_mix hk n vk noteBytes hvk hG K hLo stLaunch hLaunch)

end Sound

end OpLean.TileLang
