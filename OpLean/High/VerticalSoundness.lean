/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.ElfCoSound
public import OpLean.AMDGPU.EncodeCheck
public import OpLean.High.Refinement
public import OpLean.High.MatrixRefinement
public import OpLean.Lang.BarrierReduction
public import OpLean.High.MultiWaveMatrixRefinement
public import OpLean.High.BarrierBridge
public import OpLean.High.Examples
public import OpLean.Lang.VerifiedEncoded

/-!
# End-to-End Vertical Soundness: `StrongIR → GKernel → EncodeSound → ELF64 .co` (`OpLean.High.VerticalSoundness`)

Closes the final vertical TCB seam from structured high-level `OpLean.High.HKernel` algorithms all
the way to the emitted AMDHSA ELF64 `.co` code-object bytes (`assembleAmdgpuCoBytes`):

1. **Decidable whole-program `EncodeSound` checkers & soundness** (`checkProgramEncodeBool`,
   `checkProgramEncodeBool_sound`, now in `OpLean.AMDGPU.EncodeCheck`): bridges a `Cdna3Program` to pure
   2-pass lowering (`encodeProgramRdna3Verified` / `encodeProgramCdna3Verified`) and stream-level
   round-trip decoding (`decodeRdna3Stream` / `decodeCdna3Stream`).
2. **ELF64 `.co` + `.kd` + `abiInitBvWaveState` / `abiInitBvWorkgroupState` hardware ABI alignment**
   (`verifiedKernel_elfCo_sound`, `abiInitBvWaveState_aligns_descriptor`,
   `abiInitBvWorkgroupState_aligns_descriptor`): links `packKernelDescriptor` unpacked fields
   (`rsrc1`, `rsrc2`, `kernelProps`, `ldsBytes ≤ 65536`, `scratchBytes = 0`, `kernargBytes`,
   `kdDelta`) directly to initial machine registers and kernarg setup.
3. **Unified top-to-bottom vertical theorems** (`strongIR_wave_to_elfCo_sound`,
   `strongIR_wg_to_elfCo_sound`, `strongIR_matrix_to_elfCo_sound`) plus zero-`sorry`, zero-`native_decide`
   instantiations across both RDNA3 (`gfx1100`) and CDNA3 (`gfx942`) flagship kernels.

**Which program is certified.** The binary that `emit-co` / `emit-high-co` write is
`vk.emitted = gfx11EmitStage vk.compiledOptimized` (gfx11 hazard waits, gfx1100 user-SGPR prologue,
padded `USER_SGPR_COUNT`). Its certificate is `VerticalElfCoCertEmitted`
(`verifiedKernel_elfCo_sound_emitted`, for every `VerifiedKernel`), and the end-to-end theorems for
it are the `strongIR_*_to_elfCo_emitted_sound` family. `VerticalElfCoCert` (`vk.compiled`) and
`VerticalElfCoCertOptimized` (`vk.compiledOptimized`) certify *intermediate* programs that are not
written to disk: on gfx1100 their descriptors say `USER_SGPR_COUNT = 2`, which violates the
hardware's `UserSGPRInit16Bug` requirement, and they lack the hazard waits, so they are not
launchable gfx1100 binaries as such.
-/

@[expose] public section

namespace OpLean.High

open OpLean.AMDGPU
open OpLean.Lang
open OpLean.High.Examples

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 2. ELF64 `.kd` Descriptor ↔ `abiInitBvWaveState` / `abiInitBvWorkgroupState` Alignment
-- ===========================================================================

/-- Unpacked ELF `.rodata` (`amdhsa_kernel_descriptor_t`) hardware configuration fields match the
abstract `GAbiConfig` and initial BitVec machine state invariant (`abiInitBvWaveState`). -/
def AbiInitDescriptorAligned (prog : Cdna3Program) (desc : UnpackedKernelDescriptor)
    (lay : ElfCoLayout) : Prop :=
  desc.ldsBytes = prog.ldsBytes ∧
  desc.scratchBytes = 0 ∧
  desc.kernargBytes = prog.abi.kernargBytes ∧
  desc.kdDelta = lay.kdDelta ∧
  0 ≤ desc.kdDelta ∧ desc.kdDelta < 2 ^ 63 ∧
  decodeKernelPropsKernarg desc.kernelProps = true ∧
  decodeKernelPropsWave32 desc.kernelProps =
    (prog.arch == "gfx1100" && prog.wavefrontSize == 32) ∧
  decodeRsrc2UserSgprs desc.rsrc2 = 2 + prog.userSgprPad ∧
  decodeRsrc2WgIdX desc.rsrc2 = prog.abi.enableWgIdX ∧
  decodeRsrc2WgIdY desc.rsrc2 = prog.abi.enableWgIdY ∧
  decodeRsrc2WgIdZ desc.rsrc2 = prog.abi.enableWgIdZ ∧
  decodeRsrc2WiMode desc.rsrc2 = prog.abi.vgprWorkitemIdMode ∧
  (prog.arch = "gfx1100" →
    decodeRsrc1Rdna3VgprGranule desc.rsrc1 =
      (if prog.vgprCount == 0 then 0
       else (prog.vgprCount - 1) / rdna3VgprEncodingGranule prog.wavefrontSize)) ∧
  -- FP MODE / `MEM_ORDERED` / `WGP_MODE` bits: see `Rdna3Rsrc1ModeOk` for the semantic assumption
  -- each one discharges (RNE + preserved denormals → f32 model; `MEM_ORDERED` → FIFO vm/vs
  -- retirement; `WGP_MODE` → `wgpTailCheck`).
  (prog.arch = "gfx1100" → Rdna3Rsrc1ModeOk desc.rsrc1)

omit [OpLean.Lang.HwFp] in
/-- Initial `abiInitBvWaveState` matches all hardware register/kernarg preconditions encoded in the
unpacked AMDHSA `.kd` descriptor (`s[0:1]` kernarg ptr base, `wgIdX/Y/Z` SGPRs, lane-ID VGPR `v0`). -/
theorem abiInitBvWaveState_aligns_descriptor {W : Nat} (prog : Cdna3Program)
    (desc : UnpackedKernelDescriptor) (lay : ElfCoLayout)
    (hAlign : AbiInitDescriptorAligned prog desc lay) (hpad : prog.userSgprPad = 0)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32)
    (wgX wgY wgZ : BitVec 32) :
    let st₀ := abiInitBvWaveState W prog.abi hbm kernarg wgX wgY wgZ
    st₀.hbm = hbm ∧
    st₀.kernarg = kernarg ∧
    (decodeKernelPropsKernarg desc.kernelProps = true ∧ decodeRsrc2UserSgprs desc.rsrc2 = 2 ∧
      st₀.sgprs 0 = 0#32 ∧ st₀.sgprs 1 = 0#32) ∧
    (decodeRsrc2WgIdX desc.rsrc2 = true → st₀.sgprs 2 = wgX) ∧
    (decodeRsrc2WgIdX desc.rsrc2 = true → decodeRsrc2WgIdY desc.rsrc2 = true → st₀.sgprs 3 = wgY) ∧
    (∀ l : Fin W, st₀.vgprs l 0 = BitVec.ofNat 32 l.val) := by
  rcases hAlign with ⟨_, _, _, _, _, _, hKpKa, _, hU2, hWx, hWy, _⟩
  rw [hpad] at hU2
  refine ⟨rfl, rfl, ⟨hKpKa, hU2, rfl, rfl⟩, ?_, ?_, ?_⟩
  · intro hDx
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    simp [abiInitBvWaveState, hEx]
  · intro hDx hDy
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    have hEy : prog.abi.enableWgIdY = true := by rw [← hWy, hDy]
    simp [abiInitBvWaveState, hEx, hEy]
  · intro l; rfl

omit [OpLean.Lang.HwFp] in
theorem abiInitBvWorkgroupState_aligns_descriptor {NW W : Nat} (prog : Cdna3Program)
    (desc : UnpackedKernelDescriptor) (lay : ElfCoLayout)
    (hAlign : AbiInitDescriptorAligned prog desc lay) (hpad : prog.userSgprPad = 0)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32)
    (wgX wgY wgZ : BitVec 32) :
    let st₀ := abiInitBvWorkgroupState NW W prog.abi hbm kernarg wgX wgY wgZ
    st₀.hbm = hbm ∧
    st₀.kernarg = kernarg ∧
    (decodeKernelPropsKernarg desc.kernelProps = true ∧ decodeRsrc2UserSgprs desc.rsrc2 = 2) ∧
    (∀ w : Fin NW,
      (st₀.waves w).sgprs 0 = 0#32 ∧ (st₀.waves w).sgprs 1 = 0#32 ∧
      (decodeRsrc2WgIdX desc.rsrc2 = true → (st₀.waves w).sgprs 2 = wgX) ∧
      (decodeRsrc2WgIdX desc.rsrc2 = true → decodeRsrc2WgIdY desc.rsrc2 = true → (st₀.waves w).sgprs 3 = wgY) ∧
      (∀ l : Fin W, (st₀.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * W + l.val))) := by
  rcases hAlign with ⟨_, _, _, _, _, _, hKpKa, _, hU2, hWx, hWy, _⟩
  rw [hpad] at hU2
  refine ⟨rfl, rfl, ⟨hKpKa, hU2⟩, fun w => ⟨rfl, rfl, ?_, ?_, ?_⟩⟩
  · intro hDx
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    simp [abiInitBvWorkgroupState, abiInitBvWaveState, hEx]
  · intro hDx hDy
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    have hEy : prog.abi.enableWgIdY = true := by rw [← hWy, hDy]
    simp [abiInitBvWorkgroupState, abiInitBvWaveState, hEx, hEy]
  · intro l; rfl

omit [OpLean.Lang.HwFp] in
/-- **Padded-descriptor ABI alignment (`UserSGPRInit16Bug`).** For any program (in particular
the emitted `vk.emitted`, whose `userSgprPad` is `14 - #ids` on gfx1100 wave32), the hardware
launch state `abiLaunchBvWaveState` has the kernarg pointer SGPRs `s[0:1]` and the workgroup ids at
exactly the SGPRs the descriptor's `USER_SGPR_COUNT` places them in: `s[USER_SGPR_COUNT]` (x) and
`s[USER_SGPR_COUNT + 1]` (y). -/
theorem abiLaunchBvWaveState_aligns_descriptor {W : Nat} (prog : Cdna3Program)
    (desc : UnpackedKernelDescriptor) (lay : ElfCoLayout)
    (hAlign : AbiInitDescriptorAligned prog desc lay)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32)
    (wgX wgY wgZ : BitVec 32) :
    let st₀ := abiLaunchBvWaveState prog.userSgprPad W prog.abi hbm kernarg wgX wgY wgZ
    st₀.hbm = hbm ∧
    st₀.kernarg = kernarg ∧
    (decodeKernelPropsKernarg desc.kernelProps = true ∧
      decodeRsrc2UserSgprs desc.rsrc2 = 2 + prog.userSgprPad ∧
      st₀.sgprs 0 = 0#32 ∧ st₀.sgprs 1 = 0#32) ∧
    (decodeRsrc2WgIdX desc.rsrc2 = true → st₀.sgprs (decodeRsrc2UserSgprs desc.rsrc2) = wgX) ∧
    (decodeRsrc2WgIdX desc.rsrc2 = true → decodeRsrc2WgIdY desc.rsrc2 = true →
      st₀.sgprs (decodeRsrc2UserSgprs desc.rsrc2 + 1) = wgY) ∧
    (∀ l : Fin W, st₀.vgprs l 0 = BitVec.ofNat 32 l.val) := by
  rcases hAlign with ⟨_, _, _, _, _, _, hKpKa, _, hU2, hWx, hWy, _⟩
  refine ⟨rfl, rfl, ⟨hKpKa, hU2, rfl, rfl⟩, ?_, ?_, ?_⟩
  · intro hDx
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    rw [hU2]
    simp [abiLaunchBvWaveState, hEx]
    all_goals (intro h; omega)
  · intro hDx hDy
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    have hEy : prog.abi.enableWgIdY = true := by rw [← hWy, hDy]
    rw [hU2]
    simp [abiLaunchBvWaveState, hEx, hEy]
    omega
  · intro l; rfl

-- ===========================================================================
-- 3. Unified `VerifiedKernel → EncodeSound → ElfDescriptorSound → ELF64 .co` Certificate
-- ===========================================================================

/-- Complete machine-checked certificate connecting a `Cdna3Program` (`vk.compiled`,
`vk.compiledOptimized` or the emitted `vk.emitted`) to the ELF64 `.co` bytes (`coBytes`) the
assembler produces for it and its extracted `.text` & `.rodata` (`.kd`) hardware sections. It does
not contain the gfx1100-specific launch requirements; see `VerticalElfCoCertEmitted`. -/
structure VerticalElfCoCertFor (prog : Cdna3Program) (noteBytes : ByteArray) : Type where
  textBytes : ByteArray
  blockOffsets : List (String × Nat)
  coBytes : ByteArray
  layout : ElfCoLayout
  desc : UnpackedKernelDescriptor
  elfLinkEq : (coBytes, layout) = assembleAmdgpuCoBytes prog noteBytes textBytes blockOffsets
  cfgSafe : CfgSafe prog.toSbCfg
  cfgRegSafe : CfgRegSafe prog.toSbCfg
  ldsFit : prog.ldsBytes ≤ cdna3LdsBytesMax
  ehdrMagic : coBytes.extract 0 4 = ByteArray.mk #[0x7F, 69, 76, 70]
  textSliceEq : coBytes.extract layout.textOff (layout.textOff + textBytes.size) = textBytes
  textDecodedOk : EncodedTextMatchesElf prog
    (coBytes.extract layout.textOff (layout.textOff + textBytes.size)) blockOffsets
  rodataSliceEq : coBytes.extract layout.rodataOff (layout.rodataOff + 64) =
    packKernelDescriptor prog layout.kdDelta
  descUnpackedEq : unpackKernelDescriptor (coBytes.extract layout.rodataOff (layout.rodataOff + 64)) = some desc
  abiAligned : AbiInitDescriptorAligned prog desc layout

/-- Machine-checked ELF64 `.co` certificate for `vk.compiled` (an intermediate program, not the
emitted binary; on gfx1100 its `USER_SGPR_COUNT = 2` descriptor is not launchable, see the module
docstring). -/
abbrev VerticalElfCoCert (vk : VerifiedKernel) (noteBytes : ByteArray) : Type :=
  VerticalElfCoCertFor vk.compiled noteBytes

/-- Machine-checked ELF64 `.co` certificate for the fallthrough-elided program
`vk.compiledOptimized`. This is the input of the emission stage, **not** the binary
`emit-high-co` writes (that is `vk.emitted`, see `VerticalElfCoCertEmitted`); on gfx1100 its
`USER_SGPR_COUNT = 2` descriptor is not launchable. -/
abbrev VerticalElfCoCertOptimized (vk : VerifiedKernel) (noteBytes : ByteArray) : Type :=
  VerticalElfCoCertFor vk.compiledOptimized noteBytes

/-- Machine-checked ELF64 `.co` certificate for the program `emit-co`/`emit-high-co` actually
encode, `vk.emitted` (gfx11 hazard waits, user-SGPR prologue, padded `USER_SGPR_COUNT`): the
generic certificate plus the gfx1100 launch and hazard facts that only the emitted program has. -/
structure VerticalElfCoCertEmitted (vk : VerifiedKernel) (noteBytes : ByteArray) : Type where
  /-- ELF/`.text`/`.kd` certificate of the emitted program (including `CfgSafe`, verified decoding,
  `USER_SGPR_COUNT = 2 + userSgprPad` and the checked FP MODE / `MEM_ORDERED` / `WGP_MODE` bits). -/
  cert : VerticalElfCoCertFor vk.emitted noteBytes
  /-- No gfx11 `VALUTransUse`/`WMMA` hazard along any `succs` path; gfx1100 programs are wave32. -/
  hazardSafe : Gfx11HazardSafe vk.emitted
  /-- No gfx11 hazard along any instruction sequence executed under the fall-through semantics. -/
  execHazardSafe : Gfx11ExecHazardSafe vk.emitted
  /-- `UserSGPRInit16Bug`: on gfx1100 wave32 the descriptor's `USER_SGPR_COUNT` plus the enabled
  workgroup-id SGPRs is exactly 16. -/
  userSgprInit16 : vk.emitted.arch = "gfx1100" → vk.emitted.wavefrontSize = 32 →
    decodeRsrc2UserSgprs cert.desc.rsrc2 + numWgIds vk.emitted.abi = 16

omit [OpLean.Lang.HwFp] in
private theorem mkVerticalElfCoCert (vk : VerifiedKernel) (prog : Cdna3Program)
    (noteBytes : ByteArray)
    (hEnc : checkProgramEncodeBool prog = true)
    (hCfgSafe : CfgSafe prog.toSbCfg)
    (hCfgReg : CfgRegSafe prog.toSbCfg)
    (hLdsFit : prog.ldsBytes ≤ cdna3LdsBytesMax)
    (hZeroScr : prog.scratchBytes = 0)
    (hAbiEq : prog.abi = vk.compiled.abi)
    (hVgEq : prog.vgprCount = vk.compiled.vgprCount)
    (hAgEq : prog.agprCount = vk.compiled.agprCount)
    (hSgEq : prog.sgprCount = vk.compiled.sgprCount)
    (hKa32 : prog.abi.kernargBytes < 2 ^ 32)
    (hWf : prog.wavefrontSize = 32 ∨ prog.wavefrontSize = 64)
    (hPad : prog.userSgprPad ≤ 14) :
    Nonempty (VerticalElfCoCertFor prog noteBytes) := by
  obtain ⟨textBytes, offs, _, hTextOk⟩ := checkProgramEncodeBool_sound prog hEnc
  have hLds32 : prog.ldsBytes < 2 ^ 32 := by
    have := hLdsFit; simp only [cdna3LdsBytesMax, gfx942_ldsBytes] at this; omega
  have hScr32 : prog.scratchBytes < 2 ^ 32 := by rw [hZeroScr]; decide
  have hReal := vk.realizeProof
  have hVgVk : vk.compiled.vgprCount ≤ 256 := Nat.le_trans hReal.2.2.2.2.2.1 (Nat.le_of_eq vk.kernel.hw_vgprs)
  have hVg : prog.vgprCount ≤ 256 := hVgEq ▸ hVgVk
  have hAgVk : vk.compiled.agprCount ≤ 256 := by
    have hr := hReal.2.2.2.2.2.2
    by_cases ha : (vk.kernel.arch == "gfx1100") = true
    · have hrr : vk.kernel.agprCount = 0 ∧ vk.kernel.sgprCount ≤ rdna3MaxSgprs ∧
          vk.minWaves ≤ rdna3WavesPerSimd vk.kernel.vgprCount vk.kernel.wavefrontSize := by
        simpa [ha] using hr
      change vk.kernel.agprCount ≤ 256
      omega
    · have hbf : (vk.kernel.arch == "gfx1100") = false := Bool.eq_false_iff.mpr ha
      have hrr : vk.kernel.agprCount ≤ 256 ∧
          vk.kernel.vgprCount + vk.kernel.agprCount ≤ cdna3TotalVecRegsPerSimd ∧
          vk.kernel.sgprCount ≤ cdna3MaxSgprs ∧
          vk.minWaves ≤ cdna3WavesPerSimd vk.kernel.vgprCount vk.kernel.agprCount vk.kernel.sgprCount := by
        simpa [hbf] using hr
      exact hrr.1
  have hAg : prog.agprCount ≤ 256 := hAgEq ▸ hAgVk
  have hSgVk : vk.compiled.sgprCount ≤ 128 := by
    have hr := hReal.2.2.2.2.2.2
    have hR : rdna3MaxSgprs ≤ 128 := by decide
    have hC : cdna3MaxSgprs ≤ 128 := by decide
    by_cases ha : (vk.kernel.arch == "gfx1100") = true
    · have hrr : vk.kernel.agprCount = 0 ∧ vk.kernel.sgprCount ≤ rdna3MaxSgprs ∧
          vk.minWaves ≤ rdna3WavesPerSimd vk.kernel.vgprCount vk.kernel.wavefrontSize := by
        simpa [ha] using hr
      change vk.kernel.sgprCount ≤ 128
      exact Nat.le_trans hrr.2.1 hR
    · have hbf : (vk.kernel.arch == "gfx1100") = false := Bool.eq_false_iff.mpr ha
      have hrr : vk.kernel.agprCount ≤ 256 ∧
          vk.kernel.vgprCount + vk.kernel.agprCount ≤ cdna3TotalVecRegsPerSimd ∧
          vk.kernel.sgprCount ≤ cdna3MaxSgprs ∧
          vk.minWaves ≤ cdna3WavesPerSimd vk.kernel.vgprCount vk.kernel.agprCount vk.kernel.sgprCount := by
        simpa [hbf] using hr
      change vk.kernel.sgprCount ≤ 128
      exact Nat.le_trans hrr.2.2.1 hC
  have hSg : prog.sgprCount ≤ 128 := hSgEq ▸ hSgVk
  let res := assembleAmdgpuCoBytes prog noteBytes textBytes offs
  let coBytes := res.1
  let lay := res.2
  have hEhdr := assembleAmdgpuCoBytes_ehdr prog noteBytes textBytes offs
  have hMagic : coBytes.extract 0 4 = ByteArray.mk #[0x7F, 69, 76, 70] := hEhdr.2
  have hTxt : coBytes.extract lay.textOff (lay.textOff + textBytes.size) = textBytes :=
    assembleAmdgpuCoBytes_text_extract prog noteBytes textBytes offs
  have hRo : coBytes.extract lay.rodataOff (lay.rodataOff + 64) =
      packKernelDescriptor prog lay.kdDelta :=
    assembleAmdgpuCoBytes_rodata_extract prog noteBytes textBytes offs
  have hKd := assembleAmdgpuCoBytes_kdDelta_bounds prog.name noteBytes.size textBytes.size
  let desc : UnpackedKernelDescriptor := {
    ldsBytes := prog.ldsBytes
    scratchBytes := prog.scratchBytes
    kernargBytes := prog.abi.kernargBytes
    kdDelta := lay.kdDelta
    rsrc3 := packRsrc3For prog
    rsrc1 := packRsrc1For prog
    rsrc2 := packRsrc2For prog
    kernelProps := packKernelPropsFor prog
  }
  have hUnpack : unpackKernelDescriptor (coBytes.extract lay.rodataOff (lay.rodataOff + 64)) = some desc := by
    rw [hRo]
    exact unpackKernelDescriptor_packKernelDescriptor prog lay.kdDelta
      hLds32 hScr32 hKa32 hKd.1 hKd.2 hVg hAg hSg hWf
  have hAbi := vk.abiProof
  have hKaNonEmpty : (!prog.abi.args.isEmpty) = true := by
    have hne : vk.kernel.abi.args ≠ [] := hAbi.1
    rw [hAbiEq]
    change (!vk.compiled.abi.args.isEmpty) = true
    cases hargs : vk.compiled.abi.args with
    | nil => exact absurd hargs hne
    | cons _ _ => rfl
  have hWiMode : prog.abi.vgprWorkitemIdMode ≤ 2 := hAbiEq ▸ hAbi.2.2.1
  have hPad32 : rsrc2UserSgprCount prog.abi prog.userSgprPad < 32 := by
    unfold rsrc2UserSgprCount; split <;> omega
  have hR2 := decodeRsrc2_pack prog.abi prog.userSgprPad hWiMode hPad32
  have hKp := decodeKernelProps_pack prog.arch (!prog.abi.args.isEmpty)
    prog.wavefrontSize hWf
  have hKp' : decodeKernelPropsKernarg (packKernelPropsFor prog) = true ∧
      decodeKernelPropsWave32 (packKernelPropsFor prog) =
        (prog.arch == "gfx1100" && prog.wavefrontSize == 32) := by
    simpa [packKernelPropsFor, hKaNonEmpty] using hKp
  have hR2' : decodeRsrc2UserSgprs (packRsrc2For prog) = 2 + prog.userSgprPad ∧
      decodeRsrc2WgIdX (packRsrc2For prog) = prog.abi.enableWgIdX ∧
      decodeRsrc2WgIdY (packRsrc2For prog) = prog.abi.enableWgIdY ∧
      decodeRsrc2WgIdZ (packRsrc2For prog) = prog.abi.enableWgIdZ ∧
      decodeRsrc2WiMode (packRsrc2For prog) = prog.abi.vgprWorkitemIdMode := by
    simpa [packRsrc2For, rsrc2UserSgprCount, hKaNonEmpty] using hR2
  have hMode : prog.arch = "gfx1100" → Rdna3Rsrc1ModeOk (packRsrc1For prog) := by
    intro hArch
    have hEq : (prog.arch == "gfx1100") = true := beq_iff_eq.mpr hArch
    simp only [packRsrc1For, hEq, ↓reduceIte]
    exact packRsrc1Rdna3_modeOk _ _
  have hR1 : prog.arch = "gfx1100" →
      decodeRsrc1Rdna3VgprGranule (packRsrc1For prog) =
        (if prog.vgprCount == 0 then 0
         else (prog.vgprCount - 1) / rdna3VgprEncodingGranule prog.wavefrontSize) := by
    intro hArch
    have hEq : (prog.arch == "gfx1100") = true := beq_iff_eq.mpr hArch
    simp only [packRsrc1For, hEq, ↓reduceIte]
    exact decodeRsrc1Rdna3_pack prog.vgprCount prog.wavefrontSize hVg hWf
  have hAlign : AbiInitDescriptorAligned prog desc lay :=
    ⟨rfl, hZeroScr, rfl, rfl, hKd.1, hKd.2, hKp'.1, hKp'.2,
     hR2'.1, hR2'.2.1, hR2'.2.2.1, hR2'.2.2.2.1, hR2'.2.2.2.2, hR1, hMode⟩
  have hTxtOk' : EncodedTextMatchesElf prog
      (coBytes.extract lay.textOff (lay.textOff + textBytes.size)) offs := by
    simpa [hTxt] using hTextOk
  exact ⟨{
    textBytes := textBytes
    blockOffsets := offs
    coBytes := coBytes
    layout := lay
    desc := desc
    elfLinkEq := rfl
    cfgSafe := hCfgSafe
    cfgRegSafe := hCfgReg
    ldsFit := hLdsFit
    ehdrMagic := hMagic
    textSliceEq := hTxt
    textDecodedOk := hTxtOk'
    rodataSliceEq := hRo
    descUnpackedEq := hUnpack
    abiAligned := hAlign
  }⟩

omit [OpLean.Lang.HwFp] in
/-- **Core Lower-Half Vertical Bridge (`verifiedKernel_elfCo_sound`)**:
Any `VerifiedKernel` whose compiled `Cdna3Program` passes `checkProgramEncodeBool` produces a full
ELF64 `.co` binary certificate linking `CfgSafe`, `EncodeSound`, `ElfDescriptorSound`, and `GAbiConfig`. -/
theorem verifiedKernel_elfCo_sound (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hEnc : checkProgramEncodeBool vk.compiled = true)
    (hKa32 : vk.compiled.abi.kernargBytes < 2 ^ 32)
    (hWf : vk.compiled.wavefrontSize = 32 ∨ vk.compiled.wavefrontSize = 64) :
    Nonempty (VerticalElfCoCert vk noteBytes) :=
  mkVerticalElfCoCert vk vk.compiled noteBytes hEnc
    vk.compiled_cfgSafe vk.compiled_cfgRegSafe vk.compiled_ldsFit vk.compiled_zeroSpill
    rfl rfl rfl rfl hKa32 hWf (by rw [show vk.compiled.userSgprPad = 0 from rfl]; omega)

omit [OpLean.Lang.HwFp] in
/-- **Optimized-Program Vertical Bridge (`verifiedKernel_elfCo_sound_opt`)**:
certifies the fallthrough-elided `vk.compiledOptimized`, the input of the emission stage. The binary
`emit-high-co` writes is `vk.emitted` (`verifiedKernel_elfCo_sound_emitted`). -/
theorem verifiedKernel_elfCo_sound_opt (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hEnc : checkProgramEncodeBool vk.compiledOptimized = true)
    (hKa32 : vk.compiledOptimized.abi.kernargBytes < 2 ^ 32)
    (hWf : vk.compiledOptimized.wavefrontSize = 32 ∨ vk.compiledOptimized.wavefrontSize = 64) :
    Nonempty (VerticalElfCoCertOptimized vk noteBytes) :=
  mkVerticalElfCoCert vk vk.compiledOptimized noteBytes hEnc
    vk.compiledOptimized_cfgSafe vk.compiledOptimized_cfgRegSafe
    vk.compiledOptimized_ldsFit vk.compiledOptimized_zeroSpill
    rfl rfl rfl rfl hKa32 hWf (by rw [vk.compiledOptimized_userSgprPad]; omega)

/-- **Emitted-Binary Vertical Bridge (`verifiedKernel_elfCo_sound_emitted`)**: every
`VerifiedKernel` has a certificate for the program the emitters encode, `vk.emitted`: `CfgSafe` /
`CfgRegSafe`, verified `.text` decoding, the padded descriptor (`USER_SGPR_COUNT = 2 + userSgprPad`,
with `USER_SGPR_COUNT + #ids = 16` on gfx1100 wave32), the checked FP MODE / `MEM_ORDERED` /
`WGP_MODE` bits, and gfx11 hazard freedom along `succs` paths and executed instruction sequences.
No hypotheses: the encoding check and the descriptor range facts are part of `vk.emitProof`. Its
semantics is linked to `vk.compiled` by `VerifiedKernel.emitted_bvExec_iff` /
`emitted_bvWgExec_iff` (from `abiLaunchBvWaveState`, see `abiLaunchBvWaveState_aligns_descriptor`). -/
theorem verifiedKernel_elfCo_sound_emitted (vk : VerifiedKernel) (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertEmitted vk noteBytes) := by
  obtain ⟨_, _, habi, _, hvg, hag, hsg, _, _, _⟩ := vk.emitted_fields
  obtain ⟨cert⟩ := mkVerticalElfCoCert vk vk.emitted noteBytes vk.emitted_encode_ok
    vk.emitted_cfgSafe vk.emitted_cfgRegSafe vk.emitted_ldsFit vk.emitted_zeroSpill
    habi hvg hag hsg vk.emitted_kernarg vk.emitted_wave
    (by rw [vk.emitted_userSgprPad]; exact gfx11UserSgprPad_le _)
  have hU : decodeRsrc2UserSgprs cert.desc.rsrc2 = 2 + vk.emitted.userSgprPad :=
    cert.abiAligned.2.2.2.2.2.2.2.2.1
  exact ⟨{ cert := cert
           hazardSafe := vk.emitted_gfx11HazardSafe
           execHazardSafe := vk.emitted_execHazardSafe
           userSgprInit16 := fun ha hw => by rw [hU]; exact vk.emitted_userSgprInit16 ha hw }⟩

omit [OpLean.Lang.HwFp] in
/-- **Encoded-Binary Vertical Bridge (`verifiedKernel_elfCo_sound_encoded`)**: every
`VerifiedKernel` has an ELF/`.text`/`.kd` certificate for the program the emitters actually encode,
`vk.encoded` (`vk.emitted` on gfx1100; `vk.emitted` plus the CDNA3 `s_nop` wait states on every
other target), and that program is free of the CDNA3 `s_nop` hazards (`Cdna3NopSafe`, vacuous on
gfx1100) and of the gfx11 hazards (`Gfx11HazardSafe`, vacuous off gfx1100). No hypotheses. Its
semantics is linked to `vk.compiled` by `VerifiedKernel.encoded_bvExec_iff` /
`encoded_bvWgExec_iff`. -/
theorem verifiedKernel_elfCo_sound_encoded (vk : VerifiedKernel) (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertFor vk.encoded noteBytes) ∧ Cdna3NopSafe vk.encoded ∧
      Gfx11HazardSafe vk.encoded := by
  obtain ⟨_, hwf, habi, _, hvg, hag, hsg, hlds, hscr, _, hpad⟩ := vk.encoded_fields
  obtain ⟨_, _, habiE, _, hvgE, hagE, hsgE, _, _, _⟩ := vk.emitted_fields
  refine ⟨mkVerticalElfCoCert vk vk.encoded noteBytes vk.encoded_encode_ok vk.encoded_cfgSafe
    vk.encoded_cfgRegSafe (by rw [hlds]; exact vk.emitted_ldsFit)
    (by rw [hscr]; exact vk.emitted_zeroSpill) (by rw [habi, habiE]) (by rw [hvg, hvgE])
    (by rw [hag, hagE]) (by rw [hsg, hsgE]) (by rw [habi]; exact vk.emitted_kernarg)
    (by rw [hwf]; exact vk.emitted_wave)
    (by rw [hpad, vk.emitted_userSgprPad]; exact gfx11UserSgprPad_le _),
    vk.encoded_cdna3NopSafe, vk.encoded_gfx11HazardSafe⟩

omit [OpLean.Lang.HwFp] in
theorem lowerHKernel_wavefrontSize_ok (hk : HKernel) :
    (compileKernel (lowerHKernel hk)).wavefrontSize = 32 ∨
    (compileKernel (lowerHKernel hk)).wavefrontSize = 64 := by
  simp only [compileKernel, lowerHKernel]
  split <;> simp

-- ===========================================================================
-- 4. Unified End-to-End `StrongIR → BvExec → EncodeSound → ELF64 .co` Theorems
-- ===========================================================================

/-- **Unified End-to-End Wave Vertical Soundness (`strongIR_wave_to_elfCo_sound`)**:
Connects a high-level `StrongIR` `HKernel` (`HExec`) to bit-exact `BvCfgExec`, `CfgSafe`,
verified `.text` machine decoding (`EncodeSound`), ELF64 `.co` `.rodata` descriptor unpacking
(`ElfDescriptorSound`), and `abiInitBvWaveState` hardware register alignment. -/
theorem strongIR_wave_to_elfCo_sound (hk : HKernel) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (hEnc : checkProgramEncodeBool vk.compiled = true)
    (hKa32 : vk.compiled.abi.kernargBytes < 2 ^ 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    {hstF : HWaveState hk.ctaThreads}
    (hExec : HExec hk 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } hstF) :
    ∃ (cert : VerticalElfCoCert vk noteBytes) (stF : BvWaveState hk.ctaThreads),
      BvCfgExec vk.compiled
        (abiInitBvWaveState hk.ctaThreads vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
      (∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → stF.vgprs l (8 + 4 * r) = hstF.tregs l r) ∧
      (abiInitBvWaveState hk.ctaThreads vk.kernel.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)).kernarg = kernarg ∧
      decodeKernelPropsKernarg cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.desc.rsrc2 = 2 := by
  have hWfSz : vk.compiled.wavefrontSize = 32 ∨ vk.compiled.wavefrontSize = 64 := by
    rw [VerifiedKernel.compiled, hVk]
    exact lowerHKernel_wavefrontSize_ok hk
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound vk noteBytes hEnc hKa32 hWfSz
  obtain ⟨stF, hCfg, hHbm, hLds, hVgprs⟩ :=
    lowerHKernel_refines_bvCfgExec hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  have hAlign := abiInitBvWaveState_aligns_descriptor (W := hk.ctaThreads) vk.compiled cert.desc
    cert.layout cert.abiAligned rfl hbmInit kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  refine ⟨cert, stF, hCfg, hHbm, hLds, hVgprs, rfl, hAlign.2.2.1.1, hAlign.2.2.1.2.1⟩

/-- **Unified End-to-End Multi-Wave Workgroup Vertical Soundness (`strongIR_wg_to_elfCo_sound`)**:
Connects multi-wave `HWgExec` (`NW` waves × `W` lanes) through schedule-universal `BvWgExec` all
the way to verified ELF64 `.co` `.text` decoding, `.rodata` `.kd` descriptor recovery, and
`abiInitBvWorkgroupState` alignment. -/
theorem strongIR_wg_to_elfCo_sound {NW W : Nat} (hk : HKernel) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForRefinement NW W = true)
    (hEnc : checkProgramEncodeBool vk.compiled = true)
    (hKa32 : vk.compiled.abi.kernargBytes < 2 ^ 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * W) + NW * W) < 2 ^ 32)
    {Q : HWgState NW W → Prop}
    (hExec : HWgExec hk NW W 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q) :
    ∃ (cert : VerticalElfCoCert vk noteBytes) (stF : BvWorkgroupState NW W),
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState NW W vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgState NW W, HWgMatchesBv hk NW W ptrs u32s hstF stF ∧ Q hstF) ∧
      decodeKernelPropsKernarg cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.desc.rsrc2 = 2 := by
  have hWfSz : vk.compiled.wavefrontSize = 32 ∨ vk.compiled.wavefrontSize = 64 := by
    rw [VerifiedKernel.compiled, hVk]
    exact lowerHKernel_wavefrontSize_ok hk
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound vk noteBytes hEnc hKa32 hWfSz
  obtain ⟨stF, hWg, hMatchQ⟩ :=
    lowerHKernel_refines_bvWgExec hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨cert, stF, hWg, hMatchQ, cert.abiAligned.2.2.2.2.2.2.1, cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

/-- **Unified End-to-End Matrix/WMMA Double-Buffered Vertical Soundness (`strongIR_matrix_to_elfCo_sound`)**:
Connects structured double-buffered `HMatrixExecWP` (`.loadMatrixTile`, `.stageToSmem`,
`.loadFromSmem`, `.tileContract`, `.pipelinedLoop`, `.storeMatrixTile`) to `BvCfgExec` and the
emitted ELF64 `.co` `.text` / `.rodata` (`.kd`) + `abiInitBvWaveState` certificate. -/
theorem strongIR_matrix_to_elfCo_sound (hk : HKernel) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForMatrixRefinement = true)
    (hEnc : checkProgramEncodeBool vk.compiled = true)
    (hKa32 : vk.compiled.abi.kernargBytes < 2 ^ 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    {Q : HMatrixState → Prop}
    (hExecWP : HMatrixExecWP hk hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ => 0#32 } Q) :
    ∃ (cert : VerticalElfCoCert vk noteBytes) (stF : BvWaveState 32),
      BvCfgExec vk.compiled
        (abiInitBvWaveState 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HMatrixState,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = hstF.vregs l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.desc.rsrc2 = 2 := by
  have hWfSz : vk.compiled.wavefrontSize = 32 ∨ vk.compiled.wavefrontSize = 64 := by
    rw [VerifiedKernel.compiled, hVk]
    exact lowerHKernel_wavefrontSize_ok hk
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound vk noteBytes hEnc hKa32 hWfSz
  obtain ⟨stF, hCfg, hMatchQ⟩ :=
    lowerHKernel_matrix_refines_bvCfgExec_wp hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hExecWP
  exact ⟨cert, stF, hCfg, hMatchQ, cert.abiAligned.2.2.2.2.2.2.1, cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

/-- **Unified End-to-End Multi-Wave Matrix/WMMA Double-Buffered Vertical Soundness
(`strongIR_wgMatrix_to_elfCo_sound`)**: Connects schedule-universal multi-wave `HWgMatrixExecWP`
(`NW` waves × 32 lanes, cooperative SMEM staging, multi-wave `SmemWaveSel` reads, multi-wave
`storeMatrixTile`, and `pipelinedLoop`) through `BvWgExec` all the way to verified ELF64 `.co`
`.text` decoding, `.rodata` `.kd` descriptor recovery, and `abiInitBvWorkgroupState` alignment. -/
theorem strongIR_wgMatrix_to_elfCo_sound {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hEnc : checkProgramEncodeBool vk.compiled = true)
    (hKa32 : vk.compiled.abi.kernargBytes < 2 ^ 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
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
    ∃ (cert : VerticalElfCoCert vk noteBytes) (stF : BvWorkgroupState NW 32),
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgMatrixState NW,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (stF.waves w).vgprs l r = hstF.vregs w l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.desc.rsrc2 = 2 := by
  have hWfSz : vk.compiled.wavefrontSize = 32 ∨ vk.compiled.wavefrontSize = 64 := by
    rw [VerifiedKernel.compiled, hVk]
    exact lowerHKernel_wavefrontSize_ok hk
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound vk noteBytes hEnc hKa32 hWfSz
  obtain ⟨stF, hWg, hMatchQ⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hExecWP
  exact ⟨cert, stF, hWg, hMatchQ, cert.abiAligned.2.2.2.2.2.2.1, cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

/-- **Top-to-Bottom Fallthrough-Elided Multi-Wave Vertical Soundness (`strongIR_wgMatrix_to_elfCo_opt_sound`)**:
Combines `strongIR_wgMatrix_to_elfCo_sound`, `compiledOptimized_bvWgExec_iff`, and `verifiedKernel_elfCo_sound_opt`
to certify the fallthrough-elided program `vk.compiledOptimized` (the input of the emission stage;
the binary actually written is covered by `strongIR_wgMatrix_to_elfCo_emitted_sound`). -/
theorem strongIR_wgMatrix_to_elfCo_opt_sound {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hEnc : checkProgramEncodeBool vk.compiledOptimized = true)
    (hKa32 : vk.compiledOptimized.abi.kernargBytes < 2 ^ 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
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
    ∃ (cert : VerticalElfCoCertOptimized vk noteBytes) (stF : BvWorkgroupState NW 32),
      BvWgFallthroughExec vk.compiledOptimized
        (abiInitBvWorkgroupState NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgMatrixState NW,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (stF.waves w).vgprs l r = hstF.vregs w l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.desc.rsrc2 = 2 := by
  have hWfSz : vk.compiledOptimized.wavefrontSize = 32 ∨ vk.compiledOptimized.wavefrontSize = 64 := by
    change vk.compiled.wavefrontSize = 32 ∨ vk.compiled.wavefrontSize = 64
    rw [VerifiedKernel.compiled, hVk]
    exact lowerHKernel_wavefrontSize_ok hk
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound_opt vk noteBytes hEnc hKa32 hWfSz
  obtain ⟨stF, hWg, hMatchQ⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hExecWP
  have hOpt : BvWgFallthroughExec vk.compiledOptimized
      (abiInitBvWorkgroupState NW 32 vk.kernel.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF :=
    (vk.compiledOptimized_bvWgExec_iff _ stF).mp hWg
  exact ⟨cert, stF, hOpt, hMatchQ, cert.abiAligned.2.2.2.2.2.2.1, cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

-- ===========================================================================
-- 4b. End-to-End Theorems for the Emitted Binary (`vk.emitted`)
-- ===========================================================================

/-- **End-to-end wave soundness for the emitted binary (`strongIR_wave_to_elfCo_emitted_sound`)**:
the program actually encoded, `vk.emitted`, run under the hardware fall-through semantics from the
padded hardware launch state `abiLaunchBvWaveState` (workgroup ids at `s[USER_SGPR_COUNT …]`,
`abiLaunchBvWaveState_aligns_descriptor`), reaches a state matching the `HExec` result, and its
`VerticalElfCoCertEmitted` certificate exists (descriptor, decoding, `UserSGPRInit16Bug`, gfx11
hazard freedom). No encoding hypothesis: it is part of `vk.emitProof`. -/
theorem strongIR_wave_to_elfCo_emitted_sound (hk : HKernel) (vk : VerifiedKernel)
    (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    {hstF : HWaveState hk.ctaThreads}
    (hExec : HExec hk 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } hstF) :
    ∃ (cert : VerticalElfCoCertEmitted vk noteBytes) (stF : BvWaveState hk.ctaThreads),
      BvFallthroughCfgExec vk.emitted
        (abiLaunchBvWaveState vk.emitted.userSgprPad hk.ctaThreads vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
      (∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → stF.vgprs l (8 + 4 * r) = hstF.tregs l r) ∧
      decodeKernelPropsKernarg cert.cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.cert.desc.rsrc2 = 2 + vk.emitted.userSgprPad := by
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound_emitted vk noteBytes
  obtain ⟨stF, hCfg, hHbm, hLds, hVgprs⟩ :=
    lowerHKernel_refines_bvCfgExec hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  have hEm := (vk.emitted_bvExec_iff hbmInit kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY)
    (BitVec.ofNat 32 wgZ) stF).mpr hCfg
  exact ⟨cert, stF, hEm, hHbm, hLds, hVgprs, cert.cert.abiAligned.2.2.2.2.2.2.1,
    cert.cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

/-- **End-to-end multi-wave workgroup soundness for the emitted binary
(`strongIR_wg_to_elfCo_emitted_sound`)**: schedule-universal `BvWgFallthroughExec` of `vk.emitted`
from the padded launch state `abiLaunchBvWorkgroupState`, plus `VerticalElfCoCertEmitted`. -/
theorem strongIR_wg_to_elfCo_emitted_sound {NW W : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForRefinement NW W = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * W) + NW * W) < 2 ^ 32)
    {Q : HWgState NW W → Prop}
    (hExec : HWgExec hk NW W 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q) :
    ∃ (cert : VerticalElfCoCertEmitted vk noteBytes) (stF : BvWorkgroupState NW W),
      BvWgFallthroughExec vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW W vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgState NW W, HWgMatchesBv hk NW W ptrs u32s hstF stF ∧ Q hstF) ∧
      decodeKernelPropsKernarg cert.cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.cert.desc.rsrc2 = 2 + vk.emitted.userSgprPad := by
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound_emitted vk noteBytes
  obtain ⟨stF, hWg, hMatchQ⟩ :=
    lowerHKernel_refines_bvWgExec hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  have hEm := (vk.emitted_bvWgExec_iff hbmInit kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY)
    (BitVec.ofNat 32 wgZ) stF).mpr hWg
  exact ⟨cert, stF, hEm, hMatchQ, cert.cert.abiAligned.2.2.2.2.2.2.1,
    cert.cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

/-- **End-to-end matrix/WMMA soundness for the emitted binary
(`strongIR_matrix_to_elfCo_emitted_sound`)**: as `strongIR_matrix_to_elfCo_sound`, for `vk.emitted`
under the fall-through semantics from `abiLaunchBvWaveState`, plus `VerticalElfCoCertEmitted`. -/
theorem strongIR_matrix_to_elfCo_emitted_sound (hk : HKernel) (vk : VerifiedKernel)
    (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForMatrixRefinement = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    {Q : HMatrixState → Prop}
    (hExecWP : HMatrixExecWP hk hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ => 0#32 } Q) :
    ∃ (cert : VerticalElfCoCertEmitted vk noteBytes) (stF : BvWaveState 32),
      BvFallthroughCfgExec vk.emitted
        (abiLaunchBvWaveState vk.emitted.userSgprPad 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HMatrixState,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = hstF.vregs l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.cert.desc.rsrc2 = 2 + vk.emitted.userSgprPad := by
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound_emitted vk noteBytes
  obtain ⟨stF, hCfg, hMatchQ⟩ :=
    lowerHKernel_matrix_refines_bvCfgExec_wp hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hExecWP
  have hEm := (vk.emitted_bvExec_iff hbmInit kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY)
    (BitVec.ofNat 32 wgZ) stF).mpr hCfg
  exact ⟨cert, stF, hEm, hMatchQ, cert.cert.abiAligned.2.2.2.2.2.2.1,
    cert.cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

/-- **End-to-end multi-wave matrix/WMMA soundness for the emitted binary
(`strongIR_wgMatrix_to_elfCo_emitted_sound`)**: as `strongIR_wgMatrix_to_elfCo_opt_sound`, but for
the program actually written to the `.co`, `vk.emitted`, run schedule-universally under the
fall-through semantics from the padded launch state `abiLaunchBvWorkgroupState`, plus
`VerticalElfCoCertEmitted`. -/
theorem strongIR_wgMatrix_to_elfCo_emitted_sound {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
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
    ∃ (cert : VerticalElfCoCertEmitted vk noteBytes) (stF : BvWorkgroupState NW 32),
      BvWgFallthroughExec vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgMatrixState NW,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (stF.waves w).vgprs l r = hstF.vregs w l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.cert.desc.rsrc2 = 2 + vk.emitted.userSgprPad := by
  obtain ⟨cert⟩ := verifiedKernel_elfCo_sound_emitted vk noteBytes
  obtain ⟨stF, hWg, hMatchQ⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hExecWP
  have hEm := (vk.emitted_bvWgExec_iff hbmInit kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY)
    (BitVec.ofNat 32 wgZ) stF).mpr hWg
  exact ⟨cert, stF, hEm, hMatchQ, cert.cert.abiAligned.2.2.2.2.2.2.1,
    cert.cert.abiAligned.2.2.2.2.2.2.2.2.1⟩

-- ===========================================================================
-- 5. Zero-Sorry Concrete Flagship ELF64 `.co` Certificates (RDNA3 & CDNA3)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 8192 in
theorem doubleBufWmmaGemmRdna3_encode_ok :
    checkProgramEncodeBool doubleBufWmmaGemmRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 8192 in
theorem predicatedTailReduceRdna3_encode_ok :
    checkProgramEncodeBool predicatedTailReduceRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 8192 in
theorem dualPathReduceRdna3_encode_ok :
    checkProgramEncodeBool dualPathReduceRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 8192 in
theorem multiWaveFmaReduceRdna3_encode_ok :
    checkProgramEncodeBool multiWaveFmaReduceRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 8192 in
theorem fusedResidualRmsNorm_encode_ok :
    checkProgramEncodeBool fusedResidualRmsNormVerified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 8192 in
theorem doubleBufSwizzledGemm_encode_ok :
    checkProgramEncodeBool doubleBufSwizzledGemmVerified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
/-- Flagship 1 (`gfx1100` Double-Buffered XOR-Swizzled WMMA BF16 GEMM) complete vertical ELF64 `.co`
theorem: links `CfgSafe`, `EncodeSound` `.text` RDNA3 machine decoding, and `ElfDescriptorSound`
`.rodata` `.kd` descriptor + ABI alignment. -/
theorem doubleBufWmmaGemmRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert doubleBufWmmaGemmRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound doubleBufWmmaGemmRdna3Verified noteBytes
    doubleBufWmmaGemmRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
/-- Flagship 2 (`gfx1100` Predicated Tail Reduction) complete vertical ELF64 `.co` certificate. -/
theorem predicatedTailReduceRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert predicatedTailReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound predicatedTailReduceRdna3Verified noteBytes
    predicatedTailReduceRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
/-- Flagship 3 (`gfx1100` Dual-Path Reduction) complete vertical ELF64 `.co` certificate. -/
theorem dualPathReduceRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert dualPathReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound dualPathReduceRdna3Verified noteBytes
    dualPathReduceRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
/-- Flagship 4 (`gfx1100` 4-Wave Butterfly FMA+Reduce) complete vertical ELF64 `.co` certificate. -/
theorem multiWaveFmaReduceRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveFmaReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveFmaReduceRdna3Verified noteBytes
    multiWaveFmaReduceRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
/-- CDNA3 (`gfx942`) Fused Residual + RMSNorm complete vertical ELF64 `.co` certificate. -/
theorem fusedResidualRmsNorm_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert fusedResidualRmsNormVerified noteBytes) :=
  verifiedKernel_elfCo_sound fusedResidualRmsNormVerified noteBytes
    fusedResidualRmsNorm_encode_ok (by decide) (Or.inr rfl)

omit [OpLean.Lang.HwFp] in
/-- CDNA3 (`gfx942`) Double-Buffered Swizzled GEMM complete vertical ELF64 `.co` certificate. -/
theorem doubleBufSwizzledGemm_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert doubleBufSwizzledGemmVerified noteBytes) :=
  verifiedKernel_elfCo_sound doubleBufSwizzledGemmVerified noteBytes
    doubleBufSwizzledGemm_encode_ok (by decide) (Or.inr rfl)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem doubleBufWmmaGemmRdna3_opt_encode_ok :
    checkProgramEncodeBool doubleBufWmmaGemmRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem predicatedTailReduceRdna3_opt_encode_ok :
    checkProgramEncodeBool predicatedTailReduceRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem dualPathReduceRdna3_opt_encode_ok :
    checkProgramEncodeBool dualPathReduceRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem multiWaveFmaReduceRdna3_opt_encode_ok :
    checkProgramEncodeBool multiWaveFmaReduceRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
/-- Flagship 1 optimized ELF64 `.co` vertical certificate. -/
theorem doubleBufWmmaGemmRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized doubleBufWmmaGemmRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt doubleBufWmmaGemmRdna3Verified noteBytes
    doubleBufWmmaGemmRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
/-- Flagship 2 optimized ELF64 `.co` vertical certificate. -/
theorem predicatedTailReduceRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized predicatedTailReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt predicatedTailReduceRdna3Verified noteBytes
    predicatedTailReduceRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
/-- Flagship 3 optimized ELF64 `.co` vertical certificate. -/
theorem dualPathReduceRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized dualPathReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt dualPathReduceRdna3Verified noteBytes
    dualPathReduceRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
/-- Flagship 4 optimized ELF64 `.co` vertical certificate. -/
theorem multiWaveFmaReduceRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveFmaReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveFmaReduceRdna3Verified noteBytes
    multiWaveFmaReduceRdna3_opt_encode_ok (by decide) (Or.inl rfl)

/-- Flagship emitted-binary certificates (`vk.emitted`, the bytes `emit-high-co` writes); instances
of the hypothesis-free `verifiedKernel_elfCo_sound_emitted`. -/
theorem doubleBufWmmaGemmRdna3_emitted_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertEmitted doubleBufWmmaGemmRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_emitted doubleBufWmmaGemmRdna3Verified noteBytes

theorem predicatedTailReduceRdna3_emitted_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertEmitted predicatedTailReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_emitted predicatedTailReduceRdna3Verified noteBytes

theorem dualPathReduceRdna3_emitted_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertEmitted dualPathReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_emitted dualPathReduceRdna3Verified noteBytes

theorem multiWaveFmaReduceRdna3_emitted_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertEmitted multiWaveFmaReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_emitted multiWaveFmaReduceRdna3Verified noteBytes

theorem fusedResidualRmsNorm_emitted_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertEmitted fusedResidualRmsNormVerified noteBytes) :=
  verifiedKernel_elfCo_sound_emitted fusedResidualRmsNormVerified noteBytes

theorem doubleBufSwizzledGemm_emitted_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertEmitted doubleBufSwizzledGemmVerified noteBytes) :=
  verifiedKernel_elfCo_sound_emitted doubleBufSwizzledGemmVerified noteBytes

end OpLean.High
