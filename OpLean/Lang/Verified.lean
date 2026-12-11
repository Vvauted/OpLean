/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BlockCoalesce
public import OpLean.Lang.BlockCoalesceWg
public import OpLean.Lang.CompileSound
public import OpLean.Lang.Complexity
public import OpLean.Lang.Semantics
public import OpLean.Lang.Gfx11Emit
public import OpLean.Lang.Cdna3NopEmit

/-!
# Proof-Carrying `VerifiedKernel` Certification Record (`OpLean.Lang.Verified`)

Packages a `OpLean.Lang.GKernel` together with its four independent machine-checked proofs:
1. `syncProof`: `GSyncTriple` AMDGPU CDNA3 FIFO scoreboard safety across all paths and loops,
2. `layoutProof`: zero-conflict LDS swizzle and coalesced HBM transaction discipline,
3. `realizeProof`: zero register spill, 64KB LDS limit, register budget, and minimum occupancy,
4. `costProof` & `specProof`: uniform/asymptotic hardware bounds and functional correctness,
5. `emitProof`: the emission certificate (`gfx11EmitCheck`), checked by kernel evaluation when the
   `VerifiedKernel` is built, about the program that is actually encoded,
   `vk.emitted = gfx11EmitStage vk.compiledOptimized` (hazard waits + gfx1100 user-SGPR prologue):
   it is free of the gfx11 `VALUTransUse`/`WMMA` hazards along every CFG path and along every
   executed instruction sequence, it passes the whole-program encoding check
   `checkProgramEncodeBool`, and its descriptor fields are in range. Hence every `VerifiedKernel`
   has an ELF/descriptor certificate for the emitted binary
   (`OpLean.High.verifiedKernel_elfCo_sound_emitted`, no further hypotheses).
6. `cdna3Proof`: the gfx942 (CDNA3) emission certificate (`cdna3KernelEmitCheck`), checked by kernel
   evaluation. For every non-gfx1100 kernel the program that is actually encoded is
   `vk.encoded = cdna3FixNops vk.emitted` (`OpLean.Lang.VerifiedEncoded`): `vk.emitted` with the
   `s_nop` wait states the CDNA3 hazards require inserted; it is free of the CDNA3 `s_nop` hazards
   along every CFG path (existing model and LLVM wait-state counting, `Cdna3NopSafe`) and passes the
   encoding check. For a gfx1100 kernel `vk.encoded = vk.emitted`.

Only values of type `VerifiedKernel` are accepted by the `oplean_emit` ELF64 `.co` emitter.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

/-- Proof-carrying verified GPU kernel bundle required before `.co` binary emission. -/
structure VerifiedKernel where
  kernel : GKernel
  postSync : AbsScoreboard
  syncProof : GSyncTripleArch kernel.arch emptyAbs kernel.body postSync
  layoutProof : GLayoutSafe kernel.hw kernel.body
  abiProof : GAbiValid kernel
  minWaves : ℕ
  realizeProof : GRealizable kernel minWaves
  costSpec : (String → ℕ) → HardwareCost
  costProof : ∀ env, GCostBound env kernel.body (costSpec env)
  SpecProp : Prop
  specProof : SpecProp
  /-- Emission certificate for the program that is actually encoded (`emitted`): on
  `gfx11EmitStage (elideFallthrough (compileKernel kernel))` the hazard checker and the CFG
  well-formedness check pass, the user-SGPR prologue's entry block is never re-entered, the
  encoding check `checkProgramEncodeBool` passes, and the kernarg size / wavefront size fit the
  descriptor. Discharged by kernel evaluation (`gfx11EmitCheck`). -/
  emitProof : gfx11EmitCheck (elideFallthrough (compileKernel kernel)) = true := by decide +kernel
  /-- gfx942 (CDNA3) emission certificate: unless the kernel targets gfx1100, the program that is
  actually encoded, `cdna3FixNops (gfx11EmitStage …)` (`VerifiedKernel.encoded`), passes the CDNA3
  `s_nop` wait-state checker (`cdna3NopCheckProgram`: existing model and LLVM counting) and the
  whole-program encoding check. Discharged by kernel evaluation (`cdna3KernelEmitCheck`). -/
  cdna3Proof : cdna3KernelEmitCheck kernel = true := by decide +kernel

namespace VerifiedKernel

/-- Compiled CDNA3 ELF-ready program derived directly from the verified kernel source. -/
def compiled (vk : VerifiedKernel) : Cdna3Program :=
  compileKernel vk.kernel

/-- Machine-checked proof that the compiled binary's control-flow graph is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe (vk : VerifiedKernel) :
    CfgSafe vk.compiled.toSbCfg :=
  compileKernel_toSbCfg_safe vk.kernel vk.syncProof

/-- Machine-checked proof that register hazards (`CfgRegSafe`) are impossible along any path. -/
theorem compiled_cfgRegSafe (vk : VerifiedKernel) :
    CfgRegSafe vk.compiled.toSbCfg :=
  vk.compiled_cfgSafe.to_regSafe

/-- Machine-checked proof of zero scratch spill bytes in the compiled binary. -/
theorem compiled_zeroSpill (vk : VerifiedKernel) :
    vk.compiled.scratchBytes = 0 :=
  compileKernel_zero_spill vk.kernel vk.realizeProof

/-- Machine-checked proof that LDS usage fits MI300X 64KB capacity. -/
theorem compiled_ldsFit (vk : VerifiedKernel) :
    vk.compiled.ldsBytes ≤ cdna3LdsBytesMax :=
  compileKernel_lds_within_mi300x vk.kernel vk.realizeProof

/-- Verified fallthrough-elided program derived from `vk.compiled`. -/
def compiledOptimized (vk : VerifiedKernel) : Cdna3Program :=
  elideFallthrough vk.compiled

/-- Machine-checked proof that fallthrough elision preserves `CfgSafe`. -/
theorem compiledOptimized_cfgSafe (vk : VerifiedKernel) :
    CfgSafe vk.compiledOptimized.toSbCfg :=
  elideFallthrough_preserves_cfgSafe vk.compiled_cfgSafe

/-- Machine-checked proof that fallthrough elision preserves `CfgRegSafe`. -/
theorem compiledOptimized_cfgRegSafe (vk : VerifiedKernel) :
    CfgRegSafe vk.compiledOptimized.toSbCfg :=
  elideFallthrough_preserves_cfgRegSafe vk.compiled_cfgRegSafe

/-- Machine-checked proof that fallthrough elision preserves full bit-exact CFG semantics. -/
theorem compiledOptimized_bvExec_iff {W : Nat} [HwFp] (vk : VerifiedKernel)
    (st₀ stF : BvWaveState W) :
    BvCfgExec vk.compiled st₀ stF ↔ BvFallthroughCfgExec vk.compiledOptimized st₀ stF :=
  elideFallthrough_preserves_bvCfgExec vk.kernel st₀ stF

/-- Machine-checked proof that fallthrough elision preserves schedule-universal multi-wave CFG semantics. -/
theorem compiledOptimized_bvWgExec_iff {NW W : Nat} [HwFp] (vk : VerifiedKernel)
    (st₀ stF : BvWorkgroupState NW W) :
    BvWgExec vk.compiled st₀ stF ↔ BvWgFallthroughExec vk.compiledOptimized st₀ stF :=
  elideFallthrough_preserves_bvWgExec vk.kernel st₀ stF

/-- Machine-checked proof of zero scratch spill bytes in the optimized binary. -/
theorem compiledOptimized_zeroSpill (vk : VerifiedKernel) :
    vk.compiledOptimized.scratchBytes = 0 :=
  vk.compiled_zeroSpill

/-- Machine-checked proof that LDS usage in the optimized binary fits 64KB capacity. -/
theorem compiledOptimized_ldsFit (vk : VerifiedKernel) :
    vk.compiledOptimized.ldsBytes ≤ cdna3LdsBytesMax :=
  vk.compiled_ldsFit

theorem compiledOptimized_userSgprPad (vk : VerifiedKernel) : vk.compiledOptimized.userSgprPad = 0 :=
  rfl

/-- **The program that is encoded and emitted on gfx1100**: `vk.compiledOptimized` after the gfx1100
emission stage (`s_waitcnt_depctr`/`v_nop` hazard waits, user-SGPR prologue and padded
`USER_SGPR_COUNT`); identical to `vk.compiledOptimized` up to inserted identity instructions on other
targets. On every other target the encoded program is `VerifiedKernel.encoded`
(`cdna3FixNops vk.emitted`, adding the CDNA3 `s_nop` wait states). -/
def emitted (vk : VerifiedKernel) : Cdna3Program :=
  gfx11EmitStage vk.compiledOptimized

/-- The emitted program is free of the gfx11 software hazards (`VALUTransUse`, `WMMA` D→A/B/C) on
every CFG path from the entry, and a gfx1100 program runs in wave32. -/
theorem emitted_gfx11HazardSafe (vk : VerifiedKernel) : Gfx11HazardSafe vk.emitted :=
  gfx11EmitCheck_hazardSafe vk.emitProof

/-- The emitted program is free of the gfx11 software hazards along every instruction sequence a
wave actually executes under the hardware fall-through semantics (not only along `succs` paths). -/
theorem emitted_execHazardSafe [HwFp] (vk : VerifiedKernel) : Gfx11ExecHazardSafe vk.emitted :=
  gfx11EmitCheck_execHazardSafe vk.emitProof

/-- The emitted program passes the whole-program encoding check (operands restricted to those whose
meaning the model implements; verified encode/decode round trip). -/
theorem emitted_encode_ok (vk : VerifiedKernel) : OpLean.High.checkProgramEncodeBool vk.emitted = true :=
  gfx11EmitCheck_encode vk.emitProof

theorem emitted_kernarg (vk : VerifiedKernel) : vk.emitted.abi.kernargBytes < 2 ^ 32 :=
  gfx11EmitCheck_kernarg vk.emitProof

theorem emitted_wave (vk : VerifiedKernel) :
    vk.emitted.wavefrontSize = 32 ∨ vk.emitted.wavefrontSize = 64 :=
  gfx11EmitCheck_wave vk.emitProof

theorem emitted_cfgSafe (vk : VerifiedKernel) : CfgSafe vk.emitted.toSbCfg :=
  gfx11EmitStage_cfgSafe _ (gfx11EmitCheck_noEntry vk.emitProof) vk.compiledOptimized_cfgSafe

theorem emitted_cfgRegSafe (vk : VerifiedKernel) : CfgRegSafe vk.emitted.toSbCfg :=
  gfx11EmitStage_cfgRegSafe _ (gfx11EmitCheck_noEntry vk.emitProof) vk.compiledOptimized_cfgRegSafe

theorem emitted_fields (vk : VerifiedKernel) :
    vk.emitted.arch = vk.compiled.arch ∧ vk.emitted.wavefrontSize = vk.compiled.wavefrontSize ∧
    vk.emitted.abi = vk.compiled.abi ∧ vk.emitted.name = vk.compiled.name ∧
    vk.emitted.vgprCount = vk.compiled.vgprCount ∧ vk.emitted.agprCount = vk.compiled.agprCount ∧
    vk.emitted.sgprCount = vk.compiled.sgprCount ∧ vk.emitted.ldsBytes = vk.compiled.ldsBytes ∧
    vk.emitted.scratchBytes = vk.compiled.scratchBytes ∧
    vk.emitted.maxFlatWorkgroupSize = vk.compiled.maxFlatWorkgroupSize :=
  gfx11EmitStage_fields vk.compiledOptimized

theorem emitted_userSgprPad (vk : VerifiedKernel) :
    vk.emitted.userSgprPad = gfx11UserSgprPad vk.compiledOptimized :=
  gfx11EmitStage_userSgprPad _ rfl

/-- **`UserSGPRInit16Bug` is respected by the emitted program**: on gfx1100 wave32 the user SGPRs
(`2 + userSgprPad`, i.e. the descriptor's `USER_SGPR_COUNT`) plus the enabled workgroup-id system
SGPRs number exactly 16, as LLVM's `SIISelLowering::allocateSystemSGPRs` arranges. -/
theorem emitted_userSgprInit16 (vk : VerifiedKernel) :
    vk.emitted.arch = "gfx1100" → vk.emitted.wavefrontSize = 32 →
      2 + vk.emitted.userSgprPad + numWgIds vk.emitted.abi = 16 := by
  intro ha hw
  obtain ⟨harch, hwf, habi, _⟩ := vk.emitted_fields
  have hOa : vk.compiledOptimized.arch = vk.compiled.arch := rfl
  have hOw : vk.compiledOptimized.wavefrontSize = vk.compiled.wavefrontSize := rfl
  have hOb : vk.compiledOptimized.abi = vk.compiled.abi := rfl
  have ha' : vk.compiledOptimized.arch = "gfx1100" := by rw [hOa, ← harch]; exact ha
  have hw' : vk.compiledOptimized.wavefrontSize = 32 := by rw [hOw, ← hwf]; exact hw
  have hle : numWgIds vk.compiled.abi ≤ 3 := by
    unfold numWgIds; split <;> split <;> split <;> omega
  rw [vk.emitted_userSgprPad, habi]
  simp only [gfx11UserSgprPad, ha', hw', hOb, beq_self_eq_true, Bool.and_self, ↓reduceIte,
    if_true]
  omega

theorem emitted_zeroSpill (vk : VerifiedKernel) : vk.emitted.scratchBytes = 0 := by
  rw [(emitted_fields vk).2.2.2.2.2.2.2.2.1]; exact vk.compiled_zeroSpill

theorem emitted_ldsFit (vk : VerifiedKernel) : vk.emitted.ldsBytes ≤ cdna3LdsBytesMax := by
  rw [(emitted_fields vk).2.2.2.2.2.2.2.1]; exact vk.compiled_ldsFit

/-- **Emitted-program semantics (single wave).** Running the emitted program from the hardware
launch state (workgroup ids at `s[2 + userSgprPad …]`, as the padded descriptor requests) has
exactly the final states of running `vk.compiled` from `abiInitBvWaveState`.
*Trusted launch-state assumption:* like `abiInitBvWaveState`, `abiLaunchBvWaveState` models the
SGPRs the CP leaves undefined (here also the reserved user SGPRs `s[2 + #ids … 1 + userSgprPad]`,
loaded from `COMPUTE_USER_DATA_*`, which the driver does not set for these kernels) as zero; the
prologue only overwrites `s[2 …]` and zeroes the id registers it moved. -/
theorem emitted_bvExec_iff {W : Nat} [HwFp] (vk : VerifiedKernel) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (stF : BvWaveState W) :
    BvFallthroughCfgExec vk.emitted
        (abiLaunchBvWaveState vk.emitted.userSgprPad W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF ↔
      BvCfgExec vk.compiled (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF := by
  rw [vk.compiledOptimized_bvExec_iff]
  exact gfx11EmitStage_bvExec_iff vk.compiledOptimized rfl (gfx11EmitCheck_noEntry vk.emitProof)
    hbm kernarg wgX wgY wgZ stF

/-- **Emitted-program semantics (workgroup, schedule-universal).** -/
theorem emitted_bvWgExec_iff {NW W : Nat} [HwFp] (vk : VerifiedKernel) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (stF : BvWorkgroupState NW W) :
    BvWgFallthroughExec vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF ↔
      BvWgExec vk.compiled (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF := by
  rw [vk.compiledOptimized_bvWgExec_iff]
  exact gfx11EmitStage_bvWgExec_iff vk.compiledOptimized rfl (gfx11EmitCheck_noEntry vk.emitProof)
    hbm kernarg wgX wgY wgZ stF

end VerifiedKernel

end OpLean.Lang
