/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Verified

/-!
# The Encoded Program of a `VerifiedKernel` (`OpLean.Lang.VerifiedEncoded`)

`VerifiedKernel.encoded = cdna3FixNops vk.emitted` is the program the `.co` emitters encode
(`oplean emit-co`, `oplean emit-high-co`, `oplean_emit`). On gfx1100 it *is* `vk.emitted`
(`encoded_eq_emitted_of_gfx1100`). On every other target (encoded with the CDNA3 tables) it is
`vk.emitted` plus the `s_nop` wait states the CDNA3 hazards need, certified by
`VerifiedKernel.cdna3Proof`:

* `encoded_cdna3NopSafe`: free of the CDNA3 `s_nop` hazards along every CFG path, in the existing
  model (`CfgNopSafe`) and with LLVM wait-state counting (`CfgNopSafeL`);
* `encoded_encode_ok`: passes the whole-program encoding check;
* `encoded_bvExec_iff` / `encoded_bvWgExec_iff`: the same bit-exact single-wave / workgroup
  semantics as `vk.compiled` from the hardware launch state (the inserted `s_nop` are identities);
* `encoded_cfgSafe` / `encoded_cfgRegSafe` / `encoded_gfx11HazardSafe`: the scoreboard and gfx11
  hazard properties of `vk.emitted` carry over.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

namespace VerifiedKernel

/-- **The program that is encoded and emitted** (all targets). -/
def encoded (vk : VerifiedKernel) : Cdna3Program :=
  cdna3FixNops vk.emitted

theorem emitted_arch_eq_kernel (vk : VerifiedKernel) : vk.emitted.arch = vk.kernel.arch := by
  rw [vk.emitted_fields.1]; rfl

theorem encoded_fields (vk : VerifiedKernel) :
    vk.encoded.arch = vk.emitted.arch ∧ vk.encoded.wavefrontSize = vk.emitted.wavefrontSize ∧
    vk.encoded.abi = vk.emitted.abi ∧ vk.encoded.name = vk.emitted.name ∧
    vk.encoded.vgprCount = vk.emitted.vgprCount ∧ vk.encoded.agprCount = vk.emitted.agprCount ∧
    vk.encoded.sgprCount = vk.emitted.sgprCount ∧ vk.encoded.ldsBytes = vk.emitted.ldsBytes ∧
    vk.encoded.scratchBytes = vk.emitted.scratchBytes ∧
    vk.encoded.maxFlatWorkgroupSize = vk.emitted.maxFlatWorkgroupSize ∧
    vk.encoded.userSgprPad = vk.emitted.userSgprPad :=
  cdna3FixNops_fields vk.emitted

theorem encoded_arch_eq_kernel (vk : VerifiedKernel) : vk.encoded.arch = vk.kernel.arch := by
  rw [vk.encoded_fields.1, vk.emitted_arch_eq_kernel]

/-- The encoded program differs from `vk.emitted` only by inserted identity instructions. -/
theorem encoded_spec (vk : VerifiedKernel) :
    ∃ bs', vk.encoded = { vk.emitted with blocks := bs' } ∧ HzNopBlocks vk.emitted.blocks bs' :=
  cdna3FixNops_spec vk.emitted

theorem encoded_eq_emitted_of_gfx1100 (vk : VerifiedKernel) (h : vk.kernel.arch = "gfx1100") :
    vk.encoded = vk.emitted :=
  cdna3FixNops_eq_self_of_gfx1100 (by rw [vk.emitted_arch_eq_kernel]; exact h)

theorem cdna3EmitCheck_emitted (vk : VerifiedKernel) (h : vk.kernel.arch ≠ "gfx1100") :
    cdna3EmitCheck vk.emitted = true := by
  have hc := vk.cdna3Proof
  simp only [cdna3KernelEmitCheck, Bool.or_eq_true, beq_iff_eq] at hc
  rcases hc with hc | hc
  · exact absurd hc h
  · exact hc

/-- **CDNA3 wait-state safety of the encoded program**: every program encoded with the CDNA3
tables is free of the CDNA3 `s_nop` hazards along every CFG path (existing model and LLVM
counting). -/
theorem encoded_cdna3NopSafe (vk : VerifiedKernel) : Cdna3NopSafe vk.encoded := by
  intro harch
  have hk : vk.kernel.arch ≠ "gfx1100" := by
    rw [← vk.encoded_arch_eq_kernel]; exact harch
  exact cdna3EmitCheck_nopSafe (vk.cdna3EmitCheck_emitted hk) harch

/-- The encoded program passes the whole-program encoding check. -/
theorem encoded_encode_ok (vk : VerifiedKernel) :
    OpLean.High.checkProgramEncodeBool vk.encoded = true := by
  by_cases hk : vk.kernel.arch = "gfx1100"
  · rw [vk.encoded_eq_emitted_of_gfx1100 hk]; exact vk.emitted_encode_ok
  · exact cdna3EmitCheck_encode (vk.cdna3EmitCheck_emitted hk)

theorem encoded_cfgSafe (vk : VerifiedKernel) : CfgSafe vk.encoded.toSbCfg :=
  cdna3FixNops_cfgSafe vk.emitted_cfgSafe

theorem encoded_cfgRegSafe (vk : VerifiedKernel) : CfgRegSafe vk.encoded.toSbCfg :=
  cdna3FixNops_cfgRegSafe vk.emitted_cfgRegSafe

/-- The gfx11 hazard property carries over (on gfx1100 the encoded program is `vk.emitted`). -/
theorem encoded_gfx11HazardSafe (vk : VerifiedKernel) : Gfx11HazardSafe vk.encoded := by
  intro harch
  have hk : vk.kernel.arch = "gfx1100" := by rw [← vk.encoded_arch_eq_kernel]; exact harch
  rw [vk.encoded_eq_emitted_of_gfx1100 hk] at harch ⊢
  exact vk.emitted_gfx11HazardSafe harch

/-- **Encoded-program semantics (single wave)**: as `emitted_bvExec_iff`, for the encoded program. -/
theorem encoded_bvExec_iff {W : Nat} [HwFp] (vk : VerifiedKernel) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (stF : BvWaveState W) :
    BvFallthroughCfgExec vk.encoded
        (abiLaunchBvWaveState vk.encoded.userSgprPad W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF ↔
      BvCfgExec vk.compiled (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF := by
  rw [vk.encoded_fields.2.2.2.2.2.2.2.2.2.2, VerifiedKernel.encoded,
    cdna3FixNops_bvFallthroughCfgExec_iff]
  exact vk.emitted_bvExec_iff hbm kernarg wgX wgY wgZ stF

/-- **Encoded-program semantics (workgroup, schedule-universal).** -/
theorem encoded_bvWgExec_iff {NW W : Nat} [HwFp] (vk : VerifiedKernel)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (stF : BvWorkgroupState NW W) :
    BvWgFallthroughExec vk.encoded
        (abiLaunchBvWorkgroupState vk.encoded.userSgprPad NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF ↔
      BvWgExec vk.compiled (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF := by
  rw [vk.encoded_fields.2.2.2.2.2.2.2.2.2.2, VerifiedKernel.encoded,
    cdna3FixNops_bvWgFallthroughExec_iff]
  exact vk.emitted_bvWgExec_iff hbm kernarg wgX wgY wgZ stF

end VerifiedKernel

end OpLean.Lang
