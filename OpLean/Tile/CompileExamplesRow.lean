/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ExamplesRow

/-!
# Row programs compile (`OpLean.Tile.CompileExamplesRow`)

`rmsNormRow256.compileR = some _` and `softmaxRow256.compileR = some _`: every gate of
`Prog.compileR` by kernel evaluation (one declaration per gate; the in-flight check of the lowered
kernel, including the cross-wave `crossOk` analysis, is evaluated directly).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false
set_option maxRecDepth 100000

/-! ## RMSNorm -/

/-- The elaborated RMSNorm row kernel. -/
def rmsRowHk : HKernel := rmsNormRow256.elabR.get rmsNormRow256_elabR_isSome

theorem rmsRow_elabR : rmsNormRow256.elabR = some rmsRowHk := by simp [rmsRowHk]

theorem rmsRow_sync :
    (checkSyncAuto (lowerHKernel rmsRowHk).arch emptyAbs (lowerHKernel rmsRowHk).body).isSome = true := by
  decide +kernel
theorem rmsRow_mixKernelOk : MixKernelOk rmsRowHk 8 = true := by decide +kernel
theorem rmsRow_defUse : progDefUseOk (compileKernel (lowerHKernel rmsRowHk)) = true := by decide +kernel
theorem rmsRow_phaseRace : phaseRaceCheck rmsRowHk 8 = true := by decide +kernel
theorem rmsRow_inflight : (lowerHKernel rmsRowHk).inflightCheck 8 32 = true := by decide +kernel
theorem rmsRow_cert : CertGates rmsRowHk :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

theorem rmsNormRow256_front : rmsNormRow256.front = true := by decide +kernel

theorem rmsNormRow256_compileR_isSome : rmsNormRow256.compileR.isSome = true :=
  Prog.compileR_isSome_of rmsNormRow256_front rmsRow_elabR rmsRow_sync
    (semGates_of rmsRow_mixKernelOk rmsRow_defUse rmsRow_phaseRace rmsRow_inflight) rmsRow_cert

/-- The compiled RMSNorm row kernel. -/
def rmsNormRowVk : VerifiedKernel := rmsNormRow256.compileR.get rmsNormRow256_compileR_isSome

theorem rmsNormRowVk_compileR : rmsNormRow256.compileR = some rmsNormRowVk := by simp [rmsNormRowVk]

/-! ## Softmax -/

/-- The elaborated softmax row kernel. -/
def smRowHk : HKernel := softmaxRow256.elabR.get softmaxRow256_elabR_isSome

theorem smRow_elabR : softmaxRow256.elabR = some smRowHk := by simp [smRowHk]

theorem smRow_sync :
    (checkSyncAuto (lowerHKernel smRowHk).arch emptyAbs (lowerHKernel smRowHk).body).isSome = true := by
  decide +kernel
theorem smRow_mixKernelOk : MixKernelOk smRowHk 8 = true := by decide +kernel
theorem smRow_defUse : progDefUseOk (compileKernel (lowerHKernel smRowHk)) = true := by decide +kernel
theorem smRow_phaseRace : phaseRaceCheck smRowHk 8 = true := by decide +kernel
theorem smRow_inflight : (lowerHKernel smRowHk).inflightCheck 8 32 = true := by decide +kernel
theorem smRow_cert : CertGates smRowHk :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

theorem softmaxRow256_front : softmaxRow256.front = true := by decide +kernel

theorem softmaxRow256_compileR_isSome : softmaxRow256.compileR.isSome = true :=
  Prog.compileR_isSome_of softmaxRow256_front smRow_elabR smRow_sync
    (semGates_of smRow_mixKernelOk smRow_defUse smRow_phaseRace smRow_inflight) smRow_cert

/-- The compiled softmax row kernel. -/
def softmaxRowVk : VerifiedKernel := softmaxRow256.compileR.get softmaxRow256_compileR_isSome

theorem softmaxRowVk_compileR : softmaxRow256.compileR = some softmaxRowVk := by simp [softmaxRowVk]

end OpLean.TileLang
