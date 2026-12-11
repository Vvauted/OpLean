/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.CompileVec

/-!
# `rmsNorm256` and `softmax256` compile as written (`OpLean.Tile.CompileExamplesVec`)

The two validation programs of `OpLean.Tile.Examples` — 4 waves, row index `by`, rows of 256 `f32`
(2 words per lane), the zero-row-stride weight view of `rmsNorm256`, the `f32` max reduction of
`softmax256` — elaborate (`Prog.elabV`) and compile (`Prog.compileV = some _`); every gate of
the end-to-end theorem `Prog.compileV_sound` is checked by kernel evaluation (`decide +kernel`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false
set_option maxRecDepth 100000

theorem rmsNorm256_elabV_isSome : rmsNorm256.elabV.isSome = true := by decide +kernel
theorem softmax256_elabV_isSome : softmax256.elabV.isSome = true := by decide +kernel

/-! ## RMSNorm -/

/-- The elaborated RMSNorm kernel. -/
def rmsVHk : HKernel := rmsNorm256.elabV.get rmsNorm256_elabV_isSome

theorem rmsV_elabV : rmsNorm256.elabV = some rmsVHk := by simp [rmsVHk]

theorem rmsV_sync :
    (checkSyncAuto (lowerHKernel rmsVHk).arch emptyAbs (lowerHKernel rmsVHk).body).isSome = true := by
  decide +kernel
theorem rmsV_mixKernelOk : MixKernelOk rmsVHk 4 = true := by decide +kernel
theorem rmsV_defUse : progDefUseOk (compileKernel (lowerHKernel rmsVHk)) = true := by decide +kernel
theorem rmsV_phaseRace : phaseRaceCheck rmsVHk 4 = true := by decide +kernel
theorem rmsV_inflight : (lowerHKernel rmsVHk).inflightCheck 4 32 = true := by decide +kernel
theorem rmsV_cert : CertGates rmsVHk :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem rmsV_facts : VKernelFacts rmsVHk 4 := by decide +kernel

theorem rmsNorm256_front : rmsNorm256.front = true := by decide +kernel

theorem rmsNorm256_compileV_isSome : rmsNorm256.compileV.isSome = true :=
  Prog.compileV_isSome_of rmsNorm256_front rmsV_elabV rmsV_sync
    (semGates_of rmsV_mixKernelOk rmsV_defUse rmsV_phaseRace rmsV_inflight) rmsV_cert rmsV_facts

/-- The compiled RMSNorm kernel. -/
def rmsNorm256Vk : VerifiedKernel := rmsNorm256.compileV.get rmsNorm256_compileV_isSome

theorem rmsNorm256Vk_compileV : rmsNorm256.compileV = some rmsNorm256Vk := by simp [rmsNorm256Vk]

/-! ## Softmax -/

/-- The elaborated softmax kernel. -/
def smVHk : HKernel := softmax256.elabV.get softmax256_elabV_isSome

theorem smV_elabV : softmax256.elabV = some smVHk := by simp [smVHk]

theorem smV_sync :
    (checkSyncAuto (lowerHKernel smVHk).arch emptyAbs (lowerHKernel smVHk).body).isSome = true := by
  decide +kernel
theorem smV_mixKernelOk : MixKernelOk smVHk 4 = true := by decide +kernel
theorem smV_defUse : progDefUseOk (compileKernel (lowerHKernel smVHk)) = true := by decide +kernel
theorem smV_phaseRace : phaseRaceCheck smVHk 4 = true := by decide +kernel
theorem smV_inflight : (lowerHKernel smVHk).inflightCheck 4 32 = true := by decide +kernel
theorem smV_cert : CertGates smVHk :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem smV_facts : VKernelFacts smVHk 4 := by decide +kernel

theorem softmax256_front : softmax256.front = true := by decide +kernel

theorem softmax256_compileV_isSome : softmax256.compileV.isSome = true :=
  Prog.compileV_isSome_of softmax256_front smV_elabV smV_sync
    (semGates_of smV_mixKernelOk smV_defUse smV_phaseRace smV_inflight) smV_cert smV_facts

/-- The compiled softmax kernel. -/
def softmax256Vk : VerifiedKernel := softmax256.compileV.get softmax256_compileV_isSome

theorem softmax256Vk_compileV : softmax256.compileV = some softmax256Vk := by simp [softmax256Vk]

end OpLean.TileLang
