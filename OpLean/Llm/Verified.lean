/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Llm.Kernels

/-!
# Verified LLM lane kernels ()

For each emitted lane kernel instance:
* : functional correctness of the compiled program (, i.e. after
  ) from the AMDHSA initial state, for every kernarg buffer, HBM and workgroup id:
  the final HBM is the statement denotation (). Proved by the generic
  theorem  plus one  gate; no per-kernel proof.
* : the  bundle (sync, layout, ABI, realizability by ) whose
   is the functional theorem.
* : the emitted (fallthrough-elided)  certificate.
-/

@[expose] public section

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

variable [OpLean.Lang.HwFp]

/-- Functional specification of a lane kernel against a statement. -/
def LaneKernel.FunctionalSpec (k : LaneKernel) (s : LStmt) : Prop :=
  ∀ (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32),
    HKernelKernargMatches k.shell ptrs u32s kernarg →
    ∀ (hbm : BitVec 64 → BitVec 32) (wgX wgY wgZ : BitVec 32),
      ∃ stF : BvWaveState 32,
        BvCfgExec (compileKernel k.toGKernel)
          (abiInitBvWaveState 32 k.toGKernel.abi hbm kernarg wgX wgY wgZ) stF ∧
        stF.hbm = s.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbm

theorem LaneKernel.ofStmt_functional (name : String) (tensors : List TensorLayout)
    (u32Params : List String) (s : LStmt)
    (hwf : (LaneKernel.ofStmt name tensors u32Params s).stmtWf s = true) :
    (LaneKernel.ofStmt name tensors u32Params s).FunctionalSpec s :=
  fun ptrs u32s kernarg hka hbm wgX wgY wgZ =>
    LaneKernel.ofStmt_refines name tensors u32Params s hwf ptrs u32s kernarg hka hbm wgX wgY wgZ

-- packBf16
theorem packBf16_functional : packBf16LK.FunctionalSpec packBf16Stmt :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def packBf16Verified : VerifiedKernel :=
  buildVerifiedKernel packBf16LK.toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], packBf16LK.FunctionalSpec packBf16Stmt) (fun [HwFp] => packBf16_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem packBf16_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized packBf16Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt packBf16Verified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

-- swiglu
theorem swiglu_functional : swigluLK.FunctionalSpec swigluStmt :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def swigluVerified : VerifiedKernel :=
  buildVerifiedKernel swigluLK.toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], swigluLK.FunctionalSpec swigluStmt) (fun [HwFp] => swiglu_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem swiglu_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized swigluVerified noteBytes) :=
  verifiedKernel_elfCo_sound_opt swigluVerified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

-- rope
theorem rope_functional : ropeLK.FunctionalSpec ropeStmt :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def ropeVerified : VerifiedKernel :=
  buildVerifiedKernel ropeLK.toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], ropeLK.FunctionalSpec ropeStmt) (fun [HwFp] => rope_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem rope_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized ropeVerified noteBytes) :=
  verifiedKernel_elfCo_sound_opt ropeVerified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

-- resRmsNormC2
theorem resRmsNormC2_functional : (resRmsNormLK 2).FunctionalSpec (resRmsNormStmt 2) :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def resRmsNormC2Verified : VerifiedKernel :=
  buildVerifiedKernel (resRmsNormLK 2).toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], (resRmsNormLK 2).FunctionalSpec (resRmsNormStmt 2)) (fun [HwFp] => resRmsNormC2_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem resRmsNormC2_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized resRmsNormC2Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt resRmsNormC2Verified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

-- resRmsNormC10
theorem resRmsNormC10_functional : (resRmsNormLK 10).FunctionalSpec (resRmsNormStmt 10) :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def resRmsNormC10Verified : VerifiedKernel :=
  buildVerifiedKernel (resRmsNormLK 10).toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], (resRmsNormLK 10).FunctionalSpec (resRmsNormStmt 10)) (fun [HwFp] => resRmsNormC10_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem resRmsNormC10_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized resRmsNormC10Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt resRmsNormC10Verified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

-- causalSoftmaxC2
theorem causalSoftmaxC2_functional : (causalSoftmaxLK 2).FunctionalSpec (causalSoftmaxStmt 2) :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def causalSoftmaxC2Verified : VerifiedKernel :=
  buildVerifiedKernel (causalSoftmaxLK 2).toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], (causalSoftmaxLK 2).FunctionalSpec (causalSoftmaxStmt 2)) (fun [HwFp] => causalSoftmaxC2_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem causalSoftmaxC2_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized causalSoftmaxC2Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt causalSoftmaxC2Verified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

-- causalSoftmaxC4
theorem causalSoftmaxC4_functional : (causalSoftmaxLK 4).FunctionalSpec (causalSoftmaxStmt 4) :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def causalSoftmaxC4Verified : VerifiedKernel :=
  buildVerifiedKernel (causalSoftmaxLK 4).toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], (causalSoftmaxLK 4).FunctionalSpec (causalSoftmaxStmt 4)) (fun [HwFp] => causalSoftmaxC4_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem causalSoftmaxC4_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized causalSoftmaxC4Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt causalSoftmaxC4Verified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

-- causalSoftmaxC8
theorem causalSoftmaxC8_functional : (causalSoftmaxLK 8).FunctionalSpec (causalSoftmaxStmt 8) :=
  LaneKernel.ofStmt_functional _ _ _ _ (by decide +kernel)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def causalSoftmaxC8Verified : VerifiedKernel :=
  buildVerifiedKernel (causalSoftmaxLK 8).toGKernel 1 emptyAbs (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (∀ [HwFp], (causalSoftmaxLK 8).FunctionalSpec (causalSoftmaxStmt 8)) (fun [HwFp] => causalSoftmaxC8_functional)

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem causalSoftmaxC8_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized causalSoftmaxC8Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt causalSoftmaxC8Verified noteBytes (by decide +kernel) (by decide +kernel) (Or.inl rfl)

end OpLean.Llm
