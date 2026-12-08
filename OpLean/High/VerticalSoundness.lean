/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.ElfCoSound
public import OpLean.High.Refinement
public import OpLean.High.MatrixRefinement
public import OpLean.Lang.BarrierReduction
public import OpLean.High.MultiWaveMatrixRefinement
public import OpLean.High.BarrierBridge
public import OpLean.High.Examples

/-!
# End-to-End Vertical Soundness: `StrongIR → GKernel → EncodeSound → ELF64 .co` (`OpLean.High.VerticalSoundness`)

Closes the final vertical TCB seam from structured high-level `OpLean.High.HKernel` algorithms all
the way to the emitted AMDHSA ELF64 `.co` code-object bytes (`assembleAmdgpuCoBytes`):

1. **Decidable whole-program `EncodeSound` checkers & soundness** (`checkProgramEncodeBool`,
   `checkProgramEncodeBool_sound`): bridges `VerifiedKernel.compiled : Cdna3Program` to pure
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
-/

@[expose] public section

namespace OpLean.High

open OpLean.AMDGPU
open OpLean.Lang
open OpLean.High.Examples

-- ===========================================================================
-- 1. Computable Whole-Program Encoding Checkers & `EncodeSound` Bridges
-- ===========================================================================

@[inline] def checkGRegSpan512OkBool (r : GRegSpan) : Bool :=
  (r.kind == .sgpr && r.base < 106) || (r.kind != .sgpr && r.base < 256)

theorem checkGRegSpan512OkBool_sound {r : GRegSpan} (h : checkGRegSpan512OkBool r = true) :
    GRegSpan512Ok r := by
  unfold checkGRegSpan512OkBool at h
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, bne_iff_ne, ne_eq] at h
  exact h

@[inline] def checkGValuSrcOkBool : GValuSrc → Bool
  | .reg r => checkGRegSpan512OkBool r
  | .imm k => k ≤ 64

theorem checkGValuSrcOkBool_sound {s : GValuSrc} (h : checkGValuSrcOkBool s = true) :
    GValuSrcOk s := by
  cases s with
  | reg r => exact checkGRegSpan512OkBool_sound h
  | imm k => simpa [checkGValuSrcOkBool, GValuSrcOk] using h

@[inline] def checkValuVsrc1OkBool : GValuSrc → Bool
  | .reg r => r.kind == .vgpr && r.base < 256
  | .imm _ => false

theorem checkValuVsrc1OkBool_sound {s : GValuSrc} (h : checkValuVsrc1OkBool s = true) :
    ValuVsrc1Ok s := by
  cases s with
  | reg r => simpa [checkValuVsrc1OkBool, ValuVsrc1Ok] using h
  | imm _ => simp [checkValuVsrc1OkBool] at h

/-- Computable per-instruction RDNA3 (`gfx1100`) encodability checker. -/
def checkCdna3InstrRdna3OkBool (tbl : List (Nat × Nat)) (pc : Nat) : Cdna3Instr → Bool
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .vMfma .. => false
  | .globalLoad _ vdst vaddr saddr offset =>
      vdst.base < 256 && vaddr < 256 && saddr < 128 && offset < 4096
  | .globalStore _ vsrc vaddr saddr offset =>
      vsrc.base < 256 && vaddr < 256 && saddr < 128 && offset < 4096
  | .sLoad count sdst sbase offset =>
      sdst < 128 && sbase < 128 && offset < 2 ^ 21 && (count == 1 || count == 2 || count == 4)
  | .dsRead _ vdst addr_ offset => vdst.base < 256 && addr_ < 256 && offset < 65536
  | .dsWrite _ addr_ src offset => addr_ < 256 && src.base < 256 && offset < 65536
  | .dsSwizzle vdst addr_ offset => vdst.base < 256 && addr_ < 256 && offset < 65536
  | .vWmma m vdst srcA srcB accSrc =>
      (rdna3WmmaOpcode? m).isSome && vdst.base < 256 &&
      checkGRegSpan512OkBool srcA && checkGRegSpan512OkBool srcB && checkGRegSpan512OkBool accSrc
  | .vAlu op dst srcs =>
      dst.base < 256 &&
      checkGRegSpan512OkBool (srcs[0]?.getD (GRegSpan.v 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           (srcs[1]?.getD (GRegSpan.v 0)).kind == .vgpr && (srcs[1]?.getD (GRegSpan.v 0)).base < 256
       | .mulLo => checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0)) &&
           checkGRegSpan512OkBool (srcs[2]?.getD (GRegSpan.v 0)))
  | .vAluOp op dst srcs =>
      dst.base < 256 &&
      checkGValuSrcOkBool (srcs[0]?.getD (.imm 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => checkValuVsrc1OkBool (srcs[1]?.getD (.imm 0))
       | .mulLo => checkGValuSrcOkBool (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGValuSrcOkBool (srcs[1]?.getD (.imm 0)) &&
           checkGValuSrcOkBool (srcs[2]?.getD (.imm 0)))
  | .sMovB32 dst src0 => dst < 128 && src0 < 256
  | .sMovkI32 dst _ => dst < 128
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      dst < 128 && src0 < 256 && src1 < 256
  | .sAddImm1U32 dst src0 => dst < 128 && src0 < 256
  | .sAddImmU32 dst src0 imm | .sLshlB32 dst src0 imm => dst < 128 && src0 < 256 && imm ≤ 64
  | .sCmpLtU32 src0 src1 => src0 < 256 && src1 < 256
  | .sCmpLgZeroU32 src0 => src0 < 256
  | .sCbranchScc1 tgt | .sCbranchScc0 tgt | .sBranch tgt =>
      match lookupBlockPc tbl tgt with
      | some tp => (encodeBranchSimm16 pc tp).isSome
      | none => false
  | .sWaitcnt _ _ | .sWaitcntVscnt _ | .sBarrier | .sEndpgm | .sNop => true

/-- Computable per-instruction CDNA3 (`gfx942`) encodability checker. -/
def checkCdna3InstrCdna3OkBool (tbl : List (Nat × Nat)) (pc : Nat) : Cdna3Instr → Bool
  | .vWmma .. | .sWaitcntVscnt _ => false
  | .bufferLoad _ vdata vaddr srsrc soffset =>
      vdata.base < 256 && vaddr < 256 && srsrc < 128 && soffset < 256
  | .bufferLoadLds _ vaddr srsrc soffset _ =>
      vaddr < 256 && srsrc < 128 && soffset < 256
  | .bufferStore _ vdata vaddr srsrc soffset =>
      vdata.base < 256 && vaddr < 256 && srsrc < 128 && soffset < 256
  | .globalLoad _ vdst vaddr saddr _ => vdst.base < 256 && vaddr < 256 && saddr < 128
  | .globalStore _ vsrc vaddr saddr _ => vsrc.base < 256 && vaddr < 256 && saddr < 128
  | .sLoad _ sdst sbase offset => sdst < 128 && sbase < 128 && offset < 2 ^ 21
  | .dsRead _ vdst addr_ offset => vdst.base < 256 && addr_ < 256 && offset < 65536
  | .dsWrite _ addr_ src offset => addr_ < 256 && src.base < 256 && offset < 65536
  | .dsSwizzle vdst addr_ offset => vdst.base < 256 && addr_ < 256 && offset < 65536
  | .vMfma m vdst srcA srcB accSrc =>
      (cdna3MfmaOpcode? m).isSome && vdst.base < 256 &&
      checkGRegSpan512OkBool srcA && checkGRegSpan512OkBool srcB && checkGRegSpan512OkBool accSrc
  | .vAlu op dst srcs =>
      dst.base < 256 &&
      checkGRegSpan512OkBool (srcs[0]?.getD (GRegSpan.v 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => (srcs[1]?.getD (GRegSpan.v 0)).base < 256
       | .mulLo => checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0)) &&
           checkGRegSpan512OkBool (srcs[2]?.getD (GRegSpan.v 0)))
  | .vAluOp op dst srcs =>
      dst.base < 256 &&
      checkGValuSrcOkBool (srcs[0]?.getD (.imm 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => checkValuVsrc1OkBool (srcs[1]?.getD (.imm 0))
       | .mulLo => checkGValuSrcOkBool (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGValuSrcOkBool (srcs[1]?.getD (.imm 0)) &&
           checkGValuSrcOkBool (srcs[2]?.getD (.imm 0)))
  | .sMovB32 dst src0 => dst < 128 && src0 < 256
  | .sMovkI32 dst _ => dst < 128
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      dst < 128 && src0 < 256 && src1 < 256
  | .sAddImm1U32 dst src0 => dst < 128 && src0 < 256
  | .sAddImmU32 dst src0 imm | .sLshlB32 dst src0 imm => dst < 128 && src0 < 256 && imm < 128
  | .sCmpLtU32 src0 src1 => src0 < 256 && src1 < 256
  | .sCmpLgZeroU32 src0 => src0 < 256
  | .sCbranchScc1 tgt | .sCbranchScc0 tgt | .sBranch tgt =>
      match lookupBlockPc tbl tgt with
      | some tp => (encodeBranchSimm16 pc tp).isSome
      | none => false
  | .sWaitcnt _ _ | .sBarrier | .sEndpgm | .sNop => true

private theorem isSome_eq_exists {α : Type*} {o : Option α} (h : o.isSome = true) :
    ∃ x, o = some x := by
  cases o with
  | none => cases h
  | some x => exact ⟨x, rfl⟩

theorem checkCdna3InstrRdna3OkBool_sound (tbl : List (Nat × Nat)) (pc : Nat) (ins : Cdna3Instr)
    (h : checkCdna3InstrRdna3OkBool tbl pc ins = true) :
    ∃ tp? w,
      (match branchTargetId? ins with
       | some tgt => ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp? = some tp
       | none => tp? = none) ∧
      Cdna3InstrRdna3Ok pc tp? ins ∧
      lowerCdna3InstrRdna3 pc tp? ins = some w := by
  cases ins with
  | bufferLoad _ _ _ _ _ => simp [checkCdna3InstrRdna3OkBool] at h
  | bufferLoadLds _ _ _ _ _ => simp [checkCdna3InstrRdna3OkBool] at h
  | bufferStore _ _ _ _ _ => simp [checkCdna3InstrRdna3OkBool] at h
  | vMfma _ _ _ _ _ => simp [checkCdna3InstrRdna3OkBool] at h
  | globalLoad _ vdst vaddr saddr _ | globalStore _ vdst vaddr saddr _ =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩, rfl⟩
  | sLoad _ sdst sbase offset =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq,
        decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1.1, h.1.1.2, h.1.2, by rcases h.2 with (h | h) | h <;> simp [h]⟩, rfl⟩
  | dsRead _ vdst addr_ offset | dsWrite _ vdst addr_ offset =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | dsSwizzle vdst addr_ offset =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | vWmma m vdst srcA srcB accSrc =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases h with ⟨⟨⟨⟨hm, hvd⟩, hA⟩, hB⟩, hC⟩
      obtain ⟨op, hop⟩ := isSome_eq_exists hm
      exact ⟨none, .vop3p op vdst.base 0 0 0 0 (encodeSrc512Spec srcA)
        (encodeSrc512Spec srcB) (encodeSrc512Spec accSrc) 0, rfl,
        ⟨hm, hvd, checkGRegSpan512OkBool_sound hA,
          checkGRegSpan512OkBool_sound hB, checkGRegSpan512OkBool_sound hC⟩,
        by simp [lowerCdna3InstrRdna3, hop]⟩
  | vAlu op dst srcs =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases h with ⟨⟨hdst, hs0⟩, hrest⟩
      have hOk : Cdna3InstrRdna3Ok pc none (.vAlu op dst srcs) := by
        refine ⟨hdst, checkGRegSpan512OkBool_sound hs0, ?_⟩
        cases op <;> simp_all [checkGRegSpan512OkBool_sound]
      cases op <;> exact ⟨none, _, rfl, hOk, rfl⟩
  | vAluOp op dst srcs =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases h with ⟨⟨hdst, hs0⟩, hrest⟩
      have hOk : Cdna3InstrRdna3Ok pc none (.vAluOp op dst srcs) := by
        refine ⟨hdst, checkGValuSrcOkBool_sound hs0, ?_⟩
        cases op <;> simp_all [checkGValuSrcOkBool_sound, checkValuVsrc1OkBool_sound]
      cases op <;> exact ⟨none, _, rfl, hOk, rfl⟩
  | sMovB32 dst src0 =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sMovkI32 dst _ =>
      simp only [checkCdna3InstrRdna3OkBool, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sAddU32 dst src0 src1 | sSubU32 dst src0 src1 | sMulI32 dst src0 src1 =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | sAddImm1U32 dst src0 =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sAddImmU32 dst src0 imm | sLshlB32 dst src0 imm =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | sCmpLtU32 src0 src1 =>
      simp only [checkCdna3InstrRdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sCmpLgZeroU32 src0 =>
      simp only [checkCdna3InstrRdna3OkBool, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sCbranchScc1 tgt =>
      unfold checkCdna3InstrRdna3OkBool at h
      cases hlk : lookupBlockPc tbl tgt with
      | none => simp [hlk] at h
      | some tp =>
          simp only [hlk] at h
          obtain ⟨raw, hraw⟩ := isSome_eq_exists h
          exact ⟨some tp, .sopp 34 raw, ⟨tp, hlk, rfl⟩, ⟨tp, raw, rfl, hraw⟩, by
            simp [lowerCdna3InstrRdna3, hraw]⟩
  | sCbranchScc0 tgt =>
      unfold checkCdna3InstrRdna3OkBool at h
      cases hlk : lookupBlockPc tbl tgt with
      | none => simp [hlk] at h
      | some tp =>
          simp only [hlk] at h
          obtain ⟨raw, hraw⟩ := isSome_eq_exists h
          exact ⟨some tp, .sopp 33 raw, ⟨tp, hlk, rfl⟩, ⟨tp, raw, rfl, hraw⟩, by
            simp [lowerCdna3InstrRdna3, hraw]⟩
  | sBranch tgt =>
      unfold checkCdna3InstrRdna3OkBool at h
      cases hlk : lookupBlockPc tbl tgt with
      | none => simp [hlk] at h
      | some tp =>
          simp only [hlk] at h
          obtain ⟨raw, hraw⟩ := isSome_eq_exists h
          exact ⟨some tp, .sopp 32 raw, ⟨tp, hlk, rfl⟩, ⟨tp, raw, rfl, hraw⟩, by
            simp [lowerCdna3InstrRdna3, hraw]⟩
  | sWaitcnt _ _ => exact ⟨none, _, rfl, trivial, rfl⟩
  | sWaitcntVscnt _ => exact ⟨none, _, rfl, trivial, rfl⟩
  | sBarrier => exact ⟨none, _, rfl, trivial, rfl⟩
  | sEndpgm => exact ⟨none, _, rfl, trivial, rfl⟩
  | sNop => exact ⟨none, _, rfl, trivial, rfl⟩

theorem checkCdna3InstrCdna3OkBool_sound (tbl : List (Nat × Nat)) (pc : Nat) (ins : Cdna3Instr)
    (h : checkCdna3InstrCdna3OkBool tbl pc ins = true) :
    ∃ tp? w,
      (match branchTargetId? ins with
       | some tgt => ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp? = some tp
       | none => tp? = none) ∧
      Cdna3InstrCdna3Ok pc tp? ins ∧
      lowerCdna3InstrCdna3 pc tp? ins = some w := by
  cases ins with
  | vWmma _ _ _ _ _ => simp [checkCdna3InstrCdna3OkBool] at h
  | sWaitcntVscnt _ => simp [checkCdna3InstrCdna3OkBool] at h
  | bufferLoad _ vdata vaddr srsrc soffset | bufferStore _ vdata vaddr srsrc soffset =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩, rfl⟩
  | bufferLoadLds _ vaddr srsrc soffset _ =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | globalLoad _ vdst vaddr saddr _ | globalStore _ vdst vaddr saddr _ =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | sLoad _ sdst sbase offset =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | dsRead _ vdst addr_ offset | dsWrite _ vdst addr_ offset =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | dsSwizzle vdst addr_ offset =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | vMfma m vdst srcA srcB accSrc =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases h with ⟨⟨⟨⟨hm, hvd⟩, hA⟩, hB⟩, hC⟩
      obtain ⟨op, hop⟩ := isSome_eq_exists hm
      exact ⟨none, .vop3pMfma op vdst.base 0 0 (if vdst.kind == .agpr then 1 else 0)
        (encodeSrc512Spec srcA) (encodeSrc512Spec srcB) (encodeSrc512Spec accSrc)
        ((if srcA.kind == .agpr then 1 else 0) ||| (if srcB.kind == .agpr then 2 else 0)) 0,
        rfl, ⟨hm, hvd, checkGRegSpan512OkBool_sound hA,
          checkGRegSpan512OkBool_sound hB, checkGRegSpan512OkBool_sound hC⟩,
        by simp [lowerCdna3InstrCdna3, hop]⟩
  | vAlu op dst srcs =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases h with ⟨⟨hdst, hs0⟩, hrest⟩
      have hOk : Cdna3InstrCdna3Ok pc none (.vAlu op dst srcs) := by
        refine ⟨hdst, checkGRegSpan512OkBool_sound hs0, ?_⟩
        cases op <;> simp_all [checkGRegSpan512OkBool_sound]
      cases op <;> exact ⟨none, _, rfl, hOk, rfl⟩
  | vAluOp op dst srcs =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases h with ⟨⟨hdst, hs0⟩, hrest⟩
      have hOk : Cdna3InstrCdna3Ok pc none (.vAluOp op dst srcs) := by
        refine ⟨hdst, checkGValuSrcOkBool_sound hs0, ?_⟩
        cases op <;> simp_all [checkGValuSrcOkBool_sound, checkValuVsrc1OkBool_sound]
      cases op <;> exact ⟨none, _, rfl, hOk, rfl⟩
  | sMovB32 dst src0 =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sMovkI32 dst _ =>
      simp only [checkCdna3InstrCdna3OkBool, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sAddU32 dst src0 src1 | sSubU32 dst src0 src1 | sMulI32 dst src0 src1 =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | sAddImm1U32 dst src0 =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sAddImmU32 dst src0 imm | sLshlB32 dst src0 imm =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | sCmpLtU32 src0 src1 =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sCmpLgZeroU32 src0 =>
      simp only [checkCdna3InstrCdna3OkBool, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, h, rfl⟩
  | sCbranchScc1 tgt =>
      unfold checkCdna3InstrCdna3OkBool at h
      cases hlk : lookupBlockPc tbl tgt with
      | none => simp [hlk] at h
      | some tp =>
          simp only [hlk] at h
          obtain ⟨raw, hraw⟩ := isSome_eq_exists h
          exact ⟨some tp, .sopp 5 raw, ⟨tp, hlk, rfl⟩, ⟨tp, raw, rfl, hraw⟩, by
            simp [lowerCdna3InstrCdna3, hraw]⟩
  | sCbranchScc0 tgt =>
      unfold checkCdna3InstrCdna3OkBool at h
      cases hlk : lookupBlockPc tbl tgt with
      | none => simp [hlk] at h
      | some tp =>
          simp only [hlk] at h
          obtain ⟨raw, hraw⟩ := isSome_eq_exists h
          exact ⟨some tp, .sopp 4 raw, ⟨tp, hlk, rfl⟩, ⟨tp, raw, rfl, hraw⟩, by
            simp [lowerCdna3InstrCdna3, hraw]⟩
  | sBranch tgt =>
      unfold checkCdna3InstrCdna3OkBool at h
      cases hlk : lookupBlockPc tbl tgt with
      | none => simp [hlk] at h
      | some tp =>
          simp only [hlk] at h
          obtain ⟨raw, hraw⟩ := isSome_eq_exists h
          exact ⟨some tp, .sopp 2 raw, ⟨tp, hlk, rfl⟩, ⟨tp, raw, rfl, hraw⟩, by
            simp [lowerCdna3InstrCdna3, hraw]⟩
  | sWaitcnt _ _ | sBarrier | sEndpgm | sNop =>
      exact ⟨none, _, rfl, trivial, rfl⟩

def checkInstrsRdna3OkBool (tbl : List (Nat × Nat)) : Nat → List Cdna3Instr → Bool
  | _, [] => true
  | pc, ins :: rest =>
      if checkCdna3InstrRdna3OkBool tbl pc ins then
        let tp? := match branchTargetId? ins with
          | some tgt => lookupBlockPc tbl tgt
          | none => none
        match lowerCdna3InstrRdna3 pc tp? ins with
        | some w => checkInstrsRdna3OkBool tbl (pc + w.byteSize) rest
        | none => false
      else false

def checkBlocksRdna3OkBool (tbl : List (Nat × Nat)) : Nat → List Cdna3Block → Bool
  | _, [] => true
  | pc, blk :: rest =>
      if checkInstrsRdna3OkBool tbl pc blk.instrs then
        match lowerInstrsRdna3 tbl pc blk.instrs with
        | some (_, pcNext) => checkBlocksRdna3OkBool tbl pcNext rest
        | none => false
      else false

private theorem encodeBranchSimm16_isSome_of_bounds {pc target : Nat}
    (hpc4 : pc % 4 = 0) (ht4 : target % 4 = 0)
    (hpc : pc < 131072) (ht : target < 131072) :
    (encodeBranchSimm16 pc target).isSome = true := by
  unfold encodeBranchSimm16
  dsimp only
  split_ifs <;> simp_all <;> omega

/-- O(1) constructor-only RDNA3 instruction byte-size lookup avoiding full word allocation. -/
def rdna3InstrByteSizeFast : Cdna3Instr → Option Nat
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .vMfma .. => none
  | .globalLoad .. | .globalStore .. | .sLoad .. | .dsRead .. | .dsWrite .. | .dsSwizzle .. => some 8
  | .vWmma m .. => if (rdna3WmmaOpcode? m).isSome then some 8 else none
  | .vAlu op .. | .vAluOp op .. =>
      match op with
      | .mov | .exp | .frcp | .add | .fadd | .fsub | .fmul | .fmax
      | .xor | .and_ | .shr | .shl => some 4
      | .mulLo | .fma | .perm | .lshlAdd | .madU24 => some 8
  | .sMovB32 .. | .sMovkI32 .. | .sAddU32 .. | .sAddImm1U32 .. | .sAddImmU32 ..
  | .sSubU32 .. | .sMulI32 .. | .sLshlB32 .. | .sCmpLtU32 .. | .sCmpLgZeroU32 ..
  | .sCbranchScc1 .. | .sCbranchScc0 .. | .sBranch ..
  | .sWaitcnt .. | .sWaitcntVscnt .. | .sBarrier | .sEndpgm | .sNop => some 4

private theorem rdna3InstrByteSizeFast_eq (ins : Cdna3Instr) :
    rdna3InstrByteSizeFast ins = rdna3InstrByteSize ins := by
  cases ins <;> simp [rdna3InstrByteSizeFast, rdna3InstrByteSize, lowerCdna3InstrRdna3, Rdna3DecodedWord.byteSize] <;>
    first
    | simp [encodeBranchSimm16]
    | (rename_i m _ _ _ _; cases rdna3WmmaOpcode? m <;> rfl)
    | (rename_i op _ _; cases op <;> rfl)

private theorem rdna3InstrByteSizeFast_mod4 {ins : Cdna3Instr} {sz : Nat}
    (h : rdna3InstrByteSizeFast ins = some sz) : sz % 4 = 0 ∧ 0 < sz := by
  cases ins <;> simp [rdna3InstrByteSizeFast] at h <;>
    first
    | (subst h; decide)
    | (rcases h with ⟨_, rfl⟩; decide)
    | (rename_i op _ _; cases op <;> simp at h <;> subst h <;> decide)

private theorem lowerCdna3InstrRdna3_byteSize {pc : Nat} {tp? : Option Nat}
    {ins : Cdna3Instr} {w : Rdna3DecodedWord}
    (h : lowerCdna3InstrRdna3 pc tp? ins = some w) :
    rdna3InstrByteSizeFast ins = some w.byteSize := by
  cases ins <;> simp [lowerCdna3InstrRdna3] at h <;>
    first
    | (subst h; rfl)
    | (rcases h with ⟨_, hop, rfl⟩; simp [rdna3InstrByteSizeFast, hop, Rdna3DecodedWord.byteSize])
    | (rename_i op _ _; cases op <;> simp at h <;> subst h <;> rfl)
    | (cases tp? with
       | none => simp at h
       | some _ => simp only [Option.bind_some, Option.map_eq_some_iff] at h; rcases h with ⟨_, _, rfl⟩; rfl)

/-- O(1) instruction encodability check independent of branch-target offset table. -/
def checkCdna3InstrRdna3Linear : Cdna3Instr → Bool
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .vMfma .. => false
  | .globalLoad _ vdst vaddr saddr offset =>
      vdst.base < 256 && vaddr < 256 && saddr < 128 && offset < 4096
  | .globalStore _ vsrc vaddr saddr offset =>
      vsrc.base < 256 && vaddr < 256 && saddr < 128 && offset < 4096
  | .sLoad count sdst sbase offset =>
      sdst < 128 && sbase < 128 && offset < 2 ^ 21 && (count == 1 || count == 2 || count == 4)
  | .dsRead _ vdst addr_ offset => vdst.base < 256 && addr_ < 256 && offset < 65536
  | .dsWrite _ addr_ src offset => addr_ < 256 && src.base < 256 && offset < 65536
  | .dsSwizzle vdst addr_ offset => vdst.base < 256 && addr_ < 256 && offset < 65536
  | .vWmma m vdst srcA srcB accSrc =>
      (rdna3WmmaOpcode? m).isSome && vdst.base < 256 &&
      checkGRegSpan512OkBool srcA && checkGRegSpan512OkBool srcB && checkGRegSpan512OkBool accSrc
  | .vAlu op dst srcs =>
      dst.base < 256 &&
      checkGRegSpan512OkBool (srcs[0]?.getD (GRegSpan.v 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           (srcs[1]?.getD (GRegSpan.v 0)).kind == .vgpr && (srcs[1]?.getD (GRegSpan.v 0)).base < 256
       | .mulLo => checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0)) &&
           checkGRegSpan512OkBool (srcs[2]?.getD (GRegSpan.v 0)))
  | .vAluOp op dst srcs =>
      dst.base < 256 &&
      checkGValuSrcOkBool (srcs[0]?.getD (.imm 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => checkValuVsrc1OkBool (srcs[1]?.getD (.imm 0))
       | .mulLo => checkGValuSrcOkBool (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGValuSrcOkBool (srcs[1]?.getD (.imm 0)) &&
           checkGValuSrcOkBool (srcs[2]?.getD (.imm 0)))
  | .sMovB32 dst src0 => dst < 128 && src0 < 256
  | .sMovkI32 dst _ => dst < 128
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      dst < 128 && src0 < 256 && src1 < 256
  | .sAddImm1U32 dst src0 => dst < 128 && src0 < 256
  | .sAddImmU32 dst src0 imm | .sLshlB32 dst src0 imm => dst < 128 && src0 < 256 && imm ≤ 64
  | .sCmpLtU32 src0 src1 => src0 < 256 && src1 < 256
  | .sCmpLgZeroU32 src0 => src0 < 256
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ => true
  | .sWaitcnt _ _ | .sWaitcntVscnt _ | .sBarrier | .sEndpgm | .sNop => true

def checkInstrsLinearRdna3 (pc maxTgt : Nat) : List Cdna3Instr → Option (Nat × Nat)
  | [] => some (pc, maxTgt)
  | ins :: rest =>
      if checkCdna3InstrRdna3Linear ins then
        let maxTgt' := match branchTargetId? ins with
          | some tgt => max maxTgt (tgt + 1)
          | none => maxTgt
        match rdna3InstrByteSizeFast ins with
        | some sz => checkInstrsLinearRdna3 (pc + sz) maxTgt' rest
        | none => none
      else none

def checkBlocksLinearRdna3 (nextId pc maxTgt : Nat) : List Cdna3Block → Option (Nat × Nat)
  | [] => if maxTgt ≤ nextId && pc < 131072 then some (nextId, pc) else none
  | blk :: rest =>
      if blk.id == nextId then
        match checkInstrsLinearRdna3 pc maxTgt blk.instrs with
        | some (pcNext, maxTgt') => checkBlocksLinearRdna3 (nextId + 1) pcNext maxTgt' rest
        | none => none
      else none

def checkProgramRdna3EncodeBool (prog : Cdna3Program) : Bool :=
  match checkBlocksLinearRdna3 0 0 0 prog.blocks with
  | some _ => true
  | none =>
      match computeBlockPcsPure rdna3InstrByteSize prog.blocks with
      | some tbl =>
          checkBlocksRdna3OkBool tbl 0 prog.blocks &&
          (lowerBlocksRdna3 tbl 0 prog.blocks).isSome
      | none => false

def checkInstrsCdna3OkBool (tbl : List (Nat × Nat)) : Nat → List Cdna3Instr → Bool
  | _, [] => true
  | pc, ins :: rest =>
      if checkCdna3InstrCdna3OkBool tbl pc ins then
        let tp? := match branchTargetId? ins with
          | some tgt => lookupBlockPc tbl tgt
          | none => none
        match lowerCdna3InstrCdna3 pc tp? ins with
        | some w => checkInstrsCdna3OkBool tbl (pc + w.byteSize) rest
        | none => false
      else false

def checkBlocksCdna3OkBool (tbl : List (Nat × Nat)) : Nat → List Cdna3Block → Bool
  | _, [] => true
  | pc, blk :: rest =>
      if checkInstrsCdna3OkBool tbl pc blk.instrs then
        match lowerInstrsCdna3 tbl pc blk.instrs with
        | some (_, pcNext) => checkBlocksCdna3OkBool tbl pcNext rest
        | none => false
      else false

def checkProgramCdna3EncodeBool (prog : Cdna3Program) : Bool :=
  match computeBlockPcsPure cdna3InstrByteSizePure prog.blocks with
  | some tbl =>
      checkBlocksCdna3OkBool tbl 0 prog.blocks &&
      (lowerBlocksCdna3 tbl 0 prog.blocks).isSome
  | none => false

/-- Unified computable whole-program encoding checker (`gfx1100` RDNA3 or `gfx942` CDNA3). -/
def checkProgramEncodeBool (prog : Cdna3Program) : Bool :=
  if prog.arch == "gfx1100" then checkProgramRdna3EncodeBool prog
  else checkProgramCdna3EncodeBool prog

private theorem checkInstrsRdna3OkBool_sound (tbl : List (Nat × Nat)) (pc : Nat)
    (instrs : List Cdna3Instr)
    (h : checkInstrsRdna3OkBool tbl pc instrs = true) :
    InstrsRdna3Ok tbl pc instrs ∧ ∃ ws pcEnd, lowerInstrsRdna3 tbl pc instrs = some (ws, pcEnd) := by
  induction instrs generalizing pc with
  | nil => exact ⟨trivial, [], pc, rfl⟩
  | cons ins rest ih =>
      unfold checkInstrsRdna3OkBool at h
      split at h
      · next hHead =>
        obtain ⟨tp?, w₀, htp, hOk, hLw⟩ := checkCdna3InstrRdna3OkBool_sound tbl pc ins hHead
        have htpMatch : (match branchTargetId? ins with
            | some tgt => lookupBlockPc tbl tgt
            | none => none) = tp? := by
          cases hbr : branchTargetId? ins
          · rw [hbr] at htp; exact htp.symm
          · rename_i tgt
            rw [hbr] at htp
            obtain ⟨tp, hlk, hEq⟩ := htp
            simp only [hlk, hEq]
        simp only [htpMatch, hLw] at h
        obtain ⟨hRestOk, wsRest, pcEnd, hRestLow⟩ := ih (pc + w₀.byteSize) h
        refine ⟨⟨tp?, w₀, htp, hOk, hLw, hRestOk⟩, w₀ :: wsRest, pcEnd, ?_⟩
        unfold lowerInstrsRdna3
        cases hbr : branchTargetId? ins <;> rw [hbr] at htp
        · subst htp; simp [hLw, hRestLow]
        · obtain ⟨tp, hlk, hEq⟩ := htp
          subst hEq; simp [hlk, hLw, hRestLow]
      · cases h

private theorem checkBlocksRdna3OkBool_sound (tbl : List (Nat × Nat)) (pc : Nat)
    (blks : List Cdna3Block)
    (h : checkBlocksRdna3OkBool tbl pc blks = true) :
    BlocksRdna3Ok tbl pc blks := by
  induction blks generalizing pc with
  | nil => exact trivial
  | cons blk rest ih =>
      unfold checkBlocksRdna3OkBool at h
      split at h
      · next hIns =>
        obtain ⟨hInsOk, ws1, pcNext, hLw⟩ := checkInstrsRdna3OkBool_sound tbl pc blk.instrs hIns
        rw [hLw] at h
        refine ⟨hInsOk, ?_⟩
        rw [hLw]
        exact ih pcNext h
      · cases h

private theorem checkInstrsCdna3OkBool_sound (tbl : List (Nat × Nat)) (pc : Nat)
    (instrs : List Cdna3Instr)
    (h : checkInstrsCdna3OkBool tbl pc instrs = true) :
    InstrsCdna3Ok tbl pc instrs ∧ ∃ ws pcEnd, lowerInstrsCdna3 tbl pc instrs = some (ws, pcEnd) := by
  induction instrs generalizing pc with
  | nil => exact ⟨trivial, [], pc, rfl⟩
  | cons ins rest ih =>
      unfold checkInstrsCdna3OkBool at h
      split at h
      · next hHead =>
        obtain ⟨tp?, w₀, htp, hOk, hLw⟩ := checkCdna3InstrCdna3OkBool_sound tbl pc ins hHead
        have htpMatch : (match branchTargetId? ins with
            | some tgt => lookupBlockPc tbl tgt
            | none => none) = tp? := by
          cases hbr : branchTargetId? ins
          · rw [hbr] at htp; exact htp.symm
          · rename_i tgt
            rw [hbr] at htp
            obtain ⟨tp, hlk, hEq⟩ := htp
            simp only [hlk, hEq]
        simp only [htpMatch, hLw] at h
        obtain ⟨hRestOk, wsRest, pcEnd, hRestLow⟩ := ih (pc + w₀.byteSize) h
        refine ⟨⟨tp?, w₀, htp, hOk, hLw, hRestOk⟩, w₀ :: wsRest, pcEnd, ?_⟩
        unfold lowerInstrsCdna3
        cases hbr : branchTargetId? ins <;> rw [hbr] at htp
        · subst htp; simp [hLw, hRestLow]
        · obtain ⟨tp, hlk, hEq⟩ := htp
          subst hEq; simp [hlk, hLw, hRestLow]
      · cases h

private theorem checkBlocksCdna3OkBool_sound (tbl : List (Nat × Nat)) (pc : Nat)
    (blks : List Cdna3Block)
    (h : checkBlocksCdna3OkBool tbl pc blks = true) :
    BlocksCdna3Ok tbl pc blks := by
  induction blks generalizing pc with
  | nil => exact trivial
  | cons blk rest ih =>
      unfold checkBlocksCdna3OkBool at h
      split at h
      · next hIns =>
        obtain ⟨hInsOk, ws1, pcNext, hLw⟩ := checkInstrsCdna3OkBool_sound tbl pc blk.instrs hIns
        rw [hLw] at h
        refine ⟨hInsOk, ?_⟩
        rw [hLw]
        exact ih pcNext h
      · cases h

private theorem checkInstrsLinearRdna3_info (pc maxTgt : Nat) (instrs : List Cdna3Instr)
    {pcEnd maxTgt' : Nat} (h : checkInstrsLinearRdna3 pc maxTgt instrs = some (pcEnd, maxTgt')) :
    maxTgt ≤ maxTgt' ∧
    ∃ sz, instrListByteSize rdna3InstrByteSizeFast instrs = some sz ∧ pcEnd = pc + sz ∧ sz % 4 = 0 := by
  induction instrs generalizing pc maxTgt with
  | nil =>
      simp [checkInstrsLinearRdna3] at h
      rcases h with ⟨rfl, rfl⟩
      exact ⟨le_rfl, 0, rfl, rfl, rfl⟩
  | cons ins rest ih =>
      unfold checkInstrsLinearRdna3 at h
      split at h
      · next hLin =>
        dsimp only at h
        cases hsz : rdna3InstrByteSizeFast ins with
        | none => simp [hsz] at h
        | some sz =>
            simp only [hsz] at h
            obtain ⟨hMax, sr, hSr, hPcEnd, hSr4⟩ := ih _ _ h
            obtain ⟨hSz4, _⟩ := rdna3InstrByteSizeFast_mod4 hsz
            refine ⟨le_trans ?_ hMax, sz + sr, ?_, ?_, ?_⟩
            · cases branchTargetId? ins <;> simp [Nat.le_max_left]
            · simp [instrListByteSize, hsz, hSr]
            · omega
            · omega
      · cases h

private theorem checkBlocksLinearRdna3_info (nextId pc maxTgt : Nat) (blks : List Cdna3Block)
    {totalIds totalPc : Nat} (h : checkBlocksLinearRdna3 nextId pc maxTgt blks = some (totalIds, totalPc))
    (hpc4 : pc % 4 = 0) :
    maxTgt ≤ totalIds ∧ totalPc < 131072 ∧ pc ≤ totalPc ∧
    ∃ tbl, computeBlockPcsAux rdna3InstrByteSizeFast pc blks = some tbl ∧
      ∀ tgt, nextId ≤ tgt → tgt < totalIds →
        ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp % 4 = 0 ∧ tp < 131072 := by
  induction blks generalizing nextId pc maxTgt with
  | nil =>
      unfold checkBlocksLinearRdna3 at h
      split at h
      · next hBnd =>
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hBnd
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        exact ⟨hBnd.1, hBnd.2, le_rfl, [], rfl, fun tgt h1 h2 => by omega⟩
      · cases h
  | cons blk rest ih =>
      unfold checkBlocksLinearRdna3 at h
      split at h
      · next hId =>
        simp only [beq_iff_eq] at hId
        cases hIns : checkInstrsLinearRdna3 pc maxTgt blk.instrs with
        | none => simp [hIns] at h
        | some res =>
            rcases res with ⟨pcNext, maxTgt'⟩
            simp only [hIns] at h
            obtain ⟨hMax', sz, hSz, hPcNext, hSz4⟩ := checkInstrsLinearRdna3_info pc maxTgt blk.instrs hIns
            have hNext4 : pcNext % 4 = 0 := by omega
            obtain ⟨hTotMax, hTotPc, hPcLe, tblTail, hTblTail, hLookupTail⟩ :=
              ih (nextId + 1) pcNext maxTgt' h hNext4
            have hTgtMax : maxTgt ≤ totalIds := le_trans hMax' hTotMax
            have hPcLeTot : pc ≤ totalPc := by omega
            refine ⟨hTgtMax, hTotPc, hPcLeTot, (blk.id, pc) :: tblTail, ?_, ?_⟩
            · simp [computeBlockPcsAux, hSz, ← hPcNext, hTblTail]
            · intro tgt h1 h2
              by_cases ht : tgt = nextId
              · subst ht
                refine ⟨pc, ?_, hpc4, by omega⟩
                simp [lookupBlockPc, hId]
              · obtain ⟨tp, hLk, hTp4, hTpB⟩ := hLookupTail tgt (by omega) h2
                refine ⟨tp, ?_, hTp4, hTpB⟩
                simp [lookupBlockPc, hId, show (nextId == tgt) = false by simp [beq_iff_eq]; omega]
                exact hLk
      · cases h

private theorem checkCdna3InstrRdna3Linear_imp_okBool (tbl : List (Nat × Nat)) (totalIds pc : Nat)
    (ins : Cdna3Instr)
    (hTbl : ∀ tgt, tgt < totalIds → ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp % 4 = 0 ∧ tp < 131072)
    (hpc4 : pc % 4 = 0) (hpc : pc < 131072)
    (hLin : checkCdna3InstrRdna3Linear ins = true)
    (hTgt : ∀ tgt, branchTargetId? ins = some tgt → tgt < totalIds) :
    checkCdna3InstrRdna3OkBool tbl pc ins = true := by
  cases ins with
  | sCbranchScc1 tgt =>
      have hLt : tgt < totalIds := hTgt tgt rfl
      obtain ⟨tp, hLk, hTp4, hTpB⟩ := hTbl tgt hLt
      simp [checkCdna3InstrRdna3OkBool, hLk, encodeBranchSimm16_isSome_of_bounds hpc4 hTp4 hpc hTpB]
  | sCbranchScc0 tgt =>
      have hLt : tgt < totalIds := hTgt tgt rfl
      obtain ⟨tp, hLk, hTp4, hTpB⟩ := hTbl tgt hLt
      simp [checkCdna3InstrRdna3OkBool, hLk, encodeBranchSimm16_isSome_of_bounds hpc4 hTp4 hpc hTpB]
  | sBranch tgt =>
      have hLt : tgt < totalIds := hTgt tgt rfl
      obtain ⟨tp, hLk, hTp4, hTpB⟩ := hTbl tgt hLt
      simp [checkCdna3InstrRdna3OkBool, hLk, encodeBranchSimm16_isSome_of_bounds hpc4 hTp4 hpc hTpB]
  | _ => exact hLin

private theorem checkInstrsLinearRdna3_sound (tbl : List (Nat × Nat)) (totalIds : Nat)
    (hTbl : ∀ tgt, tgt < totalIds → ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp % 4 = 0 ∧ tp < 131072)
    (pc maxTgt : Nat) (instrs : List Cdna3Instr) {pcEnd maxTgt' : Nat}
    (hpc4 : pc % 4 = 0) (hEnd : pcEnd < 131072) (hMax : maxTgt' ≤ totalIds)
    (h : checkInstrsLinearRdna3 pc maxTgt instrs = some (pcEnd, maxTgt')) :
    InstrsRdna3Ok tbl pc instrs ∧ ∃ ws, lowerInstrsRdna3 tbl pc instrs = some (ws, pcEnd) := by
  induction instrs generalizing pc maxTgt with
  | nil =>
      simp [checkInstrsLinearRdna3] at h
      rcases h with ⟨rfl, _⟩
      exact ⟨trivial, [], rfl⟩
  | cons ins rest ih =>
      unfold checkInstrsLinearRdna3 at h
      split at h
      · next hLin =>
        dsimp only at h
        cases hsz : rdna3InstrByteSizeFast ins with
        | none => simp [hsz] at h
        | some sz =>
            simp only [hsz] at h
            obtain ⟨hMaxRest, szR, hSzR, hPcEnd, hSr4⟩ := checkInstrsLinearRdna3_info _ _ rest h
            obtain ⟨hSz4, hSzPos⟩ := rdna3InstrByteSizeFast_mod4 hsz
            have hTgt : ∀ tgt, branchTargetId? ins = some tgt → tgt < totalIds := by
              intro tgt ht
              have hLe : tgt + 1 ≤ match branchTargetId? ins with | some t => max maxTgt (t + 1) | none => maxTgt := by
                simp [ht, Nat.le_max_right]
              omega
            have hOkBool := checkCdna3InstrRdna3Linear_imp_okBool tbl totalIds pc ins hTbl
              hpc4 (by omega) hLin hTgt
            obtain ⟨tp?, w₀, htp, hOk, hLw⟩ := checkCdna3InstrRdna3OkBool_sound tbl pc ins hOkBool
            have hWsz : w₀.byteSize = sz := by
              have hb := lowerCdna3InstrRdna3_byteSize hLw
              rw [hsz] at hb
              exact Option.some.inj hb.symm
            obtain ⟨hRestOk, wsRest, hRestLw⟩ := ih (pc + sz) _ (by omega) h
            refine ⟨⟨tp?, w₀, htp, hOk, hLw, hWsz ▸ hRestOk⟩, w₀ :: wsRest, ?_⟩
            unfold lowerInstrsRdna3
            cases hbr : branchTargetId? ins <;> rw [hbr] at htp
            · subst htp; simp [hLw, hWsz, hRestLw]
            · obtain ⟨tp, hlk, hEq⟩ := htp
              subst hEq; simp [hlk, hLw, hWsz, hRestLw]
      · cases h

private theorem checkBlocksLinearRdna3_sound (tbl : List (Nat × Nat)) (totalIds : Nat)
    (hTbl : ∀ tgt, tgt < totalIds → ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp % 4 = 0 ∧ tp < 131072)
    (nextId pc maxTgt : Nat) (blks : List Cdna3Block) {totalPc : Nat}
    (hpc4 : pc % 4 = 0)
    (h : checkBlocksLinearRdna3 nextId pc maxTgt blks = some (totalIds, totalPc)) :
    BlocksRdna3Ok tbl pc blks ∧ ∃ ws offs, lowerBlocksRdna3 tbl pc blks = some (ws, offs) := by
  induction blks generalizing nextId pc maxTgt with
  | nil =>
      exact ⟨trivial, [], [], rfl⟩
  | cons blk rest ih =>
      unfold checkBlocksLinearRdna3 at h
      split at h
      · next _ =>
        cases hIns : checkInstrsLinearRdna3 pc maxTgt blk.instrs with
        | none => simp [hIns] at h
        | some res =>
            rcases res with ⟨pcNext, maxTgt'⟩
            simp only [hIns] at h
            obtain ⟨_, sz, _, hPcNext, hSz4⟩ := checkInstrsLinearRdna3_info pc maxTgt blk.instrs hIns
            have hNext4 : pcNext % 4 = 0 := by omega
            obtain ⟨hTotMax, hTotPc, hPcLe, _, _, _⟩ :=
              checkBlocksLinearRdna3_info (nextId + 1) pcNext maxTgt' rest h hNext4
            obtain ⟨hInsOk, ws1, hInsLw⟩ := checkInstrsLinearRdna3_sound tbl totalIds hTbl pc maxTgt
              blk.instrs hpc4 (by omega) hTotMax hIns
            obtain ⟨hRestOk, ws2, offs2, hRestLw⟩ := ih (nextId + 1) pcNext maxTgt' hNext4 h
            refine ⟨⟨hInsOk, by rw [hInsLw]; exact hRestOk⟩, ws1 ++ ws2, (blk.label, pc) :: offs2, ?_⟩
            simp [lowerBlocksRdna3, hInsLw, hRestLw]
      · cases h

/-- Whole-program RDNA3 encoding soundness: `checkProgramRdna3EncodeBool prog = true` proves
`encodeProgramRdna3Verified prog = some (bs, ws, offs)` and stream decode recovery
`decodeRdna3Stream bs = some ws`. -/
theorem checkProgramRdna3EncodeBool_sound (prog : Cdna3Program)
    (h : checkProgramRdna3EncodeBool prog = true) :
    ∃ bs ws offs,
      encodeProgramRdna3Verified prog = some (bs, ws, offs) ∧
      decodeRdna3Stream bs = some ws ∧
      (∀ w ∈ ws, w.WellFormed) := by
  unfold checkProgramRdna3EncodeBool at h
  cases hLin : checkBlocksLinearRdna3 0 0 0 prog.blocks with
  | some res =>
      rcases res with ⟨totalIds, totalPc⟩
      obtain ⟨_, _, _, tbl, htblFast, hLookup⟩ :=
        checkBlocksLinearRdna3_info 0 0 0 prog.blocks hLin (by decide)
      have hSzEq : rdna3InstrByteSizeFast = rdna3InstrByteSize := funext rdna3InstrByteSizeFast_eq
      have htbl : computeBlockPcsPure rdna3InstrByteSize prog.blocks = some tbl := by
        simpa [computeBlockPcsPure, hSzEq] using htblFast
      have hTblAll : ∀ tgt, tgt < totalIds →
          ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp % 4 = 0 ∧ tp < 131072 :=
        fun tgt ht => hLookup tgt (Nat.zero_le _) ht
      obtain ⟨hok, ws, offs, hlo⟩ :=
        checkBlocksLinearRdna3_sound tbl totalIds hTblAll 0 0 0 prog.blocks (by decide) hLin
      have hwf := lowerBlocksRdna3_wf tbl 0 prog.blocks hok hlo
      have hEnc : encodeProgramRdna3Verified prog = some (encodeWordsRdna3 ws, ws, offs) := by
        simp [encodeProgramRdna3Verified, htbl, hlo]
      exact ⟨encodeWordsRdna3 ws, ws, offs, hEnc,
        encodeProgramRdna3Verified_ok_sound prog htbl hok hEnc, hwf⟩
  | none =>
      simp only [hLin] at h
      cases htbl : computeBlockPcsPure rdna3InstrByteSize prog.blocks with
      | none => simp [htbl] at h
      | some tbl =>
          simp only [htbl, Bool.and_eq_true] at h
          obtain ⟨hblks, hsome⟩ := h
          obtain ⟨⟨ws, offs⟩, hlo⟩ := isSome_eq_exists hsome
          have hok := checkBlocksRdna3OkBool_sound tbl 0 prog.blocks hblks
          have hwf := lowerBlocksRdna3_wf tbl 0 prog.blocks hok hlo
          have hEnc : encodeProgramRdna3Verified prog = some (encodeWordsRdna3 ws, ws, offs) := by
            simp [encodeProgramRdna3Verified, htbl, hlo]
          exact ⟨encodeWordsRdna3 ws, ws, offs, hEnc,
            encodeProgramRdna3Verified_ok_sound prog htbl hok hEnc, hwf⟩

/-- Whole-program CDNA3 encoding soundness: `checkProgramCdna3EncodeBool prog = true` proves
`encodeProgramCdna3Verified prog = some (bs, ws, offs)` and stream decode recovery
`decodeCdna3Stream bs = some ws`. -/
theorem checkProgramCdna3EncodeBool_sound (prog : Cdna3Program)
    (h : checkProgramCdna3EncodeBool prog = true) :
    ∃ bs ws offs,
      encodeProgramCdna3Verified prog = some (bs, ws, offs) ∧
      decodeCdna3Stream bs = some ws ∧
      (∀ w ∈ ws, w.WellFormed) := by
  unfold checkProgramCdna3EncodeBool at h
  cases htbl : computeBlockPcsPure cdna3InstrByteSizePure prog.blocks with
  | none => simp [htbl] at h
  | some tbl =>
      simp only [htbl, Bool.and_eq_true] at h
      obtain ⟨hblks, hsome⟩ := h
      obtain ⟨⟨ws, offs⟩, hlo⟩ := isSome_eq_exists hsome
      have hok := checkBlocksCdna3OkBool_sound tbl 0 prog.blocks hblks
      have hwf := lowerBlocksCdna3_wf tbl 0 prog.blocks hok hlo
      have hEnc : encodeProgramCdna3Verified prog = some (encodeWordsCdna3 ws, ws, offs) := by
        simp [encodeProgramCdna3Verified, htbl, hlo]
      exact ⟨encodeWordsCdna3 ws, ws, offs, hEnc,
        encodeProgramCdna3Verified_ok_sound prog htbl hok hEnc, hwf⟩

/-- Unified `.text` encoding predicate linking `EncodeSound` to an extracted ELF `.text` byte array. -/
def EncodedTextMatchesElf (prog : Cdna3Program) (textBytes : ByteArray)
    (offs : List (String × Nat)) : Prop :=
  if prog.arch == "gfx1100" then
    ∃ ws, encodeProgramRdna3Verified prog = some (textBytes, ws, offs) ∧
      decodeRdna3Stream textBytes = some ws ∧
      (∀ w ∈ ws, w.WellFormed)
  else
    ∃ ws, encodeProgramCdna3Verified prog = some (textBytes, ws, offs) ∧
      decodeCdna3Stream textBytes = some ws ∧
      (∀ w ∈ ws, w.WellFormed)

/-- Unified verified `.text` encoder dispatcher matching `AmdgpuCoEmitter.encodeProgramWithVerifiedEncoder`. -/
def encodeProgramVerifiedBytes (prog : Cdna3Program) : Option (ByteArray × List (String × Nat)) :=
  if prog.arch == "gfx1100" then
    (encodeProgramRdna3Verified prog).map fun (bs, _, offs) => (bs, offs)
  else
    (encodeProgramCdna3Verified prog).map fun (bs, _, offs) => (bs, offs)

theorem checkProgramEncodeBool_sound (prog : Cdna3Program)
    (h : checkProgramEncodeBool prog = true) :
    ∃ textBytes offs,
      encodeProgramVerifiedBytes prog = some (textBytes, offs) ∧
      EncodedTextMatchesElf prog textBytes offs := by
  by_cases ha : (prog.arch == "gfx1100") = true
  · have hRd : checkProgramRdna3EncodeBool prog = true := by
      simpa [checkProgramEncodeBool, ha] using h
    obtain ⟨bs, ws, offs, hEnc, hDec, hWf⟩ := checkProgramRdna3EncodeBool_sound prog hRd
    refine ⟨bs, offs, ?_, ?_⟩
    · simp [encodeProgramVerifiedBytes, ha, hEnc]
    · simp only [EncodedTextMatchesElf, ha, ↓reduceIte]
      exact ⟨ws, hEnc, hDec, hWf⟩
  · have hbf : (prog.arch == "gfx1100") = false := Bool.eq_false_iff.mpr ha
    have hCd : checkProgramCdna3EncodeBool prog = true := by
      simpa [checkProgramEncodeBool, hbf] using h
    obtain ⟨bs, ws, offs, hEnc, hDec, hWf⟩ := checkProgramCdna3EncodeBool_sound prog hCd
    refine ⟨bs, offs, ?_, ?_⟩
    · simp [encodeProgramVerifiedBytes, hbf, hEnc]
    · simp only [EncodedTextMatchesElf, hbf, Bool.false_eq_true, ↓reduceIte]
      exact ⟨ws, hEnc, hDec, hWf⟩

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
  decodeRsrc2UserSgprs desc.rsrc2 = 2 ∧
  decodeRsrc2WgIdX desc.rsrc2 = prog.abi.enableWgIdX ∧
  decodeRsrc2WgIdY desc.rsrc2 = prog.abi.enableWgIdY ∧
  decodeRsrc2WgIdZ desc.rsrc2 = prog.abi.enableWgIdZ ∧
  decodeRsrc2WiMode desc.rsrc2 = prog.abi.vgprWorkitemIdMode ∧
  (prog.arch = "gfx1100" →
    decodeRsrc1Rdna3VgprGranule desc.rsrc1 =
      (if prog.vgprCount == 0 then 0
       else (prog.vgprCount - 1) / rdna3VgprEncodingGranule prog.wavefrontSize))

/-- Initial `abiInitBvWaveState` matches all hardware register/kernarg preconditions encoded in the
unpacked AMDHSA `.kd` descriptor (`s[0:1]` kernarg ptr base, `wgIdX/Y/Z` SGPRs, lane-ID VGPR `v0`). -/
theorem abiInitBvWaveState_aligns_descriptor {W : Nat} (prog : Cdna3Program)
    (desc : UnpackedKernelDescriptor) (lay : ElfCoLayout)
    (hAlign : AbiInitDescriptorAligned prog desc lay)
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
  refine ⟨rfl, rfl, ⟨hKpKa, hU2, rfl, rfl⟩, ?_, ?_, ?_⟩
  · intro hDx
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    simp [abiInitBvWaveState, hEx]
  · intro hDx hDy
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    have hEy : prog.abi.enableWgIdY = true := by rw [← hWy, hDy]
    simp [abiInitBvWaveState, hEx, hEy]
  · intro l; rfl

theorem abiInitBvWorkgroupState_aligns_descriptor {NW W : Nat} (prog : Cdna3Program)
    (desc : UnpackedKernelDescriptor) (lay : ElfCoLayout)
    (hAlign : AbiInitDescriptorAligned prog desc lay)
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
  refine ⟨rfl, rfl, ⟨hKpKa, hU2⟩, fun w => ⟨rfl, rfl, ?_, ?_, ?_⟩⟩
  · intro hDx
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    simp [abiInitBvWorkgroupState, abiInitBvWaveState, hEx]
  · intro hDx hDy
    have hEx : prog.abi.enableWgIdX = true := by rw [← hWx, hDx]
    have hEy : prog.abi.enableWgIdY = true := by rw [← hWy, hDy]
    simp [abiInitBvWorkgroupState, abiInitBvWaveState, hEx, hEy]
  · intro l; rfl

-- ===========================================================================
-- 3. Unified `VerifiedKernel → EncodeSound → ElfDescriptorSound → ELF64 .co` Certificate
-- ===========================================================================

/-- Complete machine-checked certificate connecting any compiled `Cdna3Program` (`vk.compiled` or
`vk.compiledOptimized`) to the emitted ELF64 `.co` bytes (`coBytes`) and its extracted `.text` &
`.rodata` (`.kd`) hardware sections. -/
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

/-- Machine-checked ELF64 `.co` certificate for `vk.compiled`. -/
abbrev VerticalElfCoCert (vk : VerifiedKernel) (noteBytes : ByteArray) : Type :=
  VerticalElfCoCertFor vk.compiled noteBytes

/-- Machine-checked ELF64 `.co` certificate for the fallthrough-elided program
`vk.compiledOptimized` actually emitted by `emit-high-co`. -/
abbrev VerticalElfCoCertOptimized (vk : VerifiedKernel) (noteBytes : ByteArray) : Type :=
  VerticalElfCoCertFor vk.compiledOptimized noteBytes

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
    (hWf : prog.wavefrontSize = 32 ∨ prog.wavefrontSize = 64) :
    Nonempty (VerticalElfCoCertFor prog noteBytes) := by
  obtain ⟨textBytes, offs, _, hTextOk⟩ := checkProgramEncodeBool_sound prog hEnc
  have hLds32 : prog.ldsBytes < 2 ^ 32 := by
    have := hLdsFit; unfold cdna3LdsBytesMax at this; omega
  have hScr32 : prog.scratchBytes < 2 ^ 32 := by rw [hZeroScr]; decide
  have hReal := vk.realizeProof
  have hVgVk : vk.compiled.vgprCount ≤ 256 := hReal.2.2.2.2.2.1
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
    rsrc2 := packRsrc2 prog.abi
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
  have hR2 := decodeRsrc2_pack prog.abi hWiMode
  have hKp := decodeKernelProps_pack prog.arch (!prog.abi.args.isEmpty)
    prog.wavefrontSize hWf
  have hKp' : decodeKernelPropsKernarg (packKernelPropsFor prog) = true ∧
      decodeKernelPropsWave32 (packKernelPropsFor prog) =
        (prog.arch == "gfx1100" && prog.wavefrontSize == 32) := by
    simpa [packKernelPropsFor, hKaNonEmpty] using hKp
  have hR2' : decodeRsrc2UserSgprs (packRsrc2 prog.abi) = 2 ∧
      decodeRsrc2WgIdX (packRsrc2 prog.abi) = prog.abi.enableWgIdX ∧
      decodeRsrc2WgIdY (packRsrc2 prog.abi) = prog.abi.enableWgIdY ∧
      decodeRsrc2WgIdZ (packRsrc2 prog.abi) = prog.abi.enableWgIdZ ∧
      decodeRsrc2WiMode (packRsrc2 prog.abi) = prog.abi.vgprWorkitemIdMode := by
    simpa [hKaNonEmpty] using hR2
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
     hR2'.1, hR2'.2.1, hR2'.2.2.1, hR2'.2.2.2.1, hR2'.2.2.2.2, hR1⟩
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
    rfl rfl rfl rfl hKa32 hWf

/-- **Optimized-Binary Vertical Bridge (`verifiedKernel_elfCo_sound_opt`)**:
Directly certifies the fallthrough-elided `vk.compiledOptimized` emitted by `emit-high-co`. -/
theorem verifiedKernel_elfCo_sound_opt (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hEnc : checkProgramEncodeBool vk.compiledOptimized = true)
    (hKa32 : vk.compiledOptimized.abi.kernargBytes < 2 ^ 32)
    (hWf : vk.compiledOptimized.wavefrontSize = 32 ∨ vk.compiledOptimized.wavefrontSize = 64) :
    Nonempty (VerticalElfCoCertOptimized vk noteBytes) :=
  mkVerticalElfCoCert vk vk.compiledOptimized noteBytes hEnc
    vk.compiledOptimized_cfgSafe vk.compiledOptimized_cfgRegSafe
    vk.compiledOptimized_ldsFit vk.compiledOptimized_zeroSpill
    rfl rfl rfl rfl hKa32 hWf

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
    cert.layout cert.abiAligned hbmInit kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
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
to certify the exact fallthrough-elided program `vk.compiledOptimized` emitted to `.co` bytes. -/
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
-- 5. Zero-Sorry Concrete Flagship ELF64 `.co` Certificates (RDNA3 & CDNA3)
-- ===========================================================================

set_option maxRecDepth 8192 in
theorem doubleBufWmmaGemmRdna3_encode_ok :
    checkProgramEncodeBool doubleBufWmmaGemmRdna3Verified.compiled = true := by decide

set_option maxRecDepth 8192 in
theorem predicatedTailReduceRdna3_encode_ok :
    checkProgramEncodeBool predicatedTailReduceRdna3Verified.compiled = true := by decide

set_option maxRecDepth 8192 in
theorem dualPathReduceRdna3_encode_ok :
    checkProgramEncodeBool dualPathReduceRdna3Verified.compiled = true := by decide

set_option maxRecDepth 8192 in
theorem multiWaveFmaReduceRdna3_encode_ok :
    checkProgramEncodeBool multiWaveFmaReduceRdna3Verified.compiled = true := by decide

set_option maxRecDepth 8192 in
theorem fusedResidualRmsNorm_encode_ok :
    checkProgramEncodeBool fusedResidualRmsNormVerified.compiled = true := by decide

set_option maxRecDepth 8192 in
theorem doubleBufSwizzledGemm_encode_ok :
    checkProgramEncodeBool doubleBufSwizzledGemmVerified.compiled = true := by decide

/-- Flagship 1 (`gfx1100` Double-Buffered XOR-Swizzled WMMA BF16 GEMM) complete vertical ELF64 `.co`
theorem: links `CfgSafe`, `EncodeSound` `.text` RDNA3 machine decoding, and `ElfDescriptorSound`
`.rodata` `.kd` descriptor + ABI alignment. -/
theorem doubleBufWmmaGemmRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert doubleBufWmmaGemmRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound doubleBufWmmaGemmRdna3Verified noteBytes
    doubleBufWmmaGemmRdna3_encode_ok (by decide) (Or.inl rfl)

/-- Flagship 2 (`gfx1100` Predicated Tail Reduction) complete vertical ELF64 `.co` certificate. -/
theorem predicatedTailReduceRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert predicatedTailReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound predicatedTailReduceRdna3Verified noteBytes
    predicatedTailReduceRdna3_encode_ok (by decide) (Or.inl rfl)

/-- Flagship 3 (`gfx1100` Dual-Path Reduction) complete vertical ELF64 `.co` certificate. -/
theorem dualPathReduceRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert dualPathReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound dualPathReduceRdna3Verified noteBytes
    dualPathReduceRdna3_encode_ok (by decide) (Or.inl rfl)

/-- Flagship 4 (`gfx1100` 4-Wave Butterfly FMA+Reduce) complete vertical ELF64 `.co` certificate. -/
theorem multiWaveFmaReduceRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveFmaReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveFmaReduceRdna3Verified noteBytes
    multiWaveFmaReduceRdna3_encode_ok (by decide) (Or.inl rfl)

/-- CDNA3 (`gfx942`) Fused Residual + RMSNorm complete vertical ELF64 `.co` certificate. -/
theorem fusedResidualRmsNorm_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert fusedResidualRmsNormVerified noteBytes) :=
  verifiedKernel_elfCo_sound fusedResidualRmsNormVerified noteBytes
    fusedResidualRmsNorm_encode_ok (by decide) (Or.inr rfl)

/-- CDNA3 (`gfx942`) Double-Buffered Swizzled GEMM complete vertical ELF64 `.co` certificate. -/
theorem doubleBufSwizzledGemm_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert doubleBufSwizzledGemmVerified noteBytes) :=
  verifiedKernel_elfCo_sound doubleBufSwizzledGemmVerified noteBytes
    doubleBufSwizzledGemm_encode_ok (by decide) (Or.inr rfl)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem doubleBufWmmaGemmRdna3_opt_encode_ok :
    checkProgramEncodeBool doubleBufWmmaGemmRdna3Verified.compiledOptimized = true := by decide

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem predicatedTailReduceRdna3_opt_encode_ok :
    checkProgramEncodeBool predicatedTailReduceRdna3Verified.compiledOptimized = true := by decide

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem dualPathReduceRdna3_opt_encode_ok :
    checkProgramEncodeBool dualPathReduceRdna3Verified.compiledOptimized = true := by decide

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem multiWaveFmaReduceRdna3_opt_encode_ok :
    checkProgramEncodeBool multiWaveFmaReduceRdna3Verified.compiledOptimized = true := by decide

/-- Flagship 1 optimized ELF64 `.co` vertical certificate. -/
theorem doubleBufWmmaGemmRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized doubleBufWmmaGemmRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt doubleBufWmmaGemmRdna3Verified noteBytes
    doubleBufWmmaGemmRdna3_opt_encode_ok (by decide) (Or.inl rfl)

/-- Flagship 2 optimized ELF64 `.co` vertical certificate. -/
theorem predicatedTailReduceRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized predicatedTailReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt predicatedTailReduceRdna3Verified noteBytes
    predicatedTailReduceRdna3_opt_encode_ok (by decide) (Or.inl rfl)

/-- Flagship 3 optimized ELF64 `.co` vertical certificate. -/
theorem dualPathReduceRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized dualPathReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt dualPathReduceRdna3Verified noteBytes
    dualPathReduceRdna3_opt_encode_ok (by decide) (Or.inl rfl)

/-- Flagship 4 optimized ELF64 `.co` vertical certificate. -/
theorem multiWaveFmaReduceRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveFmaReduceRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveFmaReduceRdna3Verified noteBytes
    multiWaveFmaReduceRdna3_opt_encode_ok (by decide) (Or.inl rfl)

end OpLean.High
