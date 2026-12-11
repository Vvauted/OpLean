/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.EncodeSound

/-!
# Decidable Whole-Program Encoding Checker (`OpLean.AMDGPU.EncodeCheck`)

The computable whole-program `EncodeSound` checker `checkProgramEncodeBool` and its soundness
theorem `checkProgramEncodeBool_sound`: a passing check yields the verified `.text` bytes and a
proof that they decode back to well-formed machine words (`EncodedTextMatchesElf`).
The operand-field part (`checkRdna3InstrFieldsBool`) restricts every RDNA3 instruction to the
operands whose meaning the semantics implements (`Cdna3InstrRdna3Ok`).

Split out of `OpLean.High.VerticalSoundness` (names unchanged, namespace `OpLean.High`) so that
the emission certificate `OpLean.Lang.gfx11EmitCheck`, and hence every `VerifiedKernel`, can
require it of the program that is actually encoded (`VerifiedKernel.emitted`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.AMDGPU
open OpLean.Lang

-- ===========================================================================
-- 1. Computable Whole-Program Encoding Checkers & `EncodeSound` Bridges
-- ===========================================================================

@[inline] def checkGRegSpan512OkBool (r : GRegSpan) : Bool :=
  (r.kind == .sgpr && r.base < gfx1100.sgprs) || (r.kind != .sgpr && r.base < gfx1100.vgprs)

theorem checkGRegSpan512OkBool_sound {r : GRegSpan} (h : checkGRegSpan512OkBool r = true) :
    GRegSpan512Ok r := by
  unfold checkGRegSpan512OkBool at h
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, bne_iff_ne, ne_eq] at h
  exact h

@[inline] def checkGValuSrcOkBool : GValuSrc → Bool
  | .reg r => checkGRegSpan512OkBool r
  | .imm k => k ≤ gfx1100.inlineConstMax

theorem checkGValuSrcOkBool_sound {s : GValuSrc} (h : checkGValuSrcOkBool s = true) :
    GValuSrcOk s := by
  cases s with
  | reg r => exact checkGRegSpan512OkBool_sound h
  | imm k => simpa [checkGValuSrcOkBool, GValuSrcOk] using h

@[inline] def checkValuVsrc1OkBool : GValuSrc → Bool
  | .reg r => r.kind == .vgpr && r.base < gfx1100.vgprs
  | .imm _ => false

theorem checkValuVsrc1OkBool_sound {s : GValuSrc} (h : checkValuVsrc1OkBool s = true) :
    ValuVsrc1Ok s := by
  cases s with
  | reg r => simpa [checkValuVsrc1OkBool, ValuVsrc1Ok] using h
  | imm _ => simp [checkValuVsrc1OkBool] at h

theorem checkGRegSpan512OkBool_iff {r : GRegSpan} :
    checkGRegSpan512OkBool r = true ↔ GRegSpan512Ok r := by
  unfold checkGRegSpan512OkBool GRegSpan512Ok
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, bne_iff_ne, ne_eq]

theorem checkGValuSrcOkBool_iff {s : GValuSrc} : checkGValuSrcOkBool s = true ↔ GValuSrcOk s := by
  cases s with
  | reg r => exact checkGRegSpan512OkBool_iff
  | imm k => simp [checkGValuSrcOkBool, GValuSrcOk]

theorem checkValuVsrc1OkBool_iff {s : GValuSrc} : checkValuVsrc1OkBool s = true ↔ ValuVsrc1Ok s := by
  cases s with
  | reg r => simp [checkValuVsrc1OkBool, ValuVsrc1Ok]
  | imm _ => simp [checkValuVsrc1OkBool, ValuVsrc1Ok]

/-- Operand-field part of the RDNA3 (`gfx1100`) encodability check: the Boolean form of
`Cdna3InstrRdna3Ok` for every non-branch instruction (branches are checked against the block-offset
table by `checkCdna3InstrRdna3OkBool`). Scalar operands are SGPRs below `gfx1100.sgprs`, tuples are aligned,
VGPR fields name VGPR spans, VALU sources respect the constant-bus limit, `ds_swizzle` is in
bit-mask mode, the SMEM offset is below `2^20`, and `v_wmma` is the bf16 → f32 variant. -/
def checkRdna3InstrFieldsBool : Cdna3Instr → Bool
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .vMfma .. => false
  | .globalLoad w vdst vaddr saddr offset =>
      vdst.base < gfx1100.vgprs && vaddr < gfx1100.vgprs && saddr < gfx1100.sgprs && offset < gfx1100.globalOffsetLimit &&
      saddr % 2 == 0 && rdna3VgprSpanOk vdst w.dwords
  | .globalStore w vsrc vaddr saddr offset =>
      vsrc.base < gfx1100.vgprs && vaddr < gfx1100.vgprs && saddr < gfx1100.sgprs && offset < gfx1100.globalOffsetLimit &&
      saddr % 2 == 0 && rdna3VgprSpanOk vsrc w.dwords
  | .sLoad count sdst sbase offset =>
      sdst < gfx1100.sgprs && sbase < gfx1100.sgprs && offset < gfx1100.smemOffsetLimit && (count == 1 || count == 2 || count == 4) &&
      sdst + count ≤ gfx1100.sgprs && sdst % count == 0 && sbase % 2 == 0
  | .dsRead w vdst addr_ offset =>
      vdst.base < gfx1100.vgprs && addr_ < gfx1100.vgprs && offset < gfx1100.dsOffsetLimit && rdna3VgprSpanOk vdst w.dwords
  | .dsWrite w addr_ src offset =>
      addr_ < gfx1100.vgprs && src.base < gfx1100.vgprs && offset < gfx1100.dsOffsetLimit && rdna3VgprSpanOk src w.dwords
  | .dsSwizzle vdst addr_ offset =>
      vdst.base < gfx1100.vgprs && addr_ < gfx1100.vgprs && offset < gfx1100.dsSwizzleOffsetLimit && rdna3VgprSpanOk vdst 1
  | .vWmma m vdst srcA srcB accSrc =>
      m == rdna3WmmaBf16Mnemonic && vdst.base < gfx1100.vgprs &&
      checkGRegSpan512OkBool srcA && checkGRegSpan512OkBool srcB && checkGRegSpan512OkBool accSrc &&
      rdna3VgprSpanOk vdst 8 && rdna3VgprSpanOk srcA 8 &&
      rdna3VgprSpanOk srcB 8 && rdna3VgprSpanOk accSrc 8
  | .vAlu op dst srcs =>
      dst.base < gfx1100.vgprs &&
      checkGRegSpan512OkBool (srcs[0]?.getD (GRegSpan.v 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           (srcs[1]?.getD (GRegSpan.v 0)).kind == .vgpr && (srcs[1]?.getD (GRegSpan.v 0)).base < gfx1100.vgprs
       | .mulLo => checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0)) &&
           checkGRegSpan512OkBool (srcs[2]?.getD (GRegSpan.v 0))) &&
      rdna3VgprSpanOk dst 1 && rdna3SrcSpanOk (srcs[0]?.getD (GRegSpan.v 0)) &&
      (match op with
       | .mov | .exp | .frcp | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => true
       | .mulLo => rdna3SrcSpanOk (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           rdna3SrcSpanOk (srcs[1]?.getD (GRegSpan.v 0)) &&
           rdna3SrcSpanOk (srcs[2]?.getD (GRegSpan.v 0)) &&
           spanSgprCount [srcs[0]?.getD (GRegSpan.v 0), srcs[1]?.getD (GRegSpan.v 0),
             srcs[2]?.getD (GRegSpan.v 0)] ≤ 2)
  | .vAluOp op dst srcs =>
      dst.base < gfx1100.vgprs &&
      checkGValuSrcOkBool (srcs[0]?.getD (.imm 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => checkValuVsrc1OkBool (srcs[1]?.getD (.imm 0))
       | .mulLo => checkGValuSrcOkBool (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGValuSrcOkBool (srcs[1]?.getD (.imm 0)) &&
           checkGValuSrcOkBool (srcs[2]?.getD (.imm 0))) &&
      rdna3VgprSpanOk dst 1 && rdna3ValuSrcOk (srcs[0]?.getD (.imm 0)) &&
      (match op with
       | .mov | .exp | .frcp | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => true
       | .mulLo => rdna3ValuSrcOk (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           rdna3ValuSrcOk (srcs[1]?.getD (.imm 0)) &&
           rdna3ValuSrcOk (srcs[2]?.getD (.imm 0)) &&
           valuSrcSgprCount3 [srcs[0]?.getD (.imm 0), srcs[1]?.getD (.imm 0),
             srcs[2]?.getD (.imm 0)] ≤ 2)
  | .sMovB32 dst src0 => dst < gfx1100.sgprs && src0 < gfx1100.sgprs
  | .sMovkI32 dst _ => dst < gfx1100.sgprs
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      dst < gfx1100.sgprs && src0 < gfx1100.sgprs && src1 < gfx1100.sgprs
  | .sAddImm1U32 dst src0 => dst < gfx1100.sgprs && src0 < gfx1100.sgprs
  | .sAddImmU32 dst src0 imm | .sLshlB32 dst src0 imm => dst < gfx1100.sgprs && src0 < gfx1100.sgprs && imm ≤ gfx1100.inlineConstMax
  | .sCmpLtU32 src0 src1 => src0 < gfx1100.sgprs && src1 < gfx1100.sgprs
  | .sCmpLgZeroU32 src0 => src0 < gfx1100.sgprs
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ => true
  | .sWaitcnt _ _ | .sWaitcntVscnt _ | .sBarrier | .sEndpgm | .sNop | .vNop => true
  | .sWaitcntDepctr simm => simm < gfx1100.simm16Limit

/-- Computable per-instruction RDNA3 (`gfx1100`) encodability checker. -/
def checkCdna3InstrRdna3OkBool (tbl : List (Nat × Nat)) (pc : Nat) : Cdna3Instr → Bool
  | .sCbranchScc1 tgt | .sCbranchScc0 tgt | .sBranch tgt =>
      match lookupBlockPc tbl tgt with
      | some tp => (encodeBranchSimm16 pc tp).isSome
      | none => false
  | ins => checkRdna3InstrFieldsBool ins

/-- Computable per-instruction CDNA3 (`gfx942`) encodability checker. -/
def checkCdna3InstrCdna3OkBool (tbl : List (Nat × Nat)) (pc : Nat) : Cdna3Instr → Bool
  | .vWmma .. | .sWaitcntVscnt _ | .sWaitcntDepctr _ | .vNop => false
  | .bufferLoad _ vdata vaddr srsrc soffset =>
      vdata.base < gfx942.vgprs && vaddr < gfx942.vgprs && srsrc < 128 && soffset < 256
  | .bufferLoadLds _ vaddr srsrc soffset _ =>
      vaddr < gfx942.vgprs && srsrc < 128 && soffset < 256
  | .bufferStore _ vdata vaddr srsrc soffset =>
      vdata.base < gfx942.vgprs && vaddr < gfx942.vgprs && srsrc < 128 && soffset < 256
  | .globalLoad _ vdst vaddr saddr _ => vdst.base < gfx942.vgprs && vaddr < gfx942.vgprs && saddr < 128
  | .globalStore _ vsrc vaddr saddr _ => vsrc.base < gfx942.vgprs && vaddr < gfx942.vgprs && saddr < 128
  | .sLoad count sdst sbase offset =>
      sdst < gfx942.sgprs && sbase < gfx942.sgprs && offset < gfx942.smemOffsetLimit && decide (count = 1 ∨ count = 2 ∨ count = 4) &&
      decide (sdst + count ≤ gfx942.sgprs) && decide (sdst % count = 0) && decide (sbase % 2 = 0)
  | .dsRead _ vdst addr_ offset => vdst.base < gfx942.vgprs && addr_ < gfx942.vgprs && offset < gfx942.dsOffsetLimit
  | .dsWrite _ addr_ src offset => addr_ < gfx942.vgprs && src.base < gfx942.vgprs && offset < gfx942.dsOffsetLimit
  | .dsSwizzle vdst addr_ offset => vdst.base < gfx942.vgprs && addr_ < gfx942.vgprs && offset < gfx942.dsSwizzleOffsetLimit
  | .vMfma m vdst srcA srcB accSrc =>
      (cdna3MfmaOpcode? m).isSome && vdst.base < gfx942.vgprs &&
      checkGRegSpan512OkBool srcA && checkGRegSpan512OkBool srcB && checkGRegSpan512OkBool accSrc
  | .vAlu op dst srcs =>
      dst.base < gfx942.vgprs &&
      checkGRegSpan512OkBool (srcs[0]?.getD (GRegSpan.v 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => (srcs[1]?.getD (GRegSpan.v 0)).base < gfx942.vgprs
       | .mulLo => checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGRegSpan512OkBool (srcs[1]?.getD (GRegSpan.v 0)) &&
           checkGRegSpan512OkBool (srcs[2]?.getD (GRegSpan.v 0)))
  | .vAluOp op dst srcs =>
      dst.base < gfx942.vgprs &&
      checkGValuSrcOkBool (srcs[0]?.getD (.imm 0)) &&
      (match op with
       | .mov | .exp | .frcp => true
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => checkValuVsrc1OkBool (srcs[1]?.getD (.imm 0))
       | .mulLo => checkGValuSrcOkBool (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           checkGValuSrcOkBool (srcs[1]?.getD (.imm 0)) &&
           checkGValuSrcOkBool (srcs[2]?.getD (.imm 0)))
  | .sMovB32 dst src0 => dst < gfx942.sgprs && src0 < gfx942.sgprs
  | .sMovkI32 dst _ => dst < gfx942.sgprs
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      dst < gfx942.sgprs && src0 < gfx942.sgprs && src1 < gfx942.sgprs
  | .sAddImm1U32 dst src0 => dst < gfx942.sgprs && src0 < gfx942.sgprs
  | .sAddImmU32 dst src0 imm | .sLshlB32 dst src0 imm => dst < gfx942.sgprs && src0 < gfx942.sgprs && imm ≤ gfx942.inlineConstMax
  | .sCmpLtU32 src0 src1 => src0 < gfx942.sgprs && src1 < gfx942.sgprs
  | .sCmpLgZeroU32 src0 => src0 < gfx942.sgprs
  | .sCbranchScc1 tgt | .sCbranchScc0 tgt | .sBranch tgt =>
      match lookupBlockPc tbl tgt with
      | some tp => (encodeBranchSimm16 pc tp).isSome
      | none => false
  | .sWaitcnt _ _ | .sBarrier | .sEndpgm | .sNop => true

private theorem isSome_eq_exists.{u} {α : Type u} {o : Option α} (h : o.isSome = true) :
    ∃ x, o = some x := by
  cases o with
  | none => cases h
  | some x => exact ⟨x, rfl⟩

/-- Soundness of the operand-field check: it implies `Cdna3InstrRdna3Ok` and that the lowering
succeeds, for every non-branch instruction. -/
theorem checkRdna3InstrFieldsBool_sound (pc : Nat) (ins : Cdna3Instr)
    (hnb : branchTargetId? ins = none) (h : checkRdna3InstrFieldsBool ins = true) :
    Cdna3InstrRdna3Ok pc none ins ∧ ∃ w, lowerCdna3InstrRdna3 pc none ins = some w := by
  cases ins with
  | bufferLoad _ _ _ _ _ => simp [checkRdna3InstrFieldsBool] at h
  | bufferLoadLds _ _ _ _ _ => simp [checkRdna3InstrFieldsBool] at h
  | bufferStore _ _ _ _ _ => simp [checkRdna3InstrFieldsBool] at h
  | vMfma _ _ _ _ _ => simp [checkRdna3InstrFieldsBool] at h
  | sCbranchScc1 _ => simp [branchTargetId?] at hnb
  | sCbranchScc0 _ => simp [branchTargetId?] at hnb
  | sBranch _ => simp [branchTargetId?] at hnb
  | vWmma m vdst srcA srcB accSrc =>
      simp only [checkRdna3InstrFieldsBool, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq,
        checkGRegSpan512OkBool_iff, and_assoc] at h
      refine ⟨h, ?_⟩
      rw [h.1]
      exact ⟨_, rfl⟩
  | vAlu op dst srcs =>
      refine ⟨?_, by cases op <;> exact ⟨_, rfl⟩⟩
      cases op <;>
        simp_all [checkRdna3InstrFieldsBool, Cdna3InstrRdna3Ok, checkGRegSpan512OkBool_iff]
  | vAluOp op dst srcs =>
      refine ⟨?_, by cases op <;> exact ⟨_, rfl⟩⟩
      cases op <;>
        simp_all [checkRdna3InstrFieldsBool, Cdna3InstrRdna3Ok, checkGValuSrcOkBool_iff,
          checkValuVsrc1OkBool_iff]
  | _ =>
      refine ⟨?_, ⟨_, rfl⟩⟩
      simp only [checkRdna3InstrFieldsBool, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
        beq_iff_eq, and_assoc, or_assoc] at h
      exact h

theorem checkCdna3InstrRdna3OkBool_sound (tbl : List (Nat × Nat)) (pc : Nat) (ins : Cdna3Instr)
    (h : checkCdna3InstrRdna3OkBool tbl pc ins = true) :
    ∃ tp? w,
      (match branchTargetId? ins with
       | some tgt => ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp? = some tp
       | none => tp? = none) ∧
      Cdna3InstrRdna3Ok pc tp? ins ∧
      lowerCdna3InstrRdna3 pc tp? ins = some w := by
  by_cases hb : ∃ tgt, branchTargetId? ins = some tgt
  · obtain ⟨tgt₀, htgt⟩ := hb
    cases ins with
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
    | _ => simp [branchTargetId?] at htgt
  · have hnb : branchTargetId? ins = none := by
      cases hq : branchTargetId? ins with
      | none => rfl
      | some t => exact absurd ⟨t, hq⟩ hb
    have h2 : checkRdna3InstrFieldsBool ins = true := by
      rw [← h]
      cases ins <;> first | rfl | simp [branchTargetId?] at hnb
    obtain ⟨hok, w, hw⟩ := checkRdna3InstrFieldsBool_sound pc ins hnb h2
    exact ⟨none, w, by simp [hnb], hok, hw⟩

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
  | sWaitcntDepctr _ => simp [checkCdna3InstrCdna3OkBool] at h
  | vNop => simp [checkCdna3InstrCdna3OkBool] at h
  | bufferLoad _ vdata vaddr srsrc soffset | bufferStore _ vdata vaddr srsrc soffset =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩, rfl⟩
  | bufferLoadLds _ vaddr srsrc soffset _ =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | globalLoad _ vdst vaddr saddr _ | globalStore _ vdst vaddr saddr _ =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨none, _, rfl, ⟨h.1.1, h.1.2, h.2⟩, rfl⟩
  | sLoad count sdst sbase offset =>
      simp only [checkCdna3InstrCdna3OkBool, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩ := h
      exact ⟨none, _, rfl, ⟨h1, h2, h3, h4, h5, h6, h7⟩, rfl⟩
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
  by_cases h1 : target ≥ pc + 4
  · have hmod : ((target - (pc + 4)) % 4 == 0) = true := by simp; omega
    have hdiv : (target - (pc + 4)) / 4 < 32768 := by omega
    simp [h1, hmod, hdiv]
  · have hmod : ((pc + 4 - target) % 4 == 0) = true := by simp; omega
    have hdiv : (pc + 4 - target) / 4 ≤ 32768 := by omega
    simp [h1, hmod, hdiv]

/-- O(1) constructor-only RDNA3 instruction byte-size lookup avoiding full word allocation. -/
def rdna3InstrByteSizeFast : Cdna3Instr → Option Nat
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .vMfma .. => none
  | .globalLoad .. | .globalStore .. | .sLoad .. | .dsRead .. | .dsWrite .. | .dsSwizzle .. => some 8
  | .vWmma m .. => if (rdna3WmmaOpcode? m).isSome then some 8 else none
  | .sWaitcntDepctr _ | .vNop => some 4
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
    | (simp [encodeBranchSimm16, Rdna3DecodedWord.byteSize] <;> rfl)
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
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ => true
  | ins => checkRdna3InstrFieldsBool ins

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
  | [] => if maxTgt ≤ nextId && pc < gfx1100.branchRangeBytes then some (nextId, pc) else none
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
      exact ⟨Nat.le_refl _, 0, rfl, rfl, rfl⟩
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
            refine ⟨Nat.le_trans ?_ hMax, sz + sr, ?_, ?_, ?_⟩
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
        exact ⟨hBnd.1, hBnd.2, Nat.le_refl _, [], rfl, fun tgt h1 h2 => by omega⟩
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
            have hTgtMax : maxTgt ≤ totalIds := Nat.le_trans hMax' hTotMax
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
                simp [lookupBlockPc, hId, show (nextId == tgt) = false by simp; omega]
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
          obtain ⟨⟨ws, offs⟩, hlo⟩ := Option.isSome_iff_exists.mp hsome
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
      obtain ⟨⟨ws, offs⟩, hlo⟩ := Option.isSome_iff_exists.mp hsome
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

end OpLean.High
