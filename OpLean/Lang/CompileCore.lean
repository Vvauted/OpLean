/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Core
public import OpLean.AMDGPU.Cdna3DecodeCore

/-!
# Structured CDNA3 (`gfx942`) Machine Instruction Set & Compositional CFG Compiler Core

Zero-Mathlib executable lowering from `OpLean.Lang.GKernel` to block-indexed CDNA3 machine
programs (`Cdna3Program`), preserving an exact structural bijection between basic blocks,
`ScoreboardCore.SbCfg`, and official-XML instruction encodings emitted by `AmdgpuCoEmitter`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

/-- Target CDNA3 (`gfx942`) machine instruction AST lowered from `GStmt`. -/
inductive Cdna3Instr where
  | bufferLoad (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
  | bufferLoadLds (width : GWidth) (vaddr srsrc soffset ldsOff : Nat)
  | bufferStore (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
  | globalLoad (width : GWidth) (vdst : GRegSpan) (vaddr saddr offset : Nat)
  | globalStore (width : GWidth) (vsrc : GRegSpan) (vaddr saddr offset : Nat)
  | sLoad (count sdst sbase offset : Nat)
  | dsRead (width : GWidth) (vdst : GRegSpan) (addr offset : Nat)
  | dsWrite (width : GWidth) (addr : Nat) (src : GRegSpan) (offset : Nat)
  | dsSwizzle (vdst : GRegSpan) (addr offset : Nat)
  | vMfma (mnemonic : String) (vdst srcA srcB accSrc : GRegSpan)
  | vWmma (mnemonic : String) (vdst srcA srcB accSrc : GRegSpan)
  | vAlu (op : GValuOp) (dst : GRegSpan) (srcs : List GRegSpan)
  | vAluOp (op : GValuOp) (dst : GRegSpan) (srcs : List GValuSrc)
  | sMovB32 (dst src0 : Nat)
  | sMovkI32 (dst imm16 : Nat)
  | sAddU32 (dst src0 src1 : Nat)
  | sAddImm1U32 (dst src0 : Nat)
  | sAddImmU32 (dst src0 imm : Nat)
  | sSubU32 (dst src0 src1 : Nat)
  | sMulI32 (dst src0 src1 : Nat)
  | sLshlB32 (dst src0 imm : Nat)
  | sCmpLtU32 (src0 src1 : Nat)
  | sCmpLgZeroU32 (src0 : Nat)
  | sCbranchScc1 (targetBlock : Nat)
  | sCbranchScc0 (targetBlock : Nat)
  | sBranch (targetBlock : Nat)
  | sWaitcnt (vm lgkm : Nat)
  | sWaitcntVscnt (vscnt : Nat)
  | sBarrier
  | sEndpgm
  | sNop
  /-- `s_waitcnt_depctr simm16` (gfx11 `SOPP` opcode 8). Waits on the hardware dependency counters
  selected by `simm16`. The compiler emits only `0x0fff` (`va_vdst = 0`, every other field at its
  maximum, i.e. no wait), the exact immediate LLVM's gfx11 hazard recognizer inserts to clear the
  `VALUTransUse` hazard. None of the counters it waits on is modelled, so its semantics is the
  identity and its scoreboard footprint is empty. -/
  | sWaitcntDepctr (simm16 : Nat)
  /-- `v_nop` (`VOP1` opcode 0). A VALU with no operands: it counts as a VALU in the gfx11 hazard
  windows (it separates two `v_wmma`s) and has the identity semantics. -/
  | vNop
  deriving Repr, DecidableEq, Inhabited

namespace Cdna3Instr

def valuMnemonic : GValuOp → String
  | .mov => "v_mov_b32"
  | .add => "v_add_u32"
  | .xor => "v_xor_b32"
  | .fma => "v_fma_f32"
  | .exp => "v_exp_f32"
  | .perm => "v_perm_b32"
  | .and_ => "v_and_b32"
  | .shr => "v_lshrrev_b32"
  | .shl => "v_lshlrev_b32"
  | .mulLo => "v_mul_lo_u32"
  | .lshlAdd => "v_lshl_add_u32"
  | .madU24 => "v_mad_u32_u24"
  | .fadd => "v_add_f32"
  | .fsub => "v_sub_f32"
  | .fmul => "v_mul_f32"
  | .fmax => "v_max_f32"
  | .frcp => "v_rcp_f32"

/-- Official GPUOpen CDNA3 instruction mnemonic. -/
def mnemonic : Cdna3Instr → String
  | .bufferLoad .b32 .. => "buffer_load_dword"
  | .bufferLoad .b64 .. => "buffer_load_dwordx2"
  | .bufferLoad .b128 .. => "buffer_load_dwordx4"
  | .bufferLoadLds .b32 .. => "buffer_load_dword"
  | .bufferLoadLds .b64 .. => "buffer_load_dwordx2"
  | .bufferLoadLds .b128 .. => "buffer_load_dwordx4"
  | .bufferStore .b32 .. => "buffer_store_dword"
  | .bufferStore .b64 .. => "buffer_store_dwordx2"
  | .bufferStore .b128 .. => "buffer_store_dwordx4"
  | .globalLoad .b32 .. => "global_load_dword"
  | .globalLoad .b64 .. => "global_load_dwordx2"
  | .globalLoad .b128 .. => "global_load_dwordx4"
  | .globalStore .b32 .. => "global_store_dword"
  | .globalStore .b64 .. => "global_store_dwordx2"
  | .globalStore .b128 .. => "global_store_dwordx4"
  | .sLoad 1 .. => "s_load_dword"
  | .sLoad 2 .. => "s_load_dwordx2"
  | .sLoad _ .. => "s_load_dwordx4"
  | .dsRead .b32 .. => "ds_read_b32"
  | .dsRead .b64 .. => "ds_read_b64"
  | .dsRead .b128 .. => "ds_read_b128"
  | .dsWrite .b32 .. => "ds_write_b32"
  | .dsWrite .b64 .. => "ds_write_b64"
  | .dsWrite .b128 .. => "ds_write_b128"
  | .dsSwizzle .. => "ds_swizzle_b32"
  | .vMfma m .. => m
  | .vWmma m .. => m
  | .vAlu op .. => valuMnemonic op
  | .vAluOp op .. => valuMnemonic op
  | .sMovB32 .. => "s_mov_b32"
  | .sMovkI32 .. => "s_movk_i32"
  | .sAddU32 .. => "s_add_u32"
  | .sAddImm1U32 .. => "s_add_u32"
  | .sAddImmU32 .. => "s_add_u32"
  | .sSubU32 .. => "s_sub_u32"
  | .sMulI32 .. => "s_mul_i32"
  | .sLshlB32 .. => "s_lshl_b32"
  | .sCmpLtU32 .. => "s_cmp_lt_u32"
  | .sCmpLgZeroU32 .. => "s_cmp_lg_u32"
  | .sCbranchScc1 _ => "s_cbranch_scc1"
  | .sCbranchScc0 _ => "s_cbranch_scc0"
  | .sBranch _ => "s_branch"
  | .sWaitcnt .. => "s_waitcnt"
  | .sWaitcntVscnt _ => "s_waitcnt_vscnt"
  | .sBarrier => "s_barrier"
  | .sEndpgm => "s_endpgm"
  | .sNop => "s_nop"
  | .sWaitcntDepctr _ => "s_waitcnt_depctr"
  | .vNop => "v_nop"

/-- Target-architecture official XML mnemonic (`gfx1100` RDNA3 vs `gfx942` CDNA3). -/
def mnemonicFor (arch : String) (ins : Cdna3Instr) : String :=
  if arch == "gfx1100" then
    match ins with
    | .sLoad 1 .. => "s_load_b32"
    | .sLoad 2 .. => "s_load_b64"
    | .sLoad _ .. => "s_load_b128"
    | .globalLoad .b32 .. => "global_load_b32"
    | .globalLoad .b64 .. => "global_load_b64"
    | .globalLoad .b128 .. => "global_load_b128"
    | .globalStore .b32 .. => "global_store_b32"
    | .globalStore .b64 .. => "global_store_b64"
    | .globalStore .b128 .. => "global_store_b128"
    | .dsRead .b32 .. => "ds_load_b32"
    | .dsRead .b64 .. => "ds_load_b64"
    | .dsRead .b128 .. => "ds_load_b128"
    | .dsWrite .b32 .. => "ds_store_b32"
    | .dsWrite .b64 .. => "ds_store_b64"
    | .dsWrite .b128 .. => "ds_store_b128"
    | .vAlu .add .. => "v_add_nc_u32"
    | .vAluOp .add .. => "v_add_nc_u32"
    | _ => ins.mnemonic
  else
    ins.mnemonic

/-- Architecture-aware scoreboard semantics matching `OpLean.AMDGPU.ScoreboardCore`.
On `"gfx1100"` (RDNA3), every VMEM store (`global_store` and `buffer_store`) is counted by
`vscnt` (`SbOp.issueVs`) and `.sWaitcntVscnt` retires it via `SbOp.waitVscnt`; on `"gfx942"`
stores are counted by `vmcnt` (`SbOp.issueVm _ [] true`). `v_wmma` reports the VGPRs its `A`/`B`
operands are actually read from (`GRegSpan.wmmaSrcSbRegs`). -/
def toSbOpFor (arch : String) : Cdna3Instr → SbOp
  | .bufferLoad _ vdata vaddr srsrc soffset =>
      .issueVm (vaddr :: srsrcRegs srsrc ++ [sbSgprOffset + soffset]) vdata.toSbRegs false
  | .bufferLoadLds _ vaddr srsrc soffset _ =>
      .issueVmLds (vaddr :: srsrcRegs srsrc ++ [sbSgprOffset + soffset])
  | .bufferStore _ vdata vaddr srsrc soffset =>
      if arch == "gfx1100" then
        .issueVs (vdata.toSbRegs ++ [vaddr] ++ srsrcRegs srsrc ++ [sbSgprOffset + soffset])
      else
        .issueVm (vdata.toSbRegs ++ [vaddr] ++ srsrcRegs srsrc ++ [sbSgprOffset + soffset]) [] true
  | .globalLoad _ vdst vaddr saddr _ =>
      .issueVm [vaddr, sbSgprOffset + saddr, sbSgprOffset + saddr + 1] vdst.toSbRegs false
  | .globalStore _ vsrc vaddr saddr _ =>
      if arch == "gfx1100" then
        .issueVs (vsrc.toSbRegs ++ [vaddr, sbSgprOffset + saddr, sbSgprOffset + saddr + 1])
      else
        .issueVm (vsrc.toSbRegs ++ [vaddr, sbSgprOffset + saddr, sbSgprOffset + saddr + 1]) [] true
  | .sLoad count sdst sbase _ =>
      .issueLgkm [sbSgprOffset + sbase, sbSgprOffset + sbase + 1]
        ((List.range count).map (fun i => sbSgprOffset + sdst + i)) false false
  | .dsRead _ vdst addr _ =>
      .issueLgkm [addr] vdst.toSbRegs true false
  | .dsWrite _ addr src _ =>
      .issueLgkm (addr :: src.toSbRegs) [] false true
  | .dsSwizzle vdst addr _ =>
      .issueLgkm [addr] vdst.toSbRegs false false
  | .vMfma _ vdst srcA srcB accSrc =>
      .valuOrMfma (srcA.toSbRegs ++ srcB.toSbRegs ++ accSrc.toSbRegs) vdst.toSbRegs
  | .vWmma _ vdst srcA srcB accSrc =>
      .valuOrMfma (srcA.wmmaSrcSbRegs ++ srcB.wmmaSrcSbRegs ++ accSrc.toSbRegs) vdst.toSbRegs
  | .vAlu _ dst srcs =>
      .valuOrMfma (srcs.flatMap GRegSpan.toSbRegs) dst.toSbRegs
  | .vAluOp _ dst srcs =>
      .valuOrMfma (srcs.flatMap GValuSrc.toSbRegs) dst.toSbRegs
  | .sMovB32 dst src0 => .valuOrMfma [sbSgprOffset + src0] [sbSgprOffset + dst]
  | .sMovkI32 dst _ => .valuOrMfma [] [sbSgprOffset + dst]
  | .sAddU32 dst src0 src1 => .valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] [sbSgprOffset + dst]
  | .sAddImm1U32 dst src0 => .valuOrMfma [sbSgprOffset + src0] [sbSgprOffset + dst]
  | .sAddImmU32 dst src0 _ => .valuOrMfma [sbSgprOffset + src0] [sbSgprOffset + dst]
  | .sSubU32 dst src0 src1 => .valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] [sbSgprOffset + dst]
  | .sMulI32 dst src0 src1 => .valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] [sbSgprOffset + dst]
  | .sLshlB32 dst src0 _ => .valuOrMfma [sbSgprOffset + src0] [sbSgprOffset + dst]
  | .sCmpLtU32 src0 src1 => .valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] []
  | .sCmpLgZeroU32 src0 => .valuOrMfma [sbSgprOffset + src0] []
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ | .sEndpgm | .sNop
  | .sWaitcntDepctr _ | .vNop => .valuOrMfma [] []
  | .sWaitcnt vm lgkm => .waitcnt vm lgkm
  | .sWaitcntVscnt vsc => .waitVscnt vsc
  | .sBarrier => .sBarrier

/-- Default CDNA3 (`"gfx942"`) scoreboard semantics. -/
def toSbOp (ins : Cdna3Instr) : SbOp :=
  ins.toSbOpFor "gfx942"

end Cdna3Instr

/-- Basic block of lowered CDNA3 machine instructions. -/
structure Cdna3Block where
  id : Nat
  label : String
  instrs : List Cdna3Instr
  succs : List Nat
  deriving Repr, DecidableEq, Inhabited

def Cdna3Block.toBasicBlockFor (arch : String) (b : Cdna3Block) : BasicBlock where
  ops := b.instrs.map (Cdna3Instr.toSbOpFor arch)
  succs := b.succs

def Cdna3Block.toBasicBlock (b : Cdna3Block) : BasicBlock :=
  b.toBasicBlockFor "gfx942"

/-- Complete lowered CDNA3 ELF-ready program carrying verified ABI metadata. -/
structure Cdna3Program where
  name : String
  arch : String
  vgprCount : Nat
  agprCount : Nat
  sgprCount : Nat
  ldsBytes : Nat
  scratchBytes : Nat
  wavefrontSize : Nat
  maxFlatWorkgroupSize : Nat
  blocks : List Cdna3Block
  abi : GAbiConfig := {}
  /-- Reserved (padding) user SGPRs after the kernarg pointer `s[0:1]`. The descriptor's
  `USER_SGPR_COUNT` is `2 + userSgprPad`, so the hardware writes the workgroup ids to
  `s[2 + userSgprPad …]`. gfx1100 wave32 needs at least 16 user + system SGPRs
  (LLVM `UserSGPRInit16Bug`); the emission stage (`addUserSgprPrologue`) sets this field and adds a
  prologue that moves the ids to `s2 …`. `compileKernel` leaves it `0`. -/
  userSgprPad : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def Cdna3Program.toSbCfg (p : Cdna3Program) : SbCfg :=
  p.blocks.map (Cdna3Block.toBasicBlockFor p.arch)

/-- Exact lower of an atomic `GStmt` into its single `Cdna3Instr` (whenever `atomicSbOp?` is `some`). -/
def compileAtomicInstr? : GStmt → Option Cdna3Instr
  | .letScalar dst .mov src0 _ => some (.sMovB32 dst src0)
  | .letScalar dst .add src0 src1 => some (.sAddU32 dst src0 src1)
  | .letScalar dst .sub src0 src1 => some (.sSubU32 dst src0 src1)
  | .letScalar _ .cmpLt src0 src1 => some (.sCmpLtU32 src0 src1)
  | .letScalar dst .mul src0 src1 => some (.sMulI32 dst src0 src1)
  | .letScalar dst (.shl imm) src0 _ => some (.sLshlB32 dst src0 imm)
  | .letScalar dst (.addImm imm) src0 _ => some (.sAddImmU32 dst src0 imm)
  | .letScalar dst (.movk imm) _ _ => some (.sMovkI32 dst imm)
  | .sLoad sdst count sbase offset => some (.sLoad count sdst sbase offset)
  | .valu dst op srcs _ => some (.vAlu op dst srcs)
  | .valuOp dst op srcs _ => some (.vAluOp op dst srcs)
  | .mfma accDst srcA srcB accSrc _ _ _ m => some (.vMfma m accDst srcA srcB accSrc)
  | .wmma dst srcA srcB accSrc _ _ _ m => some (.vWmma m dst srcA srcB accSrc)
  | .hbmLoad dst addrVgpr srsrc soffset width _ _ =>
      some (.bufferLoad width dst addrVgpr srsrc soffset)
  | .hbmLoadToLds addrVgpr srsrc soffset ldsOff width _ _ =>
      some (.bufferLoadLds width addrVgpr srsrc soffset ldsOff)
  | .hbmStore src addrVgpr srsrc soffset width _ _ =>
      some (.bufferStore width src addrVgpr srsrc soffset)
  | .globalLoad dst vaddr saddr offset width _ _ =>
      some (.globalLoad width dst vaddr saddr offset)
  | .globalStore src vaddr saddr offset width _ _ =>
      some (.globalStore width src vaddr saddr offset)
  | .ldsRead dst addrVgpr offset width _ _ =>
      some (.dsRead width dst addrVgpr offset)
  | .ldsWrite addrVgpr src offset width _ _ =>
      some (.dsWrite width addrVgpr src offset)
  | .dsSwizzle dst srcVgpr offset =>
      some (.dsSwizzle dst srcVgpr offset)
  | .waitVm k => some (.sWaitcnt k 65535)
  | .waitLgkm k => some (.sWaitcnt 65535 k)
  | .waitBoth vm lgkm => some (.sWaitcnt vm lgkm)
  | .waitVs k => some (.sWaitcntVscnt k)
  | .barrier => some .sBarrier
  | _ => none

theorem compileAtomicInstr?_sound_for (arch : String) (s : GStmt) (op : SbOp)
    (h : s.atomicSbOpFor? arch = some op) :
    ∃ ins, compileAtomicInstr? s = some ins ∧ ins.toSbOpFor arch = op := by
  cases s with
  | letScalar dst sop src0 src1 =>
      cases sop <;> simp [GStmt.atomicSbOpFor?] at h <;> subst h <;>
        exact ⟨_, rfl, rfl⟩
  | sLoad sdst count sbase offset =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | valu dst op srcs _ =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | valuOp dst op srcs _ =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | mfma accDst srcA srcB accSrc _ _ _ m =>
      simp [GStmt.atomicSbOpFor?] at h; subst h
      exact ⟨_, rfl, by simp [Cdna3Instr.toSbOpFor, List.append_assoc]⟩
  | wmma dst srcA srcB accSrc _ _ _ m =>
      simp [GStmt.atomicSbOpFor?] at h; subst h
      exact ⟨_, rfl, by simp [Cdna3Instr.toSbOpFor, List.append_assoc]⟩
  | hbmLoad dst addr sr src width _ _ =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | hbmLoadToLds addr sr src _ width _ _ =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | hbmStore src addr sr soff width _ _ =>
      simp only [GStmt.atomicSbOpFor?] at h
      by_cases harch : (arch == "gfx1100") = true
      · simp only [harch, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨_, rfl, by simp [Cdna3Instr.toSbOpFor, harch]⟩
      · simp only [harch, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨_, rfl, by simp [Cdna3Instr.toSbOpFor, harch]⟩
  | globalLoad dst vaddr saddr offset width _ _ =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | globalStore src vaddr saddr offset width _ _ =>
      simp only [GStmt.atomicSbOpFor?] at h
      by_cases harch : (arch == "gfx1100") = true
      · simp only [harch, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨_, rfl, by simp [Cdna3Instr.toSbOpFor, harch]⟩
      · simp only [harch, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨_, rfl, by simp [Cdna3Instr.toSbOpFor, harch]⟩
  | ldsRead dst addr off width _ _ =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | ldsWrite addr src off width _ _ =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | dsSwizzle dst addr off =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | waitVm k =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | waitLgkm k =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | waitBoth vm lg =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | waitVs k =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | barrier =>
      simp [GStmt.atomicSbOpFor?] at h; subst h; exact ⟨_, rfl, rfl⟩
  | _ => simp [GStmt.atomicSbOpFor?] at h

theorem compileAtomicInstr?_sound (s : GStmt) (op : SbOp)
    (h : s.atomicSbOp? = some op) :
    ∃ ins, compileAtomicInstr? s = some ins ∧ ins.toSbOp = op :=
  compileAtomicInstr?_sound_for "gfx942" s op h

/-- Exact number of `Cdna3Block`s emitted for a `GStmt` (always `≥ 1`). -/
def compileStmtLen : GStmt → Nat
  | .seq s₁ s₂ => compileStmtLen s₁ + compileStmtLen s₂
  | .ifScalar _ _ t e => 1 + compileStmtLen t + compileStmtLen e
  | .predSplit _ _ t e => 1 + compileStmtLen t + compileStmtLen e
  | .forRange _ _ _ _ body => 1 + compileStmtLen body + 1
  | .pingPong _ _ _ _ prolog phase0 phase1 epilog =>
      compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1 +
        compileStmtLen epilog
  | .ctaGrid _ _ _ body => compileStmtLen body
  | .call _ body => compileStmtLen body
  | _ => 1

theorem compileStmtLen_pos (s : GStmt) : 0 < compileStmtLen s := by
  induction s with
  | seq _ _ ih1 _ => simp [compileStmtLen]; omega
  | ifScalar _ _ _ _ _ _ => simp [compileStmtLen]; omega
  | predSplit _ _ _ _ _ _ => simp [compileStmtLen]; omega
  | forRange _ _ _ _ _ _ => simp [compileStmtLen]
  | pingPong _ _ _ _ _ _ _ _ _ _ _ _ => simp [compileStmtLen]; omega
  | ctaGrid _ _ _ _ ih => simpa [compileStmtLen] using ih
  | call _ _ ih => simpa [compileStmtLen] using ih
  | _ => simp [compileStmtLen]

def branchEnd (exitId : Nat) : List Cdna3Instr :=
  [.sBranch exitId]

/-- Compositional block-indexed compiler from `GStmt` starting at block `base` and exiting to `exitId`. -/
def compileStmtAux (base exitId : Nat) : GStmt → List Cdna3Block
  | .skip =>
      [{ id := base, label := s!"BB_{base}_skip", instrs := [.sNop, .sBranch exitId], succs := [exitId] }]
  | .comment tag =>
      [{ id := base, label := s!"BB_{base}_{tag}", instrs := [.sNop, .sBranch exitId], succs := [exitId] }]
  | .seq s₁ s₂ =>
      let mid := base + compileStmtLen s₁
      compileStmtAux base mid s₁ ++ compileStmtAux mid exitId s₂
  | .ifScalar tag cond t e =>
      let thenId := base + 1
      let elseId := thenId + compileStmtLen t
      let hdr : Cdna3Block :=
        { id := base
          label := s!"BB_{base}_if_{tag}"
          instrs := [.sCmpLgZeroU32 cond, .sCbranchScc1 thenId, .sBranch elseId]
          succs := [thenId, elseId] }
      hdr :: (compileStmtAux thenId exitId t ++ compileStmtAux elseId exitId e)
  | .predSplit tag cond t e =>
      let thenId := base + 1
      let elseId := thenId + compileStmtLen t
      let hdr : Cdna3Block :=
        { id := base
          label := s!"BB_{base}_split_{tag}"
          instrs := [.sCmpLgZeroU32 cond, .sCbranchScc1 thenId, .sBranch elseId]
          succs := [thenId, elseId] }
      hdr :: (compileStmtAux thenId exitId t ++ compileStmtAux elseId exitId e)
  | .forRange tag iter lim _ body =>
      let bodyId := base + 1
      let latchId := bodyId + compileStmtLen body
      let hdr : Cdna3Block :=
        { id := base
          label := s!"BB_{base}_loop_{tag}"
          instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 bodyId, .sBranch exitId]
          succs := [bodyId, exitId] }
      let latch : Cdna3Block :=
        { id := latchId
          label := s!"BB_{latchId}_latch_{tag}"
          instrs := [.sAddImm1U32 iter iter, .sBranch base]
          succs := [base] }
      hdr :: (compileStmtAux bodyId latchId body ++ [latch])
  | .pingPong tag iter lim _ prolog phase0 phase1 epilog =>
      let hdrId := base + compileStmtLen prolog
      let p0Id := hdrId + 1
      let p1Id := p0Id + compileStmtLen phase0
      let latchId := p1Id + compileStmtLen phase1
      let epiId := latchId + 1
      let hdr : Cdna3Block :=
        { id := hdrId
          label := s!"BB_{hdrId}_pp_hdr_{tag}"
          instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId]
          succs := [p0Id, epiId] }
      let latch : Cdna3Block :=
        { id := latchId
          label := s!"BB_{latchId}_pp_latch_{tag}"
          instrs := [.sAddImm1U32 iter iter, .sBranch hdrId]
          succs := [hdrId] }
      compileStmtAux base hdrId prolog ++
        [hdr] ++
        compileStmtAux p0Id p1Id phase0 ++
        compileStmtAux p1Id latchId phase1 ++
        [latch] ++
        compileStmtAux epiId exitId epilog
  | .ctaGrid _ _ _ body => compileStmtAux base exitId body
  | .call _ body => compileStmtAux base exitId body
  | s =>
      let ins := (compileAtomicInstr? s).getD .sNop
      [{ id := base
         label := s!"BB_{base}_{ins.mnemonic}"
         instrs := ins :: branchEnd exitId
         succs := [exitId] }]

theorem compileStmtAux_length (s : GStmt) (base exitId : Nat) :
    (compileStmtAux base exitId s).length = compileStmtLen s := by
  induction s generalizing base exitId with
  | seq s₁ s₂ ih1 ih2 =>
      simp only [compileStmtAux, compileStmtLen, List.length_append, ih1, ih2]
  | ifScalar _ _ t e ih1 ih2 =>
      simp only [compileStmtAux, compileStmtLen, List.length_cons, List.length_append, ih1, ih2]
      omega
  | predSplit _ _ t e ih1 ih2 =>
      simp only [compileStmtAux, compileStmtLen, List.length_cons, List.length_append, ih1, ih2]
      omega
  | forRange _ _ _ _ body ih =>
      simp only [compileStmtAux, compileStmtLen, List.length_cons, List.length_append, List.length_nil, ih]
      omega
  | pingPong _ _ _ _ prolog p0 p1 epilog ihp ih0 ih1 ihe =>
      simp only [compileStmtAux, compileStmtLen, List.length_append, List.length_cons, List.length_nil, ihp, ih0, ih1, ihe]
  | ctaGrid _ _ _ body ih =>
      simpa [compileStmtAux, compileStmtLen] using ih base exitId
  | call _ body ih =>
      simpa [compileStmtAux, compileStmtLen] using ih base exitId
  | _ =>
      simp [compileStmtAux, compileStmtLen]

/-- Compile a structured `GKernel` into a complete block-indexed `Cdna3Program` terminating in `s_endpgm`. -/
def compileKernel (k : GKernel) : Cdna3Program :=
  let exitId := compileStmtLen k.body
  let bodyBlocks := compileStmtAux 0 exitId k.body
  let exitBlock : Cdna3Block :=
    { id := exitId
      label := s!"BB_{exitId}_endpgm"
      instrs := [.sEndpgm]
      succs := [] }
  {
    name := k.name
    arch := k.arch
    vgprCount := k.vgprCount
    agprCount := k.agprCount
    sgprCount := k.sgprCount
    ldsBytes := k.ldsBytes
    scratchBytes := k.scratchBytes
    wavefrontSize := k.wavefrontSize
    maxFlatWorkgroupSize := k.maxFlatWorkgroupSize
    blocks := bodyBlocks ++ [exitBlock]
    abi := k.abi
  }

theorem compileKernel_blocks_length (k : GKernel) :
    (compileKernel k).blocks.length = compileStmtLen k.body + 1 := by
  simp [compileKernel, compileStmtAux_length]

end OpLean.Lang
