/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.ScoreboardCore

/-!
# OpLean GPU Complexity & Verification Language Core AST (`OpLean.Lang.Core`)

Single zero-Mathlib kernel intermediate representation unifying:
* Real AMDHSA kernarg & workgroup/workitem ABI descriptors (`GKernArg`, `GAbiConfig`),
* Functional operational semantics (`OpLean.Lang.Semantics` and `OpLean.Lang.MachineSem`),
* Quantitative `HardwareCost` & Roofline bounds (`OpLean.Lang.Cost`),
* Asymptotic time / HBM-I/O complexity proofs (`OpLean.Lang.Complexity`),
* Sound AMDGPU CDNA3 `s_waitcnt` scoreboard certification (`OpLean.Lang.Sync`),
* LDS swizzle & MI300X wave64 register/occupancy checks (`OpLean.Lang.Layout`),
* Direct lowering to official-XML CDNA3 machine blocks (`OpLean.Lang.CompileCore`) and ELF64
  `verified.co` machine code (`OpLeanTool.AmdgpuCoEmitter`).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

/-- Symbolic kernel grid/tile dimension expression used for static cost and asymptotic bounds. -/
inductive GDimExpr where
  | const (n : Nat)
  | param (name : String)
  | add (a b : GDimExpr)
  | sub (a b : GDimExpr)
  | mul (a b : GDimExpr)
  | div (a b : GDimExpr)
  | max (a b : GDimExpr)
  | min (a b : GDimExpr)
  deriving Repr, DecidableEq, Inhabited

namespace GDimExpr

/-- Evaluate a symbolic dimension expression under a parameter environment `env : String → Nat`. -/
def eval (env : String → Nat) : GDimExpr → Nat
  | .const n => n
  | .param nm => env nm
  | .add a b => eval env a + eval env b
  | .sub a b => eval env a - eval env b
  | .mul a b => eval env a * eval env b
  | .div a b => eval env a / eval env b
  | .max a b => Nat.max (eval env a) (eval env b)
  | .min a b => Nat.min (eval env a) (eval env b)

end GDimExpr

/-- AMDHSA kernel parameter kind emitted into `.note` MsgPack `.args`. -/
inductive GKernArgKind where
  | globalPtr (readOnly : Bool := false)
  | u32
  deriving Repr, DecidableEq, Inhabited

/-- AMDHSA kernel argument descriptor at fixed byte `offset` in the kernarg segment. -/
structure GKernArg where
  name : String
  kind : GKernArgKind
  offset : Nat
  size : Nat
  deriving Repr, DecidableEq, Inhabited

/-- AMDHSA ABI setup encoded into `amdhsa_kernel_descriptor_t` and `.note` metadata. -/
structure GAbiConfig where
  args : List GKernArg := []
  kernargBytes : Nat := 64
  enableWgIdX : Bool := true
  enableWgIdY : Bool := false
  enableWgIdZ : Bool := false
  vgprWorkitemIdMode : Nat := 0
  reqdWorkgroupSize : Nat × Nat × Nat := (64, 1, 1)
  deriving Repr, DecidableEq, Inhabited

/-- Memory / LDS operand bit-width. -/
inductive GWidth where
  | b32
  | b64
  | b128
  deriving Repr, DecidableEq, Inhabited

namespace GWidth

def bytes : GWidth → Nat
  | .b32 => 4
  | .b64 => 8
  | .b128 => 16

def dwords : GWidth → Nat
  | .b32 => 1
  | .b64 => 2
  | .b128 => 4

def ldsPhases : GWidth → Nat
  | .b32 => 2
  | .b64 => 4
  | .b128 => 8

end GWidth

/-- Shared-memory (LDS) bank addressing layout discipline. -/
inductive GSwizzle where
  | linear (stride : Nat)
  | xorSwizzle (tileShift bankBits : Nat)
  | padded (stride pad : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- AMDGPU register file kind (`VGPR`, `AGPR`, `SGPR`). -/
inductive GRegKind where
  | vgpr
  | agpr
  | sgpr
  deriving Repr, DecidableEq, Inhabited

/-- Contiguous register span `base .. base + count - 1`. -/
structure GRegSpan where
  kind : GRegKind
  base : Nat
  count : Nat := 1
  deriving Repr, DecidableEq, Inhabited

namespace GRegSpan

@[inline] def v (base : Nat) (count : Nat := 1) : GRegSpan := ⟨.vgpr, base, count⟩
@[inline] def a (base : Nat) (count : Nat := 1) : GRegSpan := ⟨.agpr, base, count⟩
@[inline] def s (base : Nat) (count : Nat := 1) : GRegSpan := ⟨.sgpr, base, count⟩

/-- Encode register span into `ScoreboardCore` identifiers (`0..` VGPR, `1000..` AGPR, `2000..` SGPR). -/
def toSbRegs (r : GRegSpan) : List Nat :=
  let off := match r.kind with
    | .vgpr => 0
    | .agpr => sbAgprOffset
    | .sgpr => sbSgprOffset
  (List.range r.count).map (fun i => off + r.base + i)

/-- Scoreboard read set of a `v_wmma` `A`/`B` source span. `execWmma16x16x16Bf16` reads the eight
VGPRs `base … base + 7` whatever the span's `kind` and `count`; the read set is the span's own
encoding plus every one of those VGPRs it does not already cover. For a layout-valid source
(`kind = .vgpr`, `count = 8`, required by `checkLayoutSafeBool`) the extra part is empty, so this
is exactly `r.toSbRegs`; for an AGPR/SGPR span it adds the VGPRs actually read. -/
@[simp] def wmmaSrcSbRegs (r : GRegSpan) : List Nat :=
  r.toSbRegs ++
    ((List.range 8).filter (fun i => !(r.kind == .vgpr && decide (i < r.count)))).map (r.base + ·)

def maxVgprEnd (r : GRegSpan) : Nat :=
  match r.kind with | .vgpr => r.base + r.count | _ => 0

/-- Two spans share no register: different register files or disjoint index ranges. -/
def disjointB (a b : GRegSpan) : Bool :=
  a.kind != b.kind || decide (a.base + a.count ≤ b.base) || decide (b.base + b.count ≤ a.base)

/-- RDNA3 `v_wmma` operand rule: the destination `D` overlaps neither `A` nor `B`, and it is either
the accumulator source `C` itself or disjoint from it (the ISA leaves partial overlaps undefined;
`execWmma16x16x16Bf16` reads every source before writing `D`). -/
def wmmaRegsOk (d a b c : GRegSpan) : Bool :=
  d.disjointB a && d.disjointB b && (d == c || d.disjointB c)

def maxAgprEnd (r : GRegSpan) : Nat :=
  match r.kind with | .agpr => r.base + r.count | _ => 0

def maxSgprEnd (r : GRegSpan) : Nat :=
  match r.kind with | .sgpr => r.base + r.count | _ => 0

end GRegSpan

/-- Source operand for vector ALU instructions: either a register span or an inline constant (`0..64`). -/
inductive GValuSrc where
  | reg (r : GRegSpan)
  | imm (k : Nat)
  deriving Repr, DecidableEq, Inhabited

namespace GValuSrc

def toSbRegs : GValuSrc → List Nat
  | .reg r => r.toSbRegs
  | .imm _ => []

def maxVgprEnd : GValuSrc → Nat
  | .reg r => r.maxVgprEnd
  | .imm _ => 0

def maxAgprEnd : GValuSrc → Nat
  | .reg r => r.maxAgprEnd
  | .imm _ => 0

def maxSgprEnd : GValuSrc → Nat
  | .reg r => r.maxSgprEnd
  | .imm _ => 0

end GValuSrc

/-- Scalar ALU operations in `roof_kernel`. -/
inductive GScalarOp where
  | mov
  | add
  | sub
  | cmpLt
  | mul
  | shl (imm : Nat)
  | addImm (imm : Nat)
  | movk (imm : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- Vector ALU operations in `roof_kernel` lowering directly to CDNA3 `VOP1`/`VOP2`/`VOP3`. -/
inductive GValuOp where
  | mov
  | add
  | xor
  | fma
  | exp
  | perm
  | and_
  | shr
  | shl
  | mulLo
  | lshlAdd
  | madU24
  | fadd
  | fsub
  | fmul
  | fmax
  | frcp
  deriving Repr, DecidableEq, Inhabited

/-- Structured GPU kernel statement AST shared by functional, cost, sync, layout, and CDNA3 views. -/
inductive GStmt where
  | skip
  | comment (tag : String)
  | seq (s₁ s₂ : GStmt)
  | letScalar (dst : Nat) (op : GScalarOp) (src0 src1 : Nat)
  | sLoad (sdst count sbase offset : Nat)
  | valu (dst : GRegSpan) (op : GValuOp) (srcs : List GRegSpan) (flopsPerLane : Nat := 1)
  | valuOp (dst : GRegSpan) (op : GValuOp) (srcs : List GValuSrc) (flopsPerLane : Nat := 1)
  | mfma (accDst srcA srcB accSrc : GRegSpan) (m n k : Nat)
      (mnemonic : String := "v_mfma_f32_16x16x16_bf16")
  | wmma (dst srcA srcB accSrc : GRegSpan) (m n k : Nat)
      (mnemonic : String := "v_wmma_f32_16x16x16_bf16")
  | hbmLoad (dst : GRegSpan) (addrVgpr srsrc soffset : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | hbmLoadToLds (addrVgpr srsrc soffset ldsOff : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | hbmStore (src : GRegSpan) (addrVgpr srsrc soffset : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | globalLoad (dst : GRegSpan) (vaddr saddr offset : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | globalStore (src : GRegSpan) (vaddr saddr offset : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | ldsRead (dst : GRegSpan) (addrVgpr offset : Nat) (width : GWidth)
      (swizzle : GSwizzle) (replays : Nat := 0)
  | ldsWrite (addrVgpr : Nat) (src : GRegSpan) (offset : Nat) (width : GWidth)
      (swizzle : GSwizzle) (replays : Nat := 0)
  | dsSwizzle (dst : GRegSpan) (srcVgpr offset : Nat)
  | waitVm (k : Nat)
  | waitLgkm (k : Nat)
  | waitBoth (vm lgkm : Nat)
  | waitVs (k : Nat)
  | barrier
  | ifScalar (tag : String) (condSgpr : Nat) (thenBr elseBr : GStmt)
  | predSplit (tag : String) (condSgpr : Nat) (thenCont elseCont : GStmt)
  | forRange (tag : String) (iterSgpr limitSgpr : Nat) (trips : GDimExpr) (body : GStmt)
  | pingPong (tag : String) (iterSgpr limitSgpr : Nat) (halfTrips : GDimExpr)
      (prolog phase0 phase1 epilog : GStmt)
  | ctaGrid (tag : String) (numCtas : GDimExpr) (wavesPerCta : Nat) (body : GStmt)
  | call (calleeName : String) (body : GStmt)
  deriving Repr, DecidableEq, Inhabited

/-- Every LDS access with a static offset fits the LDS allocation (`group_segment_fixed_size`):
`offset + bytes ≤ ldsBytes` for `ds_read`/`ds_write` and LDS-DMA destinations. The part of the address
held in a VGPR is not static; for the kernels of `OpLean.High` it is kept inside the declared
shared-memory tiles (`SmemLayoutSafe`), whose union is the allocation (`totalSmemBytes`). -/
def GStmt.ldsStaticFit (ldsBytes : Nat) : GStmt → Bool
  | .ldsRead _ _ offset width _ _ => decide (offset + width.bytes ≤ ldsBytes)
  | .ldsWrite _ _ offset width _ _ => decide (offset + width.bytes ≤ ldsBytes)
  | .hbmLoadToLds _ _ _ ldsOff width _ _ => decide (ldsOff + width.bytes ≤ ldsBytes)
  | .seq a b => a.ldsStaticFit ldsBytes && b.ldsStaticFit ldsBytes
  | .ifScalar _ _ t e => t.ldsStaticFit ldsBytes && e.ldsStaticFit ldsBytes
  | .predSplit _ _ t e => t.ldsStaticFit ldsBytes && e.ldsStaticFit ldsBytes
  | .forRange _ _ _ _ body => body.ldsStaticFit ldsBytes
  | .pingPong _ _ _ _ p p0 p1 e =>
      p.ldsStaticFit ldsBytes && p0.ldsStaticFit ldsBytes && p1.ldsStaticFit ldsBytes &&
        e.ldsStaticFit ldsBytes
  | .ctaGrid _ _ _ body => body.ldsStaticFit ldsBytes
  | .call _ body => body.ldsStaticFit ldsBytes
  | _ => true

/-- Complete GPU kernel declaration in `OpLean.Lang`. -/
structure GKernel where
  name : String
  arch : String := "gfx942"
  params : List String := []
  ldsBytes : Nat := 0
  vgprCount : Nat := 32
  agprCount : Nat := 0
  sgprCount : Nat := 32
  scratchBytes : Nat := 0
  wavefrontSize : Nat := 64
  maxFlatWorkgroupSize : Nat := 256
  body : GStmt
  abi : GAbiConfig := {}
  deriving Repr, DecidableEq, Inhabited

def srsrcRegs (srsrc : Nat) : List Nat :=
  (List.range 4).map (fun i => sbSgprOffset + srsrc + i)

namespace GStmt

/-- Architecture-aware scoreboard hardware event of an atomic `GStmt`; `none` for composite/control-flow statements. -/
def atomicSbOpFor? (arch : String) : GStmt → Option SbOp
  | .letScalar dst .mov src0 _ => some (.valuOrMfma [sbSgprOffset + src0] [sbSgprOffset + dst])
  | .letScalar dst .add src0 src1 => some (.valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] [sbSgprOffset + dst])
  | .letScalar dst .sub src0 src1 => some (.valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] [sbSgprOffset + dst])
  | .letScalar _ .cmpLt src0 src1 => some (.valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] [])
  | .letScalar dst .mul src0 src1 => some (.valuOrMfma [sbSgprOffset + src0, sbSgprOffset + src1] [sbSgprOffset + dst])
  | .letScalar dst (.shl _) src0 _ => some (.valuOrMfma [sbSgprOffset + src0] [sbSgprOffset + dst])
  | .letScalar dst (.addImm _) src0 _ => some (.valuOrMfma [sbSgprOffset + src0] [sbSgprOffset + dst])
  | .letScalar dst (.movk _) _ _ => some (.valuOrMfma [] [sbSgprOffset + dst])
  | .sLoad sdst count sbase _ =>
      some (.issueLgkm [sbSgprOffset + sbase, sbSgprOffset + sbase + 1]
        ((List.range count).map (fun i => sbSgprOffset + sdst + i)) false false)
  | .valu dst _ srcs _ => some (.valuOrMfma (srcs.flatMap GRegSpan.toSbRegs) dst.toSbRegs)
  | .valuOp dst _ srcs _ => some (.valuOrMfma (srcs.flatMap GValuSrc.toSbRegs) dst.toSbRegs)
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      some (.valuOrMfma (srcA.toSbRegs ++ srcB.toSbRegs ++ accSrc.toSbRegs) accDst.toSbRegs)
  | .wmma dst srcA srcB accSrc _ _ _ _ =>
      some (.valuOrMfma (srcA.wmmaSrcSbRegs ++ srcB.wmmaSrcSbRegs ++ accSrc.toSbRegs) dst.toSbRegs)
  | .hbmLoad dst addrVgpr srsrc soffset _ _ _ =>
      some (.issueVm (addrVgpr :: srsrcRegs srsrc ++ [sbSgprOffset + soffset]) dst.toSbRegs false)
  | .hbmLoadToLds addrVgpr srsrc soffset _ _ _ _ =>
      some (.issueVmLds (addrVgpr :: srsrcRegs srsrc ++ [sbSgprOffset + soffset]))
  | .hbmStore src addrVgpr srsrc soffset _ _ _ =>
      if arch == "gfx1100" then
        some (.issueVs (src.toSbRegs ++ [addrVgpr] ++ srsrcRegs srsrc ++ [sbSgprOffset + soffset]))
      else
        some (.issueVm (src.toSbRegs ++ [addrVgpr] ++ srsrcRegs srsrc ++ [sbSgprOffset + soffset]) [] true)
  | .globalLoad dst vaddr saddr _ _ _ _ =>
      some (.issueVm [vaddr, sbSgprOffset + saddr, sbSgprOffset + saddr + 1] dst.toSbRegs false)
  | .globalStore src vaddr saddr _ _ _ _ =>
      if arch == "gfx1100" then
        some (.issueVs (src.toSbRegs ++ [vaddr, sbSgprOffset + saddr, sbSgprOffset + saddr + 1]))
      else
        some (.issueVm (src.toSbRegs ++ [vaddr, sbSgprOffset + saddr, sbSgprOffset + saddr + 1]) [] true)
  | .ldsRead dst addrVgpr _ _ _ _ =>
      some (.issueLgkm [addrVgpr] dst.toSbRegs true false)
  | .ldsWrite addrVgpr src _ _ _ _ =>
      some (.issueLgkm (addrVgpr :: src.toSbRegs) [] false true)
  | .dsSwizzle dst srcVgpr _ =>
      some (.issueLgkm [srcVgpr] dst.toSbRegs false false)
  | .waitVm k => some (.waitcnt k 65535)
  | .waitLgkm k => some (.waitcnt 65535 k)
  | .waitBoth vm lgkm => some (.waitcnt vm lgkm)
  | .waitVs k => some (.waitVscnt k)
  | .barrier => some .sBarrier
  | _ => none

/-- Scoreboard hardware event of an atomic `GStmt` (default `"gfx942"` view). -/
def atomicSbOp? (s : GStmt) : Option SbOp :=
  s.atomicSbOpFor? "gfx942"

def maxList (xs : List Nat) : Nat :=
  xs.foldl Nat.max 0

/-- 1-based VGPR watermark touched by any instruction in the statement. -/
def maxVgprUsed : GStmt → Nat
  | .skip | .comment _ | .letScalar .. | .sLoad .. | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ | .barrier => 0
  | .seq s₁ s₂ => Nat.max s₁.maxVgprUsed s₂.maxVgprUsed
  | .valu dst _ srcs _ => Nat.max dst.maxVgprEnd (maxList (srcs.map GRegSpan.maxVgprEnd))
  | .valuOp dst _ srcs _ => Nat.max dst.maxVgprEnd (maxList (srcs.map GValuSrc.maxVgprEnd))
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      Nat.max accDst.maxVgprEnd
        (Nat.max srcA.maxVgprEnd (Nat.max srcB.maxVgprEnd accSrc.maxVgprEnd))
  | .wmma dst srcA srcB accSrc _ _ _ _ =>
      Nat.max dst.maxVgprEnd
        (Nat.max srcA.maxVgprEnd (Nat.max srcB.maxVgprEnd accSrc.maxVgprEnd))
  | .hbmLoad dst addrVgpr .. => Nat.max dst.maxVgprEnd (addrVgpr + 1)
  | .hbmLoadToLds addrVgpr .. => addrVgpr + 1
  | .hbmStore src addrVgpr .. => Nat.max src.maxVgprEnd (addrVgpr + 1)
  | .globalLoad dst vaddr .. => Nat.max dst.maxVgprEnd (vaddr + 1)
  | .globalStore src vaddr .. => Nat.max src.maxVgprEnd (vaddr + 1)
  | .ldsRead dst addrVgpr .. => Nat.max dst.maxVgprEnd (addrVgpr + 1)
  | .ldsWrite addrVgpr src .. => Nat.max (addrVgpr + 1) src.maxVgprEnd
  | .dsSwizzle dst srcVgpr _ => Nat.max dst.maxVgprEnd (srcVgpr + 1)
  | .ifScalar _ _ t e => Nat.max t.maxVgprUsed e.maxVgprUsed
  | .predSplit _ _ t e => Nat.max t.maxVgprUsed e.maxVgprUsed
  | .forRange _ _ _ _ body => body.maxVgprUsed
  | .pingPong _ _ _ _ p p0 p1 e =>
      Nat.max p.maxVgprUsed (Nat.max p0.maxVgprUsed (Nat.max p1.maxVgprUsed e.maxVgprUsed))
  | .ctaGrid _ _ _ body => body.maxVgprUsed
  | .call _ body => body.maxVgprUsed

/-- 1-based AGPR watermark touched by any instruction in the statement. -/
def maxAgprUsed : GStmt → Nat
  | .skip | .comment _ | .letScalar .. | .sLoad .. | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ | .barrier => 0
  | .seq s₁ s₂ => Nat.max s₁.maxAgprUsed s₂.maxAgprUsed
  | .valu dst _ srcs _ => Nat.max dst.maxAgprEnd (maxList (srcs.map GRegSpan.maxAgprEnd))
  | .valuOp dst _ srcs _ => Nat.max dst.maxAgprEnd (maxList (srcs.map GValuSrc.maxAgprEnd))
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      Nat.max accDst.maxAgprEnd
        (Nat.max srcA.maxAgprEnd (Nat.max srcB.maxAgprEnd accSrc.maxAgprEnd))
  | .wmma dst srcA srcB accSrc _ _ _ _ =>
      Nat.max dst.maxAgprEnd
        (Nat.max srcA.maxAgprEnd (Nat.max srcB.maxAgprEnd accSrc.maxAgprEnd))
  | .hbmLoad dst .. => dst.maxAgprEnd
  | .hbmLoadToLds .. => 0
  | .hbmStore src .. => src.maxAgprEnd
  | .globalLoad dst .. => dst.maxAgprEnd
  | .globalStore src .. => src.maxAgprEnd
  | .ldsRead dst .. => dst.maxAgprEnd
  | .ldsWrite _ src .. => src.maxAgprEnd
  | .dsSwizzle dst .. => dst.maxAgprEnd
  | .ifScalar _ _ t e => Nat.max t.maxAgprUsed e.maxAgprUsed
  | .predSplit _ _ t e => Nat.max t.maxAgprUsed e.maxAgprUsed
  | .forRange _ _ _ _ body => body.maxAgprUsed
  | .pingPong _ _ _ _ p p0 p1 e =>
      Nat.max p.maxAgprUsed (Nat.max p0.maxAgprUsed (Nat.max p1.maxAgprUsed e.maxAgprUsed))
  | .ctaGrid _ _ _ body => body.maxAgprUsed
  | .call _ body => body.maxAgprUsed

/-- 1-based SGPR watermark touched by any instruction or loop/branch header in the statement. -/
def maxSgprUsed : GStmt → Nat
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ | .barrier => 0
  | .seq s₁ s₂ => Nat.max s₁.maxSgprUsed s₂.maxSgprUsed
  | .letScalar dst .mov src0 _ => Nat.max (dst + 1) (src0 + 1)
  | .letScalar dst .add src0 src1 => Nat.max (dst + 1) (Nat.max (src0 + 1) (src1 + 1))
  | .letScalar dst .sub src0 src1 => Nat.max (dst + 1) (Nat.max (src0 + 1) (src1 + 1))
  | .letScalar _ .cmpLt src0 src1 => Nat.max (src0 + 1) (src1 + 1)
  | .letScalar dst .mul src0 src1 => Nat.max (dst + 1) (Nat.max (src0 + 1) (src1 + 1))
  | .letScalar dst (.shl _) src0 _ => Nat.max (dst + 1) (src0 + 1)
  | .letScalar dst (.addImm _) src0 _ => Nat.max (dst + 1) (src0 + 1)
  | .letScalar dst (.movk _) _ _ => dst + 1
  | .sLoad sdst count sbase _ => Nat.max (sdst + count) (sbase + 2)
  | .valu dst _ srcs _ => Nat.max dst.maxSgprEnd (maxList (srcs.map GRegSpan.maxSgprEnd))
  | .valuOp dst _ srcs _ => Nat.max dst.maxSgprEnd (maxList (srcs.map GValuSrc.maxSgprEnd))
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      Nat.max accDst.maxSgprEnd
        (Nat.max srcA.maxSgprEnd (Nat.max srcB.maxSgprEnd accSrc.maxSgprEnd))
  | .wmma dst srcA srcB accSrc _ _ _ _ =>
      Nat.max dst.maxSgprEnd
        (Nat.max srcA.maxSgprEnd (Nat.max srcB.maxSgprEnd accSrc.maxSgprEnd))
  | .hbmLoad _ _ srsrc soffset .. => Nat.max (srsrc + 4) (soffset + 1)
  | .hbmLoadToLds _ srsrc soffset .. => Nat.max (srsrc + 4) (soffset + 1)
  | .hbmStore _ _ srsrc soffset .. => Nat.max (srsrc + 4) (soffset + 1)
  | .globalLoad _ _ saddr .. => saddr + 2
  | .globalStore _ _ saddr .. => saddr + 2
  | .ldsRead dst .. => dst.maxSgprEnd
  | .ldsWrite _ src .. => src.maxSgprEnd
  | .dsSwizzle dst .. => dst.maxSgprEnd
  | .ifScalar _ c t e => Nat.max (c + 1) (Nat.max t.maxSgprUsed e.maxSgprUsed)
  | .predSplit _ c t e => Nat.max (c + 1) (Nat.max t.maxSgprUsed e.maxSgprUsed)
  | .forRange _ iter lim _ body => Nat.max (iter + 1) (Nat.max (lim + 1) body.maxSgprUsed)
  | .pingPong _ iter lim _ p p0 p1 e =>
      Nat.max (iter + 1)
        (Nat.max (lim + 1)
          (Nat.max p.maxSgprUsed (Nat.max p0.maxSgprUsed (Nat.max p1.maxSgprUsed e.maxSgprUsed))))
  | .ctaGrid _ _ _ body => body.maxSgprUsed
  | .call _ body => body.maxSgprUsed

end GStmt

namespace GKernel

def usedVgprs (k : GKernel) : Nat := k.body.maxVgprUsed
def usedAgprs (k : GKernel) : Nat := k.body.maxAgprUsed
def usedSgprs (k : GKernel) : Nat := k.body.maxSgprUsed

end GKernel

end OpLean.Lang
