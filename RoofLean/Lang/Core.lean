/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.ScoreboardCore

/-!
# RoofLean GPU Complexity & Verification Language Core AST (`RoofLean.Lang.Core`)

Single zero-Mathlib kernel intermediate representation unifying:
* Functional operational semantics (`RoofLean.Lang.Semantics`),
* Quantitative `HardwareCost` & Roofline bounds (`RoofLean.Lang.Cost`),
* Asymptotic time / HBM-I/O complexity proofs (`RoofLean.Lang.Complexity`),
* Sound AMDGPU CDNA3 `s_waitcnt` scoreboard certification (`RoofLean.Lang.Sync`),
* LDS swizzle & MI300X wave64 register/occupancy checks (`RoofLean.Lang.Layout`),
* Direct lowering to official-XML CDNA3 machine blocks (`RoofLean.Lang.CompileCore`) and ELF64
  `verified.co` machine code (`RoofLeanTool.AmdgpuCoEmitter`).
-/

@[expose] public section

namespace RoofLean.Lang

open RoofLean.AMDGPU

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
    | .agpr => 1000
    | .sgpr => 2000
  (List.range r.count).map (fun i => off + r.base + i)

def maxVgprEnd (r : GRegSpan) : Nat :=
  match r.kind with | .vgpr => r.base + r.count | _ => 0

def maxAgprEnd (r : GRegSpan) : Nat :=
  match r.kind with | .agpr => r.base + r.count | _ => 0

def maxSgprEnd (r : GRegSpan) : Nat :=
  match r.kind with | .sgpr => r.base + r.count | _ => 0

end GRegSpan

/-- Scalar ALU operations in `roof_kernel`. -/
inductive GScalarOp where
  | mov
  | add
  | sub
  | cmpLt
  deriving Repr, DecidableEq, Inhabited

/-- Vector ALU operations in `roof_kernel` lowering directly to CDNA3 `VOP1`/`VOP2`/`VOP3`. -/
inductive GValuOp where
  | mov
  | add
  | xor
  | fma
  | exp
  | perm
  deriving Repr, DecidableEq, Inhabited

/-- Structured GPU kernel statement AST shared by functional, cost, sync, layout, and CDNA3 views. -/
inductive GStmt where
  | skip
  | comment (tag : String)
  | seq (s₁ s₂ : GStmt)
  | letScalar (dst : Nat) (op : GScalarOp) (src0 src1 : Nat)
  | valu (dst : GRegSpan) (op : GValuOp) (srcs : List GRegSpan) (flopsPerLane : Nat := 1)
  | mfma (accDst srcA srcB accSrc : GRegSpan) (m n k : Nat)
      (mnemonic : String := "v_mfma_f32_16x16x16_bf16")
  | hbmLoad (dst : GRegSpan) (addrVgpr srsrc soffset : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | hbmLoadToLds (addrVgpr srsrc soffset ldsOff : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | hbmStore (src : GRegSpan) (addrVgpr srsrc soffset : Nat) (width : GWidth)
      (coalescedTx elems : Nat)
  | ldsRead (dst : GRegSpan) (addrVgpr offset : Nat) (width : GWidth)
      (swizzle : GSwizzle) (replays : Nat := 0)
  | ldsWrite (addrVgpr : Nat) (src : GRegSpan) (offset : Nat) (width : GWidth)
      (swizzle : GSwizzle) (replays : Nat := 0)
  | waitVm (k : Nat)
  | waitLgkm (k : Nat)
  | waitBoth (vm lgkm : Nat)
  | barrier
  | ifScalar (tag : String) (condSgpr : Nat) (thenBr elseBr : GStmt)
  | predSplit (tag : String) (condSgpr : Nat) (thenCont elseCont : GStmt)
  | forRange (tag : String) (iterSgpr limitSgpr : Nat) (trips : GDimExpr) (body : GStmt)
  | pingPong (tag : String) (iterSgpr limitSgpr : Nat) (halfTrips : GDimExpr)
      (prolog phase0 phase1 epilog : GStmt)
  | ctaGrid (tag : String) (numCtas : GDimExpr) (wavesPerCta : Nat) (body : GStmt)
  | call (calleeName : String) (body : GStmt)
  deriving Repr, DecidableEq, Inhabited

/-- Complete GPU kernel declaration in `RoofLean.Lang`. -/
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
  deriving Repr, DecidableEq, Inhabited

def srsrcRegs (srsrc : Nat) : List Nat :=
  (List.range 4).map (fun i => 2000 + srsrc + i)

namespace GStmt

/-- Scoreboard hardware event of an atomic `GStmt`; `none` for composite/control-flow statements. -/
def atomicSbOp? : GStmt → Option SbOp
  | .letScalar dst .mov src0 _ => some (.valuOrMfma [2000 + src0] [2000 + dst])
  | .letScalar dst .add src0 src1 => some (.valuOrMfma [2000 + src0, 2000 + src1] [2000 + dst])
  | .letScalar dst .sub src0 src1 => some (.valuOrMfma [2000 + src0, 2000 + src1] [2000 + dst])
  | .letScalar _ .cmpLt src0 src1 => some (.valuOrMfma [2000 + src0, 2000 + src1] [])
  | .valu dst _ srcs _ => some (.valuOrMfma (srcs.flatMap GRegSpan.toSbRegs) dst.toSbRegs)
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      some (.valuOrMfma (srcA.toSbRegs ++ srcB.toSbRegs ++ accSrc.toSbRegs) accDst.toSbRegs)
  | .hbmLoad dst addrVgpr srsrc soffset _ _ _ =>
      some (.issueVm (addrVgpr :: srsrcRegs srsrc ++ [2000 + soffset]) dst.toSbRegs false)
  | .hbmLoadToLds addrVgpr srsrc soffset _ _ _ _ =>
      some (.issueVmLds (addrVgpr :: srsrcRegs srsrc ++ [2000 + soffset]))
  | .hbmStore src addrVgpr srsrc soffset _ _ _ =>
      some (.issueVm (src.toSbRegs ++ [addrVgpr] ++ srsrcRegs srsrc ++ [2000 + soffset]) [] true)
  | .ldsRead dst addrVgpr _ _ _ _ =>
      some (.issueLgkm [addrVgpr] dst.toSbRegs true false)
  | .ldsWrite addrVgpr src _ _ _ _ =>
      some (.issueLgkm (addrVgpr :: src.toSbRegs) [] false true)
  | .waitVm k => some (.waitcnt k 65535)
  | .waitLgkm k => some (.waitcnt 65535 k)
  | .waitBoth vm lgkm => some (.waitcnt vm lgkm)
  | .barrier => some .sBarrier
  | _ => none

def maxList (xs : List Nat) : Nat :=
  xs.foldl Nat.max 0

/-- 1-based VGPR watermark touched by any instruction in the statement. -/
def maxVgprUsed : GStmt → Nat
  | .skip | .comment _ | .letScalar .. | .waitVm _ | .waitLgkm _ | .waitBoth .. | .barrier => 0
  | .seq s₁ s₂ => Nat.max s₁.maxVgprUsed s₂.maxVgprUsed
  | .valu dst _ srcs _ => Nat.max dst.maxVgprEnd (maxList (srcs.map GRegSpan.maxVgprEnd))
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      Nat.max accDst.maxVgprEnd
        (Nat.max srcA.maxVgprEnd (Nat.max srcB.maxVgprEnd accSrc.maxVgprEnd))
  | .hbmLoad dst addrVgpr .. => Nat.max dst.maxVgprEnd (addrVgpr + 1)
  | .hbmLoadToLds addrVgpr .. => addrVgpr + 1
  | .hbmStore src addrVgpr .. => Nat.max src.maxVgprEnd (addrVgpr + 1)
  | .ldsRead dst addrVgpr .. => Nat.max dst.maxVgprEnd (addrVgpr + 1)
  | .ldsWrite addrVgpr src .. => Nat.max (addrVgpr + 1) src.maxVgprEnd
  | .ifScalar _ _ t e => Nat.max t.maxVgprUsed e.maxVgprUsed
  | .predSplit _ _ t e => Nat.max t.maxVgprUsed e.maxVgprUsed
  | .forRange _ _ _ _ body => body.maxVgprUsed
  | .pingPong _ _ _ _ p p0 p1 e =>
      Nat.max p.maxVgprUsed (Nat.max p0.maxVgprUsed (Nat.max p1.maxVgprUsed e.maxVgprUsed))
  | .ctaGrid _ _ _ body => body.maxVgprUsed
  | .call _ body => body.maxVgprUsed

/-- 1-based AGPR watermark touched by any instruction in the statement. -/
def maxAgprUsed : GStmt → Nat
  | .skip | .comment _ | .letScalar .. | .waitVm _ | .waitLgkm _ | .waitBoth .. | .barrier => 0
  | .seq s₁ s₂ => Nat.max s₁.maxAgprUsed s₂.maxAgprUsed
  | .valu dst _ srcs _ => Nat.max dst.maxAgprEnd (maxList (srcs.map GRegSpan.maxAgprEnd))
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      Nat.max accDst.maxAgprEnd
        (Nat.max srcA.maxAgprEnd (Nat.max srcB.maxAgprEnd accSrc.maxAgprEnd))
  | .hbmLoad dst .. => dst.maxAgprEnd
  | .hbmLoadToLds .. => 0
  | .hbmStore src .. => src.maxAgprEnd
  | .ldsRead dst .. => dst.maxAgprEnd
  | .ldsWrite _ src .. => src.maxAgprEnd
  | .ifScalar _ _ t e => Nat.max t.maxAgprUsed e.maxAgprUsed
  | .predSplit _ _ t e => Nat.max t.maxAgprUsed e.maxAgprUsed
  | .forRange _ _ _ _ body => body.maxAgprUsed
  | .pingPong _ _ _ _ p p0 p1 e =>
      Nat.max p.maxAgprUsed (Nat.max p0.maxAgprUsed (Nat.max p1.maxAgprUsed e.maxAgprUsed))
  | .ctaGrid _ _ _ body => body.maxAgprUsed
  | .call _ body => body.maxAgprUsed

/-- 1-based SGPR watermark touched by any instruction or loop/branch header in the statement. -/
def maxSgprUsed : GStmt → Nat
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth .. | .barrier => 0
  | .seq s₁ s₂ => Nat.max s₁.maxSgprUsed s₂.maxSgprUsed
  | .letScalar dst .mov src0 _ => Nat.max (dst + 1) (src0 + 1)
  | .letScalar dst .add src0 src1 => Nat.max (dst + 1) (Nat.max (src0 + 1) (src1 + 1))
  | .letScalar dst .sub src0 src1 => Nat.max (dst + 1) (Nat.max (src0 + 1) (src1 + 1))
  | .letScalar _ .cmpLt src0 src1 => Nat.max (src0 + 1) (src1 + 1)
  | .valu dst _ srcs _ => Nat.max dst.maxSgprEnd (maxList (srcs.map GRegSpan.maxSgprEnd))
  | .mfma accDst srcA srcB accSrc _ _ _ _ =>
      Nat.max accDst.maxSgprEnd
        (Nat.max srcA.maxSgprEnd (Nat.max srcB.maxSgprEnd accSrc.maxSgprEnd))
  | .hbmLoad _ _ srsrc soffset .. => Nat.max (srsrc + 4) (soffset + 1)
  | .hbmLoadToLds _ srsrc soffset .. => Nat.max (srsrc + 4) (soffset + 1)
  | .hbmStore _ _ srsrc soffset .. => Nat.max (srsrc + 4) (soffset + 1)
  | .ldsRead dst .. => dst.maxSgprEnd
  | .ldsWrite _ src .. => src.maxSgprEnd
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

end RoofLean.Lang
