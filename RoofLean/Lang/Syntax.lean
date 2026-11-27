/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Command
public import RoofLean.Lang.CompileCore
public import RoofLean.Lang.Cost

/-!
# `roof_kernel` Domain-Specific GPU Verification & Complexity Language (`RoofLean.Lang.Syntax`)

Declarative Lean 4 surface syntax for authoring AMD CDNA3 (`gfx942`) GPU kernels inside Lean 4,
including real AMDHSA kernarg ABI metadata, scalar parameter loads (`s_load_*`), address-arithmetic
VALU/SALU instructions, and global memory pointer loads/stores (`global_load_*`/`global_store_*`).
Each `roof_kernel Name (p₁ ... pₙ) where ...` declaration exports:
* `Name.body : GStmt`
* `Name.kernel : GKernel`
* `Name.compiled : Cdna3Program`
* `Name.cfg : SbCfg`
* `@[simp] def Name.env p₁ ... pₙ : String → Nat`
* `@[simp] def Name.cost p₁ ... pₙ : HardwareCost`
-/

public meta section

namespace RoofLean.Lang.Syntax

open Lean

declare_syntax_cat roof_dim
declare_syntax_cat roof_reg
declare_syntax_cat roof_vsrc
declare_syntax_cat roof_width
declare_syntax_cat roof_swizzle
declare_syntax_cat roof_arg
declare_syntax_cat roof_stmt

-- Symbolic dimensions
syntax num : roof_dim
syntax ident : roof_dim
syntax "(" roof_dim ")" : roof_dim
syntax:70 roof_dim " * " roof_dim:71 : roof_dim
syntax:70 roof_dim " / " roof_dim:71 : roof_dim
syntax:65 roof_dim " + " roof_dim:66 : roof_dim
syntax:65 roof_dim " - " roof_dim:66 : roof_dim
syntax "max(" roof_dim "," roof_dim ")" : roof_dim
syntax "min(" roof_dim "," roof_dim ")" : roof_dim

-- Registers & spans
syntax "v[" num "]" : roof_reg
syntax "v[" num ":" num "]" : roof_reg
syntax "a[" num "]" : roof_reg
syntax "a[" num ":" num "]" : roof_reg
syntax "s[" num "]" : roof_reg
syntax "s[" num ":" num "]" : roof_reg

-- Generalized VALU source operand (register or inline constant 0..64)
syntax roof_reg : roof_vsrc
syntax num : roof_vsrc

-- Memory widths & LDS swizzles
syntax "b32" : roof_width
syntax "b64" : roof_width
syntax "b128" : roof_width

syntax "linear(" num ")" : roof_swizzle
syntax "xor(" num "," num ")" : roof_swizzle
syntax "padded(" num "," num ")" : roof_swizzle

-- AMDHSA kernarg descriptors
syntax "ptr_ro" str "at" num : roof_arg
syntax "ptr_rw" str "at" num : roof_arg
syntax "arg_u32" str "at" num : roof_arg

-- Structured kernel statements
syntax "skip" : roof_stmt
syntax "note" str : roof_stmt
syntax "s_mov" "s[" num "]" "," "s[" num "]" : roof_stmt
syntax "s_movk" "s[" num "]" "," num : roof_stmt
syntax "s_add" "s[" num "]" "," "s[" num "]" "," "s[" num "]" : roof_stmt
syntax "s_add_imm" "s[" num "]" "," "s[" num "]" "," num : roof_stmt
syntax "s_sub" "s[" num "]" "," "s[" num "]" "," "s[" num "]" : roof_stmt
syntax "s_mul" "s[" num "]" "," "s[" num "]" "," "s[" num "]" : roof_stmt
syntax "s_lshl" "s[" num "]" "," "s[" num "]" "," num : roof_stmt
syntax "s_cmp_lt" "s[" num "]" "," "s[" num "]" : roof_stmt
syntax "s_load_x1" "s[" num "]" "," "s[" num ":" num "]" "," "off" num : roof_stmt
syntax "s_load_x2" "s[" num ":" num "]" "," "s[" num ":" num "]" "," "off" num : roof_stmt
syntax "s_load_x4" "s[" num ":" num "]" "," "s[" num ":" num "]" "," "off" num : roof_stmt
syntax "v_mov" roof_reg "," roof_reg : roof_stmt
syntax "v_add" roof_reg "," roof_reg "," roof_reg : roof_stmt
syntax "v_xor" roof_reg "," roof_reg "," roof_reg : roof_stmt
syntax "v_and" roof_reg "," roof_vsrc "," roof_reg : roof_stmt
syntax "v_shr" roof_reg "," roof_vsrc "," roof_reg : roof_stmt
syntax "v_shl" roof_reg "," roof_vsrc "," roof_reg : roof_stmt
syntax "v_xor_op" roof_reg "," roof_vsrc "," roof_reg : roof_stmt
syntax "v_add_op" roof_reg "," roof_vsrc "," roof_reg : roof_stmt
syntax "v_mul_lo" roof_reg "," roof_vsrc "," roof_vsrc : roof_stmt
syntax "v_lshl_add" roof_reg "," roof_vsrc "," roof_vsrc "," roof_vsrc : roof_stmt
syntax "v_mad_u24" roof_reg "," roof_vsrc "," roof_vsrc "," roof_vsrc : roof_stmt
syntax "v_fma" roof_reg "," roof_reg "," roof_reg "," roof_reg "lane_flops" num : roof_stmt
syntax "v_exp" roof_reg "," roof_reg "lane_flops" num : roof_stmt
syntax "v_perm" roof_reg "," roof_reg "," roof_reg "," roof_reg : roof_stmt
syntax "mfma" roof_reg "," roof_reg "," roof_reg "," roof_reg "shape" "(" num "," num "," num ")" str : roof_stmt
syntax "wmma" roof_reg "," roof_reg "," roof_reg "," roof_reg "shape" "(" num "," num "," num ")" str : roof_stmt
syntax "hbm_load" roof_reg "," "addr" "v[" num "]" "," "rsrc" "s[" num "]" "," "soff" "s[" num "]"
  "width" roof_width "tx" num "elems" num : roof_stmt
syntax "hbm_dma_lds" "addr" "v[" num "]" "," "rsrc" "s[" num "]" "," "soff" "s[" num "]" ","
  "lds_off" num "width" roof_width "tx" num "elems" num : roof_stmt
syntax "hbm_store" roof_reg "," "addr" "v[" num "]" "," "rsrc" "s[" num "]" "," "soff" "s[" num "]"
  "width" roof_width "tx" num "elems" num : roof_stmt
syntax "global_load" roof_reg "," "addr" "v[" num "]" "," "saddr" "s[" num ":" num "]" "," "off" num
  "width" roof_width "tx" num "elems" num : roof_stmt
syntax "global_store" roof_reg "," "addr" "v[" num "]" "," "saddr" "s[" num ":" num "]" "," "off" num
  "width" roof_width "tx" num "elems" num : roof_stmt
syntax "lds_read" roof_reg "," "addr" "v[" num "]" "," "off" num
  "width" roof_width "swizzle" roof_swizzle "replays" num : roof_stmt
syntax "lds_write" "addr" "v[" num "]" "," roof_reg "," "off" num
  "width" roof_width "swizzle" roof_swizzle "replays" num : roof_stmt
syntax "wait_vm" num : roof_stmt
syntax "wait_lgkm" num : roof_stmt
syntax "wait_both" num "," num : roof_stmt
syntax "wait_vs" num : roof_stmt
syntax "barrier" : roof_stmt
syntax "if_scalar" str "s[" num "]" "then" "{" roof_stmt* "}" "else" "{" roof_stmt* "}" : roof_stmt
syntax "pred_split" str "s[" num "]" "then" "{" roof_stmt* "}" "else" "{" roof_stmt* "}" : roof_stmt
syntax "for_range" str "s[" num "]" "<" "s[" num "]" "trips" roof_dim "{" roof_stmt* "}" : roof_stmt
syntax "ping_pong" str "s[" num "]" "<" "s[" num "]" "half_trips" roof_dim
  "prolog" "{" roof_stmt* "}" "phase0" "{" roof_stmt* "}"
  "phase1" "{" roof_stmt* "}" "epilog" "{" roof_stmt* "}" : roof_stmt
syntax "cta_grid" str "ctas" roof_dim "waves" num "{" roof_stmt* "}" : roof_stmt
syntax "call" str "{" roof_stmt* "}" : roof_stmt

syntax "roof_kernel " ident " (" ident* ") " "where"
  ("arch" ":=" str)?
  ("wavefront" ":=" num)?
  "lds" ":=" num
  "vgpr" ":=" num
  "agpr" ":=" num
  "sgpr" ":=" num
  ("abi" "{"
    "kernarg_bytes" ":=" num
    "wg_x" ":=" num
    "wg_y" ":=" num
    "wg_z" ":=" num
    "wi_mode" ":=" num
    "block_dim" ":=" "(" num "," num "," num ")"
    "kargs" "[" roof_arg,* "]"
  "}")?
  "body" "{" roof_stmt* "}" : command

partial def elabRoofDim : TSyntax `roof_dim → MacroM (TSyntax `term)
  | `(roof_dim| $n:num) => `(RoofLean.Lang.GDimExpr.const $n)
  | `(roof_dim| $x:ident) =>
      let nm := Syntax.mkStrLit x.getId.toString
      `(RoofLean.Lang.GDimExpr.param $nm)
  | `(roof_dim| ($d:roof_dim)) => elabRoofDim d
  | `(roof_dim| $a:roof_dim * $b:roof_dim) => do
      `(RoofLean.Lang.GDimExpr.mul $(← elabRoofDim a) $(← elabRoofDim b))
  | `(roof_dim| $a:roof_dim / $b:roof_dim) => do
      `(RoofLean.Lang.GDimExpr.div $(← elabRoofDim a) $(← elabRoofDim b))
  | `(roof_dim| $a:roof_dim + $b:roof_dim) => do
      `(RoofLean.Lang.GDimExpr.add $(← elabRoofDim a) $(← elabRoofDim b))
  | `(roof_dim| $a:roof_dim - $b:roof_dim) => do
      `(RoofLean.Lang.GDimExpr.sub $(← elabRoofDim a) $(← elabRoofDim b))
  | `(roof_dim| max($a:roof_dim, $b:roof_dim)) => do
      `(RoofLean.Lang.GDimExpr.max $(← elabRoofDim a) $(← elabRoofDim b))
  | `(roof_dim| min($a:roof_dim, $b:roof_dim)) => do
      `(RoofLean.Lang.GDimExpr.min $(← elabRoofDim a) $(← elabRoofDim b))
  | _ => Macro.throwUnsupported

def elabRoofReg : TSyntax `roof_reg → MacroM (TSyntax `term)
  | `(roof_reg| v[$n:num]) => `(RoofLean.Lang.GRegSpan.v $n 1)
  | `(roof_reg| v[$a:num : $b:num]) => `(RoofLean.Lang.GRegSpan.v $a ($b - $a + 1))
  | `(roof_reg| a[$n:num]) => `(RoofLean.Lang.GRegSpan.a $n 1)
  | `(roof_reg| a[$a:num : $b:num]) => `(RoofLean.Lang.GRegSpan.a $a ($b - $a + 1))
  | `(roof_reg| s[$n:num]) => `(RoofLean.Lang.GRegSpan.s $n 1)
  | `(roof_reg| s[$a:num : $b:num]) => `(RoofLean.Lang.GRegSpan.s $a ($b - $a + 1))
  | _ => Macro.throwUnsupported

def elabRoofVsrc : TSyntax `roof_vsrc → MacroM (TSyntax `term)
  | `(roof_vsrc| $r:roof_reg) => do `(RoofLean.Lang.GValuSrc.reg $(← elabRoofReg r))
  | `(roof_vsrc| $k:num) => `(RoofLean.Lang.GValuSrc.imm $k)
  | _ => Macro.throwUnsupported

def elabRoofArg : TSyntax `roof_arg → MacroM (TSyntax `term)
  | `(roof_arg| ptr_ro $nm:str at $offVal:num) =>
      `(RoofLean.Lang.GKernArg.mk $nm (RoofLean.Lang.GKernArgKind.globalPtr true) $offVal 8)
  | `(roof_arg| ptr_rw $nm:str at $offVal:num) =>
      `(RoofLean.Lang.GKernArg.mk $nm (RoofLean.Lang.GKernArgKind.globalPtr false) $offVal 8)
  | `(roof_arg| arg_u32 $nm:str at $offVal:num) =>
      `(RoofLean.Lang.GKernArg.mk $nm RoofLean.Lang.GKernArgKind.u32 $offVal 4)
  | _ => Macro.throwUnsupported

def elabRoofWidth : TSyntax `roof_width → MacroM (TSyntax `term)
  | `(roof_width| b32) => `(RoofLean.Lang.GWidth.b32)
  | `(roof_width| b64) => `(RoofLean.Lang.GWidth.b64)
  | `(roof_width| b128) => `(RoofLean.Lang.GWidth.b128)
  | _ => Macro.throwUnsupported

def elabRoofSwizzle : TSyntax `roof_swizzle → MacroM (TSyntax `term)
  | `(roof_swizzle| linear($s:num)) => `(RoofLean.Lang.GSwizzle.linear $s)
  | `(roof_swizzle| xor($t:num, $b:num)) => `(RoofLean.Lang.GSwizzle.xorSwizzle $t $b)
  | `(roof_swizzle| padded($s:num, $p:num)) => `(RoofLean.Lang.GSwizzle.padded $s $p)
  | _ => Macro.throwUnsupported

mutual

partial def elabRoofBlock (xs : Array (TSyntax `roof_stmt)) : MacroM (TSyntax `term) := do
  if xs.size = 0 then
    `(RoofLean.Lang.GStmt.skip)
  else
    let mut acc ← elabRoofStmt xs[xs.size - 1]!
    let mut idx := xs.size - 1
    while idx > 0 do
      idx := idx - 1
      let s ← elabRoofStmt xs[idx]!
      acc ← `(RoofLean.Lang.GStmt.seq $s $acc)
    return acc

partial def elabRoofStmt : TSyntax `roof_stmt → MacroM (TSyntax `term)
  | `(roof_stmt| skip) => `(RoofLean.Lang.GStmt.skip)
  | `(roof_stmt| note $tag:str) => `(RoofLean.Lang.GStmt.comment $tag)
  | `(roof_stmt| s_mov s[$d:num], s[$s0:num]) =>
      `(RoofLean.Lang.GStmt.letScalar $d RoofLean.Lang.GScalarOp.mov $s0 0)
  | `(roof_stmt| s_movk s[$d:num], $immVal:num) =>
      `(RoofLean.Lang.GStmt.letScalar $d (RoofLean.Lang.GScalarOp.movk $immVal) 0 0)
  | `(roof_stmt| s_add s[$d:num], s[$s0:num], s[$s1:num]) =>
      `(RoofLean.Lang.GStmt.letScalar $d RoofLean.Lang.GScalarOp.add $s0 $s1)
  | `(roof_stmt| s_add_imm s[$d:num], s[$s0:num], $immVal:num) =>
      `(RoofLean.Lang.GStmt.letScalar $d (RoofLean.Lang.GScalarOp.addImm $immVal) $s0 0)
  | `(roof_stmt| s_sub s[$d:num], s[$s0:num], s[$s1:num]) =>
      `(RoofLean.Lang.GStmt.letScalar $d RoofLean.Lang.GScalarOp.sub $s0 $s1)
  | `(roof_stmt| s_mul s[$d:num], s[$s0:num], s[$s1:num]) =>
      `(RoofLean.Lang.GStmt.letScalar $d RoofLean.Lang.GScalarOp.mul $s0 $s1)
  | `(roof_stmt| s_lshl s[$d:num], s[$s0:num], $immVal:num) =>
      `(RoofLean.Lang.GStmt.letScalar $d (RoofLean.Lang.GScalarOp.shl $immVal) $s0 0)
  | `(roof_stmt| s_cmp_lt s[$s0:num], s[$s1:num]) =>
      `(RoofLean.Lang.GStmt.letScalar $s0 RoofLean.Lang.GScalarOp.cmpLt $s0 $s1)
  | `(roof_stmt| s_load_x1 s[$d:num], s[$sb:num : $_], off $offVal:num) =>
      `(RoofLean.Lang.GStmt.sLoad $d 1 $sb $offVal)
  | `(roof_stmt| s_load_x2 s[$d:num : $_], s[$sb:num : $_], off $offVal:num) =>
      `(RoofLean.Lang.GStmt.sLoad $d 2 $sb $offVal)
  | `(roof_stmt| s_load_x4 s[$d:num : $_], s[$sb:num : $_], off $offVal:num) =>
      `(RoofLean.Lang.GStmt.sLoad $d 4 $sb $offVal)
  | `(roof_stmt| v_mov $d:roof_reg, $s0:roof_reg) => do
      `(RoofLean.Lang.GStmt.valu $(← elabRoofReg d) RoofLean.Lang.GValuOp.mov [$(← elabRoofReg s0)] 1)
  | `(roof_stmt| v_add $d:roof_reg, $s0:roof_reg, $s1:roof_reg) => do
      `(RoofLean.Lang.GStmt.valu $(← elabRoofReg d) RoofLean.Lang.GValuOp.add [$(← elabRoofReg s0), $(← elabRoofReg s1)] 1)
  | `(roof_stmt| v_xor $d:roof_reg, $s0:roof_reg, $s1:roof_reg) => do
      `(RoofLean.Lang.GStmt.valu $(← elabRoofReg d) RoofLean.Lang.GValuOp.xor [$(← elabRoofReg s0), $(← elabRoofReg s1)] 1)
  | `(roof_stmt| v_and $d:roof_reg, $s0:roof_vsrc, $s1:roof_reg) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.and_
          [$(← elabRoofVsrc s0), RoofLean.Lang.GValuSrc.reg $(← elabRoofReg s1)] 1)
  | `(roof_stmt| v_shr $d:roof_reg, $s0:roof_vsrc, $s1:roof_reg) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.shr
          [$(← elabRoofVsrc s0), RoofLean.Lang.GValuSrc.reg $(← elabRoofReg s1)] 1)
  | `(roof_stmt| v_shl $d:roof_reg, $s0:roof_vsrc, $s1:roof_reg) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.shl
          [$(← elabRoofVsrc s0), RoofLean.Lang.GValuSrc.reg $(← elabRoofReg s1)] 1)
  | `(roof_stmt| v_xor_op $d:roof_reg, $s0:roof_vsrc, $s1:roof_reg) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.xor
          [$(← elabRoofVsrc s0), RoofLean.Lang.GValuSrc.reg $(← elabRoofReg s1)] 1)
  | `(roof_stmt| v_add_op $d:roof_reg, $s0:roof_vsrc, $s1:roof_reg) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.add
          [$(← elabRoofVsrc s0), RoofLean.Lang.GValuSrc.reg $(← elabRoofReg s1)] 1)
  | `(roof_stmt| v_mul_lo $d:roof_reg, $s0:roof_vsrc, $s1:roof_vsrc) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.mulLo
          [$(← elabRoofVsrc s0), $(← elabRoofVsrc s1)] 1)
  | `(roof_stmt| v_lshl_add $d:roof_reg, $s0:roof_vsrc, $s1:roof_vsrc, $s2:roof_vsrc) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.lshlAdd
          [$(← elabRoofVsrc s0), $(← elabRoofVsrc s1), $(← elabRoofVsrc s2)] 1)
  | `(roof_stmt| v_mad_u24 $d:roof_reg, $s0:roof_vsrc, $s1:roof_vsrc, $s2:roof_vsrc) => do
      `(RoofLean.Lang.GStmt.valuOp $(← elabRoofReg d) RoofLean.Lang.GValuOp.madU24
          [$(← elabRoofVsrc s0), $(← elabRoofVsrc s1), $(← elabRoofVsrc s2)] 1)
  | `(roof_stmt| v_fma $d:roof_reg, $s0:roof_reg, $s1:roof_reg, $s2:roof_reg lane_flops $fl:num) => do
      `(RoofLean.Lang.GStmt.valu $(← elabRoofReg d) RoofLean.Lang.GValuOp.fma
          [$(← elabRoofReg s0), $(← elabRoofReg s1), $(← elabRoofReg s2)] $fl)
  | `(roof_stmt| v_exp $d:roof_reg, $s0:roof_reg lane_flops $fl:num) => do
      `(RoofLean.Lang.GStmt.valu $(← elabRoofReg d) RoofLean.Lang.GValuOp.exp [$(← elabRoofReg s0)] $fl)
  | `(roof_stmt| v_perm $d:roof_reg, $s0:roof_reg, $s1:roof_reg, $s2:roof_reg) => do
      `(RoofLean.Lang.GStmt.valu $(← elabRoofReg d) RoofLean.Lang.GValuOp.perm
          [$(← elabRoofReg s0), $(← elabRoofReg s1), $(← elabRoofReg s2)] 1)
  | `(roof_stmt| mfma $d:roof_reg, $a:roof_reg, $b:roof_reg, $c:roof_reg shape ($m:num, $n:num, $k:num) $mn:str) => do
      `(RoofLean.Lang.GStmt.mfma $(← elabRoofReg d) $(← elabRoofReg a) $(← elabRoofReg b)
          $(← elabRoofReg c) $m $n $k $mn)
  | `(roof_stmt| wmma $d:roof_reg, $a:roof_reg, $b:roof_reg, $c:roof_reg shape ($m:num, $n:num, $k:num) $mn:str) => do
      `(RoofLean.Lang.GStmt.wmma $(← elabRoofReg d) $(← elabRoofReg a) $(← elabRoofReg b)
          $(← elabRoofReg c) $m $n $k $mn)
  | `(roof_stmt| hbm_load $d:roof_reg, addr v[$av:num], rsrc s[$sr:num], soff s[$so:num] width $w:roof_width tx $txCnt:num elems $elCnt:num) => do
      `(RoofLean.Lang.GStmt.hbmLoad $(← elabRoofReg d) $av $sr $so $(← elabRoofWidth w) $txCnt $elCnt)
  | `(roof_stmt| hbm_dma_lds addr v[$av:num], rsrc s[$sr:num], soff s[$so:num], lds_off $lo:num width $w:roof_width tx $txCnt:num elems $elCnt:num) => do
      `(RoofLean.Lang.GStmt.hbmLoadToLds $av $sr $so $lo $(← elabRoofWidth w) $txCnt $elCnt)
  | `(roof_stmt| hbm_store $sr:roof_reg, addr v[$av:num], rsrc s[$sr2:num], soff s[$so:num] width $w:roof_width tx $txCnt:num elems $elCnt:num) => do
      `(RoofLean.Lang.GStmt.hbmStore $(← elabRoofReg sr) $av $sr2 $so $(← elabRoofWidth w) $txCnt $elCnt)
  | `(roof_stmt| global_load $d:roof_reg, addr v[$av:num], saddr s[$sa:num : $_], off $offVal:num width $w:roof_width tx $txCnt:num elems $elCnt:num) => do
      `(RoofLean.Lang.GStmt.globalLoad $(← elabRoofReg d) $av $sa $offVal $(← elabRoofWidth w) $txCnt $elCnt)
  | `(roof_stmt| global_store $sr:roof_reg, addr v[$av:num], saddr s[$sa:num : $_], off $offVal:num width $w:roof_width tx $txCnt:num elems $elCnt:num) => do
      `(RoofLean.Lang.GStmt.globalStore $(← elabRoofReg sr) $av $sa $offVal $(← elabRoofWidth w) $txCnt $elCnt)
  | `(roof_stmt| lds_read $d:roof_reg, addr v[$av:num], off $offVal:num width $w:roof_width swizzle $sw:roof_swizzle replays $repCnt:num) => do
      `(RoofLean.Lang.GStmt.ldsRead $(← elabRoofReg d) $av $offVal $(← elabRoofWidth w) $(← elabRoofSwizzle sw) $repCnt)
  | `(roof_stmt| lds_write addr v[$av:num], $s:roof_reg, off $offVal:num width $w:roof_width swizzle $sw:roof_swizzle replays $repCnt:num) => do
      `(RoofLean.Lang.GStmt.ldsWrite $av $(← elabRoofReg s) $offVal $(← elabRoofWidth w) $(← elabRoofSwizzle sw) $repCnt)
  | `(roof_stmt| wait_vm $k:num) => `(RoofLean.Lang.GStmt.waitVm $k)
  | `(roof_stmt| wait_lgkm $k:num) => `(RoofLean.Lang.GStmt.waitLgkm $k)
  | `(roof_stmt| wait_both $vm:num, $lg:num) => `(RoofLean.Lang.GStmt.waitBoth $vm $lg)
  | `(roof_stmt| wait_vs $k:num) => `(RoofLean.Lang.GStmt.waitVs $k)
  | `(roof_stmt| barrier) => `(RoofLean.Lang.GStmt.barrier)
  | `(roof_stmt| if_scalar $tag:str s[$c:num] then { $ts:roof_stmt* } else { $es:roof_stmt* }) => do
      `(RoofLean.Lang.GStmt.ifScalar $tag $c $(← elabRoofBlock ts) $(← elabRoofBlock es))
  | `(roof_stmt| pred_split $tag:str s[$c:num] then { $ts:roof_stmt* } else { $es:roof_stmt* }) => do
      `(RoofLean.Lang.GStmt.predSplit $tag $c $(← elabRoofBlock ts) $(← elabRoofBlock es))
  | `(roof_stmt| for_range $tag:str s[$it:num] < s[$lm:num] trips $tr:roof_dim { $bs:roof_stmt* }) => do
      `(RoofLean.Lang.GStmt.forRange $tag $it $lm $(← elabRoofDim tr) $(← elabRoofBlock bs))
  | `(roof_stmt| ping_pong $tag:str s[$it:num] < s[$lm:num] half_trips $ht:roof_dim prolog { $ps:roof_stmt* } phase0 { $p0s:roof_stmt* } phase1 { $p1s:roof_stmt* } epilog { $eps:roof_stmt* }) => do
      `(RoofLean.Lang.GStmt.pingPong $tag $it $lm $(← elabRoofDim ht)
          $(← elabRoofBlock ps) $(← elabRoofBlock p0s) $(← elabRoofBlock p1s) $(← elabRoofBlock eps))
  | `(roof_stmt| cta_grid $tag:str ctas $nc:roof_dim waves $w:num { $bs:roof_stmt* }) => do
      `(RoofLean.Lang.GStmt.ctaGrid $tag $(← elabRoofDim nc) $w $(← elabRoofBlock bs))
  | `(roof_stmt| call $nm:str { $bs:roof_stmt* }) => do
      `(RoofLean.Lang.GStmt.call $nm $(← elabRoofBlock bs))
  | _ => Macro.throwUnsupported

end

private def buildEnvBody (ps : Array (TSyntax `ident)) (nmId : TSyntax `ident) : MacroM (TSyntax `term) := do
  let mut acc : TSyntax `term ← `(0)
  let mut idx := ps.size
  while idx > 0 do
    idx := idx - 1
    let p := ps[idx]!
    let lit := Syntax.mkStrLit p.getId.toString
    acc ← `(if $nmId == $lit then ($p : Nat) else $acc)
  return acc

macro_rules
  | `(roof_kernel $kId:ident ($pIds:ident*) where
        $[arch := $archLit?:str]?
        $[wavefront := $wfLit?:num]?
        lds := $ldsSz:num
        vgpr := $vgprCnt:num
        agpr := $agprCnt:num
        sgpr := $sgprCnt:num
        $[abi {
          kernarg_bytes := $kaBytes:num
          wg_x := $wgXFlag:num
          wg_y := $wgYFlag:num
          wg_z := $wgZFlag:num
          wi_mode := $wiMode:num
          block_dim := ($bx:num, $byDim:num, $bz:num)
          kargs [$kArgs:roof_arg,*]
        }]?
        body { $stmts:roof_stmt* }) => do
      let kNameStr := Syntax.mkStrLit kId.getId.toString
      let archTerm : TSyntax `str := archLit?.getD (Syntax.mkStrLit "gfx942")
      let wfTerm : TSyntax `num := wfLit?.getD (Syntax.mkNumLit "64")
      let paramStrs ← pIds.mapM fun p => pure (Syntax.mkStrLit p.getId.toString)
      let bodyTerm ← elabRoofBlock stmts
      let nmId := mkIdent `nm
      let envLookup ← buildEnvBody pIds nmId
      let bodyId := mkIdent `body
      let kernelId := mkIdent `kernel
      let compiledId := mkIdent `compiled
      let cfgId := mkIdent `cfg
      let envId := mkIdent `env
      let costId := mkIdent `cost
      let paramListTerm ← `([$[$paramStrs],*])
      let abiTerm ← match kaBytes, wgXFlag, wgYFlag, wgZFlag, wiMode, bx, byDim, bz, kArgs with
        | some kb, some wx, some wy, some wz, some wm, some b0, some b1, some b2, some ka => do
            let argArr ← ka.getElems.mapM elabRoofArg
            let argList ← `([$[$argArr],*])
            `(RoofLean.Lang.GAbiConfig.mk
                $argList $kb ($wx != 0) ($wy != 0) ($wz != 0) $wm ($b0, $b1, $b2))
        | _, _, _, _, _, _, _, _, _ => `({})
      let envFnTerm ← pIds.foldrM
        (fun p acc => `(fun ($p : Nat) => $acc))
        (← `(fun ($nmId : String) => $envLookup))
      let costCallTerm ← pIds.foldlM
        (fun fn p => `($fn $p))
        (← `($envId))
      let costBodyTerm ← `(RoofLean.Lang.stmtCost $costCallTerm $bodyId)
      let costFnTerm ← pIds.foldrM
        (fun p acc => `(fun ($p : Nat) => $acc))
        costBodyTerm
      `(namespace $kId
          def $bodyId : RoofLean.Lang.GStmt := $bodyTerm
          def $kernelId : RoofLean.Lang.GKernel :=
            RoofLean.Lang.GKernel.mk
              $kNameStr $archTerm $paramListTerm
              $ldsSz $vgprCnt $agprCnt $sgprCnt 0 $wfTerm 256 $bodyId $abiTerm
          def $compiledId : RoofLean.Lang.Cdna3Program :=
            RoofLean.Lang.compileKernel $kernelId
          def $cfgId : RoofLean.AMDGPU.SbCfg :=
            RoofLean.Lang.Cdna3Program.toSbCfg $compiledId
          @[simp] def $envId := $envFnTerm
          @[simp] def $costId := $costFnTerm
        end $kId)

end RoofLean.Lang.Syntax
