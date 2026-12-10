/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Affine
public import OpLean.Language.Ast

/-!
# Tile language: syntax (`OpLean.Tile.Syntax`)

A typed tile language mirroring the core of TileLang (`tile-ai/tilelang`): a kernel is a body run
by every workgroup of a symbolic grid `gridX × gridY` (block ids `bx, by`), with `waves` waves of
32 lanes per workgroup. Values have **whole-tile array semantics**: no wave or lane index appears in
the user semantics; waves only appear in layouts and in the per-wave effects of the type system.

* **Element types** `DType` (`bf16`, `f16`, `f32`, `i8`, `i32`, `u32`): every buffer carries its
  dtype; elements are stored in the low `bits` of a 32-bit word. Conversions and matrix-multiply
  steps are interpreted by an `ElemModel` (`OpLean.Tile.Semantics`); only `bf16 ↔ f32` and the
  `bf16 × bf16 → f32` WMMA step are implemented and admitted by the type system today
  (`CvtOk`, `MmaOk` are the extension points).
* **Global memory**: kernel buffers `GBuf` (dtype, role input/output) and logical 2-D **views**
  `GView` on them with symbolic shape, offset and element strides (`Lin`, linear in the launch
  parameters): transpose = swapped strides, broadcast = zero stride, reshape = another view of the
  same buffer. Output views carry an **ownership** spec per axis (`Own`): which tile of the view
  each block owns.
* **On-chip buffers**: `alloc_shared` (`SBuf`: shape, dtype, swizzle layout) and `alloc_fragment`
  (`FBuf`: shape, dtype, register layout `FLayout` — generic block distribution, WMMA A/B/C
  operand layouts, row/column vectors aligned with a wave grid, replicated).
* **Statements** `Stmt`: tile `copy` between global views / shared / fragments (optionally masked
  for non-divisible tails; dtype conversion on the fly; read-only data-dependent `gather` rows),
  `fill`, `gemm` (`C += A · Bᵀ` on shared or fragment operands), element-wise `map` given by a
  `WordExpr` (the word-expression language of `OpLean.Language.Ast`, with row/column broadcast
  operands, kernel scalars and literals; its `.reduce` is a row all-reduce), GEMM-style `epi`
  given by an `EpilogueAst`, row/column `reduce` (cross-wave through a shared scratch buffer),
  serial / pipelined `loop`s over symbolic trip counts with loop-carried fragments, uniform
  conditionals `ite`, explicit `barrier`s (control-flow boundaries are implicit barriers).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Language

/-- A machine word; an element of dtype `d` occupies its low `d.bits` bits. -/
abbrev Word := BitVec 32

/-- Element types. -/
inductive DType where
  | bf16
  | f16
  | f32
  | i8
  | i32
  | u32
  deriving Repr, DecidableEq, Inhabited

def DType.bits : DType → Nat
  | .bf16 | .f16 => 16
  | .f32 | .i32 | .u32 => 32
  | .i8 => 8

def DType.bytes (d : DType) : Nat := d.bits / 8

/-- 32-bit word dtypes: the element-wise word language operates on these. -/
def DType.isWord : DType → Bool
  | .f32 | .i32 | .u32 => true
  | _ => false

/-- Role of a kernel buffer. -/
inductive Role where
  | input
  | output
  deriving Repr, DecidableEq, Inhabited

/-- A kernel buffer (one pointer argument). -/
structure GBuf where
  name : String := ""
  dt : DType
  role : Role
  deriving Repr, DecidableEq, Inhabited

/-- Grid axes. -/
inductive Axis where
  | x
  | y
  deriving Repr, DecidableEq, Inhabited

/-- Ownership of one axis of an output view: the whole extent, or the `size`-wide tile number
`b_ax` (block `b` owns indices `[size · b_ax, size · b_ax + size)`). -/
inductive Own where
  | full
  | tile (ax : Axis) (size : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- A logical 2-D view of buffer `buf`: for block `(bx, by)`, element `(i, j)` (for `i < rows`,
`j < cols`) is element `off + bx·bxs + by·bys + i·rs + j·cs` of the buffer (`bxs`/`bys`: per-block
base strides, e.g. the head stride of multi-head attention; `0` for a shared view). -/
structure GView where
  buf : Nat
  off : Lin := []
  bxs : Lin := []
  bys : Lin := []
  rows : Lin
  cols : Lin
  rs : Lin
  cs : Lin := Lin.const 1
  ownR : Own := .full
  ownC : Own := .full
  deriving Repr, DecidableEq, Inhabited

/-- Shared-memory layouts (semantically transparent; they matter for bank conflicts / lowering). -/
inductive SLayout where
  | rowMajor
  | xorSwizzle (bits : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- WMMA operand roles. -/
inductive WRole where
  | a
  | b
  | c
  deriving Repr, DecidableEq, Inhabited

/-- Fragment (register) layouts over a `wr × wc` wave grid (`wr · wc = waves`):
* `blk` — wave `(i, j)` holds block `(i, j)` of the tile, lanes round-robin inside;
* `wmma .a` — `M × K` operand, wave `(i, j)` holds row block `i` (replicated over `j`);
* `wmma .b` — `N × K` (= `Bᵀ`) operand, wave `(i, j)` holds row block `j` (replicated over `i`);
* `wmma .c` — `M × N` accumulator, wave `(i, j)` holds block `(i, j)` in the 16×16 C layout;
* `rowv` — `M × 1` per-row vector aligned with a `wr × wc` grid (row block `i`, replicated over `j`);
* `colv` — `1 × N` per-column vector (column block `j`, replicated over `i`);
* `rep` — replicated in every lane (small tiles, scalars). -/
inductive FLayout where
  | blk (wr wc : Nat)
  | wmma (role : WRole) (wr wc : Nat)
  | rowv (wr wc : Nat)
  | colv (wr wc : Nat)
  | rep
  deriving Repr, DecidableEq, Inhabited

/-- `T.alloc_shared`. -/
structure SBuf where
  rows : Nat
  cols : Nat
  dt : DType
  layout : SLayout := .rowMajor
  deriving Repr, DecidableEq, Inhabited

/-- `T.alloc_fragment`. -/
structure FBuf where
  rows : Nat
  cols : Nat
  dt : DType
  layout : FLayout
  deriving Repr, DecidableEq, Inhabited

/-- Broadcast of a fragment operand of an element-wise map: full tile, per-row vector (`R × 1`,
element `(i, 0)`), per-column vector (`1 × C`, element `(0, j)`). -/
inductive Bcast where
  | full
  | row
  | col
  deriving Repr, DecidableEq, Inhabited

/-- Operands of an element-wise map (`WordExpr.input k` refers to operand `k`). -/
inductive Operand where
  | fr (f : Nat) (bc : Bcast := .full)
  | scalar (k : Nat)
  | lit (w : Word)
  deriving Repr, DecidableEq, Inhabited

/-- Reduction operators of `reduce`: the word reductions of `OpLean.Language.Ast` and `f32` max. -/
inductive RedOp where
  | word (op : WordRedOp)
  | fmax
  deriving Repr, DecidableEq, Inhabited

/-- Reduction direction: `rows` reduces each row (result `R × 1`), `cols` each column (`1 × C`). -/
inductive RedDim where
  | rows
  | cols
  deriving Repr, DecidableEq, Inhabited

/-- Tile locations. `view v r c`: the tile of view `v` with origin `(r, c)` (shape from the other
endpoint); `gather v idx ir ic c`: rows `idx[ir + i, ic]` of view `v` starting at column `c`
(read-only, data-dependent row indices from view `idx`). -/
inductive Loc where
  | view (v : Nat) (r c : AExpr)
  | sh (s : Nat)
  | fr (f : Nat)
  | gather (v idx : Nat) (ir ic c : AExpr)
  deriving Repr, DecidableEq, Inhabited

/-- Uniform conditions (on block ids, iterators and launch parameters only). -/
inductive Cond where
  | le (a b : AExpr)
  | lt (a : AExpr) (d : Lin)
  deriving Repr, DecidableEq, Inhabited

/-- Statements. -/
inductive Stmt where
  | skip
  | barrier
  | seq (a b : Stmt)
  /-- `T.Pipelined` / serial loop: iterator `it` runs over `[0, trips)`; `stages` is a scheduling
  hint (multi-buffering), the semantics is serial. -/
  | loop (it : Nat) (trips : Lin) (stages : Nat) (body : Stmt)
  | ite (c : Cond) (t e : Stmt)
  | copy (src dst : Loc) (mask : Bool := false)
  | fill (dst : Loc) (w : Word)
  /-- `C += A · Bᵀ` (`A : M × K`, `B : N × K`, `C : M × N`), K-steps of 16 in order. -/
  | gemm (a b : Loc) (c : Nat)
  /-- `dst[i, j] := e(operands at (i, j))`. -/
  | map (dst : Nat) (e : WordExpr) (ops : List Operand)
  /-- `f[i, j] := e(f[i, j])` (GEMM epilogues). -/
  | epi (f : Nat) (e : EpilogueAst)
  /-- Row / column reduction in butterfly order, cross-wave through `scratch` if needed. -/
  | reduce (dst src : Nat) (op : RedOp) (dim : RedDim) (scratch : Option Nat := none)
  deriving Repr, DecidableEq, Inhabited

/-- A tile program (kernel). -/
structure Prog where
  name : String
  waves : Nat
  gridX : Lin
  gridY : Lin
  bufs : List GBuf
  views : List GView
  shared : List SBuf
  frags : List FBuf
  /-- Launch-time shape facts `a ≤ b` (e.g. `M ≤ 128·gy` for a ceil-div grid). -/
  facts : List (Lin × Lin) := []
  /-- Gather obligations `(v, idx)`: every element of view `idx` is a valid row of view `v`. -/
  gathers : List (Nat × Nat) := []
  body : Stmt
  deriving Repr, Inhabited

/-- Infix sequencing helper. -/
def Stmt.seqs : List Stmt → Stmt
  | [] => .skip
  | [s] => s
  | s :: ss => .seq s (Stmt.seqs ss)

end OpLean.TileLang
