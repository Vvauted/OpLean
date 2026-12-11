/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.CompileRow

/-!
# Tile elaboration: vector-row programs (`OpLean.Tile.ElabVec`)

The third elaborated fragment of the tile language: **vector-row programs**, whose fragments are
rows of `C = k · 32 · NW` `f32` words (`k = 2^m` words per lane) or `1 × 1` lane vectors, one row
per workgroup with **row index `by`** (so `rmsNorm256` and `softmax256` of `OpLean.Tile.Examples`
elaborate as written: 4 waves, rows of 256 = 2 words per lane, a zero-row-stride weight view, an
`f32` max reduction). They elaborate onto the row-tile leaves of the IR (`loadRows`,
`storeRows`), `tileMap`, `tileReduce` (incl. the `f32` max butterfly), with a matrix prologue for
the constants:

* lane `(w, l)` holds, in tile register `k·f + e` (`e < k`), column `e · 32 NW + 32 w + l` of
  fragment `f` — every fragment (also `1 × 1`) owns `k` registers;
* `copy view → fr` (`loadRows`, row stride `R` of the view: `R = 0` is a broadcast row) and
  `copy fr → view` (`storeRows`, `C ≤ R`);
* `map` (`vExpr`): every node of the `WordExpr` is `k` `tileMap`s; a `WordExpr.reduce` (and the
  `reduce` statement, `vRed`) is `k` per-element workgroup butterflies (`tileReduce`, stages
  `log₂ (32 NW)`) followed by `m` cross-element stages (`tileMap` with the butterfly combine: `fma`
  with the register `1.0` for `fsum`, `fmax`, `add`), i.e. exactly the butterfly of the whole row
  in the order of `bfly` (element `e` of lane `L` receives the view of column `e · 32 NW + L`, as
  `WordExpr.eval` specifies for a `WordExpr.reduce`). The `reduce` statement is lane-free in the
  tile semantics (`RedOp.finish` of the view of lane `0`): its final map is a move for the word
  reductions (all views agree) and the canonicalising `v_sub_f32 r, r, 0.0` for the `f32` maximum
  (`vFinOp`: the views agree up to NaN payloads, the canonical NaN makes them equal);
* constants `0`, `-∞` (matrix prologue), `1.0` (`vOne`: `385 · (-∞)` by integer doubling), kernel
  scalars (matrix prologue broadcasts);
* phases: every statement of a `seq` is separated by a barrier, so each elaborated statement is one
  phase of `phaseRaceCheck` (loads and element-wise maps: read-only; stores: row store;
  reductions: scalar).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

/-! ## Geometry -/

/-- Row width of a vector-row program: the widest fragment. -/
def vC (p : Prog) : Nat := p.frags.foldl (fun m F => max m F.cols) 1

/-- Words per lane. -/
def vK (p : Prog) : Nat := vC p / (32 * p.waves)

/-- Cross-element butterfly stages (`vK = 2 ^ vM`). -/
def vM (p : Prog) : Nat := Nat.log2 (vK p)

/-- A vector-row fragment: `1 × C` `f32`. -/
def vRowFragB (p : Prog) (F : FBuf) : Bool := decide (F.rows = 1 ∧ F.cols = vC p ∧ F.dt = .f32)

/-- A vector lane fragment: `1 × C` or `1 × 1` `f32` (lane-indexed, `k` registers). -/
def vLaneFragB (p : Prog) (F : FBuf) : Bool :=
  decide (F.rows = 1 ∧ (F.cols = vC p ∨ F.cols = 1) ∧ F.dt = .f32)

def isVRowFrag (p : Prog) (f : Nat) : Bool :=
  match p.frags[f]? with
  | some F => vRowFragB p F
  | none => false

def isVLaneFrag (p : Prog) (f : Nat) : Bool :=
  match p.frags[f]? with
  | some F => vLaneFragB p F
  | none => false

/-! ## Registers -/

/-- First register of fragment `f`. -/
def fR (p : Prog) (f : Nat) : Nat := vK p * f

/-- Constant `0`. -/
def vzR (p : Prog) : Nat := vK p * p.frags.length

/-- Constant `-∞`. -/
def vnR (p : Prog) : Nat := vzR p + 1

/-- Constant `1.0`. -/
def voR (p : Prog) : Nat := vzR p + 2

/-- Auxiliary register of `vOne`. -/
def vaR (p : Prog) : Nat := vzR p + 3

/-- Kernel scalar `q`. -/
def vcR (p : Prog) (q : Nat) : Nat := vzR p + 4 + q

/-- First temporary. -/
def vtR (p : Prog) (nS : Nat) : Nat := vzR p + 4 + nS

/-- Register of element `e` of an operand reference `(base, vec)`: `base + e` for a vector,
`base` for a constant / scalar. -/
def oreg (r : Nat × Bool) (e : Nat) : Nat := if r.2 then r.1 + e else r.1

/-! ## Code -/

/-- Operand reference. -/
def vOperand (p : Prog) (nS : Nat) (ops : List Operand) (k : Nat) : Option (Nat × Bool) :=
  match ops.getD k (.lit 0) with
  | .fr f _ => if isVLaneFrag p f then some (fR p f, true) else none
  | .scalar q => if q < nS then some (vcR p q, false) else none
  | .lit w =>
      if w = 0#32 then some (vzR p, false)
      else if w = 0xFF800000#32 then some (vnR p, false) else none

/-- `k` element-wise maps `dst + e := op (srcs at element e)`. -/
def vMapN (k dst : Nat) (op : HMapOp) (srcs : List (Nat × Bool)) (fl : Nat) : HStmt :=
  seqN (fun e => .tileMap (.vec (dst + e)) op (srcs.map fun r => .vec (oreg r e)) fl) k

/-- Cross-element combine of a butterfly kind. -/
def crossOp : HReduceKind → HMapOp
  | .sum => .fma
  | .fmax => .fmax
  | _ => .add

/-- Sources of the cross-element combine at stage `s`, element `e` of block `b`
(partner `e xor 2^s` first, as `butterflyStepVal`). -/
def crossSrcs (kind : HReduceKind) (one b s e : Nat) : List TileReg :=
  match kind with
  | .sum => [.vec (b + (e ^^^ 2 ^ s)), .vec one, .vec (b + e)]
  | _ => [.vec (b + (e ^^^ 2 ^ s)), .vec (b + e)]

/-- Cross-element stages `s < n`: block `b + s·k` to block `b + (s+1)·k`. -/
def vCross (kind : HReduceKind) (k one b : Nat) : Nat → HStmt
  | 0 => .skip
  | s + 1 => .seq (vCross kind k one b s)
      (seqN (fun e => .tileMap (.vec (b + (s + 1) * k + e)) (crossOp kind)
        (crossSrcs kind one (b + s * k) s e) 1) k)

/-- Reduction code: per-element workgroup butterflies of `src` into block `nx`, then `m` cross
stages; result block `nx + m·k`. -/
def vRed (kind : HReduceKind) (k m stg one : Nat) (src : Nat × Bool) (nx : Nat) : HStmt :=
  .seq (seqN (fun e => .tileReduce (.vec (nx + e)) (.vec (oreg src e)) kind 1 stg) k)
    (vCross kind k one nx m)

/-- **Expression code**: code, result reference, next free register. -/
def vExpr (p : Prog) (nS : Nat) (ops : List Operand) :
    Nat → WordExpr → Option (HStmt × (Nat × Bool) × Nat)
  | nx, .input k => (vOperand p nS ops k).map fun r => (.skip, r, nx)
  | nx, .un op a =>
      match vExpr p nS ops nx a with
      | some (sa, ra, n1) =>
          some (.seq sa (vMapN (vK p) n1 (wordUnOpToHMapOp op) [ra] 1), (n1, true), n1 + vK p)
      | none => none
  | nx, .bin op a b =>
      match vExpr p nS ops nx a with
      | some (sa, ra, n1) =>
          match vExpr p nS ops n1 b with
          | some (sb, rb, n2) =>
              some (.seq sa (.seq sb (vMapN (vK p) n2 (wordBinOpToHMapOp op) [ra, rb] 1)),
                (n2, true), n2 + vK p)
          | none => none
      | none => none
  | nx, .fma a b c =>
      match vExpr p nS ops nx a with
      | some (sa, ra, n1) =>
          match vExpr p nS ops n1 b with
          | some (sb, rb, n2) =>
              match vExpr p nS ops n2 c with
              | some (sc, rc, n3) =>
                  some (.seq sa (.seq sb (.seq sc (vMapN (vK p) n3 .fma [ra, rb, rc] 2))),
                    (n3, true), n3 + vK p)
              | none => none
          | none => none
      | none => none
  | nx, .reduce op a =>
      match vExpr p nS ops nx a with
      | some (sa, ra, n1) =>
          some (.seq sa (vRed (wordRedOpToHReduceKind op) (vK p) (vM p) (rStg p.waves) (voR p) ra n1),
            (n1 + vM p * vK p, true), n1 + (vM p + 1) * vK p)
      | none => none
  | _, .cond .. => none

/-- `map dst e ops` (a `1 × 1` destination only without butterflies). -/
def vMapS (p : Prog) (nS dst : Nat) (e : WordExpr) (ops : List Operand) : Option HStmt :=
  if isVLaneFrag p dst = true ∧ (fragCols p dst = vC p ∨ wNoRed e = true) then
    match vExpr p nS ops (vtR p nS) e with
    | some (s, r, n) => if n ≤ 40 then some (.seq s (vMapN (vK p) (fR p dst) .mov [r] 0)) else none
    | none => none
  else none

/-- Constant row stride of a size expression. -/
def linConst? : Lin → Option Nat
  | [] => some 0
  | [c] => some c
  | _ => none

/-- Row stride of a vector-row view: row-major, no offsets, unit column stride, constant row stride
`R` with `R = 0` (one row broadcast to all rows) or `C ≤ R`. -/
def vViewRS (p : Prog) (V : GView) : Option Nat :=
  if V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧ V.cs = Lin.const 1 then
    match linConst? V.rs with
    | some R => if R = 0 ∨ vC p ≤ R then some R else none
    | none => none
  else none

/-- Tile origin `(by, 0)`. -/
def vOrigin (r c : AExpr) : Bool := decide (r = { cy := 1 } ∧ c = {})

/-- `copy view → fr`. -/
def vLoad (p : Prog) (v : Nat) (r c : AExpr) (f : Nat) : Option HStmt :=
  match p.viewBuf v with
  | some (V, B) =>
      match vViewRS p V with
      | some R =>
          if B.dt = .f32 ∧ vOrigin r c = true ∧ isVRowFrag p f = true then
            some (.loadRows (.vec (fR p f)) V.buf R (vK p))
          else none
      | none => none
  | none => none

/-- `copy fr → view` (`C ≤ R`). -/
def vStore (p : Prog) (f v : Nat) (r c : AExpr) : Option HStmt :=
  match p.viewBuf v with
  | some (V, B) =>
      match vViewRS p V with
      | some R =>
          if B.dt = .f32 ∧ vC p ≤ R ∧ vOrigin r c = true ∧ isVRowFrag p f = true then
            some (.storeRows (.vec (fR p f)) V.buf R (vK p))
          else none
      | none => none
  | none => none

/-- IR butterfly kind of a reduction operator. -/
def redKind : RedOp → HReduceKind
  | .word op => wordRedOpToHReduceKind op
  | .fmax => .fmax

/-- Final map of a reduction (`RedOp.finish`): a move for word reductions; for the `f32` maximum
the canonicalising `r - (+0)` (`v_sub_f32 r, r, 0.0`: every NaN becomes the canonical NaN, every
other word is unchanged — `f32Sub_zero_canon`). -/
def vFinOp : RedOp → HMapOp
  | .fmax => .fsub
  | .word _ => .mov

/-- Sources of the final map of a reduction (the result block; the constant `0` for `fmax`). -/
def vFinSrcs (p : Prog) (op : RedOp) (r : Nat × Bool) : List (Nat × Bool) :=
  match op with
  | .fmax => [r, (vzR p, false)]
  | .word _ => [r]

/-- Flops per lane of the final map. -/
def vFinFl : RedOp → Nat
  | .fmax => 1
  | .word _ => 0

/-- `reduce dst src op rows`. -/
def vReduceS (p : Prog) (nS dst src : Nat) (op : RedOp) : Option HStmt :=
  if isVRowFrag p src = true ∧ isVLaneFrag p dst = true ∧ vtR p nS + (vM p + 1) * vK p ≤ 40 then
    some (.seq (vRed (redKind op) (vK p) (vM p) (rStg p.waves) (voR p) (fR p src, true) (vtR p nS))
      (vMapN (vK p) (fR p dst) (vFinOp op) (vFinSrcs p op (vtR p nS + vM p * vK p, true)) (vFinFl op)))
  else none

/-- `fill fr w` (copies of a constant register). -/
def vFill (p : Prog) (f : Nat) (w : Word) : Option HStmt :=
  if isVLaneFrag p f then
    if w = 0#32 then some (vMapN (vK p) (fR p f) .mov [(vzR p, false)] 0)
    else if w = 0xFF800000#32 then some (vMapN (vK p) (fR p f) .mov [(vnR p, false)] 0) else none
  else none

/-- **Statement elaboration of vector-row programs**: the parts of a `seq` are separated by a
barrier (one phase per elaborated statement). -/
def vStmt (p : Prog) (nS : Nat) : Stmt → Option HStmt
  | .skip => some .skip
  | .barrier => some .syncThreads
  | .seq a b => (vStmt p nS a).bind fun x => (vStmt p nS b).map fun y => .seq x (.seq .syncThreads y)
  | .copy (.view v r c) (.fr f) false => vLoad p v r c f
  | .copy (.fr f) (.view v r c) false => vStore p f v r c
  | .fill (.fr f) w => vFill p f w
  | .map dst e ops => vMapS p nS dst e ops
  | .reduce dst src op .rows _ => vReduceS p nS dst src op
  | _ => none

/-- Static conditions: `2 ≤ NW`, `NW` a power of two, rows of `C = k · 32 NW` words with `k` a
power of two, fragments, constants and scalars inside the 40 scalar tile registers (the existing
physical register map), a grid one block wide (the row is `by`), `f32` buffers. -/
def vOk (p : Prog) : Bool :=
  decide (2 ≤ p.waves) && decide (2 ^ Nat.log2 p.waves = p.waves) &&
    decide (vC p = vK p * (32 * p.waves)) && decide (2 ^ vM p = vK p) &&
    decide (vtR p p.«body».rScalars ≤ 40) && decide (p.gridX = Lin.const 1) &&
    p.bufs.all (fun B => decide (B.dt = .f32))

/-- Prologue (one matrix phase): constants `0`, `-∞`, the kernel scalars. -/
def vPro (p : Prog) (nL nS : Nat) : HStmt :=
  .seq (.tileZero (.vec (vzR p))) (.seq (rNegInf (vnR p)) (seqN (fun q => rBcast (vcR p q) (nL + q)) nS))

/-- The constant `1.0` (`0x3F800000 = 385 · 0xFF800000 mod 2^32`) by integer doubling from `-∞`. -/
def vOne (p : Prog) : HStmt :=
  .seq (.tileMap (.vec (voR p)) .mov [.vec (vnR p)] 0)
  (.seq (.tileMap (.vec (vaR p)) .add [.vec (vnR p), .vec (vnR p)] 0)
  (.seq (seqN (fun _ => .tileMap (.vec (vaR p)) .add [.vec (vaR p), .vec (vaR p)] 0) 6)
  (.seq (.tileMap (.vec (voR p)) .add [.vec (voR p), .vec (vaR p)] 0)
  (.seq (.tileMap (.vec (vaR p)) .add [.vec (vaR p), .vec (vaR p)] 0)
        (.tileMap (.vec (voR p)) .add [.vec (voR p), .vec (vaR p)] 0)))))

/-- The vector-row kernel: prologue, barrier, `1.0`, barrier, body (one dummy staging tile after the
collective LDS region: matrix leaves need a non-empty `smemTiles`). -/
def vKernel (p : Prog) (nS : Nat) (bd : HStmt) : HKernel where
  name := p.name
  «arch» := "gfx1100"
  dimParams := []
  tensors := p.bufs.map fun B =>
    { name := B.name, dims := [], strides := [], elemBytes := B.dt.bytes,
      readOnly := decide (B.role = .input) }
  u32Params := (List.range (collectLins p).length).map pname ++ (List.range nS).map sname
  smemTiles := [smSpec p.waves 0 (128 * p.waves) 1]
  minWaves := 1
  blockDim := (32 * p.waves, 1, 1)
  hoistMatrixAddrs := none
  «body» := .parGrid p.name [.param "GX", .param "GY"] p.waves
    (.seq (vPro p (collectLins p).length nS) (.seq .syncThreads (.seq (vOne p) (.seq .syncThreads bd))))

/-- **Elaboration of vector-row programs** (`none` outside the fragment). -/
def Prog.elabV (p : Prog) : Option HKernel :=
  if vOk p then (vStmt p p.«body».rScalars p.«body»).map (vKernel p p.«body».rScalars) else none

/-! ## Representation relation -/

/-- **Representation relation of vector-row programs**: element `e` of lane fragment `f` is tile
register `k·f + e`, lane `(w, l)` holding column `e · 32 NW + 32 w + l`; write log and frame as in
`Rep`; the constant and scalar registers. -/
structure RepV (p : Prog) (E : Env) (sz : Nat → Nat) (hbm0 : BitVec 64 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (st : BState) (t : TState p.waves) : Prop where
  hwgY : t.wgY = E.by_
  hptrs : t.ptrs = ptrs
  hu32s : t.u32s = u32s
  frags : ∀ f T, isVLaneFrag p f = true → st.fr f = some T →
    ∀ (w : Fin p.waves) (l : Fin 32) (e : Nat), e < vK p →
      t.regs w l (sReg (fR p f + e)) = T 0 (e * (32 * p.waves) + (32 * w.val + l.val))
  outOk : ∀ b n, st.out b n ≠ none →
    (∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n < sz b
  out : ∀ b n w, st.out b n = some w → t.hbm (addr4 ptrs b n) = w
  frame : ∀ a, (∀ b n, st.out b n ≠ none → addr4 ptrs b n ≠ a) → t.hbm a = hbm0 a
  zero : ∀ (w : Fin p.waves) (l : Fin 32), t.regs w l (sReg (vzR p)) = 0#32
  negInf : ∀ (w : Fin p.waves) (l : Fin 32), t.regs w l (sReg (vnR p)) = 0xFF800000#32
  one : ∀ (w : Fin p.waves) (l : Fin 32), t.regs w l (sReg (voR p)) = natToF32Bits 1
  scal : ∀ q, q < p.«body».rScalars → ∀ (w : Fin p.waves) (l : Fin 32),
    t.regs w l (sReg (vcR p q)) = E.L.scalars q

end OpLean.TileLang
