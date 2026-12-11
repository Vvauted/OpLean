/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Compile

/-!
# Tile elaboration: row programs (`OpLean.Tile.ElabRow`)

The second elaborated fragment of the tile language (after the WMMA/GEMM fragment of
`OpLean.Tile.Elab`): **row programs** whose fragments are rows of `32·NW` `f32` words, one word per
lane (`blk 1 NW`, shape `1 × 32·NW`), processed one row per workgroup (row = `bx`). They elaborate
onto the scalar tile leaves of the IR (`loadTile`, `storeTile`, `tileMap`, `tileReduce`), with a
prologue of matrix leaves (`tileZero`, `tileMapElem`) for the constants `0`, `-∞` and the
kernel-scalar broadcasts, separated from the body by a barrier — exactly the leaf set and the phase
structure admitted by the compositional machine theorem `HKernel.compile_sound_mix` (race gate
`phaseRaceCheck`: one matrix phase, one scalar phase).

* `copy view → fr` (`loadTile`) and `copy fr → view` (`storeTile`) for row-major `f32` views with
  row stride `32·NW` at origin `(bx, 0)`;
* `map dst e ops` (`rExpr`): the `WordExpr` is compiled node by node onto `tileMap` /
  `tileReduce` (a `WordExpr.reduce` is the cross-wave butterfly `tileReduce` through the collective
  LDS region, lane-faithful: lane `j` receives the butterfly view of index `j`, as in
  `WordExpr.eval`); operands are row fragments (`.full` or `.col` broadcast, which coincide on a
  `1 × C` tile), kernel scalars and the literals `0` / `-∞` (registers set by the prologue);
  registers: fragment `f` is scalar tile register `f`, then `0`, `-∞`, the scalars, temporaries;
* `reduce dst src (word op) rows` (`tileReduce`): with the per-lane semantics of `reduce`, lane
  `j` of the (lane-indexed) result holds its butterfly view, exactly as the IR butterfly;
* `1 × 1` vector fragments share the representation of row fragments (lane `(w, l)` holds the
  element `(0, 32 w + l)`), so `.row` / `.col` broadcasts are register reads;
* `fill fr` with `0` / `-∞` (register copy), `skip`, `barrier ↦ syncThreads`, `seq`.

Everything else (loops, conditionals, `f32` max reductions — the IR has no max butterfly —,
copies into `1 × 1` fragments — no broadcast load) is rejected (`none`).

`RepR` is the representation relation of row programs (row fragment `f` ↔ scalar tile register
`f`, lane `(w, l)` holding column `32 w + l`; write log ↔ HBM as in `Rep`; constant registers).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

/-! ## Syntactic classes -/

/-- A row fragment: `1 × 32·NW` `f32` words (one word per lane, column `32 w + l` in lane
`(w, l)`). -/
def rowFragB (NW : Nat) (F : FBuf) : Bool :=
  decide (F.rows = 1 ∧ F.cols = 32 * NW ∧ F.dt = .f32)

/-- A lane fragment: a row fragment or a `1 × 1` `f32` vector (lane-indexed: lane `(w, l)` holds
its element `(0, 32 w + l)`, e.g. its butterfly view after a `reduce`). -/
def laneFragB (NW : Nat) (F : FBuf) : Bool :=
  decide (F.rows = 1 ∧ (F.cols = 32 * NW ∨ F.cols = 1) ∧ F.dt = .f32)

/-- Fragment `f` is a row fragment. -/
def isRowFrag (p : Prog) (f : Nat) : Bool :=
  match p.frags[f]? with
  | some F => rowFragB p.waves F
  | none => false

/-- Fragment `f` is a lane fragment. -/
def isLaneFrag (p : Prog) (f : Nat) : Bool :=
  match p.frags[f]? with
  | some F => laneFragB p.waves F
  | none => false

/-- The word expression has no butterfly reduction. -/
def wNoRed : WordExpr → Bool
  | .input _ => true
  | .un _ a => wNoRed a
  | .bin _ a b => wNoRed a && wNoRed b
  | .fma a b c => wNoRed a && wNoRed b && wNoRed c
  | .reduce .. => false
  | .cond _ a b => wNoRed a && wNoRed b

/-- A row view: row-major, row stride `32·NW`, no offsets. -/
def rowViewB (NW : Nat) (V : GView) : Bool :=
  decide (V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧ V.cs = Lin.const 1 ∧ V.rs = Lin.const (32 * NW))

/-- Tile origin `(bx, 0)`. -/
def rowOrigin (r c : AExpr) : Bool := decide (r = { cx := 1 } ∧ c = {})

/-! ## Code -/

/-- Broadcast `u32` parameter `q` into scalar tile register `r`. -/
def rBcast (r q : Nat) : HStmt := .tileMapElem (.vec r) .mov (.u32Param q) (.u32Param q)

/-- `-∞` into scalar tile register `r`. -/
def rNegInf (r : Nat) : HStmt := .tileMapElem (.vec r) .mov .negInf .negInf

/-- Register of the constant `0` (after the fragments). -/
def zR (p : Prog) : Nat := p.frags.length

/-- Register of the constant `-∞`. -/
def nR (p : Prog) : Nat := p.frags.length + 1

/-- Register of kernel scalar `q`. -/
def cR (p : Prog) (q : Nat) : Nat := p.frags.length + 2 + q

/-- First temporary register. -/
def tR (p : Prog) (nS : Nat) : Nat := p.frags.length + 2 + nS

/-- Register holding operand `k` (no code: fragments, constants and scalars are in registers). -/
def rOperand (p : Prog) (nS : Nat) (ops : List Operand) (k : Nat) : Option Nat :=
  match ops.getD k (.lit 0) with
  | .fr f _ => if isLaneFrag p f then some f else none
  | .scalar q => if q < nS then some (cR p q) else none
  | .lit w =>
      if w = 0#32 then some (zR p)
      else if w = 0xFF800000#32 then some (nR p) else none

/-- **Expression code** (`stg` = butterfly stages of the workgroup): code, result register, next
free register. -/
def rExpr (p : Prog) (nS stg : Nat) (ops : List Operand) : Nat → WordExpr → Option (HStmt × Nat × Nat)
  | nx, .input k => (rOperand p nS ops k).map fun r => (.skip, r, nx)
  | nx, .un op a =>
      match rExpr p nS stg ops nx a with
      | some (sa, ra, n1) =>
          some (.seq sa (.tileMap (.vec n1) (wordUnOpToHMapOp op) [.vec ra] 1), n1, n1 + 1)
      | none => none
  | nx, .bin op a b =>
      match rExpr p nS stg ops nx a with
      | some (sa, ra, n1) =>
          match rExpr p nS stg ops n1 b with
          | some (sb, rb, n2) =>
              some (.seq sa (.seq sb (.tileMap (.vec n2) (wordBinOpToHMapOp op) [.vec ra, .vec rb] 1)),
                n2, n2 + 1)
          | none => none
      | none => none
  | nx, .fma a b c =>
      match rExpr p nS stg ops nx a with
      | some (sa, ra, n1) =>
          match rExpr p nS stg ops n1 b with
          | some (sb, rb, n2) =>
              match rExpr p nS stg ops n2 c with
              | some (sc, rc, n3) =>
                  some (.seq sa (.seq sb (.seq sc
                    (.tileMap (.vec n3) .fma [.vec ra, .vec rb, .vec rc] 2))), n3, n3 + 1)
              | none => none
          | none => none
      | none => none
  | nx, .reduce op a =>
      match rExpr p nS stg ops nx a with
      | some (sa, ra, n1) =>
          some (.seq sa (.tileReduce (.vec n1) (.vec ra) (wordRedOpToHReduceKind op) 1 stg), n1, n1 + 1)
      | none => none
  | _, .cond .. => none

/-- Butterfly stages of an `NW`-wave workgroup. -/
def rStg (NW : Nat) : Nat := Nat.log2 (32 * NW)

/-- Columns of fragment `f`. -/
def fragCols (p : Prog) (f : Nat) : Nat := (p.frags.getD f default).cols

/-- `map dst e ops` (a `1 × 1` destination only without butterflies: its stage count differs). -/
def rMap (p : Prog) (nS dst : Nat) (e : WordExpr) (ops : List Operand) : Option HStmt :=
  if isLaneFrag p dst = true ∧ (fragCols p dst = 32 * p.waves ∨ wNoRed e = true) then
    match rExpr p nS (rStg p.waves) ops (tR p nS) e with
    | some (s, r, n) => if n ≤ 40 then some (.seq s (.tileMap (.vec dst) .mov [.vec r] 0)) else none
    | none => none
  else none

/-- `copy view → fr`. -/
def rLoad (p : Prog) (v : Nat) (r c : AExpr) (f : Nat) : Option HStmt :=
  match p.viewBuf v with
  | some (V, B) =>
      if B.dt = .f32 ∧ rowViewB p.waves V = true ∧ rowOrigin r c = true ∧ isRowFrag p f = true then
        some (.loadTile (.vec f) V.buf (32 * p.waves) 1 .b32)
      else none
  | none => none

/-- `copy fr → view`. -/
def rStore (p : Prog) (f v : Nat) (r c : AExpr) : Option HStmt :=
  match p.viewBuf v with
  | some (V, B) =>
      if B.dt = .f32 ∧ rowViewB p.waves V = true ∧ rowOrigin r c = true ∧ isRowFrag p f = true then
        some (.storeTile (.vec f) V.buf (32 * p.waves) 1 .b32)
      else none
  | none => none

/-- `reduce dst src (word op) rows` along a row fragment: the cross-wave butterfly. -/
def rReduce (p : Prog) (dst src : Nat) (op : WordRedOp) : Option HStmt :=
  if isRowFrag p src = true ∧ isLaneFrag p dst = true then
    some (.tileReduce (.vec dst) (.vec src) (wordRedOpToHReduceKind op) 1 (rStg p.waves))
  else none

/-- `fill fr w` (copy of a constant register). -/
def rFill (p : Prog) (f : Nat) (w : Word) : Option HStmt :=
  if isLaneFrag p f then
    if w = 0#32 then some (.tileMap (.vec f) .mov [.vec (zR p)] 0)
    else if w = 0xFF800000#32 then some (.tileMap (.vec f) .mov [.vec (nR p)] 0) else none
  else none

/-- **Statement elaboration of row programs** (`nS` = number of kernel scalars). -/
def rStmt (p : Prog) (nS : Nat) : Stmt → Option HStmt
  | .skip => some .skip
  | .barrier => some .syncThreads
  | .seq a b => (rStmt p nS a).bind fun x => (rStmt p nS b).map fun y => .seq x y
  | .copy (.view v r c) (.fr f) false => rLoad p v r c f
  | .copy (.fr f) (.view v r c) false => rStore p f v r c
  | .fill (.fr f) w => rFill p f w
  | .map dst e ops => rMap p nS dst e ops
  | .reduce dst src (.word op) .rows _ => rReduce p dst src op
  | _ => none

/-- Number of kernel scalars referenced by map operands. -/
def opNScalars : List Operand → Nat
  | [] => 0
  | .scalar q :: os => max (q + 1) (opNScalars os)
  | _ :: os => opNScalars os

/-- Number of kernel scalars of a row program. -/
def Stmt.rScalars : Stmt → Nat
  | .seq a b | .ite _ a b => max a.rScalars b.rScalars
  | .loop _ _ _ b => b.rScalars
  | .map _ _ ops => opNScalars ops
  | .epi _ e => epiNScalars e
  | _ => 0

/-- Static conditions of the row elaboration: power-of-two wave count `2 ≤ NW ≤ 16`, the
fragments, constants and scalars fit the 40 scalar tile registers, at most 16 size parameters,
every buffer `f32` and covered by a row view whose row count is at least the grid width (so every
lane window of every buffer lies inside the buffer). -/
def rOk (p : Prog) : Bool :=
  decide (2 ≤ p.waves) && decide (p.waves ≤ 16) && decide (2 ^ Nat.log2 p.waves = p.waves) &&
    decide (tR p p.«body».rScalars ≤ 40) && decide ((collectLins p).length ≤ 16) &&
    decide (0 < p.bufs.length) && p.bufs.all (fun B => decide (B.dt = .f32)) &&
    (List.range p.bufs.length).all (fun b =>
      p.views.any (fun V => decide (V.buf = b) && rowViewB p.waves V && Lin.leB p.gridX V.rows))

/-- Prologue (one matrix phase): the constants `0`, `-∞` and the kernel scalars into their
registers. -/
def rPro (p : Prog) (nL nS : Nat) : HStmt :=
  .seq (.tileZero (.vec (zR p))) (.seq (rNegInf (nR p)) (seqN (fun q => rBcast (cR p q) (nL + q)) nS))

/-- The row kernel: prologue, barrier, body (one dummy staging tile after the collective LDS
region: matrix leaves need a non-empty `smemTiles`). -/
def rKernel (p : Prog) (nS : Nat) (bd : HStmt) : HKernel where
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
    (.seq (rPro p (collectLins p).length nS) (.seq .syncThreads bd))

/-- **Elaboration of row programs** (`none` outside the row fragment). -/
def Prog.elabR (p : Prog) : Option HKernel :=
  if rOk p then (rStmt p p.«body».rScalars p.«body»).map (rKernel p p.«body».rScalars) else none

/-! ## Representation relation -/

/-- **Representation relation of row programs** between a tile workgroup state and an IR state:
row fragment `f` is scalar tile register `f` (lane `(w, l)` holds column `32 w + l`); write log
and frame as in `Rep`; the constant and scalar registers of the prologue. -/
structure RepR (p : Prog) (E : Env) (sz : Nat → Nat) (hbm0 : BitVec 64 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (st : BState) (t : TState p.waves) : Prop where
  hwgX : t.wgX = E.bx
  hptrs : t.ptrs = ptrs
  hu32s : t.u32s = u32s
  frags : ∀ f T, isLaneFrag p f = true → st.fr f = some T →
    ∀ (w : Fin p.waves) (l : Fin 32), t.regs w l (sReg f) = T 0 (32 * w.val + l.val)
  outOk : ∀ b n, st.out b n ≠ none →
    (∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n < sz b
  out : ∀ b n w, st.out b n = some w → t.hbm (addr4 ptrs b n) = w
  frame : ∀ a, (∀ b n, st.out b n ≠ none → addr4 ptrs b n ≠ a) → t.hbm a = hbm0 a
  zero : ∀ (w : Fin p.waves) (l : Fin 32), t.regs w l (sReg (zR p)) = 0#32
  negInf : ∀ (w : Fin p.waves) (l : Fin 32), t.regs w l (sReg (nR p)) = 0xFF800000#32
  scal : ∀ q, q < p.«body».rScalars → ∀ (w : Fin p.waves) (l : Fin 32),
    t.regs w l (sReg (cR p q)) = E.L.scalars q

end OpLean.TileLang
