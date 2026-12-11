/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Totality
public import OpLean.Compiler.IR.Semantics

/-!
# Tile language: elaboration to the IR (`OpLean.Tile.Elab`)

`elab : Prog → Option HKernel` maps a typed tile program to the structured IR `HStmt`
(`OpLean.High.StrongIR`, reference interpreter `HStmt.run` of `OpLean.Compiler.IR.Semantics`).
All choices are functions of the AST (no search):

* **Register allocation** (`ECtx`): every fragment is a WMMA accumulator tile `wmma .c wr wc`
  (`f32`, `rows = 16·wr·ra`, `cols = 16·wc·cb`, `wc` a power of two) and gets `ra·cb` consecutive
  accumulator registers `TileReg.acc` (8 dwords per lane each; sub-tile `(sr, sc)` = register
  `accBase f + sr·cb + sc`). Staging registers live below the accumulators: the HBM staging register
  `gReg` (`v[8..11]`), the epilogue zero `zReg` (`v[12..19]`), the WMMA `A` operands `fragA k`
  (`v[20 + 8k ..]`) and `B` operands `fragB k`. The allocation is checked to fit the physical maps
  (`acc` ids `< 28`, `vec` ids `< 40`), so the register spans of different fragments are disjoint.
* **Shared buffers**: a `bf16` buffer of shape `16·NW × 16·m` becomes the LDS region
  `[smOff s, smOff s + 512·NW·m)` (`m` stages of `NW` XOR-swizzled `16 × 16` slices; `SmemTileSpec`
  with `waveSlices = NW`), regions in declaration order.
* **Launch parameters**: every size expression needed at run time (view row strides = matrix
  leading dimensions, loop trip counts) gets a `u32` parameter (index in `ECtx.lins`), the kernel
  scalars follow (`u32` index `lins.length + k`).
* **Statements**: `skip`, `barrier ↦ syncThreads`, `seq`, `loop ↦ forLoop` (serial; the stages hint
  is not used: the 2-stage software-pipelining transformation is not part of D3a) with a back-edge
  `syncThreads`; `fill acc 0 ↦ tileZero`; cooperative `copy view → sh ↦ (loadMatrixTile;
  stageToSmem)` per 16-column K-tile; `gemm sh sh acc ↦` per K-step `loadFromSmem` (wave-row /
  wave-column selectors of the wave grid) + `tileContract (.wmmaBf16 16 16 16)` per sub-tile;
  `epi acc e ↦ tileZero/tileMapElem` per register (`epiStmt`); `copy acc → view ↦ storeMatrixTile`
  per sub-tile.

Everything outside this fragment (masked copies, gathers, `map`, `reduce`, `ite`, non-accumulator
fragment layouts, scalar tiles) makes `elab` return `none`.

`IRLaunch` relates a tile launch (`Launch`) to an IR launch (HBM image, buffer pointers, `u32`
parameters): disjoint, non-overflowing buffer placements, packed `bf16` pairs, 32-bit address bounds
of the views, the parameter values. `Rep` is the representation relation between a tile workgroup
state `BState` and the IR matrix state `HWgMatrixState` (proofs in `OpLean.Tile.ElabSim`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

/-! ## Helpers -/

/-- `f 0; f 1; …; f (n-1)`. -/
def seqN (f : Nat → HStmt) : Nat → HStmt
  | 0 => .skip
  | n + 1 => .seq (seqN f n) (f n)

/-- Option-valued map over a list. -/
def optMap {α β : Type} (f : α → Option β) : List α → Option (List β)
  | [] => some []
  | x :: xs => (f x).bind fun y => (optMap f xs).map (y :: ·)

/-- Index of a size expression in a list. -/
def linIdx? : List Lin → Lin → Option Nat
  | [], _ => none
  | x :: xs, l => if x = l then some 0 else (linIdx? xs l).map (· + 1)

/-- Append a size expression if absent. -/
def addLin (ls : List Lin) (l : Lin) : List Lin := if l ∈ ls then ls else ls ++ [l]

/-- Loop trip counts of a statement. -/
def Stmt.trips : Stmt → List Lin
  | .seq a b => a.trips ++ b.trips
  | .loop _ t _ b => t :: b.trips
  | .ite _ a b => a.trips ++ b.trips
  | _ => []

/-- Iterators bound by the loops of a statement. -/
def Stmt.binds : Stmt → List Nat
  | .seq a b => a.binds ++ b.binds
  | .loop it _ _ b => it :: b.binds
  | .ite _ a b => a.binds ++ b.binds
  | _ => []

/-- Single-iterator form `m · I it` of an iterator coefficient list. -/
def iterForm (its : List Nat) : Option (Nat × Nat) :=
  if its = List.replicate (its.length - 1) 0 ++ [its.getLastD 0] then
    some (its.length - 1, its.getLastD 0)
  else if its.all (· == 0) then some (0, 0) else none

/-- Row origin `16·NW·by` (`true`) or `16·NW·bx` (`false`). -/
def rowSel (NW : Nat) (r : AExpr) : Option Bool :=
  if r = { cy := 16 * NW } then some true
  else if r = { cx := 16 * NW } then some false else none

/-- All coefficients even (the value is even under every valuation). -/
def linEven (l : Lin) : Bool := l.all (· % 2 == 0)

/-- Parameter names. -/
def pname (j : Nat) : String := String.ofList (List.replicate (j + 1) (Char.ofNat 112))
def sname (k : Nat) : String := String.ofList (List.replicate (k + 1) (Char.ofNat 115))

/-! ## Allocation context -/

/-- WMMA accumulator geometry: wave grid `wr × wc`, `ra × cb` `16 × 16` sub-tiles per wave. -/
structure AccGeo where
  wr : Nat
  wc : Nat
  ra : Nat
  cb : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Number of accumulator registers. -/
def AccGeo.n (g : AccGeo) : Nat := g.ra * g.cb

/-- Accumulator geometry of a fragment (`none` = not elaborated). -/
def accGeo? (NW : Nat) (F : FBuf) : Option AccGeo :=
  match F.layout with
  | .wmma .c wr wc =>
      if F.dt = .f32 ∧ wr * wc = NW ∧ 0 < wr ∧ 2 ^ Nat.log2 wc = wc ∧
          F.rows % (16 * wr) = 0 ∧ F.cols % (16 * wc) = 0 ∧ 0 < F.rows ∧ 0 < F.cols
      then some ⟨wr, wc, F.rows / (16 * wr), F.cols / (16 * wc)⟩ else none
  | _ => none

/-- Stage count of a shared buffer (`bf16`, `16·NW × 16·m`). -/
def shStages? (NW : Nat) (S : SBuf) : Option Nat :=
  if S.dt = .bf16 ∧ S.rows = 16 * NW ∧ S.cols % 16 = 0 ∧ 0 < S.cols then some (S.cols / 16) else none

/-- Elaboration context: parameter list, fragment geometries, shared stage counts, operand counts. -/
structure ECtx where
  lins : List Lin
  geos : List AccGeo
  stg : List Nat
  RA : Nat
  CB : Nat
  deriving Repr, Inhabited

namespace ECtx

variable (c : ECtx)

/-- First accumulator id. -/
def a0 : Nat := 1 + c.RA + c.CB

/-- Total number of accumulator registers. -/
def nAcc : Nat := (c.geos.map AccGeo.n).sum

/-- First accumulator id of fragment `f`. -/
def accBase (f : Nat) : Nat := c.a0 + ((c.geos.take f).map AccGeo.n).sum

/-- Accumulator register `k` of fragment `f`. -/
def accReg (f k : Nat) : TileReg := .acc (c.accBase f + k) 8

/-- WMMA `A` operand register `k`. -/
def fragA (k : Nat) : TileReg := .vec (3 + 2 * k) 8

/-- WMMA `B` operand register `k`. -/
def fragB (k : Nat) : TileReg := .vec (3 + 2 * c.RA + 2 * k) 8

/-- LDS byte offset of shared buffer `s`. -/
def smOff (NW s : Nat) : Nat := ((c.stg.take s).map (512 * NW * ·)).sum

/-- Parameter names (`lins`, then the kernel scalars). -/
def u32Names (nS : Nat) : List String :=
  (List.range c.lins.length).map pname ++ (List.range nS).map sname

end ECtx

/-- WMMA  operand register . -/
def fragA (k : Nat) : TileReg := .vec (3 + 2 * k) 8

/-- HBM staging register. -/
def gReg : TileReg := .vec 0 4

/-- Epilogue zero register. -/
def zReg : TileReg := .vec 1 8

/-- `SmemTileSpec` of shared buffer `s` (`m` stages of `NW` slices). -/
def smSpec (NW s off m : Nat) : SmemTileSpec :=
  { id := s, name := "sh", rows := 16, cols := 16, elemBytes := 2, stages := m,
    swizzle := .xorSwizzle 4 4, offsetBytes := off, waveSlices := NW }

/-- Shared specs from index `k`, offset `off`. -/
def smSpecs (NW : Nat) : Nat → Nat → List Nat → List SmemTileSpec
  | _, _, [] => []
  | k, off, m :: ms => smSpec NW k off m :: smSpecs NW (k + 1) (off + 512 * NW * m) ms

/-- Size expressions needing a parameter. -/
def collectLins (p : Prog) : List Lin :=
  (p.views.map (·.rs) ++ p.body.trips).foldl addLin []

/-- Number of kernel scalars referenced by an epilogue. -/
def epiNScalars : EpilogueAst → Nat
  | .scale q | .bias q | .clampLo q => 4 + q
  | .seq a b => max (epiNScalars a) (epiNScalars b)
  | _ => 0

/-- Number of kernel scalars referenced by a statement. -/
def Stmt.nScalars : Stmt → Nat
  | .seq a b | .ite _ a b => max a.nScalars b.nScalars
  | .loop _ _ _ b => b.nScalars
  | .epi _ e => epiNScalars e
  | _ => 0

/-- The allocation context of a program. -/
def mkCtx (p : Prog) : Option ECtx :=
  match optMap (accGeo? p.waves) p.frags, optMap (shStages? p.waves) p.shared with
  | some geos, some stg =>
      let c : ECtx := { lins := collectLins p, geos := geos, stg := stg,
                        RA := (geos.map (·.ra)).foldr max 0, CB := (geos.map (·.cb)).foldr max 0 }
      if 2 ≤ p.waves ∧ c.a0 + c.nAcc ≤ 28 ∧ c.RA + c.CB ≤ 18 ∧ c.lins.length ≤ 16 then some c
      else none
  | _, _ => none

/-! ## Statements -/

/-- Broadcast of a `u32` parameter into the epilogue register (binary matrix maps take register
operands only: `HStmt.wfWgMatRef`). -/
def bcastParam (i : Nat) : HStmt := .tileMapElem zReg .mov (.u32Param i) (.u32Param i)

/-- Epilogue on one accumulator register (`nL` = number of size parameters). -/
def epiStmt (r : TileReg) (nL : Nat) : EpilogueAst → HStmt
  | .id => .skip
  | .relu => .seq (.tileZero zReg) (.tileMapElem r .fmax (.reg r) (.reg zReg))
  | .exp2 => .tileMapElem r .exp (.reg r) (.reg r)
  | .square => .tileMapElem r .fmul (.reg r) (.reg r)
  | .scale q => .seq (bcastParam (nL + 3 + q)) (.tileMapElem r .fmul (.reg r) (.reg zReg))
  | .bias q => .seq (bcastParam (nL + 3 + q)) (.tileMapElem r .fadd (.reg r) (.reg zReg))
  | .clampLo q => .seq (bcastParam (nL + 3 + q)) (.tileMapElem r .fmax (.reg r) (.reg zReg))
  | .seq a b => .seq (epiStmt r nL a) (epiStmt r nL b)

/-- Output layout of accumulator sub-tile `(sr, sc)`. -/
def layC (NW : Nat) (g : AccGeo) (sr sc : Nat) : MatrixTileSpec :=
  { elemBytes := 4, ctaTileWaves := NW, waveRowDiv := g.wc, waveRowsPerWave := g.ra,
    waveColsPerWave := g.cb, subTileRow := sr, subTileCol := sc }

/-- Input layout of a cooperative matrix load. -/
def layAB (NW : Nat) : MatrixTileSpec := { ctaTileWaves := NW }

namespace ECtx

variable (c : ECtx) (p : Prog)

/-- One K-step of a GEMM: operand loads from shared, then one WMMA per sub-tile. -/
def gemmStep (a b cc : Nat) (g : AccGeo) (t : Nat) : HStmt :=
  .seq (seqN (fun sr => .loadFromSmem (fragA sr) a t .b128 (.waveRow (Nat.log2 g.wc) g.ra sr)) g.ra)
    (.seq (seqN (fun s => .loadFromSmem (c.fragB s) b t .b128 (.waveCol (g.wc - 1) g.cb s)) g.cb)
      (seqN (fun k => .tileContract (c.accReg cc k) (fragA (k / g.cb)) (c.fragB (k % g.cb))
        (c.accReg cc k) (.wmmaBf16 16 16 16)) g.n))

/-- Cooperative `copy view → sh`. -/
def elabLoad (sc : List Nat) (v : Nat) (r col : AExpr) (s : Nat) : Option HStmt :=
  match p.viewBuf v, p.shared[s]?, c.stg[s]?, linIdx? c.lins (p.views.getD v default).rs,
      iterForm col.its, rowSel p.waves r with
  | some (V, B), some S, some m, some j, some (it, k16), some byY =>
      if B.dt = .bf16 ∧ S.dt = .bf16 ∧ V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧ V.cs = Lin.const 1 ∧
          Lin.leB V.cols V.rs = true ∧ linEven V.rs = true ∧ j < 16 ∧ col.cx = 0 ∧ col.cy = 0 ∧
          col.c % 16 = 0 ∧ k16 % 16 = 0 ∧ (k16 = 0 ∨ it ∈ sc) then
        some (seqN (fun t => .seq (.loadMatrixTile gReg V.buf j it (k16 / 16) (col.c / 16 + t) byY
          256 16 .b128 (layAB p.waves)) (.stageToSmem s gReg t .b128)) m)
      else none
  | _, _, _, _, _, _ => none

/-- `copy acc → view`. -/
def elabStore (f v : Nat) (r col : AExpr) : Option HStmt :=
  match p.viewBuf v, c.geos[f]?, linIdx? c.lins (p.views.getD v default).rs with
  | some (V, B), some g, some j =>
      if B.dt = .f32 ∧ B.role = .output ∧ V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧
          V.cs = Lin.const 1 ∧ Lin.leB V.cols V.rs = true ∧ j < 16 ∧ g.ra = g.wc ∧ g.cb = g.wr ∧
          r = { cy := 16 * p.waves } ∧ col = { cx := 16 * p.waves } then
        some (seqN (fun k => .storeMatrixTile (c.accReg f k) V.buf j 32 32 .b32
          (layC p.waves g (k / g.cb) (k % g.cb))) g.n)
      else none
  | _, _, _ => none

/-- `gemm sh sh acc`. -/
def elabGemm (a b cc : Nat) : Option HStmt :=
  match c.stg[a]?, c.stg[b]?, c.geos[cc]? with
  | some ma, some mb, some g =>
      if ma = mb ∧ g.ra = g.wc ∧ g.cb = g.wr then some (seqN (c.gemmStep a b cc g) ma) else none
  | _, _, _ => none

/-- **Statement elaboration** (`sc` = iterators in scope). -/
def elabS (nS : Nat) : List Nat → Stmt → Option HStmt
  | _, .skip => some .skip
  | _, .barrier => some .syncThreads
  | sc, .seq a b =>
      (elabS nS sc a).bind fun x => (elabS nS sc b).map fun y => .seq x y
  | sc, .loop it trips _ body =>
      if it ∈ sc ∨ 18 ≤ it then none
      else
        match linIdx? c.lins trips with
        | none => none
        | some j =>
            (elabS nS (it :: sc) body).bind fun hb =>
              if j < 16 then
                some (.forLoop "k" it (.param (pname j)) (.seq hb .syncThreads))
              else none
  | _, .fill (.fr f) w =>
      (c.geos[f]?).bind fun g =>
        if w = 0 then some (seqN (fun k => .tileZero (c.accReg f k)) g.n) else none
  | sc, .copy (.view v r col) (.sh s) false => c.elabLoad p sc v r col s
  | _, .copy (.fr f) (.view v r col) false => c.elabStore p f v r col
  | _, .gemm (.sh a) (.sh b) cc => c.elabGemm a b cc
  | _, .epi f e => (c.geos[f]?).map fun g => seqN (fun k => epiStmt (c.accReg f k) c.lins.length e) g.n
  | _, _ => none

/-- The elaborated kernel. -/
def kernel (nS : Nat) (body : HStmt) : HKernel where
  name := p.name
  arch := "gfx1100"
  dimParams := []
  tensors := p.bufs.map fun B =>
    { name := B.name, dims := [], strides := [], elemBytes := B.dt.bytes,
      readOnly := decide (B.role = .input) }
  u32Params := c.u32Names nS
  smemTiles := smSpecs p.waves 0 0 c.stg
  minWaves := 1
  blockDim := (32 * p.waves, 1, 1)
  hoistMatrixAddrs := none
  body := .parGrid p.name [.param "GX", .param "GY"] p.waves body

end ECtx

/-- **Elaboration** of a tile program to an IR kernel (`none` outside the elaborated fragment). -/
def Prog.elab (p : Prog) : Option HKernel :=
  (mkCtx p).bind fun c => (c.elabS p p.body.nScalars [] p.body).map (c.kernel p p.body.nScalars)

/-! ## Launch correspondence and representation relation -/

/-- An IR launch represents a tile launch: buffer `b` (`sz b` elements) at byte address `ptrs b`,
placements disjoint and not overflowing, inputs stored as words (`f32`) / packed pairs (`bf16`),
view extents inside the buffers and inside 32-bit byte offsets, the parameters `lins` and the
kernel scalars in the `u32` parameters. -/
structure IRLaunch (p : Prog) (lins : List Lin) (L : Launch) (sz : Nat → Nat)
    (hbm0 : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) : Prop where
  noOvf : ∀ b B, p.bufs[b]? = some B → (ptrs b).toNat + B.dt.bytes * sz b ≤ 2 ^ 64
  disj : ∀ b b' B B', b ≠ b' → p.bufs[b]? = some B → p.bufs[b']? = some B' →
    (ptrs b).toNat + B.dt.bytes * sz b ≤ (ptrs b').toNat ∨
      (ptrs b').toNat + B'.dt.bytes * sz b' ≤ (ptrs b).toNat
  inF32 : ∀ b B n, p.bufs[b]? = some B → B.role = .input → B.dt = .f32 → n < sz b →
    hbm0 (ptrs b + BitVec.ofNat 64 (4 * n)) = L.G b n
  inBf16 : ∀ b B j, p.bufs[b]? = some B → B.role = .input → B.dt = .bf16 → 2 * j + 1 < sz b →
    hbm0 (ptrs b + BitVec.ofNat 64 (4 * j)) =
      packBf16Pair ((L.G b (2 * j)).truncate 16) ((L.G b (2 * j + 1)).truncate 16)
  views : ∀ V ∈ p.views, V.rows.eval L.P * V.rs.eval L.P ≤ sz V.buf ∧
    4 * (V.rows.eval L.P * V.rs.eval L.P + V.rs.eval L.P) < 2 ^ 32
  params : ∀ j l, lins[j]? = some l → l.eval L.P < 2 ^ 32 ∧ u32s j = BitVec.ofNat 32 (l.eval L.P)
  scalars : ∀ k, u32s (lins.length + k) = L.scalars k

/-- Accumulator tile representation: register `base + sr·cb + sc` of wave `w` holds the `16 × 16`
sub-tile `(ra·(w / wc) + sr, cb·(w % wc) + sc)` in the WMMA C layout. -/
def AccRep (NW : Nat) (g : AccGeo) (base : Nat) (T : Tile) (v : Fin NW → Fin 32 → Nat → BitVec 32) :
    Prop :=
  ∀ (w : Fin NW) (l : Fin 32) (sr sc ele : Nat), sr < g.ra → sc < g.cb → ele < 8 →
    v w l (tileRegBase (TileReg.acc (base + sr * g.cb + sc) 8) + ele) =
      T (16 * (g.ra * (w.val / g.wc) + sr) + wmmaRowOf l ele) (16 * (g.cb * (w.val % g.wc) + sc) + wmmaColOf l)

/-- Shared tile representation: stage `t`, slice `w` of the LDS region at `off` holds rows
`[16w, 16w + 16)`, columns `[16t, 16t + 16)` as XOR-swizzled packed `bf16` pairs. -/
def ShRep (NW m off : Nat) (T : Tile) (lds : Nat → BitVec 32) : Prop :=
  ∀ (t w hb : Nat) (l : Fin 32) (d : Nat), t < m → w < NW → hb < 2 → d < 4 →
    lds (off + 512 * NW * t + 512 * w + matSmemFragOff hb l + 4 * d) =
      packBf16Pair ((T (16 * w + l.val % 16) (16 * t + 8 * hb + 2 * d)).truncate 16)
        ((T (16 * w + l.val % 16) (16 * t + 8 * hb + 2 * d + 1)).truncate 16)

/-- Byte address of element `n` of an `f32` buffer. -/
abbrev addr4 (ptrs : Nat → BitVec 64) (b n : Nat) : BitVec 64 := ptrs b + BitVec.ofNat 64 (4 * n)

/-- **Representation relation** between a tile workgroup state and an IR matrix state. -/
structure Rep (c : ECtx) (p : Prog) (E : Env) (sz : Nat → Nat) (hbm0 : BitVec 64 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (sc : List Nat) (st : BState)
    (m : HWgMatrixState p.waves) : Prop where
  hwgX : m.wgX = E.bx
  hwgY : m.wgY = E.by_
  hptrs : m.ptrs = ptrs
  hu32s : m.u32s = u32s
  iters : ∀ x ∈ sc, m.loopIters x = BitVec.ofNat 32 (st.it x) ∧ st.it x < 2 ^ 32
  frags : ∀ f g T, c.geos[f]? = some g → st.fr f = some T → AccRep p.waves g (c.accBase f) T m.vregs
  shs : ∀ s k T, c.stg[s]? = some k → st.sh s = some T → ShRep p.waves k (c.smOff p.waves s) T m.lds
  outOk : ∀ b n, st.out b n ≠ none →
    (∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n < sz b
  out : ∀ b n w, st.out b n = some w → m.hbm (addr4 ptrs b n) = w
  frame : ∀ a, (∀ b n, st.out b n ≠ none → addr4 ptrs b n ≠ a) → m.hbm a = hbm0 a

end OpLean.TileLang
