/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Semantics
public import OpLean.High.RegAlloc

/-!
# Register footprints and liveness of IR programs (`OpLean.Compiler.IR.Footprint`)

For every leaf of `HStmt` the tile-register words its interpreter clause reads and writes
(`takeover/alloc/DESIGN.md` §1.2), read off `wgLeaf` / `waveLeaf` (`IR/Semantics.lean`) and
`wgEval` / `waveEval` (`Language/MatrixEval.lean`):

| leaf | reads | writes |
|---|---|---|
| `loadTile dst` / `loadTileTail dst` | – | `(vec dst.id, 0, w)` |
| `storeTile src` / `storeTileTail src` | `(vec src.id, 0, w)` | – |
| `tileMap dst op srcs` | `srcs[0..2]` padded with `getD dst` (1 word each) | `(vec dst.id, 0, 1)` |
| `tileReduce` / `tileScan dst src` | `(vec src.id, 0, 1)` | `(vec dst.id, 0, 1)` |
| `loadRows dst _ _ k` | – | `(vec (dst.id + e), 0, 1)`, `e < k` |
| `storeRows src _ _ k` | `(vec (src.id + e), 0, 1)`, `e < k` | – |
| `tileZero dst` | – | `(dst, 0, dst.dwords)` |
| `loadMatrixTile dst` | – | `(dst, 0, 4)` |
| `loadFromSmem dst` | – | `(dst, 0, 8)` |
| `stageToSmem src` | `(src, 0, 4)` | – |
| `tilePackBf16ToSmem src` | `(src, 0, 8)` | – |
| `tileMapElem dst op s0 s1` | `.reg` sources `(r, 0, dst.dwords)` (`s1` only for binary ops) | `(dst, 0, dst.dwords)` |
| `tileRowReduce16 dst` | `(dst, 0, dst.dwords)` | `(dst, 0, dst.dwords)` |
| `tileContract d a b c` | `(vec a.id, 0, 8)`, `(vec b.id, 0, 8)`, `(c, 0, 8)` | `(d, 0, 8)` |
| `storeMatrixTile src` | `(src, 0, 8)` | – |

The scalar leaves address tile `r` through `sReg r` (the vector map) whatever `isAccum` says, and
`wmmaTileStep` reads the `A` / `B` operands through the vector map, so these accesses are keyed
`(false, id)`. `w` is `width.dwords` (one word for the `.b32` clauses of the interpreter).

Derived per body: `ext k` (largest `off + len` over the accesses of `k`) and the structured
backward liveness `liveIn` at **word** granularity (word `d` of key `k`; a leaf uses the words it
reads and kills the words it writes), whose loop clauses are the closed form `L ∪ gen b` of the
least fixed point. Live sets are `Nat` bit sets (`WordSet`, bit `S * k.code + d` with `S` the
largest extent). Word granularity is needed by the catalogue: the fused GEMM epilogues reuse
`vec 0` (a 4-word prefetch buffer in the main loop) as an 8-word scratch tile, so key-granular
liveness would keep the dead upper words of `vec 0` alive across the loop and report a clash with
`vec 1` (`v[12..15]`). Definitions only.
-/

@[expose] public section

namespace OpLean.High

/-- The allocation key of a tile register. -/
@[inline] def TileReg.key (tr : TileReg) : TileKey := (tr.isAccum, tr.id)

end OpLean.High

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High

/-- One register access of a leaf: words `[off, off + len)` of the tile with key `key`. -/
structure Access where
  key : TileKey
  off : Nat
  len : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Access of words `[0, len)` of the vector-map tile `r`. -/
@[inline] def vecAccess (r len : Nat) : Access := ⟨(false, r), 0, len⟩

/-- Access of words `[0, len)` of tile register `tr`. -/
@[inline] def regAccess (tr : TileReg) (len : Nat) : Access := ⟨tr.key, 0, len⟩

/-- Register access of an `HTileSrc` operand read `len` words wide. -/
def srcAccess (len : Nat) : HTileSrc → List Access
  | .reg tr => [regAccess tr len]
  | _ => []

/-- Tile-register words read by a leaf. -/
def _root_.OpLean.High.HStmt.leafReads : HStmt → List Access
  | .storeTile src _ _ _ w => [vecAccess src.id w.dwords]
  | .storeTileTail src _ _ _ => [vecAccess src.id 1]
  | .tileMap dst _ srcs _ =>
      let r0 := srcs[0]?.getD dst
      let r1 := srcs[1]?.getD r0
      let r2 := srcs[2]?.getD r1
      [vecAccess r0.id 1, vecAccess r1.id 1, vecAccess r2.id 1]
  | .tileReduce _ src _ _ _ => [vecAccess src.id 1]
  | .tileScan _ src _ _ _ => [vecAccess src.id 1]
  | .storeRows src _ _ k => (List.range k).map (fun e => vecAccess (src.id + e) 1)
  | .stageToSmem _ src _ _ => [regAccess src 4]
  | .tilePackBf16ToSmem _ src _ => [regAccess src 8]
  | .tileMapElem dst op s0 s1 _ =>
      srcAccess dst.dwords s0 ++ (if op.isUnaryWgMat then [] else srcAccess dst.dwords s1)
  | .tileRowReduce16 dst _ _ => [regAccess dst dst.dwords]
  | .tileContract _ a b c _ => [vecAccess a.id 8, vecAccess b.id 8, regAccess c 8]
  | .storeMatrixTile src _ _ _ _ _ _ => [regAccess src 8]
  | _ => []

/-- Tile-register words written by a leaf. -/
def _root_.OpLean.High.HStmt.leafWrites : HStmt → List Access
  | .loadTile dst _ _ _ w => [vecAccess dst.id w.dwords]
  | .loadTileTail dst _ _ _ _ => [vecAccess dst.id 1]
  | .tileMap dst _ _ _ => [vecAccess dst.id 1]
  | .tileReduce dst _ _ _ _ => [vecAccess dst.id 1]
  | .tileScan dst _ _ _ _ => [vecAccess dst.id 1]
  | .loadRows dst _ _ k => (List.range k).map (fun e => vecAccess (dst.id + e) 1)
  | .tileZero dst => [regAccess dst dst.dwords]
  | .loadMatrixTile dst _ _ _ _ _ _ _ _ _ _ => [regAccess dst 4]
  | .loadFromSmem dst _ _ _ _ => [regAccess dst 8]
  | .tileMapElem dst _ _ _ _ => [regAccess dst dst.dwords]
  | .tileRowReduce16 dst _ _ => [regAccess dst dst.dwords]
  | .tileContract d _ _ _ _ => [regAccess d 8]
  | _ => []

/-- All register accesses of a body (every leaf, reads and writes). -/
def _root_.OpLean.High.HStmt.accesses : HStmt → List Access
  | .skip | .syncThreads => []
  | .seq a b => a.accesses ++ b.accesses
  | .parGrid _ _ _ b => b.accesses
  | .forLoop _ _ _ b => b.accesses
  | .pipelinedLoop _ _ _ p s0 s1 e => p.accesses ++ s0.accesses ++ s1.accesses ++ e.accesses
  | .condBranch _ _ t e => t.accesses ++ e.accesses
  | s => s.leafReads ++ s.leafWrites

/-- Extents of the keys of a body: every key that occurs, with the largest `off + len` of its
accesses (association list, one entry per key, in order of first occurrence). -/
def keyExtsOf (acc : List Access) : List (TileKey × Nat) :=
  acc.foldl (fun m a =>
    if m.any (fun p => p.1 == a.key) then
      m.map (fun p => if p.1 == a.key then (p.1, max p.2 (a.off + a.len)) else p)
    else m ++ [(a.key, a.off + a.len)]) []

/-- Key extents of a body. -/
@[inline] def _root_.OpLean.High.HStmt.keyExts (body : HStmt) : List (TileKey × Nat) := keyExtsOf body.accesses

/-- Extent of key `k` in an extent table (`0` if the key does not occur). -/
def extOf (exts : List (TileKey × Nat)) (k : TileKey) : Nat :=
  match exts.find? (fun p => p.1 == k) with
  | some p => p.2
  | none => 0

-- ---------------------------------------------------------------------------
-- Word-granular live sets as bit sets
-- ---------------------------------------------------------------------------

/-- Word stride of a body: the largest key extent (at least `1`). Word `d` of key `k` is bit
`S * k.code + d` of a `WordSet`. -/
def extStride (exts : List (TileKey × Nat)) : Nat := exts.foldl (fun m p => max m p.2) 1

/-- A set of tile-register words (bit `S * k.code + d` = word `d` of key `k`). -/
abbrev WordSet := Nat

/-- `s \ t`. -/
@[inline] def WordSet.diff (s t : WordSet) : WordSet := s ^^^ (s &&& t)

/-- The words of key `k` in `s`, as a mask over `d < S`. -/
@[inline] def WordSet.ofKey (S : Nat) (s : WordSet) (k : TileKey) : Nat :=
  (s >>> (S * k.code)) &&& ((1 <<< S) - 1)

/-- The words `[off, off + len)` of an access. -/
@[inline] def Access.words (S : Nat) (a : Access) : WordSet :=
  ((1 <<< a.len) - 1) <<< (S * a.key.code + a.off)

/-- Union of the words of a list of accesses. -/
def wordsOf (S : Nat) (acc : List Access) : WordSet := acc.foldl (fun w a => w ||| a.words S) 0

/-- Words read by a leaf. -/
@[inline] def _root_.OpLean.High.HStmt.readWords (S : Nat) (s : HStmt) : WordSet := wordsOf S s.leafReads

/-- Words written by a leaf (a write kills exactly the words it writes). -/
@[inline] def _root_.OpLean.High.HStmt.writeWords (S : Nat) (s : HStmt) : WordSet := wordsOf S s.leafWrites

/-- Structured backward liveness at word granularity: the words live before `s` when `L` is live
after it. Loops use the closed form `L ∪ gen b` (`gen b = liveIn b ∅`) of the least fixed point
(`liveIn b X = gen b ∪ (X \ killed b) ⊆ gen b ∪ X`). -/
def _root_.OpLean.High.HStmt.liveIn (S : Nat) : HStmt → WordSet → WordSet
  | .skip, L | .syncThreads, L => L
  | .seq a b, L => a.liveIn S (b.liveIn S L)
  | .parGrid _ _ _ b, L => b.liveIn S L
  | .condBranch _ _ t e, L => t.liveIn S L ||| e.liveIn S L
  | .forLoop _ _ _ b, L => L ||| b.liveIn S 0
  | .pipelinedLoop _ _ _ p s0 s1 e, L =>
      p.liveIn S (e.liveIn S L ||| s0.liveIn S (s1.liveIn S 0))
  | s, L => s.readWords S ||| L.diff (s.writeWords S)

end OpLean.Compiler.IR
