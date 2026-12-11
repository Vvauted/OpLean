/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Footprint

/-!
# The decidable allocation check (`OpLean.Compiler.IR.AllocCheck`)

`allocOk hw α body` (`takeover/alloc/DESIGN.md` §1.3) is the conjunction of

1. **range** (`allocRangeOk`): every key of the body has its whole extent inside the register file
   of its class (VGPR keys above the lowering scratch `lowerScratchVgprs`, AGPR keys on CDNA inside
   `hw.agprs`), and keys of extent `≥ 2` start on a `hw.vgprTupleAlign` boundary;
2. **local rule** (`leafLocalOk`): inside one leaf, every written range is disjoint from the
   ranges of the other keys the leaf accesses, except the two cases the instructions allow
   (`tileMapElem`: a source exactly equal to the destination; `tileContract`: `D` exactly equal to
   `C`, the `GRegSpan.wmmaRegsOk` rule);
3. **interference** (`leafInterOk`): for every leaf `s` and every range written by `s`, no word of
   another key that is live after `s` sits in a written register. Liveness is the word-granular
   structured backward analysis `HStmt.liveIn` of `Footprint` (DESIGN §1.3 states rule 3 with
   key-granular liveness and full extents; that version rejects 7 catalogue kernels, see
   `Footprint`). Reads of the leaf itself are governed by rule 2 (the interpreter reads the
   pre-state, so only live-out words can be destroyed by a write).

`.virt` layouts are rejected outright (they are never lowered). Definitions only; the census of
the catalogue kernels is `OpLean.Examples.IR.AllocCensus`.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High

/-- `[b1, b1 + l1)` and `[b2, b2 + l2)` are disjoint. -/
@[inline] def rangesDisjoint (b1 l1 b2 l2 : Nat) : Bool := b1 + l1 ≤ b2 || b2 + l2 ≤ b1

/-- Rule 1: every key of the extent table lies inside the register file of its class, VGPR keys
above the lowering scratch, multi-word keys tuple-aligned. -/
def allocRangeOk (hw : HwTarget) (ra : RegAlloc) (exts : List (TileKey × Nat)) : Bool :=
  exts.all fun p =>
    let b := ra.base hw p.1
    let aligned := p.2 < 2 || b % hw.vgprTupleAlign == 0
    if p.1.inAgpr hw then b + p.2 ≤ hw.agprs && aligned
    else lowerScratchVgprs ≤ b && b + p.2 ≤ hw.vgprs && aligned

/-- Accesses `w` (a write) and `a` of one leaf, of distinct keys, may share registers only in the
two exactly-equal cases the instructions allow. -/
def leafAllowedEq (hw : HwTarget) (ra : RegAlloc) (s : HStmt) (w a : Access) : Bool :=
  let same := ra.base hw w.key + w.off == ra.base hw a.key + a.off && w.len == a.len
  match s with
  | .tileMapElem .. => same
  | .tileContract _ _ _ c _ => a == regAccess c 8 && same
  | _ => false

/-- Rule 2: inside leaf `s`, every written range is disjoint from the accessed ranges of the other
keys (same register class), up to `leafAllowedEq`. -/
def leafLocalOk (hw : HwTarget) (ra : RegAlloc) (s : HStmt) : Bool :=
  let acc := s.leafReads ++ s.leafWrites
  s.leafWrites.all fun w => acc.all fun a =>
    a.key == w.key || a.key.inAgpr hw != w.key.inAgpr hw ||
      rangesDisjoint (ra.base hw w.key + w.off) w.len (ra.base hw a.key + a.off) a.len ||
      leafAllowedEq hw ra s w a

/-- The words `d < S` of a key based at `base` that sit in the physical registers `[lo, lo + len)`
(as a mask over `d`). -/
@[inline] def physWordMask (base lo len S : Nat) : Nat :=
  let a := lo - base
  let b := min S (lo + len - base)
  if b ≤ a then 0 else ((1 <<< (b - a)) - 1) <<< a

/-- Rule 3 at one leaf: no write of `s` hits a register holding a live-out word of another key of
the same register class. -/
def leafInterOk (hw : HwTarget) (ra : RegAlloc) (exts : List (TileKey × Nat)) (S : Nat)
    (s : HStmt) (Lout : WordSet) : Bool :=
  s.leafWrites.all fun w => exts.all fun p =>
    p.1 == w.key || p.1.inAgpr hw != w.key.inAgpr hw ||
      (Lout.ofKey S p.1 &&& physWordMask (ra.base hw p.1) (ra.base hw w.key + w.off) w.len S) == 0

/-- Rules 2 and 3 over a body with live-out words `L` (structured traversal; loop bodies are
checked with the loop's fixed point `L ∪ gen` as live-out). -/
def allocLeavesOk (hw : HwTarget) (ra : RegAlloc) (exts : List (TileKey × Nat)) (S : Nat) :
    HStmt → WordSet → Bool
  | .skip, _ | .syncThreads, _ => true
  | .seq a b, L => allocLeavesOk hw ra exts S b L && allocLeavesOk hw ra exts S a (b.liveIn S L)
  | .parGrid _ _ _ b, L => allocLeavesOk hw ra exts S b L
  | .condBranch _ _ t e, L => allocLeavesOk hw ra exts S t L && allocLeavesOk hw ra exts S e L
  | .forLoop _ _ _ b, L => allocLeavesOk hw ra exts S b (L ||| b.liveIn S 0)
  | .pipelinedLoop _ _ _ p s0 s1 e, L =>
      let Ll := e.liveIn S L ||| s0.liveIn S (s1.liveIn S 0)
      allocLeavesOk hw ra exts S e L && allocLeavesOk hw ra exts S s1 Ll &&
        allocLeavesOk hw ra exts S s0 (s1.liveIn S Ll) && allocLeavesOk hw ra exts S p Ll
  | s, L => leafLocalOk hw ra s && leafInterOk hw ra exts S s L

/-- **The allocation check**: range, local rule and interference of `ra` on `body` (`.virt`
layouts are rejected). -/
def allocOk (hw : HwTarget) (ra : RegAlloc) (body : HStmt) : Bool :=
  match ra with
  | .virt _ => false
  | _ =>
      let exts := body.keyExts
      allocRangeOk hw ra exts && allocLeavesOk hw ra exts (extStride exts) body 0

theorem allocOk_virt (hw : HwTarget) (S : Nat) (body : HStmt) :
    allocOk hw (.virt S) body = false := rfl

-- ---------------------------------------------------------------------------
-- Diagnostics (executable; used to analyse census failures)
-- ---------------------------------------------------------------------------

/-- Human-readable list of the leaf violations of `allocOk`. -/
def allocViolations (hw : HwTarget) (ra : RegAlloc) (exts : List (TileKey × Nat)) (S : Nat) :
    HStmt → WordSet → List String
  | .skip, _ | .syncThreads, _ => []
  | .seq a b, L => allocViolations hw ra exts S b L ++ allocViolations hw ra exts S a (b.liveIn S L)
  | .parGrid _ _ _ b, L => allocViolations hw ra exts S b L
  | .condBranch _ _ t e, L => allocViolations hw ra exts S t L ++ allocViolations hw ra exts S e L
  | .forLoop _ _ _ b, L => allocViolations hw ra exts S b (L ||| b.liveIn S 0)
  | .pipelinedLoop _ _ _ p s0 s1 e, L =>
      let Ll := e.liveIn S L ||| s0.liveIn S (s1.liveIn S 0)
      allocViolations hw ra exts S e L ++ allocViolations hw ra exts S s1 Ll ++
        allocViolations hw ra exts S s0 (s1.liveIn S Ll) ++ allocViolations hw ra exts S p Ll
  | s, L =>
      let loc := if leafLocalOk hw ra s then [] else [s!"local: {repr s}"]
      let inter := if leafInterOk hw ra exts S s L then [] else
        [s!"interference: writes {s.leafWrites.map (·.key)} while live-out words {exts.map fun p => (p.1, L.ofKey S p.1)} in {repr s}"]
      loc ++ inter

/-- All violations of `allocOk hw ra body` (range and leaves). -/
def allocReport (hw : HwTarget) (ra : RegAlloc) (body : HStmt) : List String :=
  let exts := body.keyExts
  let rng := (exts.filter fun p => !allocRangeOk hw ra [p]).map fun p =>
    s!"range: key {p.1} ext {p.2} base {ra.base hw p.1}"
  rng ++ allocViolations hw ra exts (extStride exts) body 0

end OpLean.Compiler.IR
