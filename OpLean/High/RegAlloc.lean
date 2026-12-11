/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.HwTarget

/-!
# VGPR allocation certificates (`OpLean.High.RegAlloc`)

Data of the register-allocation design (`takeover/alloc/DESIGN.md` §1.1): a tile register is
identified by its key `(isAccum, id)` (the physical map never depended on `TileReg.dwords`), and an
allocation `RegAlloc` gives the base register of every key.

* `RegAlloc.legacy` is the fixed map of the lowering without the modulus:
  vector key `r` ↦ `v[regMapVecBase + 4 r]`, accumulator key `r` ↦ `v[regMapAccBase + 8 r]` on a
  target without AGPRs (gfx1100) and `a[4 r]` on a target with an AGPR file (CDNA), exactly as
  `physTileReg` places them;
* `RegAlloc.table vec acc` lists an explicit base per key id;
* `RegAlloc.virt S` is the semantic layout `(acc, id) ↦ S · (2 id + acc)` (injective, no bound);
  it is never lowered (the allocation check rejects it).

`lowerScratchVgprs` is the reservation of the lowering below the tile registers (`v0` = workitem
id, `v1 … v7` = address / butterfly / LDS scratch and hoisted matrix addresses). It is the first
VGPR of the legacy vector map, not a capacity limit.

Definitions only; the executable allocation check is `OpLean.Compiler.IR.AllocCheck`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.AMDGPU

/-- A tile-register key `(isAccum, id)`. -/
abbrev TileKey := Bool × Nat

/-- Dense numbering of keys (`2 id + acc`), used for bit-set live sets and the virtual layout. -/
@[inline] def TileKey.code (k : TileKey) : Nat := 2 * k.2 + (if k.1 then 1 else 0)

/-- Inverse of `TileKey.code`. -/
@[inline] def TileKey.ofCode (c : Nat) : TileKey := (c % 2 == 1, c / 2)

/-- VGPRs `v0 … v(lowerScratchVgprs - 1)` are reserved by the lowering (workitem id, address,
butterfly and LDS scratch, hoisted matrix addresses); tile registers live above them. -/
abbrev lowerScratchVgprs : Nat := regMapVecBase

/-- VGPR allocation certificate. -/
inductive RegAlloc where
  /-- The fixed map of the lowering (without the modulus). -/
  | legacy
  /-- Explicit base per key id (index = id) for vector and accumulator keys. -/
  | table (vec acc : List Nat)
  /-- Semantic layout with stride `S`: `(acc, id) ↦ S · (2 id + acc)`; never lowered. -/
  | virt (stride : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- Accumulator keys live in the AGPR file on targets that have one (CDNA), in the VGPR file
otherwise (gfx1100), as in `physTileReg`. -/
@[inline] def _root_.OpLean.AMDGPU.HwTarget.accInAgpr (hw : HwTarget) : Bool := hw.agprs != 0

/-- TEMPORARY (to become a `HwTarget` field): VGPR/AGPR tuple alignment. -/
def _root_.OpLean.AMDGPU.HwTarget.vgprTupleAlign (hw : HwTarget) : Nat := if hw.accInAgpr then 2 else 1

/-- Does key `k` live in the AGPR file on `hw`? -/
@[inline] def TileKey.inAgpr (hw : HwTarget) (k : TileKey) : Bool := k.1 && hw.accInAgpr

/-- Base register of key `k` under the allocation (VGPR or AGPR index, see `TileKey.inAgpr`). -/
def RegAlloc.base (hw : HwTarget) : RegAlloc → TileKey → Nat
  | .legacy, (false, r) => regMapVecBase + 4 * r
  | .legacy, (true, r) => if hw.accInAgpr then 4 * r else regMapAccBase + 8 * r
  | .table vec _, (false, r) => vec.getD r 0
  | .table _ acc, (true, r) => acc.getD r 0
  | .virt S, k => S * k.code

/-- Base VGPR of scalar (vector) tile `r`. -/
@[inline] def RegAlloc.vbase (hw : HwTarget) (ra : RegAlloc) (r : Nat) : Nat := ra.base hw (false, r)

theorem RegAlloc.legacy_vbase (hw : HwTarget) (r : Nat) :
    RegAlloc.legacy.vbase hw r = regMapVecBase + 4 * r := rfl

theorem RegAlloc.legacy_acc_gfx1100 (r : Nat) :
    RegAlloc.legacy.base gfx1100 (true, r) = regMapAccBase + 8 * r := rfl

end OpLean.High
