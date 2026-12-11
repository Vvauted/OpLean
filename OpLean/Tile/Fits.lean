/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Elab

/-!
# Tile language: resource capacities of a hardware target (`OpLean.Tile.Fits`)

Design v2.1 A1: the typing (`WellTyped`) is hardware-independent; every capacity is a condition
`Fits hw p` against the fields of a `HwTarget` and, where the legacy fixed register map still
imposes a slot count, against the named `regMap*` macros (`OpLean.AMDGPU.RegMapLimits`; they
disappear with the register allocation).

`Fits hw p` collects:

* **VGPRs** (old typing `Budget`, now against `hw.vgprs`): fragment VGPRs + `regMapReservedVgprs`
  + staging / WMMA operand VGPRs `8·(1 + opRows + opCols)` `≤ hw.vgprs`;
* **accumulator map** (`IRBudget` of `ElabComplete`): fragment VGPRs + staging / operand VGPRs fit
  between `regMapAccBase` and `regMapVgprWatermark`;
* **operand slots**: `opRows + opCols ≤ regMapOperandSlots`;
* **LDS**: shared bytes `≤ hw.ldsBytes`;
* **SGPRs** (E1 M1, E14/M2, E16): buffer pointers `≤ regMapPtrSlots`, `u32` parameters (size
  parameters `collectLins p` + kernel scalars `rScalars`) `≤ regMapU32Slots`, loop counters (the
  iterator names index the loop-SGPR map) `< regMapLoopSlots`.

`fits hw p : Bool` decides it (`fits_iff`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.AMDGPU OpLean.Language

/-! ## Resource measures -/

/-- VGPRs per lane of a fragment. -/
def FBuf.vgprs (f : FBuf) : Nat :=
  match f.layout with
  | .wmma .a wr _ => f.rows / (16 * wr) * (f.cols / 16) * 8
  | .wmma .b _ wc => f.rows / (16 * wc) * (f.cols / 16) * 8
  | .wmma .c wr wc => f.rows / (16 * wr) * (f.cols / (16 * wc)) * 8
  | .blk wr wc => (f.rows / wr * (f.cols / wc) + 31) / 32
  -- C-layout row vector: a lane holds every other row of its wave's rows (`wmmaRowOf`)
  | .rowv wr _ => (f.rows / wr + 1) / 2
  | .colv _ wc => f.cols / wc
  | .rep => f.rows * f.cols

def SBuf.bytes (s : SBuf) : Nat := s.rows * s.cols * s.dt.bytes

/-- WMMA sub-tile rows per wave of a fragment (`0` for the other layouts). -/
def FBuf.subRows (f : FBuf) : Nat :=
  match f.layout with
  | .wmma _ wr _ => f.rows / (16 * wr)
  | _ => 0

/-- WMMA sub-tile columns per wave of a fragment (`0` for the other layouts). -/
def FBuf.subCols (f : FBuf) : Nat :=
  match f.layout with
  | .wmma _ _ wc => f.cols / (16 * wc)
  | _ => 0

/-- WMMA operand rows / columns of the program's GEMMs (widest fragment). -/
def Prog.opRows (p : Prog) : Nat := (p.frags.map FBuf.subRows).foldr max 0
def Prog.opCols (p : Prog) : Nat := (p.frags.map FBuf.subCols).foldr max 0

/-- Number of kernel scalars referenced by map operands. -/
def opNScalars : List Operand → Nat
  | [] => 0
  | .scalar q :: os => max (q + 1) (opNScalars os)
  | _ :: os => opNScalars os

/-- Number of kernel scalars of a program (map operands and epilogues). -/
def Stmt.rScalars : Stmt → Nat
  | .seq a b | .ite _ a b => max a.rScalars b.rScalars
  | .loop _ _ _ b => b.rScalars
  | .map _ _ ops => opNScalars ops
  | .epi _ e => epiNScalars e
  | _ => 0

theorem Stmt.nScalars_le_rScalars : ∀ s : Stmt, s.nScalars ≤ s.rScalars
  | .seq a b | .ite _ a b => by
      have := a.nScalars_le_rScalars; have := b.nScalars_le_rScalars
      simp only [Stmt.nScalars, Stmt.rScalars]; omega
  | .loop _ _ _ b => by
      have := b.nScalars_le_rScalars; simp only [Stmt.nScalars, Stmt.rScalars]; omega
  | .epi _ _ => by simp only [Stmt.nScalars, Stmt.rScalars]; omega
  | .skip | .barrier | .copy .. | .fill .. | .gemm .. | .map .. | .reduce .. => by
      simp only [Stmt.nScalars]; omega

/-! ## The capacities -/

/-- **The program fits the hardware target `hw`** (design v2.1 A1; see the module docstring). -/
structure Fits (hw : HwTarget) (p : Prog) : Prop where
  vgprs : (p.frags.map FBuf.vgprs).sum + regMapReservedVgprs + 8 * (1 + p.opRows + p.opCols) ≤ hw.vgprs
  accMap : (p.frags.map FBuf.vgprs).sum + 8 * (1 + p.opRows + p.opCols) ≤
    regMapVgprWatermark - regMapAccBase
  operands : p.opRows + p.opCols ≤ regMapOperandSlots
  lds : (p.shared.map SBuf.bytes).sum ≤ hw.ldsBytes
  ptrs : p.bufs.length ≤ regMapPtrSlots
  params : (collectLins p).length + p.body.rScalars ≤ regMapU32Slots
  loops : ∀ it ∈ p.body.binds, it < regMapLoopSlots

/-- **Decidable resource check.** -/
def fits (hw : HwTarget) (p : Prog) : Bool :=
  decide ((p.frags.map FBuf.vgprs).sum + regMapReservedVgprs + 8 * (1 + p.opRows + p.opCols) ≤ hw.vgprs) &&
  decide ((p.frags.map FBuf.vgprs).sum + 8 * (1 + p.opRows + p.opCols) ≤
    regMapVgprWatermark - regMapAccBase) &&
  decide (p.opRows + p.opCols ≤ regMapOperandSlots) &&
  decide ((p.shared.map SBuf.bytes).sum ≤ hw.ldsBytes) &&
  decide (p.bufs.length ≤ regMapPtrSlots) &&
  decide ((collectLins p).length + p.body.rScalars ≤ regMapU32Slots) &&
  p.body.binds.all (fun it => decide (it < regMapLoopSlots))

theorem fits_iff (hw : HwTarget) (p : Prog) : fits hw p = true ↔ Fits hw p := by
  unfold fits
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
  constructor
  · rintro ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩; exact ⟨h1, h2, h3, h4, h5, h6, h7⟩
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7⟩; exact ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩

instance (hw : HwTarget) (p : Prog) : Decidable (Fits hw p) := decidable_of_iff _ (fits_iff hw p)

/-! ## Consequences used by the elaborator gates -/

namespace Fits

variable {hw : HwTarget} {p : Prog}

/-- The size parameters fit the `u32` SGPR map. -/
theorem lins (h : Fits hw p) : (collectLins p).length ≤ regMapU32Slots := by
  have := h.params; omega

/-- The `u32` parameters of the accumulator elaborator (`Prog.elab`: size parameters + epilogue
scalars) fit the `u32` SGPR map. -/
theorem elabParams (h : Fits hw p) : (collectLins p).length + p.body.nScalars ≤ regMapU32Slots := by
  have := h.params; have := p.body.nScalars_le_rScalars; omega

end Fits

end OpLean.TileLang
