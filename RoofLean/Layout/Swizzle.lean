/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Finset.Lattice.Fold
public import Mathlib.Data.Fintype.Card

/-!
# CuTe/Tile Layout, XOR Swizzle, Bank-Conflict, and Sector-Coalescing Algebra

Formalizes 2D tile layouts, 32-bank shared memory conflict analysis, 128-byte global memory
sector coalescing, and NVIDIA Hopper/CuTe XOR swizzling over `BitVec` and `Fin 32`.

Proves parametric universal theorems (not bounded concrete simulations) showing:
* Naive 32×32 row-major shared memory access is conflict-free by row, but triggers a full 32-way
  conflict (31 extra replays) by column.
* +1 padding (`stride = 33`) eliminates column conflicts at the cost of extra SMEM footprint.
* XOR swizzling (`col ^^^ row`) achieves **0 bank conflicts** on both row and column accesses,
  requires **0 extra SMEM**, stays strictly within `[0, 1024)`, and is 2D-injective (no aliasing).
* Aligned contiguous warp loads issue 1 global sector transaction, whereas stride-32 accesses
  issue 32 transactions.
-/

@[expose] public section

namespace RoofLean

/-! ## 2D Tile Layouts -/

/-- Strided 2D affine tile layout mapping logical `(r, c)` coordinates to linear offsets. -/
structure Layout2D where
  rows : ℕ
  cols : ℕ
  rowStride : ℕ
  colStride : ℕ
  offset : ℕ
  deriving Repr, DecidableEq

namespace Layout2D

/-- Evaluate a 2D layout at logical coordinates `(r, c)`. -/
def eval (L : Layout2D) (r c : ℕ) : ℕ :=
  L.offset + r * L.rowStride + c * L.colStride

/-- Coordinate bounds predicate for a 2D tile. -/
def inBounds (L : Layout2D) (r c : ℕ) : Prop :=
  r < L.rows ∧ c < L.cols

/-- Canonical row-major 2D layout. -/
def rowMajor (rows cols : ℕ) (offset : ℕ := 0) : Layout2D :=
  { rows := rows, cols := cols, rowStride := cols, colStride := 1, offset := offset }

/-- Canonical column-major 2D layout. -/
def colMajor (rows cols : ℕ) (offset : ℕ := 0) : Layout2D :=
  { rows := rows, cols := cols, rowStride := 1, colStride := rows, offset := offset }

theorem rowMajor_lt (rows cols r c : ℕ) (hr : r < rows) (hc : c < cols) :
    (rowMajor rows cols).eval r c < rows * cols := by
  unfold eval rowMajor
  dsimp only
  have h1 : r + 1 ≤ rows := hr
  calc
    0 + r * cols + c * 1 = r * cols + c := by omega
    _ < r * cols + cols := by omega
    _ = (r + 1) * cols := by rw [Nat.succ_mul]
    _ ≤ rows * cols := Nat.mul_le_mul_right cols h1

theorem colMajor_lt (rows cols r c : ℕ) (hr : r < rows) (hc : c < cols) :
    (colMajor rows cols).eval r c < rows * cols := by
  unfold eval colMajor
  dsimp only
  have h1 : c + 1 ≤ cols := hc
  calc
    0 + r * 1 + c * rows = c * rows + r := by omega
    _ < c * rows + rows := by omega
    _ = (c + 1) * rows := by rw [Nat.succ_mul]
    _ ≤ cols * rows := Nat.mul_le_mul_right rows h1
    _ = rows * cols := Nat.mul_comm cols rows

end Layout2D

/-! ## Shared Memory 32-Bank Model -/

/-- Shared memory bank index for a 4-byte word address in a 32-bank SMEM architecture. -/
def bankOf (addr : ℕ) : Fin 32 :=
  ⟨addr % 32, Nat.mod_lt _ (Nat.zero_lt_succ 31)⟩

/-- Number of warp lanes accessing shared memory bank `b`. -/
def bankCount (banks : Fin 32 → Fin 32) (b : Fin 32) : ℕ :=
  (Finset.univ.filter (fun lane => banks lane = b)).card

/-- A warp-wide shared memory access pattern is conflict-free iff every lane hits a distinct bank. -/
def isConflictFree (banks : Fin 32 → Fin 32) : Prop :=
  Function.Injective banks

/-- A warp-wide shared memory access has full 32-way bank conflict iff all lanes hit one bank. -/
def isFullConflict (banks : Fin 32 → Fin 32) : Prop :=
  ∃ b, ∀ lane, banks lane = b

/-- Extra hardware replay cycles induced by shared memory bank serialization (`max_count - 1`). -/
def extraReplaysOf (banks : Fin 32 → Fin 32) : ℕ :=
  (Finset.univ.sup (fun b => bankCount banks b)) - 1

theorem conflictFree_iff_bankCount_le_one (banks : Fin 32 → Fin 32) :
    isConflictFree banks ↔ ∀ b, bankCount banks b ≤ 1 := by
  constructor
  · intro hinj b
    unfold bankCount
    rw [Finset.card_le_one]
    intro x hx y hy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx hy
    exact hinj (hx.trans hy.symm)
  · intro hle x y hxy
    have hx : x ∈ Finset.univ.filter (fun lane => banks lane = banks x) := by
      simp
    have hy : y ∈ Finset.univ.filter (fun lane => banks lane = banks x) := by
      simp [hxy]
    have hcard : (Finset.univ.filter (fun lane => banks lane = banks x)).card ≤ 1 := hle (banks x)
    rw [Finset.card_le_one] at hcard
    exact hcard x hx y hy

theorem conflictFree_extraReplays_zero (banks : Fin 32 → Fin 32)
    (h : isConflictFree banks) : extraReplaysOf banks = 0 := by
  unfold extraReplaysOf
  have hle : ∀ b, bankCount banks b ≤ 1 := (conflictFree_iff_bankCount_le_one banks).mp h
  have hsup : Finset.univ.sup (fun b => bankCount banks b) ≤ 1 := by
    apply Finset.sup_le
    intro b _
    exact hle b
  exact Nat.sub_eq_zero_of_le hsup

theorem fullConflict_extraReplays_31 (banks : Fin 32 → Fin 32)
    (h : isFullConflict banks) : extraReplaysOf banks = 31 := by
  rcases h with ⟨b₀, hb₀⟩
  unfold extraReplaysOf
  have hcount_b0 : bankCount banks b₀ = 32 := by
    unfold bankCount
    have hfilt : Finset.univ.filter (fun lane => banks lane = b₀) = Finset.univ := by
      ext lane
      simp [hb₀ lane]
    rw [hfilt, Finset.card_univ, Fintype.card_fin]
  have hle32 : Finset.univ.sup (fun b => bankCount banks b) ≤ 32 := by
    apply Finset.sup_le
    intro b _
    unfold bankCount
    calc
      (Finset.univ.filter (fun lane => banks lane = b)).card ≤ Finset.univ.card :=
        Finset.card_filter_le _ _
      _ = 32 := by rw [Finset.card_univ, Fintype.card_fin]
  have hge32 : 32 ≤ Finset.univ.sup (fun b => bankCount banks b) := by
    calc
      32 = bankCount banks b₀ := hcount_b0.symm
      _ ≤ Finset.univ.sup (fun b => bankCount banks b) :=
        Finset.le_sup (Finset.mem_univ b₀)
  have hsup : Finset.univ.sup (fun b => bankCount banks b) = 32 :=
    Nat.le_antisymm hle32 hge32
  omega

/-! ## General BitVec & CuTe XOR Swizzle Algebra -/

/-- General `w`-bit XOR swizzle mapping `(row, col) ↦ col ^^^ row`. -/
def SwizzleBits (w : ℕ) (row col : BitVec w) : BitVec w :=
  col ^^^ row

theorem SwizzleBits_involutive (w : ℕ) (row : BitVec w) :
    Function.Involutive (SwizzleBits w row) := by
  intro col
  unfold SwizzleBits
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

theorem SwizzleBits_row_bijective (w : ℕ) (row : BitVec w) :
    Function.Bijective (fun col => SwizzleBits w row col) :=
  (SwizzleBits_involutive w row).bijective

theorem SwizzleBits_col_bijective (w : ℕ) (col : BitVec w) :
    Function.Bijective (fun row => SwizzleBits w row col) := by
  have hinv : Function.Involutive (fun row => SwizzleBits w row col) := by
    intro row
    unfold SwizzleBits
    dsimp only
    rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  exact hinv.bijective

/-- 5-bit Hopper/CuTe XOR swizzle over 32 banks (`BitVec 5`). -/
def swizzleBitVec (row col : BitVec 5) : BitVec 5 :=
  SwizzleBits 5 row col

theorem swizzleBitVec_involutive (row col : BitVec 5) :
    swizzleBitVec row (swizzleBitVec row col) = col :=
  SwizzleBits_involutive 5 row col

theorem swizzleBitVec_row_bijective (row : BitVec 5) :
    Function.Bijective (fun col => swizzleBitVec row col) :=
  SwizzleBits_row_bijective 5 row

theorem swizzleBitVec_col_bijective (col : BitVec 5) :
    Function.Bijective (fun row => swizzleBitVec row col) :=
  SwizzleBits_col_bijective 5 col

/-! ## Concrete 32×32 Shared Memory Addressing Schemes -/

/-- Naive 32×32 row-major shared memory layout (`stride = 32`). -/
def naiveSmemAddr (row col : Fin 32) : ℕ :=
  row.val * 32 + col.val

/-- Padded 32×32 shared memory layout (`stride = 33`, trades +32 words/row for conflict freedom). -/
def paddedSmemAddr (row col : Fin 32) : ℕ :=
  row.val * 33 + col.val

/-- XOR-swizzled 32×32 shared memory layout (`stride = 32`, column XOR'd with row). -/
def swizzledSmemAddr (row col : Fin 32) : ℕ :=
  row.val * 32 + (col.val ^^^ row.val)

lemma xor_lt_32 {a b : ℕ} (ha : a < 32) (hb : b < 32) : a ^^^ b < 32 :=
  Nat.xor_lt_two_pow (n := 5) ha hb

private lemma xor_cancel_right {a b c : ℕ} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

private lemma xor_cancel_left {a b c : ℕ} (h : c ^^^ a = c ^^^ b) : a = b := by
  rw [Nat.xor_comm c a, Nat.xor_comm c b] at h
  exact xor_cancel_right h

/-- Naive 32×32 SMEM is conflict-free when accessed along rows. -/
theorem naive_row_conflictFree (row : Fin 32) :
    isConflictFree (fun lane => bankOf (naiveSmemAddr row lane)) := by
  intro l₁ l₂ h
  have hval := congrArg Fin.val h
  unfold bankOf naiveSmemAddr at hval
  dsimp only at hval
  have hl₁ := l₁.isLt
  have hl₂ := l₂.isLt
  ext
  omega

/-- Naive 32×32 SMEM suffers a full 32-way conflict when accessed along columns. -/
theorem naive_col_fullConflict (col : Fin 32) :
    isFullConflict (fun lane => bankOf (naiveSmemAddr lane col)) := by
  refine ⟨col, ?_⟩
  intro lane
  ext
  unfold bankOf naiveSmemAddr
  dsimp only
  have hc := col.isLt
  omega

theorem naive_col_extraReplays (col : Fin 32) :
    extraReplaysOf (fun lane => bankOf (naiveSmemAddr lane col)) = 31 :=
  fullConflict_extraReplays_31 _ (naive_col_fullConflict col)

/-- Padding (`stride = 33`) eliminates both row and column bank conflicts. -/
theorem padded33_row_conflictFree (row : Fin 32) :
    isConflictFree (fun lane => bankOf (paddedSmemAddr row lane)) := by
  intro l₁ l₂ h
  have hval := congrArg Fin.val h
  unfold bankOf paddedSmemAddr at hval
  dsimp only at hval
  have hl₁ := l₁.isLt
  have hl₂ := l₂.isLt
  ext
  omega

theorem padded33_col_conflictFree (col : Fin 32) :
    isConflictFree (fun lane => bankOf (paddedSmemAddr lane col)) := by
  intro l₁ l₂ h
  have hval := congrArg Fin.val h
  unfold bankOf paddedSmemAddr at hval
  dsimp only at hval
  have hl₁ := l₁.isLt
  have hl₂ := l₂.isLt
  ext
  omega

theorem padded33_row_extraReplays (row : Fin 32) :
    extraReplaysOf (fun lane => bankOf (paddedSmemAddr row lane)) = 0 :=
  conflictFree_extraReplays_zero _ (padded33_row_conflictFree row)

theorem padded33_col_extraReplays (col : Fin 32) :
    extraReplaysOf (fun lane => bankOf (paddedSmemAddr lane col)) = 0 :=
  conflictFree_extraReplays_zero _ (padded33_col_conflictFree col)

/-- XOR swizzle is conflict-free along every row (0 extra replays, 0 padding overhead). -/
theorem swizzled_row_conflictFree (row : Fin 32) :
    isConflictFree (fun lane => bankOf (swizzledSmemAddr row lane)) := by
  intro l₁ l₂ h
  have hval := congrArg Fin.val h
  unfold bankOf swizzledSmemAddr at hval
  dsimp only at hval
  have hlt₁ : l₁.val ^^^ row.val < 32 := xor_lt_32 l₁.isLt row.isLt
  have hlt₂ : l₂.val ^^^ row.val < 32 := xor_lt_32 l₂.isLt row.isLt
  have hmod : l₁.val ^^^ row.val = l₂.val ^^^ row.val := by omega
  exact Fin.ext (xor_cancel_right hmod)

/-- XOR swizzle is conflict-free along every column (eliminates the 32-way conflict!). -/
theorem swizzled_col_conflictFree (col : Fin 32) :
    isConflictFree (fun lane => bankOf (swizzledSmemAddr lane col)) := by
  intro l₁ l₂ h
  have hval := congrArg Fin.val h
  unfold bankOf swizzledSmemAddr at hval
  dsimp only at hval
  have hlt₁ : col.val ^^^ l₁.val < 32 := xor_lt_32 col.isLt l₁.isLt
  have hlt₂ : col.val ^^^ l₂.val < 32 := xor_lt_32 col.isLt l₂.isLt
  have hmod : col.val ^^^ l₁.val = col.val ^^^ l₂.val := by omega
  exact Fin.ext (xor_cancel_left hmod)

theorem swizzled_row_extraReplays (row : Fin 32) :
    extraReplaysOf (fun lane => bankOf (swizzledSmemAddr row lane)) = 0 :=
  conflictFree_extraReplays_zero _ (swizzled_row_conflictFree row)

theorem swizzled_col_extraReplays (col : Fin 32) :
    extraReplaysOf (fun lane => bankOf (swizzledSmemAddr lane col)) = 0 :=
  conflictFree_extraReplays_zero _ (swizzled_col_conflictFree col)

/-- XOR swizzle stays strictly inside the exact 32×32 = 1024-word SMEM footprint. -/
theorem swizzled_in_bounds (row col : Fin 32) :
    swizzledSmemAddr row col < 1024 := by
  unfold swizzledSmemAddr
  have hxor : col.val ^^^ row.val < 32 := xor_lt_32 col.isLt row.isLt
  have hr := row.isLt
  omega

/-- XOR swizzle is injective over 2D coordinates `(row, col)`: zero SMEM aliasing. -/
theorem swizzled_injective_2d {r₁ c₁ r₂ c₂ : Fin 32}
    (hne : (r₁, c₁) ≠ (r₂, c₂)) :
    swizzledSmemAddr r₁ c₁ ≠ swizzledSmemAddr r₂ c₂ := by
  intro heq
  unfold swizzledSmemAddr at heq
  have h1 : c₁.val ^^^ r₁.val < 32 := xor_lt_32 c₁.isLt r₁.isLt
  have h2 : c₂.val ^^^ r₂.val < 32 := xor_lt_32 c₂.isLt r₂.isLt
  have hr_eq : r₁.val = r₂.val := by omega
  have hr : r₁ = r₂ := Fin.ext hr_eq
  subst hr
  have hxor : c₁.val ^^^ r₁.val = c₂.val ^^^ r₁.val := by omega
  have hc : c₁ = c₂ := Fin.ext (xor_cancel_right hxor)
  exact hne (by subst hc; rfl)

/-! ## Global Memory 128-Byte Sector Coalescing Model -/

/-- 128-byte global memory sector index for a 4-byte word address (`addr / 32`). -/
def sectorOf (addr : ℕ) : ℕ :=
  addr / 32

/-- Distinct 128-byte memory transactions issued by a 32-lane warp. -/
def warpTransactions (addrs : Fin 32 → ℕ) : ℕ :=
  (Finset.univ.image (fun lane => sectorOf (addrs lane))).card

/-- An aligned unit-stride warp access touches exactly 1 sector transaction. -/
theorem coalesced_aligned_one_tx (base : ℕ) (hbase : base % 32 = 0)
    (addrs : Fin 32 → ℕ) (haddr : ∀ lane : Fin 32, addrs lane = base + lane.val) :
    warpTransactions addrs = 1 := by
  unfold warpTransactions
  have himg : Finset.univ.image (fun lane => sectorOf (addrs lane)) = {base / 32} := by
    ext s
    simp only [Finset.mem_image, Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · rintro ⟨lane, rfl⟩
      unfold sectorOf
      rw [haddr lane]
      have hl := lane.isLt
      omega
    · intro hs
      refine ⟨⟨0, Nat.zero_lt_succ 31⟩, ?_⟩
      unfold sectorOf
      rw [haddr ⟨0, Nat.zero_lt_succ 31⟩]
      omega
  rw [himg, Finset.card_singleton]

/-- A stride-32 warp access (such as naive uncoalesced column write) issues 32 transactions. -/
theorem strided32_32_tx (base : ℕ)
    (addrs : Fin 32 → ℕ) (haddr : ∀ lane : Fin 32, addrs lane = base + lane.val * 32) :
    warpTransactions addrs = 32 := by
  unfold warpTransactions
  have hinj : Function.Injective (fun lane : Fin 32 => sectorOf (addrs lane)) := by
    intro l₁ l₂ h
    dsimp only [sectorOf] at h
    rw [haddr l₁, haddr l₂] at h
    ext
    omega
  rw [Finset.card_image_of_injective Finset.univ hinj, Finset.card_univ, Fintype.card_fin]

end RoofLean
