/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import OpLean.Lang.SymbolicExec.Core
public import OpLean.Lang.SymbolicExec.BitVec
public import OpLean.Lang.SymbolicExec.Word

/-!
# GPU Buffer / Tile Memory Representations & Frame Automation (`SymbolicExec.MemRep`)

Modeled on `Vvauted/Complexity`'s `ArrayRep`, `Footprint`, `Frame`, and `ram_total_store`
(adapted to AMDGPU Wave32/Wave64 multi-lane HBM/LDS updates, strictly zero-Mathlib):

* **64-bit Buffer & Tile Representations**:
  - `dwordAddr64`, `MemFrameOn`, `NatMemFrameOn`, `DwordSliceRep`
  - `Tile2DRep`, `tile2DAddr64` (2D strided dword tiles with generic injectivity & row-disjointness)
  - `Bf16RowTile16Rep`, `Bf16ColTile16Rep`, and generic `wmmaDot_of_bf16Tiles` for RDNA3
    `v_wmma_f32_16x16x16_bf16`.
* **Memory Layer Automation**:
  - `roof_mem_frame [facts]` peels arbitrary chains of `bvWriteLanes` / `writeLanes` layers to
    prove outside-region preservation (`MemFrameOn` or `∀ a, ... → mem a = mem₀ a`).
  - `roof_mem_peel [facts]` skips outer non-aliasing `writeLanes` / `bvWriteLanes` layers via
    `*_outside` and rewrites the hitting layer via `*_eq_of_inj`.
-/

@[expose] public section

namespace OpLean.Lang

-- ---------------------------------------------------------------------------
-- 64-Bit Dword Addressing & Non-Aliasing Frame Predicates
-- ---------------------------------------------------------------------------

/-- 64-bit byte address of dword index `idx` relative to `base`. -/
@[inline] def dwordAddr64 (base : BitVec 64) (idx : Nat) : BitVec 64 :=
  base + BitVec.ofNat 64 (4 * idx)

theorem dwordAddr64_eq_iff (base : BitVec 64) {i j : Nat}
    (hi : 4 * i < 2 ^ 64) (hj : 4 * j < 2 ^ 64) :
    dwordAddr64 base i = dwordAddr64 base j ↔ i = j := by
  unfold dwordAddr64
  rw [bv64_add_cancel_eq_iff base (4 * i) (4 * j) hi hj]
  omega

theorem dwordAddr64_add (base : BitVec 64) (a b : Nat) :
    dwordAddr64 base (a + b) = base + BitVec.ofNat 64 (4 * a) + BitVec.ofNat 64 (4 * b) := by
  unfold dwordAddr64
  rw [bv64_add_ofNat_ofNat]
  congr 2
  omega

/-- Preservation of `BitVec 64 → BitVec 32` memory outside `region` (mirroring `ArrayFrame`). -/
def MemFrameOn (mem₀ mem₁ : BitVec 64 → BitVec 32) (region : BitVec 64 → Prop) : Prop :=
  ∀ a : BitVec 64, ¬ region a → mem₁ a = mem₀ a

theorem MemFrameOn.refl (mem : BitVec 64 → BitVec 32) (region : BitVec 64 → Prop) :
    MemFrameOn mem mem region := fun _ _ => rfl

theorem MemFrameOn.trans {mem₀ mem₁ mem₂ : BitVec 64 → BitVec 32} {region : BitVec 64 → Prop}
    (h₁ : MemFrameOn mem₀ mem₁ region) (h₂ : MemFrameOn mem₁ mem₂ region) :
    MemFrameOn mem₀ mem₂ region := fun a ha => (h₂ a ha).trans (h₁ a ha)

theorem MemFrameOn.mono {mem₀ mem₁ : BitVec 64 → BitVec 32} {r₁ r₂ : BitVec 64 → Prop}
    (hsub : ∀ a, r₁ a → r₂ a) (hf : MemFrameOn mem₀ mem₁ r₁) :
    MemFrameOn mem₀ mem₁ r₂ := fun a ha => hf a (fun h => ha (hsub a h))

theorem bvWriteLanes_frame_of_sub {W : Nat} (mem₀ mem : BitVec 64 → BitVec 32)
    (region : BitVec 64 → Prop) (addr : Fin W → BitVec 64) (val : Fin W → BitVec 32)
    (hmem : MemFrameOn mem₀ mem region) (hsub : ∀ l : Fin W, region (addr l)) :
    MemFrameOn mem₀ (bvWriteLanes mem addr val) region := by
  intro a ha
  rw [bvWriteLanes_outside mem addr val (a := a) (fun l heq => ha (heq ▸ hsub l))]
  exact hmem a ha

/-- Preservation of `Nat → Nat` memory outside `region`. -/
def NatMemFrameOn (mem₀ mem₁ : Nat → Nat) (region : Nat → Prop) : Prop :=
  ∀ a : Nat, ¬ region a → mem₁ a = mem₀ a

theorem writeLanes_frame_of_sub {W : Nat} (mem₀ mem : Nat → Nat)
    (region : Nat → Prop) (addr val : Fin W → Nat)
    (hmem : NatMemFrameOn mem₀ mem region) (hsub : ∀ l : Fin W, region (addr l)) :
    NatMemFrameOn mem₀ (writeLanes mem addr val) region := by
  intro a ha
  rw [writeLanes_outside mem addr val (a := a) (fun l heq => ha (heq ▸ hsub l))]
  exact hmem a ha

-- ---------------------------------------------------------------------------
-- Contiguous 64-Bit Dword Slice & 2D Strided Tile Representations
-- ---------------------------------------------------------------------------

/-- Logical representation of a contiguous 64-bit dword slice `xs` in `mem`. -/
structure DwordSliceRep (mem : BitVec 64 → BitVec 32) (base : BitVec 64)
    (xs : List (BitVec 32)) : Prop where
  fits : 4 * xs.length ≤ 2 ^ 64
  lookup : ∀ (i : Nat) (hi : i < xs.length), mem (dwordAddr64 base i) = xs[i]

namespace DwordSliceRep

theorem addr_inj {mem : BitVec 64 → BitVec 32} {base : BitVec 64} {xs : List (BitVec 32)}
    (hrep : DwordSliceRep mem base xs) {i j : Nat}
    (hi : i < xs.length) (hj : j < xs.length)
    (heq : dwordAddr64 base i = dwordAddr64 base j) : i = j := by
  have hfit := hrep.fits
  exact (dwordAddr64_eq_iff base (by omega) (by omega)).mp heq

theorem read {mem : BitVec 64 → BitVec 32} {base : BitVec 64} {xs : List (BitVec 32)}
    (hrep : DwordSliceRep mem base xs) {i : Nat} (hi : i < xs.length) :
    mem (dwordAddr64 base i) = xs[i] :=
  hrep.lookup i hi

theorem wave_inj {W : Nat} (base : BitVec 64) (off : Nat) (hoff : 4 * (off + W) ≤ 2 ^ 64) :
    ∀ l₁ l₂ : Fin W,
      dwordAddr64 base (off + l₁.val) = dwordAddr64 base (off + l₂.val) → l₁ = l₂ := by
  intro l₁ l₂ heq
  have h1 := (dwordAddr64_eq_iff base
    (by have := l₁.isLt; omega) (by have := l₂.isLt; omega)).mp heq
  exact Fin.ext (by omega)

end DwordSliceRep

/-- Byte address of `(rowBase + r, colBase + c)` in a 2D row-major matrix of stride `stride`. -/
@[inline] def tile2DAddr64 (base : BitVec 64) (rowBase stride colBase r c : Nat) : BitVec 64 :=
  base + BitVec.ofNat 64 (4 * ((rowBase + r) * stride + (colBase + c)))

/-- Bounds descriptor for a `rows × cols` 2D sub-tile at `(rowBase, colBase)` with stride `stride`. -/
structure Tile2DRep (rows cols stride rowBase colBase : Nat) (base : BitVec 64) : Prop where
  hcols : colBase + cols ≤ stride
  hfit : 4 * ((rowBase + rows) * stride) ≤ 2 ^ 64

namespace Tile2DRep

private theorem div_mul_add_eq {x y stride : Nat} (hy : y < stride) :
    (x * stride + y) / stride = x := by
  rw [Nat.mul_comm x stride, Nat.mul_add_div (by omega : 0 < stride),
    Nat.div_eq_of_lt hy, Nat.add_zero]

theorem addr_lt_2p64 {rows cols stride rowBase colBase : Nat} {base : BitVec 64}
    (ht : Tile2DRep rows cols stride rowBase colBase base) {r c : Nat}
    (hr : r < rows) (hc : c < cols) :
    4 * ((rowBase + r) * stride + (colBase + c)) < 2 ^ 64 := by
  have h1 := ht.hcols
  have h2 := ht.hfit
  have hr1 : rowBase + r + 1 ≤ rowBase + rows := by omega
  have hmul : (rowBase + r + 1) * stride ≤ (rowBase + rows) * stride :=
    Nat.mul_le_mul_right _ hr1
  have hstep : (rowBase + r) * stride + stride = (rowBase + r + 1) * stride := by
    simp only [Nat.add_mul, Nat.one_mul, Nat.add_assoc]
  omega

theorem cell_eq_iff {rows cols stride rowBase colBase : Nat} {base : BitVec 64}
    (ht : Tile2DRep rows cols stride rowBase colBase base) {r₁ c₁ r₂ c₂ : Nat}
    (hr₁ : r₁ < rows) (hc₁ : c₁ < cols) (hr₂ : r₂ < rows) (hc₂ : c₂ < cols) :
    tile2DAddr64 base rowBase stride colBase r₁ c₁ =
      tile2DAddr64 base rowBase stride colBase r₂ c₂ ↔ r₁ = r₂ ∧ c₁ = c₂ := by
  constructor
  · intro heq
    have hb₁ := ht.addr_lt_2p64 hr₁ hc₁
    have hb₂ := ht.addr_lt_2p64 hr₂ hc₂
    have hflat := (bv64_add_cancel_eq_iff base _ _ hb₁ hb₂).mp heq
    have hcols := ht.hcols
    have hl₁ : (rowBase + r₁) * stride + (colBase + c₁) =
        (rowBase + r₂) * stride + (colBase + c₂) := by omega
    have hrow := congrArg (· / stride) hl₁
    rw [div_mul_add_eq (by omega : colBase + c₁ < stride),
      div_mul_add_eq (by omega : colBase + c₂ < stride)] at hrow
    have hrEq : r₁ = r₂ := by omega
    subst hrEq
    exact ⟨rfl, by omega⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem row_inj {W rows cols stride rowBase colBase : Nat} {base : BitVec 64}
    (ht : Tile2DRep rows cols stride rowBase colBase base) (hW : W ≤ cols)
    {r : Nat} (hr : r < rows) :
    ∀ c₁ c₂ : Fin W,
      tile2DAddr64 base rowBase stride colBase r c₁.val =
        tile2DAddr64 base rowBase stride colBase r c₂.val → c₁ = c₂ := by
  intro c₁ c₂ heq
  have h := (ht.cell_eq_iff hr (by have := c₁.isLt; omega) hr (by have := c₂.isLt; omega)).mp heq
  exact Fin.ext h.2

theorem row_ne {rows cols stride rowBase colBase : Nat} {base : BitVec 64}
    (ht : Tile2DRep rows cols stride rowBase colBase base)
    {r₁ c₁ r₂ c₂ : Nat} (hr₁ : r₁ < rows) (hc₁ : c₁ < cols)
    (hr₂ : r₂ < rows) (hc₂ : c₂ < cols) (hne : r₁ ≠ r₂) :
    tile2DAddr64 base rowBase stride colBase r₁ c₁ ≠
      tile2DAddr64 base rowBase stride colBase r₂ c₂ := by
  intro heq
  exact hne ((ht.cell_eq_iff hr₁ hc₁ hr₂ hc₂).mp heq).1

theorem store_row_step {W rows cols stride rowBase colBase : Nat} {base : BitVec 64}
    (ht : Tile2DRep rows cols stride rowBase colBase base) (hW : W = cols)
    (hbmInit mem : BitVec 64 → BitVec 32)
    {k : Nat} (hk : k < rows)
    (addr : Fin W → BitVec 64)
    (haddr : ∀ l : Fin W, addr l = tile2DAddr64 base rowBase stride colBase k l.val)
    (val : Fin W → BitVec 32)
    (expected : Nat → Fin W → BitVec 32)
    (hval : ∀ c : Fin W, val c = expected k c)
    (hprevRows : ∀ (r : Nat) (c : Fin W), r < k →
      mem (tile2DAddr64 base rowBase stride colBase r c.val) = expected r c)
    (hprevFrame : MemFrameOn hbmInit mem
      (fun a => ∃ (r : Nat) (c : Fin W), r < k ∧ a = tile2DAddr64 base rowBase stride colBase r c.val)) :
    (∀ (r : Nat) (c : Fin W), r < k + 1 →
      (bvWriteLanes mem addr val) (tile2DAddr64 base rowBase stride colBase r c.val) = expected r c) ∧
    MemFrameOn hbmInit (bvWriteLanes mem addr val)
      (fun a => ∃ (r : Nat) (c : Fin W), r < k + 1 ∧ a = tile2DAddr64 base rowBase stride colBase r c.val) := by
  have hInj : ∀ l₁ l₂ : Fin W, addr l₁ = addr l₂ → l₁ = l₂ := by
    intro l₁ l₂ heq
    rw [haddr l₁, haddr l₂] at heq
    exact ht.row_inj (by omega) hk l₁ l₂ heq
  constructor
  · intro r c hr
    by_cases hrk : r = k
    · subst hrk
      rw [← haddr c, bvWriteLanes_eq_of_inj _ _ _ hInj c, hval c]
    · have hOut : ∀ l : Fin W,
          addr l ≠ tile2DAddr64 base rowBase stride colBase r c.val := by
        intro l heq
        rw [haddr l] at heq
        exact ht.row_ne hk (by have := l.isLt; omega) (by omega) (by have := c.isLt; omega)
          (Ne.symm hrk) heq
      rw [bvWriteLanes_outside _ _ _ hOut]
      exact hprevRows r c (by omega)
  · intro a ha
    have hOut : ∀ l : Fin W, addr l ≠ a := by
      intro l heq
      apply ha
      exact ⟨k, l, by omega, (heq.symm.trans (haddr l))⟩
    rw [bvWriteLanes_outside _ _ _ hOut]
    exact hprevFrame a (fun ⟨r, c, hr, heq⟩ => ha ⟨r, c, by omega, heq⟩)

end Tile2DRep

-- ---------------------------------------------------------------------------
-- Reusable RDNA3 (`gfx1100` Wave32) BF16→FP32 WMMA Tile Representation & Bridge
-- ---------------------------------------------------------------------------

/-- Packed `16×16` row-major BF16 tile representation (`2` BF16 values per 32-bit dword). -/
def Bf16RowTile16Rep (mem : BitVec 64 → BitVec 32) (aPtr : BitVec 64)
    (A : Fin 16 → Fin 16 → Nat) : Prop :=
  ∀ (r : Fin 16) (p : Fin 8),
    mem (aPtr + BitVec.ofNat 64 (32 * r.val + 4 * p.val)) =
      packBf16Pair
        (natToBf16Bits (A r ⟨2 * p.val, by omega⟩))
        (natToBf16Bits (A r ⟨2 * p.val + 1, by omega⟩))

/-- Packed `16×16` column-major BF16 tile representation (`2` BF16 values per 32-bit dword). -/
def Bf16ColTile16Rep (mem : BitVec 64 → BitVec 32) (bPtr : BitVec 64)
    (B : Fin 16 → Fin 16 → Nat) : Prop :=
  ∀ (c : Fin 16) (p : Fin 8),
    mem (bPtr + BitVec.ofNat 64 (32 * c.val + 4 * p.val)) =
      packBf16Pair
        (natToBf16Bits (B ⟨2 * p.val, by omega⟩ c))
        (natToBf16Bits (B ⟨2 * p.val + 1, by omega⟩ c))

theorem wmmaExtractRowTile16_of_loads
    (st0 : BvWaveState 32) (aPtr : BitVec 64) (hbmInit : BitVec 64 → BitVec 32)
    (A : Fin 16 → Fin 16 → Nat) (hA : Bf16RowTile16Rep hbmInit aPtr A)
    (st1 st2 stAcc : BvWaveState 32)
    (hSt1 : st1 = st0.updVgprRange 8 4 (fun l d =>
      hbmInit (aPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt2 : st2 = st1.updVgprRange 12 4 (fun l d =>
      hbmInit (aPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hAcc_eq : ∀ l r, r < 16 → stAcc.vgprs l r = st2.vgprs l r)
    (row k : Fin 16) :
    wmmaExtractBf16 stAcc.vgprs row.val 8 k.val = natToBf16Bits (A row k) := by
  have hrow16 : row.val < 16 := row.isLt
  have hrow32 : row.val < 32 := by omega
  let lane : Fin 32 := ⟨row.val, hrow32⟩
  have hk16 : k.val < 16 := k.isLt
  have hr_lt16 : 8 + k.val / 2 < 16 := by omega
  unfold wmmaExtractBf16
  simp only [hrow32, ↓reduceDIte]
  rw [hAcc_eq lane (8 + k.val / 2) hr_lt16]
  have hdw : st2.vgprs lane (8 + k.val / 2) =
      packBf16Pair
        (natToBf16Bits (A row ⟨2 * (k.val / 2), by omega⟩))
        (natToBf16Bits (A row ⟨2 * (k.val / 2) + 1, by omega⟩)) := by
    by_cases hk : k.val < 8
    · rw [hSt2, updVgprRange_vgprs_out _ _ (by omega : 8 + k.val / 2 < 12 ∨ 12 + 4 ≤ 8 + k.val / 2)]
      rw [hSt1, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (8 + k.val / 2) - 8 = k.val / 2 := by omega
      rw [hidx]
      have haddr : aPtr +
          ((15#32 &&& BitVec.ofNat 32 lane.val) <<< ((5#32).toNat % 32)).zeroExtend 64 +
            BitVec.ofNat 64 (4 * (k.val / 2)) =
          aPtr + BitVec.ofNat 64 (32 * row.val + 4 * (k.val / 2)) := by
        have hlane : lane.val = row.val := rfl
        rw [hlane]
        have hpart : ((15#32 &&& BitVec.ofNat 32 row.val) <<< ((5#32).toNat % 32)).zeroExtend 64 =
            BitVec.ofNat 64 (32 * row.val) := by
          simp only [bv32_shift_mod_5, bv32_mask_15]
          rw [bv32_and_mask_of_lt (by omega : row.val < 2 ^ 4) (by decide),
            bv32_shl_ofNat, bv32_zeroExtend64_ofNat _ (by omega)]
          congr 1; omega
        rw [hpart, bv64_add_ofNat_ofNat]
      rw [haddr]
      exact hA row ⟨k.val / 2, by omega⟩
    · rw [hSt2, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (8 + k.val / 2) - 12 = k.val / 2 - 4 := by omega
      rw [hidx]
      have haddr : aPtr + 16#64 +
          ((15#32 &&& BitVec.ofNat 32 lane.val) <<< ((5#32).toNat % 32)).zeroExtend 64 +
            BitVec.ofNat 64 (4 * (k.val / 2 - 4)) =
          aPtr + BitVec.ofNat 64 (32 * row.val + 4 * (k.val / 2)) := by
        have hlane : lane.val = row.val := rfl
        rw [hlane]
        have hpart : ((15#32 &&& BitVec.ofNat 32 row.val) <<< ((5#32).toNat % 32)).zeroExtend 64 =
            BitVec.ofNat 64 (32 * row.val) := by
          simp only [bv32_shift_mod_5, bv32_mask_15]
          rw [bv32_and_mask_of_lt (by omega : row.val < 2 ^ 4) (by decide),
            bv32_shl_ofNat, bv32_zeroExtend64_ofNat _ (by omega)]
          congr 1; omega
        rw [hpart]
        change aPtr + BitVec.ofNat 64 16 + BitVec.ofNat 64 (32 * row.val) +
          BitVec.ofNat 64 (4 * (k.val / 2 - 4)) = _
        rw [bv64_add_ofNat_ofNat, bv64_add_ofNat_ofNat]
        congr 2; omega
      rw [haddr]
      exact hA row ⟨k.val / 2, by omega⟩
  rw [hdw]
  by_cases hpar : k.val % 2 == 0
  · have hk2 : k.val % 2 = 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2), by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Lo_packBf16Pair]
  · simp only [Bool.not_eq_true] at hpar
    have hk2 : k.val % 2 ≠ 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2) + 1, by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Hi_packBf16Pair]

theorem wmmaExtractColTile16_of_loads
    (st2 : BvWaveState 32) (bPtr : BitVec 64) (hbmInit : BitVec 64 → BitVec 32)
    (B : Fin 16 → Fin 16 → Nat) (hB : Bf16ColTile16Rep hbmInit bPtr B)
    (st3 st4 stAcc : BvWaveState 32)
    (hSt3 : st3 = st2.updVgprRange 16 4 (fun l d =>
      hbmInit (bPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt4 : st4 = st3.updVgprRange 20 4 (fun l d =>
      hbmInit (bPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hAcc_eq : ∀ l r, r < 24 → stAcc.vgprs l r = st4.vgprs l r)
    (col k : Fin 16) :
    wmmaExtractBf16 stAcc.vgprs col.val 16 k.val = natToBf16Bits (B k col) := by
  have hcol16 : col.val < 16 := col.isLt
  have hcol32 : col.val < 32 := by omega
  let lane : Fin 32 := ⟨col.val, hcol32⟩
  have hk16 : k.val < 16 := k.isLt
  have hr_lt24 : 16 + k.val / 2 < 24 := by omega
  unfold wmmaExtractBf16
  simp only [hcol32, ↓reduceDIte]
  rw [hAcc_eq lane (16 + k.val / 2) hr_lt24]
  have hdw : st4.vgprs lane (16 + k.val / 2) =
      packBf16Pair
        (natToBf16Bits (B ⟨2 * (k.val / 2), by omega⟩ col))
        (natToBf16Bits (B ⟨2 * (k.val / 2) + 1, by omega⟩ col)) := by
    by_cases hk : k.val < 8
    · rw [hSt4, updVgprRange_vgprs_out _ _ (by omega : 16 + k.val / 2 < 20 ∨ 20 + 4 ≤ 16 + k.val / 2)]
      rw [hSt3, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (16 + k.val / 2) - 16 = k.val / 2 := by omega
      rw [hidx]
      have haddr : bPtr +
          ((15#32 &&& BitVec.ofNat 32 lane.val) <<< ((5#32).toNat % 32)).zeroExtend 64 +
            BitVec.ofNat 64 (4 * (k.val / 2)) =
          bPtr + BitVec.ofNat 64 (32 * col.val + 4 * (k.val / 2)) := by
        have hlane : lane.val = col.val := rfl
        rw [hlane]
        have hpart : ((15#32 &&& BitVec.ofNat 32 col.val) <<< ((5#32).toNat % 32)).zeroExtend 64 =
            BitVec.ofNat 64 (32 * col.val) := by
          simp only [bv32_shift_mod_5, bv32_mask_15]
          rw [bv32_and_mask_of_lt (by omega : col.val < 2 ^ 4) (by decide),
            bv32_shl_ofNat, bv32_zeroExtend64_ofNat _ (by omega)]
          congr 1; omega
        rw [hpart, bv64_add_ofNat_ofNat]
      rw [haddr]
      exact hB col ⟨k.val / 2, by omega⟩
    · rw [hSt4, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (16 + k.val / 2) - 20 = k.val / 2 - 4 := by omega
      rw [hidx]
      have haddr : bPtr + 16#64 +
          ((15#32 &&& BitVec.ofNat 32 lane.val) <<< ((5#32).toNat % 32)).zeroExtend 64 +
            BitVec.ofNat 64 (4 * (k.val / 2 - 4)) =
          bPtr + BitVec.ofNat 64 (32 * col.val + 4 * (k.val / 2)) := by
        have hlane : lane.val = col.val := rfl
        rw [hlane]
        have hpart : ((15#32 &&& BitVec.ofNat 32 col.val) <<< ((5#32).toNat % 32)).zeroExtend 64 =
            BitVec.ofNat 64 (32 * col.val) := by
          simp only [bv32_shift_mod_5, bv32_mask_15]
          rw [bv32_and_mask_of_lt (by omega : col.val < 2 ^ 4) (by decide),
            bv32_shl_ofNat, bv32_zeroExtend64_ofNat _ (by omega)]
          congr 1; omega
        rw [hpart]
        change bPtr + BitVec.ofNat 64 16 + BitVec.ofNat 64 (32 * col.val) +
          BitVec.ofNat 64 (4 * (k.val / 2 - 4)) = _
        rw [bv64_add_ofNat_ofNat, bv64_add_ofNat_ofNat]
        congr 2; omega
      rw [haddr]
      exact hB col ⟨k.val / 2, by omega⟩
  rw [hdw]
  by_cases hpar : k.val % 2 == 0
  · have hk2 : k.val % 2 = 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2), by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Lo_packBf16Pair]
  · simp only [Bool.not_eq_true] at hpar
    have hk2 : k.val % 2 ≠ 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2) + 1, by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Hi_packBf16Pair]

/-- End-to-end RDNA3 `v_wmma_f32_16x16x16_bf16` dot-product theorem over `Bf16RowTile16Rep` and
`Bf16ColTile16Rep`, reducing hardware accumulator state directly to IEEE-754 `natToF32Bits`. -/
theorem wmmaDot_of_bf16Tiles [HwFp]
    (st0 : BvWaveState 32) (aPtr bPtr : BitVec 64) (hbmInit : BitVec 64 → BitVec 32)
    (A B : Fin 16 → Fin 16 → Nat)
    (hA_val : ∀ r k : Fin 16, A r k < 256)
    (hB_val : ∀ k c : Fin 16, B k c < 256)
    (hAcc : ∀ r c : Fin 16, (List.finRange 16).foldl (fun s k => s + A r k * B k c) 0 < 2 ^ 24)
    (hA : Bf16RowTile16Rep hbmInit aPtr A)
    (hB : Bf16ColTile16Rep hbmInit bPtr B)
    (st1 st2 st3 st4 stAcc : BvWaveState 32)
    (hSt1 : st1 = st0.updVgprRange 8 4 (fun l d =>
      hbmInit (aPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt2 : st2 = st1.updVgprRange 12 4 (fun l d =>
      hbmInit (aPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt3 : st3 = st2.updVgprRange 16 4 (fun l d =>
      hbmInit (bPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt4 : st4 = st3.updVgprRange 20 4 (fun l d =>
      hbmInit (bPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hAcc_vgprs : stAcc =
      (((((((st4.updVgpr 24 fun _ => 0#32).updVgpr 25 fun _ => 0#32).updVgpr
        26 fun _ => 0#32).updVgpr 27 fun _ => 0#32).updVgpr 28 fun _ => 0#32).updVgpr
        29 fun _ => 0#32).updVgpr 30 fun _ => 0#32).updVgpr 31 fun _ => 0#32)
    (row col : Fin 16) (rowVal colVal : Nat) (hr : rowVal = row.val) (hc : colVal = col.val)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    HwFp.wmmaDot
      (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs rowVal 8 k.val)
      (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs colVal 16 k.val) 0#32 =
      natToF32Bits ((List.finRange 16).foldl (fun s k => s + A row k * B k col) 0) := by
  subst hr hc
  have hzero : (0#32 : BitVec 32) = natToF32Bits 0 := by decide
  have haFun : (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs row.val 8 k.val) =
      fun k => natToBf16Bits (A row k) := by
    funext k
    exact wmmaExtractRowTile16_of_loads st0 aPtr hbmInit A hA st1 st2 stAcc hSt1 hSt2
      (fun l r hlt => by
        rw [hAcc_vgprs]
        repeat rw [updVgpr_vgprs_ne _ _ (by omega)]
        rw [hSt4, updVgprRange_vgprs_out _ _ (by omega : r < 20 ∨ 20 + 4 ≤ r)]
        rw [hSt3, updVgprRange_vgprs_out _ _ (by omega : r < 16 ∨ 16 + 4 ≤ r)])
      row k
  have hbFun : (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs col.val 16 k.val) =
      fun k => natToBf16Bits (B k col) := by
    funext k
    exact wmmaExtractColTile16_of_loads st2 bPtr hbmInit B hB st3 st4 stAcc hSt3 hSt4
      (fun l r hlt => by
        rw [hAcc_vgprs]
        repeat rw [updVgpr_vgprs_ne _ _ (by omega)])
      col k
  rw [haFun, hbFun, hzero]
  simpa [Nat.zero_add] using hW (A row) (fun k => B k col) 0
    (hA_val row) (fun k => hB_val k col) (by simpa [Nat.zero_add] using hAcc row col)

/-- General RDNA3 `v_wmma_f32_16x16x16_bf16` dot-product accumulation lemma starting from an arbitrary
non-negative integer FP32 accumulator `natToF32Bits c0` and register-resident BF16 operand tiles. -/
theorem wmmaDot_of_loadedRegs [HwFp]
    (vgprs : Fin 32 → Nat → BitVec 32) (baseA baseB : Nat)
    (A B : Fin 16 → Fin 16 → Nat) (c0 : Nat)
    (hA_val : ∀ r k : Fin 16, A r k < 256)
    (hB_val : ∀ k c : Fin 16, B k c < 256)
    (hA_reg : ∀ (r : Fin 16) (p : Fin 8),
      vgprs ⟨r.val, by omega⟩ (baseA + p.val) =
        packBf16Pair
          (natToBf16Bits (A r ⟨2 * p.val, by omega⟩))
          (natToBf16Bits (A r ⟨2 * p.val + 1, by omega⟩)))
    (hB_reg : ∀ (c : Fin 16) (p : Fin 8),
      vgprs ⟨c.val, by omega⟩ (baseB + p.val) =
        packBf16Pair
          (natToBf16Bits (B ⟨2 * p.val, by omega⟩ c))
          (natToBf16Bits (B ⟨2 * p.val + 1, by omega⟩ c)))
    (row col : Fin 16)
    (hAcc : c0 + (List.finRange 16).foldl (fun s k => s + A row k * B k col) 0 < 2 ^ 24)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    HwFp.wmmaDot
      (fun k : Fin 16 => wmmaExtractBf16 vgprs row.val baseA k.val)
      (fun k : Fin 16 => wmmaExtractBf16 vgprs col.val baseB k.val) (natToF32Bits c0) =
      natToF32Bits (c0 + (List.finRange 16).foldl (fun s k => s + A row k * B k col) 0) := by
  have hrow32 : row.val < 32 := by omega
  have hcol32 : col.val < 32 := by omega
  have haFun : (fun k : Fin 16 => wmmaExtractBf16 vgprs row.val baseA k.val) =
      fun k => natToBf16Bits (A row k) := by
    funext k
    have hk16 := k.isLt
    unfold wmmaExtractBf16
    simp only [hrow32, ↓reduceDIte]
    rw [hA_reg row ⟨k.val / 2, by omega⟩]
    by_cases hpar : k.val % 2 == 0
    · have hk2 : k.val % 2 = 0 := by simpa using hpar
      have hkeq : (⟨2 * (k.val / 2), by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
      rw [hkeq]
      simp [hpar, unpackBf16Lo_packBf16Pair]
    · simp only [Bool.not_eq_true] at hpar
      have hk2 : k.val % 2 ≠ 0 := by simpa using hpar
      have hkeq : (⟨2 * (k.val / 2) + 1, by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
      rw [hkeq]
      simp [hpar, unpackBf16Hi_packBf16Pair]
  have hbFun : (fun k : Fin 16 => wmmaExtractBf16 vgprs col.val baseB k.val) =
      fun k => natToBf16Bits (B k col) := by
    funext k
    have hk16 := k.isLt
    unfold wmmaExtractBf16
    simp only [hcol32, ↓reduceDIte]
    rw [hB_reg col ⟨k.val / 2, by omega⟩]
    by_cases hpar : k.val % 2 == 0
    · have hk2 : k.val % 2 = 0 := by simpa using hpar
      have hkeq : (⟨2 * (k.val / 2), by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
      rw [hkeq]
      simp [hpar, unpackBf16Lo_packBf16Pair]
    · simp only [Bool.not_eq_true] at hpar
      have hk2 : k.val % 2 ≠ 0 := by simpa using hpar
      have hkeq : (⟨2 * (k.val / 2) + 1, by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
      rw [hkeq]
      simp [hpar, unpackBf16Hi_packBf16Pair]
  rw [haFun, hbFun]
  exact hW (A row) (fun k => B k col) c0 (hA_val row) (fun k => hB_val k col) hAcc

end OpLean.Lang

public meta section

open Lean Meta Elab Tactic
open Lean.Parser.Tactic

/-- `roof_mem_frame [facts]`:
Discharges outside-region memory frame goals (`MemFrameOn ...`, `NatMemFrameOn ...`, or
`∀ a, ... → bvWriteLanes ... a = ...` / `writeLanes ... a = ...`) by peeling nested multi-lane
memory writes using `bvWriteLanes_outside` / `writeLanes_outside` and discharging each layer's
disjointness via `[facts]` + `roof_bv_word` + `omega`. -/
syntax (name := roofMemFrame) "roof_mem_frame"
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? : tactic

/-- `roof_mem_peel [facts]`:
Peels nested `bvWriteLanes` / `writeLanes` writes on the LHS of an equality goal: skips outer
non-aliasing layers via `*_outside` when disjointness closes automatically using `[facts]`, and
applies `*_eq_of_inj` at the matching layer. -/
syntax (name := roofMemPeel) "roof_mem_peel"
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? : tactic

macro_rules
  | `(tactic| roof_mem_frame) => `(tactic| roof_mem_frame [])
  | `(tactic| roof_mem_peel) => `(tactic| roof_mem_peel [])

elab_rules : tactic
  | `(tactic| roof_mem_frame [$args,*]) => withMainContext do
    let tgt ← instantiateMVars (← getMainTarget)
    if tgt.cleanupAnnotations.isAppOf ``OpLean.Lang.MemFrameOn ||
       tgt.cleanupAnnotations.isAppOf ``OpLean.Lang.NatMemFrameOn then
      evalTactic (← `(tactic| intro a ha))
    else if tgt.cleanupAnnotations.isForall then
      try
        evalTactic (← `(tactic| intros))
      catch _ => pure ()
    let mut extraSide : List MVarId := []
    for _ in [:64] do
      let cur? ← getGoals
      if cur?.isEmpty then break
      let g := cur?.head!
      let gTgt ← g.withContext <| instantiateMVars (← g.getType)
      let some (_, lhs, _) := gTgt.cleanupAnnotations.eq? | break
      let lFn := lhs.consumeMData.getAppFn
      let isBv := lFn.isConstOf ``OpLean.Lang.bvWriteLanes
      let isNat := lFn.isConstOf ``OpLean.Lang.writeLanes
      unless isBv || isNat do break
      let saved ← saveState
      setGoals [g]
      try
        if isBv then
          evalTactic (← `(tactic| refine Eq.trans (OpLean.Lang.bvWriteLanes_outside _ _ _ ?_) ?_))
        else
          evalTactic (← `(tactic| refine Eq.trans (OpLean.Lang.writeLanes_outside _ _ _ ?_) ?_))
        let goals ← getUnsolvedGoals
        let (sideOpt, mainOpt) :=
          if goals.length == 1 then (some goals[0]!, none)
          else if goals.length ≥ 2 then (some goals[0]!, some goals[1]!)
          else (none, none)
        if let some gSide := sideOpt then
          setGoals [gSide]
          let sideClosed ← try
            try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) (disch := (first | omega | decide)) only [ne_eq, not_false_eq_true, implies_true, forall_const, $args,*]))
            catch _ => pure ()
            if !(← getUnsolvedGoals).isEmpty then
              try evalTactic (← `(tactic| assumption))
              catch _ => pure ()
            pure ((← getUnsolvedGoals).isEmpty)
          catch _ =>
            pure false
          if !sideClosed then
            let lId := mkIdent `l
            let heqId := mkIdent `heq
            try
              evalTactic (← `(tactic| intro $lId:ident $heqId:ident))
              try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) (disch := (first | omega | decide)) only [$args,*] at $heqId:ident))
              catch _ => pure ()
              try evalTactic (← `(tactic| first | contradiction | omega))
              catch _ => pure ()
              if !(← getUnsolvedGoals).isEmpty then
                try evalTactic (← `(tactic| roof_bv_word [$args,*] at $heqId:ident))
                catch _ => pure ()
                if !(← getUnsolvedGoals).isEmpty then
                  evalTactic (← `(tactic| first | contradiction | omega))
            catch _ => pure ()
          extraSide := extraSide ++ (← getUnsolvedGoals)
        match mainOpt with
        | some gMain => setGoals (gMain :: cur?.tail!)
        | none =>
          setGoals cur?.tail!
          break
      catch _ =>
        saved.restore
        setGoals cur?
        break
    let cur? ← getGoals
    if !cur?.isEmpty then
      try
        evalTactic (← `(tactic| first | rfl | assumption | (simp (disch := (first | omega | decide)) only [↓reduceIte, ite_true, ite_false, $args,*])))
      catch _ => pure ()
    let remMain ← getUnsolvedGoals
    setGoals (remMain ++ extraSide)

elab_rules : tactic
  | `(tactic| roof_mem_peel [$args,*]) => withMainContext do
    let mut extraSide : List MVarId := []
    for _ in [:64] do
      let cur? ← getGoals
      if cur?.isEmpty then break
      let g := cur?.head!
      let gTgt ← g.withContext <| instantiateMVars (← g.getType)
      let some (_, lhs, _) := gTgt.cleanupAnnotations.eq? | break
      let lFn := lhs.consumeMData.getAppFn
      let isBv := lFn.isConstOf ``OpLean.Lang.bvWriteLanes
      let isNat := lFn.isConstOf ``OpLean.Lang.writeLanes
      unless isBv || isNat do break
      let saved ← saveState
      setGoals [g]
      let peeledOutside ← try
        if isBv then
          evalTactic (← `(tactic| refine Eq.trans (OpLean.Lang.bvWriteLanes_outside _ _ _ ?_) ?_))
        else
          evalTactic (← `(tactic| refine Eq.trans (OpLean.Lang.writeLanes_outside _ _ _ ?_) ?_))
        let goals ← getUnsolvedGoals
        let (sideOpt, mainOpt) :=
          if goals.length == 1 then (some goals[0]!, none)
          else if goals.length ≥ 2 then (some goals[0]!, some goals[1]!)
          else (none, none)
        let mut sideOk := true
        if let some gSide := sideOpt then
          setGoals [gSide]
          let lId := mkIdent `l
          evalTactic (← `(tactic| intro $lId:ident))
          if !(← getUnsolvedGoals).isEmpty then
            try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) (disch := (first | omega | decide)) only [ne_eq, not_false_eq_true, implies_true, forall_const, $args,*]))
            catch _ => pure ()
          if !(← getUnsolvedGoals).isEmpty then
            try evalTactic (← `(tactic| roof_bv_word [$args,*]))
            catch _ => pure ()
          if !(← getUnsolvedGoals).isEmpty then
            evalTactic (← `(tactic| first | assumption | omega))
          sideOk := (← getUnsolvedGoals).isEmpty
        if sideOk then
          match mainOpt with
          | some gMain => setGoals (gMain :: cur?.tail!)
          | none => setGoals cur?.tail!
          pure true
        else
          saved.restore
          setGoals cur?
          pure false
      catch _ =>
        saved.restore
        setGoals cur?
        pure false
      if !peeledOutside then
        let savedInj ← saveState
        setGoals [g]
        try
          let usedEqTrans ← try
            if isBv then
              evalTactic (← `(tactic| refine Eq.trans (OpLean.Lang.bvWriteLanes_eq_of_inj _ _ _ ?_ _) ?_))
            else
              evalTactic (← `(tactic| refine Eq.trans (OpLean.Lang.writeLanes_eq_of_inj _ _ _ ?_ _) ?_))
            pure true
          catch _ =>
            if isBv then
              evalTactic (← `(tactic| rw [OpLean.Lang.bvWriteLanes_eq_of_inj]))
            else
              evalTactic (← `(tactic| rw [OpLean.Lang.writeLanes_eq_of_inj]))
            pure false
          let goals ← getUnsolvedGoals
          let (mainOpt, sideOpt) :=
            if usedEqTrans then
              if goals.length == 1 then (none, some goals[0]!)
              else if goals.length ≥ 2 then (some goals[1]!, some goals[0]!)
              else (none, none)
            else
              if goals.length == 1 then (none, some goals[0]!)
              else if goals.length ≥ 2 then (some goals[0]!, some goals[1]!)
              else (none, none)
          if let some gSide := sideOpt then
            setGoals [gSide]
            let l1Id := mkIdent `l₁
            let l2Id := mkIdent `l₂
            let heqId := mkIdent `heq
            try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) (disch := (first | omega | decide)) only [ne_eq, not_false_eq_true, implies_true, forall_const, $args,*]))
            catch _ => pure ()
            if !(← getUnsolvedGoals).isEmpty then
              let sBeforeIntro ← saveState
              try
                evalTactic (← `(tactic| intro $l1Id:ident $l2Id:ident $heqId:ident))
                try evalTactic (← `(tactic| simp (config := { failIfUnchanged := false }) (disch := (first | omega | decide)) only [ne_eq, not_false_eq_true, implies_true, forall_const, $args,*] at $heqId:ident))
                catch _ => pure ()
                try evalTactic (← `(tactic| roof_bv_word [$args,*] at $heqId:ident))
                catch _ => pure ()
                if !(← getUnsolvedGoals).isEmpty then
                  evalTactic (← `(tactic| (apply Fin.ext; omega)))
              catch _ =>
                sBeforeIntro.restore
                setGoals [gSide]
            extraSide := extraSide ++ (← getUnsolvedGoals)
          match mainOpt with
          | some gMain => setGoals (gMain :: cur?.tail!)
          | none => setGoals cur?.tail!
          break
        catch _ =>
          savedInj.restore
          setGoals cur?
          break
    let cur? ← getGoals
    if !cur?.isEmpty then
      try
        evalTactic (← `(tactic| first | rfl | assumption | (simp (disch := (first | omega | decide)) only [↓reduceIte, ite_true, ite_false, $args,*])))
      catch _ => pure ()
    let remMain ← getUnsolvedGoals
    setGoals (remMain ++ extraSide)

-- Regression self-checks exercising `roof_mem_frame` and `roof_mem_peel`
example (m₀ : BitVec 64 → BitVec 32) (v₁ v₂ : Fin 32 → BitVec 32) (a : BitVec 64)
    (ha₁ : ∀ l : Fin 32, BitVec.ofNat 64 (4 * l.val) ≠ a)
    (ha₂ : ∀ l : Fin 32, BitVec.ofNat 64 (128 + 4 * l.val) ≠ a) :
    OpLean.Lang.bvWriteLanes
      (OpLean.Lang.bvWriteLanes m₀ (fun l => BitVec.ofNat 64 (4 * l.val)) v₁)
      (fun l => BitVec.ofNat 64 (128 + 4 * l.val)) v₂ a = m₀ a := by
  roof_mem_frame

example (m₀ : BitVec 64 → BitVec 32) (v₁ v₂ : Fin 32 → BitVec 32) (p a : BitVec 64)
    (ha₁ : ∀ l : Fin 32, a ≠ p + BitVec.ofNat 64 (4 * l.val))
    (ha₂ : ∀ l : Fin 32, a ≠ p + BitVec.ofNat 64 (128 + 4 * l.val)) :
    OpLean.Lang.bvWriteLanes
      (OpLean.Lang.bvWriteLanes m₀ (fun l => p + BitVec.ofNat 64 (4 * l.val)) v₁)
      (fun l => p + BitVec.ofNat 64 (128 + 4 * l.val)) v₂ a = m₀ a := by
  have h1 : ∀ l : Fin 32, p + BitVec.ofNat 64 (4 * l.val) = a → False :=
    fun l h => ha₁ l h.symm
  have h2 : ∀ l : Fin 32, p + BitVec.ofNat 64 (128 + 4 * l.val) = a → False :=
    fun l h => ha₂ l h.symm
  roof_mem_frame [h1, h2]

example (m₀ : Nat → Nat) (v₁ v₂ : Fin 32 → Nat) (k : Fin 32) :
    OpLean.Lang.writeLanes
      (OpLean.Lang.writeLanes m₀ (fun l => l.val) v₁)
      (fun l => 32 + l.val) v₂ k.val = v₁ k := by
  have hk := k.isLt
  roof_mem_peel

end
