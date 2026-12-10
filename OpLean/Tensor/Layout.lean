/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BitVecMachineSem

/-!
# Tensor model and layout algebra (`OpLean.Tensor.Layout`)

The memory model of the machine semantics is a byte-addressed HBM of 32-bit words
(`BitVec 64 → BitVec 32`; the kernels only access dword-aligned addresses). This file gives the
tensor vocabulary on top of it:

* **Shapes and strides** (§1): `linIndex`, `InShape`, row-major strides with the bijection
  `InShape idx shape ↔ linIndex idx < shape.prod` (`linIndex_rowMajor_lt`, `_inj`, `_surj`), and
  general strided views `View` (base, dtype, shape, strides, offset).
* **Element types** (§2): `f32` (one element per dword) and `bf16x2` (bf16 elements packed in
  pairs, element `2p` in bits `[15:0]` and `2p+1` in bits `[31:16]` of dword `p`; the layout read by
  the WMMA GEMMs), with element reads `readF32` / `readBf16`.
* **Matrix views** (§3): `MatView` (base pointer, rows, cols, leading dimension), the encoding
  predicates `HoldsF32` / `HoldsBf16` ("the HBM holds tensor `T` in view `v`"), the footprints
  `footF32` / `footBf16`, address injectivity, the packed-pair characterisation of `HoldsBf16`,
  byte-range containment and disjointness, and **reshape** of contiguous views.
* **Tiling** (§4): partition of `[0, g·T)` and of `[0, gy·TM) × [0, gx·TN)` into workgroup tiles
  with coverage and disjointness, and the **non-divisible** (ceil-div, masked) partition of `[0, n)`.

What the current verified kernels support (see `OpLean.Tensor.GemmTensor` /
`OpLean.Tensor.LaneTensor`):
* the 11 hoisted WMMA GEMMs: `M = 128·gy`, `N = 128·gx` (multiples of 128, enforced by the grid);
  `K = 16·Kt` with `Kt = 2·k + 2` (`K ≡ 0 mod 32`, ten kernels) or `Kt = 2·k + 1`
  (`K ≡ 16 mod 32`, `gemm128Ablation2x4Hoisted1Deep`), where `k = u32s 2`; `A` is `bf16x2`
  row-major with leading dimension `lda = u32s 0`, `B` is given transposed (`Bᵀ`, `bf16x2`,
  row-major, the same leading dimension), `C` is `f32` row-major with leading dimension
  `u32s 1 ≥ N`. Non-multiple `M`/`N` are not supported (no masking in these kernels).
* the lane-window kernels: a 1-D (or row-major 2-D) `f32`/`u32` tensor of `g·T` elements,
  `T ∈ {32, 64, 128, 256}` per workgroup; the three `tail*` kernels support an **arbitrary**
  length `n` (`u32s 0`) on any grid with `32·g ≥ n` (masked last tile, §4.3).
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang

/-- The HBM: byte address ↦ 32-bit word. -/
abbrev HBM := BitVec 64 → BitVec 32

-- ===========================================================================
-- 1. Shapes, strides, strided views
-- ===========================================================================

/-- Linear (element) index of a multi-index under the given strides. -/
def linIndex : List Nat → List Nat → Nat
  | i :: is, s :: ss => i * s + linIndex is ss
  | _, _ => 0

/-- `idx` is a valid multi-index of `shape`. -/
def InShape : List Nat → List Nat → Prop
  | [], [] => True
  | i :: is, d :: ds => i < d ∧ InShape is ds
  | _, _ => False

/-- Row-major (C-order) strides of a shape. -/
def rowMajorStrides : List Nat → List Nat
  | [] => []
  | _ :: ds => ds.prod :: rowMajorStrides ds

theorem linIndex_rowMajor_lt : ∀ (shape idx : List Nat), InShape idx shape →
    linIndex idx (rowMajorStrides shape) < shape.prod
  | [], [], _ => by simp [linIndex]
  | d :: ds, i :: is, ⟨hi, hrest⟩ => by
      have ih := linIndex_rowMajor_lt ds is hrest
      simp only [rowMajorStrides, linIndex, List.prod_cons]
      have : (i + 1) * ds.prod ≤ d * ds.prod := Nat.mul_le_mul_right _ hi
      rw [Nat.succ_mul] at this
      omega
  | [], _ :: _, h => absurd h (by simp [InShape])
  | _ :: _, [], h => absurd h (by simp [InShape])

/-- Uniqueness of quotient/remainder decompositions. -/
theorem divmod_unique {P q₁ r₁ q₂ r₂ : Nat} (h₁ : r₁ < P) (h₂ : r₂ < P)
    (h : q₁ * P + r₁ = q₂ * P + r₂) : q₁ = q₂ ∧ r₁ = r₂ := by
  have hP : 0 < P := Nat.lt_of_le_of_lt (Nat.zero_le _) h₁
  have e1 : (r₁ + q₁ * P) / P = q₁ := by
    rw [Nat.add_mul_div_right _ _ hP, Nat.div_eq_of_lt h₁, Nat.zero_add]
  have e2 : (r₂ + q₂ * P) / P = q₂ := by
    rw [Nat.add_mul_div_right _ _ hP, Nat.div_eq_of_lt h₂, Nat.zero_add]
  have hq : q₁ = q₂ := by rw [← e1, ← e2, Nat.add_comm r₁, Nat.add_comm r₂, h]
  subst hq
  exact ⟨rfl, by omega⟩

theorem ofNat_add_inj64 (b : BitVec 64) {x y : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64)
    (h : b + BitVec.ofNat 64 x = b + BitVec.ofNat 64 y) : x = y := by
  rw [BitVec.add_right_inj] at h
  have := congrArg BitVec.toNat h
  simp only [BitVec.toNat_ofNat] at this
  rwa [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] at this

theorem linIndex_rowMajor_inj : ∀ (shape idx₁ idx₂ : List Nat), InShape idx₁ shape →
    InShape idx₂ shape →
    linIndex idx₁ (rowMajorStrides shape) = linIndex idx₂ (rowMajorStrides shape) → idx₁ = idx₂
  | [], [], [], _, _, _ => rfl
  | d :: ds, i₁ :: is₁, i₂ :: is₂, ⟨_, h₁⟩, ⟨_, h₂⟩, h => by
      simp only [rowMajorStrides, linIndex] at h
      obtain ⟨hi, hr⟩ := divmod_unique (linIndex_rowMajor_lt ds is₁ h₁)
        (linIndex_rowMajor_lt ds is₂ h₂) h
      rw [hi, linIndex_rowMajor_inj ds is₁ is₂ h₁ h₂ hr]
  | [], _ :: _, _, h, _, _ => absurd h (by simp [InShape])
  | [], [], _ :: _, _, h, _ => absurd h (by simp [InShape])
  | _ :: _, [], _, h, _, _ => absurd h (by simp [InShape])
  | _ :: _, _ :: _, [], _, h, _ => absurd h (by simp [InShape])

theorem linIndex_rowMajor_surj : ∀ (shape : List Nat) (n : Nat), n < shape.prod →
    ∃ idx, InShape idx shape ∧ linIndex idx (rowMajorStrides shape) = n
  | [], n, h => ⟨[], trivial, by simp at h; simp [linIndex]; omega⟩
  | d :: ds, n, h => by
      simp only [List.prod_cons] at h
      have hP : 0 < ds.prod := Nat.pos_of_ne_zero (by rintro h0; rw [h0] at h; simp at h)
      obtain ⟨is, his, hl⟩ := linIndex_rowMajor_surj ds (n % ds.prod) (Nat.mod_lt _ hP)
      refine ⟨n / ds.prod :: is, ⟨?_, his⟩, ?_⟩
      · exact (Nat.div_lt_iff_lt_mul hP).2 h
      · simp only [rowMajorStrides, linIndex, hl]
        exact Nat.div_add_mod' n ds.prod

/-- Element types stored in HBM. `bf16x2`: bf16 elements packed two per dword (element `2p` in
bits `[15:0]`, element `2p + 1` in bits `[31:16]` of dword `p`). -/
inductive DType where
  | f32
  | bf16x2
  deriving DecidableEq, Repr

/-- Bytes per element. -/
def DType.bytes : DType → Nat
  | .f32 => 4
  | .bf16x2 => 2

/-- A general strided tensor view: base byte pointer, element type, shape, strides and offset
(both in elements). -/
structure View where
  base : BitVec 64
  dtype : DType
  shape : List Nat
  strides : List Nat
  offset : Nat

/-- Linear element index of `idx` in view `v`. -/
def View.elemIndex (v : View) (idx : List Nat) : Nat := v.offset + linIndex idx v.strides

/-- Byte address of the dword holding element `idx` (for `bf16x2`, the dword of its pair). -/
def View.dwordAddr (v : View) (idx : List Nat) : BitVec 64 :=
  match v.dtype with
  | .f32 => v.base + BitVec.ofNat 64 (4 * v.elemIndex idx)
  | .bf16x2 => v.base + BitVec.ofNat 64 (2 * (2 * (v.elemIndex idx / 2)))

/-- The view is contiguous row-major. -/
def View.IsRowMajor (v : View) : Prop := v.strides = rowMajorStrides v.shape

/-- Footprint (set of dword addresses) of a view. -/
def View.foot (v : View) (a : BitVec 64) : Prop := ∃ idx, InShape idx v.shape ∧ v.dwordAddr idx = a

/-- Element `idx` of an `f32` view. -/
def View.readF32 (h : HBM) (v : View) (idx : List Nat) : BitVec 32 := h (v.dwordAddr idx)

/-- Element `idx` of a `bf16x2` view. -/
def View.readBf16 (h : HBM) (v : View) (idx : List Nat) : BitVec 16 :=
  let w := h (v.dwordAddr idx)
  if v.elemIndex idx % 2 = 0 then unpackBf16Lo w else unpackBf16Hi w

/-- A contiguous row-major `f32` view never aliases itself: distinct in-shape indices have distinct
addresses (no wrap-around). -/
theorem View.dwordAddr_inj_f32 (v : View) (hd : v.dtype = .f32) (hrm : v.IsRowMajor)
    (hB : 4 * (v.offset + v.shape.prod) < 2 ^ 64) {idx₁ idx₂ : List Nat}
    (h₁ : InShape idx₁ v.shape) (h₂ : InShape idx₂ v.shape)
    (h : v.dwordAddr idx₁ = v.dwordAddr idx₂) : idx₁ = idx₂ := by
  simp only [View.dwordAddr, hd, View.elemIndex] at h
  have l₁ := linIndex_rowMajor_lt _ _ h₁
  have l₂ := linIndex_rowMajor_lt _ _ h₂
  rw [hrm] at h
  have := congrArg BitVec.toNat h
  have hb := v.base.isLt
  simp only [BitVec.toNat_add, BitVec.toNat_ofNat] at this
  have e₁ : 4 * (v.offset + linIndex idx₁ (rowMajorStrides v.shape)) % 2 ^ 64 =
      4 * (v.offset + linIndex idx₁ (rowMajorStrides v.shape)) := Nat.mod_eq_of_lt (by omega)
  have e₂ : 4 * (v.offset + linIndex idx₂ (rowMajorStrides v.shape)) % 2 ^ 64 =
      4 * (v.offset + linIndex idx₂ (rowMajorStrides v.shape)) := Nat.mod_eq_of_lt (by omega)
  rw [e₁, e₂] at this
  exact linIndex_rowMajor_inj _ _ _ h₁ h₂ (by omega)

-- ===========================================================================
-- 2. bf16 pair packing
-- ===========================================================================

theorem packBf16Pair_unpack (w : BitVec 32) :
    packBf16Pair (unpackBf16Lo w) (unpackBf16Hi w) = w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases h16 : i < 16
  · simp [packBf16Pair, unpackBf16Lo, unpackBf16Hi, h16, hi]
  · have h' : i - 16 < 16 := by omega
    simp [packBf16Pair, unpackBf16Lo, unpackBf16Hi, h16, hi, h']
    rw [show 16 + (i - 16) = i by omega]
    exact BitVec.getLsbD_eq_getElem hi

-- ===========================================================================
-- 3. Matrix views
-- ===========================================================================

/-- A row-major matrix view: base byte pointer, logical `rows × cols`, leading dimension `ld`
(in elements; row `i` starts at element `i · ld`). -/
structure MatView where
  base : BitVec 64
  rows : Nat
  cols : Nat
  ld : Nat

namespace MatView

/-- The matrix view as a general strided view of the given element type. -/
def toView (v : MatView) (dt : DType) : View := ⟨v.base, dt, [v.rows, v.cols], [v.ld, 1], 0⟩

/-- Byte address of `f32` element `(i, j)`. -/
def addrF32 (v : MatView) (i j : Nat) : BitVec 64 := v.base + BitVec.ofNat 64 (4 * (i * v.ld + j))

/-- Byte address of the dword holding the `bf16` pair `(i, 2p), (i, 2p + 1)`. -/
def pairAddr (v : MatView) (i p : Nat) : BitVec 64 :=
  v.base + BitVec.ofNat 64 (2 * (i * v.ld + 2 * p))

theorem toView_dwordAddr_f32 (v : MatView) (i j : Nat) :
    (v.toView .f32).dwordAddr [i, j] = v.addrF32 i j := by
  simp [toView, View.dwordAddr, View.elemIndex, linIndex, addrF32]

theorem toView_dwordAddr_bf16 (v : MatView) (hev : v.ld % 2 = 0) (i j : Nat) :
    (v.toView .bf16x2).dwordAddr [i, j] = v.pairAddr i (j / 2) := by
  simp only [toView, View.dwordAddr, View.elemIndex, linIndex, pairAddr, Nat.mul_one,
    Nat.add_zero, Nat.zero_add]
  congr 3
  obtain ⟨q, hq⟩ : ∃ q, v.ld = 2 * q := ⟨v.ld / 2, by omega⟩
  rw [hq, show i * (2 * q) = 2 * (i * q) by rw [Nat.mul_left_comm]]
  omega

end MatView

/-- `f32` element `(i, j)` of view `v`. -/
def readF32 (h : HBM) (v : MatView) (i j : Nat) : BitVec 32 := h (v.addrF32 i j)

/-- `bf16` element `(i, j)` of a `bf16x2` view `v`. -/
def readBf16 (h : HBM) (v : MatView) (i j : Nat) : BitVec 16 :=
  let w := h (v.pairAddr i (j / 2))
  if j % 2 = 0 then unpackBf16Lo w else unpackBf16Hi w

theorem readF32_eq_view (h : HBM) (v : MatView) (i j : Nat) :
    readF32 h v i j = (v.toView .f32).readF32 h [i, j] := by
  simp [readF32, View.readF32, MatView.toView_dwordAddr_f32]

theorem readBf16_eq_view (h : HBM) (v : MatView) (hev : v.ld % 2 = 0) (i j : Nat) :
    readBf16 h v i j = (v.toView .bf16x2).readBf16 h [i, j] := by
  simp only [readBf16, View.readBf16, MatView.toView_dwordAddr_bf16 v hev]
  have : (v.toView .bf16x2).elemIndex [i, j] % 2 = j % 2 := by
    simp only [MatView.toView, View.elemIndex, linIndex, Nat.mul_one, Nat.add_zero, Nat.zero_add]
    obtain ⟨q, hq⟩ : ∃ q, v.ld = 2 * q := ⟨v.ld / 2, by omega⟩
    rw [hq, show i * (2 * q) = 2 * (i * q) by rw [Nat.mul_left_comm]]
    omega
  rw [this]

/-- **Encoding**: the HBM `h` holds the `f32` matrix `T` in view `v`. -/
def HoldsF32 (h : HBM) (v : MatView) (T : Nat → Nat → BitVec 32) : Prop :=
  ∀ i j, i < v.rows → j < v.cols → readF32 h v i j = T i j

/-- **Encoding**: the HBM `h` holds the `bf16` matrix `T` in the `bf16x2` view `v`. -/
def HoldsBf16 (h : HBM) (v : MatView) (T : Nat → Nat → BitVec 16) : Prop :=
  ∀ i j, i < v.rows → j < v.cols → readBf16 h v i j = T i j

/-- Footprint of an `f32` view. -/
def footF32 (v : MatView) (a : BitVec 64) : Prop :=
  ∃ i j, i < v.rows ∧ j < v.cols ∧ v.addrF32 i j = a

/-- Footprint of a `bf16x2` view (`cols` even). -/
def footBf16 (v : MatView) (a : BitVec 64) : Prop :=
  ∃ i p, i < v.rows ∧ 2 * p < v.cols ∧ v.pairAddr i p = a

/-- `HoldsBf16` is exactly the packed-pair layout read by the GEMMs (`GemmGridInputs.hA/hB`). -/
theorem holdsBf16_iff_pairs (h : HBM) (v : MatView) (T : Nat → Nat → BitVec 16)
    (hev : v.cols % 2 = 0) :
    HoldsBf16 h v T ↔ ∀ i p, i < v.rows → 2 * p < v.cols →
      h (v.pairAddr i p) = packBf16Pair (T i (2 * p)) (T i (2 * p + 1)) := by
  constructor
  · intro hH i p hi hp
    have h0 := hH i (2 * p) hi hp
    have h1 := hH i (2 * p + 1) hi (by omega)
    simp only [readBf16] at h0 h1
    have e0 : 2 * p / 2 = p := by omega
    have e1 : (2 * p + 1) / 2 = p := by omega
    have m0 : 2 * p % 2 = 0 := by omega
    have m1 : ¬ ((2 * p + 1) % 2 = 0) := by omega
    simp only [e0, m0, ↓reduceIte] at h0
    simp only [e1, m1, ↓reduceIte] at h1
    rw [← h0, ← h1, packBf16Pair_unpack]
  · intro hP i j hi hj
    simp only [readBf16]
    by_cases hm : j % 2 = 0
    · simp only [hm, ↓reduceIte]
      rw [hP i (j / 2) hi (by omega), unpackBf16Lo_packBf16Pair]
      congr 1; omega
    · simp only [hm, ↓reduceIte]
      rw [hP i (j / 2) hi (by omega), unpackBf16Hi_packBf16Pair]
      congr 1; omega

/-- Locality: `HoldsF32` only depends on the HBM on the footprint. -/
theorem holdsF32_congr {h h' : HBM} {v : MatView} {T : Nat → Nat → BitVec 32}
    (hag : ∀ a, footF32 v a → h a = h' a) (hH : HoldsF32 h v T) : HoldsF32 h' v T :=
  fun i j hi hj => (hag _ ⟨i, j, hi, hj, rfl⟩).symm.trans (hH i j hi hj)

theorem holdsBf16_congr {h h' : HBM} {v : MatView} {T : Nat → Nat → BitVec 16}
    (hag : ∀ a, footBf16 v a → h a = h' a) (hH : HoldsBf16 h v T) : HoldsBf16 h' v T := by
  intro i j hi hj
  have := hH i j hi hj
  simp only [readBf16] at this ⊢
  rwa [← hag _ ⟨i, j / 2, hi, by omega, rfl⟩]

/-- The value a view holds is unique on its index range. -/
theorem holdsF32_unique {h : HBM} {v : MatView} {T T' : Nat → Nat → BitVec 32}
    (hT : HoldsF32 h v T) (hT' : HoldsF32 h v T') : ∀ i j, i < v.rows → j < v.cols → T i j = T' i j :=
  fun i j hi hj => (hT i j hi hj).symm.trans (hT' i j hi hj)

/-- Address injectivity of an `f32` view (`cols ≤ ld`, no wrap-around). -/
theorem addrF32_inj {v : MatView} (hld : v.cols ≤ v.ld) (hB : 4 * (v.rows * v.ld) < 2 ^ 64)
    {i₁ j₁ i₂ j₂ : Nat} (hi₁ : i₁ < v.rows) (hj₁ : j₁ < v.cols) (hi₂ : i₂ < v.rows)
    (hj₂ : j₂ < v.cols) (h : v.addrF32 i₁ j₁ = v.addrF32 i₂ j₂) : i₁ = i₂ ∧ j₁ = j₂ := by
  have b : ∀ i j, i < v.rows → j < v.cols → i * v.ld + j < v.rows * v.ld := by
    intro i j hi hj
    have : (i + 1) * v.ld ≤ v.rows * v.ld := Nat.mul_le_mul_right _ hi
    rw [Nat.succ_mul] at this; omega
  have b₁ := b _ _ hi₁ hj₁
  have b₂ := b _ _ hi₂ hj₂
  have := ofNat_add_inj64 v.base (by omega) (by omega) h
  exact divmod_unique (P := v.ld) (by omega) (by omega) (by omega)

/-- Byte range `[base, base + 4·rows·ld)` of an `f32` view, as offsets from `base`. -/
theorem footF32_offset {v : MatView} (hld : v.cols ≤ v.ld) (hB : 4 * (v.rows * v.ld) < 2 ^ 64)
    {a : BitVec 64} (ha : footF32 v a) :
    (a - v.base).toNat < 4 * (v.rows * v.ld) ∧ (a - v.base).toNat % 4 = 0 := by
  obtain ⟨i, j, hi, hj, rfl⟩ := ha
  have : (i + 1) * v.ld ≤ v.rows * v.ld := Nat.mul_le_mul_right _ hi
  rw [Nat.succ_mul] at this
  have e : v.addrF32 i j - v.base = BitVec.ofNat 64 (4 * (i * v.ld + j)) := by
    simp only [MatView.addrF32]; rw [BitVec.add_comm v.base, BitVec.add_sub_cancel]
  rw [e, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  omega

/-- Two `f32` views whose byte ranges `[base, base + 4·rows·ld)` are disjoint (as intervals of
`ℕ`, no wrap-around) have disjoint footprints. -/
theorem footF32_disjoint {v w : MatView} (hv : v.cols ≤ v.ld) (hw : w.cols ≤ w.ld)
    (hvB : v.base.toNat + 4 * (v.rows * v.ld) ≤ 2 ^ 64)
    (hwB : w.base.toNat + 4 * (w.rows * w.ld) ≤ 2 ^ 64)
    (hsep : v.base.toNat + 4 * (v.rows * v.ld) ≤ w.base.toNat ∨
      w.base.toNat + 4 * (w.rows * w.ld) ≤ v.base.toNat) :
    ∀ a, footF32 v a → ¬ footF32 w a := by
  intro a ⟨i, j, hi, hj, hva⟩ ⟨i', j', hi', hj', hwa⟩
  have b₁ : (i + 1) * v.ld ≤ v.rows * v.ld := Nat.mul_le_mul_right _ hi
  have b₂ : (i' + 1) * w.ld ≤ w.rows * w.ld := Nat.mul_le_mul_right _ hi'
  rw [Nat.succ_mul] at b₁ b₂
  have := congrArg BitVec.toNat (hva.trans hwa.symm)
  simp only [MatView.addrF32, BitVec.toNat_add, BitVec.toNat_ofNat] at this
  rw [Nat.mod_eq_of_lt (by omega : 4 * (i * v.ld + j) < 2 ^ 64),
    Nat.mod_eq_of_lt (by omega : 4 * (i' * w.ld + j') < 2 ^ 64),
    Nat.mod_eq_of_lt (by omega : v.base.toNat + 4 * (i * v.ld + j) < 2 ^ 64),
    Nat.mod_eq_of_lt (by omega : w.base.toNat + 4 * (i' * w.ld + j') < 2 ^ 64)] at this
  omega

/-- **Reshape** of a contiguous view: an `(R·k) × C` contiguous `f32` matrix and the `R × (k·C)`
contiguous matrix over the same bytes hold the same data, re-indexed. -/
theorem holdsF32_reshape (h : HBM) (base : BitVec 64) (R k C : Nat) (T : Nat → Nat → BitVec 32) :
    HoldsF32 h ⟨base, R * k, C, C⟩ T ↔
      HoldsF32 h ⟨base, R, k * C, k * C⟩ (fun i j => T (i * k + j / C) (j % C)) := by
  constructor
  · intro hT i j hi hj
    dsimp only at hi hj
    have hC : 0 < C := Nat.pos_of_ne_zero (by rintro rfl; simp at hj)
    have hjC : j / C < k := (Nat.div_lt_iff_lt_mul hC).2 (by simpa [Nat.mul_comm] using hj)
    have hrow : i * k + j / C < R * k := by
      have : (i + 1) * k ≤ R * k := Nat.mul_le_mul_right _ hi
      rw [Nat.succ_mul] at this; omega
    have := hT (i * k + j / C) (j % C) hrow (Nat.mod_lt _ hC)
    simp only [readF32, MatView.addrF32] at this ⊢
    rw [← this]
    congr 3
    have e := Nat.div_add_mod' j C
    rw [Nat.add_mul, Nat.mul_assoc]
    omega
  · intro hT i j hi hj
    dsimp only at hi hj
    have hk : 0 < k := Nat.pos_of_ne_zero (by rintro rfl; simp at hi)
    have hik : i / k < R := (Nat.div_lt_iff_lt_mul hk).2 hi
    have hjj : (i % k) * C + j < k * C := by
      have : (i % k + 1) * C ≤ k * C := Nat.mul_le_mul_right _ (Nat.mod_lt _ hk)
      rw [Nat.succ_mul] at this; omega
    have := hT (i / k) ((i % k) * C + j) hik hjj
    have hdiv : ((i % k) * C + j) / C = i % k := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
    have hmod : ((i % k) * C + j) % C = j := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
    simp only [hdiv, hmod, Nat.div_add_mod'] at this
    simp only [readF32, MatView.addrF32] at this ⊢
    rw [← this]
    congr 3
    have e := Nat.div_add_mod i k
    rw [← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul, Nat.mul_comm (i / k) k, e]

/-- Reshape preserves the footprint (same bytes). -/
theorem footF32_reshape (base : BitVec 64) (R k C : Nat) (a : BitVec 64) :
    footF32 ⟨base, R * k, C, C⟩ a ↔ footF32 ⟨base, R, k * C, k * C⟩ a := by
  constructor
  · rintro ⟨i, j, hi, hj, rfl⟩
    dsimp only at hi hj
    have hk : 0 < k := Nat.pos_of_ne_zero (by rintro rfl; simp at hi)
    refine ⟨i / k, (i % k) * C + j, (Nat.div_lt_iff_lt_mul hk).2 hi, ?_, ?_⟩
    · have : (i % k + 1) * C ≤ k * C := Nat.mul_le_mul_right _ (Nat.mod_lt _ hk)
      rw [Nat.succ_mul] at this; dsimp only; omega
    · simp only [MatView.addrF32]
      congr 3
      have e := Nat.div_add_mod i k
      rw [← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul, Nat.mul_comm (i / k) k, e]
  · rintro ⟨i, j, hi, hj, rfl⟩
    dsimp only at hi hj
    have hC : 0 < C := Nat.pos_of_ne_zero (by rintro rfl; simp at hj)
    have hjC : j / C < k := (Nat.div_lt_iff_lt_mul hC).2 (by simpa [Nat.mul_comm] using hj)
    refine ⟨i * k + j / C, j % C, ?_, Nat.mod_lt _ hC, ?_⟩
    · have : (i + 1) * k ≤ R * k := Nat.mul_le_mul_right _ hi
      rw [Nat.succ_mul] at this; dsimp only; omega
    · simp only [MatView.addrF32]
      congr 3
      have e := Nat.div_add_mod' j C
      rw [Nat.add_mul, Nat.mul_assoc]
      omega

-- ===========================================================================
-- 4. Tiling: partitions of index spaces into workgroup tiles
-- ===========================================================================

/-- **1-D coverage**: every `i < g·T` lies in tile `i / T` at offset `i % T`. -/
theorem tile1_cover {g T i : Nat} (hi : i < g * T) :
    i / T < g ∧ i % T < T ∧ i / T * T + i % T = i := by
  have hT : 0 < T := Nat.pos_of_ne_zero (by rintro rfl; simp at hi)
  exact ⟨(Nat.div_lt_iff_lt_mul hT).2 hi, Nat.mod_lt _ hT, Nat.div_add_mod' i T⟩

/-- **1-D disjointness**: tile/offset decompositions are unique. -/
theorem tile1_disjoint {T b₁ r₁ b₂ r₂ : Nat} (h₁ : r₁ < T) (h₂ : r₂ < T)
    (h : b₁ * T + r₁ = b₂ * T + r₂) : b₁ = b₂ ∧ r₁ = r₂ :=
  divmod_unique h₁ h₂ h

/-- Tile `b` of a 1-D partition stays inside `[0, g·T)`. -/
theorem tile1_bound {g T b r : Nat} (hb : b < g) (hr : r < T) : b * T + r < g * T := by
  have : (b + 1) * T ≤ g * T := Nat.mul_le_mul_right _ hb
  rw [Nat.succ_mul] at this; omega

/-- Ownership in a 2-D partition of `[0, gy·TM) × [0, gx·TN)` into `TM × TN` tiles:
tile `(bx, by)` owns element `(i, j)` at local offset `(r, c)`. -/
def Tile2Owns (TM TN bx by_ r c i j : Nat) : Prop :=
  r < TM ∧ c < TN ∧ i = TM * by_ + r ∧ j = TN * bx + c

/-- **2-D coverage.** -/
theorem tile2_cover {TM TN gx gy i j : Nat} (hi : i < gy * TM) (hj : j < gx * TN) :
    ∃ bx by_ r c, bx < gx ∧ by_ < gy ∧ Tile2Owns TM TN bx by_ r c i j := by
  obtain ⟨hbi, hri, ei⟩ := tile1_cover hi
  obtain ⟨hbj, hrj, ej⟩ := tile1_cover hj
  exact ⟨j / TN, i / TM, i % TM, j % TN, hbj, hbi, hri, hrj,
    by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩

/-- **2-D disjointness**: an element has exactly one owner tile. -/
theorem tile2_disjoint {TM TN bx₁ by₁ r₁ c₁ bx₂ by₂ r₂ c₂ i j : Nat}
    (h₁ : Tile2Owns TM TN bx₁ by₁ r₁ c₁ i j) (h₂ : Tile2Owns TM TN bx₂ by₂ r₂ c₂ i j) :
    bx₁ = bx₂ ∧ by₁ = by₂ ∧ r₁ = r₂ ∧ c₁ = c₂ := by
  obtain ⟨hr₁, hc₁, ei₁, ej₁⟩ := h₁
  obtain ⟨hr₂, hc₂, ei₂, ej₂⟩ := h₂
  obtain ⟨a, b⟩ := divmod_unique (P := TM) (q₁ := by₁) (q₂ := by₂) hr₁ hr₂
    (by rw [Nat.mul_comm by₁, Nat.mul_comm by₂]; omega)
  obtain ⟨c, d⟩ := divmod_unique (P := TN) (q₁ := bx₁) (q₂ := bx₂) hc₁ hc₂
    (by rw [Nat.mul_comm bx₁, Nat.mul_comm bx₂]; omega)
  exact ⟨c, a, b, d⟩

/-- Ceiling division: number of `T`-tiles covering `[0, n)`. -/
def cdiv (n T : Nat) : Nat := (n + T - 1) / T

/-- **Non-divisible (masked) coverage**: with `g ≥ cdiv n T` tiles, every `i < n` is owned by tile
`i / T` (inside the grid) at an offset whose mask `b·T + r < n` holds. -/
theorem tileMasked_cover {n T g i : Nat} (hT : 0 < T) (hg : cdiv n T ≤ g) (hi : i < n) :
    i / T < g ∧ i % T < T ∧ i / T * T + i % T = i ∧ i / T * T + i % T < n := by
  refine ⟨?_, Nat.mod_lt _ hT, Nat.div_add_mod' i T, by rw [Nat.div_add_mod']; exact hi⟩
  have h1 : (i / T + 1) * T ≤ n + T - 1 := by
    rw [Nat.succ_mul]; have := Nat.div_mul_le_self i T; omega
  have h2 : i / T + 1 ≤ cdiv n T := (Nat.le_div_iff_mul_le hT).2 h1
  omega

/-- `32·g ≥ n` is the grid condition of the `tail*` kernels; it is equivalent to `cdiv n 32 ≤ g`. -/
theorem cdiv_le_iff {n T g : Nat} (hT : 0 < T) : cdiv n T ≤ g ↔ n ≤ g * T := by
  unfold cdiv
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hT, Nat.succ_mul]
  omega

end OpLean.Tensor
