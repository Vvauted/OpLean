/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module


/-!
# Fault-Aware Typed GPU Heap & Borrowed Zero-Copy Buffers (`OpLean.Language.Heap`)

Ported directly from the `Vvauted/Complexity` verification architecture (`Complexity/Language/Heap/`):
- **Strictly compiler-independent**: `OpLean.Language.*` NEVER imports `OpLean.Compiler.*` or
  register/bytecode lowering.
- **Word-width-free, register-free, swizzle-free**: HBM and LDS (`Smem`) hold typed logical
  elements (`ScalarTy`: `.f32`, `.bf16`, `.u32`, `.bool`) — NO `packBf16Pair` bit-packing, NO
  `2^32`/`2^64` pointer arithmetic, NO XOR swizzle offsets.
- **Borrowed Zero-Copy `Buffer τ` & `MatrixBuf τ` Slices**:
  `Buffer.slice` and `MatrixBuf.tile` create zero-copy sub-views observing the exact same
  underlying `objId`. `Buffer.Disjoint` permits **two disjoint slices of ONE shared HBM Arena**
  (critical for `SmolLM2-135M`'s flat arena, multi-head GQA slices, and 3D Grid output tiles!).
- **Epoch-Tracked `SmemArena`**: records per-epoch written indices so reading a dirty `Smem` cell
  without an intervening `Gpu.sync` triggers a defined `.smemBarrierRace` source fault!
- **`gpu_buffer_frame` tactic**: automatically preserves `b'.Contents` across any update with
  `b.PreservesOutside h₁ h₂` and `Buffer.Disjoint b b'`.
-/

@[expose] public section

namespace OpLean.Language

/-- Logical scalar element types in `gpu_program` (no `bf16x2` packing in source semantics). -/
inductive ScalarTy where
  | f32
  | bf16
  | u32
  | bool
  deriving Repr, DecidableEq, Inhabited

/-- Logical Lean denotation of a `ScalarTy`. -/
abbrev ScalarTy.Den : ScalarTy → Type
  | .f32  => BitVec 32
  | .bf16 => BitVec 16
  | .u32  => BitVec 32
  | .bool => Bool

instance : ∀ (τ : ScalarTy), Inhabited τ.Den
  | .f32  => ⟨0#32⟩
  | .bf16 => ⟨0#16⟩
  | .u32  => ⟨0#32⟩
  | .bool => ⟨false⟩

/-- Dynamically tagged cell stored in `ObjectHeap` and `SmemArena`. -/
inductive GpuCell where
  | f32  (v : BitVec 32)
  | bf16 (v : BitVec 16)
  | u32  (v : BitVec 32)
  | bool (v : Bool)
  deriving Repr, DecidableEq, Inhabited

def GpuCell.ofDen : {τ : ScalarTy} → τ.Den → GpuCell
  | .f32,  v => .f32 v
  | .bf16, v => .bf16 v
  | .u32,  v => .u32 v
  | .bool, v => .bool v

def GpuCell.toDen? : (τ : ScalarTy) → GpuCell → Option τ.Den
  | .f32,  .f32 v  => some v
  | .bf16, .bf16 v => some v
  | .u32,  .u32 v  => some v
  | .bool, .bool v => some v
  | _,     _       => none

@[simp] theorem GpuCell.toDen?_ofDen {τ : ScalarTy} (v : τ.Den) :
    GpuCell.toDen? τ (GpuCell.ofDen v) = some v := by
  cases τ <;> rfl

/-- Logical HBM object heap mapping `objId : Nat` to a typed cell array. -/
abbrev ObjectHeap := Nat → Option (Array GpuCell)

/-- One workgroup-scoped shared-memory (`Smem`) allocation with per-epoch dirty-index tracking. -/
structure SmemObj where
  ty : ScalarTy
  rows : Nat
  cols : Nat
  cells : Array GpuCell
  /-- Cell indices written in the current barrier-free epoch (cleared by `Gpu.sync`). -/
  dirtyIdx : List Nat := []
  deriving Repr, DecidableEq, Inhabited

/-- Logical workgroup-scoped `Smem` arena. -/
abbrev SmemArena := Nat → Option SmemObj

/-- Independent source-level GPU heap (HBM objects + workgroup `Smem` arena + barrier epoch). -/
structure GpuHeap where
  hbm : ObjectHeap := fun _ => none
  smem : SmemArena := fun _ => none
  nextHbmId : Nat := 0
  nextSmemId : Nat := 0
  epoch : Nat := 0

-- ===========================================================================
-- 1. Borrowed Zero-Copy 1D `Buffer τ` & Frame Algebra
-- ===========================================================================

/-- Borrowed 1D typed buffer handle (zero-copy view `[offset, offset + len)` of `hbm objId`). -/
structure Buffer (τ : ScalarTy) where
  objId : Nat
  offset : Nat
  len : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Zero-copy sub-slice of a borrowed buffer (observes the exact same `objId`). -/
def Buffer.slice? {τ : ScalarTy} (b : Buffer τ) (subOff subLen : Nat) : Option (Buffer τ) :=
  if subOff + subLen ≤ b.len then
    some { objId := b.objId, offset := b.offset + subOff, len := subLen }
  else
    none

/-- Mathematical content observation: `b` is live in `h.hbm`, has size `arr.size = b.len`,
and every element `i < b.len` decodes to `arr[i]` of type `τ.Den`. -/
def Buffer.Contents {τ : ScalarTy} (b : Buffer τ) (h : GpuHeap) (arr : Array τ.Den) : Prop :=
  arr.size = b.len ∧
  ∃ raw : Array GpuCell,
    h.hbm b.objId = some raw ∧
    b.offset + b.len ≤ raw.size ∧
    ∀ (i : Nat), i < b.len →
      raw[b.offset + i]? = (arr[i]?).map GpuCell.ofDen

/-- Pairwise disjointness of two borrowed buffers — **explicitly allows two disjoint slices
of ONE shared HBM Arena object (`b₁.objId = b₂.objId`)**! -/
def Buffer.Disjoint {τ₁ τ₂ : ScalarTy} (b₁ : Buffer τ₁) (b₂ : Buffer τ₂) : Prop :=
  b₁.objId ≠ b₂.objId ∨
  b₁.offset + b₁.len ≤ b₂.offset ∨
  b₂.offset + b₂.len ≤ b₁.offset

/-- Frame preservation: transitioning from `h₁` to `h₂` leaves every HBM object other than
`b.objId` untouched, keeps `b.objId` at the same array size, and leaves every cell outside
`[b.offset, b.offset + b.len)` untouched. -/
def Buffer.PreservesOutside {τ : ScalarTy} (b : Buffer τ) (h₁ h₂ : GpuHeap) : Prop :=
  (∀ id, id ≠ b.objId → h₂.hbm id = h₁.hbm id) ∧
  ∀ raw₁, h₁.hbm b.objId = some raw₁ →
    ∃ raw₂, h₂.hbm b.objId = some raw₂ ∧
      raw₂.size = raw₁.size ∧
      ∀ idx, (idx < b.offset ∨ b.offset + b.len ≤ idx) → raw₂[idx]? = raw₁[idx]?

theorem Buffer.disjoint_symm {τ₁ τ₂ : ScalarTy} {b₁ : Buffer τ₁} {b₂ : Buffer τ₂}
    (h : Buffer.Disjoint b₁ b₂) : Buffer.Disjoint b₂ b₁ := by
  rcases h with hne | hle | hge
  · exact Or.inl hne.symm
  · exact Or.inr (Or.inr hle)
  · exact Or.inr (Or.inl hge)

theorem Buffer.preservesOutside_refl {τ : ScalarTy} (b : Buffer τ) (h : GpuHeap) :
    b.PreservesOutside h h :=
  ⟨fun _ _ => rfl, fun raw₁ hr => ⟨raw₁, hr, rfl, fun _ _ => rfl⟩⟩

theorem Buffer.preservesOutside_trans {τ : ScalarTy} {b : Buffer τ} {h₁ h₂ h₃ : GpuHeap}
    (h12 : b.PreservesOutside h₁ h₂) (h23 : b.PreservesOutside h₂ h₃) :
    b.PreservesOutside h₁ h₃ := by
  refine ⟨fun id hne => (h23.1 id hne).trans (h12.1 id hne), fun raw₁ hr₁ => ?_⟩
  obtain ⟨raw₂, hr₂, hsz₂, hcell₂⟩ := h12.2 raw₁ hr₁
  obtain ⟨raw₃, hr₃, hsz₃, hcell₃⟩ := h23.2 raw₂ hr₂
  exact ⟨raw₃, hr₃, hsz₃.trans hsz₂, fun idx hout => (hcell₃ idx hout).trans (hcell₂ idx hout)⟩

theorem Buffer.preservesOutside_of_slice {τ : ScalarTy} {b s : Buffer τ} {subOff subLen : Nat}
    (hs : b.slice? subOff subLen = some s) {h₁ h₂ : GpuHeap}
    (hp : s.PreservesOutside h₁ h₂) : b.PreservesOutside h₁ h₂ := by
  unfold Buffer.slice? at hs
  split at hs
  · cases hs
    refine ⟨hp.1, fun raw₁ hr₁ => ?_⟩
    obtain ⟨raw₂, hr₂, hsz, hcell⟩ := hp.2 raw₁ hr₁
    exact ⟨raw₂, hr₂, hsz, fun idx hout => hcell idx (by dsimp only at hout ⊢; omega)⟩
  · cases hs

theorem Buffer.disjoint_slice_left {τ₁ τ₂ : ScalarTy} {b₁ s₁ : Buffer τ₁} {b₂ : Buffer τ₂}
    {subOff subLen : Nat} (hs : b₁.slice? subOff subLen = some s₁)
    (hd : Buffer.Disjoint b₁ b₂) : Buffer.Disjoint s₁ b₂ := by
  unfold Buffer.slice? at hs
  split at hs
  · cases hs
    rcases hd with hne | hle | hge
    · exact Or.inl hne
    · exact Or.inr (Or.inl (by dsimp only; omega))
    · exact Or.inr (Or.inr (by dsimp only; omega))
  · cases hs

theorem Buffer.disjoint_slice_right {τ₁ τ₂ : ScalarTy} {b₁ : Buffer τ₁} {b₂ s₂ : Buffer τ₂}
    {subOff subLen : Nat} (hs : b₂.slice? subOff subLen = some s₂)
    (hd : Buffer.Disjoint b₁ b₂) : Buffer.Disjoint b₁ s₂ :=
  Buffer.disjoint_symm (Buffer.disjoint_slice_left hs (Buffer.disjoint_symm hd))

/-- **Core Buffer Frame Theorem**: modifying `b` (`b.PreservesOutside h₁ h₂`) preserves
`b'.Contents` for any disjoint borrowed buffer `b'` — even when `b` and `b'` are two
disjoint slices of the **exact same** HBM Arena object! -/
theorem Buffer.contents_of_preservesOutside_disjoint {τ₁ τ₂ : ScalarTy}
    {b : Buffer τ₁} {b' : Buffer τ₂} {h₁ h₂ : GpuHeap} {arr : Array τ₂.Den}
    (hc : b'.Contents h₁ arr)
    (hp : b.PreservesOutside h₁ h₂)
    (hd : Buffer.Disjoint b b') :
    b'.Contents h₂ arr := by
  obtain ⟨hsz, raw₁, hraw₁, hlen₁, helem₁⟩ := hc
  rcases hd with hne | hle | hge
  · refine ⟨hsz, raw₁, ?_, hlen₁, helem₁⟩
    rw [hp.1 b'.objId hne.symm]; exact hraw₁
  · by_cases hid : b'.objId = b.objId
    · unfold Buffer.Contents
      rw [hid] at hraw₁ ⊢
      obtain ⟨raw₂, hraw₂, hsz₂, hcell₂⟩ := hp.2 raw₁ hraw₁
      refine ⟨hsz, raw₂, hraw₂, by omega, fun i hi => ?_⟩
      rw [hcell₂ (b'.offset + i) (Or.inr (by omega))]
      exact helem₁ i hi
    · refine ⟨hsz, raw₁, ?_, hlen₁, helem₁⟩
      rw [hp.1 b'.objId hid]; exact hraw₁
  · by_cases hid : b'.objId = b.objId
    · unfold Buffer.Contents
      rw [hid] at hraw₁ ⊢
      obtain ⟨raw₂, hraw₂, hsz₂, hcell₂⟩ := hp.2 raw₁ hraw₁
      refine ⟨hsz, raw₂, hraw₂, by omega, fun i hi => ?_⟩
      rw [hcell₂ (b'.offset + i) (Or.inl (by omega))]
      exact helem₁ i hi
    · refine ⟨hsz, raw₁, ?_, hlen₁, helem₁⟩
      rw [hp.1 b'.objId hid]; exact hraw₁

/-- Observing a zero-copy `.slice?` of a buffer `b` with contents `arr` yields the exact
sub-array `arr.extract subOff (subOff + subLen)`! -/
theorem Buffer.contents_slice {τ : ScalarTy} {b s : Buffer τ} {subOff subLen : Nat}
    {h : GpuHeap} {arr : Array τ.Den}
    (hc : b.Contents h arr) (hs : b.slice? subOff subLen = some s) :
    s.Contents h (arr.extract subOff (subOff + subLen)) := by
  unfold Buffer.slice? at hs
  split at hs
  · rename_i hle
    cases hs
    obtain ⟨hsz, raw, hraw, hbound, helem⟩ := hc
    dsimp only [Buffer.Contents]; refine ⟨by simp [Array.size_extract]; omega, raw, hraw, by omega, fun i hi => ?_⟩
    have hidx : b.offset + subOff + i = b.offset + (subOff + i) := by omega
    rw [hidx, helem (subOff + i) (by omega)]
    rw [Array.getElem?_eq_getElem (by omega), Array.getElem?_eq_getElem (by simp [Array.size_extract]; omega)]
    simp [Array.getElem_extract]
  · cases hs

-- ===========================================================================
-- 2. Borrowed 2D `MatrixBuf τ`, Logical `Tile2D τ R C`, & Scoped `SmemBuf τ`
-- ===========================================================================

/-- Pure mathematical 2D tile (`Fin R → Fin C → τ.Den`) — zero registers, lanes, or swizzles. -/
abbrev Tile2D (τ : ScalarTy) (R C : Nat) : Type := Fin R → Fin C → τ.Den

/-- Borrowed 2D row-major matrix view backed by a 1D `Buffer τ`. -/
structure MatrixBuf (τ : ScalarTy) where
  buf : Buffer τ
  rows : Nat
  cols : Nat
  stride : Nat
  deriving Repr, DecidableEq, Inhabited

/-- 2D matrix content observation on `h.hbm`. -/
def MatrixBuf.Contents {τ : ScalarTy} (m : MatrixBuf τ) (h : GpuHeap)
    (mat : Fin m.rows → Fin m.cols → τ.Den) : Prop :=
  m.cols ≤ m.stride ∧
  m.rows * m.stride ≤ m.buf.len ∧
  ∃ raw : Array GpuCell,
    h.hbm m.buf.objId = some raw ∧
    m.buf.offset + m.buf.len ≤ raw.size ∧
    ∀ (r : Fin m.rows) (c : Fin m.cols),
      raw[m.buf.offset + r.val * m.stride + c.val]? = some (GpuCell.ofDen (mat r c))

/-- Disjointness of two 2D matrix views delegates cleanly to their backing `Buffer`s. -/
def MatrixBuf.Disjoint {τ₁ τ₂ : ScalarTy} (m₁ : MatrixBuf τ₁) (m₂ : MatrixBuf τ₂) : Prop :=
  Buffer.Disjoint m₁.buf m₂.buf

/-- Frame preservation for a 2D matrix view. -/
def MatrixBuf.PreservesOutside {τ : ScalarTy} (m : MatrixBuf τ) (h₁ h₂ : GpuHeap) : Prop :=
  m.buf.PreservesOutside h₁ h₂

theorem MatrixBuf.contents_of_preservesOutside_disjoint {τ₁ τ₂ : ScalarTy}
    {b : Buffer τ₁} {m : MatrixBuf τ₂} {h₁ h₂ : GpuHeap}
    {mat : Fin m.rows → Fin m.cols → τ₂.Den}
    (hc : m.Contents h₁ mat)
    (hp : b.PreservesOutside h₁ h₂)
    (hd : Buffer.Disjoint b m.buf) :
    m.Contents h₂ mat := by
  obtain ⟨hcs, hlen, raw₁, hraw₁, hbound₁, helem₁⟩ := hc
  rcases hd with hne | hle | hge
  · refine ⟨hcs, hlen, raw₁, ?_, hbound₁, helem₁⟩
    rw [hp.1 m.buf.objId hne.symm]; exact hraw₁
  · by_cases hid : m.buf.objId = b.objId
    · unfold MatrixBuf.Contents
      rw [hid] at hraw₁ ⊢
      obtain ⟨raw₂, hraw₂, hsz₂, hcell₂⟩ := hp.2 raw₁ hraw₁
      refine ⟨hcs, hlen, raw₂, hraw₂, by omega, fun r c => ?_⟩
      rw [hcell₂ (m.buf.offset + r.val * m.stride + c.val) (Or.inr (by omega))]
      exact helem₁ r c
    · refine ⟨hcs, hlen, raw₁, ?_, hbound₁, helem₁⟩
      rw [hp.1 m.buf.objId hid]; exact hraw₁
  · by_cases hid : m.buf.objId = b.objId
    · unfold MatrixBuf.Contents
      rw [hid] at hraw₁ ⊢
      obtain ⟨raw₂, hraw₂, hsz₂, hcell₂⟩ := hp.2 raw₁ hraw₁
      refine ⟨hcs, hlen, raw₂, hraw₂, by omega, fun r c => ?_⟩
      have hrc : r.val * m.stride + c.val < m.buf.len := by
        have h1 : (r.val + 1) * m.stride ≤ m.rows * m.stride :=
          Nat.mul_le_mul_right m.stride r.isLt
        have h2 : r.val * m.stride + m.stride = (r.val + 1) * m.stride := by
          rw [Nat.add_mul, Nat.one_mul]
        omega
      rw [hcell₂ (m.buf.offset + r.val * m.stride + c.val) (Or.inl (by omega))]
      exact helem₁ r c
    · refine ⟨hcs, hlen, raw₁, ?_, hbound₁, helem₁⟩
      rw [hp.1 m.buf.objId hid]; exact hraw₁

/-- Workgroup-scoped shared-memory (`Smem`) 2D buffer handle. -/
structure SmemBuf (τ : ScalarTy) where
  smemId : Nat
  rows : Nat
  cols : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Mathematical content observation on a workgroup-scoped `SmemBuf` (zero swizzle offsets!). -/
def SmemBuf.Contents {τ : ScalarTy} (s : SmemBuf τ) (h : GpuHeap)
    (mat : Fin s.rows → Fin s.cols → τ.Den) : Prop :=
  ∃ obj : SmemObj,
    h.smem s.smemId = some obj ∧
    obj.ty = τ ∧ obj.rows = s.rows ∧ obj.cols = s.cols ∧
    obj.cells.size = s.rows * s.cols ∧
    ∀ (r : Fin s.rows) (c : Fin s.cols),
      obj.cells[r.val * s.cols + c.val]? = some (GpuCell.ofDen (mat r c))

/-- Shared `Smem` frame: `h₂` preserves all HBM objects identically. -/
def GpuHeap.PreservesAllHbm (h₁ h₂ : GpuHeap) : Prop :=
  h₂.hbm = h₁.hbm

theorem Buffer.contents_of_preservesAllHbm {τ : ScalarTy} {b : Buffer τ}
    {h₁ h₂ : GpuHeap} {arr : Array τ.Den}
    (hc : b.Contents h₁ arr) (hp : GpuHeap.PreservesAllHbm h₁ h₂) :
    b.Contents h₂ arr := by
  unfold Buffer.Contents at hc ⊢
  rw [hp]; exact hc

theorem MatrixBuf.contents_of_preservesAllHbm {τ : ScalarTy} {m : MatrixBuf τ}
    {h₁ h₂ : GpuHeap} {mat : Fin m.rows → Fin m.cols → τ.Den}
    (hc : m.Contents h₁ mat) (hp : GpuHeap.PreservesAllHbm h₁ h₂) :
    m.Contents h₂ mat := by
  unfold MatrixBuf.Contents at hc ⊢
  rw [hp]; exact hc

/-- **`gpu_buffer_frame` tactic**: discharges `b'.Contents h₂ arr` or `m'.Contents h₂ mat`
from an earlier observation, a `PreservesOutside` / `PreservesAllHbm` hypothesis, and a
`Buffer.Disjoint` / `MatrixBuf.Disjoint` hypothesis (symmetric or direct). -/
macro "gpu_buffer_frame" : tactic =>
  `(tactic|
    first
    | exact Buffer.contents_of_preservesAllHbm ‹_› ‹_›
    | exact MatrixBuf.contents_of_preservesAllHbm ‹_› ‹_›
    | exact Buffer.contents_of_preservesOutside_disjoint ‹_› ‹_› ‹_›
    | exact Buffer.contents_of_preservesOutside_disjoint ‹_› ‹_› (Buffer.disjoint_symm ‹_›)
    | exact MatrixBuf.contents_of_preservesOutside_disjoint ‹_› ‹_› ‹_›
    | exact MatrixBuf.contents_of_preservesOutside_disjoint ‹_› ‹_› (Buffer.disjoint_symm ‹_›))

end OpLean.Language
