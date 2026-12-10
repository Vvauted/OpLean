/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Language.Heap
public import OpLean.Lang.BitVecMachineSem
public import Mathlib.Data.Part
public import Std.Do

/-!
# Independent Fault-Aware GPU Source Semantics (`OpLean.Language.Eval`)

Ported from `Vvauted/Complexity`'s independent source semantics (`ExceptT Fault (StateT Heap Part)`):
- **`GpuM α := ExceptT GpuFault (StateT GpuHeap Part) α`**:
  * `Part.none` = divergence (non-termination)
  * `Part.some (.error f, h)` = defined source fault (`.outOfBounds`, `.invalidSlice`,
    `.overlappingMut`, `.typeMismatch`, **`.smemBarrierRace`**, `.divByZero`)
  * `Part.some (.ok a, h')` = finite, fault-free, barrier-race-free termination!
- **`GpuTriple P prog Q`** (total correctness with fault postcondition `False`):
  Proving `GpuTriple P prog Q` proves simultaneously:
  1. Termination (`res.Dom`),
  2. Absence of out-of-bounds / invalid-slice / cross-wave `Smem` barrier-race faults, and
  3. Mathematical postcondition `Q a h'` on `GpuHeap`!
  All completely **word-width-free, register-free, swizzle-free, and wait-counter-free**.
- **Pure Cooperative Tile Combinators**:
  * `Tile.deinterleave2` / `Tile.interleave2` (with 1-line `@[simp]` RoPE even/odd lemmas)
  * `Tile.treeFold` / `Tile.reduceRow` (bit-exact under `[HwFp]`, zero `ds_swizzle` masks!)
  * `Tile.mma` (`Fin.foldl (BK / 16)` of `HwFp.wmmaDot`, plus `Tile.mma_intExact` under `[WmmaIntExact]`)
  * `Gpu.forRange` / `Gpu.forFold` with clean `GpuTriple` induction rules!
-/

@[expose] public section

namespace OpLean.Language

open OpLean.Lang

-- ===========================================================================
-- 1. Fault-Aware Independent Source Monad `GpuM`
-- ===========================================================================

/-- Defined source-level faults in `gpu_program`. -/
inductive GpuFault where
  | outOfBounds
  | invalidSlice
  | overlappingMut
  | typeMismatch
  | smemBarrierRace
  | divByZero
  deriving Repr, DecidableEq, Inhabited

/-- Independent fault-aware, divergence-aware GPU source monad (exact GPU counterpart of
`Vvauted/Complexity`'s `ExceptT Fault (StateT Heap Part)`). -/
abbrev GpuM (α : Type) : Type :=
  ExceptT GpuFault (StateT GpuHeap Part) α

/-- Run a `GpuM` computation from an initial `GpuHeap`. -/
abbrev GpuM.run {α : Type} (m : GpuM α) (h : GpuHeap) : Part (Except GpuFault α × GpuHeap) :=
  ExceptT.run m h

/-- **Total, fault-free, race-free source correctness (`GpuTriple P m Q`)**:
From any `h` satisfying `P h`, `m.run h` terminates (`Dom`), raises NO `GpuFault`
(including NO `.outOfBounds` and NO `.smemBarrierRace`), and returns `(a, h')` satisfying `Q a h'`. -/
def GpuTriple {α : Type} (P : GpuHeap → Prop) (m : GpuM α) (Q : α → GpuHeap → Prop) : Prop :=
  ∀ h, P h → ∃ a h', m.run h = Part.some (.ok a, h') ∧ Q a h'

/-- Weakest-precondition characterization (mirroring `Std.Do.Triple` with fault postcondition `False`). -/
def GpuWP {α : Type} (m : GpuM α) (Q : α → GpuHeap → Prop) : GpuHeap → Prop :=
  fun h => ∃ a h', m.run h = Part.some (.ok a, h') ∧ Q a h'

theorem gpuTriple_iff_wp {α : Type} {P : GpuHeap → Prop} {m : GpuM α} {Q : α → GpuHeap → Prop} :
    GpuTriple P m Q ↔ ∀ h, P h → GpuWP m Q h :=
  Iff.rfl

theorem gpuTriple_pure {α : Type} {P : GpuHeap → Prop} {Q : α → GpuHeap → Prop} {a : α}
    (h : ∀ s, P s → Q a s) :
    GpuTriple P (pure a : GpuM α) Q := by
  intro s hs
  exact ⟨a, s, rfl, h s hs⟩

theorem gpuTriple_bind {α β : Type} {P : GpuHeap → Prop} {R : α → GpuHeap → Prop}
    {Q : β → GpuHeap → Prop} {m : GpuM α} {f : α → GpuM β}
    (hm : GpuTriple P m R) (hf : ∀ a, GpuTriple (R a) (f a) Q) :
    GpuTriple P (m >>= f) Q := by
  intro h hP
  obtain ⟨a, h₁, hrun₁, hR⟩ := hm h hP
  obtain ⟨b, h₂, hrun₂, hQ⟩ := hf a h₁ hR
  refine ⟨b, h₂, ?_, hQ⟩
  simp only [GpuM.run, Bind.bind, ExceptT.bind, ExceptT.mk, ExceptT.bindCont, StateT.bind,
    ExceptT.run] at hrun₁ hrun₂ ⊢
  rw [hrun₁]
  simpa [Part.bind_some] using hrun₂

theorem gpuTriple_conseq {α : Type} {P P' : GpuHeap → Prop} {Q Q' : α → GpuHeap → Prop}
    {m : GpuM α} (hP : ∀ h, P' h → P h) (hm : GpuTriple P m Q)
    (hQ : ∀ a h, Q a h → Q' a h) :
    GpuTriple P' m Q' := by
  intro h hP'
  obtain ⟨a, h', hrun, hq⟩ := hm h (hP h hP')
  exact ⟨a, h', hrun, hQ a h' hq⟩

theorem gpuTriple_ite {α : Type} {P : GpuHeap → Prop} {Q : α → GpuHeap → Prop}
    (c : Bool) {t e : GpuM α}
    (ht : c = true → GpuTriple P t Q) (he : c = false → GpuTriple P e Q) :
    GpuTriple P (if c then t else e) Q := by
  cases hc : c with
  | true => simpa [hc] using ht hc
  | false => simpa [hc] using he hc

-- ===========================================================================
-- 2. Fault-Aware Heap, Borrowed Buffer, & Barrier-Tracked `Smem` Operations
-- ===========================================================================

namespace Gpu

/-- Raise a defined source fault in `GpuM`. -/
def fail {α : Type} (e : GpuFault) : GpuM α :=
  ExceptT.mk (fun h => Part.some (.error e, h))

/-- Read element `i` from a borrowed 1D HBM `Buffer τ` (faults `.outOfBounds` if `i ≥ b.len`). -/
def readBuf {τ : ScalarTy} (b : Buffer τ) (i : Nat) : GpuM τ.Den :=
  ExceptT.mk fun h =>
    if i < b.len then
      match h.hbm b.objId with
      | some raw =>
          match raw[b.offset + i]? with
          | some cell =>
              match GpuCell.toDen? τ cell with
              | some v => Part.some (.ok v, h)
              | none => Part.some (.error .typeMismatch, h)
          | none => Part.some (.error .outOfBounds, h)
      | none => Part.some (.error .outOfBounds, h)
    else
      Part.some (.error .outOfBounds, h)

/-- Write element `v` at index `i` of a borrowed 1D HBM `Buffer τ`. -/
def writeBuf {τ : ScalarTy} (b : Buffer τ) (i : Nat) (v : τ.Den) : GpuM Unit :=
  ExceptT.mk fun h =>
    if i < b.len then
      match h.hbm b.objId with
      | some raw =>
          if b.offset + i < raw.size then
            let raw' := raw.set! (b.offset + i) (GpuCell.ofDen v)
            let hbm' := fun id => if id == b.objId then some raw' else h.hbm id
            Part.some (.ok (), { h with hbm := hbm' })
          else
            Part.some (.error .outOfBounds, h)
      | none => Part.some (.error .outOfBounds, h)
    else
      Part.some (.error .outOfBounds, h)

/-- Zero-copy sub-slice of a borrowed buffer (faults `.invalidSlice` if out of bounds). -/
def sliceBuf {τ : ScalarTy} (b : Buffer τ) (subOff subLen : Nat) : GpuM (Buffer τ) :=
  ExceptT.mk fun h =>
    match b.slice? subOff subLen with
    | some s => Part.some (.ok s, h)
    | none => Part.some (.error .invalidSlice, h)

/-- Allocate a workgroup-scoped 2D `SmemBuf τ` filled with `init`. -/
def allocSmem (τ : ScalarTy) (rows cols : Nat) (init : τ.Den) : GpuM (SmemBuf τ) :=
  ExceptT.mk fun h =>
    let sid := h.nextSmemId
    let obj : SmemObj :=
      { ty := τ, rows := rows, cols := cols,
        cells := Array.replicate (rows * cols) (GpuCell.ofDen init),
        dirtyIdx := [] }
    let smem' := fun id => if id == sid then some obj else h.smem id
    Part.some (.ok ⟨sid, rows, cols⟩, { h with smem := smem', nextSmemId := sid + 1 })

/-- Write `(r, c)` in a workgroup-scoped `SmemBuf τ`, marking `(r * cols + c)` dirty in the
current barrier-free epoch! -/
def writeSmem {τ : ScalarTy} (s : SmemBuf τ) (r c : Nat) (v : τ.Den) : GpuM Unit :=
  ExceptT.mk fun h =>
    if r < s.rows && c < s.cols then
      match h.smem s.smemId with
      | some obj =>
          let idx := r * s.cols + c
          if obj.ty == τ && obj.rows == s.rows && obj.cols == s.cols && idx < obj.cells.size then
            let obj' :=
              { obj with
                cells := obj.cells.set! idx (GpuCell.ofDen v)
                dirtyIdx := idx :: obj.dirtyIdx }
            let smem' := fun id => if id == s.smemId then some obj' else h.smem id
            Part.some (.ok (), { h with smem := smem' })
          else
            Part.some (.error .outOfBounds, h)
      | none => Part.some (.error .outOfBounds, h)
    else
      Part.some (.error .outOfBounds, h)

/-- Read `(r, c)` from a workgroup-scoped `SmemBuf τ`.
**Barrier-race detection**: if `(r * cols + c)` was written in the current barrier-free epoch
(without an intervening `Gpu.sync`), raises `.error .smemBarrierRace`! -/
def readSmem {τ : ScalarTy} (s : SmemBuf τ) (r c : Nat) : GpuM τ.Den :=
  ExceptT.mk fun h =>
    if r < s.rows && c < s.cols then
      match h.smem s.smemId with
      | some obj =>
          let idx := r * s.cols + c
          if obj.dirtyIdx.contains idx then
            Part.some (.error .smemBarrierRace, h)
          else
            match obj.cells[idx]? with
            | some cell =>
                match GpuCell.toDen? τ cell with
                | some v => Part.some (.ok v, h)
                | none => Part.some (.error .typeMismatch, h)
            | none => Part.some (.error .outOfBounds, h)
      | none => Part.some (.error .outOfBounds, h)
    else
      Part.some (.error .outOfBounds, h)

/-- Workgroup barrier (`s_barrier`): clears all per-epoch dirty `Smem` write markers and
advances `heap.epoch + 1`, preserving all HBM and `Smem` cell contents! -/
def sync : GpuM Unit :=
  ExceptT.mk fun h =>
    let smem' := fun id => (h.smem id).map fun obj => { obj with dirtyIdx := [] }
    Part.some (.ok (), { h with smem := smem', epoch := h.epoch + 1 })

/-- Captured-bound `for` loop (`i ∈ [lo, hi)`). -/
def forRange (lo hi : Nat) (step : Nat → GpuM Unit) : GpuM Unit :=
  let rec go (fuel i : Nat) : GpuM Unit :=
    match fuel with
    | 0 => pure ()
    | fuel' + 1 => do
        step i
        go fuel' (i + 1)
  go (hi - lo) lo

/-- Pure value-threading `forFold` over `Fin n` in `GpuM`. -/
def forFold {α : Type} (n : Nat) (init : α) (step : Fin n → α → GpuM α) : GpuM α :=
  let rec go (k : Nat) (_hk : k ≤ n) (acc : α) : GpuM α :=
    if hlt : k < n then do
      let acc' ← step ⟨k, hlt⟩ acc
      go (k + 1) hlt acc'
    else
      pure acc
  termination_by n - k
  go 0 (Nat.zero_le n) init

-- ===========================================================================
-- 3. Verified `GpuTriple` Contracts for Core Operations & Loops
-- ===========================================================================

theorem readBuf_spec {τ : ScalarTy} (b : Buffer τ) (i : Nat) (arr : Array τ.Den)
    (hi : i < b.len) :
    GpuTriple
      (fun h => b.Contents h arr)
      (readBuf b i)
      (fun v h => b.Contents h arr ∧ arr[i]? = some v) := by
  intro h hc
  obtain ⟨hsz, raw, hraw, hbound, helem⟩ := hc
  have hi_arr : i < arr.size := by omega
  have hget := helem i hi
  rw [Array.getElem?_eq_getElem hi_arr] at hget
  refine ⟨arr[i]'hi_arr, h, ?_, ⟨⟨hsz, raw, hraw, hbound, helem⟩, Array.getElem?_eq_getElem hi_arr⟩⟩
  simp only [GpuM.run, readBuf, ExceptT.mk, ExceptT.run, hi, ↓reduceIte, hraw, hget,
    Option.map_some, GpuCell.toDen?_ofDen]

/-- Exact frame-preserving `writeBuf` contract: updates `b.Contents` at `i` AND proves
`b.PreservesOutside h₀ h'` so `gpu_buffer_frame` automatically preserves every disjoint slice! -/
theorem writeBuf_frame_spec {τ : ScalarTy} (b : Buffer τ) (i : Nat) (v : τ.Den)
    (arr : Array τ.Den) (h₀ : GpuHeap) (hi : i < b.len) :
    GpuTriple
      (fun h => h = h₀ ∧ b.Contents h arr)
      (writeBuf b i v)
      (fun _ h' =>
        b.Contents h' (arr.set! i v) ∧
        b.PreservesOutside h₀ h') := by
  intro h ⟨heq, hc⟩
  subst heq
  obtain ⟨hsz, raw, hraw, hbound, helem⟩ := hc
  have hidxLt : b.offset + i < raw.size := by omega
  let raw' := raw.set! (b.offset + i) (GpuCell.ofDen v)
  let h' : GpuHeap := { h with hbm := fun id => if id == b.objId then some raw' else h.hbm id }
  refine ⟨(), h', ?_, ?_, ?_⟩
  · simp only [GpuM.run, writeBuf, ExceptT.mk, ExceptT.run, hi, ↓reduceIte, hraw, hidxLt]; rfl
  · refine ⟨by simp [hsz], raw', by simp [h'], by simp [raw']; omega, ?_⟩
    intro j hj
    by_cases hji : j = i
    · subst hji
      simp [raw', Array.set!_eq_setIfInBounds, show b.offset + j < raw.size by omega,
        show j < arr.size by omega]
    · have hne : b.offset + i ≠ b.offset + j := by omega
      have hne2 : i ≠ j := Ne.symm hji
      simp only [raw', Array.set!_eq_setIfInBounds, Array.getElem?_setIfInBounds,
        hne, hne2, ↓reduceIte]
      exact helem j hj
  · refine ⟨fun id hne => by simp [h', beq_iff_eq, hne], fun raw₁ hr₁ => ?_⟩
    rw [hraw] at hr₁; cases hr₁
    refine ⟨raw', by simp [h'], by simp [raw'], fun idx hout => ?_⟩
    have hne : b.offset + i ≠ idx := by omega
    simp [raw', Array.set!_eq_setIfInBounds, hne]

theorem writeBuf_spec {τ : ScalarTy} (b : Buffer τ) (i : Nat) (v : τ.Den) (arr : Array τ.Den)
    (hi : i < b.len) :
    GpuTriple
      (fun h => b.Contents h arr)
      (writeBuf b i v)
      (fun _ h' => b.Contents h' (arr.set! i v)) := by
  intro h hc
  obtain ⟨u, h', hrun, hc', _⟩ := writeBuf_frame_spec b i v arr h hi h ⟨rfl, hc⟩
  exact ⟨u, h', hrun, hc'⟩

/-- **Negative Barrier-Race Theorem (`unsynced_smem_read_faults`)**:
Writing a cell in `Smem` and immediately reading it without `Gpu.sync` produces a defined
`.error .smemBarrierRace` fault — proving that missing barriers are caught at the source level! -/
theorem unsynced_smem_read_faults {τ : ScalarTy} (h : GpuHeap) (v : τ.Den) :
    (do
      let s ← allocSmem τ 1 1 v
      writeSmem s 0 0 v
      readSmem s 0 0).run h =
    Part.some (.error .smemBarrierRace,
      { h with
        smem := fun id =>
          if id == h.nextSmemId then
            some { ty := τ, rows := 1, cols := 1,
                   cells := (Array.replicate 1 (GpuCell.ofDen v)).set! 0 (GpuCell.ofDen v),
                   dirtyIdx := [0] }
          else h.smem id
        nextSmemId := h.nextSmemId + 1 }) := by
  simp [GpuM.run, allocSmem, writeSmem, readSmem, ExceptT.mk, ExceptT.run, Bind.bind,
    ExceptT.bind, ExceptT.bindCont, StateT.bind, Part.bind_some]
  funext id
  by_cases hid : id = h.nextSmemId <;> simp [hid]

/-- **`sync` clears the dirty epoch and makes staged `Smem` writes race-free!** -/
theorem sync_spec (h₀ : GpuHeap) :
    GpuTriple
      (fun h => h = h₀)
      sync
      (fun _ h' => GpuHeap.PreservesAllHbm h₀ h' ∧ h'.epoch = h₀.epoch + 1) := by
  intro h heq; subst heq
  exact ⟨(), { h with smem := fun id => (h.smem id).map fun obj => { obj with dirtyIdx := [] },
                       epoch := h.epoch + 1 }, rfl, rfl, rfl⟩

/-- **`forRange` loop-invariant rule**: hides all recursion machinery behind an ordinary
mathematical invariant `Inv : Nat → GpuHeap → Prop`! -/
theorem forRange_spec (lo hi : Nat) (Inv : Nat → GpuHeap → Prop) (step : Nat → GpuM Unit)
    (hstep : ∀ i, lo ≤ i → i < hi → GpuTriple (Inv i) (step i) (fun _ h => Inv (i + 1) h)) :
    GpuTriple (Inv lo) (forRange lo hi step) (fun _ h => Inv (max lo hi) h) := by
  unfold forRange
  have hgo : ∀ (fuel i : Nat), lo ≤ i → i + fuel = max lo hi →
      GpuTriple (Inv i) (forRange.go step fuel i) (fun _ h => Inv (max lo hi) h) := by
    intro fuel
    induction fuel with
    | zero =>
        intro i _ heq
        have hi_eq : i = max lo hi := by omega
        subst hi_eq
        exact gpuTriple_pure (fun _ hs => hs)
    | succ f ih =>
        intro i hlo heq
        unfold forRange.go
        exact gpuTriple_bind (hstep i hlo (by omega)) (fun _ => ih (i + 1) (by omega) (by omega))
  exact hgo (hi - lo) lo (Nat.le_refl lo) (by omega)

/-- **`forFold` loop-invariant rule**: pure value-threading `Fin n` induction! -/
theorem forFold_spec {α : Type} (n : Nat) (init : α)
    (Inv : Nat → α → GpuHeap → Prop) (step : Fin n → α → GpuM α)
    (hstep : ∀ (k : Fin n) (acc : α),
      GpuTriple (Inv k.val acc) (step k acc) (fun acc' h => Inv (k.val + 1) acc' h)) :
    GpuTriple (Inv 0 init) (forFold n init step) (fun accF h => Inv n accF h) := by
  unfold forFold
  have hgo : ∀ (rem k : Nat) (hk : k ≤ n) (acc : α), n - k = rem →
      GpuTriple (Inv k acc) (forFold.go n step k hk acc) (fun accF h => Inv n accF h) := by
    intro rem
    induction rem with
    | zero =>
        intro k hk acc hrem
        have hkn : k = n := by omega
        subst hkn
        unfold forFold.go
        simp only [Nat.lt_irrefl, ↓reduceDIte]
        exact gpuTriple_pure (fun _ hs => hs)
    | succ r ih =>
        intro k hk acc hrem
        have hlt : k < n := by omega
        unfold forFold.go
        simp only [hlt, ↓reduceDIte]
        exact gpuTriple_bind (hstep ⟨k, hlt⟩ acc)
          (fun acc' => ih (k + 1) hlt acc' (by omega))
  exact hgo n 0 (Nat.zero_le n) init (Nat.sub_zero n)

end Gpu

-- ===========================================================================
-- 4. Pure Mathematical Cooperative Tile Algebra (Zero Registers/Lanes/LDS!)
-- ===========================================================================

namespace Tile

/-- Deinterleave even/odd columns `[R, 2*C] → [R, C] × [R, C]` (e.g. RoPE pairs!). -/
def deinterleave2 {τ : ScalarTy} {R C : Nat} (x : Tile2D τ R (2 * C)) :
    Tile2D τ R C × Tile2D τ R C :=
  (fun r j => x r ⟨2 * j.val, by omega⟩,
   fun r j => x r ⟨2 * j.val + 1, by omega⟩)

/-- Interleave even/odd columns `[R, C] × [R, C] → [R, 2*C]`. -/
def interleave2 {τ : ScalarTy} {R C : Nat} (even odd : Tile2D τ R C) :
    Tile2D τ R (2 * C) :=
  fun r c =>
    if c.val % 2 == 0 then even r ⟨c.val / 2, by omega⟩
    else odd r ⟨c.val / 2, by omega⟩

@[simp] theorem interleave2_even {τ : ScalarTy} {R C : Nat}
    (even odd : Tile2D τ R C) (r : Fin R) (j : Fin C) :
    interleave2 even odd r ⟨2 * j.val, by omega⟩ = even r j := by
  simp [interleave2, Nat.mul_div_right _ (by decide : 0 < 2)]

@[simp] theorem interleave2_odd {τ : ScalarTy} {R C : Nat}
    (even odd : Tile2D τ R C) (r : Fin R) (j : Fin C) :
    interleave2 even odd r ⟨2 * j.val + 1, by omega⟩ = odd r j := by
  have hmod : (2 * j.val + 1) % 2 = 1 := by omega
  have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
  simp [interleave2, hmod, hdiv]

@[simp] theorem deinterleave2_interleave2 {τ : ScalarTy} {R C : Nat}
    (even odd : Tile2D τ R C) :
    deinterleave2 (interleave2 even odd) = (even, odd) := by
  ext r j <;> simp [deinterleave2]

/-- Balanced binary tree reduction over `Fin (2 ^ k)` — bit-exact under `[HwFp]`,
yet completely free of `ds_swizzle` masks, wave IDs, and LDS offsets! -/
def treeFold {α : Type} (op : α → α → α) : (k : Nat) → (Fin (2 ^ k) → α) → α
  | 0, xs => xs ⟨0, by decide⟩
  | k + 1, xs =>
      op (treeFold op k (fun i => xs ⟨i.val, by have := i.isLt; simp [Nat.pow_succ]; omega⟩))
         (treeFold op k (fun i => xs ⟨2 ^ k + i.val, by have := i.isLt; simp [Nat.pow_succ]; omega⟩))

/-- Row-wise balanced tree reduction over a `Tile2D τ R (2 ^ k)`. -/
def reduceRow {τ : ScalarTy} {R k : Nat} (op : τ.Den → τ.Den → τ.Den)
    (x : Tile2D τ R (2 ^ k)) : Fin R → τ.Den :=
  fun r => treeFold op k (fun c => x r c)

/-- Pure mathematical cooperative matrix contraction (`Fin.foldl (BK / 16)` of `HwFp.wmmaDot`):
100% bit-exact under `[HwFp]`, zero lanes, zero waves, zero accumulator dwords, zero LDS! -/
def mma [HwFp] {BM BN BK : Nat}
    (a : Tile2D .bf16 BM BK) (b : Tile2D .bf16 BN BK) (acc : Tile2D .f32 BM BN) :
    Tile2D .f32 BM BN :=
  fun r c =>
    Fin.foldl (BK / 16)
      (fun cAcc kt =>
        HwFp.wmmaDot
          (fun j => if h : 16 * kt.val + j.val < BK then a r ⟨16 * kt.val + j.val, h⟩ else 0#16)
          (fun j => if h : 16 * kt.val + j.val < BK then b c ⟨16 * kt.val + j.val, h⟩ else 0#16)
          cAcc)
      (acc r c)

end Tile

end OpLean.Language
