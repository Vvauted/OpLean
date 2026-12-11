/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Syntax

/-!
# Tile language: reference semantics (`OpLean.Tile.Semantics`)

Deterministic whole-tile semantics, parameterised by an element model `ElemModel` (dtype
conversion and the 16-deep matrix-multiply step, per dtype triple); `hwModel` is the hardware
model (`bf16 ↔ f32` as the kernels convert, `bf16 × bf16 → f32` = `HwFp.wmmaDot`, the
uninterpreted WMMA element function of the machine semantics). Element-wise maps use
`WordExpr.eval` and epilogues `EpilogueAst.eval` (`OpLean.Language.Ast`) unchanged, with the kernel
scalars as their parameters.

* State of one workgroup `BState`: shared and fragment buffers as `Option Tile` (`none` =
  uninitialised: reading it is a semantic failure), the **write log** `out` of the workgroup to
  the global buffers (flat element index ↦ word), the loop iterators.
* Global memory `Launch.G : buffer ↦ flat index ↦ word` is read-only for a workgroup: inputs are
  read from the launch memory; writes go to the log (outputs may not be read).
* `exec M p E s st : Option BState` — `none` exactly on: an undeclared buffer/view, a read of an
  uninitialised buffer, an unmasked global access outside the view's shape, a global read of an
  output / write to an input, a gather row index outside the data view (unmasked).
* Grid: `blockRun` runs the body for block `(bx, by)` from the empty state; `gridRun` composes the
  workgroups' write logs over the launch memory in block order; `GridDisjoint` states that no two
  blocks write the same element (so the order is irrelevant); `GridDefined` = all blocks run and
  their writes are disjoint.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language

/-- Element-level numeric model. -/
structure ElemModel where
  /-- `cvt src dst w`: convert an element of dtype `src` to dtype `dst`. -/
  cvt : DType → DType → Word → Word
  /-- One 16-deep multiply-accumulate step `acc + Σₖ xₖ yₖ` for operand dtypes `(a, b)` and
  accumulator dtype `c`. -/
  mma : DType → DType → DType → (Fin 16 → Word) → (Fin 16 → Word) → Word → Word

/-- Hardware dtype conversion: `bf16 → f32` widening, `f32 → bf16` truncation (the upper half,
as the kernels' `v_perm_b32 …, 0x07060302` packing), identity on equal dtypes. Other pairs are not
admitted by the type system yet (`CvtOk`). -/
def hwCvt : DType → DType → Word → Word
  | .bf16, .f32, w => bf16ToF32Bits (w.truncate 16)
  | .f32, .bf16, w => w >>> 16
  | _, _, w => w

section Hw

variable [HwFp]

/-- Hardware MMA step: `bf16 × bf16 → f32` is one `v_wmma_f32_16x16x16_bf16` element. -/
def hwMma : DType → DType → DType → (Fin 16 → Word) → (Fin 16 → Word) → Word → Word
  | .bf16, .bf16, .f32, x, y, acc => HwFp.wmmaDot (fun k => (x k).truncate 16) (fun k => (y k).truncate 16) acc
  | _, _, _, _, _, acc => acc

/-- The hardware element model. -/
def hwModel : ElemModel := ⟨hwCvt, hwMma⟩

end Hw

/-- Launch: size parameters, kernel scalars, global memory. -/
structure Launch where
  P : Nat → Nat
  scalars : Nat → Word
  G : Nat → Nat → Word

/-- Workgroup environment. -/
structure Env where
  L : Launch
  bx : Nat
  by_ : Nat

abbrev Tile := Nat → Nat → Word

/-- Workgroup state. -/
structure BState where
  sh : Nat → Option Tile
  fr : Nat → Option Tile
  out : Nat → Nat → Option Word
  it : Nat → Nat

def BState.init : BState := ⟨fun _ => none, fun _ => none, fun _ _ => none, fun _ => 0⟩

/-- Point update. -/
def upd {α : Type} (f : Nat → α) (k : Nat) (v : α) : Nat → α := fun i => if i = k then v else f i

@[simp] theorem upd_same {α : Type} (f : Nat → α) (k : Nat) (v : α) : upd f k v k = v := by simp [upd]
theorem upd_ne {α : Type} (f : Nat → α) {k i : Nat} (v : α) (h : i ≠ k) : upd f k v i = f i := by
  simp [upd, h]

/-- First hit of a search over `[0, n)` (ascending). -/
def firstHit {α : Type} (f : Nat → Option α) : Nat → Option α
  | 0 => none
  | n + 1 => match firstHit f n with
    | some x => some x
    | none => f n

theorem firstHit_none {α : Type} (f : Nat → Option α) :
    ∀ m, (∀ i, i < m → f i = none) → firstHit f m = none
  | 0, _ => rfl
  | m + 1, h => by simp only [firstHit, firstHit_none f m (fun i hi => h i (by omega)), h m (by omega)]

theorem firstHit_unique {α : Type} (f : Nat → Option α) (r : Nat) (x : α) (hr : f r = some x) :
    ∀ n, r < n → (∀ i, i < n → i ≠ r → f i = none) → firstHit f n = some x
  | 0, h, _ => absurd h (Nat.not_lt_zero _)
  | n + 1, h, hother => by
      simp only [firstHit]
      by_cases hn : r < n
      · rw [firstHit_unique f r x hr n hn (fun i hi hir => hother i (by omega) hir)]
      · have hrn : r = n := by omega
        have hnone : firstHit f n = none :=
          firstHit_none f n (fun i hi => hother i (by omega) (by omega))
        rw [hnone, ← hrn, hr]

theorem firstHit_some {α : Type} (f : Nat → Option α) :
    ∀ n x, firstHit f n = some x → ∃ i, i < n ∧ f i = some x
  | 0, _, h => by simp [firstHit] at h
  | n + 1, x, h => by
      simp only [firstHit] at h
      cases hn : firstHit f n with
      | some y =>
          simp only [hn, Option.some.injEq] at h
          subst h
          obtain ⟨i, hi, hf⟩ := firstHit_some f n y hn
          exact ⟨i, by omega, hf⟩
      | none => rw [hn] at h; exact ⟨n, by omega, h⟩

namespace GView

/-- Flat element index of logical element `(i, j)`. -/
def elem (v : GView) (P : Nat → Nat) (bx by_ i j : Nat) : Nat :=
  v.off.eval P + bx * v.bxs.eval P + by_ * v.bys.eval P + i * v.rs.eval P + j * v.cs.eval P

/-- Logical element `(i, j)` lies inside the view's shape. -/
def Inb (v : GView) (P : Nat → Nat) (i j : Nat) : Prop := i < v.rows.eval P ∧ j < v.cols.eval P

instance (v : GView) (P : Nat → Nat) (i j : Nat) : Decidable (v.Inb P i j) := by
  unfold Inb; infer_instance

/-- Local tile element `(i, j)` (of an `R × C` tile at `(r0, c0)`) hitting flat index `n`. -/
def hit (v : GView) (P : Nat → Nat) (bx by_ r0 c0 R C n : Nat) : Option (Nat × Nat) :=
  firstHit (fun i => firstHit (fun j =>
    if v.Inb P (r0 + i) (c0 + j) ∧ v.elem P bx by_ (r0 + i) (c0 + j) = n then some (i, j) else none) C) R

end GView

/-- Double search finds the unique hit. -/
theorem firstHit2_unique {α : Type} (f : Nat → Nat → Option α) (R C r c : Nat) (x : α)
    (hr : r < R) (hc : c < C) (hx : f r c = some x)
    (hother : ∀ i j, i < R → j < C → (i ≠ r ∨ j ≠ c) → f i j = none) :
    firstHit (fun i => firstHit (fun j => f i j) C) R = some x :=
  firstHit_unique _ r x
    (firstHit_unique _ c x hx C hc (fun j hj hjc => hother r j hr hj (Or.inr hjc))) R hr
    (fun i hi hir => firstHit_none _ C (fun j hj => hother i j hi hj (Or.inl hir)))

/-- Double search misses. -/
theorem firstHit2_none {α : Type} (f : Nat → Nat → Option α) (R C : Nat)
    (h : ∀ i j, i < R → j < C → f i j = none) :
    firstHit (fun i => firstHit (fun j => f i j) C) R = none :=
  firstHit_none _ R (fun i hi => firstHit_none _ C (fun j hj => h i j hi hj))

/-- Row-major injectivity. -/
theorem rowMajor_inj {W i j i' j' : Nat} (hj : j < W) (hj' : j' < W) (h : i * W + j = i' * W + j') :
    i = i' ∧ j = j' := by
  have hW : 0 < W := by omega
  have h1 : (i * W + j) / W = i := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hW, Nat.div_eq_of_lt hj, Nat.zero_add]
  have h2 : (i' * W + j') / W = i' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hW, Nat.div_eq_of_lt hj', Nat.zero_add]
  have hi : i = i' := by rw [← h1, ← h2, h]
  subst hi
  exact ⟨rfl, by omega⟩

namespace GView

theorem hit_some (V : GView) (P : Nat → Nat) (bx by_ r0 c0 R C n : Nat) (ij : Nat × Nat)
    (h : V.hit P bx by_ r0 c0 R C n = some ij) :
    ij.1 < R ∧ ij.2 < C ∧ V.Inb P (r0 + ij.1) (c0 + ij.2) ∧
      V.elem P bx by_ (r0 + ij.1) (c0 + ij.2) = n := by
  obtain ⟨i, hi, hf⟩ := firstHit_some _ R ij h
  obtain ⟨j, hj, hg⟩ := firstHit_some _ C ij hf
  by_cases hc : V.Inb P (r0 + i) (c0 + j) ∧ V.elem P bx by_ (r0 + i) (c0 + j) = n
  · rw [if_pos hc] at hg; cases hg; exact ⟨hi, hj, hc.1, hc.2⟩
  · rw [if_neg hc] at hg; cases hg

theorem hit_elem (V : GView) (P : Nat → Nat) (bx by_ r0 c0 R C r c : Nat) (hr : r < R) (hc : c < C)
    (hin : V.Inb P (r0 + r) (c0 + c))
    (inj : ∀ i j, i < R → j < C → V.Inb P (r0 + i) (c0 + j) →
      V.elem P bx by_ (r0 + i) (c0 + j) = V.elem P bx by_ (r0 + r) (c0 + c) → i = r ∧ j = c) :
    V.hit P bx by_ r0 c0 R C (V.elem P bx by_ (r0 + r) (c0 + c)) = some (r, c) := by
  unfold GView.hit
  apply firstHit2_unique _ R C r c (r, c) hr hc (by rw [if_pos ⟨hin, rfl⟩])
  intro i j hi hj hne
  rw [if_neg]
  rintro ⟨hin', he⟩
  obtain ⟨rfl, rfl⟩ := inj i j hi hj hin' he
  rcases hne with h | h <;> exact h rfl

theorem hit_none (V : GView) (P : Nat → Nat) (bx by_ r0 c0 R C n : Nat)
    (h : ∀ i j, i < R → j < C → V.Inb P (r0 + i) (c0 + j) → V.elem P bx by_ (r0 + i) (c0 + j) ≠ n) :
    V.hit P bx by_ r0 c0 R C n = none := by
  unfold GView.hit
  apply firstHit2_none
  intro i j hi hj
  rw [if_neg]
  rintro ⟨hin, he⟩
  exact h i j hi hj hin he

end GView

/-- Log the writes of an `R × C` tile `T` at `(r0, c0)` of view `V`. -/
def logWrite (out : Nat → Nat → Option Word) (V : GView) (P : Nat → Nat) (bx by_ r0 c0 R C : Nat)
    (T : Nat → Nat → Word) : Nat → Nat → Option Word := fun b n =>
  if b = V.buf then
    match V.hit P bx by_ r0 c0 R C n with
    | some ij => some (T ij.1 ij.2)
    | none => out b n
  else out b n

/-- Iterated execution `f 0; f 1; …; f (n-1)`. -/
def iterN {α : Type} (f : Nat → α → Option α) : Nat → α → Option α
  | 0, s => some s
  | n + 1, s => (iterN f n s).bind (f n)

/-- Butterfly reduction tree over `2^k` elements (lane `i`'s view); `wordButterfly` for word ops. -/
def bfly (comb : Word → Word → Word) (f : Nat → Word) : Nat → Nat → Word
  | 0, i => f i
  | s + 1, i => comb (bfly comb f s (i ^^^ 2 ^ s)) (bfly comb f s i)

section Sem

variable (M : ElemModel) [HwFp]

namespace Prog

variable (p : Prog)

/-- Shape of an on-chip location. -/
def locShape : Loc → Option (Nat × Nat)
  | .sh s => p.shared[s]?.map fun b => (b.rows, b.cols)
  | .fr f => p.frags[f]?.map fun b => (b.rows, b.cols)
  | _ => none

/-- Dtype of a location. -/
def locDt : Loc → Option DType
  | .sh s => p.shared[s]?.map (·.dt)
  | .fr f => p.frags[f]?.map (·.dt)
  | .view v _ _ | .gather v _ _ _ _ => p.views[v]?.bind fun V => p.bufs[V.buf]?.map (·.dt)

/-- A view and its buffer. -/
def viewBuf (v : Nat) : Option (GView × GBuf) :=
  p.views[v]?.bind fun V => p.bufs[V.buf]?.map fun B => (V, B)

/-- Shape of a copy: the destination's if on chip, else the source's. -/
def copyShape (src dst : Loc) : Option (Nat × Nat) :=
  match p.locShape dst with
  | some s => some s
  | none => p.locShape src

end Prog

/-- Value of an element-wise operand at tile element `(i, j)`. Vector fragments (`R × 1`,
`1 × C`) are **lane-indexed**: a copy into a vector fragment replicates its column / row (`repl`),
a `reduce` stores the reduction of the row (column) in every lane — **lane-free**: the butterfly
tree order of lane `0`, with the canonical NaN for the `f32` maximum (`RedOp.finish`) — so a
broadcast operand (`.row` / `.col`, typed `R × 1` / `1 × C` by `BcastOk`) reads the same value at
every element `(i, j)` of the row (column). -/
def opRead (E : Env) (st : BState) (i j : Nat) : Operand → Word
  | .fr f _ => (st.fr f).getD (fun _ _ => 0) i j
  | .scalar k => E.L.scalars k
  | .lit w => w

/-- Replication of an `R × C` tile written into a fragment: a single row (`R = 1`) / column
(`C = 1`) is replicated over all rows / columns (vector fragments are lane-indexed). -/
def repl (R C : Nat) (T : Tile) : Tile :=
  fun i j => T (if R = 1 then 0 else i) (if C = 1 then 0 else j)

@[simp] theorem repl_const (R C : Nat) (w : Word) : repl R C (fun _ _ => w) = fun _ _ => w := rfl

/-- The fragment operands are initialised. -/
def Operand.ready (st : BState) : Operand → Bool
  | .fr f _ => (st.fr f).isSome
  | _ => true

def RedOp.comb : RedOp → Word → Word → Word
  | .word op => op.combine
  | .fmax => fun partner cur => f32Max partner cur

/-- Canonical NaN: every NaN becomes the default quiet NaN `0x7FC00000`. -/
def canonNaN (w : Word) : Word := if f32IsNan w then 0x7FC00000#32 else w

/-- Final step of a reduction: the `f32` maximum is canonicalised (its butterfly returns one of
its NaN operands, so only the payload of a NaN result depends on the evaluation order; after
`canonNaN` the result is the same for every lane); word reductions are unchanged. -/
def RedOp.finish : RedOp → Word → Word
  | .fmax => canonNaN
  | .word _ => id

def Cond.holds (E : Env) (st : BState) : Cond → Prop
  | .le a b => a.eval E.bx E.by_ st.it ≤ b.eval E.bx E.by_ st.it
  | .lt a d => a.eval E.bx E.by_ st.it < d.eval E.L.P

instance (E : Env) (st : BState) (c : Cond) : Decidable (c.holds E st) := by
  cases c <;> unfold Cond.holds <;> infer_instance

/-- Read an `R × C` tile from a location. -/
def readLoc (p : Prog) (E : Env) (st : BState) (mask : Bool) (R C : Nat) : Loc → Option Tile
  | .sh s => st.sh s
  | .fr f => st.fr f
  | .view v r c =>
      match p.viewBuf v with
      | none => none
      | some (V, B) =>
          let r0 := r.eval E.bx E.by_ st.it
          let c0 := c.eval E.bx E.by_ st.it
          if B.role = .input ∧ (mask = true ∨ (r0 + R ≤ V.rows.eval E.L.P ∧ c0 + C ≤ V.cols.eval E.L.P))
          then some fun i j =>
            if V.Inb E.L.P (r0 + i) (c0 + j) then E.L.G V.buf (V.elem E.L.P E.bx E.by_ (r0 + i) (c0 + j)) else 0
          else none
  | .gather v idx ir ic c =>
      match p.viewBuf v, p.viewBuf idx with
      | some (V, B), some (X, BX) =>
          let ir0 := ir.eval E.bx E.by_ st.it
          let ic0 := ic.eval E.bx E.by_ st.it
          let c0 := c.eval E.bx E.by_ st.it
          let row : Nat → Nat := fun i => (E.L.G X.buf (X.elem E.L.P E.bx E.by_ (ir0 + i) ic0)).toNat
          if B.role = .input ∧ BX.role = .input ∧ ir0 + R ≤ X.rows.eval E.L.P ∧
              ic0 < X.cols.eval E.L.P ∧
              (mask = true ∨ (c0 + C ≤ V.cols.eval E.L.P ∧ ∀ i, i < R → row i < V.rows.eval E.L.P))
          then some fun i j =>
            if V.Inb E.L.P (row i) (c0 + j) then E.L.G V.buf (V.elem E.L.P E.bx E.by_ (row i) (c0 + j)) else 0
          else none
      | _, _ => none

/-- Write an `R × C` tile to a location. -/
def writeLoc (p : Prog) (E : Env) (st : BState) (mask : Bool) (R C : Nat) (T : Tile) :
    Loc → Option BState
  | .sh s => if s < p.shared.length then some { st with sh := upd st.sh s (some T) } else none
  | .fr f => if f < p.frags.length then some { st with fr := upd st.fr f (some (repl R C T)) } else none
  | .view v r c =>
      match p.viewBuf v with
      | none => none
      | some (V, B) =>
          let r0 := r.eval E.bx E.by_ st.it
          let c0 := c.eval E.bx E.by_ st.it
          if B.role = .output ∧ (mask = true ∨ (r0 + R ≤ V.rows.eval E.L.P ∧ c0 + C ≤ V.cols.eval E.L.P))
          then some { st with out := logWrite st.out V E.L.P E.bx E.by_ r0 c0 R C T }
          else none
  | .gather .. => none

/-- **Reference semantics of one workgroup.** -/
def exec (p : Prog) (E : Env) : Stmt → BState → Option BState
  | .skip, st => some st
  | .barrier, st => some st
  | .seq a b, st => (exec p E a st).bind (exec p E b)
  | .loop it trips _ body, st =>
      iterN (fun i s => exec p E body { s with it := upd s.it it i }) (trips.eval E.L.P) st
  | .ite c t e, st => if c.holds E st then exec p E t st else exec p E e st
  | .copy src dst mask, st =>
      match p.copyShape src dst, p.locDt src, p.locDt dst with
      | some (R, C), some ds, some dd =>
          (readLoc p E st mask R C src).bind fun T =>
            writeLoc p E st mask R C (fun i j => M.cvt ds dd (T i j)) dst
      | _, _, _ => none
  | .fill dst w, st =>
      match p.locShape dst with
      | some (R, C) => writeLoc p E st false R C (fun _ _ => w) dst
      | none => none
  | .gemm a b c, st =>
      match p.locShape a, p.locShape b, p.locDt a, p.locDt b, p.frags[c]? with
      | some (Ma, K), some (Nb, _), some da, some db, some Fc =>
          match readLoc p E st false Ma K a, readLoc p E st false Nb K b, st.fr c with
          | some A, some B, some Cv =>
              some { st with fr := upd st.fr c (some fun i j =>
                (List.range (K / 16)).foldl (fun acc t =>
                  M.mma da db Fc.dt (fun k => A i (16 * t + k.val)) (fun k => B j (16 * t + k.val)) acc)
                  (Cv i j)) }
          | _, _, _ => none
      | _, _, _, _, _ => none
  | .map dst e ops, st =>
      match p.frags[dst]? with
      | some Fd =>
          if ops.all (Operand.ready st) then
            some { st with fr := upd st.fr dst (some fun i j =>
              e.eval (Nat.log2 Fd.cols) (fun k j' => opRead E st i j' (ops.getD k (.lit 0)))
                E.L.scalars j) }
          else none
      | none => none
  | .epi f e, st =>
      match st.fr f with
      | some T => some { st with fr := upd st.fr f (some fun i j => e.eval E.L.scalars (T i j)) }
      | none => none
  | .reduce dst src op dim scratch, st =>
      match p.frags[src]?, p.frags[dst]?, st.fr src with
      | some Fs, some _, some S =>
          let T : Tile := match dim with
            | .rows => fun i _ => op.finish (bfly op.comb (fun j' => S i j') (Nat.log2 Fs.cols) 0)
            | .cols => fun _ j => op.finish (bfly op.comb (fun i' => S i' j) (Nat.log2 Fs.rows) 0)
          let st1 := { st with fr := upd st.fr dst (some T) }
          match scratch with
          | none => some st1
          | some s => some { st1 with sh := upd st1.sh s none }
      | _, _, _ => none

/-- Run of block `(bx, by)` from the empty state. -/
def blockRun (p : Prog) (L : Launch) (bx by_ : Nat) : Option BState :=
  exec M p ⟨L, bx, by_⟩ p.body BState.init

/-- The blocks of a `gx × gy` grid, row-major. -/
def blocks (gx gy : Nat) : List (Nat × Nat) :=
  (List.range gy).flatMap fun y => (List.range gx).map fun x => (x, y)

/-- Overlay a write log on a memory. -/
def overlay (G : Nat → Nat → Word) (out : Nat → Nat → Option Word) : Nat → Nat → Word :=
  fun b n => (out b n).getD (G b n)

/-- **Grid semantics**: the final global memory (block write logs over the launch memory). -/
def gridRun (p : Prog) (L : Launch) : Option (Nat → Nat → Word) :=
  (blocks (p.gridX.eval L.P) (p.gridY.eval L.P)).foldlM
    (fun mem b => (blockRun M p L b.1 b.2).map fun st => overlay mem st.out) L.G

/-- No two blocks of the grid write the same global element. -/
def GridDisjoint (p : Prog) (L : Launch) : Prop :=
  ∀ b₁ ∈ blocks (p.gridX.eval L.P) (p.gridY.eval L.P), ∀ b₂ ∈ blocks (p.gridX.eval L.P) (p.gridY.eval L.P),
    b₁ ≠ b₂ → ∀ s₁ s₂, blockRun M p L b₁.1 b₁.2 = some s₁ → blockRun M p L b₂.1 b₂.2 = some s₂ →
      ∀ buf n, s₁.out buf n = none ∨ s₂.out buf n = none

/-- The grid semantics is defined: every block runs and the blocks' writes are disjoint. -/
def GridDefined (p : Prog) (L : Launch) : Prop :=
  (∃ m, gridRun M p L = some m) ∧ GridDisjoint M p L

end Sem

end OpLean.TileLang
