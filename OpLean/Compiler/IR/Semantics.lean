/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.MatrixEval

/-!
# The IR: unified state and reference interpreter (`OpLean.Compiler.IR.Semantics`)

The IR is `HStmt` (`OpLean.High.StrongIR`), run by an `HKernel` with `NW` waves of 32 lanes.
This file gives it ONE executable reference semantics over ONE state:

* `TState NW` — HBM, LDS, workgroup ids, tensor pointers, `u32` parameters, loop counters, and ONE
  VGPR-indexed register file `regs` per wave and lane. A scalar tile register `r` is VGPR
  `8 + 4 r` (`sReg`), a matrix fragment / accumulator lives at `tileRegBase` (`8 + 4 (r % 40)`
  resp. `16 + 8 (r % 28)` — the physical map of the lowering).
* `HStmt.run hk NW : HStmt → TState NW → Option (TState NW)` — a deterministic tile-level
  lock-step interpreter of every construct: scalar tiles (full and predicated tails), maps,
  butterfly reductions through LDS, matrix HBM tiles (hoisted / unhoisted row modes), WMMA,
  LDS staging and packing, row reductions, `forLoop`, `pipelinedLoop` (loop-carried state),
  `condBranch`, `syncThreads` (a no-op at this level). `none` = 32-bit address overflow,
  inconsistent loop counter, or a statement without meaning (non-`b32` scalar width, tails with
  more than one wave).

Each leaf clause is literally the state update of the existing judgment rule for that construct;
one-wave kernels use the single-wave clauses (the one-wave lowering interprets neither matrix
layouts nor wave selectors), multi-wave kernels the workgroup clauses.

Embeddings of the four judgment states: `TState.toMat` (`HWgMatrixState`), `TState.toWaveMat`
(`HMatrixState`), `TState.toWg` (`HWgState`), single-wave scalar in `OpLean.Compiler.IR.Scalar`.
Agreement with the matrix judgments (proved once): `run_eq_wgEval`, `run_eq_waveEval`.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

-- ===========================================================================
-- 1. The unified state
-- ===========================================================================

/-- **The unified IR state** of a workgroup of `NW` waves of 32 lanes. -/
structure TState (NW : Nat) where
  hbm : BitVec 64 → BitVec 32
  lds : Nat → BitVec 32
  wgX : Nat
  wgY : Nat
  wgZ : Nat
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  loopIters : Nat → BitVec 32
  loopLims : Nat → BitVec 32
  regs : Fin NW → Fin 32 → Nat → BitVec 32

/-- VGPR of scalar tile register `r`. -/
@[inline] def sReg (r : Nat) : Nat := 8 + 4 * r

/-- Write one word per lane into scalar tile register `id`. -/
@[inline] def setSReg {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (id : Nat)
    (v : Fin NW → Fin 32 → BitVec 32) : Fin NW → Fin 32 → Nat → BitVec 32 :=
  fun w l i => if i = sReg id then v w l else regs w l i

/-- Canonical lane-ordered multi-wave HBM write (first lane in wave-major order wins). -/
def wgWriteLanes {NW : Nat} (hbm : BitVec 64 → BitVec 32) (adr : Fin NW → Fin 32 → BitVec 64)
    (val : Fin NW → Fin 32 → BitVec 32) : BitVec 64 → BitVec 32 :=
  fun a =>
    match (List.finRange NW).findSome?
        (fun w => ((List.finRange 32).find? (fun l => adr w l == a)).map (val w)) with
    | some v => v
    | none => hbm a

namespace TState

variable {NW : Nat}

/-- Scalar tile-register view. -/
@[inline] def tregs (t : TState NW) : Fin NW → Fin 32 → Nat → BitVec 32 :=
  fun w l r => t.regs w l (sReg r)

/-- Loop-counter increment. -/
@[inline] def incr (iterId : Nat) (t : TState NW) : TState NW :=
  { t with loopIters := bvSetIdx t.loopIters (iterId % 18) (t.loopIters iterId + 1#32) }

/-- Embedding into the multi-wave matrix state. -/
@[inline] def toMat (t : TState NW) : HWgMatrixState NW :=
  { hbm := t.hbm, «lds» := t.lds, wgX := t.wgX, wgY := t.wgY, ptrs := t.ptrs, u32s := t.u32s,
    loopIters := t.loopIters, loopLims := t.loopLims, vregs := t.regs }

/-- Write back a multi-wave matrix state (keeps `wgZ`). -/
@[inline] def ofMat (t : TState NW) (m : HWgMatrixState NW) : TState NW :=
  { t with
    hbm := m.hbm, «lds» := m.lds, wgX := m.wgX, wgY := m.wgY, ptrs := m.ptrs,
    u32s := m.u32s, loopIters := m.loopIters, loopLims := m.loopLims, regs := m.vregs }

/-- Embedding into the multi-wave scalar state (`W = 32`). -/
@[inline] def toWg (t : TState NW) : HWgState NW 32 :=
  ⟨t.hbm, t.lds, t.wgX, t.ptrs, t.u32s, t.tregs⟩

theorem toMat_ofMat (t : TState NW) (m : HWgMatrixState NW) : (t.ofMat m).toMat = m := by
  cases m; rfl

theorem ofMat_ofMat (t : TState NW) (m m' : HWgMatrixState NW) :
    (t.ofMat m).ofMat m' = t.ofMat m' := rfl

theorem ofMat_toMat (t : TState NW) : t.ofMat t.toMat = t := by cases t; rfl

theorem incr_ofMat (t : TState NW) (m : HWgMatrixState NW) (iterId : Nat) :
    (t.ofMat m).incr iterId = t.ofMat (wgIncr iterId m) := rfl

theorem ofMat_ofMat_fun (t : TState NW) (m : HWgMatrixState NW) :
    (t.ofMat m).ofMat = t.ofMat := rfl

@[simp] theorem ofMat_loopIters (t : TState NW) (m : HWgMatrixState NW) :
    (t.ofMat m).loopIters = m.loopIters := rfl

/-- Embedding of a one-wave state into the single-wave matrix state. -/
@[inline] def toWaveMat (t : TState 1) : HMatrixState :=
  { hbm := t.hbm, «lds» := t.lds, wgX := t.wgX, wgY := t.wgY, ptrs := t.ptrs, u32s := t.u32s,
    loopIters := t.loopIters, loopLims := t.loopLims, vregs := t.regs 0 }

/-- Write back a single-wave matrix state. -/
@[inline] def ofWaveMat (t : TState 1) (m : HMatrixState) : TState 1 :=
  { t with
    hbm := m.hbm, «lds» := m.lds, wgX := m.wgX, wgY := m.wgY, ptrs := m.ptrs,
    u32s := m.u32s, loopIters := m.loopIters, loopLims := m.loopLims, regs := fun _ => m.vregs }

theorem toWaveMat_ofWaveMat (t : TState 1) (m : HMatrixState) : (t.ofWaveMat m).toWaveMat = m := by
  cases m; rfl

theorem ofWaveMat_ofWaveMat (t : TState 1) (m m' : HMatrixState) :
    (t.ofWaveMat m).ofWaveMat m' = t.ofWaveMat m' := rfl

theorem ofWaveMat_toWaveMat (t : TState 1) : t.ofWaveMat t.toWaveMat = t := by
  cases t with
  | mk h ld x y z p u li ll r =>
    simp only [ofWaveMat, toWaveMat, TState.mk.injEq, true_and]
    funext w
    rw [Subsingleton.elim w 0]
    

theorem incr_ofWaveMat (t : TState 1) (m : HMatrixState) (iterId : Nat) :
    (t.ofWaveMat m).incr iterId = t.ofWaveMat (waveIncr iterId m) := rfl

theorem ofWaveMat_ofWaveMat_fun (t : TState 1) (m : HMatrixState) :
    (t.ofWaveMat m).ofWaveMat = t.ofWaveMat := rfl

@[simp] theorem ofWaveMat_loopIters (t : TState 1) (m : HMatrixState) :
    (t.ofWaveMat m).loopIters = m.loopIters := rfl

end TState

-- ===========================================================================
-- 2. Leaf semantics
-- ===========================================================================

section Leaves

variable [OpLean.Lang.HwFp]

/-- Butterfly input of a multi-wave scalar reduction (wave-major lane order). -/
@[inline] def wgReduceInput {NW : Nat} (t : TState NW) (src : Nat) : Nat → BitVec 32 :=
  fun idx =>
    if hw : idx / 32 < NW then t.tregs ⟨idx / 32, hw⟩ ⟨idx % 32, Nat.mod_lt _ (by omega)⟩ src
    else 0#32

/-- Address of word `e · cta + t` of the row tile at row `wgY` (row stride `rowStride` words) of
the tensor at `ptr`: the byte offset is 32-bit arithmetic, exactly as the lowering computes it
(`v[2] = 4 · (wg_id_y · rowStride + e · cta + t)` mod `2^32`, zero-extended onto the 64-bit
pointer). -/
@[inline] def rowAddr (ptr : BitVec 64) (wgY rowStride cta e t : Nat) : BitVec 64 :=
  ptr + (BitVec.ofNat 32 (4 * (wgY * rowStride + e * cta + t))).zeroExtend 64

/-- Register file after a row load of elements `e, …, e+n-1`: element `e` of lane `(w, l)` (word
`e · 32 NW + 32 w + l` of the row) into scalar tile register `dst + e`. -/
def rowLoadRegs {NW : Nat} (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64) (wgY rowStride dst : Nat) :
    (Fin NW → Fin 32 → Nat → BitVec 32) → Nat → Nat → (Fin NW → Fin 32 → Nat → BitVec 32)
  | regs, _, 0 => regs
  | regs, e, n + 1 => rowLoadRegs hbm ptr wgY rowStride dst
      (setSReg regs (dst + e) (fun w l => hbm (rowAddr ptr wgY rowStride (NW * 32) e (w.val * 32 + l.val))))
      (e + 1) n

/-- HBM after a row store of elements `e, …, e+n-1` (each element one lane-ordered workgroup
write, from scalar tile register `src + e`). -/
def rowStoreHbm {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (ptr : BitVec 64)
    (wgY rowStride src : Nat) : (BitVec 64 → BitVec 32) → Nat → Nat → (BitVec 64 → BitVec 32)
  | hbm, _, 0 => hbm
  | hbm, e, n + 1 => rowStoreHbm regs ptr wgY rowStride src
      (wgWriteLanes hbm (fun w l => rowAddr ptr wgY rowStride (NW * 32) e (w.val * 32 + l.val))
        (fun w l => regs w l (sReg (src + e)))) (e + 1) n

/-- Multi-wave leaf clauses (`NW ≥ 2`): scalar tile clauses of `HWgExec`, row tiles
(`loadRows` / `storeRows`), matrix clauses of `HWgMatrixExecWP` (through `wgEval`). -/
def wgLeaf (hk : HKernel) (NW : Nat) : HStmt → TState NW → Option (TState NW)
  | .loadTile dst tid _ _ .b32, t =>
      some { t with regs := setSReg t.regs dst.id (fun w l =>
        t.hbm (hElemAddr64 (t.ptrs tid) t.wgX (NW * 32) 0 (w.val * 32 + l.val))) }
  | .storeTile src tid _ _ .b32, t =>
      some { t with
        hbm := wgWriteLanes t.hbm
          (fun w l => hElemAddr64 (t.ptrs tid) t.wgX (NW * 32) 0 (w.val * 32 + l.val))
          (fun w l => t.tregs w l src.id) }
  | .tileMap dst op srcs _, t =>
      some { t with regs := setSReg t.regs dst.id (fun w l =>
        let r0 := srcs[0]?.getD dst
        let r1 := srcs[1]?.getD r0
        let r2 := srcs[2]?.getD r1
        evalHMapWord op (t.tregs w l r0.id) (t.tregs w l r1.id) (t.tregs w l r2.id)) }
  | .tileReduce dst src kind _ stages, t =>
      some { t with
        «lds» := fun a =>
          if a % 4 == 0 && a / 4 < NW * 32 then
            butterflyTree kind (wgReduceInput t src.id) (max 1 stages) (a / 4)
          else t.lds a
        regs := setSReg t.regs dst.id (fun w l =>
          butterflyTree kind (wgReduceInput t src.id) (max 1 stages) (w.val * 32 + l.val)) }
  | .loadRows dst tid rowStride elems, t =>
      some { t with regs := rowLoadRegs t.hbm (t.ptrs tid) t.wgY rowStride dst.id t.regs 0 elems }
  | .storeRows src tid rowStride elems, t =>
      some { t with hbm := rowStoreHbm t.regs (t.ptrs tid) t.wgY rowStride src.id t.hbm 0 elems }
  | s, t => (wgEval hk NW s t.toMat).map t.ofMat

/-- Butterfly input of a single-wave scalar reduction. -/
@[inline] def waveReduceInput (t : TState 1) (src : Nat) : Nat → BitVec 32 :=
  fun idx => if hidx : idx < 32 then t.tregs 0 ⟨idx, hidx⟩ src else 0#32

/-- Single-wave leaf clauses: scalar clauses of `HExec` (incl. predicated tails), matrix clauses
of `HMatrixExecWP` (through `waveEval`). -/
def waveLeaf (hk : HKernel) : HStmt → TState 1 → Option (TState 1)
  | .loadTile dst tid _ _ .b32, t =>
      some { t with regs := setSReg t.regs dst.id (fun _ l =>
        t.hbm (hElemAddr64 (t.ptrs tid) t.wgX hk.ctaThreads 0 l.val)) }
  | .storeTile src tid _ _ .b32, t =>
      some { t with
        hbm := bvWriteLanes t.hbm
          (fun l : Fin 32 => hElemAddr64 (t.ptrs tid) t.wgX hk.ctaThreads 0 l.val)
          (fun l => t.tregs 0 l src.id) }
  | .tileMap dst op srcs _, t =>
      some { t with regs := setSReg t.regs dst.id (fun _ l =>
        let r0 := srcs[0]?.getD dst
        let r1 := srcs[1]?.getD r0
        let r2 := srcs[2]?.getD r1
        evalHMapWord op (t.tregs 0 l r0.id) (t.tregs 0 l r1.id) (t.tregs 0 l r2.id)) }
  | .tileReduce dst src kind _ stages, t =>
      some { t with
        «lds» := fun a =>
          if a % 4 == 0 && a / 4 < hk.ctaThreads then
            butterflyTree kind (waveReduceInput t src.id) (max 1 stages) (a / 4)
          else t.lds a
        regs := setSReg t.regs dst.id (fun _ l =>
          butterflyTree kind (waveReduceInput t src.id) (max 1 stages) l.val) }
  | .loadTileTail dst tid lenParamId blockSize padVal, t =>
      some { t with
        «lds» := tailLoadLds t.lds t.hbm (t.ptrs tid) t.wgX blockSize
          (t.u32s lenParamId).toNat 0 padVal
        regs := setSReg t.regs dst.id (fun _ l =>
          if t.wgX * blockSize + l.val < (t.u32s lenParamId).toNat then
            t.hbm (hElemAddr64 (t.ptrs tid) t.wgX blockSize 0 l.val)
          else BitVec.ofNat 32 padVal) }
  | .storeTileTail src tid lenParamId blockSize, t =>
      some { t with
        «lds» := tailStoreLds t.lds (t.tregs 0) src.id t.wgX blockSize (t.u32s lenParamId).toNat
        hbm := tailWriteHbm t.hbm (t.ptrs tid) t.wgX blockSize (t.u32s lenParamId).toNat 0
          (fun l => t.tregs 0 l src.id) }
  | s, t => (waveEval hk s t.toWaveMat).map t.ofWaveMat

/-- Leaf semantics: single-wave clauses for one wave, workgroup clauses for `NW ≥ 2`. -/
def leafStep (hk : HKernel) : (NW : Nat) → HStmt → TState NW → Option (TState NW)
  | 0, _, _ => none
  | 1, s, t => waveLeaf hk s t
  | n + 2, s, t => wgLeaf hk (n + 2) s t

end Leaves

end OpLean.Compiler.IR

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.Compiler.Language OpLean.Compiler.IR

variable [OpLean.Lang.HwFp]

/-- **The reference interpreter of the IR** (see the module docstring). -/
def HStmt.run (hk : HKernel) (NW : Nat) : HStmt → TState NW → Option (TState NW)
  | .skip, t => some t
  | .syncThreads, t => some t
  | .seq a b, t => (HStmt.run hk NW a t).bind (HStmt.run hk NW b)
  | .parGrid _ _ _ body, t => HStmt.run hk NW body t
  | .condBranch _ condId th el, t =>
      if t.u32s condId ≠ 0#32 then HStmt.run hk NW th t else HStmt.run hk NW el t
  | .forLoop _ iterId trips body, t =>
      let n := (evalPipelinedLoopLim hk.u32Params t.u32s trips).toNat
      let t0 := { t with
        loopIters := bvSetIdx t.loopIters (iterId % 18) 0#32
        loopLims := bvSetIdx t.loopLims (iterId % 18) (BitVec.ofNat 32 n) }
      match loopRun (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          (HStmt.run hk NW body s).map (TState.incr iterId) else none) n t0 with
      | some sN => if sN.loopIters iterId = BitVec.ofNat 32 n then some sN else none
      | none => none
  | .pipelinedLoop _ iterId _ prolog s0 s1 epilog, t =>
      if t.loopIters iterId = 0#32 then
        let n := (t.loopLims iterId).toNat
        match HStmt.run hk NW prolog t with
        | none => none
        | some sP =>
            match loopRun (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
                ((HStmt.run hk NW s0 s).bind (HStmt.run hk NW s1)).map (TState.incr iterId)
                else none) n sP with
            | some sN =>
                if sN.loopIters iterId = BitVec.ofNat 32 n then HStmt.run hk NW epilog sN else none
            | none => none
      else none
  | s, t => leafStep hk NW s t

end OpLean.High

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

-- ===========================================================================
-- 3. Launch state and reference semantics of a kernel
-- ===========================================================================

/-- Initial IR state of a workgroup launch: launch HBM, zero LDS and registers, loop limits
from the `u32` parameters. -/
def TState.init (hk : HKernel) (NW : Nat) (hbm : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (wgX wgY wgZ : Nat) : TState NW :=
  { hbm := hbm, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, wgZ := wgZ,
    ptrs := ptrs, u32s := u32s, loopIters := fun _ => 0#32,
    loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32),
    regs := fun _ _ _ => 0#32 }

-- ===========================================================================
-- 4. Agreement with the matrix judgments
-- ===========================================================================

/-- Static fragment of the single-wave matrix judgment. -/
def waveMatFragment : HStmt → Bool
  | .skip | .syncThreads | .tileZero _ | .loadMatrixTile .. | .stageToSmem ..
  | .loadFromSmem .. | .tileContract .. | .storeMatrixTile .. => true
  | .seq a b => waveMatFragment a && waveMatFragment b
  | .parGrid _ _ _ b => waveMatFragment b
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      waveMatFragment p && waveMatFragment s0 && waveMatFragment s1 && waveMatFragment e
  | _ => false

/-- Iteration commutes with a projection / write-back pair. -/
theorem loopRun_map {α β : Type} (p : α → β) (e : α → β → α) (F : Nat → α → Option α)
    (G : Nat → β → Option β) (hpe : ∀ x m, p (e x m) = m) (hee : ∀ x m m', e (e x m) m' = e x m')
    (hep : ∀ x, e x (p x) = x) (hF : ∀ i x, F i x = (G i (p x)).map (e x)) :
    ∀ n x, loopRun F n x = (loopRun G n (p x)).map (e x) := by
  intro n
  induction n with
  | zero => intro x; simp [loopRun, hep]
  | succ n ih =>
      intro x
      rw [loopRun_succ, loopRun_succ, ih x]
      cases loopRun G n (p x) with
      | none => rfl
      | some m =>
          simp only [Option.map_some, Option.bind_some, hF, hpe]
          rw [show e (e x m) = e x from funext (hee x m)]

section Agree

variable [OpLean.Lang.HwFp]

theorem bind_map_ofMat {NW : Nat} (t : TState NW) (o : Option (HWgMatrixState NW))
    (g : HWgMatrixState NW → Option (HWgMatrixState NW)) :
    (o.map t.ofMat).bind (fun x => (g x.toMat).map x.ofMat) = (o.bind g).map t.ofMat := by
  cases o with
  | none => rfl
  | some m => simp only [Option.map_some, Option.bind_some, TState.toMat_ofMat, TState.ofMat_ofMat_fun]

theorem bind_map_ofWaveMat (t : TState 1) (o : Option HMatrixState)
    (g : HMatrixState → Option HMatrixState) :
    (o.map t.ofWaveMat).bind (fun x => (g x.toWaveMat).map x.ofWaveMat) =
      (o.bind g).map t.ofWaveMat := by
  cases o with
  | none => rfl
  | some m =>
      simp only [Option.map_some, Option.bind_some, TState.toWaveMat_ofWaveMat,
        TState.ofWaveMat_ofWaveMat_fun]

/-- **Agreement with the multi-wave matrix judgment** (proved once): on the multi-wave matrix
fragment the reference interpreter is the matrix evaluator `wgEval` (hence, by `wgEval_sound` /
`wgEval_complete`, exactly the judgment `HWgMatrixExecWP`) on the embedded state. -/
theorem run_eq_wgEval (hk : HKernel) (n : Nat) :
    ∀ s : HStmt, wgMatFragment s = true → ∀ t : TState (n + 2),
      s.run hk (n + 2) t = (wgEval hk (n + 2) s t.toMat).map t.ofMat := by
  intro s
  induction s with
  | skip => intro _ t; simp [HStmt.run, wgEval, TState.ofMat_toMat]
  | syncThreads => intro _ t; simp [HStmt.run, wgEval, TState.ofMat_toMat]
  | seq a b iha ihb =>
      intro hf t
      simp only [wgMatFragment, Bool.and_eq_true] at hf
      simp only [HStmt.run, wgEval]
      rw [iha hf.1 t, funext (fun x => ihb hf.2 x), bind_map_ofMat]
  | parGrid tag dims waves body ih =>
      intro hf t
      exact ih hf t
  | forLoop tag iterId trips body ih =>
      intro hf t
      simp only [wgMatFragment] at hf
      simp only [HStmt.run, wgEval]
      rw [loopRun_map TState.toMat TState.ofMat _
        (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          (wgEval hk (n + 2) body s).map (wgIncr iterId) else none)
        TState.toMat_ofMat TState.ofMat_ofMat TState.ofMat_toMat (fun i x => by
          by_cases hc : x.loopIters iterId = BitVec.ofNat 32 i
          · have hc' : x.toMat.loopIters iterId = BitVec.ofNat 32 i := hc
            simp only [hc, hc', ↓reduceIte, ih hf x, Option.map_map, Function.comp_def,
              TState.incr_ofMat]
          · have hc' : ¬ x.toMat.loopIters iterId = BitVec.ofNat 32 i := hc
            simp only [hc, hc', ↓reduceIte, Option.map_none])]
      simp only [TState.toMat]
      generalize loopRun _ _ _ = o
      cases o with
      | none => rfl
      | some m =>
          simp only [Option.map_some]
          by_cases hc : m.loopIters iterId =
              BitVec.ofNat 32 (evalPipelinedLoopLim hk.u32Params t.u32s trips).toNat
          · simp only [TState.ofMat, hc, ↓reduceIte, Option.map_some]
          · simp only [TState.ofMat, hc, ↓reduceIte, Option.map_none]
  | pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog ihP ih0 ih1 ihE =>
      intro hf t
      simp only [wgMatFragment, Bool.and_eq_true] at hf
      obtain ⟨⟨⟨hP, h0⟩, h1⟩, hE⟩ := hf
      simp only [HStmt.run, wgEval]
      by_cases hz : t.loopIters iterId = 0#32
      · have hz' : t.toMat.loopIters iterId = 0#32 := hz
        simp only [hz, hz', ↓reduceIte]
        rw [ihP hP t]
        cases hpr : wgEval hk (n + 2) prolog t.toMat with
        | none => rfl
        | some mP =>
            simp only [Option.map_some]
            rw [loopRun_map TState.toMat TState.ofMat _
              (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
                ((wgEval hk (n + 2) s0 s).bind (wgEval hk (n + 2) s1)).map (wgIncr iterId) else none)
              TState.toMat_ofMat TState.ofMat_ofMat TState.ofMat_toMat (fun i x => by
                by_cases hc : x.loopIters iterId = BitVec.ofNat 32 i
                · have hc' : x.toMat.loopIters iterId = BitVec.ofNat 32 i := hc
                  simp only [hc, hc', ↓reduceIte]
                  rw [ih0 h0 x, funext (fun y => ih1 h1 y), bind_map_ofMat, Option.map_map,
                    Option.map_map]
                  simp only [Function.comp_def, TState.incr_ofMat]
                · have hc' : ¬ x.toMat.loopIters iterId = BitVec.ofNat 32 i := hc
                  simp only [hc, hc', ↓reduceIte, Option.map_none])]
            rw [TState.toMat_ofMat]
            have hlim : t.toMat.loopLims iterId = t.loopLims iterId := rfl
            try rw [hlim]
            generalize loopRun _ _ mP = o
            cases o with
            | none => rfl
            | some mN =>
                simp only [Option.map_some, TState.ofMat_ofMat, TState.ofMat_loopIters]
                by_cases hc : mN.loopIters iterId = BitVec.ofNat 32 (t.loopLims iterId).toNat
                · simp only [hc, ↓reduceIte]
                  rw [ihE hE (t.ofMat mN), TState.toMat_ofMat, TState.ofMat_ofMat_fun]
                · simp only [hc, ↓reduceIte, Option.map_none]
      · have hz' : ¬ t.toMat.loopIters iterId = 0#32 := hz
        simp only [hz, hz', ↓reduceIte, Option.map_none]
  | tileZero => intro _ t; rfl
  | loadMatrixTile => intro _ t; rfl
  | storeMatrixTile => intro _ t; rfl
  | stageToSmem => intro _ t; rfl
  | loadFromSmem => intro _ t; rfl
  | tileMapElem => intro _ t; rfl
  | tileRowReduce16 => intro _ t; rfl
  | tilePackBf16ToSmem => intro _ t; rfl
  | tileContract => intro _ t; rfl
  | condBranch => intro hf; simp [wgMatFragment] at hf
  | loadTile => intro hf; simp [wgMatFragment] at hf
  | storeTile => intro hf; simp [wgMatFragment] at hf
  | loadTileTail => intro hf; simp [wgMatFragment] at hf
  | storeTileTail => intro hf; simp [wgMatFragment] at hf
  | tileMap => intro hf; simp [wgMatFragment] at hf
  | tileReduce => intro hf; simp [wgMatFragment] at hf
  | tileScan => intro hf; simp [wgMatFragment] at hf
  | loadRows => intro hf; simp [wgMatFragment] at hf
  | storeRows => intro hf; simp [wgMatFragment] at hf

/-- **Agreement with the single-wave matrix judgment** (proved once). -/
theorem run_eq_waveEval (hk : HKernel) :
    ∀ s : HStmt, waveMatFragment s = true → ∀ t : TState 1,
      s.run hk 1 t = (waveEval hk s t.toWaveMat).map t.ofWaveMat := by
  intro s
  induction s with
  | skip => intro _ t; simp [HStmt.run, waveEval, TState.ofWaveMat_toWaveMat]
  | syncThreads => intro _ t; simp [HStmt.run, waveEval, TState.ofWaveMat_toWaveMat]
  | seq a b iha ihb =>
      intro hf t
      simp only [waveMatFragment, Bool.and_eq_true] at hf
      simp only [HStmt.run, waveEval]
      rw [iha hf.1 t, funext (fun x => ihb hf.2 x), bind_map_ofWaveMat]
  | parGrid tag dims waves body ih =>
      intro hf t
      exact ih hf t
  | pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog ihP ih0 ih1 ihE =>
      intro hf t
      simp only [waveMatFragment, Bool.and_eq_true] at hf
      obtain ⟨⟨⟨hP, h0⟩, h1⟩, hE⟩ := hf
      simp only [HStmt.run, waveEval]
      by_cases hz : t.loopIters iterId = 0#32
      · have hz' : t.toWaveMat.loopIters iterId = 0#32 := hz
        simp only [hz, hz', ↓reduceIte]
        rw [ihP hP t]
        cases hpr : waveEval hk prolog t.toWaveMat with
        | none => rfl
        | some mP =>
            simp only [Option.map_some]
            rw [loopRun_map TState.toWaveMat TState.ofWaveMat _
              (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
                ((waveEval hk s0 s).bind (waveEval hk s1)).map (waveIncr iterId) else none)
              TState.toWaveMat_ofWaveMat TState.ofWaveMat_ofWaveMat TState.ofWaveMat_toWaveMat
              (fun i x => by
                by_cases hc : x.loopIters iterId = BitVec.ofNat 32 i
                · have hc' : x.toWaveMat.loopIters iterId = BitVec.ofNat 32 i := hc
                  simp only [hc, hc', ↓reduceIte]
                  rw [ih0 h0 x, funext (fun y => ih1 h1 y), bind_map_ofWaveMat, Option.map_map,
                    Option.map_map]
                  simp only [Function.comp_def, TState.incr_ofWaveMat]
                · have hc' : ¬ x.toWaveMat.loopIters iterId = BitVec.ofNat 32 i := hc
                  simp only [hc, hc', ↓reduceIte, Option.map_none])]
            rw [TState.toWaveMat_ofWaveMat]
            have hlim : t.toWaveMat.loopLims iterId = t.loopLims iterId := rfl
            try rw [hlim]
            generalize loopRun _ _ mP = o
            cases o with
            | none => rfl
            | some mN =>
                simp only [Option.map_some, TState.ofWaveMat_ofWaveMat, TState.ofWaveMat_loopIters]
                by_cases hc : mN.loopIters iterId = BitVec.ofNat 32 (t.loopLims iterId).toNat
                · simp only [hc, ↓reduceIte]
                  rw [ihE hE (t.ofWaveMat mN), TState.toWaveMat_ofWaveMat, TState.ofWaveMat_ofWaveMat_fun]
                · simp only [hc, ↓reduceIte, Option.map_none]
      · have hz' : ¬ t.toWaveMat.loopIters iterId = 0#32 := hz
        simp only [hz, hz', ↓reduceIte, Option.map_none]
  | tileZero => intro _ t; rfl
  | loadMatrixTile => intro _ t; rfl
  | storeMatrixTile => intro _ t; rfl
  | stageToSmem => intro _ t; rfl
  | loadFromSmem => intro _ t; rfl
  | tileContract => intro _ t; rfl
  | forLoop => intro hf; simp [waveMatFragment] at hf
  | tileMapElem => intro hf; simp [waveMatFragment] at hf
  | tileRowReduce16 => intro hf; simp [waveMatFragment] at hf
  | tilePackBf16ToSmem => intro hf; simp [waveMatFragment] at hf
  | condBranch => intro hf; simp [waveMatFragment] at hf
  | loadTile => intro hf; simp [waveMatFragment] at hf
  | storeTile => intro hf; simp [waveMatFragment] at hf
  | loadTileTail => intro hf; simp [waveMatFragment] at hf
  | storeTileTail => intro hf; simp [waveMatFragment] at hf
  | tileMap => intro hf; simp [waveMatFragment] at hf
  | tileReduce => intro hf; simp [waveMatFragment] at hf
  | tileScan => intro hf; simp [waveMatFragment] at hf
  | loadRows => intro hf; simp [waveMatFragment] at hf
  | storeRows => intro hf; simp [waveMatFragment] at hf

end Agree

end OpLean.Compiler.IR
