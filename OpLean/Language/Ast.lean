/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Language.Syntax

/-!
# Compiler-Independent Deep GpuProgram AST (OpLean.Language.Ast)

Defines explicit, compiler-independent deep ASTs for GPU kernels with **zero** physical registers,
**zero** lane indices, **zero** LDS byte offsets, and **zero** wait counters, paired with:
1. Pure mathematical denotations (WordExpr.eval, EpilogueAst.eval, GemmKernelAst.evalTile);
2. Fault-aware GpuM Unit execution (WordKernelAst.evalGpuM, GemmKernelAst.evalGpuM) over
   borrowed zero-copy Buffer / MatrixBuf handles; and
3. Proved-once source total-correctness theorems (WordKernelAst.evalGpuM_total,
   GemmKernelAst.evalGpuM_total) preserving all disjoint borrowed HBM slices (PreservesOutside).

The verified automatic compiler in OpLean.Compiler.Language.Compile compiles GpuKernelAst
paired with an external CompileConfig directly down to certified RDNA3 k.emitted binaries
(InflightFtRun vk.emitted + DefUse + VerticalElfCoCertEmitted) with **zero per-kernel
functional proof** and **zero manual hLower**!
-/

@[expose] public section

namespace OpLean.Language

open OpLean.Lang

-- ===========================================================================
-- 1. Word-Level Elementwise + Conditional + Cross-Wave Reduction AST
-- ===========================================================================

/-- Unary elementwise scalar operators on 32-bit words. -/
inductive WordUnOp where
  | exp2
  | rcp
  deriving Repr, DecidableEq, Inhabited

/-- Binary elementwise scalar operators on 32-bit words. -/
inductive WordBinOp where
  | uadd
  | umul
  | uxor
  | fadd
  | fsub
  | fmul
  | fmax
  deriving Repr, DecidableEq, Inhabited

/-- Cross-lane / cross-workgroup butterfly reduction operators. -/
inductive WordRedOp where
  | fsum
  | usum
  deriving Repr, DecidableEq, Inhabited

/-- Composable, register-free expression AST over borrowed input buffers. -/
inductive WordExpr where
  | input (tid : Nat)
  | un (op : WordUnOp) (a : WordExpr)
  | bin (op : WordBinOp) (a b : WordExpr)
  | fma (a b c : WordExpr)
  | reduce (op : WordRedOp) (a : WordExpr)
  | cond (paramIdx : Nat) (t e : WordExpr)
  deriving Repr, DecidableEq, Inhabited

/-- Complete word-family kernel AST (completely independent of wave count & hardware schedule). -/
structure WordKernelAst where
  name : String
  numInputs : Nat
  u32Params : List String := []
  expr : WordExpr
  deriving Repr, DecidableEq

/-- Arbitrarily composable, register-free elementwise epilogue AST for cooperative GEMM.
Parameter index p refers to extra u32 parameter p (stored at kernel arg slot 3 + p,
after K, N, KH). -/
inductive EpilogueAst where
  | id
  | relu
  | exp2
  | square
  | scale (paramIdx : Nat)
  | bias (paramIdx : Nat)
  | clampLo (paramIdx : Nat)
  | seq (e₁ e₂ : EpilogueAst)
  deriving Repr, DecidableEq, Inhabited

/-- Complete cooperative BF16→FP32 GEMM-with-epilogue kernel AST, decoupled from pipeline depth,
hoisting, register allocation, and wait scheduling. -/
structure GemmKernelAst where
  name : String
  extraParams : List String := []
  epilogue : EpilogueAst := .id
  deriving Repr, DecidableEq

/-- Unified compiler-independent GPU kernel AST compiled automatically by
OpLean.Compiler.Language.Compile. -/
inductive GpuKernelAst where
  | word (w : WordKernelAst)
  | gemm (g : GemmKernelAst)
  deriving Repr, DecidableEq

section Semantics

set_option linter.concreteInstances false

variable [HwFp]

/-- Evaluate one unary word operator under [HwFp]. -/
def WordUnOp.eval : WordUnOp → BitVec 32 → BitVec 32
  | .exp2, x => HwFp.exp2 x
  | .rcp, x => HwFp.rcp x

/-- Evaluate one binary word operator under [HwFp]. -/
def WordBinOp.eval : WordBinOp → BitVec 32 → BitVec 32 → BitVec 32
  | .uadd, a, b => a + b
  | .umul, a, b => a * b
  | .uxor, a, b => a ^^^ b
  | .fadd, a, b => f32Add a b
  | .fsub, a, b => f32Sub a b
  | .fmul, a, b => f32Mul a b
  | .fmax, a, b => f32Max a b

/-- Pairwise combine function of a reduction operator. -/
def WordRedOp.combine : WordRedOp → BitVec 32 → BitVec 32 → BitVec 32
  | .fsum, partner, cur => f32Fma partner (natToF32Bits 1) cur
  | .usum, partner, cur => partner + cur

/-- Pure butterfly reduction tree over 2 ^ stages elements (exact XOR-partner tree matching
RDNA3 cross-lane/cross-wave butterfly reduction order). -/
def wordButterfly (op : WordRedOp) (f : Nat → BitVec 32) : Nat → Nat → BitVec 32
  | 0, i => f i
  | s + 1, i =>
      let prev := wordButterfly op f s
      op.combine (prev (i ^^^ (2 ^ s))) (prev i)

/-- Pure mathematical denotation of WordExpr over a workgroup tile of width = 2 ^ stages words. -/
def WordExpr.eval (stages : Nat) (inputs : Nat → Nat → BitVec 32)
    (params : Nat → BitVec 32) : WordExpr → Nat → BitVec 32
  | .input tid, i => inputs tid i
  | .un op a, i => op.eval (a.eval stages inputs params i)
  | .bin op a b, i => op.eval (a.eval stages inputs params i) (b.eval stages inputs params i)
  | .fma a b c, i =>
      f32Fma (a.eval stages inputs params i) (b.eval stages inputs params i) (c.eval stages inputs params i)
  | .reduce op a, i =>
      wordButterfly op (fun idx => a.eval stages inputs params idx) (max 1 stages) i
  | .cond pid t e, i =>
      if params pid ≠ 0#32 then t.eval stages inputs params i else e.eval stages inputs params i

/-- Fault-aware GpuM Unit denotation of a WordKernelAst writing width = 2 ^ stages words
into borrowed output buffer outBuf while preserving all disjoint slices of GpuHeap. -/
def WordKernelAst.evalGpuM (w : WordKernelAst) (stages : Nat)
    (inputs : Nat → Nat → BitVec 32) (params : Nat → BitVec 32)
    (outBuf : Buffer .f32) : GpuM Unit :=
  Gpu.forRange 0 (2 ^ stages) fun idx =>
    Gpu.writeBuf outBuf idx (w.expr.eval stages inputs params idx)

/-- Proved-once source total correctness of WordKernelAst.evalGpuM with frame preservation
outside outBuf (outBuf.PreservesOutside h₀ h). -/
theorem WordKernelAst.evalGpuM_total (w : WordKernelAst) (stages : Nat)
    (inputs : Nat → Nat → BitVec 32) (params : Nat → BitVec 32)
    (outBuf : Buffer .f32) (initArr : Array (BitVec 32)) (h₀ : GpuHeap)
    (hLen : 2 ^ stages ≤ outBuf.len) (hArrLen : initArr.size = outBuf.len) :
    GpuTriple
      (fun h => h = h₀ ∧ outBuf.Contents h initArr)
      (w.evalGpuM stages inputs params outBuf)
      (fun _ h =>
        outBuf.PreservesOutside h₀ h ∧
        ∃ outArr : Array (BitVec 32),
          outBuf.Contents h outArr ∧
          ∃ hsz : outArr.size = outBuf.len,
          ∀ i : Fin (2 ^ stages), outArr[i.val]'(by omega) = w.expr.eval stages inputs params i.val) := by
  let N := 2 ^ stages
  let Inv : Nat → GpuHeap → Prop := fun step h =>
    outBuf.PreservesOutside h₀ h ∧
    ∃ arr : Array (BitVec 32),
      outBuf.Contents h arr ∧
      arr.size = outBuf.len ∧
      ∀ j, j < step → (hj : j < arr.size) → arr[j]'hj = w.expr.eval stages inputs params j
  have hloop := Gpu.forRange_spec 0 N Inv
    (fun idx => Gpu.writeBuf outBuf idx (w.expr.eval stages inputs params idx))
    (fun idx _ hltN => by
      intro h ⟨hfr, arr, hc, hsz, hprev⟩
      have hlt : idx < outBuf.len := Nat.lt_of_lt_of_le hltN hLen
      obtain ⟨⟨⟩, h', hrun, hc', hfrStep⟩ :=
        Gpu.writeBuf_frame_spec outBuf idx (w.expr.eval stages inputs params idx) arr h hlt h ⟨rfl, hc⟩
      refine ⟨(), h', hrun, Buffer.preservesOutside_trans hfr hfrStep,
        arr.set! idx (w.expr.eval stages inputs params idx), hc', ?_, ?_⟩
      · simp [hsz]
      · intro j hj hjSz
        have hjArr : j < arr.size := by simpa [Array.size_set!] using hjSz
        have hidxArr : idx < arr.size := by omega
        by_cases hjeq : j = idx
        · subst hjeq
          simp [Array.set!, Array.setIfInBounds, hidxArr]
        · have hjlt : j < idx := by omega
          simp only [Array.set!, Array.setIfInBounds, hidxArr, ↓reduceDIte,
            Array.getElem_set_ne hidxArr hjArr (Ne.symm hjeq)]
          exact hprev j hjlt hjArr)
  exact gpuTriple_conseq
    (fun h ⟨hh, hc⟩ => by
      subst hh
      exact ⟨outBuf.preservesOutside_refl h, initArr, hc, hArrLen, fun _ hj => absurd hj (Nat.not_lt_zero _)⟩)
    hloop
    (fun _ h ⟨hfr, arr, hc, hsz, hall⟩ =>
      ⟨hfr, arr, hc, hsz, fun i => hall i.val i.isLt (by omega)⟩)

/-- Pure mathematical semantics of EpilogueAst under [HwFp]. -/
def EpilogueAst.eval (u32s : Nat → BitVec 32) : EpilogueAst → BitVec 32 → BitVec 32
  | .id, x => x
  | .relu, x => f32Max x 0#32
  | .exp2, x => HwFp.exp2 x
  | .square, x => f32Mul x x
  | .scale p, x => f32Mul x (u32s (3 + p))
  | .bias p, x => f32Add x (u32s (3 + p))
  | .clampLo p, x => f32Max x (u32s (3 + p))
  | .seq e₁ e₂, x => e₂.eval u32s (e₁.eval u32s x)

@[simp] theorem EpilogueAst.eval_seq (u32s : Nat → BitVec 32)
    (e₁ e₂ : EpilogueAst) (x : BitVec 32) :
    (EpilogueAst.seq e₁ e₂).eval u32s x = e₂.eval u32s (e₁.eval u32s x) := rfl

/-- Pure mathematical specification of a GemmKernelAst tile (epilogue(mma_fold(A, B))). -/
def GemmKernelAst.evalTile {BM BN BK : Nat} (g : GemmKernelAst)
    (u32s : Nat → BitVec 32) (kBlocks : Nat)
    (aTiles : Fin kBlocks → Tile2D .bf16 BM BK)
    (bTiles : Fin kBlocks → Tile2D .bf16 BN BK) : Tile2D .f32 BM BN :=
  let raw := Fin.foldl kBlocks (fun acc k => Tile.mma (aTiles k) (bTiles k) acc) (fun _ _ => 0#32)
  fun r c => g.epilogue.eval u32s (raw r c)

/-- Fault-aware GpuM execution of a GemmKernelAst tile. -/
def GemmKernelAst.evalGpuM {BM BN BK : Nat} (g : GemmKernelAst)
    (u32s : Nat → BitVec 32) (kBlocks : Nat)
    (aTiles : Fin kBlocks → Tile2D .bf16 BM BK)
    (bTiles : Fin kBlocks → Tile2D .bf16 BN BK) : GpuM (Tile2D .f32 BM BN) := do
  let acc ← Gpu.forFold kBlocks (fun _ _ => 0#32)
    (fun k a => pure (Tile.mma (aTiles k) (bTiles k) a))
  pure (fun r c => g.epilogue.eval u32s (acc r c))

/-- Proved-once source total correctness of GemmKernelAst.evalGpuM for ANY composed epilogue! -/
theorem GemmKernelAst.evalGpuM_total {BM BN BK : Nat} (g : GemmKernelAst)
    (u32s : Nat → BitVec 32) (kBlocks : Nat)
    (aTiles : Fin kBlocks → Tile2D .bf16 BM BK)
    (bTiles : Fin kBlocks → Tile2D .bf16 BN BK) (h₀ : GpuHeap) :
    GpuTriple
      (fun h => h = h₀)
      (g.evalGpuM u32s kBlocks aTiles bTiles)
      (fun out h => h = h₀ ∧ out = g.evalTile u32s kBlocks aTiles bTiles) := by
  let Inv : Nat → Tile2D .f32 BM BN → GpuHeap → Prop := fun step acc h =>
    h = h₀ ∧ acc = Fin.foldl step
      (fun a (i : Fin step) =>
        if hi : i.val < kBlocks then Tile.mma (aTiles ⟨i.val, hi⟩) (bTiles ⟨i.val, hi⟩) a else a)
      (fun _ _ => 0#32)
  have hfold := Gpu.forFold_spec kBlocks (fun _ _ => 0#32) Inv
    (fun k a => pure (Tile.mma (aTiles k) (bTiles k) a))
    (fun k a => gpuTriple_pure fun h ⟨hh, hacc⟩ => by
      refine ⟨hh, ?_⟩
      rw [Fin.foldl_succ_last]
      simp only [Fin.val_last, k.isLt, ↓reduceDIte]
      rw [hacc]; rfl)
  refine gpuTriple_bind (gpuTriple_conseq (fun h hh => ⟨hh, by simp⟩) hfold (fun _ _ hx => hx)) ?_
  intro acc
  exact gpuTriple_pure fun h ⟨hh, hacc⟩ => by
    refine ⟨hh, ?_⟩
    have hfoldEq :
        Fin.foldl kBlocks
          (fun a (i : Fin kBlocks) =>
            if hi : i.val < kBlocks then Tile.mma (aTiles ⟨i.val, hi⟩) (bTiles ⟨i.val, hi⟩) a else a)
          (fun _ _ => 0#32) =
        Fin.foldl kBlocks (fun a (i : Fin kBlocks) => Tile.mma (aTiles i) (bTiles i) a)
          (fun _ _ => 0#32) := by
      congr 1; funext a i; simp [i.isLt]
    funext r c
    simp only [GemmKernelAst.evalTile, hacc, hfoldEq]

end Semantics

end OpLean.Language
