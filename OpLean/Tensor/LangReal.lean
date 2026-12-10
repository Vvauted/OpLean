/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.Lang
public import OpLean.Numerics.GemmErr
public import OpLean.Numerics.NormErr
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Real-number semantics of the tensor language (`OpLean.Tensor.LangReal`)

The mathematical counterpart of every tensor operator over `ℝ` (`TOp.evalR`), on real tensors
`MatR = ℕ → ℕ → ℝ`; bit-level tensors are read as reals by `TVal.decode` (`f32Val` / `bf16Val`,
exact values of the IEEE words). Scalar kernel parameters (epilogue scale/bias/clamp) are read
through `f32Val`. Conventions that differ from textbook formulas are the kernels' own (no
`1/n`, no `sqrt` in the RMS-type norms; base-2 exponentials; `-log₂ e` folded into the SwiGLU
constant, here the exact `exp`).

The forward-error theorems relating `TOp.eval` (bit level) to `TOp.evalR` live in
`OpLean.Numerics.*` (per operator) and `OpLean.Tensor.EndToEnd` (composed with the one-launch
tensor theorems: "the emitted binary's output is within ε of the real specification").
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.Numerics
open OpLean.High

/-- A real tensor. -/
abbrev MatR := Nat → Nat → ℝ

noncomputable def decodeF32 (T : MatF32) : MatR := fun i j => f32Val (T i j)
noncomputable def decodeBf16 (T : MatBf16) : MatR := fun i j => bf16Val (T i j)

/-- Real reading of a typed tensor value. -/
noncomputable def TVal.decode : TVal → MatR
  | .f32 T => decodeF32 T
  | .bf16 T => decodeBf16 T

/-- Real semantics of the epilogues. -/
noncomputable def Epilogue.applyR : Epilogue → ℝ → ℝ
  | .id, x => x
  | .relu, x => max x 0
  | .scale s, x => x * f32Val s
  | .bias b, x => x + f32Val b
  | .scaleRelu s, x => max (x * f32Val s) 0
  | .affine s b, x => x * f32Val s + f32Val b
  | .affineRelu s b, x => max (x * f32Val s + f32Val b) 0
  | .exp2, x => (2 : ℝ) ^ x
  | .square, x => x * x
  | .clampLow lo, x => max x (f32Val lo)

/-- Real semantics of the binary element-wise operators (`addU32`: the exact sum). -/
noncomputable def BinOp.applyR : BinOp → ℝ → ℝ → ℝ
  | .fadd, x, y => x + y
  | .fsub, x, y => x - y
  | .fmul, x, y => x * y
  | .fmax, x, y => max x y
  | .addU32, x, y => x + y

/-- `C = A · B` over `K` reduction indices (`B` given transposed). -/
noncomputable def matmulR (A Bt : MatR) (K : Nat) : MatR :=
  fun i j => ∑ k ∈ Finset.range K, A i k * Bt j k

/-- Row sum over the first `n` entries. -/
noncomputable def rowSumR (n : Nat) (X : MatR) (i : Nat) : ℝ := ∑ c ∈ Finset.range n, X i c

/-- Row softmax with shift, base 2. -/
noncomputable def softmaxShiftR (n : Nat) (X Y : MatR) : MatR := fun i j =>
  (2 : ℝ) ^ (X i j - Y i j) / ∑ c ∈ Finset.range n, (2 : ℝ) ^ (X i c - Y i c)

/-- Row softmax, base 2 (shift-invariant, so no shift is needed in exact arithmetic). -/
noncomputable def softmaxR (n : Nat) (X : MatR) : MatR := fun i j =>
  (2 : ℝ) ^ (X i j) / ∑ c ∈ Finset.range n, (2 : ℝ) ^ (X i c)

/-- Weighted RMS-type normalisation (kernel convention): `x · w / (Σ x² + eps)`. -/
noncomputable def rmsNormWR (n : Nat) (X E W : MatR) : MatR := fun i j =>
  X i j * W i j / (∑ c ∈ Finset.range n, X i c ^ 2 + E i j)

noncomputable def rmsNormR (n : Nat) (X E : MatR) : MatR := fun i j =>
  X i j / (∑ c ∈ Finset.range n, X i c ^ 2 + E i j)

noncomputable def residualRmsNormR (n : Nat) (X R E G : MatR) : MatR := fun i j =>
  (X i j + R i j) * G i j / (∑ c ∈ Finset.range n, (X i c + R i c) ^ 2 + E i j)

noncomputable def layerNormCoreR (n : Nat) (X N E : MatR) : MatR := fun i j =>
  let xc := fun c => X i c - (∑ c' ∈ Finset.range n, X i c') * N i c
  xc j / (∑ c ∈ Finset.range n, xc c ^ 2 + E i j)

noncomputable def ropeR (X Cos Sin : MatR) : MatR := fun i j =>
  let xe := X i (2 * (j / 2))
  let xo := X i (2 * (j / 2) + 1)
  if j % 2 = 0 then xe * Cos i (j / 2) - xo * Sin i (j / 2)
  else xe * Sin i (j / 2) + xo * Cos i (j / 2)

noncomputable def swigluR (G U : MatR) : MatR := fun i j =>
  G i j / (1 + Real.exp (-G i j)) * U i j

/-- Attention `softmax₂(Q Kᵀ) V` over `d` features and `n` keys (`V` given transposed). -/
noncomputable def attentionR (Q K Vt : MatR) (d n : Nat) : MatR := fun i c =>
  let S := fun j => ∑ t ∈ Finset.range d, Q i t * K j t
  (∑ j ∈ Finset.range n, (2 : ℝ) ^ (S j) * Vt c j) / ∑ j ∈ Finset.range n, (2 : ℝ) ^ (S j)

/-- The `i`-th real argument. -/
def argR (l : List MatR) (i : Nat) : MatR := l.getD i (fun _ _ => 0)

/-- **Real-number semantics** of the tensor operators. -/
noncomputable def TOp.evalR : TOp → List MatR → MatR
  | .gemm epi Kt, l => fun i j => epi.applyR (matmulR (argR l 0) (argR l 1) (16 * Kt) i j)
  | .unary epi, l => fun i j => epi.applyR (argR l 0 i j)
  | .binary op, l => fun i j => op.applyR (argR l 0 i j) (argR l 1 i j)
  | .axpy, l => fun i j => argR l 0 i j * argR l 1 i j + argR l 2 i j
  | .biasRelu, l => fun i j => max (argR l 0 i j + argR l 1 i j) (argR l 2 i j)
  | .rowReduce _ k, l => fun i _ => rowSumR (2 ^ k) (argR l 0) i
  | .softmaxShift k, l => softmaxShiftR (2 ^ k) (argR l 0) (argR l 1)
  | .softmax k, l => softmaxR (2 ^ k) (argR l 0)
  | .onlineSoftmax n, l => softmaxR n (argR l 0)
  | .rmsNorm k, l => rmsNormR (2 ^ k) (argR l 0) (argR l 1)
  | .rmsNormW k, l => rmsNormWR (2 ^ k) (argR l 0) (argR l 1) (argR l 2)
  | .residualRmsNorm k, l => residualRmsNormR (2 ^ k) (argR l 0) (argR l 1) (argR l 2) (argR l 3)
  | .layerNormCore k, l => layerNormCoreR (2 ^ k) (argR l 0) (argR l 1) (argR l 2)
  | .rope, l => ropeR (argR l 0) (argR l 1) (argR l 2)
  | .swiglu, l => swigluR (argR l 0) (argR l 1)
  | .attention Dt Nt, l => attentionR (argR l 0) (argR l 1) (argR l 2) (16 * Dt) (16 * Nt)
  | .reshapeRows k C, l => fun i j => argR l 0 (i * k + j / C) (j % C)

noncomputable def TStmt.evalR {B : Type} (s : TStmt B) (env : B → MatR) : MatR := s.op.evalR (s.args.map env)

/-- **Real-number program semantics.** -/
noncomputable def TProg.evalR {B : Type} [DecidableEq B] : TProg B → (B → MatR) → (B → MatR)
  | [], env => env
  | s :: ss, env => TProg.evalR ss (Function.update env s.out (s.evalR env))

/-- Sanity: the real GEMM of decoded inputs is the exact block dot product used by the numerics
(`realBlockDot`). -/
theorem gemm_evalR_eq_realBlockDot (Kt : Nat) (A Bt : MatBf16) (i j : Nat) :
    TOp.evalR (.gemm .id Kt) [decodeBf16 A, decodeBf16 Bt] i j = realBlockDot A Bt Kt i j := rfl

/-- Sanity: the real weighted RMS norm of decoded inputs is the reference of `rmsNormWt_err`. -/
theorem rmsNormW_evalR_eq (k : Nat) (X E W : MatF32) (i j : Nat) :
    TOp.evalR (.rmsNormW k) [decodeF32 X, decodeF32 E, decodeF32 W] i j =
      f32Val (X i j) * f32Val (W i j) / (sumSq (X i) k + f32Val (E i j)) := by
  simp only [TOp.evalR, rmsNormWR, argR, List.getD_cons_zero, List.getD_cons_succ, decodeF32]
  unfold sumSq
  ring_nf

end OpLean.Tensor
