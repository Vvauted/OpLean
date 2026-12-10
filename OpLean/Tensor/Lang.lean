/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.Chain

/-!
# The tensor program language (`OpLean.Tensor.Lang`)

The human-facing level of the stack (design amendment A6): **tensor programs** — straight-line
dataflow programs over named tensors whose statements apply whole-tensor operators (`TOp`):
matmul with epilogues, element-wise maps, axis reductions, softmax / online softmax, RMSNorm /
LayerNorm variants, RoPE, SwiGLU, attention, and layout-only reshapes.

* `TOp.eval` — the bit-level semantics (`[HwFp]`), defined by the tensor specifications of
  `OpLean.Tensor.Spec`. (The real-number semantics `TOp.evalR` is in `OpLean.Tensor.LangReal`.)
* `TProg.eval` — program semantics: fold the statements over an environment of tensor values.
* `TProg.toPlan` — a **scheduled** program: each statement paired with the launch that implements
  it (its schedule's kernel launch, `GridRun`); `toPlan_eval` — the plan's dataflow semantics is
  the program semantics.
* `scheduledProg_sound` — **composition**: if every scheduled statement realises its operator (by
  `tiledSchedule_sound` / the tensor theorems) and the buffer assignment satisfies the lifetime
  condition, every execution of the scheduled program's launches leaves each requested output
  buffer holding the program's value.
* `chainProg` / `chainProg_sound` — the five-launch pipeline of `Chain.lean` written as a tensor
  program; its value is `chainSpec` (`chainProg_eval`).
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid

/-- Element-wise binary operators. -/
inductive BinOp where
  | fadd | fsub | fmul | fmax | addU32
  deriving DecidableEq

/-- Tensor operators. Argument conventions are given per constructor. -/
inductive TOp where
  /-- `[A : bf16 M×K, Bᵀ : bf16 N×K] ↦ epi(A · B)`, `K = 16 Kt`. -/
  | gemm (epi : Epilogue) (Kt : Nat)
  /-- `[X] ↦ epi(X)` element-wise (any `Epilogue` as a unary map). -/
  | unary (epi : Epilogue)
  /-- `[X, Y] ↦ X ∘ Y` element-wise. -/
  | binary (op : BinOp)
  /-- `[A, X, Y] ↦ fma(A, X, Y)`. -/
  | axpy
  /-- `[X, B, C] ↦ max(X + B, C)`. -/
  | biasRelu
  /-- `[X] ↦` row all-reduce over rows of `2^k` (butterfly order). -/
  | rowReduce (kind : HReduceKind) (k : Nat)
  /-- `[X, Y] ↦ softmaxShift k X Y`. -/
  | softmaxShift (k : Nat)
  /-- `[X] ↦` max-shifted softmax over rows of `2^k`. -/
  | softmax (k : Nat)
  /-- `[X] ↦` online (FlashAttention) softmax over rows of `n`. -/
  | onlineSoftmax (n : Nat)
  /-- `[X, Eps] ↦ rmsNorm k X Eps`. -/
  | rmsNorm (k : Nat)
  /-- `[X, Eps, Wt] ↦ rmsNormW k X Eps Wt`. -/
  | rmsNormW (k : Nat)
  /-- `[X, R, Eps, G] ↦ residualRmsNorm k X R Eps G`. -/
  | residualRmsNorm (k : Nat)
  /-- `[X, InvN, Eps] ↦ layerNormCore k X InvN Eps`. -/
  | layerNormCore (k : Nat)
  /-- `[X, Cos, Sin] ↦ rope X Cos Sin`. -/
  | rope
  /-- `[Gate, Up] ↦ swiglu Gate Up`. -/
  | swiglu
  /-- `[Q, K, Vᵀ] ↦ attention` (bf16 inputs, `d = 16 Dt`, `n = 16 Nt` keys). -/
  | attention (Dt Nt : Nat)
  /-- `[X] ↦ reshapeRows k C X` (layout only). -/
  | reshapeRows (k C : Nat)

/-- The `i`-th argument (junk default on a missing argument). -/
def argF32 (l : List TVal) (i : Nat) : MatF32 := (l.getD i (.f32 fun _ _ => 0#32)).asF32
def argBf16 (l : List TVal) (i : Nat) : MatBf16 := (l.getD i (.bf16 fun _ _ => 0#16)).asBf16

def BinOp.apply : BinOp → BitVec 32 → BitVec 32 → BitVec 32
  | .fadd, x, y => f32Add x y
  | .fsub, x, y => f32Sub x y
  | .fmul, x, y => f32Mul x y
  | .fmax, x, y => f32Max x y
  | .addU32, x, y => x + y

variable [HwFp]

/-- **Bit-level semantics** of the tensor operators. -/
def TOp.eval : TOp → List TVal → TVal
  | .gemm epi Kt, l => .f32 (Tensor.gemm epi (argBf16 l 0) (argBf16 l 1) Kt)
  | .unary epi, l => .f32 (map epi.apply (argF32 l 0))
  | .binary op, l => .f32 (zipWith op.apply (argF32 l 0) (argF32 l 1))
  | .axpy, l => .f32 (Tensor.axpy (argF32 l 0) (argF32 l 1) (argF32 l 2))
  | .biasRelu, l => .f32 (Tensor.biasRelu (argF32 l 0) (argF32 l 1) (argF32 l 2))
  | .rowReduce kind k, l => .f32 (rowAllReduce kind k (argF32 l 0))
  | .softmaxShift k, l => .f32 (Tensor.softmaxShift k (argF32 l 0) (argF32 l 1))
  | .softmax k, l => .f32 (Tensor.softmax k (argF32 l 0))
  | .onlineSoftmax n, l => .f32 (Tensor.onlineSoftmax n (argF32 l 0))
  | .rmsNorm k, l => .f32 (Tensor.rmsNorm k (argF32 l 0) (argF32 l 1))
  | .rmsNormW k, l => .f32 (Tensor.rmsNormW k (argF32 l 0) (argF32 l 1) (argF32 l 2))
  | .residualRmsNorm k, l =>
      .f32 (Tensor.residualRmsNorm k (argF32 l 0) (argF32 l 1) (argF32 l 2) (argF32 l 3))
  | .layerNormCore k, l => .f32 (Tensor.layerNormCore k (argF32 l 0) (argF32 l 1) (argF32 l 2))
  | .rope, l => .f32 (Tensor.rope (argF32 l 0) (argF32 l 1) (argF32 l 2))
  | .swiglu, l => .f32 (Tensor.swiglu (argF32 l 0) (argF32 l 1))
  | .attention Dt Nt, l =>
      .f32 (Tensor.attention OpLean.Llm.bf16RneHi (argBf16 l 0) (argBf16 l 1) (argBf16 l 2) Dt Nt)
  | .reshapeRows k C, l => .f32 (Tensor.reshapeRows k C (argF32 l 0))

/-- A statement `out := op(args)`. -/
structure TStmt (B : Type) where
  out : B
  op : TOp
  args : List B

/-- A tensor program: a straight-line sequence of statements over buffer names `B`. -/
abbrev TProg (B : Type) := List (TStmt B)

def TStmt.eval {B : Type} (s : TStmt B) (env : B → TVal) : TVal := s.op.eval (s.args.map env)

variable {B : Type} [DecidableEq B]

/-- **Program semantics.** -/
def TProg.eval : TProg B → (B → TVal) → (B → TVal)
  | [], env => env
  | s :: ss, env => TProg.eval ss (Function.update env s.out (s.eval env))

/-- A scheduled program: each statement with the execution relation of the launch implementing
it (e.g. `GridRun` of its schedule's kernel). -/
def TProg.toPlan : TProg B → List (HBM → HBM → Prop) → List (Node B)
  | s :: ss, e :: es => ⟨s.args, s.out, s.eval, e⟩ :: TProg.toPlan ss es
  | _, _ => []

theorem TProg.toPlan_eval : ∀ (p : TProg B) (execs : List (HBM → HBM → Prop)),
    p.length = execs.length → ∀ env, evalPlan (p.toPlan execs) env = p.eval env
  | [], [], _, env => rfl
  | s :: ss, e :: es, h, env => by
      simp only [TProg.toPlan, evalPlan, TProg.eval]
      exact TProg.toPlan_eval ss es (by simpa using h) _

/-- **Composition theorem for scheduled tensor programs.** -/
theorem scheduledProg_sound (buf : B → Buffer) (outs : List B) (p : TProg B)
    (execs : List (HBM → HBM → Prop)) (hlen : p.length = execs.length)
    (hR : ∀ n ∈ p.toPlan execs, n.Realizes buf) (hL : LifetimeOK buf outs (p.toPlan execs))
    (h₀ hN : HBM) (env₀ : B → TVal)
    (hInit : ∀ b, Live outs (p.toPlan execs) b → (buf b).Holds h₀ (env₀ b))
    (hE : Execs (p.toPlan execs) h₀ hN) :
    ∀ b ∈ outs, (buf b).Holds hN (p.eval env₀ b) := by
  intro b hb
  rw [← TProg.toPlan_eval p execs hlen env₀]
  exact plan_sound buf outs _ hR hL h₀ hN env₀ hInit hE b hb

-- ===========================================================================
-- The five-launch pipeline as a tensor program
-- ===========================================================================

/-- `Linear → RMSNorm → bias+ReLU → axpy → softmax` as a tensor program. -/
def chainProg (Kt : Nat) : TProg CB :=
  [ ⟨.C, .gemm .id Kt, [.A, .Bt]⟩,
    ⟨.Y1, .rmsNormW 7, [.C, .Eps, .Wt]⟩,
    ⟨.Y2, .biasRelu, [.Y1, .Bias, .Clamp]⟩,
    ⟨.Y3, .axpy, [.Alpha, .Y2, .Resid]⟩,
    ⟨.Out, .softmaxShift 7, [.Y3, .Shift]⟩ ]

omit [DecidableEq B] in
/-- The program's value on the output is the composed specification. -/
theorem chainProg_eval (Kt : Nat) (A Bt : MatBf16) (Eps Wt Bias Clamp Alpha Resid Shift : MatF32)
    (env : CB → TVal) (hA : env .A = .bf16 A) (hBt : env .Bt = .bf16 Bt)
    (hEps : env .Eps = .f32 Eps) (hWt : env .Wt = .f32 Wt) (hBias : env .Bias = .f32 Bias)
    (hClamp : env .Clamp = .f32 Clamp) (hAlpha : env .Alpha = .f32 Alpha)
    (hResid : env .Resid = .f32 Resid) (hShift : env .Shift = .f32 Shift) :
    (chainProg Kt).eval env .Out = .f32 (chainSpec Kt A Bt Eps Wt Bias Clamp Alpha Resid Shift) := by
  simp [chainProg, TProg.eval, TStmt.eval, TOp.eval, Function.update, argF32, argBf16,
    TVal.asF32, TVal.asBf16, hA, hBt, hEps, hWt, hBias, hClamp, hAlpha, hResid, hShift, chainSpec]

omit [DecidableEq B] in
/-- The chain's plan **is** the scheduled tensor program `chainProg` (each statement paired with
its kernel launch), so `chain_sound` is an instance of `scheduledProg_sound`. -/
theorem chainNodes_eq_toPlan (gy : Nat) (base : CB → BitVec 64) (u32s₁ : Nat → BitVec 32)
    (ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32) :
    chainNodes gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅ =
      (chainProg (chainKt u32s₁)).toPlan
        [GridRun (N := 1 * gy) multiWaveWmmaGemm128FastRdna3Verified.emitted
          (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 ka₁ (wg2D 1)),
         GridRun (N := 128 * gy) rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
          (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 ka₂ wg1D),
         GridRun (N := 128 * gy) wg4WaveBiasReluFp32Rdna3Verified.emitted
          (vkLaunch wg4WaveBiasReluFp32Rdna3Verified 4 ka₃ wg1D),
         GridRun (N := 64 * gy) wg8WaveAxpyFp32Rdna3Verified.emitted
          (vkLaunch wg8WaveAxpyFp32Rdna3Verified 8 ka₄ wg1D),
         GridRun (N := 128 * gy) expSumNorm128Wg4Fp32Rdna3Verified.emitted
          (vkLaunch expSumNorm128Wg4Fp32Rdna3Verified 4 ka₅ wg1D)] := rfl

end OpLean.Tensor
