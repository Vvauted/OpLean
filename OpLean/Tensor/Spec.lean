/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.Layout
public import OpLean.High.MatrixAuto
public import OpLean.Llm.SpecFull

/-!
# Bit-level tensor operator specifications (`OpLean.Tensor.Spec`)

Tensor values are functions of the (row, column) index (`Mat α = ℕ → ℕ → α`); only the entries
inside the shape of the view that holds them are ever constrained (`HoldsF32` / `HoldsBf16`).
Every operator is specified **bit-exactly** with the floating-point model of the machine
semantics: `f32Add` / `f32Mul` / `f32Fma` / `f32Max` are the IEEE-754 binary32 operations
(round-to-nearest-even, single rounding), and the three operations whose hardware behaviour is not
documented exactly are the uninterpreted fields of `[HwFp]` (`HwFp.wmmaDot` — one
`v_wmma_f32_16x16x16_bf16` output element, `HwFp.rcp` — `v_rcp_f32`, `HwFp.exp2` — `v_exp_f32`).

* `matmul A Bᵀ Kt` — `C = A · B` with `K = 16 Kt`, `bf16` inputs, `f32` accumulation in the
  hardware order (`Kt` sequential WMMA `K = 16` steps; inside a step, `HwFp.wmmaDot`);
  `gemm epi` — `matmul` followed by an element-wise `Epilogue` (the 11 catalogue GEMMs).
* `map`, `zipWith`, `zipWith3` — element-wise maps; `axpy`, `biasRelu`.
* `rowAllReduce kind k X` — reduction along the last axis (rows of `2^k` entries) in the
  butterfly order of the kernels, every lane receiving the result; `rowSum` the plain sequential
  sum (reference order).
* `softmaxShift k X Y` — row softmax `exp2(X - Y) / Σ_row exp2(X - Y)` with an explicit shift
  tensor `Y` (the `exp_sum_norm` kernels; `Y` = row max gives the textbook max-shifted softmax);
  `onlineSoftmax` — the online (FlashAttention) `(max, sum)` recurrence.
* `rmsNormW k X eps wt` / `rmsNorm k X eps` / `residualRmsNorm` / `layerNormCore` — the
  normalisations exactly as the kernels compute them (`x · rcp(Σ x² + eps)`; no `sqrt`, no `1/n`:
  those are folded into the host-provided `eps`/`wt` tensors in the catalogue kernels).
* `rope`, `swiglu` — tensor liftings of the LLM element specs `ropeMathSpec` / `swigluMathSpec`.
* `attention` — `softmax(Q Kᵀ) V` with explicit row max, `exp2`, `rcp` and a `p → bf16`
  conversion parameter (the FlashAttention dataflow; see `onlineSoftmax` for the recurrence).
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.High

/-- A (logically 2-D) tensor value. -/
abbrev Mat (α : Type) := Nat → Nat → α

abbrev MatF32 := Mat (BitVec 32)
abbrev MatBf16 := Mat (BitVec 16)

-- ===========================================================================
-- 1. Element-wise maps
-- ===========================================================================

def map {α β : Type} (f : α → β) (X : Mat α) : Mat β := fun i j => f (X i j)

def zipWith {α β γ : Type} (f : α → β → γ) (X : Mat α) (Y : Mat β) : Mat γ :=
  fun i j => f (X i j) (Y i j)

def zipWith3 {α β γ δ : Type} (f : α → β → γ → δ) (X : Mat α) (Y : Mat β) (Z : Mat γ) : Mat δ :=
  fun i j => f (X i j) (Y i j) (Z i j)

def transpose {α : Type} (X : Mat α) : Mat α := fun i j => X j i

/-- Row-major flattening of an `R × C` tensor into a 1-row tensor (`(0, i·C + j)`), and back. -/
def flatten {α : Type} (C : Nat) (X : Mat α) : Mat α := fun _ n => X (n / C) (n % C)
def unflatten {α : Type} (C : Nat) (X : Mat α) : Mat α := fun i j => X 0 (i * C + j)

/-- Reshape `R·k × C → R × k·C` (the index map of `holdsF32_reshape`). -/
def reshapeRows {α : Type} (k C : Nat) (X : Mat α) : Mat α := fun i j => X (i * k + j / C) (j % C)

/-- `axpy`: `fma(a, x, y)` element-wise (single rounding). -/
def axpy (A X Y : MatF32) : MatF32 := zipWith3 f32Fma A X Y

/-- Bias + clamp: `max(x + b, c)` element-wise (`c = 0`: bias + ReLU). -/
def biasRelu (X B Cl : MatF32) : MatF32 := zipWith3 (fun x b c => f32Max (f32Add x b) c) X B Cl

variable [HwFp]

-- ===========================================================================
-- 2. Matrix multiplication and GEMM epilogues
-- ===========================================================================

/-- **Bit-level matmul** `C = A · B`, `A : M × K` (`bf16`), `B` given transposed (`Bᵀ : N × K`,
`bf16`), `K = 16 Kt`, `f32` accumulation in `Kt` sequential WMMA steps. -/
def matmul (A Bt : MatBf16) (Kt : Nat) : MatF32 := fun i j => wmmaBlockDotBv A Bt Kt i j

/-- Element-wise GEMM epilogues of the catalogue kernels (scalar parameters are kernel
arguments). -/
inductive Epilogue where
  | id
  | relu
  | scale (s : BitVec 32)
  | bias (b : BitVec 32)
  | scaleRelu (s : BitVec 32)
  | affine (s b : BitVec 32)
  | affineRelu (s b : BitVec 32)
  | exp2
  | square
  | clampLow (lo : BitVec 32)

/-- Bit-level semantics of an epilogue (exactly the kernels' instruction sequence). -/
def Epilogue.apply : Epilogue → BitVec 32 → BitVec 32
  | .id, x => x
  | .relu, x => bvEvalValuOp .fmax x 0#32 0#32
  | .scale s, x => f32Mul x s
  | .bias b, x => f32Add x b
  | .scaleRelu s, x => bvEvalValuOp .fmax (f32Mul x s) 0#32 0#32
  | .affine s b, x => f32Add (f32Mul x s) b
  | .affineRelu s b, x => bvEvalValuOp .fmax (f32Add (f32Mul x s) b) 0#32 0#32
  | .exp2, x => bvEvalValuOp .exp x 0#32 0#32
  | .square, x => f32Mul x x
  | .clampLow lo, x => bvEvalValuOp .fmax x lo 0#32

theorem bvEvalValuOp_fmax (a b c : BitVec 32) : bvEvalValuOp .fmax a b c = f32Max a b := rfl
theorem bvEvalValuOp_exp (a b c : BitVec 32) : bvEvalValuOp .exp a b c = HwFp.exp2 a := rfl
theorem bvEvalValuOp_frcp (a b c : BitVec 32) : bvEvalValuOp .frcp a b c = HwFp.rcp a := rfl
theorem evalHMapWord_exp (a b c : BitVec 32) : evalHMapWord .exp a b c = HwFp.exp2 a := rfl
theorem evalHMapWord_frcp (a b c : BitVec 32) : evalHMapWord .frcp a b c = HwFp.rcp a := rfl

theorem Epilogue.apply_relu (x : BitVec 32) : Epilogue.relu.apply x = f32Max x 0#32 := rfl
theorem Epilogue.apply_exp2 (x : BitVec 32) : Epilogue.exp2.apply x = HwFp.exp2 x := rfl

/-- **GEMM with epilogue**: `C = epi(A · B)`. -/
def gemm (epi : Epilogue) (A Bt : MatBf16) (Kt : Nat) : MatF32 := map epi.apply (matmul A Bt Kt)

-- ===========================================================================
-- 3. Reductions along the last axis
-- ===========================================================================

/-- Row all-reduce in the kernels' butterfly order over rows of `2^k` entries: entry `(i, j)` is
the reduction of row `i` as seen by lane `j` (for `.sum`, all lanes agree in exact arithmetic but
not necessarily bit-for-bit, so the lane index is kept). -/
def rowAllReduce (kind : HReduceKind) (k : Nat) (X : MatF32) : MatF32 :=
  fun i j => butterflyTree kind (X i) k j

/-- Plain sequential row sum over the first `n` entries (reference order). -/
def rowSum (n : Nat) (X : MatF32) (i : Nat) : BitVec 32 :=
  (List.range n).foldl (fun acc j => f32Add acc (X i j)) 0#32

/-- Sequential row maximum over the first `n` entries (starting from `-∞`). -/
def rowMax (n : Nat) (X : MatF32) (i : Nat) : BitVec 32 :=
  (List.range n).foldl (fun acc j => f32Max acc (X i j)) 0xFF800000#32

-- ===========================================================================
-- 4. Softmax, online softmax
-- ===========================================================================

/-- **Row softmax with explicit shift** (rows of `2^k`): `exp2(X - Y) · rcp(Σ_row exp2(X - Y))`,
the sum in butterfly order (the `exp_sum_norm` kernels). -/
def softmaxShift (k : Nat) (X Y : MatF32) : MatF32 :=
  let e := zipWith (fun x y => HwFp.exp2 (f32Sub x y)) X Y
  fun i j => f32Mul (e i j) (HwFp.rcp (butterflyTree .sum (e i) k j))

/-- Textbook max-shifted softmax over rows of `2^k` (sequential max): `softmaxShift` with
`Y i j = rowMax (2^k) X i`. -/
def softmax (k : Nat) (X : MatF32) : MatF32 := softmaxShift k X (fun i _ => rowMax (2 ^ k) X i)

/-- State of the online-softmax recurrence: running max `m` and running rescaled sum `l`. -/
structure OnlineState where
  m : BitVec 32
  l : BitVec 32

/-- One step of the online-softmax (FlashAttention) recurrence on a new score `x`:
`m' = max(m, x)`, `l' = l · exp2(m - m') + exp2(x - m')`. -/
def onlineStep (s : OnlineState) (x : BitVec 32) : OnlineState :=
  let m' := f32Max s.m x
  ⟨m', f32Add (f32Mul s.l (HwFp.exp2 (f32Sub s.m m'))) (HwFp.exp2 (f32Sub x m'))⟩

/-- The online recurrence over the first `n` entries of row `i`, from `(-∞, 0)`. -/
def onlineSoftmaxState (n : Nat) (X : MatF32) (i : Nat) : OnlineState :=
  (List.range n).foldl (fun s j => onlineStep s (X i j)) ⟨0xFF800000#32, 0#32⟩

/-- Online softmax output: `exp2(x_ij - m_i) · rcp(l_i)` with the final `(m_i, l_i)`. -/
def onlineSoftmax (n : Nat) (X : MatF32) : MatF32 := fun i j =>
  let s := onlineSoftmaxState n X i
  f32Mul (HwFp.exp2 (f32Sub (X i j) s.m)) (HwFp.rcp s.l)

-- ===========================================================================
-- 5. Normalisations (kernel dataflow)
-- ===========================================================================

/-- Row RMS-type normalisation with weight (rows of `2^k`, `rms_var_norm_128_wg4`):
`x_ij · rcp(Σ_c x_ic² + eps_ij) · wt_ij`, sum in butterfly order. -/
def rmsNormW (k : Nat) (X Eps Wt : MatF32) : MatF32 := fun i j =>
  f32Mul (f32Mul (X i j)
    (HwFp.rcp (f32Add (butterflyTree .sum (fun c => f32Mul (X i c) (X i c)) k j) (Eps i j))))
    (Wt i j)

/-- Row RMS-type normalisation without weight (`rms_var_norm_64_wg2`, `l2_energy_norm_256_wg8`). -/
def rmsNorm (k : Nat) (X Eps : MatF32) : MatF32 := fun i j =>
  f32Mul (X i j)
    (HwFp.rcp (f32Add (butterflyTree .sum (fun c => f32Mul (X i c) (X i c)) k j) (Eps i j)))

/-- Residual + RMS-type normalisation with weight (`residual_rms_var_norm_64_wg2`). -/
def residualRmsNorm (k : Nat) (X R Eps G : MatF32) : MatF32 := fun i j =>
  let h := fun c => f32Add (X i c) (R i c)
  f32Mul (f32Mul (h j)
    (HwFp.rcp (f32Add (butterflyTree .sum (fun c => f32Mul (h c) (h c)) k j) (Eps i j)))) (G i j)

/-- Layer-norm core (`layer_norm_core_64_wg2`): centre by `Σx · invN`, then RMS-type normalise. -/
def layerNormCore (k : Nat) (X InvN Eps : MatF32) : MatF32 := fun i j =>
  let xc := fun c => f32Sub (X i c) (f32Mul (butterflyTree .sum (X i) k c) (InvN i c))
  f32Mul (xc j)
    (HwFp.rcp (f32Add (butterflyTree .sum (fun c => f32Mul (xc c) (xc c)) k j) (Eps i j)))

-- ===========================================================================
-- 6. LLM operators
-- ===========================================================================

/-- RoPE on interleaved pairs: `(x_{2p}, x_{2p+1})` rotated by `(cos_{ip}, sin_{ip})`. -/
def rope (X Cos Sin : MatF32) : MatF32 := fun i j =>
  let r := OpLean.Llm.ropeMathSpec (X i (2 * (j / 2))) (X i (2 * (j / 2) + 1))
    (Cos i (j / 2)) (Sin i (j / 2))
  if j % 2 = 0 then r.1 else r.2

/-- SwiGLU: `silu(gate) · up` element-wise. -/
def swiglu (Gate Up : MatF32) : MatF32 := zipWith OpLean.Llm.swigluMathSpec Gate Up

/-- **Attention** `O = softmax(Q Kᵀ) V` (single head, rows of `n` keys, `d = 16 Dt`):
`S = Q Kᵀ` (WMMA), `p_ij = exp2(S_ij - max_j S_ij)` (no extra scale: the `log2 e / √d` factor is
folded into `Q` by the host), `l_i = Σ_j p_ij`, `O_ic = (Σ_j bf16(p_ij) V_jc) · rcp(l_i)` with the
`p → bf16` conversion `toBf16` and the `P V` product again in WMMA blocks of 16 keys
(`n = 16 Nt`). -/
def attention (toBf16 : BitVec 32 → BitVec 16) (Q Kmat : MatBf16) (Vt : MatBf16)
    (Dt Nt : Nat) : MatF32 :=
  let S := matmul Q Kmat Dt
  let P : MatF32 := fun i j => HwFp.exp2 (f32Sub (S i j) (rowMax (16 * Nt) S i))
  let Pb : MatBf16 := map toBf16 P
  fun i c => f32Mul (wmmaBlockDotBv Pb Vt Nt i c) (HwFp.rcp (rowSum (16 * Nt) P i))

end OpLean.Tensor
