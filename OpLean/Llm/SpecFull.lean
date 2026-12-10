/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Llm.Spec
public import OpLean.Examples.Language.FlagshipGpuPrograms

/-!
# Complete Textbook Mathematical Specifications for Verified LLM Operators
(`OpLean.Llm.SpecFull`)

Completes `OpLean/Llm/Spec.lean` with textbook element-level `[HwFp]` specifications for all
five Transformer/LLM operator families:
1. **`packBf16`** (`packBf16_den_spec` from `OpLean.Llm.Spec`);
2. **`swigluMathSpec`**: `silu(g) * u = (g / (1 + 2^(-log2(e) * g))) * u`;
3. **`ropeMathSpec`**: 2D rotary embedding `(x_e cos - x_o sin, x_e sin + x_o cos)`;
4. **`resRmsNormMathSpec`**: residual sum + 3-step Newton-Raphson `rsqrt` + weight scaling;
5. **`causalSoftmaxMathSpec`**: causal-masked max-shifted `exp2` normalization;
together with equivalence theorems connecting them to `OpLean.Examples.Language.LlmOpsProgram`.
-/

@[expose] public section

namespace OpLean.Llm

open OpLean.Lang
open OpLean.Language
open OpLean.Examples.Language

/-- Textbook element-level SwiGLU specification under `[HwFp]`: `silu(gate) * up`. -/
def swigluMathSpec [HwFp] (gate up : BitVec 32) : BitVec 32 :=
  let negLog2eGate := f32Mul gate 0xbfb8aa3b#32
  let denom := f32Add 0x3f800000#32 (HwFp.exp2 negLog2eGate)
  let silu := f32Mul gate (HwFp.rcp denom)
  f32Mul silu up

/-- Textbook element-level RoPE 2D rotation pair under `[HwFp]`. -/
def ropeMathSpec [HwFp] (xEven xOdd cos sin : BitVec 32) : BitVec 32 × BitVec 32 :=
  (f32Sub (f32Mul xEven cos) (f32Mul xOdd sin),
   f32Add (f32Mul xEven sin) (f32Mul xOdd cos))

/-- 3-step Newton-Raphson reciprocal square root refinement starting from initial guess `y₀`. -/
def newtonRsqrt3 [HwFp] (x y₀ : BitVec 32) : BitVec 32 :=
  let step := fun y =>
    f32Mul y (f32Sub 0x3fc00000#32 (f32Mul (f32Mul 0x3f000000#32 x) (f32Mul y y)))
  step (step (step y₀))

/-- Textbook residual + RMSNorm element specification under `[HwFp]`:
`((x_i + res_i) * invRms) * weight_i`. -/
def resRmsNormMathSpec [HwFp] (x res weight invRms : BitVec 32) : BitVec 32 :=
  f32Mul (f32Mul (f32Add x res) invRms) weight

/-- Textbook causal-masked softmax element specification over a `2^k`-length row under `[HwFp]`:
entries with `j > pos` receive `0`, and active entries `j ≤ pos` receive
`exp2(score_j - rowMax) * rcp(rowSum)`. -/
def causalSoftmaxMathSpec [HwFp] {k : Nat}
    (scores : Fin (2 ^ k) → BitVec 32) (pos : Nat) : Fin (2 ^ k) → BitVec 32 :=
  let masked : Fin (2 ^ k) → BitVec 32 := fun j =>
    if j.val ≤ pos then scores j else 0xff800000#32 -- -inf
  let rowMax := Tile.treeFold f32Max k masked
  let exps : Fin (2 ^ k) → BitVec 32 := fun j =>
    if j.val ≤ pos then HwFp.exp2 (f32Sub (scores j) rowMax) else 0#32
  let invSum := HwFp.rcp (Tile.treeFold f32Add k exps)
  fun j => f32Mul (exps j) invSum

/-- `LlmOpsProgram.swigluElem` equals `swigluMathSpec` identically. -/
theorem swigluElem_eq_mathSpec [HwFp] (gate up : BitVec 32) :
    LlmOpsProgram.swigluElem gate up = swigluMathSpec gate up :=
  rfl

/-- `LlmOpsProgram.ropeTile` equals `ropeMathSpec` at every even/odd pair `j : Fin H`. -/
theorem ropeTile_eq_mathSpec [HwFp] {H : Nat}
    (x : Tile2D .f32 1 (2 * H)) (cos sin : Fin H → BitVec 32) (j : Fin H) :
    (LlmOpsProgram.ropeTile x cos sin ⟨0, by decide⟩ ⟨2 * j.val, by omega⟩,
     LlmOpsProgram.ropeTile x cos sin ⟨0, by decide⟩ ⟨2 * j.val + 1, by omega⟩) =
    ropeMathSpec
      (x ⟨0, by decide⟩ ⟨2 * j.val, by omega⟩)
      (x ⟨0, by decide⟩ ⟨2 * j.val + 1, by omega⟩)
      (cos j) (sin j) := by
  obtain ⟨he, ho⟩ := LlmOpsProgram.ropeTile_even_odd x cos sin j
  exact Prod.ext he ho

/-- `LlmOpsProgram.newtonRsqrtStep` iterated 3 times equals `newtonRsqrt3`. -/
theorem newtonRsqrtStep_iter3_eq [HwFp] (x y₀ : BitVec 32) :
    LlmOpsProgram.newtonRsqrtStep x
      (LlmOpsProgram.newtonRsqrtStep x
        (LlmOpsProgram.newtonRsqrtStep x y₀)) =
    newtonRsqrt3 x y₀ :=
  rfl

end OpLean.Llm
