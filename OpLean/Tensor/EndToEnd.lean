/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.LangReal
public import OpLean.Numerics.NormErrSimple
public import OpLean.Numerics.SoftmaxErrSimple

/-!
# End to end: the emitted binary's output is within ε of the real-number specification
(`OpLean.Tensor.EndToEnd`)

Composes the one-launch tensor theorems (`GemmTensor`, `LaneTensor`: every complete concurrent
execution of the emitted binary holds the bit-level operator value on the whole output tensor)
with the forward-error theorems of `OpLean.Numerics` (from the IEEE-754 rounding model proved for
`f32Add` / `f32Mul` / `f32Fma`, and the named hardware accuracy hypotheses `WmmaDotAcc`,
`RcpAcc`). Each result says: for every element of the output tensor, the word in the final HBM is
a finite float whose real value is within the stated bound of the real-number semantics
`TOp.evalR` applied to the (decoded) input tensors.

* `Epilogue.approx` — error transfer through every GEMM epilogue except `exp2`;
* `*_endToEnd` for the 10 GEMMs with a covered epilogue (`γ`-style bound
  `gemmErrBound ε η Kt Σ|a b|` through the epilogue);
* `rmsVarNorm128Wg4Fp32Rdna3_endToEnd` (relative `2^-18` + underflow term, documented `rcp`
  accuracy), `rmsVarNorm64Wg2Fp32Rdna3_endToEnd`, `l2EnergyNorm256Wg8Fp32Rdna3_endToEnd`
  (relative `2^-19`);
* `wg4WaveBiasReluFp32Rdna3_endToEnd`, `wg8WaveAxpyFp32Rdna3_endToEnd` (one rounding);
* `expSumNorm{32,64Wg2,128Wg4}…_endToEnd`: softmax with shift, relative `3·λ + 2^-19` (`λ` the
  exp-leaf relative error, which grows with the logit spread `A`) plus `2^-125`, under the
  `exp2` / `rcp` accuracy hypotheses, when the shift dominates each row and is attained.
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid
open OpLean.Numerics

/-- Error of the scale epilogue on `X ± E`. -/
noncomputable def scaleErr (s : BitVec 32) (X E : ℝ) : ℝ :=
  |f32Val s| * E + u32 * (|X * f32Val s| + |f32Val s| * E) + eta32

/-- Error of the bias epilogue on `X ± E`. -/
noncomputable def biasErr (b : BitVec 32) (X E : ℝ) : ℝ := E + u32 * (|X + f32Val b| + E) + eta32

/-- Side conditions (finiteness of scalars, no overflow) of an epilogue on `X ± E`; `exp2` is not
covered (`False`). -/
def Epilogue.RangeOK : Epilogue → ℝ → ℝ → Prop
  | .id, _, _ => True
  | .relu, _, _ => True
  | .scale s, X, E => f32Fin s ∧ (|X| + E) * |f32Val s| ≤ omega32
  | .bias b, X, E => f32Fin b ∧ |X + f32Val b| + E ≤ omega32
  | .scaleRelu s, X, E => f32Fin s ∧ (|X| + E) * |f32Val s| ≤ omega32
  | .affine s b, X, E => f32Fin s ∧ (|X| + E) * |f32Val s| ≤ omega32 ∧ f32Fin b ∧
      |X * f32Val s + f32Val b| + scaleErr s X E ≤ omega32
  | .affineRelu s b, X, E => f32Fin s ∧ (|X| + E) * |f32Val s| ≤ omega32 ∧ f32Fin b ∧
      |X * f32Val s + f32Val b| + scaleErr s X E ≤ omega32
  | .exp2, _, _ => False
  | .square, X, E => 0 ≤ E ∧ (|X| + E) * (|X| + E) ≤ omega32
  | .clampLow lo, _, _ => f32Fin lo

/-- Output error of an epilogue on `X ± E`. -/
noncomputable def Epilogue.errBound : Epilogue → ℝ → ℝ → ℝ
  | .id, _, E => E
  | .relu, _, E => E
  | .scale s, X, E => scaleErr s X E
  | .bias b, X, E => biasErr b X E
  | .scaleRelu s, X, E => scaleErr s X E
  | .affine s b, X, E => biasErr b (X * f32Val s) (scaleErr s X E)
  | .affineRelu s b, X, E => biasErr b (X * f32Val s) (scaleErr s X E)
  | .exp2, _, _ => 0
  | .square, X, E => E * (2 * |X| + E) + u32 * (|X * X| + E * (2 * |X| + E)) + eta32
  | .clampLow _, _, E => E

variable [hw : HwFp]

/-- **Error transfer through an epilogue.** -/
theorem Epilogue.approx (e : Epilogue) {C : BitVec 32} {X E : ℝ} (hC : Approx C X E)
    (hR : e.RangeOK X E) : Approx (e.apply C) (e.applyR X) (e.errBound X E) := by
  cases e with
  | id => exact hC
  | relu => exact epilogue_relu hC
  | scale s => exact epilogue_scale hC hR.1 hR.2
  | bias b => exact epilogue_bias hC hR.1 hR.2
  | scaleRelu s => exact epilogue_relu (epilogue_scale hC hR.1 hR.2)
  | affine s b => exact epilogue_bias (epilogue_scale hC hR.1 hR.2.1) hR.2.2.1 hR.2.2.2
  | affineRelu s b =>
      exact epilogue_relu (epilogue_bias (epilogue_scale hC hR.1 hR.2.1) hR.2.2.1 hR.2.2.2)
  | exp2 => exact hR.elim
  | square => exact epilogue_square hC hR.1 hR.2
  | clampLow lo => exact epilogue_max hC hR

/-- **GEMM element error from the tensor equality.** -/
theorem gemm_approx_of_holds {h : HBM} {v : MatView} {epi : Epilogue} {A Bt : MatBf16} {Kt : Nat}
    (hH : HoldsF32 h v (gemm epi A Bt Kt)) {ε η : ℝ} (hW : WmmaDotAcc hw ε η) {i j : Nat}
    (hi : i < v.rows) (hj : j < v.cols)
    (hA : ∀ k, k < 16 * Kt → Bf16NormOrZero (A i k))
    (hB : ∀ k, k < 16 * Kt → Bf16NormOrZero (Bt j k))
    (hRange : (1 + ε) ^ Kt * absBlockDot A Bt Kt i j + Kt * (1 + ε) ^ Kt * η ≤ wmmaRange)
    (hE : epi.RangeOK (realBlockDot A Bt Kt i j) (gemmErrBound ε η Kt (absBlockDot A Bt Kt i j))) :
    Approx (readF32 h v i j) (TOp.evalR (.gemm epi Kt) [decodeBf16 A, decodeBf16 Bt] i j)
      (epi.errBound (realBlockDot A Bt Kt i j) (gemmErrBound ε η Kt (absBlockDot A Bt Kt i j))) := by
  rw [hH i j hi hj]
  exact epi.approx (wmmaBlockDotBv_err hW A Bt Kt i j hA hB hRange) hE

/-- **End to end for `gemm128Ablation2x4Hoisted1Deep`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `.id(A · B)`. -/
theorem gemm128Ablation2x4Hoisted1Deep_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 1) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 1) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 1) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 1) * absBlockDot A Bt (2 * (u32s 2).toNat + 1) i j + (2 * (u32s 2).toNat + 1 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 1) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK .id (realBlockDot A Bt (2 * (u32s 2).toNat + 1) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 1) (absBlockDot A Bt (2 * (u32s 2).toNat + 1) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec gemm128Ablation2x4Hoisted1DeepVerified.emitted
      (gridInit (vkLaunch gemm128Ablation2x4Hoisted1DeepVerified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm .id (2 * (u32s 2).toNat + 1)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound .id (realBlockDot A Bt (2 * (u32s 2).toNat + 1) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 1) (absBlockDot A Bt (2 * (u32s 2).toNat + 1) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := gemm128Ablation2x4Hoisted1Deep_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128FastRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `.id(A · B)`. -/
theorem multiWaveWmmaGemm128FastRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK .id (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128FastRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm .id (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound .id (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128FastRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128ReluRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `.relu(A · B)`. -/
theorem multiWaveWmmaGemm128ReluRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK .relu (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm .relu (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound .relu (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ReluRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128ScaleRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `(.scale (u32s 3))(A · B)`. -/
theorem multiWaveWmmaGemm128ScaleRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK (.scale (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm (.scale (u32s 3)) (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound (.scale (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ScaleRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128BiasAddRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `(.bias (u32s 3))(A · B)`. -/
theorem multiWaveWmmaGemm128BiasAddRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK (.bias (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128BiasAddRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128BiasAddRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm (.bias (u32s 3)) (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound (.bias (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128BiasAddRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128ScaleReluRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `(.scaleRelu (u32s 3))(A · B)`. -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK (.scaleRelu (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm (.scaleRelu (u32s 3)) (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound (.scaleRelu (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ScaleReluRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128AffineRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `(.affine (u32s 3) (u32s 4))(A · B)`. -/
theorem multiWaveWmmaGemm128AffineRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK (.affine (u32s 3) (u32s 4)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm (.affine (u32s 3) (u32s 4)) (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound (.affine (u32s 3) (u32s 4)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128AffineRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128AffineReluRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `(.affineRelu (u32s 3) (u32s 4))(A · B)`. -/
theorem multiWaveWmmaGemm128AffineReluRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK (.affineRelu (u32s 3) (u32s 4)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm (.affineRelu (u32s 3) (u32s 4)) (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound (.affineRelu (u32s 3) (u32s 4)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128AffineReluRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128SquareRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `.square(A · B)`. -/
theorem multiWaveWmmaGemm128SquareRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK .square (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128SquareRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128SquareRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm .square (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound .square (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128SquareRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

/-- **End to end for `multiWaveWmmaGemm128ClampLowRdna3`**: every complete concurrent execution of the emitted binary leaves,
at every element of the `128 gy × 128 gx` output, a finite float within the GEMM forward-error
bound (through the epilogue) of the real `(.clampLow (u32s 3))(A · B)`. -/
theorem multiWaveWmmaGemm128ClampLowRdna3_endToEnd (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (hFinA : ∀ i k, i < 128 * gy → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (A i k))
    (hFinB : ∀ j k, j < 128 * gx → k < 16 * (2 * (u32s 2).toNat + 2) → Bf16NormOrZero (Bt j k))
    (hRange : ∀ i j, i < 128 * gy → j < 128 * gx →
      (1 + ε) ^ (2 * (u32s 2).toNat + 2) * absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j + (2 * (u32s 2).toNat + 2 : Nat) * (1 + ε) ^ (2 * (u32s 2).toNat + 2) * η ≤ wmmaRange)
    (hEpi : ∀ i j, i < 128 * gy → j < 128 * gx →
      Epilogue.RangeOK (.clampLow (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
        (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ClampLowRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ClampLowRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ i j, i < 128 * gy → j < 128 * gx →
      Approx (readF32 gsF.hbm (gemmCView ptrs u32s gx gy) i j)
        (TOp.evalR (.gemm (.clampLow (u32s 3)) (2 * (u32s 2).toNat + 2)) [decodeBf16 A, decodeBf16 Bt] i j)
        (Epilogue.errBound (.clampLow (u32s 3)) (realBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)
          (gemmErrBound ε η (2 * (u32s 2).toNat + 2) (absBlockDot A Bt (2 * (u32s 2).toNat + 2) i j)))) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ClampLowRdna3_tensor_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn hsep hC hExec
  exact ⟨fun i j hi hj => gemm_approx_of_holds hT hW hi hj (fun k hk => hFinA i k hi hk)
    (fun k hk => hFinB j k hj hk) (hRange i j hi hj) (hEpi i j hi hj), hF⟩

-- ===========================================================================
-- RMS-type normalisations
-- ===========================================================================

omit [hw : HwFp] in
theorem rmsNormW_evalR_eq' (k : Nat) (X E W : MatF32) (i j : Nat) :
    TOp.evalR (.rmsNormW k) [decodeF32 X, decodeF32 E, decodeF32 W] i j =
      f32Val (X i j) / (sumSq (X i) k + f32Val (E i j)) * f32Val (W i j) := by
  rw [rmsNormW_evalR_eq]; ring

omit [hw : HwFp] in
theorem rmsNorm_evalR_eq (k : Nat) (X E : MatF32) (i j : Nat) :
    TOp.evalR (.rmsNorm k) [decodeF32 X, decodeF32 E] i j =
      f32Val (X i j) / (sumSq (X i) k + f32Val (E i j)) := by
  simp only [TOp.evalR, rmsNormR, argR, List.getD_cons_zero, List.getD_cons_succ, decodeF32]
  unfold sumSq
  rfl

/-- **End to end for `rms_var_norm_128_wg4`**: every element of the output is a finite float
within relative `2^-18` (plus an underflow term) of the real `x · wt / (Σ x² + eps)`, under the
documented `v_rcp_f32` accuracy and a denominator range `[2^-100, 2^100]`. -/
theorem rmsVarNorm128Wg4Fp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Eps Wt : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Eps)
    (hWt : HoldsF32 hbm₀ (laneView (ptrs 2) gx 128) Wt)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {εr : ℝ} (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (hFin : ∀ r j, r < gx → j < 128 → f32Fin (X r j))
    (hE : ∀ r c, r < gx → c < 128 → f32Fin (Eps r c) ∧ 0 ≤ f32Val (Eps r c))
    (hW : ∀ r c, r < gx → c < 128 → f32Fin (Wt r c) ∧ |f32Val (Wt r c)| ≤ 2 ^ 60)
    (hD : ∀ r c, r < gx → c < 128 → 1 / 2 ^ 100 ≤ sumSq (X r) 7 + f32Val (Eps r c) ∧
      sumSq (X r) 7 + f32Val (Eps r c) ≤ 2 ^ 100)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 128 →
      let out := readF32 gsF.hbm (laneView (ptrs 3) gx 128) r c
      let y := TOp.evalR (.rmsNormW 7) [decodeF32 X, decodeF32 Eps, decodeF32 Wt] r c
      f32Fin out ∧ |f32Val out - y| ≤ 1 / 2 ^ 18 * |y| + (2 * |f32Val (Wt r c)| + 1) * eta32) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 3) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := rmsVarNorm128Wg4Fp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ X Eps Wt
    hX hEps hWt hB hSep hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  simp only
  rw [hT r c hr hc, rmsNormW_evalR_eq']
  exact rmsNormWt_err_simple hR hεr (X r) 7 (by norm_num) (Eps r c) (Wt r c)
    (fun j hj => hFin r j hr (by simpa using hj)) (hE r c hr hc).1 (hE r c hr hc).2
    (hW r c hr hc).1 (hW r c hr hc).2 (hD r c hr hc).1 (hD r c hr hc).2 c (by simpa using hc)

/-- **End to end for `rmsVarNorm64Wg2Fp32Rdna3`**: every element of the output is a finite float within relative
`2^-19` (plus an underflow term) of the real `x / (Σ x² + eps)`. -/
theorem rmsVarNorm64Wg2Fp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches rmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Eps : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 1) gx 64) Eps)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {εr : ℝ} (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (hFin : ∀ r j, r < gx → j < 64 → f32Fin (X r j))
    (hE : ∀ r c, r < gx → c < 64 → f32Fin (Eps r c) ∧ 0 ≤ f32Val (Eps r c))
    (hD : ∀ r c, r < gx → c < 64 → 1 / 2 ^ 100 ≤ sumSq (X r) 6 + f32Val (Eps r c) ∧
      sumSq (X r) 6 + f32Val (Eps r c) ≤ 2 ^ 100)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch rmsVarNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 64 →
      let out := readF32 gsF.hbm (laneView (ptrs 2) gx 64) r c
      let y := TOp.evalR (.rmsNorm 6) [decodeF32 X, decodeF32 Eps] r c
      f32Fin out ∧ |f32Val out - y| ≤ 1 / 2 ^ 19 * |y| + eta32) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := rmsVarNorm64Wg2Fp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ X Eps
    hX hEps hB hSep hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  simp only
  rw [hT r c hr hc, rmsNorm_evalR_eq]
  exact rmsNorm_err_simple hR hεr (X r) 6 (by norm_num) (Eps r c)
    (fun j hj => hFin r j hr (by simpa using hj)) (hE r c hr hc).1 (hE r c hr hc).2
    (hD r c hr hc).1 (hD r c hr hc).2 c (by simpa using hc)

/-- **End to end for `l2EnergyNorm256Wg8Fp32Rdna3`**: every element of the output is a finite float within relative
`2^-19` (plus an underflow term) of the real `x / (Σ x² + eps)`. -/
theorem l2EnergyNorm256Wg8Fp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches l2EnergyNorm256Wg8Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Eps : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 256) X)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 1) gx 256) Eps)
    (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated l2EnergyNorm256Wg8Fp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {εr : ℝ} (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (hFin : ∀ r j, r < gx → j < 256 → f32Fin (X r j))
    (hE : ∀ r c, r < gx → c < 256 → f32Fin (Eps r c) ∧ 0 ≤ f32Val (Eps r c))
    (hD : ∀ r c, r < gx → c < 256 → 1 / 2 ^ 100 ≤ sumSq (X r) 8 + f32Val (Eps r c) ∧
      sumSq (X r) 8 + f32Val (Eps r c) ≤ 2 ^ 100)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch l2EnergyNorm256Wg8Fp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 256 →
      let out := readF32 gsF.hbm (laneView (ptrs 2) gx 256) r c
      let y := TOp.evalR (.rmsNorm 8) [decodeF32 X, decodeF32 Eps] r c
      f32Fin out ∧ |f32Val out - y| ≤ 1 / 2 ^ 19 * |y| + eta32) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 256) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := l2EnergyNorm256Wg8Fp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ X Eps
    hX hEps hB hSep hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  simp only
  rw [hT r c hr hc, rmsNorm_evalR_eq]
  exact rmsNorm_err_simple hR hεr (X r) 8 (by norm_num) (Eps r c)
    (fun j hj => hFin r j hr (by simpa using hj)) (hE r c hr hc).1 (hE r c hr hc).2
    (hD r c hr hc).1 (hD r c hr hc).2 c (by simpa using hc)

-- ===========================================================================
-- Element-wise maps
-- ===========================================================================

/-- **End to end for `wg4_wave_bias_relu`**: `max(x + b, c)` with one rounding. -/
theorem wg4WaveBiasReluFp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Bs Cl : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hBs : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Bs)
    (hCl : HoldsF32 hbm₀ (laneView (ptrs 2) gx 128) Cl)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveBiasReluFp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    (hFin : ∀ r c, r < gx → c < 128 → f32Fin (X r c) ∧ f32Fin (Bs r c) ∧ f32Fin (Cl r c))
    (hRange : ∀ r c, r < gx → c < 128 → |f32Val (X r c) + f32Val (Bs r c)| ≤ omega32)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveBiasReluFp32Rdna3Verified.emitted
      (gridInit (vkLaunch wg4WaveBiasReluFp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 128 →
      Approx (readF32 gsF.hbm (laneView (ptrs 3) gx 128) r c)
        (TOp.evalR .biasRelu [decodeF32 X, decodeF32 Bs, decodeF32 Cl] r c)
        (u32 * |f32Val (X r c) + f32Val (Bs r c)| + eta32)) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 3) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := wg4WaveBiasReluFp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ X Bs Cl
    hX hBs hCl hB hSep hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  rw [hT r c hr hc]
  obtain ⟨h1, h2, h3⟩ := hFin r c hr hc
  have hadd := f32Add_roundsTo _ _ h1 h2 (hRange r c hr hc)
  exact epilogue_max ⟨hadd.fin, hadd.err⟩ h3

/-- **End to end for `wg8_wave_axpy`**: `fma(a, x, y)` with a single rounding. -/
theorem wg8WaveAxpyFp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (Al X Y : MatF32)
    (hAl : HoldsF32 hbm₀ (laneView (ptrs 0) gx 256) Al)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 1) gx 256) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 2) gx 256) Y)
    (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveAxpyFp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    (hFin : ∀ r c, r < gx → c < 256 → f32Fin (Al r c) ∧ f32Fin (X r c) ∧ f32Fin (Y r c))
    (hRange : ∀ r c, r < gx → c < 256 →
      |f32Val (Al r c) * f32Val (X r c) + f32Val (Y r c)| ≤ omega32)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveAxpyFp32Rdna3Verified.emitted
      (gridInit (vkLaunch wg8WaveAxpyFp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 256 →
      RoundsTo (readF32 gsF.hbm (laneView (ptrs 3) gx 256) r c)
        (TOp.evalR .axpy [decodeF32 Al, decodeF32 X, decodeF32 Y] r c)) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 3) gx 256) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := wg8WaveAxpyFp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ Al X Y
    hAl hX hY hB hSep hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  rw [hT r c hr hc]
  obtain ⟨h1, h2, h3⟩ := hFin r c hr hc
  exact f32Fma_roundsTo _ _ _ h1 h2 h3 (hRange r c hr hc)

-- ===========================================================================
-- Softmax with shift
-- ===========================================================================

omit [hw : HwFp] in
theorem softmaxShift_evalR_eq (k : Nat) (X Y : MatF32) (i j : Nat) :
    TOp.evalR (.softmaxShift k) [decodeF32 X, decodeF32 Y] i j =
      (2 : ℝ) ^ (f32Val (X i j) - f32Val (Y i j)) / softmaxDen (X i) (Y i) k := rfl

/-- **End to end for `expSumNorm32Fp32Rdna3`** (row softmax with shift over rows of 32): every output element is
a finite float within relative `3·λ + 2^-19` (plus `2^-125`) of the real softmax
`2^(x - y) / Σ 2^(x - y)`, under `Exp2Acc` / `RcpAcc`, when the shift dominates each row
(`x ≤ y`, attained) with spread at most `A`. -/
theorem expSumNorm32Fp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm32Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 32) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 32) Y)
    (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {εe ηe εr : ℝ} (hE : Exp2Acc hw εe ηe) (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (hηe : ηe ≤ 1 / 2 ^ 126) (A : ℝ) (hlam : expLeafRel εe A ≤ 1 / 2 ^ 8)
    (hFin : ∀ r j, r < gx → j < 32 → f32Fin (X r j) ∧ f32Fin (Y r j))
    (hneg : ∀ r j, r < gx → j < 32 → f32Val (X r j) ≤ f32Val (Y r j))
    (hA : ∀ r j, r < gx → j < 32 → f32Val (Y r j) - f32Val (X r j) ≤ A)
    (hmax : ∀ r, r < gx → ∃ j₀, j₀ < 32 ∧ f32Val (X r j₀) = f32Val (Y r j₀))
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm32Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm32Fp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 32 →
      let out := readF32 gsF.hbm (laneView (ptrs 2) gx 32) r c
      let p := TOp.evalR (.softmaxShift 5) [decodeF32 X, decodeF32 Y] r c
      f32Fin out ∧ |f32Val out - p| ≤ (3 * expLeafRel εe A + 1 / 2 ^ 19) * p + 1 / 2 ^ 125) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 32) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := expSumNorm32Fp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ X Y
    hX hY hB hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  simp only
  rw [hT r c hr hc, softmaxShift_evalR_eq]
  obtain ⟨j₀, hj₀, he⟩ := hmax r hr
  exact softmax_err_simple hE hR hεr hηe (X r) (Y r) 5 (by norm_num) A
    (fun j hj => (hFin r j hr (by simpa using hj)).1) (fun j hj => (hFin r j hr (by simpa using hj)).2)
    (fun j hj => hneg r j hr (by simpa using hj)) (fun j hj => hA r j hr (by simpa using hj))
    ⟨j₀, by simpa using hj₀, he⟩ hlam c (by simpa using hc)

/-- **End to end for `expSumNorm64Wg2Fp32Rdna3`** (row softmax with shift over rows of 64): every output element is
a finite float within relative `3·λ + 2^-19` (plus `2^-125`) of the real softmax
`2^(x - y) / Σ 2^(x - y)`, under `Exp2Acc` / `RcpAcc`, when the shift dominates each row
(`x ≤ y`, attained) with spread at most `A`. -/
theorem expSumNorm64Wg2Fp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 64) Y)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {εe ηe εr : ℝ} (hE : Exp2Acc hw εe ηe) (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (hηe : ηe ≤ 1 / 2 ^ 126) (A : ℝ) (hlam : expLeafRel εe A ≤ 1 / 2 ^ 8)
    (hFin : ∀ r j, r < gx → j < 64 → f32Fin (X r j) ∧ f32Fin (Y r j))
    (hneg : ∀ r j, r < gx → j < 64 → f32Val (X r j) ≤ f32Val (Y r j))
    (hA : ∀ r j, r < gx → j < 64 → f32Val (Y r j) - f32Val (X r j) ≤ A)
    (hmax : ∀ r, r < gx → ∃ j₀, j₀ < 64 ∧ f32Val (X r j₀) = f32Val (Y r j₀))
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 64 →
      let out := readF32 gsF.hbm (laneView (ptrs 2) gx 64) r c
      let p := TOp.evalR (.softmaxShift 6) [decodeF32 X, decodeF32 Y] r c
      f32Fin out ∧ |f32Val out - p| ≤ (3 * expLeafRel εe A + 1 / 2 ^ 19) * p + 1 / 2 ^ 125) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := expSumNorm64Wg2Fp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ X Y
    hX hY hB hSep hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  simp only
  rw [hT r c hr hc, softmaxShift_evalR_eq]
  obtain ⟨j₀, hj₀, he⟩ := hmax r hr
  exact softmax_err_simple hE hR hεr hηe (X r) (Y r) 6 (by norm_num) A
    (fun j hj => (hFin r j hr (by simpa using hj)).1) (fun j hj => (hFin r j hr (by simpa using hj)).2)
    (fun j hj => hneg r j hr (by simpa using hj)) (fun j hj => hA r j hr (by simpa using hj))
    ⟨j₀, by simpa using hj₀, he⟩ hlam c (by simpa using hc)

/-- **End to end for `expSumNorm128Wg4Fp32Rdna3`** (row softmax with shift over rows of 128): every output element is
a finite float within relative `3·λ + 2^-19` (plus `2^-125`) of the real softmax
`2^(x - y) / Σ 2^(x - y)`, under `Exp2Acc` / `RcpAcc`, when the shift dominates each row
(`x ≤ y`, attained) with spread at most `A`. -/
theorem expSumNorm128Wg4Fp32Rdna3_endToEnd (gx : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Y)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {εe ηe εr : ℝ} (hE : Exp2Acc hw εe ηe) (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (hηe : ηe ≤ 1 / 2 ^ 126) (A : ℝ) (hlam : expLeafRel εe A ≤ 1 / 2 ^ 8)
    (hFin : ∀ r j, r < gx → j < 128 → f32Fin (X r j) ∧ f32Fin (Y r j))
    (hneg : ∀ r j, r < gx → j < 128 → f32Val (X r j) ≤ f32Val (Y r j))
    (hA : ∀ r j, r < gx → j < 128 → f32Val (Y r j) - f32Val (X r j) ≤ A)
    (hmax : ∀ r, r < gx → ∃ j₀, j₀ < 128 ∧ f32Val (X r j₀) = f32Val (Y r j₀))
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm128Wg4Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm128Wg4Fp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ r c, r < gx → c < 128 →
      let out := readF32 gsF.hbm (laneView (ptrs 2) gx 128) r c
      let p := TOp.evalR (.softmaxShift 7) [decodeF32 X, decodeF32 Y] r c
      f32Fin out ∧ |f32Val out - p| ≤ (3 * expLeafRel εe A + 1 / 2 ^ 19) * p + 1 / 2 ^ 125) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := expSumNorm128Wg4Fp32Rdna3_tensor_sound gx ptrs u32s kernarg hka hbm₀ X Y
    hX hY hB hSep hsep hC hExec
  refine ⟨fun r c hr hc => ?_, hF⟩
  simp only
  rw [hT r c hr hc, softmaxShift_evalR_eq]
  obtain ⟨j₀, hj₀, he⟩ := hmax r hr
  exact softmax_err_simple hE hR hεr hηe (X r) (Y r) 7 (by norm_num) A
    (fun j hj => (hFin r j hr (by simpa using hj)).1) (fun j hj => (hFin r j hr (by simpa using hj)).2)
    (fun j hj => hneg r j hr (by simpa using hj)) (fun j hj => hA r j hr (by simpa using hj))
    ⟨j₀, by simpa using hj₀, he⟩ hlam c (by simpa using hc)

end OpLean.Tensor
