/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.F32OpsErr

/-!
# Hardware accuracy hypotheses for `HwFp` (`OpLean.Numerics.HwFpLaws`)

The machine semantics leaves the three hardware floating-point functions of `class HwFp`
(`v_rcp_f32`, `v_exp_f32`, the per-element dot product of `v_wmma_f32_16x16x16_bf16`)
uninterpreted. Every real-number theorem of `OpLean.Numerics` that involves them takes one of the
following **named, documented hypotheses** as an explicit argument; nothing is assumed globally.

* `WmmaDotAcc hw ε η` — the WMMA element dot product `c + Σ_{k<16} a_k b_k` (bf16 inputs, f32
  accumulator) is computed with error at most `ε · (|c| + Σ |a_k b_k|) + η`, **for normal-or-zero
  bf16 inputs** (`Bf16NormOrZero`; the ISA leaves denormal-input handling unspecified and a flush
  of a denormal input cannot be covered by any small `(ε, η)`), finite accumulator, and
  `|c| + Σ |a_k b_k| ≤ 2¹²⁷`. The vendor documents no accuracy, summation order or
  intermediate precision for WMMA, so `(ε, η)` stays a free parameter of every GEMM bound.
  A sequential FP32 accumulation satisfies it with `ε ≈ 17·2⁻²⁴`; a fused exact-then-round dot
  product satisfies it with `(u32, 2·eta32)` (`wmmaDotAcc_fused`, `OpLean.Numerics.HwFpModel`).
* `RcpAcc hw ε` — `v_rcp_f32` on finite inputs with `2⁻¹²⁶ ≤ |x| ≤ 2¹²⁶` returns a finite value
  within relative error `ε` of `1/x`. The RDNA3 ISA guide (§16.12) states "1ULP accuracy,
  denormals are flushed"; `ε = 2⁻²²` covers every reading of "1 ulp" (`docRcpEps`).
* `Exp2Acc hw ε η` — `v_exp_f32` on finite `x ≤ 127` returns a finite non-negative value within
  `ε · 2^x + η` of the real `2^x` (`Real.rpow`). ISA: "1ULP accuracy, denormals are flushed";
  `ε = 2⁻²²`, `η = 2⁻¹²⁶` covers the flush of denormal outputs (`docExp2Eps`, `docExp2Eta`).

`hwFpLaws_satisfiable` (`OpLean.Numerics.HwFpModel`) exhibits one `HwFp` satisfying all three laws at the documented constants
(correctly rounded reciprocal / exponential, fused dot product), so the hypotheses are consistent.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang

/-- A bf16 word is finite and either zero or normal (no subnormal inputs). -/
def Bf16NormOrZero (h : BitVec 16) : Prop :=
  bf16Fin h ∧ (bf16Val h = 0 ∨ minNormal32 ≤ |bf16Val h|)

/-- Exact real value of one WMMA output element `c + Σ_{k<16} a_k b_k`. -/
noncomputable def wmmaExact (a b : Fin 16 → BitVec 16) (c : BitVec 32) : ℝ :=
  f32Val c + ∑ k, bf16Val (a k) * bf16Val (b k)

/-- Magnitude scale of one WMMA output element `|c| + Σ_{k<16} |a_k b_k|`. -/
noncomputable def wmmaScale (a b : Fin 16 → BitVec 16) (c : BitVec 32) : ℝ :=
  |f32Val c| + ∑ k, |bf16Val (a k) * bf16Val (b k)|

/-- Range bound under which the WMMA accuracy law is assumed. -/
noncomputable def wmmaRange : ℝ := 2 ^ 127

/-- **Hardware hypothesis (WMMA accuracy).** -/
structure WmmaDotAcc (hw : HwFp) (ε η : ℝ) : Prop where
  eps_nonneg : 0 ≤ ε
  eta_nonneg : 0 ≤ η
  acc : ∀ (a b : Fin 16 → BitVec 16) (c : BitVec 32),
    (∀ k, Bf16NormOrZero (a k)) → (∀ k, Bf16NormOrZero (b k)) → f32Fin c →
    wmmaScale a b c ≤ wmmaRange →
    f32Fin (hw.wmmaDot a b c) ∧
      |f32Val (hw.wmmaDot a b c) - wmmaExact a b c| ≤ ε * wmmaScale a b c + η

/-- **Hardware hypothesis (`v_rcp_f32` accuracy).** -/
structure RcpAcc (hw : HwFp) (ε : ℝ) : Prop where
  eps_nonneg : 0 ≤ ε
  acc : ∀ x : BitVec 32, f32Fin x → minNormal32 ≤ |f32Val x| → |f32Val x| ≤ 2 ^ 126 →
    f32Fin (hw.rcp x) ∧ |f32Val (hw.rcp x) - (f32Val x)⁻¹| ≤ ε * |(f32Val x)⁻¹|

/-- **Hardware hypothesis (`v_exp_f32` accuracy).** -/
structure Exp2Acc (hw : HwFp) (ε η : ℝ) : Prop where
  eps_nonneg : 0 ≤ ε
  eta_nonneg : 0 ≤ η
  acc : ∀ x : BitVec 32, f32Fin x → f32Val x ≤ 127 →
    f32Fin (hw.exp2 x) ∧ 0 ≤ f32Val (hw.exp2 x) ∧
      |f32Val (hw.exp2 x) - (2 : ℝ) ^ (f32Val x)| ≤ ε * (2 : ℝ) ^ (f32Val x) + η

/-- Documented-accuracy constant for `v_rcp_f32` ("1 ulp", read conservatively). -/
noncomputable def docRcpEps : ℝ := 1 / 2 ^ 22
/-- Documented-accuracy constant for `v_exp_f32` ("1 ulp", read conservatively). -/
noncomputable def docExp2Eps : ℝ := 1 / 2 ^ 22
/-- Absolute term for `v_exp_f32` covering the flush of denormal outputs. -/
noncomputable def docExp2Eta : ℝ := 1 / 2 ^ 126

end OpLean.Numerics
