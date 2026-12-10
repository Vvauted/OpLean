/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.HwFpLaws
public import OpLean.High.MatrixAuto

/-!
# Forward error of the blocked WMMA GEMM (`OpLean.Numerics.GemmErr`)

`wmmaBlockDotBv A Bᵀ m r c` (the bit-level value every hoisted GEMM kernel of the catalogue writes,
see `OpLean.Grid.GridGemm`) folds `m` hardware WMMA dot products over `K = 16 m` reduction
columns. Under the hardware hypothesis `WmmaDotAcc hw ε η` and normal-or-zero bf16 inputs:

  `|val - Σ_{k<16m} A[r][k]·Bᵀ[c][k]| ≤ ((1+ε)^m - 1) · Σ |A[r][k]·Bᵀ[c][k]| + m (1+ε)^m η`

(`wmmaBlockDotBv_err`, a `γ_m`-style bound in the number of WMMA steps), plus transfers through
the epilogues of the catalogue (scale, bias, affine, max/ReLU/clamp, square).
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang OpLean.High

/-- Exact real dot product of row `r` of `A` with row `c` of `Bᵀ` over `16 m` columns. -/
noncomputable def realBlockDot (A Bt : Nat → Nat → BitVec 16) (m r c : Nat) : ℝ :=
  ∑ k ∈ Finset.range (16 * m), bf16Val (A r k) * bf16Val (Bt c k)

/-- Absolute dot product `Σ |A[r][k] Bᵀ[c][k]|` (the condition scale of the GEMM bound). -/
noncomputable def absBlockDot (A Bt : Nat → Nat → BitVec 16) (m r c : Nat) : ℝ :=
  ∑ k ∈ Finset.range (16 * m), |bf16Val (A r k) * bf16Val (Bt c k)|

/-- The GEMM error bound after `m` WMMA steps. -/
noncomputable def gemmErrBound (ε η : ℝ) (m : Nat) (S : ℝ) : ℝ :=
  ((1 + ε) ^ m - 1) * S + m * (1 + ε) ^ m * η

theorem realBlockDot_succ (A Bt : Nat → Nat → BitVec 16) (m r c : Nat) :
    realBlockDot A Bt (m + 1) r c = realBlockDot A Bt m r c +
      ∑ k : Fin 16, bf16Val (A r (16 * m + k.val)) * bf16Val (Bt c (16 * m + k.val)) := by
  unfold realBlockDot
  rw [show 16 * (m + 1) = 16 * m + 16 by ring, Finset.sum_range_add]
  congr 1

theorem absBlockDot_succ (A Bt : Nat → Nat → BitVec 16) (m r c : Nat) :
    absBlockDot A Bt (m + 1) r c = absBlockDot A Bt m r c +
      ∑ k : Fin 16, |bf16Val (A r (16 * m + k.val)) * bf16Val (Bt c (16 * m + k.val))| := by
  unfold absBlockDot
  rw [show 16 * (m + 1) = 16 * m + 16 by ring, Finset.sum_range_add]
  congr 1

theorem absBlockDot_nonneg (A Bt : Nat → Nat → BitVec 16) (m r c : Nat) :
    0 ≤ absBlockDot A Bt m r c := Finset.sum_nonneg (fun _ _ => abs_nonneg _)

theorem absBlockDot_mono (A Bt : Nat → Nat → BitVec 16) {m n : Nat} (h : m ≤ n) (r c : Nat) :
    absBlockDot A Bt m r c ≤ absBlockDot A Bt n r c := by
  unfold absBlockDot
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 (by omega))
    (fun _ _ _ => abs_nonneg _)

theorem abs_realBlockDot_le (A Bt : Nat → Nat → BitVec 16) (m r c : Nat) :
    |realBlockDot A Bt m r c| ≤ absBlockDot A Bt m r c := Finset.abs_sum_le_sum_abs _ _

/-- **Forward error of the blocked WMMA dot product** (`γ`-style in the number `m` of WMMA
steps; `K = 16 m`). -/
theorem wmmaBlockDotBv_err [hw : HwFp] {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (A Bt : Nat → Nat → BitVec 16) (m r c : Nat)
    (hA : ∀ k, k < 16 * m → Bf16NormOrZero (A r k))
    (hB : ∀ k, k < 16 * m → Bf16NormOrZero (Bt c k))
    (hRange : (1 + ε) ^ m * absBlockDot A Bt m r c + m * (1 + ε) ^ m * η ≤ wmmaRange) :
    f32Fin (wmmaBlockDotBv A Bt m r c) ∧
      |f32Val (wmmaBlockDotBv A Bt m r c) - realBlockDot A Bt m r c| ≤
        gemmErrBound ε η m (absBlockDot A Bt m r c) := by
  have hε := hW.eps_nonneg
  have hη := hW.eta_nonneg
  have h1ε : (1 : ℝ) ≤ 1 + ε := by linarith
  suffices H : ∀ t, t ≤ m → f32Fin (wmmaBlockDotBv A Bt t r c) ∧
      |f32Val (wmmaBlockDotBv A Bt t r c) - realBlockDot A Bt t r c| ≤
        gemmErrBound ε η t (absBlockDot A Bt t r c) from H m le_rfl
  intro t
  induction t with
  | zero =>
    intro _
    simp [wmmaBlockDotBv_zero, realBlockDot, gemmErrBound, f32Fin_zero]
  | succ t ih =>
    intro ht
    obtain ⟨hfin, herr⟩ := ih (by omega)
    set S := wmmaBlockDotBv A Bt t r c with hS
    set a : Fin 16 → BitVec 16 := fun k => A r (16 * t + k.val) with ha
    set b : Fin 16 → BitVec 16 := fun k => Bt c (16 * t + k.val) with hb
    have hstep : wmmaBlockDotBv A Bt (t + 1) r c = hw.wmmaDot a b S := wmmaBlockDotBv_succ _ _ _ _ _
    set At := absBlockDot A Bt t r c
    set P := ∑ k : Fin 16, |bf16Val (a k) * bf16Val (b k)| with hP
    have hP0 : 0 ≤ P := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
    have hAt0 : 0 ≤ At := absBlockDot_nonneg _ _ _ _ _
    have hAsucc : absBlockDot A Bt (t + 1) r c = At + P := absBlockDot_succ _ _ _ _ _
    have hRsucc : realBlockDot A Bt (t + 1) r c = realBlockDot A Bt t r c +
        ∑ k : Fin 16, bf16Val (a k) * bf16Val (b k) := realBlockDot_succ _ _ _ _ _
    have hpow_t : (1 : ℝ) ≤ (1 + ε) ^ t := one_le_pow₀ h1ε
    have hpow_mono : (1 + ε) ^ t ≤ (1 + ε) ^ m := pow_le_pow_right₀ h1ε (by omega)
    have hpow_mono' : (1 + ε) ^ (t + 1) ≤ (1 + ε) ^ m := pow_le_pow_right₀ h1ε ht
    -- magnitude of the running sum
    have hSabs : |f32Val S| ≤ (1 + ε) ^ t * At + t * (1 + ε) ^ t * η := by
      have h1 : |f32Val S| ≤ |f32Val S - realBlockDot A Bt t r c| + |realBlockDot A Bt t r c| := by
        have := abs_sub_abs_le_abs_sub (f32Val S) (realBlockDot A Bt t r c); linarith
      have h2 := abs_realBlockDot_le A Bt t r c
      unfold gemmErrBound at herr
      nlinarith
    have hAm : At + P ≤ absBlockDot A Bt m r c := by
      rw [← hAsucc]; exact absBlockDot_mono _ _ ht _ _
    have hscale : wmmaScale a b S ≤ |f32Val S| + P := le_rfl
    have hrange : wmmaScale a b S ≤ wmmaRange := by
      refine le_trans hscale (le_trans ?_ hRange)
      have htm : (t : ℝ) ≤ m := by exact_mod_cast (by omega : t ≤ m)
      have e1 : (1 + ε) ^ t * At ≤ (1 + ε) ^ m * At := mul_le_mul_of_nonneg_right hpow_mono hAt0
      have e2 : P ≤ (1 + ε) ^ m * P := le_mul_of_one_le_left hP0 (le_trans hpow_t hpow_mono)
      have e3 : (t : ℝ) * (1 + ε) ^ t * η ≤ m * (1 + ε) ^ m * η := by
        apply mul_le_mul_of_nonneg_right _ hη
        exact mul_le_mul htm hpow_mono (by positivity) (by positivity)
      have e4 : (1 + ε) ^ m * (At + P) ≤ (1 + ε) ^ m * absBlockDot A Bt m r c :=
        mul_le_mul_of_nonneg_left hAm (by positivity)
      nlinarith
    obtain ⟨hfin', herr'⟩ := hW.acc a b S (fun k => hA _ (by omega)) (fun k => hB _ (by omega))
      hfin hrange
    refine ⟨hstep ▸ hfin', ?_⟩
    rw [hstep, hAsucc, hRsucc]
    unfold wmmaExact at herr'
    unfold gemmErrBound at herr ⊢
    have htri : |f32Val (hw.wmmaDot a b S) - (realBlockDot A Bt t r c + ∑ k : Fin 16, bf16Val (a k) * bf16Val (b k))|
        ≤ |f32Val (hw.wmmaDot a b S) - (f32Val S + ∑ k : Fin 16, bf16Val (a k) * bf16Val (b k))| +
          |f32Val S - realBlockDot A Bt t r c| := by
      have := abs_add_le (f32Val (hw.wmmaDot a b S) - (f32Val S + ∑ k : Fin 16, bf16Val (a k) * bf16Val (b k)))
        (f32Val S - realBlockDot A Bt t r c)
      have e : f32Val (hw.wmmaDot a b S) - (f32Val S + ∑ k : Fin 16, bf16Val (a k) * bf16Val (b k)) +
          (f32Val S - realBlockDot A Bt t r c) = f32Val (hw.wmmaDot a b S) -
          (realBlockDot A Bt t r c + ∑ k : Fin 16, bf16Val (a k) * bf16Val (b k)) := by ring
      rw [e] at this; exact this
    have hsc : wmmaScale a b S ≤ (1 + ε) ^ t * At + t * (1 + ε) ^ t * η + P := by linarith
    have hpe : ε * P ≤ ((1 + ε) ^ (t + 1) - 1) * P := by
      apply mul_le_mul_of_nonneg_right _ hP0
      have : 1 + ε ≤ (1 + ε) ^ (t + 1) := by
        calc 1 + ε = (1 + ε) ^ 1 := (pow_one _).symm
          _ ≤ (1 + ε) ^ (t + 1) := pow_le_pow_right₀ h1ε (by omega)
      linarith
    have hpow_succ : (1 + ε) ^ (t + 1) = (1 + ε) ^ t * (1 + ε) := pow_succ _ _
    have hone : (1 : ℝ) ≤ (1 + ε) ^ (t + 1) := one_le_pow₀ h1ε
    have hεsc : ε * wmmaScale a b S ≤ ε * ((1 + ε) ^ t * At + t * (1 + ε) ^ t * η + P) :=
      mul_le_mul_of_nonneg_left hsc hε
    push_cast
    rw [hpow_succ] at hpe hone ⊢
    nlinarith

/-- Simplified GEMM bound: if `m ε ≤ 1/2` then the error is at most
`2 m ε Σ|a b| + 2 m η` (using `(1+ε)^m ≤ 1 + 2 m ε` for `m ε ≤ 1/2`). -/
theorem one_add_pow_le (ε : ℝ) (hε : 0 ≤ ε) (m : Nat) (hm : m * ε ≤ 1 / 2) :
    (1 + ε) ^ m ≤ 1 + 2 * m * ε := by
  have hexp : (1 + ε) ^ m ≤ Real.exp (m * ε) := by
    calc (1 + ε) ^ m ≤ (Real.exp ε) ^ m := by
          apply pow_le_pow_left₀ (by linarith); linarith [Real.add_one_le_exp ε]
      _ = Real.exp (m * ε) := by rw [← Real.exp_nat_mul]
  have hx0 : 0 ≤ (m : ℝ) * ε := by positivity
  -- exp x ≤ 1 + 2x on [0, 1/2]: exp x ≤ 1/(1-x) ≤ 1 + 2x
  have hb : Real.exp (m * ε) ≤ 1 / (1 - m * ε) := by
    rw [le_div_iff₀ (by linarith)]
    have := Real.add_one_le_exp (-(m * ε))
    have h2 : Real.exp (m * ε) * Real.exp (-(m * ε)) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [Real.exp_pos (m * ε)]
  have hc : 1 / (1 - m * ε) ≤ 1 + 2 * m * ε := by
    rw [div_le_iff₀ (by linarith)]; nlinarith
  linarith

theorem wmmaBlockDotBv_err_simple [hw : HwFp] {ε η : ℝ} (hW : WmmaDotAcc hw ε η)
    (A Bt : Nat → Nat → BitVec 16) (m r c : Nat)
    (hA : ∀ k, k < 16 * m → Bf16NormOrZero (A r k))
    (hB : ∀ k, k < 16 * m → Bf16NormOrZero (Bt c k))
    (hmε : m * ε ≤ 1 / 2)
    (hRange : 2 * absBlockDot A Bt m r c + 2 * m * η ≤ wmmaRange) :
    f32Fin (wmmaBlockDotBv A Bt m r c) ∧
      |f32Val (wmmaBlockDotBv A Bt m r c) - realBlockDot A Bt m r c| ≤
        2 * m * ε * absBlockDot A Bt m r c + 2 * m * η := by
  have hε := hW.eps_nonneg
  have hη := hW.eta_nonneg
  have hp := one_add_pow_le ε hε m hmε
  have hp2 : (1 + ε) ^ m ≤ 2 := by linarith
  have hS := absBlockDot_nonneg A Bt m r c
  have hm0 : (0 : ℝ) ≤ m := by positivity
  have hR : (1 + ε) ^ m * absBlockDot A Bt m r c + m * (1 + ε) ^ m * η ≤ wmmaRange := by
    have e1 : (1 + ε) ^ m * absBlockDot A Bt m r c ≤ 2 * absBlockDot A Bt m r c :=
      mul_le_mul_of_nonneg_right hp2 hS
    have e2 : (m : ℝ) * (1 + ε) ^ m * η ≤ 2 * m * η := by
      have : (m : ℝ) * (1 + ε) ^ m ≤ m * 2 := mul_le_mul_of_nonneg_left hp2 hm0
      nlinarith
    linarith
  obtain ⟨hf, he⟩ := wmmaBlockDotBv_err hW A Bt m r c hA hB hR
  refine ⟨hf, le_trans he ?_⟩
  unfold gemmErrBound
  have e1 : ((1 + ε) ^ m - 1) * absBlockDot A Bt m r c ≤ 2 * m * ε * absBlockDot A Bt m r c :=
    mul_le_mul_of_nonneg_right (by linarith) hS
  have e2 : (m : ℝ) * (1 + ε) ^ m * η ≤ 2 * m * η := by
    have : (m : ℝ) * (1 + ε) ^ m ≤ m * 2 := mul_le_mul_of_nonneg_left hp2 hm0
    nlinarith
  linarith

-- ---------------------------------------------------------------------------
-- Epilogue transfers
-- ---------------------------------------------------------------------------

/-- Generic transfer: a rounded operation applied to an approximation `y` of `Y` (error `F`). -/
theorem RoundsTo.err_trans {w : BitVec 32} {y Y F : ℝ} (h : RoundsTo w y) (hF : |y - Y| ≤ F) :
    |f32Val w - Y| ≤ F + u32 * (|Y| + F) + eta32 := by
  have h1 := h.err
  have h2 : |y| ≤ |Y| + F := by
    have := abs_sub_abs_le_abs_sub y Y; linarith
  have h3 : |f32Val w - Y| ≤ |f32Val w - y| + |y - Y| := abs_sub_le _ _ _
  have := u32_pos
  nlinarith

/-- An f32 word `C` approximating the real `X` within `E`. -/
def Approx (C : BitVec 32) (X E : ℝ) : Prop := f32Fin C ∧ |f32Val C - X| ≤ E

theorem Approx.abs_le {C : BitVec 32} {X E : ℝ} (h : Approx C X E) : |f32Val C| ≤ |X| + E := by
  have := abs_sub_abs_le_abs_sub (f32Val C) X; linarith [h.2]

/-- Scale epilogue `f32Mul C s`. -/
theorem epilogue_scale {C s : BitVec 32} {X E : ℝ} (hC : Approx C X E) (hs : f32Fin s)
    (hR : (|X| + E) * |f32Val s| ≤ omega32) :
    Approx (f32Mul C s) (X * f32Val s)
      (|f32Val s| * E + u32 * (|X * f32Val s| + |f32Val s| * E) + eta32) := by
  have hr : |f32Val C * f32Val s| ≤ omega32 := by
    rw [abs_mul]; exact le_trans (mul_le_mul_of_nonneg_right hC.abs_le (abs_nonneg _)) hR
  have h := f32Mul_roundsTo C s hC.1 hs hr
  refine ⟨h.fin, h.err_trans ?_⟩
  rw [← sub_mul, abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_left hC.2 (abs_nonneg _)

/-- Bias epilogue `f32Add C b`. -/
theorem epilogue_bias {C b : BitVec 32} {X E : ℝ} (hC : Approx C X E) (hb : f32Fin b)
    (hR : |X + f32Val b| + E ≤ omega32) :
    Approx (f32Add C b) (X + f32Val b) (E + u32 * (|X + f32Val b| + E) + eta32) := by
  have hr : |f32Val C + f32Val b| ≤ omega32 := by
    have : |f32Val C + f32Val b| ≤ |X + f32Val b| + |f32Val C - X| := by
      have := abs_sub_abs_le_abs_sub (f32Val C + f32Val b) (X + f32Val b)
      have e : f32Val C + f32Val b - (X + f32Val b) = f32Val C - X := by ring
      rw [e] at this; linarith
    linarith [hC.2]
  have h := f32Add_roundsTo C b hC.1 hb hr
  refine ⟨h.fin, h.err_trans ?_⟩
  have e : f32Val C + f32Val b - (X + f32Val b) = f32Val C - X := by ring
  rw [e]; exact hC.2

/-- Max epilogue `f32Max C lo` (ReLU for `lo = +0`, clamp-low in general): exact, 1-Lipschitz. -/
theorem epilogue_max {C lo : BitVec 32} {X E : ℝ} (hC : Approx C X E) (hlo : f32Fin lo) :
    Approx (f32Max C lo) (max X (f32Val lo)) E := by
  obtain ⟨hf, hv⟩ := f32Max_val C lo hC.1 hlo
  refine ⟨hf, ?_⟩
  rw [hv]
  exact le_trans (abs_max_sub_max_le_abs _ _ _) hC.2

/-- ReLU epilogue `f32Max C 0`. -/
theorem epilogue_relu {C : BitVec 32} {X E : ℝ} (hC : Approx C X E) :
    Approx (f32Max C 0#32) (max X 0) E := by
  have := epilogue_max hC f32Fin_zero
  rwa [f32Val_zero] at this

/-- Square epilogue `f32Mul C C`. -/
theorem epilogue_square {C : BitVec 32} {X E : ℝ} (hC : Approx C X E) (hE : 0 ≤ E)
    (hR : (|X| + E) * (|X| + E) ≤ omega32) :
    Approx (f32Mul C C) (X * X) (E * (2 * |X| + E) + u32 * (|X * X| + E * (2 * |X| + E)) + eta32) := by
  have hCabs := hC.abs_le
  have hr : |f32Val C * f32Val C| ≤ omega32 := by
    rw [abs_mul]; exact le_trans (mul_le_mul hCabs hCabs (abs_nonneg _) (by positivity)) hR
  have h := f32Mul_roundsTo C C hC.1 hC.1 hr
  refine ⟨h.fin, h.err_trans ?_⟩
  have e : f32Val C * f32Val C - X * X = (f32Val C - X) * (f32Val C + X) := by ring
  rw [e, abs_mul]
  have h2 : |f32Val C + X| ≤ 2 * |X| + E := by
    have := abs_add_le (f32Val C) X; linarith
  exact mul_le_mul hC.2 h2 (abs_nonneg _) hE

end OpLean.Numerics
