/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Cost
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

/-!
# Asymptotic GPU Complexity & Roofline Bounds (`RoofLean.Lang.Complexity`)

Connects concrete/symbolic `stmtCost` and `GCostBound` proofs directly to:
* Univariate and multivariate asymptotic predicates (`IsBigO_nat`, `IsBigOmega_nat`,
  `IsBigTheta_nat`, `IsLittleO_nat`, `IsBigO3`),
* Strict asymptotic I/O separations (e.g., FlashAttention `O(N * d) = o(N^2)`),
* Roofline arithmetic intensity and compute-bound ridge-point theorems on `GKernel`.
-/

@[expose] public section

namespace RoofLean.Lang

/-- Asymptotic upper bound `f(n) = O(g(n))`. -/
def IsBigO_nat (f g : ℕ → ℕ) : Prop :=
  ∃ C N₀ : ℕ, 0 < C ∧ ∀ n, N₀ ≤ n → f n ≤ C * g n

/-- Asymptotic lower bound `f(n) = Ω(g(n))`. -/
def IsBigOmega_nat (f g : ℕ → ℕ) : Prop :=
  IsBigO_nat g f

/-- Tight asymptotic bound `f(n) = Θ(g(n))`. -/
def IsBigTheta_nat (f g : ℕ → ℕ) : Prop :=
  IsBigO_nat f g ∧ IsBigOmega_nat f g

/-- Strict asymptotic domination `f(n) = o(g(n))`. -/
def IsLittleO_nat (f g : ℕ → ℕ) : Prop :=
  ∀ c : ℕ, 0 < c → ∃ N₀ : ℕ, ∀ n, N₀ ≤ n → c * f n ≤ g n

/-- Trivariate asymptotic upper bound `f(m, n, k) = O(g(m, n, k))` (e.g., GEMM `(M, N, K)`). -/
def IsBigO3 (f g : ℕ → ℕ → ℕ → ℕ) : Prop :=
  ∃ C N₀ : ℕ, 0 < C ∧ ∀ m n k, N₀ ≤ m → N₀ ≤ n → N₀ ≤ k → f m n k ≤ C * g m n k

namespace IsBigO_nat

theorem refl (f : ℕ → ℕ) : IsBigO_nat f f :=
  ⟨1, 0, by omega, fun n _ => by simp⟩

theorem of_le {f g : ℕ → ℕ} (N₀ : ℕ) (h : ∀ n, N₀ ≤ n → f n ≤ g n) : IsBigO_nat f g :=
  ⟨1, N₀, by omega, fun n hn => by simpa using h n hn⟩

theorem const_mul {f g : ℕ → ℕ} (k : ℕ) (hk : 0 < k) (h : IsBigO_nat f g) :
    IsBigO_nat (fun n => k * f n) g := by
  rcases h with ⟨C, N₀, hC, hf⟩
  refine ⟨k * C, N₀, Nat.mul_pos hk hC, fun n hn => ?_⟩
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left k (hf n hn)

theorem add {f₁ f₂ g : ℕ → ℕ} (h₁ : IsBigO_nat f₁ g) (h₂ : IsBigO_nat f₂ g) :
    IsBigO_nat (fun n => f₁ n + f₂ n) g := by
  rcases h₁ with ⟨C₁, N₁, hC₁, hf₁⟩
  rcases h₂ with ⟨C₂, N₂, hC₂, hf₂⟩
  refine ⟨C₁ + C₂, max N₁ N₂, by omega, fun n hn => ?_⟩
  have hle1 : f₁ n ≤ C₁ * g n := hf₁ n (le_trans (le_max_left N₁ N₂) hn)
  have hle2 : f₂ n ≤ C₂ * g n := hf₂ n (le_trans (le_max_right N₁ N₂) hn)
  rw [Nat.add_mul]
  exact Nat.add_le_add hle1 hle2

theorem trans {f g h : ℕ → ℕ} (h₁ : IsBigO_nat f g) (h₂ : IsBigO_nat g h) :
    IsBigO_nat f h := by
  rcases h₁ with ⟨C₁, N₁, hC₁, hf⟩
  rcases h₂ with ⟨C₂, N₂, hC₂, hg⟩
  refine ⟨C₁ * C₂, max N₁ N₂, Nat.mul_pos hC₁ hC₂, fun n hn => ?_⟩
  have a1 : f n ≤ C₁ * g n := hf n (le_trans (le_max_left N₁ N₂) hn)
  have a2 : g n ≤ C₂ * h n := hg n (le_trans (le_max_right N₁ N₂) hn)
  calc
    f n ≤ C₁ * g n := a1
    _ ≤ C₁ * (C₂ * h n) := Nat.mul_le_mul_left C₁ a2
    _ = (C₁ * C₂) * h n := (Nat.mul_assoc C₁ C₂ (h n)).symm

theorem triangular :
    IsBigO_nat (fun n => ∑ i ∈ Finset.range n, (i + 1)) (fun n => n * n) := by
  refine ⟨1, 1, by omega, fun n hn => ?_⟩
  have hsum := two_mul_sum_range_succ n
  have hnn : n * (n + 1) ≤ 2 * (n * n) := by
    have : n + 1 ≤ 2 * n := by omega
    calc
      n * (n + 1) ≤ n * (2 * n) := Nat.mul_le_mul_left n this
      _ = 2 * (n * n) := by ring
  dsimp only
  rw [Nat.one_mul]
  omega

end IsBigO_nat

theorem IsLittleO_nat.linear_vs_sq (d : ℕ) :
    IsLittleO_nat (fun N => N * d) (fun N => N * N) := by
  intro c _hc
  refine ⟨c * d, fun N hN => ?_⟩
  calc
    c * (N * d) = N * (c * d) := by ring
    _ ≤ N * N := Nat.mul_le_mul_left N hN

/-- Roofline arithmetic intensity (FLOPs per HBM byte transferred) of a `GKernel`. -/
noncomputable def kernelArithmeticIntensity (k : GKernel) (env : String → ℕ)
    (elemBytes : ℕ) : ℝ :=
  arithmeticIntensity (stmtCost env k.body) elemBytes

/-- A kernel is compute-bound for `elemBytes` iff its Roofline AI exceeds `ridgePoint`. -/
def IsComputeBound (k : GKernel) (env : String → ℕ) (elemBytes : ℕ) (ridgePoint : ℝ) : Prop :=
  ridgePoint ≤ kernelArithmeticIntensity k env elemBytes

/-- Lower bound on `kernelArithmeticIntensity` from FLOP lower bound and HBM traffic upper bound. -/
theorem kernelArithmeticIntensity_ge_of_bounds (k : GKernel) (env : String → ℕ) (elemBytes : ℕ)
    {minFlops maxHbmBytes : ℕ}
    (hFlops : minFlops ≤ (stmtCost env k.body).flops)
    (hBytes : (stmtCost env k.body).hbmBytes elemBytes ≤ maxHbmBytes)
    (hHbmPos : 0 < (stmtCost env k.body).hbmBytes elemBytes) :
    (minFlops : ℝ) / (maxHbmBytes : ℝ) ≤ kernelArithmeticIntensity k env elemBytes := by
  unfold kernelArithmeticIntensity arithmeticIntensity
  have h1 : (minFlops : ℝ) ≤ ((stmtCost env k.body).flops : ℝ) := Nat.cast_le.mpr hFlops
  have h2 : ((stmtCost env k.body).hbmBytes elemBytes : ℝ) ≤ (maxHbmBytes : ℝ) :=
    Nat.cast_le.mpr hBytes
  have hpos1 : (0 : ℝ) < ((stmtCost env k.body).hbmBytes elemBytes : ℝ) :=
    Nat.cast_pos.mpr hHbmPos
  have hpos2 : (0 : ℝ) < (maxHbmBytes : ℝ) := lt_of_lt_of_le hpos1 h2
  exact div_le_div₀ (by positivity) h1 hpos1 h2

end RoofLean.Lang
