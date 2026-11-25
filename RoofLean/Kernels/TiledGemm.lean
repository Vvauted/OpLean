/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Core.IR
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Data.Fintype.Prod

/-!
# Certified Tiled Matrix Multiplication (GEMM): Equivalence, I/O Compression, and Roofline Gain

Formalizes arbitrary-dimension `M × N × K` matrix multiplication over any `[CommSemiring α]`
and its `B × B × B` SMEM-tiled execution:
1. **Exact functional equivalence (`tiledMatmul_eq_matmulSpec`)**: For all `M, N, kbCount, B`,
   blocked K-accumulation equals full inner-product GEMM.
2. **Exact `B`-fold HBM read compression (`tiledGemm_hbmRead_reduction`)**:
   Whenever `B ∣ M`, `B ∣ N`, `B ∣ K`, tiled GEMM reduces HBM reads by an exact factor of `B`:
   `tiledGemm.hbmReadElems * B = naiveGemm.hbmReadElems`.
3. **FLOP preservation & Roofline gain (`tiledGemm_flops_eq`, `tiledGemm_read_ai_gain`)**:
   Total FLOPs remain `2 * M * N * K`, multiplying read-side arithmetic intensity by exact `B`.
4. **Zero SMEM bank conflicts at `B = 32` (`tiledGemm_32_zero_bank_conflicts`)**:
   Connected to `swizzled_row_extraReplays` and `swizzled_col_extraReplays` from `Layout.Swizzle`.
-/

@[expose] public section

namespace RoofLean.Kernels

/-! ## Mathematical & Tiled Matrix Multiplication over Any Commutative Semiring -/

/-- Mathematical GEMM specification: `C[i, j] = ∑ k, A[i, k] * B[k, j]`. -/
def matmulSpec {M N K : ℕ} {α : Type*} [CommSemiring α]
    (A : Fin M → Fin K → α) (Bmat : Fin K → Fin N → α) (i : Fin M) (j : Fin N) : α :=
  ∑ k : Fin K, A i k * Bmat k j

lemma tiled_idx_lt {kbCount B : ℕ} (kb : Fin kbCount) (kk : Fin B) :
    kb.val * B + kk.val < kbCount * B := by
  have h1 : (kb.val + 1) * B ≤ kbCount * B := Nat.mul_le_mul_right B kb.isLt
  rw [Nat.add_mul, Nat.one_mul] at h1
  have hkk := kk.isLt
  omega

/-- Tiled K-blocked GEMM over `kbCount` tiles of size `B` along the K dimension (`K = kbCount * B`). -/
def tiledMatmul {M N kbCount B : ℕ} {α : Type*} [CommSemiring α]
    (A : Fin M → Fin (kbCount * B) → α) (Bmat : Fin (kbCount * B) → Fin N → α)
    (i : Fin M) (j : Fin N) : α :=
  ∑ kb : Fin kbCount, ∑ kk : Fin B,
    A i ⟨kb.val * B + kk.val, tiled_idx_lt kb kk⟩ *
    Bmat ⟨kb.val * B + kk.val, tiled_idx_lt kb kk⟩ j

/-- Exact functional equivalence between K-tiled GEMM and mathematical GEMM
for ALL dimensions `M, N, kbCount, B` over any `[CommSemiring α]`. -/
theorem tiledMatmul_eq_matmulSpec {M N kbCount B : ℕ} {α : Type*} [CommSemiring α]
    (A : Fin M → Fin (kbCount * B) → α) (Bmat : Fin (kbCount * B) → Fin N → α)
    (i : Fin M) (j : Fin N) :
    tiledMatmul A Bmat i j = matmulSpec A Bmat i j := by
  unfold tiledMatmul matmulSpec
  rw [← Fintype.sum_prod_type']
  refine Fintype.sum_equiv (finProdFinEquiv : Fin kbCount × Fin B ≃ Fin (kbCount * B))
    (fun p => A i ⟨p.1.val * B + p.2.val, tiled_idx_lt p.1 p.2⟩ *
              Bmat ⟨p.1.val * B + p.2.val, tiled_idx_lt p.1 p.2⟩ j)
    (fun k => A i k * Bmat k j) ?_
  intro ⟨kb, kk⟩
  have heq : (⟨kb.val * B + kk.val, tiled_idx_lt kb kk⟩ : Fin (kbCount * B)) =
      finProdFinEquiv (kb, kk) := by
    ext
    simp [finProdFinEquiv, Nat.add_comm, Nat.mul_comm]
  rw [heq]

/-- Divisibility-parameterized tiled GEMM wrapper for arbitrary `K` with `B ∣ K`. -/
def tiledMatmulDiv {M N K B : ℕ} {α : Type*} [CommSemiring α]
    (hK : K = (K / B) * B)
    (A : Fin M → Fin K → α) (Bmat : Fin K → Fin N → α)
    (i : Fin M) (j : Fin N) : α :=
  tiledMatmul (fun r k => A r (k.cast hK.symm)) (fun k c => Bmat (k.cast hK.symm) c) i j

theorem tiledMatmulDiv_eq_matmulSpec {M N K B : ℕ} {α : Type*} [CommSemiring α]
    (hK : K = (K / B) * B)
    (A : Fin M → Fin K → α) (Bmat : Fin K → Fin N → α)
    (i : Fin M) (j : Fin N) :
    tiledMatmulDiv hK A Bmat i j = matmulSpec A Bmat i j := by
  unfold tiledMatmulDiv
  rw [tiledMatmul_eq_matmulSpec]
  unfold matmulSpec
  exact Fintype.sum_equiv (finCongr hK.symm)
    (fun k => A i (k.cast hK.symm) * Bmat (k.cast hK.symm) j)
    (fun k => A i k * Bmat k j)
    (fun k => rfl)

/-! ## Hardware Cost Models for Naive vs Tiled GEMM -/

/-- Naive un-tiled GEMM cost: for each of `M * N` output elements, reads `K` pairs from HBM. -/
def naiveGemmCost (M N K : ℕ) : HardwareCost where
  hbmReadElems := 2 * M * N * K
  hbmWriteElems := M * N
  hbmTransactions := (2 * M * N * K) / 32
  smemExtraReplays := 0
  flops := 2 * M * N * K
  syncBarriers := 0
  span := K

/-- One K-tile step of a `B × B × B` SMEM-tiled GEMM CTA. -/
def tiledGemmTileStepCost (B : ℕ) (swizzled : Bool) : HardwareCost where
  hbmReadElems := 2 * B * B
  hbmWriteElems := 0
  hbmTransactions := (2 * B * B) / 32
  smemExtraReplays := if swizzled then 0 else B * 31
  flops := 2 * B * B * B
  syncBarriers := 2
  span := B

/-- Final epilogue writeback of one `B × B` output tile to HBM. -/
def tiledGemmWritebackCost (B : ℕ) : HardwareCost where
  hbmReadElems := 0
  hbmWriteElems := B * B
  hbmTransactions := (B * B) / 32
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 0
  span := 1

/-- Single CTA cost over `K / B` reduction tiles plus epilogue writeback. -/
def tiledGemmBlockCost (K B : ℕ) (swizzled : Bool) : HardwareCost :=
  HardwareCost.seq
    (HardwareCost.repeatN (K / B) (tiledGemmTileStepCost B swizzled))
    (tiledGemmWritebackCost B)

/-- Full grid cost across `(M / B) * (N / B)` parallel CTAs. -/
def tiledGemmCost (M N K B : ℕ) (swizzled : Bool := true) : HardwareCost :=
  HardwareCost.parN ((M / B) * (N / B)) (tiledGemmBlockCost K B swizzled)

/-- Exact `B`-fold HBM read traffic reduction: `tiledGemm.hbmReadElems * B = naiveGemm.hbmReadElems`. -/
theorem tiledGemm_hbmRead_reduction (M N K B : ℕ)
    (hM : B ∣ M) (hN : B ∣ N) (hK : B ∣ K) :
    (tiledGemmCost M N K B true).hbmReadElems * B = (naiveGemmCost M N K).hbmReadElems := by
  simp only [tiledGemmCost, tiledGemmBlockCost, tiledGemmTileStepCost, tiledGemmWritebackCost,
    naiveGemmCost, HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, Nat.add_zero]
  have hm : (M / B) * B = M := Nat.div_mul_cancel hM
  have hn : (N / B) * B = N := Nat.div_mul_cancel hN
  have hk : (K / B) * B = K := Nat.div_mul_cancel hK
  calc
    (M / B) * (N / B) * ((K / B) * (2 * B * B)) * B
      = 2 * ((M / B) * B) * ((N / B) * B) * ((K / B) * B) := by
          simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
    _ = 2 * M * N * K := by rw [hm, hn, hk]

/-- Exact FLOP preservation between naive and tiled GEMM. -/
theorem tiledGemm_flops_eq (M N K B : ℕ)
    (hM : B ∣ M) (hN : B ∣ N) (hK : B ∣ K) :
    (tiledGemmCost M N K B true).flops = (naiveGemmCost M N K).flops := by
  simp only [tiledGemmCost, tiledGemmBlockCost, tiledGemmTileStepCost, tiledGemmWritebackCost,
    naiveGemmCost, HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, Nat.add_zero]
  have hm : (M / B) * B = M := Nat.div_mul_cancel hM
  have hn : (N / B) * B = N := Nat.div_mul_cancel hN
  have hk : (K / B) * B = K := Nat.div_mul_cancel hK
  calc
    (M / B) * (N / B) * ((K / B) * (2 * B * B * B))
      = 2 * ((M / B) * B) * ((N / B) * B) * ((K / B) * B) := by
          simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
    _ = 2 * M * N * K := by rw [hm, hn, hk]

/-- HBM write elements also match `M * N` cleanly when `B ∣ M` and `B ∣ N`. -/
theorem tiledGemm_hbmWrite_eq (M N K B : ℕ)
    (hM : B ∣ M) (hN : B ∣ N) :
    (tiledGemmCost M N K B true).hbmWriteElems = (naiveGemmCost M N K).hbmWriteElems := by
  simp only [tiledGemmCost, tiledGemmBlockCost, tiledGemmTileStepCost, tiledGemmWritebackCost,
    naiveGemmCost, HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN,
    Nat.mul_zero, Nat.zero_add]
  have hm : (M / B) * B = M := Nat.div_mul_cancel hM
  have hn : (N / B) * B = N := Nat.div_mul_cancel hN
  calc
    (M / B) * (N / B) * (B * B) = ((M / B) * B) * ((N / B) * B) := by
      simp only [Nat.mul_comm, Nat.mul_left_comm]
    _ = M * N := by rw [hm, hn]

/-- Roofline read-side arithmetic intensity gain: tiling by `B` multiplies read arithmetic
intensity by exact factor `B`. -/
theorem tiledGemm_read_ai_gain (M N K B eb : ℕ)
    (hB : 0 < B) (heb : 0 < eb) (hM_pos : 0 < M) (hN_pos : 0 < N) (hK_pos : 0 < K)
    (hM : B ∣ M) (hN : B ∣ N) (hK : B ∣ K) :
    readArithmeticIntensity (tiledGemmCost M N K B true) eb =
      (B : ℝ) * readArithmeticIntensity (naiveGemmCost M N K) eb := by
  have hdivM : 0 < M / B := Nat.div_pos (Nat.le_of_dvd hM_pos hM) hB
  have hdivN : 0 < N / B := Nat.div_pos (Nat.le_of_dvd hN_pos hN) hB
  have hdivK : 0 < K / B := Nat.div_pos (Nat.le_of_dvd hK_pos hK) hB
  have hread_pos : 0 < (tiledGemmCost M N K B true).hbmReadElems := by
    simp only [tiledGemmCost, tiledGemmBlockCost, tiledGemmTileStepCost, tiledGemmWritebackCost,
      HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, Nat.add_zero]
    exact Nat.mul_pos (Nat.mul_pos hdivM hdivN)
      (Nat.mul_pos hdivK (Nat.mul_pos (Nat.mul_pos (by omega) hB) hB))
  exact readArithmeticIntensity_scale_hbm
    (naiveGemmCost M N K) (tiledGemmCost M N K B true) eb B
    heb hB hread_pos
    (tiledGemm_flops_eq M N K B hM hN hK).symm
    (tiledGemm_hbmRead_reduction M N K B hM hN hK)

/-- With `B = 32` and XOR-swizzled SMEM (whose row and column bank replays are proved 0 in
`Layout.Swizzle`), `tiledGemmCost M N K 32 true` has 0 shared memory bank-conflict replays. -/
theorem tiledGemm_32_zero_bank_conflicts (M N K : ℕ) :
    (tiledGemmCost M N K 32 true).smemExtraReplays = 0 ∧
    (∀ r : Fin 32, extraReplaysOf (fun c => bankOf (swizzledSmemAddr r c)) = 0) ∧
    (∀ c : Fin 32, extraReplaysOf (fun r => bankOf (swizzledSmemAddr r c)) = 0) := by
  refine ⟨?_, swizzled_row_extraReplays, swizzled_col_extraReplays⟩
  simp [tiledGemmCost, tiledGemmBlockCost, tiledGemmTileStepCost, tiledGemmWritebackCost,
    HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN]

end RoofLean.Kernels
