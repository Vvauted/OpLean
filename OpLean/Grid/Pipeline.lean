/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Grid.GridGemm
public import OpLean.Grid.GridLane

/-!
# A verified two-kernel pipeline over shared HBM (`OpLean.Grid.Pipeline`)

A genuine multi-kernel composition (replacing the claim of `verifiedTransformerLayer_*`, which is
only a list of independently verified stage kernels): a **linear layer followed by a row-wise RMS
normalisation**, `Out = rmsnorm_rows(A · B) ⊙ wt`, on a toy configuration the kernels support:

* **Stage 1** — `multi_wave_wmma_gemm128_fast_rdna3` (8 waves) on a `1 × 1` grid:
  `C = A · B` with `A` `128 × 16 Kt` (`bf16`), `Bᵀ` `128 × 16 Kt` (`bf16`), `C` `128 × 128` (`fp32`,
  row-major, leading dimension 128).
* **Stage 2** — `rms_var_norm128_wg4_fp32_rdna3` (4 waves) on a grid of 128 workgroups, workgroup
  `r` normalising row `r` of `C`: `Out[r][c] = C[r][c] · rcp(Σ_j C[r][j]² + eps[r][c]) · wt[r][c]`
  (the kernel's exact floating-point dataflow, `butterflyTree` reduction order included).

Host plan (buffer wiring): stage 2 reads its input tensor `x` from stage 1's output `C`
(`ptrs₂ 0 = ptrs₁ 2`); `eps`, `wt` and `Out` are other buffers, `eps`/`wt` disjoint from `C`.
Each stage is an arbitrary **complete concurrent grid execution** (`InflightGridExec`, any
interleaving of all workgroups' in-flight steps) of the emitted binary, the second one starting from
the HBM the first one left. `linearRmsNorm_pipeline_sound` proves that the final `Out` buffer equals
the layer-level specification `linearRmsNormSpec`, composed from the two stage specifications
(`wmmaBlockDotBv` for the GEMM, the catalogue RMS-norm postcondition for stage 2).

Hypotheses: the stages' kernel-argument matches, GEMM input layout/bounds (`GemmGridInputs`), the
per-stage host placement hypotheses `WindowsSeparated`, the RMS-norm kernel's per-workgroup
separation hypothesis, and the disjointness of `eps`/`wt` from `C`.

This is a two-stage block, not a full transformer layer: the LLM lane kernels (RMSNorm-bf16,
RoPE, softmax, SwiGLU) state their correctness as a whole-HBM denotation per workgroup, and the
grid-level instantiation of those (tile/frame extraction from the denotation) is not done here.
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite

variable [HwFp]

omit [HwFp] in
theorem butterflyTree_congr (kind : HReduceKind) {f g : Nat → BitVec 32} {n : Nat}
    (hfg : ∀ j, j < 2 ^ n → f j = g j) :
    ∀ k, k ≤ n → ∀ t, t < 2 ^ n → butterflyTree kind f k t = butterflyTree kind g k t
  | 0, _, t, ht => by simp only [butterflyTree]; exact hfg t ht
  | k + 1, hk, t, ht => by
      simp only [butterflyTree]
      have hx : t ^^^ 2 ^ k < 2 ^ n :=
        Nat.xor_lt_two_pow ht (Nat.pow_lt_pow_right (by decide) (by omega))
      rw [butterflyTree_congr kind hfg k (by omega) _ hx, butterflyTree_congr kind hfg k (by omega) t ht]

/-- **Layer-level specification**: row-wise RMS normalisation (catalogue kernel dataflow) of the
GEMM `Y = A · B`, scaled by `wt`. -/
def linearRmsNormSpec (Amat BmatT : Nat → Nat → BitVec 16) (Kt : Nat)
    (eps wt : Nat → Nat → BitVec 32) (r c : Nat) : BitVec 32 :=
  let y := fun j => wmmaBlockDotBv Amat BmatT Kt r j
  let ss := butterflyTree .sum (fun j => f32Mul (y j) (y j)) 7 c
  f32Mul (f32Mul (y c) (evalHMapWord .frcp (f32Add ss (eps r c)) 0#32 0#32)) (wt r c)

/-- RMS-norm stage pointer-provenance specification. -/
def rmsSpec : PtrProvSpec := ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩

/-- **Verified two-kernel pipeline: GEMM → row RMS-norm over shared HBM.** -/
theorem linearRmsNorm_pipeline_sound
    (ptrs₁ : Nat → BitVec 64) (u32s₁ : Nat → BitVec 32) (ka₁ : Nat → BitVec 32)
    (hka₁ : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs₁ u32s₁ ka₁)
    (ptrs₂ : Nat → BitVec 64) (u32s₂ : Nat → BitVec 32) (ka₂ : Nat → BitVec 32)
    (hka₂ : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK ptrs₂ u32s₂ ka₂)
    (hWire : ptrs₂ 0 = ptrs₁ 2) (hN : (u32s₁ 1).toNat = 128)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs₁ u32s₁ 1 1 (2 * (u32s₁ 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep₁ : WindowsSeparated (gemmSpec 18) ka₁ 0) (hsep₂ : WindowsSeparated rmsSpec ka₂ 0)
    (hSep₂ : ∀ wgX, wgX < 128 → LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 ptrs₂ wgX)
    (hEW : ∀ r j r' c', r < 128 → j < 128 → r' < 128 → c' < 128 →
      hElemAddr64 (ptrs₂ 1) r 128 0 j ≠ gemmCAddr (ptrs₁ 2) 128 0 0 r' c' ∧
      hElemAddr64 (ptrs₂ 2) r 128 0 j ≠ gemmCAddr (ptrs₁ 2) 128 0 0 r' c')
    {gs₁ : InflightGridState (1 * 1) 8 32} (hC₁ : GridComplete gs₁)
    (hE₁ : InflightGridExec multiWaveWmmaGemm128FastRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 ka₁ (wg2D 1)) hbm₀) gs₁)
    {gs₂ : InflightGridState 128 4 32} (hC₂ : GridComplete gs₂)
    (hE₂ : InflightGridExec rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 ka₂ wg1D) gs₁.hbm) gs₂) :
    ∀ r c, r < 128 → c < 128 →
      gs₂.hbm (hElemAddr64 (ptrs₂ 3) r 128 0 c) =
        linearRmsNormSpec Amat BmatT (2 * (u32s₁ 2).toNat + 2)
          (fun r c => hbm₀ (hElemAddr64 (ptrs₂ 1) r 128 0 c))
          (fun r c => hbm₀ (hElemAddr64 (ptrs₂ 2) r 128 0 c)) r c := by
  intro r c hr hc
  -- stage 1
  obtain ⟨hT₁, hF₁⟩ := multiWaveWmmaGemm128FastRdna3_grid_sound 1 1 ptrs₁ u32s₁ ka₁ hka₁ hbm₀
    Amat BmatT hIn hsep₁ hC₁ hE₁
  have hAddr : ∀ i j, hElemAddr64 (ptrs₂ 0) i 128 0 j =
      gemmCAddr (ptrs₁ 2) (u32s₁ 1).toNat 0 0 i j := by
    intro i j
    simp only [hElemAddr64, gemmCAddr, hWire, hN]
    congr 2; omega
  have hX : ∀ j, j < 128 → gs₁.hbm (hElemAddr64 (ptrs₂ 0) r 128 0 j) =
      wmmaBlockDotBv Amat BmatT (2 * (u32s₁ 2).toNat + 2) r j := by
    intro j hj
    rw [hAddr]
    have := hT₁ 0 0 r j (by decide) (by decide) hr hj
    simpa using this
  have hOther : ∀ t, t = 1 ∨ t = 2 → ∀ j, j < 128 →
      gs₁.hbm (hElemAddr64 (ptrs₂ t) r 128 0 j) = hbm₀ (hElemAddr64 (ptrs₂ t) r 128 0 j) := by
    intro t ht j hj
    refine hF₁ _ (fun wgX wgY r' c' hX' hY' hr' hc' he => ?_)
    have h0 : wgX = 0 := by omega
    have h1 : wgY = 0 := by omega
    subst h0 h1
    rw [hN] at he
    rcases ht with rfl | rfl
    · exact (hEW r j r' c' hr hj hr' hc').1 he.symm
    · exact (hEW r j r' c' hr hj hr' hc').2 he.symm
  -- stage 2
  obtain ⟨hT₂, _⟩ := rmsVarNorm128Wg4Fp32Rdna3_grid_sound 128 ptrs₂ u32s₂ ka₂ hka₂ gs₁.hbm
    (by decide) hSep₂ hsep₂ hC₂ hE₂
  obtain ⟨stF, hRun, hAg⟩ := hT₂ r hr
  have hw : c / 32 < 4 := by omega
  have hl : c % 32 < 32 := Nat.mod_lt _ (by decide)
  have post := (rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs₂ u32s₂ ka₂ hka₂ gs₁.hbm
    r 0 0 (lane_bound hr (by decide)) (hSep₂ r hr) stF hRun).1 ⟨c / 32, hw⟩ ⟨c % 32, hl⟩
  have hidx : c / 32 * 32 + c % 32 = c := Nat.div_add_mod' c 32
  dsimp only at post
  rw [hidx] at post
  rw [hAg _ ⟨⟨c / 32, hw⟩, ⟨c % 32, hl⟩, trivial, by simp only [hidx]⟩, post]
  unfold linearRmsNormSpec
  dsimp only
  rw [hX c hc, hOther 1 (Or.inl rfl) c hc, hOther 2 (Or.inr rfl) c hc,
    butterflyTree_congr (n := 7) .sum (g := fun j =>
      f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s₁ 2).toNat + 2) r j)
        (wmmaBlockDotBv Amat BmatT (2 * (u32s₁ 2).toNat + 2) r j))
      (fun j hj => by simp only; rw [hX j (by simpa using hj)]) 7 le_rfl c (by simpa using hc)]

end OpLean.Grid
