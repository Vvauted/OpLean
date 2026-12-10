/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabCorrect
public import OpLean.Tile.GemmSpec

/-!
# Tile elaboration on the validation programs (`OpLean.Tile.ElabExamples`)

* `gemm128 epi` elaborates (`gemm128_{relu,id,affine}_elab_isSome`, kernel evaluation): 8 waves,
  fragment `C` (`wmma .c 2 4`, 128 × 128) on accumulator registers `7 … 14` (4 × 2 sub-tiles per
  wave), shared `A`/`B` K-slices (128 × 32 bf16) on LDS `[0, 8192)` / `[8192, 16384)` (2 stages of
  8 slices each), operands `fragA 0..3`, `fragB 0..1`, parameters `[32·P2, 128·P1, P2]` (leading
  dimensions of `A`/`B`, of `C`, trip count). The K-loop is serial (`forLoop`), not the 2-stage
  software pipeline of the catalogue kernel `multi_wave_wmma_gemm128_fast_rdna3` (whose body uses
  the 2 × 4 sub-tile wave partition, prefetching and hoisted addresses).
* **`gemm128_elab_spec`**: the IR reference interpreter runs the elaborated GEMM on every block and
  its final HBM holds `epi(A · B)` (`Tensor.map (epi.eval scalars) (Tensor.matmul A Bᵀ (2·P2))`,
  bit level) on the block's `128 × 128` output tile and the launch HBM everywhere else — obtained
  from `elab_correct` and `gemm128_block_spec`.
* `rmsNorm256`, `softmax256`, `flashAttn2` do **not** elaborate (`*_elab_none`): they use fragment
  layouts (`blk`, `rep`, `rowv`, `wmma .a`) and statements (`map`, `reduce`, `copy view → fr`,
  `copy acc → sh`, `gemm fr sh`) outside the elaborated fragment of D3a.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR

theorem gemm128_relu_elab_isSome : (gemm128 .relu).elab.isSome = true := by decide +kernel
theorem gemm128_id_elab_isSome : (gemm128 .id).elab.isSome = true := by decide +kernel
theorem gemm128_affine_elab_isSome :
    (gemm128 (.seq (.scale 0) (.seq (.bias 1) .relu))).elab.isSome = true := by decide +kernel

theorem gemm128_collectLins (epi : EpilogueAst) :
    collectLins (gemm128 epi) = [prm 2 32, prm 1 128, prm 2] := by rfl

theorem rmsNorm256_elab_none : rmsNorm256.elab = none := by decide +kernel
theorem softmax256_elab_none : softmax256.elab = none := by decide +kernel
theorem flashAttn2_elab_none : flashAttn2.elab = none := by decide +kernel

section Spec

variable [HwFp]

/-- **The elaborated GEMM meets the tensor specification at the IR level.** For every epilogue
accepted by the type checker, the IR kernel `hk = (gemm128 epi).elab`, every launch whose inputs hold
`A` (`M × K`) and `Bᵀ` (`N × K`), every IR launch representing it and every block `(bx, by)`:
`HStmt.run` of the elaborated body from the block's initial IR state succeeds, writes
`epi(A · B)` on the block's `128 × 128` tile of `C` (`f32` at byte address `ptrs 2 + 4·n`) and
leaves every other address unchanged. -/
theorem gemm128_elab_spec (epi : EpilogueAst) (htc : (gemm128 epi).typeCheck = true)
    (hk : HKernel) (he : (gemm128 epi).elab = some hk) (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (bx by_ : Nat) (hbx : bx < L.P 1) (hby : by_ < L.P 0) (sz : Nat → Nat)
    (hbm0 : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hI : IRLaunch (gemm128 epi) (collectLins (gemm128 epi)) L sz hbm0 ptrs u32s) (wgZ : Nat) :
    ∃ t, hk.body.run hk 8 (TState.init hk 8 hbm0 ptrs u32s bx by_ wgZ) = some t ∧
      (∀ r c, r < 128 → c < 128 →
        t.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * by_ + r) * (128 * L.P 1) + (128 * bx + c)))) =
          Tensor.map (epi.eval L.scalars) (Tensor.matmul A Bt (2 * L.P 2)) (128 * by_ + r) (128 * bx + c)) ∧
      (∀ a, (∀ r c, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * by_ + r) * (128 * L.P 1) + (128 * bx + c))) ≠ a) →
        t.hbm a = hbm0 a) := by
  have hW := gemm128_wellTyped epi htc
  have hgx : (gemm128 epi).gridX.eval L.P = L.P 1 := by simp [gemm128, lin_param_eval]
  have hgy : (gemm128 epi).gridY.eval L.P = L.P 0 := by simp [gemm128, lin_param_eval]
  obtain ⟨st, t, hst, ht, hout, hfr, -⟩ := elab_correct (gemm128 epi) hk he hW L
    (launchPre_of_noFacts _ rfl rfl L) bx by_ (by rw [hgx]; exact hbx) (by rw [hgy]; exact hby)
    sz hbm0 ptrs u32s hI wgZ
  obtain ⟨st', hst', hval, hdom⟩ := gemm128_block_spec epi L A Bt hA hB bx by_ hbx hby
  rw [hst] at hst'
  cases hst'
  refine ⟨t, ht, fun r c hr hc => hout _ _ _ (hval r c hr hc), fun a ha => hfr a (fun b n hn => ?_)⟩
  obtain ⟨rfl, r, c, hr, hc, rfl⟩ := hdom b n hn
  exact ha r c hr hc

/-- `gemm128_elab_spec` for the ReLU epilogue, against `Tensor.gemm .relu`. -/
theorem gemm128_relu_elab_spec (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (bx by_ : Nat) (hbx : bx < L.P 1) (hby : by_ < L.P 0) (sz : Nat → Nat)
    (hbm0 : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hI : IRLaunch (gemm128 .relu) (collectLins (gemm128 .relu)) L sz hbm0 ptrs u32s) (wgZ : Nat) :
    ∃ hk t, (gemm128 .relu).elab = some hk ∧
      hk.body.run hk 8 (TState.init hk 8 hbm0 ptrs u32s bx by_ wgZ) = some t ∧
      ∀ r c, r < 128 → c < 128 →
        t.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * by_ + r) * (128 * L.P 1) + (128 * bx + c)))) =
          Tensor.gemm .relu A Bt (2 * L.P 2) (128 * by_ + r) (128 * bx + c) := by
  obtain ⟨hk, he⟩ := Option.isSome_iff_exists.1 gemm128_relu_elab_isSome
  obtain ⟨t, ht, hv, -⟩ := gemm128_elab_spec .relu gemm128_relu_typeCheck hk he L A Bt hA hB bx by_ hbx
    hby sz hbm0 ptrs u32s hI wgZ
  exact ⟨hk, t, he, ht, fun r c hr hc => by rw [hv r c hr hc]; rfl⟩

end Spec

end OpLean.TileLang
