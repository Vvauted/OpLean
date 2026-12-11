/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.CompileExamples
public import OpLean.Tile.GridCompile

/-!
# Grid-level end-to-end theorem of the elaborated GEMM (`OpLean.Tile.GridCompileGemm`)

`gemm128_relu_grid_sound`: on the `L.P 1 × L.P 0` grid of the compiled ReLU GEMM `gemm128ReluVk`
(`128 × 128` block tiles, 8 waves), **every complete concurrent execution** of the emitted binary
(any interleaving of all workgroups' in-flight steps over one HBM) writes `Tensor.gemm .relu A Bᵀ`
at every element of `C = 128 L.P 0 × 128 L.P 1` and leaves every other address unchanged.

The per-kernel evaluation of this file is the pointer-provenance scan of the emitted binary
(`tileGemmRelu_ptrProv`, `decide +kernel`; prologue walk of 148 steps).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language
open OpLean.Grid

set_option linter.concreteInstances false

/-- The emitted program of a compiled tile program is the gfx11 emission stage of its lowered
kernel. -/
theorem emitted_of_compile {p : Prog} {vk : VerifiedKernel} {hk : HKernel} (hc : p.compile = some vk)
    (he : p.elab = some hk) : vk.emitted = gfx11EmitStage (elideFallthrough (compileKernel (lowerHKernel hk))) := by
  obtain ⟨hk', he', hvk, -, -⟩ := Prog.compile_inv hc
  rw [he] at he'; cases he'
  show gfx11EmitStage (elideFallthrough (compileKernel vk.kernel)) = _
  rw [hvk]

set_option maxRecDepth 100000 in
/-- Pointer provenance of the emitted ReLU GEMM (`A`, `B` read through `s[4:5]`, `s[6:7]`, `C`
written through `s[8:9]`). -/
theorem tileGemmRelu_ptrProv :
    ptrProvCheck (gfx11EmitStage (elideFallthrough (compileKernel (lowerHKernel tileGemmRelu_hk))))
      (tileProvSpec (gemm128 .relu) 148) = true := by
  decide +kernel

section Sound

variable [HwFp]

/-- **Grid-level end-to-end theorem of the compiled ReLU GEMM.** -/
theorem gemm128_relu_grid_sound (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (sz : Nat → Nat) (hbm₀ : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32)
    (hI : IRLaunch (gemm128 .relu) (collectLins (gemm128 .relu)) L sz hbm₀ ptrs u32s)
    (hka : TileKernarg (gemm128 .relu) ⟨ptrs, u32s, kernarg, hbm₀, 0, 0, 0⟩)
    (hsz : ∀ b B, (gemm128 .relu).bufs[b]? = some B → B.dt.bytes * sz b ≤ 2 ^ 33)
    (hsep : WindowsSeparated (tileProvSpec (gemm128 .relu) 148) kernarg 0)
    {gsF : InflightGridState ((gemm128 .relu).gridX.eval L.P * (gemm128 .relu).gridY.eval L.P) 8 32}
    (hC : GridComplete gsF)
    (hExec : InflightGridExec gemm128ReluVk.emitted
      (gridInit (vkLaunch gemm128ReluVk 8 kernarg (wg2D ((gemm128 .relu).gridX.eval L.P))) hbm₀) gsF) :
    (∀ bx by_ r c, bx < L.P 1 → by_ < L.P 0 → r < 128 → c < 128 →
      gsF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * by_ + r) * (128 * L.P 1) + (128 * bx + c)))) =
        Tensor.gemm .relu A Bt (2 * L.P 2) (128 * by_ + r) (128 * bx + c)) ∧
    (∀ a, (∀ bx by_ r c, bx < L.P 1 → by_ < L.P 0 → r < 128 → c < 128 →
        ptrs 2 + BitVec.ofNat 64 (4 * ((128 * by_ + r) * (128 * L.P 1) + (128 * bx + c))) ≠ a) →
      gsF.hbm a = hbm₀ a) := by
  have hW := gemm128_wellTyped .relu gemm128_relu_typeCheck
  have hgx : (gemm128 .relu).gridX.eval L.P = L.P 1 := by simp [gemm128, lin_param_eval]
  have hgy : (gemm128 .relu).gridY.eval L.P = L.P 0 := by simp [gemm128, lin_param_eval]
  have hchk : ptrProvCheck gemm128ReluVk.emitted (tileProvSpec (gemm128 .relu) 148) = true := by
    rw [emitted_of_compile gemm128ReluVk_compile tileGemmRelu_elab]; exact tileGemmRelu_ptrProv
  obtain ⟨hP, hO⟩ := Prog.compile_grid_sound (gemm128 .relu) gemm128ReluVk gemm128ReluVk_compile hW L
    (launchPre_of_noFacts _ rfl rfl L) sz hbm₀ ptrs u32s kernarg hI hka hsz 148 hchk hsep hC hExec
  refine ⟨fun bx by_ r c hbx hby hr hc => ?_, fun a ha => hO a fun bx by_ st b n hbx hby hst hn => ?_⟩
  · obtain ⟨st, hst, hout⟩ := hP bx by_ (by rw [hgx]; exact hbx) (by rw [hgy]; exact hby)
    obtain ⟨st', hst', hval, -⟩ := gemm128_block_spec .relu L A Bt hA hB bx by_ hbx hby
    rw [hst] at hst'; cases hst'
    rw [hout _ _ _ (hval r c hr hc)]
    rfl
  · rw [hgx] at hbx; rw [hgy] at hby
    obtain ⟨st', hst', -, hdom⟩ := gemm128_block_spec .relu L A Bt hA hB bx by_ hbx hby
    rw [hst] at hst'; cases hst'
    obtain ⟨rfl, r, c, hr, hc, rfl⟩ := hdom b n hn
    exact ha bx by_ r c hbx hby hr hc

end Sound

end OpLean.TileLang
