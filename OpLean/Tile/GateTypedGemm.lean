/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.CompileExamples
public import OpLean.Tile.GateTyped

/-!
# The typed compiler on the GEMM (`OpLean.Tile.GateTypedGemm`)

`gemm128_relu_compileT_isSome`: the typed compiler `Prog.compileT` accepts the ReLU GEMM; only the
residual gates (`checkSyncAuto`, `progDefUseOk`, `phaseRaceCheck`, `wgpTailCheck`,
`gfx11EmitCheck`) are evaluated — `MixKernelOk`, layout, ABI, realisability, CDNA3,
`progInflightWf`, control purity, `launchOk` and the cross-barrier gate (`xStructOk_of_elab`; the
chunked `crossCheck` certificate is no longer needed) come from the universal theorems.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

theorem gemm128_relu_frontOk : FrontOk (gemm128 .relu) :=
  ⟨gemm128_relu_typeCheck, gemm128_mixFrag .relu (by decide), by simp [gemm128]⟩

theorem tileGemmRelu_residual : ResidualGates tileGemmRelu_hk (gemm128 .relu).waves = true := by
  simp only [ResidualGates, Bool.and_eq_true]
  exact ⟨⟨⟨tileGemmRelu_defUse, tileGemmRelu_phaseRace⟩, wgpOk_of_tail tileGemmRelu_wgpTail⟩,
    tileGemmRelu_cert.2.2.2.1⟩

theorem gemm128_relu_compileT_isSome : (gemm128 .relu).compileT.isSome = true :=
  Prog.compileT_isSome_of gemm128_relu_frontOk tileGemmRelu_elab tileGemmRelu_sync tileGemmRelu_residual

end OpLean.TileLang
