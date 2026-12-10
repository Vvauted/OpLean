/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Unified
public import OpLean.High.InflightAll

/-!
# Fused-GEMM catalogue kernel ported to the unified source AST
(`OpLean.Examples.Language.UnifiedPortsGemm`)

Shape `gemmFast`: `multi_wave_wmma_gemm128_relu_rdna3` (Class H, 8 waves, 2-deep prefetched
`128×128×32` WMMA GEMM with fused ReLU) written as a `KernelAst`. The proved-once theorem
`KernelAst.compile_sound` re-proves the hand-proved catalogue statement
`multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv` for the same binary
(`gemmReluFast_unified_reproves_catalogue`). The gates reuse the catalogue's summarized
`crossCheck` certificate (`multiWaveWmmaGemm128ReluRdna3_inflightCheck`) and the catalogue
`DefUse` audit (`gfx1100VerifiedCatalog_all_defUseOk`).
-/

@[expose] public section

namespace OpLean.Examples.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Auto OpLean.High.Suite OpLean.High.Examples
open OpLean.Compiler.Language

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

/-- The catalogue fused GEMM + ReLU kernel as a unified source AST. -/
def gemmReluFastAst : KernelAst :=
  .gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue)

set_option maxRecDepth 100000 in
theorem gemmReluFast_gates : gemmReluFastAst.Gates multiWaveWmmaGemm128ReluRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128ReluRdna3_inflightCheck,
    gfx1100VerifiedCatalog_all_defUseOk _ (.tail _ (.tail _ (.head _)))⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem gemmReluFast_epStep :
    epStep mw128ReluEpilogue {} =
      some { acc := .binC .fmax .x .zero, scratch := [(⟨0, false, 8⟩, .zero)] } := by
  decide +kernel

/-- **Re-proof of `multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv` by the
proved-once theorem** (same hypotheses, same conclusion). -/
theorem gemmReluFast_unified_reproves_catalogue
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128ReluRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128ReluRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128ReluRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  intro stF hRun
  let L : KLaunch := ⟨ptrs, u32s, kernarg, hbmInit, wgX, wgY, wgZ⟩
  have hU := (KernelAst.compile_sound gemmReluFastAst multiWaveWmmaGemm128ReluRdna3Verified
    ByteArray.empty rfl gemmReluFast_gates L ⟨hka, hBoundA, hBoundB, hN128, hBoundC⟩ _
    (abiLaunchAgree_refl _ _ _ _ _ _ _)).1 stF hRun
  obtain ⟨hV, hFr⟩ := KernelAst.spec_gemmFast (epi := some mw128ReluEpilogue) gemmReluFast_epStep hU
  refine ⟨fun r c hr hc => ?_, fun a ha => hFr a ha⟩
  have h := hV Amat BmatT ⟨hInitA, hInitB⟩ r c hr hc
  simpa [EpV.interp, EpC.interp, lowerMapOp, L] using h

end OpLean.Examples.Language
