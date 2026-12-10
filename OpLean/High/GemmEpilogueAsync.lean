/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.GemmAsync
public import OpLean.High.MultiWaveGemmRelu
public import OpLean.High.MultiWaveGemmReluCert
public import OpLean.High.MultiWaveGemmScale
public import OpLean.High.MultiWaveGemmScaleCert
public import OpLean.High.SuiteMatrixEpilogue
public import OpLean.High.SuiteMatrixEpilogueCert

/-!
# Functional Correctness of the Fused-Epilogue GEMM Kernels under Free-Running Waves
(`OpLean.High.GemmEpilogueAsync`)

The nine `128×128` GEMM kernels built with `mkFastGemm128HK … (some epilogue)` (ReLU, Scale,
BiasAdd, ScaleRelu, Affine, AffineRelu, Exp2, Square, ClampLow) share the two-deep hoisted main
loop of `multiWaveWmmaGemm128FastRdna3HK` and differ only in an element-wise accumulator epilogue
before the store. As in `OpLean.High.GemmAsync`, the instruction trace of each compiled kernel body
is executed by eight waves that synchronise only at `s_barrier` (`BvWgAsyncExec`); every such
execution that runs to completion writes `f (dot(A, Bᵀ))` into the workgroup's output tile and
leaves all other global memory unchanged.

`gemm128Epilogue_async_refines_hbm_bv` is the kernel-generic reduction: given
`HKernel.asyncCheck` and the `StrongIR` judgment of a kernel whose store sites are among those of
the plain two-deep kernel, it yields the free-running-wave statement (via
`lowerHKernel_async_of_check`). Each kernel instance supplies one `asyncCheck` (by `decide`), its
store-site inclusion (by `decide`), and its `StrongIR` proof
(`wgFastGemm128_epilogue_execWP` with the kernel's `…_epilogue_ok`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

variable [OpLean.Lang.HwFp]

set_option maxHeartbeats 800000 in
/-- Generic free-running-wave theorem for a hoisted `128×128` GEMM kernel with an element-wise
epilogue `f`, from `HKernel.asyncCheck`, its store sites, and its `StrongIR` judgment. -/
theorem gemm128Epilogue_async_refines_hbm_bv {hk : HKernel}
    (hC : hk.asyncCheck 8 = true)
    (hSites : ∀ x ∈ hk.body.storeSites, x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites)
    (f : BitVec 32 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hWP : HWgMatrixExecWP hk 8 hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 }
      (fun stF =>
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a))) :
    ∃ tr : MProg 32,
      GTrace (lowerHKernel hk).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig hk) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig hk) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  obtain ⟨tr, hT, hAll⟩ := lowerHKernel_async_of_check hC ptrs u32s wgX wgY
    (gemm128_storeBounds hSites u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP
  refine ⟨tr, hT, fun stF hEx => ?_⟩
  obtain ⟨hstF, hH, _, hQ⟩ := hAll stF hEx
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

-- ===========================================================================
-- 1. `multiWaveWmmaGemm128ReluRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ReluRdna3_asyncCheck :
    multiWaveWmmaGemm128ReluRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128ReluRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128ReluRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128ReluRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ReluRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ReluRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ReluRdna3_async_refines_hbm_bv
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128ReluRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ReluRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ReluRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128ReluRdna3_asyncCheck multiWaveWmmaGemm128ReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax x 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x 0#32 0#32)
      (multiWaveWmmaGemm128ReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 2. `multiWaveWmmaGemm128ScaleRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ScaleRdna3_asyncCheck :
    multiWaveWmmaGemm128ScaleRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128ScaleRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128ScaleRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128ScaleRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ScaleRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ScaleRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ScaleRdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128ScaleRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Mul
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128ScaleRdna3_asyncCheck multiWaveWmmaGemm128ScaleRdna3_storeSites
    (fun x => f32Mul x (u32s 3))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x (u32s 3))
      (multiWaveWmmaGemm128ScaleRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 3. `multiWaveWmmaGemm128BiasAddRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128BiasAddRdna3_asyncCheck :
    multiWaveWmmaGemm128BiasAddRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128BiasAddRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128BiasAddRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128BiasAddRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128BiasAddRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128BiasAddRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128BiasAddRdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128BiasAddRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128BiasAddRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128BiasAddRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128BiasAddRdna3_asyncCheck multiWaveWmmaGemm128BiasAddRdna3_storeSites
    (fun x => f32Add x (u32s 3))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add x (u32s 3))
      (multiWaveWmmaGemm128BiasAddRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 4. `multiWaveWmmaGemm128ScaleReluRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_asyncCheck :
    multiWaveWmmaGemm128ScaleReluRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128ScaleReluRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128ScaleReluRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ScaleReluRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ScaleReluRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128ScaleReluRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleReluRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleReluRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128ScaleReluRdna3_asyncCheck multiWaveWmmaGemm128ScaleReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
      (multiWaveWmmaGemm128ScaleReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 5. `multiWaveWmmaGemm128AffineRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128AffineRdna3_asyncCheck :
    multiWaveWmmaGemm128AffineRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128AffineRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128AffineRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128AffineRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128AffineRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128AffineRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128AffineRdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128AffineRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128AffineRdna3_asyncCheck multiWaveWmmaGemm128AffineRdna3_storeSites
    (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
      (multiWaveWmmaGemm128AffineRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6. `multiWaveWmmaGemm128AffineReluRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128AffineReluRdna3_asyncCheck :
    multiWaveWmmaGemm128AffineReluRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128AffineReluRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128AffineReluRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128AffineReluRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128AffineReluRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128AffineReluRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128AffineReluRdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128AffineReluRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineReluRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineReluRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128AffineReluRdna3_asyncCheck multiWaveWmmaGemm128AffineReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
      (multiWaveWmmaGemm128AffineReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 7. `multiWaveWmmaGemm128Exp2Rdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128Exp2Rdna3_asyncCheck :
    multiWaveWmmaGemm128Exp2Rdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128Exp2Rdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128Exp2Rdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128Exp2Rdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128Exp2Rdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128Exp2Rdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128Exp2Rdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128Exp2Rdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128Exp2Rdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128Exp2Rdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128Exp2Rdna3_asyncCheck multiWaveWmmaGemm128Exp2Rdna3_storeSites
    (fun x => bvEvalValuOp .exp x 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .exp x 0#32 0#32)
      (multiWaveWmmaGemm128Exp2Rdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 8. `multiWaveWmmaGemm128SquareRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128SquareRdna3_asyncCheck :
    multiWaveWmmaGemm128SquareRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128SquareRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128SquareRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128SquareRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128SquareRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128SquareRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128SquareRdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128SquareRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128SquareRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128SquareRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Mul
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128SquareRdna3_asyncCheck multiWaveWmmaGemm128SquareRdna3_storeSites
    (fun x => f32Mul x x)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x x)
      (multiWaveWmmaGemm128SquareRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 9. `multiWaveWmmaGemm128ClampLowRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ClampLowRdna3_asyncCheck :
    multiWaveWmmaGemm128ClampLowRdna3HK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
/-- The store sites of `multiWaveWmmaGemm128ClampLowRdna3HK` are among those of the plain two-deep kernel. -/
theorem multiWaveWmmaGemm128ClampLowRdna3_storeSites :
    ∀ x ∈ multiWaveWmmaGemm128ClampLowRdna3HK.body.storeSites,
      x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ClampLowRdna3HK` under free-running waves.** As
`multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ClampLowRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ClampLowRdna3_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128ClampLowRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ClampLowRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ClampLowRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3) 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_async_refines_hbm_bv multiWaveWmmaGemm128ClampLowRdna3_asyncCheck multiWaveWmmaGemm128ClampLowRdna3_storeSites
    (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
      (multiWaveWmmaGemm128ClampLowRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

end OpLean.High
