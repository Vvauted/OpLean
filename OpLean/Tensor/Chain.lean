/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.LaneTensor
public import OpLean.Tensor.Plan

/-!
# A verified five-launch tensor pipeline (`OpLean.Tensor.Chain`)

Instantiates the host-plan theorem `plan_sound` with the longest chain of catalogue kernels whose
correctness is in tile + frame form and whose layouts compose (extending `Pipeline.lean`'s
`1 × 1`-grid GEMM → RMS-norm to any number `gy` of row tiles and three more stages):

| # | kernel | grid | operator |
|---|--------|------|----------|
| 1 | `multi_wave_wmma_gemm128_fast_rdna3` | `1 × gy` | `C  = A · B` (`M = 128 gy`, `N = 128`, `K = 16 Kt`) |
| 2 | `rms_var_norm_128_wg4_fp32_rdna3` | `M` | `Y1 = rmsNormW 7 C Eps Wt` |
| 3 | `wg4_wave_bias_relu_fp32_rdna3` | `M` | `Y2 = max(Y1 + Bias, Clamp)` |
| 4 | `wg8_wave_axpy_fp32_rdna3` | `M / 2` (rows of 256) | `Y3 = fma(Alpha, Y2, Resid)` |
| 5 | `exp_sum_norm_128_wg4_fp32_rdna3` | `M` | `Out = softmaxShift 7 Y3 Shift` |

Stage 4 runs on the same bytes viewed as `M/2 × 256` (`holdsF32_reshape`, `footF32_reshape`).
Every stage is an arbitrary complete concurrent grid execution (`GridRun`) of the emitted binary,
each starting from the HBM the previous one left.

`chain_sound`: the final HBM holds `chainSpec` — the composition of the five operator
specifications — in the `Out` buffer, and nothing outside the five output buffers changed.
The memory hypothesis `ChainAllocOK` is exactly the plan's lifetime condition: the output of each
launch must not overlap a buffer that is still live after it; buffers with disjoint lifetimes
(e.g. `C`, `Y2`, `Out`, or `Y1`, `Y3`) may share memory.
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid

/-- Buffer names of the chain. -/
inductive CB where
  | A | Bt | C | Eps | Wt | Y1 | Bias | Clamp | Y2 | Alpha | Resid | Y3 | Shift | Out
  deriving DecidableEq

/-- Extract an `f32` / `bf16` tensor from a typed value (junk on a type mismatch). -/
def TVal.asF32 : TVal → MatF32
  | .f32 T => T
  | .bf16 _ => fun _ _ => 0#32

def TVal.asBf16 : TVal → MatBf16
  | .bf16 T => T
  | .f32 _ => fun _ _ => 0#16

/-- Pointer tables of the five launches (host wiring). -/
def chainPtrs₁ (base : CB → BitVec 64) : Nat → BitVec 64
  | 0 => base .A | 1 => base .Bt | _ => base .C
def chainPtrs₂ (base : CB → BitVec 64) : Nat → BitVec 64
  | 0 => base .C | 1 => base .Eps | 2 => base .Wt | _ => base .Y1
def chainPtrs₃ (base : CB → BitVec 64) : Nat → BitVec 64
  | 0 => base .Y1 | 1 => base .Bias | 2 => base .Clamp | _ => base .Y2
def chainPtrs₄ (base : CB → BitVec 64) : Nat → BitVec 64
  | 0 => base .Alpha | 1 => base .Y2 | 2 => base .Resid | _ => base .Y3
def chainPtrs₅ (base : CB → BitVec 64) : Nat → BitVec 64
  | 0 => base .Y3 | 1 => base .Shift | _ => base .Out

/-- Reduction length `Kt` of the GEMM (`K = 16 Kt = 32 (k + 1)`, `k = u32s₁ 2`). -/
def chainKt (u32s₁ : Nat → BitVec 32) : Nat := 2 * (u32s₁ 2).toNat + 2

/-- The buffers: `A`, `Bᵀ` are the GEMM's `bf16x2` input views; every other buffer is a contiguous
`f32` `M × 128` matrix at its base pointer. -/
def chainBuf (gy : Nat) (base : CB → BitVec 64) (u32s₁ : Nat → BitVec 32) : CB → Buffer
  | .A => ⟨gemmAView (chainPtrs₁ base) u32s₁ gy (chainKt u32s₁), .bf16x2⟩
  | .Bt => ⟨gemmBView (chainPtrs₁ base) u32s₁ 1 (chainKt u32s₁), .bf16x2⟩
  | b => ⟨laneView (base b) (128 * gy) 128, .f32⟩

variable [HwFp]

/-- **Composed specification** of the chain. -/
def chainSpec (Kt : Nat) (A Bt : MatBf16) (Eps Wt Bias Clamp Alpha Resid Shift : MatF32) : MatF32 :=
  softmaxShift 7 (axpy Alpha (biasRelu (rmsNormW 7 (gemm .id A Bt Kt) Eps Wt) Bias Clamp) Resid) Shift

/-- The five launches as plan nodes. -/
def chainNodes (gy : Nat) (base : CB → BitVec 64) (u32s₁ : Nat → BitVec 32)
    (ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32) : List (Node CB) :=
  [ ⟨[.A, .Bt], .C,
      fun env => .f32 (gemm .id (env .A).asBf16 (env .Bt).asBf16 (chainKt u32s₁)),
      GridRun (N := 1 * gy) multiWaveWmmaGemm128FastRdna3Verified.emitted
        (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 ka₁ (wg2D 1))⟩,
    ⟨[.C, .Eps, .Wt], .Y1,
      fun env => .f32 (rmsNormW 7 (env .C).asF32 (env .Eps).asF32 (env .Wt).asF32),
      GridRun (N := 128 * gy) rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
        (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 ka₂ wg1D)⟩,
    ⟨[.Y1, .Bias, .Clamp], .Y2,
      fun env => .f32 (biasRelu (env .Y1).asF32 (env .Bias).asF32 (env .Clamp).asF32),
      GridRun (N := 128 * gy) wg4WaveBiasReluFp32Rdna3Verified.emitted
        (vkLaunch wg4WaveBiasReluFp32Rdna3Verified 4 ka₃ wg1D)⟩,
    ⟨[.Alpha, .Y2, .Resid], .Y3,
      fun env => .f32 (axpy (env .Alpha).asF32 (env .Y2).asF32 (env .Resid).asF32),
      GridRun (N := 64 * gy) wg8WaveAxpyFp32Rdna3Verified.emitted
        (vkLaunch wg8WaveAxpyFp32Rdna3Verified 8 ka₄ wg1D)⟩,
    ⟨[.Y3, .Shift], .Out,
      fun env => .f32 (softmaxShift 7 (env .Y3).asF32 (env .Shift).asF32),
      GridRun (N := 128 * gy) expSumNorm128Wg4Fp32Rdna3Verified.emitted
        (vkLaunch expSumNorm128Wg4Fp32Rdna3Verified 4 ka₅ wg1D)⟩ ]

/-- **Host memory hypothesis** = the plan's lifetime condition for this chain: each launch's
output does not overlap any *other* buffer live after it. -/
def ChainAllocOK (gy : Nat) (base : CB → BitVec 64) (u32s₁ : Nat → BitVec 32) : Prop :=
  let buf := chainBuf gy base u32s₁
  let D := fun (o b : CB) => ∀ a, (buf o).foot a → ¬ (buf b).foot a
  (∀ b ∈ [CB.Eps, .Wt, .Bias, .Clamp, .Alpha, .Resid, .Shift], D .C b) ∧
  (∀ b ∈ [CB.Bias, .Clamp, .Alpha, .Resid, .Shift], D .Y1 b) ∧
  (∀ b ∈ [CB.Alpha, .Resid, .Shift], D .Y2 b) ∧
  D .Y3 .Shift

-- ---------------------------------------------------------------------------
-- Realisation of each node by its kernel's tensor theorem
-- ---------------------------------------------------------------------------

theorem holds_f32_inv {b : Buffer} (hd : b.dtype = .f32) {h : HBM} {v : TVal}
    (hH : b.Holds h v) : ∃ T, v = .f32 T ∧ HoldsF32 h b.view T := by
  cases v with
  | f32 T => exact ⟨T, rfl, hH.2⟩
  | bf16 T => exact absurd (hd.symm.trans hH.1) (by decide)

theorem holds_bf16_inv {b : Buffer} (hd : b.dtype = .bf16x2) {h : HBM} {v : TVal}
    (hH : b.Holds h v) : ∃ T, v = .bf16 T ∧ HoldsBf16 h b.view T := by
  cases v with
  | bf16 T => exact ⟨T, rfl, hH.2⟩
  | f32 T => exact absurd (hd.symm.trans hH.1) (by decide)

theorem chain_node1 (gy : Nat) (base : CB → BitVec 64) (u32s₁ : Nat → BitVec 32)
    (ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32)
    (hka₁ : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK (chainPtrs₁ base) u32s₁ ka₁)
    (hldc : (u32s₁ 1).toNat = 128)
    (hBA : 2 * ((128 * gy) * (u32s₁ 0).toNat + (16 * chainKt u32s₁ + 16)) < 2 ^ 32)
    (hBB : 2 * ((128 * 1) * (u32s₁ 0).toNat + (16 * chainKt u32s₁ + 16)) < 2 ^ 32)
    (hBC : 4 * ((128 * gy) * 128 + 128) < 2 ^ 32)
    (hsep₁ : WindowsSeparated (gemmSpec 18) ka₁ 0) :
    ((chainNodes gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅)[0]'(by simp [chainNodes])).Realizes
      (chainBuf gy base u32s₁) := by
  rintro h h' env ⟨gsF, hC, hExec, rfl⟩ hIns
  obtain ⟨a, ea, hA⟩ := holds_bf16_inv rfl (hIns .A (by simp [chainNodes]))
  obtain ⟨b, eb, hB⟩ := holds_bf16_inv rfl (hIns .Bt (by simp [chainNodes]))
  have hView : gemmCView (chainPtrs₁ base) u32s₁ 1 gy = laneView (base .C) (128 * gy) 128 := by
    simp only [gemmCView, laneView, hldc, chainPtrs₁]
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128FastRdna3_tensor_sound 1 gy (chainPtrs₁ base) u32s₁ ka₁
    hka₁ h a b ⟨hA, hB, hBA, hBB, by rw [hldc], by rw [hldc]; exact hBC⟩ hsep₁ hC hExec
  rw [hView] at hT hF
  simp only [chainNodes, List.getElem_cons_zero, ea, eb, TVal.asBf16]
  exact ⟨⟨rfl, hT⟩, hF⟩

theorem chain_node2 (gy : Nat) (base : CB → BitVec 64) (u32s₁ u32s₂ : Nat → BitVec 32)
    (ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32)
    (hka₂ : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK (chainPtrs₂ base) u32s₂ ka₂)
    (hBL : 4 * (128 * gy * 128) < 2 ^ 32)
    (hSep₂ : ∀ wgX, wgX < 128 * gy → LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 (chainPtrs₂ base) wgX)
    (hsep₂ : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ ka₂ 0) :
    ((chainNodes gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅)[1]'(by simp [chainNodes])).Realizes
      (chainBuf gy base u32s₁) := by
  rintro h h' env ⟨gsF, hC, hExec, rfl⟩ hIns
  obtain ⟨x, ex, hX⟩ := holds_f32_inv rfl (hIns .C (by simp [chainNodes]))
  obtain ⟨e, ee, hE⟩ := holds_f32_inv rfl (hIns .Eps (by simp [chainNodes]))
  obtain ⟨w, ew, hW⟩ := holds_f32_inv rfl (hIns .Wt (by simp [chainNodes]))
  obtain ⟨hT, hF⟩ := rmsVarNorm128Wg4Fp32Rdna3_tensor_sound (128 * gy) (chainPtrs₂ base) u32s₂ ka₂
    hka₂ h x e w hX hE hW hBL hSep₂ hsep₂ hC hExec
  simp only [chainNodes, List.getElem_cons_succ, List.getElem_cons_zero, ex, ee, ew, TVal.asF32]
  exact ⟨⟨rfl, hT⟩, hF⟩

theorem chain_node3 (gy : Nat) (base : CB → BitVec 64) (u32s₁ u32s₃ : Nat → BitVec 32)
    (ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32)
    (hka₃ : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK (chainPtrs₃ base) u32s₃ ka₃)
    (hBL : 4 * (128 * gy * 128) < 2 ^ 32)
    (hSep₃ : ∀ wgX, wgX < 128 * gy → LaneWindowsSeparated wg4WaveBiasReluFp32Rdna3HK 4 (chainPtrs₃ base) wgX)
    (hsep₃ : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ ka₃ 0) :
    ((chainNodes gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅)[2]'(by simp [chainNodes])).Realizes
      (chainBuf gy base u32s₁) := by
  rintro h h' env ⟨gsF, hC, hExec, rfl⟩ hIns
  obtain ⟨x, ex, hX⟩ := holds_f32_inv rfl (hIns .Y1 (by simp [chainNodes]))
  obtain ⟨b, eb, hB⟩ := holds_f32_inv rfl (hIns .Bias (by simp [chainNodes]))
  obtain ⟨c, ec, hCl⟩ := holds_f32_inv rfl (hIns .Clamp (by simp [chainNodes]))
  obtain ⟨hT, hF⟩ := wg4WaveBiasReluFp32Rdna3_tensor_sound (128 * gy) (chainPtrs₃ base) u32s₃ ka₃
    hka₃ h x b c hX hB hCl hBL hSep₃ hsep₃ hC hExec
  simp only [chainNodes, List.getElem_cons_succ, List.getElem_cons_zero, ex, eb, ec, TVal.asF32]
  exact ⟨⟨rfl, hT⟩, hF⟩

/-- The `M × 128` buffers seen as `M/2 × 256` (stage 4). -/
theorem laneView_reshape2 (p : BitVec 64) (gy : Nat) (h : HBM) (X : MatF32) :
    HoldsF32 h (laneView p (128 * gy) 128) X ↔
      HoldsF32 h (laneView p (64 * gy) 256) (reshapeRows 2 128 X) := by
  have e : 128 * gy = 64 * gy * 2 := by omega
  simp only [laneView, e]
  exact holdsF32_reshape h p (64 * gy) 2 128 X

theorem footLane_reshape2 (p : BitVec 64) (gy : Nat) (a : BitVec 64) :
    footF32 (laneView p (128 * gy) 128) a ↔ footF32 (laneView p (64 * gy) 256) a := by
  have e : 128 * gy = 64 * gy * 2 := by omega
  simp only [laneView, e]
  exact footF32_reshape p (64 * gy) 2 128 a

theorem chain_node4 (gy : Nat) (base : CB → BitVec 64) (u32s₁ u32s₄ : Nat → BitVec 32)
    (ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32)
    (hka₄ : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK (chainPtrs₄ base) u32s₄ ka₄)
    (hBL : 4 * (128 * gy * 128) < 2 ^ 32)
    (hSep₄ : ∀ wgX, wgX < 64 * gy → LaneWindowsSeparated wg8WaveAxpyFp32Rdna3HK 8 (chainPtrs₄ base) wgX)
    (hsep₄ : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ ka₄ 0) :
    ((chainNodes gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅)[3]'(by simp [chainNodes])).Realizes
      (chainBuf gy base u32s₁) := by
  rintro h h' env ⟨gsF, hC, hExec, rfl⟩ hIns
  obtain ⟨al, eal, hAl⟩ := holds_f32_inv rfl (hIns .Alpha (by simp [chainNodes]))
  obtain ⟨x, ex, hX⟩ := holds_f32_inv rfl (hIns .Y2 (by simp [chainNodes]))
  obtain ⟨r, er, hR⟩ := holds_f32_inv rfl (hIns .Resid (by simp [chainNodes]))
  obtain ⟨hT, hF⟩ := wg8WaveAxpyFp32Rdna3_tensor_sound (64 * gy) (chainPtrs₄ base) u32s₄ ka₄
    hka₄ h (reshapeRows 2 128 al) (reshapeRows 2 128 x) (reshapeRows 2 128 r)
    ((laneView_reshape2 _ gy h al).1 hAl) ((laneView_reshape2 _ gy h x).1 hX)
    ((laneView_reshape2 _ gy h r).1 hR) (by omega) hSep₄ hsep₄ hC hExec
  simp only [chainNodes, List.getElem_cons_succ, List.getElem_cons_zero, eal, ex, er, TVal.asF32]
  refine ⟨⟨rfl, (laneView_reshape2 _ gy _ _).2 hT⟩, fun a ha => hF a ?_⟩
  rwa [← footLane_reshape2]

theorem chain_node5 (gy : Nat) (base : CB → BitVec 64) (u32s₁ u32s₅ : Nat → BitVec 32)
    (ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32)
    (hka₅ : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK (chainPtrs₅ base) u32s₅ ka₅)
    (hBL : 4 * (128 * gy * 128) < 2 ^ 32)
    (hSep₅ : ∀ wgX, wgX < 128 * gy → LaneWindowsSeparated expSumNorm128Wg4Fp32Rdna3HK 4 (chainPtrs₅ base) wgX)
    (hsep₅ : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ ka₅ 0) :
    ((chainNodes gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅)[4]'(by simp [chainNodes])).Realizes
      (chainBuf gy base u32s₁) := by
  rintro h h' env ⟨gsF, hC, hExec, rfl⟩ hIns
  obtain ⟨x, ex, hX⟩ := holds_f32_inv rfl (hIns .Y3 (by simp [chainNodes]))
  obtain ⟨y, ey, hY⟩ := holds_f32_inv rfl (hIns .Shift (by simp [chainNodes]))
  obtain ⟨hT, hF⟩ := expSumNorm128Wg4Fp32Rdna3_tensor_sound (128 * gy) (chainPtrs₅ base) u32s₅ ka₅
    hka₅ h x y hX hY hBL hSep₅ hsep₅ hC hExec
  simp only [chainNodes, List.getElem_cons_succ, List.getElem_cons_zero, ex, ey, TVal.asF32]
  exact ⟨⟨rfl, hT⟩, hF⟩

-- ---------------------------------------------------------------------------
-- The pipeline theorem
-- ---------------------------------------------------------------------------

/-- **Verified five-launch pipeline** `Linear → RMSNorm → bias+ReLU → axpy → softmax` over shared
HBM: every execution of the five launches (each an arbitrary complete concurrent grid execution of
its emitted binary) ends with `Out` holding the composed specification `chainSpec`, and memory
outside the five output buffers unchanged. -/
theorem chain_sound (gy : Nat) (base : CB → BitVec 64)
    (u32s₁ u32s₂ u32s₃ u32s₄ u32s₅ ka₁ ka₂ ka₃ ka₄ ka₅ : Nat → BitVec 32)
    (hka₁ : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK (chainPtrs₁ base) u32s₁ ka₁)
    (hka₂ : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK (chainPtrs₂ base) u32s₂ ka₂)
    (hka₃ : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK (chainPtrs₃ base) u32s₃ ka₃)
    (hka₄ : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK (chainPtrs₄ base) u32s₄ ka₄)
    (hka₅ : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK (chainPtrs₅ base) u32s₅ ka₅)
    (hldc : (u32s₁ 1).toNat = 128)
    (hBA : 2 * ((128 * gy) * (u32s₁ 0).toNat + (16 * chainKt u32s₁ + 16)) < 2 ^ 32)
    (hBB : 2 * ((128 * 1) * (u32s₁ 0).toNat + (16 * chainKt u32s₁ + 16)) < 2 ^ 32)
    (hBL : 4 * (128 * gy * 128 + 128) < 2 ^ 32)
    (hsep₁ : WindowsSeparated (gemmSpec 18) ka₁ 0)
    (hsep₂ : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ ka₂ 0)
    (hsep₃ : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ ka₃ 0)
    (hsep₄ : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ ka₄ 0)
    (hsep₅ : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ ka₅ 0)
    (hSep₂ : ∀ wgX, wgX < 128 * gy → LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 (chainPtrs₂ base) wgX)
    (hSep₃ : ∀ wgX, wgX < 128 * gy → LaneWindowsSeparated wg4WaveBiasReluFp32Rdna3HK 4 (chainPtrs₃ base) wgX)
    (hSep₄ : ∀ wgX, wgX < 64 * gy → LaneWindowsSeparated wg8WaveAxpyFp32Rdna3HK 8 (chainPtrs₄ base) wgX)
    (hSep₅ : ∀ wgX, wgX < 128 * gy → LaneWindowsSeparated expSumNorm128Wg4Fp32Rdna3HK 4 (chainPtrs₅ base) wgX)
    (hAlloc : ChainAllocOK gy base u32s₁)
    (h₀ : HBM) (A Bt : MatBf16) (Eps Wt Bias Clamp Alpha Resid Shift : MatF32)
    (hA : HoldsBf16 h₀ (gemmAView (chainPtrs₁ base) u32s₁ gy (chainKt u32s₁)) A)
    (hBt : HoldsBf16 h₀ (gemmBView (chainPtrs₁ base) u32s₁ 1 (chainKt u32s₁)) Bt)
    (hEps : HoldsF32 h₀ (laneView (base .Eps) (128 * gy) 128) Eps)
    (hWt : HoldsF32 h₀ (laneView (base .Wt) (128 * gy) 128) Wt)
    (hBias : HoldsF32 h₀ (laneView (base .Bias) (128 * gy) 128) Bias)
    (hClamp : HoldsF32 h₀ (laneView (base .Clamp) (128 * gy) 128) Clamp)
    (hAlpha : HoldsF32 h₀ (laneView (base .Alpha) (128 * gy) 128) Alpha)
    (hResid : HoldsF32 h₀ (laneView (base .Resid) (128 * gy) 128) Resid)
    (hShift : HoldsF32 h₀ (laneView (base .Shift) (128 * gy) 128) Shift)
    {h₁ h₂ h₃ h₄ h₅ : HBM}
    (hE₁ : GridRun (N := 1 * gy) multiWaveWmmaGemm128FastRdna3Verified.emitted
      (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 ka₁ (wg2D 1)) h₀ h₁)
    (hE₂ : GridRun (N := 128 * gy) rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
      (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 ka₂ wg1D) h₁ h₂)
    (hE₃ : GridRun (N := 128 * gy) wg4WaveBiasReluFp32Rdna3Verified.emitted
      (vkLaunch wg4WaveBiasReluFp32Rdna3Verified 4 ka₃ wg1D) h₂ h₃)
    (hE₄ : GridRun (N := 64 * gy) wg8WaveAxpyFp32Rdna3Verified.emitted
      (vkLaunch wg8WaveAxpyFp32Rdna3Verified 8 ka₄ wg1D) h₃ h₄)
    (hE₅ : GridRun (N := 128 * gy) expSumNorm128Wg4Fp32Rdna3Verified.emitted
      (vkLaunch expSumNorm128Wg4Fp32Rdna3Verified 4 ka₅ wg1D) h₄ h₅) :
    HoldsF32 h₅ (laneView (base .Out) (128 * gy) 128)
        (chainSpec (chainKt u32s₁) A Bt Eps Wt Bias Clamp Alpha Resid Shift) ∧
      (∀ a, (∀ b ∈ [CB.C, .Y1, .Y2, .Y3, .Out], ¬ footF32 (laneView (base b) (128 * gy) 128) a) →
        h₅ a = h₀ a) := by
  have hBL' : 4 * (128 * gy * 128) < 2 ^ 32 := by omega
  have hBC : 4 * ((128 * gy) * 128 + 128) < 2 ^ 32 := by omega
  let ns := chainNodes gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅
  have hR : ∀ n ∈ ns, n.Realizes (chainBuf gy base u32s₁) := by
    intro n hn
    simp only [ns, chainNodes, List.mem_cons, List.not_mem_nil, or_false] at hn
    rcases hn with rfl | rfl | rfl | rfl | rfl
    · exact chain_node1 gy base u32s₁ ka₁ ka₂ ka₃ ka₄ ka₅ hka₁ hldc hBA hBB hBC hsep₁
    · exact chain_node2 gy base u32s₁ u32s₂ ka₁ ka₂ ka₃ ka₄ ka₅ hka₂ hBL' hSep₂ hsep₂
    · exact chain_node3 gy base u32s₁ u32s₃ ka₁ ka₂ ka₃ ka₄ ka₅ hka₃ hBL' hSep₃ hsep₃
    · exact chain_node4 gy base u32s₁ u32s₄ ka₁ ka₂ ka₃ ka₄ ka₅ hka₄ hBL' hSep₄ hsep₄
    · exact chain_node5 gy base u32s₁ u32s₅ ka₁ ka₂ ka₃ ka₄ ka₅ hka₅ hBL' hSep₅ hsep₅
  have hExecs : Execs ns h₀ h₅ := ⟨h₁, hE₁, h₂, hE₂, h₃, hE₃, h₄, hE₄, h₅, hE₅, rfl⟩
  obtain ⟨aC, aY1, aY2, aY3⟩ := hAlloc
  have hL : LifetimeOK (chainBuf gy base u32s₁) [CB.Out] ns := by
    refine ⟨?_, ?_, ?_, ?_, ?_, trivial⟩ <;> intro b hb hne <;> cases b <;>
      simp [Live, ns, chainNodes] at hb hne ⊢
    all_goals first
      | exact aC _ (by simp)
      | exact aY1 _ (by simp)
      | exact aY2 _ (by simp)
      | exact aY3
  let env₀ : CB → TVal := fun b => match b with
    | .A => .bf16 A | .Bt => .bf16 Bt | .Eps => .f32 Eps | .Wt => .f32 Wt | .Bias => .f32 Bias
    | .Clamp => .f32 Clamp | .Alpha => .f32 Alpha | .Resid => .f32 Resid | .Shift => .f32 Shift
    | _ => .f32 (fun _ _ => 0#32)
  have hInit : ∀ b, Live [CB.Out] ns b → (chainBuf gy base u32s₁ b).Holds h₀ (env₀ b) := by
    intro b hb
    cases b <;> simp [Live, ns, chainNodes] at hb
    · exact ⟨rfl, hA⟩
    · exact ⟨rfl, hBt⟩
    · exact ⟨rfl, hEps⟩
    · exact ⟨rfl, hWt⟩
    · exact ⟨rfl, hBias⟩
    · exact ⟨rfl, hClamp⟩
    · exact ⟨rfl, hAlpha⟩
    · exact ⟨rfl, hResid⟩
    · exact ⟨rfl, hShift⟩
  refine ⟨?_, ?_⟩
  · have := plan_sound (chainBuf gy base u32s₁) [CB.Out] ns hR hL h₀ h₅ env₀ hInit hExecs .Out
      (by simp)
    exact this.2
  · intro a ha
    refine plan_frame_of_realizes (chainBuf gy base u32s₁) [CB.Out] ns hR hL h₀ h₅ env₀ hInit
      hExecs a ?_
    intro n hn
    simp only [ns, chainNodes, List.mem_cons, List.not_mem_nil, or_false] at hn
    rcases hn with rfl | rfl | rfl | rfl | rfl
    · exact ha .C (by simp)
    · exact ha .Y1 (by simp)
    · exact ha .Y2 (by simp)
    · exact ha .Y3 (by simp)
    · exact ha .Out (by simp)

end OpLean.Tensor
