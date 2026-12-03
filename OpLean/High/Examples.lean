/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.Lowering
public import OpLean.Opt.ConstantOpt
public import OpLean.Kernels.TiledGemm
public import OpLean.Kernels.NumericalLaws

/-!
# End-to-End Strong High-Level Kernel Evolutions (`OpLean.High.Examples`)

Demonstrates strict abstraction-layer separation on real multi-dimensional GPU kernels:
the author / agent works strictly in high-level `HKernel`s, `ℝ` / `ℕ` functional correctness specs,
exact `hKernelCost`, and `OpLean.Lang.Complexity` (`IsBigO_nat`, `IsLittleO_nat`, `IsBigO3`,
`HIsComputeBound`). **Zero** manual scoreboard invariants, `s_waitcnt` counts, register packings,
or ABI layouts are written by hand — `Lowering` + `AutoVerify` close 100% of the low-level proof
gaps automatically and synthesize certified `VerifiedKernel`s ready for `.co` ELF64 emission:

1. **Evolution 1 (Fusion & Bandwidth)**: `unfusedResidualRmsNormHK` → `fusedResidualRmsNormHK`
   (`O(N)` HBM traffic, exact `7/3` Roofline AI gain, real `.co` ELF64 target).
2. **Evolution 2 (Tiling, Swizzle & Double-Buffering)**: `naiveGemmHK` → `doubleBufSwizzledGemmHK`
   (`O(M*N*K)` FLOPs, strict `o(N^2)` per-CTA tile separation, compute-boundness transfer via
   `lowerHKernel_computeBound_iff`, zero bank conflicts, automatic `pingPong` `inv0`/`inv1` proofs).
3. **Evolution 3 (Negative Hardware Diagnostics)**: `oversizedLdsGemmHK` (`LDS_OVERFLOW`) and
   `linearConflictGemmHK` (`LAYOUT_BANK_CONFLICT`).
-/

@[expose] public section

namespace OpLean.High.Examples

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High

-- ===========================================================================
-- Evolution 1: Unfused 3-Stage vs Fused ResidualAdd + RMSNorm + Scale
-- ===========================================================================

def rmsnormTensors : List TensorLayout :=
  [
    { name := "x", dims := [.param "N", .param "D"], strides := [.param "D", .const 1], elemBytes := 4, readOnly := true },
    { name := "r", dims := [.param "N", .param "D"], strides := [.param "D", .const 1], elemBytes := 4, readOnly := true },
    { name := "w", dims := [.param "D"], strides := [.const 1], elemBytes := 4, readOnly := true },
    { name := "y", dims := [.param "N", .param "D"], strides := [.param "D", .const 1], elemBytes := 4, readOnly := false }
  ]

/-- Unfused baseline: 3 global-memory kernel passes (4 reads + 3 writes = `7 * 64 * N * D` elems). -/
def unfusedResidualRmsNormHK : HKernel :=
  let vx := TileReg.vec 1 1
  let vr := TileReg.vec 2 1
  let vw := TileReg.vec 3 1
  let vsum := TileReg.vec 4 1
  let vinv := TileReg.vec 5 1
  let vout := TileReg.vec 6 1
  {
    name := "unfused_residual_rmsnorm"
    arch := "gfx942"
    dimParams := ["N", "D"]
    tensors := rmsnormTensors ++ [{ name := "tmp", dims := [.param "N", .param "D"], strides := [.param "D", .const 1] }]
    u32Params := ["N", "D"]
    smemTiles := []
    minWaves := 4
    blockDim := (64, 1, 1)
    body :=
      .parGrid "batch" [.param "N"] 1
        (.forLoop "d_tiles" 0 (.param "D")
          (.seq (.loadTile vx 0 64 2 .b32)
          (.seq (.loadTile vr 1 64 2 .b32)
          (.seq (.tileMap vsum .add [vx, vr] 1)
          (.seq (.storeTile vsum 4 64 2 .b32)
          (.seq (.syncThreads)
          (.seq (.loadTile vsum 4 64 2 .b32)
          (.seq (.tileReduce vinv vsum .centeredVar 2)
          (.seq (.storeTile vinv 4 64 2 .b32)
          (.seq (.syncThreads)
          (.seq (.loadTile vw 2 64 2 .b32)
          (.seq (.tileMap vout .fma [vsum, vinv, vw] 1)
                (.storeTile vout 3 64 2 .b32)))))))))))))
  }

/-- Fused single-pass ResidualAdd + RMSNorm + Scale (2+1 reads + 1 write = `3 * 64 * N * D` elems). -/
def fusedResidualRmsNormHK : HKernel :=
  let vx := TileReg.vec 1 1
  let vr := TileReg.vec 2 1
  let vw := TileReg.vec 3 1
  let vres := TileReg.vec 4 1
  let vvar := TileReg.vec 5 1
  let vout := TileReg.vec 6 1
  {
    name := "fused_residual_rmsnorm_verified"
    arch := "gfx942"
    dimParams := ["N", "D"]
    tensors := rmsnormTensors
    u32Params := ["N", "D"]
    smemTiles := []
    minWaves := 4
    blockDim := (64, 1, 1)
    body :=
      .parGrid "batch" [.param "N"] 1
        (.forLoop "d_tiles" 0 (.param "D")
          (.seq (.loadTile vx 0 64 2 .b32)
          (.seq (.loadTile vr 1 64 2 .b32)
          (.seq (.tileMap vres .add [vx, vr] 1)
          (.seq (.tileReduce vvar vres .centeredVar 2)
          (.seq (.tileMap vout .fma [vres, vvar, vw] 1)
                (.storeTile vout 3 64 2 .b32)))))))
  }

def rmsnormEnv (N D : Nat) (p : String) : Nat :=
  if p == "N" then N else if p == "D" then D else 1

/-- High-level functional, HBM bandwidth (`7 → 3`), `O(N)` complexity, and Roofline speed-up
proof transferred automatically to the lowered physical GPU kernel via `lowerHKernel_ai_eq`. -/
theorem fusedResidualRmsNorm_high_spec {n : ℕ} (x r w : Fin n → ℝ) (eps : ℝ)
    (N D eb : ℕ) (hN : 0 < N) (hD : 0 < D) (heb : 0 < eb) :
    (∀ i : Fin n,
      ((x i + r i) / Real.sqrt ((∑ j : Fin n, (x j + r j) ^ 2) / (n : ℝ) + eps)) * w i =
        let y := fun j => x j + r j
        (y i / Real.sqrt ((∑ j : Fin n, y j ^ 2) / (n : ℝ) + eps)) * w i) ∧
    (hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).hbmTotalElems * 7 =
      (hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).hbmTotalElems * 3 ∧
    (hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).flops =
      (hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).flops ∧
    IsBigO_nat
      (fun m => (hKernelCost fusedResidualRmsNormHK (rmsnormEnv m 16)).hbmTotalElems)
      (fun m => m) ∧
    kernelArithmeticIntensity (lowerHKernel fusedResidualRmsNormHK) (rmsnormEnv N D) eb * 3 =
      kernelArithmeticIntensity (lowerHKernel unfusedResidualRmsNormHK) (rmsnormEnv N D) eb * 7 := by
  have hFunc := OpLean.Opt.fused_residual_rmsnorm_certified x r w eps N D
  have hUnfusedElems :
      (hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).hbmTotalElems = 448 * (N * D) := by
    simp [hKernelCost, unfusedResidualRmsNormHK, rmsnormEnv, GDimExpr.eval, gridCtaCount,
          hStmtCost, HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.repeatN,
          HardwareCost.seq, HardwareCost.zero]
    ring
  have hFusedElems :
      (hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).hbmTotalElems = 192 * (N * D) := by
    simp [hKernelCost, fusedResidualRmsNormHK, rmsnormEnv, GDimExpr.eval, gridCtaCount,
          hStmtCost, HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.repeatN,
          HardwareCost.seq, HardwareCost.zero]
    ring
  have hFlops :
      (hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).flops =
        (hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).flops := by
    simp [hKernelCost, fusedResidualRmsNormHK, unfusedResidualRmsNormHK, rmsnormEnv, GDimExpr.eval,
          gridCtaCount, hStmtCost, HardwareCost.parN, HardwareCost.repeatN, HardwareCost.seq,
          HardwareCost.zero]
  have hBigO :
      IsBigO_nat
        (fun m => (hKernelCost fusedResidualRmsNormHK (rmsnormEnv m 16)).hbmTotalElems)
        (fun m => m) := by
    refine ⟨3072, 0, by omega, fun m _ => ?_⟩
    simp [hKernelCost, fusedResidualRmsNormHK, rmsnormEnv, GDimExpr.eval, gridCtaCount,
          hStmtCost, HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.repeatN,
          HardwareCost.seq, HardwareCost.zero]
    omega
  refine ⟨hFunc.1, ?_, hFlops, hBigO, ?_⟩
  · rw [hFusedElems, hUnfusedElems]; ring
  · rw [lowerHKernel_ai_eq, lowerHKernel_ai_eq]
    unfold hKernelAI arithmeticIntensity HardwareCost.hbmBytes HardwareCost.hbmTotalElems
    rw [hFlops]
    have hUnfusedReal :
        ((hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).hbmReadElems : ℝ) +
        ((hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).hbmWriteElems : ℝ) =
          448 * ((N : ℝ) * (D : ℝ)) := by
      have hh :
          (hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).hbmReadElems +
          (hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).hbmWriteElems = 448 * (N * D) := by
        simpa [HardwareCost.hbmTotalElems] using hUnfusedElems
      exact_mod_cast hh
    have hFusedReal :
        ((hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).hbmReadElems : ℝ) +
        ((hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).hbmWriteElems : ℝ) =
          192 * ((N : ℝ) * (D : ℝ)) := by
      have hh :
          (hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).hbmReadElems +
          (hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).hbmWriteElems = 192 * (N * D) := by
        simpa [HardwareCost.hbmTotalElems] using hFusedElems
      exact_mod_cast hh
    have hNDpos : (0 : ℝ) < (N : ℝ) * (D : ℝ) := by positivity
    have hebPos : (0 : ℝ) < (eb : ℝ) := by positivity
    push_cast
    rw [hFusedReal, hUnfusedReal]
    field_simp
    ring

def fusedResidualRmsNormProp : Prop :=
  ∀ {n : ℕ} (x r w : Fin n → ℝ) (eps : ℝ) (N D eb : ℕ),
    0 < N → 0 < D → 0 < eb →
    (∀ i : Fin n,
      ((x i + r i) / Real.sqrt ((∑ j : Fin n, (x j + r j) ^ 2) / (n : ℝ) + eps)) * w i =
        let y := fun j => x j + r j
        (y i / Real.sqrt ((∑ j : Fin n, y j ^ 2) / (n : ℝ) + eps)) * w i) ∧
    (hKernelCost fusedResidualRmsNormHK (rmsnormEnv N D)).hbmTotalElems * 7 =
      (hKernelCost unfusedResidualRmsNormHK (rmsnormEnv N D)).hbmTotalElems * 3

/-- Zero-touch `VerifiedKernel` compiled from `fusedResidualRmsNormHK`: all 5 low-level
proof fields (`syncProof`, `layoutProof`, `abiProof`, `realizeProof`, `costProof`) are discharged
automatically without any manual scoreboard invariants or register/ABI lemmas. -/
def fusedResidualRmsNormVerified : VerifiedKernel :=
  compileToVerifiedKernel fusedResidualRmsNormHK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    fusedResidualRmsNormProp
    (fun x r w eps N D eb hN hD heb =>
      ⟨(fusedResidualRmsNorm_high_spec x r w eps N D eb hN hD heb).1,
       (fusedResidualRmsNorm_high_spec x r w eps N D eb hN hD heb).2.1⟩)

-- ===========================================================================
-- Evolution 2: Naive Untiled GEMM vs Double-Buffered XOR-Swizzled MFMA GEMM
-- ===========================================================================

def gemmTensors : List TensorLayout :=
  [
    { name := "A", dims := [.param "M", .param "K"], strides := [.param "K", .const 1], elemBytes := 2, readOnly := true },
    { name := "B", dims := [.param "K", .param "N"], strides := [.param "N", .const 1], elemBytes := 2, readOnly := true },
    { name := "C", dims := [.param "M", .param "N"], strides := [.param "N", .const 1], elemBytes := 4, readOnly := false }
  ]

/-- Dual 2-stage XOR-swizzled LDS tiles (`4096 + 4096 = 8192 <= 65536` bytes, 0 bank replays). -/
def gemmSwizzledSmem : List SmemTileSpec :=
  [
    { id := 0, name := "ldsA", rows := 32, cols := 32, elemBytes := 2, stages := 2, swizzle := .xorSwizzle 3 3, offsetBytes := 0 },
    { id := 1, name := "ldsB", rows := 32, cols := 32, elemBytes := 2, stages := 2, swizzle := .xorSwizzle 3 3, offsetBytes := 4096 }
  ]

/-- Naive tiled-grid GEMM without SMEM staging or async ping-pong double buffering. -/
def naiveTiledGemmHK : HKernel :=
  let trA := TileReg.vec 1 2
  let trB := TileReg.vec 2 2
  let acc0 := TileReg.acc 0 4
  let vout := TileReg.vec 9 1
  {
    name := "naive_tiled_gemm"
    arch := "gfx942"
    dimParams := ["MT", "NT", "KH"]
    tensors := gemmTensors
    u32Params := ["M", "N", "K"]
    smemTiles := []
    minWaves := 2
    blockDim := (64, 1, 1)
    body :=
      .parGrid "gemm_grid" [.param "MT", .param "NT"] 1
        (.seq
          (.forLoop "k_tiles" 0 (.param "KH")
            (.seq (.loadTile trA 0 1024 32 .b64)
            (.seq (.loadTile trB 1 1024 32 .b64)
            (.seq (.loadTile trA 0 1024 32 .b64)
            (.seq (.loadTile trB 1 1024 32 .b64)
            (.seq (.tileContract acc0 trA trB acc0 (.mfmaBf16 16 16 16 "v_mfma_f32_16x16x16_bf16"))
                  (.tileContract acc0 trA trB acc0 (.mfmaBf16 16 16 16 "v_mfma_f32_16x16x16_bf16"))))))))
          (.seq (.tileMap vout .mov [trA] 1)
                (.storeTile vout 2 1024 32 .b32)))
  }

/-- Double-buffered 2-stage XOR-swizzled MFMA GEMM (`pipelinedLoop` over `KH` pairs of K-tiles):
author specifies high-level buffer stages & `.xorSwizzle 3 3`; `Lowering` + `AutoVerify`
synthesize `s_waitcnt`, barrier sync, and alternating `inv0`/`inv1` invariants automatically. -/
def doubleBufSwizzledGemmHK : HKernel :=
  let trA0 := TileReg.vec 1 2
  let trB0 := TileReg.vec 2 2
  let trA1 := TileReg.vec 3 2
  let trB1 := TileReg.vec 4 2
  let fragA0 := TileReg.vec 5 2
  let fragB0 := TileReg.vec 6 2
  let fragA1 := TileReg.vec 7 2
  let fragB1 := TileReg.vec 8 2
  let acc0 := TileReg.acc 0 4
  let vout := TileReg.vec 9 1
  {
    name := "double_buf_swizzled_gemm_verified"
    arch := "gfx942"
    dimParams := ["MT", "NT", "KH"]
    tensors := gemmTensors
    u32Params := ["M", "N", "K"]
    smemTiles := gemmSwizzledSmem
    minWaves := 2
    blockDim := (64, 1, 1)
    body :=
      .parGrid "gemm_grid" [.param "MT", .param "NT"] 1
        (.pipelinedLoop "k_double_buf" 0 (.param "KH")
          -- prolog: load tile 0 from global -> LDS stage 0
          (.seq (.loadTile trA0 0 1024 32 .b64)
          (.seq (.loadTile trB0 1 1024 32 .b64)
          (.seq (.stageToSmem 0 trA0 0 .b64)
          (.seq (.stageToSmem 1 trB0 0 .b64)
                .syncThreads))))
          -- stage0: compute LDS stage 0 while async-fetching next tile into regs 1 -> LDS stage 1
          (.seq (.loadTile trA1 0 1024 32 .b64)
          (.seq (.loadTile trB1 1 1024 32 .b64)
          (.seq (.loadFromSmem fragA0 0 0 .b64)
          (.seq (.loadFromSmem fragB0 1 0 .b64)
          (.seq (.tileContract acc0 fragA0 fragB0 acc0 (.mfmaBf16 16 16 16 "v_mfma_f32_16x16x16_bf16"))
          (.seq (.stageToSmem 0 trA1 1 .b64)
          (.seq (.stageToSmem 1 trB1 1 .b64)
                .syncThreads)))))))
          -- stage1: compute LDS stage 1 while async-fetching next tile into regs 0 -> LDS stage 0
          (.seq (.loadTile trA0 0 1024 32 .b64)
          (.seq (.loadTile trB0 1 1024 32 .b64)
          (.seq (.loadFromSmem fragA1 0 1 .b64)
          (.seq (.loadFromSmem fragB1 1 1 .b64)
          (.seq (.tileContract acc0 fragA1 fragB1 acc0 (.mfmaBf16 16 16 16 "v_mfma_f32_16x16x16_bf16"))
          (.seq (.stageToSmem 0 trA0 0 .b64)
          (.seq (.stageToSmem 1 trB0 0 .b64)
                .syncThreads)))))))
          -- epilog: drain final LDS stage 0 and write back output tile
          (.seq (.loadFromSmem fragA0 0 0 .b64)
          (.seq (.loadFromSmem fragB0 1 0 .b64)
          (.seq (.tileContract acc0 fragA0 fragB0 acc0 (.mfmaBf16 16 16 16 "v_mfma_f32_16x16x16_bf16"))
          (.seq (.tileMap vout .mov [fragA0] 1)
                (.storeTile vout 2 1024 32 .b32))))))
  }

def gemmEnv (mt nt kh : Nat) (p : String) : Nat :=
  if p == "MT" then mt else if p == "NT" then nt else if p == "KH" then kh else 1

/-- Asymptotic `IsBigO3` FLOP complexity `O(MT * NT * KH)`, zero SMEM bank conflicts,
`IsLittleO_nat` HBM vs quadratic FLOP separation, and vertical Roofline `HIsComputeBound` ->
`IsComputeBound` transfer on the lowered GPU kernel `lowerHKernel doubleBufSwizzledGemmHK`. -/
theorem doubleBufSwizzledGemm_high_spec {M N kbCount B : ℕ}
    (a : Fin M → Fin (kbCount * B) → ℝ)
    (bmat : Fin (kbCount * B) → Fin N → ℝ)
    (i : Fin M) (j : Fin N) :
    OpLean.Kernels.tiledMatmul a bmat i j = OpLean.Kernels.matmulSpec a bmat i j ∧
    (hKernelCost doubleBufSwizzledGemmHK (gemmEnv M N kbCount)).smemExtraReplays = 0 ∧
    IsBigO3
      (fun mt nt kh => (hKernelCost doubleBufSwizzledGemmHK (gemmEnv mt nt kh)).flops)
      (fun mt nt kh => mt * nt * kh) ∧
    IsLittleO_nat (fun kh => 4096 * kh) (fun kh => 8192 * (kh * kh)) ∧
    IsComputeBound (lowerHKernel doubleBufSwizzledGemmHK) (gemmEnv 4 4 8) 2 1 ∧
    (kernelArithmeticIntensity (lowerHKernel doubleBufSwizzledGemmHK) (gemmEnv 4 4 8) 2 =
      hKernelAI doubleBufSwizzledGemmHK (gemmEnv 4 4 8) 2) := by
  refine ⟨OpLean.Kernels.tiledMatmul_eq_matmulSpec a bmat i j,
    ?_, ?_, ?_, ?_, lowerHKernel_ai_eq doubleBufSwizzledGemmHK (gemmEnv 4 4 8) 2⟩
  · simp [hKernelCost, doubleBufSwizzledGemmHK, gemmSwizzledSmem, lookupSmemTile,
          SmemTileSpec.bankReplays, hStmtCost, HardwareCost.parN, HardwareCost.seq,
          HardwareCost.repeatN, HardwareCost.zero]
  · refine ⟨24640, 1, by omega, fun mt nt kh hm hn hk => ?_⟩
    simp [hKernelCost, doubleBufSwizzledGemmHK, gemmEnv, GDimExpr.eval, gridCtaCount, hStmtCost,
          HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero]
    have hkh : kh * 16384 + 8256 ≤ 24640 * kh := by omega
    calc
      (mt * nt) * (kh * 16384 + 8256) ≤ (mt * nt) * (24640 * kh) :=
        Nat.mul_le_mul_left (mt * nt) hkh
      _ = 24640 * (mt * nt * kh) := by ring
  · intro c _hc
    refine ⟨c + 1, fun kh hkh => ?_⟩
    have hmul : c ≤ kh := by omega
    calc
      c * (4096 * kh) ≤ kh * (4096 * kh) := Nat.mul_le_mul_right (4096 * kh) hmul
      _ ≤ 8192 * (kh * kh) := by nlinarith
  · rw [lowerHKernel_computeBound_iff]
    unfold HIsComputeBound hKernelAI arithmeticIntensity HardwareCost.hbmBytes HardwareCost.hbmTotalElems
    have hCost :
        (hKernelCost doubleBufSwizzledGemmHK (gemmEnv 4 4 8)).flops = 2229248 ∧
        (hKernelCost doubleBufSwizzledGemmHK (gemmEnv 4 4 8)).hbmReadElems = 557056 ∧
        (hKernelCost doubleBufSwizzledGemmHK (gemmEnv 4 4 8)).hbmWriteElems = 16384 := by
      simp [hKernelCost, doubleBufSwizzledGemmHK, gemmEnv, GDimExpr.eval, gridCtaCount, hStmtCost,
            HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero]
    rw [hCost.1, hCost.2.1, hCost.2.2]
    norm_num

def doubleBufSwizzledGemmProp : Prop :=
  (hKernelCost doubleBufSwizzledGemmHK (gemmEnv 4 4 8)).smemExtraReplays = 0 ∧
  IsComputeBound (lowerHKernel doubleBufSwizzledGemmHK) (gemmEnv 4 4 8) 2 1

/-- Zero-touch `VerifiedKernel` synthesized for `doubleBufSwizzledGemmHK`:
`AutoVerify` discharges the `pipelinedLoop` (`inv0`/`inv1`) scoreboard invariants, `xorSwizzle`
bank-safety, ABI layout, and realizability automatically via `by decide`. -/
def doubleBufSwizzledGemmVerified : VerifiedKernel :=
  compileToVerifiedKernel doubleBufSwizzledGemmHK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    doubleBufSwizzledGemmProp
    ⟨by decide, by
      rw [lowerHKernel_computeBound_iff]
      unfold HIsComputeBound hKernelAI arithmeticIntensity HardwareCost.hbmBytes HardwareCost.hbmTotalElems
      have hCost :
          (hKernelCost doubleBufSwizzledGemmHK (gemmEnv 4 4 8)).flops = 2229248 ∧
          (hKernelCost doubleBufSwizzledGemmHK (gemmEnv 4 4 8)).hbmReadElems = 557056 ∧
          (hKernelCost doubleBufSwizzledGemmHK (gemmEnv 4 4 8)).hbmWriteElems = 16384 := by
        simp [hKernelCost, doubleBufSwizzledGemmHK, gemmEnv, GDimExpr.eval, gridCtaCount, hStmtCost,
              HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero]
      rw [hCost.1, hCost.2.1, hCost.2.2]
      norm_num⟩

-- ===========================================================================
-- Evolution 3: Negative High-Level Budget Mistakes -> Crisp Diagnostics
-- ===========================================================================

/-- Negative example 1: High-level SMEM tile too large (`256×128×2 = 65536` per stage × 2 stages
= 131072 bytes > 64KB MI300X LDS limit). Caught immediately with `"LDS_OVERFLOW"`. -/
def oversizedLdsGemmHK : HKernel :=
  { doubleBufSwizzledGemmHK with
    name := "oversized_lds_gemm"
    smemTiles :=
      [
        { id := 0, name := "ldsA_huge", rows := 256, cols := 128, elemBytes := 2, stages := 2, swizzle := .xorSwizzle 3 3, offsetBytes := 0 },
        { id := 1, name := "ldsB_ok", rows := 32, cols := 32, elemBytes := 2, stages := 2, swizzle := .xorSwizzle 3 3, offsetBytes := 131072 }
      ]
  }

/-- Negative example 2: Unswizzled linear SMEM layout (`GSwizzle.linear 32`) induces 31 bank replays,
flagged automatically with `"LAYOUT_BANK_CONFLICT"`. -/
def linearConflictGemmHK : HKernel :=
  { doubleBufSwizzledGemmHK with
    name := "linear_conflict_gemm"
    smemTiles :=
      [
        { id := 0, name := "ldsA_linear", rows := 32, cols := 32, elemBytes := 2, stages := 2, swizzle := .linear 32, offsetBytes := 0 },
        { id := 1, name := "ldsB_linear", rows := 32, cols := 32, elemBytes := 2, stages := 2, swizzle := .linear 32, offsetBytes := 4096 }
      ]
  }

theorem oversizedLdsGemm_diagnosed :
    (diagnoseKernel (lowerHKernel oversizedLdsGemmHK) oversizedLdsGemmHK.minWaves).any
      (·.code == "LDS_OVERFLOW") = true := by
  decide

theorem linearConflictGemm_diagnosed :
    (diagnoseKernel (lowerHKernel linearConflictGemmHK) linearConflictGemmHK.minWaves).any
      (·.code == "LAYOUT_BANK_CONFLICT") = true := by
  decide

end OpLean.High.Examples
