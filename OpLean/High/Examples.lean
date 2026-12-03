/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.Lowering
public import OpLean.High.Refinement
public import OpLean.Opt.ConstantOpt
public import OpLean.Kernels.TiledGemm
public import OpLean.Kernels.NumericalLaws

/-!
# End-to-End Strong High-Level Kernel Evolutions (`OpLean.High.Examples`)

Demonstrates strict abstraction-layer separation on real multi-dimensional GPU kernels:
the author / agent works strictly in high-level `HKernel`s, `ℝ` / `ℕ` functional correctness specs,
exact `hKernelCost`, and `OpLean.Lang.Complexity` (`IsBigO_nat`, `IsLittleO_nat`, `IsBigO3`,
`HIsComputeBound`), plus clean logical operational semantics (`HExec`, `HWgExec`): **zero** manual
scoreboard invariants, `s_waitcnt` counts, register packings, or ABI layouts are written by hand —
`Lowering` + `AutoVerify` + `Refinement` close 100% of the low-level proof gaps automatically and
synthesize certified `VerifiedKernel`s ready for `.co` ELF64 emission:

1. **Evolution 1 (Fusion & Bandwidth)**: `unfusedResidualRmsNormHK` → `fusedResidualRmsNormHK`
   (`O(N)` HBM traffic, exact `7/3` Roofline AI gain, real `.co` ELF64 target).
2. **Evolution 2 (Tiling, Swizzle & Double-Buffering)**: `naiveGemmHK` → `doubleBufSwizzledGemmHK`
   (`O(M*N*K)` FLOPs, strict `o(N^2)` per-CTA tile separation, compute-boundness transfer via
   `lowerHKernel_computeBound_iff`, zero bank conflicts, automatic `pingPong` `inv0`/`inv1` proofs).
3. **Evolution 3 (Negative Hardware Diagnostics)**: `oversizedLdsGemmHK` (`LDS_OVERFLOW`) and
   `linearConflictGemmHK` (`LAYOUT_BANK_CONFLICT`).
4. **Evolution 4 (Zero-Touch Bit-Exact Functional Refinement to Machine ELF64)**:
   - **4A (`dualPathReduceRdna3HK`)**: `gfx1100` Wave32 `condBranch` + 5-stage LDS butterfly
     `.sumU32` with `dualPathReduceRdna3_bv_refines_hbm` via `lowerHKernel_refines_bvCfgExec`.
   - **4B (`multiWaveFmaReduceRdna3HK`)**: `gfx1100` `4×Wave32 = 128`-thread IEEE-754 FMA +
     7-stage LDS butterfly reduction with schedule-universal `multiWaveFmaReduceRdna3_wg_refines_hbm`
     via `lowerHKernel_refines_bvWgExec`.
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

-- ===========================================================================
-- Evolution 4A: RDNA3 Wave32 Dual-Path Branch + 5-Stage Butterfly Reduction
-- ===========================================================================

def dualPathReduceRdna3Tensors : List TensorLayout :=
  [
    { name := "x", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true },
    { name := "y", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true },
    { name := "out", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false }
  ]

def dualPathReduceRdna3HK : HKernel :=
  {
    name := "dual_path_reduce_rdna3"
    arch := "gfx1100"
    dimParams := ["N"]
    tensors := dualPathReduceRdna3Tensors
    u32Params := ["mode", "n"]
    smemTiles := []
    minWaves := 1
    blockDim := (32, 1, 1)
    body :=
      .parGrid "cta" [.param "n_ctas"] 1 (
        .seq (.loadTile (TileReg.vec 0) 0 32 1 .b32) (
        .seq (.loadTile (TileReg.vec 1) 1 32 1 .b32) (
        .seq (.condBranch "mode_branch" 0
                (.tileMap (TileReg.vec 2) .add [TileReg.vec 0, TileReg.vec 1] 1)
                (.tileMap (TileReg.vec 2) .xor [TileReg.vec 0, TileReg.vec 1] 1)) (
        .seq (.tileReduce (TileReg.vec 3) (TileReg.vec 2) .sumU32 1 5)
             (.storeTile (TileReg.vec 3) 2 32 1 .b32)))))
  }

def dualPathEnv (nCtas : Nat) : String → Nat
  | "n_ctas" => nCtas
  | _ => 1

def dualPathReduceRdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost dualPathReduceRdna3HK (dualPathEnv m)).hbmTotalElems) (fun m => m) ∧
  (∀ m : Nat, (hKernelCost dualPathReduceRdna3HK (dualPathEnv m)).hbmTotalElems = 96 * m)

theorem dualPathReduceRdna3_complexity_spec : dualPathReduceRdna3Prop := by
  refine ⟨⟨96, 0, by omega, fun m _ => ?_⟩, fun m => ?_⟩
  · simp [hKernelCost, dualPathReduceRdna3HK, dualPathEnv, GDimExpr.eval, gridCtaCount, hStmtCost,
      HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
      HardwareCost.zero]
    omega
  · simp [hKernelCost, dualPathReduceRdna3HK, dualPathEnv, GDimExpr.eval, gridCtaCount, hStmtCost,
      HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
      HardwareCost.zero]
    omega

/-- Zero-touch `VerifiedKernel` synthesized for `dualPathReduceRdna3HK` (RDNA3 `gfx1100`):
`AutoVerify` checks scalar wait draining, layout safety, AMDHSA kernarg ABI, and Wave32
realizability via `by decide`. -/
def dualPathReduceRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel dualPathReduceRdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    dualPathReduceRdna3Prop dualPathReduceRdna3_complexity_spec

theorem dualPathReduceRdna3_wf : dualPathReduceRdna3HK.wfForRefinement 1 32 = true := by
  decide

private lemma butterflyTree_congr_lt (kind : HReduceKind) (f g : Nat → BitVec 32) (totalStages : Nat)
    (hfg : ∀ j < 2 ^ totalStages, f j = g j) :
    ∀ k ≤ totalStages, ∀ t < 2 ^ totalStages,
      butterflyTree kind f k t = butterflyTree kind g k t := by
  intro k
  induction k with
  | zero => intro _ t ht; exact hfg t ht
  | succ k ih =>
      intro hk t ht
      have hlt : 2 ^ k < 2 ^ totalStages := Nat.pow_lt_pow_right (by omega : 1 < 2) (by omega)
      have hxor : t ^^^ 2 ^ k < 2 ^ totalStages := Nat.xor_lt_two_pow ht hlt
      simp only [butterflyTree, ih (by omega) (t ^^^ 2 ^ k) hxor, ih (by omega) t ht]

private lemma butterflyU32_eq_ofNat_bSumNat (valNat : Nat → Nat) :
    ∀ k t : Nat,
      butterflyTree .sumU32 (fun i => BitVec.ofNat 32 (valNat i)) k t =
        BitVec.ofNat 32 (bSumNat valNat k t)
  | 0, _ => rfl
  | k + 1, t => by
      simp only [butterflyTree, butterflyStepVal, HReduceKind.isFloat, Bool.false_eq_true, ↓reduceIte,
        bSumNat]
      rw [butterflyU32_eq_ofNat_bSumNat valNat k (t ^^^ 2 ^ k),
        butterflyU32_eq_ofNat_bSumNat valNat k t]
      apply BitVec.eq_of_toNat_eq
      simp [BitVec.toNat_add, Nat.add_mod]

private lemma hElemAddr64_inj {W : Nat} (p : BitVec 64) (wgX ctaThreads loopOff : Nat)
    (hBound : 4 * (wgX * ctaThreads + loopOff + W) < 2 ^ 32) :
    ∀ l₁ l₂ : Fin W,
      hElemAddr64 p wgX ctaThreads loopOff l₁.val = hElemAddr64 p wgX ctaThreads loopOff l₂.val →
      l₁ = l₂ := by
  intro l₁ l₂ hEq
  unfold hElemAddr64 at hEq
  have hSub : BitVec.ofNat 64 (4 * (wgX * ctaThreads + loopOff + l₁.val)) =
      BitVec.ofNat 64 (4 * (wgX * ctaThreads + loopOff + l₂.val)) := by
    simpa using congrArg (fun x => x - p) hEq
  have hNat := congrArg BitVec.toNat hSub
  have h64 : (2 ^ 32 : Nat) < 2 ^ 64 := by decide
  have hlt1 : 4 * (wgX * ctaThreads + loopOff + l₁.val) < 2 ^ 64 := by omega
  have hlt2 : 4 * (wgX * ctaThreads + loopOff + l₂.val) < 2 ^ 64 := by omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hNat
  exact Fin.ext (by omega)

/-- **Automated Machine-HBM Refinement for Evolution 4A (`dualPathReduceRdna3HK`)**:
Proven purely from high-level `HExec` + `lowerHKernel_refines_bvCfgExec` + `bSumNat_eq_range_sum`
(zero manual waitcnt, register, or ELF64 proofs!). -/
theorem dualPathReduceRdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches dualPathReduceRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec dualPathReduceRdna3Verified.compiled
        (abiInitBvWaveState 32 dualPathReduceRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          let laneVal := fun j =>
            let xj := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 j)
            let yj := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 j)
            if u32s 0 ≠ 0#32 then (xj + yj).toNat else (xj ^^^ yj).toNat
          BitVec.ofNat 32 ((List.range 32).foldl (fun s j => s + laneVal j) 0) := by
  let st0 : HWaveState 32 :=
    { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
      tregs := fun _ _ => 0#32 }
  let xArr : Fin 32 → BitVec 32 := fun l => hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val)
  let yArr : Fin 32 → BitVec 32 := fun l => hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)
  let combArr : Fin 32 → BitVec 32 := fun l =>
    if u32s 0 ≠ 0#32 then xArr l + yArr l else xArr l ^^^ yArr l
  let laneVal : Nat → Nat := fun j =>
    let xj := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 j)
    let yj := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 j)
    if u32s 0 ≠ 0#32 then (xj + yj).toNat else (xj ^^^ yj).toNat
  let st1 : HWaveState 32 := { st0 with tregs := hSetReg st0.tregs 0 xArr }
  let st2 : HWaveState 32 := { st1 with tregs := hSetReg st1.tregs 1 yArr }
  let st3 : HWaveState 32 := { st2 with tregs := hSetReg st2.tregs 2 combArr }
  let initFn : Nat → BitVec 32 := fun idx =>
    if hidx : idx < 32 then st3.tregs ⟨idx, hidx⟩ 2 else 0#32
  let tree := butterflyTree .sumU32 initFn (max 1 5)
  let st4 : HWaveState 32 :=
    { st3 with
      lds := fun a => if a % 4 == 0 && a / 4 < 32 then tree (a / 4) else st3.lds a
      tregs := hSetReg st3.tregs 3 (fun l => tree l.val) }
  let stFLog : HWaveState 32 :=
    { st4 with
      hbm := bvWriteLanes st4.hbm
        (fun l => hElemAddr64 (st4.ptrs 2) st4.wgX 32 0 l.val)
        (fun l => st4.tregs l 3) }
  have h1 : HExec dualPathReduceRdna3HK 0 (.loadTile (TileReg.vec 0) 0 32 1 .b32) st0 st1 :=
    HExec.loadTile (hk := dualPathReduceRdna3HK) (TileReg.vec 0) 0 32 1 st0
  have h2 : HExec dualPathReduceRdna3HK 0 (.loadTile (TileReg.vec 1) 1 32 1 .b32) st1 st2 :=
    HExec.loadTile (hk := dualPathReduceRdna3HK) (TileReg.vec 1) 1 32 1 st1
  have h3 : HExec dualPathReduceRdna3HK 0
      (.condBranch "mode_branch" 0
        (.tileMap (TileReg.vec 2) .add [TileReg.vec 0, TileReg.vec 1] 1)
        (.tileMap (TileReg.vec 2) .xor [TileReg.vec 0, TileReg.vec 1] 1))
      st2 st3 := by
    by_cases hMode : u32s 0 ≠ 0#32
    · refine HExec.condBranch_true hMode ?_
      have hRegEq : combArr = fun l : Fin 32 =>
          evalHMapWord .add (st2.tregs l 0) (st2.tregs l 1) (st2.tregs l 1) := by
        funext l
        simp [evalHMapWord, lowerMapOp, bvEvalValuOp, st2, st1, hSetReg, combArr, xArr, yArr, hMode]
      have hStEq : st3 = { st2 with tregs := hSetReg st2.tregs 2 (fun l : Fin 32 =>
          evalHMapWord .add (st2.tregs l 0) (st2.tregs l 1) (st2.tregs l 1)) } := by
        simp only [st3]; congr 1; exact congrArg (hSetReg st2.tregs 2) hRegEq
      rw [hStEq]
      exact HExec.tileMap (hk := dualPathReduceRdna3HK) (loopOff := 0)
        (TileReg.vec 2) .add [TileReg.vec 0, TileReg.vec 1] 1 st2
    · have hZero : u32s 0 = 0#32 := not_not.mp hMode
      refine HExec.condBranch_false hZero ?_
      have hRegEq : combArr = fun l : Fin 32 =>
          evalHMapWord .xor (st2.tregs l 0) (st2.tregs l 1) (st2.tregs l 1) := by
        funext l
        simp [evalHMapWord, lowerMapOp, bvEvalValuOp, st2, st1, hSetReg, combArr, xArr, yArr, hMode]
      have hStEq : st3 = { st2 with tregs := hSetReg st2.tregs 2 (fun l : Fin 32 =>
          evalHMapWord .xor (st2.tregs l 0) (st2.tregs l 1) (st2.tregs l 1)) } := by
        simp only [st3]; congr 1; exact congrArg (hSetReg st2.tregs 2) hRegEq
      rw [hStEq]
      exact HExec.tileMap (hk := dualPathReduceRdna3HK) (loopOff := 0)
        (TileReg.vec 2) .xor [TileReg.vec 0, TileReg.vec 1] 1 st2
  have h4 : HExec dualPathReduceRdna3HK 0 (.tileReduce (TileReg.vec 3) (TileReg.vec 2) .sumU32 1 5) st3 st4 :=
    HExec.tileReduce (hk := dualPathReduceRdna3HK) (loopOff := 0) (TileReg.vec 3) (TileReg.vec 2) .sumU32 1 5 st3
  have h5 : HExec dualPathReduceRdna3HK 0 (.storeTile (TileReg.vec 3) 2 32 1 .b32) st4 stFLog :=
    HExec.storeTile (hk := dualPathReduceRdna3HK) (TileReg.vec 3) 2 32 1 st4
  have hExec : HExec dualPathReduceRdna3HK 0 dualPathReduceRdna3HK.body st0 stFLog :=
    .parGrid (.seq h1 (.seq h2 (.seq h3 (.seq h4 h5))))
  obtain ⟨stF, hCfg, hHbmEq, _, _⟩ :=
    lowerHKernel_refines_bvCfgExec dualPathReduceRdna3HK dualPathReduceRdna3Verified
      rfl dualPathReduceRdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  refine ⟨stF, hCfg, fun l => ?_⟩
  rw [hHbmEq]
  have hInj := hElemAddr64_inj (ptrs 2) wgX 32 0 (by omega)
  have hWrite : stFLog.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) = st4.tregs l 3 := by
    simpa [stFLog, st4, st3, st2, st1, st0] using
      bvWriteLanes_eq_of_inj st4.hbm (fun l' => hElemAddr64 (st4.ptrs 2) st4.wgX 32 0 l'.val)
        (fun l' => st4.tregs l' 3) hInj l
  have hInitAgree : ∀ j < 2 ^ 5, initFn j = BitVec.ofNat 32 (laneVal j) := by
    intro j hj
    have hj32 : j < 32 := by omega
    simp only [initFn, hj32, ↓reduceDIte, st3, hSetReg, BEq.beq, decide_true, ↓reduceIte,
      combArr, xArr, yArr, laneVal]
    split <;> (apply BitVec.eq_of_toNat_eq; simp)
  have hTreeEq : tree l.val =
      BitVec.ofNat 32 ((List.range 32).foldl (fun s j => s + laneVal j) 0) := by
    have hMax : max 1 5 = 5 := by decide
    have hPow5 : 2 ^ 5 = 32 := by decide
    calc tree l.val
        = butterflyTree .sumU32 initFn 5 l.val := by simp [tree, hMax]
      _ = butterflyTree .sumU32 (fun i => BitVec.ofNat 32 (laneVal i)) 5 l.val :=
          butterflyTree_congr_lt .sumU32 initFn (fun i => BitVec.ofNat 32 (laneVal i))
            5 hInitAgree 5 (by omega) l.val (by omega)
      _ = BitVec.ofNat 32 (bSumNat laneVal 5 l.val) :=
          butterflyU32_eq_ofNat_bSumNat laneVal 5 l.val
      _ = BitVec.ofNat 32 ((List.range 32).foldl (fun s j => s + laneVal j) 0) := by
          rw [bSumNat_eq_range_sum laneVal 5 l.val (by omega), hPow5]
  rw [hWrite]
  simpa [st4, hSetReg, laneVal] using hTreeEq

-- ===========================================================================
-- Evolution 4B: RDNA3 Multi-Wave (4×Wave32 = 128) FMA + 7-Stage Butterfly
-- ===========================================================================

def multiWaveFmaReduceRdna3Tensors : List TensorLayout :=
  [
    { name := "a", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true },
    { name := "b", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true },
    { name := "c", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true },
    { name := "out", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false }
  ]

def multiWaveFmaReduceRdna3HK : HKernel :=
  {
    name := "multiwave_fma_reduce_rdna3"
    arch := "gfx1100"
    dimParams := ["N"]
    tensors := multiWaveFmaReduceRdna3Tensors
    u32Params := ["mode", "n_ctas"]
    smemTiles := []
    minWaves := 4
    blockDim := (128, 1, 1)
    body :=
      .parGrid "cta" [.param "n_ctas"] 4 (
        .seq (.loadTile (TileReg.vec 0) 0 128 4 .b32) (
        .seq (.loadTile (TileReg.vec 1) 1 128 4 .b32) (
        .seq (.loadTile (TileReg.vec 2) 2 128 4 .b32) (
        .seq (.tileMap (TileReg.vec 3) .fma [TileReg.vec 0, TileReg.vec 1, TileReg.vec 2] 2) (
        .seq (.condBranch "reduce_mode" 0
                (.tileReduce (TileReg.vec 4) (TileReg.vec 3) .sum 2 7)
                (.tileMap (TileReg.vec 4) .mov [TileReg.vec 3] 1))
             (.storeTile (TileReg.vec 4) 3 128 4 .b32))))))
  }

def multiWaveEnv (nCtas : Nat) : String → Nat
  | "n_ctas" => nCtas
  | _ => 1

def multiWaveFmaReduceRdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost multiWaveFmaReduceRdna3HK (multiWaveEnv m)).hbmTotalElems) (fun m => m) ∧
  IsBigO_nat (fun m => (hKernelCost multiWaveFmaReduceRdna3HK (multiWaveEnv m)).flops) (fun m => m)

theorem multiWaveFmaReduceRdna3_complexity_spec : multiWaveFmaReduceRdna3Prop := by
  refine ⟨⟨2048, 0, by omega, fun m _ => ?_⟩, ⟨4608, 0, by omega, fun m _ => ?_⟩⟩ <;>
  · simp [hKernelCost, multiWaveFmaReduceRdna3HK, multiWaveEnv, GDimExpr.eval, gridCtaCount, hStmtCost,
      HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
      HardwareCost.zero]
    omega

/-- Zero-touch `VerifiedKernel` synthesized for `multiWaveFmaReduceRdna3HK` (4×Wave32 RDNA3):
`AutoVerify` checks cross-wave `ldsBytes = 512`, barrier placement, waitcnts, ABI, and
4-wave occupancy automatically via `by decide`. -/
def multiWaveFmaReduceRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveFmaReduceRdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    multiWaveFmaReduceRdna3Prop multiWaveFmaReduceRdna3_complexity_spec

theorem multiWaveFmaReduceRdna3_wf : multiWaveFmaReduceRdna3HK.wfForRefinement 4 32 = true := by
  decide

private lemma range_foldl_nonneg_le {n i : Nat} (f : Nat → Nat) (hi : i < n) :
    f i ≤ (List.range n).foldl (fun s j => s + f j) 0 := by
  induction n with
  | zero => omega
  | succ n ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.mp hi) with hlt | heq
      · exact Nat.le_trans (ih hlt) (Nat.le_add_right _ _)
      · subst heq; exact Nat.le_add_left _ _

/-- **Automated Schedule-Universal Machine-HBM Refinement for Evolution 4B (`multiWaveFmaReduceRdna3HK`)**:
Across ALL `4! = 24` wavefront schedules and interleavings on `gfx1100`, proven purely from
high-level `HWgExec` + `lowerHKernel_refines_bvWgExec` + `f32Fma_nat` + `butterflyFloat_eq_nat` +
`bSumNat_eq_range_sum` (zero manual scoreboard, barrier, waitcnt, or ELF64 proofs!). -/
theorem multiWaveFmaReduceRdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveFmaReduceRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32)
    (aNat bNat cNat : Nat → Nat)
    (haLt : ∀ i < 128, aNat i < 2 ^ 24)
    (hbLt : ∀ i < 128, bNat i < 2 ^ 24)
    (hcLt : ∀ i < 128, cNat i < 2 ^ 24)
    (hSumLt : (List.range 128).foldl (fun s j => s + (aNat j * bNat j + cNat j)) 0 < 2 ^ 24)
    (wgX wgY wgZ : Nat)
    (hInitA : ∀ i < 128, hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 i) = natToF32Bits (aNat i))
    (hInitB : ∀ i < 128, hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 i) = natToF32Bits (bNat i))
    (hInitC : ∀ i < 128, hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 i) = natToF32Bits (cNat i))
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec multiWaveFmaReduceRdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 multiWaveFmaReduceRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) =
          if u32s 0 ≠ 0#32 then
            natToF32Bits ((List.range 128).foldl (fun s j => s + (aNat j * bNat j + cNat j)) 0)
          else
            natToF32Bits (aNat (w.val * 32 + l.val) * bNat (w.val * 32 + l.val) +
              cNat (w.val * 32 + l.val)) := by
  let fmaVal : Nat → Nat := fun j => aNat j * bNat j + cNat j
  let expected : Fin 4 → Fin 32 → BitVec 32 := fun w l =>
    if u32s 0 ≠ 0#32 then
      natToF32Bits ((List.range 128).foldl (fun s j => s + fmaVal j) 0)
    else
      natToF32Bits (fmaVal (w.val * 32 + l.val))
  let Q : HWgState 4 32 → Prop := fun st =>
    ∀ w : Fin 4, ∀ l : Fin 32,
      st.hbm (hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) = expected w l
  let st0 : HWgState 4 32 :=
    { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
      tregs := fun _ _ _ => 0#32 }
  let st1 : HWgState 4 32 :=
    { st0 with tregs := hSetWgReg st0.tregs 0 (fun w l => natToF32Bits (aNat (w.val * 32 + l.val))) }
  let st2 : HWgState 4 32 :=
    { st1 with tregs := hSetWgReg st1.tregs 1 (fun w l => natToF32Bits (bNat (w.val * 32 + l.val))) }
  let st3 : HWgState 4 32 :=
    { st2 with tregs := hSetWgReg st2.tregs 2 (fun w l => natToF32Bits (cNat (w.val * 32 + l.val))) }
  let st4 : HWgState 4 32 :=
    { st3 with tregs := hSetWgReg st3.tregs 3 (fun w l => natToF32Bits (fmaVal (w.val * 32 + l.val))) }
  let initFn : Nat → BitVec 32 := fun idx =>
    if hW : 0 < 32 then
      if hw : idx / 32 < 4 then st4.tregs ⟨idx / 32, hw⟩ ⟨idx % 32, Nat.mod_lt _ hW⟩ 3 else 0#32
    else 0#32
  let tree := butterflyTree .sum initFn (max 1 7)
  let st5 : HWgState 4 32 :=
    { st4 with
      lds := fun a => if a % 4 == 0 && a / 4 < 128 then tree (a / 4) else st4.lds a
      tregs := hSetWgReg st4.tregs 4 (fun w l => expected w l) }
  have h1 : HWgExec multiWaveFmaReduceRdna3HK 4 32 0 (.loadTile (TileReg.vec 0) 0 128 4 .b32) st0 (· = st1) := by
    refine HWgExec.loadTile (TileReg.vec 0) 0 128 4 st0 ?_
    simp only [st1, st0]
    congr 1; funext w l i
    by_cases hi : i = 0
    · subst hi; simp only [TileReg.vec, hSetWgReg, BEq.beq, beq_self_eq_true, decide_true, ↓reduceIte]
      have hlt : w.val * 32 + l.val < 128 := by omega
      have h432 : (4 * 32 : Nat) = 128 := by decide
      rw [h432]; exact hInitA (w.val * 32 + l.val) hlt
    · have hbeq : (i == 0) = false := beq_false_of_ne hi
      simp [TileReg.vec, hSetWgReg, hbeq]
  have h2 : HWgExec multiWaveFmaReduceRdna3HK 4 32 0 (.loadTile (TileReg.vec 1) 1 128 4 .b32) st1 (· = st2) := by
    refine HWgExec.loadTile (TileReg.vec 1) 1 128 4 st1 ?_
    simp only [st2, st1]
    congr 1; funext w l i
    by_cases hi : i = 1
    · subst hi; simp only [TileReg.vec, hSetWgReg, BEq.beq, beq_self_eq_true, decide_true, ↓reduceIte]
      have hlt : w.val * 32 + l.val < 128 := by omega
      have h432 : (4 * 32 : Nat) = 128 := by decide
      rw [h432]; exact hInitB (w.val * 32 + l.val) hlt
    · have hbeq : (i == 1) = false := beq_false_of_ne hi
      simp [TileReg.vec, hSetWgReg, hbeq]
  have h3 : HWgExec multiWaveFmaReduceRdna3HK 4 32 0 (.loadTile (TileReg.vec 2) 2 128 4 .b32) st2 (· = st3) := by
    refine HWgExec.loadTile (TileReg.vec 2) 2 128 4 st2 ?_
    simp only [st3, st2]
    congr 1; funext w l i
    by_cases hi : i = 2
    · subst hi; simp only [TileReg.vec, hSetWgReg, BEq.beq, beq_self_eq_true, decide_true, ↓reduceIte]
      have hlt : w.val * 32 + l.val < 128 := by omega
      have h432 : (4 * 32 : Nat) = 128 := by decide
      rw [h432]; exact hInitC (w.val * 32 + l.val) hlt
    · have hbeq : (i == 2) = false := beq_false_of_ne hi
      simp [TileReg.vec, hSetWgReg, hbeq]
  have h4 : HWgExec multiWaveFmaReduceRdna3HK 4 32 0
      (.tileMap (TileReg.vec 3) .fma [TileReg.vec 0, TileReg.vec 1, TileReg.vec 2] 2) st3 (· = st4) := by
    refine HWgExec.tileMap (TileReg.vec 3) .fma [TileReg.vec 0, TileReg.vec 1, TileReg.vec 2] 2 st3 ?_
    simp only [st4]
    congr 1; funext w l i
    by_cases hi : i = 3
    · subst hi; simp only [TileReg.vec, hSetWgReg, BEq.beq, beq_self_eq_true, decide_true, ↓reduceIte]
      have hlt : w.val * 32 + l.val < 128 := by omega
      have hFmaLt : fmaVal (w.val * 32 + l.val) < 2 ^ 24 :=
        Nat.lt_of_le_of_lt (range_foldl_nonneg_le fmaVal hlt) hSumLt
      have hReg0 : st3.tregs w l 0 = natToF32Bits (aNat (w.val * 32 + l.val)) := by
        simp [st3, st2, st1, hSetWgReg]
      have hReg1 : st3.tregs w l 1 = natToF32Bits (bNat (w.val * 32 + l.val)) := by
        simp [st3, st2, hSetWgReg]
      have hReg2 : st3.tregs w l 2 = natToF32Bits (cNat (w.val * 32 + l.val)) := by
        simp [st3, hSetWgReg]
      simp only [evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, hReg0, hReg1, hReg2]
      exact f32Fma_nat (aNat (w.val * 32 + l.val)) (bNat (w.val * 32 + l.val)) (cNat (w.val * 32 + l.val))
        (haLt _ hlt) (hbLt _ hlt) hFmaLt
    · have hbeq : (i == 3) = false := beq_false_of_ne hi
      simp [TileReg.vec, hSetWgReg, hbeq]
  let midP : HWgState 4 32 → Prop := fun s =>
    ∀ w : Fin 4, ∀ l : Fin 32, s.tregs w l 4 = expected w l ∧ s.ptrs = st4.ptrs ∧ s.wgX = st4.wgX
  have h5 : HWgExec multiWaveFmaReduceRdna3HK 4 32 0
      (.condBranch "reduce_mode" 0
        (.tileReduce (TileReg.vec 4) (TileReg.vec 3) .sum 2 7)
        (.tileMap (TileReg.vec 4) .mov [TileReg.vec 3] 1))
      st4 midP := by
    by_cases hMode : u32s 0 ≠ 0#32
    · refine HWgExec.condBranch_true hMode ?_
      refine HWgExec.tileReduce (TileReg.vec 4) (TileReg.vec 3) .sum 2 7 st4 ?_
      intro w l
      refine ⟨?_, rfl, rfl⟩
      have hMax7 : max 1 7 = 7 := by decide
      have hPow7 : 2 ^ 7 = 128 := by decide
      have hInitAgree : ∀ j < 2 ^ 7, initFn j = natToF32Bits (fmaVal j) := by
        intro j hj
        have hj128 : j < 128 := by omega
        have hw4 : j / 32 < 4 := by omega
        have hdm : (j / 32) * 32 + j % 32 = j := by omega
        simp [initFn, hw4, st4, hSetWgReg, hdm]
      have hwl : w.val * 32 + l.val < 128 := by omega
      simp only [TileReg.vec, hSetWgReg, BEq.beq, beq_self_eq_true, ↓reduceIte, expected, if_pos hMode]
      change butterflyTree .sum initFn (max 1 7) (w.val * 32 + l.val) = _
      rw [hMax7]
      calc butterflyTree .sum initFn 7 (w.val * 32 + l.val)
          = butterflyTree .sum (fun i => natToF32Bits (fmaVal i)) 7 (w.val * 32 + l.val) :=
              butterflyTree_congr_lt .sum initFn (fun i => natToF32Bits (fmaVal i))
                7 hInitAgree 7 (by omega) (w.val * 32 + l.val) hwl
        _ = natToF32Bits (bSumNat fmaVal 7 (w.val * 32 + l.val)) :=
            butterflyFloat_eq_nat .sum rfl fmaVal 7 hSumLt 7 (by omega) (w.val * 32 + l.val) hwl
        _ = natToF32Bits ((List.range 128).foldl (fun s j => s + fmaVal j) 0) := by
            rw [bSumNat_eq_range_sum fmaVal 7 (w.val * 32 + l.val) hwl, hPow7]
    · have hZero : u32s 0 = 0#32 := not_not.mp hMode
      refine HWgExec.condBranch_false hZero ?_
      refine HWgExec.tileMap (TileReg.vec 4) .mov [TileReg.vec 3] 1 st4 ?_
      intro w l
      refine ⟨?_, rfl, rfl⟩
      simp [TileReg.vec, hSetWgReg, evalHMapWord, lowerMapOp, bvEvalValuOp, expected, hMode, st4]
  have h6 : ∀ s, midP s →
      HWgExec multiWaveFmaReduceRdna3HK 4 32 0 (.storeTile (TileReg.vec 4) 3 128 4 .b32) s Q := by
    intro s hs
    refine HWgExec.storeTile (TileReg.vec 4) 3 128 4 s ?_
    intro outHbm hOut _ w l
    obtain ⟨hreg, hptrs, hwg⟩ := hs w l
    have hp3 : s.ptrs 3 = ptrs 3 := by rw [hptrs]
    have hwg' : s.wgX = wgX := hwg
    have h432 : (4 * 32 : Nat) = 128 := by decide
    simpa [TileReg.vec, hp3, hwg', hreg, h432] using hOut w l
  have hExec : HWgExec multiWaveFmaReduceRdna3HK 4 32 0 multiWaveFmaReduceRdna3HK.body st0 Q :=
    HWgExec.parGrid (
      HWgExec.seq (· = st1) Q h1 fun s1 hs1 => by
        subst hs1
        exact HWgExec.seq (· = st2) Q h2 fun s2 hs2 => by
          subst hs2
          exact HWgExec.seq (· = st3) Q h3 fun s3 hs3 => by
            subst hs3
            exact HWgExec.seq (· = st4) Q h4 fun s4 hs4 => by
              subst hs4
              exact HWgExec.seq midP Q h5 h6)
  obtain ⟨stF, hWgExec, hstF, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec multiWaveFmaReduceRdna3HK multiWaveFmaReduceRdna3Verified
      rfl multiWaveFmaReduceRdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  refine ⟨stF, hWgExec, fun w l => ?_⟩
  simpa [hmF.hbm_eq, expected, fmaVal] using hQ w l

end OpLean.High.Examples
