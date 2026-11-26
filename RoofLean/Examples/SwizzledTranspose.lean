/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Kernels.Transpose

/-!
# Verified Kernel 1: 32×32 XOR-Swizzled Transpose (`RoofLean.Examples.SwizzledTranspose`)

Written in `roof_kernel`, proved with `roof_sync`, `roof_layout`, and `roof_cost`, plus
manual functional-equivalence & bank-conflict-free proofs linking to
`RoofLean.Kernels.swizzledTranspose_correct`. Generates a `VerifiedKernel` accepted by
`rooflean_emit` for ELF64 `verified.co` emission.
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang
open RoofLean.Kernels

roof_kernel SwizzledTranspose (M N) where
  lds := 4096
  vgpr := 16
  agpr := 0
  sgpr := 24
  body {
    cta_grid "transpose_32x32_tiles" ctas (M / 32) * (N / 32) waves 4 {
      note "load_coalesced_32x32_tile"
      hbm_load v[4:7], addr v[0], rsrc s[4], soff s[12] width b128 tx 32 elems 1024
      wait_vm 0
      lds_write addr v[1], v[4:7], off 0 width b128 swizzle xor(5,5) replays 0
      wait_lgkm 0
      barrier
      lds_read v[8:11], addr v[2], off 0 width b128 swizzle xor(5,5) replays 0
      wait_lgkm 0
      hbm_store v[8:11], addr v[3], rsrc s[8], soff s[13] width b128 tx 32 elems 1024
      wait_vm 0
    }
  }

namespace SwizzledTranspose

/-- Sound AMDGPU CFG scoreboard safety proved automatically by `roof_sync`. -/
theorem sync_safe :
    GSyncTriple emptyAbs SwizzledTranspose.body emptyAbs := by
  roof_sync

/-- Conflict-free LDS XOR swizzle and coalesced HBM layout safety proved via `roof_layout`. -/
theorem layout_safe :
    GLayoutSafe SwizzledTranspose.body := by
  roof_layout using [SwizzledTranspose.kernel, SwizzledTranspose.body]

/-- Zero scratch spill, register budget, 64KB LDS limit, and max occupancy (8 waves/SIMD). -/
theorem realizable_8waves :
    GRealizable SwizzledTranspose.kernel 8 := by
  roof_layout using [SwizzledTranspose.kernel, SwizzledTranspose.body]

/-- Exact hardware cost specification for `(M / 32) * (N / 32)` tiles of size 32×32 (4 waves/CTA). -/
def costModel (env : String → ℕ) : HardwareCost :=
  let nTiles := (env "M" / 32) * (env "N" / 32) * 4
  { hbmReadElems := 1024 * nTiles
    hbmWriteElems := 1024 * nTiles
    hbmTransactions := 64 * nTiles
    smemExtraReplays := 0
    flops := 0
    syncBarriers := 1
    span := 5 }

theorem cost_bound (env : String → ℕ) :
    GCostBound env SwizzledTranspose.body (costModel env) := by
  unfold costModel
  roof_cost using [SwizzledTranspose.body]

/-- Combined functional equivalence, 0-bank-conflict XOR swizzle, and exact HBM traffic theorem. -/
theorem transpose_spec (r c : Fin 32) (bm bn baseIn baseOut M N : ℕ)
    (hbm : 0 < bm) (hbn : 0 < bn)
    (hbaseIn : baseIn % 32 = 0) (hbaseOut : baseOut % 32 = 0)
    (s₀ : GpuState ℝ) :
    isConflictFree (fun lane : Fin 32 => bankOf (swizzledSmemAddr r lane)) ∧
    isConflictFree (fun lane : Fin 32 => bankOf (swizzledSmemAddr lane c)) ∧
    (∃ sFinal Wtot,
      TraceExec (swizzledTransposeOp bm bn baseIn baseOut) s₀ sFinal
        (swizzledTransposeCost bm bn) Wtot ∧
      (∀ i j, i < 32 * bm → j < 32 * bn →
        sFinal.hbm (baseOut + j * (32 * bm) + i) =
          s₀.hbm (baseIn + i * (32 * bn) + j))) ∧
    (stmtCost (SwizzledTranspose.env M N) SwizzledTranspose.body).hbmTotalElems =
      8192 * ((M / 32) * (N / 32)) := by
  refine ⟨swizzled_row_conflictFree r, swizzled_col_conflictFree c,
          swizzledTranspose_correct bm bn baseIn baseOut hbm hbn hbaseIn hbaseOut s₀, ?_⟩
  have hM : SwizzledTranspose.env M N "M" = M := rfl
  have hN : SwizzledTranspose.env M N "N" = N := rfl
  simp only [HardwareCost.hbmTotalElems, stmtCost, GDimExpr.eval, SwizzledTranspose.body,
             HardwareCost.parN, HardwareCost.seq, HardwareCost.zero, hM, hN]
  ring

/-- Proof-carrying `VerifiedKernel` certificate ready for `rooflean_emit`. -/
def verified : VerifiedKernel where
  kernel := SwizzledTranspose.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ (r c : Fin 32) (bm bn baseIn baseOut M N : ℕ),
    0 < bm → 0 < bn → baseIn % 32 = 0 → baseOut % 32 = 0 →
    ∀ (s₀ : GpuState ℝ),
    isConflictFree (fun lane : Fin 32 => bankOf (swizzledSmemAddr r lane)) ∧
    isConflictFree (fun lane : Fin 32 => bankOf (swizzledSmemAddr lane c)) ∧
    (∃ sFinal Wtot,
      TraceExec (swizzledTransposeOp bm bn baseIn baseOut) s₀ sFinal
        (swizzledTransposeCost bm bn) Wtot ∧
      (∀ i j, i < 32 * bm → j < 32 * bn →
        sFinal.hbm (baseOut + j * (32 * bm) + i) =
          s₀.hbm (baseIn + i * (32 * bn) + j))) ∧
    (stmtCost (SwizzledTranspose.env M N) SwizzledTranspose.body).hbmTotalElems =
      8192 * ((M / 32) * (N / 32))
  specProof := transpose_spec

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end SwizzledTranspose

end RoofLean.Examples
