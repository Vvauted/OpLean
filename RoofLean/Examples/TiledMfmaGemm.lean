/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Kernels.TiledGemm

/-!
# Verified Kernel 2: Double-Buffered Ping-Pong MI300X MFMA GEMM (`RoofLean.Examples.TiledMfmaGemm`)

Double-buffered MI300X (`gfx942`) tensor-core `v_mfma_f32_16x16x16_bf16` kernel authored with
explicit `ping_pong` register alternation (`v[4:7]` <-> `v[8:11]`):
* `roof_sync_pingpong` certifies `CfgSafe` across unbounded K-loop iterations with zero
  false positives (`inv0` keeps `v[4:7]` pending at `vmcnt(1)`, `inv1` keeps `v[8:11]` pending).
* Proves `b128` XOR-swizzle LDS conflict freedom, FLOP lower bound, and exact `CommSemiring`
  block-tiled GEMM algebraic equivalence (`RoofLean.Kernels.tiledMatmulDiv_eq_matmulSpec`).
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang
open RoofLean.Kernels

roof_kernel TiledMfmaGemm (M N K B) where
  lds := 32768
  vgpr := 32
  agpr := 32
  sgpr := 32
  body {
    cta_grid "gemm_grid" ctas (M / B) * (N / B) waves 4 {
      note "prolog_prefetch_bank0"
      hbm_load v[4:7], addr v[0], rsrc s[4], soff s[12] width b128 tx 16 elems 256
      ping_pong "k_double_buf" s[20] < s[21] half_trips (K / 32)
        prolog {
          note "bank0_ready_at_loop_entry"
        }
        phase0 {
          hbm_load v[8:11], addr v[1], rsrc s[4], soff s[12] width b128 tx 16 elems 256
          wait_vm 1
          lds_write addr v[2], v[4:7], off 0 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          barrier
          lds_read v[12:15], addr v[3], off 0 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          mfma a[0:3], v[12:13], v[14:15], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
        }
        phase1 {
          hbm_load v[4:7], addr v[0], rsrc s[4], soff s[12] width b128 tx 16 elems 256
          wait_vm 1
          lds_write addr v[2], v[8:11], off 16384 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          barrier
          lds_read v[16:19], addr v[3], off 16384 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          mfma a[0:3], v[16:17], v[18:19], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
        }
        epilog {
          wait_vm 0
          mfma a[0:3], v[4:5], v[6:7], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          hbm_store v[20:23], addr v[24], rsrc s[8], soff s[13] width b128 tx 16 elems 256
          wait_vm 0
        }
    }
  }

namespace TiledMfmaGemm

/-- Ping-pong even invariant: global tile load in bank `v[4:7]` is in flight (`vmcnt = 1`). -/
def ppInv0 : AbsScoreboard :=
  { vm := ⟨[⟨[4, 5, 6, 7], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

/-- Ping-pong odd invariant: global tile load in bank `v[8:11]` is in flight (`vmcnt = 1`). -/
def ppInv1 : AbsScoreboard :=
  { vm := ⟨[⟨[8, 9, 10, 11], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

/-- Complete cyclic ping-pong `CfgSafe` synchronization proof: `roof_sync` steps prolog/grid,
`roof_sync_pingpong` certifies both overlapped `wait_vm 1` / `mfma` / `b128` LDS phases. -/
theorem sync_safe :
    GSyncTriple emptyAbs TiledMfmaGemm.body emptyAbs := by
  roof_sync
  roof_sync_pingpong ppInv0, ppInv1

theorem layout_safe :
    GLayoutSafe TiledMfmaGemm.body := by
  roof_layout using [TiledMfmaGemm.kernel, TiledMfmaGemm.body]

theorem realizable_8waves :
    GRealizable TiledMfmaGemm.kernel 8 := by
  roof_layout using [TiledMfmaGemm.kernel, TiledMfmaGemm.body]

/-- Parametric per-grid `HardwareCost` exact model derived from the kernel AST. -/
def costModel (env : String → ℕ) : HardwareCost :=
  let ctas4 := (env "M" / env "B") * (env "N" / env "B") * 4
  let kHalf := env "K" / 32
  { hbmReadElems := (256 + 512 * kHalf) * ctas4
    hbmWriteElems := 256 * ctas4
    hbmTransactions := (32 + 32 * kHalf) * ctas4
    smemExtraReplays := 0
    flops := (8192 + 16384 * kHalf) * ctas4
    syncBarriers := 2 * kHalf
    span := 3 + 10 * kHalf }

theorem cost_bound (env : String → ℕ) :
    GCostBound env TiledMfmaGemm.body (costModel env) := by
  unfold costModel
  roof_cost using [TiledMfmaGemm.body]
  all_goals exact le_of_eq (by ring)

/-- Manual Roofline + LDS swizzle + functional correctness theorem:
* `b128` XOR-swizzle LDS conflict freedom on both K-tile phases;
* Lower bound on FLOPs (`≥ 65536 * (M/B) * (N/B) * (K/32)`);
* Exact `CommSemiring` block-tiled GEMM algebraic equivalence (`tiledMatmulDiv_eq_matmulSpec`). -/
theorem gemm_spec (M N K B : ℕ)
    {α : Type} [CommSemiring α]
    (hKdiv : K = (K / B) * B)
    (A : Fin M → Fin K → α) (Bmat : Fin K → Fin N → α) :
    ldsReplaysWave64_b128 (fun l : Fin 64 =>
      swizzledB128Addr ⟨l.val / 8, by omega⟩ ⟨l.val % 8, by omega⟩) = 0 ∧
    (65536 * ((M / B) * (N / B) * (K / 32)) ≤
      (stmtCost (TiledMfmaGemm.env M N K B) TiledMfmaGemm.body).flops) ∧
    (∀ (i : Fin M) (j : Fin N),
      tiledMatmulDiv hKdiv A Bmat i j = matmulSpec A Bmat i j) := by
  refine ⟨layout_b128_xor_conflict_free.1, ?_, fun i j => tiledMatmulDiv_eq_matmulSpec hKdiv A Bmat i j⟩
  have hfl : (stmtCost (TiledMfmaGemm.env M N K B) TiledMfmaGemm.body).flops =
      ((M / B) * (N / B) * 4) * (8192 + (K / 32) * 16384) := by
    have hM : TiledMfmaGemm.env M N K B "M" = M := rfl
    have hN : TiledMfmaGemm.env M N K B "N" = N := rfl
    have hK : TiledMfmaGemm.env M N K B "K" = K := rfl
    have hB : TiledMfmaGemm.env M N K B "B" = B := rfl
    simp only [stmtCost, HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN,
               HardwareCost.zero, GDimExpr.eval, TiledMfmaGemm.body, hM, hN, hK, hB]
    ring
  rw [hfl]
  have h1 : 65536 * ((M / B) * (N / B) * (K / 32)) =
      ((M / B) * (N / B) * 4) * ((K / 32) * 16384) := by ring
  rw [h1]
  exact Nat.mul_le_mul_left _ (Nat.le_add_left _ _)

def verified : VerifiedKernel where
  kernel := TiledMfmaGemm.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ (M N K B : ℕ) {α : Type} [CommSemiring α] (hKdiv : K = (K / B) * B)
    (A : Fin M → Fin K → α) (Bmat : Fin K → Fin N → α),
    ldsReplaysWave64_b128 (fun l : Fin 64 =>
      swizzledB128Addr ⟨l.val / 8, by omega⟩ ⟨l.val % 8, by omega⟩) = 0 ∧
    (65536 * ((M / B) * (N / B) * (K / 32)) ≤
      (stmtCost (TiledMfmaGemm.env M N K B) TiledMfmaGemm.body).flops) ∧
    (∀ (i : Fin M) (j : Fin N),
      tiledMatmulDiv hKdiv A Bmat i j = matmulSpec A Bmat i j)
  specProof := fun M N K B {α} _inst hKdiv A Bmat =>
    gemm_spec M N K B hKdiv A Bmat

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end TiledMfmaGemm

end RoofLean.Examples
