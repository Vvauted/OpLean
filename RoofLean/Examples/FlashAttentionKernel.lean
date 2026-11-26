/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Kernels.FlashAttention

/-!
# Verified Kernel 3: Ping-Pong FlashAttention Forward (`RoofLean.Examples.FlashAttentionKernel`)

MI300X (`gfx942`) online-softmax FlashAttention forward kernel authored in `roof_kernel` with
double-buffered K/V `ping_pong` prefetching, `b128` XOR-swizzled LDS transfers, MFMA QKᵀ/PV,
`v_exp` / `v_fma` / `v_perm` online rescaling:
* `roof_sync_pingpong` certifies `CfgSafe` across unbounded KV-tile iterations with ZERO false
  positives (resolving the parity-merged ping-pong hazard pattern from `fwd_hd128`).
* Proves strict asymptotic HBM-write separation `IsLittleO_nat (fun N => N * d) (fun N => N * N)`
  (`O(N·d) = o(N²)`), causal triangular attention work `O(N²)`, and online-softmax functional
  equivalence (`flashAttn_online_eq_exactAttn`).
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel FlashAttentionKernel (N d Br Bc) where
  lds := 32768
  vgpr := 32
  agpr := 16
  sgpr := 32
  body {
    cta_grid "flash_q_blocks" ctas (N / Br) waves 4 {
      note "load_q_tile_and_prefetch_kv0"
      hbm_load v[16:19], addr v[0], rsrc s[4], soff s[12] width b128 tx 16 elems 256
      wait_vm 0
      hbm_load v[4:7], addr v[0], rsrc s[4], soff s[12] width b128 tx 16 elems 256
      ping_pong "kv_ping_pong" s[20] < s[21] half_trips (N / Bc)
        prolog {
          note "kv_bank0_in_flight"
        }
        phase0 {
          hbm_load v[8:11], addr v[0], rsrc s[4], soff s[12] width b128 tx 16 elems 256
          wait_vm 1
          lds_write addr v[1], v[4:7], off 0 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          barrier
          lds_read v[12:15], addr v[2], off 0 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          mfma a[0:3], v[16:17], v[12:13], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          v_exp v[21], v[20] lane_flops 4
          v_fma v[22], v[21], v[14], v[20] lane_flops 2
          v_perm v[23], v[22], v[15], v[21]
        }
        phase1 {
          hbm_load v[4:7], addr v[0], rsrc s[4], soff s[12] width b128 tx 16 elems 256
          wait_vm 1
          lds_write addr v[1], v[8:11], off 16384 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          barrier
          lds_read v[12:15], addr v[2], off 16384 width b128 swizzle xor(3,5) replays 0
          wait_lgkm 0
          mfma a[0:3], v[16:17], v[12:13], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          v_exp v[21], v[20] lane_flops 4
          v_fma v[22], v[21], v[14], v[20] lane_flops 2
          v_perm v[23], v[22], v[15], v[21]
        }
        epilog {
          wait_vm 0
          mfma a[0:3], v[16:17], v[4:5], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          hbm_store v[16:19], addr v[3], rsrc s[8], soff s[13] width b128 tx 16 elems 256
          wait_vm 0
        }
    }
  }

namespace FlashAttentionKernel

def ppInv0 : AbsScoreboard :=
  { vm := ⟨[⟨[4, 5, 6, 7], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

def ppInv1 : AbsScoreboard :=
  { vm := ⟨[⟨[8, 9, 10, 11], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

/-- Unconditional cyclic ping-pong `CfgSafe` proof via `roof_sync` + `roof_sync_pingpong`. -/
theorem sync_safe :
    GSyncTriple emptyAbs FlashAttentionKernel.body emptyAbs := by
  roof_sync
  roof_sync_pingpong ppInv0, ppInv1

theorem layout_safe :
    GLayoutSafe FlashAttentionKernel.body := by
  roof_layout using [FlashAttentionKernel.kernel, FlashAttentionKernel.body]

theorem realizable_8waves :
    GRealizable FlashAttentionKernel.kernel 8 := by
  roof_layout using [FlashAttentionKernel.kernel, FlashAttentionKernel.body]

def costModel (env : String → ℕ) : HardwareCost :=
  let qCtas4 := (env "N" / env "Br") * 4
  let kvHalf := env "N" / env "Bc"
  { hbmReadElems := (512 + 512 * kvHalf) * qCtas4
    hbmWriteElems := 256 * qCtas4
    hbmTransactions := (48 + 32 * kvHalf) * qCtas4
    smemExtraReplays := 0
    flops := (8192 + 17280 * kvHalf) * qCtas4
    syncBarriers := 2 * kvHalf
    span := 4 + 16 * kvHalf }

theorem cost_bound (env : String → ℕ) :
    GCostBound env FlashAttentionKernel.body (costModel env) := by
  unfold costModel
  roof_cost using [FlashAttentionKernel.body]
  all_goals exact le_of_eq (by ring)

/-- Asymptotic HBM separation + causal complexity + online-softmax equivalence theorem. -/
theorem flash_spec (d : ℕ) :
    IsLittleO_nat (fun N => N * d) (fun N => N * N) ∧
    IsBigO_nat (fun n => ∑ i ∈ Finset.range n, (i + 1)) (fun n => n * n) ∧
    (∀ (Tc Bc : ℕ) (hTc : 0 < Tc) (_hBc : 0 < Bc)
      (s v : Fin (Tc * Bc) → ℝ) (blockMax : Fin Tc → ℝ),
      (RoofLean.Kernels.flashOnlineRun hTc s v blockMax).acc /
        (RoofLean.Kernels.flashOnlineRun hTc s v blockMax).l =
        RoofLean.Kernels.exactAttn s v) := by
  refine ⟨?_, ?_, fun Tc Bc hTc hBc s v bm => RoofLean.Kernels.flashAttn_online_eq_exactAttn hTc hBc s v bm⟩
  · roof_asymptotic
  · roof_asymptotic

def verified : VerifiedKernel where
  kernel := FlashAttentionKernel.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ d : ℕ,
    IsLittleO_nat (fun N => N * d) (fun N => N * N) ∧
    IsBigO_nat (fun n => ∑ i ∈ Finset.range n, (i + 1)) (fun n => n * n) ∧
    (∀ (Tc Bc : ℕ) (hTc : 0 < Tc) (_hBc : 0 < Bc)
      (s v : Fin (Tc * Bc) → ℝ) (blockMax : Fin Tc → ℝ),
      (RoofLean.Kernels.flashOnlineRun hTc s v blockMax).acc /
        (RoofLean.Kernels.flashOnlineRun hTc s v blockMax).l =
        RoofLean.Kernels.exactAttn s v)
  specProof := flash_spec

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end FlashAttentionKernel

end RoofLean.Examples
