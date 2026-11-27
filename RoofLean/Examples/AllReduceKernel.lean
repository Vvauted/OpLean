/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Lang.CompileSemSound

/-!
# Verified Kernel 4: ABI-Complete Split-Buffer `all_reduce` (`RoofLean.Examples.AllReduceKernel`)

Full AMDHSA Wave64 kernel authored in `roof_kernel` featuring:
* Real AMDHSA kernarg ABI (`peerA`, `peerB`, `out`, `mode`, `scale`, `bias`) fetched from `s[0:1]`,
* Real 64-lane byte address arithmetic `(wg_x * 64 + tid) * 4`,
* Asymmetric conditional prefetch branches (`pred_split "peer_buffer_mode" s[10]`),
* Path-sensitive scoreboard proof (`roof_sync` + `roof_sync_split`),
* **Direct compiled machine-code to HBM refinement theorem (`allReduce_machine_refines_hbm`)** on
  `Cdna3CfgExec AllReduceKernel.compiled` for all workgroups, all 64-bit pointers, and all lanes!
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel AllReduceKernel (N) where
  lds := 4096
  vgpr := 16
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 0
    wg_z := 0
    wi_mode := 0
    block_dim := (64, 1, 1)
    kargs [
      ptr_ro "peerA" at 0,
      ptr_ro "peerB" at 8,
      ptr_rw "out" at 16,
      arg_u32 "mode" at 24,
      arg_u32 "scale" at 28,
      arg_u32 "bias" at 32
    ]
  }
  body {
    cta_grid "allreduce_grid" ctas (N / 256) waves 4 {
      note "fetch_kernargs_and_lane_addr"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      s_load_x1 s[10], s[0:1], off 24
      s_load_x1 s[11], s[0:1], off 28
      s_load_x1 s[12], s[0:1], off 32
      wait_lgkm 0
      v_lshl_add v[1], s[2], 6, v[0]
      v_shl v[2], 2, v[1]
      pred_split "peer_buffer_mode" s[10]
        then {
          global_load v[4], addr v[2], saddr s[4:5], off 0 width b32 tx 2 elems 64
          global_load v[5], addr v[2], saddr s[6:7], off 0 width b32 tx 2 elems 64
          wait_vm 1
          v_mov v[6], v[4]
          wait_vm 0
          v_add_op v[6], v[6], v[5]
        }
        else {
          global_load v[7], addr v[2], saddr s[4:5], off 0 width b32 tx 2 elems 64
          wait_vm 0
          v_mul_lo v[6], v[7], s[11]
          v_add_op v[6], s[12], v[6]
        }
      global_store v[6], addr v[2], saddr s[8:9], off 0 width b32 tx 2 elems 64
      wait_vm 0
    }
  }

namespace AllReduceKernel

/-- Path-sensitive scoreboard safety proof across kernarg loads and asymmetric prefetch branches. -/
theorem sync_safe :
    GSyncTriple emptyAbs AllReduceKernel.body emptyAbs := by
  roof_sync
  · roof_sync_split (post := emptyAbs)
  · roof_sync

theorem layout_safe :
    GLayoutSafe AllReduceKernel.body := by
  roof_layout using [AllReduceKernel.kernel, AllReduceKernel.body]

theorem abi_valid :
    GAbiValid AllReduceKernel.kernel := by
  roof_layout using [AllReduceKernel.kernel]

theorem realizable_8waves :
    GRealizable AllReduceKernel.kernel 8 := by
  roof_layout using [AllReduceKernel.kernel, AllReduceKernel.body]

def costModel (env : String → ℕ) : HardwareCost :=
  let ctas4 := (env "N" / 256) * 4
  { hbmReadElems := 128 * ctas4
    hbmWriteElems := 64 * ctas4
    hbmTransactions := 6 * ctas4
    smemExtraReplays := 0
    flops := 256 * ctas4
    syncBarriers := 0
    span := 7 }

theorem cost_bound (env : String → ℕ) :
    GCostBound env AllReduceKernel.body (costModel env) := by
  unfold costModel
  roof_cost using [AllReduceKernel.body]
  all_goals norm_num
  all_goals exact le_of_eq (by ring)

/-- Host-side ABI kernarg buffer construction matching offsets `[0, 8, 16, 24, 28, 32]`. -/
def mkKernarg (peerAPtr peerBPtr outPtr mode scale bias : ℕ) : ℕ → ℕ :=
  let a := splitPtr64 peerAPtr
  let b := splitPtr64 peerBPtr
  let o := splitPtr64 outPtr
  fun kaOff =>
    if kaOff == 0 then a.1
    else if kaOff == 4 then a.2
    else if kaOff == 8 then b.1
    else if kaOff == 12 then b.2
    else if kaOff == 16 then o.1
    else if kaOff == 20 then o.2
    else if kaOff == 24 then mode
    else if kaOff == 28 then scale
    else if kaOff == 32 then bias
    else 0

private lemma byteOff_inj (outPtr wgX : ℕ) :
    ∀ l₁ l₂ : Fin 64,
      outPtr + 4 * (wgX * 64 + l₁.val) = outPtr + 4 * (wgX * 64 + l₂.val) → l₁ = l₂ := by
  intro l₁ l₂ h
  ext
  omega

/--- Direct machine-code to HBM refinement theorem on the compiled ELF64 program `AllReduceKernel.compiled`. -/
theorem allReduce_machine_refines_hbm
    (wgX peerAPtr peerBPtr outPtr mode scale bias : ℕ) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg peerAPtr peerBPtr outPtr mode scale bias
    let st₀ := abiInitWaveState 64 AllReduceKernel.kernel.abi hbmInit ka wgX 0 0
    ∃ stF,
      Cdna3CfgExec AllReduceKernel.compiled st₀ stF ∧
      (∀ l : Fin 64,
        stF.hbm (outPtr + 4 * (wgX * 64 + l.val)) =
          if mode ≠ 0 then
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) +
              hbmInit (peerBPtr + 4 * (wgX * 64 + l.val))
          else
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) * scale + bias) ∧
      (∀ a, (∀ l : Fin 64, a ≠ outPtr + 4 * (wgX * 64 + l.val)) → stF.hbm a = hbmInit a) := by
  intro ka st₀
  let valOut : Fin 64 → ℕ := fun l =>
    if mode ≠ 0 then
      hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) +
        hbmInit (peerBPtr + 4 * (wgX * 64 + l.val))
    else
      hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) * scale + bias
  have hMain :
      ∃ stF,
        Cdna3CfgExec AllReduceKernel.compiled st₀ stF ∧
        stF.hbm = writeLanes hbmInit (fun l : Fin 64 => outPtr + 4 * (wgX * 64 + l.val)) valOut := by
    dsimp only [st₀, ka]
    roof_exec [mkKernarg] <;>
      (dsimp only [valOut]; simp [hc, Nat.mul_comm _ 4, Nat.add_comm bias])
  obtain ⟨stF, hexec, hhbm⟩ := hMain
  refine ⟨stF, hexec, ?_, ?_⟩
  · intro l
    rw [hhbm]
    exact writeLanes_eq_of_inj hbmInit (fun l : Fin 64 => outPtr + 4 * (wgX * 64 + l.val)) valOut
      (byteOff_inj outPtr wgX) l
  · intro a ha
    rw [hhbm]
    exact writeLanes_outside hbmInit (fun l : Fin 64 => outPtr + 4 * (wgX * 64 + l.val)) valOut
      (fun l h => ha l h.symm)

def verified : VerifiedKernel where
  kernel := AllReduceKernel.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ (wgX peerAPtr peerBPtr outPtr mode scale bias : ℕ) (hbmInit : ℕ → ℕ),
    let ka := mkKernarg peerAPtr peerBPtr outPtr mode scale bias
    let st₀ := abiInitWaveState 64 AllReduceKernel.kernel.abi hbmInit ka wgX 0 0
    ∃ stF,
      Cdna3CfgExec AllReduceKernel.compiled st₀ stF ∧
      (∀ l : Fin 64,
        stF.hbm (outPtr + 4 * (wgX * 64 + l.val)) =
          if mode ≠ 0 then
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) +
              hbmInit (peerBPtr + 4 * (wgX * 64 + l.val))
          else
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) * scale + bias) ∧
      (∀ a, (∀ l : Fin 64, a ≠ outPtr + 4 * (wgX * 64 + l.val)) → stF.hbm a = hbmInit a)
  specProof := allReduce_machine_refines_hbm

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end AllReduceKernel

end RoofLean.Examples
