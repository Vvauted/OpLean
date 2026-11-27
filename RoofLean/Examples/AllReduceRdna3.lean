/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Lang.BitVecMachineSem
public import RoofLean.Lang.CompileSemSound

/-!
# Verified RX 7900 XT (`gfx1100`) Wave32 Kernel 1: `AllReduceRdna3`

Full AMDHSA Wave32 (`gfx1100`, RDNA3) dual-path vector elementwise + reduce/scale kernel authored
in `roof_kernel` featuring:
* 40-byte AMDHSA kernarg ABI (`x_ptr`, `y_ptr`, `scale_ptr`, `out_ptr`, `mode`, `n`) loaded from
  `s[0:1]` with Wave32 workgroup coordinate `s[2]` (`wg_id_x`) and lane id `v[0] ∈ 0..31`,
* RDNA3-native encodings (`global_load_b32`, `global_store_b32`, `v_add_nc_u32`, `v_mul_lo_u32`,
  `s_waitcnt_vscnt null, 0` + `s_waitcnt`),
* Direct `BitVec 32/64` machine-code refinement theorem (`allReduce_rdna3_bv_refines_hbm`) over
  `BvCfgExec AllReduceRdna3.compiled`, automated by `roof_bv_exec`, plus exact HBM frame safety
  and `16`-wave/SIMD RDNA3 realizability (`GRealizable AllReduceRdna3.kernel 16`).
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel AllReduceRdna3 (N) where
  arch := "gfx1100"
  wavefront := 32
  lds := 0
  vgpr := 8
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 0
    wg_z := 0
    wi_mode := 0
    block_dim := (32, 1, 1)
    kargs [
      ptr_ro "x_ptr" at 0,
      ptr_ro "y_ptr" at 8,
      ptr_ro "scale_ptr" at 16,
      ptr_rw "out_ptr" at 24,
      arg_u32 "mode" at 32,
      arg_u32 "n" at 36
    ]
  }
  body {
    cta_grid "all_reduce_rdna3" ctas (N / 32) waves 4 {
      note "fetch_abi_kernargs"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      s_load_x2 s[10:11], s[0:1], off 24
      s_load_x2 s[12:13], s[0:1], off 32
      wait_lgkm 0
      s_lshl s[14], s[2], 5
      v_add_op v[1], s[14], v[0]
      v_shl v[2], 2, v[1]
      pred_split "reduce_mode" s[12] then {
        global_load v[3], addr v[2], saddr s[4:5], off 0 width b32 tx 1 elems 32
        global_load v[4], addr v[2], saddr s[6:7], off 0 width b32 tx 1 elems 32
        global_load v[5], addr v[2], saddr s[8:9], off 0 width b32 tx 1 elems 32
        wait_vm 0
        v_add_op v[6], v[3], v[4]
        v_mul_lo v[6], v[6], v[5]
        global_store v[6], addr v[2], saddr s[10:11], off 0 width b32 tx 1 elems 32
        wait_vs 0
        wait_vm 0
      } else {
        global_load v[3], addr v[2], saddr s[4:5], off 0 width b32 tx 1 elems 32
        global_load v[4], addr v[2], saddr s[6:7], off 0 width b32 tx 1 elems 32
        wait_vm 0
        v_add_op v[6], v[3], v[4]
        global_store v[6], addr v[2], saddr s[10:11], off 0 width b32 tx 1 elems 32
        wait_vs 0
        wait_vm 0
      }
    }
  }

namespace AllReduceRdna3

/-- Sound AMDGPU CFG scoreboard safety across `pred_split` branches (`gfx1100` Wave32). -/
theorem sync_safe :
    GSyncTriple emptyAbs AllReduceRdna3.body emptyAbs := by
  roof_sync
  refine GSyncTriple.conseq (pre' := emptyAbs) (post' := emptyAbs)
    (by decide) ?_ (by decide)
  exact GSyncTriple.predSplit (by decide) (by roof_sync) (by roof_sync) (by decide) (by decide)

/-- Verified resource and swizzle safety for `gfx1100` Wave32. -/
theorem layout_safe :
    GLayoutSafe AllReduceRdna3.body := by
  roof_layout using [AllReduceRdna3.kernel, AllReduceRdna3.body]

/-- Verified AMDHSA 40-byte kernarg ABI layout and workgroup/wavefront legality. -/
theorem abi_valid :
    GAbiValid AllReduceRdna3.kernel := by
  roof_layout using [AllReduceRdna3.kernel]

/-- Certified `16`-wave/SIMD occupancy (`vgpr := 8 ≤ 96`, `sgpr := 16 ≤ 106`, `agpr := 0`). -/
theorem realizable_16waves :
    GRealizable AllReduceRdna3.kernel 16 := by
  roof_layout using [AllReduceRdna3.kernel, AllReduceRdna3.body]

/-- Worst-case hardware cost bound over the dual-path `pred_split`. -/
def costModel (env : String → Nat) : HardwareCost :=
  let nCtas := env "N" / 32
  { hbmReadElems := 384 * nCtas
    hbmWriteElems := 128 * nCtas
    hbmTransactions := 16 * nCtas
    smemExtraReplays := 0
    flops := 1024 * nCtas
    syncBarriers := 0
    span := 19 }

theorem cost_bound (env : String → Nat) :
    GCostBound env AllReduceRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [AllReduceRdna3.body]
  all_goals
    simp only [
      max_eq_left (by decide : 32 + (32 + (0 + (0 + (0 + (0 + 0))))) ≤
        32 + (32 + (32 + (0 + (0 + (0 + (0 + (0 + 0)))))))),
      max_eq_left (by decide : 32 ≤ 32),
      max_eq_left (by decide : 1 + (1 + (0 + (0 + (1 + (0 + 0))))) ≤
        1 + (1 + (1 + (0 + (0 + (0 + (1 + (0 + 0)))))))),
      max_eq_left (by decide : 0 ≤ 0),
      max_eq_left (by decide : 0 + (0 + (0 + (64 * 1 + (0 + (0 + 0))))) ≤
        0 + (0 + (0 + (0 + (64 * 1 + (64 * 1 + (0 + (0 + 0))))))))]
    exact le_of_eq (by ring)

/-- Host-side AMDHSA kernarg buffer (`x_ptr`, `y_ptr`, `scale_ptr`, `out_ptr`, `mode`, `n`). -/
def mkKernarg (xPtr yPtr scalePtr outPtr : BitVec 64) (mode n : BitVec 32) : Nat → BitVec 32 :=
  let xP := bvSplitPtr64 xPtr
  let yP := bvSplitPtr64 yPtr
  let sP := bvSplitPtr64 scalePtr
  let oP := bvSplitPtr64 outPtr
  fun kaOff =>
    if kaOff == 0 then xP.1
    else if kaOff == 4 then xP.2
    else if kaOff == 8 then yP.1
    else if kaOff == 12 then yP.2
    else if kaOff == 16 then sP.1
    else if kaOff == 20 then sP.2
    else if kaOff == 24 then oP.1
    else if kaOff == 28 then oP.2
    else if kaOff == 32 then mode
    else if kaOff == 36 then n
    else 0#32

@[roof_simps, simp] private lemma mkKernarg_0 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 0 = (bvSplitPtr64 xPtr).1 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_4 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 4 = (bvSplitPtr64 xPtr).2 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_8 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 8 = (bvSplitPtr64 yPtr).1 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_12 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 12 = (bvSplitPtr64 yPtr).2 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_16 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 16 = (bvSplitPtr64 sPtr).1 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_20 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 20 = (bvSplitPtr64 sPtr).2 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_24 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 24 = (bvSplitPtr64 oPtr).1 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_28 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 28 = (bvSplitPtr64 oPtr).2 := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_32 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 32 = mode := by
  simp [mkKernarg]

@[roof_simps, simp] private lemma mkKernarg_36 (xPtr yPtr sPtr oPtr : BitVec 64) (mode n : BitVec 32) :
    mkKernarg xPtr yPtr sPtr oPtr mode n 36 = n := by
  simp [mkKernarg]

/-- Byte address for lane `l : Fin 32` in workgroup `wgX` relative to 64-bit base pointer. -/
@[inline] def laneByteAddr (basePtr : BitVec 64) (wgX : Nat) (l : Fin 32) : BitVec 64 :=
  basePtr + BitVec.ofNat 64 (4 * (wgX * 32 + l.val))

private lemma laneOffset_bv32_to_64 {wgX : Nat} (hwg : wgX < 2 ^ 25) (l : Fin 32) :
    ((BitVec.ofNat 32 wgX <<< 5 + BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (4 * (wgX * 32 + l.val)) := by
  apply BitVec.eq_of_toNat_eq
  have hl : l.val < 32 := l.isLt
  have h2 : (2#32).toNat % 32 = 2 := by decide
  rw [h2]
  simp only [BitVec.zeroExtend, BitVec.toNat_setWidth, BitVec.toNat_shiftLeft, BitVec.toNat_add,
    BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega : wgX < 2 ^ 32), Nat.mod_eq_of_lt (by omega : l.val < 2 ^ 32)]
  rw [Nat.shiftLeft_eq wgX 5, Nat.mod_eq_of_lt (by omega : wgX * 2 ^ 5 < 2 ^ 32)]
  rw [Nat.mod_eq_of_lt (by omega : wgX * 2 ^ 5 + l.val < 2 ^ 32)]
  rw [Nat.shiftLeft_eq _ 2, Nat.mod_eq_of_lt (by omega : (wgX * 2 ^ 5 + l.val) * 2 ^ 2 < 2 ^ 32)]
  rw [Nat.mod_eq_of_lt (by omega : (wgX * 2 ^ 5 + l.val) * 2 ^ 2 < 2 ^ 64)]
  rw [Nat.mod_eq_of_lt (by omega : 4 * (wgX * 32 + l.val) < 2 ^ 64)]
  omega

private lemma bv64_add_left_cancel {a b c : BitVec 64} (h : a + b = a + c) : b = c := by
  apply BitVec.eq_of_toNat_eq
  have ht := congrArg BitVec.toNat h
  simp only [BitVec.toNat_add] at ht
  omega

private lemma laneByteAddr_inj (basePtr : BitVec 64) (wgX : Nat) :
    ∀ l₁ l₂ : Fin 32,
      laneByteAddr basePtr wgX l₁ = laneByteAddr basePtr wgX l₂ → l₁ = l₂ := by
  intro l₁ l₂ h
  have h1 : BitVec.ofNat 64 (4 * (wgX * 32 + l₁.val)) =
      BitVec.ofNat 64 (4 * (wgX * 32 + l₂.val)) := bv64_add_left_cancel h
  have hsplit : ∀ k : Nat, BitVec.ofNat 64 (4 * (wgX * 32 + k)) =
      BitVec.ofNat 64 (4 * (wgX * 32)) + BitVec.ofNat 64 (4 * k) := by
    intro k
    rw [← BitVec.ofNat_add]
    congr 1
    omega
  rw [hsplit l₁.val, hsplit l₂.val] at h1
  have h2 := bv64_add_left_cancel h1
  have h3 := congrArg BitVec.toNat h2
  have hl1 : 4 * l₁.val < 2 ^ 64 := by have := l₁.isLt; omega
  have hl2 : 4 * l₂.val < 2 ^ 64 := by have := l₂.isLt; omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hl1, Nat.mod_eq_of_lt hl2] at h3
  exact Fin.ext (by omega)

/--
**Machine-Code-to-HBM `BitVec 32/64` Refinement (`AllReduceRdna3`, `gfx1100` Wave32)**:
Directly proves that executing the compiled RDNA3 machine CFG (`AllReduceRdna3.compiled`) from
hardware AMDHSA initial state produces bit-exact `BitVec 32` global memory results on all 32 lanes
(for both `mode ≠ 0#32` scaled-sum and `mode = 0#32` add-only paths) and preserves every other
64-bit byte-addressed HBM word unchanged.
-/
theorem allReduce_rdna3_bv_refines_hbm
    (xPtr yPtr scalePtr outPtr : BitVec 64) (mode n : BitVec 32)
    (wgX wgY wgZ : Nat) (hwg : wgX < 2 ^ 25)
    (hbmInit : BitVec 64 → BitVec 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec AllReduceRdna3.compiled
        (abiInitBvWaveState 32 AllReduceRdna3.kernel.abi hbmInit
          (mkKernarg xPtr yPtr scalePtr outPtr mode n)
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ l : Fin 32,
        let xa := hbmInit (laneByteAddr xPtr wgX l)
        let ya := hbmInit (laneByteAddr yPtr wgX l)
        let sa := hbmInit (laneByteAddr scalePtr wgX l)
        stF.hbm (laneByteAddr outPtr wgX l) =
          if mode = 0#32 then xa + ya else (xa + ya) * sa) ∧
      (∀ memAddr : BitVec 64,
        (∀ l : Fin 32, memAddr ≠ laneByteAddr outPtr wgX l) →
        stF.hbm memAddr = hbmInit memAddr) := by
  roof_bv_exec
  all_goals
    have hv2 : ∀ l : Fin 32,
        ((BitVec.ofNat 32 wgX <<< 5 + BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
          BitVec.ofNat 64 (4 * (wgX * 32 + l.val)) :=
      fun l => laneOffset_bv32_to_64 hwg l
    have hinj : ∀ l₁ l₂ : Fin 32,
        laneByteAddr outPtr wgX l₁ = laneByteAddr outPtr wgX l₂ → l₁ = l₂ :=
      laneByteAddr_inj outPtr wgX
    constructor
    · intro l
      have hloc : outPtr + ((BitVec.ofNat 32 wgX <<< 5 + BitVec.ofNat 32 l.val) <<<
          ((2#32).toNat % 32)).zeroExtend 64 = laneByteAddr outPtr wgX l := by
        simp only [laneByteAddr, hv2]
      have houtInj : ∀ l₁ l₂ : Fin 32,
          outPtr + ((BitVec.ofNat 32 wgX <<< 5 + BitVec.ofNat 32 l₁.val) <<<
            ((2#32).toNat % 32)).zeroExtend 64 =
          outPtr + ((BitVec.ofNat 32 wgX <<< 5 + BitVec.ofNat 32 l₂.val) <<<
            ((2#32).toNat % 32)).zeroExtend 64 → l₁ = l₂ := by
        intro l₁ l₂ heq
        simp only [hv2] at heq
        exact hinj l₁ l₂ heq
      rw [← hloc, bvWriteLanes_eq_of_inj _ _ _ houtInj l]
      simp only [laneByteAddr, hv2, hc]
      simp
    · intro memAddr hne
      apply bvWriteLanes_outside
      intro l heq
      rw [hv2 l] at heq
      exact hne l heq.symm

/-- Proof-carrying `VerifiedKernel` record consumed by `rooflean_emit` (`gfx1100` Wave32). -/
def verified : VerifiedKernel where
  kernel := AllReduceRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 16
  realizeProof := realizable_16waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := allReduce_rdna3_bv_refines_hbm

/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end AllReduceRdna3

end RoofLean.Examples
