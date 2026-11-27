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
# Verified RX 7900 XT (`gfx1100`) Wave32 Kernel 3: `WmmaGemmRdna3`

Full AMDHSA Wave32 (`gfx1100`, RDNA3) `16×16×16` BF16→FP32 WMMA tensor-core GEMM kernel authored
in `roof_kernel` featuring:
* 24-byte AMDHSA kernarg ABI (`A_ptr`, `B_ptr`, `D_ptr`) loaded from `s[0:1]`,
* Wave32 lane replication across lanes `0..15` and `16..31` with `global_load_b128`,
  hardware `v_wmma_f32_16x16x16_bf16`, and 8 per-element `global_store_b32` (`off 128 * ele`) +
  `s_waitcnt_vscnt null, 0` (`wait_vs 0`),
* Exact IEEE-754 BF16→FP32 multiplication/addition machine semantics (`wmmaDot16Bf16F32_nat`)
  directly proved on the compiled RDNA3 CFG (`wmmaGemm_rdna3_bv_refines_hbm`) with HBM frame
  preservation and `16`-wave/SIMD realizability (`GRealizable WmmaGemmRdna3.kernel 16`).
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang
open RoofLean.Lang.SymbolicExec.BitVec

roof_kernel WmmaGemmRdna3 (K) where
  arch := "gfx1100"
  wavefront := 32
  lds := 0
  vgpr := 32
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 24
    wg_x := 0
    wg_y := 0
    wg_z := 0
    wi_mode := 0
    block_dim := (32, 1, 1)
    kargs [
      ptr_ro "A_ptr" at 0,
      ptr_ro "B_ptr" at 8,
      ptr_rw "D_ptr" at 16
    ]
  }
  body {
    cta_grid "wmma_16x16x16_rdna3" ctas K waves 4 {
      note "fetch_abi_kernargs"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      wait_lgkm 0
      v_and v[1], 15, v[0]
      v_shl v[2], 5, v[1]
      global_load v[8:11], addr v[2], saddr s[4:5], off 0 width b128 tx 2 elems 32
      global_load v[12:15], addr v[2], saddr s[4:5], off 16 width b128 tx 2 elems 32
      global_load v[16:19], addr v[2], saddr s[6:7], off 0 width b128 tx 2 elems 32
      global_load v[20:23], addr v[2], saddr s[6:7], off 16 width b128 tx 2 elems 32
      v_and v[24], 0, v[0]
      v_and v[25], 0, v[0]
      v_and v[26], 0, v[0]
      v_and v[27], 0, v[0]
      v_and v[28], 0, v[0]
      v_and v[29], 0, v[0]
      v_and v[30], 0, v[0]
      v_and v[31], 0, v[0]
      wait_vm 0
      wmma v[24:31], v[8:15], v[16:23], v[24:31] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
      v_shr v[3], 4, v[0]
      v_shl v[4], 2, v[1]
      v_lshl_add v[5], v[3], 6, v[4]
      global_store v[24], addr v[5], saddr s[8:9], off 0 width b32 tx 1 elems 32
      global_store v[25], addr v[5], saddr s[8:9], off 128 width b32 tx 1 elems 32
      global_store v[26], addr v[5], saddr s[8:9], off 256 width b32 tx 1 elems 32
      global_store v[27], addr v[5], saddr s[8:9], off 384 width b32 tx 1 elems 32
      global_store v[28], addr v[5], saddr s[8:9], off 512 width b32 tx 1 elems 32
      global_store v[29], addr v[5], saddr s[8:9], off 640 width b32 tx 1 elems 32
      global_store v[30], addr v[5], saddr s[8:9], off 768 width b32 tx 1 elems 32
      global_store v[31], addr v[5], saddr s[8:9], off 896 width b32 tx 1 elems 32
      wait_vs 0
      wait_vm 0
    }
  }

namespace WmmaGemmRdna3

/-- Sound AMDGPU CFG scoreboard safety across `global_load b128`, `wmma`, and `global_store` + `wait_vs 0`. -/
theorem sync_safe :
    GSyncTriple emptyAbs WmmaGemmRdna3.body emptyAbs := by
  roof_sync

/-- Verified resource and alignment safety for `gfx1100` Wave32 WMMA. -/
theorem layout_safe :
    GLayoutSafe WmmaGemmRdna3.body := by
  roof_layout using [WmmaGemmRdna3.kernel, WmmaGemmRdna3.body]

/-- Verified AMDHSA 24-byte kernarg ABI layout and `(32, 1, 1)` workgroup metadata. -/
theorem abi_valid :
    GAbiValid WmmaGemmRdna3.kernel := by
  roof_layout using [WmmaGemmRdna3.kernel]

/-- Certified `16`-wave/SIMD occupancy (`vgpr := 32 ≤ 96`, `sgpr := 16 ≤ 106`, `agpr := 0`). -/
theorem realizable_16waves :
    GRealizable WmmaGemmRdna3.kernel 16 := by
  roof_layout using [WmmaGemmRdna3.kernel, WmmaGemmRdna3.body]

def costModel (env : String → Nat) : HardwareCost :=
  let nK := env "K"
  { hbmReadElems := 512 * nK
    hbmWriteElems := 1024 * nK
    hbmTransactions := 64 * nK
    smemExtraReplays := 0
    flops := 36096 * nK
    syncBarriers := 0
    span := 28 }

theorem cost_bound (env : String → Nat) :
    GCostBound env WmmaGemmRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [WmmaGemmRdna3.body]

/-- Host-side AMDHSA kernarg buffer (`A_ptr`, `B_ptr`, `D_ptr`). -/
def mkKernarg (aPtr bPtr dPtr : BitVec 64) : Nat → BitVec 32 :=
  let aP := bvSplitPtr64 aPtr
  let bP := bvSplitPtr64 bPtr
  let dP := bvSplitPtr64 dPtr
  fun kaOff =>
    if kaOff == 0 then aP.1
    else if kaOff == 4 then aP.2
    else if kaOff == 8 then bP.1
    else if kaOff == 12 then bP.2
    else if kaOff == 16 then dP.1
    else if kaOff == 20 then dP.2
    else 0#32

@[roof_simps, simp] private lemma mkKernarg_0 (a b d : BitVec 64) :
    mkKernarg a b d 0 = (bvSplitPtr64 a).1 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_4 (a b d : BitVec 64) :
    mkKernarg a b d 4 = (bvSplitPtr64 a).2 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_8 (a b d : BitVec 64) :
    mkKernarg a b d 8 = (bvSplitPtr64 b).1 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_12 (a b d : BitVec 64) :
    mkKernarg a b d 12 = (bvSplitPtr64 b).2 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_16 (a b d : BitVec 64) :
    mkKernarg a b d 16 = (bvSplitPtr64 d).1 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_20 (a b d : BitVec 64) :
    mkKernarg a b d 20 = (bvSplitPtr64 d).2 := by simp [mkKernarg]

/-- Byte address of output `D[row, col]` (`16×16` FP32 row-major matrix at `dPtr`). -/
@[inline] def dCellAddr64 (dPtr : BitVec 64) (row col : Nat) : BitVec 64 :=
  dPtr + BitVec.ofNat 64 (4 * (row * 16 + col))

/-- Output address footprint set of the `16×16` tile written by `WmmaGemmRdna3`. -/
def dTileAddrs64 (dPtr : BitVec 64) (a : BitVec 64) : Prop :=
  ∃ row col : Fin 16, a = dCellAddr64 dPtr row.val col.val

private lemma bv64_add_left_cancel {a b c : BitVec 64} (h : a + b = a + c) : b = c := by
  apply BitVec.eq_of_toNat_eq
  have ht := congrArg BitVec.toNat h
  simp only [BitVec.toNat_add] at ht
  omega

private lemma dCellAddr64_inj (dPtr : BitVec 64) {r₁ c₁ r₂ c₂ : Nat}
    (hr₁ : r₁ < 16) (hc₁ : c₁ < 16) (hr₂ : r₂ < 16) (hc₂ : c₂ < 16)
    (heq : dCellAddr64 dPtr r₁ c₁ = dCellAddr64 dPtr r₂ c₂) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  have h1 := bv64_add_left_cancel heq
  have h2 := congrArg BitVec.toNat h1
  have hb1 : 4 * (r₁ * 16 + c₁) < 2 ^ 64 := by omega
  have hb2 : 4 * (r₂ * 16 + c₂) < 2 ^ 64 := by omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hb1, Nat.mod_eq_of_lt hb2] at h2
  omega

private lemma bv32_ab_off_to64 {idx : Nat} (hidx : idx < 16) :
    ((15#32 &&& BitVec.ofNat 32 idx) <<< ((5#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (32 * idx) := by
  have hand : (15#32 &&& BitVec.ofNat 32 idx) = BitVec.ofNat 32 idx := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_and, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 32), Nat.mod_eq_of_lt (by omega : idx < 2 ^ 32),
      Nat.and_comm, show (15 : Nat) = 2 ^ 4 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega : idx < 2 ^ 4)]
  have h5 : (5#32).toNat % 32 = 5 := by decide
  rw [hand, h5]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.zeroExtend, BitVec.toNat_setWidth, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat,
    Nat.shiftLeft_eq]
  rw [Nat.mod_eq_of_lt (by omega : idx < 2 ^ 32),
    Nat.mod_eq_of_lt (by omega : idx * 2 ^ 5 < 2 ^ 32),
    Nat.mod_eq_of_lt (by omega : idx * 2 ^ 5 < 2 ^ 64),
    Nat.mod_eq_of_lt (by omega : 32 * idx < 2 ^ 64)]
  omega

private lemma bv32_d_off_to64 (l : Fin 32) :
    (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
      (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (64 * (l.val / 16) + 4 * (l.val % 16)) := by
  have hl := l.isLt
  have h4 : (4#32).toNat % 32 = 4 := by decide
  have h6 : (6#32).toNat % 32 = 6 := by decide
  have h2 : (2#32).toNat % 32 = 2 := by decide
  rw [h4, h6, h2]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.zeroExtend, BitVec.toNat_setWidth, BitVec.toNat_add, BitVec.toNat_shiftLeft,
    BitVec.toNat_ushiftRight, BitVec.toNat_and, BitVec.toNat_ofNat,
    Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
  rw [Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 32), Nat.mod_eq_of_lt (by omega : l.val < 2 ^ 32),
    Nat.and_comm, show (15 : Nat) = 2 ^ 4 - 1 by decide,
    Nat.and_two_pow_sub_one_eq_mod l.val 4]
  have hpow4 : (2 ^ 4 : Nat) = 16 := by decide
  have hpow6 : (2 ^ 6 : Nat) = 64 := by decide
  have hpow2 : (2 ^ 2 : Nat) = 4 := by decide
  rw [hpow4, hpow6, hpow2]
  have hdiv : l.val / 16 < 2 := by omega
  have hmod : l.val % 16 < 16 := Nat.mod_lt l.val (by omega)
  rw [Nat.mod_eq_of_lt (by omega : (l.val / 16) * 64 < 2 ^ 32),
    Nat.mod_eq_of_lt (by omega : (l.val % 16) * 4 < 2 ^ 32),
    Nat.mod_eq_of_lt (by omega : (l.val / 16) * 64 + (l.val % 16) * 4 < 2 ^ 32),
    Nat.mod_eq_of_lt (by omega : (l.val / 16) * 64 + (l.val % 16) * 4 < 2 ^ 64),
    Nat.mod_eq_of_lt (by omega : 64 * (l.val / 16) + 4 * (l.val % 16) < 2 ^ 64)]
  omega

private lemma storeAddr_eq_dCellAddr64 (dPtr : BitVec 64) (ele : Nat) (l : Fin 32) :
    dPtr + BitVec.ofNat 64 (128 * ele) +
      (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
        (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      dCellAddr64 dPtr (wmmaRowOf l ele) (wmmaColOf l) := by
  rw [bv32_d_off_to64 l, BitVec.add_assoc, ← BitVec.ofNat_add]
  simp only [dCellAddr64, wmmaRowOf, wmmaColOf]
  congr 2
  omega

private lemma storeAddr0_eq_dCellAddr64 (dPtr : BitVec 64) (l : Fin 32) :
    dPtr +
      (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
        (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      dCellAddr64 dPtr (wmmaRowOf l 0) (wmmaColOf l) := by
  have h := storeAddr_eq_dCellAddr64 dPtr 0 l
  rw [Nat.mul_zero] at h
  change dPtr + 0#64 + _ = _ at h
  rw [BitVec.add_zero] at h
  exact h

private lemma bv64_add3_assoc_simplify (p : BitVec 64) (a b : Nat) :
    p + BitVec.ofNat 64 a + BitVec.ofNat 64 b = p + BitVec.ofNat 64 (a + b) := by
  rw [BitVec.add_assoc, ← BitVec.ofNat_add]

private lemma bv64_add4_assoc_simplify (p off0 : BitVec 64) (a b : Nat) :
    p + off0 + BitVec.ofNat 64 a + BitVec.ofNat 64 b =
      p + BitVec.ofNat 64 (off0.toNat + a + b) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, BitVec.toNat_ofNat, Nat.add_mod_mod, Nat.mod_add_mod, Nat.add_assoc]

private lemma wmmaExtractA_of_loads
    (st0 : BvWaveState 32) (aPtr : BitVec 64) (hbmInit : BitVec 64 → BitVec 32)
    (A : Fin 16 → Fin 16 → Nat)
    (hA_mem : ∀ (r : Fin 16) (p : Fin 8),
      hbmInit (aPtr + BitVec.ofNat 64 (32 * r.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (A r ⟨2 * p.val, by omega⟩))
          (natToBf16Bits (A r ⟨2 * p.val + 1, by omega⟩)))
    (st1 st2 st3 st4 : BvWaveState 32)
    (hSt1 : st1 = st0.updVgprRange 8 4 (fun l d =>
      hbmInit (aPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt2 : st2 = st1.updVgprRange 12 4 (fun l d =>
      hbmInit (aPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt3_eq : ∀ l r, r < 16 → st3.vgprs l r = st2.vgprs l r)
    (hSt4_eq : ∀ l r, r < 16 → st4.vgprs l r = st3.vgprs l r)
    (row k : Fin 16) :
    wmmaExtractBf16 st4.vgprs row.val 8 k.val = natToBf16Bits (A row k) := by
  have hrow16 : row.val < 16 := row.isLt
  have hrow32 : row.val < 32 := by omega
  let lane : Fin 32 := ⟨row.val, hrow32⟩
  have hk16 : k.val < 16 := k.isLt
  have hr_lt16 : 8 + k.val / 2 < 16 := by omega
  unfold wmmaExtractBf16
  simp only [hrow32, ↓reduceDIte]
  rw [hSt4_eq lane (8 + k.val / 2) hr_lt16, hSt3_eq lane (8 + k.val / 2) hr_lt16]
  have hdw : st2.vgprs lane (8 + k.val / 2) =
      packBf16Pair
        (natToBf16Bits (A row ⟨2 * (k.val / 2), by omega⟩))
        (natToBf16Bits (A row ⟨2 * (k.val / 2) + 1, by omega⟩)) := by
    by_cases hk : k.val < 8
    · rw [hSt2, updVgprRange_vgprs_out _ _ (by omega : 8 + k.val / 2 < 12 ∨ 12 + 4 ≤ 8 + k.val / 2)]
      rw [hSt1, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (8 + k.val / 2) - 8 = k.val / 2 := by omega
      rw [hidx, bv32_ab_off_to64 hrow16, bv64_add3_assoc_simplify]
      exact hA_mem row ⟨k.val / 2, by omega⟩
    · rw [hSt2, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (8 + k.val / 2) - 12 = k.val / 2 - 4 := by omega
      rw [hidx, bv32_ab_off_to64 hrow16, bv64_add4_assoc_simplify]
      simp only [BitVec.toNat_ofNat]
      have h32p : 16 % 2 ^ 64 + 32 * row.val + 4 * (k.val / 2 - 4) =
          32 * row.val + 4 * (k.val / 2) := by omega
      rw [h32p]
      exact hA_mem row ⟨k.val / 2, by omega⟩
  rw [hdw]
  by_cases hpar : k.val % 2 == 0
  · have hk2 : k.val % 2 = 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2), by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Lo_packBf16Pair]
  · simp only [Bool.not_eq_true] at hpar
    have hk2 : k.val % 2 ≠ 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2) + 1, by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Hi_packBf16Pair]

private lemma wmmaExtractB_of_loads
    (st2 : BvWaveState 32) (bPtr : BitVec 64) (hbmInit : BitVec 64 → BitVec 32)
    (B : Fin 16 → Fin 16 → Nat)
    (hB_mem : ∀ (c : Fin 16) (p : Fin 8),
      hbmInit (bPtr + BitVec.ofNat 64 (32 * c.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (B ⟨2 * p.val, by omega⟩ c))
          (natToBf16Bits (B ⟨2 * p.val + 1, by omega⟩ c)))
    (st3 st4 stAcc : BvWaveState 32)
    (hSt3 : st3 = st2.updVgprRange 16 4 (fun l d =>
      hbmInit (bPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt4 : st4 = st3.updVgprRange 20 4 (fun l d =>
      hbmInit (bPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hAcc_eq : ∀ l r, r < 24 → stAcc.vgprs l r = st4.vgprs l r)
    (col k : Fin 16) :
    wmmaExtractBf16 stAcc.vgprs col.val 16 k.val = natToBf16Bits (B k col) := by
  have hcol16 : col.val < 16 := col.isLt
  have hcol32 : col.val < 32 := by omega
  let lane : Fin 32 := ⟨col.val, hcol32⟩
  have hk16 : k.val < 16 := k.isLt
  have hr_lt24 : 16 + k.val / 2 < 24 := by omega
  unfold wmmaExtractBf16
  simp only [hcol32, ↓reduceDIte]
  rw [hAcc_eq lane (16 + k.val / 2) hr_lt24]
  have hdw : st4.vgprs lane (16 + k.val / 2) =
      packBf16Pair
        (natToBf16Bits (B ⟨2 * (k.val / 2), by omega⟩ col))
        (natToBf16Bits (B ⟨2 * (k.val / 2) + 1, by omega⟩ col)) := by
    by_cases hk : k.val < 8
    · rw [hSt4, updVgprRange_vgprs_out _ _ (by omega : 16 + k.val / 2 < 20 ∨ 20 + 4 ≤ 16 + k.val / 2)]
      rw [hSt3, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (16 + k.val / 2) - 16 = k.val / 2 := by omega
      rw [hidx, bv32_ab_off_to64 hcol16, bv64_add3_assoc_simplify]
      exact hB_mem col ⟨k.val / 2, by omega⟩
    · rw [hSt4, updVgprRange_vgprs_in _ _ (by omega) (by omega)]
      have hidx : (16 + k.val / 2) - 20 = k.val / 2 - 4 := by omega
      rw [hidx, bv32_ab_off_to64 hcol16, bv64_add4_assoc_simplify]
      simp only [BitVec.toNat_ofNat]
      have h32p : 16 % 2 ^ 64 + 32 * col.val + 4 * (k.val / 2 - 4) =
          32 * col.val + 4 * (k.val / 2) := by omega
      rw [h32p]
      exact hB_mem col ⟨k.val / 2, by omega⟩
  rw [hdw]
  by_cases hpar : k.val % 2 == 0
  · have hk2 : k.val % 2 = 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2), by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Lo_packBf16Pair]
  · simp only [Bool.not_eq_true] at hpar
    have hk2 : k.val % 2 ≠ 0 := by simpa using hpar
    have hkeq : (⟨2 * (k.val / 2) + 1, by omega⟩ : Fin 16) = k := Fin.ext (by dsimp only; omega)
    rw [hkeq]
    simp [hpar, unpackBf16Hi_packBf16Pair]

private lemma wmmaCloseCell
    (st0 : BvWaveState 32) (aPtr bPtr : BitVec 64) (hbmInit : BitVec 64 → BitVec 32)
    (A B : Fin 16 → Fin 16 → Nat)
    (hA_val : ∀ r k : Fin 16, A r k < 256)
    (hB_val : ∀ k c : Fin 16, B k c < 256)
    (hAcc : ∀ r c : Fin 16, (List.finRange 16).foldl (fun s k => s + A r k * B k c) 0 < 2 ^ 24)
    (hA_mem : ∀ (r : Fin 16) (p : Fin 8),
      hbmInit (aPtr + BitVec.ofNat 64 (32 * r.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (A r ⟨2 * p.val, by omega⟩))
          (natToBf16Bits (A r ⟨2 * p.val + 1, by omega⟩)))
    (hB_mem : ∀ (c : Fin 16) (p : Fin 8),
      hbmInit (bPtr + BitVec.ofNat 64 (32 * c.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (B ⟨2 * p.val, by omega⟩ c))
          (natToBf16Bits (B ⟨2 * p.val + 1, by omega⟩ c)))
    (st1 st2 st3 st4 stAcc : BvWaveState 32)
    (hSt1 : st1 = st0.updVgprRange 8 4 (fun l d =>
      hbmInit (aPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt2 : st2 = st1.updVgprRange 12 4 (fun l d =>
      hbmInit (aPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt3 : st3 = st2.updVgprRange 16 4 (fun l d =>
      hbmInit (bPtr +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hSt4 : st4 = st3.updVgprRange 20 4 (fun l d =>
      hbmInit (bPtr + 16#64 +
        ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((5#32).toNat % 32)).zeroExtend 64 + BitVec.ofNat 64 (4 * d))))
    (hAcc_vgprs : stAcc =
      (((((((st4.updVgpr 24 fun _ => 0#32).updVgpr 25 fun _ => 0#32).updVgpr
        26 fun _ => 0#32).updVgpr 27 fun _ => 0#32).updVgpr 28 fun _ => 0#32).updVgpr
        29 fun _ => 0#32).updVgpr 30 fun _ => 0#32).updVgpr 31 fun _ => 0#32)
    (row col : Fin 16) (rowVal colVal : Nat) (hr : rowVal = row.val) (hc : colVal = col.val) :
    wmmaDot16Bf16F32
      (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs rowVal 8 k.val)
      (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs colVal 16 k.val) 0#32 =
      natToF32Bits ((List.finRange 16).foldl (fun s k => s + A row k * B k col) 0) := by
  subst hr hc
  have hzero : (0#32 : BitVec 32) = natToF32Bits 0 := by decide
  have haFun : (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs row.val 8 k.val) =
      fun k => natToBf16Bits (A row k) := by
    funext k
    exact wmmaExtractA_of_loads st0 aPtr hbmInit A hA_mem st1 st2 st4 stAcc hSt1 hSt2
      (fun l r hlt => by
        rw [hSt4, updVgprRange_vgprs_out _ _ (by omega : r < 20 ∨ 20 + 4 ≤ r)]
        rw [hSt3, updVgprRange_vgprs_out _ _ (by omega : r < 16 ∨ 16 + 4 ≤ r)])
      (fun l r hlt => by
        rw [hAcc_vgprs]
        repeat rw [updVgpr_vgprs_ne _ _ (by omega)])
      row k
  have hbFun : (fun k : Fin 16 => wmmaExtractBf16 stAcc.vgprs col.val 16 k.val) =
      fun k => natToBf16Bits (B k col) := by
    funext k
    exact wmmaExtractB_of_loads st2 bPtr hbmInit B hB_mem st3 st4 stAcc hSt3 hSt4
      (fun l r hlt => by
        rw [hAcc_vgprs]
        repeat rw [updVgpr_vgprs_ne _ _ (by omega)])
      col k
  rw [haFun, hbFun, hzero]
  simpa [Nat.zero_add] using wmmaDot16Bf16F32_nat (A row) (fun k => B k col) 0
    (hA_val row) (fun k => hB_val k col) (by simpa [Nat.zero_add] using hAcc row col)

/--
**Machine-Code-to-HBM IEEE-754 BF16→FP32 WMMA Refinement (`WmmaGemmRdna3`, `gfx1100` Wave32)**:
Directly proves that executing the compiled RDNA3 `v_wmma_f32_16x16x16_bf16` machine CFG from
AMDHSA initial state produces bit-exact IEEE-754 FP32 matrix product `D[row, col] = ∑ k, A[row, k] * B[k, col]`
across all 256 output elements (`16×16`) in `BitVec 64` HBM and preserves every other HBM word.
-/
theorem wmmaGemm_rdna3_bv_refines_hbm
    (aPtr bPtr dPtr : BitVec 64) (wgX wgY wgZ : BitVec 32)
    (A B : Fin 16 → Fin 16 → Nat)
    (hA_val : ∀ r k : Fin 16, A r k < 256)
    (hB_val : ∀ k c : Fin 16, B k c < 256)
    (hAcc : ∀ r c : Fin 16, (List.finRange 16).foldl (fun s k => s + A r k * B k c) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Fin 8),
      hbmInit (aPtr + BitVec.ofNat 64 (32 * r.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (A r ⟨2 * p.val, by omega⟩))
          (natToBf16Bits (A r ⟨2 * p.val + 1, by omega⟩)))
    (hB_mem : ∀ (c : Fin 16) (p : Fin 8),
      hbmInit (bPtr + BitVec.ofNat 64 (32 * c.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (B ⟨2 * p.val, by omega⟩ c))
          (natToBf16Bits (B ⟨2 * p.val + 1, by omega⟩ c))) :
    ∃ stF : BvWaveState 32,
      BvCfgExec WmmaGemmRdna3.compiled
        (abiInitBvWaveState 32 WmmaGemmRdna3.kernel.abi hbmInit
          (mkKernarg aPtr bPtr dPtr) wgX wgY wgZ) stF ∧
      (∀ row col : Fin 16,
        stF.hbm (dCellAddr64 dPtr row.val col.val) =
          natToF32Bits ((List.finRange 16).foldl (fun s k => s + A row k * B k col) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ dTileAddrs64 dPtr memAddr → stF.hbm memAddr = hbmInit memAddr) := by
  roof_bv_exec
  have hzeroF32 : (0#32 : BitVec 32) = natToF32Bits 0 := by decide
  have hLayerInj : ∀ (ele : Nat), ele < 8 → ∀ l₁ l₂ : Fin 32,
      dPtr + BitVec.ofNat 64 (128 * ele) +
        (BitVec.ofNat 32 l₁.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
          (15#32 &&& BitVec.ofNat 32 l₁.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      dPtr + BitVec.ofNat 64 (128 * ele) +
        (BitVec.ofNat 32 l₂.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
          (15#32 &&& BitVec.ofNat 32 l₂.val) <<< ((2#32).toNat % 32)).zeroExtend 64 →
      l₁ = l₂ := by
    intro ele hele l₁ l₂ heq
    rw [storeAddr_eq_dCellAddr64, storeAddr_eq_dCellAddr64] at heq
    have hr1 : wmmaRowOf l₁ ele < 16 := by simp [wmmaRowOf]; have := l₁.isLt; omega
    have hc1 : wmmaColOf l₁ < 16 := by simp [wmmaColOf]; omega
    have hr2 : wmmaRowOf l₂ ele < 16 := by simp [wmmaRowOf]; have := l₂.isLt; omega
    have hc2 : wmmaColOf l₂ < 16 := by simp [wmmaColOf]; omega
    obtain ⟨hrowEq, hcolEq⟩ := dCellAddr64_inj dPtr hr1 hc1 hr2 hc2 heq
    simp only [wmmaRowOf, wmmaColOf] at hrowEq hcolEq
    exact Fin.ext (by omega)
  have hLayerDisj : ∀ (ele : Nat) (row col : Fin 16), ele < 8 → ele ≠ row.val / 2 →
      ∀ l : Fin 32,
        dPtr + BitVec.ofNat 64 (128 * ele) +
          (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 ≠
        dCellAddr64 dPtr row.val col.val := by
    intro ele row col hele hne l heq
    rw [storeAddr_eq_dCellAddr64] at heq
    have hrl : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
    have hcl : wmmaColOf l < 16 := by simp [wmmaColOf]; omega
    obtain ⟨hrowEq, _⟩ := dCellAddr64_inj dPtr hrl hcl row.isLt col.isLt heq
    simp only [wmmaRowOf] at hrowEq
    have hl32 := l.isLt
    omega
  constructor
  · intro row col
    let l₀ : Fin 32 := ⟨(row.val % 2) * 16 + col.val, by have := col.isLt; omega⟩
    have hrow_eq : ∀ ele : Nat, ele = row.val / 2 → wmmaRowOf l₀ ele = row.val := by
      intro ele he; subst he; simp only [wmmaRowOf, l₀]; have := col.isLt; omega
    have hcol_eq : wmmaColOf l₀ = col.val := by
      simp only [wmmaColOf, l₀]; have := col.isLt; omega
    have hLayerInj0 : ∀ l₁ l₂ : Fin 32,
        dPtr +
          (BitVec.ofNat 32 l₁.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l₁.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
        dPtr +
          (BitVec.ofNat 32 l₂.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l₂.val) <<< ((2#32).toNat % 32)).zeroExtend 64 →
        l₁ = l₂ := by
      intro l₁ l₂ heq
      rw [storeAddr0_eq_dCellAddr64, storeAddr0_eq_dCellAddr64] at heq
      have hr1 : wmmaRowOf l₁ 0 < 16 := by simp [wmmaRowOf]; have := l₁.isLt; omega
      have hc1 : wmmaColOf l₁ < 16 := by simp [wmmaColOf]; omega
      have hr2 : wmmaRowOf l₂ 0 < 16 := by simp [wmmaRowOf]; have := l₂.isLt; omega
      have hc2 : wmmaColOf l₂ < 16 := by simp [wmmaColOf]; omega
      obtain ⟨hrowEq, hcolEq⟩ := dCellAddr64_inj dPtr hr1 hc1 hr2 hc2 heq
      simp only [wmmaRowOf, wmmaColOf] at hrowEq hcolEq
      exact Fin.ext (by omega)
    have he7 : (896#64 : BitVec 64) = BitVec.ofNat 64 (128 * 7) := by decide
    have he6 : (768#64 : BitVec 64) = BitVec.ofNat 64 (128 * 6) := by decide
    have he5 : (640#64 : BitVec 64) = BitVec.ofNat 64 (128 * 5) := by decide
    have he4 : (512#64 : BitVec 64) = BitVec.ofNat 64 (128 * 4) := by decide
    have he3 : (384#64 : BitVec 64) = BitVec.ofNat 64 (128 * 3) := by decide
    have he2 : (256#64 : BitVec 64) = BitVec.ofNat 64 (128 * 2) := by decide
    have he1 : (128#64 : BitVec 64) = BitVec.ofNat 64 (128 * 1) := by decide
    rw [he7, he6, he5, he4, he3, he2, he1]
    by_cases h7 : row.val / 2 = 7
    · have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * 7) +
          (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
        rw [storeAddr_eq_dCellAddr64, hrow_eq 7 h7.symm, hcol_eq]
      rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj 7 (by decide)) l₀]
      exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
        _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 7 h7.symm) hcol_eq
    · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 7 row col (by decide) (Ne.symm h7) l heq)]
      by_cases h6 : row.val / 2 = 6
      · have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * 6) +
            (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
              (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
          rw [storeAddr_eq_dCellAddr64, hrow_eq 6 h6.symm, hcol_eq]
        rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj 6 (by decide)) l₀]
        exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
          _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 6 h6.symm) hcol_eq
      · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 6 row col (by decide) (Ne.symm h6) l heq)]
        by_cases h5 : row.val / 2 = 5
        · have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * 5) +
              (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
                (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
            rw [storeAddr_eq_dCellAddr64, hrow_eq 5 h5.symm, hcol_eq]
          rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj 5 (by decide)) l₀]
          exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
            _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 5 h5.symm) hcol_eq
        · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 5 row col (by decide) (Ne.symm h5) l heq)]
          by_cases h4 : row.val / 2 = 4
          · have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * 4) +
                (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
                  (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
              rw [storeAddr_eq_dCellAddr64, hrow_eq 4 h4.symm, hcol_eq]
            rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj 4 (by decide)) l₀]
            exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
              _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 4 h4.symm) hcol_eq
          · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 4 row col (by decide) (Ne.symm h4) l heq)]
            by_cases h3 : row.val / 2 = 3
            · have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * 3) +
                  (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
                    (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
                rw [storeAddr_eq_dCellAddr64, hrow_eq 3 h3.symm, hcol_eq]
              rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj 3 (by decide)) l₀]
              exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
                _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 3 h3.symm) hcol_eq
            · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 3 row col (by decide) (Ne.symm h3) l heq)]
              by_cases h2 : row.val / 2 = 2
              · have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * 2) +
                    (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
                      (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
                  rw [storeAddr_eq_dCellAddr64, hrow_eq 2 h2.symm, hcol_eq]
                rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj 2 (by decide)) l₀]
                exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
                  _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 2 h2.symm) hcol_eq
              · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 2 row col (by decide) (Ne.symm h2) l heq)]
                by_cases h1 : row.val / 2 = 1
                · have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * 1) +
                      (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
                        (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
                    rw [storeAddr_eq_dCellAddr64, hrow_eq 1 h1.symm, hcol_eq]
                  rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj 1 (by decide)) l₀]
                  exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
                    _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 1 h1.symm) hcol_eq
                · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 1 row col (by decide) (Ne.symm h1) l heq)]
                  have h0 : row.val / 2 = 0 := by have := row.isLt; omega
                  have ha : dCellAddr64 dPtr row.val col.val = dPtr +
                      (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
                        (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
                    rw [storeAddr0_eq_dCellAddr64, hrow_eq 0 h0.symm, hcol_eq]
                  rw [ha, bvWriteLanes_eq_of_inj _ _ _ hLayerInj0 l₀]
                  exact wmmaCloseCell _ aPtr bPtr hbmInit A B hA_val hB_val hAcc hA_mem hB_mem
                    _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 0 h0.symm) hcol_eq
  · intro memAddr hOut
    have he7 : (896#64 : BitVec 64) = BitVec.ofNat 64 (128 * 7) := by decide
    have he6 : (768#64 : BitVec 64) = BitVec.ofNat 64 (128 * 6) := by decide
    have he5 : (640#64 : BitVec 64) = BitVec.ofNat 64 (128 * 5) := by decide
    have he4 : (512#64 : BitVec 64) = BitVec.ofNat 64 (128 * 4) := by decide
    have he3 : (384#64 : BitVec 64) = BitVec.ofNat 64 (128 * 3) := by decide
    have he2 : (256#64 : BitVec 64) = BitVec.ofNat 64 (128 * 2) := by decide
    have he1 : (128#64 : BitVec 64) = BitVec.ofNat 64 (128 * 1) := by decide
    rw [he7, he6, he5, he4, he3, he2, he1]
    have hPeel : ∀ (ele : Nat) (_hele : ele < 8) (m : BitVec 64 → BitVec 32)
        (vdata : Fin 32 → BitVec 32), m memAddr = hbmInit memAddr →
        bvWriteLanes m
          (fun l : Fin 32 => dPtr + BitVec.ofNat 64 (128 * ele) +
            (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
              (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64)
          vdata memAddr = hbmInit memAddr := by
      intro ele _hele m vdata hm
      rw [bvWriteLanes_outside _ _ _ (fun l heq => by
        have hmEq := (storeAddr_eq_dCellAddr64 dPtr ele l).symm.trans heq
        exact hOut ⟨⟨wmmaRowOf l ele, by simp [wmmaRowOf]; have := l.isLt; omega⟩,
          ⟨wmmaColOf l, by simp [wmmaColOf]; omega⟩, hmEq.symm⟩)]
      exact hm
    have hPeel0 : ∀ (m : BitVec 64 → BitVec 32) (vdata : Fin 32 → BitVec 32),
        m memAddr = hbmInit memAddr →
        bvWriteLanes m
          (fun l : Fin 32 => dPtr +
            (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
              (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64)
          vdata memAddr = hbmInit memAddr := by
      intro m vdata hm
      rw [bvWriteLanes_outside _ _ _ (fun l heq => by
        have hmEq := (storeAddr0_eq_dCellAddr64 dPtr l).symm.trans heq
        exact hOut ⟨⟨wmmaRowOf l 0, by simp [wmmaRowOf]; have := l.isLt; omega⟩,
          ⟨wmmaColOf l, by simp [wmmaColOf]; omega⟩, hmEq.symm⟩)]
      exact hm
    exact hPeel 7 (by decide) _ _ (hPeel 6 (by decide) _ _ (hPeel 5 (by decide) _ _
      (hPeel 4 (by decide) _ _ (hPeel 3 (by decide) _ _ (hPeel 2 (by decide) _ _
        (hPeel 1 (by decide) _ _ (hPeel0 _ _ rfl)))))))

/-- Proof-carrying `VerifiedKernel` record consumed by `rooflean_emit` (`gfx1100` Wave32 WMMA). -/
def verified : VerifiedKernel where
  kernel := WmmaGemmRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 16
  realizeProof := realizable_16waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := wmmaGemm_rdna3_bv_refines_hbm

/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end WmmaGemmRdna3

end RoofLean.Examples
