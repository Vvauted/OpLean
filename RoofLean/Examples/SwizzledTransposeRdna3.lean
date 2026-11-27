/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Lang.MachineSem
public import RoofLean.Lang.BitVecMachineSem
public import RoofLean.Lang.CompileSemSound

/-!
# Verified RX 7900 XT (`gfx1100`) Wave32 Kernel 2: `SwizzledTransposeRdna3`

Full AMDHSA Wave32 (`gfx1100`, RDNA3) 32×32 XOR-swizzled LDS matrix transpose authored in
`roof_kernel` featuring:
* 24-byte AMDHSA kernarg ABI (`in_ptr`, `out_ptr`, `M`, `N`) loaded from `s[0:1]`,
  2D workgroup coordinates `(s[2], s[3])`, and Wave32 lane index `v[0] ∈ 0..31`,
* Two 32-trip `for_range` loops separated by `s_barrier`, scalarized global address math,
  XOR-swizzled `ds_write_b32` / `ds_read_b32` (`swizzle xor(5,5) replays 0`), RDNA3 `global_load_b32`
  / `global_store_b32`, and `s_waitcnt_vscnt null, 0` (`wait_vs 0`),
* **Zero-replay 32-bank conflict freedom** (`rdna3_swizzle_conflict_free`), **coalesced Wave32 HBM**
  (`HbmCoalesced32`), **`16`-wave/SIMD realizability**, and **direct `BitVec 32/64` compiled
  machine-code to HBM refinement (`swizzledTranspose_rdna3_bv_refines_hbm`)**.
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang
open RoofLean.Lang.SymbolicExec.BitVec

roof_kernel SwizzledTransposeRdna3 (M N) where
  arch := "gfx1100"
  wavefront := 32
  lds := 4096
  vgpr := 16
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 24
    wg_x := 1
    wg_y := 1
    wg_z := 0
    wi_mode := 0
    block_dim := (32, 1, 1)
    kargs [
      ptr_ro "in_ptr" at 0,
      ptr_rw "out_ptr" at 8,
      arg_u32 "M" at 16,
      arg_u32 "N" at 20
    ]
  }
  body {
    cta_grid "transpose_32x32_rdna3" ctas (M / 32) * (N / 32) waves 4 {
      note "fetch_abi_and_tile_coords"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      wait_lgkm 0
      s_lshl s[10], s[2], 5
      s_lshl s[11], s[3], 5
      s_movk s[14], 0
      s_movk s[15], 32
      for_range "load_32x32" s[14] < s[15] trips 32 {
        s_add s[12], s[11], s[14]
        s_mul s[12], s[12], s[9]
        s_add s[12], s[12], s[10]
        v_add_op v[2], s[12], v[0]
        v_shl v[2], 2, v[2]
        global_load v[4], addr v[2], saddr s[4:5], off 0 width b32 tx 1 elems 32
        v_xor_op v[3], s[14], v[0]
        v_lshl_add v[3], s[14], 5, v[3]
        v_shl v[3], 2, v[3]
        wait_vm 0
        lds_write addr v[3], v[4], off 0 width b32 swizzle xor(5,5) replays 0
        wait_lgkm 0
      }
      barrier
      s_movk s[14], 0
      for_range "store_32x32" s[14] < s[15] trips 32 {
        v_xor_op v[3], s[14], v[0]
        v_lshl_add v[3], v[0], 5, v[3]
        v_shl v[3], 2, v[3]
        lds_read v[5], addr v[3], off 0 width b32 swizzle xor(5,5) replays 0
        s_add s[12], s[10], s[14]
        s_mul s[12], s[12], s[8]
        s_add s[12], s[12], s[11]
        v_add_op v[2], s[12], v[0]
        v_shl v[2], 2, v[2]
        wait_lgkm 0
        global_store v[5], addr v[2], saddr s[6:7], off 0 width b32 tx 1 elems 32
        wait_vs 0
        wait_vm 0
      }
    }
  }

namespace SwizzledTransposeRdna3

/-- Sound AMDGPU CFG scoreboard safety across ABI loads, both loops, barrier, and `wait_vs 0`. -/
theorem sync_safe :
    GSyncTriple emptyAbs SwizzledTransposeRdna3.body emptyAbs := by
  roof_sync
  · roof_sync_loop emptyAbs
  · roof_sync
    roof_sync_loop emptyAbs

/-- Verified resource, alignment, and zero-replay swizzle safety (`gfx1100` Wave32). -/
theorem layout_safe :
    GLayoutSafe SwizzledTransposeRdna3.body := by
  roof_layout using [SwizzledTransposeRdna3.kernel, SwizzledTransposeRdna3.body]

/-- Verified AMDHSA 24-byte kernarg ABI layout and `(32, 1, 1)` workgroup metadata. -/
theorem abi_valid :
    GAbiValid SwizzledTransposeRdna3.kernel := by
  roof_layout using [SwizzledTransposeRdna3.kernel]

/-- Certified `16`-wave/SIMD occupancy (`vgpr := 16 ≤ 96`, `sgpr := 16 ≤ 106`, `agpr := 0`). -/
theorem realizable_16waves :
    GRealizable SwizzledTransposeRdna3.kernel 16 := by
  roof_layout using [SwizzledTransposeRdna3.kernel, SwizzledTransposeRdna3.body]

def costModel (env : String → Nat) : HardwareCost :=
  let nCtas := (env "M" / 32) * (env "N" / 32)
  { hbmReadElems := 4096 * nCtas
    hbmWriteElems := 4096 * nCtas
    hbmTransactions := 256 * nCtas
    smemExtraReplays := 0
    flops := 81920 * nCtas
    syncBarriers := 1
    span := 449 }

theorem cost_bound (env : String → Nat) :
    GCostBound env SwizzledTransposeRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [SwizzledTransposeRdna3.body]

/-- Host-side AMDHSA kernarg buffer (`in_ptr`, `out_ptr`, `M`, `N`). -/
def mkKernarg (inPtr outPtr : BitVec 64) (m n : BitVec 32) : Nat → BitVec 32 :=
  let inP := bvSplitPtr64 inPtr
  let outP := bvSplitPtr64 outPtr
  fun kaOff =>
    if kaOff == 0 then inP.1
    else if kaOff == 4 then inP.2
    else if kaOff == 8 then outP.1
    else if kaOff == 12 then outP.2
    else if kaOff == 16 then m
    else if kaOff == 20 then n
    else 0#32

@[roof_simps, simp] private lemma mkKernarg_0 (i o : BitVec 64) (m n : BitVec 32) :
    mkKernarg i o m n 0 = (bvSplitPtr64 i).1 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_4 (i o : BitVec 64) (m n : BitVec 32) :
    mkKernarg i o m n 4 = (bvSplitPtr64 i).2 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_8 (i o : BitVec 64) (m n : BitVec 32) :
    mkKernarg i o m n 8 = (bvSplitPtr64 o).1 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_12 (i o : BitVec 64) (m n : BitVec 32) :
    mkKernarg i o m n 12 = (bvSplitPtr64 o).2 := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_16 (i o : BitVec 64) (m n : BitVec 32) :
    mkKernarg i o m n 16 = m := by simp [mkKernarg]
@[roof_simps, simp] private lemma mkKernarg_20 (i o : BitVec 64) (m n : BitVec 32) :
    mkKernarg i o m n 20 = n := by simp [mkKernarg]

/-- XOR-swizzled 32×32 LDS dword offset (`< 1024`). -/
@[inline] def swizzled32 (r c : Nat) : Nat :=
  r * 32 + (r ^^^ c)

/-- 64-bit byte address of `(ti*32 + r, tj*32 + c)` in `inPtr` (`N = 32 * bn`). -/
@[inline] def inCellAddr64 (inPtr : BitVec 64) (bn ti tj r c : Nat) : BitVec 64 :=
  inPtr + BitVec.ofNat 64 (4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c)))

/-- 64-bit byte address of `(tj*32 + r, ti*32 + c)` in `outPtr` (`M = 32 * bm`). -/
@[inline] def outCellAddr64 (outPtr : BitVec 64) (bm ti tj r c : Nat) : BitVec 64 :=
  outPtr + BitVec.ofNat 64 (4 * ((tj * 32 + r) * (32 * bm) + (ti * 32 + c)))

/-- Output footprint set for tile `(ti, tj)` under `BitVec 64` addressing. -/
def tileOutAddrs64 (bm : Nat) (outPtr : BitVec 64) (ti tj : Nat) (a : BitVec 64) : Prop :=
  ∃ r c : Fin 32, a = outCellAddr64 outPtr bm ti tj r.val c.val

private lemma xor_lt_32 {a b : Nat} (ha : a < 32) (hb : b < 32) : a ^^^ b < 32 :=
  Nat.xor_lt_two_pow (n := 5) ha hb

private lemma xor_cancel_right {a b c : Nat} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

private lemma xor_cancel_left {a b c : Nat} (h : c ^^^ a = c ^^^ b) : a = b := by
  rw [Nat.xor_comm c a, Nat.xor_comm c b] at h
  exact xor_cancel_right h

/-- Zero LDS bank conflicts across all 32 lanes of Wave32 for both row writes and transposed column reads. -/
theorem rdna3_swizzle_conflict_free (r c : Fin 32) :
    LdsConflictFree32 (fun lane : Fin 32 => 4 * swizzled32 r.val lane.val) ∧
    LdsConflictFree32 (fun lane : Fin 32 => 4 * swizzled32 lane.val c.val) := by
  constructor
  · have hfn : (fun lane : Fin 32 => 4 * swizzled32 r.val lane.val) =
        (fun lane : Fin 32 => 4 * RoofLean.swizzledSmemAddr r lane) := by
      funext lane; simp [swizzled32, RoofLean.swizzledSmemAddr, Nat.xor_comm]
    rw [hfn]
    exact ldsConflictFree32_swizzled_row r
  · have hfn : (fun lane : Fin 32 => 4 * swizzled32 lane.val c.val) =
        (fun lane : Fin 32 => 4 * RoofLean.swizzledSmemAddr lane c) := by
      funext lane; simp [swizzled32, RoofLean.swizzledSmemAddr, Nat.xor_comm]
    rw [hfn]
    exact ldsConflictFree32_swizzled_col c

private lemma bv32_ofNat_eq_all (a : Nat) :
    BitVec.ofNat 32 a + BitVec.ofNat 32 0 = BitVec.ofNat 32 a := by simp

private lemma bv32_add_ofNat (a b : Nat) :
    BitVec.ofNat 32 a + BitVec.ofNat 32 b = BitVec.ofNat 32 (a + b) := by
  apply BitVec.eq_of_toNat_eq
  simp [Nat.add_mod]

private lemma bv32_mul_ofNat (a b : Nat) :
    BitVec.ofNat 32 a * BitVec.ofNat 32 b = BitVec.ofNat 32 (a * b) := by
  apply BitVec.eq_of_toNat_eq
  simp [Nat.mul_mod]

private lemma bv32_shl5_ofNat (a : Nat) :
    BitVec.ofNat 32 a <<< 5 = BitVec.ofNat 32 (a * 32) := by
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq]

private lemma bv32_tile_off_to64 (rowBase rowOff stride colBase colOff : Nat)
    (hbound : 4 * ((rowBase + rowOff) * stride + colBase + colOff) < 2 ^ 32) :
    ((((BitVec.ofNat 32 rowBase + BitVec.ofNat 32 rowOff) * BitVec.ofNat 32 stride +
        BitVec.ofNat 32 colBase) + BitVec.ofNat 32 colOff) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (4 * ((rowBase + rowOff) * stride + (colBase + colOff))) := by
  rw [bv32_add_ofNat rowBase rowOff, bv32_mul_ofNat, bv32_add_ofNat, bv32_add_ofNat]
  apply BitVec.eq_of_toNat_eq
  have h2 : (2#32).toNat % 32 = 2 := by decide
  rw [h2]
  have hbytes32 : ((rowBase + rowOff) * stride + colBase + colOff) * 4 < 2 ^ 32 := by omega
  have hbytes64 : 4 * ((rowBase + rowOff) * stride + (colBase + colOff)) < 2 ^ 64 := by omega
  simp only [BitVec.zeroExtend, BitVec.toNat_setWidth, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
  rw [Nat.shiftLeft_eq _ 2]
  have hm32 : (((rowBase + rowOff) * stride + colBase + colOff) % 2 ^ 32 * 2 ^ 2) % 2 ^ 32 =
      ((rowBase + rowOff) * stride + colBase + colOff) * 4 := by
    rw [Nat.mod_eq_of_lt (by omega : (rowBase + rowOff) * stride + colBase + colOff < 2 ^ 32)]
    rw [show (2 ^ 2 : Nat) = 4 by decide, Nat.mod_eq_of_lt hbytes32]
  rw [hm32, Nat.mod_eq_of_lt (by omega : ((rowBase + rowOff) * stride + colBase + colOff) * 4 < 2 ^ 64),
    Nat.mod_eq_of_lt hbytes64]
  omega

private lemma tile_cell_lt_2p32 (rows cols rowTile colTile r c : Nat)
    (hrTile : rowTile < rows) (hcTile : colTile < cols)
    (hr : r < 32) (hc : c < 32) (hdim : rows * cols < 2 ^ 20) :
    4 * ((rowTile * 32 + r) * (32 * cols) + colTile * 32 + c) < 2 ^ 32 := by
  have h1 : rowTile * 32 + r + 1 ≤ 32 * rows := by omega
  have h2 : colTile * 32 + c < 32 * cols := by omega
  have hmul : (rowTile * 32 + r + 1) * (32 * cols) ≤ (32 * rows) * (32 * cols) :=
    Nat.mul_le_mul_right _ h1
  have hstep : (rowTile * 32 + r) * (32 * cols) + (32 * cols) =
      (rowTile * 32 + r + 1) * (32 * cols) := by ring
  have hprod : (32 * rows) * (32 * cols) = 1024 * (rows * cols) := by ring
  omega

private lemma bv32_swizzled_lds_row_eq {k : Nat} (hk : k < 32) (l : Fin 32) :
    ((BitVec.ofNat 32 k <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val)) <<<
      ((2#32).toNat % 32)).toNat = 4 * swizzled32 k l.val := by
  have hl := l.isLt
  have hxor_lt : k ^^^ l.val < 32 := xor_lt_32 hk hl
  have hxor_eq : BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val = BitVec.ofNat 32 (k ^^^ l.val) := by
    apply BitVec.eq_of_toNat_eq
    simp [BitVec.toNat_xor, BitVec.toNat_ofNat]
  have h5 : (5#32).toNat % 32 = 5 := by decide
  have h2 : (2#32).toNat % 32 = 2 := by decide
  rw [h5, h2, hxor_eq, bv32_shl5_ofNat, bv32_add_ofNat]
  simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq]
  rw [Nat.mod_eq_of_lt (by omega : k * 32 + (k ^^^ l.val) < 2 ^ 32)]
  rw [Nat.mod_eq_of_lt (by omega : (k * 32 + (k ^^^ l.val)) * 2 ^ 2 < 2 ^ 32)]
  simp only [swizzled32]
  omega

private lemma bv32_swizzled_lds_col_eq {k : Nat} (hk : k < 32) (l : Fin 32) :
    ((BitVec.ofNat 32 l.val <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val)) <<<
      ((2#32).toNat % 32)).toNat = 4 * swizzled32 l.val k := by
  have hl := l.isLt
  have hxor_lt : l.val ^^^ k < 32 := xor_lt_32 hl hk
  have hxor_eq : BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val = BitVec.ofNat 32 (l.val ^^^ k) := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_xor, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : k < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : l.val < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : (l.val ^^^ k) < 2 ^ 32), Nat.xor_comm]
  have h5 : (5#32).toNat % 32 = 5 := by decide
  have h2 : (2#32).toNat % 32 = 2 := by decide
  rw [h5, h2, hxor_eq, bv32_shl5_ofNat, bv32_add_ofNat]
  simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq]
  rw [Nat.mod_eq_of_lt (by omega : l.val * 32 + (l.val ^^^ k) < 2 ^ 32)]
  rw [Nat.mod_eq_of_lt (by omega : (l.val * 32 + (l.val ^^^ k)) * 2 ^ 2 < 2 ^ 32)]
  simp only [swizzled32]
  omega

private lemma lds_row_inj {k : Nat} (_hk : k < 32) :
    ∀ l₁ l₂ : Fin 32, 4 * swizzled32 k l₁.val = 4 * swizzled32 k l₂.val → l₁ = l₂ := by
  intro l₁ l₂ heq
  simp only [swizzled32] at heq
  have h1 : k ^^^ l₁.val = k ^^^ l₂.val := by omega
  exact Fin.ext (xor_cancel_left h1)

private lemma bv64_add_left_cancel {a b c : BitVec 64} (h : a + b = a + c) : b = c := by
  apply BitVec.eq_of_toNat_eq
  have ht := congrArg BitVec.toNat h
  simp only [BitVec.toNat_add] at ht
  omega

private lemma outCellAddr64_inj (outPtr : BitVec 64) (bm ti tj r : Nat) :
    ∀ c₁ c₂ : Fin 32,
      outCellAddr64 outPtr bm ti tj r c₁.val = outCellAddr64 outPtr bm ti tj r c₂.val → c₁ = c₂ := by
  intro c₁ c₂ heq
  have h1 := bv64_add_left_cancel heq
  have hsplit : ∀ c : Nat, BitVec.ofNat 64 (4 * ((tj * 32 + r) * (32 * bm) + (ti * 32 + c))) =
      BitVec.ofNat 64 (4 * ((tj * 32 + r) * (32 * bm) + ti * 32)) + BitVec.ofNat 64 (4 * c) := by
    intro c
    rw [← BitVec.ofNat_add]
    congr 1
    omega
  rw [hsplit c₁.val, hsplit c₂.val] at h1
  have h2 := congrArg BitVec.toNat (bv64_add_left_cancel h1)
  have hc1 : 4 * c₁.val < 2 ^ 64 := by have := c₁.isLt; omega
  have hc2 : 4 * c₂.val < 2 ^ 64 := by have := c₂.isLt; omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hc1, Nat.mod_eq_of_lt hc2] at h2
  exact Fin.ext (by omega)

/-- Loop 1 (`load_32x32`) invariant across 32 Wave32 iterations (`r = k = 0..31`). -/
structure LoadInv (bm bn : Nat) (inPtr outPtr : BitVec 64) (ti tj : Nat)
    (hbmInit : BitVec 64 → BitVec 32) (k : Nat) (st : BvWaveState 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (bvSplitPtr64 inPtr).1
  s5 : st.sgprs 5 = (bvSplitPtr64 inPtr).2
  s6 : st.sgprs 6 = (bvSplitPtr64 outPtr).1
  s7 : st.sgprs 7 = (bvSplitPtr64 outPtr).2
  s8 : st.sgprs 8 = BitVec.ofNat 32 (32 * bm)
  s9 : st.sgprs 9 = BitVec.ofNat 32 (32 * bn)
  s10 : st.sgprs 10 = BitVec.ofNat 32 (tj * 32)
  s11 : st.sgprs 11 = BitVec.ofNat 32 (ti * 32)
  s14 : st.sgprs 14 = BitVec.ofNat 32 k
  s15 : st.sgprs 15 = 32#32
  v0 : ∀ l : Fin 32, st.vgprs l 0 = BitVec.ofNat 32 l.val
  lds_rows : ∀ (r : Nat) (c : Fin 32), r < k →
    st.lds (4 * swizzled32 r c.val) = hbmInit (inCellAddr64 inPtr bn ti tj r c.val)

/-- Loop 2 (`store_32x32`) invariant across 32 Wave32 iterations writing transposed tile to HBM. -/
structure StoreInv (bm bn : Nat) (inPtr outPtr : BitVec 64) (ti tj : Nat)
    (hbmInit : BitVec 64 → BitVec 32) (ldsFrozen : Nat → BitVec 32)
    (k : Nat) (st : BvWaveState 32) : Prop where
  lds_eq : st.lds = ldsFrozen
  s6 : st.sgprs 6 = (bvSplitPtr64 outPtr).1
  s7 : st.sgprs 7 = (bvSplitPtr64 outPtr).2
  s8 : st.sgprs 8 = BitVec.ofNat 32 (32 * bm)
  s10 : st.sgprs 10 = BitVec.ofNat 32 (tj * 32)
  s11 : st.sgprs 11 = BitVec.ofNat 32 (ti * 32)
  s14 : st.sgprs 14 = BitVec.ofNat 32 k
  s15 : st.sgprs 15 = 32#32
  v0 : ∀ l : Fin 32, st.vgprs l 0 = BitVec.ofNat 32 l.val
  hbm_rows : ∀ (r : Nat) (c : Fin 32), r < k →
    st.hbm (outCellAddr64 outPtr bm ti tj r c.val) =
      hbmInit (inCellAddr64 inPtr bn ti tj c.val r)
  hbm_frame : ∀ a : BitVec 64,
    (∀ (r : Nat) (c : Fin 32), r < k → a ≠ outCellAddr64 outPtr bm ti tj r c.val) →
    st.hbm a = hbmInit a

/--
**Machine-Code-to-HBM `BitVec 32/64` Refinement (`SwizzledTransposeRdna3`, `gfx1100` Wave32)**:
Executes both 32-iteration `for_range` loops on the compiled RDNA3 CFG from AMDHSA initial state,
proving bit-exact 32×32 matrix transposition in 64-bit byte-addressed HBM, HBM frame safety outside
the target tile, zero LDS bank conflicts across all 32 lanes, and coalesced 32-lane global accesses.
-/
theorem swizzledTranspose_rdna3_bv_refines_hbm
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (wgZ : BitVec 32)
    (_hbm_pos : 0 < bm) (_hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 20)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := mkKernarg inPtr outPtr (BitVec.ofNat 32 (32 * bm)) (BitVec.ofNat 32 (32 * bn))
    let st₀ := abiInitBvWaveState 32 SwizzledTransposeRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    (∃ stF : BvWaveState 32,
      BvCfgExec SwizzledTransposeRdna3.compiled st₀ stF ∧
      (∀ r c : Fin 32,
        stF.hbm (outCellAddr64 outPtr bm ti tj r.val c.val) =
          hbmInit (inCellAddr64 inPtr bn ti tj c.val r.val)) ∧
      (∀ a : BitVec 64, ¬ tileOutAddrs64 bm outPtr ti tj a → stF.hbm a = hbmInit a)) ∧
    (∀ r : Fin 32, LdsConflictFree32 (fun c => 4 * swizzled32 r.val c.val)) ∧
    (∀ c : Fin 32, LdsConflictFree32 (fun r => 4 * swizzled32 r.val c.val)) ∧
    (∀ r : Nat, HbmCoalesced32 (fun c : Fin 32 => 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))) ∧
    (∀ c : Nat, HbmCoalesced32 (fun r : Fin 32 => 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val)))) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · roof_bv_exec
    refine roofBvWP_forRange (LoadInv bm bn inPtr outPtr ti tj hbmInit) 32 ?_ ?_ ?_
    · refine ⟨by roof_bv_simp, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by roof_bv_simp, by roof_bv_simp,
        fun _ => by roof_bv_simp, fun _ _ hr => by omega⟩
      all_goals (roof_bv_simp; first | done | rw [bv32_shl5_ofNat])
    · intro k hk stI hInv
      refine ⟨by
        rw [hInv.s14, hInv.s15, BitVec.lt_def]
        simp only [BitVec.toNat_ofNat]
        rw [Nat.mod_eq_of_lt (by omega : k < 2 ^ 32)]
        exact hk, ?_⟩
      roof_bv_exec [hInv.hbm_eq, hInv.s4, hInv.s5, hInv.s6, hInv.s7,
        hInv.s8, hInv.s9, hInv.s10, hInv.s11, hInv.s14, hInv.s15, hInv.v0]
      have hinBound : ∀ l : Fin 32,
          4 * ((ti * 32 + k) * (32 * bn) + tj * 32 + l.val) < 2 ^ 32 :=
        fun l => tile_cell_lt_2p32 bm bn ti tj k l.val hti htj hk l.isLt hdim
      have hinOff : ∀ l : Fin 32,
          ((((BitVec.ofNat 32 (ti * 32) + BitVec.ofNat 32 k) * BitVec.ofNat 32 (32 * bn) +
              BitVec.ofNat 32 (tj * 32)) + BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
            BitVec.ofNat 64 (4 * ((ti * 32 + k) * (32 * bn) + (tj * 32 + l.val))) :=
        fun l => bv32_tile_off_to64 (ti * 32) k (32 * bn) (tj * 32) l.val (hinBound l)
      have hldsOff : ∀ l : Fin 32,
          ((BitVec.ofNat 32 k <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val)) <<<
            ((2#32).toNat % 32)).toNat = 4 * swizzled32 k l.val :=
        fun l => bv32_swizzled_lds_row_eq hk l
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · roof_bv_simp [hInv.hbm_eq]
      · roof_bv_simp [hInv.s4]
      · roof_bv_simp [hInv.s5]
      · roof_bv_simp [hInv.s6]
      · roof_bv_simp [hInv.s7]
      · roof_bv_simp [hInv.s8]
      · roof_bv_simp [hInv.s9]
      · roof_bv_simp [hInv.s10]
      · roof_bv_simp [hInv.s11]
      · roof_bv_simp [hInv.s14, bv32_add_ofNat]
      · roof_bv_simp [hInv.s15]
      · intro l; roof_bv_simp [hInv.v0]
      · intro r c hrc
        roof_bv_simp
        by_cases hrk : r = k
        · subst hrk
          have hloc : ((BitVec.ofNat 32 r <<< ((5#32).toNat % 32) +
              (BitVec.ofNat 32 r ^^^ BitVec.ofNat 32 c.val)) <<< ((2#32).toNat % 32)).toNat =
              4 * swizzled32 r c.val := hldsOff c
          have hInj : ∀ l₁ l₂ : Fin 32,
              ((BitVec.ofNat 32 r <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 r ^^^ BitVec.ofNat 32 l₁.val)) <<<
                ((2#32).toNat % 32)).toNat =
              ((BitVec.ofNat 32 r <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 r ^^^ BitVec.ofNat 32 l₂.val)) <<<
                ((2#32).toNat % 32)).toNat → l₁ = l₂ := by
            intro l₁ l₂ heq
            rw [hldsOff l₁, hldsOff l₂] at heq
            exact lds_row_inj hk l₁ l₂ heq
          rw [← hloc, bvWriteLanesNat_eq_of_inj _ _ _ hInj c]
          simp only [inCellAddr64, hinOff c]
        · rw [bvWriteLanesNat_outside]
          · exact hInv.lds_rows r c (by omega)
          · intro l heq
            rw [hldsOff l] at heq
            have hlt : r < 32 := by omega
            have hl := l.isLt
            simp only [swizzled32] at heq
            have hr_div : (r * 32 + (r ^^^ c.val)) / 32 = r := by
              have : r ^^^ c.val < 32 := xor_lt_32 hlt c.isLt
              omega
            have hl_div : (k * 32 + (k ^^^ l.val)) / 32 = k := by
              have : k ^^^ l.val < 32 := xor_lt_32 hk hl
              omega
            omega
    · intro stN hLInv
      refine ⟨by rw [hLInv.s14, hLInv.s15]; decide, ?_⟩
      roof_bv_exec
      refine roofBvWP_forRange (StoreInv bm bn inPtr outPtr ti tj hbmInit stN.lds) 32 ?_ ?_ ?_
      · refine ⟨by roof_bv_simp, ?_, ?_, ?_, ?_, ?_, by roof_bv_simp, ?_, fun l => ?_,
          fun _ _ hr => by omega, fun a _ => ?_⟩
        · roof_bv_simp [hLInv.s6]
        · roof_bv_simp [hLInv.s7]
        · roof_bv_simp [hLInv.s8]
        · roof_bv_simp [hLInv.s10]
        · roof_bv_simp [hLInv.s11]
        · roof_bv_simp [hLInv.s15]
        · roof_bv_simp [hLInv.v0]
        · roof_bv_simp [hLInv.hbm_eq]
      · intro k hk stI hInv
        refine ⟨by
          rw [hInv.s14, hInv.s15, BitVec.lt_def]
          simp only [BitVec.toNat_ofNat]
          rw [Nat.mod_eq_of_lt (by omega : k < 2 ^ 32)]
          exact hk, ?_⟩
        roof_bv_exec [hInv.lds_eq, hInv.s6, hInv.s7, hInv.s8, hInv.s10, hInv.s11, hInv.s14, hInv.s15, hInv.v0]
        have houtBound : ∀ l : Fin 32,
            4 * ((tj * 32 + k) * (32 * bm) + ti * 32 + l.val) < 2 ^ 32 :=
          fun l => tile_cell_lt_2p32 bn bm tj ti k l.val htj hti hk l.isLt
            (by rw [Nat.mul_comm]; exact hdim)
        have houtOff : ∀ l : Fin 32,
            ((((BitVec.ofNat 32 (tj * 32) + BitVec.ofNat 32 k) * BitVec.ofNat 32 (32 * bm) +
                BitVec.ofNat 32 (ti * 32)) + BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
              BitVec.ofNat 64 (4 * ((tj * 32 + k) * (32 * bm) + (ti * 32 + l.val))) :=
          fun l => bv32_tile_off_to64 (tj * 32) k (32 * bm) (ti * 32) l.val (houtBound l)
        have hldsReadOff : ∀ l : Fin 32,
            ((BitVec.ofNat 32 l.val <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val)) <<<
              ((2#32).toNat % 32)).toNat = 4 * swizzled32 l.val k :=
          fun l => bv32_swizzled_lds_col_eq hk l
        have hOutInj : ∀ l₁ l₂ : Fin 32,
            outPtr + ((((BitVec.ofNat 32 (tj * 32) + BitVec.ofNat 32 k) * BitVec.ofNat 32 (32 * bm) +
                BitVec.ofNat 32 (ti * 32)) + BitVec.ofNat 32 l₁.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
            outPtr + ((((BitVec.ofNat 32 (tj * 32) + BitVec.ofNat 32 k) * BitVec.ofNat 32 (32 * bm) +
                BitVec.ofNat 32 (ti * 32)) + BitVec.ofNat 32 l₂.val) <<< ((2#32).toNat % 32)).zeroExtend 64 →
            l₁ = l₂ := by
          intro l₁ l₂ heq
          rw [houtOff l₁, houtOff l₂] at heq
          exact outCellAddr64_inj outPtr bm ti tj k l₁ l₂ heq
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · roof_bv_simp [hInv.lds_eq]
        · roof_bv_simp [hInv.s6]
        · roof_bv_simp [hInv.s7]
        · roof_bv_simp [hInv.s8]
        · roof_bv_simp [hInv.s10]
        · roof_bv_simp [hInv.s11]
        · roof_bv_simp [hInv.s14, bv32_add_ofNat]
        · roof_bv_simp [hInv.s15]
        · intro l; roof_bv_simp [hInv.v0]
        · intro r c hrc
          roof_bv_simp
          by_cases hrk : r = k
          · subst hrk
            have hloc : outCellAddr64 outPtr bm ti tj r c.val =
                outPtr + ((((BitVec.ofNat 32 (tj * 32) + BitVec.ofNat 32 r) * BitVec.ofNat 32 (32 * bm) +
                  BitVec.ofNat 32 (ti * 32)) + BitVec.ofNat 32 c.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
              simp only [outCellAddr64, houtOff c]
            rw [hloc, bvWriteLanes_eq_of_inj _ _ _ hOutInj c]
            rw [hldsReadOff c, hLInv.lds_rows c.val ⟨r, hk⟩ c.isLt]
          · rw [bvWriteLanes_outside]
            · exact hInv.hbm_rows r c (by omega)
            · intro l heq
              rw [houtOff l] at heq
              change outCellAddr64 outPtr bm ti tj k l.val = outCellAddr64 outPtr bm ti tj r c.val at heq
              have h1 := bv64_add_left_cancel heq
              have h2 := congrArg BitVec.toNat h1
              have hb1 : 4 * ((tj * 32 + k) * (32 * bm) + (ti * 32 + l.val)) < 2 ^ 64 := by
                have := houtBound l; omega
              have hb2 : 4 * ((tj * 32 + r) * (32 * bm) + (ti * 32 + c.val)) < 2 ^ 64 := by
                have := tile_cell_lt_2p32 bn bm tj ti r c.val htj hti (by omega : r < 32) c.isLt
                  (by rw [Nat.mul_comm]; exact hdim)
                omega
              simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hb1, Nat.mod_eq_of_lt hb2] at h2
              have hdiv : ∀ x y : Nat, y < 32 * bm → (x * (32 * bm) + y) / (32 * bm) = x := by
                intro x y hy
                rw [Nat.mul_comm x (32 * bm), Nat.mul_add_div (by omega : 0 < 32 * bm),
                  Nat.div_eq_of_lt hy, Nat.add_zero]
              have hk_row := congrArg (· / (32 * bm)) (by omega :
                (tj * 32 + k) * (32 * bm) + (ti * 32 + l.val) =
                (tj * 32 + r) * (32 * bm) + (ti * 32 + c.val))
              rw [hdiv (tj * 32 + k) (ti * 32 + l.val) (by have := l.isLt; omega),
                  hdiv (tj * 32 + r) (ti * 32 + c.val) (by have := c.isLt; omega)] at hk_row
              exact hrk (by omega)
        · intro a ha
          roof_bv_simp
          rw [bvWriteLanes_outside]
          · exact hInv.hbm_frame a (fun r c hr => ha r c (by omega))
          · intro l heq
            rw [houtOff l] at heq
            exact ha k l (by omega) heq.symm
      · intro stF hFInv
        refine ⟨by rw [hFInv.s14, hFInv.s15]; decide, ?_⟩
        roof_bv_simp
        refine ⟨?_, ?_⟩
        · intro r c; exact hFInv.hbm_rows r.val c r.isLt
        · intro a ha; exact hFInv.hbm_frame a (fun r c hr => fun h => ha ⟨⟨r, hr⟩, c, h⟩)
  · intro r; exact (rdna3_swizzle_conflict_free r r).1
  · intro c; exact (rdna3_swizzle_conflict_free c c).2
  · intro r
    simpa [Nat.mul_add, Nat.add_assoc] using
      hbmCoalesced32_of_aligned_row ((ti * 32 + r) * (32 * bn) + tj * 32)
        (by rw [show (ti * 32 + r) * (32 * bn) + tj * 32 = 32 * ((ti * 32 + r) * bn + tj) by ring]
            exact Nat.mul_mod_right 32 _)
  · intro c
    simpa [Nat.mul_add, Nat.add_assoc] using
      hbmCoalesced32_of_aligned_row ((tj * 32 + c) * (32 * bm) + ti * 32)
        (by rw [show (tj * 32 + c) * (32 * bm) + ti * 32 = 32 * ((tj * 32 + c) * bm + ti) by ring]
            exact Nat.mul_mod_right 32 _)

/-- Proof-carrying `VerifiedKernel` record consumed by `rooflean_emit` (`gfx1100` Wave32). -/
def verified : VerifiedKernel where
  kernel := SwizzledTransposeRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 16
  realizeProof := realizable_16waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := swizzledTranspose_rdna3_bv_refines_hbm

/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end SwizzledTransposeRdna3

end RoofLean.Examples
