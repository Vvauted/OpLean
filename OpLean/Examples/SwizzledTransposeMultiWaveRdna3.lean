/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Syntax
public import OpLean.Lang.Tactic
public import OpLean.Lang.MachineSem
public import OpLean.Lang.BitVecMachineSem
public import OpLean.Lang.WorkgroupSem
public import OpLean.Lang.CompileSemSound

/-!
# Verified 4-Wave RDNA3 64×64 XOR-Swizzled Matrix Transpose (`SwizzledTransposeMultiWaveRdna3`)

Industrial multi-wave (`4 × Wave32 = 128` threads/workgroup, `gfx1100`) `64×64` FP32/u32 matrix
transpose `B[N, M] = A[M, N]^T` authored in `roof_kernel` and proved **strictly zero-Mathlib**:
* **4-wave cooperative staging (`lds = 16384B`)**: each of the 4 Wave32s loads and stores distinct
  disjoint `32`-element segments across `32` iterations of `load_64x64` and `store_64x64`, using a
  2D `xor(6,5)` swizzle (`swiz64 r c = r * 64 + (c ^^^ (r % 32))`) that eliminates all LDS bank
  conflicts across all 4 waves simultaneously.
* **Schedule-universal machine-code refinement (`swizzledTranspose64_rdna3_wg_refines_hbm`)**:
  uses `WorkgroupSem` + `roof_wg_exec` + `roof_wg_loop` + `roof_wg_frame` + `roofWgWP_of_ldsWrite`
  + `roofWgWP_of_hbmWrite` to prove bit-exact transposition and full HBM frame preservation across
  all `4! = 24` possible wave interleavings, plus fallthrough-elided equivalence
  (`swizzledTranspose64_rdna3_opt_wg_refines_hbm`).
-/

@[expose] public section

namespace OpLean.Examples

open OpLean
open OpLean.AMDGPU
open OpLean.Lang
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

roof_kernel SwizzledTransposeMultiWaveRdna3 (M N) where
  arch := "gfx1100"
  wavefront := 32
  lds := 16384
  vgpr := 16
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 24
    wg_x := 1
    wg_y := 1
    wg_z := 0
    wi_mode := 0
    block_dim := (128, 1, 1)
    kargs [
      ptr_ro "in_ptr" at 0,
      ptr_rw "out_ptr" at 8,
      arg_u32 "M" at 16,
      arg_u32 "N" at 20
    ]
  }
  body {
    cta_grid "transpose_64x64_4wave_rdna3" ctas (M / 64) * (N / 64) waves 4 {
      note "fetch_abi_and_tile_coords"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      wait_lgkm 0
      s_lshl s[10], s[2], 6
      s_lshl s[11], s[3], 6
      v_and v[1], 63, v[0]
      v_shr v[6], 6, v[0]
      s_movk s[14], 0
      s_movk s[15], 32
      for_range "load_64x64" s[14] < s[15] trips 32 {
        v_lshl_add v[7], s[14], 1, v[6]
        v_add_op v[2], s[11], v[7]
        v_mul_lo v[2], v[2], s[9]
        v_add_op v[2], s[10], v[2]
        v_add v[2], v[2], v[1]
        v_shl v[2], 2, v[2]
        global_load v[4], addr v[2], saddr s[4:5], off 0 width b32 tx 1 elems 32
        v_and v[8], 31, v[7]
        v_xor v[3], v[1], v[8]
        v_lshl_add v[3], v[7], 6, v[3]
        v_shl v[3], 2, v[3]
        wait_vm 0
        lds_write addr v[3], v[4], off 0 width b32 swizzle xor(6,5) replays 0
        wait_lgkm 0
      }
      barrier
      s_movk s[14], 0
      for_range "store_64x64" s[14] < s[15] trips 32 {
        v_lshl_add v[7], s[14], 1, v[6]
        v_and v[8], 31, v[1]
        v_xor v[3], v[7], v[8]
        v_lshl_add v[3], v[1], 6, v[3]
        v_shl v[3], 2, v[3]
        lds_read v[5], addr v[3], off 0 width b32 swizzle xor(6,5) replays 0
        v_add_op v[2], s[10], v[7]
        v_mul_lo v[2], v[2], s[8]
        v_add_op v[2], s[11], v[2]
        v_add v[2], v[2], v[1]
        v_shl v[2], 2, v[2]
        wait_lgkm 0
        global_store v[5], addr v[2], saddr s[6:7], off 0 width b32 tx 1 elems 32
        wait_vs 0
        wait_vm 0
      }
    }
  }

namespace SwizzledTransposeMultiWaveRdna3

omit [OpLean.Lang.HwFp] in
/-- Sound AMDGPU CFG scoreboard safety (`vmcnt`/`lgkmcnt`/`vscnt`) across both loops and barrier. -/
theorem sync_safe :
    GSyncTripleArch "gfx1100" emptyAbs SwizzledTransposeMultiWaveRdna3.body emptyAbs := by
  roof_sync
  · roof_sync_loop emptyAbs
  · roof_sync
    roof_sync_loop emptyAbs

omit [OpLean.Lang.HwFp] in
/-- Verified register, alignment, and zero-replay LDS swizzle safety (`gfx1100`). -/
theorem layout_safe :
    GLayoutSafe SwizzledTransposeMultiWaveRdna3.body := by
  roof_layout using [SwizzledTransposeMultiWaveRdna3.kernel, SwizzledTransposeMultiWaveRdna3.body]

omit [OpLean.Lang.HwFp] in
/-- Verified AMDHSA 24-byte kernarg ABI and `(128, 1, 1)` 4-wave workgroup metadata. -/
theorem abi_valid :
    GAbiValid SwizzledTransposeMultiWaveRdna3.kernel := by
  roof_layout using [SwizzledTransposeMultiWaveRdna3.kernel]

omit [OpLean.Lang.HwFp] in
/-- Certified `16`-wave/SIMD occupancy (`vgpr := 16`, `sgpr := 16`, `agpr := 0`). -/
theorem realizable_16waves :
    GRealizable SwizzledTransposeMultiWaveRdna3.kernel 16 := by
  roof_layout using [SwizzledTransposeMultiWaveRdna3.kernel, SwizzledTransposeMultiWaveRdna3.body]

def costModel (env : String → Nat) : HardwareCost :=
  let nCtas := (env "M" / 64) * (env "N" / 64)
  { hbmReadElems := 4096 * nCtas
    hbmWriteElems := 4096 * nCtas
    hbmTransactions := 256 * nCtas
    smemExtraReplays := 0
    flops := 164352 * nCtas
    syncBarriers := 1
    span := 771 }

omit [OpLean.Lang.HwFp] in
theorem cost_bound (env : String → Nat) :
    GCostBound env SwizzledTransposeMultiWaveRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [SwizzledTransposeMultiWaveRdna3.body]

/-- Host-side AMDHSA kernarg buffer (`in_ptr`, `out_ptr`, `M`, `N`). -/
@[roof_simps, inline] def mkKernarg (inPtr outPtr : BitVec 64) (m n : BitVec 32) :
    Nat → BitVec 32 :=
  packBvKernarg [(0, .u64 inPtr), (8, .u64 outPtr), (16, .u32 m), (20, .u32 n)]

/-- 64×64 XOR-swizzled LDS dword index (`< 4096`). -/
@[inline] def swiz64 (r c : Nat) : Nat :=
  r * 64 + (c ^^^ (r % 32))

/-- 64-bit byte address of `(ti*64 + r, tj*64 + c)` in `inPtr` (`N = 64 * bn`). -/
@[inline] def inCellAddr64 (inPtr : BitVec 64) (bn ti tj r c : Nat) : BitVec 64 :=
  inPtr + BitVec.ofNat 64 (4 * ((ti * 64 + r) * (64 * bn) + (tj * 64 + c)))

/-- 64-bit byte address of `(tj*64 + r, ti*64 + c)` in `outPtr` (`M = 64 * bm`). -/
@[inline] def outCellAddr64 (outPtr : BitVec 64) (bm ti tj r c : Nat) : BitVec 64 :=
  outPtr + BitVec.ofNat 64 (4 * ((tj * 64 + r) * (64 * bm) + (ti * 64 + c)))

/-- Output tile HBM footprint for CTA `(ti, tj)`. -/
def tileOutAddrs64 (bm : Nat) (outPtr : BitVec 64) (ti tj : Nat) (a : BitVec 64) : Prop :=
  ∃ r c : Fin 64, a = outCellAddr64 outPtr bm ti tj r.val c.val

omit [OpLean.Lang.HwFp] in
private lemma xor_lt_64 {a b : Nat} (ha : a < 64) (hb : b < 64) : a ^^^ b < 64 :=
  Nat.xor_lt_two_pow (n := 6) ha hb

omit [OpLean.Lang.HwFp] in
private lemma xor_cancel_right {a b c : Nat} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

omit [OpLean.Lang.HwFp] in
private lemma xor_cancel_left {a b c : Nat} (h : c ^^^ a = c ^^^ b) : a = b := by
  rw [Nat.xor_comm c a, Nat.xor_comm c b] at h
  exact xor_cancel_right h

omit [OpLean.Lang.HwFp] in
private lemma mod32_xor_lt (a b : Nat) : (a ^^^ b) % 32 = (a % 32) ^^^ (b % 32) := by
  apply Nat.eq_of_testBit_eq
  intro i
  change ((a ^^^ b) % 2 ^ 5).testBit i = ((a % 2 ^ 5) ^^^ (b % 2 ^ 5)).testBit i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.testBit_xor,
    Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  by_cases hi : i < 5 <;> simp [hi]

omit [OpLean.Lang.HwFp] in
private lemma swiz64_inj {r₁ c₁ r₂ c₂ : Nat}
    (_hr₁ : r₁ < 64) (hc₁ : c₁ < 64) (hr₂ : r₂ < 64) (hc₂ : c₂ < 64)
    (heq : swiz64 r₁ c₁ = swiz64 r₂ c₂) : r₁ = r₂ ∧ c₁ = c₂ := by
  unfold swiz64 at heq
  have hx₁ : c₁ ^^^ (r₁ % 32) < 64 := xor_lt_64 hc₁ (by omega)
  have hx₂ : c₂ ^^^ (r₂ % 32) < 64 := xor_lt_64 hc₂ (by omega)
  have hr : r₁ = r₂ := by omega
  subst hr
  have hxor : c₁ ^^^ (r₁ % 32) = c₂ ^^^ (r₁ % 32) := by omega
  exact ⟨rfl, xor_cancel_right hxor⟩

omit [OpLean.Lang.HwFp] in
/-- Zero LDS bank conflicts across all 32 lanes of every wave `w : Fin 4` during both
the `load_64x64` swizzled write pass and the `store_64x64` swizzled read pass. -/
theorem lds_conflict_free (w : Fin 4) (idx : Fin 64) :
    LdsConflictFree32 (fun l : Fin 32 => 4 * swiz64 idx.val (32 * (w.val % 2) + l.val)) ∧
    LdsConflictFree32 (fun l : Fin 32 => 4 * swiz64 (32 * (w.val % 2) + l.val) idx.val) := by
  constructor
  · intro l₁ l₂ heq
    have h1 := l₁.isLt; have h2 := l₂.isLt
    simp only [OpLean.bankOf, Nat.mul_div_cancel_left _ (by omega : 0 < 4)] at heq
    have hmod : swiz64 idx.val (32 * (w.val % 2) + l₁.val) % 32 =
        swiz64 idx.val (32 * (w.val % 2) + l₂.val) % 32 := Fin.mk.inj heq
    have hm64 : ∀ x : Nat, (idx.val * 64 + x) % 32 = x % 32 := fun x => by omega
    simp only [swiz64, hm64] at hmod
    rw [mod32_xor_lt, mod32_xor_lt] at hmod
    have hm1 : (32 * (w.val % 2) + l₁.val) % 32 = l₁.val := by omega
    have hm2 : (32 * (w.val % 2) + l₂.val) % 32 = l₂.val := by omega
    rw [hm1, hm2] at hmod
    exact Fin.ext (xor_cancel_right hmod)
  · intro l₁ l₂ heq
    have h1 := l₁.isLt; have h2 := l₂.isLt
    simp only [OpLean.bankOf, Nat.mul_div_cancel_left _ (by omega : 0 < 4)] at heq
    have hmod : swiz64 (32 * (w.val % 2) + l₁.val) idx.val % 32 =
        swiz64 (32 * (w.val % 2) + l₂.val) idx.val % 32 := Fin.mk.inj heq
    simp only [swiz64] at hmod
    have hm1 : ((32 * (w.val % 2) + l₁.val) * 64 + (idx.val ^^^ (32 * (w.val % 2) + l₁.val) % 32)) % 32 =
        (idx.val ^^^ l₁.val) % 32 := by
      have hm : (32 * (w.val % 2) + l₁.val) % 32 = l₁.val := by omega
      rw [hm]; omega
    have hm2 : ((32 * (w.val % 2) + l₂.val) * 64 + (idx.val ^^^ (32 * (w.val % 2) + l₂.val) % 32)) % 32 =
        (idx.val ^^^ l₂.val) % 32 := by
      have hm : (32 * (w.val % 2) + l₂.val) % 32 = l₂.val := by omega
      rw [hm]; omega
    rw [hm1, hm2, mod32_xor_lt, mod32_xor_lt] at hmod
    have hl1 : l₁.val % 32 = l₁.val := by omega
    have hl2 : l₂.val % 32 = l₂.val := by omega
    rw [hl1, hl2] at hmod
    exact Fin.ext (xor_cancel_left hmod)

omit [OpLean.Lang.HwFp] in
private lemma tile_cell_lt_2p32 (bm bn ti tj r c : Nat)
    (hti : ti < bm) (htj : tj < bn) (hr : r < 64) (hc : c < 64)
    (hdim : bm * bn < 2 ^ 18) :
    4 * ((ti * 64 + r) * (64 * bn) + tj * 64 + c) < 2 ^ 32 := by
  have hm1 : ti * 64 + r + 1 ≤ bm * 64 := by omega
  have hbound : (ti * 64 + r) * (64 * bn) + tj * 64 + c < (bm * 64) * (64 * bn) := by
    have hmul : (ti * 64 + r + 1) * (64 * bn) ≤ (bm * 64) * (64 * bn) :=
      Nat.mul_le_mul_right _ hm1
    have h1 : (ti * 64 + r + 1) * (64 * bn) = (ti * 64 + r) * (64 * bn) + 64 * bn := by
      simp [Nat.add_mul]
    omega
  have hprod : 4 * ((bm * 64) * (64 * bn)) = 16384 * (bm * bn) := by
    ring
  omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl6 (x : Nat) (hx : 64 * x < 2 ^ 32) :
    BitVec.ofNat 32 x <<< 6 = BitVec.ofNat 32 (64 * x) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_and63 (w : Fin 4) (l : Fin 32) :
    63#32 &&& BitVec.ofNat 32 (w.val * 32 + l.val) = BitVec.ofNat 32 (32 * (w.val % 2) + l.val) := by
  have hw := w.isLt; have hl := l.isLt
  have hlt : w.val * 32 + l.val < 128 := by omega
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_shr6 (w : Fin 4) (l : Fin 32) :
    BitVec.ofNat 32 (w.val * 32 + l.val) >>> ((6#32).toNat % 32) = BitVec.ofNat 32 (w.val / 2) := by
  have hw := w.isLt; have hl := l.isLt
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_lshl1_add_woff {k : Nat} (hk : k < 32) (w : Fin 4) :
    (BitVec.ofNat 32 k <<< ((1#32).toNat % 32)) + BitVec.ofNat 32 (w.val / 2) =
      BitVec.ofNat 32 (2 * k + w.val / 2) := by
  have hw := w.isLt
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tile_off32 (rowBase rowOff stride colBase colOff : Nat)
    (hbound : 4 * ((rowBase + rowOff) * stride + colBase + colOff) < 2 ^ 32) :
    (((BitVec.ofNat 32 colBase +
        ((BitVec.ofNat 32 rowBase + BitVec.ofNat 32 rowOff) * BitVec.ofNat 32 stride)) +
        BitVec.ofNat 32 colOff) <<< ((2#32).toNat % 32)) =
      BitVec.ofNat 32 (4 * ((rowBase + rowOff) * stride + (colBase + colOff))) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tile_off_to64 (rowBase rowOff stride colBase colOff : Nat)
    (hbound : 4 * ((rowBase + rowOff) * stride + colBase + colOff) < 2 ^ 32) :
    ((((BitVec.ofNat 32 colBase +
        ((BitVec.ofNat 32 rowBase + BitVec.ofNat 32 rowOff) * BitVec.ofNat 32 stride)) +
        BitVec.ofNat 32 colOff) <<< ((2#32).toNat % 32)).zeroExtend 64) =
      BitVec.ofNat 64 (4 * ((rowBase + rowOff) * stride + (colBase + colOff))) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_and31_eq {r : Nat} (hr : r < 64) :
    31#32 &&& BitVec.ofNat 32 r = BitVec.ofNat 32 (r % 32) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_swiz64_bv {r c : Nat} (hr : r < 64) (hc : c < 64) :
    (((BitVec.ofNat 32 r <<< ((6#32).toNat % 32)) +
        (BitVec.ofNat 32 c ^^^ (31#32 &&& BitVec.ofNat 32 r))) <<< ((2#32).toNat % 32)) =
      BitVec.ofNat 32 (4 * swiz64 r c) := by
  rw [bv32_and31_eq hr]
  have hx : c ^^^ (r % 32) < 64 := xor_lt_64 hc (by omega)
  have hxor : BitVec.ofNat 32 c ^^^ BitVec.ofNat 32 (r % 32) = BitVec.ofNat 32 (c ^^^ (r % 32)) := by
    roof_bv_word
  rw [hxor]
  roof_bv_word [swiz64]

omit [OpLean.Lang.HwFp] in
private lemma bv32_swiz64_toNat {r c : Nat} (hr : r < 64) (hc : c < 64) :
    (((BitVec.ofNat 32 r <<< ((6#32).toNat % 32)) +
        (BitVec.ofNat 32 c ^^^ (31#32 &&& BitVec.ofNat 32 r))) <<< ((2#32).toNat % 32)).toNat =
      4 * swiz64 r c := by
  rw [bv32_swiz64_bv hr hc, BitVec.toNat_ofNat]
  have hlt := show 4 * swiz64 r c < 2 ^ 32 by unfold swiz64; have := xor_lt_64 hc (by omega : r % 32 < 64); omega
  exact Nat.mod_eq_of_lt hlt

omit [OpLean.Lang.HwFp] in
private lemma bv64_add_left_cancel {a b c : BitVec 64} (h : a + b = a + c) : b = c := by
  apply BitVec.eq_of_toNat_eq
  have h1 := congrArg BitVec.toNat h
  simp only [BitVec.toNat_add] at h1
  have ha := a.isLt; have hb := b.isLt; have hc := c.isLt
  omega

omit [OpLean.Lang.HwFp] in
private lemma outCellAddr64_inj (outPtr : BitVec 64) (bm ti tj r : Nat) (w : Fin 4)
    (hbound : ∀ l : Fin 32, 4 * ((tj * 64 + r) * (64 * bm) + ti * 64 + (32 * (w.val % 2) + l.val)) < 2 ^ 32) :
    ∀ l₁ l₂ : Fin 32,
      outCellAddr64 outPtr bm ti tj r (32 * (w.val % 2) + l₁.val) =
      outCellAddr64 outPtr bm ti tj r (32 * (w.val % 2) + l₂.val) → l₁ = l₂ := by
  intro l₁ l₂ heq
  have h1 := hbound l₁; have h2 := hbound l₂
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  simp only [outCellAddr64] at heq
  have heq' := bv64_add_left_cancel heq
  have hn := congrArg BitVec.toNat heq'
  simp only [BitVec.toNat_ofNat] at hn
  have hlt1 : 4 * ((tj * 64 + r) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l₁.val))) < 2 ^ 64 := by omega
  have hlt2 : 4 * ((tj * 64 + r) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l₂.val))) < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hn
  exact Fin.ext (by omega)

/-- Per-wave scalar & coordinate invariant across Loop 1 (`load_64x64`). -/
structure WaveLoadInv (bm bn : Nat) (inPtr outPtr : BitVec 64) (ti tj : Nat)
    (w : Fin 4) (k : Nat) (wp : BvWavePriv 32) : Prop where
  s4 : wp.sgprs 4 = (bvSplitPtr64 inPtr).1
  s5 : wp.sgprs 5 = (bvSplitPtr64 inPtr).2
  s6 : wp.sgprs 6 = (bvSplitPtr64 outPtr).1
  s7 : wp.sgprs 7 = (bvSplitPtr64 outPtr).2
  s8 : wp.sgprs 8 = BitVec.ofNat 32 (64 * bm)
  s9 : wp.sgprs 9 = BitVec.ofNat 32 (64 * bn)
  s10 : wp.sgprs 10 = BitVec.ofNat 32 (tj * 64)
  s11 : wp.sgprs 11 = BitVec.ofNat 32 (ti * 64)
  s14 : wp.sgprs 14 = BitVec.ofNat 32 k
  s15 : wp.sgprs 15 = 32#32
  v0 : ∀ l : Fin 32, wp.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v1 : ∀ l : Fin 32, wp.vgprs l 1 = BitVec.ofNat 32 (32 * (w.val % 2) + l.val)
  v6 : ∀ l : Fin 32, wp.vgprs l 6 = BitVec.ofNat 32 (w.val / 2)

/-- Workgroup invariant across Loop 1 (`load_64x64`) capturing HBM preservation and swizzled LDS tile. -/
structure WgLoadInv (bm bn : Nat) (inPtr outPtr : BitVec 64) (ti tj : Nat)
    (hbmInit : BitVec 64 → BitVec 32) (k : Nat) (st : BvWorkgroupState 4 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  waves_inv : ∀ w : Fin 4, WaveLoadInv bm bn inPtr outPtr ti tj w k (st.waves w)
  lds_rows : ∀ (r c : Nat), r < 2 * k → c < 64 →
    st.lds (4 * swiz64 r c) = hbmInit (inCellAddr64 inPtr bn ti tj r c)

/-- Per-wave scalar & coordinate invariant across Loop 2 (`store_64x64`). -/
structure WaveStoreInv (bm bn : Nat) (outPtr : BitVec 64) (ti tj : Nat)
    (w : Fin 4) (k : Nat) (wp : BvWavePriv 32) : Prop where
  s6 : wp.sgprs 6 = (bvSplitPtr64 outPtr).1
  s7 : wp.sgprs 7 = (bvSplitPtr64 outPtr).2
  s8 : wp.sgprs 8 = BitVec.ofNat 32 (64 * bm)
  s10 : wp.sgprs 10 = BitVec.ofNat 32 (tj * 64)
  s11 : wp.sgprs 11 = BitVec.ofNat 32 (ti * 64)
  s14 : wp.sgprs 14 = BitVec.ofNat 32 k
  s15 : wp.sgprs 15 = 32#32
  v0 : ∀ l : Fin 32, wp.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v1 : ∀ l : Fin 32, wp.vgprs l 1 = BitVec.ofNat 32 (32 * (w.val % 2) + l.val)
  v6 : ∀ l : Fin 32, wp.vgprs l 6 = BitVec.ofNat 32 (w.val / 2)

/-- Workgroup invariant across Loop 2 (`store_64x64`) capturing frozen LDS, HBM transpose writes, and frame. -/
structure WgStoreInv (bm bn : Nat) (inPtr outPtr : BitVec 64) (ti tj : Nat)
    (hbmInit : BitVec 64 → BitVec 32) (ldsFrozen : Nat → BitVec 32)
    (k : Nat) (st : BvWorkgroupState 4 32) : Prop where
  lds_eq : st.lds = ldsFrozen
  waves_inv : ∀ w : Fin 4, WaveStoreInv bm bn outPtr ti tj w k (st.waves w)
  hbm_cols : ∀ (r c : Nat), r < 64 → c < 2 * k →
    st.hbm (outCellAddr64 outPtr bm ti tj c r) = hbmInit (inCellAddr64 inPtr bn ti tj r c)
  hbm_frame : ∀ a : BitVec 64,
    (∀ (r c : Nat), r < 64 → c < 2 * k → a ≠ outCellAddr64 outPtr bm ti tj c r) →
    st.hbm a = hbmInit a

private def ownedLoadLds (k : Nat) (w : Fin 4) (a : Nat) : Prop :=
  ∃ l : Fin 32, a = 4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)

omit [OpLean.Lang.HwFp] in
private lemma ownedLoadLds_disj (k : Nat) (hk : k < 32) :
    ∀ w₁ w₂ : Fin 4, ∀ a, w₁ ≠ w₂ → ownedLoadLds k w₁ a → ¬ ownedLoadLds k w₂ a := by
  rintro w₁ w₂ a hne ⟨l₁, rfl⟩ ⟨l₂, heq⟩
  have hsw : swiz64 (2 * k + w₁.val / 2) (32 * (w₁.val % 2) + l₁.val) =
      swiz64 (2 * k + w₂.val / 2) (32 * (w₂.val % 2) + l₂.val) := by omega
  have hw1 := w₁.isLt; have hw2 := w₂.isLt; have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have ⟨hr, hc⟩ := swiz64_inj (by omega) (by omega) (by omega) (by omega) hsw
  exact hne (Fin.ext (by omega))

private def ownedStoreHbm (outPtr : BitVec 64) (bm ti tj k : Nat) (w : Fin 4) (a : BitVec 64) : Prop :=
  ∃ l : Fin 32, a = outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)

omit [OpLean.Lang.HwFp] in
private lemma ownedStoreHbm_disj (bm bn ti tj k : Nat) (outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hk : k < 32) (hdim : bm * bn < 2 ^ 18) :
    ∀ w₁ w₂ : Fin 4, ∀ a, w₁ ≠ w₂ →
      ownedStoreHbm outPtr bm ti tj k w₁ a → ¬ ownedStoreHbm outPtr bm ti tj k w₂ a := by
  rintro w₁ w₂ a hne ⟨l₁, rfl⟩ ⟨l₂, heq⟩
  have hw1 := w₁.isLt; have hw2 := w₂.isLt; have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hb1 : 4 * ((tj * 64 + (2 * k + w₁.val / 2)) * (64 * bm) + ti * 64 +
      (32 * (w₁.val % 2) + l₁.val)) < 2 ^ 32 := by
    have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w₁.val / 2) (32 * (w₁.val % 2) + l₁.val)
      htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim)
    omega
  have hb2 : 4 * ((tj * 64 + (2 * k + w₂.val / 2)) * (64 * bm) + ti * 64 +
      (32 * (w₂.val % 2) + l₂.val)) < 2 ^ 32 := by
    have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w₂.val / 2) (32 * (w₂.val % 2) + l₂.val)
      htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim)
    omega
  simp only [outCellAddr64] at heq
  have heq' := bv64_add_left_cancel heq
  have hn := congrArg BitVec.toNat heq'
  simp only [BitVec.toNat_ofNat] at hn
  have hlt1 : 4 * ((tj * 64 + (2 * k + w₁.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w₁.val % 2) + l₁.val))) < 2 ^ 64 := by omega
  have hlt2 : 4 * ((tj * 64 + (2 * k + w₂.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w₂.val % 2) + l₂.val))) < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hn
  have hdiv : ((tj * 64 + (2 * k + w₁.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w₁.val % 2) + l₁.val))) =
      ((tj * 64 + (2 * k + w₂.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w₂.val % 2) + l₂.val))) := by
    omega
  have hlt1 : ti * 64 + (32 * (w₁.val % 2) + l₁.val) < 64 * bm := by omega
  have hlt2 : ti * 64 + (32 * (w₂.val % 2) + l₂.val) < 64 * bm := by omega
  have hr : tj * 64 + (2 * k + w₁.val / 2) = tj * 64 + (2 * k + w₂.val / 2) := by
    by_contra hneR
    rcases Nat.lt_or_gt_of_ne hneR with hltR | hgtR
    · have hm := Nat.mul_le_mul_right (64 * bm) hltR
      have hm' : (tj * 64 + (2 * k + w₁.val / 2) + 1) * (64 * bm) =
          (tj * 64 + (2 * k + w₁.val / 2)) * (64 * bm) + 64 * bm := by simp [Nat.add_mul]
      rw [hm'] at hm
      omega
    · have hm := Nat.mul_le_mul_right (64 * bm) hgtR
      have hm' : (tj * 64 + (2 * k + w₂.val / 2) + 1) * (64 * bm) =
          (tj * 64 + (2 * k + w₂.val / 2)) * (64 * bm) + 64 * bm := by simp [Nat.add_mul]
      rw [hm'] at hm
      omega
  have hc : 32 * (w₁.val % 2) + l₁.val = 32 * (w₂.val % 2) + l₂.val := by
    rw [hr] at hdiv; omega
  exact hne (Fin.ext (by omega))

/--
**Schedule-Universal Multi-Wave RDNA3 64×64 Matrix Transpose Refinement**:
Proves across every valid 4-wave schedule `sched : List (Fin 4)` (`4! = 24` interleavings) that
`SwizzledTransposeMultiWaveRdna3.compiled` computes bit-exact `B[tj*64 + c, ti*64 + r] = A[ti*64 + r, tj*64 + c]`
for all `r, c < 64`, preserves HBM outside the `64×64` output tile, and is LDS bank-conflict free.
-/
theorem swizzledTranspose64_rdna3_wg_refines_hbm
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (wgZ : BitVec 32)
    (_hbm_pos : 0 < bm) (_hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := mkKernarg inPtr outPtr (BitVec.ofNat 32 (64 * bm)) (BitVec.ofNat 32 (64 * bn))
    let st₀ := abiInitBvWorkgroupState 4 32 SwizzledTransposeMultiWaveRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec SwizzledTransposeMultiWaveRdna3.compiled st₀ stF ∧
      (∀ r c : Fin 64,
        stF.hbm (outCellAddr64 outPtr bm ti tj c.val r.val) =
          hbmInit (inCellAddr64 inPtr bn ti tj r.val c.val)) ∧
      (∀ a : BitVec 64, ¬ tileOutAddrs64 bm outPtr ti tj a → stF.hbm a = hbmInit a) := by
  dsimp only
  have hTi64 : 64 * ti < 2 ^ 32 := by
    have h1 : 64 * ti ≤ 64 * bm := Nat.mul_le_mul_left _ (by omega)
    have h2 : 64 * bm ≤ 64 * (bm * bn) := by
      calc 64 * bm = 64 * bm * 1 := by omega
        _ ≤ 64 * bm * bn := Nat.mul_le_mul_left _ (by omega)
        _ = 64 * (bm * bn) := by ring
    omega
  have hTj64 : 64 * tj < 2 ^ 32 := by
    have h1 : 64 * tj ≤ 64 * bn := Nat.mul_le_mul_left _ (by omega)
    have h2 : 64 * bn ≤ 64 * (bm * bn) := by
      calc 64 * bn = 1 * (64 * bn) := by omega
        _ ≤ bm * (64 * bn) := Nat.mul_le_mul_right _ (by omega)
        _ = 64 * (bm * bn) := by ring
    omega
  have hMlt : 64 * bm < 2 ^ 32 := by
    have h2 : 64 * bm ≤ 64 * (bm * bn) := by
      calc 64 * bm = 64 * bm * 1 := by omega
        _ ≤ 64 * bm * bn := Nat.mul_le_mul_left _ (by omega)
        _ = 64 * (bm * bn) := by ring
    omega
  have hNlt : 64 * bn < 2 ^ 32 := by
    have h2 : 64 * bn ≤ 64 * (bm * bn) := by
      calc 64 * bn = 1 * (64 * bn) := by omega
        _ ≤ bm * (64 * bn) := Nat.mul_le_mul_right _ (by omega)
        _ = 64 * (bm * bn) := by ring
    omega
  roof_wg_exec
  roof_wg_split 10
  refine roofWgWP_of_readOnly
    (P := fun w ws => WaveLoadInv bm bn inPtr outPtr ti tj w 0 (privOfWaveState ws)) ?_ ?_
  · intro w
    roof_bv_exec [bv32_shl6 _ hTj64, bv32_shl6 _ hTi64, bv32_tid_and63 w, bv32_tid_shr6 w]
    refine ⟨?_, ?_, ?_⟩
    · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        (first | (intro l; roof_bv_peel) | roof_bv_peel) <;>
        (try roof_bv_simp) <;>
        (congr 1; exact Nat.mul_comm _ _)
    · roof_bv_peel
    · roof_bv_peel
  · intro stepOut hP hHbm hLds
    refine roofWgWP_seq ?_
    roof_wg_loop (WgLoadInv bm bn inPtr outPtr ti tj hbmInit), 32
    · refine ⟨rfl, fun w => hP w, fun _ _ hr _ => by omega⟩
    · intro k hk stL hL
      refine ⟨fun w => by
        rw [(hL.waves_inv w).s14, (hL.waves_inv w).s15, BitVec.lt_def,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by decide)]
        exact hk, ?_⟩
      let privOutLoad : Fin 4 → BvWavePriv 32 := fun w =>
        let ws := (setAllWavesScc stL true).waves w
        { sgprs := ws.sgprs
          vgprs := fun l r =>
            if r = 7 then BitVec.ofNat 32 (2 * k + w.val / 2)
            else if r = 2 then BitVec.ofNat 32
              (4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + (tj * 64 + (32 * (w.val % 2) + l.val))))
            else if r = 4 then
              hbmInit (inCellAddr64 inPtr bn ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))
            else if r = 8 then BitVec.ofNat 32 ((2 * k + w.val / 2) % 32)
            else if r = 3 then BitVec.ofNat 32 (4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))
            else ws.vgprs l r
          agprs := ws.agprs
          scc := true }
      let ldsOutLoad : Fin 4 → Nat → BitVec 32 := fun w a =>
        if h : ∃ l : Fin 32, a = 4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) then
          let l := Classical.choose h
          hbmInit (inCellAddr64 inPtr bn ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))
        else stL.lds a
      refine roofWgWP_of_ldsWrite (ownedLoadLds k) (ownedLoadLds_disj k hk) privOutLoad ldsOutLoad ?_ ?_
      · intro w ldsCur hLdsCur
        have hwInv := hL.waves_inv w
        have hw := w.isLt
        have hinBound : ∀ l : Fin 32,
            4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + tj * 64 +
              (32 * (w.val % 2) + l.val)) < 2 ^ 32 :=
          fun l => tile_cell_lt_2p32 bm bn ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
            hti htj (by omega) (by omega) hdim
        have hinOff32 : ∀ l : Fin 32,
            ((((BitVec.ofNat 32 (tj * 64) +
                ((BitVec.ofNat 32 (ti * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bn))) +
                BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32))) =
              BitVec.ofNat 32 (4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + (tj * 64 + (32 * (w.val % 2) + l.val)))) :=
          fun l => bv32_tile_off32 (ti * 64) (2 * k + w.val / 2) (64 * bn) (tj * 64)
            (32 * (w.val % 2) + l.val) (hinBound l)
        have hinOff : ∀ l : Fin 32,
            ((((BitVec.ofNat 32 (tj * 64) +
                ((BitVec.ofNat 32 (ti * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bn))) +
                BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32)).zeroExtend 64) =
              BitVec.ofNat 64 (4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + (tj * 64 + (32 * (w.val % 2) + l.val)))) :=
          fun l => bv32_tile_off_to64 (ti * 64) (2 * k + w.val / 2) (64 * bn) (tj * 64)
            (32 * (w.val % 2) + l.val) (hinBound l)
        have hswBv : ∀ l : Fin 32,
            (((BitVec.ofNat 32 (2 * k + w.val / 2) <<< ((6#32).toNat % 32)) +
                (BitVec.ofNat 32 (32 * (w.val % 2) + l.val) ^^^
                  (31#32 &&& BitVec.ofNat 32 (2 * k + w.val / 2)))) <<< ((2#32).toNat % 32)) =
              BitVec.ofNat 32 (4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)) :=
          fun l => bv32_swiz64_bv (by omega) (by omega)
        have hswNat : ∀ l : Fin 32,
            (((BitVec.ofNat 32 (2 * k + w.val / 2) <<< ((6#32).toNat % 32)) +
                (BitVec.ofNat 32 (32 * (w.val % 2) + l.val) ^^^
                  (31#32 &&& BitVec.ofNat 32 (2 * k + w.val / 2)))) <<< ((2#32).toNat % 32)).toNat =
              4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) :=
          fun l => bv32_swiz64_toNat (by omega) (by omega)
        roof_bv_exec [hL.hbm_eq, hwInv.s4, hwInv.s5, hwInv.s6, hwInv.s7, hwInv.s8, hwInv.s9,
          hwInv.s10, hwInv.s11, hwInv.s14, hwInv.s15, hwInv.v0, hwInv.v1, hwInv.v6,
          bv32_lshl1_add_woff hk w, hinOff, hswNat]
        refine ⟨?_, ?_, ?_, ?_⟩
        · roof_bv_peel
        · intro a ha
          have ha' : ∀ l : Fin 32,
              4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) ≠ a := by
            intro l heq
            exact ha ⟨l, heq.symm⟩
          exact bvWriteLanesNat_outside ldsCur _ _ ha'
        · apply BvWavePriv.ext_fields
          · dsimp only [privOutLoad]; roof_bv_peel
          · funext l reg
            dsimp only [privOutLoad, privOfWaveState, waveView]
            split_ifs with hr7 hr2 hr4 hr8 hr3
            · subst hr7; roof_bv_peel
            · subst hr2; roof_bv_peel; exact hinOff32 l
            · subst hr4; roof_bv_peel; roof_bv_simp [inCellAddr64]
            · subst hr8; roof_bv_peel; roof_bv_simp [bv32_and31_eq (by omega : 2 * k + w.val / 2 < 64)]
            · subst hr3; roof_bv_peel; exact hswBv l
            · roof_bv_peel
          · dsimp only [privOutLoad]; roof_bv_peel
          · dsimp only [privOutLoad]; roof_bv_peel
        · intro a ⟨l₀, hl₀⟩
          subst hl₀
          dsimp only [ldsOutLoad]
          have hEx : ∃ l : Fin 32, 4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₀.val) =
              4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) := ⟨l₀, rfl⟩
          split_ifs
          have hch := Classical.choose_spec hEx
          set l₁ := Classical.choose hEx
          have hswEq : swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₀.val) =
              swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₁.val) := by omega
          have ⟨_, hc⟩ := swiz64_inj (by omega) (by omega) (by omega) (by omega) hswEq
          have hlEq : l₀ = l₁ := Fin.ext (by omega)
          have hInj : ∀ l₁ l₂ : Fin 32,
              4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₁.val) =
              4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₂.val) →
              l₁ = l₂ := by
            intro l₁ l₂ heq
            have h1 := l₁.isLt; have h2 := l₂.isLt
            have hsw : swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₁.val) =
                swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₂.val) := by omega
            have ⟨_, hcc⟩ := swiz64_inj (by omega) (by omega) (by omega) (by omega) hsw
            exact Fin.ext (by omega)
          rw [← hlEq]
          rw [bvWriteLanesNat_eq_of_inj ldsCur _ _ hInj l₀]
          roof_bv_simp [inCellAddr64]
      · intro outLds hIn hUn
        refine ⟨by dsimp only [bumpAllWavesIter, setAllWavesScc]; exact hL.hbm_eq, fun w => ?_, fun r c hr hc => ?_⟩
        · have hwInv := hL.waves_inv w
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          all_goals dsimp only [bumpAllWavesIter, privOutLoad, setAllWavesScc]
          · simp [hwInv.s4]
          · simp [hwInv.s5]
          · simp [hwInv.s6]
          · simp [hwInv.s7]
          · simp [hwInv.s8]
          · simp [hwInv.s9]
          · simp [hwInv.s10]
          · simp [hwInv.s11]
          · simp [hwInv.s14]; roof_bv_word
          · simp [hwInv.s15]
          · intro l; exact hwInv.v0 l
          · intro l; exact hwInv.v1 l
          · intro l; exact hwInv.v6 l
        · dsimp only [bumpAllWavesIter, setAllWavesScc]
          by_cases hrlt : r < 2 * k
          · have hnot : ∀ w : Fin 4, ¬ ownedLoadLds k w (4 * swiz64 r c) := by
              intro w ⟨l, heq⟩
              have hw := w.isLt; have hl := l.isLt
              have hsw : swiz64 r c = swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) := by omega
              have ⟨hrr, _⟩ := swiz64_inj (by omega) hc (by omega) (by omega) hsw
              omega
            rw [hUn _ hnot]
            exact hL.lds_rows r c hrlt hc
          · have hreq : r = 2 * k ∨ r = 2 * k + 1 := by omega
            let w : Fin 4 := ⟨2 * (r - 2 * k) + c / 32, by omega⟩
            let l : Fin 32 := ⟨c % 32, by omega⟩
            have hwval : 2 * k + w.val / 2 = r := by dsimp [w]; omega
            have hlval : 32 * (w.val % 2) + l.val = c := by dsimp [w, l]; omega
            have hmem : ownedLoadLds k w (4 * swiz64 r c) := ⟨l, by rw [hwval, hlval]⟩
            rw [hIn w _ hmem]
            dsimp only [ldsOutLoad]
            have hEx : ∃ l' : Fin 32, 4 * swiz64 r c =
                4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l'.val) :=
              ⟨l, by rw [hwval, hlval]⟩
            split_ifs
            have hch := Classical.choose_spec hEx
            set l' := Classical.choose hEx
            have hsw : swiz64 r c = swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l'.val) := by omega
            rw [← hwval] at hsw
            have ⟨_, hcc⟩ := swiz64_inj (by omega) hc (by omega) (by omega) hsw
            have hlq : 32 * (w.val % 2) + l'.val = c := hcc.symm
            rw [hwval, hlq]
    · intro stL hL w
      rw [(hL.waves_inv w).s14, (hL.waves_inv w).s15, BitVec.lt_def]
      decide
    · intro stN hN
      roof_wg_exec
      roof_wg_split 1
      refine roofWgWP_of_readOnly
        (P := fun w ws => WaveStoreInv bm bn outPtr ti tj w 0 (privOfWaveState ws)) ?_ ?_
      · intro w
        have hwN := hN.waves_inv w
        roof_bv_exec
        refine ⟨?_, ?_, ?_⟩
        · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · roof_bv_peel; roof_bv_simp [hwN.s6]
          · roof_bv_peel; roof_bv_simp [hwN.s7]
          · roof_bv_peel; roof_bv_simp [hwN.s8]
          · roof_bv_peel; roof_bv_simp [hwN.s10]
          · roof_bv_peel; roof_bv_simp [hwN.s11]
          · roof_bv_peel
          · roof_bv_peel; roof_bv_simp [hwN.s15]
          · intro l; roof_bv_peel; roof_bv_simp [hwN.v0]
          · intro l; roof_bv_peel; roof_bv_simp [hwN.v1]
          · intro l; roof_bv_peel; roof_bv_simp [hwN.v6]
        · roof_bv_peel
        · roof_bv_peel
      · intro stepOutS hPS _ hLdsS
        roof_wg_loop (WgStoreInv bm bn inPtr outPtr ti tj hbmInit stN.lds), 32
        · refine ⟨rfl, fun w => hPS w, fun _ _ _ hc => by omega, fun a _ => ?_⟩
          exact hN.hbm_eq ▸ rfl
        · intro k hk stS hS
          refine ⟨fun w => by
            rw [(hS.waves_inv w).s14, (hS.waves_inv w).s15, BitVec.lt_def,
              BitVec.toNat_ofNat, BitVec.toNat_ofNat,
              Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by decide)]
            exact hk, ?_⟩
          let privOutStore : Fin 4 → BvWavePriv 32 := fun w =>
            let ws := (setAllWavesScc stS true).waves w
            { sgprs := ws.sgprs
              vgprs := fun l r =>
                if r = 7 then BitVec.ofNat 32 (2 * k + w.val / 2)
                else if r = 8 then BitVec.ofNat 32 ((32 * (w.val % 2) + l.val) % 32)
                else if r = 3 then BitVec.ofNat 32 (4 * swiz64 (32 * (w.val % 2) + l.val) (2 * k + w.val / 2))
                else if r = 5 then
                  hbmInit (inCellAddr64 inPtr bn ti tj (32 * (w.val % 2) + l.val) (2 * k + w.val / 2))
                else if r = 2 then BitVec.ofNat 32
                  (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val))))
                else ws.vgprs l r
              agprs := ws.agprs
              scc := true }
          let hbmOutStore : Fin 4 → BitVec 64 → BitVec 32 := fun w a =>
            if h : ∃ l : Fin 32,
                a = outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) then
              let l := Classical.choose h
              hbmInit (inCellAddr64 inPtr bn ti tj (32 * (w.val % 2) + l.val) (2 * k + w.val / 2))
            else stS.hbm a
          refine roofWgWP_of_hbmWrite (ownedStoreHbm outPtr bm ti tj k)
            (ownedStoreHbm_disj bm bn ti tj k outPtr hti htj hk hdim)
            privOutStore hbmOutStore ?_ ?_
          · intro w hbmCur hHbmCur
            have hwInv := hS.waves_inv w
            have hw := w.isLt
            have houtBound : ∀ l : Fin 32,
                4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + ti * 64 +
                  (32 * (w.val % 2) + l.val)) < 2 ^ 32 := by
              intro l; have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
                htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim); omega
            have houtOff32 : ∀ l : Fin 32,
                ((((BitVec.ofNat 32 (ti * 64) +
                    ((BitVec.ofNat 32 (tj * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bm))) +
                    BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32))) =
                  BitVec.ofNat 32 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val)))) :=
              fun l => bv32_tile_off32 (tj * 64) (2 * k + w.val / 2) (64 * bm) (ti * 64)
                (32 * (w.val % 2) + l.val) (houtBound l)
            have houtOff : ∀ l : Fin 32,
                ((((BitVec.ofNat 32 (ti * 64) +
                    ((BitVec.ofNat 32 (tj * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bm))) +
                    BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32)).zeroExtend 64) =
                  BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val)))) :=
              fun l => bv32_tile_off_to64 (tj * 64) (2 * k + w.val / 2) (64 * bm) (ti * 64)
                (32 * (w.val % 2) + l.val) (houtBound l)
            have hswBv : ∀ l : Fin 32,
                (((BitVec.ofNat 32 (32 * (w.val % 2) + l.val) <<< ((6#32).toNat % 32)) +
                    (BitVec.ofNat 32 (2 * k + w.val / 2) ^^^
                      (31#32 &&& BitVec.ofNat 32 (32 * (w.val % 2) + l.val)))) <<< ((2#32).toNat % 32)) =
                  BitVec.ofNat 32 (4 * swiz64 (32 * (w.val % 2) + l.val) (2 * k + w.val / 2)) :=
              fun l => bv32_swiz64_bv (by have := l.isLt; omega) (by omega)
            have hswNat : ∀ l : Fin 32,
                (((BitVec.ofNat 32 (32 * (w.val % 2) + l.val) <<< ((6#32).toNat % 32)) +
                    (BitVec.ofNat 32 (2 * k + w.val / 2) ^^^
                      (31#32 &&& BitVec.ofNat 32 (32 * (w.val % 2) + l.val)))) <<< ((2#32).toNat % 32)).toNat =
                  4 * swiz64 (32 * (w.val % 2) + l.val) (2 * k + w.val / 2) :=
              fun l => bv32_swiz64_toNat (by have := l.isLt; omega) (by omega)
            have hldsVal : ∀ l : Fin 32,
                stS.lds (((BitVec.ofNat 32 (32 * (w.val % 2) + l.val) <<< ((6#32).toNat % 32)) +
                    (BitVec.ofNat 32 (2 * k + w.val / 2) ^^^
                      (31#32 &&& BitVec.ofNat 32 (32 * (w.val % 2) + l.val)))) <<< ((2#32).toNat % 32)).toNat =
                  hbmInit (inCellAddr64 inPtr bn ti tj (32 * (w.val % 2) + l.val) (2 * k + w.val / 2)) := by
              intro l
              rw [hswNat l, hS.lds_eq]
              exact hN.lds_rows _ _ (by have := l.isLt; omega) (by omega)
            roof_bv_exec [hwInv.s6, hwInv.s7, hwInv.s8, hwInv.s10, hwInv.s11, hwInv.s14, hwInv.s15,
              hwInv.v0, hwInv.v1, hwInv.v6, bv32_lshl1_add_woff hk w, houtOff, hswNat]
            refine ⟨?_, ?_, ?_, ?_⟩
            · roof_bv_peel
            · intro a ha
              have ha' : ∀ l : Fin 32,
                  outPtr + BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
                    (ti * 64 + (32 * (w.val % 2) + l.val)))) ≠ a := by
                intro l heq
                exact ha ⟨l, heq.symm⟩
              roof_mem_frame [ha']
            · apply BvWavePriv.ext_fields
              · dsimp only [privOutStore]; roof_bv_peel
              · funext l reg
                dsimp only [privOutStore, privOfWaveState, waveView]
                split_ifs with hr7 hr8 hr3 hr5 hr2
                · subst hr7; roof_bv_peel
                · subst hr8; roof_bv_peel; exact bv32_and31_eq (by have := l.isLt; have := w.isLt; omega)
                · subst hr3; roof_bv_peel; exact hswBv l
                · subst hr5; roof_bv_peel; roof_bv_simp [hS.lds_eq]; exact hN.lds_rows _ _ (by have := l.isLt; omega) (by omega)
                · subst hr2; roof_bv_peel; exact houtOff32 l
                · roof_bv_peel
              · dsimp only [privOutStore]; roof_bv_peel
              · dsimp only [privOutStore]; roof_bv_peel
            · intro a ⟨l₀, hl₀⟩
              subst hl₀
              dsimp only [hbmOutStore]
              have hEx : ∃ l : Fin 32,
                  outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l₀.val) =
                  outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) :=
                ⟨l₀, rfl⟩
              split_ifs
              have hch := Classical.choose_spec hEx
              set l₁ := Classical.choose hEx
              have hlEq : l₀ = l₁ := outCellAddr64_inj outPtr bm ti tj (2 * k + w.val / 2) w houtBound l₀ l₁ hch
              have hInj : ∀ l₁ l₂ : Fin 32,
                  outPtr + BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
                    (ti * 64 + (32 * (w.val % 2) + l₁.val)))) =
                  outPtr + BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
                    (ti * 64 + (32 * (w.val % 2) + l₂.val)))) →
                  l₁ = l₂ :=
                fun l₁ l₂ heq => outCellAddr64_inj outPtr bm ti tj (2 * k + w.val / 2) w houtBound l₁ l₂ heq
              rw [← hlEq]
              dsimp only [outCellAddr64]
              rw [bvWriteLanes_eq_of_inj hbmCur _ _ hInj l₀, hS.lds_eq]
              exact hN.lds_rows _ _ (by have := l₀.isLt; omega) (by omega)
          · intro outHbm hIn hUn
            refine ⟨hS.lds_eq, fun w => ?_, fun r c hr hc => ?_, fun a ha => ?_⟩
            · have hwInv := hS.waves_inv w
              refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              all_goals dsimp only [bumpAllWavesIter, privOutStore, setAllWavesScc]
              · simp [hwInv.s6]
              · simp [hwInv.s7]
              · simp [hwInv.s8]
              · simp [hwInv.s10]
              · simp [hwInv.s11]
              · simp [hwInv.s14]; roof_bv_word
              · simp [hwInv.s15]
              · intro l; exact hwInv.v0 l
              · intro l; exact hwInv.v1 l
              · intro l; exact hwInv.v6 l
            · dsimp only [bumpAllWavesIter, setAllWavesScc]
              by_cases hclt : c < 2 * k
              · have hnot : ∀ w : Fin 4, ¬ ownedStoreHbm outPtr bm ti tj k w
                    (outCellAddr64 outPtr bm ti tj c r) := by
                  intro w ⟨l, heq⟩
                  have hw := w.isLt; have hl := l.isLt
                  have hltA : 4 * ((tj * 64 + c) * (64 * bm) + ti * 64 + r) < 2 ^ 32 := by
                    have := tile_cell_lt_2p32 bn bm tj ti c r htj hti (by omega) hr
                      (by rw [Nat.mul_comm]; exact hdim); omega
                  have hltB : 4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + ti * 64 +
                      (32 * (w.val % 2) + l.val)) < 2 ^ 32 := by
                    have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
                      htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim); omega
                  simp only [outCellAddr64] at heq
                  have heq' := bv64_add_left_cancel heq
                  have hn := congrArg BitVec.toNat heq'
                  simp only [BitVec.toNat_ofNat] at hn
                  have hlt64A : 4 * ((tj * 64 + c) * (64 * bm) + (ti * 64 + r)) < 2 ^ 64 := by omega
                  have hlt64B : 4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
                      (ti * 64 + (32 * (w.val % 2) + l.val))) < 2 ^ 64 := by omega
                  rw [Nat.mod_eq_of_lt hlt64A, Nat.mod_eq_of_lt hlt64B] at hn
                  have hdiv : (tj * 64 + c) * (64 * bm) + (ti * 64 + r) =
                      (tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
                        (ti * 64 + (32 * (w.val % 2) + l.val)) := by omega
                  have hneC : tj * 64 + c < tj * 64 + (2 * k + w.val / 2) := by omega
                  have hm := Nat.mul_le_mul_right (64 * bm) hneC
                  have hm' : (tj * 64 + c + 1) * (64 * bm) =
                      (tj * 64 + c) * (64 * bm) + 64 * bm := by simp [Nat.add_mul]
                  rw [hm'] at hm
                  omega
                rw [hUn _ hnot]
                exact hS.hbm_cols r c hr hclt
              · have hceq : c = 2 * k ∨ c = 2 * k + 1 := by omega
                let w : Fin 4 := ⟨2 * (c - 2 * k) + r / 32, by omega⟩
                let l : Fin 32 := ⟨r % 32, by omega⟩
                have hwval : 2 * k + w.val / 2 = c := by dsimp [w]; omega
                have hlval : 32 * (w.val % 2) + l.val = r := by dsimp [w, l]; omega
                have hmem : ownedStoreHbm outPtr bm ti tj k w (outCellAddr64 outPtr bm ti tj c r) :=
                  ⟨l, by rw [hwval, hlval]⟩
                rw [hIn w _ hmem]
                dsimp only [hbmOutStore]
                have hEx : ∃ l' : Fin 32, outCellAddr64 outPtr bm ti tj c r =
                    outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l'.val) :=
                  ⟨l, by rw [hwval, hlval]⟩
                split_ifs
                have hch := Classical.choose_spec hEx
                set l' := Classical.choose hEx
                have houtBound : ∀ l₀ : Fin 32,
                    4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + ti * 64 +
                      (32 * (w.val % 2) + l₀.val)) < 2 ^ 32 := by
                  intro l₀; have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w.val / 2)
                    (32 * (w.val % 2) + l₀.val) htj hti (by omega) (by omega)
                    (by rw [Nat.mul_comm]; exact hdim); omega
                have heq0 : outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) =
                    outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l'.val) :=
                  Eq.trans (congr (congrArg (outCellAddr64 outPtr bm ti tj) hwval) hlval) hch
                have hlEq := outCellAddr64_inj outPtr bm ti tj (2 * k + w.val / 2) w houtBound l l' heq0
                rw [← hlEq, hwval, hlval]
            · dsimp only [bumpAllWavesIter, setAllWavesScc]
              have hnot : ∀ w : Fin 4, ¬ ownedStoreHbm outPtr bm ti tj k w a := by
                intro w ⟨l, heq⟩
                exact ha (32 * (w.val % 2) + l.val) (2 * k + w.val / 2) (by have := l.isLt; omega)
                  (by have := w.isLt; omega) heq
              rw [hUn a hnot]
              exact hS.hbm_frame a (fun r c hr hc => ha r c hr (by omega))
        · intro stF hS w
          rw [(hS.waves_inv w).s14, (hS.waves_inv w).s15, BitVec.lt_def]
          decide
        · intro stF hS
          refine ⟨fun r c => ?_, fun a ha => ?_⟩
          · exact hS.hbm_cols r.val c.val r.isLt c.isLt
          · exact hS.hbm_frame a (fun r c hr hc heq => ha ⟨⟨c, hc⟩, ⟨r, hr⟩, heq⟩)

/-- Proof-carrying `VerifiedKernel` record consumed by `oplean_emit` and `Tests`. -/
def verified : VerifiedKernel where
  kernel := SwizzledTransposeMultiWaveRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 16
  realizeProof := realizable_16waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := @swizzledTranspose64_rdna3_wg_refines_hbm

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiledOptimized` (after verified fallthrough
elision) is hazard-free (`CfgSafe`). -/
theorem compiledOptimized_cfgSafe : CfgSafe verified.compiledOptimized.toSbCfg :=
  verified.compiledOptimized_cfgSafe

/-- Machine-checked schedule-universal refinement on fallthrough-elided `verified.compiledOptimized`. -/
theorem swizzledTranspose64_rdna3_opt_wg_refines_hbm
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (wgZ : BitVec 32)
    (_hbm_pos : 0 < bm) (_hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := mkKernarg inPtr outPtr (BitVec.ofNat 32 (64 * bm)) (BitVec.ofNat 32 (64 * bn))
    let st₀ := abiInitBvWorkgroupState 4 32 SwizzledTransposeMultiWaveRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    ∃ stF : BvWorkgroupState 4 32,
      BvWgFallthroughExec verified.compiledOptimized st₀ stF ∧
      (∀ r c : Fin 64,
        stF.hbm (outCellAddr64 outPtr bm ti tj c.val r.val) =
          hbmInit (inCellAddr64 inPtr bn ti tj r.val c.val)) ∧
      (∀ a : BitVec 64, ¬ tileOutAddrs64 bm outPtr ti tj a → stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hexec, hres, hframe⟩ :=
    swizzledTranspose64_rdna3_wg_refines_hbm bm bn ti tj inPtr outPtr wgZ
      _hbm_pos _hbn_pos hti htj hdim hbmInit
  exact ⟨stF, (verified.compiledOptimized_bvWgExec_iff _ stF).mp hexec, hres, hframe⟩

end SwizzledTransposeMultiWaveRdna3

end OpLean.Examples
