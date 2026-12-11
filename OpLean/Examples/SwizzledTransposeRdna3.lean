/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Syntax
public import OpLean.Lang.Tactic
public import OpLean.Lang.MachineSem
public import OpLean.Lang.BitVecMachineSem
public import OpLean.Lang.CompileSemSound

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

namespace OpLean.Examples

open OpLean
open OpLean.AMDGPU
open OpLean.Lang
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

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

omit [OpLean.Lang.HwFp] in
/-- Sound AMDGPU CFG scoreboard safety across ABI loads, both loops, barrier, and `wait_vs 0`. -/
theorem sync_safe :
    GSyncTripleArch "gfx1100" emptyAbs SwizzledTransposeRdna3.body emptyAbs := by
  roof_sync
  · roof_sync_loop emptyAbs
  · roof_sync
    roof_sync_loop emptyAbs

omit [OpLean.Lang.HwFp] in
/-- Verified resource, alignment, and zero-replay swizzle safety (`gfx1100` Wave32). -/
theorem layout_safe :
    GLayoutSafe gfx1100 SwizzledTransposeRdna3.body := by
  roof_layout using [SwizzledTransposeRdna3.kernel, SwizzledTransposeRdna3.body]

omit [OpLean.Lang.HwFp] in
/-- Verified AMDHSA 24-byte kernarg ABI layout and `(32, 1, 1)` workgroup metadata. -/
theorem abi_valid :
    GAbiValid SwizzledTransposeRdna3.kernel := by
  roof_layout using [SwizzledTransposeRdna3.kernel]

omit [OpLean.Lang.HwFp] in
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

omit [OpLean.Lang.HwFp] in
theorem cost_bound (env : String → Nat) :
    GCostBound env SwizzledTransposeRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [SwizzledTransposeRdna3.body]

/-- Host-side AMDHSA kernarg buffer (`in_ptr`, `out_ptr`, `M`, `N`). -/
@[roof_simps, inline] def mkKernarg (inPtr outPtr : BitVec 64) (m n : BitVec 32) :
    Nat → BitVec 32 :=
  packBvKernarg [(0, .u64 inPtr), (8, .u64 outPtr), (16, .u32 m), (20, .u32 n)]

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

omit [OpLean.Lang.HwFp] in
private lemma xor_lt_32 {a b : Nat} (ha : a < 32) (hb : b < 32) : a ^^^ b < 32 :=
  Nat.xor_lt_two_pow (n := 5) ha hb

omit [OpLean.Lang.HwFp] in
private lemma xor_cancel_right {a b c : Nat} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

omit [OpLean.Lang.HwFp] in
private lemma xor_cancel_left {a b c : Nat} (h : c ^^^ a = c ^^^ b) : a = b := by
  rw [Nat.xor_comm c a, Nat.xor_comm c b] at h
  exact xor_cancel_right h

omit [OpLean.Lang.HwFp] in
/-- Zero LDS bank conflicts across all 32 lanes of Wave32 for both row writes and transposed column reads. -/
theorem rdna3_swizzle_conflict_free (r c : Fin 32) :
    LdsConflictFree32 (fun lane : Fin 32 => 4 * swizzled32 r.val lane.val) ∧
    LdsConflictFree32 (fun lane : Fin 32 => 4 * swizzled32 lane.val c.val) := by
  constructor
  · have hfn : (fun lane : Fin 32 => 4 * swizzled32 r.val lane.val) =
        (fun lane : Fin 32 => 4 * OpLean.swizzledSmemAddr r lane) := by
      funext lane; simp [swizzled32, OpLean.swizzledSmemAddr, Nat.xor_comm]
    rw [hfn]
    exact ldsConflictFree32_swizzled_row r
  · have hfn : (fun lane : Fin 32 => 4 * swizzled32 lane.val c.val) =
        (fun lane : Fin 32 => 4 * OpLean.swizzledSmemAddr lane c) := by
      funext lane; simp [swizzled32, OpLean.swizzledSmemAddr, Nat.xor_comm]
    rw [hfn]
    exact ldsConflictFree32_swizzled_col c

omit [OpLean.Lang.HwFp] in
private lemma bv32_tile_off_to64 (rowBase rowOff stride colBase colOff : Nat)
    (hbound : 4 * ((rowBase + rowOff) * stride + colBase + colOff) < 2 ^ 32) :
    ((((BitVec.ofNat 32 rowBase + BitVec.ofNat 32 rowOff) * BitVec.ofNat 32 stride +
        BitVec.ofNat 32 colBase) + BitVec.ofNat 32 colOff) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (4 * ((rowBase + rowOff) * stride + (colBase + colOff))) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_swizzled_lds_row_eq {k : Nat} (hk : k < 32) (l : Fin 32) :
    ((BitVec.ofNat 32 k <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val)) <<<
      ((2#32).toNat % 32)).toNat = 4 * swizzled32 k l.val := by
  have hl := l.isLt
  have hxor_lt : k ^^^ l.val < 32 := xor_lt_32 hk hl
  roof_bv_word [swizzled32]

omit [OpLean.Lang.HwFp] in
private lemma bv32_swizzled_lds_col_eq {k : Nat} (hk : k < 32) (l : Fin 32) :
    ((BitVec.ofNat 32 l.val <<< ((5#32).toNat % 32) + (BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val)) <<<
      ((2#32).toNat % 32)).toNat = 4 * swizzled32 l.val k := by
  have hl := l.isLt
  have hxor_lt : l.val ^^^ k < 32 := xor_lt_32 hl hk
  rw [show BitVec.ofNat 32 k ^^^ BitVec.ofNat 32 l.val = BitVec.ofNat 32 (l.val ^^^ k) by
    roof_bv_word
    rw [Nat.xor_comm, Nat.mod_eq_of_lt (by omega)]]
  roof_bv_word [swizzled32]

omit [OpLean.Lang.HwFp] in
private lemma lds_row_inj {k : Nat} (_hk : k < 32) :
    ∀ l₁ l₂ : Fin 32, 4 * swizzled32 k l₁.val = 4 * swizzled32 k l₂.val → l₁ = l₂ := by
  intro l₁ l₂ heq
  simp only [swizzled32] at heq
  have h1 : k ^^^ l₁.val = k ^^^ l₂.val := by omega
  exact Fin.ext (xor_cancel_left h1)

omit [OpLean.Lang.HwFp] in
private lemma outCellAddr64_inj (outPtr : BitVec 64) (bm ti tj r : Nat) :
    ∀ c₁ c₂ : Fin 32,
      outCellAddr64 outPtr bm ti tj r c₁.val = outCellAddr64 outPtr bm ti tj r c₂.val → c₁ = c₂ := by
  intro c₁ c₂ heq
  have hc1 := c₁.isLt; have hc2 := c₂.isLt
  simp only [outCellAddr64] at heq
  roof_bv_word at heq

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
    · roof_bv_struct
    · intro k hk stI hInv
      refine ⟨by roof_bv_word [hInv.s14, hInv.s15], ?_⟩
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
      roof_bv_frame hInv
      · intro hrc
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
          · exact hprev (by omega)
          · intro l heq
            rw [hldsOff l] at heq
            have hlt : r < 32 := by omega
            have hl := l.isLt
            simp only [swizzled32] at heq
            have : r ^^^ c.val < 32 := xor_lt_32 hlt c.isLt
            have : k ^^^ l.val < 32 := xor_lt_32 hk hl
            omega
    · intro stN hLInv
      refine ⟨by rw [hLInv.s14, hLInv.s15]; decide, ?_⟩
      roof_bv_exec
      refine roofBvWP_forRange (StoreInv bm bn inPtr outPtr ti tj hbmInit stN.lds) 32 ?_ ?_ ?_
      · roof_bv_struct using [hLInv.s6, hLInv.s7, hLInv.s8, hLInv.s10,
          hLInv.s11, hLInv.s15, hLInv.v0, hLInv.hbm_eq]
      · intro k hk stI hInv
        refine ⟨by roof_bv_word [hInv.s14, hInv.s15], ?_⟩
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
        roof_bv_frame hInv
        · intro hrc
          by_cases hrk : r = k
          · subst hrk
            have hloc : outCellAddr64 outPtr bm ti tj r c.val =
                outPtr + ((((BitVec.ofNat 32 (tj * 32) + BitVec.ofNat 32 r) * BitVec.ofNat 32 (32 * bm) +
                  BitVec.ofNat 32 (ti * 32)) + BitVec.ofNat 32 c.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
              simp only [outCellAddr64, houtOff c]
            rw [hloc, bvWriteLanes_eq_of_inj _ _ _ hOutInj c]
            rw [hldsReadOff c, hLInv.lds_rows c.val ⟨r, hk⟩ c.isLt]
          · rw [bvWriteLanes_outside]
            · exact hprev (by omega)
            · intro l heq
              rw [houtOff l] at heq
              have hr_lt : r < 32 := by omega
              have ht : Tile2DRep 32 32 (32 * bm) (tj * 32) (ti * 32) outPtr := ⟨by omega, by
                have h2p32 : 4 * (32 * bn * (32 * bm)) ≤ 2 ^ 64 := by
                  rw [show 4 * (32 * bn * (32 * bm)) = 4096 * (bm * bn) by ring]
                  omega
                calc 4 * ((tj * 32 + 32) * (32 * bm))
                    ≤ 4 * ((bn * 32) * (32 * bm)) := Nat.mul_le_mul_left 4 (Nat.mul_le_mul_right _ (by omega))
                  _ = 4 * (32 * bn * (32 * bm)) := by ring_nf
                  _ ≤ 2 ^ 64 := h2p32⟩
              exact hrk ((ht.cell_eq_iff hk l.isLt hr_lt c.isLt).mp (by
                simpa [outCellAddr64, tile2DAddr64] using heq)).1.symm
        · intro ha
          have ha' : ∀ l : Fin 32,
              outPtr + BitVec.ofNat 64 (4 * ((tj * 32 + k) * (32 * bm) + (ti * 32 + l.val))) ≠ a := by
            intro l heq
            exact ha k l (by omega) heq.symm
          roof_mem_frame [houtOff, ha', hprev (fun r c hr => ha r c (by omega))]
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

/-- Proof-carrying `VerifiedKernel` record consumed by `oplean_emit` (`gfx1100` Wave32). -/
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
  specProof := @swizzledTranspose_rdna3_bv_refines_hbm

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end SwizzledTransposeRdna3

end OpLean.Examples
