/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Syntax
public import OpLean.Lang.Tactic
public import OpLean.Lang.BitVecMachineSem
public import OpLean.Lang.CompileSemSound

/-!
# Verified Multi-CTA Double-Buffered Ping-Pong RDNA3 WMMA GEMM (`OpLean.Examples.TiledWmmaGemmRdna3`)

Full AMDHSA Wave32 (`gfx1100`, AMD Radeon RX 7900 XT) multi-CTA `16×16×16` BF16→FP32 tensor-core
`v_wmma_f32_16x16x16_bf16` matrix multiplication `C[M, N] = A[M, K] × B[K, N]` (TN layout: `A`
row-major `M×K`, `B` column-major `N×K` / K-contiguous BF16, `C` FP32 row-major `M×N`):
* **Multi-CTA 2D workgroup grid**: `(M/16) × (N/16)` workgroups, 1 Wave32 per workgroup (`block_dim := (32, 1, 1)`),
  using workgroup IDs `(s[2], s[3])` and 40-byte AMDHSA kernarg ABI (`A_ptr`, `B_ptr`, `C_ptr`, `M`, `N`, `K`, `k_loop`).
* **Zero-OOB double-buffered `ping_pong` K-loop** (`K = 32 * (k_loop + 1)`): overlaps `global_load_b128`
  prefetches (`vmcnt(2)`) across `v[8:15]` and `v[16:23]` with XOR-swizzled `b128` LDS staging (`lds = 2048B`,
  two `1024B` buffers) and `v_wmma_f32_16x16x16_bf16`.
* **Machine-checked guarantees (strictly zero-Mathlib)**:
  - `sync_safe`: `GSyncTriple` + `roof_sync_pingpong` certifies `CfgSafe` across unbounded `k_loop`.
  - `layout_safe`, `abi_valid`, `realizable_16waves` (`vgpr := 56`, `16` waves/SIMD on `gfx1100`).
  - `rdna3_wmma_lds_b128_conflict_free`: zero bank conflicts across all 4 Wave32 phases of `ds_*_b128`.
  - `tiledWmmaGemm_rdna3_bv_refines_hbm`: direct IEEE-754 BF16→FP32 machine-code-to-HBM refinement over
    `BvCfgExec TiledWmmaGemmRdna3.compiled` for arbitrary multi-CTA `(bm, bn, kLoop, ti, tj)` with HBM frame.
-/

@[expose] public section

namespace OpLean.Examples

open OpLean
open OpLean.AMDGPU
open OpLean.Lang
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

roof_kernel TiledWmmaGemmRdna3 (M N K) where
  arch := "gfx1100"
  wavefront := 32
  lds := 2048
  vgpr := 56
  agpr := 0
  sgpr := 32
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 1
    wg_z := 0
    wi_mode := 0
    block_dim := (32, 1, 1)
    kargs [
      ptr_ro "A_ptr" at 0,
      ptr_ro "B_ptr" at 8,
      ptr_rw "C_ptr" at 16,
      arg_u32 "M" at 24,
      arg_u32 "N" at 28,
      arg_u32 "K" at 32,
      arg_u32 "k_loop" at 36
    ]
  }
  body {
    cta_grid "tiled_wmma_gemm_rdna3" ctas (M / 16) * (N / 16) waves 1 {
      ping_pong "k_double_buf" s[20] < s[13] half_trips (K / 32) - 1
        prolog {
          note "fetch_abi_and_tile_coords"
          s_load_x2 s[4:5], s[0:1], off 0
          s_load_x2 s[6:7], s[0:1], off 8
          s_load_x2 s[8:9], s[0:1], off 16
          s_load_x2 s[10:11], s[0:1], off 24
          s_load_x2 s[12:13], s[0:1], off 32
          wait_lgkm 0
          s_lshl s[14], s[2], 4
          s_lshl s[15], s[3], 4
          s_movk s[16], 32
          s_lshl s[17], s[11], 3
          s_movk s[20], 0
          v_and v[1], 15, v[0]
          v_shr v[2], 4, v[0]
          v_add_op v[3], s[15], v[1]
          v_mul_lo v[3], s[12], v[3]
          v_shl v[3], 1, v[3]
          v_lshl_add v[3], v[2], 4, v[3]
          v_add_op v[4], s[14], v[1]
          v_mul_lo v[4], s[12], v[4]
          v_shl v[4], 1, v[4]
          v_lshl_add v[4], v[2], 4, v[4]
          v_xor_op v[5], v[1], v[2]
          v_shl v[5], 4, v[5]
          v_lshl_add v[5], v[2], 8, v[5]
          v_shl v[6], 4, v[1]
          v_xor_op v[7], 1, v[1]
          v_shl v[7], 4, v[7]
          v_and v[40], 0, v[0]
          v_and v[41], 0, v[0]
          v_and v[42], 0, v[0]
          v_and v[43], 0, v[0]
          v_and v[44], 0, v[0]
          v_and v[45], 0, v[0]
          v_and v[46], 0, v[0]
          v_and v[47], 0, v[0]
          global_load v[8:11], addr v[3], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[12:15], addr v[4], saddr s[6:7], off 0 width b128 tx 4 elems 128
          v_add_op v[3], s[16], v[3]
          v_add_op v[4], s[16], v[4]
          global_load v[16:19], addr v[3], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[20:23], addr v[4], saddr s[6:7], off 0 width b128 tx 4 elems 128
        }
        phase0 {
          wait_vm 2
          lds_write addr v[5], v[8:11], off 0 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[5], v[12:15], off 512 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          v_add_op v[3], s[16], v[3]
          v_add_op v[4], s[16], v[4]
          global_load v[8:11], addr v[3], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[12:15], addr v[4], saddr s[6:7], off 0 width b128 tx 4 elems 128
          lds_read v[24:27], addr v[6], off 0 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[7], off 256 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[6], off 512 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[7], off 768 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          wmma v[40:47], v[24:31], v[32:39], v[40:47] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
        }
        phase1 {
          wait_vm 2
          lds_write addr v[5], v[16:19], off 1024 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[5], v[20:23], off 1536 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          v_add_op v[3], s[16], v[3]
          v_add_op v[4], s[16], v[4]
          global_load v[16:19], addr v[3], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[20:23], addr v[4], saddr s[6:7], off 0 width b128 tx 4 elems 128
          lds_read v[24:27], addr v[6], off 1024 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[7], off 1280 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[6], off 1536 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[7], off 1792 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          wmma v[40:47], v[24:31], v[32:39], v[40:47] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
        }
        epilog {
          wait_vm 2
          lds_write addr v[5], v[8:11], off 0 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[5], v[12:15], off 512 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          lds_read v[24:27], addr v[6], off 0 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[7], off 256 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[6], off 512 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[7], off 768 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          wmma v[40:47], v[24:31], v[32:39], v[40:47] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wait_vm 0
          lds_write addr v[5], v[16:19], off 1024 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[5], v[20:23], off 1536 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          lds_read v[24:27], addr v[6], off 1024 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[7], off 1280 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[6], off 1536 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[7], off 1792 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          wmma v[40:47], v[24:31], v[32:39], v[40:47] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          v_add_op v[48], s[15], v[2]
          v_mul_lo v[48], s[11], v[48]
          v_add_op v[49], s[14], v[1]
          v_add_op v[50], v[48], v[49]
          v_shl v[51], 2, v[50]
          global_store v[40], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          v_add_op v[51], s[17], v[51]
          global_store v[41], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          v_add_op v[51], s[17], v[51]
          global_store v[42], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          v_add_op v[51], s[17], v[51]
          global_store v[43], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          v_add_op v[51], s[17], v[51]
          global_store v[44], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          v_add_op v[51], s[17], v[51]
          global_store v[45], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          v_add_op v[51], s[17], v[51]
          global_store v[46], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          v_add_op v[51], s[17], v[51]
          global_store v[47], addr v[51], saddr s[8:9], off 0 width b32 tx 1 elems 32
          wait_vs 0
          wait_vm 0
        }
    }
  }

namespace TiledWmmaGemmRdna3

/-- Ping-pong even invariant: both even (`v[8:11]`, `v[12:15]`) and odd (`v[16:19]`, `v[20:23]`)
global `b128` tile prefetches are in flight (`vmcnt = 4`), newest-first in `vm`. -/
def ppInv0 : AbsScoreboard :=
  { vm := ⟨[⟨[20, 21, 22, 23], false, false, []⟩,
            ⟨[16, 17, 18, 19], false, false, []⟩,
            ⟨[12, 13, 14, 15], false, false, []⟩,
            ⟨[8, 9, 10, 11], false, false, []⟩], emptyAbsSlot⟩
    lgkm := emptyAbsQueue }

/-- Ping-pong mid-loop invariant after `phase0`: `v[16:23]` (older) plus newly prefetched even tile
`v[8:15]` (newest) are in flight (`vmcnt = 4`). -/
def ppInv1 : AbsScoreboard :=
  { vm := ⟨[⟨[12, 13, 14, 15], false, false, []⟩,
            ⟨[8, 9, 10, 11], false, false, []⟩,
            ⟨[20, 21, 22, 23], false, false, []⟩,
            ⟨[16, 17, 18, 19], false, false, []⟩], emptyAbsSlot⟩
    lgkm := emptyAbsQueue }

omit [OpLean.Lang.HwFp] in
/-- Sound AMDGPU CFG scoreboard safety across double-buffered `ping_pong` K-loop and `wait_vs 0`. -/
theorem sync_safe :
    GSyncTripleArch "gfx1100" emptyAbs TiledWmmaGemmRdna3.body emptyAbs := by
  roof_sync
  roof_sync_pingpong ppInv0, ppInv1

omit [OpLean.Lang.HwFp] in
/-- Verified resource, alignment, and operand-encoding safety for `gfx1100` Wave32 WMMA. -/
theorem layout_safe :
    GLayoutSafe gfx1100 TiledWmmaGemmRdna3.body := by
  roof_layout using [TiledWmmaGemmRdna3.kernel, TiledWmmaGemmRdna3.body]

omit [OpLean.Lang.HwFp] in
/-- Verified AMDHSA 40-byte kernarg ABI layout and `(32, 1, 1)` workgroup metadata. -/
theorem abi_valid :
    GAbiValid TiledWmmaGemmRdna3.kernel := by
  roof_layout using [TiledWmmaGemmRdna3.kernel]

omit [OpLean.Lang.HwFp] in
/-- Certified `16`-wave/SIMD occupancy (`vgpr := 56`, `sgpr := 32`, `agpr := 0` on `gfx1100` Wave32). -/
theorem realizable_16waves :
    GRealizable TiledWmmaGemmRdna3.kernel 16 := by
  roof_layout using [TiledWmmaGemmRdna3.kernel, TiledWmmaGemmRdna3.body]

/-- Parametric per-grid `HardwareCost` exact model derived from the ping-pong AST. -/
def costModel (env : String → Nat) : HardwareCost :=
  let nCtas := (env "M" / 16) * (env "N" / 16)
  let kHalf := env "K" / 32 - 1
  { hbmReadElems := nCtas * (1 * (512 + kHalf * 512))
    hbmWriteElems := nCtas * (1 * 256)
    hbmTransactions := nCtas * (1 * (24 + kHalf * 16))
    smemExtraReplays := 0
    flops := nCtas * (1 * (18816 + kHalf * 16640))
    syncBarriers := 2 + kHalf * 2
    span := 66 + kHalf * 24 }

omit [OpLean.Lang.HwFp] in
theorem cost_bound (env : String → Nat) :
    GCostBound env TiledWmmaGemmRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [TiledWmmaGemmRdna3.body]
  all_goals (
    simp only [Nat.add_zero, Nat.zero_add, Nat.one_mul, Nat.reduceAdd, Nat.reduceMul]
    first | omega | (apply Nat.mul_le_mul_left; omega))

/-- Host-side AMDHSA kernarg buffer (`A_ptr`, `B_ptr`, `C_ptr`, `M`, `N`, `K`, `k_loop`). -/
@[roof_simps, inline] def mkKernarg (aPtr bPtr cPtr : BitVec 64)
    (m n k kLoop : BitVec 32) : Nat → BitVec 32 :=
  packBvKernarg
    [(0, .u64 aPtr), (8, .u64 bPtr), (16, .u64 cPtr),
     (24, .u32 m), (28, .u32 n), (32, .u32 k), (36, .u32 kLoop)]

/-- Byte address of output `C[row, col]` (`FP32` row-major matrix of width `stride` at `cPtr`). -/
@[inline] def cCellAddr64 (cPtr : BitVec 64) (stride row col : Nat) : BitVec 64 :=
  cPtr + BitVec.ofNat 64 (4 * (row * stride + col))

/-- Output address footprint set of CTA `(ti, tj)` (`16×16` C tile). -/
def cTileAddrs64 (stride : Nat) (cPtr : BitVec 64) (ti tj : Nat) (a : BitVec 64) : Prop :=
  ∃ row col : Fin 16, a = cCellAddr64 cPtr stride (ti * 16 + row.val) (tj * 16 + col.val)

-- ---------------------------------------------------------------------------
-- XOR-Swizzled Wave32 `b128` LDS Conflict-Free Proof (Zero-Mathlib)
-- ---------------------------------------------------------------------------

/-- Swizzled LDS write byte address (`baseOff + 256*h + 16*(r ^^^ h)`). -/
@[inline] def swizWriteByte (baseOff : Nat) (l : Fin 32) : Nat :=
  baseOff + 256 * (l.val / 16) + 16 * ((l.val % 16) ^^^ (l.val / 16))

/-- Swizzled LDS read byte address for Wave32 `h = 0` rows (`baseOff + 16*r`). -/
@[inline] def swizReadLoByte (baseOff : Nat) (l : Fin 32) : Nat :=
  baseOff + 16 * (l.val % 16)

/-- Swizzled LDS read byte address for Wave32 `h = 1` rows (`baseOff + 256 + 16*(r ^^^ 1)`). -/
@[inline] def swizReadHiByte (baseOff : Nat) (l : Fin 32) : Nat :=
  baseOff + 256 + 16 * ((l.val % 16) ^^^ 1)

/-- Effective 32-bank map for phase `p ∈ 0..3` of a Wave32 `ds_*_b128` instruction
(8 lanes per phase × 4 consecutive 4-byte dwords, given byte addresses `byteAddrs`). -/
@[inline] def ldsPhaseBanks32_b128 (byteAddrs : Fin 32 → Nat) (p : Fin 4) (j : Fin 32) : Fin 32 :=
  bankOf (byteAddrs ⟨p.val * 8 + j.val / 4, by omega⟩ / 4 + j.val % 4)

omit [OpLean.Lang.HwFp] in
private lemma xor_lt_16 {a b : Nat} (ha : a < 16) (hb : b < 16) : a ^^^ b < 16 :=
  Nat.xor_lt_two_pow (n := 4) ha hb

omit [OpLean.Lang.HwFp] in
private lemma xor_cancel_right {a b c : Nat} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

omit [OpLean.Lang.HwFp] in
private lemma swizPhaseDiv (p : Fin 4) (j : Fin 32) :
    (p.val * 8 + j.val / 4) / 16 = p.val / 2 := by
  have := p.isLt; have := j.isLt; omega

omit [OpLean.Lang.HwFp] in
private lemma swizPhaseMod (p : Fin 4) (j : Fin 32) :
    (p.val * 8 + j.val / 4) % 16 = (p.val % 2) * 8 + j.val / 4 := by
  have := p.isLt; have := j.isLt; omega

omit [OpLean.Lang.HwFp] in
private lemma bank_inj_of_dword_formula (k : Nat) (hk : k % 32 = 0)
    (b1 b2 c1 c2 : Nat) (hb1 : b1 < 8) (hb2 : b2 < 8) (hc1 : c1 < 4) (hc2 : c2 < 4)
    (h : (k + 4 * b1 + c1) % 32 = (k + 4 * b2 + c2) % 32) :
    b1 = b2 ∧ c1 = c2 := by
  have hdiv1 : (k + 4 * b1 + c1) % 32 = (4 * b1 + c1) := by omega
  have hdiv2 : (k + 4 * b2 + c2) % 32 = (4 * b2 + c2) := by omega
  omega

omit [OpLean.Lang.HwFp] in
private lemma bit3_xor_lt2 (a : Fin 2) (b : Fin 8) (c : Fin 2) :
    ((a.val * 8 + b.val) ^^^ c.val) / 8 = a.val := by
  revert a b c
  decide

omit [OpLean.Lang.HwFp] in
private lemma bit3_xor_lt2_of_nat (a b c : Nat) (ha : a < 2) (hb : b < 8) (hc : c < 2) :
    ((a * 8 + b) ^^^ c) / 8 = a :=
  bit3_xor_lt2 ⟨a, ha⟩ ⟨b, hb⟩ ⟨c, hc⟩

omit [OpLean.Lang.HwFp] in
/-- Zero LDS bank conflicts across ALL 4 Wave32 hardware phases (`8` lanes × `4` dwords) for:
* XOR-swizzled `ds_write_b128` (`swizWriteByte`),
* replicated `ds_read_b128` (`h = 0`, `swizReadLoByte`), and
* replicated XOR-deswizzled `ds_read_b128` (`h = 1`, `swizReadHiByte`)
whenever `baseOff` is 128-byte aligned (`0`, `512`, `1024`, `1536`). -/
theorem rdna3_wmma_lds_b128_conflict_free (baseOff : Nat) (halign : baseOff % 128 = 0)
    (p : Fin 4) :
    isConflictFree (ldsPhaseBanks32_b128 (swizWriteByte baseOff) p) ∧
    isConflictFree (ldsPhaseBanks32_b128 (swizReadLoByte baseOff) p) ∧
    isConflictFree (ldsPhaseBanks32_b128 (swizReadHiByte baseOff) p) := by
  have hb32 : (baseOff / 4) % 32 = 0 := by omega
  have hsame : ∀ k1 k2, k1 % 32 = 0 → k2 % 32 = 0 →
      ∀ u1 u2 c1 c2, u1 < 8 → u2 < 8 → c1 < 4 → c2 < 4 →
      (k1 + 4 * u1 + c1) % 32 = (k2 + 4 * u2 + c2) % 32 → u1 = u2 ∧ c1 = c2 := by
    intro k1 k2 hk1 hk2 u1 u2 c1 c2 hu1 hu2 hc1 hc2 he
    have : (k1 + 4 * u1 + c1) % 32 = 4 * u1 + c1 := by omega
    have : (k2 + 4 * u2 + c2) % 32 = 4 * u2 + c2 := by omega
    omega
  refine ⟨?_, ?_, ?_⟩
  · intro j₁ j₂ heq
    have hv := congrArg Fin.val heq
    unfold ldsPhaseBanks32_b128 bankOf swizWriteByte at hv
    dsimp only at hv
    rw [swizPhaseDiv p j₁, swizPhaseDiv p j₂, swizPhaseMod p j₁, swizPhaseMod p j₂] at hv
    have hx1 : ((p.val % 2) * 8 + j₁.val / 4) ^^^ (p.val / 2) < 16 :=
      xor_lt_16 (by have := p.isLt; have := j₁.isLt; omega) (by have := p.isLt; omega)
    have hx2 : ((p.val % 2) * 8 + j₂.val / 4) ^^^ (p.val / 2) < 16 :=
      xor_lt_16 (by have := p.isLt; have := j₂.isLt; omega) (by have := p.isLt; omega)
    have hrw : ∀ q, ((baseOff + 256 * (p.val / 2) + 16 * q) / 4) = baseOff / 4 + 64 * (p.val / 2) + 4 * q := by
      intro q; omega
    rw [hrw, hrw] at hv
    have hxMod1 : (((p.val % 2) * 8 + j₁.val / 4) ^^^ (p.val / 2)) % 8 < 8 := Nat.mod_lt _ (by decide)
    have hxMod2 : (((p.val % 2) * 8 + j₂.val / 4) ^^^ (p.val / 2)) % 8 < 8 := Nat.mod_lt _ (by decide)
    have hmul : (baseOff / 4 + 64 * (p.val / 2) + 4 * (((p.val % 2) * 8 + j₁.val / 4) ^^^ (p.val / 2)) + j₁.val % 4) =
        ((baseOff / 4 + 64 * (p.val / 2) + 32 * ((((p.val % 2) * 8 + j₁.val / 4) ^^^ (p.val / 2)) / 8)) +
          4 * ((((p.val % 2) * 8 + j₁.val / 4) ^^^ (p.val / 2)) % 8) + j₁.val % 4) := by omega
    have hmul2 : (baseOff / 4 + 64 * (p.val / 2) + 4 * (((p.val % 2) * 8 + j₂.val / 4) ^^^ (p.val / 2)) + j₂.val % 4) =
        ((baseOff / 4 + 64 * (p.val / 2) + 32 * ((((p.val % 2) * 8 + j₂.val / 4) ^^^ (p.val / 2)) / 8)) +
          4 * ((((p.val % 2) * 8 + j₂.val / 4) ^^^ (p.val / 2)) % 8) + j₂.val % 4) := by omega
    have hj₁ := j₁.isLt; have hj₂ := j₂.isLt; have hp4 := p.isLt
    rw [hmul, hmul2] at hv
    obtain ⟨hmodXor, hcEq⟩ := hsame _ _ (by omega) (by omega) _ _ (j₁.val % 4) (j₂.val % 4)
      hxMod1 hxMod2 (by omega) (by omega) hv
    have hxBit3_1 := bit3_xor_lt2_of_nat (p.val % 2) (j₁.val / 4) (p.val / 2) (by omega) (by omega) (by omega)
    have hxBit3_2 := bit3_xor_lt2_of_nat (p.val % 2) (j₂.val / 4) (p.val / 2) (by omega) (by omega) (by omega)
    have hxEq : ((p.val % 2) * 8 + j₁.val / 4) ^^^ (p.val / 2) =
        ((p.val % 2) * 8 + j₂.val / 4) ^^^ (p.val / 2) := by omega
    have hArg := xor_cancel_right hxEq
    exact Fin.ext (by omega)
  · intro j₁ j₂ heq
    have hv := congrArg Fin.val heq
    unfold ldsPhaseBanks32_b128 bankOf swizReadLoByte at hv
    dsimp only at hv
    rw [swizPhaseMod p j₁, swizPhaseMod p j₂] at hv
    have hj₁ := j₁.isLt; have hj₂ := j₂.isLt
    have hmul1 : (baseOff + 16 * ((p.val % 2) * 8 + j₁.val / 4)) / 4 + j₁.val % 4 =
        (baseOff / 4 + 32 * (p.val % 2)) + 4 * (j₁.val / 4) + j₁.val % 4 := by omega
    have hmul2 : (baseOff + 16 * ((p.val % 2) * 8 + j₂.val / 4)) / 4 + j₂.val % 4 =
        (baseOff / 4 + 32 * (p.val % 2)) + 4 * (j₂.val / 4) + j₂.val % 4 := by omega
    rw [hmul1, hmul2] at hv
    obtain ⟨hq, hc⟩ := bank_inj_of_dword_formula (baseOff / 4 + 32 * (p.val % 2)) (by omega)
      (j₁.val / 4) (j₂.val / 4) (j₁.val % 4) (j₂.val % 4) (by omega) (by omega) (by omega) (by omega) hv
    exact Fin.ext (by omega)
  · intro j₁ j₂ heq
    have hv := congrArg Fin.val heq
    unfold ldsPhaseBanks32_b128 bankOf swizReadHiByte at hv
    dsimp only at hv
    rw [swizPhaseMod p j₁, swizPhaseMod p j₂] at hv
    have hj₁ := j₁.isLt; have hj₂ := j₂.isLt
    have hxBit3_1 := bit3_xor_lt2_of_nat (p.val % 2) (j₁.val / 4) 1 (by omega) (by omega) (by omega)
    have hxBit3_2 := bit3_xor_lt2_of_nat (p.val % 2) (j₂.val / 4) 1 (by omega) (by omega) (by omega)
    have hmul1 : (baseOff + 256 + 16 * (((p.val % 2) * 8 + j₁.val / 4) ^^^ 1)) / 4 + j₁.val % 4 =
        (baseOff / 4 + 64 + 32 * (p.val % 2)) + 4 * ((((p.val % 2) * 8 + j₁.val / 4) ^^^ 1) % 8) + j₁.val % 4 := by omega
    have hmul2 : (baseOff + 256 + 16 * (((p.val % 2) * 8 + j₂.val / 4) ^^^ 1)) / 4 + j₂.val % 4 =
        (baseOff / 4 + 64 + 32 * (p.val % 2)) + 4 * ((((p.val % 2) * 8 + j₂.val / 4) ^^^ 1) % 8) + j₂.val % 4 := by omega
    rw [hmul1, hmul2] at hv
    obtain ⟨hmodEq, hcEq⟩ := bank_inj_of_dword_formula (baseOff / 4 + 64 + 32 * (p.val % 2)) (by omega)
      ((((p.val % 2) * 8 + j₁.val / 4) ^^^ 1) % 8) ((((p.val % 2) * 8 + j₂.val / 4) ^^^ 1) % 8)
      (j₁.val % 4) (j₂.val % 4) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) (by omega) (by omega) hv
    have hxEq : ((p.val % 2) * 8 + j₁.val / 4) ^^^ 1 =
        ((p.val % 2) * 8 + j₂.val / 4) ^^^ 1 := by omega
    have hArg := xor_cancel_right hxEq
    exact Fin.ext (by omega)

-- ---------------------------------------------------------------------------
-- BitVec 32/64 Address, Swizzle & Sum-Splitting Lemmas
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
private lemma bv32_mask15_eq (l : Fin 32) :
    (15#32 &&& BitVec.ofNat 32 l.val) = BitVec.ofNat 32 (l.val % 16) := by
  have := l.isLt
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_shr4_eq (l : Fin 32) :
    (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32)) = BitVec.ofNat 32 (l.val / 16) := by
  have := l.isLt
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_swiz_write_bv (l : Fin 32) :
    (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((8#32).toNat % 32)) +
      (((15#32 &&& BitVec.ofNat 32 l.val) ^^^ (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32))) <<<
        ((4#32).toNat % 32)) =
      BitVec.ofNat 32 (swizWriteByte 0 l) := by
  have hl := l.isLt
  have hx : l.val % 16 ^^^ l.val / 16 < 16 := xor_lt_16 (by omega) (by omega)
  roof_bv_word [swizWriteByte]

omit [OpLean.Lang.HwFp] in
private lemma bv32_swiz_read_lo_bv (l : Fin 32) :
    ((15#32 &&& BitVec.ofNat 32 l.val) <<< ((4#32).toNat % 32)) =
      BitVec.ofNat 32 (swizReadLoByte 0 l) := by
  have := l.isLt
  roof_bv_word [swizReadLoByte]

omit [OpLean.Lang.HwFp] in
private lemma bv32_swiz_read_hi_bv (l : Fin 32) :
    ((1#32 ^^^ (15#32 &&& BitVec.ofNat 32 l.val)) <<< ((4#32).toNat % 32)) =
      BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1)) := by
  have hl := l.isLt
  have hx : 1 ^^^ l.val % 16 < 16 := xor_lt_16 (by omega) (by omega)
  have hxcomm : 1 ^^^ l.val % 16 = (l.val % 16) ^^^ 1 := Nat.xor_comm 1 _
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_lt512 (baseOff : Nat) (l : Fin 32) :
    swizWriteByte baseOff l < baseOff + 512 := by
  have hl := l.isLt
  have hx : (l.val % 16) ^^^ (l.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
  unfold swizWriteByte
  omega

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_inj (baseOff : Nat) :
    ∀ l₁ l₂ : Fin 32, ∀ d₁ d₂ : Nat, d₁ < 4 → d₂ < 4 →
      swizWriteByte baseOff l₁ + 4 * d₁ = swizWriteByte baseOff l₂ + 4 * d₂ →
      l₁ = l₂ ∧ d₁ = d₂ := by
  intro l₁ l₂ d₁ d₂ hd1 hd2 heq
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hx1 : (l₁.val % 16) ^^^ (l₁.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
  have hx2 : (l₂.val % 16) ^^^ (l₂.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
  unfold swizWriteByte at heq
  have hdiv : l₁.val / 16 = l₂.val / 16 := by omega
  have hxor : (l₁.val % 16) ^^^ (l₁.val / 16) = (l₂.val % 16) ^^^ (l₂.val / 16) := by omega
  rw [hdiv] at hxor
  have hmod := xor_cancel_right hxor
  exact ⟨Fin.ext (by omega), by omega⟩

omit [OpLean.Lang.HwFp] in
private lemma swizReadLo_eq_write {baseOff : Nat} (l : Fin 32) {d : Nat} (_hd : d < 4) :
    swizReadLoByte baseOff l + 4 * d = swizWriteByte baseOff ⟨l.val % 16, by omega⟩ + 4 * d := by
  have hl := l.isLt
  have hmod16 : (l.val % 16) % 16 = l.val % 16 := Nat.mod_eq_of_lt (by omega)
  have hdiv16 : (l.val % 16) / 16 = 0 := Nat.div_eq_of_lt (by omega)
  simp only [swizReadLoByte, swizWriteByte, hmod16, hdiv16, Nat.mul_zero, Nat.add_zero, Nat.xor_zero]

omit [OpLean.Lang.HwFp] in
private lemma swizReadHi_eq_write {baseOff : Nat} (l : Fin 32) {d : Nat} (_hd : d < 4) :
    swizReadHiByte baseOff l + 4 * d = swizWriteByte baseOff ⟨16 + l.val % 16, by omega⟩ + 4 * d := by
  have hl := l.isLt
  have hmod16 : (16 + l.val % 16) % 16 = l.val % 16 := by omega
  have hdiv16 : (16 + l.val % 16) / 16 = 1 := by omega
  simp only [swizReadHiByte, swizWriteByte, hmod16, hdiv16, Nat.mul_one]

omit [OpLean.Lang.HwFp] in
private lemma bv32_ab_tile0_exact (tileIdx K : Nat) (l : Fin 32)
    (_hKlt : K < 2 ^ 32) (_ht16 : 16 * tileIdx < 2 ^ 32)
    (hProd : K * (tileIdx * 16 + l.val % 16) < 2 ^ 31)
    (hBound : 2 * ((tileIdx * 16 + l.val % 16) * K) + 16 * (l.val / 16) < 2 ^ 32) :
    BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((4#32).toNat % 32) +
      (BitVec.ofNat 32 K * (BitVec.ofNat 32 tileIdx <<< 4 + (15#32 &&& BitVec.ofNat 32 l.val))) <<<
        ((1#32).toNat % 32) =
      BitVec.ofNat 32 (2 * ((tileIdx * 16 + l.val % 16) * K) + 16 * (l.val / 16)) := by
  have hl := l.isLt
  have hProd2 : (K * (tileIdx * 16 + l.val % 16)) * 2 < 2 ^ 32 := by omega
  have hComm : K * (tileIdx * 16 + l.val % 16) = (tileIdx * 16 + l.val % 16) * K := Nat.mul_comm _ _
  roof_bv_word [hComm]

omit [OpLean.Lang.HwFp] in
private lemma ab_step_off (baseOff kTile : Nat) (hB : baseOff + 32 * kTile + 32 < 2 ^ 32) :
    32#32 + BitVec.ofNat 32 (baseOff + 32 * kTile) =
      BitVec.ofNat 32 (baseOff + 32 * (kTile + 1)) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma range_foldl_step16 (f : Nat → Nat) :
    ∀ t : Nat,
      (List.range (16 * t)).foldl (fun s k => s + f k) 0 +
        (List.finRange 16).foldl (fun s (k : Fin 16) => s + f (16 * t + k.val)) 0 =
      (List.range (16 * (t + 1))).foldl (fun s k => s + f k) 0 := by
  intro t
  have hshift : ∀ (l : List (Fin 16)) (init : Nat),
      l.foldl (fun s (k : Fin 16) => s + f (16 * t + k.val)) init =
        init + l.foldl (fun s (k : Fin 16) => s + f (16 * t + k.val)) 0 := by
    intro l
    induction l with
    | nil => intro init; simp
    | cons x xs ih =>
        intro init
        simp only [List.foldl_cons, Nat.zero_add]
        rw [ih (init + f (16 * t + x.val)), ih (f (16 * t + x.val))]
        omega
  have h16 : List.range 16 = (List.finRange 16).map Fin.val := by decide
  have hr : List.range (16 * (t + 1)) = List.range (16 * t) ++
      (List.finRange 16).map (fun k : Fin 16 => 16 * t + k.val) := by
    rw [show 16 * (t + 1) = 16 * t + 16 by omega, List.range_add, h16, List.map_map]
    congr 1
  rw [hr, List.foldl_append, List.foldl_map]
  exact (hshift (List.finRange 16) ((List.range (16 * t)).foldl (fun s k => s + f k) 0)).symm

omit [OpLean.Lang.HwFp] in
private lemma tiled_a_addr_eq (aPtr : BitVec 64) (K kTile ti : Nat) (l : Fin 32) {d : Nat}
    (hBound : 2 * ((ti * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32) :
    aPtr + (BitVec.ofNat 32 (2 * ((ti * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 +
      BitVec.ofNat 64 (4 * d) =
      aPtr + BitVec.ofNat 64 (2 * ((ti * 16 + l.val % 16) * K + (16 * kTile + 8 * (l.val / 16) + 2 * d))) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma tiled_b_addr_eq (bPtr : BitVec 64) (K kTile tj : Nat) (l : Fin 32) {d : Nat}
    (hBound : 2 * ((tj * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32) :
    bPtr + (BitVec.ofNat 32 (2 * ((tj * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 +
      BitVec.ofNat 64 (4 * d) =
      bPtr + BitVec.ofNat 64 (2 * ((tj * 16 + l.val % 16) * K + (16 * kTile + 8 * (l.val / 16) + 2 * d))) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma hbm_a_b128_at (aPtr : BitVec 64) (K kTile ti : Nat) (l : Fin 32)
    (A : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hBound : 2 * ((ti * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hK : 16 * kTile + 16 ≤ K)
    (hA_mem : ∀ (r : Fin 16) (p : Nat), 2 * p + 1 < K →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 16 + r.val) * K + 2 * p))) =
        packBf16Pair (natToBf16Bits (A (ti * 16 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p + 1)))) :
    ∀ d < 4,
      hbmInit (aPtr +
        (BitVec.ofNat 32 (2 * ((ti * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 +
        BitVec.ofNat 64 (4 * d)) =
        packBf16Pair
          (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * kTile + 8 * (l.val / 16) + 2 * d)))
          (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * kTile + 8 * (l.val / 16) + 2 * d + 1))) := by
  intro d hd
  have hl := l.isLt
  rw [tiled_a_addr_eq aPtr K kTile ti l hBound]
  have hp : 2 * (8 * kTile + 4 * (l.val / 16) + d) = 16 * kTile + 8 * (l.val / 16) + 2 * d := by omega
  simpa [hp] using hA_mem ⟨l.val % 16, by omega⟩ (8 * kTile + 4 * (l.val / 16) + d) (by omega)

omit [OpLean.Lang.HwFp] in
private lemma hbm_b_b128_at (bPtr : BitVec 64) (K kTile tj : Nat) (l : Fin 32)
    (B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hBound : 2 * ((tj * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hK : 16 * kTile + 16 ≤ K)
    (hB_mem : ∀ (c : Fin 16) (p : Nat), 2 * p + 1 < K →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 16 + c.val) * K + 2 * p))) =
        packBf16Pair (natToBf16Bits (B (2 * p) (tj * 16 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 16 + c.val)))) :
    ∀ d < 4,
      hbmInit (bPtr +
        (BitVec.ofNat 32 (2 * ((tj * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 +
        BitVec.ofNat 64 (4 * d)) =
        packBf16Pair
          (natToBf16Bits (B (16 * kTile + 8 * (l.val / 16) + 2 * d) (tj * 16 + l.val % 16)))
          (natToBf16Bits (B (16 * kTile + 8 * (l.val / 16) + 2 * d + 1) (tj * 16 + l.val % 16))) := by
  intro d hd
  have hl := l.isLt
  rw [tiled_b_addr_eq bPtr K kTile tj l hBound]
  have hp : 2 * (8 * kTile + 4 * (l.val / 16) + d) = 16 * kTile + 8 * (l.val / 16) + 2 * d := by omega
  simpa [hp] using hB_mem ⟨l.val % 16, by omega⟩ (8 * kTile + 4 * (l.val / 16) + d) (by omega)

-- ---------------------------------------------------------------------------
-- Loop Invariants & Shared LDS->WMMA Helper
-- ---------------------------------------------------------------------------

/-- Ping-pong loop-header invariant after prefetches for K-tiles `2*i` (`v[8:15]`) and `2*i+1` (`v[16:23]`),
with accumulator holding the partial dot product over `k ∈ 0 .. 32*i - 1`. -/
structure PingPongInv (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32) (i : Nat) (st : BvWaveState 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (bvSplitPtr64 aPtr).1
  s5 : st.sgprs 5 = (bvSplitPtr64 aPtr).2
  s6 : st.sgprs 6 = (bvSplitPtr64 bPtr).1
  s7 : st.sgprs 7 = (bvSplitPtr64 bPtr).2
  s8 : st.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : st.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : st.sgprs 11 = BitVec.ofNat 32 (16 * bn)
  s12 : st.sgprs 12 = BitVec.ofNat 32 (32 * (kLoop + 1))
  s13 : st.sgprs 13 = BitVec.ofNat 32 kLoop
  s14 : st.sgprs 14 = BitVec.ofNat 32 (16 * tj)
  s15 : st.sgprs 15 = BitVec.ofNat 32 (16 * ti)
  s16 : st.sgprs 16 = 32#32
  s17 : st.sgprs 17 = BitVec.ofNat 32 (8 * (16 * bn))
  s20 : st.sgprs 20 = BitVec.ofNat 32 i
  v1 : ∀ l : Fin 32, st.vgprs l 1 = BitVec.ofNat 32 (l.val % 16)
  v2 : ∀ l : Fin 32, st.vgprs l 2 = BitVec.ofNat 32 (l.val / 16)
  v3 : ∀ l : Fin 32, st.vgprs l 3 = BitVec.ofNat 32
    (2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 1))
  v4 : ∀ l : Fin 32, st.vgprs l 4 = BitVec.ofNat 32
    (2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 1))
  v5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (swizWriteByte 0 l)
  v6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte 0 l)
  v7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))
  evenA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (8 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i) + 8 * (l.val / 16) + 2 * d + 1)))
  evenB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (12 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i) + 8 * (l.val / 16) + 2 * d) (tj * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i) + 8 * (l.val / 16) + 2 * d + 1) (tj * 16 + l.val % 16)))
  oddA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (16 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1)))
  oddB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (20 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d) (tj * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1) (tj * 16 + l.val % 16)))
  acc : ∀ (l : Fin 32) (ele : Fin 8),
    st.vgprs l (40 + ele.val) = natToF32Bits
      ((List.range (16 * (2 * i))).foldl
        (fun s k => s + A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) 0)

/-- Mid-loop invariant between `phase0` and `phase1`: accumulator updated by K-tile `2*i`, `v[8:15]`
reloaded with next even tile `2*i + 2`. -/
structure PingPongMid (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32) (i : Nat) (st : BvWaveState 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (bvSplitPtr64 aPtr).1
  s5 : st.sgprs 5 = (bvSplitPtr64 aPtr).2
  s6 : st.sgprs 6 = (bvSplitPtr64 bPtr).1
  s7 : st.sgprs 7 = (bvSplitPtr64 bPtr).2
  s8 : st.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : st.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : st.sgprs 11 = BitVec.ofNat 32 (16 * bn)
  s12 : st.sgprs 12 = BitVec.ofNat 32 (32 * (kLoop + 1))
  s13 : st.sgprs 13 = BitVec.ofNat 32 kLoop
  s14 : st.sgprs 14 = BitVec.ofNat 32 (16 * tj)
  s15 : st.sgprs 15 = BitVec.ofNat 32 (16 * ti)
  s16 : st.sgprs 16 = 32#32
  s17 : st.sgprs 17 = BitVec.ofNat 32 (8 * (16 * bn))
  s20 : st.sgprs 20 = BitVec.ofNat 32 i
  v1 : ∀ l : Fin 32, st.vgprs l 1 = BitVec.ofNat 32 (l.val % 16)
  v2 : ∀ l : Fin 32, st.vgprs l 2 = BitVec.ofNat 32 (l.val / 16)
  v3 : ∀ l : Fin 32, st.vgprs l 3 = BitVec.ofNat 32
    (2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 2))
  v4 : ∀ l : Fin 32, st.vgprs l 4 = BitVec.ofNat 32
    (2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 2))
  v5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (swizWriteByte 0 l)
  v6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte 0 l)
  v7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))
  evenA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (8 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d + 1)))
  evenB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (12 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d) (tj * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d + 1) (tj * 16 + l.val % 16)))
  oddA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (16 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1)))
  oddB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (20 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d) (tj * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1) (tj * 16 + l.val % 16)))
  acc : ∀ (l : Fin 32) (ele : Fin 8),
    st.vgprs l (40 + ele.val) = natToF32Bits
      ((List.range (16 * (2 * i + 1))).foldl
        (fun s k => s + A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) 0)

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_zero_add (offBytes : Nat) (l : Fin 32) :
    swizWriteByte 0 l + offBytes = swizWriteByte offBytes l := by
  unfold swizWriteByte; omega

omit [OpLean.Lang.HwFp] in
private lemma swizReadLoByte_zero_add (offBytes : Nat) (l : Fin 32) :
    swizReadLoByte 0 l + offBytes = swizReadLoByte offBytes l := by
  unfold swizReadLoByte; omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizWrite0 (l : Fin 32) :
    (BitVec.ofNat 32 (swizWriteByte 0 l)).toNat = swizWriteByte 0 l := by
  have := swizWriteByte_lt512 0 l
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizWrite (offBytes : Nat) (l : Fin 32) :
    (BitVec.ofNat 32 (swizWriteByte 0 l)).toNat + offBytes = swizWriteByte offBytes l := by
  rw [bv32_toNat_swizWrite0, swizWriteByte_zero_add]

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadLo0 (l : Fin 32) :
    (BitVec.ofNat 32 (swizReadLoByte 0 l)).toNat = swizReadLoByte 0 l := by
  have hl := l.isLt
  have hlt : swizReadLoByte 0 l < 2 ^ 32 := by unfold swizReadLoByte; omega
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadLo (offBytes : Nat) (l : Fin 32) :
    (BitVec.ofNat 32 (swizReadLoByte 0 l)).toNat + offBytes = swizReadLoByte offBytes l := by
  rw [bv32_toNat_swizReadLo0, swizReadLoByte_zero_add]

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadHi_base (l : Fin 32) :
    (BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))).toNat = 16 * ((l.val % 16) ^^^ 1) := by
  have hl := l.isLt
  have hx : (l.val % 16) ^^^ 1 < 16 := xor_lt_16 (by omega) (by decide)
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadHi (baseOff : Nat) (l : Fin 32) :
    (BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))).toNat + (baseOff + 256) = swizReadHiByte baseOff l := by
  rw [bv32_toNat_swizReadHi_base]; unfold swizReadHiByte; omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadHi256 (l : Fin 32) :
    (BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))).toNat + 256 = swizReadHiByte 0 l := by
  simpa [Nat.zero_add] using bv32_toNat_swizReadHi 0 l

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadHi768 (l : Fin 32) :
    (BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))).toNat + 768 = swizReadHiByte (0 + 512) l := by
  simpa using bv32_toNat_swizReadHi (0 + 512) l

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadHi1280 (l : Fin 32) :
    (BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))).toNat + 1280 = swizReadHiByte 1024 l := by
  simpa using bv32_toNat_swizReadHi 1024 l

omit [OpLean.Lang.HwFp] in
private lemma bv32_toNat_swizReadHi1792 (l : Fin 32) :
    (BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))).toNat + 1792 = swizReadHiByte (1024 + 512) l := by
  simpa using bv32_toNat_swizReadHi (1024 + 512) l

/-- Shared Wave32 LDS-write (`A` at `bufBase`, `B` at `bufBase + 512`), 4×`lds_read` (`h = 0, 1`), and
`wmma` accumulator update proof factorized across `phase0`, `phase1`, and both `epilog` tiles. -/
private theorem wmma_step_from_lds
    (A B : Nat → Nat → Nat) (ti tj t bufBase : Nat)
    (hA_val : ∀ (r : Fin 16) (k : Fin 16), A (ti * 16 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 16), B (16 * t + k.val) (tj * 16 + c.val) < 256)
    (hAcc : ∀ (row col : Fin 16),
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 16 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 16 + col.val)) 0 < 2 ^ 24)
    (lds0 : Nat → BitVec 32)
    (valA valB : Fin 32 → Nat → BitVec 32)
    (hValA : ∀ (l : Fin 32) (d : Nat), d < 4 →
      valA l d = packBf16Pair
        (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * t + 8 * (l.val / 16) + 2 * d)))
        (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * t + 8 * (l.val / 16) + 2 * d + 1))))
    (hValB : ∀ (l : Fin 32) (d : Nat), d < 4 →
      valB l d = packBf16Pair
        (natToBf16Bits (B (16 * t + 8 * (l.val / 16) + 2 * d) (tj * 16 + l.val % 16)))
        (natToBf16Bits (B (16 * t + 8 * (l.val / 16) + 2 * d + 1) (tj * 16 + l.val % 16))))
    (vgprs : Fin 32 → Nat → BitVec 32)
    (hA0 : ∀ (r : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨r.val, by omega⟩ (24 + d) =
        (bvWriteLanesNatWidth .b128 (bvWriteLanesNatWidth .b128 lds0 (swizWriteByte bufBase) valA)
          (swizWriteByte (bufBase + 512)) valB)
          (swizReadLoByte bufBase ⟨r.val, by omega⟩ + 4 * d))
    (hA1 : ∀ (r : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨r.val, by omega⟩ (28 + d) =
        (bvWriteLanesNatWidth .b128 (bvWriteLanesNatWidth .b128 lds0 (swizWriteByte bufBase) valA)
          (swizWriteByte (bufBase + 512)) valB)
          (swizReadHiByte bufBase ⟨r.val, by omega⟩ + 4 * d))
    (hB0 : ∀ (c : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨c.val, by omega⟩ (32 + d) =
        (bvWriteLanesNatWidth .b128 (bvWriteLanesNatWidth .b128 lds0 (swizWriteByte bufBase) valA)
          (swizWriteByte (bufBase + 512)) valB)
          (swizReadLoByte (bufBase + 512) ⟨c.val, by omega⟩ + 4 * d))
    (hB1 : ∀ (c : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨c.val, by omega⟩ (36 + d) =
        (bvWriteLanesNatWidth .b128 (bvWriteLanesNatWidth .b128 lds0 (swizWriteByte bufBase) valA)
          (swizWriteByte (bufBase + 512)) valB)
          (swizReadHiByte (bufBase + 512) ⟨c.val, by omega⟩ + 4 * d))
    (l : Fin 32) (ele : Fin 8)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    HwFp.wmmaDot
      (fun k : Fin 16 => wmmaExtractBf16 vgprs (wmmaRowOf l ele.val) 24 k.val)
      (fun k : Fin 16 => wmmaExtractBf16 vgprs (wmmaColOf l) 32 k.val)
      (natToF32Bits ((List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) 0)) =
    natToF32Bits ((List.range (16 * (t + 1))).foldl
      (fun s k => s + A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) 0) := by
  have hRowLt : wmmaRowOf l ele.val < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
  have hColLt : wmmaColOf l < 16 := by simp [wmmaColOf]; omega
  let row : Fin 16 := ⟨wmmaRowOf l ele.val, hRowLt⟩
  let col : Fin 16 := ⟨wmmaColOf l, hColLt⟩
  have hAreg : ∀ (r : Fin 16) (p : Fin 8),
      vgprs ⟨r.val, by omega⟩ (24 + p.val) =
        packBf16Pair
          (natToBf16Bits (A (ti * 16 + r.val) (16 * t + 2 * p.val)))
          (natToBf16Bits (A (ti * 16 + r.val) (16 * t + 2 * p.val + 1))) := by
    intro r p
    have hr := r.isLt; have hp := p.isLt
    by_cases hp4 : p.val < 4
    · rw [hA0 r p.val hp4, swizReadLo_eq_write ⟨r.val, by omega⟩ hp4]
      rw [show (⟨(⟨r.val, by omega⟩ : Fin 32).val % 16, by omega⟩ : Fin 32) = ⟨r.val, by omega⟩ by
        exact Fin.ext (Nat.mod_eq_of_lt hr)]
      rw [bvWriteLanesNatWidth_outside (w := .b128) (hout := fun l' d' hd' => by
        have := l'.isLt
        have hlt := swizWriteByte_lt512 bufBase ⟨r.val, by omega⟩
        have h1 : (l'.val % 16) ^^^ (l'.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
        unfold swizWriteByte at *
        omega)]
      rw [bvWriteLanesNatWidth_b128_eq_of_inj _ _ _ (swizWriteByte_inj bufBase) ⟨r.val, by omega⟩ hp4]
      rw [hValA ⟨r.val, by omega⟩ p.val hp4]
      simp [Nat.mod_eq_of_lt hr, Nat.div_eq_of_lt hr]
    · have hpSub : p.val - 4 < 4 := by omega
      rw [show 24 + p.val = 28 + (p.val - 4) by omega,
        hA1 r (p.val - 4) hpSub, swizReadHi_eq_write ⟨r.val, by omega⟩ hpSub]
      rw [show (⟨16 + (⟨r.val, by omega⟩ : Fin 32).val % 16, by omega⟩ : Fin 32) = ⟨16 + r.val, by omega⟩ by
        exact Fin.ext (by simp [Nat.mod_eq_of_lt hr])]
      rw [bvWriteLanesNatWidth_outside (w := .b128) (hout := fun l' d' hd' => by
        have := l'.isLt
        have hlt := swizWriteByte_lt512 bufBase ⟨16 + r.val, by omega⟩
        have h1 : (l'.val % 16) ^^^ (l'.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
        unfold swizWriteByte at *
        omega)]
      rw [bvWriteLanesNatWidth_b128_eq_of_inj _ _ _ (swizWriteByte_inj bufBase) ⟨16 + r.val, by omega⟩ hpSub]
      rw [hValA ⟨16 + r.val, by omega⟩ (p.val - 4) hpSub]
      simp only [show (16 + r.val) % 16 = r.val by omega,
        show (16 + r.val) / 16 = 1 by omega, Nat.mul_one,
        show 16 * t + 8 + 2 * (p.val - 4) = 16 * t + 2 * p.val by omega]
  have hBreg : ∀ (c : Fin 16) (p : Fin 8),
      vgprs ⟨c.val, by omega⟩ (32 + p.val) =
        packBf16Pair
          (natToBf16Bits (B (16 * t + 2 * p.val) (tj * 16 + c.val)))
          (natToBf16Bits (B (16 * t + 2 * p.val + 1) (tj * 16 + c.val))) := by
    intro c p
    have hc := c.isLt; have hp := p.isLt
    by_cases hp4 : p.val < 4
    · rw [hB0 c p.val hp4, swizReadLo_eq_write ⟨c.val, by omega⟩ hp4]
      rw [show (⟨(⟨c.val, by omega⟩ : Fin 32).val % 16, by omega⟩ : Fin 32) = ⟨c.val, by omega⟩ by
        exact Fin.ext (Nat.mod_eq_of_lt hc)]
      rw [bvWriteLanesNatWidth_b128_eq_of_inj _ _ _ (swizWriteByte_inj (bufBase + 512)) ⟨c.val, by omega⟩ hp4]
      rw [hValB ⟨c.val, by omega⟩ p.val hp4]
      simp [Nat.mod_eq_of_lt hc, Nat.div_eq_of_lt hc]
    · have hpSub : p.val - 4 < 4 := by omega
      rw [show 32 + p.val = 36 + (p.val - 4) by omega,
        hB1 c (p.val - 4) hpSub, swizReadHi_eq_write ⟨c.val, by omega⟩ hpSub]
      rw [show (⟨16 + (⟨c.val, by omega⟩ : Fin 32).val % 16, by omega⟩ : Fin 32) = ⟨16 + c.val, by omega⟩ by
        exact Fin.ext (by simp [Nat.mod_eq_of_lt hc])]
      rw [bvWriteLanesNatWidth_b128_eq_of_inj _ _ _ (swizWriteByte_inj (bufBase + 512)) ⟨16 + c.val, by omega⟩ hpSub]
      rw [hValB ⟨16 + c.val, by omega⟩ (p.val - 4) hpSub]
      simp only [show (16 + c.val) % 16 = c.val by omega,
        show (16 + c.val) / 16 = 1 by omega, Nat.mul_one,
        show 16 * t + 8 + 2 * (p.val - 4) = 16 * t + 2 * p.val by omega]
  have hDot := wmmaDot_of_loadedRegs vgprs 24 32
    (fun r k => A (ti * 16 + r.val) (16 * t + k.val))
    (fun k c => B (16 * t + k.val) (tj * 16 + c.val))
    ((List.range (16 * t)).foldl
      (fun s k => s + A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) 0)
    hA_val hB_val hAreg hBreg row col (hAcc row col)
  rw [show row.val = wmmaRowOf l ele.val from rfl, show col.val = wmmaColOf l from rfl] at hDot
  rw [hDot]
  congr 1
  exact range_foldl_step16
    (fun k => A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) t

private lemma roofBvWP_mono {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s : GStmt} {st : BvWaveState W} {Q Q' : BvWaveState W → Prop}
    (h : RoofBvWP prog base exitId s st Q) (hQ : ∀ st', Q st' → Q' st') :
    RoofBvWP prog base exitId s st Q' := fun hm =>
  let ⟨stF, hs, hq⟩ := h hm
  ⟨stF, hs, hQ stF hq⟩

omit [OpLean.Lang.HwFp] in
/-- `PingPongInv` does not mention the condition flag (the loop latch `s_add_u32` writes its carry
there). -/
private lemma pingPongInv_updScc {bm bn kLoop ti tj : Nat} {aPtr bPtr cPtr : BitVec 64}
    {A B : Nat → Nat → Nat} {hbmInit : BitVec 64 → BitVec 32} {i : Nat} {st : BvWaveState 32}
    (h : PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i st) (b : Bool) :
    PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i (st.updScc b) := by
  cases h
  constructor <;> simp only [updScc_hbm_fn, updScc_sgprs_fn, updScc_vgprs_fn] <;> assumption

omit [OpLean.Lang.HwFp] in
private lemma epilog_lin_offset (r c ele stride : Nat) :
    4 * ((r + 2 * ele) * stride + c) = ele * (8 * stride) + 4 * (r * stride + c) := by
  rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, show 4 * (2 * ele * stride) = ele * (8 * stride) by
    rw [← Nat.mul_assoc 4 (2 * ele) stride, show 4 * (2 * ele) = ele * 8 by omega, Nat.mul_assoc]]
  omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_epilog_base_off (ti tj N : Nat) (l : Fin 32)
    (_hNlt : N < 2 ^ 32) (_ht16 : 16 * ti < 2 ^ 32) (_hj16 : 16 * tj < 2 ^ 32)
    (hProd : N * (ti * 16 + l.val / 16) < 2 ^ 30)
    (hBound : 4 * ((ti * 16 + l.val / 16) * N + (tj * 16 + l.val % 16)) < 2 ^ 32) :
    (BitVec.ofNat 32 N * (BitVec.ofNat 32 (16 * ti) + BitVec.ofNat 32 (l.val / 16)) +
      (BitVec.ofNat 32 (16 * tj) + BitVec.ofNat 32 (l.val % 16))) <<< ((2#32).toNat % 32) =
      BitVec.ofNat 32 (4 * ((ti * 16 + l.val / 16) * N + (tj * 16 + l.val % 16))) := by
  have hl := l.isLt
  have hComm : N * (16 * ti + l.val / 16) = (ti * 16 + l.val / 16) * N := by
    rw [Nat.mul_comm 16 ti, Nat.mul_comm]
  have _hProd' : N * (16 * ti + l.val / 16) < 2 ^ 30 := by
    rw [Nat.mul_comm 16 ti]; exact hProd
  roof_bv_word [hComm]

private def ppProlog : GStmt :=
  match TiledWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ pr _ _ _) => pr
  | s => s

private def ppPhase0 : GStmt :=
  match TiledWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ _ p0 _ _) => p0
  | s => s

private def ppPhase1 : GStmt :=
  match TiledWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ _ _ p1 _) => p1
  | s => s

private def ppEpilog : GStmt :=
  match TiledWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ _ _ _ ep) => ep
  | s => s

private theorem prolog_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (wgZ : BitVec 32)
    (hKlt : 32 * (kLoop + 1) < 2 ^ 32) (hTix : 16 * ti < 2 ^ 32) (hTjx : 16 * tj < 2 ^ 32)
    (hProdA : ∀ l : Fin 32, (32 * (kLoop + 1)) * (ti * 16 + l.val % 16) < 2 ^ 31)
    (hProdB : ∀ l : Fin 32, (32 * (kLoop + 1)) * (tj * 16 + l.val % 16) < 2 ^ 31)
    (hBoundA : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hBoundB : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 16 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 16 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 16 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 16 + c.val)))) :
    let K := 32 * (kLoop + 1)
    let M := 16 * bm
    let N := 16 * bn
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    let st₀ := abiInitBvWaveState 32 TiledWmmaGemmRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    RoofBvWP prog base exitId ppProlog st₀
      (PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit 0) := by
  dsimp only
  roof_bv_exec
  roof_bv_struct
  · rw [bv32_ab_tile0_exact ti (32 * (kLoop + 1)) l hKlt hTix (hProdA l) (hBoundA 0 l (by omega))]
    exact ab_step_off (2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0 (hBoundA 1 l (by omega))
  · rw [bv32_ab_tile0_exact tj (32 * (kLoop + 1)) l hKlt hTjx (hProdB l) (hBoundB 0 l (by omega))]
    exact ab_step_off (2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0 (hBoundB 1 l (by omega))
  · exact bv32_swiz_write_bv l
  · exact bv32_swiz_read_lo_bv l
  · exact bv32_swiz_read_hi_bv l
  · have hl := l.isLt
    have haOff := bv32_ab_tile0_exact ti (32 * (kLoop + 1)) l hKlt hTix (hProdA l) (hBoundA 0 l (by omega))
    have hAll := hbm_a_b128_at aPtr (32 * (kLoop + 1)) 0 ti l A hbmInit (hBoundA 0 l (by omega)) (by omega) hA_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; rw [haOff]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.mul_zero, Nat.add_zero] using hh
    · roof_bv_simp; rw [haOff]; simpa [Nat.mul_zero, Nat.add_zero] using hAll 1 (by decide)
    · roof_bv_simp; rw [haOff]; simpa [Nat.mul_zero, Nat.add_zero] using hAll 2 (by decide)
    · roof_bv_simp; rw [haOff]; simpa [Nat.mul_zero, Nat.add_zero] using hAll 3 (by decide)
  · have hl := l.isLt
    have hbOff := bv32_ab_tile0_exact tj (32 * (kLoop + 1)) l hKlt hTjx (hProdB l) (hBoundB 0 l (by omega))
    have hAll := hbm_b_b128_at bPtr (32 * (kLoop + 1)) 0 tj l B hbmInit (hBoundB 0 l (by omega)) (by omega) hB_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; rw [hbOff]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.mul_zero, Nat.add_zero] using hh
    · roof_bv_simp; rw [hbOff]; simpa [Nat.mul_zero, Nat.add_zero] using hAll 1 (by decide)
    · roof_bv_simp; rw [hbOff]; simpa [Nat.mul_zero, Nat.add_zero] using hAll 2 (by decide)
    · roof_bv_simp; rw [hbOff]; simpa [Nat.mul_zero, Nat.add_zero] using hAll 3 (by decide)
  · have hl := l.isLt
    have haOff1 : 32#32 + (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((4#32).toNat % 32) +
        (BitVec.ofNat 32 (32 * (kLoop + 1)) * (BitVec.ofNat 32 ti <<< 4 + (15#32 &&& BitVec.ofNat 32 l.val))) <<<
          ((1#32).toNat % 32)) =
        BitVec.ofNat 32 (2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * 1) := by
      rw [bv32_ab_tile0_exact ti (32 * (kLoop + 1)) l hKlt hTix (hProdA l) (hBoundA 0 l (by omega))]
      exact ab_step_off (2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0 (hBoundA 1 l (by omega))
    have hAll := hbm_a_b128_at aPtr (32 * (kLoop + 1)) 1 ti l A hbmInit (hBoundA 1 l (by omega)) (by omega) hA_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; rw [haOff1]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.mul_one, Nat.add_zero] using hh
    · roof_bv_simp; rw [haOff1]; simpa [Nat.mul_one, Nat.add_zero] using hAll 1 (by decide)
    · roof_bv_simp; rw [haOff1]; simpa [Nat.mul_one, Nat.add_zero] using hAll 2 (by decide)
    · roof_bv_simp; rw [haOff1]; simpa [Nat.mul_one, Nat.add_zero] using hAll 3 (by decide)
  · have hl := l.isLt
    have hbOff1 : 32#32 + (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((4#32).toNat % 32) +
        (BitVec.ofNat 32 (32 * (kLoop + 1)) * (BitVec.ofNat 32 tj <<< 4 + (15#32 &&& BitVec.ofNat 32 l.val))) <<<
          ((1#32).toNat % 32)) =
        BitVec.ofNat 32 (2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * 1) := by
      rw [bv32_ab_tile0_exact tj (32 * (kLoop + 1)) l hKlt hTjx (hProdB l) (hBoundB 0 l (by omega))]
      exact ab_step_off (2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0 (hBoundB 1 l (by omega))
    have hAll := hbm_b_b128_at bPtr (32 * (kLoop + 1)) 1 tj l B hbmInit (hBoundB 1 l (by omega)) (by omega) hB_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; rw [hbOff1]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.mul_one, Nat.add_zero] using hh
    · roof_bv_simp; rw [hbOff1]; simpa [Nat.mul_one, Nat.add_zero] using hAll 1 (by decide)
    · roof_bv_simp; rw [hbOff1]; simpa [Nat.mul_one, Nat.add_zero] using hAll 2 (by decide)
    · roof_bv_simp; rw [hbOff1]; simpa [Nat.mul_one, Nat.add_zero] using hAll 3 (by decide)
  · rcases ele with ⟨e, he⟩
    simp only [List.range_zero, List.foldl_nil]
    obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl :
        e = 0 ∨ e = 1 ∨ e = 2 ∨ e = 3 ∨ e = 4 ∨ e = 5 ∨ e = 6 ∨ e = 7 := by omega
    all_goals (roof_bv_simp; decide)

private theorem phase0_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj i : Nat) (hi : i < kLoop) (aPtr bPtr cPtr : BitVec 64)
    (hBoundA : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hBoundB : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 16) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 16 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 16), k < 32 * (kLoop + 1) → B k (tj * 16 + c.val) < 256)
    (hAccPref : ∀ (t : Nat) (row col : Fin 16), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 16 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 16 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 16 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 16 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 16 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 16 + c.val))))
    (st : BvWaveState 32)
    (hInv : PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i st)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId ppPhase0 (st.updScc true)
      (PingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i) := by
  roof_bv_exec [hInv.hbm_eq, hInv.s4, hInv.s5, hInv.s6, hInv.s7, hInv.s8, hInv.s9,
    hInv.s11, hInv.s12, hInv.s13, hInv.s14, hInv.s15, hInv.s16, hInv.s17, hInv.s20,
    hInv.v1, hInv.v2, hInv.v3, hInv.v4, hInv.v5, hInv.v6, hInv.v7,
    bv32_toNat_swizWrite0, bv32_toNat_swizWrite, swizWriteByte_zero_add,
    bv32_toNat_swizReadLo0, bv32_toNat_swizReadLo, swizReadLoByte_zero_add,
    bv32_toNat_swizReadHi256, bv32_toNat_swizReadHi768]
  roof_bv_struct using [hInv.hbm_eq, hInv.s4, hInv.s5, hInv.s6, hInv.s7, hInv.s8, hInv.s9,
    hInv.s11, hInv.s12, hInv.s13, hInv.s14, hInv.s15, hInv.s16, hInv.s17, hInv.s20,
    hInv.v1, hInv.v2, hInv.v5, hInv.v6, hInv.v7]
  · have hl := l.isLt
    have haOff2 := ab_step_off (2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
      (2 * i + 1) (hBoundA (2 * i + 2) l (by omega))
    have hAll := hbm_a_b128_at aPtr (32 * (kLoop + 1)) (2 * i + 2) ti l A hbmInit (hBoundA (2 * i + 2) l (by omega)) (by omega) hA_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff2]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.add_zero] using hh
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff2]; simpa [Nat.add_zero] using hAll 1 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff2]; simpa [Nat.add_zero] using hAll 2 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff2]; simpa [Nat.add_zero] using hAll 3 (by decide)
  · have hl := l.isLt
    have hbOff2 := ab_step_off (2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
      (2 * i + 1) (hBoundB (2 * i + 2) l (by omega))
    have hAll := hbm_b_b128_at bPtr (32 * (kLoop + 1)) (2 * i + 2) tj l B hbmInit (hBoundB (2 * i + 2) l (by omega)) (by omega) hB_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff2]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.add_zero] using hh
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff2]; simpa [Nat.add_zero] using hAll 1 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff2]; simpa [Nat.add_zero] using hAll 2 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff2]; simpa [Nat.add_zero] using hAll 3 (by decide)
  · obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    all_goals (simp only [Nat.reduceAdd]; roof_bv_simp; exact hInv.oddA l _ (by omega))
  · obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    all_goals (simp only [Nat.reduceAdd]; roof_bv_simp; exact hInv.oddB l _ (by omega))
  · have hele := ele.isLt
    rw [updWmma_vgprs_in _ rfl (by dsimp; omega) (by dsimp; omega)]
    dsimp only [GRegSpan.v]
    rw [show 40 + ele.val - 40 = ele.val by omega, bvReadSpanDword_vgpr]
    simp (disch := omega) only [
      updVgprRange_vgprs_out, updVgpr_vgprs_ne, updLds_vgprs, updScc_vgprs]
    rw [hInv.acc l ele]
    refine wmma_step_from_lds A B ti tj (2 * i) 0
      (fun r k => hA_val r _ (by omega)) (fun k c => hB_val _ c (by omega))
      (fun r c => hAccPref (2 * i) r c (by omega))
      st.lds (fun l' d' => st.vgprs l' (8 + d')) (fun l' d' => st.vgprs l' (12 + d'))
      (fun l' d' hd' => hInv.evenA l' d' hd') (fun l' d' hd' => hInv.evenB l' d' hd')
      _ ?_ ?_ ?_ ?_ l ele
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 24 + d - 24 = d by omega]
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 28 + d - 28 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 32 + d - 32 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_in]
      rw [show 36 + d - 36 = d by omega]

private theorem phase1_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj i : Nat) (hi : i < kLoop) (aPtr bPtr cPtr : BitVec 64)
    (_hkLlt : kLoop < 2 ^ 32)
    (hBoundA : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hBoundB : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 16) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 16 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 16), k < 32 * (kLoop + 1) → B k (tj * 16 + c.val) < 256)
    (hAccPref : ∀ (t : Nat) (row col : Fin 16), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 16 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 16 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 16 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 16 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 16 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 16 + c.val))))
    (stM : BvWaveState 32)
    (hMid : PingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i stM)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId ppPhase1 stM
      (fun stN => PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit (i + 1)
        (stN.updSgpr 20 (stN.sgprs 20 + 1#32))) := by
  roof_bv_exec [hMid.hbm_eq, hMid.s4, hMid.s5, hMid.s6, hMid.s7, hMid.s8, hMid.s9,
    hMid.s11, hMid.s12, hMid.s13, hMid.s14, hMid.s15, hMid.s16, hMid.s17, hMid.s20,
    hMid.v1, hMid.v2, hMid.v3, hMid.v4, hMid.v5, hMid.v6, hMid.v7,
    bv32_toNat_swizWrite0, bv32_toNat_swizWrite, swizWriteByte_zero_add,
    bv32_toNat_swizReadLo0, bv32_toNat_swizReadLo, swizReadLoByte_zero_add,
    bv32_toNat_swizReadHi1280, bv32_toNat_swizReadHi1792]
  roof_bv_struct using [hMid.hbm_eq, hMid.s4, hMid.s5, hMid.s6, hMid.s7, hMid.s8, hMid.s9,
    hMid.s11, hMid.s12, hMid.s13, hMid.s14, hMid.s15, hMid.s16, hMid.s17,
    hMid.v1, hMid.v2, hMid.v5, hMid.v6, hMid.v7]
  · rw [hMid.s20]; roof_bv_word
  · rw [show 2 * (i + 1) = 2 * i + 2 by omega]
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    all_goals (simp only [Nat.reduceAdd]; roof_bv_simp; exact hMid.evenA l _ (by omega))
  · rw [show 2 * (i + 1) = 2 * i + 2 by omega]
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    all_goals (simp only [Nat.reduceAdd]; roof_bv_simp; exact hMid.evenB l _ (by omega))
  · have hl := l.isLt
    have haOff3 := ab_step_off (2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
      (2 * i + 2) (hBoundA (2 * i + 3) l (by omega))
    have hAll := hbm_a_b128_at aPtr (32 * (kLoop + 1)) (2 * i + 3) ti l A hbmInit (hBoundA (2 * i + 3) l (by omega)) (by omega) hA_mem
    rw [show 2 * (i + 1) + 1 = 2 * i + 3 by omega]
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff3]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.add_zero] using hh
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff3]; simpa [Nat.add_zero] using hAll 1 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff3]; simpa [Nat.add_zero] using hAll 2 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [haOff3]; simpa [Nat.add_zero] using hAll 3 (by decide)
  · have hl := l.isLt
    have hbOff3 := ab_step_off (2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
      (2 * i + 2) (hBoundB (2 * i + 3) l (by omega))
    have hAll := hbm_b_b128_at bPtr (32 * (kLoop + 1)) (2 * i + 3) tj l B hbmInit (hBoundB (2 * i + 3) l (by omega)) (by omega) hB_mem
    rw [show 2 * (i + 1) + 1 = 2 * i + 3 by omega]
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff3]; have hh := hAll 0 (by decide); roof_bv_simp at hh; simpa [Nat.add_zero] using hh
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff3]; simpa [Nat.add_zero] using hAll 1 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff3]; simpa [Nat.add_zero] using hAll 2 (by decide)
    · simp only [Nat.reduceAdd]; roof_bv_simp; rw [hbOff3]; simpa [Nat.add_zero] using hAll 3 (by decide)
  · have hele := ele.isLt
    rw [updSgpr_vgprs, updWmma_vgprs_in _ rfl (by dsimp; omega) (by dsimp; omega)]
    dsimp only [GRegSpan.v]
    rw [show 40 + ele.val - 40 = ele.val by omega, bvReadSpanDword_vgpr]
    simp (disch := omega) only [
      updVgprRange_vgprs_out, updVgpr_vgprs_ne, updLds_vgprs]
    rw [hMid.acc l ele, show 2 * (i + 1) = 2 * i + 1 + 1 by omega]
    refine wmma_step_from_lds A B ti tj (2 * i + 1) 1024
      (fun r k => hA_val r _ (by omega)) (fun k c => hB_val _ c (by omega))
      (fun r c => hAccPref (2 * i + 1) r c (by omega))
      stM.lds (fun l' d' => stM.vgprs l' (16 + d')) (fun l' d' => stM.vgprs l' (20 + d'))
      (fun l' d' hd' => hMid.oddA l' d' hd') (fun l' d' hd' => hMid.oddB l' d' hd')
      _ ?_ ?_ ?_ ?_ l ele
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 24 + d - 24 = d by omega]
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 28 + d - 28 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 32 + d - 32 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_in]
      rw [show 36 + d - 36 = d by omega]

private def dropSeq : Nat → GStmt → GStmt
  | 0, s => s
  | n + 1, .seq _ b => dropSeq n b
  | _, s => s

private def takeSeqWith : Nat → GStmt → GStmt → GStmt
  | 0, _, tail => tail
  | n + 1, .seq a b, tail => .seq a (takeSeqWith n b tail)
  | _, s, _ => s

private structure EpilogMid1 (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32) (st : BvWaveState 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  s8 : st.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : st.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : st.sgprs 11 = BitVec.ofNat 32 (16 * bn)
  s14 : st.sgprs 14 = BitVec.ofNat 32 (16 * tj)
  s15 : st.sgprs 15 = BitVec.ofNat 32 (16 * ti)
  s17 : st.sgprs 17 = BitVec.ofNat 32 (8 * (16 * bn))
  v1 : ∀ l : Fin 32, st.vgprs l 1 = BitVec.ofNat 32 (l.val % 16)
  v2 : ∀ l : Fin 32, st.vgprs l 2 = BitVec.ofNat 32 (l.val / 16)
  v5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (swizWriteByte 0 l)
  v6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte 0 l)
  v7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))
  oddA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (16 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * kLoop + 1) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 16 + l.val % 16) (16 * (2 * kLoop + 1) + 8 * (l.val / 16) + 2 * d + 1)))
  oddB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    st.vgprs l (20 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * kLoop + 1) + 8 * (l.val / 16) + 2 * d) (tj * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * kLoop + 1) + 8 * (l.val / 16) + 2 * d + 1) (tj * 16 + l.val % 16)))
  acc : ∀ (l : Fin 32) (ele : Fin 8),
    st.vgprs l (40 + ele.val) = natToF32Bits
      ((List.range (16 * (2 * kLoop + 1))).foldl
        (fun s k => s + A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) 0)

private structure EpilogMid2 (bm bn kLoop ti tj : Nat) (cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32) (st : BvWaveState 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  s8 : st.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : st.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : st.sgprs 11 = BitVec.ofNat 32 (16 * bn)
  s14 : st.sgprs 14 = BitVec.ofNat 32 (16 * tj)
  s15 : st.sgprs 15 = BitVec.ofNat 32 (16 * ti)
  s17 : st.sgprs 17 = BitVec.ofNat 32 (8 * (16 * bn))
  v1 : ∀ l : Fin 32, st.vgprs l 1 = BitVec.ofNat 32 (l.val % 16)
  v2 : ∀ l : Fin 32, st.vgprs l 2 = BitVec.ofNat 32 (l.val / 16)
  acc : ∀ (l : Fin 32) (ele : Fin 8),
    st.vgprs l (40 + ele.val) = natToF32Bits
      ((List.range (32 * (kLoop + 1))).foldl
        (fun s k => s + A (ti * 16 + wmmaRowOf l ele.val) k * B k (tj * 16 + wmmaColOf l)) 0)

private theorem epilog_stage1_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 16) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 16 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 16), k < 32 * (kLoop + 1) → B k (tj * 16 + c.val) < 256)
    (hAccPref : ∀ (t : Nat) (row col : Fin 16), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 16 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 16 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (stN : BvWaveState 32)
    (hInvN : PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit kLoop stN)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st1, EpilogMid1 bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit st1 →
      RoofBvWP prog base' exitId tail st1 Q)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId (takeSeqWith 11 ppEpilog tail) (stN.updScc false) Q := by
  roof_bv_exec [hInvN.hbm_eq, hInvN.s8, hInvN.s9, hInvN.s11, hInvN.s14, hInvN.s15, hInvN.s17,
    hInvN.v1, hInvN.v2, hInvN.v5, hInvN.v6, hInvN.v7,
    bv32_toNat_swizWrite0, bv32_toNat_swizWrite, swizWriteByte_zero_add,
    bv32_toNat_swizReadLo0, bv32_toNat_swizReadLo, swizReadLoByte_zero_add,
    bv32_toNat_swizReadHi256, bv32_toNat_swizReadHi768]
  apply hCont
  roof_bv_struct using [hInvN.hbm_eq, hInvN.s8, hInvN.s9, hInvN.s11, hInvN.s14, hInvN.s15, hInvN.s17,
    hInvN.v1, hInvN.v2, hInvN.v5, hInvN.v6, hInvN.v7]
  · rw [updWmma_vgprs_out _ rfl (by dsimp; omega)]
    simp (disch := omega) only [updVgprRange_vgprs_out, updLds_vgprs, updScc_vgprs]
    exact hInvN.oddA l d (by omega)
  · rw [updWmma_vgprs_out _ rfl (by dsimp; omega)]
    simp (disch := omega) only [updVgprRange_vgprs_out, updLds_vgprs, updScc_vgprs]
    exact hInvN.oddB l d (by omega)
  · have hele := ele.isLt
    rw [updWmma_vgprs_in _ rfl (by dsimp; omega) (by dsimp; omega)]
    dsimp only [GRegSpan.v]
    rw [show 40 + ele.val - 40 = ele.val by omega, bvReadSpanDword_vgpr]
    simp (disch := omega) only [updVgprRange_vgprs_out, updLds_vgprs, updScc_vgprs]
    rw [hInvN.acc l ele]
    refine wmma_step_from_lds A B ti tj (2 * kLoop) 0
      (fun r k => hA_val r _ (by omega)) (fun k c => hB_val _ c (by omega))
      (fun r c => hAccPref (2 * kLoop) r c (by omega))
      stN.lds (fun l' d' => stN.vgprs l' (8 + d')) (fun l' d' => stN.vgprs l' (12 + d'))
      (fun l' d' hd' => hInvN.evenA l' d' hd') (fun l' d' hd' => hInvN.evenB l' d' hd')
      _ ?_ ?_ ?_ ?_ l ele
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 24 + d - 24 = d by omega]
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 28 + d - 28 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 32 + d - 32 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_in]
      rw [show 36 + d - 36 = d by omega]

private theorem epilog_stage2_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 16) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 16 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 16), k < 32 * (kLoop + 1) → B k (tj * 16 + c.val) < 256)
    (hAccPref : ∀ (t : Nat) (row col : Fin 16), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 16 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 16 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (st1 : BvWaveState 32)
    (hMid1 : EpilogMid1 bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit st1)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st2, EpilogMid2 bm bn kLoop ti tj cPtr A B hbmInit st2 →
      RoofBvWP prog base' exitId tail st2 Q)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId (takeSeqWith 11 (dropSeq 11 ppEpilog) tail) st1 Q := by
  roof_bv_exec [hMid1.hbm_eq, hMid1.s8, hMid1.s9, hMid1.s11, hMid1.s14, hMid1.s15, hMid1.s17,
    hMid1.v1, hMid1.v2, hMid1.v5, hMid1.v6, hMid1.v7,
    bv32_toNat_swizWrite0, bv32_toNat_swizWrite, swizWriteByte_zero_add,
    bv32_toNat_swizReadLo0, bv32_toNat_swizReadLo, swizReadLoByte_zero_add,
    bv32_toNat_swizReadHi1280, bv32_toNat_swizReadHi1792]
  apply hCont
  roof_bv_struct using [hMid1.hbm_eq, hMid1.s8, hMid1.s9, hMid1.s11, hMid1.s14, hMid1.s15, hMid1.s17,
    hMid1.v1, hMid1.v2]
  · have hele := ele.isLt
    rw [updWmma_vgprs_in _ rfl (by dsimp; omega) (by dsimp; omega)]
    dsimp only [GRegSpan.v]
    rw [show 40 + ele.val - 40 = ele.val by omega, bvReadSpanDword_vgpr]
    simp (disch := omega) only [updVgprRange_vgprs_out, updLds_vgprs]
    rw [hMid1.acc l ele, show 32 * (kLoop + 1) = 16 * (2 * kLoop + 1 + 1) by omega]
    refine wmma_step_from_lds A B ti tj (2 * kLoop + 1) 1024
      (fun r k => hA_val r _ (by omega)) (fun k c => hB_val _ c (by omega))
      (fun r c => hAccPref (2 * kLoop + 1) r c (by omega))
      st1.lds (fun l' d' => st1.vgprs l' (16 + d')) (fun l' d' => st1.vgprs l' (20 + d'))
      (fun l' d' hd' => hMid1.oddA l' d' hd') (fun l' d' hd' => hMid1.oddB l' d' hd')
      _ ?_ ?_ ?_ ?_ l ele
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 24 + d - 24 = d by omega]
    · intro r d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 28 + d - 28 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      rw [show 32 + d - 32 = d by omega]
    · intro c d hd
      simp (disch := omega) only [updVgprRange_vgprs_in]
      rw [show 36 + d - 36 = d by omega]

private theorem epilog_stage3_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * (16 * bm) * (16 * bn) < 2 ^ 32)
    (hNlt : 16 * bn < 2 ^ 32) (hTix : 16 * ti < 2 ^ 32) (hTjx : 16 * tj < 2 ^ 32)
    (hProdC : ∀ l : Fin 32, (16 * bn) * (ti * 16 + l.val / 16) < 2 ^ 30)
    (hBoundC : ∀ (ele : Nat) (l : Fin 32), ele < 8 →
      4 * ((ti * 16 + (2 * ele + l.val / 16)) * (16 * bn) + tj * 16 + l.val % 16) < 2 ^ 32)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (st2 : BvWaveState 32)
    (hMid2 : EpilogMid2 bm bn kLoop ti tj cPtr A B hbmInit st2) :
    RoofBvWP prog base exitId (dropSeq 22 ppEpilog) st2
      (fun stF =>
        (∀ row col : Fin 16,
          stF.hbm (cCellAddr64 cPtr (16 * bn) (ti * 16 + row.val) (tj * 16 + col.val)) =
            natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
              (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0)) ∧
        (∀ memAddr : BitVec 64, ¬ cTileAddrs64 (16 * bn) cPtr ti tj memAddr →
          stF.hbm memAddr = hbmInit memAddr)) := by
  roof_bv_exec [hMid2.hbm_eq, hMid2.s8, hMid2.s9, hMid2.s11, hMid2.s14, hMid2.s15, hMid2.s17,
    hMid2.v1, hMid2.v2]
  have hDimC' : 4 * ((16 * bm) * (16 * bn)) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimC
  have ht : Tile2DRep 16 16 (16 * bn) (ti * 16) (tj * 16) cPtr :=
    ⟨by omega, Nat.le_of_lt (by
      have hmul : (ti * 16 + 16) * (16 * bn) ≤ (16 * bm) * (16 * bn) :=
        Nat.mul_le_mul_right _ (by omega)
      have h64 : 2 ^ 32 ≤ 2 ^ 64 := by decide
      omega)⟩
  have hAddChain : ∀ (ele : Nat) (hele : ele < 8) (l : Fin 32),
      cPtr +
        (Nat.repeat (fun x => BitVec.ofNat 32 (8 * (16 * bn)) + x) ele
          ((BitVec.ofNat 32 (16 * bn) * (BitVec.ofNat 32 (16 * ti) + BitVec.ofNat 32 (l.val / 16)) +
            (BitVec.ofNat 32 (16 * tj) + BitVec.ofNat 32 (l.val % 16))) <<< ((2#32).toNat % 32))).zeroExtend 64 =
        cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l ele) (tj * 16 + wmmaColOf l) := by
    intro ele hele l
    have hb0 : 4 * ((ti * 16 + l.val / 16) * (16 * bn) + (tj * 16 + l.val % 16)) < 2 ^ 32 := by
      simpa [Nat.mul_zero, Nat.zero_add, Nat.add_assoc] using hBoundC 0 l (by decide)
    have h0 := bv32_epilog_base_off ti tj (16 * bn) l hNlt hTix hTjx (hProdC l) hb0
    have hb : 4 * ((ti * 16 + (2 * ele + l.val / 16)) * (16 * bn) + (tj * 16 + l.val % 16)) < 2 ^ 32 := by
      simpa [Nat.add_assoc] using hBoundC ele l hele
    rw [show ti * 16 + (2 * ele + l.val / 16) = (ti * 16 + l.val / 16) + 2 * ele by omega,
      epilog_lin_offset (ti * 16 + l.val / 16) (tj * 16 + l.val % 16) ele (16 * bn)] at hb
    simp only [cCellAddr64, wmmaRowOf, wmmaColOf]
    rw [show ti * 16 + (2 * ele + l.val / 16) = (ti * 16 + l.val / 16) + 2 * ele by omega,
      epilog_lin_offset (ti * 16 + l.val / 16) (tj * 16 + l.val % 16) ele (16 * bn)]
    obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl :
        ele = 0 ∨ ele = 1 ∨ ele = 2 ∨ ele = 3 ∨ ele = 4 ∨ ele = 5 ∨ ele = 6 ∨ ele = 7 := by omega
    all_goals (simp only [Nat.repeat]; rw [h0]; roof_bv_word)
  have hInj : ∀ (ele : Nat), ele < 8 → ∀ l₁ l₂ : Fin 32,
      cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l₁ ele) (tj * 16 + wmmaColOf l₁) =
      cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l₂ ele) (tj * 16 + wmmaColOf l₂) → l₁ = l₂ := by
    intro ele hele l₁ l₂ heq
    have hr1 : wmmaRowOf l₁ ele < 16 := by simp [wmmaRowOf]; have := l₁.isLt; omega
    have hc1 : wmmaColOf l₁ < 16 := by simp [wmmaColOf]; omega
    have hr2 : wmmaRowOf l₂ ele < 16 := by simp [wmmaRowOf]; have := l₂.isLt; omega
    have hc2 : wmmaColOf l₂ < 16 := by simp [wmmaColOf]; omega
    obtain ⟨hrowEq, hcolEq⟩ := (ht.cell_eq_iff hr1 hc1 hr2 hc2).mp (by simpa [cCellAddr64, tile2DAddr64] using heq)
    simp only [wmmaRowOf, wmmaColOf] at hrowEq hcolEq
    exact Fin.ext (by omega)
  have hDisj : ∀ (ele : Nat) (row col : Fin 16), ele < 8 → ele ≠ row.val / 2 →
      ∀ l : Fin 32,
        cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l ele) (tj * 16 + wmmaColOf l) ≠
        cCellAddr64 cPtr (16 * bn) (ti * 16 + row.val) (tj * 16 + col.val) := by
    intro ele row col hele hne l heq
    have hrl : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
    have hcl : wmmaColOf l < 16 := by simp [wmmaColOf]; omega
    obtain ⟨hrowEq, _⟩ := (ht.cell_eq_iff hrl hcl row.isLt col.isLt).mp (by simpa [cCellAddr64, tile2DAddr64] using heq)
    simp only [wmmaRowOf] at hrowEq
    have hl32 := l.isLt
    omega
  have hSAddr : ∀ (ele : Nat) (hele : ele < 8),
      (fun l : Fin 32 =>
        cPtr +
          (Nat.repeat (fun x => BitVec.ofNat 32 (8 * (16 * bn)) + x) ele
            ((BitVec.ofNat 32 (16 * bn) * (BitVec.ofNat 32 (16 * ti) + BitVec.ofNat 32 (l.val / 16)) +
              (BitVec.ofNat 32 (16 * tj) + BitVec.ofNat 32 (l.val % 16))) <<< ((2#32).toNat % 32))).zeroExtend 64) =
      (fun l : Fin 32 => cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l ele) (tj * 16 + wmmaColOf l)) :=
    fun ele hele => funext (hAddChain ele hele)
  have hS0 := hSAddr 0 (by decide); simp only [Nat.repeat] at hS0
  have hS1 := hSAddr 1 (by decide); simp only [Nat.repeat] at hS1
  have hS2 := hSAddr 2 (by decide); simp only [Nat.repeat] at hS2
  have hS3 := hSAddr 3 (by decide); simp only [Nat.repeat] at hS3
  have hS4 := hSAddr 4 (by decide); simp only [Nat.repeat] at hS4
  have hS5 := hSAddr 5 (by decide); simp only [Nat.repeat] at hS5
  have hS6 := hSAddr 6 (by decide); simp only [Nat.repeat] at hS6
  have hS7 := hSAddr 7 (by decide); simp only [Nat.repeat] at hS7
  rw [hS0, hS1, hS2, hS3, hS4, hS5, hS6, hS7]
  constructor
  · intro row col
    let l₀ : Fin 32 := ⟨(row.val % 2) * 16 + col.val, by have := col.isLt; omega⟩
    have hrow_eq : ∀ ele : Nat, ele = row.val / 2 → wmmaRowOf l₀ ele = row.val := by
      intro ele he; subst he; simp only [wmmaRowOf, l₀]; have := col.isLt; omega
    have hcol_eq : wmmaColOf l₀ = col.val := by
      simp only [wmmaColOf, l₀]; have := col.isLt; omega
    have hStepHit : ∀ (ele : Nat) (hele : ele < 8) (m : BitVec 64 → BitVec 32)
        (he : ele = row.val / 2)
        (vdata : Fin 32 → BitVec 32)
        (hv : vdata l₀ = natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
          (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0)),
        bvWriteLanes m
          (fun l : Fin 32 => cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l ele) (tj * 16 + wmmaColOf l))
          vdata (cCellAddr64 cPtr (16 * bn) (ti * 16 + row.val) (tj * 16 + col.val)) =
          natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
            (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0) := by
      intro ele hele m he vdata hv
      have ha : cCellAddr64 cPtr (16 * bn) (ti * 16 + row.val) (tj * 16 + col.val) =
          cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l₀ ele) (tj * 16 + wmmaColOf l₀) := by
        rw [hrow_eq ele he, hcol_eq]
      rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hInj ele hele) l₀, hv]
    by_cases h7 : row.val / 2 = 7
    · refine hStepHit 7 (by decide) _ h7.symm _ ?_
      rw [← hrow_eq 7 h7.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨7, by decide⟩
    · rw [bvWriteLanes_outside _ _ _ (fun l heq => hDisj 7 row col (by decide) (Ne.symm h7) l heq)]
      by_cases h6 : row.val / 2 = 6
      · refine hStepHit 6 (by decide) _ h6.symm _ ?_
        rw [← hrow_eq 6 h6.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨6, by decide⟩
      · rw [bvWriteLanes_outside _ _ _ (fun l heq => hDisj 6 row col (by decide) (Ne.symm h6) l heq)]
        by_cases h5 : row.val / 2 = 5
        · refine hStepHit 5 (by decide) _ h5.symm _ ?_
          rw [← hrow_eq 5 h5.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨5, by decide⟩
        · rw [bvWriteLanes_outside _ _ _ (fun l heq => hDisj 5 row col (by decide) (Ne.symm h5) l heq)]
          by_cases h4 : row.val / 2 = 4
          · refine hStepHit 4 (by decide) _ h4.symm _ ?_
            rw [← hrow_eq 4 h4.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨4, by decide⟩
          · rw [bvWriteLanes_outside _ _ _ (fun l heq => hDisj 4 row col (by decide) (Ne.symm h4) l heq)]
            by_cases h3 : row.val / 2 = 3
            · refine hStepHit 3 (by decide) _ h3.symm _ ?_
              rw [← hrow_eq 3 h3.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨3, by decide⟩
            · rw [bvWriteLanes_outside _ _ _ (fun l heq => hDisj 3 row col (by decide) (Ne.symm h3) l heq)]
              by_cases h2 : row.val / 2 = 2
              · refine hStepHit 2 (by decide) _ h2.symm _ ?_
                rw [← hrow_eq 2 h2.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨2, by decide⟩
              · rw [bvWriteLanes_outside _ _ _ (fun l heq => hDisj 2 row col (by decide) (Ne.symm h2) l heq)]
                by_cases h1 : row.val / 2 = 1
                · refine hStepHit 1 (by decide) _ h1.symm _ ?_
                  rw [← hrow_eq 1 h1.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨1, by decide⟩
                · rw [bvWriteLanes_outside _ _ _ (fun l heq => hDisj 1 row col (by decide) (Ne.symm h1) l heq)]
                  have h0 : row.val / 2 = 0 := by have := row.isLt; omega
                  refine hStepHit 0 (by decide) _ h0.symm _ ?_
                  rw [← hrow_eq 0 h0.symm, ← hcol_eq]; exact hMid2.acc l₀ ⟨0, by decide⟩
  · intro memAddr hOut
    have hOutEle : ∀ (ele : Nat), ele < 8 → ∀ l : Fin 32,
        cCellAddr64 cPtr (16 * bn) (ti * 16 + wmmaRowOf l ele) (tj * 16 + wmmaColOf l) ≠ memAddr := by
      intro ele _hele l heq
      exact hOut ⟨⟨wmmaRowOf l ele, by simp [wmmaRowOf]; have := l.isLt; omega⟩,
        ⟨wmmaColOf l, by simp [wmmaColOf]; omega⟩, heq.symm⟩
    roof_mem_frame [hOutEle 7 (by decide), hOutEle 6 (by decide), hOutEle 5 (by decide),
      hOutEle 4 (by decide), hOutEle 3 (by decide), hOutEle 2 (by decide),
      hOutEle 1 (by decide), hOutEle 0 (by decide)]

private theorem epilog_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * (16 * bm) * (16 * bn) < 2 ^ 32)
    (hNlt : 16 * bn < 2 ^ 32) (hTix : 16 * ti < 2 ^ 32) (hTjx : 16 * tj < 2 ^ 32)
    (hProdC : ∀ l : Fin 32, (16 * bn) * (ti * 16 + l.val / 16) < 2 ^ 30)
    (hBoundC : ∀ (ele : Nat) (l : Fin 32), ele < 8 →
      4 * ((ti * 16 + (2 * ele + l.val / 16)) * (16 * bn) + tj * 16 + l.val % 16) < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 16) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 16 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 16), k < 32 * (kLoop + 1) → B k (tj * 16 + c.val) < 256)
    (hAccPref : ∀ (t : Nat) (row col : Fin 16), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 16 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 16 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (stN : BvWaveState 32)
    (hInvN : PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit kLoop stN)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId ppEpilog (stN.updScc false)
      (fun stF =>
        (∀ row col : Fin 16,
          stF.hbm (cCellAddr64 cPtr (16 * bn) (ti * 16 + row.val) (tj * 16 + col.val)) =
            natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
              (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0)) ∧
        (∀ memAddr : BitVec 64, ¬ cTileAddrs64 (16 * bn) cPtr ti tj memAddr →
          stF.hbm memAddr = hbmInit memAddr)) := by
  change RoofBvWP prog base exitId
    (takeSeqWith 11 ppEpilog (takeSeqWith 11 (dropSeq 11 ppEpilog) (dropSeq 22 ppEpilog)))
    (stN.updScc false) _
  refine epilog_stage1_wp bm bn kLoop ti tj aPtr bPtr cPtr A B hA_val hB_val hAccPref hbmInit stN hInvN _ _ (fun _ st1 hMid1 => ?_)
  refine epilog_stage2_wp bm bn kLoop ti tj aPtr bPtr cPtr A B hA_val hB_val hAccPref hbmInit st1 hMid1 _ _ (fun _ st2 hMid2 => ?_)
  exact epilog_stage3_wp bm bn kLoop ti tj cPtr hti htj hDimC hNlt hTix hTjx hProdC hBoundC A B hbmInit st2 hMid2

/--
**Parameterized Multi-CTA Double-Buffered IEEE-754 BF16→FP32 Machine-Code-to-HBM Refinement
(`TiledWmmaGemmRdna3`, `gfx1100` Wave32)**:
Executes the compiled RDNA3 `ping_pong` WMMA CFG from AMDHSA initial state for arbitrary grid `(bm, bn)`,
workgroup `(ti, tj)` (`ti < bm`, `tj < bn`), and depth `K = 32 * (kLoop + 1)` (`kLoop ≥ 0`), proving:
1. Bit-exact IEEE-754 FP32 output `C[ti*16 + row, tj*16 + col] = ∑_{k=0}^{K-1} A[...] * B[...]`
   across all 256 elements of the CTA tile;
2. Complete HBM frame preservation outside CTA `(ti, tj)`'s `16×16` C tile.
-/
theorem tiledWmmaGemm_rdna3_bv_refines_hbm
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (wgZ : BitVec 32)
    (_hbm_pos : 0 < bm) (_hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn)
    (hDimA : 2 * (16 * bm) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimB : 2 * (16 * bn) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimC : 4 * (16 * bm) * (16 * bn) < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 16) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 16 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 16), k < 32 * (kLoop + 1) → B k (tj * 16 + c.val) < 256)
    (hAcc : ∀ (row col : Fin 16),
      (List.range (32 * (kLoop + 1))).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 16 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 16 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 16 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 16 + c.val))))
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    let K := 32 * (kLoop + 1)
    let M := 16 * bm
    let N := 16 * bn
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    let st₀ := abiInitBvWaveState 32 TiledWmmaGemmRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    ∃ stF : BvWaveState 32,
      BvCfgExec TiledWmmaGemmRdna3.compiled st₀ stF ∧
      (∀ row col : Fin 16,
        stF.hbm (cCellAddr64 cPtr N (ti * 16 + row.val) (tj * 16 + col.val)) =
          natToF32Bits ((List.range K).foldl
            (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ cTileAddrs64 N cPtr ti tj memAddr → stF.hbm memAddr = hbmInit memAddr) := by
  dsimp only
  have hDimA' : 2 * ((16 * bm) * (32 * (kLoop + 1))) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimA
  have hDimB' : 2 * ((16 * bn) * (32 * (kLoop + 1))) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimB
  have hDimC' : 4 * ((16 * bm) * (16 * bn)) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimC
  have hKlt : 32 * (kLoop + 1) < 2 ^ 32 := by
    have : 32 * (kLoop + 1) ≤ 2 * (16 * bm) * (32 * (kLoop + 1)) :=
      Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hkLlt : kLoop < 2 ^ 32 := by omega
  have hNlt : 16 * bn < 2 ^ 32 := by
    have : 16 * bn ≤ 4 * (16 * bm) * (16 * bn) :=
      Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hTix : 16 * ti < 2 ^ 32 := by
    have h1 : 16 * ti ≤ 16 * bm := Nat.mul_le_mul_left _ (by omega)
    have hbm1 : 16 * bm ≤ 4 * (16 * bm) * (16 * bn) := by
      calc 16 * bm ≤ 4 * (16 * bm) := Nat.le_mul_of_pos_left _ (by omega)
        _ ≤ (4 * (16 * bm)) * (16 * bn) := Nat.le_mul_of_pos_right _ (by omega)
    omega
  have hTjx : 16 * tj < 2 ^ 32 := by
    have h1 : 16 * tj ≤ 16 * bn := Nat.mul_le_mul_left _ (by omega)
    omega
  have hProdA : ∀ l : Fin 32, (32 * (kLoop + 1)) * (ti * 16 + l.val % 16) < 2 ^ 31 := by
    intro l
    have hl := l.isLt
    have hm1 : ti * 16 + l.val % 16 < 16 * bm := by omega
    have h1 : (32 * (kLoop + 1)) * (ti * 16 + l.val % 16) ≤ (32 * (kLoop + 1)) * (16 * bm) :=
      Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_comm (32 * (kLoop + 1)) (16 * bm)] at h1
    omega
  have hProdB : ∀ l : Fin 32, (32 * (kLoop + 1)) * (tj * 16 + l.val % 16) < 2 ^ 31 := by
    intro l
    have hl := l.isLt
    have hm1 : tj * 16 + l.val % 16 < 16 * bn := by omega
    have h1 : (32 * (kLoop + 1)) * (tj * 16 + l.val % 16) ≤ (32 * (kLoop + 1)) * (16 * bn) :=
      Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_comm (32 * (kLoop + 1)) (16 * bn)] at h1
    omega
  have hProdC : ∀ l : Fin 32, (16 * bn) * (ti * 16 + l.val / 16) < 2 ^ 30 := by
    intro l
    have hl := l.isLt
    have hm1 : ti * 16 + l.val / 16 < 16 * bm := by omega
    have h1 : (16 * bn) * (ti * 16 + l.val / 16) ≤ (16 * bn) * (16 * bm) :=
      Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_comm (16 * bn) (16 * bm)] at h1
    omega
  have hAccSub : ∀ (m : Nat) (row col : Fin 16), m ≤ 32 * (kLoop + 1) →
      (List.range m).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 ≤
      (List.range (32 * (kLoop + 1))).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 := by
    intro m row col hm
    rw [show 32 * (kLoop + 1) = m + (32 * (kLoop + 1) - m) by omega, List.range_add, List.foldl_append]
    generalize ((List.range m).foldl
      (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0) = baseSum
    clear hm
    induction (List.range (32 * (kLoop + 1) - m)) generalizing baseSum with
    | nil => simp
    | cons x xs ih =>
        simp only [List.map_cons, List.foldl_cons]
        have ih' := ih (baseSum + A (ti * 16 + row.val) (m + x) * B (m + x) (tj * 16 + col.val))
        omega
  have hAccPref : ∀ (t : Nat) (row col : Fin 16), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 16 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 16 + col.val)) 0 < 2 ^ 24 := by
    intro t row col ht
    rw [range_foldl_step16 (fun k => A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) t]
    have hle := hAccSub (16 * (t + 1)) row col (by omega)
    exact Nat.lt_of_le_of_lt hle (hAcc row col)
  have hBoundA : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32 := by
    intro kTile l hkT
    have hl := l.isLt
    have hm1 : ti * 16 + l.val % 16 + 1 ≤ 16 * bm := by omega
    have hmul : (ti * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) ≤ (16 * bm) * (32 * (kLoop + 1)) :=
      Nat.mul_le_mul_right _ hm1
    have hstep : (ti * 16 + l.val % 16) * (32 * (kLoop + 1)) + 32 * (kLoop + 1) =
        (ti * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) := by
      simp only [Nat.add_mul, Nat.one_mul]
    omega
  have hBoundB : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32 := by
    intro kTile l hkT
    have hl := l.isLt
    have hm1 : tj * 16 + l.val % 16 + 1 ≤ 16 * bn := by omega
    have hmul : (tj * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) ≤ (16 * bn) * (32 * (kLoop + 1)) :=
      Nat.mul_le_mul_right _ hm1
    have hstep : (tj * 16 + l.val % 16) * (32 * (kLoop + 1)) + 32 * (kLoop + 1) =
        (tj * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) := by
      simp only [Nat.add_mul, Nat.one_mul]
    omega
  have hBoundC : ∀ (ele : Nat) (l : Fin 32), ele < 8 →
      4 * ((ti * 16 + (2 * ele + l.val / 16)) * (16 * bn) + tj * 16 + l.val % 16) < 2 ^ 32 := by
    intro ele l hele
    have hl := l.isLt
    have hm1 : ti * 16 + (2 * ele + l.val / 16) + 1 ≤ 16 * bm := by omega
    have hmul : (ti * 16 + (2 * ele + l.val / 16) + 1) * (16 * bn) ≤ (16 * bm) * (16 * bn) :=
      Nat.mul_le_mul_right _ hm1
    have hstep : (ti * 16 + (2 * ele + l.val / 16)) * (16 * bn) + 16 * bn =
        (ti * 16 + (2 * ele + l.val / 16) + 1) * (16 * bn) := by
      simp only [Nat.add_mul, Nat.one_mul]
    omega
  roof_bv_exec
  refine roofBvWP_pingPong (PingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit) kLoop ?_ ?_ ?_ ?_
  · exact prolog_wp bm bn kLoop ti tj aPtr bPtr cPtr wgZ hKlt hTix hTjx
      hProdA hProdB hBoundA hBoundB A B hbmInit hA_mem hB_mem
  · intro i hi st hInv
    refine ⟨by rw [hInv.s20, hInv.s13]; roof_bv_word, ?_⟩
    exact roofBvWP_mono
      (phase0_wp bm bn kLoop ti tj i hi aPtr bPtr cPtr hBoundA hBoundB A B hA_val hB_val hAccPref hbmInit hA_mem hB_mem st hInv)
      (fun stM hMid => roofBvWP_mono
        (phase1_wp bm bn kLoop ti tj i hi aPtr bPtr cPtr hkLlt hBoundA hBoundB A B hA_val hB_val hAccPref hbmInit hA_mem hB_mem stM hMid)
        (fun _ h => pingPongInv_updScc h _))
  · intro st hDone
    rw [hDone.s20, hDone.s13]
    roof_bv_word
  · intro stN hInvN
    exact epilog_wp bm bn kLoop ti tj aPtr bPtr cPtr hti htj hDimC hNlt hTix hTjx
      hProdC hBoundC A B hA_val hB_val hAccPref hbmInit stN hInvN

/-- Proof-carrying `VerifiedKernel` record consumed by `oplean_emit`. -/
def verified : VerifiedKernel where
  kernel := TiledWmmaGemmRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 16
  realizeProof := realizable_16waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := @tiledWmmaGemm_rdna3_bv_refines_hbm

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end TiledWmmaGemmRdna3

end OpLean.Examples
