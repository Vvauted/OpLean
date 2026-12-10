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
# Verified 4-Wave RDNA3 Fused IEEE-754 FMA + Butterfly Reduction (`FusedFmaReduceRdna3`)

Industrial multi-wave (`4 × Wave32 = 128` threads/workgroup, `gfx1100`) fused kernel combining:
* Coalesced per-lane HBM loads (`a[tid]`, `b[tid]`, `c[tid]`) and hardware IEEE-754 FP32 `v_fma`
  (`v_fma_f32`: `a * b + c`) formalized via `f32Fma_nat`.
* Scalar uniform control flow (`if_scalar "reduce_mode" s[12]`):
  - `mode ≠ 0`: workgroup-wide 7-stage butterfly reduction in LDS (`lds = 512B`, `4` waves / `128`
    threads) computing the exact CTA total sum for every lane.
  - `mode = 0`: direct elementwise fused FMA store (`out[tid] = a[tid] * b[tid] + c[tid]`).
* Proven **strictly zero-Mathlib** across all `4! = 24` wave interleavings via
  `WorkgroupSem` + `roof_wg_exec` + `roof_wg_if` + `roof_wg_loop` + `roofWgWP_of_ldsWrite`
  + `roofWgWP_of_hbmWrite`.
-/

@[expose] public section

namespace OpLean.Examples

open OpLean
open OpLean.AMDGPU
open OpLean.Lang
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

roof_kernel FusedFmaReduceRdna3 (G) where
  arch := "gfx1100"
  wavefront := 32
  lds := 512
  vgpr := 16
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 0
    wg_z := 0
    wi_mode := 0
    block_dim := (128, 1, 1)
    kargs [
      ptr_ro "a_ptr" at 0,
      ptr_ro "b_ptr" at 8,
      ptr_ro "c_ptr" at 16,
      ptr_rw "out_ptr" at 24,
      arg_u32 "mode" at 32,
      arg_u32 "n_ctas" at 36
    ]
  }
  body {
    cta_grid "fused_fma_reduce_4wave_rdna3" ctas G waves 4 {
      note "fetch_kernargs_and_global_idx"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      s_load_x2 s[10:11], s[0:1], off 24
      s_load_x2 s[12:13], s[0:1], off 32
      wait_lgkm 0
      s_lshl s[3], s[2], 7
      v_add_op v[2], s[3], v[0]
      v_shl v[2], 2, v[2]
      global_load v[3], addr v[2], saddr s[4:5], off 0 width b32 tx 1 elems 32
      global_load v[4], addr v[2], saddr s[6:7], off 0 width b32 tx 1 elems 32
      global_load v[5], addr v[2], saddr s[8:9], off 0 width b32 tx 1 elems 32
      wait_vm 0
      v_fma v[3], v[3], v[4], v[5] lane_flops 2
      if_scalar "reduce_mode" s[12] then {
        s_movk s[13], 16256
        s_lshl s[13], s[13], 16
        v_mov v[8], s[13]
        v_shl v[1], 2, v[0]
        lds_write addr v[1], v[3], off 0 width b32 swizzle linear(128) replays 0
        wait_lgkm 0
        barrier
        s_movk s[12], 1
        s_movk s[14], 0
        s_movk s[15], 7
        for_range "butterfly_128" s[14] < s[15] trips 7 {
          v_xor_op v[6], s[12], v[0]
          v_shl v[6], 2, v[6]
          lds_read v[5], addr v[6], off 0 width b32 swizzle linear(128) replays 0
          wait_lgkm 0
          v_fma v[3], v[5], v[8], v[3] lane_flops 2
          barrier
          lds_write addr v[1], v[3], off 0 width b32 swizzle linear(128) replays 0
          wait_lgkm 0
          barrier
          s_lshl s[12], s[12], 1
        }
        global_store v[3], addr v[2], saddr s[10:11], off 0 width b32 tx 1 elems 32
        wait_vs 0
        wait_vm 0
      } else {
        global_store v[3], addr v[2], saddr s[10:11], off 0 width b32 tx 1 elems 32
        wait_vs 0
        wait_vm 0
      }
    }
  }

namespace FusedFmaReduceRdna3

omit [OpLean.Lang.HwFp] in
/-- Sound AMDGPU CFG scoreboard safety (`vmcnt`/`lgkmcnt`/`vscnt`) across `if_scalar` and butterfly loop. -/
theorem sync_safe :
    GSyncTripleArch "gfx1100" emptyAbs FusedFmaReduceRdna3.body emptyAbs := by
  roof_sync
  refine GSyncTripleArch.conseq (pre' := emptyAbs) (post' := emptyAbs)
    (by decide) ?_ (by decide)
  refine GSyncTripleArch.ifScalar (tPost := emptyAbs) (ePost := emptyAbs)
    (by decide) ?_ (by roof_sync) (by decide) (by decide)
  roof_sync
  · roof_sync_loop emptyAbs
  · roof_sync

omit [OpLean.Lang.HwFp] in
/-- Verified register, alignment, and conflict-free LDS swizzle safety (`gfx1100`). -/
theorem layout_safe :
    GLayoutSafe FusedFmaReduceRdna3.body := by
  roof_layout using [FusedFmaReduceRdna3.kernel, FusedFmaReduceRdna3.body]

omit [OpLean.Lang.HwFp] in
/-- Verified AMDHSA 40-byte kernarg ABI and `(128, 1, 1)` 4-wave workgroup metadata. -/
theorem abi_valid :
    GAbiValid FusedFmaReduceRdna3.kernel := by
  roof_layout using [FusedFmaReduceRdna3.kernel]

omit [OpLean.Lang.HwFp] in
/-- Certified `16`-wave/SIMD occupancy (`vgpr := 16`, `sgpr := 16`, `agpr := 0`). -/
theorem realizable_16waves :
    GRealizable FusedFmaReduceRdna3.kernel 16 := by
  roof_layout using [FusedFmaReduceRdna3.kernel, FusedFmaReduceRdna3.body]

def costModel (env : String → Nat) : HardwareCost :=
  let nCtas := env "G"
  { hbmReadElems := 384 * nCtas
    hbmWriteElems := 128 * nCtas
    hbmTransactions := 16 * nCtas
    smemExtraReplays := 0
    flops := 8704 * nCtas
    syncBarriers := 15
    span := 60 }

omit [OpLean.Lang.HwFp] in
theorem cost_bound (env : String → Nat) :
    GCostBound env FusedFmaReduceRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [FusedFmaReduceRdna3.body]
  all_goals
    simp only [Nat.max_def]
    split_ifs <;> omega

/-- Host-side AMDHSA kernarg buffer (`a_ptr`, `b_ptr`, `c_ptr`, `out_ptr`, `mode`, `n_ctas`). -/
@[roof_simps, inline] def mkKernarg (aPtr bPtr cPtr outPtr : BitVec 64)
    (mode nCtas : BitVec 32) : Nat → BitVec 32 :=
  packBvKernarg
    [(0, .u64 aPtr), (8, .u64 bPtr), (16, .u64 cPtr), (24, .u64 outPtr),
     (32, .u32 mode), (36, .u32 nCtas)]

/-- Global byte address of element `wgX * 128 + idx` relative to 64-bit base pointer `ptr`. -/
@[inline] def elemAddr64 (ptr : BitVec 64) (wgX idx : Nat) : BitVec 64 :=
  ptr + BitVec.ofNat 64 (4 * (wgX * 128 + idx))

/-- Output CTA HBM footprint (`128` contiguous dwords). -/
def ctaOutAddrs64 (outPtr : BitVec 64) (wgX : Nat) (a : BitVec 64) : Prop :=
  ∃ idx : Fin 128, a = elemAddr64 outPtr wgX idx.val

omit [OpLean.Lang.HwFp] in
private lemma mod32_xor_lt (a b : Nat) : (a ^^^ b) % 32 = (a % 32) ^^^ (b % 32) := by
  apply Nat.eq_of_testBit_eq
  intro i
  change ((a ^^^ b) % 2 ^ 5).testBit i = ((a % 2 ^ 5) ^^^ (b % 2 ^ 5)).testBit i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.testBit_xor,
    Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  by_cases hi : i < 5 <;> simp [hi]

omit [OpLean.Lang.HwFp] in
private lemma xor_cancel_right {a b c : Nat} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

omit [OpLean.Lang.HwFp] in
/-- Exact 32-bank LDS conflict freedom for both contiguous writes and butterfly-XOR reads. -/
theorem lds_butterfly_conflict_free :
    ∀ (w : Fin 4) (k : Nat), k < 7 →
      LdsConflictFree32 (fun l : Fin 32 => 4 * ((w.val * 32 + l.val) ^^^ 2 ^ k)) ∧
      LdsConflictFree32 (fun l : Fin 32 => 4 * (w.val * 32 + l.val)) := by
  intro w k _hk
  refine ⟨?_, ?_⟩
  · intro l₁ l₂ heq
    have h1 := congrArg Fin.val heq
    dsimp only [bankOf] at h1
    have hs : ∀ x : Fin 32, (4 * ((w.val * 32 + x.val) ^^^ 2 ^ k)) / 4 % 32 =
        x.val ^^^ (2 ^ k % 32) := by
      intro x
      have hx := x.isLt
      have hd : (4 * ((w.val * 32 + x.val) ^^^ 2 ^ k)) / 4 =
          (w.val * 32 + x.val) ^^^ 2 ^ k := by omega
      rw [hd, mod32_xor_lt]
      have hm : (w.val * 32 + x.val) % 32 = x.val := by omega
      rw [hm]
    rw [hs l₁, hs l₂] at h1
    exact Fin.ext (xor_cancel_right h1)
  · intro l₁ l₂ heq
    have h1 := congrArg Fin.val heq
    dsimp only [bankOf] at h1
    have hl1 := l₁.isLt; have hl2 := l₂.isLt
    exact Fin.ext (by omega)

/-- Recursive specification of `k`-stage butterfly tree reduction over `f : Nat → Nat`. -/
def bSum (f : Nat → Nat) : Nat → Nat → Nat
  | 0, t => f t
  | k + 1, t => bSum f k t + bSum f k (t ^^^ 2 ^ k)

omit [OpLean.Lang.HwFp] in
private lemma testBit_mul_two_pow_add (m y p i : Nat) (hy : y < 2 ^ p) :
    (m * 2 ^ p + y).testBit i = if i < p then y.testBit i else m.testBit (i - p) := by
  by_cases hi : i < p
  · simp only [hi, ↓reduceIte]
    have hmod : (m * 2 ^ p + y) % 2 ^ p = y := by
      rw [Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hy]
    calc (m * 2 ^ p + y).testBit i
        = ((m * 2 ^ p + y) % 2 ^ p).testBit i := by rw [Nat.testBit_mod_two_pow]; simp [hi]
      _ = y.testBit i := by rw [hmod]
  · simp only [hi, ↓reduceIte]
    have hge : p ≤ i := by omega
    have hdiv : (m * 2 ^ p + y) / 2 ^ p = m := by
      have hp : 0 < 2 ^ p := Nat.pow_pos (by omega)
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hy, Nat.zero_add]
    have hsh : (m * 2 ^ p + y) >>> p = m := by rw [Nat.shiftRight_eq_div_pow, hdiv]
    have hi_eq : p + (i - p) = i := by omega
    calc (m * 2 ^ p + y).testBit i
        = ((m * 2 ^ p + y) >>> p).testBit (i - p) := by
            rw [Nat.testBit_shiftRight, hi_eq]
      _ = m.testBit (i - p) := by rw [hsh]

omit [OpLean.Lang.HwFp] in
private lemma xor_two_pow_of_lt {t k : Nat} (ht : t < 2 ^ k) :
    t ^^^ 2 ^ k = 1 * 2 ^ k + t := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, Nat.testBit_two_pow, testBit_mul_two_pow_add 1 t k i ht]
  by_cases hi : i < k
  · have hne : k ≠ i := by omega
    simp [hi, decide_eq_false hne]
  · simp only [hi, ↓reduceIte]
    have hti : t.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ht (Nat.pow_le_pow_right (by omega) (by omega)))
    rw [hti]
    by_cases hik : i = k
    · subst hik; simp [Nat.testBit_zero]
    · have hpos : 0 < i - k := by omega
      have h1tb : Nat.testBit 1 (i - k) = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : 1 < 2 ^ 1)
          (Nat.pow_le_pow_right (by omega) hpos))
      rw [h1tb, decide_eq_false (Ne.symm hik)]
      rfl

omit [OpLean.Lang.HwFp] in
private lemma xor_two_pow_add_of_lt {t k : Nat} (ht : t < 2 ^ k) :
    (1 * 2 ^ k + t) ^^^ 2 ^ k = t := by
  rw [← xor_two_pow_of_lt ht, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

omit [OpLean.Lang.HwFp] in
private lemma xor_even_two_pow_add_of_lt {m t k : Nat} (ht : t < 2 ^ k) :
    ((2 * m) * 2 ^ k + t) ^^^ 2 ^ k = (2 * m + 1) * 2 ^ k + t := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, testBit_mul_two_pow_add (2 * m) t k i ht,
    testBit_mul_two_pow_add (2 * m + 1) t k i ht, Nat.testBit_two_pow]
  by_cases hi : i < k
  · have hne : k ≠ i := by omega
    simp [hi, decide_eq_false hne]
  · simp only [hi, ↓reduceIte]
    by_cases hik : i = k
    · subst hik
      simp [Nat.testBit_zero]
    · have hgt : 0 < i - k := by omega
      have hk1 : i - k = 1 + (i - k - 1) := by omega
      have hdiv : (2 * m + 1).testBit (i - k) = (2 * m).testBit (i - k) := by
        rw [show i - k = (i - k - 1) + 1 by omega, Nat.add_comm (i - k - 1) 1,
          ← Nat.testBit_shiftRight, ← Nat.testBit_shiftRight,
          Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.pow_one,
          show (2 * m + 1) / 2 = m by omega, show (2 * m) / 2 = m by omega]
      simp [decide_eq_false (Ne.symm hik), hdiv]

omit [OpLean.Lang.HwFp] in
private lemma xor_odd_two_pow_add_of_lt {m t k : Nat} (ht : t < 2 ^ k) :
    ((2 * m + 1) * 2 ^ k + t) ^^^ 2 ^ k = (2 * m) * 2 ^ k + t := by
  rw [← xor_even_two_pow_add_of_lt ht, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

omit [OpLean.Lang.HwFp] in
private lemma mul_two_pow_succ_even (m k : Nat) :
    m * 2 ^ (k + 1) = (2 * m) * 2 ^ k := by
  rw [Nat.pow_succ', ← Nat.mul_assoc, Nat.mul_comm m 2]

omit [OpLean.Lang.HwFp] in
private lemma bSum_mul_two_pow_shift (f : Nat → Nat) (k m t : Nat) (ht : t < 2 ^ k) :
    bSum f k (m * 2 ^ k + t) = bSum (fun i => f (m * 2 ^ k + i)) k t := by
  induction k generalizing f m t with
  | zero => rfl
  | succ k ih =>
      simp only [bSum]
      have hfn1 : (fun i => f ((2 * m) * 2 ^ k + i)) = (fun i => f (m * 2 ^ (k + 1) + i)) := by
        funext i; rw [mul_two_pow_succ_even]
      have hfn2 : (fun i => f ((2 * m + 1) * 2 ^ k + i)) =
          (fun i => f (m * 2 ^ (k + 1) + (2 ^ k + i))) := by
        funext i
        rw [Nat.add_mul, Nat.one_mul, ← mul_two_pow_succ_even, Nat.add_assoc]
      by_cases hlt : t < 2 ^ k
      · have hx1 := xor_two_pow_of_lt hlt
        have hx2 := xor_even_two_pow_add_of_lt (m := m) hlt
        rw [mul_two_pow_succ_even m k, ih f (2 * m) t hlt, hx2, ih f (2 * m + 1) t hlt, hfn1, hfn2]
        conv_rhs => rw [hx1, ih (fun i => f (m * 2 ^ (k + 1) + i)) 1 t hlt, Nat.one_mul]
      · have hr : t - 2 ^ k < 2 ^ k := by omega
        have ht_eq : t = 1 * 2 ^ k + (t - 2 ^ k) := by omega
        have hxr : t ^^^ 2 ^ k = t - 2 ^ k := by
          conv_lhs => rw [ht_eq]
          exact xor_two_pow_add_of_lt hr
        have heq1 : m * 2 ^ (k + 1) + t = (2 * m + 1) * 2 ^ k + (t - 2 ^ k) := by
          rw [mul_two_pow_succ_even, Nat.add_mul, Nat.one_mul, Nat.add_assoc]
          congr 1; omega
        have hx2 := xor_odd_two_pow_add_of_lt (m := m) hr
        rw [heq1, ih f (2 * m + 1) (t - 2 ^ k) hr, hx2, ih f (2 * m) (t - 2 ^ k) hr, hfn1, hfn2]
        conv_rhs => rw [hxr, ht_eq, ih (fun i => f (m * 2 ^ (k + 1) + i)) 1 (t - 2 ^ k) hr, Nat.one_mul, Nat.add_sub_cancel_left]

omit [OpLean.Lang.HwFp] in
private lemma range_sum_add (f : Nat → Nat) (m n : Nat) :
    (List.range (m + n)).foldl (fun s j => s + f j) 0 =
      (List.range m).foldl (fun s j => s + f j) 0 +
      (List.range n).foldl (fun s j => s + f (m + j)) 0 := by
  induction n generalizing m with
  | zero => simp
  | succ n ih =>
      rw [← Nat.add_assoc, List.range_succ, List.range_succ,
        List.foldl_append, List.foldl_append, List.foldl_cons, List.foldl_nil,
        List.foldl_cons, List.foldl_nil, ih]
      omega

omit [OpLean.Lang.HwFp] in
theorem bSum_eq_range_sum (f : Nat → Nat) :
    ∀ (k t : Nat), t < 2 ^ k →
      bSum f k t = (List.range (2 ^ k)).foldl (fun s j => s + f j) 0
  | 0, t, ht => by
      have : t = 0 := by omega
      subst this; simp [bSum]
  | k + 1, t, ht => by
      simp only [bSum]
      have hsum_split : (List.range (2 ^ (k + 1))).foldl (fun s j => s + f j) 0 =
          (List.range (2 ^ k)).foldl (fun s j => s + f j) 0 +
          (List.range (2 ^ k)).foldl (fun s j => s + f (1 * 2 ^ k + j)) 0 := by
        rw [Nat.pow_succ, Nat.mul_two, range_sum_add f (2 ^ k) (2 ^ k), Nat.one_mul]
      by_cases hlt : t < 2 ^ k
      · rw [bSum_eq_range_sum f k t hlt, xor_two_pow_of_lt hlt,
          bSum_mul_two_pow_shift f k 1 t hlt,
          bSum_eq_range_sum (fun i => f (1 * 2 ^ k + i)) k t hlt, ← hsum_split]
      · have hr : t - 2 ^ k < 2 ^ k := by omega
        have ht_eq : t = 1 * 2 ^ k + (t - 2 ^ k) := by omega
        have hxr : t ^^^ 2 ^ k = t - 2 ^ k := by
          conv_lhs => rw [ht_eq]
          exact xor_two_pow_add_of_lt hr
        rw [hxr, bSum_eq_range_sum f k (t - 2 ^ k) hr]
        conv_lhs => rw [ht_eq]
        rw [bSum_mul_two_pow_shift f k 1 (t - 2 ^ k) hr,
          bSum_eq_range_sum (fun i => f (1 * 2 ^ k + i)) k (t - 2 ^ k) hr,
          Nat.add_comm, ← hsum_split]

omit [OpLean.Lang.HwFp] in
private lemma bSum_block_le_total (f : Nat → Nat) :
    ∀ k m t, k ≤ 7 → m * 2 ^ k < 128 → t < 2 ^ k →
      bSum f k (m * 2 ^ k + t) ≤ (List.range 128).foldl (fun s j => s + f j) 0 := by
  intro k m t hk hm ht
  rw [bSum_mul_two_pow_shift f k m t ht,
    bSum_eq_range_sum (fun i => f (m * 2 ^ k + i)) k t ht]
  have h1 : (List.range 128).foldl (fun s j => s + f j) 0 =
      (List.range (m * 2 ^ k + 2 ^ k)).foldl (fun s j => s + f j) 0 +
      (List.range (128 - (m * 2 ^ k + 2 ^ k))).foldl
        (fun s j => s + f (m * 2 ^ k + 2 ^ k + j)) 0 := by
    have hdiv : 2 ^ k ∣ 128 := by
      have : 128 = 2 ^ 7 := rfl
      rw [this]
      exact Nat.pow_dvd_pow 2 hk
    have hle : m * 2 ^ k + 2 ^ k ≤ 128 := by
      rcases hdiv with ⟨q, hq⟩
      have hq' : m < q := by
        by_contra hge
        have : q ≤ m := by omega
        have : 2 ^ 7 ≤ m * 2 ^ k := by
          calc 2 ^ 7 = 2 ^ k * q := hq
            _ = q * 2 ^ k := Nat.mul_comm _ _
            _ ≤ m * 2 ^ k := Nat.mul_le_mul_right _ this
        omega
      calc m * 2 ^ k + 2 ^ k = (m + 1) * 2 ^ k := by simp [Nat.add_mul]
        _ ≤ q * 2 ^ k := Nat.mul_le_mul_right _ hq'
        _ = 2 ^ k * q := Nat.mul_comm _ _
        _ = 128 := hq.symm
    have heq : 128 = (m * 2 ^ k + 2 ^ k) + (128 - (m * 2 ^ k + 2 ^ k)) := by omega
    conv_lhs => rw [heq]
    exact range_sum_add f (m * 2 ^ k + 2 ^ k) (128 - (m * 2 ^ k + 2 ^ k))
  have h2 := range_sum_add f (m * 2 ^ k) (2 ^ k)
  omega

omit [OpLean.Lang.HwFp] in
private lemma bSum_le_total (f : Nat → Nat) (k t : Nat) (hk : k ≤ 7) (ht : t < 128) :
    bSum f k t ≤ (List.range 128).foldl (fun s j => s + f j) 0 := by
  have hp : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have heq : (t / 2 ^ k) * 2 ^ k + t % 2 ^ k = t := by
    have h := Nat.div_add_mod t (2 ^ k)
    rw [Nat.mul_comm] at h
    exact h
  have hmq : (t / 2 ^ k) * 2 ^ k ≤ t := by omega
  rw [← heq]
  exact bSum_block_le_total f k (t / 2 ^ k) (t % 2 ^ k) hk (by omega) (Nat.mod_lt t hp)

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl7 (x : Nat) (hx : 128 * x < 2 ^ 32) :
    BitVec.ofNat 32 x <<< 7 = BitVec.ofNat 32 (128 * x) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl2_elem (base idx : Nat) (h : 4 * (base + idx) < 2 ^ 32) :
    ((BitVec.ofNat 32 base + BitVec.ofNat 32 idx) <<< ((2#32).toNat % 32)) =
      BitVec.ofNat 32 (4 * (base + idx)) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl2_elem_to64 (base idx : Nat) (h : 4 * (base + idx) < 2 ^ 32) :
    ((BitVec.ofNat 32 base + BitVec.ofNat 32 idx) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (4 * (base + idx)) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_movk_f32_one :
    16256#32 <<< 16 = natToF32Bits 1 := by
  decide

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl2_tid (t : Nat) (ht : 4 * t < 2 ^ 32) :
    BitVec.ofNat 32 t <<< ((2#32).toNat % 32) = BitVec.ofNat 32 (4 * t) := by
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl2_tid_toNat (t : Nat) (ht : 4 * t < 2 ^ 32) :
    (BitVec.ofNat 32 t <<< ((2#32).toNat % 32)).toNat = 4 * t := by
  rw [bv32_shl2_tid t ht, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ht]

omit [OpLean.Lang.HwFp] in
private lemma bv32_xor_comm_pow2 (k : Nat) (t : Nat) (hk : k < 7) (ht : t < 128) :
    (BitVec.ofNat 32 (2 ^ k) ^^^ BitVec.ofNat 32 t) = BitVec.ofNat 32 (t ^^^ 2 ^ k) := by
  have h1 : 2 ^ k < 128 := Nat.pow_lt_pow_right (by omega) hk
  rw [BitVec.xor_comm]
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl2_xor (k t : Nat) (hk : k < 7) (ht : t < 128) :
    (BitVec.ofNat 32 (t ^^^ 2 ^ k) <<< ((2#32).toNat % 32)).toNat = 4 * (t ^^^ 2 ^ k) := by
  have h1 : 2 ^ k < 128 := Nat.pow_lt_pow_right (by omega) hk
  have hx : t ^^^ 2 ^ k < 128 := Nat.xor_lt_two_pow (n := 7) ht h1
  exact bv32_shl2_tid_toNat (t ^^^ 2 ^ k) (by omega)

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl1_pow2 (k : Nat) (hk : k < 7) :
    BitVec.ofNat 32 (2 ^ k) <<< ((1#32).toNat % 32) = BitVec.ofNat 32 (2 ^ (k + 1)) := by
  have h1 : 2 ^ k < 128 := Nat.pow_lt_pow_right (by omega) hk
  have h2 : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ]; omega
  rw [h2]
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv64_add_left_cancel {a b c : BitVec 64} (h : a + b = a + c) : b = c := by
  apply BitVec.eq_of_toNat_eq
  have h1 := congrArg BitVec.toNat h
  simp only [BitVec.toNat_add] at h1
  have ha := a.isLt; have hb := b.isLt; have hc := c.isLt
  omega

omit [OpLean.Lang.HwFp] in
private lemma elemAddr64_inj (outPtr : BitVec 64) (wgX : Nat) (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∀ i₁ i₂ : Fin 128, elemAddr64 outPtr wgX i₁.val = elemAddr64 outPtr wgX i₂.val → i₁ = i₂ := by
  intro i₁ i₂ heq
  have hi1 := i₁.isLt; have hi2 := i₂.isLt
  simp only [elemAddr64] at heq
  have heq' := bv64_add_left_cancel heq
  have hn := congrArg BitVec.toNat heq'
  simp only [BitVec.toNat_ofNat] at hn
  have hlt1 : 4 * (wgX * 128 + i₁.val) < 2 ^ 64 := by omega
  have hlt2 : 4 * (wgX * 128 + i₂.val) < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hn
  exact Fin.ext (by omega)

/-- Per-wave state invariant right after computing elementwise IEEE-754 FMA before `if_scalar`. -/
structure WavePostFmaInv (outPtr : BitVec 64) (mode : BitVec 32) (wgX : Nat)
    (val0 : Nat → Nat) (w : Fin 4) (wp : BvWavePriv 32) : Prop where
  s10 : wp.sgprs 10 = (bvSplitPtr64 outPtr).1
  s11 : wp.sgprs 11 = (bvSplitPtr64 outPtr).2
  s12 : wp.sgprs 12 = mode
  v0 : ∀ l : Fin 32, wp.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v2 : ∀ l : Fin 32, wp.vgprs l 2 = BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))
  v3 : ∀ l : Fin 32, wp.vgprs l 3 = natToF32Bits (val0 (w.val * 32 + l.val))

/-- Per-wave state invariant across the 7-stage butterfly reduction loop. -/
structure WaveButterflyInv (outPtr : BitVec 64) (wgX : Nat) (val0 : Nat → Nat)
    (w : Fin 4) (k : Nat) (wp : BvWavePriv 32) : Prop where
  s10 : wp.sgprs 10 = (bvSplitPtr64 outPtr).1
  s11 : wp.sgprs 11 = (bvSplitPtr64 outPtr).2
  s12 : wp.sgprs 12 = BitVec.ofNat 32 (2 ^ k)
  s14 : wp.sgprs 14 = BitVec.ofNat 32 k
  s15 : wp.sgprs 15 = 7#32
  v0 : ∀ l : Fin 32, wp.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v1 : ∀ l : Fin 32, wp.vgprs l 1 = BitVec.ofNat 32 (4 * (w.val * 32 + l.val))
  v2 : ∀ l : Fin 32, wp.vgprs l 2 = BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))
  v3 : ∀ l : Fin 32, wp.vgprs l 3 = natToF32Bits (bSum val0 k (w.val * 32 + l.val))
  v8 : ∀ l : Fin 32, wp.vgprs l 8 = natToF32Bits 1

/-- Workgroup invariant across the 7-stage butterfly reduction loop. -/
structure WgButterflyInv (outPtr : BitVec 64) (wgX : Nat) (val0 : Nat → Nat)
    (hbmInit : BitVec 64 → BitVec 32) (k : Nat) (st : BvWorkgroupState 4 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  waves_inv : ∀ w : Fin 4, WaveButterflyInv outPtr wgX val0 w k (st.waves w)
  lds_vals : ∀ t < 128, st.lds (4 * t) = natToF32Bits (bSum val0 k t)

/-- Per-wave invariant across the read-only first half (`lds_read` + `v_fma`) of butterfly iter `k`. -/
structure WaveButterflyMidInv (outPtr : BitVec 64) (wgX : Nat) (val0 : Nat → Nat)
    (w : Fin 4) (k : Nat) (wp : BvWavePriv 32) : Prop where
  s10 : wp.sgprs 10 = (bvSplitPtr64 outPtr).1
  s11 : wp.sgprs 11 = (bvSplitPtr64 outPtr).2
  s12 : wp.sgprs 12 = BitVec.ofNat 32 (2 ^ k)
  s14 : wp.sgprs 14 = BitVec.ofNat 32 k
  s15 : wp.sgprs 15 = 7#32
  v0 : ∀ l : Fin 32, wp.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v1 : ∀ l : Fin 32, wp.vgprs l 1 = BitVec.ofNat 32 (4 * (w.val * 32 + l.val))
  v2 : ∀ l : Fin 32, wp.vgprs l 2 = BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))
  v3 : ∀ l : Fin 32, wp.vgprs l 3 = natToF32Bits (bSum val0 (k + 1) (w.val * 32 + l.val))
  v8 : ∀ l : Fin 32, wp.vgprs l 8 = natToF32Bits 1

private def ownedWaveLds (w : Fin 4) (a : Nat) : Prop :=
  ∃ l : Fin 32, a = 4 * (w.val * 32 + l.val)

omit [OpLean.Lang.HwFp] in
private lemma ownedWaveLds_disj :
    ∀ w₁ w₂ : Fin 4, ∀ a, w₁ ≠ w₂ → ownedWaveLds w₁ a → ¬ ownedWaveLds w₂ a := by
  rintro w₁ w₂ a hne ⟨l₁, rfl⟩ ⟨l₂, heq⟩
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  exact hne (Fin.ext (by omega))

private def ownedWaveHbm (outPtr : BitVec 64) (wgX : Nat) (w : Fin 4) (a : BitVec 64) : Prop :=
  ∃ l : Fin 32, a = elemAddr64 outPtr wgX (w.val * 32 + l.val)

omit [OpLean.Lang.HwFp] in
private lemma ownedWaveHbm_disj (outPtr : BitVec 64) (wgX : Nat)
    (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∀ w₁ w₂ : Fin 4, ∀ a, w₁ ≠ w₂ →
      ownedWaveHbm outPtr wgX w₁ a → ¬ ownedWaveHbm outPtr wgX w₂ a := by
  rintro w₁ w₂ a hne ⟨l₁, rfl⟩ ⟨l₂, heq⟩
  have hw1 := w₁.isLt; have hw2 := w₂.isLt; have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hinj := elemAddr64_inj outPtr wgX hbound
    ⟨w₁.val * 32 + l₁.val, by omega⟩ ⟨w₂.val * 32 + l₂.val, by omega⟩ heq
  have hval := congrArg Fin.val hinj
  dsimp only at hval
  exact hne (Fin.ext (by omega))

/--
**Schedule-Universal Multi-Wave RDNA3 Fused FMA + Butterfly Reduction Refinement**:
Across all `4! = 24` wave schedules, proves bit-exact IEEE-754 FP32 output in both modes
(`mode ≠ 0`: CTA-wide 128-lane butterfly reduction of `a*b+c`; `mode = 0`: elementwise `a*b+c`)
and full HBM frame preservation outside the `128`-element CTA output slice.
-/
theorem fusedFmaReduce_rdna3_wg_refines_hbm
    (G wgX : Nat) (aPtr bPtr cPtr outPtr : BitVec 64) (mode wgY wgZ : BitVec 32)
    (hwgX : wgX < G) (hG : G < 2 ^ 18)
    (aAt bAt cAt : Nat → Nat)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA : ∀ t : Fin 128, hbmInit (elemAddr64 aPtr wgX t.val) = natToF32Bits (aAt t.val))
    (hB : ∀ t : Fin 128, hbmInit (elemAddr64 bPtr wgX t.val) = natToF32Bits (bAt t.val))
    (hC : ∀ t : Fin 128, hbmInit (elemAddr64 cPtr wgX t.val) = natToF32Bits (cAt t.val))
    (hElemLt : ∀ t : Fin 128,
      aAt t.val < 2 ^ 24 ∧ bAt t.val < 2 ^ 24 ∧ cAt t.val < 2 ^ 24 ∧
      aAt t.val * bAt t.val + cAt t.val < 2 ^ 24)
    (hSumLt : mode ≠ 0#32 →
      (List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0 < 2 ^ 24) :
    let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
    let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 wgX) wgY wgZ
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec FusedFmaReduceRdna3.compiled st₀ stF ∧
      (∀ t : Fin 128,
        if mode ≠ 0#32 then
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits ((List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0)
        else
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits (aAt t.val * bAt t.val + cAt t.val)) ∧
      (∀ a : BitVec 64, ¬ ctaOutAddrs64 outPtr wgX a → stF.hbm a = hbmInit a) := by
  dsimp only
  let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
  let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
    (BitVec.ofNat 32 wgX) wgY wgZ
  let val0 : Nat → Nat := fun j => aAt j * bAt j + cAt j
  have hbound : 4 * (wgX * 128 + 128) < 2 ^ 32 := by omega
  have h128wg : 128 * wgX < 2 ^ 32 := by omega
  roof_wg_exec
  roof_wg_split 14
  refine roofWgWP_of_readOnly
    (P := fun w ws => WavePostFmaInv outPtr mode wgX val0 w (privOfWaveState ws)) ?_ ?_
  · intro w
    have hw := w.isLt
    have hOff : ∀ l : Fin 32,
        ((BitVec.ofNat 32 (128 * wgX) + BitVec.ofNat 32 (w.val * 32 + l.val)) <<< ((2#32).toNat % 32)) =
          BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
      intro l; have hl := l.isLt
      simpa [Nat.mul_comm 128 wgX] using bv32_shl2_elem (128 * wgX) (w.val * 32 + l.val) (by omega)
    have hOff64 : ∀ l : Fin 32,
        ((BitVec.ofNat 32 (128 * wgX) + BitVec.ofNat 32 (w.val * 32 + l.val)) <<<
            ((2#32).toNat % 32)).zeroExtend 64 =
          BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
      intro l; have hl := l.isLt
      simpa [Nat.mul_comm 128 wgX] using bv32_shl2_elem_to64 (128 * wgX) (w.val * 32 + l.val) (by omega)
    have hAt : ∀ l : Fin 32,
        hbmInit (aPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val)))) =
          natToF32Bits (aAt (w.val * 32 + l.val)) := fun l =>
      hA ⟨w.val * 32 + l.val, by have := l.isLt; omega⟩
    have hBt : ∀ l : Fin 32,
        hbmInit (bPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val)))) =
          natToF32Bits (bAt (w.val * 32 + l.val)) := fun l =>
      hB ⟨w.val * 32 + l.val, by have := l.isLt; omega⟩
    have hCt : ∀ l : Fin 32,
        hbmInit (cPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val)))) =
          natToF32Bits (cAt (w.val * 32 + l.val)) := fun l =>
      hC ⟨w.val * 32 + l.val, by have := l.isLt; omega⟩
    have hFma : ∀ l : Fin 32,
        f32Fma (natToF32Bits (aAt (w.val * 32 + l.val)))
            (natToF32Bits (bAt (w.val * 32 + l.val)))
          (natToF32Bits (cAt (w.val * 32 + l.val))) =
          natToF32Bits (val0 (w.val * 32 + l.val)) := by
      intro l
      have hl := l.isLt
      have hE := hElemLt ⟨w.val * 32 + l.val, by omega⟩
      exact f32Fma_nat _ _ _ hE.1 hE.2.1 hE.2.2.2
    have hv0_init : ∀ l : Fin 32, (waveView st₀ w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) :=
      fun l => by simp [st₀, waveView, abiInitBvWorkgroupState_waves_vgprs]
    roof_bv_exec [bv32_shl7 _ h128wg, hv0_init, hOff64, hAt, hBt, hCt, hFma]
    refine ⟨?_, ?_, ?_⟩
    · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · roof_bv_peel; roof_bv_simp
      · roof_bv_peel; roof_bv_simp
      · roof_bv_peel; roof_bv_simp
      · intro l; roof_bv_peel; roof_bv_simp [hv0_init l]
      · intro l; roof_bv_peel; exact hOff l
      · intro l; roof_bv_peel
    · roof_bv_peel
    · roof_bv_peel
  · intro stepOut hP hHbm hLds
    let st1 : BvWorkgroupState 4 32 := { st₀ with «waves» := fun w => privOfWaveState (stepOut w) }
    have hSt1Eq : ∀ w, st1.waves w = privOfWaveState (stepOut w) := fun _ => rfl
    roof_wg_if
    · by_cases hm : mode = 0#32
      · right; intro w; rw [hSt1Eq w, (hP w).s12, hm]
      · left; intro w; rw [hSt1Eq w, (hP w).s12]; exact hm
    · intro hModeNe
      have hmNe : mode ≠ 0#32 := by
        have := hModeNe ⟨0, by decide⟩
        rwa [hSt1Eq ⟨0, by decide⟩, (hP ⟨0, by decide⟩).s12] at this
      have hTotLt := hSumLt hmNe
      let st1T : BvWorkgroupState 4 32 := setAllWavesScc st1 true
      let privOutA : Fin 4 → BvWavePriv 32 := fun w =>
        let ws := st1T.waves w
        { sgprs := fun r =>
            if r = 13 then natToF32Bits 1
            else if r = 12 then 1#32
            else if r = 14 then 0#32
            else if r = 15 then 7#32
            else ws.sgprs r
          vgprs := fun l r =>
            if r = 8 then natToF32Bits 1
            else if r = 1 then BitVec.ofNat 32 (4 * (w.val * 32 + l.val))
            else ws.vgprs l r
          agprs := ws.agprs
          scc := true }
      let ldsOutA : Fin 4 → Nat → BitVec 32 := fun w a =>
        if h : ∃ l : Fin 32, a = 4 * (w.val * 32 + l.val) then
          natToF32Bits (val0 (w.val * 32 + (Classical.choose h).val))
        else st1T.lds a
      roof_wg_split 10
      refine roofWgWP_of_ldsWrite ownedWaveLds ownedWaveLds_disj privOutA ldsOutA ?_ ?_
      · intro w ldsCur _hLdsCur
        have hwP := hP w
        have hv0 : ∀ l : Fin 32, (stepOut w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := hwP.v0
        have hv3 : ∀ l : Fin 32, (stepOut w).vgprs l 3 = natToF32Bits (val0 (w.val * 32 + l.val)) := hwP.v3
        have hw := w.isLt
        have hShl : ∀ l : Fin 32,
            (BitVec.ofNat 32 (w.val * 32 + l.val) <<< ((2#32).toNat % 32)).toNat =
              4 * (w.val * 32 + l.val) := fun l =>
          bv32_shl2_tid_toNat _ (by have := l.isLt; omega)
        have hShlBv : ∀ l : Fin 32,
            BitVec.ofNat 32 (w.val * 32 + l.val) <<< ((2#32).toNat % 32) =
              BitVec.ofNat 32 (4 * (w.val * 32 + l.val)) := fun l =>
          bv32_shl2_tid _ (by have := l.isLt; omega)
        roof_bv_exec [hv0, hv3, hShl, bv32_movk_f32_one]
        refine ⟨?_, ?_, ?_, ?_⟩
        · roof_bv_peel
        · intro a ha
          have ha' : ∀ l : Fin 32, 4 * (w.val * 32 + l.val) ≠ a := fun l heq => ha ⟨l, heq.symm⟩
          exact bvWriteLanesNat_outside ldsCur _ _ ha'
        · apply BvWavePriv.ext_fields
          · funext reg; dsimp only [privOutA, st1T, st1, setAllWavesScc]
            split_ifs with h13 h12 h14 h15
            · subst h13; roof_bv_peel
            · subst h12; roof_bv_peel
            · subst h14; roof_bv_peel
            · subst h15; roof_bv_peel
            · roof_bv_peel
          · funext l reg; dsimp only [privOutA, st1T, st1, setAllWavesScc]
            split_ifs with hr8 hr1
            · subst hr8; roof_bv_peel
            · subst hr1; roof_bv_peel; exact hShlBv l
            · roof_bv_peel
          · dsimp only [privOutA, st1T, st1, setAllWavesScc]; roof_bv_peel
          · dsimp only [privOutA, st1T, st1, setAllWavesScc]; roof_bv_peel; try decide
        · intro a ⟨l₀, hl₀⟩
          subst hl₀
          dsimp only [ldsOutA]
          have hEx : ∃ l : Fin 32, 4 * (w.val * 32 + l₀.val) = 4 * (w.val * 32 + l.val) := ⟨l₀, rfl⟩
          split_ifs
          have hch := Classical.choose_spec hEx
          have hlEq : l₀ = Classical.choose hEx := Fin.ext (by omega)
          have hInj : ∀ l₁ l₂ : Fin 32,
              4 * (w.val * 32 + l₁.val) = 4 * (w.val * 32 + l₂.val) → l₁ = l₂ :=
            fun l₁ l₂ heq => Fin.ext (by omega)
          rw [← hlEq]
          exact bvWriteLanesNat_eq_of_inj ldsCur _ _ hInj l₀
      · intro outLds hIn _hUn
        refine roofWgWP_seq ?_
        roof_wg_loop (WgButterflyInv outPtr wgX val0 hbmInit), 7
        · refine ⟨rfl, fun w => ?_, fun t ht => ?_⟩
          · have hwP := hP w
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            all_goals dsimp only [privOutA, st1T, st1]
            · simp [hwP.s10]
            · simp [hwP.s11]
            · simp
            · simp
            · simp
            · intro l; exact hwP.v0 l
            · intro l; rfl
            · intro l; exact hwP.v2 l
            · intro l; simp only [bSum]; exact hwP.v3 l
            · intro l; rfl
          · let w : Fin 4 := ⟨t / 32, by omega⟩
            let l : Fin 32 := ⟨t % 32, by omega⟩
            have hwt : w.val * 32 + l.val = t := by dsimp [w, l]; omega
            have hmem : ownedWaveLds w (4 * t) := ⟨l, by rw [hwt]⟩
            dsimp only
            rw [hIn w _ hmem]
            dsimp only [ldsOutA]
            have hEx : ∃ l' : Fin 32, 4 * t = 4 * (w.val * 32 + l'.val) := ⟨l, by rw [hwt]⟩
            split_ifs
            have hch := Classical.choose_spec hEx
            have hlEq : w.val * 32 + (Classical.choose hEx).val = t := by omega
            rw [hlEq]
            rfl
        · intro k hk stB hB
          refine ⟨fun w => by
            rw [(hB.waves_inv w).s14, (hB.waves_inv w).s15, BitVec.lt_def,
              BitVec.toNat_ofNat, BitVec.toNat_ofNat,
              Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by decide)]
            exact hk, ?_⟩
          roof_wg_split 6
          refine roofWgWP_of_readOnly
            (P := fun w ws => WaveButterflyMidInv outPtr wgX val0 w k (privOfWaveState ws)) ?_ ?_
          · intro w
            have hwB := hB.waves_inv w
            have hw := w.isLt
            have hXor : ∀ l : Fin 32,
                BitVec.ofNat 32 (2 ^ k) ^^^ BitVec.ofNat 32 (w.val * 32 + l.val) =
                  BitVec.ofNat 32 ((w.val * 32 + l.val) ^^^ 2 ^ k) := fun l =>
              bv32_xor_comm_pow2 k (w.val * 32 + l.val) hk (by have := l.isLt; omega)
            have hXorAddr : ∀ l : Fin 32,
                ((BitVec.ofNat 32 (2 ^ k) ^^^ BitVec.ofNat 32 (w.val * 32 + l.val)) <<<
                    ((2#32).toNat % 32)).toNat =
                  4 * ((w.val * 32 + l.val) ^^^ 2 ^ k) := fun l => by
              rw [hXor l]; exact bv32_shl2_xor k _ hk (by have := l.isLt; omega)
            have hRead : ∀ l : Fin 32,
                stB.lds (4 * ((w.val * 32 + l.val) ^^^ 2 ^ k)) =
                  natToF32Bits (bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k)) := by
              intro l; have hl := l.isLt
              have h2k : 2 ^ k < 128 := Nat.pow_lt_pow_right (by omega) hk
              exact hB.lds_vals _ (Nat.xor_lt_two_pow (n := 7) (by omega) h2k)
            have hFmaStep : ∀ l : Fin 32,
                f32Fma (natToF32Bits (bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k)))
                    (natToF32Bits 1)
                  (natToF32Bits (bSum val0 k (w.val * 32 + l.val))) =
                  natToF32Bits (bSum val0 (k + 1) (w.val * 32 + l.val)) := by
              intro l
              have hl := l.isLt
              have h2k : 2 ^ k < 128 := Nat.pow_lt_pow_right (by omega) hk
              have hxLt : (w.val * 32 + l.val) ^^^ 2 ^ k < 128 :=
                Nat.xor_lt_two_pow (n := 7) (by omega) h2k
              have h1 : bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k) < 2 ^ 24 :=
                Nat.lt_of_le_of_lt (bSum_le_total val0 k _ (by omega) hxLt) hTotLt
              have h3 : bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k) * 1 +
                  bSum val0 k (w.val * 32 + l.val) < 2 ^ 24 := by
                have hsum : bSum val0 (k + 1) (w.val * 32 + l.val) < 2 ^ 24 :=
                  Nat.lt_of_le_of_lt (bSum_le_total val0 (k + 1) _ (by omega) (by omega)) hTotLt
                simp only [bSum] at hsum; omega
              rw [f32Fma_nat _ 1 _ h1 (by decide) h3, Nat.mul_one, Nat.add_comm]
              rfl
            roof_bv_exec [hwB.s10, hwB.s11, hwB.s12, hwB.s14, hwB.s15,
              hwB.v0, hwB.v1, hwB.v2, hwB.v3, hwB.v8, hXorAddr, hRead, hFmaStep]
            refine ⟨?_, ?_, ?_⟩
            · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · roof_bv_peel; exact hwB.s10
              · roof_bv_peel; exact hwB.s11
              · roof_bv_peel; exact hwB.s12
              · roof_bv_peel; exact hwB.s14
              · roof_bv_peel; exact hwB.s15
              · intro l; roof_bv_peel; exact hwB.v0 l
              · intro l; roof_bv_peel; exact hwB.v1 l
              · intro l; roof_bv_peel; exact hwB.v2 l
              · intro l; roof_bv_peel
              · intro l; roof_bv_peel; exact hwB.v8 l
            · roof_bv_peel
            · roof_bv_peel
          · intro stepMid hMid hHbmMid hLdsMid
            let stMid : BvWorkgroupState 4 32 :=
              { setAllWavesScc stB true with «waves» := fun w => privOfWaveState (stepMid w) }
            let privOutB : Fin 4 → BvWavePriv 32 := fun w =>
              let ws := stMid.waves w
              { sgprs := fun r => if r = 12 then BitVec.ofNat 32 (2 ^ (k + 1)) else ws.sgprs r
                vgprs := ws.vgprs
                agprs := ws.agprs
                scc := decide (ws.sgprs 12 <<< (1 &&& 31) ≠ 0#32) }
            let ldsOutB : Fin 4 → Nat → BitVec 32 := fun w a =>
              if h : ∃ l : Fin 32, a = 4 * (w.val * 32 + l.val) then
                natToF32Bits (bSum val0 (k + 1) (w.val * 32 + (Classical.choose h).val))
              else stB.lds a
            refine roofWgWP_of_ldsWrite ownedWaveLds ownedWaveLds_disj privOutB ldsOutB ?_ ?_
            · intro w ldsCur _hCur
              have hwM := hMid w
              have hw := w.isLt
              have hV1Nat : ∀ l : Fin 32,
                  (BitVec.ofNat 32 (4 * (w.val * 32 + l.val))).toNat = 4 * (w.val * 32 + l.val) := by
                intro l; have hl := l.isLt
                rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
              roof_bv_exec [hwM.s10, hwM.s11, hwM.s12, hwM.s14, hwM.s15,
                hwM.v1, hwM.v3, hV1Nat]
              refine ⟨?_, ?_, ?_, ?_⟩
              · roof_bv_peel
              · intro a ha
                have ha' : ∀ l : Fin 32, 4 * (w.val * 32 + l.val) ≠ a := fun l heq => ha ⟨l, heq.symm⟩
                exact bvWriteLanesNat_outside ldsCur _ _ ha'
              · apply BvWavePriv.ext_fields
                · funext reg; dsimp only [privOutB, stMid]
                  split_ifs with h12
                  · subst h12; roof_bv_peel; exact bv32_shl1_pow2 k hk
                  · roof_bv_peel
                · dsimp only [privOutB, stMid]; roof_bv_peel
                · dsimp only [privOutB, stMid]; roof_bv_peel
                · dsimp only [privOutB, stMid]; roof_bv_peel; with_unfolding_all rfl
              · intro a ⟨l₀, hl₀⟩
                subst hl₀; dsimp only [ldsOutB]
                have hEx : ∃ l : Fin 32, 4 * (w.val * 32 + l₀.val) = 4 * (w.val * 32 + l.val) := ⟨l₀, rfl⟩
                split_ifs
                have hch := Classical.choose_spec hEx
                have hlEq : l₀ = Classical.choose hEx := Fin.ext (by omega)
                have hInj : ∀ l₁ l₂ : Fin 32,
                    4 * (w.val * 32 + l₁.val) = 4 * (w.val * 32 + l₂.val) → l₁ = l₂ :=
                  fun l₁ l₂ heq => Fin.ext (by omega)
                rw [← hlEq, bvWriteLanesNat_eq_of_inj ldsCur _ _ hInj l₀]
            · intro outLdsB hInB _hUnB
              refine ⟨by dsimp only [bumpAllWavesIter, stMid, setAllWavesScc]; exact hB.hbm_eq,
                fun w => ?_, fun t ht => ?_⟩
              · have hwM := hMid w
                refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                all_goals dsimp only [bumpAllWavesIter, privOutB, stMid, setAllWavesScc]
                · simp; exact hwM.s10
                · simp; exact hwM.s11
                · simp
                · simp [hwM.s14]; roof_bv_word
                · simp; exact hwM.s15
                · intro l; exact hwM.v0 l
                · intro l; exact hwM.v1 l
                · intro l; exact hwM.v2 l
                · intro l; exact hwM.v3 l
                · intro l; exact hwM.v8 l
              · dsimp only [bumpAllWavesIter]
                let w : Fin 4 := ⟨t / 32, by omega⟩
                let l : Fin 32 := ⟨t % 32, by omega⟩
                have hwt : w.val * 32 + l.val = t := by dsimp [w, l]; omega
                have hmem : ownedWaveLds w (4 * t) := ⟨l, by rw [hwt]⟩
                rw [hInB w _ hmem]
                dsimp only [ldsOutB]
                have hEx : ∃ l' : Fin 32, 4 * t = 4 * (w.val * 32 + l'.val) := ⟨l, by rw [hwt]⟩
                split_ifs
                have hch := Classical.choose_spec hEx
                have hlEq : w.val * 32 + (Classical.choose hEx).val = t := by omega
                rw [hlEq]
        · intro stN hN w
          rw [(hN.waves_inv w).s14, (hN.waves_inv w).s15, BitVec.lt_def]
          decide
        · intro st7 hB7
          let st7F := setAllWavesScc st7 false
          refine roofWgWP_of_hbmWrite (ownedWaveHbm outPtr wgX)
            (ownedWaveHbm_disj outPtr wgX hbound)
            (fun w => st7F.waves w)
            (fun w a =>
              if h : ∃ l : Fin 32, a = elemAddr64 outPtr wgX (w.val * 32 + l.val) then
                natToF32Bits ((List.range 128).foldl (fun s j => s + val0 j) 0)
              else st7F.hbm a) ?_ ?_
          · intro w hbmCur _hCur
            have hw7 := hB7.waves_inv w
            have hw := w.isLt
            have hV2Ext : ∀ l : Fin 32,
                (BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))).zeroExtend 64 =
                  BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
              intro l; have hl := l.isLt
              have hb : 4 * (wgX * 128 + (w.val * 32 + l.val)) < 2 ^ 32 := by omega
              roof_bv_word
            dsimp only [st7F]
            roof_bv_exec [hw7.s10, hw7.s11, hw7.v2, hw7.v3, hV2Ext]
            refine ⟨?_, ?_, ?_, ?_⟩
            · roof_bv_peel
            · intro a ha
              have ha' : ∀ l : Fin 32,
                  outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) ≠ a :=
                fun l heq => ha ⟨l, heq.symm⟩
              roof_mem_frame [ha']
            · apply BvWavePriv.ext_fields
              · dsimp only [st7F, setAllWavesScc]; roof_bv_peel
              · dsimp only [st7F, setAllWavesScc]; roof_bv_peel
              · dsimp only [st7F, setAllWavesScc]; roof_bv_peel
              · dsimp only [st7F, setAllWavesScc]; roof_bv_peel
            · intro a ⟨l₀, hl₀⟩
              subst hl₀
              have hEx : ∃ l : Fin 32,
                  elemAddr64 outPtr wgX (w.val * 32 + l₀.val) =
                    elemAddr64 outPtr wgX (w.val * 32 + l.val) := ⟨l₀, rfl⟩
              split_ifs
              have hInj : ∀ l₁ l₂ : Fin 32,
                  outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l₁.val))) =
                    outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l₂.val))) → l₁ = l₂ :=
                fun l₁ l₂ heq => by
                  have h1 : elemAddr64 outPtr wgX (w.val * 32 + l₁.val) =
                      elemAddr64 outPtr wgX (w.val * 32 + l₂.val) := heq
                  have hinj := elemAddr64_inj outPtr wgX hbound
                    ⟨w.val * 32 + l₁.val, by have := l₁.isLt; omega⟩
                    ⟨w.val * 32 + l₂.val, by have := l₂.isLt; omega⟩ h1
                  exact Fin.ext (by
                    have hval := congrArg Fin.val hinj
                    dsimp only at hval
                    omega)
              dsimp only [elemAddr64]
              rw [bvWriteLanes_eq_of_inj hbmCur _ _ hInj l₀]
              exact congrArg natToF32Bits (bSum_eq_range_sum val0 7 (w.val * 32 + l₀.val) (by have := l₀.isLt; omega))
          · intro outHbm hIn hUn
            refine ⟨fun t => ?_, fun a ha => ?_⟩
            · simp only [hmNe, ne_eq, not_false_eq_true, ↓reduceIte]
              let w : Fin 4 := ⟨t.val / 32, by have := t.isLt; omega⟩
              let l : Fin 32 := ⟨t.val % 32, by have := t.isLt; omega⟩
              have hwt : w.val * 32 + l.val = t.val := by dsimp [w, l]; omega
              have hmem : ownedWaveHbm outPtr wgX w (elemAddr64 outPtr wgX t.val) := ⟨l, by rw [hwt]⟩
              rw [hIn w _ hmem]
              have hEx : ∃ l' : Fin 32,
                  elemAddr64 outPtr wgX t.val = elemAddr64 outPtr wgX (w.val * 32 + l'.val) :=
                ⟨l, by rw [hwt]⟩
              split_ifs
              rfl
            · have hnot : ∀ w : Fin 4, ¬ ownedWaveHbm outPtr wgX w a :=
                fun w ⟨l, heq⟩ => ha ⟨⟨w.val * 32 + l.val, by have := w.isLt; have := l.isLt; omega⟩, heq⟩
              dsimp only [st7F, setAllWavesScc] at hUn ⊢
              rw [hUn a hnot]
              exact congrFun hB7.hbm_eq a
    · intro hModeEq
      have hmEq : mode = 0#32 := by
        have := hModeEq ⟨0, by decide⟩
        rwa [hSt1Eq ⟨0, by decide⟩, (hP ⟨0, by decide⟩).s12] at this
      let st1F := setAllWavesScc st1 false
      refine roofWgWP_of_hbmWrite (ownedWaveHbm outPtr wgX)
        (ownedWaveHbm_disj outPtr wgX hbound)
        (fun w => st1F.waves w)
        (fun w a =>
          if h : ∃ l : Fin 32, a = elemAddr64 outPtr wgX (w.val * 32 + l.val) then
            natToF32Bits (val0 (w.val * 32 + (Classical.choose h).val))
          else st1F.hbm a) ?_ ?_
      · intro w hbmCur _hCur
        have hwP := hP w
        have hs10 : (stepOut w).sgprs 10 = (bvSplitPtr64 outPtr).1 := hwP.s10
        have hs11 : (stepOut w).sgprs 11 = (bvSplitPtr64 outPtr).2 := hwP.s11
        have hv2 : ∀ l : Fin 32, (stepOut w).vgprs l 2 = BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val))) := hwP.v2
        have hv3 : ∀ l : Fin 32, (stepOut w).vgprs l 3 = natToF32Bits (val0 (w.val * 32 + l.val)) := hwP.v3
        have hw := w.isLt
        have hV2Ext : ∀ l : Fin 32,
            (BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))).zeroExtend 64 =
              BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
          intro l; have hl := l.isLt
          have hb : 4 * (wgX * 128 + (w.val * 32 + l.val)) < 2 ^ 32 := by omega
          roof_bv_word
        roof_bv_exec [hs10, hs11, hv2, hv3, hV2Ext]
        refine ⟨?_, ?_, ?_, ?_⟩
        · roof_bv_peel
        · intro a ha
          have ha' : ∀ l : Fin 32,
              outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) ≠ a :=
            fun l heq => ha ⟨l, heq.symm⟩
          roof_mem_frame [ha']
        · apply BvWavePriv.ext_fields
          · dsimp only [st1F, st1, setAllWavesScc]; roof_bv_peel
          · dsimp only [st1F, st1, setAllWavesScc]; roof_bv_peel
          · dsimp only [st1F, st1, setAllWavesScc]; roof_bv_peel
          · dsimp only [st1F, st1, setAllWavesScc]; roof_bv_peel
        · intro a ⟨l₀, hl₀⟩
          subst hl₀
          have hEx : ∃ l : Fin 32,
              elemAddr64 outPtr wgX (w.val * 32 + l₀.val) =
                elemAddr64 outPtr wgX (w.val * 32 + l.val) := ⟨l₀, rfl⟩
          split_ifs
          have hch := Classical.choose_spec hEx
          have hinj := elemAddr64_inj outPtr wgX hbound
            ⟨w.val * 32 + l₀.val, by have := l₀.isLt; omega⟩
            ⟨w.val * 32 + (Classical.choose hEx).val, by have := (Classical.choose hEx).isLt; omega⟩ hch
          have hlEq : l₀ = Classical.choose hEx := Fin.ext (by
            have hval := congrArg Fin.val hinj
            dsimp only at hval
            omega)
          have hInj : ∀ l₁ l₂ : Fin 32,
              outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l₁.val))) =
                outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l₂.val))) → l₁ = l₂ :=
            fun l₁ l₂ heq => by
              have hinj' := elemAddr64_inj outPtr wgX hbound
                ⟨w.val * 32 + l₁.val, by have := l₁.isLt; omega⟩
                ⟨w.val * 32 + l₂.val, by have := l₂.isLt; omega⟩ heq
              have hval := congrArg Fin.val hinj'
              dsimp only at hval
              exact Fin.ext (by omega)
          rw [← hlEq]
          dsimp only [elemAddr64]
          rw [bvWriteLanes_eq_of_inj hbmCur _ _ hInj l₀]
      · intro outHbm hIn hUn
        refine ⟨fun t => ?_, fun a ha => ?_⟩
        · simp only [hmEq, ne_eq, not_true_eq_false, ↓reduceIte]
          let w : Fin 4 := ⟨t.val / 32, by have := t.isLt; omega⟩
          let l : Fin 32 := ⟨t.val % 32, by have := t.isLt; omega⟩
          have hwt : w.val * 32 + l.val = t.val := by dsimp [w, l]; omega
          have hmem : ownedWaveHbm outPtr wgX w (elemAddr64 outPtr wgX t.val) := ⟨l, by rw [hwt]⟩
          rw [hIn w _ hmem]
          have hEx : ∃ l' : Fin 32,
              elemAddr64 outPtr wgX t.val = elemAddr64 outPtr wgX (w.val * 32 + l'.val) :=
            ⟨l, by rw [hwt]⟩
          split_ifs
          have hch := Classical.choose_spec hEx
          have hinj := elemAddr64_inj outPtr wgX hbound t
            ⟨w.val * 32 + (Classical.choose hEx).val, by have := (Classical.choose hEx).isLt; omega⟩ hch
          have hidx : w.val * 32 + (Classical.choose hEx).val = t.val := (congrArg Fin.val hinj).symm
          rw [hidx]
        · have hnot : ∀ w : Fin 4, ¬ ownedWaveHbm outPtr wgX w a :=
            fun w ⟨l, heq⟩ => ha ⟨⟨w.val * 32 + l.val, by have := w.isLt; have := l.isLt; omega⟩, heq⟩
          dsimp only [st1F, st1] at hUn ⊢
          rw [hUn a hnot]
          rfl

/-- Proof-carrying `VerifiedKernel` record consumed by `oplean_emit` and `Tests`. -/
def verified : VerifiedKernel where
  kernel := FusedFmaReduceRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 16
  realizeProof := realizable_16waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := @fusedFmaReduce_rdna3_wg_refines_hbm

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiledOptimized` (after verified fallthrough
elision) is hazard-free (`CfgSafe`). -/
theorem compiledOptimized_cfgSafe : CfgSafe verified.compiledOptimized.toSbCfg :=
  verified.compiledOptimized_cfgSafe

/-- Fallthrough-elided (`s_branch` fallthrough stripped) workgroup machine-code refinement theorem. -/
theorem fusedFmaReduce_rdna3_opt_wg_refines_hbm
    (G wgX : Nat) (aPtr bPtr cPtr outPtr : BitVec 64) (mode wgY wgZ : BitVec 32)
    (hwgX : wgX < G) (hG : G < 2 ^ 18)
    (aAt bAt cAt : Nat → Nat)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA : ∀ t : Fin 128, hbmInit (elemAddr64 aPtr wgX t.val) = natToF32Bits (aAt t.val))
    (hB : ∀ t : Fin 128, hbmInit (elemAddr64 bPtr wgX t.val) = natToF32Bits (bAt t.val))
    (hC : ∀ t : Fin 128, hbmInit (elemAddr64 cPtr wgX t.val) = natToF32Bits (cAt t.val))
    (hElemLt : ∀ t : Fin 128,
      aAt t.val < 2 ^ 24 ∧ bAt t.val < 2 ^ 24 ∧ cAt t.val < 2 ^ 24 ∧
      aAt t.val * bAt t.val + cAt t.val < 2 ^ 24)
    (hSumLt : mode ≠ 0#32 →
      (List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0 < 2 ^ 24) :
    let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
    let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 wgX) wgY wgZ
    ∃ stF : BvWorkgroupState 4 32,
      BvWgFallthroughExec verified.compiledOptimized st₀ stF ∧
      (∀ t : Fin 128,
        if mode ≠ 0#32 then
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits ((List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0)
        else
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits (aAt t.val * bAt t.val + cAt t.val)) ∧
      (∀ a : BitVec 64, ¬ ctaOutAddrs64 outPtr wgX a → stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hExec, hOut, hFrame⟩ :=
    fusedFmaReduce_rdna3_wg_refines_hbm G wgX aPtr bPtr cPtr outPtr mode wgY wgZ
      hwgX hG aAt bAt cAt hbmInit hA hB hC hElemLt hSumLt
  exact ⟨stF, (verified.compiledOptimized_bvWgExec_iff _ stF).mp hExec, hOut, hFrame⟩

end FusedFmaReduceRdna3

end OpLean.Examples
