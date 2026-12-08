/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs

/-!
# Non-Vacuity Witness for the Fast GEMM Barrier-DRF Environment (`OpLean.High.MultiWaveGemmFastUnrollEnv`)

`checkBarrierDiscipline_implies_barrierDrf` / `checkBarrierDiscipline_implies_async_eq_lockstep`
(`OpLean.High.BarrierBridge`) are stated for an arbitrary runtime environment
`env : HMatUnrollEnv NW hk.body.storeSites`. This file shows that this hypothesis is satisfiable
for the headline kernel `multiWaveWmmaGemm128FastRdna3HK`:

1. `multiWaveWmmaGemm128FastRdna3_storeSites` computes the kernel's eight store sites
   `(2, 1, mw128FastLayoutC sr sc)` (`sr < 2`, `sc < 4`).
2. `gemm128FastUnrollEnv` builds an environment for **any** pointers, `u32` parameters, workgroup
   coordinates, loop trip counts and branch choices, under the same numeric bounds the functional
   theorem `wgFastGemm128_epilogue_refines_hbm_bv` assumes for tensor `C` (`hN128`, `hBoundC`),
   plus "the workgroup's `128×128` output tile fits in `C`" (`hFitC`) and pairwise non-aliasing of
   the tensors' byte regions (`hNoAlias`). `tidRegion t` is the genuine address region
   `[ptrs t, ptrs t + bytes t)` (`tensorByteRegion`).
3. `multiWaveWmmaGemm128FastRdna3_unrollEnv_nonempty` instantiates the constructor at a fully
   concrete `256×256×64` problem (last workgroup of a `2×2` grid), so the environment type of the
   per-kernel theorems `multiWaveWmmaGemm128FastRdna3_barrierDrf` /
   `multiWaveWmmaGemm128FastRdna3_async_eq_lockstep` is inhabited.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 1. Store Sites of `multiWaveWmmaGemm128FastRdna3HK`
-- ===========================================================================

/-- The fast GEMM kernel stores exactly its `2×4` accumulator sub-tiles into tensor `C`
(`tensorId = 2`) with leading dimension `u32s 1 = N`. -/
theorem multiWaveWmmaGemm128FastRdna3_storeSites :
    multiWaveWmmaGemm128FastRdna3HK.body.storeSites =
      [(2, 1, mw128FastLayoutC 0 0), (2, 1, mw128FastLayoutC 0 1),
       (2, 1, mw128FastLayoutC 0 2), (2, 1, mw128FastLayoutC 0 3),
       (2, 1, mw128FastLayoutC 1 0), (2, 1, mw128FastLayoutC 1 1),
       (2, 1, mw128FastLayoutC 1 2), (2, 1, mw128FastLayoutC 1 3)] := by
  decide

theorem multiWaveWmmaGemm128FastRdna3_storeSites_spec {tid ldParamId : Nat} {lay : MatrixTileSpec}
    (h : (tid, ldParamId, lay) ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites) :
    tid = 2 ∧ ldParamId = 1 ∧ ∃ sr sc, sr < 2 ∧ sc < 4 ∧ lay = mw128FastLayoutC sr sc := by
  rw [multiWaveWmmaGemm128FastRdna3_storeSites] at h
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at h
  rcases h with h | h | h | h | h | h | h | h <;>
    obtain ⟨rfl, rfl, rfl⟩ := h <;>
    exact ⟨rfl, rfl, _, _, by decide, by decide, rfl⟩

-- ===========================================================================
-- 2. Store Geometry of `mw128FastLayoutC` on 8 Waves
-- ===========================================================================

theorem mw128FastLayoutC_rowBase (sr sc wgX wgY : Nat) (u32s : Nat → BitVec 32) :
    evalStoreRowBase (mw128FastLayoutC sr sc) wgX wgY 8 u32s = 16 * (8 * wgY) := rfl

theorem mw128FastLayoutC_colBase (sr sc wgX : Nat) :
    evalStoreColBase (mw128FastLayoutC sr sc) wgX 8 = 16 * (8 * wgX) := rfl

theorem mw128FastLayoutC_gridRow (sr sc w : Nat) :
    waveGridRow w (mw128FastLayoutC sr sc) = 2 * (w / 2) + sr := rfl

theorem mw128FastLayoutC_gridCol (sr sc w : Nat) :
    waveGridCol w (mw128FastLayoutC sr sc) = 4 * (w % 2) + sc := rfl

/-- Byte-addressed region of tensor `t`: the `bytes t` addresses starting at `ptrs t`. -/
def tensorByteRegion (ptrs : Nat → BitVec 64) (bytes : Nat → Nat) (t : Nat) (a : BitVec 64) : Prop :=
  ∃ off, off < bytes t ∧ a = ptrs t + BitVec.ofNat 64 off

theorem tensorByteRegion_disjoint {ptrs : Nat → BitVec 64} {bytes : Nat → Nat}
    (hNoAlias : ∀ t₁ t₂, t₁ ≠ t₂ → ∀ o₁ o₂, o₁ < bytes t₁ → o₂ < bytes t₂ →
      ptrs t₁ + BitVec.ofNat 64 o₁ ≠ ptrs t₂ + BitVec.ofNat 64 o₂)
    (t₁ t₂ : Nat) (a : BitVec 64) (hne : t₁ ≠ t₂) :
    ¬ (tensorByteRegion ptrs bytes t₁ a ∧ tensorByteRegion ptrs bytes t₂ a) := by
  rintro ⟨⟨o₁, ho₁, rfl⟩, ⟨o₂, ho₂, heq⟩⟩
  exact hNoAlias t₁ t₂ hne o₁ o₂ ho₁ ho₂ heq

/-- Store-bounds obligation of `HMatUnrollEnv` for every store site of the fast GEMM kernel, from
the tensor-`C` bounds of `wgFastGemm128_epilogue_refines_hbm_bv` (`hN128`, `hBoundC`) and the fact
that the workgroup's `128×128` output tile lies inside `C`'s `bytes 2`-byte region (`hFitC`). -/
theorem gemm128Fast_hbmWriteBoundsOk
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat) (bytes : Nat → Nat)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hFitC : 4 * ((128 * wgY + 127) * (u32s 1).toNat + (128 * wgX + 128)) ≤ bytes 2)
    (tid ldParamId : Nat) (lay : MatrixTileSpec)
    (hSite : (tid, ldParamId, lay) ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites) :
    (∀ w : Fin 8,
      evalStoreColBase lay wgX 8 + 16 * waveGridCol w.val lay + 16 ≤ (u32s ldParamId).toNat) ∧
    (∀ w : Fin 8,
      4 * ((evalStoreRowBase lay wgX wgY 8 u32s + 16 * waveGridRow w.val lay + 16) * (u32s ldParamId).toNat +
           (evalStoreColBase lay wgX 8 + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32) ∧
    (∀ (ele : Nat) (w : Fin 8) (l : Fin 32), ele < 8 →
      tensorByteRegion ptrs bytes tid (ptrs tid + BitVec.ofNat 64
        (matStoreWgRowByteOff (evalStoreRowBase lay wgX wgY 8 u32s) (evalStoreColBase lay wgX 8)
          8 (u32s ldParamId).toNat ele lay w l))) := by
  obtain ⟨rfl, rfl, sr, sc, hsr, hsc, rfl⟩ := multiWaveWmmaGemm128FastRdna3_storeSites_spec hSite
  refine ⟨fun w => ?_, fun w => ?_, fun ele w l hele => ⟨_, ?_, rfl⟩⟩
  · have hw := w.isLt
    rw [mw128FastLayoutC_colBase, mw128FastLayoutC_gridCol]
    omega
  · have hw := w.isLt
    rw [mw128FastLayoutC_rowBase, mw128FastLayoutC_colBase, mw128FastLayoutC_gridRow,
      mw128FastLayoutC_gridCol]
    have hmul := Nat.mul_le_mul_right (u32s 1).toNat
      (show 16 * (8 * wgY) + 16 * (2 * (w.val / 2) + sr) + 16 ≤ 128 * wgY + 128 by omega)
    omega
  · have hw := w.isLt
    have hl := l.isLt
    rw [mw128FastLayoutC_rowBase, mw128FastLayoutC_colBase]
    simp only [matStoreWgRowByteOff, mw128FastLayoutC_gridRow, mw128FastLayoutC_gridCol,
      wmmaRowOf, wmmaColOf]
    have hmul := Nat.mul_le_mul_right (u32s 1).toNat
      (show 16 * (8 * wgY) + 16 * (2 * (w.val / 2) + sr) + (2 * ele + l.val / 16) ≤
        128 * wgY + 127 by omega)
    omega

-- ===========================================================================
-- 3. Parametric Environment Constructor
-- ===========================================================================

/-- **Parametric `HMatUnrollEnv` for `multiWaveWmmaGemm128FastRdna3HK`.**
For any tensor pointers `ptrs`, `u32` parameters `u32s` (`u32s 1 = N`), workgroup coordinates
`(wgX, wgY)`, loop trip counts and branch choices, the unrolling environment exists as soon as

* `hN128`, `hBoundC`: the tensor-`C` bounds assumed by `wgFastGemm128_epilogue_refines_hbm_bv`;
* `hFitC`: the last word of the workgroup's `128×128` output tile lies inside `C`'s region of
  `bytes 2` bytes (for an `M×N` FP32 tensor `C`, `bytes 2 = 4 * M * N` with `128 * wgY + 128 ≤ M`);
* `hNoAlias`: distinct tensors' byte regions `[ptrs t, ptrs t + bytes t)` share no address.

`tidRegion t` is the genuine region `tensorByteRegion ptrs bytes t`. -/
def gemm128FastUnrollEnv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (loopTrips : Nat → Nat) (branchTaken : Nat → Bool) (bytes : Nat → Nat)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hFitC : 4 * ((128 * wgY + 127) * (u32s 1).toNat + (128 * wgX + 128)) ≤ bytes 2)
    (hNoAlias : ∀ t₁ t₂, t₁ ≠ t₂ → ∀ o₁ o₂, o₁ < bytes t₁ → o₂ < bytes t₂ →
      ptrs t₁ + BitVec.ofNat 64 o₁ ≠ ptrs t₂ + BitVec.ofNat 64 o₂) :
    HMatUnrollEnv 8 multiWaveWmmaGemm128FastRdna3HK.body.storeSites where
  ptrs := ptrs
  u32s := u32s
  wgX := wgX
  wgY := wgY
  loopTrips := loopTrips
  branchTaken := branchTaken
  tidRegion := tensorByteRegion ptrs bytes
  tidDisjoint := tensorByteRegion_disjoint hNoAlias
  hbmWriteBoundsOk := gemm128Fast_hbmWriteBoundsOk ptrs u32s wgX wgY bytes hN128 hBoundC hFitC

-- ===========================================================================
-- 4. Concrete Instance: `256×256×64` GEMM, Workgroup `(1, 1)` of a `2×2` Grid
-- ===========================================================================

/-- Tensor base addresses `A ↦ 0x100000`, `B ↦ 0x200000`, `C ↦ 0x300000`. -/
def gemm128FastDemoPtrs (t : Nat) : BitVec 64 := BitVec.ofNat 64 (0x100000 * (t + 1))

/-- `u32` parameters `K = 64`, `N = 256`, `KH = 1` (`K = 32 * (KH + 1)`). -/
def gemm128FastDemoU32s (i : Nat) : BitVec 32 :=
  if i = 0 then 64#32 else if i = 1 then 256#32 else 1#32

/-- Tensor byte sizes: `A`, `B` are `256×64` BF16 (`32768` bytes), `C` is `256×256` FP32
(`262144` bytes); no other tensor exists. -/
def gemm128FastDemoBytes (t : Nat) : Nat :=
  if t = 2 then 262144 else if t < 2 then 32768 else 0

theorem bv64_ofNat_add_ofNat_toNat {b o : Nat} (h : b + o < 2 ^ 64) :
    (BitVec.ofNat 64 b + BitVec.ofNat 64 o).toNat = b + o := by
  rw [BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.le_add_right b o) h),
    Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.le_add_left o b) h), Nat.mod_eq_of_lt h]

/-- The three demo regions `[0x100000, 0x108000)`, `[0x200000, 0x208000)`, `[0x300000, 0x340000)`
share no address. -/
theorem gemm128FastDemo_noAlias :
    ∀ t₁ t₂, t₁ ≠ t₂ → ∀ o₁ o₂, o₁ < gemm128FastDemoBytes t₁ → o₂ < gemm128FastDemoBytes t₂ →
      gemm128FastDemoPtrs t₁ + BitVec.ofNat 64 o₁ ≠ gemm128FastDemoPtrs t₂ + BitVec.ofNat 64 o₂ := by
  intro t₁ t₂ hne o₁ o₂ h₁ h₂ heq
  have hb : ∀ t o, o < gemm128FastDemoBytes t → t ≤ 2 ∧ o < 262144 := by
    intro t o h
    simp only [gemm128FastDemoBytes] at h
    split_ifs at h <;> omega
  obtain ⟨ht₁, ho₁⟩ := hb t₁ o₁ h₁
  obtain ⟨ht₂, ho₂⟩ := hb t₂ o₂ h₂
  have hlt : (4194304 : Nat) ≤ 2 ^ 64 := by decide
  have h := congrArg BitVec.toNat heq
  simp only [gemm128FastDemoPtrs] at h
  rw [bv64_ofNat_add_ofNat_toNat
        (Nat.lt_of_lt_of_le (by omega : 0x100000 * (t₁ + 1) + o₁ < 4194304) hlt),
      bv64_ofNat_add_ofNat_toNat
        (Nat.lt_of_lt_of_le (by omega : 0x100000 * (t₂ + 1) + o₂ < 4194304) hlt)] at h
  omega

theorem gemm128FastDemoU32s_one : (gemm128FastDemoU32s 1).toNat = 256 := rfl

theorem gemm128FastDemo_hN128 : 128 * 1 + 128 ≤ (gemm128FastDemoU32s 1).toNat := by
  rw [gemm128FastDemoU32s_one]

theorem gemm128FastDemo_hBoundC :
    4 * ((128 * 1 + 128) * (gemm128FastDemoU32s 1).toNat + (128 * 1 + 128)) < 2 ^ 32 := by
  rw [gemm128FastDemoU32s_one]; decide

/-- Holds with equality (`262144 = 4 * 256 * 256`): the workgroup's tile ends exactly at the end
of `C`. -/
theorem gemm128FastDemo_hFitC :
    4 * ((128 * 1 + 127) * (gemm128FastDemoU32s 1).toNat + (128 * 1 + 128)) ≤
      gemm128FastDemoBytes 2 := by
  rw [gemm128FastDemoU32s_one]; decide

/-- Concrete environment: last workgroup `(wgX, wgY) = (1, 1)` of the `2×2` grid of a
`256×256×64` GEMM, one pipelined-loop trip (`KH = 1`), with nonempty pairwise disjoint regions
for `A`, `B` and `C`. -/
def gemm128FastDemoUnrollEnv :
    HMatUnrollEnv 8 multiWaveWmmaGemm128FastRdna3HK.body.storeSites :=
  gemm128FastUnrollEnv gemm128FastDemoPtrs gemm128FastDemoU32s 1 1 (fun _ => 1) (fun _ => false)
    gemm128FastDemoBytes gemm128FastDemo_hN128 gemm128FastDemo_hBoundC gemm128FastDemo_hFitC
    gemm128FastDemo_noAlias

/-- **Non-vacuity of the fast GEMM barrier-DRF theorems**: the environment type quantified over by
`multiWaveWmmaGemm128FastRdna3_barrierDrf` and `multiWaveWmmaGemm128FastRdna3_async_eq_lockstep`
is inhabited. -/
theorem multiWaveWmmaGemm128FastRdna3_unrollEnv_nonempty :
    Nonempty (HMatUnrollEnv 8 multiWaveWmmaGemm128FastRdna3HK.body.storeSites) :=
  ⟨gemm128FastDemoUnrollEnv⟩

/-- The witness is not degenerate: each of the kernel's three tensors `A`, `B`, `C` has a
nonempty address region, and the regions are pairwise disjoint (`tidDisjoint`). -/
theorem multiWaveWmmaGemm128FastRdna3_unrollEnv_regions_nonempty :
    ∃ env : HMatUnrollEnv 8 multiWaveWmmaGemm128FastRdna3HK.body.storeSites,
      ∀ t, t < 3 → ∃ a, env.tidRegion t a := by
  refine ⟨gemm128FastDemoUnrollEnv, fun t ht => ⟨gemm128FastDemoPtrs t + BitVec.ofNat 64 0, 0, ?_, rfl⟩⟩
  simp only [gemm128FastDemoBytes]
  split_ifs <;> omega

end OpLean.High
