/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.GemmTensor
public import OpLean.Grid.Pipeline

/-!
# Lane-window kernels as tensor maps and row reductions (`OpLean.Tensor.LaneTensor`)

For the one-dimensional lane-window catalogue kernels: workgroup `wgX` of a grid of `gx`
workgroups owns row `wgX` of `T`-element rows (`laneView p gx T`, contiguous row-major
`gx × T`). From the grid theorems (`*_grid_sound`, any complete concurrent execution) and the
per-workgroup functional theorems, each kernel's single launch computes its operator on the whole
output tensor (`HoldsF32`) and changes nothing outside the output footprint:

* row reductions / normalisations (rows of `T = 2^k`): `softmaxShift` (`exp_sum_norm_{32,64,128}`),
  `rmsNorm` (`rms_var_norm_64_wg2`, `l2_energy_norm_256_wg8`), `rmsNormW`
  (`rms_var_norm_128_wg4`), `residualRmsNorm`, `layerNormCore`;
* element-wise maps: `biasRelu` (`wg4_wave_bias_relu`), `axpy` (`wg8_wave_axpy`), `u32` addition
  (`wg2_wave_add_u32`);
* **non-divisible lengths**: the `tail_*` kernels on an arbitrary length `n` (`u32s 0`) with any
  grid `n ≤ 32·gx` (masked last tile), as maps on the `1 × n` vector `vecView p n`.
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid

/-- Contiguous row-major `gx × T` view (row `wgX` = workgroup `wgX`'s window). -/
def laneView (p : BitVec 64) (gx T : Nat) : MatView := ⟨p, gx, T, T⟩

/-- Contiguous vector of `n` elements, as a `1 × n` view. -/
def vecView (p : BitVec 64) (n : Nat) : MatView := ⟨p, 1, n, n⟩

/-- The tensor read through the kernels' address map `hElemAddr64 p i T 0 j`. -/
def laneRead (h : HBM) (p : BitVec 64) (T : Nat) : MatF32 := fun i j => h (hElemAddr64 p i T 0 j)

theorem hElemAddr64_eq_addrF32 (p : BitVec 64) (rows i T j : Nat) :
    hElemAddr64 p i T 0 j = (laneView p rows T).addrF32 i j := by
  simp [hElemAddr64, MatView.addrF32, laneView]

theorem laneRead_eq {h : HBM} {p : BitVec 64} {gx T : Nat} {X : MatF32}
    (hX : HoldsF32 h (laneView p gx T) X) (i j : Nat) (hi : i < gx) (hj : j < T) :
    laneRead h p T i j = X i j := by
  have := hX i j hi hj
  simp only [readF32] at this
  rw [← this, laneRead, hElemAddr64_eq_addrF32 p gx]

theorem vecView_addr (p : BitVec 64) (n j : Nat) : (vecView p n).addrF32 0 j = p + BitVec.ofNat 64 (4 * j) := by
  simp [vecView, MatView.addrF32]

variable [HwFp]

/-- **Lane tiles → tensor.** -/
theorem lane_tensor_of_grid {NW T gx : Nat} {prog : Cdna3Program}
    {st₀ : Nat → BvWorkgroupState NW 32} {ptrO : BitVec 64} {idx : Fin NW → Fin 32 → Nat}
    {hbm₀ hF : HBM} (F : MatF32)
    (hidx : ∀ w l, idx w l < T) (hcov : ∀ c, c < T → ∃ w l, idx w l = c)
    (hG : ∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState NW 32, InflightFtRun prog (st₀ wgX) stF ∧
      ∀ a, laneTile ptrO T idx (fun _ _ _ => True) wgX a → hF a = stF.hbm a)
    (hFun : ∀ wgX, wgX < gx → ∀ stF, InflightFtRun prog (st₀ wgX) stF → ∀ w l,
      stF.hbm (hElemAddr64 ptrO wgX T 0 (idx w l)) = F wgX (idx w l))
    (hFr : ∀ a, (∀ wgX, wgX < gx → ¬ laneTile ptrO T idx (fun _ _ _ => True) wgX a) →
      hF a = hbm₀ a) :
    HoldsF32 hF (laneView ptrO gx T) F ∧
      (∀ a, ¬ footF32 (laneView ptrO gx T) a → hF a = hbm₀ a) := by
  constructor
  · intro i j hi hj
    obtain ⟨w, l, rfl⟩ := hcov j hj
    obtain ⟨stF, hRun, hag⟩ := hG i hi
    simp only [readF32]
    rw [← hElemAddr64_eq_addrF32, hag _ ⟨w, l, trivial, rfl⟩]
    exact hFun i hi stF hRun w l
  · intro a ha
    apply hFr
    rintro wgX hX ⟨w, l, _, rfl⟩
    exact ha ⟨wgX, idx w l, hX, hidx w l, (hElemAddr64_eq_addrF32 _ _ _ _ _).symm⟩

/-- **Masked lane tiles → vector** (non-divisible length `n ≤ 32·gx`, single-wave kernels). -/
theorem laneMasked_tensor_of_grid {gx n : Nat} {prog : Cdna3Program}
    {st₀ : Nat → BvWorkgroupState 1 32} {ptrO : BitVec 64} {hbm₀ hF : HBM} (F : Nat → BitVec 32)
    (hn : n ≤ gx * 32)
    (hG : ∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32, InflightFtRun prog (st₀ wgX) stF ∧
      ∀ a, laneTile ptrO 32 (fun (_ : Fin 1) (l : Fin 32) => l.val)
        (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < n) wgX a → hF a = stF.hbm a)
    (hFun : ∀ wgX, wgX < gx → ∀ stF, InflightFtRun prog (st₀ wgX) stF → ∀ l : Fin 32,
      wgX * 32 + l.val < n → stF.hbm (hElemAddr64 ptrO wgX 32 0 l.val) = F (wgX * 32 + l.val))
    (hFr : ∀ a, (∀ wgX, wgX < gx → ¬ laneTile ptrO 32 (fun (_ : Fin 1) (l : Fin 32) => l.val)
        (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < n) wgX a) →
      hF a = hbm₀ a) :
    HoldsF32 hF (vecView ptrO n) (fun _ j => F j) ∧
      (∀ a, ¬ footF32 (vecView ptrO n) a → hF a = hbm₀ a) := by
  constructor
  · intro i j hi hj
    simp only [vecView] at hi hj
    have hi0 : i = 0 := by omega
    subst hi0
    obtain ⟨hb, hr, he⟩ := tileMasked_cover (T := 32) (g := gx) (by decide)
      ((cdiv_le_iff (by decide)).2 hn) hj
    obtain ⟨stF, hRun, hag⟩ := hG (j / 32) hb
    have haddr : hElemAddr64 ptrO (j / 32) 32 0 (⟨j % 32, hr⟩ : Fin 32).val = (vecView ptrO n).addrF32 0 j := by
      rw [vecView_addr]; simp only [hElemAddr64]; congr 3; omega
    simp only [readF32]
    rw [← haddr, hag _ ⟨0, ⟨j % 32, hr⟩, by simp only; omega, rfl⟩,
      hFun _ hb stF hRun ⟨j % 32, hr⟩ (by simp only; omega)]
    simp only [he]
  · intro a ha
    apply hFr
    rintro wgX hX ⟨w, l, hc, rfl⟩
    refine ha ⟨0, wgX * 32 + l.val, by simp [vecView], by simpa [vecView] using hc, ?_⟩
    rw [vecView_addr]; simp only [hElemAddr64]; congr 3

-- ===========================================================================
-- Axis reductions of the reduction kernels
-- ===========================================================================

/-- Row sum of `u32` words over the first `n` entries (exact modulo `2^32`), on every lane. -/
def rowSumU32 (n : Nat) (X : MatF32) : MatF32 := fun i _ =>
  BitVec.ofNat 32 ((List.range n).foldl (fun s j => s + (X i j).toNat) 0)

/-- Row dot product of `u32` words (products modulo `2^32`, sum modulo `2^32`), on every lane. -/
def rowDotU32 (n : Nat) (X Y : MatF32) : MatF32 := fun i _ =>
  BitVec.ofNat 32 ((List.range n).foldl (fun s j => s + (X i j * Y i j).toNat) 0)

/-- Row sum of `x + y` (if `sel ≠ 0`) or `x xor y` (otherwise), `u32`, on every lane. -/
def rowCondReduceU32 (sel : BitVec 32) (n : Nat) (X Y : MatF32) : MatF32 := fun i _ =>
  BitVec.ofNat 32 ((List.range n).foldl (fun s j =>
    s + (if sel ≠ 0#32 then (X i j + Y i j).toNat else (X i j ^^^ Y i j).toNat)) 0)

/-- `f32` row dot product (if `sel ≠ 0`) or row sum (otherwise) over rows of `2^k`, butterfly
order, as seen by lane `j`. -/
def rowCondDotOrSum (sel : BitVec 32) (k : Nat) (X Y : MatF32) : MatF32 := fun i j =>
  if sel ≠ 0#32 then butterflyTree .sum (fun c => f32Mul (X i c) (Y i c)) k j
  else butterflyTree .sum (X i) k j

-- ===========================================================================
-- Congruence of the row operators (they read a row only inside its `2^k` entries)
-- ===========================================================================

theorem softmaxShift_congr {k i j : Nat} {X Y X' Y' : MatF32}
    (hX : ∀ c, c < 2 ^ k → X i c = X' i c) (hY : ∀ c, c < 2 ^ k → Y i c = Y' i c)
    (hj : j < 2 ^ k) : softmaxShift k X Y i j = softmaxShift k X' Y' i j := by
  have hb : butterflyTree .sum (zipWith (fun x y => HwFp.exp2 (f32Sub x y)) X Y i) k j =
      butterflyTree .sum (zipWith (fun x y => HwFp.exp2 (f32Sub x y)) X' Y' i) k j :=
    butterflyTree_congr .sum (fun c hc => by simp only [zipWith, hX c hc, hY c hc]) k le_rfl j hj
  simp only [softmaxShift]
  rw [hb]
  simp only [zipWith, hX j hj, hY j hj]

theorem rmsNorm_congr {k i j : Nat} {X E X' E' : MatF32}
    (hX : ∀ c, c < 2 ^ k → X i c = X' i c) (hE : E i j = E' i j)
    (hj : j < 2 ^ k) : rmsNorm k X E i j = rmsNorm k X' E' i j := by
  have hb : butterflyTree .sum (fun c => f32Mul (X i c) (X i c)) k j =
      butterflyTree .sum (fun c => f32Mul (X' i c) (X' i c)) k j :=
    butterflyTree_congr .sum (fun c hc => by simp only [hX c hc]) k le_rfl j hj
  simp only [rmsNorm]
  rw [hb, hX j hj, hE]

theorem rmsNormW_congr {k i j : Nat} {X E W X' E' W' : MatF32}
    (hX : ∀ c, c < 2 ^ k → X i c = X' i c) (hE : E i j = E' i j) (hW : W i j = W' i j)
    (hj : j < 2 ^ k) : rmsNormW k X E W i j = rmsNormW k X' E' W' i j := by
  have hb : butterflyTree .sum (fun c => f32Mul (X i c) (X i c)) k j =
      butterflyTree .sum (fun c => f32Mul (X' i c) (X' i c)) k j :=
    butterflyTree_congr .sum (fun c hc => by simp only [hX c hc]) k le_rfl j hj
  simp only [rmsNormW]
  rw [hb, hX j hj, hE, hW]

theorem residualRmsNorm_congr {k i j : Nat} {X R E G X' R' E' G' : MatF32}
    (hX : ∀ c, c < 2 ^ k → X i c = X' i c) (hR : ∀ c, c < 2 ^ k → R i c = R' i c)
    (hE : E i j = E' i j) (hG : G i j = G' i j)
    (hj : j < 2 ^ k) : residualRmsNorm k X R E G i j = residualRmsNorm k X' R' E' G' i j := by
  have hb : butterflyTree .sum (fun c => f32Mul (f32Add (X i c) (R i c)) (f32Add (X i c) (R i c))) k j =
      butterflyTree .sum (fun c => f32Mul (f32Add (X' i c) (R' i c)) (f32Add (X' i c) (R' i c))) k j :=
    butterflyTree_congr .sum (fun c hc => by simp only [hX c hc, hR c hc]) k le_rfl j hj
  simp only [residualRmsNorm]
  rw [hb, hX j hj, hR j hj, hE, hG]

theorem layerNormCore_congr {k i j : Nat} {X N E X' N' E' : MatF32}
    (hX : ∀ c, c < 2 ^ k → X i c = X' i c) (hN : ∀ c, c < 2 ^ k → N i c = N' i c)
    (hE : E i j = E' i j)
    (hj : j < 2 ^ k) : layerNormCore k X N E i j = layerNormCore k X' N' E' i j := by
  have hs : ∀ c, c < 2 ^ k → butterflyTree .sum (X i) k c = butterflyTree .sum (X' i) k c :=
    fun c hc => butterflyTree_congr .sum (fun c' hc' => hX c' hc') k le_rfl c hc
  have hxc : ∀ c, c < 2 ^ k →
      f32Sub (X i c) (f32Mul (butterflyTree .sum (X i) k c) (N i c)) =
        f32Sub (X' i c) (f32Mul (butterflyTree .sum (X' i) k c) (N' i c)) := by
    intro c hc; rw [hX c hc, hs c hc, hN c hc]
  have hb : butterflyTree .sum (fun c => f32Mul
        (f32Sub (X i c) (f32Mul (butterflyTree .sum (X i) k c) (N i c)))
        (f32Sub (X i c) (f32Mul (butterflyTree .sum (X i) k c) (N i c)))) k j =
      butterflyTree .sum (fun c => f32Mul
        (f32Sub (X' i c) (f32Mul (butterflyTree .sum (X' i) k c) (N' i c)))
        (f32Sub (X' i c) (f32Mul (butterflyTree .sum (X' i) k c) (N' i c)))) k j :=
    butterflyTree_congr .sum (fun c hc => by simp only [hxc c hc]) k le_rfl j hj
  simp only [layerNormCore]
  rw [hb, hxc j hj, hE]

/-- **Tensor-level soundness of `expSumNorm64Wg2Fp32Rdna3`**: one launch on `gx` workgroups computes the
row softmax with shift `softmaxShift 6 X Y` over rows of 64 on the whole `gx × 64` output tensor. -/
theorem expSumNorm64Wg2Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 64) Y)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 64) (softmaxShift 6 X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := expSumNorm64Wg2Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 2) (T := 64) (idx := (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val)) (softmaxShift 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact softmaxShift_congr (fun c hc => laneRead_eq hX i c hi hc) (fun c hc => laneRead_eq hY i c hi hc) hj

/-- **Tensor-level soundness of `expSumNorm128Wg4Fp32Rdna3`**: one launch on `gx` workgroups computes the
row softmax with shift `softmaxShift 7 X Y` over rows of 128 on the whole `gx × 128` output tensor. -/
theorem expSumNorm128Wg4Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Y)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm128Wg4Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm128Wg4Fp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 128) (softmaxShift 7 X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := expSumNorm128Wg4Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 4) (T := 128) (idx := (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val)) (softmaxShift 7 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact softmaxShift_congr (fun c hc => laneRead_eq hX i c hi hc) (fun c hc => laneRead_eq hY i c hi hc) hj

/-- **Tensor-level soundness of `rmsVarNorm64Wg2Fp32Rdna3`**: one launch on `gx` workgroups computes the
row RMS-type normalisation `rmsNorm 6 X Eps` over rows of 64 on the whole `gx × 64` output tensor. -/
theorem rmsVarNorm64Wg2Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches rmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Eps : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 1) gx 64) Eps)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch rmsVarNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 64) (rmsNorm 6 X Eps) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := rmsVarNorm64Wg2Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 2) (T := 64) (idx := (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val)) (rmsNorm 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact rmsNorm_congr (fun c hc => laneRead_eq hX i c hi hc) (laneRead_eq hEps i j hi hj) hj

/-- **Tensor-level soundness of `rmsVarNorm128Wg4Fp32Rdna3`**: one launch on `gx` workgroups computes the
weighted row RMS-type normalisation `rmsNormW 7 X Eps Wt` over rows of 128 on the whole `gx × 128` output tensor. -/
theorem rmsVarNorm128Wg4Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Eps Wt : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Eps)
    (hWt : HoldsF32 hbm₀ (laneView (ptrs 2) gx 128) Wt)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 3) gx 128) (rmsNormW 7 X Eps Wt) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 3) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := rmsVarNorm128Wg4Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 4) (T := 128) (idx := (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val)) (rmsNormW 7 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128) (laneRead hbm₀ (ptrs 2) 128))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact rmsNormW_congr (fun c hc => laneRead_eq hX i c hi hc) (laneRead_eq hEps i j hi hj) (laneRead_eq hWt i j hi hj) hj

/-- **Tensor-level soundness of `layerNormCore64Wg2Fp32Rdna3`**: one launch on `gx` workgroups computes the
layer-norm core `layerNormCore 6 X InvN Eps` over rows of 64 on the whole `gx × 64` output tensor. -/
theorem layerNormCore64Wg2Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches layerNormCore64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X InvN Eps : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hInvN : HoldsF32 hbm₀ (laneView (ptrs 1) gx 64) InvN)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 2) gx 64) Eps)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated layerNormCore64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec layerNormCore64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch layerNormCore64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 3) gx 64) (layerNormCore 6 X InvN Eps) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 3) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := layerNormCore64Wg2Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 2) (T := 64) (idx := (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val)) (layerNormCore 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64) (laneRead hbm₀ (ptrs 2) 64))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact layerNormCore_congr (fun c hc => laneRead_eq hX i c hi hc) (fun c hc => laneRead_eq hInvN i c hi hc) (laneRead_eq hEps i j hi hj) hj

/-- **Tensor-level soundness of `residualRmsVarNorm64Wg2Fp32Rdna3`**: one launch on `gx` workgroups computes the
residual + weighted RMS-type normalisation `residualRmsNorm 6 X R Eps G` over rows of 64 on the whole `gx × 64` output tensor. -/
theorem residualRmsVarNorm64Wg2Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches residualRmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Res Eps Gam : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hRes : HoldsF32 hbm₀ (laneView (ptrs 1) gx 64) Res)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 2) gx 64) Eps)
    (hGam : HoldsF32 hbm₀ (laneView (ptrs 3) gx 64) Gam)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated residualRmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16), (10, 24)], [(12, 32)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch residualRmsVarNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 4) gx 64) (residualRmsNorm 6 X Res Eps Gam) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 4) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := residualRmsVarNorm64Wg2Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 2) (T := 64) (idx := (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val)) (residualRmsNorm 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64) (laneRead hbm₀ (ptrs 2) 64) (laneRead hbm₀ (ptrs 3) 64))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact residualRmsNorm_congr (fun c hc => laneRead_eq hX i c hi hc) (fun c hc => laneRead_eq hRes i c hi hc) (laneRead_eq hEps i j hi hj) (laneRead_eq hGam i j hi hj) hj

/-- **Tensor-level soundness of `l2EnergyNorm256Wg8Fp32Rdna3`**: one launch on `gx` workgroups computes the
row RMS-type normalisation `rmsNorm 8 X Eps` over rows of 256 on the whole `gx × 256` output tensor. -/
theorem l2EnergyNorm256Wg8Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches l2EnergyNorm256Wg8Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Eps : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 256) X)
    (hEps : HoldsF32 hbm₀ (laneView (ptrs 1) gx 256) Eps)
    (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated l2EnergyNorm256Wg8Fp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch l2EnergyNorm256Wg8Fp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 256) (rmsNorm 8 X Eps) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 256) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := l2EnergyNorm256Wg8Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 8) (T := 256) (idx := (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val)) (rmsNorm 8 (laneRead hbm₀ (ptrs 0) 256) (laneRead hbm₀ (ptrs 1) 256))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact rmsNorm_congr (fun c hc => laneRead_eq hX i c hi hc) (laneRead_eq hEps i j hi hj) hj

/-- **Tensor-level soundness of `wg2WaveAddU32Rdna3`**: one launch on `gx` workgroups computes the
element-wise `u32` addition on the whole `gx × 64` output tensor. -/
theorem wg2WaveAddU32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg2WaveAddU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 64) Y)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg2WaveAddU32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg2WaveAddU32Rdna3Verified.emitted
      (gridInit (vkLaunch wg2WaveAddU32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 64) (zipWith (· + ·) X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg2WaveAddU32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 2) (T := 64) (idx := (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val)) (zipWith (· + ·) (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [zipWith, laneRead_eq hX i j hi hj, laneRead_eq hY i j hi hj]

/-- **Tensor-level soundness of `wg4WaveBiasReluFp32Rdna3`**: one launch on `gx` workgroups computes the
element-wise bias + clamp `biasRelu X B Cl = max(X + B, Cl)` on the whole `gx × 128` output tensor. -/
theorem wg4WaveBiasReluFp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Bs Cl : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hBs : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Bs)
    (hCl : HoldsF32 hbm₀ (laneView (ptrs 2) gx 128) Cl)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveBiasReluFp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveBiasReluFp32Rdna3Verified.emitted
      (gridInit (vkLaunch wg4WaveBiasReluFp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 3) gx 128) (biasRelu X Bs Cl) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 3) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg4WaveBiasReluFp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 4) (T := 128) (idx := (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val)) (biasRelu (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128) (laneRead hbm₀ (ptrs 2) 128))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [biasRelu, zipWith3, laneRead_eq hX i j hi hj, laneRead_eq hBs i j hi hj, laneRead_eq hCl i j hi hj]

/-- **Tensor-level soundness of `wg8WaveAxpyFp32Rdna3`**: one launch on `gx` workgroups computes the
element-wise single-rounding `axpy A X Y = fma(A, X, Y)` on the whole `gx × 256` output tensor. -/
theorem wg8WaveAxpyFp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A X Y : MatF32)
    (hA : HoldsF32 hbm₀ (laneView (ptrs 0) gx 256) A)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 1) gx 256) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 2) gx 256) Y)
    (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveAxpyFp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveAxpyFp32Rdna3Verified.emitted
      (gridInit (vkLaunch wg8WaveAxpyFp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 3) gx 256) (axpy A X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 3) gx 256) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg8WaveAxpyFp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 8) (T := 256) (idx := (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val)) (axpy (laneRead hbm₀ (ptrs 0) 256) (laneRead hbm₀ (ptrs 1) 256) (laneRead hbm₀ (ptrs 2) 256))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [axpy, zipWith3, laneRead_eq hA i j hi hj, laneRead_eq hX i j hi hj, laneRead_eq hY i j hi hj]

/-- **Tensor-level soundness of `expSumNorm32Fp32Rdna3`**: one launch on `gx` workgroups computes the
row softmax with shift `softmaxShift 5 X Y` over rows of 32 (single wave) on the whole `gx × 32` output tensor. -/
theorem expSumNorm32Fp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm32Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 32) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 32) Y)
    (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm32Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm32Fp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 32) (softmaxShift 5 X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 32) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := expSumNorm32Fp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 1) (T := 32) (idx := (fun (_ : Fin 1) (l : Fin 32) => l.val)) (softmaxShift 5 (laneRead hbm₀ (ptrs 0) 32) (laneRead hbm₀ (ptrs 1) 32))
    (fun _ l => l.isLt) (fun c hc => ⟨0, ⟨c, hc⟩, rfl⟩) hG
    (fun wgX hX stF hRun w l => (expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) stF hRun).1 l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact softmaxShift_congr (fun c hc => laneRead_eq hX i c hi hc) (fun c hc => laneRead_eq hY i c hi hc) hj

/-- **Tensor-level soundness of `wg2WaveSumReduceU32Rdna3`**: one launch on `gx` workgroups computes the
`u32` row sum `rowSumU32 64 X` (exact modulo `2^32`) on the whole `gx × 64` output tensor. -/
theorem wg2WaveSumReduceU32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg2WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 64) X)
    (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg2WaveSumReduceU32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0)], [(6, 8)], 14⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg2WaveSumReduceU32Rdna3Verified.emitted
      (gridInit (vkLaunch wg2WaveSumReduceU32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 1) gx 64) (rowSumU32 64 X) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 1) gx 64) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg2WaveSumReduceU32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 2) (T := 64) (idx := (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val)) (rowSumU32 64 (laneRead hbm₀ (ptrs 0) 64))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [rowSumU32]; exact congrArg (BitVec.ofNat 32) (List.foldl_ext _ _ _ (fun s c hc => by simp only [laneRead_eq hX i c hi (List.mem_range.1 hc)]))

/-- **Tensor-level soundness of `wg8WaveSumReduceU32Rdna3`**: one launch on `gx` workgroups computes the
`u32` row sum `rowSumU32 256 X` (exact modulo `2^32`) on the whole `gx × 256` output tensor. -/
theorem wg8WaveSumReduceU32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg8WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 256) X)
    (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveSumReduceU32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0)], [(6, 8)], 14⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveSumReduceU32Rdna3Verified.emitted
      (gridInit (vkLaunch wg8WaveSumReduceU32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 1) gx 256) (rowSumU32 256 X) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 1) gx 256) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg8WaveSumReduceU32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 8) (T := 256) (idx := (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val)) (rowSumU32 256 (laneRead hbm₀ (ptrs 0) 256))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [rowSumU32]; exact congrArg (BitVec.ofNat 32) (List.foldl_ext _ _ _ (fun s c hc => by simp only [laneRead_eq hX i c hi (List.mem_range.1 hc)]))

/-- **Tensor-level soundness of `wg4WaveDotReduceU32Rdna3`**: one launch on `gx` workgroups computes the
`u32` row dot product `rowDotU32 128 X Y` on the whole `gx × 128` output tensor. -/
theorem wg4WaveDotReduceU32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg4WaveDotReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Y)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveDotReduceU32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveDotReduceU32Rdna3Verified.emitted
      (gridInit (vkLaunch wg4WaveDotReduceU32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 128) (rowDotU32 128 X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg4WaveDotReduceU32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 4) (T := 128) (idx := (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val)) (rowDotU32 128 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [rowDotU32]; exact congrArg (BitVec.ofNat 32) (List.foldl_ext _ _ _ (fun s c hc => by simp only [laneRead_eq hX i c hi (List.mem_range.1 hc), laneRead_eq hY i c hi (List.mem_range.1 hc)]))

/-- **Tensor-level soundness of `wg4WaveCondReduceU32Rdna3`**: one launch on `gx` workgroups computes the
conditional `u32` row reduction `rowCondReduceU32 (u32s 0) 128 X Y` on the whole `gx × 128` output tensor. -/
theorem wg4WaveCondReduceU32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg4WaveCondReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 128) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 128) Y)
    (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveCondReduceU32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveCondReduceU32Rdna3Verified.emitted
      (gridInit (vkLaunch wg4WaveCondReduceU32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 128) (rowCondReduceU32 (u32s 0) 128 X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 128) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg4WaveCondReduceU32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 4) (T := 128) (idx := (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val)) (rowCondReduceU32 (u32s 0) 128 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [rowCondReduceU32]; exact congrArg (BitVec.ofNat 32) (List.foldl_ext _ _ _ (fun s c hc => by simp only [laneRead_eq hX i c hi (List.mem_range.1 hc), laneRead_eq hY i c hi (List.mem_range.1 hc)]))

/-- **Tensor-level soundness of `wg8WaveCondDotOrSumFp32Rdna3`**: one launch on `gx` workgroups computes the
`f32` row dot product or row sum (butterfly order) `rowCondDotOrSum (u32s 0) 8 X Y` on the whole `gx × 256` output tensor. -/
theorem wg8WaveCondDotOrSumFp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg8WaveCondDotOrSumFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : MatF32)
    (hX : HoldsF32 hbm₀ (laneView (ptrs 0) gx 256) X)
    (hY : HoldsF32 hbm₀ (laneView (ptrs 1) gx 256) Y)
    (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveCondDotOrSumFp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveCondDotOrSumFp32Rdna3Verified.emitted
      (gridInit (vkLaunch wg8WaveCondDotOrSumFp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneView (ptrs 2) gx 256) (rowCondDotOrSum (u32s 0) 8 X Y) ∧
      (∀ a, ¬ footF32 (laneView (ptrs 2) gx 256) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := wg8WaveCondDotOrSumFp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hSep hsep hC hExec
  have hR := lane_tensor_of_grid (NW := 8) (T := 256) (idx := (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val)) (rowCondDotOrSum (u32s 0) 8 (laneRead hbm₀ (ptrs 0) 256) (laneRead hbm₀ (ptrs 1) 256))
    (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩) hG
    (fun wgX hX stF hRun w l => (wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
      wgX 0 0 (lane_bound hX hB) (hSep wgX hX) stF hRun).1 w l) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  exact by simp only [rowCondDotOrSum]; split <;> exact butterflyTree_congr .sum (fun c hc => by simp only [laneRead_eq hX i c hi hc, laneRead_eq hY i c hi hc]) 8 le_rfl j hj

-- ===========================================================================
-- Non-divisible lengths: the masked `tail_*` kernels on vectors of any length `n ≤ 32 gx`
-- ===========================================================================

/-- Element `j` of a vector read through the tail kernels' address map. -/
def vecRead (h : HBM) (p : BitVec 64) (j : Nat) : BitVec 32 := h (hElemAddr64 p (j / 32) 32 0 (j % 32))

omit [HwFp] in
theorem laneRead_vec {h : HBM} {p : BitVec 64} {n : Nat} {X : Nat → BitVec 32}
    (hX : HoldsF32 h (vecView p n) (fun _ j => X j)) (j : Nat) (hj : j < n) :
    vecRead h p j = X j := by
  have := hX 0 j (by simp [vecView]) hj
  simp only [readF32, vecView_addr] at this
  rw [← this, vecRead]
  simp only [hElemAddr64]
  congr 3
  omega

/-- **Tensor-level soundness of `tailVecAddU32Rdna3` for any length**: one launch on `gx ≥ ⌈n / 32⌉`
workgroups computes the element-wise `u32` addition on the whole length-`n` vector (`n = u32s 0`, not necessarily
a multiple of 32), and changes nothing else (in particular not the masked tail of the last tile). -/
theorem tailVecAddU32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailVecAddU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Y : Nat → BitVec 32)
    (hX : HoldsF32 hbm₀ (vecView (ptrs 0) (u32s 0).toNat) (fun _ j => X j))
    (hY : HoldsF32 hbm₀ (vecView (ptrs 1) (u32s 0).toNat) (fun _ j => Y j))
    (hn : (u32s 0).toNat ≤ gx * 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailVecAddU32Rdna3Verified.emitted
      (gridInit (vkLaunch tailVecAddU32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (vecView (ptrs 2) (u32s 0).toNat) (fun _ j => (X j) + (Y j)) ∧
      (∀ a, ¬ footF32 (vecView (ptrs 2) (u32s 0).toNat) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := tailVecAddU32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hsep hC hExec
  have hR := laneMasked_tensor_of_grid (fun j => (vecRead hbm₀ (ptrs 0) j) + (vecRead hbm₀ (ptrs 1) j)) hn hG
    (fun wgX hX stF hRun l hl => by
      have e := (tailVecAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        wgX 0 0 (lane_bound hX hB) stF hRun).1 l hl
      rw [e]
      have hq : (wgX * 32 + l.val) / 32 = wgX := by omega
      have hr : (wgX * 32 + l.val) % 32 = l.val := by omega
      simp only [vecRead, hq, hr]) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  simp only [vecView] at hj
  simp only [laneRead_vec hX j hj, laneRead_vec hY j hj]

/-- **Tensor-level soundness of `tailFmaAxpyFp32Rdna3` for any length**: one launch on `gx ≥ ⌈n / 32⌉`
workgroups computes the element-wise single-rounding `fma(A, X, Y)` on the whole length-`n` vector (`n = u32s 0`, not necessarily
a multiple of 32), and changes nothing else (in particular not the masked tail of the last tile). -/
theorem tailFmaAxpyFp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailFmaAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A X Y : Nat → BitVec 32)
    (hA : HoldsF32 hbm₀ (vecView (ptrs 0) (u32s 0).toNat) (fun _ j => A j))
    (hX : HoldsF32 hbm₀ (vecView (ptrs 1) (u32s 0).toNat) (fun _ j => X j))
    (hY : HoldsF32 hbm₀ (vecView (ptrs 2) (u32s 0).toNat) (fun _ j => Y j))
    (hn : (u32s 0).toNat ≤ gx * 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailFmaAxpyFp32Rdna3Verified.emitted
      (gridInit (vkLaunch tailFmaAxpyFp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (vecView (ptrs 3) (u32s 0).toNat) (fun _ j => f32Fma (A j) (X j) (Y j)) ∧
      (∀ a, ¬ footF32 (vecView (ptrs 3) (u32s 0).toNat) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := tailFmaAxpyFp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hsep hC hExec
  have hR := laneMasked_tensor_of_grid (fun j => f32Fma (vecRead hbm₀ (ptrs 0) j) (vecRead hbm₀ (ptrs 1) j) (vecRead hbm₀ (ptrs 2) j)) hn hG
    (fun wgX hX stF hRun l hl => by
      have e := (tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        wgX 0 0 (lane_bound hX hB) stF hRun).1 l hl
      rw [e]
      have hq : (wgX * 32 + l.val) / 32 = wgX := by omega
      have hr : (wgX * 32 + l.val) % 32 = l.val := by omega
      simp only [vecRead, hq, hr]) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  simp only [vecView] at hj
  simp only [laneRead_vec hA j hj, laneRead_vec hX j hj, laneRead_vec hY j hj]

/-- **Tensor-level soundness of `tailBiasReluFp32Rdna3` for any length**: one launch on `gx ≥ ⌈n / 32⌉`
workgroups computes the element-wise bias + clamp `max(X + B, Cl)` on the whole length-`n` vector (`n = u32s 0`, not necessarily
a multiple of 32), and changes nothing else (in particular not the masked tail of the last tile). -/
theorem tailBiasReluFp32Rdna3_tensor_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (X Bs Cl : Nat → BitVec 32)
    (hX : HoldsF32 hbm₀ (vecView (ptrs 0) (u32s 0).toNat) (fun _ j => X j))
    (hBs : HoldsF32 hbm₀ (vecView (ptrs 1) (u32s 0).toNat) (fun _ j => Bs j))
    (hCl : HoldsF32 hbm₀ (vecView (ptrs 2) (u32s 0).toNat) (fun _ j => Cl j))
    (hn : (u32s 0).toNat ≤ gx * 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailBiasReluFp32Rdna3Verified.emitted
      (gridInit (vkLaunch tailBiasReluFp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    HoldsF32 gsF.hbm (vecView (ptrs 3) (u32s 0).toNat) (fun _ j => f32Max (f32Add (X j) (Bs j)) (Cl j)) ∧
      (∀ a, ¬ footF32 (vecView (ptrs 3) (u32s 0).toNat) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hG, hFr⟩ := tailBiasReluFp32Rdna3_grid_sound gx ptrs u32s kernarg hka hbm₀ hB hsep hC hExec
  have hR := laneMasked_tensor_of_grid (fun j => f32Max (f32Add (vecRead hbm₀ (ptrs 0) j) (vecRead hbm₀ (ptrs 1) j)) (vecRead hbm₀ (ptrs 2) j)) hn hG
    (fun wgX hX stF hRun l hl => by
      have e := (tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        wgX 0 0 (lane_bound hX hB) stF hRun).1 l hl
      rw [e]
      have hq : (wgX * 32 + l.val) / 32 = wgX := by omega
      have hr : (wgX * 32 + l.val) % 32 = l.val := by omega
      simp only [vecRead, hq, hr]) hFr
  refine ⟨fun i j hi hj => (hR.1 i j hi hj).trans ?_, hR.2⟩
  simp only [vecView] at hj
  simp only [laneRead_vec hX j hj, laneRead_vec hBs j hj, laneRead_vec hCl j hj]

end OpLean.Tensor
