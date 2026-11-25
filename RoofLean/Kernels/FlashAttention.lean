/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Core.IR
public import RoofLean.Kernels.TiledGemm
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.BigOperators.Fin

/-!
# Certified FlashAttention: Exact Online Softmax Equivalence and HBM I/O Complexity Separation

Proves two fundamental guarantees for FlashAttention over arbitrary sequence length `N = Tc * Bc`,
block sizes `Br, Bc`, and head dimension `d`:
1. **Exact Online Softmax Functional Equivalence (`flashAttn_online_eq_exactAttn`)**:
   Over exact real arithmetic (`ℝ` with `Real.exp`), folding tile-wise rescaled online softmax
   states (`m`, `l`, `acc`) across `Tc` key-value tiles of size `Bc` with arbitrary numerical
   shifts `blockMax : Fin Tc → ℝ` produces the exact same output ratio `acc / l` as full
   un-tiled materialized attention `(∑ exp(s_i) * v_i) / (∑ exp(s_i))`.
2. **HBM I/O Complexity Separation (`flashAttn_zero_quadratic_writes`, `flashAttn_io_strictly_less`)**:
   * Standard attention materializes `S` and `P` (`N × N`) in HBM: writes `N*d + 2*N^2`,
     total HBM traffic `4*N*d + 4*N^2`.
   * FlashAttention performs **zero quadratic HBM writes** (writes `N*d` only, strictly linear
     in `N`), reducing total HBM traffic to `2*N*d + 2*Tr*N*d`, strictly less than standard
     attention whenever `d < 2 * Br` (e.g., `d = 128, Br = 128`).
-/

@[expose] public section

namespace RoofLean.Kernels

/-! ## Online Softmax Equivalence over Exact Reals -/

/-- Exact un-tiled attention numerator/denominator ratio for one head-dimension column. -/
noncomputable def exactAttn {n : ℕ} (s v : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, Real.exp (s i) * v i) / (∑ i : Fin n, Real.exp (s i))

/-- Running tile state for FlashAttention online softmax (`m`: shift, `l`: exp sum, `acc`: unnormalized output). -/
structure OnlineState where
  m : ℝ
  l : ℝ
  acc : ℝ

/-- Normalized output representation used in FlashAttention-2 (`O = acc / l`). -/
structure OnlineNormState where
  m : ℝ
  l : ℝ
  out : ℝ

/-- Combine running online softmax state `st` with a new KV tile summary `(m_blk, l_blk, acc_blk)`. -/
noncomputable def onlineUpdate (st : OnlineState) (m_blk l_blk acc_blk : ℝ) : OnlineState :=
  let m_new := max st.m m_blk
  { m := m_new
    l := Real.exp (st.m - m_new) * st.l + Real.exp (m_blk - m_new) * l_blk
    acc := Real.exp (st.m - m_new) * st.acc + Real.exp (m_blk - m_new) * acc_blk }

lemma exp_rescale_sum {n : ℕ} (S : Finset (Fin n)) (s : Fin n → ℝ) (m₁ m₂ : ℝ) :
    Real.exp (m₁ - m₂) * (∑ i ∈ S, Real.exp (s i - m₁)) =
      ∑ i ∈ S, Real.exp (s i - m₂) := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Real.exp_add, add_comm (m₁ - m₂), sub_add_sub_cancel]

lemma exp_rescale_sum_mul {n : ℕ} (S : Finset (Fin n)) (s v : Fin n → ℝ) (m₁ m₂ : ℝ) :
    Real.exp (m₁ - m₂) * (∑ i ∈ S, Real.exp (s i - m₁) * v i) =
      ∑ i ∈ S, Real.exp (s i - m₂) * v i := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← mul_assoc, ← Real.exp_add, add_comm (m₁ - m₂), sub_add_sub_cancel]

/-- Algebraic tile-merge invariant for `onlineUpdate` over any two disjoint index sets `S₁, S₂`. -/
theorem onlineUpdate_invariant {n : ℕ} (S₁ S₂ : Finset (Fin n)) (hdisj : Disjoint S₁ S₂)
    (s v : Fin n → ℝ) (st : OnlineState) (m_blk l_blk acc_blk : ℝ)
    (hl₁ : st.l = ∑ i ∈ S₁, Real.exp (s i - st.m))
    (ha₁ : st.acc = ∑ i ∈ S₁, Real.exp (s i - st.m) * v i)
    (hl₂ : l_blk = ∑ i ∈ S₂, Real.exp (s i - m_blk))
    (ha₂ : acc_blk = ∑ i ∈ S₂, Real.exp (s i - m_blk) * v i) :
    let st' := onlineUpdate st m_blk l_blk acc_blk
    st'.l = ∑ i ∈ S₁ ∪ S₂, Real.exp (s i - st'.m) ∧
    st'.acc = ∑ i ∈ S₁ ∪ S₂, Real.exp (s i - st'.m) * v i := by
  dsimp only [onlineUpdate]
  constructor
  · rw [hl₁, hl₂, exp_rescale_sum, exp_rescale_sum, ← Finset.sum_union hdisj]
  · rw [ha₁, ha₂, exp_rescale_sum_mul, exp_rescale_sum_mul, ← Finset.sum_union hdisj]

/-- Canceling the global shift `m` recovers exact attention `(∑ exp(s_i) * v_i) / (∑ exp(s_i))`. -/
theorem onlineState_ratio_eq_exact {n : ℕ} (s v : Fin n → ℝ) (m : ℝ) :
    (∑ i : Fin n, Real.exp (s i - m) * v i) / (∑ i : Fin n, Real.exp (s i - m)) =
      exactAttn s v := by
  unfold exactAttn
  have hnum : Real.exp (0 - m) * (∑ i : Fin n, Real.exp (s i) * v i) =
      ∑ i : Fin n, Real.exp (s i - m) * v i := by
    have h := exp_rescale_sum_mul Finset.univ s v 0 m
    simpa only [sub_zero] using h
  have hden : Real.exp (0 - m) * (∑ i : Fin n, Real.exp (s i)) =
      ∑ i : Fin n, Real.exp (s i - m) := by
    have h := exp_rescale_sum Finset.univ s 0 m
    simpa only [sub_zero] using h
  rw [← hnum, ← hden]
  exact mul_div_mul_left _ _ (ne_of_gt (Real.exp_pos (0 - m)))

/-- Prefix index set covering the first `k` KV blocks `[0 .. k * Bc)`. -/
def prefixSet (Tc Bc k : ℕ) : Finset (Fin (Tc * Bc)) :=
  Finset.univ.filter (fun idx => idx.val < k * Bc)

/-- Single KV tile index set `[kb * Bc .. (kb + 1) * Bc)`. -/
def blockSet (Tc Bc kb : ℕ) : Finset (Fin (Tc * Bc)) :=
  Finset.univ.filter (fun idx => kb * Bc ≤ idx.val ∧ idx.val < (kb + 1) * Bc)

lemma prefixSet_zero (Tc Bc : ℕ) : prefixSet Tc Bc 0 = ∅ := by
  ext i
  simp [prefixSet]

lemma prefixSet_succ (Tc Bc k : ℕ) :
    prefixSet Tc Bc (k + 1) = prefixSet Tc Bc k ∪ blockSet Tc Bc k := by
  ext i
  simp only [prefixSet, blockSet, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
  rw [Nat.add_mul, Nat.one_mul]
  omega

lemma disjoint_prefixSet_blockSet (Tc Bc k : ℕ) :
    Disjoint (prefixSet Tc Bc k) (blockSet Tc Bc k) := by
  rw [Finset.disjoint_left]
  intro i hi₁ hi₂
  simp only [prefixSet, blockSet, Finset.mem_filter, Finset.mem_univ, true_and] at hi₁ hi₂
  omega

lemma prefixSet_full (Tc Bc : ℕ) : prefixSet Tc Bc Tc = Finset.univ := by
  ext i
  simp [prefixSet]

/-- Explicit inner-tile exp sum for KV block `kb : Fin Tc`. -/
noncomputable def blockExpSum {Tc Bc : ℕ} (s : Fin (Tc * Bc) → ℝ)
    (m_blk : ℝ) (kb : Fin Tc) : ℝ :=
  ∑ kk : Fin Bc, Real.exp (s ⟨kb.val * Bc + kk.val, tiled_idx_lt kb kk⟩ - m_blk)

/-- Explicit inner-tile weighted exp sum for KV block `kb : Fin Tc`. -/
noncomputable def blockAccSum {Tc Bc : ℕ} (s v : Fin (Tc * Bc) → ℝ)
    (m_blk : ℝ) (kb : Fin Tc) : ℝ :=
  ∑ kk : Fin Bc, Real.exp (s ⟨kb.val * Bc + kk.val, tiled_idx_lt kb kk⟩ - m_blk) *
    v ⟨kb.val * Bc + kk.val, tiled_idx_lt kb kk⟩

private lemma blockSum_eq_sum_blockSet {Tc Bc : ℕ} (_hBc : 0 < Bc)
    (kb : Fin Tc) (f : Fin (Tc * Bc) → ℝ) :
    (∑ kk : Fin Bc, f ⟨kb.val * Bc + kk.val, tiled_idx_lt kb kk⟩) =
      ∑ idx ∈ blockSet Tc Bc kb.val, f idx := by
  refine Finset.sum_nbij (fun kk : Fin Bc => (⟨kb.val * Bc + kk.val, tiled_idx_lt kb kk⟩ : Fin (Tc * Bc)))
    ?_ ?_ ?_ ?_
  · intro kk _
    simp only [blockSet, Finset.mem_filter, Finset.mem_univ, true_and]
    have h1 : kb.val * Bc + kk.val < kb.val * Bc + Bc := by
      have := kk.isLt; omega
    have h2 : kb.val * Bc + Bc = (kb.val + 1) * Bc := (Nat.succ_mul kb.val Bc).symm
    omega
  · intro kk₁ _ kk₂ _ heq
    have hv := congrArg Fin.val heq
    dsimp only at hv
    exact Fin.ext (by omega)
  · intro idx hidx
    simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq, blockSet] at hidx
    rcases hidx with ⟨hge, hlt⟩
    have hdiff_lt : idx.val - kb.val * Bc < Bc := by
      have h1 : (kb.val + 1) * Bc = kb.val * Bc + Bc := Nat.succ_mul kb.val Bc
      omega
    refine ⟨⟨idx.val - kb.val * Bc, hdiff_lt⟩, Finset.mem_coe.mpr (Finset.mem_univ _), ?_⟩
    ext
    dsimp only
    omega
  · intro _ _; rfl

/-- Prefix execution of the FlashAttention KV-tile loop for the first `k + 1` tiles. -/
noncomputable def flashOnlinePrefix {Tc Bc : ℕ} (hTc : 0 < Tc)
    (s v : Fin (Tc * Bc) → ℝ) (blockMax : Fin Tc → ℝ) : ℕ → OnlineState
  | 0 =>
      let kb0 : Fin Tc := ⟨0, hTc⟩
      let m0 := blockMax kb0
      { m := m0, l := blockExpSum s m0 kb0, acc := blockAccSum s v m0 kb0 }
  | k + 1 =>
      let prev := flashOnlinePrefix hTc s v blockMax k
      if hk : k + 1 < Tc then
        let kb : Fin Tc := ⟨k + 1, hk⟩
        let mb := blockMax kb
        onlineUpdate prev mb (blockExpSum s mb kb) (blockAccSum s v mb kb)
      else prev

/-- Full FlashAttention KV-tile online softmax accumulation across all `Tc` blocks. -/
noncomputable def flashOnlineRun {Tc Bc : ℕ} (hTc : 0 < Tc)
    (s v : Fin (Tc * Bc) → ℝ) (blockMax : Fin Tc → ℝ) : OnlineState :=
  flashOnlinePrefix hTc s v blockMax (Tc - 1)

private lemma flashOnlinePrefix_invariant {Tc Bc : ℕ} (hTc : 0 < Tc) (hBc : 0 < Bc)
    (s v : Fin (Tc * Bc) → ℝ) (blockMax : Fin Tc → ℝ) (k : ℕ) (hk : k < Tc) :
    let st := flashOnlinePrefix hTc s v blockMax k
    st.l = ∑ i ∈ prefixSet Tc Bc (k + 1), Real.exp (s i - st.m) ∧
    st.acc = ∑ i ∈ prefixSet Tc Bc (k + 1), Real.exp (s i - st.m) * v i := by
  induction k with
  | zero =>
      dsimp only [flashOnlinePrefix]
      have hp1 : prefixSet Tc Bc (0 + 1) = blockSet Tc Bc 0 := by
        rw [prefixSet_succ, prefixSet_zero, Finset.empty_union]
      rw [hp1]
      constructor
      · unfold blockExpSum
        exact blockSum_eq_sum_blockSet hBc ⟨0, hTc⟩ (fun idx => Real.exp (s idx - blockMax ⟨0, hTc⟩))
      · unfold blockAccSum
        exact blockSum_eq_sum_blockSet hBc ⟨0, hTc⟩
          (fun idx => Real.exp (s idx - blockMax ⟨0, hTc⟩) * v idx)
  | succ m ih =>
      have hm_lt : m < Tc := by omega
      obtain ⟨ihl, iha⟩ := ih hm_lt
      dsimp only [flashOnlinePrefix]
      simp only [hk, ↓reduceDIte]
      let kb : Fin Tc := ⟨m + 1, hk⟩
      have hl₂ : blockExpSum s (blockMax kb) kb =
          ∑ i ∈ blockSet Tc Bc (m + 1), Real.exp (s i - blockMax kb) := by
        unfold blockExpSum
        exact blockSum_eq_sum_blockSet hBc kb (fun idx => Real.exp (s idx - blockMax kb))
      have ha₂ : blockAccSum s v (blockMax kb) kb =
          ∑ i ∈ blockSet Tc Bc (m + 1), Real.exp (s i - blockMax kb) * v i := by
        unfold blockAccSum
        exact blockSum_eq_sum_blockSet hBc kb (fun idx => Real.exp (s idx - blockMax kb) * v idx)
      have hinv := onlineUpdate_invariant (prefixSet Tc Bc (m + 1)) (blockSet Tc Bc (m + 1))
        (disjoint_prefixSet_blockSet Tc Bc (m + 1)) s v
        (flashOnlinePrefix hTc s v blockMax m) (blockMax kb)
        (blockExpSum s (blockMax kb) kb) (blockAccSum s v (blockMax kb) kb)
        ihl iha hl₂ ha₂
      rw [← prefixSet_succ] at hinv
      exact hinv

/-- **Main Functional Correctness Theorem for FlashAttention**:
For ALL `Tc ≥ 1`, `Bc ≥ 1`, arbitrary score vector `s : Fin (Tc * Bc) → ℝ`, value vector `v`,
and arbitrary per-tile shifts `blockMax : Fin Tc → ℝ`, the online-softmax tiled accumulation
produces the exact same result `acc / l` as un-tiled full attention. -/
theorem flashAttn_online_eq_exactAttn {Tc Bc : ℕ} (hTc : 0 < Tc) (hBc : 0 < Bc)
    (s v : Fin (Tc * Bc) → ℝ) (blockMax : Fin Tc → ℝ) :
    (flashOnlineRun hTc s v blockMax).acc / (flashOnlineRun hTc s v blockMax).l =
      exactAttn s v := by
  unfold flashOnlineRun
  have hlt : Tc - 1 < Tc := Nat.sub_lt hTc Nat.one_pos
  obtain ⟨hl, ha⟩ := flashOnlinePrefix_invariant hTc hBc s v blockMax (Tc - 1) hlt
  have hsucc : Tc - 1 + 1 = Tc := Nat.sub_add_cancel hTc
  rw [hsucc, prefixSet_full] at hl ha
  rw [ha, hl]
  exact onlineState_ratio_eq_exact s v _

/-! ## HBM I/O Complexity Separation: Standard Attention vs FlashAttention -/

/-- Standard materialized attention cost: reads/writes `S` and `P` (`N × N`) in HBM. -/
def stdAttnCost (N d : ℕ) : HardwareCost where
  hbmReadElems := 3 * N * d + 2 * N * N
  hbmWriteElems := N * d + 2 * N * N
  hbmTransactions := (4 * N * d + 4 * N * N) / 32
  smemExtraReplays := 0
  flops := 4 * N * N * d
  syncBarriers := 3
  span := 2 * N

/-- FlashAttention fused tiled cost: streams `K, V` per Q-tile (`Tr` passes), zero `N × N` writes. -/
def flashAttnCost (N d Tr : ℕ) : HardwareCost where
  hbmReadElems := N * d + 2 * Tr * N * d
  hbmWriteElems := N * d
  hbmTransactions := (2 * N * d + 2 * Tr * N * d) / 32
  smemExtraReplays := 0
  flops := 4 * N * N * d
  syncBarriers := 2 * Tr
  span := 2 * N

/-- FlashAttention writes strictly `N * d` elements to HBM (zero `N × N` HBM materialization). -/
theorem flashAttn_zero_quadratic_writes (N d Tr : ℕ) :
    (flashAttnCost N d Tr).hbmWriteElems = N * d := rfl

/-- Standard attention writes `N * d + 2 * N * N` elements to HBM. -/
theorem stdAttn_quadratic_writes (N d : ℕ) :
    (stdAttnCost N d).hbmWriteElems = N * d + 2 * N * N := rfl

theorem flashAttn_hbmTotalElems (N d Tr : ℕ) :
    (flashAttnCost N d Tr).hbmTotalElems = 2 * N * d + 2 * Tr * N * d := by
  simp only [HardwareCost.hbmTotalElems, flashAttnCost]
  rw [Nat.add_right_comm (N * d) (2 * Tr * N * d) (N * d), ← Nat.two_mul, ← Nat.mul_assoc]

theorem stdAttn_hbmTotalElems (N d : ℕ) :
    (stdAttnCost N d).hbmTotalElems = 4 * N * d + 4 * N * N := by
  simp only [HardwareCost.hbmTotalElems, stdAttnCost]
  simp only [Nat.mul_assoc]
  omega

/-- Exact HBM traffic savings formula when `Tr * d ≤ 2 * N`. -/
theorem flashAttn_io_gap (N d Tr : ℕ) (hle : Tr * d ≤ 2 * N) :
    (stdAttnCost N d).hbmTotalElems - (flashAttnCost N d Tr).hbmTotalElems =
      2 * N * d + 2 * N * (2 * N - Tr * d) := by
  rw [stdAttn_hbmTotalElems, flashAttn_hbmTotalElems]
  have h1 : 2 * N * (2 * N - Tr * d) = 4 * N * N - 2 * N * (Tr * d) := by
    rw [Nat.mul_sub_left_distrib]
    simp only [Nat.mul_comm, Nat.mul_left_comm]
  have h2 : 2 * Tr * N * d = 2 * N * (Tr * d) := by
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have h3 : 2 * N * (Tr * d) ≤ 4 * N * N := by
    calc
      2 * N * (Tr * d) ≤ 2 * N * (2 * N) := Nat.mul_le_mul_left (2 * N) hle
      _ = 4 * N * N := by simp only [Nat.mul_comm, Nat.mul_left_comm]
  rw [h1, h2]
  simp only [Nat.mul_assoc] at h3 ⊢
  omega

/-- Strict HBM I/O complexity separation: for `N = Tr * Br` (`Tr > 0`, `Br > 0`) and `d < 2 * Br`,
FlashAttention transfers strictly fewer HBM elements than standard attention. -/
theorem flashAttn_io_strictly_less (N d Tr Br : ℕ)
    (hN : N = Tr * Br) (hTr : 0 < Tr) (hBr : 0 < Br) (hd : d < 2 * Br) :
    (flashAttnCost N d Tr).hbmTotalElems < (stdAttnCost N d).hbmTotalElems := by
  rw [flashAttn_hbmTotalElems, stdAttn_hbmTotalElems]
  have hN_pos : 0 < N := by rw [hN]; exact Nat.mul_pos hTr hBr
  have hlt_td : Tr * d < 2 * N := by
    rw [hN]
    calc
      Tr * d < Tr * (2 * Br) := Nat.mul_lt_mul_of_pos_left hd hTr
      _ = 2 * (Tr * Br) := by rw [Nat.mul_left_comm]
  have h1 : 2 * Tr * N * d < 4 * N * N := by
    calc
      2 * Tr * N * d = 2 * N * (Tr * d) := by
          simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
      _ < 2 * N * (2 * N) := Nat.mul_lt_mul_of_pos_left hlt_td (by omega)
      _ = 4 * N * N := by simp only [Nat.mul_comm, Nat.mul_left_comm]
  simp only [Nat.mul_assoc] at h1 ⊢
  omega

end RoofLean.Kernels
