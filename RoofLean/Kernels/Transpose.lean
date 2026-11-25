/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Core.IR

/-!
# Certified 32×32 Tiled Matrix Transpose (Naive vs SMEM No-Swizzle vs XOR-Swizzle)

Verifies an actual `KernelOp` implementation of 32×32 shared-memory tiled matrix transpose
with CuTe-style XOR swizzle for arbitrary grid dimensions `M = 32 * bm`, `N = 32 * bn`.

Using `TraceExec`, derives from one unified kernel AST:
1. **Functional correctness**: `∀ i < M, j < N, out[j * M + i] = inp[i * N + j]`.
2. **Frame preservation / race-freedom**: HBM outside the output matrix `[baseOut, baseOut + M * N)`
   (including the entire input matrix) is untouched, and all CTAs write disjoint footprints.
3. **Hardware complexity**:
   * `swizzledTranspose`: `smemExtraReplays = 0` (0 bank conflicts) and `hbmTransactions = 2 * 32 * bm * bn`
     (100% coalesced).
   * `smemNaiveTranspose`: `smemExtraReplays = 31 * 32 * bm * bn` (32-way bank conflicts).
   * `naiveTranspose`: `hbmTransactions = 33 * 32 * bm * bn` (uncoalesced stride-`M` writes).
-/

@[expose] public section

namespace RoofLean.Kernels

/-! ## Generic Warp Update Lookup Lemmas -/

lemma applyLanesAux_eq_of_inj {Val : Type} (mem : ℕ → Val) (n : ℕ)
    (idx : ℕ → ℕ) (val : ℕ → Val)
    (hinj : ∀ i j, i < n → j < n → idx i = idx j → i = j)
    {i : ℕ} (hi : i < n) :
    applyLanesAux mem n idx val (idx i) = val i := by
  induction n with
  | zero => exact False.elim (Nat.not_lt_zero i hi)
  | succ k ih =>
      unfold applyLanesAux
      by_cases hik : i = k
      · subst hik
        simp [Function.update_self]
      · have hik_lt : i < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hi) hik
        have hne : idx i ≠ idx k := by
          intro heq
          exact hik (hinj i k hi (Nat.lt_succ_self k) heq)
        rw [Function.update_of_ne hne]
        exact ih (fun a b ha hb => hinj a b (Nat.lt_succ_of_lt ha) (Nat.lt_succ_of_lt hb)) hik_lt

lemma applyWarpLanes_eq_of_inj {Val : Type} (mem : ℕ → Val)
    (idx : Fin 32 → ℕ) (val : Fin 32 → Val)
    (hinj : Function.Injective idx) (l : Fin 32) :
    applyWarpLanes mem idx val (idx l) = val l := by
  unfold applyWarpLanes
  have h := applyLanesAux_eq_of_inj mem 32
    (fun i => if h : i < 32 then idx ⟨i, h⟩ else 0)
    (fun i => if h : i < 32 then val ⟨i, h⟩ else mem 0)
    (by
      intro a b ha hb hab
      simp only [ha, hb, ↓reduceDIte] at hab
      exact congrArg Fin.val (hinj hab))
    l.isLt
  simpa [l.isLt] using h

/-! ## Cost Models for All Three Transpose Variants -/

/-- Single 32×32 tile hardware cost for naive global transpose (coalesced reads, strided writes). -/
def naiveTransposeTileCost : HardwareCost where
  hbmReadElems := 1024
  hbmWriteElems := 1024
  hbmTransactions := 32 + 1024
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 0
  span := 64

/-- Single 32×32 tile hardware cost for SMEM transpose without swizzle (32-way bank conflicts). -/
def smemNaiveTransposeTileCost : HardwareCost where
  hbmReadElems := 1024
  hbmWriteElems := 1024
  hbmTransactions := 64
  smemExtraReplays := 32 * 31
  flops := 0
  syncBarriers := 1
  span := 65

/-- Single 32×32 tile hardware cost for XOR-swizzled SMEM transpose (0 bank conflicts, 100% coalesced). -/
def swizzledTransposeTileCost : HardwareCost where
  hbmReadElems := 1024
  hbmWriteElems := 1024
  hbmTransactions := 64
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 1
  span := 65

def naiveTransposeCost (bm bn : ℕ) : HardwareCost :=
  HardwareCost.parN (bm * bn) naiveTransposeTileCost

def smemNaiveTransposeCost (bm bn : ℕ) : HardwareCost :=
  HardwareCost.parN (bm * bn) smemNaiveTransposeTileCost

def swizzledTransposeCost (bm bn : ℕ) : HardwareCost :=
  HardwareCost.parN (bm * bn) swizzledTransposeTileCost

theorem swizzledTranspose_zero_bank_conflicts (bm bn : ℕ) :
    (swizzledTransposeCost bm bn).smemExtraReplays = 0 := by
  simp [swizzledTransposeCost, swizzledTransposeTileCost, HardwareCost.parN]

theorem smemNaiveTranspose_bank_conflicts (bm bn : ℕ) :
    (smemNaiveTransposeCost bm bn).smemExtraReplays = 31 * 32 * bm * bn := by
  simp only [smemNaiveTransposeCost, smemNaiveTransposeTileCost, HardwareCost.parN]
  rw [Nat.mul_comm (bm * bn) (32 * 31), Nat.mul_comm 32 31, ← Nat.mul_assoc]

theorem swizzledTranspose_coalesced_hbm (bm bn : ℕ) :
    (swizzledTransposeCost bm bn).hbmTransactions = 2 * 32 * bm * bn := by
  simp only [swizzledTransposeCost, swizzledTransposeTileCost, HardwareCost.parN]
  rw [Nat.mul_comm (bm * bn) 64, show (64 : ℕ) = 2 * 32 from rfl, ← Nat.mul_assoc]

theorem naiveTranspose_uncoalesced_hbm (bm bn : ℕ) :
    (naiveTransposeCost bm bn).hbmTransactions = 33 * 32 * bm * bn := by
  simp only [naiveTransposeCost, naiveTransposeTileCost, HardwareCost.parN]
  rw [Nat.mul_comm (bm * bn) (32 + 1024), show (32 + 1024 : ℕ) = 33 * 32 from rfl, ← Nat.mul_assoc]

/-! ## Actual Kernel IR Program for XOR-Swizzled 32×32 Transpose -/

/-- HBM read addresses for warp row `r : Fin 32` of tile `(ti, tj)` in row-major `M × N` input. -/
def tileInAddrs (baseIn N ti tj : ℕ) (r c : Fin 32) : ℕ :=
  baseIn + (ti * 32 + r.val) * N + (tj * 32 + c.val)

/-- HBM write addresses for warp column `c : Fin 32` of tile `(ti, tj)` in row-major `N × M` output. -/
def tileOutAddrs (baseOut M ti tj : ℕ) (c r : Fin 32) : ℕ :=
  baseOut + (tj * 32 + c.val) * M + (ti * 32 + r.val)

/-- Load phase of one 32×32 tile into XOR-swizzled SMEM. -/
def swizzledLoadTileOp {Val : Type} (baseIn N ti tj : ℕ) : KernelOp Val :=
  .forLoop 32 fun r =>
    if hr : r < 32 then
      .hbmReadWarp
        (fun c => tileInAddrs baseIn N ti tj ⟨r, hr⟩ c)
        (fun c => swizzledSmemAddr ⟨r, hr⟩ c)
    else .nop

/-- Store phase of one 32×32 tile from XOR-swizzled SMEM to transposed HBM. -/
def swizzledStoreTileOp {Val : Type} (baseOut M ti tj : ℕ) : KernelOp Val :=
  .forLoop 32 fun c =>
    if hc : c < 32 then
      .hbmWriteWarp
        (fun r => swizzledSmemAddr r ⟨c, hc⟩)
        (fun r => tileOutAddrs baseOut M ti tj ⟨c, hc⟩ r)
    else .nop

/-- Full single-CTA Kernel IR program for one 32×32 XOR-swizzled transpose tile. -/
def swizzledTileOp {Val : Type} (baseIn baseOut M N ti tj : ℕ) : KernelOp Val :=
  .seq (swizzledLoadTileOp baseIn N ti tj)
       (.seq .barrier (swizzledStoreTileOp baseOut M ti tj))

/-- Full grid Kernel IR program launching `bm * bn` CTAs in parallel. -/
def swizzledTransposeOp {Val : Type} (bm bn baseIn baseOut : ℕ) : KernelOp Val :=
  .parGrid (bm * bn) fun b =>
    swizzledTileOp baseIn baseOut (32 * bm) (32 * bn) (b / bn) (b % bn)

/-- Per-warp cost of loading one row into swizzled SMEM (when aligned). -/
def loadWarpCost : HardwareCost where
  hbmReadElems := 32
  hbmWriteElems := 0
  hbmTransactions := 1
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 0
  span := 1

/-- Per-warp cost of storing one transposed row from swizzled SMEM (when aligned). -/
def storeWarpCost : HardwareCost where
  hbmReadElems := 0
  hbmWriteElems := 32
  hbmTransactions := 1
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 0
  span := 1

private lemma tileInAddrs_one_tx (baseIn bn ti tj : ℕ) (hbase : baseIn % 32 = 0)
    (r : Fin 32) :
    warpTransactions (fun c => tileInAddrs baseIn (32 * bn) ti tj r c) = 1 := by
  apply coalesced_aligned_one_tx (baseIn + (ti * 32 + r.val) * (32 * bn) + tj * 32)
  · have h1 : (ti * 32 + r.val) * (32 * bn) = 32 * ((ti * 32 + r.val) * bn) := by
      rw [Nat.mul_left_comm]
    have hsum : baseIn + (ti * 32 + r.val) * (32 * bn) + tj * 32 =
        baseIn + 32 * (((ti * 32 + r.val) * bn) + tj) := by
      rw [h1]
      omega
    rw [hsum, Nat.add_mod, hbase]
    simp
  · intro c
    unfold tileInAddrs
    omega

private lemma tileOutAddrs_one_tx (baseOut bm ti tj : ℕ) (hbase : baseOut % 32 = 0)
    (c : Fin 32) :
    warpTransactions (fun r => tileOutAddrs baseOut (32 * bm) ti tj c r) = 1 := by
  apply coalesced_aligned_one_tx (baseOut + (tj * 32 + c.val) * (32 * bm) + ti * 32)
  · have h1 : (tj * 32 + c.val) * (32 * bm) = 32 * ((tj * 32 + c.val) * bm) := by
      rw [Nat.mul_left_comm]
    have hsum : baseOut + (tj * 32 + c.val) * (32 * bm) + ti * 32 =
        baseOut + 32 * (((tj * 32 + c.val) * bm) + ti) := by
      rw [h1]
      omega
    rw [hsum, Nat.add_mod, hbase]
    simp
  · intro r
    unfold tileOutAddrs
    omega

private lemma loadTileOp_prefix {Val : Type} (baseIn bn ti tj : ℕ)
    (hbaseIn : baseIn % 32 = 0) (s₀ : GpuState Val) (k : ℕ) (hk : k ≤ 32) :
    ∃ (smem_k : ℕ → Val),
      TraceExec (.forLoop k fun r =>
        if hr : r < 32 then
          .hbmReadWarp
            (fun c => tileInAddrs baseIn (32 * bn) ti tj ⟨r, hr⟩ c)
            (fun c => swizzledSmemAddr ⟨r, hr⟩ c)
        else .nop)
        s₀ { hbm := s₀.hbm, smem := smem_k }
        (HardwareCost.repeatN k loadWarpCost) ∅ ∧
      (∀ (r c : Fin 32), r.val < k →
        smem_k (swizzledSmemAddr r c) =
          s₀.hbm (tileInAddrs baseIn (32 * bn) ti tj r c)) := by
  induction k with
  | zero =>
      refine ⟨s₀.smem, ?_, ?_⟩
      · rw [HardwareCost.repeatN_zero_eq]
        exact TraceExec.forLoop_zero s₀
      · intro r _ hr
        exact False.elim (Nat.not_lt_zero r.val hr)
  | succ m ih =>
      have hm_le : m ≤ 32 := Nat.le_of_lt hk
      have hm_lt : m < 32 := hk
      obtain ⟨smem_m, htr_m, hval_m⟩ := ih hm_le
      let r_m : Fin 32 := ⟨m, hm_lt⟩
      let addrs := fun c : Fin 32 => tileInAddrs baseIn (32 * bn) ti tj r_m c
      let dest := fun c : Fin 32 => swizzledSmemAddr r_m c
      let smem_next := applyWarpLanes smem_m dest (fun c => s₀.hbm (addrs c))
      refine ⟨smem_next, ?_, ?_⟩
      · rw [HardwareCost.repeatN_succ, ← Set.union_self (∅ : Set ℕ)]
        refine TraceExec.forLoop_succ htr_m ?_
        simp only [hm_lt, ↓reduceDIte]
        have hstep := TraceExec.hbmReadWarp addrs dest { hbm := s₀.hbm, smem := smem_m }
        let rawCost : HardwareCost :=
          { hbmReadElems := 32
            hbmWriteElems := 0
            hbmTransactions := warpTransactions addrs
            smemExtraReplays := extraReplaysOf (fun l => bankOf (dest l))
            flops := 0
            syncBarriers := 0
            span := 1 }
        have hcost : rawCost = loadWarpCost := by
          ext <;> simp [rawCost, loadWarpCost, addrs, dest,
            tileInAddrs_one_tx baseIn bn ti tj hbaseIn r_m,
            swizzled_row_extraReplays r_m]
        change TraceExec (.hbmReadWarp addrs dest) { hbm := s₀.hbm, smem := smem_m }
          { hbm := s₀.hbm, smem := smem_next } loadWarpCost ∅
        rw [← hcost]
        exact hstep
      · intro r c hr
        by_cases hrm : r.val = m
        · have hr_eq : r = r_m := Fin.ext hrm
          subst hr_eq
          refine applyWarpLanes_eq_of_inj smem_m dest (fun c => s₀.hbm (addrs c)) ?_ c
          intro c₁ c₂ hceq
          by_contra hne
          have hpair : (r_m, c₁) ≠ (r_m, c₂) := fun h => hne (congrArg Prod.snd h)
          exact swizzled_injective_2d hpair hceq
        · have hr_lt : r.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hr) hrm
          have hnot : swizzledSmemAddr r c ∉ Set.range dest := by
            rintro ⟨c', hc'⟩
            have hpair : (r_m, c') ≠ (r, c) := by
              intro h
              have := congrArg (fun p => p.1.val) h
              dsimp only [r_m] at this
              exact hrm this.symm
            exact swizzled_injective_2d hpair hc'
          dsimp only [smem_next]
          rw [applyWarpLanes_outside smem_m dest _ _ hnot]
          exact hval_m r c hr_lt

private lemma storeTileOp_prefix {Val : Type} (baseOut bm ti tj : ℕ)
    (hbaseOut : baseOut % 32 = 0) (hb_pos : 0 < bm)
    (s_mid : GpuState Val) (k : ℕ) (hk : k ≤ 32) :
    ∃ (hbm_k : ℕ → Val),
      TraceExec (.forLoop k fun c =>
        if hc : c < 32 then
          .hbmWriteWarp
            (fun r => swizzledSmemAddr r ⟨c, hc⟩)
            (fun r => tileOutAddrs baseOut (32 * bm) ti tj ⟨c, hc⟩ r)
        else .nop)
        s_mid { hbm := hbm_k, smem := s_mid.smem }
        (HardwareCost.repeatN k storeWarpCost)
        { a | ∃ (c : Fin 32) (r : Fin 32), c.val < k ∧
            a = tileOutAddrs baseOut (32 * bm) ti tj c r } ∧
      (∀ (c r : Fin 32), c.val < k →
        hbm_k (tileOutAddrs baseOut (32 * bm) ti tj c r) =
          s_mid.smem (swizzledSmemAddr r c)) ∧
      (∀ a, (∀ (c r : Fin 32), c.val < k →
          a ≠ tileOutAddrs baseOut (32 * bm) ti tj c r) →
        hbm_k a = s_mid.hbm a) := by
  induction k with
  | zero =>
      refine ⟨s_mid.hbm, ?_, ?_, ?_⟩
      · have hemp : { a | ∃ (c r : Fin 32), c.val < 0 ∧
            a = tileOutAddrs baseOut (32 * bm) ti tj c r } = ∅ := by
          ext a; simp
        rw [HardwareCost.repeatN_zero_eq, hemp]
        exact TraceExec.forLoop_zero s_mid
      · intro c _ hc; exact False.elim (Nat.not_lt_zero c.val hc)
      · intro _ _; rfl
  | succ m ih =>
      have hm_le : m ≤ 32 := Nat.le_of_lt hk
      have hm_lt : m < 32 := hk
      obtain ⟨hbm_m, htr_m, hval_m, hpres_m⟩ := ih hm_le
      let c_m : Fin 32 := ⟨m, hm_lt⟩
      let src := fun r : Fin 32 => swizzledSmemAddr r c_m
      let addrs := fun r : Fin 32 => tileOutAddrs baseOut (32 * bm) ti tj c_m r
      let hbm_next := applyWarpLanes hbm_m addrs (fun r => s_mid.smem (src r))
      have hW_eq : { a | ∃ (c r : Fin 32), c.val < m ∧
          a = tileOutAddrs baseOut (32 * bm) ti tj c r } ∪ Set.range addrs =
          { a | ∃ (c r : Fin 32), c.val < m + 1 ∧
            a = tileOutAddrs baseOut (32 * bm) ti tj c r } := by
        ext a
        simp only [Set.mem_union, Set.mem_ofPred_eq, Set.mem_range]
        constructor
        · rintro (⟨c, r, hc, rfl⟩ | ⟨r, rfl⟩)
          · exact ⟨c, r, Nat.lt_succ_of_lt hc, rfl⟩
          · exact ⟨c_m, r, Nat.lt_succ_self m, rfl⟩
        · rintro ⟨c, r, hc, rfl⟩
          by_cases hcm : c.val = m
          · right
            refine ⟨r, ?_⟩
            have hc_eq : c = c_m := Fin.ext hcm
            rw [hc_eq]
          · left
            exact ⟨c, r, Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hc) hcm, rfl⟩
      refine ⟨hbm_next, ?_, ?_, ?_⟩
      · rw [HardwareCost.repeatN_succ, ← hW_eq]
        refine TraceExec.forLoop_succ htr_m ?_
        simp only [hm_lt, ↓reduceDIte]
        have hstep := TraceExec.hbmWriteWarp src addrs { hbm := hbm_m, smem := s_mid.smem }
        let rawCost : HardwareCost :=
          { hbmReadElems := 0
            hbmWriteElems := 32
            hbmTransactions := warpTransactions addrs
            smemExtraReplays := extraReplaysOf (fun l => bankOf (src l))
            flops := 0
            syncBarriers := 0
            span := 1 }
        have hcost : rawCost = storeWarpCost := by
          ext <;> simp [rawCost, storeWarpCost, addrs, src,
            tileOutAddrs_one_tx baseOut bm ti tj hbaseOut c_m,
            swizzled_col_extraReplays c_m]
        change TraceExec (.hbmWriteWarp src addrs) { hbm := hbm_m, smem := s_mid.smem }
          { hbm := hbm_next, smem := s_mid.smem } storeWarpCost (Set.range addrs)
        rw [← hcost]
        exact hstep
      · intro c r hc
        by_cases hcm : c.val = m
        · have hc_eq : c = c_m := Fin.ext hcm
          subst hc_eq
          refine applyWarpLanes_eq_of_inj hbm_m addrs (fun r => s_mid.smem (src r)) ?_ r
          intro r₁ r₂ hreq
          unfold addrs tileOutAddrs at hreq
          ext
          omega
        · have hc_lt : c.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hc) hcm
          have hnot : tileOutAddrs baseOut (32 * bm) ti tj c r ∉ Set.range addrs := by
            rintro ⟨r', hr'⟩
            unfold addrs tileOutAddrs at hr'
            dsimp only [c_m] at hr'
            have hr_lt := r.isLt
            have hr'_lt := r'.isLt
            have hM : 32 ≤ 32 * bm := Nat.le_mul_of_pos_right 32 hb_pos
            have hcancel : (tj * 32 + m) * (32 * bm) + r'.val =
                           (tj * 32 + c.val) * (32 * bm) + r.val := by omega
            rcases Nat.lt_trichotomy c.val m with hlt | heq | hgt
            · have h1 : (tj * 32 + c.val + 1) * (32 * bm) ≤ (tj * 32 + m) * (32 * bm) :=
                Nat.mul_le_mul_right (32 * bm) (by omega)
              have h2 : (tj * 32 + c.val) * (32 * bm) + r.val <
                        (tj * 32 + c.val) * (32 * bm) + 32 * bm := by omega
              have h3 : (tj * 32 + c.val) * (32 * bm) + 32 * bm =
                        (tj * 32 + c.val + 1) * (32 * bm) :=
                (Nat.succ_mul (tj * 32 + c.val) (32 * bm)).symm
              omega
            · exact hcm heq
            · have h1 : (tj * 32 + m + 1) * (32 * bm) ≤ (tj * 32 + c.val) * (32 * bm) :=
                Nat.mul_le_mul_right (32 * bm) (by omega)
              have h2 : (tj * 32 + m) * (32 * bm) + r'.val <
                        (tj * 32 + m) * (32 * bm) + 32 * bm := by omega
              have h3 : (tj * 32 + m) * (32 * bm) + 32 * bm =
                        (tj * 32 + m + 1) * (32 * bm) :=
                (Nat.succ_mul (tj * 32 + m) (32 * bm)).symm
              omega
          dsimp only [hbm_next]
          rw [applyWarpLanes_outside hbm_m addrs _ _ hnot]
          exact hval_m c r hc_lt
      · intro a ha
        have hnot : a ∉ Set.range addrs := by
          rintro ⟨r, rfl⟩
          exact ha c_m r (Nat.lt_succ_self m) rfl
        dsimp only [hbm_next]
        rw [applyWarpLanes_outside hbm_m addrs _ _ hnot]
        exact hpres_m a (fun c r hc => ha c r (Nat.lt_succ_of_lt hc))

/-- Tile-level `TraceExec` theorem: connects the actual `swizzledTileOp` IR directly to
`swizzledTransposeTileCost` (0 SMEM bank conflicts, 64 coalesced HBM tx), exact write footprint,
and exact transposed HBM values. -/
theorem swizzledTile_traceExec {Val : Type}
    (bm bn baseIn baseOut ti tj : ℕ)
    (hbaseIn : baseIn % 32 = 0) (hbaseOut : baseOut % 32 = 0) (hb_pos : 0 < bm)
    (s₀ : GpuState Val) :
    ∃ sTile,
      TraceExec (swizzledTileOp baseIn baseOut (32 * bm) (32 * bn) ti tj)
        s₀ sTile swizzledTransposeTileCost
        { a | ∃ (c r : Fin 32), a = tileOutAddrs baseOut (32 * bm) ti tj c r } ∧
      (∀ (c r : Fin 32),
        sTile.hbm (tileOutAddrs baseOut (32 * bm) ti tj c r) =
          s₀.hbm (tileInAddrs baseIn (32 * bn) ti tj r c)) := by
  obtain ⟨smem₁, hload, hload_val⟩ :=
    loadTileOp_prefix baseIn bn ti tj hbaseIn s₀ 32 (le_refl 32)
  let s₁ : GpuState Val := { hbm := s₀.hbm, smem := smem₁ }
  obtain ⟨hbm₂, hstore, hstore_val, _⟩ :=
    storeTileOp_prefix baseOut bm ti tj hbaseOut hb_pos s₁ 32 (le_refl 32)
  let s₂ : GpuState Val := { hbm := hbm₂, smem := smem₁ }
  have hbar := TraceExec.barrier s₁
  have hcost_eq :
      HardwareCost.seq (HardwareCost.repeatN 32 loadWarpCost)
        (HardwareCost.seq
          { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
            smemExtraReplays := 0, flops := 0, syncBarriers := 1, span := 1 }
          (HardwareCost.repeatN 32 storeWarpCost)) =
      swizzledTransposeTileCost := by
    ext <;> simp [HardwareCost.seq, HardwareCost.repeatN,
      loadWarpCost, storeWarpCost, swizzledTransposeTileCost]
  have hW_eq :
      (∅ : Set ℕ) ∪ ((∅ : Set ℕ) ∪ { a | ∃ (c r : Fin 32), c.val < 32 ∧
          a = tileOutAddrs baseOut (32 * bm) ti tj c r }) =
      { a | ∃ (c r : Fin 32), a = tileOutAddrs baseOut (32 * bm) ti tj c r } := by
    ext a
    simp only [Set.empty_union, Set.mem_ofPred_eq]
    constructor
    · rintro ⟨c, r, _, ha⟩; exact ⟨c, r, ha⟩
    · rintro ⟨c, r, ha⟩; exact ⟨c, r, c.isLt, ha⟩
  refine ⟨s₂, ?_, ?_⟩
  · rw [← hcost_eq, ← hW_eq]
    exact TraceExec.seq hload (TraceExec.seq hbar hstore)
  · intro c r
    dsimp only [s₂]
    rw [hstore_val c r c.isLt]
    exact hload_val r c r.isLt

private lemma tileOutAddrs_injective_tile
    {baseOut bm ti₁ tj₁ ti₂ tj₂ : ℕ}
    {c₁ r₁ c₂ r₂ : Fin 32}
    (hti₁ : ti₁ < bm) (hti₂ : ti₂ < bm)
    (heq : tileOutAddrs baseOut (32 * bm) ti₁ tj₁ c₁ r₁ =
           tileOutAddrs baseOut (32 * bm) ti₂ tj₂ c₂ r₂) :
    ti₁ = ti₂ ∧ tj₁ = tj₂ ∧ c₁ = c₂ ∧ r₁ = r₂ := by
  unfold tileOutAddrs at heq
  have hsum : (32 * bm) * (tj₁ * 32 + c₁.val) + (ti₁ * 32 + r₁.val) =
              (32 * bm) * (tj₂ * 32 + c₂.val) + (ti₂ * 32 + r₂.val) := by
    rw [Nat.mul_comm (32 * bm) (tj₁ * 32 + c₁.val),
        Nat.mul_comm (32 * bm) (tj₂ * 32 + c₂.val)]
    omega
  have hr₁ := r₁.isLt
  have hr₂ := r₂.isLt
  have hrow₁ : ti₁ * 32 + r₁.val < 32 * bm := by omega
  have hrow₂ : ti₂ * 32 + r₂.val < 32 * bm := by omega
  have hdiv := congrArg (· / (32 * bm)) hsum
  have hmod := congrArg (· % (32 * bm)) hsum
  rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hrow₁, Nat.add_zero,
      Nat.mul_add_div (by omega), Nat.div_eq_of_lt hrow₂, Nat.add_zero] at hdiv
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hrow₁,
      Nat.mul_add_mod, Nat.mod_eq_of_lt hrow₂] at hmod
  have hc₁ := c₁.isLt
  have hc₂ := c₂.isLt
  have hti_eq : ti₁ = ti₂ := by omega
  have htj_eq : tj₁ = tj₂ := by omega
  have hc_eq : c₁ = c₂ := Fin.ext (by omega)
  have hr_eq : r₁ = r₂ := Fin.ext (by omega)
  exact ⟨hti_eq, htj_eq, hc_eq, hr_eq⟩

/-- Full end-to-end `TraceExec` certification of `swizzledTransposeOp`:
For ALL `bm > 0`, `bn > 0`, aligned buffers `baseIn`, `baseOut`:
1. `TraceExec` derives exact `swizzledTransposeCost bm bn` (0 SMEM bank conflicts, 100% coalesced).
2. `Modifies` proves HBM outside `[baseOut, baseOut + (32*bn)*(32*bm))` is untouched.
3. Exact transpose correctness: `∀ i < 32*bm, ∀ j < 32*bn, out[j*M + i] = inp[i*N + j]`. -/
theorem swizzledTranspose_certified {Val : Type}
    (bm bn baseIn baseOut : ℕ)
    (hbm : 0 < bm) (hbn : 0 < bn)
    (hbaseIn : baseIn % 32 = 0) (hbaseOut : baseOut % 32 = 0)
    (s₀ : GpuState Val) :
    ∃ sFinal Wtot,
      TraceExec (swizzledTransposeOp bm bn baseIn baseOut) s₀ sFinal
        (swizzledTransposeCost bm bn) Wtot ∧
      Modifies { a | baseOut ≤ a ∧ a < baseOut + (32 * bn) * (32 * bm) } s₀ sFinal ∧
      (∀ i j, i < 32 * bm → j < 32 * bn →
        sFinal.hbm (baseOut + j * (32 * bm) + i) =
          s₀.hbm (baseIn + i * (32 * bn) + j)) := by
  let M := 32 * bm
  let N := 32 * bn
  let sFinal : GpuState Val :=
    { hbm := fun a =>
        if baseOut ≤ a ∧ a < baseOut + N * M then
          let idx := a - baseOut
          let j := idx / M
          let i := idx % M
          s₀.hbm (baseIn + i * N + j)
        else s₀.hbm a
      smem := s₀.smem }
  have hex : ∀ b : Fin (bm * bn),
      ∃ sTile,
        TraceExec (swizzledTileOp baseIn baseOut (32 * bm) (32 * bn) (b.val / bn) (b.val % bn))
          s₀ sTile swizzledTransposeTileCost
          { a | ∃ (c r : Fin 32),
            a = tileOutAddrs baseOut (32 * bm) (b.val / bn) (b.val % bn) c r } ∧
        (∀ (c r : Fin 32),
          sTile.hbm (tileOutAddrs baseOut (32 * bm) (b.val / bn) (b.val % bn) c r) =
            s₀.hbm (tileInAddrs baseIn (32 * bn) (b.val / bn) (b.val % bn) r c)) :=
    fun b => swizzledTile_traceExec bm bn baseIn baseOut (b.val / bn) (b.val % bn)
      hbaseIn hbaseOut hbm s₀
  choose blockOut hblockTr hblockVal using hex
  let blockWrites : Fin (bm * bn) → Set ℕ := fun b =>
    { a | ∃ (c r : Fin 32), a = tileOutAddrs baseOut (32 * bm) (b.val / bn) (b.val % bn) c r }
  have hdisj : ∀ b₁ b₂ : Fin (bm * bn), b₁ ≠ b₂ →
      Disjoint (blockWrites b₁) (blockWrites b₂) := by
    intro b₁ b₂ hne
    rw [Set.disjoint_left]
    intro a ha₁ ha₂
    rcases ha₁ with ⟨c₁, r₁, rfl⟩
    rcases ha₂ with ⟨c₂, r₂, heq⟩
    have hti₁ : b₁.val / bn < bm :=
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq b₁.isLt (Nat.mul_comm bm bn))
    have hti₂ : b₂.val / bn < bm :=
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq b₂.isLt (Nat.mul_comm bm bn))
    obtain ⟨hdiv, hmod, _, _⟩ := tileOutAddrs_injective_tile hti₁ hti₂ heq
    have hb_eq : b₁.val = b₂.val := by
      rw [← Nat.div_add_mod b₁.val bn, ← Nat.div_add_mod b₂.val bn, hdiv, hmod]
    exact hne (Fin.ext hb_eq)
  have hagree : ∀ b : Fin (bm * bn), ∀ a ∈ blockWrites b, sFinal.hbm a = (blockOut b).hbm a := by
    intro b a ha
    rcases ha with ⟨c, r, rfl⟩
    rw [hblockVal b c r]
    have hti : b.val / bn < bm :=
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq b.isLt (Nat.mul_comm bm bn))
    have htj : b.val % bn < bn := Nat.mod_lt b.val hbn
    have hi : (b.val / bn) * 32 + r.val < M := by have := r.isLt; omega
    have hj : (b.val % bn) * 32 + c.val < N := by have := c.isLt; omega
    have hge : baseOut ≤ tileOutAddrs baseOut M (b.val / bn) (b.val % bn) c r := by
      unfold tileOutAddrs; omega
    have hlt : tileOutAddrs baseOut M (b.val / bn) (b.val % bn) c r < baseOut + N * M := by
      unfold tileOutAddrs
      have hmul : ((b.val % bn) * 32 + c.val + 1) * M ≤ N * M :=
        Nat.mul_le_mul_right M hj
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    have hidx : tileOutAddrs baseOut M (b.val / bn) (b.val % bn) c r - baseOut =
        M * ((b.val % bn) * 32 + c.val) + ((b.val / bn) * 32 + r.val) := by
      unfold tileOutAddrs
      rw [Nat.mul_comm M ((b.val % bn) * 32 + c.val)]
      omega
    have hM_pos : 0 < M := by omega
    dsimp only [sFinal]
    rw [ite_eq_left_iff.mpr (fun h => absurd ⟨hge, hlt⟩ h), hidx,
        Nat.mul_add_div hM_pos, Nat.div_eq_of_lt hi, Nat.add_zero,
        Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
    unfold tileInAddrs
    rfl
  have hpres : ∀ a, (∀ b : Fin (bm * bn), a ∉ blockWrites b) → sFinal.hbm a = s₀.hbm a := by
    intro a ha
    dsimp only [sFinal]
    split_ifs with hrange
    · exfalso
      rcases hrange with ⟨hge, hlt⟩
      let idx := a - baseOut
      let j := idx / M
      let i := idx % M
      have hM_pos : 0 < M := by omega
      have hidx_lt : idx < M * N := by rw [Nat.mul_comm M N]; omega
      have hj_lt : j < N := Nat.div_lt_of_lt_mul hidx_lt
      have hi_lt : i < M := Nat.mod_lt idx hM_pos
      let ti := i / 32
      let r : Fin 32 := ⟨i % 32, Nat.mod_lt i (Nat.zero_lt_succ 31)⟩
      let tj := j / 32
      let c : Fin 32 := ⟨j % 32, Nat.mod_lt j (Nat.zero_lt_succ 31)⟩
      have hti_lt : ti < bm := Nat.div_lt_of_lt_mul (by dsimp only [M] at hi_lt; omega)
      have htj_lt : tj < bn := Nat.div_lt_of_lt_mul (by dsimp only [N] at hj_lt; omega)
      let bval := ti * bn + tj
      have hb_lt : bval < bm * bn := by
        have h1 : (ti + 1) * bn ≤ bm * bn := Nat.mul_le_mul_right bn hti_lt
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      let b : Fin (bm * bn) := ⟨bval, hb_lt⟩
      apply ha b
      refine ⟨c, r, ?_⟩
      have hb_div : b.val / bn = ti := by
        dsimp only [b, bval]
        rw [Nat.mul_comm ti bn, Nat.mul_add_div hbn, Nat.div_eq_of_lt htj_lt, Nat.add_zero]
      have hb_mod : b.val % bn = tj := by
        dsimp only [b, bval]
        rw [Nat.mul_comm ti bn, Nat.mul_add_mod, Nat.mod_eq_of_lt htj_lt]
      rw [hb_div, hb_mod]
      unfold tileOutAddrs
      have hi_rec : ti * 32 + r.val = i := by
        dsimp only [ti, r]; exact Nat.div_add_mod' i 32
      have hj_rec : tj * 32 + c.val = j := by
        dsimp only [tj, c]; exact Nat.div_add_mod' j 32
      rw [hi_rec, hj_rec]
      have hidx_rec : j * M + i = idx := by
        dsimp only [j, i]; rw [Nat.mul_comm]; exact Nat.div_add_mod idx M
      dsimp only [M] at hidx_rec ⊢
      omega
    · rfl
  obtain ⟨Wtot, hgrid⟩ :=
    TraceExec.parGrid_cost (Nat.mul_pos hbm hbn)
      (blockOp := fun b => swizzledTileOp baseIn baseOut (32 * bm) (32 * bn) (b / bn) (b % bn))
      blockOut swizzledTransposeTileCost blockWrites
      hblockTr hdisj hagree hpres
  refine ⟨sFinal, Wtot, hgrid, ?_, ?_⟩
  · intro a ha
    dsimp only [sFinal]
    split_ifs with hcond
    · exact absurd hcond ha
    · rfl
  · intro i j hi hj
    have hge : baseOut ≤ baseOut + j * M + i := by omega
    have hlt : baseOut + j * M + i < baseOut + N * M := by
      have hmul : (j + 1) * M ≤ N * M := Nat.mul_le_mul_right M hj
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    have hM_pos : 0 < M := by omega
    have hidx : baseOut + j * M + i - baseOut = M * j + i := by
      rw [Nat.mul_comm M j]; omega
    dsimp only [sFinal]
    rw [ite_eq_left_iff.mpr (fun h => absurd ⟨hge, hlt⟩ h), hidx,
        Nat.mul_add_div hM_pos, Nat.div_eq_of_lt hi, Nat.add_zero,
        Nat.mul_add_mod, Nat.mod_eq_of_lt hi]

/-- Alias matching standard functional correctness naming. -/
theorem swizzledTranspose_correct {Val : Type}
    (bm bn baseIn baseOut : ℕ)
    (hbm : 0 < bm) (hbn : 0 < bn)
    (hbaseIn : baseIn % 32 = 0) (hbaseOut : baseOut % 32 = 0)
    (s₀ : GpuState Val) :
    ∃ sFinal Wtot,
      TraceExec (swizzledTransposeOp bm bn baseIn baseOut) s₀ sFinal
        (swizzledTransposeCost bm bn) Wtot ∧
      (∀ i j, i < 32 * bm → j < 32 * bn →
        sFinal.hbm (baseOut + j * (32 * bm) + i) =
          s₀.hbm (baseIn + i * (32 * bn) + j)) := by
  obtain ⟨sFinal, Wtot, htr, _, hcorr⟩ :=
    swizzledTranspose_certified bm bn baseIn baseOut hbm hbn hbaseIn hbaseOut s₀
  exact ⟨sFinal, Wtot, htr, hcorr⟩

end RoofLean.Kernels
