/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Core.IR
public import RoofLean.Kernels.Transpose
public import RoofLean.Kernels.TiledGemm

/-!
# Unified TraceExec Certification of Tiled GEMM (`KernelOp` → Functional Equiv + HBM/SMEM Cost)

Closes the gap between mathematical `tiledMatmul` and hardware `tiledGemmCost`:
defines an actual two-level `KernelOp Val` program `tiledGemmOp` (with swizzled SMEM tiles for A and B,
accumulator slice in SMEM, barriers, and coalesced epilogue stores) and proves **from one single
`TraceExec` derivation** (`tiledGemmOp_certified`):
1. Exact `matmulSpec` functional equivalence for all `(32*bm) × (32*bn) × (32*bk)`.
2. Exact 32-fold HBM read compression (`cost.hbmReadElems * 32 = (naiveGemmCost ...).hbmReadElems`).
3. Exact `cost.smemExtraReplays = 0` (0 SMEM bank conflicts) and 100% coalesced HBM transactions.
4. Explicit `Modifies` frame safety (inputs `A`, `B` and external HBM untouched; disjoint CTA writes).
-/

@[expose] public section

namespace RoofLean.Kernels

/-! ## Addressing and SMEM Helpers for 32×32×32 Tiled GEMM -/

def gemmTileAddrA (baseA K ti kb : ℕ) (r c : Fin 32) : ℕ :=
  baseA + (ti * 32 + r.val) * K + (kb * 32 + c.val)

def gemmTileAddrB (baseB N kb tj : ℕ) (r c : Fin 32) : ℕ :=
  baseB + (kb * 32 + r.val) * N + (tj * 32 + c.val)

def gemmTileAddrC (baseC N ti tj : ℕ) (r c : Fin 32) : ℕ :=
  baseC + (ti * 32 + r.val) * N + (tj * 32 + c.val)

def gemmSmemB (r c : Fin 32) : ℕ :=
  1024 + swizzledSmemAddr r c

def gemmSmemAcc (r c : Fin 32) : ℕ :=
  2048 + r.val * 32 + c.val

lemma gemmSmemB_lt_2048 (r c : Fin 32) : gemmSmemB r c < 2048 := by
  unfold gemmSmemB
  have h := swizzled_in_bounds r c
  omega

lemma gemmSmemB_ge_1024 (r c : Fin 32) : 1024 ≤ gemmSmemB r c := by
  unfold gemmSmemB; omega

lemma gemmSmemAcc_ge_2048 (r c : Fin 32) : 2048 ≤ gemmSmemAcc r c := by
  unfold gemmSmemAcc; omega

lemma gemmSmemAcc_lt_3072 (r c : Fin 32) : gemmSmemAcc r c < 3072 := by
  unfold gemmSmemAcc
  have hr := r.isLt
  have hc := c.isLt
  omega

lemma gemmSmemB_injective_2d {r₁ c₁ r₂ c₂ : Fin 32} (hne : (r₁, c₁) ≠ (r₂, c₂)) :
    gemmSmemB r₁ c₁ ≠ gemmSmemB r₂ c₂ := by
  unfold gemmSmemB
  intro h
  exact swizzled_injective_2d hne (by omega)

lemma gemmSmemB_row_extraReplays (r : Fin 32) :
    extraReplaysOf (fun c => bankOf (gemmSmemB r c)) = 0 := by
  have hbank : (fun c : Fin 32 => bankOf (gemmSmemB r c)) =
      (fun c : Fin 32 => bankOf (swizzledSmemAddr r c)) := by
    ext c
    unfold bankOf gemmSmemB
    dsimp only
    omega
  rw [hbank]
  exact swizzled_row_extraReplays r

lemma gemmSmemAcc_row_extraReplays (r : Fin 32) :
    extraReplaysOf (fun c => bankOf (gemmSmemAcc r c)) = 0 := by
  apply conflictFree_extraReplays_zero
  intro c₁ c₂ heq
  have hval := congrArg Fin.val heq
  unfold bankOf gemmSmemAcc at hval
  dsimp only at hval
  have hc₁ := c₁.isLt
  have hc₂ := c₂.isLt
  ext
  omega

/-- Zero the 32×32 SMEM accumulator region `[2048 .. 3072)`. -/
def gemmZeroAccSmem {Val : Type} [Zero Val] (smem : ℕ → Val) (a : ℕ) : Val :=
  if 2048 ≤ a ∧ a < 3072 then 0 else smem a

/-- One K-tile MMA accumulation over SMEM tiles `A[0..1024)` and `B[1024..2048)` into `Acc[2048..3072)`. -/
def gemmTileMmaSmem {Val : Type} [CommSemiring Val] (smem : ℕ → Val) (a : ℕ) : Val :=
  if _h : 2048 ≤ a ∧ a < 3072 then
    let idx := a - 2048
    have hr : idx / 32 < 32 := Nat.div_lt_of_lt_mul (by omega)
    let r : Fin 32 := ⟨idx / 32, hr⟩
    let c : Fin 32 := ⟨idx % 32, Nat.mod_lt _ (Nat.zero_lt_succ 31)⟩
    smem a + ∑ kk : Fin 32, smem (swizzledSmemAddr r kk) * smem (gemmSmemB kk c)
  else smem a

lemma gemmTileMmaSmem_acc {Val : Type} [CommSemiring Val] (smem : ℕ → Val) (r c : Fin 32) :
    gemmTileMmaSmem smem (gemmSmemAcc r c) =
      smem (gemmSmemAcc r c) +
        ∑ kk : Fin 32, smem (swizzledSmemAddr r kk) * smem (gemmSmemB kk c) := by
  unfold gemmTileMmaSmem
  have hge : 2048 ≤ gemmSmemAcc r c := gemmSmemAcc_ge_2048 r c
  have hlt : gemmSmemAcc r c < 3072 := gemmSmemAcc_lt_3072 r c
  simp only [hge, hlt, and_self, ↓reduceDIte]
  have hidx : gemmSmemAcc r c - 2048 = 32 * r.val + c.val := by
    unfold gemmSmemAcc; omega
  have hr_eq : (⟨(gemmSmemAcc r c - 2048) / 32,
      Nat.div_lt_of_lt_mul (by rw [hidx]; have := r.isLt; have := c.isLt; omega)⟩ : Fin 32) = r := by
    apply Fin.ext
    dsimp only
    rw [hidx, Nat.mul_add_div (Nat.zero_lt_succ 31), Nat.div_eq_of_lt c.isLt, Nat.add_zero]
  have hc_eq : (⟨(gemmSmemAcc r c - 2048) % 32,
      Nat.mod_lt _ (Nat.zero_lt_succ 31)⟩ : Fin 32) = c := by
    apply Fin.ext
    dsimp only
    rw [hidx, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
  rw [hr_eq, hc_eq]

/-! ## Unified `KernelOp` AST for Tiled GEMM -/

def gemmLoadTileAOp {Val : Type} (baseA K ti kb : ℕ) : KernelOp Val :=
  .forLoop 32 fun r =>
    if hr : r < 32 then
      .hbmReadWarp
        (fun c => gemmTileAddrA baseA K ti kb ⟨r, hr⟩ c)
        (fun c => swizzledSmemAddr ⟨r, hr⟩ c)
    else .nop

def gemmLoadTileBOp {Val : Type} (baseB N kb tj : ℕ) : KernelOp Val :=
  .forLoop 32 fun r =>
    if hr : r < 32 then
      .hbmReadWarp
        (fun c => gemmTileAddrB baseB N kb tj ⟨r, hr⟩ c)
        (fun c => gemmSmemB ⟨r, hr⟩ c)
    else .nop

def gemmKStepOp {Val : Type} [CommSemiring Val]
    (baseA baseB K N ti tj kb : ℕ) : KernelOp Val :=
  .seq (gemmLoadTileAOp baseA K ti kb)
    (.seq (gemmLoadTileBOp baseB N kb tj)
      (.seq .barrier
        (.seq (.computeFlops (2 * 32 * 32 * 32) 32 gemmTileMmaSmem) .barrier)))

def gemmStoreTileCOp {Val : Type} (baseC N ti tj : ℕ) : KernelOp Val :=
  .forLoop 32 fun r =>
    if hr : r < 32 then
      .hbmWriteWarp
        (fun c => gemmSmemAcc ⟨r, hr⟩ c)
        (fun c => gemmTileAddrC baseC N ti tj ⟨r, hr⟩ c)
    else .nop

def tiledGemmTileOp {Val : Type} [CommSemiring Val]
    (baseA baseB baseC N K ti tj bk : ℕ) : KernelOp Val :=
  .seq (.computeFlops 0 1 gemmZeroAccSmem)
    (.seq (.forLoop bk (fun kb => gemmKStepOp baseA baseB K N ti tj kb))
          (gemmStoreTileCOp baseC N ti tj))

def tiledGemmOp {Val : Type} [CommSemiring Val]
    (bm bn bk baseA baseB baseC : ℕ) : KernelOp Val :=
  .parGrid (bm * bn) fun b =>
    tiledGemmTileOp baseA baseB baseC (32 * bn) (32 * bk) (b / bn) (b % bn) bk

/-! ## Exact Hardware Cost Definitions Derived by TraceExec -/

def gemmStepCost : HardwareCost where
  hbmReadElems := 2048
  hbmWriteElems := 0
  hbmTransactions := 64
  smemExtraReplays := 0
  flops := 2 * 32 * 32 * 32
  syncBarriers := 2
  span := 98

def gemmTileExecCost (bk : ℕ) : HardwareCost where
  hbmReadElems := bk * 2048
  hbmWriteElems := 1024
  hbmTransactions := bk * 64 + 32
  smemExtraReplays := 0
  flops := bk * (2 * 32 * 32 * 32)
  syncBarriers := bk * 2
  span := 1 + bk * 98 + 32

def gemmGridExecCost (bm bn bk : ℕ) : HardwareCost :=
  HardwareCost.parN (bm * bn) (gemmTileExecCost bk)

private lemma gemmAddrA_one_tx (baseA bk ti kb : ℕ) (hbase : baseA % 32 = 0) (r : Fin 32) :
    warpTransactions (fun c => gemmTileAddrA baseA (32 * bk) ti kb r c) = 1 := by
  apply coalesced_aligned_one_tx (baseA + (ti * 32 + r.val) * (32 * bk) + kb * 32)
  · have h1 : (ti * 32 + r.val) * (32 * bk) = 32 * ((ti * 32 + r.val) * bk) := by
      rw [Nat.mul_left_comm]
    have hsum : baseA + (ti * 32 + r.val) * (32 * bk) + kb * 32 =
        baseA + 32 * ((ti * 32 + r.val) * bk + kb) := by rw [h1]; omega
    rw [hsum, Nat.add_mod, hbase]; simp
  · intro c; unfold gemmTileAddrA; omega

private lemma gemmAddrB_one_tx (baseB bn kb tj : ℕ) (hbase : baseB % 32 = 0) (r : Fin 32) :
    warpTransactions (fun c => gemmTileAddrB baseB (32 * bn) kb tj r c) = 1 := by
  apply coalesced_aligned_one_tx (baseB + (kb * 32 + r.val) * (32 * bn) + tj * 32)
  · have h1 : (kb * 32 + r.val) * (32 * bn) = 32 * ((kb * 32 + r.val) * bn) := by
      rw [Nat.mul_left_comm]
    have hsum : baseB + (kb * 32 + r.val) * (32 * bn) + tj * 32 =
        baseB + 32 * ((kb * 32 + r.val) * bn + tj) := by rw [h1]; omega
    rw [hsum, Nat.add_mod, hbase]; simp
  · intro c; unfold gemmTileAddrB; omega

private lemma gemmAddrC_one_tx (baseC bn ti tj : ℕ) (hbase : baseC % 32 = 0) (r : Fin 32) :
    warpTransactions (fun c => gemmTileAddrC baseC (32 * bn) ti tj r c) = 1 := by
  apply coalesced_aligned_one_tx (baseC + (ti * 32 + r.val) * (32 * bn) + tj * 32)
  · have h1 : (ti * 32 + r.val) * (32 * bn) = 32 * ((ti * 32 + r.val) * bn) := by
      rw [Nat.mul_left_comm]
    have hsum : baseC + (ti * 32 + r.val) * (32 * bn) + tj * 32 =
        baseC + 32 * ((ti * 32 + r.val) * bn + tj) := by rw [h1]; omega
    rw [hsum, Nat.add_mod, hbase]; simp
  · intro c; unfold gemmTileAddrC; omega

private lemma gemmLoadA_prefix {Val : Type} (baseA bk ti kb : ℕ) (hbaseA : baseA % 32 = 0)
    (s₀ : GpuState Val) (k : ℕ) (hk : k ≤ 32) :
    ∃ smem_k,
      TraceExec (.forLoop k fun r =>
        if hr : r < 32 then
          .hbmReadWarp
            (fun c => gemmTileAddrA baseA (32 * bk) ti kb ⟨r, hr⟩ c)
            (fun c => swizzledSmemAddr ⟨r, hr⟩ c)
        else .nop)
        s₀ { hbm := s₀.hbm, smem := smem_k }
        (HardwareCost.repeatN k loadWarpCost) ∅ ∧
      (∀ (r c : Fin 32), r.val < k →
        smem_k (swizzledSmemAddr r c) = s₀.hbm (gemmTileAddrA baseA (32 * bk) ti kb r c)) ∧
      (∀ a, 1024 ≤ a → smem_k a = s₀.smem a) := by
  induction k with
  | zero =>
      refine ⟨s₀.smem, ?_, ?_, ?_⟩
      · rw [HardwareCost.repeatN_zero_eq]; exact TraceExec.forLoop_zero s₀
      · intro r _ hr; exact False.elim (Nat.not_lt_zero r.val hr)
      · intro _ _; rfl
  | succ m ih =>
      have hm_le : m ≤ 32 := Nat.le_of_lt hk
      have hm_lt : m < 32 := hk
      obtain ⟨smem_m, htr_m, hval_m, hpres_m⟩ := ih hm_le
      let r_m : Fin 32 := ⟨m, hm_lt⟩
      let addrs := fun c : Fin 32 => gemmTileAddrA baseA (32 * bk) ti kb r_m c
      let dest := fun c : Fin 32 => swizzledSmemAddr r_m c
      let smem_next := applyWarpLanes smem_m dest (fun c => s₀.hbm (addrs c))
      refine ⟨smem_next, ?_, ?_, ?_⟩
      · rw [HardwareCost.repeatN_succ, ← Set.union_self (∅ : Set ℕ)]
        refine TraceExec.forLoop_succ htr_m ?_
        simp only [hm_lt, ↓reduceDIte]
        have hstep := TraceExec.hbmReadWarp addrs dest { hbm := s₀.hbm, smem := smem_m }
        let rawCost : HardwareCost :=
          { hbmReadElems := 32, hbmWriteElems := 0,
            hbmTransactions := warpTransactions addrs,
            smemExtraReplays := extraReplaysOf (fun l => bankOf (dest l)),
            flops := 0, syncBarriers := 0, span := 1 }
        have hcost : rawCost = loadWarpCost := by
          ext <;> simp [rawCost, loadWarpCost, addrs, dest,
            gemmAddrA_one_tx baseA bk ti kb hbaseA r_m, swizzled_row_extraReplays r_m]
        change TraceExec (.hbmReadWarp addrs dest) { hbm := s₀.hbm, smem := smem_m }
          { hbm := s₀.hbm, smem := smem_next } loadWarpCost ∅
        rw [← hcost]; exact hstep
      · intro r c hr
        by_cases hrm : r.val = m
        · have hr_eq : r = r_m := Fin.ext hrm
          subst hr_eq
          refine applyWarpLanes_eq_of_inj smem_m dest (fun c => s₀.hbm (addrs c)) ?_ c
          intro c₁ c₂ hceq
          by_contra hne
          exact swizzled_injective_2d (fun h => hne (congrArg Prod.snd h)) hceq
        · have hr_lt : r.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hr) hrm
          have hnot : swizzledSmemAddr r c ∉ Set.range dest := by
            rintro ⟨c', hc'⟩
            exact swizzled_injective_2d (fun h => hrm (congrArg (fun p => p.1.val) h).symm) hc'
          dsimp only [smem_next]
          rw [applyWarpLanes_outside smem_m dest _ _ hnot]
          exact hval_m r c hr_lt
      · intro a ha
        have hnot : a ∉ Set.range dest := by
          rintro ⟨c', hc'⟩
          dsimp only [dest] at hc'
          have := swizzled_in_bounds r_m c'
          omega
        dsimp only [smem_next]
        rw [applyWarpLanes_outside smem_m dest _ _ hnot]
        exact hpres_m a ha

private lemma gemmLoadB_prefix {Val : Type} (baseB bn kb tj : ℕ) (hbaseB : baseB % 32 = 0)
    (s₀ : GpuState Val) (k : ℕ) (hk : k ≤ 32) :
    ∃ smem_k,
      TraceExec (.forLoop k fun r =>
        if hr : r < 32 then
          .hbmReadWarp
            (fun c => gemmTileAddrB baseB (32 * bn) kb tj ⟨r, hr⟩ c)
            (fun c => gemmSmemB ⟨r, hr⟩ c)
        else .nop)
        s₀ { hbm := s₀.hbm, smem := smem_k }
        (HardwareCost.repeatN k loadWarpCost) ∅ ∧
      (∀ (r c : Fin 32), r.val < k →
        smem_k (gemmSmemB r c) = s₀.hbm (gemmTileAddrB baseB (32 * bn) kb tj r c)) ∧
      (∀ a, a < 1024 ∨ 2048 ≤ a → smem_k a = s₀.smem a) := by
  induction k with
  | zero =>
      refine ⟨s₀.smem, ?_, ?_, ?_⟩
      · rw [HardwareCost.repeatN_zero_eq]; exact TraceExec.forLoop_zero s₀
      · intro r _ hr; exact False.elim (Nat.not_lt_zero r.val hr)
      · intro _ _; rfl
  | succ m ih =>
      have hm_le : m ≤ 32 := Nat.le_of_lt hk
      have hm_lt : m < 32 := hk
      obtain ⟨smem_m, htr_m, hval_m, hpres_m⟩ := ih hm_le
      let r_m : Fin 32 := ⟨m, hm_lt⟩
      let addrs := fun c : Fin 32 => gemmTileAddrB baseB (32 * bn) kb tj r_m c
      let dest := fun c : Fin 32 => gemmSmemB r_m c
      let smem_next := applyWarpLanes smem_m dest (fun c => s₀.hbm (addrs c))
      refine ⟨smem_next, ?_, ?_, ?_⟩
      · rw [HardwareCost.repeatN_succ, ← Set.union_self (∅ : Set ℕ)]
        refine TraceExec.forLoop_succ htr_m ?_
        simp only [hm_lt, ↓reduceDIte]
        have hstep := TraceExec.hbmReadWarp addrs dest { hbm := s₀.hbm, smem := smem_m }
        let rawCost : HardwareCost :=
          { hbmReadElems := 32, hbmWriteElems := 0,
            hbmTransactions := warpTransactions addrs,
            smemExtraReplays := extraReplaysOf (fun l => bankOf (dest l)),
            flops := 0, syncBarriers := 0, span := 1 }
        have hcost : rawCost = loadWarpCost := by
          ext <;> simp [rawCost, loadWarpCost, addrs, dest,
            gemmAddrB_one_tx baseB bn kb tj hbaseB r_m, gemmSmemB_row_extraReplays r_m]
        change TraceExec (.hbmReadWarp addrs dest) { hbm := s₀.hbm, smem := smem_m }
          { hbm := s₀.hbm, smem := smem_next } loadWarpCost ∅
        rw [← hcost]; exact hstep
      · intro r c hr
        by_cases hrm : r.val = m
        · have hr_eq : r = r_m := Fin.ext hrm
          subst hr_eq
          refine applyWarpLanes_eq_of_inj smem_m dest (fun c => s₀.hbm (addrs c)) ?_ c
          intro c₁ c₂ hceq
          by_contra hne
          exact gemmSmemB_injective_2d (fun h => hne (congrArg Prod.snd h)) hceq
        · have hr_lt : r.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hr) hrm
          have hnot : gemmSmemB r c ∉ Set.range dest := by
            rintro ⟨c', hc'⟩
            exact gemmSmemB_injective_2d (fun h => hrm (congrArg (fun p => p.1.val) h).symm) hc'
          dsimp only [smem_next]
          rw [applyWarpLanes_outside smem_m dest _ _ hnot]
          exact hval_m r c hr_lt
      · intro a ha
        have hnot : a ∉ Set.range dest := by
          rintro ⟨c', hc'⟩
          dsimp only [dest] at hc'
          have hge := gemmSmemB_ge_1024 r_m c'
          have hlt := gemmSmemB_lt_2048 r_m c'
          omega
        dsimp only [smem_next]
        rw [applyWarpLanes_outside smem_m dest _ _ hnot]
        exact hpres_m a ha

private lemma gemmKLoop_prefix {Val : Type} [CommSemiring Val]
    (_bm bn bk baseA baseB ti tj : ℕ)
    (hbaseA : baseA % 32 = 0) (hbaseB : baseB % 32 = 0)
    (sInit : GpuState Val)
    (hzero : ∀ r c : Fin 32, sInit.smem (gemmSmemAcc r c) = 0)
    (t : ℕ) :
    ∃ smem_t,
      TraceExec (.forLoop t fun kb => gemmKStepOp baseA baseB (32 * bk) (32 * bn) ti tj kb)
        sInit { hbm := sInit.hbm, smem := smem_t }
        (HardwareCost.repeatN t gemmStepCost) ∅ ∧
      (∀ r c : Fin 32,
        smem_t (gemmSmemAcc r c) =
          ∑ kb : Fin t, ∑ kk : Fin 32,
            sInit.hbm (gemmTileAddrA baseA (32 * bk) ti kb.val r kk) *
            sInit.hbm (gemmTileAddrB baseB (32 * bn) kb.val tj kk c)) := by
  induction t with
  | zero =>
      refine ⟨sInit.smem, ?_, ?_⟩
      · rw [HardwareCost.repeatN_zero_eq]; exact TraceExec.forLoop_zero sInit
      · intro r c; simp [hzero r c]
  | succ m ih =>
      obtain ⟨smem_m, htr_m, hacc_m⟩ := ih
      let s_m : GpuState Val := { hbm := sInit.hbm, smem := smem_m }
      obtain ⟨smem_a, hloadA, hvalA, hpresA⟩ :=
        gemmLoadA_prefix baseA bk ti m hbaseA s_m 32 (le_refl 32)
      let s_a : GpuState Val := { hbm := sInit.hbm, smem := smem_a }
      obtain ⟨smem_b, hloadB, hvalB, hpresB⟩ :=
        gemmLoadB_prefix baseB bn m tj hbaseB s_a 32 (le_refl 32)
      let s_b : GpuState Val := { hbm := sInit.hbm, smem := smem_b }
      have hbar1 := TraceExec.barrier s_b
      have hcomp := TraceExec.computeFlops (2 * 32 * 32 * 32) 32 (gemmTileMmaSmem (Val := Val)) s_b
      let s_c : GpuState Val := { hbm := sInit.hbm, smem := gemmTileMmaSmem smem_b }
      have hbar2 := TraceExec.barrier s_c
      have hcost_step :
          HardwareCost.seq (HardwareCost.repeatN 32 loadWarpCost)
            (HardwareCost.seq (HardwareCost.repeatN 32 loadWarpCost)
              (HardwareCost.seq
                { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
                  smemExtraReplays := 0, flops := 0, syncBarriers := 1, span := 1 }
                (HardwareCost.seq
                  { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
                    smemExtraReplays := 0, flops := 2 * 32 * 32 * 32, syncBarriers := 0, span := 32 }
                  { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
                    smemExtraReplays := 0, flops := 0, syncBarriers := 1, span := 1 }))) =
          gemmStepCost := by
        ext <;> simp [HardwareCost.seq, HardwareCost.repeatN, loadWarpCost, gemmStepCost]
      have hstep :
          TraceExec (gemmKStepOp baseA baseB (32 * bk) (32 * bn) ti tj m)
            s_m s_c gemmStepCost ∅ := by
        unfold gemmKStepOp
        rw [← hcost_step, ← Set.union_self (∅ : Set ℕ)]
        refine TraceExec.seq hloadA ?_
        rw [← Set.union_self (∅ : Set ℕ)]
        refine TraceExec.seq hloadB ?_
        rw [← Set.union_self (∅ : Set ℕ)]
        refine TraceExec.seq hbar1 ?_
        rw [← Set.union_self (∅ : Set ℕ)]
        exact TraceExec.seq hcomp hbar2
      refine ⟨gemmTileMmaSmem smem_b, ?_, ?_⟩
      · rw [HardwareCost.repeatN_succ, ← Set.union_self (∅ : Set ℕ)]
        exact TraceExec.forLoop_succ htr_m hstep
      · intro r c
        rw [gemmTileMmaSmem_acc]
        have hacc_b : smem_b (gemmSmemAcc r c) = smem_m (gemmSmemAcc r c) := by
          have h2048 := gemmSmemAcc_ge_2048 r c
          rw [hpresB _ (Or.inr h2048)]
          exact hpresA _ (by omega)
        have hA_preserved : ∀ kk : Fin 32,
            smem_b (swizzledSmemAddr r kk) =
              sInit.hbm (gemmTileAddrA baseA (32 * bk) ti m r kk) := by
          intro kk
          rw [hpresB _ (Or.inl (swizzled_in_bounds r kk))]
          exact hvalA r kk r.isLt
        have hB_loaded : ∀ kk : Fin 32,
            smem_b (gemmSmemB kk c) =
              sInit.hbm (gemmTileAddrB baseB (32 * bn) m tj kk c) := by
          intro kk
          exact hvalB kk c kk.isLt
        rw [hacc_b, hacc_m r c]
        have hsum_eq :
            ∑ kk : Fin 32, smem_b (swizzledSmemAddr r kk) * smem_b (gemmSmemB kk c) =
              ∑ kk : Fin 32,
                sInit.hbm (gemmTileAddrA baseA (32 * bk) ti m r kk) *
                sInit.hbm (gemmTileAddrB baseB (32 * bn) m tj kk c) := by
          refine Finset.sum_congr rfl fun kk _ => ?_
          rw [hA_preserved kk, hB_loaded kk]
        rw [hsum_eq]
        symm
        rw [Fin.sum_univ_castSucc]
        rfl

private lemma gemmStoreC_prefix {Val : Type} (baseC bn ti tj : ℕ)
    (hbaseC : baseC % 32 = 0) (hb_pos : 0 < bn)
    (s_mid : GpuState Val) (k : ℕ) (hk : k ≤ 32) :
    ∃ hbm_k,
      TraceExec (.forLoop k fun r =>
        if hr : r < 32 then
          .hbmWriteWarp
            (fun c => gemmSmemAcc ⟨r, hr⟩ c)
            (fun c => gemmTileAddrC baseC (32 * bn) ti tj ⟨r, hr⟩ c)
        else .nop)
        s_mid { hbm := hbm_k, smem := s_mid.smem }
        (HardwareCost.repeatN k storeWarpCost)
        { a | ∃ (r c : Fin 32), r.val < k ∧ a = gemmTileAddrC baseC (32 * bn) ti tj r c } ∧
      (∀ (r c : Fin 32), r.val < k →
        hbm_k (gemmTileAddrC baseC (32 * bn) ti tj r c) = s_mid.smem (gemmSmemAcc r c)) := by
  induction k with
  | zero =>
      refine ⟨s_mid.hbm, ?_, ?_⟩
      · have hemp : { a | ∃ (r c : Fin 32), r.val < 0 ∧
            a = gemmTileAddrC baseC (32 * bn) ti tj r c } = ∅ := by ext a; simp
        rw [HardwareCost.repeatN_zero_eq, hemp]
        exact TraceExec.forLoop_zero s_mid
      · intro r _ hr; exact False.elim (Nat.not_lt_zero r.val hr)
  | succ m ih =>
      have hm_le : m ≤ 32 := Nat.le_of_lt hk
      have hm_lt : m < 32 := hk
      obtain ⟨hbm_m, htr_m, hval_m⟩ := ih hm_le
      let r_m : Fin 32 := ⟨m, hm_lt⟩
      let src := fun c : Fin 32 => gemmSmemAcc r_m c
      let addrs := fun c : Fin 32 => gemmTileAddrC baseC (32 * bn) ti tj r_m c
      let hbm_next := applyWarpLanes hbm_m addrs (fun c => s_mid.smem (src c))
      have hW_eq : { a | ∃ (r c : Fin 32), r.val < m ∧
          a = gemmTileAddrC baseC (32 * bn) ti tj r c } ∪ Set.range addrs =
          { a | ∃ (r c : Fin 32), r.val < m + 1 ∧
            a = gemmTileAddrC baseC (32 * bn) ti tj r c } := by
        ext a
        simp only [Set.mem_union, Set.mem_ofPred_eq, Set.mem_range]
        constructor
        · rintro (⟨r, c, hr, rfl⟩ | ⟨c, rfl⟩)
          · exact ⟨r, c, Nat.lt_succ_of_lt hr, rfl⟩
          · exact ⟨r_m, c, Nat.lt_succ_self m, rfl⟩
        · rintro ⟨r, c, hr, rfl⟩
          by_cases hrm : r.val = m
          · right; refine ⟨c, ?_⟩; have : r = r_m := Fin.ext hrm; rw [this]
          · left; exact ⟨r, c, Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hr) hrm, rfl⟩
      refine ⟨hbm_next, ?_, ?_⟩
      · rw [HardwareCost.repeatN_succ, ← hW_eq]
        refine TraceExec.forLoop_succ htr_m ?_
        simp only [hm_lt, ↓reduceDIte]
        have hstep := TraceExec.hbmWriteWarp src addrs { hbm := hbm_m, smem := s_mid.smem }
        let rawCost : HardwareCost :=
          { hbmReadElems := 0, hbmWriteElems := 32,
            hbmTransactions := warpTransactions addrs,
            smemExtraReplays := extraReplaysOf (fun l => bankOf (src l)),
            flops := 0, syncBarriers := 0, span := 1 }
        have hcost : rawCost = storeWarpCost := by
          ext <;> simp [rawCost, storeWarpCost, addrs, src,
            gemmAddrC_one_tx baseC bn ti tj hbaseC r_m, gemmSmemAcc_row_extraReplays r_m]
        change TraceExec (.hbmWriteWarp src addrs) { hbm := hbm_m, smem := s_mid.smem }
          { hbm := hbm_next, smem := s_mid.smem } storeWarpCost (Set.range addrs)
        rw [← hcost]; exact hstep
      · intro r c hr
        by_cases hrm : r.val = m
        · have hr_eq : r = r_m := Fin.ext hrm
          subst hr_eq
          refine applyWarpLanes_eq_of_inj hbm_m addrs (fun c => s_mid.smem (src c)) ?_ c
          intro c₁ c₂ hceq
          unfold addrs gemmTileAddrC at hceq
          ext; omega
        · have hr_lt : r.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hr) hrm
          have hnot : gemmTileAddrC baseC (32 * bn) ti tj r c ∉ Set.range addrs := by
            rintro ⟨c', hc'⟩
            unfold addrs gemmTileAddrC at hc'
            dsimp only [r_m] at hc'
            have hc_lt := c.isLt
            have hc'_lt := c'.isLt
            have hN : 32 ≤ 32 * bn := Nat.le_mul_of_pos_right 32 hb_pos
            have hcancel : (ti * 32 + m) * (32 * bn) + c'.val =
                (ti * 32 + r.val) * (32 * bn) + c.val := by omega
            rcases Nat.lt_trichotomy r.val m with hlt | heq | hgt
            · have h1 : (ti * 32 + r.val + 1) * (32 * bn) ≤ (ti * 32 + m) * (32 * bn) :=
                Nat.mul_le_mul_right (32 * bn) (by omega)
              have h2 : (ti * 32 + r.val) * (32 * bn) + c.val <
                  (ti * 32 + r.val) * (32 * bn) + 32 * bn := by omega
              have h3 : (ti * 32 + r.val) * (32 * bn) + 32 * bn =
                  (ti * 32 + r.val + 1) * (32 * bn) :=
                (Nat.succ_mul (ti * 32 + r.val) (32 * bn)).symm
              omega
            · exact hrm heq
            · have h1 : (ti * 32 + m + 1) * (32 * bn) ≤ (ti * 32 + r.val) * (32 * bn) :=
                Nat.mul_le_mul_right (32 * bn) (by omega)
              have h2 : (ti * 32 + m) * (32 * bn) + c'.val <
                  (ti * 32 + m) * (32 * bn) + 32 * bn := by omega
              have h3 : (ti * 32 + m) * (32 * bn) + 32 * bn =
                  (ti * 32 + m + 1) * (32 * bn) :=
                (Nat.succ_mul (ti * 32 + m) (32 * bn)).symm
              omega
          dsimp only [hbm_next]
          rw [applyWarpLanes_outside hbm_m addrs _ _ hnot]
          exact hval_m r c hr_lt

private lemma gemmTile_traceExec {Val : Type} [CommSemiring Val]
    (bm bn bk baseA baseB baseC ti tj : ℕ)
    (hbaseA : baseA % 32 = 0) (hbaseB : baseB % 32 = 0) (hbaseC : baseC % 32 = 0)
    (hbn_pos : 0 < bn) (s₀ : GpuState Val) :
    ∃ sTile,
      TraceExec (tiledGemmTileOp baseA baseB baseC (32 * bn) (32 * bk) ti tj bk)
        s₀ sTile (gemmTileExecCost bk)
        { a | ∃ (r c : Fin 32), a = gemmTileAddrC baseC (32 * bn) ti tj r c } ∧
      (∀ (r c : Fin 32),
        sTile.hbm (gemmTileAddrC baseC (32 * bn) ti tj r c) =
          ∑ kb : Fin bk, ∑ kk : Fin 32,
            s₀.hbm (gemmTileAddrA baseA (32 * bk) ti kb.val r kk) *
            s₀.hbm (gemmTileAddrB baseB (32 * bn) kb.val tj kk c)) := by
  have hzeroOp := TraceExec.computeFlops 0 1 (gemmZeroAccSmem (Val := Val)) s₀
  let sInit : GpuState Val := { hbm := s₀.hbm, smem := gemmZeroAccSmem s₀.smem }
  have hzero : ∀ r c : Fin 32, sInit.smem (gemmSmemAcc r c) = 0 := by
    intro r c
    dsimp only [sInit, gemmZeroAccSmem]
    have hge := gemmSmemAcc_ge_2048 r c
    have hlt := gemmSmemAcc_lt_3072 r c
    rw [ite_eq_left_iff.mpr (fun h => absurd ⟨hge, hlt⟩ h)]
  obtain ⟨smem_k, hloop, hloop_val⟩ :=
    gemmKLoop_prefix bm bn bk baseA baseB ti tj hbaseA hbaseB sInit hzero bk
  let s_mid : GpuState Val := { hbm := s₀.hbm, smem := smem_k }
  obtain ⟨hbm_out, hstore, hstore_val⟩ :=
    gemmStoreC_prefix baseC bn ti tj hbaseC hbn_pos s_mid 32 (le_refl 32)
  let sTile : GpuState Val := { hbm := hbm_out, smem := smem_k }
  have hcost_eq :
      HardwareCost.seq
        { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
          smemExtraReplays := 0, flops := 0, syncBarriers := 0, span := 1 }
        (HardwareCost.seq (HardwareCost.repeatN bk gemmStepCost)
          (HardwareCost.repeatN 32 storeWarpCost)) =
      gemmTileExecCost bk := by
    ext <;> simp [HardwareCost.seq, HardwareCost.repeatN, gemmStepCost, storeWarpCost, gemmTileExecCost,
      Nat.add_assoc]
  have hW_eq :
      (∅ : Set ℕ) ∪ ((∅ : Set ℕ) ∪ { a | ∃ (r c : Fin 32), r.val < 32 ∧
          a = gemmTileAddrC baseC (32 * bn) ti tj r c }) =
      { a | ∃ (r c : Fin 32), a = gemmTileAddrC baseC (32 * bn) ti tj r c } := by
    ext a
    simp only [Set.empty_union, Set.mem_ofPred_eq]
    constructor
    · rintro ⟨r, c, _, ha⟩; exact ⟨r, c, ha⟩
    · rintro ⟨r, c, ha⟩; exact ⟨r, c, r.isLt, ha⟩
  refine ⟨sTile, ?_, ?_⟩
  · unfold tiledGemmTileOp
    rw [← hcost_eq, ← hW_eq]
    exact TraceExec.seq hzeroOp (TraceExec.seq hloop hstore)
  · intro r c
    dsimp only [sTile]
    rw [hstore_val r c r.isLt]
    exact hloop_val r c

private lemma gemmTileAddrC_inj {baseC bn ti₁ tj₁ ti₂ tj₂ : ℕ} {r₁ c₁ r₂ c₂ : Fin 32}
    (htj₁ : tj₁ < bn) (htj₂ : tj₂ < bn)
    (heq : gemmTileAddrC baseC (32 * bn) ti₁ tj₁ r₁ c₁ =
           gemmTileAddrC baseC (32 * bn) ti₂ tj₂ r₂ c₂) :
    ti₁ = ti₂ ∧ tj₁ = tj₂ ∧ r₁ = r₂ ∧ c₁ = c₂ := by
  unfold gemmTileAddrC at heq
  have hsum : (32 * bn) * (ti₁ * 32 + r₁.val) + (tj₁ * 32 + c₁.val) =
              (32 * bn) * (ti₂ * 32 + r₂.val) + (tj₂ * 32 + c₂.val) := by
    rw [Nat.mul_comm (32 * bn) (ti₁ * 32 + r₁.val),
        Nat.mul_comm (32 * bn) (ti₂ * 32 + r₂.val)]
    omega
  have hc₁ := c₁.isLt
  have hc₂ := c₂.isLt
  have hcol₁ : tj₁ * 32 + c₁.val < 32 * bn := by omega
  have hcol₂ : tj₂ * 32 + c₂.val < 32 * bn := by omega
  have hdiv := congrArg (· / (32 * bn)) hsum
  have hmod := congrArg (· % (32 * bn)) hsum
  rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hcol₁, Nat.add_zero,
      Nat.mul_add_div (by omega), Nat.div_eq_of_lt hcol₂, Nat.add_zero] at hdiv
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hcol₁,
      Nat.mul_add_mod, Nat.mod_eq_of_lt hcol₂] at hmod
  have hr₁ := r₁.isLt
  have hr₂ := r₂.isLt
  exact ⟨by omega, by omega, Fin.ext (by omega), Fin.ext (by omega)⟩

/-- **Unified `TraceExec` Certification of `tiledGemmOp`**:
Derives functional `matmulSpec` equivalence, exact 32× HBM read reduction, 0 SMEM bank conflicts,
100% coalesced HBM transactions, and `Modifies` frame safety from a single `KernelOp` program. -/
theorem tiledGemmOp_certified {Val : Type} [CommSemiring Val]
    (bm bn bk baseA baseB baseC : ℕ)
    (hbm : 0 < bm) (hbn : 0 < bn)
    (hbaseA : baseA % 32 = 0) (hbaseB : baseB % 32 = 0) (hbaseC : baseC % 32 = 0)
    (s₀ : GpuState Val) :
    let M := 32 * bm
    let N := 32 * bn
    let K := 32 * bk
    let A : Fin M → Fin K → Val := fun i k => s₀.hbm (baseA + i.val * K + k.val)
    let B : Fin K → Fin N → Val := fun k j => s₀.hbm (baseB + k.val * N + j.val)
    ∃ sFinal Wtot,
      TraceExec (tiledGemmOp bm bn bk baseA baseB baseC) s₀ sFinal
        (gemmGridExecCost bm bn bk) Wtot ∧
      (gemmGridExecCost bm bn bk).hbmReadElems * 32 = (naiveGemmCost M N K).hbmReadElems ∧
      (gemmGridExecCost bm bn bk).flops = (naiveGemmCost M N K).flops ∧
      (gemmGridExecCost bm bn bk).smemExtraReplays = 0 ∧
      Modifies { a | baseC ≤ a ∧ a < baseC + M * N } s₀ sFinal ∧
      (∀ (i : Fin M) (j : Fin N),
        sFinal.hbm (baseC + i.val * N + j.val) = matmulSpec A B i j) := by
  intro M N K A B
  let sFinalReal : GpuState Val :=
    { hbm := fun a =>
        if h : baseC ≤ a ∧ a < baseC + M * N then
          let idx := a - baseC
          have hN : 0 < N := by omega
          have hidx_lt : idx < N * M := by rw [Nat.mul_comm N M]; omega
          have hi : idx / N < M := Nat.div_lt_of_lt_mul hidx_lt
          have hj : idx % N < N := Nat.mod_lt idx hN
          matmulSpec A B ⟨idx / N, hi⟩ ⟨idx % N, hj⟩
        else s₀.hbm a
      smem := s₀.smem }
  have hex : ∀ b : Fin (bm * bn),
      ∃ sTile,
        TraceExec (tiledGemmTileOp baseA baseB baseC (32 * bn) (32 * bk) (b.val / bn) (b.val % bn) bk)
          s₀ sTile (gemmTileExecCost bk)
          { a | ∃ (r c : Fin 32), a = gemmTileAddrC baseC (32 * bn) (b.val / bn) (b.val % bn) r c } ∧
        (∀ (r c : Fin 32),
          sTile.hbm (gemmTileAddrC baseC (32 * bn) (b.val / bn) (b.val % bn) r c) =
            ∑ kb : Fin bk, ∑ kk : Fin 32,
              s₀.hbm (gemmTileAddrA baseA (32 * bk) (b.val / bn) kb.val r kk) *
              s₀.hbm (gemmTileAddrB baseB (32 * bn) kb.val (b.val % bn) kk c)) :=
    fun b => gemmTile_traceExec bm bn bk baseA baseB baseC (b.val / bn) (b.val % bn)
      hbaseA hbaseB hbaseC hbn s₀
  choose blockOut hblockTr hblockVal using hex
  let blockWrites : Fin (bm * bn) → Set ℕ := fun b =>
    { a | ∃ (r c : Fin 32), a = gemmTileAddrC baseC (32 * bn) (b.val / bn) (b.val % bn) r c }
  have hdisj : ∀ b₁ b₂ : Fin (bm * bn), b₁ ≠ b₂ → Disjoint (blockWrites b₁) (blockWrites b₂) := by
    intro b₁ b₂ hne
    rw [Set.disjoint_left]
    intro a ha₁ ha₂
    rcases ha₁ with ⟨r₁, c₁, rfl⟩
    rcases ha₂ with ⟨r₂, c₂, heq⟩
    have htj₁ : b₁.val % bn < bn := Nat.mod_lt b₁.val hbn
    have htj₂ : b₂.val % bn < bn := Nat.mod_lt b₂.val hbn
    obtain ⟨hdiv, hmod, _, _⟩ := gemmTileAddrC_inj htj₁ htj₂ heq
    exact hne (Fin.ext (by rw [← Nat.div_add_mod b₁.val bn, ← Nat.div_add_mod b₂.val bn, hdiv, hmod]))
  have hagree : ∀ b : Fin (bm * bn), ∀ a ∈ blockWrites b, sFinalReal.hbm a = (blockOut b).hbm a := by
    intro b a ha
    rcases ha with ⟨r, c, rfl⟩
    rw [hblockVal b r c]
    have hti : b.val / bn < bm :=
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq b.isLt (Nat.mul_comm bm bn))
    have htj : b.val % bn < bn := Nat.mod_lt b.val hbn
    have hi_lt : (b.val / bn) * 32 + r.val < M := by have := r.isLt; omega
    have hj_lt : (b.val % bn) * 32 + c.val < N := by have := c.isLt; omega
    have hge : baseC ≤ gemmTileAddrC baseC N (b.val / bn) (b.val % bn) r c := by
      unfold gemmTileAddrC; omega
    have hlt : gemmTileAddrC baseC N (b.val / bn) (b.val % bn) r c < baseC + M * N := by
      unfold gemmTileAddrC
      have hmul : ((b.val / bn) * 32 + r.val + 1) * N ≤ M * N := Nat.mul_le_mul_right N hi_lt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    have hidx : gemmTileAddrC baseC N (b.val / bn) (b.val % bn) r c - baseC =
        N * ((b.val / bn) * 32 + r.val) + ((b.val % bn) * 32 + c.val) := by
      unfold gemmTileAddrC
      rw [Nat.mul_comm N ((b.val / bn) * 32 + r.val)]
      omega
    have hN_pos : 0 < N := by omega
    dsimp only [sFinalReal]
    split_ifs with hcond
    · have hdiv_eq : (gemmTileAddrC baseC (32 * bn) (b.val / bn) (b.val % bn) r c - baseC) / N =
          (b.val / bn) * 32 + r.val := by
        change (gemmTileAddrC baseC N (b.val / bn) (b.val % bn) r c - baseC) / N = _
        rw [hidx, Nat.mul_add_div hN_pos, Nat.div_eq_of_lt hj_lt, Nat.add_zero]
      have hmod_eq : (gemmTileAddrC baseC (32 * bn) (b.val / bn) (b.val % bn) r c - baseC) % N =
          (b.val % bn) * 32 + c.val := by
        change (gemmTileAddrC baseC N (b.val / bn) (b.val % bn) r c - baseC) % N = _
        rw [hidx, Nat.mul_add_mod, Nat.mod_eq_of_lt hj_lt]
      have hi_fin : (⟨(gemmTileAddrC baseC (32 * bn) (b.val / bn) (b.val % bn) r c - baseC) / N,
          by omega⟩ : Fin M) = ⟨(b.val / bn) * 32 + r.val, hi_lt⟩ := Fin.ext hdiv_eq
      have hj_fin : (⟨(gemmTileAddrC baseC (32 * bn) (b.val / bn) (b.val % bn) r c - baseC) % N,
          Nat.mod_lt _ hN_pos⟩ : Fin N) = ⟨(b.val % bn) * 32 + c.val, hj_lt⟩ := Fin.ext hmod_eq
      have hK_div : K = (K / 32) * 32 := by
        dsimp only [K]
        rw [Nat.mul_comm 32 bk, Nat.mul_div_cancel _ (Nat.zero_lt_succ 31)]
      have h_eq := tiledMatmulDiv_eq_matmulSpec hK_div A B
        ⟨(b.val / bn) * 32 + r.val, hi_lt⟩ ⟨(b.val % bn) * 32 + c.val, hj_lt⟩
      rw [hi_fin, hj_fin, ← h_eq]
      unfold tiledMatmulDiv tiledMatmul
      have hkb_div : K / 32 = bk := by
        dsimp only [K]
        rw [Nat.mul_comm 32 bk, Nat.mul_div_cancel _ (Nat.zero_lt_succ 31)]
      refine Fintype.sum_equiv (finCongr hkb_div) _ _ fun kb => ?_
      refine Finset.sum_congr rfl fun kk _ => ?_
      dsimp only [A, B, gemmTileAddrA, gemmTileAddrB]
      rfl
    · exact absurd ⟨hge, hlt⟩ hcond
  have hpres : ∀ a, (∀ b : Fin (bm * bn), a ∉ blockWrites b) → sFinalReal.hbm a = s₀.hbm a := by
    intro a ha
    dsimp only [sFinalReal]
    split_ifs with hrange
    · exfalso
      rcases hrange with ⟨hge, hlt⟩
      let idx := a - baseC
      let i := idx / N
      let j := idx % N
      have hN_pos : 0 < N := by omega
      have hidx_lt : idx < N * M := by rw [Nat.mul_comm N M]; omega
      have hi_lt : i < M := Nat.div_lt_of_lt_mul hidx_lt
      have hj_lt : j < N := Nat.mod_lt idx hN_pos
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
      refine ⟨r, c, ?_⟩
      have hb_div : b.val / bn = ti := by
        dsimp only [b, bval]
        rw [Nat.mul_comm ti bn, Nat.mul_add_div hbn, Nat.div_eq_of_lt htj_lt, Nat.add_zero]
      have hb_mod : b.val % bn = tj := by
        dsimp only [b, bval]
        rw [Nat.mul_comm ti bn, Nat.mul_add_mod, Nat.mod_eq_of_lt htj_lt]
      rw [hb_div, hb_mod]
      unfold gemmTileAddrC
      have hi_rec : ti * 32 + r.val = i := by dsimp only [ti, r]; exact Nat.div_add_mod' i 32
      have hj_rec : tj * 32 + c.val = j := by dsimp only [tj, c]; exact Nat.div_add_mod' j 32
      rw [hi_rec, hj_rec]
      have hidx_rec : i * N + j = idx := by dsimp only [i, j]; rw [Nat.mul_comm]; exact Nat.div_add_mod idx N
      dsimp only [N] at hidx_rec ⊢
      omega
    · rfl
  obtain ⟨Wtot, hgrid⟩ :=
    TraceExec.parGrid_cost (Nat.mul_pos hbm hbn)
      (blockOp := fun b =>
        tiledGemmTileOp baseA baseB baseC (32 * bn) (32 * bk) (b / bn) (b % bn) bk)
      blockOut (gemmTileExecCost bk) blockWrites hblockTr hdisj hagree hpres
  refine ⟨sFinalReal, Wtot, hgrid, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [gemmGridExecCost, gemmTileExecCost, naiveGemmCost, HardwareCost.parN, M, N, K]
    rw [show (2048 : ℕ) = 2 * 32 * 32 from rfl]
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  · simp only [gemmGridExecCost, gemmTileExecCost, naiveGemmCost, HardwareCost.parN, M, N, K]
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  · simp [gemmGridExecCost, gemmTileExecCost, HardwareCost.parN]
  · intro a ha
    dsimp only [sFinalReal]
    split_ifs with hcond
    · exact absurd hcond ha
    · rfl
  · intro i j
    have hge : baseC ≤ baseC + i.val * N + j.val := by omega
    have hlt : baseC + i.val * N + j.val < baseC + M * N := by
      have hmul : (i.val + 1) * N ≤ M * N := Nat.mul_le_mul_right N i.isLt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      have := j.isLt
      omega
    have hN_pos : 0 < N := by omega
    have hidx : baseC + i.val * N + j.val - baseC = N * i.val + j.val := by
      rw [Nat.mul_comm N i.val]; omega
    dsimp only [sFinalReal]
    split_ifs with hcond
    · have hi_fin : (⟨(baseC + i.val * N + j.val - baseC) / N,
          Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm N M]; omega)⟩ : Fin M) = i := by
        ext
        dsimp only
        rw [hidx, Nat.mul_add_div hN_pos, Nat.div_eq_of_lt j.isLt, Nat.add_zero]
      have hj_fin : (⟨(baseC + i.val * N + j.val - baseC) % N, Nat.mod_lt _ hN_pos⟩ : Fin N) = j := by
        ext
        dsimp only
        rw [hidx, Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
      rw [hi_fin, hj_fin]
    · exact absurd ⟨hge, hlt⟩ hcond

end RoofLean.Kernels
