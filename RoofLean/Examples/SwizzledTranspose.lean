/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Lang.MachineSem
public import RoofLean.Lang.CompileSemSound

/-!
# Verified Kernel 1: ABI-Complete 32×32 XOR-Swizzled Transpose (`RoofLean.Examples.SwizzledTranspose`)

Full AMDHSA Wave64 matrix transpose authored in `roof_kernel` featuring:
* Real AMDHSA kernarg ABI (`in_ptr`, `out_ptr`, `M`, `N`) fetched via `s_load_x2` from `s[0:1]`,
* Real 2D workgroup coordinates `(s[2], s[3])` and Wave64 lane decomposition (`v[0]`),
* Real global byte offsets (`global_load`/`global_store`) and 32×32 XOR-swizzled LDS addressing
  (`v_xor_op`, `v_lshl_add`, `v_shl`) over two 16-iteration `for_range` loops separated by `barrier`,
* **Direct compiled machine-code to HBM refinement theorem (`transpose_machine_refines_hbm` &
  `transpose_grid_machine_refines_hbm`)** on `Cdna3CfgExec SwizzledTranspose.compiled`, plus dynamic
  `LdsConflictFree32` and `HbmCoalesced32` proofs on the executed hardware addresses!
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel SwizzledTranspose (M N) where
  lds := 4096
  vgpr := 16
  agpr := 0
  sgpr := 24
  abi {
    kernarg_bytes := 24
    wg_x := 1
    wg_y := 1
    wg_z := 0
    wi_mode := 0
    block_dim := (64, 1, 1)
    kargs [
      ptr_ro "in_ptr" at 0,
      ptr_rw "out_ptr" at 8,
      arg_u32 "M" at 16,
      arg_u32 "N" at 20
    ]
  }
  body {
    cta_grid "transpose_32x32_tiles" ctas (M / 32) * (N / 32) waves 4 {
      note "fetch_abi_and_tile_coords"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      wait_lgkm 0
      s_lshl s[10], s[2], 5
      s_lshl s[11], s[3], 5
      s_movk s[14], 0
      s_movk s[15], 16
      v_and v[1], 31, v[0]
      v_shr v[6], 5, v[0]
      for_range "load_32x32" s[14] < s[15] trips 16 {
        v_lshl_add v[7], s[14], 1, v[6]
        v_add_op v[2], s[11], v[7]
        v_add_op v[3], s[10], v[1]
        v_mul_lo v[2], v[2], s[9]
        v_add_op v[2], v[3], v[2]
        v_shl v[2], 2, v[2]
        global_load v[4], addr v[2], saddr s[4:5], off 0 width b32 tx 2 elems 64
        v_xor_op v[3], v[7], v[1]
        v_lshl_add v[3], v[7], 5, v[3]
        v_shl v[3], 2, v[3]
        wait_vm 0
        lds_write addr v[3], v[4], off 0 width b32 swizzle xor(5,5) replays 0
        wait_lgkm 0
      }
      barrier
      s_movk s[14], 0
      for_range "store_32x32" s[14] < s[15] trips 16 {
        v_lshl_add v[7], s[14], 1, v[6]
        v_xor_op v[3], v[1], v[7]
        v_lshl_add v[3], v[1], 5, v[3]
        v_shl v[3], 2, v[3]
        lds_read v[5], addr v[3], off 0 width b32 swizzle xor(5,5) replays 0
        v_add_op v[2], s[10], v[7]
        v_add_op v[3], s[11], v[1]
        v_mul_lo v[2], v[2], s[8]
        v_add_op v[2], v[3], v[2]
        v_shl v[2], 2, v[2]
        wait_lgkm 0
        global_store v[5], addr v[2], saddr s[6:7], off 0 width b32 tx 2 elems 64
        wait_vm 0
      }
    }
  }

namespace SwizzledTranspose

/-- Sound AMDGPU CFG scoreboard safety across ABI loads, loops, barrier, and stores. -/
theorem sync_safe :
    GSyncTriple emptyAbs SwizzledTranspose.body emptyAbs := by
  roof_sync
  · roof_sync_loop emptyAbs
  · roof_sync
    roof_sync_loop emptyAbs

/-- Static layout & zero-bank-conflict discipline. -/
theorem layout_safe :
    GLayoutSafe SwizzledTranspose.body := by
  roof_layout using [SwizzledTranspose.kernel, SwizzledTranspose.body]

/-- AMDHSA kernarg & workgroup ABI validity. -/
theorem abi_valid :
    GAbiValid SwizzledTranspose.kernel := by
  roof_layout using [SwizzledTranspose.kernel]

/-- Zero scratch spill, register budget, 64KB LDS limit, and max occupancy (8 waves/SIMD). -/
theorem realizable_8waves :
    GRealizable SwizzledTranspose.kernel 8 := by
  roof_layout using [SwizzledTranspose.kernel, SwizzledTranspose.body]

/-- Exact hardware cost specification for `(M / 32) * (N / 32)` tiles of size 32×32 (4 waves/CTA). -/
def costModel (env : String → ℕ) : HardwareCost :=
  let nTiles := (env "M" / 32) * (env "N" / 32) * 4
  { hbmReadElems := 1024 * nTiles
    hbmWriteElems := 1024 * nTiles
    hbmTransactions := 64 * nTiles
    smemExtraReplays := 0
    flops := 18560 * nTiles
    syncBarriers := 1
    span := 355 }

theorem cost_bound (env : String → ℕ) :
    GCostBound env SwizzledTranspose.body (costModel env) := by
  unfold costModel
  roof_cost using [SwizzledTranspose.body]

/-- Host-side ABI kernarg buffer construction (`in_ptr`, `out_ptr`, `M`, `N`). -/
def mkKernarg (inPtr outPtr M N : ℕ) : ℕ → ℕ :=
  let i64 := splitPtr64 inPtr
  let o64 := splitPtr64 outPtr
  fun kaOff =>
    if kaOff == 0 then i64.1
    else if kaOff == 4 then i64.2
    else if kaOff == 8 then o64.1
    else if kaOff == 12 then o64.2
    else if kaOff == 16 then M
    else if kaOff == 20 then N
    else 0

private lemma fin64_and31 (l : Fin 64) : l.val &&& 31 = l.val % 32 := by
  revert l; decide

private lemma fin64_shr5 (l : Fin 64) : l.val >>> 5 = l.val / 32 := by
  revert l; decide

private structure LoadInv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 inPtr).1
  s5 : st.sgprs 5 = (splitPtr64 inPtr).2
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s9 : st.sgprs 9 = 32 * bn
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  lds_rows : ∀ (r : ℕ) (c : Fin 32), r < 2 * k →
    ∀ hr : r < 32,
      st.lds (4 * swizzledSmemAddr ⟨r, hr⟩ c) =
        hbmInit (inPtr + 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))

private structure StoreInv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit ldsTile : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  lds_eq : st.lds = ldsTile
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  hbm_cols : ∀ (r : Fin 32) (c : ℕ), c < 2 * k →
    st.hbm (outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) =
      hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c)))
  hbm_frame : ∀ a,
    (∀ (r : Fin 32) (c : ℕ), c < 2 * k →
      a ≠ outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) →
    st.hbm a = hbmInit a

def tileOutAddrs (bm outPtr ti tj : ℕ) (a : ℕ) : Prop :=
  ∃ (r c : Fin 32), a = outPtr + 4 * ((tj * 32 + c.val) * (32 * bm) + (ti * 32 + r.val))

private lemma outCellAddr_inj (bm outPtr ti tj c₁ c₂ r₁ r₂ : ℕ)
    (hbm_pos : 0 < bm) (hr₁ : r₁ < 32) (hr₂ : r₂ < 32)
    (heq : outPtr + 4 * ((tj * 32 + c₁) * (32 * bm) + (ti * 32 + r₁)) =
           outPtr + 4 * ((tj * 32 + c₂) * (32 * bm) + (ti * 32 + r₂))) :
    c₁ = c₂ ∧ r₁ = r₂ := by
  have h0 : (tj * 32 + c₁) * (32 * bm) + (ti * 32 + r₁) =
            (tj * 32 + c₂) * (32 * bm) + (ti * 32 + r₂) := by omega
  have h1 : (tj * 32 + c₁) * (32 * bm) + r₁ =
            (tj * 32 + c₂) * (32 * bm) + r₂ := by omega
  have h32 : 32 ≤ 32 * bm := Nat.le_mul_of_pos_right 32 hbm_pos
  have hc : c₁ = c₂ := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hm : (tj * 32 + c₁ + 1) * (32 * bm) ≤ (tj * 32 + c₂) * (32 * bm) :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
    · have hm : (tj * 32 + c₂ + 1) * (32 * bm) ≤ (tj * 32 + c₁) * (32 * bm) :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
  subst hc
  exact ⟨rfl, by omega⟩

private lemma globalOutAddr_inj (bm outPtr x₁ x₂ y₁ y₂ : ℕ)
    (hy₁ : y₁ < 32 * bm) (hy₂ : y₂ < 32 * bm)
    (heq : outPtr + 4 * (x₁ * (32 * bm) + y₁) = outPtr + 4 * (x₂ * (32 * bm) + y₂)) :
    x₁ = x₂ ∧ y₁ = y₂ := by
  have h1 : x₁ * (32 * bm) + y₁ = x₂ * (32 * bm) + y₂ := by omega
  have hx : x₁ = x₂ := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hm : (x₁ + 1) * (32 * bm) ≤ x₂ * (32 * bm) := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
    · have hm : (x₂ + 1) * (32 * bm) ≤ x₁ * (32 * bm) := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
  subst hx
  exact ⟨rfl, by omega⟩

private lemma tileOutAddrs_disjoint (bm outPtr : ℕ) :
    ∀ t₁ t₂ : ℕ × ℕ, t₁.1 < bm → t₂.1 < bm → t₁ ≠ t₂ →
      ∀ a, tileOutAddrs bm outPtr t₁.1 t₁.2 a → ¬ tileOutAddrs bm outPtr t₂.1 t₂.2 a := by
  rintro ⟨ti₁, tj₁⟩ ⟨ti₂, tj₂⟩ hti₁ hti₂ hne a ⟨r₁, c₁, ha₁⟩ ⟨r₂, c₂, ha₂⟩
  rw [ha₁] at ha₂
  have hy₁ : ti₁ * 32 + r₁.val < 32 * bm := by
    have hr := r₁.isLt
    have hm : (ti₁ + 1) * 32 ≤ bm * 32 := Nat.mul_le_mul_right 32 hti₁
    omega
  have hy₂ : ti₂ * 32 + r₂.val < 32 * bm := by
    have hr := r₂.isLt
    have hm : (ti₂ + 1) * 32 ≤ bm * 32 := Nat.mul_le_mul_right 32 hti₂
    omega
  obtain ⟨hx, hy⟩ := globalOutAddr_inj bm outPtr (tj₁ * 32 + c₁.val) (tj₂ * 32 + c₂.val)
    (ti₁ * 32 + r₁.val) (ti₂ * 32 + r₂.val) hy₁ hy₂ ha₂
  have hc1 := c₁.isLt; have hc2 := c₂.isLt
  have hr1 := r₁.isLt; have hr2 := r₂.isLt
  apply hne
  ext <;> simp <;> omega

private lemma swizzledTranspose_wgx : SwizzledTranspose.kernel.abi.enableWgIdX = true := rfl
private lemma swizzledTranspose_wgy : SwizzledTranspose.kernel.abi.enableWgIdY = true := rfl

/-- Full single-workgroup machine-code refinement + dynamic swizzle/coalescing certificate on
the compiled ELF64 program `SwizzledTranspose.compiled`. -/
theorem transpose_machine_refines_hbm
    (bm bn inPtr outPtr ti tj : ℕ) (hbm_pos : 0 < bm) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg inPtr outPtr (32 * bm) (32 * bn)
    let st₀ := abiInitWaveState 64 SwizzledTranspose.kernel.abi hbmInit ka tj ti 0
    (∃ stF,
      Cdna3CfgExec SwizzledTranspose.compiled st₀ stF ∧
      (∀ r c : Fin 32,
        stF.hbm (outPtr + 4 * ((tj * 32 + c.val) * (32 * bm) + (ti * 32 + r.val))) =
          hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val)))) ∧
      (∀ a, ¬ tileOutAddrs bm outPtr ti tj a → stF.hbm a = hbmInit a)) ∧
    (∀ r : Fin 32, LdsConflictFree32 (fun c => 4 * swizzledSmemAddr r c)) ∧
    (∀ c : Fin 32, LdsConflictFree32 (fun r => 4 * swizzledSmemAddr r c)) ∧
    (∀ r : ℕ, HbmCoalesced32 (fun c : Fin 32 => 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))) ∧
    (∀ c : ℕ, HbmCoalesced32 (fun r : Fin 32 => 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val)))) := by
  intro ka st₀
  refine ⟨?_, ldsConflictFree32_swizzled_row, ldsConflictFree32_swizzled_col, ?_, ?_⟩
  · have hMain :
        ∃ stF,
          Cdna3CfgExec SwizzledTranspose.compiled st₀ stF ∧
          (∀ r c : Fin 32,
            stF.hbm (outPtr + 4 * ((tj * 32 + c.val) * (32 * bm) + (ti * 32 + r.val))) =
              hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val)))) ∧
          (∀ a, ¬ tileOutAddrs bm outPtr ti tj a → stF.hbm a = hbmInit a) := by
      dsimp only [st₀, ka]
      apply RoofWP.to_cfgExec SwizzledTranspose.kernel
      roof_exec [mkKernarg]
      refine RoofWP.forRange (LoadInv bm bn inPtr outPtr ti tj hbmInit) 16 ?_ ?_ ?_ ?_
      · roof_struct
      · intro k hk st hInv
        refine ⟨by roof_simp [hInv.s14, hInv.s15]; exact hk, ?_⟩
        roof_exec [hInv.hbm_eq, hInv.s4, hInv.s5, hInv.s9, hInv.s10, hInv.s11, hInv.s14,
          hInv.v1, hInv.v6]
        roof_frame hInv
        intro hr hr32
        have hstepR : ∀ l : Fin 64, 2 * k + l.val / 32 < 32 := fun l => by
          have hl := l.isLt; omega
        have hLdsInj : ∀ l₁ l₂ : Fin 64,
            ((k * 2 + l₁.val / 32) * 32 + (k * 2 + l₁.val / 32 ^^^ l₁.val % 32)) * 4 =
            ((k * 2 + l₂.val / 32) * 32 + (k * 2 + l₂.val / 32 ^^^ l₂.val % 32)) * 4 →
            l₁ = l₂ := by
          intro l₁ l₂ heq
          have heq0 : swizzledSmemAddr ⟨2 * k + l₁.val / 32, hstepR l₁⟩
                ⟨l₁.val % 32, Nat.mod_lt l₁.val (by omega)⟩ =
              swizzledSmemAddr ⟨2 * k + l₂.val / 32, hstepR l₂⟩
                ⟨l₂.val % 32, Nat.mod_lt l₂.val (by omega)⟩ := by
            simp only [swizzledSmemAddr]
            rw [Nat.mul_comm k 2] at heq
            rw [Nat.xor_comm (l₁.val % 32), Nat.xor_comm (l₂.val % 32)]
            omega
          by_contra hne
          have hpair :
              ((⟨2 * k + l₁.val / 32, hstepR l₁⟩,
                ⟨l₁.val % 32, Nat.mod_lt l₁.val (by omega)⟩) : Fin 32 × Fin 32) ≠
              (⟨2 * k + l₂.val / 32, hstepR l₂⟩,
                ⟨l₂.val % 32, Nat.mod_lt l₂.val (by omega)⟩) := by
            intro hp
            have h1 := congrArg (fun p => p.1.val) hp
            have h2 := congrArg (fun p => p.2.val) hp
            dsimp only at h1 h2
            exact hne (Fin.ext (by omega))
          exact swizzled_injective_2d hpair heq0
        have hl_eq : ∀ l : Fin 64,
            ((k * 2 + l.val / 32) * 32 + (k * 2 + l.val / 32 ^^^ l.val % 32)) * 4 =
            4 * swizzledSmemAddr ⟨2 * k + l.val / 32, hstepR l⟩
              ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩ := by
          intro l
          simp only [swizzledSmemAddr]
          rw [Nat.mul_comm k 2, Nat.xor_comm (2 * k + l.val / 32) (l.val % 32)]
          ring
        by_cases hcur : r < 2 * k
        · rw [writeLanes_outside]
          · exact hprev hcur hr32
          · intro l heq
            rw [hl_eq l] at heq
            have heq0 : swizzledSmemAddr ⟨2 * k + l.val / 32, hstepR l⟩
                  ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩ =
                swizzledSmemAddr ⟨r, hr32⟩ c := by omega
            have hpair :
                ((⟨2 * k + l.val / 32, hstepR l⟩,
                  ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩) : Fin 32 × Fin 32) ≠
                (⟨r, hr32⟩, c) := by
              intro hp
              have h1 := congrArg (fun p => p.1.val) hp
              dsimp only at h1
              omega
            exact swizzled_injective_2d hpair heq0
        · have hrEq : r = 2 * k ∨ r = 2 * k + 1 := by omega
          let half : ℕ := if r = 2 * k then 0 else 1
          let l₀ : Fin 64 := ⟨half * 32 + c.val, by have := c.isLt; dsimp only [half]; split_ifs <;> omega⟩
          have hl0_div : l₀.val / 32 = half := by
            dsimp only [l₀, half]; have := c.isLt; split_ifs <;> omega
          have hl0_mod : l₀.val % 32 = c.val := by
            dsimp only [l₀, half]; have := c.isLt; split_ifs <;> omega
          have hr_eq_l0 : 2 * k + l₀.val / 32 = r := by
            rw [hl0_div]; dsimp only [half]
            rcases hrEq with rfl | rfl <;> simp
          have haddr_eq : 4 * swizzledSmemAddr ⟨r, hr32⟩ c =
              ((k * 2 + l₀.val / 32) * 32 + (k * 2 + l₀.val / 32 ^^^ l₀.val % 32)) * 4 := by
            rw [hl_eq l₀]
            congr 1
            exact congrArg₂ swizzledSmemAddr (Fin.ext hr_eq_l0.symm) (Fin.ext hl0_mod.symm)
          rw [haddr_eq, writeLanes_eq_of_inj _ _ _ hLdsInj l₀]
          congr 2
          rw [Nat.mul_comm k 2, hr_eq_l0, hl0_mod]
          ring
      · intro st hInv; rw [hInv.s14, hInv.s15]; omega
      · intro stL hLInv
        have hlds16 : ∀ (r c : Fin 32), stL.lds (4 * swizzledSmemAddr r c) =
            hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val))) :=
          fun r c => hLInv.lds_rows r.val c (by omega) r.isLt
        roof_exec
        refine RoofWP.forRange (StoreInv bm bn inPtr outPtr ti tj hbmInit stL.lds) 16 ?_ ?_ ?_ ?_
        · roof_struct using [hLInv.hbm_eq, hLInv.s6, hLInv.s7, hLInv.s8, hLInv.s10, hLInv.s11,
            hLInv.s15, hLInv.v1, hLInv.v6]
        · intro k hk st hInv
          refine ⟨by roof_simp [hInv.s14, hInv.s15]; exact hk, ?_⟩
          roof_exec [hInv.lds_eq, hInv.s6, hInv.s7, hInv.s8, hInv.s10, hInv.s11, hInv.s14,
            hInv.v1, hInv.v6]
          roof_frame hInv
          · intro hc
            have hstepC : ∀ l : Fin 64, 2 * k + l.val / 32 < 32 := fun l => by
              have hl := l.isLt; omega
            let outAddrFn : Fin 64 → ℕ := fun l =>
              outPtr + (ti * 32 + l.val % 32 + (tj * 32 + (k * 2 + l.val / 32)) * (32 * bm)) * 4
            have hOutInj : ∀ l₁ l₂ : Fin 64, outAddrFn l₁ = outAddrFn l₂ → l₁ = l₂ := by
              intro l₁ l₂ heq
              dsimp only [outAddrFn] at heq
              have heq' : outPtr + 4 * ((tj * 32 + (2 * k + l₁.val / 32)) * (32 * bm) +
                    (ti * 32 + l₁.val % 32)) =
                  outPtr + 4 * ((tj * 32 + (2 * k + l₂.val / 32)) * (32 * bm) +
                    (ti * 32 + l₂.val % 32)) := by
                have h1 : (ti * 32 + l₁.val % 32 + (tj * 32 + (k * 2 + l₁.val / 32)) * (32 * bm)) * 4 =
                    4 * ((tj * 32 + (2 * k + l₁.val / 32)) * (32 * bm) + (ti * 32 + l₁.val % 32)) := by ring
                have h2 : (ti * 32 + l₂.val % 32 + (tj * 32 + (k * 2 + l₂.val / 32)) * (32 * bm)) * 4 =
                    4 * ((tj * 32 + (2 * k + l₂.val / 32)) * (32 * bm) + (ti * 32 + l₂.val % 32)) := by ring
                linarith
              obtain ⟨hce, hre⟩ := outCellAddr_inj bm outPtr ti tj
                (2 * k + l₁.val / 32) (2 * k + l₂.val / 32) (l₁.val % 32) (l₂.val % 32)
                hbm_pos (Nat.mod_lt l₁.val (by omega)) (Nat.mod_lt l₂.val (by omega)) heq'
              exact Fin.ext (by omega)
            have hlds_l : ∀ l : Fin 64,
                stL.lds ((l.val % 32 * 32 + (l.val % 32 ^^^ k * 2 + l.val / 32)) * 4) =
                hbmInit (inPtr + 4 * ((ti * 32 + l.val % 32) * (32 * bn) +
                  (tj * 32 + (2 * k + l.val / 32)))) := by
              intro l
              have hl_sw : (l.val % 32 * 32 + (l.val % 32 ^^^ k * 2 + l.val / 32)) * 4 =
                  4 * swizzledSmemAddr ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩
                    ⟨2 * k + l.val / 32, hstepC l⟩ := by
                simp only [swizzledSmemAddr]
                rw [Nat.mul_comm k 2, Nat.xor_comm (l.val % 32) (2 * k + l.val / 32)]
                ring
              rw [hl_sw, hlds16]
            by_cases hcur : c < 2 * k
            · rw [writeLanes_outside]
              · exact hprev hcur
              · intro l heq
                have heq' : outPtr + 4 * ((tj * 32 + (2 * k + l.val / 32)) * (32 * bm) +
                      (ti * 32 + l.val % 32)) =
                    outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val)) := by
                  have h1 : (ti * 32 + l.val % 32 + (tj * 32 + (k * 2 + l.val / 32)) * (32 * bm)) * 4 =
                      4 * ((tj * 32 + (2 * k + l.val / 32)) * (32 * bm) + (ti * 32 + l.val % 32)) := by ring
                  linarith
                obtain ⟨hce, _⟩ := outCellAddr_inj bm outPtr ti tj
                  (2 * k + l.val / 32) c (l.val % 32) r.val
                  hbm_pos (Nat.mod_lt l.val (by omega)) r.isLt heq'
                omega
            · have hcEq : c = 2 * k ∨ c = 2 * k + 1 := by omega
              let half : ℕ := if c = 2 * k then 0 else 1
              let l₀ : Fin 64 := ⟨half * 32 + r.val, by have := r.isLt; dsimp only [half]; split_ifs <;> omega⟩
              have hl0_div : l₀.val / 32 = half := by
                dsimp only [l₀, half]; have := r.isLt; split_ifs <;> omega
              have hl0_mod : l₀.val % 32 = r.val := by
                dsimp only [l₀, half]; have := r.isLt; split_ifs <;> omega
              have hc_eq_l0 : 2 * k + l₀.val / 32 = c := by
                rw [hl0_div]; dsimp only [half]
                rcases hcEq with rfl | rfl <;> simp
              have haddr_eq : outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val)) = outAddrFn l₀ := by
                dsimp only [outAddrFn]; rw [Nat.mul_comm k 2, hc_eq_l0, hl0_mod]; ring
              rw [haddr_eq, writeLanes_eq_of_inj _ outAddrFn _ hOutInj l₀, hlds_l l₀]
              congr 2
              rw [hc_eq_l0, hl0_mod]
          · intro ha
            rw [writeLanes_outside]
            · exact hprev (fun r c hc => ha r c (by omega))
            · intro l heq
              refine ha ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩ (2 * k + l.val / 32)
                (by have hl := l.isLt; omega) ?_
              have h1 : (ti * 32 + l.val % 32 + (tj * 32 + (k * 2 + l.val / 32)) * (32 * bm)) * 4 =
                  4 * ((tj * 32 + (2 * k + l.val / 32)) * (32 * bm) + (ti * 32 + l.val % 32)) := by ring
              linarith
        · intro st hInv; rw [hInv.s14, hInv.s15]; omega
        · intro stN hInv
          roof_simp
          refine ⟨?_, ?_⟩
          · intro r c; exact hInv.hbm_cols r c.val c.isLt
          · intro a ha; exact hInv.hbm_frame a (fun r c hc hne => ha ⟨r, ⟨c, by omega⟩, hne⟩)
    exact hMain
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

/-- Multi-workgroup `(bm × bn)` grid HBM composition over disjoint tile output footprints. -/
theorem transpose_grid_machine_refines_hbm
    (bm bn inPtr outPtr : ℕ) (hbm_pos : 0 < bm) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg inPtr outPtr (32 * bm) (32 * bn)
    ∃ hbmFinal : ℕ → ℕ,
      (∀ (ti : Fin bm) (tj : Fin bn),
        let st₀ := abiInitWaveState 64 SwizzledTranspose.kernel.abi hbmInit ka tj.val ti.val 0
        ∃ stF,
          Cdna3CfgExec SwizzledTranspose.compiled st₀ stF ∧
          (∀ a, tileOutAddrs bm outPtr ti.val tj.val a → stF.hbm a = hbmFinal a)) ∧
      (∀ (ti : Fin bm) (tj : Fin bn) (r c : Fin 32),
        hbmFinal (outPtr + 4 * ((tj.val * 32 + c.val) * (32 * bm) + (ti.val * 32 + r.val))) =
          hbmInit (inPtr + 4 * ((ti.val * 32 + r.val) * (32 * bn) + (tj.val * 32 + c.val)))) ∧
      (∀ a, (∀ (ti : Fin bm) (tj : Fin bn), ¬ tileOutAddrs bm outPtr ti.val tj.val a) →
        hbmFinal a = hbmInit a) := by
  intro ka
  let tiles : List (Fin bm × Fin bn) :=
    (List.finRange bm).flatMap (fun ti => (List.finRange bn).map (fun tj => (ti, tj)))
  classical
  let tileHbm : (Fin bm × Fin bn) → (ℕ → ℕ) := fun t =>
    (Classical.choose (transpose_machine_refines_hbm bm bn inPtr outPtr t.1.val t.2.val hbm_pos hbmInit).1).hbm
  have hcomp := grid_compose_disjoint_hbm tiles hbmInit
    (fun t => tileOutAddrs bm outPtr t.1.val t.2.val) tileHbm
    (fun t₁ t₂ hne a h1 => by
      have hneNat : (t₁.1.val, t₁.2.val) ≠ (t₂.1.val, t₂.2.val) := by
        intro heq
        apply hne
        have h1eq := congrArg Prod.fst heq
        have h2eq := congrArg Prod.snd heq
        ext <;> assumption
      exact tileOutAddrs_disjoint bm outPtr (t₁.1.val, t₁.2.val) (t₂.1.val, t₂.2.val)
        t₁.1.isLt t₂.1.isLt hneNat a h1)
  obtain ⟨hbmFinal, hOnTile, hOutTile⟩ := hcomp
  refine ⟨hbmFinal, ?_, ?_, ?_⟩
  · intro ti tj
    have hmem : (ti, tj) ∈ tiles := by
      simp [tiles]
    have hspec := Classical.choose_spec
      (transpose_machine_refines_hbm bm bn inPtr outPtr ti.val tj.val hbm_pos hbmInit).1
    refine ⟨_, hspec.1, fun a ha => ?_⟩
    exact (hOnTile (ti, tj) hmem a ha).symm
  · intro ti tj r c
    have hmem : (ti, tj) ∈ tiles := by
      simp [tiles]
    have hspec := Classical.choose_spec
      (transpose_machine_refines_hbm bm bn inPtr outPtr ti.val tj.val hbm_pos hbmInit).1
    have ha : tileOutAddrs bm outPtr ti.val tj.val
        (outPtr + 4 * ((tj.val * 32 + c.val) * (32 * bm) + (ti.val * 32 + r.val))) := ⟨r, c, rfl⟩
    rw [hOnTile (ti, tj) hmem _ ha]
    exact hspec.2.1 r c
  · intro a ha
    refine hOutTile a fun t _ => ha t.1 t.2

def verified : VerifiedKernel where
  kernel := SwizzledTranspose.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ (bm bn inPtr outPtr ti tj : ℕ) (_ : 0 < bm) (hbmInit : ℕ → ℕ),
    let ka := mkKernarg inPtr outPtr (32 * bm) (32 * bn)
    let st₀ := abiInitWaveState 64 SwizzledTranspose.kernel.abi hbmInit ka tj ti 0
    (∃ stF,
      Cdna3CfgExec SwizzledTranspose.compiled st₀ stF ∧
      (∀ r c : Fin 32,
        stF.hbm (outPtr + 4 * ((tj * 32 + c.val) * (32 * bm) + (ti * 32 + r.val))) =
          hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val)))) ∧
      (∀ a, ¬ tileOutAddrs bm outPtr ti tj a → stF.hbm a = hbmInit a)) ∧
    (∀ r : Fin 32, LdsConflictFree32 (fun c => 4 * swizzledSmemAddr r c)) ∧
    (∀ c : Fin 32, LdsConflictFree32 (fun r => 4 * swizzledSmemAddr r c)) ∧
    (∀ r : ℕ, HbmCoalesced32 (fun c : Fin 32 => 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))) ∧
    (∀ c : ℕ, HbmCoalesced32 (fun r : Fin 32 => 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))))
  specProof := transpose_machine_refines_hbm

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end SwizzledTranspose

end RoofLean.Examples
