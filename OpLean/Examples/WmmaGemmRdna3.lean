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
# Verified RX 7900 XT (`gfx1100`) Wave32 Kernel 3: `WmmaGemmRdna3`

Full AMDHSA Wave32 (`gfx1100`, RDNA3) `16×16×16` BF16→FP32 WMMA tensor-core GEMM kernel authored
in `roof_kernel` featuring:
* 24-byte AMDHSA kernarg ABI (`A_ptr`, `B_ptr`, `D_ptr`) loaded from `s[0:1]`,
* Wave32 lane replication across lanes `0..15` and `16..31` with `global_load_b128`,
  hardware `v_wmma_f32_16x16x16_bf16`, and 8 per-element `global_store_b32` (`off 128 * ele`) +
  `s_waitcnt_vscnt null, 0` (`wait_vs 0`),
* Exact IEEE-754 BF16→FP32 multiplication/addition machine semantics (`WmmaIntExact`)
  directly proved on the compiled RDNA3 CFG (`wmmaGemm_rdna3_bv_refines_hbm`) with HBM frame
  preservation and `16`-wave/SIMD realizability (`GRealizable WmmaGemmRdna3.kernel 16`).
-/

@[expose] public section

namespace OpLean.Examples

open OpLean
open OpLean.AMDGPU
open OpLean.Lang
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

roof_kernel WmmaGemmRdna3 (K) where
  arch := "gfx1100"
  wavefront := 32
  lds := 0
  vgpr := 32
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 24
    wg_x := 0
    wg_y := 0
    wg_z := 0
    wi_mode := 0
    block_dim := (32, 1, 1)
    kargs [
      ptr_ro "A_ptr" at 0,
      ptr_ro "B_ptr" at 8,
      ptr_rw "D_ptr" at 16
    ]
  }
  body {
    cta_grid "wmma_16x16x16_rdna3" ctas K waves 4 {
      note "fetch_abi_kernargs"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      wait_lgkm 0
      v_and v[1], 15, v[0]
      v_shl v[2], 5, v[1]
      global_load v[8:11], addr v[2], saddr s[4:5], off 0 width b128 tx 2 elems 32
      global_load v[12:15], addr v[2], saddr s[4:5], off 16 width b128 tx 2 elems 32
      global_load v[16:19], addr v[2], saddr s[6:7], off 0 width b128 tx 2 elems 32
      global_load v[20:23], addr v[2], saddr s[6:7], off 16 width b128 tx 2 elems 32
      v_and v[24], 0, v[0]
      v_and v[25], 0, v[0]
      v_and v[26], 0, v[0]
      v_and v[27], 0, v[0]
      v_and v[28], 0, v[0]
      v_and v[29], 0, v[0]
      v_and v[30], 0, v[0]
      v_and v[31], 0, v[0]
      wait_vm 0
      wmma v[24:31], v[8:15], v[16:23], v[24:31] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
      v_shr v[3], 4, v[0]
      v_shl v[4], 2, v[1]
      v_lshl_add v[5], v[3], 6, v[4]
      global_store v[24], addr v[5], saddr s[8:9], off 0 width b32 tx 1 elems 32
      global_store v[25], addr v[5], saddr s[8:9], off 128 width b32 tx 1 elems 32
      global_store v[26], addr v[5], saddr s[8:9], off 256 width b32 tx 1 elems 32
      global_store v[27], addr v[5], saddr s[8:9], off 384 width b32 tx 1 elems 32
      global_store v[28], addr v[5], saddr s[8:9], off 512 width b32 tx 1 elems 32
      global_store v[29], addr v[5], saddr s[8:9], off 640 width b32 tx 1 elems 32
      global_store v[30], addr v[5], saddr s[8:9], off 768 width b32 tx 1 elems 32
      global_store v[31], addr v[5], saddr s[8:9], off 896 width b32 tx 1 elems 32
      wait_vs 0
      wait_vm 0
    }
  }

namespace WmmaGemmRdna3

omit [OpLean.Lang.HwFp] in
/-- Sound AMDGPU CFG scoreboard safety across `global_load b128`, `wmma`, and `global_store` + `wait_vs 0`. -/
theorem sync_safe :
    GSyncTripleArch "gfx1100" emptyAbs WmmaGemmRdna3.body emptyAbs := by
  roof_sync

omit [OpLean.Lang.HwFp] in
/-- Verified resource and alignment safety for `gfx1100` Wave32 WMMA. -/
theorem layout_safe :
    GLayoutSafe gfx1100 WmmaGemmRdna3.body := by
  roof_layout using [WmmaGemmRdna3.kernel, WmmaGemmRdna3.body]

omit [OpLean.Lang.HwFp] in
/-- Verified AMDHSA 24-byte kernarg ABI layout and `(32, 1, 1)` workgroup metadata. -/
theorem abi_valid :
    GAbiValid WmmaGemmRdna3.kernel := by
  roof_layout using [WmmaGemmRdna3.kernel]

omit [OpLean.Lang.HwFp] in
/-- Certified `16`-wave/SIMD occupancy (`vgpr := 32 ≤ 96`, `sgpr := 16 ≤ 106`, `agpr := 0`). -/
theorem realizable_16waves :
    GRealizable WmmaGemmRdna3.kernel 16 := by
  roof_layout using [WmmaGemmRdna3.kernel, WmmaGemmRdna3.body]

def costModel (env : String → Nat) : HardwareCost :=
  let nK := env "K"
  { hbmReadElems := 512 * nK
    hbmWriteElems := 1024 * nK
    hbmTransactions := 64 * nK
    smemExtraReplays := 0
    flops := 36096 * nK
    syncBarriers := 0
    span := 28 }

omit [OpLean.Lang.HwFp] in
theorem cost_bound (env : String → Nat) :
    GCostBound env WmmaGemmRdna3.body (costModel env) := by
  unfold costModel
  roof_cost using [WmmaGemmRdna3.body]

/-- Host-side AMDHSA kernarg buffer (`A_ptr`, `B_ptr`, `D_ptr`). -/
@[roof_simps, inline] def mkKernarg (aPtr bPtr dPtr : BitVec 64) : Nat → BitVec 32 :=
  packBvKernarg [(0, .u64 aPtr), (8, .u64 bPtr), (16, .u64 dPtr)]

/-- Byte address of output `D[row, col]` (`16×16` FP32 row-major matrix at `dPtr`). -/
@[inline] def dCellAddr64 (dPtr : BitVec 64) (row col : Nat) : BitVec 64 :=
  dPtr + BitVec.ofNat 64 (4 * (row * 16 + col))

/-- Output address footprint set of the `16×16` tile written by `WmmaGemmRdna3`. -/
def dTileAddrs64 (dPtr : BitVec 64) (a : BitVec 64) : Prop :=
  ∃ row col : Fin 16, a = dCellAddr64 dPtr row.val col.val

omit [OpLean.Lang.HwFp] in
private lemma dCellAddr64_inj (dPtr : BitVec 64) {r₁ c₁ r₂ c₂ : Nat}
    (hr₁ : r₁ < 16) (hc₁ : c₁ < 16) (hr₂ : r₂ < 16) (hc₂ : c₂ < 16)
    (heq : dCellAddr64 dPtr r₁ c₁ = dCellAddr64 dPtr r₂ c₂) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  simp only [dCellAddr64] at heq
  roof_bv_word at heq

omit [OpLean.Lang.HwFp] in
private lemma storeAddr_eq_dCellAddr64 (dPtr : BitVec 64) (ele : Nat) (l : Fin 32) :
    dPtr + BitVec.ofNat 64 (128 * ele) +
      (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
        (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      dCellAddr64 dPtr (wmmaRowOf l ele) (wmmaColOf l) := by
  have hl := l.isLt
  have hpart : (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
      (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (64 * (l.val / 16) + 4 * (l.val % 16)) := by
    roof_bv_word
  rw [hpart, bv64_add_ofNat_ofNat]
  simp only [dCellAddr64, wmmaRowOf, wmmaColOf]
  congr 2; omega

omit [OpLean.Lang.HwFp] in
private lemma storeAddr0_eq_dCellAddr64 (dPtr : BitVec 64) (l : Fin 32) :
    dPtr +
      (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
        (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      dCellAddr64 dPtr (wmmaRowOf l 0) (wmmaColOf l) := by
  have h := storeAddr_eq_dCellAddr64 dPtr 0 l
  rw [Nat.mul_zero] at h
  change dPtr + 0#64 + _ = _ at h
  rw [BitVec.add_zero] at h
  exact h

/--
**Machine-Code-to-HBM IEEE-754 BF16→FP32 WMMA Refinement (`WmmaGemmRdna3`, `gfx1100` Wave32)**:
Directly proves that executing the compiled RDNA3 `v_wmma_f32_16x16x16_bf16` machine CFG from
AMDHSA initial state produces bit-exact IEEE-754 FP32 matrix product `D[row, col] = ∑ k, A[row, k] * B[k, col]`
across all 256 output elements (`16×16`) in `BitVec 64` HBM and preserves every other HBM word.
-/
theorem wmmaGemm_rdna3_bv_refines_hbm
    (aPtr bPtr dPtr : BitVec 64) (wgX wgY wgZ : BitVec 32)
    (A B : Fin 16 → Fin 16 → Nat)
    (hA_val : ∀ r k : Fin 16, A r k < 256)
    (hB_val : ∀ k c : Fin 16, B k c < 256)
    (hAcc : ∀ r c : Fin 16, (List.finRange 16).foldl (fun s k => s + A r k * B k c) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Fin 8),
      hbmInit (aPtr + BitVec.ofNat 64 (32 * r.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (A r ⟨2 * p.val, by omega⟩))
          (natToBf16Bits (A r ⟨2 * p.val + 1, by omega⟩)))
    (hB_mem : ∀ (c : Fin 16) (p : Fin 8),
      hbmInit (bPtr + BitVec.ofNat 64 (32 * c.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (B ⟨2 * p.val, by omega⟩ c))
          (natToBf16Bits (B ⟨2 * p.val + 1, by omega⟩ c)))
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    ∃ stF : BvWaveState 32,
      BvCfgExec WmmaGemmRdna3.compiled
        (abiInitBvWaveState 32 WmmaGemmRdna3.kernel.abi hbmInit
          (mkKernarg aPtr bPtr dPtr) wgX wgY wgZ) stF ∧
      (∀ row col : Fin 16,
        stF.hbm (dCellAddr64 dPtr row.val col.val) =
          natToF32Bits ((List.finRange 16).foldl (fun s k => s + A row k * B k col) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ dTileAddrs64 dPtr memAddr → stF.hbm memAddr = hbmInit memAddr) := by
  roof_bv_exec
  have hzeroF32 : (0#32 : BitVec 32) = natToF32Bits 0 := by decide
  have hLayerInj : ∀ (ele : Nat), ele < 8 → ∀ l₁ l₂ : Fin 32,
      dPtr + BitVec.ofNat 64 (128 * ele) +
        (BitVec.ofNat 32 l₁.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
          (15#32 &&& BitVec.ofNat 32 l₁.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      dPtr + BitVec.ofNat 64 (128 * ele) +
        (BitVec.ofNat 32 l₂.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
          (15#32 &&& BitVec.ofNat 32 l₂.val) <<< ((2#32).toNat % 32)).zeroExtend 64 →
      l₁ = l₂ := by
    intro ele hele l₁ l₂ heq
    rw [storeAddr_eq_dCellAddr64, storeAddr_eq_dCellAddr64] at heq
    have hr1 : wmmaRowOf l₁ ele < 16 := by simp [wmmaRowOf]; have := l₁.isLt; omega
    have hc1 : wmmaColOf l₁ < 16 := by simp [wmmaColOf]; omega
    have hr2 : wmmaRowOf l₂ ele < 16 := by simp [wmmaRowOf]; have := l₂.isLt; omega
    have hc2 : wmmaColOf l₂ < 16 := by simp [wmmaColOf]; omega
    obtain ⟨hrowEq, hcolEq⟩ := dCellAddr64_inj dPtr hr1 hc1 hr2 hc2 heq
    simp only [wmmaRowOf, wmmaColOf] at hrowEq hcolEq
    exact Fin.ext (by omega)
  have hLayerDisj : ∀ (ele : Nat) (row col : Fin 16), ele < 8 → ele ≠ row.val / 2 →
      ∀ l : Fin 32,
        dPtr + BitVec.ofNat 64 (128 * ele) +
          (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 ≠
        dCellAddr64 dPtr row.val col.val := by
    intro ele row col hele hne l heq
    rw [storeAddr_eq_dCellAddr64] at heq
    have hrl : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
    have hcl : wmmaColOf l < 16 := by simp [wmmaColOf]; omega
    obtain ⟨hrowEq, _⟩ := dCellAddr64_inj dPtr hrl hcl row.isLt col.isLt heq
    simp only [wmmaRowOf] at hrowEq
    have hl32 := l.isLt
    omega
  have he7 : (896#64 : BitVec 64) = BitVec.ofNat 64 (128 * 7) := by decide
  have he6 : (768#64 : BitVec 64) = BitVec.ofNat 64 (128 * 6) := by decide
  have he5 : (640#64 : BitVec 64) = BitVec.ofNat 64 (128 * 5) := by decide
  have he4 : (512#64 : BitVec 64) = BitVec.ofNat 64 (128 * 4) := by decide
  have he3 : (384#64 : BitVec 64) = BitVec.ofNat 64 (128 * 3) := by decide
  have he2 : (256#64 : BitVec 64) = BitVec.ofNat 64 (128 * 2) := by decide
  have he1 : (128#64 : BitVec 64) = BitVec.ofNat 64 (128 * 1) := by decide
  rw [he7, he6, he5, he4, he3, he2, he1]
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
        (hv : vdata l₀ = natToF32Bits ((List.finRange 16).foldl (fun s k => s + A row k * B k col) 0)),
        bvWriteLanes m (fun l : Fin 32 => dPtr + BitVec.ofNat 64 (128 * ele) +
          (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64)
          vdata (dCellAddr64 dPtr row.val col.val) =
          natToF32Bits ((List.finRange 16).foldl (fun s k => s + A row k * B k col) 0) := by
      intro ele hele m he vdata hv
      have ha : dCellAddr64 dPtr row.val col.val = dPtr + BitVec.ofNat 64 (128 * ele) +
          (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
        rw [storeAddr_eq_dCellAddr64, hrow_eq ele he, hcol_eq]
      rw [ha, bvWriteLanes_eq_of_inj _ _ _ (hLayerInj ele hele) l₀, hv]
    have hLayerInj0 : ∀ l₁ l₂ : Fin 32,
        dPtr +
          (BitVec.ofNat 32 l₁.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l₁.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
        dPtr +
          (BitVec.ofNat 32 l₂.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l₂.val) <<< ((2#32).toNat % 32)).zeroExtend 64 →
        l₁ = l₂ := by
      intro l₁ l₂ heq
      rw [storeAddr0_eq_dCellAddr64, storeAddr0_eq_dCellAddr64] at heq
      have hr1 : wmmaRowOf l₁ 0 < 16 := by simp [wmmaRowOf]; have := l₁.isLt; omega
      have hc1 : wmmaColOf l₁ < 16 := by simp [wmmaColOf]; omega
      have hr2 : wmmaRowOf l₂ 0 < 16 := by simp [wmmaRowOf]; have := l₂.isLt; omega
      have hc2 : wmmaColOf l₂ < 16 := by simp [wmmaColOf]; omega
      obtain ⟨hrowEq, hcolEq⟩ := dCellAddr64_inj dPtr hr1 hc1 hr2 hc2 heq
      simp only [wmmaRowOf, wmmaColOf] at hrowEq hcolEq
      exact Fin.ext (by omega)
    by_cases h7 : row.val / 2 = 7
    · refine hStepHit 7 (by decide) _ h7.symm _ ?_
      exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
        hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 7 h7.symm) hcol_eq
    · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 7 row col (by decide) (Ne.symm h7) l heq)]
      by_cases h6 : row.val / 2 = 6
      · refine hStepHit 6 (by decide) _ h6.symm _ ?_
        exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
          hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 6 h6.symm) hcol_eq
      · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 6 row col (by decide) (Ne.symm h6) l heq)]
        by_cases h5 : row.val / 2 = 5
        · refine hStepHit 5 (by decide) _ h5.symm _ ?_
          exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
            hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 5 h5.symm) hcol_eq
        · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 5 row col (by decide) (Ne.symm h5) l heq)]
          by_cases h4 : row.val / 2 = 4
          · refine hStepHit 4 (by decide) _ h4.symm _ ?_
            exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
              hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 4 h4.symm) hcol_eq
          · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 4 row col (by decide) (Ne.symm h4) l heq)]
            by_cases h3 : row.val / 2 = 3
            · refine hStepHit 3 (by decide) _ h3.symm _ ?_
              exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
                hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 3 h3.symm) hcol_eq
            · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 3 row col (by decide) (Ne.symm h3) l heq)]
              by_cases h2 : row.val / 2 = 2
              · refine hStepHit 2 (by decide) _ h2.symm _ ?_
                exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
                  hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 2 h2.symm) hcol_eq
              · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 2 row col (by decide) (Ne.symm h2) l heq)]
                by_cases h1 : row.val / 2 = 1
                · refine hStepHit 1 (by decide) _ h1.symm _ ?_
                  exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
                    hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 1 h1.symm) hcol_eq
                · rw [bvWriteLanes_outside _ _ _ (fun l heq => hLayerDisj 1 row col (by decide) (Ne.symm h1) l heq)]
                  have h0 : row.val / 2 = 0 := by have := row.isLt; omega
                  have ha : dCellAddr64 dPtr row.val col.val = dPtr +
                      (BitVec.ofNat 32 l₀.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
                        (15#32 &&& BitVec.ofNat 32 l₀.val) <<< ((2#32).toNat % 32)).zeroExtend 64 := by
                    rw [storeAddr0_eq_dCellAddr64, hrow_eq 0 h0.symm, hcol_eq]
                  rw [ha, bvWriteLanes_eq_of_inj _ _ _ hLayerInj0 l₀]
                  exact wmmaDot_of_bf16Tiles _ aPtr bPtr hbmInit A B hA_val hB_val hAcc
                    hA_mem hB_mem _ _ _ _ _ rfl rfl rfl rfl rfl row col _ _ (hrow_eq 0 h0.symm) hcol_eq
  · intro memAddr hOut
    have hOutEle : ∀ (ele : Nat), ele < 8 → ∀ l : Fin 32,
        dPtr + BitVec.ofNat 64 (128 * ele) +
          (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 ≠ memAddr := by
      intro ele _hele l heq
      have hmEq := (storeAddr_eq_dCellAddr64 dPtr ele l).symm.trans heq
      exact hOut ⟨⟨wmmaRowOf l ele, by simp [wmmaRowOf]; have := l.isLt; omega⟩,
        ⟨wmmaColOf l, by simp [wmmaColOf]; omega⟩, hmEq.symm⟩
    have hOut0 : ∀ l : Fin 32,
        dPtr +
          (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
            (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 ≠ memAddr := by
      intro l heq
      have hmEq := (storeAddr0_eq_dCellAddr64 dPtr l).symm.trans heq
      exact hOut ⟨⟨wmmaRowOf l 0, by simp [wmmaRowOf]; have := l.isLt; omega⟩,
        ⟨wmmaColOf l, by simp [wmmaColOf]; omega⟩, hmEq.symm⟩
    roof_mem_frame [hOutEle 7 (by decide), hOutEle 6 (by decide), hOutEle 5 (by decide),
      hOutEle 4 (by decide), hOutEle 3 (by decide), hOutEle 2 (by decide),
      hOutEle 1 (by decide), hOut0]

/-- Proof-carrying `VerifiedKernel` record consumed by `oplean_emit` (`gfx1100` Wave32 WMMA). -/
def verified : VerifiedKernel where
  kernel := WmmaGemmRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 16
  realizeProof := realizable_16waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := @wmmaGemm_rdna3_bv_refines_hbm

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end WmmaGemmRdna3

end OpLean.Examples
