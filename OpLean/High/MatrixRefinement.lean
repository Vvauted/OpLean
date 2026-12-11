/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.Refinement

/-!
# Automated Matrix & Double-Buffered Tensor-Core Refinement (`OpLean.High.MatrixRefinement`)

Separates mathematical matrix-kernel proofs (`HMatrixExecWP` + `wmmaStep_nat_acc`) from the
low-level RDNA3 (`gfx1100`) bit-vector lowering and hardware schedule (`BvCfgExec`):
1. **Pure XOR-Swizzled LDS & Tile Addressing**: proves `matSmemWriteOff_inj`,
   `matSmemFragOff_eq_writeOff`, exact fragment recovery (`stageToSmemLds_read_frag`), and
   cross-stage disjointness (`stageToSmemLds_outside`).
2. **Wave32 Register & Pipeline Correspondence (`HMatrixState`, `HMatrixMatchesBv`)**:
   tracks `v[0]`, `v[8..]` (`TileReg.vec` & `TileReg.acc`), 2D `s[2..3]` (`wgX`, `wgY`),
   kernarg pointers/scalar parameters (`s[4..35]`), and double-buffered loop counters
   (`s[40..75]`) through `emitAbiLoadPrologue`, `ldsTileInit`, and `collectPipelinedLoopInit`.
3. **Zero-Boilerplate Top-Level Refinement (`lowerHKernel_matrix_refines_bvCfgExec_wp`)**:
   automatically discharges AMDHSA ABI setup, `pingPong` pipelined loops, XOR-swizzled
   `.ldsWrite`/`.ldsRead`, `emitMatrixTileAddr`/`.globalLoad`, `.wmma`, `.globalStore` tile
   writeback, and `insertAutoSync` waits down to `BvCfgExec`.
4. **Exact BF16 WMMA Numerical Bridge (`wmmaStep_nat_acc`)**: lifts bit-accurate
   `v_wmma_f32_16x16x16_bf16` execution directly to `Fin 16` inner products via
   `WmmaIntExact`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Pure Address Maps, VGPR Bank Spans & XOR-Swizzle Bijection
-- ===========================================================================

/-- Base VGPR index on `"gfx1100"` (`v[16 + 8*(id%28)]` for accumulators, `v[8 + 4*(id%40)]` for vectors). -/
@[inline] def tileRegBase (tr : TileReg) : Nat :=
  if tr.isAccum then regMapAccBase + 8 * (tr.id % regMapAccSlots) else regMapVecBase + 4 * (tr.id % regMapVecSlots)

omit [OpLean.Lang.HwFp] in
lemma tileRegBase_eq_phys (tr : TileReg) :
    (physTileReg "gfx1100" tr).base = tileRegBase tr := by
  cases ha : tr.isAccum <;> simp [physTileReg, tileRegBase, ha, GRegSpan.v]

omit [OpLean.Lang.HwFp] in
lemma tileRegBase_ge8 (tr : TileReg) : 8 ≤ tileRegBase tr := by
  cases ha : tr.isAccum <;> simp [tileRegBase, ha]; all_goals omega

/-- Pure multi-lane VGPR span write over `vregs : Fin 32 → Nat → BitVec 32`. -/
def hWriteSpan (vregs : Fin 32 → Nat → BitVec 32) (base count : Nat)
    (vals : Fin 32 → Nat → BitVec 32) : Fin 32 → Nat → BitVec 32 :=
  (List.range count).foldl
    (fun cur d => bvSetLaneReg cur (base + d) (fun l => vals l d))
    vregs

omit [OpLean.Lang.HwFp] in
lemma hWriteSpan_zero (vregs : Fin 32 → Nat → BitVec 32) (base : Nat)
    (vals : Fin 32 → Nat → BitVec 32) :
    hWriteSpan vregs base 0 vals = vregs := rfl

omit [OpLean.Lang.HwFp] in
private lemma hWriteSpan_fold_lt {W : Nat} (xs : List Nat) (vregs : Fin W → Nat → BitVec 32)
    (base : Nat) (vals : Fin W → Nat → BitVec 32) {l : Fin W} {r : Nat}
    (hr : ∀ d ∈ xs, r ≠ base + d) :
    xs.foldl (fun cur d => bvSetLaneReg cur (base + d) (fun l' => vals l' d)) vregs l r =
      vregs l r := by
  induction xs generalizing vregs with
  | nil => rfl
  | cons d rest ih =>
      simp only [List.foldl_cons]
      rw [ih _ (fun d' hd' => hr d' (List.mem_cons_of_mem d hd'))]
      exact bvSetLaneReg_of_ne vregs (fun l' => vals l' d) (hr d List.mem_cons_self) l

omit [OpLean.Lang.HwFp] in
@[simp] lemma hWriteSpan_lt (vregs : Fin 32 → Nat → BitVec 32) {base count r : Nat}
    {vals : Fin 32 → Nat → BitVec 32} (l : Fin 32) (hr : r < base) :
    hWriteSpan vregs base count vals l r = vregs l r :=
  hWriteSpan_fold_lt (List.range count) vregs base vals (fun _ _ => by omega)

omit [OpLean.Lang.HwFp] in
@[simp] lemma hWriteSpan_ge (vregs : Fin 32 → Nat → BitVec 32) {base count r : Nat}
    {vals : Fin 32 → Nat → BitVec 32} (l : Fin 32) (hr : base + count ≤ r) :
    hWriteSpan vregs base count vals l r = vregs l r :=
  hWriteSpan_fold_lt (List.range count) vregs base vals fun d hd => by
    simp only [List.mem_range] at hd; omega

omit [OpLean.Lang.HwFp] in
private lemma hWriteSpan_fold_in {W : Nat} (xs : List Nat) (vregs : Fin W → Nat → BitVec 32)
    (base : Nat) (vals : Fin W → Nat → BitVec 32) (l : Fin W) {d : Nat}
    (hnodup : xs.Nodup) (hd : d ∈ xs) :
    xs.foldl (fun cur k => bvSetLaneReg cur (base + k) (fun l' => vals l' k)) vregs l (base + d) =
      vals l d := by
  induction xs generalizing vregs with
  | nil => simp at hd
  | cons k rest ih =>
      simp only [List.foldl_cons, List.nodup_cons, List.mem_cons] at hnodup hd ⊢
      rcases hd with rfl | hrest
      · rw [hWriteSpan_fold_lt rest _ base vals (fun k' hk' => by
          intro heq
          have hkeq : k' = d := by omega
          exact hnodup.1 (hkeq ▸ hk'))]
        exact bvSetLaneReg_same vregs (base + d) _ l
      · exact ih _ hnodup.2 hrest

omit [OpLean.Lang.HwFp] in
@[simp] lemma hWriteSpan_in (vregs : Fin 32 → Nat → BitVec 32) {base count d : Nat}
    {vals : Fin 32 → Nat → BitVec 32} (l : Fin 32) (hd : d < count) :
    hWriteSpan vregs base count vals l (base + d) = vals l d :=
  hWriteSpan_fold_in (List.range count) vregs base vals l List.nodup_range (List.mem_range.mpr hd)

omit [OpLean.Lang.HwFp] in
lemma bvWriteSpanDwords_vgpr_eq {W : Nat} (st : BvWaveState W) (base : Nat)
    (vals : Fin W → Nat → BitVec 32) :
    ∀ ks : List Nat,
      let stF := ks.foldl (fun cur d =>
        { cur with vgprs := bvSetLaneReg cur.vgprs (base + d) (fun l => vals l d) }) st
      stF.hbm = st.hbm ∧ stF.lds = st.lds ∧ stF.kernarg = st.kernarg ∧
      stF.sgprs = st.sgprs ∧ stF.agprs = st.agprs ∧ stF.scc = st.scc ∧
      stF.vgprs = ks.foldl (fun cur d => bvSetLaneReg cur (base + d) (fun l => vals l d)) st.vgprs
  | [] => ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  | d :: rest => bvWriteSpanDwords_vgpr_eq
      { st with vgprs := bvSetLaneReg st.vgprs (base + d) (fun l => vals l d) } base vals rest

omit [OpLean.Lang.HwFp] in
lemma bvWriteSpanDwords_vgpr_summary (st : BvWaveState 32) (base count : Nat)
    (vals : Fin 32 → Nat → BitVec 32) :
    let stF := bvWriteSpanDwords st (GRegSpan.v base count) count vals
    stF.hbm = st.hbm ∧ stF.lds = st.lds ∧ stF.kernarg = st.kernarg ∧
    stF.sgprs = st.sgprs ∧ stF.agprs = st.agprs ∧ stF.scc = st.scc ∧
    stF.vgprs = hWriteSpan st.vgprs base count vals := by
  simpa [bvWriteSpanDwords, GRegSpan.v, hWriteSpan] using
    bvWriteSpanDwords_vgpr_eq st base vals (List.range count)

/-- Global HBM byte offset for lane `l : Fin 32` reading one 16B chunk (`4` BF16 pairs)
of a row-major `16×16` BF16 tile `(tileRow = wg, tileCol = kTile)` with stride `ld`. -/
@[inline] def matTileByteOff (wg kTile ld : Nat) (l : Fin 32) : Nat :=
  2 * ((16 * wg + l.val / 2) * ld + (16 * kTile + (l.val % 2) * 8))

/-- Global HBM byte offset for lane `l : Fin 32` storing element `ele < 8` of a `16×16` FP32
WMMA accumulator tile `(wgY, wgX)` with stride `ld`. -/
@[inline] def matStoreByteOff (wgX wgY ld ele : Nat) (l : Fin 32) : Nat :=
  4 * ((16 * wgY + wmmaRowOf l ele) * ld + (16 * wgX + wmmaColOf l))

/-- XOR-swizzled LDS byte offset written by lane `l : Fin 32` during `stageToSmem .b128`. -/
@[inline] def matSmemWriteOff (l : Fin 32) : Nat :=
  (l.val / 2) * 32 + ((l.val % 2) ^^^ ((l.val / 2) % 2)) * 16

/-- XOR-swizzled LDS byte offset read by lane `l : Fin 32` for fragment half `hb ∈ {0, 1}`. -/
@[inline] def matSmemFragOff (hb : Nat) (l : Fin 32) : Nat :=
  (l.val % 16) * 32 + ((hb % 2) ^^^ ((l.val % 16) % 2)) * 16

omit [OpLean.Lang.HwFp] in
private lemma xor_lt2 (a b : Nat) (ha : a < 2) (hb : b < 2) : a ^^^ b < 2 := by
  have ha01 : a = 0 ∨ a = 1 := by omega
  have hb01 : b = 0 ∨ b = 1 := by omega
  rcases ha01 with rfl | rfl <;> rcases hb01 with rfl | rfl <;> decide

omit [OpLean.Lang.HwFp] in
lemma matSmemWriteOff_inj (stageOff : Nat) :
    ∀ l₁ l₂ : Fin 32, ∀ d₁ d₂ : Nat, d₁ < 4 → d₂ < 4 →
      stageOff + matSmemWriteOff l₁ + 4 * d₁ = stageOff + matSmemWriteOff l₂ + 4 * d₂ →
      l₁ = l₂ ∧ d₁ = d₂ := by
  intro l₁ l₂ d₁ d₂ hd1 hd2 hEq
  have hx1 : (l₁.val % 2) ^^^ ((l₁.val / 2) % 2) < 2 :=
    xor_lt2 _ _ (Nat.mod_lt _ (by decide : 0 < 2)) (Nat.mod_lt _ (by decide : 0 < 2))
  have hx2 : (l₂.val % 2) ^^^ ((l₂.val / 2) % 2) < 2 :=
    xor_lt2 _ _ (Nat.mod_lt _ (by decide : 0 < 2)) (Nat.mod_lt _ (by decide : 0 < 2))
  simp only [matSmemWriteOff] at hEq
  have hRow : l₁.val / 2 = l₂.val / 2 := by omega
  have hCol : (l₁.val % 2) ^^^ ((l₁.val / 2) % 2) = (l₂.val % 2) ^^^ ((l₂.val / 2) % 2) := by
    omega
  have hD : d₁ = d₂ := by omega
  have hMod : l₁.val % 2 = l₂.val % 2 := by
    rw [hRow] at hCol
    have h1 : l₁.val % 2 = 0 ∨ l₁.val % 2 = 1 := Nat.mod_two_eq_zero_or_one l₁.val
    have h2 : l₂.val % 2 = 0 ∨ l₂.val % 2 = 1 := Nat.mod_two_eq_zero_or_one l₂.val
    have hr : (l₂.val / 2) % 2 = 0 ∨ (l₂.val / 2) % 2 = 1 := Nat.mod_two_eq_zero_or_one (l₂.val / 2)
    rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2 <;> rcases hr with hr | hr <;>
      simp_all <;> revert hCol <;> decide
  exact ⟨Fin.ext (by omega), hD⟩

omit [OpLean.Lang.HwFp] in
lemma matSmemFragOff_eq_writeOff (hb : Nat) (l : Fin 32) :
    matSmemFragOff hb l = matSmemWriteOff ⟨2 * (l.val % 16) + hb % 2, by omega⟩ := by
  simp only [matSmemFragOff, matSmemWriteOff]
  have hdiv : (2 * (l.val % 16) + hb % 2) / 2 = l.val % 16 := by omega
  have hmod : (2 * (l.val % 16) + hb % 2) % 2 = hb % 2 := by omega
  rw [hdiv, hmod]

/-- Pure functional effect of `stageToSmem smemId src stageIdx .b128` (`16×16` BF16 XOR-swizzled). -/
def stageToSmemLds (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin 32 → Nat → BitVec 32) : Nat → BitVec 32 :=
  bvWriteLanesNatWidth .b128 lds0 (fun l => stageOff + matSmemWriteOff l) srcVals

omit [OpLean.Lang.HwFp] in
lemma stageToSmemLds_read_frag (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin 32 → Nat → BitVec 32) (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) :
    stageToSmemLds lds0 stageOff srcVals (stageOff + matSmemFragOff hb l + 4 * d) =
      srcVals ⟨2 * (l.val % 16) + hb % 2, by omega⟩ d := by
  rw [matSmemFragOff_eq_writeOff hb l]
  exact bvWriteLanesNatWidth_b128_eq_of_inj lds0 _ srcVals (matSmemWriteOff_inj stageOff) _ hd

omit [OpLean.Lang.HwFp] in
lemma stageToSmemLds_outside (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin 32 → Nat → BitVec 32) {a : Nat}
    (hout : a < stageOff ∨ stageOff + 512 ≤ a) :
    stageToSmemLds lds0 stageOff srcVals a = lds0 a := by
  refine bvWriteLanesNatWidth_outside .b128 lds0 _ srcVals fun l d hd => ?_
  have hl := l.isLt
  have hx : (l.val % 2) ^^^ ((l.val / 2) % 2) < 2 :=
    xor_lt2 _ _ (Nat.mod_lt _ (by decide : 0 < 2)) (Nat.mod_lt _ (by decide : 0 < 2))
  have hd4 : d < 4 := hd
  simp only [matSmemWriteOff]
  omega

/-- Pure functional effect of one `.globalStore .b32` element step inside `storeMatrixTile`. -/
def matStoreEleHbm (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld ele : Nat) (accVal : Fin 32 → BitVec 32) : BitVec 64 → BitVec 32 :=
  bvWriteLanesWidth .b32 hbm
    (fun l => ptr + BitVec.ofNat 64 (matStoreByteOff wgX wgY ld ele l))
    (fun l _ => accVal l)

/-- Pure functional HBM update of a full `16×16` FP32 `storeMatrixTile`. -/
def matStoreHbm (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (accVals : Fin 32 → Nat → BitVec 32) : BitVec 64 → BitVec 32 :=
  (List.range 8).foldl
    (fun cur ele => matStoreEleHbm cur ptr wgX wgY ld ele (fun l => accVals l ele))
    hbm

omit [OpLean.Lang.HwFp] in
private lemma bv64_add_ofNat_inj {base : BitVec 64} {a b : Nat}
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (heq : base + BitVec.ofNat 64 a = base + BitVec.ofNat 64 b) : a = b := by
  have hs : BitVec.ofNat 64 a = BitVec.ofNat 64 b := by
    have hsub := congrArg (fun x => x - base) heq
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using hsub
  have hto := congrArg BitVec.toNat hs
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hto
  exact hto

omit [OpLean.Lang.HwFp] in
private lemma matStoreByteOff_inj (wgX wgY ld : Nat) (hLd : 16 ≤ ld)
    (hBound : 4 * ((16 * wgY + 16) * ld + (16 * wgX + 16)) < 2 ^ 32)
    {e₁ e₂ : Nat} (he1 : e₁ < 8) (he2 : e₂ < 8) (l₁ l₂ : Fin 32)
    (heq : matStoreByteOff wgX wgY ld e₁ l₁ = matStoreByteOff wgX wgY ld e₂ l₂) :
    e₁ = e₂ ∧ l₁ = l₂ := by
  simp only [matStoreByteOff, wmmaRowOf, wmmaColOf] at heq
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hCol1 : l₁.val % 16 < ld := by omega
  have hCol2 : l₂.val % 16 < ld := by omega
  have hDiv1 : 16 * wgX + l₁.val % 16 < 2 ^ 32 := by omega
  have hRowDiff : 16 * wgY + (2 * e₁ + l₁.val / 16) = 16 * wgY + (2 * e₂ + l₂.val / 16) := by
    by_cases hlt : 2 * e₁ + l₁.val / 16 = 2 * e₂ + l₂.val / 16
    · omega
    · exfalso
      rcases lt_or_gt_of_ne hlt with h12 | h21
      · have hle : 16 * wgY + (2 * e₁ + l₁.val / 16) + 1 ≤ 16 * wgY + (2 * e₂ + l₂.val / 16) :=
          by omega
        have hmul := Nat.mul_le_mul_right ld hle
        rw [Nat.add_mul, Nat.one_mul] at hmul
        omega
      · have hle : 16 * wgY + (2 * e₂ + l₂.val / 16) + 1 ≤ 16 * wgY + (2 * e₁ + l₁.val / 16) :=
          by omega
        have hmul := Nat.mul_le_mul_right ld hle
        rw [Nat.add_mul, Nat.one_mul] at hmul
        omega
  have hR : 2 * e₁ + l₁.val / 16 = 2 * e₂ + l₂.val / 16 := by omega
  have hE : e₁ = e₂ := by omega
  have hLdiv : l₁.val / 16 = l₂.val / 16 := by omega
  have hLmod : l₁.val % 16 = l₂.val % 16 := by rw [hRowDiff] at heq; omega
  exact ⟨hE, Fin.ext (by omega)⟩

omit [OpLean.Lang.HwFp] in
private lemma matStoreEleHbm_outside (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld ele : Nat) (accVal : Fin 32 → BitVec 32) {a : BitVec 64}
    (hout : ∀ l : Fin 32, ptr + BitVec.ofNat 64 (matStoreByteOff wgX wgY ld ele l) ≠ a) :
    matStoreEleHbm hbm ptr wgX wgY ld ele accVal a = hbm a := by
  unfold matStoreEleHbm
  apply bvWriteLanesWidth_outside .b32
  intro l d hd
  have hd0 : d = 0 := by simpa [GWidth.dwords] using hd
  subst hd0
  simpa using hout l

omit [OpLean.Lang.HwFp] in
private lemma matStoreEleHbm_at (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld ele : Nat) (hLd : 16 ≤ ld)
    (hBound : 4 * ((16 * wgY + 16) * ld + (16 * wgX + 16)) < 2 ^ 32)
    (he : ele < 8) (accVal : Fin 32 → BitVec 32) (l : Fin 32) :
    matStoreEleHbm hbm ptr wgX wgY ld ele accVal
      (ptr + BitVec.ofNat 64 (matStoreByteOff wgX wgY ld ele l)) = accVal l := by
  unfold matStoreEleHbm bvWriteLanesWidth
  simp only [GWidth.dwords, List.range_one, List.foldl_cons, List.foldl_nil,
    Nat.mul_zero, BitVec.add_zero]
  refine bvWriteLanes_eq_of_inj hbm _ accVal ?_ l
  intro l₁ l₂ hEq
  have hm1 : matStoreByteOff wgX wgY ld ele l₁ < 2 ^ 64 := by
    simp only [matStoreByteOff, wmmaRowOf, wmmaColOf]
    have := l₁.isLt
    have h32 : 4 * ((16 * wgY + (2 * ele + l₁.val / 16)) * ld + (16 * wgX + l₁.val % 16)) < 2 ^ 32 := by
      have hm := Nat.mul_le_mul_right ld (show 16 * wgY + (2 * ele + l₁.val / 16) ≤ 16 * wgY + 16 by omega)
      omega
    exact lt_trans h32 (by decide)
  have hm2 : matStoreByteOff wgX wgY ld ele l₂ < 2 ^ 64 := by
    simp only [matStoreByteOff, wmmaRowOf, wmmaColOf]
    have := l₂.isLt
    have h32 : 4 * ((16 * wgY + (2 * ele + l₂.val / 16)) * ld + (16 * wgX + l₂.val % 16)) < 2 ^ 32 := by
      have hm := Nat.mul_le_mul_right ld (show 16 * wgY + (2 * ele + l₂.val / 16) ≤ 16 * wgY + 16 by omega)
      omega
    exact lt_trans h32 (by decide)
  exact (matStoreByteOff_inj wgX wgY ld hLd hBound he he l₁ l₂ (bv64_add_ofNat_inj hm1 hm2 hEq)).2

omit [OpLean.Lang.HwFp] in
theorem matStoreHbm_in_tile (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (hLd : 16 ≤ ld)
    (hBound : 4 * ((16 * wgY + 16) * ld + (16 * wgX + 16)) < 2 ^ 32)
    (accVals : Fin 32 → Nat → BitVec 32) {r c : Nat} (hr : r < 16) (hc : c < 16) :
    matStoreHbm hbm ptr wgX wgY ld accVals
      (ptr + BitVec.ofNat 64 (4 * ((16 * wgY + r) * ld + (16 * wgX + c)))) =
      accVals ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) := by
  let lTarget : Fin 32 := ⟨(r % 2) * 16 + c, by omega⟩
  let eTarget : Nat := r / 2
  have heTarget : eTarget < 8 := by omega
  have hOffEq : matStoreByteOff wgX wgY ld eTarget lTarget =
      4 * ((16 * wgY + r) * ld + (16 * wgX + c)) := by
    simp [matStoreByteOff, wmmaRowOf, wmmaColOf, lTarget, eTarget,
      show (r % 2 * 16 + c) / 16 = r % 2 by omega,
      show (r % 2 * 16 + c) % 16 = c by omega,
      show 2 * (r / 2) + r % 2 = r by omega]
  rw [← hOffEq]
  have hTargetLt : matStoreByteOff wgX wgY ld eTarget lTarget < 2 ^ 64 := by
    rw [hOffEq]
    have hm := Nat.mul_le_mul_right ld (show 16 * wgY + r ≤ 16 * wgY + 16 by omega)
    exact lt_trans (by omega) (by decide : 2 ^ 32 < 2 ^ 64)
  have hstep : ∀ xs : List Nat, xs.Nodup → (∀ x ∈ xs, x < 8) →
      ∀ cur : BitVec 64 → BitVec 32,
        let f := xs.foldl (fun c ele => matStoreEleHbm c ptr wgX wgY ld ele (fun l => accVals l ele)) cur
        if eTarget ∈ xs then f (ptr + BitVec.ofNat 64 (matStoreByteOff wgX wgY ld eTarget lTarget)) = accVals lTarget eTarget
        else f (ptr + BitVec.ofNat 64 (matStoreByteOff wgX wgY ld eTarget lTarget)) =
          cur (ptr + BitVec.ofNat 64 (matStoreByteOff wgX wgY ld eTarget lTarget)) := by
    intro xs hnd hlt cur
    induction xs generalizing cur with
    | nil => simp
    | cons e rest ih =>
        simp only [List.foldl_cons, List.nodup_cons, List.mem_cons] at hnd hlt ⊢
        have ih' := ih hnd.2 (fun y hy => hlt y (Or.inr hy))
          (matStoreEleHbm cur ptr wgX wgY ld e (fun l => accVals l e))
        by_cases hm : eTarget ∈ rest
        · simp [hm] at ih' ⊢
          exact ih'
        · have hnot : eTarget ∈ rest ↔ False := ⟨fun h => hm h, False.elim⟩
          simp only [hm, ↓reduceIte] at ih'
          by_cases heq : eTarget = e
          · subst heq
            simp only [true_or, hm, ↓reduceIte]
            rw [ih', matStoreEleHbm_at _ ptr wgX wgY ld eTarget hLd hBound heTarget]
          · simp only [heq, hm, or_self, ↓reduceIte]
            rw [ih']
            apply matStoreEleHbm_outside
            intro l hAddrEq
            have hlLt : matStoreByteOff wgX wgY ld e l < 2 ^ 64 := by
              simp only [matStoreByteOff, wmmaRowOf, wmmaColOf]
              have := l.isLt
              have hle := hlt e (Or.inl rfl)
              have hmul := Nat.mul_le_mul_right ld (show 16 * wgY + (2 * e + l.val / 16) ≤ 16 * wgY + 16 by omega)
              exact lt_trans (by omega) (by decide : 2 ^ 32 < 2 ^ 64)
            have hinj := matStoreByteOff_inj wgX wgY ld hLd hBound (hlt e (Or.inl rfl)) heTarget l lTarget
              (bv64_add_ofNat_inj hlLt hTargetLt hAddrEq)
            exact heq hinj.1.symm
  have hFull := hstep (List.range 8) List.nodup_range (fun x hx => List.mem_range.mp hx) hbm
  simpa [matStoreHbm, List.mem_range.mpr heTarget] using hFull

omit [OpLean.Lang.HwFp] in
theorem matStoreHbm_outside (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (accVals : Fin 32 → Nat → BitVec 32) {a : BitVec 64}
    (hout : ∀ r c : Nat, r < 16 → c < 16 →
      ptr + BitVec.ofNat 64 (4 * ((16 * wgY + r) * ld + (16 * wgX + c))) ≠ a) :
    matStoreHbm hbm ptr wgX wgY ld accVals a = hbm a := by
  have hstep : ∀ xs : List Nat, (∀ x ∈ xs, x < 8) → ∀ cur : BitVec 64 → BitVec 32,
      cur a = hbm a →
      xs.foldl (fun c ele => matStoreEleHbm c ptr wgX wgY ld ele (fun l => accVals l ele)) cur a =
        hbm a := by
    intro xs hlt cur hcur
    induction xs generalizing cur with
    | nil => exact hcur
    | cons e rest ih =>
        simp only [List.foldl_cons]
        apply ih (fun y hy => hlt y (List.mem_cons_of_mem e hy))
        rw [matStoreEleHbm_outside cur ptr wgX wgY ld e _ (fun l => ?_), hcur]
        have := l.isLt
        have he := hlt e List.mem_cons_self
        simpa [matStoreByteOff, wmmaRowOf, wmmaColOf] using
          hout (2 * e + l.val / 16) (l.val % 16) (by omega) (by omega)
  exact hstep (List.range 8) (fun x hx => List.mem_range.mp hx) hbm rfl

-- ===========================================================================
-- 2. Wave32 Matrix State, Hardware Correspondence & `HMatrixExecWP`
-- ===========================================================================

/-- Pure 16×16×16 BF16->FP32 WMMA step on `vregs : Fin 32 → Nat → BitVec 32`. -/
def wmmaTileStep (vregs : Fin 32 → Nat → BitVec 32) (srcA srcB accSrc : TileReg) :
    Fin 32 → Nat → BitVec 32 :=
  fun l ele =>
    let row := wmmaRowOf l ele
    let col := wmmaColOf l
    let aRow : Fin 16 → BitVec 16 := fun k => wmmaExtractBf16 vregs row (8 + 4 * (srcA.id % 40)) k.val
    let bCol : Fin 16 → BitVec 16 := fun k => wmmaExtractBf16 vregs col (8 + 4 * (srcB.id % 40)) k.val
    let acc := vregs l (tileRegBase accSrc + ele)
    HwFp.wmmaDot aRow bCol acc

/-- Logical execution state for high-level `"gfx1100"` matrix/tensor-core kernels (`W = 32`). -/
structure HMatrixState where
  hbm : BitVec 64 → BitVec 32
  lds : Nat → BitVec 32
  wgX : Nat
  wgY : Nat
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  loopIters : Nat → BitVec 32
  loopLims : Nat → BitVec 32
  vregs : Fin 32 → Nat → BitVec 32

@[inline] def HMatrixState.readTile (st : HMatrixState) (tr : TileReg) (l : Fin 32) (d : Nat) :
    BitVec 32 :=
  st.vregs l (tileRegBase tr + d)

@[inline] def HMatrixState.writeTile (st : HMatrixState) (tr : TileReg) (count : Nat)
    (vals : Fin 32 → Nat → BitVec 32) : HMatrixState :=
  { st with vregs := hWriteSpan st.vregs (tileRegBase tr) count vals }

/-- Hardware-to-logical invariant on `BvWaveState 32` for matrix & double-buffered pipelines. -/
structure HMatrixMatchesBv (hk : HKernel) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (hst : HMatrixState) (bv : BvWaveState 32) : Prop where
  hbm_eq : bv.hbm = hst.hbm
  lds_eq : bv.lds = hst.lds
  wgX_eq : bv.sgprs 2 = BitVec.ofNat 32 hst.wgX
  wgY_eq : bv.sgprs 3 = BitVec.ofNat 32 hst.wgY
  ptrs_eq : ∀ idx, idx < hk.tensors.length →
    bvAddr64 (bv.sgprs (physPtrSaddr idx)) (bv.sgprs (physPtrSaddr idx + 1)) = ptrs idx
  u32s_eq : ∀ j, j < hk.u32Params.length → bv.sgprs (20 + j) = u32s j
  loopIters_eq : ∀ id, id < regMapLoopSlots → bv.sgprs (physLoopIterSgpr id) = hst.loopIters id
  loopLims_eq : ∀ id, id < regMapLoopSlots → bv.sgprs (physLoopLimSgpr id) = hst.loopLims id
  lane_eq : ∀ l : Fin 32, bv.vgprs l 0 = BitVec.ofNat 32 l.val
  vregs_eq : ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv.vgprs l r = hst.vregs l r
  ptrs_st : hst.ptrs = ptrs
  u32s_st : hst.u32s = u32s

/-- Structural decidable precondition on `HStmt` for automated matrix/double-buffer refinement. -/
def HStmt.wfMatRef (ptrLen u32Len : Nat) (smems : List SmemTileSpec)
    (allowPipelined : Bool := true) : HStmt → Bool
  | .skip | .syncThreads => true
  | .seq a b => a.wfMatRef ptrLen u32Len smems allowPipelined &&
      b.wfMatRef ptrLen u32Len smems allowPipelined
  | .parGrid _ dims waves body =>
      waves == 1 && dims.length ≥ 2 && body.wfMatRef ptrLen u32Len smems allowPipelined
  | .tileZero dst =>
      if dst.isAccum then dst.id < regMapAccSlots else dst.id < regMapVecSlots
  | .loadMatrixTile dst tid ldParamId iterId iterScale iterBias _ _ _ width layout =>
      !dst.isAccum && dst.id < regMapVecSlots && dst.dwords == 4 &&
      width == .b128 && tid < ptrLen && ldParamId < u32Len &&
      iterId < regMapLoopSlots && iterBias < 2048 &&
      (iterScale == 0 || (iterScale ≤ 64 && iterBias < 65536)) &&
      layout == {}
  | .stageToSmem smemId src _ width =>
      let spec := lookupSmemTile smems smemId
      !src.isAccum && src.id < regMapVecSlots && src.dwords ≥ 4 &&
      width == .b128 && spec.rows == 16 && spec.cols == 16 && spec.elemBytes == 2 &&
      spec.waveSlices ≤ 1 && spec.usesMatrixFragLayout width
  | .loadFromSmem dst smemId _ width waveSel =>
      let spec := lookupSmemTile smems smemId
      !dst.isAccum && dst.id < regMapVecSlots && dst.dwords == 8 &&
      width == .b128 && spec.rows == 16 && spec.cols == 16 && spec.elemBytes == 2 &&
      spec.waveSlices ≤ 1 && waveSel == .single && spec.usesMatrixFragLayout width
  | .tileContract accDst srcA srcB accSrc kind =>
      match kind with
      | .wmmaBf16 16 16 16 _ =>
          accDst.isAccum && accDst.id < regMapAccSlots &&
          accSrc.isAccum && accSrc.id < regMapAccSlots &&
          !srcA.isAccum && srcA.id < regMapVecSlots &&
          !srcB.isAccum && srcB.id < regMapVecSlots
      | _ => false
  | .storeMatrixTile srcAcc tid ldParamId _ _ _ layout =>
      srcAcc.isAccum && srcAcc.id < regMapAccSlots && tid < ptrLen && ldParamId < u32Len &&
      layout == { elemBytes := 4 }
  | .pipelinedLoop _ iterId halfTrips prolog s0 s1 epilog =>
      let tripsOk :=
        match halfTrips with
        | .const n => decide (n < 32768)
        | .param nm => u32Len > 0 && !nm.isEmpty
        | _ => false
      allowPipelined && iterId < regMapLoopSlots && tripsOk &&
      prolog.wfMatRef ptrLen u32Len smems false &&
      s0.wfMatRef ptrLen u32Len smems false &&
      s1.wfMatRef ptrLen u32Len smems false &&
      epilog.wfMatRef ptrLen u32Len smems false
  | _ => false

/-- Decidable kernel-level precondition for automated bit-exact RDNA3 WMMA/double-buffer refinement. -/
def HKernel.wfForMatrixRefinement (hk : HKernel) : Bool :=
  hk.arch == "gfx1100" &&
  hk.ctaThreads == 32 &&
  hk.blockDim == (32, 1, 1) &&
  hk.tensors.length ≤ regMapPtrSlots &&
  hk.u32Params.length ≤ regMapU32Slots &&
  (buildAbiConfig hk).enableWgIdX &&
  (buildAbiConfig hk).enableWgIdY &&
  (match hk.body with
   | .parGrid _ dims waves _ => waves == 1 && dims.length ≥ 2
   | _ => false) &&
  hk.body.wfMatRef hk.tensors.length hk.u32Params.length hk.smemTiles true &&
  hk.hoistMatrixAddrs.isNone

/-- Computes post-prologue initial loop limits from `collectPipelinedLoopInit`. -/
def evalPipelinedLoopLim (u32Params : List String) (u32s : Nat → BitVec 32) (trips : GDimExpr) :
    BitVec 32 :=
  match trips with
  | .const n => BitVec.ofNat 32 n
  | .param nm =>
      match findParamIdx? u32Params nm with
      | some j => u32s (j % 16)
      | none => 1#32
  | _ => 1#32

def collectPipelinedLoopLims (u32Params : List String) (u32s : Nat → BitVec 32) :
    HStmt → (Nat → BitVec 32) → (Nat → BitVec 32)
  | .pipelinedLoop _ iterId halfTrips _ _ _ _, lims =>
      bvSetIdx lims (iterId % 18) (evalPipelinedLoopLim u32Params u32s halfTrips)
  | .parGrid _ _ _ body, lims | .forLoop _ _ _ body, lims =>
      collectPipelinedLoopLims u32Params u32s body lims
  | .seq a b, lims | .condBranch _ _ a b, lims =>
      collectPipelinedLoopLims u32Params u32s b (collectPipelinedLoopLims u32Params u32s a lims)
  | _, lims => lims

/-- Weakest-precondition operational semantics for high-level matrix & tensor-core `HKernel`s. -/
inductive HMatrixExecWP (hk : HKernel) : HStmt → HMatrixState → (HMatrixState → Prop) → Prop where
  | skip (st : HMatrixState) {Q} : Q st → HMatrixExecWP hk .skip st Q
  | syncThreads (st : HMatrixState) {Q} : Q st → HMatrixExecWP hk .syncThreads st Q
  | mono {s st P Q} :
      HMatrixExecWP hk s st P → (∀ st', P st' → Q st') → HMatrixExecWP hk s st Q
  | seq {s₁ s₂ st} (P Q : HMatrixState → Prop) :
      HMatrixExecWP hk s₁ st P → (∀ st₁, P st₁ → HMatrixExecWP hk s₂ st₁ Q) →
      HMatrixExecWP hk (.seq s₁ s₂) st Q
  | parGrid {tag dims waves body st Q} :
      HMatrixExecWP hk body st Q → HMatrixExecWP hk (.parGrid tag dims waves body) st Q
  | tileZero (dst : TileReg) (st : HMatrixState) {Q} :
      Q { st with vregs := hWriteSpan st.vregs (tileRegBase dst) dst.dwords (fun _ _ => 0#32) } →
      HMatrixExecWP hk (.tileZero dst) st Q
  | loadMatrixTile (dst : TileReg) (tid ldParamId iterId iterScale iterBias : Nat)
      (isRowByWgY : Bool) (elems tx : Nat) (width : GWidth)
      (layout : MatrixTileSpec := {}) (st : HMatrixState) {Q} :
      (let wg := if isRowByWgY then st.wgY else st.wgX
       let kTile := iterScale * (st.loopIters iterId).toNat + iterBias
       let ld := (st.u32s ldParamId).toNat
       2 * ((16 * wg + 16) * ld + (16 * kTile + 16)) < 2 ^ 32 ∧
       Q { st with
         vregs := hWriteSpan st.vregs (tileRegBase dst) 4 (fun l d =>
           st.hbm (st.ptrs tid + BitVec.ofNat 64 (matTileByteOff wg kTile ld l + 4 * d))) }) →
      HMatrixExecWP hk (.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout) st Q
  | stageToSmem (smemId : Nat) (src : TileReg) (stageIdx : Nat) (width : GWidth)
      (st : HMatrixState) {Q} :
      (let spec := lookupSmemTile hk.smemTiles smemId
       Q { st with
         lds := stageToSmemLds st.lds (spec.stageOffset stageIdx) (fun l d => st.readTile src l d) }) →
      HMatrixExecWP hk (.stageToSmem smemId src stageIdx width) st Q
  | loadFromSmem (dst : TileReg) (smemId stageIdx : Nat) (width : GWidth) (waveSel : SmemWaveSel := .single)
      (st : HMatrixState) {Q} :
      (let spec := lookupSmemTile hk.smemTiles smemId
       let off := spec.stageOffset stageIdx
       Q { st with
         vregs := hWriteSpan st.vregs (tileRegBase dst) 8 (fun l d =>
           if d < 4 then st.lds (off + matSmemFragOff 0 l + 4 * d)
           else st.lds (off + matSmemFragOff 1 l + 4 * (d - 4))) }) →
      HMatrixExecWP hk (.loadFromSmem dst smemId stageIdx width waveSel) st Q
  | tileContract (accDst srcA srcB accSrc : TileReg) (kind : HContractKind)
      (st : HMatrixState) {Q} :
      Q { st with
        vregs := hWriteSpan st.vregs (tileRegBase accDst) 8 (wmmaTileStep st.vregs srcA srcB accSrc) } →
      HMatrixExecWP hk (.tileContract accDst srcA srcB accSrc kind) st Q
  | storeMatrixTile (srcAcc : TileReg) (tid ldParamId perStoreElems perStoreTx : Nat)
      (width : GWidth) (layout : MatrixTileSpec := { elemBytes := 4 }) (st : HMatrixState) {Q} :
      (let ld := (st.u32s ldParamId).toNat
       16 ≤ ld ∧
       4 * ((16 * st.wgY + 16) * ld + (16 * st.wgX + 16)) < 2 ^ 32 ∧
       Q { st with
         hbm := matStoreHbm st.hbm (st.ptrs tid) st.wgX st.wgY ld
           (fun l ele => st.readTile srcAcc l ele) }) →
      HMatrixExecWP hk (.storeMatrixTile srcAcc tid ldParamId perStoreElems perStoreTx width layout) st Q
  | pipelinedLoop (Inv Mid : Nat → HMatrixState → Prop) (n : Nat)
      {tag : String} {iterId : Nat} {halfTrips : GDimExpr} {prolog s0 s1 epilog : HStmt}
      {st : HMatrixState} {Q : HMatrixState → Prop} :
      st.loopIters iterId = 0#32 →
      st.loopLims iterId = BitVec.ofNat 32 n →
      n < 2 ^ 32 →
      HMatrixExecWP hk prolog st (Inv 0) →
      (∀ i < n, ∀ stI, Inv i stI → stI.loopIters iterId = BitVec.ofNat 32 i) →
      (∀ i < n, ∀ stI, Inv i stI → HMatrixExecWP hk s0 stI (Mid i)) →
      (∀ i < n, ∀ stM, Mid i stM →
        HMatrixExecWP hk s1 stM (fun stN =>
          Inv (i + 1) { stN with
            loopIters := bvSetIdx stN.loopIters (iterId % 18) (stN.loopIters iterId + 1#32) })) →
      (∀ stN, Inv n stN → stN.loopIters iterId = BitVec.ofNat 32 n) →
      (∀ stN, Inv n stN → HMatrixExecWP hk epilog stN Q) →
      HMatrixExecWP hk (.pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog) st Q

namespace HMatrixExecWP

private theorem HMatrixExecWP_seq_inv {hk : HKernel} {a b : HStmt}
    {st : HMatrixState} {Q : HMatrixState → Prop}
    (h : HMatrixExecWP hk (.seq a b) st Q) :
    ∃ P : HMatrixState → Prop,
      HMatrixExecWP hk a st P ∧ ∀ st₁, P st₁ → HMatrixExecWP hk b st₁ Q := by
  generalize hs : HStmt.seq a b = s at h
  induction h with
  | seq P _ ha hb =>
      cases hs
      exact ⟨P, ha, hb⟩
  | mono _ hImpl ih =>
      obtain ⟨P, ha, hb⟩ := ih hs
      exact ⟨P, ha, fun st₁ hp => .mono (hb st₁ hp) hImpl⟩
  | _ => cases hs

theorem seq_assoc {hk : HKernel} {s₁ s₂ s₃ : HStmt} {st : HMatrixState} {Q : HMatrixState → Prop}
    (h : HMatrixExecWP hk (.seq s₁ (.seq s₂ s₃)) st Q) :
    HMatrixExecWP hk (.seq (.seq s₁ s₂) s₃) st Q := by
  obtain ⟨P, h1, h23⟩ := HMatrixExecWP_seq_inv h
  let Mid : HMatrixState → Prop := fun stMid =>
    ∃ P₂ : HMatrixState → Prop, P₂ stMid ∧ ∀ stF, P₂ stF → HMatrixExecWP hk s₃ stF Q
  refine .seq Mid Q (.seq P Mid h1 fun st₁ hp => ?_) (fun stMid ⟨P₂, hp₂, h3⟩ => h3 stMid hp₂)
  obtain ⟨P₂, h2, h3⟩ := HMatrixExecWP_seq_inv (h23 st₁ hp)
  exact .mono h2 (fun stMid hp₂ => ⟨P₂, hp₂, h3⟩)

theorem seq_let {hk : HKernel} {s₁ s₂ : HStmt} {st stMid : HMatrixState} {Q : HMatrixState → Prop}
    (h₁ : HMatrixExecWP hk s₁ st (· = stMid))
    (h₂ : HMatrixExecWP hk s₂ stMid Q) :
    HMatrixExecWP hk (.seq s₁ s₂) st Q :=
  .seq (· = stMid) Q h₁ (fun st₁ h => h ▸ h₂)

end HMatrixExecWP

-- ===========================================================================
-- 3. BitVec Proofs for ABI Prologue, Matrix Addressing, Swizzle & WMMA
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private lemma fin32_and_31 : ∀ k : Fin 32, (BitVec.ofNat 32 k.val).toNat &&& 31 = k.val := by
  decide

omit [OpLean.Lang.HwFp] in
private lemma bv32_imm_shift (k : Nat) (hk : k < 32) :
    (BitVec.ofNat 32 k).toNat &&& 31 = k :=
  fin32_and_31 ⟨k, hk⟩

omit [OpLean.Lang.HwFp] in
lemma bv32_ofNat_lt_eq (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    BitVec.ofNat 32 a < BitVec.ofNat 32 b ↔ a < b := by
  rw [BitVec.lt_def, BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]

lemma prologue_ptr_loop_preserves {W : Nat} (ptrs : Nat → BitVec 64)
    (kernarg : Nat → BitVec 32) (M : Nat) (hPtr : M ≤ 8) (st₀ : BvWaveState W) :
    ∀ k ≤ M,
      let stmts := (List.range k).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
      let step := fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c
      let stP := stmts.foldl step st₀
      stP.sgprs 3 = st₀.sgprs 3 ∧ (∀ s, 20 ≤ s → stP.sgprs s = st₀.sgprs s)
  | 0, _ => ⟨rfl, fun _ _ => rfl⟩
  | k + 1, hk => by
      obtain ⟨hs3, hge⟩ := prologue_ptr_loop_preserves ptrs kernarg M hPtr st₀ k (by omega)
      simp only [List.range_succ, List.map_append, List.map_singleton,
        List.foldl_append, List.foldl_cons, List.foldl_nil]
      set stP := ((List.range k).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))).foldl
        (fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) st₀
      let b := (bvAddr64 (stP.sgprs 0) (stP.sgprs 1)).toNat + 8 * k
      have hStep : execBvInstr
          ((compileAtomicInstr? (GStmt.sLoad (physPtrSaddr k) 2 0 (8 * k))).getD .sNop) stP =
          { stP with sgprs := bvSetIdx (bvSetIdx stP.sgprs (physPtrSaddr k) (stP.kernarg b)) (physPtrSaddr k + 1) (stP.kernarg (b + 4)) } := by
        dsimp only [compileAtomicInstr?, Option.getD, execBvInstr]
        rw [bvLoadKernargs_2]
      rw [hStep]
      have hk8 : k < 8 := by omega
      obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hk8
      refine ⟨?_, ?_⟩
      · simp only [bvSetIdx_of_ne _ _ (by omega : 3 ≠ physPtrSaddr k + 1),
            bvSetIdx_of_ne _ _ (by omega : 3 ≠ physPtrSaddr k)]
        exact hs3
      · intro s hs
        simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ physPtrSaddr k + 1),
            bvSetIdx_of_ne _ _ (by omega : s ≠ physPtrSaddr k)]
        exact hge s hs

lemma prologue_u32_loop_preserves_40 {W : Nat} (u32BaseOff : Nat)
    (kernarg : Nat → BitVec 32) (M : Nat) (hU32 : M ≤ 16) (st₀ : BvWaveState W) :
    ∀ k ≤ M,
      let stmts := (List.range k).map (fun j => GStmt.sLoad (20 + j % 16) 1 0 (u32BaseOff + 4 * j))
      let step := fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c
      let stU := stmts.foldl step st₀
      ∀ s, 40 ≤ s → stU.sgprs s = st₀.sgprs s
  | 0, _ => fun _ _ => rfl
  | k + 1, hk => by
      have hPrev := prologue_u32_loop_preserves_40 u32BaseOff kernarg M hU32 st₀ k (by omega)
      simp only [List.range_succ, List.map_append, List.map_singleton,
        List.foldl_append, List.foldl_cons, List.foldl_nil]
      set stU := ((List.range k).map (fun j =>
          GStmt.sLoad (20 + j % 16) 1 0 (u32BaseOff + 4 * j))).foldl
        (fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) st₀
      have hStep : execBvInstr
          ((compileAtomicInstr? (GStmt.sLoad (20 + k % 16) 1 0 (u32BaseOff + 4 * k))).getD .sNop) stU =
          { stU with sgprs := bvSetIdx stU.sgprs (20 + k % 16) (stU.kernarg ((bvAddr64 (stU.sgprs 0) (stU.sgprs 1)).toNat + (u32BaseOff + 4 * k))) } := by
        dsimp only [compileAtomicInstr?, Option.getD, execBvInstr]
        rw [bvLoadKernargs_1]
      rw [hStep]
      intro s hs
      have hk16 : k % 16 < 16 := Nat.mod_lt _ (by decide)
      simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 20 + k % 16)]
      exact hPrev s hs

private lemma bvGStmtWP_seqSkip (a b : GStmt) (st : BvWaveState 32)
    (P Q : BvWaveState 32 → Prop)
    (ha : BvGStmtWP a st P) (hb : ∀ st₁, P st₁ → BvGStmtWP b st₁ Q) :
    BvGStmtWP (seqSkip a b) st Q := by
  cases a with
  | skip =>
      dsimp only [seqSkip]
      cases b with
      | skip => exact .mono ha (fun st₁ hp => bvGStmtWP_skip_inv (hb st₁ hp) rfl)
      | _ => exact hb st (bvGStmtWP_skip_inv ha rfl)
  | _ =>
      cases b with
      | skip =>
          dsimp only [seqSkip]
          exact .mono ha (fun st₁ hp => bvGStmtWP_skip_inv (hb st₁ hp) rfl)
      | _ =>
          exact .seq P Q ha hb
where
  bvGStmtWP_skip_inv {W : Nat} {s : GStmt} {st : BvWaveState W}
      {Q : BvWaveState W → Prop} (h : BvGStmtWP s st Q) (hs : s = .skip) : Q st := by
    induction h with
    | skip _ hq => exact hq
    | atomic _ hop => subst hs; simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
    | mono _ hImpl ih => exact hImpl _ (ih hs)
    | _ => cases hs

private lemma emitLoopInit_bvWP (u32Params : List String) (u32s : Nat → BitVec 32)
    (iterId : Nat) (trips : GDimExpr) (st₀ : BvWaveState 32)
    (hIter : iterId < regMapLoopSlots)
    (hU32s : ∀ j, j < u32Params.length → st₀.sgprs (20 + j) = u32s j)
    (hU32Len : u32Params.length ≤ regMapU32Slots) (hTr : ∀ n, trips = .const n → n < 32768) :
    BvGStmtWP (emitLoopInit (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) trips u32Params) st₀
      (fun stF =>
        stF.hbm = st₀.hbm ∧ stF.lds = st₀.lds ∧ stF.kernarg = st₀.kernarg ∧
        stF.vgprs = st₀.vgprs ∧
        (∀ s, s < 40 → stF.sgprs s = st₀.sgprs s) ∧
        (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopIterSgpr id) =
          if id = iterId then 0#32 else st₀.sgprs (physLoopIterSgpr id)) ∧
        (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopLimSgpr id) =
          if id = iterId then evalPipelinedLoopLim u32Params u32s trips
          else st₀.sgprs (physLoopLimSgpr id))) := by
  have hi40 : 40 ≤ physLoopIterSgpr iterId := by simp [physLoopIterSgpr]
  have hl41 : 40 ≤ physLoopLimSgpr iterId := by simp [physLoopLimSgpr]; omega
  have hneIL : physLoopIterSgpr iterId ≠ physLoopLimSgpr iterId := by
    simp [physLoopIterSgpr, physLoopLimSgpr]
  refine .seq (fun s => s = execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀) _
    (.atomic st₀ rfl rfl rfl) ?_
  intro st₁ h1
  subst h1
  cases trips with
  | const n =>
      refine .atomic _ rfl rfl ?_
      dsimp only [execBvInstr, evalPipelinedLoopLim]
      rw [bv_signExtend_ofNat16_lt n (hTr n rfl), bv_signExtend_ofNat16_lt 0 (by decide)]
      refine ⟨rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
      · intro s hs
        rw [bvSetIdx_of_ne _ _ (by omega), bvSetIdx_of_ne _ _ (by omega)]
      · intro id hid
        by_cases heq : id = iterId
        · subst heq
          rw [if_pos rfl, bvSetIdx_of_ne _ _ hneIL, bvSetIdx_same]
        · have hne1 : physLoopIterSgpr id ≠ physLoopLimSgpr iterId := by
            simp [physLoopIterSgpr, physLoopLimSgpr]; omega
          have hne2 : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
            simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
          rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]
      · intro id hid
        by_cases heq : id = iterId
        · subst heq
          rw [if_pos rfl, bvSetIdx_same]
        · have hne1 : physLoopLimSgpr id ≠ physLoopLimSgpr iterId := by
            simp [physLoopLimSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
          have hne2 : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
            simp [physLoopLimSgpr, physLoopIterSgpr]; omega
          rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]
  | param nm =>
      dsimp only [emitLoopInit, evalPipelinedLoopLim]
      cases hfp : findParamIdx? u32Params nm with
      | none =>
          refine .atomic _ rfl rfl ?_
          dsimp only [execBvInstr]
          (try rw [bv_signExtend_ofNat16_lt 0 (by decide)]); (try rw [bv_signExtend_ofNat16_lt 1 (by decide)])
          refine ⟨rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
          · intro s hs
            rw [bvSetIdx_of_ne _ _ (by omega), bvSetIdx_of_ne _ _ (by omega)]
          · intro id hid
            by_cases heq : id = iterId
            · subst heq
              rw [if_pos rfl, bvSetIdx_of_ne _ _ hneIL, bvSetIdx_same]
            · have hne1 : physLoopIterSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopIterSgpr, physLoopLimSgpr]; omega
              have hne2 : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]
          · intro id hid
            by_cases heq : id = iterId
            · subst heq
              rw [if_pos rfl, bvSetIdx_same]
            · have hne1 : physLoopLimSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopLimSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              have hne2 : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopLimSgpr, physLoopIterSgpr]; omega
              rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]
      | some j =>
          have hjLt : j < u32Params.length := by
            simp only [findParamIdx?, Option.map_eq_some_iff] at hfp
            rcases hfp with ⟨⟨a, b⟩, hfind, hb⟩
            have hmem := List.mem_of_find?_eq_some hfind
            have hlen : b < u32Params.length := by
              have hz := List.mem_iff_getElem.mp hmem
              rcases hz with ⟨k, hk, heq⟩
              have hkLen : k < u32Params.length := by simpa using hk
              have hIdx : (u32Params.zipIdx[k]'hk).2 = k := by simp
              have hbe : b = k := by
                have h2 := congrArg Prod.snd heq
                rw [hIdx] at h2
                exact h2.symm
              omega
            omega
          have hjMod : j % 16 = j := Nat.mod_eq_of_lt (by omega)
          refine .atomic _ rfl rfl ?_
          dsimp only [execBvInstr]
          rw [bv_signExtend_ofNat16_lt 0 (by decide)]
          have h20ne : 20 + j % 16 ≠ physLoopIterSgpr iterId := by
            simp [physLoopIterSgpr]; omega
          have hVal : bvSetIdx st₀.sgprs (physLoopIterSgpr iterId) (BitVec.ofNat 32 0) (20 + j % 16) =
              u32s (j % 16) := by
            rw [bvSetIdx_of_ne _ _ h20ne, hjMod, hU32s j hjLt]
          refine ⟨rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
          · intro s hs
            rw [bvSetIdx_of_ne _ _ (by omega), bvSetIdx_of_ne _ _ (by omega)]
          · intro id hid
            by_cases heq : id = iterId
            · subst heq
              rw [if_pos rfl, bvSetIdx_of_ne _ _ hneIL, bvSetIdx_same]
            · have hne1 : physLoopIterSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopIterSgpr, physLoopLimSgpr]; omega
              have hne2 : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]
          · intro id hid
            by_cases heq : id = iterId
            · subst heq
              rw [if_pos rfl, bvSetIdx_same, hVal]
            · have hne1 : physLoopLimSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopLimSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              have hne2 : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopLimSgpr, physLoopIterSgpr]; omega
              rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]
  | add _ _ | sub _ _ | mul _ _ | div _ _ | max _ _ | min _ _ =>
      refine .atomic _ rfl rfl ?_
      dsimp only [execBvInstr, evalPipelinedLoopLim]
      (try rw [bv_signExtend_ofNat16_lt 0 (by decide)]); (try rw [bv_signExtend_ofNat16_lt 1 (by decide)])
      refine ⟨rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
      · intro s hs; rw [bvSetIdx_of_ne _ _ (by omega), bvSetIdx_of_ne _ _ (by omega)]
      · intro id hid
        by_cases heq : id = iterId
        · subst heq; rw [if_pos rfl, bvSetIdx_of_ne _ _ hneIL, bvSetIdx_same]
        · have hne1 : physLoopIterSgpr id ≠ physLoopLimSgpr iterId := by
            simp [physLoopIterSgpr, physLoopLimSgpr]; omega
          have hne2 : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
            simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
          rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]
      · intro id hid
        by_cases heq : id = iterId
        · subst heq; rw [if_pos rfl, bvSetIdx_same]
        · have hne1 : physLoopLimSgpr id ≠ physLoopLimSgpr iterId := by
            simp [physLoopLimSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
          have hne2 : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
            simp [physLoopLimSgpr, physLoopIterSgpr]; omega
          rw [if_neg heq, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2]

private lemma collectPipelinedLoopInit_bvWP_exact (u32Params : List String) (u32s : Nat → BitVec 32)
    (ptrLen : Nat) (smems : List SmemTileSpec) (hU32Len : u32Params.length ≤ regMapU32Slots) :
    ∀ (s : HStmt) (allow : Bool),
      s.wfMatRef ptrLen u32Params.length smems allow = true →
      ∀ (st₀ : BvWaveState 32) (lims₀ : Nat → BitVec 32),
        (∀ j, j < u32Params.length → st₀.sgprs (20 + j) = u32s j) →
        (∀ id, id < regMapLoopSlots → st₀.sgprs (physLoopIterSgpr id) = 0#32) →
        (∀ id, id < regMapLoopSlots → st₀.sgprs (physLoopLimSgpr id) = lims₀ id) →
        BvGStmtWP (collectPipelinedLoopInit u32Params s) st₀
          (fun stF =>
            stF.hbm = st₀.hbm ∧ stF.lds = st₀.lds ∧ stF.kernarg = st₀.kernarg ∧
            stF.vgprs = st₀.vgprs ∧
            (∀ reg, reg < 40 → stF.sgprs reg = st₀.sgprs reg) ∧
            (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopIterSgpr id) = 0#32) ∧
            (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopLimSgpr id) =
              collectPipelinedLoopLims u32Params u32s s lims₀ id))
  | .skip, _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .syncThreads, _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .tileZero .., _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .loadMatrixTile .., _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .stageToSmem .., _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .loadFromSmem .., _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .tileContract .., _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .storeMatrixTile .., _, _, st₀, _, _, hI0, hL0 =>
      .skip st₀ ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl, hI0, hL0⟩
  | .loadTile .., _, hsWf, _, _, _, _, _ | .storeTile .., _, hsWf, _, _, _, _, _
  | .tileMap .., _, hsWf, _, _, _, _, _ | .tileReduce .., _, hsWf, _, _, _, _, _
  | .tileScan .., _, hsWf, _, _, _, _, _ | .forLoop .., _, hsWf, _, _, _, _, _
  | .condBranch .., _, hsWf, _, _, _, _, _
  | .loadTileTail .., _, hsWf, _, _, _, _, _ | .storeTileTail .., _, hsWf, _, _, _, _, _ => by
      simp [HStmt.wfMatRef] at hsWf
  | .parGrid _ _ _ b, allow, hsWf, st₀, lims₀, hU, hI0, hL0 => by
      simp only [HStmt.wfMatRef, Bool.and_eq_true] at hsWf
      exact collectPipelinedLoopInit_bvWP_exact u32Params u32s ptrLen smems hU32Len
        b allow hsWf.2 st₀ lims₀ hU hI0 hL0
  | .seq a b, allow, hsWf, st₀, lims₀, hU, hI0, hL0 => by
      simp only [HStmt.wfMatRef, Bool.and_eq_true] at hsWf
      refine bvGStmtWP_seqSkip _ _ st₀ _ _
        (collectPipelinedLoopInit_bvWP_exact u32Params u32s ptrLen smems hU32Len
          a allow hsWf.1 st₀ lims₀ hU hI0 hL0)
        fun st₁ ⟨hb1, hl1, hka1, hv1, hs40_1, hI1, hL1⟩ => ?_
      have hU1 : ∀ j, j < u32Params.length → st₁.sgprs (20 + j) = u32s j := fun j hj => by
        rw [hs40_1 (20 + j) (by omega), hU j hj]
      refine .mono
        (collectPipelinedLoopInit_bvWP_exact u32Params u32s ptrLen smems hU32Len
          b allow hsWf.2 st₁ (collectPipelinedLoopLims u32Params u32s a lims₀) hU1 hI1 hL1) ?_
      intro stF ⟨hb2, hl2, hka2, hv2, hs40_2, hI2, hL2⟩
      exact ⟨hb2.trans hb1, hl2.trans hl1, hka2.trans hka1, hv2.trans hv1,
        fun r hr => (hs40_2 r hr).trans (hs40_1 r hr), hI2, hL2⟩
  | .pipelinedLoop _ iterId halfTrips _ _ _ _, allow, hsWf, st₀, lims₀, hU, hI0, hL0 => by
      simp only [HStmt.wfMatRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨_, hIter⟩, hTrOk⟩, _⟩, _⟩, _⟩, _⟩
      have hTr : ∀ n, halfTrips = .const n → n < 32768 := by
        intro n hn; subst hn; simpa using hTrOk
      refine .mono (emitLoopInit_bvWP u32Params u32s iterId halfTrips st₀ hIter hU hU32Len hTr) ?_
      intro stF ⟨hb, hl, hka, hv, hs40, hIf, hLf⟩
      refine ⟨hb, hl, hka, hv, hs40, ?_, ?_⟩
      · intro id hid
        rw [hIf id hid]
        split <;> [rfl; exact hI0 id hid]
      · intro id hid
        rw [hLf id hid]
        simp only [collectPipelinedLoopLims, bvSetIdx, Nat.mod_eq_of_lt hIter]
        by_cases heq : id = iterId
        · subst heq; simp
        · have hbeq : (id == iterId) = false := beq_false_of_ne heq
          simp [heq, hbeq, hL0 id hid]

lemma abi_init_matrix_prologue (hk : HKernel)
    (hwf : hk.wfForMatrixRefinement = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) :
    let initBv := abiInitBvWaveState 32 (buildAbiConfig hk) hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
    let initHst : HMatrixState :=
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ => 0#32 }
    BvGStmtWP (emitAbiLoadPrologue hk) initBv (HMatrixMatchesBv hk ptrs u32s initHst) := by
  intro initBv initHst
  have hwf' := hwf
  simp only [HKernel.wfForMatrixRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, hPtrLen⟩, hU32Len⟩, hEnX⟩, hEnY⟩, _⟩, hBodyWf⟩, hNoHoist⟩
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hNoHoist
  let ptrList := (List.range hk.tensors.length).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  let u32List := (List.range hk.u32Params.length).map
    (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPtrMap : (hk.tensors.zipIdx.map fun x => GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)) = ptrList :=
    zipIdx_map_range hk.tensors (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  have hU32Map : (hk.u32Params.zipIdx.map fun x =>
      GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * hk.tensors.length + 4 * x.2)) = u32List :=
    zipIdx_map_range hk.u32Params (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hInitS0 : initBv.sgprs 0 = 0#32 := by simp [initBv, abiInitBvWaveState]
  have hInitS1 : initBv.sgprs 1 = 0#32 := by simp [initBv, abiInitBvWaveState]
  have hInitS2 : initBv.sgprs 2 = BitVec.ofNat 32 wgX := by
    simp [initBv, abiInitBvWaveState, hEnX]
  have hInitS3 : initBv.sgprs 3 = BitVec.ofNat 32 wgY := by
    simp [initBv, abiInitBvWaveState, hEnX, hEnY]
  have hInitGe40 : ∀ s, 40 ≤ s → initBv.sgprs s = 0#32 := fun s hs => by
    have : ¬ s ≤ 4 := by omega
    simp [initBv, abiInitBvWaveState, hEnX, hEnY, show s ≠ 0 by omega, show s ≠ 1 by omega,
      show s ≠ 2 by omega, show s ≠ 3 by omega, show s ≠ 4 by omega]
  have hAllAtomic : ∀ x ∈ ptrList ++ u32List,
      ∃ op ins, x.atomicSbOp? = some op ∧ compileAtomicInstr? x = some ins := by
    intro x hx
    rcases List.mem_append.mp hx with hp | hu
    · simp only [ptrList, List.mem_map, List.mem_range] at hp
      rcases hp with ⟨i, _, rfl⟩; exact ⟨_, _, rfl, rfl⟩
    · simp only [u32List, List.mem_map, List.mem_range] at hu
      rcases hu with ⟨j, _, rfl⟩; exact ⟨_, _, rfl, rfl⟩
  have hFoldWp := abi_fold_atomic_wp (ptrList ++ u32List) initBv hAllAtomic .skip initBv (.skip initBv rfl)
  dsimp only [emitAbiLoadPrologue]
  rw [hPtrMap, hU32Map, hNoHo]
  simp only [Option.isSome_none, Bool.or_false]
  refine .seq _ _ hFoldWp ?_
  intro st₁ hst₁
  subst hst₁
  simp only [List.foldl_append]
  have hpRes := prologue_ptr_loop ptrs kernarg hk.tensors.length hPtrLen wgX hka.1 initBv
    rfl hInitS0 hInitS1 hInitS2 hk.tensors.length (le_refl _)
  have hpPres := prologue_ptr_loop_preserves ptrs kernarg hk.tensors.length hPtrLen initBv
    hk.tensors.length (le_refl _)
  set stP := ptrList.foldl
    (fun (c : BvWaveState 32) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) initBv
  have huRes := prologue_u32_loop (8 * hk.tensors.length) u32s kernarg hk.u32Params.length hU32Len
    hka.2 stP hpRes.2.2.1 hpRes.2.2.2.2.1 hpRes.2.2.2.2.2.1 hk.u32Params.length (le_refl _)
  have huPres := prologue_u32_loop_preserves_40 (8 * hk.tensors.length) kernarg hk.u32Params.length
    hU32Len stP hk.u32Params.length (le_refl _)
  set stU := u32List.foldl
    (fun (c : BvWaveState 32) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) stP
  have hStU_s3 : stU.sgprs 3 = BitVec.ofNat 32 wgY := by
    rw [huRes.2.2.2.2.1 3 (by omega), hpPres.1, hInitS3]
  have hStU_ge40 : ∀ s, 40 ≤ s → stU.sgprs s = 0#32 := fun s hs => by
    rw [huPres s hs, hpPres.2 s (by omega), hInitGe40 s hs]
  have hLdsTileWp : BvGStmtWP
      (if hk.smemTiles.isEmpty then .skip else .valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0)
      stU
      (fun st₂ =>
        st₂.hbm = hbmInit ∧ st₂.lds = (fun _ => 0#32) ∧ st₂.kernarg = kernarg ∧
        st₂.sgprs = stU.sgprs ∧
        (∀ l : Fin 32, st₂.vgprs l 0 = BitVec.ofNat 32 l.val) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st₂.vgprs l r = 0#32)) := by
    have hV0 : ∀ l : Fin 32, stU.vgprs l 0 = BitVec.ofNat 32 l.val := fun l => by
      rw [huRes.2.2.2.1, hpRes.2.2.2.1]; simp [initBv, abiInitBvWaveState]
    have hV8 : ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stU.vgprs l r = 0#32 := fun l r hr => by
      rw [huRes.2.2.2.1, hpRes.2.2.2.1]; simp [initBv, abiInitBvWaveState, show r ≠ 0 by omega]
    have hHbm : stU.hbm = hbmInit := by rw [huRes.1, hpRes.1]; rfl
    have hLds : stU.lds = fun _ => 0#32 := by rw [huRes.2.1, hpRes.2.1]; rfl
    have hKa : stU.kernarg = kernarg := huRes.2.2.1
    split
    · exact .skip stU ⟨hHbm, hLds, hKa, rfl, hV0, hV8⟩
    · refine .atomic stU rfl rfl ?_
      refine ⟨hHbm, hLds, hKa, rfl, fun l => ?_, fun l r hr => ?_⟩
      · simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : (0 : Nat) ≠ 3), hV0 l]
      · simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : r ≠ 3), hV8 l r hr]
  refine .seq _ _ hLdsTileWp ?_
  intro st₂ ⟨hb2, hl2, _, hs2, hv0_2, hv8_2⟩
  have hU32_2 : ∀ j, j < hk.u32Params.length → st₂.sgprs (20 + j) = u32s j := fun j hj => by
    rw [hs2]; exact huRes.2.2.2.2.2 j hj
  have hI0_2 : ∀ id, id < regMapLoopSlots → st₂.sgprs (physLoopIterSgpr id) = 0#32 := fun id _ => by
    rw [hs2]; exact hStU_ge40 _ (by simp [physLoopIterSgpr])
  have hL0_2 : ∀ id, id < regMapLoopSlots → st₂.sgprs (physLoopLimSgpr id) = (fun _ => 0#32) id := fun id _ => by
    rw [hs2]; exact hStU_ge40 _ (by simp [physLoopLimSgpr]; omega)
  refine .seq _ _
    (collectPipelinedLoopInit_bvWP_exact hk.u32Params u32s hk.tensors.length hk.smemTiles hU32Len
      hk.body true hBodyWf st₂ (fun _ => 0#32) hU32_2 hI0_2 hL0_2) ?_
  intro stF ⟨hbF, hlF, _, hvF, hs40F, hIF, hLF⟩
  refine .skip stF ?_
  refine
    { hbm_eq := hbF.trans hb2
      lds_eq := hlF.trans hl2
      wgX_eq := by rw [hs40F 2 (by omega), hs2, huRes.2.2.2.2.1 2 (by omega), hpRes.2.2.2.2.2.2.1]
      wgY_eq := by rw [hs40F 3 (by omega), hs2, hStU_s3]
      ptrs_eq := fun idx hidx => by
        have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
        obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
        rw [hs40F _ (by omega), hs40F _ (by omega), hs2,
            huRes.2.2.2.2.1 _ (by omega), huRes.2.2.2.2.1 _ (by omega)]
        exact hpRes.2.2.2.2.2.2.2.2 idx hidx
      u32s_eq := fun j hj => by rw [hs40F (20 + j) (by omega), hU32_2 j hj]
      loopIters_eq := hIF
      loopLims_eq := hLF
      lane_eq := fun l => by rw [hvF]; exact hv0_2 l
      vregs_eq := fun l r hr => by rw [hvF]; exact hv8_2 l r hr
      ptrs_st := rfl
      u32s_st := rfl }

-- ---- Single-instruction matrix op refinement helpers ----

omit [OpLean.Lang.HwFp] in
private lemma pow2_log2_le64 :
    ∀ n : Fin 65, isPow2Bool n.val = true → 2 ^ (Nat.log2 n.val &&& 31) = n.val := by
  decide

private lemma emitScalarMulConst_bvWP (dst src imm : Nat) (st₀ : BvWaveState 32)
    (hImm : imm ≤ 64) (hdst : dst < 40) (hsrc : src ≠ dst) (hsrc39 : src ≠ 39) :
    BvGStmtWP (emitScalarMulConst dst src imm) st₀
      (fun stF =>
        stF.hbm = st₀.hbm ∧ stF.lds = st₀.lds ∧ stF.kernarg = st₀.kernarg ∧
        stF.vgprs = st₀.vgprs ∧
        stF.sgprs dst = st₀.sgprs src * BitVec.ofNat 32 imm ∧
        (∀ s, s ≠ dst → s ≠ 39 → stF.sgprs s = st₀.sgprs s)) := by
  unfold emitScalarMulConst
  by_cases h1 : (imm == 1) = true
  · simp only [h1, ↓reduceIte]
    have him1 : imm = 1 := by simpa using h1
    subst him1
    refine .atomic st₀ rfl rfl ?_
    dsimp only [execBvInstr]
    refine ⟨rfl, rfl, rfl, rfl, ?_, fun s hs _ => bvSetIdx_of_ne _ _ hs⟩
    rw [bvSetIdx_same, show BitVec.ofNat 32 1 = 1#32 from rfl, BitVec.mul_one]
  · simp only [h1, Bool.false_eq_true, ↓reduceIte]
    by_cases hp : isPow2Bool imm = true
    · simp only [hp, ↓reduceIte]
      refine .atomic st₀ rfl rfl ?_
      dsimp only [execBvInstr]
      have hPowEq : 2 ^ (Nat.log2 imm &&& 31) = imm := pow2_log2_le64 ⟨imm, by omega⟩ hp
      refine ⟨rfl, rfl, rfl, rfl, ?_, fun s hs _ => bvSetIdx_of_ne _ _ hs⟩
      rw [bvSetIdx_same]
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_shiftLeft, BitVec.toNat_mul, BitVec.toNat_ofNat,
        Nat.shiftLeft_eq, hPowEq]
      rw [Nat.mod_eq_of_lt (by omega : imm < 2 ^ 32), ← Nat.mul_mod_mod]
    · simp only [hp, Bool.false_eq_true, ↓reduceIte]
      refine .seq (fun s => s = execBvInstr (.sMovkI32 39 imm) st₀) _
        (.atomic st₀ rfl rfl rfl) ?_
      intro st₁ h1
      subst h1
      refine .atomic _ rfl rfl ?_
      dsimp only [execBvInstr]
      rw [bv_signExtend_ofNat16_lt imm (by omega)]
      refine ⟨rfl, rfl, rfl, rfl, ?_, ?_⟩
      · rw [bvSetIdx_same, bvSetIdx_of_ne _ _ hsrc39, bvSetIdx_same]
      · intro s hs hs39
        rw [bvSetIdx_of_ne _ _ hs, bvSetIdx_of_ne _ _ hs39]

omit [OpLean.Lang.HwFp] in
lemma bv_shl_eq_mul_pow (x : BitVec 32) {k : Nat} (hk : k < 32) :
    x <<< k = x * BitVec.ofNat 32 (2 ^ k) := by
  apply BitVec.eq_of_toNat_eq
  have hp : 2 ^ k < 2 ^ 32 := Nat.pow_lt_pow_right (by decide) hk
  simp [BitVec.toNat_shiftLeft, BitVec.toNat_mul, Nat.shiftLeft_eq, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hp, Nat.mul_mod_mod]

private lemma emitMatrixTileAddr_bvWP (hk : HKernel) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (ldParamId iterId iterScale iterBias : Nat)
    (isRowByWgY : Bool) (hLd : ldParamId < hk.u32Params.length) (hIter : iterId < regMapLoopSlots)
    (hBias : iterBias < 2048) (hScale : iterScale = 0 ∨ (iterScale ≤ 64 ∧ iterBias < 65536))
    (hst : HMatrixState) (bv₀ : BvWaveState 32)
    (hMatch : HMatrixMatchesBv hk ptrs u32s hst bv₀)
    (hBound : 2 * ((16 * (if isRowByWgY then hst.wgY else hst.wgX) + 16) * (hst.u32s ldParamId).toNat +
        (16 * (iterScale * (hst.loopIters iterId).toNat + iterBias) + 16)) < 2 ^ 32) :
    BvGStmtWP (emitMatrixTileAddr ldParamId iterId iterScale iterBias isRowByWgY) bv₀
      (fun bvF =>
        HMatrixMatchesBv hk ptrs u32s hst bvF ∧
        ∀ l : Fin 32, (bvF.vgprs l 4).zeroExtend 64 =
          BitVec.ofNat 64 (matTileByteOff (if isRowByWgY then hst.wgY else hst.wgX)
            (iterScale * (hst.loopIters iterId).toNat + iterBias) (hst.u32s ldParamId).toNat l)) := by
  let wgSgpr := if isRowByWgY then 3 else 2
  let ldSgpr := 20 + ldParamId % 16
  let wg := if isRowByWgY then hst.wgY else hst.wgX
  let kTile := iterScale * (hst.loopIters iterId).toNat + iterBias
  let ld := (hst.u32s ldParamId).toNat
  have hLdLt16 : ldParamId < 16 := Nat.lt_of_lt_of_le hLd hU32Len
  have hLdMod : ldParamId % 16 = ldParamId := Nat.mod_eq_of_lt hLdLt16
  have hLdSgprEq : bv₀.sgprs ldSgpr = BitVec.ofNat 32 ld := by
    simp [ldSgpr, hLdMod, ld, hMatch.u32s_eq ldParamId hLd, hMatch.u32s_st]
  have hWgSgprEq : bv₀.sgprs wgSgpr = BitVec.ofNat 32 wg := by
    cases isRowByWgY <;> simp [wgSgpr, wg, hMatch.wgX_eq, hMatch.wgY_eq]
  have hWgLt : wgSgpr < 4 := by cases isRowByWgY <;> decide
  have hLdRange : 20 ≤ ldSgpr ∧ ldSgpr < 36 := by simp only [ldSgpr, hLdMod]; omega
  have hIterGe40 : 40 ≤ physLoopIterSgpr iterId := by simp [physLoopIterSgpr]
  have hPresMatch : ∀ bv : BvWaveState 32,
      bv.hbm = bv₀.hbm → bv.lds = bv₀.lds →
      (∀ s, s ≤ 35 ∨ 40 ≤ s → bv.sgprs s = bv₀.sgprs s) →
      (∀ l : Fin 32, bv.vgprs l 0 = bv₀.vgprs l 0) →
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv.vgprs l r = bv₀.vgprs l r) →
      HMatrixMatchesBv hk ptrs u32s hst bv := fun bv hb hl hs hv0 hv8 =>
    { hbm_eq := hb.trans hMatch.hbm_eq
      lds_eq := hl.trans hMatch.lds_eq
      wgX_eq := by rw [hs 2 (by omega), hMatch.wgX_eq]
      wgY_eq := by rw [hs 3 (by omega), hMatch.wgY_eq]
      ptrs_eq := fun idx hidx => by
        have hMod8 := Nat.mod_lt idx (by decide : 0 < 8)
        have hp35 : physPtrSaddr idx + 1 ≤ 35 := by simp [physPtrSaddr]; omega
        rw [hs _ (Or.inl (by omega)), hs _ (Or.inl hp35), hMatch.ptrs_eq idx hidx]
      u32s_eq := fun j hj => by
        have hj35 : 20 + j ≤ 35 := by omega
        rw [hs _ (Or.inl hj35), hMatch.u32s_eq j hj]
      loopIters_eq := fun id hid => by
        have hid40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
        rw [hs _ (Or.inr hid40), hMatch.loopIters_eq id hid]
      loopLims_eq := fun id hid => by
        have hid40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
        rw [hs _ (Or.inr hid40), hMatch.loopLims_eq id hid]
      lane_eq := fun l => by rw [hv0 l, hMatch.lane_eq l]
      vregs_eq := fun l r hr => by rw [hv8 l r hr, hMatch.vregs_eq l r hr]
      ptrs_st := hMatch.ptrs_st
      u32s_st := hMatch.u32s_st }
  have hrS : ({} : MatrixTileSpec).rowShift = 4 := by decide
  have hcS : ({} : MatrixTileSpec).colShift = 4 := by decide
  have hebS : ({} : MatrixTileSpec).elemByteShift = 1 := by decide
  have hcpr : ({} : MatrixTileSpec).chunksPerRow = 2 := by decide
  have hchS : ({} : MatrixTileSpec).chunkShift = 1 := by decide
  have hcbS : ({} : MatrixTileSpec).chunkByteShift = 4 := by decide
  unfold emitMatrixTileAddr emitMatrixTileAddrSpec
  simp only [hrS, hcS, hebS, hcpr, hchS, hcbS]
  -- 1. sRow -> s[36] = ofNat 32 (16 * wg * ld)
  have hSrow : BvGStmtWP
      (.seq (.letScalar 36 (.shl 4) wgSgpr 0) (.letScalar 36 .mul 36 ldSgpr)) bv₀
      (fun bv1 =>
        bv1.hbm = bv₀.hbm ∧ bv1.lds = bv₀.lds ∧ bv1.kernarg = bv₀.kernarg ∧
        bv1.vgprs = bv₀.vgprs ∧
        bv1.sgprs 36 = BitVec.ofNat 32 (16 * wg * ld) ∧
        (∀ s, s ≠ 36 → bv1.sgprs s = bv₀.sgprs s)) := by
    refine .seq (fun b => b = execBvInstr (.sLshlB32 36 wgSgpr 4) bv₀) _ (.atomic bv₀ rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .atomic _ rfl rfl ?_
    dsimp only [execBvInstr]
    have h4 : 4 &&& 31 = 4 := by decide
    refine ⟨rfl, rfl, rfl, rfl, ?_, fun s hs => by
      rw [bvSetIdx_of_ne _ _ hs, bvSetIdx_of_ne _ _ hs]⟩
    rw [bvSetIdx_same, bvSetIdx_same, bvSetIdx_of_ne _ _ (by omega : ldSgpr ≠ 36),
      hWgSgprEq, hLdSgprEq, h4, bv_shl_eq_mul_pow _ (by decide : 4 < 32),
      show (2 ^ 4 : Nat) = 16 by decide, ← BitVec.ofNat_mul, ← BitVec.ofNat_mul]
    congr 1; ring
  refine .seq _ _ hSrow ?_
  intro bv1 ⟨hb1, hl1, _, hv1, hs36_1, hPres1⟩
  -- 2. sKCol -> s[37] = ofNat 32 (16 * kTile)
  have hSkcol : BvGStmtWP
      (if iterScale == 0 then .letScalar 37 (.movk ((iterBias * 16) % 65536)) 0 0
       else .seq (emitScalarMulConst 37 (physLoopIterSgpr iterId) iterScale)
              (.seq (.letScalar 38 (.movk (iterBias % 65536)) 0 0)
              (.seq (.letScalar 37 .add 37 38) (.letScalar 37 (.shl 4) 37 0)))) bv1
      (fun bv2 =>
        bv2.hbm = bv₀.hbm ∧ bv2.lds = bv₀.lds ∧ bv2.vgprs = bv₀.vgprs ∧
        bv2.sgprs 36 = BitVec.ofNat 32 (16 * wg * ld) ∧
        bv2.sgprs 37 = BitVec.ofNat 32 (16 * kTile) ∧
        (∀ s, s ≤ 35 ∨ 40 ≤ s → bv2.sgprs s = bv₀.sgprs s)) := by
    by_cases hsc : iterScale = 0
    · have hscB : (iterScale == 0) = true := by simp [hsc]
      simp only [hscB, ↓reduceIte]
      refine .atomic bv1 rfl rfl ?_
      dsimp only [execBvInstr]
      have hBiasMod : (iterBias * 16) % 65536 = iterBias * 16 := Nat.mod_eq_of_lt (by omega)
      rw [hBiasMod, bv_signExtend_ofNat16_lt (iterBias * 16) (by omega)]
      refine ⟨hb1, hl1, hv1, ?_, ?_, ?_⟩
      · rw [bvSetIdx_of_ne _ _ (by omega : 36 ≠ 37), hs36_1]
      · rw [bvSetIdx_same]; congr 1; simp [kTile, hsc, Nat.mul_comm]
      · intro s hs; rw [bvSetIdx_of_ne _ _ (by omega : s ≠ 37), hPres1 s (by omega)]
    · have hscB : (iterScale == 0) = false := beq_false_of_ne hsc
      simp only [hscB, Bool.false_eq_true, ↓reduceIte]
      have hScLe : iterScale ≤ 64 := by rcases hScale with h0 | ⟨h1, _⟩; exact absurd h0 hsc; exact h1
      have hMul := emitScalarMulConst_bvWP 37 (physLoopIterSgpr iterId) iterScale bv1
        (by omega) (by decide) (by omega) (by omega)
      refine .seq _ _ hMul ?_
      intro bv1a ⟨hb1a, hl1a, _, hv1a, hs37_1a, hPres1a⟩
      refine .seq (fun b => b = execBvInstr (.sMovkI32 38 (iterBias % 65536)) bv1a) _
        (.atomic bv1a rfl rfl rfl) ?_
      intro b hb; subst hb
      refine .seq (fun b => b = execBvInstr (.sAddU32 37 37 38) _) _ (.atomic _ rfl rfl rfl) ?_
      intro b hb; subst hb
      refine .atomic _ rfl rfl ?_
      dsimp only [execBvInstr]
      have h4 : 4 &&& 31 = 4 := by decide
      have hBiasM : iterBias % 65536 = iterBias := Nat.mod_eq_of_lt (by omega)
      have hs36_1a : bv1a.sgprs 36 = BitVec.ofNat 32 (16 * wg * ld) := by
        rw [hPres1a 36 (by decide) (by decide), hs36_1]
      have hIterEq : bv1.sgprs (physLoopIterSgpr iterId) =
          BitVec.ofNat 32 (hst.loopIters iterId).toNat := by
        have hNe36 : physLoopIterSgpr iterId ≠ 36 := by simp [physLoopIterSgpr]; omega
        apply BitVec.eq_of_toNat_eq
        simp [hPres1 _ hNe36, hMatch.loopIters_eq iterId hIter]
      refine ⟨hb1a.trans hb1, hl1a.trans hl1, hv1a.trans hv1, ?_, ?_, ?_⟩
      · simp only [bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 37),
            bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 38)]
        exact hs36_1a
      · simp only [bvSetIdx_same, bvSetIdx_of_ne _ _ (by decide : (37 : Nat) ≠ 38),
          hs37_1a, hIterEq, hBiasM, bv_signExtend_ofNat16_lt iterBias (by omega), h4,
          bv_shl_eq_mul_pow _ (by decide : 4 < 32),
          show (2 ^ 4 : Nat) = 16 by decide, ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
        congr 1; simp only [kTile]; ring
      · intro s hs
        simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 37), bvSetIdx_of_ne _ _ (by omega : s ≠ 38)]
        rw [hPres1a s (by omega) (by omega), hPres1 s (by omega)]
  refine .seq _ _ hSkcol ?_
  intro bv2 ⟨hb2, hl2, hv2, hs36_2, hs37_2, hPres2⟩
  -- 3. sByte -> s[36] = ofNat 32 (2 * (16 * wg * ld + 16 * kTile))
  have hSbyte : BvGStmtWP (.seq (.letScalar 36 .add 36 37) (.letScalar 36 (.shl 1) 36 0)) bv2
      (fun bv3 =>
        bv3.hbm = bv₀.hbm ∧ bv3.lds = bv₀.lds ∧ bv3.vgprs = bv₀.vgprs ∧
        bv3.sgprs 36 = BitVec.ofNat 32 (2 * (16 * wg * ld + 16 * kTile)) ∧
        (∀ s, s ≤ 35 ∨ 40 ≤ s → bv3.sgprs s = bv₀.sgprs s)) := by
    refine .seq (fun b => b = execBvInstr (.sAddU32 36 36 37) bv2) _ (.atomic bv2 rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .atomic _ rfl rfl ?_
    dsimp only [execBvInstr]
    have h1 : 1 &&& 31 = 1 := by decide
    refine ⟨hb2, hl2, hv2, ?_, fun s hs => by
      simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 36)]
      exact hPres2 s hs⟩
    simp only [bvSetIdx_same, bvSetIdx_of_ne _ _ (by decide : (37 : Nat) ≠ 36),
      hs36_2, hs37_2, h1, bv_shl_eq_mul_pow _ (by decide : 1 < 32),
      show (2 ^ 1 : Nat) = 2 by decide, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
    congr 1; ring
  refine .seq _ _ hSbyte ?_
  intro bv3 ⟨hb3, hl3, hv3, hs36_3, hPres3⟩
  -- 4. vByte -> v[4]
  have hsLd3 : bv3.sgprs ldSgpr = BitVec.ofNat 32 ld := by
    rw [hPres3 ldSgpr (Or.inl (by omega)), hLdSgprEq]
  have hV0_3 : ∀ l : Fin 32, bv3.vgprs l 0 = BitVec.ofNat 32 l.val := fun l => by
    rw [hv3, hMatch.lane_eq l]
  have h1m : (1#32).toNat &&& 31 = 1 := by decide
  have h4m : (4#32).toNat &&& 31 = 4 := by decide
  have hDivMod : ∀ l : Fin 32,
      (BitVec.ofNat 32 l.val >>> 1 = BitVec.ofNat 32 (l.val / 2)) ∧
      ((BitVec.ofNat 32 l.val &&& 1#32) <<< 4 = BitVec.ofNat 32 ((l.val % 2) * 16)) := by
    decide
  have hStepA : ∀ {rest : GStmt} {Q : BvWaveState 32 → Prop},
      (∀ bv4,
        (bv4.hbm = bv₀.hbm ∧ bv4.lds = bv₀.lds ∧
        (∀ s, s ≤ 35 ∨ 40 ≤ s → bv4.sgprs s = bv₀.sgprs s) ∧
        bv4.sgprs 36 = BitVec.ofNat 32 (2 * (16 * wg * ld + 16 * kTile)) ∧
        (∀ l : Fin 32, bv4.vgprs l 0 = BitVec.ofNat 32 l.val) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv4.vgprs l r = bv₀.vgprs l r) ∧
        (∀ l : Fin 32, bv4.vgprs l 4 = BitVec.ofNat 32 (ld * (l.val / 2) * 2))) →
        BvGStmtWP rest bv4 Q) →
      BvGStmtWP
        (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm 1, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 1, .reg (GRegSpan.v 4 1)] 0) rest))) bv3 Q := by
    intro rest Q k
    refine .seq (fun b => b = execBvInstr (.vAluOp .shr (GRegSpan.v 4 1) [.imm 1, .reg (GRegSpan.v 0 1)]) bv3)
      _ (.atomic bv3 rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .seq (fun b => b = execBvInstr (.vAluOp .mulLo (GRegSpan.v 4 1) [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 1, .reg (GRegSpan.v 4 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b hb; subst hb
    refine k _ ⟨hb3, hl3, hPres3, hs36_3, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4), hV0_3 l]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4), hv3]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.s, GRegSpan.base, GRegSpan.kind, Nat.add_zero,
        bvSetLaneReg_same, h1m, hsLd3, hV0_3 l, (hDivMod l).1, ← BitVec.ofNat_mul,
        bv_shl_eq_mul_pow _ (by decide : 1 < 32), show (2 ^ 1 : Nat) = 2 by decide]
  refine hStepA ?_
  intro bv4 ⟨hb4, hl4, hPres4, hs36_4, hV0_4, hv8_4, hv4_4⟩
  refine .seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm 1]) bv4)
    _ (.atomic bv4 rfl rfl rfl) ?_
  intro b hb; subst hb
  refine .seq (fun b => b = execBvInstr (.vAluOp .and_ (GRegSpan.v 5 1) [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 5 1)]) _)
    _ (.atomic _ rfl rfl rfl) ?_
  intro b hb; subst hb
  refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 5 1) [.imm 4, .reg (GRegSpan.v 5 1)]) _)
    _ (.atomic _ rfl rfl rfl) ?_
  intro b hb; subst hb
  refine .seq (fun b => b = execBvInstr (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)]) _)
    _ (.atomic _ rfl rfl rfl) ?_
  intro b hb; subst hb
  refine .atomic _ rfl rfl ?_
  dsimp only [execBvInstr]
  refine ⟨hPresMatch _ hb4 hl4 hPres4 (fun l => ?_) (fun l r hr => ?_), fun l => ?_⟩
  · simp only [bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5), hV0_4 l, hMatch.lane_eq l]
  · simp only [bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5), hv8_4 l r hr]
  · simp only [bvWriteSpanDwords_vgpr1]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      GRegSpan.v, GRegSpan.s, GRegSpan.base, GRegSpan.kind, Nat.add_zero,
      bvSetLaneReg_same, bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
      h4m, hs36_4, hV0_4 l, hv4_4 l, (hDivMod l).2, ← BitVec.ofNat_add]
    have hValEq : 2 * (16 * wg * ld + 16 * kTile) + (ld * (l.val / 2) * 2 + l.val % 2 * 16) =
        matTileByteOff wg kTile ld l := by
      simp only [matTileByteOff]; ring
    rw [hValEq]
    have hLt32 : matTileByteOff wg kTile ld l < 2 ^ 32 := by
      have := l.isLt
      have hle := Nat.mul_le_mul_right ld (show 16 * wg + l.val / 2 ≤ 16 * wg + 16 by omega)
      dsimp only [wg, ld, kTile] at hle ⊢
      simp only [matTileByteOff]
      omega
    have hLt64 : matTileByteOff wg kTile ld l < 2 ^ 64 := lt_trans hLt32 (by decide)
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hLt32, Nat.mod_eq_of_lt hLt64]

private lemma emitMatrixSmemWriteAddr_bvWP (bv₀ : BvWaveState 32)
    (hLane : ∀ l : Fin 32, bv₀.vgprs l 0 = BitVec.ofNat 32 l.val) :
    BvGStmtWP emitMatrixSmemWriteAddr bv₀
      (fun bvF =>
        bvF.hbm = bv₀.hbm ∧ bvF.lds = bv₀.lds ∧ bvF.kernarg = bv₀.kernarg ∧
        bvF.sgprs = bv₀.sgprs ∧
        (∀ l : Fin 32, bvF.vgprs l 0 = bv₀.vgprs l 0) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bvF.vgprs l r = bv₀.vgprs l r) ∧
        (∀ l : Fin 32, (bvF.vgprs l 4).toNat = matSmemWriteOff l)) := by
  unfold emitMatrixSmemWriteAddr
  have hStep1 : ∀ {rest : GStmt} {Q : BvWaveState 32 → Prop},
      (∀ bv1,
        (bv1.hbm = bv₀.hbm ∧ bv1.lds = bv₀.lds ∧ bv1.kernarg = bv₀.kernarg ∧ bv1.sgprs = bv₀.sgprs ∧
        (∀ l : Fin 32, bv1.vgprs l 0 = bv₀.vgprs l 0) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv1.vgprs l r = bv₀.vgprs l r) ∧
        (∀ l : Fin 32, bv1.vgprs l 4 = BitVec.ofNat 32 (l.val / 2)) ∧
        (∀ l : Fin 32, bv1.vgprs l 5 = BitVec.ofNat 32 ((l.val / 2) % 2))) →
        BvGStmtWP rest bv1 Q) →
      BvGStmtWP
        (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm 1, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 1] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0) rest))) bv₀ Q := by
    intro rest Q k
    have hDivMod : ∀ l : Fin 32,
        (BitVec.ofNat 32 l.val >>> 1 = BitVec.ofNat 32 (l.val / 2)) ∧
        ((BitVec.ofNat 32 (l.val / 2) &&& 1#32) = BitVec.ofNat 32 ((l.val / 2) % 2)) := by
      decide
    refine .seq (fun b => b = execBvInstr (.vAluOp .shr (GRegSpan.v 4 1) [.imm 1, .reg (GRegSpan.v 0 1)]) bv₀)
      _ (.atomic bv₀ rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm 1]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .seq (fun b => b = execBvInstr (.vAluOp .and_ (GRegSpan.v 5 1) [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b hb; subst hb
    have h1m : (1#32).toNat &&& 31 = 1 := by decide
    refine k _ ⟨rfl, rfl, rfl, rfl, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5)]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5)]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5), h1m, hLane l, (hDivMod l).1]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4), h1m, hLane l, (hDivMod l).1, (hDivMod l).2]
  refine hStep1 ?_
  intro bv1 ⟨hb1, hl1, hka1, hs1, hV0_1, hv8_1, hv4_1, hv5_1⟩
  have hStep2 : ∀ {rest : GStmt} {Q : BvWaveState 32 → Prop},
      (∀ bv2,
        (bv2.hbm = bv₀.hbm ∧ bv2.lds = bv₀.lds ∧ bv2.kernarg = bv₀.kernarg ∧ bv2.sgprs = bv₀.sgprs ∧
        (∀ l : Fin 32, bv2.vgprs l 0 = bv₀.vgprs l 0) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv2.vgprs l r = bv₀.vgprs l r) ∧
        (∀ l : Fin 32, bv2.vgprs l 4 = BitVec.ofNat 32 (l.val / 2)) ∧
        (∀ l : Fin 32, bv2.vgprs l 5 = BitVec.ofNat 32 ((l.val % 2) ^^^ ((l.val / 2) % 2)))) →
        BvGStmtWP rest bv2 Q) →
      BvGStmtWP
        (.seq (.valuOp (GRegSpan.v 6 1) .mov [.imm 1] 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 6 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0) rest))) bv1 Q := by
    intro rest Q k
    have hXorMod : ∀ l : Fin 32,
        ((BitVec.ofNat 32 l.val &&& 1#32) ^^^ BitVec.ofNat 32 ((l.val / 2) % 2)) =
          BitVec.ofNat 32 ((l.val % 2) ^^^ ((l.val / 2) % 2)) := by
      decide
    refine .seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v 6 1) [.imm 1]) bv1)
      _ (.atomic bv1 rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .seq (fun b => b = execBvInstr (.vAluOp .and_ (GRegSpan.v 6 1) [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 6 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b hb; subst hb
    refine .seq (fun b => b = execBvInstr (.vAluOp .xor (GRegSpan.v 5 1) [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b hb; subst hb
    refine k _ ⟨hb1, hl1, hka1, hs1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6), hV0_1 l]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6), hv8_1 l r hr]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6), hv4_1 l]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
        hV0_1 l, hLane l, hv5_1 l, hXorMod l]
  refine hStep2 ?_
  intro bv2 ⟨hb2, hl2, hka2, hs2, hV0_2, hv8_2, hv4_2, hv5_2⟩
  refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 5 1) [.imm 4, .reg (GRegSpan.v 5 1)]) bv2)
    _ (.atomic bv2 rfl rfl rfl) ?_
  intro b hb; subst hb
  refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 5, .reg (GRegSpan.v 4 1)]) _)
    _ (.atomic _ rfl rfl rfl) ?_
  intro b hb; subst hb
  refine .atomic _ rfl rfl ?_
  dsimp only [execBvInstr]
  have h4m : (4#32).toNat &&& 31 = 4 := by decide
  have h5m : (5#32).toNat &&& 31 = 5 := by decide
  have hMod32All : ∀ l : Fin 32,
      (l.val / 2 * 32 + (l.val % 2 ^^^ (l.val / 2) % 2) * 16) < 2 ^ 32 := by decide
  refine ⟨hb2, hl2, hka2, hs2, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
  · simp only [bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5), hV0_2 l]
  · simp only [bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5), hv8_2 l r hr]
  · simp only [bvWriteSpanDwords_vgpr1]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
      h4m, h5m, hv4_2 l, hv5_2 l,
      bv_shl_eq_mul_pow _ (by decide : 4 < 32), bv_shl_eq_mul_pow _ (by decide : 5 < 32),
      show (2 ^ 4 : Nat) = 16 by decide, show (2 ^ 5 : Nat) = 32 by decide,
      ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (hMod32All l)]
    rfl

private lemma emitMatrixSmemFragAddr_bvWP (hb : Nat) (hHb : hb = 0 ∨ hb = 1)
    (bv₀ : BvWaveState 32) (hLane : ∀ l : Fin 32, bv₀.vgprs l 0 = BitVec.ofNat 32 l.val) :
    BvGStmtWP (emitMatrixSmemFragAddr hb) bv₀
      (fun bvF =>
        bvF.hbm = bv₀.hbm ∧ bvF.lds = bv₀.lds ∧ bvF.kernarg = bv₀.kernarg ∧
        bvF.sgprs = bv₀.sgprs ∧
        (∀ l : Fin 32, bvF.vgprs l 0 = bv₀.vgprs l 0) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bvF.vgprs l r = bv₀.vgprs l r) ∧
        (∀ l : Fin 32, (bvF.vgprs l 4).toNat = matSmemFragOff hb l)) := by
  unfold emitMatrixSmemFragAddr
  have hFragPre : ∀ {rest : GStmt} {Q : BvWaveState 32 → Prop},
      (∀ bv1,
        (bv1.hbm = bv₀.hbm ∧ bv1.lds = bv₀.lds ∧ bv1.kernarg = bv₀.kernarg ∧ bv1.sgprs = bv₀.sgprs ∧
         (∀ l : Fin 32, bv1.vgprs l 0 = bv₀.vgprs l 0) ∧
         (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv1.vgprs l r = bv₀.vgprs l r) ∧
         (∀ l : Fin 32, bv1.vgprs l 4 = BitVec.ofNat 32 (l.val % 16)) ∧
         (∀ l : Fin 32, bv1.vgprs l 5 = BitVec.ofNat 32 ((l.val % 16) % 2))) →
        BvGStmtWP rest bv1 Q) →
      BvGStmtWP
        (.seq (.valuOp (GRegSpan.v 4 1) .mov [.imm 15] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 1] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0) rest)))) bv₀ Q := by
    intro rest Q k
    have hPreMod : ∀ l : Fin 32,
        ((BitVec.ofNat 32 l.val &&& 15#32) = BitVec.ofNat 32 (l.val % 16)) ∧
        ((BitVec.ofNat 32 (l.val % 16) &&& 1#32) = BitVec.ofNat 32 ((l.val % 16) % 2)) := by
      decide
    refine .seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.imm 15]) bv₀)
      _ (.atomic bv₀ rfl rfl rfl) ?_
    intro b h1; subst h1
    refine .seq (fun b => b = execBvInstr (.vAluOp .and_ (GRegSpan.v 4 1) [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 4 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b h2; subst h2
    refine .seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm 1]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b h3; subst h3
    refine .seq (fun b => b = execBvInstr (.vAluOp .and_ (GRegSpan.v 5 1) [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b h4; subst h4
    refine k _ ⟨rfl, rfl, rfl, rfl, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5)]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5)]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5), hLane l, (hPreMod l).1]
    · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4), hLane l, (hPreMod l).1, (hPreMod l).2]
  refine hFragPre ?_
  intro bv1 ⟨hb1, hl1, hka1, hs1, hV0_1, hv8_1, hv4_1, hv5_1⟩
  rcases hHb with rfl | rfl
  · simp only [beq_self_eq_true, ↓reduceIte]
    refine .seq (fun b => b = bv1) _ (.skip bv1 rfl) ?_
    intro b hb; rw [hb]
    refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 5 1) [.imm 4, .reg (GRegSpan.v 5 1)]) bv1)
      _ (.atomic bv1 rfl rfl rfl) ?_
    intro b h5; subst h5
    refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 5, .reg (GRegSpan.v 4 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b h6; subst h6
    refine .atomic _ rfl rfl ?_
    dsimp only [execBvInstr]
    have h4m : (4#32).toNat &&& 31 = 4 := by decide
    have h5m : (5#32).toNat &&& 31 = 5 := by decide
    have hMod32_0 : ∀ l : Fin 32, (l.val % 16 * 32 + (l.val % 16) % 2 * 16) < 2 ^ 32 := by decide
    refine ⟨hb1, hl1, hka1, hs1, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
    · simp only [bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5), hV0_1 l]
    · simp only [bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5), hv8_1 l r hr]
    · simp only [bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
        h4m, h5m, hv4_1 l, hv5_1 l,
        bv_shl_eq_mul_pow _ (by decide : 4 < 32), bv_shl_eq_mul_pow _ (by decide : 5 < 32),
        show (2 ^ 4 : Nat) = 16 by decide, show (2 ^ 5 : Nat) = 32 by decide,
        ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (hMod32_0 l)]
      simp [matSmemFragOff]
  · simp only [Nat.reduceBEq, Bool.false_eq_true, ↓reduceIte]
    refine .seq (fun b =>
        b = execBvInstr (.vAluOp .xor (GRegSpan.v 5 1) [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)])
          (execBvInstr (.vAluOp .mov (GRegSpan.v 6 1) [.imm 1]) bv1))
      _ (BvGStmtWP.seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v 6 1) [.imm 1]) bv1)
          _ (.atomic bv1 rfl rfl rfl) (fun _ heq => by subst heq; exact BvGStmtWP.atomic _ rfl rfl rfl)) ?_
    intro b h5b; subst h5b
    refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 5 1) [.imm 4, .reg (GRegSpan.v 5 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b h6; subst h6
    refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 5, .reg (GRegSpan.v 4 1)]) _)
      _ (.atomic _ rfl rfl rfl) ?_
    intro b h7; subst h7
    refine .atomic _ rfl rfl ?_
    dsimp only [execBvInstr]
    have h4m : (4#32).toNat &&& 31 = 4 := by decide
    have h5m : (5#32).toNat &&& 31 = 5 := by decide
    have hXorMod1 : ∀ l : Fin 32,
        (1#32 ^^^ BitVec.ofNat 32 ((l.val % 16) % 2)) =
          BitVec.ofNat 32 (1 ^^^ ((l.val % 16) % 2)) := by decide
    have hMod32_1 : ∀ l : Fin 32,
        (l.val % 16 * 32 + (1 ^^^ (l.val % 16) % 2) * 16) < 2 ^ 32 := by decide
    refine ⟨hb1, hl1, hka1, hs1, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
    · simp only [bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6), hV0_1 l]
    · simp only [bvWriteSpanDwords_vgpr1,
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6), hv8_1 l r hr]
    · simp only [bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 5),
        h4m, h5m, hv4_1 l, hv5_1 l, hXorMod1 l,
        bv_shl_eq_mul_pow _ (by decide : 4 < 32), bv_shl_eq_mul_pow _ (by decide : 5 < 32),
        show (2 ^ 4 : Nat) = 16 by decide, show (2 ^ 5 : Nat) = 32 by decide,
        ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (hMod32_1 l)]
      simp [matSmemFragOff]

omit [OpLean.Lang.HwFp] in
lemma hWriteSpan_split4 (vregs : Fin 32 → Nat → BitVec 32) (base : Nat)
    (f0 f1 : Fin 32 → Nat → BitVec 32) :
    hWriteSpan (hWriteSpan vregs base 4 f0) (base + 4) 4 f1 =
      hWriteSpan vregs base 8 (fun l d => if d < 4 then f0 l d else f1 l (d - 4)) := by
  funext l r
  by_cases hlt : r < base
  · rw [hWriteSpan_lt _ l (by omega : r < base + 4), hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]
  · by_cases hm : r < base + 4
    · obtain ⟨d, rfl⟩ : ∃ d, r = base + d := ⟨r - base, by omega⟩
      have hd4 : d < 4 := by omega
      have hd8 : d < 8 := by omega
      rw [hWriteSpan_lt _ l (by omega : base + d < base + 4),
          hWriteSpan_in _ l hd4, hWriteSpan_in _ l hd8, if_pos hd4]
    · by_cases hi : r < base + 8
      · obtain ⟨d, rfl⟩ : ∃ d, r = base + 4 + d := ⟨r - (base + 4), by omega⟩
        have hd4 : d < 4 := by omega
        have hd8 : 4 + d < 8 := by omega
        have hNotLt : ¬ (4 + d < 4) := by omega
        rw [hWriteSpan_in _ l hd4,
            show base + 4 + d = base + (4 + d) by omega,
            hWriteSpan_in _ l hd8, if_neg hNotLt]
        simp
      · rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]

omit [OpLean.Lang.HwFp] in
private lemma hWriteSpan_cons_zero (vregs : Fin 32 → Nat → BitVec 32) (base n : Nat) :
    hWriteSpan (hWriteSpan vregs base 1 (fun _ _ => 0#32)) (base + 1) n (fun _ _ => 0#32) =
      hWriteSpan vregs base (n + 1) (fun _ _ => 0#32) := by
  funext l r
  by_cases hlt : r < base
  · rw [hWriteSpan_lt _ l (by omega : r < base + 1), hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]
  · by_cases hEq : r = base
    · subst hEq
      have hL : hWriteSpan vregs r 1 (fun _ _ => 0#32) l (r + 0) = 0#32 :=
        hWriteSpan_in vregs l (by omega : 0 < 1)
      have hR : hWriteSpan vregs r (n + 1) (fun _ _ => 0#32) l (r + 0) = 0#32 :=
        hWriteSpan_in vregs l (by omega : 0 < n + 1)
      rw [hWriteSpan_lt _ l (by omega : r < r + 1)]
      simpa using hL.trans hR.symm
    · by_cases hIn : r < base + (n + 1)
      · obtain ⟨d, rfl⟩ : ∃ d, r = base + 1 + d := ⟨r - (base + 1), by omega⟩
        have hd : d < n := by omega
        rw [hWriteSpan_in _ l hd, show base + 1 + d = base + (1 + d) by omega,
            hWriteSpan_in _ l (by omega : 1 + d < n + 1)]
      · rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]

private lemma emitZeroVgprSpan_bvWP : ∀ (n base : Nat) (bv₀ : BvWaveState 32),
    BvGStmtWP (emitZeroVgprSpan base n) bv₀
      (fun bvF =>
        bvF.hbm = bv₀.hbm ∧ bvF.lds = bv₀.lds ∧ bvF.kernarg = bv₀.kernarg ∧
        bvF.sgprs = bv₀.sgprs ∧
        bvF.vgprs = hWriteSpan bv₀.vgprs base n (fun _ _ => 0#32))
  | 0, _, bv₀ => .skip bv₀ ⟨rfl, rfl, rfl, rfl, rfl⟩
  | 1, base, bv₀ => by
      refine .atomic bv₀ rfl rfl ?_
      dsimp only [emitZeroVgprSpan, execBvInstr]
      rcases bvWriteSpanDwords_vgpr_summary bv₀ base 1 _ with ⟨ch, cl, ck, cs, _, _, cv⟩
      refine ⟨ch, cl, ck, cs, ?_⟩
      simpa [bvEvalValuOp, bvEvalValuSrc, show BitVec.ofNat 32 0 = 0#32 from rfl] using cv
  | n + 2, base, bv₀ => by
      refine .seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v base 1) [.imm 0]) bv₀) _
        (.atomic bv₀ rfl rfl rfl) ?_
      intro b hb; subst hb
      refine .mono (emitZeroVgprSpan_bvWP (n + 1) (base + 1) _) ?_
      intro bvF ⟨ch, cl, ck, cs, cv⟩
      dsimp only [execBvInstr] at ch cl ck cs cv
      rcases bvWriteSpanDwords_vgpr_summary bv₀ base 1 _ with ⟨ch0, cl0, ck0, cs0, _, _, cv0⟩
      refine ⟨ch.trans ch0, cl.trans cl0, ck.trans ck0, cs.trans cs0, ?_⟩
      rw [cv, cv0]
      simpa [bvEvalValuOp, bvEvalValuSrc] using hWriteSpan_cons_zero bv₀.vgprs base (n + 1)

omit [OpLean.Lang.HwFp] in
lemma hWriteSpan_congr (vregs : Fin 32 → Nat → BitVec 32) (base count : Nat)
    (f₁ f₂ : Fin 32 → Nat → BitVec 32)
    (h : ∀ l : Fin 32, ∀ d < count, f₁ l d = f₂ l d) :
    hWriteSpan vregs base count f₁ = hWriteSpan vregs base count f₂ := by
  funext l r
  by_cases hlt : r < base
  · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]
  · by_cases hge : base + count ≤ r
    · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge]
    · obtain ⟨d, rfl⟩ : ∃ d, r = base + d := ⟨r - base, by omega⟩
      have hd : d < count := by omega
      rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd, h l d hd]

private lemma emitStoreMatrixElemsAux_loop_bvWP (hk : HKernel) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (hPtrLen : hk.tensors.length ≤ regMapPtrSlots)
    (accBase tid ld perStoreElems perStoreTx : Nat) (hTid : tid < hk.tensors.length)
    (hAccBase : 8 ≤ accBase) :
    ∀ (n i : Nat) (_ : i + n ≤ 8) (hst : HMatrixState) (bv₀ : BvWaveState 32)
      (accVals : Fin 32 → Nat → BitVec 32),
      HMatrixMatchesBv hk ptrs u32s hst bv₀ →
      (∀ l : Fin 32, ∀ e : Nat, i ≤ e → e < i + n → bv₀.vgprs l (accBase + e) = accVals l e) →
      bv₀.sgprs 37 = BitVec.ofNat 32 (8 * ld) →
      (∀ l : Fin 32, bv₀.vgprs l 4 =
        BitVec.ofNat 32 (4 * ((16 * hst.wgY + wmmaRowOf l i) * ld + (16 * hst.wgX + wmmaColOf l)))) →
      4 * ((16 * hst.wgY + 16) * ld + (16 * hst.wgX + 16)) < 2 ^ 32 →
      BvGStmtWP (emitStoreMatrixElemsAux accBase (physPtrSaddr tid) 37 perStoreElems perStoreTx i n) bv₀
        (fun bvF =>
          HMatrixMatchesBv hk ptrs u32s
            { hst with
              hbm := (List.range n).foldl (fun cur k =>
                matStoreEleHbm cur (hst.ptrs tid) hst.wgX hst.wgY ld (i + k)
                  (fun l => accVals l (i + k))) hst.hbm } bvF)
  | 0, _, _, hst, bv₀, _, hMatch, _, _, _, _ => by
      simpa [emitStoreMatrixElemsAux] using BvGStmtWP.skip bv₀ hMatch
  | 1, i, hi, hst, bv₀, accVals, hMatch, hAcc, _, hv4, hBound => by
      refine .atomic bv₀ rfl rfl ?_
      dsimp only [emitStoreMatrixElemsAux, execBvInstr]
      have hHbm : (execBvInstr (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0) bv₀).hbm =
          matStoreEleHbm hst.hbm (hst.ptrs tid) hst.wgX hst.wgY ld i (fun l => accVals l i) := by
        have hPtr : (fun l : Fin 32 =>
            bvAddr64 (bv₀.sgprs (physPtrSaddr tid)) (bv₀.sgprs (physPtrSaddr tid + 1)) +
              (bv₀.vgprs l 4).zeroExtend 64) =
            (fun l => hst.ptrs tid + BitVec.ofNat 64 (matStoreByteOff hst.wgX hst.wgY ld i l)) := by
          funext l
          rw [hMatch.ptrs_eq tid hTid, hMatch.ptrs_st, hv4 l]
          congr 1
          have hl := l.isLt
          have hmul := Nat.mul_le_mul_right ld (show 16 * hst.wgY + wmmaRowOf l i ≤ 16 * hst.wgY + 16 by
            simp [wmmaRowOf]; omega)
          have hLt32 : matStoreByteOff hst.wgX hst.wgY ld i l < 2 ^ 32 := by
            simp only [matStoreByteOff, wmmaColOf]; omega
          have hLt64 : matStoreByteOff hst.wgX hst.wgY ld i l < 2 ^ 64 := lt_trans hLt32 (by decide)
          dsimp only [matStoreByteOff] at hLt32 hLt64 ⊢
          apply BitVec.eq_of_toNat_eq
          rw [BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt hLt32, Nat.mod_eq_of_lt hLt64]
        have hVals : (fun l : Fin 32 => bvReadSpanDword bv₀ (GRegSpan.v (accBase + i) 1) l 0) =
            fun l => accVals l i := funext fun l => by
          simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero]
          exact hAcc l i (le_refl _) (by omega)
        simp only [execBvInstr, matStoreEleHbm, bvWriteLanesWidth, GWidth.dwords, List.range_one,
          List.foldl_cons, List.foldl_nil, Nat.mul_zero, BitVec.add_zero]
        rw [hMatch.hbm_eq, hPtr, hVals]
      refine
        { hbm_eq := by dsimp only [execBvInstr] at hHbm; rw [List.range_one]; exact hHbm
          lds_eq := hMatch.lds_eq
          wgX_eq := hMatch.wgX_eq
          wgY_eq := hMatch.wgY_eq
          ptrs_eq := hMatch.ptrs_eq
          u32s_eq := hMatch.u32s_eq
          loopIters_eq := hMatch.loopIters_eq
          loopLims_eq := hMatch.loopLims_eq
          lane_eq := hMatch.lane_eq
          vregs_eq := hMatch.vregs_eq
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
  | k + 2, i, hi, hst, bv₀, accVals, hMatch, hAcc, hs37, hv4, hBound => by
      let hbm1 := matStoreEleHbm hst.hbm (hst.ptrs tid) hst.wgX hst.wgY ld i (fun l => accVals l i)
      refine .seq (fun b => b = execBvInstr (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0) bv₀)
        _ (.atomic bv₀ rfl rfl rfl) ?_
      intro b hb; subst hb
      refine .seq (fun b => b = execBvInstr (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)]) _)
        _ (.atomic _ rfl rfl rfl) ?_
      intro bv1 hb1; subst hb1
      have hHbm1 : (execBvInstr (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)])
          (execBvInstr (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0) bv₀)).hbm = hbm1 := by
        have hPtr1 : (fun l : Fin 32 =>
            bvAddr64 (bv₀.sgprs (physPtrSaddr tid)) (bv₀.sgprs (physPtrSaddr tid + 1)) +
              (bv₀.vgprs l 4).zeroExtend 64) =
            (fun l => hst.ptrs tid + BitVec.ofNat 64 (matStoreByteOff hst.wgX hst.wgY ld i l)) := by
          funext l
          rw [hMatch.ptrs_eq tid hTid, hMatch.ptrs_st, hv4 l]
          congr 1
          have hl := l.isLt
          have hmul := Nat.mul_le_mul_right ld (show 16 * hst.wgY + wmmaRowOf l i ≤ 16 * hst.wgY + 16 by
            simp [wmmaRowOf]; omega)
          have hLt32 : matStoreByteOff hst.wgX hst.wgY ld i l < 2 ^ 32 := by
            simp only [matStoreByteOff, wmmaColOf]; omega
          have hLt64 : matStoreByteOff hst.wgX hst.wgY ld i l < 2 ^ 64 := lt_trans hLt32 (by decide)
          dsimp only [matStoreByteOff] at hLt32 hLt64 ⊢
          apply BitVec.eq_of_toNat_eq
          rw [BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt hLt32, Nat.mod_eq_of_lt hLt64]
        have hVals1 : (fun l : Fin 32 => bvReadSpanDword bv₀ (GRegSpan.v (accBase + i) 1) l 0) =
            fun l => accVals l i := funext fun l => by
          simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero]
          exact hAcc l i (le_refl _) (by omega)
        simp only [execBvInstr, bvWriteSpanDwords_vgpr1, matStoreEleHbm, hbm1, bvWriteLanesWidth, GWidth.dwords,
          List.range_one, List.foldl_cons, List.foldl_nil, Nat.mul_zero, BitVec.add_zero]
        rw [hMatch.hbm_eq, hPtr1, hVals1]
      have hMatch1 : HMatrixMatchesBv hk ptrs u32s { hst with hbm := hbm1 }
          (execBvInstr (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)])
            (execBvInstr (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0) bv₀)) := by
        refine
          { hbm_eq := hHbm1
            lds_eq := hMatch.lds_eq
            wgX_eq := hMatch.wgX_eq
            wgY_eq := hMatch.wgY_eq
            ptrs_eq := hMatch.ptrs_eq
            u32s_eq := hMatch.u32s_eq
            loopIters_eq := hMatch.loopIters_eq
            loopLims_eq := hMatch.loopLims_eq
            lane_eq := fun l => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4), hMatch.lane_eq l]
            vregs_eq := fun l r hr => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4), hMatch.vregs_eq l r hr]
            ptrs_st := hMatch.ptrs_st
            u32s_st := hMatch.u32s_st }
      have hAcc1 : ∀ l e, i + 1 ≤ e → e < i + 1 + (k + 1) →
          (execBvInstr (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)])
            (execBvInstr (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0) bv₀)).vgprs l
            (accBase + e) = accVals l e := fun l e he1 he2 => by
        simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
          bvSetLaneReg_of_ne _ _ (by omega : accBase + e ≠ 4)]
        exact hAcc l e (by omega) (by omega)
      have hv4_1 : ∀ l : Fin 32,
          (execBvInstr (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)])
            (execBvInstr (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0) bv₀)).vgprs l 4 =
          BitVec.ofNat 32 (4 * ((16 * hst.wgY + wmmaRowOf l (i + 1)) * ld + (16 * hst.wgX + wmmaColOf l))) := fun l => by
        simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
        simp only [bvSetLaneReg_same, bvEvalValuOp, bvEvalValuSrc,
          bvReadSpanDword, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
          GRegSpan.v, GRegSpan.s, GRegSpan.base, GRegSpan.kind, Nat.add_zero, hs37, hv4 l, ← BitVec.ofNat_add]
        congr 1
        simp only [wmmaRowOf]; ring
      have hIh := emitStoreMatrixElemsAux_loop_bvWP hk ptrs u32s hPtrLen accBase tid ld
        perStoreElems perStoreTx hTid hAccBase (k + 1) (i + 1) (by omega)
        { hst with hbm := hbm1 } _ accVals hMatch1 hAcc1 hs37 hv4_1 hBound
      refine .mono hIh ?_
      intro bvF hMF
      have hRange : (List.range (k + 2)).map (fun t => i + t) =
          i :: (List.range (k + 1)).map (fun t => i + 1 + t) := by
        rw [List.range_succ_eq_map, List.map_cons, List.map_map, Nat.add_zero]
        congr 1
        apply List.map_congr_left
        intro t _; simp only [Function.comp_def]; omega
      have hEqHbm :
          (List.range (k + 1)).foldl (fun cur m =>
            matStoreEleHbm cur (hst.ptrs tid) hst.wgX hst.wgY ld (i + 1 + m) (fun l => accVals l (i + 1 + m))) hbm1 =
          (List.range (k + 2)).foldl (fun cur m =>
            matStoreEleHbm cur (hst.ptrs tid) hst.wgX hst.wgY ld (i + m) (fun l => accVals l (i + m))) hst.hbm := by
        have hCong := congrArg
          (List.foldl (fun cur m => matStoreEleHbm cur (hst.ptrs tid) hst.wgX hst.wgY ld m (fun l => accVals l m)) hst.hbm)
          hRange
        simpa [List.foldl_map, List.foldl_cons, hbm1] using hCong.symm
      dsimp only at hMF ⊢
      rw [hEqHbm] at hMF
      exact hMF

lemma lowerHStmtRawAux_matrix_refines_bvGStmtWP (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hwf : hk.wfForMatrixRefinement = true) :
    ∀ {s : HStmt} (allow : Bool) {hst₀ : HMatrixState} {Q : HMatrixState → Prop},
      s.wfMatRef hk.tensors.length hk.u32Params.length hk.smemTiles allow = true →
      HMatrixExecWP hk s hst₀ Q →
      ∀ (loopIters : List (Nat × Nat)) (bv₀ : BvWaveState 32),
        HMatrixMatchesBv hk ptrs u32s hst₀ bv₀ →
        BvGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles loopIters s)
          bv₀ (fun bvF => ∃ hstF, HMatrixMatchesBv hk ptrs u32s hstF bvF ∧ hstF.loopLims = hst₀.loopLims ∧ Q hstF) := by
  intro s allow hst₀ Q hsWf hExec
  have hwf' := hwf
  simp only [HKernel.wfForMatrixRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hArch, hCta⟩, hBlock⟩, hPtrLen⟩, hU32Len⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  induction hExec generalizing allow with
  | skip st hq =>
      intro _ bv₀ hMatch
      exact .skip bv₀ ⟨st, hMatch, rfl, hq⟩
  | syncThreads st hq =>
      intro _ bv₀ hMatch
      exact .barrier bv₀ ⟨st, hMatch, rfl, hq⟩
  | mono _ hPQ ih =>
      intro loopIters bv₀ hMatch
      refine .mono (ih allow hsWf loopIters bv₀ hMatch) ?_
      intro bvF ⟨hstF, hmF, hlF, hpF⟩
      exact ⟨hstF, hmF, hlF, hPQ hstF hpF⟩
  | seq P Q' _ _ ih1 ih2 =>
      intro loopIters bv₀ hMatch
      simp only [HStmt.wfMatRef, Bool.and_eq_true] at hsWf
      refine .seq _ _ (ih1 allow hsWf.1 loopIters bv₀ hMatch) ?_
      intro bvMid ⟨hstMid, hmMid, hlMid, hpMid⟩
      refine .mono (ih2 hstMid hpMid allow hsWf.2 loopIters bvMid hmMid) ?_
      intro bvF ⟨hstF, hmF, hlF, hqF⟩
      exact ⟨hstF, hmF, hlF.trans hlMid, hqF⟩
  | parGrid _ ih =>
      intro loopIters bv₀ hMatch
      simp only [HStmt.wfMatRef, Bool.and_eq_true] at hsWf
      exact .ctaGrid (ih allow hsWf.2 loopIters bv₀ hMatch)
  | tileZero dst st hq =>
      intro _ bv₀ hMatch
      dsimp only [lowerHStmtRawAux]
      rw [hArch, tileRegBase_eq_phys]
      refine .mono (emitZeroVgprSpan_bvWP dst.dwords (tileRegBase dst) bv₀) ?_
      intro bvF ⟨hbF, hlF, _, hsF, hvF⟩
      have hBase8 := tileRegBase_ge8 dst
      refine ⟨{ st with vregs := hWriteSpan st.vregs (tileRegBase dst) dst.dwords (fun _ _ => 0#32) },
        ?_, rfl, hq⟩
      exact
        { hbm_eq := hbF.trans hMatch.hbm_eq
          lds_eq := hlF.trans hMatch.lds_eq
          wgX_eq := by rw [hsF, hMatch.wgX_eq]
          wgY_eq := by rw [hsF, hMatch.wgY_eq]
          ptrs_eq := fun idx hidx => by rw [hsF, hMatch.ptrs_eq idx hidx]
          u32s_eq := fun j hj => by rw [hsF, hMatch.u32s_eq j hj]
          loopIters_eq := fun id hid => by rw [hsF, hMatch.loopIters_eq id hid]
          loopLims_eq := fun id hid => by rw [hsF, hMatch.loopLims_eq id hid]
          lane_eq := fun l => by
            rw [hvF, hWriteSpan_lt _ l (by omega : 0 < tileRegBase dst), hMatch.lane_eq l]
          vregs_eq := fun l r hr => by
            rw [hvF]
            dsimp only
            by_cases hlt : r < tileRegBase dst
            · rw [hWriteSpan_lt bv₀.vgprs l hlt, hWriteSpan_lt st.vregs l hlt, hMatch.vregs_eq l r hr]
            · by_cases hge : tileRegBase dst + dst.dwords ≤ r
              · rw [hWriteSpan_ge bv₀.vgprs l hge, hWriteSpan_ge st.vregs l hge, hMatch.vregs_eq l r hr]
              · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                have hd : d < dst.dwords := by omega
                rw [hWriteSpan_in bv₀.vgprs l hd, hWriteSpan_in st.vregs l hd]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
  | loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout st hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfMatRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq, Bool.or_eq_true] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hdstAcc, hdst40⟩, _⟩, hw128⟩, hTid⟩, hLd⟩, hIter⟩, hBias⟩, hScale⟩, hLayout⟩
      subst hw128 hLayout
      rcases hq with ⟨hBound, hq⟩
      have hAddr := emitMatrixTileAddr_bvWP hk ptrs u32s hU32Len ldParamId iterId iterScale iterBias
        isRowByWgY hLd hIter hBias hScale st bv₀ hMatch hBound
      dsimp only [lowerHStmtRawAux]
      refine .seq _ _ hAddr ?_
      intro bv1 ⟨hm1, hv4_1⟩
      have hDstEq : ({ physTileReg hk.arch dst with count := GWidth.b128.dwords } : GRegSpan) =
          GRegSpan.v (tileRegBase dst) 4 := by
        simp [hArch, physTileReg, tileRegBase, hdstAcc, GRegSpan.v, GWidth.dwords]
      rw [hDstEq]
      refine .atomic bv1 rfl rfl ?_
      dsimp only [execBvInstr, GWidth.dwords]
      rcases bvWriteSpanDwords_vgpr_summary bv1 (tileRegBase dst) 4 _ with ⟨ch, cl, _, cs, _, _, cv⟩
      have hBase8 := tileRegBase_ge8 dst
      have hValsEq : (fun (l : Fin 32) (d : Nat) => bv1.hbm (bvAddr64 (bv1.sgprs (physPtrSaddr tid))
          (bv1.sgprs (physPtrSaddr tid + 1)) + BitVec.ofNat 64 0 + (bv1.vgprs l 4).zeroExtend 64 +
            BitVec.ofNat 64 (4 * d))) =
          (fun l d => st.hbm (st.ptrs tid + BitVec.ofNat 64
            (matTileByteOff (if isRowByWgY then st.wgY else st.wgX)
              (iterScale * (st.loopIters iterId).toNat + iterBias) (st.u32s ldParamId).toNat l + 4 * d))) := by
        funext l d
        rw [hm1.hbm_eq, hm1.ptrs_eq tid hTid, hm1.ptrs_st, BitVec.add_zero, hv4_1 l,
          BitVec.add_assoc, BitVec.ofNat_add]
      refine ⟨{ st with vregs := hWriteSpan st.vregs (tileRegBase dst) 4 (fun l d => st.hbm (st.ptrs tid + BitVec.ofNat 64
          (matTileByteOff (if isRowByWgY then st.wgY else st.wgX)
            (iterScale * (st.loopIters iterId).toNat + iterBias) (st.u32s ldParamId).toNat l + 4 * d))) },
        ?_, rfl, hq⟩
      exact
        { hbm_eq := ch.trans hm1.hbm_eq
          lds_eq := cl.trans hm1.lds_eq
          wgX_eq := by rw [cs, hm1.wgX_eq]
          wgY_eq := by rw [cs, hm1.wgY_eq]
          ptrs_eq := fun idx hidx => by rw [cs, hm1.ptrs_eq idx hidx]
          u32s_eq := fun j hj => by rw [cs, hm1.u32s_eq j hj]
          loopIters_eq := fun id hid => by rw [cs, hm1.loopIters_eq id hid]
          loopLims_eq := fun id hid => by rw [cs, hm1.loopLims_eq id hid]
          lane_eq := fun l => by
            rw [cv, hWriteSpan_lt _ l (by omega : 0 < tileRegBase dst), hm1.lane_eq l]
          vregs_eq := fun l r hr => by
            rw [cv, hValsEq]
            dsimp only
            by_cases hlt : r < tileRegBase dst
            · rw [hWriteSpan_lt bv1.vgprs l hlt, hWriteSpan_lt st.vregs l hlt, hm1.vregs_eq l r hr]
            · by_cases hge : tileRegBase dst + 4 ≤ r
              · rw [hWriteSpan_ge bv1.vgprs l hge, hWriteSpan_ge st.vregs l hge, hm1.vregs_eq l r hr]
              · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                have hd : d < 4 := by omega
                rw [hWriteSpan_in bv1.vgprs l hd, hWriteSpan_in st.vregs l hd]
          ptrs_st := hm1.ptrs_st
          u32s_st := hm1.u32s_st }
  | stageToSmem smemId src stageIdx width st hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfMatRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨⟨hSrcAcc, hSrc40⟩, hSrcDw⟩, hw128⟩, hRows⟩, hCols⟩, hEb⟩, hSlices⟩, hMat⟩
      subst hw128
      have hWriteEq : emitMatrixSmemWriteAddrSpec (lookupSmemTile hk.smemTiles smemId) .b128 =
          emitMatrixSmemWriteAddr := by
        simp [emitMatrixSmemWriteAddrSpec, emitMatrixSmemWriteAddr, SmemTileSpec.rowFragShift,
          SmemTileSpec.rowFrags, SmemTileSpec.rowBytes, SmemTileSpec.rowByteShift, hCols, hEb, hSlices]
      dsimp only [lowerHStmtRawAux]
      rw [if_pos hMat, hWriteEq]
      refine .seq _ _ (emitMatrixSmemWriteAddr_bvWP bv₀ hMatch.lane_eq) ?_
      intro bv1 ⟨hb1, hl1, _, hs1, hv0_1, hv8_1, hv4_1⟩
      have hSrcRegEq : ({ physTileReg hk.arch src with count := GWidth.b128.dwords } : GRegSpan) =
          GRegSpan.v (tileRegBase src) 4 := by
        simp [hArch, physTileReg, tileRegBase, hSrcAcc, GRegSpan.v, GWidth.dwords]
      rw [hSrcRegEq]
      refine .atomic bv1 rfl rfl ?_
      dsimp only [execBvInstr]
      let spec := lookupSmemTile hk.smemTiles smemId
      have hLdsEq : bvWriteLanesNatWidth .b128 bv1.lds
            (fun l => (bv1.vgprs l 4).toNat + spec.stageOffset stageIdx)
            (fun l d => bvReadSpanDword bv1 (GRegSpan.v (tileRegBase src) 4) l d) =
          stageToSmemLds st.lds (spec.stageOffset stageIdx) (fun l d => st.readTile src l d) := by
        unfold stageToSmemLds
        have hAddr : (fun l : Fin 32 => (bv1.vgprs l 4).toNat + spec.stageOffset stageIdx) =
            (fun l => spec.stageOffset stageIdx + matSmemWriteOff l) := funext fun l => by
          rw [hv4_1 l, Nat.add_comm]
        have hVal : (fun (l : Fin 32) (d : Nat) => bvReadSpanDword bv1 (GRegSpan.v (tileRegBase src) 4) l d) =
            (fun l d => st.readTile src l d) := by
          funext l d
          simp only [bvReadSpanDword, GRegSpan.v, HMatrixState.readTile]
          rw [hv8_1 l _ (by have := tileRegBase_ge8 src; omega),
              hMatch.vregs_eq l _ (by have := tileRegBase_ge8 src; omega)]
        rw [hl1, hMatch.lds_eq, hAddr, hVal]
      refine ⟨{ st with lds := stageToSmemLds st.lds (spec.stageOffset stageIdx) (fun l d => st.readTile src l d) },
        ?_, rfl, hq⟩
      exact
        { hbm_eq := hb1.trans hMatch.hbm_eq
          lds_eq := hLdsEq
          wgX_eq := by rw [hs1, hMatch.wgX_eq]
          wgY_eq := by rw [hs1, hMatch.wgY_eq]
          ptrs_eq := fun idx hidx => by rw [hs1, hMatch.ptrs_eq idx hidx]
          u32s_eq := fun j hj => by rw [hs1, hMatch.u32s_eq j hj]
          loopIters_eq := fun id hid => by rw [hs1, hMatch.loopIters_eq id hid]
          loopLims_eq := fun id hid => by rw [hs1, hMatch.loopLims_eq id hid]
          lane_eq := fun l => by rw [hv0_1 l, hMatch.lane_eq l]
          vregs_eq := fun l r hr => by rw [hv8_1 l r hr, hMatch.vregs_eq l r hr]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
  | loadFromSmem dst smemId stageIdx width waveSel st hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfMatRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hDstAcc, hDst40⟩, hDstDw⟩, hw128⟩, hRows⟩, hCols⟩, hEb⟩, _hSlices⟩, hSel⟩, hMat⟩
      subst hw128 hSel
      have hFragCnt : (lookupSmemTile hk.smemTiles smemId).loadFragCount .b128 = 2 := by
        simp [SmemTileSpec.loadFragCount, hMat, SmemTileSpec.rowFrags,
          SmemTileSpec.rowBytes, hCols, hEb, GWidth.dwords]
      have hF0 : emitMatrixSmemFragAddrSpec (lookupSmemTile hk.smemTiles smemId) .b128 0 .single =
          emitMatrixSmemFragAddr 0 := by
        simp [emitMatrixSmemFragAddrSpec, emitMatrixSmemFragAddr, SmemTileSpec.rowFrags,
          SmemTileSpec.rowBytes, SmemTileSpec.rowByteShift, hRows, hCols, hEb, GWidth.dwords]
      have hF1 : emitMatrixSmemFragAddrSpec (lookupSmemTile hk.smemTiles smemId) .b128 1 .single =
          emitMatrixSmemFragAddr 1 := by
        simp [emitMatrixSmemFragAddrSpec, emitMatrixSmemFragAddr, SmemTileSpec.rowFrags,
          SmemTileSpec.rowBytes, SmemTileSpec.rowByteShift, hRows, hCols, hEb, GWidth.dwords]
      dsimp only [lowerHStmtRawAux]
      rw [if_pos hMat, hFragCnt]
      simp only [emitLoadFromSmemFrags, hF0, hF1, GWidth.dwords, Nat.zero_mul, Nat.add_zero, Nat.one_mul]
      rw [hArch, tileRegBase_eq_phys]
      let spec := lookupSmemTile hk.smemTiles smemId
      let off := spec.stageOffset stageIdx
      have hBase8 := tileRegBase_ge8 dst
      refine .seq _ _
        (.seq _ (fun bv2 => ∃ bv1,
            (bv1.hbm = bv₀.hbm ∧ bv1.lds = bv₀.lds ∧
             bv1.kernarg = bv₀.kernarg ∧
             bv1.sgprs = bv₀.sgprs ∧
             (∀ l, bv1.vgprs l 0 = bv₀.vgprs l 0) ∧
             (∀ l r, 8 ≤ r → bv1.vgprs l r = bv₀.vgprs l r) ∧
             (∀ l, (bv1.vgprs l 4).toNat = matSmemFragOff 0 l)) ∧
            bv2 = execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst) 4) 4 off) bv1)
          (emitMatrixSmemFragAddr_bvWP 0 (Or.inl rfl) bv₀ hMatch.lane_eq)
          (fun bv1 h1 => .atomic bv1 rfl rfl ⟨bv1, h1, rfl⟩)) ?_
      intro bv2 ⟨bv1, ⟨hb1, hl1, _, hs1, hv0_1, hv8_1, hv4_1⟩, hbv2⟩
      subst hbv2
      dsimp only [execBvInstr, GWidth.dwords]
      let raw0 : Fin 32 → Nat → BitVec 32 := fun l d => bv1.lds ((bv1.vgprs l 4).toNat + off + 4 * d)
      rcases bvWriteSpanDwords_vgpr_summary bv1 (tileRegBase dst) 4 raw0 with
        ⟨ch2, cl2, _, cs2, _, _, cv2⟩
      have hV0_2 : ∀ l : Fin 32,
          (bvWriteSpanDwords bv1 (GRegSpan.v (tileRegBase dst) 4) 4 raw0).vgprs l 0 = BitVec.ofNat 32 l.val :=
        fun l => by
          rw [cv2, hWriteSpan_lt bv1.vgprs l (by omega : 0 < tileRegBase dst), hv0_1 l, hMatch.lane_eq l]
      refine .seq _ _ (emitMatrixSmemFragAddr_bvWP 1 (Or.inr rfl)
        (execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst) 4) 4 off) bv1) hV0_2) ?_
      intro bv3 ⟨hb3, hl3, _, hs3, hv0_3, hv8_3, hv4_3⟩
      dsimp only [execBvInstr, GWidth.dwords] at hb3 hl3 hs3 hv0_3 hv8_3 hv4_3
      refine .atomic bv3 rfl rfl ?_
      dsimp only [execBvInstr, GWidth.dwords]
      let raw1 : Fin 32 → Nat → BitVec 32 := fun l d => bv3.lds ((bv3.vgprs l 4).toNat + off + 4 * d)
      rcases bvWriteSpanDwords_vgpr_summary bv3 (tileRegBase dst + 4) 4 raw1 with
        ⟨ch4, cl4, _, cs4, _, _, cv4⟩
      let f0 : Fin 32 → Nat → BitVec 32 := fun l d => st.lds (off + matSmemFragOff 0 l + 4 * d)
      let f1 : Fin 32 → Nat → BitVec 32 := fun l d => st.lds (off + matSmemFragOff 1 l + 4 * d)
      have hv2_eq : ∀ l r, 8 ≤ r →
          (bvWriteSpanDwords bv1 (GRegSpan.v (tileRegBase dst) 4) 4
            (fun l d => bv1.lds ((bv1.vgprs l 4).toNat + off + 4 * d))).vgprs l r =
            hWriteSpan st.vregs (tileRegBase dst) 4 f0 l r := fun l r hr => by
        dsimp only [raw0] at cv2
        rw [cv2]
        by_cases hlt : r < tileRegBase dst
        · rw [hWriteSpan_lt bv1.vgprs l hlt, hWriteSpan_lt st.vregs l hlt, hv8_1 l r hr, hMatch.vregs_eq l r hr]
        · by_cases hge : tileRegBase dst + 4 ≤ r
          · rw [hWriteSpan_ge bv1.vgprs l hge, hWriteSpan_ge st.vregs l hge, hv8_1 l r hr, hMatch.vregs_eq l r hr]
          · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
            have hd : d < 4 := by omega
            rw [hWriteSpan_in bv1.vgprs l hd, hWriteSpan_in st.vregs l hd]
            simp only [f0, hl1, hMatch.lds_eq, hv4_1 l]
            congr 1; omega
      have hv4_eq : ∀ l r, 8 ≤ r →
          (bvWriteSpanDwords bv3 (GRegSpan.v (tileRegBase dst + 4) 4) 4 raw1).vgprs l r =
            hWriteSpan st.vregs (tileRegBase dst) 8
              (fun l d => if d < 4 then st.lds (off + matSmemFragOff 0 l + 4 * d)
                          else st.lds (off + matSmemFragOff 1 l + 4 * (d - 4))) l r := by
        intro l r hr
        dsimp only [raw0] at cl2
        rw [← hWriteSpan_split4 st.vregs (tileRegBase dst) f0 f1, cv4]
        by_cases hlt : r < tileRegBase dst + 4
        · rw [hWriteSpan_lt bv3.vgprs l hlt,
              hWriteSpan_lt (hWriteSpan st.vregs (tileRegBase dst) 4 f0) l hlt,
              hv8_3 l r hr, hv2_eq l r hr]
        · by_cases hge : tileRegBase dst + 8 ≤ r
          · rw [hWriteSpan_ge bv3.vgprs l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                hWriteSpan_ge (hWriteSpan st.vregs (tileRegBase dst) 4 f0) l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                hv8_3 l r hr, hv2_eq l r hr]
          · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + 4 + d := ⟨r - (tileRegBase dst + 4), by omega⟩
            have hd : d < 4 := by omega
            rw [hWriteSpan_in bv3.vgprs l hd,
                hWriteSpan_in (hWriteSpan st.vregs (tileRegBase dst) 4 f0) l hd]
            dsimp only [raw1, f1]
            rw [hl3, cl2, hl1, hMatch.lds_eq, hv4_3 l]
            congr 1; omega
      refine ⟨{ st with vregs := hWriteSpan st.vregs (tileRegBase dst) 8 (fun l d =>
          if d < 4 then st.lds (off + matSmemFragOff 0 l + 4 * d)
          else st.lds (off + matSmemFragOff 1 l + 4 * (d - 4))) }, ?_, rfl, hq⟩
      exact
        { hbm_eq := ch4.trans (hb3.trans (ch2.trans (hb1.trans hMatch.hbm_eq)))
          lds_eq := cl4.trans (hl3.trans (cl2.trans (hl1.trans hMatch.lds_eq)))
          wgX_eq := by rw [cs4, hs3, cs2, hs1, hMatch.wgX_eq]
          wgY_eq := by rw [cs4, hs3, cs2, hs1, hMatch.wgY_eq]
          ptrs_eq := fun idx hidx => by rw [cs4, hs3, cs2, hs1, hMatch.ptrs_eq idx hidx]
          u32s_eq := fun j hj => by rw [cs4, hs3, cs2, hs1, hMatch.u32s_eq j hj]
          loopIters_eq := fun id hid => by rw [cs4, hs3, cs2, hs1, hMatch.loopIters_eq id hid]
          loopLims_eq := fun id hid => by rw [cs4, hs3, cs2, hs1, hMatch.loopLims_eq id hid]
          lane_eq := fun l => by rw [cv4, hWriteSpan_lt _ l (by omega), hv0_3 l, hV0_2 l]
          vregs_eq := hv4_eq
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
  | tileContract accDst srcA srcB accSrc kind st hq =>
      intro _ bv₀ hMatch
      cases kind with
      | mfmaBf16 _ _ _ _ => simp [HStmt.wfMatRef] at hsWf
      | wmmaBf16 m n k mn =>
          simp only [HStmt.wfMatRef] at hsWf
          rcases (show m = 16 ∧ n = 16 ∧ k = 16 ∧
              accDst.isAccum = true ∧ accDst.id < regMapAccSlots ∧
              accSrc.isAccum = true ∧ accSrc.id < regMapAccSlots ∧
              srcA.isAccum = false ∧ srcA.id < regMapVecSlots ∧
              srcB.isAccum = false ∧ srcB.id < regMapVecSlots by
            split at hsWf <;> simp_all) with
            ⟨rfl, rfl, rfl, hAD, hADlt, hAS, hASlt, hA, hAlt, hB, hBlt⟩
          dsimp only [lowerHStmtRawAux]
          refine .atomic bv₀ rfl rfl ?_
          dsimp only [execBvInstr, execWmma16x16x16Bf16]
          simp only [↓reduceDIte, cast_eq]
          have hAccDstEq : physContractAcc hk.arch accDst = GRegSpan.v (tileRegBase accDst) 8 := by
            simp [physContractAcc, hArch, tileRegBase, hAD]
          rw [hAccDstEq]
          rcases bvWriteSpanDwords_vgpr_summary bv₀ (tileRegBase accDst) 8 _ with
            ⟨ch, cl, _, cs, _, _, cv⟩
          have hBase8 := tileRegBase_ge8 accDst
          have hBaseSrc8 := tileRegBase_ge8 accSrc
          have hSpanEq : hWriteSpan bv₀.vgprs (tileRegBase accDst) 8
              (fun (l : Fin 32) (ele : Nat) =>
                let row := wmmaRowOf l ele
                let col := wmmaColOf l
                let aRow : Fin 16 → BitVec 16 :=
                  fun k => wmmaExtractBf16 (fun l r => bv₀.vgprs l r) row (8 + 4 * (srcA.id % 40)) k.val
                let bCol : Fin 16 → BitVec 16 :=
                  fun k => wmmaExtractBf16 (fun l r => bv₀.vgprs l r) col (8 + 4 * (srcB.id % 40)) k.val
                let acc := bvReadSpanDword bv₀ (physContractAcc hk.arch accSrc) l ele
                HwFp.wmmaDot aRow bCol acc) =
              hWriteSpan bv₀.vgprs (tileRegBase accDst) 8 (wmmaTileStep st.vregs srcA srcB accSrc) := by
            apply hWriteSpan_congr
            intro l ele hEle
            simp only [wmmaTileStep]
            have ha : (fun k : Fin 16 => wmmaExtractBf16 (fun l r => bv₀.vgprs l r) (wmmaRowOf l ele) (8 + 4 * (srcA.id % 40)) k.val) =
                (fun k : Fin 16 => wmmaExtractBf16 st.vregs (wmmaRowOf l ele) (8 + 4 * (srcA.id % 40)) k.val) := by
              funext k
              have hl := l.isLt
              have hrow : wmmaRowOf l ele < 32 := by simp [wmmaRowOf]; omega
              simp only [wmmaExtractBf16, dif_pos hrow]
              rw [hMatch.vregs_eq ⟨wmmaRowOf l ele, hrow⟩ _ (by omega)]
            have hb : (fun k : Fin 16 => wmmaExtractBf16 (fun l r => bv₀.vgprs l r) (wmmaColOf l) (8 + 4 * (srcB.id % 40)) k.val) =
                (fun k : Fin 16 => wmmaExtractBf16 st.vregs (wmmaColOf l) (8 + 4 * (srcB.id % 40)) k.val) := by
              funext k
              have hl := l.isLt
              have hcol : wmmaColOf l < 32 := by simp [wmmaColOf]; omega
              simp only [wmmaExtractBf16, dif_pos hcol]
              rw [hMatch.vregs_eq ⟨wmmaColOf l, hcol⟩ _ (by omega)]
            have hAccEq : bvReadSpanDword bv₀ (physContractAcc hk.arch accSrc) l ele =
                st.vregs l (tileRegBase accSrc + ele) := by
              have hPhys : physContractAcc hk.arch accSrc = GRegSpan.v (tileRegBase accSrc) 8 := by
                simp [physContractAcc, hArch, tileRegBase, hAS]
              simp only [hPhys, bvReadSpanDword, GRegSpan.v]
              exact hMatch.vregs_eq l _ (by omega)
            rw [ha, hb, hAccEq]
          refine ⟨{ st with vregs := hWriteSpan st.vregs (tileRegBase accDst) 8 (wmmaTileStep st.vregs srcA srcB accSrc) },
            ?_, rfl, hq⟩
          exact
            { hbm_eq := ch.trans hMatch.hbm_eq
              lds_eq := cl.trans hMatch.lds_eq
              wgX_eq := by rw [cs, hMatch.wgX_eq]
              wgY_eq := by rw [cs, hMatch.wgY_eq]
              ptrs_eq := fun idx hidx => by rw [cs, hMatch.ptrs_eq idx hidx]
              u32s_eq := fun j hj => by rw [cs, hMatch.u32s_eq j hj]
              loopIters_eq := fun id hid => by rw [cs, hMatch.loopIters_eq id hid]
              loopLims_eq := fun id hid => by rw [cs, hMatch.loopLims_eq id hid]
              lane_eq := fun l => by rw [cv, hWriteSpan_lt _ l (by omega : 0 < tileRegBase accDst), hMatch.lane_eq l]
              vregs_eq := fun l r hr => by
                dsimp only [GRegSpan.v, GRegSpan.base] at cv ⊢
                rw [cv, hSpanEq]
                by_cases hlt : r < tileRegBase accDst
                · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hMatch.vregs_eq l r hr]
                · by_cases hge : tileRegBase accDst + 8 ≤ r
                  · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge, hMatch.vregs_eq l r hr]
                  · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase accDst + d := ⟨r - tileRegBase accDst, by omega⟩
                    have hd : d < 8 := by omega
                    rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
              ptrs_st := hMatch.ptrs_st
              u32s_st := hMatch.u32s_st }
  | storeMatrixTile srcAcc tid ldParamId perStoreElems perStoreTx width layout st hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfMatRef, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨hAcc, hAccLt⟩, hTid⟩, hLd⟩, hLayout⟩
      subst hLayout
      rcases hq with ⟨hLd16, hBound, hq⟩
      let ldSgpr := 20 + ldParamId % 16
      let ld := (st.u32s ldParamId).toNat
      have hLdLt16 : ldParamId < 16 := Nat.lt_of_lt_of_le hLd hU32Len
      have hLdMod : ldParamId % 16 = ldParamId := Nat.mod_eq_of_lt hLdLt16
      have hLdSgprEq : bv₀.sgprs ldSgpr = BitVec.ofNat 32 ld := by
        simp [ldSgpr, hLdMod, ld, hMatch.u32s_eq ldParamId hLd, hMatch.u32s_st]
      have hAccRegEq : (physTileReg hk.arch srcAcc).base = tileRegBase srcAcc := by
        rw [← tileRegBase_eq_phys, hArch]
      dsimp only [lowerHStmtRawAux]
      have hLayCta : ({ elemBytes := 4 } : MatrixTileSpec).ctaTileWaves ≤ 1 := by decide
      have hLayRowSh : ({ elemBytes := 4 } : MatrixTileSpec).rowShift = 4 := by decide
      have hLayColSh : ({ elemBytes := 4 } : MatrixTileSpec).colShift = 4 := by decide
      have hLayEbSh : ({ elemBytes := 4 } : MatrixTileSpec).elemByteShift = 2 := by decide
      have hLayCols : ({ elemBytes := 4 } : MatrixTileSpec).cols = 16 := by decide
      have hLayFsSh : ({ elemBytes := 4 } : MatrixTileSpec).fragStrideShift = 3 := by decide
      have hAddrSpecEq :
          emitMatrixStoreAddrSpec { elemBytes := 4 } ldParamId =
            .seq (.seq (.letScalar 36 (.shl 4) 3 0)
                  (.seq (.letScalar 36 .mul 36 ldSgpr)
                  (.seq (.letScalar 37 (.shl 4) 2 0)
                  (.seq (.letScalar 36 .add 36 37)
                        (.letScalar 36 (.shl 2) 36 0)))))
                 (.seq (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm 4, .reg (GRegSpan.v 0 1)] 0)
                        (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
                        (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 15] 0)
                        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 5 1)] 0)
                        (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
                        (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
                              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0)))))))
                       (.letScalar 37 (.shl 3) ldSgpr 0)) := by
        simp only [emitMatrixStoreAddrSpec, hLayCta, ↓reduceIte,
          hLayRowSh, hLayColSh, hLayEbSh, hLayCols, hLayFsSh]
        rfl
      rw [hAccRegEq, hAddrSpecEq]
      refine .seq (fun bv3 => HMatrixMatchesBv hk ptrs u32s st bv3 ∧
        bv3.sgprs 37 = BitVec.ofNat 32 (8 * ld) ∧
        (∀ l : Fin 32, bv3.vgprs l 4 =
          BitVec.ofNat 32 (4 * ((16 * st.wgY + wmmaRowOf l 0) * ld + (16 * st.wgX + wmmaColOf l)))) ∧
        (∀ l : Fin 32, ∀ e : Nat, 0 ≤ e → e < 8 →
          bv3.vgprs l (tileRegBase srcAcc + e) = st.readTile srcAcc l e)) _ ?_ ?_
      · -- 1. sBase -> s[36] = ofNat 32 (4 * (16 * wgY * ld + 16 * wgX))
        have hSbase : BvGStmtWP
            (.seq (.letScalar 36 (.shl 4) 3 0)
            (.seq (.letScalar 36 .mul 36 ldSgpr)
            (.seq (.letScalar 37 (.shl 4) 2 0)
            (.seq (.letScalar 36 .add 36 37)
                  (.letScalar 36 (.shl 2) 36 0))))) bv₀
            (fun bv1 =>
              bv1.hbm = bv₀.hbm ∧ bv1.lds = bv₀.lds ∧ bv1.kernarg = bv₀.kernarg ∧ bv1.vgprs = bv₀.vgprs ∧
              bv1.sgprs 36 = BitVec.ofNat 32 (4 * (16 * st.wgY * ld + 16 * st.wgX)) ∧
              (∀ s, s ≤ 35 ∨ 40 ≤ s → bv1.sgprs s = bv₀.sgprs s)) := by
          refine .seq (fun b => b = execBvInstr (.sLshlB32 36 3 4) bv₀) _ (.atomic bv₀ rfl rfl rfl) ?_
          intro b h1; subst h1
          refine .seq (fun b => b = execBvInstr (.sMulI32 36 36 ldSgpr) _) _ (.atomic _ rfl rfl rfl) ?_
          intro b h2; subst h2
          refine .seq (fun b => b = execBvInstr (.sLshlB32 37 2 4) _) _ (.atomic _ rfl rfl rfl) ?_
          intro b h3; subst h3
          refine .seq (fun b => b = execBvInstr (.sAddU32 36 36 37) _) _ (.atomic _ rfl rfl rfl) ?_
          intro b h4; subst h4
          refine .atomic _ rfl rfl ?_
          dsimp only [execBvInstr]
          have h4m : 4 &&& 31 = 4 := by decide
          have h2m : 2 &&& 31 = 2 := by decide
          refine ⟨rfl, rfl, rfl, rfl, ?_, fun s hs => by
            rw [bvSetIdx_of_ne _ _ (by omega), bvSetIdx_of_ne _ _ (by omega),
                bvSetIdx_of_ne _ _ (by omega), bvSetIdx_of_ne _ _ (by omega),
                bvSetIdx_of_ne _ _ (by omega)]⟩
          simp only [bvSetIdx_same,
            bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 37),
            bvSetIdx_of_ne _ _ (by decide : (2 : Nat) ≠ 36),
            bvSetIdx_of_ne _ _ (by omega : ldSgpr ≠ 36),
            hMatch.wgX_eq, hMatch.wgY_eq, hLdSgprEq, h4m, h2m,
            bv_shl_eq_mul_pow _ (by decide : 4 < 32),
            bv_shl_eq_mul_pow _ (by decide : 2 < 32),
            show (2 ^ 4 : Nat) = 16 by decide, show (2 ^ 2 : Nat) = 4 by decide,
            ← BitVec.ofNat_mul, ← BitVec.ofNat_mul, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
          congr 1; ring
        refine .seq _ _ hSbase ?_
        intro bv1 ⟨hb1, hl1, _, hv1, hs36_1, hPres1⟩
        have hsLd1 : bv1.sgprs ldSgpr = BitVec.ofNat 32 ld := by
          rw [hPres1 ldSgpr (Or.inl (by omega)), hLdSgprEq]
        have hV0_1 : ∀ l : Fin 32, bv1.vgprs l 0 = BitVec.ofNat 32 l.val := fun l => by
          rw [hv1, hMatch.lane_eq l]
        -- 2. vInit -> v[4] = ofNat 32 (4 * ((16*wgY + wmmaRowOf l 0)*ld + (16*wgX + wmmaColOf l)))
        have hVinitA : ∀ {rest : GStmt} {Q : BvWaveState 32 → Prop},
            (∀ bv1a,
              (bv1a.hbm = bv₀.hbm ∧ bv1a.lds = bv₀.lds ∧
              (∀ s, s ≤ 35 ∨ 40 ≤ s → bv1a.sgprs s = bv₀.sgprs s) ∧
              bv1a.sgprs 36 = BitVec.ofNat 32 (4 * (16 * st.wgY * ld + 16 * st.wgX)) ∧
              (∀ l : Fin 32, bv1a.vgprs l 0 = BitVec.ofNat 32 l.val) ∧
              (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv1a.vgprs l r = st.vregs l r) ∧
              (∀ l : Fin 32, bv1a.vgprs l 4 = BitVec.ofNat 32 (ld * (l.val / 16))) ∧
              (∀ l : Fin 32, bv1a.vgprs l 5 = BitVec.ofNat 32 (l.val % 16))) →
              BvGStmtWP rest bv1a Q) →
            BvGStmtWP
              (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm 4, .reg (GRegSpan.v 0 1)] 0)
              (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
              (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 15] 0)
              (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 5 1)] 0) rest)))) bv1 Q := by
          intro rest Q k
          have hDec16 : ∀ l : Fin 32,
              ((BitVec.ofNat 32 l.val >>> ((4#32).toNat &&& 31)) = BitVec.ofNat 32 (l.val / 16)) ∧
              ((BitVec.ofNat 32 l.val &&& 15#32) = BitVec.ofNat 32 (l.val % 16)) := by decide
          refine .seq (fun b => b = execBvInstr (.vAluOp .shr (GRegSpan.v 4 1) [.imm 4, .reg (GRegSpan.v 0 1)]) bv1)
            _ (.atomic bv1 rfl rfl rfl) ?_
          intro b h1; subst h1
          refine .seq (fun b => b = execBvInstr (.vAluOp .mulLo (GRegSpan.v 4 1) [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)]) _)
            _ (.atomic _ rfl rfl rfl) ?_
          intro b h2; subst h2
          refine .seq (fun b => b = execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm 15]) _)
            _ (.atomic _ rfl rfl rfl) ?_
          intro b h3; subst h3
          refine .seq (fun b => b = execBvInstr (.vAluOp .and_ (GRegSpan.v 5 1) [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 5 1)]) _)
            _ (.atomic _ rfl rfl rfl) ?_
          intro b h4; subst h4
          refine k _ ⟨hb1, hl1, hPres1, hs36_1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
          · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5), hV0_1 l]
          · simp only [execBvInstr, bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5), hv1, hMatch.vregs_eq l r hr]
          · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
              List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
              GRegSpan.v, GRegSpan.s, GRegSpan.base, GRegSpan.kind, Nat.add_zero,
              bvSetLaneReg_same, bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
              hsLd1, hV0_1 l, (hDec16 l).1, ← BitVec.ofNat_mul]
          · simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
              List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
              GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, bvSetLaneReg_same,
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5), hV0_1 l, (hDec16 l).2]
        have hVinit : BvGStmtWP
            (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm 4, .reg (GRegSpan.v 0 1)] 0)
            (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
            (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 15] 0)
            (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 5 1)] 0)
            (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
            (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
                  (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0))))))) bv1
            (fun bv2 =>
              bv2.hbm = bv₀.hbm ∧ bv2.lds = bv₀.lds ∧
              (∀ s, s ≤ 35 ∨ 40 ≤ s → bv2.sgprs s = bv₀.sgprs s) ∧
              (∀ l : Fin 32, bv2.vgprs l 0 = BitVec.ofNat 32 l.val) ∧
              (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv2.vgprs l r = st.vregs l r) ∧
              (∀ l : Fin 32, bv2.vgprs l 4 =
                BitVec.ofNat 32 (4 * ((16 * st.wgY + wmmaRowOf l 0) * ld + (16 * st.wgX + wmmaColOf l))))) := by
          refine hVinitA ?_
          intro bv1a ⟨hb1a, hl1a, hPres1a, hs36_1a, hV0_1a, hv8_1a, hv4_1a, hv5_1a⟩
          refine .seq (fun b => b = execBvInstr (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)]) bv1a)
            _ (.atomic bv1a rfl rfl rfl) ?_
          intro b h5; subst h5
          refine .seq (fun b => b = execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)]) _)
            _ (.atomic _ rfl rfl rfl) ?_
          intro b h6; subst h6
          refine .atomic _ rfl rfl ?_
          dsimp only [execBvInstr]
          have h2m : (2#32).toNat &&& 31 = 2 := by decide
          refine ⟨hb1a, hl1a, hPres1a, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
          · simp only [bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4), hV0_1a l]
          · simp only [bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4), hv8_1a l r hr]
          · simp only [bvWriteSpanDwords_vgpr1]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
              List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
              GRegSpan.v, GRegSpan.s, GRegSpan.base, GRegSpan.kind, Nat.add_zero,
              bvSetLaneReg_same, hs36_1a, hv4_1a l, hv5_1a l, h2m,
              ← BitVec.ofNat_add, bv_shl_eq_mul_pow _ (by decide : 2 < 32),
              show (2 ^ 2 : Nat) = 4 by decide, ← BitVec.ofNat_mul]
            congr 1; simp only [wmmaRowOf, wmmaColOf]; ring
        refine .seq _ _ hVinit ?_
        intro bv2 ⟨hb2, hl2, hPres2, hV0_2, hv8_2, hv4_2⟩
        -- 3. sStep -> s[37] = ofNat 32 (8 * ld)
        refine .atomic bv2 rfl rfl ?_
        dsimp only [execBvInstr]
        have h3m : 3 &&& 31 = 3 := by decide
        have hs37_3 : bvSetIdx bv2.sgprs 37 (bv2.sgprs ldSgpr <<< (3 &&& 31)) 37 =
            BitVec.ofNat 32 (8 * ld) := by
          simp only [bvSetIdx_same, hPres2 ldSgpr (Or.inl (by omega)), hLdSgprEq, h3m,
            bv_shl_eq_mul_pow _ (by decide : 3 < 32), show (2 ^ 3 : Nat) = 8 by decide, ← BitVec.ofNat_mul]
          congr 1; ring
        have hMatch3 : HMatrixMatchesBv hk ptrs u32s st
            { bv2 with sgprs := bvSetIdx bv2.sgprs 37 (bv2.sgprs ldSgpr <<< (3 &&& 31))
                       scc := decide (bv2.sgprs ldSgpr <<< (3 &&& 31) ≠ 0#32) } :=
          { hbm_eq := hb2.trans hMatch.hbm_eq
            lds_eq := hl2.trans hMatch.lds_eq
            wgX_eq := by simp only [bvSetIdx_of_ne _ _ (by decide : 2 ≠ 37), hPres2 2 (by omega), hMatch.wgX_eq]
            wgY_eq := by simp only [bvSetIdx_of_ne _ _ (by decide : 3 ≠ 37), hPres2 3 (by omega), hMatch.wgY_eq]
            ptrs_eq := fun idx hidx => by
              have hi8 : idx < 8 := Nat.lt_of_lt_of_le hidx hPtrLen
              obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
              have hp1 : physPtrSaddr idx ≤ 35 := by omega
              have hp2 : physPtrSaddr idx + 1 ≤ 35 := by omega
              have hne1 : physPtrSaddr idx ≠ 37 := by omega
              have hne2 : physPtrSaddr idx + 1 ≠ 37 := by omega
              simp only [bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2,
                hPres2 _ (Or.inl hp1), hPres2 _ (Or.inl hp2), hMatch.ptrs_eq idx hidx]
            u32s_eq := fun j hj => by
              have hj35 : 20 + j ≤ 35 := by omega
              have hne : 20 + j ≠ 37 := by omega
              simp only [bvSetIdx_of_ne _ _ hne, hPres2 _ (Or.inl hj35), hMatch.u32s_eq j hj]
            loopIters_eq := fun id hid => by
              have hid40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
              have hne : physLoopIterSgpr id ≠ 37 := by omega
              simp only [bvSetIdx_of_ne _ _ hne, hPres2 _ (Or.inr hid40), hMatch.loopIters_eq id hid]
            loopLims_eq := fun id hid => by
              have hid40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
              have hne : physLoopLimSgpr id ≠ 37 := by omega
              simp only [bvSetIdx_of_ne _ _ hne, hPres2 _ (Or.inr hid40), hMatch.loopLims_eq id hid]
            lane_eq := hV0_2
            vregs_eq := hv8_2
            ptrs_st := hMatch.ptrs_st
            u32s_st := hMatch.u32s_st }
        have hBase8 := tileRegBase_ge8 srcAcc
        exact ⟨hMatch3, hs37_3, hv4_2, fun l e _ _ => hv8_2 l _ (by omega)⟩
      · intro bv3 ⟨hMatch3, hs37_3, hv4_2, hAcc3⟩
        have hBase8 := tileRegBase_ge8 srcAcc
        refine .mono
          (emitStoreMatrixElemsAux_loop_bvWP hk ptrs u32s hPtrLen (tileRegBase srcAcc) tid ld
            perStoreElems perStoreTx hTid hBase8 8 0 (le_refl _) st bv3
            (fun l ele => st.readTile srcAcc l ele) hMatch3 hAcc3 hs37_3 hv4_2 hBound) ?_
        intro bvF hMF
        refine ⟨_, hMF, rfl, ?_⟩
        simpa [matStoreHbm] using hq
  | @pipelinedLoop Inv Mid n tag iterId halfTrips prolog s0 s1 epilog st₀ Q
      hIter0 hLimN hNlt hPr hInvIter hS0 hS1 hInvEnd hEp ihPr ih0 ih1 ihEp =>
      intro loopIters bv₀ hMatch
      simp only [HStmt.wfMatRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨_, hIterLt⟩, _⟩, hWfPr⟩, hWf0⟩, hWf1⟩, hWfEp⟩
      dsimp only [lowerHStmtRawAux]
      let BvInv (i : Nat) (bv : BvWaveState 32) : Prop :=
        ∃ hst : HMatrixState, HMatrixMatchesBv hk ptrs u32s hst bv ∧ hst.loopLims = st₀.loopLims ∧ Inv i hst
      let BvMid (i : Nat) (bv : BvWaveState 32) : Prop :=
        ∃ hst : HMatrixState, HMatrixMatchesBv hk ptrs u32s hst bv ∧ hst.loopLims = st₀.loopLims ∧ Mid i hst
      refine BvGStmtWP.pingPong BvInv BvMid n
        (ihPr false hWfPr loopIters bv₀ hMatch) ?_ ?_ ?_ ?_ ?_
      · intro i hi bv ⟨hst, hm, hl, hInv⟩
        rw [hm.loopIters_eq iterId hIterLt, hInvIter i hi hst hInv,
            hm.loopLims_eq iterId hIterLt, hl, hLimN,
            bv32_ofNat_lt_eq i n (lt_trans hi hNlt) hNlt]
        exact hi
      · intro i hi bv ⟨hst, hm, hl, hInv⟩
        have hmScc : HMatrixMatchesBv hk ptrs u32s hst { bv with scc := true } :=
          ⟨hm.hbm_eq, hm.lds_eq, hm.wgX_eq, hm.wgY_eq, hm.ptrs_eq, hm.u32s_eq,
           hm.loopIters_eq, hm.loopLims_eq, hm.lane_eq, hm.vregs_eq, hm.ptrs_st, hm.u32s_st⟩
        refine .mono (ih0 i hi hst hInv false hWf0 (loopIters ++ [(physLoopIterSgpr iterId, hk.ctaThreads)])
          { bv with scc := true } hmScc) ?_
        intro bvM ⟨hstM, hmM, hlM, hMid⟩
        exact ⟨hstM, hmM, hlM.trans hl, hMid⟩
      · intro i hi bv bvM _ ⟨hstM, hmM, hlM, hMid⟩
        refine .mono (ih1 i hi hstM hMid false hWf1 (loopIters ++ [(physLoopIterSgpr iterId, hk.ctaThreads)])
          bvM hmM) ?_
        intro bvN ⟨hstN, hmN, hlN, hInvNext⟩
        let hstNext : HMatrixState :=
          { hstN with loopIters := bvSetIdx hstN.loopIters (iterId % 18) (hstN.loopIters iterId + 1#32) }
        refine ⟨hstNext, ?_, hlN.trans hlM, hInvNext⟩
        dsimp only [execBvInstr]
        exact
          { hbm_eq := hmN.hbm_eq
            lds_eq := hmN.lds_eq
            wgX_eq := by
              simp only [bvSetIdx_of_ne _ _ (show (2 : Nat) ≠ physLoopIterSgpr iterId by
                simp [physLoopIterSgpr]; omega)]
              exact hmN.wgX_eq
            wgY_eq := by
              simp only [bvSetIdx_of_ne _ _ (show (3 : Nat) ≠ physLoopIterSgpr iterId by
                simp [physLoopIterSgpr]; omega)]
              exact hmN.wgY_eq
            ptrs_eq := fun idx hidx => by
              have hp35 : physPtrSaddr idx + 1 < 40 := by simp [physPtrSaddr]; omega
              simp only [
                bvSetIdx_of_ne _ _ (show physPtrSaddr idx ≠ physLoopIterSgpr iterId by
                  simp [physLoopIterSgpr]; omega),
                bvSetIdx_of_ne _ _ (show physPtrSaddr idx + 1 ≠ physLoopIterSgpr iterId by
                  simp [physLoopIterSgpr]; omega)]
              exact hmN.ptrs_eq idx hidx
            u32s_eq := fun j hj => by
              have hj35 : 20 + j < 40 := by omega
              simp only [bvSetIdx_of_ne _ _ (show 20 + j ≠ physLoopIterSgpr iterId by
                simp [physLoopIterSgpr]; omega)]
              exact hmN.u32s_eq j hj
            loopIters_eq := fun id hid => by
              by_cases heq : id = iterId
              · subst heq
                simp only [bvSetIdx_same, hstNext, Nat.mod_eq_of_lt hid]
                rw [hmN.loopIters_eq id hid]
              · have hne : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
                  simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIterLt]; omega
                have hneMod : id ≠ iterId % 18 := by rw [Nat.mod_eq_of_lt hIterLt]; exact heq
                simp only [bvSetIdx_of_ne _ _ hne, hstNext, bvSetIdx_of_ne _ _ hneMod]
                exact hmN.loopIters_eq id hid
            loopLims_eq := fun id hid => by
              have hne : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopLimSgpr, physLoopIterSgpr]; omega
              simp only [bvSetIdx_of_ne _ _ hne]
              exact hmN.loopLims_eq id hid
            lane_eq := hmN.lane_eq
            vregs_eq := hmN.vregs_eq
            ptrs_st := hmN.ptrs_st
            u32s_st := hmN.u32s_st }
      · intro bv ⟨hstN, hmN, hlN, hInvN⟩
        rw [hmN.loopIters_eq iterId hIterLt, hInvEnd hstN hInvN,
            hmN.loopLims_eq iterId hIterLt, hlN, hLimN,
            bv32_ofNat_lt_eq n n hNlt hNlt]
        omega
      · intro bvN ⟨hstN, hmN, hlN, hInvN⟩
        have hmNScc : HMatrixMatchesBv hk ptrs u32s hstN { bvN with scc := false } :=
          ⟨hmN.hbm_eq, hmN.lds_eq, hmN.wgX_eq, hmN.wgY_eq, hmN.ptrs_eq, hmN.u32s_eq,
           hmN.loopIters_eq, hmN.loopLims_eq, hmN.lane_eq, hmN.vregs_eq, hmN.ptrs_st, hmN.u32s_st⟩
        refine .mono (ihEp hstN hInvN false hWfEp loopIters { bvN with scc := false } hmNScc) ?_
        intro bvF ⟨hstF, hmF, hlF, hqF⟩
        exact ⟨hstF, hmF, hlF.trans hlN, hqF⟩

-- ===========================================================================
-- 4. Top-Level Matrix `BvCfgExec` Refinement & BF16 WMMA Numerical Bridge
-- ===========================================================================

/-- Automated end-to-end refinement theorem for double-buffered RDNA3 Wave32 WMMA kernels:
from `HMatrixExecWP hk hk.body initHst Q` directly to compiled `BvCfgExec vk.compiled` hardware execution. -/
theorem lowerHKernel_matrix_refines_bvCfgExec_wp (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForMatrixRefinement = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    {Q : HMatrixState → Prop}
    (hExecWP : HMatrixExecWP hk hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ => 0#32 } Q) :
    ∃ stF : BvWaveState 32,
      BvCfgExec vk.compiled
        (abiInitBvWaveState 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∃ hstF : HMatrixState,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = hstF.vregs l r) ∧
        Q hstF := by
  have hwf' := hwf
  simp only [HKernel.wfForMatrixRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hCta⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hBodyWf⟩, hNoHoist⟩
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hNoHoist
  let initBv := abiInitBvWaveState 32 (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  have hAbiWP := abi_init_matrix_prologue hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
  have hRawWP : BvGStmtWP (lowerHKernelRaw hk) initBv
      (fun bvF => ∃ hstF, HMatrixMatchesBv hk ptrs u32s hstF bvF ∧ Q hstF) := by
    unfold lowerHKernelRaw
    rw [hNoHo]
    refine .seq _ _ hAbiWP fun bv1 hm1 => .mono
      (lowerHStmtRawAux_matrix_refines_bvGStmtWP hk ptrs u32s hwf true hBodyWf hExecWP [] bv1 hm1) ?_
    intro bvF ⟨hstF, hmF, _, hqF⟩
    exact ⟨hstF, hmF, hqF⟩
  have hSyncedWP : BvGStmtWP (insertAutoSync hk.arch (lowerHKernelRaw hk)) initBv
      (fun bvF => ∃ hstF, HMatrixMatchesBv hk ptrs u32s hstF bvF ∧ Q hstF) :=
    insertAutoSync_preserves_bvExec hk.arch hRawWP
  have hCfg := bvGStmtWP_implies_bvCfgExec (lowerHKernel hk) initBv hSyncedWP
  rcases hCfg with ⟨stF, hExecCfg, hstF, hmF, hqF⟩
  have hComp : vk.compiled = compileKernel (lowerHKernel hk) := by
    simp only [VerifiedKernel.compiled, hVk]
  have hAbiEq : vk.kernel.abi = buildAbiConfig hk := by
    simp [hVk, lowerHKernel]
  have hExecFinal : BvCfgExec vk.compiled
      (abiInitBvWaveState 32 vk.kernel.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF := by
    simpa [hComp, hAbiEq] using hExecCfg
  exact ⟨stF, hExecFinal, hstF, hmF.hbm_eq, hmF.lds_eq, hmF.vregs_eq, hqF⟩

/-- Bit-exact 16×16×16 BF16->FP32 WMMA numerical bridge over natural-number inputs `< 256`
and bounded FP32 accumulator sums `< 2 ^ 24`. -/
theorem wmmaStep_nat_acc (vregs : Fin 32 → Nat → BitVec 32) (srcA srcB accSrc : TileReg)
    (l : Fin 32) (ele : Nat) (A B : Fin 16 → Nat) (c0 : Nat)
    (hA : ∀ k, A k < 256) (hB : ∀ k, B k < 256)
    (hExtA : ∀ k : Fin 16,
      wmmaExtractBf16 vregs (wmmaRowOf l ele) (8 + 4 * (srcA.id % 40)) k.val = natToBf16Bits (A k))
    (hExtB : ∀ k : Fin 16,
      wmmaExtractBf16 vregs (wmmaColOf l) (8 + 4 * (srcB.id % 40)) k.val = natToBf16Bits (B k))
    (hAcc : vregs l (tileRegBase accSrc + ele) = natToF32Bits c0)
    (hTot : c0 + (List.finRange 16).foldl (fun s k => s + A k * B k) 0 < 2 ^ 24)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    wmmaTileStep vregs srcA srcB accSrc l ele =
      natToF32Bits (c0 + (List.finRange 16).foldl (fun s k => s + A k * B k) 0) := by
  simp only [wmmaTileStep]
  have hAfn : (fun k : Fin 16 => wmmaExtractBf16 vregs (wmmaRowOf l ele) (8 + 4 * (srcA.id % 40)) k.val) =
      (fun k => natToBf16Bits (A k)) := funext hExtA
  have hBfn : (fun k : Fin 16 => wmmaExtractBf16 vregs (wmmaColOf l) (8 + 4 * (srcB.id % 40)) k.val) =
      (fun k => natToBf16Bits (B k)) := funext hExtB
  rw [hAfn, hBfn, hAcc]
  exact hW A B c0 hA hB hTot

end OpLean.High


