/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveMatrixRefinement

/-!
# Multi-Wave `StrongIR` Matrix Verification & Automation Library (`OpLean.High.MatrixAuto`)

Kernel-independent verification primitives for cooperative multi-wave RDNA3 WMMA kernels:
1. **Unrestricted `BitVec 16` BF16→FP32 WMMA Specification (`wmmaBlockDotBv`)**:
   proves bit-exact refinement for arbitrary `BitVec 16` matrix inputs (`loadFromSmem_wg_extractBf16_bv`,
   `wmma_frag_step_bv`, `wgMat_storeSubTile_step_bv`), plus `wmmaBlockDotBv_nat` deriving exact
   integer matrix multiplication as a corollary.
2. **Bundled Metadata & Interval Frame Predicates (`WgStateMetaEq`, `VRegFrame`, `LdsFrame`)**:
   replaces manual 7-tuple equality threading and `Or.inl`/`Or.inr` register preservation chains with
   machine-checkable relational summaries consumed by `wg_meta`, `wg_frame`, and `wg_lds_eq`.
3. **ANF-CPS Weakest-Precondition Step Lemmas (`wgMat_seq_*`)**:
   steps `HWgMatrixExecWP` forward over `skip`, `syncThreads`, `tileZero`, `loadMatrixTile`,
   `stageToSmem`, `loadFromSmem`, `tileContract`, and `storeMatrixTile` without expanding `hWriteSpan`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Unrestricted `BitVec 16` BF16→FP32 WMMA Spec & Numerical Bridge
-- ===========================================================================

/-- Exact hardware-faithful BF16×BF16→FP32 WMMA accumulation across `m` `K=16` tiles for
arbitrary `BitVec 16` input matrices `Amat` (row-major) and `BmatT` (transposed / col-major). -/
def wmmaBlockDotBv (Amat BmatT : Nat → Nat → BitVec 16) (m r c : Nat) : BitVec 32 :=
  (List.range m).foldl
    (fun acc t =>
      HwFp.wmmaDot
        (fun k => Amat r (16 * t + k.val))
        (fun k => BmatT c (16 * t + k.val))
        acc)
    0#32

@[simp] theorem wmmaBlockDotBv_zero (Amat BmatT : Nat → Nat → BitVec 16) (r c : Nat) :
    wmmaBlockDotBv Amat BmatT 0 r c = 0#32 := rfl

theorem wmmaBlockDotBv_succ (Amat BmatT : Nat → Nat → BitVec 16) (m r c : Nat) :
    wmmaBlockDotBv Amat BmatT (m + 1) r c =
      HwFp.wmmaDot
        (fun k => Amat r (16 * m + k.val))
        (fun k => BmatT c (16 * m + k.val))
        (wmmaBlockDotBv Amat BmatT m r c) := by
  simp [wmmaBlockDotBv, List.range_succ]

/-- Exact integer dot sum across `m` `K=16` blocks for bounded-integer corollaries. -/
def matNatDotSum (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) : Nat :=
  (List.range m).foldl
    (fun s t => s + (List.finRange 16).foldl
      (fun s' k => s' + Amat r (16 * t + k.val) * BmatT c (16 * t + k.val)) 0)
    0

omit [OpLean.Lang.HwFp] in
@[simp] theorem matNatDotSum_zero (Amat BmatT : Nat → Nat → Nat) (r c : Nat) :
    matNatDotSum Amat BmatT 0 r c = 0 := rfl

omit [OpLean.Lang.HwFp] in
theorem matNatDotSum_succ (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) :
    matNatDotSum Amat BmatT (m + 1) r c =
      matNatDotSum Amat BmatT m r c +
        (List.finRange 16).foldl
          (fun s' k => s' + Amat r (16 * m + k.val) * BmatT c (16 * m + k.val)) 0 := by
  simp [matNatDotSum, List.range_succ]

omit [OpLean.Lang.HwFp] in
theorem matNatDotSum_le_mono (Amat BmatT : Nat → Nat → Nat) (m n r c : Nat) (hmn : m ≤ n) :
    matNatDotSum Amat BmatT m r c ≤ matNatDotSum Amat BmatT n r c := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hmn
  induction d with
  | zero => simp
  | succ d ih =>
      rw [← Nat.add_assoc, matNatDotSum_succ]
      exact Nat.le_trans (ih (by omega)) (Nat.le_add_right _ _)

omit [OpLean.Lang.HwFp] in
private lemma matRange_foldl_add_split (f : Nat → Nat) (a b : Nat) :
    (List.range (a + b)).foldl (fun s k => s + f k) 0 =
      (List.range a).foldl (fun s k => s + f k) 0 +
      (List.range b).foldl (fun s k => s + f (a + k)) 0 := by
  induction b with
  | zero => simp
  | succ b ih =>
      rw [← Nat.add_assoc, List.range_succ, List.foldl_concat, List.range_succ, List.foldl_concat, ih]
      omega

omit [OpLean.Lang.HwFp] in
private lemma matRange_foldl_eq_sum_fin (f : Nat → Nat) (n : Nat) :
    (List.range n).foldl (fun s k => s + f k) 0 = ∑ k : Fin n, f k.val := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [List.range_succ, List.foldl_concat, ih, Fin.sum_univ_castSucc]
      rfl

omit [OpLean.Lang.HwFp] in
private lemma matFinRange16_foldl_eq_range (f : Nat → Nat) :
    (List.finRange 16).foldl (fun s k => s + f k.val) 0 =
      (List.range 16).foldl (fun s k => s + f k) 0 := by
  have hMap : (List.finRange 16).map Fin.val = List.range 16 := by decide
  have h1 : ∀ (xs : List (Fin 16)) (a : Nat),
      xs.foldl (fun s k => s + f k.val) a = (xs.map Fin.val).foldl (fun s k => s + f k) a := by
    intro xs a
    induction xs generalizing a with
    | nil => simp
    | cons x rest ih => simp [ih]
  rw [h1, hMap]

omit [OpLean.Lang.HwFp] in
theorem matNatDotSum_eq_sum (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) :
    matNatDotSum Amat BmatT m r c = ∑ k : Fin (16 * m), Amat r k.val * BmatT c k.val := by
  rw [← matRange_foldl_eq_sum_fin (fun k => Amat r k * BmatT c k) (16 * m)]
  induction m with
  | zero => simp [matNatDotSum]
  | succ m ih =>
      rw [matNatDotSum_succ, ih, show 16 * (m + 1) = 16 * m + 16 by omega,
        matRange_foldl_add_split _ (16 * m) 16,
        matFinRange16_foldl_eq_range (fun k => Amat r (16 * m + k) * BmatT c (16 * m + k))]

/-- Exact integer-product corollary of `wmmaBlockDotBv` whenever factors `< 256` and sum `< 2 ^ 24`. -/
theorem wmmaBlockDotBv_nat (Anat BnatT : Nat → Nat → Nat) (m r c : Nat)
    (hA : ∀ k < 16 * m, Anat r k < 256) (hB : ∀ k < 16 * m, BnatT c k < 256)
    (hTot : matNatDotSum Anat BnatT m r c < 2 ^ 24)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    wmmaBlockDotBv (fun r' k => natToBf16Bits (Anat r' k))
      (fun c' k => natToBf16Bits (BnatT c' k)) m r c =
      natToF32Bits (matNatDotSum Anat BnatT m r c) := by
  induction m with
  | zero => rfl
  | succ m ih =>
      have hTotPrev : matNatDotSum Anat BnatT m r c < 2 ^ 24 :=
        lt_of_le_of_lt (matNatDotSum_le_mono Anat BnatT m (m + 1) r c (by omega)) hTot
      have ihM := ih (fun k hk => hA k (by omega)) (fun k hk => hB k (by omega)) hTotPrev
      rw [wmmaBlockDotBv_succ, ihM, matNatDotSum_succ]
      exact hW
        (fun k => Anat r (16 * m + k.val))
        (fun k => BnatT c (16 * m + k.val))
        (matNatDotSum Anat BnatT m r c)
        (fun k => hA (16 * m + k.val) (by omega))
        (fun k => hB (16 * m + k.val) (by omega))
        (by simpa [matNatDotSum_succ] using hTot)

omit [OpLean.Lang.HwFp] in
/-- Exact BF16 extraction from XOR-swizzled LDS for arbitrary `BitVec 16` HBM data. -/
theorem loadFromSmem_wg_extractBf16_bv
    (hbmInit : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (tileIdx kTile ld : Nat) (M : Nat → Nat → BitVec 16)
    (hHbm : ∀ r j, r < 16 → 16 * kTile ≤ 2 * j → 2 * j < 16 * kTile + 16 →
      hbmInit (ptr + BitVec.ofNat 64 (2 * ((16 * tileIdx + r) * ld + 2 * j))) =
        packBf16Pair (M (16 * tileIdx + r) (2 * j)) (M (16 * tileIdx + r) (2 * j + 1)))
    (lds : Nat → BitVec 32) (off sliceIdx : Nat)
    (hLds : ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (off + 512 * sliceIdx + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptr + BitVec.ofNat 64
          (matTileByteOff tileIdx kTile ld ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (vregs : Fin 32 → Nat → BitVec 32) (dst : TileReg)
    (hDst : ¬dst.isAccum ∧ dst.id < 40)
    (hReg : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase dst + d) =
        if d < 4 then lds (off + 512 * sliceIdx + matSmemFragOff 0 l + 4 * d)
        else lds (off + 512 * sliceIdx + matSmemFragOff 1 l + 4 * (d - 4)))
    (rc : Nat) (hrc : rc < 16) (k : Fin 16) :
    wmmaExtractBf16 vregs rc (8 + 4 * (dst.id % 40)) k.val =
      M (16 * tileIdx + rc) (16 * kTile + k.val) := by
  have hrc32 : rc < 32 := by omega
  have hBase : 8 + 4 * (dst.id % 40) = tileRegBase dst := by
    simp [tileRegBase, hDst.1, Nat.mod_eq_of_lt hDst.2]
  simp only [wmmaExtractBf16, hBase, dite_eq_left_of_eq_true (eq_true hrc32)]
  have hk2 : k.val / 2 < 8 := by omega
  rw [hReg ⟨rc, hrc32⟩ (k.val / 2) hk2]
  have hrcMod : rc % 16 = rc := Nat.mod_eq_of_lt hrc
  have hPacked :
      (if k.val / 2 < 4 then lds (off + 512 * sliceIdx + matSmemFragOff 0 ⟨rc, hrc32⟩ + 4 * (k.val / 2))
       else lds (off + 512 * sliceIdx + matSmemFragOff 1 ⟨rc, hrc32⟩ + 4 * (k.val / 2 - 4))) =
      packBf16Pair (M (16 * tileIdx + rc) (2 * (8 * kTile + k.val / 2)))
                   (M (16 * tileIdx + rc) (2 * (8 * kTile + k.val / 2) + 1)) := by
    by_cases h4 : k.val / 2 < 4
    · simp only [h4, ↓reduceIte]
      rw [hLds 0 (by omega) ⟨rc, hrc32⟩ (k.val / 2) h4]
      simp only [hrcMod, Nat.zero_mod, Nat.add_zero]
      have hSub0 : matTileByteOff tileIdx kTile ld ⟨2 * rc, by omega⟩ + 4 * (k.val / 2) =
          2 * ((16 * tileIdx + rc) * ld + 2 * (8 * kTile + k.val / 2)) := by
        simp only [matTileByteOff]
        have hd2 : (2 * rc) / 2 = rc := Nat.mul_div_right rc (by decide)
        have hm2 : (2 * rc) % 2 = 0 := Nat.mul_mod_right 2 rc
        rw [hd2, hm2]; ring
      rw [hSub0]
      exact hHbm rc (8 * kTile + k.val / 2) hrc (by omega) (by omega)
    · simp only [h4, ↓reduceIte]
      rw [hLds 1 (by omega) ⟨rc, hrc32⟩ (k.val / 2 - 4) (by omega)]
      simp only [hrcMod, show (1 : Nat) % 2 = 1 by decide]
      have hSub1 : matTileByteOff tileIdx kTile ld ⟨2 * rc + 1, by omega⟩ + 4 * (k.val / 2 - 4) =
          2 * ((16 * tileIdx + rc) * ld + 2 * (8 * kTile + k.val / 2)) := by
        simp only [matTileByteOff]
        have hd2 : (2 * rc + 1) / 2 = rc := by omega
        have hm2 : (2 * rc + 1) % 2 = 1 := by omega
        rw [hd2, hm2]; omega
      rw [hSub1]
      exact hHbm rc (8 * kTile + k.val / 2) hrc (by omega) (by omega)
  rw [hPacked]
  by_cases hpar : k.val % 2 = 0
  · have hbeq : (k.val % 2 == 0) = true := beq_iff_eq.mpr hpar
    simp only [hbeq, ↓reduceIte, unpackBf16Lo_packBf16Pair]
    have hkeq : 2 * (8 * kTile + k.val / 2) = 16 * kTile + k.val := by omega
    rw [hkeq]
  · have hbeq : (k.val % 2 == 0) = false := beq_false_of_ne hpar
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte, unpackBf16Hi_packBf16Pair]
    have hkeq : 2 * (8 * kTile + k.val / 2) + 1 = 16 * kTile + k.val := by omega
    rw [hkeq]

/-- General one-instruction WMMA accumulation step for arbitrary `BitVec 16` inputs. -/
theorem wmma_frag_step_bv
    (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (rowTile colTile kComp ldA ldB : Nat)
    (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 16 → 16 * kComp ≤ 2 * j → 2 * j < 16 * kComp + 16 →
      hbmInit (ptrA + BitVec.ofNat 64 (2 * ((16 * rowTile + r) * ldA + 2 * j))) =
        packBf16Pair (Amat (16 * rowTile + r) (2 * j)) (Amat (16 * rowTile + r) (2 * j + 1)))
    (hInitB : ∀ r j, r < 16 → 16 * kComp ≤ 2 * j → 2 * j < 16 * kComp + 16 →
      hbmInit (ptrB + BitVec.ofNat 64 (2 * ((16 * colTile + r) * ldB + 2 * j))) =
        packBf16Pair (BmatT (16 * colTile + r) (2 * j)) (BmatT (16 * colTile + r) (2 * j + 1)))
    (lds : Nat → BitVec 32) (offA sliceA offB sliceB : Nat)
    (hLdsA : ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offA + 512 * sliceA + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrA + BitVec.ofNat 64
          (matTileByteOff rowTile kComp ldA ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (hLdsB : ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offB + 512 * sliceB + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrB + BitVec.ofNat 64
          (matTileByteOff colTile kComp ldB ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (vregs : Fin 32 → Nat → BitVec 32) (fragA fragB acc : TileReg)
    (hFAok : ¬fragA.isAccum ∧ fragA.id < 40)
    (hFBok : ¬fragB.isAccum ∧ fragB.id < 40)
    (hFA : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragA + d) =
        if d < 4 then lds (offA + 512 * sliceA + matSmemFragOff 0 l + 4 * d)
        else lds (offA + 512 * sliceA + matSmemFragOff 1 l + 4 * (d - 4)))
    (hFB : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragB + d) =
        if d < 4 then lds (offB + 512 * sliceB + matSmemFragOff 0 l + 4 * d)
        else lds (offB + 512 * sliceB + matSmemFragOff 1 l + 4 * (d - 4)))
    (l : Fin 32) (ele : Nat) (hele : ele < 8)
    (hAcc : vregs l (tileRegBase acc + ele) =
      wmmaBlockDotBv Amat BmatT kComp
        (16 * rowTile + wmmaRowOf l ele)
        (16 * colTile + wmmaColOf l)) :
    wmmaTileStep vregs fragA fragB acc l ele =
      wmmaBlockDotBv Amat BmatT (kComp + 1)
        (16 * rowTile + wmmaRowOf l ele)
        (16 * colTile + wmmaColOf l) := by
  have hrow16 : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
  have hcol16 : wmmaColOf l < 16 := by simp [wmmaColOf]; exact Nat.mod_lt _ (by decide)
  simp only [wmmaTileStep]
  have hExtA :
      (fun k : Fin 16 => wmmaExtractBf16 vregs (wmmaRowOf l ele) (8 + 4 * (fragA.id % 40)) k.val) =
      (fun k => Amat (16 * rowTile + wmmaRowOf l ele) (16 * kComp + k.val)) := by
    funext k
    exact loadFromSmem_wg_extractBf16_bv hbmInit ptrA rowTile kComp ldA Amat hInitA
      lds offA sliceA hLdsA vregs fragA hFAok hFA _ hrow16 k
  have hExtB :
      (fun k : Fin 16 => wmmaExtractBf16 vregs (wmmaColOf l) (8 + 4 * (fragB.id % 40)) k.val) =
      (fun k => BmatT (16 * colTile + wmmaColOf l) (16 * kComp + k.val)) := by
    funext k
    exact loadFromSmem_wg_extractBf16_bv hbmInit ptrB colTile kComp ldB BmatT hInitB
      lds offB sliceB hLdsB vregs fragB hFBok hFB _ hcol16 k
  rw [hExtA, hExtB, hAcc, ← wmmaBlockDotBv_succ]

-- ===========================================================================
-- 2. Bundled Metadata & Frame Predicates + Pure Geometry Helpers
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
lemma tileRegBase_vec (id dw : Nat) : tileRegBase (TileReg.vec id dw) = 8 + 4 * (id % 40) := rfl
omit [OpLean.Lang.HwFp] in
lemma tileRegBase_acc (id dw : Nat) : tileRegBase (TileReg.acc id dw) = 16 + 8 * (id % 28) := rfl
omit [OpLean.Lang.HwFp] in
lemma tileRegDwords_vec (id dw : Nat) : (TileReg.vec id dw).dwords = dw := rfl
omit [OpLean.Lang.HwFp] in
lemma tileRegDwords_acc (id dw : Nat) : (TileReg.acc id dw).dwords = dw := rfl

/-- Bundled preservation of all non-register / non-LDS fields of `HWgMatrixState NW`. -/
structure WgStateMetaEq {NW : Nat} (s1 s0 : HWgMatrixState NW) : Prop where
  hbm : s1.hbm = s0.hbm
  wgX : s1.wgX = s0.wgX
  wgY : s1.wgY = s0.wgY
  ptrs : s1.ptrs = s0.ptrs
  u32s : s1.u32s = s0.u32s
  loopIters : s1.loopIters = s0.loopIters
  loopLims : s1.loopLims = s0.loopLims

namespace WgStateMetaEq

omit [OpLean.Lang.HwFp] in
theorem refl {NW : Nat} (s : HWgMatrixState NW) : WgStateMetaEq s s :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

omit [OpLean.Lang.HwFp] in
theorem trans {NW : Nat} {s2 s1 s0 : HWgMatrixState NW}
    (h21 : WgStateMetaEq s2 s1) (h10 : WgStateMetaEq s1 s0) : WgStateMetaEq s2 s0 :=
  ⟨h21.hbm.trans h10.hbm, h21.wgX.trans h10.wgX, h21.wgY.trans h10.wgY,
   h21.ptrs.trans h10.ptrs, h21.u32s.trans h10.u32s,
   h21.loopIters.trans h10.loopIters, h21.loopLims.trans h10.loopLims⟩

omit [OpLean.Lang.HwFp] in
theorem symm {NW : Nat} {s1 s0 : HWgMatrixState NW}
    (h10 : WgStateMetaEq s1 s0) : WgStateMetaEq s0 s1 :=
  ⟨h10.hbm.symm, h10.wgX.symm, h10.wgY.symm, h10.ptrs.symm,
   h10.u32s.symm, h10.loopIters.symm, h10.loopLims.symm⟩

omit [OpLean.Lang.HwFp] in
theorem of_eq {NW : Nat} {s1 s0 : HWgMatrixState NW} (h : s1 = s0) : WgStateMetaEq s1 s0 :=
  h ▸ refl s0

end WgStateMetaEq

/-- Interval frame predicate stating `s1.vregs w l r = s0.vregs w l r` for all `r ∉ [lo, hi)`. -/
def VRegFrame {NW : Nat} (s1 s0 : HWgMatrixState NW) (lo hi : Nat) : Prop :=
  ∀ (w : Fin NW) (l : Fin 32) (r : Nat), r < lo ∨ hi ≤ r → s1.vregs w l r = s0.vregs w l r

namespace VRegFrame

omit [OpLean.Lang.HwFp] in
theorem of_eq {NW : Nat} {s1 s0 : HWgMatrixState NW} (h : s1.vregs = s0.vregs) (lo hi : Nat) :
    VRegFrame s1 s0 lo hi := fun w l r _ => by rw [h]

omit [OpLean.Lang.HwFp] in
theorem weaken {NW : Nat} {s1 s0 : HWgMatrixState NW} {lo hi lo' hi' : Nat}
    (h : VRegFrame s1 s0 lo hi) (hlo : lo' ≤ lo) (hhi : hi ≤ hi') :
    VRegFrame s1 s0 lo' hi' := fun w l r hr =>
  h w l r (by rcases hr with hr | hr <;> omega)

omit [OpLean.Lang.HwFp] in
theorem trans {NW : Nat} {s2 s1 s0 : HWgMatrixState NW} {lo1 hi1 lo2 hi2 : Nat}
    (h21 : VRegFrame s2 s1 lo1 hi1) (h10 : VRegFrame s1 s0 lo2 hi2) :
    VRegFrame s2 s0 (min lo1 lo2) (max hi1 hi2) := fun w l r hr => by
  have := min_le_left lo1 lo2
  have := min_le_right lo1 lo2
  have := le_max_left hi1 hi2
  have := le_max_right hi1 hi2
  exact (h21 w l r (by rcases hr with hr | hr <;> omega)).trans
    (h10 w l r (by rcases hr with hr | hr <;> omega))

omit [OpLean.Lang.HwFp] in
theorem vregs_eq {NW : Nat} {s1 s0 : HWgMatrixState NW} {lo hi : Nat}
    (h : VRegFrame s1 s0 lo hi) (w : Fin NW) (l : Fin 32) (r : Nat) (hr : r < lo ∨ hi ≤ r) :
    s1.vregs w l r = s0.vregs w l r := h w l r hr

end VRegFrame

/-- Interval frame predicate stating `s1.lds a = s0.lds a` for all `a ∉ [lo, hi)`. -/
def LdsFrame {NW : Nat} (s1 s0 : HWgMatrixState NW) (lo hi : Nat) : Prop :=
  ∀ a : Nat, a < lo ∨ hi ≤ a → s1.lds a = s0.lds a

namespace LdsFrame

omit [OpLean.Lang.HwFp] in
theorem of_eq {NW : Nat} {s1 s0 : HWgMatrixState NW} (h : s1.lds = s0.lds) (lo hi : Nat) :
    LdsFrame s1 s0 lo hi := fun a _ => by rw [h]

omit [OpLean.Lang.HwFp] in
theorem weaken {NW : Nat} {s1 s0 : HWgMatrixState NW} {lo hi lo' hi' : Nat}
    (h : LdsFrame s1 s0 lo hi) (hlo : lo' ≤ lo) (hhi : hi ≤ hi') :
    LdsFrame s1 s0 lo' hi' := fun a ha =>
  h a (by rcases ha with ha | ha <;> omega)

omit [OpLean.Lang.HwFp] in
theorem trans {NW : Nat} {s2 s1 s0 : HWgMatrixState NW} {lo1 hi1 lo2 hi2 : Nat}
    (h21 : LdsFrame s2 s1 lo1 hi1) (h10 : LdsFrame s1 s0 lo2 hi2) :
    LdsFrame s2 s0 (min lo1 lo2) (max hi1 hi2) := fun a ha => by
  have := min_le_left lo1 lo2
  have := min_le_right lo1 lo2
  have := le_max_left hi1 hi2
  have := le_max_right hi1 hi2
  exact (h21 a (by rcases ha with ha | ha <;> omega)).trans
    (h10 a (by rcases ha with ha | ha <;> omega))

omit [OpLean.Lang.HwFp] in
theorem lds_eq {NW : Nat} {s1 s0 : HWgMatrixState NW} {lo hi : Nat}
    (h : LdsFrame s1 s0 lo hi) (a : Nat) (ha : a < lo ∨ hi ≤ a) :
    s1.lds a = s0.lds a := h a ha

end LdsFrame

omit [OpLean.Lang.HwFp] in
/-- Shared bound on `matSmemFragOff hb l + 4 * d < 512` for all `hb : Nat`, `l : Fin 32`, `d < 4`. -/
lemma fragOff_lt512 (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) :
    matSmemFragOff hb l + 4 * d < 512 := by
  have hl := l.isLt
  have hlt16 : l.val % 16 < 16 := Nat.mod_lt l.val (by omega)
  have hx : (hb % 2) ^^^ ((l.val % 16) % 2) < 2 := by
    rcases Nat.mod_two_eq_zero_or_one hb with h1 | h1 <;>
      rcases Nat.mod_two_eq_zero_or_one (l.val % 16) with h2 | h2 <;>
      simp [h1, h2]
  simp only [matSmemFragOff]
  omega

omit [OpLean.Lang.HwFp] in
/-- Injectivity of `base + BitVec.ofNat 64 a = base + BitVec.ofNat 64 b` for `a, b < 2 ^ 64`. -/
lemma bv64_add_ofNat_inj_mat {base : BitVec 64} {a b : Nat}
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (h : base + BitVec.ofNat 64 a = base + BitVec.ofNat 64 b) : a = b := by
  have hsub : BitVec.ofNat 64 a = BitVec.ofNat 64 b := by
    have h0 := congrArg (· - base) h
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using h0
  have hto := congrArg BitVec.toNat hsub
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hto
  exact hto

omit [OpLean.Lang.HwFp] in
/-- Injectivity of row-major 2D indexing `a * n + b = c * n + d` when `b, d < n`. -/
lemma mul_add_eq_inj {a b c d n : Nat} (hb : b < n) (hd : d < n)
    (h : a * n + b = c * n + d) : a = c ∧ b = d := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  have h' : n * a + b = n * c + d := by rw [Nat.mul_comm n a, Nat.mul_comm n c]; exact h
  have hq : a = c := by
    have hdiv := congrArg (· / n) h'
    rwa [Nat.mul_add_div hn, Nat.div_eq_of_lt hb, Nat.add_zero,
         Nat.mul_add_div hn, Nat.div_eq_of_lt hd, Nat.add_zero] at hdiv
  exact ⟨hq, by subst hq; omega⟩

omit [OpLean.Lang.HwFp] in
/-- Two distinct `(subTileRow, subTileCol)` sub-tiles within the same CTA output tile always map to
disjoint HBM byte addresses across all waves `w` and tile coordinates `(r, c)`. -/
lemma subtile_disj_addr {NW : Nat} (ptrC : BitVec 64) (wgX wgY N : Nat)
    (lay layOther : MatrixTileSpec)
    (hSubNe : lay.subTileRow ≠ layOther.subTileRow ∨ lay.subTileCol ≠ layOther.subTileCol)
    (hRowsEq : lay.waveRowsPerWave = layOther.waveRowsPerWave)
    (hColsEq : lay.waveColsPerWave = layOther.waveColsPerWave)
    (hSubRowLt : lay.subTileRow < lay.waveRowsPerWave) (hSubRowOLt : layOther.subTileRow < layOther.waveRowsPerWave)
    (hSubColLt : lay.subTileCol < lay.waveColsPerWave) (hSubColOLt : layOther.subTileCol < layOther.waveColsPerWave)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (w0 : Fin NW) {r0 c0 : Nat} (_hr0 : r0 < 16) (_hc0 : c0 < 16)
    (hc0LtN : 16 * (NW * wgX + waveGridCol w0.val layOther) + c0 < N)
    (hBound0 : 4 * ((16 * (NW * wgY + waveGridRow w0.val layOther) + r0) * N +
                    (16 * (NW * wgX + waveGridCol w0.val layOther) + c0)) < 2 ^ 32) :
    ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
      ptrC + BitVec.ofNat 64 (4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * N +
        (16 * (NW * wgX + waveGridCol w.val lay) + c))) ≠
      ptrC + BitVec.ofNat 64 (4 * ((16 * (NW * wgY + waveGridRow w0.val layOther) + r0) * N +
        (16 * (NW * wgX + waveGridCol w0.val layOther) + c0))) := by
  intro w r c hr hc heq
  have hBoundW := hBound w
  have hColW := hColBound w
  have hLt32 : 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * N +
      (16 * (NW * wgX + waveGridCol w.val lay) + c)) < 2 ^ 32 := by
    have := Nat.mul_le_mul_right N
      (show 16 * (NW * wgY + waveGridRow w.val lay) + r ≤ 16 * (NW * wgY + waveGridRow w.val lay) + 16 by omega)
    omega
  have hNatEq := bv64_add_ofNat_inj_mat
    (lt_trans hLt32 (by decide : 2 ^ 32 < 2 ^ 64))
    (lt_trans hBound0 (by decide : 2 ^ 32 < 2 ^ 64)) heq
  have hRowCol := mul_add_eq_inj (by omega : 16 * (NW * wgX + waveGridCol w.val lay) + c < N) hc0LtN
    (Nat.mul_left_cancel (by decide : 0 < 4) hNatEq)
  have hGrEq : waveGridRow w.val lay = waveGridRow w0.val layOther := by have := hRowCol.1; omega
  have hGcEq : waveGridCol w.val lay = waveGridCol w0.val layOther := by have := hRowCol.2; omega
  simp only [waveGridRow, waveGridCol, hRowsEq, hColsEq] at hGrEq hGcEq
  have hmR := congrArg (· % layOther.waveRowsPerWave) hGrEq
  have hmC := congrArg (· % layOther.waveColsPerWave) hGcEq
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (hRowsEq ▸ hSubRowLt),
      Nat.mul_add_mod, Nat.mod_eq_of_lt hSubRowOLt] at hmR
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (hColsEq ▸ hSubColLt),
      Nat.mul_add_mod, Nat.mod_eq_of_lt hSubColOLt] at hmC
  rcases hSubNe with hrNe | hcNe
  · exact hrNe hmR
  · exact hcNe hmC

-- ===========================================================================
-- 3. ANF-CPS Weakest-Precondition Step Lemmas for `HWgMatrixExecWP`
-- ===========================================================================

namespace HWgMatrixExecWP

private theorem seq_inv {hk : HKernel} {NW : Nat} {a b : HStmt}
    {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW (.seq a b) st Q) :
    ∃ P : HWgMatrixState NW → Prop,
      HWgMatrixExecWP hk NW a st P ∧ ∀ st₁, P st₁ → HWgMatrixExecWP hk NW b st₁ Q := by
  generalize hs : HStmt.seq a b = s at h
  induction h with
  | seq P _ ha hb =>
      cases hs
      exact ⟨P, ha, hb⟩
  | mono _ hImpl ih =>
      obtain ⟨P, ha, hb⟩ := ih hs
      exact ⟨P, ha, fun st₁ hp => .mono (hb st₁ hp) hImpl⟩
  | _ => cases hs

/-- Associativity re-association for sequential `HWgMatrixExecWP` normalization. -/
theorem seq_assoc {hk : HKernel} {NW : Nat} {s₁ s₂ s₃ : HStmt}
    {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW (.seq s₁ (.seq s₂ s₃)) st Q) :
    HWgMatrixExecWP hk NW (.seq (.seq s₁ s₂) s₃) st Q := by
  obtain ⟨P, h1, h23⟩ := seq_inv h
  let Mid : HWgMatrixState NW → Prop := fun stMid =>
    ∃ P₂ : HWgMatrixState NW → Prop, P₂ stMid ∧ ∀ stF, P₂ stF → HWgMatrixExecWP hk NW s₃ stF Q
  refine .seq Mid Q (.seq P Mid h1 fun st₁ hp => ?_) (fun stMid ⟨P₂, hp₂, h3⟩ => h3 stMid hp₂)
  obtain ⟨P₂, h2, h3⟩ := seq_inv (h23 st₁ hp)
  exact .mono h2 (fun stMid hp₂ => ⟨P₂, hp₂, h3⟩)

end HWgMatrixExecWP

/-- Exact ANF-CPS singleton sequencing for `HWgMatrixExecWP`. -/
theorem wgMat_seq_let {hk : HKernel} {NW : Nat} {s₁ s₂ : HStmt}
    {st st₁ : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h₁ : HWgMatrixExecWP hk NW s₁ st (· = st₁))
    (h₂ : HWgMatrixExecWP hk NW s₂ st₁ Q) :
    HWgMatrixExecWP hk NW (.seq s₁ s₂) st Q :=
  HWgMatrixExecWP.seq (· = st₁) Q h₁ (fun _ h => h ▸ h₂)

theorem wgMat_seq_skip {hk : HKernel} {NW : Nat} {rest : HStmt}
    {st0 : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW rest st0 Q) :
    HWgMatrixExecWP hk NW (.seq .skip rest) st0 Q :=
  wgMat_seq_let (HWgMatrixExecWP.skip st0 rfl) h

theorem wgMat_seq_syncThreads {hk : HKernel} {NW : Nat} {rest : HStmt}
    {st0 : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW rest st0 Q) :
    HWgMatrixExecWP hk NW (.seq .syncThreads rest) st0 Q :=
  wgMat_seq_let (HWgMatrixExecWP.syncThreads st0 rfl) h

theorem wgMat_seq_tileZero {hk : HKernel} {NW : Nat} (dst : TileReg) (rest : HStmt)
    (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase dst) (tileRegBase dst + dst.dwords) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ d < dst.dwords, st1.vregs w l (tileRegBase dst + d) = 0#32) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.tileZero dst) rest) st0 Q := by
  refine wgMat_seq_let (HWgMatrixExecWP.tileZero dst st0 rfl) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l d hd; dsimp only
    exact hWriteSpan_in _ l hd

theorem wgMat_seq_loadMatrixTile {hk : HKernel} {NW : Nat}
    (dst : TileReg) (tid ldParamId iterId iterScale iterBias : Nat)
    (isRowByWgY : Bool) (elems tx : Nat) (width : GWidth) (layout : MatrixTileSpec)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hBound :
      ∀ w : Fin NW, 2 * ((16 * (NW * (if isRowByWgY then st0.wgY else st0.wgX) + w.val) + 16) *
        (st0.u32s ldParamId).toNat + (16 * (iterScale * (st0.loopIters iterId).toNat + iterBias) + 16)) < 2 ^ 32)
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase dst) (tileRegBase dst + 4) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 4,
        st1.vregs w l (tileRegBase dst + d) =
          st0.hbm (st0.ptrs tid + BitVec.ofNat 64
            (matTileByteOff (NW * (if isRowByWgY then st0.wgY else st0.wgX) + w.val)
              (iterScale * (st0.loopIters iterId).toNat + iterBias)
              (st0.u32s ldParamId).toNat l + 4 * d))) →
      HWgMatrixExecWP hk NW rest st1 Q)
    (hRowMode : layout.rowMode = .byWg := by rfl) :
    HWgMatrixExecWP hk NW
      (.seq (.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout) rest)
      st0 Q := by
  refine wgMat_seq_let
    (HWgMatrixExecWP.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout st0
      (by rw [hRowMode]; exact ⟨hBound, rfl⟩)) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l d hd; dsimp only
    exact hWriteSpan_in _ l hd

theorem wgMat_seq_stageToSmem {hk : HKernel} {NW : Nat}
    (smemId : Nat) (src : TileReg) (stageIdx : Nat) (width : GWidth)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.vregs = st0.vregs →
      LdsFrame st1 st0
        ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx)
        ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx + 512 * NW) →
      (∀ w : Fin NW, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
        st1.lds ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx + 512 * w.val + matSmemFragOff hb l + 4 * d) =
          st0.readTile w src ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ d) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.stageToSmem smemId src stageIdx width) rest) st0 Q := by
  refine wgMat_seq_let (HWgMatrixExecWP.stageToSmem smemId src stageIdx width st0 rfl) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro a ha; dsimp only
    exact stageToSmemWgLds_outside NW st0.lds _ _ ha
  · intro w hb _ l d hd; dsimp only
    exact stageToSmemWgLds_read_frag NW st0.lds _ _ w hb l hd

theorem wgMat_seq_loadFromSmem {hk : HKernel} {NW : Nat}
    (dst : TileReg) (smemId stageIdx : Nat) (width : GWidth) (waveSel : SmemWaveSel)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase dst) (tileRegBase dst + 8) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 8,
        st1.vregs w l (tileRegBase dst + d) =
          if d < 4 then
            st0.lds ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx +
              512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 0 l + 4 * d)
          else
            st0.lds ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx +
              512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 1 l + 4 * (d - 4))) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.loadFromSmem dst smemId stageIdx width waveSel) rest) st0 Q := by
  refine wgMat_seq_let (HWgMatrixExecWP.loadFromSmem dst smemId stageIdx width waveSel st0 rfl) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l d hd; dsimp only
    exact hWriteSpan_in _ l hd

theorem wgMat_seq_tileContract {hk : HKernel} {NW : Nat}
    (accDst srcA srcB accSrc : TileReg) (kind : HContractKind)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase accDst) (tileRegBase accDst + 8) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
        st1.vregs w l (tileRegBase accDst + ele) = wmmaTileStep (st0.vregs w) srcA srcB accSrc l ele) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.tileContract accDst srcA srcB accSrc kind) rest) st0 Q := by
  refine wgMat_seq_let (HWgMatrixExecWP.tileContract accDst srcA srcB accSrc kind st0 rfl) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l ele hele; dsimp only
    exact hWriteSpan_in _ l hele

/-- Sequential WMMA contraction step directly advancing `wmmaBlockDotBv` for arbitrary `BitVec 16`. -/
theorem wgMat_seq_tileContract_bv {hk : HKernel} {NW : Nat}
    (fragA fragB accDst accSrc : TileReg) (kind : HContractKind) (rest : HStmt)
    (rowTileFn colTileFn : Fin NW → Nat) (kComp ldA ldB : Nat)
    (hFAok : ¬fragA.isAccum ∧ fragA.id < 40) (hFBok : ¬fragB.isAccum ∧ fragB.id < 40)
    (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ w : Fin NW, ∀ r j, r < 16 → 16 * kComp ≤ 2 * j → 2 * j < 16 * kComp + 16 →
      hbmInit (ptrA + BitVec.ofNat 64 (2 * ((16 * rowTileFn w + r) * ldA + 2 * j))) =
        packBf16Pair (Amat (16 * rowTileFn w + r) (2 * j)) (Amat (16 * rowTileFn w + r) (2 * j + 1)))
    (hInitB : ∀ w : Fin NW, ∀ r j, r < 16 → 16 * kComp ≤ 2 * j → 2 * j < 16 * kComp + 16 →
      hbmInit (ptrB + BitVec.ofNat 64 (2 * ((16 * colTileFn w + r) * ldB + 2 * j))) =
        packBf16Pair (BmatT (16 * colTileFn w + r) (2 * j)) (BmatT (16 * colTileFn w + r) (2 * j + 1)))
    (ldsSnap : Nat → BitVec 32) (offA offB : Nat) (sliceAFn sliceBFn : Fin NW → Nat)
    (hLdsA : ∀ w : Fin NW, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      ldsSnap (offA + 512 * sliceAFn w + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrA + BitVec.ofNat 64
          (matTileByteOff (rowTileFn w) kComp ldA ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (hLdsB : ∀ w : Fin NW, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      ldsSnap (offB + 512 * sliceBFn w + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrB + BitVec.ofNat 64
          (matTileByteOff (colTileFn w) kComp ldB ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (st0 : HWgMatrixState NW)
    (hFA : ∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 8,
      st0.vregs w l (tileRegBase fragA + d) =
        if d < 4 then ldsSnap (offA + 512 * sliceAFn w + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * sliceAFn w + matSmemFragOff 1 l + 4 * (d - 4)))
    (hFB : ∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 8,
      st0.vregs w l (tileRegBase fragB + d) =
        if d < 4 then ldsSnap (offB + 512 * sliceBFn w + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * sliceBFn w + matSmemFragOff 1 l + 4 * (d - 4)))
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st0.vregs w l (tileRegBase accSrc + ele) =
        wmmaBlockDotBv Amat BmatT kComp
          (16 * rowTileFn w + wmmaRowOf l ele)
          (16 * colTileFn w + wmmaColOf l))
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase accDst) (tileRegBase accDst + 8) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
        st1.vregs w l (tileRegBase accDst + ele) =
          wmmaBlockDotBv Amat BmatT (kComp + 1)
            (16 * rowTileFn w + wmmaRowOf l ele)
            (16 * colTileFn w + wmmaColOf l)) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.tileContract accDst fragA fragB accSrc kind) rest) st0 Q := by
  refine wgMat_seq_tileContract accDst fragA fragB accSrc kind rest st0 ?_
  intro st1 hMeta hLds hFr hWmma
  refine hCont st1 hMeta hLds hFr (fun w l ele hele => ?_)
  rw [hWmma w l ele hele]
  exact wmma_frag_step_bv hbmInit ptrA ptrB (rowTileFn w) (colTileFn w) kComp ldA ldB Amat BmatT
    (hInitA w) (hInitB w) ldsSnap offA (sliceAFn w) offB (sliceBFn w)
    (hLdsA w) (hLdsB w) (st0.vregs w) fragA fragB accSrc hFAok hFBok (hFA w) (hFB w) l ele hele
    (hAcc w l ele hele)

/-- Core multi-wave `storeMatrixTile` verification step establishing the inductive postcondition on
`st' := { st with hbm := matStoreWgHbm ... }`, reused by both sequential and terminal store rules. -/
private theorem wgMat_storeSubTile_core_bv {NW : Nat}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N Ktot : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (st : HWgMatrixState NW) (acc : TileReg) (tid ldParamId : Nat) (lay : MatrixTileSpec)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave)
    (hDivPos : 0 < lay.waveRowDiv)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        wmmaBlockDotBv Amat BmatT Ktot
          (16 * (NW * wgY + waveGridRow w.val lay) + wmmaRowOf l ele)
          (16 * (NW * wgX + waveGridCol w.val lay) + wmmaColOf l))
    (PrevWritten : Nat → Nat → Prop)
    (hPrev : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, PrevWritten R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    (hPrevDisj : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * N +
          (16 * (NW * wgX + waveGridCol w.val lay) + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C))) :
    let st' : HWgMatrixState NW :=
      { st with
          hbm := matStoreWgHbm NW st.hbm (st.ptrs tid) st.wgX st.wgY
            (st.u32s ldParamId).toNat lay (fun w l ele => st.readTile w acc l ele) }
    st'.wgX = wgX ∧ st'.wgY = wgY ∧ st'.ptrs tid = ptrC ∧
    st'.u32s ldParamId = st.u32s ldParamId ∧ st'.vregs = st.vregs ∧
    (∀ R C, (PrevWritten R C ∨
        ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
          R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
          C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
      C < N → 4 * (R * N + C) < 2 ^ 32 →
      st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C) ∧
    (∀ a : BitVec 64,
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
            C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st'.hbm a = hbmInit a) := by
  refine ⟨hWgX, hWgY, hPtrC, rfl, rfl, ?_, ?_⟩
  · intro R C hRC hCN hRC32
    dsimp only
    rw [hPtrC, hWgX, hWgY, hU32N]
    rcases hRC with hPrevRC | ⟨w, r, c, hr, hc, rfl, rfl⟩
    · rw [matStoreWgHbm_outside NW st.hbm ptrC wgX wgY N lay _ _
        (fun w r c hr hc => hPrevDisj R C hPrevRC hCN hRC32 w r c hr hc)]
      exact hPrev R C hPrevRC hCN hRC32
    · rw [matStoreWgHbm_in_tile NW st.hbm ptrC wgX wgY N lay _ hColBound hBound hRowPos hColPos hDivPos w hr hc]
      rw [hAcc w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) (by omega)]
      have h1 : wmmaRowOf ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) = r := by
        simp only [wmmaRowOf]; omega
      have h2 : wmmaColOf ⟨(r % 2) * 16 + c, by omega⟩ = c := by
        simp only [wmmaColOf]; omega
      rw [h1, h2]
  · intro a ha
    dsimp only
    rw [hPtrC, hWgX, hWgY, hU32N]
    rw [matStoreWgHbm_outside NW st.hbm ptrC wgX wgY N lay _ a
      (fun w r c hr hc => ha _ _ (Or.inr ⟨w, r, c, hr, hc, rfl, rfl⟩))]
    exact hFrame a (fun R C hP => ha R C (Or.inl hP))

/-- Sequential multi-wave `storeMatrixTile` sub-tile step with frame preservation for arbitrary
`BitVec 16` WMMA output. -/
theorem wgMat_storeSubTile_step_bv {NW : Nat} {hk : HKernel}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N Ktot : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (st : HWgMatrixState NW) (acc : TileReg)
    (tid ldParamId perStoreElems perStoreTx : Nat) (width : GWidth)
    (lay : MatrixTileSpec) (rest : HStmt)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave)
    (hDivPos : 0 < lay.waveRowDiv)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        wmmaBlockDotBv Amat BmatT Ktot
          (16 * (NW * wgY + waveGridRow w.val lay) + wmmaRowOf l ele)
          (16 * (NW * wgX + waveGridCol w.val lay) + wmmaColOf l))
    (PrevWritten : Nat → Nat → Prop)
    (hPrev : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, PrevWritten R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    (hPrevDisj : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * N +
          (16 * (NW * wgX + waveGridCol w.val lay) + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)))
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st' : HWgMatrixState NW,
      st'.wgX = wgX → st'.wgY = wgY → st'.ptrs tid = ptrC →
      st'.u32s ldParamId = st.u32s ldParamId → st'.vregs = st.vregs →
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
            C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C) →
      (∀ a : BitVec 64,
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
              R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
              C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      HWgMatrixExecWP hk NW rest st' Q)
    (hRowMode : lay.rowMode = .byWg := by rfl) :
    HWgMatrixExecWP hk NW
      (.seq (.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay) rest) st Q := by
  have ⟨h1, h2, h3, h4, h5, h6, h7⟩ :=
    wgMat_storeSubTile_core_bv hbmInit ptrC wgX wgY N Ktot Amat BmatT st acc tid ldParamId lay
      hU32N hWgX hWgY hPtrC hRowPos hColPos hDivPos hColBound hBound hAcc PrevWritten hPrev hFrame hPrevDisj
  refine wgMat_seq_let
    (HWgMatrixExecWP.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay st
      (by
        rw [hRowMode]
        exact ⟨by simpa [hWgX, hU32N] using hColBound,
          by simpa [hWgX, hWgY, hU32N] using hBound, rfl⟩)) ?_
  exact hCont _ h1 h2 h3 h4 h5 h6 h7

/-- Terminal multi-wave `storeMatrixTile` sub-tile step for arbitrary `BitVec 16` WMMA output. -/
theorem wgMat_end_storeSubTile_bv {NW : Nat} {hk : HKernel}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N Ktot : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (st : HWgMatrixState NW) (acc : TileReg)
    (tid ldParamId perStoreElems perStoreTx : Nat) (width : GWidth)
    (lay : MatrixTileSpec)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave)
    (hDivPos : 0 < lay.waveRowDiv)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        wmmaBlockDotBv Amat BmatT Ktot
          (16 * (NW * wgY + waveGridRow w.val lay) + wmmaRowOf l ele)
          (16 * (NW * wgX + waveGridCol w.val lay) + wmmaColOf l))
    (PrevWritten : Nat → Nat → Prop)
    (hPrev : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, PrevWritten R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    (hPrevDisj : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * N +
          (16 * (NW * wgX + waveGridCol w.val lay) + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)))
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st' : HWgMatrixState NW,
      st'.wgX = wgX → st'.wgY = wgY → st'.ptrs tid = ptrC →
      st'.u32s ldParamId = st.u32s ldParamId → st'.vregs = st.vregs →
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
            C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C) →
      (∀ a : BitVec 64,
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
              R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
              C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      Q st')
    (hRowMode : lay.rowMode = .byWg := by rfl) :
    HWgMatrixExecWP hk NW
      (.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay) st Q := by
  have ⟨h1, h2, h3, h4, h5, h6, h7⟩ :=
    wgMat_storeSubTile_core_bv hbmInit ptrC wgX wgY N Ktot Amat BmatT st acc tid ldParamId lay
      hU32N hWgX hWgY hPtrC hRowPos hColPos hDivPos hColBound hBound hAcc PrevWritten hPrev hFrame hPrevDisj
  exact HWgMatrixExecWP.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay st
    (by
      rw [hRowMode]
      exact ⟨by simpa [hWgX, hU32N] using hColBound,
        by simpa [hWgX, hWgY, hU32N] using hBound, hCont _ h1 h2 h3 h4 h5 h6 h7⟩)

/-- Terminal multi-wave `tileContract` step producing a clean `VRegFrame` and updated accumulator invariant. -/
theorem wgMat_end_tileContract {hk : HKernel} {NW : Nat}
    (accDst srcA srcB accSrc : TileReg) (kind : HContractKind)
    (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase accDst) (tileRegBase accDst + 8) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
        st1.vregs w l (tileRegBase accDst + ele) = wmmaTileStep (st0.vregs w) srcA srcB accSrc l ele) →
      Q st1) :
    HWgMatrixExecWP hk NW (.tileContract accDst srcA srcB accSrc kind) st0 Q := by
  refine HWgMatrixExecWP.tileContract accDst srcA srcB accSrc kind st0 ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l ele hele; dsimp only
    exact hWriteSpan_in _ l hele

/-- Reusable multi-wave HBM→VGPR staging predicate (`gA`, `gB` hold `16×16` tiles for CTA `(wgY, wgX)`). -/
abbrev WgGmemStageOk (NW : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (wgX wgY K : Nat) (trA trB : TileReg) (kTile : Nat) (st : HWgMatrixState NW) : Prop :=
  (∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 4,
    st.vregs w l (tileRegBase trA + d) =
      hbmInit (ptrA + BitVec.ofNat 64 (matTileByteOff (NW * wgY + w.val) kTile K l + 4 * d))) ∧
  (∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 4,
    st.vregs w l (tileRegBase trB + d) =
      hbmInit (ptrB + BitVec.ofNat 64 (matTileByteOff (NW * wgX + w.val) kTile K l + 4 * d)))

/-- Reusable multi-wave XOR-swizzled LDS staging predicate for `NW` cooperative waves. -/
abbrev WgLdsStageOk (NW : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (wgX wgY K offA offB kComp : Nat) (ldsSnap : Nat → BitVec 32) : Prop :=
  (∀ w : Fin NW, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
    ldsSnap (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
      hbmInit (ptrA + BitVec.ofNat 64
        (matTileByteOff (NW * wgY + w.val) kComp K ⟨2 * (l.val % 16) + hb % 2,
          by have := Nat.mod_lt l.val (by omega : 0 < 16)
             have := Nat.mod_lt hb (by omega : 0 < 2)
             omega⟩ + 4 * d))) ∧
  (∀ w : Fin NW, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
    ldsSnap (offB + 512 * w.val + matSmemFragOff hb l + 4 * d) =
      hbmInit (ptrB + BitVec.ofNat 64
        (matTileByteOff (NW * wgX + w.val) kComp K ⟨2 * (l.val % 16) + hb % 2,
          by have := Nat.mod_lt l.val (by omega : 0 < 16)
             have := Nat.mod_lt hb (by omega : 0 < 2)
             omega⟩ + 4 * d)))

/-- Reusable LDS→VGPR fragment slice invariant parameterized by `sliceFn : Fin NW → Nat`. -/
abbrev WgFragSliceOk (NW off : Nat) (sliceFn : Fin NW → Nat) (lds0 : Nat → BitVec 32)
    (frag : TileReg) (st : HWgMatrixState NW) : Prop :=
  ∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 8,
    st.vregs w l (tileRegBase frag + d) =
      if d < 4 then lds0 (off + 512 * sliceFn w + matSmemFragOff 0 l + 4 * d)
      else lds0 (off + 512 * sliceFn w + matSmemFragOff 1 l + 4 * (d - 4))

omit [OpLean.Lang.HwFp] in
/-- Rewrites the LDS snapshot in `WgFragSliceOk` (`hLd` first so `stPre` is inferred cleanly). -/
lemma wgFrag_norm {NW off : Nat} {sliceFn : Fin NW → Nat} {lds0 : Nat → BitVec 32}
    {frag : TileReg} {stLoad stPre : HWgMatrixState NW}
    (hLd : WgFragSliceOk NW off sliceFn stPre.lds frag stLoad)
    (hLds : stPre.lds = lds0) :
    WgFragSliceOk NW off sliceFn lds0 frag stLoad := fun w l d hd => by
  rw [hLd w l d hd, hLds]

omit [OpLean.Lang.HwFp] in
/-- Dual `stageToSmem` LDS verification lemma preserving disjoint `offA` across `offB` write. -/
lemma wgStage_lds_ok {NW : Nat} (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (wgX wgY K kStage : Nat) (gA gB : TileReg) (offA offB : Nat)
    (hDisjLds : offA + 512 * NW ≤ offB ∨ offB + 512 * NW ≤ offA)
    (st0 st1 st2 : HWgMatrixState NW)
    (hGm : WgGmemStageOk NW hbmInit ptrA ptrB wgX wgY K gA gB kStage st0)
    (hVr1 : st1.vregs = st0.vregs)
    (hLds2 : LdsFrame st2 st1 offB (offB + 512 * NW))
    (hStA : ∀ w : Fin NW, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      st1.lds (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        st0.readTile w gA ⟨2 * (l.val % 16) + hb % 2,
          by have := Nat.mod_lt l.val (by omega : 0 < 16)
             have := Nat.mod_lt hb (by omega : 0 < 2)
             omega⟩ d)
    (hStB : ∀ w : Fin NW, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      st2.lds (offB + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        st1.readTile w gB ⟨2 * (l.val % 16) + hb % 2,
          by have := Nat.mod_lt l.val (by omega : 0 < 16)
             have := Nat.mod_lt hb (by omega : 0 < 2)
             omega⟩ d) :
    WgLdsStageOk NW hbmInit ptrA ptrB wgX wgY K offA offB kStage st2.lds := by
  refine ⟨fun w hb hhb l d hd => ?_, fun w hb hhb l d hd => ?_⟩
  · have hF := fragOff_lt512 hb l hd
    have hw := w.isLt
    have hEq := hLds2.lds_eq (offA + 512 * w.val + matSmemFragOff hb l + 4 * d)
      (by rcases hDisjLds with h | h <;> [left; right] <;> omega)
    rw [hEq, hStA w hb hhb l d hd]
    exact hGm.1 w _ d hd
  · rw [hStB w hb hhb l d hd]
    simp only [HWgMatrixState.readTile, hVr1]
    exact hGm.2 w _ d hd

/-- Single sub-tile coordinate predicate for an `NW`-wave CTA tiled by `layFn sr sc`. -/
abbrev WgGridSubTile (NW : Nat) (layFn : Nat → Nat → MatrixTileSpec)
    (wgX wgY sr sc R C : Nat) : Prop :=
  ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
    R = 16 * (NW * wgY + waveGridRow w.val (layFn sr sc)) + r ∧
    C = 16 * (NW * wgX + waveGridCol w.val (layFn sr sc)) + c

/-- Prefix of sub-tiles `0 .. idx - 1` written before sub-tile `idx` in row-major `(sr, sc)` order. -/
abbrev WgGridTilePrefix (NW scN : Nat) (layFn : Nat → Nat → MatrixTileSpec)
    (wgX wgY idx R C : Nat) : Prop :=
  ∃ k < idx, WgGridSubTile NW layFn wgX wgY (k / scN) (k % scN) R C

omit [OpLean.Lang.HwFp] in
/-- Bounds and disjointness obligations for writing sub-tile `idx` of a `(srN × scN)` CTA tile grid. -/
lemma wgStore_gridHyp {NW srN scN : Nat} (layFn : Nat → Nat → MatrixTileSpec)
    (ptrC : BitVec 64) (wgX wgY N rowLim colLim idx : Nat)
    (hIdx : idx < srN * scN) (hColLimLeN : colLim ≤ N) (hBoundC : 4 * (rowLim * N + colLim) < 2 ^ 32)
    (hSpec : ∀ sr sc, sr < srN → sc < scN →
      (layFn sr sc).waveRowsPerWave = srN ∧ (layFn sr sc).waveColsPerWave = scN ∧
      0 < (layFn sr sc).waveRowDiv ∧ (layFn sr sc).subTileRow = sr ∧ (layFn sr sc).subTileCol = sc)
    (hRowLe : ∀ sr sc (w : Fin NW), sr < srN → sc < scN →
      16 * (NW * wgY + waveGridRow w.val (layFn sr sc)) + 16 ≤ rowLim)
    (hColLe : ∀ sr sc (w : Fin NW), sr < srN → sc < scN →
      16 * (NW * wgX + waveGridCol w.val (layFn sr sc)) + 16 ≤ colLim) :
    (0 < (layFn (idx / scN) (idx % scN)).waveRowsPerWave ∧
     0 < (layFn (idx / scN) (idx % scN)).waveColsPerWave ∧
     0 < (layFn (idx / scN) (idx % scN)).waveRowDiv) ∧
    (∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val (layFn (idx / scN) (idx % scN))) + 16 ≤ N) ∧
    (∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val (layFn (idx / scN) (idx % scN))) + 16) * N +
                       (16 * (NW * wgX + waveGridCol w.val (layFn (idx / scN) (idx % scN))) + 16)) < 2 ^ 32) ∧
    (∀ R C, WgGridTilePrefix NW scN layFn wgX wgY idx R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((16 * (NW * wgY + waveGridRow w.val (layFn (idx / scN) (idx % scN))) + r) * N +
          (16 * (NW * wgX + waveGridCol w.val (layFn (idx / scN) (idx % scN))) + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C))) := by
  have hscPos : 0 < scN := Nat.pos_of_ne_zero (fun h0 => by simp [h0] at hIdx)
  have hSr : idx / scN < srN := (Nat.div_lt_iff_lt_mul hscPos).mpr hIdx
  have hSc : idx % scN < scN := Nat.mod_lt idx hscPos
  have hS := hSpec (idx / scN) (idx % scN) hSr hSc
  have hColB : ∀ s1 s2, s1 < srN → s2 < scN → ∀ w : Fin NW,
      16 * (NW * wgX + waveGridCol w.val (layFn s1 s2)) + 16 ≤ N :=
    fun s1 s2 hs1 hs2 w => le_trans (hColLe s1 s2 w hs1 hs2) hColLimLeN
  have hBnd : ∀ s1 s2, s1 < srN → s2 < scN → ∀ w : Fin NW,
      4 * ((16 * (NW * wgY + waveGridRow w.val (layFn s1 s2)) + 16) * N +
           (16 * (NW * wgX + waveGridCol w.val (layFn s1 s2)) + 16)) < 2 ^ 32 := by
    intro s1 s2 hs1 hs2 w
    have hr := Nat.mul_le_mul_right N (hRowLe s1 s2 w hs1 hs2)
    have hc := hColLe s1 s2 w hs1 hs2
    omega
  refine ⟨⟨by omega, by omega, hS.2.2.1⟩, hColB _ _ hSr hSc, hBnd _ _ hSr hSc, ?_⟩
  rintro R C ⟨k, hk, w0, r0, c0, hr0, hc0, rfl, rfl⟩ hcN hRC32
  have hkSr : k / scN < srN := (Nat.div_lt_iff_lt_mul hscPos).mpr (lt_trans hk hIdx)
  have hkSc : k % scN < scN := Nat.mod_lt k hscPos
  have hkS := hSpec (k / scN) (k % scN) hkSr hkSc
  have hSubNe : (layFn (idx / scN) (idx % scN)).subTileRow ≠ (layFn (k / scN) (k % scN)).subTileRow ∨
      (layFn (idx / scN) (idx % scN)).subTileCol ≠ (layFn (k / scN) (k % scN)).subTileCol := by
    rw [hS.2.2.2.1, hS.2.2.2.2, hkS.2.2.2.1, hkS.2.2.2.2]
    by_cases hd : idx / scN = k / scN
    · right; intro hc
      have h1 := Nat.div_add_mod idx scN; have h2 := Nat.div_add_mod k scN
      have hMul : scN * (idx / scN) = scN * (k / scN) := congrArg (scN * ·) hd
      omega
    · left; exact hd
  exact subtile_disj_addr ptrC wgX wgY N (layFn (idx / scN) (idx % scN)) (layFn (k / scN) (k % scN))
    hSubNe (hS.1.trans hkS.1.symm) (hS.2.1.trans hkS.2.1.symm)
    (by rw [hS.1, hS.2.2.2.1]; exact hSr) (by rw [hkS.1, hkS.2.2.2.1]; exact hkSr)
    (by rw [hS.2.1, hS.2.2.2.2]; exact hSc) (by rw [hkS.2.1, hkS.2.2.2.2]; exact hkSc)
    (hColB _ _ hSr hSc) (hBnd _ _ hSr hSc) w0 hr0 hc0 hcN hRC32

/-- One grid-indexed sub-tile store step over a `(srN × scN)` CTA sub-tile grid. -/
lemma wgStore_gridStep_bv {NW srN scN : Nat} {hk : HKernel}
    (layFn : Nat → Nat → MatrixTileSpec)
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N rowLim colLim Ktot idx : Nat)
    (hIdx : idx < srN * scN) (hColLimLeN : colLim ≤ N) (hBoundC : 4 * (rowLim * N + colLim) < 2 ^ 32)
    (hSpec : ∀ sr sc, sr < srN → sc < scN →
      (layFn sr sc).waveRowsPerWave = srN ∧ (layFn sr sc).waveColsPerWave = scN ∧
      0 < (layFn sr sc).waveRowDiv ∧ (layFn sr sc).subTileRow = sr ∧ (layFn sr sc).subTileCol = sc)
    (hRowLe : ∀ sr sc (w : Fin NW), sr < srN → sc < scN →
      16 * (NW * wgY + waveGridRow w.val (layFn sr sc)) + 16 ≤ rowLim)
    (hColLe : ∀ sr sc (w : Fin NW), sr < srN → sc < scN →
      16 * (NW * wgX + waveGridCol w.val (layFn sr sc)) + 16 ≤ colLim)
    (Amat BmatT : Nat → Nat → BitVec 16) (st : HWgMatrixState NW) (acc : TileReg)
    (tid ldParamId perStoreElems perStoreTx : Nat) (width : GWidth) (rest : HStmt)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        wmmaBlockDotBv Amat BmatT Ktot
          (16 * (NW * wgY + waveGridRow w.val (layFn (idx / scN) (idx % scN))) + wmmaRowOf l ele)
          (16 * (NW * wgX + waveGridCol w.val (layFn (idx / scN) (idx % scN))) + wmmaColOf l))
    (hPrev : ∀ R C, WgGridTilePrefix NW scN layFn wgX wgY idx R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, WgGridTilePrefix NW scN layFn wgX wgY idx R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st' : HWgMatrixState NW,
      st'.wgX = wgX → st'.wgY = wgY → st'.ptrs tid = ptrC →
      st'.u32s ldParamId = st.u32s ldParamId → st'.vregs = st.vregs →
      (∀ R C, WgGridTilePrefix NW scN layFn wgX wgY (idx + 1) R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C) →
      (∀ a : BitVec 64,
        (∀ R C, WgGridTilePrefix NW scN layFn wgX wgY (idx + 1) R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      HWgMatrixExecWP hk NW rest st' Q)
    (hRowMode : ∀ sr sc, sr < srN → sc < scN → (layFn sr sc).rowMode = .byWg := by intros; rfl) :
    HWgMatrixExecWP hk NW
      (.seq (.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width (layFn (idx / scN) (idx % scN))) rest) st Q := by
  have ⟨⟨hRP, hCP, hDP⟩, hCB, hBnd, hDisj⟩ :=
    wgStore_gridHyp layFn ptrC wgX wgY N rowLim colLim idx hIdx hColLimLeN hBoundC hSpec hRowLe hColLe
  refine wgMat_storeSubTile_step_bv hbmInit ptrC wgX wgY N Ktot Amat BmatT st acc
    tid ldParamId perStoreElems perStoreTx width (layFn (idx / scN) (idx % scN)) rest
    hU32N hWgX hWgY hPtrC hRP hCP hDP hCB hBnd hAcc
    (WgGridTilePrefix NW scN layFn wgX wgY idx) hPrev hFrame hDisj
    (fun st' hx hy hp hu hv hP hF => hCont st' hx hy hp hu hv
      (fun R C ⟨k, hk, hSub⟩ => hP R C (by
        rcases Nat.lt_succ_iff_lt_or_eq.mp hk with h | rfl
        · exact Or.inl ⟨k, h, hSub⟩
        · exact Or.inr hSub))
      (fun a ha => hF a (fun R C hOr => ha R C (by
        rcases hOr with ⟨k, h, hSub⟩ | hSub
        · exact ⟨k, by omega, hSub⟩
        · exact ⟨idx, by omega, hSub⟩))))
    (hRowMode (idx / scN) (idx % scN) (Nat.div_lt_of_lt_mul (Nat.mul_comm srN scN ▸ hIdx))
      (Nat.mod_lt _ (Nat.pos_of_ne_zero (fun h0 => by simp [h0] at hIdx))))

/-- Terminal grid-indexed sub-tile store step over a `(srN × scN)` CTA sub-tile grid. -/
lemma wgStore_gridEnd_bv {NW srN scN : Nat} {hk : HKernel}
    (layFn : Nat → Nat → MatrixTileSpec)
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N rowLim colLim Ktot idx : Nat)
    (hIdx : idx < srN * scN) (hColLimLeN : colLim ≤ N) (hBoundC : 4 * (rowLim * N + colLim) < 2 ^ 32)
    (hSpec : ∀ sr sc, sr < srN → sc < scN →
      (layFn sr sc).waveRowsPerWave = srN ∧ (layFn sr sc).waveColsPerWave = scN ∧
      0 < (layFn sr sc).waveRowDiv ∧ (layFn sr sc).subTileRow = sr ∧ (layFn sr sc).subTileCol = sc)
    (hRowLe : ∀ sr sc (w : Fin NW), sr < srN → sc < scN →
      16 * (NW * wgY + waveGridRow w.val (layFn sr sc)) + 16 ≤ rowLim)
    (hColLe : ∀ sr sc (w : Fin NW), sr < srN → sc < scN →
      16 * (NW * wgX + waveGridCol w.val (layFn sr sc)) + 16 ≤ colLim)
    (Amat BmatT : Nat → Nat → BitVec 16) (st : HWgMatrixState NW) (acc : TileReg)
    (tid ldParamId perStoreElems perStoreTx : Nat) (width : GWidth)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        wmmaBlockDotBv Amat BmatT Ktot
          (16 * (NW * wgY + waveGridRow w.val (layFn (idx / scN) (idx % scN))) + wmmaRowOf l ele)
          (16 * (NW * wgX + waveGridCol w.val (layFn (idx / scN) (idx % scN))) + wmmaColOf l))
    (hPrev : ∀ R C, WgGridTilePrefix NW scN layFn wgX wgY idx R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, WgGridTilePrefix NW scN layFn wgX wgY idx R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st' : HWgMatrixState NW,
      (∀ R C, WgGridTilePrefix NW scN layFn wgX wgY (idx + 1) R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = wmmaBlockDotBv Amat BmatT Ktot R C) →
      (∀ a : BitVec 64,
        (∀ R C, WgGridTilePrefix NW scN layFn wgX wgY (idx + 1) R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      Q st')
    (hRowMode : ∀ sr sc, sr < srN → sc < scN → (layFn sr sc).rowMode = .byWg := by intros; rfl) :
    HWgMatrixExecWP hk NW
      (.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width (layFn (idx / scN) (idx % scN))) st Q := by
  have ⟨⟨hRP, hCP, hDP⟩, hCB, hBnd, hDisj⟩ :=
    wgStore_gridHyp layFn ptrC wgX wgY N rowLim colLim idx hIdx hColLimLeN hBoundC hSpec hRowLe hColLe
  refine wgMat_end_storeSubTile_bv hbmInit ptrC wgX wgY N Ktot Amat BmatT st acc
    tid ldParamId perStoreElems perStoreTx width (layFn (idx / scN) (idx % scN))
    hU32N hWgX hWgY hPtrC hRP hCP hDP hCB hBnd hAcc
    (WgGridTilePrefix NW scN layFn wgX wgY idx) hPrev hFrame hDisj
    (fun st' _ _ _ _ _ hP hF => hCont st'
      (fun R C ⟨k, hk, hSub⟩ => hP R C (by
        rcases Nat.lt_succ_iff_lt_or_eq.mp hk with h | rfl
        · exact Or.inl ⟨k, h, hSub⟩
        · exact Or.inr hSub))
      (fun a ha => hF a (fun R C hOr => ha R C (by
        rcases hOr with ⟨k, h, hSub⟩ | hSub
        · exact ⟨k, by omega, hSub⟩
        · exact ⟨idx, by omega, hSub⟩))))
    (hRowMode (idx / scN) (idx % scN) (Nat.div_lt_of_lt_mul (Nat.mul_comm srN scN ▸ hIdx))
      (Nat.mod_lt _ (Nat.pos_of_ne_zero (fun h0 => by simp [h0] at hIdx))))

-- ===========================================================================
-- 4. FlashAttention-2 Generalized Matrix, Reduction & Pack-to-SMEM Rules
-- ===========================================================================

/-- Sequential multi-wave `loadMatrixTile` step for arbitrary `MatrixRowMode`. -/
theorem wgMat_seq_loadMatrixTile_row {hk : HKernel} {NW : Nat}
    (dst : TileReg) (tid ldParamId iterId iterScale iterBias : Nat)
    (isRowByWgY : Bool) (elems tx : Nat) (width : GWidth) (layout : MatrixTileSpec)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hBound :
      let rowBase := evalMatrixRowBase layout.rowMode isRowByWgY st0.wgX st0.wgY (st0.loopIters iterId).toNat NW st0.u32s
      ∀ w : Fin NW, 2 * ((rowBase + 16 * w.val + 16) * (st0.u32s ldParamId).toNat +
        (16 * (iterScale * (st0.loopIters iterId).toNat + iterBias) + 16)) < 2 ^ 32)
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase dst) (tileRegBase dst + 4) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 4,
        st1.vregs w l (tileRegBase dst + d) =
          st0.hbm (st0.ptrs tid + BitVec.ofNat 64
            (matTileRowByteOff
              (evalMatrixRowBase layout.rowMode isRowByWgY st0.wgX st0.wgY (st0.loopIters iterId).toNat NW st0.u32s)
              w.val (iterScale * (st0.loopIters iterId).toNat + iterBias) (st0.u32s ldParamId).toNat l + 4 * d))) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW
      (.seq (.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout) rest)
      st0 Q := by
  have hStep : HWgMatrixExecWP hk NW
      (.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout) st0
      (· = { st0 with
        vregs := fun w => hWriteSpan (st0.vregs w) (tileRegBase dst) 4 (fun l d =>
          st0.hbm (st0.ptrs tid + BitVec.ofNat 64
            (matTileRowByteOff
              (evalMatrixRowBase layout.rowMode isRowByWgY st0.wgX st0.wgY (st0.loopIters iterId).toNat NW st0.u32s)
              w.val (iterScale * (st0.loopIters iterId).toNat + iterBias) (st0.u32s ldParamId).toNat l + 4 * d))) }) := by
    refine HWgMatrixExecWP.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout st0 ?_
    cases hrm : layout.rowMode
    · refine ⟨fun w => by
        have hw := hBound w
        simp only [evalMatrixRowBase, hrm] at hw
        have hEq :
            2 * ((16 * (NW * (if isRowByWgY then st0.wgY else st0.wgX) + w.val) + 16) * (st0.u32s ldParamId).toNat +
              (16 * (iterScale * (st0.loopIters iterId).toNat + iterBias) + 16)) =
            2 * ((16 * (NW * (if isRowByWgY then st0.wgY else st0.wgX)) + 16 * w.val + 16) * (st0.u32s ldParamId).toNat +
              (16 * (iterScale * (st0.loopIters iterId).toNat + iterBias) + 16)) := by ring
        omega, ?_⟩
      simp only [evalMatrixRowBase, matTileRowByteOff_byWg]
    all_goals
      exact ⟨by simpa [evalMatrixRowBase, hrm] using hBound, rfl⟩
  refine wgMat_seq_let hStep ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l d hd; dsimp only
    exact hWriteSpan_in _ l hd

/-- Sequential multi-wave `tileMapElem` step. -/
theorem wgMat_seq_tileMapElem {hk : HKernel} {NW : Nat}
    (dst : TileReg) (op : HMapOp) (src0 src1 : HTileSrc) (flopsPerElem : Nat)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase dst) (tileRegBase dst + dst.dwords) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < dst.dwords,
        st1.vregs w l (tileRegBase dst + ele) =
          bvEvalValuOp (lowerMapOp op) (evalHTileSrc st0 w l ele src0)
            (if op.isUnaryWgMat then 0#32 else evalHTileSrc st0 w l ele src1) 0#32) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.tileMapElem dst op src0 src1 flopsPerElem) rest) st0 Q := by
  refine wgMat_seq_let (HWgMatrixExecWP.tileMapElem dst op src0 src1 flopsPerElem st0 rfl) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l ele hele; dsimp only
    exact hWriteSpan_in _ l hele

/-- Sequential multi-wave `tileRowReduce16` step. -/
theorem wgMat_seq_tileRowReduce16 {hk : HKernel} {NW : Nat}
    (dst : TileReg) (op : HMapOp) (flopsPerElem : Nat)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.lds = st0.lds →
      VRegFrame st1 st0 (tileRegBase dst) (tileRegBase dst + dst.dwords) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < dst.dwords,
        st1.vregs w l (tileRegBase dst + ele) =
          rowReduce16Op (lowerMapOp op) (fun l' => st0.vregs w l' (tileRegBase dst + ele)) l) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.tileRowReduce16 dst op flopsPerElem) rest) st0 Q := by
  refine wgMat_seq_let (HWgMatrixExecWP.tileRowReduce16 dst op flopsPerElem st0 rfl) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro w l r hr; dsimp only
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  · intro w l ele hele; dsimp only
    exact hWriteSpan_in _ l hele

/-- Sequential multi-wave `tilePackBf16ToSmem` step. -/
theorem wgMat_seq_tilePackBf16ToSmem {hk : HKernel} {NW : Nat}
    (smemId : Nat) (src : TileReg) (stageIdx : Nat)
    (rest : HStmt) (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st1 : HWgMatrixState NW,
      WgStateMetaEq st1 st0 →
      st1.vregs = st0.vregs →
      LdsFrame st1 st0
        ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx)
        ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx + 1024 * NW + 64) →
      (∀ (w : Fin NW) (hb r d : Nat) (hr : r < 16) (hd : d < 4),
        st1.lds ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx +
            512 * w.val + matSmemFragOff hb ⟨r, by omega⟩ + 4 * d) =
          packBf16Pair
            ((st0.readTile w src ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
            ((st0.readTile w src ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16)) →
      HWgMatrixExecWP hk NW rest st1 Q) :
    HWgMatrixExecWP hk NW (.seq (.tilePackBf16ToSmem smemId src stageIdx) rest) st0 Q := by
  refine wgMat_seq_let (HWgMatrixExecWP.tilePackBf16ToSmem smemId src stageIdx st0 rfl) ?_
  refine hCont _ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl ?_ ?_
  · intro a ha; dsimp only
    exact packBf16ToSmemWgLds_outside NW st0.lds _ _
      (by rcases ha with ha | ha <;> [exact Or.inl ha; exact Or.inr (Or.inr ha)])
  · intro w hb r d hr hd; dsimp only
    exact packBf16ToSmemWgLds_read_frag NW st0.lds
      ((lookupSmemTile hk.smemTiles smemId).stageOffset stageIdx)
      (fun w l ele => st0.readTile w src l ele) w hb hr hd

/-- Sequential wrapper for `HWgMatrixExecWP.forLoop`. -/
theorem wgMat_seq_forLoop {hk : HKernel} {NW : Nat}
    (Inv : Nat → HWgMatrixState NW → Prop) (n : Nat)
    (tag : String) (iterId : Nat) (trips : GDimExpr) (body rest : HStmt)
    (st0 : HWgMatrixState NW) {Q : HWgMatrixState NW → Prop}
    (hLim : evalPipelinedLoopLim hk.u32Params st0.u32s trips = BitVec.ofNat 32 n)
    (hLt : n < 2 ^ 32)
    (hInit : Inv 0 { st0 with
      loopIters := bvSetIdx st0.loopIters (iterId % 18) 0#32
      loopLims := bvSetIdx st0.loopLims (iterId % 18) (BitVec.ofNat 32 n) })
    (hIter : ∀ i < n, ∀ stI, Inv i stI → stI.loopIters iterId = BitVec.ofNat 32 i)
    (hStep : ∀ i < n, ∀ stI, Inv i stI → HWgMatrixExecWP hk NW body stI (fun stN =>
      Inv (i + 1) { stN with loopIters := bvSetIdx stN.loopIters (iterId % 18) (stN.loopIters iterId + 1#32) }))
    (hPost : ∀ stN, Inv n stN → stN.loopIters iterId = BitVec.ofNat 32 n ∧ HWgMatrixExecWP hk NW rest stN Q) :
    HWgMatrixExecWP hk NW (.seq (.forLoop tag iterId trips body) rest) st0 Q :=
  HWgMatrixExecWP.seq (fun stN => Inv n stN ∧ stN.loopIters iterId = BitVec.ofNat 32 n) Q
    (HWgMatrixExecWP.forLoop Inv n hLim hLt hInit hIter hStep (fun stN hInv => ⟨(hPost stN hInv).1, hInv, (hPost stN hInv).1⟩))
    (fun stN ⟨hInv, _⟩ => (hPost stN hInv).2)

omit [OpLean.Lang.HwFp] in
private lemma dsSwizzleBitMode_half_pres (x : Nat) (hx : x < 32) :
    dsSwizzleBitMode 0x041F x / 16 = x / 16 ∧
    dsSwizzleBitMode 0x081F x / 16 = x / 16 ∧
    dsSwizzleBitMode 0x101F x / 16 = x / 16 ∧
    dsSwizzleBitMode 0x201F x / 16 = x / 16 := by
  have hall : ∀ y : Fin 32,
      dsSwizzleBitMode 0x041F y.val / 16 = y.val / 16 ∧
      dsSwizzleBitMode 0x081F y.val / 16 = y.val / 16 ∧
      dsSwizzleBitMode 0x101F y.val / 16 = y.val / 16 ∧
      dsSwizzleBitMode 0x201F y.val / 16 = y.val / 16 := by decide
  exact hall ⟨x, hx⟩

private lemma rowReduce16Step_half_congr (op : GValuOp) (m : Nat)
    (hm : ∀ l : Fin 32, dsSwizzleBitMode m l.val / 16 = l.val / 16)
    (f g : Fin 32 → BitVec 32) (l : Fin 32)
    (h : ∀ l' : Fin 32, l'.val / 16 = l.val / 16 → f l' = g l') :
    rowReduce16Step op m f l = rowReduce16Step op m g l := by
  simp only [rowReduce16Step, dite_eq_left_of_eq_true (eq_true (dsSwizzleBitMode_lt32 m l))]
  rw [h l rfl, h ⟨dsSwizzleBitMode m l.val, dsSwizzleBitMode_lt32 m l⟩ (hm l)]

/-- Congruence lemma for `rowReduce16Op`: the butterfly only mixes lanes within each 16-lane half `l / 16`. -/
theorem rowReduce16Op_half_congr (op : GValuOp) (f g : Fin 32 → BitVec 32) (l : Fin 32)
    (h : ∀ l' : Fin 32, l'.val / 16 = l.val / 16 → f l' = g l') :
    rowReduce16Op op f l = rowReduce16Op op g l := by
  have hm1 : ∀ x : Fin 32, dsSwizzleBitMode 0x041F x.val / 16 = x.val / 16 :=
    fun x => (dsSwizzleBitMode_half_pres x.val x.isLt).1
  have hm2 : ∀ x : Fin 32, dsSwizzleBitMode 0x081F x.val / 16 = x.val / 16 :=
    fun x => (dsSwizzleBitMode_half_pres x.val x.isLt).2.1
  have hm3 : ∀ x : Fin 32, dsSwizzleBitMode 0x101F x.val / 16 = x.val / 16 :=
    fun x => (dsSwizzleBitMode_half_pres x.val x.isLt).2.2.1
  have hm4 : ∀ x : Fin 32, dsSwizzleBitMode 0x201F x.val / 16 = x.val / 16 :=
    fun x => (dsSwizzleBitMode_half_pres x.val x.isLt).2.2.2
  simp only [rowReduce16Op]
  refine rowReduce16Step_half_congr op 0x201F hm4 _ _ l fun l3 hl3 => ?_
  refine rowReduce16Step_half_congr op 0x101F hm3 _ _ l3 fun l2 hl2 => ?_
  refine rowReduce16Step_half_congr op 0x081F hm2 _ _ l2 fun l1 hl1 => ?_
  refine rowReduce16Step_half_congr op 0x041F hm1 _ _ l1 fun l0 hl0 => ?_
  exact h l0 (hl0.trans (hl1.trans (hl2.trans hl3)))

omit [OpLean.Lang.HwFp] in
/-- Extract-BF16 theorem for a fragment loaded from packed BF16 SMEM written by `tilePackBf16ToSmem`. -/
theorem loadFromSmem_packBf16_extractBf16_bv
    (lds : Nat → BitVec 32) (off sliceIdx : Nat)
    (srcVals : Fin 32 → Nat → BitVec 32)
    (hLds : ∀ (hb r d : Nat) (hr : r < 16) (hd : d < 4),
      lds (off + 512 * sliceIdx + matSmemFragOff hb ⟨r, by omega⟩ + 4 * d) =
        packBf16Pair
          ((srcVals ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
          ((srcVals ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16))
    (vregs : Fin 32 → Nat → BitVec 32) (dst : TileReg)
    (hDst : ¬dst.isAccum ∧ dst.id < 40)
    (hReg : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase dst + d) =
        if d < 4 then lds (off + 512 * sliceIdx + matSmemFragOff 0 l + 4 * d)
        else lds (off + 512 * sliceIdx + matSmemFragOff 1 l + 4 * (d - 4)))
    (rc : Nat) (hrc : rc < 16) (k : Fin 16) :
    wmmaExtractBf16 vregs rc (8 + 4 * (dst.id % 40)) k.val =
      (srcVals ⟨16 * (rc % 2) + k.val, by have hk16 := k.isLt; omega⟩ (rc / 2)).extractLsb' 16 16 := by
  have hrc32 : rc < 32 := by omega
  have hk16 : k.val < 16 := k.isLt
  have hBase : 8 + 4 * (dst.id % 40) = tileRegBase dst := by
    simp [tileRegBase, hDst.1, Nat.mod_eq_of_lt hDst.2]
  simp only [wmmaExtractBf16, hBase, dite_eq_left_of_eq_true (eq_true hrc32)]
  have hk2 : k.val / 2 < 8 := by omega
  rw [hReg ⟨rc, hrc32⟩ (k.val / 2) hk2]
  have hPacked :
      (if k.val / 2 < 4 then lds (off + 512 * sliceIdx + matSmemFragOff 0 ⟨rc, hrc32⟩ + 4 * (k.val / 2))
       else lds (off + 512 * sliceIdx + matSmemFragOff 1 ⟨rc, hrc32⟩ + 4 * (k.val / 2 - 4))) =
      packBf16Pair
        ((srcVals ⟨16 * (rc % 2) + 2 * (k.val / 2), by omega⟩ (rc / 2)).extractLsb' 16 16)
        ((srcVals ⟨16 * (rc % 2) + 2 * (k.val / 2) + 1, by omega⟩ (rc / 2)).extractLsb' 16 16) := by
    by_cases h4 : k.val / 2 < 4
    · simp only [h4, ↓reduceIte]
      have hl := hLds 0 rc (k.val / 2) hrc h4
      have hIdx0 : (⟨16 * (rc % 2) + 8 * (0 % 2) + 2 * (k.val / 2), by omega⟩ : Fin 32) =
          ⟨16 * (rc % 2) + 2 * (k.val / 2), by omega⟩ := Fin.ext (by dsimp only; omega)
      have hIdx1 : (⟨16 * (rc % 2) + 8 * (0 % 2) + 2 * (k.val / 2) + 1, by omega⟩ : Fin 32) =
          ⟨16 * (rc % 2) + 2 * (k.val / 2) + 1, by omega⟩ := Fin.ext (by dsimp only; omega)
      rw [hIdx0, hIdx1] at hl
      exact hl
    · simp only [h4, ↓reduceIte]
      have hl := hLds 1 rc (k.val / 2 - 4) hrc (by omega)
      have hIdx0 : (⟨16 * (rc % 2) + 8 * (1 % 2) + 2 * (k.val / 2 - 4), by omega⟩ : Fin 32) =
          ⟨16 * (rc % 2) + 2 * (k.val / 2), by omega⟩ := Fin.ext (by dsimp only; omega)
      have hIdx1 : (⟨16 * (rc % 2) + 8 * (1 % 2) + 2 * (k.val / 2 - 4) + 1, by omega⟩ : Fin 32) =
          ⟨16 * (rc % 2) + 2 * (k.val / 2) + 1, by omega⟩ := Fin.ext (by dsimp only; omega)
      rw [hIdx0, hIdx1] at hl
      exact hl
  rw [hPacked]
  by_cases hpar : k.val % 2 = 0
  · have hbeq : (k.val % 2 == 0) = true := beq_iff_eq.mpr hpar
    simp only [hbeq, ↓reduceIte, unpackBf16Lo_packBf16Pair]
    congr 2; exact Fin.ext (by dsimp only; omega)
  · have hbeq : (k.val % 2 == 0) = false := beq_false_of_ne hpar
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte, unpackBf16Hi_packBf16Pair]
    congr 2; exact Fin.ext (by dsimp only; omega)

omit [OpLean.Lang.HwFp] in
/-- Core generalized row-batched `storeMatrixTile` verification step parameterized by arbitrary
output function `valFn : Nat → Nat → BitVec 32` and `rowBase : Nat`. -/
private theorem wgMat_rowStoreSubTile_core_bv {NW : Nat}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY rowBase N : Nat) (valFn : Nat → Nat → BitVec 32)
    (st : HWgMatrixState NW) (acc : TileReg) (tid ldParamId : Nat) (lay : MatrixTileSpec)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hRowBase : evalStoreRowBase lay wgX wgY NW st.u32s = rowBase)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave)
    (hDivPos : 0 < lay.waveRowDiv)
    (hColBound : ∀ w : Fin NW, 16 * waveGridCol w.val lay + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((rowBase + 16 * waveGridRow w.val lay + 16) * N +
                                 (16 * waveGridCol w.val lay + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        valFn
          (rowBase + 16 * waveGridRow w.val lay + wmmaRowOf l ele)
          (16 * waveGridCol w.val lay + wmmaColOf l))
    (PrevWritten : Nat → Nat → Prop)
    (hPrev : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = valFn R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, PrevWritten R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    (hPrevDisj : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((rowBase + 16 * waveGridRow w.val lay + r) * N +
          (16 * waveGridCol w.val lay + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C))) :
    let st' : HWgMatrixState NW :=
      { st with
          hbm := matStoreWgRowHbm NW st.hbm (st.ptrs tid)
            (evalStoreRowBase lay st.wgX st.wgY NW st.u32s) 0
            (st.u32s ldParamId).toNat lay (fun w l ele => st.readTile w acc l ele) }
    st'.wgX = wgX ∧ st'.wgY = wgY ∧ st'.ptrs tid = ptrC ∧
    st'.u32s ldParamId = st.u32s ldParamId ∧ st'.vregs = st.vregs ∧
    (∀ R C, (PrevWritten R C ∨
        ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
          R = rowBase + 16 * waveGridRow w.val lay + r ∧
          C = 16 * waveGridCol w.val lay + c) →
      C < N → 4 * (R * N + C) < 2 ^ 32 →
      st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = valFn R C) ∧
    (∀ a : BitVec 64,
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = rowBase + 16 * waveGridRow w.val lay + r ∧
            C = 16 * waveGridCol w.val lay + c) →
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st'.hbm a = hbmInit a) := by
  refine ⟨hWgX, hWgY, hPtrC, rfl, rfl, ?_, ?_⟩
  · intro R C hRC hCN hRC32
    dsimp only
    rw [hPtrC, hWgX, hWgY, hRowBase, hU32N]
    rcases hRC with hPrevRC | ⟨w, r, c, hr, hc, rfl, rfl⟩
    · rw [matStoreWgRowHbm_outside NW st.hbm ptrC rowBase 0 N lay _ _
        (fun w r c hr hc => by simpa [Nat.zero_add] using hPrevDisj R C hPrevRC hCN hRC32 w r c hr hc)]
      exact hPrev R C hPrevRC hCN hRC32
    · rw [← show 0 + 16 * waveGridCol w.val lay + c = 16 * waveGridCol w.val lay + c by omega]
      rw [matStoreWgRowHbm_in_tile NW st.hbm ptrC rowBase 0 N lay _
        (fun w => by simpa using hColBound w) (fun w => by simpa using hBound w) hRowPos hColPos hDivPos w hr hc]
      rw [hAcc w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) (by omega)]
      have h1 : wmmaRowOf ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) = r := by
        simp only [wmmaRowOf]; omega
      have h2 : wmmaColOf ⟨(r % 2) * 16 + c, by omega⟩ = c := by
        simp only [wmmaColOf]; omega
      rw [h1, h2]
      simp only [Nat.zero_add]
  · intro a ha
    dsimp only
    rw [hPtrC, hWgX, hWgY, hRowBase, hU32N]
    rw [matStoreWgRowHbm_outside NW st.hbm ptrC rowBase 0 N lay _ a
      (fun w r c hr hc => by simpa [Nat.zero_add] using ha _ _ (Or.inr ⟨w, r, c, hr, hc, rfl, rfl⟩))]
    exact hFrame a (fun R C hP => ha R C (Or.inl hP))

/-- Sequential generalized row-batched `storeMatrixTile` sub-tile step for non-`.byWg` layouts. -/
theorem wgMat_rowStoreSubTile_step_bv {NW : Nat} {hk : HKernel}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY rowBase N : Nat) (valFn : Nat → Nat → BitVec 32)
    (st : HWgMatrixState NW) (acc : TileReg)
    (tid ldParamId perStoreElems perStoreTx : Nat) (width : GWidth)
    (lay : MatrixTileSpec) (rest : HStmt)
    (hNotByWg : lay.rowMode ≠ .byWg)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hRowBase : evalStoreRowBase lay wgX wgY NW st.u32s = rowBase)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave)
    (hDivPos : 0 < lay.waveRowDiv)
    (hColBound : ∀ w : Fin NW, 16 * waveGridCol w.val lay + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((rowBase + 16 * waveGridRow w.val lay + 16) * N +
                                 (16 * waveGridCol w.val lay + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        valFn
          (rowBase + 16 * waveGridRow w.val lay + wmmaRowOf l ele)
          (16 * waveGridCol w.val lay + wmmaColOf l))
    (PrevWritten : Nat → Nat → Prop)
    (hPrev : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = valFn R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, PrevWritten R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    (hPrevDisj : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((rowBase + 16 * waveGridRow w.val lay + r) * N +
          (16 * waveGridCol w.val lay + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)))
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st' : HWgMatrixState NW,
      st'.wgX = wgX → st'.wgY = wgY → st'.ptrs tid = ptrC →
      st'.u32s ldParamId = st.u32s ldParamId → st'.vregs = st.vregs →
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = rowBase + 16 * waveGridRow w.val lay + r ∧
            C = 16 * waveGridCol w.val lay + c) →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = valFn R C) →
      (∀ a : BitVec 64,
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
              R = rowBase + 16 * waveGridRow w.val lay + r ∧
              C = 16 * waveGridCol w.val lay + c) →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      HWgMatrixExecWP hk NW rest st' Q) :
    HWgMatrixExecWP hk NW
      (.seq (.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay) rest) st Q := by
  have ⟨h1, h2, h3, h4, h5, h6, h7⟩ :=
    wgMat_rowStoreSubTile_core_bv hbmInit ptrC wgX wgY rowBase N valFn st acc tid ldParamId lay
      hU32N hWgX hWgY hPtrC hRowBase hRowPos hColPos hDivPos hColBound hBound hAcc PrevWritten hPrev hFrame hPrevDisj
  have hExec :
      HWgMatrixExecWP hk NW (.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay) st
        (· = { st with
          hbm := matStoreWgRowHbm NW st.hbm (st.ptrs tid)
            (evalStoreRowBase lay st.wgX st.wgY NW st.u32s) 0
            (st.u32s ldParamId).toNat lay (fun w l ele => st.readTile w acc l ele) }) := by
    refine HWgMatrixExecWP.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay st ?_
    cases hrm : lay.rowMode
    · exact absurd hrm hNotByWg
    all_goals
      refine ⟨by simpa [hU32N] using hColBound, ?_, rfl⟩
      have hB := hBound
      rw [← hRowBase] at hB
      simpa [hWgX, hWgY, hU32N, hrm, evalStoreRowBase] using hB
  refine wgMat_seq_let hExec ?_
  exact hCont _ h1 h2 h3 h4 h5 h6 h7

/-- Terminal generalized row-batched `storeMatrixTile` sub-tile step for non-`.byWg` layouts. -/
theorem wgMat_rowStoreSubTile_end_bv {NW : Nat} {hk : HKernel}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY rowBase N : Nat) (valFn : Nat → Nat → BitVec 32)
    (st : HWgMatrixState NW) (acc : TileReg)
    (tid ldParamId perStoreElems perStoreTx : Nat) (width : GWidth)
    (lay : MatrixTileSpec)
    (hNotByWg : lay.rowMode ≠ .byWg)
    (hU32N : (st.u32s ldParamId).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs tid = ptrC)
    (hRowBase : evalStoreRowBase lay wgX wgY NW st.u32s = rowBase)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave)
    (hDivPos : 0 < lay.waveRowDiv)
    (hColBound : ∀ w : Fin NW, 16 * waveGridCol w.val lay + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((rowBase + 16 * waveGridRow w.val lay + 16) * N +
                                 (16 * waveGridCol w.val lay + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        valFn
          (rowBase + 16 * waveGridRow w.val lay + wmmaRowOf l ele)
          (16 * waveGridCol w.val lay + wmmaColOf l))
    (PrevWritten : Nat → Nat → Prop)
    (hPrev : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = valFn R C)
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, PrevWritten R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    (hPrevDisj : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((rowBase + 16 * waveGridRow w.val lay + r) * N +
          (16 * waveGridCol w.val lay + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)))
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ st' : HWgMatrixState NW,
      st'.wgX = wgX → st'.wgY = wgY → st'.ptrs tid = ptrC →
      st'.u32s ldParamId = st.u32s ldParamId → st'.vregs = st.vregs →
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = rowBase + 16 * waveGridRow w.val lay + r ∧
            C = 16 * waveGridCol w.val lay + c) →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = valFn R C) →
      (∀ a : BitVec 64,
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
              R = rowBase + 16 * waveGridRow w.val lay + r ∧
              C = 16 * waveGridCol w.val lay + c) →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      Q st') :
    HWgMatrixExecWP hk NW
      (.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay) st Q := by
  have ⟨h1, h2, h3, h4, h5, h6, h7⟩ :=
    wgMat_rowStoreSubTile_core_bv hbmInit ptrC wgX wgY rowBase N valFn st acc tid ldParamId lay
      hU32N hWgX hWgY hPtrC hRowBase hRowPos hColPos hDivPos hColBound hBound hAcc PrevWritten hPrev hFrame hPrevDisj
  refine HWgMatrixExecWP.storeMatrixTile acc tid ldParamId perStoreElems perStoreTx width lay st ?_
  cases hrm : lay.rowMode
  · exact absurd hrm hNotByWg
  all_goals
    refine ⟨by simpa [hU32N] using hColBound, ?_, hCont _ h1 h2 h3 h4 h5 h6 h7⟩
    have hB := hBound
    rw [← hRowBase] at hB
    simpa [hWgX, hWgY, hU32N, hrm, evalStoreRowBase] using hB

end OpLean.High

