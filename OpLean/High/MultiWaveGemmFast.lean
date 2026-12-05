/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs

/-!
# Zero-Abstraction-Tax RDNA3 WMMA GEMM Bit-Exact Refinement (`OpLean.High.MultiWaveGemmFast`)

Proves `multiWaveWmmaGemm128FastRdna3_wg_refines_hbm`: under schedule-universal ELF64 machine
workgroup execution (`BvWgExec`), `multiWaveWmmaGemm128FastRdna3Verified` computes the exact
BF16→FP32 matrix product `C[r, c] = ∑ k < 32*(kh+1), A[r, k] * B[c, k]` across every `128×128`
CTA output tile and preserves all out-of-tile HBM words unchanged.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

-- ===========================================================================
-- 1. Bit-Exact Dot-Sum, Fragment Extraction & Disjoint HBM Writeback Helpers
-- ===========================================================================

private def mwFastDotSum (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) : Nat :=
  (List.range m).foldl
    (fun s t => s + (List.finRange 16).foldl
      (fun s' k => s' + Amat r (16 * t + k.val) * BmatT c (16 * t + k.val)) 0)
    0

private lemma mwFastDotSum_succ (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) :
    mwFastDotSum Amat BmatT (m + 1) r c =
      mwFastDotSum Amat BmatT m r c +
        (List.finRange 16).foldl
          (fun s' k => s' + Amat r (16 * m + k.val) * BmatT c (16 * m + k.val)) 0 := by
  simp [mwFastDotSum, List.range_succ]

private lemma mwFastDotSum_le_mono (Amat BmatT : Nat → Nat → Nat) (m n r c : Nat)
    (hmn : m ≤ n) :
    mwFastDotSum Amat BmatT m r c ≤ mwFastDotSum Amat BmatT n r c := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hmn
  induction d with
  | zero => simp
  | succ d ih =>
      rw [← Nat.add_assoc, mwFastDotSum_succ]
      exact Nat.le_trans (ih (by omega)) (Nat.le_add_right _ _)

private lemma mwFastRange_foldl_add_split (f : Nat → Nat) (a b : Nat) :
    (List.range (a + b)).foldl (fun s k => s + f k) 0 =
      (List.range a).foldl (fun s k => s + f k) 0 +
      (List.range b).foldl (fun s k => s + f (a + k)) 0 := by
  induction b with
  | zero => simp
  | succ b ih =>
      rw [← Nat.add_assoc, List.range_succ, List.foldl_concat, List.range_succ, List.foldl_concat, ih]
      omega

private lemma mwFastRange_foldl_eq_sum_fin (f : Nat → Nat) (n : Nat) :
    (List.range n).foldl (fun s k => s + f k) 0 = ∑ k : Fin n, f k.val := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [List.range_succ, List.foldl_concat, ih, Fin.sum_univ_castSucc]
      rfl

private lemma mwFastFinRange16_foldl_eq_range (f : Nat → Nat) :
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

private lemma mwFastDotSum_eq_sum (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) :
    mwFastDotSum Amat BmatT m r c =
      ∑ k : Fin (16 * m), Amat r k.val * BmatT c k.val := by
  rw [← mwFastRange_foldl_eq_sum_fin (fun k => Amat r k * BmatT c k) (16 * m)]
  induction m with
  | zero => simp [mwFastDotSum]
  | succ m ih =>
      rw [mwFastDotSum_succ, ih, show 16 * (m + 1) = 16 * m + 16 by omega,
        mwFastRange_foldl_add_split _ (16 * m) 16,
        mwFastFinRange16_foldl_eq_range (fun k => Amat r (16 * m + k) * BmatT c (16 * m + k))]

private lemma loadFromSmem_fast_extractBf16
    (hbmInit : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (tileIdx kTile ld : Nat) (M : Nat → Nat → Nat)
    (hHbm : ∀ r j, r < 16 → 16 * kTile ≤ 2 * j → 2 * j < 16 * kTile + 16 →
      hbmInit (ptr + BitVec.ofNat 64 (2 * ((16 * tileIdx + r) * ld + 2 * j))) =
        packBf16Pair (natToBf16Bits (M (16 * tileIdx + r) (2 * j)))
                     (natToBf16Bits (M (16 * tileIdx + r) (2 * j + 1))))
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
      natToBf16Bits (M (16 * tileIdx + rc) (16 * kTile + k.val)) := by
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
      packBf16Pair (natToBf16Bits (M (16 * tileIdx + rc) (2 * (8 * kTile + k.val / 2))))
                   (natToBf16Bits (M (16 * tileIdx + rc) (2 * (8 * kTile + k.val / 2) + 1))) := by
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

private lemma fastFragOffLt512 (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) :
    matSmemFragOff hb l + 4 * d < 512 := by
  have hl := l.isLt
  have hlt16 : l.val % 16 < 16 := Nat.mod_lt l.val (by omega)
  have hx : (hb % 2) ^^^ ((l.val % 16) % 2) < 2 := by
    rcases Nat.mod_two_eq_zero_or_one hb with h1 | h1 <;>
      rcases Nat.mod_two_eq_zero_or_one (l.val % 16) with h2 | h2 <;>
      simp [h1, h2]
  simp only [matSmemFragOff]
  omega

private lemma stagePair_fast_lds_A {NW : Nat} (lds0 : Nat → BitVec 32)
    (offA offB : Nat) (hDisj : offA + 512 * NW ≤ offB ∨ offB + 512 * NW ≤ offA)
    (valsA valsB : Fin NW → Fin 32 → Nat → BitVec 32)
    (w : Fin NW) (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) :
    stageToSmemWgLds NW (stageToSmemWgLds NW lds0 offA valsA) offB valsB
      (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
      valsA w ⟨2 * (l.val % 16) + hb % 2, by omega⟩ d := by
  have hwLt := w.isLt
  have hfLt := fastFragOffLt512 hb l hd
  rw [stageToSmemWgLds_outside NW _ offB valsB (by
        rcases hDisj with h | h
        · left; omega
        · right; omega),
      stageToSmemWgLds_read_frag NW lds0 offA valsA w hb l hd]

private lemma wg_fast_seq_let {hk : HKernel} {NW : Nat} {s₁ s₂ : HStmt}
    {st st₁ : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop} :
    HWgMatrixExecWP hk NW s₁ st (· = st₁) →
    HWgMatrixExecWP hk NW s₂ st₁ Q →
    HWgMatrixExecWP hk NW (.seq s₁ s₂) st Q :=
  fun h1 h2 => HWgMatrixExecWP.seq (· = st₁) Q h1 (fun _ h => h ▸ h2)

private lemma mw_fast_bv64_add_ofNat_inj {base : BitVec 64} {a b : Nat}
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (h : base + BitVec.ofNat 64 a = base + BitVec.ofNat 64 b) : a = b := by
  have hsub : BitVec.ofNat 64 a = BitVec.ofNat 64 b := by
    have h0 := congrArg (· - base) h
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using h0
  have hto := congrArg BitVec.toNat hsub
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hto
  exact hto

private lemma mw_fast_mul_add_eq_inj {a b c d n : Nat} (hb : b < n) (hd : d < n)
    (h : a * n + b = c * n + d) : a = c ∧ b = d := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  have h' : n * a + b = n * c + d := by rw [Nat.mul_comm n a, Nat.mul_comm n c]; exact h
  have hq : a = c := by
    have hdiv := congrArg (· / n) h'
    rwa [Nat.mul_add_div hn, Nat.div_eq_of_lt hb, Nat.add_zero,
         Nat.mul_add_div hn, Nat.div_eq_of_lt hd, Nat.add_zero] at hdiv
  exact ⟨hq, by subst hq; omega⟩

private lemma mw_fast_subtile_disj_addr {NW : Nat} (ptrC : BitVec 64) (wgX wgY N : Nat)
    (lay layOther : MatrixTileSpec)
    (_hRowPos : 0 < lay.waveRowsPerWave) (_hColPos : 0 < lay.waveColsPerWave)
    (hSubNe : lay.subTileRow ≠ layOther.subTileRow ∨ lay.subTileCol ≠ layOther.subTileCol)
    (hRowsEq : lay.waveRowsPerWave = layOther.waveRowsPerWave)
    (hColsEq : lay.waveColsPerWave = layOther.waveColsPerWave)
    (hSubRowLt : lay.subTileRow < lay.waveRowsPerWave) (hSubRowOLt : layOther.subTileRow < layOther.waveRowsPerWave)
    (hSubColLt : lay.subTileCol < lay.waveColsPerWave) (hSubColOLt : layOther.subTileCol < layOther.waveColsPerWave)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (w0 : Fin NW) {r0 c0 : Nat} (hr0 : r0 < 16) (hc0 : c0 < 16)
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
  have hNatEq := mw_fast_bv64_add_ofNat_inj
    (lt_trans hLt32 (by decide : 2 ^ 32 < 2 ^ 64))
    (lt_trans hBound0 (by decide : 2 ^ 32 < 2 ^ 64)) heq
  have hRowCol := mw_fast_mul_add_eq_inj (by omega : 16 * (NW * wgX + waveGridCol w.val lay) + c < N) hc0LtN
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

private lemma mw_fast_storeSubTile_step {NW : Nat} {hk : HKernel}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N Ktot : Nat) (Amat BmatT : Nat → Nat → Nat)
    (st : HWgMatrixState NW) (acc : TileReg)
    (hU32N : (st.u32s 1).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs 2 = ptrC)
    (lay : MatrixTileSpec)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave)
    (hDivPos : 0 < lay.waveRowDiv)
    (hRowDivEq : ∀ w : Fin NW, w.val / lay.waveRowDiv < 4)
    (hColModEq : ∀ w : Fin NW, w.val % lay.waveRowDiv < 2)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        natToF32Bits (mwFastDotSum Amat BmatT Ktot
          (16 * (NW * wgY + waveGridRow w.val lay) + wmmaRowOf l ele)
          (16 * (NW * wgX + waveGridCol w.val lay) + wmmaColOf l)))
    (PrevWritten : Nat → Nat → Prop)
    (hPrev : ∀ R C, PrevWritten R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) =
        natToF32Bits (mwFastDotSum Amat BmatT Ktot R C))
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
      st'.wgX = wgX → st'.wgY = wgY → st'.ptrs 2 = ptrC →
      st'.u32s 1 = st.u32s 1 → st'.vregs = st.vregs →
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
            C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) =
          natToF32Bits (mwFastDotSum Amat BmatT Ktot R C)) →
      (∀ a : BitVec 64,
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
              R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
              C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      Q st') :
    HWgMatrixExecWP hk NW (.storeMatrixTile acc 2 1 32 32 .b32 lay) st Q := by
  have _ := hRowDivEq
  have _ := hColModEq
  refine HWgMatrixExecWP.storeMatrixTile acc 2 1 32 32 .b32 lay st
    ⟨by simpa [hWgX, hU32N] using hColBound,
     by simpa [hWgY, hWgX, hU32N] using hBound,
     hCont _ hWgX hWgY hPtrC rfl rfl ?_ ?_⟩
  · intro R C hRC hCN hCB
    dsimp only
    rcases hRC with hW | ⟨w, r, c, hr, hc, rfl, rfl⟩
    · rw [hPtrC, hWgX, hWgY, hU32N,
        matStoreWgHbm_outside NW st.hbm ptrC wgX wgY N lay _ _ (hPrevDisj R C hW hCN hCB)]
      exact hPrev R C hW hCN hCB
    · rw [hPtrC, hWgX, hWgY, hU32N,
        matStoreWgHbm_in_tile NW st.hbm ptrC wgX wgY N lay _ hColBound hBound hRowPos hColPos hDivPos w hr hc,
        hAcc w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) (by omega),
        show wmmaRowOf ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) = r by simp [wmmaRowOf]; omega,
        show wmmaColOf ⟨(r % 2) * 16 + c, by omega⟩ = c by simp [wmmaColOf]; omega]
  · intro a ha
    dsimp only
    rw [hPtrC, hWgX, hWgY, hU32N,
      matStoreWgHbm_outside NW st.hbm ptrC wgX wgY N lay _ _ (fun w r c hr hc => ha _ _ (Or.inr ⟨w, r, c, hr, hc, rfl, rfl⟩))]
    exact hFrame a (fun R C hW => ha R C (Or.inl hW))

-- ===========================================================================
-- 2. Bit-Exact End-to-End HBM Refinement (`128×128×32` Fast RDNA3 GEMM)
-- ===========================================================================

private lemma mw128Fast_wmma_frag_step
    (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (wgX wgY kTile K Ktot : Nat) (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 128 → k < Ktot → Amat (128 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 128 → k < Ktot → BmatT (128 * wgX + c) k < 256)
    (hkTileLt : 16 * kTile + 16 ≤ Ktot)
    (hInitA : ∀ r j, r < 128 → 2 * j < Ktot →
      hbmInit (ptrA + BitVec.ofNat 64 (2 * ((128 * wgY + r) * K + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (128 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (128 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 128 → 2 * j < Ktot →
      hbmInit (ptrB + BitVec.ofNat 64 (2 * ((128 * wgX + c) * K + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (128 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (128 * wgX + c) (2 * j + 1))))
    (lds : Nat → BitVec 32) (offA offB : Nat)
    (hLdsA : ∀ w : Fin 8, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrA + BitVec.ofNat 64
          (matTileByteOff (8 * wgY + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (hLdsB : ∀ w : Fin 8, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offB + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrB + BitVec.ofNat 64
          (matTileByteOff (8 * wgX + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (vregs : Fin 32 → Nat → BitVec 32)
    (fragA fragB acc : TileReg)
    (hFA : ¬fragA.isAccum ∧ fragA.id < 40) (hFB : ¬fragB.isAccum ∧ fragB.id < 40)
    (sr sc : Nat) (hsr : sr < 2) (hsc : sc < 4) (w : Fin 8)
    (hRegA : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragA + d) =
        if d < 4 then lds (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 0 l + 4 * d)
        else lds (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 1 l + 4 * (d - 4)))
    (hRegB : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragB + d) =
        if d < 4 then lds (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 0 l + 4 * d)
        else lds (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 1 l + 4 * (d - 4)))
    (l : Fin 32) (ele : Nat) (hele : ele < 8)
    (hAccPrev : vregs l (tileRegBase acc + ele) =
      natToF32Bits (mwFastDotSum Amat BmatT kTile
        (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l)))
    (hTot : mwFastDotSum Amat BmatT (kTile + 1)
        (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l) < 2 ^ 24) :
    wmmaTileStep vregs fragA fragB acc l ele =
      natToF32Bits (mwFastDotSum Amat BmatT (kTile + 1)
        (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l)) := by
  have hwLt := w.isLt
  have hRow16 : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
  have hCol16 : wmmaColOf l < 16 := by simp [wmmaColOf]; exact Nat.mod_lt _ (by omega)
  have haIdxLt : 2 * (w.val / 2) + sr < 8 := by omega
  have hbIdxLt : 4 * (w.val % 2) + sc < 8 := by omega
  let wA : Fin 8 := ⟨2 * (w.val / 2) + sr, haIdxLt⟩
  let wB : Fin 8 := ⟨4 * (w.val % 2) + sc, hbIdxLt⟩
  have hTotalNat :
      mwFastDotSum Amat BmatT kTile
          (16 * (8 * wgY + wA.val) + wmmaRowOf l ele)
          (16 * (8 * wgX + wB.val) + wmmaColOf l) +
        (List.finRange 16).foldl (fun s k =>
          s + Amat (16 * (8 * wgY + wA.val) + wmmaRowOf l ele) (16 * kTile + k.val) *
              BmatT (16 * (8 * wgX + wB.val) + wmmaColOf l) (16 * kTile + k.val)) 0 < 2 ^ 24 := by
    rw [← mwFastDotSum_succ]; exact hTot
  rw [wmmaStep_nat_acc vregs fragA fragB acc l ele
        (fun k => Amat (16 * (8 * wgY + wA.val) + wmmaRowOf l ele) (16 * kTile + k.val))
        (fun k => BmatT (16 * (8 * wgX + wB.val) + wmmaColOf l) (16 * kTile + k.val))
        (mwFastDotSum Amat BmatT kTile
          (16 * (8 * wgY + wA.val) + wmmaRowOf l ele)
          (16 * (8 * wgX + wB.val) + wmmaColOf l)),
      ← mwFastDotSum_succ]
  · intro k
    have hk2 : 16 * (8 * wgY + wA.val) + wmmaRowOf l ele = 128 * wgY + (16 * wA.val + wmmaRowOf l ele) := by ring
    rw [hk2]; exact hA_lt _ _ (by omega) (by omega)
  · intro k
    have hk2 : 16 * (8 * wgX + wB.val) + wmmaColOf l = 128 * wgX + (16 * wB.val + wmmaColOf l) := by ring
    rw [hk2]; exact hB_lt _ _ (by omega) (by omega)
  · intro k
    exact loadFromSmem_fast_extractBf16 hbmInit ptrA (8 * wgY + wA.val) kTile K Amat
      (fun r j hr _ hj1 => by
        have hEq : 16 * (8 * wgY + wA.val) + r = 128 * wgY + (16 * wA.val + r) := by ring
        rw [hEq]
        exact hInitA _ j (by omega) (by omega))
      lds offA wA.val (hLdsA wA) vregs fragA hFA hRegA (wmmaRowOf l ele) hRow16 k
  · intro k
    exact loadFromSmem_fast_extractBf16 hbmInit ptrB (8 * wgX + wB.val) kTile K BmatT
      (fun c j hc _ hj1 => by
        have hEq : 16 * (8 * wgX + wB.val) + c = 128 * wgX + (16 * wB.val + c) := by ring
        rw [hEq]
        exact hInitB _ j (by omega) (by omega))
      lds offB wB.val (hLdsB wB) vregs fragB hFB hRegB (wmmaColOf l) hCol16 k
  · exact hAccPrev
  · exact hTotalNat

set_option maxHeartbeats 800000 in
/-- **Bit-Exact 8-Wave `128×128×32` Hoisted-Address Double-Buffered WMMA GEMM End-to-End Theorem**:
Proves under schedule-universal `BvWgExec` (all `8!` wave interleavings of 8 waves × 32 lanes):
1. Every entry `(R, C)` inside the `128×128` CTA C-tile equals the exact FP32 dot product over `K`.
2. Every address outside the CTA's `128×128` C-tile preserves `hbmInit` unchanged. -/
theorem multiWaveWmmaGemm128FastRdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 128 → k < 16 * (2 * (u32s 2).toNat + 2) → Amat (128 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 128 → k < 16 * (2 * (u32s 2).toNat + 2) → BmatT (128 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (128 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (128 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (128 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (128 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 128 → c < 128 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 2)),
        Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec multiWaveWmmaGemm128FastRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128FastRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          natToF32Bits
            (∑ k : Fin (16 * (2 * (u32s 2).toNat + 2)),
              Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  set K := (u32s 0).toNat
  set N := (u32s 1).toNat
  set kh := (u32s 2).toNat
  have hkhLt : kh < 2 ^ 32 := BitVec.isLt (u32s 2)
  have hTotLt' : ∀ r c, r < 128 → c < 128 →
      mwFastDotSum Amat BmatT (2 * kh + 2) (128 * wgY + r) (128 * wgX + c) < 2 ^ 24 := by
    intro r c hr hc
    rw [mwFastDotSum_eq_sum]
    exact hTotLt r c hr hc
  let gmemA0 : TileReg := .vec 0 4
  let gmemB0 : TileReg := .vec 1 4
  let acc00 : TileReg := .acc 0 8
  let acc01 : TileReg := .acc 1 8
  let acc02 : TileReg := .acc 2 8
  let acc03 : TileReg := .acc 3 8
  let acc10 : TileReg := .acc 4 8
  let acc11 : TileReg := .acc 5 8
  let acc12 : TileReg := .acc 6 8
  let acc13 : TileReg := .acc 7 8
  let fragA0 : TileReg := .vec 18 8
  let fragA1 : TileReg := .vec 20 8
  let fragB0 : TileReg := .vec 22 8
  let fragB1 : TileReg := .vec 24 8
  let gmemA1 : TileReg := .vec 26 4
  let gmemB1 : TileReg := .vec 27 4
  let AccTileOk (acc : TileReg) (sr sc m : Nat) (st : HWgMatrixState 8) : Prop :=
    ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8,
      st.vregs w l (tileRegBase acc + ele) =
        natToF32Bits (mwFastDotSum Amat BmatT m
          (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
          (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l))
  let AccInv (m : Nat) (st : HWgMatrixState 8) : Prop :=
    AccTileOk acc00 0 0 m st ∧ AccTileOk acc01 0 1 m st ∧
    AccTileOk acc02 0 2 m st ∧ AccTileOk acc03 0 3 m st ∧
    AccTileOk acc10 1 0 m st ∧ AccTileOk acc11 1 1 m st ∧
    AccTileOk acc12 1 2 m st ∧ AccTileOk acc13 1 3 m st
  let GmemStageOk (trA trB : TileReg) (kTile : Nat) (st : HWgMatrixState 8) : Prop :=
    (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4,
      st.readTile w trA l d = hbmInit (ptrs 0 + BitVec.ofNat 64 (matTileByteOff (8 * wgY + w.val) kTile K l + 4 * d))) ∧
    (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4,
      st.readTile w trB l d = hbmInit (ptrs 1 + BitVec.ofNat 64 (matTileByteOff (8 * wgX + w.val) kTile K l + 4 * d)))
  let LdsStageOk (offA offB kTile : Nat) (lds : Nat → BitVec 32) : Prop :=
    (∀ w : Fin 8, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrs 0 + BitVec.ofNat 64
          (matTileByteOff (8 * wgY + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d))) ∧
    (∀ w : Fin 8, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offB + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrs 1 + BitVec.ofNat 64
          (matTileByteOff (8 * wgX + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
  let Inv : Nat → HWgMatrixState 8 → Prop := fun i st =>
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧
    LdsStageOk 0 8192 (2 * i) st.lds ∧
    GmemStageOk gmemA1 gmemB1 (2 * i + 1) st ∧
    AccInv (2 * i) st
  let Mid : Nat → HWgMatrixState 8 → Prop := fun i st =>
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧
    LdsStageOk 4096 12288 (2 * i + 1) st.lds ∧
    GmemStageOk gmemA0 gmemB0 (2 * i + 2) st ∧
    AccInv (2 * i + 1) st
  let Q : HWgMatrixState 8 → Prop := fun stF =>
    (∀ r c : Nat, r < 128 → c < 128 →
      stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c)))) =
        natToF32Bits
          (∑ k : Fin (16 * (2 * kh + 2)),
            Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val)) ∧
    (∀ a : BitVec 64,
      (∀ r c : Nat, r < 128 → c < 128 →
        ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c))) ≠ a) →
      stF.hbm a = hbmInit a)
  have hSmem0_0 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset 0 = 0 := by decide
  have hSmem0_1 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset 1 = 4096 := by decide
  have hSmem1_0 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset 0 = 8192 := by decide
  have hSmem1_1 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset 1 = 12288 := by decide
  have htgA0 : tileRegBase gmemA0 = 8 := by decide
  have htgB0 : tileRegBase gmemB0 = 12 := by decide
  have htgA1 : tileRegBase gmemA1 = 112 := by decide
  have htgB1 : tileRegBase gmemB1 = 116 := by decide
  have htfA0 : tileRegBase fragA0 = 80 := by decide
  have htfA1 : tileRegBase fragA1 = 88 := by decide
  have htfB0 : tileRegBase fragB0 = 96 := by decide
  have htfB1 : tileRegBase fragB1 = 104 := by decide
  have hta00 : tileRegBase acc00 = 16 := by decide
  have hta01 : tileRegBase acc01 = 24 := by decide
  have hta02 : tileRegBase acc02 = 32 := by decide
  have hta03 : tileRegBase acc03 = 40 := by decide
  have hta10 : tileRegBase acc10 = 48 := by decide
  have hta11 : tileRegBase acc11 = 56 := by decide
  have hta12 : tileRegBase acc12 = 64 := by decide
  have hta13 : tileRegBase acc13 = 72 := by decide
  have hBoundA' : ∀ (w : Fin 8) (kt : Nat), kt ≤ 2 * kh + 1 →
      2 * ((16 * (8 * wgY + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32 := by
    intro w kt hkt
    have := w.isLt
    have hmul := Nat.mul_le_mul_right K (show 16 * (8 * wgY + w.val) + 16 ≤ 128 * wgY + 128 by omega)
    omega
  have hBoundB' : ∀ (w : Fin 8) (kt : Nat), kt ≤ 2 * kh + 1 →
      2 * ((16 * (8 * wgX + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32 := by
    intro w kt hkt
    have := w.isLt
    have hmul := Nat.mul_le_mul_right K (show 16 * (8 * wgX + w.val) + 16 ≤ 128 * wgX + 128 by omega)
    omega
  have hSelRowFast : ∀ (w : Fin 8) (sr : Nat),
      evalSmemWaveSel w.val (.waveRow 1 2 sr) = 2 * (w.val / 2) + sr := by
    intro w sr
    have hSh : ∀ x : Fin 8, x.val >>> 1 = x.val / 2 := by decide
    simp only [evalSmemWaveSel, hSh w]; omega
  have hSelColFast : ∀ (w : Fin 8) (sc : Nat),
      evalSmemWaveSel w.val (.waveCol 1 4 sc) = 4 * (w.val % 2) + sc := by
    intro w sc
    have hAn : ∀ x : Fin 8, x.val &&& 1 = x.val % 2 := by decide
    simp only [evalSmemWaveSel, hAn w]; omega
  have hLoadTilePairSeq : ∀ (trA trB : TileReg) (iterScale iterBias kLoad : Nat) (rest : HStmt),
      tileRegBase trA + 4 ≤ tileRegBase trB →
      kLoad ≤ 2 * kh + 1 →
      ∀ (st : HWgMatrixState 8),
      st.hbm = hbmInit → st.wgX = wgX → st.wgY = wgY →
      st.ptrs = ptrs → st.u32s = u32s →
      iterScale * (st.loopIters 0).toNat + iterBias = kLoad →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ st' : HWgMatrixState 8,
        st'.hbm = hbmInit → st'.lds = st.lds → st'.wgX = wgX → st'.wgY = wgY →
        st'.ptrs = ptrs → st'.u32s = u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
        GmemStageOk trA trB kLoad st' →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat,
          r < tileRegBase trA ∨ (tileRegBase trA + 4 ≤ r ∧ r < tileRegBase trB) ∨ tileRegBase trB + 4 ≤ r →
          st'.vregs w l r = st.vregs w l r) →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 rest st' P) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.loadMatrixTile trA 0 0 0 iterScale iterBias true 256 16 .b128 mw128LayoutAB)
        (.seq (.loadMatrixTile trB 1 0 0 iterScale iterBias false 256 16 .b128 mw128LayoutAB) rest)) st P := by
    intro trA trB iterScale iterBias kLoad rest hAB hkLe st hHbm hWgX hWgY hPtrs hU32s hK P hCont
    refine wg_fast_seq_let (HWgMatrixExecWP.loadMatrixTile trA 0 0 0 iterScale iterBias true 256 16 .b128 mw128LayoutAB st ⟨?_, rfl⟩) ?_
    · intro w; simp only [↓reduceIte]; rw [hWgY, hU32s, hK]; exact hBoundA' w kLoad hkLe
    refine wg_fast_seq_let (HWgMatrixExecWP.loadMatrixTile trB 1 0 0 iterScale iterBias false 256 16 .b128 mw128LayoutAB _ ⟨?_, rfl⟩) ?_
    · intro w; simp only [Bool.false_eq_true, ↓reduceIte]; rw [hWgX, hU32s, hK]; exact hBoundB' w kLoad hkLe
    refine hCont _ hHbm rfl hWgX hWgY hPtrs hU32s rfl rfl ⟨?_, ?_⟩ ?_
    · intro w l d hd
      simp only [HWgMatrixState.readTile, ↓reduceIte]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hHbm, hPtrs, hWgY, hU32s, hK]
    · intro w l d hd
      simp only [HWgMatrixState.readTile, Bool.false_eq_true, ↓reduceIte]
      rw [hWriteSpan_in _ l hd, hHbm, hPtrs, hWgX, hU32s, hK]
    · intro w l r hr
      dsimp only
      rcases hr with hr | ⟨hr1, hr2⟩ | hr
      · rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l hr]
      · rw [hWriteSpan_lt _ l hr2, hWriteSpan_ge _ l hr1]
      · rw [hWriteSpan_ge _ l hr, hWriteSpan_ge _ l (by omega)]
  have hLoad4FragsSeq : ∀ (stageComp offA offB : Nat) (rest : HStmt),
      (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageComp = offA →
      (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageComp = offB →
      ∀ (st0 : HWgMatrixState 8) (P : HWgMatrixState 8 → Prop),
      (∀ st4 : HWgMatrixState 8,
        st4.hbm = st0.hbm → st4.lds = st0.lds → st4.wgX = st0.wgX → st4.wgY = st0.wgY →
        st4.ptrs = st0.ptrs → st4.u32s = st0.u32s →
        st4.loopIters = st0.loopIters → st4.loopLims = st0.loopLims →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, r < 80 ∨ 112 ≤ r → st4.vregs w l r = st0.vregs w l r) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA0 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB0 + d) =
          if d < 4 then st0.lds (offB + 512 * (4 * (w.val % 2) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (4 * (w.val % 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA1 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB1 + d) =
          if d < 4 then st0.lds (offB + 512 * (4 * (w.val % 2) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (4 * (w.val % 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 rest st4 P) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0))
        (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 0))
        (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1))
        (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 1)) rest)))) st0 P := by
    intro stageComp offA offB rest hSA hSB st0 P hCont
    refine wg_fast_seq_let (HWgMatrixExecWP.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0) st0 rfl) ?_
    refine wg_fast_seq_let (HWgMatrixExecWP.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 0) _ rfl) ?_
    refine wg_fast_seq_let (HWgMatrixExecWP.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1) _ rfl) ?_
    refine wg_fast_seq_let (HWgMatrixExecWP.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 1) _ rfl) ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_ ?_ ?_ ?_
    · intro w l r hr
      dsimp only
      rcases hr with hr | hr
      · rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega)]
      · rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128FastRdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSA, hSelRowFast w 0]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128FastRdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_in _ l hd, hSB, hSelColFast w 0]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128FastRdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSA, hSelRowFast w 1]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128FastRdna3HK]
      rw [hWriteSpan_in _ l hd, hSB, hSelColFast w 1]
  have hStageLdsSeq : ∀ (st : HWgMatrixState 8) (trA trB : TileReg)
      (stageIdx kLoad offLoadA offLoadB : Nat) (rest : HStmt),
      (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageIdx = offLoadA →
      (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageIdx = offLoadB →
      offLoadA + 4096 ≤ offLoadB →
      GmemStageOk trA trB kLoad st →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ stS : HWgMatrixState 8,
        stS.hbm = st.hbm → stS.wgX = st.wgX → stS.wgY = st.wgY →
        stS.ptrs = st.ptrs → stS.u32s = st.u32s →
        stS.loopIters = st.loopIters → stS.loopLims = st.loopLims →
        stS.vregs = st.vregs →
        LdsStageOk offLoadA offLoadB kLoad stS.lds →
        (∀ a : Nat, (a < offLoadA ∨ offLoadA + 4096 ≤ a) → (a < offLoadB ∨ offLoadB + 4096 ≤ a) →
          stS.lds a = st.lds a) →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 rest stS P) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.stageToSmem 0 trA stageIdx .b128) (.seq (.stageToSmem 1 trB stageIdx .b128) rest)) st P := by
    intro st trA trB stageIdx kLoad offLoadA offLoadB rest hS0 hS1 hDisj ⟨hRA, hRB⟩ P hCont
    refine wg_fast_seq_let (HWgMatrixExecWP.stageToSmem 0 trA stageIdx .b128 st rfl) ?_
    refine wg_fast_seq_let (HWgMatrixExecWP.stageToSmem 1 trB stageIdx .b128 _ rfl) ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · dsimp only [multiWaveWmmaGemm128FastRdna3HK, HWgMatrixState.readTile]
      rw [hS0, hS1]
      constructor
      · intro w hb hhb l d hd
        rw [stagePair_fast_lds_A st.lds offLoadA offLoadB (Or.inl hDisj) _ _ w hb l hd]
        exact hRA w _ d hd
      · intro w hb hhb l d hd
        rw [stageToSmemWgLds_read_frag 8 _ offLoadB _ w hb l hd]
        exact hRB w _ d hd
    · intro a ha hb
      dsimp only [multiWaveWmmaGemm128FastRdna3HK]
      rw [hS0, hS1]
      rw [stageToSmemWgLds_outside 8 _ offLoadB _ hb, stageToSmemWgLds_outside 8 st.lds offLoadA _ ha]
  have hLdsStagePres : ∀ (lds0 lds1 : Nat → BitVec 32) (offCA offCB offLA offLB kComp : Nat),
      LdsStageOk offCA offCB kComp lds0 →
      (offCA + 4096 ≤ offLA ∨ offLA + 4096 ≤ offCA) →
      (offCA + 4096 ≤ offLB ∨ offLB + 4096 ≤ offCA) →
      (offCB + 4096 ≤ offLA ∨ offLA + 4096 ≤ offCB) →
      (offCB + 4096 ≤ offLB ∨ offLB + 4096 ≤ offCB) →
      (∀ a : Nat, (a < offLA ∨ offLA + 4096 ≤ a) → (a < offLB ∨ offLB + 4096 ≤ a) → lds1 a = lds0 a) →
      LdsStageOk offCA offCB kComp lds1 := by
    intro lds0 lds1 offCA offCB offLA offLB kComp ⟨hA, hB⟩ d1 d2 d3 d4 hOut
    constructor
    · intro w hb hhb l d hd
      have hw := w.isLt; have hf := fastFragOffLt512 hb l hd
      rw [hOut _ (by rcases d1 with h | h <;> [left; right] <;> omega)
                  (by rcases d2 with h | h <;> [left; right] <;> omega)]
      exact hA w hb hhb l d hd
    · intro w hb hhb l d hd
      have hw := w.isLt; have hf := fastFragOffLt512 hb l hd
      rw [hOut _ (by rcases d3 with h | h <;> [left; right] <;> omega)
                  (by rcases d4 with h | h <;> [left; right] <;> omega)]
      exact hB w hb hhb l d hd
  have hTileBound : ∀ (w : Fin 8) (sr sc : Nat) (l : Fin 32) (ele : Nat),
      sr < 2 → sc < 4 → ele < 8 → ∀ m ≤ 2 * kh + 2,
      mwFastDotSum Amat BmatT m
        (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l) < 2 ^ 24 := by
    intro w sr sc l ele hsr hsc hele m hm
    have hw := w.isLt
    have hr128 : 16 * (2 * (w.val / 2) + sr) + wmmaRowOf l ele < 128 := by
      simp [wmmaRowOf]; have := l.isLt; omega
    have hc128 : 16 * (4 * (w.val % 2) + sc) + wmmaColOf l < 128 := by
      simp [wmmaColOf]; have := Nat.mod_lt l.val (by decide : 0 < 16); omega
    have hRowEq : 16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele =
        128 * wgY + (16 * (2 * (w.val / 2) + sr) + wmmaRowOf l ele) := by ring
    have hColEq : 16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l =
        128 * wgX + (16 * (4 * (w.val % 2) + sc) + wmmaColOf l) := by ring
    rw [hRowEq, hColEq]
    exact lt_of_le_of_lt (mwFastDotSum_le_mono Amat BmatT m (2 * kh + 2) _ _ hm) (hTotLt' _ _ hr128 hc128)
  have hContractOneSeq : ∀ (fragA fragB acc : TileReg) (sr sc kComp offA offB : Nat) (rest : HStmt),
      ¬fragA.isAccum ∧ fragA.id < 40 → ¬fragB.isAccum ∧ fragB.id < 40 →
      sr < 2 → sc < 4 → kComp ≤ 2 * kh + 1 →
      ∀ (stC : HWgMatrixState 8) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragA + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragB + d) =
        if d < 4 then ldsSnap (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) →
      AccTileOk acc sr sc kComp stC →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ stN : HWgMatrixState 8,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s →
        stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        AccTileOk acc sr sc (kComp + 1) stN →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat,
          r < tileRegBase acc ∨ tileRegBase acc + 8 ≤ r → stN.vregs w l r = stC.vregs w l r) →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 rest stN P) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16)) rest) stC P := by
    intro fragA fragB acc sr sc kComp offA offB rest hFAok hFBok hsr hsc hkLe stC ldsSnap ⟨hLA, hLB⟩ hFA hFB hAcc P hCont
    refine HWgMatrixExecWP.seq (· = _) P
      (HWgMatrixExecWP.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16) stC rfl) ?_
    intro _ hEq; rw [hEq]
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · intro w l ele hele
      dsimp only
      rw [hWriteSpan_in _ l hele]
      exact mw128Fast_wmma_frag_step hbmInit (ptrs 0) (ptrs 1) wgX wgY kComp K (16 * (2 * kh + 2)) Amat BmatT
        hA_lt hB_lt (by omega) hInitA hInitB ldsSnap offA offB hLA hLB (stC.vregs w) fragA fragB acc
        hFAok hFBok sr sc hsr hsc w (hFA w) (hFB w) l ele hele (hAcc w l ele hele)
        (hTileBound w sr sc l ele hsr hsc hele (kComp + 1) (by omega))
    · intro w l r hr
      dsimp only
      rcases hr with hr | hr
      · exact hWriteSpan_lt _ l hr
      · exact hWriteSpan_ge _ l hr
  have hContractOneEnd : ∀ (fragA fragB acc : TileReg) (sr sc kComp offA offB : Nat),
      ¬fragA.isAccum ∧ fragA.id < 40 → ¬fragB.isAccum ∧ fragB.id < 40 →
      sr < 2 → sc < 4 → kComp ≤ 2 * kh + 1 →
      ∀ (stC : HWgMatrixState 8) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragA + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragB + d) =
        if d < 4 then ldsSnap (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) →
      AccTileOk acc sr sc kComp stC →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ stN : HWgMatrixState 8,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s →
        stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        AccTileOk acc sr sc (kComp + 1) stN →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat,
          r < tileRegBase acc ∨ tileRegBase acc + 8 ≤ r → stN.vregs w l r = stC.vregs w l r) →
        P stN) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16)) stC P := by
    intro fragA fragB acc sr sc kComp offA offB hFAok hFBok hsr hsc hkLe stC ldsSnap ⟨hLA, hLB⟩ hFA hFB hAcc P hCont
    refine HWgMatrixExecWP.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16) stC ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · intro w l ele hele
      dsimp only
      rw [hWriteSpan_in _ l hele]
      exact mw128Fast_wmma_frag_step hbmInit (ptrs 0) (ptrs 1) wgX wgY kComp K (16 * (2 * kh + 2)) Amat BmatT
        hA_lt hB_lt (by omega) hInitA hInitB ldsSnap offA offB hLA hLB (stC.vregs w) fragA fragB acc
        hFAok hFBok sr sc hsr hsc w (hFA w) (hFB w) l ele hele (hAcc w l ele hele)
        (hTileBound w sr sc l ele hsr hsc hele (kComp + 1) (by omega))
    · intro w l r hr
      dsimp only
      rcases hr with hr | hr
      · exact hWriteSpan_lt _ l hr
      · exact hWriteSpan_ge _ l hr
  have hLoadBColSeq : ∀ (fragB : TileReg) (stageComp offB sc : Nat) (rest : HStmt),
      (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageComp = offB →
      ∀ (st0 : HWgMatrixState 8) (P : HWgMatrixState 8 → Prop),
      (∀ st1 : HWgMatrixState 8,
        st1.hbm = st0.hbm → st1.lds = st0.lds → st1.wgX = st0.wgX → st1.wgY = st0.wgY →
        st1.ptrs = st0.ptrs → st1.u32s = st0.u32s →
        st1.loopIters = st0.loopIters → st1.loopLims = st0.loopLims →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, r < tileRegBase fragB ∨ tileRegBase fragB + 8 ≤ r → st1.vregs w l r = st0.vregs w l r) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st1.vregs w l (tileRegBase fragB + d) =
          if d < 4 then st0.lds (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (4 * (w.val % 2) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 rest st1 P) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.loadFromSmem fragB 1 stageComp .b128 (.waveCol 1 4 sc)) rest) st0 P := by
    intro fragB stageComp offB sc rest hSB st0 P hCont
    refine wg_fast_seq_let (HWgMatrixExecWP.loadFromSmem fragB 1 stageComp .b128 (.waveCol 1 4 sc) st0 rfl) ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · intro w l r hr; dsimp only
      rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
    · intro w l d hd; dsimp only [multiWaveWmmaGemm128FastRdna3HK]
      rw [hWriteSpan_in _ l hd, hSB, hSelColFast w sc]
  -- First 4 sub-tiles (`acc00, acc10, acc01, acc11`) + interleaved col 2/3 loads (`fragB0, fragB1`)
  have hComputePre : ∀ (stageComp kComp offA offB : Nat) (tailStmt : HStmt),
      (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageComp = offA →
      (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageComp = offB →
      kComp ≤ 2 * kh + 1 →
      ∀ (st0 : HWgMatrixState 8),
      LdsStageOk offA offB kComp st0.lds →
      AccInv kComp st0 →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ stM : HWgMatrixState 8,
        stM.hbm = st0.hbm → stM.lds = st0.lds → stM.wgX = st0.wgX → stM.wgY = st0.wgY →
        stM.ptrs = st0.ptrs → stM.u32s = st0.u32s →
        stM.loopIters = st0.loopIters → stM.loopLims = st0.loopLims →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, r < 16 ∨ 112 ≤ r → stM.vregs w l r = st0.vregs w l r) →
        AccTileOk acc00 0 0 (kComp + 1) stM → AccTileOk acc01 0 1 (kComp + 1) stM →
        AccTileOk acc02 0 2 kComp stM → AccTileOk acc03 0 3 kComp stM →
        AccTileOk acc10 1 0 (kComp + 1) stM → AccTileOk acc11 1 1 (kComp + 1) stM →
        AccTileOk acc12 1 2 kComp stM → AccTileOk acc13 1 3 kComp stM →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stM.vregs w l (tileRegBase fragA0 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stM.vregs w l (tileRegBase fragA1 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stM.vregs w l (tileRegBase fragB0 + d) =
          if d < 4 then st0.lds (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stM.vregs w l (tileRegBase fragB1 + d) =
          if d < 4 then st0.lds (offB + 512 * (4 * (w.val % 2) + 3) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (4 * (w.val % 2) + 3) + matSmemFragOff 1 l + 4 * (d - 4))) →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 tailStmt stM P) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0))
        (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 0))
        (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1))
        (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 1))
        (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
        (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 2))
        (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))
        (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 3)) tailStmt)))))))))) st0 P := by
    intro stageComp kComp offA offB tailStmt hSA hSB hkLe st0 hLS ⟨h00, h01, h02, h03, h10, h11, h12, h13⟩ P hCont
    refine hLoad4FragsSeq stageComp offA offB _ hSA hSB st0 P ?_
    intro st4 h4_hb h4_ld h4_wx h4_wy h4_pt h4_u h4_li h4_ll hPres4 hFA0 hFB0 hFA1 hFB1
    refine hContractOneSeq fragA0 fragB0 acc00 0 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st4 st0.lds hLS hFA0 hFB0
      (fun w l ele hele => by rw [hPres4 w l _ (Or.inl (by omega))]; exact h00 w l ele hele) P ?_
    intro s1 h1_hb h1_ld h1_wx h1_wy h1_pt h1_u h1_li h1_ll h00_1 hP1
    refine hContractOneSeq fragA1 fragB0 acc10 1 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s1 st0.lds hLS
      (fun w l d hd => by rw [hP1 w l _ (Or.inr (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hP1 w l _ (Or.inr (by omega))]; exact hFB0 w l d hd)
      (fun w l ele hele => by rw [hP1 w l _ (Or.inr (by omega)), hPres4 w l _ (Or.inl (by omega))]; exact h10 w l ele hele) P ?_
    intro s2 h2_hb h2_ld h2_wx h2_wy h2_pt h2_u h2_li h2_ll h10_2 hP2
    refine hLoadBColSeq fragB0 stageComp offB 2 _ hSB s2 P ?_
    intro s3 h3_hb h3_ld h3_wx h3_wy h3_pt h3_u h3_li h3_ll hP3 h3_B0'
    have h3_ld0 : s3.lds = st0.lds := by rw [h3_ld, h2_ld, h1_ld, h4_ld]
    have h3_B0 : ∀ w l d, d < 8 → s3.vregs w l (tileRegBase fragB0 + d) =
        if d < 4 then st0.lds (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 0 l + 4 * d)
        else st0.lds (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
      rw [h3_B0' w l d hd, h2_ld, h1_ld, h4_ld]
    have h3_A0 : ∀ w l d, d < 8 → s3.vregs w l (tileRegBase fragA0 + d) =
        if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
        else st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
      rw [hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFA0 w l d hd
    have h3_A1 : ∀ w l d, d < 8 → s3.vregs w l (tileRegBase fragA1 + d) =
        if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
      rw [hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFA1 w l d hd
    have h3_B1 : ∀ w l d, d < 8 → s3.vregs w l (tileRegBase fragB1 + d) =
        if d < 4 then st0.lds (offB + 512 * (4 * (w.val % 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else st0.lds (offB + 512 * (4 * (w.val % 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
      rw [hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFB1 w l d hd
    refine hContractOneSeq fragA0 fragB1 acc01 0 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s3 st0.lds hLS h3_A0 h3_B1
      (fun w l ele hele => by
        rw [hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega)), hPres4 w l _ (Or.inl (by omega))]
        exact h01 w l ele hele) P ?_
    intro s4 h4'_hb h4'_ld h4'_wx h4'_wy h4'_pt h4'_u h4'_li h4'_ll h01_4 hP4
    refine hContractOneSeq fragA1 fragB1 acc11 1 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s4 st0.lds hLS
      (fun w l d hd => by rw [hP4 w l _ (Or.inr (by omega))]; exact h3_A1 w l d hd)
      (fun w l d hd => by rw [hP4 w l _ (Or.inr (by omega))]; exact h3_B1 w l d hd)
      (fun w l ele hele => by
        rw [hP4 w l _ (Or.inr (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega)), hPres4 w l _ (Or.inl (by omega))]
        exact h11 w l ele hele) P ?_
    intro s5 h5_hb h5_ld h5_wx h5_wy h5_pt h5_u h5_li h5_ll h11_5 hP5
    refine hLoadBColSeq fragB1 stageComp offB 3 _ hSB s5 P ?_
    intro s6 h6_hb h6_ld h6_wx h6_wy h6_pt h6_u h6_li h6_ll hP6 h6_B1'
    refine hCont s6
      (by rw [h6_hb, h5_hb, h4'_hb, h3_hb, h2_hb, h1_hb, h4_hb])
      (by rw [h6_ld, h5_ld, h4'_ld, h3_ld0])
      (by rw [h6_wx, h5_wx, h4'_wx, h3_wx, h2_wx, h1_wx, h4_wx])
      (by rw [h6_wy, h5_wy, h4'_wy, h3_wy, h2_wy, h1_wy, h4_wy])
      (by rw [h6_pt, h5_pt, h4'_pt, h3_pt, h2_pt, h1_pt, h4_pt])
      (by rw [h6_u, h5_u, h4'_u, h3_u, h2_u, h1_u, h4_u])
      (by rw [h6_li, h5_li, h4'_li, h3_li, h2_li, h1_li, h4_li])
      (by rw [h6_ll, h5_ll, h4'_ll, h3_ll, h2_ll, h1_ll, h4_ll])
      ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    · intro w l r hr
      rcases hr with hr | hr
      · rw [hP6 w l r (Or.inl (by omega)), hP5 w l r (Or.inl (by omega)), hP4 w l r (Or.inl (by omega)),
            hP3 w l r (Or.inl (by omega)), hP2 w l r (Or.inl (by omega)), hP1 w l r (Or.inl (by omega)), hPres4 w l r (Or.inl (by omega))]
      · rw [hP6 w l r (Or.inr (by omega)), hP5 w l r (Or.inr (by omega)), hP4 w l r (Or.inr (by omega)),
            hP3 w l r (Or.inr (by omega)), hP2 w l r (Or.inr (by omega)), hP1 w l r (Or.inr (by omega)), hPres4 w l r (Or.inr hr)]
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inl (by omega)), hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega))]; exact h00_1 w l ele hele
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inl (by omega))]; exact h01_4 w l ele hele
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inl (by omega)), hP4 w l _ (Or.inr (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega)), hPres4 w l _ (Or.inl (by omega))]; exact h02 w l ele hele
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inl (by omega)), hP4 w l _ (Or.inr (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega)), hPres4 w l _ (Or.inl (by omega))]; exact h03 w l ele hele
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inl (by omega)), hP4 w l _ (Or.inr (by omega)), hP3 w l _ (Or.inl (by omega))]; exact h10_2 w l ele hele
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega))]; exact h11_5 w l ele hele
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inr (by omega)), hP4 w l _ (Or.inr (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega)), hPres4 w l _ (Or.inl (by omega))]; exact h12 w l ele hele
    · intro w l ele hele; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inr (by omega)), hP4 w l _ (Or.inr (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega)), hPres4 w l _ (Or.inl (by omega))]; exact h13 w l ele hele
    · intro w l d hd; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inr (by omega)), hP4 w l _ (Or.inr (by omega))]; exact h3_A0 w l d hd
    · intro w l d hd; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inr (by omega)), hP4 w l _ (Or.inr (by omega))]; exact h3_A1 w l d hd
    · intro w l d hd; rw [hP6 w l _ (Or.inl (by omega)), hP5 w l _ (Or.inr (by omega)), hP4 w l _ (Or.inr (by omega))]; exact h3_B0 w l d hd
    · intro w l d hd; rw [h6_B1' w l d hd, h5_ld, h4'_ld, h3_ld0]
  -- Last 4 sub-tiles (`acc02, acc12, acc03, acc13`) optionally followed by `.syncThreads` (`rest = .syncThreads` or end)
  have hContract23 : ∀ (kComp offA offB : Nat) (st0 : HWgMatrixState 8) (ldsSnap : Nat → BitVec 32),
      kComp ≤ 2 * kh + 1 →
      LdsStageOk offA offB kComp ldsSnap →
      AccTileOk acc00 0 0 (kComp + 1) st0 → AccTileOk acc01 0 1 (kComp + 1) st0 →
      AccTileOk acc02 0 2 kComp st0 → AccTileOk acc03 0 3 kComp st0 →
      AccTileOk acc10 1 0 (kComp + 1) st0 → AccTileOk acc11 1 1 (kComp + 1) st0 →
      AccTileOk acc12 1 2 kComp st0 → AccTileOk acc13 1 3 kComp st0 →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragA0 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragA1 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragB0 + d) =
        if d < 4 then ldsSnap (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragB1 + d) =
        if d < 4 then ldsSnap (offB + 512 * (4 * (w.val % 2) + 3) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (4 * (w.val % 2) + 3) + matSmemFragOff 1 l + 4 * (d - 4))) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.tileContract acc02 fragA0 fragB0 acc02 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc12 fragA1 fragB0 acc12 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc03 fragA0 fragB1 acc03 (.wmmaBf16 16 16 16))
              (.tileContract acc13 fragA1 fragB1 acc13 (.wmmaBf16 16 16 16)))))
        st0 (fun stF => stF.hbm = st0.hbm ∧ stF.lds = st0.lds ∧ stF.wgX = st0.wgX ∧ stF.wgY = st0.wgY ∧
          stF.ptrs = st0.ptrs ∧ stF.u32s = st0.u32s ∧ stF.loopIters = st0.loopIters ∧ stF.loopLims = st0.loopLims ∧
          (∀ w l r, (r < 32 ∨ (48 ≤ r ∧ r < 64) ∨ 80 ≤ r) → stF.vregs w l r = st0.vregs w l r) ∧
          AccInv (kComp + 1) stF) := by
    intro kComp offA offB st0 ldsSnap hkLe hLS h00 h01 h02 h03 h10 h11 h12 h13 hFA0 hFA1 hFB0 hFB1
    refine hContractOneSeq fragA0 fragB0 acc02 0 2 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st0 ldsSnap hLS hFA0 hFB0 h02 _ ?_
    intro s1 h1_hb h1_ld h1_wx h1_wy h1_pt h1_u h1_li h1_ll h02_1 hP1
    refine hContractOneSeq fragA1 fragB0 acc12 1 2 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s1 ldsSnap hLS
      (fun w l d hd => by rw [hP1 w l _ (Or.inr (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hP1 w l _ (Or.inr (by omega))]; exact hFB0 w l d hd)
      (fun w l ele hele => by rw [hP1 w l _ (Or.inr (by omega))]; exact h12 w l ele hele) _ ?_
    intro s2 h2_hb h2_ld h2_wx h2_wy h2_pt h2_u h2_li h2_ll h12_2 hP2
    refine hContractOneSeq fragA0 fragB1 acc03 0 3 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s2 ldsSnap hLS
      (fun w l d hd => by rw [hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFA0 w l d hd)
      (fun w l d hd => by rw [hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h03 w l ele hele) _ ?_
    intro s3 h3_hb h3_ld h3_wx h3_wy h3_pt h3_u h3_li h3_ll h03_3 hP3
    refine hContractOneEnd fragA1 fragB1 acc13 1 3 kComp offA offB
      (by decide) (by decide) (by omega) (by omega) hkLe s3 ldsSnap hLS
      (fun w l d hd => by rw [hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h13 w l ele hele) _ ?_
    intro s4 h4_hb h4_ld h4_wx h4_wy h4_pt h4_u h4_li h4_ll h13_4 hP4
    refine ⟨by rw [h4_hb, h3_hb, h2_hb, h1_hb], by rw [h4_ld, h3_ld, h2_ld, h1_ld],
      by rw [h4_wx, h3_wx, h2_wx, h1_wx], by rw [h4_wy, h3_wy, h2_wy, h1_wy],
      by rw [h4_pt, h3_pt, h2_pt, h1_pt], by rw [h4_u, h3_u, h2_u, h1_u],
      by rw [h4_li, h3_li, h2_li, h1_li], by rw [h4_ll, h3_ll, h2_ll, h1_ll], ?_, ?_⟩
    · intro w l r hr
      rcases hr with hr | ⟨hr1, hr2⟩ | hr
      · rw [hP4 w l r (Or.inl (by omega)), hP3 w l r (Or.inl (by omega)), hP2 w l r (Or.inl (by omega)), hP1 w l r (Or.inl hr)]
      · rw [hP4 w l r (Or.inl (by omega)), hP3 w l r (Or.inr (by omega)), hP2 w l r (Or.inl (by omega)), hP1 w l r (Or.inr (by omega))]
      · rw [hP4 w l r (Or.inr hr), hP3 w l r (Or.inr (by omega)), hP2 w l r (Or.inr (by omega)), hP1 w l r (Or.inr (by omega))]
    · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, h13_4⟩
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inl (by omega))]; exact h00 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inl (by omega))]; exact h01 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega))]; exact h02_1 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega))]; exact h03_3 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h10 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h11 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inr (by omega))]; exact h12_2 w l ele hele
  have hContract23Seq : ∀ (kComp offA offB : Nat) (rest : HStmt) (st0 : HWgMatrixState 8) (ldsSnap : Nat → BitVec 32),
      kComp ≤ 2 * kh + 1 →
      LdsStageOk offA offB kComp ldsSnap →
      AccTileOk acc00 0 0 (kComp + 1) st0 → AccTileOk acc01 0 1 (kComp + 1) st0 →
      AccTileOk acc02 0 2 kComp st0 → AccTileOk acc03 0 3 kComp st0 →
      AccTileOk acc10 1 0 (kComp + 1) st0 → AccTileOk acc11 1 1 (kComp + 1) st0 →
      AccTileOk acc12 1 2 kComp st0 → AccTileOk acc13 1 3 kComp st0 →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragA0 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragA1 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragB0 + d) =
        if d < 4 then ldsSnap (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (4 * (w.val % 2) + 2) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st0.vregs w l (tileRegBase fragB1 + d) =
        if d < 4 then ldsSnap (offB + 512 * (4 * (w.val % 2) + 3) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (4 * (w.val % 2) + 3) + matSmemFragOff 1 l + 4 * (d - 4))) →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ stF : HWgMatrixState 8,
        stF.hbm = st0.hbm → stF.lds = st0.lds → stF.wgX = st0.wgX → stF.wgY = st0.wgY →
        stF.ptrs = st0.ptrs → stF.u32s = st0.u32s → stF.loopIters = st0.loopIters → stF.loopLims = st0.loopLims →
        (∀ w l r, (r < 32 ∨ (48 ≤ r ∧ r < 64) ∨ 80 ≤ r) → stF.vregs w l r = st0.vregs w l r) →
        AccInv (kComp + 1) stF →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 rest stF P) →
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (.seq (.tileContract acc02 fragA0 fragB0 acc02 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc12 fragA1 fragB0 acc12 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc03 fragA0 fragB1 acc03 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc13 fragA1 fragB1 acc13 (.wmmaBf16 16 16 16)) rest)))) st0 P := by
    intro kComp offA offB rest st0 ldsSnap hkLe hLS h00 h01 h02 h03 h10 h11 h12 h13 hFA0 hFA1 hFB0 hFB1 P hCont
    refine hContractOneSeq fragA0 fragB0 acc02 0 2 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st0 ldsSnap hLS hFA0 hFB0 h02 P ?_
    intro s1 h1_hb h1_ld h1_wx h1_wy h1_pt h1_u h1_li h1_ll h02_1 hP1
    refine hContractOneSeq fragA1 fragB0 acc12 1 2 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s1 ldsSnap hLS
      (fun w l d hd => by rw [hP1 w l _ (Or.inr (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hP1 w l _ (Or.inr (by omega))]; exact hFB0 w l d hd)
      (fun w l ele hele => by rw [hP1 w l _ (Or.inr (by omega))]; exact h12 w l ele hele) P ?_
    intro s2 h2_hb h2_ld h2_wx h2_wy h2_pt h2_u h2_li h2_ll h12_2 hP2
    refine hContractOneSeq fragA0 fragB1 acc03 0 3 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s2 ldsSnap hLS
      (fun w l d hd => by rw [hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFA0 w l d hd)
      (fun w l d hd => by rw [hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h03 w l ele hele) P ?_
    intro s3 h3_hb h3_ld h3_wx h3_wy h3_pt h3_u h3_li h3_ll h03_3 hP3
    refine hContractOneSeq fragA1 fragB1 acc13 1 3 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe s3 ldsSnap hLS
      (fun w l d hd => by rw [hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inr (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h13 w l ele hele) P ?_
    intro s4 h4_hb h4_ld h4_wx h4_wy h4_pt h4_u h4_li h4_ll h13_4 hP4
    refine hCont s4 (by rw [h4_hb, h3_hb, h2_hb, h1_hb]) (by rw [h4_ld, h3_ld, h2_ld, h1_ld])
      (by rw [h4_wx, h3_wx, h2_wx, h1_wx]) (by rw [h4_wy, h3_wy, h2_wy, h1_wy])
      (by rw [h4_pt, h3_pt, h2_pt, h1_pt]) (by rw [h4_u, h3_u, h2_u, h1_u])
      (by rw [h4_li, h3_li, h2_li, h1_li]) (by rw [h4_ll, h3_ll, h2_ll, h1_ll]) ?_ ?_
    · intro w l r hr
      rcases hr with hr | ⟨hr1, hr2⟩ | hr
      · rw [hP4 w l r (Or.inl (by omega)), hP3 w l r (Or.inl (by omega)), hP2 w l r (Or.inl (by omega)), hP1 w l r (Or.inl hr)]
      · rw [hP4 w l r (Or.inl (by omega)), hP3 w l r (Or.inr (by omega)), hP2 w l r (Or.inl (by omega)), hP1 w l r (Or.inr (by omega))]
      · rw [hP4 w l r (Or.inr hr), hP3 w l r (Or.inr (by omega)), hP2 w l r (Or.inr (by omega)), hP1 w l r (Or.inr (by omega))]
    · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, h13_4⟩
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inl (by omega))]; exact h00 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inl (by omega))]; exact h01 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inl (by omega)), hP2 w l _ (Or.inl (by omega))]; exact h02_1 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega))]; exact h03_3 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h10 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inr (by omega)), hP2 w l _ (Or.inl (by omega)), hP1 w l _ (Or.inr (by omega))]; exact h11 w l ele hele
      · intro w l ele hele; rw [hP4 w l _ (Or.inl (by omega)), hP3 w l _ (Or.inr (by omega))]; exact h12_2 w l ele hele
  have hBodyStep : ∀ (trLoadA trLoadB trStageA trStageB : TileReg)
      (iterBias stageComp stageLoad kComp kStage kLoad offCompA offCompB offLoadA offLoadB : Nat)
      (_hBaseL : tileRegBase trLoadA + 4 ≤ tileRegBase trLoadB)
      (hDisjL_0 : tileRegBase trLoadA + 4 ≤ 16 ∨ 112 ≤ tileRegBase trLoadA)
      (hDisjL_1 : tileRegBase trLoadB + 4 ≤ 16 ∨ 112 ≤ tileRegBase trLoadB)
      (hDisjS_0 : tileRegBase trStageA + 4 ≤ tileRegBase trLoadA ∨ tileRegBase trLoadB + 4 ≤ tileRegBase trStageA)
      (hDisjS_1 : tileRegBase trStageB + 4 ≤ tileRegBase trLoadA ∨ tileRegBase trLoadB + 4 ≤ tileRegBase trStageB)
      (hDisjS_lo : (tileRegBase trStageA + 4 ≤ 16 ∧ tileRegBase trStageB + 4 ≤ 16) ∨
                   (112 ≤ tileRegBase trStageA ∧ 112 ≤ tileRegBase trStageB))
      (hSC0 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageComp = offCompA)
      (hSC1 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageComp = offCompB)
      (hSL0 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageLoad = offLoadA)
      (hSL1 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageLoad = offLoadB)
      (hDisjLoad : offLoadA + 4096 ≤ offLoadB)
      (d1 : offCompA + 4096 ≤ offLoadA ∨ offLoadA + 4096 ≤ offCompA)
      (d2 : offCompA + 4096 ≤ offLoadB ∨ offLoadB + 4096 ≤ offCompA)
      (d3 : offCompB + 4096 ≤ offLoadA ∨ offLoadA + 4096 ≤ offCompB)
      (d4 : offCompB + 4096 ≤ offLoadB ∨ offLoadB + 4096 ≤ offCompB)
      (hkCompLe : kComp ≤ 2 * kh + 1) (hkLoadLe : kLoad ≤ 2 * kh + 1)
      (st0 : HWgMatrixState 8)
      (hHbm : st0.hbm = hbmInit) (hWgX : st0.wgX = wgX) (hWgY : st0.wgY = wgY)
      (hPtrs : st0.ptrs = ptrs) (hU32s : st0.u32s = u32s)
      (hKload : 2 * (st0.loopIters 0).toNat + iterBias = kLoad)
      (hLdsComp : LdsStageOk offCompA offCompB kComp st0.lds)
      (hGmemStage : GmemStageOk trStageA trStageB kStage st0)
      (hAcc0 : AccInv kComp st0)
      (P : HWgMatrixState 8 → Prop)
      (hCont : ∀ stF : HWgMatrixState 8,
        stF.hbm = hbmInit → stF.wgX = wgX → stF.wgY = wgY → stF.ptrs = ptrs → stF.u32s = u32s →
        stF.loopIters = st0.loopIters → stF.loopLims = st0.loopLims →
        LdsStageOk offLoadA offLoadB kStage stF.lds →
        GmemStageOk trLoadA trLoadB kLoad stF →
        AccInv (kComp + 1) stF →
        P stF),
      HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
        (mw128FastStageBody trLoadA trLoadB trStageA trStageB fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 iterBias stageComp stageLoad) st0 P := by
    intro trLoadA trLoadB trStageA trStageB iterBias stageComp stageLoad kComp kStage kLoad
      offCompA offCompB offLoadA offLoadB hBL hDL0 hDL1 hDS0 hDS1 hDSlo
      hSC0 hSC1 hSL0 hSL1 hDisjLoad d1 d2 d3 d4 hkCompLe hkLoadLe st0
      hHbm hWgX hWgY hPtrs hU32s hKload hLdsComp hGmemStage hAcc0 P hCont
    dsimp only [mw128FastStageBody]
    refine hLoadTilePairSeq trLoadA trLoadB 2 iterBias kLoad _ hBL hkLoadLe st0 hHbm hWgX hWgY hPtrs hU32s hKload P ?_
    intro stL hL_hb hL_ld hL_wx hL_wy hL_pt hL_u hL_li hL_ll hGmL hPresL
    have hAccL : AccInv kComp stL := by
      have hKeepAcc : ∀ r, 16 ≤ r → r < 80 → ∀ w l, stL.vregs w l r = st0.vregs w l r := by
        intro r hr1 hr2 w l
        apply hPresL w l r
        omega
      rcases hAcc0 with ⟨a0, a1, a2, a3, a4, a5, a6, a7⟩
      exact ⟨fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a3 w l ele hele,
             fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a4 w l ele hele,
             fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a5 w l ele hele,
             fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a6 w l ele hele,
             fun w l ele hele => by rw [hKeepAcc _ (by omega) (by omega)]; exact a7 w l ele hele⟩
    have hLdsL : LdsStageOk offCompA offCompB kComp stL.lds := by rw [hL_ld]; exact hLdsComp
    refine hComputePre stageComp kComp offCompA offCompB _ hSC0 hSC1 hkCompLe stL hLdsL hAccL P ?_
    intro stM hM_hb hM_ld hM_wx hM_wy hM_pt hM_u hM_li hM_ll hPresM
      m00 m01 m02 m03 m10 m11 m12 m13 mFA0 mFA1 mFB0 mFB1
    have hGmS_M : GmemStageOk trStageA trStageB kStage stM := by
      rcases hGmemStage with ⟨gA, gB⟩
      have hKeepS : ∀ w l r, (tileRegBase trStageA ≤ r ∧ r < tileRegBase trStageA + 4) ∨
          (tileRegBase trStageB ≤ r ∧ r < tileRegBase trStageB + 4) → stM.vregs w l r = st0.vregs w l r := by
        intro w l r hr
        have hMeq : stM.vregs w l r = stL.vregs w l r := hPresM w l r (by rcases hDSlo with ⟨_, _⟩ | ⟨_, _⟩ <;> rcases hr with ⟨_, _⟩ | ⟨_, _⟩ <;> omega)
        have hLeq : stL.vregs w l r = st0.vregs w l r := hPresL w l r (by rcases hr with ⟨_, _⟩ | ⟨_, _⟩ <;> rcases hDS0 with _ | _ <;> rcases hDS1 with _ | _ <;> omega)
        exact hMeq.trans hLeq
      constructor
      · intro w l d hd
        simp only [HWgMatrixState.readTile]; rw [hKeepS w l _ (Or.inl ⟨by omega, by omega⟩)]
        exact gA w l d hd
      · intro w l d hd
        simp only [HWgMatrixState.readTile]; rw [hKeepS w l _ (Or.inr ⟨by omega, by omega⟩)]
        exact gB w l d hd
    have hGmL_M : GmemStageOk trLoadA trLoadB kLoad stM := by
      rcases hGmL with ⟨gA, gB⟩
      constructor
      · intro w l d hd
        simp only [HWgMatrixState.readTile]; rw [hPresM w l _ (by rcases hDL0 with _ | _ <;> omega)]
        exact gA w l d hd
      · intro w l d hd
        simp only [HWgMatrixState.readTile]; rw [hPresM w l _ (by rcases hDL1 with _ | _ <;> omega)]
        exact gB w l d hd
    refine hStageLdsSeq stM trStageA trStageB stageLoad kStage offLoadA offLoadB _ hSL0 hSL1 hDisjLoad hGmS_M P ?_
    intro stS hS_hb hS_wx hS_wy hS_pt hS_u hS_li hS_ll hS_vr hLdsNext _
    refine hContract23Seq kComp offCompA offCompB _ stS stL.lds hkCompLe hLdsL
      (fun w l e he => by rw [hS_vr]; exact m00 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m01 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m02 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m03 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m10 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m11 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m12 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m13 w l e he)
      (fun w l d hd => by rw [hS_vr, mFA0 w l d hd, hL_ld])
      (fun w l d hd => by rw [hS_vr, mFA1 w l d hd, hL_ld])
      (fun w l d hd => by rw [hS_vr, mFB0 w l d hd, hL_ld])
      (fun w l d hd => by rw [hS_vr, mFB1 w l d hd, hL_ld]) P ?_
    intro stW hW_hb hW_ld hW_wx hW_wy hW_pt hW_u hW_li hW_ll hW_pres hAccW
    refine HWgMatrixExecWP.syncThreads stW (hCont stW
      (by rw [hW_hb, hS_hb, hM_hb, hL_hb])
      (by rw [hW_wx, hS_wx, hM_wx, hL_wx])
      (by rw [hW_wy, hS_wy, hM_wy, hL_wy])
      (by rw [hW_pt, hS_pt, hM_pt, hL_pt])
      (by rw [hW_u, hS_u, hM_u, hL_u])
      (by rw [hW_li, hS_li, hM_li, hL_li])
      (by rw [hW_ll, hS_ll, hM_ll, hL_ll])
      (by rw [hW_ld]; exact hLdsNext)
      ⟨fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hW_pres w l _ (by rcases hDL0 with _ | _ <;> omega), hS_vr]; exact hGmL_M.1 w l d hd,
       fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hW_pres w l _ (by rcases hDL1 with _ | _ <;> omega), hS_vr]; exact hGmL_M.2 w l d hd⟩
      hAccW)
  let PostLoop (stE : HWgMatrixState 8) : Prop :=
    stE.hbm = hbmInit ∧ stE.wgX = wgX ∧ stE.wgY = wgY ∧
    stE.ptrs = ptrs ∧ stE.u32s = u32s ∧ AccInv (2 * kh + 2) stE
  suffices hMainWP : HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 multiWaveWmmaGemm128FastRdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims multiWaveWmmaGemm128FastRdna3HK.u32Params u32s
          multiWaveWmmaGemm128FastRdna3HK.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 } Q by
    obtain ⟨stF, hExec, _, hHbmEq, _, _, hQF⟩ :=
      lowerHKernel_wgMatrix_refines_bvWgExec_wp multiWaveWmmaGemm128FastRdna3HK multiWaveWmmaGemm128FastRdna3Verified
        rfl multiWaveWmmaGemm128FastRdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hMainWP
    exact ⟨stF, hExec, hHbmEq ▸ hQF.1, fun a ha => hHbmEq ▸ hQF.2 a ha⟩
  dsimp only [multiWaveWmmaGemm128FastRdna3HK]
  refine HWgMatrixExecWP.parGrid ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc00 _ rfl) ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc01 _ rfl) ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc02 _ rfl) ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc03 _ rfl) ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc10 _ rfl) ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc11 _ rfl) ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc12 _ rfl) ?_
  refine wg_fast_seq_let (HWgMatrixExecWP.tileZero acc13 _ rfl) ?_
  have hZ_acc : AccInv 0
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims ["K", "N", "KH"] u32s
          multiWaveWmmaGemm128FastRdna3HK.body (fun _ => 0#32),
        vregs := fun w =>
          hWriteSpan (hWriteSpan (hWriteSpan (hWriteSpan
          (hWriteSpan (hWriteSpan (hWriteSpan (hWriteSpan (fun _ _ => 0#32)
            (tileRegBase acc00) 8 (fun _ _ => 0#32))
            (tileRegBase acc01) 8 (fun _ _ => 0#32))
            (tileRegBase acc02) 8 (fun _ _ => 0#32))
            (tileRegBase acc03) 8 (fun _ _ => 0#32))
            (tileRegBase acc10) 8 (fun _ _ => 0#32))
            (tileRegBase acc11) 8 (fun _ _ => 0#32))
            (tileRegBase acc12) 8 (fun _ _ => 0#32))
            (tileRegBase acc13) 8 (fun _ _ => 0#32) } := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    all_goals
      intro w l ele hele
      dsimp only
      have h0eq : ∀ r c, (0#32 : BitVec 32) = natToF32Bits (mwFastDotSum Amat BmatT 0 r c) := fun r c => by
        simp only [mwFastDotSum, List.range_zero, List.foldl_nil]; decide
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      rw [hWriteSpan_in _ l (by omega)]
      exact h0eq _ _
  refine HWgMatrixExecWP.seq PostLoop Q
    (HWgMatrixExecWP.pipelinedLoop Inv Mid kh ?_ ?_ hkhLt ?_ ?_ ?_ ?_ ?_ ?_) ?_
  · rfl
  · simp [collectPipelinedLoopLims, evalPipelinedLoopLim, findParamIdx?, kh]
  · -- Prolog: load gmemA0/B0 (k=0), load gmemA1/B1 (k=1), stage gmemA0/B0 -> stage 0, syncThreads
    refine hLoadTilePairSeq gmemA0 gmemB0 0 0 0 _ (by omega) (by omega) _ rfl rfl rfl rfl rfl (by simp) (Inv 0) ?_
    intro stL0 hL0_hb _ hL0_wx hL0_wy hL0_pt hL0_u hL0_li _ hGm0 hPres0
    refine hLoadTilePairSeq gmemA1 gmemB1 0 1 1 _ (by omega) (by omega) stL0 hL0_hb hL0_wx hL0_wy hL0_pt hL0_u (by simp) (Inv 0) ?_
    intro stL1 hL1_hb _ hL1_wx hL1_wy hL1_pt hL1_u hL1_li _ hGm1 hPres1
    have hGm0_1 : GmemStageOk gmemA0 gmemB0 0 stL1 :=
      ⟨fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hPres1 w l _ (Or.inl (by omega))]; exact hGm0.1 w l d hd,
       fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hPres1 w l _ (Or.inl (by omega))]; exact hGm0.2 w l d hd⟩
    refine hStageLdsSeq stL1 gmemA0 gmemB0 0 0 0 8192 _ hSmem0_0 hSmem1_0 (by omega) hGm0_1 (Inv 0) ?_
    intro stS hS_hb hS_wx hS_wy hS_pt hS_u hS_li _ hS_vr hLdsS _
    refine HWgMatrixExecWP.syncThreads stS ?_
    refine ⟨hS_hb.trans hL1_hb, hS_wx.trans hL1_wx, hS_wy.trans hL1_wy, hS_pt.trans hL1_pt, hS_u.trans hL1_u,
      congrFun (hS_li.trans (hL1_li.trans hL0_li)) 0, hLdsS,
      ⟨fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hS_vr]; exact hGm1.1 w l d hd,
       fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hS_vr]; exact hGm1.2 w l d hd⟩, ?_⟩
    rcases hZ_acc with ⟨a0, a1, a2, a3, a4, a5, a6, a7⟩
    exact ⟨fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a0 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a1 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a2 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a3 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a4 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a5 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a6 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres1 w l _ (Or.inl (by omega)), hPres0 w l _ (Or.inr (by omega))]; exact a7 w l ele hele⟩
  · intro i _ stI hInvI
    exact hInvI.2.2.2.2.2.1
  · -- s0: Inv i → Mid i
    intro i hi stI ⟨hI_hb, hI_wx, hI_wy, hI_pt, hI_u, hI_li, hI_lds, hI_gm, hI_acc⟩
    refine hBodyStep gmemA0 gmemB0 gmemA1 gmemB1 2 0 1 (2 * i) (2 * i + 1) (2 * i + 2) 0 8192 4096 12288
      (by omega) (Or.inl (by omega)) (Or.inl (by omega)) (Or.inr (by omega)) (Or.inr (by omega)) (Or.inr (by omega))
      hSmem0_0 hSmem1_0 hSmem0_1 hSmem1_1 (by omega)
      (Or.inl (by omega)) (Or.inl (by omega)) (Or.inr (by omega)) (Or.inl (by omega))
      (by omega) (by omega) stI hI_hb hI_wx hI_wy hI_pt hI_u
      (by rw [hI_li, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (lt_trans hi hkhLt)])
      hI_lds hI_gm hI_acc (Mid i) ?_
    intro stF h1 h2 h3 h4 h5 h6 _ hLdsF hGmF hAccF
    exact ⟨h1, h2, h3, h4, h5, congrFun h6 0 |>.trans hI_li, hLdsF, hGmF, hAccF⟩
  · -- s1: Mid i → Inv (i + 1)
    intro i hi stM ⟨hM_hb, hM_wx, hM_wy, hM_pt, hM_u, hM_li, hM_lds, hM_gm, hM_acc⟩
    refine hBodyStep gmemA1 gmemB1 gmemA0 gmemB0 3 1 0 (2 * i + 1) (2 * i + 2) (2 * i + 3) 4096 12288 0 8192
      (by omega) (Or.inr (by omega)) (Or.inr (by omega)) (Or.inl (by omega)) (Or.inl (by omega)) (Or.inl (by omega))
      hSmem0_1 hSmem1_1 hSmem0_0 hSmem1_0 (by omega)
      (Or.inr (by omega)) (Or.inl (by omega)) (Or.inr (by omega)) (Or.inr (by omega))
      (by omega) (by omega) stM hM_hb hM_wx hM_wy hM_pt hM_u
      (by rw [hM_li, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (lt_trans hi hkhLt)])
      hM_lds hM_gm hM_acc _ ?_
    intro stF h1 h2 h3 h4 h5 h6 _ hLdsF hGmF hAccF
    have hGmF' : GmemStageOk gmemA1 gmemB1 (2 * (i + 1) + 1) stF := by
      simpa [show 2 * (i + 1) + 1 = 2 * i + 3 by omega] using hGmF
    refine ⟨h1, h2, h3, h4, h5, ?_,
      by simpa [show 2 * (i + 1) = 2 * i + 2 by omega] using hLdsF,
      ⟨fun w l d hd => hGmF'.1 w l d hd, fun w l d hd => hGmF'.2 w l d hd⟩,
      by simpa [show 2 * (i + 1) = 2 * i + 2 by omega] using hAccF⟩
    simp only [bvSetIdx, Nat.zero_mod, congrFun h6 0, hM_li]
    apply BitVec.eq_of_toNat_eq
    simp [BitVec.toNat_add, BitVec.toNat_ofNat]
  · intro stN hInvN
    exact hInvN.2.2.2.2.2.1
  · -- Epilog: compute k = 2*kh from stage 0, stage gmemA1/B1 (k=2*kh+1) -> stage 1, syncThreads, compute k = 2*kh+1
    intro stE ⟨hE_hb, hE_wx, hE_wy, hE_pt, hE_u, _, hE_lds, hE_gm, hE_acc⟩
    refine hComputePre 0 (2 * kh) 0 8192 _ hSmem0_0 hSmem1_0 (by omega) stE hE_lds hE_acc PostLoop ?_
    intro stM hM_hb hM_ld hM_wx hM_wy hM_pt hM_u _ _ hPresM
      m00 m01 m02 m03 m10 m11 m12 m13 mFA0 mFA1 mFB0 mFB1
    have hGmE_M : GmemStageOk gmemA1 gmemB1 (2 * kh + 1) stM :=
      ⟨fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hPresM w l _ (Or.inr (by omega))]; exact hE_gm.1 w l d hd,
       fun w l d hd => by simp only [HWgMatrixState.readTile]; rw [hPresM w l _ (Or.inr (by omega))]; exact hE_gm.2 w l d hd⟩
    refine hStageLdsSeq stM gmemA1 gmemB1 1 (2 * kh + 1) 4096 12288 _ hSmem0_1 hSmem1_1 (by omega) hGmE_M PostLoop ?_
    intro stS hS_hb hS_wx hS_wy hS_pt hS_u _ _ hS_vr hLds1 _
    refine hContract23Seq (2 * kh) 0 8192 _ stS stE.lds (by omega) hE_lds
      (fun w l e he => by rw [hS_vr]; exact m00 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m01 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m02 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m03 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m10 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m11 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m12 w l e he)
      (fun w l e he => by rw [hS_vr]; exact m13 w l e he)
      (fun w l d hd => by rw [hS_vr]; exact mFA0 w l d hd)
      (fun w l d hd => by rw [hS_vr]; exact mFA1 w l d hd)
      (fun w l d hd => by rw [hS_vr]; exact mFB0 w l d hd)
      (fun w l d hd => by rw [hS_vr]; exact mFB1 w l d hd) PostLoop ?_
    intro stW hW_hb hW_ld hW_wx hW_wy hW_pt hW_u _ _ _ hAccW
    refine HWgMatrixExecWP.seq (· = _) PostLoop (HWgMatrixExecWP.syncThreads stW rfl) ?_
    intro _ hEqW; rw [hEqW]
    dsimp only [mw128FastComputeStage]
    have hLds1_W : LdsStageOk 4096 12288 (2 * kh + 1) stW.lds := by rw [hW_ld]; exact hLds1
    refine hComputePre 1 (2 * kh + 1) 4096 12288 _ hSmem0_1 hSmem1_1 (le_refl _) stW hLds1_W hAccW PostLoop ?_
    intro stM2 hM2_hb hM2_ld hM2_wx hM2_wy hM2_pt hM2_u _ _ _
      n00 n01 n02 n03 n10 n11 n12 n13 nFA0 nFA1 nFB0 nFB1
    refine HWgMatrixExecWP.mono
      (hContract23 (2 * kh + 1) 4096 12288 stM2 stW.lds (le_refl _) hLds1_W
        n00 n01 n02 n03 n10 n11 n12 n13
        (fun w l d hd => by simpa [hM2_ld] using nFA0 w l d hd)
        (fun w l d hd => by simpa [hM2_ld] using nFA1 w l d hd)
        (fun w l d hd => by simpa [hM2_ld] using nFB0 w l d hd)
        (fun w l d hd => by simpa [hM2_ld] using nFB1 w l d hd)) ?_
    intro stF ⟨hF_hb, _, hF_wx, hF_wy, hF_pt, hF_u, _, _, _, hAccF⟩
    exact ⟨hF_hb.trans (hM2_hb.trans (hW_hb.trans (hS_hb.trans (hM_hb.trans hE_hb)))),
      hF_wx.trans (hM2_wx.trans (hW_wx.trans (hS_wx.trans (hM_wx.trans hE_wx)))),
      hF_wy.trans (hM2_wy.trans (hW_wy.trans (hS_wy.trans (hM_wy.trans hE_wy)))),
      hF_pt.trans (hM2_pt.trans (hW_pt.trans (hS_pt.trans (hM_pt.trans hE_pt)))),
      hF_u.trans (hM2_u.trans (hW_u.trans (hS_u.trans (hM_u.trans hE_u)))),
      hAccF⟩
  · -- Store epilogue: 8 disjoint 16×16 sub-tiles (2×4 per wave)
    intro stE ⟨hE_hb, hE_wx, hE_wy, hE_pt, hE_u, hE_acc⟩
    have hWGrow : ∀ (sr sc : Nat) (w : Fin 8), sr < 2 → sc < 4 →
        waveGridRow w.val (mw128FastLayoutC sr sc) = 2 * (w.val / 2) + sr ∧
        waveGridCol w.val (mw128FastLayoutC sr sc) = 4 * (w.val % 2) + sc := by
      intro sr sc w _ _; simp [waveGridRow, waveGridCol, mw128FastLayoutC]
    have hCB_C : ∀ (sr sc : Nat), sr < 2 → sc < 4 →
        ∀ w : Fin 8, 16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + 16 ≤ N := by
      intro sr sc hsr hsc w
      have := (hWGrow sr sc w hsr hsc).2; have := w.isLt; omega
    have hBD_C : ∀ (sr sc : Nat), sr < 2 → sc < 4 →
        ∀ w : Fin 8, 4 * ((16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + 16) * N +
                          (16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + 16)) < 2 ^ 32 := by
      intro sr sc hsr hsc w
      have hr := (hWGrow sr sc w hsr hsc).1; have hc := (hWGrow sr sc w hsr hsc).2; have := w.isLt
      have hmul := Nat.mul_le_mul_right N
        (show 16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + 16 ≤ 128 * wgY + 128 by omega)
      omega
    let WrittenUpTo (k R C : Nat) : Prop :=
      ∃ sr < 2, ∃ sc < 4, 4 * sr + sc < k ∧
        ∃ w : Fin 8, ∃ r < 16, ∃ c < 16,
          R = 16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + r ∧
          C = 16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + c
    let StoreInv (k : Nat) (st' : HWgMatrixState 8) : Prop :=
      st'.wgX = wgX ∧ st'.wgY = wgY ∧ st'.ptrs 2 = ptrs 2 ∧ st'.u32s 1 = stE.u32s 1 ∧
      st'.vregs = stE.vregs ∧
      (∀ R C, WrittenUpTo k R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C))) = natToF32Bits (mwFastDotSum Amat BmatT (2 * kh + 2) R C)) ∧
      (∀ a : BitVec 64, (∀ R C, WrittenUpTo k R C → ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) → st'.hbm a = hbmInit a)
    have hDisjSub : ∀ sr1 sc1 sr2 sc2, sr1 < 2 → sc1 < 4 → sr2 < 2 → sc2 < 4 →
        (sr1 ≠ sr2 ∨ sc1 ≠ sc2) →
        ∀ w1 : Fin 8, ∀ r1 c1, r1 < 16 → c1 < 16 →
        ∀ w2 : Fin 8, ∀ r2 c2, r2 < 16 → c2 < 16 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((16 * (8 * wgY + waveGridRow w2.val (mw128FastLayoutC sr2 sc2)) + r2) * N +
            (16 * (8 * wgX + waveGridCol w2.val (mw128FastLayoutC sr2 sc2)) + c2))) ≠
          ptrs 2 + BitVec.ofNat 64 (4 * ((16 * (8 * wgY + waveGridRow w1.val (mw128FastLayoutC sr1 sc1)) + r1) * N +
            (16 * (8 * wgX + waveGridCol w1.val (mw128FastLayoutC sr1 sc1)) + c1))) := by
      intro sr1 sc1 sr2 sc2 hsr1 hsc1 hsr2 hsc2 hne w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2
      have hCol1 : 16 * (8 * wgX + waveGridCol w1.val (mw128FastLayoutC sr1 sc1)) + c1 < N := by
        have := hCB_C sr1 sc1 hsr1 hsc1 w1; omega
      have hBnd1 : 4 * ((16 * (8 * wgY + waveGridRow w1.val (mw128FastLayoutC sr1 sc1)) + r1) * N +
          (16 * (8 * wgX + waveGridCol w1.val (mw128FastLayoutC sr1 sc1)) + c1)) < 2 ^ 32 := by
        have := hBD_C sr1 sc1 hsr1 hsc1 w1
        have := Nat.mul_le_mul_right N
          (show 16 * (8 * wgY + waveGridRow w1.val (mw128FastLayoutC sr1 sc1)) + r1 ≤
                16 * (8 * wgY + waveGridRow w1.val (mw128FastLayoutC sr1 sc1)) + 16 by omega)
        omega
      exact mw_fast_subtile_disj_addr (ptrs 2) wgX wgY N (mw128FastLayoutC sr2 sc2) (mw128FastLayoutC sr1 sc1)
        (by simp [mw128FastLayoutC]) (by simp [mw128FastLayoutC])
        (by simp only [mw128FastLayoutC]; exact hne.imp Ne.symm Ne.symm) rfl rfl
        (by simp [mw128FastLayoutC]; omega) (by simp [mw128FastLayoutC]; omega)
        (by simp [mw128FastLayoutC]; omega) (by simp [mw128FastLayoutC]; omega)
        (hCB_C sr2 sc2 hsr2 hsc2) (hBD_C sr2 sc2 hsr2 hsc2) w1 hr1 hc1 hCol1 hBnd1 w2 r2 c2 hr2 hc2
    have hStoreStepSeq : ∀ (sr sc : Nat) (acc : TileReg) (rest : HStmt) (st : HWgMatrixState 8),
        sr < 2 → sc < 4 → StoreInv (4 * sr + sc) st → AccTileOk acc sr sc (2 * kh + 2) stE →
        (∀ st' : HWgMatrixState 8, StoreInv (4 * sr + sc + 1) st' →
          HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8 rest st' Q) →
        HWgMatrixExecWP multiWaveWmmaGemm128FastRdna3HK 8
          (.seq (.storeMatrixTile acc 2 1 32 32 .b32 (mw128FastLayoutC sr sc)) rest) st Q := by
      intro sr sc acc rest st hsr hsc ⟨hwx, hwy, hpt, hu, hvr, hpr, hfr⟩ hAcc hCont
      refine HWgMatrixExecWP.seq (StoreInv (4 * sr + sc + 1)) Q
        (mw_fast_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 2) Amat BmatT
          st acc (by rw [hu, hE_u]) hwx hwy hpt (mw128FastLayoutC sr sc)
          (by simp [mw128FastLayoutC]) (by simp [mw128FastLayoutC]) (by simp [mw128FastLayoutC])
          (fun w => by simp [mw128FastLayoutC]; have := w.isLt; omega)
          (fun w => by simp [mw128FastLayoutC]; have := w.isLt; omega)
          (hCB_C sr sc hsr hsc) (hBD_C sr sc hsr hsc)
          (fun w l ele hele => by
            simp only [HWgMatrixState.readTile, hvr, (hWGrow sr sc w hsr hsc).1, (hWGrow sr sc w hsr hsc).2]
            exact hAcc w l ele hele)
          (WrittenUpTo (4 * sr + sc)) hpr hfr
          (fun R C ⟨sr1, hsr1, sc1, hsc1, hlt1, w1, r1, hr1, c1, hc1, hR, hC⟩ _ _ w2 r2 c2 hr2 hc2 => by
            subst hR; subst hC
            have hne12 : sr1 ≠ sr ∨ sc1 ≠ sc := by omega
            exact hDisjSub sr1 sc1 sr sc hsr1 hsc1 hsr hsc hne12 w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2)
          (Q := StoreInv (4 * sr + sc + 1))
          (fun st' h1 h2 h3 h4 h5 hPrev hFr =>
            ⟨h1, h2, h3, h4.trans hu, h5.trans hvr,
             fun R C hW => by
               rcases hW with ⟨sr1, hsr1, sc1, hsc1, hlt1, w1, r1, hr1, c1, hc1, hR, hC⟩
               rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.mp hlt1) with hlt | heq
               · exact hPrev R C (Or.inl ⟨sr1, hsr1, sc1, hsc1, hlt, w1, r1, hr1, c1, hc1, hR, hC⟩)
               · have hEqIdx : sr1 = sr ∧ sc1 = sc := by omega
                 rcases hEqIdx with ⟨rfl, rfl⟩
                 exact hPrev R C (Or.inr ⟨w1, r1, c1, hr1, hc1, hR, hC⟩),
             fun a ha => hFr a (fun R C hW => by
               rcases hW with ⟨sr1, hsr1, sc1, hsc1, hlt1, w1, r1, hr1, c1, hc1, hR, hC⟩ |
                   ⟨w1, r1, c1, hr1, hc1, hR, hC⟩
               · exact ha R C ⟨sr1, hsr1, sc1, hsc1, by omega, w1, r1, hr1, c1, hc1, hR, hC⟩
               · exact ha R C ⟨sr, hsr, sc, hsc, by omega, w1, r1, hr1, c1, hc1, hR, hC⟩)⟩))
        hCont
    have hInv0 : StoreInv 0 stE :=
      ⟨hE_wx, hE_wy, by rw [hE_pt], rfl, rfl,
       fun _ _ ⟨_, _, _, _, hlt, _⟩ => False.elim (by omega),
       fun a _ => hE_hb ▸ rfl⟩
    refine hStoreStepSeq 0 0 acc00 _ stE (by decide) (by decide) hInv0 hE_acc.1 fun st1 hInv1 => ?_
    refine hStoreStepSeq 0 1 acc01 _ st1 (by decide) (by decide) hInv1 hE_acc.2.1 fun st2 hInv2 => ?_
    refine hStoreStepSeq 0 2 acc02 _ st2 (by decide) (by decide) hInv2 hE_acc.2.2.1 fun st3 hInv3 => ?_
    refine hStoreStepSeq 0 3 acc03 _ st3 (by decide) (by decide) hInv3 hE_acc.2.2.2.1 fun st4 hInv4 => ?_
    refine hStoreStepSeq 1 0 acc10 _ st4 (by decide) (by decide) hInv4 hE_acc.2.2.2.2.1 fun st5 hInv5 => ?_
    refine hStoreStepSeq 1 1 acc11 _ st5 (by decide) (by decide) hInv5 hE_acc.2.2.2.2.2.1 fun st6 hInv6 => ?_
    refine hStoreStepSeq 1 2 acc12 _ st6 (by decide) (by decide) hInv6 hE_acc.2.2.2.2.2.2.1 fun st7 ⟨hwx7, hwy7, hpt7, hu7, hvr7, hpr7, hfr7⟩ => ?_
    refine mw_fast_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 2) Amat BmatT
      st7 acc13 (by rw [hu7, hE_u]) hwx7 hwy7 hpt7 (mw128FastLayoutC 1 3)
      (by simp [mw128FastLayoutC]) (by simp [mw128FastLayoutC]) (by simp [mw128FastLayoutC])
      (fun w => by simp [mw128FastLayoutC]; have := w.isLt; omega)
      (fun w => by simp [mw128FastLayoutC]; have := w.isLt; omega)
      (hCB_C 1 3 (by decide) (by decide)) (hBD_C 1 3 (by decide) (by decide))
      (fun w l ele hele => by
        simp only [HWgMatrixState.readTile, hvr7, (hWGrow 1 3 w (by decide) (by decide)).1,
          (hWGrow 1 3 w (by decide) (by decide)).2]
        exact hE_acc.2.2.2.2.2.2.2 w l ele hele)
      (WrittenUpTo 7) hpr7 hfr7
      (fun R C ⟨sr1, hsr1, sc1, hsc1, hlt1, w1, r1, hr1, c1, hc1, hR, hC⟩ _ _ w2 r2 c2 hr2 hc2 => by
        subst hR; subst hC
        have hne12 : sr1 ≠ 1 ∨ sc1 ≠ 3 := by omega
        exact hDisjSub sr1 sc1 1 3 hsr1 hsc1 (by decide) (by decide) hne12 w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2)
      (Q := Q)
      (fun stF _ _ _ _ _ hAll hAllFr => by
        refine ⟨fun r c hr hc => ?_, fun a ha => ?_⟩
        · have hCn : 128 * wgX + c < N := by omega
          have hBnd : 4 * ((128 * wgY + r) * N + (128 * wgX + c)) < 2 ^ 32 := by
            have := Nat.mul_le_mul_right N (show 128 * wgY + r ≤ 128 * wgY + 128 by omega)
            omega
          rw [← mwFastDotSum_eq_sum]
          refine hAll (128 * wgY + r) (128 * wgX + c) ?_ hCn hBnd
          let wRow := r / 32
          let wCol := c / 64
          let w : Fin 8 := ⟨2 * wRow + wCol, by omega⟩
          have hwDiv : w.val / 2 = wRow := by simp [w]; omega
          have hwMod : w.val % 2 = wCol := by simp [w]; omega
          let sr := (r / 16) % 2
          let sc := (c / 16) % 4
          have hsr2 : sr < 2 := Nat.mod_lt _ (by omega)
          have hsc4 : sc < 4 := Nat.mod_lt _ (by omega)
          have hr16 : r % 16 < 16 := Nat.mod_lt r (by omega)
          have hc16 : c % 16 < 16 := Nat.mod_lt c (by omega)
          have hR_eq : 128 * wgY + r = 16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + r % 16 := by
            rw [(hWGrow sr sc w hsr2 hsc4).1, hwDiv]; omega
          have hC_eq : 128 * wgX + c = 16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + c % 16 := by
            rw [(hWGrow sr sc w hsr2 hsc4).2, hwMod]; omega
          by_cases hlast : sr = 1 ∧ sc = 3
          · right; rcases hlast with ⟨hsr1, hsc3⟩
            exact ⟨w, r % 16, c % 16, hr16, hc16,
              by simpa [hsr1, hsc3] using hR_eq,
              by simpa [hsr1, hsc3] using hC_eq⟩
          · left; exact ⟨sr, hsr2, sc, hsc4, by omega, w, r % 16, hr16, c % 16, hc16, hR_eq, hC_eq⟩
        · refine hAllFr a (fun R C hW => ?_)
          have hFromSub : ∀ sr sc, sr < 2 → sc < 4 → ∀ w : Fin 8, ∀ r c, r < 16 → c < 16 →
              R = 16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + r →
              C = 16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + c →
              ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a := by
            intro sr sc hsr hsc w r c hr hc hR hC
            have := (hWGrow sr sc w hsr hsc).1
            have := (hWGrow sr sc w hsr hsc).2
            have := w.isLt
            subst hR; subst hC
            simpa [show 16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + r =
                128 * wgY + (16 * (2 * (w.val / 2) + sr) + r) by omega,
              show 16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + c =
                128 * wgX + (16 * (4 * (w.val % 2) + sc) + c) by omega] using
              ha (16 * (2 * (w.val / 2) + sr) + r) (16 * (4 * (w.val % 2) + sc) + c) (by omega) (by omega)
          rcases hW with ⟨sr, hsr, sc, hsc, _, w, r, hr, c, hc, hR, hC⟩ | ⟨w, r, c, hr, hc, hR, hC⟩
          · exact hFromSub sr sc hsr hsc w r c hr hc hR hC
          · exact hFromSub 1 3 (by decide) (by decide) w r c hr hc hR hC)

end OpLean.High
