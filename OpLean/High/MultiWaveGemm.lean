/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmDefs

/-!
# Multi-Wave High-Throughput Double-Buffered RDNA3 WMMA GEMM Proofs (`OpLean.High.MultiWaveGemm`)

Bit-exact schedule-universal (`BvWgExec`) HBM refinement theorems for the cooperative multi-wave
double-buffered RDNA3 BF16→FP32 WMMA GEMM kernels:

1. **`multiWaveWmmaGemm64Rdna3_wg_refines_hbm`** (`64×64×16`, 4 waves = 128 threads).
2. **`multiWaveWmmaGemm128Rdna3_wg_refines_hbm`** (`128×128×16`, 8 waves = 256 threads).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Multi-Wave Bit-Exact Refinement Helpers (Shared by 64×64 & 128×128)
-- ===========================================================================

private def mwTileDotSum (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) : Nat :=
  (List.range m).foldl
    (fun s t => s + (List.finRange 16).foldl
      (fun s' k => s' + Amat r (16 * t + k.val) * BmatT c (16 * t + k.val)) 0)
    0

omit [OpLean.Lang.HwFp] in
private lemma mwTileDotSum_succ (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) :
    mwTileDotSum Amat BmatT (m + 1) r c =
      mwTileDotSum Amat BmatT m r c +
        (List.finRange 16).foldl
          (fun s' k => s' + Amat r (16 * m + k.val) * BmatT c (16 * m + k.val)) 0 := by
  simp [mwTileDotSum, List.range_succ]

omit [OpLean.Lang.HwFp] in
private lemma mwTileDotSum_le_mono (Amat BmatT : Nat → Nat → Nat) (m n r c : Nat)
    (hmn : m ≤ n) :
    mwTileDotSum Amat BmatT m r c ≤ mwTileDotSum Amat BmatT n r c := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hmn
  induction d with
  | zero => simp
  | succ d ih =>
      rw [← Nat.add_assoc, mwTileDotSum_succ]
      exact Nat.le_trans (ih (by omega)) (Nat.le_add_right _ _)

omit [OpLean.Lang.HwFp] in
private lemma mwRange_foldl_add_split (f : Nat → Nat) (a b : Nat) :
    (List.range (a + b)).foldl (fun s k => s + f k) 0 =
      (List.range a).foldl (fun s k => s + f k) 0 +
      (List.range b).foldl (fun s k => s + f (a + k)) 0 := by
  induction b with
  | zero => simp
  | succ b ih =>
      rw [← Nat.add_assoc, List.range_succ, List.foldl_concat, List.range_succ, List.foldl_concat, ih]
      omega

omit [OpLean.Lang.HwFp] in
private lemma mwRange_foldl_eq_sum_fin (f : Nat → Nat) (n : Nat) :
    (List.range n).foldl (fun s k => s + f k) 0 = ∑ k : Fin n, f k.val := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [List.range_succ, List.foldl_concat, ih, Fin.sum_univ_castSucc]
      rfl

omit [OpLean.Lang.HwFp] in
private lemma mwFinRange16_foldl_eq_range (f : Nat → Nat) :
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
private lemma mwTileDotSum_eq_sum (Amat BmatT : Nat → Nat → Nat) (m r c : Nat) :
    mwTileDotSum Amat BmatT m r c =
      ∑ k : Fin (16 * m), Amat r k.val * BmatT c k.val := by
  rw [← mwRange_foldl_eq_sum_fin (fun k => Amat r k * BmatT c k) (16 * m)]
  induction m with
  | zero => simp [mwTileDotSum]
  | succ m ih =>
      rw [mwTileDotSum_succ, ih, show 16 * (m + 1) = 16 * m + 16 by omega,
        mwRange_foldl_add_split _ (16 * m) 16,
        mwFinRange16_foldl_eq_range (fun k => Amat r (16 * m + k) * BmatT c (16 * m + k))]

omit [OpLean.Lang.HwFp] in
private lemma loadFromSmem_wg_extractBf16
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

omit [OpLean.Lang.HwFp] in
private lemma fragOffLt512 (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) :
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
private lemma stagePair_lds_A {NW : Nat} (lds0 : Nat → BitVec 32)
    (offA offB : Nat) (hDisj : offA + 512 * NW ≤ offB ∨ offB + 512 * NW ≤ offA)
    (valsA valsB : Fin NW → Fin 32 → Nat → BitVec 32)
    (w : Fin NW) (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) :
    stageToSmemWgLds NW (stageToSmemWgLds NW lds0 offA valsA) offB valsB
      (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
      valsA w ⟨2 * (l.val % 16) + hb % 2, by omega⟩ d := by
  have hwLt := w.isLt
  have hfLt := fragOffLt512 hb l hd
  rw [stageToSmemWgLds_outside NW _ offB valsB (by
        rcases hDisj with h | h
        · left; omega
        · right; omega),
      stageToSmemWgLds_read_frag NW lds0 offA valsA w hb l hd]

private lemma wg_seq_let {hk : HKernel} {NW : Nat} {s₁ s₂ : HStmt}
    {st st₁ : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop} :
    HWgMatrixExecWP hk NW s₁ st (· = st₁) →
    HWgMatrixExecWP hk NW s₂ st₁ Q →
    HWgMatrixExecWP hk NW (.seq s₁ s₂) st Q :=
  fun h1 h2 => HWgMatrixExecWP.seq (· = st₁) Q h1 (fun _ h => h ▸ h2)

private lemma stageToSmem_wg_loadPair {NW : Nat} {hk : HKernel}
    (offA offB : Nat) (st : HWgMatrixState NW)
    (trA trB : TileReg) (stageIdx : Nat)
    (hSmem0 : (lookupSmemTile hk.smemTiles 0).stageOffset stageIdx = offA)
    (hSmem1 : (lookupSmemTile hk.smemTiles 1).stageOffset stageIdx = offB)
    {Q : HWgMatrixState NW → Prop}
    (hQ : Q { st with
      lds := stageToSmemWgLds NW
        (stageToSmemWgLds NW st.lds offA (fun w l d => st.readTile w trA l d))
        offB (fun w l d => st.readTile w trB l d) }) :
    HWgMatrixExecWP hk NW
      (.seq (.stageToSmem 0 trA stageIdx .b128) (.stageToSmem 1 trB stageIdx .b128)) st Q := by
  refine wg_seq_let (HWgMatrixExecWP.stageToSmem 0 trA stageIdx .b128 st rfl) ?_
  refine HWgMatrixExecWP.stageToSmem 1 trB stageIdx .b128 _ ?_
  dsimp only [HWgMatrixState.readTile] at *
  simpa [hSmem0, hSmem1, HWgMatrixState.readTile] using hQ

omit [OpLean.Lang.HwFp] in
private lemma mw_bv64_add_ofNat_inj {base : BitVec 64} {a b : Nat}
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (h : base + BitVec.ofNat 64 a = base + BitVec.ofNat 64 b) : a = b := by
  have hsub : BitVec.ofNat 64 a = BitVec.ofNat 64 b := by
    have h0 := congrArg (· - base) h
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using h0
  have hto := congrArg BitVec.toNat hsub
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hto
  exact hto

omit [OpLean.Lang.HwFp] in
private lemma mw_mul_add_eq_inj {a b c d n : Nat} (hb : b < n) (hd : d < n)
    (h : a * n + b = c * n + d) : a = c ∧ b = d := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  have h' : n * a + b = n * c + d := by rw [Nat.mul_comm n a, Nat.mul_comm n c]; exact h
  have hq : a = c := by
    have hdiv := congrArg (· / n) h'
    rwa [Nat.mul_add_div hn, Nat.div_eq_of_lt hb, Nat.add_zero,
         Nat.mul_add_div hn, Nat.div_eq_of_lt hd, Nat.add_zero] at hdiv
  exact ⟨hq, by subst hq; omega⟩

omit [OpLean.Lang.HwFp] in
private lemma matStoreWgHbm_add_outside {NW : Nat} (hbm0 : BitVec 64 → BitVec 32)
    (ptr : BitVec 64) (wgX wgY N : Nat) (lay lay0 : MatrixTileSpec)
    (accVals : Fin NW → Fin 32 → Nat → BitVec 32)
    (hSubNe : lay.subTileRow ≠ lay0.subTileRow ∨ lay.subTileCol ≠ lay0.subTileCol)
    (hRowsEq : lay.waveRowsPerWave = lay0.waveRowsPerWave)
    (hColsEq : lay.waveColsPerWave = lay0.waveColsPerWave)
    (hSubRowLt : lay.subTileRow < lay.waveRowsPerWave)
    (hSubRow0Lt : lay0.subTileRow < lay0.waveRowsPerWave)
    (hSubColLt : lay.subTileCol < lay.waveColsPerWave)
    (hSubCol0Lt : lay0.subTileCol < lay0.waveColsPerWave)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (w0 : Fin NW) {r0 c0 : Nat} (hr0 : r0 < 16) (hc0 : c0 < 16)
    (hBound0 : 4 * ((16 * (NW * wgY + waveGridRow w0.val lay0) + r0) * N +
                    (16 * (NW * wgX + waveGridCol w0.val lay0) + c0)) < 2 ^ 32)
    (hc0LtN : 16 * (NW * wgX + waveGridCol w0.val lay0) + c0 < N) :
    matStoreWgHbm NW hbm0 ptr wgX wgY N lay accVals
      (ptr + BitVec.ofNat 64
        (4 * ((16 * (NW * wgY + waveGridRow w0.val lay0) + r0) * N +
              (16 * (NW * wgX + waveGridCol w0.val lay0) + c0)))) =
      hbm0 (ptr + BitVec.ofNat 64
        (4 * ((16 * (NW * wgY + waveGridRow w0.val lay0) + r0) * N +
              (16 * (NW * wgX + waveGridCol w0.val lay0) + c0)))) := by
  refine matStoreWgHbm_outside NW hbm0 ptr wgX wgY N lay accVals _ ?_
  intro w r c hr hc heq
  have hBoundW := hBound w
  have hColW := hColBound w
  have hLt32 : 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * N +
      (16 * (NW * wgX + waveGridCol w.val lay) + c)) < 2 ^ 32 := by
    have := Nat.mul_le_mul_right N
      (show 16 * (NW * wgY + waveGridRow w.val lay) + r ≤ 16 * (NW * wgY + waveGridRow w.val lay) + 16 by omega)
    omega
  have hNatEq := mw_bv64_add_ofNat_inj
    (lt_trans hLt32 (by decide : 2 ^ 32 < 2 ^ 64))
    (lt_trans hBound0 (by decide : 2 ^ 32 < 2 ^ 64)) heq
  have hRowCol := mw_mul_add_eq_inj (by omega : 16 * (NW * wgX + waveGridCol w.val lay) + c < N) hc0LtN
    (Nat.mul_left_cancel (by decide : 0 < 4) hNatEq)
  have hGrEq : waveGridRow w.val lay = waveGridRow w0.val lay0 := by have := hRowCol.1; omega
  have hGcEq : waveGridCol w.val lay = waveGridCol w0.val lay0 := by have := hRowCol.2; omega
  simp only [waveGridRow, waveGridCol, hRowsEq, hColsEq] at hGrEq hGcEq
  have hmR := congrArg (· % lay0.waveRowsPerWave) hGrEq
  have hmC := congrArg (· % lay0.waveColsPerWave) hGcEq
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (hRowsEq ▸ hSubRowLt),
      Nat.mul_add_mod, Nat.mod_eq_of_lt hSubRow0Lt] at hmR
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (hColsEq ▸ hSubColLt),
      Nat.mul_add_mod, Nat.mod_eq_of_lt hSubCol0Lt] at hmC
  rcases hSubNe with hrNe | hcNe
  · exact hrNe hmR
  · exact hcNe hmC

omit [OpLean.Lang.HwFp] in
private lemma mw_subtile_disj_addr {NW : Nat} (ptrC : BitVec 64) (wgX wgY N : Nat)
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
    ∀ w : Fin NW, ∀ r c : Nat, r < 16 → c < 16 →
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
  have hNatEq := mw_bv64_add_ofNat_inj
    (lt_trans hLt32 (by decide : 2 ^ 32 < 2 ^ 64))
    (lt_trans hBound0 (by decide : 2 ^ 32 < 2 ^ 64)) heq
  have hRowCol := mw_mul_add_eq_inj (by omega : 16 * (NW * wgX + waveGridCol w.val lay) + c < N) hc0LtN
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

private lemma mw_storeSubTile_step {NW : Nat} {hk : HKernel}
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N Ktot : Nat) (Amat BmatT : Nat → Nat → Nat)
    (st : HWgMatrixState NW) (acc : TileReg)
    (hU32N : (st.u32s 1).toNat = N) (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY)
    (hPtrC : st.ptrs 2 = ptrC)
    (lay : MatrixTileSpec)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave) (hDivPos : 0 < lay.waveRowDiv)
    (_hSubRowLt : lay.subTileRow < lay.waveRowsPerWave) (_hSubColLt : lay.subTileCol < lay.waveColsPerWave)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ N)
    (hBound : ∀ w : Fin NW, 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * N +
                                 (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (hAcc : ∀ w : Fin NW, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        natToF32Bits (mwTileDotSum Amat BmatT Ktot
          (16 * (NW * wgY + waveGridRow w.val lay) + wmmaRowOf l ele)
          (16 * (NW * wgX + waveGridCol w.val lay) + wmmaColOf l)))
    (Written : Nat → Nat → Prop)
    (hPrev : ∀ R C, Written R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) =
        natToF32Bits (mwTileDotSum Amat BmatT Ktot R C))
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, Written R C → ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    (hPrevDisj : ∀ R C, Written R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      ∀ w : Fin NW, ∀ r c : Nat, r < 16 → c < 16 →
        ptrC + BitVec.ofNat 64 (4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * N +
          (16 * (NW * wgX + waveGridCol w.val lay) + c))) ≠
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)))
    {Q : HWgMatrixState NW → Prop}
    (hCont : ∀ stF : HWgMatrixState NW,
      stF.wgX = wgX → stF.wgY = wgY → stF.ptrs 2 = ptrC → stF.u32s 1 = st.u32s 1 →
      stF.vregs = st.vregs →
      (∀ R C, (Written R C ∨ ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
          R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
          C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        stF.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) =
          natToF32Bits (mwTileDotSum Amat BmatT Ktot R C)) →
      (∀ a : BitVec 64,
        (∀ R C, (Written R C ∨ ∃ w : Fin NW, ∃ r c, r < 16 ∧ c < 16 ∧
            R = 16 * (NW * wgY + waveGridRow w.val lay) + r ∧
            C = 16 * (NW * wgX + waveGridCol w.val lay) + c) →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        stF.hbm a = hbmInit a) →
      Q stF)
    (hRowMode : lay.rowMode = .byWg := by rfl) :
    HWgMatrixExecWP hk NW (.storeMatrixTile acc 2 1 32 32 .b32 lay) st Q := by
  refine HWgMatrixExecWP.storeMatrixTile acc 2 1 32 32 .b32 lay st ?_
  rw [hRowMode]
  refine ⟨by simpa [hWgX, hU32N] using hColBound,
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
-- 4. Bit-Exact End-to-End HBM Refinement (`64×64×16` 4-Wave GEMM)
-- ===========================================================================

private lemma mw64_wmma_frag_step
    (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (wgX wgY kTile K Ktot : Nat) (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 64 → k < Ktot → Amat (64 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 64 → k < Ktot → BmatT (64 * wgX + c) k < 256)
    (hkTileLt : 16 * kTile + 16 ≤ Ktot)
    (hInitA : ∀ r j, r < 64 → 2 * j < Ktot →
      hbmInit (ptrA + BitVec.ofNat 64 (2 * ((64 * wgY + r) * K + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (64 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (64 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 64 → 2 * j < Ktot →
      hbmInit (ptrB + BitVec.ofNat 64 (2 * ((64 * wgX + c) * K + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (64 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (64 * wgX + c) (2 * j + 1))))
    (lds : Nat → BitVec 32) (offA offB : Nat)
    (hLdsA : ∀ w : Fin 4, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrA + BitVec.ofNat 64
          (matTileByteOff (4 * wgY + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (hLdsB : ∀ w : Fin 4, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offB + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrB + BitVec.ofNat 64
          (matTileByteOff (4 * wgX + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
    (vregs : Fin 32 → Nat → BitVec 32)
    (fragA fragB acc : TileReg)
    (hFA : ¬fragA.isAccum ∧ fragA.id < 40) (hFB : ¬fragB.isAccum ∧ fragB.id < 40)
    (sr sc : Nat) (hsr : sr < 2) (hsc : sc < 2) (w : Fin 4)
    (hRegA : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragA + d) =
        if d < 4 then lds (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 0 l + 4 * d)
        else lds (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 1 l + 4 * (d - 4)))
    (hRegB : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragB + d) =
        if d < 4 then lds (offB + 512 * (2 * (w.val % 2) + sc) + matSmemFragOff 0 l + 4 * d)
        else lds (offB + 512 * (2 * (w.val % 2) + sc) + matSmemFragOff 1 l + 4 * (d - 4)))
    (l : Fin 32) (ele : Nat) (hele : ele < 8)
    (hAccPrev : vregs l (tileRegBase acc + ele) =
      natToF32Bits (mwTileDotSum Amat BmatT kTile
        (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l)))
    (hTot : mwTileDotSum Amat BmatT (kTile + 1)
        (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l) < 2 ^ 24)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    wmmaTileStep vregs fragA fragB acc l ele =
      natToF32Bits (mwTileDotSum Amat BmatT (kTile + 1)
        (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l)) := by
  have hwLt := w.isLt
  have hRow16 : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
  have hCol16 : wmmaColOf l < 16 := by simp [wmmaColOf]; exact Nat.mod_lt _ (by omega)
  have haIdxLt : 2 * (w.val / 2) + sr < 4 := by omega
  have hbIdxLt : 2 * (w.val % 2) + sc < 4 := by omega
  let wA : Fin 4 := ⟨2 * (w.val / 2) + sr, haIdxLt⟩
  let wB : Fin 4 := ⟨2 * (w.val % 2) + sc, hbIdxLt⟩
  have hTotalNat :
      mwTileDotSum Amat BmatT kTile
          (16 * (4 * wgY + wA.val) + wmmaRowOf l ele)
          (16 * (4 * wgX + wB.val) + wmmaColOf l) +
        (List.finRange 16).foldl (fun s k =>
          s + Amat (16 * (4 * wgY + wA.val) + wmmaRowOf l ele) (16 * kTile + k.val) *
              BmatT (16 * (4 * wgX + wB.val) + wmmaColOf l) (16 * kTile + k.val)) 0 < 2 ^ 24 := by
    rw [← mwTileDotSum_succ]; exact hTot
  rw [wmmaStep_nat_acc vregs fragA fragB acc l ele
        (fun k => Amat (16 * (4 * wgY + wA.val) + wmmaRowOf l ele) (16 * kTile + k.val))
        (fun k => BmatT (16 * (4 * wgX + wB.val) + wmmaColOf l) (16 * kTile + k.val))
        (mwTileDotSum Amat BmatT kTile
          (16 * (4 * wgY + wA.val) + wmmaRowOf l ele)
          (16 * (4 * wgX + wB.val) + wmmaColOf l)),
      ← mwTileDotSum_succ]
  · intro k
    have hk2 : 16 * (4 * wgY + wA.val) + wmmaRowOf l ele = 64 * wgY + (16 * wA.val + wmmaRowOf l ele) := by ring
    rw [hk2]; exact hA_lt _ _ (by omega) (by omega)
  · intro k
    have hk2 : 16 * (4 * wgX + wB.val) + wmmaColOf l = 64 * wgX + (16 * wB.val + wmmaColOf l) := by ring
    rw [hk2]; exact hB_lt _ _ (by omega) (by omega)
  · intro k
    exact loadFromSmem_wg_extractBf16 hbmInit ptrA (4 * wgY + wA.val) kTile K Amat
      (fun r j hr _ hj1 => by
        have hEq : 16 * (4 * wgY + wA.val) + r = 64 * wgY + (16 * wA.val + r) := by ring
        rw [hEq]
        exact hInitA _ j (by omega) (by omega))
      lds offA wA.val (hLdsA wA) vregs fragA hFA hRegA (wmmaRowOf l ele) hRow16 k
  · intro k
    exact loadFromSmem_wg_extractBf16 hbmInit ptrB (4 * wgX + wB.val) kTile K BmatT
      (fun c j hc _ hj1 => by
        have hEq : 16 * (4 * wgX + wB.val) + c = 64 * wgX + (16 * wB.val + c) := by ring
        rw [hEq]
        exact hInitB _ j (by omega) (by omega))
      lds offB wB.val (hLdsB wB) vregs fragB hFB hRegB (wmmaColOf l) hCol16 k
  · exact hAccPrev
  · exact hTotalNat

/-- **Workgroup-Level `HWgMatrixExecWP` Specification for 4-Wave `64×64×16` WMMA GEMM**:
Reusable across both barrier-epoch `BvWgExec` and asynchronous multi-queue `vk.emitted`
`InflightFtRun`. -/
theorem multiWaveWmmaGemm64Rdna3_execWP
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 64 → k < 16 * (2 * (u32s 2).toNat + 1) → Amat (64 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 64 → k < 16 * (2 * (u32s 2).toNat + 1) → BmatT (64 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 64 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((64 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (64 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (64 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 64 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((64 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (64 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (64 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 64 → c < 64 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
        Amat (64 * wgY + r) k.val * BmatT (64 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((64 * wgY + 64) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((64 * wgX + 64) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN64 : 64 * wgX + 64 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((64 * wgY + 64) * (u32s 1).toNat + (64 * wgX + 64)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4 multiWaveWmmaGemm64Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims multiWaveWmmaGemm64Rdna3HK.u32Params u32s
          multiWaveWmmaGemm64Rdna3HK.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 }
      (fun stF =>
        (∀ r c : Nat, r < 64 → c < 64 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * (u32s 1).toNat + (64 * wgX + c)))) =
            natToF32Bits
              (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
                Amat (64 * wgY + r) k.val * BmatT (64 * wgX + c) k.val)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 64 → c < 64 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * (u32s 1).toNat + (64 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a)) := by
  set K := (u32s 0).toNat
  set N := (u32s 1).toNat
  set kh := (u32s 2).toNat
  have hkhLt : kh < 2 ^ 32 := BitVec.isLt (u32s 2)
  have hTotLt' : ∀ r c, r < 64 → c < 64 →
      mwTileDotSum Amat BmatT (2 * kh + 1) (64 * wgY + r) (64 * wgX + c) < 2 ^ 24 := by
    intro r c hr hc
    rw [mwTileDotSum_eq_sum]
    exact hTotLt r c hr hc
  let trA0 : TileReg := .vec 0 4
  let trB0 : TileReg := .vec 1 4
  let trA1 : TileReg := .vec 2 4
  let trB1 : TileReg := .vec 3 4
  let fragA0 : TileReg := .vec 4 8
  let fragB0 : TileReg := .vec 6 8
  let fragA1 : TileReg := .vec 8 8
  let fragB1 : TileReg := .vec 10 8
  let acc00 : TileReg := .acc 6 8
  let acc01 : TileReg := .acc 7 8
  let acc10 : TileReg := .acc 8 8
  let acc11 : TileReg := .acc 9 8
  let AccInv : Nat → HWgMatrixState 4 → Prop := fun m st =>
    (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8,
      st.vregs w l (tileRegBase acc00 + ele) =
        natToF32Bits (mwTileDotSum Amat BmatT m
          (16 * (4 * wgY + (2 * (w.val / 2) + 0)) + wmmaRowOf l ele)
          (16 * (4 * wgX + (2 * (w.val % 2) + 0)) + wmmaColOf l))) ∧
    (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8,
      st.vregs w l (tileRegBase acc01 + ele) =
        natToF32Bits (mwTileDotSum Amat BmatT m
          (16 * (4 * wgY + (2 * (w.val / 2) + 0)) + wmmaRowOf l ele)
          (16 * (4 * wgX + (2 * (w.val % 2) + 1)) + wmmaColOf l))) ∧
    (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8,
      st.vregs w l (tileRegBase acc10 + ele) =
        natToF32Bits (mwTileDotSum Amat BmatT m
          (16 * (4 * wgY + (2 * (w.val / 2) + 1)) + wmmaRowOf l ele)
          (16 * (4 * wgX + (2 * (w.val % 2) + 0)) + wmmaColOf l))) ∧
    (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8,
      st.vregs w l (tileRegBase acc11 + ele) =
        natToF32Bits (mwTileDotSum Amat BmatT m
          (16 * (4 * wgY + (2 * (w.val / 2) + 1)) + wmmaRowOf l ele)
          (16 * (4 * wgX + (2 * (w.val % 2) + 1)) + wmmaColOf l)))
  let LdsStageOk (offA offB kTile : Nat) (lds : Nat → BitVec 32) : Prop :=
    (∀ w : Fin 4, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offA + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrs 0 + BitVec.ofNat 64
          (matTileByteOff (4 * wgY + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d))) ∧
    (∀ w : Fin 4, ∀ hb < 2, ∀ l : Fin 32, ∀ d < 4,
      lds (offB + 512 * w.val + matSmemFragOff hb l + 4 * d) =
        hbmInit (ptrs 1 + BitVec.ofNat 64
          (matTileByteOff (4 * wgX + w.val) kTile K ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d)))
  let Inv : Nat → HWgMatrixState 4 → Prop := fun i st =>
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧
    LdsStageOk 0 4096 (2 * i) st.lds ∧
    AccInv (2 * i) st
  let Mid : Nat → HWgMatrixState 4 → Prop := fun i st =>
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧
    LdsStageOk 2048 6144 (2 * i + 1) st.lds ∧
    AccInv (2 * i + 1) st
  let Q : HWgMatrixState 4 → Prop := fun stF =>
    (∀ r c : Nat, r < 64 → c < 64 →
      stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * N + (64 * wgX + c)))) =
        natToF32Bits
          (∑ k : Fin (16 * (2 * kh + 1)),
            Amat (64 * wgY + r) k.val * BmatT (64 * wgX + c) k.val)) ∧
    (∀ a : BitVec 64,
      (∀ r c : Nat, r < 64 → c < 64 →
        ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * N + (64 * wgX + c))) ≠ a) →
      stF.hbm a = hbmInit a)
  have hSmem0_0 : (lookupSmemTile multiWaveSmemTiles64 0).stageOffset 0 = 0 := by decide
  have hSmem0_1 : (lookupSmemTile multiWaveSmemTiles64 0).stageOffset 1 = 2048 := by decide
  have hSmem1_0 : (lookupSmemTile multiWaveSmemTiles64 1).stageOffset 0 = 4096 := by decide
  have hSmem1_1 : (lookupSmemTile multiWaveSmemTiles64 1).stageOffset 1 = 6144 := by decide
  have htb0 : tileRegBase trA0 = 8 := by decide
  have htb1 : tileRegBase trB0 = 12 := by decide
  have htb2 : tileRegBase trA1 = 16 := by decide
  have htb3 : tileRegBase trB1 = 20 := by decide
  have htb4 : tileRegBase fragA0 = 24 := by decide
  have htb6 : tileRegBase fragB0 = 32 := by decide
  have htb8 : tileRegBase fragA1 = 40 := by decide
  have htb10 : tileRegBase fragB1 = 48 := by decide
  have hta00 : tileRegBase acc00 = 64 := by decide
  have hta01 : tileRegBase acc01 = 72 := by decide
  have hta10 : tileRegBase acc10 = 80 := by decide
  have hta11 : tileRegBase acc11 = 88 := by decide
  have hBoundA' : ∀ (w : Fin 4) (kt : Nat), kt ≤ 2 * kh →
      2 * ((16 * (4 * wgY + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32 := by
    intro w kt hkt
    have := w.isLt
    have hmul := Nat.mul_le_mul_right K (show 16 * (4 * wgY + w.val) + 16 ≤ 64 * wgY + 64 by omega)
    omega
  have hBoundB' : ∀ (w : Fin 4) (kt : Nat), kt ≤ 2 * kh →
      2 * ((16 * (4 * wgX + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32 := by
    intro w kt hkt
    have := w.isLt
    have hmul := Nat.mul_le_mul_right K (show 16 * (4 * wgX + w.val) + 16 ≤ 64 * wgX + 64 by omega)
    omega
  have hSelRow4 : ∀ (w : Fin 4) (sr : Nat),
      evalSmemWaveSel w.val (.waveRow 1 2 sr) = 2 * (w.val / 2) + sr := by
    intro w sr
    have hSh : ∀ x : Fin 4, x.val >>> 1 = x.val / 2 := by decide
    simp only [evalSmemWaveSel, hSh w]; omega
  have hSelCol4 : ∀ (w : Fin 4) (sc : Nat),
      evalSmemWaveSel w.val (.waveCol 1 2 sc) = 2 * (w.val % 2) + sc := by
    intro w sc
    have hAn : ∀ x : Fin 4, x.val &&& 1 = x.val % 2 := by decide
    simp only [evalSmemWaveSel, hAn w]; omega
  have hLoad4FragsSeq : ∀ (stageComp offA offB : Nat) (rest : HStmt),
      (lookupSmemTile multiWaveSmemTiles64 0).stageOffset stageComp = offA →
      (lookupSmemTile multiWaveSmemTiles64 1).stageOffset stageComp = offB →
      ∀ (st0 : HWgMatrixState 4) (P : HWgMatrixState 4 → Prop),
      (∀ st4 : HWgMatrixState 4,
        st4.hbm = st0.hbm → st4.lds = st0.lds → st4.wgX = st0.wgX → st4.wgY = st0.wgY →
        st4.ptrs = st0.ptrs → st4.u32s = st0.u32s →
        st4.loopIters = st0.loopIters → st4.loopLims = st0.loopLims →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ r : Nat, r < 24 ∨ 64 ≤ r → st4.vregs w l r = st0.vregs w l r) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA0 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB0 + d) =
          if d < 4 then st0.lds (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA1 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB1 + d) =
          if d < 4 then st0.lds (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4 rest st4 P) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0))
        (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 2 0))
        (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1))
        (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 2 1)) rest)))) st0 P := by
    intro stageComp offA offB rest hSA hSB st0 P hCont
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0) st0 rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 2 0) _ rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1) _ rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 2 1) _ rfl) ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_ ?_ ?_ ?_
    · intro w l r hr
      dsimp only
      rcases hr with hr | hr
      · rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega)]
      · rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm64Rdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSA, hSelRow4 w 0]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm64Rdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSB, hSelCol4 w 0]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm64Rdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSA, hSelRow4 w 1]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm64Rdna3HK]
      rw [hWriteSpan_in _ l hd, hSB, hSelCol4 w 1]
  have hLoad4FragsEnd : ∀ (stageComp offA offB : Nat),
      (lookupSmemTile multiWaveSmemTiles64 0).stageOffset stageComp = offA →
      (lookupSmemTile multiWaveSmemTiles64 1).stageOffset stageComp = offB →
      ∀ (st0 : HWgMatrixState 4) (P : HWgMatrixState 4 → Prop),
      (∀ st4 : HWgMatrixState 4,
        st4.hbm = st0.hbm → st4.lds = st0.lds → st4.wgX = st0.wgX → st4.wgY = st0.wgY →
        st4.ptrs = st0.ptrs → st4.u32s = st0.u32s →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ r : Nat, 64 ≤ r → st4.vregs w l r = st0.vregs w l r) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA0 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB0 + d) =
          if d < 4 then st0.lds (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA1 + d) =
          if d < 4 then st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB1 + d) =
          if d < 4 then st0.lds (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
          (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
          (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
          (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
                (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))))) st4 P) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0))
        (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 2 0))
        (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1))
        (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 2 1))
        (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
              (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))))))))) st0 P := by
    intro stageComp offA offB hSA hSB st0 P hCont
    exact hLoad4FragsSeq stageComp offA offB _ hSA hSB st0 P
      (fun st4 h1 h2 h3 h4 h5 h6 _ _ hPres hA0 hB0 hA1 hB1 =>
        hCont st4 h1 h2 h3 h4 h5 h6 (fun w l r hr => hPres w l r (Or.inr hr)) hA0 hB0 hA1 hB1)
  have hTileBound : ∀ (w : Fin 4) (sr sc : Nat) (l : Fin 32) (ele : Nat),
      sr < 2 → sc < 2 → ele < 8 → ∀ m ≤ 2 * kh + 1,
      mwTileDotSum Amat BmatT m
        (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l) < 2 ^ 24 := by
    intro w sr sc l ele hsr hsc hele m hm
    have hw := w.isLt
    have hr64 : 16 * (2 * (w.val / 2) + sr) + wmmaRowOf l ele < 64 := by
      simp [wmmaRowOf]; have := l.isLt; omega
    have hc64 : 16 * (2 * (w.val % 2) + sc) + wmmaColOf l < 64 := by
      simp [wmmaColOf]; have := Nat.mod_lt l.val (by decide : 0 < 16); omega
    have hRowEq : 16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele =
        64 * wgY + (16 * (2 * (w.val / 2) + sr) + wmmaRowOf l ele) := by ring
    have hColEq : 16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l =
        64 * wgX + (16 * (2 * (w.val % 2) + sc) + wmmaColOf l) := by ring
    rw [hRowEq, hColEq]
    exact lt_of_le_of_lt (mwTileDotSum_le_mono Amat BmatT m (2 * kh + 1) _ _ hm) (hTotLt' _ _ hr64 hc64)
  have hContractOneSeq : ∀ (fragA fragB acc : TileReg) (sr sc kComp offA offB : Nat) (rest : HStmt),
      ¬fragA.isAccum ∧ fragA.id < 40 → ¬fragB.isAccum ∧ fragB.id < 40 →
      sr < 2 → sc < 2 → kComp ≤ 2 * kh →
      ∀ (stC : HWgMatrixState 4) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragA + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragB + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 2) + sc) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 2) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8, stC.vregs w l (tileRegBase acc + ele) =
        natToF32Bits (mwTileDotSum Amat BmatT kComp
          (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
          (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l))) →
      ∀ P : HWgMatrixState 4 → Prop,
      (∀ stN : HWgMatrixState 4,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s →
        stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8, stN.vregs w l (tileRegBase acc + ele) =
          natToF32Bits (mwTileDotSum Amat BmatT (kComp + 1)
            (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
            (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ r : Nat,
          r < tileRegBase acc ∨ tileRegBase acc + 8 ≤ r → stN.vregs w l r = stC.vregs w l r) →
        HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4 rest stN P) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.seq (.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16)) rest) stC P := by
    intro fragA fragB acc sr sc kComp offA offB rest hFAok hFBok hsr hsc hkLe stC ldsSnap ⟨hLA, hLB⟩ hFA hFB hAcc P hCont
    refine HWgMatrixExecWP.seq (· = _) P
      (HWgMatrixExecWP.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16) stC rfl) ?_
    intro _ hEq; rw [hEq]
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · intro w l ele hele
      dsimp only
      rw [hWriteSpan_in _ l hele]
      exact mw64_wmma_frag_step hbmInit (ptrs 0) (ptrs 1) wgX wgY kComp K (16 * (2 * kh + 1)) Amat BmatT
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
      sr < 2 → sc < 2 → kComp ≤ 2 * kh →
      ∀ (stC : HWgMatrixState 4) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragA + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + sr) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragB + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 2) + sc) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 2) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8, stC.vregs w l (tileRegBase acc + ele) =
        natToF32Bits (mwTileDotSum Amat BmatT kComp
          (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
          (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l))) →
      ∀ P : HWgMatrixState 4 → Prop,
      (∀ stN : HWgMatrixState 4,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s →
        stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8, stN.vregs w l (tileRegBase acc + ele) =
          natToF32Bits (mwTileDotSum Amat BmatT (kComp + 1)
            (16 * (4 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
            (16 * (4 * wgX + (2 * (w.val % 2) + sc)) + wmmaColOf l))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ r : Nat,
          r < tileRegBase acc ∨ tileRegBase acc + 8 ≤ r → stN.vregs w l r = stC.vregs w l r) →
        P stN) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16)) stC P := by
    intro fragA fragB acc sr sc kComp offA offB hFAok hFBok hsr hsc hkLe stC ldsSnap ⟨hLA, hLB⟩ hFA hFB hAcc P hCont
    refine HWgMatrixExecWP.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16) stC ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · intro w l ele hele
      dsimp only
      rw [hWriteSpan_in _ l hele]
      exact mw64_wmma_frag_step hbmInit (ptrs 0) (ptrs 1) wgX wgY kComp K (16 * (2 * kh + 1)) Amat BmatT
        hA_lt hB_lt (by omega) hInitA hInitB ldsSnap offA offB hLA hLB (stC.vregs w) fragA fragB acc
        hFAok hFBok sr sc hsr hsc w (hFA w) (hFB w) l ele hele (hAcc w l ele hele)
        (hTileBound w sr sc l ele hsr hsc hele (kComp + 1) (by omega))
    · intro w l r hr
      dsimp only
      rcases hr with hr | hr
      · exact hWriteSpan_lt _ l hr
      · exact hWriteSpan_ge _ l hr
  have hWmma4 : ∀ (kComp offA offB : Nat),
      kComp ≤ 2 * kh →
      ∀ (stW : HWgMatrixState 4) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      AccInv kComp stW →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragA0 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragB0 + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragA1 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragB1 + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      ∀ P : HWgMatrixState 4 → Prop,
      (∀ stF : HWgMatrixState 4,
        stF.hbm = stW.hbm → stF.lds = stW.lds → stF.wgX = stW.wgX → stF.wgY = stW.wgY →
        stF.ptrs = stW.ptrs → stF.u32s = stW.u32s →
        AccInv (kComp + 1) stF → P stF) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
              (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))))) stW P := by
    intro kComp offA offB hkLe stW ldsSnap hLS ⟨h00, h01, h10, h11⟩ hFA0 hFB0 hFA1 hFB1 P hP
    refine hContractOneSeq fragA0 fragB0 acc00 0 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe stW ldsSnap hLS hFA0 hFB0 h00 P ?_
    intro st1 h1_hb h1_ld h1_wx h1_wy h1_pt h1_u _ _ h00_1 hPres1
    refine hContractOneSeq fragA0 fragB1 acc01 0 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st1 ldsSnap hLS
      (fun w l d hd => by rw [hPres1 w l _ (Or.inl (by omega))]; exact hFA0 w l d hd)
      (fun w l d hd => by rw [hPres1 w l _ (Or.inl (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hPres1 w l _ (Or.inr (by omega))]; exact h01 w l ele hele) P ?_
    intro st2 h2_hb h2_ld h2_wx h2_wy h2_pt h2_u _ _ h01_2 hPres2
    refine hContractOneSeq fragA1 fragB0 acc10 1 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st2 ldsSnap hLS
      (fun w l d hd => by rw [hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFB0 w l d hd)
      (fun w l ele hele => by rw [hPres2 w l _ (Or.inr (by omega)), hPres1 w l _ (Or.inr (by omega))]; exact h10 w l ele hele) P ?_
    intro st3 h3_hb h3_ld h3_wx h3_wy h3_pt h3_u _ _ h10_3 hPres3
    refine hContractOneEnd fragA1 fragB1 acc11 1 1 kComp offA offB
      (by decide) (by decide) (by omega) (by omega) hkLe st3 ldsSnap hLS
      (fun w l d hd => by rw [hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hPres3 w l _ (Or.inr (by omega)), hPres2 w l _ (Or.inr (by omega)), hPres1 w l _ (Or.inr (by omega))]; exact h11 w l ele hele) P ?_
    intro st4 h4_hb h4_ld h4_wx h4_wy h4_pt h4_u _ _ h11_4 hPres4
    refine hP st4 (by rw [h4_hb, h3_hb, h2_hb, h1_hb]) (by rw [h4_ld, h3_ld, h2_ld, h1_ld])
      (by rw [h4_wx, h3_wx, h2_wx, h1_wx]) (by rw [h4_wy, h3_wy, h2_wy, h1_wy])
      (by rw [h4_pt, h3_pt, h2_pt, h1_pt]) (by rw [h4_u, h3_u, h2_u, h1_u]) ⟨?_, ?_, ?_, h11_4⟩
    · intro w l ele hele; rw [hPres4 w l _ (Or.inl (by omega)), hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega))]; exact h00_1 w l ele hele
    · intro w l ele hele; rw [hPres4 w l _ (Or.inl (by omega)), hPres3 w l _ (Or.inl (by omega))]; exact h01_2 w l ele hele
    · intro w l ele hele; rw [hPres4 w l _ (Or.inl (by omega))]; exact h10_3 w l ele hele
  have hWmma4Seq : ∀ (kComp offA offB : Nat) (rest : HStmt),
      kComp ≤ 2 * kh →
      ∀ (stW : HWgMatrixState 4) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      AccInv kComp stW →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragA0 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragB0 + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 2) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragA1 + d) =
        if d < 4 then ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (2 * (w.val / 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragB1 + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 2) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      ∀ P : HWgMatrixState 4 → Prop,
      (∀ stF : HWgMatrixState 4,
        stF.hbm = stW.hbm → stF.lds = stW.lds → stF.wgX = stW.wgX → stF.wgY = stW.wgY →
        stF.ptrs = stW.ptrs → stF.u32s = stW.u32s →
        stF.loopIters = stW.loopIters → stF.loopLims = stW.loopLims →
        AccInv (kComp + 1) stF → HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4 rest stF P) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
        (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16)) rest)))) stW P := by
    intro kComp offA offB rest hkLe stW ldsSnap hLS ⟨h00, h01, h10, h11⟩ hFA0 hFB0 hFA1 hFB1 P hCont
    refine hContractOneSeq fragA0 fragB0 acc00 0 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe stW ldsSnap hLS hFA0 hFB0 h00 P ?_
    intro st1 h1_hb h1_ld h1_wx h1_wy h1_pt h1_u h1_li h1_ll h00_1 hPres1
    refine hContractOneSeq fragA0 fragB1 acc01 0 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st1 ldsSnap hLS
      (fun w l d hd => by rw [hPres1 w l _ (Or.inl (by omega))]; exact hFA0 w l d hd)
      (fun w l d hd => by rw [hPres1 w l _ (Or.inl (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hPres1 w l _ (Or.inr (by omega))]; exact h01 w l ele hele) P ?_
    intro st2 h2_hb h2_ld h2_wx h2_wy h2_pt h2_u h2_li h2_ll h01_2 hPres2
    refine hContractOneSeq fragA1 fragB0 acc10 1 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st2 ldsSnap hLS
      (fun w l d hd => by rw [hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFB0 w l d hd)
      (fun w l ele hele => by rw [hPres2 w l _ (Or.inr (by omega)), hPres1 w l _ (Or.inr (by omega))]; exact h10 w l ele hele) P ?_
    intro st3 h3_hb h3_ld h3_wx h3_wy h3_pt h3_u h3_li h3_ll h10_3 hPres3
    refine hContractOneSeq fragA1 fragB1 acc11 1 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st3 ldsSnap hLS
      (fun w l d hd => by rw [hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hPres3 w l _ (Or.inr (by omega)), hPres2 w l _ (Or.inr (by omega)), hPres1 w l _ (Or.inr (by omega))]; exact h11 w l ele hele) P ?_
    intro st4 h4_hb h4_ld h4_wx h4_wy h4_pt h4_u h4_li h4_ll h11_4 hPres4
    refine hCont st4 (by rw [h4_hb, h3_hb, h2_hb, h1_hb]) (by rw [h4_ld, h3_ld, h2_ld, h1_ld])
      (by rw [h4_wx, h3_wx, h2_wx, h1_wx]) (by rw [h4_wy, h3_wy, h2_wy, h1_wy])
      (by rw [h4_pt, h3_pt, h2_pt, h1_pt]) (by rw [h4_u, h3_u, h2_u, h1_u])
      (by rw [h4_li, h3_li, h2_li, h1_li]) (by rw [h4_ll, h3_ll, h2_ll, h1_ll]) ⟨?_, ?_, ?_, h11_4⟩
    · intro w l ele hele; rw [hPres4 w l _ (Or.inl (by omega)), hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega))]; exact h00_1 w l ele hele
    · intro w l ele hele; rw [hPres4 w l _ (Or.inl (by omega)), hPres3 w l _ (Or.inl (by omega))]; exact h01_2 w l ele hele
    · intro w l ele hele; rw [hPres4 w l _ (Or.inl (by omega))]; exact h10_3 w l ele hele
  have hLoadTilePairSeq : ∀ (trA trB : TileReg) (iterScale iterBias kLoad : Nat) (rest : HStmt)
      (_hBaseA : tileRegBase trA + 4 ≤ tileRegBase trB) (_hBaseB : tileRegBase trB + 4 ≤ 24)
      (hkLe : kLoad ≤ 2 * kh)
      (st : HWgMatrixState 4)
      (hHbm : st.hbm = hbmInit) (_hWgX : st.wgX = wgX) (_hWgY : st.wgY = wgY)
      (_hPtrs : st.ptrs = ptrs) (_hU32s : st.u32s = u32s)
      (_hK : iterScale * (st.loopIters 0).toNat + iterBias = kLoad)
      (P : HWgMatrixState 4 → Prop),
      (∀ st' : HWgMatrixState 4,
        st'.hbm = hbmInit → st'.lds = st.lds → st'.wgX = wgX → st'.wgY = wgY →
        st'.ptrs = ptrs → st'.u32s = u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 4,
          st'.readTile w trA l d = hbmInit (ptrs 0 + BitVec.ofNat 64 (matTileByteOff (4 * wgY + w.val) kLoad K l + 4 * d))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 4,
          st'.readTile w trB l d = hbmInit (ptrs 1 + BitVec.ofNat 64 (matTileByteOff (4 * wgX + w.val) kLoad K l + 4 * d))) →
        (∀ w : Fin 4, ∀ l : Fin 32, ∀ r : Nat, 24 ≤ r → st'.vregs w l r = st.vregs w l r) →
        HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4 rest st' P) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.seq (.loadMatrixTile trA 0 0 0 iterScale iterBias true 256 16 .b128 mw64LayoutAB)
        (.seq (.loadMatrixTile trB 1 0 0 iterScale iterBias false 256 16 .b128 mw64LayoutAB) rest)) st P := by
    intro trA trB iterScale iterBias kLoad rest hBA hBB hkLe st hHbm hWgX hWgY hPtrs hU32s hK P hCont
    refine wg_seq_let (HWgMatrixExecWP.loadMatrixTile trA 0 0 0 iterScale iterBias true 256 16 .b128 mw64LayoutAB st ⟨?_, rfl⟩) ?_
    · intro w; simp only [↓reduceIte]; rw [hWgY, hU32s, hK]; exact hBoundA' w kLoad hkLe
    refine wg_seq_let (HWgMatrixExecWP.loadMatrixTile trB 1 0 0 iterScale iterBias false 256 16 .b128 mw64LayoutAB _ ⟨?_, rfl⟩) ?_
    · intro w; simp only [Bool.false_eq_true, ↓reduceIte]; rw [hWgX, hU32s, hK]; exact hBoundB' w kLoad hkLe
    refine hCont _ hHbm rfl hWgX hWgY hPtrs hU32s rfl rfl ?_ ?_ ?_
    · intro w l d hd
      simp only [HWgMatrixState.readTile, ↓reduceIte]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hHbm, hPtrs, hWgY, hU32s, hK]
    · intro w l d hd
      simp only [HWgMatrixState.readTile, Bool.false_eq_true, ↓reduceIte]
      rw [hWriteSpan_in _ l hd, hHbm, hPtrs, hWgX, hU32s, hK]
    · intro w l r hr
      dsimp only
      rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]
  have hStageLdsSeq : ∀ (st : HWgMatrixState 4) (trA trB : TileReg)
      (stageIdx kLoad offLoadA offLoadB : Nat) (rest : HStmt),
      (lookupSmemTile multiWaveSmemTiles64 0).stageOffset stageIdx = offLoadA →
      (lookupSmemTile multiWaveSmemTiles64 1).stageOffset stageIdx = offLoadB →
      offLoadA + 2048 ≤ offLoadB →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 4,
        st.readTile w trA l d = hbmInit (ptrs 0 + BitVec.ofNat 64 (matTileByteOff (4 * wgY + w.val) kLoad K l + 4 * d))) →
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ d < 4,
        st.readTile w trB l d = hbmInit (ptrs 1 + BitVec.ofNat 64 (matTileByteOff (4 * wgX + w.val) kLoad K l + 4 * d))) →
      ∀ P : HWgMatrixState 4 → Prop,
      (∀ stS : HWgMatrixState 4,
        stS.hbm = st.hbm → stS.wgX = st.wgX → stS.wgY = st.wgY →
        stS.ptrs = st.ptrs → stS.u32s = st.u32s →
        stS.loopIters = st.loopIters → stS.loopLims = st.loopLims →
        stS.vregs = st.vregs →
        LdsStageOk offLoadA offLoadB kLoad stS.lds →
        HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4 rest stS P) →
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (.seq (.stageToSmem 0 trA stageIdx .b128) (.seq (.stageToSmem 1 trB stageIdx .b128) rest)) st P := by
    intro st trA trB stageIdx kLoad offLoadA offLoadB rest hS0 hS1 hDisj hRA hRB P hCont
    refine wg_seq_let (HWgMatrixExecWP.stageToSmem 0 trA stageIdx .b128 st rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.stageToSmem 1 trB stageIdx .b128 _ rfl) ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_
    dsimp only [multiWaveWmmaGemm64Rdna3HK, HWgMatrixState.readTile]
    rw [hS0, hS1]
    constructor
    · intro w hb hhb l d hd
      rw [stagePair_lds_A st.lds offLoadA offLoadB (Or.inl hDisj) _ _ w hb l hd]
      exact hRA w _ d hd
    · intro w hb hhb l d hd
      rw [stageToSmemWgLds_read_frag 4 _ offLoadB _ w hb l hd]
      exact hRB w _ d hd
  have hBodyStep : ∀ (trLoadA trLoadB : TileReg)
      (iterBias stageComp stageLoad kComp kLoad offCompA offCompB offLoadA offLoadB : Nat)
      (_hBaseA : tileRegBase trLoadA + 4 ≤ tileRegBase trLoadB) (_hBaseB : tileRegBase trLoadB + 4 ≤ 24)
      (hSC0 : (lookupSmemTile multiWaveSmemTiles64 0).stageOffset stageComp = offCompA)
      (hSC1 : (lookupSmemTile multiWaveSmemTiles64 1).stageOffset stageComp = offCompB)
      (hSL0 : (lookupSmemTile multiWaveSmemTiles64 0).stageOffset stageLoad = offLoadA)
      (hSL1 : (lookupSmemTile multiWaveSmemTiles64 1).stageOffset stageLoad = offLoadB)
      (hDisjLoad : offLoadA + 2048 ≤ offLoadB)
      (hkCompLe : kComp ≤ 2 * kh) (hkLoadLe : kLoad ≤ 2 * kh)
      (st0 : HWgMatrixState 4)
      (hHbm : st0.hbm = hbmInit) (hWgX : st0.wgX = wgX) (hWgY : st0.wgY = wgY)
      (hPtrs : st0.ptrs = ptrs) (hU32s : st0.u32s = u32s)
      (hKload : 2 * (st0.loopIters 0).toNat + iterBias = kLoad)
      (hLdsComp : LdsStageOk offCompA offCompB kComp st0.lds)
      (hAcc0 : AccInv kComp st0)
      (P : HWgMatrixState 4 → Prop)
      (hCont : ∀ stF : HWgMatrixState 4,
        stF.hbm = hbmInit → stF.wgX = wgX → stF.wgY = wgY → stF.ptrs = ptrs → stF.u32s = u32s →
        stF.loopIters = st0.loopIters → stF.loopLims = st0.loopLims →
        LdsStageOk offLoadA offLoadB kLoad stF.lds →
        AccInv (kComp + 1) stF →
        P stF),
      HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4
        (mw64StageBody trLoadA trLoadB trLoadA trLoadB fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11
          iterBias stageComp stageLoad) st0 P := by
    intro trLoadA trLoadB iterBias stageComp stageLoad kComp kLoad offCompA offCompB offLoadA offLoadB
      hBA hBB hSC0 hSC1 hSL0 hSL1 hDisjLoad hkCompLe hkLoadLe st0
      hHbm hWgX hWgY hPtrs hU32s hKload hLdsComp hAcc0 P hCont
    dsimp only [mw64StageBody]
    refine hLoadTilePairSeq trLoadA trLoadB 2 iterBias kLoad _ hBA hBB hkLoadLe st0 hHbm hWgX hWgY hPtrs hU32s hKload P ?_
    intro stL hL_hbm hL_lds hL_wx hL_wy hL_pt hL_u hL_li hL_ll hRA hRB hPres24
    have hAccL : AccInv kComp stL := by
      rcases hAcc0 with ⟨a0, a1, a2, a3⟩
      exact ⟨fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a3 w l ele hele⟩
    have hLdsL : LdsStageOk offCompA offCompB kComp stL.lds := by rw [hL_lds]; exact hLdsComp
    refine hLoad4FragsSeq stageComp offCompA offCompB _ hSC0 hSC1 stL P ?_
    intro st4 h4_hbm h4_lds h4_wx h4_wy h4_pt h4_u h4_li h4_ll hPres24_64 hFA0 hFB0 hFA1 hFB1
    have hAcc4 : AccInv kComp st4 := by
      rcases hAccL with ⟨a0, a1, a2, a3⟩
      exact ⟨fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a3 w l ele hele⟩
    refine hStageLdsSeq st4 trLoadA trLoadB stageLoad kLoad offLoadA offLoadB _ hSL0 hSL1 hDisjLoad
      (fun w l d hd => by
        simp only [HWgMatrixState.readTile]; rw [hPres24_64 w l _ (Or.inl (by omega))]
        exact hRA w l d hd)
      (fun w l d hd => by
        simp only [HWgMatrixState.readTile]; rw [hPres24_64 w l _ (Or.inl (by omega))]
        exact hRB w l d hd) P ?_
    intro stS hS_hbm hS_wx hS_wy hS_pt hS_u hS_li hS_ll hS_vr hLdsNext
    have hAccS : AccInv kComp stS := by
      rcases hAcc4 with ⟨a0, a1, a2, a3⟩
      exact ⟨fun w l ele hele => by rw [hS_vr]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a3 w l ele hele⟩
    refine hWmma4Seq kComp offCompA offCompB _ hkCompLe stS stL.lds hLdsL hAccS
      (by intro w l d hd; rw [hS_vr]; exact hFA0 w l d hd)
      (by intro w l d hd; rw [hS_vr]; exact hFB0 w l d hd)
      (by intro w l d hd; rw [hS_vr]; exact hFA1 w l d hd)
      (by intro w l d hd; rw [hS_vr]; exact hFB1 w l d hd) P ?_
    intro stW hW_hbm hW_lds hW_wx hW_wy hW_pt hW_u hW_li hW_ll hAccW
    exact HWgMatrixExecWP.syncThreads stW
      (hCont stW (by rw [hW_hbm, hS_hbm, h4_hbm, hL_hbm])
        (by rw [hW_wx, hS_wx, h4_wx, hL_wx]) (by rw [hW_wy, hS_wy, h4_wy, hL_wy])
        (by rw [hW_pt, hS_pt, h4_pt, hL_pt]) (by rw [hW_u, hS_u, h4_u, hL_u])
        (by rw [hW_li, hS_li, h4_li, hL_li]) (by rw [hW_ll, hS_ll, h4_ll, hL_ll])
        (by rw [hW_lds]; exact hLdsNext) hAccW)
  show HWgMatrixExecWP multiWaveWmmaGemm64Rdna3HK 4 multiWaveWmmaGemm64Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims multiWaveWmmaGemm64Rdna3HK.u32Params u32s
          multiWaveWmmaGemm64Rdna3HK.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 } Q
  dsimp only [multiWaveWmmaGemm64Rdna3HK]
  refine HWgMatrixExecWP.parGrid ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc00 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc01 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc10 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc11 _ rfl) ?_
  have hZ_acc : AccInv 0
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims ["K", "N", "KH"] u32s
          multiWaveWmmaGemm64Rdna3HK.body (fun _ => 0#32),
        vregs := fun w =>
          hWriteSpan (hWriteSpan (hWriteSpan (hWriteSpan (fun _ _ => 0#32)
            (tileRegBase acc00) 8 (fun _ _ => 0#32))
            (tileRegBase acc01) 8 (fun _ _ => 0#32))
            (tileRegBase acc10) 8 (fun _ _ => 0#32))
            (tileRegBase acc11) 8 (fun _ _ => 0#32) } := by
    refine ⟨?_, ?_, ?_, ?_⟩
    all_goals
      intro w l ele hele
      dsimp only
      have h0eq : ∀ r c, (0#32 : BitVec 32) = natToF32Bits (mwTileDotSum Amat BmatT 0 r c) := fun r c => by
        simp only [mwTileDotSum, List.range_zero, List.foldl_nil]; decide
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      try rw [hWriteSpan_lt _ l (by omega)]
      rw [hWriteSpan_in _ l (by omega)]
      exact h0eq _ _
  let PostLoop (stE : HWgMatrixState 4) : Prop :=
    stE.hbm = hbmInit ∧ stE.wgX = wgX ∧ stE.wgY = wgY ∧
    stE.ptrs = ptrs ∧ stE.u32s = u32s ∧ AccInv (2 * kh + 1) stE
  refine HWgMatrixExecWP.seq PostLoop Q
    (HWgMatrixExecWP.pipelinedLoop Inv Mid kh ?_ ?_ hkhLt ?_ ?_ ?_ ?_ ?_ ?_) ?_
  · rfl
  · simp [collectPipelinedLoopLims, evalPipelinedLoopLim, findParamIdx?, kh]
  · refine hLoadTilePairSeq trA0 trB0 0 0 0 _ (by decide) (by decide) (by omega) _ rfl rfl rfl rfl rfl (by simp) (Inv 0) ?_
    intro stL hL_hbm _ hL_wx hL_wy hL_pt hL_u hL_li _ hRA hRB hPres24
    refine hStageLdsSeq stL trA0 trB0 0 0 0 4096 _ hSmem0_0 hSmem1_0 (by omega) hRA hRB (Inv 0) ?_
    intro stS hS_hbm hS_wx hS_wy hS_pt hS_u hS_li _ hS_vr hLdsS
    refine HWgMatrixExecWP.syncThreads stS ?_
    refine ⟨hS_hbm.trans hL_hbm, hS_wx.trans hL_wx, hS_wy.trans hL_wy, hS_pt.trans hL_pt, hS_u.trans hL_u,
      congrFun (hS_li.trans hL_li) 0, hLdsS, ?_⟩
    rcases hZ_acc with ⟨a0, a1, a2, a3⟩
    exact ⟨fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a0 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a1 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a2 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a3 w l ele hele⟩
  · intro i _ stI hInvI
    exact hInvI.2.2.2.2.2.1
  · intro i hi stI ⟨hI_hbm, hI_wx, hI_wy, hI_pt, hI_u, hI_li, hI_lds, hI_acc⟩
    refine hBodyStep trA1 trB1 1 0 1 (2 * i) (2 * i + 1) 0 4096 2048 6144
      (by decide) (by decide) hSmem0_0 hSmem1_0 hSmem0_1 hSmem1_1 (by omega)
      (by omega) (by omega) stI hI_hbm hI_wx hI_wy hI_pt hI_u
      (by rw [hI_li, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (lt_trans hi hkhLt)])
      hI_lds hI_acc (Mid i) ?_
    intro stF h1 h2 h3 h4 h5 h6 _ hLdsF hAccF
    exact ⟨h1, h2, h3, h4, h5, congrFun h6 0 |>.trans hI_li, hLdsF, hAccF⟩
  · intro i hi stM ⟨hM_hbm, hM_wx, hM_wy, hM_pt, hM_u, hM_li, hM_lds, hM_acc⟩
    refine hBodyStep trA0 trB0 2 1 0 (2 * i + 1) (2 * i + 2) 2048 6144 0 4096
      (by decide) (by decide) hSmem0_1 hSmem1_1 hSmem0_0 hSmem1_0 (by omega)
      (by omega) (by omega) stM hM_hbm hM_wx hM_wy hM_pt hM_u
      (by rw [hM_li, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (lt_trans hi hkhLt)])
      hM_lds hM_acc _ ?_
    intro stF h1 h2 h3 h4 h5 h6 _ hLdsF hAccF
    refine ⟨h1, h2, h3, h4, h5, ?_, by simpa [show 2 * (i + 1) = 2 * i + 2 by omega] using hLdsF,
      by simpa [show 2 * (i + 1) = 2 * i + 2 by omega] using hAccF⟩
    simp only [bvSetIdx, Nat.zero_mod, congrFun h6 0, hM_li]
    apply BitVec.eq_of_toNat_eq
    simp [BitVec.toNat_add, BitVec.toNat_ofNat]
  · intro stN hInvN
    exact hInvN.2.2.2.2.2.1
  · intro stE ⟨hE_hbm, hE_wx, hE_wy, hE_pt, hE_u, _, hE_lds, hE_acc⟩
    dsimp only [mw64ComputeStage]
    refine hLoad4FragsEnd 0 0 4096 hSmem0_0 hSmem1_0 stE _ ?_
    intro st4 h4_hbm h4_lds h4_wx h4_wy h4_pt h4_u hPres64 hFA0 hFB0 hFA1 hFB1
    have hAcc4 : AccInv (2 * kh) st4 := by
      rcases hE_acc with ⟨a0, a1, a2, a3⟩
      exact ⟨fun w l ele hele => by rw [hPres64 w l _ (by omega)]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hPres64 w l _ (by omega)]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hPres64 w l _ (by omega)]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hPres64 w l _ (by omega)]; exact a3 w l ele hele⟩
    refine hWmma4 (2 * kh) 0 4096 (le_refl _) st4 st4.lds (by rw [h4_lds]; exact hE_lds) hAcc4
      (by intro w l d hd; simpa [h4_lds] using hFA0 w l d hd)
      (by intro w l d hd; simpa [h4_lds] using hFB0 w l d hd)
      (by intro w l d hd; simpa [h4_lds] using hFA1 w l d hd)
      (by intro w l d hd; simpa [h4_lds] using hFB1 w l d hd) _
      (fun _ hFh _ hFw hFy hFp hFu h =>
        ⟨hFh.trans (h4_hbm.trans hE_hbm), hFw.trans (h4_wx.trans hE_wx),
         hFy.trans (h4_wy.trans hE_wy), hFp.trans (h4_pt.trans hE_pt),
         hFu.trans (h4_u.trans hE_u), h⟩)
  · intro stE ⟨hE_hbm, hE_wx, hE_wy, hE_pt, hE_u, hE_acc⟩
    have hWGrow : ∀ (sr sc : Nat) (w : Fin 4), sr < 2 → sc < 2 →
        waveGridRow w.val (mw64LayoutC sr sc) = 2 * (w.val / 2) + sr ∧
        waveGridCol w.val (mw64LayoutC sr sc) = 2 * (w.val % 2) + sc := by
      intro sr sc w _ _; simp [waveGridRow, waveGridCol, mw64LayoutC]
    have hCB_C : ∀ (sr sc : Nat), sr < 2 → sc < 2 →
        ∀ w : Fin 4, 16 * (4 * wgX + waveGridCol w.val (mw64LayoutC sr sc)) + 16 ≤ N := by
      intro sr sc hsr hsc w
      have := (hWGrow sr sc w hsr hsc).2; have := w.isLt; omega
    have hBD_C : ∀ (sr sc : Nat), sr < 2 → sc < 2 →
        ∀ w : Fin 4, 4 * ((16 * (4 * wgY + waveGridRow w.val (mw64LayoutC sr sc)) + 16) * N +
                          (16 * (4 * wgX + waveGridCol w.val (mw64LayoutC sr sc)) + 16)) < 2 ^ 32 := by
      intro sr sc hsr hsc w
      have hr := (hWGrow sr sc w hsr hsc).1; have hc := (hWGrow sr sc w hsr hsc).2; have := w.isLt
      have hmul := Nat.mul_le_mul_right N
        (show 16 * (4 * wgY + waveGridRow w.val (mw64LayoutC sr sc)) + 16 ≤ 64 * wgY + 64 by omega)
      omega
    let W00 (R C : Nat) : Prop := False
    let W01 (R C : Nat) : Prop :=
      ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
        R = 16 * (4 * wgY + waveGridRow w.val (mw64LayoutC 0 0)) + r ∧
        C = 16 * (4 * wgX + waveGridCol w.val (mw64LayoutC 0 0)) + c
    let W10 (R C : Nat) : Prop :=
      W01 R C ∨ ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
        R = 16 * (4 * wgY + waveGridRow w.val (mw64LayoutC 0 1)) + r ∧
        C = 16 * (4 * wgX + waveGridCol w.val (mw64LayoutC 0 1)) + c
    let W11 (R C : Nat) : Prop :=
      W10 R C ∨ ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
        R = 16 * (4 * wgY + waveGridRow w.val (mw64LayoutC 1 0)) + r ∧
        C = 16 * (4 * wgX + waveGridCol w.val (mw64LayoutC 1 0)) + c
    have hDisjSub : ∀ sr1 sc1 sr2 sc2, sr1 < 2 → sc1 < 2 → sr2 < 2 → sc2 < 2 →
        (sr1 ≠ sr2 ∨ sc1 ≠ sc2) →
        ∀ w1 : Fin 4, ∀ r1 c1, r1 < 16 → c1 < 16 →
        ∀ w2 : Fin 4, ∀ r2 c2, r2 < 16 → c2 < 16 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((16 * (4 * wgY + waveGridRow w2.val (mw64LayoutC sr2 sc2)) + r2) * N +
            (16 * (4 * wgX + waveGridCol w2.val (mw64LayoutC sr2 sc2)) + c2))) ≠
          ptrs 2 + BitVec.ofNat 64 (4 * ((16 * (4 * wgY + waveGridRow w1.val (mw64LayoutC sr1 sc1)) + r1) * N +
            (16 * (4 * wgX + waveGridCol w1.val (mw64LayoutC sr1 sc1)) + c1))) := by
      intro sr1 sc1 sr2 sc2 hsr1 hsc1 hsr2 hsc2 hne w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2
      have hCol1 : 16 * (4 * wgX + waveGridCol w1.val (mw64LayoutC sr1 sc1)) + c1 < N := by
        have := hCB_C sr1 sc1 hsr1 hsc1 w1; omega
      have hBnd1 : 4 * ((16 * (4 * wgY + waveGridRow w1.val (mw64LayoutC sr1 sc1)) + r1) * N +
          (16 * (4 * wgX + waveGridCol w1.val (mw64LayoutC sr1 sc1)) + c1)) < 2 ^ 32 := by
        have := hBD_C sr1 sc1 hsr1 hsc1 w1
        have := Nat.mul_le_mul_right N
          (show 16 * (4 * wgY + waveGridRow w1.val (mw64LayoutC sr1 sc1)) + r1 ≤
                16 * (4 * wgY + waveGridRow w1.val (mw64LayoutC sr1 sc1)) + 16 by omega)
        omega
      exact mw_subtile_disj_addr (ptrs 2) wgX wgY N (mw64LayoutC sr2 sc2) (mw64LayoutC sr1 sc1)
        (by simp [mw64LayoutC]) (by simp [mw64LayoutC])
        (by simp only [mw64LayoutC]; exact hne.imp Ne.symm Ne.symm) rfl rfl
        (by simp [mw64LayoutC]; omega) (by simp [mw64LayoutC]; omega)
        (by simp [mw64LayoutC]; omega) (by simp [mw64LayoutC]; omega)
        (hCB_C sr2 sc2 hsr2 hsc2) (hBD_C sr2 sc2 hsr2 hsc2) w1 hr1 hc1 hCol1 hBnd1 w2 r2 c2 hr2 hc2
    let StoreInv (Written : Nat → Nat → Prop) (st' : HWgMatrixState 4) : Prop :=
      st'.wgX = wgX ∧ st'.wgY = wgY ∧ st'.ptrs 2 = ptrs 2 ∧ st'.u32s 1 = stE.u32s 1 ∧
      st'.vregs = stE.vregs ∧
      (∀ R C, Written R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C))) = natToF32Bits (mwTileDotSum Amat BmatT (2 * kh + 1) R C)) ∧
      (∀ a : BitVec 64, (∀ R C, Written R C → ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) → st'.hbm a = hbmInit a)
    refine HWgMatrixExecWP.seq (StoreInv W01) Q (mw_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 1) Amat BmatT
      stE acc00 (by rw [hE_u]) hE_wx hE_wy (by rw [hE_pt]) (mw64LayoutC 0 0) (by decide) (by decide) (by decide)
      (by decide) (by decide) (hCB_C 0 0 (by decide) (by decide)) (hBD_C 0 0 (by decide) (by decide))
      (fun w l ele hele => by
        simp only [HWgMatrixState.readTile, (hWGrow 0 0 w (by decide) (by decide)).1,
          (hWGrow 0 0 w (by decide) (by decide)).2]
        exact hE_acc.1 w l ele hele)
      W00 (fun _ _ h => False.elim h) (fun a _ => hE_hbm ▸ rfl) (fun _ _ h => False.elim h)
      (Q := StoreInv W01)
      (fun _ h1 h2 h3 h4 h5 hPrev hFr =>
        ⟨h1, h2, h3, h4, h5, fun R C hW => hPrev R C (Or.inr hW),
         fun a ha => hFr a (fun R C hW => by rcases hW with hF | hW; exact False.elim hF; exact ha R C hW)⟩)) ?_
    intro st01 ⟨h01_wx, h01_wy, h01_pt, h01_u, h01_vr, h01_pr, h01_fr⟩
    refine HWgMatrixExecWP.seq (StoreInv W10) Q (mw_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 1) Amat BmatT
      st01 acc01 (by rw [h01_u, hE_u]) h01_wx h01_wy h01_pt (mw64LayoutC 0 1) (by decide) (by decide) (by decide)
      (by decide) (by decide) (hCB_C 0 1 (by decide) (by decide)) (hBD_C 0 1 (by decide) (by decide))
      (fun w l ele hele => by
        simp only [HWgMatrixState.readTile, h01_vr, (hWGrow 0 1 w (by decide) (by decide)).1,
          (hWGrow 0 1 w (by decide) (by decide)).2]
        exact hE_acc.2.1 w l ele hele)
      W01 h01_pr h01_fr
      (fun R C ⟨w1, r1, c1, hr1, hc1, hR, hC⟩ _ _ w2 r2 c2 hr2 hc2 => by
        subst hR; subst hC
        exact hDisjSub 0 0 0 1 (by decide) (by decide) (by decide) (by decide) (Or.inr (by decide))
          w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2)
      (Q := StoreInv W10)
      (fun _ h1 h2 h3 h4 h5 hPrev hFr => ⟨h1, h2, h3, h4.trans h01_u, h5.trans h01_vr, hPrev, hFr⟩)) ?_
    intro st10 ⟨h10_wx, h10_wy, h10_pt, h10_u, h10_vr, h10_pr, h10_fr⟩
    refine HWgMatrixExecWP.seq (StoreInv W11) Q (mw_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 1) Amat BmatT
      st10 acc10 (by rw [h10_u, hE_u]) h10_wx h10_wy h10_pt (mw64LayoutC 1 0) (by decide) (by decide) (by decide)
      (by decide) (by decide) (hCB_C 1 0 (by decide) (by decide)) (hBD_C 1 0 (by decide) (by decide))
      (fun w l ele hele => by
        simp only [HWgMatrixState.readTile, h10_vr, (hWGrow 1 0 w (by decide) (by decide)).1,
          (hWGrow 1 0 w (by decide) (by decide)).2]
        exact hE_acc.2.2.1 w l ele hele)
      W10 h10_pr h10_fr
      (fun R C hW => by
        rcases hW with ⟨w1, r1, c1, hr1, hc1, rfl, rfl⟩ | ⟨w1, r1, c1, hr1, hc1, rfl, rfl⟩
        · intro _ _ w2 r2 c2 hr2 hc2
          exact hDisjSub 0 0 1 0 (by decide) (by decide) (by decide) (by decide) (Or.inl (by decide))
            w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2
        · intro _ _ w2 r2 c2 hr2 hc2
          exact hDisjSub 0 1 1 0 (by decide) (by decide) (by decide) (by decide) (Or.inl (by decide))
            w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2)
      (Q := StoreInv W11)
      (fun _ h1 h2 h3 h4 h5 hPrev hFr => ⟨h1, h2, h3, h4.trans h10_u, h5.trans h10_vr, hPrev, hFr⟩)) ?_
    intro st11 ⟨h11_wx, h11_wy, h11_pt, h11_u, h11_vr, h11_pr, h11_fr⟩
    refine mw_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 1) Amat BmatT
      st11 acc11 (by rw [h11_u, hE_u]) h11_wx h11_wy h11_pt (mw64LayoutC 1 1) (by decide) (by decide) (by decide)
      (by decide) (by decide) (hCB_C 1 1 (by decide) (by decide)) (hBD_C 1 1 (by decide) (by decide))
      (fun w l ele hele => by
        simp only [HWgMatrixState.readTile, h11_vr, (hWGrow 1 1 w (by decide) (by decide)).1,
          (hWGrow 1 1 w (by decide) (by decide)).2]
        exact hE_acc.2.2.2 w l ele hele)
      W11 h11_pr h11_fr
      (fun R C hW => by
        rcases hW with (⟨w1, r1, c1, hr1, hc1, rfl, rfl⟩ | ⟨w1, r1, c1, hr1, hc1, rfl, rfl⟩) | ⟨w1, r1, c1, hr1, hc1, rfl, rfl⟩
        · intro _ _ w2 r2 c2 hr2 hc2
          exact hDisjSub 0 0 1 1 (by decide) (by decide) (by decide) (by decide) (Or.inl (by decide))
            w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2
        · intro _ _ w2 r2 c2 hr2 hc2
          exact hDisjSub 0 1 1 1 (by decide) (by decide) (by decide) (by decide) (Or.inl (by decide))
            w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2
        · intro _ _ w2 r2 c2 hr2 hc2
          exact hDisjSub 1 0 1 1 (by decide) (by decide) (by decide) (by decide) (Or.inr (by decide))
            w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2)
      (Q := Q)
      (fun stF _ _ _ _ _ hAll hAllFr => by
        refine ⟨fun r c hr hc => ?_, fun a ha => ?_⟩
        · have hCn : 64 * wgX + c < N := by omega
          have hBnd : 4 * ((64 * wgY + r) * N + (64 * wgX + c)) < 2 ^ 32 := by
            have := Nat.mul_le_mul_right N (show 64 * wgY + r ≤ 64 * wgY + 64 by omega)
            omega
          rw [← mwTileDotSum_eq_sum]
          refine hAll (64 * wgY + r) (64 * wgX + c) ?_ hCn hBnd
          let wRow := r / 32
          let wCol := c / 32
          let w : Fin 4 := ⟨2 * wRow + wCol, by omega⟩
          have hwDiv : w.val / 2 = wRow := by simp [w]; omega
          have hwMod : w.val % 2 = wCol := by simp [w]; omega
          have hr16 : r % 16 < 16 := Nat.mod_lt r (by omega)
          have hc16 : c % 16 < 16 := Nat.mod_lt c (by omega)
          by_cases hsr : (r / 16) % 2 = 0 <;> by_cases hsc : (c / 16) % 2 = 0
          · left; left; left; exact ⟨w, r % 16, c % 16, hr16, hc16,
              by rw [(hWGrow 0 0 w (by decide) (by decide)).1, hwDiv]; omega,
              by rw [(hWGrow 0 0 w (by decide) (by decide)).2, hwMod]; omega⟩
          · left; left; right; exact ⟨w, r % 16, c % 16, hr16, hc16,
              by rw [(hWGrow 0 1 w (by decide) (by decide)).1, hwDiv]; omega,
              by rw [(hWGrow 0 1 w (by decide) (by decide)).2, hwMod]; omega⟩
          · left; right; exact ⟨w, r % 16, c % 16, hr16, hc16,
              by rw [(hWGrow 1 0 w (by decide) (by decide)).1, hwDiv]; omega,
              by rw [(hWGrow 1 0 w (by decide) (by decide)).2, hwMod]; omega⟩
          · right; exact ⟨w, r % 16, c % 16, hr16, hc16,
              by rw [(hWGrow 1 1 w (by decide) (by decide)).1, hwDiv]; omega,
              by rw [(hWGrow 1 1 w (by decide) (by decide)).2, hwMod]; omega⟩
        · refine hAllFr a (fun R C hW => ?_)
          have hFromSub : ∀ sr sc, sr < 2 → sc < 2 → ∀ w : Fin 4, ∀ r c, r < 16 → c < 16 →
              R = 16 * (4 * wgY + waveGridRow w.val (mw64LayoutC sr sc)) + r →
              C = 16 * (4 * wgX + waveGridCol w.val (mw64LayoutC sr sc)) + c →
              ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a := by
            intro sr sc hsr hsc w r c hr hc hR hC
            have := (hWGrow sr sc w hsr hsc).1
            have := (hWGrow sr sc w hsr hsc).2
            have := w.isLt
            subst hR; subst hC
            simpa [show 16 * (4 * wgY + waveGridRow w.val (mw64LayoutC sr sc)) + r =
                64 * wgY + (16 * (2 * (w.val / 2) + sr) + r) by omega,
              show 16 * (4 * wgX + waveGridCol w.val (mw64LayoutC sr sc)) + c =
                64 * wgX + (16 * (2 * (w.val % 2) + sc) + c) by omega] using
              ha (16 * (2 * (w.val / 2) + sr) + r) (16 * (2 * (w.val % 2) + sc) + c) (by omega) (by omega)
          rcases hW with ((⟨w, r, c, hr, hc, hR, hC⟩ | ⟨w, r, c, hr, hc, hR, hC⟩) | ⟨w, r, c, hr, hc, hR, hC⟩) | ⟨w, r, c, hr, hc, hR, hC⟩
          · exact hFromSub 0 0 (by decide) (by decide) w r c hr hc hR hC
          · exact hFromSub 0 1 (by decide) (by decide) w r c hr hc hR hC
          · exact hFromSub 1 0 (by decide) (by decide) w r c hr hc hR hC
          · exact hFromSub 1 1 (by decide) (by decide) w r c hr hc hR hC)

/-- **Bit-exact 4-Wave `64×64×16` WMMA Double-Buffered GEMM End-to-End Theorem**:
Proves under schedule-universal `BvWgExec` (all `4!` wave interleavings of 4 waves × 32 lanes):
1. Every entry `(R, C)` inside the `64×64` CTA C-tile equals exact FP32 dot product over `K`.
2. Every address outside the CTA's `64×64` C-tile preserves `hbmInit` unchanged. -/
theorem multiWaveWmmaGemm64Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm64Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 64 → k < 16 * (2 * (u32s 2).toNat + 1) → Amat (64 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 64 → k < 16 * (2 * (u32s 2).toNat + 1) → BmatT (64 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 64 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((64 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (64 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (64 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 64 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((64 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (64 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (64 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 64 → c < 64 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
        Amat (64 * wgY + r) k.val * BmatT (64 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((64 * wgY + 64) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((64 * wgX + 64) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN64 : 64 * wgX + 64 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((64 * wgY + 64) * (u32s 1).toNat + (64 * wgX + 64)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec multiWaveWmmaGemm64Rdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 multiWaveWmmaGemm64Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 64 → c < 64 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * (u32s 1).toNat + (64 * wgX + c)))) =
          natToF32Bits
            (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
              Amat (64 * wgY + r) k.val * BmatT (64 * wgX + c) k.val)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 64 → c < 64 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * (u32s 1).toNat + (64 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hExec, _, hHbmEq, _, _, hQF⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp multiWaveWmmaGemm64Rdna3HK multiWaveWmmaGemm64Rdna3Verified
      rfl multiWaveWmmaGemm64Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      (multiWaveWmmaGemm64Rdna3_execWP ptrs u32s hbmInit wgX wgY Amat BmatT hA_lt hB_lt
        hInitA hInitB hTotLt hBoundA hBoundB hN64 hBoundC)
  exact ⟨stF, hExec, hHbmEq ▸ hQF.1, fun a ha => hHbmEq ▸ hQF.2 a ha⟩

-- ===========================================================================
-- 3. Bit-Exact End-to-End HBM Refinement (`128×128×16` 8-Wave GEMM)
-- ===========================================================================

private lemma mw128_wmma_frag_step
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
    (sr sc : Nat) (hsr : sr < 4) (hsc : sc < 2) (w : Fin 8)
    (hRegA : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragA + d) =
        if d < 4 then lds (offA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 0 l + 4 * d)
        else lds (offA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 1 l + 4 * (d - 4)))
    (hRegB : ∀ l : Fin 32, ∀ d < 8,
      vregs l (tileRegBase fragB + d) =
        if d < 4 then lds (offB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 0 l + 4 * d)
        else lds (offB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 1 l + 4 * (d - 4)))
    (l : Fin 32) (ele : Nat) (hele : ele < 8)
    (hAccPrev : vregs l (tileRegBase acc + ele) =
      natToF32Bits (mwTileDotSum Amat BmatT kTile
        (16 * (8 * wgY + (4 * (w.val / 4) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (2 * (w.val % 4) + sc)) + wmmaColOf l)))
    (hTot : mwTileDotSum Amat BmatT (kTile + 1)
        (16 * (8 * wgY + (4 * (w.val / 4) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (2 * (w.val % 4) + sc)) + wmmaColOf l) < 2 ^ 24)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    wmmaTileStep vregs fragA fragB acc l ele =
      natToF32Bits (mwTileDotSum Amat BmatT (kTile + 1)
        (16 * (8 * wgY + (4 * (w.val / 4) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (2 * (w.val % 4) + sc)) + wmmaColOf l)) := by
  have hwLt := w.isLt
  have hRow16 : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
  have hCol16 : wmmaColOf l < 16 := by simp [wmmaColOf]; exact Nat.mod_lt _ (by omega)
  have haIdxLt : 4 * (w.val / 4) + sr < 8 := by omega
  have hbIdxLt : 2 * (w.val % 4) + sc < 8 := by omega
  let wA : Fin 8 := ⟨4 * (w.val / 4) + sr, haIdxLt⟩
  let wB : Fin 8 := ⟨2 * (w.val % 4) + sc, hbIdxLt⟩
  have hTotalNat :
      mwTileDotSum Amat BmatT kTile
          (16 * (8 * wgY + wA.val) + wmmaRowOf l ele)
          (16 * (8 * wgX + wB.val) + wmmaColOf l) +
        (List.finRange 16).foldl (fun s k =>
          s + Amat (16 * (8 * wgY + wA.val) + wmmaRowOf l ele) (16 * kTile + k.val) *
              BmatT (16 * (8 * wgX + wB.val) + wmmaColOf l) (16 * kTile + k.val)) 0 < 2 ^ 24 := by
    rw [← mwTileDotSum_succ]; exact hTot
  rw [wmmaStep_nat_acc vregs fragA fragB acc l ele
        (fun k => Amat (16 * (8 * wgY + wA.val) + wmmaRowOf l ele) (16 * kTile + k.val))
        (fun k => BmatT (16 * (8 * wgX + wB.val) + wmmaColOf l) (16 * kTile + k.val))
        (mwTileDotSum Amat BmatT kTile
          (16 * (8 * wgY + wA.val) + wmmaRowOf l ele)
          (16 * (8 * wgX + wB.val) + wmmaColOf l)),
      ← mwTileDotSum_succ]
  · intro k
    have hk2 : 16 * (8 * wgY + wA.val) + wmmaRowOf l ele = 128 * wgY + (16 * wA.val + wmmaRowOf l ele) := by ring
    rw [hk2]; exact hA_lt _ _ (by omega) (by omega)
  · intro k
    have hk2 : 16 * (8 * wgX + wB.val) + wmmaColOf l = 128 * wgX + (16 * wB.val + wmmaColOf l) := by ring
    rw [hk2]; exact hB_lt _ _ (by omega) (by omega)
  · intro k
    exact loadFromSmem_wg_extractBf16 hbmInit ptrA (8 * wgY + wA.val) kTile K Amat
      (fun r j hr _ hj1 => by
        have hEq : 16 * (8 * wgY + wA.val) + r = 128 * wgY + (16 * wA.val + r) := by ring
        rw [hEq]
        exact hInitA _ j (by omega) (by omega))
      lds offA wA.val (hLdsA wA) vregs fragA hFA hRegA (wmmaRowOf l ele) hRow16 k
  · intro k
    exact loadFromSmem_wg_extractBf16 hbmInit ptrB (8 * wgX + wB.val) kTile K BmatT
      (fun c j hc _ hj1 => by
        have hEq : 16 * (8 * wgX + wB.val) + c = 128 * wgX + (16 * wB.val + c) := by ring
        rw [hEq]
        exact hInitB _ j (by omega) (by omega))
      lds offB wB.val (hLdsB wB) vregs fragB hFB hRegB (wmmaColOf l) hCol16 k
  · exact hAccPrev
  · exact hTotalNat

/-- **Workgroup-Level `HWgMatrixExecWP` Specification for 8-Wave `128×128×16` WMMA GEMM**:
Reusable across both barrier-epoch `BvWgExec` and asynchronous multi-queue `vk.emitted`
`InflightFtRun`. -/
theorem multiWaveWmmaGemm128Rdna3_execWP
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 128 → k < 16 * (2 * (u32s 2).toNat + 1) → Amat (128 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 128 → k < 16 * (2 * (u32s 2).toNat + 1) → BmatT (128 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (128 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (128 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (128 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (128 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 128 → c < 128 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
        Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 multiWaveWmmaGemm128Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims multiWaveWmmaGemm128Rdna3HK.u32Params u32s
          multiWaveWmmaGemm128Rdna3HK.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 }
      (fun stF =>
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            natToF32Bits
              (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
                Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a)) := by
  set K := (u32s 0).toNat
  set N := (u32s 1).toNat
  set kh := (u32s 2).toNat
  have hkhLt : kh < 2 ^ 32 := BitVec.isLt (u32s 2)
  have hTotLt' : ∀ r c, r < 128 → c < 128 →
      mwTileDotSum Amat BmatT (2 * kh + 1) (128 * wgY + r) (128 * wgX + c) < 2 ^ 24 := by
    intro r c hr hc
    rw [mwTileDotSum_eq_sum]
    exact hTotLt r c hr hc
  let trA0 : TileReg := .vec 0 4
  let trB0 : TileReg := .vec 1 4
  let trA1 : TileReg := .vec 2 4
  let trB1 : TileReg := .vec 3 4
  let fragA0 : TileReg := .vec 4 8
  let fragB0 : TileReg := .vec 6 8
  let fragA1 : TileReg := .vec 8 8
  let fragB1 : TileReg := .vec 10 8
  let acc00 : TileReg := .acc 6 8
  let acc01 : TileReg := .acc 7 8
  let acc10 : TileReg := .acc 8 8
  let acc11 : TileReg := .acc 9 8
  let acc20 : TileReg := .acc 10 8
  let acc21 : TileReg := .acc 11 8
  let acc30 : TileReg := .acc 12 8
  let acc31 : TileReg := .acc 13 8
  let AccTileOk (acc : TileReg) (sr sc m : Nat) (st : HWgMatrixState 8) : Prop :=
    ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8,
      st.vregs w l (tileRegBase acc + ele) =
        natToF32Bits (mwTileDotSum Amat BmatT m
          (16 * (8 * wgY + (4 * (w.val / 4) + sr)) + wmmaRowOf l ele)
          (16 * (8 * wgX + (2 * (w.val % 4) + sc)) + wmmaColOf l))
  let AccInv (m : Nat) (st : HWgMatrixState 8) : Prop :=
    AccTileOk acc00 0 0 m st ∧ AccTileOk acc01 0 1 m st ∧
    AccTileOk acc10 1 0 m st ∧ AccTileOk acc11 1 1 m st ∧
    AccTileOk acc20 2 0 m st ∧ AccTileOk acc21 2 1 m st ∧
    AccTileOk acc30 3 0 m st ∧ AccTileOk acc31 3 1 m st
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
    AccInv (2 * i) st
  let Mid : Nat → HWgMatrixState 8 → Prop := fun i st =>
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧
    LdsStageOk 4096 12288 (2 * i + 1) st.lds ∧
    AccInv (2 * i + 1) st
  let Q : HWgMatrixState 8 → Prop := fun stF =>
    (∀ r c : Nat, r < 128 → c < 128 →
      stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c)))) =
        natToF32Bits
          (∑ k : Fin (16 * (2 * kh + 1)),
            Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val)) ∧
    (∀ a : BitVec 64,
      (∀ r c : Nat, r < 128 → c < 128 →
        ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c))) ≠ a) →
      stF.hbm a = hbmInit a)
  have hSmem0_0 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset 0 = 0 := by decide
  have hSmem0_1 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset 1 = 4096 := by decide
  have hSmem1_0 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset 0 = 8192 := by decide
  have hSmem1_1 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset 1 = 12288 := by decide
  have htb0 : tileRegBase trA0 = 8 := by decide
  have htb1 : tileRegBase trB0 = 12 := by decide
  have htb2 : tileRegBase trA1 = 16 := by decide
  have htb3 : tileRegBase trB1 = 20 := by decide
  have htb4 : tileRegBase fragA0 = 24 := by decide
  have htb6 : tileRegBase fragB0 = 32 := by decide
  have htb8 : tileRegBase fragA1 = 40 := by decide
  have htb10 : tileRegBase fragB1 = 48 := by decide
  have hta00 : tileRegBase acc00 = 64 := by decide
  have hta01 : tileRegBase acc01 = 72 := by decide
  have hta10 : tileRegBase acc10 = 80 := by decide
  have hta11 : tileRegBase acc11 = 88 := by decide
  have hta20 : tileRegBase acc20 = 96 := by decide
  have hta21 : tileRegBase acc21 = 104 := by decide
  have hta30 : tileRegBase acc30 = 112 := by decide
  have hta31 : tileRegBase acc31 = 120 := by decide
  have hBoundA' : ∀ (w : Fin 8) (kt : Nat), kt ≤ 2 * kh →
      2 * ((16 * (8 * wgY + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32 := by
    intro w kt hkt
    have := w.isLt
    have hmul := Nat.mul_le_mul_right K (show 16 * (8 * wgY + w.val) + 16 ≤ 128 * wgY + 128 by omega)
    omega
  have hBoundB' : ∀ (w : Fin 8) (kt : Nat), kt ≤ 2 * kh →
      2 * ((16 * (8 * wgX + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32 := by
    intro w kt hkt
    have := w.isLt
    have hmul := Nat.mul_le_mul_right K (show 16 * (8 * wgX + w.val) + 16 ≤ 128 * wgX + 128 by omega)
    omega
  have hSelRow8 : ∀ (w : Fin 8) (sr : Nat),
      evalSmemWaveSel w.val (.waveRow 2 4 sr) = 4 * (w.val / 4) + sr := by
    intro w sr
    have hSh : ∀ x : Fin 8, x.val >>> 2 = x.val / 4 := by decide
    simp only [evalSmemWaveSel, hSh w]; omega
  have hSelCol8 : ∀ (w : Fin 8) (sc : Nat),
      evalSmemWaveSel w.val (.waveCol 3 2 sc) = 2 * (w.val % 4) + sc := by
    intro w sc
    have hAn : ∀ x : Fin 8, x.val &&& 3 = x.val % 4 := by decide
    simp only [evalSmemWaveSel, hAn w]; omega
  have hLoad4FragsSeq : ∀ (stageComp offA offB : Nat) (rest : HStmt),
      (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageComp = offA →
      (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageComp = offB →
      ∀ (st0 : HWgMatrixState 8) (P : HWgMatrixState 8 → Prop),
      (∀ st4 : HWgMatrixState 8,
        st4.hbm = st0.hbm → st4.lds = st0.lds → st4.wgX = st0.wgX → st4.wgY = st0.wgY →
        st4.ptrs = st0.ptrs → st4.u32s = st0.u32s →
        st4.loopIters = st0.loopIters → st4.loopLims = st0.loopLims →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, r < 24 ∨ 64 ≤ r → st4.vregs w l r = st0.vregs w l r) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA0 + d) =
          if d < 4 then st0.lds (offA + 512 * (4 * (w.val / 4) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (4 * (w.val / 4) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB0 + d) =
          if d < 4 then st0.lds (offB + 512 * (2 * (w.val % 4) + 0) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (2 * (w.val % 4) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragA1 + d) =
          if d < 4 then st0.lds (offA + 512 * (4 * (w.val / 4) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offA + 512 * (4 * (w.val / 4) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4.vregs w l (tileRegBase fragB1 + d) =
          if d < 4 then st0.lds (offB + 512 * (2 * (w.val % 4) + 1) + matSmemFragOff 0 l + 4 * d)
          else st0.lds (offB + 512 * (2 * (w.val % 4) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
        HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 rest st4 P) →
      HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
        (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 2 4 0))
        (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 3 2 0))
        (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 2 4 1))
        (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 3 2 1)) rest)))) st0 P := by
    intro stageComp offA offB rest hSA hSB st0 P hCont
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 2 4 0) st0 rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 3 2 0) _ rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 2 4 1) _ rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 3 2 1) _ rfl) ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_ ?_ ?_ ?_
    · intro w l r hr
      dsimp only
      rcases hr with hr | hr
      · rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega)]
      · rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128Rdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSA, hSelRow8 w 0]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128Rdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSB, hSelCol8 w 0]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128Rdna3HK]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSA, hSelRow8 w 1]
    · intro w l d hd
      dsimp only [multiWaveWmmaGemm128Rdna3HK]
      rw [hWriteSpan_in _ l hd, hSB, hSelCol8 w 1]
  have hTileBound : ∀ (w : Fin 8) (sr sc : Nat) (l : Fin 32) (ele : Nat),
      sr < 4 → sc < 2 → ele < 8 → ∀ m ≤ 2 * kh + 1,
      mwTileDotSum Amat BmatT m
        (16 * (8 * wgY + (4 * (w.val / 4) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (2 * (w.val % 4) + sc)) + wmmaColOf l) < 2 ^ 24 := by
    intro w sr sc l ele hsr hsc hele m hm
    have hw := w.isLt
    have hr128 : 16 * (4 * (w.val / 4) + sr) + wmmaRowOf l ele < 128 := by
      simp [wmmaRowOf]; have := l.isLt; omega
    have hc128 : 16 * (2 * (w.val % 4) + sc) + wmmaColOf l < 128 := by
      simp [wmmaColOf]; have := Nat.mod_lt l.val (by decide : 0 < 16); omega
    have hRowEq : 16 * (8 * wgY + (4 * (w.val / 4) + sr)) + wmmaRowOf l ele =
        128 * wgY + (16 * (4 * (w.val / 4) + sr) + wmmaRowOf l ele) := by ring
    have hColEq : 16 * (8 * wgX + (2 * (w.val % 4) + sc)) + wmmaColOf l =
        128 * wgX + (16 * (2 * (w.val % 4) + sc) + wmmaColOf l) := by ring
    rw [hRowEq, hColEq]
    exact lt_of_le_of_lt (mwTileDotSum_le_mono Amat BmatT m (2 * kh + 1) _ _ hm) (hTotLt' _ _ hr128 hc128)
  have hContractOneSeq : ∀ (fragA fragB acc : TileReg) (sr sc kComp offA offB : Nat) (rest : HStmt),
      ¬fragA.isAccum ∧ fragA.id < 40 → ¬fragB.isAccum ∧ fragB.id < 40 →
      sr < 4 → sc < 2 → kComp ≤ 2 * kh →
      ∀ (stC : HWgMatrixState 8) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragA + d) =
        if d < 4 then ldsSnap (offA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragB + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) →
      AccTileOk acc sr sc kComp stC →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ stN : HWgMatrixState 8,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s →
        stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        AccTileOk acc sr sc (kComp + 1) stN →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat,
          r < tileRegBase acc ∨ tileRegBase acc + 8 ≤ r → stN.vregs w l r = stC.vregs w l r) →
        HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 rest stN P) →
      HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
        (.seq (.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16)) rest) stC P := by
    intro fragA fragB acc sr sc kComp offA offB rest hFAok hFBok hsr hsc hkLe stC ldsSnap ⟨hLA, hLB⟩ hFA hFB hAcc P hCont
    refine HWgMatrixExecWP.seq (· = _) P
      (HWgMatrixExecWP.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16) stC rfl) ?_
    intro _ hEq; rw [hEq]
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · intro w l ele hele
      dsimp only
      rw [hWriteSpan_in _ l hele]
      exact mw128_wmma_frag_step hbmInit (ptrs 0) (ptrs 1) wgX wgY kComp K (16 * (2 * kh + 1)) Amat BmatT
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
      sr < 4 → sc < 2 → kComp ≤ 2 * kh →
      ∀ (stC : HWgMatrixState 8) (ldsSnap : Nat → BitVec 32),
      LdsStageOk offA offB kComp ldsSnap →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragA + d) =
        if d < 4 then ldsSnap (offA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, stC.vregs w l (tileRegBase fragB + d) =
        if d < 4 then ldsSnap (offB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 0 l + 4 * d)
        else ldsSnap (offB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) →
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
      HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
        (.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16)) stC P := by
    intro fragA fragB acc sr sc kComp offA offB hFAok hFBok hsr hsc hkLe stC ldsSnap ⟨hLA, hLB⟩ hFA hFB hAcc P hCont
    refine HWgMatrixExecWP.tileContract acc fragA fragB acc (.wmmaBf16 16 16 16) stC ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · intro w l ele hele
      dsimp only
      rw [hWriteSpan_in _ l hele]
      exact mw128_wmma_frag_step hbmInit (ptrs 0) (ptrs 1) wgX wgY kComp K (16 * (2 * kh + 1)) Amat BmatT
        hA_lt hB_lt (by omega) hInitA hInitB ldsSnap offA offB hLA hLB (stC.vregs w) fragA fragB acc
        hFAok hFBok sr sc hsr hsc w (hFA w) (hFB w) l ele hele (hAcc w l ele hele)
        (hTileBound w sr sc l ele hsr hsc hele (kComp + 1) (by omega))
    · intro w l r hr
      dsimp only
      rcases hr with hr | hr
      · exact hWriteSpan_lt _ l hr
      · exact hWriteSpan_ge _ l hr
  have hTail8 : ∀ (stageComp kComp offA offB : Nat),
      (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageComp = offA →
      (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageComp = offB →
      kComp ≤ 2 * kh →
      ∀ (stW : HWgMatrixState 8),
      LdsStageOk offA offB kComp stW.lds →
      AccInv kComp stW →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragA0 + d) =
        if d < 4 then stW.lds (offA + 512 * (4 * (w.val / 4) + 0) + matSmemFragOff 0 l + 4 * d)
        else stW.lds (offA + 512 * (4 * (w.val / 4) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragB0 + d) =
        if d < 4 then stW.lds (offB + 512 * (2 * (w.val % 4) + 0) + matSmemFragOff 0 l + 4 * d)
        else stW.lds (offB + 512 * (2 * (w.val % 4) + 0) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragA1 + d) =
        if d < 4 then stW.lds (offA + 512 * (4 * (w.val / 4) + 1) + matSmemFragOff 0 l + 4 * d)
        else stW.lds (offA + 512 * (4 * (w.val / 4) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      (∀ w l d, d < 8 → stW.vregs w l (tileRegBase fragB1 + d) =
        if d < 4 then stW.lds (offB + 512 * (2 * (w.val % 4) + 1) + matSmemFragOff 0 l + 4 * d)
        else stW.lds (offB + 512 * (2 * (w.val % 4) + 1) + matSmemFragOff 1 l + 4 * (d - 4))) →
      HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
        (mw128ComputeTail stageComp fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31)
        stW (fun stF => stF.hbm = stW.hbm ∧ stF.lds = stW.lds ∧ stF.wgX = stW.wgX ∧ stF.wgY = stW.wgY ∧
          stF.ptrs = stW.ptrs ∧ stF.u32s = stW.u32s ∧ stF.loopIters = stW.loopIters ∧ stF.loopLims = stW.loopLims ∧
          AccInv (kComp + 1) stF) := by
    intro stageComp kComp offA offB hSC0 hSC1 hkLe stW hLS ⟨h00, h01, h10, h11, h20, h21, h30, h31⟩ hFA0 hFB0 hFA1 hFB1
    dsimp only [mw128ComputeTail]
    refine hContractOneSeq fragA0 fragB0 acc00 0 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe stW stW.lds hLS hFA0 hFB0 h00 _ ?_
    intro st1 h1_hb h1_ld h1_wx h1_wy h1_pt h1_u h1_li h1_ll h00_1 hPres1
    refine hContractOneSeq fragA0 fragB1 acc01 0 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st1 stW.lds hLS
      (fun w l d hd => by rw [hPres1 w l _ (Or.inl (by omega))]; exact hFA0 w l d hd)
      (fun w l d hd => by rw [hPres1 w l _ (Or.inl (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hPres1 w l _ (Or.inr (by omega))]; exact h01 w l ele hele) _ ?_
    intro st2 h2_hb h2_ld h2_wx h2_wy h2_pt h2_u h2_li h2_ll h01_2 hPres2
    refine hContractOneSeq fragA1 fragB0 acc10 1 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st2 stW.lds hLS
      (fun w l d hd => by rw [hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFB0 w l d hd)
      (fun w l ele hele => by rw [hPres2 w l _ (Or.inr (by omega)), hPres1 w l _ (Or.inr (by omega))]; exact h10 w l ele hele) _ ?_
    intro st3 h3_hb h3_ld h3_wx h3_wy h3_pt h3_u h3_li h3_ll h10_3 hPres3
    refine hContractOneSeq fragA1 fragB1 acc11 1 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st3 stW.lds hLS
      (fun w l d hd => by rw [hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFA1 w l d hd)
      (fun w l d hd => by rw [hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega)), hPres1 w l _ (Or.inl (by omega))]; exact hFB1 w l d hd)
      (fun w l ele hele => by rw [hPres3 w l _ (Or.inr (by omega)), hPres2 w l _ (Or.inr (by omega)), hPres1 w l _ (Or.inr (by omega))]; exact h11 w l ele hele) _ ?_
    intro st4 h4_hb h4_ld h4_wx h4_wy h4_pt h4_u h4_li h4_ll h11_4 hPres4
    have hPresFirst4_lt64 : ∀ r, r < 64 → ∀ w l, st4.vregs w l r = stW.vregs w l r := by
      intro r hr w l
      rw [hPres4 w l r (Or.inl (by omega)), hPres3 w l r (Or.inl (by omega)),
          hPres2 w l r (Or.inl (by omega)), hPres1 w l r (Or.inl (by omega))]
    have hPresFirst4_ge96 : ∀ r, 96 ≤ r → ∀ w l, st4.vregs w l r = stW.vregs w l r := by
      intro r hr w l
      rw [hPres4 w l r (Or.inr (by omega)), hPres3 w l r (Or.inr (by omega)),
          hPres2 w l r (Or.inr (by omega)), hPres1 w l r (Or.inr (by omega))]
    have hMidLds : st4.lds = stW.lds := by rw [h4_ld, h3_ld, h2_ld, h1_ld]
    have hLoad2FragsASeq : ∀ (rest : HStmt) (stA : HWgMatrixState 8) (P : HWgMatrixState 8 → Prop),
        (∀ st4L : HWgMatrixState 8,
          st4L.hbm = stA.hbm → st4L.lds = stA.lds → st4L.wgX = stA.wgX → st4L.wgY = stA.wgY →
          st4L.ptrs = stA.ptrs → st4L.u32s = stA.u32s →
          st4L.loopIters = stA.loopIters → st4L.loopLims = stA.loopLims →
          (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, (32 ≤ r ∧ r < 40) ∨ 48 ≤ r → st4L.vregs w l r = stA.vregs w l r) →
          (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4L.vregs w l (tileRegBase fragA0 + d) =
            if d < 4 then stA.lds (offA + 512 * (4 * (w.val / 4) + 2) + matSmemFragOff 0 l + 4 * d)
            else stA.lds (offA + 512 * (4 * (w.val / 4) + 2) + matSmemFragOff 1 l + 4 * (d - 4))) →
          (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4L.vregs w l (tileRegBase fragA1 + d) =
            if d < 4 then stA.lds (offA + 512 * (4 * (w.val / 4) + 3) + matSmemFragOff 0 l + 4 * d)
            else stA.lds (offA + 512 * (4 * (w.val / 4) + 3) + matSmemFragOff 1 l + 4 * (d - 4))) →
          HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 rest st4L P) →
        HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
          (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 2 4 2))
          (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 2 4 3)) rest)) stA P := by
      intro rest stA P hCont
      refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 2 4 2) stA rfl) ?_
      refine wg_seq_let (HWgMatrixExecWP.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 2 4 3) _ rfl) ?_
      refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_ ?_
      · intro w l r hr
        dsimp only
        rcases hr with ⟨hr1, hr2⟩ | hr
        · rw [hWriteSpan_lt _ l (by omega), hWriteSpan_ge _ l (by omega)]
        · rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]
      · intro w l d hd
        dsimp only [multiWaveWmmaGemm128Rdna3HK]
        rw [hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hSC0, hSelRow8 w 2]
      · intro w l d hd
        dsimp only [multiWaveWmmaGemm128Rdna3HK]
        rw [hWriteSpan_in _ l hd, hSC0, hSelRow8 w 3]
    refine hLoad2FragsASeq _ st4 _ ?_
    intro st4L hL_hb hL_ld hL_wx hL_wy hL_pt hL_u hL_li hL_ll hPresL hFA0' hFA1'
    have hFA0L : ∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4L.vregs w l (tileRegBase fragA0 + d) =
        if d < 4 then stW.lds (offA + 512 * (4 * (w.val / 4) + 2) + matSmemFragOff 0 l + 4 * d)
        else stW.lds (offA + 512 * (4 * (w.val / 4) + 2) + matSmemFragOff 1 l + 4 * (d - 4)) := by
      intro w l d hd; rw [hFA0' w l d hd, hMidLds]
    have hFA1L : ∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 8, st4L.vregs w l (tileRegBase fragA1 + d) =
        if d < 4 then stW.lds (offA + 512 * (4 * (w.val / 4) + 3) + matSmemFragOff 0 l + 4 * d)
        else stW.lds (offA + 512 * (4 * (w.val / 4) + 3) + matSmemFragOff 1 l + 4 * (d - 4)) := by
      intro w l d hd; rw [hFA1' w l d hd, hMidLds]
    refine hContractOneSeq fragA0 fragB0 acc20 2 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st4L stW.lds hLS hFA0L
      (fun w l d hd => by
        rw [hPresL w l _ (Or.inl (by omega)), hPresFirst4_lt64 _ (by omega) w l]; exact hFB0 w l d hd)
      (fun w l ele hele => by
        rw [hPresL w l _ (Or.inr (by omega)), hPresFirst4_ge96 _ (by omega) w l]; exact h20 w l ele hele) _ ?_
    intro st5 h5_hb h5_ld h5_wx h5_wy h5_pt h5_u h5_li h5_ll h20_5 hPres5
    refine hContractOneSeq fragA0 fragB1 acc21 2 1 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st5 stW.lds hLS
      (fun w l d hd => by rw [hPres5 w l _ (Or.inl (by omega))]; exact hFA0L w l d hd)
      (fun w l d hd => by
        rw [hPres5 w l _ (Or.inl (by omega)), hPresL w l _ (Or.inr (by omega)), hPresFirst4_lt64 _ (by omega) w l]
        exact hFB1 w l d hd)
      (fun w l ele hele => by
        rw [hPres5 w l _ (Or.inr (by omega)), hPresL w l _ (Or.inr (by omega)), hPresFirst4_ge96 _ (by omega) w l]
        exact h21 w l ele hele) _ ?_
    intro st6 h6_hb h6_ld h6_wx h6_wy h6_pt h6_u h6_li h6_ll h21_6 hPres6
    refine hContractOneSeq fragA1 fragB0 acc30 3 0 kComp offA offB _
      (by decide) (by decide) (by omega) (by omega) hkLe st6 stW.lds hLS
      (fun w l d hd => by rw [hPres6 w l _ (Or.inl (by omega)), hPres5 w l _ (Or.inl (by omega))]; exact hFA1L w l d hd)
      (fun w l d hd => by
        rw [hPres6 w l _ (Or.inl (by omega)), hPres5 w l _ (Or.inl (by omega)), hPresL w l _ (Or.inl (by omega)),
            hPresFirst4_lt64 _ (by omega) w l]
        exact hFB0 w l d hd)
      (fun w l ele hele => by
        rw [hPres6 w l _ (Or.inr (by omega)), hPres5 w l _ (Or.inr (by omega)), hPresL w l _ (Or.inr (by omega)),
            hPresFirst4_ge96 _ (by omega) w l]
        exact h30 w l ele hele) _ ?_
    intro st7 h7_hb h7_ld h7_wx h7_wy h7_pt h7_u h7_li h7_ll h30_7 hPres7
    refine hContractOneEnd fragA1 fragB1 acc31 3 1 kComp offA offB
      (by decide) (by decide) (by omega) (by omega) hkLe st7 stW.lds hLS
      (fun w l d hd => by rw [hPres7 w l _ (Or.inl (by omega)), hPres6 w l _ (Or.inl (by omega)), hPres5 w l _ (Or.inl (by omega))]; exact hFA1L w l d hd)
      (fun w l d hd => by
        rw [hPres7 w l _ (Or.inl (by omega)), hPres6 w l _ (Or.inl (by omega)), hPres5 w l _ (Or.inl (by omega)),
            hPresL w l _ (Or.inr (by omega)), hPresFirst4_lt64 _ (by omega) w l]
        exact hFB1 w l d hd)
      (fun w l ele hele => by
        rw [hPres7 w l _ (Or.inr (by omega)), hPres6 w l _ (Or.inr (by omega)), hPres5 w l _ (Or.inr (by omega)),
            hPresL w l _ (Or.inr (by omega)), hPresFirst4_ge96 _ (by omega) w l]
        exact h31 w l ele hele) _ ?_
    intro st8 h8_hb h8_ld h8_wx h8_wy h8_pt h8_u h8_li h8_ll h31_8 hPres8
    have hPre04_ge64 : ∀ r, 64 ≤ r → r < 96 → ∀ w l, st7.vregs w l r = st4.vregs w l r := by
      intro r hr1 hr2 w l
      rw [hPres7 w l r (Or.inl (by omega)), hPres6 w l r (Or.inl (by omega)), hPres5 w l r (Or.inl (by omega)),
          hPresL w l r (Or.inr (by omega))]
    refine ⟨by rw [h8_hb, h7_hb, h6_hb, h5_hb, hL_hb, h4_hb, h3_hb, h2_hb, h1_hb],
      by rw [h8_ld, h7_ld, h6_ld, h5_ld, hL_ld, hMidLds],
      by rw [h8_wx, h7_wx, h6_wx, h5_wx, hL_wx, h4_wx, h3_wx, h2_wx, h1_wx],
      by rw [h8_wy, h7_wy, h6_wy, h5_wy, hL_wy, h4_wy, h3_wy, h2_wy, h1_wy],
      by rw [h8_pt, h7_pt, h6_pt, h5_pt, hL_pt, h4_pt, h3_pt, h2_pt, h1_pt],
      by rw [h8_u, h7_u, h6_u, h5_u, hL_u, h4_u, h3_u, h2_u, h1_u],
      by rw [h8_li, h7_li, h6_li, h5_li, hL_li, h4_li, h3_li, h2_li, h1_li],
      by rw [h8_ll, h7_ll, h6_ll, h5_ll, hL_ll, h4_ll, h3_ll, h2_ll, h1_ll],
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, h31_8⟩
    · intro w l ele hele; rw [hPres8 w l _ (Or.inl (by omega)), hPre04_ge64 _ (by omega) (by omega) w l, hPres4 w l _ (Or.inl (by omega)), hPres3 w l _ (Or.inl (by omega)), hPres2 w l _ (Or.inl (by omega))]; exact h00_1 w l ele hele
    · intro w l ele hele; rw [hPres8 w l _ (Or.inl (by omega)), hPre04_ge64 _ (by omega) (by omega) w l, hPres4 w l _ (Or.inl (by omega)), hPres3 w l _ (Or.inl (by omega))]; exact h01_2 w l ele hele
    · intro w l ele hele; rw [hPres8 w l _ (Or.inl (by omega)), hPre04_ge64 _ (by omega) (by omega) w l, hPres4 w l _ (Or.inl (by omega))]; exact h10_3 w l ele hele
    · intro w l ele hele; rw [hPres8 w l _ (Or.inl (by omega)), hPre04_ge64 _ (by omega) (by omega) w l]; exact h11_4 w l ele hele
    · intro w l ele hele; rw [hPres8 w l _ (Or.inl (by omega)), hPres7 w l _ (Or.inl (by omega)), hPres6 w l _ (Or.inl (by omega))]; exact h20_5 w l ele hele
    · intro w l ele hele; rw [hPres8 w l _ (Or.inl (by omega)), hPres7 w l _ (Or.inl (by omega))]; exact h21_6 w l ele hele
    · intro w l ele hele; rw [hPres8 w l _ (Or.inl (by omega))]; exact h30_7 w l ele hele
  have hLoadTilePairSeq : ∀ (trA trB : TileReg) (iterScale iterBias kLoad : Nat) (rest : HStmt),
      tileRegBase trA + 4 ≤ tileRegBase trB → tileRegBase trB + 4 ≤ 24 →
      kLoad ≤ 2 * kh →
      ∀ (st : HWgMatrixState 8),
      st.hbm = hbmInit → st.wgX = wgX → st.wgY = wgY →
      st.ptrs = ptrs → st.u32s = u32s →
      iterScale * (st.loopIters 0).toNat + iterBias = kLoad →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ st' : HWgMatrixState 8,
        st'.hbm = hbmInit → st'.lds = st.lds → st'.wgX = wgX → st'.wgY = wgY →
        st'.ptrs = ptrs → st'.u32s = u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4,
          st'.readTile w trA l d = hbmInit (ptrs 0 + BitVec.ofNat 64 (matTileByteOff (8 * wgY + w.val) kLoad K l + 4 * d))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4,
          st'.readTile w trB l d = hbmInit (ptrs 1 + BitVec.ofNat 64 (matTileByteOff (8 * wgX + w.val) kLoad K l + 4 * d))) →
        (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, 24 ≤ r → st'.vregs w l r = st.vregs w l r) →
        HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 rest st' P) →
      HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
        (.seq (.loadMatrixTile trA 0 0 0 iterScale iterBias true 256 16 .b128 mw128LayoutAB)
        (.seq (.loadMatrixTile trB 1 0 0 iterScale iterBias false 256 16 .b128 mw128LayoutAB) rest)) st P := by
    intro trA trB iterScale iterBias kLoad rest hBA hBB hkLe st hHbm hWgX hWgY hPtrs hU32s hK P hCont
    refine wg_seq_let (HWgMatrixExecWP.loadMatrixTile trA 0 0 0 iterScale iterBias true 256 16 .b128 mw128LayoutAB st ⟨?_, rfl⟩) ?_
    · intro w; simp only [↓reduceIte]; rw [hWgY, hU32s, hK]; exact hBoundA' w kLoad hkLe
    refine wg_seq_let (HWgMatrixExecWP.loadMatrixTile trB 1 0 0 iterScale iterBias false 256 16 .b128 mw128LayoutAB _ ⟨?_, rfl⟩) ?_
    · intro w; simp only [Bool.false_eq_true, ↓reduceIte]; rw [hWgX, hU32s, hK]; exact hBoundB' w kLoad hkLe
    refine hCont _ hHbm rfl hWgX hWgY hPtrs hU32s rfl rfl ?_ ?_ ?_
    · intro w l d hd
      simp only [HWgMatrixState.readTile, ↓reduceIte]
      rw [hWriteSpan_lt _ l (by omega), hWriteSpan_in _ l hd, hHbm, hPtrs, hWgY, hU32s, hK]
    · intro w l d hd
      simp only [HWgMatrixState.readTile, Bool.false_eq_true, ↓reduceIte]
      rw [hWriteSpan_in _ l hd, hHbm, hPtrs, hWgX, hU32s, hK]
    · intro w l r hr
      dsimp only
      rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]
  have hStageLdsSeq : ∀ (st : HWgMatrixState 8) (trA trB : TileReg)
      (stageIdx kLoad offLoadA offLoadB : Nat) (rest : HStmt),
      (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageIdx = offLoadA →
      (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageIdx = offLoadB →
      offLoadA + 4096 ≤ offLoadB →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4,
        st.readTile w trA l d = hbmInit (ptrs 0 + BitVec.ofNat 64 (matTileByteOff (8 * wgY + w.val) kLoad K l + 4 * d))) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4,
        st.readTile w trB l d = hbmInit (ptrs 1 + BitVec.ofNat 64 (matTileByteOff (8 * wgX + w.val) kLoad K l + 4 * d))) →
      ∀ P : HWgMatrixState 8 → Prop,
      (∀ stS : HWgMatrixState 8,
        stS.hbm = st.hbm → stS.wgX = st.wgX → stS.wgY = st.wgY →
        stS.ptrs = st.ptrs → stS.u32s = st.u32s →
        stS.loopIters = st.loopIters → stS.loopLims = st.loopLims →
        stS.vregs = st.vregs →
        LdsStageOk offLoadA offLoadB kLoad stS.lds →
        (∀ a : Nat, (a < offLoadA ∨ offLoadA + 4096 ≤ a) → (a < offLoadB ∨ offLoadB + 4096 ≤ a) →
          stS.lds a = st.lds a) →
        HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 rest stS P) →
      HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
        (.seq (.stageToSmem 0 trA stageIdx .b128) (.seq (.stageToSmem 1 trB stageIdx .b128) rest)) st P := by
    intro st trA trB stageIdx kLoad offLoadA offLoadB rest hS0 hS1 hDisj hRA hRB P hCont
    refine wg_seq_let (HWgMatrixExecWP.stageToSmem 0 trA stageIdx .b128 st rfl) ?_
    refine wg_seq_let (HWgMatrixExecWP.stageToSmem 1 trB stageIdx .b128 _ rfl) ?_
    refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
    · dsimp only [multiWaveWmmaGemm128Rdna3HK, HWgMatrixState.readTile]
      rw [hS0, hS1]
      constructor
      · intro w hb hhb l d hd
        rw [stagePair_lds_A st.lds offLoadA offLoadB (Or.inl hDisj) _ _ w hb l hd]
        exact hRA w _ d hd
      · intro w hb hhb l d hd
        rw [stageToSmemWgLds_read_frag 8 _ offLoadB _ w hb l hd]
        exact hRB w _ d hd
    · intro a ha hb
      dsimp only [multiWaveWmmaGemm128Rdna3HK]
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
      have hw := w.isLt; have hf := fragOffLt512 hb l hd
      rw [hOut _ (by rcases d1 with h | h <;> [left; right] <;> omega)
                  (by rcases d2 with h | h <;> [left; right] <;> omega)]
      exact hA w hb hhb l d hd
    · intro w hb hhb l d hd
      have hw := w.isLt; have hf := fragOffLt512 hb l hd
      rw [hOut _ (by rcases d3 with h | h <;> [left; right] <;> omega)
                  (by rcases d4 with h | h <;> [left; right] <;> omega)]
      exact hB w hb hhb l d hd
  have hBodyStep : ∀ (trLoadA trLoadB : TileReg)
      (iterBias stageComp stageLoad kComp kLoad offCompA offCompB offLoadA offLoadB : Nat)
      (_hBaseA : tileRegBase trLoadA + 4 ≤ tileRegBase trLoadB) (_hBaseB : tileRegBase trLoadB + 4 ≤ 24)
      (hSC0 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageComp = offCompA)
      (hSC1 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageComp = offCompB)
      (hSL0 : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset stageLoad = offLoadA)
      (hSL1 : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset stageLoad = offLoadB)
      (hDisjLoad : offLoadA + 4096 ≤ offLoadB)
      (d1 : offCompA + 4096 ≤ offLoadA ∨ offLoadA + 4096 ≤ offCompA)
      (d2 : offCompA + 4096 ≤ offLoadB ∨ offLoadB + 4096 ≤ offCompA)
      (d3 : offCompB + 4096 ≤ offLoadA ∨ offLoadA + 4096 ≤ offCompB)
      (d4 : offCompB + 4096 ≤ offLoadB ∨ offLoadB + 4096 ≤ offCompB)
      (hkCompLe : kComp ≤ 2 * kh) (hkLoadLe : kLoad ≤ 2 * kh)
      (st0 : HWgMatrixState 8)
      (hHbm : st0.hbm = hbmInit) (hWgX : st0.wgX = wgX) (hWgY : st0.wgY = wgY)
      (hPtrs : st0.ptrs = ptrs) (hU32s : st0.u32s = u32s)
      (hKload : 2 * (st0.loopIters 0).toNat + iterBias = kLoad)
      (hLdsComp : LdsStageOk offCompA offCompB kComp st0.lds)
      (hAcc0 : AccInv kComp st0)
      (P : HWgMatrixState 8 → Prop)
      (hCont : ∀ stF : HWgMatrixState 8,
        stF.hbm = hbmInit → stF.wgX = wgX → stF.wgY = wgY → stF.ptrs = ptrs → stF.u32s = u32s →
        stF.loopIters = st0.loopIters → stF.loopLims = st0.loopLims →
        LdsStageOk offLoadA offLoadB kLoad stF.lds →
        AccInv (kComp + 1) stF →
        P stF),
      HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
        (mw128StageBody trLoadA trLoadB trLoadA trLoadB fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31 iterBias stageComp stageLoad) st0 P := by
    intro trLoadA trLoadB iterBias stageComp stageLoad kComp kLoad offCompA offCompB offLoadA offLoadB
      hBA hBB hSC0 hSC1 hSL0 hSL1 hDisjLoad d1 d2 d3 d4 hkCompLe hkLoadLe st0
      hHbm hWgX hWgY hPtrs hU32s hKload hLdsComp hAcc0 P hCont
    dsimp only [mw128StageBody]
    refine hLoadTilePairSeq trLoadA trLoadB 2 iterBias kLoad _ hBA hBB hkLoadLe st0 hHbm hWgX hWgY hPtrs hU32s hKload P ?_
    intro stL hL_hbm hL_lds hL_wx hL_wy hL_pt hL_u hL_li hL_ll hRA hRB hPres24
    have hAccL : AccInv kComp stL := by
      rcases hAcc0 with ⟨a0, a1, a2, a3, a4, a5, a6, a7⟩
      exact ⟨fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a3 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a4 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a5 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a6 w l ele hele,
             fun w l ele hele => by rw [hPres24 w l _ (by omega)]; exact a7 w l ele hele⟩
    have hLdsL : LdsStageOk offCompA offCompB kComp stL.lds := by rw [hL_lds]; exact hLdsComp
    refine hLoad4FragsSeq stageComp offCompA offCompB _ hSC0 hSC1 stL P ?_
    intro st4 h4_hbm h4_lds h4_wx h4_wy h4_pt h4_u h4_li h4_ll hPres24_64 hFA0 hFB0 hFA1 hFB1
    have hAcc4 : AccInv kComp st4 := by
      rcases hAccL with ⟨a0, a1, a2, a3, a4, a5, a6, a7⟩
      exact ⟨fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a3 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a4 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a5 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a6 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a7 w l ele hele⟩
    refine hStageLdsSeq st4 trLoadA trLoadB stageLoad kLoad offLoadA offLoadB _ hSL0 hSL1 hDisjLoad
      (fun w l d hd => by
        simp only [HWgMatrixState.readTile]; rw [hPres24_64 w l _ (Or.inl (by omega))]
        exact hRA w l d hd)
      (fun w l d hd => by
        simp only [HWgMatrixState.readTile]; rw [hPres24_64 w l _ (Or.inl (by omega))]
        exact hRB w l d hd) P ?_
    intro stS hS_hbm hS_wx hS_wy hS_pt hS_u hS_li hS_ll hS_vr hLdsNext hS_out
    have hAccS : AccInv kComp stS := by
      rcases hAcc4 with ⟨a0, a1, a2, a3, a4, a5, a6, a7⟩
      exact ⟨fun w l ele hele => by rw [hS_vr]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a3 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a4 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a5 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a6 w l ele hele,
             fun w l ele hele => by rw [hS_vr]; exact a7 w l ele hele⟩
    have hLdsCompS : LdsStageOk offCompA offCompB kComp stS.lds :=
      hLdsStagePres st4.lds stS.lds offCompA offCompB offLoadA offLoadB kComp (by rw [h4_lds]; exact hLdsL) d1 d2 d3 d4 hS_out
    have hEqCompLds : ∀ a, (offCompA ≤ a ∧ a < offCompA + 4096) ∨ (offCompB ≤ a ∧ a < offCompB + 4096) →
        stS.lds a = stL.lds a := by
      intro a ha
      rw [← h4_lds]
      refine hS_out a ?_ ?_
      · rcases ha with h | h <;> [rcases d1 with d | d; rcases d3 with d | d] <;> [left; right; left; right] <;> omega
      · rcases ha with h | h <;> [rcases d2 with d | d; rcases d4 with d | d] <;> [left; right; left; right] <;> omega
    have hFragCompA : ∀ (offSlice : Nat) (sr : Nat), sr < 4 →
        (∀ d < 8, ∀ w : Fin 8, ∀ l : Fin 32,
          (if d < 4 then stL.lds (offCompA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 0 l + 4 * d)
           else stL.lds (offCompA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 1 l + 4 * (d - 4))) =
          (if d < 4 then stS.lds (offCompA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 0 l + 4 * d)
           else stS.lds (offCompA + 512 * (4 * (w.val / 4) + sr) + matSmemFragOff 1 l + 4 * (d - 4)))) := by
      intro _ sr hsr d hd w l
      have hw := w.isLt
      split_ifs with hd4
      · have hf := fragOffLt512 0 l hd4
        exact (hEqCompLds _ (Or.inl (by omega))).symm
      · have hf := fragOffLt512 1 l (by omega : d - 4 < 4)
        exact (hEqCompLds _ (Or.inl (by omega))).symm
    have hFragCompB : ∀ (sc : Nat), sc < 2 →
        (∀ d < 8, ∀ w : Fin 8, ∀ l : Fin 32,
          (if d < 4 then stL.lds (offCompB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 0 l + 4 * d)
           else stL.lds (offCompB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 1 l + 4 * (d - 4))) =
          (if d < 4 then stS.lds (offCompB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 0 l + 4 * d)
           else stS.lds (offCompB + 512 * (2 * (w.val % 4) + sc) + matSmemFragOff 1 l + 4 * (d - 4)))) := by
      intro sc hsc d hd w l
      have hw := w.isLt
      split_ifs with hd4
      · have hf := fragOffLt512 0 l hd4
        exact (hEqCompLds _ (Or.inr (by omega))).symm
      · have hf := fragOffLt512 1 l (by omega : d - 4 < 4)
        exact (hEqCompLds _ (Or.inr (by omega))).symm
    refine HWgMatrixExecWP.seq _ P
      (hTail8 stageComp kComp offCompA offCompB hSC0 hSC1 hkCompLe stS hLdsCompS hAccS
        (fun w l d hd => by rw [hS_vr, hFA0 w l d hd, hFragCompA 0 0 (by omega) d hd w l])
        (fun w l d hd => by rw [hS_vr, hFB0 w l d hd, hFragCompB 0 (by omega) d hd w l])
        (fun w l d hd => by rw [hS_vr, hFA1 w l d hd, hFragCompA 0 1 (by omega) d hd w l])
        (fun w l d hd => by rw [hS_vr, hFB1 w l d hd, hFragCompB 1 (by omega) d hd w l])) ?_
    intro stW ⟨hW_hbm, hW_lds, hW_wx, hW_wy, hW_pt, hW_u, hW_li, hW_ll, hAccW⟩
    exact HWgMatrixExecWP.syncThreads stW
      (hCont stW (by rw [hW_hbm, hS_hbm, h4_hbm, hL_hbm])
        (by rw [hW_wx, hS_wx, h4_wx, hL_wx]) (by rw [hW_wy, hS_wy, h4_wy, hL_wy])
        (by rw [hW_pt, hS_pt, h4_pt, hL_pt]) (by rw [hW_u, hS_u, h4_u, hL_u])
        (by rw [hW_li, hS_li, h4_li, hL_li]) (by rw [hW_ll, hS_ll, h4_ll, hL_ll])
        (by rw [hW_lds]; exact hLdsNext) hAccW)
  let PostLoop (stE : HWgMatrixState 8) : Prop :=
    stE.hbm = hbmInit ∧ stE.wgX = wgX ∧ stE.wgY = wgY ∧
    stE.ptrs = ptrs ∧ stE.u32s = u32s ∧ AccInv (2 * kh + 1) stE
  show HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 multiWaveWmmaGemm128Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims multiWaveWmmaGemm128Rdna3HK.u32Params u32s
          multiWaveWmmaGemm128Rdna3HK.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 } Q
  dsimp only [multiWaveWmmaGemm128Rdna3HK]
  refine HWgMatrixExecWP.parGrid ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc00 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc01 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc10 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc11 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc20 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc21 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc30 _ rfl) ?_
  refine wg_seq_let (HWgMatrixExecWP.tileZero acc31 _ rfl) ?_
  have hZ_acc : AccInv 0
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims ["K", "N", "KH"] u32s
          multiWaveWmmaGemm128Rdna3HK.body (fun _ => 0#32),
        vregs := fun w =>
          hWriteSpan (hWriteSpan (hWriteSpan (hWriteSpan
          (hWriteSpan (hWriteSpan (hWriteSpan (hWriteSpan (fun _ _ => 0#32)
            (tileRegBase acc00) 8 (fun _ _ => 0#32))
            (tileRegBase acc01) 8 (fun _ _ => 0#32))
            (tileRegBase acc10) 8 (fun _ _ => 0#32))
            (tileRegBase acc11) 8 (fun _ _ => 0#32))
            (tileRegBase acc20) 8 (fun _ _ => 0#32))
            (tileRegBase acc21) 8 (fun _ _ => 0#32))
            (tileRegBase acc30) 8 (fun _ _ => 0#32))
            (tileRegBase acc31) 8 (fun _ _ => 0#32) } := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    all_goals
      intro w l ele hele
      dsimp only
      have h0eq : ∀ r c, (0#32 : BitVec 32) = natToF32Bits (mwTileDotSum Amat BmatT 0 r c) := fun r c => by
        simp only [mwTileDotSum, List.range_zero, List.foldl_nil]; decide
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
  · refine hLoadTilePairSeq trA0 trB0 0 0 0 _ (by decide) (by decide) (by omega) _ rfl rfl rfl rfl rfl (by simp) (Inv 0) ?_
    intro stL hL_hbm _ hL_wx hL_wy hL_pt hL_u hL_li _ hRA hRB hPres24
    refine hStageLdsSeq stL trA0 trB0 0 0 0 8192 _ hSmem0_0 hSmem1_0 (by omega) hRA hRB (Inv 0) ?_
    intro stS hS_hbm hS_wx hS_wy hS_pt hS_u hS_li _ hS_vr hLdsS _
    refine HWgMatrixExecWP.syncThreads stS ?_
    refine ⟨hS_hbm.trans hL_hbm, hS_wx.trans hL_wx, hS_wy.trans hL_wy, hS_pt.trans hL_pt, hS_u.trans hL_u,
      congrFun (hS_li.trans hL_li) 0, hLdsS, ?_⟩
    rcases hZ_acc with ⟨a0, a1, a2, a3, a4, a5, a6, a7⟩
    exact ⟨fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a0 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a1 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a2 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a3 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a4 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a5 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a6 w l ele hele,
           fun w l ele hele => by rw [hS_vr, hPres24 w l _ (by omega)]; exact a7 w l ele hele⟩
  · intro i _ stI hInvI
    exact hInvI.2.2.2.2.2.1
  · intro i hi stI ⟨hI_hbm, hI_wx, hI_wy, hI_pt, hI_u, hI_li, hI_lds, hI_acc⟩
    refine hBodyStep trA1 trB1 1 0 1 (2 * i) (2 * i + 1) 0 8192 4096 12288
      (by decide) (by decide) hSmem0_0 hSmem1_0 hSmem0_1 hSmem1_1 (by omega)
      (Or.inl (by omega)) (Or.inl (by omega)) (Or.inr (by omega)) (Or.inl (by omega))
      (by omega) (by omega) stI hI_hbm hI_wx hI_wy hI_pt hI_u
      (by rw [hI_li, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (lt_trans hi hkhLt)])
      hI_lds hI_acc (Mid i) ?_
    intro stF h1 h2 h3 h4 h5 h6 _ hLdsF hAccF
    exact ⟨h1, h2, h3, h4, h5, congrFun h6 0 |>.trans hI_li, hLdsF, hAccF⟩
  · intro i hi stM ⟨hM_hbm, hM_wx, hM_wy, hM_pt, hM_u, hM_li, hM_lds, hM_acc⟩
    refine hBodyStep trA0 trB0 2 1 0 (2 * i + 1) (2 * i + 2) 4096 12288 0 8192
      (by decide) (by decide) hSmem0_1 hSmem1_1 hSmem0_0 hSmem1_0 (by omega)
      (Or.inr (by omega)) (Or.inl (by omega)) (Or.inr (by omega)) (Or.inr (by omega))
      (by omega) (by omega) stM hM_hbm hM_wx hM_wy hM_pt hM_u
      (by rw [hM_li, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (lt_trans hi hkhLt)])
      hM_lds hM_acc _ ?_
    intro stF h1 h2 h3 h4 h5 h6 _ hLdsF hAccF
    refine ⟨h1, h2, h3, h4, h5, ?_, by simpa [show 2 * (i + 1) = 2 * i + 2 by omega] using hLdsF,
      by simpa [show 2 * (i + 1) = 2 * i + 2 by omega] using hAccF⟩
    simp only [bvSetIdx, Nat.zero_mod, congrFun h6 0, hM_li]
    apply BitVec.eq_of_toNat_eq
    simp [BitVec.toNat_add, BitVec.toNat_ofNat]
  · intro stN hInvN
    exact hInvN.2.2.2.2.2.1
  · intro stE ⟨hE_hbm, hE_wx, hE_wy, hE_pt, hE_u, _, hE_lds, hE_acc⟩
    dsimp only [mw128ComputeStage]
    refine hLoad4FragsSeq 0 0 8192 _ hSmem0_0 hSmem1_0 stE PostLoop ?_
    intro st4 h4_hbm h4_lds h4_wx h4_wy h4_pt h4_u _ _ hPres24_64 hFA0 hFB0 hFA1 hFB1
    have hAcc4 : AccInv (2 * kh) st4 := by
      rcases hE_acc with ⟨a0, a1, a2, a3, a4, a5, a6, a7⟩
      exact ⟨fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a0 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a1 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a2 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a3 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a4 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a5 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a6 w l ele hele,
             fun w l ele hele => by rw [hPres24_64 w l _ (Or.inr (by omega))]; exact a7 w l ele hele⟩
    refine HWgMatrixExecWP.mono
      (hTail8 0 (2 * kh) 0 8192 hSmem0_0 hSmem1_0 (le_refl _) st4
        (by rw [h4_lds]; exact hE_lds) hAcc4
        (fun w l d hd => by simpa [h4_lds] using hFA0 w l d hd)
        (fun w l d hd => by simpa [h4_lds] using hFB0 w l d hd)
        (fun w l d hd => by simpa [h4_lds] using hFA1 w l d hd)
        (fun w l d hd => by simpa [h4_lds] using hFB1 w l d hd)) ?_
    intro stW ⟨hW_hb, _, hW_wx, hW_wy, hW_pt, hW_u, _, _, hAccW⟩
    exact ⟨hW_hb.trans (h4_hbm.trans hE_hbm), hW_wx.trans (h4_wx.trans hE_wx),
      hW_wy.trans (h4_wy.trans hE_wy), hW_pt.trans (h4_pt.trans hE_pt),
      hW_u.trans (h4_u.trans hE_u), hAccW⟩
  · intro stE ⟨hE_hbm, hE_wx, hE_wy, hE_pt, hE_u, hE_acc⟩
    have hWGrow : ∀ (sr sc : Nat) (w : Fin 8), sr < 4 → sc < 2 →
        waveGridRow w.val (mw128LayoutC sr sc) = 4 * (w.val / 4) + sr ∧
        waveGridCol w.val (mw128LayoutC sr sc) = 2 * (w.val % 4) + sc := by
      intro sr sc w _ _; simp [waveGridRow, waveGridCol, mw128LayoutC]
    have hCB_C : ∀ (sr sc : Nat), sr < 4 → sc < 2 →
        ∀ w : Fin 8, 16 * (8 * wgX + waveGridCol w.val (mw128LayoutC sr sc)) + 16 ≤ N := by
      intro sr sc hsr hsc w
      have := (hWGrow sr sc w hsr hsc).2; have := w.isLt; omega
    have hBD_C : ∀ (sr sc : Nat), sr < 4 → sc < 2 →
        ∀ w : Fin 8, 4 * ((16 * (8 * wgY + waveGridRow w.val (mw128LayoutC sr sc)) + 16) * N +
                          (16 * (8 * wgX + waveGridCol w.val (mw128LayoutC sr sc)) + 16)) < 2 ^ 32 := by
      intro sr sc hsr hsc w
      have hr := (hWGrow sr sc w hsr hsc).1; have hc := (hWGrow sr sc w hsr hsc).2; have := w.isLt
      have hmul := Nat.mul_le_mul_right N
        (show 16 * (8 * wgY + waveGridRow w.val (mw128LayoutC sr sc)) + 16 ≤ 128 * wgY + 128 by omega)
      omega
    let WrittenUpTo (k R C : Nat) : Prop :=
      ∃ sr < 4, ∃ sc < 2, 2 * sr + sc < k ∧
        ∃ w : Fin 8, ∃ r < 16, ∃ c < 16,
          R = 16 * (8 * wgY + waveGridRow w.val (mw128LayoutC sr sc)) + r ∧
          C = 16 * (8 * wgX + waveGridCol w.val (mw128LayoutC sr sc)) + c
    let StoreInv (k : Nat) (st' : HWgMatrixState 8) : Prop :=
      st'.wgX = wgX ∧ st'.wgY = wgY ∧ st'.ptrs 2 = ptrs 2 ∧ st'.u32s 1 = stE.u32s 1 ∧
      st'.vregs = stE.vregs ∧
      (∀ R C, WrittenUpTo k R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C))) = natToF32Bits (mwTileDotSum Amat BmatT (2 * kh + 1) R C)) ∧
      (∀ a : BitVec 64, (∀ R C, WrittenUpTo k R C → ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) → st'.hbm a = hbmInit a)
    have hDisjSub : ∀ sr1 sc1 sr2 sc2, sr1 < 4 → sc1 < 2 → sr2 < 4 → sc2 < 2 →
        (sr1 ≠ sr2 ∨ sc1 ≠ sc2) →
        ∀ w1 : Fin 8, ∀ r1 c1, r1 < 16 → c1 < 16 →
        ∀ w2 : Fin 8, ∀ r2 c2, r2 < 16 → c2 < 16 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((16 * (8 * wgY + waveGridRow w2.val (mw128LayoutC sr2 sc2)) + r2) * N +
            (16 * (8 * wgX + waveGridCol w2.val (mw128LayoutC sr2 sc2)) + c2))) ≠
          ptrs 2 + BitVec.ofNat 64 (4 * ((16 * (8 * wgY + waveGridRow w1.val (mw128LayoutC sr1 sc1)) + r1) * N +
            (16 * (8 * wgX + waveGridCol w1.val (mw128LayoutC sr1 sc1)) + c1))) := by
      intro sr1 sc1 sr2 sc2 hsr1 hsc1 hsr2 hsc2 hne w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2
      have hCol1 : 16 * (8 * wgX + waveGridCol w1.val (mw128LayoutC sr1 sc1)) + c1 < N := by
        have := hCB_C sr1 sc1 hsr1 hsc1 w1; omega
      have hBnd1 : 4 * ((16 * (8 * wgY + waveGridRow w1.val (mw128LayoutC sr1 sc1)) + r1) * N +
          (16 * (8 * wgX + waveGridCol w1.val (mw128LayoutC sr1 sc1)) + c1)) < 2 ^ 32 := by
        have := hBD_C sr1 sc1 hsr1 hsc1 w1
        have := Nat.mul_le_mul_right N
          (show 16 * (8 * wgY + waveGridRow w1.val (mw128LayoutC sr1 sc1)) + r1 ≤
                16 * (8 * wgY + waveGridRow w1.val (mw128LayoutC sr1 sc1)) + 16 by omega)
        omega
      exact mw_subtile_disj_addr (ptrs 2) wgX wgY N (mw128LayoutC sr2 sc2) (mw128LayoutC sr1 sc1)
        (by simp [mw128LayoutC]) (by simp [mw128LayoutC])
        (by simp only [mw128LayoutC]; exact hne.imp Ne.symm Ne.symm) rfl rfl
        (by simp [mw128LayoutC]; omega) (by simp [mw128LayoutC]; omega)
        (by simp [mw128LayoutC]; omega) (by simp [mw128LayoutC]; omega)
        (hCB_C sr2 sc2 hsr2 hsc2) (hBD_C sr2 sc2 hsr2 hsc2) w1 hr1 hc1 hCol1 hBnd1 w2 r2 c2 hr2 hc2
    have hStoreStepSeq : ∀ (sr sc : Nat) (acc : TileReg) (rest : HStmt) (st : HWgMatrixState 8),
        sr < 4 → sc < 2 → StoreInv (2 * sr + sc) st → AccTileOk acc sr sc (2 * kh + 1) stE →
        (∀ st' : HWgMatrixState 8, StoreInv (2 * sr + sc + 1) st' →
          HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8 rest st' Q) →
        HWgMatrixExecWP multiWaveWmmaGemm128Rdna3HK 8
          (.seq (.storeMatrixTile acc 2 1 32 32 .b32 (mw128LayoutC sr sc)) rest) st Q := by
      intro sr sc acc rest st hsr hsc ⟨hwx, hwy, hpt, hu, hvr, hpr, hfr⟩ hAcc hCont
      refine HWgMatrixExecWP.seq (StoreInv (2 * sr + sc + 1)) Q
        (mw_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 1) Amat BmatT
          st acc (by rw [hu, hE_u]) hwx hwy hpt (mw128LayoutC sr sc)
          (by simp [mw128LayoutC]) (by simp [mw128LayoutC]) (by simp [mw128LayoutC])
          (by simp [mw128LayoutC]; omega) (by simp [mw128LayoutC]; omega)
          (hCB_C sr sc hsr hsc) (hBD_C sr sc hsr hsc)
          (fun w l ele hele => by
            simp only [HWgMatrixState.readTile, hvr, (hWGrow sr sc w hsr hsc).1, (hWGrow sr sc w hsr hsc).2]
            exact hAcc w l ele hele)
          (WrittenUpTo (2 * sr + sc)) hpr hfr
          (fun R C ⟨sr1, hsr1, sc1, hsc1, hlt1, w1, r1, hr1, c1, hc1, hR, hC⟩ _ _ w2 r2 c2 hr2 hc2 => by
            subst hR; subst hC
            have hne12 : sr1 ≠ sr ∨ sc1 ≠ sc := by omega
            exact hDisjSub sr1 sc1 sr sc hsr1 hsc1 hsr hsc hne12 w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2)
          (Q := StoreInv (2 * sr + sc + 1))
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
       fun a _ => hE_hbm ▸ rfl⟩
    refine hStoreStepSeq 0 0 acc00 _ stE (by decide) (by decide) hInv0 hE_acc.1 fun st1 hInv1 => ?_
    refine hStoreStepSeq 0 1 acc01 _ st1 (by decide) (by decide) hInv1 hE_acc.2.1 fun st2 hInv2 => ?_
    refine hStoreStepSeq 1 0 acc10 _ st2 (by decide) (by decide) hInv2 hE_acc.2.2.1 fun st3 hInv3 => ?_
    refine hStoreStepSeq 1 1 acc11 _ st3 (by decide) (by decide) hInv3 hE_acc.2.2.2.1 fun st4 hInv4 => ?_
    refine hStoreStepSeq 2 0 acc20 _ st4 (by decide) (by decide) hInv4 hE_acc.2.2.2.2.1 fun st5 hInv5 => ?_
    refine hStoreStepSeq 2 1 acc21 _ st5 (by decide) (by decide) hInv5 hE_acc.2.2.2.2.2.1 fun st6 hInv6 => ?_
    refine hStoreStepSeq 3 0 acc30 _ st6 (by decide) (by decide) hInv6 hE_acc.2.2.2.2.2.2.1 fun st7 ⟨hwx7, hwy7, hpt7, hu7, hvr7, hpr7, hfr7⟩ => ?_
    refine mw_storeSubTile_step hbmInit (ptrs 2) wgX wgY N (2 * kh + 1) Amat BmatT
      st7 acc31 (by rw [hu7, hE_u]) hwx7 hwy7 hpt7 (mw128LayoutC 3 1)
      (by simp [mw128LayoutC]) (by simp [mw128LayoutC]) (by simp [mw128LayoutC])
      (by simp [mw128LayoutC]) (by simp [mw128LayoutC])
      (hCB_C 3 1 (by decide) (by decide)) (hBD_C 3 1 (by decide) (by decide))
      (fun w l ele hele => by
        simp only [HWgMatrixState.readTile, hvr7, (hWGrow 3 1 w (by decide) (by decide)).1,
          (hWGrow 3 1 w (by decide) (by decide)).2]
        exact hE_acc.2.2.2.2.2.2.2 w l ele hele)
      (WrittenUpTo 7) hpr7 hfr7
      (fun R C ⟨sr1, hsr1, sc1, hsc1, hlt1, w1, r1, hr1, c1, hc1, hR, hC⟩ _ _ w2 r2 c2 hr2 hc2 => by
        subst hR; subst hC
        have hne12 : sr1 ≠ 3 ∨ sc1 ≠ 1 := by omega
        exact hDisjSub sr1 sc1 3 1 hsr1 hsc1 (by decide) (by decide) hne12 w1 r1 c1 hr1 hc1 w2 r2 c2 hr2 hc2)
      (Q := Q)
      (fun stF _ _ _ _ _ hAll hAllFr => by
        refine ⟨fun r c hr hc => ?_, fun a ha => ?_⟩
        · have hCn : 128 * wgX + c < N := by omega
          have hBnd : 4 * ((128 * wgY + r) * N + (128 * wgX + c)) < 2 ^ 32 := by
            have := Nat.mul_le_mul_right N (show 128 * wgY + r ≤ 128 * wgY + 128 by omega)
            omega
          rw [← mwTileDotSum_eq_sum]
          refine hAll (128 * wgY + r) (128 * wgX + c) ?_ hCn hBnd
          let wRow := r / 64
          let wCol := c / 32
          let w : Fin 8 := ⟨4 * wRow + wCol, by omega⟩
          have hwDiv : w.val / 4 = wRow := by simp [w]; omega
          have hwMod : w.val % 4 = wCol := by simp [w]; omega
          let sr := (r / 16) % 4
          let sc := (c / 16) % 2
          have hsr4 : sr < 4 := Nat.mod_lt _ (by omega)
          have hsc2 : sc < 2 := Nat.mod_lt _ (by omega)
          have hr16 : r % 16 < 16 := Nat.mod_lt r (by omega)
          have hc16 : c % 16 < 16 := Nat.mod_lt c (by omega)
          have hR_eq : 128 * wgY + r = 16 * (8 * wgY + waveGridRow w.val (mw128LayoutC sr sc)) + r % 16 := by
            rw [(hWGrow sr sc w hsr4 hsc2).1, hwDiv]; omega
          have hC_eq : 128 * wgX + c = 16 * (8 * wgX + waveGridCol w.val (mw128LayoutC sr sc)) + c % 16 := by
            rw [(hWGrow sr sc w hsr4 hsc2).2, hwMod]; omega
          by_cases hlast : sr = 3 ∧ sc = 1
          · right; rcases hlast with ⟨hsr3, hsc1⟩
            exact ⟨w, r % 16, c % 16, hr16, hc16,
              by simpa [hsr3, hsc1] using hR_eq,
              by simpa [hsr3, hsc1] using hC_eq⟩
          · left; exact ⟨sr, hsr4, sc, hsc2, by omega, w, r % 16, hr16, c % 16, hc16, hR_eq, hC_eq⟩
        · refine hAllFr a (fun R C hW => ?_)
          have hFromSub : ∀ sr sc, sr < 4 → sc < 2 → ∀ w : Fin 8, ∀ r c, r < 16 → c < 16 →
              R = 16 * (8 * wgY + waveGridRow w.val (mw128LayoutC sr sc)) + r →
              C = 16 * (8 * wgX + waveGridCol w.val (mw128LayoutC sr sc)) + c →
              ptrs 2 + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a := by
            intro sr sc hsr hsc w r c hr hc hR hC
            have := (hWGrow sr sc w hsr hsc).1
            have := (hWGrow sr sc w hsr hsc).2
            have := w.isLt
            subst hR; subst hC
            simpa [show 16 * (8 * wgY + waveGridRow w.val (mw128LayoutC sr sc)) + r =
                128 * wgY + (16 * (4 * (w.val / 4) + sr) + r) by omega,
              show 16 * (8 * wgX + waveGridCol w.val (mw128LayoutC sr sc)) + c =
                128 * wgX + (16 * (2 * (w.val % 4) + sc) + c) by omega] using
              ha (16 * (4 * (w.val / 4) + sr) + r) (16 * (2 * (w.val % 4) + sc) + c) (by omega) (by omega)
          rcases hW with ⟨sr, hsr, sc, hsc, _, w, r, hr, c, hc, hR, hC⟩ | ⟨w, r, c, hr, hc, hR, hC⟩
          · exact hFromSub sr sc hsr hsc w r c hr hc hR hC
          · exact hFromSub 3 1 (by decide) (by decide) w r c hr hc hR hC)

/-- **Bit-exact 8-Wave `128×128×16` WMMA Double-Buffered GEMM End-to-End Theorem**:
Proves under schedule-universal `BvWgExec` (all `8!` wave interleavings of 8 waves × 32 lanes):
1. Every entry `(R, C)` inside the `128×128` CTA C-tile equals exact FP32 dot product over `K`.
2. Every address outside the CTA's `128×128` C-tile preserves `hbmInit` unchanged. -/
theorem multiWaveWmmaGemm128Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 128 → k < 16 * (2 * (u32s 2).toNat + 1) → Amat (128 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 128 → k < 16 * (2 * (u32s 2).toNat + 1) → BmatT (128 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (128 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (128 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (128 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (128 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 128 → c < 128 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
        Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec multiWaveWmmaGemm128Rdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          natToF32Bits
            (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
              Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hExec, _, hHbmEq, _, _, hQF⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp multiWaveWmmaGemm128Rdna3HK multiWaveWmmaGemm128Rdna3Verified
      rfl multiWaveWmmaGemm128Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      (multiWaveWmmaGemm128Rdna3_execWP ptrs u32s hbmInit wgX wgY Amat BmatT hA_lt hB_lt
        hInitA hInitB hTotLt hBoundA hBoundB hN128 hBoundC)
  exact ⟨stF, hExec, hHbmEq ▸ hQF.1, fun a ha => hHbmEq ▸ hQF.2 a ha⟩

end OpLean.High
