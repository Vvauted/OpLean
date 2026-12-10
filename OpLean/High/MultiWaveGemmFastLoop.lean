/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs
public import OpLean.High.MatrixAuto
public import OpLean.High.Tactic

/-!
# Shared `128×128×32` 2×4 Pipelined Loop Refinement Lemmas (`OpLean.High.MultiWaveGemmFastLoop`)

Provides the kernel-parameterized prologue and pipelined loop invariant preservation lemmas shared
across `MultiWaveGemmFast`, `MultiWaveGemmRelu`, and `MultiWaveGemmScale`, isolating each fused
kernel's verification effort strictly to its epilogue lemmas and top-level theorem.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

variable [OpLean.Lang.HwFp]

abbrev fGmemA (s : Nat) : TileReg := .vec (26 * s) 4
abbrev fGmemB (s : Nat) : TileReg := .vec (1 + 26 * s) 4
abbrev fFragA (sr : Nat) : TileReg := .vec (18 + 2 * sr) 8
abbrev fFragB (sc : Nat) : TileReg := .vec (22 + 2 * sc) 8
abbrev fAcc (sr sc : Nat) : TileReg := .acc (4 * sr + sc) 8

/-- Input layout and 32-bit load bounds for the k-tiles `0 .. kMax` read by a `2×4` pipelined K-loop
(`kMax = 2 * kh + 1` for the 2-deep schedule, `kMax = 2 * kh` for the 1-deep schedule). -/
structure FastCtx (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64) (wgX wgY K kMax : Nat) (Amat BmatT : Nat → Nat → BitVec 16) : Prop where
  boundA' : ∀ (w : Fin 8) (kt : Nat), kt ≤ kMax → 2 * ((16 * (8 * wgY + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32
  boundB' : ∀ (w : Fin 8) (kt : Nat), kt ≤ kMax → 2 * ((16 * (8 * wgX + w.val) + 16) * K + (16 * kt + 16)) < 2 ^ 32
  initA : ∀ kTile tileIdx r j, kTile ≤ kMax → tileIdx < 8 → r < 16 → 16 * kTile ≤ 2 * j → 2 * j < 16 * kTile + 16 →
    hbmInit (ptrA + BitVec.ofNat 64 (2 * ((16 * (8 * wgY + tileIdx) + r) * K + 2 * j))) =
      packBf16Pair (Amat (16 * (8 * wgY + tileIdx) + r) (2 * j)) (Amat (16 * (8 * wgY + tileIdx) + r) (2 * j + 1))
  initB : ∀ kTile tileIdx c j, kTile ≤ kMax → tileIdx < 8 → c < 16 → 16 * kTile ≤ 2 * j → 2 * j < 16 * kTile + 16 →
    hbmInit (ptrB + BitVec.ofNat 64 (2 * ((16 * (8 * wgX + tileIdx) + c) * K + 2 * j))) =
      packBf16Pair (BmatT (16 * (8 * wgX + tileIdx) + c) (2 * j)) (BmatT (16 * (8 * wgX + tileIdx) + c) (2 * j + 1))

abbrev FastAccTileOk (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (acc : TileReg) (sr sc kComp : Nat) (st : HWgMatrixState 8) : Prop :=
  ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8, st.vregs w l (tileRegBase acc + ele) =
    wmmaBlockDotBv Amat BmatT kComp (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele) (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l)

abbrev FastAccInv (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) (kComp : Nat) (st : HWgMatrixState 8) : Prop :=
  FastAccTileOk wgX wgY Amat BmatT (fAcc 0 0) 0 0 kComp st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 0 1) 0 1 kComp st ∧
  FastAccTileOk wgX wgY Amat BmatT (fAcc 0 2) 0 2 kComp st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 0 3) 0 3 kComp st ∧
  FastAccTileOk wgX wgY Amat BmatT (fAcc 1 0) 1 0 kComp st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 1 1) 1 1 kComp st ∧
  FastAccTileOk wgX wgY Amat BmatT (fAcc 1 2) 1 2 kComp st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 1 3) 1 3 kComp st

abbrev FastFragsLoaded (stageComp : Nat) (lds0 : Nat → BitVec 32) (st : HWgMatrixState 8) : Prop :=
  WgFragSliceOk 8 (4096 * stageComp) (fun w => 2 * (w.val / 2) + 0) lds0 (fFragA 0) st ∧ WgFragSliceOk 8 (4096 * stageComp) (fun w => 2 * (w.val / 2) + 1) lds0 (fFragA 1) st ∧
  WgFragSliceOk 8 (8192 + 4096 * stageComp) (fun w => 4 * (w.val % 2) + 2) lds0 (fFragB 0) st ∧ WgFragSliceOk 8 (8192 + 4096 * stageComp) (fun w => 4 * (w.val % 2) + 3) lds0 (fFragB 1) st

abbrev FastMidAccInv (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (kComp : Nat) (st : HWgMatrixState 8) : Prop :=
  FastAccTileOk wgX wgY Amat BmatT (fAcc 0 0) 0 0 (kComp + 1) st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 0 1) 0 1 (kComp + 1) st ∧
  FastAccTileOk wgX wgY Amat BmatT (fAcc 1 0) 1 0 (kComp + 1) st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 1 1) 1 1 (kComp + 1) st ∧
  FastAccTileOk wgX wgY Amat BmatT (fAcc 0 2) 0 2 kComp st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 0 3) 0 3 kComp st ∧
  FastAccTileOk wgX wgY Amat BmatT (fAcc 1 2) 1 2 kComp st ∧ FastAccTileOk wgX wgY Amat BmatT (fAcc 1 3) 1 3 kComp st

omit [OpLean.Lang.HwFp] in
lemma fSelRow (w : Fin 8) (sr : Nat) : evalSmemWaveSel w.val (.waveRow 1 2 sr) = 2 * (w.val / 2) + sr := by
  have hSh : ∀ x : Fin 8, x.val >>> 1 = x.val / 2 := by decide
  simp only [evalSmemWaveSel, hSh w]; omega

omit [OpLean.Lang.HwFp] in
lemma fSelCol (w : Fin 8) (sc : Nat) : evalSmemWaveSel w.val (.waveCol 1 4 sc) = 4 * (w.val % 2) + sc := by
  have hAn : ∀ x : Fin 8, x.val &&& 1 = x.val % 2 := by decide
  simp only [evalSmemWaveSel, hAn w]; omega

omit [OpLean.Lang.HwFp] in
lemma fastSmemOffA (s : Nat) (hs : s < 2) : (lookupSmemTile multiWaveSmemTiles128 0).stageOffset s = 4096 * s := by
  match s with | 0 => decide | 1 => decide | _ + 2 => omega
omit [OpLean.Lang.HwFp] in
lemma fastSmemOffB (s : Nat) (hs : s < 2) : (lookupSmemTile multiWaveSmemTiles128 1).stageOffset s = 8192 + 4096 * s := by
  match s with | 0 => decide | 1 => decide | _ + 2 => omega

omit [OpLean.Lang.HwFp] in
lemma mw128FastLayoutC_grid (sr sc : Nat) (w : Fin 8) (_hsr : sr < 2) (_hsc : sc < 4) :
    waveGridRow w.val (mw128FastLayoutC sr sc) = 2 * (w.val / 2) + sr ∧
    waveGridCol w.val (mw128FastLayoutC sr sc) = 4 * (w.val % 2) + sc := by
  simp [waveGridRow, waveGridCol, mw128FastLayoutC]

abbrev fastCols01Stmt (stageComp : Nat) (rest : HStmt) : HStmt :=
  .seq (.loadFromSmem (fFragA 0) 0 stageComp .b128 (.waveRow 1 2 0)) <| .seq (.loadFromSmem (fFragB 0) 1 stageComp .b128 (.waveCol 1 4 0)) <|
  .seq (.loadFromSmem (fFragA 1) 0 stageComp .b128 (.waveRow 1 2 1)) <| .seq (.loadFromSmem (fFragB 1) 1 stageComp .b128 (.waveCol 1 4 1)) <|
  .seq (.tileContract (fAcc 0 0) (fFragA 0) (fFragB 0) (fAcc 0 0) (.wmmaBf16 16 16 16)) <| .seq (.tileContract (fAcc 1 0) (fFragA 1) (fFragB 0) (fAcc 1 0) (.wmmaBf16 16 16 16)) <|
  .seq (.loadFromSmem (fFragB 0) 1 stageComp .b128 (.waveCol 1 4 2)) <| .seq (.tileContract (fAcc 0 1) (fFragA 0) (fFragB 1) (fAcc 0 1) (.wmmaBf16 16 16 16)) <|
  .seq (.tileContract (fAcc 1 1) (fFragA 1) (fFragB 1) (fAcc 1 1) (.wmmaBf16 16 16 16)) <| .seq (.loadFromSmem (fFragB 1) 1 stageComp .b128 (.waveCol 1 4 3)) rest

abbrev fastCols23Stmt (rest : HStmt) : HStmt :=
  .seq (.tileContract (fAcc 0 2) (fFragA 0) (fFragB 0) (fAcc 0 2) (.wmmaBf16 16 16 16)) <| .seq (.tileContract (fAcc 1 2) (fFragA 1) (fFragB 0) (fAcc 1 2) (.wmmaBf16 16 16 16)) <|
  .seq (.tileContract (fAcc 0 3) (fFragA 0) (fFragB 1) (fAcc 0 3) (.wmmaBf16 16 16 16)) <| .seq (.tileContract (fAcc 1 3) (fFragA 1) (fFragB 1) (fAcc 1 3) (.wmmaBf16 16 16 16)) rest

lemma fAcc_step {hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT}
    (ctx : FastCtx hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT) (kComp offA offB : Nat) (hkLe : kComp ≤ kMax)
    (ldsSnap : Nat → BitVec 32) (hLds : WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K offA offB kComp ldsSnap)
    (fragA fragB acc : TileReg) (sr sc : Nat) (_hsr : sr < 2) (_hsc : sc < 4)
    (hFAok : ¬fragA.isAccum ∧ fragA.id < 40) (hFBok : ¬fragB.isAccum ∧ fragB.id < 40) (st0 st1 : HWgMatrixState 8)
    (hFA : WgFragSliceOk 8 offA (fun w => 2 * (w.val / 2) + sr) ldsSnap fragA st0)
    (hFB : WgFragSliceOk 8 offB (fun w => 4 * (w.val % 2) + sc) ldsSnap fragB st0)
    (hAcc : FastAccTileOk wgX wgY Amat BmatT acc sr sc kComp st0)
    (hWmma : ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8, st1.vregs w l (tileRegBase acc + ele) = wmmaTileStep (st0.vregs w) fragA fragB acc l ele) :
    FastAccTileOk wgX wgY Amat BmatT acc sr sc (kComp + 1) st1 := fun w l ele hele => by
  rw [hWmma w l ele hele]
  exact wmma_frag_step_bv hbmInit ptrA ptrB (8 * wgY + (2 * (w.val / 2) + sr)) (8 * wgX + (4 * (w.val % 2) + sc))
    kComp K K Amat BmatT (fun r j hr h1 h2 => ctx.initA kComp _ r j hkLe (by have := w.isLt; omega) hr h1 h2)
    (fun c j hc h1 h2 => ctx.initB kComp _ c j hkLe (by have := w.isLt; omega) hc h1 h2)
    ldsSnap offA (2 * (w.val / 2) + sr) offB (4 * (w.val % 2) + sc)
    (hLds.1 ⟨2 * (w.val / 2) + sr, by have := w.isLt; omega⟩) (hLds.2 ⟨4 * (w.val % 2) + sc, by have := w.isLt; omega⟩)
    (st0.vregs w) fragA fragB acc hFAok hFBok (hFA w) (hFB w) l ele hele (hAcc w l ele hele)

lemma fastCols01_ok (hk : HKernel) (hSmem : hk.smemTiles = multiWaveSmemTiles128)
    {hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT}
    (ctx : FastCtx hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT) (kComp stageComp : Nat) (hkLe : kComp ≤ kMax)
    (hsC : stageComp < 2) (st0 : HWgMatrixState 8)
    (hLds0 : WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageComp) (8192 + 4096 * stageComp) kComp st0.lds)
    (hAcc0 : FastAccInv wgX wgY Amat BmatT kComp st0) (rest : HStmt) {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st10 : HWgMatrixState 8, WgStateMetaEq st10 st0 → st10.lds = st0.lds →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, r < 16 ∨ 112 ≤ r → st10.vregs w l r = st0.vregs w l r) →
      FastFragsLoaded stageComp st0.lds st10 → FastMidAccInv wgX wgY Amat BmatT kComp st10 →
      HWgMatrixExecWP hk 8 rest st10 Q) :
    HWgMatrixExecWP hk 8 (fastCols01Stmt stageComp rest) st0 Q := by
  rcases hAcc0 with ⟨hA00, hA01, hA02, hA03, hA10, hA11, hA12, hA13⟩
  have hOffA := fastSmemOffA stageComp hsC; have hOffB := fastSmemOffB stageComp hsC
  dsimp only [fastCols01Stmt]; iterate 10 h_wg_mat_step
  rename_i st1 _ _ _ hLA0 st2 _ _ _ hLB0 st3 _ _ _ hLA1 st4 _ _ _ hLB1
    st5 _ _ _ hW00 st6 _ _ _ hW10 st7 _ _ _ hLB2 st8 _ _ _ hW01 st9 _ _ _ hW11 st10 _ _ _ hLB3
  have hFA0 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffA, fSelRow] at hLA0; exact hLA0) (by wg_lds_eq)
  have hFB0 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffB, fSelCol] at hLB0; exact hLB0) (by wg_lds_eq)
  have hFA1 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffA, fSelRow] at hLA1; exact hLA1) (by wg_lds_eq)
  have hFB1 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffB, fSelCol] at hLB1; exact hLB1) (by wg_lds_eq)
  have hFB2 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffB, fSelCol] at hLB2; exact hLB2) (by wg_lds_eq)
  have hFB3 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffB, fSelCol] at hLB3; exact hLB3) (by wg_lds_eq)
  have hO00 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 0) (fFragB 0) (fAcc 0 0) 0 0 (by decide) (by decide) (by decide) (by decide) st4 st5 (by wg_frame) (by wg_frame) (by wg_frame) hW00
  have hO10 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 1) (fFragB 0) (fAcc 1 0) 1 0 (by decide) (by decide) (by decide) (by decide) st5 st6 (by wg_frame) (by wg_frame) (by wg_frame) hW10
  have hO01 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 0) (fFragB 1) (fAcc 0 1) 0 1 (by decide) (by decide) (by decide) (by decide) st7 st8 (by wg_frame) (by wg_frame) (by wg_frame) hW01
  have hO11 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 1) (fFragB 1) (fAcc 1 1) 1 1 (by decide) (by decide) (by decide) (by decide) st8 st9 (by wg_frame) (by wg_frame) (by wg_frame) hW11
  exact hCont st10 (by wg_meta) (by wg_lds_eq) (by wg_frame) ⟨by wg_frame, by wg_frame, by wg_frame, by wg_frame⟩
    ⟨by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame⟩

lemma fastCols23_ok (hk : HKernel)
    {hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT}
    (ctx : FastCtx hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT) (kComp stageComp : Nat) (hkLe : kComp ≤ kMax)
    (ldsSnap : Nat → BitVec 32)
    (hLds0 : WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageComp) (8192 + 4096 * stageComp) kComp ldsSnap)
    (st12 : HWgMatrixState 8) (hFrags : FastFragsLoaded stageComp ldsSnap st12) (hMid : FastMidAccInv wgX wgY Amat BmatT kComp st12)
    (rest : HStmt) {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ stF : HWgMatrixState 8, WgStateMetaEq stF st12 → stF.lds = st12.lds →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, r < 16 ∨ 112 ≤ r → stF.vregs w l r = st12.vregs w l r) →
      FastAccInv wgX wgY Amat BmatT (kComp + 1) stF → HWgMatrixExecWP hk 8 rest stF Q) :
    HWgMatrixExecWP hk 8 (fastCols23Stmt rest) st12 Q := by
  rcases hFrags with ⟨hFA0, hFA1, hFB2, hFB3⟩; rcases hMid with ⟨hO00, hO01, hO10, hO11, hO02, hO03, hO12, hO13⟩
  dsimp only [fastCols23Stmt]; iterate 4 h_wg_mat_step
  rename_i st13 _ _ _ hW02 st14 _ _ _ hW12 st15 _ _ _ hW03 st16 _ _ _ hW13
  have hF02 := fAcc_step ctx kComp _ _ hkLe ldsSnap hLds0 (fFragA 0) (fFragB 0) (fAcc 0 2) 0 2 (by decide) (by decide) (by decide) (by decide) st12 st13 hFA0 hFB2 hO02 hW02
  have hF12 := fAcc_step ctx kComp _ _ hkLe ldsSnap hLds0 (fFragA 1) (fFragB 0) (fAcc 1 2) 1 2 (by decide) (by decide) (by decide) (by decide) st13 st14 (by wg_frame) (by wg_frame) (by wg_frame) hW12
  have hF03 := fAcc_step ctx kComp _ _ hkLe ldsSnap hLds0 (fFragA 0) (fFragB 1) (fAcc 0 3) 0 3 (by decide) (by decide) (by decide) (by decide) st14 st15 (by wg_frame) (by wg_frame) (by wg_frame) hW03
  have hF13 := fAcc_step ctx kComp _ _ hkLe ldsSnap hLds0 (fFragA 1) (fFragB 1) (fAcc 1 3) 1 3 (by decide) (by decide) (by decide) (by decide) st15 st16 (by wg_frame) (by wg_frame) (by wg_frame) hW13
  exact hCont st16 (by wg_meta) (by wg_lds_eq) (by wg_frame)
    ⟨by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame⟩

lemma fastInterleavedStage_ok (hk : HKernel) (hSmem : hk.smemTiles = multiWaveSmemTiles128)
    {hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT}
    (ctx : FastCtx hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT) (gmemStageA gmemStageB : TileReg)
    (stageComp stageLoad kComp kStage : Nat) (hkLe : kComp ≤ kMax) (hsC : stageComp < 2) (hsL : stageLoad < 2)
    (hGS : (tileRegBase gmemStageA + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemStageA) ∧
           (tileRegBase gmemStageB + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemStageB))
    (st0 : HWgMatrixState 8)
    (hLds0 : WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageComp) (8192 + 4096 * stageComp) kComp st0.lds)
    (hGm0 : WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gmemStageA gmemStageB kStage st0)
    (hAcc0 : FastAccInv wgX wgY Amat BmatT kComp st0) (syncTail : HStmt) {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ stF : HWgMatrixState 8, WgStateMetaEq stF st0 →
      WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageLoad) (8192 + 4096 * stageLoad) kStage stF.lds →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, r < 16 ∨ 112 ≤ r → stF.vregs w l r = st0.vregs w l r) →
      FastAccInv wgX wgY Amat BmatT (kComp + 1) stF →
      HWgMatrixExecWP hk 8 syncTail stF Q) :
    HWgMatrixExecWP hk 8
      (fastCols01Stmt stageComp (.seq (.stageToSmem 0 gmemStageA stageLoad .b128) (.seq (.stageToSmem 1 gmemStageB stageLoad .b128) (fastCols23Stmt syncTail)))) st0 Q := by
  have hOffA := fastSmemOffA stageLoad hsL; have hOffB := fastSmemOffB stageLoad hsL
  refine fastCols01_ok hk hSmem ctx kComp stageComp hkLe hsC st0 hLds0 hAcc0 _ ?_
  intro st10 hM10 hL10 hKeep10 hFrags hMid
  iterate 2 h_wg_mat_step
  rename_i st11 _ hVr11 hLds11 hStA st12 _ hVr12 hLds12 hStB
  have hGmSt10 : WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gmemStageA gmemStageB kStage st10 :=
    ⟨fun w l d hd => by rw [hKeep10 w l _ (by rcases hGS.1 with h | h <;> [left; right] <;> omega)]; exact hGm0.1 w l d hd,
     fun w l d hd => by rw [hKeep10 w l _ (by rcases hGS.2 with h | h <;> [left; right] <;> omega)]; exact hGm0.2 w l d hd⟩
  have hLdsSt12 := wgStage_lds_ok hbmInit ptrA ptrB wgX wgY K kStage gmemStageA gmemStageB
    (4096 * stageLoad) (8192 + 4096 * stageLoad) (by omega) st10 st11 st12 hGmSt10 hVr11
    (by simpa only [hSmem, hOffB] using hLds12)
    (by simpa only [hSmem, hOffA] using hStA)
    (by simpa only [hSmem, hOffB] using hStB)
  have hVeq : st12.vregs = st10.vregs := hVr12.trans hVr11
  refine fastCols23_ok hk ctx kComp stageComp hkLe st0.lds hLds0 st12 (by dsimp only [FastFragsLoaded, WgFragSliceOk] at hFrags ⊢; simpa only [hVeq] using hFrags) (by dsimp only [FastMidAccInv, FastAccTileOk] at hMid ⊢; simpa only [hVeq] using hMid) syncTail ?_
  intro stF hMF hLF hKeepF hAccF
  exact hCont stF (by wg_meta) (by rw [hLF]; exact hLdsSt12) (fun w l r hr => by rw [hKeepF w l r hr, hVeq, hKeep10 w l r hr]) hAccF

lemma fastStageBody_ok (hk : HKernel) (hSmem : hk.smemTiles = multiWaveSmemTiles128)
    {hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT}
    (ctx : FastCtx hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT) (gmemLoadA gmemLoadB gmemStageA gmemStageB : TileReg)
    (iterBias stageComp stageLoad : Nat) (hsC : stageComp < 2) (hsL : stageLoad < 2)
    (hDw : gmemLoadA.dwords = 4 ∧ gmemLoadB.dwords = 4 ∧ gmemStageA.dwords = 4 ∧ gmemStageB.dwords = 4)
    (hDisj : (tileRegBase gmemLoadA + 4 ≤ tileRegBase gmemLoadB ∨ tileRegBase gmemLoadB + 4 ≤ tileRegBase gmemLoadA) ∧
      (tileRegBase gmemStageA + 4 ≤ tileRegBase gmemLoadA ∨ tileRegBase gmemLoadA + 4 ≤ tileRegBase gmemStageA) ∧ (tileRegBase gmemStageB + 4 ≤ tileRegBase gmemLoadA ∨ tileRegBase gmemLoadA + 4 ≤ tileRegBase gmemStageB) ∧
      (tileRegBase gmemStageA + 4 ≤ tileRegBase gmemLoadB ∨ tileRegBase gmemLoadB + 4 ≤ tileRegBase gmemStageA) ∧ (tileRegBase gmemStageB + 4 ≤ tileRegBase gmemLoadB ∨ tileRegBase gmemLoadB + 4 ≤ tileRegBase gmemStageB) ∧
      (tileRegBase gmemLoadA + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemLoadA) ∧ (tileRegBase gmemLoadB + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemLoadB) ∧
      (tileRegBase gmemStageA + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemStageA) ∧ (tileRegBase gmemStageB + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemStageB))
    (i kComp kStage : Nat) (hiLt : i < 2 ^ 32) (hkLe : kComp ≤ kMax) (hkLoadLe : 2 * i + iterBias ≤ kMax)
    (st0 : HWgMatrixState 8) (hHbm : st0.hbm = hbmInit) (hWgX : st0.wgX = wgX) (hWgY : st0.wgY = wgY)
    (hPtr0 : st0.ptrs 0 = ptrA) (hPtr1 : st0.ptrs 1 = ptrB) (hU320 : (st0.u32s 0).toNat = K) (hIter : st0.loopIters 0 = BitVec.ofNat 32 i)
    (hLds0 : WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageComp) (8192 + 4096 * stageComp) kComp st0.lds)
    (hGm0 : WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gmemStageA gmemStageB kStage st0) (hAcc0 : FastAccInv wgX wgY Amat BmatT kComp st0)
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ stF : HWgMatrixState 8, WgStateMetaEq stF st0 →
      WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageLoad) (8192 + 4096 * stageLoad) kStage stF.lds →
      WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gmemLoadA gmemLoadB (2 * i + iterBias) stF →
      FastAccInv wgX wgY Amat BmatT (kComp + 1) stF → Q stF) :
    HWgMatrixExecWP hk 8
      (mw128FastStageBody gmemLoadA gmemLoadB gmemStageA gmemStageB (fFragA 0) (fFragB 0) (fFragA 1) (fFragB 1)
        (fAcc 0 0) (fAcc 0 1) (fAcc 0 2) (fAcc 0 3) (fAcc 1 0) (fAcc 1 1) (fAcc 1 2) (fAcc 1 3) iterBias stageComp stageLoad) st0 Q := by
  rcases hDw with ⟨hDwLA, hDwLB, hDwSA, hDwSB⟩; rcases hDisj with ⟨hLALB, hSA, hSB, hSBA, hSBB, hGL_a, hGL_b, hGS_a, hGS_b⟩
  rcases hAcc0 with ⟨hA00, hA01, hA02, hA03, hA10, hA11, hA12, hA13⟩
  dsimp only [mw128FastStageBody]; iterate 2 h_wg_mat_step
  · rename_i st1 _ _ _ hGmA st2 _ _ _ hGmB
    have hLds2 : st2.lds = st0.lds := by wg_lds_eq
    have hGmSt2 : WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gmemStageA gmemStageB kStage st2 := ⟨by wg_frame, by wg_frame⟩
    have hAcc2 : FastAccInv wgX wgY Amat BmatT kComp st2 :=
      ⟨by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame⟩
    refine fastInterleavedStage_ok hk hSmem ctx gmemStageA gmemStageB stageComp stageLoad kComp kStage hkLe hsC hsL ⟨hGS_a, hGS_b⟩
      st2 (hLds2.symm ▸ hLds0) hGmSt2 hAcc2 .syncThreads ?_
    intro stF hMF hLF hKeepF hAccF
    refine .syncThreads stF (hCont stF (by wg_meta) hLF ⟨fun w l d hd => ?_, fun w l d hd => ?_⟩ hAccF)
    · rw [hKeepF w l _ (by rcases hGL_a with h | h <;> [left; right] <;> omega),
          show st2.vregs w l (tileRegBase gmemLoadA + d) = st1.vregs w l (tileRegBase gmemLoadA + d) by wg_frame, hGmA w l d hd]
      simp only [↓reduceIte, hHbm, hPtr0, hWgY, hU320, hIter, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]
    · rw [hKeepF w l _ (by rcases hGL_b with h | h <;> [left; right] <;> omega), hGmB w l d hd]
      simp only [Bool.false_eq_true, ↓reduceIte, show st1.hbm = hbmInit by wg_meta, show st1.ptrs 1 = ptrB by wg_meta,
                 show st1.wgX = wgX by wg_meta, congrArg BitVec.toNat (by wg_meta : st1.u32s 0 = st0.u32s 0), hU320,
                 show st1.loopIters 0 = BitVec.ofNat 32 i by wg_meta, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]
  · intro w; rename_i st1 _ _ _ _; rw [show st1.wgX = wgX by wg_meta, congrArg BitVec.toNat (by wg_meta : st1.u32s 0 = st0.u32s 0), hU320, show st1.loopIters 0 = BitVec.ofNat 32 i by wg_meta, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]; exact ctx.boundB' w _ hkLoadLe
  · intro w; rw [hWgY, hU320, hIter, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]; exact ctx.boundA' w _ hkLoadLe

omit [OpLean.Lang.HwFp] in
lemma fastPrologGmem (hbmInit : BitVec 64 → BitVec 32) (ptrA ptrB : BitVec 64)
    (wgX wgY K kt : Nat) (gA gB : TileReg) (stPreA stA stPreB stB stE : HWgMatrixState 8)
    (hVrA : ∀ w l d, d < 4 → stE.vregs w l (tileRegBase gA + d) = stA.vregs w l (tileRegBase gA + d))
    (hVrB : ∀ w l d, d < 4 → stE.vregs w l (tileRegBase gB + d) = stB.vregs w l (tileRegBase gB + d))
    (hMA : stPreA.hbm = hbmInit ∧ stPreA.ptrs 0 = ptrA ∧ stPreA.wgY = wgY ∧ (stPreA.u32s 0).toNat = K)
    (hMB : stPreB.hbm = hbmInit ∧ stPreB.ptrs 1 = ptrB ∧ stPreB.wgX = wgX ∧ (stPreB.u32s 0).toNat = K)
    (hPA : ∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4, stA.vregs w l (tileRegBase gA + d) = stPreA.hbm (stPreA.ptrs 0 + BitVec.ofNat 64 (matTileByteOff (8 * (if true = true then stPreA.wgY else stPreA.wgX) + w.val) (0 * (stPreA.loopIters 0).toNat + kt) (stPreA.u32s 0).toNat l + 4 * d)))
    (hPB : ∀ w : Fin 8, ∀ l : Fin 32, ∀ d < 4, stB.vregs w l (tileRegBase gB + d) = stPreB.hbm (stPreB.ptrs 1 + BitVec.ofNat 64 (matTileByteOff (8 * (if false = true then stPreB.wgY else stPreB.wgX) + w.val) (0 * (stPreB.loopIters 0).toNat + kt) (stPreB.u32s 0).toNat l + 4 * d))) :
    WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gA gB kt stE := by
  refine ⟨fun w l d hd => ?_, fun w l d hd => ?_⟩
  · rw [hVrA w l d hd, hPA w l d hd]; simp [hMA.1, hMA.2.1, hMA.2.2.1, hMA.2.2.2]
  · rw [hVrB w l d hd, hPB w l d hd]; simp [hMB.1, hMB.2.1, hMB.2.2.1, hMB.2.2.2]

omit [OpLean.Lang.HwFp] in
lemma fastLayoutOk (wgX wgY : Nat) :
    (∀ sr sc, sr < 2 → sc < 4 → (mw128FastLayoutC sr sc).waveRowsPerWave = 2 ∧ (mw128FastLayoutC sr sc).waveColsPerWave = 4 ∧ 0 < (mw128FastLayoutC sr sc).waveRowDiv ∧ (mw128FastLayoutC sr sc).subTileRow = sr ∧ (mw128FastLayoutC sr sc).subTileCol = sc) ∧
    (∀ sr sc (w : Fin 8), sr < 2 → sc < 4 → 16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + 16 ≤ 128 * wgY + 128) ∧
    (∀ sr sc (w : Fin 8), sr < 2 → sc < 4 → 16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + 16 ≤ 128 * wgX + 128) :=
  ⟨fun _ _ _ _ => by simp [mw128FastLayoutC], fun sr sc w hsr hsc => by rw [(mw128FastLayoutC_grid sr sc w hsr hsc).1]; have := w.isLt; omega, fun sr sc w hsr hsc => by rw [(mw128FastLayoutC_grid sr sc w hsr hsc).2]; have := w.isLt; omega⟩


-- ===========================================================================
-- 2. Parameterized `128×128×32` GEMM + Epilogue Master Theorem & Combinators
-- ===========================================================================

abbrev FastAccTransformTileOk (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (acc : TileReg) (sr sc kComp : Nat) (f : BitVec 32 → BitVec 32)
    (st : HWgMatrixState 8) : Prop :=
  ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8, st.vregs w l (tileRegBase acc + ele) =
    f (wmmaBlockDotBv Amat BmatT kComp
      (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
      (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l))

abbrev FastAccTransformInv (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (kComp : Nat) (f : BitVec 32 → BitVec 32) (st : HWgMatrixState 8) : Prop :=
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 0 0) 0 0 kComp f st ∧
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 0 1) 0 1 kComp f st ∧
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 0 2) 0 2 kComp f st ∧
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 0 3) 0 3 kComp f st ∧
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 1 0) 1 0 kComp f st ∧
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 1 1) 1 1 kComp f st ∧
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 1 2) 1 2 kComp f st ∧
  FastAccTransformTileOk wgX wgY Amat BmatT (fAcc 1 3) 1 3 kComp f st

lemma fastAccInv_to_transform {wgX wgY : Nat} {Amat BmatT : Nat → Nat → BitVec 16} {kComp : Nat}
    {st : HWgMatrixState 8} (h : FastAccInv wgX wgY Amat BmatT kComp st) :
    FastAccTransformInv wgX wgY Amat BmatT kComp id st := h

private lemma fastEpilogueStore_step (hk : HKernel) (f : BitVec 32 → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N Ktot idx : Nat)
    (hIdx : idx < 8) (hN128 : 128 * wgX + 128 ≤ N)
    (hBoundC : 4 * ((128 * wgY + 128) * N + (128 * wgX + 128)) < 2 ^ 32)
    (hLSp : ∀ sr sc, sr < 2 → sc < 4 →
      (mw128FastLayoutC sr sc).waveRowsPerWave = 2 ∧
      (mw128FastLayoutC sr sc).waveColsPerWave = 4 ∧
      0 < (mw128FastLayoutC sr sc).waveRowDiv ∧
      (mw128FastLayoutC sr sc).subTileRow = sr ∧
      (mw128FastLayoutC sr sc).subTileCol = sc)
    (hLRo : ∀ sr sc (w : Fin 8), sr < 2 → sc < 4 →
      16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + 16 ≤ 128 * wgY + 128)
    (hLCo : ∀ sr sc (w : Fin 8), sr < 2 → sc < 4 →
      16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + 16 ≤ 128 * wgX + 128)
    (Amat BmatT : Nat → Nat → BitVec 16)
    (st : HWgMatrixState 8) (acc : TileReg) (rest : HStmt)
    (hU32N : (st.u32s 1).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs 2 = ptrC)
    (hAcc : ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        f (wmmaBlockDotBv Amat BmatT Ktot
            (16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC (idx / 4) (idx % 4))) + wmmaRowOf l ele)
            (16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC (idx / 4) (idx % 4))) + wmmaColOf l)))
    (hPrev : ∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY idx R C →
      C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = f (wmmaBlockDotBv Amat BmatT Ktot R C))
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY idx R C →
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      st'.wgX = wgX → st'.wgY = wgY → st'.ptrs 2 = ptrC →
      st'.u32s 1 = st.u32s 1 → st'.vregs = st.vregs →
      (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY (idx + 1) R C →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = f (wmmaBlockDotBv Amat BmatT Ktot R C)) →
      (∀ a : BitVec 64,
        (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY (idx + 1) R C →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      HWgMatrixExecWP hk 8 rest st' Q) :
    HWgMatrixExecWP hk 8
      (.seq (.storeMatrixTile acc 2 1 32 32 .b32 (mw128FastLayoutC (idx / 4) (idx % 4))) rest) st Q := by
  let lay := mw128FastLayoutC (idx / 4) (idx % 4)
  obtain ⟨⟨hRP, hCP, hDP⟩, hCB, hBnd, hDisj⟩ :=
    wgStore_gridHyp mw128FastLayoutC ptrC wgX wgY N (128 * wgY + 128) (128 * wgX + 128) idx
      hIdx hN128 hBoundC hLSp hLRo hLCo
  let P : HWgMatrixState 8 → Prop := fun st' =>
    st'.wgX = wgX ∧ st'.wgY = wgY ∧ st'.ptrs 2 = ptrC ∧
    st'.u32s 1 = st.u32s 1 ∧ st'.vregs = st.vregs ∧
    (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY (idx + 1) R C → C < N → 4 * (R * N + C) < 2 ^ 32 →
      st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = f (wmmaBlockDotBv Amat BmatT Ktot R C)) ∧
    (∀ a : BitVec 64,
      (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY (idx + 1) R C →
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st'.hbm a = hbmInit a)
  refine HWgMatrixExecWP.seq P Q (.storeMatrixTile acc 2 1 32 32 .b32 lay st ?_) ?_
  · refine ⟨by simpa [hWgX, hU32N] using hCB, by simpa [hWgX, hWgY, hU32N] using hBnd, ?_⟩
    refine ⟨hWgX, hWgY, hPtrC, rfl, rfl, ?_, ?_⟩
    · intro R C ⟨k, hkLt, hSub⟩ hCN hRC32
      dsimp only
      rw [hPtrC, hWgX, hWgY, hU32N]
      rcases Nat.lt_succ_iff_lt_or_eq.mp hkLt with hlt | rfl
      · rw [matStoreWgHbm_outside 8 st.hbm ptrC wgX wgY N lay _ _
          (fun w r c hr hc => hDisj R C ⟨k, hlt, hSub⟩ hCN hRC32 w r c hr hc)]
        exact hPrev R C ⟨k, hlt, hSub⟩ hCN hRC32
      · rcases hSub with ⟨w, r, c, hr, hc, rfl, rfl⟩
        rw [matStoreWgHbm_in_tile 8 st.hbm ptrC wgX wgY N lay _ hCB hBnd hRP hCP hDP w hr hc]
        rw [hAcc w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) (by omega)]
        have h1 : wmmaRowOf ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) = r := by simp only [wmmaRowOf]; omega
        have h2 : wmmaColOf ⟨(r % 2) * 16 + c, by omega⟩ = c := by simp only [wmmaColOf]; omega
        rw [h1, h2]
    · intro a ha
      dsimp only
      rw [hPtrC, hWgX, hWgY, hU32N]
      rw [matStoreWgHbm_outside 8 st.hbm ptrC wgX wgY N lay _ a
        (fun w r c hr hc => ha _ _ ⟨idx, by omega, ⟨w, r, c, hr, hc, rfl, rfl⟩⟩)]
      exact hFrame a (fun R C ⟨k, hkLt, hSub⟩ => ha R C ⟨k, by omega, hSub⟩)
  · intro st' ⟨h1, h2, h3, h4, h5, h6, h7⟩
    exact hCont st' h1 h2 h3 h4 h5 h6 h7

private lemma fastEpilogueStore_end (hk : HKernel) (f : BitVec 32 → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (ptrC : BitVec 64)
    (wgX wgY N Ktot idx : Nat)
    (hIdx : idx < 8) (hN128 : 128 * wgX + 128 ≤ N)
    (hBoundC : 4 * ((128 * wgY + 128) * N + (128 * wgX + 128)) < 2 ^ 32)
    (hLSp : ∀ sr sc, sr < 2 → sc < 4 →
      (mw128FastLayoutC sr sc).waveRowsPerWave = 2 ∧
      (mw128FastLayoutC sr sc).waveColsPerWave = 4 ∧
      0 < (mw128FastLayoutC sr sc).waveRowDiv ∧
      (mw128FastLayoutC sr sc).subTileRow = sr ∧
      (mw128FastLayoutC sr sc).subTileCol = sc)
    (hLRo : ∀ sr sc (w : Fin 8), sr < 2 → sc < 4 →
      16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC sr sc)) + 16 ≤ 128 * wgY + 128)
    (hLCo : ∀ sr sc (w : Fin 8), sr < 2 → sc < 4 →
      16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC sr sc)) + 16 ≤ 128 * wgX + 128)
    (Amat BmatT : Nat → Nat → BitVec 16)
    (st : HWgMatrixState 8) (acc : TileReg)
    (hU32N : (st.u32s 1).toNat = N)
    (hWgX : st.wgX = wgX) (hWgY : st.wgY = wgY) (hPtrC : st.ptrs 2 = ptrC)
    (hAcc : ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8,
      st.readTile w acc l ele =
        f (wmmaBlockDotBv Amat BmatT Ktot
            (16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC (idx / 4) (idx % 4))) + wmmaRowOf l ele)
            (16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC (idx / 4) (idx % 4))) + wmmaColOf l)))
    (hPrev : ∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY idx R C →
      C < N → 4 * (R * N + C) < 2 ^ 32 →
      st.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = f (wmmaBlockDotBv Amat BmatT Ktot R C))
    (hFrame : ∀ a : BitVec 64,
      (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY idx R C →
        ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
      st.hbm a = hbmInit a)
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY (idx + 1) R C →
        C < N → 4 * (R * N + C) < 2 ^ 32 →
        st'.hbm (ptrC + BitVec.ofNat 64 (4 * (R * N + C))) = f (wmmaBlockDotBv Amat BmatT Ktot R C)) →
      (∀ a : BitVec 64,
        (∀ R C, WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY (idx + 1) R C →
          ptrC + BitVec.ofNat 64 (4 * (R * N + C)) ≠ a) →
        st'.hbm a = hbmInit a) →
      Q st') :
    HWgMatrixExecWP hk 8
      (.storeMatrixTile acc 2 1 32 32 .b32 (mw128FastLayoutC (idx / 4) (idx % 4))) st Q := by
  let lay := mw128FastLayoutC (idx / 4) (idx % 4)
  obtain ⟨⟨hRP, hCP, hDP⟩, hCB, hBnd, hDisj⟩ :=
    wgStore_gridHyp mw128FastLayoutC ptrC wgX wgY N (128 * wgY + 128) (128 * wgX + 128) idx
      hIdx hN128 hBoundC hLSp hLRo hLCo
  refine HWgMatrixExecWP.storeMatrixTile acc 2 1 32 32 .b32 lay st ?_
  refine ⟨by simpa [hWgX, hU32N] using hCB, by simpa [hWgX, hWgY, hU32N] using hBnd, hCont _ ?_ ?_⟩
  · intro R C ⟨k, hkLt, hSub⟩ hCN hRC32
    dsimp only
    rw [hPtrC, hWgX, hWgY, hU32N]
    rcases Nat.lt_succ_iff_lt_or_eq.mp hkLt with hlt | rfl
    · rw [matStoreWgHbm_outside 8 st.hbm ptrC wgX wgY N lay _ _
        (fun w r c hr hc => hDisj R C ⟨k, hlt, hSub⟩ hCN hRC32 w r c hr hc)]
      exact hPrev R C ⟨k, hlt, hSub⟩ hCN hRC32
    · rcases hSub with ⟨w, r, c, hr, hc, rfl, rfl⟩
      rw [matStoreWgHbm_in_tile 8 st.hbm ptrC wgX wgY N lay _ hCB hBnd hRP hCP hDP w hr hc]
      rw [hAcc w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) (by omega)]
      have h1 : wmmaRowOf ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) = r := by simp only [wmmaRowOf]; omega
      have h2 : wmmaColOf ⟨(r % 2) * 16 + c, by omega⟩ = c := by simp only [wmmaColOf]; omega
      rw [h1, h2]
  · intro a ha
    dsimp only
    rw [hPtrC, hWgX, hWgY, hU32N]
    rw [matStoreWgHbm_outside 8 st.hbm ptrC wgX wgY N lay _ a
      (fun w r c hr hc => ha _ _ ⟨idx, by omega, ⟨w, r, c, hr, hc, rfl, rfl⟩⟩)]
    exact hFrame a (fun R C ⟨k, hkLt, hSub⟩ => ha R C ⟨k, by omega, hSub⟩)

lemma fastStore8Tiles_ok (hk : HKernel) (f : BitVec 32 → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (wgX wgY Ktot : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (stAfter : HWgMatrixState 8)
    (hHbm : stAfter.hbm = hbmInit) (hX : stAfter.wgX = wgX) (hY : stAfter.wgY = wgY)
    (hPtr : stAfter.ptrs = ptrs) (hU32 : stAfter.u32s = u32s)
    (hAE : FastAccTransformInv wgX wgY Amat BmatT Ktot f stAfter) :
    HWgMatrixExecWP hk 8 mkFastGemm128Stores stAfter (fun stF =>
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          f (wmmaBlockDotBv Amat BmatT Ktot (128 * wgY + r) (128 * wgX + c))) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a)) := by
  set N := (u32s 1).toNat
  have hPtr2 : stAfter.ptrs 2 = ptrs 2 := congrFun hPtr 2
  have hU1 : (stAfter.u32s 1).toNat = N := congrArg BitVec.toNat (congrFun hU32 1)
  obtain ⟨hLSp, hLRo, hLCo⟩ := fastLayoutOk wgX wgY
  have mkAcc : ∀ idx acc (st : HWgMatrixState 8), idx < 8 →
      FastAccTransformTileOk wgX wgY Amat BmatT acc (idx / 4) (idx % 4) Ktot f st →
      ∀ w l ele, ele < 8 → st.readTile w acc l ele =
        f (wmmaBlockDotBv Amat BmatT Ktot
          (16 * (8 * wgY + waveGridRow w.val (mw128FastLayoutC (idx / 4) (idx % 4))) + wmmaRowOf l ele)
          (16 * (8 * wgX + waveGridCol w.val (mw128FastLayoutC (idx / 4) (idx % 4))) + wmmaColOf l)) := by
    intro idx acc st hidx hA w l ele hele
    have hg := mw128FastLayoutC_grid (idx / 4) (idx % 4) w (by omega) (by omega)
    simpa [HWgMatrixState.readTile, hg.1, hg.2] using hA w l ele hele
  dsimp only [mkFastGemm128Stores]
  refine fastEpilogueStore_step hk f hbmInit (ptrs 2) wgX wgY N Ktot 0 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT stAfter (fAcc 0 0) _
    hU1 hX hY hPtr2 (mkAcc 0 (fAcc 0 0) stAfter (by omega) hAE.1) (fun _ _ ⟨k, hkLt, _⟩ => False.elim (by omega)) (fun _ _ => congrFun hHbm _) (fun s1 x1 y1 p1 u1 v1 P1 F1 => ?_)
  refine fastEpilogueStore_step hk f hbmInit (ptrs 2) wgX wgY N Ktot 1 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT s1 (fAcc 0 1) _
    (by rw [u1]; exact hU1) x1 y1 p1 (mkAcc 1 (fAcc 0 1) s1 (by omega) (fun w l ele hele => by rw [v1]; exact hAE.2.1 w l ele hele)) P1 F1 (fun s2 x2 y2 p2 u2 v2 P2 F2 => ?_)
  refine fastEpilogueStore_step hk f hbmInit (ptrs 2) wgX wgY N Ktot 2 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT s2 (fAcc 0 2) _
    (by rw [u2, u1]; exact hU1) x2 y2 p2 (mkAcc 2 (fAcc 0 2) s2 (by omega) (fun w l ele hele => by rw [v2, v1]; exact hAE.2.2.1 w l ele hele)) P2 F2 (fun s3 x3 y3 p3 u3 v3 P3 F3 => ?_)
  refine fastEpilogueStore_step hk f hbmInit (ptrs 2) wgX wgY N Ktot 3 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT s3 (fAcc 0 3) _
    (by rw [u3, u2, u1]; exact hU1) x3 y3 p3 (mkAcc 3 (fAcc 0 3) s3 (by omega) (fun w l ele hele => by rw [v3, v2, v1]; exact hAE.2.2.2.1 w l ele hele)) P3 F3 (fun s4 x4 y4 p4 u4 v4 P4 F4 => ?_)
  refine fastEpilogueStore_step hk f hbmInit (ptrs 2) wgX wgY N Ktot 4 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT s4 (fAcc 1 0) _
    (by rw [u4, u3, u2, u1]; exact hU1) x4 y4 p4 (mkAcc 4 (fAcc 1 0) s4 (by omega) (fun w l ele hele => by rw [v4, v3, v2, v1]; exact hAE.2.2.2.2.1 w l ele hele)) P4 F4 (fun s5 x5 y5 p5 u5 v5 P5 F5 => ?_)
  refine fastEpilogueStore_step hk f hbmInit (ptrs 2) wgX wgY N Ktot 5 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT s5 (fAcc 1 1) _
    (by rw [u5, u4, u3, u2, u1]; exact hU1) x5 y5 p5 (mkAcc 5 (fAcc 1 1) s5 (by omega) (fun w l ele hele => by rw [v5, v4, v3, v2, v1]; exact hAE.2.2.2.2.2.1 w l ele hele)) P5 F5 (fun s6 x6 y6 p6 u6 v6 P6 F6 => ?_)
  refine fastEpilogueStore_step hk f hbmInit (ptrs 2) wgX wgY N Ktot 6 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT s6 (fAcc 1 2) _
    (by rw [u6, u5, u4, u3, u2, u1]; exact hU1) x6 y6 p6 (mkAcc 6 (fAcc 1 2) s6 (by omega) (fun w l ele hele => by rw [v6, v5, v4, v3, v2, v1]; exact hAE.2.2.2.2.2.2.1 w l ele hele)) P6 F6 (fun s7 x7 y7 p7 u7 v7 P7 F7 => ?_)
  refine fastEpilogueStore_end hk f hbmInit (ptrs 2) wgX wgY N Ktot 7 (by omega) hN128 hBoundC hLSp hLRo hLCo Amat BmatT s7 (fAcc 1 3)
    (by rw [u7, u6, u5, u4, u3, u2, u1]; exact hU1) x7 y7 p7 (mkAcc 7 (fAcc 1 3) s7 (by omega) (fun w l ele hele => by rw [v7, v6, v5, v4, v3, v2, v1]; exact hAE.2.2.2.2.2.2.2 w l ele hele)) P7 F7 fun sF hPF hFF => ?_
  have hCover : ∀ r c, r < 128 → c < 128 → WgGridTilePrefix 8 4 mw128FastLayoutC wgX wgY 8 (128 * wgY + r) (128 * wgX + c) := by
    intro r c hr hc; let k := 4 * ((r / 16) % 2) + (c / 16) % 4; let w : Fin 8 := ⟨2 * ((r / 16) / 2) + (c / 16) / 4, by omega⟩
    have hg := mw128FastLayoutC_grid (k / 4) (k % 4) w (by omega) (by omega)
    exact ⟨k, by omega, w, r % 16, c % 16, by omega, by omega, by dsimp only [k, w] at hg ⊢; rw [hg.1]; omega, by dsimp only [k, w] at hg ⊢; rw [hg.2]; omega⟩
  refine ⟨fun r c hr hc => hPF _ _ (hCover r c hr hc) (by omega) ?_, fun a ha => hFF a ?_⟩
  · have := Nat.mul_le_mul_right N (show 128 * wgY + r ≤ 128 * wgY + 128 by omega); omega
  · rintro R C ⟨k, hkLt, w, r', c', hr', hc', rfl, rfl⟩
    have hg := mw128FastLayoutC_grid (k / 4) (k % 4) w (by omega) (by omega); rw [hg.1, hg.2]; have := w.isLt
    have h128Y : 16 * (8 * wgY) = 128 * wgY := by omega
    have h128X : 16 * (8 * wgX) = 128 * wgX := by omega
    simpa [Nat.mul_add, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, h128Y, h128X] using
      ha (16 * (2 * (w.val / 2) + k / 4) + r') (16 * (4 * (w.val % 2) + k % 4) + c') (by omega) (by omega)

-- ---------------------------------------------------------------------------
-- Composable `.tileMapElem` / `.tileZero` Epilogue Combinators
-- ---------------------------------------------------------------------------

/-- Apply a tile-level `HStmt` constructor uniformly across all 8 `fAcc` accumulators. -/
def mkFastAcc8Seq (stepFn : TileReg → HStmt) : HStmt :=
  .seq (stepFn (fAcc 0 0)) <|
  .seq (stepFn (fAcc 0 1)) <|
  .seq (stepFn (fAcc 0 2)) <|
  .seq (stepFn (fAcc 0 3)) <|
  .seq (stepFn (fAcc 1 0)) <|
  .seq (stepFn (fAcc 1 1)) <|
  .seq (stepFn (fAcc 1 2)) (stepFn (fAcc 1 3))

/-- Uniform constant-value predicate on a scratch 8-dword vector tile (`s.id = 0` or `18 ≤ s.id ≤ 36`). -/
abbrev ScratchValOk (s : TileReg) (c : BitVec 32) (st : HWgMatrixState 8) : Prop :=
  ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8, st.vregs w l (tileRegBase s + ele) = c

omit [OpLean.Lang.HwFp] in
private lemma scratchTile_disjoint_acc {s : TileReg}
    (hs : ¬s.isAccum ∧ (s.id = 0 ∨ (18 ≤ s.id ∧ s.id ≤ 36)) ∧ s.dwords = 8) :
    ∀ d < s.dwords, tileRegBase s + d < 16 ∨ 80 ≤ tileRegBase s + d := by
  intro d hd
  have hBase : tileRegBase s = 8 + 4 * s.id := by
    simp only [tileRegBase, hs.1, Bool.false_eq_true, ↓reduceIte]
    have hIdLt : s.id < 40 := by rcases hs.2.1 with h0 | h18 <;> omega
    rw [Nat.mod_eq_of_lt hIdLt]
  rcases hs.2.1 with h0 | h18
  · left; omega
  · right; omega

omit [OpLean.Lang.HwFp] in
private lemma fAcc_base_eq (sr sc : Nat) (hsr : sr < 2) (hsc : sc < 4) :
    tileRegBase (fAcc sr sc) = 16 + 8 * (4 * sr + sc) := by
  simp only [tileRegBase, fAcc, TileReg.acc, ↓reduceIte]
  rw [Nat.mod_eq_of_lt (by omega : 4 * sr + sc < 28)]

lemma fastAcc_preserve_of_scratch {wgX wgY kComp : Nat} {Amat BmatT f}
    {st st' : HWgMatrixState 8} (hAcc : FastAccTransformInv wgX wgY Amat BmatT kComp f st)
    (hKeep : ∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, 16 ≤ r → r < 80 → st'.vregs w l r = st.vregs w l r) :
    FastAccTransformInv wgX wgY Amat BmatT kComp f st' := by
  have mk : ∀ {sr sc}, sr < 2 → sc < 4 →
      FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp f st →
      FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp f st' := by
    intro sr sc hsr hsc h w l ele hele
    have hB := fAcc_base_eq sr sc hsr hsc
    rw [hKeep w l (tileRegBase (fAcc sr sc) + ele) (by omega) (by omega)]
    exact h w l ele hele
  exact ⟨mk (by omega) (by omega) hAcc.1, mk (by omega) (by omega) hAcc.2.1,
         mk (by omega) (by omega) hAcc.2.2.1, mk (by omega) (by omega) hAcc.2.2.2.1,
         mk (by omega) (by omega) hAcc.2.2.2.2.1, mk (by omega) (by omega) hAcc.2.2.2.2.2.1,
         mk (by omega) (by omega) hAcc.2.2.2.2.2.2.1, mk (by omega) (by omega) hAcc.2.2.2.2.2.2.2⟩

omit [OpLean.Lang.HwFp] in
lemma hWriteSpan_disjoint_eq (vregs : Fin 32 → Nat → BitVec 32)
    (base count r : Nat) (vals : Fin 32 → Nat → BitVec 32) (l : Fin 32)
    (hDis : ∀ d < count, r ≠ base + d) :
    hWriteSpan vregs base count vals l r = vregs l r := by
  rcases Nat.lt_or_ge r base with hlt | hge
  · exact hWriteSpan_lt vregs l hlt
  · have hge' : base + count ≤ r := by
      by_contra hlt'
      exact hDis (r - base) (by omega) (by omega)
    exact hWriteSpan_ge vregs l hge'

lemma tileZero_scratch_ok {hk : HKernel} (s : TileReg)
    (hs : ¬s.isAccum ∧ (s.id = 0 ∨ (18 ≤ s.id ∧ s.id ≤ 36)) ∧ s.dwords = 8)
    (st : HWgMatrixState 8) {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      st'.hbm = st.hbm → st'.lds = st.lds → st'.wgX = st.wgX → st'.wgY = st.wgY →
      st'.ptrs = st.ptrs → st'.u32s = st.u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, (∀ d < 8, r ≠ tileRegBase s + d) →
        st'.vregs w l r = st.vregs w l r) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, 16 ≤ r → r < 80 →
        st'.vregs w l r = st.vregs w l r) →
      ScratchValOk s 0#32 st' →
      Q st') :
    HWgMatrixExecWP hk 8 (.tileZero s) st Q := by
  refine HWgMatrixExecWP.tileZero s st ?_
  refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_ ?_
  · intro w l r hr
    exact hWriteSpan_disjoint_eq (st.vregs w) (tileRegBase s) s.dwords r _ l (fun d hd => hr d (by omega))
  · intro w l r hr1 hr2
    refine hWriteSpan_disjoint_eq (st.vregs w) (tileRegBase s) s.dwords r _ l (fun d hd => ?_)
    have hDis := scratchTile_disjoint_acc hs d hd
    omega
  · intro w l ele hele
    dsimp only
    rw [hWriteSpan_in (st.vregs w) l (by omega)]

lemma tileBroadcast_u32Param_scratch_ok {hk : HKernel} (s : TileReg)
    (hs : ¬s.isAccum ∧ (s.id = 0 ∨ (18 ≤ s.id ∧ s.id ≤ 36)) ∧ s.dwords = 8)
    (paramId : Nat) (st : HWgMatrixState 8) {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      st'.hbm = st.hbm → st'.lds = st.lds → st'.wgX = st.wgX → st'.wgY = st.wgY →
      st'.ptrs = st.ptrs → st'.u32s = st.u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, (∀ d < 8, r ≠ tileRegBase s + d) →
        st'.vregs w l r = st.vregs w l r) →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, 16 ≤ r → r < 80 →
        st'.vregs w l r = st.vregs w l r) →
      ScratchValOk s (st.u32s paramId) st' →
      Q st') :
    HWgMatrixExecWP hk 8 (.tileMapElem s .mov (.u32Param paramId) (.reg s) 0) st Q := by
  refine HWgMatrixExecWP.tileMapElem s .mov (.u32Param paramId) (.reg s) 0 st ?_
  refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_ ?_
  · intro w l r hr
    exact hWriteSpan_disjoint_eq (st.vregs w) (tileRegBase s) s.dwords r _ l (fun d hd => hr d (by omega))
  · intro w l r hr1 hr2
    refine hWriteSpan_disjoint_eq (st.vregs w) (tileRegBase s) s.dwords r _ l (fun d hd => ?_)
    have hDis := scratchTile_disjoint_acc hs d hd
    omega
  · intro w l ele hele
    dsimp only
    rw [hWriteSpan_in (st.vregs w) l (by omega)]
    rfl

private lemma tileMap_singleAcc_step {hk : HKernel} (acc : TileReg)
    (sr sc : Nat) (hsr : sr < 2) (hsc : sc < 4) (hAccEq : acc = fAcc sr sc)
    (op : HMapOp) (src0 src1 : HTileSrc) (flops : Nat)
    (wgX wgY kComp : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (fIn : BitVec 32 → BitVec 32) (fOut : BitVec 32 → BitVec 32)
    (st : HWgMatrixState 8)
    (hOld : FastAccTransformTileOk wgX wgY Amat BmatT acc sr sc kComp fIn st)
    (hVal : ∀ w : Fin 8, ∀ l : Fin 32, ∀ ele < 8,
      bvEvalValuOp (lowerMapOp op) (evalHTileSrc st w l ele src0)
        (if op.isUnaryWgMat then 0#32 else evalHTileSrc st w l ele src1) 0#32 =
      fOut (wmmaBlockDotBv Amat BmatT kComp
        (16 * (8 * wgY + (2 * (w.val / 2) + sr)) + wmmaRowOf l ele)
        (16 * (8 * wgX + (4 * (w.val % 2) + sc)) + wmmaColOf l)))
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      st'.hbm = st.hbm → st'.lds = st.lds → st'.wgX = st.wgX → st'.wgY = st.wgY →
      st'.ptrs = st.ptrs → st'.u32s = st.u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, (r < 16 ∨ 80 ≤ r) → st'.vregs w l r = st.vregs w l r) →
      (∀ sr' sc', sr' < 2 → sc' < 4 → (sr', sc') ≠ (sr, sc) →
        ∀ w l ele, ele < 8 → st'.vregs w l (tileRegBase (fAcc sr' sc') + ele) =
          st.vregs w l (tileRegBase (fAcc sr' sc') + ele)) →
      FastAccTransformTileOk wgX wgY Amat BmatT acc sr sc kComp fOut st' →
      Q st') :
    HWgMatrixExecWP hk 8 (.tileMapElem acc op src0 src1 flops) st Q := by
  have hDw : acc.dwords = 8 := by subst hAccEq; rfl
  have hBase := fAcc_base_eq sr sc hsr hsc
  rw [← hAccEq] at hBase
  refine HWgMatrixExecWP.tileMapElem acc op src0 src1 flops st ?_
  refine hCont _ rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_ ?_
  · intro w l r hr
    exact hWriteSpan_disjoint_eq (st.vregs w) (tileRegBase acc) acc.dwords r _ l (fun d hd => by omega)
  · intro sr' sc' hsr' hsc' hne w l ele hele
    have hB' := fAcc_base_eq sr' sc' hsr' hsc'
    refine hWriteSpan_disjoint_eq (st.vregs w) (tileRegBase acc) acc.dwords _ _ l (fun d hd => ?_)
    have hidxNe : 4 * sr' + sc' ≠ 4 * sr + sc := by
      intro heq; apply hne; ext <;> omega
    omega
  · intro w l ele hele
    dsimp only
    rw [hWriteSpan_in (st.vregs w) l (by omega)]
    exact hVal w l ele hele

lemma tileMapElem_acc8_unary_ok (hk : HKernel) (op : HMapOp) (hUn : op.isUnaryWgMat = true)
    (flops : Nat) (wgX wgY kComp : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (fIn : BitVec 32 → BitVec 32) (st : HWgMatrixState 8)
    (hAcc : FastAccTransformInv wgX wgY Amat BmatT kComp fIn st)
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      st'.hbm = st.hbm → st'.lds = st.lds → st'.wgX = st.wgX → st'.wgY = st.wgY →
      st'.ptrs = st.ptrs → st'.u32s = st.u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, (r < 16 ∨ 80 ≤ r) → st'.vregs w l r = st.vregs w l r) →
      FastAccTransformInv wgX wgY Amat BmatT kComp
        (fun x => bvEvalValuOp (lowerMapOp op) (fIn x) 0#32 0#32) st' →
      Q st') :
    HWgMatrixExecWP hk 8
      (mkFastAcc8Seq (fun acc => .tileMapElem acc op (.reg acc) (.reg acc) flops)) st Q := by
  let fOut := fun x => bvEvalValuOp (lowerMapOp op) (fIn x) 0#32 0#32
  have step1 : ∀ (sr sc : Nat), sr < 2 → sc < 4 → ∀ (stC : HWgMatrixState 8),
      FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp fIn stC →
      ∀ (rest : HStmt) {P : HWgMatrixState 8 → Prop},
      (∀ stN : HWgMatrixState 8,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s → stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        (∀ w l r, (r < 16 ∨ 80 ≤ r) → stN.vregs w l r = stC.vregs w l r) →
        (∀ sr' sc', sr' < 2 → sc' < 4 → (sr', sc') ≠ (sr, sc) →
          ∀ w l ele, ele < 8 → stN.vregs w l (tileRegBase (fAcc sr' sc') + ele) =
            stC.vregs w l (tileRegBase (fAcc sr' sc') + ele)) →
        FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp fOut stN →
        HWgMatrixExecWP hk 8 rest stN P) →
      HWgMatrixExecWP hk 8 (.seq (.tileMapElem (fAcc sr sc) op (.reg (fAcc sr sc)) (.reg (fAcc sr sc)) flops) rest) stC P := by
    intro sr sc hsr hsc stC hOld rest P hC
    refine .seq _ P (tileMap_singleAcc_step (fAcc sr sc) sr sc hsr hsc rfl op (.reg (fAcc sr sc)) (.reg (fAcc sr sc)) flops
      wgX wgY kComp Amat BmatT fIn fOut stC hOld
      (fun w l ele hele => by simp only [evalHTileSrc, hUn, ↓reduceIte, hOld w l ele hele, fOut])
      (fun stN h1 h2 h3 h4 h5 h6 h7 h8 hK hFr hNew => hC stN h1 h2 h3 h4 h5 h6 h7 h8 hK hFr hNew)) (fun _ h => h)
  dsimp only [mkFastAcc8Seq]
  refine step1 0 0 (by omega) (by omega) st hAcc.1 _ fun s1 h11 h12 h13 h14 h15 h16 h17 h18 hK1 hFr1 hN00 => ?_
  refine step1 0 1 (by omega) (by omega) s1 (fun w l ele hele => by rw [hFr1 0 1 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.1 w l ele hele) _ fun s2 h21 h22 h23 h24 h25 h26 h27 h28 hK2 hFr2 hN01 => ?_
  refine step1 0 2 (by omega) (by omega) s2 (fun w l ele hele => by rw [hFr2 0 2 (by omega) (by omega) (by decide) w l ele hele, hFr1 0 2 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.1 w l ele hele) _ fun s3 h31 h32 h33 h34 h35 h36 h37 h38 hK3 hFr3 hN02 => ?_
  refine step1 0 3 (by omega) (by omega) s3 (fun w l ele hele => by rw [hFr3 0 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 0 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 0 3 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.1 w l ele hele) _ fun s4 h41 h42 h43 h44 h45 h46 h47 h48 hK4 hFr4 hN03 => ?_
  refine step1 1 0 (by omega) (by omega) s4 (fun w l ele hele => by rw [hFr4 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 0 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.1 w l ele hele) _ fun s5 h51 h52 h53 h54 h55 h56 h57 h58 hK5 hFr5 hN10 => ?_
  refine step1 1 1 (by omega) (by omega) s5 (fun w l ele hele => by rw [hFr5 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 1 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.1 w l ele hele) _ fun s6 h61 h62 h63 h64 h65 h66 h67 h68 hK6 hFr6 hN11 => ?_
  refine step1 1 2 (by omega) (by omega) s6 (fun w l ele hele => by rw [hFr6 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 2 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.2.1 w l ele hele) _ fun s7 h71 h72 h73 h74 h75 h76 h77 h78 hK7 hFr7 hN12 => ?_
  refine tileMap_singleAcc_step (fAcc 1 3) 1 3 (by omega) (by omega) rfl op (.reg (fAcc 1 3)) (.reg (fAcc 1 3)) flops
    wgX wgY kComp Amat BmatT fIn fOut s7
    (fun w l ele hele => by rw [hFr7 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr6 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 3 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.2.2 w l ele hele)
    (fun w l ele hele => by
      have hOld7 : st.vregs w l (tileRegBase (fAcc 1 3) + ele) = fIn (wmmaBlockDotBv Amat BmatT kComp
          (16 * (8 * wgY + (2 * (w.val / 2) + 1)) + wmmaRowOf l ele)
          (16 * (8 * wgX + (4 * (w.val % 2) + 3)) + wmmaColOf l)) := hAcc.2.2.2.2.2.2.2 w l ele hele
      have hCur7 : s7.vregs w l (tileRegBase (fAcc 1 3) + ele) = st.vregs w l (tileRegBase (fAcc 1 3) + ele) := by
        rw [hFr7 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr6 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 3 (by omega) (by omega) (by decide) w l ele hele]
      simp only [evalHTileSrc, hUn, ↓reduceIte, hCur7, hOld7, fOut])
    (fun s8 h81 h82 h83 h84 h85 h86 h87 h88 hK8 hFr8 hN13 => ?_)
  refine hCont s8 (by simp [h81, h71, h61, h51, h41, h31, h21, h11])
    (by simp [h82, h72, h62, h52, h42, h32, h22, h12])
    (by simp [h83, h73, h63, h53, h43, h33, h23, h13])
    (by simp [h84, h74, h64, h54, h44, h34, h24, h14])
    (by simp [h85, h75, h65, h55, h45, h35, h25, h15])
    (by simp [h86, h76, h66, h56, h46, h36, h26, h16])
    (by simp [h87, h77, h67, h57, h47, h37, h27, h17])
    (by simp [h88, h78, h68, h58, h48, h38, h28, h18])
    (fun w l r hr => by rw [hK8 w l r hr, hK7 w l r hr, hK6 w l r hr, hK5 w l r hr, hK4 w l r hr, hK3 w l r hr, hK2 w l r hr, hK1 w l r hr])
    ⟨fun w l e he => by rw [hFr8 0 0 (by omega) (by omega) (by decide) w l e he, hFr7 0 0 (by omega) (by omega) (by decide) w l e he, hFr6 0 0 (by omega) (by omega) (by decide) w l e he, hFr5 0 0 (by omega) (by omega) (by decide) w l e he, hFr4 0 0 (by omega) (by omega) (by decide) w l e he, hFr3 0 0 (by omega) (by omega) (by decide) w l e he, hFr2 0 0 (by omega) (by omega) (by decide) w l e he]; exact hN00 w l e he,
     fun w l e he => by rw [hFr8 0 1 (by omega) (by omega) (by decide) w l e he, hFr7 0 1 (by omega) (by omega) (by decide) w l e he, hFr6 0 1 (by omega) (by omega) (by decide) w l e he, hFr5 0 1 (by omega) (by omega) (by decide) w l e he, hFr4 0 1 (by omega) (by omega) (by decide) w l e he, hFr3 0 1 (by omega) (by omega) (by decide) w l e he]; exact hN01 w l e he,
     fun w l e he => by rw [hFr8 0 2 (by omega) (by omega) (by decide) w l e he, hFr7 0 2 (by omega) (by omega) (by decide) w l e he, hFr6 0 2 (by omega) (by omega) (by decide) w l e he, hFr5 0 2 (by omega) (by omega) (by decide) w l e he, hFr4 0 2 (by omega) (by omega) (by decide) w l e he]; exact hN02 w l e he,
     fun w l e he => by rw [hFr8 0 3 (by omega) (by omega) (by decide) w l e he, hFr7 0 3 (by omega) (by omega) (by decide) w l e he, hFr6 0 3 (by omega) (by omega) (by decide) w l e he, hFr5 0 3 (by omega) (by omega) (by decide) w l e he]; exact hN03 w l e he,
     fun w l e he => by rw [hFr8 1 0 (by omega) (by omega) (by decide) w l e he, hFr7 1 0 (by omega) (by omega) (by decide) w l e he, hFr6 1 0 (by omega) (by omega) (by decide) w l e he]; exact hN10 w l e he,
     fun w l e he => by rw [hFr8 1 1 (by omega) (by omega) (by decide) w l e he, hFr7 1 1 (by omega) (by omega) (by decide) w l e he]; exact hN11 w l e he,
     fun w l e he => by rw [hFr8 1 2 (by omega) (by omega) (by decide) w l e he]; exact hN12 w l e he,
     hN13⟩

lemma tileMapElem_acc8_binary_reg_ok (hk : HKernel) (op : HMapOp)
    (_hBin : op.isBinaryWgMat = true) (hNotUn : op.isUnaryWgMat = false)
    (s : TileReg) (hs : ¬s.isAccum ∧ (s.id = 0 ∨ (18 ≤ s.id ∧ s.id ≤ 36)) ∧ s.dwords = 8)
    (c : BitVec 32) (flops : Nat) (wgX wgY kComp : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (fIn : BitVec 32 → BitVec 32) (st : HWgMatrixState 8)
    (hScratch : ScratchValOk s c st)
    (hAcc : FastAccTransformInv wgX wgY Amat BmatT kComp fIn st)
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      st'.hbm = st.hbm → st'.lds = st.lds → st'.wgX = st.wgX → st'.wgY = st.wgY →
      st'.ptrs = st.ptrs → st'.u32s = st.u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, (r < 16 ∨ 80 ≤ r) → st'.vregs w l r = st.vregs w l r) →
      FastAccTransformInv wgX wgY Amat BmatT kComp
        (fun x => bvEvalValuOp (lowerMapOp op) (fIn x) c 0#32) st' →
      Q st') :
    HWgMatrixExecWP hk 8
      (mkFastAcc8Seq (fun acc => .tileMapElem acc op (.reg acc) (.reg s) flops)) st Q := by
  let fOut := fun x => bvEvalValuOp (lowerMapOp op) (fIn x) c 0#32
  have hSDis := scratchTile_disjoint_acc hs
  have step1 : ∀ (sr sc : Nat), sr < 2 → sc < 4 → ∀ (stC : HWgMatrixState 8),
      ScratchValOk s c stC →
      FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp fIn stC →
      ∀ (rest : HStmt) {P : HWgMatrixState 8 → Prop},
      (∀ stN : HWgMatrixState 8,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s → stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        (∀ w l r, (r < 16 ∨ 80 ≤ r) → stN.vregs w l r = stC.vregs w l r) →
        (∀ sr' sc', sr' < 2 → sc' < 4 → (sr', sc') ≠ (sr, sc) →
          ∀ w l ele, ele < 8 → stN.vregs w l (tileRegBase (fAcc sr' sc') + ele) =
            stC.vregs w l (tileRegBase (fAcc sr' sc') + ele)) →
        ScratchValOk s c stN →
        FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp fOut stN →
        HWgMatrixExecWP hk 8 rest stN P) →
      HWgMatrixExecWP hk 8 (.seq (.tileMapElem (fAcc sr sc) op (.reg (fAcc sr sc)) (.reg s) flops) rest) stC P := by
    intro sr sc hsr hsc stC hSc hOld rest P hC
    refine .seq _ P (tileMap_singleAcc_step (fAcc sr sc) sr sc hsr hsc rfl op (.reg (fAcc sr sc)) (.reg s) flops
      wgX wgY kComp Amat BmatT fIn fOut stC hOld
      (fun w l ele hele => by simp only [evalHTileSrc, hNotUn, Bool.false_eq_true, ↓reduceIte, hOld w l ele hele, hSc w l ele hele, fOut])
      (fun stN h1 h2 h3 h4 h5 h6 h7 h8 hK hFr hNew => hC stN h1 h2 h3 h4 h5 h6 h7 h8 hK hFr
        (fun w l ele hele => by rw [hK w l _ (hSDis ele (by omega))]; exact hSc w l ele hele) hNew)) (fun _ h => h)
  dsimp only [mkFastAcc8Seq]
  refine step1 0 0 (by omega) (by omega) st hScratch hAcc.1 _ fun s1 h11 h12 h13 h14 h15 h16 h17 h18 hK1 hFr1 hS1 hN00 => ?_
  refine step1 0 1 (by omega) (by omega) s1 hS1 (fun w l ele hele => by rw [hFr1 0 1 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.1 w l ele hele) _ fun s2 h21 h22 h23 h24 h25 h26 h27 h28 hK2 hFr2 hS2 hN01 => ?_
  refine step1 0 2 (by omega) (by omega) s2 hS2 (fun w l ele hele => by rw [hFr2 0 2 (by omega) (by omega) (by decide) w l ele hele, hFr1 0 2 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.1 w l ele hele) _ fun s3 h31 h32 h33 h34 h35 h36 h37 h38 hK3 hFr3 hS3 hN02 => ?_
  refine step1 0 3 (by omega) (by omega) s3 hS3 (fun w l ele hele => by rw [hFr3 0 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 0 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 0 3 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.1 w l ele hele) _ fun s4 h41 h42 h43 h44 h45 h46 h47 h48 hK4 hFr4 hS4 hN03 => ?_
  refine step1 1 0 (by omega) (by omega) s4 hS4 (fun w l ele hele => by rw [hFr4 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 0 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.1 w l ele hele) _ fun s5 h51 h52 h53 h54 h55 h56 h57 h58 hK5 hFr5 hS5 hN10 => ?_
  refine step1 1 1 (by omega) (by omega) s5 hS5 (fun w l ele hele => by rw [hFr5 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 1 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.1 w l ele hele) _ fun s6 h61 h62 h63 h64 h65 h66 h67 h68 hK6 hFr6 hS6 hN11 => ?_
  refine step1 1 2 (by omega) (by omega) s6 hS6 (fun w l ele hele => by rw [hFr6 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 2 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.2.1 w l ele hele) _ fun s7 h71 h72 h73 h74 h75 h76 h77 h78 hK7 hFr7 hS7 hN12 => ?_
  refine tileMap_singleAcc_step (fAcc 1 3) 1 3 (by omega) (by omega) rfl op (.reg (fAcc 1 3)) (.reg s) flops
    wgX wgY kComp Amat BmatT fIn fOut s7
    (fun w l ele hele => by rw [hFr7 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr6 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 3 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.2.2 w l ele hele)
    (fun w l ele hele => by
      have hOld7 : st.vregs w l (tileRegBase (fAcc 1 3) + ele) = fIn (wmmaBlockDotBv Amat BmatT kComp
          (16 * (8 * wgY + (2 * (w.val / 2) + 1)) + wmmaRowOf l ele)
          (16 * (8 * wgX + (4 * (w.val % 2) + 3)) + wmmaColOf l)) := hAcc.2.2.2.2.2.2.2 w l ele hele
      have hCur7 : s7.vregs w l (tileRegBase (fAcc 1 3) + ele) = st.vregs w l (tileRegBase (fAcc 1 3) + ele) := by
        rw [hFr7 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr6 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 3 (by omega) (by omega) (by decide) w l ele hele]
      simp only [evalHTileSrc, hNotUn, Bool.false_eq_true, ↓reduceIte, hCur7, hOld7, hS7 w l ele hele, fOut])
    (fun s8 h81 h82 h83 h84 h85 h86 h87 h88 hK8 hFr8 hN13 => ?_)
  refine hCont s8 (by simp [h81, h71, h61, h51, h41, h31, h21, h11])
    (by simp [h82, h72, h62, h52, h42, h32, h22, h12])
    (by simp [h83, h73, h63, h53, h43, h33, h23, h13])
    (by simp [h84, h74, h64, h54, h44, h34, h24, h14])
    (by simp [h85, h75, h65, h55, h45, h35, h25, h15])
    (by simp [h86, h76, h66, h56, h46, h36, h26, h16])
    (by simp [h87, h77, h67, h57, h47, h37, h27, h17])
    (by simp [h88, h78, h68, h58, h48, h38, h28, h18])
    (fun w l r hr => by rw [hK8 w l r hr, hK7 w l r hr, hK6 w l r hr, hK5 w l r hr, hK4 w l r hr, hK3 w l r hr, hK2 w l r hr, hK1 w l r hr])
    ⟨fun w l e he => by rw [hFr8 0 0 (by omega) (by omega) (by decide) w l e he, hFr7 0 0 (by omega) (by omega) (by decide) w l e he, hFr6 0 0 (by omega) (by omega) (by decide) w l e he, hFr5 0 0 (by omega) (by omega) (by decide) w l e he, hFr4 0 0 (by omega) (by omega) (by decide) w l e he, hFr3 0 0 (by omega) (by omega) (by decide) w l e he, hFr2 0 0 (by omega) (by omega) (by decide) w l e he]; exact hN00 w l e he,
     fun w l e he => by rw [hFr8 0 1 (by omega) (by omega) (by decide) w l e he, hFr7 0 1 (by omega) (by omega) (by decide) w l e he, hFr6 0 1 (by omega) (by omega) (by decide) w l e he, hFr5 0 1 (by omega) (by omega) (by decide) w l e he, hFr4 0 1 (by omega) (by omega) (by decide) w l e he, hFr3 0 1 (by omega) (by omega) (by decide) w l e he]; exact hN01 w l e he,
     fun w l e he => by rw [hFr8 0 2 (by omega) (by omega) (by decide) w l e he, hFr7 0 2 (by omega) (by omega) (by decide) w l e he, hFr6 0 2 (by omega) (by omega) (by decide) w l e he, hFr5 0 2 (by omega) (by omega) (by decide) w l e he, hFr4 0 2 (by omega) (by omega) (by decide) w l e he]; exact hN02 w l e he,
     fun w l e he => by rw [hFr8 0 3 (by omega) (by omega) (by decide) w l e he, hFr7 0 3 (by omega) (by omega) (by decide) w l e he, hFr6 0 3 (by omega) (by omega) (by decide) w l e he, hFr5 0 3 (by omega) (by omega) (by decide) w l e he]; exact hN03 w l e he,
     fun w l e he => by rw [hFr8 1 0 (by omega) (by omega) (by decide) w l e he, hFr7 1 0 (by omega) (by omega) (by decide) w l e he, hFr6 1 0 (by omega) (by omega) (by decide) w l e he]; exact hN10 w l e he,
     fun w l e he => by rw [hFr8 1 1 (by omega) (by omega) (by decide) w l e he, hFr7 1 1 (by omega) (by omega) (by decide) w l e he]; exact hN11 w l e he,
     fun w l e he => by rw [hFr8 1 2 (by omega) (by omega) (by decide) w l e he]; exact hN12 w l e he,
     hN13⟩

lemma tileMapElem_acc8_binary_self_ok (hk : HKernel) (op : HMapOp)
    (_hBin : op.isBinaryWgMat = true) (hNotUn : op.isUnaryWgMat = false)
    (flops : Nat) (wgX wgY kComp : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (fIn : BitVec 32 → BitVec 32) (st : HWgMatrixState 8)
    (hAcc : FastAccTransformInv wgX wgY Amat BmatT kComp fIn st)
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ st' : HWgMatrixState 8,
      st'.hbm = st.hbm → st'.lds = st.lds → st'.wgX = st.wgX → st'.wgY = st.wgY →
      st'.ptrs = st.ptrs → st'.u32s = st.u32s → st'.loopIters = st.loopIters → st'.loopLims = st.loopLims →
      (∀ w : Fin 8, ∀ l : Fin 32, ∀ r : Nat, (r < 16 ∨ 80 ≤ r) → st'.vregs w l r = st.vregs w l r) →
      FastAccTransformInv wgX wgY Amat BmatT kComp
        (fun x => bvEvalValuOp (lowerMapOp op) (fIn x) (fIn x) 0#32) st' →
      Q st') :
    HWgMatrixExecWP hk 8
      (mkFastAcc8Seq (fun acc => .tileMapElem acc op (.reg acc) (.reg acc) flops)) st Q := by
  let fOut := fun x => bvEvalValuOp (lowerMapOp op) (fIn x) (fIn x) 0#32
  have step1 : ∀ (sr sc : Nat), sr < 2 → sc < 4 → ∀ (stC : HWgMatrixState 8),
      FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp fIn stC →
      ∀ (rest : HStmt) {P : HWgMatrixState 8 → Prop},
      (∀ stN : HWgMatrixState 8,
        stN.hbm = stC.hbm → stN.lds = stC.lds → stN.wgX = stC.wgX → stN.wgY = stC.wgY →
        stN.ptrs = stC.ptrs → stN.u32s = stC.u32s → stN.loopIters = stC.loopIters → stN.loopLims = stC.loopLims →
        (∀ w l r, (r < 16 ∨ 80 ≤ r) → stN.vregs w l r = stC.vregs w l r) →
        (∀ sr' sc', sr' < 2 → sc' < 4 → (sr', sc') ≠ (sr, sc) →
          ∀ w l ele, ele < 8 → stN.vregs w l (tileRegBase (fAcc sr' sc') + ele) =
            stC.vregs w l (tileRegBase (fAcc sr' sc') + ele)) →
        FastAccTransformTileOk wgX wgY Amat BmatT (fAcc sr sc) sr sc kComp fOut stN →
        HWgMatrixExecWP hk 8 rest stN P) →
      HWgMatrixExecWP hk 8 (.seq (.tileMapElem (fAcc sr sc) op (.reg (fAcc sr sc)) (.reg (fAcc sr sc)) flops) rest) stC P := by
    intro sr sc hsr hsc stC hOld rest P hC
    refine .seq _ P (tileMap_singleAcc_step (fAcc sr sc) sr sc hsr hsc rfl op (.reg (fAcc sr sc)) (.reg (fAcc sr sc)) flops
      wgX wgY kComp Amat BmatT fIn fOut stC hOld
      (fun w l ele hele => by simp only [evalHTileSrc, hNotUn, Bool.false_eq_true, ↓reduceIte, hOld w l ele hele, fOut])
      (fun stN h1 h2 h3 h4 h5 h6 h7 h8 hK hFr hNew => hC stN h1 h2 h3 h4 h5 h6 h7 h8 hK hFr hNew)) (fun _ h => h)
  dsimp only [mkFastAcc8Seq]
  refine step1 0 0 (by omega) (by omega) st hAcc.1 _ fun s1 h11 h12 h13 h14 h15 h16 h17 h18 hK1 hFr1 hN00 => ?_
  refine step1 0 1 (by omega) (by omega) s1 (fun w l ele hele => by rw [hFr1 0 1 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.1 w l ele hele) _ fun s2 h21 h22 h23 h24 h25 h26 h27 h28 hK2 hFr2 hN01 => ?_
  refine step1 0 2 (by omega) (by omega) s2 (fun w l ele hele => by rw [hFr2 0 2 (by omega) (by omega) (by decide) w l ele hele, hFr1 0 2 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.1 w l ele hele) _ fun s3 h31 h32 h33 h34 h35 h36 h37 h38 hK3 hFr3 hN02 => ?_
  refine step1 0 3 (by omega) (by omega) s3 (fun w l ele hele => by rw [hFr3 0 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 0 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 0 3 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.1 w l ele hele) _ fun s4 h41 h42 h43 h44 h45 h46 h47 h48 hK4 hFr4 hN03 => ?_
  refine step1 1 0 (by omega) (by omega) s4 (fun w l ele hele => by rw [hFr4 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 0 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 0 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.1 w l ele hele) _ fun s5 h51 h52 h53 h54 h55 h56 h57 h58 hK5 hFr5 hN10 => ?_
  refine step1 1 1 (by omega) (by omega) s5 (fun w l ele hele => by rw [hFr5 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 1 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 1 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.1 w l ele hele) _ fun s6 h61 h62 h63 h64 h65 h66 h67 h68 hK6 hFr6 hN11 => ?_
  refine step1 1 2 (by omega) (by omega) s6 (fun w l ele hele => by rw [hFr6 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 2 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 2 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.2.1 w l ele hele) _ fun s7 h71 h72 h73 h74 h75 h76 h77 h78 hK7 hFr7 hN12 => ?_
  refine tileMap_singleAcc_step (fAcc 1 3) 1 3 (by omega) (by omega) rfl op (.reg (fAcc 1 3)) (.reg (fAcc 1 3)) flops
    wgX wgY kComp Amat BmatT fIn fOut s7
    (fun w l ele hele => by rw [hFr7 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr6 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 3 (by omega) (by omega) (by decide) w l ele hele]; exact hAcc.2.2.2.2.2.2.2 w l ele hele)
    (fun w l ele hele => by
      have hOld7 : st.vregs w l (tileRegBase (fAcc 1 3) + ele) = fIn (wmmaBlockDotBv Amat BmatT kComp
          (16 * (8 * wgY + (2 * (w.val / 2) + 1)) + wmmaRowOf l ele)
          (16 * (8 * wgX + (4 * (w.val % 2) + 3)) + wmmaColOf l)) := hAcc.2.2.2.2.2.2.2 w l ele hele
      have hCur7 : s7.vregs w l (tileRegBase (fAcc 1 3) + ele) = st.vregs w l (tileRegBase (fAcc 1 3) + ele) := by
        rw [hFr7 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr6 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr5 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr4 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr3 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr2 1 3 (by omega) (by omega) (by decide) w l ele hele, hFr1 1 3 (by omega) (by omega) (by decide) w l ele hele]
      simp only [evalHTileSrc, hNotUn, Bool.false_eq_true, ↓reduceIte, hCur7, hOld7, fOut])
    (fun s8 h81 h82 h83 h84 h85 h86 h87 h88 hK8 hFr8 hN13 => ?_)
  refine hCont s8 (by simp [h81, h71, h61, h51, h41, h31, h21, h11])
    (by simp [h82, h72, h62, h52, h42, h32, h22, h12])
    (by simp [h83, h73, h63, h53, h43, h33, h23, h13])
    (by simp [h84, h74, h64, h54, h44, h34, h24, h14])
    (by simp [h85, h75, h65, h55, h45, h35, h25, h15])
    (by simp [h86, h76, h66, h56, h46, h36, h26, h16])
    (by simp [h87, h77, h67, h57, h47, h37, h27, h17])
    (by simp [h88, h78, h68, h58, h48, h38, h28, h18])
    (fun w l r hr => by rw [hK8 w l r hr, hK7 w l r hr, hK6 w l r hr, hK5 w l r hr, hK4 w l r hr, hK3 w l r hr, hK2 w l r hr, hK1 w l r hr])
    ⟨fun w l e he => by rw [hFr8 0 0 (by omega) (by omega) (by decide) w l e he, hFr7 0 0 (by omega) (by omega) (by decide) w l e he, hFr6 0 0 (by omega) (by omega) (by decide) w l e he, hFr5 0 0 (by omega) (by omega) (by decide) w l e he, hFr4 0 0 (by omega) (by omega) (by decide) w l e he, hFr3 0 0 (by omega) (by omega) (by decide) w l e he, hFr2 0 0 (by omega) (by omega) (by decide) w l e he]; exact hN00 w l e he,
     fun w l e he => by rw [hFr8 0 1 (by omega) (by omega) (by decide) w l e he, hFr7 0 1 (by omega) (by omega) (by decide) w l e he, hFr6 0 1 (by omega) (by omega) (by decide) w l e he, hFr5 0 1 (by omega) (by omega) (by decide) w l e he, hFr4 0 1 (by omega) (by omega) (by decide) w l e he, hFr3 0 1 (by omega) (by omega) (by decide) w l e he]; exact hN01 w l e he,
     fun w l e he => by rw [hFr8 0 2 (by omega) (by omega) (by decide) w l e he, hFr7 0 2 (by omega) (by omega) (by decide) w l e he, hFr6 0 2 (by omega) (by omega) (by decide) w l e he, hFr5 0 2 (by omega) (by omega) (by decide) w l e he, hFr4 0 2 (by omega) (by omega) (by decide) w l e he]; exact hN02 w l e he,
     fun w l e he => by rw [hFr8 0 3 (by omega) (by omega) (by decide) w l e he, hFr7 0 3 (by omega) (by omega) (by decide) w l e he, hFr6 0 3 (by omega) (by omega) (by decide) w l e he, hFr5 0 3 (by omega) (by omega) (by decide) w l e he]; exact hN03 w l e he,
     fun w l e he => by rw [hFr8 1 0 (by omega) (by omega) (by decide) w l e he, hFr7 1 0 (by omega) (by omega) (by decide) w l e he, hFr6 1 0 (by omega) (by omega) (by decide) w l e he]; exact hN10 w l e he,
     fun w l e he => by rw [hFr8 1 1 (by omega) (by omega) (by decide) w l e he, hFr7 1 1 (by omega) (by omega) (by decide) w l e he]; exact hN11 w l e he,
     fun w l e he => by rw [hFr8 1 2 (by omega) (by omega) (by decide) w l e he]; exact hN12 w l e he,
     hN13⟩

omit [OpLean.Lang.HwFp] in
private lemma collectPipelinedLoopLims_stores (ps : List String) (u32s : Nat → BitVec 32)
    (lims : Nat → BitVec 32) :
    collectPipelinedLoopLims ps u32s mkFastGemm128Stores lims = lims := rfl

omit [OpLean.Lang.HwFp] in
private lemma findParamIdx_KH (extraU32Params : List String) :
    findParamIdx? (["K", "N", "KH"] ++ extraU32Params) "KH" = some 2 := by
  simp [findParamIdx?, List.zipIdx]

omit [OpLean.Lang.HwFp] in
private lemma collectPipelinedLoopLims_fastBody (gridName : String) (extraU32Params : List String)
    (epilogue? : Option HStmt) (u32s : Nat → BitVec 32)
    (hEpLims : ∀ ep, epilogue? = some ep →
      ∀ lims, collectPipelinedLoopLims (["K", "N", "KH"] ++ extraU32Params) u32s ep lims = lims) :
    (collectPipelinedLoopLims (["K", "N", "KH"] ++ extraU32Params) u32s
      (mkFastGemm128Body gridName epilogue?) (fun _ => 0#32)) 0 = u32s 2 := by
  cases he : epilogue? with
  | none =>
      simp only [mkFastGemm128Body, collectPipelinedLoopLims, collectPipelinedLoopLims_stores,
        evalPipelinedLoopLim, bvSetIdx]
      rw [findParamIdx_KH]
      simp
  | some ep =>
      simp only [mkFastGemm128Body, collectPipelinedLoopLims, collectPipelinedLoopLims_stores,
        hEpLims ep he, evalPipelinedLoopLim, bvSetIdx]
      rw [findParamIdx_KH]
      simp

set_option maxHeartbeats 800000 in
/-- **`StrongIR`-level correctness of the parameterized `128×128×32` GEMM + epilogue kernel**: the
kernel body satisfies the functional postcondition as an `HWgMatrixExecWP` judgment from the
initial `StrongIR` state. This is the kernel-specific part of the proof; the lock-step theorem
`wgFastGemm128_epilogue_refines_hbm_bv` and the instruction-trace theorems of
`OpLean.High.AsyncLowering` are both obtained from it by generic lowering theorems. -/
theorem wgFastGemm128_epilogue_execWP
    (name gridName : String) (extraU32Params : List String) (epilogue? : Option HStmt)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hEpLims : ∀ ep, epilogue? = some ep →
      ∀ lims, collectPipelinedLoopLims (["K", "N", "KH"] ++ extraU32Params)
        u32s ep lims = lims)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (f : BitVec 32 → BitVec 32)
    (hEp : ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      match epilogue? with
      | none => FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) f stPost
      | some ep =>
          HWgMatrixExecWP (mkFastGemm128HK name gridName extraU32Params (some ep)) 8 ep stPost
            (fun stAfter =>
              stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
              stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
              FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) f stAfter)) :
    HWgMatrixExecWP (mkFastGemm128HK name gridName extraU32Params epilogue?) 8
      (mkFastGemm128HK name gridName extraU32Params epilogue?).body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims (mkFastGemm128HK name gridName extraU32Params epilogue?).u32Params
          u32s (mkFastGemm128HK name gridName extraU32Params epilogue?).body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 }
      (fun stF =>
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a)) := by
  let hk := mkFastGemm128HK name gridName extraU32Params epilogue?
  set K := (u32s 0).toNat; set N := (u32s 1).toNat; set kh := (u32s 2).toNat
  have hkhLt : kh < 2 ^ 32 := BitVec.isLt (u32s 2)
  let ctx : FastCtx hbmInit (ptrs 0) (ptrs 1) wgX wgY K (2 * kh + 1) Amat BmatT :=
    { boundA' := fun w kt _ => by have := w.isLt; have := Nat.mul_le_mul_right K (show 16 * (8 * wgY + w.val) + 16 ≤ 128 * wgY + 128 by omega); omega
      boundB' := fun w kt _ => by have := w.isLt; have := Nat.mul_le_mul_right K (show 16 * (8 * wgX + w.val) + 16 ≤ 128 * wgX + 128 by omega); omega
      initA := fun _ tileIdx r j _ _ _ _ _ => by rw [show 16 * (8 * wgY + tileIdx) + r = 128 * wgY + (16 * tileIdx + r) by omega]; exact hInitA _ j (by omega) (by omega)
      initB := fun _ tileIdx c j _ _ _ _ _ => by rw [show 16 * (8 * wgX + tileIdx) + c = 128 * wgX + (16 * tileIdx + c) by omega]; exact hInitB _ j (by omega) (by omega) }
  let Inv (i : Nat) (st : HWgMatrixState 8) : Prop :=
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧ WgLdsStageOk 8 hbmInit (ptrs 0) (ptrs 1) wgX wgY K 0 8192 (2 * i) st.lds ∧
    WgGmemStageOk 8 hbmInit (ptrs 0) (ptrs 1) wgX wgY K (fGmemA 1) (fGmemB 1) (2 * i + 1) st ∧ FastAccInv wgX wgY Amat BmatT (2 * i) st
  let Mid (i : Nat) (st : HWgMatrixState 8) : Prop :=
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧ WgLdsStageOk 8 hbmInit (ptrs 0) (ptrs 1) wgX wgY K 4096 12288 (2 * i + 1) st.lds ∧
    WgGmemStageOk 8 hbmInit (ptrs 0) (ptrs 1) wgX wgY K (fGmemA 0) (fGmemB 0) (2 * i + 2) st ∧ FastAccInv wgX wgY Amat BmatT (2 * i + 1) st
  let PostLoop (st : HWgMatrixState 8) : Prop :=
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧ FastAccInv wgX wgY Amat BmatT (2 * kh + 2) st
  let Q : HWgMatrixState 8 → Prop := fun stF =>
    (∀ r c : Nat, r < 128 → c < 128 → stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c)))) = f (wmmaBlockDotBv Amat BmatT (2 * kh + 2) (128 * wgY + r) (128 * wgX + c))) ∧
    (∀ a : BitVec 64, (∀ r c : Nat, r < 128 → c < 128 → ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c))) ≠ a) → stF.hbm a = hbmInit a)
  let initSt : HWgMatrixState 8 :=
    { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s, loopIters := fun _ => 0#32,
      loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32), vregs := fun _ _ _ => 0#32 }
  have h0H : initSt.hbm = hbmInit := rfl; have h0X : initSt.wgX = wgX := rfl; have h0Y : initSt.wgY = wgY := rfl
  have h0P0 : initSt.ptrs 0 = ptrs 0 := rfl; have h0P1 : initSt.ptrs 1 = ptrs 1 := rfl; have h0U0 : initSt.u32s 0 = u32s 0 := rfl
  have h0P : initSt.ptrs = ptrs := rfl; have h0U : initSt.u32s = u32s := rfl; have h0I : initSt.loopIters 0 = 0#32 := rfl
  have h0L : initSt.loopLims 0 = u32s 2 :=
    collectPipelinedLoopLims_fastBody gridName extraU32Params epilogue? u32s hEpLims
  have hExecWP : HWgMatrixExecWP hk 8 hk.body initSt Q := by
    dsimp only [hk, mkFastGemm128HK, mkFastGemm128Body]
    h_wg_mat_wp; rename_i st8 _ _ _ _
    refine .seq PostLoop Q (.pipelinedLoop Inv Mid kh (by wg_meta) ?_ hkhLt ?_ ?_ ?_ ?_ ?_ ?_) ?_
    · rw [show st8.loopLims 0 = u32s 2 by wg_meta]; simp [kh]
    · h_wg_mat_wp
      · rename_i st9 _ _ _ hPA0 st10 _ _ _ hPB0 st11 _ _ _ hPA1 st12 _ _ _ hPB1 st13 _ hVr13 _ hStA st14 _ _ hLds14 hStB
        have hGm01 := fastPrologGmem hbmInit (ptrs 0) (ptrs 1) wgX wgY K 0 (fGmemA 0) (fGmemB 0) st8 st9 st9 st10 st12 (by wg_frame) (by wg_frame)
          ⟨by wg_meta, by wg_meta, by wg_meta, congrArg BitVec.toNat (by wg_meta : st8.u32s 0 = u32s 0)⟩
          ⟨by wg_meta, by wg_meta, by wg_meta, congrArg BitVec.toNat (by wg_meta : st9.u32s 0 = u32s 0)⟩ hPA0 hPB0
        have hGm11 := fastPrologGmem hbmInit (ptrs 0) (ptrs 1) wgX wgY K 1 (fGmemA 1) (fGmemB 1) st10 st11 st11 st12 st14 (by wg_frame) (by wg_frame)
          ⟨by wg_meta, by wg_meta, by wg_meta, congrArg BitVec.toNat (by wg_meta : st10.u32s 0 = u32s 0)⟩
          ⟨by wg_meta, by wg_meta, by wg_meta, congrArg BitVec.toNat (by wg_meta : st11.u32s 0 = u32s 0)⟩ hPA1 hPB1
        have hLdsP := wgStage_lds_ok hbmInit (ptrs 0) (ptrs 1) wgX wgY K 0 (fGmemA 0) (fGmemB 0) 0 8192 (by omega) st12 st13 st14 hGm01 hVr13
          (by simpa only [hk, mkFastGemm128HK, fastSmemOffB 0 (by decide)] using hLds14)
          (by simpa only [hk, mkFastGemm128HK, fastSmemOffA 0 (by decide)] using hStA)
          (by simpa only [hk, mkFastGemm128HK, fastSmemOffB 0 (by decide)] using hStB)
        have hZero : ∀ acc : TileReg, (∀ w l ele, ele < 8 → st14.vregs w l (tileRegBase acc + ele) = 0#32) →
            ∀ sr sc, FastAccTileOk wgX wgY Amat BmatT acc sr sc 0 st14 := fun acc hz _ _ w l ele hele => by rw [hz w l ele hele, wmmaBlockDotBv_zero]
        exact ⟨by wg_meta, by wg_meta, by wg_meta, by wg_meta, by wg_meta, by wg_meta, hLdsP, hGm11,
          ⟨hZero (fAcc 0 0) (by wg_frame) 0 0, hZero (fAcc 0 1) (by wg_frame) 0 1, hZero (fAcc 0 2) (by wg_frame) 0 2, hZero (fAcc 0 3) (by wg_frame) 0 3,
           hZero (fAcc 1 0) (by wg_frame) 1 0, hZero (fAcc 1 1) (by wg_frame) 1 1, hZero (fAcc 1 2) (by wg_frame) 1 2, hZero (fAcc 1 3) (by wg_frame) 1 3⟩⟩
      · intro w; rename_i st9 _ _ _ _ st10 _ _ _ _ st11 _ _ _ _; simp [show st11.wgX = wgX by wg_meta, congrArg BitVec.toNat (by wg_meta : st11.u32s 0 = u32s 0), show st11.loopIters 0 = 0#32 by wg_meta]; exact ctx.boundB' w 1 (by omega)
      · intro w; rename_i st9 _ _ _ _ st10 _ _ _ _; simp [show st10.wgY = wgY by wg_meta, congrArg BitVec.toNat (by wg_meta : st10.u32s 0 = u32s 0), show st10.loopIters 0 = 0#32 by wg_meta]; exact ctx.boundA' w 1 (by omega)
      · intro w; rename_i st9 _ _ _ _; simp [show st9.wgX = wgX by wg_meta, congrArg BitVec.toNat (by wg_meta : st9.u32s 0 = u32s 0), show st9.loopIters 0 = 0#32 by wg_meta]; exact ctx.boundB' w 0 (by omega)
      · intro w; simp [show st8.wgY = wgY by wg_meta, congrArg BitVec.toNat (by wg_meta : st8.u32s 0 = u32s 0), show st8.loopIters 0 = 0#32 by wg_meta]; exact ctx.boundA' w 0 (by omega)
    · intro i _ stI hInv; exact hInv.2.2.2.2.2.1
    · intro i hi stI ⟨hh, hx, hy, hp, hu, hit, hl, hg, ha⟩
      exact fastStageBody_ok hk rfl ctx (fGmemA 0) (fGmemB 0) (fGmemA 1) (fGmemB 1) 2 0 1 (by decide) (by decide) (by decide) (by decide)
        i (2 * i) (2 * i + 1) (by omega) (by omega) (by omega) stI hh hx hy (congrFun hp 0) (congrFun hp 1) (congrArg BitVec.toNat (congrFun hu 0)) hit hl hg ha
        (fun stF hMF hLF hGF hAF => ⟨hMF.hbm.trans hh, hMF.wgX.trans hx, hMF.wgY.trans hy, hMF.ptrs.trans hp, hMF.u32s.trans hu, (congrFun hMF.loopIters 0).trans hit, hLF, hGF, hAF⟩)
    · intro i hi stM ⟨hh, hx, hy, hp, hu, hit, hl, hg, ha⟩
      exact fastStageBody_ok hk rfl ctx (fGmemA 1) (fGmemB 1) (fGmemA 0) (fGmemB 0) 3 1 0 (by decide) (by decide) (by decide) (by decide)
        i (2 * i + 1) (2 * i + 2) (by omega) (by omega) (by omega) stM hh hx hy (congrFun hp 0) (congrFun hp 1) (congrArg BitVec.toNat (congrFun hu 0)) hit hl hg ha
        (fun stF hMF hLF hGF hAF => ⟨hMF.hbm.trans hh, hMF.wgX.trans hx, hMF.wgY.trans hy, hMF.ptrs.trans hp, hMF.u32s.trans hu,
          by simp [bvSetIdx, hMF.loopIters, hit, BitVec.ofNat_add], hLF, hGF, hAF⟩)
    · intro stN hInv; exact hInv.2.2.2.2.2.1
    · intro stN ⟨hh, hx, hy, hp, hu, _, hl, hg, ha⟩
      refine fastInterleavedStage_ok hk rfl ctx (fGmemA 1) (fGmemB 1) 0 1 (2 * kh) (2 * kh + 1) (by omega) (by decide) (by decide) (by decide) stN hl hg ha _ ?_
      intro st16 hM16 hLds16 _ hAcc16; h_wg_mat_step; dsimp only [mw128FastComputeStage]
      refine fastCols01_ok hk rfl ctx (2 * kh + 1) 1 (by omega) (by decide) st16 hLds16 hAcc16 _ ?_
      intro st26 hM26 hL26 hKeep26 ⟨gFA0, gFA1, gFB2, gFB3⟩ ⟨gO00, gO01, gO10, gO11, gO02, gO03, gO12, gO13⟩
      h_wg_mat_wp; rename_i st27 _ _ _ hW02 st28 _ _ _ hW12 st29 _ _ _ hW03 st30 _ _ _ hW13
      have hF02 := fAcc_step ctx (2 * kh + 1) 4096 12288 (by omega) st16.lds hLds16 (fFragA 0) (fFragB 0) (fAcc 0 2) 0 2 (by decide) (by decide) (by decide) (by decide) st26 st27 gFA0 gFB2 gO02 hW02
      have hF12 := fAcc_step ctx (2 * kh + 1) 4096 12288 (by omega) st16.lds hLds16 (fFragA 1) (fFragB 0) (fAcc 1 2) 1 2 (by decide) (by decide) (by decide) (by decide) st27 st28 (by wg_frame) (by wg_frame) (by wg_frame) hW12
      have hF03 := fAcc_step ctx (2 * kh + 1) 4096 12288 (by omega) st16.lds hLds16 (fFragA 0) (fFragB 1) (fAcc 0 3) 0 3 (by decide) (by decide) (by decide) (by decide) st28 st29 (by wg_frame) (by wg_frame) (by wg_frame) hW03
      have hF13 := fAcc_step ctx (2 * kh + 1) 4096 12288 (by omega) st16.lds hLds16 (fFragA 1) (fFragB 1) (fAcc 1 3) 1 3 (by decide) (by decide) (by decide) (by decide) st29 st30 (by wg_frame) (by wg_frame) (by wg_frame) hW13
      exact ⟨by wg_meta, by wg_meta, by wg_meta, by wg_meta, by wg_meta,
        ⟨by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame⟩⟩
    · intro stE ⟨hE0, hX, hY, hPE, hUE, hAE⟩
      cases epilogue? with
      | none =>
          dsimp only
          have hAE' := hEp stE hE0 hX hY hPE hUE hAE
          exact fastStore8Tiles_ok hk f hbmInit ptrs u32s wgX wgY (2 * kh + 2) Amat BmatT hN128 hBoundC stE hE0 hX hY hPE hUE hAE'
      | some ep =>
          dsimp only
          refine .seq _ Q (hEp stE hE0 hX hY hPE hUE hAE) fun stAfter ⟨hA1, hA2, hA3, hA4, hA5, hA6⟩ => ?_
          exact fastStore8Tiles_ok hk f hbmInit ptrs u32s wgX wgY (2 * kh + 2) Amat BmatT hN128 hBoundC stAfter hA1 hA2 hA3 hA4 hA5 hA6
  exact hExecWP

/-- **Master Parameterized Cooperative `128×128×32` GEMM + Epilogue Refinement Theorem**:
Factorizes the entire 2-deep VMEM-prefetched hoisted-address pipelined K-loop and `2×4` HBM store
pipeline across all `8!` wave interleavings (`BvWgExec`), isolating any concrete fused epilogue
kernel (`Fast`, `Relu`, `Scale`, and all `Suite B` epilogue variants) strictly to a single local
post-loop epilogue lemma `hEp`. -/
theorem wgFastGemm128_epilogue_refines_hbm_bv
    (name gridName : String) (extraU32Params : List String) (epilogue? : Option HStmt)
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel (mkFastGemm128HK name gridName extraU32Params epilogue?))
    (hWf : (mkFastGemm128HK name gridName extraU32Params epilogue?).wfForWgMatrixRefinement 8 = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hEpLims : ∀ ep, epilogue? = some ep →
      ∀ lims, collectPipelinedLoopLims (["K", "N", "KH"] ++ extraU32Params)
        u32s ep lims = lims)
    (hka : HKernelKernargMatches (mkFastGemm128HK name gridName extraU32Params epilogue?) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (f : BitVec 32 → BitVec 32)
    (hEp : ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      match epilogue? with
      | none => FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) f stPost
      | some ep =>
          HWgMatrixExecWP (mkFastGemm128HK name gridName extraU32Params (some ep)) 8 ep stPost
            (fun stAfter =>
              stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
              stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
              FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) f stAfter)) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState 8 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          f (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hWg, _, hHbmEq, _, _, hQ⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp (mkFastGemm128HK name gridName extraU32Params epilogue?)
      vk hVk hWf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      (wgFastGemm128_epilogue_execWP name gridName extraU32Params epilogue? ptrs u32s hEpLims hbmInit
        wgX wgY Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC f hEp)
  exact ⟨stF, hWg, fun r c hr hc => by rw [hHbmEq]; exact hQ.1 r c hr hc, fun a ha => by rw [hHbmEq]; exact hQ.2 a ha⟩

end OpLean.High
