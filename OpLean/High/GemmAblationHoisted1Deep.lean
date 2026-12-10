/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.GemmAblationDefs
public import OpLean.High.MultiWaveGemmFastLoop

/-!
# 1-Deep `2×4` RDNA3 WMMA GEMM Bit-Exact Refinement (`OpLean.High.GemmAblationHoisted1Deep`)

Functional refinement of the 1-deep-prefetch `128×128` ablation kernels built by
`mkGemm128Ablation1DeepHK` (**Variant C** `gemm128Ablation2x4Hoisted1DeepHK`, hoisted addresses, and
**Variant B** `gemm128Ablation2x4UnhoistedHK`), reusing the `2×4` lemma library of
`OpLean.High.MultiWaveGemmFastLoop`.

The kernel consumes `2 * KH + 1` k-tiles of `16` columns. Loop invariant: at the start of iteration `i`
the eight accumulators hold the block dot product over the first `2 * i` k-tiles and LDS stage `0` holds
k-tile `2 * i`; after half-body 0 they hold `2 * i + 1` k-tiles and LDS stage `1` holds k-tile
`2 * i + 1`. Each half-body issues the global load of the *next* k-tile and stages it into the idle LDS
stage right after the first four fragment loads, i.e. before the two remaining column loads of the
stage being consumed; `abl1DeepStageBody_ok` carries those two loads across the LDS writes.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
/-- Rewrites the LDS snapshot of a fragment load issued after LDS writes that leave the `4096`-byte
stage region `[off, off + 4096)` it reads from untouched. -/
lemma wgFrag_norm_region {off : Nat} {sliceFn : Fin 8 → Nat} {lds0 : Nat → BitVec 32}
    {frag : TileReg} {stLoad stPre : HWgMatrixState 8}
    (hLd : WgFragSliceOk 8 off sliceFn stPre.lds frag stLoad) (hSl : ∀ w, sliceFn w < 8)
    (hLds : ∀ a, off ≤ a → a < off + 4096 → stPre.lds a = lds0 a) :
    WgFragSliceOk 8 off sliceFn lds0 frag stLoad := fun w l d hd => by
  rw [hLd w l d hd]
  have hs := hSl w
  split_ifs with h4
  · have := fragOff_lt512 0 l h4; exact hLds _ (by omega) (by omega)
  · have := fragOff_lt512 1 l (show d - 4 < 4 by omega); exact hLds _ (by omega) (by omega)

/-- One 1-deep half-body: global-load k-tile `2 * i + iterBias` into `gmemA`/`gmemB`, consume LDS stage
`stageComp` (k-tile `kComp`) into the eight accumulators, and stage the freshly loaded k-tile into the
idle LDS stage `stageLoad` in between. -/
lemma abl1DeepStageBody_ok (hk : HKernel) (hSmem : hk.smemTiles = multiWaveSmemTiles128)
    {hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT}
    (ctx : FastCtx hbmInit ptrA ptrB wgX wgY K kMax Amat BmatT) (gmemA gmemB : TileReg)
    (iterBias stageComp stageLoad : Nat) (hsC : stageComp < 2) (hsL : stageLoad < 2) (hsNe : stageComp ≠ stageLoad)
    (hDisj : (tileRegBase gmemA + 4 ≤ tileRegBase gmemB ∨ tileRegBase gmemB + 4 ≤ tileRegBase gmemA) ∧
      (tileRegBase gmemA + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemA) ∧ (tileRegBase gmemB + 4 ≤ 16 ∨ 112 ≤ tileRegBase gmemB))
    (i kComp : Nat) (hiLt : i < 2 ^ 32) (hkLe : kComp ≤ kMax) (hkLoadLe : 2 * i + iterBias ≤ kMax)
    (st0 : HWgMatrixState 8) (hHbm : st0.hbm = hbmInit) (hWgX : st0.wgX = wgX) (hWgY : st0.wgY = wgY)
    (hPtr0 : st0.ptrs 0 = ptrA) (hPtr1 : st0.ptrs 1 = ptrB) (hU320 : (st0.u32s 0).toNat = K) (hIter : st0.loopIters 0 = BitVec.ofNat 32 i)
    (hLds0 : WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageComp) (8192 + 4096 * stageComp) kComp st0.lds)
    (hAcc0 : FastAccInv wgX wgY Amat BmatT kComp st0)
    {Q : HWgMatrixState 8 → Prop}
    (hCont : ∀ stF : HWgMatrixState 8, WgStateMetaEq stF st0 →
      WgLdsStageOk 8 hbmInit ptrA ptrB wgX wgY K (4096 * stageLoad) (8192 + 4096 * stageLoad) (2 * i + iterBias) stF.lds →
      FastAccInv wgX wgY Amat BmatT (kComp + 1) stF → Q stF) :
    HWgMatrixExecWP hk 8
      (mw128Ablation1DeepStageBody gmemA gmemB gmemA gmemB (fFragA 0) (fFragB 0) (fFragA 1) (fFragB 1)
        (fAcc 0 0) (fAcc 0 1) (fAcc 0 2) (fAcc 0 3) (fAcc 1 0) (fAcc 1 1) (fAcc 1 2) (fAcc 1 3) iterBias stageComp stageLoad) st0 Q := by
  rcases hDisj with ⟨hAB, hGA, hGB⟩
  rcases hAcc0 with ⟨hA00, hA01, hA02, hA03, hA10, hA11, hA12, hA13⟩
  have hOffAC := fastSmemOffA stageComp hsC; have hOffBC := fastSmemOffB stageComp hsC
  have hOffAL := fastSmemOffA stageLoad hsL; have hOffBL := fastSmemOffB stageLoad hsL
  dsimp only [mw128Ablation1DeepStageBody]; iterate 2 h_wg_mat_step
  · rename_i st1 _ _ _ hGmA st2 _ _ _ hGmB
    have hGm2 : WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gmemA gmemB (2 * i + iterBias) st2 := by
      refine ⟨fun w l d hd => ?_, fun w l d hd => ?_⟩
      · rw [show st2.vregs w l (tileRegBase gmemA + d) = st1.vregs w l (tileRegBase gmemA + d) by wg_frame, hGmA w l d hd]
        simp only [↓reduceIte, hHbm, hPtr0, hWgY, hU320, hIter, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]
      · rw [hGmB w l d hd]
        simp only [Bool.false_eq_true, ↓reduceIte, show st1.hbm = hbmInit by wg_meta, show st1.ptrs 1 = ptrB by wg_meta,
                   show st1.wgX = wgX by wg_meta, congrArg BitVec.toNat (by wg_meta : st1.u32s 0 = st0.u32s 0), hU320,
                   show st1.loopIters 0 = BitVec.ofNat 32 i by wg_meta, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]
    iterate 12 h_wg_mat_step
    rename_i st3 _ _ _ hLA0 st4 _ _ _ hLB0 st5 _ _ _ hLA1 st6 _ _ _ hLB1 st7 _ hVr7 hLds7 hStA st8 _ hVr8 hLds8 hStB
      st9 _ _ _ hW00 st10 _ _ _ hW10 st11 _ _ _ hLB2 st12 _ _ _ hW01 st13 _ _ _ hW11 st14 _ _ _ hLB3
    have hFA0 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffAC, fSelRow] at hLA0; exact hLA0) (by wg_lds_eq)
    have hFB0 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffBC, fSelCol] at hLB0; exact hLB0) (by wg_lds_eq)
    have hFA1 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffAC, fSelRow] at hLA1; exact hLA1) (by wg_lds_eq)
    have hFB1 := wgFrag_norm (lds0 := st0.lds) (by simp only [hSmem, hOffBC, fSelCol] at hLB1; exact hLB1) (by wg_lds_eq)
    -- Stage the freshly loaded k-tile into the idle stage `stageLoad`; stage `stageComp` is untouched.
    have hGm6 : WgGmemStageOk 8 hbmInit ptrA ptrB wgX wgY K gmemA gmemB (2 * i + iterBias) st6 := ⟨by wg_frame, by wg_frame⟩
    have hF7 : LdsFrame st7 st6 (4096 * stageLoad) (4096 * stageLoad + 512 * 8) := by simpa only [hSmem, hOffAL] using hLds7
    have hF8 : LdsFrame st8 st7 (8192 + 4096 * stageLoad) (8192 + 4096 * stageLoad + 512 * 8) := by simpa only [hSmem, hOffBL] using hLds8
    have hLdsSt8 := wgStage_lds_ok hbmInit ptrA ptrB wgX wgY K (2 * i + iterBias) gmemA gmemB
      (4096 * stageLoad) (8192 + 4096 * stageLoad) (by omega) st6 st7 st8 hGm6 hVr7 hF8
      (by simpa only [hSmem, hOffAL] using hStA) (by simpa only [hSmem, hOffBL] using hStB)
    have hKeepC : ∀ a, 8192 + 4096 * stageComp ≤ a → a < 8192 + 4096 * stageComp + 4096 → st8.lds a = st0.lds a := fun a h1 h2 => by
      rw [hF8.lds_eq a (by omega), hF7.lds_eq a (by omega)]; exact congrFun (by wg_lds_eq : st6.lds = st0.lds) a
    have hFB2 := wgFrag_norm_region (lds0 := st0.lds) (by simp only [hSmem, hOffBC, fSelCol] at hLB2; exact hLB2)
      (fun w => by have := w.isLt; omega) (fun a h1 h2 => by rw [show st10.lds = st8.lds by wg_lds_eq]; exact hKeepC a h1 h2)
    have hFB3 := wgFrag_norm_region (lds0 := st0.lds) (by simp only [hSmem, hOffBC, fSelCol] at hLB3; exact hLB3)
      (fun w => by have := w.isLt; omega) (fun a h1 h2 => by rw [show st13.lds = st8.lds by wg_lds_eq]; exact hKeepC a h1 h2)
    have hO00 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 0) (fFragB 0) (fAcc 0 0) 0 0 (by decide) (by decide) (by decide) (by decide) st8 st9 (by wg_frame) (by wg_frame) (by wg_frame) hW00
    have hO10 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 1) (fFragB 0) (fAcc 1 0) 1 0 (by decide) (by decide) (by decide) (by decide) st9 st10 (by wg_frame) (by wg_frame) (by wg_frame) hW10
    have hO01 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 0) (fFragB 1) (fAcc 0 1) 0 1 (by decide) (by decide) (by decide) (by decide) st11 st12 (by wg_frame) (by wg_frame) (by wg_frame) hW01
    have hO11 := fAcc_step ctx kComp _ _ hkLe st0.lds hLds0 (fFragA 1) (fFragB 1) (fAcc 1 1) 1 1 (by decide) (by decide) (by decide) (by decide) st12 st13 (by wg_frame) (by wg_frame) (by wg_frame) hW11
    refine fastCols23_ok hk ctx kComp stageComp hkLe st0.lds hLds0 st14 ⟨by wg_frame, by wg_frame, by wg_frame, hFB3⟩
      ⟨by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame⟩ .syncThreads ?_
    intro stF hMF hLF _ hAccF
    exact .syncThreads stF (hCont stF (by wg_meta) (by rw [hLF, show st14.lds = st8.lds by wg_lds_eq]; exact hLdsSt8) hAccF)
  · intro w; rename_i st1 _ _ _ _; rw [show st1.wgX = wgX by wg_meta, congrArg BitVec.toNat (by wg_meta : st1.u32s 0 = st0.u32s 0), hU320, show st1.loopIters 0 = BitVec.ofNat 32 i by wg_meta, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]; exact ctx.boundB' w _ hkLoadLe
  · intro w; rw [hWgY, hU320, hIter, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hiLt]; exact ctx.boundA' w _ hkLoadLe

omit [OpLean.Lang.HwFp] in
private lemma collectPipelinedLoopLims_abl1Deep (name : String) (hoist : Option MatrixAddrHoistSpec)
    (u32s : Nat → BitVec 32) :
    (collectPipelinedLoopLims (mkGemm128Ablation1DeepHK name hoist).u32Params u32s
      (mkGemm128Ablation1DeepHK name hoist).body (fun _ => 0#32)) 0 = u32s 2 := by
  have hKH : findParamIdx? ["K", "N", "KH"] "KH" = some 2 := by simp [findParamIdx?, List.zipIdx]
  simp only [mkGemm128Ablation1DeepHK, collectPipelinedLoopLims, evalPipelinedLoopLim, bvSetIdx]
  rw [hKH]
  simp

set_option maxHeartbeats 800000 in
/-- **`StrongIR`-level correctness of the 1-deep `128×128` `2×4` GEMM**: for either address mode
(`hoist`) of `mkGemm128Ablation1DeepHK`, the kernel body satisfies the functional postcondition as
an `HWgMatrixExecWP` judgment from the initial `StrongIR` state. This is the kernel-specific part
of the proof; the lock-step theorem `wgGemm128Ablation1Deep_refines_hbm_bv` and the
instruction-trace theorems of `OpLean.High.AsyncLowering` are both obtained from it by generic
lowering theorems. -/
theorem wgGemm128Ablation1Deep_execWP
    (name : String) (hoist : Option MatrixAddrHoistSpec)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    HWgMatrixExecWP (mkGemm128Ablation1DeepHK name hoist) 8 (mkGemm128Ablation1DeepHK name hoist).body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims (mkGemm128Ablation1DeepHK name hoist).u32Params u32s
          (mkGemm128Ablation1DeepHK name hoist).body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 }
      (fun stF =>
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a)) := by
  let hk := mkGemm128Ablation1DeepHK name hoist
  set K := (u32s 0).toNat; set N := (u32s 1).toNat; set kh := (u32s 2).toNat
  have hkhLt : kh < 2 ^ 32 := BitVec.isLt (u32s 2)
  let ctx : FastCtx hbmInit (ptrs 0) (ptrs 1) wgX wgY K (2 * kh) Amat BmatT :=
    { boundA' := fun w kt _ => by have := w.isLt; have := Nat.mul_le_mul_right K (show 16 * (8 * wgY + w.val) + 16 ≤ 128 * wgY + 128 by omega); omega
      boundB' := fun w kt _ => by have := w.isLt; have := Nat.mul_le_mul_right K (show 16 * (8 * wgX + w.val) + 16 ≤ 128 * wgX + 128 by omega); omega
      initA := fun _ tileIdx r j _ _ _ _ _ => by rw [show 16 * (8 * wgY + tileIdx) + r = 128 * wgY + (16 * tileIdx + r) by omega]; exact hInitA _ j (by omega) (by omega)
      initB := fun _ tileIdx c j _ _ _ _ _ => by rw [show 16 * (8 * wgX + tileIdx) + c = 128 * wgX + (16 * tileIdx + c) by omega]; exact hInitB _ j (by omega) (by omega) }
  let Inv (i : Nat) (st : HWgMatrixState 8) : Prop :=
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧ WgLdsStageOk 8 hbmInit (ptrs 0) (ptrs 1) wgX wgY K 0 8192 (2 * i) st.lds ∧
    FastAccInv wgX wgY Amat BmatT (2 * i) st
  let Mid (i : Nat) (st : HWgMatrixState 8) : Prop :=
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧ WgLdsStageOk 8 hbmInit (ptrs 0) (ptrs 1) wgX wgY K 4096 12288 (2 * i + 1) st.lds ∧
    FastAccInv wgX wgY Amat BmatT (2 * i + 1) st
  let PostLoop (st : HWgMatrixState 8) : Prop :=
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧ FastAccInv wgX wgY Amat BmatT (2 * kh + 1) st
  let Q : HWgMatrixState 8 → Prop := fun stF =>
    (∀ r c : Nat, r < 128 → c < 128 → stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c)))) = wmmaBlockDotBv Amat BmatT (2 * kh + 1) (128 * wgY + r) (128 * wgX + c)) ∧
    (∀ a : BitVec 64, (∀ r c : Nat, r < 128 → c < 128 → ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * N + (128 * wgX + c))) ≠ a) → stF.hbm a = hbmInit a)
  let initSt : HWgMatrixState 8 :=
    { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s, loopIters := fun _ => 0#32,
      loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32), vregs := fun _ _ _ => 0#32 }
  have h0H : initSt.hbm = hbmInit := rfl; have h0X : initSt.wgX = wgX := rfl; have h0Y : initSt.wgY = wgY := rfl
  have h0P0 : initSt.ptrs 0 = ptrs 0 := rfl; have h0P1 : initSt.ptrs 1 = ptrs 1 := rfl; have h0U0 : initSt.u32s 0 = u32s 0 := rfl
  have h0P : initSt.ptrs = ptrs := rfl; have h0U : initSt.u32s = u32s := rfl; have h0I : initSt.loopIters 0 = 0#32 := rfl
  have h0L : initSt.loopLims 0 = u32s 2 := collectPipelinedLoopLims_abl1Deep name hoist u32s
  have hExecWP : HWgMatrixExecWP hk 8 hk.body initSt Q := by
    dsimp only [hk, mkGemm128Ablation1DeepHK]
    h_wg_mat_wp; rename_i st8 _ _ _ _
    refine .seq PostLoop Q (.pipelinedLoop Inv Mid kh (by wg_meta) ?_ hkhLt ?_ ?_ ?_ ?_ ?_ ?_) ?_
    · rw [show st8.loopLims 0 = u32s 2 by wg_meta]; simp [kh]
    · -- Prologue: load k-tile 0 and stage it into LDS stage 0.
      h_wg_mat_wp
      · rename_i st9 _ _ _ hPA0 st10 _ _ _ hPB0 st11 _ hVr11 _ hStA st12 _ _ hLds12 hStB
        have hGm0 := fastPrologGmem hbmInit (ptrs 0) (ptrs 1) wgX wgY K 0 (fGmemA 0) (fGmemB 0) st8 st9 st9 st10 st10 (by wg_frame) (fun _ _ _ _ => rfl)
          ⟨by wg_meta, by wg_meta, by wg_meta, congrArg BitVec.toNat (by wg_meta : st8.u32s 0 = u32s 0)⟩
          ⟨by wg_meta, by wg_meta, by wg_meta, congrArg BitVec.toNat (by wg_meta : st9.u32s 0 = u32s 0)⟩ hPA0 hPB0
        have hLdsP := wgStage_lds_ok hbmInit (ptrs 0) (ptrs 1) wgX wgY K 0 (fGmemA 0) (fGmemB 0) 0 8192 (by omega) st10 st11 st12 hGm0 hVr11
          (by simpa only [hk, mkGemm128Ablation1DeepHK, fastSmemOffB 0 (by decide)] using hLds12)
          (by simpa only [hk, mkGemm128Ablation1DeepHK, fastSmemOffA 0 (by decide)] using hStA)
          (by simpa only [hk, mkGemm128Ablation1DeepHK, fastSmemOffB 0 (by decide)] using hStB)
        have hZero : ∀ acc : TileReg, (∀ w l ele, ele < 8 → st12.vregs w l (tileRegBase acc + ele) = 0#32) →
            ∀ sr sc, FastAccTileOk wgX wgY Amat BmatT acc sr sc 0 st12 := fun acc hz _ _ w l ele hele => by rw [hz w l ele hele, wmmaBlockDotBv_zero]
        exact ⟨by wg_meta, by wg_meta, by wg_meta, by wg_meta, by wg_meta, by wg_meta, hLdsP,
          ⟨hZero (fAcc 0 0) (by wg_frame) 0 0, hZero (fAcc 0 1) (by wg_frame) 0 1, hZero (fAcc 0 2) (by wg_frame) 0 2, hZero (fAcc 0 3) (by wg_frame) 0 3,
           hZero (fAcc 1 0) (by wg_frame) 1 0, hZero (fAcc 1 1) (by wg_frame) 1 1, hZero (fAcc 1 2) (by wg_frame) 1 2, hZero (fAcc 1 3) (by wg_frame) 1 3⟩⟩
      · intro w; rename_i st9 _ _ _ _; simp [show st9.wgX = wgX by wg_meta, congrArg BitVec.toNat (by wg_meta : st9.u32s 0 = u32s 0), show st9.loopIters 0 = 0#32 by wg_meta]; exact ctx.boundB' w 0 (by omega)
      · intro w; simp [show st8.wgY = wgY by wg_meta, congrArg BitVec.toNat (by wg_meta : st8.u32s 0 = u32s 0), show st8.loopIters 0 = 0#32 by wg_meta]; exact ctx.boundA' w 0 (by omega)
    · intro i _ stI hInv; exact hInv.2.2.2.2.2.1
    · -- Half-body 0: load k-tile `2 * i + 1`, consume stage 0 (k-tile `2 * i`), stage into stage 1.
      intro i hi stI ⟨hh, hx, hy, hp, hu, hit, hl, ha⟩
      exact abl1DeepStageBody_ok hk rfl ctx (fGmemA 1) (fGmemB 1) 1 0 1 (by decide) (by decide) (by decide) (by decide)
        i (2 * i) (by omega) (by omega) (by omega) stI hh hx hy (congrFun hp 0) (congrFun hp 1) (congrArg BitVec.toNat (congrFun hu 0)) hit hl ha
        (fun stF hMF hLF hAF => ⟨hMF.hbm.trans hh, hMF.wgX.trans hx, hMF.wgY.trans hy, hMF.ptrs.trans hp, hMF.u32s.trans hu, (congrFun hMF.loopIters 0).trans hit, hLF, hAF⟩)
    · -- Half-body 1: load k-tile `2 * i + 2`, consume stage 1 (k-tile `2 * i + 1`), stage into stage 0.
      intro i hi stM ⟨hh, hx, hy, hp, hu, hit, hl, ha⟩
      exact abl1DeepStageBody_ok hk rfl ctx (fGmemA 0) (fGmemB 0) 2 1 0 (by decide) (by decide) (by decide) (by decide)
        i (2 * i + 1) (by omega) (by omega) (by omega) stM hh hx hy (congrFun hp 0) (congrFun hp 1) (congrArg BitVec.toNat (congrFun hu 0)) hit hl ha
        (fun stF hMF hLF hAF => ⟨hMF.hbm.trans hh, hMF.wgX.trans hx, hMF.wgY.trans hy, hMF.ptrs.trans hp, hMF.u32s.trans hu,
          by simp [bvSetIdx, hMF.loopIters, hit, BitVec.ofNat_add], hLF, hAF⟩)
    · intro stN hInv; exact hInv.2.2.2.2.2.1
    · -- Epilogue: consume the last k-tile `2 * kh` from stage 0.
      intro stN ⟨hh, hx, hy, hp, hu, _, hl, ha⟩
      dsimp only [mw128FastComputeStage]
      refine fastCols01_ok hk rfl ctx (2 * kh) 0 (by omega) (by decide) stN hl ha _ ?_
      intro st26 hM26 hL26 hKeep26 ⟨gFA0, gFA1, gFB2, gFB3⟩ ⟨gO00, gO01, gO10, gO11, gO02, gO03, gO12, gO13⟩
      h_wg_mat_wp; rename_i st27 _ _ _ hW02 st28 _ _ _ hW12 st29 _ _ _ hW03 st30 _ _ _ hW13
      have hF02 := fAcc_step ctx (2 * kh) 0 8192 (by omega) stN.lds hl (fFragA 0) (fFragB 0) (fAcc 0 2) 0 2 (by decide) (by decide) (by decide) (by decide) st26 st27 gFA0 gFB2 gO02 hW02
      have hF12 := fAcc_step ctx (2 * kh) 0 8192 (by omega) stN.lds hl (fFragA 1) (fFragB 0) (fAcc 1 2) 1 2 (by decide) (by decide) (by decide) (by decide) st27 st28 (by wg_frame) (by wg_frame) (by wg_frame) hW12
      have hF03 := fAcc_step ctx (2 * kh) 0 8192 (by omega) stN.lds hl (fFragA 0) (fFragB 1) (fAcc 0 3) 0 3 (by decide) (by decide) (by decide) (by decide) st28 st29 (by wg_frame) (by wg_frame) (by wg_frame) hW03
      have hF13 := fAcc_step ctx (2 * kh) 0 8192 (by omega) stN.lds hl (fFragA 1) (fFragB 1) (fAcc 1 3) 1 3 (by decide) (by decide) (by decide) (by decide) st29 st30 (by wg_frame) (by wg_frame) (by wg_frame) hW13
      exact ⟨by wg_meta, by wg_meta, by wg_meta, by wg_meta, by wg_meta,
        ⟨by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame, by wg_frame⟩⟩
    · intro stE ⟨hE0, hX, hY, hPE, hUE, hAE⟩
      exact fastStore8Tiles_ok hk id hbmInit ptrs u32s wgX wgY (2 * kh + 1) Amat BmatT hN128 hBoundC stE hE0 hX hY hPE hUE
        (fastAccInv_to_transform hAE)
  exact hExecWP

/-- **Master 1-Deep `128×128` `2×4` GEMM Refinement Theorem**: for either address mode (`hoist`) of
`mkGemm128Ablation1DeepHK`, the compiled program run under schedule-universal `BvWgExec` writes
`wmmaBlockDotBv Amat BmatT (2 * KH + 1)` into every word of the CTA's `128×128` C-tile for arbitrary
`BitVec 16` inputs and leaves every other HBM word unchanged. -/
theorem wgGemm128Ablation1Deep_refines_hbm_bv
    (name : String) (hoist : Option MatrixAddrHoistSpec)
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel (mkGemm128Ablation1DeepHK name hoist))
    (hWf : (mkGemm128Ablation1DeepHK name hoist).wfForWgMatrixRefinement 8 = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (mkGemm128Ablation1DeepHK name hoist) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState 8 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hWg, _, hHbmEq, _, _, hQ⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp (mkGemm128Ablation1DeepHK name hoist) vk hVk hWf
      ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      (wgGemm128Ablation1Deep_execWP name hoist ptrs u32s hbmInit wgX wgY Amat BmatT
        hInitA hInitB hBoundA hBoundB hN128 hBoundC)
  exact ⟨stF, hWg, fun r c hr hc => by rw [hHbmEq]; exact hQ.1 r c hr hc, fun a ha => by rw [hHbmEq]; exact hQ.2 a ha⟩

set_option maxHeartbeats 800000 in
/-- **Unrestricted `BitVec 16` End-to-End Theorem for `gemm128Ablation2x4Hoisted1DeepVerified`**
(**Variant C**: `2×4` sub-tiles, hoisted addresses, 1-deep prefetch, `K = 16 * (2 * KH + 1)`):
under schedule-universal `BvWgExec` (all `8!` wave interleavings) and for arbitrary `BitVec 16` matrices
`Amat` and `BmatT`, every entry `(r, c)` of the `128×128` CTA C-tile equals
`wmmaBlockDotBv Amat BmatT (2 * kh + 1) (128 * wgY + r) (128 * wgX + c)`, and all out-of-tile HBM
words preserve `hbmInit` unchanged. -/
theorem gemm128Ablation2x4Hoisted1Deep_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec gemm128Ablation2x4Hoisted1DeepVerified.compiled
        (abiInitBvWorkgroupState 8 32 gemm128Ablation2x4Hoisted1DeepVerified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgGemm128Ablation1Deep_refines_hbm_bv "gemm128_ablation_2x4_hoisted_1deep"
    (some
      { ctaTileWaves := 8
        ldParamId := 0
        waveRowColShift := 1
        waveRowStride := 2
        waveColMask := 1
        waveColStride := 4 })
    gemm128Ablation2x4Hoisted1DeepVerified rfl gemm128Ablation2x4Hoisted1Deep_wf
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC

set_option maxHeartbeats 800000 in
/-- **Unrestricted `BitVec 16` End-to-End Theorem for `gemm128Ablation2x4UnhoistedVerified`**
(**Variant B**: `2×4` sub-tiles, unhoisted addresses, 1-deep prefetch, `K = 16 * (2 * KH + 1)`). -/
theorem gemm128Ablation2x4Unhoisted_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemm128Ablation2x4UnhoistedHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec gemm128Ablation2x4UnhoistedVerified.compiled
        (abiInitBvWorkgroupState 8 32 gemm128Ablation2x4UnhoistedVerified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgGemm128Ablation1Deep_refines_hbm_bv "gemm128_ablation_2x4_unhoisted" none
    gemm128Ablation2x4UnhoistedVerified rfl gemm128Ablation2x4Unhoisted_wf
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC

end OpLean.High
