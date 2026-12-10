/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.FlashAttentionRdna3Defs
public import OpLean.High.MatrixAuto
public import OpLean.High.Tactic

/-!
# End-to-End Bit-Exact `StrongIR` Refinement Proof for RDNA3 FlashAttention-2 (`OpLean.High.FlashAttentionRdna3`)

Proves `flashAttn2Rdna3_wg_refines_hbm_bv` under schedule-universal `BvWgExec` (all `4!` wave
interleavings of 4 Wave32 warps) for arbitrary `BitVec 16` input tensors `Q`, `K`, `VT`,
arbitrary IEEE-754 bit-pattern `scaleLog2e : BitVec 32`, any `KV_TILES` (`N = 64 * KV_TILES, D = 64`),
and full `(BH, N/64)` workgroup coordinates `(wgX, wgY)`:
1. Every entry `(r, d)` inside the `64×64` CTA output block of `O` equals the exact multi-pass
   base-2 FlashAttention-2 specification `fa2FinalOut` computed over `KV_TILES` KV blocks using
   16-lane XOR-butterfly reductions (`faRowReduce16`), FP32 `v_exp_f32` / `v_rcp_f32`, packed
   BF16 LDS reuse (`vPermB32`), and RDNA3 BF16→FP32 WMMA matrix multiplication.
2. Every HBM dword outside this CTA's `64×64` output tile preserves `hbmInit` unchanged.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Bit-Exact Pure FlashAttention-2 Specification & 16-Lane Butterfly Match
-- ===========================================================================

/-- One XOR-butterfly reduction step across the 16 columns `Fin 16` of a WMMA tile row. -/
@[inline] def faRowReduce16Step (op : GValuOp) (xorMask : Nat)
    (f : Fin 16 → BitVec 32) : Fin 16 → BitVec 32 :=
  fun c =>
    bvEvalValuOp op
      (f ⟨(c.val ^^^ xorMask) % 16, Nat.mod_lt _ (by decide)⟩)
      (f c) 0#32

/-- Full 16-lane butterfly reduction (`xor 1, 2, 4, 8`) producing bit-exact per-lane results. -/
@[inline] def faRowReduce16 (op : GValuOp) (f : Fin 16 → BitVec 32) (c : Fin 16) : BitVec 32 :=
  let v1 := faRowReduce16Step op 1 f
  let v2 := faRowReduce16Step op 2 v1
  let v3 := faRowReduce16Step op 4 v2
  faRowReduce16Step op 8 v3 c

omit [OpLean.Lang.HwFp] in
private lemma dsSwizzleBitMode_mod16_all :
    ∀ x : Fin 32,
      (dsSwizzleBitMode 0x041F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 1) % 16) ∧
      (dsSwizzleBitMode 0x081F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 2) % 16) ∧
      (dsSwizzleBitMode 0x101F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 4) % 16) ∧
      (dsSwizzleBitMode 0x201F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 8) % 16) := by
  decide

private lemma rowReduce16Step_eq_faRowReduce16Step (op : GValuOp) (m xorMask : Nat)
    (hm : ∀ x : Fin 32,
      dsSwizzleBitMode m x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ xorMask) % 16)
    (g : Fin 32 → BitVec 32) (f : Fin 16 → BitVec 32) (l : Fin 32)
    (hg : ∀ l' : Fin 32, l'.val / 16 = l.val / 16 →
      g l' = f ⟨l'.val % 16, Nat.mod_lt _ (by decide)⟩) :
    rowReduce16Step op m g l =
      faRowReduce16Step op xorMask f ⟨l.val % 16, Nat.mod_lt _ (by decide)⟩ := by
  have hSw := dsSwizzleBitMode_lt32 m l
  have hDivMod := hm l
  let p : Fin 32 := ⟨dsSwizzleBitMode m l.val, hSw⟩
  have hpHalf : p.val / 16 = l.val / 16 := by dsimp only [p]; rw [hDivMod]; omega
  have hpMod : p.val % 16 = ((l.val % 16) ^^^ xorMask) % 16 := by
    dsimp only [p]; rw [hDivMod]; omega
  simp only [rowReduce16Step, faRowReduce16Step, dite_eq_left_of_eq_true (eq_true hSw)]
  rw [hg l rfl, show g p = f ⟨((l.val % 16) ^^^ xorMask) % 16, Nat.mod_lt _ (by decide)⟩ by
    rw [hg p hpHalf]; congr 1; exact Fin.ext hpMod]

/-- Equivalence between hardware `rowReduce16Op` (`ds_swizzle_b32`) on 32 lanes and pure 16-lane
butterfly reduction `faRowReduce16` whenever all lanes in `l`'s 16-lane half depend only on `l % 16`. -/
theorem rowReduce16Op_eq_faRowReduce16 (op : GValuOp) (g : Fin 32 → BitVec 32)
    (f : Fin 16 → BitVec 32) (l : Fin 32)
    (hg : ∀ l' : Fin 32, l'.val / 16 = l.val / 16 →
      g l' = f ⟨l'.val % 16, Nat.mod_lt _ (by decide)⟩) :
    rowReduce16Op op g l = faRowReduce16 op f ⟨l.val % 16, Nat.mod_lt _ (by decide)⟩ := by
  have hm1 : ∀ x : Fin 32, dsSwizzleBitMode 0x041F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 1) % 16 :=
    fun x => (dsSwizzleBitMode_mod16_all x).1
  have hm2 : ∀ x : Fin 32, dsSwizzleBitMode 0x081F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 2) % 16 :=
    fun x => (dsSwizzleBitMode_mod16_all x).2.1
  have hm4 : ∀ x : Fin 32, dsSwizzleBitMode 0x101F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 4) % 16 :=
    fun x => (dsSwizzleBitMode_mod16_all x).2.2.1
  have hm8 : ∀ x : Fin 32, dsSwizzleBitMode 0x201F x.val = (x.val / 16) * 16 + ((x.val % 16) ^^^ 8) % 16 :=
    fun x => (dsSwizzleBitMode_mod16_all x).2.2.2
  simp only [rowReduce16Op, faRowReduce16]
  refine rowReduce16Step_eq_faRowReduce16Step op 0x201F 8 hm8 _ _ l fun l3 hl3 => ?_
  refine rowReduce16Step_eq_faRowReduce16Step op 0x101F 4 hm4 _ _ l3 fun l2 hl2 => ?_
  refine rowReduce16Step_eq_faRowReduce16Step op 0x081F 2 hm2 _ _ l2 fun l1 hl1 => ?_
  refine rowReduce16Step_eq_faRowReduce16Step op 0x041F 1 hm1 _ _ l1 fun l0 hl0 => ?_
  exact hg l0 (hl0.trans (hl1.trans (hl2.trans hl3)))

/-- Running online-softmax accumulator state for a CTA's `64×64` query block. -/
structure Fa2TileState where
  o : Nat → Nat → BitVec 32
  m : Nat → Nat → BitVec 32
  l : Nat → Nat → BitVec 32

/-- Initial FlashAttention-2 accumulator state (`O = 0, m = -inf, l = 0`). -/
def fa2InitState : Fa2TileState where
  o := fun _ _ => 0#32
  m := fun _ _ => 0xFF800000#32
  l := fun _ _ => 0#32

@[inline] def fa2Score (Qmat Kmat : Nat → Nat → BitVec 16)
    (qBlockBase kBlockBase row col : Nat) : BitVec 32 :=
  wmmaBlockDotBv Qmat Kmat 4 (qBlockBase + row) (kBlockBase + col)

@[inline] def fa2SScaled (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (k row c : Nat) : BitVec 32 :=
  f32Mul scaleLog2e (scoreFn row (16 * k + c))

@[inline] def fa2RowMaxIn (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (row : Nat) (c : Fin 16) : BitVec 32 :=
  f32Max
    (f32Max
      (f32Max (fa2SScaled scaleLog2e scoreFn 0 row c.val)
              (fa2SScaled scaleLog2e scoreFn 1 row c.val))
      (fa2SScaled scaleLog2e scoreFn 2 row c.val))
    (fa2SScaled scaleLog2e scoreFn 3 row c.val)

@[inline] def fa2MNew (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (mPrev : Nat → Nat → BitVec 32) (row c : Nat) : BitVec 32 :=
  f32Max (mPrev row c)
    (faRowReduce16 .fmax (fa2RowMaxIn scaleLog2e scoreFn row) ⟨c % 16, Nat.mod_lt _ (by decide)⟩)

@[inline] def fa2Alpha (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (mPrev : Nat → Nat → BitVec 32) (row c : Nat) : BitVec 32 :=
  HwFp.exp2 (f32Sub (mPrev row c) (fa2MNew scaleLog2e scoreFn mPrev row c))

@[inline] def fa2OScaled (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (fa : Fa2TileState) (row d : Nat) : BitVec 32 :=
  f32Mul (fa.o row d) (fa2Alpha scaleLog2e scoreFn fa.m row (d % 16))

@[inline] def fa2PTile (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (mPrev : Nat → Nat → BitVec 32) (k row c : Nat) : BitVec 32 :=
  HwFp.exp2 (f32Sub (fa2SScaled scaleLog2e scoreFn k row c)
                  (fa2MNew scaleLog2e scoreFn mPrev row c))

@[inline] def fa2PRowSum (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (mPrev : Nat → Nat → BitVec 32) (row : Nat) (c : Fin 16) : BitVec 32 :=
  f32Add
    (f32Add
      (f32Add (fa2PTile scaleLog2e scoreFn mPrev 0 row c.val)
              (fa2PTile scaleLog2e scoreFn mPrev 1 row c.val))
      (fa2PTile scaleLog2e scoreFn mPrev 2 row c.val))
    (fa2PTile scaleLog2e scoreFn mPrev 3 row c.val)

@[inline] def fa2LNew (scaleLog2e : BitVec 32) (scoreFn : Nat → Nat → BitVec 32)
    (fa : Fa2TileState) (row c : Nat) : BitVec 32 :=
  f32Add
    (f32Mul (fa.l row c) (fa2Alpha scaleLog2e scoreFn fa.m row c))
    (faRowReduce16 .fadd (fa2PRowSum scaleLog2e scoreFn fa.m row) ⟨c % 16, Nat.mod_lt _ (by decide)⟩)

/-- Single `N`-slice WMMA BF16 `P · V` accumulation step for `fa2AccumPVStage`. -/
@[inline] def fa2AccumPVStep (VTmat : Nat → Nat → BitVec 16) (vtBlockBase kColBase : Nat)
    (pFn : Nat → Nat → Nat → BitVec 32) (oCur : Nat → Nat → BitVec 32)
    (t row d : Nat) : BitVec 32 :=
  HwFp.wmmaDot
    (fun k => (pFn t row k.val).extractLsb' 16 16)
    (fun k => VTmat (vtBlockBase + d) (kColBase + 16 * t + k.val))
    (oCur row d)

/-- Pure bit-exact state transition for KV tile `kvIdx`. -/
def fa2Step (Qmat Kmat VTmat : Nat → Nat → BitVec 16) (scaleLog2e : BitVec 32)
    (wgX wgY kvTiles kvIdx : Nat) (fa : Fa2TileState) : Fa2TileState :=
  let qBase := 64 * (wgX * kvTiles + wgY)
  let kBase := 64 * (wgX * kvTiles + kvIdx)
  let vtBase := 64 * wgX
  let kColBase := 64 * kvIdx
  let scoreFn := fa2Score Qmat Kmat qBase kBase
  let o0 := fa2OScaled scaleLog2e scoreFn fa
  let pFn := fa2PTile scaleLog2e scoreFn fa.m
  let o1 := fa2AccumPVStep VTmat vtBase kColBase pFn o0 0
  let o2 := fa2AccumPVStep VTmat vtBase kColBase pFn o1 1
  let o3 := fa2AccumPVStep VTmat vtBase kColBase pFn o2 2
  let o4 := fa2AccumPVStep VTmat vtBase kColBase pFn o3 3
  { o := o4
    m := fa2MNew scaleLog2e scoreFn fa.m
    l := fa2LNew scaleLog2e scoreFn fa }

/-- Exact FlashAttention-2 recurrence over `n` KV tiles. -/
def fa2Run (Qmat Kmat VTmat : Nat → Nat → BitVec 16) (scaleLog2e : BitVec 32)
    (wgX wgY kvTiles : Nat) : Nat → Fa2TileState
  | 0 => fa2InitState
  | n + 1 => fa2Step Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles n
      (fa2Run Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles n)

/-- Final normalized output `O[r, d] = f32Mul o[r, d] (HwFp.rcp l[r, d % 16])`. -/
def fa2FinalOut (Qmat Kmat VTmat : Nat → Nat → BitVec 16) (scaleLog2e : BitVec 32)
    (wgX wgY kvTiles : Nat) (row d : Nat) : BitVec 32 :=
  let fa := fa2Run Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles kvTiles
  f32Mul (fa.o row d) (HwFp.rcp (fa.l row (d % 16)))

-- ===========================================================================
-- 2. Context, SMEM/LDS & Accumulator Invariants
-- ===========================================================================

private structure Fa2Ctx (hbmInit : BitVec 64 → BitVec 32)
    (ptrQ ptrK ptrVT : BitVec 64) (wgX wgY kvTiles : Nat)
    (Qmat Kmat VTmat : Nat → Nat → BitVec 16) : Prop where
  initQ : ∀ r j, r < 64 → 2 * j < 64 →
    hbmInit (ptrQ + BitVec.ofNat 64 (2 * ((64 * (wgX * kvTiles + wgY) + r) * 64 + 2 * j))) =
      packBf16Pair (Qmat (64 * (wgX * kvTiles + wgY) + r) (2 * j))
                   (Qmat (64 * (wgX * kvTiles + wgY) + r) (2 * j + 1))
  initK : ∀ kvIdx r j, kvIdx < kvTiles → r < 64 → 2 * j < 64 →
    hbmInit (ptrK + BitVec.ofNat 64 (2 * ((64 * (wgX * kvTiles + kvIdx) + r) * 64 + 2 * j))) =
      packBf16Pair (Kmat (64 * (wgX * kvTiles + kvIdx) + r) (2 * j))
                   (Kmat (64 * (wgX * kvTiles + kvIdx) + r) (2 * j + 1))
  initVT : ∀ dCol kvIdx j, dCol < 64 → kvIdx < kvTiles →
      64 * kvIdx ≤ 2 * j → 2 * j < 64 * kvIdx + 64 →
    hbmInit (ptrVT + BitVec.ofNat 64 (2 * ((64 * wgX + dCol) * (64 * kvTiles) + 2 * j))) =
      packBf16Pair (VTmat (64 * wgX + dCol) (2 * j))
                   (VTmat (64 * wgX + dCol) (2 * j + 1))
  boundQ : 2 * ((64 * (wgX * kvTiles + wgY) + 64) * 64 + 64) < 2 ^ 32
  boundK : 2 * ((64 * (wgX * kvTiles + kvTiles) + 64) * 64 + 64) < 2 ^ 32
  boundVT : 2 * ((64 * wgX + 64) * (64 * kvTiles) + (64 * kvTiles + 16)) < 2 ^ 32

omit [OpLean.Lang.HwFp] in
private lemma fa2SmemOffQ (s : Nat) (hs : s < 4) :
    (lookupSmemTile fa2SmemTiles 0).stageOffset s = 2048 * s := by
  match s with | 0 => decide | 1 => decide | 2 => decide | 3 => decide | _ + 4 => omega

omit [OpLean.Lang.HwFp] in
private lemma fa2SmemOffK (s : Nat) (hs : s < 4) :
    (lookupSmemTile fa2SmemTiles 1).stageOffset s = 8192 + 2048 * s := by
  match s with | 0 => decide | 1 => decide | 2 => decide | 3 => decide | _ + 4 => omega

omit [OpLean.Lang.HwFp] in
private lemma fa2SmemOffV (s : Nat) (hs : s < 4) :
    (lookupSmemTile fa2SmemTiles 2).stageOffset s = 16384 + 2048 * s := by
  match s with | 0 => decide | 1 => decide | 2 => decide | 3 => decide | _ + 4 => omega

omit [OpLean.Lang.HwFp] in
private lemma fa2SmemOffP :
    (lookupSmemTile fa2SmemTiles 3).stageOffset 0 = 24576 := by
  decide

omit [OpLean.Lang.HwFp] in
private lemma fa2SelRow (w : Fin 4) : evalSmemWaveSel w.val (.waveRow 0 1 0) = w.val := by
  have hSh : ∀ x : Fin 4, x.val >>> 0 = x.val := by decide
  simp [evalSmemWaveSel, hSh w]

omit [OpLean.Lang.HwFp] in
private lemma fa2SelCol (w : Fin 4) (c : Nat) : evalSmemWaveSel w.val (.waveCol 0 1 c) = c := by
  have hAn : ∀ x : Fin 4, x.val &&& 0 = 0 := by decide
  simp [evalSmemWaveSel, hAn w]

omit [OpLean.Lang.HwFp] in
private lemma fa2LayoutO_grid (d : Nat) (w : Fin 4) :
    waveGridRow w.val (fa2LayoutO d) = w.val ∧ waveGridCol w.val (fa2LayoutO d) = d := by
  simp [waveGridRow, waveGridCol, fa2LayoutO, Nat.mod_one]

omit [OpLean.Lang.HwFp] in
private lemma matSmemFragOff_add_lt512 (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) :
    matSmemFragOff hb l + 4 * d < 512 := by
  have hAll : ∀ (b : Fin 2) (l' : Fin 32) (d' : Fin 4), matSmemFragOff b.val l' + 4 * d'.val < 512 := by
    decide
  have hMod : matSmemFragOff hb l = matSmemFragOff (hb % 2) l := by
    simp only [matSmemFragOff]; rw [Nat.mod_mod]
  rw [hMod]
  exact hAll ⟨hb % 2, Nat.mod_lt _ (by decide)⟩ l ⟨d, hd⟩

private def Fa2LdsBlockOk (hbmInit : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (tileBase kBase ld baseOff : Nat) (lds : Nat → BitVec 32) : Prop :=
  ∀ (s : Nat), s < 4 → ∀ (w : Fin 4) (hb : Nat), hb < 2 → ∀ (l : Fin 32) (d : Nat), d < 4 →
    lds (baseOff + 2048 * s + 512 * w.val + matSmemFragOff hb l + 4 * d) =
      hbmInit (ptr + BitVec.ofNat 64
        (matTileByteOff (tileBase + w.val) (kBase + s) ld
          ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16)
               have := Nat.mod_lt hb (by omega : 0 < 2)
               omega⟩ + 4 * d))

omit [OpLean.Lang.HwFp] in
private lemma fa2LdsBlockOk_preserve {hbmInit : BitVec 64 → BitVec 32} {ptr : BitVec 64}
    {tileBase kBase ld baseOff : Nat} {lds1 lds0 : Nat → BitVec 32}
    (hOld : Fa2LdsBlockOk hbmInit ptr tileBase kBase ld baseOff lds0)
    (hOut : ∀ a, baseOff ≤ a → a < baseOff + 8192 → lds1 a = lds0 a) :
    Fa2LdsBlockOk hbmInit ptr tileBase kBase ld baseOff lds1 := by
  intro s hs w hb hhb l d hd
  have hFrag := matSmemFragOff_add_lt512 hb l hd
  have hw := w.isLt
  rw [hOut _ (by omega) (by omega)]
  exact hOld s hs w hb hhb l d hd

private abbrev Fa2TileRegEq (tr : TileReg) (valFn : Fin 4 → Fin 32 → Nat → BitVec 32)
    (st : HWgMatrixState 4) : Prop :=
  ∀ (w : Fin 4) (l : Fin 32) (ele : Nat), ele < 8 →
    st.vregs w l (tileRegBase tr + ele) = valFn w l ele

private abbrev Fa2AccOMatches (oFn : Nat → Nat → BitVec 32) (st : HWgMatrixState 4) : Prop :=
  Fa2TileRegEq (fa2AccO 0) (fun w l ele => oFn (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st ∧
  Fa2TileRegEq (fa2AccO 1) (fun w l ele => oFn (16 * w.val + wmmaRowOf l ele) (16 + wmmaColOf l)) st ∧
  Fa2TileRegEq (fa2AccO 2) (fun w l ele => oFn (16 * w.val + wmmaRowOf l ele) (32 + wmmaColOf l)) st ∧
  Fa2TileRegEq (fa2AccO 3) (fun w l ele => oFn (16 * w.val + wmmaRowOf l ele) (48 + wmmaColOf l)) st

private abbrev Fa2StateMatches (fa : Fa2TileState) (st : HWgMatrixState 4) : Prop :=
  Fa2AccOMatches fa.o st ∧
  Fa2TileRegEq fa2AccM (fun w l ele => fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st ∧
  Fa2TileRegEq fa2AccL (fun w l ele => fa.l (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st

private abbrev Fa2ScoresMatch (sFn : Nat → Nat → Nat → BitVec 32) (st : HWgMatrixState 4) : Prop :=
  Fa2TileRegEq (fa2AccS 0) (fun w l ele => sFn 0 (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st ∧
  Fa2TileRegEq (fa2AccS 1) (fun w l ele => sFn 1 (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st ∧
  Fa2TileRegEq (fa2AccS 2) (fun w l ele => sFn 2 (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st ∧
  Fa2TileRegEq (fa2AccS 3) (fun w l ele => sFn 3 (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st

-- ===========================================================================
-- 3. Modular Weakest-Precondition Phase Proofs
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private lemma fa2StageLds_split {baseOff : Nat}
    {lds0 lds1 lds2 lds3 lds4 : Nat → BitVec 32}
    (h1 : ∀ a, a < baseOff + 0 ∨ baseOff + 0 + 2048 ≤ a → lds1 a = lds0 a)
    (h2 : ∀ a, a < baseOff + 2048 ∨ baseOff + 2048 + 2048 ≤ a → lds2 a = lds1 a)
    (h3 : ∀ a, a < baseOff + 4096 ∨ baseOff + 4096 + 2048 ≤ a → lds3 a = lds2 a)
    (h4 : ∀ a, a < baseOff + 6144 ∨ baseOff + 6144 + 2048 ≤ a → lds4 a = lds3 a) :
    (∀ a, a < baseOff ∨ baseOff + 8192 ≤ a → lds4 a = lds0 a) ∧
    (∀ (s : Nat), s < 4 → ∀ (a : Nat),
      baseOff + 2048 * s ≤ a → a < baseOff + 2048 * s + 2048 →
      lds4 a = match s with
        | 0 => lds1 a | 1 => lds2 a | 2 => lds3 a | _ => lds4 a) := by
  refine ⟨fun a ha => ?_, fun s hs a ha1 ha2 => ?_⟩
  · rw [h4 a (by rcases ha with h | h <;> [left; right] <;> omega),
        h3 a (by rcases ha with h | h <;> [left; right] <;> omega),
        h2 a (by rcases ha with h | h <;> [left; right] <;> omega),
        h1 a (by rcases ha with h | h <;> [left; right] <;> omega)]
  · rcases (show s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 by omega) with rfl | rfl | rfl | rfl
    · rw [h4 a (by left; omega), h3 a (by left; omega), h2 a (by left; omega)]; rfl
    · rw [h4 a (by left; omega), h3 a (by left; omega)]; rfl
    · rw [h4 a (by left; omega)]; rfl
    · rfl

private lemma fa2LoadQProlog_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (st0 : HWgMatrixState 4)
    (hHbm : st0.hbm = hbmInit) (hX : st0.wgX = wgX) (hY : st0.wgY = wgY)
    (hPQ : st0.ptrs 0 = ptrQ)
    (hU0 : (st0.u32s 0).toNat = 64 * kvTiles) (hU1 : (st0.u32s 1).toNat = 64) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2LoadQProlog st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      VRegFrame st1 st0 8 16 ∧
      LdsFrame st1 st0 0 8192 ∧
      Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 st1.lds := by
  have hQBase : ∀ (st : HWgMatrixState 4), st.wgX = wgX → st.wgY = wgY →
      (st.u32s 0).toNat = 64 * kvTiles →
      evalMatrixRowBase fa2LayoutQ.rowMode true st.wgX st.wgY (st.loopIters 0).toNat 4 st.u32s =
        16 * (4 * (wgX * kvTiles + wgY)) := by
    intro st hx hy hu0; simp [fa2LayoutQ, evalMatrixRowBase, hx, hy, hu0]; ring
  have hB : ∀ (st : HWgMatrixState 4) (s : Nat) (_ : s < 4),
      st.wgX = wgX → st.wgY = wgY → (st.u32s 0).toNat = 64 * kvTiles →
      (st.u32s 1).toNat = 64 →
      ∀ w : Fin 4, 2 * ((evalMatrixRowBase fa2LayoutQ.rowMode true st.wgX st.wgY (st.loopIters 0).toNat 4 st.u32s +
        16 * w.val + 16) * (st.u32s 1).toNat + (16 * (0 * (st.loopIters 0).toNat + s) + 16)) < 2 ^ 32 := by
    intro st s hs hx hy hu0 hu1 w
    rw [hQBase st hx hy hu0, hu1]
    have hw := w.isLt
    have h1 : (16 * (4 * (wgX * kvTiles + wgY)) + 16 * w.val + 16) * 64 ≤ (64 * (wgX * kvTiles + wgY) + 64) * 64 :=
      Nat.mul_le_mul_right 64 (by omega)
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2 (Nat.add_le_add h1 (by omega))) ctx.boundQ
  have hS0 := fa2SmemOffQ 0 (by decide)
  have hS1 := fa2SmemOffQ 1 (by decide)
  have hS2 := fa2SmemOffQ 2 (by decide)
  have hS3 := fa2SmemOffQ 3 (by decide)
  dsimp only [fa2LoadQProlog]
  iterate 8 (first
    | (refine wgMat_seq_loadMatrixTile_row _ _ _ _ _ _ _ _ _ _ _ _ _ ?_ ?_; swap; intros)
    | h_wg_mat_step)
  · rename_i st1 hM1 hL1 hFr1 hRd0 st2 hM2 hL2 hFr2 hRd1 st3 hM3 hVr3 hLf3 hSt0
      st4 hM4 hL4 hFr4 hRd2 st5 hM5 hVr5 hLf5 hSt1 st6 hM6 hL6 hFr6 hRd3
      st7 hM7 hVr7 hLf7 hSt2 st8 hM8 hVr8 hLf8 hSt3
    apply HWgMatrixExecWP.syncThreads st8
    simp only [flashAttn2Rdna3HK, hS0, hS1, hS2, hS3, Nat.mul_zero, Nat.add_zero] at hLf3 hLf5 hLf7 hLf8 hSt0 hSt1 hSt2 hSt3
    have hSplit := fa2StageLds_split (baseOff := 0) (lds0 := st0.lds) (lds1 := st3.lds) (lds2 := st5.lds) (lds3 := st7.lds) (lds4 := st8.lds)
      (fun a ha => by rw [hLf3 a (by omega), hL2, hL1])
      (fun a ha => by rw [hLf5 a (by omega), hL4])
      (fun a ha => by rw [hLf7 a (by omega), hL6])
      (fun a ha => hLf8 a (by omega))
    refine ⟨by wg_meta, by wg_frame, hSplit.1, ?_⟩
    intro s hs w hb hhb l d hd
    have hFrag := matSmemFragOff_add_lt512 hb l hd
    have hw := w.isLt
    rw [hSplit.2 s hs _ (by omega) (by omega)]
    have hIdxLt : 2 * (l.val % 16) + hb % 2 < 32 := by
      have := Nat.mod_lt l.val (by decide : 0 < 16)
      have := Nat.mod_lt hb (by decide : 0 < 2); omega
    rcases (show s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 by omega) with rfl | rfl | rfl | rfl
    · rw [hSt0 w hb hhb l d hd]
      have hl2 : st2.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) =
          st1.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl2, hRd0 w _ d hd, hQBase st0 hX hY hU0, hHbm, hPQ, hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
    · rw [hSt1 w hb hhb l d hd]
      have hl4 : st4.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) =
          st2.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl4, hRd1 w _ d hd, hQBase st1 (by wg_meta) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st1.u32s 0 = st0.u32s 0) |>.trans hU0),
          show st1.hbm = hbmInit by wg_meta, show st1.ptrs 0 = ptrQ by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st1.u32s 1 = st0.u32s 1) |>.trans hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
    · rw [hSt2 w hb hhb l d hd]
      have hl6 : st6.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) =
          st4.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl6, hRd2 w _ d hd, hQBase st3 (by wg_meta) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st3.u32s 0 = st0.u32s 0) |>.trans hU0),
          show st3.hbm = hbmInit by wg_meta, show st3.ptrs 0 = ptrQ by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st3.u32s 1 = st0.u32s 1) |>.trans hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
    · rw [hSt3 w hb hhb l d hd]
      have hl7 : st7.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) =
          st6.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl7, hRd3 w _ d hd, hQBase st5 (by wg_meta) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st5.u32s 0 = st0.u32s 0) |>.trans hU0),
          show st5.hbm = hbmInit by wg_meta, show st5.ptrs 0 = ptrQ by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st5.u32s 1 = st0.u32s 1) |>.trans hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
  · dsimp only; intro w; exact hB _ 3 (by decide) (by wg_meta) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB _ 2 (by decide) (by wg_meta) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB _ 1 (by decide) (by wg_meta) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB st0 0 (by decide) hX hY hU0 hU1 w

private lemma fa2LoadKBlock_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (kvIdx : Nat) (hkv : kvIdx < kvTiles) (st0 : HWgMatrixState 4)
    (hHbm : st0.hbm = hbmInit) (hX : st0.wgX = wgX)
    (hPK : st0.ptrs 1 = ptrK) (hIter : (st0.loopIters 0).toNat = kvIdx)
    (hU0 : (st0.u32s 0).toNat = 64 * kvTiles) (hU1 : (st0.u32s 1).toNat = 64) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2LoadKBlock st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      VRegFrame st1 st0 8 16 ∧
      LdsFrame st1 st0 8192 16384 ∧
      Fa2LdsBlockOk hbmInit ptrK (4 * (wgX * kvTiles + kvIdx)) 0 64 8192 st1.lds := by
  have hKBase : ∀ (st : HWgMatrixState 4), st.wgX = wgX → (st.loopIters 0).toNat = kvIdx →
      (st.u32s 0).toNat = 64 * kvTiles →
      evalMatrixRowBase fa2LayoutK.rowMode true st.wgX st.wgY (st.loopIters 0).toNat 4 st.u32s =
        16 * (4 * (wgX * kvTiles + kvIdx)) := by
    intro st hx hi hu0; simp [fa2LayoutK, evalMatrixRowBase, hx, hi, hu0]; ring
  have hB : ∀ (st : HWgMatrixState 4) (s : Nat) (_ : s < 4),
      st.wgX = wgX → (st.loopIters 0).toNat = kvIdx → (st.u32s 0).toNat = 64 * kvTiles →
      (st.u32s 1).toNat = 64 →
      ∀ w : Fin 4, 2 * ((evalMatrixRowBase fa2LayoutK.rowMode true st.wgX st.wgY (st.loopIters 0).toNat 4 st.u32s +
        16 * w.val + 16) * (st.u32s 1).toNat + (16 * (0 * (st.loopIters 0).toNat + s) + 16)) < 2 ^ 32 := by
    intro st s hs hx hi hu0 hu1 w
    rw [hKBase st hx hi hu0, hu1]
    have hw := w.isLt
    have h1 : (16 * (4 * (wgX * kvTiles + kvIdx)) + 16 * w.val + 16) * 64 ≤ (64 * (wgX * kvTiles + kvTiles) + 64) * 64 := by
      have : wgX * kvTiles + kvIdx + 1 ≤ wgX * kvTiles + kvTiles := by omega
      exact Nat.mul_le_mul_right 64 (by omega)
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2 (Nat.add_le_add h1 (by omega))) ctx.boundK
  have hS0 := fa2SmemOffK 0 (by decide)
  have hS1 := fa2SmemOffK 1 (by decide)
  have hS2 := fa2SmemOffK 2 (by decide)
  have hS3 := fa2SmemOffK 3 (by decide)
  dsimp only [fa2LoadKBlock]
  iterate 7 (first
    | (refine wgMat_seq_loadMatrixTile_row _ _ _ _ _ _ _ _ _ _ _ _ _ ?_ ?_; swap; intros)
    | h_wg_mat_step)
  · rename_i st1 hM1 hL1 hFr1 hRd0 st2 hM2 hL2 hFr2 hRd1 st3 hM3 hVr3 hLf3 hSt0
      st4 hM4 hL4 hFr4 hRd2 st5 hM5 hVr5 hLf5 hSt1 st6 hM6 hL6 hFr6 hRd3 st7 hM7 hVr7 hLf7 hSt2
    apply HWgMatrixExecWP.stageToSmem 1 fa2Gmem1 3 .b128 st7
    dsimp only
    let st8 : HWgMatrixState 4 :=
      { st7 with lds := (stageToSmemWgLds 4 st7.lds ((lookupSmemTile flashAttn2Rdna3HK.smemTiles 1).stageOffset 3)
          (fun w l d => st7.readTile w fa2Gmem1 l d)) }
    have hM8 : WgStateMetaEq st8 st7 := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hVr8 : st8.vregs = st7.vregs := rfl
    have hLf8 : ∀ a, a < (lookupSmemTile flashAttn2Rdna3HK.smemTiles 1).stageOffset 3 ∨
        (lookupSmemTile flashAttn2Rdna3HK.smemTiles 1).stageOffset 3 + 512 * 4 ≤ a → st8.lds a = st7.lds a :=
      fun _ ha => by dsimp only [st8]; exact stageToSmemWgLds_outside 4 st7.lds _ _ ha
    have hSt3 : ∀ (w : Fin 4) (hb : Nat) (_ : hb < 2) (l : Fin 32) (d : Nat) (_ : d < 4),
        st8.lds ((lookupSmemTile flashAttn2Rdna3HK.smemTiles 1).stageOffset 3 + 512 * w.val + matSmemFragOff hb l + 4 * d) =
          st7.readTile w fa2Gmem1 ⟨2 * (l.val % 16) + hb % 2,
            by have := Nat.mod_lt l.val (by omega : 0 < 16); have := Nat.mod_lt hb (by omega : 0 < 2); omega⟩ d :=
      fun w hb _ l d hd => by dsimp only [st8]; exact stageToSmemWgLds_read_frag 4 st7.lds _ _ w hb l hd
    simp only [flashAttn2Rdna3HK, hS0, hS1, hS2, hS3, Nat.mul_zero, Nat.add_zero] at hLf3 hLf5 hLf7 hLf8 hSt0 hSt1 hSt2 hSt3
    have hSplit := fa2StageLds_split (baseOff := 8192) (lds0 := st0.lds) (lds1 := st3.lds) (lds2 := st5.lds) (lds3 := st7.lds) (lds4 := st8.lds)
      (fun a ha => by rw [hLf3 a (by omega), hL2, hL1])
      (fun a ha => by rw [hLf5 a (by omega), hL4])
      (fun a ha => by rw [hLf7 a (by omega), hL6])
      (fun a ha => hLf8 a (by omega))
    suffices hPost : WgStateMetaEq st8 st0 ∧ VRegFrame st8 st0 8 16 ∧ LdsFrame st8 st0 8192 16384 ∧
        Fa2LdsBlockOk hbmInit ptrK (4 * (wgX * kvTiles + kvIdx)) 0 64 8192 st8.lds from hPost
    refine ⟨by wg_meta, by wg_frame, hSplit.1, ?_⟩
    intro s hs w hb hhb l d hd
    have hFrag := matSmemFragOff_add_lt512 hb l hd
    have hw := w.isLt
    rw [hSplit.2 s hs _ (by omega) (by omega)]
    have hIdxLt : 2 * (l.val % 16) + hb % 2 < 32 := by
      have := Nat.mod_lt l.val (by decide : 0 < 16)
      have := Nat.mod_lt hb (by decide : 0 < 2); omega
    rcases (show s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 by omega) with rfl | rfl | rfl | rfl
    · rw [hSt0 w hb hhb l d hd]
      have hl2 : st2.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) =
          st1.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl2, hRd0 w _ d hd, hKBase st0 hX hIter hU0, hHbm, hPK, hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
    · rw [hSt1 w hb hhb l d hd]
      have hl4 : st4.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) =
          st2.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl4, hRd1 w _ d hd, hKBase st1 (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st1.loopIters 0 = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : st1.u32s 0 = st0.u32s 0) |>.trans hU0),
          show st1.hbm = hbmInit by wg_meta, show st1.ptrs 1 = ptrK by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st1.u32s 1 = st0.u32s 1) |>.trans hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
    · rw [hSt2 w hb hhb l d hd]
      have hl6 : st6.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) =
          st4.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl6, hRd2 w _ d hd, hKBase st3 (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st3.loopIters 0 = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : st3.u32s 0 = st0.u32s 0) |>.trans hU0),
          show st3.hbm = hbmInit by wg_meta, show st3.ptrs 1 = ptrK by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st3.u32s 1 = st0.u32s 1) |>.trans hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
    · rw [hSt3 w hb hhb l d hd]
      have hl7 : st7.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) =
          st6.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl7, hRd3 w _ d hd, hKBase st5 (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st5.loopIters 0 = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : st5.u32s 0 = st0.u32s 0) |>.trans hU0),
          show st5.hbm = hbmInit by wg_meta, show st5.ptrs 1 = ptrK by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st5.u32s 1 = st0.u32s 1) |>.trans hU1, matTileRowByteOff_byWg]
      simp [Nat.zero_mul, Nat.zero_add]
  · dsimp only; intro w; exact hB _ 3 (by decide) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB _ 2 (by decide) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB _ 1 (by decide) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB st0 0 (by decide) hX hIter hU0 hU1 w

private lemma fa2LoadVBlock_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (kvIdx : Nat) (hkv : kvIdx < kvTiles) (st0 : HWgMatrixState 4)
    (hHbm : st0.hbm = hbmInit) (hX : st0.wgX = wgX)
    (hPV : st0.ptrs 2 = ptrVT) (hIter : (st0.loopIters 0).toNat = kvIdx)
    (hU0 : (st0.u32s 0).toNat = 64 * kvTiles) (hU1 : (st0.u32s 1).toNat = 64) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2LoadVBlock st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      VRegFrame st1 st0 8 16 ∧
      LdsFrame st1 st0 16384 24576 ∧
      Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st1.lds := by
  have hVBase : ∀ (st : HWgMatrixState 4), st.wgX = wgX → (st.u32s 1).toNat = 64 →
      evalMatrixRowBase fa2LayoutV.rowMode true st.wgX st.wgY (st.loopIters 0).toNat 4 st.u32s =
        16 * (4 * wgX) := by
    intro st hx hu1; simp [fa2LayoutV, evalMatrixRowBase, hx, hu1]; ring
  have hB : ∀ (st : HWgMatrixState 4) (s : Nat) (_ : s < 4),
      st.wgX = wgX → (st.loopIters 0).toNat = kvIdx → (st.u32s 0).toNat = 64 * kvTiles →
      (st.u32s 1).toNat = 64 →
      ∀ w : Fin 4, 2 * ((evalMatrixRowBase fa2LayoutV.rowMode true st.wgX st.wgY (st.loopIters 0).toNat 4 st.u32s +
        16 * w.val + 16) * (st.u32s 0).toNat + (16 * (4 * (st.loopIters 0).toNat + s) + 16)) < 2 ^ 32 := by
    intro st s hs hx hi hu0 hu1 w
    rw [hVBase st hx hu1, hi, hu0]
    have hw := w.isLt
    have h1 : (16 * (4 * wgX) + 16 * w.val + 16) * (64 * kvTiles) ≤ (64 * wgX + 64) * (64 * kvTiles) :=
      Nat.mul_le_mul_right (64 * kvTiles) (by omega)
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2 (Nat.add_le_add h1 (by omega))) ctx.boundVT
  have hS0 := fa2SmemOffV 0 (by decide)
  have hS1 := fa2SmemOffV 1 (by decide)
  have hS2 := fa2SmemOffV 2 (by decide)
  have hS3 := fa2SmemOffV 3 (by decide)
  dsimp only [fa2LoadVBlock]
  iterate 8 (first
    | (refine wgMat_seq_loadMatrixTile_row _ _ _ _ _ _ _ _ _ _ _ _ _ ?_ ?_; swap; intros)
    | h_wg_mat_step)
  · rename_i st1 hM1 hL1 hFr1 hRd0 st2 hM2 hL2 hFr2 hRd1 st3 hM3 hVr3 hLf3 hSt0
      st4 hM4 hL4 hFr4 hRd2 st5 hM5 hVr5 hLf5 hSt1 st6 hM6 hL6 hFr6 hRd3
      st7 hM7 hVr7 hLf7 hSt2 st8 hM8 hVr8 hLf8 hSt3
    apply HWgMatrixExecWP.syncThreads st8
    simp only [flashAttn2Rdna3HK, hS0, hS1, hS2, hS3, Nat.mul_zero, Nat.add_zero] at hLf3 hLf5 hLf7 hLf8 hSt0 hSt1 hSt2 hSt3
    have hSplit := fa2StageLds_split (baseOff := 16384) (lds0 := st0.lds) (lds1 := st3.lds) (lds2 := st5.lds) (lds3 := st7.lds) (lds4 := st8.lds)
      (fun a ha => by rw [hLf3 a (by omega), hL2, hL1])
      (fun a ha => by rw [hLf5 a (by omega), hL4])
      (fun a ha => by rw [hLf7 a (by omega), hL6])
      (fun a ha => hLf8 a (by omega))
    refine ⟨by wg_meta, by wg_frame, hSplit.1, ?_⟩
    intro s hs w hb hhb l d hd
    have hFrag := matSmemFragOff_add_lt512 hb l hd
    have hw := w.isLt
    rw [hSplit.2 s hs _ (by omega) (by omega)]
    have hIdxLt : 2 * (l.val % 16) + hb % 2 < 32 := by
      have := Nat.mod_lt l.val (by decide : 0 < 16)
      have := Nat.mod_lt hb (by decide : 0 < 2); omega
    rcases (show s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 by omega) with rfl | rfl | rfl | rfl
    · rw [hSt0 w hb hhb l d hd]
      have hl2 : st2.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) =
          st1.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl2, hRd0 w _ d hd, hVBase st0 hX hU1, hHbm, hPV, hIter, hU0, matTileRowByteOff_byWg]
      simp [Nat.add_zero]
    · rw [hSt1 w hb hhb l d hd]
      have hl4 : st4.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) =
          st2.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl4, hRd1 w _ d hd, hVBase st1 (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st1.u32s 1 = st0.u32s 1) |>.trans hU1),
          show st1.hbm = hbmInit by wg_meta, show st1.ptrs 2 = ptrVT by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st1.loopIters 0 = st0.loopIters 0) |>.trans hIter,
          congrArg BitVec.toNat (by wg_meta : st1.u32s 0 = st0.u32s 0) |>.trans hU0, matTileRowByteOff_byWg]
      rfl
    · rw [hSt2 w hb hhb l d hd]
      have hl6 : st6.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) =
          st4.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem0 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl6, hRd2 w _ d hd, hVBase st3 (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st3.u32s 1 = st0.u32s 1) |>.trans hU1),
          show st3.hbm = hbmInit by wg_meta, show st3.ptrs 2 = ptrVT by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st3.loopIters 0 = st0.loopIters 0) |>.trans hIter,
          congrArg BitVec.toNat (by wg_meta : st3.u32s 0 = st0.u32s 0) |>.trans hU0, matTileRowByteOff_byWg]
      rfl
    · rw [hSt3 w hb hhb l d hd]
      have hl7 : st7.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) =
          st6.vregs w ⟨2 * (l.val % 16) + hb % 2, hIdxLt⟩ (tileRegBase fa2Gmem1 + d) := by wg_frame
      dsimp only [HWgMatrixState.readTile]
      rw [hl7, hRd3 w _ d hd, hVBase st5 (by wg_meta) (congrArg BitVec.toNat (by wg_meta : st5.u32s 1 = st0.u32s 1) |>.trans hU1),
          show st5.hbm = hbmInit by wg_meta, show st5.ptrs 2 = ptrVT by wg_meta,
          congrArg BitVec.toNat (by wg_meta : st5.loopIters 0 = st0.loopIters 0) |>.trans hIter,
          congrArg BitVec.toNat (by wg_meta : st5.u32s 0 = st0.u32s 0) |>.trans hU0, matTileRowByteOff_byWg]
      rfl
  · dsimp only; intro w; exact hB _ 3 (by decide) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB _ 2 (by decide) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB _ 1 (by decide) (by wg_meta) (congrArg BitVec.toNat (by wg_meta : _ = st0.loopIters 0) |>.trans hIter) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 0) |>.trans hU0) (congrArg BitVec.toNat (by wg_meta : _ = st0.u32s 1) |>.trans hU1) w
  · dsimp only; intro w; exact hB st0 0 (by decide) hX hIter hU0 hU1 w

private lemma fa2ComputeSStage_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (kvIdx s : Nat) (hkv : kvIdx < kvTiles) (hs : s < 4) (st0 : HWgMatrixState 4)
    (hQ : Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 st0.lds)
    (hK : Fa2LdsBlockOk hbmInit ptrK (4 * (wgX * kvTiles + kvIdx)) 0 64 8192 st0.lds)
    (hAcc : Fa2ScoresMatch (fun c row col => wmmaBlockDotBv Qmat Kmat s (64 * (wgX * kvTiles + wgY) + row) (64 * (wgX * kvTiles + kvIdx) + 16 * c + col)) st0) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 (fa2ComputeSStage s) st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      st1.lds = st0.lds ∧
      VRegFrame st1 st0 64 120 ∧
      Fa2ScoresMatch (fun c row col => wmmaBlockDotBv Qmat Kmat (s + 1) (64 * (wgX * kvTiles + wgY) + row) (64 * (wgX * kvTiles + kvIdx) + 16 * c + col)) st1 := by
  have hOffQ := fa2SmemOffQ s hs
  have hOffK := fa2SmemOffK s hs
  have hInitQ : ∀ w : Fin 4, ∀ r j, r < 16 → 16 * s ≤ 2 * j → 2 * j < 16 * s + 16 →
      hbmInit (ptrQ + BitVec.ofNat 64 (2 * ((16 * (4 * (wgX * kvTiles + wgY) + w.val) + r) * 64 + 2 * j))) =
        packBf16Pair (Qmat (16 * (4 * (wgX * kvTiles + wgY) + w.val) + r) (2 * j))
                     (Qmat (16 * (4 * (wgX * kvTiles + wgY) + w.val) + r) (2 * j + 1)) := by
    intro w r j hr h1 h2
    have hw := w.isLt
    have h := ctx.initQ (16 * w.val + r) j (by omega) (by omega)
    simpa [show 64 * (wgX * kvTiles + wgY) + (16 * w.val + r) = 16 * (4 * (wgX * kvTiles + wgY) + w.val) + r by omega] using h
  have hInitK : ∀ c : Nat, c < 4 → ∀ r j, r < 16 → 16 * s ≤ 2 * j → 2 * j < 16 * s + 16 →
      hbmInit (ptrK + BitVec.ofNat 64 (2 * ((16 * (4 * (wgX * kvTiles + kvIdx) + c) + r) * 64 + 2 * j))) =
        packBf16Pair (Kmat (16 * (4 * (wgX * kvTiles + kvIdx) + c) + r) (2 * j))
                     (Kmat (16 * (4 * (wgX * kvTiles + kvIdx) + c) + r) (2 * j + 1)) := by
    intro c hc r j hr h1 h2
    have h := ctx.initK kvIdx (16 * c + r) j hkv (by omega) (by omega)
    simpa [show 64 * (wgX * kvTiles + kvIdx) + (16 * c + r) = 16 * (4 * (wgX * kvTiles + kvIdx) + c) + r by omega] using h
  rcases hAcc with ⟨hS0, hS1, hS2, hS3⟩
  dsimp only [fa2ComputeSStage]
  iterate 8 h_wg_mat_step
  rename_i st1 _ _ hFr1 hFA st2 _ _ hFr2 hFB0 st3 _ _ hFr3 hW0
    st4 _ _ hFr4 hFB1 st5 _ _ hFr5 hW1 st6 _ _ hFr6 hFB2 st7 _ _ hFr7 hW2 st8 _ _ hFr8 hFB3
  apply HWgMatrixExecWP.tileContract (fa2AccS 3) fa2FragA fa2FragB (fa2AccS 3) (.wmmaBf16 16 16 16) st8
  dsimp only
  let st9 : HWgMatrixState 4 :=
    { st8 with vregs := (fun w => hWriteSpan (st8.vregs w) (tileRegBase (fa2AccS 3)) 8
        (wmmaTileStep (st8.vregs w) fa2FragA fa2FragB (fa2AccS 3))) }
  have hM9 : WgStateMetaEq st9 st8 := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hL9 : st9.lds = st8.lds := rfl
  have hFr9 : VRegFrame st9 st8 (tileRegBase (fa2AccS 3)) (tileRegBase (fa2AccS 3) + 8) := fun w l r hr => by
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  have hW3 : ∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8,
      st9.vregs w l (tileRegBase (fa2AccS 3) + ele) =
        wmmaTileStep (st8.vregs w) fa2FragA fa2FragB (fa2AccS 3) l ele :=
    fun w l ele hele => hWriteSpan_in _ l hele
  have stepCol : ∀ (c : Nat) (hc : c < 4) (stB stC : HWgMatrixState 4)
      (hFAb : ∀ w l d, d < 8 → stB.vregs w l (tileRegBase fa2FragA + d) =
        if d < 4 then st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 0 l + 4 * d)
        else st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 1 l + 4 * (d - 4)))
      (hFBb : ∀ w l d, d < 8 → stB.vregs w l (tileRegBase fa2FragB + d) =
        if d < 4 then st0.lds (8192 + 2048 * s + 512 * c + matSmemFragOff 0 l + 4 * d)
        else st0.lds (8192 + 2048 * s + 512 * c + matSmemFragOff 1 l + 4 * (d - 4)))
      (hAccB : Fa2TileRegEq (fa2AccS c) (fun w l ele => wmmaBlockDotBv Qmat Kmat s (64 * (wgX * kvTiles + wgY) + (16 * w.val + wmmaRowOf l ele)) (64 * (wgX * kvTiles + kvIdx) + 16 * c + wmmaColOf l)) stB)
      (hWc : ∀ w l ele, ele < 8 → stC.vregs w l (tileRegBase (fa2AccS c) + ele) = wmmaTileStep (stB.vregs w) fa2FragA fa2FragB (fa2AccS c) l ele),
      Fa2TileRegEq (fa2AccS c) (fun w l ele => wmmaBlockDotBv Qmat Kmat (s + 1) (64 * (wgX * kvTiles + wgY) + (16 * w.val + wmmaRowOf l ele)) (64 * (wgX * kvTiles + kvIdx) + 16 * c + wmmaColOf l)) stC := by
    intro c hc stB stC hFAb hFBb hAccB hWc w l ele hele
    rw [hWc w l ele hele]
    have hStep := wmma_frag_step_bv hbmInit ptrQ ptrK
      (4 * (wgX * kvTiles + wgY) + w.val) (4 * (wgX * kvTiles + kvIdx) + c) s 64 64 Qmat Kmat
      (hInitQ w) (hInitK c hc) st0.lds (0 + 2048 * s) w.val (8192 + 2048 * s) c
      (fun hb hhb l' d' hd' => by simpa [Nat.zero_add] using hQ s hs w hb hhb l' d' hd')
      (fun hb hhb l' d' hd' => by simpa using hK s hs ⟨c, hc⟩ hb hhb l' d' hd')
      (stB.vregs w) fa2FragA fa2FragB (fa2AccS c) (by decide) (by decide)
      (hFAb w) (hFBb w) l ele hele
      (by convert hAccB w l ele hele using 2 <;> omega)
    simpa [show 16 * (4 * (wgX * kvTiles + wgY) + w.val) + wmmaRowOf l ele =
              64 * (wgX * kvTiles + wgY) + (16 * w.val + wmmaRowOf l ele) by omega,
           show 16 * (4 * (wgX * kvTiles + kvIdx) + c) + wmmaColOf l =
              64 * (wgX * kvTiles + kvIdx) + 16 * c + wmmaColOf l by omega] using hStep
  have hFA_st2 : ∀ w l d, d < 8 → st2.vregs w l (tileRegBase fa2FragA + d) =
      if d < 4 then st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 0 l + 4 * d)
      else st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    rw [show st2.vregs w l (tileRegBase fa2FragA + d) = st1.vregs w l (tileRegBase fa2FragA + d) by wg_frame]
    simpa [flashAttn2Rdna3HK, hOffQ, fa2SelRow, Nat.zero_add] using hFA w l d hd
  have hFB_st2 : ∀ w l d, d < 8 → st2.vregs w l (tileRegBase fa2FragB + d) =
      if d < 4 then st0.lds (8192 + 2048 * s + 512 * 0 + matSmemFragOff 0 l + 4 * d)
      else st0.lds (8192 + 2048 * s + 512 * 0 + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    simpa [flashAttn2Rdna3HK, hOffK, fa2SelCol, show st1.lds = st0.lds by wg_lds_eq] using hFB0 w l d hd
  have hN0 := stepCol 0 (by decide) st2 st3 hFA_st2 hFB_st2 (by wg_frame) hW0
  have hFA_st4 : ∀ w l d, d < 8 → st4.vregs w l (tileRegBase fa2FragA + d) =
      if d < 4 then st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 0 l + 4 * d)
      else st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    rw [show st4.vregs w l (tileRegBase fa2FragA + d) = st2.vregs w l (tileRegBase fa2FragA + d) by wg_frame]
    exact hFA_st2 w l d hd
  have hFB_st4 : ∀ w l d, d < 8 → st4.vregs w l (tileRegBase fa2FragB + d) =
      if d < 4 then st0.lds (8192 + 2048 * s + 512 * 1 + matSmemFragOff 0 l + 4 * d)
      else st0.lds (8192 + 2048 * s + 512 * 1 + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    simpa [flashAttn2Rdna3HK, hOffK, fa2SelCol, show st3.lds = st0.lds by wg_lds_eq] using hFB1 w l d hd
  have hN1 := stepCol 1 (by decide) st4 st5 hFA_st4 hFB_st4 (by wg_frame) hW1
  have hFA_st6 : ∀ w l d, d < 8 → st6.vregs w l (tileRegBase fa2FragA + d) =
      if d < 4 then st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 0 l + 4 * d)
      else st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    rw [show st6.vregs w l (tileRegBase fa2FragA + d) = st2.vregs w l (tileRegBase fa2FragA + d) by wg_frame]
    exact hFA_st2 w l d hd
  have hFB_st6 : ∀ w l d, d < 8 → st6.vregs w l (tileRegBase fa2FragB + d) =
      if d < 4 then st0.lds (8192 + 2048 * s + 512 * 2 + matSmemFragOff 0 l + 4 * d)
      else st0.lds (8192 + 2048 * s + 512 * 2 + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    simpa [flashAttn2Rdna3HK, hOffK, fa2SelCol, show st5.lds = st0.lds by wg_lds_eq] using hFB2 w l d hd
  have hN2 := stepCol 2 (by decide) st6 st7 hFA_st6 hFB_st6 (by wg_frame) hW2
  have hFA_st8 : ∀ w l d, d < 8 → st8.vregs w l (tileRegBase fa2FragA + d) =
      if d < 4 then st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 0 l + 4 * d)
      else st0.lds (0 + 2048 * s + 512 * w.val + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    rw [show st8.vregs w l (tileRegBase fa2FragA + d) = st2.vregs w l (tileRegBase fa2FragA + d) by wg_frame]
    exact hFA_st2 w l d hd
  have hFB_st8 : ∀ w l d, d < 8 → st8.vregs w l (tileRegBase fa2FragB + d) =
      if d < 4 then st0.lds (8192 + 2048 * s + 512 * 3 + matSmemFragOff 0 l + 4 * d)
      else st0.lds (8192 + 2048 * s + 512 * 3 + matSmemFragOff 1 l + 4 * (d - 4)) := fun w l d hd => by
    simpa [flashAttn2Rdna3HK, hOffK, fa2SelCol, show st7.lds = st0.lds by wg_lds_eq] using hFB3 w l d hd
  have hN3 := stepCol 3 (by decide) st8 st9 hFA_st8 hFB_st8 (by wg_frame) hW3
  suffices hPost : WgStateMetaEq st9 st0 ∧ st9.lds = st0.lds ∧ VRegFrame st9 st0 64 120 ∧
      Fa2ScoresMatch (fun c row col => wmmaBlockDotBv Qmat Kmat (s + 1) (64 * (wgX * kvTiles + wgY) + row) (64 * (wgX * kvTiles + kvIdx) + 16 * c + col)) st9 from hPost
  refine ⟨by wg_meta, by wg_lds_eq, ?_, ⟨?_, ?_, ?_, hN3⟩⟩
  · intro w l r hr
    have hr' : r < 64 ∨ 120 ≤ r := hr
    have h9 : st9.vregs w l r = st8.vregs w l r := hFr9 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_acc] <;> omega)
    have h8 : st8.vregs w l r = st7.vregs w l r := hFr8 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_vec] <;> omega)
    have h7 : st7.vregs w l r = st6.vregs w l r := hFr7 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_acc] <;> omega)
    have h6 : st6.vregs w l r = st5.vregs w l r := hFr6 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_vec] <;> omega)
    have h5 : st5.vregs w l r = st4.vregs w l r := hFr5 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_acc] <;> omega)
    have h4 : st4.vregs w l r = st3.vregs w l r := hFr4 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_vec] <;> omega)
    have h3 : st3.vregs w l r = st2.vregs w l r := hFr3 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_acc] <;> omega)
    have h2 : st2.vregs w l r = st1.vregs w l r := hFr2 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_vec] <;> omega)
    have h1 : st1.vregs w l r = st0.vregs w l r := hFr1 w l r (by rcases hr' with h | h <;> [left; right] <;> simp only [tileRegBase_vec] <;> omega)
    rw [h9, h8, h7, h6, h5, h4, h3, h2, h1]
  · intro w l ele hele
    rw [hFr9 w l _ (by left; simp only [tileRegBase_acc]; omega),
        hFr8 w l _ (by left; simp only [tileRegBase_vec, tileRegBase_acc]; omega),
        hFr7 w l _ (by left; simp only [tileRegBase_acc]; omega),
        hFr6 w l _ (by left; simp only [tileRegBase_vec, tileRegBase_acc]; omega),
        hFr5 w l _ (by left; simp only [tileRegBase_acc]; omega),
        hFr4 w l _ (by left; simp only [tileRegBase_vec, tileRegBase_acc]; omega)]
    exact hN0 w l ele hele
  · intro w l ele hele
    rw [hFr9 w l _ (by left; simp only [tileRegBase_acc]; omega),
        hFr8 w l _ (by left; simp only [tileRegBase_vec, tileRegBase_acc]; omega),
        hFr7 w l _ (by left; simp only [tileRegBase_acc]; omega),
        hFr6 w l _ (by left; simp only [tileRegBase_vec, tileRegBase_acc]; omega)]
    exact hN1 w l ele hele
  · intro w l ele hele
    rw [hFr9 w l _ (by left; simp only [tileRegBase_acc]; omega),
        hFr8 w l _ (by left; simp only [tileRegBase_vec, tileRegBase_acc]; omega)]
    exact hN2 w l ele hele

private lemma fa2ComputeS_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (kvIdx : Nat) (hkv : kvIdx < kvTiles) (st0 : HWgMatrixState 4)
    (hQ : Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 st0.lds)
    (hK : Fa2LdsBlockOk hbmInit ptrK (4 * (wgX * kvTiles + kvIdx)) 0 64 8192 st0.lds) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2ComputeS st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      st1.lds = st0.lds ∧
      VRegFrame st1 st0 64 120 ∧
      Fa2ScoresMatch (fun c row col => fa2Score Qmat Kmat (64 * (wgX * kvTiles + wgY)) (64 * (wgX * kvTiles + kvIdx)) row (16 * c + col)) st1 := by
  dsimp only [fa2ComputeS]
  iterate 4 h_wg_mat_step
  rename_i st1 hM1 hL1 hFr1 hZ0 st2 hM2 hL2 hFr2 hZ1 st3 hM3 hL3 hFr3 hZ2 st4 hM4 hL4 hFr4 hZ3
  have hInit : Fa2ScoresMatch (fun c row col => wmmaBlockDotBv Qmat Kmat 0 (64 * (wgX * kvTiles + wgY) + row) (64 * (wgX * kvTiles + kvIdx) + 16 * c + col)) st4 := by
    simp only [wmmaBlockDotBv_zero]
    refine ⟨fun w l ele hele => ?_, fun w l ele hele => ?_, fun w l ele hele => ?_, hZ3⟩
    · rw [show st4.vregs w l _ = st1.vregs w l _ by wg_frame]; exact hZ0 w l ele hele
    · rw [show st4.vregs w l _ = st2.vregs w l _ by wg_frame]; exact hZ1 w l ele hele
    · rw [show st4.vregs w l _ = st3.vregs w l _ by wg_frame]; exact hZ2 w l ele hele
  have hLds4 : st4.lds = st0.lds := by wg_lds_eq
  refine HWgMatrixExecWP.seq _ _ (fa2ComputeSStage_wp ctx kvIdx 0 hkv (by decide) st4 (hLds4 ▸ hQ) (hLds4 ▸ hK) hInit) ?_
  intro st5 ⟨hM5, hL5, hFr5, hAcc5⟩
  refine HWgMatrixExecWP.seq _ _ (fa2ComputeSStage_wp ctx kvIdx 1 hkv (by decide) st5 (hL5 ▸ hLds4 ▸ hQ) (hL5 ▸ hLds4 ▸ hK) hAcc5) ?_
  intro st6 ⟨hM6, hL6, hFr6, hAcc6⟩
  refine HWgMatrixExecWP.seq _ _ (fa2ComputeSStage_wp ctx kvIdx 2 hkv (by decide) st6 (hL6 ▸ hL5 ▸ hLds4 ▸ hQ) (hL6 ▸ hL5 ▸ hLds4 ▸ hK) hAcc6) ?_
  intro st7 ⟨hM7, hL7, hFr7, hAcc7⟩
  refine HWgMatrixExecWP.mono (fa2ComputeSStage_wp ctx kvIdx 3 hkv (by decide) st7 (hL7 ▸ hL6 ▸ hL5 ▸ hLds4 ▸ hQ) (hL7 ▸ hL6 ▸ hL5 ▸ hLds4 ▸ hK) hAcc7) ?_
  intro st8 ⟨hM8, hL8, hFr8, hAcc8⟩
  refine ⟨by wg_meta, by wg_lds_eq, by wg_frame, ?_⟩
  dsimp only [fa2Score]
  have hAssoc : ∀ c col, 64 * (wgX * kvTiles + kvIdx) + (16 * c + col) =
      64 * (wgX * kvTiles + kvIdx) + 16 * c + col := fun c col => (Nat.add_assoc _ _ _).symm
  exact ⟨fun w l ele hele => by dsimp only; rw [hAssoc]; exact hAcc8.1 w l ele hele,
         fun w l ele hele => by dsimp only; rw [hAssoc]; exact hAcc8.2.1 w l ele hele,
         fun w l ele hele => by dsimp only; rw [hAssoc]; exact hAcc8.2.2.1 w l ele hele,
         fun w l ele hele => by dsimp only; rw [hAssoc]; exact hAcc8.2.2.2 w l ele hele⟩

-- Split `fa2OnlineSoftmax` into 3 short parts so each BFS/frame goal is tiny and instant
private abbrev fa2SoftmaxP1 (rest : HStmt) : HStmt :=
  .seq (.tileMapElem (fa2AccS 0) .fmul (.u32Param 3) (.reg (fa2AccS 0)) 1)
  (.seq (.tileMapElem (fa2AccS 1) .fmul (.u32Param 3) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem (fa2AccS 2) .fmul (.u32Param 3) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem (fa2AccS 3) .fmul (.u32Param 3) (.reg (fa2AccS 3)) 1)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg (fa2AccS 0)) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg fa2AccTmp) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg fa2AccTmp) (.reg (fa2AccS 3)) 1)
  (.seq (.tileRowReduce16 fa2AccTmp .fmax 4)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg fa2AccM) (.reg fa2AccTmp) 1)
  (.seq (.tileMapElem fa2AccM .fsub (.reg fa2AccM) (.reg fa2AccTmp) 1)
        (.seq (.tileMapElem fa2AccM .exp (.reg fa2AccM) (.reg fa2AccM) 1) rest))))))))))

private abbrev fa2SoftmaxP2 (rest : HStmt) : HStmt :=
  .seq (.tileMapElem fa2AccL .fmul (.reg fa2AccL) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 0) .fmul (.reg (fa2AccO 0)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 1) .fmul (.reg (fa2AccO 1)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 2) .fmul (.reg (fa2AccO 2)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 3) .fmul (.reg (fa2AccO 3)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem fa2AccM .mov (.reg fa2AccTmp) (.reg fa2AccTmp) 0) rest)))))

private abbrev fa2SoftmaxP3End : HStmt :=
  .seq (.tileMapElem (fa2AccS 0) .fsub (.reg (fa2AccS 0)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 0) .exp (.reg (fa2AccS 0)) (.reg (fa2AccS 0)) 1)
  (.seq (.tileMapElem (fa2AccS 1) .fsub (.reg (fa2AccS 1)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 1) .exp (.reg (fa2AccS 1)) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem (fa2AccS 2) .fsub (.reg (fa2AccS 2)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 2) .exp (.reg (fa2AccS 2)) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem (fa2AccS 3) .fsub (.reg (fa2AccS 3)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 3) .exp (.reg (fa2AccS 3)) (.reg (fa2AccS 3)) 1)
  (.seq (.tileMapElem fa2AccTmp .fadd (.reg (fa2AccS 0)) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem fa2AccTmp .fadd (.reg fa2AccTmp) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem fa2AccTmp .fadd (.reg fa2AccTmp) (.reg (fa2AccS 3)) 1)
  (.seq (.tileRowReduce16 fa2AccTmp .fadd 4)
        (.tileMapElem fa2AccL .fadd (.reg fa2AccL) (.reg fa2AccTmp) 1))))))))))))

private lemma fa2OnlineSoftmax_wp (scoreFn : Nat → Nat → BitVec 32) (scaleLog2e : BitVec 32)
    (fa : Fa2TileState) (st0 : HWgMatrixState 4)
    (hU3 : st0.u32s 3 = scaleLog2e)
    (hFa : Fa2StateMatches fa st0)
    (hSc : Fa2ScoresMatch (fun k row col => scoreFn row (16 * k + col)) st0) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2OnlineSoftmax st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      st1.lds = st0.lds ∧
      VRegFrame st1 st0 16 104 ∧
      Fa2StateMatches
        { o := fa2OScaled scaleLog2e scoreFn fa
          m := fa2MNew scaleLog2e scoreFn fa.m
          l := fa2LNew scaleLog2e scoreFn fa } st1 ∧
      Fa2ScoresMatch (fun k row col => fa2PTile scaleLog2e scoreFn fa.m k row col) st1 := by
  rcases hFa with ⟨⟨hO0, hO1, hO2, hO3⟩, hM, hL⟩
  rcases hSc with ⟨hS0, hS1, hS2, hS3⟩
  change HWgMatrixExecWP flashAttn2Rdna3HK 4 (fa2SoftmaxP1 (fa2SoftmaxP2 fa2SoftmaxP3End)) st0 _
  dsimp only [fa2SoftmaxP1]
  iterate 11 h_wg_mat_step
  rename_i st1 hM1 hL1 hFr1 hE1 st2 hM2 hL2 hFr2 hE2 st3 hM3 hL3 hFr3 hE3 st4 hM4 hL4 hFr4 hE4
    st5 hM5 hL5 hFr5 hE5 st6 hM6 hL6 hFr6 hE6 st7 hM7 hL7 hFr7 hE7
    st8 hM8 hL8 hFr8 hE8 st9 hM9 hL9 hFr9 hE9 st10 hM10 hL10 hFr10 hE10 st11 hM11 hL11 hFr11 hE11
  have hS_st4 : Fa2ScoresMatch (fun k row col => fa2SScaled scaleLog2e scoreFn k row col) st4 := by
    have mkS : ∀ (k : Nat) (stA stB : HWgMatrixState 4),
        (∀ w l ele, ele < 8 → stA.vregs w l (tileRegBase (fa2AccS k) + ele) = scoreFn (16 * w.val + wmmaRowOf l ele) (16 * k + wmmaColOf l)) →
        (∀ w l ele, ele < 8 → stB.vregs w l (tileRegBase (fa2AccS k) + ele) =
          bvEvalValuOp (lowerMapOp .fmul) (evalHTileSrc stA w l ele (.u32Param 3)) (evalHTileSrc stA w l ele (.reg (fa2AccS k))) 0#32) →
        stA.u32s 3 = scaleLog2e →
        ∀ w l ele, ele < 8 → stB.vregs w l (tileRegBase (fa2AccS k) + ele) =
          fa2SScaled scaleLog2e scoreFn k (16 * w.val + wmmaRowOf l ele) (wmmaColOf l) := by
      intro k stA stB hPrev hOp hU w l ele hele
      simpa [evalHTileSrc, lowerMapOp, bvEvalValuOp, fa2SScaled, hU, hPrev w l ele hele] using hOp w l ele hele
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro w l ele hele; rw [show st4.vregs w l _ = st1.vregs w l _ by wg_frame]
      exact mkS 0 st0 st1 hS0 (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE1) hU3 w l ele hele
    · intro w l ele hele; rw [show st4.vregs w l _ = st2.vregs w l _ by wg_frame]
      exact mkS 1 st1 st2 (fun w l ele hele => by rw [show st1.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hS1 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE2) (by wg_meta) w l ele hele
    · intro w l ele hele; rw [show st4.vregs w l _ = st3.vregs w l _ by wg_frame]
      exact mkS 2 st2 st3 (fun w l ele hele => by rw [show st2.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hS2 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE3) (by wg_meta) w l ele hele
    · exact mkS 3 st3 st4 (fun w l ele hele => by rw [show st3.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hS3 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE4) (by wg_meta)
  have hTmp7 : Fa2TileRegEq fa2AccTmp (fun w l ele =>
      fa2RowMaxIn scaleLog2e scoreFn (16 * w.val + wmmaRowOf l ele)
        ⟨wmmaColOf l, by simp [wmmaColOf]; exact Nat.mod_lt _ (by decide)⟩) st7 := fun w l ele hele => by
    rw [hE7 w l ele hele]
    have h6 := hE6 w l ele hele
    have h5 := hE5 w l ele hele
    have h4_0 := hS_st4.1 w l ele hele
    have h4_1 := hS_st4.2.1 w l ele hele
    have h4_2 := hS_st4.2.2.1 w l ele hele
    have h4_3 := hS_st4.2.2.2 w l ele hele
    simp only [lowerMapOp, HMapOp.isUnaryWgMat, Bool.false_eq_true, ↓reduceIte, evalHTileSrc, bvEvalValuOp,
      show st6.vregs w l (tileRegBase (fa2AccS 3) + ele) = st4.vregs w l (tileRegBase (fa2AccS 3) + ele) by wg_frame,
      show st5.vregs w l (tileRegBase (fa2AccS 2) + ele) = st4.vregs w l (tileRegBase (fa2AccS 2) + ele) by wg_frame,
      show st4.vregs w l (tileRegBase (fa2AccS 0) + ele) = _ from h4_0,
      show st4.vregs w l (tileRegBase (fa2AccS 1) + ele) = _ from h4_1,
      show st4.vregs w l (tileRegBase (fa2AccS 2) + ele) = _ from h4_2,
      show st4.vregs w l (tileRegBase (fa2AccS 3) + ele) = _ from h4_3] at h5 h6 ⊢
    rw [h6, h5]; rfl
  have hRed8 : Fa2TileRegEq fa2AccTmp (fun w l ele =>
      faRowReduce16 .fmax (fa2RowMaxIn scaleLog2e scoreFn (16 * w.val + wmmaRowOf l ele))
        ⟨l.val % 16, Nat.mod_lt _ (by decide)⟩) st8 := fun w l ele hele => by
    rw [hE8 w l ele hele]
    refine rowReduce16Op_eq_faRowReduce16 .fmax _ _ l fun l' hl' => ?_
    rw [hTmp7 w l' ele hele]; dsimp only
    have hRowEq : wmmaRowOf l' ele = wmmaRowOf l ele := by simp [wmmaRowOf, hl']
    rw [hRowEq]
    simp [wmmaColOf]
  have hMNew9 : Fa2TileRegEq fa2AccTmp (fun w l ele =>
      fa2MNew scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st9 := fun w l ele hele => by
    rw [hE9 w l ele hele]
    have hM8 : st8.vregs w l (tileRegBase fa2AccM + ele) = fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l) := by
      rw [show st8.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hM w l ele hele
    have hT8 := hRed8 w l ele hele
    simp only [lowerMapOp, HMapOp.isUnaryWgMat, Bool.false_eq_true, ↓reduceIte, evalHTileSrc, bvEvalValuOp,
      hM8, hT8, fa2MNew, wmmaColOf, Nat.mod_mod]
  have hAlpha11 : Fa2TileRegEq fa2AccM (fun w l ele =>
      fa2Alpha scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st11 := fun w l ele hele => by
    rw [hE11 w l ele hele]
    have h10 := hE10 w l ele hele
    have hM9 : st9.vregs w l (tileRegBase fa2AccM + ele) = fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l) := by
      rw [show st9.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hM w l ele hele
    have hT9 := hMNew9 w l ele hele
    simp only [lowerMapOp, HMapOp.isUnaryWgMat, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte,
      evalHTileSrc, bvEvalValuOp, hM9, hT9] at h10 ⊢
    rw [h10]; rfl
  -- Part 2
  dsimp only [fa2SoftmaxP2]
  iterate 6 h_wg_mat_step
  rename_i st12 hM12 hL12 hFr12 hE12 st13 hM13 hL13 hFr13 hE13
    st14 hM14 hL14 hFr14 hE14 st15 hM15 hL15 hFr15 hE15
    st16 hM16 hL16 hFr16 hE16 st17 hM17 hL17 hFr17 hE17
  have hLScaled12 : Fa2TileRegEq fa2AccL (fun w l ele =>
      f32Mul (fa.l (16 * w.val + wmmaRowOf l ele) (wmmaColOf l))
             (fa2Alpha scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l))) st12 := fun w l ele hele => by
    rw [hE12 w l ele hele]
    have hL11 : st11.vregs w l (tileRegBase fa2AccL + ele) = fa.l (16 * w.val + wmmaRowOf l ele) (wmmaColOf l) := by
      rw [show st11.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hL w l ele hele
    simp [evalHTileSrc, lowerMapOp, bvEvalValuOp, HMapOp.isUnaryWgMat, hL11, hAlpha11 w l ele hele]
  have mkOScaled : ∀ (d : Nat) (stA stB : HWgMatrixState 4),
      (∀ w l ele, ele < 8 → stA.vregs w l (tileRegBase (fa2AccO d) + ele) =
        fa.o (16 * w.val + wmmaRowOf l ele) (16 * d + wmmaColOf l)) →
      (∀ w l ele, ele < 8 → stA.vregs w l (tileRegBase fa2AccM + ele) =
        fa2Alpha scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) →
      (∀ w l ele, ele < 8 → stB.vregs w l (tileRegBase (fa2AccO d) + ele) =
        bvEvalValuOp (lowerMapOp .fmul) (evalHTileSrc stA w l ele (.reg (fa2AccO d)))
          (evalHTileSrc stA w l ele (.reg fa2AccM)) 0#32) →
      Fa2TileRegEq (fa2AccO d) (fun w l ele =>
        fa2OScaled scaleLog2e scoreFn fa (16 * w.val + wmmaRowOf l ele) (16 * d + wmmaColOf l)) stB := by
    intro d stA stB hPrev hAlp hOp w l ele hele
    have hCol : (16 * d + wmmaColOf l) % 16 = wmmaColOf l := by simp [wmmaColOf]
    simpa [evalHTileSrc, lowerMapOp, bvEvalValuOp, hPrev w l ele hele, hAlp w l ele hele,
      fa2OScaled, hCol] using hOp w l ele hele
  have hO17 : Fa2AccOMatches (fa2OScaled scaleLog2e scoreFn fa) st17 := ⟨
    fun w l ele hele => by
      rw [show st17.vregs w l _ = st13.vregs w l _ by wg_frame]
      simpa only [Nat.mul_zero, Nat.zero_add] using
        mkOScaled 0 st12 st13 (fun w l ele hele => by rw [show st12.vregs w l _ = st0.vregs w l _ by wg_frame, hO0 w l ele hele]; simp) (fun w l ele hele => by rw [show st12.vregs w l _ = st11.vregs w l _ by wg_frame]; exact hAlpha11 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE13) w l ele hele,
    fun w l ele hele => by
      rw [show st17.vregs w l _ = st14.vregs w l _ by wg_frame]
      exact mkOScaled 1 st13 st14 (fun w l ele hele => by rw [show st13.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO1 w l ele hele) (fun w l ele hele => by rw [show st13.vregs w l _ = st11.vregs w l _ by wg_frame]; exact hAlpha11 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE14) w l ele hele,
    fun w l ele hele => by
      rw [show st17.vregs w l _ = st15.vregs w l _ by wg_frame]
      exact mkOScaled 2 st14 st15 (fun w l ele hele => by rw [show st14.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO2 w l ele hele) (fun w l ele hele => by rw [show st14.vregs w l _ = st11.vregs w l _ by wg_frame]; exact hAlpha11 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE15) w l ele hele,
    fun w l ele hele => by
      rw [show st17.vregs w l _ = st16.vregs w l _ by wg_frame]
      exact mkOScaled 3 st15 st16 (fun w l ele hele => by rw [show st15.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO3 w l ele hele) (fun w l ele hele => by rw [show st15.vregs w l _ = st11.vregs w l _ by wg_frame]; exact hAlpha11 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE16) w l ele hele⟩
  have hM17 : Fa2TileRegEq fa2AccM (fun w l ele =>
      fa2MNew scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st17 := fun w l ele hele => by
    rw [hE17 w l ele hele]
    dsimp only [evalHTileSrc, lowerMapOp, bvEvalValuOp]
    rw [show st16.vregs w l (tileRegBase fa2AccTmp + ele) = st9.vregs w l (tileRegBase fa2AccTmp + ele) by wg_frame]
    exact hMNew9 w l ele hele
  -- Part 3
  dsimp only [fa2SoftmaxP3End]
  iterate 12 h_wg_mat_step
  rename_i st18 hM18 hL18 hFr18 hE18 st19 hM19 hL19 hFr19 hE19
    st20 hM20 hL20 hFr20 hE20 st21 hM21 hL21 hFr21 hE21
    st22 hM22 hL22 hFr22 hE22 st23 hM23 hL23 hFr23 hE23
    st24 hM24 hL24 hFr24 hE24 st25 hM25 hL25 hFr25 hE25
    st26 hM26 hL26 hFr26 hE26 st27 hM27 hL27 hFr27 hE27 st28 hM28 hL28 hFr28 hE28
    st29 hM29 hL29 hFr29 hE29
  apply HWgMatrixExecWP.tileMapElem fa2AccL .fadd (.reg fa2AccL) (.reg fa2AccTmp) 1 st29
  dsimp only
  let st30 : HWgMatrixState 4 :=
    { st29 with vregs := (fun w => hWriteSpan (st29.vregs w) (tileRegBase fa2AccL) fa2AccL.dwords
        (fun l ele => bvEvalValuOp (lowerMapOp .fadd) (evalHTileSrc st29 w l ele (.reg fa2AccL))
          (if HMapOp.fadd.isUnaryWgMat then 0#32 else evalHTileSrc st29 w l ele (.reg fa2AccTmp)) 0#32)) }
  have hM30 : WgStateMetaEq st30 st29 := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hL30 : st30.lds = st29.lds := rfl
  have hFr30 : VRegFrame st30 st29 (tileRegBase fa2AccL) (tileRegBase fa2AccL + fa2AccL.dwords) := fun w l r hr => by
    rcases hr with hr | hr <;> [exact hWriteSpan_lt _ l hr; exact hWriteSpan_ge _ l hr]
  have hE30 : ∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < fa2AccL.dwords,
      st30.vregs w l (tileRegBase fa2AccL + ele) =
        bvEvalValuOp (lowerMapOp .fadd) (evalHTileSrc st29 w l ele (.reg fa2AccL))
          (if HMapOp.fadd.isUnaryWgMat then 0#32 else evalHTileSrc st29 w l ele (.reg fa2AccTmp)) 0#32 :=
    fun w l ele hele => hWriteSpan_in _ l hele
  have mkP : ∀ (k : Nat) (stA stB stC : HWgMatrixState 4),
      (∀ w l ele, ele < 8 → stA.vregs w l (tileRegBase (fa2AccS k) + ele) =
        fa2SScaled scaleLog2e scoreFn k (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) →
      (∀ w l ele, ele < 8 → stA.vregs w l (tileRegBase fa2AccM + ele) =
        fa2MNew scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) →
      (∀ w l ele, ele < 8 → stB.vregs w l (tileRegBase (fa2AccS k) + ele) =
        bvEvalValuOp (lowerMapOp .fsub) (evalHTileSrc stA w l ele (.reg (fa2AccS k)))
          (evalHTileSrc stA w l ele (.reg fa2AccM)) 0#32) →
      (∀ w l ele, ele < 8 → stC.vregs w l (tileRegBase (fa2AccS k) + ele) =
        bvEvalValuOp (lowerMapOp .exp) (evalHTileSrc stB w l ele (.reg (fa2AccS k))) 0#32 0#32) →
      Fa2TileRegEq (fa2AccS k) (fun w l ele =>
        fa2PTile scaleLog2e scoreFn fa.m k (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) stC := by
    intro k stA stB stC hS hMN hSub hExp w l ele hele
    rw [hExp w l ele hele]
    simp only [evalHTileSrc, lowerMapOp, bvEvalValuOp, hSub w l ele hele, hS w l ele hele, hMN w l ele hele,
      HMapOp.isUnaryWgMat, Bool.false_eq_true, ↓reduceIte, fa2PTile]
  have hP25 : Fa2ScoresMatch (fun k row col => fa2PTile scaleLog2e scoreFn fa.m k row col) st25 := ⟨
    fun w l ele hele => by
      rw [show st25.vregs w l _ = st19.vregs w l _ by wg_frame]
      exact mkP 0 st17 st18 st19 (fun w l ele hele => by rw [show st17.vregs w l _ = st4.vregs w l _ by wg_frame]; exact hS_st4.1 w l ele hele) hM17 (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE18) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE19) w l ele hele,
    fun w l ele hele => by
      rw [show st25.vregs w l _ = st21.vregs w l _ by wg_frame]
      exact mkP 1 st19 st20 st21 (fun w l ele hele => by rw [show st19.vregs w l _ = st4.vregs w l _ by wg_frame]; exact hS_st4.2.1 w l ele hele) (fun w l ele hele => by rw [show st19.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hM17 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE20) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE21) w l ele hele,
    fun w l ele hele => by
      rw [show st25.vregs w l _ = st23.vregs w l _ by wg_frame]
      exact mkP 2 st21 st22 st23 (fun w l ele hele => by rw [show st21.vregs w l _ = st4.vregs w l _ by wg_frame]; exact hS_st4.2.2.1 w l ele hele) (fun w l ele hele => by rw [show st21.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hM17 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE22) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE23) w l ele hele,
    mkP 3 st23 st24 st25 (fun w l ele hele => by rw [show st23.vregs w l _ = st4.vregs w l _ by wg_frame]; exact hS_st4.2.2.2 w l ele hele) (fun w l ele hele => by rw [show st23.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hM17 w l ele hele) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE24) (by simpa only [HMapOp.isUnaryWgMat, tileRegDwords_acc, tileRegDwords_vec, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte] using hE25)⟩
  have hPSum28 : Fa2TileRegEq fa2AccTmp (fun w l ele =>
      fa2PRowSum scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele)
        ⟨wmmaColOf l, by simp [wmmaColOf]; exact Nat.mod_lt _ (by decide)⟩) st28 := fun w l ele hele => by
    rw [hE28 w l ele hele]
    have h27 := hE27 w l ele hele
    have h26 := hE26 w l ele hele
    simp only [lowerMapOp, HMapOp.isUnaryWgMat, Bool.false_eq_true, ↓reduceIte, evalHTileSrc, bvEvalValuOp,
      show st27.vregs w l (tileRegBase (fa2AccS 3) + ele) = st25.vregs w l (tileRegBase (fa2AccS 3) + ele) by wg_frame,
      show st26.vregs w l (tileRegBase (fa2AccS 2) + ele) = st25.vregs w l (tileRegBase (fa2AccS 2) + ele) by wg_frame,
      hP25.1 w l ele hele, hP25.2.1 w l ele hele, hP25.2.2.1 w l ele hele, hP25.2.2.2 w l ele hele] at h26 h27 ⊢
    rw [h27, h26]; rfl
  have hLTile29 : Fa2TileRegEq fa2AccTmp (fun w l ele =>
      faRowReduce16 .fadd (fa2PRowSum scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele))
        ⟨l.val % 16, Nat.mod_lt _ (by decide)⟩) st29 := fun w l ele hele => by
    rw [hE29 w l ele hele]
    refine rowReduce16Op_eq_faRowReduce16 .fadd
      (fun l' => st28.vregs w l' (tileRegBase fa2AccTmp + ele))
      (fa2PRowSum scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele)) l
      fun l' hl' => ?_
    rw [hPSum28 w l' ele hele]; dsimp only
    have hRowEq : wmmaRowOf l' ele = wmmaRowOf l ele := by simp [wmmaRowOf, hl']
    rw [hRowEq]; simp [wmmaColOf]
  have hLNew30 : Fa2TileRegEq fa2AccL (fun w l ele =>
      fa2LNew scaleLog2e scoreFn fa (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st30 := fun w l ele hele => by
    rw [hE30 w l ele hele]
    have hL29 : st29.vregs w l (tileRegBase fa2AccL + ele) =
        f32Mul (fa.l (16 * w.val + wmmaRowOf l ele) (wmmaColOf l))
               (fa2Alpha scaleLog2e scoreFn fa.m (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) := by
      rw [show st29.vregs w l _ = st12.vregs w l _ by wg_frame]; exact hLScaled12 w l ele hele
    have hT29 := hLTile29 w l ele hele
    simp only [lowerMapOp, HMapOp.isUnaryWgMat, Bool.false_eq_true, ↓reduceIte, evalHTileSrc, bvEvalValuOp,
      hL29, hT29, fa2LNew, wmmaColOf, Nat.mod_mod]
  suffices hPost : WgStateMetaEq st30 st0 ∧ st30.lds = st0.lds ∧ VRegFrame st30 st0 16 104 ∧
      Fa2StateMatches
        { o := fa2OScaled scaleLog2e scoreFn fa
          m := fa2MNew scaleLog2e scoreFn fa.m
          l := fa2LNew scaleLog2e scoreFn fa } st30 ∧
      Fa2ScoresMatch (fun k row col => fa2PTile scaleLog2e scoreFn fa.m k row col) st30 from hPost
  refine ⟨by wg_meta, by wg_lds_eq, by wg_frame,
    ⟨⟨fun w l ele hele => by rw [show st30.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hO17.1 w l ele hele,
      fun w l ele hele => by rw [show st30.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hO17.2.1 w l ele hele,
      fun w l ele hele => by rw [show st30.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hO17.2.2.1 w l ele hele,
      fun w l ele hele => by rw [show st30.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hO17.2.2.2 w l ele hele⟩,
     fun w l ele hele => by rw [show st30.vregs w l _ = st17.vregs w l _ by wg_frame]; exact hM17 w l ele hele,
     hLNew30⟩,
    ⟨fun w l ele hele => by rw [show st30.vregs w l _ = st25.vregs w l _ by wg_frame]; exact hP25.1 w l ele hele,
     fun w l ele hele => by rw [show st30.vregs w l _ = st25.vregs w l _ by wg_frame]; exact hP25.2.1 w l ele hele,
     fun w l ele hele => by rw [show st30.vregs w l _ = st25.vregs w l _ by wg_frame]; exact hP25.2.2.1 w l ele hele,
     fun w l ele hele => by rw [show st30.vregs w l _ = st25.vregs w l _ by wg_frame]; exact hP25.2.2.2 w l ele hele⟩⟩

set_option maxHeartbeats 400000 in
private lemma fa2AccumPVStage_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (kvIdx t : Nat) (hkv : kvIdx < kvTiles) (ht : t < 4)
    (pFn : Nat → Nat → Nat → BitVec 32)
    (oCur : Nat → Nat → BitVec 32) (st0 : HWgMatrixState 4)
    (hV : Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st0.lds)
    (hP : Fa2TileRegEq (fa2AccS t) (fun w l ele => pFn t (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) st0)
    (hO : Fa2AccOMatches oCur st0) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 (fa2AccumPVStage t) st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      LdsFrame st1 st0 24576 28736 ∧
      VRegFrame st1 st0 16 120 ∧
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ r : Nat, 48 ≤ r → r < 104 → st1.vregs w l r = st0.vregs w l r) ∧
      Fa2AccOMatches (fun row col => fa2AccumPVStep VTmat (64 * wgX) (64 * kvIdx) pFn oCur t row col) st1 := by
  have hOffP := fa2SmemOffP
  have hOffV := fa2SmemOffV t ht
  have hInitVT : ∀ d : Nat, d < 4 → ∀ r j, r < 16 → 16 * (4 * kvIdx + t) ≤ 2 * j → 2 * j < 16 * (4 * kvIdx + t) + 16 →
      hbmInit (ptrVT + BitVec.ofNat 64 (2 * ((16 * (4 * wgX + d) + r) * (64 * kvTiles) + 2 * j))) =
        packBf16Pair (VTmat (16 * (4 * wgX + d) + r) (2 * j))
                     (VTmat (16 * (4 * wgX + d) + r) (2 * j + 1)) := by
    intro d hd r j hr h1 h2
    have h := ctx.initVT (16 * d + r) kvIdx j (by omega) hkv (by omega) (by omega)
    simpa [show 64 * wgX + (16 * d + r) = 16 * (4 * wgX + d) + r by omega] using h
  rcases hO with ⟨hO0, hO1, hO2, hO3⟩
  dsimp only [fa2AccumPVStage]
  iterate 11 h_wg_mat_step
  rename_i st1 hM1 hVr1 hLf1 hPack st2 hM2 hL2 hFr2 hFA st3 hM3 hL3 hFr3 hFB0 st4 hM4 hL4 hFr4 hW0
    st5 hM5 hL5 hFr5 hFB1 st6 hM6 hL6 hFr6 hW1 st7 hM7 hL7 hFr7 hFB2 st8 hM8 hL8 hFr8 hW2
    st9 hM9 hL9 hFr9 hFB3 st10 hM10 hL10 hFr10 hW3
  apply HWgMatrixExecWP.syncThreads st10
  simp only [flashAttn2Rdna3HK, hOffP, hOffV] at hLf1 hPack hFA hFB0 hFB1 hFB2 hFB3
  have hLdsSame : st10.lds = st1.lds := by wg_lds_eq
  have hLdsFrame : LdsFrame st10 st0 24576 28736 := fun a ha => by
    rw [hLdsSame]
    exact hLf1 a (by omega)
  have hV_st1 : Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st1.lds :=
    fa2LdsBlockOk_preserve hV (fun a ha1 ha2 => hLf1 a (by omega))
  have stepTile : ∀ (d : Nat) (hd : d < 4) (stB stC : HWgMatrixState 4)
      (hFAb : ∀ w : Fin 4, ∀ l : Fin 32, ∀ d' < 8, stB.vregs w l (tileRegBase fa2FragA + d') =
        if d' < 4 then st1.lds (24576 + 512 * w.val + matSmemFragOff 0 l + 4 * d')
        else st1.lds (24576 + 512 * w.val + matSmemFragOff 1 l + 4 * (d' - 4)))
      (hFBb : ∀ w : Fin 4, ∀ l : Fin 32, ∀ d' < 8, stB.vregs w l (tileRegBase fa2FragB + d') =
        if d' < 4 then st1.lds (16384 + 2048 * t + 512 * d + matSmemFragOff 0 l + 4 * d')
        else st1.lds (16384 + 2048 * t + 512 * d + matSmemFragOff 1 l + 4 * (d' - 4)))
      (hAccB : Fa2TileRegEq (fa2AccO d) (fun w l ele => oCur (16 * w.val + wmmaRowOf l ele) (16 * d + wmmaColOf l)) stB)
      (hWd : ∀ w l ele, ele < 8 → stC.vregs w l (tileRegBase (fa2AccO d) + ele) =
        wmmaTileStep (stB.vregs w) fa2FragA fa2FragB (fa2AccO d) l ele),
      Fa2TileRegEq (fa2AccO d) (fun w l ele =>
        fa2AccumPVStep VTmat (64 * wgX) (64 * kvIdx) pFn oCur t
          (16 * w.val + wmmaRowOf l ele) (16 * d + wmmaColOf l)) stC := by
    intro d hd stB stC hFAb hFBb hAccB hWd w l ele hele
    rw [hWd w l ele hele]
    simp only [wmmaTileStep]
    have hrow16 : wmmaRowOf l ele < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
    have hcol16 : wmmaColOf l < 16 := by simp [wmmaColOf]; exact Nat.mod_lt _ (by decide)
    have hExtA :
        (fun k : Fin 16 => wmmaExtractBf16 (stB.vregs w) (wmmaRowOf l ele) (8 + 4 * (fa2FragA.id % 40)) k.val) =
        (fun k : Fin 16 => (pFn t (16 * w.val + wmmaRowOf l ele) k.val).extractLsb' 16 16) := by
      funext k
      have hPackEq := loadFromSmem_packBf16_extractBf16_bv st1.lds 24576 w.val
        (fun l' ele' => st0.readTile w (fa2AccS t) l' ele')
        (fun hb r d' hr hd' => by simpa using hPack w hb r d' hr hd')
        (stB.vregs w) fa2FragA (by decide) (hFAb w) (wmmaRowOf l ele) hrow16 k
      have hRead := hP w ⟨16 * (wmmaRowOf l ele % 2) + k.val, by have := k.isLt; omega⟩ (wmmaRowOf l ele / 2) (by omega)
      have hRowIdx : wmmaRowOf ⟨16 * (wmmaRowOf l ele % 2) + k.val, by have := k.isLt; omega⟩ (wmmaRowOf l ele / 2) = wmmaRowOf l ele := by
        simp [wmmaRowOf]; omega
      have hColIdx : wmmaColOf ⟨16 * (wmmaRowOf l ele % 2) + k.val, by have := k.isLt; omega⟩ = k.val := by
        simp [wmmaColOf]
      rw [hPackEq]
      dsimp only [HWgMatrixState.readTile]
      rw [hRead]; dsimp only
      rw [hRowIdx, hColIdx]
    have hExtB :
        (fun k : Fin 16 => wmmaExtractBf16 (stB.vregs w) (wmmaColOf l) (8 + 4 * (fa2FragB.id % 40)) k.val) =
        (fun k : Fin 16 => VTmat (64 * wgX + (16 * d + wmmaColOf l)) (64 * kvIdx + 16 * t + k.val)) := by
      funext k
      rw [loadFromSmem_wg_extractBf16_bv hbmInit ptrVT (4 * wgX + d) (4 * kvIdx + t) (64 * kvTiles) VTmat
        (hInitVT d hd) st1.lds (16384 + 2048 * t) d (hV_st1 t ht ⟨d, hd⟩)
        (stB.vregs w) fa2FragB (by decide) (hFBb w) (wmmaColOf l) hcol16 k]
      congr 1 <;> omega
    rw [hExtA, hExtB, hAccB w l ele hele]; rfl
  have hFA_st3 : ∀ w l d', d' < 8 → st3.vregs w l (tileRegBase fa2FragA + d') =
      if d' < 4 then st1.lds (24576 + 512 * w.val + matSmemFragOff 0 l + 4 * d')
      else st1.lds (24576 + 512 * w.val + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    rw [show st3.vregs w l (tileRegBase fa2FragA + d') = st2.vregs w l (tileRegBase fa2FragA + d') by wg_frame]
    simpa [fa2SelRow] using hFA w l d' hd'
  have hFB_st3 : ∀ w l d', d' < 8 → st3.vregs w l (tileRegBase fa2FragB + d') =
      if d' < 4 then st1.lds (16384 + 2048 * t + 512 * 0 + matSmemFragOff 0 l + 4 * d')
      else st1.lds (16384 + 2048 * t + 512 * 0 + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    simpa [fa2SelCol, show st2.lds = st1.lds by wg_lds_eq] using hFB0 w l d' hd'
  have hR0 := stepTile 0 (by decide) st3 st4 hFA_st3 hFB_st3 (fun w l ele hele => by
    rw [show st3.vregs w l _ = st0.vregs w l _ by wg_frame]; simpa [Nat.zero_mul, Nat.zero_add] using hO0 w l ele hele) hW0
  have hFA_st5 : ∀ w l d', d' < 8 → st5.vregs w l (tileRegBase fa2FragA + d') =
      if d' < 4 then st1.lds (24576 + 512 * w.val + matSmemFragOff 0 l + 4 * d')
      else st1.lds (24576 + 512 * w.val + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    rw [show st5.vregs w l (tileRegBase fa2FragA + d') = st2.vregs w l (tileRegBase fa2FragA + d') by wg_frame]
    simpa [fa2SelRow] using hFA w l d' hd'
  have hFB_st5 : ∀ w l d', d' < 8 → st5.vregs w l (tileRegBase fa2FragB + d') =
      if d' < 4 then st1.lds (16384 + 2048 * t + 512 * 1 + matSmemFragOff 0 l + 4 * d')
      else st1.lds (16384 + 2048 * t + 512 * 1 + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    simpa [fa2SelCol, show st4.lds = st1.lds by wg_lds_eq] using hFB1 w l d' hd'
  have hR1 := stepTile 1 (by decide) st5 st6 hFA_st5 hFB_st5 (fun w l ele hele => by
    rw [show st5.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO1 w l ele hele) hW1
  have hFA_st7 : ∀ w l d', d' < 8 → st7.vregs w l (tileRegBase fa2FragA + d') =
      if d' < 4 then st1.lds (24576 + 512 * w.val + matSmemFragOff 0 l + 4 * d')
      else st1.lds (24576 + 512 * w.val + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    rw [show st7.vregs w l (tileRegBase fa2FragA + d') = st2.vregs w l (tileRegBase fa2FragA + d') by wg_frame]
    simpa [fa2SelRow] using hFA w l d' hd'
  have hFB_st7 : ∀ w l d', d' < 8 → st7.vregs w l (tileRegBase fa2FragB + d') =
      if d' < 4 then st1.lds (16384 + 2048 * t + 512 * 2 + matSmemFragOff 0 l + 4 * d')
      else st1.lds (16384 + 2048 * t + 512 * 2 + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    simpa [fa2SelCol, show st6.lds = st1.lds by wg_lds_eq] using hFB2 w l d' hd'
  have hR2 := stepTile 2 (by decide) st7 st8 hFA_st7 hFB_st7 (fun w l ele hele => by
    rw [show st7.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO2 w l ele hele) hW2
  have hFA_st9 : ∀ w l d', d' < 8 → st9.vregs w l (tileRegBase fa2FragA + d') =
      if d' < 4 then st1.lds (24576 + 512 * w.val + matSmemFragOff 0 l + 4 * d')
      else st1.lds (24576 + 512 * w.val + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    rw [show st9.vregs w l (tileRegBase fa2FragA + d') = st2.vregs w l (tileRegBase fa2FragA + d') by wg_frame]
    simpa [fa2SelRow] using hFA w l d' hd'
  have hFB_st9 : ∀ w l d', d' < 8 → st9.vregs w l (tileRegBase fa2FragB + d') =
      if d' < 4 then st1.lds (16384 + 2048 * t + 512 * 3 + matSmemFragOff 0 l + 4 * d')
      else st1.lds (16384 + 2048 * t + 512 * 3 + matSmemFragOff 1 l + 4 * (d' - 4)) := fun w l d' hd' => by
    simpa [fa2SelCol, show st8.lds = st1.lds by wg_lds_eq] using hFB3 w l d' hd'
  have hR3 := stepTile 3 (by decide) st9 st10 hFA_st9 hFB_st9 (fun w l ele hele => by
    rw [show st9.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO3 w l ele hele) hW3
  refine ⟨by wg_meta, hLdsFrame, by wg_frame, fun w l r hr1 hr2 => by wg_frame,
    ⟨fun w l ele hele => by
      rw [show st10.vregs w l (tileRegBase (fa2AccO 0) + ele) = st4.vregs w l (tileRegBase (fa2AccO 0) + ele) by wg_frame]
      dsimp only
      have hZ : 16 * 0 + wmmaColOf l = wmmaColOf l := Nat.zero_add _
      rw [← hZ]; exact hR0 w l ele hele,
     fun w l ele hele => by rw [show st10.vregs w l (tileRegBase (fa2AccO 1) + ele) = st6.vregs w l (tileRegBase (fa2AccO 1) + ele) by wg_frame]; exact hR1 w l ele hele,
     fun w l ele hele => by rw [show st10.vregs w l (tileRegBase (fa2AccO 2) + ele) = st8.vregs w l (tileRegBase (fa2AccO 2) + ele) by wg_frame]; exact hR2 w l ele hele,
     hR3⟩⟩

private lemma fa2AccumPV_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (kvIdx : Nat) (hkv : kvIdx < kvTiles)
    (pFn : Nat → Nat → Nat → BitVec 32)
    (o0 : Nat → Nat → BitVec 32) (st0 : HWgMatrixState 4)
    (hV : Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st0.lds)
    (hP : Fa2ScoresMatch pFn st0)
    (hO : Fa2AccOMatches o0 st0) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2AccumPV st0 fun st1 =>
      WgStateMetaEq st1 st0 ∧
      LdsFrame st1 st0 24576 28736 ∧
      VRegFrame st1 st0 16 120 ∧
      (∀ w : Fin 4, ∀ l : Fin 32, ∀ r : Nat, 48 ≤ r → r < 64 → st1.vregs w l r = st0.vregs w l r) ∧
      Fa2AccOMatches
        (fa2AccumPVStep VTmat (64 * wgX) (64 * kvIdx) pFn
          (fa2AccumPVStep VTmat (64 * wgX) (64 * kvIdx) pFn
            (fa2AccumPVStep VTmat (64 * wgX) (64 * kvIdx) pFn
              (fa2AccumPVStep VTmat (64 * wgX) (64 * kvIdx) pFn o0 0) 1) 2) 3) st1 := by
  dsimp only [fa2AccumPV]
  refine HWgMatrixExecWP.seq _ _ (fa2AccumPVStage_wp ctx kvIdx 0 hkv (by decide) pFn o0 st0 hV hP.1 hO) ?_
  intro st1 ⟨hM1, hL1, hFr1, hKeep1, hO1⟩
  have hV1 : Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st1.lds :=
    fa2LdsBlockOk_preserve hV (fun a ha1 ha2 => hL1 a (by omega))
  refine HWgMatrixExecWP.seq _ _
    (fa2AccumPVStage_wp ctx kvIdx 1 hkv (by decide) pFn _ st1 hV1
      (fun w l ele hele => by rw [hKeep1 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega)]; exact hP.2.1 w l ele hele) hO1) ?_
  intro st2 ⟨hM2, hL2, hFr2, hKeep2, hO2⟩
  have hV2 : Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st2.lds :=
    fa2LdsBlockOk_preserve hV1 (fun a ha1 ha2 => hL2 a (by omega))
  refine HWgMatrixExecWP.seq _ _
    (fa2AccumPVStage_wp ctx kvIdx 2 hkv (by decide) pFn _ st2 hV2
      (fun w l ele hele => by
        rw [hKeep2 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega),
            hKeep1 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega)]
        exact hP.2.2.1 w l ele hele) hO2) ?_
  intro st3 ⟨hM3, hL3, hFr3, hKeep3, hO3⟩
  have hV3 : Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st3.lds :=
    fa2LdsBlockOk_preserve hV2 (fun a ha1 ha2 => hL3 a (by omega))
  refine HWgMatrixExecWP.mono
    (fa2AccumPVStage_wp ctx kvIdx 3 hkv (by decide) pFn _ st3 hV3
      (fun w l ele hele => by
        rw [hKeep3 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega),
            hKeep2 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega),
            hKeep1 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega)]
        exact hP.2.2.2 w l ele hele) hO3) ?_
  intro st4 ⟨hM4, hL4, hFr4, hKeep4, hO4⟩
  exact ⟨by wg_meta,
    fun a ha => by rw [hL4 a ha, hL3 a ha, hL2 a ha, hL1 a ha],
    by wg_frame,
    fun w l r hr1 hr2 => by
      rw [hKeep4 w l r hr1 (by omega), hKeep3 w l r hr1 (by omega),
          hKeep2 w l r hr1 (by omega), hKeep1 w l r hr1 (by omega)],
    hO4⟩

private lemma fa2Epilogue_wp {hbmInit : BitVec 64 → BitVec 32} (ptrO : BitVec 64)
    (wgX wgY kvTiles : Nat) (valOut : Nat → Nat → BitVec 32) (fa : Fa2TileState)
    (hValEq : ∀ row d, row < 64 → d < 64 →
      valOut (64 * (wgX * kvTiles + wgY) + row) d = f32Mul (fa.o row d) (HwFp.rcp (fa.l row (d % 16))))
    (hBoundO : 4 * ((64 * (wgX * kvTiles + wgY) + 64) * 64 + 64) < 2 ^ 32)
    (st0 : HWgMatrixState 4)
    (hHbm : st0.hbm = hbmInit) (hX : st0.wgX = wgX) (hY : st0.wgY = wgY)
    (hPO : st0.ptrs 3 = ptrO)
    (hU0 : (st0.u32s 0).toNat = 64 * kvTiles) (hU1 : (st0.u32s 1).toNat = 64)
    (hFa : Fa2StateMatches fa st0) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2Epilogue st0 fun stF =>
      (∀ r c : Nat, r < 64 → c < 64 →
        stF.hbm (ptrO + BitVec.ofNat 64 (4 * ((64 * (wgX * kvTiles + wgY) + r) * 64 + c))) =
          valOut (64 * (wgX * kvTiles + wgY) + r) c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 64 → c < 64 →
          ptrO + BitVec.ofNat 64 (4 * ((64 * (wgX * kvTiles + wgY) + r) * 64 + c)) ≠ a) →
        stF.hbm a = hbmInit a) := by
  rcases hFa with ⟨⟨hO0, hO1, hO2, hO3⟩, _, hL⟩
  dsimp only [fa2Epilogue]
  iterate 5 h_wg_mat_step
  rename_i st1 hM1 hL1 hFr1 hRcp st2 hM2 hL2 hFr2 hOM0 st3 hM3 hL3 hFr3 hOM1
    st4 hM4 hL4 hFr4 hOM2 st5 hM5 hL5 hFr5 hOM3
  let rowBase := 64 * (wgX * kvTiles + wgY)
  have hRowBaseEq : ∀ (st : HWgMatrixState 4) (d : Nat),
      (st.u32s 0).toNat = 64 * kvTiles →
      evalStoreRowBase (fa2LayoutO d) wgX wgY 4 st.u32s = rowBase := fun st d hu0 => by
    simp [fa2LayoutO, evalStoreRowBase, hu0, rowBase]; ring
  have hColB : ∀ (d : Nat), d < 4 → ∀ w : Fin 4, 16 * waveGridCol w.val (fa2LayoutO d) + 16 ≤ 64 := by
    intro d hd w; rw [(fa2LayoutO_grid d w).2]; omega
  have hBnd : ∀ (d : Nat), d < 4 → ∀ w : Fin 4,
      4 * ((rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + 16) * 64 +
           (16 * waveGridCol w.val (fa2LayoutO d) + 16)) < 2 ^ 32 := by
    intro d hd w; rw [(fa2LayoutO_grid d w).1, (fa2LayoutO_grid d w).2]
    have hw := w.isLt
    have h1 : (rowBase + 16 * w.val + 16) * 64 ≤ (rowBase + 64) * 64 :=
      Nat.mul_le_mul_right 64 (by omega)
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 4 (Nat.add_le_add h1 (by omega))) hBoundO
  have mkAcc : ∀ (d : Nat), d < 4 → ∀ (st : HWgMatrixState 4),
      (∀ w l ele, ele < 8 → st.vregs w l (tileRegBase (fa2AccO d) + ele) =
        valOut (rowBase + (16 * w.val + wmmaRowOf l ele)) (16 * d + wmmaColOf l)) →
      ∀ w : Fin 4, ∀ l : Fin 32, ∀ ele < 8,
        st.readTile w (fa2AccO d) l ele =
          valOut (rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + wmmaRowOf l ele)
                 (16 * waveGridCol w.val (fa2LayoutO d) + wmmaColOf l) := by
    intro d hd st hAcc w l ele hele
    rw [(fa2LayoutO_grid d w).1, (fa2LayoutO_grid d w).2]
    simpa [HWgMatrixState.readTile, show rowBase + 16 * w.val + wmmaRowOf l ele =
      rowBase + (16 * w.val + wmmaRowOf l ele) by omega] using hAcc w l ele hele
  have mkNorm : ∀ (d : Nat), d < 4 → ∀ (stA stB : HWgMatrixState 4),
      (∀ w l ele, ele < 8 → stA.vregs w l (tileRegBase (fa2AccO d) + ele) =
        fa.o (16 * w.val + wmmaRowOf l ele) (16 * d + wmmaColOf l)) →
      (∀ w l ele, ele < 8 → stA.vregs w l (tileRegBase fa2AccTmp + ele) =
        HwFp.rcp (fa.l (16 * w.val + wmmaRowOf l ele) (wmmaColOf l))) →
      (∀ w l ele, ele < 8 → stB.vregs w l (tileRegBase (fa2AccO d) + ele) =
        bvEvalValuOp (lowerMapOp .fmul) (evalHTileSrc stA w l ele (.reg (fa2AccO d)))
          (evalHTileSrc stA w l ele (.reg fa2AccTmp)) 0#32) →
      ∀ w l ele, ele < 8 → stB.vregs w l (tileRegBase (fa2AccO d) + ele) =
        valOut (rowBase + (16 * w.val + wmmaRowOf l ele)) (16 * d + wmmaColOf l) := by
    intro d hd stA stB hOa hTa hMul w l ele hele
    have hRowLt : 16 * w.val + wmmaRowOf l ele < 64 := by
      have := w.isLt; simp [wmmaRowOf]; have := l.isLt; omega
    have hColLt : 16 * d + wmmaColOf l < 64 := by
      simp [wmmaColOf]; have := Nat.mod_lt l.val (by decide : 0 < 16); omega
    have hColMod : (16 * d + wmmaColOf l) % 16 = wmmaColOf l := by
      simp [wmmaColOf]
    rw [hValEq _ _ hRowLt hColLt, hColMod, hMul w l ele hele]
    simp [evalHTileSrc, lowerMapOp, bvEvalValuOp, hOa w l ele hele, hTa w l ele hele]
  have hTmp1 : ∀ w l ele, ele < 8 → st1.vregs w l (tileRegBase fa2AccTmp + ele) =
      HwFp.rcp (fa.l (16 * w.val + wmmaRowOf l ele) (wmmaColOf l)) := fun w l ele hele => by
    rw [hRcp w l ele hele]
    simp [evalHTileSrc, lowerMapOp, bvEvalValuOp, hL w l ele hele]
  have hN0 := mkNorm 0 (by decide) st1 st2 (fun w l ele hele => by rw [show st1.vregs w l _ = st0.vregs w l _ by wg_frame, hO0 w l ele hele]; simp) hTmp1 hOM0
  have hN1 := mkNorm 1 (by decide) st2 st3 (fun w l ele hele => by rw [show st2.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO1 w l ele hele) (fun w l ele hele => by rw [show st2.vregs w l _ = st1.vregs w l _ by wg_frame]; exact hTmp1 w l ele hele) hOM1
  have hN2 := mkNorm 2 (by decide) st3 st4 (fun w l ele hele => by rw [show st3.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO2 w l ele hele) (fun w l ele hele => by rw [show st3.vregs w l _ = st1.vregs w l _ by wg_frame]; exact hTmp1 w l ele hele) hOM2
  have hN3 := mkNorm 3 (by decide) st4 st5 (fun w l ele hele => by rw [show st4.vregs w l _ = st0.vregs w l _ by wg_frame]; exact hO3 w l ele hele) (fun w l ele hele => by rw [show st4.vregs w l _ = st1.vregs w l _ by wg_frame]; exact hTmp1 w l ele hele) hOM3
  have storeCore : ∀ (d : Nat) (hd : d < 4) (stCur : HWgMatrixState 4)
      (hU0Cur : (stCur.u32s 0).toNat = 64 * kvTiles) (hU1Cur : (stCur.u32s 1).toNat = 64)
      (hXCur : stCur.wgX = wgX) (hYCur : stCur.wgY = wgY) (hPOCur : stCur.ptrs 3 = ptrO)
      (hAccCur : ∀ w l ele, ele < 8 → stCur.vregs w l (tileRegBase (fa2AccO d) + ele) =
        valOut (rowBase + (16 * w.val + wmmaRowOf l ele)) (16 * d + wmmaColOf l))
      (PrevWritten : Nat → Nat → Prop)
      (hPrev : ∀ R C, PrevWritten R C → C < 64 → 4 * (R * 64 + C) < 2 ^ 32 →
        stCur.hbm (ptrO + BitVec.ofNat 64 (4 * (R * 64 + C))) = valOut R C)
      (hFrame : ∀ a : BitVec 64, (∀ R C, PrevWritten R C → ptrO + BitVec.ofNat 64 (4 * (R * 64 + C)) ≠ a) → stCur.hbm a = hbmInit a)
      (hPrevDisj : ∀ R C, PrevWritten R C → C < 64 → 4 * (R * 64 + C) < 2 ^ 32 →
        ∀ w : Fin 4, ∀ r c, r < 16 → c < 16 →
          ptrO + BitVec.ofNat 64 (4 * ((rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r) * 64 +
            (16 * waveGridCol w.val (fa2LayoutO d) + c))) ≠
          ptrO + BitVec.ofNat 64 (4 * (R * 64 + C))),
      let st' : HWgMatrixState 4 :=
        { stCur with
          hbm := matStoreWgRowHbm 4 stCur.hbm (stCur.ptrs 3)
            (evalStoreRowBase (fa2LayoutO d) stCur.wgX stCur.wgY 4 stCur.u32s) 0
            (stCur.u32s 1).toNat (fa2LayoutO d) (fun w l ele => stCur.readTile w (fa2AccO d) l ele) }
      st'.wgX = wgX ∧ st'.wgY = wgY ∧ st'.ptrs 3 = ptrO ∧ st'.u32s = stCur.u32s ∧ st'.vregs = stCur.vregs ∧
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
            R = rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r ∧
            C = 16 * waveGridCol w.val (fa2LayoutO d) + c) →
        C < 64 → 4 * (R * 64 + C) < 2 ^ 32 →
        st'.hbm (ptrO + BitVec.ofNat 64 (4 * (R * 64 + C))) = valOut R C) ∧
      (∀ a : BitVec 64,
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
              R = rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r ∧
              C = 16 * waveGridCol w.val (fa2LayoutO d) + c) →
          ptrO + BitVec.ofNat 64 (4 * (R * 64 + C)) ≠ a) →
        st'.hbm a = hbmInit a) := by
    intro d hd stCur hU0Cur hU1Cur hXCur hYCur hPOCur hAccCur PrevWritten hPrev hFrame hPrevDisj
    refine ⟨hXCur, hYCur, hPOCur, rfl, rfl, ?_, ?_⟩
    · intro R C hRC hCN hRC32
      dsimp only
      rw [hPOCur, hXCur, hYCur, hRowBaseEq stCur d hU0Cur, hU1Cur]
      rcases hRC with hPrevRC | ⟨w, r, c, hr, hc, rfl, rfl⟩
      · rw [matStoreWgRowHbm_outside 4 stCur.hbm ptrO rowBase 0 64 (fa2LayoutO d) _ _
          (fun w r c hr hc => by simpa [Nat.zero_add] using hPrevDisj R C hPrevRC hCN hRC32 w r c hr hc)]
        exact hPrev R C hPrevRC hCN hRC32
      · rw [← show 0 + 16 * waveGridCol w.val (fa2LayoutO d) + c = 16 * waveGridCol w.val (fa2LayoutO d) + c by omega]
        rw [matStoreWgRowHbm_in_tile 4 stCur.hbm ptrO rowBase 0 64 (fa2LayoutO d) _
          (fun w => by simpa using hColB d hd w) (fun w => by simpa using hBnd d hd w)
          (by simp [fa2LayoutO]) (by simp [fa2LayoutO]) (by simp [fa2LayoutO]) w hr hc]
        rw [mkAcc d hd stCur hAccCur w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) (by omega)]
        have h1 : wmmaRowOf ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) = r := by simp only [wmmaRowOf]; omega
        have h2 : wmmaColOf ⟨(r % 2) * 16 + c, by omega⟩ = c := by simp only [wmmaColOf]; omega
        rw [h1, h2]; simp only [Nat.zero_add]
    · intro a ha
      dsimp only
      rw [hPOCur, hXCur, hYCur, hRowBaseEq stCur d hU0Cur, hU1Cur]
      rw [matStoreWgRowHbm_outside 4 stCur.hbm ptrO rowBase 0 64 (fa2LayoutO d) _ a
        (fun w r c hr hc => by simpa [Nat.zero_add] using ha _ _ (Or.inr ⟨w, r, c, hr, hc, rfl, rfl⟩))]
      exact hFrame a (fun R C hP => ha R C (Or.inl hP))
  have storeStep : ∀ (d : Nat) (hd : d < 4) (stCur : HWgMatrixState 4) (rest : HStmt)
      (hU0Cur : (stCur.u32s 0).toNat = 64 * kvTiles) (hU1Cur : (stCur.u32s 1).toNat = 64)
      (hXCur : stCur.wgX = wgX) (hYCur : stCur.wgY = wgY) (hPOCur : stCur.ptrs 3 = ptrO)
      (hAccCur : ∀ w l ele, ele < 8 → stCur.vregs w l (tileRegBase (fa2AccO d) + ele) =
        valOut (rowBase + (16 * w.val + wmmaRowOf l ele)) (16 * d + wmmaColOf l))
      (PrevWritten : Nat → Nat → Prop)
      (hPrev : ∀ R C, PrevWritten R C → C < 64 → 4 * (R * 64 + C) < 2 ^ 32 →
        stCur.hbm (ptrO + BitVec.ofNat 64 (4 * (R * 64 + C))) = valOut R C)
      (hFrame : ∀ a : BitVec 64, (∀ R C, PrevWritten R C → ptrO + BitVec.ofNat 64 (4 * (R * 64 + C)) ≠ a) → stCur.hbm a = hbmInit a)
      (hPrevDisj : ∀ R C, PrevWritten R C → C < 64 → 4 * (R * 64 + C) < 2 ^ 32 →
        ∀ w : Fin 4, ∀ r c, r < 16 → c < 16 →
          ptrO + BitVec.ofNat 64 (4 * ((rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r) * 64 +
            (16 * waveGridCol w.val (fa2LayoutO d) + c))) ≠
          ptrO + BitVec.ofNat 64 (4 * (R * 64 + C)))
      {Q' : HWgMatrixState 4 → Prop}
      (hCont : ∀ stNext : HWgMatrixState 4,
        stNext.wgX = wgX → stNext.wgY = wgY → stNext.ptrs 3 = ptrO →
        stNext.u32s = stCur.u32s → stNext.vregs = stCur.vregs →
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
              R = rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r ∧
              C = 16 * waveGridCol w.val (fa2LayoutO d) + c) →
          C < 64 → 4 * (R * 64 + C) < 2 ^ 32 →
          stNext.hbm (ptrO + BitVec.ofNat 64 (4 * (R * 64 + C))) = valOut R C) →
        (∀ a : BitVec 64,
          (∀ R C, (PrevWritten R C ∨
              ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
                R = rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r ∧
                C = 16 * waveGridCol w.val (fa2LayoutO d) + c) →
            ptrO + BitVec.ofNat 64 (4 * (R * 64 + C)) ≠ a) →
          stNext.hbm a = hbmInit a) →
        HWgMatrixExecWP flashAttn2Rdna3HK 4 rest stNext Q'),
      HWgMatrixExecWP flashAttn2Rdna3HK 4
        (.seq (.storeMatrixTile (fa2AccO d) 3 1 32 32 .b32 (fa2LayoutO d)) rest) stCur Q' := by
    intro d hd stCur rest hU0Cur hU1Cur hXCur hYCur hPOCur hAccCur PrevWritten hPrev hFrame hPrevDisj Q' hCont
    have hCore := storeCore d hd stCur hU0Cur hU1Cur hXCur hYCur hPOCur hAccCur PrevWritten hPrev hFrame hPrevDisj
    let PNext : HWgMatrixState 4 → Prop := fun stNext =>
      stNext.wgX = wgX ∧ stNext.wgY = wgY ∧ stNext.ptrs 3 = ptrO ∧
      stNext.u32s = stCur.u32s ∧ stNext.vregs = stCur.vregs ∧
      (∀ R C, (PrevWritten R C ∨
          ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
            R = rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r ∧
            C = 16 * waveGridCol w.val (fa2LayoutO d) + c) →
        C < 64 → 4 * (R * 64 + C) < 2 ^ 32 →
        stNext.hbm (ptrO + BitVec.ofNat 64 (4 * (R * 64 + C))) = valOut R C) ∧
      (∀ a : BitVec 64,
        (∀ R C, (PrevWritten R C ∨
            ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
              R = rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r ∧
              C = 16 * waveGridCol w.val (fa2LayoutO d) + c) →
          ptrO + BitVec.ofNat 64 (4 * (R * 64 + C)) ≠ a) →
        stNext.hbm a = hbmInit a)
    refine HWgMatrixExecWP.seq PNext Q' ?_ ?_
    · refine HWgMatrixExecWP.storeMatrixTile (fa2AccO d) 3 1 32 32 .b32 (fa2LayoutO d) stCur ?_
      refine ⟨by simpa [hU1Cur] using hColB d hd, ?_, ?_⟩
      · rw [hXCur, hYCur, hRowBaseEq stCur d hU0Cur, hU1Cur]; exact hBnd d hd
      · exact hCore
    · intro stNext ⟨h1, h2, h3, h4, h5, h6, h7⟩
      exact hCont stNext h1 h2 h3 h4 h5 h6 h7
  have hDisj : ∀ (d : Nat) (hd : d < 4) R C, R < rowBase + 64 → C < 16 * d → 4 * (R * 64 + C) < 2 ^ 32 →
      ∀ w : Fin 4, ∀ r c, r < 16 → c < 16 →
        ptrO + BitVec.ofNat 64 (4 * ((rowBase + 16 * waveGridRow w.val (fa2LayoutO d) + r) * 64 +
          (16 * waveGridCol w.val (fa2LayoutO d) + c))) ≠
        ptrO + BitVec.ofNat 64 (4 * (R * 64 + C)) := by
    intro d hd R C hR hC h32 w r c hr hc heq
    rw [(fa2LayoutO_grid d w).1, (fa2LayoutO_grid d w).2] at heq
    have hBndW : 4 * ((rowBase + 16 * w.val + r) * 64 + (16 * d + c)) < 2 ^ 32 := by
      have hw := w.isLt
      have h1 : (rowBase + 16 * w.val + r + 1) * 64 ≤ (rowBase + 64) * 64 := Nat.mul_le_mul_right 64 (by omega)
      have h2 : rowBase + 16 * w.val + r ≤ rowBase + 63 := by omega
      have h3 : (rowBase + 16 * w.val + r) * 64 ≤ (rowBase + 63) * 64 := Nat.mul_le_mul_right 64 h2
      have h4 : (rowBase + 63) * 64 + 64 = (rowBase + 64) * 64 := by ring
      omega
    have heq64 : BitVec.ofNat 64 (4 * ((rowBase + 16 * w.val + r) * 64 + (16 * d + c))) =
        BitVec.ofNat 64 (4 * (R * 64 + C)) := by
      have := congrArg (· - ptrO) heq
      simpa [add_sub_cancel_left] using this
    have h1 := congrArg BitVec.toNat heq64
    simp only [BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by omega : 4 * ((rowBase + 16 * w.val + r) * 64 + (16 * d + c)) < 2 ^ 64),
      Nat.mod_eq_of_lt (by omega : 4 * (R * 64 + C) < 2 ^ 64)] at h1
    omega
  have h5U0 : (st5.u32s 0).toNat = 64 * kvTiles := congrArg BitVec.toNat (by wg_meta : st5.u32s 0 = st0.u32s 0) |>.trans hU0
  have h5U1 : (st5.u32s 1).toNat = 64 := congrArg BitVec.toNat (by wg_meta : st5.u32s 1 = st0.u32s 1) |>.trans hU1
  have h5X : st5.wgX = wgX := by wg_meta
  have h5Y : st5.wgY = wgY := by wg_meta
  have h5P : st5.ptrs 3 = ptrO := by wg_meta
  have h5H : st5.hbm = hbmInit := by wg_meta
  let P0 (_ _ : Nat) : Prop := False
  let P1 (R C : Nat) : Prop := rowBase ≤ R ∧ R < rowBase + 64 ∧ C < 16
  let P2 (R C : Nat) : Prop := rowBase ≤ R ∧ R < rowBase + 64 ∧ C < 32
  let P3 (R C : Nat) : Prop := rowBase ≤ R ∧ R < rowBase + 64 ∧ C < 48
  refine storeStep 0 (by decide) st5 _ h5U0 h5U1 h5X h5Y h5P
    (fun w l ele hele => by rw [show st5.vregs w l _ = st2.vregs w l _ by wg_frame]; exact hN0 w l ele hele)
    P0 (fun _ _ h => False.elim h) (fun a _ => congrFun h5H a) (fun _ _ h => False.elim h) ?_
  intro st6 h6X h6Y h6P h6U h6V h6W h6F
  refine storeStep 1 (by decide) st6 _ (by rw [h6U]; exact h5U0) (by rw [h6U]; exact h5U1) h6X h6Y h6P
    (fun w l ele hele => by rw [h6V, show st5.vregs w l _ = st3.vregs w l _ by wg_frame]; exact hN1 w l ele hele) P1
    (fun R C ⟨_, hR2, hC⟩ _ h32 => by
      have hSub : ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
          R = rowBase + 16 * waveGridRow w.val (fa2LayoutO 0) + r ∧
          C = 16 * waveGridCol w.val (fa2LayoutO 0) + c := by
        let w : Fin 4 := ⟨(R - rowBase) / 16, by omega⟩
        exact ⟨w, (R - rowBase) % 16, C, by omega, by omega,
          by rw [(fa2LayoutO_grid 0 w).1]; dsimp [w]; omega,
          by rw [(fa2LayoutO_grid 0 w).2]; omega⟩
      exact h6W R C (Or.inr hSub) (by omega) h32)
    (fun a ha => h6F a fun R C hOr => by
      rcases hOr with hF | ⟨w, r, c, hr, hc, rfl, rfl⟩
      · exact False.elim hF
      · rw [(fa2LayoutO_grid 0 w).1, (fa2LayoutO_grid 0 w).2]
        have hw := w.isLt
        exact ha _ _ ⟨by omega, by omega, by omega⟩)
    (fun R C ⟨_, hR2, hC⟩ _ h32 => hDisj 1 (by decide) R C hR2 hC h32) ?_
  intro st7 h7X h7Y h7P h7U h7V h7W h7F
  refine storeStep 2 (by decide) st7 _ (by rw [h7U, h6U]; exact h5U0) (by rw [h7U, h6U]; exact h5U1) h7X h7Y h7P
    (fun w l ele hele => by rw [h7V, h6V, show st5.vregs w l _ = st4.vregs w l _ by wg_frame]; exact hN2 w l ele hele) P2
    (fun R C ⟨hR1, hR2, hC⟩ _ h32 => by
      by_cases h16 : C < 16
      · exact h7W R C (Or.inl ⟨hR1, hR2, h16⟩) (by omega) h32
      · have hSub : ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
            R = rowBase + 16 * waveGridRow w.val (fa2LayoutO 1) + r ∧
            C = 16 * waveGridCol w.val (fa2LayoutO 1) + c := by
          let w : Fin 4 := ⟨(R - rowBase) / 16, by omega⟩
          exact ⟨w, (R - rowBase) % 16, C - 16, by omega, by omega,
            by rw [(fa2LayoutO_grid 1 w).1]; dsimp [w]; omega,
            by rw [(fa2LayoutO_grid 1 w).2]; omega⟩
        exact h7W R C (Or.inr hSub) (by omega) h32)
    (fun a ha => h7F a fun R C hOr => by
      rcases hOr with ⟨hR1, hR2, hC⟩ | ⟨w, r, c, hr, hc, rfl, rfl⟩
      · exact ha R C ⟨hR1, hR2, by omega⟩
      · rw [(fa2LayoutO_grid 1 w).1, (fa2LayoutO_grid 1 w).2]
        have hw := w.isLt
        exact ha _ _ ⟨by omega, by omega, by omega⟩)
    (fun R C ⟨_, hR2, hC⟩ _ h32 => hDisj 2 (by decide) R C hR2 hC h32) ?_
  intro st8 h8X h8Y h8P h8U h8V h8W h8F
  have h8U0 : (st8.u32s 0).toNat = 64 * kvTiles := by rw [h8U, h7U, h6U]; exact h5U0
  have h8U1 : (st8.u32s 1).toNat = 64 := by rw [h8U, h7U, h6U]; exact h5U1
  have hCore3 := storeCore 3 (by decide) st8 h8U0 h8U1 h8X h8Y h8P
    (fun w l ele hele => by rw [h8V, h7V, h6V]; exact hN3 w l ele hele)
    P3
    (fun R C ⟨hR1, hR2, hC⟩ _ h32 => by
      by_cases h32c : C < 32
      · exact h8W R C (Or.inl ⟨hR1, hR2, h32c⟩) (by omega) h32
      · have hSub : ∃ w : Fin 4, ∃ r c, r < 16 ∧ c < 16 ∧
            R = rowBase + 16 * waveGridRow w.val (fa2LayoutO 2) + r ∧
            C = 16 * waveGridCol w.val (fa2LayoutO 2) + c := by
          let w : Fin 4 := ⟨(R - rowBase) / 16, by omega⟩
          exact ⟨w, (R - rowBase) % 16, C - 32, by omega, by omega,
            by rw [(fa2LayoutO_grid 2 w).1]; dsimp [w]; omega,
            by rw [(fa2LayoutO_grid 2 w).2]; omega⟩
        exact h8W R C (Or.inr hSub) (by omega) h32)
    (fun a ha => h8F a fun R C hOr => by
      rcases hOr with ⟨hR1, hR2, hC⟩ | ⟨w, r, c, hr, hc, rfl, rfl⟩
      · exact ha R C ⟨hR1, hR2, by omega⟩
      · rw [(fa2LayoutO_grid 2 w).1, (fa2LayoutO_grid 2 w).2]
        have hw := w.isLt
        exact ha _ _ ⟨by omega, by omega, by omega⟩)
    (fun R C ⟨_, hR2, hC⟩ _ h32 => hDisj 3 (by decide) R C hR2 hC h32)
  refine HWgMatrixExecWP.storeMatrixTile (fa2AccO 3) 3 1 32 32 .b32 (fa2LayoutO 3) st8 ?_
  refine ⟨by simpa [h8U1] using hColB 3 (by decide), ?_, ?_⟩
  · rw [h8X, h8Y, hRowBaseEq st8 3 h8U0, h8U1]; exact hBnd 3 (by decide)
  · have ⟨_, _, _, _, _, h9W, h9F⟩ := hCore3
    refine ⟨fun r c hr hc => ?_, fun a ha => ?_⟩
    · have h32 : 4 * ((rowBase + r) * 64 + c) < 2 ^ 32 := by
        have h1 : rowBase + r + 1 ≤ rowBase + 64 := by omega
        have := Nat.mul_le_mul_right 64 h1
        omega
      by_cases h48 : c < 48
      · simpa [evalStoreRowBase, h8U0, rowBase, h8X, h8Y, h8P, h8U1] using
          h9W (rowBase + r) c (Or.inl ⟨by omega, by omega, h48⟩) hc h32
      · have hSub : ∃ w : Fin 4, ∃ r' c', r' < 16 ∧ c' < 16 ∧
            rowBase + r = rowBase + 16 * waveGridRow w.val (fa2LayoutO 3) + r' ∧
            c = 16 * waveGridCol w.val (fa2LayoutO 3) + c' := by
          let w : Fin 4 := ⟨r / 16, by omega⟩
          exact ⟨w, r % 16, c - 48, by omega, by omega,
            by rw [(fa2LayoutO_grid 3 w).1]; dsimp [w]; omega,
            by rw [(fa2LayoutO_grid 3 w).2]; omega⟩
        simpa [evalStoreRowBase, h8U0, rowBase, h8X, h8Y, h8P, h8U1] using
          h9W (rowBase + r) c (Or.inr hSub) hc h32
    · refine h9F a fun R C hOr => ?_
      rcases hOr with ⟨hR1, hR2, hC⟩ | ⟨w, r', c', hr', hc', rfl, rfl⟩
      · have hRAdd : 64 * (wgX * kvTiles + wgY) + (R - rowBase) = R := by dsimp only [rowBase]; omega
        simpa [hRAdd] using ha (R - rowBase) C (by omega) (by omega)
      · rw [(fa2LayoutO_grid 3 w).1, (fa2LayoutO_grid 3 w).2]
        have hw := w.isLt
        simpa [Nat.add_assoc] using ha (16 * w.val + r') (48 + c') (by omega) (by omega)

private lemma fa2KvLoopBody_wp {hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat}
    (ctx : Fa2Ctx hbmInit ptrQ ptrK ptrVT wgX wgY kvTiles Qmat Kmat VTmat)
    (scaleLog2e : BitVec 32) (kvIdx : Nat) (hkv : kvIdx < kvTiles)
    (fa : Fa2TileState) (st0 : HWgMatrixState 4)
    (hHbm : st0.hbm = hbmInit) (hX : st0.wgX = wgX) (hY : st0.wgY = wgY)
    (hPK : st0.ptrs 1 = ptrK) (hPV : st0.ptrs 2 = ptrVT)
    (hIter : (st0.loopIters 0).toNat = kvIdx)
    (hU0 : (st0.u32s 0).toNat = 64 * kvTiles) (hU1 : (st0.u32s 1).toNat = 64)
    (hU3 : st0.u32s 3 = scaleLog2e)
    (hQ : Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 st0.lds)
    (hFa : Fa2StateMatches fa st0) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 fa2KvLoopBody st0 fun stF =>
      WgStateMetaEq stF st0 ∧
      Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 stF.lds ∧
      Fa2StateMatches (fa2Step Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles kvIdx fa) stF := by
  dsimp only [fa2KvLoopBody]
  refine HWgMatrixExecWP.seq _ _ (fa2LoadKBlock_wp ctx kvIdx hkv st0 hHbm hX hPK hIter hU0 hU1) ?_
  intro st1 ⟨hM1, hFr1, hLf1, hK1⟩
  have hQ1 : Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 st1.lds :=
    fa2LdsBlockOk_preserve hQ (fun a ha1 ha2 => hLf1 a (by left; omega))
  refine HWgMatrixExecWP.seq _ _
    (fa2LoadVBlock_wp ctx kvIdx hkv st1
      (hM1.hbm.trans hHbm) (hM1.wgX.trans hX) (congrFun hM1.ptrs 2 |>.trans hPV)
      (congrArg BitVec.toNat (congrFun hM1.loopIters 0) |>.trans hIter)
      (congrArg BitVec.toNat (congrFun hM1.u32s 0) |>.trans hU0)
      (congrArg BitVec.toNat (congrFun hM1.u32s 1) |>.trans hU1)) ?_
  intro st2 ⟨hM2, hFr2, hLf2, hV2⟩
  have hQ2 : Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 st2.lds :=
    fa2LdsBlockOk_preserve hQ1 (fun a ha1 ha2 => hLf2 a (by left; omega))
  have hK2 : Fa2LdsBlockOk hbmInit ptrK (4 * (wgX * kvTiles + kvIdx)) 0 64 8192 st2.lds :=
    fa2LdsBlockOk_preserve hK1 (fun a ha1 ha2 => hLf2 a (by left; omega))
  refine HWgMatrixExecWP.seq _ _ (fa2ComputeS_wp ctx kvIdx hkv st2 hQ2 hK2) ?_
  intro st3 ⟨hM3, hL3, hFr3, hSc3⟩
  have hFa3 : Fa2StateMatches fa st3 := by
    refine ⟨⟨fun w l ele hele => ?_, fun w l ele hele => ?_, fun w l ele hele => ?_, fun w l ele hele => ?_⟩,
      fun w l ele hele => ?_, fun w l ele hele => ?_⟩ <;>
    · rw [hFr3 w l _ (by left; simp only [tileRegBase_acc]; omega),
          hFr2 w l _ (by right; simp only [tileRegBase_acc]; omega),
          hFr1 w l _ (by right; simp only [tileRegBase_acc]; omega)]
      first | exact hFa.1.1 w l ele hele | exact hFa.1.2.1 w l ele hele
            | exact hFa.1.2.2.1 w l ele hele | exact hFa.1.2.2.2 w l ele hele
            | exact hFa.2.1 w l ele hele | exact hFa.2.2 w l ele hele
  refine HWgMatrixExecWP.seq _ _
    (fa2OnlineSoftmax_wp
      (fa2Score Qmat Kmat (64 * (wgX * kvTiles + wgY)) (64 * (wgX * kvTiles + kvIdx)))
      scaleLog2e fa st3
      (congrFun hM3.u32s 3 |>.trans (congrFun hM2.u32s 3 |>.trans (congrFun hM1.u32s 3 |>.trans hU3)))
      hFa3 hSc3) ?_
  intro st4 ⟨hM4, hL4, hFr4, hFa4, hP4⟩
  have hV4 : Fa2LdsBlockOk hbmInit ptrVT (4 * wgX) (4 * kvIdx) (64 * kvTiles) 16384 st4.lds := by
    rw [hL4, hL3]; exact hV2
  have hQ4 : Fa2LdsBlockOk hbmInit ptrQ (4 * (wgX * kvTiles + wgY)) 0 64 0 st4.lds := by
    rw [hL4, hL3]; exact hQ2
  refine HWgMatrixExecWP.mono (fa2AccumPV_wp ctx kvIdx hkv _ _ st4 hV4 hP4 hFa4.1) ?_
  intro st5 ⟨hM5, hL5, _, hKeep5, hO5⟩
  exact ⟨hM5.trans (hM4.trans (hM3.trans (hM2.trans hM1))),
    fa2LdsBlockOk_preserve hQ4 (fun a ha1 ha2 => hL5 a (by left; omega)),
    ⟨hO5,
     fun w l ele hele => by rw [hKeep5 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega)]; exact hFa4.2.1 w l ele hele,
     fun w l ele hele => by rw [hKeep5 w l _ (by simp only [tileRegBase_acc]; omega) (by simp only [tileRegBase_acc]; omega)]; exact hFa4.2.2 w l ele hele⟩⟩

-- ===========================================================================
-- 4. End-to-End Schedule-Universal `BvWgExec` Refinement Theorem
-- ===========================================================================

set_option maxHeartbeats 800000 in
/-- **Workgroup-Level `HWgMatrixExecWP` Specification for FlashAttention-2 (`64×64` CTA, 4 Waves)**:
Reusable across both barrier-epoch `BvWgExec` and asynchronous multi-queue `vk.emitted`
`InflightFtRun`. -/
theorem flashAttn2Rdna3_execWP
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat)
    (Qmat Kmat VTmat : Nat → Nat → BitVec 16)
    (hN : (u32s 0).toNat = 64 * (u32s 2).toNat)
    (hD : (u32s 1).toNat = 64)
    (hInitQ : ∀ r j, r < 64 → 2 * j < 64 →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + 2 * j))) =
        packBf16Pair (Qmat (64 * (wgX * (u32s 2).toNat + wgY) + r) (2 * j))
                     (Qmat (64 * (wgX * (u32s 2).toNat + wgY) + r) (2 * j + 1)))
    (hInitK : ∀ kvIdx r j, kvIdx < (u32s 2).toNat → r < 64 → 2 * j < 64 →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((64 * (wgX * (u32s 2).toNat + kvIdx) + r) * 64 + 2 * j))) =
        packBf16Pair (Kmat (64 * (wgX * (u32s 2).toNat + kvIdx) + r) (2 * j))
                     (Kmat (64 * (wgX * (u32s 2).toNat + kvIdx) + r) (2 * j + 1)))
    (hInitVT : ∀ dCol kvIdx j, dCol < 64 → kvIdx < (u32s 2).toNat →
        64 * kvIdx ≤ 2 * j → 2 * j < 64 * kvIdx + 64 →
      hbmInit (ptrs 2 + BitVec.ofNat 64 (2 * ((64 * wgX + dCol) * (64 * (u32s 2).toNat) + 2 * j))) =
        packBf16Pair (VTmat (64 * wgX + dCol) (2 * j))
                     (VTmat (64 * wgX + dCol) (2 * j + 1)))
    (hBoundQ : 2 * ((64 * (wgX * (u32s 2).toNat + wgY) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundK : 2 * ((64 * (wgX * (u32s 2).toNat + (u32s 2).toNat) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundVT : 2 * ((64 * wgX + 64) * (64 * (u32s 2).toNat) + (64 * (u32s 2).toNat + 16)) < 2 ^ 32)
    (hBoundO : 4 * ((64 * (wgX * (u32s 2).toNat + wgY) + 64) * 64 + 64) < 2 ^ 32) :
    HWgMatrixExecWP flashAttn2Rdna3HK 4 flashAttn2Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims flashAttn2Rdna3HK.u32Params u32s flashAttn2Rdna3HK.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 }
      (fun stF =>
        (∀ r c : Nat, r < 64 → c < 64 →
          stF.hbm (ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + c))) =
            fa2FinalOut Qmat Kmat VTmat (u32s 3) wgX wgY (u32s 2).toNat r c) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 64 → c < 64 →
            ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + c)) ≠ a) →
          stF.hbm a = hbmInit a)) := by
  set kvTiles := (u32s 2).toNat
  set scaleLog2e := u32s 3
  have hkvLt : kvTiles < 2 ^ 32 := BitVec.isLt (u32s 2)
  let ctx : Fa2Ctx hbmInit (ptrs 0) (ptrs 1) (ptrs 2) wgX wgY kvTiles Qmat Kmat VTmat :=
    { initQ := hInitQ, initK := hInitK, initVT := hInitVT,
      boundQ := hBoundQ, boundK := hBoundK, boundVT := hBoundVT }
  let Inv (i : Nat) (st : HWgMatrixState 4) : Prop :=
    st.hbm = hbmInit ∧ st.wgX = wgX ∧ st.wgY = wgY ∧ st.ptrs = ptrs ∧ st.u32s = u32s ∧
    st.loopIters 0 = BitVec.ofNat 32 i ∧
    Fa2LdsBlockOk hbmInit (ptrs 0) (4 * (wgX * kvTiles + wgY)) 0 64 0 st.lds ∧
    Fa2StateMatches (fa2Run Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles i) st
  let Q : HWgMatrixState 4 → Prop := fun stF =>
    (∀ r c : Nat, r < 64 → c < 64 →
      stF.hbm (ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * kvTiles + wgY) + r) * 64 + c))) =
        fa2FinalOut Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles r c) ∧
    (∀ a : BitVec 64,
      (∀ r c : Nat, r < 64 → c < 64 →
        ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * kvTiles + wgY) + r) * 64 + c)) ≠ a) →
      stF.hbm a = hbmInit a)
  let initSt : HWgMatrixState 4 :=
    { hbm := hbmInit
      lds := fun _ => 0#32
      wgX := wgX
      wgY := wgY
      ptrs := ptrs
      u32s := u32s
      loopIters := fun _ => 0#32
      loopLims := collectPipelinedLoopLims flashAttn2Rdna3HK.u32Params u32s flashAttn2Rdna3HK.body (fun _ => 0#32)
      vregs := fun _ _ _ => 0#32 }
  have h0H : initSt.hbm = hbmInit := rfl
  have h0X : initSt.wgX = wgX := rfl
  have h0Y : initSt.wgY = wgY := rfl
  have h0P : initSt.ptrs = ptrs := rfl
  have h0P0 : initSt.ptrs 0 = ptrs 0 := rfl
  have h0U : initSt.u32s = u32s := rfl
  have h0U0 : initSt.u32s 0 = u32s 0 := rfl
  have h0U1 : initSt.u32s 1 = u32s 1 := rfl
  have hExecWP : HWgMatrixExecWP flashAttn2Rdna3HK 4 flashAttn2Rdna3HK.body initSt Q := by
    dsimp only [flashAttn2Rdna3HK]
    apply HWgMatrixExecWP.parGrid
    iterate 6 h_wg_mat_step
    rename_i st1 hM1 hL1 hFr1 hZ0 st2 hM2 hL2 hFr2 hZ1 st3 hM3 hL3 hFr3 hZ2 st4 hM4 hL4 hFr4 hZ3
      st5 hM5 hL5 hFr5 hZL st6 hM6 hL6 hFr6 hMI
    refine HWgMatrixExecWP.seq _ _
      (fa2LoadQProlog_wp ctx st6 (by wg_meta) (by wg_meta) (by wg_meta) (by wg_meta)
        (congrArg BitVec.toNat (by wg_meta : st6.u32s 0 = u32s 0) |>.trans hN)
        (congrArg BitVec.toNat (by wg_meta : st6.u32s 1 = u32s 1) |>.trans hD)) ?_
    intro st7 ⟨hM7, hFr7, _, hQ7⟩
    have hFa7 : Fa2StateMatches fa2InitState st7 := by
      refine ⟨⟨fun w l ele hele => ?_, fun w l ele hele => ?_, fun w l ele hele => ?_, fun w l ele hele => ?_⟩,
        fun w l ele hele => ?_, fun w l ele hele => ?_⟩
      · rw [hFr7 w l _ (by right; simp only [tileRegBase_acc]; omega), show st6.vregs w l _ = st1.vregs w l _ by wg_frame]; exact hZ0 w l ele hele
      · rw [hFr7 w l _ (by right; simp only [tileRegBase_acc]; omega), show st6.vregs w l _ = st2.vregs w l _ by wg_frame]; exact hZ1 w l ele hele
      · rw [hFr7 w l _ (by right; simp only [tileRegBase_acc]; omega), show st6.vregs w l _ = st3.vregs w l _ by wg_frame]; exact hZ2 w l ele hele
      · rw [hFr7 w l _ (by right; simp only [tileRegBase_acc]; omega), show st6.vregs w l _ = st4.vregs w l _ by wg_frame]; exact hZ3 w l ele hele
      · rw [hFr7 w l _ (by right; simp only [tileRegBase_acc]; omega)]
        simpa [evalHTileSrc, lowerMapOp, bvEvalValuOp, HMapOp.isUnaryWgMat, fa2InitState] using hMI w l ele hele
      · rw [hFr7 w l _ (by right; simp only [tileRegBase_acc]; omega), show st6.vregs w l _ = st5.vregs w l _ by wg_frame]; exact hZL w l ele hele
    refine wgMat_seq_forLoop Inv kvTiles "kv_loop" 0 (.param "KV_TILES") fa2KvLoopBody fa2Epilogue st7 ?_ hkvLt
      ?_ ?_ ?_ ?_
    · have hU7 : st7.u32s = u32s := by wg_meta
      simp [evalPipelinedLoopLim, findParamIdx?, hU7, BitVec.ofNat_toNat, kvTiles]
    · dsimp only [Inv]
      refine ⟨by wg_meta, by wg_meta, by wg_meta, by wg_meta, by wg_meta,
        by simp [bvSetIdx], hQ7, hFa7⟩
    · intro i _ stI hInv; exact hInv.2.2.2.2.2.1
    · intro i hi stI ⟨hH, hX, hY, hP, hU, hIt, hQI, hFaI⟩
      have hItNat : (stI.loopIters 0).toNat = i := by
        rw [hIt, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
      refine HWgMatrixExecWP.mono
        (fa2KvLoopBody_wp ctx scaleLog2e i hi (fa2Run Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles i) stI
          hH hX hY (congrFun hP 1) (congrFun hP 2) hItNat
          (congrArg BitVec.toNat (congrFun hU 0) |>.trans hN)
          (congrArg BitVec.toNat (congrFun hU 1) |>.trans hD)
          (congrFun hU 3) hQI hFaI) ?_
      intro stN ⟨hMN, hQN, hFaN⟩
      dsimp only [Inv]
      refine ⟨hMN.hbm.trans hH, hMN.wgX.trans hX, hMN.wgY.trans hY, hMN.ptrs.trans hP, hMN.u32s.trans hU, ?_, hQN, ?_⟩
      · simp [bvSetIdx, hMN.loopIters, hIt, BitVec.ofNat_add]
      · dsimp only [Fa2StateMatches, Fa2AccOMatches, Fa2TileRegEq] at hFaN ⊢
        exact hFaN
    · intro stN ⟨hH, hX, hY, hP, hU, hIt, _, hFaN⟩
      refine ⟨hIt, HWgMatrixExecWP.mono (fa2Epilogue_wp (ptrs 3) wgX wgY kvTiles
        (fun row col => fa2FinalOut Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles (row - 64 * (wgX * kvTiles + wgY)) col)
        (fa2Run Qmat Kmat VTmat scaleLog2e wgX wgY kvTiles kvTiles)
        (fun row d _ _ => by rw [Nat.add_sub_cancel_left]; rfl) hBoundO stN hH hX hY
        (congrFun hP 3)
        (congrArg BitVec.toNat (congrFun hU 0) |>.trans hN)
        (congrArg BitVec.toNat (congrFun hU 1) |>.trans hD) hFaN)
        (fun stF ⟨hW, hF⟩ => ⟨fun r c hr hc => by simpa [Nat.add_sub_cancel_left] using hW r c hr hc, hF⟩)⟩
  exact hExecWP

/-- **End-to-End 4-Wave RDNA3 FlashAttention-2 HBM Refinement Theorem**:
Under every wave interleaving of `BvWgExec` over `4 × 32 = 128` lanes, the compiled kernel
`flashAttn2Rdna3Verified` terminates and writes the `64 × 64` output tile `O` matching the exact
FlashAttention-2 specification `fa2FinalOut` across all `kvTiles` KV blocks, and every HBM dword
outside that tile preserves `hbmInit` unchanged. -/
theorem flashAttn2Rdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches flashAttn2Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Qmat Kmat VTmat : Nat → Nat → BitVec 16)
    (hN : (u32s 0).toNat = 64 * (u32s 2).toNat)
    (hD : (u32s 1).toNat = 64)
    (hInitQ : ∀ r j, r < 64 → 2 * j < 64 →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + 2 * j))) =
        packBf16Pair (Qmat (64 * (wgX * (u32s 2).toNat + wgY) + r) (2 * j))
                     (Qmat (64 * (wgX * (u32s 2).toNat + wgY) + r) (2 * j + 1)))
    (hInitK : ∀ kvIdx r j, kvIdx < (u32s 2).toNat → r < 64 → 2 * j < 64 →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((64 * (wgX * (u32s 2).toNat + kvIdx) + r) * 64 + 2 * j))) =
        packBf16Pair (Kmat (64 * (wgX * (u32s 2).toNat + kvIdx) + r) (2 * j))
                     (Kmat (64 * (wgX * (u32s 2).toNat + kvIdx) + r) (2 * j + 1)))
    (hInitVT : ∀ dCol kvIdx j, dCol < 64 → kvIdx < (u32s 2).toNat →
        64 * kvIdx ≤ 2 * j → 2 * j < 64 * kvIdx + 64 →
      hbmInit (ptrs 2 + BitVec.ofNat 64 (2 * ((64 * wgX + dCol) * (64 * (u32s 2).toNat) + 2 * j))) =
        packBf16Pair (VTmat (64 * wgX + dCol) (2 * j))
                     (VTmat (64 * wgX + dCol) (2 * j + 1)))
    (hBoundQ : 2 * ((64 * (wgX * (u32s 2).toNat + wgY) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundK : 2 * ((64 * (wgX * (u32s 2).toNat + (u32s 2).toNat) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundVT : 2 * ((64 * wgX + 64) * (64 * (u32s 2).toNat) + (64 * (u32s 2).toNat + 16)) < 2 ^ 32)
    (hBoundO : 4 * ((64 * (wgX * (u32s 2).toNat + wgY) + 64) * 64 + 64) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec flashAttn2Rdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 flashAttn2Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 64 → c < 64 →
        stF.hbm (ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + c))) =
          fa2FinalOut Qmat Kmat VTmat (u32s 3) wgX wgY (u32s 2).toNat r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 64 → c < 64 →
          ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + c)) ≠ a) →
        stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hWg, _, hHbmEq, _, _, hQ⟩ :=
    lowerHKernel_wgMatrix_refines_bvWgExec_wp flashAttn2Rdna3HK
      flashAttn2Rdna3Verified rfl flashAttn2Rdna3_wf
      ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      (flashAttn2Rdna3_execWP ptrs u32s hbmInit wgX wgY Qmat Kmat VTmat hN hD
        hInitQ hInitK hInitVT hBoundQ hBoundK hBoundVT hBoundO)
  exact ⟨stF, hWg,
    fun r c hr hc => by rw [hHbmEq]; exact hQ.1 r c hr hc,
    fun a ha => by rw [hHbmEq]; exact hQ.2 a ha⟩

end OpLean.High
