/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveMatrixRefinement
public import OpLean.High.BarrierBridge

/-!
# Schedule Equivalence for the Cooperative Matrix Semantics (`OpLean.High.SchedEquiv`)

The functional theorems of the hoisted GEMM kernels (`wgGemm128Ablation1Deep_execWP`,
`wgFastGemm128_epilogue_execWP`) are proved for one fixed statement order. This file transfers
such an `HWgMatrixExecWP` judgment to every *schedule* of the same kernel that differs from the
reference only by reordering independent atomic tile statements.

* `Sched.fp`: the footprint of an atomic statement in the lock-step semantics `HWgMatrixExecWP`
  (VGPR index intervals read / written in every wave and lane, LDS byte intervals read / written,
  HBM read / written as one location). The intervals are those the semantics really touches:
  `tileContract` reads `v[8 + 4 * (id % 40) ..+8]` for both fragment operands (`wmmaTileStep`),
  `loadFromSmem` reads one `512`-byte slice per wave (`evalSmemWaveSel`), `stageToSmem` writes
  `[off, off + 512 * NW)`.
* `Sched.indep`: two atoms commute if neither writes what the other reads or writes.
* `Sched.schedEquiv smems NW ref cand`: decidable. Both statements are flattened along `seq`;
  the candidate list must be obtained from the reference list by repeatedly taking, for the
  next candidate atom, its first occurrence in the remaining reference list, every statement
  before which must be independent of it (Mazurkiewicz-trace equivalence, greedy form);
  non-atomic items (`syncThreads`, loops, `parGrid`, any other statement) must match in place,
  loops and grids recursively (fuel-bounded, `decide +kernel`-friendly).
* `Sched.execWP_of_schedEquiv`: if `schedEquiv` holds and the reference satisfies
  `HWgMatrixExecWP hk NW ref st Q`, the candidate satisfies `HWgMatrixExecWP hk' NW cand st Q`
  for every `hk'` with the same LDS tiles and `u32` parameters.
* `Sched.collectPipelinedLoopLims_of_schedEquiv`: the loop-limit initialisation is unchanged.
* `Sched.execWP_init_of_schedEquivK`: the kernel-level form (initial `StrongIR` state).

Proof: per atom a guard `atomG` (on the control fields only) and a state transformer `atomF`
with `HWgMatrixExecWP s st Q ↔ atomG s st ∧ Q (atomF s st)` (`atom_inv`, `atom_intro`), a frame
lemma (`atom_frame`: nothing outside the write footprint changes) and a read-dependence lemma
(`atom_dep`: written values depend only on the read footprint and the old value at the written
location); `commute_of` derives `Fa ∘ Fb = Fb ∘ Fa` from them; congruence, associativity and
unit lemmas for `seq`, `parGrid`, `forLoop`, `pipelinedLoop`; then induction over the check.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU


variable [OpLean.Lang.HwFp]

namespace Sched

-- ===========================================================================
-- 1. Footprints, Independence, and the Decidable Check
-- ===========================================================================

/-- Footprint of an atomic statement: VGPR index intervals `[lo, hi)` (all waves and lanes), LDS
byte intervals, and HBM as a single location. -/
structure Fp where
  rV : List (Nat × Nat) := []
  wV : List (Nat × Nat) := []
  rL : List (Nat × Nat) := []
  wL : List (Nat × Nat) := []
  rH : Bool := false
  wH : Bool := false

/-- The atomic statements that may be reordered. -/
def isAtom : HStmt → Bool
  | .tileZero .. | .loadMatrixTile .. | .storeMatrixTile .. | .stageToSmem ..
  | .loadFromSmem .. | .tileContract .. => true
  | _ => false

/-- Footprint in the lock-step semantics `HWgMatrixExecWP` (non-atoms: empty, never used). -/
def fp (smems : List SmemTileSpec) (NW : Nat) : HStmt → Fp
  | .tileZero d => { wV := [(tileRegBase d, tileRegBase d + d.dwords)] }
  | .loadMatrixTile dst .. => { wV := [(tileRegBase dst, tileRegBase dst + 4)], rH := true }
  | .storeMatrixTile src .. => { rV := [(tileRegBase src, tileRegBase src + 8)], wH := true }
  | .stageToSmem sid src stg _ =>
      let off := (lookupSmemTile smems sid).stageOffset stg
      { rV := [(tileRegBase src, tileRegBase src + 4)], wL := [(off, off + 512 * NW)] }
  | .loadFromSmem dst sid stg _ sel =>
      let off := (lookupSmemTile smems sid).stageOffset stg
      { wV := [(tileRegBase dst, tileRegBase dst + 8)],
        rL := (List.range NW).map fun w =>
          (off + 512 * evalSmemWaveSel w sel, off + 512 * evalSmemWaveSel w sel + 512) }
  | .tileContract d a b c _ =>
      { rV := [(8 + 4 * (a.id % 40), 8 + 4 * (a.id % 40) + 8),
               (8 + 4 * (b.id % 40), 8 + 4 * (b.id % 40) + 8),
               (tileRegBase c, tileRegBase c + 8)],
        wV := [(tileRegBase d, tileRegBase d + 8)] }
  | _ => {}

/-- Interval overlap. -/
def ov (a b : Nat × Nat) : Bool := decide (a.1 < b.2) && decide (b.1 < a.2)

/-- Some interval of `xs` overlaps some interval of `ys`. -/
def ovL (xs ys : List (Nat × Nat)) : Bool := xs.any fun x => ys.any fun y => ov x y

/-- Two atoms are independent: no write of one meets a read or write of the other. -/
def indep (smems : List SmemTileSpec) (NW : Nat) (s t : HStmt) : Bool :=
  let a := fp smems NW s
  let b := fp smems NW t
  isAtom s && isAtom t &&
  !ovL a.wV (b.rV ++ b.wV) && !ovL a.rV b.wV &&
  !ovL a.wL (b.rL ++ b.wL) && !ovL a.rL b.wL &&
  !(a.wH && (b.rH || b.wH)) && !(a.rH && b.wH)

/-- Flatten a `seq` tree, dropping `skip`. -/
def flat : HStmt → List HStmt
  | .seq a b => flat a ++ flat b
  | .skip => []
  | s => [s]

/-- Right-nested sequence terminated by `skip`. -/
def seqList : List HStmt → HStmt
  | [] => .skip
  | s :: r => .seq s (seqList r)

/-- Remove the first occurrence of `c` from `l`, provided every statement before it is
independent of `c`. -/
def extract (smems : List SmemTileSpec) (NW : Nat) (c : HStmt) : List HStmt → Option (List HStmt)
  | [] => none
  | r :: rs =>
      if r = c then some rs
      else if indep smems NW r c then (extract smems NW c rs).map (r :: ·) else none

/-- Greedy trace-equivalence of a reference list `rs` and a candidate list `cs`; non-atoms are
compared in place by `itemEq`. -/
def listEq (smems : List SmemTileSpec) (NW : Nat) (itemEq : HStmt → HStmt → Bool) :
    List HStmt → List HStmt → Bool
  | rs, [] => rs.isEmpty
  | rs, c :: cs =>
      if isAtom c then
        match extract smems NW c rs with
        | some rest => listEq smems NW itemEq rest cs
        | none => false
      else
        match rs with
        | r :: rs' => itemEq r c && listEq smems NW itemEq rs' cs
        | [] => false

/-- In-place comparison of structural items, recursing into grids and loops with `rec`. -/
def itemEqWith (rec : HStmt → HStmt → Bool) (r c : HStmt) : Bool :=
  match r, c with
  | .parGrid t d w b, .parGrid t2 d2 w2 b2 =>
      decide (t = t2) && decide (d = d2) && decide (w = w2) && rec b b2
  | .forLoop t i n b, .forLoop t2 i2 n2 b2 =>
      decide (t = t2) && decide (i = i2) && decide (n = n2) && rec b b2
  | .pipelinedLoop t i n p a b e, .pipelinedLoop t2 i2 n2 p2 a2 b2 e2 =>
      decide (t = t2) && decide (i = i2) && decide (n = n2) &&
      rec p p2 && rec a a2 && rec b b2 && rec e e2
  | r, c => decide (r = c)

/-- Fuel-bounded schedule equivalence. -/
def schedEqF (smems : List SmemTileSpec) (NW : Nat) : Nat → HStmt → HStmt → Bool
  | 0, _, _ => false
  | fuel + 1, ref, cand =>
      listEq smems NW (itemEqWith (schedEqF smems NW fuel)) (flat ref) (flat cand)

/-- **Schedule equivalence** (decidable): `cand` is `ref` up to reassociation of `seq`, `skip`,
and reordering of independent atomic statements inside every straight-line segment. -/
def schedEquiv (smems : List SmemTileSpec) (NW : Nat) (ref cand : HStmt) : Bool :=
  schedEqF smems NW 8 ref cand

/-- Kernel-level schedule equivalence: same LDS tiles, `u32` parameters and store sites, and
schedule-equivalent bodies. -/
def schedEquivK (NW : Nat) (ref cand : HKernel) : Bool :=
  decide (cand.smemTiles = ref.smemTiles) && decide (cand.u32Params = ref.u32Params) &&
  decide (cand.body.storeSites = ref.body.storeSites) &&
  schedEquiv ref.smemTiles NW ref.body cand.body

-- ===========================================================================
-- 2. Interval Membership
-- ===========================================================================

/-- `r` lies in one of the intervals. -/
def InIv (r : Nat) (xs : List (Nat × Nat)) : Prop := ∃ iv ∈ xs, iv.1 ≤ r ∧ r < iv.2

omit [OpLean.Lang.HwFp] in
theorem inIv_append {r : Nat} {xs ys : List (Nat × Nat)} :
    InIv r (xs ++ ys) ↔ InIv r xs ∨ InIv r ys := by
  constructor
  · rintro ⟨iv, hiv, h1, h2⟩
    rcases List.mem_append.mp hiv with h | h
    · exact Or.inl ⟨iv, h, h1, h2⟩
    · exact Or.inr ⟨iv, h, h1, h2⟩
  · rintro (⟨iv, hiv, h1, h2⟩ | ⟨iv, hiv, h1, h2⟩)
    · exact ⟨iv, List.mem_append_left _ hiv, h1, h2⟩
    · exact ⟨iv, List.mem_append_right _ hiv, h1, h2⟩

omit [OpLean.Lang.HwFp] in
theorem not_inIv_of_ovL {xs ys : List (Nat × Nat)} (h : ovL xs ys = false) {r : Nat}
    (hx : InIv r xs) : ¬ InIv r ys := by
  rintro ⟨y, hy, hy1, hy2⟩
  obtain ⟨x, hx, hx1, hx2⟩ := hx
  have hov : ov x y = true := by
    simp only [ov, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨by omega, by omega⟩
  have : ovL xs ys = true := by
    simp only [ovL, List.any_eq_true]
    exact ⟨x, hx, y, hy, hov⟩
  rw [h] at this
  exact Bool.false_ne_true this

omit [OpLean.Lang.HwFp] in
theorem inIv_single {r lo hi : Nat} : InIv r [(lo, hi)] ↔ lo ≤ r ∧ r < hi := by
  constructor
  · rintro ⟨iv, hiv, h1, h2⟩
    rw [List.mem_singleton] at hiv
    subst hiv
    exact ⟨h1, h2⟩
  · rintro ⟨h1, h2⟩
    exact ⟨(lo, hi), List.mem_singleton_self _, h1, h2⟩

-- ===========================================================================
-- 3. Atomic Semantics: Guard, Transformer, Frame, Read Dependence
-- ===========================================================================

variable {NW : Nat}

/-- The guard of an atomic statement (bounds side conditions; control fields only). -/
def atomG (NW : Nat) : HStmt → HWgMatrixState NW → Prop
  | .loadMatrixTile _ _ ldParamId iterId iterScale iterBias isRowByWgY _ _ _ layout, st =>
      let kTile := iterScale * (st.loopIters iterId).toNat + iterBias
      let ld := (st.u32s ldParamId).toNat
      match layout.rowMode with
      | .byWg =>
          let wg := if isRowByWgY then st.wgY else st.wgX
          ∀ w : Fin NW, 2 * ((16 * (NW * wg + w.val) + 16) * ld + (16 * kTile + 16)) < 2 ^ 32
      | rm =>
          let rowBase := evalMatrixRowBase rm isRowByWgY st.wgX st.wgY
            (st.loopIters iterId).toNat NW st.u32s
          ∀ w : Fin NW, 2 * ((rowBase + 16 * w.val + 16) * ld + (16 * kTile + 16)) < 2 ^ 32
  | .storeMatrixTile _ _ ldParamId _ _ _ layout, st =>
      let ld := (st.u32s ldParamId).toNat
      match layout.rowMode with
      | .byWg =>
          (∀ w : Fin NW, 16 * (NW * st.wgX + waveGridCol w.val layout) + 16 ≤ ld) ∧
          (∀ w : Fin NW,
            4 * ((16 * (NW * st.wgY + waveGridRow w.val layout) + 16) * ld +
                 (16 * (NW * st.wgX + waveGridCol w.val layout) + 16)) < 2 ^ 32)
      | _ =>
          let rowBase := evalStoreRowBase layout st.wgX st.wgY NW st.u32s
          (∀ w : Fin NW, 16 * waveGridCol w.val layout + 16 ≤ ld) ∧
          (∀ w : Fin NW,
            4 * ((rowBase + 16 * waveGridRow w.val layout + 16) * ld +
                 (16 * waveGridCol w.val layout + 16)) < 2 ^ 32)
  | _, _ => True

/-- The state transformer of an atomic statement (identity on non-atoms). -/
def atomF (smems : List SmemTileSpec) (NW : Nat) : HStmt → HWgMatrixState NW → HWgMatrixState NW
  | .tileZero dst, st =>
      { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun _ _ => 0#32) }
  | .loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY _ _ _ layout, st =>
      let kTile := iterScale * (st.loopIters iterId).toNat + iterBias
      let ld := (st.u32s ldParamId).toNat
      match layout.rowMode with
      | .byWg =>
          let wg := if isRowByWgY then st.wgY else st.wgX
          { st with
            vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
              st.hbm (st.ptrs tid + BitVec.ofNat 64
                (matTileByteOff (NW * wg + w.val) kTile ld l + 4 * d))) }
      | rm =>
          let rowBase := evalMatrixRowBase rm isRowByWgY st.wgX st.wgY
            (st.loopIters iterId).toNat NW st.u32s
          { st with
            vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
              st.hbm (st.ptrs tid + BitVec.ofNat 64
                (matTileRowByteOff rowBase w.val kTile ld l + 4 * d))) }
  | .storeMatrixTile srcAcc tid ldParamId _ _ _ layout, st =>
      let ld := (st.u32s ldParamId).toNat
      match layout.rowMode with
      | .byWg =>
          { st with
            hbm := matStoreWgHbm NW st.hbm (st.ptrs tid) st.wgX st.wgY ld layout
              (fun w l ele => st.readTile w srcAcc l ele) }
      | _ =>
          let rowBase := evalStoreRowBase layout st.wgX st.wgY NW st.u32s
          { st with
            hbm := matStoreWgRowHbm NW st.hbm (st.ptrs tid) rowBase 0 ld layout
              (fun w l ele => st.readTile w srcAcc l ele) }
  | .stageToSmem smemId src stageIdx _, st =>
      let spec := lookupSmemTile smems smemId
      { st with
        lds := stageToSmemWgLds NW st.lds (spec.stageOffset stageIdx)
          (fun w l d => st.readTile w src l d) }
  | .loadFromSmem dst smemId stageIdx _ waveSel, st =>
      let spec := lookupSmemTile smems smemId
      let off := spec.stageOffset stageIdx
      { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l d =>
          let sliceOff := 512 * evalSmemWaveSel w.val waveSel
          if d < 4 then st.lds (off + sliceOff + matSmemFragOff 0 l + 4 * d)
          else st.lds (off + sliceOff + matSmemFragOff 1 l + 4 * (d - 4))) }
  | .tileContract accDst srcA srcB accSrc _, st =>
      { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase accDst) 8
          (wmmaTileStep (st.vregs w) srcA srcB accSrc) }
  | _, st => st

/-- Equality of the control fields (never written by an atom). -/
structure CtrlEq (s1 s2 : HWgMatrixState NW) : Prop where
  wgX : s1.wgX = s2.wgX
  wgY : s1.wgY = s2.wgY
  ptrs : s1.ptrs = s2.ptrs
  u32s : s1.u32s = s2.u32s
  loopIters : s1.loopIters = s2.loopIters
  loopLims : s1.loopLims = s2.loopLims

omit [OpLean.Lang.HwFp] in
theorem CtrlEq.symm {s1 s2 : HWgMatrixState NW} (h : CtrlEq s1 s2) : CtrlEq s2 s1 :=
  ⟨h.wgX.symm, h.wgY.symm, h.ptrs.symm, h.u32s.symm, h.loopIters.symm, h.loopLims.symm⟩

omit [OpLean.Lang.HwFp] in
theorem CtrlEq.trans {s1 s2 s3 : HWgMatrixState NW} (h : CtrlEq s1 s2) (h' : CtrlEq s2 s3) :
    CtrlEq s1 s3 :=
  ⟨h.wgX.trans h'.wgX, h.wgY.trans h'.wgY, h.ptrs.trans h'.ptrs, h.u32s.trans h'.u32s,
   h.loopIters.trans h'.loopIters, h.loopLims.trans h'.loopLims⟩

omit [OpLean.Lang.HwFp] in
theorem st_ext {s1 s2 : HWgMatrixState NW} (hh : s1.hbm = s2.hbm) (hl : ∀ x, s1.lds x = s2.lds x)
    (hc : CtrlEq s1 s2) (hv : ∀ w l r, s1.vregs w l r = s2.vregs w l r) : s1 = s2 := by
  rcases s1 with ⟨h1, l1, x1, y1, p1, u1, i1, m1, v1⟩
  rcases s2 with ⟨h2, l2, x2, y2, p2, u2, i2, m2, v2⟩
  obtain ⟨hx, hy, hp, hu, hi, hm⟩ := hc
  simp only at hh hl hv hx hy hp hu hi hm
  have hl' : l1 = l2 := funext hl
  have hv' : v1 = v2 := funext fun w => funext fun l => funext fun r => hv w l r
  subst hh hl' hx hy hp hu hi hm hv'
  rfl

/-- Frame: outside the write footprint nothing changes. -/
abbrev Frame (f : Fp) (st st' : HWgMatrixState NW) : Prop :=
  CtrlEq st' st ∧
  (∀ w l r, ¬ InIv r f.wV → st'.vregs w l r = st.vregs w l r) ∧
  (∀ x, ¬ InIv x f.wL → st'.lds x = st.lds x) ∧
  (f.wH = false → st'.hbm = st.hbm)

/-- Read dependence: at a written location the new value depends only on the read footprint, the
control fields, and the old value at that location. -/
abbrev Dep (f : Fp) (F : HWgMatrixState NW → HWgMatrixState NW) : Prop :=
  ∀ st1 st2 : HWgMatrixState NW, CtrlEq st1 st2 →
    (∀ w l r, InIv r f.rV → st1.vregs w l r = st2.vregs w l r) →
    (∀ x, InIv x f.rL → st1.lds x = st2.lds x) →
    (f.rH = true → st1.hbm = st2.hbm) →
    (∀ w l r, InIv r f.wV → st1.vregs w l r = st2.vregs w l r →
      (F st1).vregs w l r = (F st2).vregs w l r) ∧
    (∀ x, InIv x f.wL → st1.lds x = st2.lds x → (F st1).lds x = (F st2).lds x) ∧
    (st1.hbm = st2.hbm → (F st1).hbm = (F st2).hbm)

omit [OpLean.Lang.HwFp] in
theorem bool_aux1 {a b : Bool} (h : (a && b) = false) (ha : a = true) : b = false := by
  cases a <;> cases b <;> simp_all

omit [OpLean.Lang.HwFp] in
theorem bool_aux2 {a b c : Bool} (h : (a && (b || c)) = false) (hb : b = true) : a = false := by
  cases a <;> cases b <;> cases c <;> simp_all

omit [OpLean.Lang.HwFp] in
theorem bool_aux3 {a b c : Bool} (h : (a && (b || c)) = false) (ha : a = true) : c = false := by
  cases a <;> cases b <;> cases c <;> simp_all

omit [OpLean.Lang.HwFp] in
/-- Two transformers with frame and read-dependence properties and independent footprints
commute. -/
theorem commute_of {fa fb : Fp} {Fa Fb : HWgMatrixState NW → HWgMatrixState NW}
    (hFa : ∀ st, Frame fa st (Fa st)) (hFb : ∀ st, Frame fb st (Fb st))
    (hDa : Dep fa Fa) (hDb : Dep fb Fb)
    (h1 : ovL fa.wV (fb.rV ++ fb.wV) = false) (h2 : ovL fa.rV fb.wV = false)
    (h3 : ovL fa.wL (fb.rL ++ fb.wL) = false) (h4 : ovL fa.rL fb.wL = false)
    (h5 : (fa.wH && (fb.rH || fb.wH)) = false) (h6 : (fa.rH && fb.wH) = false)
    (st : HWgMatrixState NW) : Fa (Fb st) = Fb (Fa st) := by
  obtain ⟨cA, vA, lA, hA⟩ := hFa st
  obtain ⟨cB, vB, lB, hB⟩ := hFb st
  obtain ⟨cAB, vAB, lAB, hAB⟩ := hFa (Fb st)
  obtain ⟨cBA, vBA, lBA, hBA⟩ := hFb (Fa st)
  -- `Fa` applied to `Fb st` and to `st`
  have dA := hDa (Fb st) st cB
    (fun w l r hr => vB w l r (not_inIv_of_ovL h2 hr))
    (fun x hx => lB x (not_inIv_of_ovL h4 hx))
    (fun hr => hB (bool_aux1 h6 hr))
  have dB := hDb (Fa st) st cA
    (fun w l r hr => vA w l r (fun hw => not_inIv_of_ovL h1 hw (inIv_append.mpr (Or.inl hr))))
    (fun x hx => lA x (fun hw => not_inIv_of_ovL h3 hw (inIv_append.mpr (Or.inl hx))))
    (fun hr => hA (bool_aux2 h5 hr))
  apply st_ext
  · -- hbm
    cases hwa : fa.wH
    · cases hwb : fb.wH
      · rw [hAB hwa, hBA hwb, hA hwa, hB hwb]
      · rw [hAB hwa, dB.2.2 (hA hwa)]
    · have hwb : fb.wH = false := bool_aux3 h5 hwa
      rw [hBA hwb, dA.2.2 (hB hwb)]
  · -- lds
    intro x
    by_cases ha : InIv x fa.wL
    · have hb : ¬ InIv x fb.wL := fun hb => not_inIv_of_ovL h3 ha (inIv_append.mpr (Or.inr hb))
      rw [dA.2.1 x ha (lB x hb), lBA x hb]
    · by_cases hb : InIv x fb.wL
      · rw [lAB x ha, dB.2.1 x hb (lA x ha)]
      · rw [lAB x ha, lB x hb, lBA x hb, lA x ha]
  · exact cAB.trans (cB.trans (cBA.trans cA).symm)
  · intro w l r
    by_cases ha : InIv r fa.wV
    · have hb : ¬ InIv r fb.wV := fun hb => not_inIv_of_ovL h1 ha (inIv_append.mpr (Or.inr hb))
      rw [dA.1 w l r ha (vB w l r hb), vBA w l r hb]
    · by_cases hb : InIv r fb.wV
      · rw [vAB w l r ha, dB.1 w l r hb (vA w l r ha)]
      · rw [vAB w l r ha, vB w l r hb, vBA w l r hb, vA w l r ha]

-- ---------------------------------------------------------------------------
-- Helper lemmas on the write primitives
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
theorem hws_out (v : Fin 32 → Nat → BitVec 32) {b n r : Nat} {vals : Fin 32 → Nat → BitVec 32}
    (l : Fin 32) (h : ¬ InIv r [(b, b + n)]) : hWriteSpan v b n vals l r = v l r := by
  rw [inIv_single] at h
  rcases Nat.lt_or_ge r b with h1 | h1
  · exact hWriteSpan_lt v l h1
  · exact hWriteSpan_ge v l (by omega)

omit [OpLean.Lang.HwFp] in
theorem hws_in (v : Fin 32 → Nat → BitVec 32) {b n r : Nat} {vals : Fin 32 → Nat → BitVec 32}
    (l : Fin 32) (h : InIv r [(b, b + n)]) : hWriteSpan v b n vals l r = vals l (r - b) := by
  rw [inIv_single] at h
  have := hWriteSpan_in v (base := b) (count := n) (d := r - b) (vals := vals) l (by omega)
  rwa [show b + (r - b) = r by omega] at this

omit [OpLean.Lang.HwFp] in
theorem foldl_pt {α β γ : Type} (xs : List α) (f g : (γ → β) → α → (γ → β)) (x : γ)
    (h : ∀ a ∈ xs, ∀ m1 m2 : γ → β, m1 x = m2 x → f m1 a x = g m2 a x) :
    ∀ m1 m2 : γ → β, m1 x = m2 x → xs.foldl f m1 x = xs.foldl g m2 x := by
  induction xs with
  | nil => intro m1 m2 hm; exact hm
  | cons a rest ih =>
      intro m1 m2 hm
      simp only [List.foldl_cons]
      exact ih (fun a' ha' => h a' (List.mem_cons_of_mem a ha')) _ _
        (h a (List.mem_cons.mpr (Or.inl rfl)) m1 m2 hm)

omit [OpLean.Lang.HwFp] in
theorem foldl_congr_mem {α β : Type} (xs : List α) (f g : β → α → β)
    (h : ∀ a ∈ xs, ∀ b, f b a = g b a) (init : β) : xs.foldl f init = xs.foldl g init := by
  induction xs generalizing init with
  | nil => rfl
  | cons a rest ih =>
      simp only [List.foldl_cons]
      rw [h a (List.mem_cons.mpr (Or.inl rfl)) init]
      exact ih (fun a' ha' => h a' (List.mem_cons_of_mem a ha')) _

omit [OpLean.Lang.HwFp] in
theorem bvWriteLanesNat_pt {W : Nat} {m1 m2 : Nat → BitVec 32} (addr : Fin W → Nat)
    {v1 v2 : Fin W → BitVec 32} (hv : ∀ l, v1 l = v2 l) {x : Nat} (h : m1 x = m2 x) :
    bvWriteLanesNat m1 addr v1 x = bvWriteLanesNat m2 addr v2 x := by
  have : v1 = v2 := funext hv
  subst this
  unfold bvWriteLanesNat
  cases hf : (List.finRange W).find? (fun l => addr l == x) with
  | none => exact h
  | some l => rfl

omit [OpLean.Lang.HwFp] in
theorem stageToSmemWgLds_pt (NW : Nat) {lds1 lds2 : Nat → BitVec 32} (off : Nat)
    {f1 f2 : Fin NW → Fin 32 → Nat → BitVec 32} (hf : ∀ w l d, d < 4 → f1 w l d = f2 w l d)
    {x : Nat} (hx : lds1 x = lds2 x) :
    stageToSmemWgLds NW lds1 off f1 x = stageToSmemWgLds NW lds2 off f2 x := by
  unfold stageToSmemWgLds
  refine foldl_pt _ _ _ x ?_ _ _ hx
  intro w _ m1 m2 hm
  unfold stageToSmemLds bvWriteLanesNatWidth
  refine foldl_pt _ _ _ x ?_ _ _ hm
  intro d hd n1 n2 hn
  have hd4 : d < 4 := by
    have := List.mem_range.mp hd
    simpa [GWidth.dwords] using this
  exact bvWriteLanesNat_pt _ (fun l => hf w l d hd4) hn

omit [OpLean.Lang.HwFp] in
theorem matStoreWgHbm_congr (NW : Nat) (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (lay : MatrixTileSpec) {f1 f2 : Fin NW → Fin 32 → Nat → BitVec 32}
    (hf : ∀ w l e, e < 8 → f1 w l e = f2 w l e) :
    matStoreWgHbm NW hbm ptr wgX wgY ld lay f1 = matStoreWgHbm NW hbm ptr wgX wgY ld lay f2 := by
  unfold matStoreWgHbm
  apply foldl_congr_mem
  intro e he cur
  have he8 : e < 8 := List.mem_range.mp he
  apply foldl_congr_mem
  intro w _ curW
  congr 1
  funext l
  exact hf w l e he8

omit [OpLean.Lang.HwFp] in
theorem matStoreWgRowHbm_congr (NW : Nat) (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (rowBase colBase ld : Nat) (lay : MatrixTileSpec) {f1 f2 : Fin NW → Fin 32 → Nat → BitVec 32}
    (hf : ∀ w l e, e < 8 → f1 w l e = f2 w l e) :
    matStoreWgRowHbm NW hbm ptr rowBase colBase ld lay f1 =
      matStoreWgRowHbm NW hbm ptr rowBase colBase ld lay f2 := by
  unfold matStoreWgRowHbm
  apply foldl_congr_mem
  intro e he cur
  have he8 : e < 8 := List.mem_range.mp he
  apply foldl_congr_mem
  intro w _ curW
  congr 1
  funext l
  exact hf w l e he8

theorem wmmaTileStep_congr {v1 v2 : Fin 32 → Nat → BitVec 32} {A B C : TileReg} (l : Fin 32)
    {d : Nat}
    (hA : ∀ l' k, k < 8 → v1 l' (8 + 4 * (A.id % 40) + k) = v2 l' (8 + 4 * (A.id % 40) + k))
    (hB : ∀ l' k, k < 8 → v1 l' (8 + 4 * (B.id % 40) + k) = v2 l' (8 + 4 * (B.id % 40) + k))
    (hC : v1 l (tileRegBase C + d) = v2 l (tileRegBase C + d)) :
    wmmaTileStep v1 A B C l d = wmmaTileStep v2 A B C l d := by
  have hx : ∀ (base : Nat), (∀ l' k, k < 8 → v1 l' (base + k) = v2 l' (base + k)) →
      ∀ (ln : Nat) (k : Fin 16), wmmaExtractBf16 v1 ln base k.val = wmmaExtractBf16 v2 ln base k.val := by
    intro base hb ln k
    have hk := k.isLt
    have hk8 : k.val / 2 < 8 := by omega
    unfold wmmaExtractBf16
    by_cases hl : ln < 32
    · rw [dif_pos hl, dif_pos hl, hb _ _ hk8]
    · rw [dif_neg hl, dif_neg hl]
  unfold wmmaTileStep
  simp only
  rw [hC]
  congr 1
  · funext k
    exact hx _ hA _ k
  · funext k
    exact hx _ hB _ k

omit [OpLean.Lang.HwFp] in
theorem fragOff_lt (hb : Nat) (l : Fin 32) : matSmemFragOff hb l + 16 ≤ 512 := by
  have key : ∀ h : Fin 2, ∀ l : Fin 32, matSmemFragOff h.val l + 16 ≤ 512 := by decide
  have := key ⟨hb % 2, Nat.mod_lt _ (by decide)⟩ l
  simpa only [matSmemFragOff, Nat.mod_mod] using this

-- ---------------------------------------------------------------------------
-- Per-atom facts
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
theorem atomG_congr (s : HStmt) {st1 st2 : HWgMatrixState NW} (hc : CtrlEq st1 st2) :
    atomG NW s st1 = atomG NW s st2 := by
  rcases st1 with ⟨h1, l1, x1, y1, p1, u1, i1, m1, v1⟩
  rcases st2 with ⟨h2, l2, x2, y2, p2, u2, i2, m2, v2⟩
  obtain ⟨hx, hy, hp, hu, hi, hm⟩ := hc
  simp only at hx hy hp hu hi hm
  subst hx hy hp hu hi hm
  cases s <;> rfl

theorem atom_frame (smems : List SmemTileSpec) {s : HStmt} (ha : isAtom s = true)
    (st : HWgMatrixState NW) : Frame (fp smems NW s) st (atomF smems NW s st) := by
  cases s <;> simp only [isAtom, Bool.false_eq_true] at ha
  case tileZero dst =>
    refine ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl⟩, ?_, fun _ _ => rfl, fun _ => rfl⟩
    intro w l r hr
    exact hws_out _ l hr
  case loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout =>
    cases hrm : layout.rowMode <;>
    · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
      all_goals first
        | (intro w l r hr; simp only [atomF, hrm]; exact hws_out _ l hr)
        | (intro _ _; simp only [atomF, hrm])
        | (intro _; simp only [atomF, hrm])
        | (simp only [atomF, hrm])
  case storeMatrixTile srcAcc tid ldParamId pe pt width layout =>
    cases hrm : layout.rowMode <;>
    · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
      all_goals first
        | (intro _ _ _ _; simp only [atomF, hrm])
        | (intro _ _; simp only [atomF, hrm])
        | (intro h; simp [fp] at h)
        | (simp only [atomF, hrm])
  case stageToSmem smemId src stageIdx width =>
    refine ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl⟩, fun _ _ _ _ => rfl, ?_, fun _ => rfl⟩
    intro x hx
    simp only [fp] at hx
    rw [inIv_single] at hx
    apply stageToSmemWgLds_outside
    omega
  case loadFromSmem dst smemId stageIdx width waveSel =>
    refine ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl⟩, ?_, fun _ _ => rfl, fun _ => rfl⟩
    intro w l r hr
    exact hws_out _ l hr
  case tileContract accDst srcA srcB accSrc kind =>
    refine ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl⟩, ?_, fun _ _ => rfl, fun _ => rfl⟩
    intro w l r hr
    exact hws_out _ l hr

theorem atom_dep (smems : List SmemTileSpec) {s : HStmt} (ha : isAtom s = true) :
    Dep (NW := NW) (fp smems NW s) (atomF smems NW s) := by
  intro st1 st2 hc hrv hrl hrh
  obtain ⟨hx, hy, hp, hu, hi, hm⟩ := hc
  cases s <;> simp only [isAtom, Bool.false_eq_true] at ha
  case tileZero dst =>
    refine ⟨?_, fun _ _ h => h, fun h => h⟩
    intro w l r hr _
    simp only [fp] at hr
    show hWriteSpan (st1.vregs w) _ _ _ l r = hWriteSpan (st2.vregs w) _ _ _ l r
    rw [hws_in _ l hr, hws_in _ l hr]
  case loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout =>
    have hh : st1.hbm = st2.hbm := hrh rfl
    refine ⟨?_, fun _ _ h => ?_, fun h => ?_⟩
    · intro w l r hr _
      simp only [fp] at hr
      cases hrm : layout.rowMode <;> simp only [atomF, hrm] <;>
        rw [hws_in _ l hr, hws_in _ l hr] <;> simp only [hh, hx, hy, hp, hu, hi]
    · cases hrm : layout.rowMode <;> simp only [atomF, hrm] <;> exact h
    · cases hrm : layout.rowMode <;> simp only [atomF, hrm] <;> exact h
  case storeMatrixTile srcAcc tid ldParamId pe pt width layout =>
    simp only [fp] at hrv
    have hv : ∀ w l e, e < 8 → st1.readTile w srcAcc l e = st2.readTile w srcAcc l e := by
      intro w l e he
      exact hrv w l _ (inIv_single.mpr ⟨by omega, by omega⟩)
    refine ⟨?_, fun _ _ h => ?_, fun h => ?_⟩
    · intro w l r _ hr
      cases hrm : layout.rowMode <;> simp only [atomF, hrm] <;> exact hr
    · cases hrm : layout.rowMode <;> simp only [atomF, hrm] <;> exact h
    · cases hrm : layout.rowMode <;> simp only [atomF, hrm]
      · rw [h, hx, hy, hp, hu]
        exact matStoreWgHbm_congr _ _ _ _ _ _ _ hv
      all_goals
        rw [h, hx, hy, hp, hu]
        exact matStoreWgRowHbm_congr _ _ _ _ _ _ _ hv
  case stageToSmem smemId src stageIdx width =>
    simp only [fp] at hrv
    refine ⟨fun _ _ _ _ h => h, ?_, fun h => h⟩
    intro x _ hx'
    show stageToSmemWgLds NW st1.lds _ _ x = stageToSmemWgLds NW st2.lds _ _ x
    apply stageToSmemWgLds_pt _ _ _ hx'
    intro w l d hd
    exact hrv w l _ (inIv_single.mpr ⟨by omega, by omega⟩)
  case loadFromSmem dst smemId stageIdx width waveSel =>
    simp only [fp] at hrl
    refine ⟨?_, fun _ _ h => h, fun h => h⟩
    intro w l r hr _
    simp only [fp] at hr
    show hWriteSpan (st1.vregs w) _ _ _ l r = hWriteSpan (st2.vregs w) _ _ _ l r
    rw [hws_in _ l hr, hws_in _ l hr]
    rw [inIv_single] at hr
    have hmem : ∀ (hb d : Nat), d < 4 →
        InIv ((lookupSmemTile smems smemId).stageOffset stageIdx +
            512 * evalSmemWaveSel w.val waveSel + matSmemFragOff hb l + 4 * d)
          ((List.range NW).map fun w =>
            ((lookupSmemTile smems smemId).stageOffset stageIdx + 512 * evalSmemWaveSel w waveSel,
             (lookupSmemTile smems smemId).stageOffset stageIdx + 512 * evalSmemWaveSel w waveSel + 512)) := by
      intro hb d hd
      have := fragOff_lt hb l
      refine ⟨((lookupSmemTile smems smemId).stageOffset stageIdx + 512 * evalSmemWaveSel w.val waveSel,
          (lookupSmemTile smems smemId).stageOffset stageIdx + 512 * evalSmemWaveSel w.val waveSel + 512),
        List.mem_map.mpr ⟨w.val, List.mem_range.mpr w.isLt, rfl⟩, ?_, ?_⟩ <;> dsimp only <;> omega
    dsimp only
    by_cases hd : r - tileRegBase dst < 4
    · rw [if_pos hd, if_pos hd]
      exact hrl _ (hmem 0 _ hd)
    · rw [if_neg hd, if_neg hd]
      exact hrl _ (hmem 1 _ (by omega))
  case tileContract accDst srcA srcB accSrc kind =>
    simp only [fp] at hrv
    refine ⟨?_, fun _ _ h => h, fun h => h⟩
    intro w l r hr _
    simp only [fp] at hr
    show hWriteSpan (st1.vregs w) _ _ _ l r = hWriteSpan (st2.vregs w) _ _ _ l r
    rw [hws_in _ l hr, hws_in _ l hr]
    rw [inIv_single] at hr
    apply wmmaTileStep_congr
    · intro l' k hk
      exact hrv w l' _ ⟨_, List.mem_cons.mpr (Or.inl rfl), by dsimp only; omega, by dsimp only; omega⟩
    · intro l' k hk
      exact hrv w l' _ ⟨_, List.mem_cons_of_mem _ (List.mem_cons.mpr (Or.inl rfl)),
        by dsimp only; omega, by dsimp only; omega⟩
    · exact hrv w l _ ⟨_, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons.mpr (Or.inl rfl))),
        by dsimp only; omega, by dsimp only; omega⟩

/-- Independent atoms commute as state transformers. -/
theorem atomF_comm (smems : List SmemTileSpec) {a b : HStmt} (hab : indep smems NW a b = true)
    (st : HWgMatrixState NW) :
    atomF smems NW a (atomF smems NW b st) = atomF smems NW b (atomF smems NW a st) := by
  simp only [indep, Bool.and_eq_true, Bool.not_eq_true'] at hab
  obtain ⟨⟨⟨⟨⟨⟨⟨haA, haB⟩, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := hab
  exact commute_of (atom_frame smems haA) (atom_frame smems haB) (atom_dep smems haA)
    (atom_dep smems haB) h1 h2 h3 h4 h5 h6 st

-- ===========================================================================
-- 4. Inversion and Introduction for `HWgMatrixExecWP`
-- ===========================================================================

section WP

variable {hk : HKernel}

theorem atom_inv {s : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) (ha : isAtom s = true) :
    atomG NW s st ∧ Q (atomF hk.smemTiles NW s st) := by
  induction h with
  | mono _ hPQ ih => exact ⟨(ih ha).1, hPQ _ (ih ha).2⟩
  | tileZero dst st hq => exact ⟨trivial, hq⟩
  | loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout st hq =>
      simp only [atomG, atomF]
      revert hq
      cases layout.rowMode <;> exact fun hq => hq
  | stageToSmem smemId src stageIdx width st hq => exact ⟨trivial, hq⟩
  | loadFromSmem dst smemId stageIdx width waveSel st hq => exact ⟨trivial, hq⟩
  | tileContract accDst srcA srcB accSrc kind st hq => exact ⟨trivial, hq⟩
  | storeMatrixTile srcAcc tid ldParamId pe pt width layout st hq =>
      simp only [atomG, atomF]
      revert hq
      cases layout.rowMode <;> exact fun hq => ⟨⟨hq.1, hq.2.1⟩, hq.2.2⟩
  | _ => simp [isAtom] at ha

theorem atom_intro {s : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (ha : isAtom s = true) (hg : atomG NW s st) (hq : Q (atomF hk.smemTiles NW s st)) :
    HWgMatrixExecWP hk NW s st Q := by
  cases s <;> simp only [isAtom, Bool.false_eq_true] at ha
  case tileZero dst => exact .tileZero dst st hq
  case loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout =>
    apply HWgMatrixExecWP.loadMatrixTile
    simp only [atomG, atomF] at hg hq
    revert hg hq
    cases layout.rowMode <;> exact fun hg hq => ⟨hg, hq⟩
  case storeMatrixTile srcAcc tid ldParamId pe pt width layout =>
    apply HWgMatrixExecWP.storeMatrixTile
    simp only [atomG, atomF] at hg hq
    revert hg hq
    cases layout.rowMode <;> exact fun hg hq => ⟨hg.1, hg.2, hq⟩
  case stageToSmem smemId src stageIdx width => exact .stageToSmem smemId src stageIdx width st hq
  case loadFromSmem dst smemId stageIdx width waveSel =>
    exact .loadFromSmem dst smemId stageIdx width waveSel st hq
  case tileContract accDst srcA srcB accSrc kind =>
    exact .tileContract accDst srcA srcB accSrc kind st hq

theorem skip_inv' {s : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) : s = .skip → Q st := by
  induction h with
  | skip st hq => intro _; exact hq
  | mono _ hPQ ih => intro hs; exact hPQ _ (ih hs)
  | _ => intro hs; cases hs

theorem skip_inv {s : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) (hs : s = .skip) : Q st := skip_inv' h hs

theorem seq_inv' {s a b : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) : s = .seq a b →
    ∃ P, HWgMatrixExecWP hk NW a st P ∧ ∀ st₁, P st₁ → HWgMatrixExecWP hk NW b st₁ Q := by
  induction h with
  | mono _ hPQ ih =>
      intro hs
      obtain ⟨P, h1, h2⟩ := ih hs
      exact ⟨P, h1, fun s1 hp => .mono (h2 s1 hp) hPQ⟩
  | seq P Q' h1 h2 _ _ =>
      intro hs
      cases hs
      exact ⟨P, h1, h2⟩
  | _ => intro hs; cases hs

theorem seq_inv {s a b : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) (hs : s = .seq a b) :
    ∃ P, HWgMatrixExecWP hk NW a st P ∧ ∀ st₁, P st₁ → HWgMatrixExecWP hk NW b st₁ Q :=
  seq_inv' h hs

/-- WP refinement plus equality of the loop-limit initialisation. -/
def SR (hk : HKernel) (NW : Nat) (s t : HStmt) : Prop :=
  (∀ (st : HWgMatrixState NW) (Q : HWgMatrixState NW → Prop),
    HWgMatrixExecWP hk NW s st Q → HWgMatrixExecWP hk NW t st Q) ∧
  (∀ us u32s lims, collectPipelinedLoopLims us u32s t lims = collectPipelinedLoopLims us u32s s lims)

theorem SR.refl (s : HStmt) : SR hk NW s s := ⟨fun _ _ h => h, fun _ _ _ => rfl⟩

theorem SR.trans {s t u : HStmt} (h1 : SR hk NW s t) (h2 : SR hk NW t u) : SR hk NW s u :=
  ⟨fun st Q h => h2.1 st Q (h1.1 st Q h), fun us u32s lims => (h2.2 us u32s lims).trans (h1.2 us u32s lims)⟩

theorem SR.seq {a a' b b' : HStmt} (ha : SR hk NW a a') (hb : SR hk NW b b') :
    SR hk NW (.seq a b) (.seq a' b') := by
  refine ⟨fun st Q h => ?_, fun us u32s lims => ?_⟩
  · obtain ⟨P, h1, h2⟩ := seq_inv h rfl
    exact .seq P Q (ha.1 _ _ h1) (fun s1 hp => hb.1 _ _ (h2 s1 hp))
  · simp only [collectPipelinedLoopLims]
    rw [ha.2, hb.2]

theorem SR.skip_seq (x : HStmt) : SR hk NW (.seq .skip x) x := by
  refine ⟨fun st Q h => ?_, fun _ _ _ => rfl⟩
  obtain ⟨P, h1, h2⟩ := seq_inv h rfl
  exact h2 st (skip_inv h1 rfl)

theorem SR.seq_skip (x : HStmt) : SR hk NW (.seq x .skip) x := by
  refine ⟨fun st Q h => ?_, fun _ _ _ => rfl⟩
  obtain ⟨P, h1, h2⟩ := seq_inv h rfl
  exact .mono h1 (fun s1 hp => skip_inv (h2 s1 hp) rfl)

theorem SR.to_seq_skip (x : HStmt) : SR hk NW x (.seq x .skip) :=
  ⟨fun st Q h => .seq Q Q h (fun s1 hq => .skip s1 hq), fun _ _ _ => rfl⟩

theorem SR.to_skip_seq (x : HStmt) : SR hk NW x (.seq .skip x) :=
  ⟨fun st Q h => .seq (fun s => s = st) Q (.skip st rfl) (fun s1 hs => hs ▸ h),
   fun _ _ _ => rfl⟩

theorem SR.assoc_l (a b c : HStmt) : SR hk NW (.seq (.seq a b) c) (.seq a (.seq b c)) := by
  refine ⟨fun st Q h => ?_, fun _ _ _ => rfl⟩
  obtain ⟨P, h1, h2⟩ := seq_inv h rfl
  obtain ⟨P', h3, h4⟩ := seq_inv h1 rfl
  exact .seq P' Q h3 (fun s2 hp' => .seq P Q (h4 s2 hp') h2)

theorem SR.assoc_r (a b c : HStmt) : SR hk NW (.seq a (.seq b c)) (.seq (.seq a b) c) := by
  refine ⟨fun st Q h => ?_, fun _ _ _ => rfl⟩
  obtain ⟨P, h1, h2⟩ := seq_inv h rfl
  refine .seq (fun s2 => HWgMatrixExecWP hk NW c s2 Q) Q (.seq P _ h1 (fun s1 hp => ?_))
    (fun s2 h => h)
  obtain ⟨P1, h3, h4⟩ := seq_inv (h2 s1 hp) rfl
  exact .mono h3 h4

omit [OpLean.Lang.HwFp] in
theorem collect_atom {s : HStmt} (ha : isAtom s = true) (us : List String) (u32s lims) :
    collectPipelinedLoopLims us u32s s lims = lims := by
  cases s <;> simp only [isAtom, Bool.false_eq_true] at ha <;> rfl

/-- Independent atoms commute in front of any continuation. -/
theorem SR.comm {a b c : HStmt} (hab : indep hk.smemTiles NW a b = true) :
    SR hk NW (.seq a (.seq b c)) (.seq b (.seq a c)) := by
  have hab' := hab
  simp only [indep, Bool.and_eq_true] at hab'
  have haA : isAtom a = true := hab'.1.1.1.1.1.1.1
  have haB : isAtom b = true := hab'.1.1.1.1.1.1.2
  refine ⟨fun st Q h => ?_, fun us u32s lims => ?_⟩
  · obtain ⟨P, h1, h2⟩ := seq_inv h rfl
    obtain ⟨ga, pa⟩ := atom_inv h1 haA
    obtain ⟨P', h3, h4⟩ := seq_inv (h2 _ pa) rfl
    obtain ⟨gb, pb⟩ := atom_inv h3 haB
    have hc := h4 _ pb
    have gb' : atomG NW b st := by
      rw [atomG_congr b (atom_frame hk.smemTiles haA st).1.symm]; exact gb
    have ga' : atomG NW a (atomF hk.smemTiles NW b st) := by
      rw [atomG_congr a (atom_frame hk.smemTiles haB st).1]; exact ga
    refine .seq (fun s => s = atomF hk.smemTiles NW b st) Q (atom_intro haB gb' rfl) ?_
    rintro _ rfl
    refine .seq (fun s => s = atomF hk.smemTiles NW a (atomF hk.smemTiles NW b st)) Q
      (atom_intro haA ga' rfl) ?_
    rintro _ rfl
    rw [atomF_comm hk.smemTiles hab st]
    exact hc
  · simp only [collectPipelinedLoopLims, collect_atom haA, collect_atom haB]

theorem wp_parGrid_congr {t : String} {d : List GDimExpr} {w : Nat} {b b' : HStmt}
    (hb : ∀ st Q, HWgMatrixExecWP hk NW b st Q → HWgMatrixExecWP hk NW b' st Q)
    {s : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) :
    s = .parGrid t d w b → HWgMatrixExecWP hk NW (.parGrid t d w b') st Q := by
  induction h with
  | mono _ hPQ ih => intro hs; exact .mono (ih hs) hPQ
  | parGrid h1 _ => intro hs; cases hs; exact .parGrid (hb _ _ h1)
  | _ => intro hs; cases hs

theorem wp_forLoop_congr {t : String} {i : Nat} {n : GDimExpr} {b b' : HStmt}
    (hb : ∀ st Q, HWgMatrixExecWP hk NW b st Q → HWgMatrixExecWP hk NW b' st Q)
    {s : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) :
    s = .forLoop t i n b → HWgMatrixExecWP hk NW (.forLoop t i n b') st Q := by
  induction h with
  | mono _ hPQ ih => intro hs; exact .mono (ih hs) hPQ
  | forLoop Inv m a1 a2 a3 a4 a5 a6 _ =>
      intro hs; cases hs
      exact .forLoop Inv m a1 a2 a3 a4 (fun j hj sI hI => hb _ _ (a5 j hj sI hI)) a6
  | _ => intro hs; cases hs

theorem wp_pipelinedLoop_congr {t : String} {i : Nat} {n : GDimExpr}
    {p p' s0 s0' s1 s1' e e' : HStmt}
    (hp : ∀ st Q, HWgMatrixExecWP hk NW p st Q → HWgMatrixExecWP hk NW p' st Q)
    (h0 : ∀ st Q, HWgMatrixExecWP hk NW s0 st Q → HWgMatrixExecWP hk NW s0' st Q)
    (h1 : ∀ st Q, HWgMatrixExecWP hk NW s1 st Q → HWgMatrixExecWP hk NW s1' st Q)
    (he : ∀ st Q, HWgMatrixExecWP hk NW e st Q → HWgMatrixExecWP hk NW e' st Q)
    {s : HStmt} {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW s st Q) :
    s = .pipelinedLoop t i n p s0 s1 e →
      HWgMatrixExecWP hk NW (.pipelinedLoop t i n p' s0' s1' e') st Q := by
  induction h with
  | mono _ hPQ ih => intro hs; exact .mono (ih hs) hPQ
  | pipelinedLoop Inv Mid m a1 a2 a3 a4 a5 a6 a7 a8 a9 _ _ _ _ =>
      intro hs; cases hs
      exact .pipelinedLoop Inv Mid m a1 a2 a3 (hp _ _ a4) a5
        (fun j hj sI hI => h0 _ _ (a6 j hj sI hI)) (fun j hj sM hM => h1 _ _ (a7 j hj sM hM))
        a8 (fun sN hN => he _ _ (a9 sN hN))
  | _ => intro hs; cases hs

theorem SR.parGrid {t : String} {d : List GDimExpr} {w : Nat} {b b' : HStmt} (hb : SR hk NW b b') :
    SR hk NW (.parGrid t d w b) (.parGrid t d w b') :=
  ⟨fun _ _ h => wp_parGrid_congr hb.1 h rfl,
   fun us u32s lims => by simp only [collectPipelinedLoopLims]; exact hb.2 _ _ _⟩

theorem SR.forLoop {t : String} {i : Nat} {n : GDimExpr} {b b' : HStmt} (hb : SR hk NW b b') :
    SR hk NW (.forLoop t i n b) (.forLoop t i n b') :=
  ⟨fun _ _ h => wp_forLoop_congr hb.1 h rfl,
   fun us u32s lims => by simp only [collectPipelinedLoopLims]; exact hb.2 _ _ _⟩

theorem SR.pipelinedLoop {t : String} {i : Nat} {n : GDimExpr} {p p' s0 s0' s1 s1' e e' : HStmt}
    (hp : SR hk NW p p') (h0 : SR hk NW s0 s0') (h1 : SR hk NW s1 s1') (he : SR hk NW e e') :
    SR hk NW (.pipelinedLoop t i n p s0 s1 e) (.pipelinedLoop t i n p' s0' s1' e') :=
  ⟨fun _ _ h => wp_pipelinedLoop_congr hp.1 h0.1 h1.1 he.1 h rfl, fun _ _ _ => rfl⟩

-- ===========================================================================
-- 5. Soundness of the Check
-- ===========================================================================

theorem SR.seqList_append (l1 l2 : List HStmt) :
    SR hk NW (seqList (l1 ++ l2)) (.seq (seqList l1) (seqList l2)) ∧
    SR hk NW (.seq (seqList l1) (seqList l2)) (seqList (l1 ++ l2)) := by
  induction l1 with
  | nil => exact ⟨SR.to_skip_seq _, SR.skip_seq _⟩
  | cons x r ih =>
      exact ⟨(SR.seq (SR.refl x) ih.1).trans (SR.assoc_r _ _ _),
        (SR.assoc_l _ _ _).trans (SR.seq (SR.refl x) ih.2)⟩

theorem SR.flat (s : HStmt) :
    SR hk NW s (seqList (flat s)) ∧ SR hk NW (seqList (flat s)) s := by
  induction s with
  | seq a b iha ihb =>
      exact ⟨(SR.seq iha.1 ihb.1).trans (SR.seqList_append _ _).2,
        (SR.seqList_append _ _).1.trans (SR.seq iha.2 ihb.2)⟩
  | skip => exact ⟨SR.refl _, SR.refl _⟩
  | _ => exact ⟨SR.to_seq_skip _, SR.seq_skip _⟩

omit [OpLean.Lang.HwFp] in
theorem extract_spec {c : HStmt} {l rest : List HStmt}
    (h : extract hk.smemTiles NW c l = some rest) :
    ∃ pre suf, l = pre ++ c :: suf ∧ rest = pre ++ suf ∧
      ∀ p ∈ pre, indep hk.smemTiles NW p c = true := by
  induction l generalizing rest with
  | nil => simp [extract] at h
  | cons r rs ih =>
      simp only [extract] at h
      by_cases hrc : r = c
      · rw [if_pos hrc] at h
        cases h
        exact ⟨[], rs, by rw [hrc]; rfl, rfl, by simp⟩
      · rw [if_neg hrc] at h
        by_cases hi : indep hk.smemTiles NW r c = true
        · rw [if_pos hi] at h
          cases he : extract hk.smemTiles NW c rs with
          | none => rw [he] at h; simp at h
          | some rest' =>
              rw [he] at h
              simp only [Option.map_some, Option.some.injEq] at h
              obtain ⟨pre, suf, h1, h2, h3⟩ := ih he
              refine ⟨r :: pre, suf, by rw [h1]; rfl, by rw [← h, h2]; rfl, ?_⟩
              intro p hp
              rcases List.mem_cons.mp hp with rfl | hp
              · exact hi
              · exact h3 p hp
        · rw [if_neg hi] at h
          simp at h

theorem SR.move {c : HStmt} {pre suf : List HStmt}
    (hpre : ∀ p ∈ pre, indep hk.smemTiles NW p c = true) :
    SR hk NW (seqList (pre ++ c :: suf)) (seqList (c :: (pre ++ suf))) := by
  induction pre with
  | nil => exact SR.refl _
  | cons p pre ih =>
      have ih' := ih (fun q hq => hpre q (List.mem_cons_of_mem p hq))
      exact (SR.seq (SR.refl p) ih').trans (SR.comm (hpre p (List.mem_cons.mpr (Or.inl rfl))))

theorem listEq_sound {itemEq : HStmt → HStmt → Bool}
    (hItem : ∀ r c, itemEq r c = true → SR hk NW r c) :
    ∀ (cs rs : List HStmt), listEq hk.smemTiles NW itemEq rs cs = true →
      SR hk NW (seqList rs) (seqList cs) := by
  intro cs
  induction cs with
  | nil =>
      intro rs h
      simp only [listEq, List.isEmpty_iff] at h
      subst h
      exact SR.refl _
  | cons c cs ih =>
      intro rs h
      simp only [listEq] at h
      by_cases hc : isAtom c = true
      · rw [if_pos hc] at h
        cases hex : extract hk.smemTiles NW c rs with
        | none => simp [hex] at h
        | some rest =>
            simp only [hex] at h
            obtain ⟨pre, suf, h1, h2, h3⟩ := extract_spec hex
            subst h1 h2
            exact (SR.move h3).trans (SR.seq (SR.refl c) (ih _ h))
      · rw [if_neg hc] at h
        cases rs with
        | nil => simp at h
        | cons r rs' =>
            simp only [Bool.and_eq_true] at h
            exact SR.seq (hItem r c h.1) (ih rs' h.2)

theorem itemEqWith_sound {rec : HStmt → HStmt → Bool}
    (hrec : ∀ a b, rec a b = true → SR hk NW a b) (r c : HStmt) (h : itemEqWith rec r c = true) :
    SR hk NW r c := by
  unfold itemEqWith at h
  split at h
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, hb⟩ := h
    exact SR.parGrid (hrec _ _ hb)
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, hb⟩ := h
    exact SR.forLoop (hrec _ _ hb)
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hp⟩, ha⟩, hb⟩, he⟩ := h
    exact SR.pipelinedLoop (hrec _ _ hp) (hrec _ _ ha) (hrec _ _ hb) (hrec _ _ he)
  · simp only [decide_eq_true_eq] at h
    subst h
    exact SR.refl _

theorem schedEqF_sound : ∀ (fuel : Nat) (ref cand : HStmt),
    schedEqF hk.smemTiles NW fuel ref cand = true → SR hk NW ref cand
  | 0, _, _, h => by simp [schedEqF] at h
  | fuel + 1, ref, cand, h => by
      simp only [schedEqF] at h
      have hl := listEq_sound (itemEqWith_sound (schedEqF_sound fuel)) _ _ h
      exact (SR.flat ref).1.trans (hl.trans (SR.flat cand).2)

end WP

/-- `HWgMatrixExecWP` depends on the kernel only through its LDS tiles and `u32` parameters. -/
theorem execWP_congr_hk {hk hk' : HKernel} (hS : hk'.smemTiles = hk.smemTiles)
    (hU : hk'.u32Params = hk.u32Params) {s : HStmt} {st : HWgMatrixState NW}
    {Q : HWgMatrixState NW → Prop} (h : HWgMatrixExecWP hk NW s st Q) :
    HWgMatrixExecWP hk' NW s st Q := by
  induction h with
  | skip st hq => exact .skip st hq
  | syncThreads st hq => exact .syncThreads st hq
  | mono _ hPQ ih => exact .mono ih hPQ
  | seq P Q _ _ ih1 ih2 => exact .seq P Q ih1 ih2
  | parGrid _ ih => exact .parGrid ih
  | tileZero dst st hq => exact .tileZero dst st hq
  | loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout st hq =>
      exact .loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width
        layout st hq
  | stageToSmem smemId src stageIdx width st hq =>
      exact .stageToSmem smemId src stageIdx width st (by rw [hS]; exact hq)
  | loadFromSmem dst smemId stageIdx width waveSel st hq =>
      exact .loadFromSmem dst smemId stageIdx width waveSel st (by rw [hS]; exact hq)
  | tileMapElem dst op src0 src1 f st hq => exact .tileMapElem dst op src0 src1 f st hq
  | tileRowReduce16 dst op f st hq => exact .tileRowReduce16 dst op f st hq
  | tilePackBf16ToSmem smemId src stageIdx st hq =>
      exact .tilePackBf16ToSmem smemId src stageIdx st (by rw [hS]; exact hq)
  | tileContract a b c d k st hq => exact .tileContract a b c d k st hq
  | storeMatrixTile srcAcc tid ldParamId pe pt width layout st hq =>
      exact .storeMatrixTile srcAcc tid ldParamId pe pt width layout st hq
  | forLoop Inv n h1 h2 h3 h4 _ h6 ih =>
      exact .forLoop Inv n (by rw [hU]; exact h1) h2 h3 h4 ih h6
  | pipelinedLoop Inv Mid n h1 h2 h3 _ h5 _ _ h8 _ ihP ih0 ih1 ihE =>
      exact .pipelinedLoop Inv Mid n h1 h2 h3 ihP h5 ih0 ih1 h8 ihE

-- ===========================================================================
-- 6. The Transfer Theorems
-- ===========================================================================

/-- **Schedule-equivalence transfer.** If `cand` is schedule-equivalent to `ref` (decidable) and
`ref` satisfies the functional judgment, so does `cand`, for any kernel record with the same LDS
tiles and `u32` parameters. -/
theorem execWP_of_schedEquiv {hk hk' : HKernel} {ref cand : HStmt}
    (hS : hk'.smemTiles = hk.smemTiles) (hU : hk'.u32Params = hk.u32Params)
    (hEq : schedEquiv hk.smemTiles NW ref cand = true)
    {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP hk NW ref st Q) : HWgMatrixExecWP hk' NW cand st Q :=
  execWP_congr_hk hS hU ((schedEqF_sound (hk := hk) 8 ref cand hEq).1 st Q h)

/-- Schedule equivalence preserves the loop-limit initialisation. -/
theorem collectPipelinedLoopLims_of_schedEquiv {smems : List SmemTileSpec} {ref cand : HStmt}
    (hEq : schedEquiv smems NW ref cand = true) (us : List String) (u32s lims) :
    collectPipelinedLoopLims us u32s cand lims = collectPipelinedLoopLims us u32s ref lims :=
  (schedEqF_sound (hk := { (default : HKernel) with smemTiles := smems }) (NW := NW) 8 ref cand
    hEq).2 us u32s lims

/-- **Kernel-level transfer**: from the reference kernel's `StrongIR` judgment on its initial
state to the candidate kernel's, for `schedEquivK`. -/
theorem execWP_init_of_schedEquivK {ref cand : HKernel} (hK : schedEquivK NW ref cand = true)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) {Q : HWgMatrixState NW → Prop}
    (h : HWgMatrixExecWP ref NW ref.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims ref.u32Params u32s ref.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 } Q) :
    HWgMatrixExecWP cand NW cand.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, wgY := wgY, ptrs := ptrs, u32s := u32s,
        loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims cand.u32Params u32s cand.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 } Q := by
  simp only [schedEquivK, Bool.and_eq_true, decide_eq_true_eq] at hK
  obtain ⟨⟨⟨hS, hU⟩, _⟩, hE⟩ := hK
  rw [collectPipelinedLoopLims_of_schedEquiv hE, hU]
  exact execWP_of_schedEquiv hS hU hE h

omit [OpLean.Lang.HwFp] in
theorem storeSites_of_schedEquivK {ref cand : HKernel} (hK : schedEquivK NW ref cand = true) :
    cand.body.storeSites = ref.body.storeSites := by
  simp only [schedEquivK, Bool.and_eq_true, decide_eq_true_eq] at hK
  exact hK.1.2

end Sched

end OpLean.High
