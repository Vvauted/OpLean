/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import OpLean.Lang.SymbolicExec.Init
public import OpLean.Lang.SymbolicExec.Frame
public import OpLean.Lang.SymbolicExec.Word
public import OpLean.Lang.BitVecMachineSem

/-!
# Zero-Mathlib Symbolic Execution & Frame Engine for `BvWaveState` (`SymbolicExec.BitVec`)

Companion to `OpLean.Lang.SymbolicExec.Core` operating over exact `BitVec 32/64` AMDGPU
machine states (`BvWaveState W`), IEEE-754 BF16/FP32 operations, and RDNA3 Wave32
`v_wmma_f32_16x16x16_bf16` tensor cores.

Architecture:
* All 8 state-update combinators (`BvWaveState.upd*`) are marked `@[irreducible]` right after their
  field-reader lemmas so Lean's kernel / `isDefEq` never unfolds deep record spines.
* Iterative `while true` downward `simproc ↓ [roof_simps]` readers peel arbitrarily deep state
  chains in O(1) Lean recursion frames using `bvChainEq`.
* `stopBvStateStep` guards prevent `simp` from descending into unprojected `upd*` / initial states.
-/

@[expose] public section

namespace OpLean.Lang

-- ---------------------------------------------------------------------------
-- Opaque `BvWaveState` Combinators (`@[irreducible]` after reader lemmas)
-- ---------------------------------------------------------------------------

def BvWaveState.updSgpr {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    BvWaveState W :=
  { st with sgprs := bvSetIdx st.sgprs dst v }

def BvWaveState.updSgprRange {W : Nat} (st : BvWaveState W) (sdst count baseAddr : Nat) :
    BvWaveState W :=
  (List.range count).foldl
    (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (st.kernarg (baseAddr + 4 * d)) })
    st

def BvWaveState.updVgpr {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) :
    BvWaveState W :=
  { st with vgprs := bvSetLaneReg st.vgprs reg val }

def BvWaveState.updVgprRange {W : Nat} (st : BvWaveState W) (vbase count : Nat)
    (vals : Fin W → Nat → BitVec 32) : BvWaveState W :=
  (List.range count).foldl
    (fun cur d => { cur with vgprs := bvSetLaneReg cur.vgprs (vbase + d) (fun l => vals l d) })
    st

def BvWaveState.updWmma {W : Nat} [HwFp] (st : BvWaveState W) (vdst srcA srcB accSrc : GRegSpan) :
    BvWaveState W :=
  execWmma16x16x16Bf16 st vdst srcA srcB accSrc

def BvWaveState.updHbm {W : Nat} (st : BvWaveState W) (nextHbm : BitVec 64 → BitVec 32) :
    BvWaveState W :=
  { st with hbm := nextHbm }

def BvWaveState.updLds {W : Nat} (st : BvWaveState W) (nextLds : Nat → BitVec 32) :
    BvWaveState W :=
  { st with lds := nextLds }

def BvWaveState.updScc {W : Nat} (st : BvWaveState W) (b : Bool) : BvWaveState W :=
  { st with scc := b }

-- Same-field and cross-field reader theorems (proved BEFORE sealing @[irreducible]):

theorem updSgpr_sgprs_same {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    (st.updSgpr dst v).sgprs dst = v := by simp [BvWaveState.updSgpr, bvSetIdx_same]

theorem updSgpr_sgprs_ne {W : Nat} (st : BvWaveState W) {dst r : Nat} (v : BitVec 32)
    (hne : r ≠ dst) : (st.updSgpr dst v).sgprs r = st.sgprs r := by
  simp [BvWaveState.updSgpr, bvSetIdx_of_ne _ v hne]

theorem updSgpr_vgprs {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32)
    (l : Fin W) (r : Nat) : (st.updSgpr dst v).vgprs l r = st.vgprs l r := rfl

theorem updSgpr_agprs {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32)
    (l : Fin W) (r : Nat) : (st.updSgpr dst v).agprs l r = st.agprs l r := rfl

theorem updSgpr_hbm {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) (a : BitVec 64) :
    (st.updSgpr dst v).hbm a = st.hbm a := rfl

theorem updSgpr_lds {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) (a : Nat) :
    (st.updSgpr dst v).lds a = st.lds a := rfl

theorem updSgpr_kernarg {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) (a : Nat) :
    (st.updSgpr dst v).kernarg a = st.kernarg a := rfl

theorem updSgpr_scc {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    (st.updSgpr dst v).scc = st.scc := rfl

theorem updSgprRange_sgprs_foldl_eq {W : Nat} (st : BvWaveState W) (sdst baseAddr r : Nat) :
    ∀ (cnt : Nat),
      ((List.range cnt).foldl
        (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (st.kernarg (baseAddr + 4 * d)) }) st).sgprs r =
        if _h : sdst ≤ r ∧ r < sdst + cnt then st.kernarg (baseAddr + 4 * (r - sdst))
        else st.sgprs r := by
  intro cnt
  induction cnt with
  | zero =>
      simp only [List.range_zero, List.foldl_nil]
      split
      · omega
      · rfl
  | succ k ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      dsimp only
      by_cases hlast : r = sdst + k
      · subst hlast
        have htrue : sdst ≤ sdst + k ∧ sdst + k < sdst + (k + 1) := by omega
        simp [bvSetIdx_same, htrue, show sdst + k - sdst = k by omega]
      · rw [bvSetIdx_of_ne _ _ hlast, ih]
        by_cases hprev : sdst ≤ r ∧ r < sdst + k
        · have hcur : sdst ≤ r ∧ r < sdst + (k + 1) := by omega
          simp [hprev, hcur]
        · have hcur : ¬(sdst ≤ r ∧ r < sdst + (k + 1)) := by omega
          simp [hprev, hcur]

theorem updSgprRange_sgprs_in {W : Nat} (st : BvWaveState W) {sdst cnt baseAddr r : Nat}
    (hlo : sdst ≤ r) (hhi : r < sdst + cnt) :
    (st.updSgprRange sdst cnt baseAddr).sgprs r = st.kernarg (baseAddr + 4 * (r - sdst)) := by
  unfold BvWaveState.updSgprRange
  rw [updSgprRange_sgprs_foldl_eq]
  have hin : sdst ≤ r ∧ r < sdst + cnt := ⟨hlo, hhi⟩
  simp [hin]

theorem updSgprRange_sgprs_out {W : Nat} (st : BvWaveState W) {sdst cnt baseAddr r : Nat}
    (hout : r < sdst ∨ sdst + cnt ≤ r) :
    (st.updSgprRange sdst cnt baseAddr).sgprs r = st.sgprs r := by
  unfold BvWaveState.updSgprRange
  rw [updSgprRange_sgprs_foldl_eq]
  have hnot : ¬(sdst ≤ r ∧ r < sdst + cnt) := by omega
  simp [hnot]

private theorem updSgprRange_foldl_fields {W : Nat} (ka : Nat → BitVec 32) (sdst baseAddr : Nat)
    (ds : List Nat) (cur : BvWaveState W) :
    let res := ds.foldl (fun c d => { c with sgprs := bvSetIdx c.sgprs (sdst + d) (ka (baseAddr + 4 * d)) }) cur
    res.vgprs = cur.vgprs ∧ res.agprs = cur.agprs ∧ res.hbm = cur.hbm ∧
    res.lds = cur.lds ∧ res.kernarg = cur.kernarg ∧ res.scc = cur.scc := by
  induction ds generalizing cur with
  | nil => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | cons d rest ih =>
      simp only [List.foldl_cons]
      exact ih { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (ka (baseAddr + 4 * d)) }

theorem updSgprRange_vgprs {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat)
    (l : Fin W) (r : Nat) : (st.updSgprRange sdst cnt baseAddr).vgprs l r = st.vgprs l r := by
  have h := (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).1
  exact congrFun (congrFun h l) r

theorem updSgprRange_agprs {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat)
    (l : Fin W) (r : Nat) : (st.updSgprRange sdst cnt baseAddr).agprs l r = st.agprs l r := by
  have h := (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.1
  exact congrFun (congrFun h l) r

theorem updSgprRange_hbm {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) (a : BitVec 64) :
    (st.updSgprRange sdst cnt baseAddr).hbm a = st.hbm a := by
  have h := (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.2.1
  exact congrFun h a

theorem updSgprRange_lds {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) (a : Nat) :
    (st.updSgprRange sdst cnt baseAddr).lds a = st.lds a := by
  have h := (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.2.2.1
  exact congrFun h a

theorem updSgprRange_kernarg {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) (a : Nat) :
    (st.updSgprRange sdst cnt baseAddr).kernarg a = st.kernarg a := by
  have h := (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.2.2.2.1
  exact congrFun h a

theorem updSgprRange_scc {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) :
    (st.updSgprRange sdst cnt baseAddr).scc = st.scc :=
  (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.2.2.2.2

theorem updVgpr_vgprs_same {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32)
    (l : Fin W) : (st.updVgpr reg val).vgprs l reg = val l := by
  simp [BvWaveState.updVgpr, bvSetLaneReg_same]

theorem updVgpr_vgprs_ne {W : Nat} (st : BvWaveState W) {reg r : Nat} (val : Fin W → BitVec 32)
    (hne : r ≠ reg) (l : Fin W) : (st.updVgpr reg val).vgprs l r = st.vgprs l r := by
  simp [BvWaveState.updVgpr, bvSetLaneReg_of_ne _ val hne]

theorem updVgpr_sgprs {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) (r : Nat) :
    (st.updVgpr reg val).sgprs r = st.sgprs r := rfl

theorem updVgpr_agprs {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32)
    (l : Fin W) (r : Nat) : (st.updVgpr reg val).agprs l r = st.agprs l r := rfl

theorem updVgpr_hbm {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32)
    (a : BitVec 64) : (st.updVgpr reg val).hbm a = st.hbm a := rfl

theorem updVgpr_lds {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) (a : Nat) :
    (st.updVgpr reg val).lds a = st.lds a := rfl

theorem updVgpr_kernarg {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32)
    (a : Nat) : (st.updVgpr reg val).kernarg a = st.kernarg a := rfl

theorem updVgpr_scc {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) :
    (st.updVgpr reg val).scc = st.scc := rfl

private theorem updVgprRange_foldl_eq {W : Nat} (st : BvWaveState W) (vbase : Nat)
    (vals : Fin W → Nat → BitVec 32) (l : Fin W) (r : Nat) :
    ∀ cnt : Nat,
      ((List.range cnt).foldl
        (fun cur d => { cur with vgprs := bvSetLaneReg cur.vgprs (vbase + d) (fun l' => vals l' d) })
        st).vgprs l r =
        if _h : vbase ≤ r ∧ r < vbase + cnt then vals l (r - vbase) else st.vgprs l r := by
  intro cnt
  induction cnt with
  | zero =>
      simp only [List.range_zero, List.foldl_nil]
      split
      · omega
      · rfl
  | succ k ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      dsimp only
      by_cases hlast : r = vbase + k
      · subst hlast
        have htrue : vbase ≤ vbase + k ∧ vbase + k < vbase + (k + 1) := by omega
        simp [bvSetLaneReg_same, htrue, show vbase + k - vbase = k by omega]
      · rw [bvSetLaneReg_of_ne _ _ hlast, ih]
        by_cases hprev : vbase ≤ r ∧ r < vbase + k
        · have hcur : vbase ≤ r ∧ r < vbase + (k + 1) := by omega
          simp [hprev, hcur]
        · have hcur : ¬(vbase ≤ r ∧ r < vbase + (k + 1)) := by omega
          simp [hprev, hcur]

theorem updVgprRange_vgprs_in {W : Nat} (st : BvWaveState W) {vbase cnt r : Nat}
    (vals : Fin W → Nat → BitVec 32) (hlo : vbase ≤ r) (hhi : r < vbase + cnt) (l : Fin W) :
    (st.updVgprRange vbase cnt vals).vgprs l r = vals l (r - vbase) := by
  unfold BvWaveState.updVgprRange
  rw [updVgprRange_foldl_eq]
  have hin : vbase ≤ r ∧ r < vbase + cnt := ⟨hlo, hhi⟩
  simp [hin]

theorem updVgprRange_vgprs_out {W : Nat} (st : BvWaveState W) {vbase cnt r : Nat}
    (vals : Fin W → Nat → BitVec 32) (hout : r < vbase ∨ vbase + cnt ≤ r) (l : Fin W) :
    (st.updVgprRange vbase cnt vals).vgprs l r = st.vgprs l r := by
  unfold BvWaveState.updVgprRange
  rw [updVgprRange_foldl_eq]
  have hnot : ¬(vbase ≤ r ∧ r < vbase + cnt) := by omega
  simp [hnot]

private theorem updVgprRange_foldl_fields {W : Nat} (vbase : Nat) (vals : Fin W → Nat → BitVec 32)
    (ds : List Nat) (cur : BvWaveState W) :
    let res := ds.foldl (fun c d => { c with vgprs := bvSetLaneReg c.vgprs (vbase + d) (fun l => vals l d) }) cur
    res.sgprs = cur.sgprs ∧ res.agprs = cur.agprs ∧ res.hbm = cur.hbm ∧
    res.lds = cur.lds ∧ res.kernarg = cur.kernarg ∧ res.scc = cur.scc := by
  induction ds generalizing cur with
  | nil => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | cons d rest ih =>
      simp only [List.foldl_cons]
      exact ih { cur with vgprs := bvSetLaneReg cur.vgprs (vbase + d) (fun l => vals l d) }

theorem updVgprRange_sgprs {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) (r : Nat) : (st.updVgprRange vbase cnt vals).sgprs r = st.sgprs r :=
  congrFun (updVgprRange_foldl_fields vbase vals (List.range cnt) st).1 r

theorem updVgprRange_agprs {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) (l : Fin W) (r : Nat) :
    (st.updVgprRange vbase cnt vals).agprs l r = st.agprs l r :=
  congrFun (congrFun (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.1 l) r

theorem updVgprRange_hbm {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) (a : BitVec 64) :
    (st.updVgprRange vbase cnt vals).hbm a = st.hbm a :=
  congrFun (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.2.1 a

theorem updVgprRange_lds {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) (a : Nat) :
    (st.updVgprRange vbase cnt vals).lds a = st.lds a :=
  congrFun (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.2.2.1 a

theorem updVgprRange_kernarg {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) (a : Nat) :
    (st.updVgprRange vbase cnt vals).kernarg a = st.kernarg a :=
  congrFun (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.2.2.2.1 a

theorem updVgprRange_scc {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) : (st.updVgprRange vbase cnt vals).scc = st.scc :=
  (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.2.2.2.2

private theorem bvWriteSpanDwords_vgpr_eq {W : Nat} (st : BvWaveState W) (sp : GRegSpan)
    (hsp : sp.kind = .vgpr) (cnt : Nat) (vals : Fin W → Nat → BitVec 32) :
    bvWriteSpanDwords st sp cnt vals = st.updVgprRange sp.base cnt vals := by
  cases sp with | mk kind base c =>
    simp only at hsp
    subst hsp
    rfl

section UpdWmma1
variable [HwFp]

theorem updWmma_vgprs_in (st : BvWaveState 32) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) {r : Nat} (hlo : vdst.base ≤ r) (hhi : r < vdst.base + 8)
    (l : Fin 32) :
    (st.updWmma vdst srcA srcB accSrc).vgprs l r =
      HwFp.wmmaDot
        (fun k => wmmaExtractBf16 st.vgprs (wmmaRowOf l (r - vdst.base)) srcA.base k.val)
        (fun k => wmmaExtractBf16 st.vgprs (wmmaColOf l) srcB.base k.val)
        (bvReadSpanDword st accSrc l (r - vdst.base)) := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  dsimp only
  rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]
  exact updVgprRange_vgprs_in st _ hlo hhi l

theorem updWmma_vgprs_out {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) {r : Nat} (hout : r < vdst.base ∨ vdst.base + 8 ≤ r) (l : Fin W) :
    (st.updWmma vdst srcA srcB accSrc).vgprs l r = st.vgprs l r := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW
    dsimp only
    rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]
    exact updVgprRange_vgprs_out st _ hout l
  · simp [hW]

theorem updWmma_vgprs_in_v (st : BvWaveState 32) {b c : Nat} {srcA srcB accSrc : GRegSpan}
    {r : Nat} (hlo : b ≤ r) (hhi : r < b + 8) (l : Fin 32) :
    (st.updWmma (GRegSpan.v b c) srcA srcB accSrc).vgprs l r =
      HwFp.wmmaDot
        (fun k => wmmaExtractBf16 st.vgprs (wmmaRowOf l (r - b)) srcA.base k.val)
        (fun k => wmmaExtractBf16 st.vgprs (wmmaColOf l) srcB.base k.val)
        (bvReadSpanDword st accSrc l (r - b)) :=
  updWmma_vgprs_in st rfl hlo hhi l

theorem updWmma_vgprs_out_v {W : Nat} (st : BvWaveState W) {b c : Nat} {srcA srcB accSrc : GRegSpan}
    {r : Nat} (hout : r < b ∨ b + 8 ≤ r) (l : Fin W) :
    (st.updWmma (GRegSpan.v b c) srcA srcB accSrc).vgprs l r = st.vgprs l r :=
  updWmma_vgprs_out st rfl hout l

theorem updWmma_sgprs {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) (r : Nat) :
    (st.updWmma vdst srcA srcB accSrc).sgprs r = st.sgprs r := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_sgprs ..
  · simp [hW]

theorem updWmma_agprs {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) (l : Fin W) (r : Nat) :
    (st.updWmma vdst srcA srcB accSrc).agprs l r = st.agprs l r := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_agprs ..
  · simp [hW]

theorem updWmma_hbm {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) (a : BitVec 64) :
    (st.updWmma vdst srcA srcB accSrc).hbm a = st.hbm a := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_hbm ..
  · simp [hW]

theorem updWmma_lds {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) (a : Nat) :
    (st.updWmma vdst srcA srcB accSrc).lds a = st.lds a := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_lds ..
  · simp [hW]

theorem updWmma_kernarg {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) (a : Nat) :
    (st.updWmma vdst srcA srcB accSrc).kernarg a = st.kernarg a := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_kernarg ..
  · simp [hW]

theorem updWmma_scc {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) : (st.updWmma vdst srcA srcB accSrc).scc = st.scc := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_scc ..
  · simp [hW]

end UpdWmma1

theorem updHbm_hbm {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) (a : BitVec 64) :
    (st.updHbm m).hbm a = m a := rfl
theorem updHbm_hbm_fn {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) :
    (st.updHbm m).hbm = m := rfl
theorem updHbm_sgprs {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) (r : Nat) :
    (st.updHbm m).sgprs r = st.sgprs r := rfl
theorem updHbm_vgprs {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) (l : Fin W) (r : Nat) :
    (st.updHbm m).vgprs l r = st.vgprs l r := rfl
theorem updHbm_agprs {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) (l : Fin W) (r : Nat) :
    (st.updHbm m).agprs l r = st.agprs l r := rfl
theorem updHbm_lds {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) (a : Nat) :
    (st.updHbm m).lds a = st.lds a := rfl
theorem updHbm_kernarg {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) (a : Nat) :
    (st.updHbm m).kernarg a = st.kernarg a := rfl
theorem updHbm_scc {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) :
    (st.updHbm m).scc = st.scc := rfl

theorem updLds_lds {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) (a : Nat) :
    (st.updLds m).lds a = m a := rfl
theorem updLds_lds_fn {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) :
    (st.updLds m).lds = m := rfl
theorem updLds_sgprs {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) (r : Nat) :
    (st.updLds m).sgprs r = st.sgprs r := rfl
theorem updLds_vgprs {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) (l : Fin W) (r : Nat) :
    (st.updLds m).vgprs l r = st.vgprs l r := rfl
theorem updLds_agprs {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) (l : Fin W) (r : Nat) :
    (st.updLds m).agprs l r = st.agprs l r := rfl
theorem updLds_hbm {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) (a : BitVec 64) :
    (st.updLds m).hbm a = st.hbm a := rfl
theorem updLds_kernarg {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) (a : Nat) :
    (st.updLds m).kernarg a = st.kernarg a := rfl
theorem updLds_scc {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) :
    (st.updLds m).scc = st.scc := rfl

theorem updScc_scc {W : Nat} (st : BvWaveState W) (b : Bool) : (st.updScc b).scc = b := rfl
theorem updScc_sgprs {W : Nat} (st : BvWaveState W) (b : Bool) (r : Nat) :
    (st.updScc b).sgprs r = st.sgprs r := rfl
theorem updScc_vgprs {W : Nat} (st : BvWaveState W) (b : Bool) (l : Fin W) (r : Nat) :
    (st.updScc b).vgprs l r = st.vgprs l r := rfl
theorem updScc_agprs {W : Nat} (st : BvWaveState W) (b : Bool) (l : Fin W) (r : Nat) :
    (st.updScc b).agprs l r = st.agprs l r := rfl
theorem updScc_hbm {W : Nat} (st : BvWaveState W) (b : Bool) (a : BitVec 64) :
    (st.updScc b).hbm a = st.hbm a := rfl
theorem updScc_lds {W : Nat} (st : BvWaveState W) (b : Bool) (a : Nat) :
    (st.updScc b).lds a = st.lds a := rfl
theorem updScc_kernarg {W : Nat} (st : BvWaveState W) (b : Bool) (a : Nat) :
    (st.updScc b).kernarg a = st.kernarg a := rfl

-- Bare-function field-preservation lemmas (`sgprs`, `vgprs`, `agprs`, `hbm`, `lds`, `kernarg`) for O(1) peeling:
theorem updSgpr_vgprs_fn {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    (st.updSgpr dst v).vgprs = st.vgprs := rfl
theorem updSgpr_agprs_fn {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    (st.updSgpr dst v).agprs = st.agprs := rfl
theorem updSgpr_hbm_fn {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    (st.updSgpr dst v).hbm = st.hbm := rfl
theorem updSgpr_lds_fn {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    (st.updSgpr dst v).lds = st.lds := rfl
theorem updSgpr_kernarg_fn {W : Nat} (st : BvWaveState W) (dst : Nat) (v : BitVec 32) :
    (st.updSgpr dst v).kernarg = st.kernarg := rfl

theorem updSgprRange_vgprs_fn {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) :
    (st.updSgprRange sdst cnt baseAddr).vgprs = st.vgprs :=
  (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).1
theorem updSgprRange_agprs_fn {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) :
    (st.updSgprRange sdst cnt baseAddr).agprs = st.agprs :=
  (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.1
theorem updSgprRange_hbm_fn {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) :
    (st.updSgprRange sdst cnt baseAddr).hbm = st.hbm :=
  (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.2.1
theorem updSgprRange_lds_fn {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) :
    (st.updSgprRange sdst cnt baseAddr).lds = st.lds :=
  (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.2.2.1
theorem updSgprRange_kernarg_fn {W : Nat} (st : BvWaveState W) (sdst cnt baseAddr : Nat) :
    (st.updSgprRange sdst cnt baseAddr).kernarg = st.kernarg :=
  (updSgprRange_foldl_fields st.kernarg sdst baseAddr (List.range cnt) st).2.2.2.2.1

theorem updVgpr_sgprs_fn {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) :
    (st.updVgpr reg val).sgprs = st.sgprs := rfl
theorem updVgpr_agprs_fn {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) :
    (st.updVgpr reg val).agprs = st.agprs := rfl
theorem updVgpr_hbm_fn {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) :
    (st.updVgpr reg val).hbm = st.hbm := rfl
theorem updVgpr_lds_fn {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) :
    (st.updVgpr reg val).lds = st.lds := rfl
theorem updVgpr_kernarg_fn {W : Nat} (st : BvWaveState W) (reg : Nat) (val : Fin W → BitVec 32) :
    (st.updVgpr reg val).kernarg = st.kernarg := rfl

theorem updVgprRange_sgprs_fn {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) :
    (st.updVgprRange vbase cnt vals).sgprs = st.sgprs :=
  (updVgprRange_foldl_fields vbase vals (List.range cnt) st).1
theorem updVgprRange_agprs_fn {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) :
    (st.updVgprRange vbase cnt vals).agprs = st.agprs :=
  (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.1
theorem updVgprRange_hbm_fn {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) :
    (st.updVgprRange vbase cnt vals).hbm = st.hbm :=
  (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.2.1
theorem updVgprRange_lds_fn {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) :
    (st.updVgprRange vbase cnt vals).lds = st.lds :=
  (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.2.2.1
theorem updVgprRange_kernarg_fn {W : Nat} (st : BvWaveState W) (vbase cnt : Nat)
    (vals : Fin W → Nat → BitVec 32) :
    (st.updVgprRange vbase cnt vals).kernarg = st.kernarg :=
  (updVgprRange_foldl_fields vbase vals (List.range cnt) st).2.2.2.2.1

section UpdWmma2
variable [HwFp]

theorem updWmma_sgprs_fn {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) :
    (st.updWmma vdst srcA srcB accSrc).sgprs = st.sgprs := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_sgprs_fn ..
  · simp [hW]

theorem updWmma_agprs_fn {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) :
    (st.updWmma vdst srcA srcB accSrc).agprs = st.agprs := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_agprs_fn ..
  · simp [hW]

theorem updWmma_hbm_fn {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) :
    (st.updWmma vdst srcA srcB accSrc).hbm = st.hbm := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_hbm_fn ..
  · simp [hW]

theorem updWmma_lds_fn {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) :
    (st.updWmma vdst srcA srcB accSrc).lds = st.lds := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_lds_fn ..
  · simp [hW]

theorem updWmma_kernarg_fn {W : Nat} (st : BvWaveState W) {vdst srcA srcB accSrc : GRegSpan}
    (hvd : vdst.kind = .vgpr) :
    (st.updWmma vdst srcA srcB accSrc).kernarg = st.kernarg := by
  unfold BvWaveState.updWmma execWmma16x16x16Bf16
  by_cases hW : W = 32
  · subst hW; dsimp only; rw [bvWriteSpanDwords_vgpr_eq st vdst hvd]; exact updVgprRange_kernarg_fn ..
  · simp [hW]

end UpdWmma2

theorem updHbm_sgprs_fn {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) :
    (st.updHbm m).sgprs = st.sgprs := rfl
theorem updHbm_vgprs_fn {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) :
    (st.updHbm m).vgprs = st.vgprs := rfl
theorem updHbm_agprs_fn {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) :
    (st.updHbm m).agprs = st.agprs := rfl
theorem updHbm_lds_fn {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) :
    (st.updHbm m).lds = st.lds := rfl
theorem updHbm_kernarg_fn {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) :
    (st.updHbm m).kernarg = st.kernarg := rfl

theorem updLds_sgprs_fn {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) :
    (st.updLds m).sgprs = st.sgprs := rfl
theorem updLds_vgprs_fn {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) :
    (st.updLds m).vgprs = st.vgprs := rfl
theorem updLds_agprs_fn {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) :
    (st.updLds m).agprs = st.agprs := rfl
theorem updLds_hbm_fn {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) :
    (st.updLds m).hbm = st.hbm := rfl
theorem updLds_kernarg_fn {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) :
    (st.updLds m).kernarg = st.kernarg := rfl

theorem updScc_sgprs_fn {W : Nat} (st : BvWaveState W) (b : Bool) :
    (st.updScc b).sgprs = st.sgprs := rfl
theorem updScc_vgprs_fn {W : Nat} (st : BvWaveState W) (b : Bool) :
    (st.updScc b).vgprs = st.vgprs := rfl
theorem updScc_agprs_fn {W : Nat} (st : BvWaveState W) (b : Bool) :
    (st.updScc b).agprs = st.agprs := rfl
theorem updScc_hbm_fn {W : Nat} (st : BvWaveState W) (b : Bool) :
    (st.updScc b).hbm = st.hbm := rfl
theorem updScc_lds_fn {W : Nat} (st : BvWaveState W) (b : Bool) :
    (st.updScc b).lds = st.lds := rfl
theorem updScc_kernarg_fn {W : Nat} (st : BvWaveState W) (b : Bool) :
    (st.updScc b).kernarg = st.kernarg := rfl

theorem abiInitBvWaveState_lds_fn {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).lds = fun _ => 0#32 := rfl

theorem abiInitBvWaveState_sgprs_0 {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs 0 = 0#32 := rfl

theorem abiInitBvWaveState_sgprs_1 {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs 1 = 0#32 := rfl

theorem abiInitBvWaveState_sgprs_wgX {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (hx : abi.enableWgIdX = true) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs 2 = wgX := by
  simp [abiInitBvWaveState, hx]

theorem abiInitBvWaveState_sgprs_wgY_of_x {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (hx : abi.enableWgIdX = true) (hy : abi.enableWgIdY = true) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs 3 = wgY := by
  simp [abiInitBvWaveState, hx, hy]

theorem abiInitBvWaveState_sgprs_wgY_of_nx {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (hx : abi.enableWgIdX = false) (hy : abi.enableWgIdY = true) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs 2 = wgY := by
  simp [abiInitBvWaveState, hx, hy]

theorem abiInitBvWaveState_sgprs_wgZ_eval {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (r : Nat)
    (_hx : abi.enableWgIdX = false ∨ r ≠ 2)
    (_hy : abi.enableWgIdY = false ∨ r ≠ (if abi.enableWgIdX then 3 else 2))
    (hz : abi.enableWgIdZ = true)
    (hr : r = 2 + (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0)) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs r = wgZ := by
  cases hbx : abi.enableWgIdX <;> cases hby : abi.enableWgIdY <;>
    simp [abiInitBvWaveState, hz, hbx, hby, hr]

theorem abiInitBvWaveState_sgprs_zero_cond {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (r : Nat)
    (hz : r = 0 ∨ r = 1 ∨
      ((abi.enableWgIdX = false ∨ r ≠ 2) ∧
       (abi.enableWgIdY = false ∨ r ≠ (if abi.enableWgIdX then 3 else 2)) ∧
       (abi.enableWgIdZ = false ∨ r ≠ 2 + (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0)))) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs r = 0#32 := by
  rcases hz with rfl | rfl | ⟨hx, hy, hz'⟩
  · rfl
  · rfl
  · by_cases hr0 : r = 0
    · simp [abiInitBvWaveState, hr0]
    · by_cases hr1 : r = 1
      · simp [abiInitBvWaveState, hr1]
      · cases hbx : abi.enableWgIdX <;> cases hby : abi.enableWgIdY <;> cases hbz : abi.enableWgIdZ <;>
          simp [hbx, hby, hbz] at hx hy hz' <;>
          simp [abiInitBvWaveState, hbx, hby, hbz, hr0, hr1, hx, hy, hz']

theorem abiInitBvWaveState_sgprs_ge5 {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) {r : Nat} (hr : 5 ≤ r) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).sgprs r = 0#32 :=
  abiInitBvWaveState_sgprs_zero_cond abi hbm ka wgX wgY wgZ r
    (Or.inr (Or.inr ⟨Or.inr (by omega),
      Or.inr (by cases abi.enableWgIdX <;> simp <;> omega),
      Or.inr (by cases abi.enableWgIdX <;> cases abi.enableWgIdY <;> simp <;> omega)⟩))

-- Instruction-to-combinator equivalence lemmas (BEFORE sealing upd* @[irreducible]):
section ExecBvInstrComb
variable [HwFp]

theorem execBvInstr_sMovB32 {W : Nat} (st : BvWaveState W) (dst src0 : Nat) :
    execBvInstr (.sMovB32 dst src0) st = st.updSgpr dst (st.sgprs src0) := rfl

theorem execBvInstr_sMovkI32 {W : Nat} (st : BvWaveState W) (dst imm16 : Nat) :
    execBvInstr (.sMovkI32 dst imm16) st = st.updSgpr dst ((BitVec.ofNat 16 imm16).signExtend 32) := rfl

omit [HwFp] in
/-- `s_movk_i32` with an immediate below `0x8000` (sign bit clear) loads the immediate itself. -/
@[simp, roof_simps] theorem bv_signExtend_ofNat16_lt (k : Nat) (h : k < 32768) :
    (BitVec.ofNat 16 k).signExtend 32 = BitVec.ofNat 32 k := by
  have hm : (BitVec.ofNat 16 k).msb = false := by
    rw [BitVec.msb_eq_decide]; simp [BitVec.toNat_ofNat]; omega
  rw [BitVec.signExtend_eq_setWidth_of_msb_false hm]
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_setWidth, BitVec.toNat_ofNat]
  omega

theorem execBvInstr_sAddU32 {W : Nat} (st : BvWaveState W) (dst src0 src1 : Nat) :
    execBvInstr (.sAddU32 dst src0 src1) st = (st.updSgpr dst (st.sgprs src0 + st.sgprs src1)).updScc
      (decide (2 ^ 32 ≤ (st.sgprs src0).toNat + (st.sgprs src1).toNat)) := rfl

theorem execBvInstr_sAddImm1U32 {W : Nat} (st : BvWaveState W) (dst src0 : Nat) :
    execBvInstr (.sAddImm1U32 dst src0) st = (st.updSgpr dst (st.sgprs src0 + 1#32)).updScc
      (decide (2 ^ 32 ≤ (st.sgprs src0).toNat + 1)) := rfl

theorem execBvInstr_sAddImmU32 {W : Nat} (st : BvWaveState W) (dst src0 imm : Nat) :
    execBvInstr (.sAddImmU32 dst src0 imm) st = (st.updSgpr dst (st.sgprs src0 + BitVec.ofNat 32 imm)).updScc
      (decide (2 ^ 32 ≤ (st.sgprs src0).toNat + (BitVec.ofNat 32 imm).toNat)) := rfl

theorem execBvInstr_sSubU32 {W : Nat} (st : BvWaveState W) (dst src0 src1 : Nat) :
    execBvInstr (.sSubU32 dst src0 src1) st = (st.updSgpr dst (st.sgprs src0 - st.sgprs src1)).updScc
      (decide (st.sgprs src0 < st.sgprs src1)) := rfl

theorem execBvInstr_sMulI32 {W : Nat} (st : BvWaveState W) (dst src0 src1 : Nat) :
    execBvInstr (.sMulI32 dst src0 src1) st = st.updSgpr dst (st.sgprs src0 * st.sgprs src1) := rfl

theorem execBvInstr_sLshlB32 {W : Nat} (st : BvWaveState W) (dst src0 imm : Nat) :
    execBvInstr (.sLshlB32 dst src0 imm) st = (st.updSgpr dst (st.sgprs src0 <<< (imm &&& 31))).updScc
      (decide (st.sgprs src0 <<< (imm &&& 31) ≠ 0#32)) := rfl

theorem execBvInstr_sLoad {W : Nat} (st : BvWaveState W) (cnt sdst sbase off : Nat) :
    execBvInstr (.sLoad cnt sdst sbase off) st =
      st.updSgprRange sdst cnt ((bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + off) := rfl

theorem execBvInstr_vAlu_vgpr {W : Nat} (st : BvWaveState W) (op : GValuOp) (base cnt : Nat)
    (srcs : List GRegSpan) :
    execBvInstr (.vAlu op ⟨.vgpr, base, cnt⟩ srcs) st =
      st.updVgpr base (fun l =>
        let r0 := srcs[0]?.getD (GRegSpan.v 0)
        let r1 := srcs[1]?.getD (GRegSpan.v 0)
        let r2 := srcs[2]?.getD (GRegSpan.v 0)
        bvEvalValuOp op (bvReadSpanDword st r0 l 0) (bvReadSpanDword st r1 l 0)
          (bvReadSpanDword st r2 l 0)) := by
  simp [execBvInstr, bvWriteSpanDwords, List.range_succ, BvWaveState.updVgpr]

theorem execBvInstr_vAluOp_vgpr {W : Nat} (st : BvWaveState W) (op : GValuOp) (base cnt : Nat)
    (srcs : List GValuSrc) :
    execBvInstr (.vAluOp op ⟨.vgpr, base, cnt⟩ srcs) st =
      st.updVgpr base (fun l =>
        let s0 := srcs[0]?.getD (.imm 0)
        let s1 := srcs[1]?.getD (.imm 0)
        let s2 := srcs[2]?.getD (.imm 0)
        bvEvalValuOp op (bvEvalValuSrc st l s0) (bvEvalValuSrc st l s1)
          (bvEvalValuSrc st l s2)) := by
  simp [execBvInstr, bvWriteSpanDwords, List.range_succ, BvWaveState.updVgpr]

theorem execBvInstr_globalLoad_vgpr {W : Nat} (st : BvWaveState W) (w : GWidth)
    (vbase vcnt vaddr saddr off : Nat) :
    execBvInstr (.globalLoad w ⟨.vgpr, vbase, vcnt⟩ vaddr saddr off) st =
      st.updVgprRange vbase w.dwords (fun l d =>
        let basePtr := bvAddr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + BitVec.ofNat 64 off
        st.hbm (basePtr + (st.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d))) := by
  simp only [execBvInstr]
  exact bvWriteSpanDwords_vgpr_eq st ⟨.vgpr, vbase, vcnt⟩ rfl _ _

theorem execBvInstr_globalStore {W : Nat} (st : BvWaveState W) (w : GWidth) (vsrc : GRegSpan)
    (vaddr saddr off : Nat) :
    execBvInstr (.globalStore w vsrc vaddr saddr off) st =
      st.updHbm (bvWriteLanesWidth w st.hbm
        (fun l => bvAddr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + BitVec.ofNat 64 off +
          (st.vgprs l vaddr).zeroExtend 64)
        (fun l d => bvReadSpanDword st vsrc l d)) := rfl

theorem execBvInstr_dsRead_vgpr {W : Nat} (st : BvWaveState W) (w : GWidth)
    (vbase vcnt addr off : Nat) :
    execBvInstr (.dsRead w ⟨.vgpr, vbase, vcnt⟩ addr off) st =
      st.updVgprRange vbase w.dwords (fun l d =>
        st.lds ((st.vgprs l addr).toNat + off + 4 * d)) := by
  simp only [execBvInstr]
  exact bvWriteSpanDwords_vgpr_eq st ⟨.vgpr, vbase, vcnt⟩ rfl _ _

theorem execBvInstr_dsWrite {W : Nat} (st : BvWaveState W) (w : GWidth) (addr : Nat)
    (src : GRegSpan) (off : Nat) :
    execBvInstr (.dsWrite w addr src off) st =
      st.updLds (bvWriteLanesNatWidth w st.lds
        (fun l => (st.vgprs l addr).toNat + off)
        (fun l d => bvReadSpanDword st src l d)) := rfl

theorem execBvInstr_vWmma {W : Nat} (st : BvWaveState W) (m : String) (vdst srcA srcB accSrc : GRegSpan) :
    execBvInstr (.vWmma m vdst srcA srcB accSrc) st = st.updWmma vdst srcA srcB accSrc := rfl

omit [HwFp] in
theorem updScc_eq_record {W : Nat} (st : BvWaveState W) (b : Bool) :
    st.updScc b = { st with scc := b } := rfl

theorem execBvInstr_sAddImm1U32_eq {W : Nat} (st : BvWaveState W) (dst src0 : Nat) :
    execBvInstr (.sAddImm1U32 dst src0) st = (st.updSgpr dst (st.sgprs src0 + 1#32)).updScc
      (decide (2 ^ 32 ≤ (st.sgprs src0).toNat + 1)) := rfl

end ExecBvInstrComb

-- Seal all 8 state combinators @[irreducible] so Lean never unfolds state spines:
attribute [irreducible]
  BvWaveState.updSgpr
  BvWaveState.updSgprRange
  BvWaveState.updVgpr
  BvWaveState.updVgprRange
  BvWaveState.updWmma
  BvWaveState.updHbm
  BvWaveState.updLds
  BvWaveState.updScc

-- Canonical helper `@[roof_simps]` lemmas (zero-Mathlib):
attribute [roof_simps]
  bvAddr64_bvSplitPtr64
  unpackBf16Lo_packBf16Pair
  unpackBf16Hi_packBf16Pair
  abiInitBvWaveState_hbm
  abiInitBvWaveState_kernarg
  bvReadSpanDword
  bvEvalValuSrc
  bvEvalValuOp
  GRegSpan.v
  GRegSpan.s
  GRegSpan.a
  GWidth.dwords

@[roof_simps] theorem bvReadSpanDword_vgpr {W : Nat} (st : BvWaveState W) (b c : Nat) (l : Fin W) (d : Nat) :
    bvReadSpanDword st ⟨.vgpr, b, c⟩ l d = st.vgprs l (b + d) := rfl

@[roof_simps] theorem bvReadSpanDword_sgpr {W : Nat} (st : BvWaveState W) (b c : Nat) (l : Fin W) (d : Nat) :
    bvReadSpanDword st ⟨.sgpr, b, c⟩ l d = st.sgprs (b + d) := rfl

@[roof_simps] theorem bvReadSpanDword_agpr {W : Nat} (st : BvWaveState W) (b c : Nat) (l : Fin W) (d : Nat) :
    bvReadSpanDword st ⟨.agpr, b, c⟩ l d = st.agprs l (b + d) := rfl

@[roof_simps] theorem bvEvalValuSrc_reg {W : Nat} (st : BvWaveState W) (l : Fin W) (r : GRegSpan) :
    bvEvalValuSrc st l (.reg r) = bvReadSpanDword st r l 0 := rfl

@[roof_simps] theorem bvEvalValuSrc_imm {W : Nat} (st : BvWaveState W) (l : Fin W) (k : Nat) :
    bvEvalValuSrc st l (.imm k) = BitVec.ofNat 32 k := rfl

@[roof_simps] theorem bvAddr64_zero_toNat : (bvAddr64 0#32 0#32).toNat = 0 := by decide

@[roof_simps] theorem abiInitBvWaveState_vgprs_0 {W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (l : Fin W) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).vgprs l 0 = BitVec.ofNat 32 l.val := rfl

@[roof_simps] theorem abiInitBvWaveState_vgprs_ne {W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (l : Fin W) {r : Nat} (hne : r ≠ 0) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).vgprs l r = 0#32 := by
  simp [abiInitBvWaveState, hne]

@[roof_simps] theorem abiInitBvWaveState_lds {W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (a : Nat) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).lds a = 0#32 := rfl

@[roof_simps] theorem abiInitBvWaveState_scc {W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWaveState W abi hbm ka wgX wgY wgZ).scc = false := rfl

-- ---------------------------------------------------------------------------
-- O(1) Iterative Downward `simproc ↓ [roof_simps]` State Readers
-- ---------------------------------------------------------------------------

end OpLean.Lang

namespace OpLean.Lang.SymbolicExec.BitVec

open OpLean.Lang

variable [HwFp]

public meta section

open Lean Meta Simp

/-- Transitivity accumulator in `MetaM` for iterative `while true` peel loops (O(1) Lean recursion frames). -/
meta def bvChainEq (acc : Option Expr) (p : Expr) : MetaM Expr := do
  match acc with
  | none => pure p
  | some prev => mkEqTrans prev p

meta partial def evalNatLit? (e : Expr) : MetaM (Option Nat) := do
  if let some n := e.rawNatLit? then return some n
  let e' ← whnf e
  if let some n := e'.nat? then return some n
  if e'.isConstOf ``Nat.zero then return some 0
  if e'.isAppOfArity ``Nat.succ 1 then
    return (← evalNatLit? e'.appArg!).map (· + 1)
  return none

meta def mkVgprKindProof? (vd : Expr) : MetaM (Option Expr) := do
  try
    let kindE := mkProj ``GRegSpan 0 vd
    return some (← mkDecideProof (← mkAppM ``Eq #[kindE, mkConst ``GRegKind.vgpr]))
  catch _ =>
    return none

-- Stop guards preventing `simp` from entering unprojected `upd*` / initial state terms:
simproc ↓ [roof_simps] stopBvUpdSgpr (BvWaveState.updSgpr _ _ _) := fun e => return .done { expr := e }
simproc ↓ [roof_simps] stopBvUpdSgprRange (BvWaveState.updSgprRange _ _ _ _) := fun e => return .done { expr := e }
simproc ↓ [roof_simps] stopBvUpdVgpr (BvWaveState.updVgpr _ _ _) := fun e => return .done { expr := e }
simproc ↓ [roof_simps] stopBvUpdVgprRange (BvWaveState.updVgprRange _ _ _ _) := fun e => return .done { expr := e }
section StopGuard
attribute [local instance] refFp
simproc ↓ [roof_simps] stopBvUpdWmma (BvWaveState.updWmma _ _ _ _ _) := fun e => return .done { expr := e }
end StopGuard
simproc ↓ [roof_simps] stopBvUpdHbm (BvWaveState.updHbm _ _) := fun e => return .done { expr := e }
simproc ↓ [roof_simps] stopBvUpdLds (BvWaveState.updLds _ _) := fun e => return .done { expr := e }
simproc ↓ [roof_simps] stopBvUpdScc (BvWaveState.updScc _ _) := fun e => return .done { expr := e }
simproc ↓ [roof_simps] stopBvAbiInit (abiInitBvWaveState _ _ _ _ _ _ _) := fun e => return .done { expr := e }

/-- Downward O(1) peeler for `(st.kernarg off)` — simplifies `off` BEFORE exposing `ka`. -/
simproc ↓ [roof_simps] reduceBvKernarg ((_ : BvWaveState _).kernarg _) := fun e => do
  unless e.isAppOfArity ``BvWaveState.kernarg 3 do return .continue
  let wArg := e.appFn!.appFn!.appArg!
  let st0 := e.appFn!.appArg!
  let off0 := e.appArg!
  let resOff ← Simp.simp off0
  let off := resOff.expr
  let mut accProof : Option Expr := none
  if let some pOff := resOff.proof? then
    let fn ← mkAppOptM ``BvWaveState.kernarg #[wArg, st0]
    accProof := some (← Meta.mkCongrArg fn pOff)
  let mut curSt := st0
  while true do
    if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let dst := args[2]!; let v := args[3]!
      let stepP ← mkAppM ``updSgpr_kernarg #[st', dst, v, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let sdst := args[2]!; let cnt := args[3]!; let boff := args[4]!
      let stepP ← mkAppM ``updSgprRange_kernarg #[st', sdst, cnt, boff, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let reg := args[2]!; let val := args[3]!
      let stepP ← mkAppM ``updVgpr_kernarg #[st', reg, val, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let vb := args[2]!; let cnt := args[3]!; let vals := args[4]!
      let stepP ← mkAppM ``updVgprRange_kernarg #[st', vb, cnt, vals, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let fp := args[1]!; let st' := args[2]!; let vd := args[3]!; let sa := args[4]!; let sb := args[5]!; let sc := args[6]!
      let some hvd ← mkVgprKindProof? vd | break
      let stepP ← mkAppOptM ``updWmma_kernarg #[fp, wArg, st', vd, sa, sb, sc, hvd, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updHbm_kernarg #[st', m, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updLds_kernarg #[st', m, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let b := args[2]!
      let stepP ← mkAppM ``updScc_kernarg #[st', b, off]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      let ka := args[3]!
      let stepP ← mkAppOptM ``abiInitBvWaveState_kernarg #[wArg, args[1]!, args[2]!, ka, args[4]!, args[5]!, args[6]!]
      let kaStepP ← mkCongrFun stepP off
      accProof ← some <$> bvChainEq accProof kaStepP
      return .visit { expr := mkApp ka off, proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.kernarg #[wArg, curSt, off], proof? := some p }

/-- Downward O(1) peeler for bare `(st.hbm : BitVec 64 → BitVec 32)`. -/
simproc ↓ [roof_simps] reduceBvHbmFn ((_ : BvWaveState _).hbm) := fun e => do
  unless e.isAppOfArity ``BvWaveState.hbm 2 do return .continue
  let wArg := e.appFn!.appArg!
  let st0 := e.appArg!
  let mut curSt := st0
  let mut accProof : Option Expr := none
  while true do
    if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updHbm_hbm_fn #[st', m]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := m, proof? := accProof }
    else if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgpr_hbm_fn #[args[1]!, args[2]!, args[3]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgprRange_hbm_fn #[args[1]!, args[2]!, args[3]!, args[4]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgpr_hbm_fn #[args[1]!, args[2]!, args[3]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgprRange_hbm_fn #[args[1]!, args[2]!, args[3]!, args[4]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let some hvd ← mkVgprKindProof? args[3]! | break
      let stepP ← mkAppOptM ``updWmma_hbm_fn #[args[1]!, wArg, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!, hvd]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[2]!
    else if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updLds_hbm_fn #[args[1]!, args[2]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updScc_hbm_fn #[args[1]!, args[2]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      let hbmFn := args[2]!
      let stepP ← mkAppOptM ``abiInitBvWaveState_hbm #[wArg, args[1]!, hbmFn, args[3]!, args[4]!, args[5]!, args[6]!]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := hbmFn, proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.hbm #[wArg, curSt], proof? := some p }

/-- Downward O(1) peeler for `(st.hbm a)`. -/
simproc ↓ [roof_simps] reduceBvHbm ((_ : BvWaveState _).hbm _) := fun e => do
  unless e.isAppOfArity ``BvWaveState.hbm 3 do return .continue
  let wArg := e.appFn!.appFn!.appArg!
  let st0 := e.appFn!.appArg!
  let a := e.appArg!
  let mut curSt := st0
  let mut accProof : Option Expr := none
  while true do
    if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updHbm_hbm #[st', m, a]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := mkApp m a, proof? := accProof }
    else if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let dst := args[2]!; let v := args[3]!
      let stepP ← mkAppM ``updSgpr_hbm #[st', dst, v, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let sdst := args[2]!; let cnt := args[3]!; let boff := args[4]!
      let stepP ← mkAppM ``updSgprRange_hbm #[st', sdst, cnt, boff, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let reg := args[2]!; let val := args[3]!
      let stepP ← mkAppM ``updVgpr_hbm #[st', reg, val, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let vb := args[2]!; let cnt := args[3]!; let vals := args[4]!
      let stepP ← mkAppM ``updVgprRange_hbm #[st', vb, cnt, vals, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let fp := args[1]!; let st' := args[2]!; let vd := args[3]!; let sa := args[4]!; let sb := args[5]!; let sc := args[6]!
      let some hvd ← mkVgprKindProof? vd | break
      let stepP ← mkAppOptM ``updWmma_hbm #[fp, wArg, st', vd, sa, sb, sc, hvd, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updLds_hbm #[st', m, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let b := args[2]!
      let stepP ← mkAppM ``updScc_hbm #[st', b, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      let hbmFn := args[2]!
      let stepP ← mkAppOptM ``abiInitBvWaveState_hbm #[wArg, args[1]!, hbmFn, args[3]!, args[4]!, args[5]!, args[6]!]
      let appP ← mkCongrFun stepP a
      accProof ← some <$> bvChainEq accProof appP
      return .visit { expr := mkApp hbmFn a, proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.hbm #[wArg, curSt, a], proof? := some p }

/-- Downward O(1) peeler for bare `(st.lds : Nat → BitVec 32)`. -/
simproc ↓ [roof_simps] reduceBvLdsFn ((_ : BvWaveState _).lds) := fun e => do
  unless e.isAppOfArity ``BvWaveState.lds 2 do return .continue
  let wArg := e.appFn!.appArg!
  let st0 := e.appArg!
  let mut curSt := st0
  let mut accProof : Option Expr := none
  while true do
    if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updLds_lds_fn #[st', m]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := m, proof? := accProof }
    else if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgpr_lds_fn #[args[1]!, args[2]!, args[3]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgprRange_lds_fn #[args[1]!, args[2]!, args[3]!, args[4]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgpr_lds_fn #[args[1]!, args[2]!, args[3]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgprRange_lds_fn #[args[1]!, args[2]!, args[3]!, args[4]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let some hvd ← mkVgprKindProof? args[3]! | break
      let stepP ← mkAppOptM ``updWmma_lds_fn #[args[1]!, wArg, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!, hvd]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[2]!
    else if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updHbm_lds_fn #[args[1]!, args[2]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updScc_lds_fn #[args[1]!, args[2]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      let stepP ← mkAppOptM ``abiInitBvWaveState_lds_fn #[wArg, args[1]!, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!]
      accProof ← some <$> bvChainEq accProof stepP
      let some (_, _, targetRhs) := (← inferType stepP).eq? | break
      return .visit { expr := targetRhs, proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.lds #[wArg, curSt], proof? := some p }

/-- Downward O(1) peeler for `(st.lds a)`. -/
simproc ↓ [roof_simps] reduceBvLds ((_ : BvWaveState _).lds _) := fun e => do
  unless e.isAppOfArity ``BvWaveState.lds 3 do return .continue
  let wArg := e.appFn!.appFn!.appArg!
  let st0 := e.appFn!.appArg!
  let a := e.appArg!
  let mut curSt := st0
  let mut accProof : Option Expr := none
  while true do
    if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updLds_lds #[st', m, a]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := mkApp m a, proof? := accProof }
    else if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let dst := args[2]!; let v := args[3]!
      let stepP ← mkAppM ``updSgpr_lds #[st', dst, v, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let sdst := args[2]!; let cnt := args[3]!; let boff := args[4]!
      let stepP ← mkAppM ``updSgprRange_lds #[st', sdst, cnt, boff, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let reg := args[2]!; let val := args[3]!
      let stepP ← mkAppM ``updVgpr_lds #[st', reg, val, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let vb := args[2]!; let cnt := args[3]!; let vals := args[4]!
      let stepP ← mkAppM ``updVgprRange_lds #[st', vb, cnt, vals, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let fp := args[1]!; let st' := args[2]!; let vd := args[3]!; let sa := args[4]!; let sb := args[5]!; let sc := args[6]!
      let some hvd ← mkVgprKindProof? vd | break
      let stepP ← mkAppOptM ``updWmma_lds #[fp, wArg, st', vd, sa, sb, sc, hvd, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let m := args[2]!
      let stepP ← mkAppM ``updHbm_lds #[st', m, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let b := args[2]!
      let stepP ← mkAppM ``updScc_lds #[st', b, a]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := st'
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      let stepP ← mkAppOptM ``abiInitBvWaveState_lds #[wArg, args[1]!, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!, a]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := ← mkAppOptM ``BitVec.ofNat #[mkNatLit 32, mkNatLit 0], proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.lds #[wArg, curSt, a], proof? := some p }

/-- Downward O(1) peeler for `(st.scc)`. -/
simproc ↓ [roof_simps] reduceBvScc ((_ : BvWaveState _).scc) := fun e => do
  unless e.isAppOfArity ``BvWaveState.scc 2 do return .continue
  let wArg := e.appFn!.appArg!
  let st0 := e.appArg!
  let mut curSt := st0
  let mut accProof : Option Expr := none
  while true do
    if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let b := args[2]!
      let stepP ← mkAppM ``updScc_scc #[st', b]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := b, proof? := accProof }
    else if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgpr_scc #[args[1]!, args[2]!, args[3]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgprRange_scc #[args[1]!, args[2]!, args[3]!, args[4]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgpr_scc #[args[1]!, args[2]!, args[3]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgprRange_scc #[args[1]!, args[2]!, args[3]!, args[4]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let some hvd ← mkVgprKindProof? args[3]! | break
      let stepP ← mkAppOptM ``updWmma_scc #[args[1]!, wArg, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!, hvd]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[2]!
    else if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updHbm_scc #[args[1]!, args[2]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updLds_scc #[args[1]!, args[2]!]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      let stepP ← mkAppOptM ``abiInitBvWaveState_scc #[wArg, args[1]!, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!]
      accProof ← some <$> bvChainEq accProof stepP
      return .visit { expr := mkConst ``Bool.false, proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.scc #[wArg, curSt], proof? := some p }

/-- Downward O(1) peeler for `(st.sgprs r)`. -/
simproc ↓ [roof_simps] reduceBvSgprs ((_ : BvWaveState _).sgprs _) := fun e => do
  unless e.isAppOfArity ``BvWaveState.sgprs 3 do return .continue
  let wArg := e.appFn!.appFn!.appArg!
  let st0 := e.appFn!.appArg!
  let r0 := e.appArg!
  let some rVal ← evalNatLit? r0 | return .continue
  let mut curSt := st0
  let mut accProof : Option Expr := none
  while true do
    if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let dst := args[2]!; let v := args[3]!
      let some dstVal ← evalNatLit? dst | break
      if rVal == dstVal then
        let stepP ← mkAppM ``updSgpr_sgprs_same #[st', dst, v]
        accProof ← some <$> bvChainEq accProof stepP
        return .visit { expr := v, proof? := accProof }
      else
        let hne ← mkDecideProof (← mkAppM ``Ne #[r0, dst])
        let stepP ← mkAppOptM ``updSgpr_sgprs_ne #[wArg, st', dst, r0, v, hne]
        accProof ← some <$> bvChainEq accProof stepP
        curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let sdst := args[2]!; let cnt := args[3]!; let boff := args[4]!
      let some sdstVal ← evalNatLit? sdst | break
      let some cntVal ← evalNatLit? cnt | break
      if sdstVal ≤ rVal ∧ rVal < sdstVal + cntVal then
        let hlo ← mkDecideProof (← mkAppM ``LE.le #[sdst, r0])
        let hhi ← mkDecideProof (← mkAppM ``LT.lt #[r0, ← mkAppM ``Nat.add #[sdst, cnt]])
        let stepP ← mkAppOptM ``updSgprRange_sgprs_in #[wArg, st', sdst, cnt, boff, r0, hlo, hhi]
        accProof ← some <$> bvChainEq accProof stepP
        let offExpr ← match (← evalNatLit? boff) with
          | some boffVal => pure (mkNatLit (boffVal + 4 * (rVal - sdstVal)))
          | none => mkAdd boff (mkNatLit (4 * (rVal - sdstVal)))
        return .visit { expr := ← mkAppM ``BvWaveState.kernarg #[st', offExpr], proof? := accProof }
      else
        let hout ← mkDecideProof (← mkAppM ``Or #[← mkAppM ``LT.lt #[r0, sdst],
          ← mkAppM ``LE.le #[← mkAppM ``Nat.add #[sdst, cnt], r0]])
        let stepP ← mkAppOptM ``updSgprRange_sgprs_out #[wArg, st', sdst, cnt, boff, r0, hout]
        accProof ← some <$> bvChainEq accProof stepP
        curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgpr_sgprs #[args[1]!, args[2]!, args[3]!, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updVgprRange_sgprs #[args[1]!, args[2]!, args[3]!, args[4]!, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let some hvd ← mkVgprKindProof? args[3]! | break
      let stepP ← mkAppOptM ``updWmma_sgprs #[args[1]!, wArg, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!, hvd, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[2]!
    else if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updHbm_sgprs #[args[1]!, args[2]!, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updLds_sgprs #[args[1]!, args[2]!, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updScc_sgprs #[args[1]!, args[2]!, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      let abi := args[1]!; let hbm := args[2]!; let ka := args[3]!
      let wgX := args[4]!; let wgY := args[5]!; let wgZ := args[6]!
      if rVal == 0 then
        let stepP ← mkAppOptM ``abiInitBvWaveState_sgprs_0 #[wArg, abi, hbm, ka, wgX, wgY, wgZ]
        accProof ← some <$> bvChainEq accProof stepP
        let some (_, _, rhs) := (← inferType stepP).eq? | break
        return .visit { expr := rhs, proof? := accProof }
      else if rVal == 1 then
        let stepP ← mkAppOptM ``abiInitBvWaveState_sgprs_1 #[wArg, abi, hbm, ka, wgX, wgY, wgZ]
        accProof ← some <$> bvChainEq accProof stepP
        let some (_, _, rhs) := (← inferType stepP).eq? | break
        return .visit { expr := rhs, proof? := accProof }
      else
        let enX ← mkAppM ``GAbiConfig.enableWgIdX #[abi]
        let enY ← mkAppM ``GAbiConfig.enableWgIdY #[abi]
        let enZ ← mkAppM ``GAbiConfig.enableWgIdZ #[abi]
        let eqTrue (x : Expr) := mkAppM ``Eq #[x, mkConst ``Bool.true]
        let eqFalse (x : Expr) := mkAppM ``Eq #[x, mkConst ``Bool.false]
        if rVal == 2 then
          if let some hx ← (try some <$> mkDecideProof (← eqTrue enX) catch _ => pure none) then
            let stepP ← mkAppOptM ``abiInitBvWaveState_sgprs_wgX #[wArg, abi, hbm, ka, wgX, wgY, wgZ, hx]
            accProof ← some <$> bvChainEq accProof stepP
            return .visit { expr := wgX, proof? := accProof }
          else if let (some hnx, some hy) ← (try
              pure (some (← mkDecideProof (← eqFalse enX)), some (← mkDecideProof (← eqTrue enY)))
            catch _ => pure (none, none)) then
            let stepP ← mkAppOptM ``abiInitBvWaveState_sgprs_wgY_of_nx #[wArg, abi, hbm, ka, wgX, wgY, wgZ, hnx, hy]
            accProof ← some <$> bvChainEq accProof stepP
            return .visit { expr := wgY, proof? := accProof }
        else if rVal == 3 then
          if let (some hx, some hy) ← (try
              pure (some (← mkDecideProof (← eqTrue enX)), some (← mkDecideProof (← eqTrue enY)))
            catch _ => pure (none, none)) then
            let stepP ← mkAppOptM ``abiInitBvWaveState_sgprs_wgY_of_x #[wArg, abi, hbm, ka, wgX, wgY, wgZ, hx, hy]
            accProof ← some <$> bvChainEq accProof stepP
            return .visit { expr := wgY, proof? := accProof }
        if 5 ≤ rVal then
          let hr ← mkDecideProof (← mkAppM ``LE.le #[mkNatLit 5, r0])
          let stepP ← mkAppOptM ``abiInitBvWaveState_sgprs_ge5 #[wArg, abi, hbm, ka, wgX, wgY, wgZ, r0, hr]
          accProof ← some <$> bvChainEq accProof stepP
          let some (_, _, rhs) := (← inferType stepP).eq? | break
          return .visit { expr := rhs, proof? := accProof }
        else
          let goalPrfTy ← inferType (← mkAppOptM ``abiInitBvWaveState_sgprs_zero_cond
            #[wArg, abi, hbm, ka, wgX, wgY, wgZ, r0])
          let .forallE _ zCond _ _ := goalPrfTy | break
          let zOpt ← try some <$> mkDecideProof zCond catch _ => pure none
          if let some hz := zOpt then
            let stepP ← mkAppOptM ``abiInitBvWaveState_sgprs_zero_cond
              #[wArg, abi, hbm, ka, wgX, wgY, wgZ, r0, hz]
            accProof ← some <$> bvChainEq accProof stepP
            let some (_, _, rhs) := (← inferType stepP).eq? | break
            return .visit { expr := rhs, proof? := accProof }
          else
            let hzOpt ← try some <$> mkDecideProof (← eqTrue enZ) catch _ => pure none
            if let some hzTrue := hzOpt then
              let stepOpt ← try
                  let fn ← mkAppOptM ``abiInitBvWaveState_sgprs_wgZ_eval
                    #[wArg, abi, hbm, ka, wgX, wgY, wgZ, r0]
                  let .forallE _ c1 (.forallE _ c2 (.forallE _ _ (.forallE _ c4 _ _) _) _) _ ← inferType fn
                    | pure none
                  let p1 ← mkDecideProof c1
                  let p2 ← mkDecideProof c2
                  let p4 ← mkDecideProof c4
                  pure (some (mkApp4 fn p1 p2 hzTrue p4))
                catch _ => pure none
              if let some stepP := stepOpt then
                accProof ← some <$> bvChainEq accProof stepP
                return .visit { expr := wgZ, proof? := accProof }
            let target ← mkAppOptM ``BvWaveState.sgprs #[wArg, curSt, r0]
            let reduced ← whnf target
            let stepP ← mkEqRefl target
            accProof ← some <$> bvChainEq accProof stepP
            return .visit { expr := reduced, proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.sgprs #[wArg, curSt, r0], proof? := some p }

/-- Downward O(1) peeler for `(st.vgprs l r)`. -/
simproc ↓ [roof_simps] reduceBvVgprs ((_ : BvWaveState _).vgprs _ _) := fun e => do
  unless e.isAppOfArity ``BvWaveState.vgprs 4 do return .continue
  let wArg := e.appFn!.appFn!.appFn!.appArg!
  let st0 := e.appFn!.appFn!.appArg!
  let l0 := e.appFn!.appArg!
  let r0 := e.appArg!
  let some rVal ← evalNatLit? r0 | return .continue
  let mut curSt := st0
  let mut accProof : Option Expr := none
  while true do
    if curSt.isAppOfArity ``BvWaveState.updVgpr 4 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let reg := args[2]!; let val := args[3]!
      let some regVal ← evalNatLit? reg | break
      if rVal == regVal then
        let stepP ← mkAppM ``updVgpr_vgprs_same #[st', reg, val, l0]
        accProof ← some <$> bvChainEq accProof stepP
        return .visit { expr := mkApp val l0, proof? := accProof }
      else
        let hne ← mkDecideProof (← mkAppM ``Ne #[r0, reg])
        let stepP ← mkAppOptM ``updVgpr_vgprs_ne #[wArg, st', reg, r0, val, hne, l0]
        accProof ← some <$> bvChainEq accProof stepP
        curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updVgprRange 5 then
      let args := curSt.getAppArgs
      let st' := args[1]!; let vb := args[2]!; let cnt := args[3]!; let vals := args[4]!
      let some vbVal ← evalNatLit? vb | break
      let some cntVal ← evalNatLit? cnt | break
      if vbVal ≤ rVal ∧ rVal < vbVal + cntVal then
        let hlo ← mkDecideProof (← mkAppM ``LE.le #[vb, r0])
        let hhi ← mkDecideProof (← mkAppM ``LT.lt #[r0, ← mkAppM ``Nat.add #[vb, cnt]])
        let stepP ← mkAppOptM ``updVgprRange_vgprs_in #[wArg, st', vb, cnt, r0, vals, hlo, hhi, l0]
        accProof ← some <$> bvChainEq accProof stepP
        let outExpr := mkApp2 vals l0 (mkNatLit (rVal - vbVal))
        return .visit { expr := outExpr, proof? := accProof }
      else
        let hout ← mkDecideProof (← mkAppM ``Or #[← mkAppM ``LT.lt #[r0, vb],
          ← mkAppM ``LE.le #[← mkAppM ``Nat.add #[vb, cnt], r0]])
        let stepP ← mkAppOptM ``updVgprRange_vgprs_out #[wArg, st', vb, cnt, r0, vals, hout, l0]
        accProof ← some <$> bvChainEq accProof stepP
        curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updWmma 7 then
      let args := curSt.getAppArgs
      let fp := args[1]!; let st' := args[2]!; let vd := args[3]!; let sa := args[4]!; let sb := args[5]!; let sc := args[6]!
      let some hvd ← mkVgprKindProof? vd | break
      let vdBaseE := mkProj ``GRegSpan 1 vd
      let some vdBaseVal ← evalNatLit? vdBaseE | break
      if vdBaseVal ≤ rVal ∧ rVal < vdBaseVal + 8 then
        let some wVal ← evalNatLit? wArg | break
        unless wVal == 32 do break
        let hlo ← mkDecideProof (← mkAppM ``LE.le #[vdBaseE, r0])
        let hhi ← mkDecideProof (← mkAppM ``LT.lt #[r0, ← mkAppM ``Nat.add #[vdBaseE, mkNatLit 8]])
        let stepP ← mkAppOptM ``updWmma_vgprs_in #[fp, st', vd, sa, sb, sc, hvd, r0, hlo, hhi, l0]
        accProof ← some <$> bvChainEq accProof stepP
        let rhs ← inferType stepP
        let some (_, _, targetRhs) := rhs.eq? | break
        return .visit { expr := targetRhs, proof? := accProof }
      else
        let hout ← mkDecideProof (← mkAppM ``Or #[← mkAppM ``LT.lt #[r0, vdBaseE],
          ← mkAppM ``LE.le #[← mkAppM ``Nat.add #[vdBaseE, mkNatLit 8], r0]])
        let stepP ← mkAppOptM ``updWmma_vgprs_out #[fp, wArg, st', vd, sa, sb, sc, hvd, r0, hout, l0]
        accProof ← some <$> bvChainEq accProof stepP
        curSt := st'
    else if curSt.isAppOfArity ``BvWaveState.updSgpr 4 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgpr_vgprs #[args[1]!, args[2]!, args[3]!, l0, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updSgprRange 5 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updSgprRange_vgprs #[args[1]!, args[2]!, args[3]!, args[4]!, l0, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updHbm 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updHbm_vgprs #[args[1]!, args[2]!, l0, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updLds 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updLds_vgprs #[args[1]!, args[2]!, l0, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``BvWaveState.updScc 3 then
      let args := curSt.getAppArgs
      let stepP ← mkAppM ``updScc_vgprs #[args[1]!, args[2]!, l0, r0]
      accProof ← some <$> bvChainEq accProof stepP
      curSt := args[1]!
    else if curSt.isAppOfArity ``abiInitBvWaveState 7 then
      let args := curSt.getAppArgs
      if rVal == 0 then
        let stepP ← mkAppOptM ``abiInitBvWaveState_vgprs_0 #[wArg, args[1]!, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!, l0]
        accProof ← some <$> bvChainEq accProof stepP
        let lValExpr ← mkAppM ``Fin.val #[l0]
        return .visit { expr := ← mkAppM ``BitVec.ofNat #[mkNatLit 32, lValExpr], proof? := accProof }
      else
        let hne ← mkDecideProof (← mkAppM ``Ne #[r0, mkNatLit 0])
        let stepP ← mkAppOptM ``abiInitBvWaveState_vgprs_ne #[wArg, args[1]!, args[2]!, args[3]!, args[4]!, args[5]!, args[6]!, l0, r0, hne]
        accProof ← some <$> bvChainEq accProof stepP
        return .visit { expr := ← mkAppM ``BitVec.ofNat #[mkNatLit 32, mkNatLit 0], proof? := accProof }
    else
      break
  match accProof with
  | none => return .continue
  | some p => return .visit { expr := ← mkAppOptM ``BvWaveState.vgprs #[wArg, curSt, l0, r0], proof? := some p }

end

-- ---------------------------------------------------------------------------
-- Weakest-Precondition Calculus `RoofBvWP` & Automated Symbolic Tactics
-- ---------------------------------------------------------------------------

/-- Weakest precondition over compiled `BvCfgSteps` starting from block `base` to `exitId`. -/
def RoofBvWP {W : Nat} (prog : Cdna3Program) (base exitId : Nat) (s : GStmt)
    (st : BvWaveState W) (Q : BvWaveState W → Prop) : Prop :=
  BvProgBlocksMatch prog base (compileStmtAux base exitId s) →
    ∃ stF, BvCfgSteps prog base st exitId stF ∧ Q stF

theorem roofBvWP_init {W : Nat} (k : GKernel) (st₀ : BvWaveState W)
    {Q : BvWaveState W → Prop}
    (hwp : RoofBvWP (compileKernel k) 0 (compileStmtLen k.body) k.body st₀ Q) :
    ∃ stF, BvCfgExec (compileKernel k) st₀ stF ∧ Q stF :=
  compileKernel_bv_exec_of_exists k st₀ hwp

theorem roofBvWP_skip {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (h : Q st) :
    RoofBvWP prog base exitId .skip st Q :=
  fun hm => ⟨st, compileStmtAux_bv_steps_skip hm st, h⟩

theorem roofBvWP_comment {W : Nat} {prog : Cdna3Program} {base exitId : Nat} {tag : String}
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (h : Q st) :
    RoofBvWP prog base exitId (.comment tag) st Q :=
  fun hm => ⟨st, compileStmtAux_bv_steps_comment hm st, h⟩

theorem roofBvWP_seq {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s₁ s₂ : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : RoofBvWP prog base (base + compileStmtLen s₁) s₁ st
      (fun st₁ => RoofBvWP prog (base + compileStmtLen s₁) exitId s₂ st₁ Q)) :
    RoofBvWP prog base exitId (.seq s₁ s₂) st Q := by
  intro hm
  simp only [compileStmtAux] at hm
  have hm₁ := hm.append_left
  have hm₂ := hm.append_right
  rw [compileStmtAux_length] at hm₂
  obtain ⟨st₁, hs₁, hwp₂⟩ := h hm₁
  obtain ⟨stF, hs₂, hq⟩ := hwp₂ hm₂
  exact ⟨stF, hs₁.trans hs₂, hq⟩

theorem roofBvWP_call {W : Nat} {prog : Cdna3Program} {base exitId : Nat} {nm : String}
    {body : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : RoofBvWP prog base exitId body st Q) :
    RoofBvWP prog base exitId (.call nm body) st Q :=
  fun hm => h hm

theorem roofBvWP_ctaGrid {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {nc : GDimExpr} {w : Nat} {body : GStmt}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : RoofBvWP prog base exitId body st Q) :
    RoofBvWP prog base exitId (.ctaGrid tag nc w body) st Q :=
  fun hm => h hm

theorem roofBvWP_waitVm {W : Nat} {prog : Cdna3Program} {base exitId k : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (h : Q st) :
    RoofBvWP prog base exitId (.waitVm k) st Q :=
  fun hm => ⟨st, by simpa [execBvInstr] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_waitLgkm {W : Nat} {prog : Cdna3Program} {base exitId k : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (h : Q st) :
    RoofBvWP prog base exitId (.waitLgkm k) st Q :=
  fun hm => ⟨st, by simpa [execBvInstr] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_waitBoth {W : Nat} {prog : Cdna3Program} {base exitId vm lg : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (h : Q st) :
    RoofBvWP prog base exitId (.waitBoth vm lg) st Q :=
  fun hm => ⟨st, by simpa [execBvInstr] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_waitVs {W : Nat} {prog : Cdna3Program} {base exitId k : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (h : Q st) :
    RoofBvWP prog base exitId (.waitVs k) st Q :=
  fun hm => ⟨st, by simpa [execBvInstr] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_barrier {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (h : Q st) :
    RoofBvWP prog base exitId .barrier st Q :=
  fun hm => ⟨st, by simpa [execBvInstr] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sMov {W : Nat} {prog : Cdna3Program} {base exitId dst src0 src1 : Nat}
    {v : BitVec 32} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : st.sgprs src0 = v)
    (h : Q (st.updSgpr dst v)) :
    RoofBvWP prog base exitId (.letScalar dst .mov src0 src1) st Q := by
  subst hv
  exact fun hm => ⟨_, by simpa [execBvInstr_sMovB32] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sAdd {W : Nat} {prog : Cdna3Program} {base exitId dst src0 src1 : Nat}
    {v : BitVec 32} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : st.sgprs src0 + st.sgprs src1 = v)
    (h : Q ((st.updSgpr dst v).updScc
      (decide (2 ^ 32 ≤ (st.sgprs src0).toNat + (st.sgprs src1).toNat)))) :
    RoofBvWP prog base exitId (.letScalar dst .add src0 src1) st Q := by
  subst hv
  exact fun hm => ⟨_, by simpa [execBvInstr_sAddU32] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sSub {W : Nat} {prog : Cdna3Program} {base exitId dst src0 src1 : Nat}
    {v : BitVec 32} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : st.sgprs src0 - st.sgprs src1 = v)
    (h : Q ((st.updSgpr dst v).updScc (decide (st.sgprs src0 < st.sgprs src1)))) :
    RoofBvWP prog base exitId (.letScalar dst .sub src0 src1) st Q := by
  subst hv
  exact fun hm => ⟨_, by simpa [execBvInstr_sSubU32] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sMul {W : Nat} {prog : Cdna3Program} {base exitId dst src0 src1 : Nat}
    {v : BitVec 32} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : st.sgprs src0 * st.sgprs src1 = v)
    (h : Q (st.updSgpr dst v)) :
    RoofBvWP prog base exitId (.letScalar dst .mul src0 src1) st Q := by
  subst hv
  exact fun hm => ⟨_, by simpa [execBvInstr_sMulI32] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sMovk {W : Nat} {prog : Cdna3Program} {base exitId dst k src0 src1 : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : Q (st.updSgpr dst ((BitVec.ofNat 16 k).signExtend 32))) :
    RoofBvWP prog base exitId (.letScalar dst (.movk k) src0 src1) st Q :=
  fun hm => ⟨_, by simpa [execBvInstr_sMovkI32] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sShl {W : Nat} {prog : Cdna3Program} {base exitId dst k src0 src1 : Nat}
    {v : BitVec 32} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : st.sgprs src0 <<< (k &&& 31) = v)
    (h : Q ((st.updSgpr dst v).updScc (decide (st.sgprs src0 <<< (k &&& 31) ≠ 0#32)))) :
    RoofBvWP prog base exitId (.letScalar dst (.shl k) src0 src1) st Q := by
  subst hv
  exact fun hm => ⟨_, by simpa [execBvInstr_sLshlB32] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sAddImm {W : Nat} {prog : Cdna3Program} {base exitId dst k src0 src1 : Nat}
    {v : BitVec 32} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : st.sgprs src0 + BitVec.ofNat 32 k = v)
    (h : Q ((st.updSgpr dst v).updScc
      (decide (2 ^ 32 ≤ (st.sgprs src0).toNat + (BitVec.ofNat 32 k).toNat)))) :
    RoofBvWP prog base exitId (.letScalar dst (.addImm k) src0 src1) st Q := by
  subst hv
  exact fun hm => ⟨_, by simpa [execBvInstr_sAddImmU32] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_sLoad {W : Nat} {prog : Cdna3Program} {base exitId sdst cnt sbase off baseAddr : Nat}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (haddr : (bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + off = baseAddr)
    (h : Q (st.updSgprRange sdst cnt baseAddr)) :
    RoofBvWP prog base exitId (.sLoad sdst cnt sbase off) st Q := by
  subst haddr
  exact fun hm => ⟨_, by simpa [execBvInstr_sLoad] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_valu {W : Nat} {prog : Cdna3Program} {base exitId dstBase dstCnt : Nat}
    {op : GValuOp} {srcs : List GRegSpan} {fl : Nat} {val : Fin W → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : (fun l : Fin W =>
      let r0 := srcs[0]?.getD (GRegSpan.v 0)
      let r1 := srcs[1]?.getD (GRegSpan.v 0)
      let r2 := srcs[2]?.getD (GRegSpan.v 0)
      bvEvalValuOp op (bvReadSpanDword st r0 l 0) (bvReadSpanDword st r1 l 0)
        (bvReadSpanDword st r2 l 0)) = val)
    (h : Q (st.updVgpr dstBase val)) :
    RoofBvWP prog base exitId (.valu ⟨.vgpr, dstBase, dstCnt⟩ op srcs fl) st Q := by
  subst hv
  intro hm
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hm st
  rw [execBvInstr_vAlu_vgpr] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_valuOp {W : Nat} {prog : Cdna3Program} {base exitId dstBase dstCnt : Nat}
    {op : GValuOp} {srcs : List GValuSrc} {fl : Nat} {val : Fin W → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hv : (fun l : Fin W =>
      let s0 := srcs[0]?.getD (.imm 0)
      let s1 := srcs[1]?.getD (.imm 0)
      let s2 := srcs[2]?.getD (.imm 0)
      bvEvalValuOp op (bvEvalValuSrc st l s0) (bvEvalValuSrc st l s1)
        (bvEvalValuSrc st l s2)) = val)
    (h : Q (st.updVgpr dstBase val)) :
    RoofBvWP prog base exitId (.valuOp ⟨.vgpr, dstBase, dstCnt⟩ op srcs fl) st Q := by
  subst hv
  intro hm
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hm st
  rw [execBvInstr_vAluOp_vgpr] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_globalLoad {W : Nat} {prog : Cdna3Program} {base exitId vbase dstCnt vaddr saddr off tx el dw : Nat}
    {w : GWidth} {ptr : BitVec 64} {voff : Fin W → BitVec 64} {m : BitVec 64 → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hdw : w.dwords = dw)
    (hptr : bvAddr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + BitVec.ofNat 64 off = ptr)
    (hvoff : (fun l : Fin W => (st.vgprs l vaddr).zeroExtend 64) = voff)
    (hm : st.hbm = m)
    (h : Q (st.updVgprRange vbase dw (fun l d => m (ptr + voff l + BitVec.ofNat 64 (4 * d))))) :
    RoofBvWP prog base exitId (.globalLoad ⟨.vgpr, vbase, dstCnt⟩ vaddr saddr off w tx el) st Q := by
  subst hdw hptr hvoff hm
  intro hmatch
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hmatch st
  rw [execBvInstr_globalLoad_vgpr] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_globalStore_b32 {W : Nat} {prog : Cdna3Program} {base exitId vaddr saddr off tx el : Nat}
    {vsrc : GRegSpan} {ptr : BitVec 64} {voff : Fin W → BitVec 64}
    {vdata : Fin W → BitVec 32} {m : BitVec 64 → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hptr : bvAddr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + BitVec.ofNat 64 off = ptr)
    (hvoff : (fun l : Fin W => (st.vgprs l vaddr).zeroExtend 64) = voff)
    (hd : (fun l : Fin W => bvReadSpanDword st vsrc l 0) = vdata)
    (hm : st.hbm = m)
    (h : Q (st.updHbm (bvWriteLanes m (fun l => ptr + voff l) vdata))) :
    RoofBvWP prog base exitId (.globalStore vsrc vaddr saddr off .b32 tx el) st Q := by
  subst hptr hvoff hd hm
  intro hmatch
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hmatch st
  rw [execBvInstr_globalStore, bvWriteLanesWidth_b32] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_globalStore {W : Nat} {prog : Cdna3Program} {base exitId vaddr saddr off tx el : Nat}
    {vsrc : GRegSpan} {w : GWidth} {ptr : BitVec 64} {voff : Fin W → BitVec 64}
    {vdata : Fin W → Nat → BitVec 32} {m : BitVec 64 → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hptr : bvAddr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + BitVec.ofNat 64 off = ptr)
    (hvoff : (fun l : Fin W => (st.vgprs l vaddr).zeroExtend 64) = voff)
    (hd : (fun l d => bvReadSpanDword st vsrc l d) = vdata)
    (hm : st.hbm = m)
    (h : Q (st.updHbm (bvWriteLanesWidth w m (fun l => ptr + voff l) vdata))) :
    RoofBvWP prog base exitId (.globalStore vsrc vaddr saddr off w tx el) st Q := by
  subst hptr hvoff hd hm
  intro hmatch
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hmatch st
  rw [execBvInstr_globalStore] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_dsRead {W : Nat} {prog : Cdna3Program} {base exitId vbase dstCnt addr off rep dw : Nat}
    {w : GWidth} {sw : GSwizzle} {voff : Fin W → Nat} {m : Nat → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hdw : w.dwords = dw)
    (hvoff : (fun l : Fin W => (st.vgprs l addr).toNat + off) = voff)
    (hm : st.lds = m)
    (h : Q (st.updVgprRange vbase dw (fun l d => m (voff l + 4 * d)))) :
    RoofBvWP prog base exitId (.ldsRead ⟨.vgpr, vbase, dstCnt⟩ addr off w sw rep) st Q := by
  subst hdw hvoff hm
  intro hmatch
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hmatch st
  rw [execBvInstr_dsRead_vgpr] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_dsWrite_b32 {W : Nat} {prog : Cdna3Program} {base exitId addr off rep : Nat}
    {src : GRegSpan} {sw : GSwizzle} {voff : Fin W → Nat}
    {vdata : Fin W → BitVec 32} {m : Nat → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hvoff : (fun l : Fin W => (st.vgprs l addr).toNat + off) = voff)
    (hd : (fun l : Fin W => bvReadSpanDword st src l 0) = vdata)
    (hm : st.lds = m)
    (h : Q (st.updLds (bvWriteLanesNat m voff vdata))) :
    RoofBvWP prog base exitId (.ldsWrite addr src off .b32 sw rep) st Q := by
  subst hvoff hd hm
  intro hmatch
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hmatch st
  rw [execBvInstr_dsWrite, bvWriteLanesNatWidth_b32] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_dsWrite {W : Nat} {prog : Cdna3Program} {base exitId addr off rep : Nat}
    {src : GRegSpan} {w : GWidth} {sw : GSwizzle} {voff : Fin W → Nat}
    {vdata : Fin W → Nat → BitVec 32} {m : Nat → BitVec 32}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (hvoff : (fun l : Fin W => (st.vgprs l addr).toNat + off) = voff)
    (hd : (fun l d => bvReadSpanDword st src l d) = vdata)
    (hm : st.lds = m)
    (h : Q (st.updLds (bvWriteLanesNatWidth w m voff vdata))) :
    RoofBvWP prog base exitId (.ldsWrite addr src off w sw rep) st Q := by
  subst hvoff hd hm
  intro hmatch
  have hsteps := compileStmtAux_bv_steps_atomicInstr rfl rfl hmatch st
  rw [execBvInstr_dsWrite] at hsteps
  exact ⟨_, hsteps, h⟩

theorem roofBvWP_wmma {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {vdst srcA srcB accSrc : GRegSpan} {m n k : Nat} {mn : String}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : Q (st.updWmma vdst srcA srcB accSrc)) :
    RoofBvWP prog base exitId (.wmma vdst srcA srcB accSrc m n k mn) st Q :=
  fun hm => ⟨_, by simpa [execBvInstr_vWmma] using compileStmtAux_bv_steps_atomicInstr rfl rfl hm st, h⟩

theorem roofBvWP_ifScalar {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    {c : BitVec 32}
    (hc : st.sgprs cond = c)
    (hpos : c ≠ 0#32 → RoofBvWP prog (base + 1) exitId t (st.updScc true) Q)
    (hneg : c = 0#32 →
      RoofBvWP prog (base + 1 + compileStmtLen t) exitId e (st.updScc false) Q) :
    RoofBvWP prog base exitId (.ifScalar tag cond t e) st Q := by
  subst hc
  intro hm
  by_cases hcond : st.sgprs cond = 0#32
  · obtain ⟨stF, hsteps, hq⟩ := hneg hcond (by
      simp only [compileStmtAux] at hm
      have hmE := hm.tail.append_right
      rw [compileStmtAux_length] at hmE
      exact hmE)
    rw [updScc_eq_record] at hsteps
    exact ⟨stF, compileStmtAux_bv_steps_ifScalar_false hm hcond (fun _ => hsteps), hq⟩
  · obtain ⟨stF, hsteps, hq⟩ := hpos hcond (by
      simp only [compileStmtAux] at hm
      exact hm.tail.append_left)
    rw [updScc_eq_record] at hsteps
    exact ⟨stF, compileStmtAux_bv_steps_ifScalar_true hm hcond (fun _ => hsteps), hq⟩

theorem roofBvWP_predSplit {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    {c : BitVec 32}
    (hc : st.sgprs cond = c)
    (hpos : c ≠ 0#32 → RoofBvWP prog (base + 1) exitId t (st.updScc true) Q)
    (hneg : c = 0#32 →
      RoofBvWP prog (base + 1 + compileStmtLen t) exitId e (st.updScc false) Q) :
    RoofBvWP prog base exitId (.predSplit tag cond t e) st Q := by
  subst hc
  intro hm
  by_cases hcond : st.sgprs cond = 0#32
  · obtain ⟨stF, hsteps, hq⟩ := hneg hcond (by
      simp only [compileStmtAux] at hm
      have hmE := hm.tail.append_right
      rw [compileStmtAux_length] at hmE
      exact hmE)
    rw [updScc_eq_record] at hsteps
    exact ⟨stF, compileStmtAux_bv_steps_predSplit_false hm hcond (fun _ => hsteps), hq⟩
  · obtain ⟨stF, hsteps, hq⟩ := hpos hcond (by
      simp only [compileStmtAux] at hm
      exact hm.tail.append_left)
    rw [updScc_eq_record] at hsteps
    exact ⟨stF, compileStmtAux_bv_steps_predSplit_true hm hcond (fun _ => hsteps), hq⟩

theorem roofBvWP_forRange {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
    {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (Inv : Nat → BvWaveState W → Prop) (n : Nat)
    (hInit : Inv 0 st)
    (hStep : ∀ i < n, ∀ stI, Inv i stI →
      stI.sgprs iter < stI.sgprs lim ∧
      RoofBvWP prog (base + 1) (base + 1 + compileStmtLen body) body (stI.updScc true)
        (fun stMid => Inv (i + 1) ((stMid.updSgpr iter (stMid.sgprs iter + 1#32)).updScc
          (decide (2 ^ 32 ≤ (stMid.sgprs iter).toNat + 1)))))
    (hDone : ∀ stN, Inv n stN → ¬(stN.sgprs iter < stN.sgprs lim) ∧ Q (stN.updScc false)) :
    RoofBvWP prog base exitId (.forRange tag iter lim trips body) st Q := by
  intro hm
  have hmBody : BvProgBlocksMatch prog (base + 1)
      (compileStmtAux (base + 1) (base + 1 + compileStmtLen body) body) := by
    simp only [compileStmtAux] at hm
    exact hm.tail.append_left
  obtain ⟨stN, hInvN, hsteps⟩ := compileStmtAux_bv_steps_forRange hm Inv n st hInit
    (fun i hi stI hinv => by
      have ⟨hlt, hwp⟩ := hStep i hi stI hinv
      obtain ⟨stMid, hbm, hnext⟩ := hwp hmBody
      rw [updScc_eq_record] at hbm
      exact ⟨hlt, stMid, fun _ => hbm, by rw [execBvInstr_sAddImm1U32_eq]; exact hnext⟩)
    (fun stN hinv => (hDone stN hinv).1)
  rw [← updScc_eq_record] at hsteps
  exact ⟨stN.updScc false, hsteps, (hDone stN hInvN).2⟩

theorem roofBvWP_pingPong {W : Nat} {prog : Cdna3Program} {base exitId iter lim : Nat}
    {tag : String} {halfTrips : GDimExpr} {prolog phase0 phase1 epilog : GStmt}
    {st₀ : BvWaveState W} {Q : BvWaveState W → Prop}
    (Inv : Nat → BvWaveState W → Prop) (n : Nat)
    (hProlog : RoofBvWP prog base (base + compileStmtLen prolog) prolog st₀ (Inv 0))
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      RoofBvWP prog (base + compileStmtLen prolog + 1)
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0) phase0 (st.updScc true)
        (fun stM =>
          RoofBvWP prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1)
            phase1 stM
            (fun stN => Inv (i + 1) ((stN.updSgpr iter (stN.sgprs iter + 1#32)).updScc
              (decide (2 ^ 32 ≤ (stN.sgprs iter).toNat + 1))))))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim)
    (hEpilog : ∀ stN, Inv n stN →
      RoofBvWP prog
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
        exitId epilog (stN.updScc false) Q) :
    RoofBvWP prog base exitId (.pingPong tag iter lim halfTrips prolog phase0 phase1 epilog) st₀ Q := by
  intro hm
  refine compileStmtAux_bv_steps_pingPong hm Inv n st₀
    (fun hmPr => hProlog hmPr)
    (fun i hi st hinv => by
      obtain ⟨hlt, hwp0⟩ := hStep i hi st hinv
      refine ⟨hlt, fun hm0 hm1 => ?_⟩
      obtain ⟨stM, h0Steps, hwp1⟩ := hwp0 hm0
      obtain ⟨stN, h1Steps, hNextInv⟩ := hwp1 hm1
      rw [updScc_eq_record] at h0Steps
      exact ⟨stM, stN, h0Steps, h1Steps, by rw [execBvInstr_sAddImm1U32_eq]; exact hNextInv⟩)
    hDone
    (fun stN hinvN hmEp => by
      obtain ⟨stF, hEpSteps, hq⟩ := hEpilog stN hinvN hmEp
      rw [updScc_eq_record] at hEpSteps
      exact ⟨stF, hEpSteps, hq⟩)

-- User-facing symbolic execution and frame tactics (`roof_bv_simp`, `roof_bv_exec`, `roof_bv_frame`, `roof_bv_struct`):

end OpLean.Lang.SymbolicExec.BitVec

public meta section

open Lean Meta Elab Tactic
open OpLean.Lang

meta partial def headBetaAllBv (e : Expr) : Expr :=
  if e.getAppFn.isLambda then headBetaAllBv e.headBeta else e

meta structure BvExecConfig where
  ctx : Simp.Context
  simprocs : Simp.SimprocsArray
  simpDischarge : Option Simp.Discharge
  disch : TSyntax `tactic
  sideGoals : IO.Ref (Array MVarId)
  steps : IO.Ref Nat
  split : Bool

meta def bvClosesWith (tac : TSyntax `tactic) (g : MVarId) : TacticM Bool := do
  let s ← saveState
  try
    if (← evalTacticAt tac g).isEmpty then return true
    s.restore
    return false
  catch _ =>
    s.restore
    return false

meta def bvSimpExpr (cfg : BvExecConfig) (e : Expr) : MetaM Simp.Result := do
  return (← Lean.Meta.simp e cfg.ctx cfg.simprocs cfg.simpDischarge).1

meta def bvDecideClosed? (ty : Expr) : MetaM (Option (Option Expr)) := do
  if ty.hasFVar || ty.hasMVar then return none
  try
    let dec ← mkAppM ``Decidable.decide #[ty]
    let res ← whnf dec
    if res.isConstOf ``Bool.true then
      return some (some (← mkDecideProof ty))
    else if res.isConstOf ``Bool.false then
      return some none
    else
      return none
  catch _ =>
    return none

meta def bvAssumption? (ty : Expr) : MetaM (Option Expr) := do
  for ldecl in (← getLCtx) do
    unless ldecl.isImplementationDetail do
      if ← isDefEq (← inferType ldecl.toExpr) ty then
        return some ldecl.toExpr
  return none

meta def bvTryProve (cfg : BvExecConfig) (prove : MVarId → TacticM Bool) (p : Expr) :
    TacticM (Option Expr × Simp.Result) := do
  let res ← bvSimpExpr cfg p
  if res.expr.isTrue then return (some (← mkOfEqTrue (← res.getProof)), res)
  if res.expr.isFalse then return (none, res)
  let close (h : Expr) : TacticM (Option Expr × Simp.Result) := do
    return (some (← mkEqMPR (← res.getProof) h), res)
  match ← bvDecideClosed? res.expr with
  | some (some h) => return ← close h
  | some none => return (none, res)
  | none => pure ()
  if let some h ← bvAssumption? res.expr then return ← close h
  let g ← mkFreshExprSyntheticOpaqueMVar res.expr
  if ← prove g.mvarId! then return ← close g
  return (none, res)

meta def bvApplyRule (cfg : BvExecConfig) (g : MVarId) (rule : Name) : MetaM (Array (Name × Expr)) := do
  let c ← mkConstWithFreshMVarLevels rule
  let ty ← inferType c
  let (args, _, concl) ← forallMetaTelescope ty
  unless ← isDefEq concl (← g.getType) do
    throwError "roof_bv_exec: `{rule}` does not apply to goal{indentExpr (← g.getType)}"
  g.assign (mkAppN c args)
  cfg.steps.modify (· + 1)
  let names ← forallTelescope ty fun xs _ => xs.mapM (·.fvarId!.getUserName)
  return names.zip args

meta def bvEvalPremise (cfg : BvExecConfig) (arg lhs rhs : Expr) : MetaM Unit := do
  let res ← bvSimpExpr cfg lhs
  unless ← isDefEq rhs res.expr do
    throwError "roof_bv_exec: could not evaluate{indentExpr lhs}\nsimplified to{indentExpr res.expr}"
  arg.mvarId!.assign (← res.getProof)

meta def bvSidePremise (cfg : BvExecConfig) (tag : Name) (arg : Expr) : TacticM Unit := do
  let ty ← instantiateMVars (← inferType arg)
  let (prf?, res) ← bvTryProve cfg (bvClosesWith cfg.disch) ty
  match prf? with
  | some prf => arg.mvarId!.assign prf
  | none =>
    let g ← mkFreshExprSyntheticOpaqueMVar res.expr tag
    arg.mvarId!.assign (← mkEqMPR (← res.getProof) g)
    cfg.sideGoals.modify (·.push g.mvarId!)

meta def bvPremiseGoal (arg : Expr) (tag : Name) : MetaM MVarId := do
  let ty ← instantiateMVars (← inferType arg)
  let g ← mkFreshExprSyntheticOpaqueMVar (headBetaAllBv ty) tag
  arg.mvarId!.assign g
  return g.mvarId!

meta def bvScalarOpRule? (op : Expr) : MetaM (Option Name) := do
  let op ← whnf op
  match op.getAppFn.constName? with
  | some ``GScalarOp.mov => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sMov
  | some ``GScalarOp.add => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sAdd
  | some ``GScalarOp.sub => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sSub
  | some ``GScalarOp.mul => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sMul
  | some ``GScalarOp.movk => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sMovk
  | some ``GScalarOp.shl => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sShl
  | some ``GScalarOp.addImm => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sAddImm
  | _ => return none

meta def bvSpanKind? (sp : Expr) : MetaM (Option Name) := do
  let sp ← whnf sp
  let kind ← whnf (mkApp (mkConst ``OpLean.Lang.GRegSpan.kind) sp)
  return kind.getAppFn.constName?

meta def bvWidthKind? (w : Expr) : MetaM (Option Name) := do
  let w ← whnf w
  return w.getAppFn.constName?

/-- Dispatch concrete `GStmt` head to its `RoofBvWP` rule, stopping cleanly at `forRange`. -/
meta def bvStmtRule? (s : Expr) : MetaM (Option Name) := do
  match s.getAppFn.constName? with
  | some ``GStmt.skip => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_skip
  | some ``GStmt.comment => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_comment
  | some ``GStmt.ctaGrid => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_ctaGrid
  | some ``GStmt.call => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_call
  | some ``GStmt.seq => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_seq
  | some ``GStmt.waitVm => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_waitVm
  | some ``GStmt.waitLgkm => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_waitLgkm
  | some ``GStmt.waitBoth => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_waitBoth
  | some ``GStmt.waitVs => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_waitVs
  | some ``GStmt.barrier => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_barrier
  | some ``GStmt.sLoad => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_sLoad
  | some ``GStmt.letScalar => bvScalarOpRule? (s.getArg! 1)
  | some ``GStmt.valu =>
    match ← bvSpanKind? (s.getArg! 0) with
    | some ``GRegKind.vgpr => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_valu
    | _ => return none
  | some ``GStmt.valuOp =>
    match ← bvSpanKind? (s.getArg! 0) with
    | some ``GRegKind.vgpr => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_valuOp
    | _ => return none
  | some ``GStmt.wmma => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_wmma
  | some ``GStmt.globalLoad =>
    match ← bvSpanKind? (s.getArg! 0) with
    | some ``GRegKind.vgpr => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_globalLoad
    | _ => return none
  | some ``GStmt.globalStore =>
    match ← bvWidthKind? (s.getArg! 4) with
    | some ``GWidth.b32 => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_globalStore_b32
    | _ => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_globalStore
  | some ``GStmt.ldsRead =>
    match ← bvSpanKind? (s.getArg! 0) with
    | some ``GRegKind.vgpr => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_dsRead
    | _ => return none
  | some ``GStmt.ldsWrite =>
    match ← bvWidthKind? (s.getArg! 3) with
    | some ``GWidth.b32 => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_dsWrite_b32
    | _ => return some ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_dsWrite
  | _ => return none

/-- Ensure register span and width arguments in `s` expose constructors so `isDefEq` matches `RoofBvWP` cleanly. -/
meta def bvNormalizeStmtHead (s : Expr) : MetaM Expr := do
  let s ← whnf s
  match s.getAppFn.constName? with
  | some ``GStmt.valu | some ``GStmt.valuOp | some ``GStmt.mfma | some ``GStmt.wmma =>
    let args := s.getAppArgs
    let sp0 ← whnf args[0]!
    return mkAppN s.getAppFn (args.set! 0 sp0)
  | some ``GStmt.globalLoad =>
    let args := s.getAppArgs
    let sp0 ← whnf args[0]!
    let w4 ← whnf args[4]!
    return mkAppN s.getAppFn ((args.set! 0 sp0).set! 4 w4)
  | some ``GStmt.globalStore =>
    let args := s.getAppArgs
    let w4 ← whnf args[4]!
    return mkAppN s.getAppFn (args.set! 4 w4)
  | some ``GStmt.ldsRead =>
    let args := s.getAppArgs
    let sp0 ← whnf args[0]!
    let w3 ← whnf args[3]!
    return mkAppN s.getAppFn ((args.set! 0 sp0).set! 3 w3)
  | some ``GStmt.ldsWrite =>
    let args := s.getAppArgs
    let sp1 ← whnf args[1]!
    let w3 ← whnf args[3]!
    return mkAppN s.getAppFn ((args.set! 1 sp1).set! 3 w3)
  | _ => return s

mutual

meta partial def bvWalk (cfg : BvExecConfig) (g : MVarId) : TacticM (Array MVarId) := g.withContext do
  let tgt := headBetaAllBv (← instantiateMVars (← g.getType))
  let g ← g.replaceTargetDefEq tgt
  let tgt := tgt.consumeMData
  unless tgt.isAppOfArity ``OpLean.Lang.SymbolicExec.BitVec.RoofBvWP 8 do
    let res ← bvSimpExpr cfg tgt
    if res.expr.isTrue then
      g.assign (← mkOfEqTrue (← res.getProof))
      return #[]
    let g' ← mkFreshExprSyntheticOpaqueMVar res.expr (← g.getTag)
    g.assign (← mkEqMPR (← res.getProof) g')
    if ← bvClosesWith cfg.disch g'.mvarId! then return #[]
    return #[g'.mvarId!]
  let args := tgt.getAppArgs
  let s ← bvNormalizeStmtHead args[5]!
  let g ← g.replaceTargetDefEq (mkAppN tgt.getAppFn (args.set! 5 s))
  match s.getAppFn.constName? with
  | some ``GStmt.predSplit => bvBranch cfg g ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_predSplit
  | some ``GStmt.ifScalar => bvBranch cfg g ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_ifScalar
  | _ =>
    match ← bvStmtRule? s with
    | some rule => bvStep cfg g rule
    | none => return #[g]

meta partial def bvStep (cfg : BvExecConfig) (g : MVarId) (rule : Name) : TacticM (Array MVarId) := do
  let tag ← g.getTag
  let args ← bvApplyRule cfg g rule
  let mut cont := none
  for (n, arg) in args do
    if ← arg.mvarId!.isAssigned then continue
    let ty ← instantiateMVars (← inferType arg)
    unless ← isProp ty do continue
    if n == `h then
      cont := some arg
    else if let some (_, lhs, rhs) := ty.eq? then
      if rhs.hasExprMVar then bvEvalPremise cfg arg lhs rhs else bvSidePremise cfg n arg
    else
      bvSidePremise cfg n arg
  let some arg := cont | throwError "roof_bv_exec: `{rule}` has no continuation"
  bvWalk cfg (← bvPremiseGoal arg tag)

meta partial def bvBranch (cfg : BvExecConfig) (g : MVarId) (rule : Name) : TacticM (Array MVarId) := do
  let tag ← g.getTag
  let saved ← saveState
  let args ← bvApplyRule cfg g rule
  for (n, arg) in args do
    if n == `hc then
      let ty ← instantiateMVars (← inferType arg)
      let some (_, lhs, rhs) := ty.eq? | throwError "roof_bv_exec: unexpected `hc` in `{rule}`"
      bvEvalPremise cfg arg lhs rhs
  let some hpos := args.find? (·.1 == `hpos) |>.map (·.2) | throwError "roof_bv_exec: no `hpos`"
  let some hneg := args.find? (·.1 == `hneg) |>.map (·.2) | throwError "roof_bv_exec: no `hneg`"
  let .forallE _ cond _ _ ← instantiateMVars (← inferType hpos)
    | throwError "roof_bv_exec: unexpected `hpos` type in `{rule}`"
  let take (keep drop : Expr) (contra : Expr → Expr) : TacticM (Array MVarId) := do
    let .forallE _ dom body _ ← instantiateMVars (← inferType keep)
      | throwError "roof_bv_exec: unexpected premise in `{rule}`"
    let .forallE _ ndom nbody _ ← instantiateMVars (← inferType drop)
      | throwError "roof_bv_exec: unexpected premise in `{rule}`"
    drop.mvarId!.assign (← withLocalDeclD `hc ndom fun hc => do
      mkLambdaFVars #[hc] (← mkFalseElim nbody (contra hc)))
    let k ← mkFreshExprSyntheticOpaqueMVar (headBetaAllBv body) tag
    keep.mvarId!.assign (.lam `hc dom k .default)
    bvWalk cfg k.mvarId!
  match (← bvTryProve cfg (bvClosesWith cfg.disch) cond).1 with
  | some p => take hpos hneg fun hc => mkApp p hc
  | none =>
    let negCond := (← instantiateMVars (← inferType hneg)).bindingDomain!
    match (← bvTryProve cfg (bvClosesWith cfg.disch) negCond).1 with
    | some np => take hneg hpos fun hc => mkApp hc np
    | none =>
      unless cfg.split do
        saved.restore
        cfg.steps.modify (· - 1)
        return #[g]
      let (_, gpos) ← (← bvPremiseGoal hpos (tag ++ `pos)).intro `hc
      let (_, gneg) ← (← bvPremiseGoal hneg (tag ++ `neg)).intro `hc
      return (← bvWalk cfg gpos) ++ (← bvWalk cfg gneg)

end

meta def toBvWP (g : MVarId) : MetaM MVarId := g.withContext do
  let tgt := (headBetaAllBv (← instantiateMVars (← g.getType))).consumeMData
  if tgt.isAppOfArity ``OpLean.Lang.SymbolicExec.BitVec.RoofBvWP 8 then return g
  let s ← saveState
  try
    let [g'] ← g.apply (← mkConstWithFreshMVarLevels ``OpLean.Lang.SymbolicExec.BitVec.roofBvWP_init) | failure
    return g'
  catch _ =>
    s.restore
    throwError "roof_bv_exec: expected a `RoofBvWP` or `∃ stF, BvCfgExec ...` goal, got{indentExpr tgt}"

meta def bvSimpCall (disch : TSyntax ``Lean.Parser.Tactic.tacticSeq) (args : Array Syntax) :
    MacroM (TSyntax `tactic) := do
  let sep : Syntax.TSepArray [``Lean.Parser.Tactic.simpStar, ``Lean.Parser.Tactic.simpErase,
    ``Lean.Parser.Tactic.simpLemma] "," := ⟨(Syntax.mkSep args (mkAtom ",")).getArgs⟩
  `(tactic| simp (disch := $disch) only [roof_simps, ↓reduceIte,
    List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
    Option.getD_some, Option.getD_none,
    BitVec.add_zero, BitVec.zero_add, BitVec.zero_and,
    Nat.add_zero, Nat.zero_add, Nat.mul_zero, Nat.mul_one,
    OpLean.Lang.bvWriteLanesWidth_b32, OpLean.Lang.bvWriteLanesNatWidth_b32,
    OpLean.Lang.bvSetIdx_same, OpLean.Lang.bvSetLaneReg_same,
    Nat.reduceAdd, Nat.reduceSub, Nat.reduceMul, Nat.reduceDiv, Nat.reduceMod,
    Nat.reducePow, Nat.reduceLT, Nat.reduceGT, Nat.reduceLeDiff, Nat.reduceEqDiff, $sep,*])

meta def withBvSimpContext {α : Type} (disch : TSyntax ``Lean.Parser.Tactic.tacticSeq)
    (args : Array Syntax) (k : Simp.Context → Simp.SimprocsArray → Option Simp.Discharge → TacticM α) :
    TacticM α := do
  let stx ← liftMacroM <| bvSimpCall disch args
  let { ctx, simprocs, dischargeWrapper, .. } ← mkSimpContext stx (eraseLocal := false)
  dischargeWrapper.with fun disch? => k ctx simprocs disch?

meta def bvDischOf (d? : Option (TSyntax ``Lean.Parser.Tactic.discharger)) :
    MacroM (TSyntax ``Lean.Parser.Tactic.tacticSeq) :=
  match d? with
  | some d => pure ⟨d.raw[3]⟩
  | none => `(Lean.Parser.Tactic.tacticSeq| first | omega | rfl)

syntax (name := roofBvSimp) "roof_bv_simp" (Lean.Parser.Tactic.discharger)?
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? (Lean.Parser.Tactic.location)? : tactic

syntax (name := roofBvExec) "roof_bv_exec" Lean.Parser.Tactic.optConfig (Lean.Parser.Tactic.discharger)?
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? : tactic

elab_rules : tactic
  | `(tactic| roof_bv_simp $[$d?:discharger]? $[[$args,*]]? $[$loc?:location]?) => do
    let args := args.map (·.getElems.map (·.raw)) |>.getD #[]
    withBvSimpContext (← liftMacroM <| bvDischOf d?) args fun ctx simprocs disch? =>
      discard <| simpLocation ctx simprocs disch? (expandOptLocation (mkOptionalNode loc?))

elab_rules : tactic
  | `(tactic| roof_bv_exec $cfg:optConfig $[$d?:discharger]? $[[$args,*]]?) => withMainContext do
    let mut split := true
    for item in cfg.raw[0].getArgs do
      match item[0] with
      | `(Lean.Parser.Tactic.negConfigItem| -split) => split := false
      | `(Lean.Parser.Tactic.posConfigItem| +split) => split := true
      | _ => throwErrorAt item "roof_bv_exec: unknown option; only `-split` is supported"
    let userDisch ← liftMacroM <| bvDischOf d?
    let disch ← `(tactic| ($userDisch))
    let args := args.map (·.getElems.map (·.raw)) |>.getD #[]
    withBvSimpContext userDisch args fun ctx simprocs simpDischarge => do
      let sideGoals ← IO.mkRef #[]
      let steps ← IO.mkRef 0
      let cfg : BvExecConfig := { ctx, simprocs, simpDischarge, disch, sideGoals, steps, split }
      let g ← toBvWP (← getMainGoal)
      let mains ← bvWalk cfg g
      if (← cfg.steps.get) == 0 then
        let tgt ← instantiateMVars (← g.getType)
        throwError "roof_bv_exec: nothing to execute at{indentExpr tgt}"
      replaceMainGoal (mains ++ (← cfg.sideGoals.get)).toList

end
