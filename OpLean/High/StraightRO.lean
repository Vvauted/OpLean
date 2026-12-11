/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.Lowering
public import OpLean.Lang.WorkgroupSem

/-!
# Straight-line read-only evaluator (`OpLean.High.StraightRO`)

`execStraightRO` evaluates a straight-line `GStmt` block built from read-only atomic
instructions (`IsStraightRO`: `skip`, `seq`, scalar ALU, `s_load`, VALU, global / LDS loads,
`ds_swizzle`, `v_wmma`); such blocks never modify `hbm`, `lds` or `kernarg`
(`execStraightRO_preserves_shared`). Moved here from `MultiWaveMatrixRefinement` so that the
single-wave and workgroup refinement layers (`Refinement`) can use it; the lifters into
`BvGStmtWP` / `BvWgGStmtWP` are in `Refinement`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

/-- Pure functional evaluator for straight-line read-only `GStmt` sequences (`hbm`/`lds`/`kernarg`
are never modified). -/
def execStraightRO {W : Nat} : GStmt → BvWaveState W → BvWaveState W
  | .skip, st => st
  | .seq a b, st => execStraightRO b (execStraightRO a st)
  | s, st =>
      match compileAtomicInstr? s with
      | some ins => execBvInstr ins st
      | none => st

/-- Boolean recognizer for straight-line read-only `GStmt` blocks (`skip`, `seq`, and read-only
atomic instructions preserving `hbm`, `lds`, and `kernarg`). -/
def IsStraightRO : GStmt → Bool
  | .skip => true
  | .seq a b => IsStraightRO a && IsStraightRO b
  | .letScalar .. | .sLoad .. | .valu .. | .valuOp .. | .globalLoad .. | .ldsRead .. | .dsSwizzle .. | .wmma .. => true
  | _ => false

@[simp] theorem execStraightRO_skip {W : Nat} (st : BvWaveState W) :
    execStraightRO .skip st = st := rfl

@[simp] theorem execStraightRO_seq {W : Nat} (a b : GStmt) (st : BvWaveState W) :
    execStraightRO (.seq a b) st = execStraightRO b (execStraightRO a st) := rfl

@[simp] theorem execStraightRO_letScalar_mov {W : Nat} (dst s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst .mov s0 s1) st = execBvInstr (.sMovB32 dst s0) st := rfl
@[simp] theorem execStraightRO_letScalar_add {W : Nat} (dst s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst .add s0 s1) st = execBvInstr (.sAddU32 dst s0 s1) st := rfl
@[simp] theorem execStraightRO_letScalar_sub {W : Nat} (dst s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst .sub s0 s1) st = execBvInstr (.sSubU32 dst s0 s1) st := rfl
@[simp] theorem execStraightRO_letScalar_cmpLt {W : Nat} (dst s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst .cmpLt s0 s1) st = execBvInstr (.sCmpLtU32 s0 s1) st := rfl
@[simp] theorem execStraightRO_letScalar_mul {W : Nat} (dst s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst .mul s0 s1) st = execBvInstr (.sMulI32 dst s0 s1) st := rfl
@[simp] theorem execStraightRO_letScalar_shl {W : Nat} (dst imm s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst (.shl imm) s0 s1) st = execBvInstr (.sLshlB32 dst s0 imm) st := rfl
@[simp] theorem execStraightRO_letScalar_addImm {W : Nat} (dst imm s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst (.addImm imm) s0 s1) st = execBvInstr (.sAddImmU32 dst s0 imm) st := rfl
@[simp] theorem execStraightRO_letScalar_movk {W : Nat} (dst imm s0 s1 : Nat) (st : BvWaveState W) :
    execStraightRO (.letScalar dst (.movk imm) s0 s1) st = execBvInstr (.sMovkI32 dst imm) st := rfl
@[simp] theorem execStraightRO_sLoad {W : Nat} (sdst count sbase offset : Nat) (st : BvWaveState W) :
    execStraightRO (.sLoad sdst count sbase offset) st = execBvInstr (.sLoad count sdst sbase offset) st := rfl
@[simp] theorem execStraightRO_valu {W : Nat} (dst : GRegSpan) (op : GValuOp) (srcs : List GRegSpan)
    (k : Nat) (st : BvWaveState W) :
    execStraightRO (.valu dst op srcs k) st = execBvInstr (.vAlu op dst srcs) st := rfl
@[simp] theorem execStraightRO_valuOp {W : Nat} (dst : GRegSpan) (op : GValuOp) (srcs : List GValuSrc)
    (k : Nat) (st : BvWaveState W) :
    execStraightRO (.valuOp dst op srcs k) st = execBvInstr (.vAluOp op dst srcs) st := rfl
@[simp] theorem execStraightRO_globalLoad {W : Nat} (dst : GRegSpan) (vaddr saddr off : Nat)
    (w : GWidth) (tx el : Nat) (st : BvWaveState W) :
    execStraightRO (.globalLoad dst vaddr saddr off w tx el) st =
      execBvInstr (.globalLoad w dst vaddr saddr off) st := rfl
@[simp] theorem execStraightRO_ldsRead {W : Nat} (dst : GRegSpan) (addr off : Nat)
    (w : GWidth) (sw : GSwizzle) (rep : Nat) (st : BvWaveState W) :
    execStraightRO (.ldsRead dst addr off w sw rep) st = execBvInstr (.dsRead w dst addr off) st := rfl
@[simp] theorem execStraightRO_dsSwizzle {W : Nat} (dst : GRegSpan) (srcVgpr off : Nat)
    (st : BvWaveState W) :
    execStraightRO (.dsSwizzle dst srcVgpr off) st = execBvInstr (.dsSwizzle dst srcVgpr off) st := rfl
@[simp] theorem execStraightRO_wmma {W : Nat} (dst sA sB sC : GRegSpan) (k l n : Nat) (m : String)
    (st : BvWaveState W) :
    execStraightRO (.wmma dst sA sB sC k l n m) st = execBvInstr (.vWmma m dst sA sB sC) st := rfl

omit [OpLean.Lang.HwFp] in
lemma bvLoadKernargs_shared_eq {W : Nat} (st : BvWaveState W) (sdst count sbase offset : Nat) :
    (bvLoadKernargs st sdst count sbase offset).hbm = st.hbm ∧
    (bvLoadKernargs st sdst count sbase offset).lds = st.lds ∧
    (bvLoadKernargs st sdst count sbase offset).kernarg = st.kernarg := by
  unfold bvLoadKernargs
  dsimp only
  suffices h : ∀ (b : Nat) (ds : List Nat) (cur : BvWaveState W),
      (ds.foldl (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (st.kernarg (b + 4 * d)) }) cur).hbm = cur.hbm ∧
      (ds.foldl (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (st.kernarg (b + 4 * d)) }) cur).lds = cur.lds ∧
      (ds.foldl (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (st.kernarg (b + 4 * d)) }) cur).kernarg = cur.kernarg from
    h ((bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + offset) (List.range count) st
  intro b ds cur
  induction ds generalizing cur with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons d rest ih => exact ih _

omit [OpLean.Lang.HwFp] in
lemma bvWriteSpanDwords_shared_eq {W : Nat} (st : BvWaveState W) (sp : GRegSpan)
    (count : Nat) (vals : Fin W → Nat → BitVec 32) :
    (bvWriteSpanDwords st sp count vals).hbm = st.hbm ∧
    (bvWriteSpanDwords st sp count vals).lds = st.lds ∧
    (bvWriteSpanDwords st sp count vals).kernarg = st.kernarg := by
  unfold bvWriteSpanDwords
  suffices h : ∀ (ds : List Nat) (cur : BvWaveState W),
      (ds.foldl (fun cur d => match sp.kind with
        | .vgpr => { cur with vgprs := bvSetLaneReg cur.vgprs (sp.base + d) (fun l => vals l d) }
        | .agpr => { cur with agprs := bvSetLaneReg cur.agprs (sp.base + d) (fun l => vals l d) }
        | .sgpr => let sv := if hW : 0 < W then vals ⟨0, hW⟩ d else 0#32
          { cur with sgprs := bvSetIdx cur.sgprs (sp.base + d) sv }) cur).hbm = cur.hbm ∧
      (ds.foldl (fun cur d => match sp.kind with
        | .vgpr => { cur with vgprs := bvSetLaneReg cur.vgprs (sp.base + d) (fun l => vals l d) }
        | .agpr => { cur with agprs := bvSetLaneReg cur.agprs (sp.base + d) (fun l => vals l d) }
        | .sgpr => let sv := if hW : 0 < W then vals ⟨0, hW⟩ d else 0#32
          { cur with sgprs := bvSetIdx cur.sgprs (sp.base + d) sv }) cur).lds = cur.lds ∧
      (ds.foldl (fun cur d => match sp.kind with
        | .vgpr => { cur with vgprs := bvSetLaneReg cur.vgprs (sp.base + d) (fun l => vals l d) }
        | .agpr => { cur with agprs := bvSetLaneReg cur.agprs (sp.base + d) (fun l => vals l d) }
        | .sgpr => let sv := if hW : 0 < W then vals ⟨0, hW⟩ d else 0#32
          { cur with sgprs := bvSetIdx cur.sgprs (sp.base + d) sv }) cur).kernarg = cur.kernarg from
    h (List.range count) st
  intro ds cur
  induction ds generalizing cur with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons d rest ih =>
      cases hkd : sp.kind <;> simp only [hkd] at ih ⊢ <;> exact ih _

theorem execBvInstr_wmma_ro {W : Nat} (m : String) (vdst srcA srcB accSrc : GRegSpan)
    (st : BvWaveState W) :
    (execBvInstr (.vWmma m vdst srcA srcB accSrc) st).hbm = st.hbm ∧
    (execBvInstr (.vWmma m vdst srcA srcB accSrc) st).lds = st.lds ∧
    (execBvInstr (.vWmma m vdst srcA srcB accSrc) st).kernarg = st.kernarg := by
  dsimp only [execBvInstr, execWmma16x16x16Bf16]
  split
  · exact bvWriteSpanDwords_shared_eq st vdst 8 _
  · exact ⟨rfl, rfl, rfl⟩

theorem isStraightRO_atomic_spec {W : Nat} (s : GStmt) (hro : IsStraightRO s = true)
    (hns : ∀ a b, s ≠ .seq a b) (hnsk : s ≠ .skip) :
    ∃ op ins, s.atomicSbOp? = some op ∧ compileAtomicInstr? s = some ins ∧
      ∀ st : BvWaveState W,
        (execBvInstr ins st).hbm = st.hbm ∧
        (execBvInstr ins st).lds = st.lds ∧
        (execBvInstr ins st).kernarg = st.kernarg := by
  cases s with
  | skip => exact absurd rfl hnsk
  | seq a b => exact absurd rfl (hns a b)
  | letScalar dst op src0 src1 =>
      cases op <;> exact ⟨_, _, rfl, rfl, fun _ => ⟨rfl, rfl, rfl⟩⟩
  | sLoad sdst count sbase offset =>
      exact ⟨_, _, rfl, rfl, fun st => bvLoadKernargs_shared_eq st sdst count sbase offset⟩
  | valu _ _ _ _ => exact ⟨_, _, rfl, rfl, fun st => bvWriteSpanDwords_shared_eq st _ 1 _⟩
  | valuOp _ _ _ _ => exact ⟨_, _, rfl, rfl, fun st => bvWriteSpanDwords_shared_eq st _ 1 _⟩
  | globalLoad _ _ _ _ _ _ _ => exact ⟨_, _, rfl, rfl, fun st => bvWriteSpanDwords_shared_eq st _ _ _⟩
  | ldsRead _ _ _ _ _ _ => exact ⟨_, _, rfl, rfl, fun st => bvWriteSpanDwords_shared_eq st _ _ _⟩
  | dsSwizzle _ _ _ => exact ⟨_, _, rfl, rfl, fun st => bvWriteSpanDwords_shared_eq st _ 1 _⟩
  | wmma dst srcA srcB accSrc _ _ _ m =>
      exact ⟨_, _, rfl, rfl, fun st => execBvInstr_wmma_ro m dst srcA srcB accSrc st⟩
  | _ => simp [IsStraightRO] at hro

theorem execStraightRO_preserves_shared {W : Nat} :
    ∀ {s : GStmt} (_ : IsStraightRO s = true) (st : BvWaveState W),
      (execStraightRO s st).hbm = st.hbm ∧
      (execStraightRO s st).lds = st.lds ∧
      (execStraightRO s st).kernarg = st.kernarg
  | .skip, _, _ => ⟨rfl, rfl, rfl⟩
  | .seq a b, hro, st => by
      simp only [IsStraightRO, Bool.and_eq_true] at hro
      have ha := execStraightRO_preserves_shared hro.1 st
      have hb := execStraightRO_preserves_shared hro.2 (execStraightRO a st)
      exact ⟨hb.1.trans ha.1, hb.2.1.trans ha.2.1, hb.2.2.trans ha.2.2⟩
  | .letScalar dst op src0 src1, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.letScalar dst op src0 src1) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .sLoad a b c d, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.sLoad a b c d) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .valu a b c d, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.valu a b c d) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .valuOp a b c d, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.valuOp a b c d) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .globalLoad a b c d e f g, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.globalLoad a b c d e f g) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .ldsRead a b c d e f, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.ldsRead a b c d e f) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .dsSwizzle a b c, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.dsSwizzle a b c) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .wmma a b c d e f g h, hro, st => by
      have ⟨_, ins, _, hins, hr⟩ := isStraightRO_atomic_spec (W := W) (.wmma a b c d e f g h) hro
        (fun _ _ h => nomatch h) (fun h => nomatch h)
      simpa [execStraightRO, hins] using hr st
  | .comment _, hro, _ | .mfma .., hro, _ | .hbmLoad .., hro, _ | .hbmLoadToLds .., hro, _
  | .hbmStore .., hro, _ | .globalStore .., hro, _ | .ldsWrite .., hro, _
  | .waitVm _, hro, _ | .waitLgkm _, hro, _ | .waitBoth .., hro, _ | .waitVs _, hro, _
  | .barrier, hro, _ | .ifScalar .., hro, _ | .predSplit .., hro, _
  | .forRange .., hro, _ | .pingPong .., hro, _ | .ctaGrid .., hro, _ | .call .., hro, _ => by
      simp [IsStraightRO] at hro

omit [OpLean.Lang.HwFp] in
theorem waveView_with_waves_eq {NW W : Nat} (st : BvWorkgroupState NW W)
    (f : Fin NW → BvWaveState W)
    (hh : ∀ w, (f w).hbm = st.hbm) (hl : ∀ w, (f w).lds = st.lds) (hk : ∀ w, (f w).kernarg = st.kernarg)
    (w : Fin NW) :
    waveView ({ hbm := st.hbm, lds := st.lds, kernarg := st.kernarg, waves := fun w' => privOfWaveState (f w') } : BvWorkgroupState NW W) w = f w := by
  have hh' := hh w; have hl' := hl w; have hk' := hk w
  cases hfw : f w with
  | mk hbm lds ka sg vg ag scc =>
      simp only [waveView, privOfWaveState, hfw] at hh' hl' hk' ⊢
      simp only [hh', hl', hk']

omit [OpLean.Lang.HwFp] in
@[simp] lemma waves_privOf_sgprs {NW W : Nat} (hb : BitVec 64 → BitVec 32)
    (ld ka : Nat → BitVec 32) (f : Fin NW → BvWaveState W) (w : Fin NW) :
    (({ hbm := hb, lds := ld, kernarg := ka, waves := fun w' => privOfWaveState (f w') } : BvWorkgroupState NW W).waves w).sgprs =
      (f w).sgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] lemma waves_privOf_vgprs {NW W : Nat} (hb : BitVec 64 → BitVec 32)
    (ld ka : Nat → BitVec 32) (f : Fin NW → BvWaveState W) (w : Fin NW) :
    (({ hbm := hb, lds := ld, kernarg := ka, waves := fun w' => privOfWaveState (f w') } : BvWorkgroupState NW W).waves w).vgprs =
      (f w).vgprs := rfl

end OpLean.High
