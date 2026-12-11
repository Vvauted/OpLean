/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MatrixRefinement

/-!
# Cooperative Multi-Wave Double-Buffered Matrix Refinement (`OpLean.High.MultiWaveMatrixRefinement`)

Converges structured multi-wave `WorkgroupSem` (`BvWgExec`, `BvWgGStmtWP.pingPong`,
`ldsWriteAtomic`, `hbmWriteAtomic`) with double-buffered XOR-swizzled RDNA3 Wave32 WMMA matrix
semantics (`HMatrixExecWP`, `wmmaStep_nat_acc`):
* **Per-Wave & Cooperative State (`HWgMatrixState`, `HWgMatrixMatchesBv`)**: shared `hbm`, `lds`,
  2D workgroup coordinates `(wgX, wgY)`, kernarg `ptrs`/`u32s`, uniform `pingPong` counters, and
  per-wave private registers `vregs : Fin NW → Fin 32 → Nat → BitVec 32`.
* **Disjoint Ownership Across `NW!` Wave Schedules**:
  - Cooperative `stageToSmem`: wave `w` writes XOR-swizzled slice `[stageOff + 512*w, stageOff + 512*(w+1))`
    disjointly via `BvWgGStmtWP.ldsWriteAtomic`.
  - Cooperative `loadFromSmem`: wave `w` reads the slice selected by `SmemWaveSel` (`waveRow`/`waveCol`).
  - Multi-wave `storeMatrixTile`: wave `w` writes its assigned `16×16` FP32 output tile into HBM
    disjointly across all `w₁ ≠ w₂ : Fin NW` via `BvWgGStmtWP.hbmWriteAtomic`.
* **Zero-Touch End-to-End Theorem (`lowerHKernel_wgMatrix_refines_bvWgExec_wp`)**: lifts high-level
  `HWgMatrixExecWP hk NW hk.body initHst Q` directly to compiled `BvWgExec` hardware execution.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Pure Straight-Line Read-Only Workgroup Lifter & BitVec Utilities
-- ===========================================================================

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

theorem bvWgGStmtWP_lift_ro_atom {NW W : Nat} (s : GStmt) (hro : IsStraightRO s = true)
    (hns : ∀ a b, s ≠ .seq a b) (hnsk : s ≠ .skip)
    (hExec : ∀ st : BvWaveState W, ∀ ins, compileAtomicInstr? s = some ins →
      execStraightRO s st = execBvInstr ins st)
    (st : BvWorkgroupState NW W) :
    BvWgGStmtWP s st
      (fun stF => stF = { st with waves := fun w => privOfWaveState (execStraightRO s (waveView st w)) }) := by
  obtain ⟨op, ins, hop, hins, hr⟩ := isStraightRO_atomic_spec (W := W) s hro hns hnsk
  refine .readOnlyAtomic st (fun w ws => ws = execBvInstr ins (waveView st w)) hop hins
    (fun w => .atomic (waveView st w) hop hins ⟨rfl, (hr _).1, (hr _).2.1⟩)
    (fun stepOut hOut _ _ => by
      cases st
      congr 1; funext w; rw [hOut w, ← hExec (waveView _ w) ins hins])

/-- Lift ANY straight-line read-only `GStmt` directly into schedule-universal `BvWgGStmtWP`. -/
theorem bvWgGStmtWP_lift_ro {NW W : Nat} :
    ∀ {s : GStmt} (_ : IsStraightRO s = true) (st : BvWorkgroupState NW W),
      BvWgGStmtWP s st
        (fun stF => stF = { st with waves := fun w => privOfWaveState (execStraightRO s (waveView st w)) })
  | .skip, _, st => by
      apply BvWgGStmtWP.skip st
      cases st; rfl
  | .seq a b, hro, st => by
      simp only [IsStraightRO, Bool.and_eq_true] at hro
      refine .seq _ _ (bvWgGStmtWP_lift_ro hro.1 st) ?_
      intro st1 h1; subst h1
      refine .mono (bvWgGStmtWP_lift_ro hro.2 _) ?_
      intro st2 h2; subst h2
      have hsh := fun w => execStraightRO_preserves_shared hro.1 (waveView st w)
      have hsh1 : ∀ w, (execStraightRO a (waveView st w)).hbm = st.hbm := fun w => (hsh w).1
      have hsh2 : ∀ w, (execStraightRO a (waveView st w)).lds = st.lds := fun w => (hsh w).2.1
      have hsh3 : ∀ w, (execStraightRO a (waveView st w)).kernarg = st.kernarg := fun w => (hsh w).2.2
      congr 1
      funext w
      simp only [execStraightRO_seq, waveView_with_waves_eq st _ hsh1 hsh2 hsh3 w]
  | .letScalar a b c d, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.letScalar a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .sLoad a b c d, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.sLoad a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .valu a b c d, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.valu a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .valuOp a b c d, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.valuOp a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .globalLoad a b c d e f g, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.globalLoad a b c d e f g) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .ldsRead a b c d e f, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.ldsRead a b c d e f) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .dsSwizzle a b c, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.dsSwizzle a b c) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .wmma a b c d e f g h, hro, st =>
      bvWgGStmtWP_lift_ro_atom (.wmma a b c d e f g h) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .comment _, hro, _ | .mfma .., hro, _ | .hbmLoad .., hro, _ | .hbmLoadToLds .., hro, _
  | .hbmStore .., hro, _ | .globalStore .., hro, _ | .ldsWrite .., hro, _
  | .waitVm _, hro, _ | .waitLgkm _, hro, _ | .waitBoth .., hro, _ | .waitVs _, hro, _
  | .barrier, hro, _ | .ifScalar .., hro, _ | .predSplit .., hro, _
  | .forRange .., hro, _ | .pingPong .., hro, _ | .ctaGrid .., hro, _ | .call .., hro, _ => by
      simp [IsStraightRO] at hro

lemma bvWgGStmtWP_seq_ro2 {NW : Nat} (a b c : GStmt)
    (ha : IsStraightRO a = true) (hb : IsStraightRO b = true)
    (bv₀ : BvWorkgroupState NW 32) {Q : BvWorkgroupState NW 32 → Prop} :
    (∀ bvF : BvWorkgroupState NW 32,
      (∀ w : Fin NW,
        (bvF.waves w).sgprs = (execStraightRO (.seq a b) (waveView bv₀ w)).sgprs ∧
        (bvF.waves w).vgprs = (execStraightRO (.seq a b) (waveView bv₀ w)).vgprs) →
      bvF.hbm = bv₀.hbm → bvF.lds = bv₀.lds → bvF.kernarg = bv₀.kernarg →
      BvWgGStmtWP c bvF Q) →
    BvWgGStmtWP (.seq a (.seq b c)) bv₀ Q := by
  intro hc
  refine .seq _ _ (bvWgGStmtWP_lift_ro ha bv₀) ?_
  intro bv1 hbv1; subst hbv1
  refine .seq _ _ (bvWgGStmtWP_lift_ro hb _) ?_
  intro bv2 hbv2; subst hbv2
  let bv1St : BvWorkgroupState NW 32 :=
    { bv₀ with waves := fun w => privOfWaveState (execStraightRO a (waveView bv₀ w)) }
  have hShA := fun w => execStraightRO_preserves_shared ha (waveView bv₀ w)
  have hView1 : ∀ w : Fin NW, waveView bv1St w = execStraightRO a (waveView bv₀ w) :=
    waveView_with_waves_eq bv₀ _ (fun w => (hShA w).1) (fun w => (hShA w).2.1) (fun w => (hShA w).2.2)
  refine hc { bv1St with waves := fun w => privOfWaveState (execStraightRO b (waveView bv1St w)) }
    (fun w => by
      dsimp only [waves_privOf_sgprs, waves_privOf_vgprs, privOfWaveState]
      rw [hView1 w, execStraightRO_seq]
      exact ⟨rfl, rfl⟩)
    rfl rfl rfl

omit [OpLean.Lang.HwFp] in
lemma bv32_lane_w_split {w l : Nat} (hw : w < 2 ^ 27) (hl : l < 32) :
    (BitVec.ofNat 32 (w * 32 + l) >>> ((BitVec.ofNat 32 5).toNat &&& 31) = BitVec.ofNat 32 w) ∧
    ((BitVec.ofNat 32 31 &&& BitVec.ofNat 32 (w * 32 + l)) = BitVec.ofNat 32 l) := by
  have hlt : w * 32 + l < 2 ^ 32 := by omega
  have hwlt : w < 2 ^ 32 := by omega
  have hllt : l < 2 ^ 32 := by omega
  have h5 : (BitVec.ofNat 32 5).toNat &&& 31 = 5 := by decide
  constructor
  · apply BitVec.eq_of_toNat_eq
    rw [h5, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt hwlt, Nat.shiftRight_eq_div_pow,
      show (2 ^ 5 : Nat) = 32 by decide, Nat.mul_comm w 32,
      Nat.mul_add_div (by omega : 0 < 32), Nat.div_eq_of_lt hl, Nat.add_zero]
  · apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by decide : 31 < 2 ^ 32), Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt hllt,
      Nat.and_comm, show (31 : Nat) = 2 ^ 5 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod,
      Nat.mul_comm w 32, Nat.mul_add_mod, Nat.mod_eq_of_lt hl]

omit [OpLean.Lang.HwFp] in
lemma pow2_props_le16 :
    ∀ d : Fin 17, isPow2Bool d.val = true →
      2 ^ Nat.log2 d.val = d.val ∧ Nat.log2 d.val ≤ 4 ∧
      (∀ w : Fin 17,
        (BitVec.ofNat 32 w.val >>> ((Nat.log2 d.val) &&& 31) = BitVec.ofNat 32 (w.val / d.val)) ∧
        (BitVec.ofNat 32 (d.val - 1) &&& BitVec.ofNat 32 w.val = BitVec.ofNat 32 (w.val % d.val))) := by
  decide

omit [OpLean.Lang.HwFp] in
lemma bv32_ofNat_shl_eq {x k : Nat} (hk : k < 32) :
    (BitVec.ofNat 32 x <<< ((BitVec.ofNat 32 k).toNat &&& 31)) = BitVec.ofNat 32 (x * 2 ^ k) := by
  have hk2 : k < 2 ^ 32 := lt_trans hk (by decide)
  have hMod : (BitVec.ofNat 32 k).toNat &&& 31 = k := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk2]
    have ha := Nat.and_two_pow_sub_one_eq_mod k 5
    rw [show 2 ^ 5 - 1 = 31 by decide, Nat.mod_eq_of_lt hk] at ha
    exact ha
  rw [hMod, bv_shl_eq_mul_pow _ hk, ← BitVec.ofNat_mul]

omit [OpLean.Lang.HwFp] in
lemma bv32_shl_nat_eq {x k : Nat} (hk : k < 32) :
    (BitVec.ofNat 32 x <<< (k &&& 31)) = BitVec.ofNat 32 (x * 2 ^ k) := by
  have ha := Nat.and_two_pow_sub_one_eq_mod k 5
  rw [show 2 ^ 5 - 1 = 31 by decide, Nat.mod_eq_of_lt hk] at ha
  rw [ha, bv_shl_eq_mul_pow _ hk, ← BitVec.ofNat_mul]

omit [OpLean.Lang.HwFp] in
lemma bv32_ofNat_shr_lt {x k : Nat} (hx : x < 2 ^ 32) (hk : k < 32) :
    (BitVec.ofNat 32 x >>> ((BitVec.ofNat 32 k).toNat &&& 31)) = BitVec.ofNat 32 (x >>> k) := by
  have hk2 : k < 2 ^ 32 := lt_trans hk (by decide)
  have hMod : (BitVec.ofNat 32 k).toNat &&& 31 = k := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk2]
    have ha := Nat.and_two_pow_sub_one_eq_mod k 5
    rw [show 2 ^ 5 - 1 = 31 by decide, Nat.mod_eq_of_lt hk] at ha
    exact ha
  rw [hMod]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx,
    Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.shiftRight_le x k) hx)]

omit [OpLean.Lang.HwFp] in
lemma bv32_ofNat_and_lt {m x : Nat} (hm : m < 2 ^ 32) (hx : x < 2 ^ 32) :
    (BitVec.ofNat 32 m &&& BitVec.ofNat 32 x) = BitVec.ofNat 32 (m &&& x) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_and, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hm, Nat.mod_eq_of_lt hx,
    Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt Nat.and_le_left hm)]

omit [OpLean.Lang.HwFp] in
lemma fin32_l_decomp :
    ∀ l : Fin 32,
      ((BitVec.ofNat 32 l.val >>> ((1#32).toNat &&& 31)) = BitVec.ofNat 32 (l.val / 2)) ∧
      ((BitVec.ofNat 32 l.val &&& 1#32) <<< ((4#32).toNat &&& 31) = BitVec.ofNat 32 ((l.val % 2) * 16)) ∧
      ((BitVec.ofNat 32 l.val >>> ((4#32).toNat &&& 31)) = BitVec.ofNat 32 (l.val / 16)) ∧
      ((15#32 &&& BitVec.ofNat 32 l.val) = BitVec.ofNat 32 (l.val % 16)) := by
  decide

-- ===========================================================================
-- 2. Cooperative Multi-Wave Matrix Semantics, Well-Formedness & HBM/LDS Helpers
-- ===========================================================================

/-- Evaluates the slice index selected by `waveSel` for wave `w : Nat`. -/
@[inline] def evalSmemWaveSel (w : Nat) : SmemWaveSel → Nat
  | .single => 0
  | .waveRow colShift stride bias => (w >>> colShift) * stride + bias
  | .waveCol colMask stride bias => (w &&& colMask) * stride + bias

/-- Sub-tile Y index `(waveRowsPerWave * (w / waveRowDiv) + subTileRow)` inside the CTA output tile. -/
@[inline] def waveGridRow (w : Nat) (lay : MatrixTileSpec) : Nat :=
  lay.waveRowsPerWave * (w / lay.waveRowDiv) + lay.subTileRow

/-- Sub-tile X index `(waveColsPerWave * (w % waveRowDiv) + subTileCol)` inside the CTA output tile. -/
@[inline] def waveGridCol (w : Nat) (lay : MatrixTileSpec) : Nat :=
  lay.waveColsPerWave * (w % lay.waveRowDiv) + lay.subTileCol

/-- Pure cooperative multi-wave XOR-swizzled LDS write (`stageToSmem`) covering disjoint 512B
slices `[stageOff + 512*w, stageOff + 512*(w+1))` across all `w : Fin NW`. -/
def stageToSmemWgLds (NW : Nat) (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin NW → Fin 32 → Nat → BitVec 32) : Nat → BitVec 32 :=
  (List.finRange NW).foldl
    (fun curW w => stageToSmemLds curW (stageOff + 512 * w.val) (srcVals w))
    lds0

omit [OpLean.Lang.HwFp] in
theorem stageToSmemWgLds_outside (NW : Nat) (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin NW → Fin 32 → Nat → BitVec 32) {a : Nat}
    (hout : a < stageOff ∨ stageOff + 512 * NW ≤ a) :
    stageToSmemWgLds NW lds0 stageOff srcVals a = lds0 a := by
  unfold stageToSmemWgLds
  suffices h : ∀ (xs : List (Fin NW)) (cur : Nat → BitVec 32),
      (∀ w ∈ xs, a < stageOff + 512 * w.val ∨ stageOff + 512 * w.val + 512 ≤ a) →
      xs.foldl (fun c w => stageToSmemLds c (stageOff + 512 * w.val) (srcVals w)) cur a = cur a by
    apply h (List.finRange NW) lds0
    intro w _
    have := w.isLt
    rcases hout with hlt | hge
    · left; omega
    · right; omega
  intro xs cur hDisj
  induction xs generalizing cur with
  | nil => rfl
  | cons x rest ih =>
      simp only [List.foldl_cons]
      rw [ih _ (fun w hw => hDisj w (List.mem_cons_of_mem x hw)),
          stageToSmemLds_outside _ _ _ (hDisj x List.mem_cons_self)]

omit [OpLean.Lang.HwFp] in
theorem stageToSmemWgLds_read_frag (NW : Nat) (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin NW → Fin 32 → Nat → BitVec 32) (w : Fin NW) (hb : Nat) (l : Fin 32)
    {d : Nat} (hd : d < 4) :
    stageToSmemWgLds NW lds0 stageOff srcVals
      (stageOff + 512 * w.val + matSmemFragOff hb l + 4 * d) =
      srcVals w ⟨2 * (l.val % 16) + hb % 2, by omega⟩ d := by
  let addr := stageOff + 512 * w.val + matSmemFragOff hb l + 4 * d
  have hOffLt : matSmemFragOff hb l + 4 * d < 512 := by
    have hlt16 : l.val % 16 < 16 := Nat.mod_lt l.val (by omega)
    have hx : (hb % 2) ^^^ ((l.val % 16) % 2) < 2 := by
      rcases Nat.mod_two_eq_zero_or_one hb with h1 | h1 <;>
        rcases Nat.mod_two_eq_zero_or_one (l.val % 16) with h2 | h2 <;>
        simp [h1, h2]
    simp only [matSmemFragOff]
    omega
  have hOut : ∀ w' : Fin NW, w' ≠ w →
      addr < stageOff + 512 * w'.val ∨ stageOff + 512 * w'.val + 512 ≤ addr := by
    intro w' hne
    have : w'.val ≠ w.val := fun heq => hne (Fin.ext heq)
    rcases lt_or_gt_of_ne this with hlt | hgt
    · right; dsimp only [addr]; omega
    · left; dsimp only [addr]; omega
  unfold stageToSmemWgLds
  suffices h : ∀ (xs : List (Fin NW)) (cur : Nat → BitVec 32),
      xs.Nodup → w ∈ xs →
      xs.foldl (fun c w' => stageToSmemLds c (stageOff + 512 * w'.val) (srcVals w')) cur addr =
        srcVals w ⟨2 * (l.val % 16) + hb % 2, by omega⟩ d by
    exact h (List.finRange NW) lds0 (List.nodup_finRange NW) (List.mem_finRange w)
  intro xs cur hnd hmem
  induction xs generalizing cur with
  | nil => simp at hmem
  | cons x rest ih =>
      have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
      simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
      rcases hmem with rfl | hr
      · suffices hrest : ∀ (ys : List (Fin NW)) (c0 : Nat → BitVec 32),
            w ∉ ys → ys.foldl (fun c w' => stageToSmemLds c (stageOff + 512 * w'.val) (srcVals w')) c0 addr = c0 addr by
          rw [hrest rest _ hxns]
          exact stageToSmemLds_read_frag cur (stageOff + 512 * w.val) (srcVals w) hb l hd
        intro ys c0 hny
        induction ys generalizing c0 with
        | nil => rfl
        | cons y yr ihy =>
            simp only [List.foldl_cons]
            rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy))]
            have hne : y ≠ w := fun heq => hny (heq ▸ List.mem_cons_self)
            exact stageToSmemLds_outside _ _ _ (hOut y hne)
      · exact ih _ hnr hr

/-- Global HBM byte offset for wave `w : Fin NW`, lane `l : Fin 32`, element `ele < 8`
inside a cooperative `storeMatrixTile`. -/
@[inline] def matStoreWgByteOff (wgX wgY NW ld ele : Nat) (lay : MatrixTileSpec)
    (w : Fin NW) (l : Fin 32) : Nat :=
  4 * ((16 * (NW * wgY + waveGridRow w.val lay) + wmmaRowOf l ele) * ld +
       (16 * (NW * wgX + waveGridCol w.val lay) + wmmaColOf l))

/-- One `.globalStore .b32` step across element `ele` for wave `w`. -/
def matStoreWgWaveEleHbm {NW : Nat} (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld ele : Nat) (lay : MatrixTileSpec) (w : Fin NW)
    (accVal : Fin 32 → BitVec 32) : BitVec 64 → BitVec 32 :=
  bvWriteLanesWidth .b32 hbm
    (fun l => ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld ele lay w l))
    (fun l _ => accVal l)

/-- Complete multi-wave HBM update for one cooperative `storeMatrixTile` (`ele = 0..7`, `w : Fin NW`). -/
def matStoreWgHbm (NW : Nat) (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (lay : MatrixTileSpec)
    (accVals : Fin NW → Fin 32 → Nat → BitVec 32) : BitVec 64 → BitVec 32 :=
  (List.range 8).foldl
    (fun cur ele =>
      (List.finRange NW).foldl
        (fun curW w => matStoreWgWaveEleHbm curW ptr wgX wgY ld ele lay w (fun l => accVals w l ele))
        cur)
    hbm

omit [OpLean.Lang.HwFp] in
lemma bv64_add_ofNat_inj_wg {base : BitVec 64} {a b : Nat}
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (heq : base + BitVec.ofNat 64 a = base + BitVec.ofNat 64 b) : a = b := by
  have hs : BitVec.ofNat 64 a = BitVec.ofNat 64 b := by
    have hsub := congrArg (fun x => x - base) heq
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using hsub
  have hto := congrArg BitVec.toNat hs
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hto
  exact hto

omit [OpLean.Lang.HwFp] in
lemma matStoreWgByteOff_inj (wgX wgY NW ld : Nat) (lay : MatrixTileSpec)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ ld)
    (hBound : ∀ w : Fin NW,
      4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * ld +
           (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave) (_hDivPos : 0 < lay.waveRowDiv)
    {e₁ e₂ : Nat} (he1 : e₁ < 8) (he2 : e₂ < 8)
    {w₁ w₂ : Fin NW} {l₁ l₂ : Fin 32}
    (heq : matStoreWgByteOff wgX wgY NW ld e₁ lay w₁ l₁ =
           matStoreWgByteOff wgX wgY NW ld e₂ lay w₂ l₂) :
    w₁ = w₂ ∧ e₁ = e₂ ∧ l₁ = l₂ := by
  simp only [matStoreWgByteOff, wmmaRowOf, wmmaColOf] at heq
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hcb1 := hColBound w₁; have hcb2 := hColBound w₂
  have hb1 := hBound w₁; have hb2 := hBound w₂
  have hColLt1 : 16 * (NW * wgX + waveGridCol w₁.val lay) + l₁.val % 16 < ld := by omega
  have hColLt2 : 16 * (NW * wgX + waveGridCol w₂.val lay) + l₂.val % 16 < ld := by omega
  have hRowEq :
      16 * (NW * wgY + waveGridRow w₁.val lay) + (2 * e₁ + l₁.val / 16) =
      16 * (NW * wgY + waveGridRow w₂.val lay) + (2 * e₂ + l₂.val / 16) := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with h12 | h21
    · have hmul := Nat.mul_le_mul_right ld h12
      rw [Nat.succ_mul] at hmul
      omega
    · have hmul := Nat.mul_le_mul_right ld h21
      rw [Nat.succ_mul] at hmul
      omega
  have hColEq :
      16 * (NW * wgX + waveGridCol w₁.val lay) + l₁.val % 16 =
      16 * (NW * wgX + waveGridCol w₂.val lay) + l₂.val % 16 := by
    rw [hRowEq] at heq
    omega
  have hWrowEq : waveGridRow w₁.val lay = waveGridRow w₂.val lay := by omega
  have hWcolEq : waveGridCol w₁.val lay = waveGridCol w₂.val lay := by omega
  have hDivEq : w₁.val / lay.waveRowDiv = w₂.val / lay.waveRowDiv := by
    simp only [waveGridRow] at hWrowEq
    exact Nat.mul_left_cancel hRowPos (by omega)
  have hModEq : w₁.val % lay.waveRowDiv = w₂.val % lay.waveRowDiv := by
    simp only [waveGridCol] at hWcolEq
    exact Nat.mul_left_cancel hColPos (by omega)
  have hwVal : w₁.val = w₂.val := by
    have hd1 := Nat.div_add_mod w₁.val lay.waveRowDiv
    have hd2 := Nat.div_add_mod w₂.val lay.waveRowDiv
    rw [← hd1, ← hd2, hDivEq, hModEq]
  have hwEq : w₁ = w₂ := Fin.ext hwVal
  have hE : e₁ = e₂ := by rw [hWrowEq] at hRowEq; omega
  have hLdiv : l₁.val / 16 = l₂.val / 16 := by rw [hWrowEq, hE] at hRowEq; omega
  have hLmod : l₁.val % 16 = l₂.val % 16 := by rw [hWcolEq] at hColEq; omega
  exact ⟨hwEq, hE, Fin.ext (by omega)⟩

omit [OpLean.Lang.HwFp] in
lemma matStoreWgWaveEleHbm_lt64 {wgX wgY NW ld ele : Nat} {lay : MatrixTileSpec}
    {w : Fin NW} (l : Fin 32) (hele : ele < 8)
    (hBound : 4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * ld +
                   (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32) :
    matStoreWgByteOff wgX wgY NW ld ele lay w l < 2 ^ 32 := by
  simp only [matStoreWgByteOff, wmmaRowOf, wmmaColOf]
  have hl := l.isLt
  have := Nat.mul_le_mul_right ld
    (show 16 * (NW * wgY + waveGridRow w.val lay) + (2 * ele + l.val / 16) ≤
      16 * (NW * wgY + waveGridRow w.val lay) + 16 by omega)
  omega

omit [OpLean.Lang.HwFp] in
theorem matStoreWgHbm_in_tile (NW : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (lay : MatrixTileSpec) (accVals : Fin NW → Fin 32 → Nat → BitVec 32)
    (hColBound : ∀ w : Fin NW, 16 * (NW * wgX + waveGridCol w.val lay) + 16 ≤ ld)
    (hBound : ∀ w : Fin NW,
      4 * ((16 * (NW * wgY + waveGridRow w.val lay) + 16) * ld +
           (16 * (NW * wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave) (hDivPos : 0 < lay.waveRowDiv)
    (w : Fin NW) {r c : Nat} (hr : r < 16) (hc : c < 16) :
    matStoreWgHbm NW hbmInit ptr wgX wgY ld lay accVals
      (ptr + BitVec.ofNat 64
        (4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * ld +
              (16 * (NW * wgX + waveGridCol w.val lay) + c)))) =
      accVals w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) := by
  let lTarget : Fin 32 := ⟨(r % 2) * 16 + c, by omega⟩
  let eleTarget : Nat := r / 2
  have hEleLt : eleTarget < 8 := by omega
  let targetOff : Nat :=
    4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * ld +
         (16 * (NW * wgX + waveGridCol w.val lay) + c))
  have hTargetEq : matStoreWgByteOff wgX wgY NW ld eleTarget lay w lTarget = targetOff := by
    simp only [matStoreWgByteOff, wmmaRowOf, wmmaColOf, lTarget, eleTarget, targetOff]
    have h1 : (r % 2 * 16 + c) / 16 = r % 2 := by omega
    have h2 : (r % 2 * 16 + c) % 16 = c := by omega
    have h3 : 2 * (r / 2) + r % 2 = r := by omega
    rw [h1, h2, h3]
  let targetAddr := ptr + BitVec.ofNat 64 targetOff
  have hOutWave : ∀ (cur : BitVec 64 → BitVec 32) (w' : Fin NW) (ele : Nat),
      ele < 8 → (w' ≠ w ∨ ele ≠ eleTarget) →
      matStoreWgWaveEleHbm cur ptr wgX wgY ld ele lay w' (fun l => accVals w' l ele) targetAddr =
        cur targetAddr := by
    intro cur w' ele hele hne
    simp only [matStoreWgWaveEleHbm, bvWriteLanesWidth_b32, bvWriteLanes]
    have hnone : (List.finRange 32).find? (fun l =>
        ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld ele lay w' l) == targetAddr) = none := by
      rw [List.find?_eq_none]
      intro l _ heq
      have heq' : ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld ele lay w' l) =
          ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld eleTarget lay w lTarget) := by
        simpa [targetAddr, hTargetEq] using heq
      have hOff1 := lt_trans (matStoreWgWaveEleHbm_lt64 l hele (hBound w')) (by decide : 2 ^ 32 < 2 ^ 64)
      have hOff2 := lt_trans (matStoreWgWaveEleHbm_lt64 lTarget hEleLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
      have hNatEq := bv64_add_ofNat_inj_wg hOff1 hOff2 heq'
      have hinj := matStoreWgByteOff_inj wgX wgY NW ld lay hColBound hBound hRowPos hColPos hDivPos
        hele hEleLt hNatEq
      rcases hne with hneW | hneE
      · exact hneW hinj.1
      · exact hneE hinj.2.1
    rw [hnone]
  have hInWave : ∀ (cur : BitVec 64 → BitVec 32),
      matStoreWgWaveEleHbm cur ptr wgX wgY ld eleTarget lay w (fun l => accVals w l eleTarget) targetAddr =
        accVals w lTarget eleTarget := by
    intro cur
    simp only [matStoreWgWaveEleHbm, bvWriteLanesWidth_b32, bvWriteLanes]
    have hmatch : ∀ l ∈ List.finRange 32,
        (ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld eleTarget lay w l) == targetAddr) = true →
        l = lTarget := by
      intro l _ heq
      have heq' : ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld eleTarget lay w l) =
          ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld eleTarget lay w lTarget) := by
        simpa [targetAddr, hTargetEq] using heq
      have hOff1 := lt_trans (matStoreWgWaveEleHbm_lt64 l hEleLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
      have hOff2 := lt_trans (matStoreWgWaveEleHbm_lt64 lTarget hEleLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
      have hNatEq := bv64_add_ofNat_inj_wg hOff1 hOff2 heq'
      exact (matStoreWgByteOff_inj wgX wgY NW ld lay hColBound hBound hRowPos hColPos hDivPos
        hEleLt hEleLt hNatEq).2.2
    cases hfind : (List.finRange 32).find? (fun l =>
        ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld eleTarget lay w l) == targetAddr) with
    | none =>
        exfalso
        have hfalse := (List.find?_eq_none.mp hfind) lTarget (List.mem_finRange lTarget)
        simp [targetAddr, hTargetEq] at hfalse
    | some lFound =>
        have hEqL := hmatch lFound (List.mem_of_find?_eq_some hfind) (by simpa using List.find?_some hfind)
        subst hEqL; rfl
  let waveFold := fun (cur : BitVec 64 → BitVec 32) (ele : Nat) =>
    (List.finRange NW).foldl
      (fun curW w' => matStoreWgWaveEleHbm curW ptr wgX wgY ld ele lay w' (fun l => accVals w' l ele))
      cur
  have hStepOther : ∀ ele < 8, ele ≠ eleTarget → ∀ cur, waveFold cur ele targetAddr = cur targetAddr := by
    intro ele hele hne cur
    suffices h : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
        ws.foldl (fun curW w' => matStoreWgWaveEleHbm curW ptr wgX wgY ld ele lay w' (fun l => accVals w' l ele)) c0 targetAddr = c0 targetAddr from
      h (List.finRange NW) cur
    intro ws c0
    induction ws generalizing c0 with
    | nil => rfl
    | cons x rest ih =>
        simp only [List.foldl_cons]
        rw [ih _, hOutWave c0 x ele hele (Or.inr hne)]
  have hStepHit : ∀ cur, waveFold cur eleTarget targetAddr = accVals w lTarget eleTarget := by
    intro cur
    suffices h : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
        ws.Nodup → w ∈ ws →
        ws.foldl (fun curW w' => matStoreWgWaveEleHbm curW ptr wgX wgY ld eleTarget lay w' (fun l => accVals w' l eleTarget)) c0 targetAddr =
          accVals w lTarget eleTarget from
      h (List.finRange NW) cur (List.nodup_finRange NW) (List.mem_finRange w)
    intro ws c0 hnd hmem
    induction ws generalizing c0 with
    | nil => simp at hmem
    | cons x rest ih =>
        have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
        simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
        rcases hmem with rfl | hr
        · suffices hrest : ∀ (ys : List (Fin NW)) (c1 : BitVec 64 → BitVec 32),
              w ∉ ys → ys.foldl (fun curW w' => matStoreWgWaveEleHbm curW ptr wgX wgY ld eleTarget lay w' (fun l => accVals w' l eleTarget)) c1 targetAddr = c1 targetAddr by
            rw [hrest rest _ hxns, hInWave c0]
          intro ys c1 hny
          induction ys generalizing c1 with
          | nil => rfl
          | cons y yr ihy =>
              simp only [List.foldl_cons]
              rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy))]
              exact hOutWave c1 y eleTarget hEleLt (Or.inl (fun heq => hny (heq ▸ List.mem_cons_self)))
        · exact ih _ hnr hr
  unfold matStoreWgHbm
  suffices hMain : ∀ (es : List Nat) (c0 : BitVec 64 → BitVec 32),
      es.Nodup → (∀ e ∈ es, e < 8) → eleTarget ∈ es →
      es.foldl waveFold c0 targetAddr = accVals w lTarget eleTarget by
    exact hMain (List.range 8) hbmInit List.nodup_range (fun e he => List.mem_range.mp he)
      (List.mem_range.mpr hEleLt)
  intro es c0 hnd hlt hmem
  induction es generalizing c0 with
  | nil => simp at hmem
  | cons x rest ih =>
      have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
      simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
      rcases hmem with rfl | hr
      · suffices hrest : ∀ (ys : List Nat) (c1 : BitVec 64 → BitVec 32),
            eleTarget ∉ ys → (∀ y ∈ ys, y < 8) →
            ys.foldl waveFold c1 targetAddr = c1 targetAddr by
          rw [hrest rest _ hxns (fun y hy => hlt y (List.mem_cons_of_mem _ hy)), hStepHit c0]
        intro ys c1 hny hylt
        induction ys generalizing c1 with
        | nil => rfl
        | cons y yr ihy =>
            simp only [List.foldl_cons]
            rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy)) (fun z hz => hylt z (List.mem_cons_of_mem y hz))]
            exact hStepOther y (hylt y List.mem_cons_self) (fun heq => hny (heq ▸ List.mem_cons_self)) c1
      · exact ih _ hnr (fun y hy => hlt y (List.mem_cons_of_mem x hy)) hr

omit [OpLean.Lang.HwFp] in
theorem matStoreWgHbm_outside (NW : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (lay : MatrixTileSpec) (accVals : Fin NW → Fin 32 → Nat → BitVec 32)
    (a : BitVec 64)
    (hout : ∀ w : Fin NW, ∀ r c : Nat, r < 16 → c < 16 →
      ptr + BitVec.ofNat 64
        (4 * ((16 * (NW * wgY + waveGridRow w.val lay) + r) * ld +
              (16 * (NW * wgX + waveGridCol w.val lay) + c))) ≠ a) :
    matStoreWgHbm NW hbmInit ptr wgX wgY ld lay accVals a = hbmInit a := by
  let waveFold := fun (cur : BitVec 64 → BitVec 32) (ele : Nat) =>
    (List.finRange NW).foldl
      (fun curW w => matStoreWgWaveEleHbm curW ptr wgX wgY ld ele lay w (fun l => accVals w l ele))
      cur
  have hWaveOut : ∀ cur (w : Fin NW) ele, ele < 8 →
      matStoreWgWaveEleHbm cur ptr wgX wgY ld ele lay w (fun l => accVals w l ele) a = cur a := by
    intro cur w ele hele
    simp only [matStoreWgWaveEleHbm, bvWriteLanesWidth_b32, bvWriteLanes]
    have hnone : (List.finRange 32).find? (fun l =>
        ptr + BitVec.ofNat 64 (matStoreWgByteOff wgX wgY NW ld ele lay w l) == a) = none := by
      rw [List.find?_eq_none]
      intro l _ heq
      simp only [beq_iff_eq] at heq
      apply hout w (wmmaRowOf l ele) (wmmaColOf l)
        (by simp [wmmaRowOf]; have := l.isLt; omega)
        (by simp [wmmaColOf]; exact Nat.mod_lt _ (by decide))
      simpa [matStoreWgByteOff] using heq
    rw [hnone]
  have hStep : ∀ cur ele, ele < 8 → waveFold cur ele a = cur a := by
    intro cur ele hele
    suffices h : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
        ws.foldl (fun curW w => matStoreWgWaveEleHbm curW ptr wgX wgY ld ele lay w (fun l => accVals w l ele)) c0 a = c0 a from
      h (List.finRange NW) cur
    intro ws c0
    induction ws generalizing c0 with
    | nil => rfl
    | cons x rest ih =>
        simp only [List.foldl_cons]
        rw [ih _, hWaveOut c0 x ele hele]
  unfold matStoreWgHbm
  suffices hMain : ∀ (es : List Nat) (c0 : BitVec 64 → BitVec 32),
      (∀ e ∈ es, e < 8) → es.foldl waveFold c0 a = c0 a by
    exact hMain (List.range 8) hbmInit (fun e he => List.mem_range.mp he)
  intro es c0 hlt
  induction es generalizing c0 with
  | nil => rfl
  | cons x rest ih =>
      simp only [List.foldl_cons]
      rw [ih _ (fun z hz => hlt z (List.mem_cons_of_mem x hz)), hStep c0 x (hlt x List.mem_cons_self)]

-- ---------------------------------------------------------------------------
-- Row-Batched Matrix HBM Helpers, `tileMapElem`, `tileRowReduce16`, `tilePackBf16ToSmem`
-- ---------------------------------------------------------------------------

/-- Evaluates the starting global row base for `loadMatrixTile` under `MatrixRowMode`. -/
@[inline] def evalMatrixRowBase (rm : MatrixRowMode) (isRowByWgY : Bool)
    (wgX wgY iterVal NW : Nat) (u32s : Nat → BitVec 32) : Nat :=
  match rm with
  | .byWg => 16 * (NW * (if isRowByWgY then wgY else wgX))
  | .batchedWgY hp => wgX * (u32s hp).toNat + 16 * (NW * wgY)
  | .batchedLoop hp => wgX * (u32s hp).toNat + 16 * (NW * iterVal)
  | .batchedZero hp => wgX * (u32s hp).toNat

/-- Generalized HBM tile byte offset parameterized by starting row `rowBase` and wave `rowSubTile`. -/
@[inline] def matTileRowByteOff (rowBase rowSubTile kTile ld : Nat) (l : Fin 32) : Nat :=
  2 * ((rowBase + 16 * rowSubTile + l.val / 2) * ld + (16 * kTile + 8 * (l.val % 2)))

omit [OpLean.Lang.HwFp] in
lemma matTileRowByteOff_byWg (wg rowSubTile kTile ld : Nat) (l : Fin 32) :
    matTileRowByteOff (16 * (wg)) rowSubTile kTile ld l =
      matTileByteOff (wg + rowSubTile) kTile ld l := by
  simp only [matTileRowByteOff, matTileByteOff]; congr 2 <;> ring

/-- Row/col base helpers matching `emitMatrixStoreAddrSpec` for `.byWg` and batched `MatrixRowMode`. -/
@[inline] def evalStoreRowBase (lay : MatrixTileSpec) (wgX wgY NW : Nat)
    (u32s : Nat → BitVec 32) : Nat :=
  match lay.rowMode with
  | .byWg => 16 * (NW * wgY)
  | .batchedWgY hp | .batchedLoop hp | .batchedZero hp => wgX * (u32s hp).toNat + 16 * (NW * wgY)

@[inline] def evalStoreColBase (lay : MatrixTileSpec) (wgX NW : Nat) : Nat :=
  match lay.rowMode with
  | .byWg => 16 * (NW * wgX)
  | _ => 0

/-- Generalized multi-wave `storeMatrixTile` byte offset parameterized by `(rowBase, colBase)`. -/
@[inline] def matStoreWgRowByteOff (rowBase colBase NW ld ele : Nat) (lay : MatrixTileSpec)
    (w : Fin NW) (l : Fin 32) : Nat :=
  4 * ((rowBase + 16 * waveGridRow w.val lay + wmmaRowOf l ele) * ld +
       (colBase + 16 * waveGridCol w.val lay + wmmaColOf l))

omit [OpLean.Lang.HwFp] in
lemma matStoreWgRowByteOff_byWg (wgX wgY NW ld ele : Nat) (lay : MatrixTileSpec)
    (w : Fin NW) (l : Fin 32) :
    matStoreWgRowByteOff (16 * (NW * wgY)) (16 * (NW * wgX)) NW ld ele lay w l =
      matStoreWgByteOff wgX wgY NW ld ele lay w l := by
  simp only [matStoreWgRowByteOff, matStoreWgByteOff]; congr 2 <;> ring

def matStoreWgWaveEleRowHbm {NW : Nat} (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (rowBase colBase ld ele : Nat) (lay : MatrixTileSpec) (w : Fin NW)
    (accVal : Fin 32 → BitVec 32) : BitVec 64 → BitVec 32 :=
  bvWriteLanesWidth .b32 hbm
    (fun l => ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w l))
    (fun l _ => accVal l)

def matStoreWgRowHbm (NW : Nat) (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (rowBase colBase ld : Nat) (lay : MatrixTileSpec)
    (accVals : Fin NW → Fin 32 → Nat → BitVec 32) : BitVec 64 → BitVec 32 :=
  (List.range 8).foldl
    (fun cur ele =>
      (List.finRange NW).foldl
        (fun curW w => matStoreWgWaveEleRowHbm curW ptr rowBase colBase ld ele lay w (fun l => accVals w l ele))
        cur)
    hbm

omit [OpLean.Lang.HwFp] in
lemma matStoreWgRowHbm_eq_byWg (NW : Nat) (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX wgY ld : Nat) (lay : MatrixTileSpec) (accVals : Fin NW → Fin 32 → Nat → BitVec 32) :
    matStoreWgRowHbm NW hbm ptr (16 * (NW * wgY)) (16 * (NW * wgX)) ld lay accVals =
      matStoreWgHbm NW hbm ptr wgX wgY ld lay accVals := by
  simp only [matStoreWgRowHbm, matStoreWgHbm, matStoreWgWaveEleRowHbm, matStoreWgWaveEleHbm,
    matStoreWgRowByteOff_byWg]

omit [OpLean.Lang.HwFp] in
lemma matStoreWgRowByteOff_inj (rowBase colBase NW ld : Nat) (lay : MatrixTileSpec)
    (hColBound : ∀ w : Fin NW, colBase + 16 * waveGridCol w.val lay + 16 ≤ ld)
    (hBound : ∀ w : Fin NW,
      4 * ((rowBase + 16 * waveGridRow w.val lay + 16) * ld +
           (colBase + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave) (_hDivPos : 0 < lay.waveRowDiv)
    {e₁ e₂ : Nat} (he1 : e₁ < 8) (he2 : e₂ < 8)
    {w₁ w₂ : Fin NW} {l₁ l₂ : Fin 32}
    (heq : matStoreWgRowByteOff rowBase colBase NW ld e₁ lay w₁ l₁ =
           matStoreWgRowByteOff rowBase colBase NW ld e₂ lay w₂ l₂) :
    w₁ = w₂ ∧ e₁ = e₂ ∧ l₁ = l₂ := by
  simp only [matStoreWgRowByteOff, wmmaRowOf, wmmaColOf] at heq
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hcb1 := hColBound w₁; have hcb2 := hColBound w₂
  have hb1 := hBound w₁; have hb2 := hBound w₂
  have hColLt1 : colBase + 16 * waveGridCol w₁.val lay + l₁.val % 16 < ld := by omega
  have hColLt2 : colBase + 16 * waveGridCol w₂.val lay + l₂.val % 16 < ld := by omega
  have hRowEq :
      rowBase + 16 * waveGridRow w₁.val lay + (2 * e₁ + l₁.val / 16) =
      rowBase + 16 * waveGridRow w₂.val lay + (2 * e₂ + l₂.val / 16) := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with h12 | h21
    · have hmul := Nat.mul_le_mul_right ld h12; rw [Nat.succ_mul] at hmul; omega
    · have hmul := Nat.mul_le_mul_right ld h21; rw [Nat.succ_mul] at hmul; omega
  have hColEq :
      colBase + 16 * waveGridCol w₁.val lay + l₁.val % 16 =
      colBase + 16 * waveGridCol w₂.val lay + l₂.val % 16 := by
    rw [hRowEq] at heq; omega
  have hWrowEq : waveGridRow w₁.val lay = waveGridRow w₂.val lay := by omega
  have hWcolEq : waveGridCol w₁.val lay = waveGridCol w₂.val lay := by omega
  have hDivEq : w₁.val / lay.waveRowDiv = w₂.val / lay.waveRowDiv := by
    simp only [waveGridRow] at hWrowEq; exact Nat.mul_left_cancel hRowPos (by omega)
  have hModEq : w₁.val % lay.waveRowDiv = w₂.val % lay.waveRowDiv := by
    simp only [waveGridCol] at hWcolEq; exact Nat.mul_left_cancel hColPos (by omega)
  have hwVal : w₁.val = w₂.val := by
    have hd1 := Nat.div_add_mod w₁.val lay.waveRowDiv
    have hd2 := Nat.div_add_mod w₂.val lay.waveRowDiv
    rw [← hd1, ← hd2, hDivEq, hModEq]
  have hwEq : w₁ = w₂ := Fin.ext hwVal
  have hE : e₁ = e₂ := by rw [hWrowEq] at hRowEq; omega
  have hLdiv : l₁.val / 16 = l₂.val / 16 := by rw [hWrowEq, hE] at hRowEq; omega
  have hLmod : l₁.val % 16 = l₂.val % 16 := by rw [hWcolEq] at hColEq; omega
  exact ⟨hwEq, hE, Fin.ext (by omega)⟩

omit [OpLean.Lang.HwFp] in
lemma matStoreWgWaveEleRowHbm_lt64 {rowBase colBase NW ld ele : Nat} {lay : MatrixTileSpec}
    {w : Fin NW} (l : Fin 32) (hele : ele < 8)
    (hBound : 4 * ((rowBase + 16 * waveGridRow w.val lay + 16) * ld +
                   (colBase + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32) :
    matStoreWgRowByteOff rowBase colBase NW ld ele lay w l < 2 ^ 32 := by
  simp only [matStoreWgRowByteOff, wmmaRowOf, wmmaColOf]
  have hl := l.isLt
  have := Nat.mul_le_mul_right ld
    (show rowBase + 16 * waveGridRow w.val lay + (2 * ele + l.val / 16) ≤
      rowBase + 16 * waveGridRow w.val lay + 16 by omega)
  omega

omit [OpLean.Lang.HwFp] in
theorem matStoreWgRowHbm_in_tile (NW : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (rowBase colBase ld : Nat) (lay : MatrixTileSpec) (accVals : Fin NW → Fin 32 → Nat → BitVec 32)
    (hColBound : ∀ w : Fin NW, colBase + 16 * waveGridCol w.val lay + 16 ≤ ld)
    (hBound : ∀ w : Fin NW,
      4 * ((rowBase + 16 * waveGridRow w.val lay + 16) * ld +
           (colBase + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave) (hDivPos : 0 < lay.waveRowDiv)
    (w : Fin NW) {r c : Nat} (hr : r < 16) (hc : c < 16) :
    matStoreWgRowHbm NW hbmInit ptr rowBase colBase ld lay accVals
      (ptr + BitVec.ofNat 64
        (4 * ((rowBase + 16 * waveGridRow w.val lay + r) * ld +
              (colBase + 16 * waveGridCol w.val lay + c)))) =
      accVals w ⟨(r % 2) * 16 + c, by omega⟩ (r / 2) := by
  let lTarget : Fin 32 := ⟨(r % 2) * 16 + c, by omega⟩
  let eleTarget : Nat := r / 2
  have hEleLt : eleTarget < 8 := by omega
  let targetOff : Nat :=
    4 * ((rowBase + 16 * waveGridRow w.val lay + r) * ld +
         (colBase + 16 * waveGridCol w.val lay + c))
  have hTargetEq : matStoreWgRowByteOff rowBase colBase NW ld eleTarget lay w lTarget = targetOff := by
    simp only [matStoreWgRowByteOff, wmmaRowOf, wmmaColOf, lTarget, eleTarget, targetOff]
    have h1 : (r % 2 * 16 + c) / 16 = r % 2 := by omega
    have h2 : (r % 2 * 16 + c) % 16 = c := by omega
    have h3 : 2 * (r / 2) + r % 2 = r := by omega
    rw [h1, h2, h3]
  let targetAddr := ptr + BitVec.ofNat 64 targetOff
  have hOutWave : ∀ (cur : BitVec 64 → BitVec 32) (w' : Fin NW) (ele : Nat),
      ele < 8 → (w' ≠ w ∨ ele ≠ eleTarget) →
      matStoreWgWaveEleRowHbm cur ptr rowBase colBase ld ele lay w' (fun l => accVals w' l ele) targetAddr =
        cur targetAddr := by
    intro cur w' ele hele hne
    simp only [matStoreWgWaveEleRowHbm, bvWriteLanesWidth_b32, bvWriteLanes]
    have hnone : (List.finRange 32).find? (fun l =>
        ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w' l) == targetAddr) = none := by
      rw [List.find?_eq_none]
      intro l _ heq
      have heq' : ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w' l) =
          ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld eleTarget lay w lTarget) := by
        simpa [targetAddr, hTargetEq] using heq
      have hOff1 := lt_trans (matStoreWgWaveEleRowHbm_lt64 l hele (hBound w')) (by decide : 2 ^ 32 < 2 ^ 64)
      have hOff2 := lt_trans (matStoreWgWaveEleRowHbm_lt64 lTarget hEleLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
      have hinj := matStoreWgRowByteOff_inj rowBase colBase NW ld lay hColBound hBound hRowPos hColPos hDivPos
        hele hEleLt (bv64_add_ofNat_inj_wg hOff1 hOff2 heq')
      rcases hne with hneW | hneE <;> [exact hneW hinj.1; exact hneE hinj.2.1]
    rw [hnone]
  have hInWave : ∀ (cur : BitVec 64 → BitVec 32),
      matStoreWgWaveEleRowHbm cur ptr rowBase colBase ld eleTarget lay w (fun l => accVals w l eleTarget) targetAddr =
        accVals w lTarget eleTarget := by
    intro cur
    simp only [matStoreWgWaveEleRowHbm, bvWriteLanesWidth_b32, bvWriteLanes]
    have hmatch : ∀ l ∈ List.finRange 32,
        (ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld eleTarget lay w l) == targetAddr) = true →
        l = lTarget := by
      intro l _ heq
      have heq' : ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld eleTarget lay w l) =
          ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld eleTarget lay w lTarget) := by
        simpa [targetAddr, hTargetEq] using heq
      have hOff1 := lt_trans (matStoreWgWaveEleRowHbm_lt64 l hEleLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
      have hOff2 := lt_trans (matStoreWgWaveEleRowHbm_lt64 lTarget hEleLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
      exact (matStoreWgRowByteOff_inj rowBase colBase NW ld lay hColBound hBound hRowPos hColPos hDivPos
        hEleLt hEleLt (bv64_add_ofNat_inj_wg hOff1 hOff2 heq')).2.2
    cases hfind : (List.finRange 32).find? (fun l =>
        ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld eleTarget lay w l) == targetAddr) with
    | none =>
        exfalso
        have hfalse := (List.find?_eq_none.mp hfind) lTarget (List.mem_finRange lTarget)
        simp [targetAddr, hTargetEq] at hfalse
    | some lFound =>
        have hEqL := hmatch lFound (List.mem_of_find?_eq_some hfind) (by simpa using List.find?_some hfind)
        subst hEqL; rfl
  let waveFold := fun (cur : BitVec 64 → BitVec 32) (ele : Nat) =>
    (List.finRange NW).foldl
      (fun curW w' => matStoreWgWaveEleRowHbm curW ptr rowBase colBase ld ele lay w' (fun l => accVals w' l ele))
      cur
  have hStepOther : ∀ ele < 8, ele ≠ eleTarget → ∀ cur, waveFold cur ele targetAddr = cur targetAddr := by
    intro ele hele hne cur
    suffices h : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
        ws.foldl (fun curW w' => matStoreWgWaveEleRowHbm curW ptr rowBase colBase ld ele lay w' (fun l => accVals w' l ele)) c0 targetAddr = c0 targetAddr from
      h (List.finRange NW) cur
    intro ws c0; induction ws generalizing c0 with | nil => rfl | cons x rest ih => simp only [List.foldl_cons]; rw [ih _, hOutWave c0 x ele hele (Or.inr hne)]
  have hStepHit : ∀ cur, waveFold cur eleTarget targetAddr = accVals w lTarget eleTarget := by
    intro cur
    suffices h : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
        ws.Nodup → w ∈ ws →
        ws.foldl (fun curW w' => matStoreWgWaveEleRowHbm curW ptr rowBase colBase ld eleTarget lay w' (fun l => accVals w' l eleTarget)) c0 targetAddr =
          accVals w lTarget eleTarget from
      h (List.finRange NW) cur (List.nodup_finRange NW) (List.mem_finRange w)
    intro ws c0 hnd hmem
    induction ws generalizing c0 with
    | nil => simp at hmem
    | cons x rest ih =>
        have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
        simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
        rcases hmem with rfl | hr
        · suffices hrest : ∀ (ys : List (Fin NW)) (c1 : BitVec 64 → BitVec 32),
              w ∉ ys → ys.foldl (fun curW w' => matStoreWgWaveEleRowHbm curW ptr rowBase colBase ld eleTarget lay w' (fun l => accVals w' l eleTarget)) c1 targetAddr = c1 targetAddr by
            rw [hrest rest _ hxns, hInWave c0]
          intro ys c1 hny; induction ys generalizing c1 with
          | nil => rfl
          | cons y yr ihy => simp only [List.foldl_cons]; rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy))]; exact hOutWave c1 y eleTarget hEleLt (Or.inl (fun heq => hny (heq ▸ List.mem_cons_self)))
        · exact ih _ hnr hr
  unfold matStoreWgRowHbm
  suffices hMain : ∀ (es : List Nat) (c0 : BitVec 64 → BitVec 32),
      es.Nodup → (∀ e ∈ es, e < 8) → eleTarget ∈ es →
      es.foldl waveFold c0 targetAddr = accVals w lTarget eleTarget from
    hMain (List.range 8) hbmInit List.nodup_range (fun e he => List.mem_range.mp he) (List.mem_range.mpr hEleLt)
  intro es c0 hnd hlt hmem
  induction es generalizing c0 with
  | nil => simp at hmem
  | cons x rest ih =>
      have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
      simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
      rcases hmem with rfl | hr
      · suffices hrest : ∀ (ys : List Nat) (c1 : BitVec 64 → BitVec 32),
            eleTarget ∉ ys → (∀ y ∈ ys, y < 8) → ys.foldl waveFold c1 targetAddr = c1 targetAddr by
          rw [hrest rest _ hxns (fun y hy => hlt y (List.mem_cons_of_mem _ hy)), hStepHit c0]
        intro ys c1 hny hylt; induction ys generalizing c1 with
        | nil => rfl
        | cons y yr ihy => simp only [List.foldl_cons]; rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy)) (fun z hz => hylt z (List.mem_cons_of_mem y hz))]; exact hStepOther y (hylt y List.mem_cons_self) (fun heq => hny (heq ▸ List.mem_cons_self)) c1
      · exact ih _ hnr (fun y hy => hlt y (List.mem_cons_of_mem x hy)) hr

omit [OpLean.Lang.HwFp] in
theorem matStoreWgRowHbm_outside (NW : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (rowBase colBase ld : Nat) (lay : MatrixTileSpec) (accVals : Fin NW → Fin 32 → Nat → BitVec 32)
    (a : BitVec 64)
    (hout : ∀ w : Fin NW, ∀ r c : Nat, r < 16 → c < 16 →
      ptr + BitVec.ofNat 64
        (4 * ((rowBase + 16 * waveGridRow w.val lay + r) * ld +
              (colBase + 16 * waveGridCol w.val lay + c))) ≠ a) :
    matStoreWgRowHbm NW hbmInit ptr rowBase colBase ld lay accVals a = hbmInit a := by
  let waveFold := fun (cur : BitVec 64 → BitVec 32) (ele : Nat) =>
    (List.finRange NW).foldl
      (fun curW w => matStoreWgWaveEleRowHbm curW ptr rowBase colBase ld ele lay w (fun l => accVals w l ele))
      cur
  have hWaveOut : ∀ cur (w : Fin NW) ele, ele < 8 →
      matStoreWgWaveEleRowHbm cur ptr rowBase colBase ld ele lay w (fun l => accVals w l ele) a = cur a := by
    intro cur w ele hele
    simp only [matStoreWgWaveEleRowHbm, bvWriteLanesWidth_b32, bvWriteLanes]
    have hnone : (List.finRange 32).find? (fun l =>
        ptr + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w l) == a) = none := by
      rw [List.find?_eq_none]; intro l _ heq; simp only [beq_iff_eq] at heq
      apply hout w (wmmaRowOf l ele) (wmmaColOf l)
        (by simp [wmmaRowOf]; have := l.isLt; omega) (by simp [wmmaColOf]; exact Nat.mod_lt _ (by decide))
      simpa [matStoreWgRowByteOff] using heq
    rw [hnone]
  have hStep : ∀ cur ele, ele < 8 → waveFold cur ele a = cur a := by
    intro cur ele hele
    suffices h : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
        ws.foldl (fun curW w => matStoreWgWaveEleRowHbm curW ptr rowBase colBase ld ele lay w (fun l => accVals w l ele)) c0 a = c0 a from
      h (List.finRange NW) cur
    intro ws c0; induction ws generalizing c0 with
    | nil => rfl
    | cons x rest ih => simp only [List.foldl_cons]; rw [ih _, hWaveOut c0 x ele hele]
  unfold matStoreWgRowHbm
  suffices hMain : ∀ (es : List Nat) (c0 : BitVec 64 → BitVec 32),
      (∀ e ∈ es, e < 8) → es.foldl waveFold c0 a = c0 a from
    hMain (List.range 8) hbmInit (fun e he => List.mem_range.mp he)
  intro es c0 hlt; induction es generalizing c0 with
  | nil => rfl
  | cons x rest ih => simp only [List.foldl_cons]; rw [ih _ (fun z hz => hlt z (List.mem_cons_of_mem x hz)), hStep c0 x (hlt x List.mem_cons_self)]

omit [OpLean.Lang.HwFp] in
lemma dsSwizzleBitMode_lt32 (off : Nat) (l : Fin 32) : dsSwizzleBitMode off l.val < 32 := by
  unfold dsSwizzleBitMode
  have h1 : (l.val &&& (off &&& 0x1F)) < 2 ^ 5 :=
    Nat.and_lt_two_pow l.val (Nat.and_lt_two_pow off (by decide : 0x1F < 2 ^ 5))
  have h2 : ((off >>> 5) &&& 0x1F) < 2 ^ 5 :=
    Nat.and_lt_two_pow (off >>> 5) (by decide : 0x1F < 2 ^ 5)
  have h3 : ((off >>> 10) &&& 0x1F) < 2 ^ 5 :=
    Nat.and_lt_two_pow (off >>> 10) (by decide : 0x1F < 2 ^ 5)
  exact Nat.xor_lt_two_pow (Nat.or_lt_two_pow h1 h2) h3

@[inline] def rowReduce16Step (op : GValuOp) (mask : Nat) (vals : Fin 32 → BitVec 32) :
    Fin 32 → BitVec 32 := fun l =>
  let partner := dsSwizzleBitMode mask l.val
  bvEvalValuOp op (if h : partner < 32 then vals ⟨partner, h⟩ else 0#32) (vals l) 0#32

/-- Pure 16-lane XOR-butterfly reduction (`xor 1, 2, 4, 8`) matching `tileRowReduce16`. -/
@[inline] def rowReduce16Op (op : GValuOp) (vals : Fin 32 → BitVec 32) (l : Fin 32) : BitVec 32 :=
  let v1 := rowReduce16Step op 0x041F vals
  let v2 := rowReduce16Step op 0x081F v1
  let v3 := rowReduce16Step op 0x101F v2
  rowReduce16Step op 0x201F v3 l

/-- XOR-swizzled + shadow-disjoint LDS byte offset for `tilePackBf16ToSmem`. -/
@[inline] def packBf16LaneOff (NW w : Nat) (l : Fin 32) : Nat :=
  let rp := l.val / 16
  let hb := (l.val / 8) % 2
  let d := (l.val / 2) % 4
  let isOdd := l.val % 2
  512 * w + 32 * rp + ((hb ^^^ rp) * 16 + 4 * d) + isOdd * (512 * NW + 64)

omit [OpLean.Lang.HwFp] in
lemma packBf16BaseOff_lt64 :
    ∀ l : Fin 32,
      32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16 + 4 * ((l.val / 2) % 4)) < 64 := by
  decide

omit [OpLean.Lang.HwFp] in
lemma packBf16BaseOff_inj :
    ∀ l₁ l₂ : Fin 32,
      l₁.val % 2 = l₂.val % 2 →
      32 * (l₁.val / 16) + (((l₁.val / 8) % 2 ^^^ l₁.val / 16) * 16 + 4 * ((l₁.val / 2) % 4)) =
      32 * (l₂.val / 16) + (((l₂.val / 8) % 2 ^^^ l₂.val / 16) * 16 + 4 * ((l₂.val / 2) % 4)) →
      l₁ = l₂ := by
  decide

omit [OpLean.Lang.HwFp] in
lemma packBf16LaneOff_inj {NW : Nat} {w₁ w₂ : Fin NW} {e₁ e₂ : Nat} (he1 : e₁ < 8) (he2 : e₂ < 8)
    {l₁ l₂ : Fin 32}
    (heq : 64 * e₁ + packBf16LaneOff NW w₁.val l₁ = 64 * e₂ + packBf16LaneOff NW w₂.val l₂) :
    w₁ = w₂ ∧ e₁ = e₂ ∧ l₁ = l₂ := by
  have hb1 := packBf16BaseOff_lt64 l₁
  have hb2 := packBf16BaseOff_lt64 l₂
  have hw1 := w₁.isLt; have hw2 := w₂.isLt
  have hPar : l₁.val % 2 = l₂.val % 2 := by
    by_contra hne
    rcases Nat.mod_two_eq_zero_or_one l₁.val with h1 | h1 <;>
      rcases Nat.mod_two_eq_zero_or_one l₂.val with h2 | h2
    · omega
    · simp only [packBf16LaneOff, h1, h2] at heq; omega
    · simp only [packBf16LaneOff, h1, h2] at heq; omega
    · omega
  have hStrip : 512 * w₁.val + (64 * e₁ + (32 * (l₁.val / 16) + (((l₁.val / 8) % 2 ^^^ l₁.val / 16) * 16 + 4 * ((l₁.val / 2) % 4)))) =
      512 * w₂.val + (64 * e₂ + (32 * (l₂.val / 16) + (((l₂.val / 8) % 2 ^^^ l₂.val / 16) * 16 + 4 * ((l₂.val / 2) % 4)))) := by
    simp only [packBf16LaneOff, hPar] at heq; omega
  have hw : w₁.val = w₂.val := by omega
  have he : e₁ = e₂ := by omega
  have hL := packBf16BaseOff_inj l₁ l₂ hPar (by omega)
  exact ⟨Fin.ext hw, he, hL⟩

def packBf16WaveEleLds (NW : Nat) (lds : Nat → BitVec 32) (stageOff ele w : Nat)
    (srcVals : Fin 32 → BitVec 32) : Nat → BitVec 32 :=
  bvWriteLanesNatWidth .b32 lds
    (fun l => stageOff + 64 * ele + packBf16LaneOff NW w l)
    (fun l _ => vPermB32 (srcVals ⟨dsSwizzleBitMode 0x041F l.val, dsSwizzleBitMode_lt32 0x041F l⟩) (srcVals l) 0x07060302#32)

/-- Complete multi-wave FP32→BF16 packed XOR-swizzled LDS write for `tilePackBf16ToSmem`. -/
def packBf16ToSmemWgLds (NW : Nat) (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin NW → Fin 32 → Nat → BitVec 32) : Nat → BitVec 32 :=
  (List.range 8).foldl
    (fun cur ele =>
      (List.finRange NW).foldl
        (fun curW w => packBf16WaveEleLds NW curW stageOff ele w.val (fun l => srcVals w l ele))
        cur)
    lds0

omit [OpLean.Lang.HwFp] in
theorem packBf16ToSmemWgLds_outside (NW : Nat) (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin NW → Fin 32 → Nat → BitVec 32) {a : Nat}
    (hout : a < stageOff ∨ (stageOff + 512 * NW ≤ a ∧ a < stageOff + 512 * NW + 64) ∨
      stageOff + 1024 * NW + 64 ≤ a) :
    packBf16ToSmemWgLds NW lds0 stageOff srcVals a = lds0 a := by
  have hWave : ∀ cur (w : Fin NW) ele, ele < 8 →
      packBf16WaveEleLds NW cur stageOff ele w.val (fun l => srcVals w l ele) a = cur a := by
    intro cur w ele hele
    simp only [packBf16WaveEleLds, bvWriteLanesNatWidth_b32, bvWriteLanesNat]
    have hnone : (List.finRange 32).find? (fun l =>
        stageOff + 64 * ele + packBf16LaneOff NW w.val l == a) = none := by
      rw [List.find?_eq_none]
      intro l _ heq; simp only [beq_iff_eq] at heq
      have hb := packBf16BaseOff_lt64 l
      have hw := w.isLt
      rcases Nat.mod_two_eq_zero_or_one l.val with hp | hp <;>
        simp only [packBf16LaneOff, hp] at heq <;>
        rcases hout with h1 | ⟨h2a, h2b⟩ | h3 <;> omega
    rw [hnone]
  let waveFold := fun (cur : Nat → BitVec 32) (ele : Nat) =>
    (List.finRange NW).foldl
      (fun curW w => packBf16WaveEleLds NW curW stageOff ele w.val (fun l => srcVals w l ele)) cur
  have hStep : ∀ cur ele, ele < 8 → waveFold cur ele a = cur a := by
    intro cur ele hele
    suffices h : ∀ (ws : List (Fin NW)) c0,
        ws.foldl (fun curW w => packBf16WaveEleLds NW curW stageOff ele w.val (fun l => srcVals w l ele)) c0 a = c0 a from
      h (List.finRange NW) cur
    intro ws c0; induction ws generalizing c0 with
    | nil => rfl
    | cons x rest ih => simp only [List.foldl_cons]; rw [ih _, hWave c0 x ele hele]
  unfold packBf16ToSmemWgLds
  suffices hMain : ∀ (es : List Nat) c0, (∀ e ∈ es, e < 8) → es.foldl waveFold c0 a = c0 a from
    hMain (List.range 8) lds0 (fun e he => List.mem_range.mp he)
  intro es c0 hlt; induction es generalizing c0 with
  | nil => rfl
  | cons x rest ih => simp only [List.foldl_cons]; rw [ih _ (fun z hz => hlt z (List.mem_cons_of_mem x hz)), hStep c0 x (hlt x List.mem_cons_self)]

omit [OpLean.Lang.HwFp] in
theorem packBf16ToSmemWgLds_read_frag (NW : Nat) (lds0 : Nat → BitVec 32) (stageOff : Nat)
    (srcVals : Fin NW → Fin 32 → Nat → BitVec 32) (w : Fin NW) (hb : Nat) {r d : Nat}
    (hr : r < 16) (hd : d < 4) :
    packBf16ToSmemWgLds NW lds0 stageOff srcVals
      (stageOff + 512 * w.val + matSmemFragOff hb ⟨r, by omega⟩ + 4 * d) =
      packBf16Pair
        ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
        ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16) := by
  let lTarget : Fin 32 := ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩
  let eleTarget : Nat := r / 2
  have hEleLt : eleTarget < 8 := by omega
  let targetAddr := stageOff + 512 * w.val + matSmemFragOff hb ⟨r, by omega⟩ + 4 * d
  have hTargetEq : stageOff + 64 * eleTarget + packBf16LaneOff NW w.val lTarget = targetAddr := by
    simp only [packBf16LaneOff, lTarget, eleTarget, targetAddr, matSmemFragOff]
    have h1 : (16 * (r % 2) + 8 * (hb % 2) + 2 * d) % 2 = 0 := by omega
    have h2 : (16 * (r % 2) + 8 * (hb % 2) + 2 * d) / 16 = r % 2 := by omega
    have h3 : ((16 * (r % 2) + 8 * (hb % 2) + 2 * d) / 8) % 2 = hb % 2 := by omega
    have h4 : ((16 * (r % 2) + 8 * (hb % 2) + 2 * d) / 2) % 4 = d := by omega
    have hr16 : r % 16 = r := Nat.mod_eq_of_lt hr
    have hr2 : 2 * (r / 2) + r % 2 = r := by omega
    rw [h1, h2, h3, h4, hr16]
    omega
  have hSwzEq : dsSwizzleBitMode 0x041F lTarget.val = 16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1 := by
    dsimp only [dsSwizzleBitMode, lTarget]
    rcases Nat.mod_two_eq_zero_or_one r with hrp | hrp <;>
      rcases Nat.mod_two_eq_zero_or_one hb with hhb | hhb <;>
      rcases d with _ | _ | _ | _ | _ <;>
      first | omega | (simp only [hrp, hhb]; decide)
  have hPermEq :
      vPermB32 (srcVals w ⟨dsSwizzleBitMode 0x041F lTarget.val, by simp [hSwzEq]; omega⟩ eleTarget)
        (srcVals w lTarget eleTarget) 0x07060302#32 =
      packBf16Pair
        ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
        ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16) := by
    have hIdx : (⟨dsSwizzleBitMode 0x041F lTarget.val, by simp [hSwzEq]; omega⟩ : Fin 32) =
        ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ := Fin.ext hSwzEq
    rw [hIdx]
    exact vPermB32_packBf16Pair _ _
  have hOutWave : ∀ (cur : Nat → BitVec 32) (w' : Fin NW) (ele : Nat),
      ele < 8 → (w' ≠ w ∨ ele ≠ eleTarget) →
      packBf16WaveEleLds NW cur stageOff ele w'.val (fun l => srcVals w' l ele) targetAddr = cur targetAddr := by
    intro cur w' ele hele hne
    simp only [packBf16WaveEleLds, bvWriteLanesNatWidth_b32, bvWriteLanesNat]
    have hnone : (List.finRange 32).find? (fun l =>
        stageOff + 64 * ele + packBf16LaneOff NW w'.val l == targetAddr) = none := by
      rw [List.find?_eq_none]
      intro l _ heq; simp only [beq_iff_eq] at heq
      rw [← hTargetEq] at heq
      have hinj := packBf16LaneOff_inj hele hEleLt (by omega : 64 * ele + packBf16LaneOff NW w'.val l = 64 * eleTarget + packBf16LaneOff NW w.val lTarget)
      rcases hne with hneW | hneE <;> [exact hneW hinj.1; exact hneE hinj.2.1]
    rw [hnone]
  have hInWave : ∀ (cur : Nat → BitVec 32),
      packBf16WaveEleLds NW cur stageOff eleTarget w.val (fun l => srcVals w l eleTarget) targetAddr =
        packBf16Pair
          ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
          ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16) := by
    intro cur
    simp only [packBf16WaveEleLds, bvWriteLanesNatWidth_b32, bvWriteLanesNat]
    have hmatch : ∀ l ∈ List.finRange 32,
        (stageOff + 64 * eleTarget + packBf16LaneOff NW w.val l == targetAddr) = true → l = lTarget := by
      intro l _ heq; simp only [beq_iff_eq] at heq; rw [← hTargetEq] at heq
      exact (packBf16LaneOff_inj hEleLt hEleLt
        (by omega : 64 * eleTarget + packBf16LaneOff NW w.val l =
          64 * eleTarget + packBf16LaneOff NW w.val lTarget)).2.2
    cases hfind : (List.finRange 32).find? (fun l =>
        stageOff + 64 * eleTarget + packBf16LaneOff NW w.val l == targetAddr) with
    | none =>
        exfalso
        have hfalse := (List.find?_eq_none.mp hfind) lTarget (List.mem_finRange lTarget)
        simp [hTargetEq] at hfalse
    | some lFound =>
        have hEqL := hmatch lFound (List.mem_of_find?_eq_some hfind) (by simpa using List.find?_some hfind)
        subst hEqL; exact hPermEq
  let waveFold := fun (cur : Nat → BitVec 32) (ele : Nat) =>
    (List.finRange NW).foldl
      (fun curW w' => packBf16WaveEleLds NW curW stageOff ele w'.val (fun l => srcVals w' l ele)) cur
  have hStepOther : ∀ ele < 8, ele ≠ eleTarget → ∀ cur, waveFold cur ele targetAddr = cur targetAddr := by
    intro ele hele hne cur
    suffices h : ∀ (ws : List (Fin NW)) c0,
        ws.foldl (fun curW w' => packBf16WaveEleLds NW curW stageOff ele w'.val (fun l => srcVals w' l ele)) c0 targetAddr = c0 targetAddr from
      h (List.finRange NW) cur
    intro ws c0; induction ws generalizing c0 with
    | nil => rfl
    | cons x rest ih => simp only [List.foldl_cons]; rw [ih _, hOutWave c0 x ele hele (Or.inr hne)]
  have hStepHit : ∀ cur, waveFold cur eleTarget targetAddr =
      packBf16Pair
        ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
        ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16) := by
    intro cur
    suffices h : ∀ (ws : List (Fin NW)) c0, ws.Nodup → w ∈ ws →
        ws.foldl (fun curW w' => packBf16WaveEleLds NW curW stageOff eleTarget w'.val (fun l => srcVals w' l eleTarget)) c0 targetAddr =
          packBf16Pair
            ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
            ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16) from
      h (List.finRange NW) cur (List.nodup_finRange NW) (List.mem_finRange w)
    intro ws c0 hnd hmem
    induction ws generalizing c0 with
    | nil => simp at hmem
    | cons x rest ih =>
        have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
        simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
        rcases hmem with rfl | hr
        · suffices hrest : ∀ (ys : List (Fin NW)) c1, w ∉ ys →
              ys.foldl (fun curW w' => packBf16WaveEleLds NW curW stageOff eleTarget w'.val (fun l => srcVals w' l eleTarget)) c1 targetAddr = c1 targetAddr by
            rw [hrest rest _ hxns, hInWave c0]
          intro ys c1 hny; induction ys generalizing c1 with
          | nil => rfl
          | cons y yr ihy => simp only [List.foldl_cons]; rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy))]; exact hOutWave c1 y eleTarget hEleLt (Or.inl (fun heq => hny (heq ▸ List.mem_cons_self)))
        · exact ih _ hnr hr
  unfold packBf16ToSmemWgLds
  suffices hMain : ∀ (es : List Nat) c0, es.Nodup → (∀ e ∈ es, e < 8) → eleTarget ∈ es →
      es.foldl waveFold c0 targetAddr =
        packBf16Pair
          ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d, by omega⟩ (r / 2)).extractLsb' 16 16)
          ((srcVals w ⟨16 * (r % 2) + 8 * (hb % 2) + 2 * d + 1, by omega⟩ (r / 2)).extractLsb' 16 16) from
    hMain (List.range 8) lds0 List.nodup_range (fun e he => List.mem_range.mp he) (List.mem_range.mpr hEleLt)
  intro es c0 hnd hlt hmem
  induction es generalizing c0 with
  | nil => simp at hmem
  | cons x rest ih =>
      have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
      simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
      rcases hmem with rfl | hr
      · suffices hrest : ∀ (ys : List Nat) c1, eleTarget ∉ ys → (∀ y ∈ ys, y < 8) → ys.foldl waveFold c1 targetAddr = c1 targetAddr by
          rw [hrest rest _ hxns (fun y hy => hlt y (List.mem_cons_of_mem _ hy)), hStepHit c0]
        intro ys c1 hny hylt; induction ys generalizing c1 with
        | nil => rfl
        | cons y yr ihy => simp only [List.foldl_cons]; rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy)) (fun z hz => hylt z (List.mem_cons_of_mem y hz))]; exact hStepOther y (hylt y List.mem_cons_self) (fun heq => hny (heq ▸ List.mem_cons_self)) c1
      · exact ih _ hnr (fun y hy => hlt y (List.mem_cons_of_mem x hy)) hr

-- ===========================================================================
-- 3. Multi-Wave `HWgMatrixState`, `wfForWgMatrixRefinement`, and `HWgMatrixExecWP`
-- ===========================================================================

/-- Logical machine-faithful state for `NW`-wave double-buffered RDNA3 Wave32 WMMA kernels. -/
structure HWgMatrixState (NW : Nat) where
  hbm : BitVec 64 → BitVec 32
  lds : Nat → BitVec 32
  wgX : Nat
  wgY : Nat
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  loopIters : Nat → BitVec 32
  loopLims : Nat → BitVec 32
  vregs : Fin NW → Fin 32 → Nat → BitVec 32

@[inline] def HWgMatrixState.readTile {NW : Nat} (st : HWgMatrixState NW) (w : Fin NW)
    (tr : TileReg) (l : Fin 32) (d : Nat) : BitVec 32 :=
  st.vregs w l (tileRegBase tr + d)

/-- Evaluates an `HTileSrc` operand inside `HWgMatrixState`. -/
@[inline] def evalHTileSrc {NW : Nat} (st : HWgMatrixState NW) (w : Fin NW) (l : Fin 32)
    (ele : Nat) : HTileSrc → BitVec 32
  | .reg tr => st.vregs w l (tileRegBase tr + ele)
  | .u32Param paramId => st.u32s paramId
  | .negInf => 0xFF800000#32

/-- Precomputed loop-invariant matrix HBM/LDS addresses live in `v[1..7]`. -/
def HoistAddrsOk (hk : HKernel) (NW : Nat) (st : HWgMatrixState NW) (bv : BvWorkgroupState NW 32) : Prop :=
  match hk.hoistMatrixAddrs with
  | none => True
  | some hs =>
      ∀ w : Fin NW, ∀ l : Fin 32,
        let ld := (st.u32s hs.ldParamId).toNat
        (bv.waves w).vgprs l 1 = BitVec.ofNat 32 (matTileByteOff (NW * st.wgY + w.val) 0 ld l) ∧
        (bv.waves w).vgprs l 2 = BitVec.ofNat 32 (matTileByteOff (NW * st.wgX + w.val) 0 ld l) ∧
        (bv.waves w).vgprs l 3 = BitVec.ofNat 32 (512 * w.val + matSmemWriteOff l) ∧
        (bv.waves w).vgprs l 4 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l) ∧
        (bv.waves w).vgprs l 5 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l) ∧
        (bv.waves w).vgprs l 6 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l) ∧
        (bv.waves w).vgprs l 7 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l)

/-- Pointwise correspondence between logical `HWgMatrixState NW` and hardware `BvWorkgroupState NW 32`. -/
structure HWgMatrixMatchesBv (hk : HKernel) (NW : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (hst : HWgMatrixState NW) (bv : BvWorkgroupState NW 32)
    (hoistLive : Bool := false) : Prop where
  hbm_eq : bv.hbm = hst.hbm
  lds_eq : bv.lds = hst.lds
  wgX_eq : ∀ w : Fin NW, (bv.waves w).sgprs 2 = BitVec.ofNat 32 hst.wgX
  wgY_eq : ∀ w : Fin NW, (bv.waves w).sgprs 3 = BitVec.ofNat 32 hst.wgY
  ptrs_eq : ∀ w : Fin NW, ∀ idx, idx < hk.tensors.length →
    bvAddr64 ((bv.waves w).sgprs (physPtrSaddr idx)) ((bv.waves w).sgprs (physPtrSaddr idx + 1)) = ptrs idx
  u32s_eq : ∀ w : Fin NW, ∀ j, j < hk.u32Params.length → (bv.waves w).sgprs (20 + j) = u32s j
  loopIters_eq : ∀ w : Fin NW, ∀ id, id < regMapLoopSlots → (bv.waves w).sgprs (physLoopIterSgpr id) = hst.loopIters id
  loopLims_eq : ∀ w : Fin NW, ∀ id, id < regMapLoopSlots → (bv.waves w).sgprs (physLoopLimSgpr id) = hst.loopLims id
  lane_eq : ∀ w : Fin NW, ∀ l : Fin 32, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  vregs_eq : ∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (bv.waves w).vgprs l r = hst.vregs w l r
  ptrs_st : hst.ptrs = ptrs
  u32s_st : hst.u32s = u32s
  hoist_ok : hoistLive = true → HoistAddrsOk hk NW hst bv := by exact fun h => False.elim (Bool.noConfusion h)

def HStmt.wfHoistSpec (hs : MatrixAddrHoistSpec) (smems : List SmemTileSpec) (allowMat : Bool) : HStmt → Bool
  | .skip | .syncThreads | .tileZero _ | .tileContract .. | .tileMapElem .. => true
  | .seq a b =>
      a.wfHoistSpec hs smems allowMat &&
      b.wfHoistSpec hs smems (allowMat && !a.hasStoreMatrixTile)
  | .parGrid _ _ _ b => b.wfHoistSpec hs smems allowMat
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      allowMat && !p.hasStoreMatrixTile && !s0.hasStoreMatrixTile &&
      !s1.hasStoreMatrixTile && !e.hasStoreMatrixTile &&
      p.wfHoistSpec hs smems true && s0.wfHoistSpec hs smems true &&
      s1.wfHoistSpec hs smems true && e.wfHoistSpec hs smems true
  | .loadMatrixTile _ _ ldParamId _ iterScale iterBias _ _ _ width layout =>
      allowMat && width == .b128 && ldParamId == hs.ldParamId &&
      layout.ctaTileWaves == hs.ctaTileWaves &&
      (iterScale == 0 || isPow2Bool iterScale) && iterBias < 128 &&
      layout.rowMode == .byWg
  | .stageToSmem smemId _ _ width =>
      let spec := lookupSmemTile smems smemId
      allowMat && width == .b128 && spec.waveSlices == hs.ctaTileWaves
  | .loadFromSmem _ smemId stageIdx width waveSel =>
      let spec := lookupSmemTile smems smemId
      let selOk := match waveSel with
        | .single => false
        | .waveRow cs st bias =>
            cs == hs.waveRowColShift && st == hs.waveRowStride &&
            spec.stageOffset stageIdx + 512 * bias < 65536
        | .waveCol cm st bias =>
            cm == hs.waveColMask && st == hs.waveColStride &&
            spec.stageOffset stageIdx + 512 * bias < 65536
      allowMat && width == .b128 && spec.waveSlices == hs.ctaTileWaves &&
      spec.loadFragCount .b128 == 2 && selOk
  | .storeMatrixTile .. => true
  | _ => false

@[inline] def wfTileSrc (dst : TileReg) (u32Len : Nat) : HTileSrc → Bool
  | .reg r =>
      (if r.isAccum then r.id < regMapAccSlots else r.id < regMapVecSlots) &&
      dst.dwords ≤ r.dwords &&
      (tileRegBase r == tileRegBase dst ||
       tileRegBase dst + dst.dwords ≤ tileRegBase r ||
       tileRegBase r + dst.dwords ≤ tileRegBase dst)
  | .u32Param hp => hp < u32Len
  | .negInf => true

@[inline] def HMapOp.isUnaryWgMat : HMapOp → Bool
  | .mov | .exp | .frcp => true
  | _ => false

@[inline] def HMapOp.isBinaryWgMat : HMapOp → Bool
  | .add | .mul | .xor | .fadd | .fsub | .fmul | .fmax => true
  | _ => false

def HStmt.wfWgMatRef (NW ptrLen u32Len : Nat) (smems : List SmemTileSpec)
    (allowPipelined : Bool) : HStmt → Bool
  | .skip | .syncThreads => true
  | .seq a b => a.wfWgMatRef NW ptrLen u32Len smems allowPipelined &&
                b.wfWgMatRef NW ptrLen u32Len smems allowPipelined
  | .parGrid _ dims waves body =>
      waves == NW && dims.length ≥ 2 && body.wfWgMatRef NW ptrLen u32Len smems allowPipelined
  | .tileZero dst =>
      if dst.isAccum then dst.id < regMapAccSlots else dst.id < regMapVecSlots
  | .loadMatrixTile dst tid ldParamId iterId iterScale iterBias _ _ _ width layout =>
      let rmOk := match layout.rowMode with
        | .byWg => true
        | .batchedWgY hp | .batchedLoop hp | .batchedZero hp => hp < u32Len
      !dst.isAccum && dst.id < regMapVecSlots && dst.dwords == 4 &&
      width == .b128 && tid < ptrLen && ldParamId < u32Len &&
      iterId < regMapLoopSlots && iterBias < 2048 &&
      (iterScale == 0 || (iterScale ≤ 64 && iterBias < 65536)) &&
      layout.rows == 16 && layout.cols == 16 && layout.elemBytes == 2 &&
      layout.ctaTileWaves == NW && rmOk
  | .stageToSmem smemId src _ width =>
      let spec := lookupSmemTile smems smemId
      !src.isAccum && src.id < regMapVecSlots && src.dwords ≥ 4 &&
      width == .b128 && spec.rows == 16 && spec.cols == 16 && spec.elemBytes == 2 &&
      spec.waveSlices == NW && spec.usesMatrixFragLayout width
  | .loadFromSmem dst smemId _ width waveSel =>
      let spec := lookupSmemTile smems smemId
      let selOk := match waveSel with
        | .single => false
        | .waveRow cs st bi => cs < 32 && 0 < st && st ≤ 64 && bi ≤ 64
        | .waveCol cm st bi => cm ≤ 64 && 0 < st && st ≤ 64 && bi ≤ 64
      !dst.isAccum && dst.id < regMapVecSlots && dst.dwords == 8 &&
      width == .b128 && spec.rows == 16 && spec.cols == 16 && spec.elemBytes == 2 &&
      spec.waveSlices == NW && spec.usesMatrixFragLayout width && selOk
  | .tileMapElem dst op src0 src1 _ =>
      let dstOk := (if dst.isAccum then dst.id < regMapAccSlots else dst.id < regMapVecSlots) &&
        0 < dst.dwords && dst.dwords ≤ 8
      let opsOk :=
        if op.isUnaryWgMat then wfTileSrc dst u32Len src0
        else if op.isBinaryWgMat then
          wfTileSrc dst u32Len src0 &&
          match src1 with
          | .reg _ => wfTileSrc dst u32Len src1
          | _ => false
        else false
      dstOk && opsOk
  | .tileRowReduce16 dst op _ =>
      (if dst.isAccum then dst.id < regMapAccSlots else dst.id < regMapVecSlots) &&
      0 < dst.dwords && dst.dwords ≤ 8 && op.isBinaryWgMat
  | .tilePackBf16ToSmem smemId src _ =>
      let spec := lookupSmemTile smems smemId
      (if src.isAccum then src.id < regMapAccSlots else src.id < regMapVecSlots) && src.dwords == 8 &&
      spec.rows == 16 && spec.cols == 16 && spec.elemBytes == 2 &&
      spec.waveSlices == NW && spec.usesMatrixFragLayout .b128
  | .tileContract accDst srcA srcB accSrc kind =>
      match kind with
      | .wmmaBf16 16 16 16 _ =>
          accDst.isAccum && accDst.id < regMapAccSlots &&
          accSrc.isAccum && accSrc.id < regMapAccSlots &&
          !srcA.isAccum && srcA.id < regMapVecSlots &&
          !srcB.isAccum && srcB.id < regMapVecSlots
      | _ => false
  | .storeMatrixTile srcAcc tid ldParamId _ _ _ layout =>
      let rmOk := match layout.rowMode with
        | .byWg => true
        | .batchedWgY hp => hp < u32Len
        | .batchedLoop _ | .batchedZero _ => false
      srcAcc.isAccum && srcAcc.id < regMapAccSlots && tid < ptrLen && ldParamId < u32Len &&
      layout.rows == 16 && layout.cols == 16 && layout.elemBytes == 4 &&
      layout.fragStores == 8 && layout.ctaTileWaves == NW &&
      0 < layout.waveRowDiv && isPow2Bool layout.waveRowDiv && layout.waveRowDiv ≤ NW &&
      0 < layout.waveRowsPerWave && layout.waveRowsPerWave ≤ 16 &&
      0 < layout.waveColsPerWave && layout.waveColsPerWave ≤ 16 &&
      isPow2Bool layout.waveRowsPerWave && isPow2Bool layout.waveColsPerWave &&
      layout.subTileRow ≤ 64 && layout.subTileCol ≤ 64 &&
      (List.finRange NW).all (fun w => waveGridCol w.val layout < NW) && rmOk
  | .forLoop _ iterId trips body =>
      let tripsOk :=
        match trips with
        | .const n => decide (n < 32768)
        | .param nm => u32Len > 0 && !nm.isEmpty
        | _ => false
      allowPipelined && iterId < regMapLoopSlots && tripsOk &&
      body.wfWgMatRef NW ptrLen u32Len smems false
  | .pipelinedLoop _ iterId halfTrips prolog s0 s1 epilog =>
      let tripsOk :=
        match halfTrips with
        | .const n => decide (n < 32768)
        | .param nm => u32Len > 0 && !nm.isEmpty
        | _ => false
      allowPipelined && iterId < regMapLoopSlots && tripsOk &&
      prolog.wfWgMatRef NW ptrLen u32Len smems false &&
      s0.wfWgMatRef NW ptrLen u32Len smems false &&
      s1.wfWgMatRef NW ptrLen u32Len smems false &&
      epilog.wfWgMatRef NW ptrLen u32Len smems false
  | _ => false

abbrev SmemEpochState := List (Nat × Nat) × List (Nat × Nat)

@[inline] def smemTagIn (t : Nat × Nat) (xs : List (Nat × Nat)) : Bool :=
  xs.any (· == t)

@[inline] def smemAddTag (t : Nat × Nat) (xs : List (Nat × Nat)) : List (Nat × Nat) :=
  if smemTagIn t xs then xs else t :: xs

@[inline] def smemMergeTags (xs ys : List (Nat × Nat)) : List (Nat × Nat) :=
  ys.foldl (fun acc t => smemAddTag t acc) xs

/-- Decidable cross-wave barrier-epoch staging-buffer discipline checker.
Tracks `(writtenSmemStages, readSmemStages)` of `(smemId, stageIdx)` pairs within each
barrier-free epoch, resets only on `.syncThreads`, and rejects any same-epoch RAW (`write -> read`)
or WAR (`read -> write`) on a shared staging slot (including across `forLoop` and
`pipelinedLoop` backedges). -/
def HStmt.checkBarrierEpoch : SmemEpochState → HStmt → Option SmemEpochState
  | _, .syncThreads => some ([], [])
  | (ws, rs), .stageToSmem smemId _ stageIdx _ =>
      let tag := (smemId, stageIdx)
      if smemTagIn tag rs then none else some (smemAddTag tag ws, rs)
  | (ws, rs), .tilePackBf16ToSmem smemId _ stageIdx =>
      let tag := (smemId, stageIdx)
      if smemTagIn tag rs then none else some (smemAddTag tag ws, rs)
  | (ws, rs), .loadFromSmem _ smemId stageIdx _ _ =>
      let tag := (smemId, stageIdx)
      if smemTagIn tag ws then none else some (ws, smemAddTag tag rs)
  | st, .seq a b =>
      match a.checkBarrierEpoch st with
      | none => none
      | some st1 => b.checkBarrierEpoch st1
  | st, .parGrid _ _ _ b => b.checkBarrierEpoch st
  | st, .condBranch _ _ t e =>
      match t.checkBarrierEpoch st, e.checkBarrierEpoch st with
      | some stT, some stE => some (smemMergeTags stT.1 stE.1, smemMergeTags stT.2 stE.2)
      | _, _ => none
  | st, .forLoop _ _ _ body =>
      match body.checkBarrierEpoch st with
      | none => none
      | some st1 =>
          match body.checkBarrierEpoch st1 with
          | none => none
          | some st2 => some (smemMergeTags st.1 st2.1, smemMergeTags st.2 st2.2)
  | st, .pipelinedLoop _ _ _ prolog s0 s1 epilog =>
      match prolog.checkBarrierEpoch st with
      | none => none
      | some stP =>
          match s0.checkBarrierEpoch stP with
          | none => none
          | some st0a =>
              match s1.checkBarrierEpoch st0a with
              | none => none
              | some st1a =>
                  match s0.checkBarrierEpoch st1a with
                  | none => none
                  | some st0b =>
                      match s1.checkBarrierEpoch st0b with
                      | none => none
                      | some st1b =>
                          match epilog.checkBarrierEpoch stP, epilog.checkBarrierEpoch st1b with
                          | some stE0, some stE1 =>
                              some (smemMergeTags stE0.1 stE1.1, smemMergeTags stE0.2 stE1.2)
                          | _, _ => none
  | st, _ => some st

/-- True iff every staging buffer read/write pair across all barrier-free epochs and loop
backedges is separated by an intervening `.syncThreads`. -/
def HStmt.checkBarrierDiscipline (s : HStmt) : Bool :=
  (s.checkBarrierEpoch ([], [])).isSome

def HKernel.wfForWgMatrixRefinement (hk : HKernel) (NW : Nat) : Bool :=
  let abi := buildAbiConfig hk
  let hoistOk :=
    match hk.hoistMatrixAddrs with
    | none => true
    | some hs =>
        hs.ctaTileWaves == NW && hs.ldParamId < hk.u32Params.length &&
        hs.waveRowColShift < 5 && 0 < hs.waveRowStride && hs.waveRowStride ≤ 64 &&
        hs.waveColMask ≤ 64 && 0 < hs.waveColStride && hs.waveColStride ≤ 64 &&
        hk.body.wfHoistSpec hs hk.smemTiles true
  hk.arch == "gfx1100" &&
  1 < NW && NW ≤ 16 && isPow2Bool NW &&
  hk.ctaThreads == NW * 32 &&
  hk.blockDim == (NW * 32, 1, 1) &&
  hk.tensors.length ≤ regMapPtrSlots &&
  hk.u32Params.length ≤ regMapU32Slots &&
  abi.enableWgIdX && abi.enableWgIdY &&
  !hk.smemTiles.isEmpty &&
  hk.body.wfWgMatRef NW hk.tensors.length hk.u32Params.length hk.smemTiles true &&
  hk.body.checkBarrierDiscipline &&
  hoistOk

/-- High-level weakest-precondition semantics for cooperative `NW`-wave double-buffered RDNA3
Wave32 WMMA matrix kernels. -/
inductive HWgMatrixExecWP (hk : HKernel) (NW : Nat) :
    HStmt → HWgMatrixState NW → (HWgMatrixState NW → Prop) → Prop where
  | skip (st : HWgMatrixState NW) {Q} (h : Q st) : HWgMatrixExecWP hk NW .skip st Q
  | syncThreads (st : HWgMatrixState NW) {Q} (h : Q st) : HWgMatrixExecWP hk NW .syncThreads st Q
  | mono {s : HStmt} {st : HWgMatrixState NW} {P Q} :
      HWgMatrixExecWP hk NW s st P → (∀ st', P st' → Q st') → HWgMatrixExecWP hk NW s st Q
  | seq {s₁ s₂ : HStmt} {st : HWgMatrixState NW} (P Q : HWgMatrixState NW → Prop) :
      HWgMatrixExecWP hk NW s₁ st P →
      (∀ st₁, P st₁ → HWgMatrixExecWP hk NW s₂ st₁ Q) →
      HWgMatrixExecWP hk NW (.seq s₁ s₂) st Q
  | parGrid {tag dims waves body} {st : HWgMatrixState NW} {Q} :
      HWgMatrixExecWP hk NW body st Q →
      HWgMatrixExecWP hk NW (.parGrid tag dims waves body) st Q
  | tileZero (dst : TileReg) (st : HWgMatrixState NW) {Q} :
      Q { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun _ _ => 0#32) } →
      HWgMatrixExecWP hk NW (.tileZero dst) st Q
  | loadMatrixTile (dst : TileReg) (tid ldParamId iterId iterScale iterBias : Nat)
      (isRowByWgY : Bool) (elems tx : Nat) (width : GWidth)
      (layout : MatrixTileSpec) (st : HWgMatrixState NW) {Q} :
      (let kTile := iterScale * (st.loopIters iterId).toNat + iterBias
       let ld := (st.u32s ldParamId).toNat
       match layout.rowMode with
       | .byWg =>
           let wg := if isRowByWgY then st.wgY else st.wgX
           (∀ w : Fin NW, 2 * ((16 * (NW * wg + w.val) + 16) * ld + (16 * kTile + 16)) < 2 ^ 32) ∧
           Q { st with
             vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
               st.hbm (st.ptrs tid + BitVec.ofNat 64
                 (matTileByteOff (NW * wg + w.val) kTile ld l + 4 * d))) }
       | rm =>
           let rowBase := evalMatrixRowBase rm isRowByWgY st.wgX st.wgY (st.loopIters iterId).toNat NW st.u32s
           (∀ w : Fin NW, 2 * ((rowBase + 16 * w.val + 16) * ld + (16 * kTile + 16)) < 2 ^ 32) ∧
           Q { st with
             vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
               st.hbm (st.ptrs tid + BitVec.ofNat 64
                 (matTileRowByteOff rowBase w.val kTile ld l + 4 * d))) }) →
      HWgMatrixExecWP hk NW
        (.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout) st Q
  | stageToSmem (smemId : Nat) (src : TileReg) (stageIdx : Nat) (width : GWidth)
      (st : HWgMatrixState NW) {Q} :
      (let spec := lookupSmemTile hk.smemTiles smemId
       Q { st with
         lds := stageToSmemWgLds NW st.lds (spec.stageOffset stageIdx)
           (fun w l d => st.readTile w src l d) }) →
      HWgMatrixExecWP hk NW (.stageToSmem smemId src stageIdx width) st Q
  | loadFromSmem (dst : TileReg) (smemId stageIdx : Nat) (width : GWidth) (waveSel : SmemWaveSel)
      (st : HWgMatrixState NW) {Q} :
      (let spec := lookupSmemTile hk.smemTiles smemId
       let off := spec.stageOffset stageIdx
       Q { st with
         vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l d =>
           let sliceOff := 512 * evalSmemWaveSel w.val waveSel
           if d < 4 then st.lds (off + sliceOff + matSmemFragOff 0 l + 4 * d)
           else st.lds (off + sliceOff + matSmemFragOff 1 l + 4 * (d - 4))) }) →
      HWgMatrixExecWP hk NW (.loadFromSmem dst smemId stageIdx width waveSel) st Q
  | tileMapElem (dst : TileReg) (op : HMapOp) (src0 src1 : HTileSrc) (flopsPerElem : Nat)
      (st : HWgMatrixState NW) {Q} :
      Q { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun l ele =>
          bvEvalValuOp (lowerMapOp op) (evalHTileSrc st w l ele src0)
            (if op.isUnaryWgMat then 0#32 else evalHTileSrc st w l ele src1) 0#32) } →
      HWgMatrixExecWP hk NW (.tileMapElem dst op src0 src1 flopsPerElem) st Q
  | tileRowReduce16 (dst : TileReg) (op : HMapOp) (flopsPerElem : Nat)
      (st : HWgMatrixState NW) {Q} :
      Q { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun l ele =>
          rowReduce16Op (lowerMapOp op) (fun l' => st.vregs w l' (tileRegBase dst + ele)) l) } →
      HWgMatrixExecWP hk NW (.tileRowReduce16 dst op flopsPerElem) st Q
  | tilePackBf16ToSmem (smemId : Nat) (src : TileReg) (stageIdx : Nat)
      (st : HWgMatrixState NW) {Q} :
      (let spec := lookupSmemTile hk.smemTiles smemId
       Q { st with
         lds := packBf16ToSmemWgLds NW st.lds (spec.stageOffset stageIdx)
           (fun w l ele => st.readTile w src l ele) }) →
      HWgMatrixExecWP hk NW (.tilePackBf16ToSmem smemId src stageIdx) st Q
  | tileContract (accDst srcA srcB accSrc : TileReg) (kind : HContractKind)
      (st : HWgMatrixState NW) {Q} :
      Q { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase accDst) 8
          (wmmaTileStep (st.vregs w) srcA srcB accSrc) } →
      HWgMatrixExecWP hk NW (.tileContract accDst srcA srcB accSrc kind) st Q
  | storeMatrixTile (srcAcc : TileReg) (tid ldParamId perStoreElems perStoreTx : Nat)
      (width : GWidth) (layout : MatrixTileSpec) (st : HWgMatrixState NW) {Q} :
      (let ld := (st.u32s ldParamId).toNat
       match layout.rowMode with
       | .byWg =>
           (∀ w : Fin NW, 16 * (NW * st.wgX + waveGridCol w.val layout) + 16 ≤ ld) ∧
           (∀ w : Fin NW,
             4 * ((16 * (NW * st.wgY + waveGridRow w.val layout) + 16) * ld +
                  (16 * (NW * st.wgX + waveGridCol w.val layout) + 16)) < 2 ^ 32) ∧
           Q { st with
             hbm := matStoreWgHbm NW st.hbm (st.ptrs tid) st.wgX st.wgY ld layout
               (fun w l ele => st.readTile w srcAcc l ele) }
       | _ =>
           let rowBase := evalStoreRowBase layout st.wgX st.wgY NW st.u32s
           (∀ w : Fin NW, 16 * waveGridCol w.val layout + 16 ≤ ld) ∧
           (∀ w : Fin NW,
             4 * ((rowBase + 16 * waveGridRow w.val layout + 16) * ld +
                  (16 * waveGridCol w.val layout + 16)) < 2 ^ 32) ∧
           Q { st with
             hbm := matStoreWgRowHbm NW st.hbm (st.ptrs tid) rowBase 0 ld layout
               (fun w l ele => st.readTile w srcAcc l ele) }) →
      HWgMatrixExecWP hk NW
        (.storeMatrixTile srcAcc tid ldParamId perStoreElems perStoreTx width layout) st Q
  | forLoop (Inv : Nat → HWgMatrixState NW → Prop) (n : Nat)
      {tag : String} {iterId : Nat} {trips : GDimExpr} {body : HStmt}
      {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop} :
      evalPipelinedLoopLim hk.u32Params st.u32s trips = BitVec.ofNat 32 n →
      n < 2 ^ 32 →
      Inv 0 { st with
        loopIters := bvSetIdx st.loopIters (iterId % 18) 0#32
        loopLims := bvSetIdx st.loopLims (iterId % 18) (BitVec.ofNat 32 n) } →
      (∀ i < n, ∀ stI, Inv i stI → stI.loopIters iterId = BitVec.ofNat 32 i) →
      (∀ i < n, ∀ stI, Inv i stI → HWgMatrixExecWP hk NW body stI (fun stN =>
        Inv (i + 1) { stN with loopIters := bvSetIdx stN.loopIters (iterId % 18) (stN.loopIters iterId + 1#32) })) →
      (∀ stN, Inv n stN → stN.loopIters iterId = BitVec.ofNat 32 n ∧ Q stN) →
      HWgMatrixExecWP hk NW (.forLoop tag iterId trips body) st Q
  | pipelinedLoop (Inv Mid : Nat → HWgMatrixState NW → Prop) (n : Nat)
      {tag : String} {iterId : Nat} {halfTrips : GDimExpr} {prolog s0 s1 epilog : HStmt}
      {st : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop} :
      st.loopIters iterId = 0#32 →
      st.loopLims iterId = BitVec.ofNat 32 n →
      n < 2 ^ 32 →
      HWgMatrixExecWP hk NW prolog st (Inv 0) →
      (∀ i < n, ∀ stI, Inv i stI → stI.loopIters iterId = BitVec.ofNat 32 i) →
      (∀ i < n, ∀ stI, Inv i stI → HWgMatrixExecWP hk NW s0 stI (Mid i)) →
      (∀ i < n, ∀ stM, Mid i stM → HWgMatrixExecWP hk NW s1 stM (fun stN =>
        Inv (i + 1) { stN with loopIters := bvSetIdx stN.loopIters (iterId % 18) (stN.loopIters iterId + 1#32) })) →
      (∀ stN, Inv n stN → stN.loopIters iterId = BitVec.ofNat 32 n) →
      (∀ stN, Inv n stN → HWgMatrixExecWP hk NW epilog stN Q) →
      HWgMatrixExecWP hk NW (.pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog) st Q

-- ===========================================================================
-- 4. ABI Prologue, Multi-Wave Addressing & Pipelined Loop Refinement
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
lemma collectPipelinedLoopInit_straightRO (u32Params : List String) :
    ∀ s : HStmt, IsStraightRO (collectPipelinedLoopInit u32Params s) = true
  | .pipelinedLoop _ iterId trips _ _ _ _ => by
      dsimp only [collectPipelinedLoopInit, emitLoopInit]
      cases trips with
      | param nm =>
          dsimp only
          split <;> simp [IsStraightRO]
      | _ => simp [IsStraightRO]
  | .parGrid _ _ _ b | .forLoop _ _ _ b => collectPipelinedLoopInit_straightRO u32Params b
  | .seq a b | .condBranch _ _ a b => by
      dsimp only [collectPipelinedLoopInit]
      have ha := collectPipelinedLoopInit_straightRO u32Params a
      have hb := collectPipelinedLoopInit_straightRO u32Params b
      cases h1 : collectPipelinedLoopInit u32Params a <;>
        cases h2 : collectPipelinedLoopInit u32Params b <;>
        simp_all [seqSkip, IsStraightRO]
  | .skip | .tileZero .. | .loadTile .. | .storeTile .. | .loadMatrixTile ..
  | .storeMatrixTile .. | .loadTileTail .. | .storeTileTail .. | .stageToSmem ..
  | .loadFromSmem .. | .tileMap .. | .tileMapElem .. | .tileRowReduce16 ..
  | .tilePackBf16ToSmem .. | .tileContract .. | .tileReduce ..
  | .tileScan .. | .syncThreads | .loadRows .. | .storeRows .. => rfl

lemma execStraightRO_letScalar {W : Nat} (dst : Nat) (op : GScalarOp) (s0 s1 : Nat)
    (st : BvWaveState W) :
    execStraightRO (.letScalar dst op s0 s1) st =
      execBvInstr ((compileAtomicInstr? (.letScalar dst op s0 s1)).getD .sNop) st := by
  cases op <;> rfl

lemma execStraightRO_atomic_mem {W : Nat} {s : GStmt} {ins : Cdna3Instr}
    (h : compileAtomicInstr? s = some ins) (st : BvWaveState W)
    (hns : ∀ a b, s ≠ .seq a b) (hnsk : s ≠ .skip) :
    execStraightRO s st = execBvInstr ins st := by
  cases s with
  | skip => exact absurd rfl hnsk
  | seq a b => exact absurd rfl (hns a b)
  | _ => simp [execStraightRO, h]

omit [OpLean.Lang.HwFp] in
lemma emitLoopInit_straightRO (iterId : Nat) (trips : GDimExpr) (u32Params : List String) :
    IsStraightRO (emitLoopInit (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) trips u32Params) = true := by
  dsimp only [emitLoopInit]
  cases trips with
  | param nm => dsimp only; split <;> simp [IsStraightRO]
  | _ => simp [IsStraightRO]

@[reducible] def ValidLoopTrips (u32Params : List String) : GDimExpr → Prop
  | .const n => n < 32768
  | .param nm => u32Params.length > 0 ∧ !nm.isEmpty
  | _ => False

lemma emitLoopInit_execRO (u32Params : List String) (u32s : Nat → BitVec 32)
    (hU32Len : u32Params.length ≤ regMapU32Slots) (iterId : Nat) (hIter : iterId < regMapLoopSlots) (trips : GDimExpr)
    (hTrips : ValidLoopTrips u32Params trips)
    (st₀ : BvWaveState 32) (lims₀ : Nat → BitVec 32)
    (hU : ∀ j, j < u32Params.length → st₀.sgprs (20 + j) = u32s j)
    (hL0 : ∀ id, id < regMapLoopSlots → st₀.sgprs (physLoopLimSgpr id) = lims₀ id) :
    let stF := execStraightRO (emitLoopInit (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) trips u32Params) st₀
    stF.vgprs = st₀.vgprs ∧
    (∀ reg, reg < 40 → stF.sgprs reg = st₀.sgprs reg) ∧
    (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopIterSgpr id) =
      if id = iterId then 0#32 else st₀.sgprs (physLoopIterSgpr id)) ∧
    (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopLimSgpr id) =
      bvSetIdx lims₀ (iterId % 18) (evalPipelinedLoopLim u32Params u32s trips) id) := by
  dsimp only [emitLoopInit, evalPipelinedLoopLim]
  have hi40 : 40 ≤ physLoopIterSgpr iterId := by simp [physLoopIterSgpr]
  have hl40 : 40 ≤ physLoopLimSgpr iterId := by simp [physLoopLimSgpr]; omega
  have hneIL : physLoopIterSgpr iterId ≠ physLoopLimSgpr iterId := by
    simp [physLoopIterSgpr, physLoopLimSgpr]
  have hCommon : ∀ (limIns : Cdna3Instr) (limVal : BitVec 32),
      (execBvInstr limIns (execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀)).vgprs = st₀.vgprs →
      (∀ reg < 40, (execBvInstr limIns (execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀)).sgprs reg = st₀.sgprs reg) →
      (execBvInstr limIns (execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀)).sgprs (physLoopIterSgpr iterId) = 0#32 →
      (∀ id < 18, id ≠ iterId → (execBvInstr limIns (execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀)).sgprs (physLoopIterSgpr id) = st₀.sgprs (physLoopIterSgpr id)) →
      (execBvInstr limIns (execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀)).sgprs (physLoopLimSgpr iterId) = limVal →
      (∀ id < 18, id ≠ iterId → (execBvInstr limIns (execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀)).sgprs (physLoopLimSgpr id) = st₀.sgprs (physLoopLimSgpr id)) →
      let stF := execBvInstr limIns (execBvInstr (.sMovkI32 (physLoopIterSgpr iterId) 0) st₀)
      stF.vgprs = st₀.vgprs ∧
      (∀ reg, reg < 40 → stF.sgprs reg = st₀.sgprs reg) ∧
      (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopIterSgpr id) =
        if id = iterId then 0#32 else st₀.sgprs (physLoopIterSgpr id)) ∧
      (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopLimSgpr id) =
        bvSetIdx lims₀ (iterId % 18) limVal id) := by
    intro limIns limVal hv hr hsI hIdI hsL hIdL
    refine ⟨hv, hr, ?_, ?_⟩
    · intro id hid
      by_cases heq : id = iterId
      · simp [heq, hsI]
      · simp [heq, hIdI id hid heq]
    · intro id hid
      by_cases heq : id = iterId
      · subst heq; simp [bvSetIdx, Nat.mod_eq_of_lt hid, hsL]
      · have hneMod : id ≠ iterId % 18 := by rw [Nat.mod_eq_of_lt hIter]; exact heq
        simp only [bvSetIdx_of_ne _ _ hneMod, hIdL id hid heq, hL0 id hid]
  cases trips with
  | const n =>
      simp only [execStraightRO_seq, execStraightRO_letScalar, compileAtomicInstr?, Option.getD_some]
      refine hCommon _ _ rfl (fun r hr => by
          simp [execBvInstr, bvSetIdx_of_ne _ _ (by omega : r ≠ physLoopLimSgpr iterId),
            bvSetIdx_of_ne _ _ (by omega : r ≠ physLoopIterSgpr iterId)])
        (by simp [execBvInstr, bvSetIdx_of_ne _ _ hneIL, bvSetIdx_same])
        (fun id hid heq => by
          have hne1 : physLoopIterSgpr id ≠ physLoopLimSgpr iterId := by
            simp [physLoopIterSgpr, physLoopLimSgpr]; omega
          have hne2 : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
            simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
          simp [execBvInstr, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2])
        (by simp [execBvInstr, bvSetIdx_same, bv_signExtend_ofNat16_lt n hTrips])
        (fun id hid heq => by
          have hne1 : physLoopLimSgpr id ≠ physLoopLimSgpr iterId := by
            simp [physLoopLimSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
          have hne2 : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
            simp [physLoopLimSgpr, physLoopIterSgpr]; omega
          simp [execBvInstr, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2])
  | param nm =>
      dsimp only
      cases hfp : findParamIdx? u32Params nm with
      | none =>
          simp only [execStraightRO_seq, execStraightRO_letScalar, compileAtomicInstr?, Option.getD_some]
          refine hCommon _ _ rfl (fun r hr => by
              simp [execBvInstr, bvSetIdx_of_ne _ _ (by omega : r ≠ physLoopLimSgpr iterId),
                bvSetIdx_of_ne _ _ (by omega : r ≠ physLoopIterSgpr iterId)])
            (by simp [execBvInstr, bvSetIdx_of_ne _ _ hneIL, bvSetIdx_same])
            (fun id hid heq => by
              have hne1 : physLoopIterSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopIterSgpr, physLoopLimSgpr]; omega
              have hne2 : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              simp [execBvInstr, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2])
            (by simp [execBvInstr, bvSetIdx_same])
            (fun id hid heq => by
              have hne1 : physLoopLimSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopLimSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              have hne2 : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopLimSgpr, physLoopIterSgpr]; omega
              simp [execBvInstr, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2])
      | some j =>
          have hjLt : j < u32Params.length := by
            simp only [findParamIdx?, Option.map_eq_some_iff] at hfp
            rcases hfp with ⟨⟨a, b⟩, hfind, hb⟩
            have hmem := List.mem_of_find?_eq_some hfind
            rcases List.mem_iff_getElem.mp hmem with ⟨k, hk, heq⟩
            have hkLen : k < u32Params.length := by simpa using hk
            have hIdx : (u32Params.zipIdx[k]'hk).2 = k := by simp
            have hbe : b = k := by have h2 := congrArg Prod.snd heq; rw [hIdx] at h2; exact h2.symm
            omega
          have hjMod : j % 16 = j := Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hjLt hU32Len)
          have h20ne : 20 + j % 16 ≠ physLoopIterSgpr iterId := by
            simp [physLoopIterSgpr]; omega
          simp only [execStraightRO_seq, execStraightRO_letScalar, compileAtomicInstr?, Option.getD_some]
          refine hCommon _ _ rfl (fun r hr => by
              simp [execBvInstr, bvSetIdx_of_ne _ _ (by omega : r ≠ physLoopLimSgpr iterId),
                bvSetIdx_of_ne _ _ (by omega : r ≠ physLoopIterSgpr iterId)])
            (by simp [execBvInstr, bvSetIdx_of_ne _ _ hneIL, bvSetIdx_same])
            (fun id hid heq => by
              have hne1 : physLoopIterSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopIterSgpr, physLoopLimSgpr]; omega
              have hne2 : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              simp [execBvInstr, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2])
            (by dsimp only [execBvInstr]; rw [bvSetIdx_same, bvSetIdx_of_ne _ _ h20ne, hjMod, hU j hjLt])
            (fun id hid heq => by
              have hne1 : physLoopLimSgpr id ≠ physLoopLimSgpr iterId := by
                simp [physLoopLimSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIter]; omega
              have hne2 : physLoopLimSgpr id ≠ physLoopIterSgpr iterId := by
                simp [physLoopLimSgpr, physLoopIterSgpr]; omega
              simp [execBvInstr, bvSetIdx_of_ne _ _ hne1, bvSetIdx_of_ne _ _ hne2])
  | add _ _ | sub _ _ | mul _ _ | div _ _ | max _ _ | min _ _ => exact False.elim hTrips

omit [OpLean.Lang.HwFp] in
lemma tripsOk_to_hTr {u32Params : List String} {trips : GDimExpr}
    (h : (match trips with | .const n => decide (n < 32768) | .param nm => decide (u32Params.length > 0) && !nm.isEmpty | _ => false) = true) :
    ValidLoopTrips u32Params trips := by
  cases trips with
  | const n => simpa using h
  | param nm => dsimp only [ValidLoopTrips]; simpa [Bool.and_eq_true, decide_eq_true_eq] using h
  | add _ _ | sub _ _ | mul _ _ | div _ _ | max _ _ | min _ _ => exact Bool.noConfusion h

lemma collectPipelinedLoopInit_execRO (u32Params : List String) (u32s : Nat → BitVec 32)
    (ptrLen : Nat) (smems : List SmemTileSpec) (NW : Nat) (hU32Len : u32Params.length ≤ regMapU32Slots) :
    ∀ (s : HStmt) (allow : Bool),
      s.wfWgMatRef NW ptrLen u32Params.length smems allow = true →
      ∀ (st₀ : BvWaveState 32) (lims₀ : Nat → BitVec 32),
        (∀ j, j < u32Params.length → st₀.sgprs (20 + j) = u32s j) →
        (∀ id, id < regMapLoopSlots → st₀.sgprs (physLoopIterSgpr id) = 0#32) →
        (∀ id, id < regMapLoopSlots → st₀.sgprs (physLoopLimSgpr id) = lims₀ id) →
        let stF := execStraightRO (collectPipelinedLoopInit u32Params s) st₀
        stF.vgprs = st₀.vgprs ∧
        (∀ reg, reg < 40 → stF.sgprs reg = st₀.sgprs reg) ∧
        (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopIterSgpr id) = 0#32) ∧
        (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopLimSgpr id) =
          collectPipelinedLoopLims u32Params u32s s lims₀ id)
  | .skip, _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .syncThreads, _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .tileZero .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .loadMatrixTile .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .stageToSmem .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .loadFromSmem .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .tileMapElem .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .tileRowReduce16 .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .tilePackBf16ToSmem .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .tileContract .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .storeMatrixTile .., _, _, st₀, _, _, hI0, hL0 => ⟨rfl, fun _ _ => rfl, hI0, hL0⟩
  | .loadTile .., _, hsWf, _, _, _, _, _ | .storeTile .., _, hsWf, _, _, _, _, _
  | .tileMap .., _, hsWf, _, _, _, _, _ | .tileReduce .., _, hsWf, _, _, _, _, _
  | .tileScan .., _, hsWf, _, _, _, _, _
  | .loadRows .., _, hsWf, _, _, _, _, _ | .storeRows .., _, hsWf, _, _, _, _, _
  | .condBranch .., _, hsWf, _, _, _, _, _
  | .loadTileTail .., _, hsWf, _, _, _, _, _ | .storeTileTail .., _, hsWf, _, _, _, _, _ => by
      simp [HStmt.wfWgMatRef] at hsWf
  | .parGrid _ _ _ b, allow, hsWf, st₀, lims₀, hU, hI0, hL0 => by
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true] at hsWf
      exact collectPipelinedLoopInit_execRO u32Params u32s ptrLen smems NW hU32Len
        b allow hsWf.2 st₀ lims₀ hU hI0 hL0
  | .forLoop _ _ _ b, allow, hsWf, st₀, lims₀, hU, hI0, hL0 => by
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true] at hsWf
      exact collectPipelinedLoopInit_execRO u32Params u32s ptrLen smems NW hU32Len
        b false hsWf.2 st₀ lims₀ hU hI0 hL0
  | .seq a b, allow, hsWf, st₀, lims₀, hU, hI0, hL0 => by
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true] at hsWf
      have ha := collectPipelinedLoopInit_execRO u32Params u32s ptrLen smems NW hU32Len
        a allow hsWf.1 st₀ lims₀ hU hI0 hL0
      set st1 := execStraightRO (collectPipelinedLoopInit u32Params a) st₀
      have hU1 : ∀ j, j < u32Params.length → st1.sgprs (20 + j) = u32s j := fun j hj => by
        rw [ha.2.1 (20 + j) (by omega), hU j hj]
      have hb := collectPipelinedLoopInit_execRO u32Params u32s ptrLen smems NW hU32Len
        b allow hsWf.2 st1 (collectPipelinedLoopLims u32Params u32s a lims₀) hU1 ha.2.2.1 ha.2.2.2
      have hSeqEq : execStraightRO (seqSkip (collectPipelinedLoopInit u32Params a)
          (collectPipelinedLoopInit u32Params b)) st₀ =
          execStraightRO (collectPipelinedLoopInit u32Params b) st1 := by
        dsimp only [st1]
        cases collectPipelinedLoopInit u32Params a <;>
          cases collectPipelinedLoopInit u32Params b <;>
          simp [seqSkip]
      dsimp only [collectPipelinedLoopInit]
      rw [hSeqEq]
      exact ⟨hb.1.trans ha.1, fun r hr => (hb.2.1 r hr).trans (ha.2.1 r hr), hb.2.2.1, hb.2.2.2⟩
  | .pipelinedLoop _ iterId halfTrips _ _ _ _, allow, hsWf, st₀, lims₀, hU, hI0, hL0 => by
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨_, hIter⟩, hTripsOk⟩, _⟩, _⟩, _⟩, _⟩
      have hTr := tripsOk_to_hTr hTripsOk
      have hEm := emitLoopInit_execRO u32Params u32s hU32Len iterId hIter halfTrips hTr st₀ lims₀ hU hL0
      dsimp only at hEm
      dsimp only [collectPipelinedLoopInit, collectPipelinedLoopLims]
      refine ⟨hEm.1, hEm.2.1, fun id hid => ?_, hEm.2.2.2⟩
      rw [hEm.2.2.1 id hid]; split <;> [rfl; exact hI0 id hid]

omit [OpLean.Lang.HwFp] in
lemma foldl_seq_straightRO (xs : List GStmt) (hxs : ∀ x ∈ xs, IsStraightRO x = true)
    (acc : GStmt) (hacc : IsStraightRO acc = true) :
    IsStraightRO (xs.foldl GStmt.seq acc) = true := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons x rest ih =>
      exact ih (fun y hy => hxs y (List.mem_cons_of_mem x hy)) _
        (by simp [IsStraightRO, hacc, hxs x List.mem_cons_self])

lemma foldl_seq_execStraightRO {W : Nat} (xs : List GStmt)
    (hxs : ∀ x ∈ xs, (compileAtomicInstr? x).isSome ∧ (∀ a b, x ≠ .seq a b) ∧ x ≠ .skip)
    (acc : GStmt) (st₀ : BvWaveState W) :
    execStraightRO (xs.foldl GStmt.seq acc) st₀ =
      xs.foldl (fun c x => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) (execStraightRO acc st₀) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x rest ih =>
      have hx := hxs x List.mem_cons_self
      obtain ⟨ins, hins⟩ := Option.isSome_iff_exists.mp hx.1
      have hex : ∀ st : BvWaveState W, execStraightRO x st = execBvInstr ((compileAtomicInstr? x).getD .sNop) st :=
        fun st => by rw [execStraightRO_atomic_mem hins st hx.2.1 hx.2.2, hins]; rfl
      simp only [List.foldl_cons]
      rw [ih (fun y hy => hxs y (List.mem_cons_of_mem x hy)) (GStmt.seq acc x), execStraightRO_seq, hex]

-- ---- Multi-wave straight-line operation helpers ----

omit [OpLean.Lang.HwFp] in
lemma emitZeroVgprSpan_straightRO (base : Nat) :
    ∀ n : Nat, IsStraightRO (emitZeroVgprSpan base n) = true
  | 0 => rfl
  | 1 => rfl
  | n + 2 => by simp [emitZeroVgprSpan, IsStraightRO, emitZeroVgprSpan_straightRO (base + 1) (n + 1)]

lemma emitZeroVgprSpan_execRO :
    ∀ (n base : Nat) (bv₀ : BvWaveState 32),
      let bvF := execStraightRO (emitZeroVgprSpan base n) bv₀
      bvF.sgprs = bv₀.sgprs ∧
      bvF.vgprs = hWriteSpan bv₀.vgprs base n (fun _ _ => 0#32)
  | 0, _, bv₀ => ⟨rfl, rfl⟩
  | 1, base, bv₀ => by
      simp only [emitZeroVgprSpan, execStraightRO, compileAtomicInstr?, execBvInstr]
      rcases bvWriteSpanDwords_vgpr_summary bv₀ base 1 _ with ⟨_, _, _, cs, _, _, cv⟩
      refine ⟨cs, ?_⟩
      simpa [bvEvalValuOp, bvEvalValuSrc, show BitVec.ofNat 32 0 = 0#32 from rfl] using cv
  | n + 2, base, bv₀ => by
      simp only [emitZeroVgprSpan, execStraightRO_seq]
      set b1 := execStraightRO (.valuOp (GRegSpan.v base 1) .mov [.imm 0] 0) bv₀
      have hb1 : b1 = execBvInstr (.vAluOp .mov (GRegSpan.v base 1) [.imm 0]) bv₀ := rfl
      have ih := emitZeroVgprSpan_execRO (n + 1) (base + 1) b1
      rcases bvWriteSpanDwords_vgpr_summary bv₀ base 1 _ with ⟨_, _, _, cs0, _, _, cv0⟩
      refine ⟨ih.1.trans (by rw [hb1]; exact cs0), ?_⟩
      rw [ih.2, hb1]; dsimp only [execBvInstr]; rw [cv0]
      have hcz : ∀ (vregs : Fin 32 → Nat → BitVec 32) (b m : Nat),
          hWriteSpan (hWriteSpan vregs b 1 (fun _ _ => 0#32)) (b + 1) m (fun _ _ => 0#32) =
          hWriteSpan vregs b (m + 1) (fun _ _ => 0#32) := by
        intro vregs b m
        funext l r
        by_cases hlt : r < b
        · rw [hWriteSpan_lt _ l (by omega : r < b + 1), hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]
        · by_cases heq : r = b
          · subst heq
            have hL := hWriteSpan_in (base := r) vregs l (by omega : 0 < 1) (vals := fun _ _ => 0#32)
            have hR := hWriteSpan_in (base := r) vregs l (by omega : 0 < m + 1) (vals := fun _ _ => 0#32)
            rw [hWriteSpan_lt _ l (by omega : r < r + 1)]
            simpa using hL.trans hR.symm
          · by_cases hin : r < b + (m + 1)
            · obtain ⟨d, rfl⟩ : ∃ d, r = b + 1 + d := ⟨r - (b + 1), by omega⟩
              have hd : d < m := by omega
              rw [hWriteSpan_in _ l hd, show b + 1 + d = b + (1 + d) by omega,
                hWriteSpan_in _ l (by omega : 1 + d < m + 1)]
            · rw [hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega), hWriteSpan_ge _ l (by omega)]
      simpa [execBvInstr, bvEvalValuOp, bvEvalValuSrc] using hcz bv₀.vgprs base (n + 1)

omit [OpLean.Lang.HwFp] in
lemma fin32_hoist_decomp :
    ∀ l : Fin 32,
      ((BitVec.ofNat 32 31 &&& BitVec.ofNat 32 l.val) = BitVec.ofNat 32 l.val) ∧
      ((BitVec.ofNat 32 1 &&& BitVec.ofNat 32 l.val) = BitVec.ofNat 32 (l.val % 2)) ∧
      ((BitVec.ofNat 32 1 &&& BitVec.ofNat 32 (l.val / 2)) = BitVec.ofNat 32 ((l.val / 2) % 2)) ∧
      ((BitVec.ofNat 32 (l.val % 2) ^^^ BitVec.ofNat 32 ((l.val / 2) % 2)) <<< ((4#32).toNat &&& 31) =
        BitVec.ofNat 32 (((l.val % 2) ^^^ ((l.val / 2) % 2)) * 16)) ∧
      ((BitVec.ofNat 32 (l.val / 2) <<< ((5#32).toNat &&& 31)) = BitVec.ofNat 32 ((l.val / 2) * 32)) ∧
      ((BitVec.ofNat 32 15 &&& BitVec.ofNat 32 l.val) = BitVec.ofNat 32 (l.val % 16)) ∧
      ((BitVec.ofNat 32 1 &&& BitVec.ofNat 32 (l.val % 16)) = BitVec.ofNat 32 ((l.val % 16) % 2)) ∧
      ((BitVec.ofNat 32 1 ^^^ BitVec.ofNat 32 ((l.val % 16) % 2)) = BitVec.ofNat 32 (1 ^^^ ((l.val % 16) % 2))) ∧
      ((BitVec.ofNat 32 ((l.val % 16) % 2) <<< ((4#32).toNat &&& 31)) = BitVec.ofNat 32 (((l.val % 16) % 2) * 16)) ∧
      ((BitVec.ofNat 32 (1 ^^^ ((l.val % 16) % 2)) <<< ((4#32).toNat &&& 31)) = BitVec.ofNat 32 ((1 ^^^ ((l.val % 16) % 2)) * 16)) ∧
      ((BitVec.ofNat 32 (l.val % 16) <<< ((5#32).toNat &&& 31)) = BitVec.ofNat 32 ((l.val % 16) * 32)) ∧
      (BitVec.ofNat 32 ((l.val % 16) * 32) + BitVec.ofNat 32 (((l.val % 16) % 2) * 16) =
        BitVec.ofNat 32 (matSmemFragOff 0 l)) ∧
      (BitVec.ofNat 32 ((l.val % 16) * 32) + BitVec.ofNat 32 ((1 ^^^ ((l.val % 16) % 2)) * 16) =
        BitVec.ofNat 32 (matSmemFragOff 1 l)) := by
  decide

lemma execStraightRO_valuOp1 (d : Nat) (op : GValuOp) (srcs : List GValuSrc) (st : BvWaveState 32) :
    let st' := execStraightRO (.valuOp (GRegSpan.v d 1) op srcs 0) st
    st'.sgprs = st.sgprs ∧
    (∀ l : Fin 32, st'.vgprs l d = bvEvalValuOp op
      (bvEvalValuSrc st l (srcs[0]?.getD (.imm 0)))
      (bvEvalValuSrc st l (srcs[1]?.getD (.imm 0)))
      (bvEvalValuSrc st l (srcs[2]?.getD (.imm 0)))) ∧
    (∀ l : Fin 32, ∀ r : Nat, r ≠ d → st'.vgprs l r = st.vgprs l r) := by
  refine ⟨?_, fun l => ?_, fun l r hr => ?_⟩
  · simp only [execStraightRO_valuOp, execBvInstr]
    exact (bvWriteSpanDwords_vgpr_summary _ _ _ _).2.2.2.1
  · simp only [execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same]
  · simp only [execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ hr]

omit [OpLean.Lang.HwFp] in
lemma emitMatrixAddrHoistPrologue_straightRO (hs : MatrixAddrHoistSpec) :
    IsStraightRO (emitMatrixAddrHoistPrologue hs) = true := by
  unfold emitMatrixAddrHoistPrologue
  by_cases h1 : (hs.waveRowColShift == 0) = true <;>
    by_cases h2 : (hs.waveRowStride == 1) = true <;>
    by_cases h3 : (hs.waveColStride == 1) = true <;>
    simp [h1, h2, h3, IsStraightRO, emitZeroVgprSpan_straightRO]

lemma hoistPhase0_execRO (NW : Nat) (hNwLe : NW ≤ 16) (w : Fin NW) (st₀ : BvWaveState 32)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) :
    let p0 := GStmt.seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 9 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .shr [.imm 1, .reg (GRegSpan.v 8 1)] 0)
            (.valuOp (GRegSpan.v 11 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)))
    let st1 := execStraightRO p0 st₀
    st1.sgprs = st₀.sgprs ∧
    (∀ l : Fin 32, st1.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
    (∀ l : Fin 32, st1.vgprs l 8 = BitVec.ofNat 32 l.val) ∧
    (∀ l : Fin 32, st1.vgprs l 9 = BitVec.ofNat 32 w.val) ∧
    (∀ l : Fin 32, st1.vgprs l 10 = BitVec.ofNat 32 (l.val / 2)) ∧
    (∀ l : Fin 32, st1.vgprs l 11 = BitVec.ofNat 32 (l.val % 2)) ∧
    (∀ l : Fin 32, ∀ r : Nat, 12 ≤ r → st1.vgprs l r = st₀.vgprs l r) := by
  have hw27 : w.val < 2 ^ 27 := Nat.lt_of_lt_of_le w.isLt (by omega)
  have a1 := execStraightRO_valuOp1 8 .and_ [.imm 31, .reg (GRegSpan.v 0 1)] st₀
  set x1 := execStraightRO (.valuOp (GRegSpan.v 8 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0) st₀
  have a2 := execStraightRO_valuOp1 9 .shr [.imm 5, .reg (GRegSpan.v 0 1)] x1
  set x2 := execStraightRO (.valuOp (GRegSpan.v 9 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0) x1
  have a3 := execStraightRO_valuOp1 10 .shr [.imm 1, .reg (GRegSpan.v 8 1)] x2
  set x3 := execStraightRO (.valuOp (GRegSpan.v 10 1) .shr [.imm 1, .reg (GRegSpan.v 8 1)] 0) x2
  have a4 := execStraightRO_valuOp1 11 .and_ [.imm 1, .reg (GRegSpan.v 8 1)] x3
  have hv0_1 : ∀ l : Fin 32, x1.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by
    rw [a1.2.2 l 0 (by omega), hV0 l]
  have hv8_1 : ∀ l : Fin 32, x1.vgprs l 8 = BitVec.ofNat 32 l.val := fun l => by
    rw [a1.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, hV0 l]
    exact (bv32_lane_w_split hw27 l.isLt).2
  have hv0_2 : ∀ l : Fin 32, x2.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by
    rw [a2.2.2 l 0 (by omega), hv0_1 l]
  have hv8_2 : ∀ l : Fin 32, x2.vgprs l 8 = BitVec.ofNat 32 l.val := fun l => by
    rw [a2.2.2 l 8 (by omega), hv8_1 l]
  have hv9_2 : ∀ l : Fin 32, x2.vgprs l 9 = BitVec.ofNat 32 w.val := fun l => by
    rw [a2.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, hv0_1 l]
    exact (bv32_lane_w_split hw27 l.isLt).1
  have hv0_3 : ∀ l : Fin 32, x3.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by
    rw [a3.2.2 l 0 (by omega), hv0_2 l]
  have hv8_3 : ∀ l : Fin 32, x3.vgprs l 8 = BitVec.ofNat 32 l.val := fun l => by
    rw [a3.2.2 l 8 (by omega), hv8_2 l]
  have hv9_3 : ∀ l : Fin 32, x3.vgprs l 9 = BitVec.ofNat 32 w.val := fun l => by
    rw [a3.2.2 l 9 (by omega), hv9_2 l]
  have hv10_3 : ∀ l : Fin 32, x3.vgprs l 10 = BitVec.ofNat 32 (l.val / 2) := fun l => by
    rw [a3.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, hv8_2 l]
    exact (fin32_l_decomp l).1
  have hEq : execStraightRO
      (.seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 9 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .shr [.imm 1, .reg (GRegSpan.v 8 1)] 0)
            (.valuOp (GRegSpan.v 11 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)))) st₀ =
      execStraightRO (.valuOp (GRegSpan.v 11 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0) x3 := by
    simp only [x3, x2, x1, execStraightRO_seq]
  dsimp only; rw [hEq]
  refine ⟨a4.1.trans (a3.1.trans (a2.1.trans a1.1)),
    fun l => by rw [a4.2.2 l 0 (by omega), hv0_3 l],
    fun l => by rw [a4.2.2 l 8 (by omega), hv8_3 l],
    fun l => by rw [a4.2.2 l 9 (by omega), hv9_3 l],
    fun l => by rw [a4.2.2 l 10 (by omega), hv10_3 l],
    fun l => by
      rw [a4.2.1 l]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, hv8_3 l]
      exact (fin32_hoist_decomp l).2.1,
    fun l r hr => by rw [a4.2.2 l r (by omega), a3.2.2 l r (by omega), a2.2.2 l r (by omega), a1.2.2 l r (by omega)]⟩

lemma hoistPhaseBase_execRO (NW : Nat) (hNw1 : 1 < NW) (hNwLe : NW ≤ 16)
    (hNwPow : isPow2Bool NW = true) (hs : MatrixAddrHoistSpec) (hCta : hs.ctaTileWaves = NW)
    (hLdLt : hs.ldParamId < 16) (w : Fin NW) (ld : Nat)
    (stCur : BvWaveState 32) (dstWg wgSgpr wgVal : Nat)
    (hWg : wgSgpr = 2 ∨ wgSgpr = 3) (hDw : dstWg = 1 ∨ dstWg = 2)
    (hSwg : stCur.sgprs wgSgpr = BitVec.ofNat 32 wgVal)
    (hSld' : stCur.sgprs (20 + hs.ldParamId % 16) = BitVec.ofNat 32 ld)
    (hv9 : ∀ l : Fin 32, stCur.vgprs l 9 = BitVec.ofNat 32 w.val)
    (hv10 : ∀ l : Fin 32, stCur.vgprs l 10 = BitVec.ofNat 32 (l.val / 2))
    (hv11 : ∀ l : Fin 32, stCur.vgprs l 11 = BitVec.ofNat 32 (l.val % 2)) :
    let pTile :=
      GStmt.seq (.letScalar 36 (.shl (Nat.log2 (max 1 hs.ctaTileWaves) + 4)) wgSgpr 0)
      (.seq (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 4, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v dstWg 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v dstWg 1)] 0)
      (.seq (.valuOp (GRegSpan.v dstWg 1) .mulLo [.reg (GRegSpan.s (20 + hs.ldParamId % 16) 1), .reg (GRegSpan.v dstWg 1)] 0)
      (.seq (.valuOp (GRegSpan.v dstWg 1) .shl [.imm 1, .reg (GRegSpan.v dstWg 1)] 0)
            (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 11 1), .imm 4, .reg (GRegSpan.v dstWg 1)] 0)))))
    let stN := execStraightRO pTile stCur
    (∀ s ≠ 36, stN.sgprs s = stCur.sgprs s) ∧
    (∀ l : Fin 32, ∀ r : Nat, r ≠ dstWg → stN.vgprs l r = stCur.vgprs l r) ∧
    (∀ l : Fin 32, stN.vgprs l dstWg = BitVec.ofNat 32 (matTileByteOff (NW * wgVal + w.val) 0 ld l)) := by
  have hPow2 := (pow2_props_le16 ⟨NW, by omega⟩ hNwPow).1
  have hLog2Le : Nat.log2 NW ≤ 4 := (pow2_props_le16 ⟨NW, by omega⟩ hNwPow).2.1
  have hCtaSh : Nat.log2 (max 1 hs.ctaTileWaves) + 4 = Nat.log2 NW + 4 := by
    rw [hCta, Nat.max_eq_right (by omega : 1 ≤ NW)]
  have hCtaShLt : Nat.log2 NW + 4 < 32 := by omega
  have hLd35 : 20 + hs.ldParamId % 16 ≤ 35 := by omega
  set y0 := execStraightRO (.letScalar 36 (.shl (Nat.log2 (max 1 hs.ctaTileWaves) + 4)) wgSgpr 0) stCur
  have hy0_sg : ∀ s ≠ 36, y0.sgprs s = stCur.sgprs s := fun s hs' => by
    simp [y0, execStraightRO_letScalar_shl, execBvInstr, bvSetIdx_of_ne _ _ hs']
  have hy0_36 : y0.sgprs 36 = BitVec.ofNat 32 (16 * (NW * wgVal)) := by
    simp only [y0, execStraightRO_letScalar_shl, execBvInstr, bvSetIdx_same, hSwg, hCtaSh,
      bv32_shl_nat_eq hCtaShLt, Nat.pow_add, show 2 ^ 4 = 16 by decide, hPow2]
    congr 1; ring
  have hy0_vg : y0.vgprs = stCur.vgprs := rfl
  have b1 := execStraightRO_valuOp1 dstWg .lshlAdd [.reg (GRegSpan.v 9 1), .imm 4, .reg (GRegSpan.v 10 1)] y0
  set y1 := execStraightRO (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 4, .reg (GRegSpan.v 10 1)] 0) y0
  have hy1_dst : ∀ l : Fin 32, y1.vgprs l dstWg = BitVec.ofNat 32 (16 * w.val + l.val / 2) := fun l => by
    rw [b1.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hy0_vg, hv9 l, hv10 l, bv32_ofNat_shl_eq (by decide : 4 < 32), show 2 ^ 4 = 16 by decide, ← BitVec.ofNat_add]
    congr 1; ring
  have hy1_ne : ∀ l r, r ≠ dstWg → y1.vgprs l r = stCur.vgprs l r := fun l r hr => by
    rw [b1.2.2 l r hr, hy0_vg]
  have b2 := execStraightRO_valuOp1 dstWg .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v dstWg 1)] y1
  set y2 := execStraightRO (.valuOp (GRegSpan.v dstWg 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v dstWg 1)] 0) y1
  have hy2_dst : ∀ l : Fin 32, y2.vgprs l dstWg = BitVec.ofNat 32 (16 * (NW * wgVal + w.val) + l.val / 2) := fun l => by
    rw [b2.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.s, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [b1.1, hy0_36, hy1_dst l, ← BitVec.ofNat_add]
    congr 1; ring
  have hy2_ne : ∀ l r, r ≠ dstWg → y2.vgprs l r = stCur.vgprs l r := fun l r hr => by
    rw [b2.2.2 l r hr, hy1_ne l r hr]
  have b3 := execStraightRO_valuOp1 dstWg .mulLo [.reg (GRegSpan.s (20 + hs.ldParamId % 16) 1), .reg (GRegSpan.v dstWg 1)] y2
  set y3 := execStraightRO (.valuOp (GRegSpan.v dstWg 1) .mulLo [.reg (GRegSpan.s (20 + hs.ldParamId % 16) 1), .reg (GRegSpan.v dstWg 1)] 0) y2
  have hy2_sld : y2.sgprs (20 + hs.ldParamId % 16) = BitVec.ofNat 32 ld := by
    rw [b2.1, b1.1, hy0_sg _ (by omega), hSld']
  have hy3_dst : ∀ l : Fin 32, y3.vgprs l dstWg = BitVec.ofNat 32 ((16 * (NW * wgVal + w.val) + l.val / 2) * ld) := fun l => by
    rw [b3.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.s, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hy2_sld, hy2_dst l, ← BitVec.ofNat_mul]
    congr 1; ring
  have hy3_ne : ∀ l r, r ≠ dstWg → y3.vgprs l r = stCur.vgprs l r := fun l r hr => by
    rw [b3.2.2 l r hr, hy2_ne l r hr]
  have b4 := execStraightRO_valuOp1 dstWg .shl [.imm 1, .reg (GRegSpan.v dstWg 1)] y3
  set y4 := execStraightRO (.valuOp (GRegSpan.v dstWg 1) .shl [.imm 1, .reg (GRegSpan.v dstWg 1)] 0) y3
  have hy4_dst : ∀ l : Fin 32, y4.vgprs l dstWg = BitVec.ofNat 32 (2 * ((16 * (NW * wgVal + w.val) + l.val / 2) * ld)) := fun l => by
    rw [b4.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hy3_dst l, bv32_ofNat_shl_eq (by decide : 1 < 32), show 2 ^ 1 = 2 by decide]
    congr 1; ring
  have hy4_ne : ∀ l r, r ≠ dstWg → y4.vgprs l r = stCur.vgprs l r := fun l r hr => by
    rw [b4.2.2 l r hr, hy3_ne l r hr]
  have b5 := execStraightRO_valuOp1 dstWg .lshlAdd [.reg (GRegSpan.v 11 1), .imm 4, .reg (GRegSpan.v dstWg 1)] y4
  have hy4_v11 : ∀ l : Fin 32, y4.vgprs l 11 = BitVec.ofNat 32 (l.val % 2) := fun l => by
    rw [hy4_ne l 11 (by omega), hv11 l]
  have hStepEq :
      execStraightRO
        (.seq (.letScalar 36 (.shl (Nat.log2 (max 1 hs.ctaTileWaves) + 4)) wgSgpr 0)
        (.seq (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 4, .reg (GRegSpan.v 10 1)] 0)
        (.seq (.valuOp (GRegSpan.v dstWg 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v dstWg 1)] 0)
        (.seq (.valuOp (GRegSpan.v dstWg 1) .mulLo [.reg (GRegSpan.s (20 + hs.ldParamId % 16) 1), .reg (GRegSpan.v dstWg 1)] 0)
        (.seq (.valuOp (GRegSpan.v dstWg 1) .shl [.imm 1, .reg (GRegSpan.v dstWg 1)] 0)
              (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 11 1), .imm 4, .reg (GRegSpan.v dstWg 1)] 0)))))) stCur =
      execStraightRO (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 11 1), .imm 4, .reg (GRegSpan.v dstWg 1)] 0) y4 := by
    simp only [y4, y3, y2, y1, y0, execStraightRO_seq]
  dsimp only; rw [hStepEq]
  refine ⟨fun s hs' => by rw [b5.1, b4.1, b3.1, b2.1, b1.1, hy0_sg s hs'],
    fun l r hr => by rw [b5.2.2 l r hr, hy4_ne l r hr], fun l => ?_⟩
  rw [b5.2.1 l]
  simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
    List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
  rw [hy4_v11 l, hy4_dst l, bv32_ofNat_shl_eq (by decide : 4 < 32), show 2 ^ 4 = 16 by decide, ← BitVec.ofNat_add]
  congr 1; simp only [matTileByteOff]; ring

lemma hoistPhaseLdsW_execRO {NW : Nat} (w : Fin NW) (st3 : BvWaveState 32)
    (hv9_3 : ∀ l : Fin 32, st3.vgprs l 9 = BitVec.ofNat 32 w.val)
    (hv10_3 : ∀ l : Fin 32, st3.vgprs l 10 = BitVec.ofNat 32 (l.val / 2))
    (hv11_3 : ∀ l : Fin 32, st3.vgprs l 11 = BitVec.ofNat 32 (l.val % 2)) :
    let pLdsW :=
      GStmt.seq (.valuOp (GRegSpan.v 3 1) .and_ [.imm 1, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.v 11 1), .reg (GRegSpan.v 3 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 4, .reg (GRegSpan.v 3 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 10 1), .imm 5, .reg (GRegSpan.v 3 1)] 0)
            (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 9, .reg (GRegSpan.v 3 1)] 0))))
    let st4 := execStraightRO pLdsW st3
    st4.sgprs = st3.sgprs ∧
    (∀ l r, r ≠ 3 → st4.vgprs l r = st3.vgprs l r) ∧
    (∀ l : Fin 32, st4.vgprs l 3 = BitVec.ofNat 32 (512 * w.val + matSmemWriteOff l)) := by
  have w1 := execStraightRO_valuOp1 3 .and_ [.imm 1, .reg (GRegSpan.v 10 1)] st3
  set z1 := execStraightRO (.valuOp (GRegSpan.v 3 1) .and_ [.imm 1, .reg (GRegSpan.v 10 1)] 0) st3
  have w2 := execStraightRO_valuOp1 3 .xor [.reg (GRegSpan.v 11 1), .reg (GRegSpan.v 3 1)] z1
  set z2 := execStraightRO (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.v 11 1), .reg (GRegSpan.v 3 1)] 0) z1
  have w3 := execStraightRO_valuOp1 3 .shl [.imm 4, .reg (GRegSpan.v 3 1)] z2
  set z3 := execStraightRO (.valuOp (GRegSpan.v 3 1) .shl [.imm 4, .reg (GRegSpan.v 3 1)] 0) z2
  have w4 := execStraightRO_valuOp1 3 .lshlAdd [.reg (GRegSpan.v 10 1), .imm 5, .reg (GRegSpan.v 3 1)] z3
  set z4 := execStraightRO (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 10 1), .imm 5, .reg (GRegSpan.v 3 1)] 0) z3
  have w5 := execStraightRO_valuOp1 3 .lshlAdd [.reg (GRegSpan.v 9 1), .imm 9, .reg (GRegSpan.v 3 1)] z4
  have hz1 : ∀ l, z1.vgprs l 3 = BitVec.ofNat 32 ((l.val / 2) % 2) := fun l => by
    rw [w1.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hv10_3 l]; exact (fin32_hoist_decomp l).2.2.1
  have hz2 : ∀ l, z2.vgprs l 3 = BitVec.ofNat 32 (l.val % 2) ^^^ BitVec.ofNat 32 ((l.val / 2) % 2) := fun l => by
    rw [w2.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [w1.2.2 l 11 (by omega), hv11_3 l, hz1 l]
  have hz3 : ∀ l, z3.vgprs l 3 = BitVec.ofNat 32 (((l.val % 2) ^^^ ((l.val / 2) % 2)) * 16) := fun l => by
    rw [w3.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hz2 l]; exact (fin32_hoist_decomp l).2.2.2.1
  have hz4 : ∀ l, z4.vgprs l 3 = BitVec.ofNat 32 ((l.val / 2) * 32 + ((l.val % 2) ^^^ ((l.val / 2) % 2)) * 16) := fun l => by
    rw [w4.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [w3.2.2 l 10 (by omega), w2.2.2 l 10 (by omega), w1.2.2 l 10 (by omega), hv10_3 l, hz3 l,
      (fin32_hoist_decomp l).2.2.2.2.1, ← BitVec.ofNat_add]
  have hSt4Eq : execStraightRO
      (.seq (.valuOp (GRegSpan.v 3 1) .and_ [.imm 1, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.v 11 1), .reg (GRegSpan.v 3 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 4, .reg (GRegSpan.v 3 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 10 1), .imm 5, .reg (GRegSpan.v 3 1)] 0)
            (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 9, .reg (GRegSpan.v 3 1)] 0))))) st3 =
      execStraightRO (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 9, .reg (GRegSpan.v 3 1)] 0) z4 := by
    simp only [z4, z3, z2, z1, execStraightRO_seq]
  dsimp only; rw [hSt4Eq]
  refine ⟨w5.1.trans (w4.1.trans (w3.1.trans (w2.1.trans w1.1))),
    fun l r hr => by rw [w5.2.2 l r hr, w4.2.2 l r hr, w3.2.2 l r hr, w2.2.2 l r hr, w1.2.2 l r hr], fun l => ?_⟩
  rw [w5.2.1 l]
  simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
    List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
  rw [w4.2.2 l 9 (by omega), w3.2.2 l 9 (by omega), w2.2.2 l 9 (by omega), w1.2.2 l 9 (by omega),
    hv9_3 l, hz4 l, bv32_ofNat_shl_eq (by decide : 9 < 32), show 2 ^ 9 = 512 by decide, ← BitVec.ofNat_add]
  congr 1; simp only [matSmemWriteOff]; ring

lemma hoistPhaseFrag_execRO (st4 : BvWaveState 32)
    (hv8_4 : ∀ l : Fin 32, st4.vgprs l 8 = BitVec.ofNat 32 l.val) :
    let pFrag :=
      GStmt.seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 15, .reg (GRegSpan.v 8 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)
      (.seq (.valuOp (GRegSpan.v 11 1) .xor [.imm 1, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .shl [.imm 4, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 11 1) .shl [.imm 4, .reg (GRegSpan.v 11 1)] 0)
            (.valuOp (GRegSpan.v 11 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 11 1)] 0))))))
    let st5 := execStraightRO pFrag st4
    st5.sgprs = st4.sgprs ∧
    (∀ l r, r ≠ 8 → r ≠ 10 → r ≠ 11 → st5.vgprs l r = st4.vgprs l r) ∧
    (∀ l : Fin 32, st5.vgprs l 10 = BitVec.ofNat 32 (matSmemFragOff 0 l)) ∧
    (∀ l : Fin 32, st5.vgprs l 11 = BitVec.ofNat 32 (matSmemFragOff 1 l)) := by
  have f1 := execStraightRO_valuOp1 8 .and_ [.imm 15, .reg (GRegSpan.v 8 1)] st4
  set q1 := execStraightRO (.valuOp (GRegSpan.v 8 1) .and_ [.imm 15, .reg (GRegSpan.v 8 1)] 0) st4
  have f2 := execStraightRO_valuOp1 10 .and_ [.imm 1, .reg (GRegSpan.v 8 1)] q1
  set q2 := execStraightRO (.valuOp (GRegSpan.v 10 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0) q1
  have f3 := execStraightRO_valuOp1 11 .xor [.imm 1, .reg (GRegSpan.v 10 1)] q2
  set q3 := execStraightRO (.valuOp (GRegSpan.v 11 1) .xor [.imm 1, .reg (GRegSpan.v 10 1)] 0) q2
  have f4 := execStraightRO_valuOp1 10 .shl [.imm 4, .reg (GRegSpan.v 10 1)] q3
  set q4 := execStraightRO (.valuOp (GRegSpan.v 10 1) .shl [.imm 4, .reg (GRegSpan.v 10 1)] 0) q3
  have f5 := execStraightRO_valuOp1 10 .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 10 1)] q4
  set q5 := execStraightRO (.valuOp (GRegSpan.v 10 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 10 1)] 0) q4
  have f6 := execStraightRO_valuOp1 11 .shl [.imm 4, .reg (GRegSpan.v 11 1)] q5
  set q6 := execStraightRO (.valuOp (GRegSpan.v 11 1) .shl [.imm 4, .reg (GRegSpan.v 11 1)] 0) q5
  have f7 := execStraightRO_valuOp1 11 .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 11 1)] q6
  have hq1_8 : ∀ l, q1.vgprs l 8 = BitVec.ofNat 32 (l.val % 16) := fun l => by
    rw [f1.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hv8_4 l]; exact (fin32_hoist_decomp l).2.2.2.2.2.1
  have hq2_10 : ∀ l, q2.vgprs l 10 = BitVec.ofNat 32 ((l.val % 16) % 2) := fun l => by
    rw [f2.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hq1_8 l]; exact (fin32_hoist_decomp l).2.2.2.2.2.2.1
  have hq3_11 : ∀ l, q3.vgprs l 11 = BitVec.ofNat 32 (1 ^^^ ((l.val % 16) % 2)) := fun l => by
    rw [f3.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hq2_10 l]; exact (fin32_hoist_decomp l).2.2.2.2.2.2.2.1
  have hq4_10 : ∀ l, q4.vgprs l 10 = BitVec.ofNat 32 (((l.val % 16) % 2) * 16) := fun l => by
    rw [f4.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [f3.2.2 l 10 (by omega), hq2_10 l]; exact (fin32_hoist_decomp l).2.2.2.2.2.2.2.2.1
  have hq5_10 : ∀ l, q5.vgprs l 10 = BitVec.ofNat 32 (matSmemFragOff 0 l) := fun l => by
    rw [f5.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [f4.2.2 l 8 (by omega), f3.2.2 l 8 (by omega), f2.2.2 l 8 (by omega), hq1_8 l, hq4_10 l,
      (fin32_hoist_decomp l).2.2.2.2.2.2.2.2.2.2.1, (fin32_hoist_decomp l).2.2.2.2.2.2.2.2.2.2.2.1]
  have hq6_11 : ∀ l, q6.vgprs l 11 = BitVec.ofNat 32 ((1 ^^^ ((l.val % 16) % 2)) * 16) := fun l => by
    rw [f6.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [f5.2.2 l 11 (by omega), f4.2.2 l 11 (by omega), hq3_11 l]; exact (fin32_hoist_decomp l).2.2.2.2.2.2.2.2.2.1
  have hSt5Eq : execStraightRO
      (.seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 15, .reg (GRegSpan.v 8 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)
      (.seq (.valuOp (GRegSpan.v 11 1) .xor [.imm 1, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .shl [.imm 4, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 10 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 10 1)] 0)
      (.seq (.valuOp (GRegSpan.v 11 1) .shl [.imm 4, .reg (GRegSpan.v 11 1)] 0)
            (.valuOp (GRegSpan.v 11 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 11 1)] 0))))))) st4 =
      execStraightRO (.valuOp (GRegSpan.v 11 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 11 1)] 0) q6 := by
    simp only [q6, q5, q4, q3, q2, q1, execStraightRO_seq]
  dsimp only; rw [hSt5Eq]
  refine ⟨f7.1.trans (f6.1.trans (f5.1.trans (f4.1.trans (f3.1.trans (f2.1.trans f1.1))))),
    fun l r hr8 hr10 hr11 => by
      rw [f7.2.2 l r hr11, f6.2.2 l r hr11, f5.2.2 l r hr10, f4.2.2 l r hr10, f3.2.2 l r hr11, f2.2.2 l r hr10, f1.2.2 l r hr8],
    fun l => by rw [f7.2.2 l 10 (by omega), f6.2.2 l 10 (by omega), hq5_10 l],
    fun l => by
      rw [f7.2.1 l]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
      rw [f6.2.2 l 8 (by omega), f5.2.2 l 8 (by omega), f4.2.2 l 8 (by omega), f3.2.2 l 8 (by omega),
        f2.2.2 l 8 (by omega), hq1_8 l, hq6_11 l,
        (fin32_hoist_decomp l).2.2.2.2.2.2.2.2.2.2.1, (fin32_hoist_decomp l).2.2.2.2.2.2.2.2.2.2.2.2]⟩

lemma hoistPhaseLdsRA_execRO {NW : Nat} (hNwLe : NW ≤ 16) (hs : MatrixAddrHoistSpec)
    (hCsLt : hs.waveRowColShift < 5) (w : Fin NW) (st5 : BvWaveState 32)
    (hv9_5 : ∀ l : Fin 32, st5.vgprs l 9 = BitVec.ofNat 32 w.val)
    (hv10_5 : ∀ l : Fin 32, st5.vgprs l 10 = BitVec.ofNat 32 (matSmemFragOff 0 l))
    (hv11_5 : ∀ l : Fin 32, st5.vgprs l 11 = BitVec.ofNat 32 (matSmemFragOff 1 l)) :
    let sRowA := if hs.waveRowColShift == 0 then GStmt.valuOp (GRegSpan.v 8 1) .mov [.reg (GRegSpan.v 9 1)] 0
      else .valuOp (GRegSpan.v 8 1) .shr [.imm hs.waveRowColShift, .reg (GRegSpan.v 9 1)] 0
    let mRowA := if hs.waveRowStride == 1 then GStmt.skip
      else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveRowStride, .reg (GRegSpan.v 8 1)] 0
    let pLdsRA := GStmt.seq sRowA (.seq mRowA
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
            (.valuOp (GRegSpan.v 5 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))
    let st6 := execStraightRO pLdsRA st5
    st6.sgprs = st5.sgprs ∧
    (∀ l r, r ≠ 4 → r ≠ 5 → r ≠ 8 → st6.vgprs l r = st5.vgprs l r) ∧
    (∀ l : Fin 32, st6.vgprs l 4 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l)) ∧
    (∀ l : Fin 32, st6.vgprs l 5 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l)) := by
  have hw32 : w.val < 2 ^ 32 := Nat.lt_of_lt_of_le w.isLt (by omega)
  let sRowA := if hs.waveRowColShift == 0 then GStmt.valuOp (GRegSpan.v 8 1) .mov [.reg (GRegSpan.v 9 1)] 0
    else .valuOp (GRegSpan.v 8 1) .shr [.imm hs.waveRowColShift, .reg (GRegSpan.v 9 1)] 0
  let mRowA := if hs.waveRowStride == 1 then GStmt.skip
    else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveRowStride, .reg (GRegSpan.v 8 1)] 0
  set u1 := execStraightRO sRowA st5
  have hu1 : u1.sgprs = st5.sgprs ∧ (∀ l r, r ≠ 8 → u1.vgprs l r = st5.vgprs l r) ∧
      (∀ l : Fin 32, u1.vgprs l 8 = BitVec.ofNat 32 (w.val >>> hs.waveRowColShift)) := by
    dsimp only [u1, sRowA]
    by_cases hcs0 : hs.waveRowColShift = 0
    · simp only [hcs0, beq_self_eq_true, ↓reduceIte]
      have r1 := execStraightRO_valuOp1 8 .mov [.reg (GRegSpan.v 9 1)] st5
      refine ⟨r1.1, r1.2.2, fun l => ?_⟩
      rw [r1.2.1 l]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
      rw [hv9_5 l]; simp
    · have hbe : (hs.waveRowColShift == 0) = false := beq_false_of_ne hcs0
      simp only [hbe, Bool.false_eq_true, ↓reduceIte]
      have r1 := execStraightRO_valuOp1 8 .shr [.imm hs.waveRowColShift, .reg (GRegSpan.v 9 1)] st5
      refine ⟨r1.1, r1.2.2, fun l => ?_⟩
      rw [r1.2.1 l]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, hv9_5 l]
      exact bv32_ofNat_shr_lt hw32 (by omega)
  set u2 := execStraightRO mRowA u1
  have hu2 : u2.sgprs = st5.sgprs ∧ (∀ l r, r ≠ 8 → u2.vgprs l r = st5.vgprs l r) ∧
      (∀ l : Fin 32, u2.vgprs l 8 = BitVec.ofNat 32 (hs.waveRowStride * (w.val >>> hs.waveRowColShift))) := by
    dsimp only [u2, mRowA]
    by_cases hrs1 : hs.waveRowStride = 1
    · simp only [hrs1, beq_self_eq_true, ↓reduceIte, execStraightRO_skip]
      exact ⟨hu1.1, fun l r hr => hu1.2.1 l r hr, fun l => by rw [hu1.2.2 l]; simp⟩
    · have hbe : (hs.waveRowStride == 1) = false := beq_false_of_ne hrs1
      simp only [hbe, Bool.false_eq_true, ↓reduceIte]
      have r2 := execStraightRO_valuOp1 8 .mulLo [.imm hs.waveRowStride, .reg (GRegSpan.v 8 1)] u1
      refine ⟨r2.1.trans hu1.1, fun l r hr => by rw [r2.2.2 l r hr, hu1.2.1 l r hr], fun l => ?_⟩
      rw [r2.2.1 l]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
      rw [hu1.2.2 l, ← BitVec.ofNat_mul]
  have r3 := execStraightRO_valuOp1 4 .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] u2
  set u3 := execStraightRO (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0) u2
  have r4 := execStraightRO_valuOp1 5 .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] u3
  have hu3_4 : ∀ l : Fin 32, u3.vgprs l 4 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l) := fun l => by
    rw [r3.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hu2.2.2 l, hu2.2.1 l 10 (by omega), hv10_5 l,
      bv32_ofNat_shl_eq (by decide : 9 < 32), show 2 ^ 9 = 512 by decide, ← BitVec.ofNat_add]
    congr 1; ring
  have hSt6Eq : execStraightRO (.seq sRowA (.seq mRowA
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
            (.valuOp (GRegSpan.v 5 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))) st5 =
      execStraightRO (.valuOp (GRegSpan.v 5 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0) u3 := by
    simp only [u3, u2, u1, execStraightRO_seq]
  dsimp only; rw [hSt6Eq]
  refine ⟨r4.1.trans (r3.1.trans hu2.1),
    fun l r h4 h5 h8 => by rw [r4.2.2 l r h5, r3.2.2 l r h4, hu2.2.1 l r h8],
    fun l => by rw [r4.2.2 l 4 (by omega), hu3_4 l], fun l => ?_⟩
  rw [r4.2.1 l]
  simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
    List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
  rw [r3.2.2 l 8 (by omega), hu2.2.2 l, r3.2.2 l 11 (by omega), hu2.2.1 l 11 (by omega), hv11_5 l,
    bv32_ofNat_shl_eq (by decide : 9 < 32), show 2 ^ 9 = 512 by decide, ← BitVec.ofNat_add]
  congr 1; ring

lemma hoistPhaseLdsRB_execRO {NW : Nat} (hNwLe : NW ≤ 16) (hs : MatrixAddrHoistSpec)
    (hCmLe : hs.waveColMask ≤ 64) (w : Fin NW) (st6 : BvWaveState 32)
    (hv9_6 : ∀ l : Fin 32, st6.vgprs l 9 = BitVec.ofNat 32 w.val)
    (hv10_6 : ∀ l : Fin 32, st6.vgprs l 10 = BitVec.ofNat 32 (matSmemFragOff 0 l))
    (hv11_6 : ∀ l : Fin 32, st6.vgprs l 11 = BitVec.ofNat 32 (matSmemFragOff 1 l)) :
    let sColB := GStmt.valuOp (GRegSpan.v 8 1) .and_ [.imm hs.waveColMask, .reg (GRegSpan.v 9 1)] 0
    let mColB := if hs.waveColStride == 1 then GStmt.skip
      else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveColStride, .reg (GRegSpan.v 8 1)] 0
    let pLdsRB := GStmt.seq sColB (.seq mColB
      (.seq (.valuOp (GRegSpan.v 6 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
            (.valuOp (GRegSpan.v 7 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))
    let st7 := execStraightRO pLdsRB st6
    st7.sgprs = st6.sgprs ∧
    (∀ l r, r ≠ 6 → r ≠ 7 → r ≠ 8 → st7.vgprs l r = st6.vgprs l r) ∧
    (∀ l : Fin 32, st7.vgprs l 6 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l)) ∧
    (∀ l : Fin 32, st7.vgprs l 7 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l)) := by
  have hw32 : w.val < 2 ^ 32 := Nat.lt_of_lt_of_le w.isLt (by omega)
  let sColB := GStmt.valuOp (GRegSpan.v 8 1) .and_ [.imm hs.waveColMask, .reg (GRegSpan.v 9 1)] 0
  let mColB := if hs.waveColStride == 1 then GStmt.skip
    else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveColStride, .reg (GRegSpan.v 8 1)] 0
  set v1 := execStraightRO sColB st6
  have hv1 : v1.sgprs = st6.sgprs ∧ (∀ l r, r ≠ 8 → v1.vgprs l r = st6.vgprs l r) ∧
      (∀ l : Fin 32, v1.vgprs l 8 = BitVec.ofNat 32 (w.val &&& hs.waveColMask)) := by
    have c1 := execStraightRO_valuOp1 8 .and_ [.imm hs.waveColMask, .reg (GRegSpan.v 9 1)] st6
    refine ⟨c1.1, c1.2.2, fun l => ?_⟩
    rw [c1.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero, hv9_6 l]
    rw [bv32_ofNat_and_lt (by omega : hs.waveColMask < 2 ^ 32) hw32, Nat.and_comm]
  set v2 := execStraightRO mColB v1
  have hv2 : v2.sgprs = st6.sgprs ∧ (∀ l r, r ≠ 8 → v2.vgprs l r = st6.vgprs l r) ∧
      (∀ l : Fin 32, v2.vgprs l 8 = BitVec.ofNat 32 (hs.waveColStride * (w.val &&& hs.waveColMask))) := by
    dsimp only [v2, mColB]
    by_cases hcs1 : hs.waveColStride = 1
    · simp only [hcs1, beq_self_eq_true, ↓reduceIte, execStraightRO_skip]
      exact ⟨hv1.1, fun l r hr => hv1.2.1 l r hr, fun l => by rw [hv1.2.2 l]; simp⟩
    · have hbe : (hs.waveColStride == 1) = false := beq_false_of_ne hcs1
      simp only [hbe, Bool.false_eq_true, ↓reduceIte]
      have c2 := execStraightRO_valuOp1 8 .mulLo [.imm hs.waveColStride, .reg (GRegSpan.v 8 1)] v1
      refine ⟨c2.1.trans hv1.1, fun l r hr => by rw [c2.2.2 l r hr, hv1.2.1 l r hr], fun l => ?_⟩
      rw [c2.2.1 l]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
      rw [hv1.2.2 l, ← BitVec.ofNat_mul]
  have c3 := execStraightRO_valuOp1 6 .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] v2
  set v3 := execStraightRO (.valuOp (GRegSpan.v 6 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0) v2
  have c4 := execStraightRO_valuOp1 7 .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] v3
  have hv3_6 : ∀ l : Fin 32, v3.vgprs l 6 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l) := fun l => by
    rw [c3.2.1 l]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hv2.2.2 l, hv2.2.1 l 10 (by omega), hv10_6 l,
      bv32_ofNat_shl_eq (by decide : 9 < 32), show 2 ^ 9 = 512 by decide, ← BitVec.ofNat_add]
    congr 1; ring
  have hSt7Eq : execStraightRO (.seq sColB (.seq mColB
      (.seq (.valuOp (GRegSpan.v 6 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
            (.valuOp (GRegSpan.v 7 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))) st6 =
      execStraightRO (.valuOp (GRegSpan.v 7 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0) v3 := by
    simp only [v3, v2, v1, execStraightRO_seq]
  dsimp only; rw [hSt7Eq]
  refine ⟨c4.1.trans (c3.1.trans hv2.1),
    fun l r h6 h7 h8 => by rw [c4.2.2 l r h7, c3.2.2 l r h6, hv2.2.1 l r h8],
    fun l => by rw [c4.2.2 l 6 (by omega), hv3_6 l], fun l => ?_⟩
  rw [c4.2.1 l]
  simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
    List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
  rw [c3.2.2 l 8 (by omega), hv2.2.2 l, c3.2.2 l 11 (by omega), hv2.2.1 l 11 (by omega), hv11_6 l,
    bv32_ofNat_shl_eq (by decide : 9 < 32), show 2 ^ 9 = 512 by decide, ← BitVec.ofNat_add]
  congr 1; ring

def hoistStep0 : GStmt :=
  .seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
  (.seq (.valuOp (GRegSpan.v 9 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
  (.seq (.valuOp (GRegSpan.v 10 1) .shr [.imm 1, .reg (GRegSpan.v 8 1)] 0)
        (.valuOp (GRegSpan.v 11 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)))

def hoistStepBase (hs : MatrixAddrHoistSpec) (dstWg wgSgpr : Nat) : GStmt :=
  .seq (.letScalar 36 (.shl (Nat.log2 (max 1 hs.ctaTileWaves) + 4)) wgSgpr 0)
  (.seq (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 4, .reg (GRegSpan.v 10 1)] 0)
  (.seq (.valuOp (GRegSpan.v dstWg 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v dstWg 1)] 0)
  (.seq (.valuOp (GRegSpan.v dstWg 1) .mulLo [.reg (GRegSpan.s (20 + hs.ldParamId % 16) 1), .reg (GRegSpan.v dstWg 1)] 0)
  (.seq (.valuOp (GRegSpan.v dstWg 1) .shl [.imm 1, .reg (GRegSpan.v dstWg 1)] 0)
        (.valuOp (GRegSpan.v dstWg 1) .lshlAdd [.reg (GRegSpan.v 11 1), .imm 4, .reg (GRegSpan.v dstWg 1)] 0)))))

def hoistStepLdsW : GStmt :=
  .seq (.valuOp (GRegSpan.v 3 1) .and_ [.imm 1, .reg (GRegSpan.v 10 1)] 0)
  (.seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.v 11 1), .reg (GRegSpan.v 3 1)] 0)
  (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 4, .reg (GRegSpan.v 3 1)] 0)
  (.seq (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 10 1), .imm 5, .reg (GRegSpan.v 3 1)] 0)
        (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 9, .reg (GRegSpan.v 3 1)] 0))))

def hoistStepFrag : GStmt :=
  .seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 15, .reg (GRegSpan.v 8 1)] 0)
  (.seq (.valuOp (GRegSpan.v 10 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)
  (.seq (.valuOp (GRegSpan.v 11 1) .xor [.imm 1, .reg (GRegSpan.v 10 1)] 0)
  (.seq (.valuOp (GRegSpan.v 10 1) .shl [.imm 4, .reg (GRegSpan.v 10 1)] 0)
  (.seq (.valuOp (GRegSpan.v 10 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 10 1)] 0)
  (.seq (.valuOp (GRegSpan.v 11 1) .shl [.imm 4, .reg (GRegSpan.v 11 1)] 0)
        (.valuOp (GRegSpan.v 11 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 11 1)] 0))))))

def hoistStepLdsRA (hs : MatrixAddrHoistSpec) : GStmt :=
  let sRowA := if hs.waveRowColShift == 0 then GStmt.valuOp (GRegSpan.v 8 1) .mov [.reg (GRegSpan.v 9 1)] 0
    else .valuOp (GRegSpan.v 8 1) .shr [.imm hs.waveRowColShift, .reg (GRegSpan.v 9 1)] 0
  let mRowA := if hs.waveRowStride == 1 then GStmt.skip
    else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveRowStride, .reg (GRegSpan.v 8 1)] 0
  .seq sRowA (.seq mRowA
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
          (.valuOp (GRegSpan.v 5 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))

def hoistStepLdsRB (hs : MatrixAddrHoistSpec) : GStmt :=
  let sColB := GStmt.valuOp (GRegSpan.v 8 1) .and_ [.imm hs.waveColMask, .reg (GRegSpan.v 9 1)] 0
  let mColB := if hs.waveColStride == 1 then GStmt.skip
    else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveColStride, .reg (GRegSpan.v 8 1)] 0
  .seq sColB (.seq mColB
    (.seq (.valuOp (GRegSpan.v 6 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
          (.valuOp (GRegSpan.v 7 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))

omit [OpLean.Lang.HwFp] in
lemma emitMatrixAddrHoistPrologue_decomp (hs : MatrixAddrHoistSpec) :
    emitMatrixAddrHoistPrologue hs =
      .seq hoistStep0 (.seq (hoistStepBase hs 1 3) (.seq (hoistStepBase hs 2 2)
        (.seq hoistStepLdsW (.seq hoistStepFrag (.seq (hoistStepLdsRA hs)
          (.seq (hoistStepLdsRB hs) (emitZeroVgprSpan 8 4))))))) := rfl

lemma emitMatrixAddrHoistPrologue_execRO (NW : Nat) (hs : MatrixAddrHoistSpec)
    (hNw1 : 1 < NW) (hNwLe : NW ≤ 16) (hNwPow : isPow2Bool NW = true)
    (hCta : hs.ctaTileWaves = NW) (hLdLt : hs.ldParamId < 16)
    (hCsLt : hs.waveRowColShift < 5) (hRsLe : hs.waveRowStride ≤ 64)
    (hCmLe : hs.waveColMask ≤ 64) (hCsLe : hs.waveColStride ≤ 64)
    (w : Fin NW) (wgX wgY ld : Nat) (st₀ : BvWaveState 32)
    (hS2 : st₀.sgprs 2 = BitVec.ofNat 32 wgX)
    (hS3 : st₀.sgprs 3 = BitVec.ofNat 32 wgY)
    (hSld : st₀.sgprs (20 + hs.ldParamId % 16) = BitVec.ofNat 32 ld)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    (hV8 : ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st₀.vgprs l r = 0#32) :
    let stF := execStraightRO (emitMatrixAddrHoistPrologue hs) st₀
    (∀ s : Nat, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = st₀.sgprs s) ∧
    (∀ l : Fin 32, stF.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = 0#32) ∧
    (∀ l : Fin 32, stF.vgprs l 1 = BitVec.ofNat 32 (matTileByteOff (NW * wgY + w.val) 0 ld l)) ∧
    (∀ l : Fin 32, stF.vgprs l 2 = BitVec.ofNat 32 (matTileByteOff (NW * wgX + w.val) 0 ld l)) ∧
    (∀ l : Fin 32, stF.vgprs l 3 = BitVec.ofNat 32 (512 * w.val + matSmemWriteOff l)) ∧
    (∀ l : Fin 32, stF.vgprs l 4 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l)) ∧
    (∀ l : Fin 32, stF.vgprs l 5 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l)) ∧
    (∀ l : Fin 32, stF.vgprs l 6 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l)) ∧
    (∀ l : Fin 32, stF.vgprs l 7 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l)) := by
  dsimp only
  rw [emitMatrixAddrHoistPrologue_decomp]
  rw [execStraightRO_seq, execStraightRO_seq, execStraightRO_seq, execStraightRO_seq,
    execStraightRO_seq, execStraightRO_seq, execStraightRO_seq]
  have hLd35 : 20 + hs.ldParamId % 16 ≤ 35 := by omega
  have hSt1 :
      let st1 := execStraightRO hoistStep0 st₀
      st1.sgprs = st₀.sgprs ∧
      (∀ l : Fin 32, st1.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
      (∀ l : Fin 32, st1.vgprs l 8 = BitVec.ofNat 32 l.val) ∧
      (∀ l : Fin 32, st1.vgprs l 9 = BitVec.ofNat 32 w.val) ∧
      (∀ l : Fin 32, st1.vgprs l 10 = BitVec.ofNat 32 (l.val / 2)) ∧
      (∀ l : Fin 32, st1.vgprs l 11 = BitVec.ofNat 32 (l.val % 2)) ∧
      (∀ l : Fin 32, ∀ r : Nat, 12 ≤ r → st1.vgprs l r = st₀.vgprs l r) :=
    hoistPhase0_execRO NW hNwLe w st₀ hV0
  set st1 := execStraightRO hoistStep0 st₀
  have hA :
      let stN := execStraightRO (hoistStepBase hs 1 3) st1
      (∀ s ≠ 36, stN.sgprs s = st1.sgprs s) ∧
      (∀ l : Fin 32, ∀ r : Nat, r ≠ 1 → stN.vgprs l r = st1.vgprs l r) ∧
      (∀ l : Fin 32, stN.vgprs l 1 = BitVec.ofNat 32 (matTileByteOff (NW * wgY + w.val) 0 ld l)) :=
    hoistPhaseBase_execRO NW hNw1 hNwLe hNwPow hs hCta hLdLt w ld st1 1 3 wgY
      (Or.inr rfl) (Or.inl rfl) (by rw [hSt1.1, hS3]) (by rw [hSt1.1, hSld])
      hSt1.2.2.2.1 hSt1.2.2.2.2.1 hSt1.2.2.2.2.2.1
  set st2 := execStraightRO (hoistStepBase hs 1 3) st1
  have hB :
      let stN := execStraightRO (hoistStepBase hs 2 2) st2
      (∀ s ≠ 36, stN.sgprs s = st2.sgprs s) ∧
      (∀ l : Fin 32, ∀ r : Nat, r ≠ 2 → stN.vgprs l r = st2.vgprs l r) ∧
      (∀ l : Fin 32, stN.vgprs l 2 = BitVec.ofNat 32 (matTileByteOff (NW * wgX + w.val) 0 ld l)) :=
    hoistPhaseBase_execRO NW hNw1 hNwLe hNwPow hs hCta hLdLt w ld st2 2 2 wgX
      (Or.inl rfl) (Or.inr rfl) (by rw [hA.1 2 (by omega), hSt1.1, hS2])
      (by rw [hA.1 _ (by omega), hSt1.1, hSld])
      (fun l => by rw [hA.2.1 l 9 (by omega), hSt1.2.2.2.1 l])
      (fun l => by rw [hA.2.1 l 10 (by omega), hSt1.2.2.2.2.1 l])
      (fun l => by rw [hA.2.1 l 11 (by omega), hSt1.2.2.2.2.2.1 l])
  set st3 := execStraightRO (hoistStepBase hs 2 2) st2
  have hv9_3 : ∀ l, st3.vgprs l 9 = BitVec.ofNat 32 w.val := fun l => by
    rw [hB.2.1 l 9 (by omega), hA.2.1 l 9 (by omega), hSt1.2.2.2.1 l]
  have hv10_3 : ∀ l, st3.vgprs l 10 = BitVec.ofNat 32 (l.val / 2) := fun l => by
    rw [hB.2.1 l 10 (by omega), hA.2.1 l 10 (by omega), hSt1.2.2.2.2.1 l]
  have hv11_3 : ∀ l, st3.vgprs l 11 = BitVec.ofNat 32 (l.val % 2) := fun l => by
    rw [hB.2.1 l 11 (by omega), hA.2.1 l 11 (by omega), hSt1.2.2.2.2.2.1 l]
  have hSt4 :
      let st4 := execStraightRO hoistStepLdsW st3
      st4.sgprs = st3.sgprs ∧
      (∀ l r, r ≠ 3 → st4.vgprs l r = st3.vgprs l r) ∧
      (∀ l : Fin 32, st4.vgprs l 3 = BitVec.ofNat 32 (512 * w.val + matSmemWriteOff l)) :=
    hoistPhaseLdsW_execRO w st3 hv9_3 hv10_3 hv11_3
  set st4 := execStraightRO hoistStepLdsW st3
  have hv8_4 : ∀ l, st4.vgprs l 8 = BitVec.ofNat 32 l.val := fun l => by
    rw [hSt4.2.1 l 8 (by omega), hB.2.1 l 8 (by omega), hA.2.1 l 8 (by omega), hSt1.2.2.1 l]
  have hSt5 :
      let st5 := execStraightRO hoistStepFrag st4
      st5.sgprs = st4.sgprs ∧
      (∀ l r, r ≠ 8 → r ≠ 10 → r ≠ 11 → st5.vgprs l r = st4.vgprs l r) ∧
      (∀ l : Fin 32, st5.vgprs l 10 = BitVec.ofNat 32 (matSmemFragOff 0 l)) ∧
      (∀ l : Fin 32, st5.vgprs l 11 = BitVec.ofNat 32 (matSmemFragOff 1 l)) :=
    hoistPhaseFrag_execRO st4 hv8_4
  set st5 := execStraightRO hoistStepFrag st4
  have hv9_5 : ∀ l, st5.vgprs l 9 = BitVec.ofNat 32 w.val := fun l => by
    rw [hSt5.2.1 l 9 (by omega) (by omega) (by omega), hSt4.2.1 l 9 (by omega), hv9_3 l]
  have hSt6 :
      let st6 := execStraightRO (hoistStepLdsRA hs) st5
      st6.sgprs = st5.sgprs ∧
      (∀ l r, r ≠ 4 → r ≠ 5 → r ≠ 8 → st6.vgprs l r = st5.vgprs l r) ∧
      (∀ l : Fin 32, st6.vgprs l 4 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l)) ∧
      (∀ l : Fin 32, st6.vgprs l 5 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l)) :=
    hoistPhaseLdsRA_execRO hNwLe hs hCsLt w st5 hv9_5 hSt5.2.2.1 hSt5.2.2.2
  set st6 := execStraightRO (hoistStepLdsRA hs) st5
  have hv9_6 : ∀ l, st6.vgprs l 9 = BitVec.ofNat 32 w.val := fun l => by
    rw [hSt6.2.1 l 9 (by omega) (by omega) (by omega), hv9_5 l]
  have hv10_6 : ∀ l, st6.vgprs l 10 = BitVec.ofNat 32 (matSmemFragOff 0 l) := fun l => by
    rw [hSt6.2.1 l 10 (by omega) (by omega) (by omega), hSt5.2.2.1 l]
  have hv11_6 : ∀ l, st6.vgprs l 11 = BitVec.ofNat 32 (matSmemFragOff 1 l) := fun l => by
    rw [hSt6.2.1 l 11 (by omega) (by omega) (by omega), hSt5.2.2.2 l]
  have hSt7 :
      let st7 := execStraightRO (hoistStepLdsRB hs) st6
      st7.sgprs = st6.sgprs ∧
      (∀ l r, r ≠ 6 → r ≠ 7 → r ≠ 8 → st7.vgprs l r = st6.vgprs l r) ∧
      (∀ l : Fin 32, st7.vgprs l 6 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l)) ∧
      (∀ l : Fin 32, st7.vgprs l 7 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l)) :=
    hoistPhaseLdsRB_execRO hNwLe hs hCmLe w st6 hv9_6 hv10_6 hv11_6
  set st7 := execStraightRO (hoistStepLdsRB hs) st6
  have hZ := emitZeroVgprSpan_execRO 4 8 st7
  refine ⟨fun s hs' => ?_, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_, fun l => ?_, fun l => ?_, fun l => ?_, fun l => ?_, fun l => ?_⟩
  · rw [hZ.1, hSt7.1, hSt6.1, hSt5.1, hSt4.1, hB.1 s (by omega), hA.1 s (by omega), hSt1.1]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 0 < 8),
      hSt7.2.1 l 0 (by omega) (by omega) (by omega), hSt6.2.1 l 0 (by omega) (by omega) (by omega),
      hSt5.2.1 l 0 (by omega) (by omega) (by omega), hSt4.2.1 l 0 (by omega),
      hB.2.1 l 0 (by omega), hA.2.1 l 0 (by omega), hSt1.2.1 l]
  · rw [hZ.2]
    by_cases hlt12 : r < 12
    · obtain ⟨d, rfl⟩ : ∃ d, r = 8 + d := ⟨r - 8, by omega⟩
      rw [hWriteSpan_in _ l (by omega : d < 4)]
    · rw [hWriteSpan_ge _ l (by omega : 8 + 4 ≤ r),
        hSt7.2.1 l r (by omega) (by omega) (by omega), hSt6.2.1 l r (by omega) (by omega) (by omega),
        hSt5.2.1 l r (by omega) (by omega) (by omega), hSt4.2.1 l r (by omega),
        hB.2.1 l r (by omega), hA.2.1 l r (by omega), hSt1.2.2.2.2.2.2 l r (by omega), hV8 l r hr]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 1 < 8),
      hSt7.2.1 l 1 (by omega) (by omega) (by omega), hSt6.2.1 l 1 (by omega) (by omega) (by omega),
      hSt5.2.1 l 1 (by omega) (by omega) (by omega), hSt4.2.1 l 1 (by omega),
      hB.2.1 l 1 (by omega), hA.2.2 l]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 2 < 8),
      hSt7.2.1 l 2 (by omega) (by omega) (by omega), hSt6.2.1 l 2 (by omega) (by omega) (by omega),
      hSt5.2.1 l 2 (by omega) (by omega) (by omega), hSt4.2.1 l 2 (by omega), hB.2.2 l]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 3 < 8),
      hSt7.2.1 l 3 (by omega) (by omega) (by omega), hSt6.2.1 l 3 (by omega) (by omega) (by omega),
      hSt5.2.1 l 3 (by omega) (by omega) (by omega), hSt4.2.2 l]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 4 < 8),
      hSt7.2.1 l 4 (by omega) (by omega) (by omega), hSt6.2.2.1 l]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 5 < 8),
      hSt7.2.1 l 5 (by omega) (by omega) (by omega), hSt6.2.2.2 l]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 6 < 8), hSt7.2.2.1 l]
  · rw [hZ.2, hWriteSpan_lt _ l (by omega : 7 < 8), hSt7.2.2.2 l]

lemma abi_init_wgMatrix_prologue {NW : Nat} (hk : HKernel)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) :
    let initBv := abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
    let initHst : HWgMatrixState NW :=
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 }
    BvWgGStmtWP (emitAbiLoadPrologue hk) initBv
      (HWgMatrixMatchesBv hk NW ptrs u32s initHst · hk.hoistMatrixAddrs.isSome) := by
  intro initBv initHst
  have hwf' := hwf
  simp only [HKernel.wfForWgMatrixRefinement, Bool.and_eq_true, Bool.not_eq_true',
    beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hNw1⟩, hNwLe⟩, hNwPow⟩, _⟩, _⟩, hPtrLen⟩, hU32Len⟩, hEnX⟩, hEnY⟩, hSmemEmpty⟩, hBodyWf⟩, _⟩, hHoistOk⟩
  let ptrList := (List.range hk.tensors.length).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  let u32List := (List.range hk.u32Params.length).map
    (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPtrMap : (hk.tensors.zipIdx.map fun x => GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)) = ptrList :=
    zipIdx_map_range hk.tensors (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  have hU32Map : (hk.u32Params.zipIdx.map fun x =>
      GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * hk.tensors.length + 4 * x.2)) = u32List :=
    zipIdx_map_range hk.u32Params (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hListSpec : ∀ x ∈ ptrList ++ u32List,
      (compileAtomicInstr? x).isSome ∧ (∀ a b, x ≠ .seq a b) ∧ x ≠ .skip := by
    intro x hx
    rcases List.mem_append.mp hx with hp | hu
    · simp only [ptrList, List.mem_map, List.mem_range] at hp
      rcases hp with ⟨i, _, rfl⟩
      exact ⟨rfl, by simp, by simp⟩
    · simp only [u32List, List.mem_map, List.mem_range] at hu
      rcases hu with ⟨j, _, rfl⟩
      exact ⟨rfl, by simp, by simp⟩
  have hProRO : IsStraightRO (emitAbiLoadPrologue hk) = true := by
    have hLdsRO : IsStraightRO (if hk.smemTiles.isEmpty || hk.hoistMatrixAddrs.isSome then .skip
        else .valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0) = true := by
      split <;> rfl
    have hHoistRO : IsStraightRO (match hk.hoistMatrixAddrs with
        | some hs => emitMatrixAddrHoistPrologue hs | none => .skip) = true := by
      cases hk.hoistMatrixAddrs with
      | none => rfl
      | some hs => exact emitMatrixAddrHoistPrologue_straightRO hs
    have hListRO : IsStraightRO ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip) = true :=
      foldl_seq_straightRO (ptrList ++ u32List) (fun x hx => by
        rcases List.mem_append.mp hx with hp | hu
        · simp only [ptrList, List.mem_map, List.mem_range] at hp; rcases hp with ⟨_, _, rfl⟩; rfl
        · simp only [u32List, List.mem_map, List.mem_range] at hu; rcases hu with ⟨_, _, rfl⟩; rfl)
        .skip rfl
    dsimp only [emitAbiLoadPrologue]
    rw [hPtrMap, hU32Map]
    simp only [IsStraightRO, hListRO, hLdsRO, collectPipelinedLoopInit_straightRO, Bool.true_and]
    exact hHoistRO
  refine .mono (bvWgGStmtWP_lift_ro hProRO initBv) ?_
  intro bvF hEqF; subst hEqF
  have hProSh := fun w => execStraightRO_preserves_shared hProRO (waveView initBv w)
  have hWaveView : ∀ w : Fin NW,
      waveView { initBv with waves := fun w => privOfWaveState (execStraightRO (emitAbiLoadPrologue hk) (waveView initBv w)) } w =
        execStraightRO (emitAbiLoadPrologue hk) (waveView initBv w) :=
    waveView_with_waves_eq initBv _ (fun w => (hProSh w).1) (fun w => (hProSh w).2.1) (fun w => (hProSh w).2.2)
  have hWaveEq : ∀ w : Fin NW,
      let stF := execStraightRO (emitAbiLoadPrologue hk) (waveView initBv w)
      stF.sgprs 2 = BitVec.ofNat 32 wgX ∧
      stF.sgprs 3 = BitVec.ofNat 32 wgY ∧
      (∀ idx < hk.tensors.length,
        bvAddr64 (stF.sgprs (physPtrSaddr idx)) (stF.sgprs (physPtrSaddr idx + 1)) = ptrs idx) ∧
      (∀ j < hk.u32Params.length, stF.sgprs (20 + j) = u32s j) ∧
      (∀ id < 18, stF.sgprs (physLoopIterSgpr id) = 0#32) ∧
      (∀ id < 18, stF.sgprs (physLoopLimSgpr id) = initHst.loopLims id) ∧
      (∀ l : Fin 32, stF.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = 0#32) ∧
      (match hk.hoistMatrixAddrs with
       | none => True
       | some hs =>
           ∀ l : Fin 32,
             let ld := (u32s hs.ldParamId).toNat
             stF.vgprs l 1 = BitVec.ofNat 32 (matTileByteOff (NW * wgY + w.val) 0 ld l) ∧
             stF.vgprs l 2 = BitVec.ofNat 32 (matTileByteOff (NW * wgX + w.val) 0 ld l) ∧
             stF.vgprs l 3 = BitVec.ofNat 32 (512 * w.val + matSmemWriteOff l) ∧
             stF.vgprs l 4 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l) ∧
             stF.vgprs l 5 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l) ∧
             stF.vgprs l 6 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l) ∧
             stF.vgprs l 7 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l)) := by
    intro w
    set w0 := waveView initBv w
    have hInitS0 : w0.sgprs 0 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hInitS1 : w0.sgprs 1 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hInitS2 : w0.sgprs 2 = BitVec.ofNat 32 wgX := by
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnX]
    have hInitS3 : w0.sgprs 3 = BitVec.ofNat 32 wgY := by
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnX, hEnY]
    have hInitKa : w0.kernarg = kernarg := rfl
    have hInitGe40 : ∀ s, 40 ≤ s → w0.sgprs s = 0#32 := fun s hs => by
      have : ¬ s ≤ 4 := by omega
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnX, hEnY,
        show s ≠ 0 by omega, show s ≠ 1 by omega, show s ≠ 2 by omega,
        show s ≠ 3 by omega, show s ≠ 4 by omega]
    have hFoldExec : execStraightRO ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip) w0 =
        (ptrList ++ u32List).foldl (fun c x => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) w0 := by
      rw [foldl_seq_execStraightRO (ptrList ++ u32List) hListSpec .skip w0, execStraightRO_skip]
    have hpRes := prologue_ptr_loop ptrs kernarg hk.tensors.length hPtrLen wgX hka.1 w0
      hInitKa hInitS0 hInitS1 hInitS2 hk.tensors.length (le_refl _)
    have hpPres := prologue_ptr_loop_preserves ptrs kernarg hk.tensors.length hPtrLen w0
      hk.tensors.length (le_refl _)
    set stP := ptrList.foldl
      (fun (c : BvWaveState 32) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) w0
    have huRes := prologue_u32_loop (8 * hk.tensors.length) u32s kernarg hk.u32Params.length hU32Len
      hka.2 stP hpRes.2.2.1 hpRes.2.2.2.2.1 hpRes.2.2.2.2.2.1 hk.u32Params.length (le_refl _)
    have huPres := prologue_u32_loop_preserves_40 (8 * hk.tensors.length) kernarg hk.u32Params.length
      hU32Len stP hk.u32Params.length (le_refl _)
    set stU := u32List.foldl
      (fun (c : BvWaveState 32) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) stP
    have hStU_eq : execStraightRO ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip) w0 = stU := by
      rw [hFoldExec, List.foldl_append]
    have hStU_s2 : stU.sgprs 2 = BitVec.ofNat 32 wgX := by
      rw [huRes.2.2.2.2.1 2 (by omega), hpRes.2.2.2.2.2.2.1]
    have hStU_s3 : stU.sgprs 3 = BitVec.ofNat 32 wgY := by
      rw [huRes.2.2.2.2.1 3 (by omega), hpPres.1, hInitS3]
    have hStU_ptrs : ∀ idx < hk.tensors.length,
        bvAddr64 (stU.sgprs (physPtrSaddr idx)) (stU.sgprs (physPtrSaddr idx + 1)) = ptrs idx := by
      intro idx hidx
      have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
      obtain ⟨_, hhi⟩ := physPtrSaddr_lt20 hi8
      rw [huRes.2.2.2.2.1 _ (by omega), huRes.2.2.2.2.1 _ (by omega)]
      exact hpRes.2.2.2.2.2.2.2.2 idx hidx
    have hStU_ge40 : ∀ s, 40 ≤ s → stU.sgprs s = 0#32 := fun s hs => by
      rw [huPres s hs, hpPres.2 s (by omega), hInitGe40 s hs]
    have hV0_U : ∀ l : Fin 32, stU.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by
      rw [huRes.2.2.2.1, hpRes.2.2.2.1]
      simp [w0, initBv, abiInitBvWorkgroupState]
    have hV8_U : ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stU.vgprs l r = 0#32 := fun l r hr => by
      rw [huRes.2.2.2.1, hpRes.2.2.2.1]
      simp [w0, initBv, abiInitBvWorkgroupState, show r ≠ 0 by omega]
    set ldsInit := if hk.smemTiles.isEmpty || hk.hoistMatrixAddrs.isSome then GStmt.skip
      else .valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0
    set st2 := execStraightRO ldsInit stU
    have hSt2 : st2.sgprs = stU.sgprs ∧
        (∀ l : Fin 32, st2.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2.vgprs l r = 0#32) := by
      dsimp only [st2, ldsInit]
      by_cases hSkip : (hk.smemTiles.isEmpty || hk.hoistMatrixAddrs.isSome) = true
      · simp only [hSkip, ↓reduceIte, execStraightRO_skip]
        exact ⟨trivial, hV0_U, hV8_U⟩
      · simp only [hSkip, Bool.false_eq_true, ↓reduceIte]
        have hSt2_exec : execStraightRO (.valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0) stU =
            execBvInstr (.vAlu .mov (GRegSpan.v 3 1) [GRegSpan.v 0 1]) stU := rfl
        rw [hSt2_exec]
        refine ⟨rfl, fun l => ?_, fun l r hr => ?_⟩
        · simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 3), hV0_U l]
        · simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : r ≠ 3), hV8_U l r hr]
    have hPp := collectPipelinedLoopInit_execRO hk.u32Params u32s hk.tensors.length hk.smemTiles NW hU32Len
      hk.body true hBodyWf st2 (fun _ => 0#32)
      (fun j hj => by rw [hSt2.1]; exact huRes.2.2.2.2.2 j hj)
      (fun id _ => by rw [hSt2.1]; exact hStU_ge40 _ (by simp [physLoopIterSgpr]))
      (fun id _ => by rw [hSt2.1]; exact hStU_ge40 _ (by simp [physLoopLimSgpr]; omega))
    set st3 := execStraightRO (collectPipelinedLoopInit hk.u32Params hk.body) st2
    have hFullEq : execStraightRO (emitAbiLoadPrologue hk) w0 =
        execStraightRO (match hk.hoistMatrixAddrs with | some hs => emitMatrixAddrHoistPrologue hs | none => .skip) st3 := by
      simp only [emitAbiLoadPrologue, hPtrMap, hU32Map, execStraightRO_seq, hStU_eq]
      rfl
    rw [hFullEq]
    cases hHo : hk.hoistMatrixAddrs with
    | none =>
        simp only [execStraightRO_skip]
        refine ⟨?_, ?_, ?_, ?_, hPp.2.2.1, hPp.2.2.2, ?_, ?_, trivial⟩
        · rw [hPp.2.1 2 (by omega), hSt2.1, hStU_s2]
        · rw [hPp.2.1 3 (by omega), hSt2.1, hStU_s3]
        · intro idx hidx
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨_, hhi⟩ := physPtrSaddr_lt20 hi8
          rw [hPp.2.1 _ (by omega), hPp.2.1 _ (by omega), hSt2.1]
          exact hStU_ptrs idx hidx
        · intro j hj
          rw [hPp.2.1 (20 + j) (by omega), hSt2.1]
          exact huRes.2.2.2.2.2 j hj
        · intro l; rw [hPp.1, hSt2.2.1 l]
        · intro l r hr; rw [hPp.1, hSt2.2.2 l r hr]
    | some hs =>
        rw [hHo] at hHoistOk
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHoistOk
        rcases hHoistOk with ⟨⟨⟨⟨⟨⟨⟨⟨hCta, hLdLt⟩, hCsLt⟩, _⟩, hRsLe⟩, hCmLe⟩, _⟩, hCsLe⟩, _⟩
        have hLd16 : hs.ldParamId < 16 := lt_of_lt_of_le hLdLt hU32Len
        have hLdMod : hs.ldParamId % 16 = hs.ldParamId := Nat.mod_eq_of_lt hLd16
        have hS2_3 : st3.sgprs 2 = BitVec.ofNat 32 wgX := by rw [hPp.2.1 2 (by omega), hSt2.1, hStU_s2]
        have hS3_3 : st3.sgprs 3 = BitVec.ofNat 32 wgY := by rw [hPp.2.1 3 (by omega), hSt2.1, hStU_s3]
        have hSld_3 : st3.sgprs (20 + hs.ldParamId % 16) = BitVec.ofNat 32 (u32s hs.ldParamId).toNat := by
          rw [hLdMod, hPp.2.1 (20 + hs.ldParamId) (by omega), hSt2.1, huRes.2.2.2.2.2 hs.ldParamId hLdLt]
          exact BitVec.eq_of_toNat_eq (by simp)
        have hHoE := emitMatrixAddrHoistPrologue_execRO NW hs hNw1 hNwLe hNwPow hCta hLd16 hCsLt hRsLe hCmLe hCsLe
          w wgX wgY (u32s hs.ldParamId).toNat st3 hS2_3 hS3_3 hSld_3
          (fun l => by rw [hPp.1, hSt2.2.1 l]) (fun l r hr => by rw [hPp.1, hSt2.2.2 l r hr])
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hHoE.2.1, hHoE.2.2.1, fun l => ?_⟩
        · rw [hHoE.1 2 (by omega), hS2_3]
        · rw [hHoE.1 3 (by omega), hS3_3]
        · intro idx hidx
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨_, hhi⟩ := physPtrSaddr_lt20 hi8
          rw [hHoE.1 _ (by omega), hHoE.1 _ (by omega), hPp.2.1 _ (by omega), hPp.2.1 _ (by omega), hSt2.1]
          exact hStU_ptrs idx hidx
        · intro j hj
          rw [hHoE.1 (20 + j) (by omega), hPp.2.1 (20 + j) (by omega), hSt2.1]
          exact huRes.2.2.2.2.2 j hj
        · intro id hid
          have h40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
          rw [hHoE.1 _ (Or.inr h40), hPp.2.2.1 id hid]
        · intro id hid
          have h40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
          rw [hHoE.1 _ (Or.inr h40), hPp.2.2.2 id hid]
        · exact ⟨hHoE.2.2.2.1 l, hHoE.2.2.2.2.1 l, hHoE.2.2.2.2.2.1 l,
            hHoE.2.2.2.2.2.2.1 l, hHoE.2.2.2.2.2.2.2.1 l, hHoE.2.2.2.2.2.2.2.2.1 l, hHoE.2.2.2.2.2.2.2.2.2 l⟩
  exact
    { hbm_eq := rfl
      lds_eq := rfl
      wgX_eq := fun w => by change (execStraightRO _ _).sgprs 2 = _; exact (hWaveEq w).1
      wgY_eq := fun w => by change (execStraightRO _ _).sgprs 3 = _; exact (hWaveEq w).2.1
      ptrs_eq := fun w idx hidx => by change bvAddr64 ((execStraightRO _ _).sgprs _) ((execStraightRO _ _).sgprs _) = _; exact (hWaveEq w).2.2.1 idx hidx
      u32s_eq := fun w j hj => by change (execStraightRO _ _).sgprs _ = _; exact (hWaveEq w).2.2.2.1 j hj
      loopIters_eq := fun w id hid => by change (execStraightRO _ _).sgprs _ = _; exact (hWaveEq w).2.2.2.2.1 id hid
      loopLims_eq := fun w id hid => by change (execStraightRO _ _).sgprs _ = _; exact (hWaveEq w).2.2.2.2.2.1 id hid
      lane_eq := fun w l => by change (execStraightRO _ _).vgprs l 0 = _; exact (hWaveEq w).2.2.2.2.2.2.1 l
      vregs_eq := fun w l r hr => by change (execStraightRO _ _).vgprs l r = _; exact (hWaveEq w).2.2.2.2.2.2.2.1 l r hr
      ptrs_st := rfl
      u32s_st := rfl
      hoist_ok := fun _ => by
        unfold HoistAddrsOk
        cases hHo : hk.hoistMatrixAddrs with
        | none => trivial
        | some hs =>
            intro w l
            have hW := (hWaveEq w).2.2.2.2.2.2.2.2
            rw [hHo] at hW
            simpa [hWaveView w, initHst] using hW l }

omit [OpLean.Lang.HwFp] in
lemma emitScalarMulConst_straightRO (dst src imm : Nat) :
    IsStraightRO (emitScalarMulConst dst src imm) = true := by
  unfold emitScalarMulConst
  split
  · rfl
  · split <;> simp [IsStraightRO]

lemma emitScalarMulConst_execRO (dst src imm : Nat) (st₀ : BvWaveState 32)
    (hImm : imm ≤ 64) (hsrc39 : src ≠ 39) :
    let stF := execStraightRO (emitScalarMulConst dst src imm) st₀
    stF.vgprs = st₀.vgprs ∧
    stF.sgprs dst = st₀.sgprs src * BitVec.ofNat 32 imm ∧
    (∀ s, s ≠ dst → s ≠ 39 → stF.sgprs s = st₀.sgprs s) := by
  dsimp only
  unfold emitScalarMulConst
  by_cases h1 : (imm == 1) = true
  · have him1 : imm = 1 := by simpa using h1
    subst him1
    simp only [h1, ↓reduceIte, execStraightRO_letScalar_mov]
    dsimp only [execBvInstr]
    refine ⟨rfl, ?_, fun s hs _ => bvSetIdx_of_ne _ _ hs⟩
    rw [bvSetIdx_same, show BitVec.ofNat 32 1 = 1#32 from rfl, BitVec.mul_one]
  · simp only [h1, Bool.false_eq_true, ↓reduceIte]
    by_cases hp : isPow2Bool imm = true
    · simp only [hp, ↓reduceIte, execStraightRO_letScalar_shl]
      dsimp only [execBvInstr]
      have hPowEq : 2 ^ (Nat.log2 imm &&& 31) = imm :=
        (by decide : ∀ n : Fin 65, isPow2Bool n.val = true → 2 ^ (Nat.log2 n.val &&& 31) = n.val)
          ⟨imm, by omega⟩ hp
      refine ⟨rfl, ?_, fun s hs _ => bvSetIdx_of_ne _ _ hs⟩
      rw [bvSetIdx_same]
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_shiftLeft, BitVec.toNat_mul, BitVec.toNat_ofNat, Nat.shiftLeft_eq, hPowEq]
      rw [Nat.mod_eq_of_lt (by omega : imm < 2 ^ 32), ← Nat.mul_mod_mod]
    · simp only [hp, Bool.false_eq_true, ↓reduceIte, execStraightRO_seq,
        execStraightRO_letScalar_movk, execStraightRO_letScalar_mul]
      dsimp only [execBvInstr]
      refine ⟨rfl, ?_, fun s hs hs39 => by rw [bvSetIdx_of_ne _ _ hs, bvSetIdx_of_ne _ _ hs39]⟩
      rw [bvSetIdx_same, bvSetIdx_of_ne _ _ hsrc39, bvSetIdx_same, bv_signExtend_ofNat16_lt imm (by omega)]

omit [OpLean.Lang.HwFp] in
lemma emitMatrixTileAddrSpec_straightRO (lay : MatrixTileSpec)
    (ldParamId iterId iterScale iterBias : Nat) (isRowByWgY : Bool) :
    IsStraightRO (emitMatrixTileAddrSpec lay ldParamId iterId iterScale iterBias isRowByWgY) = true := by
  unfold emitMatrixTileAddrSpec
  by_cases hmw : lay.ctaTileWaves ≤ 1 <;> by_cases hsc : (iterScale == 0) = true <;>
    cases lay.rowMode <;>
    simp [hmw, hsc, IsStraightRO, emitScalarMulConst_straightRO]

lemma emitMatrixTileAddrSpec_row_wg_execRO (NW : Nat) (lay : MatrixTileSpec)
    (hNw1 : 1 < NW) (hNwLe : NW ≤ 16) (hNwPow : isPow2Bool NW = true)
    (hLayRows : lay.rows = 16) (hLayCols : lay.cols = 16) (hLayEb : lay.elemBytes = 2)
    (hLayCta : lay.ctaTileWaves = NW)
    (ldParamId iterId iterScale iterBias : Nat) (isRowByWgY : Bool)
    (hLdLt : ldParamId < 16) (hIter : iterId < regMapLoopSlots)
    (hBias : iterBias < 2048) (hScale : iterScale = 0 ∨ (iterScale ≤ 64 ∧ iterBias < 65536))
    (w : Fin NW) (wgX wgY iterVal headRows ld : Nat) (st₀ : BvWaveState 32)
    (hWgX : st₀.sgprs 2 = BitVec.ofNat 32 wgX)
    (hWgY : st₀.sgprs 3 = BitVec.ofNat 32 wgY)
    (hLd : st₀.sgprs (20 + ldParamId % 16) = BitVec.ofNat 32 ld)
    (hIterS : st₀.sgprs (physLoopIterSgpr iterId) = BitVec.ofNat 32 iterVal)
    (hHp : match lay.rowMode with
      | .byWg => True
      | .batchedWgY hp | .batchedLoop hp | .batchedZero hp =>
          hp < 16 ∧ st₀.sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    (hBound : let rowBase := match lay.rowMode with
        | .byWg => 16 * (NW * (if isRowByWgY then wgY else wgX))
        | .batchedWgY _ => wgX * headRows + 16 * (NW * wgY)
        | .batchedLoop _ => wgX * headRows + 16 * (NW * iterVal)
        | .batchedZero _ => wgX * headRows
      2 * ((rowBase + 16 * w.val + 16) * ld +
        (16 * (if iterScale = 0 then iterBias else iterScale * iterVal + iterBias) + 16)) < 2 ^ 32) :
    let rowBase := match lay.rowMode with
      | .byWg => 16 * (NW * (if isRowByWgY then wgY else wgX))
      | .batchedWgY _ => wgX * headRows + 16 * (NW * wgY)
      | .batchedLoop _ => wgX * headRows + 16 * (NW * iterVal)
      | .batchedZero _ => wgX * headRows
    let stF := execStraightRO (emitMatrixTileAddrSpec lay ldParamId iterId iterScale iterBias isRowByWgY) st₀
    (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = st₀.sgprs s) ∧
    (∀ l : Fin 32, stF.vgprs l 0 = st₀.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l : Fin 32, (stF.vgprs l 4).zeroExtend 64 =
      BitVec.ofNat 64 (matTileRowByteOff rowBase w.val
        (if iterScale = 0 then iterBias else iterScale * iterVal + iterBias) ld l)) := by
  let wgSgpr := if isRowByWgY then 3 else 2
  let ldSgpr := 20 + ldParamId % 16
  let kEff := if iterScale = 0 then iterBias else iterScale * iterVal + iterBias
  let rowBase := match lay.rowMode with
    | .byWg => 16 * (NW * (if isRowByWgY then wgY else wgX))
    | .batchedWgY _ => wgX * headRows + 16 * (NW * wgY)
    | .batchedLoop _ => wgX * headRows + 16 * (NW * iterVal)
    | .batchedZero _ => wgX * headRows
  have hLayNgt1 : ¬ lay.ctaTileWaves ≤ 1 := by omega
  have hrS : lay.rowShift = 4 := by simp [MatrixTileSpec.rowShift, hLayRows]
  have hcS : lay.colShift = 4 := by simp [MatrixTileSpec.colShift, hLayCols]
  have hebS : lay.elemByteShift = 1 := by simp [MatrixTileSpec.elemByteShift, hLayEb]
  have hcpr : lay.chunksPerRow = 2 := by simp [MatrixTileSpec.chunksPerRow, hLayRows]
  have hchS : lay.chunkShift = 1 := by simp [hcpr, MatrixTileSpec.chunkShift]
  have hcbS : lay.chunkByteShift = 4 := by
    simp [MatrixTileSpec.chunkByteShift, MatrixTileSpec.chunkElems, hcpr, hLayCols, hLayEb]
  have ⟨hPowNw, hLogNw, _⟩ := pow2_props_le16 ⟨NW, by omega⟩ hNwPow
  dsimp only at hPowNw hLogNw
  have hCtaShLt : Nat.log2 NW + 4 < 32 := by omega
  have h2CtaSh : 2 ^ (Nat.log2 NW + 4) = 16 * NW := by
    rw [Nat.pow_add, hPowNw, show (2 ^ 4 : Nat) = 16 by decide, Nat.mul_comm]
  have hWgLt : wgSgpr < 4 := by cases isRowByWgY <;> decide
  have hLdRange : 20 ≤ ldSgpr ∧ ldSgpr < 36 := by simp [ldSgpr]; omega
  let sRowStmt : GStmt :=
    match lay.rowMode with
    | .byWg => .seq (.letScalar 36 (.shl (Nat.log2 NW + 4)) wgSgpr 0) (.letScalar 36 .mul 36 ldSgpr)
    | .batchedWgY hp =>
        .seq (.letScalar 36 (.shl (Nat.log2 NW + 4)) 3 0)
        (.seq (.letScalar 38 .mul 2 (20 + hp % 16))
        (.seq (.letScalar 36 .add 36 38)
              (.letScalar 36 .mul 36 ldSgpr)))
    | .batchedLoop hp =>
        .seq (.letScalar 36 (.shl (Nat.log2 NW + 4)) (physLoopIterSgpr iterId) 0)
        (.seq (.letScalar 38 .mul 2 (20 + hp % 16))
        (.seq (.letScalar 36 .add 36 38)
              (.letScalar 36 .mul 36 ldSgpr)))
    | .batchedZero hp =>
        .seq (.letScalar 36 .mul 2 (20 + hp % 16))
             (.letScalar 36 .mul 36 ldSgpr)
  dsimp only
  -- 1. sRow -> s[36] = ofNat 32 (rowBase * ld)
  let st1 := execStraightRO sRowStmt st₀
  have hSt1 : st1.vgprs = st₀.vgprs ∧
      st1.sgprs 36 = BitVec.ofNat 32 (rowBase * ld) ∧
      (∀ s, s ≤ 35 ∨ 40 ≤ s → st1.sgprs s = st₀.sgprs s) := by
    cases hRm : lay.rowMode with
    | byWg =>
        dsimp only [st1, sRowStmt, rowBase]; rw [hRm]
        simp only [execStraightRO_seq, execStraightRO_letScalar_shl, execStraightRO_letScalar_mul]
        dsimp only [execBvInstr]
        refine ⟨rfl, ?_, fun s hs => by rw [bvSetIdx_of_ne _ _ (by omega : s ≠ 36), bvSetIdx_of_ne _ _ (by omega : s ≠ 36)]⟩
        have hWg : st₀.sgprs wgSgpr = BitVec.ofNat 32 (if isRowByWgY then wgY else wgX) := by
          cases isRowByWgY <;> simp [wgSgpr, hWgX, hWgY]
        rw [bvSetIdx_same, bvSetIdx_same, bvSetIdx_of_ne _ _ (by omega : ldSgpr ≠ 36),
          hWg, hLd, bv32_shl_nat_eq hCtaShLt, h2CtaSh, ← BitVec.ofNat_mul]
        congr 1; ring
    | batchedWgY hp =>
        rw [hRm] at hHp
        have hHpLt : hp < 16 := hHp.1
        have hHpEq : st₀.sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows := hHp.2
        have hHpRg : 20 ≤ 20 + hp % 16 ∧ 20 + hp % 16 < 36 := by omega
        dsimp only [st1, sRowStmt, rowBase]; rw [hRm]
        simp only [execStraightRO_seq, execStraightRO_letScalar_shl, execStraightRO_letScalar_mul, execStraightRO_letScalar_add]
        dsimp only [execBvInstr]
        refine ⟨rfl, ?_, fun s hs => by
          simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 36), bvSetIdx_of_ne _ _ (by omega : s ≠ 38)]⟩
        simp only [bvSetIdx_same, ldSgpr,
          bvSetIdx_of_ne _ _ (by decide : (2 : Nat) ≠ 36), bvSetIdx_of_ne _ _ (by decide : (2 : Nat) ≠ 38),
          bvSetIdx_of_ne _ _ (by omega : 20 + hp % 16 ≠ 36), bvSetIdx_of_ne _ _ (by omega : 20 + hp % 16 ≠ 38),
          bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 36), bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 38),
          bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 38), bvSetIdx_of_ne _ _ (by decide : (38 : Nat) ≠ 36),
          hWgY, hWgX, hHpEq, hLd, bv32_shl_nat_eq hCtaShLt, h2CtaSh,
          ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
        congr 1; ring
    | batchedLoop hp =>
        rw [hRm] at hHp
        have hHpLt : hp < 16 := hHp.1
        have hHpEq : st₀.sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows := hHp.2
        have hHpRg : 20 ≤ 20 + hp % 16 ∧ 20 + hp % 16 < 36 := by omega
        have hIt40 : 40 ≤ physLoopIterSgpr iterId := by simp [physLoopIterSgpr]
        dsimp only [st1, sRowStmt, rowBase]; rw [hRm]
        simp only [execStraightRO_seq, execStraightRO_letScalar_shl, execStraightRO_letScalar_mul, execStraightRO_letScalar_add]
        dsimp only [execBvInstr]
        refine ⟨rfl, ?_, fun s hs => by
          simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 36), bvSetIdx_of_ne _ _ (by omega : s ≠ 38)]⟩
        simp only [bvSetIdx_same, ldSgpr,
          bvSetIdx_of_ne _ _ (by decide : (2 : Nat) ≠ 36), bvSetIdx_of_ne _ _ (by decide : (2 : Nat) ≠ 38),
          bvSetIdx_of_ne _ _ (by omega : 20 + hp % 16 ≠ 36), bvSetIdx_of_ne _ _ (by omega : 20 + hp % 16 ≠ 38),
          bvSetIdx_of_ne _ _ (by omega : physLoopIterSgpr iterId ≠ 36), bvSetIdx_of_ne _ _ (by omega : physLoopIterSgpr iterId ≠ 38),
          bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 36), bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 38),
          bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 38), bvSetIdx_of_ne _ _ (by decide : (38 : Nat) ≠ 36),
          hIterS, hWgX, hHpEq, hLd, bv32_shl_nat_eq hCtaShLt, h2CtaSh,
          ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
        congr 1; ring
    | batchedZero hp =>
        rw [hRm] at hHp
        have hHpLt : hp < 16 := hHp.1
        have hHpEq : st₀.sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows := hHp.2
        have hHpRg : 20 ≤ 20 + hp % 16 ∧ 20 + hp % 16 < 36 := by omega
        dsimp only [st1, sRowStmt, rowBase]; rw [hRm]
        simp only [execStraightRO_seq, execStraightRO_letScalar_mul]
        dsimp only [execBvInstr]
        refine ⟨rfl, ?_, fun s hs => by
          simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 36)]⟩
        simp only [bvSetIdx_same, ldSgpr,
          bvSetIdx_of_ne _ _ (by omega : 20 + hp % 16 ≠ 36),
          bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 36),
          hWgX, hHpEq, hLd, ← BitVec.ofNat_mul]
  -- 2. sKCol -> s[37] = ofNat 32 (16 * kEff)
  let sKStmt := if iterScale == 0 then GStmt.letScalar 37 (.movk ((iterBias * 16) % 65536)) 0 0
    else .seq (emitScalarMulConst 37 (physLoopIterSgpr iterId) iterScale)
      (.seq (.letScalar 38 (.movk (iterBias % 65536)) 0 0) (.seq (.letScalar 37 .add 37 38) (.letScalar 37 (.shl 4) 37 0)))
  let st2 := execStraightRO sKStmt st1
  have hSt2 : st2.vgprs = st₀.vgprs ∧ st2.sgprs 36 = BitVec.ofNat 32 (rowBase * ld) ∧
      st2.sgprs 37 = BitVec.ofNat 32 (16 * kEff) ∧ (∀ s, s ≤ 35 ∨ 40 ≤ s → st2.sgprs s = st₀.sgprs s) := by
    by_cases hsc : iterScale = 0
    · have hscB : (iterScale == 0) = true := by simp [hsc]
      have hBiasMod : (iterBias * 16) % 65536 = iterBias * 16 := Nat.mod_eq_of_lt (by omega)
      dsimp only [st2]
      simp only [sKStmt, hscB, ↓reduceIte, execStraightRO_letScalar_movk]
      dsimp only [execBvInstr]
      refine ⟨hSt1.1, ?_, ?_, ?_⟩
      · rw [bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 37)]; exact hSt1.2.1
      · rw [bvSetIdx_same, hBiasMod, bv_signExtend_ofNat16_lt (iterBias * 16) (by omega)]
        congr 1; simp [kEff, hsc, Nat.mul_comm]
      · intro s hs; rw [bvSetIdx_of_ne _ _ (by omega : s ≠ 37)]; exact hSt1.2.2 s hs
    · have hscB : (iterScale == 0) = false := beq_false_of_ne hsc
      have hScLe : iterScale ≤ 64 := by rcases hScale with h0 | ⟨h1, _⟩; exact absurd h0 hsc; exact h1
      have hBiasMod : iterBias % 65536 = iterBias := Nat.mod_eq_of_lt (by omega)
      have hNe36 : physLoopIterSgpr iterId ≠ 36 := by simp [physLoopIterSgpr]; omega
      have hNe39 : physLoopIterSgpr iterId ≠ 39 := by simp [physLoopIterSgpr]; omega
      have h40It : 40 ≤ physLoopIterSgpr iterId := by simp [physLoopIterSgpr]
      have hMul := emitScalarMulConst_execRO 37 (physLoopIterSgpr iterId) iterScale st1 (by omega) hNe39
      set st1a := execStraightRO (emitScalarMulConst 37 (physLoopIterSgpr iterId) iterScale) st1
      have hs36_1a : st1a.sgprs 36 = BitVec.ofNat 32 (rowBase * ld) := by
        rw [hMul.2.2 36 (by decide) (by decide), hSt1.2.1]
      have hsIt_1 : st1.sgprs (physLoopIterSgpr iterId) = BitVec.ofNat 32 iterVal := by
        rw [hSt1.2.2 _ (Or.inr h40It), hIterS]
      dsimp only [st2]
      simp only [sKStmt, hscB, Bool.false_eq_true, ↓reduceIte, execStraightRO_seq,
        execStraightRO_letScalar_movk, execStraightRO_letScalar_add, execStraightRO_letScalar_shl]
      dsimp only [execBvInstr]
      refine ⟨hMul.1.trans hSt1.1, ?_, ?_, ?_⟩
      · simp only [bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 37),
          bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 38)]
        exact hs36_1a
      · simp only [bvSetIdx_same, bvSetIdx_of_ne _ _ (by decide : (37 : Nat) ≠ 38), hBiasMod,
          bv_signExtend_ofNat16_lt iterBias (by omega)]
        rw [hMul.2.1, hsIt_1, ← BitVec.ofNat_mul, ← BitVec.ofNat_add,
          bv32_shl_nat_eq (by decide : 4 < 32), show (2 ^ 4 : Nat) = 16 by decide]
        congr 1; simp only [kEff, hsc, ↓reduceIte]; ring
      · intro s hs
        simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 37), bvSetIdx_of_ne _ _ (by omega : s ≠ 38)]
        rw [hMul.2.2 s (by omega) (by omega), hSt1.2.2 s hs]
  -- 3. sByte -> s[36] = ofNat 32 (2 * (rowBase * ld + 16 * kEff))
  let st3 := execStraightRO (.seq (.letScalar 36 .add 36 37) (.letScalar 36 (.shl 1) 36 0)) st2
  have hSt3 : st3.vgprs = st₀.vgprs ∧
      st3.sgprs 36 = BitVec.ofNat 32 (2 * (rowBase * ld + 16 * kEff)) ∧
      (∀ s, s ≤ 35 ∨ 40 ≤ s → st3.sgprs s = st₀.sgprs s) := by
    dsimp only [st3]
    simp only [execStraightRO_seq, execStraightRO_letScalar_add, execStraightRO_letScalar_shl]
    dsimp only [execBvInstr]
    refine ⟨hSt2.1, ?_, fun s hs => by
      simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 36)]; exact hSt2.2.2.2 s hs⟩
    simp only [bvSetIdx_same, bvSetIdx_of_ne _ _ (by decide : (37 : Nat) ≠ 36),
      hSt2.2.1, hSt2.2.2.1, bv32_shl_nat_eq (by decide : 1 < 32),
      show (2 ^ 1 : Nat) = 2 by decide, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
    congr 1; ring
  have hsLd3 : st3.sgprs ldSgpr = BitVec.ofNat 32 ld := by
    rw [hSt3.2.2 ldSgpr (Or.inl (by omega)), hLd]
  -- 4. vByte -> v[4..7]
  set st4 := execStraightRO
    (.seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm 4, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm 1, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
          (.valuOp (GRegSpan.v 4 1) .shl [.imm 1, .reg (GRegSpan.v 4 1)] 0))))))) st3
  have hSt4 : st4.sgprs = st3.sgprs ∧
      (∀ l : Fin 32, st4.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st4.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st4.vgprs l 6 = BitVec.ofNat 32 l.val) ∧
      (∀ l : Fin 32, st4.vgprs l 4 = BitVec.ofNat 32 (2 * ((16 * w.val + l.val / 2) * ld))) := by
    have hv0_3 : ∀ l, st3.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by rw [hSt3.1, hV0 l]
    dsimp only [st4]
    simp only [execStraightRO_seq, execStraightRO_valuOp]
    dsimp only [execBvInstr]
    simp only [bvWriteSpanDwords_vgpr1]
    refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
    · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt3.1]
    · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt3.1]
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
        Nat.add_zero]
      rw [hv0_3 l]
      simpa using (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, GRegSpan.base,
        GRegSpan.kind, Nat.add_zero]
      rw [hsLd3, hv0_3 l, (bv32_lane_w_split (w := w.val) (by omega) l.isLt).1,
        (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2,
        bv32_ofNat_shl_eq (by decide : 4 < 32), show (2 ^ 4 : Nat) = 16 by decide,
        bv32_ofNat_shr_lt (by omega : l.val < 2 ^ 32) (by decide : 1 < 32),
        Nat.shiftRight_eq_div_pow, show (2 ^ 1 : Nat) = 2 by decide,
        ← BitVec.ofNat_add, ← BitVec.ofNat_mul,
        bv32_ofNat_shl_eq (by decide : 1 < 32), show (2 ^ 1 : Nat) = 2 by decide]
      congr 1; ring
  set st5 := execStraightRO
    (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 1] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm 4, .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
          (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0))))) st4
  have hs36_4 : st4.sgprs 36 = BitVec.ofNat 32 (2 * (rowBase * ld + 16 * kEff)) := by
    rw [hSt4.1]; exact hSt3.2.1
  have hSt5 : st5.sgprs = st4.sgprs ∧
      (∀ l : Fin 32, st5.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st5.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st5.vgprs l 4 = BitVec.ofNat 32 (matTileRowByteOff rowBase w.val kEff ld l)) := by
    dsimp only [st5]
    simp only [execStraightRO_seq, execStraightRO_valuOp]
    dsimp only [execBvInstr]
    simp only [bvWriteSpanDwords_vgpr1]
    refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
    · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5), hSt4.2.1 l]
    · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5), hSt4.2.2.1 l r hr]
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, GRegSpan.base,
        GRegSpan.kind, Nat.add_zero]
      rw [hs36_4, hSt4.2.2.2.1 l, hSt4.2.2.2.2 l]
      have hLBit : ((BitVec.ofNat 32 l.val &&& BitVec.ofNat 32 1) <<< ((BitVec.ofNat 32 4).toNat &&& 31)) =
          BitVec.ofNat 32 ((l.val % 2) * 16) :=
        (by decide : ∀ x : Fin 32,
          ((BitVec.ofNat 32 x.val &&& BitVec.ofNat 32 1) <<< ((BitVec.ofNat 32 4).toNat &&& 31)) =
            BitVec.ofNat 32 ((x.val % 2) * 16)) l
      rw [hLBit, ← BitVec.ofNat_add, ← BitVec.ofNat_add]
      congr 1; simp only [matTileRowByteOff]; ring
  have hFull : execStraightRO (emitMatrixTileAddrSpec lay ldParamId iterId iterScale iterBias isRowByWgY) st₀ = st5 := by
    unfold emitMatrixTileAddrSpec
    simp only [hLayCta, show ¬ NW ≤ 1 by omega, ↓reduceIte, hLayCols, hrS, hcS, hebS, hcpr,
      show (2 - 1 : Nat) = 1 by decide, hchS, hcbS, wgSgpr, ldSgpr]
    cases hRm : lay.rowMode <;>
      simp only [hRm, st5, st4, st3, st2, st1, sRowStmt, sKStmt, execStraightRO_seq, wgSgpr, ldSgpr]
  rw [hFull]
  refine ⟨fun s hs => by rw [hSt5.1, hSt4.1, hSt3.2.2 s hs], hSt5.2.1, hSt5.2.2.1, fun l => ?_⟩
  rw [hSt5.2.2.2 l]
  have hl := l.isLt
  have hBnd' : 2 * ((rowBase + 16 * w.val + 16) * ld + (16 * kEff + 16)) < 2 ^ 32 := hBound
  have hmul := Nat.mul_le_mul_right ld (show rowBase + 16 * w.val + l.val / 2 ≤ rowBase + 16 * w.val + 16 by omega)
  have hLt32 : matTileRowByteOff rowBase w.val kEff ld l < 2 ^ 32 := by
    simp only [matTileRowByteOff]; omega
  have hLt64 : matTileRowByteOff rowBase w.val kEff ld l < 2 ^ 64 := lt_trans hLt32 (by decide)
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hLt32, Nat.mod_eq_of_lt hLt64]

lemma emitMatrixTileAddrSpec_wg_execRO (NW : Nat) (lay : MatrixTileSpec)
    (hNw1 : 1 < NW) (hNwLe : NW ≤ 16) (hNwPow : isPow2Bool NW = true)
    (hLayRows : lay.rows = 16) (hLayCols : lay.cols = 16) (hLayEb : lay.elemBytes = 2)
    (hLayCta : lay.ctaTileWaves = NW) (hByWg : lay.rowMode = .byWg)
    (ldParamId iterId iterScale iterBias : Nat) (isRowByWgY : Bool)
    (hLdLt : ldParamId < 16) (hIter : iterId < regMapLoopSlots)
    (hBias : iterBias < 2048) (hScale : iterScale = 0 ∨ (iterScale ≤ 64 ∧ iterBias < 65536))
    (w : Fin NW) (wg kTile ld : Nat) (st₀ : BvWaveState 32)
    (hWg : st₀.sgprs (if isRowByWgY then 3 else 2) = BitVec.ofNat 32 wg)
    (hLd : st₀.sgprs (20 + ldParamId % 16) = BitVec.ofNat 32 ld)
    (hIterS : st₀.sgprs (physLoopIterSgpr iterId) = BitVec.ofNat 32 kTile ∨ iterScale = 0)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    (hBound : 2 * ((16 * (NW * wg + w.val) + 16) * ld +
        (16 * (if iterScale = 0 then iterBias else iterScale * kTile + iterBias) + 16)) < 2 ^ 32) :
    let stF := execStraightRO (emitMatrixTileAddrSpec lay ldParamId iterId iterScale iterBias isRowByWgY) st₀
    (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = st₀.sgprs s) ∧
    (∀ l : Fin 32, stF.vgprs l 0 = st₀.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l : Fin 32, (stF.vgprs l 4).zeroExtend 64 =
      BitVec.ofNat 64 (matTileByteOff (NW * wg + w.val)
        (if iterScale = 0 then iterBias else iterScale * kTile + iterBias) ld l)) := by
  have hFull := emitMatrixTileAddrSpec_row_wg_execRO NW lay hNw1 hNwLe hNwPow hLayRows hLayCols hLayEb hLayCta
    ldParamId iterId iterScale iterBias isRowByWgY hLdLt hIter hBias hScale
    w (if isRowByWgY then (st₀.sgprs 2).toNat else wg) (if isRowByWgY then wg else (st₀.sgprs 3).toNat)
    (if iterScale = 0 then (st₀.sgprs (physLoopIterSgpr iterId)).toNat else kTile) 0 ld st₀
    (by cases isRowByWgY <;> [exact hWg; simp])
    (by cases isRowByWgY <;> [simp; exact hWg])
    hLd
    (by by_cases hsc : iterScale = 0
        · simp [hsc]
        · rcases hIterS with h | h
          · simp [hsc, h]
          · exact absurd h hsc)
    (by simp [hByWg]) hV0
    (by by_cases hsc : iterScale = 0 <;> simp only [hByWg, hsc] at hBound ⊢
        · cases isRowByWgY <;> simpa [Nat.mul_add] using hBound
        · cases isRowByWgY <;> simpa [Nat.mul_add] using hBound)
  by_cases hsc : iterScale = 0 <;> cases isRowByWgY <;>
    simpa [hByWg, hsc, matTileRowByteOff_byWg, Nat.mul_add] using hFull

omit [OpLean.Lang.HwFp] in
lemma emitMatrixSmemWriteAddrSpec_straightRO (spec : SmemTileSpec) (width : GWidth) :
    IsStraightRO (emitMatrixSmemWriteAddrSpec spec width) = true := by
  unfold emitMatrixSmemWriteAddrSpec
  by_cases hws : spec.waveSlices ≤ 1 <;> simp [hws, IsStraightRO]

lemma emitMatrixSmemWriteAddrSpec_wg_execRO (NW : Nat) (spec : SmemTileSpec)
    (hNw1 : 1 < NW) (hNwLe : NW ≤ 16)
    (hCols : spec.cols = 16) (hEb : spec.elemBytes = 2) (hWs : spec.waveSlices = NW)
    (w : Fin NW) (st₀ : BvWaveState 32)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) :
    let stF := execStraightRO (emitMatrixSmemWriteAddrSpec spec .b128) st₀
    stF.sgprs = st₀.sgprs ∧
    (∀ l : Fin 32, stF.vgprs l 0 = st₀.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l : Fin 32, (stF.vgprs l 4).toNat = 512 * w.val + matSmemWriteOff l) := by
  have hNotLe1 : ¬ spec.waveSlices ≤ 1 := by omega
  have hfS : spec.rowFragShift .b128 = 1 := by
    simp [SmemTileSpec.rowFragShift, SmemTileSpec.rowFrags, SmemTileSpec.rowBytes, hCols, hEb, GWidth.dwords]
  have hfM : max 1 (spec.rowFrags .b128 - 1) = 1 := by
    simp [SmemTileSpec.rowFrags, SmemTileSpec.rowBytes, hCols, hEb, GWidth.dwords]
  have hcS : GWidth.byteShift .b128 = 4 := rfl
  have hrS : spec.rowByteShift = 5 := by
    simp [SmemTileSpec.rowByteShift, SmemTileSpec.rowBytes, hCols, hEb]
  unfold emitMatrixSmemWriteAddrSpec
  dsimp only
  simp only [hNotLe1, ↓reduceIte, hfS, hfM, hcS, hrS, execStraightRO_seq, execStraightRO_valuOp]
  dsimp only [execBvInstr]
  simp only [bvWriteSpanDwords_vgpr1]
  refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
  · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7)]
  · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7)]
  · simp only [bvSetLaneReg_same,
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
      bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
      Nat.add_zero]
    rw [hV0 l]
    simp only [(bv32_lane_w_split (w := w.val) (by omega) l.isLt).1,
      (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2,
      bv32_ofNat_shl_eq (by decide : 9 < 32), show (2 ^ 9 : Nat) = 512 by decide]
    have hCore :
        ((BitVec.ofNat 32 l.val >>> ((BitVec.ofNat 32 1).toNat &&& 31)) <<< ((BitVec.ofNat 32 5).toNat &&& 31)) +
        (((BitVec.ofNat 32 l.val &&& BitVec.ofNat 32 1) ^^^
          ((BitVec.ofNat 32 l.val >>> ((BitVec.ofNat 32 1).toNat &&& 31)) &&& BitVec.ofNat 32 1)) <<<
            ((BitVec.ofNat 32 4).toNat &&& 31)) =
        BitVec.ofNat 32 (matSmemWriteOff l) :=
      (by decide : ∀ x : Fin 32,
          ((BitVec.ofNat 32 x.val >>> ((BitVec.ofNat 32 1).toNat &&& 31)) <<< ((BitVec.ofNat 32 5).toNat &&& 31)) +
          (((BitVec.ofNat 32 x.val &&& BitVec.ofNat 32 1) ^^^
            ((BitVec.ofNat 32 x.val >>> ((BitVec.ofNat 32 1).toNat &&& 31)) &&& BitVec.ofNat 32 1)) <<<
              ((BitVec.ofNat 32 4).toNat &&& 31)) =
          BitVec.ofNat 32 (matSmemWriteOff x)) l
    rw [hCore, ← BitVec.ofNat_add]
    have hOff : 512 * w.val + matSmemWriteOff l < 2 ^ 32 := by
      have := l.isLt; simp only [matSmemWriteOff]
      have hx : (l.val % 2) ^^^ ((l.val / 2) % 2) < 2 := by
        rcases Nat.mod_two_eq_zero_or_one l.val with h1 | h1 <;>
          rcases Nat.mod_two_eq_zero_or_one (l.val / 2) with h2 | h2 <;> simp [h1, h2]
      omega
    rw [Nat.mul_comm w.val 512, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hOff]

omit [OpLean.Lang.HwFp] in
lemma emitMatrixSmemFragAddrSpec_straightRO (spec : SmemTileSpec) (width : GWidth)
    (fragIdx : Nat) (waveSel : SmemWaveSel) :
    IsStraightRO (emitMatrixSmemFragAddrSpec spec width fragIdx waveSel) = true := by
  cases waveSel with
  | single =>
      by_cases h0 : (fragIdx == 0) = true <;>
        simp [emitMatrixSmemFragAddrSpec, h0, IsStraightRO]
  | waveRow colShift stride bias =>
      by_cases h0 : (fragIdx == 0) = true <;> by_cases hcs : (colShift == 0) = true <;>
        by_cases hst : (stride == 1) = true <;> by_cases hbi : (bias == 0) = true <;>
        simp [emitMatrixSmemFragAddrSpec, h0, hcs, hst, hbi, IsStraightRO]
  | waveCol colMask stride bias =>
      by_cases h0 : (fragIdx == 0) = true <;> by_cases hst : (stride == 1) = true <;>
        by_cases hbi : (bias == 0) = true <;>
        simp [emitMatrixSmemFragAddrSpec, h0, hst, hbi, IsStraightRO]

lemma emitMatrixSmemFragAddrSpec_wg_execRO (NW : Nat) (spec : SmemTileSpec)
    (hNwLe : NW ≤ 16) (hRows : spec.rows = 16) (hCols : spec.cols = 16) (hEb : spec.elemBytes = 2)
    (hb : Nat) (hHb : hb = 0 ∨ hb = 1) (waveSel : SmemWaveSel)
    (hSelOk : (match waveSel with
      | .single => false
      | .waveRow cs st bi => cs < 32 && 0 < st && st ≤ 64 && bi ≤ 64
      | .waveCol cm st bi => cm ≤ 64 && 0 < st && st ≤ 64 && bi ≤ 64) = true)
    (w : Fin NW) (st₀ : BvWaveState 32)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) :
    let stF := execStraightRO (emitMatrixSmemFragAddrSpec spec .b128 hb waveSel) st₀
    stF.sgprs = st₀.sgprs ∧
    (∀ l : Fin 32, stF.vgprs l 0 = st₀.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l : Fin 32, (stF.vgprs l 4).toNat = 512 * evalSmemWaveSel w.val waveSel + matSmemFragOff hb l) := by
  have hrM : spec.rows - 1 = 15 := by simp [hRows]
  have hrS : spec.rowByteShift = 5 := by
    simp [SmemTileSpec.rowByteShift, SmemTileSpec.rowBytes, hCols, hEb]
  have hcS : GWidth.byteShift .b128 = 4 := rfl
  have hfM : max 1 (spec.rowFrags .b128 - 1) = 1 := by
    simp [SmemTileSpec.rowFrags, SmemTileSpec.rowBytes, hCols, hEb, GWidth.dwords]
  have hDecFrag0 : ∀ l : Fin 32,
      ((BitVec.ofNat 32 l.val &&& BitVec.ofNat 32 15) <<< ((BitVec.ofNat 32 5).toNat &&& 31)) +
      (((BitVec.ofNat 32 l.val &&& BitVec.ofNat 32 15) &&& BitVec.ofNat 32 1) <<< ((BitVec.ofNat 32 4).toNat &&& 31)) =
      BitVec.ofNat 32 (matSmemFragOff 0 l) := by
    intro l
    have h0 : ∀ x : Fin 32,
        ((BitVec.ofNat 32 x.val &&& BitVec.ofNat 32 15) <<< ((BitVec.ofNat 32 5).toNat &&& 31)) +
        (((BitVec.ofNat 32 x.val &&& BitVec.ofNat 32 15) &&& BitVec.ofNat 32 1) <<< ((BitVec.ofNat 32 4).toNat &&& 31)) =
        BitVec.ofNat 32 (matSmemFragOff 0 x) := by decide
    exact h0 l
  have hDecFrag1 : ∀ l : Fin 32,
      ((BitVec.ofNat 32 l.val &&& BitVec.ofNat 32 15) <<< ((BitVec.ofNat 32 5).toNat &&& 31)) +
      ((BitVec.ofNat 32 1 ^^^ ((BitVec.ofNat 32 l.val &&& BitVec.ofNat 32 15) &&& BitVec.ofNat 32 1)) <<< ((BitVec.ofNat 32 4).toNat &&& 31)) =
      BitVec.ofNat 32 (matSmemFragOff 1 l) := by
    intro l
    have h1 : ∀ x : Fin 32,
        ((BitVec.ofNat 32 x.val &&& BitVec.ofNat 32 15) <<< ((BitVec.ofNat 32 5).toNat &&& 31)) +
        ((BitVec.ofNat 32 1 ^^^ ((BitVec.ofNat 32 x.val &&& BitVec.ofNat 32 15) &&& BitVec.ofNat 32 1)) <<< ((BitVec.ofNat 32 4).toNat &&& 31)) =
        BitVec.ofNat 32 (matSmemFragOff 1 x) := by decide
    exact h1 l
  have hModLt512 : ∀ l : Fin 32, matSmemFragOff hb l < 512 := by
    intro l
    have hlt16 : l.val % 16 < 16 := Nat.mod_lt l.val (by omega)
    have hx : (hb % 2) ^^^ ((l.val % 16) % 2) < 2 := by
      rcases hHb with rfl | rfl <;> rcases Nat.mod_two_eq_zero_or_one (l.val % 16) with h2 | h2 <;> simp [h2]
    simp only [matSmemFragOff]; omega
  cases waveSel with
  | single => simp at hSelOk
  | waveRow cs st bi =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hSelOk
      rcases hSelOk with ⟨⟨⟨hCs, hStPos⟩, hStLe⟩, hBiLe⟩
      unfold emitMatrixSmemFragAddrSpec
      simp only [hrM, hrS, hcS, hfM]
      let laneFrag :=
        GStmt.seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .mov [.imm 15] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .and_ [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 1] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
        (.seq (if hb == 0 then .skip else .seq (.valuOp (GRegSpan.v 6 1) .mov [.imm hb] 0)
                (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0))
        (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm 4, .reg (GRegSpan.v 5 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 5, .reg (GRegSpan.v 4 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0))))))))
      set st1 := execStraightRO laneFrag st₀
      have hSt1 : st1.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st1.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st1.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st1.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) := by
        rcases hHb with rfl | rfl
        · dsimp only [st1, laneFrag]
          simp only [beq_self_eq_true, ↓reduceIte, execStraightRO_seq, execStraightRO_skip, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
          · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7)]
          · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7)]
          · simp only [bvSetLaneReg_same,
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
              bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero]
            rw [hV0 l, (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2]
            exact hDecFrag0 l
        · dsimp only [st1, laneFrag]
          simp only [show ((1 : Nat) == 0) = false by decide, Bool.false_eq_true,
            ↓reduceIte, execStraightRO_seq, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
          · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7)]
          · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7)]
          · simp only [bvSetLaneReg_same,
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
              bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero]
            rw [hV0 l, (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2]
            exact hDecFrag1 l
      set st2 := execStraightRO (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0) st1
      have hSt2 : st2.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st2.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st2.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) ∧
          (∀ l : Fin 32, st2.vgprs l 7 = BitVec.ofNat 32 w.val) := by
        dsimp only [st2]
        simp only [execStraightRO_valuOp]
        dsimp only [execBvInstr]
        simp only [bvWriteSpanDwords_vgpr1]
        refine ⟨hSt1.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
        · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt1.2.1 l]
        · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt1.2.2.1 l r hr]
        · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt1.2.2.2 l]
        · rw [bvSetLaneReg_same]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
            List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
            Nat.add_zero, hSt1.2.1 l, hV0 l]
          exact (bv32_lane_w_split (w := w.val) (by omega) l.isLt).1
      let s1 := if cs == 0 then GStmt.skip else .valuOp (GRegSpan.v 7 1) .shr [.imm cs, .reg (GRegSpan.v 7 1)] 0
      set st3 := execStraightRO s1 st2
      have hSt3 : st3.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st3.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st3.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st3.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) ∧
          (∀ l : Fin 32, st3.vgprs l 7 = BitVec.ofNat 32 (w.val >>> cs)) := by
        by_cases hcs0 : cs = 0
        · have hEq : st3 = st2 := by simp [st3, s1, hcs0]
          rw [hEq]
          exact ⟨hSt2.1, hSt2.2.1, hSt2.2.2.1, hSt2.2.2.2.1, fun l => by
            simpa [hcs0, Nat.shiftRight_zero] using hSt2.2.2.2.2 l⟩
        · have hB : (cs == 0) = false := beq_false_of_ne hcs0
          dsimp only [st3]
          simp only [s1, hB, Bool.false_eq_true, ↓reduceIte, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨hSt2.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt2.2.1 l]
          · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt2.2.2.1 l r hr]
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt2.2.2.2.1 l]
          · rw [bvSetLaneReg_same]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero, hSt2.2.2.2.2 l]
            exact bv32_ofNat_shr_lt (by omega : w.val < 2 ^ 32) hCs
      let s2 := if st == 1 then GStmt.skip else .valuOp (GRegSpan.v 7 1) .mulLo [.imm st, .reg (GRegSpan.v 7 1)] 0
      set st4 := execStraightRO s2 st3
      have hSt4 : st4.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st4.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st4.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st4.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) ∧
          (∀ l : Fin 32, st4.vgprs l 7 = BitVec.ofNat 32 ((w.val >>> cs) * st)) := by
        by_cases hst1 : st = 1
        · have hEq : st4 = st3 := by simp [st4, s2, hst1]
          rw [hEq]
          exact ⟨hSt3.1, hSt3.2.1, hSt3.2.2.1, hSt3.2.2.2.1, fun l => by
            simpa [hst1, Nat.mul_one] using hSt3.2.2.2.2 l⟩
        · have hB : (st == 1) = false := beq_false_of_ne hst1
          dsimp only [st4]
          simp only [s2, hB, Bool.false_eq_true, ↓reduceIte, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨hSt3.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt3.2.1 l]
          · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt3.2.2.1 l r hr]
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt3.2.2.2.1 l]
          · rw [bvSetLaneReg_same]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero, hSt3.2.2.2.2 l, ← BitVec.ofNat_mul, Nat.mul_comm]
      let s3 := if bi == 0 then GStmt.skip else .valuOp (GRegSpan.v 7 1) .add [.imm bi, .reg (GRegSpan.v 7 1)] 0
      set st5 := execStraightRO s3 st4
      have hSt5 : st5.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st5.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st5.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st5.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) ∧
          (∀ l : Fin 32, st5.vgprs l 7 = BitVec.ofNat 32 ((w.val >>> cs) * st + bi)) := by
        by_cases hbi0 : bi = 0
        · have hEq : st5 = st4 := by simp [st5, s3, hbi0]
          rw [hEq]
          exact ⟨hSt4.1, hSt4.2.1, hSt4.2.2.1, hSt4.2.2.2.1, fun l => by
            simpa [hbi0, Nat.add_zero] using hSt4.2.2.2.2 l⟩
        · have hB : (bi == 0) = false := beq_false_of_ne hbi0
          dsimp only [st5]
          simp only [s3, hB, Bool.false_eq_true, ↓reduceIte, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨hSt4.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt4.2.1 l]
          · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt4.2.2.1 l r hr]
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt4.2.2.2.1 l]
          · rw [bvSetLaneReg_same]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero, hSt4.2.2.2.2 l, ← BitVec.ofNat_add, Nat.add_comm]
      set st6 := execStraightRO
        (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm 9, .reg (GRegSpan.v 7 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)) st5
      have hSt6 : st6.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st6.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st6.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, (st6.vgprs l 4).toNat = 512 * evalSmemWaveSel w.val (.waveRow cs st bi) + matSmemFragOff hb l) := by
        dsimp only [st6]
        simp only [execStraightRO_seq, execStraightRO_valuOp]
        dsimp only [execBvInstr]
        simp only [bvWriteSpanDwords_vgpr1]
        refine ⟨hSt5.1, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
        · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
            bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt5.2.1 l]
        · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
            bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt5.2.2.1 l r hr]
        · rw [bvSetLaneReg_same]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
            List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
            Nat.add_zero, bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
            bvSetLaneReg_same, hSt5.2.2.2.1 l, hSt5.2.2.2.2 l,
            bv32_ofNat_shl_eq (by decide : 9 < 32), show (2 ^ 9 : Nat) = 512 by decide,
            ← BitVec.ofNat_add, evalSmemWaveSel]
          have hShR : w.val >>> cs ≤ 16 := le_trans (Nat.shiftRight_le w.val cs) (by omega)
          have hOffLt : 512 * ((w.val >>> cs) * st + bi) + matSmemFragOff hb l < 2 ^ 32 := by
            have := hModLt512 l
            have : (w.val >>> cs) * st ≤ 16 * 64 := Nat.mul_le_mul hShR hStLe
            omega
          rw [show ((w.val >>> cs) * st + bi) * 512 + matSmemFragOff hb l =
                512 * ((w.val >>> cs) * st + bi) + matSmemFragOff hb l by ring,
            BitVec.toNat_ofNat, Nat.mod_eq_of_lt hOffLt]
      have hFull : execStraightRO
          (laneFrag.seq ((GStmt.valuOp (GRegSpan.v 7 1) GValuOp.shr [GValuSrc.imm 5, GValuSrc.reg (GRegSpan.v 0 1)] 0).seq
            (s1.seq (s2.seq (s3.seq ((GStmt.valuOp (GRegSpan.v 7 1) GValuOp.shl [GValuSrc.imm 9, GValuSrc.reg (GRegSpan.v 7 1)] 0).seq
              (GStmt.valuOp (GRegSpan.v 4 1) GValuOp.add [GValuSrc.reg (GRegSpan.v 7 1), GValuSrc.reg (GRegSpan.v 4 1)] 0))))))) st₀ = st6 := by
        simp only [st6, st5, st4, st3, st2, st1, execStraightRO_seq]
      rw [hFull]; exact hSt6
  | waveCol cm st bi =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hSelOk
      rcases hSelOk with ⟨⟨⟨hCm, hStPos⟩, hStLe⟩, hBiLe⟩
      unfold emitMatrixSmemFragAddrSpec
      simp only [hrM, hrS, hcS, hfM]
      let laneFrag :=
        GStmt.seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .mov [.imm 15] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .and_ [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm 1] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
        (.seq (if hb == 0 then .skip else .seq (.valuOp (GRegSpan.v 6 1) .mov [.imm hb] 0)
                (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0))
        (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm 4, .reg (GRegSpan.v 5 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 5, .reg (GRegSpan.v 4 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0))))))))
      set st1 := execStraightRO laneFrag st₀
      have hSt1 : st1.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st1.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st1.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st1.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) := by
        rcases hHb with rfl | rfl
        · dsimp only [st1, laneFrag]
          simp only [beq_self_eq_true, ↓reduceIte, execStraightRO_seq, execStraightRO_skip, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
          · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7)]
          · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7)]
          · simp only [bvSetLaneReg_same,
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
              bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero]
            rw [hV0 l, (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2]
            exact hDecFrag0 l
        · dsimp only [st1, laneFrag]
          simp only [show ((1 : Nat) == 0) = false by decide, Bool.false_eq_true,
            ↓reduceIte, execStraightRO_seq, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
          · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7)]
          · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6),
              bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7)]
          · simp only [bvSetLaneReg_same,
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
              bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
              bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
              bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
              bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero]
            rw [hV0 l, (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2]
            exact hDecFrag1 l
      set st3 := execStraightRO
        (.seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
              (.valuOp (GRegSpan.v 7 1) .and_ [.imm cm, .reg (GRegSpan.v 7 1)] 0)) st1
      have hSt3 : st3.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st3.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st3.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st3.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) ∧
          (∀ l : Fin 32, st3.vgprs l 7 = BitVec.ofNat 32 (w.val &&& cm)) := by
        dsimp only [st3]
        simp only [execStraightRO_seq, execStraightRO_valuOp]
        dsimp only [execBvInstr]
        simp only [bvWriteSpanDwords_vgpr1]
        refine ⟨hSt1.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
        · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
            bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt1.2.1 l]
        · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7),
            bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt1.2.2.1 l r hr]
        · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
            bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt1.2.2.2 l]
        · rw [bvSetLaneReg_same]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
            List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
            Nat.add_zero, bvSetLaneReg_same, hSt1.2.1 l, hV0 l,
            (bv32_lane_w_split (w := w.val) (by omega) l.isLt).1]
          rw [bv32_ofNat_and_lt (by omega : cm < 2 ^ 32) (by omega : w.val < 2 ^ 32), Nat.and_comm]
      let s2 := if st == 1 then GStmt.skip else .valuOp (GRegSpan.v 7 1) .mulLo [.imm st, .reg (GRegSpan.v 7 1)] 0
      set st4 := execStraightRO s2 st3
      have hSt4 : st4.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st4.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st4.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st4.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) ∧
          (∀ l : Fin 32, st4.vgprs l 7 = BitVec.ofNat 32 ((w.val &&& cm) * st)) := by
        by_cases hst1 : st = 1
        · have hEq : st4 = st3 := by simp [st4, s2, hst1]
          rw [hEq]
          exact ⟨hSt3.1, hSt3.2.1, hSt3.2.2.1, hSt3.2.2.2.1, fun l => by
            simpa [hst1, Nat.mul_one] using hSt3.2.2.2.2 l⟩
        · have hB : (st == 1) = false := beq_false_of_ne hst1
          dsimp only [st4]
          simp only [s2, hB, Bool.false_eq_true, ↓reduceIte, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨hSt3.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt3.2.1 l]
          · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt3.2.2.1 l r hr]
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt3.2.2.2.1 l]
          · rw [bvSetLaneReg_same]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero, hSt3.2.2.2.2 l, ← BitVec.ofNat_mul, Nat.mul_comm]
      let s3 := if bi == 0 then GStmt.skip else .valuOp (GRegSpan.v 7 1) .add [.imm bi, .reg (GRegSpan.v 7 1)] 0
      set st5 := execStraightRO s3 st4
      have hSt5 : st5.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st5.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st5.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, st5.vgprs l 4 = BitVec.ofNat 32 (matSmemFragOff hb l)) ∧
          (∀ l : Fin 32, st5.vgprs l 7 = BitVec.ofNat 32 ((w.val &&& cm) * st + bi)) := by
        by_cases hbi0 : bi = 0
        · have hEq : st5 = st4 := by simp [st5, s3, hbi0]
          rw [hEq]
          exact ⟨hSt4.1, hSt4.2.1, hSt4.2.2.1, hSt4.2.2.2.1, fun l => by
            simpa [hbi0, Nat.add_zero] using hSt4.2.2.2.2 l⟩
        · have hB : (bi == 0) = false := beq_false_of_ne hbi0
          dsimp only [st5]
          simp only [s3, hB, Bool.false_eq_true, ↓reduceIte, execStraightRO_valuOp]
          dsimp only [execBvInstr]
          simp only [bvWriteSpanDwords_vgpr1]
          refine ⟨hSt4.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt4.2.1 l]
          · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt4.2.2.1 l r hr]
          · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt4.2.2.2.1 l]
          · rw [bvSetLaneReg_same]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
              List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
              Nat.add_zero, hSt4.2.2.2.2 l, ← BitVec.ofNat_add, Nat.add_comm]
      set st6 := execStraightRO
        (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm 9, .reg (GRegSpan.v 7 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)) st5
      have hSt6 : st6.sgprs = st₀.sgprs ∧
          (∀ l : Fin 32, st6.vgprs l 0 = st₀.vgprs l 0) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st6.vgprs l r = st₀.vgprs l r) ∧
          (∀ l : Fin 32, (st6.vgprs l 4).toNat = 512 * evalSmemWaveSel w.val (.waveCol cm st bi) + matSmemFragOff hb l) := by
        dsimp only [st6]
        simp only [execStraightRO_seq, execStraightRO_valuOp]
        dsimp only [execBvInstr]
        simp only [bvWriteSpanDwords_vgpr1]
        refine ⟨hSt5.1, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
        · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
            bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt5.2.1 l]
        · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
            bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt5.2.2.1 l r hr]
        · rw [bvSetLaneReg_same]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
            List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
            Nat.add_zero, bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
            bvSetLaneReg_same, hSt5.2.2.2.1 l, hSt5.2.2.2.2 l,
            bv32_ofNat_shl_eq (by decide : 9 < 32), show (2 ^ 9 : Nat) = 512 by decide,
            ← BitVec.ofNat_add, evalSmemWaveSel]
          have hAndLe : w.val &&& cm ≤ 16 := le_trans Nat.and_le_left (by omega)
          have hOffLt : 512 * ((w.val &&& cm) * st + bi) + matSmemFragOff hb l < 2 ^ 32 := by
            have := hModLt512 l
            have : (w.val &&& cm) * st ≤ 16 * 64 := Nat.mul_le_mul hAndLe hStLe
            omega
          rw [show ((w.val &&& cm) * st + bi) * 512 + matSmemFragOff hb l =
                512 * ((w.val &&& cm) * st + bi) + matSmemFragOff hb l by ring,
            BitVec.toNat_ofNat, Nat.mod_eq_of_lt hOffLt]
      have hFull : execStraightRO
          (laneFrag.seq ((GStmt.valuOp (GRegSpan.v 7 1) GValuOp.shr [GValuSrc.imm 5, GValuSrc.reg (GRegSpan.v 0 1)] 0).seq
            ((GStmt.valuOp (GRegSpan.v 7 1) GValuOp.and_ [GValuSrc.imm cm, GValuSrc.reg (GRegSpan.v 7 1)] 0).seq
              (s2.seq (s3.seq ((GStmt.valuOp (GRegSpan.v 7 1) GValuOp.shl [GValuSrc.imm 9, GValuSrc.reg (GRegSpan.v 7 1)] 0).seq
                (GStmt.valuOp (GRegSpan.v 4 1) GValuOp.add [GValuSrc.reg (GRegSpan.v 7 1), GValuSrc.reg (GRegSpan.v 4 1)] 0))))))) st₀ = st6 := by
        simp only [st6, st5, st4, st3, st1, execStraightRO_seq]
      rw [hFull]; exact hSt6

omit [OpLean.Lang.HwFp] in
lemma emitMatrixStoreAddrSpec_straightRO (lay : MatrixTileSpec) (ldParamId : Nat) :
    IsStraightRO (emitMatrixStoreAddrSpec lay ldParamId) = true := by
  unfold emitMatrixStoreAddrSpec
  by_cases hmw : lay.ctaTileWaves ≤ 1
  · simp [hmw, IsStraightRO]
  · cases lay.rowMode <;>
      by_cases hsr : (lay.subTileRow == 0) = true <;> by_cases hsc : (lay.subTileCol == 0) = true <;>
        simp [hmw, hsr, hsc, IsStraightRO]

lemma emitMatrixStoreAddrSpec_row_wg_execRO (NW : Nat) (lay : MatrixTileSpec)
    (hNw1 : 1 < NW) (hNwLe : NW ≤ 16) (hNwPow : isPow2Bool NW = true)
    (hRows : lay.rows = 16) (hCols : lay.cols = 16) (hEb : lay.elemBytes = 4)
    (hFs : lay.fragStores = 8) (hCta : lay.ctaTileWaves = NW)
    (hDivPos : 0 < lay.waveRowDiv) (hDivPow : isPow2Bool lay.waveRowDiv = true) (hDivLe : lay.waveRowDiv ≤ NW)
    (hWrowPos : 0 < lay.waveRowsPerWave) (hWrowLe : lay.waveRowsPerWave ≤ 16) (hWrowPow : isPow2Bool lay.waveRowsPerWave = true)
    (hWcolPos : 0 < lay.waveColsPerWave) (hWcolLe : lay.waveColsPerWave ≤ 16) (hWcolPow : isPow2Bool lay.waveColsPerWave = true)
    (ldParamId wgX wgY headRows ld : Nat) (hLdLt : ldParamId < 16)
    (w : Fin NW) (st₀ : BvWaveState 32)
    (hWgX : st₀.sgprs 2 = BitVec.ofNat 32 wgX)
    (hWgY : st₀.sgprs 3 = BitVec.ofNat 32 wgY)
    (hLd : st₀.sgprs (20 + ldParamId % 16) = BitVec.ofNat 32 ld)
    (hHp : match lay.rowMode with
      | .byWg => True
      | .batchedWgY hp | .batchedLoop hp | .batchedZero hp =>
          hp < 16 ∧ st₀.sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) :
    let rowBase := match lay.rowMode with
      | .byWg => 16 * (NW * wgY)
      | .batchedWgY _ | .batchedLoop _ | .batchedZero _ => wgX * headRows + 16 * (NW * wgY)
    let colBase := evalStoreColBase lay wgX NW
    let stF := execStraightRO (emitMatrixStoreAddrSpec lay ldParamId) st₀
    (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = st₀.sgprs s) ∧
    stF.sgprs 37 = BitVec.ofNat 32 (8 * ld) ∧
    (∀ l : Fin 32, stF.vgprs l 0 = st₀.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l : Fin 32, stF.vgprs l 4 = BitVec.ofNat 32 (matStoreWgRowByteOff rowBase colBase NW ld 0 lay w l)) := by
  let ldSgpr := 20 + ldParamId % 16
  let rowBase := match lay.rowMode with
    | .byWg => 16 * (NW * wgY)
    | .batchedWgY _ | .batchedLoop _ | .batchedZero _ => wgX * headRows + 16 * (NW * wgY)
  let colBase := evalStoreColBase lay wgX NW
  have hLdRange : 20 ≤ ldSgpr ∧ ldSgpr < 36 := by simp [ldSgpr]; omega
  have hNotLe1 : ¬ lay.ctaTileWaves ≤ 1 := by omega
  have hrS : lay.rowShift = 4 := by simp [MatrixTileSpec.rowShift, hRows]
  have hcS : lay.colShift = 4 := by simp [MatrixTileSpec.colShift, hCols]
  have hebS : lay.elemByteShift = 2 := by simp [MatrixTileSpec.elemByteShift, hEb]
  have hfS : lay.fragStrideShift = 3 := by simp [MatrixTileSpec.fragStrideShift, hFs]
  have ⟨hPowNw, hLogNw, _⟩ := pow2_props_le16 ⟨NW, by omega⟩ hNwPow
  have ⟨hPowDiv, hLogDiv, hDivMod⟩ := pow2_props_le16 ⟨lay.waveRowDiv, by omega⟩ hDivPow
  have ⟨hPowWr, hLogWr, _⟩ := pow2_props_le16 ⟨lay.waveRowsPerWave, by omega⟩ hWrowPow
  have ⟨hPowWc, hLogWc, _⟩ := pow2_props_le16 ⟨lay.waveColsPerWave, by omega⟩ hWcolPow
  dsimp only at hPowNw hLogNw hPowDiv hLogDiv hPowWr hLogWr hPowWc hLogWc hDivMod
  have hCtaShLt : Nat.log2 NW + 4 < 32 := by omega
  have hLogDivLt : Nat.log2 lay.waveRowDiv < 32 := by omega
  have hLogWrLt : Nat.log2 lay.waveRowsPerWave < 32 := by omega
  have hLogWcLt : Nat.log2 lay.waveColsPerWave < 32 := by omega
  have h2CtaSh : 2 ^ (Nat.log2 NW + 4) = 16 * NW := by
    rw [Nat.pow_add, hPowNw, show (2 ^ 4 : Nat) = 16 by decide, Nat.mul_comm]
  have hWdivMod := hDivMod ⟨w.val, by omega⟩
  let sBaseStmt : GStmt :=
    match lay.rowMode with
    | .byWg =>
        .seq (.letScalar 36 (.shl (Nat.log2 NW + 4)) 3 0)
        (.seq (.letScalar 36 .mul 36 ldSgpr)
        (.seq (.letScalar 37 (.shl (Nat.log2 NW + 4)) 2 0)
        (.seq (.letScalar 36 .add 36 37)
              (.letScalar 36 (.shl 2) 36 0))))
    | .batchedWgY hp | .batchedLoop hp | .batchedZero hp =>
        .seq (.letScalar 36 (.shl (Nat.log2 NW + 4)) 3 0)
        (.seq (.letScalar 38 .mul 2 (20 + hp % 16))
        (.seq (.letScalar 36 .add 36 38)
        (.seq (.letScalar 36 .mul 36 ldSgpr)
              (.letScalar 36 (.shl 2) 36 0))))
  dsimp only
  -- 1. sBase -> s[36] = ofNat 32 (4 * (rowBase * ld + colBase))
  set st1 := execStraightRO sBaseStmt st₀
  have hSt1 : st1.vgprs = st₀.vgprs ∧
      st1.sgprs 36 = BitVec.ofNat 32 (4 * (rowBase * ld + colBase)) ∧
      (∀ s, s ≤ 35 ∨ 40 ≤ s → st1.sgprs s = st₀.sgprs s) := by
    have hBatched : ∀ hp, hp < 16 → st₀.sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows →
        let sb := execStraightRO
          (.seq (.letScalar 36 (.shl (Nat.log2 NW + 4)) 3 0)
          (.seq (.letScalar 38 .mul 2 (20 + hp % 16))
          (.seq (.letScalar 36 .add 36 38)
          (.seq (.letScalar 36 .mul 36 ldSgpr)
                (.letScalar 36 (.shl 2) 36 0))))) st₀
        sb.vgprs = st₀.vgprs ∧
        sb.sgprs 36 = BitVec.ofNat 32 (4 * ((wgX * headRows + 16 * (NW * wgY)) * ld + 0)) ∧
        (∀ s, s ≤ 35 ∨ 40 ≤ s → sb.sgprs s = st₀.sgprs s) := by
      intro hp hHpLt hHpEq
      have hHpRg : 20 ≤ 20 + hp % 16 ∧ 20 + hp % 16 < 36 := by omega
      simp only [execStraightRO_seq, execStraightRO_letScalar_shl, execStraightRO_letScalar_mul,
        execStraightRO_letScalar_add]
      dsimp only [execBvInstr]
      refine ⟨rfl, ?_, fun s hs => by
        simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 36), bvSetIdx_of_ne _ _ (by omega : s ≠ 38)]⟩
      simp only [ldSgpr, bvSetIdx_same,
        bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 38),
        bvSetIdx_of_ne _ _ (by decide : (38 : Nat) ≠ 36),
        bvSetIdx_of_ne _ _ (by omega : 2 ≠ 36),
        bvSetIdx_of_ne _ _ (by omega : 20 + hp % 16 ≠ 36),
        bvSetIdx_of_ne _ _ (by omega : 20 + hp % 16 ≠ 38),
        bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 36),
        bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 38),
        hWgX, hWgY, hHpEq, hLd, bv32_shl_nat_eq hCtaShLt, bv32_shl_nat_eq (by decide : 2 < 32),
        h2CtaSh, show (2 ^ 2 : Nat) = 4 by decide, ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
      congr 1; ring
    cases hRm : lay.rowMode with
    | byWg =>
        dsimp only [st1, sBaseStmt, rowBase, colBase, evalStoreColBase]; rw [hRm]
        simp only [execStraightRO_seq, execStraightRO_letScalar_shl, execStraightRO_letScalar_mul,
          execStraightRO_letScalar_add]
        dsimp only [execBvInstr]
        refine ⟨rfl, ?_, fun s hs => by
          rw [bvSetIdx_of_ne _ _ (by omega : s ≠ 36), bvSetIdx_of_ne _ _ (by omega : s ≠ 36),
            bvSetIdx_of_ne _ _ (by omega : s ≠ 37), bvSetIdx_of_ne _ _ (by omega : s ≠ 36),
            bvSetIdx_of_ne _ _ (by omega : s ≠ 36)]⟩
        simp only [ldSgpr, bvSetIdx_same,
          bvSetIdx_of_ne _ _ (by decide : (36 : Nat) ≠ 37),
          bvSetIdx_of_ne _ _ (by decide : (2 : Nat) ≠ 36),
          bvSetIdx_of_ne _ _ (by decide : (3 : Nat) ≠ 36),
          bvSetIdx_of_ne _ _ (by decide : (3 : Nat) ≠ 37),
          bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 36),
          bvSetIdx_of_ne _ _ (by omega : 20 + ldParamId % 16 ≠ 37),
          hWgX, hWgY, hLd, bv32_shl_nat_eq hCtaShLt, bv32_shl_nat_eq (by decide : 2 < 32),
          h2CtaSh, show (2 ^ 2 : Nat) = 4 by decide, ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
        congr 1; ring
    | batchedWgY hp =>
        rw [hRm] at hHp
        simpa only [st1, sBaseStmt, rowBase, colBase, evalStoreColBase, hRm] using hBatched hp hHp.1 hHp.2
    | batchedLoop hp =>
        rw [hRm] at hHp
        simpa only [st1, sBaseStmt, rowBase, colBase, evalStoreColBase, hRm] using hBatched hp hHp.1 hHp.2
    | batchedZero hp =>
        rw [hRm] at hHp
        simpa only [st1, sBaseStmt, rowBase, colBase, evalStoreColBase, hRm] using hBatched hp hHp.1 hHp.2
  have hsLd1 : st1.sgprs ldSgpr = BitVec.ofNat 32 ld := by
    rw [hSt1.2.2 ldSgpr (Or.inl (by omega)), hLd]
  have hs36_1 : st1.sgprs 36 = BitVec.ofNat 32 (4 * (rowBase * ld + colBase)) := hSt1.2.1
  have hv0_1 : ∀ l : Fin 32, st1.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by
    rw [hSt1.1, hV0 l]
  -- 2. Compute v[6] = waveGridRow w.val lay in part 1, then v[4], v[5], v[7]
  set st2a := execStraightRO
    (.seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm (Nat.log2 lay.waveRowDiv), .reg (GRegSpan.v 7 1)] 0)
          (.valuOp (GRegSpan.v 6 1) .shl [.imm (Nat.log2 lay.waveRowsPerWave), .reg (GRegSpan.v 6 1)] 0))) st1
  have hSt2a : st2a.sgprs = st1.sgprs ∧
      (∀ l : Fin 32, st2a.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2a.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st2a.vgprs l 7 = BitVec.ofNat 32 w.val) ∧
      (∀ l : Fin 32, st2a.vgprs l 6 = BitVec.ofNat 32 (lay.waveRowsPerWave * (w.val / lay.waveRowDiv))) := by
    dsimp only [st2a]
    simp only [execStraightRO_seq, execStraightRO_valuOp]
    dsimp only [execBvInstr]
    simp only [bvWriteSpanDwords_vgpr1]
    refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
    · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt1.1]
    · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt1.1]
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
        Nat.add_zero]
      rw [hv0_1 l]
      simpa using (bv32_lane_w_split (w := w.val) (by omega) l.isLt).1
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
        Nat.add_zero]
      rw [hv0_1 l]
      have hWsplit := (bv32_lane_w_split (w := w.val) (by omega) l.isLt).1
      have hDivEq : (BitVec.ofNat 32 w.val >>> ((BitVec.ofNat 32 (Nat.log2 lay.waveRowDiv)).toNat &&& 31)) =
          BitVec.ofNat 32 (w.val / lay.waveRowDiv) := by
        have hMod : (BitVec.ofNat 32 (Nat.log2 lay.waveRowDiv)).toNat &&& 31 = Nat.log2 lay.waveRowDiv &&& 31 := by
          rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : Nat.log2 lay.waveRowDiv < 2 ^ 32)]
        rw [hMod]; exact hWdivMod.1
      rw [hWsplit, hDivEq, bv32_ofNat_shl_eq hLogWrLt, hPowWr, Nat.mul_comm]
  let addSubRow := if lay.subTileRow == 0 then GStmt.skip
    else .valuOp (GRegSpan.v 6 1) .add [.imm lay.subTileRow, .reg (GRegSpan.v 6 1)] 0
  set st2b := execStraightRO addSubRow st2a
  have hSt2b : st2b.sgprs = st1.sgprs ∧
      (∀ l : Fin 32, st2b.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2b.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st2b.vgprs l 7 = BitVec.ofNat 32 w.val) ∧
      (∀ l : Fin 32, st2b.vgprs l 6 = BitVec.ofNat 32 (waveGridRow w.val lay)) := by
    by_cases hsr : lay.subTileRow = 0
    · have hEq : st2b = st2a := by simp [st2b, addSubRow, hsr]
      rw [hEq]
      exact ⟨hSt2a.1, hSt2a.2.1, hSt2a.2.2.1, hSt2a.2.2.2.1, fun l => by
        simpa [waveGridRow, hsr] using hSt2a.2.2.2.2 l⟩
    · have hB : (lay.subTileRow == 0) = false := beq_false_of_ne hsr
      dsimp only [st2b]
      simp only [addSubRow, hB, Bool.false_eq_true, ↓reduceIte, execStraightRO_valuOp]
      dsimp only [execBvInstr]
      simp only [bvWriteSpanDwords_vgpr1]
      refine ⟨hSt2a.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
      · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6), hSt2a.2.1 l]
      · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6), hSt2a.2.2.1 l r hr]
      · rw [bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6), hSt2a.2.2.2.1 l]
      · simp only [bvSetLaneReg_same, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
          List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
          Nat.add_zero]
        rw [hSt2a.2.2.2.2 l, ← BitVec.ofNat_add]
        simp only [waveGridRow, Nat.add_comm]
  set st2c := execStraightRO
    (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm 4, .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm (lay.waveRowDiv - 1), .reg (GRegSpan.v 7 1)] 0)
          (.valuOp (GRegSpan.v 7 1) .shl [.imm (Nat.log2 lay.waveColsPerWave), .reg (GRegSpan.v 7 1)] 0))))))) st2b
  have hSt2c : st2c.sgprs = st1.sgprs ∧
      (∀ l : Fin 32, st2c.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2c.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st2c.vgprs l 5 = BitVec.ofNat 32 l.val) ∧
      (∀ l : Fin 32, st2c.vgprs l 4 = BitVec.ofNat 32 ((16 * waveGridRow w.val lay + l.val / 16) * ld)) ∧
      (∀ l : Fin 32, st2c.vgprs l 7 = BitVec.ofNat 32 (lay.waveColsPerWave * (w.val % lay.waveRowDiv))) := by
    have hv0_2b : ∀ l, st2b.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by
      rw [hSt2b.2.1 l, hV0 l]
    have hsLd2b : st2b.sgprs ldSgpr = BitVec.ofNat 32 ld := by rw [hSt2b.1]; exact hsLd1
    dsimp only [st2c]
    simp only [execStraightRO_seq, execStraightRO_valuOp]
    dsimp only [execBvInstr]
    simp only [bvWriteSpanDwords_vgpr1]
    refine ⟨hSt2b.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_, fun l => ?_⟩
    · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6), hSt2b.2.1 l]
    · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6), hSt2b.2.2.1 l r hr]
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
        Nat.add_zero]
      rw [hv0_2b l]
      simpa using (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, GRegSpan.base,
        GRegSpan.kind, Nat.add_zero]
      have hLdiv16 : (BitVec.ofNat 32 l.val >>> ((BitVec.ofNat 32 4).toNat &&& 31)) = BitVec.ofNat 32 (l.val / 16) :=
        (by decide : ∀ x : Fin 32, (BitVec.ofNat 32 x.val >>> ((BitVec.ofNat 32 4).toNat &&& 31)) = BitVec.ofNat 32 (x.val / 16)) l
      rw [hsLd2b, hSt2b.2.2.2.2 l, hv0_2b l,
        (bv32_lane_w_split (w := w.val) (by omega) l.isLt).2,
        bv32_ofNat_shl_eq (by decide : 4 < 32), show (2 ^ 4 : Nat) = 16 by decide,
        hLdiv16, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
      congr 1; ring
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
        bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
        Nat.add_zero]
      rw [hSt2b.2.2.2.1 l, hWdivMod.2, bv32_ofNat_shl_eq hLogWcLt, hPowWc, Nat.mul_comm]
  let addSubCol := if lay.subTileCol == 0 then GStmt.skip
    else .valuOp (GRegSpan.v 7 1) .add [.imm lay.subTileCol, .reg (GRegSpan.v 7 1)] 0
  set st2d := execStraightRO addSubCol st2c
  have hSt2d : st2d.sgprs = st1.sgprs ∧
      (∀ l : Fin 32, st2d.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2d.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st2d.vgprs l 5 = BitVec.ofNat 32 l.val) ∧
      (∀ l : Fin 32, st2d.vgprs l 4 = BitVec.ofNat 32 ((16 * waveGridRow w.val lay + l.val / 16) * ld)) ∧
      (∀ l : Fin 32, st2d.vgprs l 7 = BitVec.ofNat 32 (waveGridCol w.val lay)) := by
    by_cases hsc : lay.subTileCol = 0
    · have hEq : st2d = st2c := by simp [st2d, addSubCol, hsc]
      rw [hEq]
      exact ⟨hSt2c.1, hSt2c.2.1, hSt2c.2.2.1, hSt2c.2.2.2.1, hSt2c.2.2.2.2.1, fun l => by
        simpa [waveGridCol, hsc] using hSt2c.2.2.2.2.2 l⟩
    · have hB : (lay.subTileCol == 0) = false := beq_false_of_ne hsc
      dsimp only [st2d]
      simp only [addSubCol, hB, Bool.false_eq_true, ↓reduceIte, execStraightRO_valuOp]
      dsimp only [execBvInstr]
      simp only [bvWriteSpanDwords_vgpr1]
      refine ⟨hSt2c.1, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_, fun l => ?_⟩
      · rw [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt2c.2.1 l]
      · rw [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt2c.2.2.1 l r hr]
      · rw [bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7), hSt2c.2.2.2.1 l]
      · rw [bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7), hSt2c.2.2.2.2.1 l]
      · simp only [bvSetLaneReg_same, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
          List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
          Nat.add_zero]
        rw [hSt2c.2.2.2.2.2 l, ← BitVec.ofNat_add]
        simp only [waveGridCol, Nat.add_comm]
  set st2e := execStraightRO
    (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm 4, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 15, .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
          (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0)))))) st2d
  have hs36_2d : st2d.sgprs 36 = BitVec.ofNat 32 (4 * (rowBase * ld + colBase)) := by
    rw [hSt2d.1]; exact hs36_1
  have hSt2e : st2e.sgprs = st1.sgprs ∧
      (∀ l : Fin 32, st2e.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2e.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st2e.vgprs l 4 = BitVec.ofNat 32 (matStoreWgRowByteOff rowBase colBase NW ld 0 lay w l)) := by
    dsimp only [st2e]
    simp only [execStraightRO_seq, execStraightRO_valuOp]
    dsimp only [execBvInstr]
    simp only [bvWriteSpanDwords_vgpr1]
    refine ⟨hSt2d.1, fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
    · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7), hSt2d.2.1 l]
    · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
        bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7), hSt2d.2.2.1 l r hr]
    · simp only [bvSetLaneReg_same,
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
        bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
        bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
        bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, GRegSpan.base,
        GRegSpan.kind, Nat.add_zero]
      have hLmod16 : (BitVec.ofNat 32 15 &&& BitVec.ofNat 32 l.val) = BitVec.ofNat 32 (l.val % 16) :=
        (by decide : ∀ x : Fin 32, (BitVec.ofNat 32 15 &&& BitVec.ofNat 32 x.val) = BitVec.ofNat 32 (x.val % 16)) l
      rw [hs36_2d, hSt2d.2.2.2.1 l, hSt2d.2.2.2.2.1 l, hSt2d.2.2.2.2.2 l, hLmod16,
        bv32_ofNat_shl_eq (by decide : 4 < 32), show (2 ^ 4 : Nat) = 16 by decide,
        ← BitVec.ofNat_add, ← BitVec.ofNat_add, bv32_ofNat_shl_eq (by decide : 2 < 32),
        show (2 ^ 2 : Nat) = 4 by decide, ← BitVec.ofNat_add]
      congr 1; simp only [matStoreWgRowByteOff, wmmaRowOf, wmmaColOf]; ring
  set st3 := execStraightRO (.letScalar 37 (.shl 3) ldSgpr 0) st2e
  have hSt3 : (∀ s, s ≤ 35 ∨ 40 ≤ s → st3.sgprs s = st₀.sgprs s) ∧
      st3.sgprs 37 = BitVec.ofNat 32 (8 * ld) ∧
      (∀ l : Fin 32, st3.vgprs l 0 = st₀.vgprs l 0) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st3.vgprs l r = st₀.vgprs l r) ∧
      (∀ l : Fin 32, st3.vgprs l 4 = BitVec.ofNat 32 (matStoreWgRowByteOff rowBase colBase NW ld 0 lay w l)) := by
    dsimp only [st3]
    simp only [execStraightRO_letScalar_shl]
    dsimp only [execBvInstr]
    refine ⟨fun s hs => ?_, ?_, hSt2e.2.1, hSt2e.2.2.1, hSt2e.2.2.2⟩
    · rw [bvSetIdx_of_ne _ _ (by omega : s ≠ 37), hSt2e.1, hSt1.2.2 s hs]
    · rw [bvSetIdx_same, hSt2e.1, hsLd1, bv32_shl_nat_eq (by decide : 3 < 32),
        show (2 ^ 3 : Nat) = 8 by decide, Nat.mul_comm]
  have hFull : execStraightRO (emitMatrixStoreAddrSpec lay ldParamId) st₀ = st3 := by
    unfold emitMatrixStoreAddrSpec
    simp only [hCta, show ¬ NW ≤ 1 by omega, ↓reduceIte, hCols, show (16 - 1 : Nat) = 15 by decide,
      hrS, hcS, hebS, hfS, ldSgpr]
    cases hRm : lay.rowMode <;>
      simp only [hRm, st3, st2e, addSubCol, st2d, st2c, addSubRow, st2b, st2a, st1, sBaseStmt,
        execStraightRO_seq, ldSgpr]
  rw [hFull]; exact hSt3

lemma emitMatrixStoreAddrSpec_wg_execRO (NW : Nat) (lay : MatrixTileSpec)
    (hNw1 : 1 < NW) (hNwLe : NW ≤ 16) (hNwPow : isPow2Bool NW = true)
    (hRows : lay.rows = 16) (hCols : lay.cols = 16) (hEb : lay.elemBytes = 4)
    (hFs : lay.fragStores = 8) (hCta : lay.ctaTileWaves = NW) (hByWg : lay.rowMode = .byWg)
    (hDivPos : 0 < lay.waveRowDiv) (hDivPow : isPow2Bool lay.waveRowDiv = true) (hDivLe : lay.waveRowDiv ≤ NW)
    (hWrowPos : 0 < lay.waveRowsPerWave) (hWrowLe : lay.waveRowsPerWave ≤ 16) (hWrowPow : isPow2Bool lay.waveRowsPerWave = true)
    (hWcolPos : 0 < lay.waveColsPerWave) (hWcolLe : lay.waveColsPerWave ≤ 16) (hWcolPow : isPow2Bool lay.waveColsPerWave = true)
    (ldParamId wgX wgY ld : Nat) (hLdLt : ldParamId < 16)
    (w : Fin NW) (st₀ : BvWaveState 32)
    (hWgX : st₀.sgprs 2 = BitVec.ofNat 32 wgX)
    (hWgY : st₀.sgprs 3 = BitVec.ofNat 32 wgY)
    (hLd : st₀.sgprs (20 + ldParamId % 16) = BitVec.ofNat 32 ld)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) :
    let stF := execStraightRO (emitMatrixStoreAddrSpec lay ldParamId) st₀
    (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = st₀.sgprs s) ∧
    stF.sgprs 37 = BitVec.ofNat 32 (8 * ld) ∧
    (∀ l : Fin 32, stF.vgprs l 0 = st₀.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l : Fin 32, stF.vgprs l 4 = BitVec.ofNat 32 (matStoreWgByteOff wgX wgY NW ld 0 lay w l)) := by
  have hFull := emitMatrixStoreAddrSpec_row_wg_execRO NW lay hNw1 hNwLe hNwPow hRows hCols hEb hFs hCta
    hDivPos hDivPow hDivLe hWrowPos hWrowLe hWrowPow hWcolPos hWcolLe hWcolPow
    ldParamId wgX wgY 0 ld hLdLt w st₀ hWgX hWgY hLd (by simp [hByWg]) hV0
  simpa only [hByWg, evalStoreColBase, matStoreWgRowByteOff_byWg] using hFull

lemma emitStoreMatrixElemsAux_wg_loop_row_wp {NW : Nat} (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (hPtrLen : hk.tensors.length ≤ regMapPtrSlots)
    (accBase tid rowBase colBase ld perStoreElems perStoreTx : Nat) (lay : MatrixTileSpec)
    (hTid : tid < hk.tensors.length) (hAccBase : 8 ≤ accBase)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave) (hDivPos : 0 < lay.waveRowDiv) :
    ∀ (n i : Nat) (_ : i + n ≤ 8) (hst : HWgMatrixState NW) (bv₀ : BvWorkgroupState NW 32)
      (accVals : Fin NW → Fin 32 → Nat → BitVec 32),
      HWgMatrixMatchesBv hk NW ptrs u32s hst bv₀ →
      (∀ w : Fin NW, colBase + 16 * waveGridCol w.val lay + 16 ≤ ld) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ e : Nat, i ≤ e → e < i + n →
        (bv₀.waves w).vgprs l (accBase + e) = accVals w l e) →
      (∀ w : Fin NW, (bv₀.waves w).sgprs 37 = BitVec.ofNat 32 (8 * ld)) →
      (∀ w : Fin NW, ∀ l : Fin 32, (bv₀.waves w).vgprs l 4 =
        BitVec.ofNat 32 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l)) →
      (∀ w : Fin NW, 4 * ((rowBase + 16 * waveGridRow w.val lay + 16) * ld +
                           (colBase + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32) →
      BvWgGStmtWP (emitStoreMatrixElemsAux accBase (physPtrSaddr tid) 37 perStoreElems perStoreTx i n) bv₀
        (fun bvF =>
          HWgMatrixMatchesBv hk NW ptrs u32s
            { hst with
              hbm := (List.range n).foldl (fun cur k =>
                (List.finRange NW).foldl
                  (fun curW w => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld (i + k) lay w
                    (fun l => accVals w l (i + k)))
                  cur) hst.hbm } bvF)
  | 0, _, _, hst, bv₀, _, hMatch, _, _, _, _, _ => by
      simpa [emitStoreMatrixElemsAux] using BvWgGStmtWP.skip bv₀ hMatch
  | n + 1, i, hi, hst, bv₀, accVals, hMatch, hColB, hAcc, hs37, hv4, hBound => by
      have hiLt : i < 8 := by omega
      let OwnedHbm : Fin NW → BitVec 64 → Prop := fun w a =>
        ∃ l : Fin 32, a = hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l)
      let privOut : Fin NW → BvWavePriv 32 := fun w =>
        privOfWaveState (execBvInstr (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0) (waveView bv₀ w))
      let hbmOut : Fin NW → BitVec 64 → BitVec 32 := fun w =>
        matStoreWgWaveEleRowHbm hst.hbm (hst.ptrs tid) rowBase colBase ld i lay w (fun l => accVals w l i)
      have hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a := by
        rintro w₁ w₂ a hne ⟨l₁, rfl⟩ ⟨l₂, heq⟩
        have hOff1 := lt_trans (matStoreWgWaveEleRowHbm_lt64 l₁ hiLt (hBound w₁)) (by decide : 2 ^ 32 < 2 ^ 64)
        have hOff2 := lt_trans (matStoreWgWaveEleRowHbm_lt64 l₂ hiLt (hBound w₂)) (by decide : 2 ^ 32 < 2 ^ 64)
        have hNat := bv64_add_ofNat_inj_wg hOff1 hOff2 heq
        exact hne (matStoreWgRowByteOff_inj rowBase colBase NW ld lay hColB hBound hRowPos hColPos hDivPos hiLt hiLt hNat).1
      have hStoreStep : BvWgGStmtWP
          (.globalStore (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0 .b32 perStoreTx perStoreElems) bv₀
          (fun bv1 =>
            HWgMatrixMatchesBv hk NW ptrs u32s
              { hst with
                hbm := (List.finRange NW).foldl
                  (fun curW w => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld i lay w
                    (fun l => accVals w l i))
                  hst.hbm } bv1 ∧
            (∀ w : Fin NW, (bv1.waves w).sgprs 37 = BitVec.ofNat 32 (8 * ld)) ∧
            (∀ w : Fin NW, ∀ l : Fin 32, (bv1.waves w).vgprs l 4 =
              BitVec.ofNat 32 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l))) := by
        refine .hbmWriteAtomic bv₀ OwnedHbm privOut hbmOut rfl rfl hDisj ?_ ?_
        · intro w hbmCur hAgree
          refine .atomic { waveView bv₀ w with hbm := hbmCur } rfl rfl ?_
          dsimp only [execBvInstr, matStoreWgWaveEleRowHbm]
          have hPtrL : ∀ l : Fin 32,
              bvAddr64 ((bv₀.waves w).sgprs (physPtrSaddr tid)) ((bv₀.waves w).sgprs (physPtrSaddr tid + 1)) +
                BitVec.ofNat 64 0 + ((bv₀.waves w).vgprs l 4).zeroExtend 64 =
              hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l) := by
            intro l
            rw [hMatch.ptrs_eq w tid hTid, hMatch.ptrs_st, BitVec.add_zero, hv4 w l]
            congr 1
            have h32 := matStoreWgWaveEleRowHbm_lt64 l hiLt (hBound w)
            have h64 := lt_trans h32 (by decide : 2 ^ 32 < 2 ^ 64)
            apply BitVec.eq_of_toNat_eq
            rw [BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
              Nat.mod_eq_of_lt h32, Nat.mod_eq_of_lt h64]
          have hValsWL : ∀ l : Fin 32,
              bvReadSpanDword { waveView bv₀ w with hbm := hbmCur } (GRegSpan.v (accBase + i) 1) l 0 =
                accVals w l i := fun l => by
            simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero, waveView]
            exact hAcc w l i (le_refl _) (by omega)
          refine ⟨rfl, fun a hna => ?_, ?_, fun a ⟨l0, ha⟩ => ?_⟩
          · simp only [bvWriteLanesWidth_b32, bvWriteLanes, waveView, hPtrL]
            have hnone : (List.finRange 32).find? (fun l =>
                hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l) == a) = none := by
              rw [List.find?_eq_none]
              intro l _ heq; simp only [beq_iff_eq] at heq
              exact hna ⟨l, heq.symm⟩
            rw [hnone]
          · simp [privOut, execBvInstr, privOfWaveState, waveView]
          · have hIn1 : ∀ b0 : BitVec 64 → BitVec 32,
                bvWriteLanesWidth .b32 b0
                  (fun l => hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l))
                  (fun l _ => accVals w l i) a = accVals w l0 i := by
              intro b0
              simp only [bvWriteLanesWidth_b32, bvWriteLanes]
              cases hfind : (List.finRange 32).find? (fun l =>
                  hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l) == a) with
              | none =>
                  exfalso
                  have hfl := (List.find?_eq_none.mp hfind) l0 (List.mem_finRange l0)
                  simp [ha] at hfl
              | some lFound =>
                  have hPred : hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w lFound) = a := by
                    simpa using List.find?_some hfind
                  have hOff1 := lt_trans (matStoreWgWaveEleRowHbm_lt64 lFound hiLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
                  have hOff2 := lt_trans (matStoreWgWaveEleRowHbm_lt64 l0 hiLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
                  have hNat := bv64_add_ofNat_inj_wg hOff1 hOff2 (hPred.trans ha)
                  have hLeq := (matStoreWgRowByteOff_inj rowBase colBase NW ld lay hColB hBound hRowPos hColPos hDivPos
                    hiLt hiLt hNat).2.2
                  subst hLeq; rfl
            simp only [bvWriteLanesWidth_b32]
            simp only [hValsWL]
            simp only [waveView, hPtrL]
            simpa [hbmOut, matStoreWgWaveEleRowHbm] using (hIn1 hbmCur).trans (hIn1 hst.hbm).symm
        · intro outHbm hIn hOut
          let merged := (List.finRange NW).foldl
            (fun curW w => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld i lay w (fun l => accVals w l i))
            hst.hbm
          have hMergedEq : outHbm = merged := by
            funext a
            by_cases hOwn : ∃ w : Fin NW, OwnedHbm w a
            · rcases hOwn with ⟨w, hw⟩
              rw [hIn w a hw]
              have hW : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
                  ws.Nodup → w ∈ ws →
                  ws.foldl (fun curW w' => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld i lay w' (fun l => accVals w' l i)) c0 a =
                    hbmOut w a := by
                intro ws c0 hnd hmem
                induction ws generalizing c0 with
                | nil => simp at hmem
                | cons x rest ih =>
                    have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
                    simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
                    rcases hmem with rfl | hr
                    · suffices hrest : ∀ (ys : List (Fin NW)) (c1 : BitVec 64 → BitVec 32),
                          w ∉ ys → ys.foldl (fun curW w' => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld i lay w' (fun l => accVals w' l i)) c1 a = c1 a by
                        rw [hrest rest _ hxns]
                        rcases hw with ⟨l0, ha⟩
                        have hIn1 : ∀ b0 : BitVec 64 → BitVec 32,
                            bvWriteLanesWidth .b32 b0
                              (fun l => hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l))
                              (fun l _ => accVals w l i) a = accVals w l0 i := by
                          intro b0
                          simp only [bvWriteLanesWidth_b32, bvWriteLanes]
                          cases hfind : (List.finRange 32).find? (fun l =>
                              hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w l) == a) with
                          | none =>
                              exfalso
                              have hfl := (List.find?_eq_none.mp hfind) l0 (List.mem_finRange l0)
                              simp [ha] at hfl
                          | some lFound =>
                              have hPred : hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay w lFound) = a := by
                                simpa using List.find?_some hfind
                              have hOff1 := lt_trans (matStoreWgWaveEleRowHbm_lt64 lFound hiLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
                              have hOff2 := lt_trans (matStoreWgWaveEleRowHbm_lt64 l0 hiLt (hBound w)) (by decide : 2 ^ 32 < 2 ^ 64)
                              have hNat := bv64_add_ofNat_inj_wg hOff1 hOff2 (hPred.trans ha)
                              have hLeq := (matStoreWgRowByteOff_inj rowBase colBase NW ld lay hColB hBound hRowPos hColPos hDivPos
                                hiLt hiLt hNat).2.2
                              subst hLeq; rfl
                        simpa [hbmOut, matStoreWgWaveEleRowHbm] using (hIn1 c0).trans (hIn1 hst.hbm).symm
                      intro ys c1 hny
                      induction ys generalizing c1 with
                      | nil => rfl
                      | cons y yr ihy =>
                          simp only [List.foldl_cons]
                          rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy))]
                          have hne : y ≠ w := fun heq => hny (heq ▸ List.mem_cons_self)
                          have hnoty := hDisj w y a hne.symm hw
                          simp only [matStoreWgWaveEleRowHbm, bvWriteLanesWidth_b32, bvWriteLanes]
                          have hnone : (List.finRange 32).find? (fun l =>
                              hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay y l) == a) = none := by
                            rw [List.find?_eq_none]; intro l _ heq; simp only [beq_iff_eq] at heq; exact hnoty ⟨l, heq.symm⟩
                          rw [hnone]
                    · exact ih _ hnr hr
              simpa using (hW (List.finRange NW) hst.hbm (List.nodup_finRange NW) (List.mem_finRange w)).symm
            · have hNo : ∀ w : Fin NW, ¬ OwnedHbm w a := fun w hw => hOwn ⟨w, hw⟩
              rw [hOut a hNo, hMatch.hbm_eq]
              suffices hU : ∀ (ws : List (Fin NW)) (c0 : BitVec 64 → BitVec 32),
                  (∀ w ∈ ws, ¬ OwnedHbm w a) →
                  ws.foldl (fun curW w' => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld i lay w' (fun l => accVals w' l i)) c0 a = c0 a by
                exact (hU (List.finRange NW) hst.hbm (fun w _ => hNo w)).symm
              intro ws c0 hnw
              induction ws generalizing c0 with
              | nil => rfl
              | cons x rest ih =>
                  simp only [List.foldl_cons]
                  rw [ih _ (fun z hz => hnw z (List.mem_cons_of_mem x hz))]
                  simp only [matStoreWgWaveEleRowHbm, bvWriteLanesWidth_b32, bvWriteLanes]
                  have hnone : (List.finRange 32).find? (fun l =>
                      hst.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld i lay x l) == a) = none := by
                    rw [List.find?_eq_none]; intro l _ heq; simp only [beq_iff_eq] at heq
                    exact hnw x List.mem_cons_self ⟨l, heq.symm⟩
                  rw [hnone]
          have hPrivEq : ∀ w : Fin NW, privOut w = bv₀.waves w := fun w => by
            simp [privOut, execBvInstr, privOfWaveState, waveView]
          refine ⟨?_, fun w => ?_, fun w l => ?_⟩
          · refine
              { hbm_eq := hMergedEq
                lds_eq := hMatch.lds_eq
                wgX_eq := fun w => by dsimp only; rw [hPrivEq w]; exact hMatch.wgX_eq w
                wgY_eq := fun w => by dsimp only; rw [hPrivEq w]; exact hMatch.wgY_eq w
                ptrs_eq := fun w idx hidx => by dsimp only; rw [hPrivEq w]; exact hMatch.ptrs_eq w idx hidx
                u32s_eq := fun w j hj => by dsimp only; rw [hPrivEq w]; exact hMatch.u32s_eq w j hj
                loopIters_eq := fun w id hid => by dsimp only; rw [hPrivEq w]; exact hMatch.loopIters_eq w id hid
                loopLims_eq := fun w id hid => by dsimp only; rw [hPrivEq w]; exact hMatch.loopLims_eq w id hid
                lane_eq := fun w l => by dsimp only; rw [hPrivEq w]; exact hMatch.lane_eq w l
                vregs_eq := fun w l r hr => by dsimp only; rw [hPrivEq w]; exact hMatch.vregs_eq w l r hr
                ptrs_st := hMatch.ptrs_st
                u32s_st := hMatch.u32s_st }
          · simp only; rw [hPrivEq w]; exact hs37 w
          · simp only; rw [hPrivEq w]; exact hv4 w l
      cases n with
      | zero =>
          simpa [emitStoreMatrixElemsAux, List.range_one, List.foldl_cons, List.foldl_nil] using
            .mono hStoreStep (fun bv1 h1 => h1.1)
      | succ k =>
          refine .seq _ _ hStoreStep ?_
          intro bv1 ⟨hm1, hs37_1, hv4_1⟩
          let addStmt := GStmt.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)] 0
          refine .seq _ _ (bvWgGStmtWP_lift_ro (s := addStmt) rfl bv1) ?_
          intro bv2 hbv2; subst hbv2
          have hAddSh := fun w => execStraightRO_preserves_shared (s := addStmt) rfl (waveView bv1 w)
          have hView2 : ∀ w : Fin NW,
              waveView { bv1 with waves := fun w => privOfWaveState (execStraightRO addStmt (waveView bv1 w)) } w =
                execStraightRO addStmt (waveView bv1 w) :=
            waveView_with_waves_eq bv1 _ (fun w => (hAddSh w).1) (fun w => (hAddSh w).2.1) (fun w => (hAddSh w).2.2)
          have hMatch2 : HWgMatrixMatchesBv hk NW ptrs u32s
              { hst with
                hbm := (List.finRange NW).foldl
                  (fun curW w => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld i lay w
                    (fun l => accVals w l i))
                  hst.hbm }
              { bv1 with waves := fun w => privOfWaveState (execStraightRO addStmt (waveView bv1 w)) } :=
            { hbm_eq := hm1.hbm_eq
              lds_eq := hm1.lds_eq
              wgX_eq := fun w => by
                simp only [waves_privOf_sgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr, waveView]
                exact hm1.wgX_eq w
              wgY_eq := fun w => by
                simp only [waves_privOf_sgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr, waveView]
                exact hm1.wgY_eq w
              ptrs_eq := fun w idx hidx => by
                simp only [waves_privOf_sgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr, waveView]
                exact hm1.ptrs_eq w idx hidx
              u32s_eq := fun w j hj => by
                simp only [waves_privOf_sgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr, waveView]
                exact hm1.u32s_eq w j hj
              loopIters_eq := fun w id hid => by
                simp only [waves_privOf_sgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr, waveView]
                exact hm1.loopIters_eq w id hid
              loopLims_eq := fun w id hid => by
                simp only [waves_privOf_sgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr, waveView]
                exact hm1.loopLims_eq w id hid
              lane_eq := fun w l => by
                simp only [addStmt, waves_privOf_vgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr,
                  bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4), waveView]
                exact hm1.lane_eq w l
              vregs_eq := fun w l r hr => by
                simp only [addStmt, waves_privOf_vgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr,
                  bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4), waveView]
                exact hm1.vregs_eq w l r hr
              ptrs_st := hm1.ptrs_st
              u32s_st := hm1.u32s_st }
          have hAcc2 : ∀ w l e, i + 1 ≤ e → e < i + 1 + (k + 1) →
              ({ bv1 with waves := fun w => privOfWaveState (execStraightRO addStmt (waveView bv1 w)) }.waves w).vgprs l
                (accBase + e) = accVals w l e := fun w l e he1 he2 => by
            simp only [addStmt, waves_privOf_vgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr,
              bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : accBase + e ≠ 4), waveView]
            rw [hm1.vregs_eq w l _ (by omega), ← hMatch.vregs_eq w l _ (by omega), hAcc w l e (by omega) (by omega)]
          have hs37_2 : ∀ w : Fin NW,
              ({ bv1 with waves := fun w => privOfWaveState (execStraightRO addStmt (waveView bv1 w)) }.waves w).sgprs 37 =
                BitVec.ofNat 32 (8 * ld) := fun w => by
            simp only [addStmt, waves_privOf_sgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr, waveView]
            exact hs37_1 w
          have hv4_2 : ∀ w : Fin NW, ∀ l : Fin 32,
              ({ bv1 with waves := fun w => privOfWaveState (execStraightRO addStmt (waveView bv1 w)) }.waves w).vgprs l 4 =
                BitVec.ofNat 32 (matStoreWgRowByteOff rowBase colBase NW ld (i + 1) lay w l) := fun w l => by
            simp only [addStmt, waves_privOf_vgprs, privOfWaveState, execStraightRO_valuOp, execBvInstr,
              bvWriteSpanDwords_vgpr1, bvSetLaneReg_same]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
              List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
              GRegSpan.v, GRegSpan.s, GRegSpan.base, GRegSpan.kind, Nat.add_zero, waveView]
            rw [hs37_1 w, hv4_1 w l, ← BitVec.ofNat_add]
            congr 1; simp only [matStoreWgRowByteOff, wmmaRowOf]; ring
          have hIh := emitStoreMatrixElemsAux_wg_loop_row_wp hk ptrs u32s hPtrLen accBase tid rowBase colBase ld
            perStoreElems perStoreTx lay hTid hAccBase hRowPos hColPos hDivPos (k + 1) (i + 1) (by omega)
            { hst with
              hbm := (List.finRange NW).foldl
                (fun curW w => matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld i lay w
                  (fun l => accVals w l i))
                hst.hbm }
            _ accVals hMatch2 hColB hAcc2 hs37_2 hv4_2 hBound
          refine .mono hIh ?_
          intro bvF hMF
          have hRange : (List.range (k + 2)).map (fun t => i + t) =
              i :: (List.range (k + 1)).map (fun t => i + 1 + t) := by
            rw [List.range_succ_eq_map, List.map_cons, List.map_map, Nat.add_zero]
            congr 1; apply List.map_congr_left; intro t _; simp only [Function.comp_def]; omega
          let waveStep := fun cur e =>
            (List.finRange NW).foldl (fun curW w =>
              matStoreWgWaveEleRowHbm curW (hst.ptrs tid) rowBase colBase ld e lay w (fun l => accVals w l e)) cur
          have hEqHbm :
              (List.range (k + 1)).foldl (fun cur m => waveStep cur (i + 1 + m)) (waveStep hst.hbm i) =
              (List.range (k + 2)).foldl (fun cur m => waveStep cur (i + m)) hst.hbm := by
            have hCong := congrArg (List.foldl waveStep hst.hbm) hRange
            simpa [List.foldl_map, List.foldl_cons, waveStep] using hCong.symm
          dsimp only at hMF ⊢
          rw [hEqHbm] at hMF
          exact hMF

lemma emitStoreMatrixElemsAux_wg_loop_wp {NW : Nat} (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (hPtrLen : hk.tensors.length ≤ regMapPtrSlots)
    (accBase tid ld perStoreElems perStoreTx : Nat) (lay : MatrixTileSpec)
    (hTid : tid < hk.tensors.length) (hAccBase : 8 ≤ accBase)
    (hRowPos : 0 < lay.waveRowsPerWave) (hColPos : 0 < lay.waveColsPerWave) (hDivPos : 0 < lay.waveRowDiv)
    (_hColBound : ∀ w : Fin NW, ∀ wgX : Nat, True → True) :
    ∀ (n i : Nat) (_ : i + n ≤ 8) (hst : HWgMatrixState NW) (bv₀ : BvWorkgroupState NW 32)
      (accVals : Fin NW → Fin 32 → Nat → BitVec 32),
      HWgMatrixMatchesBv hk NW ptrs u32s hst bv₀ →
      (∀ w : Fin NW, 16 * (NW * hst.wgX + waveGridCol w.val lay) + 16 ≤ ld) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ e : Nat, i ≤ e → e < i + n →
        (bv₀.waves w).vgprs l (accBase + e) = accVals w l e) →
      (∀ w : Fin NW, (bv₀.waves w).sgprs 37 = BitVec.ofNat 32 (8 * ld)) →
      (∀ w : Fin NW, ∀ l : Fin 32, (bv₀.waves w).vgprs l 4 =
        BitVec.ofNat 32 (matStoreWgByteOff hst.wgX hst.wgY NW ld i lay w l)) →
      (∀ w : Fin NW, 4 * ((16 * (NW * hst.wgY + waveGridRow w.val lay) + 16) * ld +
                           (16 * (NW * hst.wgX + waveGridCol w.val lay) + 16)) < 2 ^ 32) →
      BvWgGStmtWP (emitStoreMatrixElemsAux accBase (physPtrSaddr tid) 37 perStoreElems perStoreTx i n) bv₀
        (fun bvF =>
          HWgMatrixMatchesBv hk NW ptrs u32s
            { hst with
              hbm := (List.range n).foldl (fun cur k =>
                (List.finRange NW).foldl
                  (fun curW w => matStoreWgWaveEleHbm curW (hst.ptrs tid) hst.wgX hst.wgY ld (i + k) lay w
                    (fun l => accVals w l (i + k)))
                  cur) hst.hbm } bvF) := by
  intro n i hi hst bv₀ accVals hM hCB hAcc hs37 hv4 hBnd
  have hRow := emitStoreMatrixElemsAux_wg_loop_row_wp hk ptrs u32s hPtrLen
    accBase tid (16 * (NW * hst.wgY)) (16 * (NW * hst.wgX)) ld perStoreElems perStoreTx lay
    hTid hAccBase hRowPos hColPos hDivPos n i hi hst bv₀ accVals hM
    (fun w => by simpa [Nat.mul_add] using hCB w) hAcc hs37
    (fun w l => by simpa [matStoreWgRowByteOff_byWg] using hv4 w l)
    (fun w => by simpa [Nat.mul_add] using hBnd w)
  simpa only [matStoreWgWaveEleRowHbm, matStoreWgWaveEleHbm, matStoreWgRowByteOff_byWg] using hRow

-- ===========================================================================
-- 5. Structural Multi-Wave Statement Refinement & Top-Level `BvWgExec`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
lemma pow2_props_le64 :
    ∀ d : Fin 65, isPow2Bool d.val = true →
      2 ^ Nat.log2 d.val = d.val ∧ Nat.log2 d.val ≤ 6 := by
  decide

@[inline] def evalTileSrcWave (v : Fin 32 → Nat → BitVec 32) (u32s : Nat → BitVec 32)
    (l : Fin 32) (e : Nat) : HTileSrc → BitVec 32
  | .reg r => v l (tileRegBase r + e)
  | .u32Param p => u32s p
  | .negInf => 0xFF800000#32

omit [OpLean.Lang.HwFp] in
lemma emitTileMapElemAux_straightRO (arch : String) (dstBase : Nat) (op : HMapOp)
    (src0 src1 : HTileSrc) (flopsPerElem ele : Nat) :
    ∀ n : Nat, IsStraightRO (emitTileMapElemAux arch dstBase op src0 src1 flopsPerElem ele n) = true
  | 0 => rfl
  | n + 1 => by
      simp [emitTileMapElemAux, IsStraightRO, emitTileMapElemAux_straightRO arch dstBase op src0 src1 flopsPerElem (ele + 1) n]

omit [OpLean.Lang.HwFp] in
lemma emitTileMapElem_straightRO (arch : String) (dst : TileReg) (op : HMapOp)
    (src0 src1 : HTileSrc) (flopsPerElem : Nat) :
    IsStraightRO (emitTileMapElem arch dst op src0 src1 flopsPerElem) = true := by
  unfold emitTileMapElem
  by_cases hinf : (src0 == .negInf || src1 == .negInf) = true <;>
    simp [hinf, IsStraightRO, emitTileMapElemAux_straightRO]

omit [OpLean.Lang.HwFp] in
lemma evalTileSrc_exec_read (dst : TileReg) (u32Len : Nat) (u32s : Nat → BitVec 32)
    (hU32Len : u32Len ≤ 16) (vInit : Fin 32 → Nat → BitVec 32) (ele : Nat) (hele : ele < dst.dwords)
    (src : HTileSrc) (hWf : wfTileSrc dst u32Len src = true)
    (stCur : BvWaveState 32) (hU32 : ∀ j < u32Len, stCur.sgprs (20 + j) = u32s j)
    (hS38 : (src == .negInf) = true → stCur.sgprs 38 = 0xFF800000#32)
    (hAgree : ∀ l r, (∀ d < ele, r ≠ tileRegBase dst + d) → stCur.vgprs l r = vInit l r)
    (l : Fin 32) :
    bvEvalValuSrc stCur l (lowerTileSrc "gfx1100" src ele) = evalTileSrcWave vInit u32s l ele src := by
  cases src with
  | reg r =>
      simp only [wfTileSrc, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Bool.or_eq_true] at hWf
      rcases hWf with ⟨⟨_, _⟩, hAlias⟩
      have hBaseEq : (physTileReg "gfx1100" r).base = tileRegBase r := tileRegBase_eq_phys r
      simp only [lowerTileSrc, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
        Option.getD_some, GRegSpan.base, GRegSpan.kind, Nat.add_zero, evalTileSrcWave, hBaseEq]
      apply hAgree l (tileRegBase r + ele)
      intro d hd hEq
      rcases hAlias with (hSame | hGe) | hLe <;> omega
  | u32Param p =>
      have hp : p < u32Len := by simpa [wfTileSrc] using hWf
      have hp16 : p < 16 := Nat.lt_of_lt_of_le hp hU32Len
      simp [lowerTileSrc, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, GRegSpan.kind, GRegSpan.base,
        Nat.add_zero, Nat.mod_eq_of_lt hp16, hU32 p hp, evalTileSrcWave]
  | negInf =>
      simp [lowerTileSrc, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, GRegSpan.kind, GRegSpan.base,
        Nat.add_zero, hS38 (by decide), evalTileSrcWave]

omit [OpLean.Lang.HwFp] in
lemma emitTileMapElemAux_succ_eq (dstBase : Nat) (op : HMapOp) (src0 src1 : HTileSrc)
    (flopsPerElem ele n : Nat) (hOp : op.isUnaryWgMat = true ∨ op.isBinaryWgMat = true) :
    emitTileMapElemAux "gfx1100" dstBase op src0 src1 flopsPerElem ele (n + 1) =
      .seq (.valuOp (GRegSpan.v (dstBase + ele) 1) (lowerMapOp op)
        (if op.isUnaryWgMat then [lowerTileSrc "gfx1100" src0 ele]
         else [lowerTileSrc "gfx1100" src0 ele, lowerTileSrc "gfx1100" src1 ele]) flopsPerElem)
        (emitTileMapElemAux "gfx1100" dstBase op src0 src1 flopsPerElem (ele + 1) n) := by
  cases op <;> simp [emitTileMapElemAux, HMapOp.isUnaryWgMat, HMapOp.isBinaryWgMat] at hOp ⊢

lemma emitTileMapElemAux_execRO (dst : TileReg) (op : HMapOp) (src0 src1 : HTileSrc)
    (flopsPerElem u32Len : Nat) (u32s : Nat → BitVec 32) (hU32Len : u32Len ≤ 16)
    (vInit : Fin 32 → Nat → BitVec 32)
    (hOpOk : op.isUnaryWgMat = true ∨ op.isBinaryWgMat = true)
    (hSrc0 : wfTileSrc dst u32Len src0 = true)
    (hSrc1 : op.isUnaryWgMat = true ∨ wfTileSrc dst u32Len src1 = true) :
    ∀ (n ele : Nat) (_ : ele + n = dst.dwords) (stCur : BvWaveState 32),
      (∀ j < u32Len, stCur.sgprs (20 + j) = u32s j) →
      ((src0 == .negInf || src1 == .negInf) = true → stCur.sgprs 38 = 0xFF800000#32) →
      (∀ l r, (∀ d < ele, r ≠ tileRegBase dst + d) → stCur.vgprs l r = vInit l r) →
      let stF := execStraightRO (emitTileMapElemAux "gfx1100" (tileRegBase dst) op src0 src1 flopsPerElem ele n) stCur
      stF.sgprs = stCur.sgprs ∧
      (∀ l r, (∀ k < n, r ≠ tileRegBase dst + (ele + k)) → stF.vgprs l r = stCur.vgprs l r) ∧
      (∀ l k, k < n → stF.vgprs l (tileRegBase dst + (ele + k)) =
        bvEvalValuOp (lowerMapOp op) (evalTileSrcWave vInit u32s l (ele + k) src0)
          (if op.isUnaryWgMat then 0#32 else evalTileSrcWave vInit u32s l (ele + k) src1) 0#32)
  | 0, ele, _, stCur, _, _, _ => ⟨rfl, fun _ _ _ => rfl, fun _ _ hk => absurd hk (Nat.not_lt_zero _)⟩
  | n + 1, ele, hSum, stCur, hU32, hS38, hAgree => by
      have hele : ele < dst.dwords := by omega
      let step := GStmt.valuOp (GRegSpan.v (tileRegBase dst + ele) 1) (lowerMapOp op)
        (if op.isUnaryWgMat then [lowerTileSrc "gfx1100" src0 ele]
         else [lowerTileSrc "gfx1100" src0 ele, lowerTileSrc "gfx1100" src1 ele]) flopsPerElem
      set st1 := execStraightRO step stCur
      have hStepSg : st1.sgprs = stCur.sgprs := by
        simp only [st1, step, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1]
      have hStepVal : ∀ l : Fin 32,
          st1.vgprs l (tileRegBase dst + ele) =
            bvEvalValuOp (lowerMapOp op) (evalTileSrcWave vInit u32s l ele src0)
              (if op.isUnaryWgMat then 0#32 else evalTileSrcWave vInit u32s l ele src1) 0#32 := by
        intro l
        simp only [st1, step, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same]
        have hS0 := evalTileSrc_exec_read dst u32Len u32s hU32Len vInit ele hele src0 hSrc0 stCur hU32
          (fun h => hS38 (by simp [h])) hAgree l
        rcases hOpOk with hUn | hBin
        · cases op <;> simp [HMapOp.isUnaryWgMat] at hUn ⊢
          all_goals simp [lowerMapOp, bvEvalValuOp, hS0]
        · have hNotUn : op.isUnaryWgMat = false := by
            cases op <;> simp [HMapOp.isBinaryWgMat, HMapOp.isUnaryWgMat] at hBin ⊢
          have hWf1 : wfTileSrc dst u32Len src1 = true := hSrc1.resolve_left (by simp [hNotUn])
          have hS1 := evalTileSrc_exec_read dst u32Len u32s hU32Len vInit ele hele src1 hWf1 stCur hU32
            (fun h => hS38 (by simp [h])) hAgree l
          cases op <;> simp [HMapOp.isBinaryWgMat, HMapOp.isUnaryWgMat] at hBin ⊢
          all_goals simp [lowerMapOp, bvEvalValuOp, hS0, hS1]
      have hStepOther : ∀ l r, r ≠ tileRegBase dst + ele → st1.vgprs l r = stCur.vgprs l r := fun l r hr => by
        simp only [st1, step, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ hr]
      have hAgree1 : ∀ l r, (∀ d < ele + 1, r ≠ tileRegBase dst + d) → st1.vgprs l r = vInit l r := by
        intro l r hr
        rw [hStepOther l r (hr ele (Nat.lt_succ_self ele))]
        exact hAgree l r (fun d hd => hr d (Nat.lt_succ_of_lt hd))
      have hIh := emitTileMapElemAux_execRO dst op src0 src1 flopsPerElem u32Len u32s hU32Len
        vInit hOpOk hSrc0 hSrc1 n (ele + 1) (by omega) st1
        (fun j hj => by rw [hStepSg]; exact hU32 j hj)
        (fun h => by rw [hStepSg]; exact hS38 h)
        hAgree1
      rw [emitTileMapElemAux_succ_eq _ _ _ _ _ _ _ hOpOk, execStraightRO_seq]
      refine ⟨hIh.1.trans hStepSg, fun l r hr => ?_, fun l k hk => ?_⟩
      · have hr1 : r ≠ tileRegBase dst + ele := hr 0 (Nat.zero_lt_succ _)
        have hrTail : ∀ k < n, r ≠ tileRegBase dst + (ele + 1 + k) := fun k hk => by
          have := hr (k + 1) (Nat.succ_lt_succ hk); omega
        exact (hIh.2.1 l r hrTail).trans (hStepOther l r hr1)
      · cases k with
        | zero =>
            rw [Nat.add_zero]
            exact (hIh.2.1 l (tileRegBase dst + ele) (fun k' _ => by omega)).trans (hStepVal l)
        | succ k' =>
            have hk' : k' < n := Nat.lt_of_succ_lt_succ hk
            have hEqK : ele + (k' + 1) = ele + 1 + k' := by omega
            rw [hEqK]
            exact hIh.2.2 l k' hk'

lemma emitTileMapElem_execRO (dst : TileReg) (op : HMapOp) (src0 src1 : HTileSrc)
    (flopsPerElem u32Len : Nat) (u32s : Nat → BitVec 32) (hU32Len : u32Len ≤ 16)
    (st₀ : BvWaveState 32) (vInit : Fin 32 → Nat → BitVec 32)
    (hOpOk : op.isUnaryWgMat = true ∨ op.isBinaryWgMat = true)
    (hSrc0 : wfTileSrc dst u32Len src0 = true)
    (hSrc1 : op.isUnaryWgMat = true ∨ wfTileSrc dst u32Len src1 = true)
    (hU32 : ∀ j < u32Len, st₀.sgprs (20 + j) = u32s j)
    (hVg : ∀ l : Fin 32, ∀ r : Nat, st₀.vgprs l r = vInit l r) :
    let stF := execStraightRO (emitTileMapElem "gfx1100" dst op src0 src1 flopsPerElem) st₀
    (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = st₀.sgprs s) ∧
    (∀ l r, (∀ d < dst.dwords, r ≠ tileRegBase dst + d) → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l d, d < dst.dwords → stF.vgprs l (tileRegBase dst + d) =
      bvEvalValuOp (lowerMapOp op) (evalTileSrcWave vInit u32s l d src0)
        (if op.isUnaryWgMat then 0#32 else evalTileSrcWave vInit u32s l d src1) 0#32) := by
  let setupNegInf : GStmt :=
    if src0 == .negInf || src1 == .negInf then
      .seq (.letScalar 38 (.movk 0xFF80) 0 0) (.letScalar 38 (.shl 16) 38 0)
    else .skip
  set st1 := execStraightRO setupNegInf st₀
  have hSt1 : st1.vgprs = st₀.vgprs ∧
      (∀ s, s ≤ 35 ∨ 40 ≤ s → st1.sgprs s = st₀.sgprs s) ∧
      (∀ j < u32Len, st1.sgprs (20 + j) = u32s j) ∧
      ((src0 == .negInf || src1 == .negInf) = true → st1.sgprs 38 = 0xFF800000#32) := by
    by_cases hinf : (src0 == .negInf || src1 == .negInf) = true
    · have h38 : (execBvInstr (.sLshlB32 38 38 16) (execBvInstr (.sMovkI32 38 0xFF80) st₀)).sgprs 38 =
          0xFF800000#32 := by
        dsimp only [execBvInstr]
        rw [bvSetIdx_same, bvSetIdx_same]
        decide
      simp only [st1, setupNegInf, hinf, ↓reduceIte, execStraightRO_seq, execStraightRO_letScalar_movk,
        execStraightRO_letScalar_shl]
      refine ⟨rfl, fun s hs => ?_, fun j hj => ?_, fun _ => h38⟩
      · simp [execBvInstr, bvSetIdx_of_ne _ _ (by omega : s ≠ 38)]
      · have h20ne : 20 + j ≠ 38 := by omega
        simp only [execBvInstr, bvSetIdx_of_ne _ _ h20ne]; exact hU32 j hj
    · simp only [st1, setupNegInf, hinf, Bool.false_eq_true, ↓reduceIte, execStraightRO]
      exact ⟨trivial, fun _ _ => trivial, hU32, fun hc => False.elim hc⟩
  have hAux := emitTileMapElemAux_execRO dst op src0 src1 flopsPerElem u32Len u32s hU32Len vInit
    hOpOk hSrc0 hSrc1 dst.dwords 0 (Nat.zero_add dst.dwords) st1 hSt1.2.2.1 hSt1.2.2.2
    (fun l r _ => by rw [hSt1.1, hVg l r])
  have hBaseEq : (physTileReg "gfx1100" dst).base = tileRegBase dst := tileRegBase_eq_phys dst
  have hSt1Pos : (src0 == .negInf || src1 == .negInf) = true →
      execStraightRO (.letScalar 38 (.shl 16) 38 0) (execStraightRO (.letScalar 38 (.movk 0xFF80) 0 0) st₀) = st1 := fun hi => by
    simp [st1, setupNegInf, hi, execStraightRO_seq]
  have hSt1Neg : ¬ (src0 == .negInf || src1 == .negInf) = true → st1 = st₀ := fun hi => by
    simp [st1, setupNegInf, hi]
  unfold emitTileMapElem
  rw [hBaseEq]
  refine ⟨fun s hs => ?_, fun l r hr => ?_, fun l d hd => ?_⟩
  · by_cases hinf : (src0 == .negInf || src1 == .negInf) = true
    · simp only [hinf, ↓reduceIte, execStraightRO_seq]; rw [hSt1Pos hinf, hAux.1, hSt1.2.1 s hs]
    · simp only [hinf, Bool.false_eq_true, ↓reduceIte, execStraightRO_seq, execStraightRO]
      have hAuxSg := hAux.1; rw [hSt1Neg hinf] at hAuxSg; rw [hAuxSg]
  · by_cases hinf : (src0 == .negInf || src1 == .negInf) = true
    · simp only [hinf, ↓reduceIte, execStraightRO_seq]
      rw [hSt1Pos hinf, hAux.2.1 l r (fun k hk => by simpa only [Nat.zero_add] using hr k hk), hSt1.1]
    · simp only [hinf, Bool.false_eq_true, ↓reduceIte, execStraightRO_seq, execStraightRO]
      have hv := hAux.2.1 l r (fun k hk => by simpa only [Nat.zero_add] using hr k hk)
      rw [hSt1Neg hinf] at hv; exact hv
  · by_cases hinf : (src0 == .negInf || src1 == .negInf) = true
    · simp only [hinf, ↓reduceIte, execStraightRO_seq]
      rw [hSt1Pos hinf]; simpa only [Nat.zero_add] using hAux.2.2 l d hd
    · simp only [hinf, Bool.false_eq_true, ↓reduceIte, execStraightRO_seq, execStraightRO]
      have hv := hAux.2.2 l d hd; rw [hSt1Neg hinf] at hv; simpa only [Nat.zero_add] using hv

omit [OpLean.Lang.HwFp] in
lemma emitTileRowReduce16Aux_straightRO (dstBase : Nat) (op : GValuOp) (flopsPerElem ele : Nat) :
    ∀ n : Nat, IsStraightRO (emitTileRowReduce16Aux dstBase op flopsPerElem ele n) = true
  | 0 => rfl
  | n + 1 => by
      simp [emitTileRowReduce16Aux, IsStraightRO,
        emitTileRowReduce16Aux_straightRO dstBase op flopsPerElem (ele + 1) n]

omit [OpLean.Lang.HwFp] in
lemma emitTileRowReduce16_straightRO (arch : String) (dst : TileReg) (op : HMapOp)
    (flopsPerElem : Nat) :
    IsStraightRO (emitTileRowReduce16 arch dst op flopsPerElem) = true :=
  emitTileRowReduce16Aux_straightRO (physTileReg arch dst).base (lowerMapOp op) flopsPerElem 0 dst.dwords

lemma rowReduce16Step_execRO (reg : Nat) (hReg : 8 ≤ reg) (op : GValuOp) (mask flops : Nat)
    (hOp : op = .add ∨ op = .mulLo ∨ op = .xor ∨ op = .fadd ∨ op = .fsub ∨ op = .fmul ∨ op = .fmax)
    (st : BvWaveState 32) :
    let step := GStmt.seq (.dsSwizzle (GRegSpan.v 5 1) reg mask)
      (.valuOp (GRegSpan.v reg 1) op [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v reg 1)] flops)
    let st' := execStraightRO step st
    st'.sgprs = st.sgprs ∧
    (∀ l r, r ≠ 5 → r ≠ reg → st'.vgprs l r = st.vgprs l r) ∧
    (∀ l : Fin 32, st'.vgprs l reg = rowReduce16Step op mask (fun l' => st.vgprs l' reg) l) := by
  have hNe5 : reg ≠ 5 := by omega
  let st1 := execBvInstr (.dsSwizzle (GRegSpan.v 5 1) reg mask) st
  have hSt1Sg : st1.sgprs = st.sgprs := by
    simp only [st1, execBvInstr, bvWriteSpanDwords_vgpr1]
  have hSt1Vg : ∀ l r, r ≠ 5 → st1.vgprs l r = st.vgprs l r := fun l r hr => by
    simp only [st1, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ hr]
  have hSt1_5 : ∀ l : Fin 32, st1.vgprs l 5 = st.vgprs ⟨dsSwizzleBitMode mask l.val, dsSwizzleBitMode_lt32 mask l⟩ reg := by
    intro l
    simp only [st1, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same, Nat.zero_lt_succ, ↓reduceDIte,
      Nat.mod_eq_of_lt (dsSwizzleBitMode_lt32 mask l)]
  set st2 := execStraightRO (.valuOp (GRegSpan.v reg 1) op [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v reg 1)] flops) st1
  have hSt2Sg : st2.sgprs = st1.sgprs := by
    simp only [st2, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1]
  have hSt2Other : ∀ l r, r ≠ reg → st2.vgprs l r = st1.vgprs l r := fun l r hr => by
    simp only [st2, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ hr]
  have hEqFull : execStraightRO
      (.seq (.dsSwizzle (GRegSpan.v 5 1) reg mask)
            (.valuOp (GRegSpan.v reg 1) op [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v reg 1)] flops)) st = st2 := by
    simp only [execStraightRO_seq, execStraightRO_dsSwizzle, st1, st2]
  refine ⟨by rw [hEqFull, hSt2Sg, hSt1Sg], fun l r hr5 hrReg => ?_, fun l => ?_⟩
  · rw [hEqFull, hSt2Other l r hrReg, hSt1Vg l r hr5]
  · rw [hEqFull]
    simp only [st2, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same]
    have hRegEq : st1.vgprs l reg = st.vgprs l reg := hSt1Vg l reg hNe5
    have hV5 : bvEvalValuSrc st1 l (.reg (GRegSpan.v 5 1)) =
        st.vgprs ⟨dsSwizzleBitMode mask l.val, dsSwizzleBitMode_lt32 mask l⟩ reg := by
      simp [bvEvalValuSrc, bvReadSpanDword, GRegSpan.v, GRegSpan.kind, GRegSpan.base, Nat.add_zero, hSt1_5 l]
    have hVr : bvEvalValuSrc st1 l (.reg (GRegSpan.v reg 1)) = st.vgprs l reg := by
      simp [bvEvalValuSrc, bvReadSpanDword, GRegSpan.v, GRegSpan.kind, GRegSpan.base, Nat.add_zero, hRegEq]
    simp only [rowReduce16Step, dsSwizzleBitMode_lt32 mask l, ↓reduceDIte]
    rcases hOp with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [bvEvalValuOp, hV5, hVr]

lemma emitTileRowReduce16Aux_execRO (dstBase : Nat) (hBase8 : 8 ≤ dstBase)
    (op : GValuOp) (flopsPerElem : Nat)
    (hOp : op = .add ∨ op = .mulLo ∨ op = .xor ∨ op = .fadd ∨ op = .fsub ∨ op = .fmul ∨ op = .fmax) :
    ∀ (n ele : Nat) (st : BvWaveState 32),
      let stF := execStraightRO (emitTileRowReduce16Aux dstBase op flopsPerElem ele n) st
      stF.sgprs = st.sgprs ∧
      (∀ l r, r ≠ 5 → (∀ k < n, r ≠ dstBase + (ele + k)) → stF.vgprs l r = st.vgprs l r) ∧
      (∀ l k, k < n → stF.vgprs l (dstBase + (ele + k)) =
        rowReduce16Op op (fun l' => st.vgprs l' (dstBase + (ele + k))) l)
  | 0, _, st => ⟨rfl, fun _ _ _ _ => rfl, fun _ _ hk => absurd hk (Nat.not_lt_zero _)⟩
  | n + 1, ele, st => by
      let reg := dstBase + ele
      have hReg8 : 8 ≤ reg := by omega
      have hNe5 : reg ≠ 5 := by omega
      let sM := fun m => GStmt.seq (.dsSwizzle (GRegSpan.v 5 1) reg m)
        (.valuOp (GRegSpan.v reg 1) op [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v reg 1)] flopsPerElem)
      have h1 := rowReduce16Step_execRO reg hReg8 op 0x041F flopsPerElem hOp st
      set st1 := execStraightRO (sM 0x041F) st
      have h2 := rowReduce16Step_execRO reg hReg8 op 0x081F flopsPerElem hOp st1
      set st2 := execStraightRO (sM 0x081F) st1
      have h3 := rowReduce16Step_execRO reg hReg8 op 0x101F flopsPerElem hOp st2
      set st3 := execStraightRO (sM 0x101F) st2
      have h4 := rowReduce16Step_execRO reg hReg8 op 0x201F flopsPerElem hOp st3
      set st4 := execStraightRO (sM 0x201F) st3
      have hIh := emitTileRowReduce16Aux_execRO dstBase hBase8 op flopsPerElem hOp n (ele + 1) st4
      dsimp only [emitTileRowReduce16Aux]
      simp only [execStraightRO_seq]
      change let stF := execStraightRO (emitTileRowReduce16Aux dstBase op flopsPerElem (ele + 1) n) st4
        stF.sgprs = st.sgprs ∧
        (∀ l r, r ≠ 5 → (∀ k < n + 1, r ≠ dstBase + (ele + k)) → stF.vgprs l r = st.vgprs l r) ∧
        (∀ l k, k < n + 1 → stF.vgprs l (dstBase + (ele + k)) =
          rowReduce16Op op (fun l' => st.vgprs l' (dstBase + (ele + k))) l)
      refine ⟨by rw [hIh.1, h4.1, h3.1, h2.1, h1.1], fun l r hr5 hr => ?_, fun l k hk => ?_⟩
      · have hr0 : r ≠ reg := hr 0 (Nat.zero_lt_succ _)
        have hrTail : ∀ k < n, r ≠ dstBase + (ele + 1 + k) := fun k hk => by
          have := hr (k + 1) (Nat.succ_lt_succ hk); omega
        rw [hIh.2.1 l r hr5 hrTail, h4.2.1 l r hr5 hr0, h3.2.1 l r hr5 hr0,
          h2.2.1 l r hr5 hr0, h1.2.1 l r hr5 hr0]
      · cases k with
        | zero =>
            simp only [Nat.add_zero]
            have hZero := hIh.2.1 l reg hNe5 (fun k' _ => by dsimp only [reg]; omega)
            dsimp only [reg] at hZero
            rw [hZero, h4.2.2 l]
            simp only [rowReduce16Op]
            have h3Eq : (fun l' => st3.vgprs l' reg) = rowReduce16Step op 0x101F (fun l' => st2.vgprs l' reg) :=
              funext fun l' => h3.2.2 l'
            have h2Eq : (fun l' => st2.vgprs l' reg) = rowReduce16Step op 0x081F (fun l' => st1.vgprs l' reg) :=
              funext fun l' => h2.2.2 l'
            have h1Eq : (fun l' => st1.vgprs l' reg) = rowReduce16Step op 0x041F (fun l' => st.vgprs l' reg) :=
              funext fun l' => h1.2.2 l'
            dsimp only [reg] at h3Eq h2Eq h1Eq ⊢
            rw [h3Eq, h2Eq, h1Eq]
        | succ k' =>
            have hk' : k' < n := Nat.lt_of_succ_lt_succ hk
            have hkEq : dstBase + (ele + 1 + k') = dstBase + (ele + (k' + 1)) := by omega
            have hNotEle : dstBase + (ele + 1 + k') ≠ reg := by omega
            have hNot5 : dstBase + (ele + 1 + k') ≠ 5 := by omega
            have hPres : (fun l' => st4.vgprs l' (dstBase + (ele + 1 + k'))) =
                fun l' => st.vgprs l' (dstBase + (ele + 1 + k')) := funext fun l' => by
              rw [h4.2.1 l' _ hNot5 hNotEle, h3.2.1 l' _ hNot5 hNotEle,
                h2.2.1 l' _ hNot5 hNotEle, h1.2.1 l' _ hNot5 hNotEle]
            have hkStep := hIh.2.2 l k' hk'
            rw [hPres, hkEq] at hkStep
            exact hkStep

lemma emitTileRowReduce16_execRO (dst : TileReg) (op : HMapOp) (flopsPerElem : Nat)
    (hBin : op.isBinaryWgMat = true) (st : BvWaveState 32) :
    let stF := execStraightRO (emitTileRowReduce16 "gfx1100" dst op flopsPerElem) st
    stF.sgprs = st.sgprs ∧
    (∀ l, stF.vgprs l 0 = st.vgprs l 0) ∧
    (∀ l r, 8 ≤ r → (∀ d < dst.dwords, r ≠ tileRegBase dst + d) → stF.vgprs l r = st.vgprs l r) ∧
    (∀ l d, d < dst.dwords → stF.vgprs l (tileRegBase dst + d) =
      rowReduce16Op (lowerMapOp op) (fun l' => st.vgprs l' (tileRegBase dst + d)) l) := by
  have hOp : lowerMapOp op = .add ∨ lowerMapOp op = .mulLo ∨ lowerMapOp op = .xor ∨
      lowerMapOp op = .fadd ∨ lowerMapOp op = .fsub ∨ lowerMapOp op = .fmul ∨ lowerMapOp op = .fmax := by
    cases op <;> simp [HMapOp.isBinaryWgMat, lowerMapOp] at hBin ⊢
  have hBase8 := tileRegBase_ge8 dst
  have hAux := emitTileRowReduce16Aux_execRO (tileRegBase dst) hBase8 (lowerMapOp op) flopsPerElem hOp dst.dwords 0 st
  dsimp only
  unfold emitTileRowReduce16
  rw [tileRegBase_eq_phys]
  refine ⟨hAux.1, fun l => hAux.2.1 l 0 (by decide) (fun _ _ => by omega),
    fun l r hr hdr => hAux.2.1 l r (by omega) (fun k hk => by simpa only [Nat.zero_add] using hdr k hk),
    fun l d hd => by simpa only [Nat.zero_add] using hAux.2.2 l d hd⟩

omit [OpLean.Lang.HwFp] in
lemma emitTilePackBf16Setup_straightRO (spec : SmemTileSpec) :
    let shadowOff := (512 * spec.waveSlices + 64) % 65536
    let selSetup : GStmt :=
      .seq (.letScalar 38 (.movk 0x0706) 0 0)
      (.seq (.letScalar 38 (.shl 16) 38 0)
      (.seq (.letScalar 39 (.movk 0x0302) 0 0)
            (.letScalar 38 .add 38 39)))
    let addrSetup : GStmt :=
      .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 4, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm 3, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 5, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 1, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 3, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 2, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 9, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.letScalar 39 (.movk shadowOff) 0 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .mulLo [.reg (GRegSpan.s 39 1), .reg (GRegSpan.v 6 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0)))))))))))))))
    IsStraightRO (.seq selSetup addrSetup) = true := rfl

lemma emitTilePackBf16Setup_sel_execRO (st₀ : BvWaveState 32) :
    let selSetup : GStmt :=
      .seq (.letScalar 38 (.movk 0x0706) 0 0)
      (.seq (.letScalar 38 (.shl 16) 38 0)
      (.seq (.letScalar 39 (.movk 0x0302) 0 0)
            (.letScalar 38 .add 38 39)))
    let st1 := execStraightRO selSetup st₀
    st1.vgprs = st₀.vgprs ∧ st1.sgprs 38 = 0x07060302#32 ∧
      (∀ s, s ≤ 35 ∨ 40 ≤ s → st1.sgprs s = st₀.sgprs s) := by
  dsimp only
  simp only [execStraightRO_seq, execStraightRO_letScalar_movk, execStraightRO_letScalar_shl,
    execStraightRO_letScalar_add]
  dsimp only [execBvInstr]
  refine ⟨rfl, ?_, fun s hs => by
    simp only [bvSetIdx_of_ne _ _ (by omega : s ≠ 38), bvSetIdx_of_ne _ _ (by omega : s ≠ 39)]⟩
  simp only [bvSetIdx_same, bvSetIdx_of_ne _ _ (by decide : (38 : Nat) ≠ 39)]
  decide

lemma emitTilePackBf16Setup_addr1_execRO (NW w : Nat) (hNw : w < NW) (hNwLe : NW ≤ 16)
    (st₁ : BvWaveState 32)
    (hV0 : ∀ l : Fin 32, st₁.vgprs l 0 = BitVec.ofNat 32 (w * 32 + l.val)) :
    let addr1 : GStmt :=
      .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 4, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm 3, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 5, .reg (GRegSpan.v 6 1)] 0))))))
    let st₂ := execStraightRO addr1 st₁
    st₂.sgprs = st₁.sgprs ∧
    (∀ l : Fin 32, st₂.vgprs l 0 = st₁.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st₂.vgprs l r = st₁.vgprs l r) ∧
    (∀ l : Fin 32, st₂.vgprs l 7 = BitVec.ofNat 32 l.val) ∧
    (∀ l : Fin 32, st₂.vgprs l 4 = BitVec.ofNat 32 (32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16))) := by
  dsimp only
  simp only [execStraightRO_seq, execStraightRO_valuOp]
  dsimp only [execBvInstr]
  simp only [bvWriteSpanDwords_vgpr1]
  refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
  · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 7)]
  · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 7)]
  · simp only [bvSetLaneReg_same,
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
      bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hV0 l]
    simpa using (bv32_lane_w_split (w := w) (by omega) l.isLt).2
  · simp only [bvSetLaneReg_same,
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 7),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 6),
      bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hV0 l, (bv32_lane_w_split (w := w) (by omega) l.isLt).2]
    exact (by decide : ∀ x : Fin 32,
      ((BitVec.ofNat 32 x.val >>> ((BitVec.ofNat 32 4).toNat &&& 31)) <<<
          ((BitVec.ofNat 32 5).toNat &&& 31)) +
        (((BitVec.ofNat 32 x.val >>> ((BitVec.ofNat 32 4).toNat &&& 31)) ^^^
          (BitVec.ofNat 32 1 &&& (BitVec.ofNat 32 x.val >>> ((BitVec.ofNat 32 3).toNat &&& 31)))) <<<
          ((BitVec.ofNat 32 4).toNat &&& 31)) =
      BitVec.ofNat 32 (32 * (x.val / 16) + (((x.val / 8) % 2 ^^^ x.val / 16) * 16))) l

lemma emitTilePackBf16Setup_addr2a_execRO (NW w : Nat) (hNw : w < NW) (hNwLe : NW ≤ 16)
    (st₂ : BvWaveState 32)
    (hV0 : ∀ l : Fin 32, st₂.vgprs l 0 = BitVec.ofNat 32 (w * 32 + l.val))
    (hV7 : ∀ l : Fin 32, st₂.vgprs l 7 = BitVec.ofNat 32 l.val)
    (hV4 : ∀ l : Fin 32, st₂.vgprs l 4 = BitVec.ofNat 32 (32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16))) :
    let addr2a : GStmt :=
      .seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 1, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 3, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 2, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 9, .reg (GRegSpan.v 4 1)] 0))))
    let st₃ := execStraightRO addr2a st₂
    st₃.sgprs = st₂.sgprs ∧
    (∀ l : Fin 32, st₃.vgprs l 0 = st₂.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st₃.vgprs l r = st₂.vgprs l r) ∧
    (∀ l : Fin 32, st₃.vgprs l 7 = BitVec.ofNat 32 l.val) ∧
    (∀ l : Fin 32, st₃.vgprs l 4 =
      BitVec.ofNat 32 (32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16) + 4 * ((l.val / 2) % 4) + 512 * w)) := by
  dsimp only
  simp only [execStraightRO_seq, execStraightRO_valuOp]
  dsimp only [execBvInstr]
  simp only [bvWriteSpanDwords_vgpr1]
  refine ⟨trivial, fun l => ?_, fun l r hr => ?_, fun l => ?_, fun l => ?_⟩
  · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5)]
  · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 5)]
  · simp only [bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5), hV7 l]
  · simp only [bvSetLaneReg_same,
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (5 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 5),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 5),
      bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.base, GRegSpan.kind, Nat.add_zero]
    rw [hV0 l, hV7 l, hV4 l, (bv32_lane_w_split (w := w) (by omega) l.isLt).1]
    have hWsh : (BitVec.ofNat 32 w <<< ((BitVec.ofNat 32 9).toNat &&& 31)) = BitVec.ofNat 32 (512 * w) :=
      (by decide : ∀ x : Fin 17, (BitVec.ofNat 32 x.val <<< ((BitVec.ofNat 32 9).toNat &&& 31)) = BitVec.ofNat 32 (512 * x.val)) ⟨w, by omega⟩
    have hD4 : ((BitVec.ofNat 32 3 &&& (BitVec.ofNat 32 l.val >>> ((BitVec.ofNat 32 1).toNat &&& 31))) <<<
        ((BitVec.ofNat 32 2).toNat &&& 31)) = BitVec.ofNat 32 (4 * ((l.val / 2) % 4)) :=
      (by decide : ∀ x : Fin 32,
        ((BitVec.ofNat 32 3 &&& (BitVec.ofNat 32 x.val >>> ((BitVec.ofNat 32 1).toNat &&& 31))) <<<
          ((BitVec.ofNat 32 2).toNat &&& 31)) = BitVec.ofNat 32 (4 * ((x.val / 2) % 4))) l
    rw [hWsh, hD4, ← BitVec.ofNat_add, ← BitVec.ofNat_add]
    congr 1; ring

lemma emitTilePackBf16Setup_addr2b_execRO (NW w shadowOff : Nat)
    (hShadow : shadowOff = 512 * NW + 64) (hNW : NW ≤ 16)
    (st₃ : BvWaveState 32)
    (hV7 : ∀ l : Fin 32, st₃.vgprs l 7 = BitVec.ofNat 32 l.val)
    (hV4 : ∀ l : Fin 32, st₃.vgprs l 4 =
      BitVec.ofNat 32 (32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16) + 4 * ((l.val / 2) % 4) + 512 * w)) :
    let addr2b : GStmt :=
      .seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.letScalar 39 (.movk shadowOff) 0 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .mulLo [.reg (GRegSpan.s 39 1), .reg (GRegSpan.v 6 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0)))
    let st₄ := execStraightRO addr2b st₃
    (∀ s, s ≠ 39 → st₄.sgprs s = st₃.sgprs s) ∧
    (∀ l : Fin 32, st₄.vgprs l 0 = st₃.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st₄.vgprs l r = st₃.vgprs l r) ∧
    (∀ l : Fin 32, st₄.vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w l)) := by
  dsimp only
  simp only [execStraightRO_seq, execStraightRO_valuOp, execStraightRO_letScalar_movk]
  dsimp only [execBvInstr]
  simp only [bvWriteSpanDwords_vgpr1]
  refine ⟨fun s hs => by simp [bvSetIdx_of_ne _ _ hs], fun l => ?_, fun l r hr => ?_, fun l => ?_⟩
  · simp only [bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 6)]
  · simp only [bvSetLaneReg_of_ne _ _ (by omega : r ≠ 4),
      bvSetLaneReg_of_ne _ _ (by omega : r ≠ 6)]
  · simp only [bvSetLaneReg_same, bvSetIdx_same, hShadow,
      bvSetLaneReg_of_ne _ _ (by decide : (4 : Nat) ≠ 6),
      bvSetLaneReg_of_ne _ _ (by decide : (6 : Nat) ≠ 4),
      bvSetLaneReg_of_ne _ _ (by decide : (7 : Nat) ≠ 4),
      bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, GRegSpan.base,
      GRegSpan.kind, Nat.add_zero]
    rw [hV7 l, hV4 l, bv_signExtend_ofNat16_lt (512 * NW + 64) (by omega)]
    have hOdd : (BitVec.ofNat 32 1 &&& BitVec.ofNat 32 l.val) = BitVec.ofNat 32 (l.val % 2) :=
      (by decide : ∀ x : Fin 32, (BitVec.ofNat 32 1 &&& BitVec.ofNat 32 x.val) = BitVec.ofNat 32 (x.val % 2)) l
    rw [hOdd, ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
    congr 1; simp only [packBf16LaneOff]; ring

lemma execStraightRO_split7_5_4 (i1 i2 i3 i4 i5 i6 i7 j1 j2 j3 j4 j5 k1 k2 k3 k4 : GStmt)
    (st : BvWaveState 32) :
    execStraightRO
      (.seq i1 (.seq i2 (.seq i3 (.seq i4 (.seq i5 (.seq i6 (.seq i7
        (.seq j1 (.seq j2 (.seq j3 (.seq j4 (.seq j5
          (.seq k1 (.seq k2 (.seq k3 k4))))))))))))))) st =
    execStraightRO (.seq k1 (.seq k2 (.seq k3 k4)))
      (execStraightRO (.seq j1 (.seq j2 (.seq j3 (.seq j4 j5))))
        (execStraightRO (.seq i1 (.seq i2 (.seq i3 (.seq i4 (.seq i5 (.seq i6 i7)))))) st)) := by
  simp only [execStraightRO_seq]

lemma emitTilePackBf16Setup_execRO (NW : Nat) (spec : SmemTileSpec)
    (hNwLe : NW ≤ 16) (hWs : spec.waveSlices = NW) (w : Fin NW) (st₀ : BvWaveState 32)
    (hV0 : ∀ l : Fin 32, st₀.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) :
    let shadowOff := (512 * spec.waveSlices + 64) % 65536
    let selSetup : GStmt :=
      .seq (.letScalar 38 (.movk 0x0706) 0 0)
      (.seq (.letScalar 38 (.shl 16) 38 0)
      (.seq (.letScalar 39 (.movk 0x0302) 0 0)
            (.letScalar 38 .add 38 39)))
    let addrSetup : GStmt :=
      .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 4, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm 3, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 5, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 1, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 3, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 2, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 9, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.letScalar 39 (.movk shadowOff) 0 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .mulLo [.reg (GRegSpan.s 39 1), .reg (GRegSpan.v 6 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0)))))))))))))))
    let stF := execStraightRO (.seq selSetup addrSetup) st₀
    (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = st₀.sgprs s) ∧
    stF.sgprs 38 = 0x07060302#32 ∧
    (∀ l : Fin 32, stF.vgprs l 0 = st₀.vgprs l 0) ∧
    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st₀.vgprs l r) ∧
    (∀ l : Fin 32, stF.vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l)) := by
  dsimp only
  have hShMod : (512 * spec.waveSlices + 64) % 65536 = 512 * NW + 64 := by
    rw [hWs, Nat.mod_eq_of_lt (by omega)]
  rw [execStraightRO_seq, execStraightRO_split7_5_4]
  have hSel := emitTilePackBf16Setup_sel_execRO st₀
  dsimp only at hSel
  generalize
    execStraightRO
      (.seq (.letScalar 38 (.movk 0x0706) 0 0)
      (.seq (.letScalar 38 (.shl 16) 38 0)
      (.seq (.letScalar 39 (.movk 0x0302) 0 0)
            (.letScalar 38 .add 38 39)))) st₀ = s1 at hSel ⊢
  have hA1 := emitTilePackBf16Setup_addr1_execRO NW w.val w.isLt hNwLe s1
    (fun l => by rw [hSel.1]; exact hV0 l)
  dsimp only at hA1
  generalize
    execStraightRO
      (.seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 4, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm 3, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 5, .reg (GRegSpan.v 6 1)] 0))))))) s1 = s2 at hA1 ⊢
  have hA2a := emitTilePackBf16Setup_addr2a_execRO NW w.val w.isLt hNwLe s2
    (fun l => by rw [hA1.2.1 l, hSel.1]; exact hV0 l) hA1.2.2.2.1 hA1.2.2.2.2
  dsimp only at hA2a
  generalize
    execStraightRO
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 1, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 3, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 2, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 9, .reg (GRegSpan.v 4 1)] 0))))) s2 = s3 at hA2a ⊢
  have hA2b := emitTilePackBf16Setup_addr2b_execRO NW w.val ((512 * spec.waveSlices + 64) % 65536) hShMod hNwLe s3
    hA2a.2.2.2.1 hA2a.2.2.2.2
  dsimp only at hA2b
  refine ⟨fun s hs => by rw [hA2b.1 s (by omega), hA2a.1, hA1.1, hSel.2.2 s hs],
    by rw [hA2b.1 38 (by decide), hA2a.1, hA1.1, hSel.2.1],
    fun l => by rw [hA2b.2.1 l, hA2a.2.1 l, hA1.2.1 l, hSel.1],
    fun l r hr => by rw [hA2b.2.2.1 l r hr, hA2a.2.2.1 l r hr, hA1.2.2.1 l r hr, hSel.1],
    hA2b.2.2.2⟩

lemma emitTilePackBf16ElemsAux_wg_loop_wp {NW : Nat} (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hNwLe : NW ≤ 16) (srcBase stageOff : Nat) (sw : GSwizzle) (rep : Nat)
    (hSrcBase : 8 ≤ srcBase) :
    ∀ (n ele : Nat) (_ : ele + n ≤ 8) (hst : HWgMatrixState NW) (bv₀ : BvWorkgroupState NW 32)
      (srcVals : Fin NW → Fin 32 → Nat → BitVec 32),
      HWgMatrixMatchesBv hk NW ptrs u32s hst bv₀ false →
      (∀ w : Fin NW, (bv₀.waves w).sgprs 38 = 0x07060302#32) →
      (∀ w : Fin NW, ∀ l : Fin 32, (bv₀.waves w).vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l)) →
      (∀ w : Fin NW, ∀ l : Fin 32, ∀ e : Nat, ele ≤ e → e < ele + n →
        (bv₀.waves w).vgprs l (srcBase + e) = srcVals w l e) →
      BvWgGStmtWP (emitTilePackBf16ElemsAux srcBase stageOff sw rep ele n) bv₀
        (fun bvF =>
          HWgMatrixMatchesBv hk NW ptrs u32s
            { hst with
              lds := (List.range n).foldl (fun cur k =>
                (List.finRange NW).foldl
                  (fun curW w => packBf16WaveEleLds NW curW stageOff (ele + k) w.val (fun l => srcVals w l (ele + k)))
                  cur) hst.lds } bvF false)
  | 0, _, _, hst, bv₀, _, hMatch, _, _, _ => by
      simpa [emitTilePackBf16ElemsAux] using BvWgGStmtWP.skip bv₀ hMatch
  | n + 1, ele, hSum, hst, bv₀, srcVals, hMatch, hs38, hv4, hSrc => by
      have heleLt : ele < 8 := by omega
      let sSwz : GStmt := .dsSwizzle (GRegSpan.v 5 1) (srcBase + ele) 0x041F
      let sPerm : GStmt := .valuOp (GRegSpan.v 6 1) .perm
        [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)] 0
      let roStep : GStmt := .seq sSwz sPerm
      have hSwzRO : IsStraightRO sSwz = true := rfl
      have hPermRO : IsStraightRO sPerm = true := rfl
      have hRoW : ∀ w : Fin NW,
          (execStraightRO roStep (waveView bv₀ w)).sgprs = (bv₀.waves w).sgprs ∧
          (∀ l r, r ≠ 5 → r ≠ 6 → (execStraightRO roStep (waveView bv₀ w)).vgprs l r = (bv₀.waves w).vgprs l r) ∧
          (∀ l : Fin 32, (execStraightRO roStep (waveView bv₀ w)).vgprs l 6 =
            vPermB32 (srcVals w ⟨dsSwizzleBitMode 0x041F l.val, dsSwizzleBitMode_lt32 0x041F l⟩ ele)
              (srcVals w l ele) 0x07060302#32) := by
        intro w
        let st1 := execBvInstr (.dsSwizzle (GRegSpan.v 5 1) (srcBase + ele) 0x041F) (waveView bv₀ w)
        have hSt1_5 : ∀ l : Fin 32, st1.vgprs l 5 =
            srcVals w ⟨dsSwizzleBitMode 0x041F l.val, dsSwizzleBitMode_lt32 0x041F l⟩ ele := fun l => by
          simp only [st1, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same, Nat.zero_lt_succ, ↓reduceDIte,
            Nat.mod_eq_of_lt (dsSwizzleBitMode_lt32 0x041F l), waveView]
          exact hSrc w _ ele (le_refl _) (by omega)
        have hSt1_other : ∀ l r, r ≠ 5 → st1.vgprs l r = (bv₀.waves w).vgprs l r := fun l r hr => by
          simp [st1, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ hr, waveView]
        let st2 := execStraightRO (.valuOp (GRegSpan.v 6 1) .perm
          [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)] 0) st1
        have hPermSg : st2.sgprs = st1.sgprs := by
          simp only [st2, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1]
        have hPermOther : ∀ l r, r ≠ 6 → st2.vgprs l r = st1.vgprs l r := fun l r hr => by
          simp only [st2, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ hr]
        have hExecEq : execStraightRO roStep (waveView bv₀ w) = st2 := by
          simp [roStep, sSwz, sPerm, execStraightRO_seq, execStraightRO_dsSwizzle, st1, st2]
        rw [hExecEq]
        refine ⟨hPermSg, fun l r hr5 hr6 => by rw [hPermOther l r hr6, hSt1_other l r hr5], fun l => ?_⟩
        simp only [st2, execStraightRO_valuOp, execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same]
        simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
          List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, GRegSpan.base,
          GRegSpan.kind, Nat.add_zero, hSt1_5 l, hSt1_other l _ (by omega : srcBase + ele ≠ 5),
          hSrc w l ele (le_refl _) (by omega), show st1.sgprs 38 = (bv₀.waves w).sgprs 38 from rfl, hs38 w]
      let OwnedLds : Fin NW → Nat → Prop := fun w a =>
        ∃ l : Fin 32, a = stageOff + 64 * ele + packBf16LaneOff NW w.val l
      let ldsOut : Fin NW → Nat → BitVec 32 := fun w =>
        packBf16WaveEleLds NW hst.lds stageOff ele w.val (fun l => srcVals w l ele)
      have hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a := by
        rintro w₁ w₂ a hne ⟨l₁, rfl⟩ ⟨l₂, heq⟩
        exact hne (packBf16LaneOff_inj heleLt heleLt (by omega : 64 * ele + packBf16LaneOff NW w₁.val l₁ =
          64 * ele + packBf16LaneOff NW w₂.val l₂)).1
      have hAddrOffLt : ∀ (w : Fin NW) (l : Fin 32), packBf16LaneOff NW w.val l < 2 ^ 32 := fun w l => by
        have hb := packBf16BaseOff_lt64 l; have hw := w.isLt
        rcases Nat.mod_two_eq_zero_or_one l.val with hp | hp <;>
          simp only [packBf16LaneOff, hp] <;> omega
      have hStepWP : BvWgGStmtWP
          (GStmt.seq sSwz (.seq sPerm (.ldsWrite 4 (GRegSpan.v 6 1) (stageOff + 64 * ele) .b32 sw rep))) bv₀
          (fun bv2 =>
            HWgMatrixMatchesBv hk NW ptrs u32s
              { hst with
                lds := (List.finRange NW).foldl
                  (fun curW w => packBf16WaveEleLds NW curW stageOff ele w.val (fun l => srcVals w l ele))
                  hst.lds } bv2 false ∧
            (∀ w : Fin NW, (bv2.waves w).sgprs 38 = 0x07060302#32) ∧
            (∀ w : Fin NW, ∀ l : Fin 32, (bv2.waves w).vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l)) ∧
            (∀ w : Fin NW, ∀ l : Fin 32, ∀ e : Nat, ele + 1 ≤ e → e < ele + 1 + n →
              (bv2.waves w).vgprs l (srcBase + e) = srcVals w l e)) := by
        refine bvWgGStmtWP_seq_ro2 sSwz sPerm _ hSwzRO hPermRO bv₀ ?_
        intro bv1 hWv1 hHbm1 hLds1 _
        refine .ldsWriteAtomic bv1 OwnedLds bv1.waves ldsOut rfl rfl hDisj ?_ ?_
        · intro w ldsCur hAgree
          refine .atomic { waveView bv1 w with lds := ldsCur } rfl rfl ?_
          dsimp only [execBvInstr, packBf16WaveEleLds]
          have hBv1VgEq : ∀ w : Fin NW, (bv1.waves w).vgprs = (execStraightRO roStep (waveView bv₀ w)).vgprs := fun w =>
            (hWv1 w).2
          have hAddrL : ∀ l : Fin 32,
              ((waveView bv1 w).vgprs l 4).toNat + (stageOff + 64 * ele) =
                stageOff + 64 * ele + packBf16LaneOff NW w.val l := fun l => by
            change ((bv1.waves w).vgprs l 4).toNat + (stageOff + 64 * ele) = _
            rw [hBv1VgEq w, (hRoW w).2.1 l 4 (by decide) (by decide), hv4 w l, BitVec.toNat_ofNat,
              Nat.mod_eq_of_lt (hAddrOffLt w l), Nat.add_comm]
          have hValL : ∀ l : Fin 32,
              bvReadSpanDword { waveView bv1 w with lds := ldsCur } (GRegSpan.v 6 1) l 0 =
                vPermB32 (srcVals w ⟨dsSwizzleBitMode 0x041F l.val, dsSwizzleBitMode_lt32 0x041F l⟩ ele)
                  (srcVals w l ele) 0x07060302#32 := fun l => by
            dsimp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero, waveView]
            rw [hBv1VgEq w]; exact (hRoW w).2.2 l
          refine ⟨rfl, fun a hna => ?_, rfl, fun a ⟨l0, ha⟩ => ?_⟩
          · simp only [bvWriteLanesNatWidth_b32, bvWriteLanesNat, hAddrL]
            have hnone : (List.finRange 32).find? (fun l =>
                stageOff + 64 * ele + packBf16LaneOff NW w.val l == a) = none := by
              rw [List.find?_eq_none]; intro l _ heq; simp only [beq_iff_eq] at heq; exact hna ⟨l, heq.symm⟩
            rw [hnone]
          · have hIn1 : ∀ b0 : Nat → BitVec 32,
                bvWriteLanesNatWidth .b32 b0
                  (fun l => stageOff + 64 * ele + packBf16LaneOff NW w.val l)
                  (fun l _ => vPermB32 (srcVals w ⟨dsSwizzleBitMode 0x041F l.val, dsSwizzleBitMode_lt32 0x041F l⟩ ele)
                    (srcVals w l ele) 0x07060302#32) a =
                  vPermB32 (srcVals w ⟨dsSwizzleBitMode 0x041F l0.val, dsSwizzleBitMode_lt32 0x041F l0⟩ ele)
                    (srcVals w l0 ele) 0x07060302#32 := by
              intro b0
              simp only [bvWriteLanesNatWidth_b32, bvWriteLanesNat]
              cases hfind : (List.finRange 32).find? (fun l =>
                  stageOff + 64 * ele + packBf16LaneOff NW w.val l == a) with
              | none =>
                  exfalso; have hfl := (List.find?_eq_none.mp hfind) l0 (List.mem_finRange l0); simp [ha] at hfl
              | some lFound =>
                  have hPred : stageOff + 64 * ele + packBf16LaneOff NW w.val lFound = a := by
                    simpa using List.find?_some hfind
                  have hLeq := (packBf16LaneOff_inj heleLt heleLt (by omega :
                    64 * ele + packBf16LaneOff NW w.val lFound = 64 * ele + packBf16LaneOff NW w.val l0)).2.2
                  subst hLeq; rfl
            simp only [bvWriteLanesNatWidth_b32, hAddrL, hValL]
            simpa [ldsOut, packBf16WaveEleLds] using (hIn1 ldsCur).trans (hIn1 hst.lds).symm
        · intro outLds hIn hOut
          let merged := (List.finRange NW).foldl
            (fun curW w => packBf16WaveEleLds NW curW stageOff ele w.val (fun l => srcVals w l ele)) hst.lds
          have hMergedEq : outLds = merged := by
            funext a
            by_cases hOwn : ∃ w : Fin NW, OwnedLds w a
            · rcases hOwn with ⟨w, hw⟩
              rw [hIn w a hw]
              have hW : ∀ (ws : List (Fin NW)) (c0 : Nat → BitVec 32),
                  ws.Nodup → w ∈ ws →
                  ws.foldl (fun curW w' => packBf16WaveEleLds NW curW stageOff ele w'.val (fun l => srcVals w' l ele)) c0 a =
                    ldsOut w a := by
                intro ws c0 hnd hmem
                induction ws generalizing c0 with
                | nil => simp at hmem
                | cons x rest ih =>
                    have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
                    simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
                    rcases hmem with rfl | hr
                    · suffices hrest : ∀ (ys : List (Fin NW)) (c1 : Nat → BitVec 32),
                          w ∉ ys → ys.foldl (fun curW w' => packBf16WaveEleLds NW curW stageOff ele w'.val (fun l => srcVals w' l ele)) c1 a = c1 a by
                        rw [hrest rest _ hxns]
                        rcases hw with ⟨l0, ha⟩
                        have hIn1 : ∀ b0 : Nat → BitVec 32,
                            bvWriteLanesNatWidth .b32 b0
                              (fun l => stageOff + 64 * ele + packBf16LaneOff NW w.val l)
                              (fun l _ => vPermB32 (srcVals w ⟨dsSwizzleBitMode 0x041F l.val, dsSwizzleBitMode_lt32 0x041F l⟩ ele)
                                (srcVals w l ele) 0x07060302#32) a =
                              vPermB32 (srcVals w ⟨dsSwizzleBitMode 0x041F l0.val, dsSwizzleBitMode_lt32 0x041F l0⟩ ele)
                                (srcVals w l0 ele) 0x07060302#32 := by
                          intro b0
                          simp only [bvWriteLanesNatWidth_b32, bvWriteLanesNat]
                          cases hfind : (List.finRange 32).find? (fun l =>
                              stageOff + 64 * ele + packBf16LaneOff NW w.val l == a) with
                          | none =>
                              exfalso; have hfl := (List.find?_eq_none.mp hfind) l0 (List.mem_finRange l0); simp [ha] at hfl
                          | some lFound =>
                              have hPred : stageOff + 64 * ele + packBf16LaneOff NW w.val lFound = a := by
                                simpa using List.find?_some hfind
                              have hLeq := (packBf16LaneOff_inj heleLt heleLt (by omega :
                                64 * ele + packBf16LaneOff NW w.val lFound = 64 * ele + packBf16LaneOff NW w.val l0)).2.2
                              subst hLeq; rfl
                        simpa [ldsOut, packBf16WaveEleLds] using (hIn1 c0).trans (hIn1 hst.lds).symm
                      intro ys c1 hny
                      induction ys generalizing c1 with
                      | nil => rfl
                      | cons y yr ihy =>
                          simp only [List.foldl_cons]
                          rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy))]
                          have hne : y ≠ w := fun heq => hny (heq ▸ List.mem_cons_self)
                          have hnoty := hDisj w y a hne.symm hw
                          simp only [packBf16WaveEleLds, bvWriteLanesNatWidth_b32, bvWriteLanesNat]
                          have hnone : (List.finRange 32).find? (fun l =>
                              stageOff + 64 * ele + packBf16LaneOff NW y.val l == a) = none := by
                            rw [List.find?_eq_none]; intro l _ heq; simp only [beq_iff_eq] at heq; exact hnoty ⟨l, heq.symm⟩
                          rw [hnone]
                    · exact ih _ hnr hr
              simpa using (hW (List.finRange NW) hst.lds (List.nodup_finRange NW) (List.mem_finRange w)).symm
            · have hNo : ∀ w : Fin NW, ¬ OwnedLds w a := fun w hw => hOwn ⟨w, hw⟩
              rw [hOut a hNo]
              have hBv1Lds : bv1.lds = hst.lds := hLds1.trans hMatch.lds_eq
              rw [hBv1Lds]
              suffices hU : ∀ (ws : List (Fin NW)) (c0 : Nat → BitVec 32),
                  (∀ w ∈ ws, ¬ OwnedLds w a) →
                  ws.foldl (fun curW w' => packBf16WaveEleLds NW curW stageOff ele w'.val (fun l => srcVals w' l ele)) c0 a = c0 a by
                exact (hU (List.finRange NW) hst.lds (fun w _ => hNo w)).symm
              intro ws c0 hnw
              induction ws generalizing c0 with
              | nil => rfl
              | cons x rest ih =>
                  simp only [List.foldl_cons]
                  rw [ih _ (fun z hz => hnw z (List.mem_cons_of_mem x hz))]
                  simp only [packBf16WaveEleLds, bvWriteLanesNatWidth_b32, bvWriteLanesNat]
                  have hnone : (List.finRange 32).find? (fun l =>
                      stageOff + 64 * ele + packBf16LaneOff NW x.val l == a) = none := by
                    rw [List.find?_eq_none]; intro l _ heq; simp only [beq_iff_eq] at heq
                    exact hnw x List.mem_cons_self ⟨l, heq.symm⟩
                  rw [hnone]
          have hBv1Sg : ∀ w : Fin NW, (bv1.waves w).sgprs = (bv₀.waves w).sgprs := fun w =>
            (hWv1 w).1.trans (hRoW w).1
          have hBv1Vg : ∀ w : Fin NW, (bv1.waves w).vgprs = (execStraightRO roStep (waveView bv₀ w)).vgprs := fun w =>
            (hWv1 w).2
          refine ⟨?_, fun w => ?_, fun w l => ?_, fun w l e he1 he2 => ?_⟩
          · refine
              { hbm_eq := hHbm1.trans hMatch.hbm_eq
                lds_eq := hMergedEq
                wgX_eq := fun w => by rw [hBv1Sg w]; exact hMatch.wgX_eq w
                wgY_eq := fun w => by rw [hBv1Sg w]; exact hMatch.wgY_eq w
                ptrs_eq := fun w idx hidx => by rw [hBv1Sg w]; exact hMatch.ptrs_eq w idx hidx
                u32s_eq := fun w j hj => by rw [hBv1Sg w]; exact hMatch.u32s_eq w j hj
                loopIters_eq := fun w id hid => by rw [hBv1Sg w]; exact hMatch.loopIters_eq w id hid
                loopLims_eq := fun w id hid => by rw [hBv1Sg w]; exact hMatch.loopLims_eq w id hid
                lane_eq := fun w l => by
                  rw [hBv1Vg w, (hRoW w).2.1 l 0 (by decide) (by decide)]; exact hMatch.lane_eq w l
                vregs_eq := fun w l r hr => by
                  rw [hBv1Vg w, (hRoW w).2.1 l r (by omega) (by omega)]; exact hMatch.vregs_eq w l r hr
                ptrs_st := hMatch.ptrs_st
                u32s_st := hMatch.u32s_st }
          · rw [hBv1Sg w]; exact hs38 w
          · rw [hBv1Vg w, (hRoW w).2.1 l 4 (by decide) (by decide)]; exact hv4 w l
          · rw [hBv1Vg w, (hRoW w).2.1 l _ (by omega) (by omega)]; exact hSrc w l e (by omega) (by omega)
      dsimp only [emitTilePackBf16ElemsAux]
      refine .seq _ _ hStepWP ?_
      intro bv2 ⟨hm2, hs38_2, hv4_2, hSrc_2⟩
      have hIh := emitTilePackBf16ElemsAux_wg_loop_wp hk ptrs u32s hNwLe srcBase stageOff sw rep
        hSrcBase n (ele + 1) (by omega)
        { hst with
          lds := (List.finRange NW).foldl
            (fun curW w => packBf16WaveEleLds NW curW stageOff ele w.val (fun l => srcVals w l ele)) hst.lds }
        bv2 srcVals hm2 hs38_2 hv4_2 hSrc_2
      refine .mono hIh ?_
      intro bvF hMF
      have hRange : (List.range (n + 1)).map (fun t => ele + t) =
          ele :: (List.range n).map (fun t => ele + 1 + t) := by
        rw [List.range_succ_eq_map, List.map_cons, List.map_map, Nat.add_zero]
        congr 1; apply List.map_congr_left; intro t _; simp only [Function.comp_def]; omega
      let waveStep := fun cur e =>
        (List.finRange NW).foldl (fun curW w =>
          packBf16WaveEleLds NW curW stageOff e w.val (fun l => srcVals w l e)) cur
      have hEqLds :
          (List.range n).foldl (fun cur m => waveStep cur (ele + 1 + m)) (waveStep hst.lds ele) =
          (List.range (n + 1)).foldl (fun cur m => waveStep cur (ele + m)) hst.lds := by
        have hCong := congrArg (List.foldl waveStep hst.lds) hRange
        simpa [List.foldl_map, List.foldl_cons, waveStep] using hCong.symm
      dsimp only at hMF ⊢
      rw [hEqLds] at hMF
      exact hMF

omit [OpLean.Lang.HwFp] in
lemma hoistAddrsOk_preserve {hk : HKernel} {NW : Nat}
    {st st' : HWgMatrixState NW} {bv bv' : BvWorkgroupState NW 32}
    (hWgX : st'.wgX = st.wgX) (hWgY : st'.wgY = st.wgY) (hU32 : st'.u32s = st.u32s)
    (hVg : ∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 1 ≤ r → r ≤ 7 →
      (bv'.waves w).vgprs l r = (bv.waves w).vgprs l r)
    (hOk : HoistAddrsOk hk NW st bv) :
    HoistAddrsOk hk NW st' bv' := by
  unfold HoistAddrsOk at hOk ⊢
  cases hHo : hk.hoistMatrixAddrs with
  | none => exact trivial
  | some hs =>
      intro w l
      simp only [hHo] at hOk ⊢
      obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hOk w l
      rw [hU32, hWgY, hWgX,
        hVg w l 1 (by omega) (by omega), hVg w l 2 (by omega) (by omega),
        hVg w l 3 (by omega) (by omega), hVg w l 4 (by omega) (by omega),
        hVg w l 5 (by omega) (by omega), hVg w l 6 (by omega) (by omega),
        hVg w l 7 (by omega) (by omega)]
      exact ⟨h1, h2, h3, h4, h5, h6, h7⟩

omit [OpLean.Lang.HwFp] in
lemma setAllWavesScc_matchesBv {NW : Nat} {hk : HKernel} {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}
    {hst : HWgMatrixState NW} {bv : BvWorkgroupState NW 32} {hoistLive : Bool} (b : Bool)
    (hm : HWgMatrixMatchesBv hk NW ptrs u32s hst bv hoistLive) :
    HWgMatrixMatchesBv hk NW ptrs u32s hst (setAllWavesScc bv b) hoistLive :=
  ⟨hm.hbm_eq, hm.lds_eq, hm.wgX_eq, hm.wgY_eq, hm.ptrs_eq, hm.u32s_eq,
   hm.loopIters_eq, hm.loopLims_eq, hm.lane_eq, hm.vregs_eq, hm.ptrs_st, hm.u32s_st, hm.hoist_ok⟩

omit [OpLean.Lang.HwFp] in
lemma HWgMatrixMatchesBv.dropHoist {NW : Nat} {hk : HKernel} {ptrs : Nat → BitVec 64}
    {u32s : Nat → BitVec 32} {hst : HWgMatrixState NW} {bv : BvWorkgroupState NW 32} {b : Bool}
    (hm : HWgMatrixMatchesBv hk NW ptrs u32s hst bv b) :
    HWgMatrixMatchesBv hk NW ptrs u32s hst bv false :=
  ⟨hm.hbm_eq, hm.lds_eq, hm.wgX_eq, hm.wgY_eq, hm.ptrs_eq, hm.u32s_eq,
   hm.loopIters_eq, hm.loopLims_eq, hm.lane_eq, hm.vregs_eq, hm.ptrs_st, hm.u32s_st,
   fun h => False.elim (Bool.noConfusion h)⟩

lemma lowerHStmtRawAux_wgMatrix_refines_bvWgGStmtWP {NW : Nat} (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hwf : hk.wfForWgMatrixRefinement NW = true) :
    ∀ {s : HStmt} (allow hoistLive : Bool) {hst₀ : HWgMatrixState NW} {Q : HWgMatrixState NW → Prop},
      s.wfWgMatRef NW hk.tensors.length hk.u32Params.length hk.smemTiles allow = true →
      (match hk.hoistMatrixAddrs with
       | none => hoistLive = false
       | some hs => s.wfHoistSpec hs hk.smemTiles hoistLive = true) →
      HWgMatrixExecWP hk NW s hst₀ Q →
      ∀ (loopIters : List (Nat × Nat)) (bv₀ : BvWorkgroupState NW 32),
        HWgMatrixMatchesBv hk NW ptrs u32s hst₀ bv₀ hoistLive →
        BvWgGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles loopIters s hk.hoistMatrixAddrs)
          bv₀ (fun bvF => ∃ hstF, HWgMatrixMatchesBv hk NW ptrs u32s hstF bvF (hoistLive && !s.hasStoreMatrixTile) ∧ (allow = false → hstF.loopLims = hst₀.loopLims) ∧ Q hstF) := by
  intro s allow hoistLive hst₀ Q hsWf hHoistWf hExec
  have hwf' := hwf
  simp only [HKernel.wfForWgMatrixRefinement, Bool.and_eq_true, Bool.not_eq_true',
    beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hArch, hNw1⟩, hNwLe⟩, hNwPow⟩, _⟩, _⟩, hPtrLen⟩, hU32Len⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hHoistOk⟩
  induction hExec generalizing allow hoistLive with
  | skip st hq =>
      intro _ bv₀ hMatch
      exact .skip bv₀ ⟨st, by simpa [HStmt.hasStoreMatrixTile] using hMatch, fun _ => rfl, hq⟩
  | syncThreads st hq =>
      intro _ bv₀ hMatch
      exact .barrier bv₀ ⟨st, by simpa [HStmt.hasStoreMatrixTile] using hMatch, fun _ => rfl, hq⟩
  | mono _ hPQ ih =>
      intro loopIters bv₀ hMatch
      refine .mono (ih allow hoistLive hsWf hHoistWf loopIters bv₀ hMatch) ?_
      intro bvF ⟨hstF, hmF, hlF, hpF⟩
      exact ⟨hstF, hmF, hlF, hPQ hstF hpF⟩
  | @seq s₁ s₂ _ _ _ _ _ ih1 ih2 =>
      intro loopIters bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true] at hsWf
      have hHo1 : match hk.hoistMatrixAddrs with
          | none => hoistLive = false
          | some hs => s₁.wfHoistSpec hs hk.smemTiles hoistLive = true := by
        cases hHo : hk.hoistMatrixAddrs with
        | none => rw [hHo] at hHoistWf; exact hHoistWf
        | some hs =>
            rw [hHo] at hHoistWf
            simp only [HStmt.wfHoistSpec, Bool.and_eq_true] at hHoistWf
            exact hHoistWf.1
      have hHo2 : match hk.hoistMatrixAddrs with
          | none => (hoistLive && !s₁.hasStoreMatrixTile) = false
          | some hs => s₂.wfHoistSpec hs hk.smemTiles (hoistLive && !s₁.hasStoreMatrixTile) = true := by
        cases hHo : hk.hoistMatrixAddrs with
        | none => rw [hHo] at hHoistWf; simp [hHoistWf]
        | some hs =>
            rw [hHo] at hHoistWf
            simp only [HStmt.wfHoistSpec, Bool.and_eq_true] at hHoistWf
            exact hHoistWf.2
      refine .seq _ _ (ih1 allow hoistLive hsWf.1 hHo1 loopIters bv₀ hMatch) ?_
      intro bvMid ⟨hstMid, hmMid, hlMid, hpMid⟩
      refine .mono (ih2 hstMid hpMid allow (hoistLive && !s₁.hasStoreMatrixTile) hsWf.2 hHo2 loopIters bvMid hmMid) ?_
      intro bvF ⟨hstF, hmF, hlF, hqF⟩
      have hLiveEq : ((hoistLive && !s₁.hasStoreMatrixTile) && !s₂.hasStoreMatrixTile) =
          (hoistLive && !(HStmt.seq s₁ s₂).hasStoreMatrixTile) := by
        cases hoistLive <;> cases h1 : s₁.hasStoreMatrixTile <;> cases h2 : s₂.hasStoreMatrixTile <;>
          simp [HStmt.hasStoreMatrixTile, h1, h2]
      rw [hLiveEq] at hmF
      exact ⟨hstF, hmF, fun hA => (hlF hA).trans (hlMid hA), hqF⟩
  | @parGrid _ _ _ body _ _ _ ih =>
      intro loopIters bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true] at hsWf
      have hHoB : match hk.hoistMatrixAddrs with
          | none => hoistLive = false
          | some hs => body.wfHoistSpec hs hk.smemTiles hoistLive = true := by
        cases hHo : hk.hoistMatrixAddrs <;> simp [hHo, HStmt.wfHoistSpec] at hHoistWf ⊢ <;> exact hHoistWf
      exact .ctaGrid (ih allow hoistLive hsWf.2 hHoB loopIters bv₀ hMatch)
  | tileZero dst st hq =>
      intro _ bv₀ hMatch
      dsimp only [lowerHStmtRawAux]
      rw [hArch, tileRegBase_eq_phys]
      refine .mono (bvWgGStmtWP_lift_ro (emitZeroVgprSpan_straightRO (tileRegBase dst) dst.dwords) bv₀) ?_
      intro bvF hEqF; subst hEqF
      have hBase8 := tileRegBase_ge8 dst
      let stNew : HWgMatrixState NW :=
        { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun _ _ => 0#32) }
      refine ⟨stNew, ?_, fun _ => rfl, hq⟩
      exact
        { hbm_eq := hMatch.hbm_eq
          lds_eq := hMatch.lds_eq
          wgX_eq := fun w => by
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).1]; exact hMatch.wgX_eq w
          wgY_eq := fun w => by
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).1]; exact hMatch.wgY_eq w
          ptrs_eq := fun w idx hidx => by
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).1]; exact hMatch.ptrs_eq w idx hidx
          u32s_eq := fun w j hj => by
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).1]; exact hMatch.u32s_eq w j hj
          loopIters_eq := fun w id hid => by
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).1]; exact hMatch.loopIters_eq w id hid
          loopLims_eq := fun w id hid => by
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).1]; exact hMatch.loopLims_eq w id hid
          lane_eq := fun w l => by
            dsimp only [waves_privOf_vgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).2,
              hWriteSpan_lt _ l (by omega : 0 < tileRegBase dst)]; exact hMatch.lane_eq w l
          vregs_eq := fun w l r hr => by
            dsimp only [waves_privOf_vgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).2]
            dsimp only [waveView, stNew]
            by_cases hlt : r < tileRegBase dst
            · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hMatch.vregs_eq w l r hr]
            · by_cases hge : tileRegBase dst + dst.dwords ≤ r
              · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge, hMatch.vregs_eq w l r hr]
              · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                have hd : d < dst.dwords := by omega
                rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st
          hoist_ok := fun hL => by
            simp only [HStmt.hasStoreMatrixTile, Bool.not_false, Bool.and_true] at hL
            refine hoistAddrsOk_preserve rfl rfl rfl (fun w l r _ _ => ?_) (hMatch.hoist_ok hL)
            dsimp only [waves_privOf_vgprs, privOfWaveState]
            rw [(emitZeroVgprSpan_execRO dst.dwords (tileRegBase dst) (waveView bv₀ w)).2,
              hWriteSpan_lt _ l (by omega : r < tileRegBase dst)]
            rfl }
  | @loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout st Ql hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq, Bool.or_eq_true] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hdstAcc, _⟩, _⟩, hw128⟩, hTid⟩, hLd⟩, hIter⟩, hBias⟩, hScale⟩, hRows⟩, hCols⟩, hEb⟩, hCta⟩, hRmOk⟩
      subst hw128
      have hLdLt : ldParamId < 16 := Nat.lt_of_lt_of_le hLd hU32Len
      have hLdMod : ldParamId % 16 = ldParamId := Nat.mod_eq_of_lt hLdLt
      have hDstEq : ({ physTileReg hk.arch dst with count := GWidth.b128.dwords } : GRegSpan) =
          GRegSpan.v (tileRegBase dst) 4 := by
        simp [hArch, physTileReg, tileRegBase, hdstAcc, GRegSpan.v, GWidth.dwords]
      have hBase8 := tileRegBase_ge8 dst
      let kTile := iterScale * (st.loopIters iterId).toNat + iterBias
      let ld := (st.u32s ldParamId).toNat
      cases hHo : hk.hoistMatrixAddrs with
      | none =>
          rw [hHo] at hHoistWf; subst hHoistWf
          let headRows : Nat := match layout.rowMode with
            | .byWg => 0
            | .batchedWgY hp | .batchedLoop hp | .batchedZero hp => (st.u32s hp).toNat
          let rowBase : Nat := match layout.rowMode with
            | .byWg => 16 * (NW * (if isRowByWgY then st.wgY else st.wgX))
            | .batchedWgY _ => st.wgX * headRows + 16 * (NW * st.wgY)
            | .batchedLoop _ => st.wgX * headRows + 16 * (NW * (st.loopIters iterId).toNat)
            | .batchedZero _ => st.wgX * headRows
          have hRowBaseEq : rowBase =
              evalMatrixRowBase layout.rowMode isRowByWgY st.wgX st.wgY (st.loopIters iterId).toNat NW st.u32s := by
            cases hRm : layout.rowMode <;> simp [rowBase, headRows, evalMatrixRowBase, hRm]
          have hBound : ∀ w : Fin NW, 2 * ((rowBase + 16 * w.val + 16) * ld + (16 * kTile + 16)) < 2 ^ 32 := by
            cases hRm : layout.rowMode with
            | byWg =>
                simp only [hRm] at hq
                intro w; simpa [rowBase, hRm, kTile, ld, Nat.mul_add] using hq.1 w
            | batchedWgY hp =>
                simp only [hRm] at hq
                intro w; simpa [rowBase, headRows, hRm, kTile, ld, evalMatrixRowBase] using hq.1 w
            | batchedLoop hp =>
                simp only [hRm] at hq
                intro w; simpa [rowBase, headRows, hRm, kTile, ld, evalMatrixRowBase] using hq.1 w
            | batchedZero hp =>
                simp only [hRm] at hq
                intro w; simpa [rowBase, headRows, hRm, kTile, ld, evalMatrixRowBase] using hq.1 w
          let stNew : HWgMatrixState NW :=
            { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
                st.hbm (st.ptrs tid + BitVec.ofNat 64 (matTileRowByteOff rowBase w.val kTile ld l + 4 * d))) }
          have hQNew : Ql stNew := by
            cases hRm : layout.rowMode with
            | byWg =>
                simp only [hRm] at hq
                have hEqSt : stNew =
                    { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
                        st.hbm (st.ptrs tid + BitVec.ofNat 64
                          (matTileByteOff (NW * (if isRowByWgY then st.wgY else st.wgX) + w.val) kTile ld l + 4 * d))) } := by
                  cases isRowByWgY <;> simp [stNew, rowBase, hRm, matTileRowByteOff_byWg]
                rw [hEqSt]; exact hq.2
            | batchedWgY hp => simp only [hRm] at hq; simpa [stNew, rowBase, headRows, hRm, evalMatrixRowBase] using hq.2
            | batchedLoop hp => simp only [hRm] at hq; simpa [stNew, rowBase, headRows, hRm, evalMatrixRowBase] using hq.2
            | batchedZero hp => simp only [hRm] at hq; simpa [stNew, rowBase, headRows, hRm, evalMatrixRowBase] using hq.2
          let addrStmt := emitMatrixTileAddrSpec layout ldParamId iterId iterScale iterBias isRowByWgY
          let loadStmt := GStmt.globalLoad (GRegSpan.v (tileRegBase dst) 4) 4 (physPtrSaddr tid) 0 .b128 tx elems
          have hBothRO : IsStraightRO (.seq addrStmt loadStmt) = true := by
            simp [addrStmt, loadStmt, IsStraightRO, emitMatrixTileAddrSpec_straightRO]
          dsimp only [lowerHStmtRawAux]
          simp only [Bool.false_eq_true, ↓reduceIte, hDstEq]
          refine .mono (bvWgGStmtWP_lift_ro hBothRO bv₀) ?_
          intro bvF hEqF; subst hEqF
          have hWave : ∀ w : Fin NW,
              let bv2 := execStraightRO (.seq addrStmt loadStmt) (waveView bv₀ w)
              (∀ s, s ≤ 35 ∨ 40 ≤ s → bv2.sgprs s = (waveView bv₀ w).sgprs s) ∧
              (∀ l : Fin 32, bv2.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
              (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv2.vgprs l r = stNew.vregs w l r) := by
            intro w
            have hHp : match layout.rowMode with
                | .byWg => True
                | .batchedWgY hp | .batchedLoop hp | .batchedZero hp =>
                    hp < 16 ∧ (waveView bv₀ w).sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows := by
              cases hRm : layout.rowMode with
              | byWg => trivial
              | batchedWgY hp | batchedLoop hp | batchedZero hp =>
                  simp only [hRm] at hRmOk
                  have hHpLen : hp < hk.u32Params.length := by simpa using hRmOk
                  have hHpLt : hp < 16 := Nat.lt_of_lt_of_le hHpLen hU32Len
                  exact ⟨hHpLt, by
                    simp only [waveView, Nat.mod_eq_of_lt hHpLt, hMatch.u32s_eq w hp hHpLen, hMatch.u32s_st,
                      headRows, hRm]
                    exact BitVec.eq_of_toNat_eq (by simp)⟩
            have hBndW :
                let rb := match layout.rowMode with
                  | .byWg => 16 * (NW * (if isRowByWgY then st.wgY else st.wgX))
                  | .batchedWgY _ => st.wgX * headRows + 16 * (NW * st.wgY)
                  | .batchedLoop _ => st.wgX * headRows + 16 * (NW * (st.loopIters iterId).toNat)
                  | .batchedZero _ => st.wgX * headRows
                2 * ((rb + 16 * w.val + 16) * ld +
                  (16 * (if iterScale = 0 then iterBias else iterScale * (st.loopIters iterId).toNat + iterBias) + 16)) < 2 ^ 32 := by
              by_cases hsc : iterScale = 0 <;> simpa [hsc, kTile, rowBase] using hBound w
            have hAddr := emitMatrixTileAddrSpec_row_wg_execRO NW layout hNw1 hNwLe hNwPow hRows hCols hEb hCta
              ldParamId iterId iterScale iterBias isRowByWgY hLdLt hIter hBias hScale w
              st.wgX st.wgY (st.loopIters iterId).toNat headRows ld
              (waveView bv₀ w) (hMatch.wgX_eq w) (hMatch.wgY_eq w)
              (by simp [hLdMod, ld, hMatch.u32s_eq w ldParamId hLd, hMatch.u32s_st])
              (by simp [waveView, hMatch.loopIters_eq w iterId hIter])
              hHp (hMatch.lane_eq w) hBndW
            set bv1 := execStraightRO addrStmt (waveView bv₀ w)
            have hShAddr := execStraightRO_preserves_shared (emitMatrixTileAddrSpec_straightRO layout ldParamId iterId iterScale iterBias isRowByWgY) (waveView bv₀ w)
            have hLoadExec : execStraightRO (.seq addrStmt loadStmt) (waveView bv₀ w) =
                execBvInstr (.globalLoad .b128 (GRegSpan.v (tileRegBase dst) 4) 4 (physPtrSaddr tid) 0) bv1 := by
              simp [execStraightRO_seq, loadStmt, execStraightRO, compileAtomicInstr?, bv1]
            rw [hLoadExec]
            dsimp only [execBvInstr, GWidth.dwords]
            rcases bvWriteSpanDwords_vgpr_summary bv1 (tileRegBase dst) 4 _ with ⟨_, _, _, cs, _, _, cv⟩
            have hPtrLt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hTid hPtrLen)
            have hAddrEq : ∀ l : Fin 32,
                bvAddr64 (bv1.sgprs (physPtrSaddr tid)) (bv1.sgprs (physPtrSaddr tid + 1)) +
                  BitVec.ofNat 64 0 + (bv1.vgprs l 4).zeroExtend 64 =
                st.ptrs tid + BitVec.ofNat 64 (matTileRowByteOff rowBase w.val kTile ld l) := fun l => by
              rw [hAddr.1 (physPtrSaddr tid) (by omega), hAddr.1 (physPtrSaddr tid + 1) (by omega)]
              dsimp only [waveView]
              rw [hMatch.ptrs_eq w tid hTid, hMatch.ptrs_st, BitVec.add_zero, hAddr.2.2.2 l]
              congr 2; by_cases hsc : iterScale = 0 <;> cases hRm : layout.rowMode <;>
                simp [kTile, hsc, rowBase, hRm]
            refine ⟨fun s hs => by rw [cs, hAddr.1 s hs], fun l => ?_, fun l r hr => ?_⟩
            · rw [cv, hWriteSpan_lt _ l (by omega : 0 < tileRegBase dst), hAddr.2.1 l]
              dsimp only [waveView]; exact hMatch.lane_eq w l
            · rw [cv]
              dsimp only [stNew]
              by_cases hlt : r < tileRegBase dst
              · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hAddr.2.2.1 l r hr]
                dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
              · by_cases hge : tileRegBase dst + 4 ≤ r
                · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge, hAddr.2.2.1 l r hr]
                  dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                  have hd : d < 4 := by omega
                  rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd, hShAddr.1]
                  dsimp only [waveView]
                  rw [hMatch.hbm_eq, hAddrEq l, BitVec.add_assoc, BitVec.ofNat_add]
          refine ⟨stNew, ?_, fun _ => rfl, hQNew⟩
          exact
            { hbm_eq := hMatch.hbm_eq
              lds_eq := hMatch.lds_eq
              wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1 2 (by omega)]; exact hMatch.wgX_eq w
              wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1 3 (by omega)]; exact hMatch.wgY_eq w
              ptrs_eq := fun w idx hidx => by
                have hlt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hidx hPtrLen)
                dsimp only [waves_privOf_sgprs, privOfWaveState]
                rw [(hWave w).1 _ (by omega), (hWave w).1 _ (by omega)]; exact hMatch.ptrs_eq w idx hidx
              u32s_eq := fun w j hj => by
                have hj16 := Nat.lt_of_lt_of_le hj hU32Len
                dsimp only [waves_privOf_sgprs, privOfWaveState]
                rw [(hWave w).1 _ (by omega)]; exact hMatch.u32s_eq w j hj
              loopIters_eq := fun w id hid => by
                have h40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
                dsimp only [waves_privOf_sgprs, privOfWaveState]
                rw [(hWave w).1 _ (by omega)]; exact hMatch.loopIters_eq w id hid
              loopLims_eq := fun w id hid => by
                have h40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
                dsimp only [waves_privOf_sgprs, privOfWaveState]
                rw [(hWave w).1 _ (by omega)]; exact hMatch.loopLims_eq w id hid
              lane_eq := fun w l => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.1 l
              vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
              ptrs_st := hMatch.ptrs_st
              u32s_st := hMatch.u32s_st }
      | some hs =>
          rw [hHo] at hHoistWf hHoistOk
          simp only [HStmt.wfHoistSpec, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Bool.or_eq_true] at hHoistWf
          rcases hHoistWf with ⟨⟨⟨⟨⟨⟨hLive, _⟩, hLdId⟩, hCtaEq⟩, hScHo⟩, hBi128⟩, hRmByWg⟩
          simp only [hRmByWg] at hq
          rcases hq with ⟨hBound, hq⟩
          let wg := if isRowByWgY then st.wgY else st.wgX
          let stNew : HWgMatrixState NW :=
            { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
                st.hbm (st.ptrs tid + BitVec.ofNat 64 (matTileByteOff (NW * wg + w.val) kTile ld l + 4 * d))) }
          have hCan : ((GWidth.b128 == GWidth.b128 && ldParamId == hs.ldParamId &&
              layout.ctaTileWaves == hs.ctaTileWaves && (iterScale == 0 || isPow2Bool iterScale)) = true) := by
            simp [hLdId, hCtaEq, hScHo]
          let baseV := if isRowByWgY then 1 else 2
          let biasOff := 32 * iterBias
          have hHoMatch := hMatch.hoist_ok hLive
          simp only [HoistAddrsOk, hHo] at hHoMatch
          have hLdEq : ld = (st.u32s hs.ldParamId).toNat := by simp [ld, hLdId]
          have hBaseV_ok : ∀ w : Fin NW, ∀ l : Fin 32,
              (waveView bv₀ w).vgprs l baseV = BitVec.ofNat 32 (matTileByteOff (NW * wg + w.val) 0 ld l) := fun w l => by
            dsimp only [waveView]
            cases hRow : isRowByWgY <;> (simp only [baseV, wg, hRow, Bool.false_eq_true, ↓reduceIte]; rw [hLdEq])
            · exact (hHoMatch w l).2.1
            · exact (hHoMatch w l).1
          have hPtrLt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hTid hPtrLen)
          have hTileBnd : ∀ w : Fin NW, ∀ l : Fin 32,
              matTileByteOff (NW * wg + w.val) kTile ld l < 2 ^ 32 := fun w l => by
            have hBnd := hBound w
            dsimp only [wg, kTile, ld] at hBnd ⊢
            have hl := l.isLt; simp only [matTileByteOff]
            have h2 := Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right (st.u32s ldParamId).toNat
              (show 16 * (NW * (if isRowByWgY = true then st.wgY else st.wgX) + w.val) + l.val / 2 ≤
                16 * (NW * (if isRowByWgY = true then st.wgY else st.wgX) + w.val) + 16 by omega))
            omega
          have hBaseZeroBnd : ∀ w : Fin NW, ∀ l : Fin 32,
              matTileByteOff (NW * wg + w.val) (iterScale * (st.loopIters iterId).toNat) ld l < 2 ^ 32 := fun w l => by
            have := hTileBnd w l
            simp only [matTileByteOff, kTile] at this ⊢; omega
          have hMatZeroEq : ∀ (w : Fin NW) (l : Fin 32) (n : Nat),
              matTileByteOff (NW * wg + w.val) n ld l = matTileByteOff (NW * wg + w.val) 0 ld l + 32 * n := fun w l n => by
            simp only [matTileByteOff]; ring
          have hBaseRegEq : (physTileReg hk.arch dst).base = tileRegBase dst := by
            rw [← tileRegBase_eq_phys, hArch]
          dsimp only [lowerHStmtRawAux]
          rw [if_pos (by simp [hLdId, hCtaEq, hScHo]), hDstEq, hBaseRegEq]
          by_cases hsc0 : iterScale = 0
          · simp only [hsc0, beq_self_eq_true, ↓reduceIte]
            let loadStmt := GStmt.globalLoad (GRegSpan.v (tileRegBase dst) 4) baseV (physPtrSaddr tid) biasOff .b128 tx elems
            refine .mono (bvWgGStmtWP_lift_ro (s := loadStmt) rfl bv₀) ?_
            intro bvF hEqF; subst hEqF
            have hkTile : kTile = iterBias := by simp [kTile, hsc0]
            have hWave : ∀ w : Fin NW,
                let bv2 := execStraightRO loadStmt (waveView bv₀ w)
                bv2.sgprs = (waveView bv₀ w).sgprs ∧
                (∀ l : Fin 32, ∀ r : Nat, r < tileRegBase dst ∨ tileRegBase dst + 4 ≤ r → bv2.vgprs l r = (waveView bv₀ w).vgprs l r) ∧
                (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv2.vgprs l r = stNew.vregs w l r) := by
              intro w
              simp only [loadStmt, execStraightRO, compileAtomicInstr?, execBvInstr, GWidth.dwords]
              rcases bvWriteSpanDwords_vgpr_summary (waveView bv₀ w) (tileRegBase dst) 4 _ with ⟨_, _, _, cs, _, _, cv⟩
              refine ⟨cs, fun l r hr => ?_, fun l r hr => ?_⟩
              · rw [cv]
                rcases hr with hr | hr
                · exact hWriteSpan_lt _ l hr
                · exact hWriteSpan_ge _ l hr
              · rw [cv]
                dsimp only [stNew]
                by_cases hlt : r < tileRegBase dst
                · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]; dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                · by_cases hge : tileRegBase dst + 4 ≤ r
                  · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge]; dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                  · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                    have hd : d < 4 := by omega
                    rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                    dsimp only [waveView]
                    have hZeroBnd := hBaseZeroBnd w l
                    rw [hsc0, Nat.zero_mul] at hZeroBnd
                    have hZeroExt : ((bv₀.waves w).vgprs l baseV).zeroExtend 64 =
                        BitVec.ofNat 64 (matTileByteOff (NW * wg + w.val) 0 ld l) := by
                      rw [show (bv₀.waves w).vgprs l baseV = (waveView bv₀ w).vgprs l baseV from rfl, hBaseV_ok w l]
                      apply BitVec.eq_of_toNat_eq
                      simp; omega
                    have hAddrEq : bvAddr64 ((bv₀.waves w).sgprs (physPtrSaddr tid))
                          ((bv₀.waves w).sgprs (physPtrSaddr tid + 1)) +
                          BitVec.ofNat 64 biasOff + ((bv₀.waves w).vgprs l baseV).zeroExtend 64 =
                        st.ptrs tid + BitVec.ofNat 64 (matTileByteOff (NW * wg + w.val) kTile ld l) := by
                      rw [hMatch.ptrs_eq w tid hTid, hMatch.ptrs_st, hZeroExt,
                        BitVec.add_assoc, BitVec.add_comm (BitVec.ofNat 64 biasOff), ← BitVec.ofNat_add,
                        hkTile, hMatZeroEq w l iterBias]
                    rw [hMatch.hbm_eq, hAddrEq, BitVec.add_assoc, BitVec.ofNat_add]
            refine ⟨stNew, ?_, fun _ => rfl, hq⟩
            exact
              { hbm_eq := hMatch.hbm_eq
                lds_eq := hMatch.lds_eq
                wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgX_eq w
                wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgY_eq w
                ptrs_eq := fun w idx hidx => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.ptrs_eq w idx hidx
                u32s_eq := fun w j hj => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.u32s_eq w j hj
                loopIters_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopIters_eq w id hid
                loopLims_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopLims_eq w id hid
                lane_eq := fun w l => by
                  dsimp only [waves_privOf_vgprs, privOfWaveState]
                  rw [(hWave w).2.1 l 0 (Or.inl (by omega))]; exact hMatch.lane_eq w l
                vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
                ptrs_st := hMatch.ptrs_st
                u32s_st := hMatch.u32s_st
                hoist_ok := fun hL => by
                  refine hoistAddrsOk_preserve rfl rfl rfl (fun w l r hr1 hr2 => ?_) (hMatch.hoist_ok hLive)
                  dsimp only [waves_privOf_vgprs, privOfWaveState]
                  exact (hWave w).2.1 l r (Or.inl (by omega)) }
          · have hscBeq : (iterScale == 0) = false := beq_false_of_ne hsc0
            simp only [hscBeq, Bool.false_eq_true, ↓reduceIte]
            rcases hScHo with hZero | hScPow
            · exact absurd hZero hsc0
            · have hScLe : iterScale ≤ 64 := hScale.elim (fun h => absurd h hsc0) (·.1)
              have hP2 := pow2_props_le64 ⟨iterScale, by omega⟩ hScPow
              dsimp only at hP2
              have hShLt : 5 + Nat.log2 iterScale < 32 := by have := hP2.2; omega
              let seqStmt := GStmt.seq
                (.letScalar 36 (.shl (5 + Nat.log2 iterScale)) (physLoopIterSgpr iterId) 0)
                (.seq (.valuOp (GRegSpan.v (tileRegBase dst) 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v baseV 1)] 0)
                  (.globalLoad (GRegSpan.v (tileRegBase dst) 4) (tileRegBase dst) (physPtrSaddr tid) biasOff .b128 tx elems))
              refine .mono (bvWgGStmtWP_lift_ro (s := seqStmt) rfl bv₀) ?_
              intro bvF hEqF; subst hEqF
              have hWave : ∀ w : Fin NW,
                  let bv2 := execStraightRO seqStmt (waveView bv₀ w)
                  (∀ s, s ≤ 35 ∨ 40 ≤ s → bv2.sgprs s = (waveView bv₀ w).sgprs s) ∧
                  (∀ l : Fin 32, ∀ r : Nat, r < tileRegBase dst ∨ tileRegBase dst + 4 ≤ r → bv2.vgprs l r = (waveView bv₀ w).vgprs l r) ∧
                  (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv2.vgprs l r = stNew.vregs w l r) := by
                intro w
                set s1 := execStraightRO (.letScalar 36 (.shl (5 + Nat.log2 iterScale)) (physLoopIterSgpr iterId) 0) (waveView bv₀ w)
                have hs1_sg : ∀ s ≠ 36, s1.sgprs s = (waveView bv₀ w).sgprs s := fun s hs' => by
                  simp [s1, execStraightRO, compileAtomicInstr?, Option.getD_some, execBvInstr, bvSetIdx_of_ne _ _ hs']
                have hs1_36 : s1.sgprs 36 = BitVec.ofNat 32 (32 * (iterScale * (st.loopIters iterId).toNat)) := by
                  simp only [s1, execStraightRO, compileAtomicInstr?, Option.getD_some, execBvInstr, bvSetIdx_same]
                  dsimp only [waveView]
                  rw [hMatch.loopIters_eq w iterId hIter]
                  conv_lhs => rw [show st.loopIters iterId = BitVec.ofNat 32 (st.loopIters iterId).toNat from BitVec.eq_of_toNat_eq (by simp)]
                  rw [bv32_shl_nat_eq hShLt, Nat.pow_add, show 2 ^ 5 = 32 by decide, hP2.1]
                  congr 1; ring
                have hs1_vg : s1.vgprs = (waveView bv₀ w).vgprs := rfl
                have ha := execStraightRO_valuOp1 (tileRegBase dst) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v baseV 1)] s1
                set s2 := execStraightRO (.valuOp (GRegSpan.v (tileRegBase dst) 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v baseV 1)] 0) s1
                have hs2_dst : ∀ l : Fin 32,
                    s2.vgprs l (tileRegBase dst) = BitVec.ofNat 32 (matTileByteOff (NW * wg + w.val) (iterScale * (st.loopIters iterId).toNat) ld l) := fun l => by
                  rw [ha.2.1 l]
                  simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, List.getElem?_cons_zero,
                    List.getElem?_cons_succ, Option.getD_some, GRegSpan.s, GRegSpan.v, GRegSpan.base, GRegSpan.kind,
                    hs1_36, hs1_vg, Nat.zero_add, Nat.add_zero]
                  rw [hBaseV_ok w l, ← BitVec.ofNat_add]
                  congr 1; rw [hMatZeroEq w l (iterScale * (st.loopIters iterId).toNat), Nat.add_comm]
                have hs2_ne : ∀ l r, r ≠ tileRegBase dst → s2.vgprs l r = (waveView bv₀ w).vgprs l r := fun l r hr => by
                  rw [ha.2.2 l r hr, hs1_vg]
                have hGl : execStraightRO seqStmt (waveView bv₀ w) =
                    execBvInstr (.globalLoad .b128 (GRegSpan.v (tileRegBase dst) 4) (tileRegBase dst) (physPtrSaddr tid) biasOff) s2 := by
                  simp [seqStmt, s2, s1, execStraightRO_seq, execStraightRO, compileAtomicInstr?]
                rw [hGl]
                dsimp only [execBvInstr, GWidth.dwords]
                rcases bvWriteSpanDwords_vgpr_summary s2 (tileRegBase dst) 4 _ with ⟨_, _, _, cs, _, _, cv⟩
                refine ⟨fun s hs' => by rw [cs, ha.1, hs1_sg s (by omega)], fun l r hr => ?_, fun l r hr => ?_⟩
                · rw [cv]
                  rcases hr with hr | hr
                  · rw [hWriteSpan_lt _ l hr, hs2_ne l r (by omega)]
                  · rw [hWriteSpan_ge _ l hr, hs2_ne l r (by omega)]
                · rw [cv]
                  dsimp only [stNew]
                  by_cases hlt : r < tileRegBase dst
                  · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hs2_ne l r (by omega)]
                    dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                  · by_cases hge : tileRegBase dst + 4 ≤ r
                    · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge, hs2_ne l r (by omega)]
                      dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                    · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                      have hd : d < 4 := by omega
                      rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                      have hShared2 : s2.hbm = (waveView bv₀ w).hbm := by
                        have hSh2 := execStraightRO_preserves_shared (s := .seq
                          (.letScalar 36 (.shl (5 + Nat.log2 iterScale)) (physLoopIterSgpr iterId) 0)
                          (.valuOp (GRegSpan.v (tileRegBase dst) 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v baseV 1)] 0))
                          rfl (waveView bv₀ w)
                        exact hSh2.1
                      have hZeroBnd := hBaseZeroBnd w l
                      have hZeroExt : (s2.vgprs l (tileRegBase dst)).zeroExtend 64 =
                          BitVec.ofNat 64 (matTileByteOff (NW * wg + w.val) (iterScale * (st.loopIters iterId).toNat) ld l) := by
                        rw [hs2_dst l]
                        apply BitVec.eq_of_toNat_eq
                        simp; omega
                      have hAddrEq : bvAddr64 (s2.sgprs (physPtrSaddr tid)) (s2.sgprs (physPtrSaddr tid + 1)) +
                            BitVec.ofNat 64 biasOff + (s2.vgprs l (tileRegBase dst)).zeroExtend 64 =
                          st.ptrs tid + BitVec.ofNat 64 (matTileByteOff (NW * wg + w.val) kTile ld l) := by
                        rw [ha.1, hs1_sg _ (by omega), hs1_sg _ (by omega),
                          show (waveView bv₀ w).sgprs (physPtrSaddr tid) = (bv₀.waves w).sgprs (physPtrSaddr tid) from rfl,
                          show (waveView bv₀ w).sgprs (physPtrSaddr tid + 1) = (bv₀.waves w).sgprs (physPtrSaddr tid + 1) from rfl,
                          hMatch.ptrs_eq w tid hTid, hMatch.ptrs_st, hZeroExt,
                          BitVec.add_assoc, BitVec.add_comm (BitVec.ofNat 64 biasOff), ← BitVec.ofNat_add,
                          hMatZeroEq w l (iterScale * (st.loopIters iterId).toNat), hMatZeroEq w l kTile]
                        congr 2; simp [kTile, biasOff]; ring
                      rw [hShared2, show (waveView bv₀ w).hbm = bv₀.hbm from rfl, hMatch.hbm_eq, hAddrEq,
                        BitVec.add_assoc, BitVec.ofNat_add]
              refine ⟨stNew, ?_, fun _ => rfl, hq⟩
              exact
                { hbm_eq := hMatch.hbm_eq
                  lds_eq := hMatch.lds_eq
                  wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1 2 (by omega)]; exact hMatch.wgX_eq w
                  wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1 3 (by omega)]; exact hMatch.wgY_eq w
                  ptrs_eq := fun w idx hidx => by
                    have hlt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hidx hPtrLen)
                    dsimp only [waves_privOf_sgprs, privOfWaveState]
                    rw [(hWave w).1 _ (by omega), (hWave w).1 _ (by omega)]; exact hMatch.ptrs_eq w idx hidx
                  u32s_eq := fun w j hj => by
                    have hj16 := Nat.lt_of_lt_of_le hj hU32Len
                    dsimp only [waves_privOf_sgprs, privOfWaveState]
                    rw [(hWave w).1 _ (by omega)]; exact hMatch.u32s_eq w j hj
                  loopIters_eq := fun w id hid => by
                    have h40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
                    dsimp only [waves_privOf_sgprs, privOfWaveState]
                    rw [(hWave w).1 _ (by omega)]; exact hMatch.loopIters_eq w id hid
                  loopLims_eq := fun w id hid => by
                    have h40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
                    dsimp only [waves_privOf_sgprs, privOfWaveState]
                    rw [(hWave w).1 _ (by omega)]; exact hMatch.loopLims_eq w id hid
                  lane_eq := fun w l => by
                    dsimp only [waves_privOf_vgprs, privOfWaveState]
                    rw [(hWave w).2.1 l 0 (Or.inl (by omega))]; exact hMatch.lane_eq w l
                  vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
                  ptrs_st := hMatch.ptrs_st
                  u32s_st := hMatch.u32s_st
                  hoist_ok := fun hL => by
                    refine hoistAddrsOk_preserve rfl rfl rfl (fun w l r hr1 hr2 => ?_) (hMatch.hoist_ok hLive)
                    dsimp only [waves_privOf_vgprs, privOfWaveState]
                    exact (hWave w).2.1 l r (Or.inl (by omega)) }
  | stageToSmem smemId src stageIdx width st hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨⟨hSrcAcc, _⟩, _⟩, hw128⟩, _⟩, hCols⟩, hEb⟩, hWs⟩, hMat⟩
      subst hw128
      let spec := lookupSmemTile hk.smemTiles smemId
      let off := spec.stageOffset stageIdx
      have hSrcRegEq : ({ physTileReg hk.arch src with count := GWidth.b128.dwords } : GRegSpan) =
          GRegSpan.v (tileRegBase src) 4 := by
        simp [hArch, physTileReg, tileRegBase, hSrcAcc, GRegSpan.v, GWidth.dwords]
      have hSrcBase8 := tileRegBase_ge8 src
      let OwnedLds : Fin NW → Nat → Prop := fun w a => off + 512 * w.val ≤ a ∧ a < off + 512 * (w.val + 1)
      let ldsOut : Fin NW → Nat → BitVec 32 := fun w =>
        stageToSmemLds st.lds (off + 512 * w.val) (fun l d => st.readTile w src l d)
      have hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a := by
        intro w₁ w₂ a hne ⟨h1a, h1b⟩ ⟨h2a, h2b⟩
        have : w₁.val ≠ w₂.val := fun heq => hne (Fin.ext heq)
        omega
      have hWriteLt512 : ∀ (l : Fin 32) (d : Nat), d < 4 → matSmemWriteOff l + 4 * d < 512 := by
        intro l d hd
        have := l.isLt; simp only [matSmemWriteOff]
        have hx : (l.val % 2) ^^^ ((l.val / 2) % 2) < 2 := by
          rcases Nat.mod_two_eq_zero_or_one l.val with h1 | h1 <;>
            rcases Nat.mod_two_eq_zero_or_one (l.val / 2) with h2 | h2 <;> simp [h1, h2]
        omega
      have hCongrLds : ∀ (lds₁ lds₂ : Nat → BitVec 32) (stageOff : Nat)
          (srcVals : Fin 32 → Nat → BitVec 32) (a : Nat), lds₁ a = lds₂ a →
          stageToSmemLds lds₁ stageOff srcVals a = stageToSmemLds lds₂ stageOff srcVals a := by
        intro lds₁ lds₂ stageOff srcVals a ha
        unfold stageToSmemLds bvWriteLanesNatWidth GWidth.dwords
        suffices h : ∀ (ds : List Nat) (m₁ m₂ : Nat → BitVec 32), m₁ a = m₂ a →
            (ds.foldl (fun m d => bvWriteLanesNat m (fun l => stageOff + matSmemWriteOff l + 4 * d) (fun l => srcVals l d)) m₁) a =
            (ds.foldl (fun m d => bvWriteLanesNat m (fun l => stageOff + matSmemWriteOff l + 4 * d) (fun l => srcVals l d)) m₂) a from
          h (List.range 4) lds₁ lds₂ ha
        intro ds m₁ m₂ hm
        induction ds generalizing m₁ m₂ with
        | nil => exact hm
        | cons d rest ih =>
            simp only [List.foldl_cons]
            refine ih _ _ ?_
            simp only [bvWriteLanesNat]
            cases (List.finRange 32).find? (fun l => stageOff + matSmemWriteOff l + 4 * d == a) <;> simp [hm]
      have hMergeStage : ∀ outLds,
          (∀ w a, OwnedLds w a → outLds a = ldsOut w a) →
          (∀ a, (∀ w, ¬ OwnedLds w a) → outLds a = st.lds a) →
          outLds = stageToSmemWgLds NW st.lds off (fun w l d => st.readTile w src l d) := by
        intro outLds hIn hOut
        funext a
        by_cases hOwn : ∃ w : Fin NW, OwnedLds w a
        · rcases hOwn with ⟨w, hw⟩
          rw [hIn w a hw]
          unfold stageToSmemWgLds
          suffices hW : ∀ (ws : List (Fin NW)) (c0 : Nat → BitVec 32),
              ws.Nodup → w ∈ ws → c0 a = st.lds a →
              ws.foldl (fun curW w' => stageToSmemLds curW (off + 512 * w'.val) (fun l d => st.readTile w' src l d)) c0 a =
                ldsOut w a from
            (hW (List.finRange NW) st.lds (List.nodup_finRange NW) (List.mem_finRange w) rfl).symm
          intro ws c0 hnd hmem hc0
          induction ws generalizing c0 with
          | nil => simp at hmem
          | cons x rest ih =>
              have ⟨hxns, hnr⟩ := List.nodup_cons.mp hnd
              simp only [List.foldl_cons, List.mem_cons] at hmem ⊢
              rcases hmem with rfl | hr
              · suffices hrest : ∀ (ys : List (Fin NW)) (c1 : Nat → BitVec 32),
                    w ∉ ys → ys.foldl (fun curW w' => stageToSmemLds curW (off + 512 * w'.val) (fun l d => st.readTile w' src l d)) c1 a = c1 a by
                  rw [hrest rest _ hxns]
                  exact hCongrLds c0 st.lds (off + 512 * w.val) (fun l d => st.readTile w src l d) a hc0
                intro ys c1 hny
                induction ys generalizing c1 with
                | nil => rfl
                | cons y yr ihy =>
                    simp only [List.foldl_cons]
                    rw [ihy _ (fun hy => hny (List.mem_cons_of_mem y hy))]
                    have hne : y ≠ w := fun heq => hny (heq ▸ List.mem_cons_self)
                    have hnoty := hDisj w y a hne.symm hw
                    exact stageToSmemLds_outside _ _ _ (by simp only [OwnedLds] at hnoty; omega)
              · have hne : x ≠ w := fun heq => hxns (heq ▸ hr)
                have hnotx := hDisj w x a hne.symm hw
                refine ih _ hnr hr ?_
                rw [stageToSmemLds_outside _ _ _ (by simp only [OwnedLds] at hnotx; omega), hc0]
        · have hNo : ∀ w : Fin NW, ¬ OwnedLds w a := fun w hw => hOwn ⟨w, hw⟩
          rw [hOut a hNo]
          unfold stageToSmemWgLds
          suffices hU : ∀ (ws : List (Fin NW)) (c0 : Nat → BitVec 32),
              (∀ w ∈ ws, ¬ OwnedLds w a) →
              ws.foldl (fun curW w' => stageToSmemLds curW (off + 512 * w'.val) (fun l d => st.readTile w' src l d)) c0 a = c0 a from
            (hU (List.finRange NW) st.lds (fun w _ => hNo w)).symm
          intro ws c0 hnw
          induction ws generalizing c0 with
          | nil => rfl
          | cons x rest ih =>
              simp only [List.foldl_cons]
              rw [ih _ (fun z hz => hnw z (List.mem_cons_of_mem x hz))]
              have hnotx := hnw x List.mem_cons_self
              exact stageToSmemLds_outside _ _ _ (by simp only [OwnedLds] at hnotx; omega)
      cases hHo : hk.hoistMatrixAddrs with
      | none =>
          rw [hHo] at hHoistWf; subst hHoistWf
          dsimp only [lowerHStmtRawAux]
          rw [if_pos hMat, hSrcRegEq]
          let addrStmt := emitMatrixSmemWriteAddrSpec spec .b128
          refine .seq _ _ (bvWgGStmtWP_lift_ro (emitMatrixSmemWriteAddrSpec_straightRO spec .b128) bv₀) ?_
          intro bv1 hbv1; subst hbv1
          have hAddrSh := fun w => execStraightRO_preserves_shared (emitMatrixSmemWriteAddrSpec_straightRO spec .b128) (waveView bv₀ w)
          have hView1 : ∀ w : Fin NW,
              waveView { bv₀ with waves := fun w => privOfWaveState (execStraightRO addrStmt (waveView bv₀ w)) } w =
                execStraightRO addrStmt (waveView bv₀ w) :=
            waveView_with_waves_eq bv₀ _ (fun w => (hAddrSh w).1) (fun w => (hAddrSh w).2.1) (fun w => (hAddrSh w).2.2)
          have hAddrW : ∀ w : Fin NW,
              (execStraightRO addrStmt (waveView bv₀ w)).sgprs = (bv₀.waves w).sgprs ∧
              (∀ l : Fin 32, (execStraightRO addrStmt (waveView bv₀ w)).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
              (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (execStraightRO addrStmt (waveView bv₀ w)).vgprs l r = st.vregs w l r) ∧
              (∀ l : Fin 32, ((execStraightRO addrStmt (waveView bv₀ w)).vgprs l 4).toNat = 512 * w.val + matSmemWriteOff l) := by
            intro w
            have hr := emitMatrixSmemWriteAddrSpec_wg_execRO NW spec hNw1 hNwLe hCols hEb hWs w (waveView bv₀ w) (hMatch.lane_eq w)
            exact ⟨hr.1, fun l => by rw [hr.2.1 l]; dsimp only [waveView]; exact hMatch.lane_eq w l,
              fun l r h => by rw [hr.2.2.1 l r h]; dsimp only [waveView]; exact hMatch.vregs_eq w l r h, hr.2.2.2⟩
          set bv1 := { bv₀ with waves := fun w => privOfWaveState (execStraightRO addrStmt (waveView bv₀ w)) }
          let privOut : Fin NW → BvWavePriv 32 := bv1.waves
          refine .ldsWriteAtomic bv1 OwnedLds privOut ldsOut rfl rfl hDisj ?_ ?_
          · intro w ldsCur hAgree
            refine .atomic { waveView bv1 w with lds := ldsCur } rfl rfl ?_
            dsimp only [execBvInstr]
            have hAddrLds : (fun l : Fin 32 => ((waveView bv1 w).vgprs l 4).toNat + off) =
                fun l => off + 512 * w.val + matSmemWriteOff l := funext fun l => by
              rw [hView1 w, (hAddrW w).2.2.2 l]; omega
            have hValsLds : (fun l d => bvReadSpanDword { waveView bv1 w with lds := ldsCur } (GRegSpan.v (tileRegBase src) 4) l d) =
                fun l d => st.readTile w src l d := by
              funext l d; simp only [bvReadSpanDword, GRegSpan.v, HWgMatrixState.readTile]
              rw [hView1 w, (hAddrW w).2.2.1 l _ (by omega)]
            rw [show (fun l => ((waveView bv1 w).vgprs l 4).toNat + off) = fun l => off + 512 * w.val + matSmemWriteOff l from hAddrLds]
            have hOut : ∀ a, ¬ OwnedLds w a →
                stageToSmemLds ldsCur (off + 512 * w.val)
                  (fun l d => bvReadSpanDword { waveView bv1 w with lds := ldsCur } (GRegSpan.v (tileRegBase src) 4) l d) a = ldsCur a := by
              intro a hna
              exact stageToSmemLds_outside ldsCur (off + 512 * w.val) _ (by simp only [OwnedLds] at hna; omega)
            have hBv1Lds : bv1.lds = bv₀.lds := rfl
            refine ⟨rfl, hOut, ?_, fun a hoa => ?_⟩
            · simp [privOut, execBvInstr, privOfWaveState, waveView]
            · rw [hValsLds]
              have hAgreeA : ldsCur a = bv1.lds a := hAgree a (fun w' hne => hDisj w w' a hne.symm hoa)
              exact hCongrLds ldsCur st.lds (off + 512 * w.val) (fun l d => st.readTile w src l d) a
                (hAgreeA.trans (congrFun (hBv1Lds.trans hMatch.lds_eq) a))
          · intro outLds hIn hOut
            have hMergedEq := hMergeStage outLds hIn (fun a hna => (hOut a hna).trans (congrFun hMatch.lds_eq a))
            refine ⟨{ st with lds := outLds }, ?_, fun _ => rfl, ?_⟩
            · exact
                { hbm_eq := hMatch.hbm_eq
                  lds_eq := rfl
                  wgX_eq := fun w => by
                    dsimp only [privOut, bv1, waves_privOf_sgprs, privOfWaveState]
                    rw [(hAddrW w).1]; exact hMatch.wgX_eq w
                  wgY_eq := fun w => by
                    dsimp only [privOut, bv1, waves_privOf_sgprs, privOfWaveState]
                    rw [(hAddrW w).1]; exact hMatch.wgY_eq w
                  ptrs_eq := fun w idx hidx => by
                    dsimp only [privOut, bv1, waves_privOf_sgprs, privOfWaveState]
                    rw [(hAddrW w).1]; exact hMatch.ptrs_eq w idx hidx
                  u32s_eq := fun w j hj => by
                    dsimp only [privOut, bv1, waves_privOf_sgprs, privOfWaveState]
                    rw [(hAddrW w).1]; exact hMatch.u32s_eq w j hj
                  loopIters_eq := fun w id hid => by
                    dsimp only [privOut, bv1, waves_privOf_sgprs, privOfWaveState]
                    rw [(hAddrW w).1]; exact hMatch.loopIters_eq w id hid
                  loopLims_eq := fun w id hid => by
                    dsimp only [privOut, bv1, waves_privOf_sgprs, privOfWaveState]
                    rw [(hAddrW w).1]; exact hMatch.loopLims_eq w id hid
                  lane_eq := fun w l => (hAddrW w).2.1 l
                  vregs_eq := fun w l r hr => (hAddrW w).2.2.1 l r hr
                  ptrs_st := hMatch.ptrs_st
                  u32s_st := hMatch.u32s_st
                  hoist_ok := fun h => False.elim (Bool.noConfusion h) }
            · simpa [spec, off, hMergedEq] using hq
      | some hs =>
          rw [hHo] at hHoistWf
          simp only [HStmt.wfHoistSpec, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHoistWf
          rcases hHoistWf with ⟨⟨hLive, _⟩, hWsEq⟩
          subst hLive
          have hHoMatch := hMatch.hoist_ok rfl
          simp only [HoistAddrsOk, hHo] at hHoMatch
          dsimp only [lowerHStmtRawAux]
          simp only [hMat, hWsEq, beq_self_eq_true, Bool.and_self, ↓reduceIte]
          rw [hSrcRegEq]
          refine .ldsWriteAtomic bv₀ OwnedLds bv₀.waves ldsOut rfl rfl hDisj ?_ ?_
          · intro w ldsCur hAgree
            refine .atomic { waveView bv₀ w with lds := ldsCur } rfl rfl ?_
            dsimp only [execBvInstr]
            have hAddrLds : (fun l : Fin 32 => ((waveView bv₀ w).vgprs l 3).toNat + off) =
                fun l => off + 512 * w.val + matSmemWriteOff l := funext fun l => by
              have hw := w.isLt
              have hm := hWriteLt512 l 0 (by omega)
              have hLt : 512 * w.val + matSmemWriteOff l < 2 ^ 32 := by omega
              dsimp only [waveView]
              rw [(hHoMatch w l).2.2.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt]; omega
            have hValsLds : (fun l d => bvReadSpanDword { waveView bv₀ w with lds := ldsCur } (GRegSpan.v (tileRegBase src) 4) l d) =
                fun l d => st.readTile w src l d := by
              funext l d; simp only [bvReadSpanDword, GRegSpan.v, HWgMatrixState.readTile, waveView]
              rw [hMatch.vregs_eq w l _ (by omega)]
            rw [show (fun l => ((waveView bv₀ w).vgprs l 3).toNat + off) = fun l => off + 512 * w.val + matSmemWriteOff l from hAddrLds]
            have hOut : ∀ a, ¬ OwnedLds w a →
                stageToSmemLds ldsCur (off + 512 * w.val)
                  (fun l d => bvReadSpanDword { waveView bv₀ w with lds := ldsCur } (GRegSpan.v (tileRegBase src) 4) l d) a = ldsCur a := by
              intro a hna
              exact stageToSmemLds_outside ldsCur (off + 512 * w.val) _ (by simp only [OwnedLds] at hna; omega)
            refine ⟨rfl, hOut, ?_, fun a hoa => ?_⟩
            · simp [execBvInstr, privOfWaveState, waveView]
            · rw [hValsLds]
              have hAgreeA : ldsCur a = bv₀.lds a := hAgree a (fun w' hne => hDisj w w' a hne.symm hoa)
              exact hCongrLds ldsCur st.lds (off + 512 * w.val) (fun l d => st.readTile w src l d) a
                (hAgreeA.trans (congrFun hMatch.lds_eq a))
          · intro outLds hIn hOut
            have hMergedEq := hMergeStage outLds hIn (fun a hna => (hOut a hna).trans (congrFun hMatch.lds_eq a))
            refine ⟨{ st with lds := outLds }, ?_, fun _ => rfl, ?_⟩
            · exact
                { hbm_eq := hMatch.hbm_eq
                  lds_eq := rfl
                  wgX_eq := hMatch.wgX_eq
                  wgY_eq := hMatch.wgY_eq
                  ptrs_eq := hMatch.ptrs_eq
                  u32s_eq := hMatch.u32s_eq
                  loopIters_eq := hMatch.loopIters_eq
                  loopLims_eq := hMatch.loopLims_eq
                  lane_eq := hMatch.lane_eq
                  vregs_eq := hMatch.vregs_eq
                  ptrs_st := hMatch.ptrs_st
                  u32s_st := hMatch.u32s_st
                  hoist_ok := fun _ => hMatch.hoist_ok rfl }
            · simpa [spec, off, hMergedEq] using hq
  | loadFromSmem dst smemId stageIdx width waveSel st hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hDstAcc, _⟩, _⟩, hw128⟩, hRows⟩, hCols⟩, hEb⟩, _hWs⟩, hMat⟩, hSelOk⟩
      subst hw128
      let spec := lookupSmemTile hk.smemTiles smemId
      let off := spec.stageOffset stageIdx
      have hFragCnt : spec.loadFragCount .b128 = 2 := by
        simp [spec, SmemTileSpec.loadFragCount, hMat, SmemTileSpec.rowFrags,
          SmemTileSpec.rowBytes, hCols, hEb, GWidth.dwords]
      have hBase8 := tileRegBase_ge8 dst
      have hFragOffLt : ∀ hb (l : Fin 32), matSmemFragOff hb l < 512 := by
        intro hb l
        rw [matSmemFragOff_eq_writeOff]
        have hlt := l.isLt; simp only [matSmemWriteOff]
        have hx : ((2 * (l.val % 16) + hb % 2) % 2) ^^^ (((2 * (l.val % 16) + hb % 2) / 2) % 2) < 2 := by
          rcases Nat.mod_two_eq_zero_or_one (2 * (l.val % 16) + hb % 2) with h1 | h1 <;>
            rcases Nat.mod_two_eq_zero_or_one ((2 * (l.val % 16) + hb % 2) / 2) with h2 | h2 <;> simp [h1, h2]
        omega
      cases hHo : hk.hoistMatrixAddrs with
      | none =>
          rw [hHo] at hHoistWf; subst hHoistWf
          dsimp only [lowerHStmtRawAux]
          rw [if_pos hMat, hFragCnt]
          simp only [emitLoadFromSmemFrags, GWidth.dwords, Nat.zero_mul, Nat.add_zero, Nat.one_mul]
          rw [hArch, tileRegBase_eq_phys]
          let p0 := GStmt.seq (emitMatrixSmemFragAddrSpec spec .b128 0 waveSel)
            (.ldsRead (GRegSpan.v (tileRegBase dst) 4) 4 off .b128 spec.swizzle spec.bankReplays)
          let p1 := GStmt.seq (emitMatrixSmemFragAddrSpec spec .b128 1 waveSel)
            (.ldsRead (GRegSpan.v (tileRegBase dst + 4) 4) 4 off .b128 spec.swizzle spec.bankReplays)
          have hRO : IsStraightRO (.seq p0 p1) = true := by
            simp [p0, p1, IsStraightRO, emitMatrixSmemFragAddrSpec_straightRO]
          refine .mono (bvWgGStmtWP_lift_ro hRO bv₀) ?_
          intro bvF hEqF; subst hEqF
          have hWave : ∀ w : Fin NW,
              let stF := execStraightRO (.seq p0 p1) (waveView bv₀ w)
              stF.sgprs = (bv₀.waves w).sgprs ∧
              (∀ l : Fin 32, stF.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
              (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r =
                hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l' d =>
                  if d < 4 then st.lds (off + 512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 0 l' + 4 * d)
                  else st.lds (off + 512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 1 l' + 4 * (d - 4))) l r) := by
            intro w
            have hF0 := emitMatrixSmemFragAddrSpec_wg_execRO NW spec hNwLe hRows hCols hEb 0 (Or.inl rfl) waveSel hSelOk w
              (waveView bv₀ w) (hMatch.lane_eq w)
            set bv1 := execStraightRO (emitMatrixSmemFragAddrSpec spec .b128 0 waveSel) (waveView bv₀ w)
            have hSh0 := execStraightRO_preserves_shared (emitMatrixSmemFragAddrSpec_straightRO spec .b128 0 waveSel) (waveView bv₀ w)
            set bv2 := execStraightRO p0 (waveView bv₀ w)
            have hBv2Eq : bv2 = execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst) 4) 4 off) bv1 := by
              simp [bv2, p0, bv1, execStraightRO, compileAtomicInstr?]
            let f0 : Fin 32 → Nat → BitVec 32 := fun l d => st.lds (off + 512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 0 l + 4 * d)
            let f1 : Fin 32 → Nat → BitVec 32 := fun l d => st.lds (off + 512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 1 l + 4 * d)
            have hBv2Summary : bv2.hbm = bv₀.hbm ∧ bv2.lds = bv₀.lds ∧ bv2.kernarg = bv₀.kernarg ∧
                bv2.sgprs = (bv₀.waves w).sgprs ∧
                (∀ l : Fin 32, bv2.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
                (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv2.vgprs l r = hWriteSpan (st.vregs w) (tileRegBase dst) 4 f0 l r) := by
              rw [hBv2Eq]
              dsimp only [execBvInstr, GWidth.dwords]
              rcases bvWriteSpanDwords_vgpr_summary bv1 (tileRegBase dst) 4 _ with ⟨ch2, cl2, cka2, cs2, _, _, cv2⟩
              refine ⟨ch2.trans hSh0.1, cl2.trans hSh0.2.1, cka2.trans hSh0.2.2, by rw [cs2, hF0.1]; rfl, fun l => ?_, fun l r hr => ?_⟩
              · rw [cv2, hWriteSpan_lt _ l (by omega : 0 < tileRegBase dst), hF0.2.1 l]
                dsimp only [waveView]; exact hMatch.lane_eq w l
              · rw [cv2]
                by_cases hlt : r < tileRegBase dst
                · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hF0.2.2.1 l r hr]
                  dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                · by_cases hge : tileRegBase dst + 4 ≤ r
                  · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge, hF0.2.2.1 l r hr]
                    dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                  · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                    have hd : d < 4 := by omega
                    rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                    have hBv1Lds : bv1.lds = st.lds := hSh0.2.1.trans hMatch.lds_eq
                    simp only [f0, hBv1Lds, hF0.2.2.2 l]
                    congr 1; omega
            have hF1 := emitMatrixSmemFragAddrSpec_wg_execRO NW spec hNwLe hRows hCols hEb 1 (Or.inr rfl) waveSel hSelOk w
              bv2 hBv2Summary.2.2.2.2.1
            set bv3 := execStraightRO (emitMatrixSmemFragAddrSpec spec .b128 1 waveSel) bv2
            have hSh1 := execStraightRO_preserves_shared (emitMatrixSmemFragAddrSpec_straightRO spec .b128 1 waveSel) bv2
            have hBv4Eq : execStraightRO (.seq p0 p1) (waveView bv₀ w) =
                execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst + 4) 4) 4 off) bv3 := by
              simp [execStraightRO_seq, bv2, p1, bv3, execStraightRO, compileAtomicInstr?]
            rw [hBv4Eq]
            dsimp only [execBvInstr, GWidth.dwords]
            rcases bvWriteSpanDwords_vgpr_summary bv3 (tileRegBase dst + 4) 4 _ with ⟨_, _, _, cs4, _, _, cv4⟩
            refine ⟨by rw [cs4, hF1.1, hBv2Summary.2.2.2.1], fun l => ?_, fun l r hr => ?_⟩
            · rw [cv4, hWriteSpan_lt _ l (by omega : 0 < tileRegBase dst + 4), hF1.2.1 l, hBv2Summary.2.2.2.2.1 l]
            · rw [cv4, ← hWriteSpan_split4 (st.vregs w) (tileRegBase dst) f0 f1]
              by_cases hlt : r < tileRegBase dst + 4
              · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hF1.2.2.1 l r hr, hBv2Summary.2.2.2.2.2 l r hr]
              · by_cases hge : tileRegBase dst + 8 ≤ r
                · rw [hWriteSpan_ge _ l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                    hWriteSpan_ge _ l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                    hF1.2.2.1 l r hr, hBv2Summary.2.2.2.2.2 l r hr]
                · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + 4 + d := ⟨r - (tileRegBase dst + 4), by omega⟩
                  have hd : d < 4 := by omega
                  rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                  have hBv3Lds : bv3.lds = st.lds := hSh1.2.1.trans (hBv2Summary.2.1.trans hMatch.lds_eq)
                  simp only [f1, hBv3Lds, hF1.2.2.2 l]
                  congr 1; omega
          let stNew : HWgMatrixState NW :=
            { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l d =>
                if d < 4 then st.lds (off + 512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 0 l + 4 * d)
                else st.lds (off + 512 * evalSmemWaveSel w.val waveSel + matSmemFragOff 1 l + 4 * (d - 4))) }
          refine ⟨stNew, ?_, fun _ => rfl, hq⟩
          exact
            { hbm_eq := hMatch.hbm_eq
              lds_eq := hMatch.lds_eq
              wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgX_eq w
              wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgY_eq w
              ptrs_eq := fun w idx hidx => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.ptrs_eq w idx hidx
              u32s_eq := fun w j hj => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.u32s_eq w j hj
              loopIters_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopIters_eq w id hid
              loopLims_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopLims_eq w id hid
              lane_eq := fun w l => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.1 l
              vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
              ptrs_st := hMatch.ptrs_st
              u32s_st := hMatch.u32s_st
              hoist_ok := fun h => False.elim (Bool.noConfusion h) }
      | some hs =>
          rw [hHo] at hHoistOk hHoistWf
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHoistOk
          rcases hHoistOk with ⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hRsLe⟩, _⟩, _⟩, hCsLe⟩, _⟩
          cases waveSel with
          | single =>
              simp only [HStmt.wfHoistSpec, Bool.and_eq_true, Bool.false_eq_true] at hHoistWf
              exact False.elim hHoistWf.2
          | waveRow cs stride bias =>
              simp only [HStmt.wfHoistSpec, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHoistWf
              rcases hHoistWf with ⟨⟨⟨⟨hLive, _⟩, hWsEq⟩, _⟩, ⟨⟨hCsEq, hStEq⟩, _⟩⟩
              subst hLive; subst hCsEq; subst hStEq
              have hHoMatch := hMatch.hoist_ok rfl
              simp only [HoistAddrsOk, hHo] at hHoMatch
              dsimp only [spec] at hFragCnt
              have hGuard : ((lookupSmemTile hk.smemTiles smemId).usesMatrixFragLayout GWidth.b128 &&
                  (GWidth.b128 == GWidth.b128) &&
                  ((lookupSmemTile hk.smemTiles smemId).waveSlices == hs.ctaTileWaves) &&
                  ((lookupSmemTile hk.smemTiles smemId).loadFragCount GWidth.b128 == 2) &&
                  (hs.waveRowColShift == hs.waveRowColShift) &&
                  (hs.waveRowStride == hs.waveRowStride)) = true := by
                simp only [hMat, beq_self_eq_true, hWsEq, hFragCnt, Bool.and_true]
              dsimp only [lowerHStmtRawAux]
              rw [hArch, tileRegBase_eq_phys, if_pos hGuard]
              let p0 := GStmt.ldsRead (GRegSpan.v (tileRegBase dst) 4) 4 (off + 512 * bias) .b128 spec.swizzle spec.bankReplays
              let p1 := GStmt.ldsRead (GRegSpan.v (tileRegBase dst + 4) 4) 5 (off + 512 * bias) .b128 spec.swizzle spec.bankReplays
              have hRO : IsStraightRO (.seq p0 p1) = true := by simp [p0, p1, IsStraightRO]
              refine .mono (bvWgGStmtWP_lift_ro hRO bv₀) ?_
              intro bvF hEqF; subst hEqF
              have hWave : ∀ w : Fin NW,
                  let stF := execStraightRO (.seq p0 p1) (waveView bv₀ w)
                  stF.sgprs = (bv₀.waves w).sgprs ∧
                  (∀ l : Fin 32, ∀ r : Nat, r < 8 → stF.vgprs l r = (bv₀.waves w).vgprs l r) ∧
                  (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r =
                    hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l' d =>
                      if d < 4 then st.lds (off + 512 * evalSmemWaveSel w.val (.waveRow hs.waveRowColShift hs.waveRowStride bias) + matSmemFragOff 0 l' + 4 * d)
                      else st.lds (off + 512 * evalSmemWaveSel w.val (.waveRow hs.waveRowColShift hs.waveRowStride bias) + matSmemFragOff 1 l' + 4 * (d - 4))) l r) := by
                intro w
                have hWsh : w.val >>> hs.waveRowColShift < 16 := by
                  rw [Nat.shiftRight_eq_div_pow]
                  exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.lt_of_lt_of_le w.isLt hNwLe)
                set bv1 := execStraightRO p0 (waveView bv₀ w)
                have hBv1Eq : bv1 = execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst) 4) 4 (off + 512 * bias)) (waveView bv₀ w) := by
                  simp [bv1, p0, execStraightRO, compileAtomicInstr?]
                let f0 : Fin 32 → Nat → BitVec 32 := fun l d =>
                  st.lds (off + 512 * evalSmemWaveSel w.val (.waveRow hs.waveRowColShift hs.waveRowStride bias) + matSmemFragOff 0 l + 4 * d)
                let f1 : Fin 32 → Nat → BitVec 32 := fun l d =>
                  st.lds (off + 512 * evalSmemWaveSel w.val (.waveRow hs.waveRowColShift hs.waveRowStride bias) + matSmemFragOff 1 l + 4 * d)
                have hBv1Summary : bv1.lds = bv₀.lds ∧ bv1.sgprs = (bv₀.waves w).sgprs ∧
                    (∀ l : Fin 32, ∀ r : Nat, r < 8 → bv1.vgprs l r = (bv₀.waves w).vgprs l r) ∧
                    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv1.vgprs l r = hWriteSpan (st.vregs w) (tileRegBase dst) 4 f0 l r) := by
                  rw [hBv1Eq]
                  dsimp only [execBvInstr, GWidth.dwords]
                  rcases bvWriteSpanDwords_vgpr_summary (waveView bv₀ w) (tileRegBase dst) 4 _ with ⟨_, cl1, _, cs1, _, _, cv1⟩
                  refine ⟨cl1, cs1, fun l r hr => ?_, fun l r hr => ?_⟩
                  · rw [cv1, hWriteSpan_lt _ l (by omega : r < tileRegBase dst)]; rfl
                  · rw [cv1]
                    by_cases hlt : r < tileRegBase dst
                    · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]; exact hMatch.vregs_eq w l r hr
                    · by_cases hge : tileRegBase dst + 4 ≤ r
                      · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge]; exact hMatch.vregs_eq w l r hr
                      · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                        have hd : d < 4 := by omega
                        rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                        have hF0lt := hFragOffLt 0 l
                        have hV4lt : 512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l < 2 ^ 32 := by
                          have : hs.waveRowStride * (w.val >>> hs.waveRowColShift) ≤ 64 * 16 :=
                            Nat.mul_le_mul hRsLe (Nat.le_of_lt hWsh)
                          omega
                        simp only [f0, evalSmemWaveSel, waveView]
                        rw [hMatch.lds_eq, (hHoMatch w l).2.2.2.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hV4lt]
                        congr 1; ring
                have hBv2Eq : execStraightRO (.seq p0 p1) (waveView bv₀ w) =
                    execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst + 4) 4) 5 (off + 512 * bias)) bv1 := by
                  simp [execStraightRO_seq, bv1, p1, execStraightRO, compileAtomicInstr?]
                rw [hBv2Eq]
                dsimp only [execBvInstr, GWidth.dwords]
                rcases bvWriteSpanDwords_vgpr_summary bv1 (tileRegBase dst + 4) 4 _ with ⟨_, _, _, cs2, _, _, cv2⟩
                refine ⟨by rw [cs2, hBv1Summary.2.1], fun l r hr => ?_, fun l r hr => ?_⟩
                · rw [cv2, hWriteSpan_lt _ l (by omega : r < tileRegBase dst + 4), hBv1Summary.2.2.1 l r hr]
                · rw [cv2, ← hWriteSpan_split4 (st.vregs w) (tileRegBase dst) f0 f1]
                  by_cases hlt : r < tileRegBase dst + 4
                  · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hBv1Summary.2.2.2 l r hr]
                  · by_cases hge : tileRegBase dst + 8 ≤ r
                    · rw [hWriteSpan_ge _ l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                        hWriteSpan_ge _ l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                        hBv1Summary.2.2.2 l r hr]
                    · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + 4 + d := ⟨r - (tileRegBase dst + 4), by omega⟩
                      have hd : d < 4 := by omega
                      rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                      have hF1lt := hFragOffLt 1 l
                      have hV5lt : 512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l < 2 ^ 32 := by
                        have : hs.waveRowStride * (w.val >>> hs.waveRowColShift) ≤ 64 * 16 := Nat.mul_le_mul hRsLe (by omega)
                        omega
                      simp only [f1, evalSmemWaveSel]
                      rw [hBv1Summary.1, hMatch.lds_eq, hBv1Summary.2.2.1 l 5 (by omega),
                        (hHoMatch w l).2.2.2.2.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hV5lt]
                      congr 1; ring
              let stNew : HWgMatrixState NW :=
                { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l d =>
                    if d < 4 then st.lds (off + 512 * evalSmemWaveSel w.val (.waveRow hs.waveRowColShift hs.waveRowStride bias) + matSmemFragOff 0 l + 4 * d)
                    else st.lds (off + 512 * evalSmemWaveSel w.val (.waveRow hs.waveRowColShift hs.waveRowStride bias) + matSmemFragOff 1 l + 4 * (d - 4))) }
              refine ⟨stNew, ?_, fun _ => rfl, hq⟩
              exact
                { hbm_eq := hMatch.hbm_eq
                  lds_eq := hMatch.lds_eq
                  wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgX_eq w
                  wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgY_eq w
                  ptrs_eq := fun w idx hidx => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.ptrs_eq w idx hidx
                  u32s_eq := fun w j hj => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.u32s_eq w j hj
                  loopIters_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopIters_eq w id hid
                  loopLims_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopLims_eq w id hid
                  lane_eq := fun w l => by
                    dsimp only [waves_privOf_vgprs, privOfWaveState]
                    rw [(hWave w).2.1 l 0 (by omega)]; exact hMatch.lane_eq w l
                  vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
                  ptrs_st := hMatch.ptrs_st
                  u32s_st := hMatch.u32s_st
                  hoist_ok := fun _ => by
                    refine hoistAddrsOk_preserve rfl rfl rfl (fun w l r _ hr2 => ?_) (hMatch.hoist_ok rfl)
                    dsimp only [waves_privOf_vgprs, privOfWaveState]
                    exact (hWave w).2.1 l r (by omega) }
          | waveCol cm stride bias =>
              simp only [HStmt.wfHoistSpec, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHoistWf
              rcases hHoistWf with ⟨⟨⟨⟨hLive, _⟩, hWsEq⟩, _⟩, ⟨⟨hCmEq, hStEq⟩, _⟩⟩
              subst hLive; subst hCmEq; subst hStEq
              have hHoMatch := hMatch.hoist_ok rfl
              simp only [HoistAddrsOk, hHo] at hHoMatch
              dsimp only [spec] at hFragCnt
              have hGuard : ((lookupSmemTile hk.smemTiles smemId).usesMatrixFragLayout GWidth.b128 &&
                  (GWidth.b128 == GWidth.b128) &&
                  ((lookupSmemTile hk.smemTiles smemId).waveSlices == hs.ctaTileWaves) &&
                  ((lookupSmemTile hk.smemTiles smemId).loadFragCount GWidth.b128 == 2) &&
                  (hs.waveColMask == hs.waveColMask) &&
                  (hs.waveColStride == hs.waveColStride)) = true := by
                simp only [hMat, beq_self_eq_true, hWsEq, hFragCnt, Bool.and_true]
              dsimp only [lowerHStmtRawAux]
              rw [hArch, tileRegBase_eq_phys, if_pos hGuard]
              let p0 := GStmt.ldsRead (GRegSpan.v (tileRegBase dst) 4) 6 (off + 512 * bias) .b128 spec.swizzle spec.bankReplays
              let p1 := GStmt.ldsRead (GRegSpan.v (tileRegBase dst + 4) 4) 7 (off + 512 * bias) .b128 spec.swizzle spec.bankReplays
              have hRO : IsStraightRO (.seq p0 p1) = true := by simp [p0, p1, IsStraightRO]
              refine .mono (bvWgGStmtWP_lift_ro hRO bv₀) ?_
              intro bvF hEqF; subst hEqF
              have hWave : ∀ w : Fin NW,
                  let stF := execStraightRO (.seq p0 p1) (waveView bv₀ w)
                  stF.sgprs = (bv₀.waves w).sgprs ∧
                  (∀ l : Fin 32, ∀ r : Nat, r < 8 → stF.vgprs l r = (bv₀.waves w).vgprs l r) ∧
                  (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r =
                    hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l' d =>
                      if d < 4 then st.lds (off + 512 * evalSmemWaveSel w.val (.waveCol hs.waveColMask hs.waveColStride bias) + matSmemFragOff 0 l' + 4 * d)
                      else st.lds (off + 512 * evalSmemWaveSel w.val (.waveCol hs.waveColMask hs.waveColStride bias) + matSmemFragOff 1 l' + 4 * (d - 4))) l r) := by
                intro w
                have hWand : w.val &&& hs.waveColMask < 16 :=
                  Nat.lt_of_le_of_lt Nat.and_le_left (Nat.lt_of_lt_of_le w.isLt hNwLe)
                set bv1 := execStraightRO p0 (waveView bv₀ w)
                have hBv1Eq : bv1 = execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst) 4) 6 (off + 512 * bias)) (waveView bv₀ w) := by
                  simp [bv1, p0, execStraightRO, compileAtomicInstr?]
                let f0 : Fin 32 → Nat → BitVec 32 := fun l d =>
                  st.lds (off + 512 * evalSmemWaveSel w.val (.waveCol hs.waveColMask hs.waveColStride bias) + matSmemFragOff 0 l + 4 * d)
                let f1 : Fin 32 → Nat → BitVec 32 := fun l d =>
                  st.lds (off + 512 * evalSmemWaveSel w.val (.waveCol hs.waveColMask hs.waveColStride bias) + matSmemFragOff 1 l + 4 * d)
                have hBv1Summary : bv1.lds = bv₀.lds ∧ bv1.sgprs = (bv₀.waves w).sgprs ∧
                    (∀ l : Fin 32, ∀ r : Nat, r < 8 → bv1.vgprs l r = (bv₀.waves w).vgprs l r) ∧
                    (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → bv1.vgprs l r = hWriteSpan (st.vregs w) (tileRegBase dst) 4 f0 l r) := by
                  rw [hBv1Eq]
                  dsimp only [execBvInstr, GWidth.dwords]
                  rcases bvWriteSpanDwords_vgpr_summary (waveView bv₀ w) (tileRegBase dst) 4 _ with ⟨_, cl1, _, cs1, _, _, cv1⟩
                  refine ⟨cl1, cs1, fun l r hr => ?_, fun l r hr => ?_⟩
                  · rw [cv1, hWriteSpan_lt _ l (by omega : r < tileRegBase dst)]; rfl
                  · rw [cv1]
                    by_cases hlt : r < tileRegBase dst
                    · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]; exact hMatch.vregs_eq w l r hr
                    · by_cases hge : tileRegBase dst + 4 ≤ r
                      · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge]; exact hMatch.vregs_eq w l r hr
                      · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                        have hd : d < 4 := by omega
                        rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                        have hF0lt := hFragOffLt 0 l
                        have hV6lt : 512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l < 2 ^ 32 := by
                          have : hs.waveColStride * (w.val &&& hs.waveColMask) ≤ 64 * 16 := Nat.mul_le_mul hCsLe (by omega)
                          omega
                        simp only [f0, evalSmemWaveSel, waveView]
                        rw [hMatch.lds_eq, (hHoMatch w l).2.2.2.2.2.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hV6lt]
                        congr 1; ring
                have hBv2Eq : execStraightRO (.seq p0 p1) (waveView bv₀ w) =
                    execBvInstr (.dsRead .b128 (GRegSpan.v (tileRegBase dst + 4) 4) 7 (off + 512 * bias)) bv1 := by
                  simp [execStraightRO_seq, bv1, p1, execStraightRO, compileAtomicInstr?]
                rw [hBv2Eq]
                dsimp only [execBvInstr, GWidth.dwords]
                rcases bvWriteSpanDwords_vgpr_summary bv1 (tileRegBase dst + 4) 4 _ with ⟨_, _, _, cs2, _, _, cv2⟩
                refine ⟨by rw [cs2, hBv1Summary.2.1], fun l r hr => ?_, fun l r hr => ?_⟩
                · rw [cv2, hWriteSpan_lt _ l (by omega : r < tileRegBase dst + 4), hBv1Summary.2.2.1 l r hr]
                · rw [cv2, ← hWriteSpan_split4 (st.vregs w) (tileRegBase dst) f0 f1]
                  by_cases hlt : r < tileRegBase dst + 4
                  · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt, hBv1Summary.2.2.2 l r hr]
                  · by_cases hge : tileRegBase dst + 8 ≤ r
                    · rw [hWriteSpan_ge _ l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                        hWriteSpan_ge _ l (by omega : tileRegBase dst + 4 + 4 ≤ r),
                        hBv1Summary.2.2.2 l r hr]
                    · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + 4 + d := ⟨r - (tileRegBase dst + 4), by omega⟩
                      have hd : d < 4 := by omega
                      rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
                      have hF1lt := hFragOffLt 1 l
                      have hV7lt : 512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l < 2 ^ 32 := by
                        have : hs.waveColStride * (w.val &&& hs.waveColMask) ≤ 64 * 16 := Nat.mul_le_mul hCsLe (by omega)
                        omega
                      simp only [f1, evalSmemWaveSel]
                      rw [hBv1Summary.1, hMatch.lds_eq, hBv1Summary.2.2.1 l 7 (by omega),
                        (hHoMatch w l).2.2.2.2.2.2, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hV7lt]
                      congr 1; ring
              let stNew : HWgMatrixState NW :=
                { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l d =>
                    if d < 4 then st.lds (off + 512 * evalSmemWaveSel w.val (.waveCol hs.waveColMask hs.waveColStride bias) + matSmemFragOff 0 l + 4 * d)
                    else st.lds (off + 512 * evalSmemWaveSel w.val (.waveCol hs.waveColMask hs.waveColStride bias) + matSmemFragOff 1 l + 4 * (d - 4))) }
              refine ⟨stNew, ?_, fun _ => rfl, hq⟩
              exact
                { hbm_eq := hMatch.hbm_eq
                  lds_eq := hMatch.lds_eq
                  wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgX_eq w
                  wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgY_eq w
                  ptrs_eq := fun w idx hidx => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.ptrs_eq w idx hidx
                  u32s_eq := fun w j hj => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.u32s_eq w j hj
                  loopIters_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopIters_eq w id hid
                  loopLims_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopLims_eq w id hid
                  lane_eq := fun w l => by
                    dsimp only [waves_privOf_vgprs, privOfWaveState]
                    rw [(hWave w).2.1 l 0 (by omega)]; exact hMatch.lane_eq w l
                  vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
                  ptrs_st := hMatch.ptrs_st
                  u32s_st := hMatch.u32s_st
                  hoist_ok := fun _ => by
                    refine hoistAddrsOk_preserve rfl rfl rfl (fun w l r _ hr2 => ?_) (hMatch.hoist_ok rfl)
                    dsimp only [waves_privOf_vgprs, privOfWaveState]
                    exact (hWave w).2.1 l r (by omega) }
  | tileMapElem dst op src0 src1 flopsPerElem st hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hDstId, hDwPos⟩, hDwLe⟩, hOps⟩
      have hHoMatch : hoistLive = true → HoistAddrsOk hk NW st bv₀ := hMatch.hoist_ok
      have hOpCases : (op.isUnaryWgMat = true ∧ wfTileSrc dst hk.u32Params.length src0 = true) ∨
          (op.isBinaryWgMat = true ∧ wfTileSrc dst hk.u32Params.length src0 = true ∧
           ∃ r1, src1 = .reg r1 ∧ wfTileSrc dst hk.u32Params.length src1 = true) := by
        by_cases hUn : op.isUnaryWgMat = true
        · left; refine ⟨hUn, ?_⟩; simpa [hUn] using hOps
        · right
          by_cases hBin : op.isBinaryWgMat = true
          · simp only [hUn, Bool.false_eq_true, ↓reduceIte, hBin, Bool.and_eq_true] at hOps
            rcases hOps with ⟨h0, h1⟩
            cases src1 with
            | reg r1 => exact ⟨hBin, h0, r1, rfl, by simpa using h1⟩
            | u32Param _ | negInf => exact Bool.noConfusion h1
          · simp [hUn, hBin] at hOps
      have hOpOk : op.isUnaryWgMat = true ∨ op.isBinaryWgMat = true :=
        hOpCases.elim (fun h => Or.inl h.1) (fun h => Or.inr h.1)
      have hSrc0Wf : wfTileSrc dst hk.u32Params.length src0 = true :=
        hOpCases.elim (fun h => h.2) (fun h => h.2.1)
      have hSrc1Wf : op.isUnaryWgMat = true ∨ wfTileSrc dst hk.u32Params.length src1 = true :=
        hOpCases.elim (fun h => Or.inl h.1) (fun ⟨_, _, _, _, h1⟩ => Or.inr h1)
      let stNew : HWgMatrixState NW :=
        { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun l ele =>
            bvEvalValuOp (lowerMapOp op) (evalHTileSrc st w l ele src0)
              (if op.isUnaryWgMat then 0#32 else evalHTileSrc st w l ele src1) 0#32) }
      dsimp only [lowerHStmtRawAux]
      rw [hArch]
      refine .mono (bvWgGStmtWP_lift_ro (emitTileMapElem_straightRO "gfx1100" dst op src0 src1 flopsPerElem) bv₀) ?_
      intro bvF hEqF; subst hEqF
      have hBase8 := tileRegBase_ge8 dst
      have hEvalEq : ∀ w : Fin NW, ∀ l : Fin 32, ∀ e : Nat, ∀ src : HTileSrc,
          evalTileSrcWave (st.vregs w) st.u32s l e src = evalHTileSrc st w l e src := fun w l e src => by
        cases src <;> rfl
      have hWave : ∀ w : Fin NW,
          let stF := execStraightRO (emitTileMapElem "gfx1100" dst op src0 src1 flopsPerElem) (waveView bv₀ w)
          (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = (bv₀.waves w).sgprs s) ∧
          (∀ l : Fin 32, ∀ r : Nat, r < 8 → stF.vgprs l r = (bv₀.waves w).vgprs l r) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = stNew.vregs w l r) := by
        intro w
        let vInit : Fin 32 → Nat → BitVec 32 := fun l r =>
          if 8 ≤ r then st.vregs w l r else (bv₀.waves w).vgprs l r
        have hVInitEq : ∀ l r, (waveView bv₀ w).vgprs l r = vInit l r := fun l r => by
          dsimp only [vInit, waveView]
          by_cases hr8 : 8 ≤ r
          · rw [if_pos hr8, hMatch.vregs_eq w l r hr8]
          · rw [if_neg hr8]
        have hSrcWaveEq : ∀ (src : HTileSrc), wfTileSrc dst hk.u32Params.length src = true →
            ∀ l d, evalTileSrcWave vInit st.u32s l d src = evalHTileSrc st w l d src := fun src hWf l d => by
          cases src with
          | reg r =>
              have hBaseR := tileRegBase_ge8 r
              simp [evalTileSrcWave, evalHTileSrc, vInit, show 8 ≤ tileRegBase r + d by omega]
          | u32Param _ | negInf => rfl
        have hEx := emitTileMapElem_execRO dst op src0 src1 flopsPerElem hk.u32Params.length st.u32s hU32Len
          (waveView bv₀ w) vInit hOpOk hSrc0Wf hSrc1Wf
          (fun j hj => by dsimp only [waveView]; rw [hMatch.u32s_eq w j hj, hMatch.u32s_st])
          hVInitEq
        refine ⟨hEx.1, fun l r hr => ?_, fun l r hr => ?_⟩
        · rw [hEx.2.1 l r (fun d _ => by omega)]; rfl
        · dsimp only [stNew]
          by_cases hlt : r < tileRegBase dst
          · rw [hWriteSpan_lt _ l hlt, hEx.2.1 l r (fun d _ => by omega)]
            dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
          · by_cases hge : tileRegBase dst + dst.dwords ≤ r
            · rw [hWriteSpan_ge _ l hge, hEx.2.1 l r (fun d hd => by omega)]
              dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
            · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
              have hd : d < dst.dwords := by omega
              rw [hWriteSpan_in _ l hd, hEx.2.2 l d hd, hSrcWaveEq src0 hSrc0Wf l d]
              by_cases hUn : op.isUnaryWgMat = true
              · simp [hUn]
              · have hWf1 : wfTileSrc dst hk.u32Params.length src1 = true := hSrc1Wf.resolve_left hUn
                simp [hUn, hSrcWaveEq src1 hWf1 l d]
      refine ⟨stNew, ?_, fun _ => rfl, hq⟩
      exact
        { hbm_eq := hMatch.hbm_eq
          lds_eq := hMatch.lds_eq
          wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1 2 (by omega)]; exact hMatch.wgX_eq w
          wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1 3 (by omega)]; exact hMatch.wgY_eq w
          ptrs_eq := fun w idx hidx => by
            have hlt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hidx hPtrLen)
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(hWave w).1 _ (by omega), (hWave w).1 _ (by omega)]; exact hMatch.ptrs_eq w idx hidx
          u32s_eq := fun w j hj => by
            have hj16 := Nat.lt_of_lt_of_le hj hU32Len
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(hWave w).1 _ (by omega)]; exact hMatch.u32s_eq w j hj
          loopIters_eq := fun w id hid => by
            have h40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(hWave w).1 _ (by omega)]; exact hMatch.loopIters_eq w id hid
          loopLims_eq := fun w id hid => by
            have h40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
            dsimp only [waves_privOf_sgprs, privOfWaveState]
            rw [(hWave w).1 _ (by omega)]; exact hMatch.loopLims_eq w id hid
          lane_eq := fun w l => by
            dsimp only [waves_privOf_vgprs, privOfWaveState]
            rw [(hWave w).2.1 l 0 (by omega)]; exact hMatch.lane_eq w l
          vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st
          hoist_ok := fun hL => by
            simp only [HStmt.hasStoreMatrixTile, Bool.not_false, Bool.and_true] at hL
            refine hoistAddrsOk_preserve rfl rfl rfl (fun w l r _ hr2 => ?_) (hMatch.hoist_ok hL)
            dsimp only [waves_privOf_vgprs, privOfWaveState]
            exact (hWave w).2.1 l r (by omega) }
  | tileRowReduce16 dst op flopsPerElem st hq =>
      intro _ bv₀ hMatch
      have hNoHoist : hoistLive = false := by
        cases hHo : hk.hoistMatrixAddrs with
        | none => rw [hHo] at hHoistWf; exact hHoistWf
        | some hs =>
            rw [hHo] at hHoistWf
            simp [HStmt.wfHoistSpec] at hHoistWf
      subst hNoHoist
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨_, hDwPos⟩, hDwLe⟩, hBin⟩
      let stNew : HWgMatrixState NW :=
        { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun l ele =>
            rowReduce16Op (lowerMapOp op) (fun l' => st.vregs w l' (tileRegBase dst + ele)) l) }
      dsimp only [lowerHStmtRawAux]
      rw [hArch]
      refine .mono (bvWgGStmtWP_lift_ro (emitTileRowReduce16_straightRO "gfx1100" dst op flopsPerElem) bv₀) ?_
      intro bvF hEqF; subst hEqF
      have hBase8 := tileRegBase_ge8 dst
      have hWave : ∀ w : Fin NW,
          let stF := execStraightRO (emitTileRowReduce16 "gfx1100" dst op flopsPerElem) (waveView bv₀ w)
          stF.sgprs = (bv₀.waves w).sgprs ∧
          stF.vgprs = (fun l r =>
            if r = 0 then (bv₀.waves w).vgprs l 0
            else if 8 ≤ r then stNew.vregs w l r
            else stF.vgprs l r) := by
        intro w
        have hEx := emitTileRowReduce16_execRO dst op flopsPerElem hBin (waveView bv₀ w)
        refine ⟨hEx.1, funext fun l => funext fun r => ?_⟩
        by_cases h0 : r = 0
        · subst h0; simp [hEx.2.1 l]
        · by_cases hr8 : 8 ≤ r
          · simp only [h0, ↓reduceIte, hr8]
            dsimp only [stNew]
            by_cases hlt : r < tileRegBase dst
            · rw [hWriteSpan_lt _ l hlt, hEx.2.2.1 l r hr8 (fun d _ => by omega)]
              dsimp only [waveView]; exact hMatch.vregs_eq w l r hr8
            · by_cases hge : tileRegBase dst + dst.dwords ≤ r
              · rw [hWriteSpan_ge _ l hge, hEx.2.2.1 l r hr8 (fun d hd => by omega)]
                dsimp only [waveView]; exact hMatch.vregs_eq w l r hr8
              · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase dst + d := ⟨r - tileRegBase dst, by omega⟩
                have hd : d < dst.dwords := by omega
                rw [hWriteSpan_in _ l hd, hEx.2.2.2 l d hd]
                congr 1; funext l'; dsimp only [waveView]; exact hMatch.vregs_eq w l' _ (by omega)
          · simp [h0, hr8]
      refine ⟨stNew, ?_, fun _ => rfl, hq⟩
      exact
        { hbm_eq := hMatch.hbm_eq
          lds_eq := hMatch.lds_eq
          wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgX_eq w
          wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgY_eq w
          ptrs_eq := fun w idx hidx => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.ptrs_eq w idx hidx
          u32s_eq := fun w j hj => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.u32s_eq w j hj
          loopIters_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopIters_eq w id hid
          loopLims_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopLims_eq w id hid
          lane_eq := fun w l => by
            dsimp only [waves_privOf_vgprs, privOfWaveState]
            rw [(hWave w).2]; simp [hMatch.lane_eq w l]
          vregs_eq := fun w l r hr => by
            dsimp only [waves_privOf_vgprs, privOfWaveState]
            rw [(hWave w).2]; simp [show r ≠ 0 by omega, hr]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
  | tilePackBf16ToSmem smemId src stageIdx st hq =>
      intro _ bv₀ hMatch
      have hNoHoist : hoistLive = false := by
        cases hHo : hk.hoistMatrixAddrs with
        | none => rw [hHo] at hHoistWf; exact hHoistWf
        | some hs =>
            rw [hHo] at hHoistWf
            simp [HStmt.wfHoistSpec] at hHoistWf
      subst hNoHoist
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, hWs⟩, _⟩
      let spec := lookupSmemTile hk.smemTiles smemId
      let off := spec.stageOffset stageIdx
      have hSrcBase8 := tileRegBase_ge8 src
      have hSrcBaseEq : (physTileReg hk.arch src).base = tileRegBase src := by
        rw [hArch, tileRegBase_eq_phys]
      dsimp only [lowerHStmtRawAux, emitTilePackBf16ToSmem]
      rw [hSrcBaseEq]
      let shadowOff := (512 * spec.waveSlices + 64) % 65536
      let selSetup : GStmt :=
        .seq (.letScalar 38 (.movk 0x0706) 0 0)
        (.seq (.letScalar 38 (.shl 16) 38 0)
        (.seq (.letScalar 39 (.movk 0x0302) 0 0)
              (.letScalar 38 .add 38 39)))
      let addrSetup : GStmt :=
        .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 4, .reg (GRegSpan.v 7 1)] 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm 3, .reg (GRegSpan.v 7 1)] 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 6 1)] 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1)] 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 5, .reg (GRegSpan.v 6 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 1, .reg (GRegSpan.v 7 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 3, .reg (GRegSpan.v 5 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 2, .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 9, .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 7 1)] 0)
        (.seq (.letScalar 39 (.movk shadowOff) 0 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .mulLo [.reg (GRegSpan.s 39 1), .reg (GRegSpan.v 6 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0)))))))))))))))
      have hSelRO : IsStraightRO selSetup = true := rfl
      have hAddrRO : IsStraightRO addrSetup = true := rfl
      refine bvWgGStmtWP_seq_ro2 selSetup addrSetup _ hSelRO hAddrRO bv₀ ?_
      intro bv2 hWv2 hHbm2 hLds2 _
      have hExSetup : ∀ w : Fin NW,
          let stF := execStraightRO (.seq selSetup addrSetup) (waveView bv₀ w)
          (∀ s, s ≤ 35 ∨ 40 ≤ s → stF.sgprs s = (bv₀.waves w).sgprs s) ∧
          stF.sgprs 38 = 0x07060302#32 ∧
          (∀ l : Fin 32, stF.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = st.vregs w l r) ∧
          (∀ l : Fin 32, stF.vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l)) := by
        intro w
        have hr := emitTilePackBf16Setup_execRO NW spec hNwLe hWs w (waveView bv₀ w) (hMatch.lane_eq w)
        exact ⟨hr.1, hr.2.1, fun l => by rw [hr.2.2.1 l]; dsimp only [waveView]; exact hMatch.lane_eq w l,
          fun l r h => by rw [hr.2.2.2.1 l r h]; dsimp only [waveView]; exact hMatch.vregs_eq w l r h,
          hr.2.2.2.2⟩
      have hView2Sg : ∀ w : Fin NW, (bv2.waves w).sgprs = (execStraightRO (.seq selSetup addrSetup) (waveView bv₀ w)).sgprs := fun w =>
        (hWv2 w).1
      have hView2Vg : ∀ w : Fin NW, (bv2.waves w).vgprs = (execStraightRO (.seq selSetup addrSetup) (waveView bv₀ w)).vgprs := fun w =>
        (hWv2 w).2
      have hMatch2 : HWgMatrixMatchesBv hk NW ptrs u32s st bv2 false :=
        { hbm_eq := hHbm2.trans hMatch.hbm_eq
          lds_eq := hLds2.trans hMatch.lds_eq
          wgX_eq := fun w => by rw [hView2Sg w, (hExSetup w).1 2 (by omega)]; exact hMatch.wgX_eq w
          wgY_eq := fun w => by rw [hView2Sg w, (hExSetup w).1 3 (by omega)]; exact hMatch.wgY_eq w
          ptrs_eq := fun w idx hidx => by
            have hlt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hidx hPtrLen)
            rw [hView2Sg w, (hExSetup w).1 _ (by omega), (hExSetup w).1 _ (by omega)]; exact hMatch.ptrs_eq w idx hidx
          u32s_eq := fun w j hj => by
            have hj16 := Nat.lt_of_lt_of_le hj hU32Len
            rw [hView2Sg w, (hExSetup w).1 _ (by omega)]; exact hMatch.u32s_eq w j hj
          loopIters_eq := fun w id hid => by
            have h40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
            rw [hView2Sg w, (hExSetup w).1 _ (by omega)]; exact hMatch.loopIters_eq w id hid
          loopLims_eq := fun w id hid => by
            have h40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
            rw [hView2Sg w, (hExSetup w).1 _ (by omega)]; exact hMatch.loopLims_eq w id hid
          lane_eq := fun w l => by rw [hView2Vg w]; exact (hExSetup w).2.2.1 l
          vregs_eq := fun w l r hr => by rw [hView2Vg w]; exact (hExSetup w).2.2.2.1 l r hr
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
      have hLoop := emitTilePackBf16ElemsAux_wg_loop_wp hk ptrs u32s hNwLe (tileRegBase src) off
        spec.swizzle spec.bankReplays hSrcBase8 8 0 (by omega) st bv2 (fun w l ele => st.readTile w src l ele)
        hMatch2
        (fun w => by rw [hView2Sg w]; exact (hExSetup w).2.1)
        (fun w l => by rw [hView2Vg w]; exact (hExSetup w).2.2.2.2 l)
        (fun w l e _ _ => by rw [hView2Vg w]; exact (hExSetup w).2.2.2.1 l _ (by omega))
      refine .mono hLoop ?_
      intro bvF hMF
      refine ⟨{ st with lds := packBf16ToSmemWgLds NW st.lds off (fun w l ele => st.readTile w src l ele) },
        ?_, fun _ => rfl, ?_⟩
      · simpa [packBf16ToSmemWgLds, HStmt.hasStoreMatrixTile] using hMF
      · simpa [spec, off, packBf16ToSmemWgLds] using hq
  | tileContract accDst srcA srcB accSrc kind st hq =>
      intro _ bv₀ hMatch
      cases kind with
      | mfmaBf16 _ _ _ _ => simp [HStmt.wfWgMatRef] at hsWf
      | wmmaBf16 m n k mn =>
          simp only [HStmt.wfWgMatRef] at hsWf
          rcases (show m = 16 ∧ n = 16 ∧ k = 16 ∧
              accDst.isAccum = true ∧ accDst.id < regMapAccSlots ∧
              accSrc.isAccum = true ∧ accSrc.id < regMapAccSlots ∧
              srcA.isAccum = false ∧ srcA.id < regMapVecSlots ∧
              srcB.isAccum = false ∧ srcB.id < regMapVecSlots by
            split at hsWf <;> simp_all) with
            ⟨rfl, rfl, rfl, hAD, _, hAS, _, hA, _, hB, _⟩
          have hAccDstEq : physContractAcc hk.arch accDst = GRegSpan.v (tileRegBase accDst) 8 := by
            simp [physContractAcc, hArch, tileRegBase, hAD]
          let wStmt := GStmt.wmma (physContractAcc hk.arch accDst)
            (GRegSpan.v (8 + 4 * (srcA.id % 40)) 8)
            (GRegSpan.v (8 + 4 * (srcB.id % 40)) 8)
            (physContractAcc hk.arch accSrc) 16 16 16 mn
          dsimp only [lowerHStmtRawAux]
          refine .mono (bvWgGStmtWP_lift_ro (s := wStmt) rfl bv₀) ?_
          intro bvF hEqF; subst hEqF
          have hBase8 := tileRegBase_ge8 accDst
          have hBaseSrc8 := tileRegBase_ge8 accSrc
          have hWave : ∀ w : Fin NW,
              let stF := execStraightRO wStmt (waveView bv₀ w)
              stF.sgprs = (bv₀.waves w).sgprs ∧
              (∀ l : Fin 32, ∀ r : Nat, r < 8 → stF.vgprs l r = (bv₀.waves w).vgprs l r) ∧
              (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r =
                hWriteSpan (st.vregs w) (tileRegBase accDst) 8 (wmmaTileStep (st.vregs w) srcA srcB accSrc) l r) := by
            intro w
            simp only [wStmt, execStraightRO, compileAtomicInstr?, execBvInstr, execWmma16x16x16Bf16,
              ↓reduceDIte, cast_eq, hAccDstEq]
            rcases bvWriteSpanDwords_vgpr_summary (waveView bv₀ w) (tileRegBase accDst) 8 _ with
              ⟨_, _, _, cs, _, _, cv⟩
            have hSpanEq : hWriteSpan (waveView bv₀ w).vgprs (tileRegBase accDst) 8
                (fun (l : Fin 32) (ele : Nat) =>
                  let row := wmmaRowOf l ele
                  let col := wmmaColOf l
                  let aRow : Fin 16 → BitVec 16 :=
                    fun k => wmmaExtractBf16 (fun l r => (waveView bv₀ w).vgprs l r) row (8 + 4 * (srcA.id % 40)) k.val
                  let bCol : Fin 16 → BitVec 16 :=
                    fun k => wmmaExtractBf16 (fun l r => (waveView bv₀ w).vgprs l r) col (8 + 4 * (srcB.id % 40)) k.val
                  let acc := bvReadSpanDword (waveView bv₀ w) (physContractAcc hk.arch accSrc) l ele
                  HwFp.wmmaDot aRow bCol acc) =
                hWriteSpan (waveView bv₀ w).vgprs (tileRegBase accDst) 8
                  (wmmaTileStep (st.vregs w) srcA srcB accSrc) := by
              apply hWriteSpan_congr
              intro l ele _
              simp only [wmmaTileStep]
              have ha : (fun k : Fin 16 => wmmaExtractBf16 (fun l r => (waveView bv₀ w).vgprs l r) (wmmaRowOf l ele) (8 + 4 * (srcA.id % 40)) k.val) =
                  (fun k : Fin 16 => wmmaExtractBf16 (st.vregs w) (wmmaRowOf l ele) (8 + 4 * (srcA.id % 40)) k.val) := by
                funext k
                have hrow : wmmaRowOf l ele < 32 := by simp [wmmaRowOf]; have := l.isLt; omega
                simp only [wmmaExtractBf16, hrow, ↓reduceDIte, waveView]
                rw [hMatch.vregs_eq w ⟨wmmaRowOf l ele, hrow⟩ _ (by omega)]
              have hb : (fun k : Fin 16 => wmmaExtractBf16 (fun l r => (waveView bv₀ w).vgprs l r) (wmmaColOf l) (8 + 4 * (srcB.id % 40)) k.val) =
                  (fun k : Fin 16 => wmmaExtractBf16 (st.vregs w) (wmmaColOf l) (8 + 4 * (srcB.id % 40)) k.val) := by
                funext k
                have hcol : wmmaColOf l < 32 := by
                  simp [wmmaColOf]; exact Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 16)) (by decide)
                simp only [wmmaExtractBf16, hcol, ↓reduceDIte, waveView]
                rw [hMatch.vregs_eq w ⟨wmmaColOf l, hcol⟩ _ (by omega)]
              have hAccEq : bvReadSpanDword (waveView bv₀ w) (physContractAcc hk.arch accSrc) l ele =
                  st.vregs w l (tileRegBase accSrc + ele) := by
                have hPhys : physContractAcc hk.arch accSrc = GRegSpan.v (tileRegBase accSrc) 8 := by
                  simp [physContractAcc, hArch, tileRegBase, hAS]
                simp only [hPhys, bvReadSpanDword, GRegSpan.v, waveView]
                exact hMatch.vregs_eq w l _ (by omega)
              rw [ha, hb, hAccEq]
            refine ⟨cs, fun l r hr => ?_, fun l r hr => ?_⟩
            · rw [cv, hWriteSpan_lt _ l (by omega : r < tileRegBase accDst)]; rfl
            · dsimp only [GRegSpan.v, GRegSpan.base] at cv ⊢
              rw [cv, hSpanEq]
              by_cases hlt : r < tileRegBase accDst
              · rw [hWriteSpan_lt _ l hlt, hWriteSpan_lt _ l hlt]
                dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
              · by_cases hge : tileRegBase accDst + 8 ≤ r
                · rw [hWriteSpan_ge _ l hge, hWriteSpan_ge _ l hge]
                  dsimp only [waveView]; exact hMatch.vregs_eq w l r hr
                · obtain ⟨d, rfl⟩ : ∃ d, r = tileRegBase accDst + d := ⟨r - tileRegBase accDst, by omega⟩
                  have hd : d < 8 := by omega
                  rw [hWriteSpan_in _ l hd, hWriteSpan_in _ l hd]
          let stNew : HWgMatrixState NW :=
            { st with vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase accDst) 8 (wmmaTileStep (st.vregs w) srcA srcB accSrc) }
          refine ⟨stNew, ?_, fun _ => rfl, hq⟩
          exact
            { hbm_eq := hMatch.hbm_eq
              lds_eq := hMatch.lds_eq
              wgX_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgX_eq w
              wgY_eq := fun w => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.wgY_eq w
              ptrs_eq := fun w idx hidx => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.ptrs_eq w idx hidx
              u32s_eq := fun w j hj => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.u32s_eq w j hj
              loopIters_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopIters_eq w id hid
              loopLims_eq := fun w id hid => by dsimp only [waves_privOf_sgprs, privOfWaveState]; rw [(hWave w).1]; exact hMatch.loopLims_eq w id hid
              lane_eq := fun w l => by
                dsimp only [waves_privOf_vgprs, privOfWaveState]
                rw [(hWave w).2.1 l 0 (by omega)]; exact hMatch.lane_eq w l
              vregs_eq := fun w l r hr => by dsimp only [waves_privOf_vgprs, privOfWaveState]; exact (hWave w).2.2 l r hr
              ptrs_st := hMatch.ptrs_st
              u32s_st := hMatch.u32s_st
              hoist_ok := fun hLive => by
                simp only [HStmt.hasStoreMatrixTile, Bool.not_false, Bool.and_true] at hLive
                refine hoistAddrsOk_preserve rfl rfl rfl (fun w l r _ hr2 => ?_) (hMatch.hoist_ok hLive)
                dsimp only [waves_privOf_vgprs, privOfWaveState]
                exact (hWave w).2.1 l r (by omega) }
  | @storeMatrixTile srcAcc tid ldParamId perStoreElems perStoreTx width layout st Qs hq =>
      intro _ bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hAcc, _⟩, hTid⟩, hLd⟩, hRows⟩, hCols⟩, hEb⟩, hFs⟩, hCta⟩,
        hDivPos⟩, hDivPow⟩, hDivLe⟩, hWrowPos⟩, hWrowLe⟩, hWcolPos⟩, hWcolLe⟩, hWrowPow⟩, hWcolPow⟩, _⟩, _⟩, _⟩, hRmOk⟩
      have hLdLt : ldParamId < 16 := Nat.lt_of_lt_of_le hLd hU32Len
      have hLdMod : ldParamId % 16 = ldParamId := Nat.mod_eq_of_lt hLdLt
      let ld := (st.u32s ldParamId).toNat
      let headRows : Nat := match layout.rowMode with
        | .byWg => 0
        | .batchedWgY hp | .batchedLoop hp | .batchedZero hp => (st.u32s hp).toNat
      let rowBase : Nat := match layout.rowMode with
        | .byWg => 16 * (NW * st.wgY)
        | .batchedWgY _ | .batchedLoop _ | .batchedZero _ => st.wgX * headRows + 16 * (NW * st.wgY)
      let colBase : Nat := evalStoreColBase layout st.wgX NW
      have hColB : ∀ w : Fin NW, colBase + 16 * waveGridCol w.val layout + 16 ≤ ld := by
        cases hRm : layout.rowMode with
        | byWg => simp only [hRm] at hq; simpa [colBase, evalStoreColBase, hRm, Nat.mul_add] using hq.1
        | batchedWgY hp => simp only [hRm] at hq; simpa [colBase, evalStoreColBase, hRm] using hq.1
        | batchedLoop _ | batchedZero _ => simp [hRm] at hRmOk
      have hBound : ∀ w : Fin NW, 4 * ((rowBase + 16 * waveGridRow w.val layout + 16) * ld +
          (colBase + 16 * waveGridCol w.val layout + 16)) < 2 ^ 32 := by
        cases hRm : layout.rowMode with
        | byWg => simp only [hRm] at hq; simpa [rowBase, colBase, evalStoreColBase, hRm, Nat.mul_add] using hq.2.1
        | batchedWgY hp => simp only [hRm] at hq; simpa [rowBase, headRows, colBase, evalStoreColBase, hRm, evalStoreRowBase] using hq.2.1
        | batchedLoop _ | batchedZero _ => simp [hRm] at hRmOk
      have hAccRegEq : (physTileReg hk.arch srcAcc).base = tileRegBase srcAcc := by
        rw [← tileRegBase_eq_phys, hArch]
      dsimp only [lowerHStmtRawAux]
      rw [hAccRegEq, hFs]
      let addrStmt := emitMatrixStoreAddrSpec layout ldParamId
      have hAddrRO := emitMatrixStoreAddrSpec_straightRO layout ldParamId
      refine .seq _ _ (bvWgGStmtWP_lift_ro hAddrRO bv₀) ?_
      intro bv1 hEq1; subst hEq1
      have hSh := fun w => execStraightRO_preserves_shared hAddrRO (waveView bv₀ w)
      have hView1 : ∀ w : Fin NW,
          waveView { bv₀ with waves := fun w => privOfWaveState (execStraightRO addrStmt (waveView bv₀ w)) } w =
            execStraightRO addrStmt (waveView bv₀ w) :=
        waveView_with_waves_eq bv₀ _ (fun w => (hSh w).1) (fun w => (hSh w).2.1) (fun w => (hSh w).2.2)
      have hAddrW : ∀ w : Fin NW,
          (∀ s, s ≤ 35 ∨ 40 ≤ s → (execStraightRO addrStmt (waveView bv₀ w)).sgprs s = (bv₀.waves w).sgprs s) ∧
          (execStraightRO addrStmt (waveView bv₀ w)).sgprs 37 = BitVec.ofNat 32 (8 * ld) ∧
          (∀ l : Fin 32, (execStraightRO addrStmt (waveView bv₀ w)).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
          (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (execStraightRO addrStmt (waveView bv₀ w)).vgprs l r = st.vregs w l r) ∧
          (∀ l : Fin 32, (execStraightRO addrStmt (waveView bv₀ w)).vgprs l 4 = BitVec.ofNat 32 (matStoreWgRowByteOff rowBase colBase NW ld 0 layout w l)) := by
        intro w
        have hHp : match layout.rowMode with
            | .byWg => True
            | .batchedWgY hp | .batchedLoop hp | .batchedZero hp =>
                hp < 16 ∧ (waveView bv₀ w).sgprs (20 + hp % 16) = BitVec.ofNat 32 headRows := by
          cases hRm : layout.rowMode with
          | byWg => trivial
          | batchedWgY hp =>
              simp only [hRm] at hRmOk
              have hHpLen : hp < hk.u32Params.length := by simpa using hRmOk
              have hHpLt : hp < 16 := Nat.lt_of_lt_of_le hHpLen hU32Len
              exact ⟨hHpLt, by
                simp only [waveView, Nat.mod_eq_of_lt hHpLt, hMatch.u32s_eq w hp hHpLen, hMatch.u32s_st, headRows, hRm]
                exact BitVec.eq_of_toNat_eq (by simp)⟩
          | batchedLoop _ | batchedZero _ => simp [hRm] at hRmOk
        have hr := emitMatrixStoreAddrSpec_row_wg_execRO NW layout hNw1 hNwLe hNwPow hRows hCols hEb hFs hCta
          hDivPos hDivPow hDivLe hWrowPos hWrowLe hWrowPow hWcolPos hWcolLe hWcolPow
          ldParamId st.wgX st.wgY headRows ld hLdLt w (waveView bv₀ w)
          (hMatch.wgX_eq w) (hMatch.wgY_eq w)
          (by simp [hLdMod, ld, hMatch.u32s_eq w ldParamId hLd, hMatch.u32s_st])
          hHp (hMatch.lane_eq w)
        exact ⟨hr.1, hr.2.1, fun l => by rw [hr.2.2.1 l]; dsimp only [waveView]; exact hMatch.lane_eq w l,
          fun l r h => by rw [hr.2.2.2.1 l r h]; dsimp only [waveView]; exact hMatch.vregs_eq w l r h, hr.2.2.2.2⟩
      set bv1 := { bv₀ with waves := fun w => privOfWaveState (execStraightRO addrStmt (waveView bv₀ w)) }
      have hMatch1 : HWgMatrixMatchesBv hk NW ptrs u32s st bv1 :=
        { hbm_eq := hMatch.hbm_eq
          lds_eq := hMatch.lds_eq
          wgX_eq := fun w => by
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState]
            rw [(hAddrW w).1 2 (by omega)]; exact hMatch.wgX_eq w
          wgY_eq := fun w => by
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState]
            rw [(hAddrW w).1 3 (by omega)]; exact hMatch.wgY_eq w
          ptrs_eq := fun w idx hidx => by
            have hlt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hidx hPtrLen)
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState]
            rw [(hAddrW w).1 _ (by omega), (hAddrW w).1 _ (by omega)]; exact hMatch.ptrs_eq w idx hidx
          u32s_eq := fun w j hj => by
            have hj16 := Nat.lt_of_lt_of_le hj hU32Len
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState]
            rw [(hAddrW w).1 _ (by omega)]; exact hMatch.u32s_eq w j hj
          loopIters_eq := fun w id hid => by
            have h40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState]
            rw [(hAddrW w).1 _ (by omega)]; exact hMatch.loopIters_eq w id hid
          loopLims_eq := fun w id hid => by
            have h40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState]
            rw [(hAddrW w).1 _ (by omega)]; exact hMatch.loopLims_eq w id hid
          lane_eq := fun w l => (hAddrW w).2.2.1 l
          vregs_eq := fun w l r hr => (hAddrW w).2.2.2.1 l r hr
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
      have hBase8 := tileRegBase_ge8 srcAcc
      refine .mono
        (emitStoreMatrixElemsAux_wg_loop_row_wp hk ptrs u32s hPtrLen (tileRegBase srcAcc) tid rowBase colBase ld
          perStoreElems perStoreTx layout hTid hBase8 hWrowPos hWcolPos hDivPos
          8 0 (le_refl _) st bv1 (fun w l ele => st.readTile w srcAcc l ele) hMatch1 hColB
          (fun w l e _ _ => (hAddrW w).2.2.2.1 l _ (by omega))
          (fun w => (hAddrW w).2.1) (fun w l => (hAddrW w).2.2.2.2 l) hBound) ?_
      intro bvF hMF
      let stNew : HWgMatrixState NW :=
        { st with hbm := matStoreWgRowHbm NW st.hbm (st.ptrs tid) rowBase colBase ld layout (fun w l ele => st.readTile w srcAcc l ele) }
      have hQNew : Qs stNew := by
        cases hRm : layout.rowMode with
        | byWg =>
            simp only [hRm] at hq
            have hEqSt : stNew = { st with hbm := matStoreWgHbm NW st.hbm (st.ptrs tid) st.wgX st.wgY ld layout (fun w l ele => st.readTile w srcAcc l ele) } := by
              simp [stNew, rowBase, colBase, evalStoreColBase, hRm, matStoreWgRowHbm_eq_byWg]
            rw [hEqSt]; exact hq.2.2
        | batchedWgY hp =>
            simp only [hRm] at hq
            simpa [stNew, rowBase, headRows, colBase, evalStoreColBase, hRm, evalStoreRowBase] using hq.2.2
        | batchedLoop _ | batchedZero _ => simp [hRm] at hRmOk
      refine ⟨stNew, ?_, fun _ => rfl, hQNew⟩
      simpa [stNew, matStoreWgRowHbm, HStmt.hasStoreMatrixTile, Bool.and_false] using hMF
  | @forLoop Inv n tag iterId trips body st₀ Q hLimN hNlt hInv0 hInvIter hBody hInvEnd ihB =>
      intro loopIters bv₀ hMatch
      have hHoNone : hk.hoistMatrixAddrs = none := by
        cases hHo : hk.hoistMatrixAddrs with
        | none => rfl
        | some hs =>
            rw [hHo] at hHoistWf
            simp [HStmt.wfHoistSpec] at hHoistWf
      have hNoHoist : hoistLive = false := by
        rw [hHoNone] at hHoistWf; exact hHoistWf
      subst hNoHoist
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hAllowTrue, hIterLt⟩, hTripsOk⟩, hWfB⟩
      have hTr := tripsOk_to_hTr hTripsOk
      dsimp only [lowerHStmtRawAux]
      let initStmt := emitLoopInit (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) trips hk.u32Params
      refine .seq _ _ (bvWgGStmtWP_lift_ro (emitLoopInit_straightRO iterId trips hk.u32Params) bv₀) ?_
      intro bv1 hbv1; subst hbv1
      set bv1 := { bv₀ with waves := fun w => privOfWaveState (execStraightRO initStmt (waveView bv₀ w)) }
      let stInit : HWgMatrixState NW :=
        { st₀ with
          loopIters := bvSetIdx st₀.loopIters (iterId % 18) 0#32
          loopLims := bvSetIdx st₀.loopLims (iterId % 18) (BitVec.ofNat 32 n) }
      have hMatchInit : HWgMatrixMatchesBv hk NW ptrs u32s stInit bv1 false :=
        have hEm := fun w => emitLoopInit_execRO hk.u32Params u32s hU32Len iterId hIterLt trips hTr
          (waveView bv₀ w) st₀.loopLims
          (fun j hj => hMatch.u32s_eq w j hj)
          (fun id hid => hMatch.loopLims_eq w id hid)
        { hbm_eq := hMatch.hbm_eq
          lds_eq := hMatch.lds_eq
          wgX_eq := fun w => by dsimp only [bv1, waves_privOf_sgprs, privOfWaveState] at hEm ⊢; rw [(hEm w).2.1 2 (by omega)]; exact hMatch.wgX_eq w
          wgY_eq := fun w => by dsimp only [bv1, waves_privOf_sgprs, privOfWaveState] at hEm ⊢; rw [(hEm w).2.1 3 (by omega)]; exact hMatch.wgY_eq w
          ptrs_eq := fun w idx hidx => by
            have hlt20 := physPtrSaddr_lt20 (Nat.lt_of_lt_of_le hidx hPtrLen)
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).2.1 _ (by omega), (hEm w).2.1 _ (by omega)]; exact hMatch.ptrs_eq w idx hidx
          u32s_eq := fun w j hj => by
            have hj16 := Nat.lt_of_lt_of_le hj hU32Len
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).2.1 _ (by omega)]; exact hMatch.u32s_eq w j hj
          loopIters_eq := fun w id hid => by
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState, stInit] at hEm ⊢
            rw [(hEm w).2.2.1 id hid]
            by_cases heq : id = iterId
            · subst heq; simp [bvSetIdx, Nat.mod_eq_of_lt hid]
            · have hneMod : id ≠ iterId % 18 := by rw [Nat.mod_eq_of_lt hIterLt]; exact heq
              simp [heq, bvSetIdx_of_ne _ _ hneMod, waveView, hMatch.loopIters_eq w id hid]
          loopLims_eq := fun w id hid => by
            dsimp only [bv1, waves_privOf_sgprs, privOfWaveState, stInit] at hEm ⊢
            rw [(hEm w).2.2.2 id hid, ← hMatch.u32s_st, hLimN]
          lane_eq := fun w l => by dsimp only [bv1, waves_privOf_vgprs, privOfWaveState] at hEm ⊢; rw [(hEm w).1]; exact hMatch.lane_eq w l
          vregs_eq := fun w l r hr => by dsimp only [bv1, waves_privOf_vgprs, privOfWaveState] at hEm ⊢; rw [(hEm w).1]; exact hMatch.vregs_eq w l r hr
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
      let BvInv (i : Nat) (bv : BvWorkgroupState NW 32) : Prop :=
        ∃ hst : HWgMatrixState NW, HWgMatrixMatchesBv hk NW ptrs u32s hst bv false ∧
          hst.loopLims iterId = BitVec.ofNat 32 n ∧ Inv i hst
      have hInitBv : BvInv 0 bv1 :=
        ⟨stInit, hMatchInit, by simp [stInit, bvSetIdx, Nat.mod_eq_of_lt hIterLt], hInv0⟩
      refine .forRange BvInv n hInitBv ?_ ?_ ?_
      · intro i hi bv ⟨hst, hm, hl, hInv⟩ w
        rw [hm.loopIters_eq w iterId hIterLt, hInvIter i hi hst hInv,
          hm.loopLims_eq w iterId hIterLt, hl,
          bv32_ofNat_lt_eq i n (lt_trans hi hNlt) hNlt]
        exact hi
      · intro i hi bv ⟨hst, hm, hl, hInv⟩
        refine .mono (ihB i hi hst hInv false false hWfB (by simp [hHoNone])
            (loopIters ++ [(physLoopIterSgpr iterId, hk.ctaThreads)]) (setAllWavesScc bv true)
            (setAllWavesScc_matchesBv true hm)) ?_
        intro bvN ⟨hstN, hmN, hlN, hInvNext⟩
        have hNoHoN : (false && !body.hasStoreMatrixTile) = false := rfl
        rw [hNoHoN] at hmN
        let hstNext : HWgMatrixState NW :=
          { hstN with loopIters := bvSetIdx hstN.loopIters (iterId % 18) (hstN.loopIters iterId + 1#32) }
        refine ⟨hstNext, ?_, ?_, hInvNext⟩
        · exact
            { hbm_eq := hmN.hbm_eq
              lds_eq := hmN.lds_eq
              wgX_eq := fun w => by
                simp only [bumpAllWavesIter, execBvInstr,
                  bvSetIdx_of_ne _ _ (show (2 : Nat) ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
                exact hmN.wgX_eq w
              wgY_eq := fun w => by
                simp only [bumpAllWavesIter, execBvInstr,
                  bvSetIdx_of_ne _ _ (show (3 : Nat) ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
                exact hmN.wgY_eq w
              ptrs_eq := fun w idx hidx => by
                have hp35 : physPtrSaddr idx + 1 < 40 := by simp [physPtrSaddr]; omega
                simp only [bumpAllWavesIter, execBvInstr,
                  bvSetIdx_of_ne _ _ (show physPtrSaddr idx ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega),
                  bvSetIdx_of_ne _ _ (show physPtrSaddr idx + 1 ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
                exact hmN.ptrs_eq w idx hidx
              u32s_eq := fun w j hj => by
                have hj35 : 20 + j < 40 := by omega
                simp only [bumpAllWavesIter, execBvInstr,
                  bvSetIdx_of_ne _ _ (show 20 + j ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
                exact hmN.u32s_eq w j hj
              loopIters_eq := fun w id hid => by
                simp only [bumpAllWavesIter, execBvInstr]
                by_cases heq : id = iterId
                · subst heq
                  simp only [bvSetIdx_same, hstNext, Nat.mod_eq_of_lt hid]
                  rw [hmN.loopIters_eq w id hid]
                · have hne : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
                    simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIterLt]; omega
                  have hneMod : id ≠ iterId % 18 := by rw [Nat.mod_eq_of_lt hIterLt]; exact heq
                  simp only [bvSetIdx_of_ne _ _ hne, hstNext, bvSetIdx_of_ne _ _ hneMod]
                  exact hmN.loopIters_eq w id hid
              loopLims_eq := fun w id hid => by
                simp only [bumpAllWavesIter, execBvInstr,
                  bvSetIdx_of_ne _ _ (show physLoopLimSgpr id ≠ physLoopIterSgpr iterId by simp [physLoopLimSgpr, physLoopIterSgpr]; omega)]
                exact hmN.loopLims_eq w id hid
              lane_eq := hmN.lane_eq
              vregs_eq := hmN.vregs_eq
              ptrs_st := hmN.ptrs_st
              u32s_st := hmN.u32s_st }
        · dsimp only [hstNext]; rw [hlN rfl, hl]
      · intro bv ⟨hstN, hmN, hlN, hInvN⟩
        have hEnd := hInvEnd hstN hInvN
        refine ⟨fun w => ?_, ⟨hstN, setAllWavesScc_matchesBv false hmN, fun hF => absurd (hAllowTrue.symm.trans hF) Bool.noConfusion, hEnd.2⟩⟩
        rw [hmN.loopIters_eq w iterId hIterLt, hEnd.1, hmN.loopLims_eq w iterId hIterLt, hlN,
          bv32_ofNat_lt_eq n n hNlt hNlt]
        omega
  | @pipelinedLoop Inv Mid n tag iterId halfTrips prolog s0 s1 epilog st₀ Q
      hIter0 hLimN hNlt hPr hInvIter hS0 hS1 hInvEnd hEp ihPr ih0 ih1 ihEp =>
      intro loopIters bv₀ hMatch
      simp only [HStmt.wfWgMatRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨_, hIterLt⟩, _⟩, hWfPr⟩, hWf0⟩, hWf1⟩, hWfEp⟩
      have hSubLive :
          (match hk.hoistMatrixAddrs with
           | none => hoistLive = false
           | some hs => prolog.wfHoistSpec hs hk.smemTiles hoistLive = true) ∧
          (match hk.hoistMatrixAddrs with
           | none => hoistLive = false
           | some hs => s0.wfHoistSpec hs hk.smemTiles hoistLive = true) ∧
          (match hk.hoistMatrixAddrs with
           | none => hoistLive = false
           | some hs => s1.wfHoistSpec hs hk.smemTiles hoistLive = true) ∧
          (match hk.hoistMatrixAddrs with
           | none => hoistLive = false
           | some hs => epilog.wfHoistSpec hs hk.smemTiles hoistLive = true) ∧
          ((hoistLive && !prolog.hasStoreMatrixTile) = hoistLive) ∧
          ((hoistLive && !s0.hasStoreMatrixTile) = hoistLive) ∧
          ((hoistLive && !s1.hasStoreMatrixTile) = hoistLive) ∧
          ((hoistLive && !epilog.hasStoreMatrixTile) = hoistLive) ∧
          ((hoistLive && !(HStmt.pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog).hasStoreMatrixTile) = hoistLive) := by
        cases hHo : hk.hoistMatrixAddrs with
        | none =>
            rw [hHo] at hHoistWf; subst hHoistWf
            simp [HStmt.hasStoreMatrixTile]
        | some hs =>
            rw [hHo] at hHoistWf
            simp only [HStmt.wfHoistSpec, Bool.and_eq_true, Bool.not_eq_true'] at hHoistWf
            rcases hHoistWf with ⟨⟨⟨⟨⟨⟨⟨⟨hLive, hp0⟩, hs0⟩, hs1⟩, he0⟩, hwp⟩, hws0⟩, hws1⟩, hwe⟩
            subst hLive
            simp [hp0, hs0, hs1, he0, hwp, hws0, hws1, hwe, HStmt.hasStoreMatrixTile]
      rcases hSubLive with ⟨hHoPr, hHoS0, hHoS1, hHoEp, hEqPr, hEqS0, hEqS1, hEqEp, hEqLoop⟩
      dsimp only [lowerHStmtRawAux]
      let BvInv (i : Nat) (bv : BvWorkgroupState NW 32) : Prop :=
        ∃ hst : HWgMatrixState NW, HWgMatrixMatchesBv hk NW ptrs u32s hst bv hoistLive ∧ hst.loopLims = st₀.loopLims ∧ Inv i hst
      let BvMid (i : Nat) (bv : BvWorkgroupState NW 32) : Prop :=
        ∃ hst : HWgMatrixState NW, HWgMatrixMatchesBv hk NW ptrs u32s hst bv hoistLive ∧ hst.loopLims = st₀.loopLims ∧ Mid i hst
      have hPrWP : BvWgGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles loopIters prolog hk.hoistMatrixAddrs)
          bv₀ (BvInv 0) := by
        refine .mono (ihPr false hoistLive hWfPr hHoPr loopIters bv₀ hMatch) ?_
        intro bvM ⟨hstM, hmM, hlM, hInv0⟩
        rw [hEqPr] at hmM
        exact ⟨hstM, hmM, hlM rfl, hInv0⟩
      refine .pingPong BvInv BvMid n hPrWP ?_ ?_ ?_ ?_ ?_
      · intro i hi bv ⟨hst, hm, hl, hInv⟩ w
        rw [hm.loopIters_eq w iterId hIterLt, hInvIter i hi hst hInv,
          hm.loopLims_eq w iterId hIterLt, hl, hLimN,
          bv32_ofNat_lt_eq i n (lt_trans hi hNlt) hNlt]
        exact hi
      · intro i hi bv ⟨hst, hm, hl, hInv⟩
        refine .mono (ih0 i hi hst hInv false hoistLive hWf0 hHoS0 (loopIters ++ [(physLoopIterSgpr iterId, hk.ctaThreads)])
          (setAllWavesScc bv true) (setAllWavesScc_matchesBv true hm)) ?_
        intro bvM ⟨hstM, hmM, hlM, hMid⟩
        rw [hEqS0] at hmM
        exact ⟨hstM, hmM, (hlM rfl).trans hl, hMid⟩
      · intro i hi bv bvM _ ⟨hstM, hmM, hlM, hMid⟩
        refine .mono (ih1 i hi hstM hMid false hoistLive hWf1 hHoS1 (loopIters ++ [(physLoopIterSgpr iterId, hk.ctaThreads)])
          bvM hmM) ?_
        intro bvN ⟨hstN, hmN, hlN, hInvNext⟩
        rw [hEqS1] at hmN
        let hstNext : HWgMatrixState NW :=
          { hstN with loopIters := bvSetIdx hstN.loopIters (iterId % 18) (hstN.loopIters iterId + 1#32) }
        refine ⟨hstNext, ?_, (hlN rfl).trans hlM, hInvNext⟩
        exact
          { hbm_eq := hmN.hbm_eq
            lds_eq := hmN.lds_eq
            wgX_eq := fun w => by
              simp only [bumpAllWavesIter, execBvInstr,
                bvSetIdx_of_ne _ _ (show (2 : Nat) ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
              exact hmN.wgX_eq w
            wgY_eq := fun w => by
              simp only [bumpAllWavesIter, execBvInstr,
                bvSetIdx_of_ne _ _ (show (3 : Nat) ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
              exact hmN.wgY_eq w
            ptrs_eq := fun w idx hidx => by
              have hp35 : physPtrSaddr idx + 1 < 40 := by simp [physPtrSaddr]; omega
              simp only [bumpAllWavesIter, execBvInstr,
                bvSetIdx_of_ne _ _ (show physPtrSaddr idx ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega),
                bvSetIdx_of_ne _ _ (show physPtrSaddr idx + 1 ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
              exact hmN.ptrs_eq w idx hidx
            u32s_eq := fun w j hj => by
              have hj35 : 20 + j < 40 := by omega
              simp only [bumpAllWavesIter, execBvInstr,
                bvSetIdx_of_ne _ _ (show 20 + j ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
              exact hmN.u32s_eq w j hj
            loopIters_eq := fun w id hid => by
              simp only [bumpAllWavesIter, execBvInstr]
              by_cases heq : id = iterId
              · subst heq
                simp only [bvSetIdx_same, hstNext, Nat.mod_eq_of_lt hid]
                rw [hmN.loopIters_eq w id hid]
              · have hne : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
                  simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIterLt]; omega
                have hneMod : id ≠ iterId % 18 := by rw [Nat.mod_eq_of_lt hIterLt]; exact heq
                simp only [bvSetIdx_of_ne _ _ hne, hstNext, bvSetIdx_of_ne _ _ hneMod]
                exact hmN.loopIters_eq w id hid
            loopLims_eq := fun w id hid => by
              simp only [bumpAllWavesIter, execBvInstr,
                bvSetIdx_of_ne _ _ (show physLoopLimSgpr id ≠ physLoopIterSgpr iterId by simp [physLoopLimSgpr, physLoopIterSgpr]; omega)]
              exact hmN.loopLims_eq w id hid
            lane_eq := hmN.lane_eq
            vregs_eq := hmN.vregs_eq
            ptrs_st := hmN.ptrs_st
            u32s_st := hmN.u32s_st
            hoist_ok := fun hL =>
              hoistAddrsOk_preserve rfl rfl rfl (fun _ _ _ _ _ => by simp [bumpAllWavesIter, execBvInstr]) (hmN.hoist_ok hL) }
      · intro bv ⟨hstN, hmN, hlN, hInvN⟩ w
        rw [hmN.loopIters_eq w iterId hIterLt, hInvEnd hstN hInvN,
          hmN.loopLims_eq w iterId hIterLt, hlN, hLimN,
          bv32_ofNat_lt_eq n n hNlt hNlt]
        omega
      · intro bvN ⟨hstN, hmN, hlN, hInvN⟩
        refine .mono (ihEp hstN hInvN false hoistLive hWfEp hHoEp loopIters (setAllWavesScc bvN false)
          (setAllWavesScc_matchesBv false hmN)) ?_
        intro bvF ⟨hstF, hmF, hlF, hqF⟩
        rw [hEqEp] at hmF
        rw [← hEqLoop] at hmF
        exact ⟨hstF, hmF, fun _ => (hlF rfl).trans hlN, hqF⟩

/-- **Structured-program form of the refinement**: the raw lowered kernel `lowerHKernelRaw hk` (ABI
prologue followed by the lowered body, before wait insertion) satisfies `Q` as a `BvWgGStmtWP`
judgment from the ABI initial state. `lowerHKernel_wgMatrix_refines_bvWgExec_wp` below and the
instruction-trace results of `OpLean.High.AsyncLowering` both start from this judgment. -/
theorem lowerHKernelRaw_wgMatrix_bvWgGStmtWP {NW : Nat} (hk : HKernel)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    BvWgGStmtWP (lowerHKernelRaw hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF, HWgMatrixMatchesBv hk NW ptrs u32s hstF bvF ∧ Q hstF) := by
  have hwf' := hwf
  simp only [HKernel.wfForWgMatrixRefinement, Bool.and_eq_true, Bool.not_eq_true',
    beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hBodyWf⟩, _⟩, hHoistOk⟩
  have hAbiWP := abi_init_wgMatrix_prologue hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
  have hHoistWf :
      match hk.hoistMatrixAddrs with
      | none => hk.hoistMatrixAddrs.isSome = false
      | some hs => hk.body.wfHoistSpec hs hk.smemTiles hk.hoistMatrixAddrs.isSome = true := by
    cases hHo : hk.hoistMatrixAddrs with
    | none => simp [hHo]
    | some hs =>
        rw [hHo] at hHoistOk
        simp only [Bool.and_eq_true] at hHoistOk
        simpa [hHo] using hHoistOk.2
  refine .seq _ _ hAbiWP fun bv1 hm1 => .mono
    (lowerHStmtRawAux_wgMatrix_refines_bvWgGStmtWP hk ptrs u32s hwf true hk.hoistMatrixAddrs.isSome
      hBodyWf hHoistWf hExecWP [] bv1 hm1) ?_
  intro bvF ⟨hstF, hmF, _, hqF⟩
  exact ⟨hstF, hmF.dropHoist, hqF⟩

/-- **Automated Schedule-Universal Multi-Wave Matrix Compiler Refinement (`BvWgExec`)**:
Given ONLY a high-level `HWgMatrixExecWP hk NW hk.body initHst Q` proof in `StrongIR`, automatically
proves that compiled ELF64 machine execution (`BvWgExec (compileKernel (lowerHKernel hk))`) satisfies
`Q` across ALL `NW!` workgroup interleavings and wave schedules! -/
theorem lowerHKernel_wgMatrix_refines_bvWgExec_wp {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∃ stF : BvWorkgroupState NW 32,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∃ hstF : HWgMatrixState NW,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (stF.waves w).vgprs l r = hstF.vregs w l r) ∧
        Q hstF := by
  let initBv := abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  have hRawWP : BvWgGStmtWP (lowerHKernelRaw hk) initBv
      (fun bvF => ∃ hstF, HWgMatrixMatchesBv hk NW ptrs u32s hstF bvF ∧ Q hstF) :=
    lowerHKernelRaw_wgMatrix_bvWgGStmtWP hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hExecWP
  have hSyncedWP : BvWgGStmtWP (insertAutoSync hk.arch (lowerHKernelRaw hk)) initBv
      (fun bvF => ∃ hstF, HWgMatrixMatchesBv hk NW ptrs u32s hstF bvF ∧ Q hstF) :=
    insertAutoSync_preserves_bvWgExec hk.arch hRawWP
  have hWg := bvWgGStmtWP_implies_bvWgExec (lowerHKernel hk) initBv hSyncedWP
  rcases hWg with ⟨stF, hExecWg, hstF, hmF, hqF⟩
  have hComp : vk.compiled = compileKernel (lowerHKernel hk) := by
    simp only [VerifiedKernel.compiled, hVk]
  have hAbiEq : vk.kernel.abi = buildAbiConfig hk := by
    simp [hVk, lowerHKernel]
  have hExecFinal : BvWgExec vk.compiled
      (abiInitBvWorkgroupState NW 32 vk.kernel.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF := by
    simpa [hComp, hAbiEq] using hExecWg
  exact ⟨stF, hExecFinal, hstF, hmF.hbm_eq, hmF.lds_eq, hmF.vregs_eq, hqF⟩


/-- Negative barrier-discipline witness: omitting `.syncThreads` between `stageToSmem` and
`loadFromSmem` on the same `(smemId, stageIdx)` is rejected by `checkBarrierDiscipline` and
therefore rejected by `HKernel.wfForWgMatrixRefinement`. -/
def missingSyncThreadsTestStmt : HStmt :=
  .seq (.stageToSmem 0 (.vec 0 4) 0 .b128)
       (.loadFromSmem (.vec 18 8) 0 0 .b128 (.waveRow 1 2 0))

omit [OpLean.Lang.HwFp] in
theorem missingSyncThreads_fails_barrierDiscipline :
    missingSyncThreadsTestStmt.checkBarrierDiscipline = false := by
  decide

def restoredSyncThreadsTestStmt : HStmt :=
  .seq (.stageToSmem 0 (.vec 0 4) 0 .b128)
    (.seq .syncThreads
      (.loadFromSmem (.vec 18 8) 0 0 .b128 (.waveRow 1 2 0)))

omit [OpLean.Lang.HwFp] in
theorem restoredSyncThreads_passes_barrierDiscipline :
    restoredSyncThreadsTestStmt.checkBarrierDiscipline = true := by
  decide

end OpLean.High
