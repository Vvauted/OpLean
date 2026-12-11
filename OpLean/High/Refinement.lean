/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.Lowering
public import OpLean.High.Const32
public import OpLean.Lang.BitVecMachineSem
public import OpLean.Lang.WorkgroupSem
public import OpLean.Lang.Tactic

/-!
# Automated High-to-Low Bit-Exact Functional Refinement (`OpLean.High.Refinement`)

Closes the end-to-end semantic proof gap between strong high-level `StrongIR` kernels and bit-exact
`BitVec 32/64` + IEEE-754 hardware CFG execution (`BvCfgExec` / `BvWgExec` on compiled
ELF64 `.co` programs):

1. **Structured Machine Semantics & Sync Wait-Elision (`insertAutoSync_preserves_bvExec`,
   `insertAutoSync_preserves_bvWgExec`)**:
   Proves once and for all that every `s_waitcnt` / `s_waitcnt_vscnt` inserted by `insertAutoSync`
   preserves bit-exact `BvWaveState W` and schedule-universal `BvWorkgroupState NW W` semantics,
   lowering directly to `BvCfgExec` / `BvWgExec`.
2. **Generalized Multi-Wave Butterfly Math (`bSumNat`, `bSumNat_eq_range_sum`,
   `butterflyFloat_eq_nat`)**:
   Establishes exact `2 ^ stages`-thread XOR-butterfly equivalence for arbitrary power-of-two CTAs
   over both `BitVec 32` addition (`sumU32`) and IEEE-754 `natToF32Bits` (`v_fma_f32` via `f32Fma_nat`).
3. **Automated Compiler Refinement (`lowerHKernel_refines_bvCfgExec`,
   `lowerHKernel_refines_bvWgExec`)**:
   Authors prove high-level properties over clean logical `HExec` / `HWgExec` states (`hbm`, `lds`,
   `wgX`, tensor pointers `ptrs`, `u32s`, logical `TileReg`s); the compiler discharges the AMDHSA
   kernarg prologue, N-D byte-address arithmetic (`emitGlobalTileAddr`), LDS butterfly reduction
   (`emitButterflyReduce`), `insertAutoSync`, and `compileKernel` CFG execution automatically.
-/

@[expose] public section

namespace OpLean.High

open OpLean
open OpLean.Lang
open OpLean.AMDGPU
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Structured Single-Wave `GStmt` Semantics & Sync Wait-Elision
-- ===========================================================================

/-- Weakest-precondition structured operational semantics for `GStmt` over `BvWaveState W`,
independent of basic-block numbering so `insertAutoSync` wait insertion is completely transparent. -/
inductive BvGStmtWP {W : Nat} : GStmt → BvWaveState W → (BvWaveState W → Prop) → Prop where
  | skip (st : BvWaveState W) {Q : BvWaveState W → Prop} (h : Q st) :
      BvGStmtWP .skip st Q
  | comment (tag : String) (st : BvWaveState W) {Q : BvWaveState W → Prop} (h : Q st) :
      BvGStmtWP (.comment tag) st Q
  | waitVm (k : Nat) (st : BvWaveState W) {Q : BvWaveState W → Prop} (h : Q st) :
      BvGStmtWP (.waitVm k) st Q
  | waitLgkm (k : Nat) (st : BvWaveState W) {Q : BvWaveState W → Prop} (h : Q st) :
      BvGStmtWP (.waitLgkm k) st Q
  | waitBoth (vm lgkm : Nat) (st : BvWaveState W) {Q : BvWaveState W → Prop} (h : Q st) :
      BvGStmtWP (.waitBoth vm lgkm) st Q
  | waitVs (k : Nat) (st : BvWaveState W) {Q : BvWaveState W → Prop} (h : Q st) :
      BvGStmtWP (.waitVs k) st Q
  | barrier (st : BvWaveState W) {Q : BvWaveState W → Prop} (h : Q st) :
      BvGStmtWP .barrier st Q
  | atomic {s : GStmt} {op : SbOp} {ins : Cdna3Instr} (st : BvWaveState W)
      {Q : BvWaveState W → Prop} :
      s.atomicSbOp? = some op →
      compileAtomicInstr? s = some ins →
      Q (execBvInstr ins st) →
      BvGStmtWP s st Q
  | mono {s : GStmt} {st : BvWaveState W} {P Q : BvWaveState W → Prop} :
      BvGStmtWP s st P → (∀ st', P st' → Q st') → BvGStmtWP s st Q
  | seq {s₁ s₂ : GStmt} {st : BvWaveState W} (P Q : BvWaveState W → Prop) :
      BvGStmtWP s₁ st P →
      (∀ st₁, P st₁ → BvGStmtWP s₂ st₁ Q) →
      BvGStmtWP (.seq s₁ s₂) st Q
  | ctaGrid {tag : String} {nc : GDimExpr} {waves : Nat} {body : GStmt}
      {st : BvWaveState W} {Q : BvWaveState W → Prop} :
      BvGStmtWP body st Q →
      BvGStmtWP (.ctaGrid tag nc waves body) st Q
  | call {nm : String} {body : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop} :
      BvGStmtWP body st Q →
      BvGStmtWP (.call nm body) st Q
  | ifScalar_true {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWaveState W} {Q : BvWaveState W → Prop} :
      st.sgprs cond ≠ 0#32 →
      BvGStmtWP t { st with scc := true } Q →
      BvGStmtWP (.ifScalar tag cond t e) st Q
  | ifScalar_false {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWaveState W} {Q : BvWaveState W → Prop} :
      st.sgprs cond = 0#32 →
      BvGStmtWP e { st with scc := false } Q →
      BvGStmtWP (.ifScalar tag cond t e) st Q
  | predSplit_true {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWaveState W} {Q : BvWaveState W → Prop} :
      st.sgprs cond ≠ 0#32 →
      BvGStmtWP t { st with scc := true } Q →
      BvGStmtWP (.predSplit tag cond t e) st Q
  | predSplit_false {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWaveState W} {Q : BvWaveState W → Prop} :
      st.sgprs cond = 0#32 →
      BvGStmtWP e { st with scc := false } Q →
      BvGStmtWP (.predSplit tag cond t e) st Q
  | forRange {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
      (Inv : Nat → BvWaveState W → Prop) (n : Nat)
      {st₀ : BvWaveState W} {Q : BvWaveState W → Prop} :
      Inv 0 st₀ →
      (∀ i < n, ∀ st, Inv i st → st.sgprs iter < st.sgprs lim) →
      (∀ i < n, ∀ st, Inv i st →
        BvGStmtWP body { st with scc := true }
          (fun st' => Inv (i + 1) (execBvInstr (.sAddImm1U32 iter iter) st'))) →
      (∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim ∧ Q { st with scc := false }) →
      BvGStmtWP (.forRange tag iter lim trips body) st₀ Q
  | pingPong {tag : String} {iter lim : Nat} {halfTrips : GDimExpr}
      {prolog p0 p1 epilog : GStmt}
      (Inv : Nat → BvWaveState W → Prop) (Mid : Nat → BvWaveState W → Prop) (n : Nat)
      {st₀ : BvWaveState W} {Q : BvWaveState W → Prop} :
      BvGStmtWP prolog st₀ (Inv 0) →
      (∀ i < n, ∀ st, Inv i st → st.sgprs iter < st.sgprs lim) →
      (∀ i < n, ∀ st, Inv i st → BvGStmtWP p0 { st with scc := true } (Mid i)) →
      (∀ i < n, ∀ st stM, Inv i st → Mid i stM →
        BvGStmtWP p1 stM (fun stN =>
          Inv (i + 1) (execBvInstr (.sAddImm1U32 iter iter) stN))) →
      (∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim) →
      (∀ stN, Inv n stN → BvGStmtWP epilog { stN with scc := false } Q) →
      BvGStmtWP (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st₀ Q

theorem bvGStmtWP_waitOnly {W : Nat} {w : GStmt} (hw : isWaitOnlyStmt w = true)
    (st : BvWaveState W) {Q : BvWaveState W → Prop} (hq : Q st) :
    BvGStmtWP w st Q := by
  induction w generalizing Q with
  | skip => exact .skip st hq
  | waitVm k => exact .waitVm k st hq
  | waitLgkm k => exact .waitLgkm k st hq
  | waitBoth vm lg => exact .waitBoth vm lg st hq
  | waitVs k => exact .waitVs k st hq
  | seq a b iha ihb =>
      simp only [isWaitOnlyStmt, Bool.and_eq_true] at hw
      exact .seq (fun st₁ => st₁ = st) Q (iha hw.1 rfl) (fun st₁ h1 => h1 ▸ ihb hw.2 hq)
  | _ => simp [isWaitOnlyStmt] at hw

private theorem bvGStmtWP_skip_inv {W : Nat} {s : GStmt} {st : BvWaveState W}
    {Q : BvWaveState W → Prop} (h : BvGStmtWP s st Q) (hs : s = .skip) : Q st := by
  induction h with
  | skip _ hq => exact hq
  | atomic _ hop => subst hs; simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
  | mono _ hImpl ih => exact hImpl _ (ih hs)
  | _ => cases hs

theorem bvGStmtWP_wrapSeq {W : Nat} {a b : GStmt} {st : BvWaveState W}
    (P Q : BvWaveState W → Prop)
    (ha : BvGStmtWP a st P) (hb : ∀ st₁, P st₁ → BvGStmtWP b st₁ Q) :
    BvGStmtWP (wrapSeq a b) st Q := by
  cases a with
  | skip =>
      exact hb st (bvGStmtWP_skip_inv ha rfl)
  | _ =>
      cases b with
      | skip =>
          dsimp only [wrapSeq]
          exact .mono ha (fun st₁ hp => bvGStmtWP_skip_inv (hb st₁ hp) rfl)
      | _ =>
          exact .seq P Q ha hb

theorem bvGStmtWP_wrapSeq_wait_left {W : Nat} {w s : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (hs : BvGStmtWP s st Q) :
    BvGStmtWP (wrapSeq w s) st Q :=
  bvGStmtWP_wrapSeq (fun st₁ => st₁ = st) Q (bvGStmtWP_waitOnly hw st rfl) (fun st₁ h1 => h1 ▸ hs)

theorem bvGStmtWP_wrapSeq_wait_right {W : Nat} {s w : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWaveState W} {Q : BvWaveState W → Prop} (hs : BvGStmtWP s st Q) :
    BvGStmtWP (wrapSeq s w) st Q :=
  bvGStmtWP_wrapSeq Q Q hs (fun st₁ hq => bvGStmtWP_waitOnly hw st₁ hq)

/-- Compositional soundness of `BvGStmtWP` into compiled CFG execution `RoofBvWP`. -/
theorem bvGStmtWP_implies_roofBvWP {W : Nat} (prog : Cdna3Program) (base exitId : Nat)
    {s : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : BvGStmtWP s st Q) :
    RoofBvWP prog base exitId s st Q := by
  induction h generalizing base exitId with
  | skip st hq =>
      intro hm; exact ⟨st, compileStmtAux_bv_steps_skip hm st, hq⟩
  | comment tag st hq =>
      intro hm; exact ⟨st, compileStmtAux_bv_steps_comment hm st, hq⟩
  | waitVm k st hq =>
      intro hm
      exact ⟨st, by simpa [execBvInstr] using
        compileStmtAux_bv_steps_atomicInstr (s := .waitVm k) rfl rfl hm st, hq⟩
  | waitLgkm k st hq =>
      intro hm
      exact ⟨st, by simpa [execBvInstr] using
        compileStmtAux_bv_steps_atomicInstr (s := .waitLgkm k) rfl rfl hm st, hq⟩
  | waitBoth vm lg st hq =>
      intro hm
      exact ⟨st, by simpa [execBvInstr] using
        compileStmtAux_bv_steps_atomicInstr (s := .waitBoth vm lg) rfl rfl hm st, hq⟩
  | waitVs k st hq =>
      intro hm
      exact ⟨st, by simpa [execBvInstr] using
        compileStmtAux_bv_steps_atomicInstr (s := .waitVs k) rfl rfl hm st, hq⟩
  | barrier st hq =>
      intro hm
      exact ⟨st, by simpa [execBvInstr] using
        compileStmtAux_bv_steps_atomicInstr (s := .barrier) rfl rfl hm st, hq⟩
  | atomic st hop hins hq =>
      intro hm; exact ⟨_, compileStmtAux_bv_steps_atomicInstr hop hins hm st, hq⟩
  | mono _ hImpl ih =>
      intro hm
      obtain ⟨stF, hsteps, hp⟩ := ih base exitId hm
      exact ⟨stF, hsteps, hImpl stF hp⟩
  | seq P Q _ _ ih1 ih2 =>
      intro hm
      simp only [compileStmtAux] at hm
      have hm₁ := hm.append_left
      have hm₂ := hm.append_right
      rw [compileStmtAux_length] at hm₂
      obtain ⟨st₁, hs₁, hp₁⟩ := ih1 base (base + compileStmtLen _) hm₁
      obtain ⟨stF, hs₂, hq⟩ := ih2 st₁ hp₁ (base + compileStmtLen _) exitId hm₂
      exact ⟨stF, hs₁.trans hs₂, hq⟩
  | ctaGrid _ ih =>
      intro hm; exact ih base exitId hm
  | call _ ih =>
      intro hm; exact ih base exitId hm
  | ifScalar_true hcond _ iht =>
      intro hm
      obtain ⟨stF, hsteps, hq⟩ := iht (base + 1) exitId hm.tail.append_left
      exact ⟨stF, compileStmtAux_bv_steps_ifScalar_true hm hcond (fun _ => hsteps), hq⟩
  | ifScalar_false hcond _ ihe =>
      intro hm
      have hmE := hm.tail.append_right
      rw [compileStmtAux_length] at hmE
      obtain ⟨stF, hsteps, hq⟩ := ihe (base + 1 + compileStmtLen _) exitId hmE
      exact ⟨stF, compileStmtAux_bv_steps_ifScalar_false hm hcond (fun _ => hsteps), hq⟩
  | predSplit_true hcond _ iht =>
      intro hm
      obtain ⟨stF, hsteps, hq⟩ := iht (base + 1) exitId hm.tail.append_left
      exact ⟨stF, compileStmtAux_bv_steps_predSplit_true hm hcond (fun _ => hsteps), hq⟩
  | predSplit_false hcond _ ihe =>
      intro hm
      have hmE := hm.tail.append_right
      rw [compileStmtAux_length] at hmE
      obtain ⟨stF, hsteps, hq⟩ := ihe (base + 1 + compileStmtLen _) exitId hmE
      exact ⟨stF, compileStmtAux_bv_steps_predSplit_false hm hcond (fun _ => hsteps), hq⟩
  | forRange Inv n hInit hCond _ hDone ih =>
      intro hm
      have hmBody := hm.tail.append_left
      obtain ⟨stOut, hInvOut, hLoop⟩ :=
        compileStmtAux_bv_steps_forRange hm Inv n _ hInit
          (fun i hi st hInv => by
            refine ⟨hCond i hi st hInv, ?_⟩
            obtain ⟨st', hSteps', hInv'⟩ :=
              ih i hi st hInv (base + 1) (base + 1 + compileStmtLen _) hmBody
            exact ⟨st', fun _ => hSteps', hInv'⟩)
          (fun st hInv => (hDone st hInv).1)
      exact ⟨{ stOut with scc := false }, hLoop, (hDone stOut hInvOut).2⟩
  | pingPong Inv Mid n hPr hCond _ _ hDone hEp ihPr ih0 ih1 ihEp =>
      intro hm
      refine compileStmtAux_bv_steps_pingPong hm Inv n _
        (fun hmPr => ihPr base (base + compileStmtLen _) hmPr)
        (fun i hi st hInv => by
          refine ⟨hCond i hi st hInv, fun hm0 hm1 => ?_⟩
          obtain ⟨stM, hSteps0, hMid⟩ :=
            ih0 i hi st hInv (base + compileStmtLen _ + 1)
              (base + compileStmtLen _ + 1 + compileStmtLen _) hm0
          obtain ⟨stN, hSteps1, hNext⟩ :=
            ih1 i hi st stM hInv hMid (base + compileStmtLen _ + 1 + compileStmtLen _)
              (base + compileStmtLen _ + 1 + compileStmtLen _ + compileStmtLen _) hm1
          exact ⟨stM, stN, hSteps0, hSteps1, hNext⟩)
        hDone
        (fun stN hInvN hmEp => ihEp stN hInvN
          (base + compileStmtLen _ + 1 + compileStmtLen _ + compileStmtLen _ + 1) exitId hmEp)

theorem bvGStmtWP_implies_bvCfgExec {W : Nat} (k : GKernel) (st₀ : BvWaveState W)
    {Q : BvWaveState W → Prop} (h : BvGStmtWP k.body st₀ Q) :
    ∃ stF, BvCfgExec (compileKernel k) st₀ stF ∧ Q stF :=
  compileKernel_bv_exec_of_exists k st₀ (bvGStmtWP_implies_roofBvWP (compileKernel k) 0 _ h)

omit [OpLean.Lang.HwFp] in
private lemma insertAutoSyncAux_atomic (arch : String) (sb : AbsScoreboard) {s : GStmt} {op : SbOp}
    (hop : s.atomicSbOp? = some op) :
    ∃ w, isWaitOnlyStmt w = true ∧ (insertAutoSyncAux arch sb s).1 = wrapSeq w s := by
  cases s with
  | letScalar _ mop _ _ =>
      cases mop <;> dsimp only [insertAutoSyncAux, GStmt.atomicSbOpFor?] <;>
        exact ⟨_, minimalWaitForOp_isWait _ _, rfl⟩
  | globalStore _ _ _ _ _ _ _ | hbmStore _ _ _ _ _ _ _ =>
      by_cases ha : arch == "gfx1100" <;>
        (simp only [insertAutoSyncAux, GStmt.atomicSbOpFor?, ha, ↓reduceIte, Bool.false_eq_true]
         exact ⟨_, minimalWaitForOp_isWait _ _, rfl⟩)
  | sLoad _ _ _ _ | valu _ _ _ _ | valuOp _ _ _ _ | mfma _ _ _ _ _ _ _ _
  | wmma _ _ _ _ _ _ _ _ | hbmLoad _ _ _ _ _ _ _ | hbmLoadToLds _ _ _ _ _ _ _
  | globalLoad _ _ _ _ _ _ _ | ldsRead _ _ _ _ _ _
  | ldsWrite _ _ _ _ _ _ | dsSwizzle _ _ _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier =>
      dsimp only [insertAutoSyncAux, GStmt.atomicSbOpFor?]
      exact ⟨_, minimalWaitForOp_isWait _ _, rfl⟩
  | _ => simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop

/-- Auxiliary preservation of `BvGStmtWP` through `insertAutoSyncAux`. -/
theorem insertAutoSyncAux_preserves_bvGStmtWP {W : Nat} (arch : String)
    {s : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : BvGStmtWP s st Q) :
    ∀ sb, BvGStmtWP (insertAutoSyncAux arch sb s).1 st Q := by
  induction h with
  | skip st hq => intro sb; exact .skip st hq
  | comment tag st hq => intro sb; exact .comment tag st hq
  | waitVm k st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitVm k) rfl
      rw [heq]; exact bvGStmtWP_wrapSeq_wait_left hw (.waitVm k st hq)
  | waitLgkm k st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitLgkm k) rfl
      rw [heq]; exact bvGStmtWP_wrapSeq_wait_left hw (.waitLgkm k st hq)
  | waitBoth vm lg st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitBoth vm lg) rfl
      rw [heq]; exact bvGStmtWP_wrapSeq_wait_left hw (.waitBoth vm lg st hq)
  | waitVs k st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitVs k) rfl
      rw [heq]; exact bvGStmtWP_wrapSeq_wait_left hw (.waitVs k st hq)
  | barrier st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .barrier) rfl
      rw [heq]; exact bvGStmtWP_wrapSeq_wait_left hw (.barrier st hq)
  | @atomic s op ins st Q hop hins hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb hop
      rw [heq]
      exact bvGStmtWP_wrapSeq_wait_left hw (.atomic st hop hins hq)
  | mono _ hImpl ih =>
      intro sb; exact .mono (ih sb) hImpl
  | seq P Q _ _ ih1 ih2 =>
      intro sb
      dsimp only [insertAutoSyncAux]
      exact bvGStmtWP_wrapSeq P Q (ih1 sb)
        (fun st₁ hp => ih2 st₁ hp (insertAutoSyncAux arch sb _).2)
  | ctaGrid _ ih =>
      intro sb; exact .ctaGrid (ih sb)
  | call _ ih =>
      intro sb; exact .call (ih sb)
  | @ifScalar_true _ cond _ _ _ _ hcond _ iht =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sb0 := (drainIfPending [2000 + cond] sb).2
      exact bvGStmtWP_wrapSeq_wait_left (drainIfPending_isWait _ _) (.ifScalar_true hcond (iht sb0))
  | @ifScalar_false _ cond _ _ _ _ hcond _ ihe =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sb0 := (drainIfPending [2000 + cond] sb).2
      exact bvGStmtWP_wrapSeq_wait_left (drainIfPending_isWait _ _) (.ifScalar_false hcond (ihe sb0))
  | @predSplit_true _ cond _ _ _ _ hcond _ iht =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sb0 := (drainIfPending [2000 + cond] sb).2
      exact bvGStmtWP_wrapSeq_wait_left (drainIfPending_isWait _ _) (.predSplit_true hcond (iht sb0))
  | @predSplit_false _ cond _ _ _ _ hcond _ ihe =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sb0 := (drainIfPending [2000 + cond] sb).2
      exact bvGStmtWP_wrapSeq_wait_left (drainIfPending_isWait _ _) (.predSplit_false hcond (ihe sb0))
  | forRange Inv n hInit hCond _ hDone ih =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sbEntry := (drainAllWait sb).2
      refine bvGStmtWP_wrapSeq_wait_left (drainAllWait_isWait sb) ?_
      exact .forRange Inv n hInit hCond
        (fun i hi st hInv =>
          bvGStmtWP_wrapSeq_wait_right (drainAllWait_isWait _) (ih i hi st hInv sbEntry))
        hDone
  | @pingPong _ iter lim _ prolog p0 p1 _ Inv Mid n _ _ hPr hCond _ _ hDone hEp ihPr ih0 ih1 ihEp =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let inv0 := (insertAutoSyncAux arch sb prolog).2
      let inv0' := (drainIfPending [2000 + iter, 2000 + lim] inv0).2
      let inv1 := (insertAutoSyncAux arch inv0' p0).2
      let inv1' := (drainIfPending [2000 + iter] inv1).2
      exact .pingPong Inv Mid n
        (bvGStmtWP_wrapSeq_wait_right (drainIfPending_isWait _ _) (ihPr sb))
        hCond
        (fun i hi st hInv =>
          bvGStmtWP_wrapSeq_wait_right (drainIfPending_isWait _ _) (ih0 i hi st hInv inv0'))
        (fun i hi st stM hInv hMid =>
          bvGStmtWP_wrapSeq_wait_right (pingPongBackEdgeWait_isWait _ _) (ih1 i hi st stM hInv hMid inv1'))
        hDone
        (fun stN hInvN => ihEp stN hInvN inv0')

/-- **Zero-Overhead Single-Wave Sync Preservation (`insertAutoSync_preserves_bvExec`)**:
Inserting minimal `s_waitcnt` synchronization waits preserves exact `BitVec 32/64` CFG execution! -/
theorem insertAutoSync_preserves_bvExec {W : Nat} (arch : String)
    {s : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : BvGStmtWP s st Q) :
    BvGStmtWP (insertAutoSync arch s) st Q := by
  unfold insertAutoSync
  exact bvGStmtWP_wrapSeq_wait_right (drainAllWait_isWait _)
    (insertAutoSyncAux_preserves_bvGStmtWP arch h emptyAbs)

theorem insertAutoSync_bvCfgExec {W : Nat} (k : GKernel) (st₀ : BvWaveState W)
    {Q : BvWaveState W → Prop} (h : BvGStmtWP k.body st₀ Q) :
    ∃ stF, BvCfgExec (compileKernel { k with body := insertAutoSync k.arch k.body }) st₀ stF ∧ Q stF :=
  bvGStmtWP_implies_bvCfgExec { k with body := insertAutoSync k.arch k.body } st₀
    (insertAutoSync_preserves_bvExec k.arch h)

-- ===========================================================================
-- 2. Structured Multi-Wave Workgroup Semantics & Sync Wait-Elision
-- ===========================================================================

/-- Schedule-universal workgroup semantics (`BvWorkgroupState NW W`), independent of basic-block IDs
and wait-free by design so `insertAutoSync` preserves every proof across all `NW!` wave schedules. -/
inductive BvWgGStmtWP {NW W : Nat} :
    GStmt → BvWorkgroupState NW W → (BvWorkgroupState NW W → Prop) → Prop where
  | skip (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
      BvWgGStmtWP .skip st Q
  | comment (tag : String) (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
      BvWgGStmtWP (.comment tag) st Q
  | waitVm (k : Nat) (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
      BvWgGStmtWP (.waitVm k) st Q
  | waitLgkm (k : Nat) (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
      BvWgGStmtWP (.waitLgkm k) st Q
  | waitBoth (vm lgkm : Nat) (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
      BvWgGStmtWP (.waitBoth vm lgkm) st Q
  | waitVs (k : Nat) (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
      BvWgGStmtWP (.waitVs k) st Q
  | barrier (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
      BvWgGStmtWP .barrier st Q
  | readOnlyAtomic {s : GStmt} {op : SbOp} {ins : Cdna3Instr}
      (st : BvWorkgroupState NW W) (P : Fin NW → BvWaveState W → Prop)
      {Q : BvWorkgroupState NW W → Prop} :
      s.atomicSbOp? = some op →
      compileAtomicInstr? s = some ins →
      (∀ w : Fin NW,
        BvGStmtWP s (waveView st w) (fun ws => P w ws ∧ ws.hbm = st.hbm ∧ ws.lds = st.lds)) →
      (∀ stepOut : Fin NW → BvWaveState W,
        (∀ w, P w (stepOut w)) → (∀ w, (stepOut w).hbm = st.hbm) → (∀ w, (stepOut w).lds = st.lds) →
        Q { st with waves := fun w => privOfWaveState (stepOut w) }) →
      BvWgGStmtWP s st Q
  | ldsWriteAtomic {s : GStmt} {op : SbOp} {ins : Cdna3Instr}
      (st : BvWorkgroupState NW W)
      (OwnedLds : Fin NW → Nat → Prop)
      (privOut : Fin NW → BvWavePriv W)
      (ldsOut : Fin NW → Nat → BitVec 32)
      {Q : BvWorkgroupState NW W → Prop} :
      s.atomicSbOp? = some op →
      compileAtomicInstr? s = some ins →
      (∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a) →
      (∀ (w : Fin NW) (ldsCur : Nat → BitVec 32),
        (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ldsCur a = st.lds a) →
        BvGStmtWP s { waveView st w with lds := ldsCur } (fun ws' =>
          ws'.hbm = st.hbm ∧
          (∀ a, ¬ OwnedLds w a → ws'.lds a = ldsCur a) ∧
          privOfWaveState ws' = privOut w ∧
          (∀ a, OwnedLds w a → ws'.lds a = ldsOut w a))) →
      (∀ outLds : Nat → BitVec 32,
        (∀ w a, OwnedLds w a → outLds a = ldsOut w a) →
        (∀ a, (∀ w : Fin NW, ¬ OwnedLds w a) → outLds a = st.lds a) →
        Q { hbm := st.hbm, lds := outLds, kernarg := st.kernarg, waves := privOut }) →
      BvWgGStmtWP s st Q
  | hbmWriteAtomic {s : GStmt} {op : SbOp} {ins : Cdna3Instr}
      (st : BvWorkgroupState NW W)
      (OwnedHbm : Fin NW → BitVec 64 → Prop)
      (privOut : Fin NW → BvWavePriv W)
      (hbmOut : Fin NW → BitVec 64 → BitVec 32)
      {Q : BvWorkgroupState NW W → Prop} :
      s.atomicSbOp? = some op →
      compileAtomicInstr? s = some ins →
      (∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a) →
      (∀ (w : Fin NW) (hbmCur : BitVec 64 → BitVec 32),
        (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → hbmCur a = st.hbm a) →
        BvGStmtWP s { waveView st w with hbm := hbmCur } (fun ws' =>
          ws'.lds = st.lds ∧
          (∀ a, ¬ OwnedHbm w a → ws'.hbm a = hbmCur a) ∧
          privOfWaveState ws' = privOut w ∧
          (∀ a, OwnedHbm w a → ws'.hbm a = hbmOut w a))) →
      (∀ outHbm : BitVec 64 → BitVec 32,
        (∀ w a, OwnedHbm w a → outHbm a = hbmOut w a) →
        (∀ a, (∀ w : Fin NW, ¬ OwnedHbm w a) → outHbm a = st.hbm a) →
        Q { hbm := outHbm, lds := st.lds, kernarg := st.kernarg, waves := privOut }) →
      BvWgGStmtWP s st Q
  | mono {s : GStmt} {st : BvWorkgroupState NW W} {P Q : BvWorkgroupState NW W → Prop} :
      BvWgGStmtWP s st P → (∀ st', P st' → Q st') → BvWgGStmtWP s st Q
  | seq {s₁ s₂ : GStmt} {st : BvWorkgroupState NW W} (P Q : BvWorkgroupState NW W → Prop) :
      BvWgGStmtWP s₁ st P →
      (∀ st₁, P st₁ → BvWgGStmtWP s₂ st₁ Q) →
      BvWgGStmtWP (.seq s₁ s₂) st Q
  | ctaGrid {tag : String} {nc : GDimExpr} {waves : Nat} {body : GStmt}
      {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} :
      BvWgGStmtWP body st Q →
      BvWgGStmtWP (.ctaGrid tag nc waves body) st Q
  | call {nm : String} {body : GStmt} {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} :
      BvWgGStmtWP body st Q →
      BvWgGStmtWP (.call nm body) st Q
  | ifScalar_true {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} :
      (∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32) →
      BvWgGStmtWP t (setAllWavesScc st true) Q →
      BvWgGStmtWP (.ifScalar tag cond t e) st Q
  | ifScalar_false {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} :
      (∀ w : Fin NW, (st.waves w).sgprs cond = 0#32) →
      BvWgGStmtWP e (setAllWavesScc st false) Q →
      BvWgGStmtWP (.ifScalar tag cond t e) st Q
  | forRange {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
      (Inv : Nat → BvWorkgroupState NW W → Prop) (n : Nat)
      {st₀ : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} :
      Inv 0 st₀ →
      (∀ i < n, ∀ st, Inv i st → ∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) →
      (∀ i < n, ∀ st, Inv i st →
        BvWgGStmtWP body (setAllWavesScc st true)
          (fun st' => Inv (i + 1) (bumpAllWavesIter st' iter))) →
      (∀ st, Inv n st →
        (∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
        Q (setAllWavesScc st false)) →
      BvWgGStmtWP (.forRange tag iter lim trips body) st₀ Q
  | pingPong {tag : String} {iter lim : Nat} {halfTrips : GDimExpr}
      {prolog p0 p1 epilog : GStmt}
      (Inv : Nat → BvWorkgroupState NW W → Prop) (Mid : Nat → BvWorkgroupState NW W → Prop) (n : Nat)
      {st₀ : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} :
      BvWgGStmtWP prolog st₀ (Inv 0) →
      (∀ i < n, ∀ st, Inv i st → ∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) →
      (∀ i < n, ∀ st, Inv i st → BvWgGStmtWP p0 (setAllWavesScc st true) (Mid i)) →
      (∀ i < n, ∀ st stM, Inv i st → Mid i stM →
        BvWgGStmtWP p1 stM (fun stN => Inv (i + 1) (bumpAllWavesIter stN iter))) →
      (∀ st, Inv n st → ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) →
      (∀ stN, Inv n stN → BvWgGStmtWP epilog (setAllWavesScc stN false) Q) →
      BvWgGStmtWP (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st₀ Q

/-- One straight-line read-only atomic statement as a single-wave `BvGStmtWP` step. -/
theorem bvGStmtWP_lift_ro_atom {W : Nat} (s : GStmt) (hro : IsStraightRO s = true)
    (hns : ∀ a b, s ≠ .seq a b) (hnsk : s ≠ .skip)
    (hExec : ∀ st : BvWaveState W, ∀ ins, compileAtomicInstr? s = some ins →
      execStraightRO s st = execBvInstr ins st)
    (st : BvWaveState W) :
    BvGStmtWP s st (fun stF => stF = execStraightRO s st) := by
  obtain ⟨_, ins, hop, hins, _⟩ := isStraightRO_atomic_spec (W := W) s hro hns hnsk
  exact .atomic st hop hins (hExec st ins hins).symm

/-- Lift ANY straight-line read-only `GStmt` into the single-wave `BvGStmtWP`. -/
theorem bvGStmtWP_lift_ro {W : Nat} :
    ∀ {s : GStmt} (_ : IsStraightRO s = true) (st : BvWaveState W),
      BvGStmtWP s st (fun stF => stF = execStraightRO s st)
  | .skip, _, st => .skip st rfl
  | .seq a b, hro, st => by
      simp only [IsStraightRO, Bool.and_eq_true] at hro
      refine .seq _ _ (bvGStmtWP_lift_ro hro.1 st) ?_
      intro st1 h1; subst h1
      exact bvGStmtWP_lift_ro hro.2 _
  | .letScalar a b c d, hro, st =>
      bvGStmtWP_lift_ro_atom (.letScalar a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .sLoad a b c d, hro, st =>
      bvGStmtWP_lift_ro_atom (.sLoad a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .valu a b c d, hro, st =>
      bvGStmtWP_lift_ro_atom (.valu a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .valuOp a b c d, hro, st =>
      bvGStmtWP_lift_ro_atom (.valuOp a b c d) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .globalLoad a b c d e f g, hro, st =>
      bvGStmtWP_lift_ro_atom (.globalLoad a b c d e f g) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .ldsRead a b c d e f, hro, st =>
      bvGStmtWP_lift_ro_atom (.ldsRead a b c d e f) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .dsSwizzle a b c, hro, st =>
      bvGStmtWP_lift_ro_atom (.dsSwizzle a b c) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .wmma a b c d e f g h, hro, st =>
      bvGStmtWP_lift_ro_atom (.wmma a b c d e f g h) hro (fun _ _ h => nomatch h) (fun h => nomatch h)
        (fun _ _ hins => by simp [execStraightRO, hins]) st
  | .comment _, hro, _ | .mfma .., hro, _ | .hbmLoad .., hro, _ | .hbmLoadToLds .., hro, _
  | .hbmStore .., hro, _ | .globalStore .., hro, _ | .ldsWrite .., hro, _
  | .waitVm _, hro, _ | .waitLgkm _, hro, _ | .waitBoth .., hro, _ | .waitVs _, hro, _
  | .barrier, hro, _ | .ifScalar .., hro, _ | .predSplit .., hro, _
  | .forRange .., hro, _ | .pingPong .., hro, _ | .ctaGrid .., hro, _ | .call .., hro, _ => by
      simp [IsStraightRO] at hro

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

/-- `emitScalarMulConst` on one wave: `s[dst] = s[src] * imm` for ANY constant `imm`; only
`s[dst]`, `s38`, `s39` change. -/
theorem emitScalarMulConst_bvWP_any {W : Nat} (dst src imm : Nat) (st₀ : BvWaveState W)
    (hsrc38 : src ≠ 38) (hsrc39 : src ≠ 39) :
    BvGStmtWP (emitScalarMulConst dst src imm) st₀ (fun stF =>
      stF.hbm = st₀.hbm ∧ stF.lds = st₀.lds ∧ stF.kernarg = st₀.kernarg ∧ stF.vgprs = st₀.vgprs ∧
      stF.sgprs dst = st₀.sgprs src * BitVec.ofNat 32 imm ∧
      (∀ s, s ≠ dst → s ≠ 38 → s ≠ 39 → stF.sgprs s = st₀.sgprs s)) := by
  refine .mono (bvGStmtWP_lift_ro (emitScalarMulConst_straightRO dst src imm) st₀) ?_
  rintro _ rfl
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := exec_scalarMulConst st₀ dst src imm hsrc38 hsrc39
  exact ⟨e4, e5, e6, e3, e1, e2⟩

/-- `emitScalarMulConst` on every wave of a workgroup (read-only straight-line code). -/
theorem emitScalarMulConst_wgWP_any {NW W : Nat} (dst src imm : Nat) (st : BvWorkgroupState NW W)
    (hsrc38 : src ≠ 38) (hsrc39 : src ≠ 39) :
    BvWgGStmtWP (emitScalarMulConst dst src imm) st (fun stF =>
      stF.hbm = st.hbm ∧ stF.lds = st.lds ∧ stF.kernarg = st.kernarg ∧
      ∀ w : Fin NW, (stF.waves w).vgprs = (st.waves w).vgprs ∧
        (stF.waves w).sgprs dst = (st.waves w).sgprs src * BitVec.ofNat 32 imm ∧
        (∀ s, s ≠ dst → s ≠ 38 → s ≠ 39 → (stF.waves w).sgprs s = (st.waves w).sgprs s)) := by
  refine .mono (bvWgGStmtWP_lift_ro (emitScalarMulConst_straightRO dst src imm) st) ?_
  rintro _ rfl
  refine ⟨rfl, rfl, rfl, fun w => ?_⟩
  obtain ⟨e1, e2, e3, _⟩ := exec_scalarMulConst (waveView st w) dst src imm hsrc38 hsrc39
  exact ⟨e3, e1, e2⟩

theorem bvWgGStmtWP_waitOnly {NW W : Nat} {w : GStmt} (hw : isWaitOnlyStmt w = true)
    (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop} (hq : Q st) :
    BvWgGStmtWP w st Q := by
  induction w generalizing Q with
  | skip => exact .skip st hq
  | waitVm k => exact .waitVm k st hq
  | waitLgkm k => exact .waitLgkm k st hq
  | waitBoth vm lg => exact .waitBoth vm lg st hq
  | waitVs k => exact .waitVs k st hq
  | seq a b iha ihb =>
      simp only [isWaitOnlyStmt, Bool.and_eq_true] at hw
      exact .seq (fun st₁ => st₁ = st) Q (iha hw.1 rfl) (fun st₁ h1 => h1 ▸ ihb hw.2 hq)
  | _ => simp [isWaitOnlyStmt] at hw

private theorem bvWgGStmtWP_skip_inv {NW W : Nat} {s : GStmt} {st : BvWorkgroupState NW W}
    {Q : BvWorkgroupState NW W → Prop} (h : BvWgGStmtWP s st Q) (hs : s = .skip) : Q st := by
  induction h with
  | skip _ hq => exact hq
  | readOnlyAtomic _ _ hop _ _ _ => subst hs; simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
  | ldsWriteAtomic _ _ _ _ hop _ _ _ _ => subst hs; simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
  | hbmWriteAtomic _ _ _ _ hop _ _ _ _ => subst hs; simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
  | mono _ hImpl ih => exact hImpl _ (ih hs)
  | _ => cases hs

theorem bvWgGStmtWP_wrapSeq {NW W : Nat} {a b : GStmt} {st : BvWorkgroupState NW W}
    (P Q : BvWorkgroupState NW W → Prop)
    (ha : BvWgGStmtWP a st P) (hb : ∀ st₁, P st₁ → BvWgGStmtWP b st₁ Q) :
    BvWgGStmtWP (wrapSeq a b) st Q := by
  cases a with
  | skip =>
      exact hb st (bvWgGStmtWP_skip_inv ha rfl)
  | _ =>
      cases b with
      | skip =>
          dsimp only [wrapSeq]
          exact .mono ha (fun st₁ hp => bvWgGStmtWP_skip_inv (hb st₁ hp) rfl)
      | _ =>
          exact .seq P Q ha hb

theorem bvWgGStmtWP_wrapSeq_wait_left {NW W : Nat} {w s : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (hs : BvWgGStmtWP s st Q) :
    BvWgGStmtWP (wrapSeq w s) st Q :=
  bvWgGStmtWP_wrapSeq (fun st₁ => st₁ = st) Q (bvWgGStmtWP_waitOnly hw st rfl) (fun st₁ h1 => h1 ▸ hs)

theorem bvWgGStmtWP_wrapSeq_wait_right {NW W : Nat} {s w : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (hs : BvWgGStmtWP s st Q) :
    BvWgGStmtWP (wrapSeq s w) st Q :=
  bvWgGStmtWP_wrapSeq Q Q hs (fun st₁ hq => bvWgGStmtWP_waitOnly hw st₁ hq)

/-- Soundness of `BvWgGStmtWP` into schedule-universal multi-wave `RoofWgWP`. -/
theorem bvWgGStmtWP_implies_roofWgWP {NW W : Nat} (prog : Cdna3Program) (base exitId : Nat)
    {s : GStmt} {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (h : BvWgGStmtWP s st Q) :
    RoofWgWP prog base exitId s st Q := by
  induction h generalizing base exitId with
  | skip st hq => exact roofWgWP_skip hq
  | comment tag st hq => exact roofWgWP_comment hq
  | waitVm k st hq => exact roofWgWP_waitVm hq
  | waitLgkm k st hq => exact roofWgWP_waitLgkm hq
  | waitBoth vm lg st hq => exact roofWgWP_waitBoth hq
  | waitVs k st hq => exact roofWgWP_waitVs hq
  | barrier st hq => exact roofWgWP_barrier hq
  | readOnlyAtomic st P _ _ hWaves hPost =>
      exact roofWgWP_of_readOnly
        (fun w => bvGStmtWP_implies_roofBvWP prog base exitId (hWaves w)) hPost
  | ldsWriteAtomic st OwnedLds privOut ldsOut _ _ hDisj hWaves hPost =>
      exact roofWgWP_of_ldsWrite OwnedLds hDisj privOut ldsOut
        (fun w ldsCur hAg => bvGStmtWP_implies_roofBvWP prog base exitId (hWaves w ldsCur hAg))
        hPost
  | hbmWriteAtomic st OwnedHbm privOut hbmOut _ _ hDisj hWaves hPost =>
      exact roofWgWP_of_hbmWrite OwnedHbm hDisj privOut hbmOut
        (fun w hbmCur hAg => bvGStmtWP_implies_roofBvWP prog base exitId (hWaves w hbmCur hAg))
        hPost
  | mono _ hImpl ih =>
      exact roofWgWP_mono (ih base exitId) hImpl
  | seq P Q _ _ ih1 ih2 =>
      exact roofWgWP_seq (roofWgWP_mono (ih1 base (base + compileStmtLen _))
        (fun st₁ hp => ih2 st₁ hp (base + compileStmtLen _) exitId))
  | ctaGrid _ ih =>
      exact roofWgWP_ctaGrid (ih base exitId)
  | call _ ih =>
      exact roofWgWP_call (ih base exitId)
  | ifScalar_true hcond _ iht =>
      exact roofWgWP_ifScalar_true hcond (iht (base + 1) exitId)
  | ifScalar_false hcond _ ihe =>
      exact roofWgWP_ifScalar_false hcond (ihe (base + 1 + compileStmtLen _) exitId)
  | forRange Inv n hInit hCond _ hDone ih =>
      refine roofWgWP_forRange Inv n _ hInit
        (fun i hi st hInv => ⟨hCond i hi st hInv, ih i hi st hInv (base + 1) (base + 1 + compileStmtLen _)⟩)
        (fun st hInv => (hDone st hInv).1)
        (fun stN hInv => (hDone stN hInv).2)
  | pingPong Inv Mid n _ hCond _ _ hDone _ ihPr ih0 ih1 ihEp =>
      exact roofWgWP_pingPong Inv n _
        (ihPr base (base + compileStmtLen _))
        (fun i hi st hInv =>
          ⟨hCond i hi st hInv,
           roofWgWP_mono
             (ih0 i hi st hInv (base + compileStmtLen _ + 1)
               (base + compileStmtLen _ + 1 + compileStmtLen _))
             (fun stM hMid =>
               ih1 i hi st stM hInv hMid
                 (base + compileStmtLen _ + 1 + compileStmtLen _)
                 (base + compileStmtLen _ + 1 + compileStmtLen _ + compileStmtLen _))⟩)
        hDone
        (fun stN hInvN =>
          ihEp stN hInvN
            (base + compileStmtLen _ + 1 + compileStmtLen _ + compileStmtLen _ + 1) exitId)

theorem bvWgGStmtWP_implies_bvWgExec {NW W : Nat} (k : GKernel) (st₀ : BvWorkgroupState NW W)
    {Q : BvWorkgroupState NW W → Prop} (h : BvWgGStmtWP k.body st₀ Q) :
    ∃ stF, BvWgExec (compileKernel k) st₀ stF ∧ Q stF :=
  roofWgWP_init k st₀ (bvWgGStmtWP_implies_roofWgWP (compileKernel k) 0 _ h)

/-- Auxiliary preservation of `BvWgGStmtWP` through `insertAutoSyncAux`. -/
theorem insertAutoSyncAux_preserves_bvWgGStmtWP {NW W : Nat} (arch : String)
    {s : GStmt} {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (h : BvWgGStmtWP s st Q) :
    ∀ sb, BvWgGStmtWP (insertAutoSyncAux arch sb s).1 st Q := by
  induction h with
  | skip st hq => intro sb; exact .skip st hq
  | comment tag st hq => intro sb; exact .comment tag st hq
  | waitVm k st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitVm k) rfl
      rw [heq]; exact bvWgGStmtWP_wrapSeq_wait_left hw (.waitVm k st hq)
  | waitLgkm k st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitLgkm k) rfl
      rw [heq]; exact bvWgGStmtWP_wrapSeq_wait_left hw (.waitLgkm k st hq)
  | waitBoth vm lg st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitBoth vm lg) rfl
      rw [heq]; exact bvWgGStmtWP_wrapSeq_wait_left hw (.waitBoth vm lg st hq)
  | waitVs k st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .waitVs k) rfl
      rw [heq]; exact bvWgGStmtWP_wrapSeq_wait_left hw (.waitVs k st hq)
  | barrier st hq =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb (s := .barrier) rfl
      rw [heq]; exact bvWgGStmtWP_wrapSeq_wait_left hw (.barrier st hq)
  | @readOnlyAtomic s op ins st P Q hop hins hWaves hPost =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb hop
      rw [heq]
      exact bvWgGStmtWP_wrapSeq_wait_left hw (.readOnlyAtomic st P hop hins hWaves hPost)
  | @ldsWriteAtomic s op ins st OwnedLds privOut ldsOut Q hop hins hDisj hWaves hPost =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb hop
      rw [heq]
      exact bvWgGStmtWP_wrapSeq_wait_left hw
        (.ldsWriteAtomic st OwnedLds privOut ldsOut hop hins hDisj hWaves hPost)
  | @hbmWriteAtomic s op ins st OwnedHbm privOut hbmOut Q hop hins hDisj hWaves hPost =>
      intro sb
      obtain ⟨w, hw, heq⟩ := insertAutoSyncAux_atomic arch sb hop
      rw [heq]
      exact bvWgGStmtWP_wrapSeq_wait_left hw
        (.hbmWriteAtomic st OwnedHbm privOut hbmOut hop hins hDisj hWaves hPost)
  | mono _ hImpl ih =>
      intro sb; exact .mono (ih sb) hImpl
  | seq P Q _ _ ih1 ih2 =>
      intro sb
      dsimp only [insertAutoSyncAux]
      exact bvWgGStmtWP_wrapSeq P Q (ih1 sb)
        (fun st₁ hp => ih2 st₁ hp (insertAutoSyncAux arch sb _).2)
  | ctaGrid _ ih =>
      intro sb; exact .ctaGrid (ih sb)
  | call _ ih =>
      intro sb; exact .call (ih sb)
  | @ifScalar_true _ cond _ _ _ _ hcond _ iht =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sb0 := (drainIfPending [2000 + cond] sb).2
      exact bvWgGStmtWP_wrapSeq_wait_left (drainIfPending_isWait _ _) (.ifScalar_true hcond (iht sb0))
  | @ifScalar_false _ cond _ _ _ _ hcond _ ihe =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sb0 := (drainIfPending [2000 + cond] sb).2
      exact bvWgGStmtWP_wrapSeq_wait_left (drainIfPending_isWait _ _) (.ifScalar_false hcond (ihe sb0))
  | forRange Inv n hInit hCond _ hDone ih =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let sbEntry := (drainAllWait sb).2
      refine bvWgGStmtWP_wrapSeq_wait_left (drainAllWait_isWait sb) ?_
      exact .forRange Inv n hInit hCond
        (fun i hi st hInv =>
          bvWgGStmtWP_wrapSeq_wait_right (drainAllWait_isWait _) (ih i hi st hInv sbEntry))
        hDone
  | @pingPong _ iter lim _ prolog p0 p1 _ Inv Mid n _ _ _ hCond _ _ hDone _ ihPr ih0 ih1 ihEp =>
      intro sb
      dsimp only [insertAutoSyncAux]
      let inv0 := (insertAutoSyncAux arch sb prolog).2
      let inv0' := (drainIfPending [2000 + iter, 2000 + lim] inv0).2
      let inv1 := (insertAutoSyncAux arch inv0' p0).2
      let inv1' := (drainIfPending [2000 + iter] inv1).2
      exact .pingPong Inv Mid n
        (bvWgGStmtWP_wrapSeq_wait_right (drainIfPending_isWait _ _) (ihPr sb))
        hCond
        (fun i hi st hInv =>
          bvWgGStmtWP_wrapSeq_wait_right (drainIfPending_isWait _ _) (ih0 i hi st hInv inv0'))
        (fun i hi st stM hInv hMid =>
          bvWgGStmtWP_wrapSeq_wait_right (pingPongBackEdgeWait_isWait _ _) (ih1 i hi st stM hInv hMid inv1'))
        hDone
        (fun stN hInvN => ihEp stN hInvN inv0')

/-- **Schedule-Universal Multi-Wave Sync Wait-Elision (`insertAutoSync_preserves_bvWgExec`)**:
Wait insertion preserves exact workgroup HBM/LDS behavior across all `NW!` wave schedules! -/
theorem insertAutoSync_preserves_bvWgExec {NW W : Nat} (arch : String)
    {s : GStmt} {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (h : BvWgGStmtWP s st Q) :
    BvWgGStmtWP (insertAutoSync arch s) st Q := by
  unfold insertAutoSync
  exact bvWgGStmtWP_wrapSeq_wait_right (drainAllWait_isWait _)
    (insertAutoSyncAux_preserves_bvWgGStmtWP arch h emptyAbs)

theorem insertAutoSync_bvWgExec {NW W : Nat} (k : GKernel) (st₀ : BvWorkgroupState NW W)
    {Q : BvWorkgroupState NW W → Prop} (h : BvWgGStmtWP k.body st₀ Q) :
    ∃ stF, BvWgExec (compileKernel { k with body := insertAutoSync k.arch k.body }) st₀ stF ∧ Q stF :=
  bvWgGStmtWP_implies_bvWgExec { k with body := insertAutoSync k.arch k.body } st₀
    (insertAutoSync_preserves_bvWgExec k.arch h)

-- ===========================================================================
-- 3. Generalized `2 ^ stages` Butterfly Reduction Math (`Nat`, `BitVec 32`, FP32)
-- ===========================================================================

/-- Recursive `k`-stage XOR-butterfly reduction over `f : Nat → Nat`. -/
def bSumNat (f : Nat → Nat) : Nat → Nat → Nat
  | 0, t => f t
  | k + 1, t => bSumNat f k (t ^^^ 2 ^ k) + bSumNat f k t

/-- Hardware-faithful `BitVec 32` butterfly tree (for `.sumU32` or float `f32Add`). -/
def butterflyStepVal (kind : HReduceKind) (partner cur : BitVec 32) : BitVec 32 :=
  if kind.isFloat then f32Fma partner (natToF32Bits 1) cur
  else if kind == .fmax then f32Max partner cur
  else partner + cur

def butterflyTree (kind : HReduceKind) (f : Nat → BitVec 32) : Nat → Nat → BitVec 32
  | 0, t => f t
  | k + 1, t =>
      butterflyStepVal kind (butterflyTree kind f k (t ^^^ 2 ^ k)) (butterflyTree kind f k t)

omit [OpLean.Lang.HwFp] in
private lemma testBit_mul_two_pow_add (m y p i : Nat) (hy : y < 2 ^ p) :
    (m * 2 ^ p + y).testBit i = if i < p then y.testBit i else m.testBit (i - p) := by
  by_cases hi : i < p
  · simp only [hi, ↓reduceIte]
    have hmod : (m * 2 ^ p + y) % 2 ^ p = y := by
      rw [Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hy]
    calc (m * 2 ^ p + y).testBit i
        = ((m * 2 ^ p + y) % 2 ^ p).testBit i := by rw [Nat.testBit_mod_two_pow]; simp [hi]
      _ = y.testBit i := by rw [hmod]
  · simp only [hi, ↓reduceIte]
    have hge : p ≤ i := by omega
    have hdiv : (m * 2 ^ p + y) / 2 ^ p = m := by
      have hp : 0 < 2 ^ p := Nat.pow_pos (by omega)
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hy, Nat.zero_add]
    have hsh : (m * 2 ^ p + y) >>> p = m := by rw [Nat.shiftRight_eq_div_pow, hdiv]
    have hi_eq : p + (i - p) = i := by omega
    calc (m * 2 ^ p + y).testBit i
        = ((m * 2 ^ p + y) >>> p).testBit (i - p) := by
            rw [Nat.testBit_shiftRight, hi_eq]
      _ = m.testBit (i - p) := by rw [hsh]

omit [OpLean.Lang.HwFp] in
private lemma xor_two_pow_of_lt {t k : Nat} (ht : t < 2 ^ k) :
    t ^^^ 2 ^ k = 1 * 2 ^ k + t := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, Nat.testBit_two_pow, testBit_mul_two_pow_add 1 t k i ht]
  by_cases hi : i < k
  · have hne : k ≠ i := by omega
    simp [hi, decide_eq_false hne]
  · simp only [hi, ↓reduceIte]
    have hti : t.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ht (Nat.pow_le_pow_right (by omega) (by omega)))
    rw [hti]
    by_cases hik : i = k
    · subst hik; simp [Nat.testBit_zero]
    · have hpos : 0 < i - k := by omega
      have h1tb : Nat.testBit 1 (i - k) = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : 1 < 2 ^ 1)
          (Nat.pow_le_pow_right (by omega) hpos))
      rw [h1tb, decide_eq_false (Ne.symm hik)]
      rfl

omit [OpLean.Lang.HwFp] in
private lemma xor_two_pow_add_of_lt {t k : Nat} (ht : t < 2 ^ k) :
    (1 * 2 ^ k + t) ^^^ 2 ^ k = t := by
  rw [← xor_two_pow_of_lt ht, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

omit [OpLean.Lang.HwFp] in
private lemma xor_even_two_pow_add_of_lt {m t k : Nat} (ht : t < 2 ^ k) :
    ((2 * m) * 2 ^ k + t) ^^^ 2 ^ k = (2 * m + 1) * 2 ^ k + t := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, testBit_mul_two_pow_add (2 * m) t k i ht,
    testBit_mul_two_pow_add (2 * m + 1) t k i ht, Nat.testBit_two_pow]
  by_cases hi : i < k
  · have hne : k ≠ i := by omega
    simp [hi, decide_eq_false hne]
  · simp only [hi, ↓reduceIte]
    by_cases hik : i = k
    · subst hik; simp [Nat.testBit_zero]
    · have hgt : 0 < i - k := by omega
      have hdiv : (2 * m + 1).testBit (i - k) = (2 * m).testBit (i - k) := by
        rw [show i - k = (i - k - 1) + 1 by omega, Nat.add_comm (i - k - 1) 1,
          ← Nat.testBit_shiftRight, ← Nat.testBit_shiftRight,
          Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.pow_one,
          show (2 * m + 1) / 2 = m by omega, show (2 * m) / 2 = m by omega]
      simp [decide_eq_false (Ne.symm hik), hdiv]

omit [OpLean.Lang.HwFp] in
private lemma xor_odd_two_pow_add_of_lt {m t k : Nat} (ht : t < 2 ^ k) :
    ((2 * m + 1) * 2 ^ k + t) ^^^ 2 ^ k = (2 * m) * 2 ^ k + t := by
  rw [← xor_even_two_pow_add_of_lt ht, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

omit [OpLean.Lang.HwFp] in
private lemma mul_two_pow_succ_even (m k : Nat) :
    m * 2 ^ (k + 1) = (2 * m) * 2 ^ k := by
  rw [Nat.pow_succ', ← Nat.mul_assoc, Nat.mul_comm m 2]

omit [OpLean.Lang.HwFp] in
private lemma bSumNat_mul_two_pow_shift (f : Nat → Nat) (k m t : Nat) (ht : t < 2 ^ k) :
    bSumNat f k (m * 2 ^ k + t) = bSumNat (fun i => f (m * 2 ^ k + i)) k t := by
  induction k generalizing f m t with
  | zero => rfl
  | succ k ih =>
      simp only [bSumNat]
      have hfn1 : (fun i => f ((2 * m) * 2 ^ k + i)) = (fun i => f (m * 2 ^ (k + 1) + i)) := by
        funext i; rw [mul_two_pow_succ_even]
      have hfn2 : (fun i => f ((2 * m + 1) * 2 ^ k + i)) =
          (fun i => f (m * 2 ^ (k + 1) + (2 ^ k + i))) := by
        funext i; rw [Nat.add_mul, Nat.one_mul, ← mul_two_pow_succ_even, Nat.add_assoc]
      by_cases hlt : t < 2 ^ k
      · have hx1 := xor_two_pow_of_lt hlt
        have hx2 := xor_even_two_pow_add_of_lt (m := m) hlt
        rw [mul_two_pow_succ_even m k, hx2, ih f (2 * m + 1) t hlt, ih f (2 * m) t hlt, hfn1, hfn2]
        conv_rhs => rw [hx1, ih (fun i => f (m * 2 ^ (k + 1) + i)) 1 t hlt, Nat.one_mul]
      · have hr : t - 2 ^ k < 2 ^ k := by omega
        have ht_eq : t = 1 * 2 ^ k + (t - 2 ^ k) := by omega
        have hxr : t ^^^ 2 ^ k = t - 2 ^ k := by
          conv_lhs => rw [ht_eq]; exact xor_two_pow_add_of_lt hr
        have heq1 : m * 2 ^ (k + 1) + t = (2 * m + 1) * 2 ^ k + (t - 2 ^ k) := by
          rw [mul_two_pow_succ_even, Nat.add_mul, Nat.one_mul, Nat.add_assoc]; congr 1; omega
        have hx2 := xor_odd_two_pow_add_of_lt (m := m) hr
        rw [heq1, hx2, ih f (2 * m) (t - 2 ^ k) hr, ih f (2 * m + 1) (t - 2 ^ k) hr, hfn1, hfn2]
        conv_rhs => rw [hxr, ht_eq, ih (fun i => f (m * 2 ^ (k + 1) + i)) 1 (t - 2 ^ k) hr,
          Nat.one_mul, Nat.add_sub_cancel_left]

omit [OpLean.Lang.HwFp] in
private lemma range_sum_add (f : Nat → Nat) (m n : Nat) :
    (List.range (m + n)).foldl (fun s j => s + f j) 0 =
      (List.range m).foldl (fun s j => s + f j) 0 +
      (List.range n).foldl (fun s j => s + f (m + j)) 0 := by
  induction n generalizing m with
  | zero => simp
  | succ n ih =>
      rw [← Nat.add_assoc, List.range_succ, List.range_succ,
        List.foldl_append, List.foldl_append, List.foldl_cons, List.foldl_nil,
        List.foldl_cons, List.foldl_nil, ih]
      omega

omit [OpLean.Lang.HwFp] in
/-- Exact equivalence between `stages`-level XOR butterfly reduction and contiguous prefix sum
across all `2 ^ stages` threads! -/
theorem bSumNat_eq_range_sum (f : Nat → Nat) :
    ∀ (stages t : Nat), t < 2 ^ stages →
      bSumNat f stages t = (List.range (2 ^ stages)).foldl (fun s j => s + f j) 0
  | 0, t, ht => by
      have : t = 0 := by omega
      subst this; simp [bSumNat]
  | k + 1, t, ht => by
      simp only [bSumNat]
      have hsum_split : (List.range (2 ^ (k + 1))).foldl (fun s j => s + f j) 0 =
          (List.range (2 ^ k)).foldl (fun s j => s + f j) 0 +
          (List.range (2 ^ k)).foldl (fun s j => s + f (1 * 2 ^ k + j)) 0 := by
        rw [Nat.pow_succ, Nat.mul_two, range_sum_add f (2 ^ k) (2 ^ k), Nat.one_mul]
      by_cases hlt : t < 2 ^ k
      · rw [bSumNat_eq_range_sum f k t hlt, xor_two_pow_of_lt hlt,
          bSumNat_mul_two_pow_shift f k 1 t hlt,
          bSumNat_eq_range_sum (fun i => f (1 * 2 ^ k + i)) k t hlt, Nat.add_comm, ← hsum_split]
      · have hr : t - 2 ^ k < 2 ^ k := by omega
        have ht_eq : t = 1 * 2 ^ k + (t - 2 ^ k) := by omega
        have hxr : t ^^^ 2 ^ k = t - 2 ^ k := by
          conv_lhs => rw [ht_eq]; exact xor_two_pow_add_of_lt hr
        rw [hxr, bSumNat_eq_range_sum f k (t - 2 ^ k) hr]
        conv_lhs => rw [ht_eq]
        rw [bSumNat_mul_two_pow_shift f k 1 (t - 2 ^ k) hr,
          bSumNat_eq_range_sum (fun i => f (1 * 2 ^ k + i)) k (t - 2 ^ k) hr,
          ← hsum_split]

omit [OpLean.Lang.HwFp] in
private lemma bSumNat_block_le_total (f : Nat → Nat) (totalStages : Nat) :
    ∀ k m t, k ≤ totalStages → m * 2 ^ k < 2 ^ totalStages → t < 2 ^ k →
      bSumNat f k (m * 2 ^ k + t) ≤ (List.range (2 ^ totalStages)).foldl (fun s j => s + f j) 0 := by
  intro k m t hk hm ht
  rw [bSumNat_mul_two_pow_shift f k m t ht,
    bSumNat_eq_range_sum (fun i => f (m * 2 ^ k + i)) k t ht]
  have hdiv : 2 ^ k ∣ 2 ^ totalStages := Nat.pow_dvd_pow 2 hk
  have hle : m * 2 ^ k + 2 ^ k ≤ 2 ^ totalStages := by
    rcases hdiv with ⟨q, hq⟩
    have hq' : m < q := by
      by_contra hge
      have : q ≤ m := by omega
      have : 2 ^ totalStages ≤ m * 2 ^ k := by
        calc 2 ^ totalStages = 2 ^ k * q := hq
          _ = q * 2 ^ k := Nat.mul_comm _ _
          _ ≤ m * 2 ^ k := Nat.mul_le_mul_right _ this
      omega
    calc m * 2 ^ k + 2 ^ k = (m + 1) * 2 ^ k := by simp [Nat.add_mul]
      _ ≤ q * 2 ^ k := Nat.mul_le_mul_right _ hq'
      _ = 2 ^ k * q := Nat.mul_comm _ _
      _ = 2 ^ totalStages := hq.symm
  have heq : 2 ^ totalStages = (m * 2 ^ k + 2 ^ k) + (2 ^ totalStages - (m * 2 ^ k + 2 ^ k)) := by omega
  have h1 := range_sum_add f (m * 2 ^ k + 2 ^ k) (2 ^ totalStages - (m * 2 ^ k + 2 ^ k))
  rw [← heq] at h1
  have h2 := range_sum_add f (m * 2 ^ k) (2 ^ k)
  omega

omit [OpLean.Lang.HwFp] in
private lemma bSumNat_le_total (f : Nat → Nat) (totalStages k t : Nat)
    (hk : k ≤ totalStages) (ht : t < 2 ^ totalStages) :
    bSumNat f k t ≤ (List.range (2 ^ totalStages)).foldl (fun s j => s + f j) 0 := by
  have hp : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have heq : (t / 2 ^ k) * 2 ^ k + t % 2 ^ k = t := by
    have h := Nat.div_add_mod t (2 ^ k); rw [Nat.mul_comm] at h; exact h
  have hmq : (t / 2 ^ k) * 2 ^ k ≤ t := by omega
  rw [← heq]
  exact bSumNat_block_le_total f totalStages k (t / 2 ^ k) (t % 2 ^ k) hk (by omega) (Nat.mod_lt t hp)

omit [OpLean.Lang.HwFp] in
/-- Connects float IEEE-754 `butterflyTree` (`f32Add`/`f32Mul` with `1.0f`) to exact
integer `bSumNat` and `List.range (2 ^ stages)` sum whenever total sum fits in 24-bit mantissa! -/
theorem butterflyFloat_eq_nat (kind : HReduceKind) (hfl : kind.isFloat = true)
    (valNat : Nat → Nat) (totalStages : Nat)
    (hBound : (List.range (2 ^ totalStages)).foldl (fun s j => s + valNat j) 0 < 2 ^ 24) :
    ∀ k ≤ totalStages, ∀ t < 2 ^ totalStages,
      butterflyTree kind (fun i => natToF32Bits (valNat i)) k t =
        natToF32Bits (bSumNat valNat k t) := by
  intro k
  induction k with
  | zero => intro _ _ _; rfl
  | succ k ih =>
      intro hk t ht
      have hlt : 2 ^ k < 2 ^ totalStages := Nat.pow_lt_pow_right (by omega : 1 < 2) (by omega)
      have hxor : t ^^^ 2 ^ k < 2 ^ totalStages := Nat.xor_lt_two_pow ht hlt
      have ha_le := bSumNat_le_total valNat totalStages k (t ^^^ 2 ^ k) (by omega) hxor
      have hc_le := bSumNat_le_total valNat totalStages k t (by omega) ht
      have hadd_le := bSumNat_le_total valNat totalStages (k + 1) t hk ht
      simp only [butterflyTree, butterflyStepVal, hfl, ↓reduceIte,
        ih (by omega) (t ^^^ 2 ^ k) hxor, ih (by omega) t ht]
      have hadd_eq : bSumNat valNat k (t ^^^ 2 ^ k) * 1 + bSumNat valNat k t =
          bSumNat valNat (k + 1) t := by
        simp [bSumNat, Nat.mul_one]
      have habc : bSumNat valNat k (t ^^^ 2 ^ k) * 1 + bSumNat valNat k t < 2 ^ 24 := by omega
      rw [f32Fma_nat _ 1 _ (by omega) (by decide) habc, hadd_eq]

-- ===========================================================================
-- 4. Logical `StrongIR` Operational Semantics (`HExec`, `HWgExec`) & Refinement
-- ===========================================================================

/-- Clean high-level single-wave logical state (zero hardware register names or waitcnts). -/
structure HWaveState (W : Nat) where
  hbm : BitVec 64 → BitVec 32
  lds : Nat → BitVec 32
  wgX : Nat
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  tregs : Fin W → Nat → BitVec 32

/-- Clean high-level multi-wave workgroup logical state across `NW` wavefronts × `W` lanes. -/
structure HWgState (NW W : Nat) where
  hbm : BitVec 64 → BitVec 32
  lds : Nat → BitVec 32
  wgX : Nat
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  tregs : Fin NW → Fin W → Nat → BitVec 32

@[inline] def evalHMapWord (op : HMapOp) (s0 s1 s2 : BitVec 32) : BitVec 32 :=
  bvEvalValuOp (lowerMapOp op) s0 s1 s2

@[inline] def hElemAddr64 (basePtr : BitVec 64) (wgX ctaThreads loopOff tid : Nat) : BitVec 64 :=
  basePtr + BitVec.ofNat 64 (4 * (wgX * ctaThreads + loopOff + tid))

@[inline] def hSetReg {W : Nat} (regs : Fin W → Nat → BitVec 32) (id : Nat)
    (v : Fin W → BitVec 32) : Fin W → Nat → BitVec 32 :=
  fun l i => if i == id then v l else regs l i

omit [OpLean.Lang.HwFp] in
@[simp] theorem hSetReg_same {W : Nat} (regs : Fin W → Nat → BitVec 32) (id : Nat)
    (v : Fin W → BitVec 32) (l : Fin W) :
    hSetReg regs id v l id = v l := by
  simp [hSetReg]

omit [OpLean.Lang.HwFp] in
@[simp] theorem hSetReg_ne {W : Nat} (regs : Fin W → Nat → BitVec 32) (id r : Nat)
    (v : Fin W → BitVec 32) (l : Fin W) (hne : r ≠ id) :
    hSetReg regs id v l r = regs l r := by
  simp [hSetReg, hne]

@[inline] def hSetWgReg {NW W : Nat} (regs : Fin NW → Fin W → Nat → BitVec 32) (id : Nat)
    (v : Fin NW → Fin W → BitVec 32) : Fin NW → Fin W → Nat → BitVec 32 :=
  fun w l i => if i == id then v w l else regs w l i

omit [OpLean.Lang.HwFp] in
@[simp] theorem hSetWgReg_same {NW W : Nat} (regs : Fin NW → Fin W → Nat → BitVec 32) (id : Nat)
    (v : Fin NW → Fin W → BitVec 32) (w : Fin NW) (l : Fin W) :
    hSetWgReg regs id v w l id = v w l := by
  simp [hSetWgReg]

omit [OpLean.Lang.HwFp] in
@[simp] theorem hSetWgReg_ne {NW W : Nat} (regs : Fin NW → Fin W → Nat → BitVec 32) (id r : Nat)
    (v : Fin NW → Fin W → BitVec 32) (w : Fin NW) (l : Fin W) (hne : r ≠ id) :
    hSetWgReg regs id v w l r = regs w l r := by
  simp [hSetWgReg, hne]

def tailLoadLds (lds0 : Nat → BitVec 32) (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX blockSize N loopOff padVal : Nat) : Nat → BitVec 32 :=
  if wgX * blockSize < N ∧ N - wgX * blockSize < blockSize then
    fun a =>
      if a % 4 == 0 && a / 4 < blockSize then
        if a / 4 < N - wgX * blockSize then
          hbm (hElemAddr64 ptr wgX blockSize loopOff (a / 4))
        else BitVec.ofNat 32 padVal
      else lds0 a
  else lds0

def tailStoreLds {W : Nat} (lds0 : Nat → BitVec 32) (tregs : Fin W → Nat → BitVec 32) (srcId : Nat)
    (wgX blockSize N : Nat) : Nat → BitVec 32 :=
  if wgX * blockSize < N ∧ N - wgX * blockSize < blockSize then
    fun a =>
      if h : a % 4 = 0 ∧ a / 4 < W then
        tregs ⟨a / 4, h.2⟩ srcId
      else lds0 a
  else lds0

def tailWriteHbm {W : Nat} (hbm0 : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX blockSize N loopOff : Nat) (val : Fin W → BitVec 32) : BitVec 64 → BitVec 32 :=
  fun a =>
    match (List.finRange W).find? (fun l =>
      decide (wgX * blockSize + l.val < N) && (hElemAddr64 ptr wgX blockSize loopOff l.val == a)) with
    | some l => val l
    | none => hbm0 a

omit [OpLean.Lang.HwFp] in
theorem tailWriteHbm_inBounds {W : Nat} (hbm0 : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX blockSize N loopOff : Nat) (val : Fin W → BitVec 32)
    (hinj : ∀ l₁ l₂ : Fin W,
      hElemAddr64 ptr wgX blockSize loopOff l₁.val = hElemAddr64 ptr wgX blockSize loopOff l₂.val →
      l₁ = l₂)
    (l : Fin W) (hlt : wgX * blockSize + l.val < N) :
    tailWriteHbm hbm0 ptr wgX blockSize N loopOff val (hElemAddr64 ptr wgX blockSize loopOff l.val) =
      val l := by
  unfold tailWriteHbm
  have hfind : ∀ xs : List (Fin W),
      l ∈ xs →
      xs.find? (fun l' =>
        decide (wgX * blockSize + l'.val < N) &&
          (hElemAddr64 ptr wgX blockSize loopOff l'.val == hElemAddr64 ptr wgX blockSize loopOff l.val)) =
      some l := by
    intro xs hl
    induction xs with
    | nil => simp at hl
    | cons x rest ih =>
        simp only [List.find?]
        by_cases hmatch : (decide (wgX * blockSize + x.val < N) &&
            (hElemAddr64 ptr wgX blockSize loopOff x.val == hElemAddr64 ptr wgX blockSize loopOff l.val)) = true
        · simp only [hmatch]
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hmatch
          have hxl := hinj x l hmatch.2
          subst hxl; rfl
        · simp only [Bool.not_eq_true] at hmatch
          simp only [hmatch]
          rcases List.mem_cons.mp hl with hxl | hrest
          · subst hxl
            simp only [hlt, decide_true, beq_self_eq_true, Bool.and_self] at hmatch
            cases hmatch
          · exact ih hrest
  rw [hfind (List.finRange W) (List.mem_finRange l)]

omit [OpLean.Lang.HwFp] in
theorem tailWriteHbm_oob {W : Nat} (hbm0 : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX blockSize N loopOff : Nat) (val : Fin W → BitVec 32) (a : BitVec 64)
    (hoob : ∀ l : Fin W, wgX * blockSize + l.val < N → a ≠ hElemAddr64 ptr wgX blockSize loopOff l.val) :
    tailWriteHbm hbm0 ptr wgX blockSize N loopOff val a = hbm0 a := by
  unfold tailWriteHbm
  have hnone : (List.finRange W).find? (fun l =>
      decide (wgX * blockSize + l.val < N) && (hElemAddr64 ptr wgX blockSize loopOff l.val == a)) = none := by
    rw [List.find?_eq_none]
    intro l _ htrue
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at htrue
    exact hoob l htrue.1 htrue.2.symm
  rw [hnone]

/-- Single-wave logical operational semantics `HExec hk loopOff s st₀ stF` for `StrongIR`. -/
inductive HExec (hk : HKernel) : Nat → HStmt → HWaveState hk.ctaThreads → HWaveState hk.ctaThreads → Prop where
  | skip {loopOff : Nat} (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff .skip st st
  | syncThreads {loopOff : Nat} (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff .syncThreads st st
  | seq {loopOff : Nat} {s₁ s₂ : HStmt} {st₀ stMid stF : HWaveState hk.ctaThreads} :
      HExec hk loopOff s₁ st₀ stMid →
      HExec hk loopOff s₂ stMid stF →
      HExec hk loopOff (.seq s₁ s₂) st₀ stF
  | parGrid {loopOff : Nat} {tag : String} {dims : List GDimExpr} {waves : Nat} {body : HStmt}
      {st₀ stF : HWaveState hk.ctaThreads} :
      HExec hk loopOff body st₀ stF →
      HExec hk loopOff (.parGrid tag dims waves body) st₀ stF
  | condBranch_true {loopOff : Nat} {tag : String} {condId : Nat} {t e : HStmt}
      {st₀ stF : HWaveState hk.ctaThreads} :
      st₀.u32s condId ≠ 0#32 →
      HExec hk loopOff t st₀ stF →
      HExec hk loopOff (.condBranch tag condId t e) st₀ stF
  | condBranch_false {loopOff : Nat} {tag : String} {condId : Nat} {t e : HStmt}
      {st₀ stF : HWaveState hk.ctaThreads} :
      st₀.u32s condId = 0#32 →
      HExec hk loopOff e st₀ stF →
      HExec hk loopOff (.condBranch tag condId t e) st₀ stF
  | loadTile {loopOff : Nat} (dst : TileReg) (tid elems tx : Nat)
      (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff (.loadTile dst tid elems tx .b32) st
        { st with tregs := hSetReg st.tregs dst.id (fun l =>
            st.hbm (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads loopOff l.val)) }
  | storeTile {loopOff : Nat} (src : TileReg) (tid elems tx : Nat)
      (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff (.storeTile src tid elems tx .b32) st
        { st with
          hbm := bvWriteLanes st.hbm
            (fun l => hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads loopOff l.val)
            (fun l => st.tregs l src.id) }
  | tileMap {loopOff : Nat} (dst : TileReg) (op : HMapOp) (srcs : List TileReg) (flops : Nat)
      (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff (.tileMap dst op srcs flops) st
        { st with
          tregs := hSetReg st.tregs dst.id (fun l =>
            let r0 := srcs[0]?.getD dst
            let r1 := srcs[1]?.getD r0
            let r2 := srcs[2]?.getD r1
            evalHMapWord op (st.tregs l r0.id) (st.tregs l r1.id) (st.tregs l r2.id)) }
  | tileReduce {loopOff : Nat} (dst src : TileReg) (kind : HReduceKind) (flops stages : Nat)
      (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff (.tileReduce dst src kind flops stages) st
        { st with
          lds := fun a =>
            let tree := butterflyTree kind (fun idx =>
              if hidx : idx < hk.ctaThreads then st.tregs ⟨idx, hidx⟩ src.id else 0#32) (max 1 stages)
            if a % 4 == 0 && a / 4 < hk.ctaThreads then tree (a / 4) else st.lds a
          tregs := hSetReg st.tregs dst.id (fun l =>
            butterflyTree kind (fun idx =>
              if hidx : idx < hk.ctaThreads then st.tregs ⟨idx, hidx⟩ src.id else 0#32) (max 1 stages) l.val) }
  | loadTileTail {loopOff : Nat} (dst : TileReg) (tid lenParamId blockSize padVal : Nat)
      (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff (.loadTileTail dst tid lenParamId blockSize padVal) st
        { st with
          lds := tailLoadLds st.lds st.hbm (st.ptrs tid) st.wgX blockSize
            (st.u32s lenParamId).toNat loopOff padVal
          tregs := hSetReg st.tregs dst.id (fun l =>
            if st.wgX * blockSize + l.val < (st.u32s lenParamId).toNat then
              st.hbm (hElemAddr64 (st.ptrs tid) st.wgX blockSize loopOff l.val)
            else BitVec.ofNat 32 padVal) }
  | storeTileTail {loopOff : Nat} (src : TileReg) (tid lenParamId blockSize : Nat)
      (st : HWaveState hk.ctaThreads) :
      HExec hk loopOff (.storeTileTail src tid lenParamId blockSize) st
        { st with
          lds := tailStoreLds st.lds st.tregs src.id st.wgX blockSize (st.u32s lenParamId).toNat
          hbm := tailWriteHbm st.hbm (st.ptrs tid) st.wgX blockSize (st.u32s lenParamId).toNat loopOff
            (fun l => st.tregs l src.id) }

/-- Multi-wave logical operational semantics `HWgExec hk loopOff s st₀ Q` across `NW` waves × `W` lanes. -/
inductive HWgExec (hk : HKernel) (NW W : Nat) :
    Nat → HStmt → HWgState NW W → (HWgState NW W → Prop) → Prop where
  | skip {loopOff : Nat} (st : HWgState NW W) {Q : HWgState NW W → Prop} (h : Q st) :
      HWgExec hk NW W loopOff .skip st Q
  | syncThreads {loopOff : Nat} (st : HWgState NW W) {Q : HWgState NW W → Prop} (h : Q st) :
      HWgExec hk NW W loopOff .syncThreads st Q
  | mono {loopOff : Nat} {s : HStmt} {st : HWgState NW W} {P Q : HWgState NW W → Prop} :
      HWgExec hk NW W loopOff s st P → (∀ st', P st' → Q st') → HWgExec hk NW W loopOff s st Q
  | seq {loopOff : Nat} {s₁ s₂ : HStmt} {st : HWgState NW W} (P Q : HWgState NW W → Prop) :
      HWgExec hk NW W loopOff s₁ st P →
      (∀ st₁, P st₁ → HWgExec hk NW W loopOff s₂ st₁ Q) →
      HWgExec hk NW W loopOff (.seq s₁ s₂) st Q
  | parGrid {loopOff : Nat} {tag : String} {dims : List GDimExpr} {waves : Nat} {body : HStmt}
      {st : HWgState NW W} {Q : HWgState NW W → Prop} :
      HWgExec hk NW W loopOff body st Q →
      HWgExec hk NW W loopOff (.parGrid tag dims waves body) st Q
  | condBranch_true {loopOff : Nat} {tag : String} {condId : Nat} {t e : HStmt}
      {st : HWgState NW W} {Q : HWgState NW W → Prop} :
      st.u32s condId ≠ 0#32 →
      HWgExec hk NW W loopOff t st Q →
      HWgExec hk NW W loopOff (.condBranch tag condId t e) st Q
  | condBranch_false {loopOff : Nat} {tag : String} {condId : Nat} {t e : HStmt}
      {st : HWgState NW W} {Q : HWgState NW W → Prop} :
      st.u32s condId = 0#32 →
      HWgExec hk NW W loopOff e st Q →
      HWgExec hk NW W loopOff (.condBranch tag condId t e) st Q
  | loadTile {loopOff : Nat} (dst : TileReg) (tid elems tx : Nat)
      (st : HWgState NW W) {Q : HWgState NW W → Prop} :
      Q { st with tregs := hSetWgReg st.tregs dst.id (fun w l =>
            st.hbm (hElemAddr64 (st.ptrs tid) st.wgX (NW * W) loopOff (w.val * W + l.val))) } →
      HWgExec hk NW W loopOff (.loadTile dst tid elems tx .b32) st Q
  | storeTile {loopOff : Nat} (src : TileReg) (tid elems tx : Nat)
      (st : HWgState NW W) {Q : HWgState NW W → Prop} :
      (∀ outHbm : BitVec 64 → BitVec 32,
        (∀ w : Fin NW, ∀ l : Fin W,
          outHbm (hElemAddr64 (st.ptrs tid) st.wgX (NW * W) loopOff (w.val * W + l.val)) =
            st.tregs w l src.id) →
        (∀ a : BitVec 64,
          (∀ (w : Fin NW) (l : Fin W),
            a ≠ hElemAddr64 (st.ptrs tid) st.wgX (NW * W) loopOff (w.val * W + l.val)) →
          outHbm a = st.hbm a) →
        Q { st with hbm := outHbm }) →
      HWgExec hk NW W loopOff (.storeTile src tid elems tx .b32) st Q
  | tileMap {loopOff : Nat} (dst : TileReg) (op : HMapOp) (srcs : List TileReg) (flops : Nat)
      (st : HWgState NW W) {Q : HWgState NW W → Prop} :
      Q { st with
          tregs := hSetWgReg st.tregs dst.id (fun w l =>
            let r0 := srcs[0]?.getD dst
            let r1 := srcs[1]?.getD r0
            let r2 := srcs[2]?.getD r1
            evalHMapWord op (st.tregs w l r0.id) (st.tregs w l r1.id) (st.tregs w l r2.id)) } →
      HWgExec hk NW W loopOff (.tileMap dst op srcs flops) st Q
  | tileReduce {loopOff : Nat} (dst src : TileReg) (kind : HReduceKind) (flops stages : Nat)
      (st : HWgState NW W) {Q : HWgState NW W → Prop} :
      Q { st with
          lds := fun a =>
            let tree := butterflyTree kind (fun idx =>
              if hW : 0 < W then
                if hw : idx / W < NW then
                  st.tregs ⟨idx / W, hw⟩ ⟨idx % W, Nat.mod_lt _ hW⟩ src.id
                else 0#32
              else 0#32) (max 1 stages)
            if a % 4 == 0 && a / 4 < NW * W then tree (a / 4) else st.lds a
          tregs := hSetWgReg st.tregs dst.id (fun w l =>
            butterflyTree kind (fun idx =>
              if hW : 0 < W then
                if hw : idx / W < NW then
                  st.tregs ⟨idx / W, hw⟩ ⟨idx % W, Nat.mod_lt _ hW⟩ src.id
                else 0#32
              else 0#32) (max 1 stages) (w.val * W + l.val)) } →
      HWgExec hk NW W loopOff (.tileReduce dst src kind flops stages) st Q

/-- Weakest-precondition CPS wrapper around `HExec` enabling single-command `h_wp` automation
with zero manual intermediate state boilerplate. -/
def HExecWP (hk : HKernel) (loopOff : Nat) (s : HStmt) (st₀ : HWaveState hk.ctaThreads)
    (Q : HWaveState hk.ctaThreads → Prop) : Prop :=
  ∃ stF, HExec hk loopOff s st₀ stF ∧ Q stF

namespace HExecWP

theorem mono {hk : HKernel} {loopOff : Nat} {s : HStmt} {st₀ : HWaveState hk.ctaThreads}
    {P Q : HWaveState hk.ctaThreads → Prop}
    (h : HExecWP hk loopOff s st₀ P) (hImpl : ∀ st, P st → Q st) :
    HExecWP hk loopOff s st₀ Q := by
  rcases h with ⟨stF, he, hp⟩
  exact ⟨stF, he, hImpl stF hp⟩

theorem skip {hk : HKernel} {loopOff : Nat} (st : HWaveState hk.ctaThreads)
    {Q : HWaveState hk.ctaThreads → Prop} (hq : Q st) :
    HExecWP hk loopOff .skip st Q :=
  ⟨st, .skip st, hq⟩

theorem syncThreads {hk : HKernel} {loopOff : Nat} (st : HWaveState hk.ctaThreads)
    {Q : HWaveState hk.ctaThreads → Prop} (hq : Q st) :
    HExecWP hk loopOff .syncThreads st Q :=
  ⟨st, .syncThreads st, hq⟩

theorem seq {hk : HKernel} {loopOff : Nat} {s₁ s₂ : HStmt} {st : HWaveState hk.ctaThreads}
    (P Q : HWaveState hk.ctaThreads → Prop)
    (h₁ : HExecWP hk loopOff s₁ st P)
    (h₂ : ∀ st₁, P st₁ → HExecWP hk loopOff s₂ st₁ Q) :
    HExecWP hk loopOff (.seq s₁ s₂) st Q := by
  rcases h₁ with ⟨st₁, he₁, hp₁⟩
  rcases h₂ st₁ hp₁ with ⟨stF, he₂, hq⟩
  exact ⟨stF, .seq he₁ he₂, hq⟩

theorem seq_assoc {hk : HKernel} {loopOff : Nat} {s₁ s₂ s₃ : HStmt}
    {st : HWaveState hk.ctaThreads} {Q : HWaveState hk.ctaThreads → Prop}
    (h : HExecWP hk loopOff (.seq s₁ (.seq s₂ s₃)) st Q) :
    HExecWP hk loopOff (.seq (.seq s₁ s₂) s₃) st Q := by
  rcases h with ⟨stF, he, hq⟩
  cases he with
  | seq h1 h23 =>
      cases h23 with
      | seq h2 h3 => exact ⟨stF, .seq (.seq h1 h2) h3, hq⟩

theorem seq_let {hk : HKernel} {loopOff : Nat} {s₁ s₂ : HStmt}
    {st stMid : HWaveState hk.ctaThreads} {Q : HWaveState hk.ctaThreads → Prop}
    (h₁ : HExecWP hk loopOff s₁ st (· = stMid))
    (h₂ : HExecWP hk loopOff s₂ stMid Q) :
    HExecWP hk loopOff (.seq s₁ s₂) st Q :=
  seq (· = stMid) Q h₁ (fun st₁ h => h ▸ h₂)

theorem parGrid {hk : HKernel} {loopOff : Nat} {tag : String} {dims : List GDimExpr}
    {waves : Nat} {body : HStmt} {st : HWaveState hk.ctaThreads}
    {Q : HWaveState hk.ctaThreads → Prop}
    (h : HExecWP hk loopOff body st Q) :
    HExecWP hk loopOff (.parGrid tag dims waves body) st Q := by
  rcases h with ⟨stF, he, hq⟩
  exact ⟨stF, .parGrid he, hq⟩

theorem condBranch {hk : HKernel} {loopOff : Nat} {tag : String} {cid : Nat} {t e : HStmt}
    {st : HWaveState hk.ctaThreads} {Q : HWaveState hk.ctaThreads → Prop}
    (ht : st.u32s cid ≠ 0#32 → HExecWP hk loopOff t st Q)
    (he : st.u32s cid = 0#32 → HExecWP hk loopOff e st Q) :
    HExecWP hk loopOff (.condBranch tag cid t e) st Q := by
  by_cases hc : st.u32s cid ≠ 0#32
  · rcases ht hc with ⟨stF, hx, hq⟩
    exact ⟨stF, .condBranch_true hc hx, hq⟩
  · have hz : st.u32s cid = 0#32 := Classical.not_not.mp hc
    rcases he hz with ⟨stF, hx, hq⟩
    exact ⟨stF, .condBranch_false hz hx, hq⟩

theorem seq_condBranch {hk : HKernel} {loopOff : Nat} {tag : String} {cid : Nat}
    {t e s₂ : HStmt} {st : HWaveState hk.ctaThreads} {Q : HWaveState hk.ctaThreads → Prop}
    (ht : st.u32s cid ≠ 0#32 → HExecWP hk loopOff (.seq t s₂) st Q)
    (he : st.u32s cid = 0#32 → HExecWP hk loopOff (.seq e s₂) st Q) :
    HExecWP hk loopOff (.seq (.condBranch tag cid t e) s₂) st Q := by
  by_cases hc : st.u32s cid ≠ 0#32
  · rcases ht hc with ⟨stF, hseq, hq⟩
    cases hseq with
    | seq hx hy => exact ⟨stF, .seq (.condBranch_true hc hx) hy, hq⟩
  · have hz : st.u32s cid = 0#32 := Classical.not_not.mp hc
    rcases he hz with ⟨stF, hseq, hq⟩
    cases hseq with
    | seq hx hy => exact ⟨stF, .seq (.condBranch_false hz hx) hy, hq⟩

theorem loadTile {hk : HKernel} {loopOff : Nat} (dst : TileReg) (tid elems tx : Nat)
    (st : HWaveState hk.ctaThreads) {Q : HWaveState hk.ctaThreads → Prop}
    (hq : Q { st with tregs := hSetReg st.tregs dst.id (fun l =>
        st.hbm (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads loopOff l.val)) }) :
    HExecWP hk loopOff (.loadTile dst tid elems tx .b32) st Q :=
  ⟨_, .loadTile dst tid elems tx st, hq⟩

theorem storeTile {hk : HKernel} {loopOff : Nat} (src : TileReg) (tid elems tx : Nat)
    (st : HWaveState hk.ctaThreads) {Q : HWaveState hk.ctaThreads → Prop}
    (hq : Q { st with
      hbm := bvWriteLanes st.hbm
        (fun l => hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads loopOff l.val)
        (fun l => st.tregs l src.id) }) :
    HExecWP hk loopOff (.storeTile src tid elems tx .b32) st Q :=
  ⟨_, .storeTile src tid elems tx st, hq⟩

theorem tileMap {hk : HKernel} {loopOff : Nat} (dst : TileReg) (op : HMapOp)
    (srcs : List TileReg) (flops : Nat) (st : HWaveState hk.ctaThreads)
    {Q : HWaveState hk.ctaThreads → Prop}
    (hq : Q { st with
      tregs := hSetReg st.tregs dst.id (fun l =>
        let r0 := srcs[0]?.getD dst
        let r1 := srcs[1]?.getD r0
        let r2 := srcs[2]?.getD r1
        evalHMapWord op (st.tregs l r0.id) (st.tregs l r1.id) (st.tregs l r2.id)) }) :
    HExecWP hk loopOff (.tileMap dst op srcs flops) st Q :=
  ⟨_, .tileMap dst op srcs flops st, hq⟩

theorem tileReduce {hk : HKernel} {loopOff : Nat} (dst src : TileReg)
    (kind : HReduceKind) (flops stages : Nat) (st : HWaveState hk.ctaThreads)
    {Q : HWaveState hk.ctaThreads → Prop}
    (hq : Q { st with
      lds := fun a =>
        let tree := butterflyTree kind (fun idx =>
          if hidx : idx < hk.ctaThreads then st.tregs ⟨idx, hidx⟩ src.id else 0#32) (max 1 stages)
        if a % 4 == 0 && a / 4 < hk.ctaThreads then tree (a / 4) else st.lds a
      tregs := hSetReg st.tregs dst.id (fun l =>
        butterflyTree kind (fun idx =>
          if hidx : idx < hk.ctaThreads then st.tregs ⟨idx, hidx⟩ src.id else 0#32) (max 1 stages) l.val) }) :
    HExecWP hk loopOff (.tileReduce dst src kind flops stages) st Q :=
  ⟨_, .tileReduce dst src kind flops stages st, hq⟩

theorem loadTileTail {hk : HKernel} {loopOff : Nat} (dst : TileReg)
    (tid lenParamId blockSize padVal : Nat) (st : HWaveState hk.ctaThreads)
    {Q : HWaveState hk.ctaThreads → Prop}
    (hq : Q { st with
      lds := tailLoadLds st.lds st.hbm (st.ptrs tid) st.wgX blockSize
        (st.u32s lenParamId).toNat loopOff padVal
      tregs := hSetReg st.tregs dst.id (fun l =>
        if st.wgX * blockSize + l.val < (st.u32s lenParamId).toNat then
          st.hbm (hElemAddr64 (st.ptrs tid) st.wgX blockSize loopOff l.val)
        else BitVec.ofNat 32 padVal) }) :
    HExecWP hk loopOff (.loadTileTail dst tid lenParamId blockSize padVal) st Q :=
  ⟨_, .loadTileTail dst tid lenParamId blockSize padVal st, hq⟩

theorem storeTileTail {hk : HKernel} {loopOff : Nat} (src : TileReg)
    (tid lenParamId blockSize : Nat) (st : HWaveState hk.ctaThreads)
    {Q : HWaveState hk.ctaThreads → Prop}
    (hq : Q { st with
      lds := tailStoreLds st.lds st.tregs src.id st.wgX blockSize (st.u32s lenParamId).toNat
      hbm := tailWriteHbm st.hbm (st.ptrs tid) st.wgX blockSize (st.u32s lenParamId).toNat loopOff
        (fun l => st.tregs l src.id) }) :
    HExecWP hk loopOff (.storeTileTail src tid lenParamId blockSize) st Q :=
  ⟨_, .storeTileTail src tid lenParamId blockSize st, hq⟩

end HExecWP

namespace HWgExec

private theorem HWgExec_seq_inv {hk : HKernel} {NW W loopOff : Nat} {a b : HStmt}
    {st : HWgState NW W} {Q : HWgState NW W → Prop}
    (h : HWgExec hk NW W loopOff (.seq a b) st Q) :
    ∃ P : HWgState NW W → Prop,
      HWgExec hk NW W loopOff a st P ∧ ∀ st₁, P st₁ → HWgExec hk NW W loopOff b st₁ Q := by
  generalize hs : HStmt.seq a b = s at h
  induction h with
  | seq P _ ha hb =>
      cases hs
      exact ⟨P, ha, hb⟩
  | mono _ hImpl ih =>
      obtain ⟨P, ha, hb⟩ := ih hs
      exact ⟨P, ha, fun st₁ hp => .mono (hb st₁ hp) hImpl⟩
  | _ => cases hs

theorem seq_assoc {hk : HKernel} {NW W loopOff : Nat} {s₁ s₂ s₃ : HStmt}
    {st : HWgState NW W} {Q : HWgState NW W → Prop}
    (h : HWgExec hk NW W loopOff (.seq s₁ (.seq s₂ s₃)) st Q) :
    HWgExec hk NW W loopOff (.seq (.seq s₁ s₂) s₃) st Q := by
  obtain ⟨P, h1, h23⟩ := HWgExec_seq_inv h
  let Mid : HWgState NW W → Prop := fun stMid =>
    ∃ P₂ : HWgState NW W → Prop, P₂ stMid ∧ ∀ stF, P₂ stF → HWgExec hk NW W loopOff s₃ stF Q
  refine .seq Mid Q (.seq P Mid h1 fun st₁ hp => ?_) (fun stMid ⟨P₂, hp₂, h3⟩ => h3 stMid hp₂)
  obtain ⟨P₂, h2, h3⟩ := HWgExec_seq_inv (h23 st₁ hp)
  exact .mono h2 (fun stMid hp₂ => ⟨P₂, hp₂, h3⟩)

theorem seq_let {hk : HKernel} {NW W loopOff : Nat} {s₁ s₂ : HStmt}
    {st stMid : HWgState NW W} {Q : HWgState NW W → Prop}
    (h₁ : HWgExec hk NW W loopOff s₁ st (· = stMid))
    (h₂ : HWgExec hk NW W loopOff s₂ stMid Q) :
    HWgExec hk NW W loopOff (.seq s₁ s₂) st Q :=
  .seq (· = stMid) Q h₁ (fun st₁ h => h ▸ h₂)

theorem condBranch {hk : HKernel} {NW W loopOff : Nat} {tag : String} {cid : Nat}
    {t e : HStmt} {st : HWgState NW W} {Q : HWgState NW W → Prop}
    (ht : st.u32s cid ≠ 0#32 → HWgExec hk NW W loopOff t st Q)
    (he : st.u32s cid = 0#32 → HWgExec hk NW W loopOff e st Q) :
    HWgExec hk NW W loopOff (.condBranch tag cid t e) st Q := by
  by_cases hc : st.u32s cid ≠ 0#32
  · exact .condBranch_true hc (ht hc)
  · exact .condBranch_false (Classical.not_not.mp hc) (he (Classical.not_not.mp hc))

theorem seq_condBranch {hk : HKernel} {NW W loopOff : Nat} {tag : String} {cid : Nat}
    {t e s₂ : HStmt} {st : HWgState NW W} {Q : HWgState NW W → Prop}
    (ht : st.u32s cid ≠ 0#32 → HWgExec hk NW W loopOff (.seq t s₂) st Q)
    (he : st.u32s cid = 0#32 → HWgExec hk NW W loopOff (.seq e s₂) st Q) :
    HWgExec hk NW W loopOff (.seq (.condBranch tag cid t e) s₂) st Q := by
  by_cases hc : st.u32s cid ≠ 0#32
  · obtain ⟨P, hx, hy⟩ := HWgExec_seq_inv (ht hc)
    exact .seq P Q (.condBranch_true hc hx) hy
  · have hz : st.u32s cid = 0#32 := Classical.not_not.mp hc
    obtain ⟨P, hx, hy⟩ := HWgExec_seq_inv (he hz)
    exact .seq P Q (.condBranch_false hz hx) hy

end HWgExec

-- ===========================================================================
-- 5. ABI Packing, Lowered Address/Butterfly Lemmas & Automated Refinement
-- ===========================================================================

/-- Logical-to-hardware AMDHSA kernarg buffer correspondence for `emitAbiLoadPrologue`. -/
def HKernelKernargMatches (hk : HKernel) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) : Prop :=
  (∀ idx, idx < hk.tensors.length →
    kernarg (8 * idx) = (bvSplitPtr64 (ptrs idx)).1 ∧
    kernarg (8 * idx + 4) = (bvSplitPtr64 (ptrs idx)).2) ∧
  (∀ j, j < hk.u32Params.length →
    kernarg (8 * hk.tensors.length + 4 * j) = u32s j)

/-- Structural decidable precondition on `HStmt` enabling zero-touch bit-exact refinement. -/
def HStmt.wfRef (stg ptrLen u32Len : Nat) : HStmt → Bool
  | .skip | .syncThreads => true
  | .seq a b => a.wfRef stg ptrLen u32Len && b.wfRef stg ptrLen u32Len
  | .parGrid _ _ _ b => b.wfRef stg ptrLen u32Len
  | .condBranch _ cid t e =>
      cid < u32Len && t.wfRef stg ptrLen u32Len && e.wfRef stg ptrLen u32Len
  | .loadTile dst tid _ _ w =>
      !dst.isAccum && dst.id < regMapVecSlots && tid < ptrLen && w == .b32
  | .storeTile src tid _ _ w =>
      !src.isAccum && src.id < regMapVecSlots && tid < ptrLen && w == .b32
  | .tileMap dst op srcs _ =>
      let arityOk :=
        match op with
        | .mov | .exp | .frcp => srcs.length ≥ 1
        | .add | .mul | .xor | .fadd | .fsub | .fmul | .fmax => srcs.length ≥ 2
        | .fma | .perm => srcs.length ≥ 3
      !dst.isAccum && dst.id < regMapVecSlots && arityOk &&
        srcs.all (fun s => !s.isAccum && s.id < regMapVecSlots)
  | .tileReduce dst src _ _ stages =>
      !dst.isAccum && !src.isAccum && dst.id < regMapVecSlots && src.id < regMapVecSlots &&
        stages ≥ 1 && stages == stg
  | .loadTileTail dst tid lenParamId blockSize padVal =>
      !dst.isAccum && dst.id < regMapVecSlots && dst.dwords == 1 && tid < ptrLen && lenParamId < u32Len &&
        blockSize == 2 ^ stg && blockSize < 65536 && padVal ≤ 64
  | .storeTileTail src tid lenParamId blockSize =>
      !src.isAccum && src.id < regMapVecSlots && src.dwords == 1 && tid < ptrLen && lenParamId < u32Len &&
        blockSize == 2 ^ stg && blockSize < 65536
  | _ => false

/-- Decidable well-formedness gate (`by decide`) guaranteeing disjoint register banks,
matching workgroup geometry `(NW, W)`, 4B word tensors, and matching butterfly stages. -/
def HKernel.wfForRefinement (hk : HKernel) (NW W : Nat) : Bool :=
  let stg := Nat.log2 (NW * W)
  0 < W && 0 < NW &&
  hk.tensors.length ≤ regMapPtrSlots &&
  hk.u32Params.length ≤ regMapU32Slots &&
  hk.smemTiles.isEmpty &&
  hk.ctaThreads == NW * W &&
  isPow2Bool (NW * W) &&
  NW * W == 2 ^ stg &&
  hk.tensors.all (fun t => t.elemBytes == 4) &&
  stg < 15 &&
  (match hk.body with
   | .parGrid _ _ _ (.pipelinedLoop _ _ _ _ _ _ _) | .pipelinedLoop _ _ _ _ _ _ _ => false
   | _ => true) &&
  hk.body.wfRef stg hk.tensors.length hk.u32Params.length &&
  hk.hoistMatrixAddrs.isNone

omit [OpLean.Lang.HwFp] in
lemma bv32_ofNat_shl (a k : Nat) :
    BitVec.ofNat 32 a <<< k = BitVec.ofNat 32 (a * 2 ^ k) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq]
  rw [Nat.mod_mul_mod]

omit [OpLean.Lang.HwFp] in
lemma bv32_add_ofNat (a b : Nat) :
    BitVec.ofNat 32 a + BitVec.ofNat 32 b = BitVec.ofNat 32 (a + b) := by
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_add, Nat.add_mod]

omit [OpLean.Lang.HwFp] in
lemma bv32_shl2_toNat (x : Nat) (hx : 4 * x < 2 ^ 32) :
    ((BitVec.ofNat 32 x <<< ((2#32).toNat % 32)).zeroExtend 64) = BitVec.ofNat 64 (4 * x) := by
  have hx32 : x < 2 ^ 32 := by omega
  have hlt : x * 4 < 2 ^ 32 := by omega
  have hlt64 : 4 * x < 2 ^ 64 := lt_trans (by omega) (by decide : 2 ^ 32 < 2 ^ 64)
  apply BitVec.eq_of_toNat_eq
  have hp : (2#32).toNat % 32 = 2 := by decide
  rw [BitVec.toNat_setWidth, BitVec.toNat_shiftLeft, hp, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hx32, Nat.shiftLeft_eq, show (2 ^ 2 : Nat) = 4 by decide,
      Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt (lt_trans hlt (by decide : 2 ^ 32 < 2 ^ 64)),
      BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt64, Nat.mul_comm x 4]

omit [OpLean.Lang.HwFp] in
lemma bv32_shl2_nat_toNat (x : Nat) (hx : 4 * x < 2 ^ 32) :
    (BitVec.ofNat 32 x <<< ((2#32).toNat % 32)).toNat = 4 * x := by
  have hp : (2#32).toNat % 32 = 2 := by decide
  rw [hp, bv32_ofNat_shl, show (2 ^ 2 : Nat) = 4 by decide, Nat.mul_comm x 4,
      BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx]

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl1_pow2 (k : Nat) (hk : 2 ^ (k + 1) < 2 ^ 32) :
    BitVec.ofNat 32 (2 ^ k) <<< ((1#32).toNat % 32) = BitVec.ofNat 32 (2 ^ (k + 1)) := by
  have hp : (1#32).toNat % 32 = 1 := by decide
  rw [hp, bv32_ofNat_shl, Nat.pow_one, ← Nat.pow_succ]

omit [OpLean.Lang.HwFp] in
private lemma bv32_xor_comm_lt (k t n : Nat) (hk : 2 ^ k < 2 ^ n) (ht : t < 2 ^ n) (hn : 2 ^ n < 2 ^ 32) :
    BitVec.ofNat 32 (2 ^ k) ^^^ BitVec.ofNat 32 t = BitVec.ofNat 32 (t ^^^ 2 ^ k) := by
  apply BitVec.eq_of_toNat_eq
  have h1 : 2 ^ k < 2 ^ 32 := lt_trans hk hn
  have h2 : t < 2 ^ 32 := lt_trans ht hn
  have h3 : t ^^^ 2 ^ k < 2 ^ 32 := lt_trans (Nat.xor_lt_two_pow ht hk) hn
  simp [BitVec.toNat_xor, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h3, Nat.xor_comm]

omit [OpLean.Lang.HwFp] in
private lemma bv32_movk_f32_one :
    16256#32 <<< 16 = natToF32Bits 1 := by
  decide

omit [OpLean.Lang.HwFp] in
private lemma bv32_f32_one_expr :
    ((BitVec.ofNat 32 16256 <<< (16 &&& 31)) + (BitVec.ofNat 32 0 ^^^ BitVec.ofNat 32 0)) =
      natToF32Bits 1 := by
  decide

omit [OpLean.Lang.HwFp] in
private lemma f32_xor_self_add (x : BitVec 32) :
    (BitVec.ofNat 32 16256 <<< (16 &&& 31)) + (x ^^^ x) = natToF32Bits 1 := by
  rw [BitVec.xor_self]
  decide

omit [OpLean.Lang.HwFp] in
lemma physPtrSaddr_lt20 {idx : Nat} (hi : idx < 8) :
    4 ≤ physPtrSaddr idx ∧ physPtrSaddr idx + 1 < 20 := by
  simp only [physPtrSaddr, Nat.mod_eq_of_lt hi]; omega

omit [OpLean.Lang.HwFp] in
lemma physPtrSaddr_disjoint {idx1 idx2 : Nat} (h1 : idx1 < 8) (h2 : idx2 < 8)
    (hne : idx1 ≠ idx2) :
    physPtrSaddr idx1 ≠ physPtrSaddr idx2 ∧
    physPtrSaddr idx1 ≠ physPtrSaddr idx2 + 1 ∧
    physPtrSaddr idx1 + 1 ≠ physPtrSaddr idx2 ∧
    physPtrSaddr idx1 + 1 ≠ physPtrSaddr idx2 + 1 := by
  simp only [physPtrSaddr, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]; omega

omit [OpLean.Lang.HwFp] in
private lemma v8_plus_4r_ge8 (r : Nat) : 8 ≤ 8 + 4 * r := by omega

omit [OpLean.Lang.HwFp] in
private lemma v8_plus_4r_inj {r₁ r₂ : Nat} (h : 8 + 4 * r₁ = 8 + 4 * r₂) : r₁ = r₂ := by omega

/-- Logical-to-hardware correspondence invariant on `BvWaveState W`. -/
structure HWaveMatchesBv (hk : HKernel) (W : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (hst : HWaveState W) (bv : BvWaveState W) : Prop where
  hbm_eq : bv.hbm = hst.hbm
  lds_eq : bv.lds = hst.lds
  wg_eq : bv.sgprs 2 = BitVec.ofNat 32 hst.wgX
  ptrs_eq : ∀ idx, idx < hk.tensors.length →
    bvAddr64 (bv.sgprs (physPtrSaddr idx)) (bv.sgprs (physPtrSaddr idx + 1)) = ptrs idx
  u32s_eq : ∀ j, j < hk.u32Params.length → bv.sgprs (20 + j) = u32s j
  lane_eq : ∀ l : Fin W, bv.vgprs l 0 = BitVec.ofNat 32 l.val
  tregs_eq : ∀ l : Fin W, ∀ r : Nat, r < 40 → bv.vgprs l (8 + 4 * r) = hst.tregs l r
  ptrs_st : hst.ptrs = ptrs
  u32s_st : hst.u32s = u32s

omit [OpLean.Lang.HwFp] in
lemma bvLoadKernargs_1 {W : Nat} (st : BvWaveState W) (sdst sbase off : Nat) :
    bvLoadKernargs st sdst 1 sbase off =
      { st with
        sgprs := bvSetIdx st.sgprs sdst
          (st.kernarg ((bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + off)) } := by
  simp [bvLoadKernargs, List.range_one]

omit [OpLean.Lang.HwFp] in
lemma bvLoadKernargs_2 {W : Nat} (st : BvWaveState W) (sdst sbase off : Nat) :
    let b := (bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + off
    bvLoadKernargs st sdst 2 sbase off =
      { st with
        sgprs := bvSetIdx (bvSetIdx st.sgprs sdst (st.kernarg b))
          (sdst + 1) (st.kernarg (b + 4)) } := by
  simp [bvLoadKernargs, List.range_succ, Nat.mul_zero, Nat.mul_one, Nat.add_zero]

lemma abi_fold_atomic_wp {W : Nat} (xs : List GStmt) (st₀ : BvWaveState W)
    (hxs : ∀ x ∈ xs, ∃ op ins, x.atomicSbOp? = some op ∧ compileAtomicInstr? x = some ins)
    (acc : GStmt) (stA : BvWaveState W) (hAcc : BvGStmtWP acc st₀ (fun s => s = stA)) :
    BvGStmtWP (xs.foldl GStmt.seq acc) st₀
      (fun s => s = xs.foldl (fun c x => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) stA) := by
  induction xs generalizing acc stA with
  | nil => exact hAcc
  | cons x rest ih =>
      have hxsRest : ∀ y ∈ rest, ∃ op ins, y.atomicSbOp? = some op ∧ compileAtomicInstr? y = some ins :=
        fun y hy => hxs y (by simp [hy])
      obtain ⟨op, ins, hop, hins⟩ := hxs x (by simp)
      have hNext : BvGStmtWP (GStmt.seq acc x) st₀ (fun s => s = execBvInstr ins stA) :=
        .seq (fun s => s = stA) _ hAcc (fun s hs => by cases hs; exact .atomic stA hop hins rfl)
      have hEq : execBvInstr ((compileAtomicInstr? x).getD .sNop) stA = execBvInstr ins stA := by
        simp [hins]
      simpa [List.foldl_cons, hEq] using ih hxsRest (GStmt.seq acc x) (execBvInstr ins stA) hNext

omit [OpLean.Lang.HwFp] in
private lemma fin16_and_31 : ∀ n : Fin 16, n.val &&& 31 = n.val := by decide

omit [OpLean.Lang.HwFp] in
private lemma nat_and_31_of_lt16 {n : Nat} (hn : n < 16) : n &&& 31 = n :=
  fin16_and_31 ⟨n, hn⟩

omit [OpLean.Lang.HwFp] in
private lemma zipIdx_from_map_range {α β : Type _} (xs : List α) (k : Nat) (f : Nat → β) :
    (xs.zipIdx k).map (fun x => f x.2) = (List.range xs.length).map (fun i => f (k + i)) := by
  induction xs generalizing k with
  | nil => simp
  | cons x rest ih =>
      simp only [List.zipIdx_cons, List.map_cons, List.length_cons, List.range_succ_eq_map,
        List.map_map, Function.comp_def, Nat.add_zero]
      congr 1
      rw [ih (k + 1)]
      apply List.map_congr_left
      intro i _
      congr 1; omega

omit [OpLean.Lang.HwFp] in
lemma zipIdx_map_range {α β : Type _} (xs : List α) (f : Nat → β) :
    xs.zipIdx.map (fun x => f x.2) = (List.range xs.length).map f := by
  simpa using zipIdx_from_map_range xs 0 f

omit [OpLean.Lang.HwFp] in
private lemma bv32_eq_of_add64 {wgX N i₁ i₂ : Nat} (base : BitVec 64)
    (hi₁ : i₁ < N) (hi₂ : i₂ < N) (hBound : 4 * (wgX * N + N) < 2 ^ 32)
    (heq : base + BitVec.ofNat 64 (4 * (wgX * N + i₁)) =
           base + BitVec.ofNat 64 (4 * (wgX * N + i₂))) : i₁ = i₂ := by
  have h1 : BitVec.ofNat 64 (4 * (wgX * N + i₁)) = BitVec.ofNat 64 (4 * (wgX * N + i₂)) := by
    have hs := congrArg (fun x => x - base) heq
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using hs
  have hto := congrArg BitVec.toNat h1
  have hlt1 : 4 * (wgX * N + i₁) < 2 ^ 64 := by
    have : 4 * (wgX * N + i₁) < 2 ^ 32 := by omega
    exact lt_trans this (by decide : 2 ^ 32 < 2 ^ 64)
  have hlt2 : 4 * (wgX * N + i₂) < 2 ^ 64 := by
    have : 4 * (wgX * N + i₂) < 2 ^ 32 := by omega
    exact lt_trans this (by decide : 2 ^ 32 < 2 ^ 64)
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hto
  omega

omit [OpLean.Lang.HwFp] in
private lemma tensorByteShift_eq_two {tensors : List TensorLayout} {tid : Nat}
    (hAll : tensors.all (fun t => t.elemBytes == 4) = true) (hTid : tid < tensors.length) :
    tensorByteShift tensors tid .b32 = 2 := by
  unfold tensorByteShift
  have hmem : tensors[tid] ∈ tensors := List.getElem_mem hTid
  have heb4 : tensors[tid].elemBytes = 4 := by
    simpa [beq_iff_eq] using (List.all_eq_true.mp hAll tensors[tid] hmem)
  rw [List.getElem?_eq_getElem hTid]
  simp [heb4, TensorLayout.elemShift]

lemma prologue_ptr_loop {W : Nat} (ptrs : Nat → BitVec 64) (kernarg : Nat → BitVec 32)
    (N : Nat) (hPtr : N ≤ 8) (wgX : Nat)
    (hka : ∀ idx < N, kernarg (8 * idx) = (bvSplitPtr64 (ptrs idx)).1 ∧
                      kernarg (8 * idx + 4) = (bvSplitPtr64 (ptrs idx)).2)
    (st₀ : BvWaveState W)
    (hKa : st₀.kernarg = kernarg) (hS0 : st₀.sgprs 0 = 0#32) (hS1 : st₀.sgprs 1 = 0#32)
    (hS2 : st₀.sgprs 2 = BitVec.ofNat 32 wgX) :
    ∀ k ≤ N,
      let stmts := (List.range k).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
      let step := fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c
      let stP := stmts.foldl step st₀
      stP.hbm = st₀.hbm ∧ stP.lds = st₀.lds ∧ stP.kernarg = kernarg ∧ stP.vgprs = st₀.vgprs ∧
      stP.sgprs 0 = 0#32 ∧ stP.sgprs 1 = 0#32 ∧ stP.sgprs 2 = BitVec.ofNat 32 wgX ∧
      (∀ s, 20 ≤ s → stP.sgprs s = st₀.sgprs s) ∧
      (∀ idx < k,
        bvAddr64 (stP.sgprs (physPtrSaddr idx)) (stP.sgprs (physPtrSaddr idx + 1)) = ptrs idx) := by
  intro k
  induction k with
  | zero =>
      intro _
      exact ⟨rfl, rfl, hKa, rfl, hS0, hS1, hS2, fun _ _ => rfl, fun idx h => by omega⟩
  | succ k ih =>
      intro hk
      obtain ⟨hb, hl, hka', hv, hs0, hs1, hs2, hge20, hold⟩ := ih (by omega)
      simp only [List.range_succ, List.map_append, List.map_singleton,
        List.foldl_append, List.foldl_cons, List.foldl_nil]
      set stP := ((List.range k).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))).foldl
        (fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) st₀
      have hk8 : k < 8 := by omega
      obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hk8
      have hs01 : (bvAddr64 (stP.sgprs 0) (stP.sgprs 1)).toNat = 0 := by
        simp [hs0, hs1, bvAddr64]
      have hStep : execBvInstr
          ((compileAtomicInstr? (GStmt.sLoad (physPtrSaddr k) 2 0 (8 * k))).getD .sNop) stP =
          { stP with
            sgprs := bvSetIdx
              (bvSetIdx stP.sgprs (physPtrSaddr k) (kernarg (8 * k)))
              (physPtrSaddr k + 1) (kernarg (8 * k + 4)) } := by
        dsimp only [compileAtomicInstr?, Option.getD, execBvInstr]
        rw [bvLoadKernargs_2, hs01, Nat.zero_add, hka']
      rw [hStep]
      dsimp only
      refine ⟨hb, hl, hka', hv, ?_, ?_, ?_, ?_, ?_⟩
      · rw [bvSetIdx_of_ne _ _ (by omega : 0 ≠ physPtrSaddr k + 1),
            bvSetIdx_of_ne _ _ (by omega : 0 ≠ physPtrSaddr k)]; exact hs0
      · rw [bvSetIdx_of_ne _ _ (by omega : 1 ≠ physPtrSaddr k + 1),
            bvSetIdx_of_ne _ _ (by omega : 1 ≠ physPtrSaddr k)]; exact hs1
      · rw [bvSetIdx_of_ne _ _ (by omega : 2 ≠ physPtrSaddr k + 1),
            bvSetIdx_of_ne _ _ (by omega : 2 ≠ physPtrSaddr k)]; exact hs2
      · intro s hs
        rw [bvSetIdx_of_ne _ _ (by omega : s ≠ physPtrSaddr k + 1),
            bvSetIdx_of_ne _ _ (by omega : s ≠ physPtrSaddr k)]
        exact hge20 s hs
      · intro idx hidx
        by_cases hcur : idx = k
        · subst hcur
          rw [bvSetIdx_of_ne _ _ (by omega : physPtrSaddr idx ≠ physPtrSaddr idx + 1),
              bvSetIdx_same, bvSetIdx_same]
          obtain ⟨hk1, hk2⟩ := hka idx hk
          rw [hk1, hk2, bvAddr64_bvSplitPtr64]
        · have hiLt : idx < k := by omega
          have hi8 : idx < 8 := by omega
          obtain ⟨d1, d2, d3, d4⟩ := physPtrSaddr_disjoint hi8 hk8 hcur
          rw [bvSetIdx_of_ne _ _ d2, bvSetIdx_of_ne _ _ d1,
              bvSetIdx_of_ne _ _ d4, bvSetIdx_of_ne _ _ d3]
          exact hold idx hiLt

lemma prologue_u32_loop {W : Nat} (u32BaseOff : Nat) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (M : Nat) (hU32 : M ≤ 16)
    (hka : ∀ j < M, kernarg (u32BaseOff + 4 * j) = u32s j)
    (st₀ : BvWaveState W)
    (hKa : st₀.kernarg = kernarg) (hS0 : st₀.sgprs 0 = 0#32) (hS1 : st₀.sgprs 1 = 0#32) :
    ∀ k ≤ M,
      let stmts := (List.range k).map (fun j => GStmt.sLoad (20 + j % 16) 1 0 (u32BaseOff + 4 * j))
      let step := fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c
      let stU := stmts.foldl step st₀
      stU.hbm = st₀.hbm ∧ stU.lds = st₀.lds ∧ stU.kernarg = kernarg ∧ stU.vgprs = st₀.vgprs ∧
      (∀ s, s < 20 → stU.sgprs s = st₀.sgprs s) ∧
      (∀ j < k, stU.sgprs (20 + j) = u32s j) := by
  intro k
  induction k with
  | zero =>
      intro _
      exact ⟨rfl, rfl, hKa, rfl, fun _ _ => rfl, fun j h => by omega⟩
  | succ k ih =>
      intro hk
      obtain ⟨hb, hl, hka', hv, hlt20, hold⟩ := ih (by omega)
      simp only [List.range_succ, List.map_append, List.map_singleton,
        List.foldl_append, List.foldl_cons, List.foldl_nil]
      set stU := ((List.range k).map (fun j =>
          GStmt.sLoad (20 + j % 16) 1 0 (u32BaseOff + 4 * j))).foldl
        (fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) st₀
      have hk16 : k % 16 = k := Nat.mod_eq_of_lt (by omega)
      have hs01 : (bvAddr64 (stU.sgprs 0) (stU.sgprs 1)).toNat = 0 := by
        rw [hlt20 0 (by omega), hlt20 1 (by omega), hS0, hS1]; simp [bvAddr64]
      have hStep : execBvInstr
          ((compileAtomicInstr? (GStmt.sLoad (20 + k % 16) 1 0 (u32BaseOff + 4 * k))).getD .sNop) stU =
          { stU with sgprs := bvSetIdx stU.sgprs (20 + k) (kernarg (u32BaseOff + 4 * k)) } := by
        dsimp only [compileAtomicInstr?, Option.getD, execBvInstr]
        rw [bvLoadKernargs_1, hs01, Nat.zero_add, hka', hk16]
      rw [hStep]
      dsimp only
      refine ⟨hb, hl, hka', hv, ?_, ?_⟩
      · intro s hs
        rw [bvSetIdx_of_ne _ _ (by omega : s ≠ 20 + k)]
        exact hlt20 s hs
      · intro j hj
        by_cases hcur : j = k
        · subst hcur
          rw [bvSetIdx_same, hka j hk]
        · rw [bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 20 + k)]
          exact hold j (by omega)

omit [OpLean.Lang.HwFp] in
lemma collectPipelinedLoopInit_eq_skip_of_wfRef (u32Params : List String)
    (stg ptrLen u32Len : Nat) :
    ∀ s : HStmt, s.wfRef stg ptrLen u32Len = true →
      collectPipelinedLoopInit u32Params s = .skip
  | .skip, _ | .syncThreads, _ | .loadTile .., _ | .storeTile .., _
  | .tileMap .., _ | .tileReduce .., _ | .loadTileTail .., _ | .storeTileTail .., _ => rfl
  | .seq a b, hsWf => by
      simp only [HStmt.wfRef, Bool.and_eq_true] at hsWf
      simp [collectPipelinedLoopInit, seqSkip,
        collectPipelinedLoopInit_eq_skip_of_wfRef u32Params stg ptrLen u32Len a hsWf.1,
        collectPipelinedLoopInit_eq_skip_of_wfRef u32Params stg ptrLen u32Len b hsWf.2]
  | .parGrid _ _ _ b, hsWf =>
      collectPipelinedLoopInit_eq_skip_of_wfRef u32Params stg ptrLen u32Len b hsWf
  | .condBranch _ _ t e, hsWf => by
      simp only [HStmt.wfRef, Bool.and_eq_true] at hsWf
      simp [collectPipelinedLoopInit, seqSkip,
        collectPipelinedLoopInit_eq_skip_of_wfRef u32Params stg ptrLen u32Len t hsWf.1.2,
        collectPipelinedLoopInit_eq_skip_of_wfRef u32Params stg ptrLen u32Len e hsWf.2]
  | .forLoop .., hsWf | .pipelinedLoop .., hsWf | .loadMatrixTile .., hsWf
  | .storeMatrixTile .., hsWf | .tileZero .., hsWf | .stageToSmem .., hsWf
  | .loadFromSmem .., hsWf | .tileContract .., hsWf | .tileScan .., hsWf
  | .loadRows .., hsWf | .storeRows .., hsWf => by
      simp [HStmt.wfRef] at hsWf

lemma abi_init_wave_prologue {W : Nat} (hk : HKernel)
    (hwf : hk.wfForRefinement 1 W = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) :
    let initBv := abiInitBvWaveState W (buildAbiConfig hk) hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
    let initHst : HWaveState W :=
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 }
    BvGStmtWP (emitAbiLoadPrologue hk) initBv (HWaveMatchesBv hk W ptrs u32s initHst) := by
  intro initBv initHst
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hPtrLen⟩, hU32Len⟩, hSmem⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hBodyWf⟩, hNoHoist⟩
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hNoHoist
  let ptrList := (List.range hk.tensors.length).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  let u32List := (List.range hk.u32Params.length).map
    (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPtrMap : (hk.tensors.zipIdx.map fun x => GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)) = ptrList :=
    zipIdx_map_range hk.tensors (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  have hU32Map : (hk.u32Params.zipIdx.map fun x =>
      GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * hk.tensors.length + 4 * x.2)) = u32List :=
    zipIdx_map_range hk.u32Params (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPrologueEq : emitAbiLoadPrologue hk =
      ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip).seq (GStmt.skip.seq (GStmt.skip.seq GStmt.skip)) := by
    simp only [emitAbiLoadPrologue, hPtrMap, hU32Map, hSmem, ↓reduceIte, hNoHo,
      Option.isSome_none, Bool.false_eq_true, Bool.or_false,
      collectPipelinedLoopInit_eq_skip_of_wfRef hk.u32Params (Nat.log2 (1 * W))
        hk.tensors.length hk.u32Params.length hk.body hBodyWf]
  rw [hPrologueEq]
  have hEnableX : (buildAbiConfig hk).enableWgIdX = true := rfl
  have hInitS0 : initBv.sgprs 0 = 0#32 := by simp [initBv, abiInitBvWaveState]
  have hInitS1 : initBv.sgprs 1 = 0#32 := by simp [initBv, abiInitBvWaveState]
  have hInitS2 : initBv.sgprs 2 = BitVec.ofNat 32 wgX := by
    simp [initBv, abiInitBvWaveState, hEnableX]
  have hAllAtomic : ∀ x ∈ ptrList ++ u32List,
      ∃ op ins, x.atomicSbOp? = some op ∧ compileAtomicInstr? x = some ins := by
    intro x hx
    rcases List.mem_append.mp hx with hp | hu
    · simp only [ptrList, List.mem_map, List.mem_range] at hp
      rcases hp with ⟨i, _, rfl⟩
      exact ⟨_, _, rfl, rfl⟩
    · simp only [u32List, List.mem_map, List.mem_range] at hu
      rcases hu with ⟨j, _, rfl⟩
      exact ⟨_, _, rfl, rfl⟩
  have hFoldWp := abi_fold_atomic_wp (ptrList ++ u32List) initBv hAllAtomic .skip initBv (.skip initBv rfl)
  refine .seq _ _ hFoldWp ?_
  intro st₁ hst₁
  refine .seq _ _ (.skip st₁ rfl) ?_
  intro st₂ hst₂
  refine .seq _ _ (.skip st₂ rfl) ?_
  intro st₃ hst₃
  subst hst₃ hst₂ hst₁
  apply BvGStmtWP.skip _
  simp only [List.foldl_append]
  have hpRes := prologue_ptr_loop ptrs kernarg hk.tensors.length hPtrLen wgX hka.1 initBv
    rfl hInitS0 hInitS1 hInitS2 hk.tensors.length (le_refl _)
  set stP := ptrList.foldl
    (fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) initBv
  have huRes := prologue_u32_loop (8 * hk.tensors.length) u32s kernarg hk.u32Params.length hU32Len
    hka.2 stP hpRes.2.2.1 hpRes.2.2.2.2.1 hpRes.2.2.2.2.2.1 hk.u32Params.length (le_refl _)
  refine
    { hbm_eq := by rw [huRes.1, hpRes.1]; rfl
      lds_eq := by rw [huRes.2.1, hpRes.2.1]; rfl
      wg_eq := by rw [huRes.2.2.2.2.1 2 (by omega), hpRes.2.2.2.2.2.2.1]
      ptrs_eq := fun idx hidx => by
        have hi8 : idx < 8 := Nat.lt_of_lt_of_le hidx hPtrLen
        obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
        rw [huRes.2.2.2.2.1 _ (by omega), huRes.2.2.2.2.1 _ (by omega)]
        exact hpRes.2.2.2.2.2.2.2.2 idx hidx
      u32s_eq := fun j hj => huRes.2.2.2.2.2 j hj
      lane_eq := fun l => by rw [huRes.2.2.2.1, hpRes.2.2.2.1]; simp [initBv, abiInitBvWaveState]
      tregs_eq := fun l r _ => by
        rw [huRes.2.2.2.1, hpRes.2.2.2.1]
        have hne : (8 + 4 * r == 0) = false := beq_false_of_ne (by omega)
        simp [initBv, abiInitBvWaveState, hne, initHst]
      ptrs_st := rfl
      u32s_st := rfl }

private lemma emitGlobalTileAddr_bvStep {W : Nat} (hk : HKernel)
    (u32s : Nat → BitVec 32)
    (hElem4 : hk.tensors.all (fun t => t.elemBytes == 4) = true)
    (tid : Nat) (hTid : tid < hk.tensors.length)
    (baseIdx : Nat) (wgX : Nat)
    (bv : BvWaveState W)
    (hWg : bv.sgprs 2 = BitVec.ofNat 32 wgX)
    (hU32s : ∀ j, j < hk.u32Params.length → bv.sgprs (20 + j) = u32s j)
    (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hLane : ∀ l : Fin W, bv.vgprs l 0 = BitVec.ofNat 32 (baseIdx + l.val))
    (Q : BvWaveState W → Prop)
    (hQ : ∀ bv' : BvWaveState W,
      bv'.hbm = bv.hbm → bv'.lds = bv.lds → bv'.kernarg = bv.kernarg →
      bv'.sgprs 2 = bv.sgprs 2 →
      (∀ s, s < 20 → bv'.sgprs s = bv.sgprs s) →
      (∀ j, j < hk.u32Params.length → bv'.sgprs (20 + j) = u32s j) →
      (∀ l : Fin W, bv'.vgprs l 0 = bv.vgprs l 0) →
      (∀ l : Fin W, ∀ r : Nat, r < 40 → bv'.vgprs l (8 + 4 * r) = bv.vgprs l (8 + 4 * r)) →
      (∀ l : Fin W, bv'.vgprs l 2 = BitVec.ofNat 32 (wgX * hk.ctaThreads + (baseIdx + l.val)) <<<
          ((2#32).toNat &&& 31)) →
      Q bv') :
    BvGStmtWP (emitGlobalTileAddr hk.tensors hk.ctaThreads tid .b32 []) bv Q := by
  unfold emitGlobalTileAddr emitLoopOffsets
  have hsh : tensorByteShift hk.tensors tid .b32 = 2 := tensorByteShift_eq_two hElem4 hTid
  rw [hsh]
  have h2ne0 : ((2 : Nat) == 0) = false := by decide
  simp only [h2ne0, Bool.false_eq_true, ↓reduceIte]
  refine .seq _ _ (emitScalarMulConst_bvWP_any 36 2 hk.ctaThreads bv (by decide) (by decide)) ?_
  rintro st1 ⟨h1h, h1l, h1k, h1v, h1s36, h1s⟩
  have hS36 : st1.sgprs 36 = BitVec.ofNat 32 (wgX * hk.ctaThreads) := by
    rw [h1s36, hWg, ← BitVec.ofNat_mul]
  refine .seq _ _ (.skip _ rfl) ?_
  intro st2 hst2; subst hst2
  refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
  intro st3 hst3; subst hst3
  apply BvGStmtWP.atomic _ rfl rfl
  apply hQ
  · simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1h]
  · simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1l]
  · simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1k]
  · simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1s 2 (by decide) (by decide) (by decide)]
  · intro s hs
    simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1s s (by omega) (by omega) (by omega)]
  · intro j hj
    have h20 : 20 + j < 36 := by omega
    simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1s (20 + j) (by omega) (by omega) (by omega),
      hU32s j hj]
  · intro l
    simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1v,
      bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 2),
      bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4)]
  · intro l r hr
    simp [execBvInstr, bvWriteSpanDwords_vgpr1, h1v,
      bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 2),
      bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 4)]
  · intro l
    have h2 : (BitVec.ofNat 32 2).toNat &&& 31 = (2#32).toNat % 32 := by decide
    simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
    simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, GRegSpan.v,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      bvSetLaneReg_same, bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4), hS36, h1v,
      hLane l, bv32_add_ofNat, h2, Nat.add_zero]

private lemma emitGlobalTileAddr_bvWP (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hPtrLen : hk.tensors.length ≤ regMapPtrSlots) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hElem4 : hk.tensors.all (fun t => t.elemBytes == 4) = true)
    (_hCtaPos : 0 < hk.ctaThreads)
    (tid : Nat) (hTid : tid < hk.tensors.length)
    (hst : HWaveState hk.ctaThreads) (bv : BvWaveState hk.ctaThreads)
    (hMatch : HWaveMatchesBv hk hk.ctaThreads ptrs u32s hst bv)
    (hBound : 4 * (hst.wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32) :
    BvGStmtWP (emitGlobalTileAddr hk.tensors hk.ctaThreads tid .b32 []) bv (fun bv' =>
      HWaveMatchesBv hk hk.ctaThreads ptrs u32s hst bv' ∧
      (∀ l : Fin hk.ctaThreads, (bv'.vgprs l 2).zeroExtend 64 =
        BitVec.ofNat 64 (4 * (hst.wgX * hk.ctaThreads + l.val)))) := by
  apply emitGlobalTileAddr_bvStep hk u32s hElem4 tid hTid 0 hst.wgX
    bv hMatch.wg_eq hMatch.u32s_eq hU32Len (fun l => by simpa using hMatch.lane_eq l)
  intro bv' hbm hlds hka hwg hlt20 hu32 hlane htregs hv2
  refine ⟨?_, ?_⟩
  · refine
      { hbm_eq := hbm ▸ hMatch.hbm_eq
        lds_eq := hlds ▸ hMatch.lds_eq
        wg_eq := hwg ▸ hMatch.wg_eq
        ptrs_eq := fun idx hidx => by
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
          rw [hlt20 _ (by omega), hlt20 _ (by omega)]
          exact hMatch.ptrs_eq idx hidx
        u32s_eq := hu32
        lane_eq := fun l => by rw [hlane l, hMatch.lane_eq l]
        tregs_eq := fun l r hr => by rw [htregs l r hr, hMatch.tregs_eq l r hr]
        ptrs_st := hMatch.ptrs_st
        u32s_st := hMatch.u32s_st }
  · intro l
    have hlt : 4 * (hst.wgX * hk.ctaThreads + l.val) < 2 ^ 32 := by omega
    rw [hv2 l, Nat.zero_add]
    exact bv32_shl2_toNat (hst.wgX * hk.ctaThreads + l.val) hlt

private lemma emitButterflyReduce_bvWP (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hPtrLen : hk.tensors.length ≤ regMapPtrSlots) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hStgPos : 0 < Nat.log2 hk.ctaThreads)
    (hStgLt : Nat.log2 hk.ctaThreads < 16)
    (hPowEq : hk.ctaThreads = 2 ^ (Nat.log2 hk.ctaThreads))
    (dst src : TileReg) (hdst : dst.id < regMapVecSlots) (hsrc : src.id < regMapVecSlots)
    (kind : HReduceKind) (flopsPerLane : Nat)
    (hst : HWaveState hk.ctaThreads) (bv : BvWaveState hk.ctaThreads)
    (hMatch : HWaveMatchesBv hk hk.ctaThreads ptrs u32s hst bv) :
    let stg := Nat.log2 hk.ctaThreads
    let initFn := fun idx => if hidx : idx < hk.ctaThreads then hst.tregs ⟨idx, hidx⟩ src.id else 0#32
    let tree := butterflyTree kind initFn stg
    let hst' : HWaveState hk.ctaThreads :=
      { hst with
        lds := fun a => if a % 4 == 0 && a / 4 < hk.ctaThreads then tree (a / 4) else hst.lds a
        tregs := hSetReg hst.tregs dst.id (fun l => tree l.val) }
    BvGStmtWP (emitButterflyReduce hk.ctaThreads dst src kind flopsPerLane stg) bv
      (HWaveMatchesBv hk hk.ctaThreads ptrs u32s hst') := by
  intro stg initFn tree hst'
  have hStg32k : stg < 32768 := by show Nat.log2 hk.ctaThreads < 32768; omega
  have hStgMax : max 1 stg = stg := Nat.max_eq_right hStgPos
  have hBoundCta : 4 * hk.ctaThreads < 2 ^ 32 := by
    have hlt16 : 2 ^ stg < 2 ^ 16 := Nat.pow_lt_pow_right (by omega : 1 < 2) hStgLt
    have h16 : (2 ^ 16 : Nat) = 65536 := by decide
    have h32 : (2 ^ 32 : Nat) = 4294967296 := by decide
    have hltNum : 2 ^ stg < 65536 := h16 ▸ hlt16
    have hCtaLt : hk.ctaThreads < 65536 := hPowEq ▸ hltNum
    rw [h32]; omega
  have hPow2_32 : 2 ^ stg < 2 ^ 32 := by
    exact Nat.pow_lt_pow_right (by omega : 1 < 2) (by omega : stg < 32)
  have hInitFnLane : ∀ l : Fin hk.ctaThreads, initFn l.val = hst.tregs l src.id := by
    intro l
    simp only [initFn, l.isLt, ↓reduceDIte]
  unfold emitButterflyReduce
  rw [hStgMax]
  have hCopy : BvGStmtWP
      (if dst.id == src.id then GStmt.skip else .valu (physVec1 dst) .mov [physVec1 src] 0) bv
      (fun bv1 =>
        bv1.hbm = bv.hbm ∧ bv1.lds = bv.lds ∧ bv1.kernarg = bv.kernarg ∧
        (∀ s, s < 36 → bv1.sgprs s = bv.sgprs s) ∧
        bv1.vgprs = (if dst.id == src.id then bv.vgprs else
          bvSetLaneReg bv.vgprs (8 + 4 * dst.id) (fun l => bv.vgprs l (8 + 4 * src.id)))) := by
    by_cases heq : dst.id == src.id
    · simp only [heq, ↓reduceIte]
      exact .skip bv ⟨rfl, rfl, rfl, fun _ _ => rfl, rfl⟩
    · simp only [heq, Bool.false_eq_true, ↓reduceIte]
      apply BvGStmtWP.atomic bv rfl rfl
      refine ⟨rfl, rfl, rfl, fun _ _ => rfl, ?_⟩
      simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, Nat.mod_eq_of_lt hsrc, bvWriteSpanDwords_vgpr1]
      simp [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v, Nat.add_zero]
  refine .seq _ _ hCopy ?_
  intro bv1 hbv1
  rcases hbv1 with ⟨hbm1, hlds1, hka1, hs1, hvg1⟩
  have hvg1_dst : ∀ l : Fin hk.ctaThreads, bv1.vgprs l (8 + 4 * dst.id) = initFn l.val := by
    intro l
    rw [hvg1, hInitFnLane l]
    by_cases heq : dst.id == src.id
    · have hid : dst.id = src.id := beq_iff_eq.mp heq
      simp only [heq, ↓reduceIte, hid, beq_self_eq_true]
      exact hMatch.tregs_eq l src.id hsrc
    · simp only [heq, Bool.false_eq_true, ↓reduceIte, bvSetLaneReg_same]
      exact hMatch.tregs_eq l src.id hsrc
  have hvg1_other : ∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → r ≠ dst.id →
      bv1.vgprs l (8 + 4 * r) = bv.vgprs l (8 + 4 * r) := by
    intro l r _ hne
    rw [hvg1]
    by_cases heq : dst.id == src.id
    · simp [heq]
    · simp only [heq, Bool.false_eq_true, ↓reduceIte]
      exact bvSetLaneReg_of_ne _ _ (by omega) l
  have hvg1_0 : ∀ l : Fin hk.ctaThreads, bv1.vgprs l 0 = BitVec.ofNat 32 l.val := by
    intro l
    rw [hvg1]
    by_cases heq : dst.id == src.id
    · simp [heq, hMatch.lane_eq l]
    · simp only [heq, Bool.false_eq_true, ↓reduceIte]
      rw [bvSetLaneReg_of_ne _ _ (by omega) l, hMatch.lane_eq l]
  refine .seq _ _ (.atomic bv1 rfl rfl rfl) ?_
  intro bv2 hbv2; subst hbv2
  have hOneInit : BvGStmtWP
      (if kind.isFloat then
        .seq (.letScalar 79 (.movk 16256) 0 0)
        (.seq (.letScalar 79 (.shl 16) 79 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 0 1)] 0)
              (.valuOp (GRegSpan.v 6 1) .add [.reg (GRegSpan.s 79 1), .reg (GRegSpan.v 6 1)] 0)))
      else .skip)
      (execBvInstr (Cdna3Instr.vAluOp GValuOp.shl (GRegSpan.v 1 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv1)
      (fun bv3 =>
        bv3.hbm = bv.hbm ∧ bv3.lds = bv.lds ∧ bv3.kernarg = bv.kernarg ∧
        (∀ s, s < 36 → bv3.sgprs s = bv.sgprs s) ∧
        (∀ l : Fin hk.ctaThreads, bv3.vgprs l 0 = BitVec.ofNat 32 l.val) ∧
        (∀ l : Fin hk.ctaThreads, (bv3.vgprs l 1).toNat = 4 * l.val) ∧
        (∀ l : Fin hk.ctaThreads, bv3.vgprs l (8 + 4 * dst.id) = initFn l.val) ∧
        (∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → r ≠ dst.id →
          bv3.vgprs l (8 + 4 * r) = bv.vgprs l (8 + 4 * r)) ∧
        (kind.isFloat = true → ∀ l : Fin hk.ctaThreads, bv3.vgprs l 6 = natToF32Bits 1)) := by
    have hv1_nat : ∀ l : Fin hk.ctaThreads,
        (bv1.vgprs l 0 <<< ((BitVec.ofNat 32 2).toNat &&& 31)).toNat = 4 * l.val := by
      intro l
      have hl4 : 4 * l.val < 2 ^ 32 := by have := l.isLt; omega
      have h2 : ((BitVec.ofNat 32 2).toNat &&& 31) = (2#32).toNat % 32 := by decide
      rw [hvg1_0 l, h2, bv32_shl2_nat_toNat l.val hl4]
    by_cases hfl : kind.isFloat
    · simp only [hfl, ↓reduceIte]
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro s1 hs1; subst hs1
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro s2 hs2; subst hs2
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro s3 hs3; subst hs3
      apply BvGStmtWP.atomic _ rfl rfl
      refine ⟨hbm1, hlds1, hka1, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro s hs; simp [execBvInstr, bvSetIdx_of_ne _ _ (by omega : s ≠ 79), hs1 s hs]
      · intro l; simp [execBvInstr, bvWriteSpanDwords_vgpr1,
          bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 6),
          bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 1), hvg1_0 l]
      · intro l
        simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
        simp only [bvSetLaneReg_of_ne _ _ (by omega : 1 ≠ 6), bvSetLaneReg_same,
          bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
          Nat.add_zero, hv1_nat l]
      · intro l; simp [execBvInstr, bvWriteSpanDwords_vgpr1,
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * dst.id ≠ 1),
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * dst.id ≠ 6), hvg1_dst l]
      · intro l r hr hne; simp [execBvInstr, bvWriteSpanDwords_vgpr1,
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 1),
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 6), hvg1_other l r hr hne]
      · intro _ l
        have h16 : (16 &&& 31 : Nat) = 16 := by decide
        simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
          GRegSpan.s, GRegSpan.v, bvSetLaneReg_same, bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 6),
          bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 1), bvSetIdx_same, h16]
        exact f32_xor_self_add (bv1.vgprs l 0)
    · have hflF : kind.isFloat = false := Bool.eq_false_iff.mpr hfl
      simp only [hflF, Bool.false_eq_true, ↓reduceIte]
      apply BvGStmtWP.skip
      refine ⟨hbm1, hlds1, hka1, fun s hs => by simp [execBvInstr, hs1 s hs],
        fun l => by simp [execBvInstr, bvWriteSpanDwords_vgpr1,
          bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 1), hvg1_0 l],
        fun l => by
          simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
          simp only [bvSetLaneReg_same, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
            List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
            Nat.add_zero, hv1_nat l],
        fun l => by simp [execBvInstr, bvWriteSpanDwords_vgpr1,
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * dst.id ≠ 1), hvg1_dst l],
        fun l r hr hne => by simp [execBvInstr, bvWriteSpanDwords_vgpr1,
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 1), hvg1_other l r hr hne],
        fun hcontra => by simp [hflF] at hcontra⟩
  refine .seq _ _ hOneInit ?_
  intro bv3 ⟨hbm3, hlds3, hka3, hs3, h0_3, h1_3, hdst3, hoth3, h6_3⟩
  refine .seq _ _ (.atomic bv3 rfl rfl rfl) ?_
  intro bv4 hbv4; subst hbv4
  refine .seq _ _ (.barrier _ rfl) ?_
  intro bv5 hbv5; subst hbv5
  refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
  intro bv6 hbv6; subst hbv6
  refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
  intro bv7 hbv7; subst hbv7
  refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
  intro bv8 hbv8; subst hbv8
  let Inv : Nat → BvWaveState hk.ctaThreads → Prop := fun k s =>
    s.hbm = bv.hbm ∧ s.kernarg = bv.kernarg ∧
    (∀ sr, sr < 36 → s.sgprs sr = bv.sgprs sr) ∧
    s.sgprs 76 = BitVec.ofNat 32 k ∧
    s.sgprs 77 = BitVec.ofNat 32 stg ∧
    s.sgprs 78 = BitVec.ofNat 32 (2 ^ k) ∧
    (∀ l : Fin hk.ctaThreads, s.vgprs l 0 = BitVec.ofNat 32 l.val) ∧
    (∀ l : Fin hk.ctaThreads, (s.vgprs l 1).toNat = 4 * l.val) ∧
    (kind.isFloat = true → ∀ l : Fin hk.ctaThreads, s.vgprs l 6 = natToF32Bits 1) ∧
    (∀ l : Fin hk.ctaThreads, s.vgprs l (8 + 4 * dst.id) = butterflyTree kind initFn k l.val) ∧
    (∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → r ≠ dst.id →
      s.vgprs l (8 + 4 * r) = bv.vgprs l (8 + 4 * r)) ∧
    (∀ a : Nat, s.lds a = if a % 4 == 0 && a / 4 < hk.ctaThreads
        then butterflyTree kind initFn k (a / 4) else bv.lds a)
  have hStepCond : ∀ k < stg, ∀ s, Inv k s → s.sgprs 76 < s.sgprs 77 := by
    intro k hkLt s ⟨_, _, _, hs76, hs77, _⟩
    rw [hs76, hs77, BitVec.lt_def]
    have hk32 : k < 2 ^ 32 := by omega
    have hs32 : stg < 2 ^ 32 := by omega
    have h32 : (2 ^ 32 : Nat) = 4294967296 := by decide
    have hk4 : k < 4294967296 := h32 ▸ hk32
    have hs4 : stg < 4294967296 := h32 ▸ hs32
    simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk4, Nat.mod_eq_of_lt hs4, hkLt]
  have hStep : ∀ k < stg, ∀ s, Inv k s →
      BvGStmtWP
        (.seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 2, .reg (GRegSpan.v 3 1)] 0)
        (.seq (.ldsRead (GRegSpan.v 5 1) 3 0 .b32 (.linear hk.ctaThreads) 0)
        (.seq (if kind.isFloat then
                .valuOp (physVec1 dst) .fma [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
              else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
                .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane)
        (.seq .barrier
        (.seq (.ldsWrite 1 (physVec1 dst) 0 .b32 (.linear hk.ctaThreads) 0)
        (.seq .barrier
              (.letScalar 78 (.shl 1) 78 0))))))))
        { s with scc := true }
        (fun s' => Inv (k + 1) (execBvInstr (.sAddImm1U32 76 76) s')) := by
    intro k hkLt s ⟨ihbm, ika, ihs, hs76, hs77, hs78, ih0, ih1, ih6, ihdst, ihoth, ihlds⟩
    have h2k_lt : 2 ^ k < 2 ^ stg := Nat.pow_lt_pow_right (by omega : 1 < 2) hkLt
    refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
    intro t1 ht1; subst ht1
    refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
    intro t2 ht2; subst ht2
    refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
    intro t3 ht3; subst ht3
    have hComb : BvGStmtWP
        (if kind.isFloat then
          .valuOp (physVec1 dst) .fma [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
        else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
          .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane)
        (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 3 0)
          (execBvInstr (.vAluOp .shl (GRegSpan.v 3 1) [.imm 2, .reg (GRegSpan.v 3 1)])
            (execBvInstr (.vAluOp .xor (GRegSpan.v 3 1) [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)]) { s with scc := true })))
        (fun t4 =>
          t4.hbm = bv.hbm ∧ t4.lds = s.lds ∧ t4.kernarg = bv.kernarg ∧
          (∀ sr, sr < 36 → t4.sgprs sr = bv.sgprs sr) ∧
          t4.sgprs 76 = BitVec.ofNat 32 k ∧ t4.sgprs 77 = BitVec.ofNat 32 stg ∧
          t4.sgprs 78 = BitVec.ofNat 32 (2 ^ k) ∧
          (∀ l : Fin hk.ctaThreads, t4.vgprs l 0 = BitVec.ofNat 32 l.val) ∧
          (∀ l : Fin hk.ctaThreads, (t4.vgprs l 1).toNat = 4 * l.val) ∧
          (kind.isFloat = true → ∀ l : Fin hk.ctaThreads, t4.vgprs l 6 = natToF32Bits 1) ∧
          (∀ l : Fin hk.ctaThreads, t4.vgprs l (8 + 4 * dst.id) = butterflyTree kind initFn (k + 1) l.val) ∧
          (∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → r ≠ dst.id →
            t4.vgprs l (8 + 4 * r) = bv.vgprs l (8 + 4 * r))) := by
      set t1 := execBvInstr (.vAluOp .xor (GRegSpan.v 3 1) [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)]) { s with scc := true }
      set t2 := execBvInstr (.vAluOp .shl (GRegSpan.v 3 1) [.imm 2, .reg (GRegSpan.v 3 1)]) t1
      set t3 := execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 3 0) t2
      have ht3_lds : ∀ l : Fin hk.ctaThreads, t3.vgprs l 5 = butterflyTree kind initFn k (l.val ^^^ 2 ^ k) := by
        intro l
        have hlStg : l.val < 2 ^ stg := hPowEq ▸ l.isLt
        have hxorLt : l.val ^^^ 2 ^ k < 2 ^ stg := Nat.xor_lt_two_pow hlStg h2k_lt
        have h4xor : 4 * (l.val ^^^ 2 ^ k) < 2 ^ 32 := by rw [← hPowEq] at hxorLt; omega
        have hv3_eq : t1.vgprs l 3 = BitVec.ofNat 32 (l.val ^^^ 2 ^ k) := by
          simp only [t1, execBvInstr, bvWriteSpanDwords_vgpr1]
          simp [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, GRegSpan.v,
            Nat.add_zero, hs78, ih0 l, bv32_xor_comm_lt k l.val stg h2k_lt hlStg hPow2_32]
        have hv3_nat : (t2.vgprs l 3).toNat = 4 * (l.val ^^^ 2 ^ k) := by
          simp only [t2, execBvInstr, bvWriteSpanDwords_vgpr1]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
            List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
            Nat.add_zero, bvSetLaneReg_same]
          rw [hv3_eq]
          have h2 : ((BitVec.ofNat 32 2).toNat &&& 31) = (2#32).toNat % 32 := by decide
          rw [h2, bv32_shl2_nat_toNat (l.val ^^^ 2 ^ k) h4xor]
        have ht3_v5 : t3.vgprs l 5 = s.lds (4 * (l.val ^^^ 2 ^ k)) := by
          have hslds2 : t2.lds = s.lds := rfl
          simp only [t3, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same,
            Nat.add_zero, Nat.mul_zero, hslds2]
          rw [hv3_nat]
        rw [ht3_v5, ihlds (4 * (l.val ^^^ 2 ^ k))]
        have hdiv4 : (4 * (l.val ^^^ 2 ^ k)) / 4 = l.val ^^^ 2 ^ k := by omega
        have hltCta : l.val ^^^ 2 ^ k < hk.ctaThreads := by rw [← hPowEq] at hxorLt; exact hxorLt
        have haCond : ((4 * (l.val ^^^ 2 ^ k)) % 4 == 0 && (4 * (l.val ^^^ 2 ^ k)) / 4 < hk.ctaThreads) = true := by
          apply Bool.and_eq_true_iff.mpr
          refine ⟨beq_iff_eq.mpr (by omega), decide_eq_true (by rw [hdiv4]; exact hltCta)⟩
        rw [haCond]
        simp only [↓reduceIte, hdiv4]
      have ht3_keep : ∀ l : Fin hk.ctaThreads, ∀ r : Nat, r ≠ 5 → r ≠ 3 → t3.vgprs l r = s.vgprs l r := by
        intro l r hr5 hr3
        have h3 : t3.vgprs l r = t2.vgprs l r := by
          simp only [t3, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
          exact bvSetLaneReg_of_ne _ _ hr5 l
        have h2 : t2.vgprs l r = t1.vgprs l r := by
          simp only [t2, execBvInstr, bvWriteSpanDwords_vgpr1]
          exact bvSetLaneReg_of_ne _ _ hr3 l
        have h1 : t1.vgprs l r = s.vgprs l r := by
          simp only [t1, execBvInstr, bvWriteSpanDwords_vgpr1]
          exact bvSetLaneReg_of_ne _ _ hr3 l
        exact h3.trans (h2.trans h1)
      by_cases hfl : kind.isFloat
      · simp only [hfl, ↓reduceIte]
        apply BvGStmtWP.atomic t3 rfl rfl
        refine ⟨ihbm, rfl, ika, fun sr hsr => ihs sr hsr, hs76, hs77, hs78, ?_, ?_, ?_, ?_, ?_⟩
        · intro l
          simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id),
            ht3_keep l 0 (by omega) (by omega), ih0 l]
        · intro l
          simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 1 ≠ 8 + 4 * dst.id),
            ht3_keep l 1 (by omega) (by omega), ih1 l]
        · intro _ l
          simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 6 ≠ 8 + 4 * dst.id),
            ht3_keep l 6 (by omega) (by omega), ih6 hfl l]
        · intro l
          simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
            List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
            Nat.add_zero, bvSetLaneReg_same]
          have hdst3' : t3.vgprs l (8 + 4 * dst.id) = butterflyTree kind initFn k l.val := by
            rw [ht3_keep l (8 + 4 * dst.id) (by omega) (by omega), ihdst l]
          have hv6' : t3.vgprs l 6 = natToF32Bits 1 := by
            rw [ht3_keep l 6 (by omega) (by omega), ih6 hfl l]
          rw [ht3_lds l, hv6', hdst3']
          simp [butterflyTree, butterflyStepVal, hfl]
        · intro l r hr hne
          simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
            ht3_keep l (8 + 4 * r) (by omega) (by omega), ihoth l r hr hne]
      · have hflF : kind.isFloat = false := Bool.eq_false_iff.mpr hfl
        by_cases hfm : (kind == .fmax) = true
        all_goals
          simp only [hflF, hfm, Bool.false_eq_true, ↓reduceIte]
          apply BvGStmtWP.atomic t3 rfl rfl
          refine ⟨ihbm, rfl, ika, fun sr hsr => ihs sr hsr, hs76, hs77, hs78, ?_, ?_, ?_, ?_, ?_⟩
          · intro l
            simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id),
              ht3_keep l 0 (by omega) (by omega), ih0 l]
          · intro l
            simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 1 ≠ 8 + 4 * dst.id),
              ht3_keep l 1 (by omega) (by omega), ih1 l]
          · intro hcontra; simp [hflF] at hcontra
          · intro l
            simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
              List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
              Nat.add_zero, bvSetLaneReg_same]
            have hdst3' : t3.vgprs l (8 + 4 * dst.id) = butterflyTree kind initFn k l.val := by
              rw [ht3_keep l (8 + 4 * dst.id) (by omega) (by omega), ihdst l]
            rw [ht3_lds l, hdst3']
            simp [butterflyTree, butterflyStepVal, hflF, hfm]
          · intro l r hr hne
            simp only [execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
              ht3_keep l (8 + 4 * r) (by omega) (by omega), ihoth l r hr hne]
    refine .seq _ _ hComb ?_
    intro t4 ⟨t4hbm, t4lds, t4ka, t4s, t4_76, t4_77, t4_78, t4_0, t4_1, t4_6, t4dst, t4oth⟩
    refine .seq _ _ (.barrier t4 rfl) ?_
    intro t5 ht5; subst ht5
    refine .seq _ _ (.atomic t4 rfl rfl rfl) ?_
    intro t6 ht6; subst ht6
    refine .seq _ _ (.barrier _ rfl) ?_
    intro t7 ht7; subst ht7
    apply BvGStmtWP.atomic _ rfl rfl
    refine ⟨t4hbm, t4ka, ?_, ?_, ?_, ?_, t4_0, t4_1, t4_6, t4dst, t4oth, ?_⟩
    · intro sr hsr; simp [execBvInstr, bvSetIdx_of_ne _ _ (by omega : sr ≠ 76),
        bvSetIdx_of_ne _ _ (by omega : sr ≠ 78), t4s sr hsr]
    · simp [execBvInstr, t4_76, bv32_add_ofNat]
    · simp [execBvInstr, t4_77]
    · simp only [execBvInstr, bvSetIdx_of_ne _ _ (by omega : 78 ≠ 76), bvSetIdx_same, t4_78]
      have h1 : (1 &&& 31 : Nat) = 1 := by decide
      rw [h1, bv32_ofNat_shl, Nat.pow_one, ← Nat.pow_succ]
    · intro a
      simp only [execBvInstr, bvWriteLanesNatWidth_b32, bvReadSpanDword, physVec1, GRegSpan.v,
        Nat.mod_eq_of_lt hdst, Nat.add_zero]
      have hInj : ∀ l₁ l₂ : Fin hk.ctaThreads,
          (t4.vgprs l₁ 1).toNat = (t4.vgprs l₂ 1).toNat → l₁ = l₂ := by
        intro l₁ l₂ hl
        rw [t4_1 l₁, t4_1 l₂] at hl
        exact Fin.ext (by omega)
      by_cases ha : a % 4 == 0 && a / 4 < hk.ctaThreads
      · simp only [ha, ↓reduceIte]
        have ha4 : a % 4 = 0 := by simpa using (Bool.and_eq_true _ _ |>.mp ha).1
        have halt : a / 4 < hk.ctaThreads := by simpa using (Bool.and_eq_true _ _ |>.mp ha).2
        let l₀ : Fin hk.ctaThreads := ⟨a / 4, halt⟩
        have ha_eq : (t4.vgprs l₀ 1).toNat = a := by rw [t4_1 l₀]; simp [l₀]; omega
        rw [← ha_eq, bvWriteLanesNat_eq_of_inj _ _ _ hInj l₀, t4dst l₀, ha_eq]
      · simp only [ha, Bool.false_eq_true, ↓reduceIte]
        rw [bvWriteLanesNat_outside]
        · rw [t4lds, ihlds a]; simp [ha]
        · intro l heq
          rw [t4_1 l] at heq
          have hcontra : (a % 4 == 0 && a / 4 < hk.ctaThreads) = true := by
            apply Bool.and_eq_true_iff.mpr; constructor <;> simp [← heq] <;> omega
          simp [hcontra] at ha
  refine BvGStmtWP.forRange Inv stg ?_ hStepCond hStep ?_
  · have hLdsInit : ∀ a : Nat,
        (execBvInstr (.dsWrite .b32 1 (physVec1 dst) 0) bv3).lds a =
        if a % 4 == 0 && a / 4 < hk.ctaThreads then butterflyTree kind initFn 0 (a / 4) else bv.lds a := by
      intro a
      simp only [execBvInstr, bvWriteLanesNatWidth_b32, bvReadSpanDword, physVec1, GRegSpan.v,
        Nat.mod_eq_of_lt hdst, Nat.add_zero]
      have hInj : ∀ l₁ l₂ : Fin hk.ctaThreads,
          (bv3.vgprs l₁ 1).toNat = (bv3.vgprs l₂ 1).toNat → l₁ = l₂ := by
        intro l₁ l₂ hl
        rw [h1_3 l₁, h1_3 l₂] at hl
        exact Fin.ext (by omega)
      by_cases ha : a % 4 == 0 && a / 4 < hk.ctaThreads
      · simp only [ha, ↓reduceIte]
        have ha4 : a % 4 = 0 := by simpa using (Bool.and_eq_true _ _ |>.mp ha).1
        have halt : a / 4 < hk.ctaThreads := by simpa using (Bool.and_eq_true _ _ |>.mp ha).2
        let l₀ : Fin hk.ctaThreads := ⟨a / 4, halt⟩
        have ha_eq : (bv3.vgprs l₀ 1).toNat = a := by rw [h1_3 l₀]; simp [l₀]; omega
        rw [← ha_eq, bvWriteLanesNat_eq_of_inj _ _ _ hInj l₀, hdst3 l₀, butterflyTree, ha_eq]
      · simp only [ha, Bool.false_eq_true, ↓reduceIte]
        rw [bvWriteLanesNat_outside]
        · exact hlds3 ▸ rfl
        · intro l heq
          rw [h1_3 l] at heq
          have hcontra : (a % 4 == 0 && a / 4 < hk.ctaThreads) = true := by
            apply Bool.and_eq_true_iff.mpr; constructor <;> simp [← heq] <;> omega
          simp [hcontra] at ha
    refine ⟨hbm3, hka3, ?_, ?_, ?_, ?_, h0_3, h1_3, h6_3, hdst3, hoth3, hLdsInit⟩
    · intro sr hsr
      simp [compileAtomicInstr?, Option.getD, execBvInstr, bvSetIdx_of_ne _ _ (by omega : sr ≠ 77),
        bvSetIdx_of_ne _ _ (by omega : sr ≠ 76), bvSetIdx_of_ne _ _ (by omega : sr ≠ 78), hs3 sr hsr]
    · simp [compileAtomicInstr?, Option.getD, execBvInstr, bv_signExtend_ofNat16_lt _ hStg32k]
    · simp [compileAtomicInstr?, Option.getD, execBvInstr, bv_signExtend_ofNat16_lt _ hStg32k]
    · simp [compileAtomicInstr?, Option.getD, execBvInstr, bv_signExtend_ofNat16_lt _ hStg32k]
  intro sF ⟨fhbm, fka, fs, fs76, fs77, _, flane, _, _, fdst, foth, flds⟩
  refine ⟨?_, ?_⟩
  · rw [fs76, fs77]; simp [BitVec.lt_def]
  · refine
      { hbm_eq := fhbm.trans hMatch.hbm_eq
        lds_eq := funext fun a => by simpa [hst', hMatch.lds_eq] using flds a
        wg_eq := by simpa [execBvInstr, fs 2 (by omega)] using hMatch.wg_eq
        ptrs_eq := fun idx hidx => by
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
          rw [fs (physPtrSaddr idx) (by omega), fs (physPtrSaddr idx + 1) (by omega)]
          exact hMatch.ptrs_eq idx hidx
        u32s_eq := fun j hj => by rw [fs (20 + j) (by omega)]; exact hMatch.u32s_eq j hj
        lane_eq := flane
        tregs_eq := fun l r hr => by
          by_cases heq : r = dst.id
          · subst heq
            simp only [hst', fdst l, hSetReg, BEq.beq, beq_self_eq_true, decide_true, ↓reduceIte, tree]
          · have hbeq : (r == dst.id) = false := beq_false_of_ne heq
            simp only [hst', foth l r hr heq, hMatch.tregs_eq l r hr, hSetReg, hbeq, Bool.false_eq_true, ↓reduceIte]
        ptrs_st := hMatch.ptrs_st
        u32s_st := hMatch.u32s_st }

private lemma HExec_wgX_eq {hk : HKernel} {loopOff : Nat} {s : HStmt}
    {hst₀ hstF : HWaveState hk.ctaThreads} (h : HExec hk loopOff s hst₀ hstF) :
    hstF.wgX = hst₀.wgX := by
  induction h with
  | seq _ _ ih1 ih2 => exact ih2.trans ih1
  | parGrid _ ih => exact ih
  | condBranch_true _ _ ih => exact ih
  | condBranch_false _ _ ih => exact ih
  | _ => rfl

private lemma bvEval_tileMap_word {W : Nat} (bv : BvWaveState W)
    (dst : TileReg) (op : HMapOp) (srcs : List TileReg)
    (hArity : (match op with
      | .mov | .exp | .frcp => decide (srcs.length ≥ 1)
      | .add | .mul | .xor | .fadd | .fsub | .fmul | .fmax => decide (srcs.length ≥ 2)
      | .fma | .perm => decide (srcs.length ≥ 3)) = true)
    (hsrcs : srcs.all (fun s => !s.isAccum && s.id < regMapVecSlots) = true)
    (tregs : Fin W → Nat → BitVec 32)
    (ht : ∀ l : Fin W, ∀ r : Nat, r < 40 → bv.vgprs l (8 + 4 * r) = tregs l r) (l : Fin W) :
    let vSrcs := padMapSrcs op (srcs.map physVec1)
    let bv0 := vSrcs[0]?.getD (GRegSpan.v 0)
    let bv1 := vSrcs[1]?.getD (GRegSpan.v 0)
    let bv2 := vSrcs[2]?.getD (GRegSpan.v 0)
    let r0 := srcs[0]?.getD dst
    let r1 := srcs[1]?.getD r0
    let r2 := srcs[2]?.getD r1
    bvEvalValuOp (lowerMapOp op)
      (bvReadSpanDword bv bv0 l 0) (bvReadSpanDword bv bv1 l 0) (bvReadSpanDword bv bv2 l 0) =
      evalHMapWord op (tregs l r0.id) (tregs l r1.id) (tregs l r2.id) := by
  have hall : ∀ s ∈ srcs, s.id < regMapVecSlots := by
    intro s hs
    have hp := List.all_eq_true.mp hsrcs s hs
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hp
    exact hp.2
  cases op with
  | mov | exp | frcp =>
      simp only [lowerMapOp, evalHMapWord, padMapSrcs]
      rcases srcs with _ | ⟨s0, rest⟩
      · simp at hArity
      · have h0 := ht l s0.id (hall s0 (by simp))
        simp [padMapSrcs, physVec1, GRegSpan.v, Nat.mod_eq_of_lt (hall s0 (by simp)),
          bvReadSpanDword, bvEvalValuOp, h0]
  | add | mul | xor | fadd | fsub | fmul | fmax =>
      simp only [lowerMapOp, evalHMapWord, padMapSrcs]
      rcases srcs with _ | ⟨s0, _ | ⟨s1, rest⟩⟩
      · simp at hArity
      · simp at hArity
      · have h0 := ht l s0.id (hall s0 (by simp))
        have h1 := ht l s1.id (hall s1 (by simp))
        simp [padMapSrcs, physVec1, GRegSpan.v, Nat.mod_eq_of_lt (hall s0 (by simp)),
          Nat.mod_eq_of_lt (hall s1 (by simp)), bvReadSpanDword, bvEvalValuOp, h0, h1]
  | fma | perm =>
      simp only [lowerMapOp, evalHMapWord, padMapSrcs]
      rcases srcs with _ | ⟨s0, _ | ⟨s1, _ | ⟨s2, rest⟩⟩⟩
      · simp at hArity
      · simp at hArity
      · simp at hArity
      · have h0 := ht l s0.id (hall s0 (by simp))
        have h1 := ht l s1.id (hall s1 (by simp))
        have h2 := ht l s2.id (hall s2 (by simp))
        simp [padMapSrcs, physVec1, GRegSpan.v, Nat.mod_eq_of_lt (hall s0 (by simp)),
          Nat.mod_eq_of_lt (hall s1 (by simp)), Nat.mod_eq_of_lt (hall s2 (by simp)),
          bvReadSpanDword, bvEvalValuOp, h0, h1, h2]

omit [OpLean.Lang.HwFp] in
private lemma bvWriteLanesWidth_b32_const {W : Nat} (hW : 0 < W)
    (mem : BitVec 64 → BitVec 32) (a₀ : BitVec 64) (v₀ : BitVec 32)
    (addr : Fin W → BitVec 64) (val : Fin W → Nat → BitVec 32)
    (hAddr : ∀ l, addr l = a₀) (hVal : ∀ l, val l 0 = v₀) :
    bvWriteLanesWidth .b32 mem addr val = fun a => if a == a₀ then v₀ else mem a := by
  funext a
  simp only [bvWriteLanesWidth, GWidth.dwords, List.range_one, List.foldl_cons, List.foldl_nil,
    Nat.mul_zero, BitVec.add_zero, bvWriteLanes]
  cases hf : (List.finRange W).find? (fun l => addr l == a) with
  | none =>
      by_cases ha : a = a₀
      · subst ha
        have h0 := List.find?_eq_none.mp hf ⟨0, hW⟩ (List.mem_finRange _)
        simp [hAddr] at h0
      · have hne : (a == a₀) = false := beq_false_of_ne ha
        simp [hne]
  | some l =>
      have hs := List.find?_some hf
      simp only [hAddr, beq_iff_eq] at hs
      simp [← hs, hVal l]

omit [OpLean.Lang.HwFp] in
private lemma bvWriteLanesNatWidth_b32_const {W : Nat} (hW : 0 < W)
    (mem : Nat → BitVec 32) (a₀ : Nat) (v₀ : BitVec 32)
    (addr : Fin W → Nat) (val : Fin W → Nat → BitVec 32)
    (hAddr : ∀ l, addr l = a₀) (hVal : ∀ l, val l 0 = v₀) :
    bvWriteLanesNatWidth .b32 mem addr val = fun a => if a == a₀ then v₀ else mem a := by
  funext a
  simp only [bvWriteLanesNatWidth, GWidth.dwords, List.range_one, List.foldl_cons, List.foldl_nil,
    Nat.mul_zero, Nat.add_zero, bvWriteLanesNat]
  cases hf : (List.finRange W).find? (fun l => addr l == a) with
  | none =>
      by_cases ha : a = a₀
      · subst ha
        have h0 := List.find?_eq_none.mp hf ⟨0, hW⟩ (List.mem_finRange _)
        simp [hAddr] at h0
      · have hne : (a == a₀) = false := beq_false_of_ne ha
        simp [hne]
  | some l =>
      have hs := List.find?_some hf
      simp only [hAddr, beq_iff_eq] at hs
      simp [← hs, hVal l]

omit [OpLean.Lang.HwFp] in
private lemma bvWriteLanesNatWidth_b32_linear {W : Nat}
    (mem : Nat → BitVec 32) (val : Fin W → BitVec 32) :
    bvWriteLanesNatWidth .b32 mem (fun l => 4 * l.val) (fun l _ => val l) =
      fun a => if h : a % 4 = 0 ∧ a / 4 < W then val ⟨a / 4, h.2⟩ else mem a := by
  funext a
  simp only [bvWriteLanesNatWidth, GWidth.dwords, List.range_one, List.foldl_cons, List.foldl_nil,
    Nat.mul_zero, Nat.add_zero, bvWriteLanesNat]
  cases hf : (List.finRange W).find? (fun l => (4 * l.val == a)) with
  | none =>
      by_cases h : a % 4 = 0 ∧ a / 4 < W
      · have hmem := List.mem_finRange (⟨a / 4, h.2⟩ : Fin W)
        have hn := List.find?_eq_none.mp hf ⟨a / 4, h.2⟩ hmem
        have h4 : 4 * (a / 4) = a := by omega
        simp [h4] at hn
      · simp [h]
  | some l =>
      have hs := List.find?_some hf
      simp only [beq_iff_eq] at hs
      have h4 : a % 4 = 0 ∧ a / 4 < W := ⟨by omega, by have hl := l.isLt; omega⟩
      rw [dif_pos h4]
      have hFin : l = ⟨a / 4, h4.2⟩ := by
        ext
        exact Nat.eq_div_of_mul_eq_right (by decide : 4 ≠ 0) hs
      rw [hFin]

omit [OpLean.Lang.HwFp] in
private lemma bv32_ofNat_lt_iff (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    BitVec.ofNat 32 a < BitVec.ofNat 32 b ↔ a < b := by
  rw [BitVec.lt_def]
  simp only [BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]

private lemma emitScalarLt_bvWP {W : Nat} (tag : String) (dst sA sB sIter sTmp : Nat)
    (hne1 : sIter ≠ sA) (hne2 : sIter ≠ sB) (hne3 : dst ≠ sA) (hne4 : dst ≠ sB)
    (hne5 : sTmp ≠ sA) (hne6 : sTmp ≠ sB) (hne7 : dst ≠ sIter) (hne8 : dst ≠ sTmp)
    (hne9 : sTmp ≠ sIter) (hne10 : sA ≠ sB)
    (bv₀ : BvWaveState W) :
    BvGStmtWP (emitScalarLt tag dst sA sB sIter sTmp) bv₀ (fun bv =>
      bv.hbm = bv₀.hbm ∧ bv.lds = bv₀.lds ∧ bv.kernarg = bv₀.kernarg ∧ bv.vgprs = bv₀.vgprs ∧
      bv.sgprs dst = (if bv₀.sgprs sA < bv₀.sgprs sB then 1#32 else 0#32) ∧
      (∀ r, r ≠ dst → r ≠ sIter → r ≠ sTmp → bv.sgprs r = bv₀.sgprs r)) := by
  unfold emitScalarLt
  refine .seq _ _ (.atomic bv₀ rfl rfl rfl) ?_
  intro bv1 hbv1; subst hbv1
  refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
  intro bv2 hbv2; subst hbv2
  set stInit := execBvInstr (Cdna3Instr.sMovB32 sIter sA)
    (execBvInstr (Cdna3Instr.sMovkI32 dst 0) bv₀)
  have hstInit_sA : stInit.sgprs sA = bv₀.sgprs sA := by
    simp [stInit, execBvInstr, bvSetIdx_of_ne _ _ hne1.symm, bvSetIdx_of_ne _ _ hne3.symm]
  have hstInit_sB : stInit.sgprs sB = bv₀.sgprs sB := by
    simp [stInit, execBvInstr, bvSetIdx_of_ne _ _ hne2.symm, bvSetIdx_of_ne _ _ hne4.symm]
  have hstInit_sIter : stInit.sgprs sIter = bv₀.sgprs sA := by
    simp [stInit, execBvInstr, bvSetIdx_same, bvSetIdx_of_ne _ _ hne3.symm]
  have hstInit_dst : stInit.sgprs dst = 0#32 := by
    simp [stInit, execBvInstr, bvSetIdx_of_ne _ _ hne7, bvSetIdx_same]
  have hstInit_rest : ∀ r, r ≠ dst → r ≠ sIter → r ≠ sTmp → stInit.sgprs r = bv₀.sgprs r := by
    intro r hr1 hr2 _
    simp [stInit, execBvInstr, bvSetIdx_of_ne _ _ hr2, bvSetIdx_of_ne _ _ hr1]
  by_cases hLt : bv₀.sgprs sA < bv₀.sgprs sB
  · refine .forRange (fun i st =>
        st.hbm = bv₀.hbm ∧ st.lds = bv₀.lds ∧ st.kernarg = bv₀.kernarg ∧ st.vgprs = bv₀.vgprs ∧
        st.sgprs sB = bv₀.sgprs sB ∧
        (if i = 0 then st.sgprs sIter = bv₀.sgprs sA ∧ st.sgprs dst = 0#32
         else st.sgprs sIter = bv₀.sgprs sB ∧ st.sgprs dst = 1#32) ∧
        (∀ r, r ≠ dst → r ≠ sIter → r ≠ sTmp → st.sgprs r = bv₀.sgprs r)) 1 ?_ ?_ ?_ ?_
    · exact ⟨rfl, rfl, rfl, rfl, hstInit_sB, by simp [hstInit_sIter, hstInit_dst], hstInit_rest⟩
    · intro i hi st ⟨_, _, _, _, hsB, hcond, _⟩
      have hi0 : i = 0 := by omega
      subst hi0
      simp only [↓reduceIte] at hcond
      rw [hcond.1, hsB]
      exact hLt
    · intro i hi st ⟨hb, hl, hk, hv, hsB, hcond, hrest⟩
      have hi0 : i = 0 := by omega
      subst hi0
      simp only [↓reduceIte] at hcond
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro s1 hs1; subst hs1
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro s2 hs2; subst hs2
      apply BvGStmtWP.atomic _ rfl rfl
      refine ⟨hb, hl, hk, hv, ?_, ?_, ?_⟩
      · simp only [execBvInstr, bvSetIdx_of_ne _ _ hne2.symm,
          bvSetIdx_of_ne _ _ hne6.symm, bvSetIdx_of_ne _ _ hne4.symm, hsB]
      · simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte]
        constructor
        · simp only [execBvInstr, bvSetIdx_same, bvSetIdx_of_ne _ _ hne9,
            bvSetIdx_of_ne _ _ hne6.symm, bvSetIdx_of_ne _ _ hne4.symm, hsB]
          exact BitVec.sub_add_cancel (bv₀.sgprs sB) 1#32
        · simp [execBvInstr, bvSetIdx_of_ne _ _ hne7, bvSetIdx_of_ne _ _ hne8, bvSetIdx_same]
      · intro r hr1 hr2 hr3
        simp [execBvInstr, bvSetIdx_of_ne _ _ hr2, bvSetIdx_of_ne _ _ hr3,
          bvSetIdx_of_ne _ _ hr1, hrest r hr1 hr2 hr3]
    · intro st ⟨hb, hl, hk, hv, hsB, hcond, hrest⟩
      simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte] at hcond
      refine ⟨?_, ?_⟩
      · rw [hcond.1, hsB]; exact BitVec.lt_irrefl _
      · exact ⟨hb, hl, hk, hv, by simp [hLt, hcond.2], hrest⟩
  · refine .forRange (fun _ st => st = stInit) 0
      rfl (fun _ hi => by omega) (fun _ hi => by omega) ?_
    intro st hst; subst hst
    refine ⟨?_, ?_⟩
    · simp [hstInit_sIter, hstInit_sB, hLt]
    · exact ⟨rfl, rfl, rfl, rfl, by simp [hstInit_dst, hLt], hstInit_rest⟩

private lemma emitScalarMulConst_cta_bvWP (hk : HKernel) (dst src : Nat)
    (hsrc38 : src ≠ 38) (hsrc39 : src ≠ 39) (bv₀ : BvWaveState hk.ctaThreads) (wgX : Nat)
    (hSrc : bv₀.sgprs src = BitVec.ofNat 32 wgX) :
    BvGStmtWP (emitScalarMulConst dst src hk.ctaThreads) bv₀ (fun bv =>
      bv.hbm = bv₀.hbm ∧ bv.lds = bv₀.lds ∧ bv.kernarg = bv₀.kernarg ∧ bv.vgprs = bv₀.vgprs ∧
      bv.sgprs dst = BitVec.ofNat 32 (wgX * hk.ctaThreads) ∧
      (∀ r, r ≠ dst → r ≠ 38 → r ≠ 39 → bv.sgprs r = bv₀.sgprs r)) := by
  refine .mono (emitScalarMulConst_bvWP_any dst src hk.ctaThreads bv₀ hsrc38 hsrc39) ?_
  rintro bv ⟨h1, h2, h3, h4, h5, h6⟩
  exact ⟨h1, h2, h3, h4, by rw [h5, hSrc, ← BitVec.ofNat_mul], h6⟩

omit [OpLean.Lang.HwFp] in
private lemma bvAdd_lt_eq_nat (a b : BitVec 32) : (a < b) ↔ a.toNat < b.toNat :=
  BitVec.lt_def

omit [OpLean.Lang.HwFp] in
private lemma bvSub_toNat_of_lt (a b : BitVec 32) (h : a < b) :
    (b - a).toNat = b.toNat - a.toNat := by
  have hlt : a.toNat < b.toNat := BitVec.lt_def.mp h
  rw [BitVec.toNat_sub_of_le (BitVec.le_def.mpr (by omega))]

omit [OpLean.Lang.HwFp] in
private lemma bvShl2_of_toNat_lt {x : Nat} (hx : 4 * x < 2 ^ 32) :
    (BitVec.ofNat 32 x <<< ((BitVec.ofNat 32 2).toNat &&& 31)).toNat = 4 * x := by
  have hp : (BitVec.ofNat 32 2).toNat &&& 31 = 2 := by decide
  rw [hp, bv32_ofNat_shl, show (2 ^ 2 : Nat) = 4 by decide, Nat.mul_comm x 4,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx]

omit [OpLean.Lang.HwFp] in
private lemma bvShl2_zeroExtend64 {x : Nat} (hx : 4 * x < 2 ^ 32) :
    (BitVec.ofNat 32 x <<< ((BitVec.ofNat 32 2).toNat &&& 31)).zeroExtend 64 = BitVec.ofNat 64 (4 * x) := by
  have hp : (BitVec.ofNat 32 2).toNat &&& 31 = 2 := by decide
  have hx64 : 4 * x < 2 ^ 64 := lt_trans hx (by decide : 2 ^ 32 < 2 ^ 64)
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_setWidth, bvShl2_of_toNat_lt hx,
    Nat.mod_eq_of_lt hx64, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx64]

omit [OpLean.Lang.HwFp] in
private lemma bvReadSpanDword_vgpr1 {W : Nat} (bv : BvWaveState W) (r : Nat) (l : Fin W) :
    bvReadSpanDword bv (GRegSpan.v r 1) l 0 = bv.vgprs l r := by
  simp [bvReadSpanDword, GRegSpan.v]

private def seqPrefixHbm {W : Nat} (hbm0 : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX : Nat) (val : Fin W → BitVec 32) : Nat → BitVec 64 → BitVec 32
  | 0 => hbm0
  | k + 1 => fun a =>
      if a == hElemAddr64 ptr wgX W 0 k then
        if h : k < W then val ⟨k, h⟩ else 0#32
      else seqPrefixHbm hbm0 ptr wgX val k a

omit [OpLean.Lang.HwFp] in
private lemma seqPrefixHbm_eq_of_lt {W : Nat} (hbm0 : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (wgX : Nat) (val : Fin W → BitVec 32)
    (hinj : ∀ l₁ l₂ : Fin W, hElemAddr64 ptr wgX W 0 l₁.val = hElemAddr64 ptr wgX W 0 l₂.val → l₁ = l₂)
    (k : Nat) (hkW : k ≤ W) (a : BitVec 64) :
    seqPrefixHbm hbm0 ptr wgX val k a =
      match (List.finRange W).find? (fun l =>
        decide (l.val < k) && (hElemAddr64 ptr wgX W 0 l.val == a)) with
      | some l => val l
      | none => hbm0 a := by
  induction k with
  | zero =>
      simp only [seqPrefixHbm, Nat.not_lt_zero, decide_false, Bool.false_and]
      rw [List.find?_eq_none.mpr (by intro l _ h; cases h)]
  | succ k ih =>
      simp only [seqPrefixHbm]
      have hkW' : k ≤ W := by omega
      have ihA := ih hkW'
      by_cases ha : a = hElemAddr64 ptr wgX W 0 k
      · subst ha
        have hkLt : k < W := hkW
        simp only [beq_self_eq_true, ↓reduceIte, hkLt, ↓reduceDIte]
        have hfind : (List.finRange W).find? (fun l =>
            decide (l.val < k + 1) &&
              (hElemAddr64 ptr wgX W 0 l.val == hElemAddr64 ptr wgX W 0 k)) = some ⟨k, hkLt⟩ := by
          have hfx : ∀ xs : List (Fin W), ⟨k, hkLt⟩ ∈ xs →
              xs.find? (fun l => decide (l.val < k + 1) &&
                (hElemAddr64 ptr wgX W 0 l.val == hElemAddr64 ptr wgX W 0 k)) = some ⟨k, hkLt⟩ := by
            intro xs hmem
            induction xs with
            | nil => simp at hmem
            | cons x rest ihr =>
                simp only [List.find?]
                by_cases hm : (decide (x.val < k + 1) &&
                    (hElemAddr64 ptr wgX W 0 x.val == hElemAddr64 ptr wgX W 0 k)) = true
                · simp only [hm]
                  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hm
                  have hxeq := hinj x ⟨k, hkLt⟩ hm.2
                  subst hxeq; rfl
                · simp only [Bool.not_eq_true] at hm
                  simp only [hm]
                  rcases List.mem_cons.mp hmem with hkx | hkr
                  · subst hkx
                    simp only [Nat.lt_succ_self, decide_true, beq_self_eq_true, Bool.and_self] at hm
                    cases hm
                  · exact ihr hkr
          exact hfx (List.finRange W) (List.mem_finRange _)
        rw [hfind]
      · have hne : (a == hElemAddr64 ptr wgX W 0 k) = false := beq_false_of_ne ha
        simp only [hne, Bool.false_eq_true, ↓reduceIte, ihA]
        have hcongr : (List.finRange W).find? (fun l =>
              decide (l.val < k) && (hElemAddr64 ptr wgX W 0 l.val == a)) =
            (List.finRange W).find? (fun l =>
              decide (l.val < k + 1) && (hElemAddr64 ptr wgX W 0 l.val == a)) := by
          apply List.find?_congr
          intro l _
          by_cases heqA : hElemAddr64 ptr wgX W 0 l.val = a
          · have hlk : l.val ≠ k := fun h => by subst h; exact ha heqA.symm
            have hltIff : decide (l.val < k) = decide (l.val < k + 1) := by
              by_cases h1 : l.val < k <;> simp [h1, hlk, Nat.lt_succ_iff, Nat.le_iff_lt_or_eq]
            simp [heqA, hltIff]
          · have hfb : (hElemAddr64 ptr wgX W 0 l.val == a) = false := beq_false_of_ne heqA
            simp [hfb]
        rw [hcongr]

omit [OpLean.Lang.HwFp] in
private lemma seqPrefixHbm_rem_eq_tailWriteHbm {W : Nat} (hbm0 : BitVec 64 → BitVec 32)
    (ptr : BitVec 64) (wgX N : Nat) (val : Fin W → BitVec 32)
    (hinj : ∀ l₁ l₂ : Fin W, hElemAddr64 ptr wgX W 0 l₁.val = hElemAddr64 ptr wgX W 0 l₂.val → l₁ = l₂)
    (hHas : wgX * W < N) (hRemLt : N - wgX * W < W) :
    seqPrefixHbm hbm0 ptr wgX val (N - wgX * W) =
      tailWriteHbm hbm0 ptr wgX W N 0 val := by
  funext a
  rw [seqPrefixHbm_eq_of_lt hbm0 ptr wgX val hinj (N - wgX * W) (by omega) a]
  unfold tailWriteHbm
  have hcongr : (List.finRange W).find? (fun l =>
        decide (l.val < N - wgX * W) && (hElemAddr64 ptr wgX W 0 l.val == a)) =
      (List.finRange W).find? (fun l =>
        decide (wgX * W + l.val < N) && (hElemAddr64 ptr wgX W 0 l.val == a)) := by
    apply List.find?_congr
    intro l _
    have hiff : l.val < N - wgX * W ↔ wgX * W + l.val < N := by omega
    simp [hiff]
  rw [hcongr]

private lemma lowerTileTailLoad_bvWP (hk : HKernel) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hPtrLen : hk.tensors.length ≤ regMapPtrSlots) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hElem4 : hk.tensors.all (fun t => t.elemBytes == 4) = true)
    (hCtaPos : 0 < hk.ctaThreads) (hPow2Cta : isPow2Bool hk.ctaThreads = true)
    (hStgEqCta : hk.ctaThreads = 2 ^ Nat.log2 hk.ctaThreads)
    (hStgLtCta : Nat.log2 hk.ctaThreads < 16) (hCta32k : hk.ctaThreads < 32768)
    (dst : TileReg) (hdstAcc : dst.isAccum = false) (hdst40 : dst.id < regMapVecSlots) (hdstDw1 : dst.dwords = 1)
    (tid : Nat) (hTid : tid < hk.tensors.length)
    (lenParamId : Nat) (hLen : lenParamId < hk.u32Params.length)
    (blockSize : Nat) (hBlk : blockSize = hk.ctaThreads)
    (padVal : Nat) (hPad64 : padVal ≤ 64)
    (st : HWaveState hk.ctaThreads)
    (hBound : 4 * (st.wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    (bv₀ : BvWaveState hk.ctaThreads) (hMatch : HWaveMatchesBv hk hk.ctaThreads ptrs u32s st bv₀) :
    BvGStmtWP (lowerTileTailLoad hk.arch hk.ctaThreads hk.tensors [] dst tid lenParamId blockSize padVal) bv₀
      (HWaveMatchesBv hk hk.ctaThreads ptrs u32s
        { st with
          lds := tailLoadLds st.lds st.hbm (st.ptrs tid) st.wgX blockSize
            (st.u32s lenParamId).toNat 0 padVal
          tregs := hSetReg st.tregs dst.id (fun l =>
            if st.wgX * blockSize + l.val < (st.u32s lenParamId).toNat then
              st.hbm (hElemAddr64 (st.ptrs tid) st.wgX blockSize 0 l.val)
            else BitVec.ofNat 32 padVal) }) := by
  subst hBlk
  unfold lowerTileTailLoad
  have hDstEq : physTileReg hk.arch dst = GRegSpan.v (8 + 4 * dst.id) 1 := by
    simp [physTileReg, hdstAcc, Nat.mod_eq_of_lt hdst40, hdstDw1, GRegSpan.v]
  have hDstBaseEq : (physTileReg hk.arch dst).base = 8 + 4 * dst.id := by
    rw [hDstEq]; rfl
  have hWgLt32 : st.wgX * hk.ctaThreads < 2 ^ 32 := by omega
  have h4CtaLt : 4 * hk.ctaThreads < 2 ^ 32 := by omega
  have hCtaLt32 : hk.ctaThreads < 2 ^ 32 := by omega
  have hBase := emitScalarMulConst_cta_bvWP hk 80 2 (by decide) (by decide)
    bv₀ st.wgX hMatch.wg_eq
  refine .seq _ _ hBase ?_
  intro bv1 ⟨hb1, hl1, hk1, hv1, hs80_1, hrest1⟩
  have hLenS : bv1.sgprs (20 + lenParamId % 16) = u32s lenParamId := by
    rw [hrest1 _ (by omega) (by omega) (by omega), Nat.mod_eq_of_lt (lt_of_lt_of_le hLen hU32Len), hMatch.u32s_eq lenParamId hLen]
  have hHasTail := emitScalarLt_bvWP "tail_has" 83 80 (20 + lenParamId % 16) 81 82
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) bv1
  refine .seq _ _ hHasTail ?_
  intro bv2 ⟨hb2, hl2, hk2, hv2, hs83_2, hrest2⟩
  have hS80_2 : bv2.sgprs 80 = BitVec.ofNat 32 (st.wgX * hk.ctaThreads) := by
    rw [hrest2 80 (by omega) (by omega) (by omega), hs80_1]
  have hLen_2 : bv2.sgprs (20 + lenParamId % 16) = u32s lenParamId := by
    rw [hrest2 _ (by omega) (by omega) (by omega), hLenS]
  have hPresMatch2 : ∀ r, r ≠ 80 → r ≠ 81 → r ≠ 82 → r ≠ 83 → r ≠ 38 → r ≠ 39 →
      bv2.sgprs r = bv₀.sgprs r := fun r h0 h1 h2 h3 h38 h39 => by
    rw [hrest2 r h3 h1 h2, hrest1 r h0 h38 h39]
  set N := (st.u32s lenParamId).toNat
  have hNlt32 : N < 2 ^ 32 := BitVec.isLt (st.u32s lenParamId)
  have hNEq : u32s lenParamId = BitVec.ofNat 32 N := by
    rw [← hMatch.u32s_st]
    apply BitVec.eq_of_toNat_eq
    simp [N, Nat.mod_eq_of_lt hNlt32]
  by_cases hHas : st.wgX * hk.ctaThreads < N
  · have hLtBv : bv1.sgprs 80 < bv1.sgprs (20 + lenParamId % 16) := by
      rw [hs80_1, hLenS, hNEq, bvAdd_lt_eq_nat]
      simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hWgLt32, Nat.mod_eq_of_lt hNlt32]
      exact hHas
    have h83Ne : bv2.sgprs 83 ≠ 0#32 := by rw [hs83_2, if_pos hLtBv]; decide
    refine .predSplit_true h83Ne ?_
    set bv2T : BvWaveState hk.ctaThreads := { bv2 with scc := true }
    refine .seq _ _ (.atomic bv2T rfl rfl rfl) ?_
    intro bv3 hbv3; subst hbv3
    refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
    intro bv4 hbv4; subst hbv4
    set rem := N - st.wgX * hk.ctaThreads
    have hs82_4 : (execBvInstr (Cdna3Instr.sMovkI32 81 (hk.ctaThreads % 65536))
        (execBvInstr (Cdna3Instr.sSubU32 82 (20 + lenParamId % 16) 80) bv2T)).sgprs 82 =
        BitVec.ofNat 32 rem := by
      simp only [execBvInstr, bv2T, bvSetIdx_of_ne _ _ (by omega : 82 ≠ 81), bvSetIdx_same,
        hLen_2, hS80_2, hNEq]
      apply BitVec.eq_of_toNat_eq
      have hSub : (BitVec.ofNat 32 N - BitVec.ofNat 32 (st.wgX * hk.ctaThreads)).toNat = rem := by
        rw [bvSub_toNat_of_lt _ _ ((bv32_ofNat_lt_iff _ _ hWgLt32 hNlt32).2 hHas)]
        simp only [BitVec.toNat_ofNat]
        rw [Nat.mod_eq_of_lt hWgLt32, Nat.mod_eq_of_lt hNlt32]
      rw [hSub, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : rem < 2 ^ 32)]
    have hs81_4 : (execBvInstr (Cdna3Instr.sMovkI32 81 (hk.ctaThreads % 65536))
        (execBvInstr (Cdna3Instr.sSubU32 82 (20 + lenParamId % 16) 80) bv2T)).sgprs 81 =
        BitVec.ofNat 32 hk.ctaThreads := by
      have hMod65 : hk.ctaThreads % 65536 = hk.ctaThreads := by
        have hlt16 : hk.ctaThreads < 65536 := by
          rw [hStgEqCta]; exact Nat.pow_lt_pow_right (by omega) hStgLtCta
        exact Nat.mod_eq_of_lt hlt16
      simp [execBvInstr, bvSetIdx_same, hMod65, bv_signExtend_ofNat16_lt _ hCta32k]
    have hIsPartial := emitScalarLt_bvWP "tail_is_partial" 83 82 81 36 37
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      (by omega) (by omega) (by omega) (by omega)
      (execBvInstr (Cdna3Instr.sMovkI32 81 (hk.ctaThreads % 65536))
        (execBvInstr (Cdna3Instr.sSubU32 82 (20 + lenParamId % 16) 80) bv2T))
    refine .seq _ _ hIsPartial ?_
    intro bv5 ⟨hb5, hl5, hk5, hv5, hs83_5, hrest5⟩
    have hS80_5 : bv5.sgprs 80 = BitVec.ofNat 32 (st.wgX * hk.ctaThreads) := by
      rw [hrest5 80 (by omega) (by omega) (by omega)]
      simp [execBvInstr, bv2T, hS80_2, bvSetIdx_of_ne _ _ (by omega : 80 ≠ 81), bvSetIdx_of_ne _ _ (by omega : 80 ≠ 82)]
    have hPresMatch5 : ∀ s, s < 20 → bv5.sgprs s = bv₀.sgprs s := fun s hs => by
      rw [hrest5 s (by omega) (by omega) (by omega)]
      simp [execBvInstr, bv2T, bvSetIdx_of_ne _ _ (by omega : s ≠ 81), bvSetIdx_of_ne _ _ (by omega : s ≠ 82),
        hPresMatch2 s (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
    have hU32_5 : ∀ j, j < hk.u32Params.length → bv5.sgprs (20 + j) = u32s j := fun j hj => by
      rw [hrest5 _ (by omega) (by omega) (by omega)]
      simp [execBvInstr, bv2T, bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 81),
        bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 82),
        hPresMatch2 (20 + j) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega), hMatch.u32s_eq j hj]
    have hLen_5 : bv5.sgprs (20 + lenParamId % 16) = u32s lenParamId := by
      rw [Nat.mod_eq_of_lt (lt_of_lt_of_le hLen hU32Len)]; exact hU32_5 lenParamId hLen
    by_cases hRemLt : rem < hk.ctaThreads
    · have hPartBv : BitVec.ofNat 32 rem < BitVec.ofNat 32 hk.ctaThreads :=
        (bv32_ofNat_lt_iff rem hk.ctaThreads (by omega) hCtaLt32).2 hRemLt
      have h83Ne5 : bv5.sgprs 83 ≠ 0#32 := by
        rw [hs83_5, hs82_4, hs81_4, if_pos hPartBv]; decide
      refine .predSplit_true h83Ne5 ?_
      set bv5T : BvWaveState hk.ctaThreads := { bv5 with scc := true }
      have hInitLdsWP : BvGStmtWP
          (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 0 1)] 0)
          (.seq (emitLoadImm 5 padVal 82)
          (.seq (.ldsWrite 4 (GRegSpan.v 5 1) 0 .b32 (.linear hk.ctaThreads) 0)
                .barrier)))
          bv5T
          (fun s => s = execBvInstr (.dsWrite .b32 4 (GRegSpan.v 5 1) 0)
            (execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
              (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T))) := by
        refine .seq _ _ (.atomic bv5T rfl rfl rfl) ?_
        intro bv6 hbv6; subst hbv6
        refine .seq _ _ (by simp only [emitLoadImm, hPad64, ↓reduceIte]; exact .atomic _ rfl rfl rfl) ?_
        intro bv7 hbv7; subst hbv7
        refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
        intro bv8 hbv8; subst hbv8
        exact .barrier _ rfl
      refine .seq _ _ hInitLdsWP ?_
      intro bv9 hbv9; subst hbv9
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro bv10 hbv10; subst hbv10
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro bv11 hbv11; subst hbv11
      set loopInv : Nat → BvWaveState hk.ctaThreads → Prop := fun i cur =>
        cur.hbm = bv₀.hbm ∧ cur.kernarg = bv₀.kernarg ∧
        cur.sgprs 80 = BitVec.ofNat 32 (st.wgX * hk.ctaThreads) ∧
        cur.sgprs 81 = BitVec.ofNat 32 i ∧
        cur.sgprs 82 = BitVec.ofNat 32 rem ∧
        (∀ s, s < 20 → cur.sgprs s = bv₀.sgprs s) ∧
        (∀ j, j < hk.u32Params.length → cur.sgprs (20 + j) = u32s j) ∧
        (∀ l : Fin hk.ctaThreads, cur.vgprs l 0 = bv₀.vgprs l 0) ∧
        (∀ l : Fin hk.ctaThreads, ∀ r < 40, cur.vgprs l (8 + 4 * r) = bv₀.vgprs l (8 + 4 * r)) ∧
        (cur.lds = fun a =>
          if a % 4 == 0 && a / 4 < hk.ctaThreads then
            if a / 4 < i then st.hbm (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 (a / 4))
            else BitVec.ofNat 32 padVal
          else st.lds a)
      have hBaseLds : ∀ l : Fin hk.ctaThreads,
          ((execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
            (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)).vgprs l 4).toNat =
          4 * l.val := fun l => by
        simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : 4 ≠ 5),
          bvSetLaneReg_same]
        simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, Nat.add_zero,
          List.getElem?_cons_succ, List.getElem?_cons_zero,
          Option.getD_some, GRegSpan.v, bv5T, hv5, bv2T, hv2, hv1, execBvInstr, hMatch.lane_eq l]
        exact bvShl2_of_toNat_lt (by omega : 4 * l.val < 2 ^ 32)
      have hBaseLdsVal : ∀ l : Fin hk.ctaThreads,
          bvReadSpanDword
            (execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
              (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T))
            (GRegSpan.v 5 1) l 0 = BitVec.ofNat 32 padVal := fun l => by
        simp only [execBvInstr, bvReadSpanDword, bvWriteSpanDwords_vgpr1]
        simp [GRegSpan.v, bvSetLaneReg_same, bvEvalValuOp, bvEvalValuSrc]
      have hLoopWP : BvGStmtWP (.forRange "tail_load_loop" 81 82 (.const hk.ctaThreads)
          (.seq (.letScalar 36 .add 80 81)
          (.seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 36 1)] 0)
          (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
          (.seq (.globalLoad (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0 .b32 1 1)
          (.seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 81 1)] 0)
          (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
                (.ldsWrite 4 (GRegSpan.v 5 1) 0 .b32 (.linear hk.ctaThreads) 0))))))))
          (execBvInstr (.sMovkI32 81 0)
            (execBvInstr (.sSubU32 82 (20 + lenParamId % 16) 80)
              (execBvInstr (.dsWrite .b32 4 (GRegSpan.v 5 1) 0)
                (execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
                  (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)))))
          (loopInv rem) := by
        refine .forRange loopInv rem ?_ ?_ ?_ ?_
        · refine ⟨by simp [execBvInstr, bv5T, hb5, bv2T, hb2, hb1],
            by simp [execBvInstr, bv5T, hk5, bv2T, hk2, hk1],
            by simp [execBvInstr, bv5T, bv2T, bvSetIdx_of_ne _ _ (by omega : 80 ≠ 81),
              bvSetIdx_of_ne _ _ (by omega : 80 ≠ 82), hS80_5],
            by simp [execBvInstr, bvSetIdx_same],
            by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bv5T, bv2T,
                bvSetIdx_of_ne _ _ (by omega : 82 ≠ 81), bvSetIdx_same,
                hLen_5, hS80_5, hNEq]
              apply BitVec.eq_of_toNat_eq
              have hSub : (BitVec.ofNat 32 N - BitVec.ofNat 32 (st.wgX * hk.ctaThreads)).toNat = rem := by
                rw [bvSub_toNat_of_lt _ _ ((bv32_ofNat_lt_iff _ _ hWgLt32 hNlt32).2 hHas)]
                simp only [BitVec.toNat_ofNat]
                rw [Nat.mod_eq_of_lt hWgLt32, Nat.mod_eq_of_lt hNlt32]
              rw [hSub, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : rem < 2 ^ 32)],
            fun s hs => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bv5T, bv2T,
                bvSetIdx_of_ne _ _ (by omega : s ≠ 81), bvSetIdx_of_ne _ _ (by omega : s ≠ 82)]
              exact hPresMatch5 s hs,
            fun j hj => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bv5T, bv2T,
                bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 81), bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 82)]
              exact hU32_5 j hj,
            fun l => by
              simp [execBvInstr, bv5T, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 5), bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4),
                hv5, bv2T, hv2, hv1],
            fun l r hr => by
              simp [execBvInstr, bv5T, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 5),
                bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 4), hv5, bv2T, hv2, hv1],
            ?_⟩
          funext a
          have hAddrF : (fun l : Fin hk.ctaThreads =>
              ((execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)).vgprs l 4).toNat) =
              fun l => 4 * l.val := funext hBaseLds
          have hValF : (fun l : Fin hk.ctaThreads => bvReadSpanDword
              (execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T))
              (GRegSpan.v 5 1) l 0) = fun _ => BitVec.ofNat 32 padVal := funext hBaseLdsVal
          have hLdsInitEq : (execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
              (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)).lds =
              bv5T.lds := rfl
          have hTopLdsEq : (execBvInstr (.sMovkI32 81 0) (execBvInstr (.sSubU32 82 (20 + lenParamId % 16) 80)
              (execBvInstr (.dsWrite .b32 4 (GRegSpan.v 5 1) 0)
                (execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
                  (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T))))).lds =
              (execBvInstr (.dsWrite .b32 4 (GRegSpan.v 5 1) 0)
                (execBvInstr (.vAluOp .mov (GRegSpan.v 5 1) [.imm padVal])
                  (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T))).lds := rfl
          have hDsLds : ∀ sPre : BvWaveState hk.ctaThreads,
              (execBvInstr (.dsWrite .b32 4 (GRegSpan.v 5 1) 0) sPre).lds =
              bvWriteLanesNat sPre.lds (fun l => (sPre.vgprs l 4).toNat + 0)
                (fun l => bvReadSpanDword sPre (GRegSpan.v 5 1) l 0) := fun sPre => by
            simp [execBvInstr, bvWriteLanesNatWidth_b32]
          rw [hTopLdsEq, hDsLds, hLdsInitEq]
          simp only [Nat.add_zero, hAddrF, hValF]
          rw [show bvWriteLanesNat bv5T.lds (fun l => 4 * l.val) (fun _ => BitVec.ofNat 32 padVal) =
              bvWriteLanesNatWidth .b32 bv5T.lds (fun l => 4 * l.val) (fun _ _ => BitVec.ofNat 32 padVal) from
            (bvWriteLanesNatWidth_b32 bv5T.lds (fun l => 4 * l.val) (fun _ _ => BitVec.ofNat 32 padVal)).symm]
          rw [bvWriteLanesNatWidth_b32_linear]
          simp only [execBvInstr, bv5T, hl5, bv2T, hl2, hl1, hMatch.lds_eq, Nat.not_lt_zero, ↓reduceIte]
          by_cases hcond : a % 4 = 0 ∧ a / 4 < hk.ctaThreads
          · have hcondB : (a % 4 == 0 && a / 4 < hk.ctaThreads) = true := by
              simp [hcond.1, hcond.2]
            simp [hcond, hcondB]
          · have hcondB : (a % 4 == 0 && a / 4 < hk.ctaThreads) = false := by
              by_cases h1 : a % 4 = 0 <;> by_cases h2 : a / 4 < hk.ctaThreads <;> simp [h1, h2] at hcond ⊢
            simp [hcond, hcondB]
        · intro i hi cur ⟨_, _, _, hs81, hs82, _, _, _, _, _⟩
          rw [hs81, hs82]
          exact (bv32_ofNat_lt_iff i rem (by omega) (by omega)).2 hi
        · intro i hi cur ⟨chbm, cka, chs80, chs81, chs82, chs20, chu32, chv0, chv8, chlds⟩
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s1 hs1; subst hs1
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s2 hs2; subst hs2
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s3 hs3; subst hs3
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s4 hs4; subst hs4
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s5 hs5; subst hs5
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s6 hs6; subst hs6
          apply BvGStmtWP.atomic _ rfl rfl
          have hi8 : tid < 8 := Nat.lt_of_lt_of_le hTid hPtrLen
          obtain ⟨hp1, hp2⟩ := physPtrSaddr_lt20 hi8
          have hBasePtr : bvAddr64 (cur.sgprs (physPtrSaddr tid)) (cur.sgprs (physPtrSaddr tid + 1)) =
              st.ptrs tid := by
            rw [chs20 _ (by omega), chs20 _ (by omega), hMatch.ptrs_eq tid hTid, hMatch.ptrs_st]
          have hWgILt : 4 * (st.wgX * hk.ctaThreads + i) < 2 ^ 32 := by omega
          have hILt32 : i < 2 ^ 32 := by omega
          have h4ILt : 4 * i < 2 ^ 32 := by omega
          have hS36 : (execBvInstr (.sAddU32 36 80 81) { cur with scc := true }).sgprs 36 =
              BitVec.ofNat 32 (st.wgX * hk.ctaThreads + i) := by
            simp [execBvInstr, bvSetIdx_same, chs80, chs81, bv32_add_ofNat]
          have hV4_g : ∀ l : Fin hk.ctaThreads,
              ((execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                  (execBvInstr (.sAddU32 36 80 81) { cur with scc := true }))).vgprs l 4).zeroExtend 64 =
                BitVec.ofNat 64 (4 * (st.wgX * hk.ctaThreads + i)) := fun l => by
            simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same, bvEvalValuOp,
              bvEvalValuSrc, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some,
              bvReadSpanDword, GRegSpan.v, GRegSpan.s, Nat.add_zero, bvSetIdx_same, chs80, chs81, bv32_add_ofNat]
            exact bvShl2_zeroExtend64 hWgILt
          have hV5_g : ∀ l : Fin hk.ctaThreads,
              (execBvInstr (.globalLoad .b32 (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0)
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                    (execBvInstr (.sAddU32 36 80 81) { cur with scc := true })))).vgprs l 5 =
                st.hbm (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 i) := fun l => by
            have hGl : ∀ sPre : BvWaveState hk.ctaThreads,
                (execBvInstr (.globalLoad .b32 (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0) sPre).vgprs l 5 =
                sPre.hbm (bvAddr64 (sPre.sgprs (physPtrSaddr tid)) (sPre.sgprs (physPtrSaddr tid + 1)) +
                  BitVec.ofNat 64 0 + (sPre.vgprs l 4).zeroExtend 64) := fun sPre => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same,
                bvReadSpanDword, Nat.mul_zero, BitVec.add_zero]
            have hPreHbm : (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                  (execBvInstr (.sAddU32 36 80 81) { cur with scc := true }))).hbm = cur.hbm := rfl
            have hPreSgpr : ∀ s, s ≠ 36 →
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                    (execBvInstr (.sAddU32 36 80 81) { cur with scc := true }))).sgprs s = cur.sgprs s := by
              intro s hs
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, bvSetIdx_of_ne _ _ hs]
            rw [hGl, hV4_g l, hPreHbm,
              hPreSgpr (physPtrSaddr tid) (by omega), hPreSgpr (physPtrSaddr tid + 1) (by omega),
              chbm, hMatch.hbm_eq,
              chs20 (physPtrSaddr tid) (by omega), chs20 (physPtrSaddr tid + 1) hp2,
              hMatch.ptrs_eq tid hTid, hMatch.ptrs_st]
            simp [hElemAddr64]
          refine ⟨by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, chbm],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, cka],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetIdx_of_ne _ _ (by omega : 80 ≠ 81), bvSetIdx_of_ne _ _ (by omega : 80 ≠ 36), chs80],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetIdx_same, bvSetIdx_of_ne _ _ (by omega : 81 ≠ 36), chs81, bv32_add_ofNat],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetIdx_of_ne _ _ (by omega : 82 ≠ 81), bvSetIdx_of_ne _ _ (by omega : 82 ≠ 36), chs82],
            fun s hs => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetIdx_of_ne _ _ (by omega : s ≠ 81), bvSetIdx_of_ne _ _ (by omega : s ≠ 36), chs20 s hs],
            fun j hj => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 81), bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 36), chu32 j hj],
            fun l => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4), bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 5), chv0 l],
            fun l r hr => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 4),
                bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 5), chv8 l r hr],
            ?_⟩
          funext a
          have hV4_l : ∀ l : Fin hk.ctaThreads,
              ((execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                  (execBvInstr (.globalLoad .b32 (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0)
                    (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                      (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                        (execBvInstr (.sAddU32 36 80 81) { cur with scc := true })))))).vgprs l 4).toNat =
                4 * i := fun l => by
            have hMov4 : ∀ sPre : BvWaveState hk.ctaThreads,
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)]) sPre)).vgprs l 4 =
                sPre.sgprs 81 <<< ((BitVec.ofNat 32 2).toNat &&& 31) := fun sPre => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same, bvEvalValuOp,
                bvEvalValuSrc, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some,
                bvReadSpanDword, Nat.add_zero]
              simp [GRegSpan.v, GRegSpan.s]
            have hS81Pre : (execBvInstr (.globalLoad .b32 (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0)
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                    (execBvInstr (.sAddU32 36 80 81) { cur with scc := true })))).sgprs 81 =
                BitVec.ofNat 32 i := by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetIdx_of_ne _ _ (by omega : 81 ≠ 36), chs81]
            rw [hMov4, hS81Pre]
            exact bvShl2_of_toNat_lt h4ILt
          have hV5_l : ∀ l : Fin hk.ctaThreads,
              bvReadSpanDword
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                    (execBvInstr (.globalLoad .b32 (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0)
                      (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                        (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                          (execBvInstr (.sAddU32 36 80 81) { cur with scc := true }))))))
                (GRegSpan.v 5 1) l 0 =
                st.hbm (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 i) := fun l => by
            simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero, execBvInstr, bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by omega : 5 ≠ 4)]
            exact hV5_g l
          have hTopLds : ∀ sPre : BvWaveState hk.ctaThreads,
              (execBvInstr (.sAddImm1U32 81 81)
                (execBvInstr (.dsWrite .b32 4 (GRegSpan.v 5 1) 0) sPre)).lds =
              bvWriteLanesNatWidth .b32 sPre.lds (fun l => (sPre.vgprs l 4).toNat + 0)
                (fun l d => bvReadSpanDword sPre (GRegSpan.v 5 1) l d) := fun _ => rfl
          have hPreLds : (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
              (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                (execBvInstr (.globalLoad .b32 (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0)
                  (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                    (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                      (execBvInstr (.sAddU32 36 80 81) { cur with scc := true })))))).lds =
              cur.lds := rfl
          rw [hTopLds]
          simp only [Nat.add_zero]
          rw [bvWriteLanesNatWidth_b32_const hCtaPos _ (4 * i)
            (st.hbm (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 i)) _ _
            hV4_l hV5_l, hPreLds, chlds]
          by_cases ha : a = 4 * i
          · subst ha
            have hiW : i < hk.ctaThreads := by omega
            have h4 : (4 * i) % 4 = 0 := by omega
            have hdiv : (4 * i) / 4 = i := by omega
            simp [beq_self_eq_true, h4, hdiv, hiW, Nat.lt_succ_self]
          · have hne : (a == 4 * i) = false := beq_false_of_ne ha
            simp only [hne, Bool.false_eq_true, ↓reduceIte]
            by_cases hc : (a % 4 == 0 && a / 4 < hk.ctaThreads) = true
            · simp only [hc, ↓reduceIte]
              simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
              have hneDiv : a / 4 ≠ i := fun h => ha (by omega)
              have hltIff : a / 4 < i ↔ a / 4 < i + 1 := by omega
              simp [hltIff]
            · simp [hc]
        · intro cur hInv
          refine ⟨?_, ?_⟩
          · rw [hInv.2.2.2.1, hInv.2.2.2.2.1]
            exact (bv32_ofNat_lt_iff rem rem (by omega) (by omega)).not.mpr (Nat.lt_irrefl rem)
          · simpa only [loopInv] using hInv
      refine .seq _ _ hLoopWP ?_
      intro bv12 ⟨hb12, hk12, _, _, _, hs20_12, hu32_12, hv0_12, hv8_12, hlds12⟩
      refine .seq _ _ (.barrier bv12 rfl) ?_
      intro bv13 hbv13; subst hbv13
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro bv14 hbv14; subst hbv14
      rw [hDstEq]
      apply BvGStmtWP.atomic _ rfl rfl
      have hTailLdsEq : bv12.lds =
          tailLoadLds st.lds st.hbm (st.ptrs tid) st.wgX hk.ctaThreads N 0 padVal := by
        funext a
        simp only [hlds12, tailLoadLds, hHas, hRemLt, and_self, ↓reduceIte, rem]
      refine
        { hbm_eq := by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hb12, hMatch.hbm_eq]
          lds_eq := by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hTailLdsEq]
          wg_eq := by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hs20_12 2 (by omega), hMatch.wg_eq]
          ptrs_eq := fun idx hidx => by
            have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
            obtain ⟨_, hhi⟩ := physPtrSaddr_lt20 hi8
            simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              hs20_12 (physPtrSaddr idx) (by omega), hs20_12 (physPtrSaddr idx + 1) hhi,
              hMatch.ptrs_eq idx hidx]
          u32s_eq := fun j hj => by
            simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hu32_12 j hj]
          lane_eq := fun l => by
            simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id),
              bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4), hv0_12 l, hMatch.lane_eq l]
          tregs_eq := fun l r hr => by
            simp only [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
            by_cases heq : r = dst.id
            · subst heq
              simp only [bvSetLaneReg_same, hSetReg_same, bvEvalValuOp, bvEvalValuSrc,
                List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some,
                bvReadSpanDword, GRegSpan.v, Nat.add_zero, hv0_12 l, hMatch.lane_eq l,
                bvShl2_of_toNat_lt (by omega : 4 * l.val < 2 ^ 32), hlds12]
              have hc : (4 * l.val % 4 == 0 && 4 * l.val / 4 < hk.ctaThreads) = true := by
                simp [l.isLt]
              have hdiv : 4 * l.val / 4 = l.val := by omega
              have hiff : l.val < rem ↔ st.wgX * hk.ctaThreads + l.val < N := by omega
              simp [hc, hdiv, hiff]
            · simp only [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
                bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 4),
                hSetReg_ne _ _ _ _ _ heq, hv8_12 l r hr, hMatch.tregs_eq l r hr]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
    · have hGeBv : ¬ BitVec.ofNat 32 rem < BitVec.ofNat 32 hk.ctaThreads := by
        rw [bv32_ofNat_lt_iff rem hk.ctaThreads (by omega) hCtaLt32]
        exact hRemLt
      have h83Eq5 : bv5.sgprs 83 = 0#32 := by rw [hs83_5, hs82_4, hs81_4, if_neg hGeBv]
      refine .predSplit_false h83Eq5 ?_
      set bv5F : BvWaveState hk.ctaThreads := { bv5 with scc := false }
      have hMatch5F : HWaveMatchesBv hk hk.ctaThreads ptrs u32s st bv5F :=
        { hbm_eq := by simp only [bv5F, hb5, execBvInstr, bv2T, hb2, hb1]; exact hMatch.hbm_eq
          lds_eq := by simp only [bv5F, hl5, execBvInstr, bv2T, hl2, hl1]; exact hMatch.lds_eq
          wg_eq := by simp [bv5F, hPresMatch5 2 (by omega), hMatch.wg_eq]
          ptrs_eq := fun idx hidx => by
            have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
            obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
            rw [show bv5F.sgprs (physPtrSaddr idx) = bv₀.sgprs (physPtrSaddr idx) from by
              simp only [bv5F]; exact hPresMatch5 (physPtrSaddr idx) (by omega),
              show bv5F.sgprs (physPtrSaddr idx + 1) = bv₀.sgprs (physPtrSaddr idx + 1) from by
              simp only [bv5F]; exact hPresMatch5 (physPtrSaddr idx + 1) (by omega)]
            exact hMatch.ptrs_eq idx hidx
          u32s_eq := fun j hj => by simp [bv5F, hU32_5 j hj]
          lane_eq := fun l => by simp only [bv5F, hv5, execBvInstr, bv2T, hv2, hv1]; exact hMatch.lane_eq l
          tregs_eq := fun l r hr => by simp only [bv5F, hv5, execBvInstr, bv2T, hv2, hv1]; exact hMatch.tregs_eq l r hr
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
      have hAddr := emitGlobalTileAddr_bvWP hk ptrs u32s hPtrLen hU32Len hElem4 hCtaPos
        tid hTid st bv5F hMatch5F hBound
      refine .seq _ _ hAddr ?_
      intro bv6 ⟨hm6, hv2_6⟩
      rw [hDstEq]
      apply BvGStmtWP.atomic bv6 rfl rfl
      have hTailLdsEq : bv6.lds =
          tailLoadLds st.lds st.hbm (st.ptrs tid) st.wgX hk.ctaThreads N 0 padVal := by
        simp [hm6.lds_eq, tailLoadLds, show ¬ (N - st.wgX * hk.ctaThreads < hk.ctaThreads) from hRemLt]
      refine
        { hbm_eq := by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hm6.hbm_eq]
          lds_eq := by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hTailLdsEq]
          wg_eq := by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hm6.wg_eq]
          ptrs_eq := fun idx hidx => by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hm6.ptrs_eq idx hidx]
          u32s_eq := fun j hj => by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hm6.u32s_eq j hj]
          lane_eq := fun l => by
            simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id), hm6.lane_eq l]
          tregs_eq := fun l r hr => by
            simp only [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
            by_cases heq : r = dst.id
            · subst heq
              have hBasePtr : bvAddr64 (bv6.sgprs (physPtrSaddr tid)) (bv6.sgprs (physPtrSaddr tid + 1)) =
                  st.ptrs tid := by rw [hm6.ptrs_eq tid hTid, ← hm6.ptrs_st]
              have hInB : st.wgX * hk.ctaThreads + l.val < N := by have := l.isLt; omega
              simp [bvSetLaneReg_same, hSetReg_same, hBasePtr, hv2_6 l, hm6.hbm_eq,
                hElemAddr64, hInB]
            · simp [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
                hSetReg_ne _ _ _ _ _ heq, hm6.tregs_eq l r hr]
          ptrs_st := hm6.ptrs_st
          u32s_st := hm6.u32s_st }
  · have hGeBv : ¬ bv1.sgprs 80 < bv1.sgprs (20 + lenParamId % 16) := by
      rw [hs80_1, hLenS, hNEq, bv32_ofNat_lt_iff _ N hWgLt32 hNlt32]
      exact hHas
    have h83Eq : bv2.sgprs 83 = 0#32 := by rw [hs83_2, if_neg hGeBv]
    refine .predSplit_false h83Eq ?_
    simp only [emitLoadImm, hPad64, ↓reduceIte, hDstBaseEq]
    apply BvGStmtWP.atomic { bv2 with scc := false } rfl rfl
    have hTailLdsEq : bv2.lds =
        tailLoadLds st.lds st.hbm (st.ptrs tid) st.wgX hk.ctaThreads N 0 padVal := by
      simp [hl2, hl1, hMatch.lds_eq, tailLoadLds, hHas]
    refine
      { hbm_eq := by simp [execBvInstr, bvWriteSpanDwords_vgpr1, hb2, hb1, hMatch.hbm_eq]
        lds_eq := by simp [execBvInstr, bvWriteSpanDwords_vgpr1, hTailLdsEq]
        wg_eq := by simp [execBvInstr, bvWriteSpanDwords_vgpr1, hPresMatch2 2 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega), hMatch.wg_eq]
        ptrs_eq := fun idx hidx => by
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
          simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
          rw [hPresMatch2 (physPtrSaddr idx) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega),
            hPresMatch2 (physPtrSaddr idx + 1) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
          exact hMatch.ptrs_eq idx hidx
        u32s_eq := fun j hj => by
          have hj16 : 20 + j < 36 := by omega
          simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
          rw [hPresMatch2 (20 + j) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
          exact hMatch.u32s_eq j hj
        lane_eq := fun l => by
          simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
          simp [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id),
            hv2, hv1, hMatch.lane_eq l]
        tregs_eq := fun l r hr => by
          simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
          by_cases heq : r = dst.id
          · subst heq
            have hOob : ¬ (st.wgX * hk.ctaThreads + l.val < N) := by omega
            simp [bvSetLaneReg_same, hSetReg_same, bvEvalValuOp, bvEvalValuSrc, hOob]
          · simp [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
              hSetReg_ne _ _ _ _ _ heq, hv2, hv1, hMatch.tregs_eq l r hr]
        ptrs_st := hMatch.ptrs_st
        u32s_st := hMatch.u32s_st }

private lemma lowerTileTailStore_bvWP (hk : HKernel) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hPtrLen : hk.tensors.length ≤ regMapPtrSlots) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hElem4 : hk.tensors.all (fun t => t.elemBytes == 4) = true)
    (hCtaPos : 0 < hk.ctaThreads) (hPow2Cta : isPow2Bool hk.ctaThreads = true)
    (hStgEqCta : hk.ctaThreads = 2 ^ Nat.log2 hk.ctaThreads)
    (hStgLtCta : Nat.log2 hk.ctaThreads < 16) (hCta32k : hk.ctaThreads < 32768)
    (src : TileReg) (hsrcAcc : src.isAccum = false) (hsrc40 : src.id < regMapVecSlots) (hsrcDw1 : src.dwords = 1)
    (tid : Nat) (hTid : tid < hk.tensors.length)
    (lenParamId : Nat) (hLen : lenParamId < hk.u32Params.length)
    (blockSize : Nat) (hBlk : blockSize = hk.ctaThreads)
    (st : HWaveState hk.ctaThreads)
    (hBound : 4 * (st.wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    (bv₀ : BvWaveState hk.ctaThreads) (hMatch : HWaveMatchesBv hk hk.ctaThreads ptrs u32s st bv₀) :
    BvGStmtWP (lowerTileTailStore hk.arch hk.ctaThreads hk.tensors [] src tid lenParamId blockSize) bv₀
      (HWaveMatchesBv hk hk.ctaThreads ptrs u32s
        { st with
          lds := tailStoreLds st.lds st.tregs src.id st.wgX blockSize (st.u32s lenParamId).toNat
          hbm := tailWriteHbm st.hbm (st.ptrs tid) st.wgX blockSize (st.u32s lenParamId).toNat 0
            (fun l => st.tregs l src.id) }) := by
  subst hBlk
  unfold lowerTileTailStore
  have hSrcEq : physTileReg hk.arch src = GRegSpan.v (8 + 4 * src.id) 1 := by
    simp [physTileReg, hsrcAcc, Nat.mod_eq_of_lt hsrc40, hsrcDw1, GRegSpan.v]
  have hWgLt32 : st.wgX * hk.ctaThreads < 2 ^ 32 := by omega
  have h4CtaLt : 4 * hk.ctaThreads < 2 ^ 32 := by omega
  have hCtaLt32 : hk.ctaThreads < 2 ^ 32 := by omega
  have hInj : ∀ l₁ l₂ : Fin hk.ctaThreads,
      hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l₁.val =
      hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l₂.val → l₁ = l₂ :=
    fun l₁ l₂ hEq => Fin.ext (bv32_eq_of_add64 (st.ptrs tid) l₁.isLt l₂.isLt hBound hEq)
  have hBase := emitScalarMulConst_cta_bvWP hk 80 2 (by decide) (by decide)
    bv₀ st.wgX hMatch.wg_eq
  refine .seq _ _ hBase ?_
  intro bv1 ⟨hb1, hl1, hk1, hv1, hs80_1, hrest1⟩
  have hLenS : bv1.sgprs (20 + lenParamId % 16) = u32s lenParamId := by
    rw [hrest1 _ (by omega) (by omega) (by omega), Nat.mod_eq_of_lt (lt_of_lt_of_le hLen hU32Len), hMatch.u32s_eq lenParamId hLen]
  have hHasTail := emitScalarLt_bvWP "tail_store_has" 83 80 (20 + lenParamId % 16) 81 82
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) bv1
  refine .seq _ _ hHasTail ?_
  intro bv2 ⟨hb2, hl2, hk2, hv2, hs83_2, hrest2⟩
  have hS80_2 : bv2.sgprs 80 = BitVec.ofNat 32 (st.wgX * hk.ctaThreads) := by
    rw [hrest2 80 (by omega) (by omega) (by omega), hs80_1]
  have hLen_2 : bv2.sgprs (20 + lenParamId % 16) = u32s lenParamId := by
    rw [hrest2 _ (by omega) (by omega) (by omega), hLenS]
  have hPresMatch2 : ∀ r, r ≠ 80 → r ≠ 81 → r ≠ 82 → r ≠ 83 → r ≠ 38 → r ≠ 39 →
      bv2.sgprs r = bv₀.sgprs r := fun r h0 h1 h2 h3 h38 h39 => by
    rw [hrest2 r h3 h1 h2, hrest1 r h0 h38 h39]
  set N := (st.u32s lenParamId).toNat
  have hNlt32 : N < 2 ^ 32 := BitVec.isLt (st.u32s lenParamId)
  have hNEq : u32s lenParamId = BitVec.ofNat 32 N := by
    rw [← hMatch.u32s_st]
    apply BitVec.eq_of_toNat_eq
    simp [N, Nat.mod_eq_of_lt hNlt32]
  by_cases hHas : st.wgX * hk.ctaThreads < N
  · have hLtBv : bv1.sgprs 80 < bv1.sgprs (20 + lenParamId % 16) := by
      rw [hs80_1, hLenS, hNEq, bvAdd_lt_eq_nat]
      simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hWgLt32, Nat.mod_eq_of_lt hNlt32]
      exact hHas
    have h83Ne : bv2.sgprs 83 ≠ 0#32 := by rw [hs83_2, if_pos hLtBv]; decide
    refine .predSplit_true h83Ne ?_
    set bv2T : BvWaveState hk.ctaThreads := { bv2 with scc := true }
    refine .seq _ _ (.atomic bv2T rfl rfl rfl) ?_
    intro bv3 hbv3; subst hbv3
    refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
    intro bv4 hbv4; subst hbv4
    set rem := N - st.wgX * hk.ctaThreads
    have hs82_4 : (execBvInstr (Cdna3Instr.sMovkI32 81 (hk.ctaThreads % 65536))
        (execBvInstr (Cdna3Instr.sSubU32 82 (20 + lenParamId % 16) 80) bv2T)).sgprs 82 =
        BitVec.ofNat 32 rem := by
      simp only [execBvInstr, bv2T, bvSetIdx_of_ne _ _ (by omega : 82 ≠ 81), bvSetIdx_same,
        hLen_2, hS80_2, hNEq]
      apply BitVec.eq_of_toNat_eq
      have hSub : (BitVec.ofNat 32 N - BitVec.ofNat 32 (st.wgX * hk.ctaThreads)).toNat = rem := by
        rw [bvSub_toNat_of_lt _ _ ((bv32_ofNat_lt_iff _ _ hWgLt32 hNlt32).2 hHas)]
        simp only [BitVec.toNat_ofNat]
        rw [Nat.mod_eq_of_lt hWgLt32, Nat.mod_eq_of_lt hNlt32]
      rw [hSub, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : rem < 2 ^ 32)]
    have hs81_4 : (execBvInstr (Cdna3Instr.sMovkI32 81 (hk.ctaThreads % 65536))
        (execBvInstr (Cdna3Instr.sSubU32 82 (20 + lenParamId % 16) 80) bv2T)).sgprs 81 =
        BitVec.ofNat 32 hk.ctaThreads := by
      have hMod65 : hk.ctaThreads % 65536 = hk.ctaThreads := by
        have hlt16 : hk.ctaThreads < 65536 := by
          rw [hStgEqCta]; exact Nat.pow_lt_pow_right (by omega) hStgLtCta
        exact Nat.mod_eq_of_lt hlt16
      simp [execBvInstr, bvSetIdx_same, hMod65, bv_signExtend_ofNat16_lt _ hCta32k]
    have hIsPartial := emitScalarLt_bvWP "tail_store_is_partial" 83 82 81 36 37
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      (by omega) (by omega) (by omega) (by omega)
      (execBvInstr (Cdna3Instr.sMovkI32 81 (hk.ctaThreads % 65536))
        (execBvInstr (Cdna3Instr.sSubU32 82 (20 + lenParamId % 16) 80) bv2T))
    refine .seq _ _ hIsPartial ?_
    intro bv5 ⟨hb5, hl5, hk5, hv5, hs83_5, hrest5⟩
    have hS80_5 : bv5.sgprs 80 = BitVec.ofNat 32 (st.wgX * hk.ctaThreads) := by
      rw [hrest5 80 (by omega) (by omega) (by omega)]
      simp [execBvInstr, bv2T, hS80_2, bvSetIdx_of_ne _ _ (by omega : 80 ≠ 81), bvSetIdx_of_ne _ _ (by omega : 80 ≠ 82)]
    have hPresMatch5 : ∀ s, s < 20 → bv5.sgprs s = bv₀.sgprs s := fun s hs => by
      rw [hrest5 s (by omega) (by omega) (by omega)]
      simp [execBvInstr, bv2T, bvSetIdx_of_ne _ _ (by omega : s ≠ 81), bvSetIdx_of_ne _ _ (by omega : s ≠ 82),
        hPresMatch2 s (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
    have hU32_5 : ∀ j, j < hk.u32Params.length → bv5.sgprs (20 + j) = u32s j := fun j hj => by
      rw [hrest5 _ (by omega) (by omega) (by omega)]
      simp [execBvInstr, bv2T, bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 81),
        bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 82),
        hPresMatch2 (20 + j) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega), hMatch.u32s_eq j hj]
    have hLen_5 : bv5.sgprs (20 + lenParamId % 16) = u32s lenParamId := by
      rw [Nat.mod_eq_of_lt (lt_of_lt_of_le hLen hU32Len)]; exact hU32_5 lenParamId hLen
    by_cases hRemLt : rem < hk.ctaThreads
    · have hPartBv : BitVec.ofNat 32 rem < BitVec.ofNat 32 hk.ctaThreads :=
        (bv32_ofNat_lt_iff rem hk.ctaThreads (by omega) hCtaLt32).2 hRemLt
      have h83Ne5 : bv5.sgprs 83 ≠ 0#32 := by
        rw [hs83_5, hs82_4, hs81_4, if_pos hPartBv]; decide
      refine .predSplit_true h83Ne5 ?_
      set bv5T : BvWaveState hk.ctaThreads := { bv5 with scc := true }
      have hStageLdsWP : BvGStmtWP
          (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 0 1)] 0)
          (.seq (.ldsWrite 4 (GRegSpan.v (8 + 4 * src.id) 1) 0 .b32 (.linear hk.ctaThreads) 0)
                .barrier))
          bv5T
          (fun s => s = execBvInstr (.dsWrite .b32 4 (GRegSpan.v (8 + 4 * src.id) 1) 0)
            (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)) := by
        refine .seq _ _ (.atomic bv5T rfl rfl rfl) ?_
        intro bv6 hbv6; subst hbv6
        refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
        intro bv7 hbv7; subst hbv7
        exact .barrier _ rfl
      rw [hSrcEq]
      refine .seq _ _ hStageLdsWP ?_
      intro bv8 hbv8; subst hbv8
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro bv9 hbv9; subst hbv9
      refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
      intro bv10 hbv10; subst hbv10
      set expLds := tailStoreLds st.lds st.tregs src.id st.wgX hk.ctaThreads N
      set loopInv : Nat → BvWaveState hk.ctaThreads → Prop := fun i cur =>
        cur.lds = expLds ∧ cur.kernarg = bv₀.kernarg ∧
        cur.sgprs 80 = BitVec.ofNat 32 (st.wgX * hk.ctaThreads) ∧
        cur.sgprs 81 = BitVec.ofNat 32 i ∧
        cur.sgprs 82 = BitVec.ofNat 32 rem ∧
        (∀ s, s < 20 → cur.sgprs s = bv₀.sgprs s) ∧
        (∀ j, j < hk.u32Params.length → cur.sgprs (20 + j) = u32s j) ∧
        (∀ l : Fin hk.ctaThreads, cur.vgprs l 0 = bv₀.vgprs l 0) ∧
        (∀ l : Fin hk.ctaThreads, ∀ r < 40, cur.vgprs l (8 + 4 * r) = bv₀.vgprs l (8 + 4 * r)) ∧
        cur.hbm = seqPrefixHbm st.hbm (st.ptrs tid) st.wgX (fun l => st.tregs l src.id) i
      have hStageLds : (execBvInstr (.dsWrite .b32 4 (GRegSpan.v (8 + 4 * src.id) 1) 0)
            (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)).lds =
          expLds := by
        have hAddr : (fun l : Fin hk.ctaThreads =>
            ((execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)])
              bv5T).vgprs l 4).toNat) = fun l => 4 * l.val := funext fun l => by
          simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, Nat.add_zero,
            List.getElem?_cons_succ, List.getElem?_cons_zero,
            Option.getD_some, GRegSpan.v, bv5T, hv5, bv2T, hv2, hv1, execBvInstr, hMatch.lane_eq l]
          exact bvShl2_of_toNat_lt (by omega : 4 * l.val < 2 ^ 32)
        have hVal : (fun (l : Fin hk.ctaThreads) =>
            bvReadSpanDword (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)])
              bv5T) (GRegSpan.v (8 + 4 * src.id) 1) l 0) = fun l => st.tregs l src.id := funext fun l => by
          simp only [execBvInstr, bvReadSpanDword, bvWriteSpanDwords_vgpr1]
          simp [GRegSpan.v, bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * src.id ≠ 4),
            bv5T, hv5, bv2T, hv2, hv1, hMatch.tregs_eq l src.id hsrc40, execBvInstr]
        have hLds5T : (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T).lds =
            bv5T.lds := rfl
        have hDsLds : ∀ sPre : BvWaveState hk.ctaThreads,
            (execBvInstr (.dsWrite .b32 4 (GRegSpan.v (8 + 4 * src.id) 1) 0) sPre).lds =
            bvWriteLanesNat sPre.lds (fun l => (sPre.vgprs l 4).toNat + 0)
              (fun l => bvReadSpanDword sPre (GRegSpan.v (8 + 4 * src.id) 1) l 0) := fun sPre => by
          simp [execBvInstr, bvWriteLanesNatWidth_b32]
        rw [hDsLds, hLds5T]
        simp only [Nat.add_zero, hAddr, hVal]
        rw [show bvWriteLanesNat bv5T.lds (fun l => 4 * l.val) (fun l => st.tregs l src.id) =
            bvWriteLanesNatWidth .b32 bv5T.lds (fun l => 4 * l.val) (fun l _ => st.tregs l src.id) from
          (bvWriteLanesNatWidth_b32 bv5T.lds (fun l => 4 * l.val) (fun l _ => st.tregs l src.id)).symm]
        rw [bvWriteLanesNatWidth_b32_linear]
        funext a
        simp only [expLds, tailStoreLds, hHas,
          show N - st.wgX * hk.ctaThreads < hk.ctaThreads from hRemLt,
          and_self, ↓reduceIte, execBvInstr, bv5T, hl5, bv2T, hl2, hl1, hMatch.lds_eq]
      have hLoopWP : BvGStmtWP (.forRange "tail_store_loop" 81 82 (.const hk.ctaThreads)
          (.seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 81 1)] 0)
          (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
          (.seq (.ldsRead (GRegSpan.v 5 1) 4 0 .b32 (.linear hk.ctaThreads) 0)
          (.seq (.letScalar 36 .add 80 81)
          (.seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 36 1)] 0)
          (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
                (.globalStore (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0 .b32 1 1))))))))
          (execBvInstr (.sMovkI32 81 0)
            (execBvInstr (.sSubU32 82 (20 + lenParamId % 16) 80)
              (execBvInstr (.dsWrite .b32 4 (GRegSpan.v (8 + 4 * src.id) 1) 0)
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T))))
          (loopInv rem) := by
        refine .forRange loopInv rem ?_ ?_ ?_ ?_
        · refine ⟨by
              have hTopLds : (execBvInstr (.sMovkI32 81 0) (execBvInstr (.sSubU32 82 (20 + lenParamId % 16) 80)
                  (execBvInstr (.dsWrite .b32 4 (GRegSpan.v (8 + 4 * src.id) 1) 0)
                    (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)))).lds =
                  (execBvInstr (.dsWrite .b32 4 (GRegSpan.v (8 + 4 * src.id) 1) 0)
                    (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 0 1)]) bv5T)).lds := rfl
              rw [hTopLds, hStageLds],
            by simp [execBvInstr, bv5T, hk5, bv2T, hk2, hk1],
            by simp [execBvInstr, bv5T, bv2T, bvSetIdx_of_ne _ _ (by omega : 80 ≠ 81),
              bvSetIdx_of_ne _ _ (by omega : 80 ≠ 82), hS80_5],
            by simp [execBvInstr, bvSetIdx_same],
            by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bv5T, bv2T,
                bvSetIdx_of_ne _ _ (by omega : 82 ≠ 81), bvSetIdx_same,
                hLen_5, hS80_5, hNEq]
              apply BitVec.eq_of_toNat_eq
              have hSub : (BitVec.ofNat 32 N - BitVec.ofNat 32 (st.wgX * hk.ctaThreads)).toNat = rem := by
                rw [bvSub_toNat_of_lt _ _ ((bv32_ofNat_lt_iff _ _ hWgLt32 hNlt32).2 hHas)]
                simp only [BitVec.toNat_ofNat]
                rw [Nat.mod_eq_of_lt hWgLt32, Nat.mod_eq_of_lt hNlt32]
              rw [hSub, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : rem < 2 ^ 32)],
            fun s hs => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bv5T, bv2T,
                bvSetIdx_of_ne _ _ (by omega : s ≠ 81), bvSetIdx_of_ne _ _ (by omega : s ≠ 82)]
              exact hPresMatch5 s hs,
            fun j hj => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bv5T, bv2T,
                bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 81), bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 82)]
              exact hU32_5 j hj,
            fun l => by
              simp [execBvInstr, bv5T, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4),
                hv5, bv2T, hv2, hv1],
            fun l r hr => by
              simp [execBvInstr, bv5T, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 4),
                hv5, bv2T, hv2, hv1],
            by simp [execBvInstr, bvWriteSpanDwords_vgpr1, bv5T, hb5, bv2T, hb2, hb1, hMatch.hbm_eq, seqPrefixHbm]⟩
        · intro i hi cur ⟨_, _, _, hs81, hs82, _, _, _, _, _⟩
          rw [hs81, hs82]
          exact (bv32_ofNat_lt_iff i rem (by omega) (by omega)).2 hi
        · intro i hi cur ⟨clds, cka, chs80, chs81, chs82, chs20, chu32, chv0, chv8, chbm⟩
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s1 hs1; subst hs1
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s2 hs2; subst hs2
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s3 hs3; subst hs3
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s4 hs4; subst hs4
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s5 hs5; subst hs5
          refine .seq _ _ (.atomic _ rfl rfl rfl) ?_
          intro s6 hs6; subst hs6
          apply BvGStmtWP.atomic _ rfl rfl
          have h4ILt : 4 * i < 2 ^ 32 := by omega
          have hWgILt : 4 * (st.wgX * hk.ctaThreads + i) < 2 ^ 32 := by omega
          have hiW : i < hk.ctaThreads := by omega
          have hi8 : tid < 8 := Nat.lt_of_lt_of_le hTid hPtrLen
          obtain ⟨_, hp2⟩ := physPtrSaddr_lt20 hi8
          have hV5_lds : ∀ l : Fin hk.ctaThreads,
              (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 4 0)
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                    { cur with scc := true }))).vgprs l 5 = st.tregs ⟨i, hiW⟩ src.id := fun l => by
            have hv4l : ((execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                    { cur with scc := true })).vgprs l 4).toNat = 4 * i := by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same, bvEvalValuOp,
                bvEvalValuSrc, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some,
                bvReadSpanDword, GRegSpan.v, GRegSpan.s, Nat.add_zero, chs81]
              exact bvShl2_of_toNat_lt h4ILt
            have hDsR : ∀ sPre : BvWaveState hk.ctaThreads,
                (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 4 0) sPre).vgprs l 5 =
                sPre.lds ((sPre.vgprs l 4).toNat + 0) := fun sPre => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same]
            have hLdsPre : (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                  { cur with scc := true })).lds = cur.lds := rfl
            rw [hDsR, hLdsPre, hv4l, Nat.add_zero, clds]
            simp only [expLds, tailStoreLds, hHas,
              show N - st.wgX * hk.ctaThreads < hk.ctaThreads from hRemLt, and_self, ↓reduceIte]
            have hmod4 : (4 * i) % 4 = 0 ∧ (4 * i) / 4 < hk.ctaThreads := ⟨by omega, by omega⟩
            rw [dif_pos hmod4]
            have hIdx : (⟨(4 * i) / 4, hmod4.2⟩ : Fin hk.ctaThreads) = ⟨i, hiW⟩ := by
              ext; exact Nat.mul_div_right i (by decide : 0 < 4)
            rw [hIdx]
          have hV4_g : ∀ l : Fin hk.ctaThreads,
              ((execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                  (execBvInstr (.sAddU32 36 80 81)
                    (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 4 0)
                      (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                        (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                          { cur with scc := true })))))).vgprs l 4).zeroExtend 64 =
                BitVec.ofNat 64 (4 * (st.wgX * hk.ctaThreads + i)) := fun l => by
            have hMov4_g : ∀ sPre : BvWaveState hk.ctaThreads,
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)]) sPre)).vgprs l 4 =
                sPre.sgprs 36 <<< ((BitVec.ofNat 32 2).toNat &&& 31) := fun sPre => by
              simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_same, bvEvalValuOp,
                bvEvalValuSrc, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some,
                bvReadSpanDword, Nat.add_zero]
              simp [GRegSpan.v, GRegSpan.s]
            have hS36Pre : (execBvInstr (.sAddU32 36 80 81)
                (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 4 0)
                  (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                    (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                      { cur with scc := true })))).sgprs 36 =
                BitVec.ofNat 32 (st.wgX * hk.ctaThreads + i) := by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, bvSetIdx_same,
                chs80, chs81, bv32_add_ofNat]
            rw [hMov4_g, hS36Pre]
            exact bvShl2_zeroExtend64 hWgILt
          refine ⟨by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, clds],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, cka],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetIdx_of_ne _ _ (by omega : 80 ≠ 81), bvSetIdx_of_ne _ _ (by omega : 80 ≠ 36), chs80],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetIdx_same, bvSetIdx_of_ne _ _ (by omega : 81 ≠ 36), chs81, bv32_add_ofNat],
            by simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
              bvSetIdx_of_ne _ _ (by omega : 82 ≠ 81), bvSetIdx_of_ne _ _ (by omega : 82 ≠ 36), chs82],
            fun s hs => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetIdx_of_ne _ _ (by omega : s ≠ 81), bvSetIdx_of_ne _ _ (by omega : s ≠ 36), chs20 s hs],
            fun j hj => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 81), bvSetIdx_of_ne _ _ (by omega : 20 + j ≠ 36), chu32 j hj],
            fun l => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4), bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 5), chv0 l],
            fun l r hr => by
              simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1,
                bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 4),
                bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 5), chv8 l r hr],
            ?_⟩
          have hTopHbm : ∀ sPre : BvWaveState hk.ctaThreads,
              (execBvInstr (.sAddImm1U32 81 81)
                (execBvInstr (.globalStore .b32 (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0) sPre)).hbm =
              bvWriteLanesWidth .b32 sPre.hbm
                (fun l => bvAddr64 (sPre.sgprs (physPtrSaddr tid)) (sPre.sgprs (physPtrSaddr tid + 1)) +
                  BitVec.ofNat 64 0 + (sPre.vgprs l 4).zeroExtend 64)
                (fun l d => bvReadSpanDword sPre (GRegSpan.v 5 1) l d) := fun _ => rfl
          have hPreHbm : (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
              (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                (execBvInstr (.sAddU32 36 80 81)
                  (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 4 0)
                    (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                      (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                        { cur with scc := true })))))).hbm = cur.hbm := rfl
          have hPreSgprs : ∀ s, s ≠ 36 →
              (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                  (execBvInstr (.sAddU32 36 80 81)
                    (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 4 0)
                      (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                        (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                          { cur with scc := true })))))).sgprs s = cur.sgprs s := fun s hs => by
            simp [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, bvSetIdx_of_ne _ _ hs]
          have hValG : ∀ l : Fin hk.ctaThreads,
              bvReadSpanDword
                (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                  (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1)])
                    (execBvInstr (.sAddU32 36 80 81)
                      (execBvInstr (.dsRead .b32 (GRegSpan.v 5 1) 4 0)
                        (execBvInstr (.vAluOp .shl (GRegSpan.v 4 1) [.imm 2, .reg (GRegSpan.v 4 1)])
                          (execBvInstr (.vAluOp .mov (GRegSpan.v 4 1) [.reg (GRegSpan.s 81 1)])
                            { cur with scc := true }))))))
                (GRegSpan.v 5 1) l 0 = st.tregs ⟨i, hiW⟩ src.id := fun l => by
            simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero, execBvInstr,
              bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : 5 ≠ 4)]
            exact hV5_lds l
          rw [hTopHbm, hPreHbm]
          rw [bvWriteLanesWidth_b32_const hCtaPos cur.hbm
            (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 i)
            (st.tregs ⟨i, hiW⟩ src.id)]
          · rw [chbm]; simp only [seqPrefixHbm, hiW, ↓reduceDIte]
          · intro l
            rw [hPreSgprs (physPtrSaddr tid) (by omega), hPreSgprs (physPtrSaddr tid + 1) (by omega),
              chs20 (physPtrSaddr tid) (by omega), chs20 (physPtrSaddr tid + 1) hp2,
              hMatch.ptrs_eq tid hTid, hMatch.ptrs_st, hV4_g l]
            simp [hElemAddr64]
          · intro l
            exact hValG l
        · intro cur hInv
          refine ⟨?_, ?_⟩
          · rw [hInv.2.2.2.1, hInv.2.2.2.2.1]
            exact (bv32_ofNat_lt_iff rem rem (by omega) (by omega)).not.mpr (Nat.lt_irrefl rem)
          · simpa only [loopInv] using hInv
      refine .mono hLoopWP ?_
      intro bv12 ⟨clds, _, _, _, _, chs20, chu32, chv0, chv8, chbm⟩
      refine
        { hbm_eq := by
            rw [chbm, seqPrefixHbm_rem_eq_tailWriteHbm st.hbm (st.ptrs tid) st.wgX N
              (fun l => st.tregs l src.id) hInj hHas hRemLt]
          lds_eq := clds
          wg_eq := by rw [chs20 2 (by omega), hMatch.wg_eq]
          ptrs_eq := fun idx hidx => by
            have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
            obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
            rw [chs20 _ (by omega), chs20 _ (by omega), hMatch.ptrs_eq idx hidx]
          u32s_eq := fun j hj => chu32 j hj
          lane_eq := fun l => by rw [chv0 l, hMatch.lane_eq l]
          tregs_eq := fun l r hr => by rw [chv8 l r hr, hMatch.tregs_eq l r hr]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
    · have hGeBv : ¬ BitVec.ofNat 32 rem < BitVec.ofNat 32 hk.ctaThreads := by
        rw [bv32_ofNat_lt_iff rem hk.ctaThreads (by omega) hCtaLt32]
        exact hRemLt
      have h83Eq5 : bv5.sgprs 83 = 0#32 := by rw [hs83_5, hs82_4, hs81_4, if_neg hGeBv]
      refine .predSplit_false h83Eq5 ?_
      set bv5F : BvWaveState hk.ctaThreads := { bv5 with scc := false }
      have hMatch5F : HWaveMatchesBv hk hk.ctaThreads ptrs u32s st bv5F :=
        { hbm_eq := by simp only [bv5F, hb5, execBvInstr, bv2T, hb2, hb1]; exact hMatch.hbm_eq
          lds_eq := by simp only [bv5F, hl5, execBvInstr, bv2T, hl2, hl1]; exact hMatch.lds_eq
          wg_eq := by simp [bv5F, hPresMatch5 2 (by omega), hMatch.wg_eq]
          ptrs_eq := fun idx hidx => by
            have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
            obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
            rw [show bv5F.sgprs (physPtrSaddr idx) = bv₀.sgprs (physPtrSaddr idx) from by
              simp only [bv5F]; exact hPresMatch5 (physPtrSaddr idx) (by omega),
              show bv5F.sgprs (physPtrSaddr idx + 1) = bv₀.sgprs (physPtrSaddr idx + 1) from by
              simp only [bv5F]; exact hPresMatch5 (physPtrSaddr idx + 1) (by omega)]
            exact hMatch.ptrs_eq idx hidx
          u32s_eq := fun j hj => by simp [bv5F, hU32_5 j hj]
          lane_eq := fun l => by simp only [bv5F, hv5, execBvInstr, bv2T, hv2, hv1]; exact hMatch.lane_eq l
          tregs_eq := fun l r hr => by simp only [bv5F, hv5, execBvInstr, bv2T, hv2, hv1]; exact hMatch.tregs_eq l r hr
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
      have hAddr := emitGlobalTileAddr_bvWP hk ptrs u32s hPtrLen hU32Len hElem4 hCtaPos
        tid hTid st bv5F hMatch5F hBound
      refine .seq _ _ hAddr ?_
      intro bv6 ⟨hm6, hv2_6⟩
      rw [hSrcEq]
      apply BvGStmtWP.atomic bv6 rfl rfl
      have hTailLdsEq : bv6.lds =
          tailStoreLds st.lds st.tregs src.id st.wgX hk.ctaThreads N := by
        simp [hm6.lds_eq, tailStoreLds, show ¬ (N - st.wgX * hk.ctaThreads < hk.ctaThreads) from hRemLt]
      have hHbmFast : (execBvInstr (.globalStore .b32 (GRegSpan.v (8 + 4 * src.id) 1) 2 (physPtrSaddr tid) 0) bv6).hbm =
          tailWriteHbm st.hbm (st.ptrs tid) st.wgX hk.ctaThreads N 0 (fun l => st.tregs l src.id) := by
        have hAddrs : (fun l : Fin hk.ctaThreads =>
            bvAddr64 (bv6.sgprs (physPtrSaddr tid)) (bv6.sgprs (physPtrSaddr tid + 1)) + BitVec.ofNat 64 0 +
              (bv6.vgprs l 2).zeroExtend 64) =
            (fun l => hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l.val) := funext fun l => by
          rw [hm6.ptrs_eq tid hTid, ← hm6.ptrs_st, hv2_6 l]; simp [hElemAddr64]
        have hVals : (fun l : Fin hk.ctaThreads => bvReadSpanDword bv6 (GRegSpan.v (8 + 4 * src.id) 1) l 0) =
            (fun l => st.tregs l src.id) := funext fun l => by
          simp [bvReadSpanDword, GRegSpan.v, hm6.tregs_eq l src.id hsrc40]
        simp only [execBvInstr, bvWriteLanesWidth_b32, hm6.hbm_eq]
        rw [hAddrs, hVals]
        funext a
        simp only [bvWriteLanes, tailWriteHbm]
        have hcongr : (List.finRange hk.ctaThreads).find?
              (fun l => hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l.val == a) =
            (List.finRange hk.ctaThreads).find?
              (fun l => decide (st.wgX * hk.ctaThreads + l.val < N) &&
                (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l.val == a)) := by
          apply List.find?_congr
          intro l _
          have hIn : st.wgX * hk.ctaThreads + l.val < N := by have := l.isLt; omega
          simp [hIn]
        rw [hcongr]
        cases (List.finRange hk.ctaThreads).find? (fun l =>
          decide (st.wgX * hk.ctaThreads + l.val < N) &&
            (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l.val == a)) <;> rfl
      refine
        { hbm_eq := hHbmFast
          lds_eq := by simp [execBvInstr, hTailLdsEq]
          wg_eq := by simp [execBvInstr, hm6.wg_eq]
          ptrs_eq := fun idx hidx => by simp [execBvInstr, hm6.ptrs_eq idx hidx]
          u32s_eq := fun j hj => by simp [execBvInstr, hm6.u32s_eq j hj]
          lane_eq := fun l => by simp [execBvInstr, hm6.lane_eq l]
          tregs_eq := fun l r hr => by simp [execBvInstr, hm6.tregs_eq l r hr]
          ptrs_st := hm6.ptrs_st
          u32s_st := hm6.u32s_st }
  · have hGeBv : ¬ bv1.sgprs 80 < bv1.sgprs (20 + lenParamId % 16) := by
      rw [hs80_1, hLenS, hNEq, bv32_ofNat_lt_iff _ N hWgLt32 hNlt32]
      exact hHas
    have h83Eq : bv2.sgprs 83 = 0#32 := by rw [hs83_2, if_neg hGeBv]
    refine .predSplit_false h83Eq ?_
    apply BvGStmtWP.skip { bv2 with scc := false }
    have hTailLdsEq : bv2.lds =
        tailStoreLds st.lds st.tregs src.id st.wgX hk.ctaThreads N := by
      simp [hl2, hl1, hMatch.lds_eq, tailStoreLds, hHas]
    have hTailHbmEq : bv2.hbm =
        tailWriteHbm st.hbm (st.ptrs tid) st.wgX hk.ctaThreads N 0 (fun l => st.tregs l src.id) := by
      rw [hb2, hb1, hMatch.hbm_eq]
      funext a
      unfold tailWriteHbm
      have hnone : (List.finRange hk.ctaThreads).find? (fun l =>
          decide (st.wgX * hk.ctaThreads + l.val < N) &&
            (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l.val == a)) = none := by
        rw [List.find?_eq_none]
        intro l _ ht
        simp only [Bool.and_eq_true, decide_eq_true_eq] at ht
        omega
      rw [hnone]
    exact
      { hbm_eq := hTailHbmEq
        lds_eq := hTailLdsEq
        wg_eq := by rw [hPresMatch2 2 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]; exact hMatch.wg_eq
        ptrs_eq := fun idx hidx => by
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
          rw [hPresMatch2 (physPtrSaddr idx) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega),
            hPresMatch2 (physPtrSaddr idx + 1) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
          exact hMatch.ptrs_eq idx hidx
        u32s_eq := fun j hj => by
          have hj16 : 20 + j < 36 := by omega
          rw [hPresMatch2 (20 + j) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
          exact hMatch.u32s_eq j hj
        lane_eq := fun l => by rw [hv2, hv1]; exact hMatch.lane_eq l
        tregs_eq := fun l r hr => by rw [hv2, hv1]; exact hMatch.tregs_eq l r hr
        ptrs_st := hMatch.ptrs_st
        u32s_st := hMatch.u32s_st }

lemma lowerHStmtRawAux_refines_bvGStmtWP (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    {s : HStmt} (hsWf : s.wfRef (Nat.log2 hk.ctaThreads) hk.tensors.length hk.u32Params.length = true)
    {hst₀ hstF : HWaveState hk.ctaThreads}
    (hExec : HExec hk 0 s hst₀ hstF)
    (hBound : 4 * (hst₀.wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    (bv₀ : BvWaveState hk.ctaThreads)
    (hMatch : HWaveMatchesBv hk hk.ctaThreads ptrs u32s hst₀ bv₀) :
    BvGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] s)
      bv₀ (HWaveMatchesBv hk hk.ctaThreads ptrs u32s hstF) := by
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Nat.one_mul] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hWpos, _⟩, hPtrLen⟩, hU32Len⟩, _⟩, _⟩, hPow2⟩, hStgEq⟩, hElem4⟩, hStgLt⟩, _⟩, _⟩, _⟩
  have hCtaPos : 0 < hk.ctaThreads := hWpos
  have hPow2Cta : isPow2Bool hk.ctaThreads = true := hPow2
  have hStgEqCta : hk.ctaThreads = 2 ^ Nat.log2 hk.ctaThreads := hStgEq
  have hStgLtCta : Nat.log2 hk.ctaThreads < 16 := Nat.lt_trans hStgLt (by decide)
  have hCta32k : hk.ctaThreads < 32768 := by
    have h1 : 2 ^ Nat.log2 hk.ctaThreads < 2 ^ 15 :=
      Nat.pow_lt_pow_right (by omega) (show Nat.log2 hk.ctaThreads < 15 from hStgLt)
    rw [← hStgEqCta] at h1; omega
  induction hExec generalizing bv₀ with
  | skip st =>
      exact .skip bv₀ hMatch
  | syncThreads st =>
      exact .barrier bv₀ hMatch
  | seq h1 h2 ih1 ih2 =>
      rename_i s₁ s₂ st₀ stMid stF
      simp only [HStmt.wfRef, Bool.and_eq_true] at hsWf
      have hMidBound : 4 * (stMid.wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32 := by
        rw [HExec_wgX_eq h1]; exact hBound
      exact .seq (HWaveMatchesBv hk hk.ctaThreads ptrs u32s stMid)
        (HWaveMatchesBv hk hk.ctaThreads ptrs u32s stF)
        (ih1 hsWf.1 hBound bv₀ hMatch)
        (fun bvMid hMidMatch => ih2 hsWf.2 hMidBound bvMid hMidMatch)
  | parGrid hBody ih =>
      exact .ctaGrid (ih hsWf hBound bv₀ hMatch)
  | @condBranch_true _ condId t e st₀ stF hcond hT ih =>
      simp only [HStmt.wfRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      have hcid : condId < hk.u32Params.length := hsWf.1.1
      have hPhys : physCondSgpr hk.u32Params condId = 20 + condId := by simp [physCondSgpr, hcid]
      have hBvCond : bv₀.sgprs (physCondSgpr hk.u32Params condId) ≠ 0#32 := by
        rw [hPhys, hMatch.u32s_eq condId hcid, ← hMatch.u32s_st]; exact hcond
      have hMatchScc : HWaveMatchesBv hk hk.ctaThreads ptrs u32s st₀ { bv₀ with scc := true } :=
        ⟨hMatch.hbm_eq, hMatch.lds_eq, hMatch.wg_eq, hMatch.ptrs_eq, hMatch.u32s_eq,
         hMatch.lane_eq, hMatch.tregs_eq, hMatch.ptrs_st, hMatch.u32s_st⟩
      exact .ifScalar_true hBvCond (ih hsWf.1.2 hBound { bv₀ with scc := true } hMatchScc)
  | @condBranch_false _ condId t e st₀ stF hcond hE ih =>
      simp only [HStmt.wfRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      have hcid : condId < hk.u32Params.length := hsWf.1.1
      have hPhys : physCondSgpr hk.u32Params condId = 20 + condId := by simp [physCondSgpr, hcid]
      have hBvCond : bv₀.sgprs (physCondSgpr hk.u32Params condId) = 0#32 := by
        rw [hPhys, hMatch.u32s_eq condId hcid, ← hMatch.u32s_st]; exact hcond
      have hMatchScc : HWaveMatchesBv hk hk.ctaThreads ptrs u32s st₀ { bv₀ with scc := false } :=
        ⟨hMatch.hbm_eq, hMatch.lds_eq, hMatch.wg_eq, hMatch.ptrs_eq, hMatch.u32s_eq,
         hMatch.lane_eq, hMatch.tregs_eq, hMatch.ptrs_st, hMatch.u32s_st⟩
      exact .ifScalar_false hBvCond (ih hsWf.2 hBound { bv₀ with scc := false } hMatchScc)
  | loadTile dst tid elems tx st =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hdstAcc, hdst40⟩, hTid⟩, _⟩
      have hAddr := emitGlobalTileAddr_bvWP hk ptrs u32s hPtrLen hU32Len hElem4 hCtaPos
        tid hTid st bv₀ hMatch hBound
      refine .seq _ _ hAddr ?_
      intro bv1 ⟨hm1, hv2⟩
      have hRegEq : { physTileReg hk.arch dst with count := GWidth.b32.dwords } =
          GRegSpan.v (8 + 4 * dst.id) 1 := by
        simp [physTileReg, hdstAcc, Nat.mod_eq_of_lt hdst40, GRegSpan.v, GWidth.dwords]
      dsimp only [lowerHStmtRawAux]
      rw [hRegEq]
      apply BvGStmtWP.atomic bv1 rfl rfl
      refine
        { hbm_eq := by simp only [execBvInstr, bvWriteSpanDwords_vgpr1]; exact hm1.hbm_eq
          lds_eq := by simp only [execBvInstr, bvWriteSpanDwords_vgpr1]; exact hm1.lds_eq
          wg_eq := by
            simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
            exact hm1.wg_eq
          ptrs_eq := fun idx hidx => by
            simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
            exact hm1.ptrs_eq idx hidx
          u32s_eq := fun j hj => by
            simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
            exact hm1.u32s_eq j hj
          lane_eq := fun l => by
            simp only [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id), hm1.lane_eq l]
          tregs_eq := fun l r hr => by
            simp only [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
            by_cases heq : r = dst.id
            · subst heq
              have hBasePtr : bvAddr64 (bv1.sgprs (physPtrSaddr tid)) (bv1.sgprs (physPtrSaddr tid + 1)) =
                  st.ptrs tid := by rw [hm1.ptrs_eq tid hTid, ← hm1.ptrs_st]
              simp [bvSetLaneReg_same, hSetReg, hBasePtr, hv2 l, hm1.hbm_eq,
                hElemAddr64, GWidth.dwords]
            · have hbeq : (r == dst.id) = false := beq_false_of_ne heq
              simp only [hSetReg, hbeq, Bool.false_eq_true, ↓reduceIte]
              rw [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id), hm1.tregs_eq l r hr]
          ptrs_st := hm1.ptrs_st
          u32s_st := hm1.u32s_st }
  | storeTile src tid elems tx st =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hsrcAcc, hsrc40⟩, hTid⟩, _⟩
      have hAddr := emitGlobalTileAddr_bvWP hk ptrs u32s hPtrLen hU32Len hElem4 hCtaPos
        tid hTid st bv₀ hMatch hBound
      refine .seq _ _ hAddr ?_
      intro bv1 ⟨hm1, hv2⟩
      apply BvGStmtWP.atomic bv1 rfl rfl
      have hRegEq : { physTileReg hk.arch src with count := GWidth.b32.dwords } =
          GRegSpan.v (8 + 4 * src.id) 1 := by
        simp [physTileReg, hsrcAcc, Nat.mod_eq_of_lt hsrc40, GRegSpan.v, GWidth.dwords]
      refine
        { hbm_eq := by
            have hBasePtr : bvAddr64 (bv1.sgprs (physPtrSaddr tid)) (bv1.sgprs (physPtrSaddr tid + 1)) =
                st.ptrs tid := by rw [hm1.ptrs_eq tid hTid, ← hm1.ptrs_st]
            have hAddrs : (fun l : Fin hk.ctaThreads =>
                bvAddr64 (bv1.sgprs (physPtrSaddr tid)) (bv1.sgprs (physPtrSaddr tid + 1)) +
                  BitVec.ofNat 64 0 + (bv1.vgprs l 2).zeroExtend 64) =
                (fun l : Fin hk.ctaThreads => hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads 0 l.val) :=
              funext fun l => by simp [hBasePtr, hv2 l, hElemAddr64]
            have hVals : (fun l : Fin hk.ctaThreads =>
                bvReadSpanDword bv1 (GRegSpan.v (8 + 4 * src.id)) l 0) =
                (fun l : Fin hk.ctaThreads => st.tregs l src.id) :=
              funext fun l => by
                simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero]
                exact hm1.tregs_eq l src.id hsrc40
            simp only [execBvInstr, hRegEq, bvWriteLanesWidth_b32, hm1.hbm_eq, hAddrs, hVals]
          lds_eq := hm1.lds_eq
          wg_eq := hm1.wg_eq
          ptrs_eq := hm1.ptrs_eq
          u32s_eq := hm1.u32s_eq
          lane_eq := hm1.lane_eq
          tregs_eq := hm1.tregs_eq
          ptrs_st := hm1.ptrs_st
          u32s_st := hm1.u32s_st }
  | tileMap dst op srcs flops st =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hdstAcc, hdst40⟩, hArity⟩, hSrcsWf⟩
      apply BvGStmtWP.atomic bv₀ rfl rfl
      have hPhysDst : physVec1 dst = GRegSpan.v (8 + 4 * dst.id) 1 := by
        simp [physVec1, Nat.mod_eq_of_lt hdst40, GRegSpan.v]
      refine
        { hbm_eq := hMatch.hbm_eq
          lds_eq := hMatch.lds_eq
          wg_eq := by simp only [execBvInstr, hPhysDst, bvWriteSpanDwords_vgpr1]; exact hMatch.wg_eq
          ptrs_eq := fun idx hidx => by
            simp only [execBvInstr, hPhysDst, bvWriteSpanDwords_vgpr1]; exact hMatch.ptrs_eq idx hidx
          u32s_eq := fun j hj => by
            simp only [execBvInstr, hPhysDst, bvWriteSpanDwords_vgpr1]; exact hMatch.u32s_eq j hj
          lane_eq := fun l => by
            simp [execBvInstr, hPhysDst, bvWriteSpanDwords_vgpr1,
              bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id), hMatch.lane_eq l]
          tregs_eq := fun l r hr => by
            simp only [execBvInstr, hPhysDst, bvWriteSpanDwords_vgpr1]
            by_cases heq : r = dst.id
            · subst heq
              simp only [bvSetLaneReg_same, hSetReg, BEq.beq, beq_self_eq_true, ↓reduceIte]
              exact bvEval_tileMap_word bv₀ dst op srcs hArity hSrcsWf st.tregs hMatch.tregs_eq l
            · have hbeq : (r == dst.id) = false := beq_false_of_ne heq
              simp only [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
                hSetReg, hbeq, Bool.false_eq_true, ↓reduceIte, hMatch.tregs_eq l r hr]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
  | tileReduce dst src kind flops stages st =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨hdstAcc, hsrcAcc⟩, hdst40⟩, hsrc40⟩, hStgPos1⟩, hStgMatch⟩
      subst hStgMatch
      simpa [lowerHStmtRawAux, Nat.max_eq_right hStgPos1] using emitButterflyReduce_bvWP hk ptrs u32s hPtrLen hU32Len
        hStgPos1 hStgLtCta hStgEqCta dst src hdst40 hsrc40 kind flops st bv₀ hMatch
  | loadTileTail dst tid lenParamId blockSize padVal st =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨⟨hdstAcc, hdst40⟩, hdstDw1⟩, hTid⟩, hLen⟩, hBlk⟩, _⟩, hPad64⟩
      have hBlkCta : blockSize = hk.ctaThreads := by rw [hBlk, ← hStgEqCta]
      simpa [lowerHStmtRawAux] using lowerTileTailLoad_bvWP hk ptrs u32s hPtrLen hU32Len hElem4
        hCtaPos hPow2Cta hStgEqCta hStgLtCta hCta32k dst hdstAcc hdst40 hdstDw1 tid hTid lenParamId hLen
        blockSize hBlkCta padVal hPad64 st hBound bv₀ hMatch
  | storeTileTail src tid lenParamId blockSize st =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨⟨hsrcAcc, hsrc40⟩, hsrcDw1⟩, hTid⟩, hLen⟩, hBlk⟩, _⟩
      have hBlkCta : blockSize = hk.ctaThreads := by rw [hBlk, ← hStgEqCta]
      simpa [lowerHStmtRawAux] using lowerTileTailStore_bvWP hk ptrs u32s hPtrLen hU32Len hElem4
        hCtaPos hPow2Cta hStgEqCta hStgLtCta hCta32k src hsrcAcc hsrc40 hsrcDw1 tid hTid lenParamId hLen
        blockSize hBlkCta st hBound bv₀ hMatch

/-- **Automated End-to-End Compiler Refinement (`BvCfgExec`)**:
Given ONLY a high-level `HExec hk 0 hk.body initHst hstF` proof in `StrongIR`, automatically
proves that executing the compiled `BvCfgExec (compileKernel (lowerHKernel hk))` from AMDHSA
initial state reaches a final hardware state matching `hstF` (`hbm`, `lds`, `tregs`). -/
theorem lowerHKernel_refines_bvCfgExec (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    {hstF : HWaveState hk.ctaThreads}
    (hExec : HExec hk 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } hstF) :
    ∃ stF : BvWaveState hk.ctaThreads,
      BvCfgExec vk.compiled
        (abiInitBvWaveState hk.ctaThreads vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
      (∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → stF.vgprs l (8 + 4 * r) = hstF.tregs l r) := by
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, Nat.one_mul] at hwf'
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hwf'.2
  let initHst : HWaveState hk.ctaThreads :=
    { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
      tregs := fun _ _ => 0#32 }
  let initBv := abiInitBvWaveState hk.ctaThreads (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  have hAbiWP := abi_init_wave_prologue hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
  have hRawWP : BvGStmtWP (lowerHKernelRaw hk) initBv (HWaveMatchesBv hk hk.ctaThreads ptrs u32s hstF) := by
    unfold lowerHKernelRaw
    rw [hNoHo]
    exact .seq _ _ hAbiWP (fun bv1 hm1 =>
      lowerHStmtRawAux_refines_bvGStmtWP hk ptrs u32s hwf hwf'.1.2 hExec hBound bv1 hm1)
  have hSyncedWP : BvGStmtWP (insertAutoSync hk.arch (lowerHKernelRaw hk)) initBv
      (HWaveMatchesBv hk hk.ctaThreads ptrs u32s hstF) :=
    insertAutoSync_preserves_bvExec hk.arch hRawWP
  have hCfg := bvGStmtWP_implies_bvCfgExec (lowerHKernel hk) initBv hSyncedWP
  rcases hCfg with ⟨stF, hExecCfg, hmF⟩
  have hComp : vk.compiled = compileKernel (lowerHKernel hk) := by
    simp only [VerifiedKernel.compiled, hVk]
  have hAbiEq : vk.kernel.abi = buildAbiConfig hk := by
    simp [hVk, lowerHKernel]
  refine ⟨stF, ?_, hmF.hbm_eq, hmF.lds_eq, hmF.tregs_eq⟩
  simpa [hComp, hAbiEq] using hExecCfg

/-- Weakest-precondition entry point for `h_wp`: prove `HExecWP hk 0 hk.body initHst Q`
directly via symbolic forward stepping and automatically get `BvCfgExec` refinement. -/
theorem lowerHKernel_refines_bvCfgExec_wp (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    {Q : HWaveState hk.ctaThreads → Prop}
    (hExecWP : HExecWP hk 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q) :
    ∃ stF : BvWaveState hk.ctaThreads,
      BvCfgExec vk.compiled
        (abiInitBvWaveState hk.ctaThreads vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∃ hstF : HWaveState hk.ctaThreads,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ l : Fin hk.ctaThreads, ∀ r : Nat, r < 40 → stF.vgprs l (8 + 4 * r) = hstF.tregs l r) ∧
        Q hstF := by
  rcases hExecWP with ⟨hstF, hExec, hQ⟩
  obtain ⟨stF, hCfg, hHbm, hLds, hTregs⟩ :=
    lowerHKernel_refines_bvCfgExec hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hCfg, hstF, hHbm, hLds, hTregs, hQ⟩

-- ===========================================================================
-- 6. Multi-Wave Workgroup Correspondence & Schedule-Universal Refinement (`BvWgExec`)
-- ===========================================================================

/-- Multi-wave logical-to-hardware workgroup invariant across all `w : Fin NW`. -/
structure HWgMatchesBv (hk : HKernel) (NW W : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (hst : HWgState NW W) (bv : BvWorkgroupState NW W) : Prop where
  hbm_eq : bv.hbm = hst.hbm
  lds_eq : bv.lds = hst.lds
  wg_eq : ∀ w : Fin NW, (bv.waves w).sgprs 2 = BitVec.ofNat 32 hst.wgX
  ptrs_eq : ∀ w : Fin NW, ∀ idx, idx < hk.tensors.length →
    bvAddr64 ((bv.waves w).sgprs (physPtrSaddr idx)) ((bv.waves w).sgprs (physPtrSaddr idx + 1)) = ptrs idx
  u32s_eq : ∀ w : Fin NW, ∀ j, j < hk.u32Params.length → (bv.waves w).sgprs (20 + j) = u32s j
  lane_eq : ∀ w : Fin NW, ∀ l : Fin W, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * W + l.val)
  tregs_eq : ∀ w : Fin NW, ∀ l : Fin W, ∀ r : Nat, r < 40 →
    (bv.waves w).vgprs l (8 + 4 * r) = hst.tregs w l r
  ptrs_st : hst.ptrs = ptrs
  u32s_st : hst.u32s = u32s

private lemma abi_wg_fold_readOnly {NW W : Nat} (xs : List GStmt) (st₀ : BvWorkgroupState NW W)
    (hxs : ∀ x ∈ xs, ∃ op ins, x.atomicSbOp? = some op ∧ compileAtomicInstr? x = some ins ∧
      ∀ bv : BvWaveState W,
        (execBvInstr ins bv).hbm = bv.hbm ∧
        (execBvInstr ins bv).lds = bv.lds ∧
        (execBvInstr ins bv).kernarg = bv.kernarg)
    (acc : GStmt) (stA : BvWorkgroupState NW W) (hAcc : BvWgGStmtWP acc st₀ (fun s => s = stA)) :
    BvWgGStmtWP (xs.foldl GStmt.seq acc) st₀
      (fun s => s =
        { stA with
          waves := fun w => privOfWaveState
            (xs.foldl (fun c x => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) (waveView stA w)) }) := by
  induction xs generalizing acc stA with
  | nil =>
      refine .mono hAcc ?_
      intro s hs; subst hs; rfl
  | cons x rest ih =>
      have hxsRest : ∀ y ∈ rest, ∃ op ins, y.atomicSbOp? = some op ∧ compileAtomicInstr? y = some ins ∧
          ∀ bv : BvWaveState W,
            (execBvInstr ins bv).hbm = bv.hbm ∧
            (execBvInstr ins bv).lds = bv.lds ∧
            (execBvInstr ins bv).kernarg = bv.kernarg :=
        fun y hy => hxs y (by simp [hy])
      obtain ⟨op, ins, hop, hins, hro⟩ := hxs x (by simp)
      let nextSt : BvWorkgroupState NW W :=
        { stA with waves := fun w => privOfWaveState (execBvInstr ins (waveView stA w)) }
      have hStep : BvWgGStmtWP (GStmt.seq acc x) st₀ (fun s => s = nextSt) := by
        refine .seq (fun s => s = stA) _ hAcc ?_
        intro s hs; cases hs
        exact .readOnlyAtomic stA (fun w ws => ws = execBvInstr ins (waveView stA w)) hop hins
          (fun w => .atomic (waveView stA w) hop hins ⟨rfl, (hro _).1, (hro _).2.1⟩)
          (fun stepOut hOut _ _ => by
            dsimp only [nextSt]
            congr 1
            funext w
            rw [hOut w])
      have hView : ∀ w : Fin NW,
          waveView nextSt w = execBvInstr ((compileAtomicInstr? x).getD .sNop) (waveView stA w) := by
        intro w
        have hroW := hro (waveView stA w)
        dsimp only [nextSt, waveView, privOfWaveState]
        rw [hins]
        exact match execBvInstr ins (waveView stA w), hroW with
        | ⟨hbm', lds', ka', sg', vg', ag', scc'⟩, ⟨hh, hl, hk⟩ => by
            dsimp only at hh hl hk
            subst hh hl hk; rfl
      have hIh := ih hxsRest (GStmt.seq acc x) nextSt hStep
      refine .mono hIh ?_
      intro s hs; subst hs
      dsimp only [nextSt, List.foldl_cons]
      congr 1
      funext w
      rw [hView w]

private lemma abi_init_wg_prologue {NW W : Nat} (hk : HKernel)
    (hwf : hk.wfForRefinement NW W = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) :
    let initBv := abiInitBvWorkgroupState NW W (buildAbiConfig hk) hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
    let initHst : HWgState NW W :=
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 }
    BvWgGStmtWP (emitAbiLoadPrologue hk) initBv (HWgMatchesBv hk NW W ptrs u32s initHst) := by
  intro initBv initHst
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hPtrLen⟩, hU32Len⟩, hSmem⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hBodyWf⟩, hNoHoist⟩
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hNoHoist
  have hEnableX : (buildAbiConfig hk).enableWgIdX = true := rfl
  let ptrList := (List.range hk.tensors.length).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  let u32List := (List.range hk.u32Params.length).map
    (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPtrMap : (hk.tensors.zipIdx.map fun x => GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)) = ptrList :=
    zipIdx_map_range hk.tensors (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  have hU32Map : (hk.u32Params.zipIdx.map fun x =>
      GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * hk.tensors.length + 4 * x.2)) = u32List :=
    zipIdx_map_range hk.u32Params (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPrologueEq : emitAbiLoadPrologue hk =
      ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip).seq (GStmt.skip.seq (GStmt.skip.seq GStmt.skip)) := by
    simp only [emitAbiLoadPrologue, hPtrMap, hU32Map, hSmem, ↓reduceIte, hNoHo,
      Option.isSome_none, Bool.false_eq_true, Bool.or_false,
      collectPipelinedLoopInit_eq_skip_of_wfRef hk.u32Params (Nat.log2 (NW * W))
        hk.tensors.length hk.u32Params.length hk.body hBodyWf]
  rw [hPrologueEq]
  have hAllAtomic : ∀ x ∈ ptrList ++ u32List,
      ∃ op ins, x.atomicSbOp? = some op ∧ compileAtomicInstr? x = some ins ∧
      ∀ bv : BvWaveState W,
        (execBvInstr ins bv).hbm = bv.hbm ∧
        (execBvInstr ins bv).lds = bv.lds ∧
        (execBvInstr ins bv).kernarg = bv.kernarg := by
    intro x hx
    rcases List.mem_append.mp hx with hp | hu
    · simp only [ptrList, List.mem_map, List.mem_range] at hp
      rcases hp with ⟨i, _, rfl⟩
      exact ⟨_, _, rfl, rfl, fun bv => ⟨rfl, rfl, rfl⟩⟩
    · simp only [u32List, List.mem_map, List.mem_range] at hu
      rcases hu with ⟨j, _, rfl⟩
      exact ⟨_, _, rfl, rfl, fun bv => ⟨rfl, rfl, rfl⟩⟩
  have hFoldWp := abi_wg_fold_readOnly (ptrList ++ u32List) initBv hAllAtomic .skip initBv (.skip initBv rfl)
  refine .seq _ _ hFoldWp ?_
  intro st₁ hst₁
  refine .seq _ _ (.skip st₁ rfl) ?_
  intro st₂ hst₂
  refine .seq _ _ (.skip st₂ rfl) ?_
  intro st₃ hst₃
  subst hst₃ hst₂ hst₁
  apply BvWgGStmtWP.skip _
  have hWavePro : ∀ w : Fin NW,
      let w0 := waveView initBv w
      let wF := (ptrList ++ u32List).foldl
        (fun c x => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) w0
      wF.vgprs = w0.vgprs ∧ wF.sgprs 2 = BitVec.ofNat 32 wgX ∧
      (∀ idx < hk.tensors.length,
        bvAddr64 (wF.sgprs (physPtrSaddr idx)) (wF.sgprs (physPtrSaddr idx + 1)) = ptrs idx) ∧
      (∀ j < hk.u32Params.length, wF.sgprs (20 + j) = u32s j) := by
    intro w
    set w0 := waveView initBv w
    have hs0 : w0.sgprs 0 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hs1 : w0.sgprs 1 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hs2 : w0.sgprs 2 = BitVec.ofNat 32 wgX := by
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnableX]
    have hka0 : w0.kernarg = kernarg := rfl
    dsimp only
    rw [List.foldl_append]
    have hpRes := prologue_ptr_loop ptrs kernarg hk.tensors.length hPtrLen wgX hka.1 w0
      hka0 hs0 hs1 hs2 hk.tensors.length (le_refl _)
    set wP := ptrList.foldl
      (fun (c : BvWaveState W) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) w0
    have huRes := prologue_u32_loop (8 * hk.tensors.length) u32s kernarg hk.u32Params.length hU32Len
      hka.2 wP hpRes.2.2.1 hpRes.2.2.2.2.1 hpRes.2.2.2.2.2.1 hk.u32Params.length (le_refl _)
    refine ⟨by rw [huRes.2.2.2.1, hpRes.2.2.2.1],
      by rw [huRes.2.2.2.2.1 2 (by omega), hpRes.2.2.2.2.2.2.1],
      fun idx hidx => ?_,
      fun j hj => huRes.2.2.2.2.2 j hj⟩
    have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
    obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
    rw [huRes.2.2.2.2.1 _ (by omega), huRes.2.2.2.2.1 _ (by omega)]
    exact hpRes.2.2.2.2.2.2.2.2 idx hidx
  refine
    { hbm_eq := rfl
      lds_eq := rfl
      wg_eq := fun w => (hWavePro w).2.1
      ptrs_eq := fun w idx hidx => (hWavePro w).2.2.1 idx hidx
      u32s_eq := fun w j hj => (hWavePro w).2.2.2 j hj
      lane_eq := fun w l => by
        dsimp only [privOfWaveState]
        rw [(hWavePro w).1]
        simp [waveView, initBv, abiInitBvWorkgroupState]
      tregs_eq := fun w l r _ => by
        dsimp only [privOfWaveState]
        rw [(hWavePro w).1]
        have hne : (8 + 4 * r == 0) = false := beq_false_of_ne (by omega)
        simp [waveView, initBv, abiInitBvWorkgroupState, hne, initHst]
      ptrs_st := rfl
      u32s_st := rfl }

private lemma wg_atomic_ro {NW W : Nat} {s : GStmt} {op : SbOp} {ins : Cdna3Instr}
    (hop : s.atomicSbOp? = some op) (hins : compileAtomicInstr? s = some ins)
    (hro : ∀ bv : BvWaveState W, (execBvInstr ins bv).hbm = bv.hbm ∧ (execBvInstr ins bv).lds = bv.lds)
    (st : BvWorkgroupState NW W) :
    BvWgGStmtWP s st (fun st' =>
      st' = { st with waves := fun w => privOfWaveState (execBvInstr ins (waveView st w)) }) := by
  refine .readOnlyAtomic st (fun w ws => ws = execBvInstr ins (waveView st w)) hop hins
    (fun w => .atomic (waveView st w) hop hins ⟨rfl, (hro _).1, (hro _).2⟩) ?_
  intro stepOut hOut _ _
  congr 1; funext w; rw [hOut w]

private lemma waveView_ro_step {NW W : Nat} (st : BvWorkgroupState NW W) (ins : Cdna3Instr)
    (hro : ∀ bv : BvWaveState W,
      (execBvInstr ins bv).hbm = bv.hbm ∧ (execBvInstr ins bv).lds = bv.lds ∧ (execBvInstr ins bv).kernarg = bv.kernarg)
    (w : Fin NW) :
    waveView { st with waves := fun w' => privOfWaveState (execBvInstr ins (waveView st w')) } w =
      execBvInstr ins (waveView st w) := by
  have h := hro (waveView st w)
  dsimp only [waveView, privOfWaveState]
  exact match execBvInstr ins (waveView st w), h with
  | ⟨hbm', lds', ka', sg', vg', ag', scc'⟩, ⟨hh, hl, hk⟩ => by
      dsimp only at hh hl hk; subst hh hl hk; rfl

private lemma emitGlobalTileAddr_wgWP {NW W : Nat} (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hPtrLen : hk.tensors.length ≤ regMapPtrSlots) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hElem4 : hk.tensors.all (fun t => t.elemBytes == 4) = true)
    (hCtaPos : 0 < hk.ctaThreads)
    (hCtaEq : hk.ctaThreads = NW * W)
    (tid : Nat) (hTid : tid < hk.tensors.length)
    (hst : HWgState NW W) (bv : BvWorkgroupState NW W)
    (hMatch : HWgMatchesBv hk NW W ptrs u32s hst bv)
    (hBound : 4 * (hst.wgX * (NW * W) + NW * W) < 2 ^ 32) :
    BvWgGStmtWP (emitGlobalTileAddr hk.tensors hk.ctaThreads tid .b32 []) bv (fun bv' =>
      HWgMatchesBv hk NW W ptrs u32s hst bv' ∧
      (∀ w : Fin NW, ∀ l : Fin W, ((bv'.waves w).vgprs l 2).zeroExtend 64 =
        BitVec.ofNat 64 (4 * (hst.wgX * (NW * W) + (w.val * W + l.val))))) := by
  unfold emitGlobalTileAddr emitLoopOffsets
  have hsh : tensorByteShift hk.tensors tid .b32 = 2 := tensorByteShift_eq_two hElem4 hTid
  rw [hsh]
  have h2ne0 : ((2 : Nat) == 0) = false := by decide
  simp only [h2ne0, Bool.false_eq_true, ↓reduceIte]
  have hStepCta : BvWgGStmtWP (emitScalarMulConst 36 2 hk.ctaThreads) bv (fun st1 =>
      st1.hbm = bv.hbm ∧ st1.lds = bv.lds ∧ st1.kernarg = bv.kernarg ∧
      (∀ w : Fin NW, ∀ s, s < 36 → (st1.waves w).sgprs s = (bv.waves w).sgprs s) ∧
      (∀ w : Fin NW, (st1.waves w).vgprs = (bv.waves w).vgprs) ∧
      (∀ w : Fin NW, (st1.waves w).sgprs 36 = BitVec.ofNat 32 (hst.wgX * (NW * W)))) := by
    refine .mono (emitScalarMulConst_wgWP_any 36 2 hk.ctaThreads bv (by decide) (by decide)) ?_
    rintro st1 ⟨h1, h2, h3, h4⟩
    refine ⟨h1, h2, h3, fun w s hs => (h4 w).2.2 s (by omega) (by omega) (by omega),
      fun w => (h4 w).1, fun w => ?_⟩
    rw [(h4 w).2.1, hMatch.wg_eq w, hCtaEq, ← BitVec.ofNat_mul]
  refine .seq _ _ hStepCta ?_
  intro st1 ⟨h1_hbm, h1_lds, h1_ka, h1_s, h1_v, h1_s36⟩
  refine .seq _ _ (.skip st1 rfl) ?_
  intro st2 hst2; subst hst2
  refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) st1) ?_
  intro st3 hst3; subst hst3
  refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
  intro st4 hst4; subst hst4
  have hS3_4 : ∀ w : Fin NW, ∀ l : Fin W,
      ((waveView st1 w).sgprs 36 + (waveView st1 w).vgprs l 0) =
        BitVec.ofNat 32 (hst.wgX * (NW * W) + (w.val * W + l.val)) := by
    intro w l
    simp only [waveView_sgprs, waveView_vgprs, h1_s36 w, h1_v w, hMatch.lane_eq w l, bv32_add_ofNat]
  refine ⟨?_, ?_⟩
  · refine
      { hbm_eq := h1_hbm ▸ hMatch.hbm_eq
        lds_eq := h1_lds ▸ hMatch.lds_eq
        wg_eq := fun w => by
          simpa [execBvInstr] using (h1_s w 2 (by omega)).trans (hMatch.wg_eq w)
        ptrs_eq := fun w idx hidx => by
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
          have hsA := h1_s w (physPtrSaddr idx) (by omega)
          have hsB := h1_s w (physPtrSaddr idx + 1) (by omega)
          simpa [execBvInstr, hsA, hsB] using hMatch.ptrs_eq w idx hidx
        u32s_eq := fun w j hj => by
          have hsJ := h1_s w (20 + j) (by omega)
          simpa [execBvInstr, hsJ] using hMatch.u32s_eq w j hj
        lane_eq := fun w l => by
          simp [execBvInstr, bvWriteSpanDwords_vgpr1,
            bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 2),
            bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 4), h1_v w, hMatch.lane_eq w l]
        tregs_eq := fun w l r hr => by
          simp [execBvInstr, bvWriteSpanDwords_vgpr1,
            bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 2),
            bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 4), h1_v w, hMatch.tregs_eq w l r hr]
        ptrs_st := hMatch.ptrs_st
        u32s_st := hMatch.u32s_st }
  · intro w l
    have hwLt : w.val * W + l.val < NW * W := by
      calc w.val * W + l.val < w.val * W + W := by omega
        _ = (w.val + 1) * W := by simp [Nat.add_mul]
        _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
    have hlt : 4 * (hst.wgX * (NW * W) + (w.val * W + l.val)) < 2 ^ 32 := by omega
    have hv4_eq : ((execBvInstr (.vAluOp .add (GRegSpan.v 4 1)
        [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 0 1)]) (waveView st1 w)).vgprs l 4) =
        BitVec.ofNat 32 (hst.wgX * (NW * W) + (w.val * W + l.val)) := by
      simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, GRegSpan.v,
        Nat.add_zero, bvSetLaneReg_same, h1_s36 w, h1_v w, hMatch.lane_eq w l, bv32_add_ofNat]
    let st2 : BvWorkgroupState NW W :=
      ⟨st1.hbm, st1.lds, st1.kernarg, fun w => privOfWaveState
        (execBvInstr (.vAluOp .add (GRegSpan.v 4 1)
          [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 0 1)]) (waveView st1 w))⟩
    have hv2_eq :
        ((execBvInstr (.vAluOp .shl (GRegSpan.v 2 1) [.imm 2, .reg (GRegSpan.v 4 1)])
          (waveView st2 w)).vgprs l 2) =
        BitVec.ofNat 32 (hst.wgX * (NW * W) + (w.val * W + l.val)) <<< ((2#32).toNat % 32) := by
      have h2eq : (2#32).toNat &&& 31 = (2#32).toNat % 32 := by decide
      simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
      simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
        Nat.add_zero, bvSetLaneReg_same, h2eq]
      have hMid : (waveView st2 w).vgprs l 4 =
          BitVec.ofNat 32 (hst.wgX * (NW * W) + (w.val * W + l.val)) := by
        simpa [st2, waveView, privOfWaveState] using hv4_eq
      rw [hMid]
    have hv2_top :
        (({ st1 with waves := fun w => privOfWaveState (execBvInstr
            (.vAluOp .shl (GRegSpan.v 2 1) [.imm 2, .reg (GRegSpan.v 4 1)])
            (waveView st2 w)) }.waves w).vgprs l 2) =
        BitVec.ofNat 32 (hst.wgX * (NW * W) + (w.val * W + l.val)) <<< ((2#32).toNat % 32) := by
      simpa [privOfWaveState] using hv2_eq
    rw [hv2_top]
    exact bv32_shl2_toNat (hst.wgX * (NW * W) + (w.val * W + l.val)) hlt

omit [OpLean.Lang.HwFp] in
private lemma flat_idx_unique (NW W : Nat) (w₁ w₂ : Fin NW) (l₁ l₂ : Fin W)
    (heq : w₁.val * W + l₁.val = w₂.val * W + l₂.val) : w₁ = w₂ ∧ l₁ = l₂ := by
  have hw : w₁.val = w₂.val := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have : (w₁.val + 1) * W ≤ w₂.val * W := Nat.mul_le_mul_right W hlt
      have : w₁.val * W + l₁.val < (w₁.val + 1) * W := by simp [Nat.add_mul]
      omega
    · have : (w₂.val + 1) * W ≤ w₁.val * W := Nat.mul_le_mul_right W hgt
      have : w₂.val * W + l₂.val < (w₂.val + 1) * W := by simp [Nat.add_mul]
      omega
  have hl : l₁.val = l₂.val := by rw [hw] at heq; omega
  exact ⟨Fin.ext hw, Fin.ext hl⟩

private lemma emitButterflyReduce_wgWP {NW W : Nat} (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hPtrLen : hk.tensors.length ≤ regMapPtrSlots) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hU32Gt0 : 0 < W) (hCtaEq : hk.ctaThreads = NW * W)
    (hStgPos : 0 < Nat.log2 hk.ctaThreads)
    (hStgLt : Nat.log2 hk.ctaThreads < 16)
    (hPowEq : hk.ctaThreads = 2 ^ (Nat.log2 hk.ctaThreads))
    (dst src : TileReg) (hdst : dst.id < regMapVecSlots) (hsrc : src.id < regMapVecSlots)
    (kind : HReduceKind) (flopsPerLane : Nat)
    (hst : HWgState NW W) (bv : BvWorkgroupState NW W)
    (hMatch : HWgMatchesBv hk NW W ptrs u32s hst bv) :
    let stg := Nat.log2 hk.ctaThreads
    let initFn := fun idx =>
      if hW : 0 < W then
        if hw : idx / W < NW then hst.tregs ⟨idx / W, hw⟩ ⟨idx % W, Nat.mod_lt _ hW⟩ src.id
        else 0#32
      else 0#32
    let tree := butterflyTree kind initFn stg
    let hst' : HWgState NW W :=
      { hst with
        lds := fun a => if a % 4 == 0 && a / 4 < NW * W then tree (a / 4) else hst.lds a
        tregs := hSetWgReg hst.tregs dst.id (fun w l => tree (w.val * W + l.val)) }
    BvWgGStmtWP (emitButterflyReduce hk.ctaThreads dst src kind flopsPerLane stg) bv
      (HWgMatchesBv hk NW W ptrs u32s hst') := by
  intro stg initFn tree hst'
  have hStg32k : stg < 32768 := by show Nat.log2 hk.ctaThreads < 32768; omega
  have hStgMax : max 1 stg = stg := Nat.max_eq_right hStgPos
  have hPow2_32 : 2 ^ stg < 2 ^ 32 := Nat.pow_lt_pow_right (by omega : 1 < 2) (by omega : stg < 32)
  have hBoundCta : 4 * (NW * W) < 2 ^ 32 := by
    have : 2 ^ stg < 2 ^ 16 := Nat.pow_lt_pow_right (by omega : 1 < 2) hStgLt
    have h16 : (2 ^ 16 : Nat) = 65536 := by decide
    have h32 : (2 ^ 32 : Nat) = 4294967296 := by decide
    have hltNum : 2 ^ stg < 65536 := h16 ▸ this
    have hCtaLt : NW * W < 65536 := by rw [← hCtaEq, hPowEq]; exact hltNum
    rw [h32]; omega
  have hInitFlat : ∀ w : Fin NW, ∀ l : Fin W, initFn (w.val * W + l.val) = hst.tregs w l src.id := by
    intro w l
    have hdiv : (w.val * W + l.val) / W = w.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hU32Gt0, Nat.div_eq_of_lt l.isLt, Nat.zero_add]
    have hmod : (w.val * W + l.val) % W = l.val := by
      rw [Nat.mul_comm w.val W, Nat.mul_add_mod, Nat.mod_eq_of_lt l.isLt]
    simp only [initFn, hU32Gt0, ↓reduceDIte]
    have hwlt : (w.val * W + l.val) / W < NW := by rw [hdiv]; exact w.isLt
    simp only [hwlt, ↓reduceDIte]
    congr 1 <;> exact Fin.ext (by first | exact hdiv | exact hmod)
  unfold emitButterflyReduce
  rw [hStgMax]
  have hCopy : BvWgGStmtWP
      (if dst.id == src.id then GStmt.skip else .valu (physVec1 dst) .mov [physVec1 src] 0) bv
      (fun bv1 =>
        bv1.hbm = bv.hbm ∧ bv1.lds = bv.lds ∧ bv1.kernarg = bv.kernarg ∧
        (∀ w : Fin NW, ∀ sr, sr < 36 → (bv1.waves w).sgprs sr = (bv.waves w).sgprs sr) ∧
        (∀ w : Fin NW, ∀ l : Fin W, (bv1.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * W + l.val)) ∧
        (∀ w : Fin NW, ∀ l : Fin W, (bv1.waves w).vgprs l (8 + 4 * dst.id) = initFn (w.val * W + l.val)) ∧
        (∀ w : Fin NW, ∀ l : Fin W, ∀ r : Nat, r < 40 → r ≠ dst.id →
          (bv1.waves w).vgprs l (8 + 4 * r) = (bv.waves w).vgprs l (8 + 4 * r))) := by
    by_cases heq : dst.id == src.id
    · simp only [heq, ↓reduceIte]
      apply BvWgGStmtWP.skip
      have hid : dst.id = src.id := beq_iff_eq.mp heq
      refine ⟨rfl, rfl, rfl, fun _ _ _ => rfl, hMatch.lane_eq, ?_, fun _ _ _ _ _ => rfl⟩
      intro w l; rw [hid, hMatch.tregs_eq w l src.id hsrc, hInitFlat w l]
    · simp only [heq, Bool.false_eq_true, ↓reduceIte]
      refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) bv) ?_
      intro bv1 hbv1; subst hbv1
      refine ⟨rfl, rfl, rfl, fun w sr _ => rfl, ?_, ?_, ?_⟩
      · intro w l
        simp only [waveView, privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
          bvWriteSpanDwords_vgpr1]
        simp [GRegSpan.v, bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id),
          hMatch.lane_eq w l]
      · intro w l
        simp only [waveView, privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
          Nat.mod_eq_of_lt hsrc, bvWriteSpanDwords_vgpr1]
        simp [GRegSpan.v, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword,
          bvSetLaneReg_same, Nat.add_zero, hMatch.tregs_eq w l src.id hsrc, hInitFlat w l]
      · intro w l r _ hne
        simp only [waveView, privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
          bvWriteSpanDwords_vgpr1]
        simp [GRegSpan.v, bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id)]
  refine .seq _ _ hCopy ?_
  intro bv1 ⟨hbm1, hlds1, hka1, hs1, h0_1, hdst1, hoth1⟩
  refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) bv1) ?_
  intro bv2 hbv2; subst hbv2
  have hv1_nat : ∀ w : Fin NW, ∀ l : Fin W,
      ((bv1.waves w).vgprs l 0 <<< ((BitVec.ofNat 32 2).toNat &&& 31)).toNat = 4 * (w.val * W + l.val) := by
    intro w l
    have hwLt : w.val * W + l.val < NW * W := by
      calc w.val * W + l.val < w.val * W + W := by omega
        _ = (w.val + 1) * W := by simp [Nat.add_mul]
        _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
    have hlt4 : 4 * (w.val * W + l.val) < 2 ^ 32 := by omega
    have h2 : ((BitVec.ofNat 32 2).toNat &&& 31) = (2#32).toNat % 32 := by decide
    rw [h0_1 w l, h2, bv32_shl2_nat_toNat (w.val * W + l.val) hlt4]
  have hOneInit : BvWgGStmtWP
      (if kind.isFloat then
        .seq (.letScalar 79 (.movk 16256) 0 0)
        (.seq (.letScalar 79 (.shl 16) 79 0)
        (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 0 1)] 0)
              (.valuOp (GRegSpan.v 6 1) .add [.reg (GRegSpan.s 79 1), .reg (GRegSpan.v 6 1)] 0)))
      else .skip)
      { bv1 with
        waves := fun w => privOfWaveState
          (execBvInstr (.vAluOp .shl (GRegSpan.v 1 1) [.imm 2, .reg (GRegSpan.v 0 1)]) (waveView bv1 w)) }
      (fun bv3 =>
        bv3.hbm = bv.hbm ∧ bv3.lds = bv.lds ∧ bv3.kernarg = bv.kernarg ∧
        (∀ w : Fin NW, ∀ sr, sr < 36 → (bv3.waves w).sgprs sr = (bv.waves w).sgprs sr) ∧
        (∀ w : Fin NW, ∀ l : Fin W, (bv3.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * W + l.val)) ∧
        (∀ w : Fin NW, ∀ l : Fin W, ((bv3.waves w).vgprs l 1).toNat = 4 * (w.val * W + l.val)) ∧
        (∀ w : Fin NW, ∀ l : Fin W, (bv3.waves w).vgprs l (8 + 4 * dst.id) = initFn (w.val * W + l.val)) ∧
        (∀ w : Fin NW, ∀ l : Fin W, ∀ r : Nat, r < 40 → r ≠ dst.id →
          (bv3.waves w).vgprs l (8 + 4 * r) = (bv.waves w).vgprs l (8 + 4 * r)) ∧
        (kind.isFloat = true → ∀ w : Fin NW, ∀ l : Fin W, (bv3.waves w).vgprs l 6 = natToF32Bits 1)) := by
    by_cases hfl : kind.isFloat
    · simp only [hfl, ↓reduceIte]
      refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
      intro s1 hs1; subst hs1
      refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
      intro s2 hs2; subst hs2
      refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
      intro s3 hs3; subst hs3
      refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
      intro s4 hs4; subst hs4
      refine ⟨hbm1, hlds1, hka1, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro w sr hsr
        simp [waveView_ro_step, execBvInstr, bvSetIdx_of_ne _ _ (by omega : sr ≠ 79), hs1 w sr hsr]
      · intro w l; simp [waveView_ro_step, execBvInstr, h0_1 w l]
      · intro w l
        simp only [waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1]
        simp only [GRegSpan.v, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, bvSetLaneReg_same,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
          bvSetLaneReg_of_ne _ _ (by omega : 1 ≠ 6), Nat.add_zero, hv1_nat w l]
      · intro w l; simp [waveView_ro_step, execBvInstr,
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * dst.id ≠ 1),
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * dst.id ≠ 6), hdst1 w l]
      · intro w l r hr hne; simp [waveView_ro_step, execBvInstr,
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 1),
          bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 6), hoth1 w l r hr hne]
      · intro _ w l
        have h16and : (16 &&& 31 : Nat) = 16 := by decide
        simp only [waveView_ro_step, execBvInstr, GRegSpan.s, GRegSpan.v, bvWriteSpanDwords_vgpr1,
          bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, bvSetLaneReg_same,
          bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 6),
          bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 1), bvSetIdx_same, h16and, waveView, privOfWaveState]
        exact f32_xor_self_add ((bv1.waves w).vgprs l 0)
    · have hflF : kind.isFloat = false := Bool.eq_false_iff.mpr hfl
      by_cases hfm : (kind == .fmax) = true
      all_goals
        simp only [hflF, hfm, Bool.false_eq_true, ↓reduceIte]
        apply BvWgGStmtWP.skip
        refine ⟨hbm1, hlds1, hka1, fun w sr hsr => by simp [execBvInstr, hs1 w sr hsr],
          fun w l => by simp [waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1,
            bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 1), h0_1 w l],
          fun w l => by
            simp only [waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1]
            simp only [GRegSpan.v, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, bvSetLaneReg_same,
              List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
              Nat.add_zero, hv1_nat w l],
          fun w l => by simp [waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1,
            bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * dst.id ≠ 1), hdst1 w l],
          fun w l r hr hne => by simp [waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1,
            bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 1), hoth1 w l r hr hne],
          fun hc => by simp [hflF] at hc⟩
  refine .seq _ _ hOneInit ?_
  intro bv3 ⟨hbm3, hlds3, hka3, hs3, h0_3, h1_3, hdst3, hoth3, h6_3⟩
  let ownedLds : Fin NW → Nat → Prop := fun w a => ∃ l : Fin W, a = 4 * (w.val * W + l.val)
  let initLdsOut : Fin NW → Nat → BitVec 32 := fun _ a => initFn (a / 4)
  have hDisjLds : ∀ w₁ w₂ a, w₁ ≠ w₂ → ownedLds w₁ a → ¬ ownedLds w₂ a := by
    intro w₁ w₂ a hne ⟨l₁, ha1⟩ ⟨l₂, ha2⟩
    have := flat_idx_unique NW W w₁ w₂ l₁ l₂ (by omega)
    exact hne this.1
  have hInitLdsWrite : BvWgGStmtWP (.ldsWrite 1 (physVec1 dst) 0 .b32 (.linear hk.ctaThreads) 0) bv3
      (fun bv4 =>
        bv4.hbm = bv.hbm ∧ bv4.kernarg = bv.kernarg ∧
        bv4.waves = bv3.waves ∧
        (∀ a : Nat, bv4.lds a = if a % 4 == 0 && a / 4 < NW * W
            then butterflyTree kind initFn 0 (a / 4) else bv.lds a)) := by
    refine .ldsWriteAtomic bv3 ownedLds bv3.waves initLdsOut rfl rfl hDisjLds ?_ ?_
    · intro w ldsCur _
      apply BvGStmtWP.atomic _ rfl rfl
      refine ⟨rfl, ?_, rfl, ?_⟩
      · intro a ha
        simp only [execBvInstr, bvWriteLanesNatWidth_b32, Nat.add_zero]
        rw [bvWriteLanesNat_outside]
        intro l heq
        apply ha
        refine ⟨l, ?_⟩
        simp only [waveView_vgprs, h1_3 w l] at heq
        exact heq.symm
      · intro a ⟨l, ha⟩
        have hInj : ∀ l₁ l₂ : Fin W, ((bv3.waves w).vgprs l₁ 1).toNat =
            ((bv3.waves w).vgprs l₂ 1).toNat → l₁ = l₂ := by
          intro l₁ l₂ hl
          rw [h1_3 w l₁, h1_3 w l₂] at hl
          exact Fin.ext (by omega)
        have ha_eq : ((bv3.waves w).vgprs l 1).toNat = a := by rw [h1_3 w l, ha]
        simp only [execBvInstr, bvWriteLanesNatWidth_b32, bvReadSpanDword, physVec1, GRegSpan.v,
          Nat.mod_eq_of_lt hdst, Nat.add_zero, waveView_vgprs]
        rw [← ha_eq, bvWriteLanesNat_eq_of_inj _ _ _ hInj l, ha_eq]
        simp [initLdsOut, hdst3 w l, ha]
    · intro outLds hIn hOut
      refine ⟨hbm3, hka3, rfl, ?_⟩
      intro a
      by_cases ha : a % 4 == 0 && a / 4 < NW * W
      · simp only [ha, ↓reduceIte, butterflyTree]
        have ha4 : a % 4 = 0 := by simpa using (Bool.and_eq_true _ _ |>.mp ha).1
        have halt : a / 4 < NW * W := by simpa using (Bool.and_eq_true _ _ |>.mp ha).2
        let w₀ : Fin NW := ⟨(a / 4) / W, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact halt)⟩
        let l₀ : Fin W := ⟨(a / 4) % W, Nat.mod_lt _ hU32Gt0⟩
        have hOwn : ownedLds w₀ a := ⟨l₀, by
          dsimp only [w₀, l₀]
          have hdiv := Nat.div_add_mod (a / 4) W
          rw [Nat.mul_comm] at hdiv
          omega⟩
        simpa [initLdsOut] using hIn w₀ a hOwn
      · simp only [ha, Bool.false_eq_true, ↓reduceIte]
        rw [hOut a]
        · exact congrFun hlds3 a
        · intro w ⟨l, hEq⟩
          have hwLt : w.val * W + l.val < NW * W := by
            calc w.val * W + l.val < w.val * W + W := by omega
              _ = (w.val + 1) * W := by simp [Nat.add_mul]
              _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
          have hdiv4 : a / 4 = w.val * W + l.val := by omega
          have hmod4 : a % 4 = 0 := by omega
          have hcontra : (a % 4 == 0 && a / 4 < NW * W) = true := by
            apply Bool.and_eq_true_iff.mpr
            exact ⟨beq_iff_eq.mpr hmod4, decide_eq_true (by rw [hdiv4]; exact hwLt)⟩
          simp [hcontra] at ha
  refine .seq _ _ hInitLdsWrite ?_
  intro bv4 ⟨hbm4, hka4, hw4, hlds4⟩
  refine .seq _ _ (.barrier bv4 rfl) ?_
  intro bv5 hbv5; subst hbv5
  refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) bv4) ?_
  intro bv6 hbv6; subst hbv6
  refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
  intro bv7 hbv7; subst hbv7
  refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
  intro bv8 hbv8; subst hbv8
  let Inv : Nat → BvWorkgroupState NW W → Prop := fun k s =>
    s.hbm = bv.hbm ∧ s.kernarg = bv.kernarg ∧
    (∀ w : Fin NW, ∀ sr, sr < 36 → (s.waves w).sgprs sr = (bv.waves w).sgprs sr) ∧
    (∀ w : Fin NW, (s.waves w).sgprs 76 = BitVec.ofNat 32 k) ∧
    (∀ w : Fin NW, (s.waves w).sgprs 77 = BitVec.ofNat 32 stg) ∧
    (∀ w : Fin NW, (s.waves w).sgprs 78 = BitVec.ofNat 32 (2 ^ k)) ∧
    (∀ w : Fin NW, ∀ l : Fin W, (s.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * W + l.val)) ∧
    (∀ w : Fin NW, ∀ l : Fin W, ((s.waves w).vgprs l 1).toNat = 4 * (w.val * W + l.val)) ∧
    (kind.isFloat = true → ∀ w : Fin NW, ∀ l : Fin W, (s.waves w).vgprs l 6 = natToF32Bits 1) ∧
    (∀ w : Fin NW, ∀ l : Fin W, (s.waves w).vgprs l (8 + 4 * dst.id) =
      butterflyTree kind initFn k (w.val * W + l.val)) ∧
    (∀ w : Fin NW, ∀ l : Fin W, ∀ r : Nat, r < 40 → r ≠ dst.id →
      (s.waves w).vgprs l (8 + 4 * r) = (bv.waves w).vgprs l (8 + 4 * r)) ∧
    (∀ a : Nat, s.lds a = if a % 4 == 0 && a / 4 < NW * W
        then butterflyTree kind initFn k (a / 4) else bv.lds a)
  have hStepCond : ∀ k < stg, ∀ s, Inv k s →
      ∀ w : Fin NW, (s.waves w).sgprs 76 < (s.waves w).sgprs 77 := by
    intro k hkLt s ⟨_, _, _, hs76, hs77, _⟩ w
    rw [hs76 w, hs77 w, BitVec.lt_def]
    have hk32 : k < 2 ^ 32 := by omega
    have hs32 : stg < 2 ^ 32 := by omega
    have h32 : (2 ^ 32 : Nat) = 4294967296 := by decide
    have hk4 : k < 4294967296 := h32 ▸ hk32
    have hs4 : stg < 4294967296 := h32 ▸ hs32
    simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk4, Nat.mod_eq_of_lt hs4, hkLt]
  have hStep : ∀ k < stg, ∀ s, Inv k s →
      BvWgGStmtWP
        (.seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 2, .reg (GRegSpan.v 3 1)] 0)
        (.seq (.ldsRead (GRegSpan.v 5 1) 3 0 .b32 (.linear hk.ctaThreads) 0)
        (.seq (if kind.isFloat then
                .valuOp (physVec1 dst) .fma [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
              else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
                .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane)
        (.seq .barrier
        (.seq (.ldsWrite 1 (physVec1 dst) 0 .b32 (.linear hk.ctaThreads) 0)
        (.seq .barrier
              (.letScalar 78 (.shl 1) 78 0))))))))
        (setAllWavesScc s true)
        (fun s' => Inv (k + 1) (bumpAllWavesIter s' 76)) := by
    intro k hkLt s ⟨ihbm, ika, ihs, hs76, hs77, hs78, ih0, ih1, ih6, ihdst, ihoth, ihlds⟩
    have h2k_lt : 2 ^ k < 2 ^ stg := Nat.pow_lt_pow_right (by omega : 1 < 2) hkLt
    refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) (setAllWavesScc s true)) ?_
    intro t1 ht1; subst ht1
    refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
    intro t2 ht2; subst ht2
    refine .seq _ _ (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) _) ?_
    intro t3 ht3; subst ht3
    let t1w : BvWorkgroupState NW W :=
      ⟨s.hbm, s.lds, s.kernarg, fun w => privOfWaveState (execBvInstr
        (.vAluOp .xor (GRegSpan.v 3 1) [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)])
        (waveView (setAllWavesScc s true) w))⟩
    let t2w : BvWorkgroupState NW W :=
      ⟨s.hbm, s.lds, s.kernarg, fun w => privOfWaveState (execBvInstr
        (.vAluOp .shl (GRegSpan.v 3 1) [.imm 2, .reg (GRegSpan.v 3 1)])
        (waveView t1w w))⟩
    let t3w : BvWorkgroupState NW W :=
      ⟨s.hbm, s.lds, s.kernarg, fun w => privOfWaveState (execBvInstr
        (.dsRead .b32 (GRegSpan.v 5 1) 3 0)
        (waveView t2w w))⟩
    have hComb : BvWgGStmtWP
        (if kind.isFloat then
          .valuOp (physVec1 dst) .fma [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
        else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
          .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane)
        t3w
        (fun t4 =>
          t4.hbm = bv.hbm ∧ t4.lds = s.lds ∧ t4.kernarg = bv.kernarg ∧
          (∀ w : Fin NW, ∀ sr, sr < 36 → (t4.waves w).sgprs sr = (bv.waves w).sgprs sr) ∧
          (∀ w : Fin NW, (t4.waves w).sgprs 76 = BitVec.ofNat 32 k) ∧
          (∀ w : Fin NW, (t4.waves w).sgprs 77 = BitVec.ofNat 32 stg) ∧
          (∀ w : Fin NW, (t4.waves w).sgprs 78 = BitVec.ofNat 32 (2 ^ k)) ∧
          (∀ w : Fin NW, ∀ l : Fin W, (t4.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * W + l.val)) ∧
          (∀ w : Fin NW, ∀ l : Fin W, ((t4.waves w).vgprs l 1).toNat = 4 * (w.val * W + l.val)) ∧
          (kind.isFloat = true → ∀ w : Fin NW, ∀ l : Fin W, (t4.waves w).vgprs l 6 = natToF32Bits 1) ∧
          (∀ w : Fin NW, ∀ l : Fin W, (t4.waves w).vgprs l (8 + 4 * dst.id) =
            butterflyTree kind initFn (k + 1) (w.val * W + l.val)) ∧
          (∀ w : Fin NW, ∀ l : Fin W, ∀ r : Nat, r < 40 → r ≠ dst.id →
            (t4.waves w).vgprs l (8 + 4 * r) = (bv.waves w).vgprs l (8 + 4 * r))) := by
      have hPartner : ∀ w : Fin NW, ∀ l : Fin W,
          (waveView t3w w).vgprs l 5 =
            butterflyTree kind initFn k ((w.val * W + l.val) ^^^ 2 ^ k) := by
        intro w l
        have hNwPow : NW * W = 2 ^ stg := hCtaEq.symm.trans hPowEq
        have hwLt : w.val * W + l.val < 2 ^ stg := by
          have : w.val * W + l.val < NW * W := by
            calc w.val * W + l.val < w.val * W + W := by omega
              _ = (w.val + 1) * W := by simp [Nat.add_mul]
              _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
          omega
        have hxorLt : (w.val * W + l.val) ^^^ 2 ^ k < 2 ^ stg := Nat.xor_lt_two_pow hwLt h2k_lt
        have h4xor : 4 * ((w.val * W + l.val) ^^^ 2 ^ k) < 2 ^ 32 := by omega
        have hv3_eq : (waveView t1w w).vgprs l 3 =
            BitVec.ofNat 32 ((w.val * W + l.val) ^^^ 2 ^ k) := by
          simp only [t1w, waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1]
          simp [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, GRegSpan.v,
            setAllWavesScc, Nat.add_zero, hs78 w, ih0 w l,
            bv32_xor_comm_lt k (w.val * W + l.val) stg h2k_lt hwLt hPow2_32]
        have hv3_nat : ((waveView t2w w).vgprs l 3).toNat =
            4 * ((w.val * W + l.val) ^^^ 2 ^ k) := by
          simp only [t2w, waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
            List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
            Nat.add_zero, bvSetLaneReg_same]
          have h2 : ((BitVec.ofNat 32 2).toNat &&& 31) = (2#32).toNat % 32 := by decide
          have hEq1 : (t1w.waves w).vgprs l 3 = BitVec.ofNat 32 ((w.val * W + l.val) ^^^ 2 ^ k) := hv3_eq
          rw [hEq1, h2, bv32_shl2_nat_toNat ((w.val * W + l.val) ^^^ 2 ^ k) h4xor]
        have ht3_v5 : (waveView t3w w).vgprs l 5 = s.lds (4 * ((w.val * W + l.val) ^^^ 2 ^ k)) := by
          simp only [t3w, waveView, privOfWaveState, execBvInstr, GWidth.dwords,
            bvWriteSpanDwords_vgpr1, bvSetLaneReg_same, Nat.add_zero, Nat.mul_zero]
          have hEq2 : ((t2w.waves w).vgprs l 3).toNat = 4 * ((w.val * W + l.val) ^^^ 2 ^ k) := hv3_nat
          rw [hEq2]
        rw [ht3_v5, ihlds (4 * ((w.val * W + l.val) ^^^ 2 ^ k))]
        have hdiv4 : (4 * ((w.val * W + l.val) ^^^ 2 ^ k)) / 4 = (w.val * W + l.val) ^^^ 2 ^ k := by omega
        have haCond : ((4 * ((w.val * W + l.val) ^^^ 2 ^ k)) % 4 == 0 &&
            (4 * ((w.val * W + l.val) ^^^ 2 ^ k)) / 4 < NW * W) = true := by
          apply Bool.and_eq_true_iff.mpr
          refine ⟨beq_iff_eq.mpr (by omega), decide_eq_true (by omega)⟩
        rw [haCond]
        simp only [↓reduceIte, hdiv4]
      have ht3w_sgpr : ∀ w : Fin NW, ∀ sr : Nat, (t3w.waves w).sgprs sr = (s.waves w).sgprs sr := by
        intro w sr; rfl
      have ht3w_keep : ∀ w : Fin NW, ∀ l : Fin W, ∀ r : Nat, r ≠ 5 → r ≠ 3 →
          (waveView t3w w).vgprs l r = (s.waves w).vgprs l r := by
        intro w l r hr5 hr3
        have h3 : (waveView t3w w).vgprs l r = (waveView t2w w).vgprs l r := by
          simp only [t3w, waveView, privOfWaveState, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
          exact bvSetLaneReg_of_ne _ _ hr5 l
        have h2 : (waveView t2w w).vgprs l r = (waveView t1w w).vgprs l r := by
          simp only [t2w, waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1]
          exact bvSetLaneReg_of_ne _ _ hr3 l
        have h1 : (waveView t1w w).vgprs l r = (s.waves w).vgprs l r := by
          simp only [t1w, waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1, setAllWavesScc]
          exact bvSetLaneReg_of_ne _ _ hr3 l
        exact h3.trans (h2.trans h1)
      by_cases hfl : kind.isFloat
      · simp only [hfl, ↓reduceIte]
        refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) t3w) ?_
        intro t4 ht4; subst ht4
        refine ⟨ihbm, rfl, ika, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro w sr hsr
          simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
            bvWriteSpanDwords_vgpr1, ht3w_sgpr w sr] using ihs w sr hsr
        · intro w
          simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
            bvWriteSpanDwords_vgpr1, ht3w_sgpr w 76] using hs76 w
        · intro w
          simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
            bvWriteSpanDwords_vgpr1, ht3w_sgpr w 77] using hs77 w
        · intro w
          simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
            bvWriteSpanDwords_vgpr1, ht3w_sgpr w 78] using hs78 w
        · intro w l
          simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id),
            ht3w_keep w l 0 (by omega) (by omega), ih0 w l]
        · intro w l
          simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 1 ≠ 8 + 4 * dst.id),
            ht3w_keep w l 1 (by omega) (by omega), ih1 w l]
        · intro _ w l
          simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 6 ≠ 8 + 4 * dst.id),
            ht3w_keep w l 6 (by omega) (by omega), ih6 hfl w l]
        · intro w l
          simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
            List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
            Nat.add_zero, bvSetLaneReg_same]
          have h5 := hPartner w l
          have h6 : (waveView t3w w).vgprs l 6 = natToF32Bits 1 := by
            rw [ht3w_keep w l 6 (by omega) (by omega), ih6 hfl w l]
          have hd : (waveView t3w w).vgprs l (8 + 4 * dst.id) =
              butterflyTree kind initFn k (w.val * W + l.val) := by
            rw [ht3w_keep w l (8 + 4 * dst.id) (by omega) (by omega), ihdst w l]
          rw [h5, h6, hd]
          simp [butterflyTree, butterflyStepVal, hfl]
        · intro w l r hr hne
          simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
          rw [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
            ht3w_keep w l (8 + 4 * r) (by omega) (by omega), ihoth w l r hr hne]
      · have hflF : kind.isFloat = false := Bool.eq_false_iff.mpr hfl
        by_cases hfm : (kind == .fmax) = true
        all_goals
          simp only [hflF, hfm, Bool.false_eq_true, ↓reduceIte]
          refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) t3w) ?_
          intro t4 ht4; subst ht4
          refine ⟨ihbm, rfl, ika, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro w sr hsr
            simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
              bvWriteSpanDwords_vgpr1, ht3w_sgpr w sr] using ihs w sr hsr
          · intro w
            simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
              bvWriteSpanDwords_vgpr1, ht3w_sgpr w 76] using hs76 w
          · intro w
            simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
              bvWriteSpanDwords_vgpr1, ht3w_sgpr w 77] using hs77 w
          · intro w
            simpa [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst,
              bvWriteSpanDwords_vgpr1, ht3w_sgpr w 78] using hs78 w
          · intro w l
            simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id),
              ht3w_keep w l 0 (by omega) (by omega), ih0 w l]
          · intro w l
            simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 1 ≠ 8 + 4 * dst.id),
              ht3w_keep w l 1 (by omega) (by omega), ih1 w l]
          · intro hc; simp [hflF] at hc
          · intro w l
            simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            simp only [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
              List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
              Nat.add_zero, bvSetLaneReg_same]
            have h5 := hPartner w l
            have hd : (waveView t3w w).vgprs l (8 + 4 * dst.id) =
                butterflyTree kind initFn k (w.val * W + l.val) := by
              rw [ht3w_keep w l (8 + 4 * dst.id) (by omega) (by omega), ihdst w l]
            rw [h5, hd]
            simp [butterflyTree, butterflyStepVal, hflF, hfm]
          · intro w l r hr hne
            simp only [privOfWaveState, execBvInstr, physVec1, Nat.mod_eq_of_lt hdst, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id),
              ht3w_keep w l (8 + 4 * r) (by omega) (by omega), ihoth w l r hr hne]
    refine .seq _ _ hComb ?_
    intro t4 ⟨t4hbm, t4lds, t4ka, t4s, t4_76, t4_77, t4_78, t4_0, t4_1, t4_6, t4dst, t4oth⟩
    refine .seq _ _ (.barrier t4 rfl) ?_
    intro t5 ht5; subst ht5
    let stepLdsOut : Fin NW → Nat → BitVec 32 := fun _ a => butterflyTree kind initFn (k + 1) (a / 4)
    have hLoopLdsWrite : BvWgGStmtWP (.ldsWrite 1 (physVec1 dst) 0 .b32 (.linear hk.ctaThreads) 0) t4
        (fun t6 => t6.hbm = bv.hbm ∧ t6.kernarg = bv.kernarg ∧ t6.waves = t4.waves ∧
          ∀ a : Nat, t6.lds a = if a % 4 == 0 && a / 4 < NW * W
            then butterflyTree kind initFn (k + 1) (a / 4) else bv.lds a) := by
      refine .ldsWriteAtomic t4 ownedLds t4.waves stepLdsOut rfl rfl hDisjLds ?_ ?_
      · intro w ldsCur _
        apply BvGStmtWP.atomic _ rfl rfl
        refine ⟨rfl, ?_, rfl, ?_⟩
        · intro a ha
          simp only [execBvInstr, bvWriteLanesNatWidth_b32, Nat.add_zero]
          rw [bvWriteLanesNat_outside]
          intro l heq; apply ha; refine ⟨l, ?_⟩; dsimp only [waveView] at heq; rw [← heq, t4_1 w l]
        · intro a ⟨l, ha⟩
          have hInj : ∀ l₁ l₂ : Fin W, ((waveView t4 w).vgprs l₁ 1).toNat =
              ((waveView t4 w).vgprs l₂ 1).toNat → l₁ = l₂ := by
            intro l₁ l₂ hl; dsimp only [waveView] at hl; rw [t4_1 w l₁, t4_1 w l₂] at hl; exact Fin.ext (by omega)
          have ha_eq : ((waveView t4 w).vgprs l 1).toNat = a := by dsimp only [waveView]; rw [t4_1 w l, ha]
          simp only [execBvInstr, bvWriteLanesNatWidth_b32, bvReadSpanDword, physVec1, GRegSpan.v,
            Nat.mod_eq_of_lt hdst, Nat.add_zero]
          rw [← ha_eq, bvWriteLanesNat_eq_of_inj _ _ _ hInj l, ha_eq]
          simp [stepLdsOut, waveView, t4dst w l, ha]
      · intro outLds hIn hOut
        refine ⟨t4hbm, t4ka, rfl, ?_⟩
        intro a
        by_cases ha : a % 4 == 0 && a / 4 < NW * W
        · simp only [ha, ↓reduceIte]
          have hamod : a % 4 = 0 := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp ha).1
          have halt : a / 4 < NW * W := by simpa using (Bool.and_eq_true _ _ |>.mp ha).2
          let w₀ : Fin NW := ⟨(a / 4) / W, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact halt)⟩
          let l₀ : Fin W := ⟨(a / 4) % W, Nat.mod_lt _ hU32Gt0⟩
          have hOwn : ownedLds w₀ a := ⟨l₀, by
            dsimp only [w₀, l₀]
            have hwm := Nat.div_add_mod (a / 4) W
            rw [Nat.mul_comm] at hwm
            omega⟩
          simpa [stepLdsOut] using hIn w₀ a hOwn
        · simp only [ha, Bool.false_eq_true, ↓reduceIte]
          rw [hOut a]
          · rw [t4lds, ihlds a]; simp [ha]
          · intro w ⟨l, hEq⟩
            have hwLt : w.val * W + l.val < NW * W := by
              calc w.val * W + l.val < w.val * W + W := by omega
                _ = (w.val + 1) * W := by simp [Nat.add_mul]
                _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
            have hcontra : (a % 4 == 0 && a / 4 < NW * W) = true := by
              apply Bool.and_eq_true_iff.mpr; constructor <;> simp [hEq] <;> omega
            simp [hcontra] at ha
    refine .seq _ _ hLoopLdsWrite ?_
    intro t6 ⟨t6hbm, t6ka, t6w, t6lds⟩
    refine .seq _ _ (.barrier t6 rfl) ?_
    intro t7 ht7; subst ht7
    refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) t6) ?_
    intro t8 ht8; subst ht8
    refine ⟨t6hbm, t6ka, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, t6lds⟩
    · intro w sr hsr; simp [bumpAllWavesIter, waveView, execBvInstr,
        bvSetIdx_of_ne _ _ (by omega : sr ≠ 76), bvSetIdx_of_ne _ _ (by omega : sr ≠ 78), t6w, t4s w sr hsr]
    · intro w; simp [bumpAllWavesIter, waveView, execBvInstr, t6w, t4_76 w, bv32_add_ofNat]
    · intro w; simp [bumpAllWavesIter, waveView, execBvInstr, t6w, t4_77 w]
    · intro w
      simp only [bumpAllWavesIter, waveView, privOfWaveState, execBvInstr,
        bvSetIdx_of_ne _ _ (by omega : 78 ≠ 76), bvSetIdx_same, t6w, t4_78 w]
      have h1 : (1 &&& 31 : Nat) = 1 := by decide
      rw [h1, bv32_ofNat_shl, Nat.pow_one, ← Nat.pow_succ]
    · intro w l; simp [bumpAllWavesIter, execBvInstr, t6w, t4_0 w l]
    · intro w l; simp [bumpAllWavesIter, execBvInstr, t6w, t4_1 w l]
    · intro hfl w l; simp [bumpAllWavesIter, execBvInstr, t6w, t4_6 hfl w l]
    · intro w l; simp [bumpAllWavesIter, execBvInstr, t6w, t4dst w l]
    · intro w l r hr hne; simp [bumpAllWavesIter, execBvInstr, t6w, t4oth w l r hr hne]
  refine BvWgGStmtWP.forRange Inv stg ?_ hStepCond hStep ?_
  · refine ⟨hbm4, hka4, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hlds4⟩
    · intro w sr hsr
      simp [waveView_ro_step, execBvInstr, bvSetIdx_of_ne _ _ (by omega : sr ≠ 77),
        bvSetIdx_of_ne _ _ (by omega : sr ≠ 76), bvSetIdx_of_ne _ _ (by omega : sr ≠ 78), hw4, hs3 w sr hsr]
    · intro w; simp [waveView_ro_step, execBvInstr, bv_signExtend_ofNat16_lt _ hStg32k]
    · intro w; simp [waveView_ro_step, execBvInstr, bv_signExtend_ofNat16_lt _ hStg32k]
    · intro w; simp [waveView_ro_step, execBvInstr, bv_signExtend_ofNat16_lt _ hStg32k]
    · intro w l; simp [waveView_ro_step, execBvInstr, hw4, h0_3 w l]
    · intro w l; simp [waveView_ro_step, execBvInstr, hw4, h1_3 w l]
    · intro hfl w l; simp [waveView_ro_step, execBvInstr, hw4, h6_3 hfl w l]
    · intro w l; simp [waveView_ro_step, execBvInstr, hw4, butterflyTree, hdst3 w l]
    · intro w l r hr hne; simp [waveView_ro_step, execBvInstr, hw4, hoth3 w l r hr hne]
  intro sF ⟨fhbm, fka, fs, fs76, fs77, _, flane, _, _, fdst, foth, flds⟩
  refine ⟨fun w => by rw [fs76 w, fs77 w]; simp [BitVec.lt_def], ?_⟩
  refine
    { hbm_eq := fhbm.trans hMatch.hbm_eq
      lds_eq := funext fun a => by simpa [hst', hMatch.lds_eq] using flds a
      wg_eq := fun w => by simpa [setAllWavesScc, fs w 2 (by omega)] using hMatch.wg_eq w
      ptrs_eq := fun w idx hidx => by
        have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
        obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 hi8
        simp only [setAllWavesScc, fs w (physPtrSaddr idx) (by omega), fs w (physPtrSaddr idx + 1) (by omega)]
        exact hMatch.ptrs_eq w idx hidx
      u32s_eq := fun w j hj => by simp [setAllWavesScc, fs w (20 + j) (by omega), hMatch.u32s_eq w j hj]
      lane_eq := fun w l => by simpa [setAllWavesScc] using flane w l
      tregs_eq := fun w l r hr => by
        simp only [setAllWavesScc]
        by_cases heq : r = dst.id
        · subst heq
          simp [hst', fdst w l, hSetWgReg, tree]
        · have hbeq : (r == dst.id) = false := beq_false_of_ne heq
          simp [hst', foth w l r hr heq, hMatch.tregs_eq w l r hr, hSetWgReg, hbeq]
      ptrs_st := hMatch.ptrs_st
      u32s_st := hMatch.u32s_st }

lemma lowerHStmtRawAux_refines_bvWgGStmtWP {NW W : Nat} (hk : HKernel)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hwf : hk.wfForRefinement NW W = true)
    {s : HStmt} {hst₀ : HWgState NW W} {Q : HWgState NW W → Prop}
    (hsWf : s.wfRef (Nat.log2 (NW * W)) hk.tensors.length hk.u32Params.length = true)
    (hBound : 4 * (hst₀.wgX * (NW * W) + NW * W) < 2 ^ 32)
    (hExec : HWgExec hk NW W 0 s hst₀ Q)
    (bv₀ : BvWorkgroupState NW W)
    (hMatch : HWgMatchesBv hk NW W ptrs u32s hst₀ bv₀) :
    BvWgGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] s)
      bv₀ (fun bvF => ∃ hstF, HWgMatchesBv hk NW W ptrs u32s hstF bvF ∧ hstF.wgX = hst₀.wgX ∧ Q hstF) := by
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hWpos, hNWpos⟩, hPtrLen⟩, hU32Len⟩, _⟩, hCtaEq⟩, hPow2⟩, hStgEq⟩, hElem4⟩, hStgLt⟩, _⟩, _⟩, _⟩
  have hCtaPos : 0 < hk.ctaThreads := by rw [hCtaEq]; exact Nat.mul_pos hNWpos hWpos
  have hStgEqCta : hk.ctaThreads = 2 ^ (Nat.log2 hk.ctaThreads) := by rw [hCtaEq]; exact hStgEq
  have hStgLtCta : Nat.log2 hk.ctaThreads < 16 := by rw [hCtaEq]; omega
  have hPow2Cta : isPow2Bool hk.ctaThreads = true := by rw [hCtaEq]; exact hPow2
  induction hExec generalizing bv₀ with
  | skip st hq =>
      exact .skip bv₀ ⟨st, hMatch, rfl, hq⟩
  | syncThreads st hq =>
      exact .barrier bv₀ ⟨st, hMatch, rfl, hq⟩
  | mono _ hPQ ih =>
      refine .mono (ih hsWf hBound bv₀ hMatch) ?_
      intro bvF ⟨hstF, hmF, hwgF, hpF⟩
      exact ⟨hstF, hmF, hwgF, hPQ hstF hpF⟩
  | seq P Q' h1 h2 ih1 ih2 =>
      rename_i s₁ s₂ st₀
      simp only [HStmt.wfRef, Bool.and_eq_true] at hsWf
      refine .seq _ _ (ih1 hsWf.1 hBound bv₀ hMatch) ?_
      intro bvMid ⟨hstMid, hmMid, hwgMid, hpMid⟩
      have hMidBound : 4 * (hstMid.wgX * (NW * W) + NW * W) < 2 ^ 32 := by
        rw [hwgMid]; exact hBound
      refine .mono (ih2 hstMid hpMid hsWf.2 hMidBound bvMid hmMid) ?_
      intro bvF ⟨hstF, hmF, hwgF, hqF⟩
      exact ⟨hstF, hmF, hwgF.trans hwgMid, hqF⟩
  | parGrid _ ih =>
      exact .ctaGrid (ih hsWf hBound bv₀ hMatch)
  | @condBranch_true _ condId _ _ st₀ _ hcond _ ih =>
      simp only [HStmt.wfRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      have hcid : condId < hk.u32Params.length := hsWf.1.1
      have hPhys : physCondSgpr hk.u32Params condId = 20 + condId := by simp [physCondSgpr, hcid]
      have hBvCond : ∀ w : Fin NW, (bv₀.waves w).sgprs (physCondSgpr hk.u32Params condId) ≠ 0#32 := by
        intro w; rw [hPhys, hMatch.u32s_eq w condId hcid, ← hMatch.u32s_st]; exact hcond
      have hMatchScc : HWgMatchesBv hk NW W ptrs u32s st₀ (setAllWavesScc bv₀ true) :=
        ⟨hMatch.hbm_eq, hMatch.lds_eq, hMatch.wg_eq, hMatch.ptrs_eq, hMatch.u32s_eq,
         hMatch.lane_eq, hMatch.tregs_eq, hMatch.ptrs_st, hMatch.u32s_st⟩
      exact .ifScalar_true hBvCond (ih hsWf.1.2 hBound (setAllWavesScc bv₀ true) hMatchScc)
  | @condBranch_false _ condId _ _ st₀ _ hcond _ ih =>
      simp only [HStmt.wfRef, Bool.and_eq_true, decide_eq_true_eq] at hsWf
      have hcid : condId < hk.u32Params.length := hsWf.1.1
      have hPhys : physCondSgpr hk.u32Params condId = 20 + condId := by simp [physCondSgpr, hcid]
      have hBvCond : ∀ w : Fin NW, (bv₀.waves w).sgprs (physCondSgpr hk.u32Params condId) = 0#32 := by
        intro w; rw [hPhys, hMatch.u32s_eq w condId hcid, ← hMatch.u32s_st]; exact hcond
      have hMatchScc : HWgMatchesBv hk NW W ptrs u32s st₀ (setAllWavesScc bv₀ false) :=
        ⟨hMatch.hbm_eq, hMatch.lds_eq, hMatch.wg_eq, hMatch.ptrs_eq, hMatch.u32s_eq,
         hMatch.lane_eq, hMatch.tregs_eq, hMatch.ptrs_st, hMatch.u32s_st⟩
      exact .ifScalar_false hBvCond (ih hsWf.2 hBound (setAllWavesScc bv₀ false) hMatchScc)
  | loadTile dst tid elems tx st hQ =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hdstAcc, hdst40⟩, hTid⟩, _⟩
      have hAddr := emitGlobalTileAddr_wgWP hk ptrs u32s hPtrLen hU32Len hElem4 hCtaPos
        hCtaEq tid hTid st bv₀ hMatch hBound
      refine .seq _ _ hAddr ?_
      intro bv1 ⟨hm1, hv2⟩
      have hRegEq : { physTileReg hk.arch dst with count := GWidth.b32.dwords } =
          GRegSpan.v (8 + 4 * dst.id) 1 := by
        simp [physTileReg, hdstAcc, Nat.mod_eq_of_lt hdst40, GRegSpan.v, GWidth.dwords]
      dsimp only [lowerHStmtRawAux]
      rw [hRegEq]
      refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) bv1) ?_
      intro bv2 hbv2; subst hbv2
      let hstF : HWgState NW W :=
        { st with
          tregs := hSetWgReg st.tregs dst.id (fun w l =>
            st.hbm (hElemAddr64 (st.ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val))) }
      refine ⟨hstF, ?_, rfl, hQ⟩
      refine
        { hbm_eq := hm1.hbm_eq
          lds_eq := hm1.lds_eq
          wg_eq := fun w => by
            simp [waveView, privOfWaveState, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hstF, hm1.wg_eq w]
          ptrs_eq := fun w idx hidx => by
            simp [waveView, privOfWaveState, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hm1.ptrs_eq w idx hidx]
          u32s_eq := fun w j hj => by
            simp [waveView, privOfWaveState, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, hm1.u32s_eq w j hj]
          lane_eq := fun w l => by
            simp only [waveView, privOfWaveState, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id), hm1.lane_eq w l]
          tregs_eq := fun w l r hr => by
            simp only [waveView, privOfWaveState, execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1]
            by_cases heq : r = dst.id
            · subst heq
              have hBasePtr : bvAddr64 ((bv1.waves w).sgprs (physPtrSaddr tid))
                  ((bv1.waves w).sgprs (physPtrSaddr tid + 1)) = st.ptrs tid := by
                rw [hm1.ptrs_eq w tid hTid, ← hm1.ptrs_st]
              simp [bvSetLaneReg_same, hstF, hSetWgReg, hBasePtr, hv2 w l, hm1.hbm_eq,
                hElemAddr64, GWidth.dwords]
            · have hbeq : (r == dst.id) = false := beq_false_of_ne heq
              simp only [hstF, hSetWgReg, hbeq, Bool.false_eq_true, ↓reduceIte]
              rw [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id), hm1.tregs_eq w l r hr]
          ptrs_st := hm1.ptrs_st
          u32s_st := hm1.u32s_st }
  | storeTile src tid elems tx st hQ =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hsrcAcc, hsrc40⟩, hTid⟩, _⟩
      have hAddr := emitGlobalTileAddr_wgWP hk ptrs u32s hPtrLen hU32Len hElem4 hCtaPos
        hCtaEq tid hTid st bv₀ hMatch hBound
      refine .seq _ _ hAddr ?_
      intro bv1 ⟨hm1, hv2⟩
      have hRegEq : { physTileReg hk.arch src with count := GWidth.b32.dwords } =
          GRegSpan.v (8 + 4 * src.id) 1 := by
        simp [physTileReg, hsrcAcc, Nat.mod_eq_of_lt hsrc40, GRegSpan.v, GWidth.dwords]
      let ownedHbm : Fin NW → BitVec 64 → Prop := fun w a =>
        ∃ l : Fin W, a = hElemAddr64 (ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val)
      let flatIdx (a : BitVec 64) : Nat := (a - ptrs tid).toNat / 4 - st.wgX * (NW * W)
      let hbmOut (w : Fin NW) (a : BitVec 64) : BitVec 32 :=
        if h : flatIdx a - w.val * W < W then st.tregs w ⟨flatIdx a - w.val * W, h⟩ src.id else 0#32
      have hDisjHbm : ∀ w₁ w₂ a, w₁ ≠ w₂ → ownedHbm w₁ a → ¬ ownedHbm w₂ a := by
        intro w₁ w₂ a hne ⟨l₁, ha1⟩ ⟨l₂, ha2⟩
        have hw1Lt : w₁.val * W + l₁.val < NW * W := by
          calc w₁.val * W + l₁.val < w₁.val * W + W := by omega
            _ = (w₁.val + 1) * W := by simp [Nat.add_mul]
            _ ≤ NW * W := Nat.mul_le_mul_right W w₁.isLt
        have hw2Lt : w₂.val * W + l₂.val < NW * W := by
          calc w₂.val * W + l₂.val < w₂.val * W + W := by omega
            _ = (w₂.val + 1) * W := by simp [Nat.add_mul]
            _ ≤ NW * W := Nat.mul_le_mul_right W w₂.isLt
        have hEqFlat := bv32_eq_of_add64 (ptrs tid) hw1Lt hw2Lt hBound
          (by simpa [hElemAddr64] using ha1.symm.trans ha2)
        exact hne (flat_idx_unique NW W w₁ w₂ l₁ l₂ hEqFlat).1
      refine .hbmWriteAtomic bv1 ownedHbm bv1.waves hbmOut rfl rfl hDisjHbm ?_ ?_
      · intro w hbmCur _
        apply BvGStmtWP.atomic _ rfl rfl
        have hBasePtr : bvAddr64 ((bv1.waves w).sgprs (physPtrSaddr tid))
            ((bv1.waves w).sgprs (physPtrSaddr tid + 1)) = ptrs tid := by
          exact hm1.ptrs_eq w tid hTid
        have hAddrLane : ∀ l : Fin W,
            bvAddr64 ((bv1.waves w).sgprs (physPtrSaddr tid))
              ((bv1.waves w).sgprs (physPtrSaddr tid + 1)) + 0#64 + ((bv1.waves w).vgprs l 2).zeroExtend 64 =
            hElemAddr64 (ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val) := by
          intro l; rw [hBasePtr, BitVec.add_zero, hv2 w l]; rfl
        have hInjL : ∀ l₁ l₂ : Fin W,
            hElemAddr64 (ptrs tid) st.wgX (NW * W) 0 (w.val * W + l₁.val) =
            hElemAddr64 (ptrs tid) st.wgX (NW * W) 0 (w.val * W + l₂.val) → l₁ = l₂ := by
          intro l₁ l₂ heq
          have hw1Lt : w.val * W + l₁.val < NW * W := by
            calc w.val * W + l₁.val < w.val * W + W := by omega
              _ = (w.val + 1) * W := by simp [Nat.add_mul]
              _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
          have hw2Lt : w.val * W + l₂.val < NW * W := by
            calc w.val * W + l₂.val < w.val * W + W := by omega
              _ = (w.val + 1) * W := by simp [Nat.add_mul]
              _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
          exact (flat_idx_unique NW W w w l₁ l₂ (bv32_eq_of_add64 (ptrs tid) hw1Lt hw2Lt hBound
            (by simpa [hElemAddr64] using heq))).2
        refine ⟨rfl, ?_, rfl, ?_⟩
        · intro a ha
          simp only [execBvInstr, hRegEq, bvWriteLanesWidth_b32]
          rw [bvWriteLanes_outside]
          intro l heq; apply ha; refine ⟨l, ?_⟩
          simp only [waveView_sgprs, waveView_vgprs] at heq
          rw [← heq, hAddrLane l]
        · intro a ⟨l, ha⟩
          simp only [execBvInstr, hRegEq, bvWriteLanesWidth_b32, waveView_sgprs, waveView_vgprs]
          have hLaneEq : bvAddr64 ((bv1.waves w).sgprs (physPtrSaddr tid))
              ((bv1.waves w).sgprs (physPtrSaddr tid + 1)) + BitVec.ofNat 64 0 +
              ((bv1.waves w).vgprs l 2).zeroExtend 64 = a := by
            simpa [ha] using hAddrLane l
          have hInjBv : ∀ l₁ l₂ : Fin W,
              bvAddr64 ((bv1.waves w).sgprs (physPtrSaddr tid))
                ((bv1.waves w).sgprs (physPtrSaddr tid + 1)) + BitVec.ofNat 64 0 +
                ((bv1.waves w).vgprs l₁ 2).zeroExtend 64 =
              bvAddr64 ((bv1.waves w).sgprs (physPtrSaddr tid))
                ((bv1.waves w).sgprs (physPtrSaddr tid + 1)) + BitVec.ofNat 64 0 +
                ((bv1.waves w).vgprs l₂ 2).zeroExtend 64 → l₁ = l₂ := by
            intro l₁ l₂ h12
            exact hInjL l₁ l₂ (by rw [← hAddrLane l₁, ← hAddrLane l₂]; exact h12)
          rw [← hLaneEq]
          rw [bvWriteLanes_eq_of_inj _ _ _ hInjBv l]
          simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero, hm1.tregs_eq w l src.id hsrc40]
          have hFlat : flatIdx (hElemAddr64 (ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val)) =
              w.val * W + l.val := by
            have hwLt : w.val * W + l.val < NW * W := by
              calc w.val * W + l.val < w.val * W + W := by omega
                _ = (w.val + 1) * W := by simp [Nat.add_mul]
                _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
            have hlt64 : 4 * (st.wgX * (NW * W) + (w.val * W + l.val)) < 2 ^ 64 :=
              lt_trans (by omega : 4 * (st.wgX * (NW * W) + (w.val * W + l.val)) < 2 ^ 32)
                (by decide : 2 ^ 32 < 2 ^ 64)
            simp [flatIdx, hElemAddr64, Nat.mod_eq_of_lt hlt64]
            omega
          simp only [hLaneEq, ha, hbmOut, hFlat, Nat.add_sub_cancel_left, l.isLt, ↓reduceDIte]
      · intro outHbm hIn hOut
        have hOutAt : ∀ w : Fin NW, ∀ l : Fin W,
            outHbm (hElemAddr64 (st.ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val)) = st.tregs w l src.id := by
          intro w l
          have hInW := hIn w (hElemAddr64 (ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val)) ⟨l, rfl⟩
          have hwLt : w.val * W + l.val < NW * W := by
            calc w.val * W + l.val < w.val * W + W := by omega
              _ = (w.val + 1) * W := by simp [Nat.add_mul]
              _ ≤ NW * W := Nat.mul_le_mul_right W w.isLt
          have hlt64 : 4 * (st.wgX * (NW * W) + (w.val * W + l.val)) < 2 ^ 64 :=
            lt_trans (by omega : 4 * (st.wgX * (NW * W) + (w.val * W + l.val)) < 2 ^ 32)
              (by decide : 2 ^ 32 < 2 ^ 64)
          have hFlat : flatIdx (hElemAddr64 (ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val)) =
              w.val * W + l.val := by
            simp [flatIdx, hElemAddr64]; omega
          simp only [hbmOut, hFlat, Nat.add_sub_cancel_left, l.isLt, ↓reduceDIte] at hInW
          simpa [hm1.ptrs_st] using hInW
        have hOutOutside : ∀ a : BitVec 64,
            (∀ (w : Fin NW) (l : Fin W), a ≠ hElemAddr64 (st.ptrs tid) st.wgX (NW * W) 0 (w.val * W + l.val)) →
            outHbm a = st.hbm a := by
          intro a ha
          rw [← hm1.hbm_eq]
          apply hOut a
          intro w ⟨l, hEq⟩
          exact ha w l (hm1.ptrs_st ▸ hEq)
        refine ⟨{ st with hbm := outHbm }, ?_, rfl, hQ outHbm hOutAt hOutOutside⟩
        refine
          { hbm_eq := rfl
            lds_eq := hm1.lds_eq
            wg_eq := hm1.wg_eq
            ptrs_eq := hm1.ptrs_eq
            u32s_eq := hm1.u32s_eq
            lane_eq := hm1.lane_eq
            tregs_eq := hm1.tregs_eq
            ptrs_st := hm1.ptrs_st
            u32s_st := hm1.u32s_st }
  | tileMap dst op srcs flops st hQ =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hdstAcc, hdst40⟩, hArity⟩, hSrcsWf⟩
      have hPhysDst : physVec1 dst = GRegSpan.v (8 + 4 * dst.id) 1 := by
        simp [physVec1, Nat.mod_eq_of_lt hdst40, GRegSpan.v]
      dsimp only [lowerHStmtRawAux]
      rw [hPhysDst]
      refine .mono (wg_atomic_ro rfl rfl (fun _ => ⟨rfl, rfl⟩) bv₀) ?_
      intro bv1 hbv1; subst hbv1
      let r0 := srcs[0]?.getD dst
      let r1 := srcs[1]?.getD r0
      let r2 := srcs[2]?.getD r1
      let hstF : HWgState NW W :=
        { st with
          tregs := hSetWgReg st.tregs dst.id (fun w l =>
            evalHMapWord op (st.tregs w l r0.id) (st.tregs w l r1.id) (st.tregs w l r2.id)) }
      refine ⟨hstF, ?_, rfl, hQ⟩
      refine
        { hbm_eq := hMatch.hbm_eq
          lds_eq := hMatch.lds_eq
          wg_eq := fun w => by simp [waveView, privOfWaveState, execBvInstr, hstF, hMatch.wg_eq w]
          ptrs_eq := fun w idx hidx => by simp [waveView, privOfWaveState, execBvInstr, hstF, hMatch.ptrs_eq w idx hidx]
          u32s_eq := fun w j hj => by simp [waveView, privOfWaveState, execBvInstr, hstF, hMatch.u32s_eq w j hj]
          lane_eq := fun w l => by
            simp only [waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1]
            rw [bvSetLaneReg_of_ne _ _ (by omega : 0 ≠ 8 + 4 * dst.id), hMatch.lane_eq w l]
          tregs_eq := fun w l r hr => by
            simp only [waveView, privOfWaveState, execBvInstr, bvWriteSpanDwords_vgpr1]
            by_cases heq : r = dst.id
            · subst heq
              simp only [bvSetLaneReg_same, hstF, hSetWgReg, BEq.beq, beq_self_eq_true, ↓reduceIte]
              exact bvEval_tileMap_word (waveView bv₀ w) dst op srcs hArity hSrcsWf
                (st.tregs w) (hMatch.tregs_eq w) l
            · have hbeq : (r == dst.id) = false := beq_false_of_ne heq
              simp only [hstF, hSetWgReg, hbeq, Bool.false_eq_true, ↓reduceIte]
              rw [bvSetLaneReg_of_ne _ _ (by omega : 8 + 4 * r ≠ 8 + 4 * dst.id), hMatch.tregs_eq w l r hr]
          ptrs_st := hMatch.ptrs_st
          u32s_st := hMatch.u32s_st }
  | tileReduce dst src kind flops stages st hQ =>
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨hdstAcc, hsrcAcc⟩, hdst40⟩, hsrc40⟩, hStgPos1⟩, hStgMatch⟩
      subst hStgMatch
      let stg := Nat.log2 (NW * W)
      let initFn := fun idx =>
        if hW : 0 < W then
          if hw : idx / W < NW then st.tregs ⟨idx / W, hw⟩ ⟨idx % W, Nat.mod_lt _ hW⟩ src.id
          else 0#32
        else 0#32
      let tree := butterflyTree kind initFn stg
      let hstF : HWgState NW W :=
        { st with
          lds := fun a => if a % 4 == 0 && a / 4 < NW * W then tree (a / 4) else st.lds a
          tregs := hSetWgReg st.tregs dst.id (fun w l => tree (w.val * W + l.val)) }
      have hRed := emitButterflyReduce_wgWP hk ptrs u32s hPtrLen hU32Len hWpos hCtaEq
        (by rw [hCtaEq]; exact hStgPos1) hStgLtCta hStgEqCta dst src hdst40 hsrc40 kind flops st bv₀ hMatch
      refine .mono (by simpa [lowerHStmtRawAux, hCtaEq] using hRed) ?_
      intro bvF hmF
      refine ⟨hstF, ?_, rfl, ?_⟩
      · simpa [hstF, tree, stg, initFn, hCtaEq] using hmF
      · simpa [hstF, tree, stg, initFn, Nat.max_eq_right hStgPos1] using hQ

/-- **`StrongIR` → `BvWgGStmtWP (lowerHKernel hk).body` bridge**:
Given a high-level `HWgExec hk NW W 0 hk.body initHst Q` proof, produces the structured
`BvWgGStmtWP (lowerHKernel hk).body` derivation directly (before collapsing to `BvWgExec`). -/
theorem lowerHKernel_wg_bvWgGStmtWP {NW W : Nat} (hk : HKernel)
    (hwf : hk.wfForRefinement NW W = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * W) + NW * W) < 2 ^ 32)
    {Q : HWgState NW W → Prop}
    (hExec : HWgExec hk NW W 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q) :
    BvWgGStmtWP (lowerHKernel hk).body
      (abiInitBvWorkgroupState NW W (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgState NW W, HWgMatchesBv hk NW W ptrs u32s hstF bvF ∧ Q hstF) := by
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true] at hwf'
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hwf'.2
  let initBv := abiInitBvWorkgroupState NW W (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  have hAbiWP := abi_init_wg_prologue hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
  have hRawWP : BvWgGStmtWP (lowerHKernelRaw hk) initBv
      (fun bvF => ∃ hstF, HWgMatchesBv hk NW W ptrs u32s hstF bvF ∧ hstF.wgX = wgX ∧ Q hstF) := by
    unfold lowerHKernelRaw
    rw [hNoHo]
    exact .seq _ _ hAbiWP (fun bv1 hm1 =>
      lowerHStmtRawAux_refines_bvWgGStmtWP hk ptrs u32s hwf hwf'.1.2 hBound hExec bv1 hm1)
  exact .mono (insertAutoSync_preserves_bvWgExec hk.arch hRawWP)
    (fun _ ⟨hstF, hmF, _, hqF⟩ => ⟨hstF, hmF, hqF⟩)

/-- **Automated Schedule-Universal Multi-Wave Compiler Refinement (`BvWgExec`)**:
Given ONLY a high-level `HWgExec hk NW W 0 hk.body initHst Q` proof in `StrongIR`, automatically
proves that compiled ELF64 machine execution (`BvWgExec (compileKernel (lowerHKernel hk))`) satisfies
`Q` across ALL `NW!` workgroup interleavings and wave schedules! -/
theorem lowerHKernel_refines_bvWgExec {NW W : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForRefinement NW W = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * W) + NW * W) < 2 ^ 32)
    {Q : HWgState NW W → Prop}
    (hExec : HWgExec hk NW W 0 hk.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q) :
    ∃ stF : BvWorkgroupState NW W,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState NW W vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∃ hstF : HWgState NW W, HWgMatchesBv hk NW W ptrs u32s hstF stF ∧ Q hstF := by
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true] at hwf'
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hwf'.2
  let initHst : HWgState NW W :=
    { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
      tregs := fun _ _ _ => 0#32 }
  let initBv := abiInitBvWorkgroupState NW W (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  have hAbiWP := abi_init_wg_prologue hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
  have hRawWP : BvWgGStmtWP (lowerHKernelRaw hk) initBv
      (fun bvF => ∃ hstF, HWgMatchesBv hk NW W ptrs u32s hstF bvF ∧ hstF.wgX = initHst.wgX ∧ Q hstF) := by
    unfold lowerHKernelRaw
    rw [hNoHo]
    exact .seq _ _ hAbiWP (fun bv1 hm1 =>
      lowerHStmtRawAux_refines_bvWgGStmtWP hk ptrs u32s hwf hwf'.1.2 hBound hExec bv1 hm1)
  have hSyncedWP : BvWgGStmtWP (insertAutoSync hk.arch (lowerHKernelRaw hk)) initBv
      (fun bvF => ∃ hstF, HWgMatchesBv hk NW W ptrs u32s hstF bvF ∧ hstF.wgX = initHst.wgX ∧ Q hstF) :=
    insertAutoSync_preserves_bvWgExec hk.arch hRawWP
  have hWg := bvWgGStmtWP_implies_bvWgExec (lowerHKernel hk) initBv hSyncedWP
  rcases hWg with ⟨stF, hExecWg, hstF, hmF, _, hqF⟩
  have hComp : vk.compiled = compileKernel (lowerHKernel hk) := by
    simp only [VerifiedKernel.compiled, hVk]
  have hAbiEq : vk.kernel.abi = buildAbiConfig hk := by
    simp [hVk, lowerHKernel]
  refine ⟨stF, ?_, hstF, hmF, hqF⟩
  simpa [hComp, hAbiEq] using hExecWg

end OpLean.High
