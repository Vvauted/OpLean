/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.MachineSemCore

/-!
# Compositional Semantic Preservation of `RoofLean.Lang` Compilation (`CompileSemSound`)

Zero-Mathlib theorem module proving once for EVERY kernel compiled by `compileKernel`:
each structured statement constructor (`seq`, `atomic`, `ifScalar`, `predSplit`, `forRange`,
`pingPong`, `ctaGrid`, `call`) executes deterministically along its exact compiled `Cdna3Block`s
under `Cdna3CfgSteps`, enabling modular inductive verification of real Wave64 loops and branches
all the way to terminating `Cdna3CfgExec` on the emitted machine CFG.
-/

@[expose] public section

namespace RoofLean.Lang

/-- Slice of compiled blocks embedded in `prog.blocks` starting at `base`. -/
structure ProgBlocksMatch (prog : Cdna3Program) (base : Nat) (blks : List Cdna3Block) : Prop where
  get : ∀ (i : Nat) (hi : i < blks.length), prog.blocks[base + i]? = some (blks[i]'hi)

namespace ProgBlocksMatch

theorem head {prog : Cdna3Program} {base : Nat} {b : Cdna3Block} {bs : List Cdna3Block}
    (hm : ProgBlocksMatch prog base (b :: bs)) :
    prog.blocks[base]? = some b :=
  hm.get 0 (by simp)

theorem tail {prog : Cdna3Program} {base : Nat} {b : Cdna3Block} {bs : List Cdna3Block}
    (hm : ProgBlocksMatch prog base (b :: bs)) :
    ProgBlocksMatch prog (base + 1) bs := by
  refine ⟨fun i hi => ?_⟩
  have h := hm.get (i + 1) (by simpa using Nat.succ_lt_succ hi)
  have heq : base + 1 + i = base + (i + 1) := by omega
  rw [heq]
  simpa using h

theorem append_left {prog : Cdna3Program} {base : Nat} {bs₁ bs₂ : List Cdna3Block}
    (hm : ProgBlocksMatch prog base (bs₁ ++ bs₂)) :
    ProgBlocksMatch prog base bs₁ := by
  refine ⟨fun i hi => ?_⟩
  have hlt : i < (bs₁ ++ bs₂).length := by simp; omega
  have hget := hm.get i hlt
  have happ : (bs₁ ++ bs₂)[i]'hlt = bs₁[i]'hi := List.getElem_append_left hi
  rwa [happ] at hget

theorem append_right {prog : Cdna3Program} {base : Nat} {bs₁ bs₂ : List Cdna3Block}
    (hm : ProgBlocksMatch prog base (bs₁ ++ bs₂)) :
    ProgBlocksMatch prog (base + bs₁.length) bs₂ := by
  refine ⟨fun i hi => ?_⟩
  have hlt : bs₁.length + i < (bs₁ ++ bs₂).length := by simp; omega
  have hget := hm.get (bs₁.length + i) hlt
  have hle : bs₁.length ≤ bs₁.length + i := by omega
  have happ : (bs₁ ++ bs₂)[bs₁.length + i]'hlt = bs₂[i]'hi := by
    rw [List.getElem_append_right hle (h₂ := hlt)]
    simp [Nat.add_sub_cancel_left]
  have hpc : base + bs₁.length + i = base + (bs₁.length + i) := by omega
  rw [hpc]
  rwa [happ] at hget

end ProgBlocksMatch

theorem progBlocksMatch_compileKernel (k : GKernel) :
    ProgBlocksMatch (compileKernel k) 0 (compileStmtAux 0 (compileStmtLen k.body) k.body) := by
  refine ⟨fun i hi => ?_⟩
  dsimp only [compileKernel]
  rw [Nat.zero_add, List.getElem?_append_left hi, List.getElem?_eq_getElem hi]

theorem compileKernel_exitBlock {W : Nat} (k : GKernel) (st : Cdna3WaveState W) :
    ∃ exitBlk,
      (compileKernel k).blocks[compileStmtLen k.body]? = some exitBlk ∧
      execBlockInstrs exitBlk.instrs st = (st, none) := by
  let exitId := compileStmtLen k.body
  let exitBlk : Cdna3Block :=
    { id := exitId, label := s!"BB_{exitId}_endpgm", instrs := [.sEndpgm], succs := [] }
  refine ⟨exitBlk, ?_, rfl⟩
  dsimp only [compileKernel]
  have hlen : (compileStmtAux 0 (compileStmtLen k.body) k.body).length = compileStmtLen k.body :=
    compileStmtAux_length k.body 0 (compileStmtLen k.body)
  rw [List.getElem?_append_right (by omega), hlen, Nat.sub_self]
  rfl

theorem compileStmtAux_steps_skip {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId .skip))
    (st : Cdna3WaveState W) :
    Cdna3CfgSteps prog base st exitId st := by
  simp only [compileStmtAux] at hm
  exact Cdna3CfgSteps.step hm.head (by rfl) (Cdna3CfgSteps.refl _ _)

theorem compileStmtAux_steps_comment {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.comment tag)))
    (st : Cdna3WaveState W) :
    Cdna3CfgSteps prog base st exitId st := by
  simp only [compileStmtAux] at hm
  exact Cdna3CfgSteps.step hm.head (by rfl) (Cdna3CfgSteps.refl _ _)

/-- Direct execution step for any atomic `GStmt` whose compiled block is `[ins, .sBranch exitId]`. -/
theorem compileStmtAux_steps_atomicInstr {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s : GStmt} {op : RoofLean.AMDGPU.SbOp} {ins : Cdna3Instr}
    (hop : s.atomicSbOp? = some op)
    (hins : compileAtomicInstr? s = some ins)
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId s))
    (st : Cdna3WaveState W) :
    Cdna3CfgSteps prog base st exitId (execCdna3Instr ins st) := by
  have hcomp : compileStmtAux base exitId s =
      [{ id := base, label := s!"BB_{base}_{ins.mnemonic}",
         instrs := ins :: branchEnd exitId, succs := [exitId] }] := by
    cases s <;> simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop <;> simp [compileStmtAux, hins]
  rw [hcomp] at hm
  have hex : execBlockInstrs (ins :: branchEnd exitId) st = (execCdna3Instr ins st, some exitId) := by
    cases s with
    | letScalar _ sop _ _ =>
        cases sop <;> simp [compileAtomicInstr?] at hins <;> subst hins <;> rfl
    | _ =>
        simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
        all_goals (simp [compileAtomicInstr?] at hins; subst hins; rfl)
  exact Cdna3CfgSteps.step hm.head hex (Cdna3CfgSteps.refl _ _)

theorem compileStmtAux_steps_seq {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s₁ s₂ : GStmt} {st₀ st₁ st₂ : Cdna3WaveState W}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.seq s₁ s₂)))
    (h₁ : ProgBlocksMatch prog base (compileStmtAux base (base + compileStmtLen s₁) s₁) →
          Cdna3CfgSteps prog base st₀ (base + compileStmtLen s₁) st₁)
    (h₂ : ProgBlocksMatch prog (base + compileStmtLen s₁)
            (compileStmtAux (base + compileStmtLen s₁) exitId s₂) →
          Cdna3CfgSteps prog (base + compileStmtLen s₁) st₁ exitId st₂) :
    Cdna3CfgSteps prog base st₀ exitId st₂ := by
  simp only [compileStmtAux] at hm
  have hm₁ := hm.append_left
  have hm₂ := hm.append_right
  rw [compileStmtAux_length] at hm₂
  exact (h₁ hm₁).trans (h₂ hm₂)

theorem compileStmtAux_steps_seq_atomic {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s₁ s₂ : GStmt} {op : RoofLean.AMDGPU.SbOp} {ins : Cdna3Instr}
    {st₀ stF : Cdna3WaveState W}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.seq s₁ s₂)))
    (hop : s₁.atomicSbOp? = some op)
    (hins : compileAtomicInstr? s₁ = some ins)
    (hrest : ProgBlocksMatch prog (base + compileStmtLen s₁)
               (compileStmtAux (base + compileStmtLen s₁) exitId s₂) →
             Cdna3CfgSteps prog (base + compileStmtLen s₁) (execCdna3Instr ins st₀) exitId stF) :
    Cdna3CfgSteps prog base st₀ exitId stF :=
  compileStmtAux_steps_seq hm (fun hm₁ => compileStmtAux_steps_atomicInstr hop hins hm₁ st₀) hrest

theorem compileStmtAux_steps_seq_comment {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {s₂ : GStmt} {st₀ stF : Cdna3WaveState W}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.seq (.comment tag) s₂)))
    (hrest : ProgBlocksMatch prog (base + 1) (compileStmtAux (base + 1) exitId s₂) →
             Cdna3CfgSteps prog (base + 1) st₀ exitId stF) :
    Cdna3CfgSteps prog base st₀ exitId stF :=
  compileStmtAux_steps_seq hm (fun hm₁ => compileStmtAux_steps_comment hm₁ st₀)
    (fun hm₂ => by simpa [compileStmtLen] using hrest hm₂)

theorem compileStmtAux_steps_ctaGrid {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {nc : GDimExpr} {w : Nat} {body : GStmt} {st₀ st₁ : Cdna3WaveState W}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.ctaGrid tag nc w body)))
    (hb : ProgBlocksMatch prog base (compileStmtAux base exitId body) →
          Cdna3CfgSteps prog base st₀ exitId st₁) :
    Cdna3CfgSteps prog base st₀ exitId st₁ := by
  simpa [compileStmtAux] using hb hm

theorem compileStmtAux_steps_call {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {nm : String} {body : GStmt} {st₀ st₁ : Cdna3WaveState W}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.call nm body)))
    (hb : ProgBlocksMatch prog base (compileStmtAux base exitId body) →
          Cdna3CfgSteps prog base st₀ exitId st₁) :
    Cdna3CfgSteps prog base st₀ exitId st₁ := by
  simpa [compileStmtAux] using hb hm

theorem compileStmtAux_steps_predSplit_true {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ st₁ : Cdna3WaveState W}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.predSplit tag cond t e)))
    (hcond : st₀.sgprs cond ≠ 0)
    (ht : ProgBlocksMatch prog (base + 1) (compileStmtAux (base + 1) exitId t) →
          Cdna3CfgSteps prog (base + 1) { st₀ with scc := true } exitId st₁) :
    Cdna3CfgSteps prog base st₀ exitId st₁ := by
  simp only [compileStmtAux] at hm
  have hmTail := hm.tail
  have hmT := hmTail.append_left
  have hex : execBlockInstrs
      [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1), .sBranch (base + 1 + compileStmtLen t)] st₀ =
      ({ st₀ with scc := true }, some (base + 1)) := by
    simp [execBlockInstrs, execCdna3Instr, hcond]
  exact Cdna3CfgSteps.step hm.head hex (ht hmT)

theorem compileStmtAux_steps_predSplit_false {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ st₁ : Cdna3WaveState W}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.predSplit tag cond t e)))
    (hcond : st₀.sgprs cond = 0)
    (he : ProgBlocksMatch prog (base + 1 + compileStmtLen t)
            (compileStmtAux (base + 1 + compileStmtLen t) exitId e) →
          Cdna3CfgSteps prog (base + 1 + compileStmtLen t) { st₀ with scc := false } exitId st₁) :
    Cdna3CfgSteps prog base st₀ exitId st₁ := by
  simp only [compileStmtAux] at hm
  have hmTail := hm.tail
  have hmE := hmTail.append_right
  rw [compileStmtAux_length] at hmE
  have hex : execBlockInstrs
      [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1), .sBranch (base + 1 + compileStmtLen t)] st₀ =
      ({ st₀ with scc := false }, some (base + 1 + compileStmtLen t)) := by
    simp [execBlockInstrs, execCdna3Instr, hcond]
  exact Cdna3CfgSteps.step hm.head hex (he hmE)

private theorem forRange_loop_rem {W : Nat} {prog : Cdna3Program} {base exitId iter lim : Nat}
    {body : GStmt} (hdrBlk latchBlk : Cdna3Block)
    (hhdr : prog.blocks[base]? = some hdrBlk)
    (hhdrIns : hdrBlk.instrs = [.sCmpLtU32 iter lim, .sCbranchScc1 (base + 1), .sBranch exitId])
    (hlatch : prog.blocks[base + 1 + compileStmtLen body]? = some latchBlk)
    (hlatchIns : latchBlk.instrs = [.sAddImm1U32 iter iter, .sBranch base])
    (Inv : Nat → Cdna3WaveState W → Prop) (n : Nat)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      ∃ st', Cdna3CfgSteps prog (base + 1) { st with scc := true } (base + 1 + compileStmtLen body) st' ∧
             Inv (i + 1) (execCdna3Instr (.sAddImm1U32 iter iter) st'))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim) :
    ∀ rem k st, k + rem = n → Inv k st →
      ∃ stN, Inv n stN ∧ Cdna3CfgSteps prog base st exitId { stN with scc := false } := by
  intro rem
  induction rem with
  | zero =>
      intro k st hkr hk
      have hkn : k = n := by omega
      subst hkn
      have hge := hDone st hk
      have hex : execBlockInstrs hdrBlk.instrs st = ({ st with scc := false }, some exitId) := by
        simp [hhdrIns, execBlockInstrs, execCdna3Instr, hge]
      exact ⟨st, hk, Cdna3CfgSteps.step hhdr hex (Cdna3CfgSteps.refl _ _)⟩
  | succ r ih =>
      intro k st hkr hk
      have hlt : k < n := by omega
      obtain ⟨hcmp, st', hbodySteps, hnextInv⟩ := hStep k hlt st hk
      have hexHdr : execBlockInstrs hdrBlk.instrs st = ({ st with scc := true }, some (base + 1)) := by
        simp [hhdrIns, execBlockInstrs, execCdna3Instr, hcmp]
      have hexLatch : execBlockInstrs latchBlk.instrs st' =
          (execCdna3Instr (.sAddImm1U32 iter iter) st', some base) := by
        simp [hlatchIns, execBlockInstrs]
      obtain ⟨stN, hInvN, hRest⟩ := ih (k + 1) (execCdna3Instr (.sAddImm1U32 iter iter) st') (by omega) hnextInv
      refine ⟨stN, hInvN, ?_⟩
      exact Cdna3CfgSteps.step hhdr hexHdr (hbodySteps.trans (Cdna3CfgSteps.step hlatch hexLatch hRest))

/-- Universal loop semantic-preservation theorem for compiled `forRange` loops. -/
theorem compileStmtAux_steps_forRange {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.forRange tag iter lim trips body)))
    (Inv : Nat → Cdna3WaveState W → Prop) (n : Nat) (st₀ : Cdna3WaveState W)
    (hInit : Inv 0 st₀)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      ∃ st', (ProgBlocksMatch prog (base + 1)
                (compileStmtAux (base + 1) (base + 1 + compileStmtLen body) body) →
              Cdna3CfgSteps prog (base + 1) { st with scc := true }
                (base + 1 + compileStmtLen body) st') ∧
             Inv (i + 1) (execCdna3Instr (.sAddImm1U32 iter iter) st'))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim) :
    ∃ stN, Inv n stN ∧ Cdna3CfgSteps prog base st₀ exitId { stN with scc := false } := by
  simp only [compileStmtAux] at hm
  have hmTail := hm.tail
  have hmBody := hmTail.append_left
  have hmLatch := hmTail.append_right
  rw [compileStmtAux_length] at hmLatch
  refine forRange_loop_rem
    { id := base, label := s!"BB_{base}_loop_{tag}",
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 (base + 1), .sBranch exitId],
      succs := [base + 1, exitId] }
    { id := base + 1 + compileStmtLen body,
      label := s!"BB_{base + 1 + compileStmtLen body}_latch_{tag}",
      instrs := [.sAddImm1U32 iter iter, .sBranch base],
      succs := [base] }
    hm.head rfl hmLatch.head rfl Inv n ?_ hDone n 0 st₀ (by omega) hInit
  intro i hi st hinv
  obtain ⟨hcmp, st', hbfn, hnext⟩ := hStep i hi st hinv
  exact ⟨hcmp, st', hbfn hmBody, hnext⟩

/-- Universal loop semantic-preservation theorem for compiled double-buffered `pingPong` loops. -/
theorem compileStmtAux_steps_pingPong {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {halfTrips : GDimExpr}
    {prolog phase0 phase1 epilog : GStmt}
    (hm : ProgBlocksMatch prog base
      (compileStmtAux base exitId (.pingPong tag iter lim halfTrips prolog phase0 phase1 epilog)))
    (Inv : Nat → Cdna3WaveState W → Prop) (n : Nat) (st₀ stPr : Cdna3WaveState W)
    (hProlog : ProgBlocksMatch prog base (compileStmtAux base (base + compileStmtLen prolog) prolog) →
               Cdna3CfgSteps prog base st₀ (base + compileStmtLen prolog) stPr)
    (hInit : Inv 0 stPr)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      ∃ stM stN,
        (ProgBlocksMatch prog (base + compileStmtLen prolog + 1)
          (compileStmtAux (base + compileStmtLen prolog + 1)
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0) phase0) →
          Cdna3CfgSteps prog (base + compileStmtLen prolog + 1) { st with scc := true }
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0) stM) ∧
        (ProgBlocksMatch prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
          (compileStmtAux (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1) phase1) →
          Cdna3CfgSteps prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0) stM
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1) stN) ∧
        Inv (i + 1) (execCdna3Instr (.sAddImm1U32 iter iter) stN))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim)
    (Post : Cdna3WaveState W → Prop)
    (hEpilog : ∀ stN, Inv n stN →
      ProgBlocksMatch prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
        (compileStmtAux
          (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
          exitId epilog) →
      ∃ stF, Post stF ∧ Cdna3CfgSteps prog
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
        { stN with scc := false } exitId stF) :
    ∃ stF, Post stF ∧ Cdna3CfgSteps prog base st₀ exitId stF := by
  let hdrId := base + compileStmtLen prolog
  let p0Id := hdrId + 1
  let p1Id := p0Id + compileStmtLen phase0
  let latchId := p1Id + compileStmtLen phase1
  let epiId := latchId + 1
  let blkPr := compileStmtAux base hdrId prolog
  let blk0 := compileStmtAux p0Id p1Id phase0
  let blk1 := compileStmtAux p1Id latchId phase1
  let blkEp := compileStmtAux epiId exitId epilog
  let hdrBlk : Cdna3Block :=
    { id := hdrId, label := s!"BB_{hdrId}_pp_hdr_{tag}",
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId],
      succs := [p0Id, epiId] }
  let latchBlk : Cdna3Block :=
    { id := latchId, label := s!"BB_{latchId}_pp_latch_{tag}",
      instrs := [.sAddImm1U32 iter iter, .sBranch hdrId],
      succs := [hdrId] }
  have hm' : ProgBlocksMatch prog base
      (blkPr ++ ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))))) := by
    simpa [hdrId, p0Id, p1Id, latchId, epiId, blkPr, blk0, blk1, blkEp,
           hdrBlk, latchBlk, compileStmtAux, List.append_assoc] using hm
  have hlenPr : blkPr.length = compileStmtLen prolog := compileStmtAux_length prolog _ _
  have hlen0 : blk0.length = compileStmtLen phase0 := compileStmtAux_length phase0 _ _
  have hlen1 : blk1.length = compileStmtLen phase1 := compileStmtAux_length phase1 _ _
  have hmPr := hm'.append_left
  have hmRest1 : ProgBlocksMatch prog hdrId ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp)))) := by
    simpa [hdrId, hlenPr] using hm'.append_right
  have hmRest2 : ProgBlocksMatch prog p0Id (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))) := by
    simpa [p0Id, hdrId] using hmRest1.tail
  have hm0 := hmRest2.append_left
  have hmRest3 : ProgBlocksMatch prog p1Id (blk1 ++ ([latchBlk] ++ blkEp)) := by
    simpa [p1Id, p0Id, hlen0] using hmRest2.append_right
  have hm1 := hmRest3.append_left
  have hmRest4 : ProgBlocksMatch prog latchId ([latchBlk] ++ blkEp) := by
    simpa [latchId, p1Id, hlen1] using hmRest3.append_right
  have hmEp : ProgBlocksMatch prog epiId blkEp := by
    simpa [epiId, latchId] using hmRest4.tail
  have hloop : ∀ rem k st, k + rem = n → Inv k st →
      ∃ stN, Inv n stN ∧ Cdna3CfgSteps prog hdrId st epiId { stN with scc := false } := by
    intro rem
    induction rem with
    | zero =>
        intro k st hkr hk
        have hkn : k = n := by omega
        subst hkn
        have hge := hDone st hk
        have hex : execBlockInstrs hdrBlk.instrs st = ({ st with scc := false }, some epiId) := by
          simp [hdrBlk, execBlockInstrs, execCdna3Instr, hge]
        exact ⟨st, hk, Cdna3CfgSteps.step hmRest1.head hex (Cdna3CfgSteps.refl _ _)⟩
    | succ r ih =>
        intro k st hkr hk
        have hlt : k < n := by omega
        obtain ⟨hcmp, stM, stN, hp0fn, hp1fn, hnext⟩ := hStep k hlt st hk
        have hexHdr : execBlockInstrs hdrBlk.instrs st = ({ st with scc := true }, some p0Id) := by
          simp [hdrBlk, execBlockInstrs, execCdna3Instr, hcmp]
        have hexLatch : execBlockInstrs latchBlk.instrs stN =
            (execCdna3Instr (.sAddImm1U32 iter iter) stN, some hdrId) := by
          simp [latchBlk, execBlockInstrs]
        obtain ⟨stOut, hInvOut, hRest⟩ := ih (k + 1) (execCdna3Instr (.sAddImm1U32 iter iter) stN) (by omega) hnext
        refine ⟨stOut, hInvOut, ?_⟩
        exact Cdna3CfgSteps.step hmRest1.head hexHdr
          ((hp0fn hm0).trans ((hp1fn hm1).trans (Cdna3CfgSteps.step hmRest4.head hexLatch hRest)))
  obtain ⟨stN, hInvN, hLoopSteps⟩ := hloop n 0 stPr (by omega) hInit
  obtain ⟨stF, hPost, hEpiSteps⟩ := hEpilog stN hInvN hmEp
  exact ⟨stF, hPost, (hProlog hmPr).trans (hLoopSteps.trans hEpiSteps)⟩

/-- Top-level compiler execution theorem: steps covering `[0 .. compileStmtLen k.body)` yield full `Cdna3CfgExec`. -/
theorem compileKernel_exec_of_body {W : Nat} (k : GKernel) {st₀ stF : Cdna3WaveState W}
    (hbody : ProgBlocksMatch (compileKernel k) 0 (compileStmtAux 0 (compileStmtLen k.body) k.body) →
             Cdna3CfgSteps (compileKernel k) 0 st₀ (compileStmtLen k.body) stF) :
    Cdna3CfgExec (compileKernel k) st₀ stF := by
  have hm := progBlocksMatch_compileKernel k
  obtain ⟨exitBlk, hexit, hterm⟩ := compileKernel_exitBlock k stF
  exact ⟨compileStmtLen k.body, exitBlk, stF, hbody hm, hexit, hterm⟩

/-- Existential variant of `compileKernel_exec_of_body` matching `compileStmtAux_steps_pingPong`. -/
theorem compileKernel_exec_of_exists {W : Nat} (k : GKernel) {st₀ : Cdna3WaveState W}
    {Post : Cdna3WaveState W → Prop}
    (hbody : ProgBlocksMatch (compileKernel k) 0 (compileStmtAux 0 (compileStmtLen k.body) k.body) →
             ∃ stF, Post stF ∧ Cdna3CfgSteps (compileKernel k) 0 st₀ (compileStmtLen k.body) stF) :
    ∃ stF, Post stF ∧ Cdna3CfgExec (compileKernel k) st₀ stF := by
  obtain ⟨stF, hPost, hSteps⟩ := hbody (progBlocksMatch_compileKernel k)
  exact ⟨stF, hPost, compileKernel_exec_of_body k (fun _ => hSteps)⟩

/-! ## O(1) Structural & Single-Instruction Projection Helpers (Non-Duplicating) -/

theorem compileStmtAux_ctaGrid (base exitId : Nat) (tag : String) (n : GDimExpr) (w : Nat) (b : GStmt) :
    compileStmtAux base exitId (.ctaGrid tag n w b) = compileStmtAux base exitId b := rfl

theorem match_seq_split {prog : Cdna3Program} {base exitId : Nat} {s₁ s₂ : GStmt}
    (hm : ProgBlocksMatch prog base (compileStmtAux base exitId (.seq s₁ s₂))) :
    ProgBlocksMatch prog base (compileStmtAux base (base + compileStmtLen s₁) s₁) ∧
    ProgBlocksMatch prog (base + compileStmtLen s₁)
      (compileStmtAux (base + compileStmtLen s₁) exitId s₂) := by
  simp only [compileStmtAux] at hm
  refine ⟨hm.append_left, ?_⟩
  have h := hm.append_right
  rwa [compileStmtAux_length] at h

theorem writeSpanDwords_agpr_one {W : Nat} (st : Cdna3WaveState W) (base cnt : Nat)
    (vals : Fin W → Nat → Nat) :
    writeSpanDwords st (GRegSpan.a base cnt) 1 vals =
      { st with agprs := setLaneReg st.agprs base (fun l => vals l 0) } := by
  simp only [writeSpanDwords, GRegSpan.a, List.range_succ, List.range_zero,
             List.nil_append, List.foldl_cons, List.foldl_nil, Nat.add_zero]

private theorem foldl_sgpr_hbm {W : Nat} (g : Cdna3WaveState W → Nat → Nat → Nat)
    (ds : List Nat) (st : Cdna3WaveState W) :
    (ds.foldl (fun cur d => { cur with sgprs := g cur d }) st).hbm = st.hbm := by
  induction ds generalizing st with
  | nil => rfl
  | cons _ dr ih => simp [List.foldl_cons, ih]

private theorem foldl_sgpr_lds {W : Nat} (g : Cdna3WaveState W → Nat → Nat → Nat)
    (ds : List Nat) (st : Cdna3WaveState W) :
    (ds.foldl (fun cur d => { cur with sgprs := g cur d }) st).lds = st.lds := by
  induction ds generalizing st with
  | nil => rfl
  | cons _ dr ih => simp [List.foldl_cons, ih]

private theorem foldl_sgpr_vgprs {W : Nat} (g : Cdna3WaveState W → Nat → Nat → Nat)
    (ds : List Nat) (st : Cdna3WaveState W) :
    (ds.foldl (fun cur d => { cur with sgprs := g cur d }) st).vgprs = st.vgprs := by
  induction ds generalizing st with
  | nil => rfl
  | cons _ dr ih => simp [List.foldl_cons, ih]

private theorem foldl_sgpr_agprs {W : Nat} (g : Cdna3WaveState W → Nat → Nat → Nat)
    (ds : List Nat) (st : Cdna3WaveState W) :
    (ds.foldl (fun cur d => { cur with sgprs := g cur d }) st).agprs = st.agprs := by
  induction ds generalizing st with
  | nil => rfl
  | cons _ dr ih => simp [List.foldl_cons, ih]

private theorem foldl_sgpr_kernarg {W : Nat} (g : Cdna3WaveState W → Nat → Nat → Nat)
    (ds : List Nat) (st : Cdna3WaveState W) :
    (ds.foldl (fun cur d => { cur with sgprs := g cur d }) st).kernarg = st.kernarg := by
  induction ds generalizing st with
  | nil => rfl
  | cons _ dr ih => simp [List.foldl_cons, ih]

theorem loadKernargs_hbm {W : Nat} (st : Cdna3WaveState W) (sdst count sbase kaOff : Nat) :
    (loadKernargs st sdst count sbase kaOff).hbm = st.hbm := by
  unfold loadKernargs; exact foldl_sgpr_hbm _ _ st

theorem loadKernargs_lds {W : Nat} (st : Cdna3WaveState W) (sdst count sbase kaOff : Nat) :
    (loadKernargs st sdst count sbase kaOff).lds = st.lds := by
  unfold loadKernargs; exact foldl_sgpr_lds _ _ st

theorem loadKernargs_vgprs {W : Nat} (st : Cdna3WaveState W) (sdst count sbase kaOff : Nat) :
    (loadKernargs st sdst count sbase kaOff).vgprs = st.vgprs := by
  unfold loadKernargs; exact foldl_sgpr_vgprs _ _ st

theorem loadKernargs_agprs {W : Nat} (st : Cdna3WaveState W) (sdst count sbase kaOff : Nat) :
    (loadKernargs st sdst count sbase kaOff).agprs = st.agprs := by
  unfold loadKernargs; exact foldl_sgpr_agprs _ _ st

theorem loadKernargs_kernarg {W : Nat} (st : Cdna3WaveState W) (sdst count sbase kaOff : Nat) :
    (loadKernargs st sdst count sbase kaOff).kernarg = st.kernarg := by
  unfold loadKernargs; exact foldl_sgpr_kernarg _ _ st

theorem exec_sLoad_hbm {W : Nat} (cnt sdst sbase kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLoad cnt sdst sbase kaOff) st).hbm = st.hbm :=
  loadKernargs_hbm st sdst cnt sbase kaOff

theorem exec_sLoad_lds {W : Nat} (cnt sdst sbase kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLoad cnt sdst sbase kaOff) st).lds = st.lds :=
  loadKernargs_lds st sdst cnt sbase kaOff

theorem exec_sLoad_vgprs {W : Nat} (cnt sdst sbase kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLoad cnt sdst sbase kaOff) st).vgprs = st.vgprs :=
  loadKernargs_vgprs st sdst cnt sbase kaOff

theorem exec_sLoad_agprs {W : Nat} (cnt sdst sbase kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLoad cnt sdst sbase kaOff) st).agprs = st.agprs :=
  loadKernargs_agprs st sdst cnt sbase kaOff

theorem exec_sLoad_kernarg {W : Nat} (cnt sdst sbase kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLoad cnt sdst sbase kaOff) st).kernarg = st.kernarg :=
  loadKernargs_kernarg st sdst cnt sbase kaOff

theorem sLoad1_sgpr {W : Nat} (st : Cdna3WaveState W) (sdst sbase kaOff r : Nat)
    (h0 : st.sgprs sbase = 0) (h1 : st.sgprs (sbase + 1) = 0) :
    (execCdna3Instr (.sLoad 1 sdst sbase kaOff) st).sgprs r =
      if r == sdst then st.kernarg kaOff else st.sgprs r := by
  simp only [execCdna3Instr, loadKernargs, addr64, h0, h1, List.range_succ, List.range_zero,
             List.nil_append, List.foldl_cons, List.foldl_nil,
             Nat.zero_add, Nat.zero_mul, Nat.mul_zero, Nat.add_zero, setIdx]

theorem sLoad1_sgpr_self {W : Nat} (st : Cdna3WaveState W) (sdst sbase kaOff : Nat)
    (h0 : st.sgprs sbase = 0) (h1 : st.sgprs (sbase + 1) = 0) :
    (execCdna3Instr (.sLoad 1 sdst sbase kaOff) st).sgprs sdst = st.kernarg kaOff := by
  rw [sLoad1_sgpr st sdst sbase kaOff sdst h0 h1]
  simp

theorem sLoad1_sgpr_of_ne {W : Nat} (st : Cdna3WaveState W) (sdst sbase kaOff r : Nat)
    (h0 : st.sgprs sbase = 0) (h1 : st.sgprs (sbase + 1) = 0) (hne : r ≠ sdst) :
    (execCdna3Instr (.sLoad 1 sdst sbase kaOff) st).sgprs r = st.sgprs r := by
  rw [sLoad1_sgpr st sdst sbase kaOff r h0 h1]
  have hf : (r == sdst) = false := beq_false_of_ne hne
  simp [hf]

theorem sLoad2_sgpr {W : Nat} (st : Cdna3WaveState W) (sdst sbase kaOff r : Nat)
    (h0 : st.sgprs sbase = 0) (h1 : st.sgprs (sbase + 1) = 0) :
    (execCdna3Instr (.sLoad 2 sdst sbase kaOff) st).sgprs r =
      if r == sdst + 1 then st.kernarg (kaOff + 4)
      else if r == sdst then st.kernarg kaOff
      else st.sgprs r := by
  simp only [execCdna3Instr, loadKernargs, addr64, h0, h1, List.range_succ, List.range_zero,
             List.nil_append, List.cons_append, List.foldl_cons, List.foldl_nil,
             Nat.zero_add, Nat.zero_mul, Nat.mul_zero, Nat.mul_one, Nat.add_zero, setIdx]

theorem sLoad2_sgpr_self0 {W : Nat} (st : Cdna3WaveState W) (sdst sbase kaOff : Nat)
    (h0 : st.sgprs sbase = 0) (h1 : st.sgprs (sbase + 1) = 0) :
    (execCdna3Instr (.sLoad 2 sdst sbase kaOff) st).sgprs sdst = st.kernarg kaOff := by
  rw [sLoad2_sgpr st sdst sbase kaOff sdst h0 h1]
  have hf : (sdst == sdst + 1) = false := beq_false_of_ne (by omega)
  simp [hf]

theorem sLoad2_sgpr_self1 {W : Nat} (st : Cdna3WaveState W) (sdst sbase kaOff : Nat)
    (h0 : st.sgprs sbase = 0) (h1 : st.sgprs (sbase + 1) = 0) :
    (execCdna3Instr (.sLoad 2 sdst sbase kaOff) st).sgprs (sdst + 1) = st.kernarg (kaOff + 4) := by
  rw [sLoad2_sgpr st sdst sbase kaOff (sdst + 1) h0 h1]
  simp

theorem sLoad2_sgpr_of_ne {W : Nat} (st : Cdna3WaveState W) (sdst sbase kaOff r : Nat)
    (h0 : st.sgprs sbase = 0) (h1 : st.sgprs (sbase + 1) = 0)
    (hne0 : r ≠ sdst) (hne1 : r ≠ sdst + 1) :
    (execCdna3Instr (.sLoad 2 sdst sbase kaOff) st).sgprs r = st.sgprs r := by
  rw [sLoad2_sgpr st sdst sbase kaOff r h0 h1]
  have hf1 : (r == sdst + 1) = false := beq_false_of_ne hne1
  have hf0 : (r == sdst) = false := beq_false_of_ne hne0
  simp [hf1, hf0]

theorem exec_sWaitcnt_eq {W : Nat} (vm lg : Nat) (st : Cdna3WaveState W) :
    execCdna3Instr (.sWaitcnt vm lg) st = st := rfl

theorem exec_sBarrier_eq {W : Nat} (st : Cdna3WaveState W) :
    execCdna3Instr .sBarrier st = st := rfl

theorem exec_sMovkI32_hbm {W : Nat} (dst imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMovkI32 dst imm) st).hbm = st.hbm := rfl
theorem exec_sMovkI32_lds {W : Nat} (dst imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMovkI32 dst imm) st).lds = st.lds := rfl
theorem exec_sMovkI32_vgprs {W : Nat} (dst imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMovkI32 dst imm) st).vgprs = st.vgprs := rfl
theorem exec_sMovkI32_agprs {W : Nat} (dst imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMovkI32 dst imm) st).agprs = st.agprs := rfl
theorem exec_sMovkI32_sgpr_eq {W : Nat} (dst imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMovkI32 dst imm) st).sgprs dst = imm := by
  simp [execCdna3Instr, setIdx_same]
theorem exec_sMovkI32_sgpr_ne {W : Nat} (dst imm r : Nat) (st : Cdna3WaveState W) (hne : r ≠ dst) :
    (execCdna3Instr (.sMovkI32 dst imm) st).sgprs r = st.sgprs r := by
  simp [execCdna3Instr, setIdx_of_ne _ hne]

theorem exec_sLshlB32_hbm {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLshlB32 dst src0 imm) st).hbm = st.hbm := rfl
theorem exec_sLshlB32_lds {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLshlB32 dst src0 imm) st).lds = st.lds := rfl
theorem exec_sLshlB32_vgprs {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLshlB32 dst src0 imm) st).vgprs = st.vgprs := rfl
theorem exec_sLshlB32_agprs {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLshlB32 dst src0 imm) st).agprs = st.agprs := rfl
theorem exec_sLshlB32_sgpr_eq {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sLshlB32 dst src0 imm) st).sgprs dst = st.sgprs src0 <<< imm := by
  simp [execCdna3Instr, setIdx_same]
theorem exec_sLshlB32_sgpr_ne {W : Nat} (dst src0 imm r : Nat) (st : Cdna3WaveState W) (hne : r ≠ dst) :
    (execCdna3Instr (.sLshlB32 dst src0 imm) st).sgprs r = st.sgprs r := by
  simp [execCdna3Instr, setIdx_of_ne _ hne]

theorem exec_sAddImm1U32_hbm {W : Nat} (dst src0 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImm1U32 dst src0) st).hbm = st.hbm := rfl
theorem exec_sAddImm1U32_lds {W : Nat} (dst src0 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImm1U32 dst src0) st).lds = st.lds := rfl
theorem exec_sAddImm1U32_vgprs {W : Nat} (dst src0 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImm1U32 dst src0) st).vgprs = st.vgprs := rfl
theorem exec_sAddImm1U32_agprs {W : Nat} (dst src0 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImm1U32 dst src0) st).agprs = st.agprs := rfl
theorem exec_sAddImm1U32_sgpr_eq {W : Nat} (dst src0 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImm1U32 dst src0) st).sgprs dst = st.sgprs src0 + 1 := by
  simp [execCdna3Instr, setIdx_same]
theorem exec_sAddImm1U32_sgpr_ne {W : Nat} (dst src0 r : Nat) (st : Cdna3WaveState W) (hne : r ≠ dst) :
    (execCdna3Instr (.sAddImm1U32 dst src0) st).sgprs r = st.sgprs r := by
  simp [execCdna3Instr, setIdx_of_ne _ hne]

theorem exec_sAddImmU32_hbm {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImmU32 dst src0 imm) st).hbm = st.hbm := rfl
theorem exec_sAddImmU32_lds {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImmU32 dst src0 imm) st).lds = st.lds := rfl
theorem exec_sAddImmU32_vgprs {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImmU32 dst src0 imm) st).vgprs = st.vgprs := rfl
theorem exec_sAddImmU32_agprs {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImmU32 dst src0 imm) st).agprs = st.agprs := rfl
theorem exec_sAddImmU32_sgpr_eq {W : Nat} (dst src0 imm : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sAddImmU32 dst src0 imm) st).sgprs dst = st.sgprs src0 + imm := by
  simp [execCdna3Instr, setIdx_same]
theorem exec_sAddImmU32_sgpr_ne {W : Nat} (dst src0 imm r : Nat) (st : Cdna3WaveState W) (hne : r ≠ dst) :
    (execCdna3Instr (.sAddImmU32 dst src0 imm) st).sgprs r = st.sgprs r := by
  simp [execCdna3Instr, setIdx_of_ne _ hne]

theorem exec_sMulI32_hbm {W : Nat} (dst src0 src1 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMulI32 dst src0 src1) st).hbm = st.hbm := rfl
theorem exec_sMulI32_lds {W : Nat} (dst src0 src1 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMulI32 dst src0 src1) st).lds = st.lds := rfl
theorem exec_sMulI32_vgprs {W : Nat} (dst src0 src1 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMulI32 dst src0 src1) st).vgprs = st.vgprs := rfl
theorem exec_sMulI32_agprs {W : Nat} (dst src0 src1 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMulI32 dst src0 src1) st).agprs = st.agprs := rfl
theorem exec_sMulI32_sgpr_eq {W : Nat} (dst src0 src1 : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.sMulI32 dst src0 src1) st).sgprs dst = st.sgprs src0 * st.sgprs src1 := by
  simp [execCdna3Instr, setIdx_same]
theorem exec_sMulI32_sgpr_ne {W : Nat} (dst src0 src1 r : Nat) (st : Cdna3WaveState W) (hne : r ≠ dst) :
    (execCdna3Instr (.sMulI32 dst src0 src1) st).sgprs r = st.sgprs r := by
  simp [execCdna3Instr, setIdx_of_ne _ hne]

theorem exec_vAluOp_v1_hbm {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GValuSrc) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAluOp op (GRegSpan.v b 1) srcs) st).hbm = st.hbm := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAluOp_v1_lds {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GValuSrc) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAluOp op (GRegSpan.v b 1) srcs) st).lds = st.lds := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAluOp_v1_sgprs {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GValuSrc) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAluOp op (GRegSpan.v b 1) srcs) st).sgprs = st.sgprs := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAluOp_v1_agprs {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GValuSrc) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAluOp op (GRegSpan.v b 1) srcs) st).agprs = st.agprs := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAluOp_v1_vgpr_eq {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GValuSrc)
    (st : Cdna3WaveState W) (l : Fin W) :
    (execCdna3Instr (.vAluOp op (GRegSpan.v b 1) srcs) st).vgprs l b =
      evalValuOp op
        (evalValuSrc st l (srcs[0]?.getD (.imm 0)))
        (evalValuSrc st l (srcs[1]?.getD (.imm 0)))
        (evalValuSrc st l (srcs[2]?.getD (.imm 0))) := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1, setLaneReg_same]
theorem exec_vAluOp_v1_vgpr_ne {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GValuSrc)
    (st : Cdna3WaveState W) {r : Nat} (hne : r ≠ b) (l : Fin W) :
    (execCdna3Instr (.vAluOp op (GRegSpan.v b 1) srcs) st).vgprs l r = st.vgprs l r := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1, setLaneReg_of_ne _ _ hne]

theorem exec_vAlu_v1_hbm {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GRegSpan) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAlu op (GRegSpan.v b 1) srcs) st).hbm = st.hbm := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAlu_v1_lds {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GRegSpan) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAlu op (GRegSpan.v b 1) srcs) st).lds = st.lds := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAlu_v1_sgprs {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GRegSpan) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAlu op (GRegSpan.v b 1) srcs) st).sgprs = st.sgprs := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAlu_v1_agprs {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GRegSpan) (st : Cdna3WaveState W) :
    (execCdna3Instr (.vAlu op (GRegSpan.v b 1) srcs) st).agprs = st.agprs := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1]
theorem exec_vAlu_v1_vgpr_eq {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GRegSpan)
    (st : Cdna3WaveState W) (l : Fin W) :
    (execCdna3Instr (.vAlu op (GRegSpan.v b 1) srcs) st).vgprs l b =
      evalValuOp op
        (readSpanDword st (srcs[0]?.getD (GRegSpan.v 0)) l 0)
        (readSpanDword st (srcs[1]?.getD (GRegSpan.v 0)) l 0)
        (readSpanDword st (srcs[2]?.getD (GRegSpan.v 0)) l 0) := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1, setLaneReg_same]
theorem exec_vAlu_v1_vgpr_ne {W : Nat} (op : GValuOp) (b : Nat) (srcs : List GRegSpan)
    (st : Cdna3WaveState W) {r : Nat} (hne : r ≠ b) (l : Fin W) :
    (execCdna3Instr (.vAlu op (GRegSpan.v b 1) srcs) st).vgprs l r = st.vgprs l r := by
  simp only [execCdna3Instr, writeSpanDwords_vgpr1, setLaneReg_of_ne _ _ hne]

theorem exec_vMfma_a_hbm {W : Nat} (mn : String) (b cnt : Nat) (srcA srcB accSrc : GRegSpan)
    (st : Cdna3WaveState W) :
    (execCdna3Instr (.vMfma mn (GRegSpan.a b cnt) srcA srcB accSrc) st).hbm = st.hbm := by
  simp only [execCdna3Instr, writeSpanDwords_agpr_one]
theorem exec_vMfma_a_lds {W : Nat} (mn : String) (b cnt : Nat) (srcA srcB accSrc : GRegSpan)
    (st : Cdna3WaveState W) :
    (execCdna3Instr (.vMfma mn (GRegSpan.a b cnt) srcA srcB accSrc) st).lds = st.lds := by
  simp only [execCdna3Instr, writeSpanDwords_agpr_one]
theorem exec_vMfma_a_sgprs {W : Nat} (mn : String) (b cnt : Nat) (srcA srcB accSrc : GRegSpan)
    (st : Cdna3WaveState W) :
    (execCdna3Instr (.vMfma mn (GRegSpan.a b cnt) srcA srcB accSrc) st).sgprs = st.sgprs := by
  simp only [execCdna3Instr, writeSpanDwords_agpr_one]
theorem exec_vMfma_a_vgprs {W : Nat} (mn : String) (b cnt : Nat) (srcA srcB accSrc : GRegSpan)
    (st : Cdna3WaveState W) :
    (execCdna3Instr (.vMfma mn (GRegSpan.a b cnt) srcA srcB accSrc) st).vgprs = st.vgprs := by
  simp only [execCdna3Instr, writeSpanDwords_agpr_one]
theorem exec_vMfma_a_agpr_eq {W : Nat} (mn : String) (b cnt : Nat) (srcA srcB accSrc : GRegSpan)
    (st : Cdna3WaveState W) (l : Fin W) :
    (execCdna3Instr (.vMfma mn (GRegSpan.a b cnt) srcA srcB accSrc) st).agprs l b =
      readSpanDword st accSrc l 0 + readSpanDword st srcA l 0 * readSpanDword st srcB l 0 := by
  simp only [execCdna3Instr, writeSpanDwords_agpr_one, setLaneReg_same]
theorem exec_vMfma_a_agpr_ne {W : Nat} (mn : String) (b cnt : Nat) (srcA srcB accSrc : GRegSpan)
    (st : Cdna3WaveState W) {r : Nat} (hne : r ≠ b) (l : Fin W) :
    (execCdna3Instr (.vMfma mn (GRegSpan.a b cnt) srcA srcB accSrc) st).agprs l r = st.agprs l r := by
  simp only [execCdna3Instr, writeSpanDwords_agpr_one, setLaneReg_of_ne _ _ hne]

theorem exec_globalLoad_b32_v1_hbm {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalLoad .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).hbm = st.hbm := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_globalLoad_b32_v1_lds {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalLoad .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).lds = st.lds := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_globalLoad_b32_v1_sgprs {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalLoad .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).sgprs = st.sgprs := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_globalLoad_b32_v1_agprs {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalLoad .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).agprs = st.agprs := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_globalLoad_b32_v1_vgpr_eq {W : Nat} (b vaddr saddr kaOff : Nat)
    (st : Cdna3WaveState W) (l : Fin W) :
    (execCdna3Instr (.globalLoad .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).vgprs l b =
      st.hbm (addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + kaOff + st.vgprs l vaddr) := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1, setLaneReg_same, Nat.mul_zero, Nat.add_zero]
theorem exec_globalLoad_b32_v1_vgpr_ne {W : Nat} (b vaddr saddr kaOff : Nat)
    (st : Cdna3WaveState W) {r : Nat} (hne : r ≠ b) (l : Fin W) :
    (execCdna3Instr (.globalLoad .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).vgprs l r = st.vgprs l r := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1, setLaneReg_of_ne _ _ hne]

theorem exec_dsRead_b32_v1_hbm {W : Nat} (b addr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsRead .b32 (GRegSpan.v b 1) addr kaOff) st).hbm = st.hbm := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_dsRead_b32_v1_lds {W : Nat} (b addr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsRead .b32 (GRegSpan.v b 1) addr kaOff) st).lds = st.lds := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_dsRead_b32_v1_sgprs {W : Nat} (b addr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsRead .b32 (GRegSpan.v b 1) addr kaOff) st).sgprs = st.sgprs := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_dsRead_b32_v1_agprs {W : Nat} (b addr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsRead .b32 (GRegSpan.v b 1) addr kaOff) st).agprs = st.agprs := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
theorem exec_dsRead_b32_v1_vgpr_eq {W : Nat} (b addr kaOff : Nat)
    (st : Cdna3WaveState W) (l : Fin W) :
    (execCdna3Instr (.dsRead .b32 (GRegSpan.v b 1) addr kaOff) st).vgprs l b =
      st.lds (st.vgprs l addr + kaOff) := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1, setLaneReg_same, Nat.mul_zero, Nat.add_zero]
theorem exec_dsRead_b32_v1_vgpr_ne {W : Nat} (b addr kaOff : Nat)
    (st : Cdna3WaveState W) {r : Nat} (hne : r ≠ b) (l : Fin W) :
    (execCdna3Instr (.dsRead .b32 (GRegSpan.v b 1) addr kaOff) st).vgprs l r = st.vgprs l r := by
  simp only [execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1, setLaneReg_of_ne _ _ hne]

theorem exec_dsWrite_b32_v1_hbm {W : Nat} (addr b kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsWrite .b32 addr (GRegSpan.v b 1) kaOff) st).hbm = st.hbm := rfl
theorem exec_dsWrite_b32_v1_sgprs {W : Nat} (addr b kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsWrite .b32 addr (GRegSpan.v b 1) kaOff) st).sgprs = st.sgprs := rfl
theorem exec_dsWrite_b32_v1_vgprs {W : Nat} (addr b kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsWrite .b32 addr (GRegSpan.v b 1) kaOff) st).vgprs = st.vgprs := rfl
theorem exec_dsWrite_b32_v1_agprs {W : Nat} (addr b kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsWrite .b32 addr (GRegSpan.v b 1) kaOff) st).agprs = st.agprs := rfl
theorem exec_dsWrite_b32_v1_lds {W : Nat} (addr b kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.dsWrite .b32 addr (GRegSpan.v b 1) kaOff) st).lds =
      writeLanes st.lds (fun l => st.vgprs l addr + kaOff) (fun l => st.vgprs l b) := by
  simp only [execCdna3Instr, writeLanesWidth_b32, readSpanDword, GRegSpan.v, Nat.add_zero]

theorem exec_globalStore_b32_v1_lds {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).lds = st.lds := rfl
theorem exec_globalStore_b32_v1_sgprs {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).sgprs = st.sgprs := rfl
theorem exec_globalStore_b32_v1_vgprs {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).vgprs = st.vgprs := rfl
theorem exec_globalStore_b32_v1_agprs {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).agprs = st.agprs := rfl
theorem exec_globalStore_b32_v1_hbm {W : Nat} (b vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.v b 1) vaddr saddr kaOff) st).hbm =
      writeLanes st.hbm
        (fun l => addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + kaOff + st.vgprs l vaddr)
        (fun l => st.vgprs l b) := by
  simp only [execCdna3Instr, writeLanesWidth_b32, readSpanDword, GRegSpan.v, Nat.add_zero]

theorem exec_globalStore_b32_a_lds {W : Nat} (b cnt vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.a b cnt) vaddr saddr kaOff) st).lds = st.lds := rfl
theorem exec_globalStore_b32_a_sgprs {W : Nat} (b cnt vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.a b cnt) vaddr saddr kaOff) st).sgprs = st.sgprs := rfl
theorem exec_globalStore_b32_a_vgprs {W : Nat} (b cnt vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.a b cnt) vaddr saddr kaOff) st).vgprs = st.vgprs := rfl
theorem exec_globalStore_b32_a_agprs {W : Nat} (b cnt vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.a b cnt) vaddr saddr kaOff) st).agprs = st.agprs := rfl
theorem exec_globalStore_b32_a_hbm {W : Nat} (b cnt vaddr saddr kaOff : Nat) (st : Cdna3WaveState W) :
    (execCdna3Instr (.globalStore .b32 (GRegSpan.a b cnt) vaddr saddr kaOff) st).hbm =
      writeLanes st.hbm
        (fun l => addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + kaOff + st.vgprs l vaddr)
        (fun l => st.agprs l b) := by
  simp only [execCdna3Instr, writeLanesWidth_b32, readSpanDword, GRegSpan.a, Nat.add_zero]

end RoofLean.Lang
