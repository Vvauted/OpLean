/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.GateStruct

/-!
# Compiled-CFG gates of the in-flight theorems for every elaborated program (`OpLean.Tile.GateCfg`)

D4, task 2 (structural part): the program-level side conditions of `GKernel.inflightCheck` other
than the cross-barrier / WGP-coherence analyses hold for every well-typed elaborated program that fits
`gfx1100` (`Fits`) and lies in the fragment `MixFrag`, without evaluating them:

* `progInflightWf (compileKernel (lowerHKernel hk))` (block control well-formedness and register
  frame well-formedness of every compiled instruction),
* `(compileKernel (lowerHKernel hk)).ctrlPure` and the body control purity
  `(lowerHKernel hk).body.checkAll instrCtrlPure _`,
* the launch conjunct `launchOk`,

so that `(lowerHKernel hk).inflightCheck p.waves 32` reduces to `wgpOk && crossOk` of the compiled
program (`inflightCheck_of_elab_iff`), and `cfgAsyncCheckG` to `asyncCheckG`.

Generic part (any `GKernel`): every block of `compileKernel k` is control-well-formed
(`ctrlWf_compileKernel`), and every instruction of `compileKernel k` satisfies a predicate `P` as soon
as the compiled atomic instructions of the body do (`GStmt.checkAll P`) and `P` holds on the
control / wait instructions the compiler inserts (`instrs_compileKernel`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## Instructions of the compiled program -/

/-- A predicate holding on every control and wait instruction the compiler emits. -/
def CtrlInstrsOk (P : Cdna3Instr → Bool) : Prop :=
  P .sNop = true ∧ P .sEndpgm = true ∧ P .sBarrier = true ∧ (∀ t, P (.sBranch t) = true) ∧
    (∀ t, P (.sCbranchScc1 t) = true) ∧ (∀ c, P (.sCmpLgZeroU32 c) = true) ∧
    (∀ i j, P (.sCmpLtU32 i j) = true) ∧ (∀ i j, P (.sAddImm1U32 i j) = true) ∧
    (∀ a b, P (.sWaitcnt a b) = true) ∧ (∀ k, P (.sWaitcntVscnt k) = true)

theorem atomic_ok {P : Cdna3Instr → Bool} (hc : CtrlInstrsOk P) (s : GStmt)
    (h : s.checkAll P (fun _ => true) = true) : P ((compileAtomicInstr? s).getD .sNop) = true := by
  obtain ⟨h1, -, h3, -, -, -, -, -, h9, h10⟩ := hc
  cases s with
  | letScalar dst op src0 src1 => cases op <;> simpa [GStmt.checkAll, compileAtomicInstr?] using h
  | waitVm k => simp [compileAtomicInstr?, h9]
  | waitLgkm k => simp [compileAtomicInstr?, h9]
  | waitBoth a b => simp [compileAtomicInstr?, h9]
  | waitVs k => simp [compileAtomicInstr?, h10]
  | «barrier» => simp [compileAtomicInstr?, h3]
  | _ => simp_all [GStmt.checkAll, compileAtomicInstr?]

theorem instrs_compileStmtAux {P : Cdna3Instr → Bool} (hc : CtrlInstrsOk P) :
    ∀ (s : GStmt) (base exitId : Nat), s.checkAll P (fun _ => true) = true →
      ∀ b ∈ compileStmtAux base exitId s, ∀ i ∈ b.instrs, P i = true := by
  have hc' := hc
  obtain ⟨h1, -, -, h4, h5, h6, h7, h8, -, -⟩ := hc'
  intro s
  induction s with
  | «skip» => intro base exitId _ b hb i hi; simp [compileStmtAux] at hb; subst hb; simp at hi
              rcases hi with rfl | rfl <;> simp [h1, h4]
  | comment => intro base exitId _ b hb i hi; simp [compileStmtAux] at hb; subst hb; simp at hi
               rcases hi with rfl | rfl <;> simp [h1, h4]
  | «seq» a c iha ihc =>
      intro base exitId h b hb i hi
      simp only [GStmt.checkAll_seq, Bool.and_eq_true] at h
      simp only [compileStmtAux, List.mem_append] at hb
      rcases hb with hb | hb
      · exact iha _ _ h.1 b hb i hi
      · exact ihc _ _ h.2 b hb i hi
  | ifScalar tag c t e iht ihe =>
      intro base exitId h b hb i hi
      simp only [GStmt.checkAll_ifScalar, Bool.and_eq_true] at h
      simp only [compileStmtAux, List.mem_cons, List.mem_append] at hb
      rcases hb with rfl | hb | hb
      · simp at hi; rcases hi with rfl | rfl | rfl <;> simp [h4, h5, h6]
      · exact iht _ _ h.1 b hb i hi
      · exact ihe _ _ h.2 b hb i hi
  | predSplit tag c t e iht ihe =>
      intro base exitId h b hb i hi
      simp only [GStmt.checkAll_predSplit, Bool.and_eq_true] at h
      simp only [compileStmtAux, List.mem_cons, List.mem_append] at hb
      rcases hb with rfl | hb | hb
      · simp at hi; rcases hi with rfl | rfl | rfl <;> simp [h4, h5, h6]
      · exact iht _ _ h.1 b hb i hi
      · exact ihe _ _ h.2 b hb i hi
  | forRange tag iter lim trp bd ih =>
      intro base exitId h b hb i hi
      simp only [GStmt.checkAll_forRange, Bool.true_and] at h
      simp only [compileStmtAux, List.mem_cons, List.mem_append, List.mem_singleton, List.not_mem_nil, or_false] at hb
      rcases hb with rfl | hb | rfl
      · simp at hi; rcases hi with rfl | rfl | rfl <;> simp [h4, h5, h7]
      · exact ih _ _ h b hb i hi
      · simp at hi; rcases hi with rfl | rfl <;> simp [h4, h8]
  | pingPong tag iter lim ht p p0 p1 e ihp ih0 ih1 ihe =>
      intro base exitId h b hb i hi
      simp only [GStmt.checkAll_pingPong, Bool.true_and, Bool.and_eq_true] at h
      simp only [compileStmtAux, List.mem_append, List.mem_singleton] at hb
      rcases hb with ((((hb | rfl) | hb) | hb) | rfl) | hb
      · exact ihp _ _ h.1 b hb i hi
      · simp at hi; rcases hi with rfl | rfl | rfl <;> simp [h4, h5, h7]
      · exact ih0 _ _ h.2.1 b hb i hi
      · exact ih1 _ _ h.2.2.1 b hb i hi
      · simp at hi; rcases hi with rfl | rfl <;> simp [h4, h8]
      · exact ihe _ _ h.2.2.2 b hb i hi
  | ctaGrid tag n w bd ih =>
      intro base exitId h b hb i hi
      simp only [GStmt.checkAll_ctaGrid] at h
      simp only [compileStmtAux] at hb
      exact ih _ _ h b hb i hi
  | «call» nm bd ih =>
      intro base exitId h b hb i hi
      simp only [GStmt.checkAll_call] at h
      simp only [compileStmtAux] at hb
      exact ih _ _ h b hb i hi
  | _ =>
      intro base exitId h b hb i hi
      simp only [compileStmtAux, List.mem_singleton] at hb
      subst hb
      simp only [branchEnd, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hi
      rcases hi with rfl | rfl
      · exact atomic_ok hc _ h
      · exact h4 _

theorem instrs_compileKernel {P : Cdna3Instr → Bool} (hc : CtrlInstrsOk P) (k : GKernel)
    (h : k.body.checkAll P (fun _ => true) = true) :
    ∀ b ∈ (compileKernel k).blocks, ∀ i ∈ b.instrs, P i = true := by
  intro b hb i hi
  simp only [compileKernel, List.mem_append, List.mem_singleton] at hb
  rcases hb with hb | rfl
  · exact instrs_compileStmtAux hc _ _ _ h b hb i hi
  · simp at hi; subst hi; exact hc.2.1

/-! ## Control well-formedness of every compiled block -/

theorem atomic_not_ctrl (s : GStmt) :
    isCtrlInstr ((compileAtomicInstr? s).getD .sNop) = false ∧
      ctrlTarget? ((compileAtomicInstr? s).getD .sNop) = none := by
  cases s with
  | letScalar dst op src0 src1 => cases op <;> simp [compileAtomicInstr?, isCtrlInstr, ctrlTarget?]
  | _ => simp [compileAtomicInstr?, isCtrlInstr, ctrlTarget?]

theorem atomic_block_ctrlWf (base exitId : Nat) (lbl : String) (ins : Cdna3Instr)
    (h1 : isCtrlInstr ins = false) (h2 : ctrlTarget? ins = none) :
    Cdna3Block.ctrlWf { id := base, label := lbl, instrs := ins :: branchEnd exitId, succs := [exitId] } =
      true := by
  simp only [Cdna3Block.ctrlWf, branchEnd, List.dropWhile_cons, h1, h2, Bool.not_false, if_true,
    List.all_cons, List.all_nil, Bool.and_true, Bool.true_and]
  simp [isCtrlInstr, ctrlTarget?]

theorem ctrlWf_compileStmtAux : ∀ (s : GStmt) (base exitId : Nat),
    ∀ b ∈ compileStmtAux base exitId s, b.ctrlWf = true := by
  intro s
  induction s with
  | «seq» a c iha ihc =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_append] at hb
      rcases hb with hb | hb
      · exact iha _ _ b hb
      · exact ihc _ _ b hb
  | ifScalar tag c t e iht ihe =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_cons, List.mem_append] at hb
      rcases hb with rfl | hb | hb
      · simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
      · exact iht _ _ b hb
      · exact ihe _ _ b hb
  | predSplit tag c t e iht ihe =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_cons, List.mem_append] at hb
      rcases hb with rfl | hb | hb
      · simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
      · exact iht _ _ b hb
      · exact ihe _ _ b hb
  | forRange tag iter lim trp bd ih =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_cons, List.mem_append, List.mem_singleton, List.not_mem_nil, or_false] at hb
      rcases hb with rfl | hb | rfl
      · simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
      · exact ih _ _ b hb
      · simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
  | pingPong tag iter lim ht p p0 p1 e ihp ih0 ih1 ihe =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_append, List.mem_singleton] at hb
      rcases hb with ((((hb | rfl) | hb) | hb) | rfl) | hb
      · exact ihp _ _ b hb
      · simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
      · exact ih0 _ _ b hb
      · exact ih1 _ _ b hb
      · simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
      · exact ihe _ _ b hb
  | ctaGrid tag n w bd ih =>
      intro base exitId b hb
      simp only [compileStmtAux] at hb
      exact ih _ _ b hb
  | «call» nm bd ih =>
      intro base exitId b hb
      simp only [compileStmtAux] at hb
      exact ih _ _ b hb
  | «skip» =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_singleton] at hb; subst hb
      simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
  | comment =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_singleton] at hb; subst hb
      simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]
  | _ =>
      intro base exitId b hb
      simp only [compileStmtAux, List.mem_singleton] at hb
      subst hb
      exact atomic_block_ctrlWf _ _ _ _ (atomic_not_ctrl _).1 (atomic_not_ctrl _).2

theorem ctrlWf_compileKernel (k : GKernel) : ∀ b ∈ (compileKernel k).blocks, b.ctrlWf = true := by
  intro b hb
  simp only [compileKernel, List.mem_append, List.mem_singleton] at hb
  rcases hb with hb | rfl
  · exact ctrlWf_compileStmtAux _ _ _ b hb
  · simp [Cdna3Block.ctrlWf, isCtrlInstr, ctrlTarget?]

theorem ctrlInstrsOk_pcomb : CtrlInstrsOk pcomb := by
  refine ⟨rfl, rfl, rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ _ => rfl, fun _ _ => rfl,
    fun _ _ => rfl, fun _ => rfl⟩

/-- Generic: the body condition `checkAll pcomb` gives `progInflightWf` and control purity of the
compiled program (for a `gfx1100` kernel). -/
theorem progInflightWf_of_checkAll (k : GKernel) (harch : k.arch = "gfx1100")
    (h : k.body.checkAll pcomb (fun _ => true) = true) :
    progInflightWf (compileKernel k) = true ∧ (compileKernel k).ctrlPure = true ∧
      k.body.checkAll instrCtrlPure (fun _ => true) = true := by
  have hI := instrs_compileKernel ctrlInstrsOk_pcomb k h
  have hC := ctrlWf_compileKernel k
  have hA : (compileKernel k).arch = "gfx1100" := harch
  refine ⟨?_, ?_, ?_⟩
  · unfold progInflightWf
    rw [hA]
    simp only [List.all_eq_true, Bool.and_eq_true]
    intro b hb
    refine ⟨hC b hb, fun i hi => ?_⟩
    have := hI b hb i hi
    simp only [pcomb, Bool.and_eq_true] at this
    exact ⟨this.1.2, this.2⟩
  · unfold Cdna3Program.ctrlPure
    simp only [List.all_eq_true]
    intro b hb i hi
    have := hI b hb i hi
    simp only [pcomb, Bool.and_eq_true] at this
    exact this.1.1
  · exact GStmt.checkAll_mono (P := pcomb) (P' := instrCtrlPure) (Pit := fun _ => true)
      (Pit' := fun _ => true) (fun ins hins => by simp only [pcomb, Bool.and_eq_true] at hins; exact hins.1.1)
      (fun _ h => h) _ h

/-! ## The elaborated kernels -/

section Elab

variable {p : Prog} {hk : HKernel} (he : p.elab = some hk) (hW : WellTyped p) (hFit : Fits gfx1100 p)
  (hF : MixFrag p)
include he hW hFit hF

/-- **`progInflightWf`, compiled and body control purity, universally.** -/
theorem inflightStruct_of_elab :
    progInflightWf (compileKernel (lowerHKernel hk)) = true ∧
      (compileKernel (lowerHKernel hk)).ctrlPure = true ∧
      (lowerHKernel hk).body.checkAll instrCtrlPure (fun _ => true) = true := by
  have hA : (lowerHKernel hk).arch = "gfx1100" := by
    obtain ⟨c, bd, -, -, rfl⟩ := elab_inv he; rfl
  exact progInflightWf_of_checkAll _ hA (gok_lowerHKernel_elab he hW hFit hF).1.2.2.2.2.2

omit hW hFit hF in
/-- The launch conjunct of the in-flight check. -/
theorem launchOk_of_elab : (lowerHKernel hk).launchOk p.waves 32 = true := by
  obtain ⟨c, bd, -, -, rfl⟩ := elab_inv he
  simp [GKernel.launchOk, lowerHKernel, buildAbiConfig, ECtx.kernel, Nat.mul_comm]

/-- **The in-flight check of an elaborated kernel reduces to the cross-barrier and WGP analyses.** -/
theorem inflightCheck_of_elab (hWg : wgpOk (compileKernel (lowerHKernel hk)) = true)
    (hX : crossOk (compileKernel (lowerHKernel hk)) = true) :
    (lowerHKernel hk).inflightCheck p.waves 32 = true := by
  obtain ⟨hwf, hcp, hbp⟩ := inflightStruct_of_elab he hW hFit hF
  have hNW : 0 < p.waves := by
    obtain ⟨c, bd, hc, -, -⟩ := elab_inv he; have := (mkCtx_ok hc).waves; omega
  exact GKernel.inflightCheck_of hNW hcp hbp hwf hWg hX (launchOk_of_elab he)

theorem inflightCheck_of_elab_iff :
    (lowerHKernel hk).inflightCheck p.waves 32 =
      (wgpOk (compileKernel (lowerHKernel hk)) && crossOk (compileKernel (lowerHKernel hk))) := by
  obtain ⟨hwf, hcp, hbp⟩ := inflightStruct_of_elab he hW hFit hF
  have hNW : 2 ≤ p.waves := by
    obtain ⟨c, bd, hc, -, -⟩ := elab_inv he; exact (mkCtx_ok hc).waves
  have hL := launchOk_of_elab he
  have h1 : decide (p.waves = 1) = false := by simp; omega
  unfold GKernel.inflightCheck
  rw [hwf, hcp, hbp, hL, h1]
  simp; omega

/-- `cfgAsyncCheckG` of an elaborated kernel reduces to the IR-level `asyncCheckG`. -/
theorem cfgAsyncCheckG_of_elab [HwFp] : hk.cfgAsyncCheckG p.waves = hk.asyncCheckG p.waves := by
  obtain ⟨-, hcp, hbp⟩ := inflightStruct_of_elab he hW hFit hF
  simp [HKernel.cfgAsyncCheckG, hcp, hbp]

end Elab

end OpLean.TileLang
