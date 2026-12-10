/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.Refinement
public import OpLean.Lang.AsyncInstr

/-!
# Register frames of lowered statements (`OpLean.Compiler.IR.Frame`)

A syntactic write discipline `NoWr V S s` on lowered `GStmt`s (no instruction of `s` writes a
VGPR in `V` or an SGPR in `S`; no loop counter of `s` lies in `S`) and the frame theorems for the
two structured machine judgments:

* `bvGStmtWP_frame` — single wave (`BvGStmtWP`);
* `bvWgGStmtWP_frame` — workgroup (`BvWgGStmtWP`): every derivation can be strengthened so that
  the final state agrees with the initial one on `V` / `S` in every wave.

These are what lets the per-construct lemmas of the scalar lowering (whose machine relation
`HWgMatchesBv` only tracks the scalar tile VGPRs) be reused under the unified machine relation of
the IR, which tracks every VGPR `≥ 8` (`OpLean.Compiler.IR.Lockstep`).
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High

set_option linter.concreteInstances false
set_option linter.unusedSectionVars false

variable [OpLean.Lang.HwFp]

/-- **Syntactic write discipline** of a lowered statement. -/
def NoWr (V S : Nat → Prop) : GStmt → Prop
  | .seq a b => NoWr V S a ∧ NoWr V S b
  | .ifScalar _ _ t e => NoWr V S t ∧ NoWr V S e
  | .predSplit _ _ t e => NoWr V S t ∧ NoWr V S e
  | .forRange _ it _ _ b => ¬ S it ∧ NoWr V S b
  | .pingPong _ it _ _ p a b e => ¬ S it ∧ NoWr V S p ∧ NoWr V S a ∧ NoWr V S b ∧ NoWr V S e
  | .ctaGrid _ _ _ b => NoWr V S b
  | .call _ b => NoWr V S b
  | s => ∀ ins, compileAtomicInstr? s = some ins →
      (∀ r, V r → instrWritesVgpr ins r = false) ∧ (∀ x, S x → instrWritesSgpr ins x = false)

theorem NoWr.atomic {V S : Nat → Prop} {s : GStmt} {ins : Cdna3Instr}
    (hins : compileAtomicInstr? s = some ins) (h : NoWr V S s) :
    (∀ r, V r → instrWritesVgpr ins r = false) ∧ (∀ x, S x → instrWritesSgpr ins x = false) := by
  cases s <;> first | exact h ins hins | (simp [compileAtomicInstr?] at hins)

/-! Constructor lemmas for `NoWr` (used by the `nowr` tactic). -/

section NoWrLemmas

variable {V S : Nat → Prop}

theorem NoWr.seq_of {a b : GStmt} (ha : NoWr V S a) (hb : NoWr V S b) : NoWr V S (.seq a b) :=
  ⟨ha, hb⟩

theorem NoWr.ite_of {c : Prop} [Decidable c] {a b : GStmt} (ha : NoWr V S a) (hb : NoWr V S b) :
    NoWr V S (if c then a else b) := by
  split <;> assumption

theorem NoWr.forRange_of {tag : String} {it lim : Nat} {tr : GDimExpr} {b : GStmt} (hit : ¬ S it)
    (hb : NoWr V S b) : NoWr V S (.forRange tag it lim tr b) := ⟨hit, hb⟩

theorem NoWr.skip_of : NoWr V S .skip := fun ins h => by simp [compileAtomicInstr?] at h

theorem NoWr.barrier_of : NoWr V S .barrier := fun ins h => by
  simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h; exact ⟨fun _ _ => rfl, fun _ _ => rfl⟩

theorem NoWr.letScalar_of {dst a b : Nat} {op : GScalarOp} (hS : ¬ S dst) :
    NoWr V S (.letScalar dst op a b) := fun ins h => by
  cases op <;> simp only [compileAtomicInstr?, Option.some.injEq] at h <;> subst h <;>
    refine ⟨fun r _ => rfl, fun x hx => ?_⟩ <;>
    simp only [instrWritesSgpr, beq_eq_false_iff_ne, ne_eq] <;>
    first | rfl | (intro hx'; exact hS (hx' ▸ hx))

theorem NoWr.valuOp_of {b c : Nat} {op : GValuOp} {srcs : List GValuSrc} {f : Nat}
    (hV : ∀ r, V r → r ≠ b) : NoWr V S (.valuOp ⟨.vgpr, b, c⟩ op srcs f) :=
  fun ins h => by
    simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h
    refine ⟨fun r hr => ?_, fun x _ => rfl⟩
    have := hV r hr
    simp only [instrWritesVgpr, spanWritesReg]; simp; omega

theorem NoWr.valu_of {b c : Nat} {op : GValuOp} {srcs : List GRegSpan} {f : Nat}
    (hV : ∀ r, V r → r ≠ b) : NoWr V S (.valu ⟨.vgpr, b, c⟩ op srcs f) :=
  fun ins h => by
    simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h
    refine ⟨fun r hr => ?_, fun x _ => rfl⟩
    have := hV r hr
    simp only [instrWritesVgpr, spanWritesReg]; simp; omega

theorem NoWr.ldsRead_of {b c a o : Nat} {e : GSwizzle} {x : Nat}
    (hV : ∀ r, V r → r ≠ b) : NoWr V S (.ldsRead ⟨.vgpr, b, c⟩ a o .b32 e x) :=
  fun ins h => by
    simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h
    refine ⟨fun r hr => ?_, fun x _ => rfl⟩
    have := hV r hr
    simp only [instrWritesVgpr, spanWritesReg, GWidth.dwords]; simp; omega

theorem NoWr.globalLoad_of {b c va sa o : Nat} {e x : Nat}
    (hV : ∀ r, V r → r ≠ b) :
    NoWr V S (.globalLoad ⟨.vgpr, b, c⟩ va sa o .b32 e x) :=
  fun ins h => by
    simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h
    refine ⟨fun r hr => ?_, fun x _ => rfl⟩
    have := hV r hr
    simp only [instrWritesVgpr, spanWritesReg, GWidth.dwords]; simp; omega

theorem NoWr.ldsWrite_of {a o : Nat} {sp : GRegSpan} {w : GWidth} {e : GSwizzle} {x : Nat} :
    NoWr V S (.ldsWrite a sp o w e x) :=
  fun ins h => by
    simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h
    exact ⟨fun _ _ => rfl, fun _ _ => rfl⟩

theorem NoWr.globalStore_of {va sa o : Nat} {sp : GRegSpan} {w : GWidth} {e x : Nat} :
    NoWr V S (.globalStore sp va sa o w e x) :=
  fun ins h => by
    simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h
    exact ⟨fun _ _ => rfl, fun _ _ => rfl⟩

end NoWrLemmas

/-- Structural decomposition of a `NoWr` goal into register side conditions. -/
macro "nowr" : tactic => `(tactic| repeat' (first
  | exact NoWr.skip_of
  | exact NoWr.barrier_of
  | exact NoWr.ldsWrite_of
  | exact NoWr.globalStore_of
  | refine NoWr.seq_of ?_ ?_
  | refine NoWr.ite_of ?_ ?_
  | refine NoWr.forRange_of ?_ ?_
  | refine NoWr.letScalar_of ?_
  | refine NoWr.valuOp_of ?_
  | refine NoWr.valu_of ?_
  | refine NoWr.ldsRead_of ?_
  | refine NoWr.globalLoad_of ?_))

section Frames

variable {W : Nat}

/-- Frame of a single wave on `V` / `S`. -/
def WvFrame (V S : Nat → Prop) (a b : BvWaveState W) : Prop :=
  (∀ l r, V r → b.vgprs l r = a.vgprs l r) ∧ (∀ x, S x → b.sgprs x = a.sgprs x)

theorem WvFrame.refl {V S : Nat → Prop} (a : BvWaveState W) : WvFrame V S a a :=
  ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩

theorem WvFrame.trans {V S : Nat → Prop} {a b c : BvWaveState W} (h1 : WvFrame V S a b)
    (h2 : WvFrame V S b c) : WvFrame V S a c :=
  ⟨fun l r hr => (h2.1 l r hr).trans (h1.1 l r hr), fun x hx => (h2.2 x hx).trans (h1.2 x hx)⟩

theorem WvFrame.scc_left {V S : Nat → Prop} {a b : BvWaveState W} (c : Bool)
    (h : WvFrame V S { a with scc := c } b) : WvFrame V S a b := h

theorem WvFrame.scc_right {V S : Nat → Prop} {a b : BvWaveState W} (c : Bool)
    (h : WvFrame V S a b) : WvFrame V S a { b with scc := c } := h

theorem WvFrame.exec {V S : Nat → Prop} {ins : Cdna3Instr} (a : BvWaveState W)
    (hv : ∀ r, V r → instrWritesVgpr ins r = false) (hs : ∀ x, S x → instrWritesSgpr ins x = false) :
    WvFrame V S a (execBvInstr ins a) :=
  ⟨fun l r hr => execBvInstr_vgprs_frame ins a l r (hv r hr),
   fun x hx => execBvInstr_sgprs_frame ins a x (hs x hx)⟩

theorem WvFrame.bump {V S : Nat → Prop} {it : Nat} (hit : ¬ S it) (a : BvWaveState W) :
    WvFrame V S a (execBvInstr (.sAddImm1U32 it it) a) :=
  WvFrame.exec a (fun _ _ => rfl) (fun x hx => by
    have : x ≠ it := fun h => hit (h ▸ hx)
    simp [instrWritesSgpr, this])

/-- **Single-wave frame theorem.** -/
theorem bvGStmtWP_frame {V S : Nat → Prop} {s : GStmt} {st : BvWaveState W}
    {Q : BvWaveState W → Prop} (h : BvGStmtWP s st Q) (hn : NoWr V S s) :
    BvGStmtWP s st (fun st' => Q st' ∧ WvFrame V S st st') := by
  induction h with
  | skip st hq => exact .skip st ⟨hq, .refl _⟩
  | comment tag st hq => exact .comment tag st ⟨hq, .refl _⟩
  | waitVm k st hq => exact .waitVm k st ⟨hq, .refl _⟩
  | waitLgkm k st hq => exact .waitLgkm k st ⟨hq, .refl _⟩
  | waitBoth vm lg st hq => exact .waitBoth vm lg st ⟨hq, .refl _⟩
  | waitVs k st hq => exact .waitVs k st ⟨hq, .refl _⟩
  | barrier st hq => exact .barrier st ⟨hq, .refl _⟩
  | atomic st hop hins hq =>
      obtain ⟨hv, hs⟩ := NoWr.atomic hins hn
      exact .atomic st hop hins ⟨hq, .exec st hv hs⟩
  | mono _ hPQ ih => exact .mono (ih hn) (fun _ ⟨hp, hf⟩ => ⟨hPQ _ hp, hf⟩)
  | seq P Q _ _ ih1 ih2 =>
      exact .seq (fun x => P x ∧ WvFrame V S _ x) _ (ih1 hn.1)
        (fun st1 ⟨hp, hf⟩ => .mono (ih2 st1 hp hn.2) (fun _ ⟨hq, hf2⟩ => ⟨hq, hf.trans hf2⟩))
  | ctaGrid _ ih => exact .ctaGrid (ih hn)
  | call _ ih => exact .call (ih hn)
  | ifScalar_true hc _ ih =>
      exact .ifScalar_true hc (.mono (ih hn.1) (fun _ ⟨hq, hf⟩ => ⟨hq, WvFrame.scc_left _ hf⟩))
  | ifScalar_false hc _ ih =>
      exact .ifScalar_false hc (.mono (ih hn.2) (fun _ ⟨hq, hf⟩ => ⟨hq, WvFrame.scc_left _ hf⟩))
  | predSplit_true hc _ ih =>
      exact .predSplit_true hc (.mono (ih hn.1) (fun _ ⟨hq, hf⟩ => ⟨hq, WvFrame.scc_left _ hf⟩))
  | predSplit_false hc _ ih =>
      exact .predSplit_false hc (.mono (ih hn.2) (fun _ ⟨hq, hf⟩ => ⟨hq, WvFrame.scc_left _ hf⟩))
  | @forRange tag iter lim trips body Inv n st₀ Q h0 hlt _ hend ih =>
      refine .forRange (fun i x => Inv i x ∧ WvFrame V S st₀ x) n ⟨h0, .refl _⟩
        (fun i hi x hx => hlt i hi x hx.1)
        (fun i hi x hx => .mono (ih i hi x hx.1 hn.2) (fun y ⟨hy, hfy⟩ =>
          ⟨hy, hx.2.trans ((WvFrame.scc_left _ hfy).trans (.bump hn.1 y))⟩))
        (fun x hx => ⟨(hend x hx.1).1, (hend x hx.1).2, WvFrame.scc_right _ hx.2⟩)
  | @pingPong tag iter lim halfTrips prolog p0 p1 epilog Inv Mid n st₀ Q _ hlt _ _ hend _
      ihP ih0 ih1 ihE =>
      obtain ⟨hit, hnP, hn0, hn1, hnE⟩ := hn
      refine .pingPong (fun i x => Inv i x ∧ WvFrame V S st₀ x)
        (fun i x => Mid i x ∧ WvFrame V S st₀ x) n (ihP hnP)
        (fun i hi x hx => hlt i hi x hx.1)
        (fun i hi x hx => .mono (ih0 i hi x hx.1 hn0) (fun y ⟨hy, hfy⟩ =>
          ⟨hy, hx.2.trans (WvFrame.scc_left _ hfy)⟩))
        (fun i hi x y hx hy => .mono (ih1 i hi x y hx.1 hy.1 hn1) (fun z ⟨hz, hfz⟩ =>
          ⟨hz, hy.2.trans (hfz.trans (.bump hit z))⟩))
        (fun x hx => hend x hx.1)
        (fun x hx => .mono (ihE x hx.1 hnE) (fun y ⟨hy, hfy⟩ =>
          ⟨hy, hx.2.trans (WvFrame.scc_left _ hfy)⟩))

/-- A single-wave derivation has a final state. -/
theorem bvGStmtWP_exists {s : GStmt} {st : BvWaveState W} {Q : BvWaveState W → Prop}
    (h : BvGStmtWP s st Q) : ∃ st', Q st' := by
  induction h with
  | skip st hq => exact ⟨_, hq⟩
  | comment _ st hq => exact ⟨_, hq⟩
  | waitVm _ st hq => exact ⟨_, hq⟩
  | waitLgkm _ st hq => exact ⟨_, hq⟩
  | waitBoth _ _ st hq => exact ⟨_, hq⟩
  | waitVs _ st hq => exact ⟨_, hq⟩
  | barrier st hq => exact ⟨_, hq⟩
  | atomic st _ _ hq => exact ⟨_, hq⟩
  | mono _ hPQ ih => obtain ⟨x, hx⟩ := ih; exact ⟨x, hPQ x hx⟩
  | seq P Q _ _ ih1 ih2 => obtain ⟨x, hx⟩ := ih1; exact ih2 x hx
  | ctaGrid _ ih => exact ih
  | call _ ih => exact ih
  | ifScalar_true _ _ ih => exact ih
  | ifScalar_false _ _ ih => exact ih
  | predSplit_true _ _ ih => exact ih
  | predSplit_false _ _ ih => exact ih
  | @forRange tag iter lim trips body Inv n st₀ Q h0 _ _ hend ih =>
      have hall : ∀ i ≤ n, ∃ x, Inv i x := by
        intro i
        induction i with
        | zero => exact fun _ => ⟨_, h0⟩
        | succ i ihi =>
            intro hi
            obtain ⟨x, hx⟩ := ihi (by omega)
            obtain ⟨y, hy⟩ := ih i (by omega) x hx
            exact ⟨_, hy⟩
      obtain ⟨x, hx⟩ := hall n le_rfl
      exact ⟨_, (hend x hx).2⟩
  | @pingPong tag iter lim halfTrips prolog p0 p1 epilog Inv Mid n st₀ Q _ _ _ _ _ _
      ihP ih0 ih1 ihE =>
      have hall : ∀ i ≤ n, ∃ x, Inv i x := by
        intro i
        induction i with
        | zero => exact fun _ => ihP
        | succ i ihi =>
            intro hi
            obtain ⟨x, hx⟩ := ihi (by omega)
            obtain ⟨y, hy⟩ := ih0 i (by omega) x hx
            obtain ⟨z, hz⟩ := ih1 i (by omega) x y hx hy
            exact ⟨_, hz⟩
      obtain ⟨x, hx⟩ := hall n le_rfl
      exact ihE x hx

end Frames

section WgFrames

variable {NW W : Nat}

/-- Frame of a workgroup on `V` / `S` (every wave). -/
def WgFrame (V S : Nat → Prop) (a b : BvWorkgroupState NW W) : Prop :=
  ∀ w, (∀ l r, V r → (b.waves w).vgprs l r = (a.waves w).vgprs l r) ∧
    (∀ x, S x → (b.waves w).sgprs x = (a.waves w).sgprs x)

theorem WgFrame.refl {V S : Nat → Prop} (a : BvWorkgroupState NW W) : WgFrame V S a a :=
  fun _ => ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩

theorem WgFrame.trans {V S : Nat → Prop} {a b c : BvWorkgroupState NW W} (h1 : WgFrame V S a b)
    (h2 : WgFrame V S b c) : WgFrame V S a c :=
  fun w => ⟨fun l r hr => ((h2 w).1 l r hr).trans ((h1 w).1 l r hr),
    fun x hx => ((h2 w).2 x hx).trans ((h1 w).2 x hx)⟩

theorem WgFrame.scc_left {V S : Nat → Prop} {a b : BvWorkgroupState NW W} (c : Bool)
    (h : WgFrame V S (setAllWavesScc a c) b) : WgFrame V S a b := h

theorem WgFrame.scc_right {V S : Nat → Prop} {a b : BvWorkgroupState NW W} (c : Bool)
    (h : WgFrame V S a b) : WgFrame V S a (setAllWavesScc b c) := h

theorem WgFrame.bump {V S : Nat → Prop} {it : Nat} (hit : ¬ S it) (a : BvWorkgroupState NW W) :
    WgFrame V S a (bumpAllWavesIter a it) := fun w =>
  ⟨fun _ _ _ => rfl, fun x hx => by
    have : x ≠ it := fun h => hit (h ▸ hx)
    simp [bumpAllWavesIter, bvSetIdx_of_ne _ _ this]⟩

/-- **Workgroup frame theorem**: a lowered statement respecting `NoWr V S` leaves `V` / `S`
unchanged in every wave, along every derivation. -/
theorem bvWgGStmtWP_frame {V S : Nat → Prop} {s : GStmt} {st : BvWorkgroupState NW W}
    {Q : BvWorkgroupState NW W → Prop} (h : BvWgGStmtWP s st Q) (hn : NoWr V S s) :
    BvWgGStmtWP s st (fun st' => Q st' ∧ WgFrame V S st st') := by
  induction h with
  | skip st hq => exact .skip st ⟨hq, .refl _⟩
  | comment tag st hq => exact .comment tag st ⟨hq, .refl _⟩
  | waitVm k st hq => exact .waitVm k st ⟨hq, .refl _⟩
  | waitLgkm k st hq => exact .waitLgkm k st ⟨hq, .refl _⟩
  | waitBoth vm lg st hq => exact .waitBoth vm lg st ⟨hq, .refl _⟩
  | waitVs k st hq => exact .waitVs k st ⟨hq, .refl _⟩
  | barrier st hq => exact .barrier st ⟨hq, .refl _⟩
  | readOnlyAtomic st P hop hins hW hQ =>
      refine .readOnlyAtomic st (fun w ws => P w ws ∧ WvFrame V S (waveView st w) ws) hop hins
        (fun w => .mono (bvGStmtWP_frame (hW w) hn)
          (fun ws ⟨⟨hp, hh, hl⟩, hf⟩ => ⟨⟨hp, hf⟩, hh, hl⟩))
        (fun stepOut hP hH hL => ⟨hQ stepOut (fun w => (hP w).1) hH hL,
          fun w => ⟨fun l r hr => (hP w).2.1 l r hr, fun x hx => (hP w).2.2 x hx⟩⟩)
  | ldsWriteAtomic st Owned privOut ldsOut hop hins hdisj hW hQ =>
      have hPriv : ∀ w, (∀ l r, V r → (privOut w).vgprs l r = (st.waves w).vgprs l r) ∧
          (∀ x, S x → (privOut w).sgprs x = (st.waves w).sgprs x) := by
        intro w
        obtain ⟨ws, ⟨_, _, hp, _⟩, hf⟩ :=
          bvGStmtWP_exists (bvGStmtWP_frame (hW w st.lds (fun _ _ => rfl)) hn)
        rw [← hp]
        exact ⟨fun l r hr => hf.1 l r hr, fun x hx => hf.2 x hx⟩
      exact .ldsWriteAtomic st Owned privOut ldsOut hop hins hdisj hW
        (fun outLds h1 h2 => ⟨hQ outLds h1 h2, hPriv⟩)
  | hbmWriteAtomic st Owned privOut hbmOut hop hins hdisj hW hQ =>
      have hPriv : ∀ w, (∀ l r, V r → (privOut w).vgprs l r = (st.waves w).vgprs l r) ∧
          (∀ x, S x → (privOut w).sgprs x = (st.waves w).sgprs x) := by
        intro w
        obtain ⟨ws, ⟨_, _, hp, _⟩, hf⟩ :=
          bvGStmtWP_exists (bvGStmtWP_frame (hW w st.hbm (fun _ _ => rfl)) hn)
        rw [← hp]
        exact ⟨fun l r hr => hf.1 l r hr, fun x hx => hf.2 x hx⟩
      exact .hbmWriteAtomic st Owned privOut hbmOut hop hins hdisj hW
        (fun outHbm h1 h2 => ⟨hQ outHbm h1 h2, hPriv⟩)
  | mono _ hPQ ih => exact .mono (ih hn) (fun _ ⟨hp, hf⟩ => ⟨hPQ _ hp, hf⟩)
  | seq P Q _ _ ih1 ih2 =>
      exact .seq (fun x => P x ∧ WgFrame V S _ x) _ (ih1 hn.1)
        (fun st1 ⟨hp, hf⟩ => .mono (ih2 st1 hp hn.2) (fun _ ⟨hq, hf2⟩ => ⟨hq, hf.trans hf2⟩))
  | ctaGrid _ ih => exact .ctaGrid (ih hn)
  | call _ ih => exact .call (ih hn)
  | ifScalar_true hc _ ih =>
      exact .ifScalar_true hc (.mono (ih hn.1) (fun _ ⟨hq, hf⟩ => ⟨hq, WgFrame.scc_left _ hf⟩))
  | ifScalar_false hc _ ih =>
      exact .ifScalar_false hc (.mono (ih hn.2) (fun _ ⟨hq, hf⟩ => ⟨hq, WgFrame.scc_left _ hf⟩))
  | @forRange tag iter lim trips body Inv n st₀ Q h0 hlt _ hend ih =>
      refine .forRange (fun i x => Inv i x ∧ WgFrame V S st₀ x) n ⟨h0, .refl _⟩
        (fun i hi x hx => hlt i hi x hx.1)
        (fun i hi x hx => .mono (ih i hi x hx.1 hn.2) (fun y ⟨hy, hfy⟩ =>
          ⟨hy, hx.2.trans ((WgFrame.scc_left _ hfy).trans (.bump hn.1 y))⟩))
        (fun x hx => ⟨(hend x hx.1).1, (hend x hx.1).2, WgFrame.scc_right _ hx.2⟩)
  | @pingPong tag iter lim halfTrips prolog p0 p1 epilog Inv Mid n st₀ Q _ hlt _ _ hend _
      ihP ih0 ih1 ihE =>
      obtain ⟨hit, hnP, hn0, hn1, hnE⟩ := hn
      refine .pingPong (fun i x => Inv i x ∧ WgFrame V S st₀ x)
        (fun i x => Mid i x ∧ WgFrame V S st₀ x) n (ihP hnP)
        (fun i hi x hx => hlt i hi x hx.1)
        (fun i hi x hx => .mono (ih0 i hi x hx.1 hn0) (fun y ⟨hy, hfy⟩ =>
          ⟨hy, hx.2.trans (WgFrame.scc_left _ hfy)⟩))
        (fun i hi x y hx hy => .mono (ih1 i hi x y hx.1 hy.1 hn1) (fun z ⟨hz, hfz⟩ =>
          ⟨hz, hy.2.trans (hfz.trans (.bump hit z))⟩))
        (fun x hx => hend x hx.1)
        (fun x hx => .mono (ihE x hx.1 hnE) (fun y ⟨hy, hfy⟩ =>
          ⟨hy, hx.2.trans (WgFrame.scc_left _ hfy)⟩))

end WgFrames

end OpLean.Compiler.IR
