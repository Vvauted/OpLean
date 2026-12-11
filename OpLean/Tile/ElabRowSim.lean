/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabRowLeaf
public import OpLean.Tile.ReduceLane

/-!
# Row elaboration: compositional simulation (`OpLean.Tile.ElabRowSim`)

* `rExpr_sim`: the code of a `WordExpr` computes, in its result register, the expression's value
  at every lane (`WordExpr.eval` at column `32 w + l`), writing only registers at or above its
  first temporary; the butterfly `tileReduce` realises `WordExpr.reduce` lane by lane.
* `sim_rLoad`, `sim_rStore`, `sim_rFill`, `sim_rMap`, `sim_rReduce`: the leaf statements preserve
  `RepR` (the `reduce` statement against the per-lane tile semantics).
* `rStmt_sim`: every elaborated statement simulates the tile semantics (`exec hwModel`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## Syntactic facts -/

theorem isRowFrag_spec {p : Prog} {f : Nat} (h : isRowFrag p f = true) :
    ∃ F, p.frags[f]? = some F ∧ F.rows = 1 ∧ F.cols = 32 * p.waves ∧ F.dt = .f32 := by
  unfold isRowFrag at h
  cases hF : p.frags[f]? with
  | none => rw [hF] at h; cases h
  | some F => rw [hF] at h; simp only [rowFragB, decide_eq_true_eq] at h; exact ⟨F, rfl, h⟩

theorem isLaneFrag_spec {p : Prog} {f : Nat} (h : isLaneFrag p f = true) :
    ∃ F, p.frags[f]? = some F ∧ F.rows = 1 ∧ (F.cols = 32 * p.waves ∨ F.cols = 1) ∧ F.dt = .f32 := by
  unfold isLaneFrag at h
  cases hF : p.frags[f]? with
  | none => rw [hF] at h; cases h
  | some F => rw [hF] at h; simp only [laneFragB, decide_eq_true_eq] at h; exact ⟨F, rfl, h⟩

theorem isRowFrag_lane {p : Prog} {f : Nat} (h : isRowFrag p f = true) : isLaneFrag p f = true := by
  obtain ⟨F, hF, h1, h2, h3⟩ := isRowFrag_spec h
  simp [isLaneFrag, hF, laneFragB, h1, h2, h3]

theorem isLaneFrag_lt {p : Prog} {f : Nat} (h : isLaneFrag p f = true) : f < p.frags.length := by
  obtain ⟨F, hF, -⟩ := isLaneFrag_spec h
  obtain ⟨hl, -⟩ := List.getElem?_eq_some_iff.1 hF
  exact hl

theorem getD_mem {α : Type} {l : List α} {k : Nat} {d x : α} (h : l.getD k d = x) (hx : x ≠ d) :
    x ∈ l := by
  rw [List.getD_eq_getElem?_getD] at h
  cases hk : l[k]? with
  | none => rw [hk] at h; exact absurd h.symm hx
  | some y => rw [hk] at h; simp only [Option.getD_some] at h; subst h; exact List.mem_of_getElem? hk

theorem cvt_f32 [HwFp] (x : Word) : hwModel.cvt .f32 .f32 x = x := rfl

theorem eval_cx1 (bx by_ : Nat) (I : Nat → Nat) : AExpr.eval { cx := 1 } bx by_ I = bx := by
  simp [AExpr.eval, wsum]

theorem eval_zero (bx by_ : Nat) (I : Nat → Nat) : AExpr.eval {} bx by_ I = 0 := by
  simp [AExpr.eval, wsum]

theorem eval_const (P : Nat → Nat) (n : Nat) : (Lin.const n).eval P = n := by
  simp [Lin.eval, Lin.const, wsum, Lin.wt]

theorem rStg_pow {NW : Nat} (h : 2 ^ Nat.log2 NW = NW) : 2 ^ rStg NW = 32 * NW := by
  have e : 32 * NW = 2 ^ (5 + Nat.log2 NW) := by rw [Nat.pow_add, h]
  simp only [rStg, e, Nat.log2_two_pow]

theorem rStg_pos {NW : Nat} (h : 2 ^ Nat.log2 NW = NW) : 1 ≤ rStg NW := by
  have e : 32 * NW = 2 ^ (5 + Nat.log2 NW) := by rw [Nat.pow_add, h]
  simp only [rStg, e, Nat.log2_two_pow]; omega

theorem run_seq [HwFp] (hk : HKernel) (NW : Nat) (a b : HStmt) (t : TState NW) :
    HStmt.run hk NW (.seq a b) t = (HStmt.run hk NW a t).bind (HStmt.run hk NW b) := rfl

/-- Without butterflies, the value of a word expression does not depend on the stage count. -/
theorem eval_noRed [HwFp] (I : Nat → Nat → Word) (P : Nat → Word) (s₁ s₂ : Nat) :
    ∀ (e : WordExpr), wNoRed e = true → ∀ j, e.eval s₁ I P j = e.eval s₂ I P j
  | .input _, _, _ => rfl
  | .un _ a, h, j => by simp only [wNoRed] at h; simp only [WordExpr.eval, eval_noRed I P s₁ s₂ a h j]
  | .bin _ a b, h, j => by
      simp only [wNoRed, Bool.and_eq_true] at h
      simp only [WordExpr.eval, eval_noRed I P s₁ s₂ a h.1 j, eval_noRed I P s₁ s₂ b h.2 j]
  | .fma a b c, h, j => by
      simp only [wNoRed, Bool.and_eq_true] at h
      simp only [WordExpr.eval, eval_noRed I P s₁ s₂ a h.1.1 j, eval_noRed I P s₁ s₂ b h.1.2 j,
        eval_noRed I P s₁ s₂ c h.2 j]
  | .reduce .., h, _ => by simp [wNoRed] at h
  | .cond _ a b, h, j => by
      simp only [wNoRed, Bool.and_eq_true] at h
      simp only [WordExpr.eval, eval_noRed I P s₁ s₂ a h.1 j, eval_noRed I P s₁ s₂ b h.2 j]

/-! ## Expression code -/

section Expr

variable [HwFp] {p : Prog} {E : Env}

/-- Values of the operands of a map on a `1 × C` tile. -/
def opI (E : Env) (st : BState) (ops : List Operand) : Nat → Nat → Word :=
  fun k j => opRead E st 0 j (ops.getD k (.lit 0))

/-- Register facts used by expression code: fragments, constants, scalars. -/
structure RegsOk (p : Prog) (E : Env) (nS : Nat) (st : BState)
    (regs : Fin p.waves → Fin 32 → Nat → BitVec 32) : Prop where
  frags : ∀ f T, isLaneFrag p f = true → st.fr f = some T →
    ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg f) = T 0 (32 * w.val + l.val)
  zero : ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg (zR p)) = 0#32
  negInf : ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg (nR p)) = 0xFF800000#32
  scal : ∀ q, q < nS → ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg (cR p q)) = E.L.scalars q

theorem RegsOk.frame {nS : Nat} {st : BState} {regs regs' : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : RegsOk p E nS st regs) (h' : ∀ w l i, i < sReg (tR p nS) → regs' w l i = regs w l i) :
    RegsOk p E nS st regs' where
  frags := fun f T hf hT w l => by
    rw [h' w l _ (sReg_lt (by have := isLaneFrag_lt hf; simp only [tR]; omega))]
    exact h.frags f T hf hT w l
  zero := fun w l => by rw [h' w l _ (sReg_lt (by simp only [zR, tR]; omega))]; exact h.zero w l
  negInf := fun w l => by rw [h' w l _ (sReg_lt (by simp only [nR, tR]; omega))]; exact h.negInf w l
  scal := fun q hq w l => by
    rw [h' w l _ (sReg_lt (by simp only [cR, tR]; omega))]; exact h.scal q hq w l

theorem RegsOk.fr_eq {nS : Nat} {st st' : BState} {regs : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : RegsOk p E nS st regs) (hfr : st'.fr = st.fr) : RegsOk p E nS st' regs :=
  ⟨fun f T hf hT => h.frags f T hf (by rw [← hfr]; exact hT), h.zero, h.negInf, h.scal⟩

/-- Updating one lane fragment and its register. -/
theorem RegsOk.upd {nS : Nat} {st st' : BState} {regs : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : RegsOk p E nS st regs) {f : Nat} (hf : isLaneFrag p f = true) (T : Tile)
    (hst : st'.fr = upd st.fr f (some T))
    (vals : Fin p.waves → Fin 32 → BitVec 32) (hv : ∀ w l, vals w l = T 0 (32 * w.val + l.val)) :
    RegsOk p E nS st' (setSReg regs f vals) where
  frags := fun f' T' hf' hT' w l => by
    rw [hst] at hT'
    by_cases he : f' = f
    · subst he
      simp only [upd_same, Option.some.injEq] at hT'
      subst hT'
      rw [setSReg_same]; exact hv w l
    · simp only [upd_ne _ _ he] at hT'
      rw [setSReg_ne _ _ _ _ (sReg_ne he)]; exact h.frags f' T' hf' hT' w l
  zero := fun w l => by
    rw [setSReg_ne _ _ _ _ (sReg_ne (by have := isLaneFrag_lt hf; simp only [zR]; omega))]
    exact h.zero w l
  negInf := fun w l => by
    rw [setSReg_ne _ _ _ _ (sReg_ne (by have := isLaneFrag_lt hf; simp only [nR]; omega))]
    exact h.negInf w l
  scal := fun q hq w l => by
    rw [setSReg_ne _ _ _ _ (sReg_ne (by have := isLaneFrag_lt hf; simp only [cR]; omega))]
    exact h.scal q hq w l

theorem rOperand_spec {nS : Nat} {ops : List Operand} {k r : Nat} {st : BState}
    {regs : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : rOperand p nS ops k = some r) (hready : ops.all (Operand.ready st) = true)
    (hR : RegsOk p E nS st regs) :
    r < tR p nS ∧ ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg r) = opI E st ops k (32 * w.val + l.val) := by
  unfold rOperand at h
  unfold opI
  generalize hop : ops.getD k (.lit 0) = op at h ⊢
  cases op with
  | fr f bc =>
      have hm := getD_mem hop (by simp)
      have hrd := List.all_eq_true.1 hready _ hm
      simp only [Operand.ready] at hrd
      obtain ⟨T, hT⟩ := Option.isSome_iff_exists.1 hrd
      simp only at h
      by_cases hf : isLaneFrag p f = true
      · rw [if_pos hf] at h; simp only [Option.some.injEq] at h; subst h
        refine ⟨by have := isLaneFrag_lt hf; simp only [tR]; omega, fun w l => ?_⟩
        rw [hR.frags f T hf hT w l]; simp [opRead, hT]
      · rw [if_neg hf] at h; cases h
  | scalar q =>
      simp only at h
      by_cases hq : q < nS
      · rw [if_pos hq] at h; cases h
        exact ⟨by simp only [cR, tR]; omega, fun w l => by rw [hR.scal q hq w l]; rfl⟩
      · rw [if_neg hq] at h; cases h
  | lit x =>
      simp only at h
      by_cases hx : x = 0#32
      · rw [if_pos hx] at h; cases h
        exact ⟨by simp only [zR, tR]; omega, fun w l => by rw [hR.zero w l, hx]; rfl⟩
      · rw [if_neg hx] at h
        by_cases hx' : x = 0xFF800000#32
        · rw [if_pos hx'] at h; cases h
          exact ⟨by simp only [nR, tR]; omega, fun w l => by rw [hR.negInf w l, hx']; rfl⟩
        · rw [if_neg hx'] at h; cases h

theorem evalHMapWord_un' (op : WordUnOp) (x : BitVec 32) :
    evalHMapWord (wordUnOpToHMapOp op) x x x = op.eval x := by cases op <;> rfl

theorem evalHMapWord_bin' (op : WordBinOp) (a b : BitVec 32) :
    evalHMapWord (wordBinOpToHMapOp op) a b b = op.eval a b := by cases op <;> rfl

/-- Effect of expression code on an IR state. -/
structure ExprPost (p : Prog) (nx r n' : Nat) (t t' : TState p.waves) : Prop where
  hbm : t'.hbm = t.hbm
  wgX : t'.wgX = t.wgX
  wgY : t'.wgY = t.wgY
  ptrs : t'.ptrs = t.ptrs
  u32s : t'.u32s = t.u32s
  low : ∀ w l i, i < sReg nx → t'.regs w l i = t.regs w l i
  rlt : r < n'
  mono : nx ≤ n'

/-- Butterfly of the IR reduction input of a register holding `g (32 w + l)` in every lane. -/
theorem reduce_lane (hpow : 2 ^ rStg p.waves = 32 * p.waves) (h1 : 1 ≤ rStg p.waves)
    (t : TState p.waves) (src : Nat) (g : Nat → Word)
    (hg : ∀ (w : Fin p.waves) (l : Fin 32), t.regs w l (sReg src) = g (32 * w.val + l.val))
    (kind : HReduceKind) (w : Fin p.waves) (l : Fin 32) :
    butterflyTree kind (wgReduceInput t src) (max 1 (rStg p.waves)) (w.val * 32 + l.val) =
      butterflyTree kind g (rStg p.waves) (32 * w.val + l.val) := by
  have hmax : max 1 (rStg p.waves) = rStg p.waves := by omega
  rw [hmax, show w.val * 32 + l.val = 32 * w.val + l.val by ring]
  apply butterflyTree_congr_lt
  · intro x hx
    rw [hpow] at hx
    have hxw : x / 32 < p.waves := by omega
    unfold wgReduceInput
    rw [dif_pos hxw]
    simp only [TState.tregs]
    rw [hg ⟨x / 32, hxw⟩ ⟨x % 32, Nat.mod_lt _ (by omega)⟩]
    congr 1
    simp only
    omega
  · rw [hpow]; have := w.isLt; have := l.isLt; omega

/-- **Simulation of expression code**: the result register holds the expression's value at every
lane. -/
theorem rExpr_sim (hk : HKernel) (hNW : 2 ≤ p.waves) (hpow : 2 ^ rStg p.waves = 32 * p.waves)
    (h1 : 1 ≤ rStg p.waves) {nS : Nat} {ops : List Operand} {st : BState}
    (hready : ops.all (Operand.ready st) = true) :
    ∀ (e : WordExpr) (nx : Nat) (s : HStmt) (r n' : Nat),
      rExpr p nS (rStg p.waves) ops nx e = some (s, r, n') → tR p nS ≤ nx →
      ∀ t : TState p.waves, RegsOk p E nS st t.regs →
      ∃ t', HStmt.run hk p.waves s t = some t' ∧ ExprPost p nx r n' t t' ∧
        ∀ (w : Fin p.waves) (l : Fin 32),
          t'.regs w l (sReg r) = e.eval (rStg p.waves) (opI E st ops) E.L.scalars (32 * w.val + l.val) := by
  intro e
  induction e with
  | input k =>
      intro nx s r n' h hnx t hR
      simp only [rExpr, Option.map_eq_some_iff] at h
      obtain ⟨r', hr', he⟩ := h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨hlt, hv⟩ := rOperand_spec hr' hready hR
      exact ⟨t, rfl, ⟨rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, by omega, le_rfl⟩, fun w l => hv w l⟩
  | un op a iha =>
      intro nx s r n' h hnx t hR
      simp only [rExpr] at h
      cases ha : rExpr p nS (rStg p.waves) ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
          refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_tileMap hk hNW], ?_, fun w l => ?_⟩
          · refine ⟨hP1.hbm, hP1.wgX, hP1.wgY, hP1.ptrs, hP1.u32s, fun w l i hi => ?_, by omega,
              by have := hP1.mono; omega⟩
            dsimp only
            rw [setSReg_ne _ _ _ _ (by have := hP1.mono; simp only [sReg] at hi ⊢; omega)]
            exact hP1.low w l i hi
          · dsimp only
            simp only [setSReg_same, List.getElem?_cons_zero, List.getElem?_cons_succ,
              List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
            rw [hv1 w l, evalHMapWord_un']
            rfl
  | bin op a b iha ihb =>
      intro nx s r n' h hnx t hR
      simp only [rExpr] at h
      cases ha : rExpr p nS (rStg p.waves) ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only at h
          cases hb : rExpr p nS (rStg p.waves) ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h
              simp only [Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, rfl, rfl⟩ := h
              obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
              have hR1 : RegsOk p E nS st t1.regs :=
                hR.frame fun w l i hi => hP1.low w l i (by simp only [sReg] at hi ⊢; omega)
              obtain ⟨t2, e2, hP2, hv2⟩ := ihb n1 sb rb n2 hb (by have := hP1.mono; omega) t1 hR1
              refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_seq, e2, Option.bind_some,
                run_tileMap hk hNW], ?_, fun w l => ?_⟩
              · refine ⟨hP2.hbm.trans hP1.hbm, hP2.wgX.trans hP1.wgX,
                  hP2.wgY.trans hP1.wgY, hP2.ptrs.trans hP1.ptrs, hP2.u32s.trans hP1.u32s,
                  fun w l i hi => ?_, by omega, by have := hP1.mono; have := hP2.mono; omega⟩
                dsimp only
                have := hP1.mono; have := hP2.mono
                rw [setSReg_ne _ _ _ _ (by simp only [sReg] at hi ⊢; omega),
                  hP2.low w l i (by simp only [sReg] at hi ⊢; omega)]
                exact hP1.low w l i hi
              · dsimp only
                simp only [setSReg_same, List.getElem?_cons_zero, List.getElem?_cons_succ,
                  List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
                rw [hP2.low w l _ (sReg_lt hP1.rlt), hv1 w l, hv2 w l, evalHMapWord_bin']
                rfl
  | fma a b c iha ihb ihc =>
      intro nx s r n' h hnx t hR
      simp only [rExpr] at h
      cases ha : rExpr p nS (rStg p.waves) ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only at h
          cases hb : rExpr p nS (rStg p.waves) ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h
              simp only at h
              cases hc : rExpr p nS (rStg p.waves) ops n2 c with
              | none => rw [hc] at h; cases h
              | some z =>
                  obtain ⟨sc, rc, n3⟩ := z
                  rw [hc] at h
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, rfl, rfl⟩ := h
                  obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
                  have hR1 : RegsOk p E nS st t1.regs :=
                    hR.frame fun w l i hi => hP1.low w l i (by simp only [sReg] at hi ⊢; omega)
                  obtain ⟨t2, e2, hP2, hv2⟩ := ihb n1 sb rb n2 hb (by have := hP1.mono; omega) t1 hR1
                  have hR2 : RegsOk p E nS st t2.regs :=
                    hR1.frame fun w l i hi => hP2.low w l i (by
                      have := hP1.mono; simp only [sReg] at hi ⊢; omega)
                  obtain ⟨t3, e3, hP3, hv3⟩ := ihc n2 sc rc n3 hc
                    (by have := hP1.mono; have := hP2.mono; omega) t2 hR2
                  refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_seq, e2, Option.bind_some,
                    run_seq, e3, Option.bind_some, run_tileMap hk hNW], ?_, fun w l => ?_⟩
                  · refine ⟨hP3.hbm.trans (hP2.hbm.trans hP1.hbm), hP3.wgX.trans (hP2.wgX.trans hP1.wgX),
                      hP3.wgY.trans (hP2.wgY.trans hP1.wgY), hP3.ptrs.trans (hP2.ptrs.trans hP1.ptrs),
                      hP3.u32s.trans (hP2.u32s.trans hP1.u32s), fun w l i hi => ?_, by omega,
                      by have := hP1.mono; have := hP2.mono; have := hP3.mono; omega⟩
                    dsimp only
                    have := hP1.mono; have := hP2.mono; have := hP3.mono
                    rw [setSReg_ne _ _ _ _ (by simp only [sReg] at hi ⊢; omega),
                      hP3.low w l i (by simp only [sReg] at hi ⊢; omega),
                      hP2.low w l i (by simp only [sReg] at hi ⊢; omega)]
                    exact hP1.low w l i hi
                  · dsimp only
                    have := hP2.mono
                    simp only [setSReg_same, List.getElem?_cons_zero, List.getElem?_cons_succ,
                      List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
                    rw [hP3.low w l _ (sReg_lt (by have := hP1.rlt; omega)),
                      hP2.low w l _ (sReg_lt hP1.rlt), hv1 w l,
                      hP3.low w l _ (sReg_lt hP2.rlt), hv2 w l, hv3 w l]
                    rfl
  | reduce op a iha =>
      intro nx s r n' h hnx t hR
      simp only [rExpr] at h
      cases ha : rExpr p nS (rStg p.waves) ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
          obtain ⟨lds', e2⟩ := run_tileReduce hk hNW n1 ra (wordRedOpToHReduceKind op) 1
            (rStg p.waves) t1
          refine ⟨_, by rw [run_seq, e1, Option.bind_some, e2], ?_, fun w l => ?_⟩
          · refine ⟨hP1.hbm, hP1.wgX, hP1.wgY, hP1.ptrs, hP1.u32s, fun w l i hi => ?_, by omega,
              by have := hP1.mono; omega⟩
            dsimp only
            rw [setSReg_ne _ _ _ _ (by have := hP1.mono; simp only [sReg] at hi ⊢; omega)]
            exact hP1.low w l i hi
          · dsimp only
            rw [setSReg_same, reduce_lane hpow h1 t1 ra _ hv1]
            show _ = wordButterfly op _ (max 1 (rStg p.waves)) _
            rw [wordButterfly_eq_butterflyTree, show max 1 (rStg p.waves) = rStg p.waves by omega]
  | cond pid a b _ _ =>
      intro nx s r n' h
      simp [rExpr] at h

end Expr

/-! ## Tile-semantics facts -/

section ExecR

variable [HwFp] {M : ElemModel} {p : Prog} {E : Env} {st st' : BState}

theorem exec_loadFr {f v : Nat} {r col : AExpr} {V : GView} {B : GBuf} {F : FBuf}
    (hv : p.viewBuf v = some (V, B)) (hF : p.frags[f]? = some F)
    (h : exec M p E (.copy (.view v r col) (.fr f) false) st = some st') :
    B.role = .input ∧ r.eval E.bx E.by_ st.it + F.rows ≤ V.rows.eval E.L.P ∧
      col.eval E.bx E.by_ st.it + F.cols ≤ V.cols.eval E.L.P ∧
      st' = { st with fr := upd st.fr f (some (repl F.rows F.cols fun i j => M.cvt B.dt F.dt
        (if V.Inb E.L.P (r.eval E.bx E.by_ st.it + i) (col.eval E.bx E.by_ st.it + j) then
          E.L.G V.buf (V.elem E.L.P E.bx E.by_ (r.eval E.bx E.by_ st.it + i)
            (col.eval E.bx E.by_ st.it + j)) else 0))) } := by
  obtain ⟨hV, hB⟩ := viewBuf_spec hv
  have hf : f < p.frags.length := by
    obtain ⟨hl, -⟩ := List.getElem?_eq_some_iff.1 hF; exact hl
  simp only [exec, Prog.copyShape, Prog.locShape, hF, Option.map_some, Prog.locDt, hV, hB,
    Option.bind_some, readLoc, hv] at h
  by_cases hc : B.role = .input ∧ (false = true ∨
      (r.eval E.bx E.by_ st.it + F.rows ≤ V.rows.eval E.L.P ∧
        col.eval E.bx E.by_ st.it + F.cols ≤ V.cols.eval E.L.P))
  · rw [if_pos hc] at h
    simp only [Option.bind_some, writeLoc, hf, if_true, Option.some.injEq] at h
    obtain ⟨h1, h2 | h2⟩ := hc
    · cases h2
    · exact ⟨h1, h2.1, h2.2, h.symm⟩
  · rw [if_neg hc] at h; cases h

theorem exec_map {dst : Nat} {e : WordExpr} {ops : List Operand}
    (h : exec M p E (.map dst e ops) st = some st') :
    ∃ Fd, p.frags[dst]? = some Fd ∧ ops.all (Operand.ready st) = true ∧
      st' = { st with fr := upd st.fr dst (some fun i j =>
        e.eval (Nat.log2 Fd.cols) (fun k j' => opRead E st i j' (ops.getD k (.lit 0))) E.L.scalars j) } := by
  simp only [exec] at h
  cases hF : p.frags[dst]? with
  | none => rw [hF] at h; cases h
  | some Fd =>
      rw [hF] at h
      simp only at h
      by_cases hr : ops.all (Operand.ready st) = true
      · rw [if_pos hr] at h; simp only [Option.some.injEq] at h; exact ⟨Fd, rfl, hr, h.symm⟩
      · rw [if_neg hr] at h; cases h

theorem exec_reduceRows {dst src : Nat} {op : WordRedOp} {scratch : Option Nat}
    (h : exec M p E (.reduce dst src (.word op) .rows scratch) st = some st') :
    ∃ Fs S, p.frags[src]? = some Fs ∧ st.fr src = some S ∧ st'.out = st.out ∧
      st'.fr = upd st.fr dst (some fun i _ => (RedOp.word op).finish
        (bfly (RedOp.word op).comb (fun j' => S i j') (Nat.log2 Fs.cols) 0)) := by
  simp only [exec] at h
  cases hFs : p.frags[src]? with
  | none => rw [hFs] at h; cases h
  | some Fs =>
      cases hFd : p.frags[dst]? with
      | none => rw [hFs, hFd] at h; cases h
      | some Fd =>
          cases hS : st.fr src with
          | none => rw [hFs, hFd, hS] at h; cases h
          | some S =>
              rw [hFs, hFd, hS] at h
              cases scratch with
              | none => simp only [Option.some.injEq] at h; subst h; exact ⟨Fs, S, rfl, rfl, rfl, rfl⟩
              | some s => simp only [Option.some.injEq] at h; subst h; exact ⟨Fs, S, rfl, rfl, rfl, rfl⟩

end ExecR

/-! ## Statement simulation -/

section Sim

variable [HwFp] {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}

theorem RepR.regsOk {st : BState} {t : TState p.waves} (h : RepR p E sz hbm0 ptrs u32s st t) :
    RegsOk p E p.«body».rScalars st t.regs :=
  ⟨h.frags, h.zero, h.negInf, h.scal⟩

/-- `RepR` from its parts (HBM unchanged). -/
theorem RepR.of {st st' : BState} {t t' : TState p.waves} (h : RepR p E sz hbm0 ptrs u32s st t)
    (hout : st'.out = st.out) (hhbm : t'.hbm = t.hbm) (hX : t'.wgX = t.wgX) (hp : t'.ptrs = t.ptrs)
    (hu : t'.u32s = t.u32s) (hRg : RegsOk p E p.«body».rScalars st' t'.regs) :
    RepR p E sz hbm0 ptrs u32s st' t' where
  hwgX := hX.trans h.hwgX
  hptrs := hp.trans h.hptrs
  hu32s := hu.trans h.hu32s
  frags := hRg.frags
  outOk := fun b n hn => h.outOk b n (by rw [← hout]; exact hn)
  out := fun b n w hw => by rw [hhbm]; exact h.out b n w (by rw [← hout]; exact hw)
  frame := fun a ha => by rw [hhbm]; exact h.frame a (by rw [← hout]; exact ha)
  zero := hRg.zero
  negInf := hRg.negInf
  scal := hRg.scal

theorem rowView_spec {NW : Nat} {V : GView} (h : rowViewB NW V = true) :
    V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧ V.cs = Lin.const 1 ∧ V.rs = Lin.const (32 * NW) := by
  simpa [rowViewB] using h

theorem rowOrigin_spec {r c : AExpr} (h : rowOrigin r c = true) : r = { cx := 1 } ∧ c = {} := by
  simpa [rowOrigin] using h

theorem elem_row {NW : Nat} {V : GView} (h : rowViewB NW V = true) (P : Nat → Nat) (bx by_ i j : Nat) :
    V.elem P bx by_ i j = i * (32 * NW) + j := by
  obtain ⟨hoff, hbxs, hbys, hcs, hrs⟩ := rowView_spec h
  rw [elem_simple P bx by_ i j hoff hbxs hbys hcs, hrs, eval_const]

theorem repl_row (C : Nat) (T : Tile) (j : Nat) (hC : C ≠ 1) : repl 1 C T 0 j = T 0 j := by
  simp [repl, hC]

theorem sim_rLoad (hI : IRLaunch p (collectLins p) E.L sz hbm0 ptrs u32s) (hk : HKernel)
    (hNW : 2 ≤ p.waves) {v f : Nat} {r c : AExpr} {h : HStmt} (he : rLoad p v r c f = some h)
    {st st' : BState} (hex : exec hwModel p E (.copy (.view v r c) (.fr f) false) st = some st')
    {t : TState p.waves} (hR : RepR p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepR p E sz hbm0 ptrs u32s st' t' := by
  unfold rLoad at he
  cases hv : p.viewBuf v with
  | none => rw [hv] at he; cases he
  | some VB =>
    obtain ⟨V, B⟩ := VB
    rw [hv] at he
    simp only at he
    by_cases hcond : B.dt = .f32 ∧ rowViewB p.waves V = true ∧ rowOrigin r c = true ∧
        isRowFrag p f = true
    · rw [if_pos hcond] at he
      cases he
      obtain ⟨hBdt, hrv, hro, hrf⟩ := hcond
      obtain ⟨F, hF, hFr, hFc, hFdt⟩ := isRowFrag_spec hrf
      obtain ⟨rfl, rfl⟩ := rowOrigin_spec hro
      obtain ⟨hrole, hrb, hcb, rfl⟩ := exec_loadFr hv hF hex
      obtain ⟨hV, hB⟩ := viewBuf_spec hv
      rw [eval_cx1, hFr] at hrb
      rw [eval_zero, hFc] at hcb
      refine ⟨_, run_loadTile hk hNW f V.buf (32 * p.waves) 1 t, ?_⟩
      refine hR.of rfl rfl rfl rfl rfl (hR.regsOk.upd (isRowFrag_lane hrf) _ rfl _ fun w l => ?_)
      have hViews := hI.views V (List.mem_of_getElem? hV)
      obtain ⟨-, -, -, -, hrs⟩ := rowView_spec hrv
      rw [hrs, eval_const] at hViews
      have hw := w.isLt
      have hl := l.isLt
      have hnsz : E.bx * (32 * p.waves) + (32 * w.val + l.val) < sz V.buf := by
        have : (E.bx + 1) * (32 * p.waves) ≤ V.rows.eval E.L.P * (32 * p.waves) :=
          Nat.mul_le_mul_right _ hrb
        rw [Nat.add_mul, Nat.one_mul] at this
        omega
      have hin : V.Inb E.L.P (E.bx + 0) (0 + (32 * w.val + l.val)) := ⟨by omega, by omega⟩
      rw [hFr, hFc, repl_row _ _ _ (by omega)]
      simp only [eval_cx1, eval_zero, hBdt, hFdt, cvt_f32, if_pos hin, elem_row hrv]
      rw [hR.hptrs, hR.hwgX]
      have haddr : hElemAddr64 (ptrs V.buf) E.bx (p.waves * 32) 0 (w.val * 32 + l.val) =
          ptrs V.buf + BitVec.ofNat 64 (4 * (E.bx * (32 * p.waves) + (32 * w.val + l.val))) := by
        simp only [hElemAddr64]; congr 3; ring
      rw [haddr, hR.frame _ (fun b' n' hn' => in_ne_out hI hB hrole
          (by rw [hBdt, bytes_f32]; omega) (hR.outOk b' n' hn')),
        hI.inF32 V.buf B _ hB hrole hBdt hnsz]
      congr 1
      ring
    · rw [if_neg hcond] at he; cases he

end Sim

end OpLean.TileLang
