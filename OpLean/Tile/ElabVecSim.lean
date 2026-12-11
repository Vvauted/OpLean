/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabVecLeaf

/-!
# Vector-row elaboration: expression simulation (`OpLean.Tile.ElabVecSim`)

* `run_mapBlock`: a block of element-wise maps with sources outside the block;
* `run_vRed`: the reduction code (`k` workgroup butterflies, then `m` cross-element stages)
  leaves in its result block, at element `e` of lane `L`, the butterfly of the whole row seen by
  column `e · 32 NW + L` (`bfly_split`);
* `vExpr_sim`: the code of a `WordExpr` computes, in its result registers, the expression's value
  at every column `e · 32 NW + 32 w + l` (`WordExpr.eval` with the row's stage count), writing only
  registers at or above its first temporary.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## Syntactic facts -/

theorem isVRowFrag_spec {p : Prog} {f : Nat} (h : isVRowFrag p f = true) :
    ∃ F, p.frags[f]? = some F ∧ F.rows = 1 ∧ F.cols = vC p ∧ F.dt = .f32 := by
  unfold isVRowFrag at h
  cases hF : p.frags[f]? with
  | none => rw [hF] at h; cases h
  | some F => rw [hF] at h; simp only [vRowFragB, decide_eq_true_eq] at h; exact ⟨F, rfl, h⟩

theorem isVLaneFrag_spec {p : Prog} {f : Nat} (h : isVLaneFrag p f = true) :
    ∃ F, p.frags[f]? = some F ∧ F.rows = 1 ∧ (F.cols = vC p ∨ F.cols = 1) ∧ F.dt = .f32 := by
  unfold isVLaneFrag at h
  cases hF : p.frags[f]? with
  | none => rw [hF] at h; cases h
  | some F => rw [hF] at h; simp only [vLaneFragB, decide_eq_true_eq] at h; exact ⟨F, rfl, h⟩

theorem isVRowFrag_lane {p : Prog} {f : Nat} (h : isVRowFrag p f = true) : isVLaneFrag p f = true := by
  obtain ⟨F, hF, h1, h2, h3⟩ := isVRowFrag_spec h
  simp [isVLaneFrag, hF, vLaneFragB, h1, h2, h3]

theorem isVLaneFrag_lt {p : Prog} {f : Nat} (h : isVLaneFrag p f = true) : f < p.frags.length := by
  obtain ⟨F, hF, -⟩ := isVLaneFrag_spec h
  obtain ⟨hl, -⟩ := List.getElem?_eq_some_iff.1 hF
  exact hl

/-- Facts of `vOk`. -/
structure VOk (p : Prog) : Prop where
  nw : 2 ≤ p.waves
  pw2 : 2 ^ Nat.log2 p.waves = p.waves
  cols : vC p = vK p * (32 * p.waves)
  km : 2 ^ vM p = vK p
  regs : vtR p p.«body».rScalars ≤ 40
  gridX : p.gridX = Lin.const 1
  f32 : ∀ (b : Nat) (B : GBuf), p.bufs[b]? = some B → B.dt = .f32

theorem vOk_spec {p : Prog} (h : vOk p = true) : VOk p := by
  simp only [vOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩ := h
  exact ⟨h1, h2, h3, h4, h5, h6, fun b B hB => h7 B (List.mem_of_getElem? hB)⟩

theorem VOk.kpos {p : Prog} (hO : VOk p) : 0 < vK p := by
  rw [← hO.km]; exact Nat.two_pow_pos _

theorem VOk.log2C {p : Prog} (hO : VOk p) : Nat.log2 (vC p) = rStg p.waves + vM p := by
  rw [hO.cols, ← hO.km, ← rStg_pow hO.pw2, ← Nat.pow_add, Nat.log2_two_pow, Nat.add_comm]

theorem fR_lt {p : Prog} {f e : Nat} (hf : f < p.frags.length) (he : e < vK p) : fR p f + e < vzR p := by
  simp only [fR, vzR]
  calc vK p * f + e < vK p * f + vK p := by omega
    _ = vK p * (f + 1) := by ring
    _ ≤ vK p * p.frags.length := Nat.mul_le_mul_left _ hf

theorem fR_inj {p : Prog} {f f' e e' : Nat} (he : e < vK p) (he' : e' < vK p)
    (h : fR p f + e = fR p f' + e') : f = f' ∧ e = e' := by
  simp only [fR] at h
  have hk : 0 < vK p := by omega
  have h1 : (vK p * f + e) / vK p = f := by
    rw [Nat.add_comm, Nat.add_mul_div_left _ _ hk, Nat.div_eq_of_lt he, Nat.zero_add]
  have h2 : (vK p * f' + e') / vK p = f' := by
    rw [Nat.add_comm, Nat.add_mul_div_left _ _ hk, Nat.div_eq_of_lt he', Nat.zero_add]
  have hf : f = f' := by rw [← h1, ← h2, h]
  subst hf
  exact ⟨rfl, by omega⟩

/-! ## Registers -/

section Regs

variable [HwFp] {p : Prog} {E : Env}

/-- Register facts used by the code: lane fragments, constants, scalars. -/
structure RegsOkV (p : Prog) (E : Env) (nS : Nat) (st : BState)
    (regs : Fin p.waves → Fin 32 → Nat → BitVec 32) : Prop where
  frags : ∀ f T, isVLaneFrag p f = true → st.fr f = some T →
    ∀ (w : Fin p.waves) (l : Fin 32) (e : Nat), e < vK p →
      regs w l (sReg (fR p f + e)) = T 0 (e * (32 * p.waves) + (32 * w.val + l.val))
  zero : ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg (vzR p)) = 0#32
  negInf : ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg (vnR p)) = 0xFF800000#32
  one : ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg (voR p)) = natToF32Bits 1
  scal : ∀ q, q < nS → ∀ (w : Fin p.waves) (l : Fin 32), regs w l (sReg (vcR p q)) = E.L.scalars q

theorem RegsOkV.frame {nS : Nat} {st : BState} {regs regs' : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : RegsOkV p E nS st regs) (h' : ∀ w l i, i < sReg (vtR p nS) → regs' w l i = regs w l i) :
    RegsOkV p E nS st regs' where
  frags := fun f T hf hT w l e he => by
    rw [h' w l _ (sReg_lt (by have := fR_lt (isVLaneFrag_lt hf) he; simp only [vzR, vtR] at *; omega))]
    exact h.frags f T hf hT w l e he
  zero := fun w l => by rw [h' w l _ (sReg_lt (by simp only [vtR]; omega))]; exact h.zero w l
  negInf := fun w l => by rw [h' w l _ (sReg_lt (by simp only [vnR, vtR]; omega))]; exact h.negInf w l
  one := fun w l => by rw [h' w l _ (sReg_lt (by simp only [voR, vtR]; omega))]; exact h.one w l
  scal := fun q hq w l => by
    rw [h' w l _ (sReg_lt (by simp only [vcR, vtR]; omega))]; exact h.scal q hq w l

theorem RegsOkV.fr_eq {nS : Nat} {st st' : BState} {regs : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : RegsOkV p E nS st regs) (hfr : st'.fr = st.fr) : RegsOkV p E nS st' regs :=
  ⟨fun f T hf hT => h.frags f T hf (by rw [← hfr]; exact hT), h.zero, h.negInf, h.one, h.scal⟩

/-- Updating one lane fragment and its register block. -/
theorem RegsOkV.upd {nS : Nat} {st st' : BState} {regs : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : RegsOkV p E nS st regs) {f : Nat} (hf : isVLaneFrag p f = true) (T : Tile)
    (hst : st'.fr = upd st.fr f (some T))
    (V : Nat → Fin p.waves → Fin 32 → BitVec 32)
    (hv : ∀ e w l, e < vK p → V e w l = T 0 (e * (32 * p.waves) + (32 * w.val + l.val))) :
    RegsOkV p E nS st' (setBlock regs (fR p f) V (vK p)) where
  frags := fun f' T' hf' hT' w l e he => by
    rw [hst] at hT'
    by_cases hff : f' = f
    · subst hff
      simp only [upd_same, Option.some.injEq] at hT'
      subst hT'
      rw [setBlock_at _ _ _ _ _ he]; exact hv e w l he
    · simp only [upd_ne _ _ hff] at hT'
      rw [setBlock_other _ _ _ _ _ (fun e' he' hh => hff (fR_inj he he'
        (by simp only [sReg] at hh; omega)).1)]
      exact h.frags f' T' hf' hT' w l e he
  zero := fun w l => by
    rw [setBlock_other _ _ _ _ _ (fun e' he' hh => by
      have := fR_lt (isVLaneFrag_lt hf) he'; simp only [sReg] at hh; omega)]
    exact h.zero w l
  negInf := fun w l => by
    rw [setBlock_other _ _ _ _ _ (fun e' he' hh => by
      have := fR_lt (isVLaneFrag_lt hf) he'; simp only [sReg, vnR] at hh this; omega)]
    exact h.negInf w l
  one := fun w l => by
    rw [setBlock_other _ _ _ _ _ (fun e' he' hh => by
      have := fR_lt (isVLaneFrag_lt hf) he'; simp only [sReg, voR] at hh this; omega)]
    exact h.one w l
  scal := fun q hq w l => by
    rw [setBlock_other _ _ _ _ _ (fun e' he' hh => by
      have := fR_lt (isVLaneFrag_lt hf) he'; simp only [sReg, vcR] at hh this; omega)]
    exact h.scal q hq w l

theorem vOperand_spec {nS : Nat} {ops : List Operand} {kk : Nat} {r : Nat × Bool} {st : BState}
    {regs : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : vOperand p nS ops kk = some r) (hready : ops.all (Operand.ready st) = true)
    (hR : RegsOkV p E nS st regs) :
    (∀ e, e < vK p → oreg r e < vtR p nS) ∧
      ∀ (w : Fin p.waves) (l : Fin 32) (e : Nat), e < vK p →
        regs w l (sReg (oreg r e)) = opI E st ops kk (e * (32 * p.waves) + (32 * w.val + l.val)) := by
  unfold vOperand at h
  unfold opI
  generalize hop : ops.getD kk (.lit 0) = op at h ⊢
  cases op with
  | fr f bc =>
      have hm := getD_mem hop (by simp)
      have hrd := List.all_eq_true.1 hready _ hm
      simp only [Operand.ready] at hrd
      obtain ⟨T, hT⟩ := Option.isSome_iff_exists.1 hrd
      simp only at h
      by_cases hf : isVLaneFrag p f = true
      · rw [if_pos hf] at h; simp only [Option.some.injEq] at h; subst h
        refine ⟨fun e he => by
          have := fR_lt (isVLaneFrag_lt hf) he; simp only [oreg, if_true, vtR] at *; omega,
          fun w l e he => ?_⟩
        simp only [oreg, if_true]
        rw [hR.frags f T hf hT w l e he]; simp [opRead, hT]
      · rw [if_neg hf] at h; cases h
  | scalar q =>
      simp only at h
      by_cases hq : q < nS
      · rw [if_pos hq] at h; cases h
        refine ⟨fun e _ => ?_, fun w l e _ => ?_⟩
        · simp only [oreg, vcR, vtR, Bool.false_eq_true, if_false]; omega
        · simp only [oreg, Bool.false_eq_true, if_false]
          rw [hR.scal q hq w l]; rfl
      · rw [if_neg hq] at h; cases h
  | lit x =>
      simp only at h
      by_cases hx : x = 0#32
      · rw [if_pos hx] at h; cases h
        refine ⟨fun e _ => ?_, fun w l e _ => ?_⟩
        · simp only [oreg, vtR, Bool.false_eq_true, if_false]; omega
        · simp only [oreg, Bool.false_eq_true, if_false]
          rw [hR.zero w l, hx]; rfl
      · rw [if_neg hx] at h
        by_cases hx' : x = 0xFF800000#32
        · rw [if_pos hx'] at h; cases h
          refine ⟨fun e _ => ?_, fun w l e _ => ?_⟩
          · simp only [oreg, vnR, vtR, Bool.false_eq_true, if_false]; omega
          · simp only [oreg, Bool.false_eq_true, if_false]
            rw [hR.negInf w l, hx']; rfl
        · rw [if_neg hx'] at h; cases h

end Regs

/-! ## Blocks of maps and reductions -/

section Blocks

variable [HwFp] (hk : HKernel) {NW : Nat}

/-- **A block of element-wise maps** `dst + e := op (srcs e)` whose sources lie outside the block. -/
theorem run_mapBlock (hNW : 2 ≤ NW) (dst : Nat) (op : HMapOp) (srcs : Nat → List TileReg) (fl : Nat) :
    ∀ (n : Nat), (∀ e, e < n → ∀ r ∈ srcs e, ∀ e', e' < e → r.id ≠ dst + e') → ∀ (t : TState NW),
      HStmt.run hk NW (seqN (fun e => .tileMap (.vec (dst + e)) op (srcs e) fl) n) t =
        some { t with regs := setBlock t.regs dst (fun e w l =>
          let r0 := (srcs e)[0]?.getD (TileReg.vec (dst + e))
          let r1 := (srcs e)[1]?.getD r0
          let r2 := (srcs e)[2]?.getD r1
          evalHMapWord op (t.tregs w l r0.id) (t.tregs w l r1.id) (t.tregs w l r2.id)) n }
  | 0, _, t => rfl
  | n + 1, hsrc, t => by
      rw [run_seqN_succ, run_mapBlock hNW dst op srcs fl n
        (fun e he r hr e' he' => hsrc e (by omega) r hr e' he') t,
        Option.bind_some, run_tileMap hk hNW]
      congr 2
      simp only [setBlock]
      congr 1
      funext w l
      have hS : ∀ (j : Nat), (∀ e', e' < n → j ≠ dst + e') →
          ∀ V : Nat → Fin NW → Fin 32 → BitVec 32, setBlock t.regs dst V n w l (sReg j) =
            t.regs w l (sReg j) := fun j hj V =>
        setBlock_other _ _ _ _ _ (fun e he h => hj e he (by simp only [sReg] at h; omega)) w l
      have hmem : ∀ (i : Nat) (d : TileReg), (d ∈ srcs n ∨ d = TileReg.vec (dst + n)) →
          ((srcs n)[i]?.getD d ∈ srcs n ∨ (srcs n)[i]?.getD d = TileReg.vec (dst + n)) := by
        intro i d hd
        cases h : (srcs n)[i]? with
        | none => simpa using hd
        | some x => left; exact List.mem_of_getElem? h
      have hg : ∀ (x : TileReg), (x ∈ srcs n ∨ x = TileReg.vec (dst + n)) →
          ∀ e', e' < n → x.id ≠ dst + e' := by
        rintro x (hx | rfl) e' he'
        · exact hsrc n (by omega) x hx e' he'
        · simp only [TileReg.vec]; omega
      have h0 := hmem 0 _ (Or.inr rfl)
      have h1 := hmem 1 _ h0
      have h2 := hmem 2 _ h1
      simp only [TState.tregs]
      rw [hS _ (hg _ h0), hS _ (hg _ h1), hS _ (hg _ h2)]

/-- Per-element workgroup butterflies of `src` into the block `nx`. -/
theorem run_reduces (hNW : 2 ≤ NW) (kind : HReduceKind) (stg nx : Nat) (src : Nat × Bool) :
    ∀ (n : Nat), (∀ e, e < n → ∀ e', e' < n → oreg src e ≠ nx + e') → ∀ (t : TState NW),
      ∃ t', HStmt.run hk NW (seqN (fun e => .tileReduce (.vec (nx + e)) (.vec (oreg src e)) kind 1 stg) n) t =
          some t' ∧ t'.hbm = t.hbm ∧ t'.wgX = t.wgX ∧ t'.wgY = t.wgY ∧ t'.ptrs = t.ptrs ∧
          t'.u32s = t.u32s ∧
          t'.regs = setBlock t.regs nx (fun e w l =>
            butterflyTree kind (wgReduceInput t (oreg src e)) (max 1 stg) (w.val * 32 + l.val)) n
  | 0, _, t => ⟨t, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  | n + 1, hsrc, t => by
      obtain ⟨t1, e1, h1, h2, h3, h4, h5, h6⟩ := run_reduces hNW kind stg nx src n
        (fun e he e' he' => hsrc e (by omega) e' (by omega)) t
      obtain ⟨lds', e2⟩ := run_tileReduce hk hNW (nx + n) (oreg src n) kind 1 stg t1
      have hin : wgReduceInput t1 (oreg src n) = wgReduceInput t (oreg src n) := by
        funext idx
        unfold wgReduceInput
        split
        · simp only [TState.tregs]
          rw [h6, setBlock_other _ _ _ _ _ (fun e he hh => hsrc n (by omega) e (by omega)
            (by simp only [sReg] at hh; omega))]
        · rfl
      refine ⟨{ t1 with «lds» := lds', regs := setSReg t1.regs (nx + n) (fun w l =>
          butterflyTree kind (wgReduceInput t1 (oreg src n)) (max 1 stg) (w.val * 32 + l.val)) },
        by rw [run_seqN_succ, e1, Option.bind_some, e2], h1, h2, h3, h4, h5, ?_⟩
      show setSReg t1.regs (nx + n) _ = _
      simp only [setBlock]
      rw [hin, h6]

/-- Butterfly kinds with a cross-element combine. -/
def CrossKind (kind : HReduceKind) : Prop := kind = .sum ∨ kind = .sumU32 ∨ kind = .fmax

theorem crossKind_word (op : WordRedOp) : CrossKind (wordRedOpToHReduceKind op) := by
  cases op
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)

theorem crossKind_red (op : RedOp) : CrossKind (redKind op) := by
  cases op with
  | word op => exact crossKind_word op
  | fmax => exact Or.inr (Or.inr rfl)

theorem cross_eval {kind : HReduceKind} (hk : CrossKind kind) (one b s e : Nat) (dflt : TileReg)
    (vals : Nat → BitVec 32) (hone : vals one = natToF32Bits 1) :
    (let r0 := (crossSrcs kind one b s e)[0]?.getD dflt
     let r1 := (crossSrcs kind one b s e)[1]?.getD r0
     let r2 := (crossSrcs kind one b s e)[2]?.getD r1
     evalHMapWord (crossOp kind) (vals r0.id) (vals r1.id) (vals r2.id)) =
      butterflyStepVal kind (vals (b + (e ^^^ 2 ^ s))) (vals (b + e)) := by
  rcases hk with rfl | rfl | rfl
  · simp [crossSrcs, crossOp, TileReg.vec, evalHMapWord, lowerMapOp, bvEvalValuOp, hone,
      butterflyStepVal, HReduceKind.isFloat]
  · simp [crossSrcs, crossOp, TileReg.vec, evalHMapWord, lowerMapOp, bvEvalValuOp,
      butterflyStepVal, HReduceKind.isFloat]
  · simp [crossSrcs, crossOp, TileReg.vec, evalHMapWord, lowerMapOp, bvEvalValuOp,
      butterflyStepVal, HReduceKind.isFloat]

/-- **Cross-element stages**: after `s` stages, block `b + s·k` holds, at element `e`, the
butterfly of depth `s` over the elements of the stage-0 block. -/
theorem run_vCross (hNW : 2 ≤ NW) {kind : HReduceKind} (hkd : CrossKind kind) (k one b m : Nat)
    (hkm : 2 ^ m = k) (hone : one < b) (H : Fin NW → Fin 32 → Nat → BitVec 32) :
    ∀ (s : Nat), s ≤ m → ∀ (t : TState NW),
      (∀ w l, t.regs w l (sReg one) = natToF32Bits 1) →
      (∀ w l e, e < k → t.regs w l (sReg (b + e)) = H w l e) →
      ∃ t', HStmt.run hk NW (vCross kind k one b s) t = some t' ∧ t'.hbm = t.hbm ∧
        t'.wgX = t.wgX ∧ t'.wgY = t.wgY ∧ t'.ptrs = t.ptrs ∧ t'.u32s = t.u32s ∧
        (∀ w l i, i < sReg b → t'.regs w l i = t.regs w l i) ∧
        ∀ w l e, e < k → t'.regs w l (sReg (b + s * k + e)) = butterflyTree kind (H w l) s e
  | 0, _, t, _, h0 => ⟨t, rfl, rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, fun w l e he => by
      simp only [Nat.zero_mul, Nat.add_zero]; exact h0 w l e he⟩
  | s + 1, hs, t, h1, h0 => by
      obtain ⟨ts, es, g1, g2, g3, g4, g5, glow, gval⟩ := run_vCross hNW hkd k one b m hkm hone H s
        (by omega) t h1 h0
      have hxk : ∀ e, e < k → e ^^^ 2 ^ s < k := fun e he => by
        rw [← hkm] at he ⊢; exact Nat.xor_lt_two_pow he (Nat.pow_lt_pow_right (by omega) (by omega))
      have hsk : (s + 1) * k = s * k + k := by ring
      have hsrc : ∀ e, e < k → ∀ r ∈ crossSrcs kind one (b + s * k) s e, ∀ e', e' < e →
          r.id ≠ b + (s + 1) * k + e' := by
        intro e he r hr e' he'
        have hx := hxk e he
        rw [hsk]
        rcases hkd with rfl | rfl | rfl <;>
          simp only [crossSrcs, List.mem_cons, List.not_mem_nil, or_false] at hr <;>
          rcases hr with rfl | rfl | rfl <;> simp only [TileReg.vec] <;> omega
      have em := run_mapBlock hk hNW (b + (s + 1) * k) (crossOp kind)
        (crossSrcs kind one (b + s * k) s) 1 k hsrc ts
      have er0 : HStmt.run hk NW (vCross kind k one b (s + 1)) t =
          HStmt.run hk NW (seqN (fun e => .tileMap (.vec (b + (s + 1) * k + e)) (crossOp kind)
            (crossSrcs kind one (b + s * k) s e) 1) k) ts := by
        show HStmt.run hk NW (.seq (vCross kind k one b s) _) t = _
        rw [run_seq, es, Option.bind_some]
      refine ⟨_, er0.trans em, g1, g2, g3, g4, g5, fun w l i hi => ?_, fun w l e he => ?_⟩
      · show setBlock ts.regs _ _ _ w l i = _
        rw [setBlock_low _ _ _ _ _ (by simp only [sReg] at hi ⊢; omega)]
        exact glow w l i hi
      · show setBlock ts.regs _ _ _ w l _ = _
        rw [setBlock_at _ _ _ _ _ he]
        simp only [TState.tregs]
        rw [cross_eval hkd one (b + s * k) s e _ (fun i => ts.regs w l (sReg i))
          (by rw [glow w l _ (sReg_lt hone)]; exact h1 w l)]
        rw [gval w l _ (hxk e he), gval w l e he]
        rfl

end Blocks

/-! ## Reductions -/

section Red

variable [HwFp] {p : Prog}

/-- **Reduction code**: the result block holds, at element `e` of lane `(w, l)`, the butterfly
over the whole row seen by column `e · 32 NW + 32 w + l`. -/
theorem run_vRed (hk : HKernel) (hO : VOk p) {kind : HReduceKind} (hkd : CrossKind kind)
    (src : Nat × Bool) (nx : Nat) (g : Nat → Word) (t : TState p.waves)
    (hsrcLt : ∀ e, e < vK p → oreg src e < nx) (hone : voR p < nx)
    (hv1 : ∀ w l, t.regs w l (sReg (voR p)) = natToF32Bits 1)
    (hg : ∀ (w : Fin p.waves) (l : Fin 32) e, e < vK p →
      t.regs w l (sReg (oreg src e)) = g (e * (32 * p.waves) + (32 * w.val + l.val))) :
    ∃ t', HStmt.run hk p.waves (vRed kind (vK p) (vM p) (rStg p.waves) (voR p) src nx) t = some t' ∧
      t'.hbm = t.hbm ∧ t'.wgX = t.wgX ∧ t'.wgY = t.wgY ∧ t'.ptrs = t.ptrs ∧ t'.u32s = t.u32s ∧
      (∀ w l i, i < sReg nx → t'.regs w l i = t.regs w l i) ∧
      ∀ (w : Fin p.waves) (l : Fin 32) e, e < vK p →
        t'.regs w l (sReg (nx + vM p * vK p + e)) =
          butterflyTree kind g (rStg p.waves + vM p) (e * (32 * p.waves) + (32 * w.val + l.val)) := by
  have hpow := rStg_pow hO.pw2
  have h1 := rStg_pos hO.pw2
  obtain ⟨t1, e1, a1, a2, a3, a4, a5, a6⟩ := run_reduces hk hO.nw kind (rStg p.waves) nx src (vK p)
    (fun e he e' _ h => by have := hsrcLt e he; omega) t
  let H : Fin p.waves → Fin 32 → Nat → BitVec 32 := fun w l e =>
    butterflyTree kind (fun L => g (e * (32 * p.waves) + L)) (rStg p.waves) (32 * w.val + l.val)
  have hH : ∀ w l e, e < vK p → t1.regs w l (sReg (nx + e)) = H w l e := by
    intro w l e he
    rw [a6, setBlock_at _ _ _ _ _ he]
    exact reduce_lane hpow h1 t (oreg src e) _ (fun w l => hg w l e he) kind w l
  have hone1 : ∀ w l, t1.regs w l (sReg (voR p)) = natToF32Bits 1 := by
    intro w l; rw [a6, setBlock_low _ _ _ _ _ (sReg_lt hone)]; exact hv1 w l
  obtain ⟨t2, e2, b1, b2, b3, b4, b5, blow, bval⟩ := run_vCross hk hO.nw hkd (vK p) (voR p) nx (vM p)
    hO.km hone H (vM p) le_rfl t1 hone1 hH
  refine ⟨t2, by rw [vRed, run_seq, e1, Option.bind_some, e2], b1.trans a1, b2.trans a2, b3.trans a3,
    b4.trans a4, b5.trans a5, fun w l i hi => ?_, fun w l e he => ?_⟩
  · rw [blow w l i hi, a6, setBlock_low _ _ _ _ _ hi]
  · rw [bval w l e he]
    have hL : 32 * w.val + l.val < 2 ^ rStg p.waves := by
      rw [hpow]; have := w.isLt; have := l.isLt; omega
    have := bfly_split kind g (rStg p.waves) (vM p) e (32 * w.val + l.val) hL
    rw [hpow] at this
    rw [this]

end Red

/-! ## Expression code -/

section Expr

variable [HwFp] {p : Prog} {E : Env}

/-- Effect of expression code on an IR state. -/
structure ExprPostV (p : Prog) (nx : Nat) (r : Nat × Bool) (n' : Nat) (t t' : TState p.waves) : Prop where
  hbm : t'.hbm = t.hbm
  wgX : t'.wgX = t.wgX
  wgY : t'.wgY = t.wgY
  ptrs : t'.ptrs = t.ptrs
  u32s : t'.u32s = t.u32s
  low : ∀ w l i, i < sReg nx → t'.regs w l i = t.regs w l i
  rlt : ∀ e, e < vK p → oreg r e < n'
  mono : nx ≤ n'

theorem oreg_vec (b e : Nat) : oreg (b, true) e = b + e := rfl

/-- **Simulation of expression code**: the result registers hold the expression's value at every
column `e · 32 NW + 32 w + l`. -/
theorem vExpr_sim (hk : HKernel) (hO : VOk p) {nS : Nat} {ops : List Operand} {st : BState}
    (hready : ops.all (Operand.ready st) = true) :
    ∀ (ex : WordExpr) (nx : Nat) (s : HStmt) (r : Nat × Bool) (n' : Nat),
      vExpr p nS ops nx ex = some (s, r, n') → vtR p nS ≤ nx →
      ∀ t : TState p.waves, RegsOkV p E nS st t.regs →
      ∃ t', HStmt.run hk p.waves s t = some t' ∧ ExprPostV p nx r n' t t' ∧
        ∀ (w : Fin p.waves) (l : Fin 32) (e : Nat), e < vK p →
          t'.regs w l (sReg (oreg r e)) =
            ex.eval (Nat.log2 (vC p)) (opI E st ops) E.L.scalars
              (e * (32 * p.waves) + (32 * w.val + l.val)) := by
  have hNW := hO.nw
  intro ex
  induction ex with
  | input kk =>
      intro nx s r n' h hnx t hR
      simp only [vExpr, Option.map_eq_some_iff] at h
      obtain ⟨r', hr', he⟩ := h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨hlt, hv⟩ := vOperand_spec hr' hready hR
      exact ⟨t, rfl, ⟨rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, fun e he => by
        have := hlt e he; omega, le_rfl⟩, fun w l e he => hv w l e he⟩
  | un op a iha =>
      intro nx s r n' h hnx t hR
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
          refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_vMapN hk hNW _ _ _ _ _ (fun r hr e he e' he' => by
            simp only [List.mem_singleton] at hr; subst hr; have := hP1.rlt e he; omega)], ?_, fun w l e he => ?_⟩
          · refine ⟨hP1.hbm, hP1.wgX, hP1.wgY, hP1.ptrs, hP1.u32s, fun w l i hi => ?_,
              fun e he => by simp only [oreg_vec]; omega, by have := hP1.mono; omega⟩
            dsimp only
            rw [setBlock_low _ _ _ _ _ (by have := hP1.mono; simp only [sReg] at hi ⊢; omega)]
            exact hP1.low w l i hi
          · dsimp only
            rw [oreg_vec, setBlock_at _ _ _ _ _ he]
            simp only [List.map_cons, List.map_nil, List.getElem?_cons_zero, List.getElem?_cons_succ,
              List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
            rw [hv1 w l e he, evalHMapWord_un']
            rfl
  | bin op a b iha ihb =>
      intro nx s r n' h hnx t hR
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only at h
          cases hb : vExpr p nS ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h
              simp only [Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, rfl, rfl⟩ := h
              obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
              have hR1 : RegsOkV p E nS st t1.regs :=
                hR.frame fun w l i hi => hP1.low w l i (by simp only [sReg] at hi ⊢; omega)
              obtain ⟨t2, e2, hP2, hv2⟩ := ihb n1 sb rb n2 hb (by have := hP1.mono; omega) t1 hR1
              refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_seq, e2, Option.bind_some,
                run_vMapN hk hNW _ _ _ _ _ (fun r hr e he e' he' => by
                  simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hr
                  rcases hr with rfl | rfl
                  · have := hP1.rlt e he; have := hP2.mono; omega
                  · have := hP2.rlt e he; omega)], ?_, fun w l e he => ?_⟩
              · refine ⟨hP2.hbm.trans hP1.hbm, hP2.wgX.trans hP1.wgX,
                  hP2.wgY.trans hP1.wgY, hP2.ptrs.trans hP1.ptrs, hP2.u32s.trans hP1.u32s,
                  fun w l i hi => ?_, fun e he => by simp only [oreg_vec]; omega,
                  by have := hP1.mono; have := hP2.mono; omega⟩
                dsimp only
                have := hP1.mono; have := hP2.mono
                rw [setBlock_low _ _ _ _ _ (by simp only [sReg] at hi ⊢; omega),
                  hP2.low w l i (by simp only [sReg] at hi ⊢; omega)]
                exact hP1.low w l i hi
              · dsimp only
                rw [oreg_vec, setBlock_at _ _ _ _ _ he]
                simp only [List.map_cons, List.map_nil, List.getElem?_cons_zero, List.getElem?_cons_succ,
                  List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
                rw [hP2.low w l _ (sReg_lt (hP1.rlt e he)), hv1 w l e he, hv2 w l e he, evalHMapWord_bin']
                rfl
  | fma a b c iha ihb ihc =>
      intro nx s r n' h hnx t hR
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only at h
          cases hb : vExpr p nS ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h
              simp only at h
              cases hc : vExpr p nS ops n2 c with
              | none => rw [hc] at h; cases h
              | some z =>
                  obtain ⟨sc, rc, n3⟩ := z
                  rw [hc] at h
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, rfl, rfl⟩ := h
                  obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
                  have hR1 : RegsOkV p E nS st t1.regs :=
                    hR.frame fun w l i hi => hP1.low w l i (by simp only [sReg] at hi ⊢; omega)
                  obtain ⟨t2, e2, hP2, hv2⟩ := ihb n1 sb rb n2 hb (by have := hP1.mono; omega) t1 hR1
                  have hR2 : RegsOkV p E nS st t2.regs :=
                    hR1.frame fun w l i hi => hP2.low w l i (by
                      have := hP1.mono; simp only [sReg] at hi ⊢; omega)
                  obtain ⟨t3, e3, hP3, hv3⟩ := ihc n2 sc rc n3 hc
                    (by have := hP1.mono; have := hP2.mono; omega) t2 hR2
                  refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_seq, e2, Option.bind_some,
                    run_seq, e3, Option.bind_some, run_vMapN hk hNW _ _ _ _ _ (fun r hr e he e' he' => by
                      simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hr
                      rcases hr with rfl | rfl | rfl
                      · have := hP1.rlt e he; have := hP2.mono; have := hP3.mono; omega
                      · have := hP2.rlt e he; have := hP3.mono; omega
                      · have := hP3.rlt e he; omega)], ?_, fun w l e he => ?_⟩
                  · refine ⟨hP3.hbm.trans (hP2.hbm.trans hP1.hbm), hP3.wgX.trans (hP2.wgX.trans hP1.wgX),
                      hP3.wgY.trans (hP2.wgY.trans hP1.wgY), hP3.ptrs.trans (hP2.ptrs.trans hP1.ptrs),
                      hP3.u32s.trans (hP2.u32s.trans hP1.u32s), fun w l i hi => ?_,
                      fun e he => by simp only [oreg_vec]; omega,
                      by have := hP1.mono; have := hP2.mono; have := hP3.mono; omega⟩
                    dsimp only
                    have := hP1.mono; have := hP2.mono; have := hP3.mono
                    rw [setBlock_low _ _ _ _ _ (by simp only [sReg] at hi ⊢; omega),
                      hP3.low w l i (by simp only [sReg] at hi ⊢; omega),
                      hP2.low w l i (by simp only [sReg] at hi ⊢; omega)]
                    exact hP1.low w l i hi
                  · dsimp only
                    have := hP2.mono
                    rw [oreg_vec, setBlock_at _ _ _ _ _ he]
                    simp only [List.map_cons, List.map_nil, List.getElem?_cons_zero,
                      List.getElem?_cons_succ, List.getElem?_nil, Option.getD_some, Option.getD_none,
                      TState.tregs, TileReg.vec]
                    rw [hP3.low w l _ (sReg_lt (by have := hP1.rlt e he; omega)),
                      hP2.low w l _ (sReg_lt (hP1.rlt e he)), hv1 w l e he,
                      hP3.low w l _ (sReg_lt (hP2.rlt e he)), hv2 w l e he, hv3 w l e he]
                    rfl
  | reduce op a iha =>
      intro nx s r n' h hnx t hR
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          obtain ⟨t1, e1, hP1, hv1⟩ := iha nx sa ra n1 ha hnx t hR
          have hR1 : RegsOkV p E nS st t1.regs :=
            hR.frame fun w l i hi => hP1.low w l i (by simp only [sReg] at hi ⊢; omega)
          obtain ⟨t2, e2, b1, b2, b3, b4, b5, blow, bval⟩ := run_vRed hk hO (crossKind_word op) ra n1
            (fun j => a.eval (Nat.log2 (vC p)) (opI E st ops) E.L.scalars j) t1
            (fun e he => hP1.rlt e he) (by have := hP1.mono; simp only [voR, vtR] at hnx ⊢; omega)
            hR1.one (fun w l e he => hv1 w l e he)
          refine ⟨t2, by rw [run_seq, e1, Option.bind_some, e2], ?_, fun w l e he => ?_⟩
          · refine ⟨b1.trans hP1.hbm, b2.trans hP1.wgX, b3.trans hP1.wgY, b4.trans hP1.ptrs,
              b5.trans hP1.u32s, fun w l i hi => ?_, fun e he => by
                simp only [oreg_vec]; nlinarith, by have := hP1.mono; omega⟩
            rw [blow w l i (by have := hP1.mono; simp only [sReg] at hi ⊢; omega)]
            exact hP1.low w l i hi
          · rw [oreg_vec, bval w l e he]
            show _ = wordButterfly op _ (max 1 (Nat.log2 (vC p))) _
            rw [wordButterfly_eq_butterflyTree, hO.log2C,
              show max 1 (rStg p.waves + vM p) = rStg p.waves + vM p by
                have := rStg_pos hO.pw2; omega]
  | cond pid a b _ _ =>
      intro nx s r n' h
      simp [vExpr] at h

end Expr

end OpLean.TileLang
