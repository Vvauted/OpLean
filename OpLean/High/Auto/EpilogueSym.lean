/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastLoop

/-!
# Verified symbolic evaluator for GEMM epilogues (`OpLean.High.Auto.EpilogueSym`)

Rule R5 (elementwise epilogues) of the SymTile design, instantiated on the 8-wave `128×128`
hoisted, 2-deep prefetched WMMA GEMM of `OpLean.High.MultiWaveGemmFastLoop`.

The GEMM main loop is proved once in the library (`wgFastGemm128_epilogue_refines_hbm_bv`), which
leaves an epilogue obligation `hEp`: starting from accumulators holding the bit-exact dot products,
the epilogue statement must leave every accumulator element equal to `f (dot)`. Before this file,
each epilogue variant discharged `hEp` by a 30–90 line hand proof.

`epStep` evaluates an epilogue `HStmt` symbolically:
* the 8 accumulators share one symbolic per-element transform `EpV` of the dot value `x`;
* scratch tiles (`.vec 0 8`, `.vec 18..36 8`) hold uniform constants `EpC` (a `u32` parameter or 0);
* recognised statements: `tileMapElem s .mov (.u32Param p) (.reg s) 0`, `tileZero s`, and the
  8-accumulator sweeps `mkFastAcc8Seq (fun acc => .tileMapElem acc op (.reg acc) src flops)`
  (unary, binary-with-scratch, binary-self), in any `.seq` nesting;
* every recognised form is justified by an existing library lemma, so `epStep_sound` is a
  structural induction, and `fastEpilogue_hEp_of_sym` discharges `hEp` with `f := aF.acc.interp`.

Operations stay uninterpreted (`bvEvalValuOp (lowerMapOp op)`); the evaluator is FP-model independent.
-/

@[expose] public section

namespace OpLean.High.Auto

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples

variable [OpLean.Lang.HwFp]

/-- Uniform scratch-tile constant. -/
inductive EpC where
  | u32 (p : Nat)
  | zero
  deriving Repr, DecidableEq, Inhabited

/-- Symbolic per-element transform of the accumulator value `x`. -/
inductive EpV where
  | x
  | un (op : HMapOp) (a : EpV)
  | binC (op : HMapOp) (a : EpV) (k : EpC)
  | binSelf (op : HMapOp) (a : EpV)
  deriving Repr, DecidableEq, Inhabited

def EpC.interp (u32s : Nat → BitVec 32) : EpC → BitVec 32
  | .u32 p => u32s p
  | .zero => 0#32

def EpV.interp (u32s : Nat → BitVec 32) : EpV → BitVec 32 → BitVec 32
  | .x => fun v => v
  | .un op a => fun v => bvEvalValuOp (lowerMapOp op) (a.interp u32s v) 0#32 0#32
  | .binC op a k => fun v => bvEvalValuOp (lowerMapOp op) (a.interp u32s v) (k.interp u32s) 0#32
  | .binSelf op a => fun v => bvEvalValuOp (lowerMapOp op) (a.interp u32s v) (a.interp u32s v) 0#32

structure EpState where
  acc : EpV := .x
  scratch : List (TileReg × EpC) := []
  deriving Repr, DecidableEq, Inhabited

/-- Scratch-tile side condition of the library lemmas (decidable form). -/
def scratchOk (s : TileReg) : Bool :=
  !s.isAccum && (s.id == 0 || (decide (18 ≤ s.id) && decide (s.id ≤ 36))) && s.dwords == 8

omit [OpLean.Lang.HwFp] in
theorem scratchOk_spec {s : TileReg} (h : scratchOk s = true) :
    ¬s.isAccum ∧ (s.id = 0 ∨ (18 ≤ s.id ∧ s.id ≤ 36)) ∧ s.dwords = 8 := by
  simp only [scratchOk, Bool.and_eq_true, Bool.not_eq_true', Bool.or_eq_true, beq_iff_eq,
    decide_eq_true_eq] at h
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  exact ⟨by simp [h1], h2, h3⟩

omit [OpLean.Lang.HwFp] in
theorem scratch_base {s : TileReg} (h : scratchOk s = true) : tileRegBase s = 8 + 4 * s.id := by
  have hs := scratchOk_spec h
  simp only [tileRegBase, hs.1, Bool.false_eq_true, ↓reduceIte]
  have hIdLt : s.id < 40 := by rcases hs.2.1 with h0 | h18 <;> omega
  rw [Nat.mod_eq_of_lt hIdLt]

omit [OpLean.Lang.HwFp] in
theorem scratch_outside_acc {s : TileReg} (h : scratchOk s = true) :
    ∀ d < 8, tileRegBase s + d < 16 ∨ 80 ≤ tileRegBase s + d := by
  intro d hd
  have hs := scratchOk_spec h
  rw [scratch_base h]
  rcases hs.2.1 with h0 | h18
  · left; omega
  · right; omega

/-- Two scratch tiles occupy disjoint physical register ranges. -/
def scratchDisjoint (s t : TileReg) : Bool :=
  decide (s.id + 2 ≤ t.id) || decide (t.id + 2 ≤ s.id)

def lookupScratch : List (TileReg × EpC) → TileReg → Option EpC
  | [], _ => none
  | (t, k) :: rest, s => if t = s then some k else lookupScratch rest s

/-- Write scratch tile `s` with constant `k`; entries overlapping `s` are dropped. -/
def setScratch (s : TileReg) (k : EpC) (sc : List (TileReg × EpC)) : List (TileReg × EpC) :=
  (s, k) :: sc.filter (fun p => scratchDisjoint s p.1)

/-- One 8-accumulator elementwise sweep. -/
inductive AccOp where
  | self (op : HMapOp) (flops : Nat)
  | scr (op : HMapOp) (t : TileReg) (flops : Nat)
  deriving Repr, DecidableEq, Inhabited

def AccOp.toStmt : AccOp → HStmt
  | .self op f => mkFastAcc8Seq (fun acc => .tileMapElem acc op (.reg acc) (.reg acc) f)
  | .scr op t f => mkFastAcc8Seq (fun acc => .tileMapElem acc op (.reg acc) (.reg t) f)

/-- Recognise an 8-accumulator sweep (checked by `HStmt` decidable equality). -/
def acc8Op? (s : HStmt) : Option AccOp :=
  let cands : List AccOp :=
    match s with
    | .seq (.tileMapElem _ op _ (.reg t) f) _ => [.self op f, .scr op t f]
    | _ => []
  cands.find? (fun o => decide (s = o.toStmt))

omit [OpLean.Lang.HwFp] in
theorem acc8Op?_spec {s : HStmt} {o : AccOp} (h : acc8Op? s = some o) : s = o.toStmt := by
  unfold acc8Op? at h
  have := List.find?_some h
  simpa using this

def epAcc8 (o : AccOp) (a : EpState) : Option EpState :=
  match o with
  | .self op _ =>
      if op.isUnaryWgMat then some { a with acc := .un op a.acc }
      else if op.isBinaryWgMat then some { a with acc := .binSelf op a.acc }
      else none
  | .scr op t _ =>
      if op.isBinaryWgMat ∧ op.isUnaryWgMat = false then
        (lookupScratch a.scratch t).map fun k => { a with acc := .binC op a.acc k }
      else none

/-- Leaf statements of an epilogue (scratch broadcasts / zeroing). -/
def epLeaf (s : HStmt) (a : EpState) : Option EpState :=
  match s with
  | .skip => some a
  | .tileZero t => if scratchOk t then some { a with scratch := setScratch t .zero a.scratch } else none
  | .tileMapElem t op src0 src1 flops =>
      if op = .mov ∧ src1 = .reg t ∧ flops = 0 then
        match src0 with
        | .u32Param p =>
            if scratchOk t then some { a with scratch := setScratch t (.u32 p) a.scratch } else none
        | _ => none
      else none
  | _ => none

def epStep : HStmt → EpState → Option EpState
  | .seq s₁ s₂, a =>
      match acc8Op? (.seq s₁ s₂) with
      | some o => epAcc8 o a
      | none => (epStep s₁ a).bind (epStep s₂)
  | s, a => epLeaf s a

-- ===========================================================================
-- Soundness
-- ===========================================================================

section Sound
variable (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) (kComp : Nat) (u32s : Nat → BitVec 32)

def EpAbs (a : EpState) (st : HWgMatrixState 8) : Prop :=
  st.u32s = u32s ∧
  FastAccTransformInv wgX wgY Amat BmatT kComp (a.acc.interp u32s) st ∧
  ∀ t k, lookupScratch a.scratch t = some k → scratchOk t = true ∧ ScratchValOk t (k.interp u32s) st

omit [OpLean.Lang.HwFp] in
theorem lookupScratch_setScratch {s t : TileReg} {k k' : EpC} {sc : List (TileReg × EpC)}
    (h : lookupScratch (setScratch s k sc) t = some k') :
    (s = t ∧ k' = k) ∨ (s ≠ t ∧ scratchDisjoint s t = true ∧ lookupScratch sc t = some k') := by
  simp only [setScratch, lookupScratch] at h
  by_cases hst : s = t
  · left; simp only [hst, ite_true, Option.some.injEq] at h; exact ⟨hst, h.symm⟩
  · right
    simp only [hst, ite_false] at h
    refine ⟨hst, ?_⟩
    induction sc with
    | nil => simp [List.filter, lookupScratch] at h
    | cons p rest ih =>
        obtain ⟨t', k''⟩ := p
        simp only [List.filter] at h
        by_cases hd : scratchDisjoint s t' = true
        · simp only [hd, lookupScratch] at h
          by_cases ht : t' = t
          · subst ht; simp only [ite_true, Option.some.injEq] at h
            exact ⟨hd, by simp [lookupScratch, h]⟩
          · simp only [ht, ite_false] at h
            obtain ⟨h1, h2⟩ := ih h
            exact ⟨h1, by simp [lookupScratch, ht, h2]⟩
        · simp only [Bool.not_eq_true] at hd
          simp only [hd] at h
          obtain ⟨h1, h2⟩ := ih h
          by_cases ht : t' = t
          · subst ht; rw [hd] at h1; cases h1
          · exact ⟨h1, by simp [lookupScratch, ht, h2]⟩

theorem epAbs_setScratch {a : EpState} {st st' : HWgMatrixState 8} (hA : EpAbs wgX wgY Amat BmatT kComp u32s a st)
    (s : TileReg) (hs : scratchOk s = true) (k : EpC)
    (hU : st'.u32s = st.u32s)
    (hKeep : ∀ (w : Fin 8) (l : Fin 32) (r : Nat), (∀ d < 8, r ≠ tileRegBase s + d) →
      st'.vregs w l r = st.vregs w l r)
    (hKeepAcc : ∀ (w : Fin 8) (l : Fin 32) (r : Nat), 16 ≤ r → r < 80 → st'.vregs w l r = st.vregs w l r)
    (hNew : ScratchValOk s (k.interp u32s) st') :
    EpAbs wgX wgY Amat BmatT kComp u32s { a with scratch := setScratch s k a.scratch } st' := by
  obtain ⟨hU0, hAcc, hSc⟩ := hA
  refine ⟨hU.trans hU0, fastAcc_preserve_of_scratch hAcc hKeepAcc, fun t k' hl => ?_⟩
  rcases lookupScratch_setScratch hl with ⟨rfl, rfl⟩ | ⟨_, hd, hl'⟩
  · exact ⟨hs, hNew⟩
  · obtain ⟨ht, hv⟩ := hSc t k' hl'
    refine ⟨ht, fun w l ele hele => ?_⟩
    rw [hKeep w l _ (fun d hd' => ?_)]
    · exact hv w l ele hele
    · rw [scratch_base hs, scratch_base ht]
      simp only [scratchDisjoint, Bool.or_eq_true, decide_eq_true_eq] at hd
      omega

theorem epAbs_acc {a : EpState} {st st' : HWgMatrixState 8} (hA : EpAbs wgX wgY Amat BmatT kComp u32s a st)
    (v : EpV) (hU : st'.u32s = st.u32s)
    (hKeep : ∀ (w : Fin 8) (l : Fin 32) (r : Nat), (r < 16 ∨ 80 ≤ r) → st'.vregs w l r = st.vregs w l r)
    (hAcc' : FastAccTransformInv wgX wgY Amat BmatT kComp (v.interp u32s) st') :
    EpAbs wgX wgY Amat BmatT kComp u32s { a with acc := v } st' := by
  obtain ⟨hU0, _, hSc⟩ := hA
  refine ⟨hU.trans hU0, hAcc', fun t k hl => ?_⟩
  obtain ⟨ht, hv⟩ := hSc t k hl
  refine ⟨ht, fun w l ele hele => ?_⟩
  rw [hKeep w l _ (scratch_outside_acc ht ele hele)]
  exact hv w l ele hele

/-- Continuation shape shared by all epilogue rules. -/
abbrev EpCont (a' : EpState) (st : HWgMatrixState 8) (Q : HWgMatrixState 8 → Prop) : Prop :=
  ∀ st' : HWgMatrixState 8, st'.hbm = st.hbm → st'.wgX = st.wgX → st'.wgY = st.wgY →
    st'.ptrs = st.ptrs → st'.u32s = st.u32s → EpAbs wgX wgY Amat BmatT kComp u32s a' st' → Q st'

theorem epAcc8_sound (hk : HKernel) (o : AccOp) (a a' : EpState) (h : epAcc8 o a = some a')
    (st : HWgMatrixState 8) (Q : HWgMatrixState 8 → Prop)
    (hA : EpAbs wgX wgY Amat BmatT kComp u32s a st) (hQ : EpCont wgX wgY Amat BmatT kComp u32s a' st Q) :
    HWgMatrixExecWP hk 8 o.toStmt st Q := by
  cases o with
  | self op f =>
      simp only [epAcc8] at h
      by_cases hUn : op.isUnaryWgMat = true
      · simp only [hUn, ite_true, Option.some.injEq] at h; subst h
        exact tileMapElem_acc8_unary_ok hk op hUn f wgX wgY kComp Amat BmatT _ st hA.2.1
          fun st' h1 _ h3 h4 h5 h6 _ _ hK hAcc' =>
            hQ st' h1 h3 h4 h5 h6 (epAbs_acc wgX wgY Amat BmatT kComp u32s hA _ h6 hK hAcc')
      · simp only [hUn, Bool.false_eq_true, ite_false] at h
        by_cases hBin : op.isBinaryWgMat = true
        · simp only [hBin, ite_true, Option.some.injEq] at h; subst h
          have hNotUn : op.isUnaryWgMat = false := by simpa using hUn
          exact tileMapElem_acc8_binary_self_ok hk op hBin hNotUn f wgX wgY kComp Amat BmatT _ st hA.2.1
            fun st' h1 _ h3 h4 h5 h6 _ _ hK hAcc' =>
              hQ st' h1 h3 h4 h5 h6 (epAbs_acc wgX wgY Amat BmatT kComp u32s hA _ h6 hK hAcc')
        · simp [hBin] at h
  | scr op t f =>
      simp only [epAcc8] at h
      split at h
      · rename_i hc
        obtain ⟨hBin, hNotUn⟩ := hc
        simp only [Option.map_eq_some_iff] at h
        obtain ⟨k, hk', rfl⟩ := h
        obtain ⟨ht, hv⟩ := hA.2.2 t k hk'
        exact tileMapElem_acc8_binary_reg_ok hk op hBin hNotUn t (scratchOk_spec ht) (k.interp u32s) f
          wgX wgY kComp Amat BmatT _ st hv hA.2.1
          fun st' h1 _ h3 h4 h5 h6 _ _ hK hAcc' =>
            hQ st' h1 h3 h4 h5 h6 (epAbs_acc wgX wgY Amat BmatT kComp u32s hA _ h6 hK hAcc')
      · simp at h

theorem epStep_sound (hk : HKernel) :
    ∀ (s : HStmt) (a a' : EpState), epStep s a = some a' →
    ∀ (st : HWgMatrixState 8) (Q : HWgMatrixState 8 → Prop),
      EpAbs wgX wgY Amat BmatT kComp u32s a st → EpCont wgX wgY Amat BmatT kComp u32s a' st Q →
      HWgMatrixExecWP hk 8 s st Q := by
  intro s
  induction s with
  | seq s₁ s₂ ih₁ ih₂ =>
      intro a a' h st Q hA hQ
      simp only [epStep] at h
      cases ho : acc8Op? (.seq s₁ s₂) with
      | some o =>
          rw [ho] at h
          rw [acc8Op?_spec ho]
          exact epAcc8_sound wgX wgY Amat BmatT kComp u32s hk o a a' h st Q hA hQ
      | none =>
          rw [ho] at h
          simp only [Option.bind_eq_some_iff] at h
          obtain ⟨a1, h1, h2⟩ := h
          refine .seq (fun st1 => st1.hbm = st.hbm ∧ st1.wgX = st.wgX ∧ st1.wgY = st.wgY ∧
              st1.ptrs = st.ptrs ∧ st1.u32s = st.u32s ∧ EpAbs wgX wgY Amat BmatT kComp u32s a1 st1) Q
            (ih₁ a a1 h1 st _ hA (fun st' e1 e2 e3 e4 e5 hA' => ⟨e1, e2, e3, e4, e5, hA'⟩)) ?_
          rintro st1 ⟨e1, e2, e3, e4, e5, hA1⟩
          exact ih₂ a1 a' h2 st1 Q hA1 (fun st' f1 f2 f3 f4 f5 hA' =>
            hQ st' (f1.trans e1) (f2.trans e2) (f3.trans e3) (f4.trans e4) (f5.trans e5) hA')
  | skip =>
      intro a a' h st Q hA hQ
      simp only [epStep, epLeaf, Option.some.injEq] at h; subst h
      exact .skip st (hQ st rfl rfl rfl rfl rfl hA)
  | tileZero t =>
      intro a a' h st Q hA hQ
      simp only [epStep, epLeaf] at h
      split at h
      · rename_i hs
        simp only [Option.some.injEq] at h; subst h
        exact tileZero_scratch_ok t (scratchOk_spec hs) st
          fun st' h1 _ h3 h4 h5 h6 _ _ hK hKA hNew =>
            hQ st' h1 h3 h4 h5 h6
              (epAbs_setScratch wgX wgY Amat BmatT kComp u32s hA t hs .zero h6 hK hKA hNew)
      · simp at h
  | tileMapElem t op src0 src1 flops =>
      intro a a' h st Q hA hQ
      simp only [epStep, epLeaf] at h
      split at h
      · rename_i hc
        obtain ⟨rfl, rfl, rfl⟩ := hc
        cases src0 with
        | u32Param p =>
            simp only at h
            split at h
            · rename_i hs
              simp only [Option.some.injEq] at h; subst h
              exact tileBroadcast_u32Param_scratch_ok t (scratchOk_spec hs) p st
                fun st' h1 _ h3 h4 h5 h6 _ _ hK hKA hNew => by
                  refine hQ st' h1 h3 h4 h5 h6
                    (epAbs_setScratch wgX wgY Amat BmatT kComp u32s hA t hs (.u32 p) h6 hK hKA ?_)
                  simpa [EpC.interp, hA.1] using hNew
            · simp at h
        | reg _ => simp at h
        | negInf => simp at h
      · simp at h
  | parGrid => intro a a' h; simp [epStep, epLeaf] at h
  | forLoop => intro a a' h; simp [epStep, epLeaf] at h
  | pipelinedLoop => intro a a' h; simp [epStep, epLeaf] at h
  | condBranch => intro a a' h; simp [epStep, epLeaf] at h
  | loadTile => intro a a' h; simp [epStep, epLeaf] at h
  | storeTile => intro a a' h; simp [epStep, epLeaf] at h
  | loadMatrixTile => intro a a' h; simp [epStep, epLeaf] at h
  | storeMatrixTile => intro a a' h; simp [epStep, epLeaf] at h
  | loadTileTail => intro a a' h; simp [epStep, epLeaf] at h
  | storeTileTail => intro a a' h; simp [epStep, epLeaf] at h
  | stageToSmem => intro a a' h; simp [epStep, epLeaf] at h
  | loadFromSmem => intro a a' h; simp [epStep, epLeaf] at h
  | tileMap => intro a a' h; simp [epStep, epLeaf] at h
  | tileRowReduce16 => intro a a' h; simp [epStep, epLeaf] at h
  | tilePackBf16ToSmem => intro a a' h; simp [epStep, epLeaf] at h
  | tileContract => intro a a' h; simp [epStep, epLeaf] at h
  | tileReduce => intro a a' h; simp [epStep, epLeaf] at h
  | tileScan => intro a a' h; simp [epStep, epLeaf] at h
  | loadRows => intro a a' h; simp [epStep, epLeaf] at h
  | storeRows => intro a a' h; simp [epStep, epLeaf] at h
  | syncThreads => intro a a' h; simp [epStep, epLeaf] at h

end Sound

/-- **Epilogue obligation from symbolic evaluation.** Discharges the `hEp` premise of
`wgFastGemm128_epilogue_execWP` / `wgFastGemm128_epilogue_refines_hbm_bv` for any epilogue the
evaluator accepts, with the extracted transform `aF.acc.interp u32s`. -/
theorem fastEpilogue_hEp_of_sym (hk : HKernel) (ep : HStmt) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat)
    (Amat BmatT : Nat → Nat → BitVec 16) (aF : EpState) (hSym : epStep ep {} = some aF)
    (f : BitVec 32 → BitVec 32) (hf : ∀ x, aF.acc.interp u32s x = f x) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP hk 8 ep stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) f stAfter) := by
  intro stPost hH hX hY hP hU hAcc
  have hfEq : aF.acc.interp u32s = f := funext hf
  refine epStep_sound wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) u32s hk ep {} aF hSym stPost _
    ⟨hU, fastAccInv_to_transform hAcc, fun t k h => by simp [lookupScratch] at h⟩ ?_
  intro st' h1 h3 h4 h5 h6 hA'
  exact ⟨h1.trans hH, h3.trans hX, h4.trans hY, h5.trans hP, h6.trans hU, hfEq ▸ hA'.2.1⟩

/-- **End-to-end GEMM-with-epilogue theorem from symbolic evaluation**: the machine-level
(`BvWgExec`, all wave interleavings) functional theorem with HBM frame, for any epilogue accepted
by `epStep`; the only kernel-specific input is the spec transform `f` and `hf : extracted = f`. -/
theorem fastGemm128_epilogue_auto
    (name gridName : String) (extraU32Params : List String) (ep : HStmt)
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel (mkFastGemm128HK name gridName extraU32Params (some ep)))
    (hWf : (mkFastGemm128HK name gridName extraU32Params (some ep)).wfForWgMatrixRefinement 8 = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hEpLims : ∀ lims, collectPipelinedLoopLims (["K", "N", "KH"] ++ extraU32Params) u32s ep lims = lims)
    (hka : HKernelKernargMatches (mkFastGemm128HK name gridName extraU32Params (some ep)) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    {aF : EpState} (hSym : epStep ep {} = some aF)
    (f : BitVec 32 → BitVec 32) (hf : ∀ x, aF.acc.interp u32s x = f x) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState 8 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          f (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv name gridName extraU32Params (some ep) vk hVk hWf
    ptrs u32s kernarg (fun _ h lims => by cases h; exact hEpLims lims) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC f
    (fastEpilogue_hEp_of_sym _ ep ptrs u32s hbmInit wgX wgY Amat BmatT aF hSym f hf)

/-- Closes `hf : extracted transform = spec` (ops are unfolded only through `lowerMapOp`). -/
macro "oplean_ep_spec" : tactic => `(tactic| (
  intro x
  simp only [EpV.interp, EpC.interp, lowerMapOp, bvEvalValuOp, id_eq]
  try rfl))

/-- Spec-form variant of `fastGemm128_epilogue_auto`: the user's spec is any function of the output
coordinates; the obligation is that the extracted transform applied to the bit-exact dot product
equals it (closed by `oplean_ep_spec`). This is the form used by `oplean_gemm_auto`. -/
theorem fastGemm128_epilogue_auto_spec
    (name gridName : String) (extraU32Params : List String) (ep : HStmt)
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel (mkFastGemm128HK name gridName extraU32Params (some ep)))
    (hWf : (mkFastGemm128HK name gridName extraU32Params (some ep)).wfForWgMatrixRefinement 8 = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hEpLims : ∀ lims, collectPipelinedLoopLims (["K", "N", "KH"] ++ extraU32Params) u32s ep lims = lims)
    (hka : HKernelKernargMatches (mkFastGemm128HK name gridName extraU32Params (some ep)) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    {aF : EpState} (hSym : epStep ep {} = some aF)
    (spec : Nat → Nat → BitVec 32)
    (hSpec : ∀ r c, aF.acc.interp u32s
      (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) = spec r c) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState 8 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          spec r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hEx, hV, hF⟩ := fastGemm128_epilogue_auto name gridName extraU32Params ep vk hVk hWf
    ptrs u32s kernarg hEpLims hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128
    hBoundC hSym (aF.acc.interp u32s) (fun _ => rfl)
  exact ⟨stF, hEx, fun r c hr hc => (hV r c hr hc).trans (hSpec r c), hF⟩

/-- Proves the machine-level functional theorem (values + HBM frame) of a `128×128` GEMM-with-
epilogue kernel from its statement: the epilogue is evaluated by the verified `epStep` (kernel
reduction) and the spec is matched against the extracted transform. -/
macro "oplean_gemm_auto" vk:term:max wf:term:max : tactic => `(tactic| (
  refine fastGemm128_epilogue_auto_spec _ _ _ _ $vk rfl $wf _ _ _ (fun _ => rfl) (by assumption)
    _ _ _ _ _ _ (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
    (by assumption) (by rfl) _ ?_
  intro r c
  simp only [EpV.interp, EpC.interp, lowerMapOp, bvEvalValuOp, id_eq]
  try rfl))

end OpLean.High.Auto
