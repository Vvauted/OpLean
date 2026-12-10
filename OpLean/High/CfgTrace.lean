/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CfgAsyncDefs
public import OpLean.High.AsyncStraight
public import OpLean.Lang.CfgAsync

/-!
# Lock-Step Traces of Structured Programs on the Compiled CFG (`OpLean.High.CfgTrace`)

`GTrace g st tr` gives the instruction trace of a structured program `g` along its lock-step run;
`compileStmtAux` compiles `g` to a control-flow graph. This file relates the two:

* `TraceRefines st σ tr`: the machine trace `σ` is the trace `tr` with (a) extra operations of
  empty footprint whose lock-step effect is the identity inserted (branches, `s_nop`, waits) and
  (b) some operations replaced by operations of empty footprint with the same lock-step effect at
  that point (`s_cmp…` for `privSetScc b`, `s_add_imm1 iter iter` for `privBumpIter iter`).
  `TraceRefines.lockRun`: both have the same lock-step run; `TraceRefines.drf`: race freedom
  along the lock-step run transfers from `tr` to `σ`.
* `GTrace.lockPath`: the compiled CFG has a lock-step walk (`LockPath`) from the entry block to the
  exit block whose instruction sequence, read as a machine trace by `cfgItem`, refines the
  structured trace. `LockPath` needs the condition flag to be uniform across waves after every
  instruction; this holds after the compiled `s_cmp` of every header (by the `GTrace` premises),
  but not after a user `letScalar … cmpLt` statement or at the start, so the theorem assumes
  `SccUniformAlong tr st` (uniform flag at every point of the lock-step run of `tr`).
* `cfgItem_ops_local`: every operation of a trace `σ.map cfgItem` is local.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Trace Refinement
-- ===========================================================================

/-- `TraceRefines st σ tr`: along the lock-step run from `st`, the machine trace `σ` is `tr` with
operations of empty footprint and identity lock-step effect inserted (`insert`), and some
operations replaced by operations of empty footprint with the same lock-step effect at that point
(`replace`). Barriers and all other operations are kept (`keep`). -/
inductive TraceRefines {NW W : Nat} : BvWorkgroupState NW W → MProg W → MProg W → Prop where
  | nil (st : BvWorkgroupState NW W) : TraceRefines st [] []
  | insert {st : BvWorkgroupState NW W} {o : WaveOp W} {σ tr : MProg W} :
      (∀ p, o.fp p = MemFp.empty) → MProg.lockRun [MItem.op o] st = st →
      TraceRefines st σ tr → TraceRefines st (MItem.op o :: σ) tr
  | keep {st : BvWorkgroupState NW W} (x : MItem W) {σ tr : MProg W} :
      TraceRefines (MProg.lockRun [x] st) σ tr → TraceRefines st (x :: σ) (x :: tr)
  | replace {st : BvWorkgroupState NW W} {o o' : WaveOp W} {σ tr : MProg W} :
      (∀ p, o.fp p = MemFp.empty) →
      MProg.lockRun [MItem.op o] st = MProg.lockRun [MItem.op o'] st →
      TraceRefines (MProg.lockRun [MItem.op o] st) σ tr →
      TraceRefines st (MItem.op o :: σ) (MItem.op o' :: tr)

omit [OpLean.Lang.HwFp] in
/-- A refining trace has the same lock-step run. -/
theorem TraceRefines.lockRun {NW W : Nat} {st : BvWorkgroupState NW W} {σ tr : MProg W}
    (h : TraceRefines st σ tr) : MProg.lockRun σ st = MProg.lockRun tr st := by
  induction h with
  | nil => rfl
  | insert _ hid _ ih => rw [MProg.lockRun_cons, hid, ih]
  | keep x _ ih => rw [MProg.lockRun_cons, ih]; exact (MProg.lockRun_cons _ _ _).symm
  | replace _ he _ ih =>
      rw [MProg.lockRun_cons, ih, he]; exact (MProg.lockRun_cons _ _ _).symm

omit [OpLean.Lang.HwFp] in
/-- Refinement composes along concatenation. -/
theorem TraceRefines.append {NW W : Nat} {st : BvWorkgroupState NW W} {σ₁ tr₁ σ₂ tr₂ : MProg W}
    (h₁ : TraceRefines st σ₁ tr₁) (h₂ : TraceRefines (MProg.lockRun tr₁ st) σ₂ tr₂) :
    TraceRefines st (σ₁ ++ σ₂) (tr₁ ++ tr₂) := by
  revert h₂
  induction h₁ with
  | nil => exact id
  | insert hfp hid _ ih => exact fun h₂ => .insert hfp hid (ih h₂)
  | keep x _ ih => exact fun h₂ => .keep x (ih (by rwa [MProg.lockRun_cons] at h₂))
  | replace hfp he _ ih =>
      exact fun h₂ => .replace hfp he (ih (by rwa [MProg.lockRun_cons, ← he] at h₂))

omit [OpLean.Lang.HwFp] in
/-- Every item of a refining trace either is an operation with empty footprint, or corresponds to
an equal item of the refined trace at an equal lock-step state and in the same barrier segment. -/
theorem TraceRefines.pos {NW W : Nat} {st : BvWorkgroupState NW W} {σ tr : MProg W}
    (h : TraceRefines st σ tr) :
    ∀ (k : Nat) (x : MItem W), σ[k]? = some x →
      (∃ o, x = MItem.op o ∧ ∀ p, o.fp p = MemFp.empty) ∨
      ∃ j, tr[j]? = some x ∧ MProg.lockAt σ st k = MProg.lockAt tr st j ∧
        MProg.epochOf σ k = MProg.epochOf tr j := by
  induction h with
  | nil => intro k x hk; simp at hk
  | @insert st o σ tr hfp hid _ ih =>
      intro k x hk
      cases k with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
          exact Or.inl ⟨o, hk.symm, hfp⟩
      | succ k =>
          simp only [List.getElem?_cons_succ] at hk
          rcases ih k x hk with h' | ⟨j, hj, hs, he⟩
          · exact Or.inl h'
          · refine Or.inr ⟨j, hj, ?_, ?_⟩
            · rw [MProg.lockAt_cons_succ, hid]; exact hs
            · rw [MProg.epochOf_cons_op_succ]; exact he
  | @keep st y σ tr _ ih =>
      intro k x hk
      cases k with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
          subst hk
          exact Or.inr ⟨0, rfl, rfl, rfl⟩
      | succ k =>
          simp only [List.getElem?_cons_succ] at hk
          rcases ih k x hk with h' | ⟨j, hj, hs, he⟩
          · exact Or.inl h'
          · refine Or.inr ⟨j + 1, by simpa using hj, ?_, ?_⟩
            · rw [MProg.lockAt_cons_succ, MProg.lockAt_cons_succ]; exact hs
            · rw [MProg.epochOf_cons_succ, MProg.epochOf_cons_succ, he]
  | @replace st o o' σ tr hfp he _ ih =>
      intro k x hk
      cases k with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
          exact Or.inl ⟨o, hk.symm, hfp⟩
      | succ k =>
          simp only [List.getElem?_cons_succ] at hk
          rcases ih k x hk with h' | ⟨j, hj, hs, he'⟩
          · exact Or.inl h'
          · refine Or.inr ⟨j + 1, by simpa using hj, ?_, ?_⟩
            · rw [MProg.lockAt_cons_succ, MProg.lockAt_cons_succ, ← he]; exact hs
            · rw [MProg.epochOf_cons_op_succ, MProg.epochOf_cons_op_succ]; exact he'

omit [OpLean.Lang.HwFp] in
/-- **Race freedom transfers to a refining trace.** -/
theorem TraceRefines.drf {NW W : Nat} {st : BvWorkgroupState NW W} {σ tr : MProg W}
    (h : TraceRefines st σ tr) (hD : DrfAlongLockstep tr st) : DrfAlongLockstep σ st := by
  intro k₁ k₂ o₁ o₂ u₁ u₂ h₁ h₂ he hu
  rcases h.pos k₁ _ h₁ with ⟨o, ho, hfp⟩ | ⟨j₁, hj₁, hs₁, he₁⟩
  · cases ho
    refine ⟨fun a ha => ?_, fun a ha => ?_⟩
    · rw [hfp] at ha; exact False.elim ha
    · rw [hfp] at ha; exact False.elim ha
  rcases h.pos k₂ _ h₂ with ⟨o, ho, hfp⟩ | ⟨j₂, hj₂, hs₂, he₂⟩
  · cases ho
    refine ⟨fun a _ hor => ?_, fun a _ hor => ?_⟩
    · rw [hfp] at hor; rcases hor with hor | hor <;> exact False.elim hor
    · rw [hfp] at hor; rcases hor with hor | hor <;> exact False.elim hor
  rw [hs₁, hs₂]
  exact hD j₁ j₂ o₁ o₂ u₁ u₂ hj₁ hj₂ (he₁.symm.trans (he.trans he₂)) hu

-- ===========================================================================
-- 2. Uniform Condition Flag
-- ===========================================================================

/-- Every wave holds the same condition flag. -/
def SccUniform {NW W : Nat} (st : BvWorkgroupState NW W) : Prop :=
  ∃ b : Bool, ∀ w : Fin NW, (st.waves w).scc = b

/-- The condition flag is uniform across waves at every point of the lock-step run of `tr`. -/
def SccUniformAlong {NW W : Nat} (tr : MProg W) (st : BvWorkgroupState NW W) : Prop :=
  ∀ k : Nat, SccUniform (MProg.lockAt tr st k)

omit [OpLean.Lang.HwFp] in
theorem SccUniformAlong.head {NW W : Nat} {tr : MProg W} {st : BvWorkgroupState NW W}
    (h : SccUniformAlong tr st) : SccUniform st := h 0

omit [OpLean.Lang.HwFp] in
theorem SccUniformAlong.cons {NW W : Nat} {x : MItem W} {tr : MProg W}
    {st st' : BvWorkgroupState NW W} (h : SccUniformAlong (x :: tr) st)
    (he : MProg.lockRun [x] st = st') : SccUniformAlong tr st' := fun k => by
  have := h (k + 1)
  rwa [MProg.lockAt_cons_succ, he] at this

omit [OpLean.Lang.HwFp] in
theorem SccUniformAlong.right {NW W : Nat} {tr₁ tr₂ : MProg W} {st st' : BvWorkgroupState NW W}
    (h : SccUniformAlong (tr₁ ++ tr₂) st) (he : MProg.lockRun tr₁ st = st') :
    SccUniformAlong tr₂ st' := fun k => by
  have := h (tr₁.length + k)
  rwa [MProg.lockAt_append_right, he] at this

omit [OpLean.Lang.HwFp] in
theorem SccUniformAlong.left {NW W : Nat} {tr₁ tr₂ : MProg W} {st : BvWorkgroupState NW W}
    (h : SccUniformAlong (tr₁ ++ tr₂) st) : SccUniformAlong tr₁ st := fun k => by
  rcases Nat.le_total k tr₁.length with hk | hk
  · have := h k
    rwa [MProg.lockAt_append_left _ _ _ hk] at this
  · have := h tr₁.length
    rw [MProg.lockAt_append_left _ _ _ (Nat.le_refl _)] at this
    unfold MProg.lockAt at this ⊢
    rw [List.take_of_length_le hk]
    rwa [List.take_length] at this

omit [OpLean.Lang.HwFp] in
theorem SccUniformAlong.last {NW W : Nat} {tr : MProg W} {st : BvWorkgroupState NW W}
    (h : SccUniformAlong tr st) : SccUniform (MProg.lockRun tr st) := by
  have := h tr.length
  unfold MProg.lockAt at this
  rwa [List.take_length] at this

-- ===========================================================================
-- 3. Lock-Step Effect of the Compiled Control Instructions
-- ===========================================================================

/-- Control instructions that `execBvInstr` treats as the identity (and that the compiler emits). -/
private def IsCtrl : Cdna3Instr → Prop
  | .sNop | .sWaitcnt .. | .sWaitcntVscnt _ | .sBranch _ | .sCbranchScc1 _ | .sCbranchScc0 _ =>
      True
  | _ => False

private theorem IsCtrl.facts {NW W : Nat} {ins : Cdna3Instr} (h : IsCtrl ins)
    (st : BvWorkgroupState NW W) :
    cfgItem (W := W) ins = MItem.op (instrOp ins) ∧
      (∀ p : BvWavePriv W, (instrOp ins).fp p = MemFp.empty) ∧
      MProg.lockRun [MItem.op (instrOp ins)] st = st := by
  cases ins <;> first
    | exact False.elim h
    | exact ⟨rfl, fun _ => rfl, by rw [MProg.lockRun_instrOp_private _ rfl]; rfl⟩

theorem cfgItem_of_ne_barrier {W : Nat} {ins : Cdna3Instr} (h : ins ≠ .sBarrier) :
    cfgItem (W := W) ins = MItem.op (instrOp ins) := by
  cases ins <;> first | exact absurd rfl h | rfl

/-- `s_cmp_lt_u32` with a guard that holds in every wave sets every wave's flag. -/
theorem lockRun_cmpLt_true {NW W : Nat} {st : BvWorkgroupState NW W} {i l : Nat}
    (hc : ∀ w : Fin NW, (st.waves w).sgprs i < (st.waves w).sgprs l) :
    MProg.lockRun [MItem.op (instrOp (W := W) (.sCmpLtU32 i l))] st = setAllWavesScc st true := by
  rw [MProg.lockRun_instrOp_private _ rfl]
  refine BvWorkgroupState.ext_fields rfl rfl rfl
    (funext fun w => BvWavePriv.ext_fields rfl rfl rfl ?_)
  show decide ((st.waves w).sgprs i < (st.waves w).sgprs l) = true
  exact decide_eq_true (hc w)

theorem lockRun_cmpLt_false {NW W : Nat} {st : BvWorkgroupState NW W} {i l : Nat}
    (hc : ∀ w : Fin NW, ¬ (st.waves w).sgprs i < (st.waves w).sgprs l) :
    MProg.lockRun [MItem.op (instrOp (W := W) (.sCmpLtU32 i l))] st = setAllWavesScc st false := by
  rw [MProg.lockRun_instrOp_private _ rfl]
  refine BvWorkgroupState.ext_fields rfl rfl rfl
    (funext fun w => BvWavePriv.ext_fields rfl rfl rfl ?_)
  show decide ((st.waves w).sgprs i < (st.waves w).sgprs l) = false
  exact decide_eq_false (hc w)

theorem lockRun_cmpLg_true {NW W : Nat} {st : BvWorkgroupState NW W} {c : Nat}
    (hc : ∀ w : Fin NW, (st.waves w).sgprs c ≠ 0#32) :
    MProg.lockRun [MItem.op (instrOp (W := W) (.sCmpLgZeroU32 c))] st = setAllWavesScc st true := by
  rw [MProg.lockRun_instrOp_private _ rfl]
  refine BvWorkgroupState.ext_fields rfl rfl rfl
    (funext fun w => BvWavePriv.ext_fields rfl rfl rfl ?_)
  show decide ((st.waves w).sgprs c ≠ 0#32) = true
  exact decide_eq_true (hc w)

theorem lockRun_cmpLg_false {NW W : Nat} {st : BvWorkgroupState NW W} {c : Nat}
    (hc : ∀ w : Fin NW, (st.waves w).sgprs c = 0#32) :
    MProg.lockRun [MItem.op (instrOp (W := W) (.sCmpLgZeroU32 c))] st =
      setAllWavesScc st false := by
  rw [MProg.lockRun_instrOp_private _ rfl]
  refine BvWorkgroupState.ext_fields rfl rfl rfl
    (funext fun w => BvWavePriv.ext_fields rfl rfl rfl ?_)
  show decide ((st.waves w).sgprs c ≠ 0#32) = false
  exact decide_eq_false (fun h => h (hc w))

/-- `s_add_u32 iter, iter, 1` is the loop-counter increment `privBumpIter iter`. -/
theorem lockRun_addImm1 {NW W : Nat} (i : Nat) (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op (instrOp (W := W) (.sAddImm1U32 i i))] st = bumpAllWavesIter st i := by
  rw [MProg.lockRun_instrOp_private _ rfl]
  rfl

-- ===========================================================================
-- 4. Lock-Step Walks
-- ===========================================================================

private theorem lockPath_trans {NW W : Nat} {prog : Cdna3Program} {p q r : CfgPos}
    {st st₁ st₂ : BvWorkgroupState NW W} {σ₁ σ₂ : List Cdna3Instr}
    (h₁ : LockPath prog p st σ₁ q st₁) (h₂ : LockPath prog q st₁ σ₂ r st₂) :
    LockPath prog p st (σ₁ ++ σ₂) r st₂ := by
  revert h₂
  induction h₁ with
  | refl => exact id
  | step p q ins b p' st st' hI hb hs _ ih =>
      exact fun h₂ => .step _ _ ins b p' _ _ hI hb hs (ih h₂)

/-- `tr` is realised by a lock-step walk from `p` to `q`. -/
private def Reach {NW W : Nat} (prog : Cdna3Program) (p : CfgPos) (st : BvWorkgroupState NW W)
    (tr : MProg W) (q : CfgPos) : Prop :=
  ∃ σ : List Cdna3Instr, LockPath prog p st σ q (MProg.lockRun tr st) ∧
    TraceRefines st (σ.map (cfgItem (W := W))) tr

private theorem Reach.nil {NW W : Nat} {prog : Cdna3Program} {p : CfgPos}
    {st : BvWorkgroupState NW W} : Reach prog p st ([] : MProg W) p :=
  ⟨[], .refl _ _, .nil _⟩

private theorem Reach.append {NW W : Nat} {prog : Cdna3Program} {p q r : CfgPos}
    {st st₁ : BvWorkgroupState NW W} {tr₁ tr₂ : MProg W}
    (h₁ : Reach prog p st tr₁ q) (he : MProg.lockRun tr₁ st = st₁) (h₂ : Reach prog q st₁ tr₂ r) :
    Reach prog p st (tr₁ ++ tr₂) r := by
  subst he
  obtain ⟨σ₁, hp₁, ht₁⟩ := h₁
  obtain ⟨σ₂, hp₂, ht₂⟩ := h₂
  refine ⟨σ₁ ++ σ₂, ?_, ?_⟩
  · rw [MProg.lockRun_append]; exact lockPath_trans hp₁ hp₂
  · rw [List.map_append]; exact ht₁.append ht₂

/-- A control instruction: inserted into the trace. -/
private theorem Reach.ctrl {NW W : Nat} {prog : Cdna3Program} {p p' q : CfgPos}
    {st : BvWorkgroupState NW W} {tr : MProg W} (ins : Cdna3Instr) (b : Bool)
    (hI : cfgInstrAt prog p = some ins) (hc : IsCtrl ins) (hb : ∀ w, (st.waves w).scc = b)
    (hs : cfgSucc p ins b = some p') (h : Reach prog p' st tr q) : Reach prog p st tr q := by
  obtain ⟨σ, hp, ht⟩ := h
  obtain ⟨hci, hfp, hid⟩ := hc.facts st
  refine ⟨ins :: σ, .step p q ins b p' st _ hI ?_ hs ?_, ?_⟩
  · rw [hci, hid]; exact hb
  · rw [hci, hid]; exact hp
  · rw [List.map_cons, hci]; exact .insert hfp hid ht

/-- An instruction kept in the trace. -/
private theorem Reach.keep {NW W : Nat} {prog : Cdna3Program} {p p' q : CfgPos}
    {st st₁ : BvWorkgroupState NW W} {tr : MProg W} (ins : Cdna3Instr) (b : Bool)
    (hI : cfgInstrAt prog p = some ins) (he : MProg.lockRun [cfgItem ins] st = st₁)
    (hb : ∀ w, (st₁.waves w).scc = b) (hs : cfgSucc p ins b = some p')
    (h : Reach prog p' st₁ tr q) : Reach prog p st (cfgItem ins :: tr) q := by
  subst he
  obtain ⟨σ, hp, ht⟩ := h
  refine ⟨ins :: σ, .step p q ins b p' st _ hI hb hs ?_, .keep _ ht⟩
  rw [MProg.lockRun_cons (cfgItem ins) tr st]; exact hp

/-- An instruction replacing a trace operation with the same lock-step effect. -/
private theorem Reach.replace {NW W : Nat} {prog : Cdna3Program} {p p' q : CfgPos}
    {st st₁ : BvWorkgroupState NW W} {tr : MProg W} (ins : Cdna3Instr) (o' : WaveOp W) (b : Bool)
    (hI : cfgInstrAt prog p = some ins) (hne : ins ≠ .sBarrier)
    (hfp : ∀ p : BvWavePriv W, (instrOp ins).fp p = MemFp.empty)
    (h1 : MProg.lockRun [MItem.op (instrOp ins)] st = st₁)
    (h2 : MProg.lockRun [MItem.op o'] st = st₁)
    (hb : ∀ w, (st₁.waves w).scc = b) (hs : cfgSucc p ins b = some p')
    (h : Reach prog p' st₁ tr q) : Reach prog p st (MItem.op o' :: tr) q := by
  obtain ⟨σ, hp, ht⟩ := h
  have hci := cfgItem_of_ne_barrier (W := W) hne
  refine ⟨ins :: σ, .step p q ins b p' st _ hI (by rw [hci, h1]; exact hb) hs ?_, ?_⟩
  · rw [hci, h1, MProg.lockRun_cons, h2]; exact hp
  · rw [List.map_cons, hci]
    exact .replace hfp (h1.trans h2.symm) (by rw [h1]; exact ht)

omit [OpLean.Lang.HwFp] in
private theorem instrAt {prog : Cdna3Program} {b : Nat} {blk : Cdna3Block}
    (h : prog.blocks[b]? = some blk) (i : Nat) (ins : Cdna3Instr)
    (hi : blk.instrs[i]? = some ins := by rfl) : cfgInstrAt prog (b, i) = some ins := by
  simp only [cfgInstrAt, h]
  exact hi

omit [OpLean.Lang.HwFp] in
private theorem bpm_cast {prog : Cdna3Program} {b b' : Nat} {L : List Cdna3Block}
    (h : BvProgBlocksMatch prog b L) (e : b = b') : BvProgBlocksMatch prog b' L := e ▸ h

/-- Loop header, guard false in every wave: `s_cmp_lt`, `s_cbranch_scc1` (not taken), `s_branch`. -/
private theorem Reach.loopExit {NW W : Nat} {prog : Cdna3Program} {h bodyId ex iter lim : Nat}
    {q : CfgPos} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hH0 : cfgInstrAt prog (h, 0) = some (.sCmpLtU32 iter lim))
    (hH1 : cfgInstrAt prog (h, 1) = some (.sCbranchScc1 bodyId))
    (hH2 : cfgInstrAt prog (h, 2) = some (.sBranch ex))
    (hc : ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    (hR : Reach prog (ex, 0) (setAllWavesScc st false) tr q) :
    Reach prog (h, 0) st (MItem.op (privOp (privSetScc false)) :: tr) q :=
  Reach.replace _ _ false hH0 (by intro e; cases e) (fun _ => rfl) (lockRun_cmpLt_false hc)
    (MProg.lockRun_setScc false st) (fun _ => rfl) rfl
    (Reach.ctrl _ false hH1 trivial (fun _ => rfl) rfl
      (Reach.ctrl _ false hH2 trivial (fun _ => rfl) rfl hR))

/-- Loop header, guard true in every wave, then the body, the latch, and the rest of the loop. -/
private theorem Reach.loopIter {NW W : Nat} {prog : Cdna3Program} {h bodyId lt iter lim : Nat}
    {q : CfgPos} {st stB : BvWorkgroupState NW W} {trB trRest : MProg W}
    (hH0 : cfgInstrAt prog (h, 0) = some (.sCmpLtU32 iter lim))
    (hH1 : cfgInstrAt prog (h, 1) = some (.sCbranchScc1 bodyId))
    (hL0 : cfgInstrAt prog (lt, 0) = some (.sAddImm1U32 iter iter))
    (hL1 : cfgInstrAt prog (lt, 1) = some (.sBranch h))
    (hc : ∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    (hB : Reach prog (bodyId, 0) (setAllWavesScc st true) trB (lt, 0))
    (heB : MProg.lockRun trB (setAllWavesScc st true) = stB)
    (hU : SccUniform (bumpAllWavesIter stB iter))
    (hR : Reach prog (h, 0) (bumpAllWavesIter stB iter) trRest q) :
    Reach prog (h, 0) st
      (MItem.op (privOp (privSetScc true)) :: (trB ++ MItem.op (privOp (privBumpIter iter)) :: trRest))
      q := by
  obtain ⟨b, hb⟩ := hU
  exact Reach.replace _ _ true hH0 (by intro e; cases e) (fun _ => rfl) (lockRun_cmpLt_true hc)
    (MProg.lockRun_setScc true st) (fun _ => rfl) rfl
    (Reach.ctrl _ true hH1 trivial (fun _ => rfl) rfl
      (Reach.append hB heB
        (Reach.replace _ _ b hL0 (by intro e; cases e) (fun _ => rfl) (lockRun_addImm1 iter stB)
          (MProg.lockRun_bumpIter iter stB) hb rfl
          (Reach.ctrl _ b hL1 trivial hb rfl hR))))

-- ===========================================================================
-- 5. The Compiled `pingPong` Loop
-- ===========================================================================

/-- The compiled blocks of the loop of a `pingPong` (header, both phases, latch, epilogue) when
the header is block `hdrId`. -/
def ppLoopBlocks (tag : String) (iter lim : Nat) (p0 p1 epilog : GStmt) (hdrId exitId : Nat) :
    List Cdna3Block :=
  let p0Id := hdrId + 1
  let p1Id := p0Id + compileStmtLen p0
  let latchId := p1Id + compileStmtLen p1
  let epiId := latchId + 1
  let hdr : Cdna3Block :=
    { id := hdrId
      label := s!"BB_{hdrId}_pp_hdr_{tag}"
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId]
      succs := [p0Id, epiId] }
  let latch : Cdna3Block :=
    { id := latchId
      label := s!"BB_{latchId}_pp_latch_{tag}"
      instrs := [.sAddImm1U32 iter iter, .sBranch hdrId]
      succs := [hdrId] }
  [hdr] ++ compileStmtAux p0Id p1Id p0 ++ compileStmtAux p1Id latchId p1 ++ [latch] ++
    compileStmtAux epiId exitId epilog

omit [OpLean.Lang.HwFp] in
theorem compileStmtAux_pingPong (base exitId : Nat) (tag : String) (iter lim : Nat)
    (halfTrips : GDimExpr) (prolog p0 p1 epilog : GStmt) :
    compileStmtAux base exitId (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) =
      compileStmtAux base (base + compileStmtLen prolog) prolog ++
        ppLoopBlocks tag iter lim p0 p1 epilog (base + compileStmtLen prolog) exitId := by
  simp only [compileStmtAux, ppLoopBlocks, List.append_assoc]

omit [OpLean.Lang.HwFp] in
private theorem ppLoop_parts {prog : Cdna3Program} {tag : String} {iter lim : Nat}
    {p0 p1 epilog : GStmt} {hdrId exitId : Nat}
    (hm : BvProgBlocksMatch prog hdrId (ppLoopBlocks tag iter lim p0 p1 epilog hdrId exitId)) :
    cfgInstrAt prog (hdrId, 0) = some (.sCmpLtU32 iter lim) ∧
    cfgInstrAt prog (hdrId, 1) = some (.sCbranchScc1 (hdrId + 1)) ∧
    cfgInstrAt prog (hdrId, 2) =
      some (.sBranch (hdrId + 1 + compileStmtLen p0 + compileStmtLen p1 + 1)) ∧
    cfgInstrAt prog (hdrId + 1 + compileStmtLen p0 + compileStmtLen p1, 0) =
      some (.sAddImm1U32 iter iter) ∧
    cfgInstrAt prog (hdrId + 1 + compileStmtLen p0 + compileStmtLen p1, 1) =
      some (.sBranch hdrId) ∧
    BvProgBlocksMatch prog (hdrId + 1)
      (compileStmtAux (hdrId + 1) (hdrId + 1 + compileStmtLen p0) p0) ∧
    BvProgBlocksMatch prog (hdrId + 1 + compileStmtLen p0)
      (compileStmtAux (hdrId + 1 + compileStmtLen p0)
        (hdrId + 1 + compileStmtLen p0 + compileStmtLen p1) p1) ∧
    BvProgBlocksMatch prog (hdrId + 1 + compileStmtLen p0 + compileStmtLen p1 + 1)
      (compileStmtAux (hdrId + 1 + compileStmtLen p0 + compileStmtLen p1 + 1) exitId epilog) := by
  simp only [ppLoopBlocks] at hm
  have h1 := hm.append_left
  have hC := hm.append_right
  have h2 := h1.append_left
  have hLat := h1.append_right
  have h3 := h2.append_left
  have hB := h2.append_right
  have hHdr := h3.append_left
  have hA := h3.append_right
  refine ⟨instrAt hHdr.head 0 _, instrAt hHdr.head 1 _, instrAt hHdr.head 2 _,
    instrAt (bpm_cast hLat ?_).head 0 _, instrAt (bpm_cast hLat ?_).head 1 _,
    bpm_cast hA ?_, bpm_cast hB ?_, bpm_cast hC ?_⟩
  all_goals first
    | (simp only [List.length_append, List.length_cons, List.length_nil, compileStmtAux_length]
       omega)
    | rfl

omit [OpLean.Lang.HwFp] in
/-- A compiled atomic instruction falls through to the next instruction. -/
private theorem cfgSucc_atomic {s : GStmt} {ins : Cdna3Instr} (h : compileAtomicInstr? s = some ins)
    (p : CfgPos) (b : Bool) : cfgSucc p ins b = some (p.1, p.2 + 1) := by
  cases s with
  | letScalar _ sop _ _ => cases sop <;> simp [compileAtomicInstr?] at h <;> subst h <;> rfl
  | _ => first
    | (simp [compileAtomicInstr?] at h; subst h; rfl)
    | simp [compileAtomicInstr?] at h

-- ===========================================================================
-- 6. Main Theorem
-- ===========================================================================

private theorem lockPath_aux {NW W : Nat} (prog : Cdna3Program) {g : GStmt}
    {st : BvWorkgroupState NW W} {tr : MProg W} (hT : GTrace g st tr) :
    (∀ base exitId, BvProgBlocksMatch prog base (compileStmtAux base exitId g) →
      SccUniformAlong tr st → Reach prog (base, 0) st tr (exitId, 0)) ∧
    (∀ tag iter lim ht p0 p1 epilog,
      g = .pingPong tag iter lim ht .skip p0 p1 epilog →
      ∀ hdrId exitId,
        BvProgBlocksMatch prog hdrId (ppLoopBlocks tag iter lim p0 p1 epilog hdrId exitId) →
        SccUniformAlong tr st → Reach prog (hdrId, 0) st tr (exitId, 0)) := by
  induction hT with
  | skip =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact Reach.ctrl _ b (instrAt hM.head 0 .sNop) trivial hb rfl
        (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
  | comment =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact Reach.ctrl _ b (instrAt hM.head 0 .sNop) trivial hb rfl
        (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
  | @waitVm k =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact Reach.ctrl _ b (instrAt hM.head 0 (.sWaitcnt k 65535)) trivial hb rfl
        (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
  | @waitLgkm k =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact Reach.ctrl _ b (instrAt hM.head 0 (.sWaitcnt 65535 k)) trivial hb rfl
        (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
  | @waitBoth vm lgkm =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact Reach.ctrl _ b (instrAt hM.head 0 (.sWaitcnt vm lgkm)) trivial hb rfl
        (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
  | @waitVs k =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact Reach.ctrl _ b (instrAt hM.head 0 (.sWaitcntVscnt k)) trivial hb rfl
        (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
  | barrier =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact Reach.keep (tr := []) .sBarrier b (instrAt hM.head 0 .sBarrier) rfl hb rfl
        (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
  | @atomic s op ins st hw hsb hop hins =>
      refine ⟨fun base exitId hM hU => ?_, ?_⟩
      · have hcomp : compileStmtAux base exitId s =
            [{ id := base, label := s!"BB_{base}_{ins.mnemonic}",
               instrs := ins :: branchEnd exitId, succs := [exitId] }] := by
          cases s <;> simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop <;>
            simp [compileStmtAux, hins]
        rw [hcomp] at hM
        have hne : ins ≠ .sBarrier := by
          rintro rfl
          cases s with
          | barrier => exact hsb rfl
          | letScalar _ sop _ _ => cases sop <;> simp [compileAtomicInstr?] at hins
          | _ => simp [compileAtomicInstr?] at hins
        have hci := cfgItem_of_ne_barrier (W := W) hne
        obtain ⟨b, hb⟩ := (hU.cons rfl).head
        rw [← hci]
        exact Reach.keep ins b (instrAt hM.head 0 ins) (by rw [hci]) hb
          (cfgSucc_atomic hins (base, 0) b)
          (Reach.ctrl _ b (instrAt hM.head 1 (.sBranch exitId)) trivial hb rfl Reach.nil)
      · intro _ _ _ _ _ _ _ h
        subst h
        simp [compileAtomicInstr?] at hins
  | @seq s₁ s₂ st tr₁ tr₂ _ _ ih₁ ih₂ =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      have hm₂ := hM.append_right
      rw [compileStmtAux_length] at hm₂
      exact Reach.append (ih₁.1 base _ hM.append_left hU.left) rfl
        (ih₂.1 _ exitId hm₂ (hU.right rfl))
  | ctaGrid _ ih =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      exact ih.1 base exitId hM hU
  | call _ ih =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      exact ih.1 base exitId hM hU
  | @ifScalar_true tag cond t e st tr hc _ iht =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      have hH := hM.head
      have hmT := hM.tail.append_left
      exact Reach.replace _ _ true (instrAt hH 0 (.sCmpLgZeroU32 cond)) (by intro e; cases e)
        (fun _ => rfl) (lockRun_cmpLg_true hc) (MProg.lockRun_setScc true st) (fun _ => rfl) rfl
        (Reach.ctrl _ true (instrAt hH 1 (.sCbranchScc1 (base + 1))) trivial (fun _ => rfl) rfl
          (iht.1 (base + 1) exitId hmT (hU.cons (MProg.lockRun_setScc true st))))
  | @ifScalar_false tag cond t e st tr hc _ ihe =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      have hH := hM.head
      have hmE := hM.tail.append_right
      rw [compileStmtAux_length] at hmE
      exact Reach.replace _ _ false (instrAt hH 0 (.sCmpLgZeroU32 cond)) (by intro e; cases e)
        (fun _ => rfl) (lockRun_cmpLg_false hc) (MProg.lockRun_setScc false st) (fun _ => rfl) rfl
        (Reach.ctrl _ false (instrAt hH 1 (.sCbranchScc1 (base + 1))) trivial (fun _ => rfl) rfl
          (Reach.ctrl _ false (instrAt hH 2 (.sBranch (base + 1 + compileStmtLen t))) trivial
            (fun _ => rfl) rfl
            (ihe.1 _ exitId hmE (hU.cons (MProg.lockRun_setScc false st)))))
  | @forRange_exit tag iter lim trips body st hc =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      simp only [compileStmtAux] at hM
      have hH := hM.head
      exact Reach.loopExit (instrAt hH 0 _) (instrAt hH 1 (.sCbranchScc1 (base + 1)))
        (instrAt hH 2 (.sBranch exitId)) hc Reach.nil
  | @forRange_iter tag iter lim trips body st trB trRest hc _ _ ihB ihR =>
      refine ⟨fun base exitId hM hU => ?_, fun _ _ _ _ _ _ _ h => by cases h⟩
      have hM' := hM
      simp only [compileStmtAux] at hM'
      have hH := hM'.head
      have hmB := hM'.tail.append_left
      have hmL := hM'.tail.append_right
      rw [compileStmtAux_length] at hmL
      have hL := hmL.head
      have hU1 := hU.cons (MProg.lockRun_setScc true st)
      have hU2 := hU1.right (tr₁ := trB) rfl
      have hU3 := hU2.cons (MProg.lockRun_bumpIter iter _)
      exact Reach.loopIter (instrAt hH 0 _) (instrAt hH 1 (.sCbranchScc1 (base + 1)))
        (instrAt hL 0 _) (instrAt hL 1 (.sBranch base)) hc
        (ihB.1 _ _ hmB hU1.left) rfl hU3.head (ihR.1 base exitId hM hU3)
  | @pingPong_exit tag iter lim ht prolog p0 p1 epilog st trP trE hP hc _ ihP ihE =>
      have loop : ∀ hdrId exitId,
          BvProgBlocksMatch prog hdrId (ppLoopBlocks tag iter lim p0 p1 epilog hdrId exitId) →
          SccUniformAlong (MItem.op (privOp (privSetScc false)) :: trE) (MProg.lockRun trP st) →
          Reach prog (hdrId, 0) (MProg.lockRun trP st)
            (MItem.op (privOp (privSetScc false)) :: trE) (exitId, 0) := by
        intro hdrId exitId hm hU
        obtain ⟨hH0, hH1, hH2, _, _, _, _, hmE⟩ := ppLoop_parts hm
        exact Reach.loopExit hH0 hH1 hH2 hc
          (ihE.1 _ exitId hmE (hU.cons (MProg.lockRun_setScc false _)))
      refine ⟨fun base exitId hM hU => ?_, ?_⟩
      · rw [compileStmtAux_pingPong] at hM
        have hmL := hM.append_right
        rw [compileStmtAux_length] at hmL
        exact Reach.append (ihP.1 base _ hM.append_left hU.left) rfl
          (loop _ exitId hmL (hU.right rfl))
      · intro _ _ _ _ _ _ _ h hdrId exitId hm hU
        cases h
        obtain rfl := GTrace.skip_iff.1 hP
        exact loop hdrId exitId hm hU
  | @pingPong_iter tag iter lim ht prolog p0 p1 epilog st trP tr0 tr1 trRest hP hc _ _ _
      ihP ih0 ih1 ihR =>
      have loop : ∀ hdrId exitId,
          BvProgBlocksMatch prog hdrId (ppLoopBlocks tag iter lim p0 p1 epilog hdrId exitId) →
          SccUniformAlong (MItem.op (privOp (privSetScc true)) ::
            (tr0 ++ tr1 ++ MItem.op (privOp (privBumpIter iter)) :: trRest)) (MProg.lockRun trP st) →
          Reach prog (hdrId, 0) (MProg.lockRun trP st)
            (MItem.op (privOp (privSetScc true)) ::
              (tr0 ++ tr1 ++ MItem.op (privOp (privBumpIter iter)) :: trRest)) (exitId, 0) := by
        intro hdrId exitId hm hU
        obtain ⟨hH0, hH1, _, hL0, hL1, hm0, hm1, _⟩ := ppLoop_parts hm
        have hU1 := hU.cons (MProg.lockRun_setScc true _)
        have hU01 := hU1.left
        have hU2 := hU1.right (tr₁ := tr0 ++ tr1) (MProg.lockRun_append _ _ _)
        have hU3 := hU2.cons (MProg.lockRun_bumpIter iter _)
        exact Reach.loopIter hH0 hH1 hL0 hL1 hc
          (Reach.append (ih0.1 _ _ hm0 hU01.left) rfl (ih1.1 _ _ hm1 (hU01.right rfl)))
          (MProg.lockRun_append _ _ _) hU3.head
          (ihR.2 tag iter lim ht p0 p1 epilog rfl hdrId exitId hm hU3)
      refine ⟨fun base exitId hM hU => ?_, ?_⟩
      · rw [compileStmtAux_pingPong] at hM
        have hmL := hM.append_right
        rw [compileStmtAux_length] at hmL
        exact Reach.append (ihP.1 base _ hM.append_left hU.left) rfl
          (loop _ exitId hmL (hU.right rfl))
      · intro _ _ _ _ _ _ _ h hdrId exitId hm hU
        cases h
        obtain rfl := GTrace.skip_iff.1 hP
        exact loop hdrId exitId hm hU

/-- **The structured trace is realised by a lock-step walk of the compiled CFG.** If the blocks
of `compileStmtAux base exitId g` sit at block ids `base, base + 1, …` of `prog`, and the
condition flag is uniform across waves along the lock-step run of `tr`, then there is a lock-step
walk of the CFG from `(base, 0)` to `(exitId, 0)` that ends in the state `MProg.lockRun tr st` and
whose instruction sequence, read as a machine trace, refines `tr`. -/
theorem GTrace.lockPath {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (prog : Cdna3Program) (base exitId : Nat)
    (hM : BvProgBlocksMatch prog base (compileStmtAux base exitId g))
    (hU : SccUniformAlong tr st) :
    ∃ σ : List Cdna3Instr,
      LockPath prog (base, 0) st σ (exitId, 0) (MProg.lockRun tr st) ∧
      TraceRefines st (σ.map (cfgItem (W := W))) tr :=
  (lockPath_aux prog hT).1 base exitId hM hU

/-- Every operation of an instruction sequence read as a machine trace is local. -/
theorem cfgItem_ops_local {W : Nat} (σ : List Cdna3Instr) :
    ∀ o : WaveOp W, MItem.op o ∈ σ.map (cfgItem (W := W)) → o.Local := by
  intro o ho
  obtain ⟨ins, _, h⟩ := List.mem_map.1 ho
  by_cases hb : ins = .sBarrier
  · subst hb; simp [cfgItem] at h
  · rw [cfgItem_of_ne_barrier hb] at h
    cases h
    exact instrOp_local ins

-- ===========================================================================
-- 7. A Sufficient Condition for a Uniform Condition Flag
-- ===========================================================================

/-- Instructions that write the condition flag: `s_cmp…`, and (as on RDNA3 hardware)
`s_add_u32` (carry), `s_sub_u32` (borrow) and `s_lshl_b32` (result `≠ 0`). -/
def instrSetsScc : Cdna3Instr → Bool
  | .sCmpLtU32 .. | .sCmpLgZeroU32 _ | .sAddU32 .. | .sAddImm1U32 .. | .sAddImmU32 ..
  | .sSubU32 .. | .sLshlB32 .. => true
  | _ => false

omit [OpLean.Lang.HwFp] in
private theorem foldl_scc {W : Nat} {β : Type} (f : BvWaveState W → β → BvWaveState W)
    (hf : ∀ c d, (f c d).scc = c.scc) :
    ∀ (l : List β) (init : BvWaveState W), (l.foldl f init).scc = init.scc
  | [], _ => rfl
  | d :: l, init => (foldl_scc f hf l (f init d)).trans (hf init d)

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_scc {W : Nat} (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) : (bvWriteSpanDwords st sp n vals).scc = st.scc :=
  foldl_scc _ (fun c d => by dsimp only; split <;> rfl) _ _

omit [OpLean.Lang.HwFp] in
private theorem bvLoadKernargs_scc {W : Nat} (st : BvWaveState W) (sdst count sbase offset : Nat) :
    (bvLoadKernargs st sdst count sbase offset).scc = st.scc := by
  exact foldl_scc
    (fun cur d => { cur with
      sgprs := bvSetIdx cur.sgprs (sdst + d) (st.kernarg
        ((bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + offset + 4 * d)) })
    (fun _ _ => rfl) (List.range count) st

/-- Only the instructions of `instrSetsScc` write the condition flag. -/
theorem execBvInstr_scc {W : Nat} (ins : Cdna3Instr) (h : instrSetsScc ins = false)
    (v : BvWaveState W) : (execBvInstr ins v).scc = v.scc := by
  cases ins <;> first
    | exact Bool.noConfusion h
    | rfl
    | exact bvWriteSpanDwords_scc _ _ _ _
    | exact bvLoadKernargs_scc _ _ _ _ _
    | (show (execWmma16x16x16Bf16 _ _ _ _ _).scc = _
       unfold execWmma16x16x16Bf16
       split
       · exact bvWriteSpanDwords_scc _ _ _ _
       · rfl)

omit [OpLean.Lang.HwFp] in
private theorem applyWaves_scc {NW W : Nat} (o : WaveOp W) (ho : ∀ v, (o.step v).scc = v.scc) :
    ∀ (l : List (Fin NW)) (st : BvWorkgroupState NW W) (w : Fin NW),
      ((applyWaves o.lift l st).waves w).scc = (st.waves w).scc
  | [], _, _ => rfl
  | u :: l, st, w => by
      show ((applyWaves o.lift l (applyWaveResult st u (o.step (waveView st u)))).waves w).scc = _
      rw [applyWaves_scc o ho l _ w]
      simp only [applyWaveResult]
      split
      · rename_i hw
        subst hw
        exact ho _
      · rfl

omit [OpLean.Lang.HwFp] in
/-- The flag stays uniform along a trace whose operations either leave the flag of every wave
unchanged or set it uniformly. -/
theorem sccUniformAlong_of {NW W : Nat} (tr : MProg W)
    (hops : ∀ o : WaveOp W, MItem.op o ∈ tr →
      (∀ v, (o.step v).scc = v.scc) ∨ ∃ b, o = privOp (privSetScc b)) :
    ∀ st : BvWorkgroupState NW W, SccUniform st → SccUniformAlong tr st := by
  induction tr with
  | nil => intro st hu k; cases k <;> exact hu
  | cons x tr ih =>
      intro st hu k
      cases k with
      | zero => exact hu
      | succ k =>
          rw [MProg.lockAt_cons_succ]
          refine ih (fun o ho => hops o (List.mem_cons_of_mem _ ho)) _ ?_ k
          cases x with
          | barrier => exact hu
          | op o =>
              rcases hops o List.mem_cons_self with hs | ⟨b, rfl⟩
              · obtain ⟨b, hb⟩ := hu
                exact ⟨b, fun w => (applyWaves_scc o hs _ st w).trans (hb w)⟩
              · rw [MProg.lockRun_setScc]; exact ⟨b, fun _ => rfl⟩

/-- Every wave holds the same scalar registers and the same condition flag. -/
def CtrlUniform {NW W : Nat} (st : BvWorkgroupState NW W) : Prop :=
  ∀ w w' : Fin NW, (st.waves w).sgprs = (st.waves w').sgprs ∧ (st.waves w).scc = (st.waves w').scc

omit [OpLean.Lang.HwFp] in
theorem CtrlUniform.sccUniform {NW W : Nat} {st : BvWorkgroupState NW W} (h : CtrlUniform st) :
    SccUniform st := by
  cases NW with
  | zero => exact ⟨false, fun w => w.elim0⟩
  | succ n => exact ⟨(st.waves 0).scc, fun w => (h w 0).2⟩

omit [OpLean.Lang.HwFp] in
private theorem applyWaves_ctrl {NW W : Nat} (o : WaveOp W)
    (ho : ∀ v, (o.step v).sgprs = v.sgprs ∧ (o.step v).scc = v.scc) :
    ∀ (l : List (Fin NW)) (st : BvWorkgroupState NW W) (w : Fin NW),
      ((applyWaves o.lift l st).waves w).sgprs = (st.waves w).sgprs ∧
      ((applyWaves o.lift l st).waves w).scc = (st.waves w).scc
  | [], _, _ => ⟨rfl, rfl⟩
  | u :: l, st, w => by
      have ih := applyWaves_ctrl o ho l (applyWaveResult st u (o.step (waveView st u))) w
      show ((applyWaves o.lift l (applyWaveResult st u (o.step (waveView st u)))).waves w).sgprs =
          _ ∧ ((applyWaves o.lift l (applyWaveResult st u (o.step (waveView st u)))).waves w).scc = _
      rw [ih.1, ih.2]
      by_cases hw : w = u
      · subst hw; simp only [applyWaveResult]; exact ho _
      · simp [applyWaveResult, hw]

/-- Trace operations that keep the scalar state uniform: either they leave the scalar registers
and the flag of every wave unchanged, or they touch no memory (closed-form lock-step effect) and
compute the new scalar registers and flag from the old ones and the kernel arguments only. -/
def WaveOpCtrlOk {W : Nat} (o : WaveOp W) : Prop :=
  (∀ v, (o.step v).sgprs = v.sgprs ∧ (o.step v).scc = v.scc) ∨
  ((∀ {NW : Nat} (st : BvWorkgroupState NW W), MProg.lockRun [MItem.op o] st =
      { st with waves := fun w => privOfWaveState (o.step (waveView st w)) }) ∧
   ∀ v₁ v₂ : BvWaveState W, v₁.sgprs = v₂.sgprs → v₁.scc = v₂.scc → v₁.kernarg = v₂.kernarg →
     (o.step v₁).sgprs = (o.step v₂).sgprs ∧ (o.step v₁).scc = (o.step v₂).scc)

omit [OpLean.Lang.HwFp] in
theorem CtrlUniform.lockRun_op {NW W : Nat} {o : WaveOp W} (ho : WaveOpCtrlOk o)
    {st : BvWorkgroupState NW W} (hu : CtrlUniform st) :
    CtrlUniform (MProg.lockRun [MItem.op o] st) := by
  rcases ho with hf | ⟨hc, hd⟩
  · intro w w'
    have h1 := applyWaves_ctrl (NW := NW) o hf (List.finRange NW) st w
    have h2 := applyWaves_ctrl (NW := NW) o hf (List.finRange NW) st w'
    exact ⟨h1.1.trans ((hu w w').1.trans h2.1.symm), h1.2.trans ((hu w w').2.trans h2.2.symm)⟩
  · rw [hc]
    intro w w'
    exact hd _ _ (hu w w').1 (hu w w').2 rfl

omit [OpLean.Lang.HwFp] in
/-- The scalar state stays uniform along a trace of `CtrlOk` operations. -/
theorem ctrlUniformAlong_of {NW W : Nat} (tr : MProg W)
    (hops : ∀ o : WaveOp W, MItem.op o ∈ tr → WaveOpCtrlOk o) :
    ∀ st : BvWorkgroupState NW W, CtrlUniform st → ∀ k, CtrlUniform (MProg.lockAt tr st k) := by
  induction tr with
  | nil => intro st hu k; cases k <;> exact hu
  | cons x tr ih =>
      intro st hu k
      cases k with
      | zero => exact hu
      | succ k =>
          rw [MProg.lockAt_cons_succ]
          refine ih (fun o ho => hops o (List.mem_cons_of_mem _ ho)) _ ?_ k
          cases x with
          | barrier => exact hu
          | op o => exact CtrlUniform.lockRun_op (hops o List.mem_cons_self) hu

/-- A control-pure memory instruction leaves the scalar registers and the flag unchanged. -/
theorem execBvInstr_ctrl_frame_of_touchesMem {W : Nat} {ins : Cdna3Instr}
    (hm : instrTouchesMem ins = true) (h : instrCtrlPure ins = true) (v : BvWaveState W) :
    (execBvInstr ins v).sgprs = v.sgprs ∧ (execBvInstr ins v).scc = v.scc := by
  cases ins <;> simp only [instrTouchesMem, Bool.false_eq_true] at hm
  all_goals first
    | exact ⟨rfl, rfl⟩
    | (simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
       simp only [execBvInstr]
       exact bvWriteSpanDwords_ctrl _ _ _ _ h)

theorem instrOp_ctrlOk {W : Nat} {ins : Cdna3Instr} (h : instrCtrlPure ins = true) :
    WaveOpCtrlOk (instrOp (W := W) ins) := by
  cases hm : instrTouchesMem ins
  · exact Or.inr ⟨fun st => MProg.lockRun_instrOp_private ins hm st,
      fun v₁ v₂ hs hc hk => execBvInstr_ctrl_of_pure h hs hc hk⟩
  · exact Or.inl (fun v => execBvInstr_ctrl_frame_of_touchesMem hm h v)

omit [OpLean.Lang.HwFp] in
theorem privOp_ctrlOk {W : Nat} (f : BvWavePriv W → BvWavePriv W)
    (hf : ∀ p₁ p₂ : BvWavePriv W, p₁.sgprs = p₂.sgprs → p₁.scc = p₂.scc →
      (f p₁).sgprs = (f p₂).sgprs ∧ (f p₁).scc = (f p₂).scc) : WaveOpCtrlOk (privOp f) :=
  Or.inr ⟨fun st => by rw [MProg.lockRun_privOp]; rfl,
    fun v₁ v₂ hs hc _ => hf (privOfWaveState v₁) (privOfWaveState v₂) hs hc⟩

/-- A control-pure program keeps a uniform initial scalar state uniform along its lock-step run;
in particular the condition flag is uniform at every point. (The flag-writing `s_add`/`s_sub`/
`s_lshl`/`s_cmp` compute it from the uniform scalar registers.) -/
theorem GTrace.sccUniformAlong {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr)
    (hP : g.checkAll instrCtrlPure (fun _ => true) = true)
    (hu : CtrlUniform st) : SccUniformAlong tr st := fun k =>
  (ctrlUniformAlong_of tr (fun o ho => by
    rcases h.ops_checkAll hP o ho with ⟨ins, rfl, hi⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
    · exact instrOp_ctrlOk hi
    · exact privOp_ctrlOk _ (fun _ _ hs _ => ⟨hs, rfl⟩)
    · exact privOp_ctrlOk _ (fun _ _ hs _ =>
        ⟨by simp only [privBumpIter, hs], by simp only [privBumpIter, hs]⟩)) st hu k).sccUniform

/-- `GTrace.lockPath` under the syntactic condition of `GTrace.sccUniformAlong`. -/
theorem GTrace.lockPath_of_checkAll {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (hT : GTrace g st tr) (prog : Cdna3Program) (base exitId : Nat)
    (hM : BvProgBlocksMatch prog base (compileStmtAux base exitId g))
    (hP : g.checkAll instrCtrlPure (fun _ => true) = true)
    (hu : CtrlUniform st) :
    ∃ σ : List Cdna3Instr,
      LockPath prog (base, 0) st σ (exitId, 0) (MProg.lockRun tr st) ∧
      TraceRefines st (σ.map (cfgItem (W := W))) tr :=
  hT.lockPath prog base exitId hM (hT.sccUniformAlong hP hu)

end OpLean.High
