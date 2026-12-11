/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.CfgTrace
public import OpLean.Lang.InflightCross
public import OpLean.High.CfgAsyncAuto

/-!
# A structured cross-barrier check (`OpLean.High.CrossStruct`)

`crossCheck` (`OpLean.Lang.InflightCross`) runs the abstract tag bookkeeping `XState` over the
*compiled CFG* to a fixpoint (`xInv`), which is quadratic in the number of blocks (the compiled
GEMM kernels have about 1000 blocks; the check needs a chunked certificate). This file runs the
same bookkeeping over the *structured* program instead:

* `xG arch x g`: the `XState` after the instructions that the compiled code of `g` executes,
  starting from `x` (`none` if some instruction violates `xOk`). Straight-line code is folded,
  a `forRange` loop must leave its entry state unchanged (loop invariance, so every iteration
  starts in the same abstract state), conditionals and `pingPong` are not supported (`none`).
  Linear in the size of `g`.
* `lockPathX`: the lock-step walk of the compiled CFG that realises a structured trace
  (`GTrace.lockPath`) also realises the abstract run: `xTraceOk` holds along it and it ends in
  the state computed by `xG`.
* **`crossBarrierOk_of_xStruct`**: for a compiled kernel with `xG k.arch XState.init k.body`
  defined (`GKernel.xStructOk`) and a structured trace from a control-uniform start state, the
  lock-step walk of `compileKernel k` satisfies `crossBarrierOk`; with same-epoch race freedom
  it is race free over flight intervals (`drfInflight_of_xStruct`). This is the proviso of the
  in-flight link that `crossOk` discharges, without the CFG fixpoint.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

/-! ## 1. The structured abstract run -/

/-- One checked abstract step. -/
def xI (arch : String) (x : XState) (ins : Cdna3Instr) : Option XState :=
  if xOk x ins then some (xStep arch x ins) else none

/-- The abstract bookkeeping `XState` over the instructions the compiled code of a structured
statement executes (`none`: rejected or unsupported). -/
def xG (arch : String) : XState → GStmt → Option XState
  | x, .skip => some x
  | x, .comment _ => some x
  | x, .seq a b => (xG arch x a).bind fun y => xG arch y b
  | x, .ctaGrid _ _ _ b => xG arch x b
  | x, .call _ b => xG arch x b
  | x, .forRange _ _ _ _ b => if xG arch x b = some x then some x else none
  | _, .ifScalar .. => none
  | _, .predSplit .. => none
  | _, .pingPong .. => none
  | x, .letScalar dst op s0 s1 => (compileAtomicInstr? (.letScalar dst op s0 s1)).bind (xI arch x)
  | x, .sLoad a b c d => (compileAtomicInstr? (.sLoad a b c d)).bind (xI arch x)
  | x, .valu a b c d => (compileAtomicInstr? (.valu a b c d)).bind (xI arch x)
  | x, .valuOp a b c d => (compileAtomicInstr? (.valuOp a b c d)).bind (xI arch x)
  | x, .mfma a b c d e f g h => (compileAtomicInstr? (.mfma a b c d e f g h)).bind (xI arch x)
  | x, .wmma a b c d e f g h => (compileAtomicInstr? (.wmma a b c d e f g h)).bind (xI arch x)
  | x, .hbmLoad a b c d e f g => (compileAtomicInstr? (.hbmLoad a b c d e f g)).bind (xI arch x)
  | x, .hbmLoadToLds a b c d e f g =>
      (compileAtomicInstr? (.hbmLoadToLds a b c d e f g)).bind (xI arch x)
  | x, .hbmStore a b c d e f g => (compileAtomicInstr? (.hbmStore a b c d e f g)).bind (xI arch x)
  | x, .globalLoad a b c d e f g =>
      (compileAtomicInstr? (.globalLoad a b c d e f g)).bind (xI arch x)
  | x, .globalStore a b c d e f g =>
      (compileAtomicInstr? (.globalStore a b c d e f g)).bind (xI arch x)
  | x, .ldsRead a b c d e f => (compileAtomicInstr? (.ldsRead a b c d e f)).bind (xI arch x)
  | x, .ldsWrite a b c d e f => (compileAtomicInstr? (.ldsWrite a b c d e f)).bind (xI arch x)
  | x, .dsSwizzle a b c => (compileAtomicInstr? (.dsSwizzle a b c)).bind (xI arch x)
  | x, .waitVm k => xI arch x (.sWaitcnt k 65535)
  | x, .waitLgkm k => xI arch x (.sWaitcnt 65535 k)
  | x, .waitBoth a b => xI arch x (.sWaitcnt a b)
  | x, .waitVs k => xI arch x (.sWaitcntVscnt k)
  | x, .barrier => xI arch x .sBarrier

/-- The structured cross-barrier check of a kernel body. -/
def _root_.OpLean.Lang.GKernel.xStructOk (k : GKernel) : Bool := (xG k.arch XState.init k.body).isSome

theorem xG_atomic {arch : String} {s : GStmt} {ins : Cdna3Instr}
    (h : compileAtomicInstr? s = some ins) (x : XState) : xG arch x s = xI arch x ins := by
  cases s with
  | letScalar dst op s0 s1 => simp [xG, h]
  | sLoad => simp [xG, h]
  | valu => simp [xG, h]
  | valuOp => simp [xG, h]
  | mfma => simp [xG, h]
  | wmma => simp [xG, h]
  | hbmLoad => simp [xG, h]
  | hbmLoadToLds => simp [xG, h]
  | hbmStore => simp [xG, h]
  | globalLoad => simp [xG, h]
  | globalStore => simp [xG, h]
  | ldsRead => simp [xG, h]
  | ldsWrite => simp [xG, h]
  | dsSwizzle => simp [xG, h]
  | waitVm => simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h; simp only [xG]
  | waitLgkm => simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h; simp only [xG]
  | waitBoth => simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h; simp only [xG]
  | waitVs => simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h; simp only [xG]
  | barrier => simp only [compileAtomicInstr?, Option.some.injEq] at h; subst h; simp only [xG]
  | _ => simp [compileAtomicInstr?] at h

/-! ## 2. Abstract runs along instruction sequences -/

/-- `σ` is accepted by the abstract bookkeeping from `x` and leads to `y`. -/
def XRun (arch : String) (x : XState) (σ : List Cdna3Instr) (y : XState) : Prop :=
  xTraceOk arch x σ = true ∧ σ.foldl (xStep arch) x = y

theorem XRun.nil (arch : String) (x : XState) : XRun arch x [] x := ⟨rfl, rfl⟩

theorem XRun.cons {arch : String} {x m y : XState} {ins : Cdna3Instr} {σ : List Cdna3Instr}
    (h₁ : XRun arch x [ins] m) (h₂ : XRun arch m σ y) : XRun arch x (ins :: σ) y := by
  obtain ⟨o₁, f₁⟩ := h₁
  obtain ⟨o₂, f₂⟩ := h₂
  simp only [xTraceOk, Bool.and_true, List.foldl_cons, List.foldl_nil] at o₁ f₁
  subst f₁
  exact ⟨by simp only [xTraceOk, o₁, o₂, Bool.and_self], f₂⟩

theorem XRun.append {arch : String} {x m y : XState} {σ₁ σ₂ : List Cdna3Instr}
    (h₁ : XRun arch x σ₁ m) (h₂ : XRun arch m σ₂ y) : XRun arch x (σ₁ ++ σ₂) y := by
  induction σ₁ generalizing x with
  | nil => obtain ⟨_, f⟩ := h₁; subst f; exact h₂
  | cons ins σ ih =>
      obtain ⟨o, f⟩ := h₁
      simp only [xTraceOk, Bool.and_eq_true, List.foldl_cons] at o f
      exact XRun.cons ⟨by simp [xTraceOk, o.1], rfl⟩ (ih ⟨o.2, f⟩)

theorem XRun.of_xI {arch : String} {x y : XState} {ins : Cdna3Instr} (h : xI arch x ins = some y) :
    XRun arch x [ins] y := by
  unfold xI at h
  split at h
  · rename_i ho
    cases h
    exact ⟨by simp [xTraceOk, ho], rfl⟩
  · cases h

/-- Instructions the compiler emits around structured code that do not touch the bookkeeping. -/
def xIdle : Cdna3Instr → Bool
  | .sNop | .sBranch _ | .sCbranchScc1 _ | .sCbranchScc0 _ | .sCmpLtU32 .. | .sCmpLgZeroU32 _
  | .sAddImm1U32 .. | .sEndpgm => true
  | _ => false

theorem XRun.idle {arch : String} (x : XState) {ins : Cdna3Instr} (h : xIdle ins = true) :
    XRun arch x [ins] x := by
  cases x
  refine ⟨?_, ?_⟩ <;> cases ins <;> simp_all [xIdle, xTraceOk, xOk, xStep, xQStep, hwQueue?,
    isBarrierInstr, isGlobalStore]

theorem xTraceOk_append {arch : String} {x : XState} {σ₁ σ₂ : List Cdna3Instr}
    (h₁ : xTraceOk arch x σ₁ = true) (h₂ : xTraceOk arch (σ₁.foldl (xStep arch) x) σ₂ = true) :
    xTraceOk arch x (σ₁ ++ σ₂) = true :=
  (XRun.append ⟨h₁, rfl⟩ ⟨h₂, rfl⟩).1

/-! ## 3. Lock-step walks realise the structured abstract run -/


theorem instrAtX {prog : Cdna3Program} {b : Nat} {blk : Cdna3Block}
    (h : prog.blocks[b]? = some blk) (i : Nat) (ins : Cdna3Instr)
    (hi : blk.instrs[i]? = some ins := by rfl) : cfgInstrAt prog (b, i) = some ins := by
  simp only [cfgInstrAt, h]
  exact hi

/-- A compiled atomic instruction falls through to the next instruction. -/
theorem cfgSucc_atomicX {s : GStmt} {ins : Cdna3Instr} (h : compileAtomicInstr? s = some ins)
    (p : CfgPos) (b : Bool) : cfgSucc p ins b = some (p.1, p.2 + 1) := by
  cases s with
  | letScalar _ sop _ _ => cases sop <;> simp [compileAtomicInstr?] at h <;> subst h <;> rfl
  | _ => first
    | (simp [compileAtomicInstr?] at h; subst h; rfl)
    | simp [compileAtomicInstr?] at h

theorem xG_seq_inv {arch : String} {x y : XState} {a b : GStmt} (h : xG arch x (.seq a b) = some y) :
    ∃ m, xG arch x a = some m ∧ xG arch m b = some y := by
  simp only [xG, Option.bind_eq_some_iff] at h
  exact h

theorem xG_forRange_inv {arch : String} {x y : XState} {tag : String} {iter lim : Nat}
    {trips : GDimExpr} {body : GStmt} (h : xG arch x (.forRange tag iter lim trips body) = some y) :
    y = x ∧ xG arch x body = some x := by
  simp only [xG] at h
  split at h
  · rename_i hb; cases h; exact ⟨rfl, hb⟩
  · cases h


variable [OpLean.Lang.HwFp]

/-- Control instructions that `execBvInstr` treats as the identity (and that the compiler emits). -/
def XCtrl : Cdna3Instr → Prop
  | .sNop | .sWaitcnt .. | .sWaitcntVscnt _ | .sBranch _ | .sCbranchScc1 _ | .sCbranchScc0 _ =>
      True
  | _ => False

theorem XCtrl.facts {NW W : Nat} {ins : Cdna3Instr} (h : XCtrl ins)
    (st : BvWorkgroupState NW W) :
    cfgItem (W := W) ins = MItem.op (instrOp ins) ∧
      (∀ p : BvWavePriv W, (instrOp ins).fp p = MemFp.empty) ∧
      MProg.lockRun [MItem.op (instrOp ins)] st = st := by
  cases ins <;> first
    | exact False.elim h
    | exact ⟨rfl, fun _ => rfl, by rw [MProg.lockRun_instrOp_private _ rfl]; rfl⟩

theorem lockPathX_trans {NW W : Nat} {prog : Cdna3Program} {p q r : CfgPos}
    {st st₁ st₂ : BvWorkgroupState NW W} {σ₁ σ₂ : List Cdna3Instr}
    (h₁ : LockPath prog p st σ₁ q st₁) (h₂ : LockPath prog q st₁ σ₂ r st₂) :
    LockPath prog p st (σ₁ ++ σ₂) r st₂ := by
  revert h₂
  induction h₁ with
  | refl => exact id
  | step p q ins b p' st st' hI hb hs _ ih =>
      exact fun h₂ => .step _ _ ins b p' _ _ hI hb hs (ih h₂)

/-- `tr` is realised by a lock-step walk from `p` to `q` that runs the abstract bookkeeping
from `x` to `y`. -/
def ReachX {NW W : Nat} (arch : String) (prog : Cdna3Program) (p : CfgPos)
    (st : BvWorkgroupState NW W) (tr : MProg W) (q : CfgPos) (x y : XState) : Prop :=
  ∃ σ : List Cdna3Instr, LockPath prog p st σ q (MProg.lockRun tr st) ∧
    TraceRefines st (σ.map (cfgItem (W := W))) tr ∧ XRun arch x σ y

namespace ReachX

variable {NW W : Nat} {arch : String} {prog : Cdna3Program}

theorem nil {p : CfgPos} {st : BvWorkgroupState NW W} {x : XState} :
    ReachX arch prog p st ([] : MProg W) p x x :=
  ⟨[], .refl _ _, .nil _, XRun.nil arch x⟩

theorem append {p q r : CfgPos} {st st₁ : BvWorkgroupState NW W} {tr₁ tr₂ : MProg W}
    {x m y : XState}
    (h₁ : ReachX arch prog p st tr₁ q x m) (he : MProg.lockRun tr₁ st = st₁)
    (h₂ : ReachX arch prog q st₁ tr₂ r m y) : ReachX arch prog p st (tr₁ ++ tr₂) r x y := by
  subst he
  obtain ⟨σ₁, hp₁, ht₁, hx₁⟩ := h₁
  obtain ⟨σ₂, hp₂, ht₂, hx₂⟩ := h₂
  refine ⟨σ₁ ++ σ₂, ?_, ?_, hx₁.append hx₂⟩
  · rw [MProg.lockRun_append]; exact lockPathX_trans hp₁ hp₂
  · rw [List.map_append]; exact ht₁.append ht₂

/-- A control instruction: inserted into the trace. -/
theorem ctrl {p p' q : CfgPos} {st : BvWorkgroupState NW W} {tr : MProg W} {x m y : XState}
    (ins : Cdna3Instr) (b : Bool)
    (hI : cfgInstrAt prog p = some ins) (hc : XCtrl ins) (hb : ∀ w, (st.waves w).scc = b)
    (hs : cfgSucc p ins b = some p') (hx : XRun arch x [ins] m)
    (h : ReachX arch prog p' st tr q m y) : ReachX arch prog p st tr q x y := by
  obtain ⟨σ, hp, ht, hx'⟩ := h
  obtain ⟨hci, hfp, hid⟩ := hc.facts st
  refine ⟨ins :: σ, .step p q ins b p' st _ hI ?_ hs ?_, ?_, hx.cons hx'⟩
  · rw [hci, hid]; exact hb
  · rw [hci, hid]; exact hp
  · rw [List.map_cons, hci]; exact .insert hfp hid ht

/-- An instruction kept in the trace. -/
theorem keep {p p' q : CfgPos} {st st₁ : BvWorkgroupState NW W} {tr : MProg W} {x m y : XState}
    (ins : Cdna3Instr) (b : Bool)
    (hI : cfgInstrAt prog p = some ins) (he : MProg.lockRun [cfgItem ins] st = st₁)
    (hb : ∀ w, (st₁.waves w).scc = b) (hs : cfgSucc p ins b = some p')
    (hx : XRun arch x [ins] m)
    (h : ReachX arch prog p' st₁ tr q m y) : ReachX arch prog p st (cfgItem ins :: tr) q x y := by
  subst he
  obtain ⟨σ, hp, ht, hx'⟩ := h
  refine ⟨ins :: σ, .step p q ins b p' st _ hI hb hs ?_, .keep _ ht, hx.cons hx'⟩
  rw [MProg.lockRun_cons (cfgItem ins) tr st]; exact hp

/-- An instruction replacing a trace operation with the same lock-step effect. -/
theorem replace {p p' q : CfgPos} {st st₁ : BvWorkgroupState NW W} {tr : MProg W}
    {x m y : XState} (ins : Cdna3Instr) (o' : WaveOp W) (b : Bool)
    (hI : cfgInstrAt prog p = some ins) (hne : ins ≠ .sBarrier)
    (hfp : ∀ p : BvWavePriv W, (instrOp ins).fp p = MemFp.empty)
    (h1 : MProg.lockRun [MItem.op (instrOp ins)] st = st₁)
    (h2 : MProg.lockRun [MItem.op o'] st = st₁)
    (hb : ∀ w, (st₁.waves w).scc = b) (hs : cfgSucc p ins b = some p')
    (hx : XRun arch x [ins] m)
    (h : ReachX arch prog p' st₁ tr q m y) : ReachX arch prog p st (MItem.op o' :: tr) q x y := by
  obtain ⟨σ, hp, ht, hx'⟩ := h
  have hci := cfgItem_of_ne_barrier (W := W) hne
  refine ⟨ins :: σ, .step p q ins b p' st _ hI (by rw [hci, h1]; exact hb) hs ?_, ?_, hx.cons hx'⟩
  · rw [hci, h1, MProg.lockRun_cons, h2]; exact hp
  · rw [List.map_cons, hci]
    exact .replace hfp (h1.trans h2.symm) (by rw [h1]; exact ht)

/-- Loop header, guard false in every wave: `s_cmp_lt`, `s_cbranch_scc1` (not taken), `s_branch`. -/
theorem loopExit {h bodyId ex iter lim : Nat}
    {q : CfgPos} {st : BvWorkgroupState NW W} {tr : MProg W} {x y : XState}
    (hH0 : cfgInstrAt prog (h, 0) = some (.sCmpLtU32 iter lim))
    (hH1 : cfgInstrAt prog (h, 1) = some (.sCbranchScc1 bodyId))
    (hH2 : cfgInstrAt prog (h, 2) = some (.sBranch ex))
    (hc : ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    (hR : ReachX arch prog (ex, 0) (setAllWavesScc st false) tr q x y) :
    ReachX arch prog (h, 0) st (MItem.op (privOp (privSetScc false)) :: tr) q x y :=
  ReachX.replace _ _ false hH0 (by intro e; cases e) (fun _ => rfl) (lockRun_cmpLt_false hc)
    (MProg.lockRun_setScc false st) (fun _ => rfl) rfl (XRun.idle _ rfl)
    (ReachX.ctrl _ false hH1 trivial (fun _ => rfl) rfl (XRun.idle _ rfl)
      (ReachX.ctrl _ false hH2 trivial (fun _ => rfl) rfl (XRun.idle _ rfl) hR))

/-- Loop header, guard true in every wave, then the body, the latch, and the rest of the loop. -/
theorem loopIter {h bodyId lt iter lim : Nat}
    {q : CfgPos} {st stB : BvWorkgroupState NW W} {trB trRest : MProg W} {x y : XState}
    (hH0 : cfgInstrAt prog (h, 0) = some (.sCmpLtU32 iter lim))
    (hH1 : cfgInstrAt prog (h, 1) = some (.sCbranchScc1 bodyId))
    (hL0 : cfgInstrAt prog (lt, 0) = some (.sAddImm1U32 iter iter))
    (hL1 : cfgInstrAt prog (lt, 1) = some (.sBranch h))
    (hc : ∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    (hB : ReachX arch prog (bodyId, 0) (setAllWavesScc st true) trB (lt, 0) x x)
    (heB : MProg.lockRun trB (setAllWavesScc st true) = stB)
    (hU : SccUniform (bumpAllWavesIter stB iter))
    (hR : ReachX arch prog (h, 0) (bumpAllWavesIter stB iter) trRest q x y) :
    ReachX arch prog (h, 0) st
      (MItem.op (privOp (privSetScc true)) ::
        (trB ++ MItem.op (privOp (privBumpIter iter)) :: trRest)) q x y := by
  obtain ⟨b, hb⟩ := hU
  exact ReachX.replace _ _ true hH0 (by intro e; cases e) (fun _ => rfl) (lockRun_cmpLt_true hc)
    (MProg.lockRun_setScc true st) (fun _ => rfl) rfl (XRun.idle _ rfl)
    (ReachX.ctrl _ true hH1 trivial (fun _ => rfl) rfl (XRun.idle _ rfl)
      (ReachX.append hB heB
        (ReachX.replace _ _ b hL0 (by intro e; cases e) (fun _ => rfl) (lockRun_addImm1 iter stB)
          (MProg.lockRun_bumpIter iter stB) hb rfl (XRun.idle _ rfl)
          (ReachX.ctrl _ b hL1 trivial hb rfl (XRun.idle _ rfl) hR))))

end ReachX

theorem lockPathX_aux {NW W : Nat} (arch : String) (prog : Cdna3Program) {g : GStmt}
    {st : BvWorkgroupState NW W} {tr : MProg W} (hT : GTrace g st tr) :
    ∀ x y, xG arch x g = some y → ∀ base exitId,
      BvProgBlocksMatch prog base (compileStmtAux base exitId g) →
      SccUniformAlong tr st → ReachX arch prog (base, 0) st tr (exitId, 0) x y := by
  induction hT with
  | skip =>
      intro x y hx base exitId hM hU
      simp only [xG, Option.some.injEq] at hx; subst hx
      simp only [compileStmtAux] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact ReachX.ctrl _ b (instrAtX hM.head 0 .sNop) trivial hb rfl (XRun.idle _ rfl)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | comment =>
      intro x y hx base exitId hM hU
      simp only [xG, Option.some.injEq] at hx; subst hx
      simp only [compileStmtAux] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact ReachX.ctrl _ b (instrAtX hM.head 0 .sNop) trivial hb rfl (XRun.idle _ rfl)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | @waitVm k =>
      intro x y hx base exitId hM hU
      simp only [xG] at hx
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact ReachX.ctrl _ b (instrAtX hM.head 0 (.sWaitcnt k 65535)) trivial hb rfl
        (XRun.of_xI hx)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | @waitLgkm k =>
      intro x y hx base exitId hM hU
      simp only [xG] at hx
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact ReachX.ctrl _ b (instrAtX hM.head 0 (.sWaitcnt 65535 k)) trivial hb rfl
        (XRun.of_xI hx)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | @waitBoth vm lgkm =>
      intro x y hx base exitId hM hU
      simp only [xG] at hx
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact ReachX.ctrl _ b (instrAtX hM.head 0 (.sWaitcnt vm lgkm)) trivial hb rfl
        (XRun.of_xI hx)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | @waitVs k =>
      intro x y hx base exitId hM hU
      simp only [xG] at hx
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact ReachX.ctrl _ b (instrAtX hM.head 0 (.sWaitcntVscnt k)) trivial hb rfl
        (XRun.of_xI hx)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | barrier =>
      intro x y hx base exitId hM hU
      simp only [xG] at hx
      simp only [compileStmtAux, compileAtomicInstr?, Option.getD] at hM
      obtain ⟨b, hb⟩ := hU.head
      exact ReachX.keep (tr := []) .sBarrier b (instrAtX hM.head 0 .sBarrier) rfl hb rfl
        (XRun.of_xI hx)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | @atomic s op ins st hw hsb hop hins =>
      intro x y hx base exitId hM hU
      rw [xG_atomic hins] at hx
      have hcomp : compileStmtAux base exitId s =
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
      exact ReachX.keep ins b (instrAtX hM.head 0 ins) (by rw [hci]) hb
        (cfgSucc_atomicX hins (base, 0) b) (XRun.of_xI hx)
        (ReachX.ctrl _ b (instrAtX hM.head 1 (.sBranch exitId)) trivial hb rfl (XRun.idle _ rfl)
          ReachX.nil)
  | @seq s₁ s₂ st tr₁ tr₂ _ _ ih₁ ih₂ =>
      intro x y hx base exitId hM hU
      obtain ⟨m, hm₁, hm₂⟩ := xG_seq_inv hx
      simp only [compileStmtAux] at hM
      have hM₂ := hM.append_right
      rw [compileStmtAux_length] at hM₂
      exact ReachX.append (ih₁ x m hm₁ base _ hM.append_left hU.left) rfl
        (ih₂ m y hm₂ _ exitId hM₂ (hU.right rfl))
  | ctaGrid _ ih =>
      intro x y hx base exitId hM hU
      simp only [compileStmtAux] at hM
      simp only [xG] at hx
      exact ih x y hx base exitId hM hU
  | call _ ih =>
      intro x y hx base exitId hM hU
      simp only [compileStmtAux] at hM
      simp only [xG] at hx
      exact ih x y hx base exitId hM hU
  | ifScalar_true =>
      intro x y hx; simp [xG] at hx
  | ifScalar_false =>
      intro x y hx; simp [xG] at hx
  | @forRange_exit tag iter lim trips body st hc =>
      intro x y hx base exitId hM hU
      obtain ⟨hyx, -⟩ := xG_forRange_inv hx
      rw [hyx]
      simp only [compileStmtAux] at hM
      have hH := hM.head
      exact ReachX.loopExit (instrAtX hH 0 _) (instrAtX hH 1 (.sCbranchScc1 (base + 1)))
        (instrAtX hH 2 (.sBranch exitId)) hc ReachX.nil
  | @forRange_iter tag iter lim trips body st trB trRest hc _ _ ihB ihR =>
      intro x y hx base exitId hM hU
      obtain ⟨hyx, hb⟩ := xG_forRange_inv hx
      rw [hyx] at hx ⊢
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
      exact ReachX.loopIter (instrAtX hH 0 _) (instrAtX hH 1 (.sCbranchScc1 (base + 1)))
        (instrAtX hL 0 _) (instrAtX hL 1 (.sBranch base)) hc
        (ihB x x hb _ _ hmB hU1.left) rfl hU3.head (ihR x x hx base exitId hM hU3)
  | pingPong_exit =>
      intro x y hx; simp [xG] at hx
  | pingPong_iter =>
      intro x y hx; simp [xG] at hx

/-- **The lock-step walk realising a structured trace runs the structured abstract
bookkeeping.** -/
theorem GTrace.lockPathX {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (arch : String) {x y : XState} (hx : xG arch x g = some y)
    (prog : Cdna3Program) (base exitId : Nat)
    (hM : BvProgBlocksMatch prog base (compileStmtAux base exitId g))
    (hU : SccUniformAlong tr st) :
    ∃ σ : List Cdna3Instr,
      LockPath prog (base, 0) st σ (exitId, 0) (MProg.lockRun tr st) ∧ XRun arch x σ y := by
  obtain ⟨σ, hp, -, hX⟩ := lockPathX_aux arch prog hT x y hx base exitId hM hU
  exact ⟨σ, hp, hX⟩

/-! ## 4. The cross-barrier condition of compiled kernels -/

/-- **`crossBarrierOk` from the structured check.** For a kernel whose body has a structured
trace from a control-uniform state, writes the condition flag only through compiled loop headers
and passes `xStructOk`, the lock-step walk of the compiled CFG satisfies `crossBarrierOk`. -/
theorem crossBarrierOk_of_xStruct {NW : Nat} (hNW : 0 < NW) (k : GKernel)
    {st₀ : BvWorkgroupState NW 32} {tr : MProg 32} (hT : GTrace k.body st₀ tr)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true) (hU : CtrlUniform st₀)
    (hX : k.xStructOk = true)
    {σ : List Cdna3Instr} (hW : LockWalk (compileKernel k) (some (0, 0)) st₀ σ) :
    crossBarrierOk (compileKernel k).arch σ = true := by
  obtain ⟨y, hy⟩ := Option.isSome_iff_exists.1 hX
  obtain ⟨σ₁, hPath, hR⟩ := hT.lockPathX k.arch hy (compileKernel k) 0 (compileStmtLen k.body)
    (bvProgBlocksMatch_compileKernel k) (hT.sccUniformAlong hP hU)
  obtain ⟨b, hb⟩ := (hT.sccUniformAlong hP hU).last
  have hW1 : LockWalk (compileKernel k) (some (compileStmtLen k.body, 0))
      (MProg.lockRun tr st₀) [Cdna3Instr.sEndpgm] :=
    LockWalk.step _ _ b _ (cfgInstrAt_compileKernel_exit k)
      (fun w => by
        show ((MProg.lockRun [MItem.op (instrOp .sEndpgm)] _).waves w).scc = b
        rw [lockRun_sEndpgm]; exact hb w)
      (LockWalk.halted _)
  obtain rfl := LockWalk.det hNW hW (hPath.walk hW1)
  exact crossBarrierOk_of_xTraceOk _ _ (hR.append (XRun.idle _ rfl)).1

/-- With same-epoch race freedom, the structured check gives race freedom over flight intervals
(the proviso of the in-flight workgroup link). -/
theorem drfInflight_of_xStruct {NW : Nat} (hNW : 0 < NW) (k : GKernel)
    {st₀ : BvWorkgroupState NW 32} {tr : MProg 32} (hT : GTrace k.body st₀ tr)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true) (hU : CtrlUniform st₀)
    (hX : k.xStructOk = true)
    {σ : List Cdna3Instr} (hW : LockWalk (compileKernel k) (some (0, 0)) st₀ σ)
    (hdrf : DrfAlongLockstep (σ.map (cfgItem (W := 32))) st₀) :
    DrfInflightAlongLockstep (compileKernel k).arch σ st₀ :=
  crossBarrierSufficient NW 32 _ σ st₀ (crossBarrierOk_of_xStruct hNW k hT hP hU hX hW) hdrf

end OpLean.High
