/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CfgAsyncDefs
public import OpLean.Lang.AsyncInstr

/-!
# Free-Running Waves Follow the Lock-Step Walk (`OpLean.Lang.CfgAsync`)

On the compiled control-flow graph every wave has its own position and branches on its own
`scc` (`CfgAsyncStep`). This file shows that, for a program whose instructions are
*control-pure* (the scalar registers and `scc` after an instruction depend only on the scalar
registers, `scc` and the kernel arguments before it), and for a start state in which all waves
agree on their scalar registers and `scc`, every complete asynchronous run of the CFG is an
asynchronous execution (`BvWgAsyncExec`) of one instruction trace: the lock-step walk
`LockWalk` of the CFG.

* `instrCtrlPure`, `execBvInstr_ctrl_of_pure`: control purity and its semantic meaning.
* `LockPath.lockRun`, `LockPath.trans`, `LockPath.walk`, `LockWalk.det`: basic facts.
* `cfgAsyncRun_lockWalk`: the main theorem.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

/-! ## 1. Control purity -/

/-- `true` if the new scalar registers and `scc` after `ins` depend only on the old scalar
registers, `scc` and the kernel arguments: every scalar instruction (including `s_load`, which
reads the kernel arguments), and every vector/memory instruction whose destination is not an SGPR
span. -/
def instrCtrlPure : Cdna3Instr → Bool
  | .bufferLoad _ vdata _ _ _ => vdata.kind != .sgpr
  | .globalLoad _ vdst _ _ _ => vdst.kind != .sgpr
  | .dsRead _ vdst _ _ => vdst.kind != .sgpr
  | .dsSwizzle vdst _ _ => vdst.kind != .sgpr
  | .vMfma _ vdst _ _ _ => vdst.kind != .sgpr
  | .vWmma _ vdst _ _ _ => vdst.kind != .sgpr
  | .vAlu _ dst _ => dst.kind != .sgpr
  | .vAluOp _ dst _ => dst.kind != .sgpr
  | _ => true

/-- Every instruction of every block is control-pure. -/
def Cdna3Program.ctrlPure (prog : Cdna3Program) : Bool :=
  prog.blocks.all (fun b => b.instrs.all instrCtrlPure)

omit [OpLean.Lang.HwFp] in
private theorem foldl_inv {α β : Type _} (P : α → Prop) (f : α → β → α) (l : List β)
    (h : ∀ a b, P a → P (f a b)) : ∀ a, P a → P (l.foldl f a) := by
  induction l with
  | nil => intro a ha; exact ha
  | cons b rest ih => intro a ha; exact ih _ (h a b ha)

omit [OpLean.Lang.HwFp] in
private theorem foldl_rel2 {α β : Type _} (R : α → α → Prop) (f : α → β → α) (l : List β)
    (h : ∀ a₁ a₂ b, R a₁ a₂ → R (f a₁ b) (f a₂ b)) :
    ∀ a₁ a₂, R a₁ a₂ → R (l.foldl f a₁) (l.foldl f a₂) := by
  induction l with
  | nil => intro a₁ a₂ ha; exact ha
  | cons b rest ih => intro a₁ a₂ ha; exact ih _ _ (h a₁ a₂ b ha)

omit [OpLean.Lang.HwFp] in
theorem bvWriteSpanDwords_ctrl {W : Nat} (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) (h : ¬ sp.kind = .sgpr) :
    (bvWriteSpanDwords st sp n vals).sgprs = st.sgprs ∧
      (bvWriteSpanDwords st sp n vals).scc = st.scc := by
  obtain ⟨kind, base, cnt⟩ := sp
  unfold bvWriteSpanDwords
  refine foldl_inv (fun c : BvWaveState W => c.sgprs = st.sgprs ∧ c.scc = st.scc) _ _
    (fun a d ha => ?_) st ⟨rfl, rfl⟩
  cases kind
  · exact ha
  · exact ha
  · exact absurd rfl h

private theorem execWmma_ctrl {W : Nat} (st : BvWaveState W) (vdst srcA srcB accSrc : GRegSpan)
    (h : ¬ vdst.kind = .sgpr) :
    (execWmma16x16x16Bf16 st vdst srcA srcB accSrc).sgprs = st.sgprs ∧
      (execWmma16x16x16Bf16 st vdst srcA srcB accSrc).scc = st.scc := by
  unfold execWmma16x16x16Bf16
  split
  · exact bvWriteSpanDwords_ctrl _ _ _ _ h
  · exact ⟨rfl, rfl⟩

omit [OpLean.Lang.HwFp] in
private theorem bvLoadKernargs_ctrl {W : Nat} (v₁ v₂ : BvWaveState W) (hs : v₁.sgprs = v₂.sgprs)
    (hc : v₁.scc = v₂.scc) (hk : v₁.kernarg = v₂.kernarg) (sdst count sbase offset : Nat) :
    (bvLoadKernargs v₁ sdst count sbase offset).sgprs =
        (bvLoadKernargs v₂ sdst count sbase offset).sgprs ∧
      (bvLoadKernargs v₁ sdst count sbase offset).scc =
        (bvLoadKernargs v₂ sdst count sbase offset).scc := by
  obtain ⟨H₁, L₁, k₁, s₁, vg₁, ag₁, c₁⟩ := v₁
  obtain ⟨H₂, L₂, k₂, s₂, vg₂, ag₂, c₂⟩ := v₂
  simp only at hs hc hk
  subst hs hc hk
  unfold bvLoadKernargs
  dsimp only
  refine foldl_rel2 (fun a b : BvWaveState W => a.sgprs = b.sgprs ∧ a.scc = b.scc) _ _
    (fun a₁ a₂ d ha => ?_) _ _ ⟨rfl, rfl⟩
  exact ⟨by simp only [ha.1], ha.2⟩

omit [OpLean.Lang.HwFp] in
private theorem ctrl_of_frame {W : Nat} {f : BvWaveState W → BvWaveState W}
    (hf : ∀ v, (f v).sgprs = v.sgprs ∧ (f v).scc = v.scc) {v₁ v₂ : BvWaveState W}
    (hs : v₁.sgprs = v₂.sgprs) (hc : v₁.scc = v₂.scc) :
    (f v₁).sgprs = (f v₂).sgprs ∧ (f v₁).scc = (f v₂).scc :=
  ⟨by rw [(hf v₁).1, (hf v₂).1, hs], by rw [(hf v₁).2, (hf v₂).2, hc]⟩

/-- A control-pure instruction computes the new scalar registers and `scc` from the old scalar
registers, `scc` and the kernel arguments only. -/
theorem execBvInstr_ctrl_of_pure {W} {ins} (h : instrCtrlPure ins = true) {v₁ v₂ : BvWaveState W}
    (hs : v₁.sgprs = v₂.sgprs) (hc : v₁.scc = v₂.scc) (hk : v₁.kernarg = v₂.kernarg) :
    (execBvInstr ins v₁).sgprs = (execBvInstr ins v₂).sgprs ∧
      (execBvInstr ins v₁).scc = (execBvInstr ins v₂).scc := by
  cases ins with
  | sLoad => exact bvLoadKernargs_ctrl v₁ v₂ hs hc hk _ _ _ _
  | bufferLoad _ vd _ _ _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact bvWriteSpanDwords_ctrl v vd _ _ h) hs hc
  | globalLoad _ vd _ _ _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact bvWriteSpanDwords_ctrl v vd _ _ h) hs hc
  | dsRead _ vd _ _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact bvWriteSpanDwords_ctrl v vd _ _ h) hs hc
  | dsSwizzle vd _ _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact bvWriteSpanDwords_ctrl v vd _ _ h) hs hc
  | vMfma _ vd _ _ _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact bvWriteSpanDwords_ctrl v vd _ _ h) hs hc
  | vAlu _ vd _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact bvWriteSpanDwords_ctrl v vd _ _ h) hs hc
  | vAluOp _ vd _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact bvWriteSpanDwords_ctrl v vd _ _ h) hs hc
  | vWmma _ vd _ _ _ =>
      simp only [instrCtrlPure, bne_iff_ne, ne_eq] at h
      exact ctrl_of_frame (f := execBvInstr _)
        (fun v => by simp only [execBvInstr]; exact execWmma_ctrl v vd _ _ _ h) hs hc
  | _ =>
      obtain ⟨H₁, L₁, k₁, s₁, vg₁, ag₁, c₁⟩ := v₁
      obtain ⟨H₂, L₂, k₂, s₂, vg₂, ag₂, c₂⟩ := v₂
      simp only at hs hc hk
      subst hs hc hk
      exact ⟨rfl, rfl⟩

omit [OpLean.Lang.HwFp] in
/-- Every instruction of a control-pure program is control-pure. -/
theorem cfgInstrAt_ctrlPure {prog : Cdna3Program} {p : CfgPos} {ins : Cdna3Instr}
    (h : cfgInstrAt prog p = some ins) (hC : prog.ctrlPure = true) :
    instrCtrlPure ins = true := by
  unfold cfgInstrAt at h
  unfold Cdna3Program.ctrlPure at hC
  rw [List.all_eq_true] at hC
  split at h
  · rename_i blk hblk
    have hb := hC blk (List.mem_of_getElem? hblk)
    rw [List.all_eq_true] at hb
    exact hb ins (List.mem_of_getElem? h)
  · exact absurd h (by simp)

/-! ## 2. Lock-step paths and walks -/

omit [OpLean.Lang.HwFp] in
private theorem lockRun_cons {NW W : Nat} (x : MItem W) (xs : MProg W)
    (st : BvWorkgroupState NW W) :
    MProg.lockRun (x :: xs) st = MProg.lockRun xs (MProg.lockRun [x] st) := by
  cases x <;> rfl

/-- The state at the end of a lock-step path is the lock-step run of its instruction trace. -/
theorem LockPath.lockRun {NW W : Nat} {prog : Cdna3Program} {p q : CfgPos}
    {st st' : BvWorkgroupState NW W} {σ : List Cdna3Instr} (h : LockPath prog p st σ q st') :
    MProg.lockRun (σ.map cfgItem) st = st' := by
  induction h with
  | refl => rfl
  | step _ _ _ _ _ _ _ _ _ _ _ ih => rw [List.map_cons, lockRun_cons, ih]

theorem LockPath.trans {NW W : Nat} {prog : Cdna3Program} {p q r : CfgPos}
    {st st' st'' : BvWorkgroupState NW W} {σ₁ σ₂ : List Cdna3Instr}
    (h₁ : LockPath prog p st σ₁ q st') (h₂ : LockPath prog q st' σ₂ r st'') :
    LockPath prog p st (σ₁ ++ σ₂) r st'' := by
  induction h₁ with
  | refl => exact h₂
  | step p q ins b p' st st' h1 h2 h3 _ ih => exact LockPath.step p r ins b p' st st'' h1 h2 h3 (ih h₂)

theorem LockPath.walk {NW W : Nat} {prog : Cdna3Program} {p q : CfgPos}
    {st st' : BvWorkgroupState NW W} {σ₁ σ₂ : List Cdna3Instr}
    (h₁ : LockPath prog p st σ₁ q st') (h₂ : LockWalk prog (some q) st' σ₂) :
    LockWalk prog (some p) st (σ₁ ++ σ₂) := by
  induction h₁ with
  | refl => exact h₂
  | step p q ins b p' st st' h1 h2 h3 _ ih =>
      refine LockWalk.step p ins b st h1 h2 ?_
      rw [h3]
      exact ih h₂

/-- The lock-step walk is deterministic (for a non-empty workgroup). -/
theorem LockWalk.det {NW W : Nat} {prog : Cdna3Program} {pos : Option CfgPos}
    {st : BvWorkgroupState NW W} {σ₁ σ₂ : List Cdna3Instr} (hNW : 0 < NW)
    (h₁ : LockWalk prog pos st σ₁) (h₂ : LockWalk prog pos st σ₂) : σ₁ = σ₂ := by
  induction h₁ generalizing σ₂ with
  | halted st => cases h₂; rfl
  | fallOff p st hnone =>
      cases h₂ with
      | fallOff => rfl
      | step _ _ _ _ hins _ _ => rw [hnone] at hins; cases hins
  | step p ins b st hins hb _ ih =>
      cases h₂ with
      | fallOff _ _ hnone => rw [hnone] at hins; cases hins
      | step _ ins' b' _ hins' hb' hw =>
          rw [hins] at hins'
          cases hins'
          have hbb : b = b' := (hb ⟨0, hNW⟩).symm.trans (hb' ⟨0, hNW⟩)
          subst hbb
          rw [ih hw]

/-! ## 3. Free-running waves follow the lock-step walk -/

private theorem cfgItem_of_ne {W : Nat} {ins : Cdna3Instr} (h : ins ≠ .sBarrier) :
    cfgItem (W := W) ins = .op (instrOp ins) := by
  cases ins <;> first | rfl | exact absurd rfl h

private theorem toProg_getElem? {NW W : Nat} (σ : List Cdna3Instr) (k : Nat) :
    (MProg.toProg (NW := NW) (σ.map (cfgItem (W := W))))[k]? =
      σ[k]?.map (fun ins => (cfgItem ins).toProgOp) := by
  simp only [MProg.toProg, List.getElem?_map, Option.map_map]
  rfl

/-- Lock-step execution of one control-pure instruction: kernel arguments are unchanged, and each
wave's scalar registers and `scc` are those of the instruction executed on its own view. -/
private theorem applyWaves_ctrl {NW W : Nat} {ins : Cdna3Instr} (hP : instrCtrlPure ins = true) :
    ∀ (ws : List (Fin NW)) (st : BvWorkgroupState NW W), ws.Nodup →
      (applyWaves (instrOp (W := W) ins).lift ws st).kernarg = st.kernarg ∧
      ∀ w, (w ∉ ws → (applyWaves (instrOp ins).lift ws st).waves w = st.waves w) ∧
        (w ∈ ws →
          ((applyWaves (instrOp ins).lift ws st).waves w).sgprs =
            (execBvInstr ins (waveView st w)).sgprs ∧
          ((applyWaves (instrOp ins).lift ws st).waves w).scc =
            (execBvInstr ins (waveView st w)).scc)
  | [], st, _ => ⟨rfl, fun _ => ⟨fun _ => rfl, fun h => absurd h List.not_mem_nil⟩⟩
  | u :: ws, st, hnd => by
      have hnd' := List.nodup_cons.mp hnd
      obtain ⟨ihk, ihw⟩ := applyWaves_ctrl hP ws
        (applyWaveResult st u (execBvInstr ins (waveView st u))) hnd'.2
      have hdef : applyWaves (instrOp (W := W) ins).lift (u :: ws) st =
          applyWaves (instrOp ins).lift ws
            (applyWaveResult st u (execBvInstr ins (waveView st u))) := rfl
      refine ⟨ihk, fun w => ⟨fun hw => ?_, fun hw => ?_⟩⟩
      · have hwu : w ≠ u := fun h => hw (h ▸ List.mem_cons_self ..)
        have hws : w ∉ ws := fun h => hw (List.mem_cons_of_mem _ h)
        rw [hdef, (ihw w).1 hws]
        exact applyWaveResult_waves_ne _ _ hwu
      · by_cases hwu : w = u
        · subst hwu
          rw [hdef, (ihw w).1 hnd'.1, applyWaveResult_waves_same]
          exact ⟨rfl, rfl⟩
        · have hws : w ∈ ws := by simpa [hwu] using hw
          obtain ⟨h1, h2⟩ := (ihw w).2 hws
          rw [hdef]
          have hv := execBvInstr_ctrl_of_pure hP
            (v₁ := waveView (applyWaveResult st u (execBvInstr ins (waveView st u))) w)
            (v₂ := waveView st w)
            (by simp [applyWaveResult_waves_ne _ _ hwu])
            (by simp [applyWaveResult_waves_ne _ _ hwu]) rfl
          exact ⟨h1.trans hv.1, h2.trans hv.2⟩

private theorem lockRun1_ctrl {NW W : Nat} {ins : Cdna3Instr} (hP : instrCtrlPure ins = true)
    (st : BvWorkgroupState NW W) :
    (MProg.lockRun [cfgItem ins] st).kernarg = st.kernarg ∧
    ∀ w, ((MProg.lockRun [cfgItem ins] st).waves w).sgprs =
          (execBvInstr ins (waveView st w)).sgprs ∧
        ((MProg.lockRun [cfgItem ins] st).waves w).scc = (execBvInstr ins (waveView st w)).scc := by
  by_cases hb : ins = .sBarrier
  · subst hb
    exact ⟨rfl, fun _ => ⟨rfl, rfl⟩⟩
  · rw [cfgItem_of_ne hb]
    have h := applyWaves_ctrl hP (List.finRange NW) st (List.nodup_finRange NW)
    exact ⟨h.1, fun w => (h.2 w).2 (List.mem_finRange w)⟩

/-- All waves agree on their scalar registers and `scc`. -/
private def Unif {NW W : Nat} (st : BvWorkgroupState NW W) : Prop :=
  ∀ w w', (st.waves w).sgprs = (st.waves w').sgprs ∧ (st.waves w).scc = (st.waves w').scc

private def cfgFetch (prog : Cdna3Program) : Option CfgPos → Option Cdna3Instr
  | some p => cfgInstrAt prog p
  | none => none

omit [OpLean.Lang.HwFp] in
private theorem cfgFetch_eq_some {prog : Cdna3Program} {x : Option CfgPos} {ins : Cdna3Instr}
    (h : cfgFetch prog x = some ins) : ∃ p, x = some p ∧ cfgInstrAt prog p = some ins := by
  cases x with
  | none => cases h
  | some p => exact ⟨p, rfl, h⟩

/-- One step of the deterministic lock-step walk (the condition flag is read from wave `w0`). -/
private def lstep {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW)
    (x : Option CfgPos × BvWorkgroupState NW W) : Option CfgPos × BvWorkgroupState NW W :=
  match x.1 with
  | some p =>
      match cfgInstrAt prog p with
      | some ins =>
          (cfgSucc p ins ((MProg.lockRun [cfgItem ins] x.2).waves w0).scc,
            MProg.lockRun [cfgItem ins] x.2)
      | none => (none, x.2)
  | none => (none, x.2)

private theorem lstep_some {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW)
    {x : Option CfgPos × BvWorkgroupState NW W} {p : CfgPos} {ins : Cdna3Instr}
    (hX : x.1 = some p) (hins : cfgInstrAt prog p = some ins) :
    lstep prog w0 x = (cfgSucc p ins ((MProg.lockRun [cfgItem ins] x.2).waves w0).scc,
      MProg.lockRun [cfgItem ins] x.2) := by
  obtain ⟨pos, st⟩ := x
  simp only at hX
  subst hX
  simp [lstep, hins]

private theorem lstep_cases {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW)
    (x : Option CfgPos × BvWorkgroupState NW W) :
    (lstep prog w0 x).2 = x.2 ∨ ∃ p ins, x.1 = some p ∧ cfgInstrAt prog p = some ins ∧
      (lstep prog w0 x).2 = MProg.lockRun [cfgItem ins] x.2 := by
  obtain ⟨pos, st⟩ := x
  cases pos with
  | none => exact Or.inl rfl
  | some p =>
      cases h : cfgInstrAt prog p with
      | none => left; simp [lstep, h]
      | some ins => right; exact ⟨p, ins, rfl, h, by simp [lstep, h]⟩

/-- The lock-step walk from block `0`, index `0`, after `k` steps. -/
private def LS {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW) (st₀ : BvWorkgroupState NW W) :
    Nat → Option CfgPos × BvWorkgroupState NW W
  | 0 => (some (0, 0), st₀)
  | k + 1 => lstep prog w0 (LS prog w0 st₀ k)

private theorem LS_succ {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW)
    (st₀ : BvWorkgroupState NW W) (k : Nat) :
    LS prog w0 st₀ (k + 1) = lstep prog w0 (LS prog w0 st₀ k) := rfl

/-- The `k`-th instruction of the lock-step walk (`none` once the walk has ended). -/
private def IS {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW) (st₀ : BvWorkgroupState NW W)
    (k : Nat) : Option Cdna3Instr :=
  cfgFetch prog (LS prog w0 st₀ k).1

private theorem LSK {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW)
    (hC : prog.ctrlPure = true) (st₀ : BvWorkgroupState NW W) (hU : Unif st₀) :
    ∀ k, (LS prog w0 st₀ k).2.kernarg = st₀.kernarg ∧ Unif (LS prog w0 st₀ k).2
  | 0 => ⟨rfl, hU⟩
  | k + 1 => by
      obtain ⟨hk, hu⟩ := LSK prog w0 hC st₀ hU k
      rw [LS_succ]
      rcases lstep_cases prog w0 (LS prog w0 st₀ k) with h | ⟨p, ins, _, hins, h⟩
      · rw [h]; exact ⟨hk, hu⟩
      · rw [h]
        have hP := cfgInstrAt_ctrlPure hins hC
        obtain ⟨hk1, hw⟩ := lockRun1_ctrl hP (LS prog w0 st₀ k).2
        refine ⟨hk1.trans hk, fun w w' => ?_⟩
        obtain ⟨a1, a2⟩ := hw w
        obtain ⟨b1, b2⟩ := hw w'
        have hp := execBvInstr_ctrl_of_pure hP (v₁ := waveView (LS prog w0 st₀ k).2 w)
          (v₂ := waveView (LS prog w0 st₀ k).2 w') (hu w w').1 (hu w w').2 rfl
        exact ⟨a1.trans (hp.1.trans b1.symm), a2.trans (hp.2.trans b2.symm)⟩

/-- Number of barriers among the first `k` instructions. -/
private def nbar (I : Nat → Option Cdna3Instr) : Nat → Nat
  | 0 => 0
  | k + 1 => nbar I k + (if I k = some .sBarrier then 1 else 0)

omit [OpLean.Lang.HwFp] in
private theorem nbar_mono (I : Nat → Option Cdna3Instr) {a b : Nat} (h : a ≤ b) :
    nbar I a ≤ nbar I b := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => simp only [nbar]; omega

omit [OpLean.Lang.HwFp] in
private theorem nbar_lt (I : Nat → Option Cdna3Instr) {k k' : Nat} (hk : I k = some .sBarrier)
    (h : k < k') : nbar I k < nbar I k' := by
  have h1 : nbar I (k + 1) = nbar I k + 1 := by simp [nbar, hk]
  have h2 := nbar_mono I (show k + 1 ≤ k' from h)
  omega

omit [OpLean.Lang.HwFp] in
private theorem exists_list (I : Nat → Option Cdna3Instr) :
    ∀ L, (∀ k, k < L → I k ≠ none) →
      ∃ σ : List Cdna3Instr, σ.length = L ∧ ∀ k, k < L → σ[k]? = I k
  | 0, _ => ⟨[], rfl, fun _ hk => absurd hk (Nat.not_lt_zero _)⟩
  | L + 1, h => by
      obtain ⟨σ, hl, hσ⟩ := exists_list I L (fun k hk => h k (by omega))
      obtain ⟨ins, hins⟩ := Option.ne_none_iff_exists'.mp (h L (by omega))
      refine ⟨σ ++ [ins], by simp [hl], fun k hk => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | hk
      · rw [List.getElem?_append_left (by omega), hσ k hk]
      · subst hk
        rw [List.getElem?_append_right (by omega), hl, Nat.sub_self, hins]
        rfl

/-- Simulation invariant between an asynchronous CFG state `s` and the lock-step walk: wave `w`
has executed the first `n w` instructions of the walk. -/
private def SimInv {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW) (st₀ : BvWorkgroupState NW W)
    (s : CfgAsyncState NW W) (n : Fin NW → Nat) : Prop :=
  (∀ w, s.pos w = (LS prog w0 st₀ (n w)).1 ∨ (s.pos w = none ∧ IS prog w0 st₀ (n w) = none)) ∧
  (∀ w, (s.wg.waves w).sgprs = ((LS prog w0 st₀ (n w)).2.waves w).sgprs ∧
        (s.wg.waves w).scc = ((LS prog w0 st₀ (n w)).2.waves w).scc) ∧
  s.wg.kernarg = st₀.kernarg ∧
  (∀ w k, k < n w → IS prog w0 st₀ k ≠ none) ∧
  (∀ w w', nbar (IS prog w0 st₀) (n w) = nbar (IS prog w0 st₀) (n w')) ∧
  (∀ σ : List Cdna3Instr, (∀ k, k < σ.length → σ[k]? = IS prog w0 st₀ k) →
    (∀ w, n w ≤ σ.length) →
    BvWgAsyncExec (MProg.toProg (σ.map (cfgItem (W := W)))) ⟨st₀, fun _ => 0⟩ ⟨s.wg, n⟩)

private theorem simInv_step {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW)
    (hC : prog.ctrlPure = true) (st₀ : BvWorkgroupState NW W) (hU : Unif st₀)
    {s s' : CfgAsyncState NW W} {n : Fin NW → Nat} (hI : SimInv prog w0 st₀ s n)
    (hs : CfgAsyncStep prog s s') : ∃ n', SimInv prog w0 st₀ s' n' := by
  obtain ⟨hpos, hctl, hker, hpre, hnb, hex⟩ := hI
  have hXof : ∀ w p, s.pos w = some p → (LS prog w0 st₀ (n w)).1 = some p := by
    intro w p hp
    rcases hpos w with h | ⟨h, _⟩
    · rw [← h, hp]
    · rw [hp] at h; cases h
  cases hs with
  | wave w p ins hp hins hnbar =>
      have hX := hXof w p hp
      have hIS : IS prog w0 st₀ (n w) = some ins := by
        unfold IS; rw [hX]; exact hins
      have hstep := lstep_some prog w0 hX hins
      rw [← LS_succ] at hstep
      have hP := cfgInstrAt_ctrlPure hins hC
      have hU1 := (LSK prog w0 hC st₀ hU (n w + 1)).2
      rw [hstep] at hU1
      have hK0 := (LSK prog w0 hC st₀ hU (n w)).1
      have hpure := execBvInstr_ctrl_of_pure hP (v₁ := waveView s.wg w)
        (v₂ := waveView (LS prog w0 st₀ (n w)).2 w) (hctl w).1 (hctl w).2 (hker.trans hK0.symm)
      have hlr := (lockRun1_ctrl hP (LS prog w0 st₀ (n w)).2).2 w
      have hsc : (execBvInstr ins (waveView s.wg w)).scc =
          ((MProg.lockRun [cfgItem ins] (LS prog w0 st₀ (n w)).2).waves w0).scc := by
        rw [hpure.2, ← hlr.2]
        exact (hU1 w w0).2
      have hnbw : nbar (IS prog w0 st₀) (n w + 1) = nbar (IS prog w0 st₀) (n w) := by
        simp [nbar, hIS, hnbar]
      refine ⟨updatePc n w (n w + 1), ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro u
        by_cases hu : u = w
        · subst hu
          left
          show (if u = u then _ else _) = _
          rw [ite_eq_left rfl, updatePc_self, hstep, hsc]
        · show (if u = w then _ else _) = _ ∨ ((if u = w then _ else _) = none ∧ _)
          rw [ite_eq_right hu, updatePc_ne _ _ hu]
          exact hpos u
      · intro u
        by_cases hu : u = w
        · subst hu
          show ((applyWaveResult s.wg u (execBvInstr ins (waveView s.wg u))).waves u).sgprs = _ ∧
            ((applyWaveResult s.wg u (execBvInstr ins (waveView s.wg u))).waves u).scc = _
          rw [applyWaveResult_waves_same, updatePc_self, hstep]
          exact ⟨hpure.1.trans hlr.1.symm, hpure.2.trans hlr.2.symm⟩
        · show ((applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))).waves u).sgprs = _ ∧
            ((applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))).waves u).scc = _
          rw [applyWaveResult_waves_ne _ _ hu, updatePc_ne _ _ hu]
          exact hctl u
      · exact hker
      · intro u k hk
        by_cases hu : u = w
        · subst hu
          rw [updatePc_self] at hk
          rcases Nat.lt_succ_iff_lt_or_eq.mp hk with h | h
          · exact hpre _ _ h
          · rw [h, hIS]; simp
        · rw [updatePc_ne _ _ hu] at hk
          exact hpre u k hk
      · have key : ∀ v, nbar (IS prog w0 st₀) (updatePc n w (n w + 1) v) =
            nbar (IS prog w0 st₀) (n v) := by
          intro v
          by_cases hv : v = w
          · subst hv; rw [updatePc_self, hnbw]
          · rw [updatePc_ne _ _ hv]
        intro u u'
        rw [key, key]
        exact hnb u u'
      · intro σ hσ hlen
        have hlen0 : ∀ u, n u ≤ σ.length := by
          intro u
          have := hlen u
          by_cases hu : u = w
          · subst hu; rw [updatePc_self] at this; omega
          · rw [updatePc_ne _ _ hu] at this; exact this
        have hlt : n w < σ.length := by
          have := hlen w
          rw [updatePc_self] at this
          omega
        refine BvWgAsyncExec.trans (hex σ hσ hlen0)
          (BvWgAsyncExec.step (BvWgAsyncStep.waveStep _ w (instrOp ins).lift ?_)
            (BvWgAsyncExec.refl _))
        rw [toProg_getElem?]
        show σ[n w]?.map _ = _
        rw [hσ _ hlt, hIS]
        simp [cfgItem_of_ne hnbar, MItem.toProgOp]
  | fallOff w p hp hnone =>
      refine ⟨n, ?_, hctl, hker, hpre, hnb, hex⟩
      intro u
      by_cases hu : u = w
      · subst hu
        right
        refine ⟨ite_eq_left rfl, ?_⟩
        unfold IS
        rw [hXof u p hp]
        exact hnone
      · show (if u = w then _ else _) = _ ∨ ((if u = w then _ else _) = none ∧ _)
        rw [ite_eq_right hu]
        exact hpos u
  | barrier hbar hexist =>
      obtain ⟨w₁, hw₁⟩ := hexist
      have ⟨p₁, hp₁⟩ : ∃ p, s.pos w₁ = some p := by
        cases h : s.pos w₁ with
        | none => exact absurd h hw₁
        | some p => exact ⟨p, rfl⟩
      have hX₁ : (LS prog w0 st₀ (n w₁)).1 = some p₁ := hXof w₁ p₁ hp₁
      have hIS₁ : IS prog w0 st₀ (n w₁) = some .sBarrier := by
        unfold IS; rw [hX₁]; exact hbar w₁ p₁ hp₁
      have hallSome : ∀ u, (s.pos u).isSome = true := by
        intro u
        cases hpu : s.pos u with
        | some _ => rfl
        | none =>
            exfalso
            have hISu : IS prog w0 st₀ (n u) = none := by
              rcases hpos u with h | ⟨_, h⟩
              · rw [hpu] at h; unfold IS; rw [← h]; rfl
              · exact h
            rcases Nat.lt_trichotomy (n u) (n w₁) with hlt | heq0 | hlt
            · exact hpre w₁ (n u) hlt hISu
            · rw [heq0, hIS₁] at hISu; cases hISu
            · have := nbar_lt _ hIS₁ hlt
              have := hnb w₁ u
              omega
      let ps : Fin NW → CfgPos := fun w => (s.pos w).getD (0, 0)
      have hps : ∀ w, s.pos w = some (ps w) := by
        intro w
        have hsw := hallSome w
        dsimp only [ps]
        cases hpw : s.pos w with
        | none => rw [hpw] at hsw; cases hsw
        | some _ => rfl
      have hbar' : ∀ w, cfgInstrAt prog (ps w) = some .sBarrier := fun w => hbar w (ps w) (hps w)
      have hmap : (fun w => (s.pos w).map fun p => (p.1, p.2 + 1)) =
          (fun w => some ((ps w).1, (ps w).2 + 1)) := by
        funext w; simp [hps w]
      rw [hmap]
      have hX : ∀ w, (LS prog w0 st₀ (n w)).1 = some (ps w) := fun w => hXof w _ (hps w)
      have hIS : ∀ w, IS prog w0 st₀ (n w) = some .sBarrier := by
        intro w; unfold IS; rw [hX w]; exact hbar' w
      have heq : ∀ w, n w = n w0 := by
        intro w
        rcases Nat.lt_trichotomy (n w) (n w0) with h | h | h
        · have := nbar_lt _ (hIS w) h
          have := hnb w w0
          omega
        · exact h
        · have := nbar_lt _ (hIS w0) h
          have := hnb w w0
          omega
      have hstep : ∀ w, LS prog w0 st₀ (n w0 + 1) =
          (some ((ps w).1, (ps w).2 + 1), (LS prog w0 st₀ (n w0)).2) := by
        intro w
        rw [LS_succ, lstep_some prog w0 (by rw [← heq w]; exact hX w) (hbar' w)]
        rfl
      refine ⟨fun _ => n w0 + 1, ?_, ?_, hker, ?_, fun _ _ => rfl, ?_⟩
      · intro w
        left
        show some ((ps w).1, (ps w).2 + 1) = _
        rw [hstep w]
      · intro w
        show (s.wg.waves w).sgprs = _ ∧ (s.wg.waves w).scc = _
        rw [hstep w]
        have := hctl w
        rw [heq w] at this
        exact this
      · intro w k hk
        rcases Nat.lt_succ_iff_lt_or_eq.mp hk with h | h
        · exact hpre w k (by rw [heq w]; exact h)
        · rw [h, hIS w0]; simp
      · intro σ hσ hlen
        have hn : n = fun _ => n w0 := funext heq
        have hlt : n w0 < σ.length := by have : n w0 + 1 ≤ σ.length := hlen w0; omega
        have h0 := hex σ hσ (fun u => by rw [heq u]; have : n w0 + 1 ≤ σ.length := hlen u; omega)
        rw [hn] at h0
        refine h0.trans (BvWgAsyncExec.step (BvWgAsyncStep.barrierStep _ (n w0) ?_ (fun _ => rfl))
          (BvWgAsyncExec.refl _))
        rw [toProg_getElem?, hσ _ hlt, hIS w0]
        rfl

private theorem lockWalk_of {NW W : Nat} (prog : Cdna3Program) (w0 : Fin NW)
    (hC : prog.ctrlPure = true) (st₀ : BvWorkgroupState NW W) (hU : Unif st₀) :
    ∀ (σ : List Cdna3Instr) (k : Nat), (∀ j, j < σ.length → σ[j]? = IS prog w0 st₀ (k + j)) →
      IS prog w0 st₀ (k + σ.length) = none →
      LockWalk prog (LS prog w0 st₀ k).1 (LS prog w0 st₀ k).2 σ
  | [], k, _, hn => by
      have hn' : cfgFetch prog (LS prog w0 st₀ k).1 = none := hn
      revert hn'
      cases (LS prog w0 st₀ k).1 with
      | none => intro _; exact LockWalk.halted _
      | some p => intro h; exact LockWalk.fallOff p _ h
  | ins :: rest, k, hσ, hn => by
      have h0 : IS prog w0 st₀ k = some ins := by
        have := hσ 0 (by simp)
        simpa using this.symm
      obtain ⟨p, hX, hins⟩ := cfgFetch_eq_some h0
      have hstep := lstep_some prog w0 hX hins
      have ih := lockWalk_of prog w0 hC st₀ hU rest (k + 1)
        (fun j hj => by
          have := hσ (j + 1) (by simp; omega)
          rw [show k + 1 + j = k + (j + 1) by omega]
          simpa using this)
        (by rw [show k + 1 + rest.length = k + (ins :: rest).length by simp; omega]; exact hn)
      have hu := (LSK prog w0 hC st₀ hU (k + 1)).2
      rw [LS_succ, hstep] at ih hu
      rw [hX]
      exact LockWalk.step p ins _ _ hins (fun w => (hu w w0).2) ih

/-- **Free-running waves follow the lock-step walk.** For a control-pure program and a start
state in which all waves agree on their scalar registers and `scc`, every complete asynchronous
run of the CFG is an asynchronous execution of the instruction trace of the (finite) lock-step
walk from block `0`, index `0`, ending with every wave past the whole trace. -/
theorem cfgAsyncRun_lockWalk {NW W : Nat} (hNW : 0 < NW) (prog : Cdna3Program)
    (hC : prog.ctrlPure = true) {st₀ stF : BvWorkgroupState NW W}
    (hU : ∀ w w' : Fin NW, (st₀.waves w).sgprs = (st₀.waves w').sgprs ∧
      (st₀.waves w).scc = (st₀.waves w').scc)
    (hRun : CfgAsyncRun prog st₀ stF) :
    ∃ σ : List Cdna3Instr, LockWalk prog (some (0, 0)) st₀ σ ∧
      BvWgAsyncExec (MProg.toProg (σ.map (cfgItem (W := W))))
        ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => σ.length⟩ := by
  let w0 : Fin NW := ⟨0, hNW⟩
  have hInit : SimInv prog w0 st₀ ⟨st₀, fun _ => some (0, 0)⟩ (fun _ => 0) := by
    refine ⟨fun _ => Or.inl rfl, fun _ => ⟨rfl, rfl⟩, rfl, fun _ k hk => absurd hk
      (Nat.not_lt_zero k), fun _ _ => rfl, fun σ _ _ => BvWgAsyncExec.refl _⟩
  have reach : ∀ s s' : CfgAsyncState NW W, CfgAsyncExec prog s s' →
      ∀ n, SimInv prog w0 st₀ s n → ∃ n', SimInv prog w0 st₀ s' n' := by
    intro s s' h
    induction h with
    | refl _ => exact fun n hn => ⟨n, hn⟩
    | step hs _ ih =>
        intro n hn
        obtain ⟨n', hn'⟩ := simInv_step prog w0 hC st₀ hU hn hs
        exact ih n' hn'
  obtain ⟨n, hpos, _, _, hpre, _, hex⟩ := reach _ _ hRun _ hInit
  have hnone : ∀ w, IS prog w0 st₀ (n w) = none := by
    intro w
    rcases hpos w with h | ⟨_, h⟩
    · unfold IS
      rw [← h]
      rfl
    · exact h
  have heq : ∀ w, n w = n w0 := by
    intro w
    rcases Nat.lt_trichotomy (n w) (n w0) with h | h | h
    · exact absurd (hnone w) (hpre w0 _ h)
    · exact h
    · exact absurd (hnone w0) (hpre w _ h)
  obtain ⟨σ, hlen, hσ⟩ := exists_list (IS prog w0 st₀) (n w0) (fun k hk => hpre w0 k hk)
  refine ⟨σ, ?_, ?_⟩
  · have := lockWalk_of prog w0 hC st₀ hU σ 0
      (fun j hj => by rw [Nat.zero_add]; exact hσ j (hlen ▸ hj))
      (by rw [Nat.zero_add, hlen]; exact hnone w0)
    exact this
  · have h := hex σ (fun k hk => hσ k (hlen ▸ hk)) (fun w => by rw [heq w, hlen]; exact Nat.le_refl _)
    rw [show n = fun _ => σ.length from funext fun w => (heq w).trans hlen.symm] at h
    exact h

end OpLean.Lang
