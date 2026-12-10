/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightCross
public import OpLean.High.CfgTrace
public import OpLean.Lang.InflightFrame

/-!
# A Path-Sensitive Cross-Barrier Checker (`OpLean.High.InflightCrossK`)

`crossCheck` (`OpLean.Lang.InflightCross`) is a path-insensitive abstract interpretation of the
compiled CFG: at a conditional branch it follows both edges. On a constant-trip loop
(`s_movk_i32 i, 0; s_movk_i32 n, 6; header: s_cmp_lt_u32 i, n; s_cbranch_scc1 body; s_branch
exit`) it therefore also explores the infeasible zero-trip exit, and rejects kernels whose
cross-barrier condition holds on every feasible path only (e.g. a global load still in flight at
the first barrier of an LDS reduction, a global store after the reduction loop).

`crossCheckK` runs the same abstract bookkeeping (`XState`) together with a small constant
domain (`KState`): the scalar registers whose value is known (set by `s_movk_i32`, copied by
`s_mov_b32`, incremented by `s_add_u32 …, 1`) and the condition flag when it is known (computed by
`s_cmp_lt_u32` on known registers). A conditional branch whose flag is known follows only its
feasible edge. Every other instruction forgets the registers in its syntactic write set
(`instrWritesSgpr`) and, if it writes the flag (`instrWritesScc`), the flag.

* `kStep_corr`: the constant domain is sound for one instruction (`execBvInstr`);
* `kCorr_lockStep`: …and for one lock-step step of a control-pure instruction;
* `xkCheck_sound`: an inductive invariant accepted by `xkCheck` gives `crossBarrierOk` on every
  lock-step walk of a control-pure program;
* `crossCheckK`, `crossCheckK_drfInflight`; `crossOk = crossCheck || crossCheckK`,
  `crossOk_drfInflight`: the form used by `GKernel.inflightCheck`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-! ## 1. The constant domain -/

/-- Known scalar registers (index, value) and the condition flag if known. -/
structure KState where
  kn : List (Nat × BitVec 32)
  sc : Option Bool
  deriving DecidableEq, Repr

def KState.init : KState := ⟨[], none⟩

def knGet (kn : List (Nat × BitVec 32)) (r : Nat) : Option (BitVec 32) :=
  (kn.find? (fun e => e.1 == r)).map Prod.snd

def knKill (kn : List (Nat × BitVec 32)) (r : Nat) : List (Nat × BitVec 32) :=
  kn.filter (fun e => e.1 != r)

/-- Sorted insertion (keeps the list canonical, so equal facts give equal states). -/
def knIns (r : Nat) (v : BitVec 32) : List (Nat × BitVec 32) → List (Nat × BitVec 32)
  | [] => [(r, v)]
  | e :: t => if r ≤ e.1 then (r, v) :: e :: t else e :: knIns r v t

def knSet (kn : List (Nat × BitVec 32)) (r : Nat) (v : BitVec 32) : List (Nat × BitVec 32) :=
  knIns r v (knKill kn r)

/-- Abstract effect of one instruction on the constant domain. -/
def kStep (k : KState) (ins : Cdna3Instr) : KState :=
  match ins with
  | .sMovkI32 dst imm => { k with kn := knSet k.kn dst ((BitVec.ofNat 16 imm).signExtend 32) }
  | .sMovB32 dst src =>
      match knGet k.kn src with
      | some v => { k with kn := knSet k.kn dst v }
      | none => { k with kn := knKill k.kn dst }
  | .sAddImm1U32 dst src =>
      match knGet k.kn src with
      | some v => { kn := knSet k.kn dst (v + 1#32), sc := some (decide (2 ^ 32 ≤ v.toNat + 1)) }
      | none => { kn := knKill k.kn dst, sc := none }
  | .sCmpLtU32 a b =>
      { k with sc := match knGet k.kn a, knGet k.kn b with
                     | some va, some vb => some (decide (va < vb))
                     | _, _ => none }
  | _ => { kn := k.kn.filter (fun e => !instrWritesSgpr ins e.1),
           sc := if instrWritesScc ins then none else k.sc }

omit [OpLean.Lang.HwFp] in
theorem knGet_mem {kn : List (Nat × BitVec 32)} {r : Nat} {u : BitVec 32}
    (h : knGet kn r = some u) : (r, u) ∈ kn := by
  unfold knGet at h
  cases hf : kn.find? (fun e => e.1 == r) with
  | none => rw [hf] at h; cases h
  | some e =>
      rw [hf] at h
      simp only [Option.map_some, Option.some.injEq] at h
      have hm := List.mem_of_find?_eq_some hf
      have he := List.find?_some hf
      simp only [beq_iff_eq] at he
      obtain ⟨a, b⟩ := e
      simp only at he h
      subst he; subst h
      exact hm

omit [OpLean.Lang.HwFp] in
theorem mem_knIns {r : Nat} {v : BitVec 32} :
    ∀ {l : List (Nat × BitVec 32)} {e : Nat × BitVec 32}, e ∈ knIns r v l → e = (r, v) ∨ e ∈ l
  | [], e, h => by simp [knIns] at h; exact Or.inl h
  | x :: t, e, h => by
      unfold knIns at h
      split at h
      · rcases List.mem_cons.1 h with h | h
        · exact Or.inl h
        · exact Or.inr h
      · rcases List.mem_cons.1 h with h | h
        · exact Or.inr (h ▸ List.mem_cons_self)
        · rcases mem_knIns h with h | h
          · exact Or.inl h
          · exact Or.inr (List.mem_cons_of_mem _ h)

omit [OpLean.Lang.HwFp] in
theorem mem_knSet {kn : List (Nat × BitVec 32)} {r s : Nat} {v u : BitVec 32}
    (h : (s, u) ∈ knSet kn r v) : (s = r ∧ u = v) ∨ ((s, u) ∈ kn ∧ s ≠ r) := by
  rcases mem_knIns h with h | h
  · simp only [Prod.mk.injEq] at h; exact Or.inl h
  · unfold knKill at h
    rw [List.mem_filter] at h
    exact Or.inr ⟨h.1, by simpa using h.2⟩

omit [OpLean.Lang.HwFp] in
theorem mem_knKill {kn : List (Nat × BitVec 32)} {r s : Nat} {u : BitVec 32}
    (h : (s, u) ∈ knKill kn r) : (s, u) ∈ kn ∧ s ≠ r := by
  unfold knKill at h
  rw [List.mem_filter] at h
  exact ⟨h.1, by simpa using h.2⟩

/-- The constant facts hold in a wave state. -/
def KCorrW {W : Nat} (k : KState) (v : BvWaveState W) : Prop :=
  (∀ r u, (r, u) ∈ k.kn → v.sgprs r = u) ∧ (∀ b, k.sc = some b → v.scc = b)

omit [OpLean.Lang.HwFp] in
theorem kCorrW_set {W : Nat} {kn : List (Nat × BitVec 32)} {v : BvWaveState W}
    (h : ∀ r u, (r, u) ∈ kn → v.sgprs r = u) (dst : Nat) (x : BitVec 32) :
    ∀ r u, (r, u) ∈ knSet kn dst x → bvSetIdx v.sgprs dst x r = u := by
  intro r u hm
  rcases mem_knSet hm with ⟨rfl, rfl⟩ | ⟨hm, hne⟩
  · exact bvSetIdx_same _ _ _
  · rw [bvSetIdx_of_ne _ _ (by simpa using hne)]; exact h r u hm

omit [OpLean.Lang.HwFp] in
theorem kCorrW_kill {W : Nat} {kn : List (Nat × BitVec 32)} {v : BvWaveState W}
    (h : ∀ r u, (r, u) ∈ kn → v.sgprs r = u) (dst : Nat) (x : BitVec 32) :
    ∀ r u, (r, u) ∈ knKill kn dst → bvSetIdx v.sgprs dst x r = u := by
  intro r u hm
  obtain ⟨hm, hne⟩ := mem_knKill hm
  rw [bvSetIdx_of_ne _ _ (by simpa using hne)]; exact h r u hm

/-- **Soundness of the constant domain for one instruction.** -/
theorem kStep_corr {W : Nat} (ins : Cdna3Instr) {k : KState} {v : BvWaveState W}
    (h : KCorrW k v) : KCorrW (kStep k ins) (execBvInstr ins v) := by
  have frame : KCorrW
      { kn := k.kn.filter (fun e => !instrWritesSgpr ins e.1),
        sc := if instrWritesScc ins then none else k.sc } (execBvInstr ins v) := by
    refine ⟨fun r u hm => ?_, fun b hb => ?_⟩
    · rw [List.mem_filter] at hm
      obtain ⟨hm, hw⟩ := hm
      rw [execBvInstr_sgprs_frame ins v r (by simpa using hw)]
      exact h.1 r u hm
    · simp only at hb
      split at hb
      · cases hb
      · rename_i hs
        rw [execBvInstr_scc_frame ins v (by simpa using hs)]
        exact h.2 b hb
  cases ins
  case sMovkI32 dst imm =>
    exact ⟨kCorrW_set h.1 dst _, fun b hb => h.2 b hb⟩
  case sMovB32 dst src =>
    simp only [kStep]
    split
    · rename_i x hx
      refine ⟨fun r u hm => ?_, fun b hb => h.2 b hb⟩
      have hsrc := h.1 src x (knGet_mem hx)
      show bvSetIdx v.sgprs dst (v.sgprs src) r = u
      rw [hsrc]
      exact kCorrW_set h.1 dst x r u hm
    · exact ⟨kCorrW_kill h.1 dst _, fun b hb => h.2 b hb⟩
  case sAddImm1U32 dst src =>
    simp only [kStep]
    split
    · rename_i x hx
      have hsrc := h.1 src x (knGet_mem hx)
      refine ⟨fun r u hm => ?_, fun b hb => ?_⟩
      · show bvSetIdx v.sgprs dst (v.sgprs src + 1#32) r = u
        rw [hsrc]
        exact kCorrW_set h.1 dst _ r u hm
      · simp only [Option.some.injEq] at hb
        show decide (2 ^ 32 ≤ (v.sgprs src).toNat + 1) = b
        rw [hsrc]; exact hb
    · exact ⟨kCorrW_kill h.1 dst _, fun b hb => by simp at hb⟩
  case sCmpLtU32 a b =>
    refine ⟨fun r u hm => h.1 r u hm, fun c hc => ?_⟩
    simp only [kStep] at hc
    split at hc
    · rename_i va vb ha hb
      simp only [Option.some.injEq] at hc
      show decide (v.sgprs a < v.sgprs b) = c
      rw [h.1 a va (knGet_mem ha), h.1 b vb (knGet_mem hb)]
      exact hc
    · cases hc
  all_goals exact frame

/-! ## 2. One lock-step step -/

omit [OpLean.Lang.HwFp] in
private theorem applyWaves_ctrl_eq {NW W : Nat} (o : WaveOp W)
    (ho : ∀ v, (o.step v).sgprs = v.sgprs ∧ (o.step v).scc = v.scc) :
    ∀ (l : List (Fin NW)) (st : BvWorkgroupState NW W) (w : Fin NW),
      ((applyWaves o.lift l st).waves w).sgprs = (st.waves w).sgprs ∧
      ((applyWaves o.lift l st).waves w).scc = (st.waves w).scc
  | [], _, _ => ⟨rfl, rfl⟩
  | u :: l, st, w => by
      have ih := applyWaves_ctrl_eq o ho l (applyWaveResult st u (o.step (waveView st u))) w
      show ((applyWaves o.lift l (applyWaveResult st u (o.step (waveView st u)))).waves w).sgprs =
          _ ∧ ((applyWaves o.lift l (applyWaveResult st u (o.step (waveView st u)))).waves w).scc = _
      rw [ih.1, ih.2]
      by_cases hw : w = u
      · subst hw; simp only [applyWaveResult]; exact ho _
      · simp [applyWaveResult, hw]

/-- After one lock-step step of a control-pure instruction, every wave holds the scalar registers
and flag that `execBvInstr` computes from its own state. -/
theorem lockStep_ctrl {NW W : Nat} {ins : Cdna3Instr} (hP : instrCtrlPure ins = true)
    (st : BvWorkgroupState NW W) (w : Fin NW) :
    ((MProg.lockRun [cfgItem (W := W) ins] st).waves w).sgprs =
        (execBvInstr ins (waveView st w)).sgprs ∧
      ((MProg.lockRun [cfgItem (W := W) ins] st).waves w).scc =
        (execBvInstr ins (waveView st w)).scc := by
  unfold cfgItem
  split
  · show (st.waves w).sgprs = _ ∧ (st.waves w).scc = _
    exact ⟨(funext fun r => execBvInstr_sgprs_frame .sBarrier (waveView st w) r rfl).symm,
      (execBvInstr_scc_frame .sBarrier (waveView st w) rfl).symm⟩
  · cases hm : instrTouchesMem ins
    · rw [OpLean.High.MProg.lockRun_instrOp_private ins hm st]
      exact ⟨rfl, rfl⟩
    · have ho := fun v => OpLean.High.execBvInstr_ctrl_frame_of_touchesMem (W := W) hm hP v
      have h1 := applyWaves_ctrl_eq (NW := NW) (instrOp ins) ho (List.finRange NW) st w
      have h2 := ho (waveView st w)
      exact ⟨h1.1.trans h2.1.symm, h1.2.trans h2.2.symm⟩

/-- The constant facts hold in every wave of a workgroup state. -/
def KCorr {NW W : Nat} (k : KState) (st : BvWorkgroupState NW W) : Prop :=
  ∀ w, KCorrW k (waveView st w)

theorem kCorr_lockStep {NW W : Nat} {ins : Cdna3Instr} (hP : instrCtrlPure ins = true)
    {k : KState} {st : BvWorkgroupState NW W} (h : KCorr k st) :
    KCorr (kStep k ins) (MProg.lockRun [cfgItem (W := W) ins] st) := by
  intro w
  obtain ⟨h1, h2⟩ := kStep_corr ins (h w)
  obtain ⟨e1, e2⟩ := lockStep_ctrl hP st w
  refine ⟨fun r u hm => ?_, fun b hb => ?_⟩
  · show ((MProg.lockRun [cfgItem (W := W) ins] st).waves w).sgprs r = u
    rw [e1]; exact h1 r u hm
  · show ((MProg.lockRun [cfgItem (W := W) ins] st).waves w).scc = b
    rw [e2]; exact h2 b hb

/-! ## 3. The checker -/

structure XKState where
  x : XState
  k : KState
  deriving DecidableEq, Repr

def XKState.init : XKState := ⟨XState.init, KState.init⟩

def xkStep (arch : String) (s : XKState) (ins : Cdna3Instr) : XKState :=
  ⟨xStep arch s.x ins, kStep s.k ins⟩

/-- The branch edge of `ins` may be taken under the flag knowledge `k` (after `ins`). -/
def takenPossible (k : KState) : Cdna3Instr → Bool
  | .sCbranchScc1 _ => k.sc != some false
  | .sCbranchScc0 _ => k.sc != some true
  | _ => true

/-- Execution may continue at the next instruction under the flag knowledge `k` (after `ins`). -/
def fallPossible (k : KState) : Cdna3Instr → Bool
  | .sCbranchScc1 _ => k.sc != some true
  | .sCbranchScc0 _ => k.sc != some false
  | _ => true

def xkBlockOk (arch : String) (inv : List (List XKState)) : XKState → List Cdna3Instr → Bool
  | _, [] => true
  | s, ins :: rest =>
      xOk s.x ins &&
      (match ctrlTarget? ins with
       | some t => !takenPossible (xkStep arch s ins).k ins ||
           (inv.getD t []).contains (xkStep arch s ins)
       | none => true) &&
      (!fallPossible (xkStep arch s ins).k ins || xkBlockOk arch inv (xkStep arch s ins) rest)

def xkCheck (prog : Cdna3Program) (inv : List (List XKState)) : Bool :=
  (inv.getD 0 []).contains XKState.init &&
  (List.range prog.blocks.length).all fun b =>
    match prog.blocks[b]? with
    | some blk => (inv.getD b []).all fun s => xkBlockOk prog.arch inv s blk.instrs
    | none => true

def xkFlow (arch : String) : XKState → List Cdna3Instr → List (Nat × XKState)
  | _, [] => []
  | s, ins :: rest =>
      (match ctrlTarget? ins with
       | some t => if takenPossible (xkStep arch s ins).k ins then [(t, xkStep arch s ins)] else []
       | none => []) ++
      (if fallPossible (xkStep arch s ins).k ins then xkFlow arch (xkStep arch s ins) rest else [])

def xkAddAt (inv : List (List XKState)) (p : Nat × XKState) : List (List XKState) :=
  inv.modify p.1 (fun l => if l.contains p.2 then l else l ++ [p.2])

def xkIter (prog : Cdna3Program) (inv : List (List XKState)) : List (List XKState) :=
  prog.blocks.zipIdx.foldl (fun acc p =>
    (acc.getD p.2 []).foldl (fun acc' s => (xkFlow prog.arch s p.1.instrs).foldl xkAddAt acc') acc)
    inv

def xkFix (prog : Cdna3Program) : Nat → List (List XKState) → List (List XKState)
  | 0, inv => inv
  | n + 1, inv => let inv' := xkIter prog inv; if inv' == inv then inv else xkFix prog n inv'

/-- Candidate invariant by fixpoint iteration from the entry state. -/
def xkInv (prog : Cdna3Program) : List (List XKState) :=
  xkFix prog (prog.blocks.length + 2)
    ((List.replicate prog.blocks.length []).modify 0 (fun _ => [XKState.init]))

/-- **The path-sensitive cross-barrier checker.** -/
def crossCheckK (prog : Cdna3Program) : Bool := xkCheck prog (xkInv prog)

/-- `crossCheck`, or else `crossCheckK`. -/
def crossOk (prog : Cdna3Program) : Bool := crossCheck prog || crossCheckK prog

/-! ## 4. Soundness -/

omit [OpLean.Lang.HwFp] in
theorem xkCheck_spec {prog : Cdna3Program} {inv : List (List XKState)}
    (h : xkCheck prog inv = true) :
    XKState.init ∈ inv.getD 0 [] ∧
      ∀ b blk, prog.blocks[b]? = some blk → ∀ s ∈ inv.getD b [],
        xkBlockOk prog.arch inv s blk.instrs = true := by
  unfold xkCheck at h
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, List.contains_iff_mem] at h
  refine ⟨h.1, fun b blk hb s hs => ?_⟩
  have hbn : b < prog.blocks.length := (List.getElem?_eq_some_iff.1 hb).1
  have := h.2 b hbn
  rw [hb] at this
  simp only [List.all_eq_true] at this
  exact this s hs

def XKPosOk (prog : Cdna3Program) (inv : List (List XKState)) (pos : Option CfgPos)
    (s : XKState) : Prop :=
  ∀ b i, pos = some (b, i) → ∀ blk, prog.blocks[b]? = some blk →
    xkBlockOk prog.arch inv s (blk.instrs.drop i) = true

theorem lockWalk_xkTraceOk {NW W : Nat} {prog : Cdna3Program} {inv : List (List XKState)}
    (hc : xkCheck prog inv = true) (hP : prog.ctrlPure = true) (hNW : 0 < NW)
    {pos : Option CfgPos} {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog pos st σ) :
    ∀ s, XKPosOk prog inv pos s → KCorr s.k st → xTraceOk prog.arch s.x σ = true := by
  induction hw with
  | halted => intro _ _ _; rfl
  | fallOff => intro _ _ _; rfl
  | step p ins bc st hins hb _ ih =>
      intro s hx hk
      obtain ⟨pb, pi⟩ := p
      have hIP : instrCtrlPure ins = true := cfgInstrAt_ctrlPure hins hP
      have hk' : KCorr (xkStep prog.arch s ins).k (MProg.lockRun [cfgItem (W := W) ins] st) :=
        kCorr_lockStep hIP hk
      -- the known flag agrees with the walked flag
      have hsc : ∀ c, (xkStep prog.arch s ins).k.sc = some c → c = bc := by
        intro c hc
        have := (hk' ⟨0, hNW⟩).2 c hc
        rw [← hb ⟨0, hNW⟩]
        exact this.symm
      unfold cfgInstrAt at hins
      cases hblk : prog.blocks[pb]? with
      | none => rw [hblk] at hins; simp at hins
      | some blk =>
          rw [hblk] at hins
          simp only at hins
          have hpi : pi < blk.instrs.length := (List.getElem?_eq_some_iff.1 hins).1
          have hget : blk.instrs[pi] = ins := by
            rw [List.getElem?_eq_getElem hpi] at hins; cases hins; rfl
          have hx' := hx pb pi rfl blk hblk
          rw [List.drop_eq_getElem_cons hpi, hget] at hx'
          simp only [xkBlockOk, Bool.and_eq_true] at hx'
          obtain ⟨⟨hok, hbr⟩, hrest⟩ := hx'
          simp only [Bool.or_eq_true, Bool.not_eq_true'] at hrest
          simp only [xTraceOk, hok, Bool.true_and]
          apply ih (xkStep prog.arch s ins) _ hk'
          have toTgt : ∀ t, ctrlTarget? ins = some t →
              takenPossible (xkStep prog.arch s ins).k ins = true →
              XKPosOk prog inv (some (t, 0)) (xkStep prog.arch s ins) := by
            intro t ht htp b' i' hp blk' hblk'
            simp only [Option.some.injEq, Prod.mk.injEq] at hp
            obtain ⟨rfl, rfl⟩ := hp
            rw [ht] at hbr
            simp only [Bool.or_eq_true, Bool.not_eq_true', List.contains_iff_mem] at hbr
            rcases hbr with hbr | hbr
            · rw [htp] at hbr; cases hbr
            · simpa using (xkCheck_spec hc).2 t blk' hblk' _ hbr
          have toNext : fallPossible (xkStep prog.arch s ins).k ins = true →
              XKPosOk prog inv (some (pb, pi + 1)) (xkStep prog.arch s ins) := by
            intro hfp b' i' hp blk' hblk'
            simp only [Option.some.injEq, Prod.mk.injEq] at hp
            obtain ⟨rfl, rfl⟩ := hp
            rw [hblk] at hblk'; cases hblk'
            rcases hrest with hr | hr
            · rw [hfp] at hr; cases hr
            · exact hr
          unfold cfgSucc
          split
          · intro _ _ hp; simp at hp
          · exact toTgt _ rfl rfl
          · split
            · rename_i hbc
              refine toTgt _ rfl ?_
              simp only [takenPossible, bne_iff_ne, ne_eq]
              intro hcon
              have := hsc false hcon
              rw [← this] at hbc; simp at hbc
            · rename_i hbc
              refine toNext ?_
              simp only [fallPossible, bne_iff_ne, ne_eq]
              intro hcon
              have := hsc true hcon
              rw [← this] at hbc; simp at hbc
          · split
            · rename_i hbc
              refine toTgt _ rfl ?_
              simp only [takenPossible, bne_iff_ne, ne_eq]
              intro hcon
              have := hsc true hcon
              rw [← this] at hbc; simp at hbc
            · rename_i hbc
              refine toNext ?_
              simp only [fallPossible, bne_iff_ne, ne_eq]
              intro hcon
              have := hsc false hcon
              rw [← this] at hbc; simp at hbc
          · refine toNext ?_
            unfold fallPossible
            split <;> first | rfl | simp_all

/-- **Soundness of `xkCheck`** for any inductive invariant: on a control-pure program, every
lock-step walk satisfies the cross-barrier condition. -/
theorem xkCheck_sound {NW W : Nat} {prog : Cdna3Program} {inv : List (List XKState)}
    (hc : xkCheck prog inv = true) (hP : prog.ctrlPure = true) (hNW : 0 < NW)
    {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st σ) : crossBarrierOk prog.arch σ = true := by
  apply crossBarrierOk_of_xTraceOk
  apply lockWalk_xkTraceOk hc hP hNW hw XKState.init
  · intro b i hp blk hblk
    simp only [Option.some.injEq, Prod.mk.injEq] at hp
    obtain ⟨rfl, rfl⟩ := hp
    simpa using (xkCheck_spec hc).2 0 blk hblk _ (xkCheck_spec hc).1
  · intro w
    exact ⟨fun r u hm => by simp [XKState.init, KState.init] at hm,
      fun b hb => by simp [XKState.init, KState.init] at hb⟩

theorem crossCheckK_sound {NW W : Nat} {prog : Cdna3Program} (hc : crossCheckK prog = true)
    (hP : prog.ctrlPure = true) (hNW : 0 < NW) {st : BvWorkgroupState NW W}
    {σ : List Cdna3Instr} (hw : LockWalk prog (some (0, 0)) st σ) :
    crossBarrierOk prog.arch σ = true :=
  xkCheck_sound hc hP hNW hw

/-- `crossCheckK` and same-epoch race freedom of the walk give race freedom over flight
intervals. -/
theorem crossCheckK_drfInflight {NW W : Nat} {prog : Cdna3Program} (hc : crossCheckK prog = true)
    (hP : prog.ctrlPure = true) (hNW : 0 < NW) {st₀ : BvWorkgroupState NW W}
    {σ : List Cdna3Instr} (hw : LockWalk prog (some (0, 0)) st₀ σ)
    (hdrf : DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀) :
    DrfInflightAlongLockstep prog.arch σ st₀ :=
  crossBarrierSufficient NW W prog.arch σ st₀ (crossCheckK_sound hc hP hNW hw) hdrf

omit [OpLean.Lang.HwFp] in
theorem crossOk_of_crossCheck {prog : Cdna3Program} (h : crossCheck prog = true) :
    crossOk prog = true := by
  simp [crossOk, h]

/-- `crossOk` and same-epoch race freedom of the walk give race freedom over flight intervals. -/
theorem crossOk_drfInflight {NW W : Nat} {prog : Cdna3Program} (hc : crossOk prog = true)
    (hP : prog.ctrlPure = true) (hNW : 0 < NW) {st₀ : BvWorkgroupState NW W}
    {σ : List Cdna3Instr} (hw : LockWalk prog (some (0, 0)) st₀ σ)
    (hdrf : DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀) :
    DrfInflightAlongLockstep prog.arch σ st₀ := by
  unfold crossOk at hc
  rcases Bool.or_eq_true_iff.1 hc with h | h
  · exact crossCheck_drfInflight h hw hdrf
  · exact crossCheckK_drfInflight h hP hNW hw hdrf

end OpLean.Lang
