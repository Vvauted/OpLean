/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightGeneric
public import OpLean.High.InflightAuto
public import OpLean.High.SchedInflight
public import OpLean.High.VerticalSoundness
public import OpLean.Lang.Gfx11Emit
public import OpLean.Lang.Verified

/-!
# In-Flight Semantics of the Emitted Program `vk.emitted` (`OpLean.High.InflightEmit`)

Closes the remaining gap between the in-flight proofs on `vk.compiledOptimized`
(`elideFallthrough (compileKernel vk.kernel)`) and the program actually encoded and written to the
ELF64 `.co` binary:

  `vk.emitted = gfx11EmitStage vk.compiledOptimized = addUserSgprPrologue (gfx11FixHazards vk.compiledOptimized)`

under the hardware launch state `abiLaunchBvWorkgroupState vk.emitted.userSgprPad` (where RDNA3
Wave32 `UserSGPRInit16Bug` padding places workgroup IDs at `s[2 + userSgprPad …]`).

## Main Theorems

1. **Hazard-wait simulation (`gfx11FixHazards_inflightFtRun`)**: Every complete in-flight
   fallthrough run (`InflightFtRun`) of `gfx11FixHazards p` simulates to a complete `InflightFtRun`
   of `p` between the identical initial and final states (unconditionally, for any `p`). Inserted
   `s_waitcnt_depctr 0x0fff` and `v_nop` instructions execute immediately as `.exec` identity steps
   and stutter under instruction-index projection (`gfx11OrigIdx`).
2. **User-SGPR prologue simulation (`prologue_inflightFtRun`)**: When `noEntryReentryBool p = true`
   and `pro.all isSalMov = true`, every complete `InflightFtRun` of `{ p with blocks := prependEntry pro p.blocks }`
   from `st₀` simulates to a complete `InflightFtRun` of `p` from `proWg pro st₀`. While wave `w`
   stands in the prologue (`(0, idx)` with `idx < pro.length`), its pending memory queue is empty
   and its projected SGPR bank eagerly folds the remaining prologue moves `pro.drop idx`, so each
   prologue move stutters and post-prologue steps map 1-to-1.
3. **Complete emission-stage & `VerifiedKernel` bridge (`gfx11EmitStage_inflightFtRun`,
   `VerifiedKernel.emitted_inflightFtRun`, `VerifiedKernel.emitted_inflightRun`)**: Hypothesis-free
   on any `vk : VerifiedKernel` (using `gfx11EmitCheck_noEntry vk.emitProof` and `proWg_launch`).
4. **End-to-end vertical + in-flight soundness on `vk.emitted`**
   (`inflightFt_emitted_of_walkCert_vk`, `inflightFt_emitted_of_lockTraceCert_vk`,
   `strongIR_wgMatrix_to_elfCo_emitted_inflight_sound`, and the 11 hoisted `128×128` GEMM
   instantiations `*_emitted_inflight_refines_hbm_bv`): unifies `VerticalElfCoCertEmitted vk` and
   `InflightFtRun vk.emitted` on the exact same emitted program and padded hardware launch state.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

private theorem InflightState.ext_fields {NW W : Nat} {a b : InflightState NW W}
    (hwg : a.wg = b.wg) (hpos : a.pos = b.pos) (hpend : a.pend = b.pend) : a = b := by
  cases a; cases b; simp only at hwg hpos hpend; subst hwg hpos hpend; rfl

private theorem applyWaveResult_waveView_id {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    applyWaveResult st w (waveView st w) = st := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext u
  by_cases h : u = w
  · subst h; simp [applyWaveResult, privOfWaveState, waveView]
  · simp [applyWaveResult, h]

-- ===========================================================================
-- 1. Simulation of `gfx11FixHazards` under `InflightFtRun`
-- ===========================================================================

/-- Maps an instruction index in `gfx11FixInstrs s l` back to the corresponding instruction index
in `l`; inserted `s_waitcnt_depctr` / `v_nop` waits map to the index of the instruction they guard. -/
def gfx11OrigIdx : Gfx11HzState → List Cdna3Instr → Nat → Nat
  | _, [], k => k
  | s, ins :: rest, k =>
      let op := ins.gfx11HzOp
      if gfx11StepSafe s op then
        match k with
        | 0 => 0
        | k' + 1 => 1 + gfx11OrigIdx (gfx11StepNext s op) rest k'
      else
        let s1 := gfx11StepNext s (.depctr 0x0fff)
        if gfx11StepSafe s1 op then
          match k with
          | 0 | 1 => 0
          | k' + 2 => 1 + gfx11OrigIdx (gfx11StepNext s1 op) rest k'
        else
          let s2 := gfx11StepNext s1 (.valu 0 0 false)
          match k with
          | 0 | 1 | 2 => 0
          | k' + 3 => 1 + gfx11OrigIdx (gfx11StepNext s2 op) rest k'

theorem gfx11OrigIdx_zero (s : Gfx11HzState) (l : List Cdna3Instr) :
    gfx11OrigIdx s l 0 = 0 := by
  cases l with
  | nil => rfl
  | cons ins rest =>
      simp only [gfx11OrigIdx]
      split
      · rfl
      · split <;> rfl

theorem gfx11FixInstrs_getElem?_none :
    ∀ (s : Gfx11HzState) (l : List Cdna3Instr) (k : Nat),
      (gfx11FixInstrs s l)[k]? = none → l[gfx11OrigIdx s l k]? = none
  | _, [], _, _ => by simp
  | s, ins :: rest, k, h => by
      simp only [gfx11FixInstrs] at h
      simp only [gfx11OrigIdx]
      split at h
      · rename_i hs0
        simp only [hs0, ↓reduceIte]
        cases k with
        | zero => simp at h
        | succ k' =>
            simp only [List.getElem?_cons_succ] at h
            simpa [Nat.add_comm 1] using
              gfx11FixInstrs_getElem?_none (gfx11StepNext s ins.gfx11HzOp) rest k' h
      · rename_i hs0
        simp only [hs0, Bool.false_eq_true, ↓reduceIte]
        split at h
        · rename_i hs1
          simp only [hs1, ↓reduceIte]
          match k with
          | 0 => simp at h
          | 1 => simp at h
          | k' + 2 =>
              simp only [List.getElem?_cons_succ] at h
              simpa [Nat.add_comm 1] using
                gfx11FixInstrs_getElem?_none
                  (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) ins.gfx11HzOp) rest k' h
        · rename_i hs1
          simp only [hs1, Bool.false_eq_true, ↓reduceIte]
          match k with
          | 0 => simp at h
          | 1 => simp at h
          | 2 => simp at h
          | k' + 3 =>
              simp only [List.getElem?_cons_succ] at h
              simpa [Nat.add_comm 1] using
                gfx11FixInstrs_getElem?_none
                  (gfx11StepNext
                    (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false))
                    ins.gfx11HzOp) rest k' h

theorem gfx11FixInstrs_getElem?_some :
    ∀ (s : Gfx11HzState) (l : List Cdna3Instr) (k : Nat) {ins : Cdna3Instr},
      (gfx11FixInstrs s l)[k]? = some ins →
      (ins.isHzNop = true ∧ gfx11OrigIdx s l (k + 1) = gfx11OrigIdx s l k) ∨
        (l[gfx11OrigIdx s l k]? = some ins ∧ gfx11OrigIdx s l (k + 1) = gfx11OrigIdx s l k + 1)
  | _, [], _, _, h => by simp [gfx11FixInstrs] at h
  | s, x :: rest, k, ins, h => by
      simp only [gfx11FixInstrs] at h
      simp only [gfx11OrigIdx]
      split at h
      · rename_i hs0
        simp only [hs0, ↓reduceIte]
        cases k with
        | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at h
            subst h
            exact Or.inr ⟨rfl, by simp [gfx11OrigIdx_zero]⟩
        | succ k' =>
            simp only [List.getElem?_cons_succ] at h
            rcases gfx11FixInstrs_getElem?_some (gfx11StepNext s x.gfx11HzOp) rest k' h with
              ⟨hnop, heq⟩ | ⟨hget, heq⟩
            · refine Or.inl ⟨hnop, ?_⟩
              show 1 + gfx11OrigIdx (gfx11StepNext s x.gfx11HzOp) rest (k' + 1) =
                1 + gfx11OrigIdx (gfx11StepNext s x.gfx11HzOp) rest k'
              rw [heq]
            · refine Or.inr ⟨?_, ?_⟩
              · simpa [Nat.add_comm 1] using hget
              · show 1 + gfx11OrigIdx (gfx11StepNext s x.gfx11HzOp) rest (k' + 1) =
                  (1 + gfx11OrigIdx (gfx11StepNext s x.gfx11HzOp) rest k') + 1
                rw [heq]; omega
      · rename_i hs0
        simp only [hs0, Bool.false_eq_true, ↓reduceIte]
        split at h
        · rename_i hs1
          simp only [hs1, ↓reduceIte]
          match k with
          | 0 =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at h
              subst h
              exact Or.inl ⟨rfl, rfl⟩
          | 1 =>
              simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at h
              subst h
              exact Or.inr ⟨rfl, by simp [gfx11OrigIdx_zero]⟩
          | k' + 2 =>
              simp only [List.getElem?_cons_succ] at h
              rcases gfx11FixInstrs_getElem?_some
                  (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) x.gfx11HzOp) rest k' h with
                ⟨hnop, heq⟩ | ⟨hget, heq⟩
              · refine Or.inl ⟨hnop, ?_⟩
                show 1 + gfx11OrigIdx (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) x.gfx11HzOp) rest (k' + 1) =
                  1 + gfx11OrigIdx (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) x.gfx11HzOp) rest k'
                rw [heq]
              · refine Or.inr ⟨?_, ?_⟩
                · simpa [Nat.add_comm 1] using hget
                · show 1 + gfx11OrigIdx (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) x.gfx11HzOp) rest (k' + 1) =
                    (1 + gfx11OrigIdx (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) x.gfx11HzOp) rest k') + 1
                  rw [heq]; omega
        · rename_i hs1
          simp only [hs1, Bool.false_eq_true, ↓reduceIte]
          match k with
          | 0 =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at h
              subst h
              exact Or.inl ⟨rfl, rfl⟩
          | 1 =>
              simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at h
              subst h
              exact Or.inl ⟨rfl, rfl⟩
          | 2 =>
              simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at h
              subst h
              exact Or.inr ⟨rfl, by simp [gfx11OrigIdx_zero]⟩
          | k' + 3 =>
              simp only [List.getElem?_cons_succ] at h
              rcases gfx11FixInstrs_getElem?_some
                  (gfx11StepNext
                    (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false))
                    x.gfx11HzOp) rest k' h with
                ⟨hnop, heq⟩ | ⟨hget, heq⟩
              · refine Or.inl ⟨hnop, ?_⟩
                show 1 + gfx11OrigIdx
                    (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) x.gfx11HzOp)
                    rest (k' + 1) =
                  1 + gfx11OrigIdx
                    (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) x.gfx11HzOp)
                    rest k'
                rw [heq]
              · refine Or.inr ⟨?_, ?_⟩
                · simpa [Nat.add_comm 1] using hget
                · show 1 + gfx11OrigIdx
                      (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) x.gfx11HzOp)
                      rest (k' + 1) =
                    (1 + gfx11OrigIdx
                      (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) x.gfx11HzOp)
                      rest k') + 1
                  rw [heq]; omega

private def hzOrigIdxAt (bs : List Cdna3Block) (ss : List Gfx11HzState) (b k : Nat) : Nat :=
  match bs[b]?, ss[b]? with
  | some blk, some hz => gfx11OrigIdx hz blk.instrs k
  | _, _ => k

private def hzOrigPos (bs : List Cdna3Block) (ss : List Gfx11HzState) (pos : CfgPos) : CfgPos :=
  (pos.1, hzOrigIdxAt bs ss pos.1 pos.2)

private theorem hzOrigPos_zero (bs : List Cdna3Block) (ss : List Gfx11HzState) (b : Nat) :
    hzOrigPos bs ss (b, 0) = (b, 0) := by
  simp only [hzOrigPos, hzOrigIdxAt]
  cases bs[b]? with
  | none => rfl
  | some blk =>
      cases ss[b]? with
      | none => rfl
      | some hz => exact Prod.ext rfl (gfx11OrigIdx_zero hz blk.instrs)

private theorem gfx11FixBlocks_getElem? :
    ∀ (bs : List Cdna3Block) (ss : List Gfx11HzState) (b : Nat),
      (gfx11FixBlocks bs ss)[b]? =
        match bs[b]?, ss[b]? with
        | some blk, some hz => some { blk with instrs := gfx11FixInstrs hz blk.instrs }
        | some blk, none => some blk
        | none, _ => none
  | [], _, _ => by simp [gfx11FixBlocks]
  | blk :: bs, [], 0 => by simp [gfx11FixBlocks]
  | blk :: bs, [], b + 1 => by
      simpa [gfx11FixBlocks] using gfx11FixBlocks_getElem? bs [] b
  | blk :: bs, hz :: ss, 0 => by simp [gfx11FixBlocks]
  | blk :: bs, hz :: ss, b + 1 => by
      simpa [gfx11FixBlocks] using gfx11FixBlocks_getElem? bs ss b

private theorem gfx11FixBlocks_cfgInstrAt_none {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) {pos : CfgPos}
    (h : cfgInstrAt q pos = none) : cfgInstrAt p (hzOrigPos p.blocks ss pos) = none := by
  obtain ⟨b, k⟩ := pos
  simp only [cfgInstrAt, hq, gfx11FixBlocks_getElem?, hzOrigPos, hzOrigIdxAt] at h ⊢
  cases hb : p.blocks[b]? with
  | none => rfl
  | some blk =>
      rw [hb] at h
      cases hs : ss[b]? with
      | none => rw [hs] at h; exact h
      | some hz =>
          rw [hs] at h
          exact gfx11FixInstrs_getElem?_none hz blk.instrs k h

private theorem gfx11FixBlocks_cfgInstrAt_some {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) {pos : CfgPos} {ins : Cdna3Instr}
    (h : cfgInstrAt q pos = some ins) :
    (ins.isHzNop = true ∧ hzOrigPos p.blocks ss (pos.1, pos.2 + 1) = hzOrigPos p.blocks ss pos) ∨
      (cfgInstrAt p (hzOrigPos p.blocks ss pos) = some ins ∧
        hzOrigPos p.blocks ss (pos.1, pos.2 + 1) =
          ((hzOrigPos p.blocks ss pos).1, (hzOrigPos p.blocks ss pos).2 + 1)) := by
  obtain ⟨b, k⟩ := pos
  simp only [cfgInstrAt, hq, gfx11FixBlocks_getElem?, hzOrigPos, hzOrigIdxAt] at h ⊢
  cases hb : p.blocks[b]? with
  | none => rw [hb] at h; cases h
  | some blk =>
      rw [hb] at h
      cases hs : ss[b]? with
      | none =>
          rw [hs] at h
          exact Or.inr ⟨h, rfl⟩
      | some hz =>
          rw [hs] at h
          rcases gfx11FixInstrs_getElem?_some hz blk.instrs k h with ⟨hnop, heq⟩ | ⟨hget, heq⟩
          · exact Or.inl ⟨hnop, Prod.ext rfl heq⟩
          · exact Or.inr ⟨hget, Prod.ext rfl heq⟩

private theorem gfx11FixBlocks_cfgFtNext {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) (pos : CfgPos) :
    (cfgFtNext q pos).map (hzOrigPos p.blocks ss) = cfgFtNext p (hzOrigPos p.blocks ss pos) := by
  have hid : ∀ i : Nat,
      (gfx11FixBlocks p.blocks ss)[i]?.map (fun blk : Cdna3Block => blk.id) =
        p.blocks[i]?.map (fun blk : Cdna3Block => blk.id) := by
    intro i
    rw [gfx11FixBlocks_getElem?]
    cases p.blocks[i]? with
    | none => rfl
    | some blk => cases ss[i]? <;> rfl
  obtain ⟨b, k⟩ := pos
  simp only [cfgFtNext, hq, hzOrigPos]
  rw [gfx11FixBlocks_getElem?]
  cases hb : p.blocks[b]? with
  | none => rfl
  | some blk =>
      cases ss[b]? <;> simp only [hid (b + 1), Option.map_map] <;>
      cases p.blocks[b + 1]? <;> simp [hzOrigPos_zero]

private theorem hzOrigPos_cfgSucc (bs : List Cdna3Block) (ss : List Gfx11HzState)
    (pos : CfgPos) (ins : Cdna3Instr) (scc : Bool)
    (hnext : hzOrigPos bs ss (pos.1, pos.2 + 1) = ((hzOrigPos bs ss pos).1, (hzOrigPos bs ss pos).2 + 1)) :
    (cfgSucc pos ins scc).map (hzOrigPos bs ss) = cfgSucc (hzOrigPos bs ss pos) ins scc := by
  cases ins <;> simp only [cfgSucc]
  all_goals
    first | (split <;> simp [hzOrigPos_zero, hnext]) | simp [hzOrigPos_zero, hnext]

private def projHz {NW W : Nat} (bs : List Cdna3Block) (ss : List Gfx11HzState)
    (s : InflightState NW W) : InflightState NW W :=
  { s with pos := fun w => (s.pos w).map (hzOrigPos bs ss) }

private theorem projHz_updWave {NW : Nat} (bs : List Cdna3Block) (ss : List Gfx11HzState)
    (f : Fin NW → Option CfgPos) (w : Fin NW) (x : Option CfgPos) :
    (fun u => (updWave f w x u).map (hzOrigPos bs ss)) =
      updWave (fun u => (f u).map (hzOrigPos bs ss)) w (x.map (hzOrigPos bs ss)) := by
  funext u
  by_cases h : u = w
  · subst h; simp [updWave]
  · simp [updWave, h]

private theorem hzNop_cfgSucc {pos : CfgPos} {ins : Cdna3Instr} (h : ins.isHzNop = true)
    (scc : Bool) : cfgSucc pos ins scc = some (pos.1, pos.2 + 1) := by
  cases ins <;> simp [Cdna3Instr.isHzNop] at h <;> rfl

private theorem hzNop_hwQueue {ins : Cdna3Instr} (arch : String) (h : ins.isHzNop = true) :
    hwQueue? arch ins = none := by
  cases ins <;> simp [Cdna3Instr.isHzNop] at h <;> rfl

private theorem gfx11FixBlocks_step_sim {NW W : Nat} {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) (ha : q.arch = p.arch)
    {s s' : InflightState NW W} (h : InflightFtStep q s s') :
    projHz p.blocks ss s' = projHz p.blocks ss s ∨
      InflightFtStep p (projHz p.blocks ss s) (projHz p.blocks ss s') := by
  cases h with
  | exec w pos ins hp hins hqueue hsync =>
      rcases gfx11FixBlocks_cfgInstrAt_some hq hins with ⟨hnop, hstut⟩ | ⟨hins', hnext⟩
      · left
        have hex : execBvInstr ins (waveView s.wg w) = waveView s.wg w :=
          execBvInstr_hzNop hnop _
        have hcs : ∀ b, cfgSucc pos ins b = some (pos.1, pos.2 + 1) :=
          hzNop_cfgSucc hnop
        refine InflightState.ext_fields ?_ ?_ rfl
        · show applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w)) = s.wg
          rw [hex, applyWaveResult_waveView_id]
        · funext u
          by_cases hu : u = w
          · subst hu
            simp [projHz, updWave, hcs, hp, hstut]
          · simp [projHz, updWave, hu]
      · right
        have hp' : (projHz p.blocks ss s).pos w = some (hzOrigPos p.blocks ss pos) := by
          simp [projHz, hp]
        rw [ha] at hqueue
        have hstep := InflightFtStep.exec (projHz p.blocks ss s) w (hzOrigPos p.blocks ss pos)
          ins hp' hins' hqueue hsync
        have heq :
            ({ (projHz p.blocks ss s) with
              wg := applyWaveResult (projHz p.blocks ss s).wg w
                (execBvInstr ins (waveView (projHz p.blocks ss s).wg w))
              pos := updWave (projHz p.blocks ss s).pos w
                (cfgSucc (hzOrigPos p.blocks ss pos) ins
                  (execBvInstr ins (waveView (projHz p.blocks ss s).wg w)).scc) } :
              InflightState NW W) = projHz p.blocks ss
                { s with
                  wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
                  pos := updWave s.pos w (cfgSucc pos ins (execBvInstr ins (waveView s.wg w)).scc) } := by
          refine InflightState.ext_fields rfl ?_ rfl
          simp only [projHz]
          rw [projHz_updWave, hzOrigPos_cfgSucc p.blocks ss pos ins _ hnext]
        rw [← heq]
        exact hstep
  | issue w pos ins mq hp hins hqueue =>
      rcases gfx11FixBlocks_cfgInstrAt_some hq hins with ⟨hnop, _⟩ | ⟨hins', hnext⟩
      · rw [hzNop_hwQueue q.arch hnop] at hqueue; cases hqueue
      · right
        have hp' : (projHz p.blocks ss s).pos w = some (hzOrigPos p.blocks ss pos) := by
          simp [projHz, hp]
        rw [ha] at hqueue
        have hstep := InflightFtStep.issue (projHz p.blocks ss s) w (hzOrigPos p.blocks ss pos)
          ins mq hp' hins' hqueue
        have heq :
            ({ (projHz p.blocks ss s) with
              pos := updWave (projHz p.blocks ss s).pos w
                (cfgSucc (hzOrigPos p.blocks ss pos) ins ((projHz p.blocks ss s).wg.waves w).scc)
              pend := updWave (projHz p.blocks ss s).pend w
                ((projHz p.blocks ss s).pend w ++
                  [{ ins := ins, queue := mq, issueRegs := (projHz p.blocks ss s).wg.waves w }]) } :
              InflightState NW W) = projHz p.blocks ss
                { s with
                  pos := updWave s.pos w (cfgSucc pos ins (s.wg.waves w).scc)
                  pend := updWave s.pend w
                    (s.pend w ++ [{ ins := ins, queue := mq, issueRegs := s.wg.waves w }]) } := by
          refine InflightState.ext_fields rfl ?_ rfl
          simp only [projHz]
          rw [projHz_updWave, hzOrigPos_cfgSucc p.blocks ss pos ins _ hnext]
        rw [← heq]
        exact hstep
  | waitcnt w pos vm lgkm hp hins hvm hlgkm =>
      rcases gfx11FixBlocks_cfgInstrAt_some hq hins with ⟨hnop, _⟩ | ⟨hins', hnext⟩
      · simp [Cdna3Instr.isHzNop] at hnop
      · right
        have hp' : (projHz p.blocks ss s).pos w = some (hzOrigPos p.blocks ss pos) := by
          simp [projHz, hp]
        have hstep := InflightFtStep.waitcnt (projHz p.blocks ss s) w (hzOrigPos p.blocks ss pos)
          vm lgkm hp' hins' hvm hlgkm
        have heq :
            ({ (projHz p.blocks ss s) with
              pos := updWave (projHz p.blocks ss s).pos w
                (some ((hzOrigPos p.blocks ss pos).1, (hzOrigPos p.blocks ss pos).2 + 1)) } :
              InflightState NW W) = projHz p.blocks ss
                { s with pos := updWave s.pos w (some (pos.1, pos.2 + 1)) } := by
          refine InflightState.ext_fields rfl ?_ rfl
          simp only [projHz]
          rw [projHz_updWave]
          simp [hnext]
        rw [← heq]
        exact hstep
  | waitVs w pos k hp hins hvs =>
      rcases gfx11FixBlocks_cfgInstrAt_some hq hins with ⟨hnop, _⟩ | ⟨hins', hnext⟩
      · simp [Cdna3Instr.isHzNop] at hnop
      · right
        have hp' : (projHz p.blocks ss s).pos w = some (hzOrigPos p.blocks ss pos) := by
          simp [projHz, hp]
        have hstep := InflightFtStep.waitVs (projHz p.blocks ss s) w (hzOrigPos p.blocks ss pos)
          k hp' hins' hvs
        have heq :
            ({ (projHz p.blocks ss s) with
              pos := updWave (projHz p.blocks ss s).pos w
                (some ((hzOrigPos p.blocks ss pos).1, (hzOrigPos p.blocks ss pos).2 + 1)) } :
              InflightState NW W) = projHz p.blocks ss
                { s with pos := updWave s.pos w (some (pos.1, pos.2 + 1)) } := by
          refine InflightState.ext_fields rfl ?_ rfl
          simp only [projHz]
          rw [projHz_updWave]
          simp [hnext]
        rw [← heq]
        exact hstep
  | perform w i e hget hpo =>
      right
      exact InflightFtStep.perform (projHz p.blocks ss s) w i e hget hpo
  | retire w i e v hget hres hro =>
      right
      exact InflightFtStep.retire (projHz p.blocks ss s) w i e v hget hres hro
  | fallThrough w pos hp hnone =>
      right
      have hp' : (projHz p.blocks ss s).pos w = some (hzOrigPos p.blocks ss pos) := by
        simp [projHz, hp]
      have hnone' := gfx11FixBlocks_cfgInstrAt_none hq hnone
      have hstep := InflightFtStep.fallThrough (projHz p.blocks ss s) w
        (hzOrigPos p.blocks ss pos) hp' hnone'
      have heq :
          ({ (projHz p.blocks ss s) with
            pos := updWave (projHz p.blocks ss s).pos w
              (cfgFtNext p (hzOrigPos p.blocks ss pos)) } : InflightState NW W) =
            projHz p.blocks ss { s with pos := updWave s.pos w (cfgFtNext q pos) } := by
        refine InflightState.ext_fields rfl ?_ rfl
        simp only [projHz]
        rw [projHz_updWave, gfx11FixBlocks_cfgFtNext hq pos]
      rw [← heq]
      exact hstep
  | barrier ps hps hbar =>
      right
      have hfacts : ∀ w,
          cfgInstrAt p (hzOrigPos p.blocks ss (ps w)) = some .sBarrier ∧
            hzOrigPos p.blocks ss ((ps w).1, (ps w).2 + 1) =
              ((hzOrigPos p.blocks ss (ps w)).1, (hzOrigPos p.blocks ss (ps w)).2 + 1) := by
        intro w
        rcases gfx11FixBlocks_cfgInstrAt_some hq (hbar w) with ⟨hnop, _⟩ | hok
        · simp [Cdna3Instr.isHzNop] at hnop
        · exact hok
      have hps' : ∀ w, (projHz p.blocks ss s).pos w = some (hzOrigPos p.blocks ss (ps w)) := by
        intro w; simp [projHz, hps w]
      have hstep := InflightFtStep.barrier (projHz p.blocks ss s)
        (fun w => hzOrigPos p.blocks ss (ps w)) hps' (fun w => (hfacts w).1)
      have heq :
          ({ (projHz p.blocks ss s) with
            pos := fun w =>
              some ((hzOrigPos p.blocks ss (ps w)).1, (hzOrigPos p.blocks ss (ps w)).2 + 1) } :
            InflightState NW W) =
            projHz p.blocks ss { s with pos := fun w => some ((ps w).1, (ps w).2 + 1) } := by
        refine InflightState.ext_fields rfl ?_ rfl
        funext w
        simp [projHz, (hfacts w).2]
      rw [← heq]
      exact hstep

private theorem gfx11FixBlocks_exec_sim {NW W : Nat} {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) (ha : q.arch = p.arch)
    {s t : InflightState NW W} (h : InflightFtExec q s t) :
    InflightFtExec p (projHz p.blocks ss s) (projHz p.blocks ss t) := by
  induction h with
  | refl _ => exact .refl _
  | step hs _ ih =>
      rcases gfx11FixBlocks_step_sim hq ha hs with hstut | hstep
      · rwa [← hstut]
      · exact .step hstep ih

/-- **Hazard-wait pass simulation.** Every complete in-flight fallthrough run of
`gfx11FixHazards p` is a complete `InflightFtRun` of `p` between the same workgroup states. -/
theorem gfx11FixHazards_inflightFtRun {NW W : Nat} (p : Cdna3Program)
    {st₀ stF : BvWorkgroupState NW W} (h : InflightFtRun (gfx11FixHazards p) st₀ stF) :
    InflightFtRun p st₀ stF := by
  unfold gfx11FixHazards at h
  split at h
  · exact h
  · have hsim := gfx11FixBlocks_exec_sim (p := p)
      (q := { p with blocks := gfx11FixBlocks p.blocks (gfx11HzAnalyze p.blocks) })
      rfl rfl h
    have h0 : projHz p.blocks (gfx11HzAnalyze p.blocks) ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ =
        ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ := by
      refine InflightState.ext_fields rfl ?_ rfl
      funext w; simp [projHz, hzOrigPos_zero]
    have hF : projHz p.blocks (gfx11HzAnalyze p.blocks) ⟨stF, fun _ => none, fun _ => []⟩ =
        ⟨stF, fun _ => none, fun _ => []⟩ := by
      refine InflightState.ext_fields rfl ?_ rfl
      funext w; rfl
    rw [h0, hF] at hsim
    exact hsim

-- ===========================================================================
-- 2. Simulation of `addUserSgprPrologue` under `InflightFtRun`
-- ===========================================================================

private def proRem (pro : List Cdna3Instr) : Option CfgPos → List Cdna3Instr
  | some (0, idx) => pro.drop idx
  | _ => []

private def proPos (n : Nat) : Option CfgPos → Option CfgPos
  | some (0, idx) => some (0, idx - n)
  | other => other

private def projPro {NW W : Nat} (pro : List Cdna3Instr) (s : InflightState NW W) :
    InflightState NW W where
  wg :=
    { s.wg with
      waves := fun w =>
        { s.wg.waves w with
          sgprs := salMovSgprs (proRem pro (s.pos w)) (s.wg.waves w).sgprs } }
  pos := fun w => proPos pro.length (s.pos w)
  pend := s.pend

/-- While wave `w` stands inside the prepended prologue (`(0, idx)` with `idx < pro.length`),
its pending memory queue is empty. -/
private def ProInv {NW W : Nat} (pro : List Cdna3Instr) (s : InflightState NW W) : Prop :=
  ∀ w idx, s.pos w = some (0, idx) → idx < pro.length → s.pend w = []

private theorem proRem_eq_nil {pro : List Cdna3Instr} {pos : Option CfgPos}
    (h : ∀ idx, pos = some (0, idx) → pro.length ≤ idx) :
    proRem pro pos = [] := by
  cases pos with
  | none => rfl
  | some p =>
      obtain ⟨b, idx⟩ := p
      cases b with
      | zero =>
          simp only [proRem]
          exact List.drop_eq_nil_of_le (h idx rfl)
      | succ _ => rfl

private theorem isSalMov_facts {ins : Cdna3Instr} (h : isSalMov ins = true) :
    (∀ arch, hwQueue? arch ins = none) ∧
    isSyncInstr ins = false ∧
    branchTargetId? ins = none ∧
    (∀ pos scc, cfgSucc pos ins scc = some (pos.1, pos.2 + 1)) ∧
    (∀ {W : Nat} (ws : BvWaveState W),
      execBvInstr ins ws = { ws with sgprs := salMovSgprs [ins] ws.sgprs }) ∧
    (∀ rest sg, salMovSgprs (ins :: rest) sg = salMovSgprs rest (salMovSgprs [ins] sg)) := by
  cases ins <;> simp [isSalMov] at h
  all_goals
    exact ⟨fun _ => rfl, rfl, rfl, fun _ _ => rfl, fun _ => rfl, fun _ _ => rfl⟩

private theorem pro_cfgInstrAt_lt {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hne : noEntryReentryBool p = true)
    (hpro : pro.all isSalMov = true) {idx : Nat} (hlt : idx < pro.length) :
    ∃ ins, cfgInstrAt q (0, idx) = some ins ∧ pro[idx]? = some ins ∧ isSalMov ins = true := by
  obtain ⟨_, _, _, hlen, _⟩ := noEntry_facts hne
  cases hp0 : p.blocks with
  | nil => simp [hp0] at hlen
  | cons b0 bs =>
      have hget : pro[idx]? = some (pro[idx]'hlt) := List.getElem?_eq_getElem hlt
      have hsal : isSalMov (pro[idx]'hlt) = true :=
        List.all_eq_true.mp hpro _ (List.getElem_mem hlt)
      refine ⟨pro[idx]'hlt, ?_, hget, hsal⟩
      simp [cfgInstrAt, hq, hp0, prependEntry, List.getElem?_append_left hlt, hget]

private theorem pro_cfgInstrAt_ge {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) {pos : CfgPos}
    (hge : pos.1 = 0 → pro.length ≤ pos.2) :
    cfgInstrAt q pos =
      cfgInstrAt p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) := by
  obtain ⟨b, idx⟩ := pos
  cases b with
  | zero =>
      simp only [↓reduceIte, cfgInstrAt]
      have hle : pro.length ≤ idx := hge rfl
      cases hp0 : p.blocks with
      | nil => simp [hq, hp0, prependEntry]
      | cons b0 bs =>
          simp [hq, hp0, prependEntry, List.getElem?_append_right hle]
  | succ b' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, cfgInstrAt, hq]
      cases p.blocks <;> rfl

private theorem pro_no_branch0 {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {pos : CfgPos} {ins : Cdna3Instr}
    (hins : cfgInstrAt q pos = some ins) : branchTargetId? ins ≠ some 0 := by
  obtain ⟨_, hbr, _, _, _⟩ := noEntry_facts hne
  by_cases hlt : pos.1 = 0 ∧ pos.2 < pro.length
  · obtain ⟨hb0, hidx⟩ := hlt
    have hp0 : pos = (0, pos.2) := Prod.ext hb0 rfl
    rw [hp0] at hins
    obtain ⟨ins', hins', _, hsal⟩ := pro_cfgInstrAt_lt hq hne hpro hidx
    rw [hins'] at hins; cases hins
    rw [(isSalMov_facts hsal).2.2.1]; decide
  · have hge : pos.1 = 0 → pro.length ≤ pos.2 := by intro h0; omega
    rw [pro_cfgInstrAt_ge hq hge] at hins
    set p' : CfgPos := if pos.1 = 0 then (0, pos.2 - pro.length) else pos
    unfold cfgInstrAt at hins
    cases hb : p.blocks[p'.1]? with
    | none => rw [hb] at hins; cases hins
    | some blk =>
        rw [hb] at hins
        exact hbr blk (List.mem_of_getElem? hb) ins (List.mem_of_getElem? hins)

private theorem proPos_some_ge (n : Nat) {pos : CfgPos} (_hge : pos.1 = 0 → n ≤ pos.2) :
    proPos n (some pos) = some (if pos.1 = 0 then (0, pos.2 - n) else pos) := by
  obtain ⟨b, idx⟩ := pos
  cases b <;> rfl

private theorem pro_next_ge (pro : List Cdna3Instr) {pos : CfgPos}
    (hge : pos.1 = 0 → pro.length ≤ pos.2) :
    proRem pro (some (pos.1, pos.2 + 1)) = [] ∧
      proPos pro.length (some (pos.1, pos.2 + 1)) =
        some ((if pos.1 = 0 then (0, pos.2 - pro.length) else pos).1,
              (if pos.1 = 0 then (0, pos.2 - pro.length) else pos).2 + 1) := by
  obtain ⟨b, k⟩ := pos
  cases b with
  | zero =>
      have hle : pro.length ≤ k := hge rfl
      have hsub : k + 1 - pro.length = k - pro.length + 1 := by omega
      refine ⟨?_, by simp [proPos, hsub]⟩
      simp only [proRem]
      exact List.drop_eq_nil_of_le (by omega)
  | succ _ =>
      exact ⟨rfl, rfl⟩

private theorem pro_cfgSucc_ge {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {pos : CfgPos} {ins : Cdna3Instr}
    (hins : cfgInstrAt q pos = some ins) (hge : pos.1 = 0 → pro.length ≤ pos.2) (scc : Bool) :
    proRem pro (cfgSucc pos ins scc) = [] ∧
      proPos pro.length (cfgSucc pos ins scc) =
        cfgSucc (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) ins scc := by
  have hnb0 := pro_no_branch0 hq hpro hne hins
  cases ins with
  | sEndpgm => exact ⟨rfl, rfl⟩
  | sBranch t =>
      have ht : t ≠ 0 := fun h0 => hnb0 (by simp [branchTargetId?, h0])
      obtain ⟨m, rfl⟩ : ∃ m, t = m + 1 := ⟨t - 1, by omega⟩
      exact ⟨rfl, rfl⟩
  | sCbranchScc1 t =>
      have ht : t ≠ 0 := fun h0 => hnb0 (by simp [branchTargetId?, h0])
      obtain ⟨m, rfl⟩ : ∃ m, t = m + 1 := ⟨t - 1, by omega⟩
      cases scc with
      | true => exact ⟨rfl, rfl⟩
      | false => simpa [cfgSucc] using pro_next_ge pro hge
  | sCbranchScc0 t =>
      have ht : t ≠ 0 := fun h0 => hnb0 (by simp [branchTargetId?, h0])
      obtain ⟨m, rfl⟩ : ∃ m, t = m + 1 := ⟨t - 1, by omega⟩
      cases scc with
      | false => exact ⟨rfl, rfl⟩
      | true => simpa [cfgSucc] using pro_next_ge pro hge
  | _ => simpa [cfgSucc] using pro_next_ge pro hge

private theorem pro_cfgFtNext_ge {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hne : noEntryReentryBool p = true)
    (pos : CfgPos) :
    (∀ idx, cfgFtNext q pos = some (0, idx) → False) ∧
    proRem pro (cfgFtNext q pos) = [] ∧
    proPos pro.length (cfgFtNext q pos) =
      cfgFtNext p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) := by
  obtain ⟨_, _, hid, _, _⟩ := noEntry_facts hne
  have hsucc_eq : ∀ i : Nat, q.blocks[i + 1]? = p.blocks[i + 1]? := by
    intro i; rw [hq]; cases p.blocks <;> rfl
  have hft_eq : cfgFtNext q pos =
      cfgFtNext p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) := by
    obtain ⟨b, k⟩ := pos
    cases b with
    | zero =>
        simp only [↓reduceIte, cfgFtNext]
        rw [hsucc_eq 0, hq]
        cases p.blocks <;> rfl
    | succ b' =>
        simp only [Nat.succ_ne_zero, ↓reduceIte, cfgFtNext]
        rw [hsucc_eq (b' + 1), hq]
        cases p.blocks <;> rfl
  have hnot0 : ∀ idx, cfgFtNext q pos = some (0, idx) → False := by
    intro idx h0
    unfold cfgFtNext at h0
    cases hqb : q.blocks[pos.1]? with
    | none => rw [hqb] at h0; cases h0
    | some _ =>
        rw [hqb, hsucc_eq pos.1] at h0
        cases hnb : p.blocks[pos.1 + 1]? with
        | none => rw [hnb] at h0; cases h0
        | some nb =>
            rw [hnb] at h0
            simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h0
            exact hid pos.1 nb hnb h0.1
  refine ⟨hnot0, ?_, ?_⟩
  · apply proRem_eq_nil
    intro idx h0
    exact (hnot0 idx h0).elim
  · rw [hft_eq]
    cases hft : cfgFtNext p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) with
    | none => rfl
    | some qpos =>
        obtain ⟨qb, qk⟩ := qpos
        cases qb with
        | zero =>
            rw [← hft_eq] at hft
            exact (hnot0 qk hft).elim
        | succ _ => rfl

private theorem projPro_wave_eq_of_ge {NW W : Nat} {pro : List Cdna3Instr}
    {s : InflightState NW W} {w : Fin NW}
    (hge : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx) :
    (projPro pro s).wg.waves w = s.wg.waves w := by
  simp only [projPro, proRem_eq_nil hge, salMovSgprs]

private theorem projPro_waveView_eq_of_ge {NW W : Nat} {pro : List Cdna3Instr}
    {s : InflightState NW W} {w : Fin NW}
    (hge : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx) :
    waveView (projPro pro s).wg w = waveView s.wg w := by
  have hw := projPro_wave_eq_of_ge hge
  simp only [waveView, hw]
  rfl

private theorem prologue_step_sim {NW W : Nat} {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (ha : q.arch = p.arch)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true)
    {s s' : InflightState NW W} (hstep : InflightFtStep q s s') (hinv : ProInv pro s) :
    ProInv pro s' ∧
      (projPro pro s' = projPro pro s ∨ InflightFtStep p (projPro pro s) (projPro pro s')) := by
  cases hstep with
  | exec w pos ins hp hins hqueue hsync =>
      by_cases hlt : pos.1 = 0 ∧ pos.2 < pro.length
      · obtain ⟨b, k⟩ := pos
        obtain ⟨hb0, hidx⟩ := hlt
        simp only at hb0 hidx
        subst hb0
        obtain ⟨ins', hins', hget, hsal⟩ := pro_cfgInstrAt_lt hq hne hpro hidx
        rw [hins'] at hins; cases hins
        obtain ⟨_, _, _, hcs, hex, hcomp⟩ := isSalMov_facts hsal
        have hinv' : ProInv pro
            { s with
              wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
              pos := updWave s.pos w (cfgSucc (0, k) ins (execBvInstr ins (waveView s.wg w)).scc) } := by
          intro u idx hu hlt'
          by_cases huw : u = w
          · subst huw
            exact hinv u k hp hidx
          · simp only [updWave, huw, ↓reduceIte] at hu
            exact hinv u idx hu hlt'
        refine ⟨hinv', Or.inl ?_⟩
        refine InflightState.ext_fields ?_ ?_ rfl
        · refine BvWorkgroupState.ext_fields ?_ ?_ ?_ ?_
          · simp [projPro, applyWaveResult, hex]
          · simp [projPro, applyWaveResult, hex]
          · rfl
          · funext u
            by_cases huw : u = w
            · subst huw
              have hdrop : pro.drop k = ins :: pro.drop (k + 1) := by
                have := List.drop_eq_getElem_cons hidx
                have heq_ins : pro[k]'hidx = ins := by
                  rw [List.getElem?_eq_getElem hidx] at hget
                  exact Option.some.inj hget
                rwa [heq_ins] at this
              simp only [projPro, updWave, ↓reduceIte, hcs, hp, proRem, applyWaveResult, hex,
                privOfWaveState, waveView]
              refine BvWavePriv.ext_fields ?_ rfl rfl rfl
              show salMovSgprs (pro.drop (k + 1)) (salMovSgprs [ins] (s.wg.waves u).sgprs) =
                salMovSgprs (pro.drop k) (s.wg.waves u).sgprs
              rw [hdrop, ← hcomp]
            · simp [projPro, updWave, huw, applyWaveResult]
        · funext u
          by_cases huw : u = w
          · subst huw
            have hsub1 : k - pro.length = 0 := by omega
            have hsub2 : k + 1 - pro.length = 0 := by omega
            simp [projPro, updWave, hcs, hp, proPos, hsub1, hsub2]
          · simp [projPro, updWave, huw]
      · have hge : pos.1 = 0 → pro.length ≤ pos.2 := by intro h0; omega
        have hge_w : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
          intro idx h0; rw [hp] at h0; cases h0; exact hge rfl
        have hins_p : cfgInstrAt p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) = some ins := by
          rwa [← pro_cfgInstrAt_ge hq hge]
        let p' : CfgPos := if pos.1 = 0 then (0, pos.2 - pro.length) else pos
        have hp' : (projPro pro s).pos w = some p' := by
          simp only [projPro, hp, proPos_some_ge pro.length hge]; rfl
        have hwv : waveView (projPro pro s).wg w = waveView s.wg w :=
          projPro_waveView_eq_of_ge hge_w
        obtain ⟨hrem_succ, hpos_succ⟩ :=
          pro_cfgSucc_ge hq hpro hne hins hge (execBvInstr ins (waveView s.wg w)).scc
        have hinv' : ProInv pro
            { s with
              wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
              pos := updWave s.pos w (cfgSucc pos ins (execBvInstr ins (waveView s.wg w)).scc) } := by
          intro u idx hu hlt'
          by_cases huw : u = w
          · subst huw
            simp only [updWave, ↓reduceIte] at hu
            have hrem := hrem_succ
            rw [hu] at hrem
            simp only [proRem] at hrem
            have hle := List.length_drop (l := pro) (i := idx)
            rw [hrem] at hle
            simp at hle
            omega
          · simp only [updWave, huw, ↓reduceIte] at hu
            exact hinv u idx hu hlt'
        rw [ha] at hqueue
        refine ⟨hinv', Or.inr ?_⟩
        have hstep_p := InflightFtStep.exec (projPro pro s) w p' ins hp' hins_p hqueue hsync
        have heq :
            ({ (projPro pro s) with
              wg := applyWaveResult (projPro pro s).wg w
                (execBvInstr ins (waveView (projPro pro s).wg w))
              pos := updWave (projPro pro s).pos w
                (cfgSucc p' ins (execBvInstr ins (waveView (projPro pro s).wg w)).scc) } :
              InflightState NW W) =
            projPro pro
              { s with
                wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
                pos := updWave s.pos w (cfgSucc pos ins (execBvInstr ins (waveView s.wg w)).scc) } := by
          rw [hwv]
          refine InflightState.ext_fields ?_ ?_ rfl
          · refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
            funext u
            by_cases huw : u = w
            · subst huw
              simp [projPro, updWave, applyWaveResult, privOfWaveState, hrem_succ, salMovSgprs]
            · simp [projPro, updWave, huw, applyWaveResult]
          · funext u
            by_cases huw : u = w
            · subst huw
              simp [projPro, updWave, hpos_succ, p']
            · simp [projPro, updWave, huw]
        rw [← heq]
        exact hstep_p
  | issue w pos ins mq hp hins hqueue =>
      have hge : pos.1 = 0 → pro.length ≤ pos.2 := by
        intro h0
        by_contra hlt
        have hlt' : pos.2 < pro.length := by omega
        have hp0 : pos = (0, pos.2) := Prod.ext h0 rfl
        rw [hp0] at hins
        obtain ⟨ins', hins', _, hsal⟩ := pro_cfgInstrAt_lt hq hne hpro hlt'
        rw [hins'] at hins; cases hins
        rw [(isSalMov_facts hsal).1 q.arch] at hqueue; cases hqueue
      have hge_w : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
        intro idx h0; rw [hp] at h0; cases h0; exact hge rfl
      have hins_p : cfgInstrAt p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) = some ins := by
        rwa [← pro_cfgInstrAt_ge hq hge]
      let p' : CfgPos := if pos.1 = 0 then (0, pos.2 - pro.length) else pos
      have hp' : (projPro pro s).pos w = some p' := by
        simp only [projPro, hp, proPos_some_ge pro.length hge]; rfl
      have hwave : (projPro pro s).wg.waves w = s.wg.waves w := projPro_wave_eq_of_ge hge_w
      obtain ⟨hrem_succ, hpos_succ⟩ := pro_cfgSucc_ge hq hpro hne hins hge (s.wg.waves w).scc
      have hinv' : ProInv pro
          { s with
            pos := updWave s.pos w (cfgSucc pos ins (s.wg.waves w).scc)
            pend := updWave s.pend w
              (s.pend w ++ [{ ins := ins, queue := mq, issueRegs := s.wg.waves w }]) } := by
        intro u idx hu hlt'
        by_cases huw : u = w
        · subst huw
          simp only [updWave, ↓reduceIte] at hu
          have hrem := hrem_succ
          rw [hu] at hrem
          simp only [proRem] at hrem
          have hle := List.length_drop (l := pro) (i := idx)
          rw [hrem] at hle; simp at hle; omega
        · simp only [updWave, huw, ↓reduceIte] at hu ⊢
          exact hinv u idx hu hlt'
      rw [ha] at hqueue
      refine ⟨hinv', Or.inr ?_⟩
      have hstep_p := InflightFtStep.issue (projPro pro s) w p' ins mq hp' hins_p hqueue
      have heq :
          ({ (projPro pro s) with
            pos := updWave (projPro pro s).pos w
              (cfgSucc p' ins ((projPro pro s).wg.waves w).scc)
            pend := updWave (projPro pro s).pend w
              ((projPro pro s).pend w ++
                [{ ins := ins, queue := mq, issueRegs := (projPro pro s).wg.waves w }]) } :
            InflightState NW W) =
          projPro pro
            { s with
              pos := updWave s.pos w (cfgSucc pos ins (s.wg.waves w).scc)
              pend := updWave s.pend w
                (s.pend w ++ [{ ins := ins, queue := mq, issueRegs := s.wg.waves w }]) } := by
        rw [hwave]
        refine InflightState.ext_fields ?_ ?_ rfl
        · refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
          funext u
          by_cases huw : u = w
          · subst huw
            have hrem_cur : proRem pro (s.pos u) = [] := proRem_eq_nil hge_w
            simp [projPro, updWave, hrem_cur, hrem_succ]
          · simp [projPro, updWave, huw]
        · funext u
          by_cases huw : u = w
          · subst huw; simp [projPro, updWave, hpos_succ, p']
          · simp [projPro, updWave, huw]
      rw [← heq]
      exact hstep_p
  | waitcnt w pos vm lgkm hp hins hvm hlgkm =>
      have hge : pos.1 = 0 → pro.length ≤ pos.2 := by
        intro h0
        by_contra hlt
        have hlt' : pos.2 < pro.length := by omega
        have hp0 : pos = (0, pos.2) := Prod.ext h0 rfl
        rw [hp0] at hins
        obtain ⟨ins', hins', _, hsal⟩ := pro_cfgInstrAt_lt hq hne hpro hlt'
        rw [hins'] at hins; cases hins
        simp [isSalMov] at hsal
      have hge_w : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
        intro idx h0; rw [hp] at h0; cases h0; exact hge rfl
      have hins_p : cfgInstrAt p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) =
          some (.sWaitcnt vm lgkm) := by
        rwa [← pro_cfgInstrAt_ge hq hge]
      let p' : CfgPos := if pos.1 = 0 then (0, pos.2 - pro.length) else pos
      have hp' : (projPro pro s).pos w = some p' := by
        simp only [projPro, hp, proPos_some_ge pro.length hge]; rfl
      have hge_next : ∀ idx, (some (pos.1, pos.2 + 1) : Option CfgPos) = some (0, idx) →
          pro.length ≤ idx := by
        intro idx h0; simp only [Option.some.injEq, Prod.mk.injEq] at h0
        have := hge h0.1; omega
      have hinv' : ProInv pro { s with pos := updWave s.pos w (some (pos.1, pos.2 + 1)) } := by
        intro u idx hu hlt'
        by_cases huw : u = w
        · subst huw
          simp only [updWave, ↓reduceIte] at hu
          have := hge_next idx hu; omega
        · simp only [updWave, huw, ↓reduceIte] at hu
          exact hinv u idx hu hlt'
      refine ⟨hinv', Or.inr ?_⟩
      have hstep_p := InflightFtStep.waitcnt (projPro pro s) w p' vm lgkm hp' hins_p hvm hlgkm
      have heq :
          ({ (projPro pro s) with pos := updWave (projPro pro s).pos w (some (p'.1, p'.2 + 1)) } :
            InflightState NW W) =
          projPro pro { s with pos := updWave s.pos w (some (pos.1, pos.2 + 1)) } := by
        refine InflightState.ext_fields ?_ ?_ rfl
        · refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
          funext u
          by_cases huw : u = w
          · subst huw
            simp [projPro, updWave, proRem_eq_nil hge_w, proRem_eq_nil hge_next]
          · simp [projPro, updWave, huw]
        · funext u
          by_cases huw : u = w
          · subst huw
            simpa [projPro, updWave, p'] using (pro_next_ge pro hge).2.symm
          · simp [projPro, updWave, huw]
      rw [← heq]
      exact hstep_p
  | waitVs w pos k hp hins hvs =>
      have hge : pos.1 = 0 → pro.length ≤ pos.2 := by
        intro h0
        by_contra hlt
        have hlt' : pos.2 < pro.length := by omega
        have hp0 : pos = (0, pos.2) := Prod.ext h0 rfl
        rw [hp0] at hins
        obtain ⟨ins', hins', _, hsal⟩ := pro_cfgInstrAt_lt hq hne hpro hlt'
        rw [hins'] at hins; cases hins
        simp [isSalMov] at hsal
      have hge_w : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
        intro idx h0; rw [hp] at h0; cases h0; exact hge rfl
      have hins_p : cfgInstrAt p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) =
          some (.sWaitcntVscnt k) := by
        rwa [← pro_cfgInstrAt_ge hq hge]
      let p' : CfgPos := if pos.1 = 0 then (0, pos.2 - pro.length) else pos
      have hp' : (projPro pro s).pos w = some p' := by
        simp only [projPro, hp, proPos_some_ge pro.length hge]; rfl
      have hge_next : ∀ idx, (some (pos.1, pos.2 + 1) : Option CfgPos) = some (0, idx) →
          pro.length ≤ idx := by
        intro idx h0; simp only [Option.some.injEq, Prod.mk.injEq] at h0
        have := hge h0.1; omega
      have hinv' : ProInv pro { s with pos := updWave s.pos w (some (pos.1, pos.2 + 1)) } := by
        intro u idx hu hlt'
        by_cases huw : u = w
        · subst huw
          simp only [updWave, ↓reduceIte] at hu
          have := hge_next idx hu; omega
        · simp only [updWave, huw, ↓reduceIte] at hu
          exact hinv u idx hu hlt'
      refine ⟨hinv', Or.inr ?_⟩
      have hstep_p := InflightFtStep.waitVs (projPro pro s) w p' k hp' hins_p hvs
      have heq :
          ({ (projPro pro s) with pos := updWave (projPro pro s).pos w (some (p'.1, p'.2 + 1)) } :
            InflightState NW W) =
          projPro pro { s with pos := updWave s.pos w (some (pos.1, pos.2 + 1)) } := by
        refine InflightState.ext_fields ?_ ?_ rfl
        · refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
          funext u
          by_cases huw : u = w
          · subst huw
            simp [projPro, updWave, proRem_eq_nil hge_w, proRem_eq_nil hge_next]
          · simp [projPro, updWave, huw]
        · funext u
          by_cases huw : u = w
          · subst huw
            simpa [projPro, updWave, p'] using (pro_next_ge pro hge).2.symm
          · simp [projPro, updWave, huw]
      rw [← heq]
      exact hstep_p
  | perform w i e hget hpo =>
      have hge_w : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
        intro idx h0
        by_contra hlt
        have hp0 := hinv w idx h0 (by omega)
        rw [hp0] at hget; simp at hget
      have hwave : (projPro pro s).wg.waves w = s.wg.waves w := projPro_wave_eq_of_ge hge_w
      have hperf_eq : e.perform (projPro pro s).wg ((projPro pro s).wg.waves w) =
          e.perform s.wg (s.wg.waves w) := by
        simp only [InflightOp.perform, hwave, wgViewWith]
        rfl
      have hpo' : PerformOk ((projPro pro s).pend w) ((projPro pro s).wg.waves w) i e := by
        show PerformOk (s.pend w) ((projPro pro s).wg.waves w) i e
        rwa [hwave]
      have hinv' : ProInv pro
          { s with
            wg := { s.wg with
              hbm := (e.perform s.wg (s.wg.waves w)).hbm
              lds := (e.perform s.wg (s.wg.waves w)).lds }
            pend := updWave s.pend w
              ((s.pend w).set i { e with result := some (e.perform s.wg (s.wg.waves w)) }) } := by
        intro u idx hu hlt'
        by_cases huw : u = w
        · subst huw
          have := hge_w idx hu; omega
        · simp [updWave, huw, hinv u idx hu hlt']
      refine ⟨hinv', Or.inr ?_⟩
      have hstep_p := InflightFtStep.perform (prog := p) (projPro pro s) w i e hget hpo'
      have heq :
          ({ (projPro pro s) with
            wg := { (projPro pro s).wg with
              hbm := (e.perform (projPro pro s).wg ((projPro pro s).wg.waves w)).hbm
              lds := (e.perform (projPro pro s).wg ((projPro pro s).wg.waves w)).lds }
            pend := updWave (projPro pro s).pend w
              (((projPro pro s).pend w).set i
                { e with result := some (e.perform (projPro pro s).wg ((projPro pro s).wg.waves w)) }) } :
            InflightState NW W) =
          projPro pro
            { s with
              wg := { s.wg with
                hbm := (e.perform s.wg (s.wg.waves w)).hbm
                lds := (e.perform s.wg (s.wg.waves w)).lds }
              pend := updWave s.pend w
                ((s.pend w).set i { e with result := some (e.perform s.wg (s.wg.waves w)) }) } := by
        rw [hperf_eq]
        exact InflightState.ext_fields rfl rfl rfl
      rw [← heq]
      exact hstep_p
  | retire w i e v hget hres hro =>
      have hge_w : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
        intro idx h0
        by_contra hlt
        have hp0 := hinv w idx h0 (by omega)
        rw [hp0] at hget; simp at hget
      have hwave : (projPro pro s).wg.waves w = s.wg.waves w := projPro_wave_eq_of_ge hge_w
      have hinv' : ProInv pro
          { s with
            wg := { s.wg with waves := updWave s.wg.waves w (retireRegs e.ins (s.wg.waves w) v) }
            pend := updWave s.pend w ((s.pend w).eraseIdx i) } := by
        intro u idx hu hlt'
        by_cases huw : u = w
        · subst huw; have := hge_w idx hu; omega
        · simp [updWave, huw, hinv u idx hu hlt']
      refine ⟨hinv', Or.inr ?_⟩
      have hstep_p := InflightFtStep.retire (prog := p) (projPro pro s) w i e v hget hres hro
      have heq :
          ({ (projPro pro s) with
            wg := { (projPro pro s).wg with
              waves := updWave (projPro pro s).wg.waves w
                (retireRegs e.ins ((projPro pro s).wg.waves w) v) }
            pend := updWave (projPro pro s).pend w (((projPro pro s).pend w).eraseIdx i) } :
            InflightState NW W) =
          projPro pro
            { s with
              wg := { s.wg with waves := updWave s.wg.waves w (retireRegs e.ins (s.wg.waves w) v) }
              pend := updWave s.pend w ((s.pend w).eraseIdx i) } := by
        rw [hwave]
        refine InflightState.ext_fields ?_ rfl rfl
        refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
        funext u
        by_cases huw : u = w
        · subst huw
          simp [projPro, updWave, proRem_eq_nil hge_w, salMovSgprs]
        · simp [projPro, updWave, huw]
      rw [← heq]
      exact hstep_p
  | fallThrough w pos hp hnone =>
      have hge : pos.1 = 0 → pro.length ≤ pos.2 := by
        intro h0
        by_contra hlt
        have hlt' : pos.2 < pro.length := by omega
        have hp0 : pos = (0, pos.2) := Prod.ext h0 rfl
        rw [hp0] at hnone
        obtain ⟨ins', hins', _, _⟩ := pro_cfgInstrAt_lt hq hne hpro hlt'
        rw [hins'] at hnone; cases hnone
      have hge_w : ∀ idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
        intro idx h0; rw [hp] at h0; cases h0; exact hge rfl
      have hnone_p : cfgInstrAt p (if pos.1 = 0 then (0, pos.2 - pro.length) else pos) = none := by
        rwa [← pro_cfgInstrAt_ge hq hge]
      let p' : CfgPos := if pos.1 = 0 then (0, pos.2 - pro.length) else pos
      have hp' : (projPro pro s).pos w = some p' := by
        simp only [projPro, hp, proPos_some_ge pro.length hge]; rfl
      obtain ⟨hft_not0, hft_rem, hft_pos⟩ := pro_cfgFtNext_ge (p := p) hq hne pos
      have hinv' : ProInv pro { s with pos := updWave s.pos w (cfgFtNext q pos) } := by
        intro u idx hu hlt'
        by_cases huw : u = w
        · subst huw
          simp only [updWave, ↓reduceIte] at hu
          exact (hft_not0 idx hu).elim
        · simp only [updWave, huw, ↓reduceIte] at hu
          exact hinv u idx hu hlt'
      refine ⟨hinv', Or.inr ?_⟩
      have hstep_p := InflightFtStep.fallThrough (projPro pro s) w p' hp' hnone_p
      have heq :
          ({ (projPro pro s) with pos := updWave (projPro pro s).pos w (cfgFtNext p p') } :
            InflightState NW W) =
          projPro pro { s with pos := updWave s.pos w (cfgFtNext q pos) } := by
        refine InflightState.ext_fields ?_ ?_ rfl
        · refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
          funext u
          by_cases huw : u = w
          · subst huw
            simp [projPro, updWave, proRem_eq_nil hge_w, hft_rem]
          · simp [projPro, updWave, huw]
        · funext u
          by_cases huw : u = w
          · subst huw; simp [projPro, updWave, hft_pos, p']
          · simp [projPro, updWave, huw]
      rw [← heq]
      exact hstep_p
  | barrier ps hps hbar =>
      have hge : ∀ w, (ps w).1 = 0 → pro.length ≤ (ps w).2 := by
        intro w h0
        by_contra hlt
        have hlt' : (ps w).2 < pro.length := by omega
        have hp0 : ps w = (0, (ps w).2) := Prod.ext h0 rfl
        have hbw := hbar w
        rw [hp0] at hbw
        obtain ⟨ins', hins', _, hsal⟩ := pro_cfgInstrAt_lt hq hne hpro hlt'
        rw [hins'] at hbw; cases hbw
        simp [isSalMov] at hsal
      let ps' : Fin NW → CfgPos := fun w =>
        if (ps w).1 = 0 then (0, (ps w).2 - pro.length) else ps w
      have hps' : ∀ w, (projPro pro s).pos w = some (ps' w) := by
        intro w
        simp only [projPro, hps w, proPos_some_ge pro.length (hge w)]; rfl
      have hbar' : ∀ w, cfgInstrAt p (ps' w) = some .sBarrier := by
        intro w
        have := hbar w
        rwa [pro_cfgInstrAt_ge hq (hge w)] at this
      have hge_w : ∀ w idx, s.pos w = some (0, idx) → pro.length ≤ idx := by
        intro w idx h0
        rw [hps w] at h0
        simp only [Option.some.injEq] at h0
        have h1 : (ps w).1 = 0 := by rw [h0]
        have h2 : (ps w).2 = idx := by rw [h0]
        rw [← h2]; exact hge w h1
      have hge_next : ∀ w idx,
          (some ((ps w).1, (ps w).2 + 1) : Option CfgPos) = some (0, idx) → pro.length ≤ idx := by
        intro w idx h0; simp only [Option.some.injEq, Prod.mk.injEq] at h0
        have := hge w h0.1; omega
      have hinv' : ProInv pro { s with pos := fun w => some ((ps w).1, (ps w).2 + 1) } := by
        intro w idx hu hlt'
        have := hge_next w idx hu; omega
      refine ⟨hinv', Or.inr ?_⟩
      have hstep_p := InflightFtStep.barrier (projPro pro s) ps' hps' hbar'
      have heq :
          ({ (projPro pro s) with pos := fun w => some ((ps' w).1, (ps' w).2 + 1) } :
            InflightState NW W) =
          projPro pro { s with pos := fun w => some ((ps w).1, (ps w).2 + 1) } := by
        refine InflightState.ext_fields ?_ ?_ rfl
        · refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
          funext w
          simp [projPro, proRem_eq_nil (hge_w w), proRem_eq_nil (hge_next w)]
        · funext w
          simpa [projPro, ps'] using (pro_next_ge pro (hge w)).2.symm
      rw [← heq]
      exact hstep_p

private theorem prologue_exec_sim {NW W : Nat} {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (ha : q.arch = p.arch)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true)
    {s t : InflightState NW W} (h : InflightFtExec q s t) (hinv : ProInv pro s) :
    InflightFtExec p (projPro pro s) (projPro pro t) := by
  induction h with
  | refl _ => exact .refl _
  | step hs _ ih =>
      obtain ⟨hinv', hsim⟩ := prologue_step_sim hq ha hpro hne hs hinv
      rcases hsim with hstut | hstep
      · rw [← hstut]; exact ih hinv'
      · exact .step hstep (ih hinv')

/-- **User-SGPR prologue simulation.** Prepending a scalar-move prologue `pro` to an entry block
that is never re-entered (`noEntryReentryBool p = true`) simulates every complete `InflightFtRun`
from `st₀` to a complete `InflightFtRun` of `p` from `proWg pro st₀`. -/
theorem prologue_inflightFtRun {NW W : Nat} {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (ha : q.arch = p.arch)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true)
    {st₀ stF : BvWorkgroupState NW W} (h : InflightFtRun q st₀ stF) :
    InflightFtRun p (proWg pro st₀) stF := by
  have hinv0 : ProInv pro (⟨st₀, fun _ => some (0, 0), fun _ => []⟩ : InflightState NW W) :=
    fun _ _ _ _ => rfl
  have hsim := prologue_exec_sim hq ha hpro hne h hinv0
  have h0 : projPro pro ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ =
      ⟨proWg pro st₀, fun _ => some (0, 0), fun _ => []⟩ := by
    refine InflightState.ext_fields ?_ ?_ rfl
    · refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
      funext w
      simp [projPro, proRem, proWg, proWgOn, List.mem_finRange]
    · funext w; simp [projPro, proPos]
  have hF : projPro pro ⟨stF, fun _ => none, fun _ => []⟩ =
      ⟨stF, fun _ => none, fun _ => []⟩ := by
    refine InflightState.ext_fields ?_ rfl rfl
    refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
    funext w; rfl
  rw [h0, hF] at hsim
  exact hsim

-- ===========================================================================
-- 3. Complete `gfx11EmitStage` & `VerifiedKernel.emitted` Bridge
-- ===========================================================================

/-- **Emission-stage in-flight simulation.** Every complete in-flight fallthrough run of
`gfx11EmitStage p` from the hardware launch state (`abiLaunchBvWorkgroupState`) simulates to a
complete `InflightFtRun` of `p` from `abiInitBvWorkgroupState`. -/
theorem gfx11EmitStage_inflightFtRun {NW W : Nat} (p : Cdna3Program) (h0 : p.userSgprPad = 0)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {stF : BvWorkgroupState NW W}
    (h : InflightFtRun (gfx11EmitStage p)
      (abiLaunchBvWorkgroupState (gfx11EmitStage p).userSgprPad NW W p.abi hbm kernarg wgX wgY wgZ)
      stF) :
    InflightFtRun p (abiInitBvWorkgroupState NW W p.abi hbm kernarg wgX wgY wgZ) stF := by
  obtain ⟨bs', hfix, _⟩ := gfx11FixHazards_spec p
  have ha : (gfx11FixHazards p).arch = p.arch := by rw [hfix]
  have hw : (gfx11FixHazards p).wavefrontSize = p.wavefrontSize := by rw [hfix]
  have hb : (gfx11FixHazards p).abi = p.abi := by rw [hfix]
  rw [gfx11EmitStage_userSgprPad p h0] at h
  have hpadEq : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
    simp only [gfx11UserSgprPad, ha, hw, hb]
  by_cases hz : gfx11UserSgprPad p = 0
  · rw [hz, abiLaunchBvWorkgroupState_zero] at h
    have he : gfx11EmitStage p = gfx11FixHazards p := by
      unfold gfx11EmitStage; exact addUserSgprPrologue_eq_self (by rw [hpadEq, hz])
    rw [he] at h
    exact gfx11FixHazards_inflightFtRun p h
  · have he : gfx11EmitStage p =
        { (gfx11FixHazards p) with
          userSgprPad := gfx11UserSgprPad p
          blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi)
            (gfx11FixHazards p).blocks } := by
      unfold gfx11EmitStage
      rw [addUserSgprPrologue_eq (by rw [hpadEq]; exact hz)]
      simp only [hpadEq, hb]
    rw [he] at h
    have h1 := prologue_inflightFtRun (p := gfx11FixHazards p)
      (q := { (gfx11FixHazards p) with
        userSgprPad := gfx11UserSgprPad p
        blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi)
          (gfx11FixHazards p).blocks })
      rfl rfl (userSgprPrologue_salMov _ _) (hne hz) h
    rw [proWg_launch _ (gfx11UserSgprPad_ge hz)] at h1
    exact gfx11FixHazards_inflightFtRun p h1

/-- **`VerifiedKernel.emitted` → `vk.compiledOptimized` in-flight simulation.** Every complete
in-flight fallthrough run of the emitted binary `vk.emitted` from the padded hardware launch state
(`abiLaunchBvWorkgroupState vk.emitted.userSgprPad`) is a complete `InflightFtRun` of
`vk.compiledOptimized` from `abiInitBvWorkgroupState`. No side hypotheses: `vk.emitProof`
discharges entry non-re-entry. -/
theorem VerifiedKernel.emitted_inflightFtRun {NW W : Nat} (vk : VerifiedKernel)
    {hbm : BitVec 64 → BitVec 32} {kernarg : Nat → BitVec 32}
    {wgX wgY wgZ : BitVec 32} {stF : BvWorkgroupState NW W}
    (h : InflightFtRun vk.emitted
      (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)
      stF) :
    InflightFtRun vk.compiledOptimized
      (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF :=
  gfx11EmitStage_inflightFtRun vk.compiledOptimized rfl (gfx11EmitCheck_noEntry vk.emitProof)
    hbm kernarg wgX wgY wgZ h

/-- **`VerifiedKernel.emitted` → `vk.compiled` in-flight simulation.** Composes
`VerifiedKernel.emitted_inflightFtRun` with fallthrough elision (`inflightFtRun_compileKernel`). -/
theorem VerifiedKernel.emitted_inflightRun {NW W : Nat} (vk : VerifiedKernel)
    {hbm : BitVec 64 → BitVec 32} {kernarg : Nat → BitVec 32}
    {wgX wgY wgZ : BitVec 32} {stF : BvWorkgroupState NW W}
    (h : InflightFtRun vk.emitted
      (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)
      stF) :
    InflightRun vk.compiled
      (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF :=
  inflightFtRun_compileKernel vk.kernel (vk.emitted_inflightFtRun h)

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

-- ===========================================================================
-- 4. Generic In-Flight Theorems on `vk.emitted`
-- ===========================================================================

/-- **Walk-certificate in-flight theorem for the emitted binary `vk.emitted`** (any wave size `W`). -/
theorem inflightFt_emitted_of_walkCert_vk {NW W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW W → Prop}
    (hC : WalkCert vk.compiled
      (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) P) :
    ∀ stF,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF → P stF :=
  fun stF hRun =>
    inflightFt_of_walkCert_vk vk hI (ctrlUniform_abiInit _ _ _ _ _ _ _ _) hC stF
      (vk.emitted_inflightFtRun hRun)

/-- **Lock-step trace-certificate in-flight theorem for the emitted binary `vk.emitted`.** -/
theorem inflightFt_emitted_of_lockTraceCert_vk {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hL : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) P) :
    ∀ stF,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF → P stF :=
  fun stF hRun =>
    inflightFt_of_lockTraceCert_vk vk hI (ctrlUniform_abiInit _ _ _ _ _ _ _ _) hL stF
      (vk.emitted_inflightFtRun hRun)

/-- **`HKernel.inflightCheck` → `vk.emitted` in-flight theorem.** -/
theorem lowerHKernel_emitted_inflightFt_of_check {hk : HKernel} {NW : Nat}
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk)
    (hI : hk.inflightCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  intro stF hRun
  have hRun' := vk.emitted_inflightRun hRun
  unfold VerifiedKernel.compiled at hRun'
  rw [hVk] at hRun'
  exact lowerHKernel_inflight_of_check hI (cfgSafe_of_verified vk hVk) ptrs u32s wgX wgY hBounds
    kernarg hka hbmInit wgZ hExecWP stF hRun'

/-- **Unified End-to-End Vertical + In-Flight Soundness on the Emitted Binary (`vk.emitted`).**
Unifies `VerticalElfCoCertEmitted vk noteBytes` (ELF64 `.co` bytes, verified `.text` decoding,
`.rodata` `.kd` descriptor unpacking, `USER_SGPR_COUNT = 2 + userSgprPad`, `UserSGPRInit16Bug`,
`Gfx11ExecHazardSafe vk.emitted`) with free-running asynchronous in-flight execution
(`InflightFtRun vk.emitted` from the padded hardware launch state
`abiLaunchBvWorkgroupState vk.emitted.userSgprPad`) on the exact same program `vk.emitted`. -/
theorem strongIR_wgMatrix_to_elfCo_emitted_inflight_sound {NW : Nat} (hk : HKernel)
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hI : hk.inflightCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    (∃ (cert : VerticalElfCoCertEmitted vk noteBytes) (stF : BvWorkgroupState NW 32),
      BvWgFallthroughExec vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgMatrixState NW,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (stF.waves w).vgprs l r = hstF.vregs w l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.cert.desc.rsrc2 = 2 + vk.emitted.userSgprPad) ∧
    (∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF) :=
  ⟨strongIR_wgMatrix_to_elfCo_emitted_sound hk vk noteBytes hVk hwf ptrs u32s kernarg hka
      hbmInit wgX wgY wgZ hExecWP,
   lowerHKernel_emitted_inflightFt_of_check vk hVk hI ptrs u32s wgX wgY hBounds kernarg hka
      hbmInit wgZ hExecWP⟩

-- ===========================================================================
-- 5. Emitted-Binary In-Flight Theorems for the 11 Hoisted GEMM Kernels
-- ===========================================================================

theorem gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun gemm128Ablation2x4Hoisted1DeepVerified.emitted
        (abiLaunchBvWorkgroupState gemm128Ablation2x4Hoisted1DeepVerified.emitted.userSgprPad 8 32
          gemm128Ablation2x4Hoisted1DeepVerified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    gemm128Ablation2x4Hoisted1Deep_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (gemm128Ablation2x4Hoisted1DeepVerified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128FastRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128FastRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128FastRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128FastRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128FastRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128ReluRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128ReluRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128ReluRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128ReluRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128ReluRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128ScaleRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128ScaleRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128ScaleRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Mul
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128ScaleRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128ScaleRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128BiasAddRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128BiasAddRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128BiasAddRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128BiasAddRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128BiasAddRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128ScaleReluRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128ScaleReluRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128AffineRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128AffineRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128AffineRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128AffineRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128AffineRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128AffineReluRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128AffineReluRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128AffineReluRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128AffineReluRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128AffineReluRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128Exp2Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128Exp2Rdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128Exp2Rdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128Exp2Rdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128Exp2Rdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128SquareRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128SquareRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128SquareRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Mul
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128SquareRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128SquareRdna3Verified.emitted_inflightFtRun hRun)

theorem multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128ClampLowRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128ClampLowRdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128ClampLowRdna3Verified.compiled.abi hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3) 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    multiWaveWmmaGemm128ClampLowRdna3_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (multiWaveWmmaGemm128ClampLowRdna3Verified.emitted_inflightFtRun hRun)

/-- **Rescheduled 1-deep `128×128` GEMM on the emitted program.** -/
theorem gemm128Ablation1Deep_sched_emitted_inflight_refines_hbm_bv {cand : HKernel}
    (hEq : Sched.schedEquivK 8 gemm128Ablation2x4Hoisted1DeepHK cand = true)
    (hI : cand.inflightCheck 8 = true)
    (hSafe : CfgSafe (compileKernel (lowerHKernel cand)).toSbCfg)
    (hEmit : gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel cand))) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches cand ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (gfx11EmitStage (elideFallthrough (compileKernel (lowerHKernel cand))))
        (abiLaunchBvWorkgroupState
          (gfx11EmitStage (elideFallthrough (compileKernel (lowerHKernel cand)))).userSgprPad
          8 32 (buildAbiConfig cand) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    gemm128Ablation1Deep_sched_inflight_refines_hbm_bv hEq hI hSafe ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (gfx11EmitStage_inflightFtRun (elideFallthrough (compileKernel (lowerHKernel cand))) rfl
        (gfx11EmitCheck_noEntry hEmit) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hRun)

/-- **Rescheduled 2-deep `128×128` GEMM on the emitted program.** -/
theorem gemm128Fast_sched_emitted_inflight_refines_hbm_bv {cand : HKernel}
    (hEq : Sched.schedEquivK 8 multiWaveWmmaGemm128FastRdna3HK cand = true)
    (hI : cand.inflightCheck 8 = true)
    (hSafe : CfgSafe (compileKernel (lowerHKernel cand)).toSbCfg)
    (hEmit : gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel cand))) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches cand ptrs u32s kernarg)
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
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (gfx11EmitStage (elideFallthrough (compileKernel (lowerHKernel cand))))
        (abiLaunchBvWorkgroupState
          (gfx11EmitStage (elideFallthrough (compileKernel (lowerHKernel cand)))).userSgprPad
          8 32 (buildAbiConfig cand) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  fun stF hRun =>
    gemm128Fast_sched_inflight_refines_hbm_bv hEq hI hSafe ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC stF
      (gfx11EmitStage_inflightFtRun (elideFallthrough (compileKernel (lowerHKernel cand))) rfl
        (gfx11EmitCheck_noEntry hEmit) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hRun)

end OpLean.High
