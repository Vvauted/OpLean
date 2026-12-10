/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLoweringDefs
public import OpLean.Lang.AsyncReduction

/-!
# Straight-Line `GStmt` Bridge & Epoch Footprint Combinators (`OpLean.High.LinearGTrace`)

Connects `{prog}`-polymorphic multi-wave `RoofWgWP` proofs on straight-line `GStmt`s (with or
without `.barrier`) directly to `GTrace` and `MProg.lockRun` without re-proving any functional
arithmetic, and provides compositional `EpochFpOk` / `DrfAlongLockstep` combinators across
barrier-delimited epochs:

1. **`IsStraightGStmt` & `straightTrace`**: Every branch-free, loop-free `GStmt` has a
   state-independent trace `straightTrace W s` (`gtrace_straight`) whose lock-step run equals that
   of its barrier-stripped operation list (`lockRun_straightTrace_eq`).
2. **`roofWgWP_straight_lockRun` / `roofWgWP_linear_lockRun`**: Any `{prog}`-polymorphic `RoofWgWP`
   proof on a straight-line `GStmt` whose barrier-stripped operation list is data-race free along
   its lock-step run transfers its postcondition `Q` directly to
   `MProg.lockRun (straightTrace W s) st` via `MProg.async_eq_lockstep`.
3. **`EpochFpOk` & `DrfAlongLockstep.append_barrier`**: Compositional wave-indexed read/write
   footprint envelopes within barrier-free epochs and unconditional composition across barriers.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

set_option linter.concreteInstances false
set_option linter.unusedSectionVars false

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Straight-Line & Barrier-Free `GStmt`s & Their Deterministic Traces
-- ===========================================================================

/-- A straight-line `GStmt` containing no branch (`ifScalar`, `predSplit`) or loop
(`forRange`, `pingPong`), allowing `.barrier`. -/
def IsStraightGStmt : GStmt → Bool
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth _ _ | .waitVs _ | .barrier => true
  | .seq a b => IsStraightGStmt a && IsStraightGStmt b
  | .ctaGrid _ _ _ b | .call _ b => IsStraightGStmt b
  | .ifScalar .. | .predSplit .. | .forRange .. | .pingPong .. => false
  | s => !isWaitOnlyStmt s && s.atomicSbOp?.isSome && (compileAtomicInstr? s).isSome

/-- A barrier-free straight-line `GStmt`. -/
def IsLinearGStmt (s : GStmt) : Bool :=
  IsStraightGStmt s && !s.hasBarrier

/-- Per-block optional `WaveOp` of a straight-line `GStmt` (`none` for no-op, wait, and `.barrier`
blocks; `some (instrOp ins)` for compiled atomic instructions). -/
def straightBlkOps (W : Nat) : GStmt → List (Option (WaveOp W))
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth _ _ | .waitVs _ | .barrier => [none]
  | .seq a b => straightBlkOps W a ++ straightBlkOps W b
  | .ctaGrid _ _ _ b | .call _ b => straightBlkOps W b
  | .ifScalar .. | .predSplit .. | .forRange .. | .pingPong .. => []
  | s =>
      match compileAtomicInstr? s with
      | some ins => [some (instrOp ins)]
      | none => []

/-- Convert a block-operation slice into a barrier-free `MProg W`. -/
def fltBlkOps {W : Nat} (ops : List (Option (WaveOp W))) : MProg W :=
  ops.filterMap (fun x => x.map MItem.op)

/-- Deterministic instruction trace of a straight-line `GStmt` (retaining `MItem.barrier`). -/
def straightTrace (W : Nat) : GStmt → MProg W
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth _ _ | .waitVs _ => []
  | .barrier => [MItem.barrier]
  | .seq a b => straightTrace W a ++ straightTrace W b
  | .ctaGrid _ _ _ b | .call _ b => straightTrace W b
  | .ifScalar .. | .predSplit .. | .forRange .. | .pingPong .. => []
  | s =>
      match compileAtomicInstr? s with
      | some ins => [MItem.op (instrOp ins)]
      | none => []

/-- Barrier-stripped operation trace of a straight-line `GStmt`. -/
def stripTrace (W : Nat) (s : GStmt) : MProg W :=
  fltBlkOps (straightBlkOps W s)

theorem fltBlkOps_append {W : Nat} (xs ys : List (Option (WaveOp W))) :
    fltBlkOps (xs ++ ys) = fltBlkOps xs ++ fltBlkOps ys := by
  simp [fltBlkOps, List.filterMap_append]

@[simp] theorem straightTrace_seq (W : Nat) (a b : GStmt) :
    straightTrace W (.seq a b) = straightTrace W a ++ straightTrace W b := rfl

theorem straightTrace_splitSeqAt (W n : Nat) (s : GStmt)
    (hn : 0 < n) (hd : hasSeqDepth n s = true) :
    straightTrace W s = straightTrace W (splitSeqAt n s).1 ++ straightTrace W (splitSeqAt n s).2 := by
  induction n generalizing s with
  | zero => omega
  | succ k ih =>
      cases k with
      | zero =>
          cases s with
          | seq a b => rfl
          | _ => simp [hasSeqDepth] at hd
      | succ m =>
          cases s with
          | seq a b =>
              simp only [splitSeqAt, straightTrace_seq, List.append_assoc]
              rw [ih b (by omega) hd]
          | _ => simp [hasSeqDepth] at hd

theorem gtrace_seq_assoc {NW W : Nat} {a b c : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace (.seq (.seq a b) c) st tr) :
    GTrace (.seq a (.seq b c)) st tr := by
  rcases GTrace.seq_iff.1 h with ⟨trAB, trC, hAB, hC, rfl⟩
  rcases GTrace.seq_iff.1 hAB with ⟨trA, trB, hA, hB, rfl⟩
  rw [List.append_assoc]
  rw [MProg.lockRun_append] at hC
  exact GTrace.seq hA (GTrace.seq hB hC)

theorem gtrace_splitSeqAt {NW W : Nat} (n : Nat) (s : GStmt)
    (hn : 0 < n) (hd : hasSeqDepth n s = true)
    {st : BvWorkgroupState NW W} {tr₁ tr₂ : MProg W}
    (h₁ : GTrace (splitSeqAt n s).1 st tr₁)
    (h₂ : GTrace (splitSeqAt n s).2 (MProg.lockRun tr₁ st) tr₂) :
    GTrace s st (tr₁ ++ tr₂) := by
  induction n generalizing s st tr₁ tr₂ with
  | zero => omega
  | succ k ih =>
      cases k with
      | zero =>
          cases s with
          | seq a b => exact GTrace.seq h₁ h₂
          | _ => simp [hasSeqDepth] at hd
      | succ m =>
          cases s with
          | seq a b =>
              have hSeq := gtrace_seq_assoc (GTrace.seq h₁ h₂)
              rcases GTrace.seq_iff.1 hSeq with ⟨trA, trRest, hA, hRest, hEq⟩
              rcases GTrace.seq_iff.1 hRest with ⟨trP, trT, hP, hT, rfl⟩
              rw [hEq]
              exact GTrace.seq hA (ih b (by omega) hd hP hT)
          | _ => simp [hasSeqDepth] at hd

@[simp] theorem stripTrace_seq (W : Nat) (a b : GStmt) :
    stripTrace W (.seq a b) = stripTrace W a ++ stripTrace W b := by
  simp [stripTrace, straightBlkOps, fltBlkOps_append]

theorem fltBlkOps_no_barrier {W : Nat} (ops : List (Option (WaveOp W))) :
    MItem.barrier ∉ fltBlkOps ops := by
  induction ops with
  | nil => exact List.not_mem_nil
  | cons x rest ih =>
      cases x with
      | none => simpa [fltBlkOps] using ih
      | some o =>
          simp only [fltBlkOps, List.filterMap_cons, Option.map_some, List.mem_cons, not_or]
          have hne : MItem.barrier ≠ MItem.op o := by
            intro h
            cases h
          exact ⟨hne, ih⟩

theorem straightTrace_eq_stripTrace_of_noBarrier {W : Nat} (s : GStmt)
    (hStr : IsStraightGStmt s = true) (hBar : s.hasBarrier = false) :
    straightTrace W s = stripTrace W s := by
  induction s with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ => rfl
  | barrier => simp [GStmt.hasBarrier] at hBar
  | seq a b iha ihb =>
      simp only [IsStraightGStmt, Bool.and_eq_true] at hStr
      simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at hBar
      rw [straightTrace_seq, stripTrace_seq, iha hStr.1 hBar.1, ihb hStr.2 hBar.2]
  | ctaGrid _ _ _ b ih | call _ b ih => exact ih hStr hBar
  | ifScalar _ _ _ _ _ _ | predSplit _ _ _ _ _ _ | forRange _ _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ _ _ _ _ =>
      simp [IsStraightGStmt] at hStr
  | _ =>
      simp only [IsStraightGStmt, Bool.and_eq_true, Option.isSome_iff_exists] at hStr
      obtain ⟨_, ins, hins⟩ := hStr
      simp [straightTrace, stripTrace, straightBlkOps, fltBlkOps, hins]

theorem lockRun_straightTrace_eq {NW W : Nat} (s : GStmt)
    (hStr : IsStraightGStmt s = true) (st : BvWorkgroupState NW W) :
    MProg.lockRun (straightTrace W s) st = MProg.lockRun (stripTrace W s) st := by
  induction s generalizing st with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier => rfl
  | seq a b iha ihb =>
      simp only [IsStraightGStmt, Bool.and_eq_true] at hStr
      rw [straightTrace_seq, stripTrace_seq, MProg.lockRun_append, MProg.lockRun_append,
          iha hStr.1 st, ihb hStr.2 _]
  | ctaGrid _ _ _ b ih | call _ b ih => exact ih hStr st
  | ifScalar _ _ _ _ _ _ | predSplit _ _ _ _ _ _ | forRange _ _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ _ _ _ _ =>
      simp [IsStraightGStmt] at hStr
  | _ =>
      simp only [IsStraightGStmt, Bool.and_eq_true, Option.isSome_iff_exists] at hStr
      obtain ⟨_, ins, hins⟩ := hStr
      simp [straightTrace, stripTrace, straightBlkOps, fltBlkOps, hins]

theorem straightBlkOps_length (W : Nat) (s : GStmt) (h : IsStraightGStmt s = true) :
    (straightBlkOps W s).length = compileStmtLen s := by
  induction s with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier => rfl
  | seq a b iha ihb =>
      simp only [IsStraightGStmt, Bool.and_eq_true] at h
      simp [straightBlkOps, compileStmtLen, iha h.1, ihb h.2]
  | ctaGrid _ _ _ b ih | call _ b ih =>
      exact ih h
  | ifScalar _ _ _ _ _ _ | predSplit _ _ _ _ _ _ | forRange _ _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ _ _ _ _ =>
      simp [IsStraightGStmt] at h
  | _ =>
      simp only [IsStraightGStmt, Bool.and_eq_true, Option.isSome_iff_exists] at h
      obtain ⟨⟨_, _⟩, ins, hins⟩ := h
      simp [straightBlkOps, hins, compileStmtLen]

/-- Every straight-line `GStmt` traces deterministically to `straightTrace W s` from any state. -/
theorem gtrace_straight {NW W : Nat} {s : GStmt} (h : IsStraightGStmt s = true)
    (st : BvWorkgroupState NW W) : GTrace s st (straightTrace W s) := by
  induction s generalizing st with
  | skip => exact .skip
  | comment _ => exact .comment
  | waitVm _ => exact .waitVm
  | waitLgkm _ => exact .waitLgkm
  | waitBoth _ _ => exact .waitBoth
  | waitVs _ => exact .waitVs
  | barrier => exact .barrier
  | seq a b iha ihb =>
      simp only [IsStraightGStmt, Bool.and_eq_true] at h
      rw [straightTrace_seq]
      exact .seq (iha h.1 st) (ihb h.2 _)
  | ctaGrid _ _ _ b ih => exact .ctaGrid (ih h st)
  | call _ b ih => exact .call (ih h st)
  | ifScalar _ _ _ _ _ _ | predSplit _ _ _ _ _ _ | forRange _ _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ _ _ _ _ =>
      simp [IsStraightGStmt] at h
  | _ =>
      simp only [IsStraightGStmt, Bool.and_eq_true, Bool.not_eq_true',
        Option.isSome_iff_exists] at h
      obtain ⟨⟨hw, op, hop⟩, ins, hins⟩ := h
      simpa [straightTrace, hins] using
        GTrace.atomic (st := st) hw (by intro hc; cases hc) hop hins

-- ===========================================================================
-- 2. Single-Wave & Multi-Wave Execution of `progLinear`
-- ===========================================================================

private def stepOptOp {W : Nat} : Option (WaveOp W) → BvWaveState W → BvWaveState W
  | none, ws => ws
  | some o, ws => o.step ws

private def runOptOps {W : Nat} : List (Option (WaveOp W)) → BvWaveState W → BvWaveState W
  | [], ws => ws
  | x :: xs, ws => runOptOps xs (stepOptOp x ws)

private def mkLinearKernel (s : GStmt) : GKernel where
  name := "linear_chunk"
  arch := "gfx1100"
  vgprCount := 256
  agprCount := 0
  sgprCount := 106
  ldsBytes := 65536
  scratchBytes := 0
  wavefrontSize := 32
  maxFlatWorkgroupSize := 1024
  body := s

private def progLinear (s : GStmt) : Cdna3Program :=
  compileKernel (mkLinearKernel s)

private theorem straightBlkOps_atomic_exec {W : Nat} (s : GStmt) (h : IsStraightGStmt s = true)
    (hw : isWaitOnlyStmt s = false) (hnb : s ≠ .barrier)
    (op : SbOp) (hop : s.atomicSbOp? = some op) (ins : Cdna3Instr)
    (hins : compileAtomicInstr? s = some ins)
    (base exitId i : Nat) (hi : i < compileStmtLen s) (ws : BvWaveState W) :
    let blk := (compileStmtAux base exitId s)[i]'(by rw [compileStmtAux_length]; exact hi)
    let op? := (straightBlkOps W s)[i]'(by rw [straightBlkOps_length W s h]; exact hi)
    execBvBlockInstrs blk.instrs ws =
      (stepOptOp op? ws, some (if i + 1 = compileStmtLen s then exitId else base + i + 1)) := by
  have hi0 : i = 0 := by
    cases s <;> simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop <;>
      simpa [compileStmtLen] using hi
  subst hi0
  have hlen1 : compileStmtLen s = 1 := by
    cases s <;> simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop <;> rfl
  have hcomp : compileStmtAux base exitId s =
      [{ id := base, label := s!"BB_{base}_{ins.mnemonic}",
         instrs := ins :: branchEnd exitId, succs := [exitId] }] := by
    cases s <;> simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop <;>
      simp [compileStmtAux, hins]
  have hop0 : straightBlkOps W s = [some (instrOp ins)] := by
    cases s <;> simp_all [isWaitOnlyStmt, GStmt.atomicSbOp?, GStmt.atomicSbOpFor?, straightBlkOps]
  have hex : execBvBlockInstrs (ins :: branchEnd exitId) ws =
      (execBvInstr ins ws, some exitId) := by
    cases s with
    | letScalar _ sop _ _ =>
        cases sop <;> simp [compileAtomicInstr?] at hins <;> subst hins <;> rfl
    | _ =>
        simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
        all_goals (simp [compileAtomicInstr?] at hins; subst hins; rfl)
  dsimp only
  simp only [hcomp, hop0, hlen1, ↓reduceIte, List.getElem_cons_zero, stepOptOp, instrOp]
  exact hex

private theorem straightBlkOps_block_exec {W : Nat} (s : GStmt) (h : IsStraightGStmt s = true) :
    ∀ (base exitId i : Nat) (hi : i < compileStmtLen s) (ws : BvWaveState W),
      let blk := (compileStmtAux base exitId s)[i]'(by rw [compileStmtAux_length]; exact hi)
      let op? := (straightBlkOps W s)[i]'(by rw [straightBlkOps_length W s h]; exact hi)
      execBvBlockInstrs blk.instrs ws =
        (stepOptOp op? ws, some (if i + 1 = compileStmtLen s then exitId else base + i + 1)) := by
  induction s with
  | skip =>
      intro base exitId i hi ws
      have hi0 : i = 0 := by simpa [compileStmtLen] using hi
      subst hi0; rfl
  | comment _ =>
      intro base exitId i hi ws
      have hi0 : i = 0 := by simpa [compileStmtLen] using hi
      subst hi0; rfl
  | waitVm k =>
      intro base exitId i hi ws
      have hi0 : i = 0 := by simpa [compileStmtLen] using hi
      subst hi0; rfl
  | waitLgkm k =>
      intro base exitId i hi ws
      have hi0 : i = 0 := by simpa [compileStmtLen] using hi
      subst hi0; rfl
  | waitBoth vm lg =>
      intro base exitId i hi ws
      have hi0 : i = 0 := by simpa [compileStmtLen] using hi
      subst hi0; rfl
  | waitVs k =>
      intro base exitId i hi ws
      have hi0 : i = 0 := by simpa [compileStmtLen] using hi
      subst hi0; rfl
  | barrier =>
      intro base exitId i hi ws
      have hi0 : i = 0 := by simpa [compileStmtLen] using hi
      subst hi0; rfl
  | ctaGrid _ _ _ b ih =>
      intro base exitId i hi ws
      exact ih h base exitId i hi ws
  | call _ b ih =>
      intro base exitId i hi ws
      exact ih h base exitId i hi ws
  | seq a b iha ihb =>
      simp only [IsStraightGStmt, Bool.and_eq_true] at h
      intro base exitId i hi ws
      have hposB : 0 < compileStmtLen b := compileStmtLen_pos b
      simp only [compileStmtLen] at hi
      by_cases hia : i < compileStmtLen a
      · have hLenA : i < (compileStmtAux base (base + compileStmtLen a) a).length := by
          rw [compileStmtAux_length]; exact hia
        have hLenOpA : i < (straightBlkOps W a).length := by
          rw [straightBlkOps_length W a h.1]; exact hia
        have h1 := iha h.1 base (base + compileStmtLen a) i hia ws
        dsimp only at h1 ⊢
        simp only [compileStmtAux, straightBlkOps, compileStmtLen,
          List.getElem_append_left hLenA, List.getElem_append_left hLenOpA]
        rw [h1]
        have hne : ¬ (i + 1 = compileStmtLen a + compileStmtLen b) := by omega
        simp only [hne, ↓reduceIte]
        by_cases hlast : i + 1 = compileStmtLen a
        · simp [hlast, Nat.add_assoc]
        · simp [hlast, Nat.add_assoc]
      · have hge : compileStmtLen a ≤ i := by omega
        have hij : i - compileStmtLen a < compileStmtLen b := by omega
        have hLenA : (compileStmtAux base (base + compileStmtLen a) a).length = compileStmtLen a :=
          compileStmtAux_length _ _ _
        have hLenOpA : (straightBlkOps W a).length = compileStmtLen a :=
          straightBlkOps_length W a h.1
        have h2 := ihb h.2 (base + compileStmtLen a) exitId (i - compileStmtLen a) hij ws
        dsimp only at h2 ⊢
        simp only [compileStmtAux, straightBlkOps, compileStmtLen]
        rw [List.getElem_append_right (by rw [hLenA]; exact hge),
            List.getElem_append_right (by rw [hLenOpA]; exact hge)]
        simp only [hLenA, hLenOpA]
        rw [h2]
        by_cases hlast : i - compileStmtLen a + 1 = compileStmtLen b
        · have hlast' : i + 1 = compileStmtLen a + compileStmtLen b := by omega
          simp [hlast, hlast']
        · have hlast' : ¬ (i + 1 = compileStmtLen a + compileStmtLen b) := by omega
          have hadd : base + compileStmtLen a + (i - compileStmtLen a) + 1 = base + i + 1 := by omega
          simp [hlast, hlast', hadd]
  | ifScalar _ _ _ _ _ _ | predSplit _ _ _ _ _ _ | forRange _ _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ _ _ _ _ =>
      simp [IsStraightGStmt] at h
  | _ =>
      have h' := h
      simp only [IsStraightGStmt, Bool.and_eq_true, Bool.not_eq_true',
        Option.isSome_iff_exists] at h'
      obtain ⟨⟨hw, op, hop⟩, ins, hins⟩ := h'
      intro base exitId i hi ws
      exact straightBlkOps_atomic_exec _ h hw (by intro hc; cases hc) op hop ins hins
        base exitId i hi ws

private theorem drop_take_succ {α : Type _} (l : List α) (i n : Nat) (hi : i < l.length) :
    (l.drop i).take (n + 1) = l[i]'hi :: (l.drop (i + 1)).take n := by
  rw [List.drop_eq_getElem_cons hi, List.take_succ_cons]

private theorem progLinear_steps_slice {W : Nat} (s : GStmt) (h : IsStraightGStmt s = true)
    {pc nextPc : Nat} {ws ws' : BvWaveState W}
    (hSteps : BvCfgSteps (progLinear s) pc ws nextPc ws')
    (hpc : pc ≤ compileStmtLen s) :
    pc ≤ nextPc ∧ nextPc ≤ compileStmtLen s ∧
      ws' = runOptOps (((straightBlkOps W s).drop pc).take (nextPc - pc)) ws := by
  induction hSteps with
  | refl pc₀ ws₀ =>
      exact ⟨Nat.le_refl _, hpc, by simp [runOptOps]⟩
  | @step pc₀ midPc endPc ws₀ ws₁ ws₂ blk hblk hex hrest ih =>
      have hlt : pc₀ < compileStmtLen s := by
        by_cases heq : pc₀ = compileStmtLen s
        · subst heq
          have hexit : (progLinear s).blocks[compileStmtLen s]? =
              some { id := compileStmtLen s, label := s!"BB_{compileStmtLen s}_endpgm",
                     instrs := [.sEndpgm], succs := [] } := by
            dsimp only [progLinear, compileKernel, mkLinearKernel]
            have hlen : (compileStmtAux 0 (compileStmtLen s) s).length = compileStmtLen s :=
              compileStmtAux_length s 0 (compileStmtLen s)
            rw [List.getElem?_append_right (by omega), hlen, Nat.sub_self]
            rfl
          rw [hexit] at hblk
          obtain rfl := Option.some.inj hblk
          simp [execBvBlockInstrs] at hex
        · omega
      have hblkEq : (progLinear s).blocks[pc₀]? =
          some ((compileStmtAux 0 (compileStmtLen s) s)[pc₀]'(by rw [compileStmtAux_length]; exact hlt)) := by
        dsimp only [progLinear, compileKernel, mkLinearKernel]
        have hlen : pc₀ < (compileStmtAux 0 (compileStmtLen s) s).length := by
          rw [compileStmtAux_length]; exact hlt
        rw [List.getElem?_append_left hlen, List.getElem?_eq_getElem hlen]
      rw [hblkEq] at hblk
      obtain rfl := Option.some.inj hblk
      have hex' := straightBlkOps_block_exec (W := W) s h 0 (compileStmtLen s) pc₀ hlt ws₀
      dsimp only at hex'
      have htarget : (if pc₀ + 1 = compileStmtLen s then compileStmtLen s else 0 + pc₀ + 1) =
          pc₀ + 1 := by split <;> omega
      rw [htarget] at hex'
      rw [hex'] at hex
      obtain ⟨rfl, hmid⟩ := Prod.mk.inj hex
      obtain rfl := Option.some.inj hmid
      obtain ⟨h1, h2, hrun⟩ := ih (by omega)
      refine ⟨by omega, h2, ?_⟩
      have hsub : endPc - pc₀ = (endPc - (pc₀ + 1)) + 1 := by omega
      have hLenOp : pc₀ < (straightBlkOps W s).length := by
        rw [straightBlkOps_length W s h]; exact hlt
      rw [hsub, drop_take_succ (straightBlkOps W s) pc₀ (endPc - (pc₀ + 1)) hLenOp]
      exact hrun

private theorem straightBlkOps_local {W : Nat} (s : GStmt) (h : IsStraightGStmt s = true) :
    ∀ o : WaveOp W, some o ∈ straightBlkOps W s → o.Local := by
  induction s with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier =>
      intro o ho; simp [straightBlkOps] at ho
  | seq a b iha ihb =>
      simp only [IsStraightGStmt, Bool.and_eq_true] at h
      intro o ho
      simp only [straightBlkOps, List.mem_append] at ho
      rcases ho with ha | hb
      · exact iha h.1 o ha
      · exact ihb h.2 o hb
  | ctaGrid _ _ _ b ih | call _ b ih => exact ih h
  | ifScalar _ _ _ _ _ _ | predSplit _ _ _ _ _ _ | forRange _ _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ _ _ _ _ =>
      simp [IsStraightGStmt] at h
  | _ =>
      simp only [IsStraightGStmt, Bool.and_eq_true, Option.isSome_iff_exists] at h
      obtain ⟨_, ins, hins⟩ := h
      intro o ho
      simp only [straightBlkOps, hins, List.mem_singleton, Option.some.injEq] at ho
      subst ho
      exact instrOp_local ins

private theorem stripTrace_ops_local {W : Nat} (s : GStmt) (h : IsStraightGStmt s = true) :
    ∀ o : WaveOp W, MItem.op o ∈ stripTrace W s → o.Local := by
  intro o ho
  unfold stripTrace fltBlkOps at ho
  rw [List.mem_filterMap] at ho
  obtain ⟨x, hx, heq⟩ := ho
  cases x with
  | none => simp at heq
  | some o' =>
      simp only [Option.map_some, Option.some.injEq, MItem.op.injEq] at heq
      subst heq
      exact straightBlkOps_local s h o' hx

private theorem bvWgAsyncExec_trans {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    {s₁ s₂ s₃ : BvAsyncState NW W}
    (h₁ : BvWgAsyncExec prog s₁ s₂) (h₂ : BvWgAsyncExec prog s₂ s₃) :
    BvWgAsyncExec prog s₁ s₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hs _ ih => exact .step hs (ih h₂)

private theorem applyWaveResult_self_view {NW W : Nat} (wg : BvWorkgroupState NW W) (w : Fin NW) :
    applyWaveResult wg w (waveView wg w) = wg := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext u
  by_cases h : u = w
  · subst h; simp [applyWaveResult, privOfWaveState, waveView]
  · simp [applyWaveResult, h]

private theorem applyWaveResult_idem {NW W : Nat} (wg : BvWorkgroupState NW W) (w : Fin NW)
    (ws₁ ws₂ : BvWaveState W) :
    applyWaveResult (applyWaveResult wg w ws₁) w ws₂ = applyWaveResult wg w ws₂ := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext u
  by_cases h : u = w
  · subst h; simp [applyWaveResult]
  · simp [applyWaveResult, h]

private theorem waveView_applyWaveResult_self {NW W : Nat} (wg : BvWorkgroupState NW W) (w : Fin NW)
    (ws : BvWaveState W) (hk : ws.kernarg = wg.kernarg) :
    waveView (applyWaveResult wg w ws) w = ws := by
  cases ws
  dsimp only at hk
  subst hk
  simp [waveView, applyWaveResult, privOfWaveState]

private theorem updatePc_idem {NW : Nat} (pcs : Fin NW → Nat) (w : Fin NW) (v₁ v₂ : Nat) :
    updatePc (updatePc pcs w v₁) w v₂ = updatePc pcs w v₂ := by
  funext u
  by_cases h : u = w <;> simp [updatePc, h]

private theorem updatePc_eq_self {NW : Nat} (pcs : Fin NW → Nat) (w : Fin NW) :
    updatePc pcs w (pcs w) = pcs := by
  funext u
  by_cases h : u = w
  · subst h; simp [updatePc]
  · simp [updatePc, h]

/-- One wave running a slice `ops` of `Option (WaveOp W)` inside `pre ++ fltBlkOps ops ++ suf`
is a sequence of `BvWgAsyncStep.waveStep`s. -/
private theorem singleWave_slice_async {NW W : Nat}
    (ops : List (Option (WaveOp W)))
    (hLoc : ∀ o : WaveOp W, some o ∈ ops → o.Local)
    (pre suf : MProg W) (wg : BvWorkgroupState NW W) (pcs : Fin NW → Nat)
    (w : Fin NW) (hw : pcs w = pre.length) (ws : BvWaveState W)
    (hws : ws = waveView wg w) :
    BvWgAsyncExec (MProg.toProg (NW := NW) (pre ++ fltBlkOps ops ++ suf))
      ⟨applyWaveResult wg w ws, updatePc pcs w pre.length⟩
      ⟨applyWaveResult wg w (runOptOps ops ws),
        updatePc pcs w (pre.length + (fltBlkOps ops).length)⟩ := by
  revert pre wg pcs ws
  induction ops with
  | nil =>
      intro pre wg pcs hw ws hws
      simp [fltBlkOps, runOptOps]
      exact .refl _
  | cons x rest ih =>
      intro pre wg pcs hw ws hws
      have hk : ws.kernarg = wg.kernarg := by rw [hws]; rfl
      cases x with
      | none =>
          simpa [fltBlkOps, runOptOps, stepOptOp] using
            ih (fun o ho => hLoc o (List.mem_cons_of_mem _ ho)) pre wg pcs hw ws hws
      | some o =>
          have hoLoc : o.Local := hLoc o List.mem_cons_self
          let wg₁ := applyWaveResult wg w ws
          let pcs₁ := updatePc pcs w pre.length
          have hAt : (MProg.toProg (NW := NW) (pre ++ fltBlkOps (some o :: rest) ++ suf))[pcs₁ w]? =
              some (.atomic o.lift) := by
            have hpw : pcs₁ w = pre.length := by simp [pcs₁]
            rw [hpw]
            simp only [fltBlkOps, List.filterMap_cons, Option.map_some, MProg.toProg,
              List.append_assoc, List.cons_append, List.map_append, List.map_cons]
            rw [List.getElem?_append_right (by simp), List.length_map, Nat.sub_self]
            rfl
          have hStep := BvWgAsyncStep.waveStep
            (prog := MProg.toProg (NW := NW) (pre ++ fltBlkOps (some o :: rest) ++ suf))
            ⟨wg₁, pcs₁⟩ w o.lift hAt
          have hAppEq : o.lift.apply w wg₁ = applyWaveResult wg w (o.step ws) := by
            dsimp only [WaveOp.lift, wg₁]
            rw [waveView_applyWaveResult_self wg w ws hk, applyWaveResult_idem]
          have hPcEq : updatePc pcs₁ w (pcs₁ w + 1) = updatePc pcs w (pre.length + 1) := by
            dsimp only [pcs₁]
            rw [updatePc_self, updatePc_idem]
          rw [hAppEq, hPcEq] at hStep
          let wg₂ := applyWaveResult wg w (o.step ws)
          let pcs₂ := updatePc pcs w (pre.length + 1)
          have hView₂ : o.step ws = waveView wg₂ w :=
            (waveView_applyWaveResult_self wg w (o.step ws) (by rw [hoLoc.kernarg ws, hk])).symm
          have hPreEq : pre ++ fltBlkOps (some o :: rest) ++ suf =
              (pre ++ [MItem.op o]) ++ fltBlkOps rest ++ suf := by
            simp [fltBlkOps, List.append_assoc]
          have hIH := ih (fun o' ho' => hLoc o' (List.mem_cons_of_mem _ ho'))
            (pre ++ [MItem.op o]) wg₂ pcs₂ (by simp [pcs₂]) (o.step ws) hView₂
          simp only [wg₂, pcs₂, applyWaveResult_idem, updatePc_idem, List.length_append,
            List.length_singleton, Nat.add_assoc] at hIH
          rw [← hPreEq] at hIH
          have hLenC : 1 + (fltBlkOps rest).length = (fltBlkOps (some o :: rest)).length := by
            simp [fltBlkOps]; omega
          rw [hLenC] at hIH
          exact .step hStep hIH

/-- An epoch run along `rem` from `pc` to `nextPc` on `progLinear s` executes as `BvWgAsyncExec`
on `pre ++ fltBlkOps slice ++ suf`. -/
private theorem epochRun_linear_async {NW W : Nat} (s : GStmt) (hStr : IsStraightGStmt s = true)
    {pc nextPc : Nat} (hpc : pc ≤ nextPc) (hnext : nextPc ≤ compileStmtLen s)
    (pre suf : MProg W) :
    let slice := ((straightBlkOps W s).drop pc).take (nextPc - pc)
    ∀ (rem : List (Fin NW)) (cur st' : BvWorkgroupState NW W) (pcs : Fin NW → Nat),
      rem.Nodup →
      (∀ w ∈ rem, pcs w = pre.length) →
      BvWgEpochRun (progLinear s) pc nextPc rem cur st' →
      BvWgAsyncExec (MProg.toProg (NW := NW) (pre ++ fltBlkOps slice ++ suf))
        ⟨cur, pcs⟩
        ⟨st', fun u => if u ∈ rem then pre.length + (fltBlkOps slice).length else pcs u⟩ := by
  intro slice rem
  have hLocSlice : ∀ o : WaveOp W, some o ∈ slice → o.Local := by
    intro o ho
    have h1 : some o ∈ (straightBlkOps W s).drop pc := List.mem_of_mem_take ho
    exact straightBlkOps_local s hStr o (List.mem_of_mem_drop h1)
  induction rem with
  | nil =>
      intro cur st' pcs _ _ hRun
      cases hRun
      simp only [List.not_mem_nil, ↓reduceIte]
      exact .refl _
  | cons w rest ih =>
      intro cur st' pcs hnd hPcs hRun
      obtain ⟨hw_not_rest, hnd_rest⟩ := List.nodup_cons.mp hnd
      cases hRun with
      | @cons _ _ _ cur₁ _ ws' hSteps hcur₁ hRest =>
          obtain ⟨_, _, hws'⟩ := progLinear_steps_slice s hStr hSteps (by omega)
          have hpw : pcs w = pre.length := hPcs w List.mem_cons_self
          have h1 := singleWave_slice_async slice hLocSlice pre suf cur pcs w hpw
            (waveView cur w) rfl
          rw [applyWaveResult_self_view, ← hpw, updatePc_eq_self, hpw, ← hws', ← hcur₁] at h1
          have h2 := ih cur₁ st' (updatePc pcs w (pre.length + (fltBlkOps slice).length)) hnd_rest
            (fun u hu => by
              have hne : u ≠ w := fun heq => hw_not_rest (heq ▸ hu)
              rw [updatePc_ne _ _ hne]
              exact hPcs u (List.mem_cons_of_mem _ hu))
            hRest
          refine bvWgAsyncExec_trans h1 ?_
          have hFnEq : (fun u => if u ∈ rest then pre.length + (fltBlkOps slice).length
              else updatePc pcs w (pre.length + (fltBlkOps slice).length) u) =
              (fun u => if u ∈ w :: rest then pre.length + (fltBlkOps slice).length else pcs u) := by
            funext u
            by_cases huw : u = w
            · subst huw; simp [hw_not_rest]
            · by_cases hur : u ∈ rest <;> simp [huw, hur, updatePc]
          rwa [hFnEq] at h2

private theorem list_split_three {α : Type _} (l : List α) {a b : Nat}
    (hab : a ≤ b) (hb : b ≤ l.length) :
    l = l.take a ++ ((l.drop a).take (b - a)) ++ l.drop b := by
  have h1 : l = l.take a ++ l.drop a := (List.take_append_drop a l).symm
  have h2 : l.drop a = (l.drop a).take (b - a) ++ (l.drop a).drop (b - a) :=
    (List.take_append_drop (b - a) (l.drop a)).symm
  rw [List.drop_drop, Nat.add_sub_of_le hab] at h2
  calc l = l.take a ++ ((l.drop a).take (b - a) ++ l.drop b) := by rw [← h2]; exact h1
    _ = l.take a ++ ((l.drop a).take (b - a)) ++ l.drop b := (List.append_assoc _ _ _).symm

/-- Every `BvWgSteps` run on `progLinear s` from `0` to `compileStmtLen s` is an asynchronous run
`BvWgAsyncExec` of `stripTrace W s`. -/
private theorem wgSteps_straight_async {NW W : Nat} (hNW : 0 < NW) (s : GStmt)
    (hStr : IsStraightGStmt s = true) {pc : Nat} {st stF : BvWorkgroupState NW W}
    (hSteps : BvWgSteps (progLinear s) pc st (compileStmtLen s) stF)
    (hpc : pc ≤ compileStmtLen s) :
    BvWgAsyncExec (MProg.toProg (NW := NW) (stripTrace W s))
      ⟨st, fun _ => (fltBlkOps ((straightBlkOps W s).take pc)).length⟩
      ⟨stF, fun _ => (stripTrace W s).length⟩ := by
  generalize hTarget : compileStmtLen s = target at hSteps
  induction hSteps with
  | refl pc₀ st₀ =>
      subst hTarget
      have hLen : (straightBlkOps W s).length = compileStmtLen s := straightBlkOps_length W s hStr
      rw [← hLen, List.take_length]
      exact .refl _
  | @epoch pc₀ nextPc _ st₀ st₁ st₂ hep _ ih =>
      subst hTarget
      have hRun := hep (List.finRange NW) ⟨List.nodup_finRange NW, List.mem_finRange⟩
      have hw0 : (⟨0, hNW⟩ : Fin NW) ∈ List.finRange NW := List.mem_finRange _
      have hBounds : pc₀ ≤ nextPc ∧ nextPc ≤ compileStmtLen s := by
        cases hF : List.finRange NW with
        | nil => rw [hF] at hw0; simp at hw0
        | cons w₀ rest =>
            rw [hF] at hRun
            cases hRun with
            | cons hSteps₀ _ _ =>
                have ⟨h1, h2, _⟩ := progLinear_steps_slice s hStr hSteps₀ hpc
                exact ⟨h1, h2⟩
      have hLen : (straightBlkOps W s).length = compileStmtLen s := straightBlkOps_length W s hStr
      let pre := fltBlkOps ((straightBlkOps W s).take pc₀)
      let slice := ((straightBlkOps W s).drop pc₀).take (nextPc - pc₀)
      let suf := fltBlkOps ((straightBlkOps W s).drop nextPc)
      have hSplit : stripTrace W s = pre ++ fltBlkOps slice ++ suf := by
        unfold stripTrace pre slice suf
        have hs3 := list_split_three (straightBlkOps W s) hBounds.1 (by rw [hLen]; exact hBounds.2)
        conv_lhs => rw [hs3]
        rw [fltBlkOps_append, fltBlkOps_append]
      have hEp := epochRun_linear_async (NW := NW) (W := W) s hStr hBounds.1 hBounds.2 pre suf
        (List.finRange NW) st₀ st₁ (fun _ => pre.length) (List.nodup_finRange NW)
        (fun _ _ => rfl) hRun
      simp only [List.mem_finRange, ↓reduceIte] at hEp
      rw [← hSplit] at hEp
      have hPreNext : pre.length + (fltBlkOps slice).length =
          (fltBlkOps ((straightBlkOps W s).take nextPc)).length := by
        have ht : (straightBlkOps W s).take nextPc =
            (straightBlkOps W s).take pc₀ ++ slice := by
          have hs3 := list_split_three (straightBlkOps W s) hBounds.1 (by rw [hLen]; exact hBounds.2)
          let ps := (straightBlkOps W s).take pc₀ ++ slice
          have hlenPS : ps.length = nextPc := by
            simp [ps, slice, List.length_take, List.length_drop, hLen]; omega
          calc (straightBlkOps W s).take nextPc
              = (ps ++ (straightBlkOps W s).drop nextPc).take nextPc :=
                  congrArg (List.take nextPc) hs3
            _ = (ps ++ (straightBlkOps W s).drop nextPc).take ps.length := by rw [hlenPS]
            _ = ps := by rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
        rw [ht, fltBlkOps_append, List.length_append]
      rw [hPreNext] at hEp
      exact bvWgAsyncExec_trans hEp (ih hBounds.2 rfl)

/-- **Zero-arithmetic straight-line transfer theorem**: any `{prog}`-polymorphic `RoofWgWP` proof on
a straight-line `GStmt` whose barrier-stripped operation trace `stripTrace W s` is data-race free
along its lock-step run holds on `MProg.lockRun (straightTrace W s) st`. -/
theorem roofWgWP_straight_lockRun {NW W : Nat} (hNW : 0 < NW) {s : GStmt}
    (hStr : IsStraightGStmt s = true) {st : BvWorkgroupState NW W}
    {Q : BvWorkgroupState NW W → Prop}
    (hWP : ∀ {prog : Cdna3Program} {base exitId : Nat}, RoofWgWP prog base exitId s st Q)
    (hDrf : DrfAlongLockstep (stripTrace W s) st) :
    GTrace s st (straightTrace W s) ∧ Q (MProg.lockRun (straightTrace W s) st) := by
  have hT := gtrace_straight hStr st
  obtain ⟨stF, hSteps, hQ⟩ :=
    (hWP (prog := progLinear s) (base := 0) (exitId := compileStmtLen s))
      (bvProgBlocksMatch_compileKernel (mkLinearKernel s))
  have hAsync := wgSteps_straight_async hNW s hStr hSteps (Nat.zero_le _)
  simp only [List.take_zero, fltBlkOps, List.filterMap_nil, List.length_nil] at hAsync
  have hEq := MProg.async_eq_lockstep (stripTrace W s) hNW (stripTrace_ops_local s hStr)
    st stF hDrf hAsync
  rw [lockRun_straightTrace_eq s hStr st, ← hEq]
  exact ⟨hT, hQ⟩

-- ===========================================================================
-- 3. Compositional Epoch Footprint Envelopes & Barrier Composition
-- ===========================================================================

/-- Wave-indexed shared-memory footprint envelope of a barrier-free trace segment `tr` from `st`. -/
def EpochFpOk {NW W : Nat}
    (WL RL : Fin NW → Nat → Prop)
    (WH RH : Fin NW → BitVec 64 → Prop)
    (tr : MProg W) (st : BvWorkgroupState NW W) : Prop :=
  MItem.barrier ∉ tr ∧
  ∀ (k : Nat) (o : WaveOp W) (u : Fin NW),
    tr[k]? = some (.op o) →
    (∀ a, (o.fp ((MProg.lockAt tr st k).waves u)).ldsW a → WL u a) ∧
    (∀ a, (o.fp ((MProg.lockAt tr st k).waves u)).ldsR a → RL u a) ∧
    (∀ a, (o.fp ((MProg.lockAt tr st k).waves u)).hbmW a → WH u a) ∧
    (∀ a, (o.fp ((MProg.lockAt tr st k).waves u)).hbmR a → RH u a)

theorem EpochFpOk.nil {NW W : Nat}
    (WL RL : Fin NW → Nat → Prop) (WH RH : Fin NW → BitVec 64 → Prop)
    (st : BvWorkgroupState NW W) : EpochFpOk WL RL WH RH [] st :=
  ⟨List.not_mem_nil, fun k _ _ hk => by simp at hk⟩

theorem EpochFpOk.privOp {NW W : Nat}
    (WL RL : Fin NW → Nat → Prop) (WH RH : Fin NW → BitVec 64 → Prop)
    (f : BvWavePriv W → BvWavePriv W) (st : BvWorkgroupState NW W) :
    EpochFpOk WL RL WH RH [MItem.op (privOp f)] st := by
  refine ⟨by simp, fun k o u hk => ?_⟩
  cases k with
  | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq, MItem.op.injEq] at hk
      subst hk
      exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ h => False.elim h⟩
  | succ k => simp at hk

theorem EpochFpOk.single_op {NW W : Nat}
    {WL RL : Fin NW → Nat → Prop} {WH RH : Fin NW → BitVec 64 → Prop}
    {o : WaveOp W} {st : BvWorkgroupState NW W}
    (h : ∀ u : Fin NW,
      (∀ a, (o.fp (st.waves u)).ldsW a → WL u a) ∧
      (∀ a, (o.fp (st.waves u)).ldsR a → RL u a) ∧
      (∀ a, (o.fp (st.waves u)).hbmW a → WH u a) ∧
      (∀ a, (o.fp (st.waves u)).hbmR a → RH u a)) :
    EpochFpOk WL RL WH RH [MItem.op o] st := by
  refine ⟨by simp, fun k o' u hk => ?_⟩
  cases k with
  | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq, MItem.op.injEq] at hk
      subst hk
      simpa [MProg.lockAt_zero] using h u
  | succ k => simp at hk

theorem EpochFpOk.mono {NW W : Nat}
    {WL WL' RL RL' : Fin NW → Nat → Prop}
    {WH WH' RH RH' : Fin NW → BitVec 64 → Prop}
    {tr : MProg W} {st : BvWorkgroupState NW W}
    (h : EpochFpOk WL RL WH RH tr st)
    (hWL : ∀ u a, WL u a → WL' u a) (hRL : ∀ u a, RL u a → RL' u a)
    (hWH : ∀ u a, WH u a → WH' u a) (hRH : ∀ u a, RH u a → RH' u a) :
    EpochFpOk WL' RL' WH' RH' tr st := by
  refine ⟨h.1, fun k o u hk => ?_⟩
  obtain ⟨h1, h2, h3, h4⟩ := h.2 k o u hk
  exact ⟨fun a ha => hWL u a (h1 a ha), fun a ha => hRL u a (h2 a ha),
         fun a ha => hWH u a (h3 a ha), fun a ha => hRH u a (h4 a ha)⟩

private theorem lockAt_append_left {NW W : Nat} (p₁ p₂ : MProg W)
    (st : BvWorkgroupState NW W) {k : Nat} (hk : k ≤ p₁.length) :
    MProg.lockAt (p₁ ++ p₂) st k = MProg.lockAt p₁ st k := by
  unfold MProg.lockAt
  rw [List.take_append_of_le_length hk]

private theorem lockAt_append_right {NW W : Nat} (p₁ p₂ : MProg W)
    (st : BvWorkgroupState NW W) (j : Nat) :
    MProg.lockAt (p₁ ++ p₂) st (p₁.length + j) = MProg.lockAt p₂ (MProg.lockRun p₁ st) j := by
  unfold MProg.lockAt
  rw [List.take_append, List.take_of_length_le (by omega), Nat.add_sub_cancel_left,
      MProg.lockRun_append]

theorem EpochFpOk.append {NW W : Nat}
    {WL RL : Fin NW → Nat → Prop} {WH RH : Fin NW → BitVec 64 → Prop}
    {tr₁ tr₂ : MProg W} {st : BvWorkgroupState NW W}
    (h₁ : EpochFpOk WL RL WH RH tr₁ st)
    (h₂ : EpochFpOk WL RL WH RH tr₂ (MProg.lockRun tr₁ st)) :
    EpochFpOk WL RL WH RH (tr₁ ++ tr₂) st := by
  refine ⟨fun hm => (List.mem_append.1 hm).elim h₁.1 h₂.1, fun k o u hk => ?_⟩
  by_cases hlt : k < tr₁.length
  · rw [List.getElem?_append_left hlt] at hk
    rw [lockAt_append_left tr₁ tr₂ st (Nat.le_of_lt hlt)]
    exact h₁.2 k o u hk
  · have hge : tr₁.length ≤ k := by omega
    rw [List.getElem?_append_right hge] at hk
    have hEq : k = tr₁.length + (k - tr₁.length) := by omega
    rw [hEq, lockAt_append_right]
    exact h₂.2 (k - tr₁.length) o u hk

/-- An `EpochFpOk` envelope whose write footprints conflict with neither reads nor writes of any
other wave implies `DrfAlongLockstep`. -/
theorem EpochFpOk.drf {NW W : Nat}
    {WL RL : Fin NW → Nat → Prop} {WH RH : Fin NW → BitVec 64 → Prop}
    {tr : MProg W} {st : BvWorkgroupState NW W}
    (h : EpochFpOk WL RL WH RH tr st)
    (hLds : ∀ u₁ u₂ a, u₁ ≠ u₂ → WL u₁ a → ¬ RL u₂ a ∧ ¬ WL u₂ a)
    (hHbm : ∀ u₁ u₂ a, u₁ ≠ u₂ → WH u₁ a → ¬ RH u₂ a ∧ ¬ WH u₂ a) :
    DrfAlongLockstep tr st := by
  intro k₁ k₂ o₁ o₂ u₁ u₂ hk₁ hk₂ _ hne
  obtain ⟨hWL₁, _, hWH₁, _⟩ := h.2 k₁ o₁ u₁ hk₁
  obtain ⟨hWL₂, hRL₂, hWH₂, hRH₂⟩ := h.2 k₂ o₂ u₂ hk₂
  refine ⟨fun a hw => ?_, fun a hw => ?_⟩
  · obtain ⟨hnR, hnW⟩ := hLds u₁ u₂ a hne (hWL₁ a hw)
    rintro (hr | hw₂)
    · exact hnR (hRL₂ a hr)
    · exact hnW (hWL₂ a hw₂)
  · obtain ⟨hnR, hnW⟩ := hHbm u₁ u₂ a hne (hWH₁ a hw)
    rintro (hr | hw₂)
    · exact hnR (hRH₂ a hr)
    · exact hnW (hWH₂ a hw₂)

/-- Static instruction memory-access classifiers matching `instrFp`. -/
def instrHasLdsW : Cdna3Instr → Bool
  | .dsWrite .. | .bufferLoadLds .. => true
  | _ => false

def instrHasLdsR : Cdna3Instr → Bool
  | .dsRead .. => true
  | _ => false

def instrHasHbmW : Cdna3Instr → Bool
  | .globalStore .. | .bufferStore .. => true
  | _ => false

def instrHasHbmR : Cdna3Instr → Bool
  | .globalLoad .. | .bufferLoad .. | .bufferLoadLds .. => true
  | _ => false

theorem instrFp_no_ldsW {W : Nat} (ins : Cdna3Instr) (h : instrHasLdsW ins = false)
    (p : BvWavePriv W) (a : Nat) : ¬ (instrFp ins p).ldsW a := by
  cases ins <;> simp [instrHasLdsW] at h <;> simp [instrFp, MemFp.empty]

theorem instrFp_no_ldsR {W : Nat} (ins : Cdna3Instr) (h : instrHasLdsR ins = false)
    (p : BvWavePriv W) (a : Nat) : ¬ (instrFp ins p).ldsR a := by
  cases ins <;> simp [instrHasLdsR] at h <;> simp [instrFp, MemFp.empty]

theorem instrFp_no_hbmW {W : Nat} (ins : Cdna3Instr) (h : instrHasHbmW ins = false)
    (p : BvWavePriv W) (a : BitVec 64) : ¬ (instrFp ins p).hbmW a := by
  cases ins <;> simp [instrHasHbmW] at h <;> simp [instrFp, MemFp.empty]

theorem instrFp_no_hbmR {W : Nat} (ins : Cdna3Instr) (h : instrHasHbmR ins = false)
    (p : BvWavePriv W) (a : BitVec 64) : ¬ (instrFp ins p).hbmR a := by
  cases ins <;> simp [instrHasHbmR] at h <;> simp [instrFp, MemFp.empty]

theorem GTrace.no_barrier {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false) : MItem.barrier ∉ tr := by
  induction hT <;> simp_all [GStmt.hasBarrier]

/-- Automatic `EpochFpOk` from static `checkAll` flags when a barrier-free `GStmt` performs no
accesses in the disabled categories (`lw = false → WL = ∅`, `lr = false → RL = ∅`,
`hw = false → WH = ∅`, `hr = false → RH = ∅`). -/
theorem EpochFpOk.of_flags {NW W : Nat} (lw lr hw hr : Bool)
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hC : g.checkAll (fun ins =>
      (lw || !instrHasLdsW ins) && (lr || !instrHasLdsR ins) &&
      (hw || !instrHasHbmW ins) && (hr || !instrHasHbmR ins)) (fun _ => true) = true) :
    EpochFpOk
      (fun _ _ => lw = true) (fun _ _ => lr = true)
      (fun _ _ => hw = true) (fun _ _ => hr = true) tr st := by
  have hNoBar : MItem.barrier ∉ tr := hT.no_barrier hB
  have hOps := hT.ops_checkAll hC
  refine ⟨hNoBar, fun k o u hk => ?_⟩
  have hmem : MItem.op o ∈ tr := List.mem_of_getElem? hk
  rcases hOps o hmem with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hins
    rcases hins with ⟨⟨⟨hLW, hLR⟩, hHW⟩, hHR⟩
    refine ⟨fun a ha => ?_, fun a ha => ?_, fun a ha => ?_, fun a ha => ?_⟩
    · rcases hLW with h1 | h1
      · exact h1
      · exact False.elim (instrFp_no_ldsW ins h1 _ a ha)
    · rcases hLR with h1 | h1
      · exact h1
      · exact False.elim (instrFp_no_ldsR ins h1 _ a ha)
    · rcases hHW with h1 | h1
      · exact h1
      · exact False.elim (instrFp_no_hbmW ins h1 _ a ha)
    · rcases hHR with h1 | h1
      · exact h1
      · exact False.elim (instrFp_no_hbmR ins h1 _ a ha)
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩

/-- Convenience specialization of `roofWgWP_straight_lockRun` for barrier-free straight-line `GStmt`s. -/
theorem roofWgWP_linear_lockRun {NW W : Nat} (hNW : 0 < NW) {s : GStmt}
    (hStr : IsStraightGStmt s = true) (hBar : s.hasBarrier = false)
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (hWP : ∀ {prog : Cdna3Program} {base exitId : Nat}, RoofWgWP prog base exitId s st Q)
    (hDrf : DrfAlongLockstep (straightTrace W s) st) :
    GTrace s st (straightTrace W s) ∧ Q (MProg.lockRun (straightTrace W s) st) := by
  refine roofWgWP_straight_lockRun hNW hStr hWP ?_
  rwa [← straightTrace_eq_stripTrace_of_noBarrier s hStr hBar]

/-- Memory-free `GStmt` envelope (`WL = RL = WH = RH = False`). -/
theorem EpochFpOk.of_noMem {NW W : Nat}
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hC : g.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true) :
    EpochFpOk (fun _ _ => False) (fun _ _ => False) (fun _ _ => False) (fun _ _ => False) tr st := by
  have hF : EpochFpOk (fun _ _ => false = true) (fun _ _ => false = true)
      (fun _ _ => false = true) (fun _ _ => false = true) tr st := by
    refine EpochFpOk.of_flags false false false false hT hB ?_
    refine GStmt.checkAll_mono (fun ins hins => ?_) (fun _ _ => rfl) g hC
    cases ins <;> simp_all [instrTouchesMem, instrHasLdsW, instrHasLdsR, instrHasHbmW, instrHasHbmR]
  exact hF.mono (fun _ _ h => Bool.noConfusion h) (fun _ _ h => Bool.noConfusion h)
    (fun _ _ h => Bool.noConfusion h) (fun _ _ h => Bool.noConfusion h)

/-- Read-only `GStmt` is automatically `DrfAlongLockstep`. -/
theorem DrfAlongLockstep.of_readOnly {NW W : Nat}
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hC : g.checkAll (fun ins => !instrHasLdsW ins && !instrHasHbmW ins) (fun _ => true) = true) :
    DrfAlongLockstep tr st := by
  have hF : EpochFpOk (fun _ _ => false = true) (fun _ _ => true = true)
      (fun _ _ => false = true) (fun _ _ => true = true) tr st := by
    refine EpochFpOk.of_flags false true false true hT hB ?_
    refine GStmt.checkAll_mono (fun ins hins => ?_) (fun _ _ => rfl) g hC
    simp only [Bool.and_eq_true] at hins
    simp [hins.1, hins.2]
  exact hF.drf (fun _ _ _ _ h => Bool.noConfusion h) (fun _ _ _ _ h => Bool.noConfusion h)

def isFramedDsWrite (addrReg : Nat) (P : GWidth → Nat → Bool) : Cdna3Instr → Bool
  | .dsWrite width a _ off => a == addrReg && P width off
  | ins => !instrTouchesMem ins

private theorem isFramedDsWrite_elim (addrReg : Nat) (P : GWidth → Nat → Bool) (ins : Cdna3Instr)
    (h : isFramedDsWrite addrReg P ins = true) :
    (∃ width src off, ins = .dsWrite width addrReg src off ∧ P width off = true) ∨
      instrTouchesMem ins = false := by
  cases ins with
  | dsWrite width a src off =>
      simp only [isFramedDsWrite, Bool.and_eq_true, beq_iff_eq] at h
      exact Or.inl ⟨width, src, off, h.1 ▸ rfl, h.2⟩
  | _ =>
      simp only [isFramedDsWrite, Bool.not_eq_true'] at h
      exact Or.inr h

/-- `EpochFpOk` for a barrier-free `GStmt` whose only memory instructions are `.dsWrite _ addrReg _ off`
and which never modifies `v[addrReg]`. -/
theorem EpochFpOk.dsWrite_frame {NW W : Nat} (addrReg : Nat) (P : GWidth → Nat → Bool)
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hFrame : g.checkAll (fun ins => !instrWritesVgpr ins addrReg) (fun _ => true) = true)
    (hMem : g.checkAll (isFramedDsWrite addrReg P) (fun _ => true) = true) :
    EpochFpOk
      (fun u a => ∃ width off, P width off = true ∧ ∃ l : Fin W, ∃ d, d < width.dwords ∧
        a = ((st.waves u).vgprs l addrReg).toNat + off + 4 * d)
      (fun _ _ => False) (fun _ _ => False) (fun _ _ => False) tr st := by
  have hNoBar : MItem.barrier ∉ tr := hT.no_barrier hB
  have hOps := hT.ops_checkAll hMem
  refine ⟨hNoBar, fun k o u hk => ?_⟩
  rcases hOps o (List.mem_of_getElem? hk) with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · rcases isFramedDsWrite_elim addrReg P ins hins with ⟨width, src, off, rfl, hP⟩ | hnm
    · refine ⟨fun addr ha => ?_, fun _ h => False.elim h,
              fun _ h => False.elim h, fun _ h => False.elim h⟩
      obtain ⟨l, d, hd, hEq⟩ := ha
      rw [hT.lockAt_vgpr_frame addrReg hFrame k u l] at hEq
      exact ⟨width, off, hP, l, d, hd, hEq⟩
    · dsimp only [instrOp]
      rw [instrFp_of_not_touchesMem _ _ hnm]
      exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩

def isDsReadOrGlobalLoadOffsetGe (lo : Nat) : Cdna3Instr → Bool
  | .dsRead _ _ _ off => decide (lo ≤ off)
  | .globalLoad .. => true
  | ins => !instrTouchesMem ins

private theorem isDsReadOrGlobalLoadOffsetGe_elim (lo : Nat) (ins : Cdna3Instr)
    (h : isDsReadOrGlobalLoadOffsetGe lo ins = true) :
    (∃ width vdst addr off, ins = .dsRead width vdst addr off ∧ lo ≤ off) ∨
      (∃ width vdst vaddr saddr off, ins = .globalLoad width vdst vaddr saddr off) ∨
      instrTouchesMem ins = false := by
  cases ins with
  | dsRead width vdst addr off =>
      simp only [isDsReadOrGlobalLoadOffsetGe, decide_eq_true_eq] at h
      exact Or.inl ⟨width, vdst, addr, off, rfl, h⟩
  | globalLoad width vdst vaddr saddr off =>
      exact Or.inr (Or.inl ⟨width, vdst, vaddr, saddr, off, rfl⟩)
  | _ =>
      simp only [isDsReadOrGlobalLoadOffsetGe, Bool.not_eq_true'] at h
      exact Or.inr (Or.inr h)

/-- `EpochFpOk` for a barrier-free `GStmt` whose only memory instructions are `.globalLoad` and
`.dsRead` with static `lo ≤ offset` (so every LDS read address satisfies `lo ≤ a`). -/
theorem EpochFpOk.dsRead_offset_ge {NW W : Nat} (lo : Nat)
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hMem : g.checkAll (isDsReadOrGlobalLoadOffsetGe lo) (fun _ => true) = true) :
    EpochFpOk (fun _ _ => False) (fun _ a => lo ≤ a) (fun _ _ => False) (fun _ _ => True) tr st := by
  have hNoBar : MItem.barrier ∉ tr := hT.no_barrier hB
  have hOps := hT.ops_checkAll hMem
  refine ⟨hNoBar, fun k o u hk => ?_⟩
  rcases hOps o (List.mem_of_getElem? hk) with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · rcases isDsReadOrGlobalLoadOffsetGe_elim lo ins hins with
      ⟨width, vdst, addr, off, rfl, hlo⟩ | ⟨width, vdst, vaddr, saddr, off, rfl⟩ | hnm
    · refine ⟨fun _ h => False.elim h, fun a ha => ?_,
              fun _ h => False.elim h, fun _ _ => trivial⟩
      obtain ⟨l, d, _, rfl⟩ := ha
      omega
    · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ _ => trivial⟩
    · dsimp only [instrOp]
      rw [instrFp_of_not_touchesMem _ _ hnm]
      exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩

def isDsReadV4567OrGlobalLoad (maxOff : Nat) : Cdna3Instr → Bool
  | .dsRead .b128 _ addr off =>
      (addr == 4 || addr == 5 || addr == 6 || addr == 7) && decide (off ≤ maxOff)
  | .globalLoad .. => true
  | ins => !instrTouchesMem ins

private theorem isDsReadV4567OrGlobalLoad_elim (maxOff : Nat) (ins : Cdna3Instr)
    (h : isDsReadV4567OrGlobalLoad maxOff ins = true) :
    (∃ vdst addr off, ins = .dsRead .b128 vdst addr off ∧
        (((addr = 4 ∨ addr = 5) ∨ addr = 6) ∨ addr = 7) ∧ off ≤ maxOff) ∨
      (∃ width vdst vaddr saddr off, ins = .globalLoad width vdst vaddr saddr off) ∨
      instrTouchesMem ins = false := by
  cases ins with
  | dsRead width vdst addr off =>
      cases width with
      | b128 =>
          simp only [isDsReadV4567OrGlobalLoad, Bool.and_eq_true, Bool.or_eq_true,
            beq_iff_eq, decide_eq_true_eq] at h
          exact Or.inl ⟨vdst, addr, off, rfl, h.1, h.2⟩
      | b32 | b64 =>
          simp [isDsReadV4567OrGlobalLoad, instrTouchesMem] at h
  | globalLoad width vdst vaddr saddr off =>
      exact Or.inr (Or.inl ⟨width, vdst, vaddr, saddr, off, rfl⟩)
  | _ =>
      simp only [isDsReadV4567OrGlobalLoad, Bool.not_eq_true'] at h
      exact Or.inr (Or.inr h)

/-- `EpochFpOk` for a barrier-free `GStmt` whose only memory instructions are `.globalLoad` and
`.dsRead .b128` via address registers `v4..v7` with `offset ≤ maxOff`, preserving `v4..v7`. -/
theorem EpochFpOk.dsRead_b128_v4567_lt {NW W : Nat} (maxBase maxOff hi : Nat)
    (hBound : maxBase + maxOff + 12 < hi)
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hF4 : g.checkAll (fun ins => !instrWritesVgpr ins 4) (fun _ => true) = true)
    (hF5 : g.checkAll (fun ins => !instrWritesVgpr ins 5) (fun _ => true) = true)
    (hF6 : g.checkAll (fun ins => !instrWritesVgpr ins 6) (fun _ => true) = true)
    (hF7 : g.checkAll (fun ins => !instrWritesVgpr ins 7) (fun _ => true) = true)
    (hMem : g.checkAll (isDsReadV4567OrGlobalLoad maxOff) (fun _ => true) = true)
    (hV : ∀ (u : Fin NW) (l : Fin W),
      ((st.waves u).vgprs l 4).toNat ≤ maxBase ∧
      ((st.waves u).vgprs l 5).toNat ≤ maxBase ∧
      ((st.waves u).vgprs l 6).toNat ≤ maxBase ∧
      ((st.waves u).vgprs l 7).toNat ≤ maxBase) :
    EpochFpOk (fun _ _ => False) (fun _ a => a < hi) (fun _ _ => False) (fun _ _ => True) tr st := by
  have hNoBar : MItem.barrier ∉ tr := hT.no_barrier hB
  have hOps := hT.ops_checkAll hMem
  refine ⟨hNoBar, fun k o u hk => ?_⟩
  rcases hOps o (List.mem_of_getElem? hk) with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · rcases isDsReadV4567OrGlobalLoad_elim maxOff ins hins with
      ⟨vdst, addr, off, rfl, hAddr, hOff⟩ | ⟨width, vdst, vaddr, saddr, off, rfl⟩ | hnm
    · refine ⟨fun _ h => False.elim h, fun a ha => ?_,
              fun _ h => False.elim h, fun _ _ => trivial⟩
      obtain ⟨l, d, hd, rfl⟩ := ha
      simp only [GWidth.dwords] at hd
      obtain ⟨hv4, hv5, hv6, hv7⟩ := hV u l
      rcases hAddr with ((rfl | rfl) | rfl) | rfl
      · rw [hT.lockAt_vgpr_frame 4 hF4 k u l]; omega
      · rw [hT.lockAt_vgpr_frame 5 hF5 k u l]; omega
      · rw [hT.lockAt_vgpr_frame 6 hF6 k u l]; omega
      · rw [hT.lockAt_vgpr_frame 7 hF7 k u l]; omega
    · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ _ => trivial⟩
    · dsimp only [instrOp]
      rw [instrFp_of_not_touchesMem _ _ hnm]
      exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩

def isFramedGlobalStore (vaddr saddr : Nat) (P : GWidth → Nat → Bool) : Cdna3Instr → Bool
  | .globalStore width _ va sa off => va == vaddr && sa == saddr && P width off
  | ins => !instrTouchesMem ins

private theorem isFramedGlobalStore_elim (vaddr saddr : Nat) (P : GWidth → Nat → Bool)
    (ins : Cdna3Instr) (h : isFramedGlobalStore vaddr saddr P ins = true) :
    (∃ width vsrc off, ins = .globalStore width vsrc vaddr saddr off ∧ P width off = true) ∨
      instrTouchesMem ins = false := by
  cases ins with
  | globalStore width vsrc va sa off =>
      simp only [isFramedGlobalStore, Bool.and_eq_true, beq_iff_eq] at h
      rcases h with ⟨⟨rfl, rfl⟩, hP⟩
      exact Or.inl ⟨width, vsrc, off, rfl, hP⟩
  | _ =>
      simp only [isFramedGlobalStore, Bool.not_eq_true'] at h
      exact Or.inr h

/-- `EpochFpOk` for a barrier-free `GStmt` whose only memory instructions are
`.globalStore width _ vaddr saddr off` and which preserves `v[vaddr]`, `s[saddr]`, `s[saddr + 1]`. -/
theorem EpochFpOk.globalStore_frame {NW W : Nat} (vaddr saddr : Nat) (P : GWidth → Nat → Bool)
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hFV : g.checkAll (fun ins => !instrWritesVgpr ins vaddr) (fun _ => true) = true)
    (hFS0 : g.checkAll (fun ins => !instrWritesSgpr ins saddr) (fun it => it != saddr) = true)
    (hFS1 : g.checkAll (fun ins => !instrWritesSgpr ins (saddr + 1)) (fun it => it != (saddr + 1)) = true)
    (hMem : g.checkAll (isFramedGlobalStore vaddr saddr P) (fun _ => true) = true) :
    EpochFpOk (fun _ _ => False) (fun _ _ => False)
      (fun u a => ∃ width off, P width off = true ∧ ∃ l : Fin W, ∃ d, d < width.dwords ∧
        a = bvAddr64 ((st.waves u).sgprs saddr) ((st.waves u).sgprs (saddr + 1)) +
          BitVec.ofNat 64 off + ((st.waves u).vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d))
      (fun _ _ => False) tr st := by
  have hNoBar : MItem.barrier ∉ tr := hT.no_barrier hB
  have hOps := hT.ops_checkAll hMem
  refine ⟨hNoBar, fun k o u hk => ?_⟩
  rcases hOps o (List.mem_of_getElem? hk) with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · rcases isFramedGlobalStore_elim vaddr saddr P ins hins with ⟨width, vsrc, off, rfl, hP⟩ | hnm
    · refine ⟨fun _ h => False.elim h, fun _ h => False.elim h,
              fun a ha => ?_, fun _ h => False.elim h⟩
      obtain ⟨l, d, hd, hEq⟩ := ha
      rw [hT.lockAt_sgpr_frame saddr hFS0 k u,
          hT.lockAt_sgpr_frame (saddr + 1) hFS1 k u,
          hT.lockAt_vgpr_frame vaddr hFV k u l] at hEq
      exact ⟨width, off, hP, l, d, hd, hEq⟩
    · dsimp only [instrOp]
      rw [instrFp_of_not_touchesMem _ _ hnm]
      exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩

def isFramedGlobalLoadB32 (vaddr : Nat) (Ps : Nat → Bool) : Cdna3Instr → Bool
  | .globalLoad .b32 _ va sa 0 => va == vaddr && Ps sa
  | ins => !instrTouchesMem ins

private theorem isFramedGlobalLoadB32_elim (vaddr : Nat) (Ps : Nat → Bool) (ins : Cdna3Instr)
    (h : isFramedGlobalLoadB32 vaddr Ps ins = true) :
    (∃ vdst sa, ins = .globalLoad .b32 vdst vaddr sa 0 ∧ Ps sa = true) ∨
      instrTouchesMem ins = false := by
  cases ins with
  | globalLoad width vdst va sa off =>
      cases width with
      | b32 =>
          cases off with
          | zero =>
              simp only [isFramedGlobalLoadB32, Bool.and_eq_true, beq_iff_eq] at h
              rcases h with ⟨rfl, hPs⟩
              exact Or.inl ⟨vdst, sa, rfl, hPs⟩
          | succ _ =>
              simp [isFramedGlobalLoadB32, instrTouchesMem] at h
      | b64 | b128 =>
          simp [isFramedGlobalLoadB32, instrTouchesMem] at h
  | _ =>
      simp only [isFramedGlobalLoadB32, Bool.not_eq_true'] at h
      exact Or.inr h

/-- `EpochFpOk` for a barrier-free `GStmt` whose only memory instructions are
`.globalLoad .b32 _ vaddr sa 0` with `Ps sa = true`, preserving `v[vaddr]` and `s[sa], s[sa+1]`. -/
theorem EpochFpOk.globalLoad_b32_frame {NW W : Nat} (vaddr : Nat) (Ps : Nat → Bool)
    {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hFV : g.checkAll (fun ins => !instrWritesVgpr ins vaddr) (fun _ => true) = true)
    (hFS : ∀ sa, Ps sa = true →
      g.checkAll (fun ins => !instrWritesSgpr ins sa) (fun it => it != sa) = true ∧
      g.checkAll (fun ins => !instrWritesSgpr ins (sa + 1)) (fun it => it != (sa + 1)) = true)
    (hMem : g.checkAll (isFramedGlobalLoadB32 vaddr Ps) (fun _ => true) = true) :
    EpochFpOk (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
      (fun u a => ∃ sa, Ps sa = true ∧ ∃ l : Fin W,
        a = bvAddr64 ((st.waves u).sgprs sa) ((st.waves u).sgprs (sa + 1)) +
          ((st.waves u).vgprs l vaddr).zeroExtend 64) tr st := by
  have hNoBar : MItem.barrier ∉ tr := hT.no_barrier hB
  have hOps := hT.ops_checkAll hMem
  refine ⟨hNoBar, fun k o u hk => ?_⟩
  rcases hOps o (List.mem_of_getElem? hk) with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · rcases isFramedGlobalLoadB32_elim vaddr Ps ins hins with ⟨vdst, sa, rfl, hPs⟩ | hnm
    · obtain ⟨hS0, hS1⟩ := hFS sa hPs
      refine ⟨fun _ h => False.elim h, fun _ h => False.elim h,
              fun _ h => False.elim h, fun a ha => ?_⟩
      obtain ⟨l, d, hd, hEq⟩ := ha
      have hd0 : d = 0 := by simpa [GWidth.dwords] using hd
      subst hd0
      rw [hT.lockAt_sgpr_frame sa hS0 k u,
          hT.lockAt_sgpr_frame (sa + 1) hS1 k u,
          hT.lockAt_vgpr_frame vaddr hFV k u l] at hEq
      simp at hEq
      exact ⟨sa, hPs, l, hEq⟩
    · dsimp only [instrOp]
      rw [instrFp_of_not_touchesMem _ _ hnm]
      exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩

/-- **Unconditional barrier composition for `DrfAlongLockstep`**: any DRF trace before a barrier
composes unconditionally with any DRF trace after the barrier. -/
theorem DrfAlongLockstep.append_barrier {NW W : Nat}
    {p₁ p₂ : MProg W} {st : BvWorkgroupState NW W}
    (h₁ : DrfAlongLockstep p₁ st)
    (h₂ : DrfAlongLockstep p₂ (MProg.lockRun p₁ st)) :
    DrfAlongLockstep (p₁ ++ MItem.barrier :: p₂) st := by
  have hEpLt : ∀ k, k < p₁.length →
      MProg.epochOf (p₁ ++ MItem.barrier :: p₂) k ≤ (p₁.filter MItem.isBarrier).length := by
    intro k hk
    unfold MProg.epochOf
    rw [List.take_append_of_le_length (Nat.le_of_lt hk)]
    exact List.Sublist.length_le ((List.take_sublist k p₁).filter _)
  have hEpGt : ∀ j,
      (p₁.filter MItem.isBarrier).length + 1 + MProg.epochOf p₂ j =
        MProg.epochOf (p₁ ++ MItem.barrier :: p₂) (p₁.length + 1 + j) := by
    intro j
    unfold MProg.epochOf
    have hTake : (p₁ ++ MItem.barrier :: p₂).take (p₁.length + 1 + j) =
        p₁ ++ MItem.barrier :: p₂.take j := by
      rw [show p₁.length + 1 + j = p₁.length + (j + 1) by omega, List.take_append,
          List.take_of_length_le (by omega), Nat.add_sub_cancel_left, List.take_succ_cons]
    rw [hTake, List.filter_append, List.filter_cons_of_pos rfl, List.length_append,
        List.length_cons]
    omega
  intro k₁ k₂ o₁ o₂ u₁ u₂ hk₁ hk₂ hEp hne
  have hNe1 : k₁ ≠ p₁.length := by
    rintro rfl
    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hk₁
    simp at hk₁
  have hNe2 : k₂ ≠ p₁.length := by
    rintro rfl
    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hk₂
    simp at hk₂
  by_cases hlt₁ : k₁ < p₁.length
  · by_cases hlt₂ : k₂ < p₁.length
    · rw [List.getElem?_append_left hlt₁] at hk₁
      rw [List.getElem?_append_left hlt₂] at hk₂
      have hEp' : MProg.epochOf p₁ k₁ = MProg.epochOf p₁ k₂ := by
        simpa [MProg.epochOf, List.take_append_of_le_length (Nat.le_of_lt hlt₁),
          List.take_append_of_le_length (Nat.le_of_lt hlt₂)] using hEp
      rw [lockAt_append_left _ _ st (Nat.le_of_lt hlt₁),
          lockAt_append_left _ _ st (Nat.le_of_lt hlt₂)]
      exact h₁ k₁ k₂ o₁ o₂ u₁ u₂ hk₁ hk₂ hEp' hne
    · have hgt₂ : p₁.length + 1 ≤ k₂ := by omega
      have := hEpLt k₁ hlt₁
      have := hEpGt (k₂ - (p₁.length + 1))
      rw [show p₁.length + 1 + (k₂ - (p₁.length + 1)) = k₂ by omega] at this
      omega
  · by_cases hlt₂ : k₂ < p₁.length
    · have hgt₁ : p₁.length + 1 ≤ k₁ := by omega
      have := hEpLt k₂ hlt₂
      have := hEpGt (k₁ - (p₁.length + 1))
      rw [show p₁.length + 1 + (k₁ - (p₁.length + 1)) = k₁ by omega] at this
      omega
    · have hgt₁ : p₁.length + 1 ≤ k₁ := by omega
      have hgt₂ : p₁.length + 1 ≤ k₂ := by omega
      let j₁ := k₁ - (p₁.length + 1)
      let j₂ := k₂ - (p₁.length + 1)
      have hj₁ : k₁ = (p₁ ++ [MItem.barrier]).length + j₁ := by simp [j₁]; omega
      have hj₂ : k₂ = (p₁ ++ [MItem.barrier]).length + j₂ := by simp [j₂]; omega
      have hpEq : p₁ ++ MItem.barrier :: p₂ = (p₁ ++ [MItem.barrier]) ++ p₂ := by simp
      have hk₁' : p₂[j₁]? = some (.op o₁) := by
        rw [hpEq, hj₁, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left] at hk₁
        exact hk₁
      have hk₂' : p₂[j₂]? = some (.op o₂) := by
        rw [hpEq, hj₂, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left] at hk₂
        exact hk₂
      have hEp' : MProg.epochOf p₂ j₁ = MProg.epochOf p₂ j₂ := by
        have e1 := hEpGt j₁
        have e2 := hEpGt j₂
        rw [show p₁.length + 1 + j₁ = k₁ by omega] at e1
        rw [show p₁.length + 1 + j₂ = k₂ by omega] at e2
        omega
      have hRunB : MProg.lockRun (p₁ ++ [MItem.barrier]) st = MProg.lockRun p₁ st := by
        rw [MProg.lockRun_append, MProg.lockRun_barrier]
      rw [hpEq, hj₁, hj₂, lockAt_append_right, lockAt_append_right, hRunB]
      exact h₂ j₁ j₂ o₁ o₂ u₁ u₂ hk₁' hk₂' hEp' hne

end OpLean.High
