/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.CfgAsyncAuto

/-!
# Free-Running Waves on the Fallthrough-Elided CFG (`OpLean.High.CfgAsyncElided`)

`OpLean.High.CfgAsyncAuto` proves the postcondition for every complete free-running run
(`CfgAsyncRun`) of `vk.compiled = compileKernel vk.kernel`. The bytes emitted by the `.co`
certificate, however, encode the fallthrough-elided program
`vk.compiledOptimized = elideFallthrough vk.compiled`, in which a trailing `s_branch next` to the
physically following block is dropped and the wave *falls through* into that block. Under
`CfgAsyncStep`, running off the end of a block halts the wave, so that semantics is the wrong one for
elided code.

* `cfgFtNext`, `CfgFtAsyncStep`, `CfgFtAsyncExec`, `CfgFtAsyncRun`: the free-running semantics with
  hardware sequential-PC fallthrough (the asynchronous, instruction-granular counterpart of
  `execBvFallthroughBlockInstrs` / `BvWgFallthroughExec`);
* `cfgFtAsyncExec_elide_sim`, `cfgFtAsyncRun_elide`, `cfgFtAsyncRun_compileKernel`: every
  fallthrough run of `elideFallthrough prog` is a `CfgAsyncRun` of `prog`, for every program whose
  blocks all end in `s_endpgm` or `s_branch` (in particular every `compileKernel k`, so no
  per-kernel check is needed);
* `lowerHKernel_cfgFtAsync_of_check`, `strongIR_wgMatrix_to_elfCo_opt_cfgFtAsync_sound`: the
  generic and the end-to-end theorems for the elided program;
* `…_cfgFtAsync_refines_hbm_bv`: the eleven hoisted `128×128` GEMM kernels.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. The Semantics
-- ===========================================================================

/-- Where a wave standing at position `p`, past the end of its block (`cfgInstrAt prog p = none`),
continues under sequential-PC fallthrough. Mirrors `execBvFallthroughBlockInstrs` called (as in
`BvFallthroughCfgSteps` / `BvWgFallthroughExec`) with `fallthroughNext? =
prog.blocks[p.1 + 1]?.map (·.id)`: reaching `[]` continues at block `fallthroughNext?`, index `0`,
and halts if there is no next block. A wave in a missing block halts (the lock-step semantics has
no transition from a missing block). -/
def cfgFtNext (prog : Cdna3Program) (p : CfgPos) : Option CfgPos :=
  match prog.blocks[p.1]? with
  | some _ => (prog.blocks[p.1 + 1]?.map (·.id)).map fun nid => (nid, 0)
  | none => none

/-- One step of the asynchronous CFG machine with sequential-PC fallthrough. Identical to
`CfgAsyncStep` except for waves past the end of their block, which continue at `cfgFtNext`.

Correspondence to `BvWgFallthroughExec` / `execBvFallthroughBlockInstrs`, instruction by
instruction for a wave in block `b` with `fallthroughNext? = prog.blocks[b + 1]?.map (·.id)`:
`s_endpgm` halts (`(st, none)`), `s_branch tgt` continues at `(tgt, 0)` (`(st, some tgt)`),
`s_cbranch_scc1/0 tgt` continue at `(tgt, 0)` or the next index according to the wave's `scc`, every
other instruction is executed by `execBvInstr` and continues at the next index, and `[]` continues
at `(fallthroughNext?, 0)` or halts if `fallthroughNext? = none` (`fallThrough`). As in
`CfgAsyncStep`, `s_barrier` (the identity under `execBvInstr`) additionally synchronises all waves. -/
inductive CfgFtAsyncStep {NW W : Nat} (prog : Cdna3Program) :
    CfgAsyncState NW W → CfgAsyncState NW W → Prop where
  /-- Wave `w` executes the instruction at its position (not a barrier) on its own view of the
  workgroup and moves to the control successor, using its own condition flag. -/
  | wave (s : CfgAsyncState NW W) (w : Fin NW) (p : CfgPos) (ins : Cdna3Instr) :
      s.pos w = some p → cfgInstrAt prog p = some ins → ins ≠ .sBarrier →
      CfgFtAsyncStep prog s
        { wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
          pos := fun u => if u = w then
              cfgSucc p ins (execBvInstr ins (waveView s.wg w)).scc
            else s.pos u }
  /-- Wave `w` is past the end of its block: it falls through to the next physical block
  (`cfgFtNext`), or halts if there is none (or its block is missing). -/
  | fallThrough (s : CfgAsyncState NW W) (w : Fin NW) (p : CfgPos) :
      s.pos w = some p → cfgInstrAt prog p = none →
      CfgFtAsyncStep prog s { s with pos := fun u => if u = w then cfgFtNext prog p else s.pos u }
  /-- Every running wave stands at an `s_barrier` (and at least one wave is running; halted waves
  count as arrived, matching AMDGPU hardware); all running waves pass it together. -/
  | barrier (s : CfgAsyncState NW W) :
      (∀ w p, s.pos w = some p → cfgInstrAt prog p = some .sBarrier) →
      (∃ w, s.pos w ≠ none) →
      CfgFtAsyncStep prog s { s with pos := fun w => (s.pos w).map fun p => (p.1, p.2 + 1) }

/-- Reflexive-transitive closure of `CfgFtAsyncStep`. -/
inductive CfgFtAsyncExec {NW W : Nat} (prog : Cdna3Program) :
    CfgAsyncState NW W → CfgAsyncState NW W → Prop where
  | refl (s : CfgAsyncState NW W) : CfgFtAsyncExec prog s s
  | step {s₁ s₂ s₃ : CfgAsyncState NW W} :
      CfgFtAsyncStep prog s₁ s₂ → CfgFtAsyncExec prog s₂ s₃ → CfgFtAsyncExec prog s₁ s₃

/-- A complete asynchronous fallthrough run of `prog` from workgroup state `st₀`: every wave starts
at block `0`, index `0`, and every wave has halted at the end. -/
def CfgFtAsyncRun {NW W : Nat} (prog : Cdna3Program) (st₀ stF : BvWorkgroupState NW W) : Prop :=
  CfgFtAsyncExec prog ⟨st₀, fun _ => some (0, 0)⟩ ⟨stF, fun _ => none⟩

-- ===========================================================================
-- 2. Structural Lemmas
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem dropTrailingBranch_cases (nid : Nat) : ∀ l : List Cdna3Instr,
    dropTrailingBranch nid l = l ∨ l = dropTrailingBranch nid l ++ [.sBranch nid]
  | [] => Or.inl rfl
  | [x] => by
      by_cases hx : ∃ tgt, x = .sBranch tgt
      · obtain ⟨tgt, rfl⟩ := hx
        by_cases h : tgt = nid
        · subst h; right; simp [dropTrailingBranch]
        · left; simp [dropTrailingBranch, h]
      · left
        cases x <;> simp_all [dropTrailingBranch]
  | x :: y :: rest => by
      have e : dropTrailingBranch nid (x :: y :: rest) = x :: dropTrailingBranch nid (y :: rest) := by
        simp only [dropTrailingBranch]
      rw [e]
      rcases dropTrailingBranch_cases nid (y :: rest) with h | h
      · left; rw [h]
      · right; rw [List.cons_append, ← h]

omit [OpLean.Lang.HwFp] in
theorem dropTrailingBranch_getElem?_some {nid i : Nat} {x : Cdna3Instr} {l : List Cdna3Instr}
    (h : (dropTrailingBranch nid l)[i]? = some x) : l[i]? = some x := by
  rcases dropTrailingBranch_cases nid l with e | e
  · rwa [e] at h
  · have hi : i < (dropTrailingBranch nid l).length := (List.getElem?_eq_some_iff.1 h).1
    calc l[i]? = (dropTrailingBranch nid l ++ [.sBranch nid])[i]? := congrArg (·[i]?) e
      _ = some x := by rw [List.getElem?_append_left hi]; exact h

omit [OpLean.Lang.HwFp] in
theorem dropTrailingBranch_getElem?_none {nid i : Nat} {x : Cdna3Instr} {l : List Cdna3Instr}
    (h₁ : l[i]? = some x) (h₂ : (dropTrailingBranch nid l)[i]? = none) : x = .sBranch nid := by
  rcases dropTrailingBranch_cases nid l with e | e
  · rw [e, h₁] at h₂; cases h₂
  · have hle : (dropTrailingBranch nid l).length ≤ i := List.getElem?_eq_none_iff.1 h₂
    have h₃ : (dropTrailingBranch nid l ++ [.sBranch nid])[i]? = some x := by
      rw [← e]; exact h₁
    rw [List.getElem?_append_right hle] at h₃
    by_cases hz : i - (dropTrailingBranch nid l).length = 0
    · rw [hz] at h₃; simpa using h₃.symm
    · obtain ⟨j, hj⟩ := Nat.exists_eq_succ_of_ne_zero hz
      rw [hj] at h₃; simp at h₃

omit [OpLean.Lang.HwFp] in
theorem endsInTermOrBranch_singleton {a : Cdna3Instr} (hE : EndsInTermOrBranch [a]) :
    a = .sEndpgm ∨ ∃ t, a = .sBranch t := by
  cases a <;> first | exact Or.inl rfl | exact Or.inr ⟨_, rfl⟩ | exact (hE : False).elim

omit [OpLean.Lang.HwFp] in
theorem endsInTermOrBranch_ne_nil {l : List Cdna3Instr} (hE : EndsInTermOrBranch l) : l ≠ [] := by
  rintro rfl; exact hE

omit [OpLean.Lang.HwFp] in
theorem endsInTermOrBranch_succ_isSome :
    ∀ {l : List Cdna3Instr} {i : Nat} {x : Cdna3Instr}, EndsInTermOrBranch l → l[i]? = some x →
      x ≠ .sEndpgm → (∀ t, x ≠ .sBranch t) → (l[i + 1]?).isSome = true
  | [], _, _, _, h, _, _ => by simp at h
  | [a], 0, x, hE, h, h1, h2 => by
      have hx : a = x := by simpa using h
      subst hx
      rcases endsInTermOrBranch_singleton hE with rfl | ⟨t, rfl⟩
      · exact absurd rfl h1
      · exact absurd rfl (h2 t)
  | [_], _ + 1, _, _, h, _, _ => by simp at h
  | _ :: _ :: _, 0, _, _, _, _, _ => by simp
  | _ :: b :: rest, i + 1, _, hE, h, h1, h2 => by
      have hE' : EndsInTermOrBranch (b :: rest) := by simpa [EndsInTermOrBranch] using hE
      have := endsInTermOrBranch_succ_isSome (l := b :: rest) (i := i) hE' (by simpa using h) h1 h2
      simpa using this

/-- A position at which a wave of `prog` can stand: its block is missing (the wave will halt) or it
holds an instruction. -/
def CfgGoodPos (prog : Cdna3Program) (p : CfgPos) : Prop :=
  prog.blocks[p.1]? = none ∨ (cfgInstrAt prog p).isSome = true

section Good

variable {prog : Cdna3Program} (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs)
include hT

omit [OpLean.Lang.HwFp] in
theorem cfgGoodPos_target (t : Nat) : CfgGoodPos prog (t, 0) := by
  cases hb : prog.blocks[t]? with
  | none => exact Or.inl hb
  | some blk =>
    right
    have hne := endsInTermOrBranch_ne_nil (hT blk (List.mem_of_getElem? hb))
    simp only [cfgInstrAt, hb]
    cases hl : blk.instrs with
    | nil => exact absurd hl hne
    | cons a r => simp

omit [OpLean.Lang.HwFp] in
theorem cfgGoodPos_next {p : CfgPos} {ins : Cdna3Instr} (h : cfgInstrAt prog p = some ins)
    (h1 : ins ≠ .sEndpgm) (h2 : ∀ t, ins ≠ .sBranch t) : CfgGoodPos prog (p.1, p.2 + 1) := by
  unfold cfgInstrAt at h
  split at h
  · rename_i blk hb
    right
    simp only [cfgInstrAt, hb]
    exact endsInTermOrBranch_succ_isSome (hT blk (List.mem_of_getElem? hb)) h h1 h2
  · cases h

omit hT in
omit [OpLean.Lang.HwFp] in
theorem cfgSucc_cases {p q : CfgPos} {ins : Cdna3Instr} {b : Bool} (h : cfgSucc p ins b = some q) :
    q = (p.1, p.2 + 1) ∨ ∃ t, q = (t, 0) := by
  unfold cfgSucc at h
  split at h
  · cases h
  · exact Or.inr ⟨_, (Option.some.inj h).symm⟩
  · split at h
    · exact Or.inr ⟨_, (Option.some.inj h).symm⟩
    · exact Or.inl (Option.some.inj h).symm
  · split at h
    · exact Or.inr ⟨_, (Option.some.inj h).symm⟩
    · exact Or.inl (Option.some.inj h).symm
  · exact Or.inl (Option.some.inj h).symm

theorem cfgGoodPos_succ {p q : CfgPos} {ins : Cdna3Instr} {b : Bool}
    (h : cfgInstrAt prog p = some ins) (hq : cfgSucc p ins b = some q) : CfgGoodPos prog q := by
  by_cases hE : ins = .sEndpgm
  · subst hE; simp [cfgSucc] at hq
  by_cases hB : ∃ t, ins = .sBranch t
  · obtain ⟨t, rfl⟩ := hB
    simp only [cfgSucc, Option.some.injEq] at hq
    subst hq
    exact cfgGoodPos_target hT t
  rcases cfgSucc_cases hq with rfl | ⟨t, rfl⟩
  · exact cfgGoodPos_next hT h hE (fun t ht => hB ⟨t, ht⟩)
  · exact cfgGoodPos_target hT t

end Good

omit [OpLean.Lang.HwFp] in
theorem elideFallthroughBlock_id (n : Option Nat) (b : Cdna3Block) :
    (elideFallthroughBlock n b).id = b.id := by
  cases n <;> rfl

omit [OpLean.Lang.HwFp] in
theorem elideFallthrough_blocks_getElem? (prog : Cdna3Program) (b : Nat) :
    (elideFallthrough prog).blocks[b]? =
      (prog.blocks[b]?).map (elideFallthroughBlock (prog.blocks[b + 1]?.map (·.id))) := by
  show (elideFallthroughBlocks prog.blocks)[b]? = _
  rw [elideFallthroughBlocks_getElem?]
  cases prog.blocks[b]? <;> rfl

omit [OpLean.Lang.HwFp] in
theorem elideFallthrough_cfgInstrAt_some {prog : Cdna3Program} {p : CfgPos} {ins : Cdna3Instr}
    (h : cfgInstrAt (elideFallthrough prog) p = some ins) : cfgInstrAt prog p = some ins := by
  unfold cfgInstrAt at h ⊢
  rw [elideFallthrough_blocks_getElem?] at h
  cases hb : prog.blocks[p.1]? with
  | none => rw [hb] at h; cases h
  | some blk =>
    rw [hb] at h
    simp only [Option.map_some] at h ⊢
    cases hn : prog.blocks[p.1 + 1]?.map (·.id) with
    | none => rw [hn] at h; exact h
    | some nid =>
      rw [hn] at h
      exact dropTrailingBranch_getElem?_some h

omit [OpLean.Lang.HwFp] in
theorem elideFallthrough_fallThrough {prog : Cdna3Program} {p : CfgPos} {blk : Cdna3Block}
    {x : Cdna3Instr} (hb : prog.blocks[p.1]? = some blk) (hx : cfgInstrAt prog p = some x)
    (hn : cfgInstrAt (elideFallthrough prog) p = none) :
    ∃ nid, x = .sBranch nid ∧ cfgFtNext (elideFallthrough prog) p = some (nid, 0) := by
  have hx' : blk.instrs[p.2]? = some x := by
    simpa only [cfgInstrAt, hb] using hx
  have hn' : (elideFallthroughBlock (prog.blocks[p.1 + 1]?.map (·.id)) blk).instrs[p.2]? = none := by
    simpa only [cfgInstrAt, elideFallthrough_blocks_getElem?, hb, Option.map_some] using hn
  cases hnx : prog.blocks[p.1 + 1]? with
  | none =>
    rw [hnx] at hn'
    simp only [Option.map_none, elideFallthroughBlock] at hn'
    rw [hx'] at hn'; cases hn'
  | some nb =>
    rw [hnx] at hn'
    simp only [Option.map_some, elideFallthroughBlock] at hn'
    refine ⟨nb.id, dropTrailingBranch_getElem?_none hx' hn', ?_⟩
    simp [cfgFtNext, elideFallthrough_blocks_getElem?, hb, hnx, elideFallthroughBlock_id]

omit [OpLean.Lang.HwFp] in
theorem applyWaveResult_waveView_self {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    applyWaveResult st w (waveView st w) = st := by
  cases st with
  | mk hbm lds kernarg waves =>
    unfold applyWaveResult
    congr 1
    funext u
    split
    · rename_i hu; subst hu; exact privOfWaveState_waveView _ u
    · rfl

-- ===========================================================================
-- 3. Simulation
-- ===========================================================================

/-- Every wave of `s` stands at a good position of `prog`. -/
def CfgAsyncState.Good {NW W : Nat} (prog : Cdna3Program) (s : CfgAsyncState NW W) : Prop :=
  ∀ w p, s.pos w = some p → CfgGoodPos prog p

theorem cfgFtAsyncStep_elide_sim {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {s s' : CfgAsyncState NW W}
    (h : CfgFtAsyncStep (elideFallthrough prog) s s') (hG : s.Good prog) :
    CfgAsyncStep prog s s' ∧ s'.Good prog := by
  cases h with
  | wave w p ins hp hins hnb =>
    have hins' := elideFallthrough_cfgInstrAt_some hins
    refine ⟨.wave s w p ins hp hins' hnb, ?_⟩
    intro u q hq
    simp only at hq
    split at hq
    · exact cfgGoodPos_succ hT hins' hq
    · exact hG u q hq
  | fallThrough w p hp hnone =>
    cases hb : prog.blocks[p.1]? with
    | none =>
      have hFt : cfgFtNext (elideFallthrough prog) p = none := by
        simp [cfgFtNext, elideFallthrough_blocks_getElem?, hb]
      have hnone' : cfgInstrAt prog p = none := by simp [cfgInstrAt, hb]
      rw [hFt]
      refine ⟨.fallOff s w p hp hnone', ?_⟩
      intro u q hq
      simp only at hq
      split at hq
      · cases hq
      · exact hG u q hq
    | some blk =>
      rcases hG w p hp with hb' | hs
      · rw [hb] at hb'; cases hb'
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.1 hs
      obtain ⟨nid, rfl, hFt⟩ := elideFallthrough_fallThrough hb hx hnone
      rw [hFt]
      have e : ({ wg := applyWaveResult s.wg w (execBvInstr (.sBranch nid) (waveView s.wg w))
                  pos := fun u => if u = w then
                    cfgSucc p (.sBranch nid) (execBvInstr (.sBranch nid) (waveView s.wg w)).scc
                  else s.pos u } : CfgAsyncState NW W) =
          { s with pos := fun u => if u = w then some (nid, 0) else s.pos u } := by
        show ({ wg := applyWaveResult s.wg w (waveView s.wg w)
                pos := fun u => if u = w then some (nid, 0) else s.pos u } : CfgAsyncState NW W) = _
        rw [applyWaveResult_waveView_self]
      refine ⟨e ▸ CfgAsyncStep.wave s w p _ hp hx (by intro h; cases h), ?_⟩
      intro u q hq
      simp only at hq
      split at hq
      · cases hq; exact cfgGoodPos_target hT nid
      · exact hG u q hq
  | barrier hbar hexist =>
    have hbar' : ∀ w p, s.pos w = some p → cfgInstrAt prog p = some .sBarrier :=
      fun w p hp => elideFallthrough_cfgInstrAt_some (hbar w p hp)
    refine ⟨.barrier s hbar' hexist, ?_⟩
    intro u q hq
    cases hpu : s.pos u with
    | none => simp [hpu] at hq
    | some pu =>
      simp only [hpu, Option.map_some, Option.some.injEq] at hq
      subst hq
      exact cfgGoodPos_next hT (hbar' u pu hpu) (by intro h; cases h) (fun t h => by cases h)

/-- **Simulation.** For a program whose blocks all end in `s_endpgm` or `s_branch`, every
fallthrough execution of the elided program from a state whose waves stand at good positions is a
`CfgAsyncExec` of the original program between the same states: positions coincide, and where the
elided program falls through after a dropped `s_branch next`, the original executes that
`s_branch` (the identity on the workgroup state) and moves to `(next, 0)`. -/
theorem cfgFtAsyncExec_elide_sim {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {s t : CfgAsyncState NW W}
    (h : CfgFtAsyncExec (elideFallthrough prog) s t) (hG : s.Good prog) :
    CfgAsyncExec prog s t := by
  induction h with
  | refl s => exact .refl s
  | step hs _ ih =>
    obtain ⟨hs', hG'⟩ := cfgFtAsyncStep_elide_sim hT hs hG
    exact .step hs' (ih hG')

/-- **Complete runs.** Every complete fallthrough run of `elideFallthrough prog` is a complete
`CfgAsyncRun` of `prog`, for every program whose blocks all end in `s_endpgm` or `s_branch`. -/
theorem cfgFtAsyncRun_elide {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {st₀ stF : BvWorkgroupState NW W}
    (h : CfgFtAsyncRun (elideFallthrough prog) st₀ stF) : CfgAsyncRun prog st₀ stF :=
  cfgFtAsyncExec_elide_sim hT h fun _ p hp => by
    obtain rfl : ((0, 0) : CfgPos) = p := Option.some.inj hp
    exact cfgGoodPos_target hT 0

/-- **Complete runs of compiled kernels.** Every complete fallthrough run of
`elideFallthrough (compileKernel k)` (= `vk.compiledOptimized` for `vk.kernel = k`) is a complete
`CfgAsyncRun` of `compileKernel k` (= `vk.compiled`). -/
theorem cfgFtAsyncRun_compileKernel {NW W : Nat} (k : GKernel) {st₀ stF : BvWorkgroupState NW W}
    (h : CfgFtAsyncRun (elideFallthrough (compileKernel k)) st₀ stF) :
    CfgAsyncRun (compileKernel k) st₀ stF :=
  cfgFtAsyncRun_elide (compileKernel_contiguous_and_terminated k).2 h

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 4. Generic and End-to-End Theorems
-- ===========================================================================


variable [OpLean.Lang.HwFp]

/-- **Free-running fallthrough correctness from one check.** As `lowerHKernel_cfgAsync_of_check`,
for every complete free-running run with sequential-PC fallthrough (`CfgFtAsyncRun`) of the
fallthrough-elided compiled program `elideFallthrough (compileKernel (lowerHKernel hk))`. -/
theorem lowerHKernel_cfgFtAsync_of_check {hk : HKernel} {NW : Nat}
    (hC : hk.cfgAsyncCheck NW = true)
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel hk)))
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF :=
  fun stF hRun => lowerHKernel_cfgAsync_of_check hC ptrs u32s wgX wgY hBounds kernarg hka hbmInit
    wgZ hExecWP stF (cfgFtAsyncRun_compileKernel _ hRun)

/-- **Vertical soundness with free-running waves on the fallthrough-elided CFG.** The
conclusion of `strongIR_wgMatrix_to_elfCo_opt_sound` (the `.co` certificate and the lock-step
execution of `vk.compiledOptimized`) together with: every complete free-running fallthrough run of
`vk.compiledOptimized` — the program that certificate encodes (the input of the gfx11 emission
stage; the written binary is `vk.emitted`, linked by `VerifiedKernel.emitted_bvWgExec_iff`) —
satisfies `Q`. -/
theorem strongIR_wgMatrix_to_elfCo_opt_cfgFtAsync_sound {NW : Nat} (hk : HKernel)
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hEnc : checkProgramEncodeBool vk.compiledOptimized = true)
    (hKa32 : vk.compiledOptimized.abi.kernargBytes < 2 ^ 32)
    (hC : hk.cfgAsyncCheck NW = true)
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
    (∃ (cert : VerticalElfCoCertOptimized vk noteBytes) (stF : BvWorkgroupState NW 32),
      BvWgFallthroughExec vk.compiledOptimized
        (abiInitBvWorkgroupState NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgMatrixState NW,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (stF.waves w).vgprs l r = hstF.vregs w l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.desc.rsrc2 = 2) ∧
    (∀ stF : BvWorkgroupState NW 32,
      CfgFtAsyncRun vk.compiledOptimized
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF) := by
  obtain ⟨h₁, h₂⟩ := strongIR_wgMatrix_to_elfCo_opt_cfgAsync_sound hk vk noteBytes hVk hwf hEnc
    hKa32 hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBounds hExecWP
  exact ⟨h₁, fun stF hRun => h₂ stF (cfgFtAsyncRun_compileKernel vk.kernel hRun)⟩

/-- Transfers a free-running statement about `compileKernel k` to the fallthrough-elided program
`elideFallthrough (compileKernel k)`. -/
theorem cfgFtAsync_of_cfgAsync {NW W : Nat} {k : GKernel} {st₀ : BvWorkgroupState NW W}
    {P : BvWorkgroupState NW W → Prop}
    (h : ∀ stF, CfgAsyncRun (compileKernel k) st₀ stF → P stF) :
    ∀ stF, CfgFtAsyncRun (elideFallthrough (compileKernel k)) st₀ stF → P stF :=
  fun stF hRun => h stF (cfgFtAsyncRun_compileKernel k hRun)

-- ===========================================================================
-- 5. Per-Kernel Instances (the kernels of `GemmAsync` and `GemmEpilogueAsync`)
-- ===========================================================================

open OpLean.High.Examples

set_option maxHeartbeats 800000 in
/-- `gemm128Ablation2x4Hoisted1Deep_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem gemm128Ablation2x4Hoisted1Deep_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel gemm128Ablation2x4Hoisted1DeepHK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig gemm128Ablation2x4Hoisted1DeepHK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  cfgFtAsync_of_cfgAsync
    (gemm128Ablation2x4Hoisted1Deep_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128FastRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128FastRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128FastRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128ReluRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128ReluRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ReluRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ReluRdna3HK) hbmInit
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
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128ReluRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128ScaleRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128ScaleRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleRdna3HK) hbmInit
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
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128ScaleRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128BiasAddRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128BiasAddRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128BiasAddRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128BiasAddRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128BiasAddRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128ScaleReluRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleReluRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleReluRdna3HK) hbmInit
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
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128ScaleReluRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128AffineRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128AffineRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128AffineRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128AffineReluRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128AffineReluRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineReluRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineReluRdna3HK) hbmInit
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
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128AffineReluRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128Exp2Rdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128Exp2Rdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128Exp2Rdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128Exp2Rdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128Exp2Rdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128SquareRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128SquareRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128SquareRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128SquareRdna3HK) hbmInit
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
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128SquareRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

set_option maxHeartbeats 800000 in
/-- `multiWaveWmmaGemm128ClampLowRdna3_cfgAsync_refines_hbm_bv` for the fallthrough-elided program `compiledOptimized`
(`vk.compiledOptimized`) under free-running sequential-PC fallthrough (`CfgFtAsyncRun`). -/
theorem multiWaveWmmaGemm128ClampLowRdna3_cfgFtAsync_refines_hbm_bv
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
      CfgFtAsyncRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ClampLowRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ClampLowRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3) 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  cfgFtAsync_of_cfgAsync
    (multiWaveWmmaGemm128ClampLowRdna3_cfgAsync_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)

end OpLean.High
