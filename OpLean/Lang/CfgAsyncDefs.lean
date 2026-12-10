/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.AsyncMachineDefs

/-!
# Free-Running Waves on the Compiled Control-Flow Graph: Definitions
(`OpLean.Lang.CfgAsyncDefs`)

An instruction-granular asynchronous semantics of a compiled program (`Cdna3Program`): every wave
has its own position `(block, index)` in the CFG, fetches the instruction there, and decides
branches by its *own* `scc`. A wave executes any instruction other than `s_barrier` on its own;
`s_barrier` is passed only when every wave stands at an `s_barrier`. A wave halts at `s_endpgm`
or when it runs off the end of a block (as `execBvBlockInstrs` does).

The lock-step counterpart `LockWalk` executes the same CFG one instruction at a time for all waves
together, following the (uniform) condition flag; its instruction list, read as a machine trace by
`cfgItem`, is the trace whose asynchronous executions the reduction theorem talks about.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

/-- A position in the CFG: block id and index of the next instruction in that block. -/
abbrev CfgPos := Nat × Nat

/-- The instruction at a position, if the block exists and the index is in range. -/
def cfgInstrAt (prog : Cdna3Program) (p : CfgPos) : Option Cdna3Instr :=
  match prog.blocks[p.1]? with
  | some blk => blk.instrs[p.2]?
  | none => none

/-- Control successor of the instruction `ins` at position `p`, given the acting wave's condition
flag (after the instruction; control instructions do not change it). `none` means halted. -/
def cfgSucc (p : CfgPos) (ins : Cdna3Instr) (scc : Bool) : Option CfgPos :=
  match ins with
  | .sEndpgm => none
  | .sBranch tgt => some (tgt, 0)
  | .sCbranchScc1 tgt => if scc then some (tgt, 0) else some (p.1, p.2 + 1)
  | .sCbranchScc0 tgt => if !scc then some (tgt, 0) else some (p.1, p.2 + 1)
  | _ => some (p.1, p.2 + 1)

/-- An instruction as an item of a machine trace: `s_barrier` is a barrier, every other
instruction (control instructions included, which `execBvInstr` treats as the identity) is the
operation `instrOp ins`. -/
def cfgItem {W : Nat} (ins : Cdna3Instr) : MItem W :=
  match ins with
  | .sBarrier => .barrier
  | _ => .op (instrOp ins)

/-- State of the asynchronous CFG machine: the workgroup state and, per wave, its position
(`none` = halted). -/
structure CfgAsyncState (NW W : Nat) where
  wg : BvWorkgroupState NW W
  pos : Fin NW → Option CfgPos

/-- One step of the asynchronous CFG machine. -/
inductive CfgAsyncStep {NW W : Nat} (prog : Cdna3Program) :
    CfgAsyncState NW W → CfgAsyncState NW W → Prop where
  /-- Wave `w` executes the instruction at its position (not a barrier) on its own view of the
  workgroup and moves to the control successor, using its own condition flag. -/
  | wave (s : CfgAsyncState NW W) (w : Fin NW) (p : CfgPos) (ins : Cdna3Instr) :
      s.pos w = some p → cfgInstrAt prog p = some ins → ins ≠ .sBarrier →
      CfgAsyncStep prog s
        { wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
          pos := fun u => if u = w then
              cfgSucc p ins (execBvInstr ins (waveView s.wg w)).scc
            else s.pos u }
  /-- Wave `w` runs off the end of its block (or into a missing block) and halts. -/
  | fallOff (s : CfgAsyncState NW W) (w : Fin NW) (p : CfgPos) :
      s.pos w = some p → cfgInstrAt prog p = none →
      CfgAsyncStep prog s { s with pos := fun u => if u = w then none else s.pos u }
  /-- Every running wave stands at an `s_barrier` (and at least one wave is running; halted waves
  count as arrived, matching AMDGPU hardware); all running waves pass it together. -/
  | barrier (s : CfgAsyncState NW W) :
      (∀ w p, s.pos w = some p → cfgInstrAt prog p = some .sBarrier) →
      (∃ w, s.pos w ≠ none) →
      CfgAsyncStep prog s { s with pos := fun w => (s.pos w).map fun p => (p.1, p.2 + 1) }

/-- Reflexive-transitive closure of `CfgAsyncStep`. -/
inductive CfgAsyncExec {NW W : Nat} (prog : Cdna3Program) :
    CfgAsyncState NW W → CfgAsyncState NW W → Prop where
  | refl (s : CfgAsyncState NW W) : CfgAsyncExec prog s s
  | step {s₁ s₂ s₃ : CfgAsyncState NW W} :
      CfgAsyncStep prog s₁ s₂ → CfgAsyncExec prog s₂ s₃ → CfgAsyncExec prog s₁ s₃

/-- A complete asynchronous run of `prog` from workgroup state `st₀`: every wave starts at block
`0`, index `0`, and every wave has halted at the end. -/
def CfgAsyncRun {NW W : Nat} (prog : Cdna3Program) (st₀ stF : BvWorkgroupState NW W) : Prop :=
  CfgAsyncExec prog ⟨st₀, fun _ => some (0, 0)⟩ ⟨stF, fun _ => none⟩

/-- Lock-step walk of the CFG from position `pos` and workgroup state `st`: all waves execute the
next instruction together (`MProg.lockRun [cfgItem ins]`), and the walk follows the condition flag
`b`, which every wave holds after the instruction. The list is the walked instruction sequence;
the walk ends when the position is halted or holds no instruction. -/
inductive LockWalk {NW W : Nat} (prog : Cdna3Program) :
    Option CfgPos → BvWorkgroupState NW W → List Cdna3Instr → Prop where
  | halted (st : BvWorkgroupState NW W) : LockWalk prog none st []
  | fallOff (p : CfgPos) (st : BvWorkgroupState NW W) :
      cfgInstrAt prog p = none → LockWalk prog (some p) st []
  | step (p : CfgPos) (ins : Cdna3Instr) (b : Bool) (st : BvWorkgroupState NW W)
      {σ : List Cdna3Instr} :
      cfgInstrAt prog p = some ins →
      (∀ w : Fin NW, ((MProg.lockRun [cfgItem ins] st).waves w).scc = b) →
      LockWalk prog (cfgSucc p ins b) (MProg.lockRun [cfgItem ins] st) σ →
      LockWalk prog (some p) st (ins :: σ)

/-- Lock-step walk from position `p` to position `q` (a finite prefix of a `LockWalk`): `σ` is the
instruction sequence executed in between, and `st'` the state reached at `q`. -/
inductive LockPath {NW W : Nat} (prog : Cdna3Program) :
    CfgPos → BvWorkgroupState NW W → List Cdna3Instr → CfgPos → BvWorkgroupState NW W → Prop where
  | refl (p : CfgPos) (st : BvWorkgroupState NW W) : LockPath prog p st [] p st
  | step (p q : CfgPos) (ins : Cdna3Instr) (b : Bool) (p' : CfgPos)
      (st st' : BvWorkgroupState NW W) {σ : List Cdna3Instr} :
      cfgInstrAt prog p = some ins →
      (∀ w : Fin NW, ((MProg.lockRun [cfgItem ins] st).waves w).scc = b) →
      cfgSucc p ins b = some p' →
      LockPath prog p' (MProg.lockRun [cfgItem ins] st) σ q st' →
      LockPath prog p st (ins :: σ) q st'

end OpLean.Lang
