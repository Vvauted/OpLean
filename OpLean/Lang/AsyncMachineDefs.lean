/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BarrierReduction

/-!
# Asynchronous Execution of Machine-Instruction Traces: Definitions (`OpLean.Lang.AsyncMachineDefs`)

`BarrierReduction` reduces asynchronous wave interleavings to lock-step execution for abstract
operations with *static* footprints. Real instructions address memory through registers, so their
footprints depend on the acting wave's private state. This file sets up the machine-level version:

* `MemFp`: a shared-memory footprint (LDS and global memory, reads and writes).
* `WaveOp`: a single-wave step function together with a footprint that is a function of the acting
  wave's private registers; `WaveOp.Local` is its locality contract.
* `instrOp ins`: the operation of a real instruction, with step `execBvInstr ins` and the footprint
  `instrFp ins` read off the instruction's operands.
* `MProg`: a straight-line trace of operations and barriers, executed asynchronously through
  `BvWgAsyncExec` (per-wave program counters; a barrier is passed only when all waves reach it).
* `DrfAlongLockstep`: within every barrier-free segment, the footprints of distinct waves do not
  conflict, where each footprint is evaluated at the state the *lock-step* run has at that point.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

/-- A shared-memory footprint: LDS and global-memory (HBM) addresses read and written. -/
structure MemFp where
  ldsR : Nat → Prop
  ldsW : Nat → Prop
  hbmR : BitVec 64 → Prop
  hbmW : BitVec 64 → Prop

/-- The empty footprint of an operation that touches only wave-private state. -/
def MemFp.empty : MemFp where
  ldsR _ := False
  ldsW _ := False
  hbmR _ := False
  hbmW _ := False

/-- A single-wave machine operation: a step on the wave's view of the workgroup, and a footprint
that depends only on the acting wave's private registers. -/
structure WaveOp (W : Nat) where
  step : BvWaveState W → BvWaveState W
  fp : BvWavePriv W → MemFp

/-- Locality contract of a `WaveOp`: kernel arguments are read-only, shared memory changes only
inside the write footprint, and the wave's new private state and the values it writes depend only
on its private state, the kernel arguments, and shared memory inside the read footprint. -/
structure WaveOp.Local {W : Nat} (op : WaveOp W) : Prop where
  kernarg : ∀ v, (op.step v).kernarg = v.kernarg
  lds_frame : ∀ v a, ¬ (op.fp (privOfWaveState v)).ldsW a → (op.step v).lds a = v.lds a
  hbm_frame : ∀ v a, ¬ (op.fp (privOfWaveState v)).hbmW a → (op.step v).hbm a = v.hbm a
  dep : ∀ v₁ v₂, privOfWaveState v₁ = privOfWaveState v₂ → v₁.kernarg = v₂.kernarg →
    (∀ a, (op.fp (privOfWaveState v₁)).ldsR a → v₁.lds a = v₂.lds a) →
    (∀ a, (op.fp (privOfWaveState v₁)).hbmR a → v₁.hbm a = v₂.hbm a) →
    privOfWaveState (op.step v₁) = privOfWaveState (op.step v₂) ∧
    (∀ a, (op.fp (privOfWaveState v₁)).ldsW a → (op.step v₁).lds a = (op.step v₂).lds a) ∧
    (∀ a, (op.fp (privOfWaveState v₁)).hbmW a → (op.step v₁).hbm a = (op.step v₂).hbm a)

/-- Footprint of a real instruction, read off its operands and the wave's registers. -/
def instrFp {W : Nat} (ins : Cdna3Instr) (p : BvWavePriv W) : MemFp :=
  match ins with
  | .dsRead width _ addr offset =>
      { MemFp.empty with
        ldsR := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧
          a = (p.vgprs l addr).toNat + offset + 4 * d }
  | .dsWrite width addr _ offset =>
      { MemFp.empty with
        ldsW := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧
          a = (p.vgprs l addr).toNat + offset + 4 * d }
  | .globalLoad width _ vaddr saddr offset =>
      { MemFp.empty with
        hbmR := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧
          a = bvAddr64 (p.sgprs saddr) (p.sgprs (saddr + 1)) + BitVec.ofNat 64 offset +
              (p.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d) }
  | .globalStore width _ vaddr saddr offset =>
      { MemFp.empty with
        hbmW := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧
          a = bvAddr64 (p.sgprs saddr) (p.sgprs (saddr + 1)) + BitVec.ofNat 64 offset +
              (p.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d) }
  | .bufferLoad width _ vaddr _ soffset =>
      { MemFp.empty with
        hbmR := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧
          a = (p.sgprs soffset).zeroExtend 64 + (p.vgprs l vaddr).zeroExtend 64 +
              BitVec.ofNat 64 (4 * d) }
  | .bufferStore width _ vaddr _ soffset =>
      { MemFp.empty with
        hbmW := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧
          a = (p.sgprs soffset).zeroExtend 64 + (p.vgprs l vaddr).zeroExtend 64 +
              BitVec.ofNat 64 (4 * d) }
  | .bufferLoadLds width vaddr _ soffset ldsOff =>
      { MemFp.empty with
        hbmR := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧
          a = (p.sgprs soffset).zeroExtend 64 + (p.vgprs l vaddr).zeroExtend 64 +
              BitVec.ofNat 64 (4 * d)
        ldsW := fun a => ∃ l : Fin W, ∃ d, d < width.dwords ∧ a = ldsOff + 4 * l.val + 4 * d }
  | _ => MemFp.empty

/-- The operation of a real machine instruction. -/
def instrOp {W : Nat} (ins : Cdna3Instr) : WaveOp W where
  step := execBvInstr ins
  fp := instrFp ins

/-- A wave-private pseudo-operation, used for the structured control effects of loops and
conditionals (setting the condition flag, incrementing the loop counter). -/
def privOp {W : Nat} (f : BvWavePriv W → BvWavePriv W) : WaveOp W where
  step v :=
    { v with
      sgprs := (f (privOfWaveState v)).sgprs
      vgprs := (f (privOfWaveState v)).vgprs
      agprs := (f (privOfWaveState v)).agprs
      scc := (f (privOfWaveState v)).scc }
  fp _ := MemFp.empty

/-- One item of a machine trace. -/
inductive MItem (W : Nat) where
  | op (o : WaveOp W)
  | barrier

def MItem.isBarrier {W : Nat} : MItem W → Bool
  | .barrier => true
  | .op _ => false

/-- A straight-line machine trace: the sequence of operations every wave executes. -/
abbrev MProg (W : Nat) := List (MItem W)

/-- A `WaveOp` as an operation of the asynchronous model of `BarrierReduction`. The static
footprint fields of `BvWgWaveOp` are unused here: footprints are dynamic (`WaveOp.fp`). -/
def WaveOp.lift {NW W : Nat} (o : WaveOp W) : BvWgWaveOp NW W where
  apply w st := applyWaveResult st w (o.step (waveView st w))
  readSmem _ _ := False
  writeSmem _ _ := False
  readGmem _ _ := False
  writeGmem _ _ := False

def MItem.toProgOp {NW W : Nat} : MItem W → BvWgProgramOp NW W
  | .op o => .atomic o.lift
  | .barrier => .barrier

/-- The trace as a program of the asynchronous model (`BvWgAsyncExec`). -/
def MProg.toProg {NW W : Nat} (p : MProg W) : List (BvWgProgramOp NW W) :=
  p.map MItem.toProgOp

/-- Lock-step execution of a trace: every wave executes item `0`, then every wave item `1`, … -/
def MProg.lockRun {NW W : Nat} (p : MProg W) (st : BvWorkgroupState NW W) :
    BvWorkgroupState NW W :=
  lockstepFrom (MProg.toProg p) st

/-- The lock-step state just before item `k`. -/
def MProg.lockAt {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) (k : Nat) :
    BvWorkgroupState NW W :=
  MProg.lockRun (p.take k) st₀

/-- Index of the barrier-delimited segment containing position `k`: the number of barriers
before `k`. -/
def MProg.epochOf {W : Nat} (p : MProg W) (k : Nat) : Nat :=
  ((p.take k).filter MItem.isBarrier).length

/-- Data-race freedom along the lock-step run: for any two operations in the same barrier-free
segment and any two distinct waves, what one writes the other neither reads nor writes. Each
footprint is evaluated at the private state its wave has in the lock-step run at that point. -/
def DrfAlongLockstep {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) : Prop :=
  ∀ (k₁ k₂ : Nat) (o₁ o₂ : WaveOp W) (u₁ u₂ : Fin NW),
    p[k₁]? = some (.op o₁) → p[k₂]? = some (.op o₂) →
    MProg.epochOf p k₁ = MProg.epochOf p k₂ → u₁ ≠ u₂ →
    (∀ a, (o₁.fp ((MProg.lockAt p st₀ k₁).waves u₁)).ldsW a →
      ¬ ((o₂.fp ((MProg.lockAt p st₀ k₂).waves u₂)).ldsR a ∨
         (o₂.fp ((MProg.lockAt p st₀ k₂).waves u₂)).ldsW a)) ∧
    (∀ a, (o₁.fp ((MProg.lockAt p st₀ k₁).waves u₁)).hbmW a →
      ¬ ((o₂.fp ((MProg.lockAt p st₀ k₂).waves u₂)).hbmR a ∨
         (o₂.fp ((MProg.lockAt p st₀ k₂).waves u₂)).hbmW a))

end OpLean.Lang
