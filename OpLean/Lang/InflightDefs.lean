/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CfgAsync

/-!
# Waves with In-Flight Memory Operations: Definitions (`OpLean.Lang.InflightDefs`)

`execBvInstr` lets every memory instruction take effect at issue, and `s_waitcnt` is the identity.
This file defines a semantics of the compiled CFG in which memory instructions are *in flight*
between issue and retirement, so that the hardware assumptions behind the scoreboard model
(`OpLean.AMDGPU.ScoreboardCore`) become explicit, and states the theorems linking it to the
immediate semantics (`CfgAsyncDefs`, `AsyncMachineDefs`). No proofs here.

## The machine (`InflightStep`)

Every wave has, besides its registers and CFG position, a list `pend` of in-flight operations in
*issue order*; each carries the queue it is counted in (`vm`, `lgkm`, `vs`), so the hardware
counters are `queueCount q pend`. Events:

* `exec`: a non-memory, non-synchronisation instruction acts immediately through `execBvInstr`
  (exactly as `CfgAsyncStep.wave`).
* `issue`: a memory instruction is appended to `pend`, with a snapshot `issueRegs` of the wave's
  private registers. Nothing else changes (no register, no memory).
* `perform w i`: entry `i` accesses memory. Its effect is computed by `execBvInstr` itself on the
  view `wgViewWith st (operandRegs e cur)` = *current* shared memory + the registers the operation
  uses; the memory part (`hbm`, `lds`) of the result is committed, and the whole result is stored
  in the entry (`result`). For a load the memory part is unchanged (`execBvInstr` of a load does not
  touch memory), so loads and stores are treated uniformly.
* `retire w i`: a performed entry leaves `pend`; a load writes its destination registers, copied
  from the stored result (`retireRegs`). Stores write no register.
* `waitcnt vm lgkm` / `waitVs k`: the wave passes iff its counters are `≤` the thresholds; retiring
  happens independently, so a wait is just a guard.
* `fallOff`, `barrier`: as in `CfgAsyncStep`. `s_barrier` drains nothing.
* Halted waves keep performing/retiring; a *complete* run (`InflightRun`) ends with every wave
  halted and every `pend` empty.

## Modelling choices and their hardware justification

1. **Operand registers.** VMEM (`global_*`, `buffer_*`), SMEM (`s_load`), `ds_read`/`ds_swizzle`
   read all their register operands (addresses; VMEM *store data*) at issue: the scoreboard lets a
   later instruction overwrite them right after issue (only RAW on pending results is checked,
   `stepRegSafe`). `ds_write` reads its address *and* data registers at `perform`: this is the
   scoreboard's `ldsReadRegs` rule (`stepNext (.issueLgkm …)` records `readRegs` for LDS writes and
   `stepLdsSafe` forbids overwriting them until retirement). (Hardware: the LDS unit fetches DS
   operands when the instruction is dispatched from the LGKM queue, which can be after issue;
   VMEM data is latched by the texture-address unit at issue on RDNA3/CDNA3, which LLVM relies on
   by not tracking VMEM-store-data WAR.)
2. **Memory access time.** Every operation reads/writes memory at one atomic `perform` event at a
   nondeterministic time between issue and retirement. Hardware splits a wide access into
   per-lane / per-dword transactions at different times; this is unobservable to the wave itself
   and, under the race-freedom proviso below, to other waves, so it is abstracted to one event.
3. **Per-location coherence (`PerformOk`).** An entry may perform only if no *older*, not yet
   performed entry of the same wave conflicts with it (`MemFp.Conflict` of their footprints
   `instrFp`). This is single-thread program order per address, which the hardware guarantees
   (LDS executes DS instructions of a wave in order; VMEM loads and stores of a wave to the same
   address are ordered by the cache — LLVM inserts no `vscnt` wait between a store and a later
   load of the same address). Non-conflicting accesses perform in any order, also across queues
   (on RDNA3 loads and stores really are reordered: separate `vmcnt` / `vscnt`).
   The scoreboard does *not* check intra-wave memory hazards except `ds_write → ds_read`; the
   single-wave theorem relies on this coherence rule for the rest.
4. **Retirement order (`RetireOrderOk`).** `vm` and `vs` retire FIFO (in-order VGPR writeback of
   VMEM loads, `FeatureVmemWriteVgprInOrder`; in-order `vscnt`). In `lgkm`, `s_load` (SMEM)
   entries retire at any time and DS entries retire in order among DS entries. This is exactly what
   `waitLgkmQueue` assumes (FIFO only when no SMEM is pending, otherwise only `lgkmcnt(0)` gives
   information).
5. **Queue assignment (`hwQueue?`).** VMEM loads → `vm`; VMEM stores → `vs` on `gfx1100` (RDNA3),
   `vm` on `gfx942`; SMEM and DS → `lgkm`. This agrees with `Cdna3Instr.toSbOpFor` on both targets
   (in particular `buffer_store` is counted in `vs` on `gfx1100` by both, as RDNA3 counts every
   VMEM store in `vscnt`), so `progInflightWf` admits every VMEM store. `s_load` must load 1, 2 or
   4 dwords (`s_load_b32/b64/b128`, the only encodings): a zero-dword `s_load` would have an empty
   scoreboard write list, so `pendingHasSmem` would not see it and `waitLgkmQueue` would treat
   `lgkm` as FIFO although the SMEM entry retires out of order.
6. **`s_barrier`** only synchronises control (`CfgAsyncStep.barrier`); it does not wait for
   memory. (RDNA3 hardware gives no memory ordering at `s_barrier` without `s_waitcnt`.)
7. **SMEM** reads `kernarg`, which no instruction writes, so its perform time is irrelevant.
8. **Abstracted away:** caches and their coherence/visibility between CUs and with the host
   (no other workgroup is modelled; `kernarg` is read-only), memory latency and counter
   saturation (counters are unbounded lists; the 6-bit `vmcnt` etc. never saturate in the kernels
   since queues are short), `s_endpgm` discarding outstanding loads (the model lets them retire
   into the dead wave's registers; final memory is the same), wave launch/termination ordering,
   exceptions/ECC, `s_waitcnt` on export/GDS counters, and LDS bank conflicts (timing only).

## Link theorems (statements only)

* `InflightSingleWaveLink`: for one wave, `CfgSafe prog.toSbCfg` (+ `progInflightWf`) implies that
  every complete in-flight run ends in a state reachable by the immediate run (`CfgAsyncRun`).
* `InflightWorkgroupLink`: for `NW` waves, adding control purity and `DrfInflightAlongLockstep`
  (race freedom where every memory operation occupies its whole *flight interval* of barrier epochs,
  issue epoch … epoch of the instruction that is guaranteed to retire it), every complete in-flight
  run ends in the lock-step final state.
* `CrossBarrierSufficient`: the decidable `crossBarrierOk` (every operation still in flight at a
  barrier is a plain global load, and no global store lies in an epoch strictly after the issue
  epoch of such a load and up to its retirement epoch) plus the existing `DrfAlongLockstep` imply
  `DrfInflightAlongLockstep`. No tensor non-aliasing assumption is needed for this route.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-! ## 1. Queues and in-flight operations -/

/-- The three hardware counters/queues of a wave. -/
inductive MemQueue where
  | vm
  | lgkm
  | vs
  deriving Repr, DecidableEq, Inhabited

/-- The hardware queue a memory instruction is counted in (`none` for every other instruction). -/
def hwQueue? (arch : String) : Cdna3Instr → Option MemQueue
  | .bufferLoad .. | .bufferLoadLds .. | .globalLoad .. => some .vm
  | .bufferStore .. | .globalStore .. => if arch == "gfx1100" then some .vs else some .vm
  | .sLoad .. | .dsRead .. | .dsWrite .. | .dsSwizzle .. => some .lgkm
  | _ => none

/-- SMEM instruction (retires out of order in `lgkm`). -/
def isSmemInstr : Cdna3Instr → Bool
  | .sLoad .. => true
  | _ => false

/-- `true` for the instruction whose register operands are read at `perform` rather than at
issue: `ds_write` (the scoreboard's `ldsReadRegs`). -/
def readsRegsAtPerform : Cdna3Instr → Bool
  | .dsWrite .. => true
  | _ => false

/-- Control-synchronisation instructions handled by dedicated steps. -/
def isSyncInstr : Cdna3Instr → Bool
  | .sWaitcnt .. | .sWaitcntVscnt _ | .sBarrier => true
  | _ => false

/-- An in-flight memory operation: the instruction, its queue, the wave's private registers at
issue, and (once performed) the result of `execBvInstr` on the performing view. -/
structure InflightOp (W : Nat) where
  ins : Cdna3Instr
  queue : MemQueue
  issueRegs : BvWavePriv W
  result : Option (BvWaveState W) := none

/-- Registers the operation uses when it performs, given the wave's current registers. -/
def InflightOp.operandRegs {W : Nat} (e : InflightOp W) (cur : BvWavePriv W) : BvWavePriv W :=
  if readsRegsAtPerform e.ins then cur else e.issueRegs

/-- A single-wave view: shared memory of the workgroup, given private registers. -/
def wgViewWith {NW W : Nat} (st : BvWorkgroupState NW W) (p : BvWavePriv W) : BvWaveState W where
  hbm := st.hbm
  lds := st.lds
  kernarg := st.kernarg
  sgprs := p.sgprs
  vgprs := p.vgprs
  agprs := p.agprs
  scc := p.scc

/-- Effect of performing `e` now: `execBvInstr` on current memory and the operand registers. -/
def InflightOp.perform {NW W : Nat} (e : InflightOp W) (st : BvWorkgroupState NW W)
    (cur : BvWavePriv W) : BvWaveState W :=
  execBvInstr e.ins (wgViewWith st (e.operandRegs cur))

/-- Memory footprint of an in-flight operation (addresses from its operand registers). -/
def InflightOp.fp {W : Nat} (e : InflightOp W) (cur : BvWavePriv W) : MemFp :=
  instrFp e.ins (e.operandRegs cur)

/-- Two footprints conflict: one writes a location the other reads or writes. -/
def MemFp.Conflict (a b : MemFp) : Prop :=
  (∃ x, a.ldsW x ∧ (b.ldsR x ∨ b.ldsW x)) ∨ (∃ x, b.ldsW x ∧ a.ldsR x) ∨
  (∃ x, a.hbmW x ∧ (b.hbmR x ∨ b.hbmW x)) ∨ (∃ x, b.hbmW x ∧ a.hbmR x)

/-- Number of entries counted in queue `q` (the hardware counter). -/
def queueCount {W : Nat} (q : MemQueue) (pend : List (InflightOp W)) : Nat :=
  (pend.filter (fun e => e.queue == q)).length

/-- Copy `n` dwords of span `sp` from `src` into the private registers `cur`. -/
def privWriteSpan {W : Nat} (cur : BvWavePriv W) (sp : GRegSpan) (n : Nat)
    (src : BvWaveState W) : BvWavePriv W :=
  privOfWaveState
    (bvWriteSpanDwords
      { src with sgprs := cur.sgprs, vgprs := cur.vgprs, agprs := cur.agprs, scc := cur.scc }
      sp n (fun l d => bvReadSpanDword src sp l d))

/-- Register write-back at retirement: the destination registers of a load take their values
from the performed result `res`; stores write nothing. -/
def retireRegs {W : Nat} (ins : Cdna3Instr) (cur : BvWavePriv W) (res : BvWaveState W) :
    BvWavePriv W :=
  match ins with
  | .globalLoad width vdst .. => privWriteSpan cur vdst width.dwords res
  | .bufferLoad width vdata .. => privWriteSpan cur vdata width.dwords res
  | .dsRead width vdst .. => privWriteSpan cur vdst width.dwords res
  | .dsSwizzle vdst .. => privWriteSpan cur vdst 1 res
  | .sLoad count sdst .. =>
      { cur with sgprs := fun s => if sdst ≤ s ∧ s < sdst + count then res.sgprs s else cur.sgprs s }
  | _ => cur

/-- Per-location coherence: entry `i` (not yet performed) may perform only if no older
unperformed entry of the same wave conflicts with it. -/
def PerformOk {W : Nat} (pend : List (InflightOp W)) (cur : BvWavePriv W) (i : Nat)
    (e : InflightOp W) : Prop :=
  e.result = none ∧
  ∀ j < i, ∀ e', pend[j]? = some e' → e'.result = none → ¬ MemFp.Conflict (e'.fp cur) (e.fp cur)

/-- Retirement order: `vm` and `vs` FIFO; in `lgkm`, SMEM at any time, DS in order among DS. -/
def RetireOrderOk {W : Nat} (pend : List (InflightOp W)) (i : Nat) (e : InflightOp W) : Prop :=
  match e.queue with
  | .lgkm => isSmemInstr e.ins = true ∨
      ∀ j < i, ∀ e', pend[j]? = some e' → e'.queue = .lgkm → isSmemInstr e'.ins = true
  | _ => ∀ j < i, ∀ e', pend[j]? = some e' → e'.queue ≠ e.queue

/-! ## 2. The workgroup machine with in-flight operations -/

/-- State: workgroup state, per-wave CFG position (`none` = halted) and in-flight list. -/
structure InflightState (NW W : Nat) where
  wg : BvWorkgroupState NW W
  pos : Fin NW → Option CfgPos
  pend : Fin NW → List (InflightOp W)

/-- Pointwise update of a per-wave function. -/
def updWave {NW : Nat} {α : Type} (f : Fin NW → α) (w : Fin NW) (a : α) : Fin NW → α :=
  fun u => if u = w then a else f u

/-- One step of the in-flight machine. -/
inductive InflightStep {NW W : Nat} (prog : Cdna3Program) :
    InflightState NW W → InflightState NW W → Prop where
  /-- A non-memory, non-synchronisation instruction acts immediately (`execBvInstr`). -/
  | exec (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (ins : Cdna3Instr) :
      s.pos w = some p → cfgInstrAt prog p = some ins →
      hwQueue? prog.arch ins = none → isSyncInstr ins = false →
      InflightStep prog s
        { s with
          wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
          pos := updWave s.pos w (cfgSucc p ins (execBvInstr ins (waveView s.wg w)).scc) }
  /-- A memory instruction is issued: appended to the wave's in-flight list with a snapshot of
  the wave's registers; no register or memory changes. -/
  | issue (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (ins : Cdna3Instr) (q : MemQueue) :
      s.pos w = some p → cfgInstrAt prog p = some ins → hwQueue? prog.arch ins = some q →
      InflightStep prog s
        { s with
          pos := updWave s.pos w (cfgSucc p ins (s.wg.waves w).scc)
          pend := updWave s.pend w
            (s.pend w ++ [{ ins := ins, queue := q, issueRegs := s.wg.waves w }]) }
  /-- `s_waitcnt vm lgkm` passes when the counters are small enough. -/
  | waitcnt (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (vm lgkm : Nat) :
      s.pos w = some p → cfgInstrAt prog p = some (.sWaitcnt vm lgkm) →
      queueCount .vm (s.pend w) ≤ vm → queueCount .lgkm (s.pend w) ≤ lgkm →
      InflightStep prog s { s with pos := updWave s.pos w (some (p.1, p.2 + 1)) }
  /-- `s_waitcnt_vscnt k` passes when the `vs` counter is at most `k`. -/
  | waitVs (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (k : Nat) :
      s.pos w = some p → cfgInstrAt prog p = some (.sWaitcntVscnt k) →
      queueCount .vs (s.pend w) ≤ k →
      InflightStep prog s { s with pos := updWave s.pos w (some (p.1, p.2 + 1)) }
  /-- Entry `i` of wave `w` performs its memory access. -/
  | perform (s : InflightState NW W) (w : Fin NW) (i : Nat) (e : InflightOp W) :
      (s.pend w)[i]? = some e → PerformOk (s.pend w) (s.wg.waves w) i e →
      InflightStep prog s
        { s with
          wg := { s.wg with
            hbm := (e.perform s.wg (s.wg.waves w)).hbm
            lds := (e.perform s.wg (s.wg.waves w)).lds }
          pend := updWave s.pend w
            ((s.pend w).set i { e with result := some (e.perform s.wg (s.wg.waves w)) }) }
  /-- Performed entry `i` of wave `w` retires, writing its destination registers. -/
  | retire (s : InflightState NW W) (w : Fin NW) (i : Nat) (e : InflightOp W)
      (v : BvWaveState W) :
      (s.pend w)[i]? = some e → e.result = some v → RetireOrderOk (s.pend w) i e →
      InflightStep prog s
        { s with
          wg := { s.wg with waves := updWave s.wg.waves w (retireRegs e.ins (s.wg.waves w) v) }
          pend := updWave s.pend w ((s.pend w).eraseIdx i) }
  /-- Wave `w` runs off the end of its block and halts (its in-flight entries continue). -/
  | fallOff (s : InflightState NW W) (w : Fin NW) (p : CfgPos) :
      s.pos w = some p → cfgInstrAt prog p = none →
      InflightStep prog s { s with pos := updWave s.pos w none }
  /-- Every running wave stands at an `s_barrier` (and at least one wave is running; halted waves
  count as arrived, matching AMDGPU hardware); all running waves pass it together. Nothing is drained. -/
  | barrier (s : InflightState NW W) :
      (∀ w p, s.pos w = some p → cfgInstrAt prog p = some .sBarrier) →
      (∃ w, s.pos w ≠ none) →
      InflightStep prog s { s with pos := fun w => (s.pos w).map fun p => (p.1, p.2 + 1) }

/-- Reflexive-transitive closure of `InflightStep`. -/
inductive InflightExec {NW W : Nat} (prog : Cdna3Program) :
    InflightState NW W → InflightState NW W → Prop where
  | refl (s : InflightState NW W) : InflightExec prog s s
  | step {s₁ s₂ s₃ : InflightState NW W} :
      InflightStep prog s₁ s₂ → InflightExec prog s₂ s₃ → InflightExec prog s₁ s₃

/-- A complete in-flight run: all waves start at `(0, 0)` with nothing in flight, and at the end
every wave has halted and every in-flight operation has performed and retired. -/
def InflightRun {NW W : Nat} (prog : Cdna3Program) (st₀ stF : BvWorkgroupState NW W) : Prop :=
  InflightExec prog ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ ⟨stF, fun _ => none, fun _ => []⟩

/-! ## 3. Well-formedness side conditions (decidable) -/

/-- Control instructions (`execBvBlockInstrs` stops or branches there). -/
def isCtrlInstr : Cdna3Instr → Bool
  | .sBranch _ | .sCbranchScc1 _ | .sCbranchScc0 _ | .sEndpgm => true
  | _ => false

/-- Branch target of a control instruction. -/
def ctrlTarget? : Cdna3Instr → Option Nat
  | .sBranch t | .sCbranchScc1 t | .sCbranchScc0 t => some t
  | _ => none

/-- A block's control instructions form a suffix of it and every branch target is a listed
successor (so the scoreboard state after a whole block is the state at every exit). -/
def Cdna3Block.ctrlWf (b : Cdna3Block) : Bool :=
  (b.instrs.dropWhile (fun i => !isCtrlInstr i)).all isCtrlInstr &&
  b.instrs.all (fun i => match ctrlTarget? i with
    | some t => b.succs.contains t
    | none => true)

/-- A register span is encoded injectively by `GRegSpan.toSbRegs` and covers `n` dwords. -/
def GRegSpan.sbWf (sp : GRegSpan) (n : Nat) : Bool :=
  decide (n ≤ sp.count) && match sp.kind with
    | .vgpr | .agpr => decide (sp.base + sp.count ≤ sbAgprOffset)
    | .sgpr => true

/-- A vector destination of a memory load (never an SGPR: an SGPR destination would be
mistaken for SMEM by `pendingHasSmem`). -/
def GRegSpan.vecWf (sp : GRegSpan) (n : Nat) : Bool :=
  sp.kind != .sgpr && sp.sbWf n

/-- Number of source operands `execBvInstr` reads for a VALU opcode. -/
def valuArity : GValuOp → Nat
  | .mov | .exp | .frcp => 1
  | .fma | .perm | .lshlAdd | .madU24 => 3
  | _ => 2

/-- Register-frame well-formedness: every register `execBvInstr` reads (writes) is among the
`readRegs` (`writeRegs`) that `toSbOpFor` reports, with an injective encoding; LDS-DMA is
excluded on `gfx1100` (`buffer_store` is counted in `vs` on `gfx1100` by both `hwQueue?` and
`toSbOpFor`, so it is admitted on both targets); an `s_load` loads 1, 2 or 4 dwords (the hardware
encodings; this also makes its scoreboard write list nonempty). VGPR address
operands are encoded raw by `toSbOpFor`, so they must lie below `1000`; `ds_write` data must be
VGPR/AGPR (`ldsReadRegPending` only protects encodings `< 2000`). -/
def instrInflightWf (arch : String) : Cdna3Instr → Bool
  | .sLoad count sdst _ _ => decide (count = 1 ∨ count = 2 ∨ count = 4) && decide (sdst < 256)
  | .globalLoad w vdst vaddr _ _ => vdst.vecWf w.dwords && decide (vaddr < sbAgprOffset)
  | .bufferLoad w vdata vaddr _ _ => vdata.vecWf w.dwords && decide (vaddr < sbAgprOffset)
  | .dsRead w vdst addr _ => vdst.vecWf w.dwords && decide (addr < sbAgprOffset)
  | .dsSwizzle vdst addr _ => vdst.vecWf 1 && decide (addr < sbAgprOffset)
  | .globalStore w vsrc vaddr _ _ => vsrc.sbWf w.dwords && decide (vaddr < sbAgprOffset)
  | .dsWrite w addr src _ => src.vecWf w.dwords && decide (addr < sbAgprOffset)
  | .bufferStore w vdata vaddr _ _ => vdata.sbWf w.dwords && decide (vaddr < sbAgprOffset)
  | .bufferLoadLds _ vaddr _ _ _ => arch != "gfx1100" && decide (vaddr < sbAgprOffset)
  | .vWmma _ vdst a b c => vdst.sbWf 8 && a.sbWf 8 && b.sbWf 8 && c.sbWf 8 &&
      a.kind == .vgpr && b.kind == .vgpr
  | .vMfma _ vdst a b c => vdst.sbWf 1 && a.sbWf 1 && b.sbWf 1 && c.sbWf 1
  | .vAlu op dst srcs => dst.sbWf 1 && decide (valuArity op ≤ srcs.length) &&
      srcs.all (fun s => s.sbWf 1)
  | .vAluOp op dst srcs => dst.sbWf 1 && decide (valuArity op ≤ srcs.length) &&
      srcs.all (fun s => match s with | .reg r => r.sbWf 1 | .imm _ => true)
  | _ => true

/-- Hardware operand rules not needed by the link proofs but needed for `execBvInstr` to describe
the instruction: `v_wmma` operand overlap (`GRegSpan.wmmaRegsOk`). -/
def instrOperandsOk : Cdna3Instr → Bool
  | .vWmma _ vdst a b c => GRegSpan.wmmaRegsOk vdst a b c
  | _ => true

/-- Program-level side conditions of the link theorems (all decidable). -/
def progInflightWf (prog : Cdna3Program) : Bool :=
  prog.blocks.all (fun b => b.ctrlWf &&
    b.instrs.all (fun i => instrInflightWf prog.arch i && instrOperandsOk i))

/-! ## 4. Flight intervals along a lock-step trace -/

/-- An in-flight operation of the scoreboard bookkeeping, tagged by its trace index. -/
structure TagEntry where
  idx : Nat
  ins : Cdna3Instr
  deriving Repr

/-- Operations not yet *guaranteed* retired, per hardware queue, newest last. -/
structure TagQueues where
  vm : List TagEntry := []
  lgkm : List TagEntry := []
  vs : List TagEntry := []
  deriving Repr

def TagQueues.all (t : TagQueues) : List TagEntry := t.vm ++ t.lgkm ++ t.vs

/-- `lgkm` wait on tagged entries, exactly `waitLgkmQueue`. -/
def tagWaitLgkm (k : Nat) (q : List TagEntry) : List TagEntry :=
  if k == 0 then []
  else if q.any (fun e => isSmemInstr e.ins) then q
  else q.drop (q.length - k)

/-- Bookkeeping step for the instruction at trace index `k` (mirrors `stepNext` with the
hardware queue assignment `hwQueue?`). -/
def tagStep (arch : String) (t : TagQueues) (k : Nat) (ins : Cdna3Instr) : TagQueues :=
  match ins with
  | .sWaitcnt vm lgkm => { t with vm := t.vm.drop (t.vm.length - vm), lgkm := tagWaitLgkm lgkm t.lgkm }
  | .sWaitcntVscnt n => { t with vs := t.vs.drop (t.vs.length - n) }
  | _ =>
      match hwQueue? arch ins with
      | some .vm => { t with vm := t.vm ++ [⟨k, ins⟩] }
      | some .lgkm => { t with lgkm := t.lgkm ++ [⟨k, ins⟩] }
      | some .vs => { t with vs := t.vs ++ [⟨k, ins⟩] }
      | none => t

/-- Tags present before a step and absent after it. -/
def removedTags (before after : TagQueues) : List Nat :=
  before.all.filterMap (fun e => if after.all.any (fun e' => e'.idx == e.idx) then none else some e.idx)

/-- Pairs `(k, j)`: the operation issued at `k` is guaranteed retired by the instruction at `j`. -/
def flightEndsAux (arch : String) : TagQueues → Nat → List Cdna3Instr → List (Nat × Nat)
  | _, _, [] => []
  | t, j, ins :: rest =>
      let t' := tagStep arch t j ins
      (removedTags t t').map (fun k => (k, j)) ++ flightEndsAux arch t' (j + 1) rest

/-- Bookkeeping state before trace index `j`. -/
def tagBefore (arch : String) : TagQueues → Nat → List Cdna3Instr → Nat → TagQueues
  | t, _, [], _ => t
  | t, _, _, 0 => t
  | t, k, ins :: rest, j + 1 => tagBefore arch (tagStep arch t k ins) (k + 1) rest j

/-- End of the flight interval of the instruction at index `k` of `σ`: the index of the
`s_waitcnt` guaranteeing its retirement; `σ.length` if never guaranteed; `k` for an immediate
instruction. -/
def flightEnd (arch : String) (σ : List Cdna3Instr) (k : Nat) : Nat :=
  match (flightEndsAux arch {} 0 σ).find? (fun x => x.1 == k) with
  | some x => x.2
  | none => if (σ[k]?.bind (hwQueue? arch)).isSome then σ.length else k

/-- Barrier epoch of index `k` (agrees with `MProg.epochOf (σ.map cfgItem) k`). -/
def instrEpochOf (σ : List Cdna3Instr) (k : Nat) : Nat :=
  ((σ.take k).filter (fun i => i == .sBarrier)).length

/-- **Race freedom over flight intervals, along the lock-step run.** The instruction at `k`
occupies the epochs `instrEpochOf σ k … instrEpochOf σ (flightEnd arch σ k)`; two operations of
distinct waves whose intervals overlap have non-conflicting footprints (evaluated, as in
`DrfAlongLockstep`, at the lock-step state at issue). For immediate instructions the interval is
one epoch, so this is `DrfAlongLockstep` when nothing crosses a barrier. -/
def DrfInflightAlongLockstep {NW W : Nat} (arch : String) (σ : List Cdna3Instr)
    (st₀ : BvWorkgroupState NW W) : Prop :=
  ∀ (k₁ k₂ : Nat) (i₁ i₂ : Cdna3Instr) (u₁ u₂ : Fin NW),
    σ[k₁]? = some i₁ → σ[k₂]? = some i₂ → u₁ ≠ u₂ →
    instrEpochOf σ k₁ ≤ instrEpochOf σ (flightEnd arch σ k₂) →
    instrEpochOf σ k₂ ≤ instrEpochOf σ (flightEnd arch σ k₁) →
    ¬ MemFp.Conflict
        (instrFp i₁ ((MProg.lockAt (σ.map (cfgItem (W := W))) st₀ k₁).waves u₁))
        (instrFp i₂ ((MProg.lockAt (σ.map (cfgItem (W := W))) st₀ k₂).waves u₂))

/-! ## 5. The decidable cross-barrier condition -/

/-- A global load into vector registers (reads global memory only). -/
def isPlainGlobalLoad : Cdna3Instr → Bool
  | .globalLoad _ vdst .. => vdst.kind != .sgpr
  | .bufferLoad _ vdata .. => vdata.kind != .sgpr
  | _ => false

/-- An instruction writing global memory. -/
def isGlobalStore : Cdna3Instr → Bool
  | .globalStore .. | .bufferStore .. => true
  | _ => false

/-- **Cross-barrier condition** on a lock-step trace:
(C1) every operation whose flight interval crosses a barrier (equivalently: that is still pending
at some `s_barrier`) is a plain global load, and
(C2) for such a load issued at `k` and guaranteed retired at `e`, no global store lies in an epoch
`E` with `epoch k < E ≤ epoch e`.
Operations never guaranteed retired (flight end `σ.length`) are included. -/
def crossBarrierOk (arch : String) (σ : List Cdna3Instr) : Bool :=
  let n := σ.length
  (List.range n).all fun k =>
    let e := flightEnd arch σ k
    let ek := instrEpochOf σ k
    let ee := instrEpochOf σ e
    if ek < ee then
      (match σ[k]? with | some i => isPlainGlobalLoad i | none => true) &&
      (List.range n).all fun s =>
        !(match σ[s]? with | some i => isGlobalStore i | none => false) ||
        !(decide (ek < instrEpochOf σ s) && decide (instrEpochOf σ s ≤ ee))
    else true

/-! ## 6. Statements of the link theorems -/

/-- **Single wave.** A scoreboard-safe, well-formed program run by one wave: every complete
in-flight run ends in a state of the immediate semantics. (With one wave there is no other agent,
so the "no interference" proviso is vacuous.) -/
def InflightSingleWaveLink (W : Nat) (prog : Cdna3Program) : Prop :=
  CfgSafe prog.toSbCfg → progInflightWf prog = true →
  ∀ st₀ stF : BvWorkgroupState 1 W, InflightRun prog st₀ stF → CfgAsyncRun prog st₀ stF

/-- **Workgroup.** For a control-pure, scoreboard-safe, well-formed program and a start state
with uniform scalar registers, every complete in-flight run follows the lock-step walk `σ`, and if
the walk is race free over flight intervals it ends in the lock-step final state. -/
def InflightWorkgroupLink (NW W : Nat) (prog : Cdna3Program) : Prop :=
  0 < NW → prog.ctrlPure = true → CfgSafe prog.toSbCfg → progInflightWf prog = true →
  ∀ st₀ stF : BvWorkgroupState NW W,
    (∀ w w' : Fin NW, (st₀.waves w).sgprs = (st₀.waves w').sgprs ∧
      (st₀.waves w).scc = (st₀.waves w').scc) →
    InflightRun prog st₀ stF →
    ∃ σ : List Cdna3Instr, LockWalk prog (some (0, 0)) st₀ σ ∧
      (DrfInflightAlongLockstep prog.arch σ st₀ → stF = MProg.lockRun (σ.map cfgItem) st₀)

/-- **Discharging the proviso.** The decidable cross-barrier condition and the existing
same-epoch race freedom give race freedom over flight intervals. -/
def CrossBarrierSufficient : Prop :=
  ∀ (NW W : Nat) (arch : String) (σ : List Cdna3Instr) (st₀ : BvWorkgroupState NW W),
    crossBarrierOk arch σ = true → DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀ →
    DrfInflightAlongLockstep arch σ st₀

/-! ## 7. Single wave against an interfering environment -/

/-- An environment write (other waves, abstractly) may change memory only outside the footprints
of the in-flight operations that have not performed yet. -/
def EnvWriteOk {NW W : Nat} (s : InflightState NW W) (hbm' : BitVec 64 → BitVec 32)
    (lds' : Nat → BitVec 32) : Prop :=
  ∀ (w : Fin NW) (e : InflightOp W), e ∈ s.pend w → e.result = none →
    (∀ a, ((e.fp (s.wg.waves w)).hbmR a ∨ (e.fp (s.wg.waves w)).hbmW a) → hbm' a = s.wg.hbm a) ∧
    (∀ a, ((e.fp (s.wg.waves w)).ldsR a ∨ (e.fp (s.wg.waves w)).ldsW a) → lds' a = s.wg.lds a)

/-- In-flight steps interleaved with environment writes that respect `EnvWriteOk`. -/
inductive InflightEnvExec {NW W : Nat} (prog : Cdna3Program) :
    InflightState NW W → InflightState NW W → Prop where
  | refl (s : InflightState NW W) : InflightEnvExec prog s s
  | step {s₁ s₂ s₃ : InflightState NW W} :
      InflightStep prog s₁ s₂ → InflightEnvExec prog s₂ s₃ → InflightEnvExec prog s₁ s₃
  | env {s₁ s₃ : InflightState NW W} (hbm' : BitVec 64 → BitVec 32) (lds' : Nat → BitVec 32) :
      EnvWriteOk s₁ hbm' lds' →
      InflightEnvExec prog { s₁ with wg := { s₁.wg with hbm := hbm', lds := lds' } } s₃ →
      InflightEnvExec prog s₁ s₃

/-- Immediate steps interleaved with arbitrary environment writes. -/
inductive AsyncEnvExec {NW W : Nat} (prog : Cdna3Program) :
    CfgAsyncState NW W → CfgAsyncState NW W → Prop where
  | refl (s : CfgAsyncState NW W) : AsyncEnvExec prog s s
  | step {s₁ s₂ s₃ : CfgAsyncState NW W} :
      CfgAsyncStep prog s₁ s₂ → AsyncEnvExec prog s₂ s₃ → AsyncEnvExec prog s₁ s₃
  | env {s₁ s₃ : CfgAsyncState NW W} (hbm' : BitVec 64 → BitVec 32) (lds' : Nat → BitVec 32) :
      AsyncEnvExec prog { s₁ with wg := { s₁.wg with hbm := hbm', lds := lds' } } s₃ →
      AsyncEnvExec prog s₁ s₃

/-- **Single wave with the proviso.** One scoreboard-safe wave interleaved with environment
writes that never touch the locations of its in-flight, unperformed operations: every complete
run ends in the final state of an immediate run interleaved with the same environment writes
(same values, same order relative to the wave's instructions). This is the per-wave core; the
workgroup link instantiates the environment with the other waves and discharges `EnvWriteOk`
from `DrfInflightAlongLockstep`. -/
def InflightSingleWaveEnvLink (W : Nat) (prog : Cdna3Program) : Prop :=
  CfgSafe prog.toSbCfg → progInflightWf prog = true →
  ∀ st₀ stF : BvWorkgroupState 1 W,
    InflightEnvExec prog ⟨st₀, fun _ => some (0, 0), fun _ => []⟩
      ⟨stF, fun _ => none, fun _ => []⟩ →
    AsyncEnvExec prog ⟨st₀, fun _ => some (0, 0)⟩ ⟨stF, fun _ => none⟩

end OpLean.Lang
