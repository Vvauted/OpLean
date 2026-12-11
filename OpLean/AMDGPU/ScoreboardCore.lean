/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.HwTarget

/-!
# Zero-Mathlib Core AMDGPU CDNA3 Scoreboard, Occupancy, and CFG Invariant Definitions

Provides the pure Lean 4 `Init`-only executable definitions shared between the verified theorem
modules (`OpLean.AMDGPU.Scoreboard`, `Cdna3`, `CfgScoreboard`, `Cdna3IsaSpec`) and the pure
Lean native CLI/verifier (`OpLeanTool`).
-/

@[expose] public section

namespace OpLean.AMDGPU

/-! ## Hardware FIFO Queues and Operations -/

/-- Entry in an AMDGPU asynchronous completion FIFO (`vmQueue` or `lgkmQueue`). -/
structure PendingOp where
  writtenRegs : List Nat
  writesLds : Bool
  writesHbm : Bool
  ldsReadRegs : List Nat := []
  deriving Repr, DecidableEq, Inhabited

/-- Combined in-flight scoreboard state (`vmcnt = vmQueue.length`, `lgkmcnt = lgkmQueue.length`, `vscnt = vsQueue.length`). -/
structure ScoreboardState where
  vmQueue : List PendingOp
  lgkmQueue : List PendingOp
  vsQueue : List PendingOp := []
  deriving Repr, DecidableEq, Inhabited

/-- Abstract scoreboard events lowered from AMDGPU (`gfx942`/`gfx1100`) native assembly or `.co` ELF machine code. -/
inductive SbOp where
  | issueVm (readRegs writeRegs : List Nat) (writesHbm : Bool)
  | issueVmLds (readRegs : List Nat)
  | issueVs (readRegs : List Nat)
  | issueLgkm (readRegs writeRegs : List Nat) (readsLds writesLds : Bool)
  | valuOrMfma (readRegs writeRegs : List Nat)
  | waitcnt (vmcnt lgkmcnt : Nat)
  | waitVscnt (vscnt : Nat)
  | sBarrier
  deriving Repr, DecidableEq, Inhabited

def kSbSmemNoDstTag : Nat := 2511

def regPendingIn (r : Nat) (q : List PendingOp) : Bool :=
  q.any (fun op => op.writtenRegs.any (· == r))

def anyRegPending (regs : List Nat) (st : ScoreboardState) : Bool :=
  regs.any (fun r => regPendingIn r st.vmQueue || regPendingIn r st.lgkmQueue || regPendingIn r st.vsQueue)

/-- Pending destination check restricted to non-VMEM asynchronous pipelines (`lgkmQueue` and `vsQueue`).
On GFX9/CDNA3 (`gfx942`) and GFX11 (`gfx1100`), hardware guarantees in-order VGPR writeback across
same-pipeline VMEM loads (`FeatureVmemWriteVgprInOrder` in LLVM `AMDGPU.td` / `SIInsertWaitcnts.cpp`,
AMD CDNA3 ISA §4.4), whereas cross-pipeline LGKM→VMEM WAW and VMEM→VALU WAW remain unsynchronized. -/
def nonVmRegPending (regs : List Nat) (st : ScoreboardState) : Bool :=
  regs.any (fun r => regPendingIn r st.lgkmQueue || regPendingIn r st.vsQueue)

def ldsWritePending (st : ScoreboardState) : Bool :=
  st.lgkmQueue.any (fun op => op.writesLds) || st.vmQueue.any (fun op => op.writesLds)

/-- Pending LDS writes specifically in `lgkmQueue` (`ds_write` / `ds_store`). -/
def lgkmLdsWritePending (st : ScoreboardState) : Bool :=
  st.lgkmQueue.any (fun op => op.writesLds)

/-- Generalized WAR check: true iff any in-flight `lgkmQueue` op (`ds_write` / `ds_store`)
is asynchronously reading a register in `regs` that a later instruction proposes to overwrite. -/
def ldsReadRegPending (regs : List Nat) (st : ScoreboardState) : Bool :=
  regs.any (fun r => decide (r < sbSgprOffset) && st.lgkmQueue.any (fun op => op.ldsReadRegs.any (· == r)))

def hbmStorePending (st : ScoreboardState) : Bool :=
  st.vsQueue.any (fun op => op.writesHbm) || st.vmQueue.any (fun op => op.writesHbm)

/-- Barrier drain condition: `s_barrier` neither waits for nor orders in-flight memory operations,
so an operation still pending at a barrier may perform after other waves pass it. An `s_barrier`
is safe only if
1. the `lgkm` queue is empty (no pending `ds_read`/`ds_write`/SMEM load may cross: a pending
   `ds_read` would race (WAR) with another wave's post-barrier `ds_write`),
2. no pending operation writes global memory (`vs` queue empty; no `vm` entry with `writesHbm`,
   the `gfx942` global/buffer stores), and
3. no LDS write is pending (`ldsWritePending`, which also covers LDS-DMA `vm` entries).
Pending global *loads* (`vm` entries without `writesHbm`/`writesLds`) may cross a barrier; their
cross-barrier races are checked separately (`OpLean.Lang.InflightCross`). -/
def barrierSafe (st : ScoreboardState) : Bool :=
  st.lgkmQueue.isEmpty && st.vsQueue.isEmpty && !st.vmQueue.any (fun op => op.writesHbm) &&
    !ldsWritePending st

/-- Local register hazard check: no RAW on read registers, and no unsynchronized WAW on destination
registers (allowing in-order VMEM→VMEM VGPR writeback per `FeatureVmemWriteVgprInOrder`). -/
def stepRegSafe (st : ScoreboardState) (op : SbOp) : Bool :=
  match op with
  | .issueVm readRegs writeRegs _ =>
      !anyRegPending readRegs st && !nonVmRegPending writeRegs st
  | .issueVmLds readRegs =>
      !anyRegPending readRegs st
  | .issueVs readRegs =>
      !anyRegPending readRegs st
  | .issueLgkm readRegs writeRegs _ _ =>
      !anyRegPending readRegs st && !anyRegPending (writeRegs.filter (· != kSbSmemNoDstTag)) st
  | .valuOrMfma readRegs writeRegs =>
      !anyRegPending readRegs st && !anyRegPending writeRegs st
  | .waitcnt _ _ => true
  | .waitVscnt _ => true
  | .sBarrier => true

/-- Generalized local LDS ordering & WAR hazard check:
1. No instruction (`global_load`, `ds_load`, or `valu`/`wmma`) may overwrite a staging/data VGPR
   read by an unretired `ds_write`/`ds_store` (`ldsReadRegPending`); disjoint loads remain legal.
2. No unread LDS writes consumed across an unawaited `ds_read`.
3. `s_barrier` only when `barrierSafe` (no pending `lgkm` operation, no pending global store,
   no pending LDS write). -/
def stepLdsSafe (st : ScoreboardState) (op : SbOp) : Bool :=
  match op with
  | .issueVm _ writeRegs _ => !ldsReadRegPending writeRegs st
  | .issueLgkm _ writeRegs readsLds _ =>
      !(readsLds && ldsWritePending st) && !ldsReadRegPending writeRegs st
  | .valuOrMfma _ writeRegs => !ldsReadRegPending writeRegs st
  | .sBarrier => barrierSafe st
  | _ => true

/-- Combined local hazard check: register RAW/WAW freedom and LDS synchronization order. -/
def stepSafe (st : ScoreboardState) (op : SbOp) : Bool :=
  stepRegSafe st op && stepLdsSafe st op

@[inline] def pendingHasSmem (p : PendingOp) : Bool :=
  p.writtenRegs.any (· ≥ sbSgprOffset)

@[inline] def queueHasSmem (q : List PendingOp) : Bool :=
  q.any pendingHasSmem

/-- Non-FIFO mixed-queue LGKM wait transition matching LLVM `SIInsertWaitcnts`:
`s_waitcnt lgkmcnt(0)` drains all LGKM operations, whereas when any scalar SMEM load (`r >= 2000`)
is in flight alongside LDS ops, hardware can retire the younger SMEM load ahead of older LDS ops;
hence `lgkmcnt(k)` with `k > 0` conservatively retains the whole queue whenever `queueHasSmem q`
holds, and only retires in FIFO order when no SMEM load is pending. -/
def waitLgkmQueue (k : Nat) (q : List PendingOp) : List PendingOp :=
  if k == 0 then []
  else if queueHasSmem q then q
  else q.drop (q.length - k)

/-- Hardware queue transition on instruction issue, `s_waitcnt`, or RDNA3 `s_waitcnt_vscnt`. -/
def stepNext (st : ScoreboardState) (op : SbOp) : ScoreboardState :=
  match op with
  | .issueVm _ writeRegs wHbm =>
      { st with
        vmQueue := st.vmQueue ++ [{ writtenRegs := writeRegs, writesLds := false, writesHbm := wHbm }] }
  | .issueVmLds _ =>
      { st with
        vmQueue := st.vmQueue ++ [{ writtenRegs := [], writesLds := true, writesHbm := false }] }
  | .issueVs _ =>
      { st with
        vsQueue := st.vsQueue ++ [{ writtenRegs := [], writesLds := false, writesHbm := true }] }
  | .issueLgkm readRegs writeRegs _ wLds =>
      { st with
        lgkmQueue := st.lgkmQueue ++
          [{ writtenRegs := writeRegs, writesLds := wLds, writesHbm := false,
             ldsReadRegs := if wLds then readRegs else [] }] }
  | .valuOrMfma _ _ => st
  | .waitcnt vm lgkm =>
      { st with
        vmQueue := st.vmQueue.drop (st.vmQueue.length - vm)
        lgkmQueue := waitLgkmQueue lgkm st.lgkmQueue }
  | .waitVscnt vsc =>
      { st with vsQueue := st.vsQueue.drop (st.vsQueue.length - vsc) }
  | .sBarrier => st

def checkScoreboardAux (st : ScoreboardState) : List SbOp → Bool
  | [] => true
  | op :: rest => stepSafe st op && checkScoreboardAux (stepNext st op) rest

def checkScoreboard (prog : List SbOp) : Bool :=
  checkScoreboardAux ⟨[], [], []⟩ prog

def checkScoreboardRegAux (st : ScoreboardState) : List SbOp → Bool
  | [] => true
  | op :: rest => stepRegSafe st op && checkScoreboardRegAux (stepNext st op) rest

def checkScoreboardReg (prog : List SbOp) : Bool :=
  checkScoreboardRegAux ⟨[], [], []⟩ prog

/-! ## CDNA3 Wave64 Architecture Parameters & Occupancy -/

/-- `gfx942.waveSize`. -/
def cdna3WaveSize : Nat := gfx942.waveSize
/-- `gfx942.ldsBytes`. -/
def cdna3LdsBytesMax : Nat := gfx942.ldsBytes
/-- CDNA4 (`gfx950` / MI350X) expands per-CU LDS capacity from 64 KB to 160 KB (`163,840` bytes). -/
def cdna4LdsBytesMax : Nat := gfx950.ldsBytes
/-- `gfx942.sgprs`. -/
def cdna3MaxSgprs : Nat := gfx942.sgprs
/-- `gfx942.vecRegsPerSimd`. -/
def cdna3TotalVecRegsPerSimd : Nat := gfx942.vecRegsPerSimd

/-- CDNA3 allocates combined VGPR + AGPR registers per wave in 8-register granules. -/
def cdna3VecRegGranule (n : Nat) : Nat :=
  ((n + 7) / 8) * 8

/-- Waves per SIMD achievable on CDNA3 (`gfx942`) given VGPR, AGPR, and SGPR counts (max 8). -/
def cdna3WavesPerSimd (numVgpr numAgpr numSgpr : Nat) : Nat :=
  let tot := cdna3VecRegGranule (numVgpr + numAgpr)
  if tot = 0 then 8
  else if cdna3TotalVecRegsPerSimd < tot ∨ cdna3MaxSgprs < numSgpr then 0
  else min 8 (cdna3TotalVecRegsPerSimd / tot)

/-! ## Control-Flow Graph (CFG) & Abstract Scoreboard Domain -/

/-- Basic block of scoreboard events with successor block indices (`0` is kernel entry). -/
structure BasicBlock where
  ops : List SbOp
  succs : List Nat
  deriving Repr, DecidableEq, Inhabited

/-- Control-flow graph represented as an indexed array/list of `BasicBlock`s. -/
abbrev SbCfg := List BasicBlock

/-- Abstract pending hardware queue entry. -/
structure AbsPendingOp where
  writtenRegs : List Nat
  writesLds : Bool
  writesHbm : Bool
  ldsReadRegs : List Nat := []
  deriving Repr, DecidableEq, Inhabited

def emptyAbsSlot : AbsPendingOp := ⟨[], false, false, []⟩

def slotHasReg (r : Nat) (p : AbsPendingOp) : Bool :=
  p.writtenRegs.any (· == r)

def slotHasLdsReadReg (r : Nat) (p : AbsPendingOp) : Bool :=
  p.ldsReadRegs.any (· == r)

def slotLe (a b : AbsPendingOp) : Bool :=
  a.writtenRegs.all (fun r => slotHasReg r b) &&
    (!a.writesLds || b.writesLds) &&
    (!a.writesHbm || b.writesHbm) &&
    a.ldsReadRegs.all (fun r => slotHasLdsReadReg r b)

def slotJoin (a b : AbsPendingOp) : AbsPendingOp :=
  { writtenRegs := a.writtenRegs ++ b.writtenRegs.filter (fun r => !slotHasReg r a)
    writesLds := a.writesLds || b.writesLds
    writesHbm := a.writesHbm || b.writesHbm
    ldsReadRegs := a.ldsReadRegs ++ b.ldsReadRegs.filter (fun r => !slotHasLdsReadReg r a) }

/-- Newest-first abstract queue: `front[i]` over-approximates the `i`-th newest entry,
while `overflow` over-approximates all older entries beyond `front.length`. -/
structure AbsQueue where
  front : List AbsPendingOp
  overflow : AbsPendingOp
  deriving Repr, DecidableEq, Inhabited

def emptyAbsQueue : AbsQueue := ⟨[], emptyAbsSlot⟩

/-- The abstract queue certifies that the concrete queue is *empty*: no front slot and an
all-blank overflow slot (`queueConcretizes` requires the concrete queue to be `[]` then). -/
def absQueueIsEmpty (aq : AbsQueue) : Bool :=
  aq.front.isEmpty && aq.overflow.writtenRegs.isEmpty && !aq.overflow.writesLds &&
    !aq.overflow.writesHbm && aq.overflow.ldsReadRegs.isEmpty

def absQueueLeTail (oy ox : AbsPendingOp) : List AbsPendingOp → Bool
  | [] => slotLe ox oy
  | y :: yr => slotLe ox y && absQueueLeTail oy ox yr

def absQueueLeAux (xs ys : List AbsPendingOp) (ox oy : AbsPendingOp) : Bool :=
  match xs with
  | [] => absQueueLeTail oy ox ys
  | x :: xr =>
      match ys with
      | [] => slotLe x oy && absQueueLeAux xr [] ox oy
      | y :: yr => slotLe x y && absQueueLeAux xr yr ox oy

def absQueueLe (a b : AbsQueue) : Bool :=
  absQueueLeAux a.front b.front a.overflow b.overflow &&
    (!absQueueIsEmpty b || absQueueIsEmpty a)

def absRegPending (r : Nat) (aq : AbsQueue) : Bool :=
  if aq.front.isEmpty && aq.overflow.writtenRegs.isEmpty then false
  else aq.front.any (slotHasReg r) || slotHasReg r aq.overflow

def absLdsPending (aq : AbsQueue) : Bool :=
  aq.front.any (·.writesLds) || aq.overflow.writesLds

def absPushQueue (p : AbsPendingOp) (aq : AbsQueue) : AbsQueue :=
  ⟨p :: aq.front, aq.overflow⟩

def absWaitQueue (k : Nat) (aq : AbsQueue) : AbsQueue :=
  if k ≤ aq.front.length then ⟨aq.front.take k, emptyAbsSlot⟩ else aq

@[inline] def absSlotHasSmem (s : AbsPendingOp) : Bool :=
  s.writtenRegs.any (· ≥ sbSgprOffset)

@[inline] def absQueueHasSmem (aq : AbsQueue) : Bool :=
  aq.front.any absSlotHasSmem || absSlotHasSmem aq.overflow

/-- Conservative mixed-queue abstract LGKM wait transition matching `waitLgkmQueue`. -/
def absWaitLgkmQueue (k : Nat) (aq : AbsQueue) : AbsQueue :=
  if k == 0 then emptyAbsQueue
  else if absQueueHasSmem aq then aq
  else absWaitQueue k aq

/-- Abstract hardware scoreboard state for multi-path & loop CFG verification (`vm`, `lgkm`, `vs`). -/
structure AbsScoreboard where
  vm : AbsQueue
  lgkm : AbsQueue
  vs : AbsQueue := emptyAbsQueue
  deriving Repr, DecidableEq, Inhabited

def emptyAbs : AbsScoreboard := ⟨emptyAbsQueue, emptyAbsQueue, emptyAbsQueue⟩

def absLe (a b : AbsScoreboard) : Bool :=
  absQueueLe a.vm b.vm && absQueueLe a.lgkm b.lgkm && absQueueLe a.vs b.vs

def absAnyRegPending (regs : List Nat) (a : AbsScoreboard) : Bool :=
  if regs.isEmpty then false
  else if a.vm.front.isEmpty && a.vm.overflow.writtenRegs.isEmpty &&
      a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty &&
      a.vs.front.isEmpty && a.vs.overflow.writtenRegs.isEmpty then false
  else regs.any (fun r => absRegPending r a.vm || absRegPending r a.lgkm || absRegPending r a.vs)

def absNonVmRegPending (regs : List Nat) (a : AbsScoreboard) : Bool :=
  if regs.isEmpty then false
  else if a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty &&
      a.vs.front.isEmpty && a.vs.overflow.writtenRegs.isEmpty then false
  else regs.any (fun r => absRegPending r a.lgkm || absRegPending r a.vs)

def absLdsWritePending (a : AbsScoreboard) : Bool :=
  absLdsPending a.lgkm || absLdsPending a.vm

def absLdsReadRegPending (regs : List Nat) (a : AbsScoreboard) : Bool :=
  let vregs := regs.filter (· < sbSgprOffset)
  if vregs.isEmpty then false
  else if a.lgkm.front.isEmpty && a.lgkm.overflow.ldsReadRegs.isEmpty then false
  else vregs.any (fun r => a.lgkm.front.any (slotHasLdsReadReg r) || slotHasLdsReadReg r a.lgkm.overflow)

def absHbmStorePending (a : AbsScoreboard) : Bool :=
  a.vs.front.any (·.writesHbm) || a.vs.overflow.writesHbm ||
  a.vm.front.any (·.writesHbm) || a.vm.overflow.writesHbm

/-- Abstract `barrierSafe`: `lgkm` and `vs` queues certified empty, no `vm` slot may write global
memory, and no LDS write may be pending. -/
def absBarrierSafe (a : AbsScoreboard) : Bool :=
  absQueueIsEmpty a.lgkm && absQueueIsEmpty a.vs &&
    !(a.vm.front.any (·.writesHbm) || a.vm.overflow.writesHbm) && !absLdsWritePending a

def absStepRegSafe (a : AbsScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueVm readRegs writeRegs _ =>
      !absAnyRegPending readRegs a && !absNonVmRegPending writeRegs a
  | .issueVmLds readRegs =>
      !absAnyRegPending readRegs a
  | .issueVs readRegs =>
      !absAnyRegPending readRegs a
  | .issueLgkm readRegs writeRegs _ _ =>
      !absAnyRegPending readRegs a && !absAnyRegPending (writeRegs.filter (· != kSbSmemNoDstTag)) a
  | .valuOrMfma readRegs writeRegs =>
      !absAnyRegPending readRegs a && !absAnyRegPending writeRegs a
  | .waitcnt _ _ => true
  | .waitVscnt _ => true
  | .sBarrier => true

def absStepLdsSafe (a : AbsScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueVm _ writeRegs _ => !absLdsReadRegPending writeRegs a
  | .issueLgkm _ writeRegs readsLds _ =>
      !(readsLds && absLdsWritePending a) && !absLdsReadRegPending writeRegs a
  | .valuOrMfma _ writeRegs => !absLdsReadRegPending writeRegs a
  | .sBarrier => absBarrierSafe a
  | _ => true

def absStepSafe (a : AbsScoreboard) (op : SbOp) : Bool :=
  absStepRegSafe a op && absStepLdsSafe a op

def absStepNext (a : AbsScoreboard) (op : SbOp) : AbsScoreboard :=
  match op with
  | .issueVm _ writeRegs wHbm =>
      { a with vm := absPushQueue ⟨writeRegs, false, wHbm, []⟩ a.vm }
  | .issueVmLds _ =>
      { a with vm := absPushQueue ⟨[], true, false, []⟩ a.vm }
  | .issueVs _ =>
      { a with vs := absPushQueue ⟨[], false, true, []⟩ a.vs }
  | .issueLgkm readRegs writeRegs _ wLds =>
      { a with lgkm := absPushQueue ⟨writeRegs, wLds, false, if wLds then readRegs else []⟩ a.lgkm }
  | .valuOrMfma _ _ => a
  | .waitcnt vm lgkm =>
      { a with
        vm := absWaitQueue vm a.vm
        lgkm := absWaitLgkmQueue lgkm a.lgkm }
  | .waitVscnt vsc =>
      { a with vs := absWaitQueue vsc a.vs }
  | .sBarrier => a

def absBlockSafe (a : AbsScoreboard) : List SbOp → Bool
  | [] => true
  | op :: rest => absStepSafe a op && absBlockSafe (absStepNext a op) rest

def absBlockRegSafe (a : AbsScoreboard) : List SbOp → Bool
  | [] => true
  | op :: rest => absStepRegSafe a op && absBlockRegSafe (absStepNext a op) rest

def absRunBlock (a : AbsScoreboard) (ops : List SbOp) : AbsScoreboard :=
  ops.foldl absStepNext a

def checkEdgeSuccs (aOut : AbsScoreboard) (inv : List AbsScoreboard) : List Nat → Bool
  | [] => true
  | s :: rest =>
      (match inv[s]? with
       | some aSucc => absLe aOut aSucc
       | none => false) && checkEdgeSuccs aOut inv rest

def checkBlockInvariant (cfg : SbCfg) (inv : List AbsScoreboard) (pc : Nat) : Bool :=
  match cfg[pc]?, inv[pc]? with
  | some bb, some aIn =>
      absBlockSafe aIn bb.ops && checkEdgeSuccs (absRunBlock aIn bb.ops) inv bb.succs
  | _, _ => false

def checkBlockRegInvariant (cfg : SbCfg) (inv : List AbsScoreboard) (pc : Nat) : Bool :=
  match cfg[pc]?, inv[pc]? with
  | some bb, some aIn =>
      absBlockRegSafe aIn bb.ops && checkEdgeSuccs (absRunBlock aIn bb.ops) inv bb.succs
  | _, _ => false

def checkEntryInvariant (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  match cfg[0]?, inv[0]? with
  | none, _ => cfg.isEmpty
  | some _, some a0 => absLe emptyAbs a0
  | some _, none => false

def checkCfgInvariant (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  (inv.length == cfg.length) &&
  checkEntryInvariant cfg inv &&
  (List.range cfg.length).all (checkBlockInvariant cfg inv)

def checkCfgRegInvariant (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  (inv.length == cfg.length) &&
  checkEntryInvariant cfg inv &&
  (List.range cfg.length).all (checkBlockRegInvariant cfg inv)

/-! ## Propositional Hardware Scoreboard & CFG Safety Predicates (Zero-Mathlib `Init`) -/

/-- Inductive hazard-free execution trace over `ScoreboardState`. -/
inductive SbTraceSafe : ScoreboardState → List SbOp → ScoreboardState → Prop where
  | nil (st : ScoreboardState) : SbTraceSafe st [] st
  | cons {st st' : ScoreboardState} {op : SbOp} {rest : List SbOp} :
      stepSafe st op = true →
      SbTraceSafe (stepNext st op) rest st' →
      SbTraceSafe st (op :: rest) st'

/-- Inductive register RAW/WAW hazard-free execution trace over `ScoreboardState`. -/
inductive SbTraceRegSafe : ScoreboardState → List SbOp → ScoreboardState → Prop where
  | nil (st : ScoreboardState) : SbTraceRegSafe st [] st
  | cons {st st' : ScoreboardState} {op : SbOp} {rest : List SbOp} :
      stepRegSafe st op = true →
      SbTraceRegSafe (stepNext st op) rest st' →
      SbTraceRegSafe st (op :: rest) st'

theorem checkScoreboardAux_iff (st : ScoreboardState) (prog : List SbOp) :
    checkScoreboardAux st prog = true ↔ ∃ stFinal, SbTraceSafe st prog stFinal := by
  induction prog generalizing st with
  | nil =>
      constructor
      · intro _; exact ⟨st, SbTraceSafe.nil st⟩
      · intro _; rfl
  | cons op rest ih =>
      constructor
      · intro h
        unfold checkScoreboardAux at h
        simp only [Bool.and_eq_true] at h
        obtain ⟨stFinal, hrest⟩ := (ih (stepNext st op)).mp h.2
        exact ⟨stFinal, SbTraceSafe.cons h.1 hrest⟩
      · rintro ⟨stFinal, htr⟩
        cases htr with
        | cons hs hrest =>
            unfold checkScoreboardAux
            simp only [Bool.and_eq_true]
            exact ⟨hs, (ih (stepNext st op)).mpr ⟨stFinal, hrest⟩⟩

theorem checkScoreboardRegAux_iff (st : ScoreboardState) (prog : List SbOp) :
    checkScoreboardRegAux st prog = true ↔ ∃ stFinal, SbTraceRegSafe st prog stFinal := by
  induction prog generalizing st with
  | nil =>
      constructor
      · intro _; exact ⟨st, SbTraceRegSafe.nil st⟩
      · intro _; rfl
  | cons op rest ih =>
      constructor
      · intro h
        unfold checkScoreboardRegAux at h
        simp only [Bool.and_eq_true] at h
        obtain ⟨stFinal, hrest⟩ := (ih (stepNext st op)).mp h.2
        exact ⟨stFinal, SbTraceRegSafe.cons h.1 hrest⟩
      · rintro ⟨stFinal, htr⟩
        cases htr with
        | cons hs hrest =>
            unfold checkScoreboardRegAux
            simp only [Bool.and_eq_true]
            exact ⟨hs, (ih (stepNext st op)).mpr ⟨stFinal, hrest⟩⟩

/-- Concrete multi-path reachability from block `0` and empty hardware queues `⟨[], [], []⟩`. -/
inductive CfgReachable (cfg : SbCfg) : Nat → ScoreboardState → Prop where
  | entry : CfgReachable cfg 0 ⟨[], [], []⟩
  | step {pc succ : Nat} {bb : BasicBlock} {st : ScoreboardState} :
      CfgReachable cfg pc st →
      cfg[pc]? = some bb →
      succ ∈ bb.succs →
      CfgReachable cfg succ (bb.ops.foldl stepNext st)

/-- Every reachable block execution along every path and loop iteration is hazard-free (`SbTraceSafe`). -/
def CfgSafe (cfg : SbCfg) : Prop :=
  ∀ pc st bb, CfgReachable cfg pc st → cfg[pc]? = some bb → ∃ st', SbTraceSafe st bb.ops st'

/-- Every reachable block execution along every path and loop iteration is register RAW/WAW safe. -/
def CfgRegSafe (cfg : SbCfg) : Prop :=
  ∀ pc st bb, CfgReachable cfg pc st → cfg[pc]? = some bb → ∃ st', SbTraceRegSafe st bb.ops st'

end OpLean.AMDGPU
