/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.FastCfgCert

/-!
# Universal Parameterized Asynchronous Hardware Core (`OpLean.Hardware.UniversalAsync`)

Unifies low-level GPU asynchronous execution, barrier synchronization, shared-memory epoch tracking,
and fixed-latency interlocks across **all** GPU architectures (NVIDIA Ampere / Hopper / Blackwell
PTX & SASS and AMD CDNA3 / CDNA4 / RDNA3 GCN/RDNA) inside a **single parameterized state machine**:

  `UniversalCfgSafe (spec : HwSpec) (cfg : UniversalCfg)`

Instead of duplicating scoreboard / `mbarrier` / countdown engines per GPU family, an architecture
is specified purely by data (`spec : HwSpec`, loadable from JSON at the CLI layer):
1. **Parameterized Asynchronous Completion Queues (`queueId : Nat`)**:
   - Models NVIDIA `cp.async` commit-groups, `wgmma` / `tcgen05` warpgroup pipelines, and AMD
     `vmcnt` / `lgkmcnt` / `vscnt` FIFOs with one `UQueue` type (`front` + `overflow`).
   - `spec.sameQueueWriteInOrderMask` enables in-order same-queue WAW writeback on queues that
     guarantee it in silicon (e.g., GFX9/GFX11 `vmcnt`), while enforcing strict cross-queue WAW/RAW.
2. **Parameterized Barrier & `expect_tx` Transaction Protocol (`barId : Nat`)**:
   - Models NVIDIA `mbarrier.arrive.expect_tx` + `cp.async.bulk` byte-count completion and
     CTA-wide `bar.sync` / `__syncthreads()` / `s_barrier` vs warp-local `__syncwarp()`.
   - Tracks cross-warp shared-memory read/write epochs (`smemEpochReads`, `smemEpochWrites`),
     catching `cub::BlockReduce` `TempStorage` reuse or SMEM WAR races missing CTA barriers.
3. **Constructive Master Theorems (`[propext, Quot.sound]` only)**:
   - `checkUniversalCfgTrieSafe_sound`: single universal `PosTrie` CFG invariant theorem.
   - `checkUniversalFailWitness_not_safe`: single universal concrete counterexample refutation theorem.
-/

@[expose] public section

namespace OpLean.Hardware

open OpLean.AMDGPU

private theorem u_and_split {p q : Bool} (h : (p && q) = true) : p = true ∧ q = true :=
  Bool.and_eq_true_iff.mp h

private theorem u_and_join {p q : Bool} (hp : p = true) (hq : q = true) : (p && q) = true :=
  Bool.and_eq_true_iff.mpr ⟨hp, hq⟩

-- ===========================================================================
-- 1. Parameterized Hardware Specification (`HwSpec`) & Unified Operations
-- ===========================================================================

/-- Pure-data hardware specification driving `UniversalCfgSafe`:
* `sameQueueWriteInOrderMask`: bit `q` is `1` iff queue `q` retires destination register writes
  strictly in-order (allowing same-queue WAW without an intervening wait).
* `barrierDrainsSharedQueueMask`: if `true`, `ctaBarrier` requires all pending async shared-memory
  writes across queues to be drained beforehand (e.g., `ds_write` / `cp.async` before `__syncthreads()`).
* `maxSharedBytes`: per-CTA / per-CU shared-memory / LDS capacity in bytes. -/
structure HwSpec where
  archName : String := "generic_gpu"
  numQueues : Nat := 3
  sameQueueWriteInOrderMask : Nat := 0
  barrierDrainsSharedWrites : Bool := true
  maxSharedBytes : Nat := 65536
  warpSize : Nat := 32
  deriving Repr, DecidableEq, Inhabited

def nvidiaHopperSm90Spec : HwSpec := {
  archName := "nvidia_sm90a"
  numQueues := 3          -- 0: cp.async, 1: wgmma, 2: tma
  sameQueueWriteInOrderMask := 0
  barrierDrainsSharedWrites := true
  maxSharedBytes := 232448
  warpSize := 32
}

def nvidiaBlackwellSm100Spec : HwSpec := {
  archName := "nvidia_sm100a"
  numQueues := 3          -- 0: cp.async, 1: tcgen05/umma, 2: tma
  sameQueueWriteInOrderMask := 0
  barrierDrainsSharedWrites := true
  maxSharedBytes := 232448
  warpSize := 32
}

def amdCdna3Gfx942Spec : HwSpec := {
  archName := "amd_gfx942"
  numQueues := 2          -- 0: vmcnt (in-order VGPR writeback!), 1: lgkmcnt
  sameQueueWriteInOrderMask := 1
  barrierDrainsSharedWrites := true
  maxSharedBytes := 65536
  warpSize := 64
}

/-- Unified low-level asynchronous hardware instruction algebra. -/
inductive UAsyncOp where
  /-- Issue an async operation into `queueId` reading `readRes`, writing `writeRes`, and
      reading/writing shared-memory stage masks `smemRead`, `smemWrite`. -/
  | issueAsync (queueId readRes writeRes smemRead smemWrite : Nat) (requiresProxyFence : Bool := false)
  /-- Drain `queueId` until at most `keepCount` newest entries remain in flight. -/
  | waitQueue (queueId keepCount : Nat)
  /-- Synchronous ALU / store reading `readRes` and writing `writeRes` (`setsNeedsFence` models
      Hopper/Blackwell SIMT accumulator writes requiring `proxyFence` before WGMMA). -/
  | syncAlu (readRes writeRes : Nat) (setsNeedsFence : Bool := false)
  /-- Proxy / register-ownership fence (`wgmma.fence.sync.aligned` / `tcgen05.fence`). -/
  | proxyFence
  /-- Warp-local barrier (`__syncwarp()` / `bar.warp.sync`): does NOT end CTA shared-memory epoch! -/
  | warpSync
  /-- CTA-wide barrier (`__syncthreads()` / `bar.sync 0` / `s_barrier`). -/
  | ctaBarrier
  /-- Synchronous shared-memory / `cub::TempStorage` access across warps (`isRead`, `isWrite`). -/
  | sharedAccess (regionMask : Nat) (isRead isWrite : Bool)
  /-- `mbarrier` transaction arrival (`expect_tx`) on shared-memory stage `stageMask`. -/
  | mbarArriveExpect (stageMask expectedBytes : Nat)
  /-- Predicated TMA / async bulk transfer delivering `txBytes` toward `stageMask`. -/
  | mbarAsyncTx (stageMask txBytes : Nat) (predicatedOn : Bool := true)
  /-- Consumer wait on `mbarrier` covering `stageMask` (`badConstParityInLoop` flags stale constant parity). -/
  | mbarWait (stageMask : Nat) (badConstParityInLoop : Bool := false)
  /-- Relaxed global-memory payload write (`C[...] = 0`) that must be GPU-fenced before signaling peer CTAs. -/
  | globalDataWrite
  /-- GPU-scope release/acq_rel fence (`__threadfence()` / `fence.acq_rel.gpu`). -/
  | gpuReleaseFence
  /-- Cross-CTA lock/flag publication (`locks[...] = ...`); `isReleaseStore` is true for `st.global.release.gpu`. -/
  | crossCtaSignal (isReleaseStore : Bool := false)
  deriving Repr, DecidableEq, Inhabited

-- ===========================================================================
-- 2. Unified Queue + Shared Epoch + `mbarrier` State Machine
-- ===========================================================================

structure USlot where
  writeRes : Nat := 0
  smemRead : Nat := 0
  smemWrite : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def emptyUSlot : USlot := {}

def uSlotJoin (a b : USlot) : USlot where
  writeRes := a.writeRes ||| b.writeRes
  smemRead := a.smemRead ||| b.smemRead
  smemWrite := a.smemWrite ||| b.smemWrite

def uSlotLe (a b : USlot) : Bool :=
  ((a.writeRes &&& b.writeRes) == a.writeRes) &&
  ((a.smemRead &&& b.smemRead) == a.smemRead) &&
  ((a.smemWrite &&& b.smemWrite) == a.smemWrite)

structure UQueue where
  front : List USlot := []
  overflow : USlot := {}
  deriving Repr, DecidableEq, Inhabited

def emptyUQueue : UQueue := {}

def uListUnion : List USlot → USlot
  | [] => emptyUSlot
  | s :: rest => uSlotJoin s (uListUnion rest)

def UQueue.summary (q : UQueue) : USlot :=
  uSlotJoin (uListUnion q.front) q.overflow

def uQueueLeTail (oy ox : USlot) : List USlot → Bool
  | [] => uSlotLe ox oy
  | y :: yr => uSlotLe ox y && uQueueLeTail oy ox yr

def uQueueLeAux (xs ys : List USlot) (ox oy : USlot) : Bool :=
  match xs with
  | [] => uQueueLeTail oy ox ys
  | x :: xr =>
      match ys with
      | [] => uSlotLe x oy && uQueueLeAux xr [] ox oy
      | y :: yr => uSlotLe x y && uQueueLeAux xr yr ox oy

def uQueueLe (a b : UQueue) : Bool :=
  uQueueLeAux a.front b.front a.overflow b.overflow

/-- Universal machine state over fixed 3-queue tuple `(q0, q1, q2)` (fast structural proofs without
dynamic list indexing!) + CTA shared-memory epoch + `mbarrier` pending byte deficit mask. -/
structure UState where
  q0 : UQueue := {}
  q1 : UQueue := {}
  q2 : UQueue := {}
  needsProxyFence : Bool := false
  globalDirty : Bool := false
  smemEpochReads : Nat := 0
  smemEpochWrites : Nat := 0
  mbarPendingSmem : Nat := 0
  mbarDeficitBytes : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def emptyUState : UState := {}

def UState.getQ (st : UState) (qid : Nat) : UQueue :=
  match qid with
  | 0 => st.q0
  | 1 => st.q1
  | _ => st.q2

def UState.setQ (st : UState) (qid : Nat) (q : UQueue) : UState :=
  match qid with
  | 0 => { st with q0 := q }
  | 1 => { st with q1 := q }
  | _ => { st with q2 := q }

def UState.allWriteRes (st : UState) : Nat :=
  st.q0.summary.writeRes ||| (st.q1.summary.writeRes ||| st.q2.summary.writeRes)

def UState.otherQueuesWriteRes (st : UState) (qid : Nat) : Nat :=
  match qid with
  | 0 => st.q1.summary.writeRes ||| st.q2.summary.writeRes
  | 1 => st.q0.summary.writeRes ||| st.q2.summary.writeRes
  | _ => st.q0.summary.writeRes ||| st.q1.summary.writeRes

def UState.allAsyncSmemReads (st : UState) : Nat :=
  st.q0.summary.smemRead ||| (st.q1.summary.smemRead ||| st.q2.summary.smemRead)

def UState.allAsyncSmemWrites (st : UState) : Nat :=
  st.q0.summary.smemWrite ||| (st.q1.summary.smemWrite ||| st.q2.summary.smemWrite)

def uMaskClear (a clear : Nat) : Nat :=
  a ^^^ (a &&& clear)

/-- Parameterized single-step hardware safety check under `spec : HwSpec`. -/
def stepUniversalSafe (spec : HwSpec) (st : UState) (op : UAsyncOp) : Bool :=
  match op with
  | .waitQueue _ _ | .proxyFence | .warpSync | .mbarArriveExpect _ _ | .mbarAsyncTx _ _ _
  | .globalDataWrite | .gpuReleaseFence => true
  | .issueAsync qid rRes wRes sRead sWrite reqFence =>
      let inOrderWaw := spec.sameQueueWriteInOrderMask.testBit qid
      let wawForbidden := if inOrderWaw then st.otherQueuesWriteRes qid else st.allWriteRes
      let fenceOk := !reqFence || !st.needsProxyFence
      let rawOk := (rRes &&& st.allWriteRes) == 0
      let wawOk := (wRes &&& wawForbidden) == 0
      let smemReadOk := (sRead &&& (st.allAsyncSmemWrites ||| st.mbarPendingSmem)) == 0
      let smemWriteOk := (sWrite &&& st.allAsyncSmemReads) == 0
      fenceOk && rawOk && wawOk && smemReadOk && smemWriteOk
  | .syncAlu rRes wRes _ =>
      (((rRes ||| wRes) &&& st.allWriteRes) == 0)
  | .ctaBarrier =>
      !spec.barrierDrainsSharedWrites || (st.allAsyncSmemWrites == 0)
  | .sharedAccess regMask isR isW =>
      let asyncOk := (!isR || ((regMask &&& (st.allAsyncSmemWrites ||| st.mbarPendingSmem)) == 0)) &&
                     (!isW || ((regMask &&& st.allAsyncSmemReads) == 0))
      let epochOk :=
        (!isW || ((regMask &&& st.smemEpochReads) == 0)) &&
        (!isR || ((regMask &&& st.smemEpochWrites) == 0))
      asyncOk && epochOk
  | .mbarWait _ badParity =>
      !badParity && (st.mbarDeficitBytes == 0)
  | .crossCtaSignal isReleaseStore =>
      isReleaseStore || !st.globalDirty

def stepQueueConcrete (q : UQueue) (keep : Nat) : UQueue :=
  { q with front := q.front.take keep }

def stepQueueAbstract (q : UQueue) (keep : Nat) : UQueue :=
  if keep ≤ q.front.length then { front := q.front.take keep, overflow := emptyUSlot }
  else q

def stepUniversalConcrete (st : UState) (op : UAsyncOp) : UState :=
  match op with
  | .issueAsync qid _ wRes sRead sWrite _ =>
      let q := st.getQ qid
      st.setQ qid { q with front := { writeRes := wRes, smemRead := sRead, smemWrite := sWrite } :: q.front }
  | .waitQueue qid keep =>
      st.setQ qid (stepQueueConcrete (st.getQ qid) keep)
  | .syncAlu _ _ setsFence =>
      { st with needsProxyFence := st.needsProxyFence || setsFence }
  | .proxyFence =>
      { st with needsProxyFence := false }
  | .warpSync => st
  | .ctaBarrier =>
      -- CTA-local barrier (`__syncthreads()`) clears CTA shared-memory epochs ONLY;
      -- it does NOT fence cross-CTA `globalDirty` global stores across SMs/GPCs!
      { st with smemEpochReads := 0, smemEpochWrites := 0 }
  | .sharedAccess regMask isR isW =>
      { st with
        smemEpochReads := if isR then st.smemEpochReads ||| regMask else st.smemEpochReads
        smemEpochWrites := if isW then st.smemEpochWrites ||| regMask else st.smemEpochWrites }
  | .mbarArriveExpect stageMask expBytes =>
      { st with
        mbarPendingSmem := st.mbarPendingSmem ||| stageMask
        mbarDeficitBytes := st.mbarDeficitBytes + expBytes }
  | .mbarAsyncTx _ txBytes pred =>
      if pred then { st with mbarDeficitBytes := st.mbarDeficitBytes - txBytes } else st
  | .mbarWait stageMask _ =>
      { st with mbarPendingSmem := uMaskClear st.mbarPendingSmem stageMask }
  | .globalDataWrite =>
      { st with globalDirty := true }
  | .gpuReleaseFence =>
      { st with globalDirty := false }
  | .crossCtaSignal isRel =>
      if isRel then { st with globalDirty := false } else st

def stepUniversalAbstract (st : UState) (op : UAsyncOp) : UState :=
  match op with
  | .waitQueue qid keep =>
      st.setQ qid (stepQueueAbstract (st.getQ qid) keep)
  | _ => stepUniversalConcrete st op

def UniversalTraceSafe (spec : HwSpec) : UState → List UAsyncOp → Prop
  | _, [] => True
  | st, op :: ops => stepUniversalSafe spec st op = true ∧ UniversalTraceSafe spec (stepUniversalConcrete st op) ops

def runUniversalBlock : UState → List UAsyncOp → UState
  | st, [] => st
  | st, op :: ops => runUniversalBlock (stepUniversalConcrete st op) ops

def concreteExecBlockSafe (spec : HwSpec) : UState → List UAsyncOp → Option UState
  | st, [] => some st
  | st, op :: ops =>
      if stepUniversalSafe spec st op then
        concreteExecBlockSafe spec (stepUniversalConcrete st op) ops
      else
        none

def abstractExecBlockSafe (spec : HwSpec) : UState → List UAsyncOp → Option UState
  | st, [] => some st
  | st, op :: ops =>
      if stepUniversalSafe spec st op then
        abstractExecBlockSafe spec (stepUniversalAbstract st op) ops
      else
        none

structure UniversalBlock where
  ops : List UAsyncOp
  succs : List Nat
  deriving Repr, Inhabited

abbrev UniversalCfg := List UniversalBlock

inductive UniversalCfgReachable (spec : HwSpec) (cfg : UniversalCfg) : Nat → UState → Prop where
  | entry : UniversalCfgReachable spec cfg 0 emptyUState
  | step {pc succ : Nat} {bb : UniversalBlock} {st : UState} :
      UniversalCfgReachable spec cfg pc st →
      cfg[pc]? = some bb →
      UniversalTraceSafe spec st bb.ops →
      succ ∈ bb.succs →
      UniversalCfgReachable spec cfg succ (runUniversalBlock st bb.ops)

def UniversalCfgSafe (spec : HwSpec) (cfg : UniversalCfg) : Prop :=
  ∀ pc st bb,
    UniversalCfgReachable spec cfg pc st →
    cfg[pc]? = some bb →
    UniversalTraceSafe spec st bb.ops

-- ===========================================================================
-- 3. Universal Monotonicity, `PosTrie` Soundness & Witness Refutation
-- ===========================================================================

def uStateLe (a b : UState) : Bool :=
  uQueueLe a.q0 b.q0 &&
  uQueueLe a.q1 b.q1 &&
  uQueueLe a.q2 b.q2 &&
  (!a.needsProxyFence || b.needsProxyFence) &&
  (!a.globalDirty || b.globalDirty) &&
  ((a.smemEpochReads &&& b.smemEpochReads) == a.smemEpochReads) &&
  ((a.smemEpochWrites &&& b.smemEpochWrites) == a.smemEpochWrites) &&
  ((a.mbarPendingSmem &&& b.mbarPendingSmem) == a.mbarPendingSmem) &&
  (a.mbarDeficitBytes == b.mbarDeficitBytes)

def uConcretizes (c a : UState) : Bool :=
  (c.q0.overflow == emptyUSlot) &&
  (c.q1.overflow == emptyUSlot) &&
  (c.q2.overflow == emptyUSlot) &&
  uStateLe c a

private theorem u_mask_refl (a : Nat) : ((a &&& a) == a) = true := by
  rw [land_eq_left_iff_subset]; intro _ hk; exact hk

private theorem u_mask_zero (b : Nat) : ((0 &&& b) == 0) = true := by
  rw [land_eq_left_iff_subset]; intro k hk; rw [Nat.zero_testBit] at hk; cases hk

private theorem u_mask_trans {a b c : Nat}
    (hab : ((a &&& b) == a) = true) (hbc : ((b &&& c) == b) = true) :
    ((a &&& c) == a) = true := by
  have h1 := (land_eq_left_iff_subset a b).mp hab
  have h2 := (land_eq_left_iff_subset b c).mp hbc
  rw [land_eq_left_iff_subset]; intro k hk; exact h2 k (h1 k hk)

private theorem u_mask_ior {a1 b1 a2 b2 : Nat}
    (h1 : ((a1 &&& b1) == a1) = true) (h2 : ((a2 &&& b2) == a2) = true) :
    (((a1 ||| a2) &&& (b1 ||| b2)) == (a1 ||| a2)) = true := by
  have hs1 := (land_eq_left_iff_subset a1 b1).mp h1
  have hs2 := (land_eq_left_iff_subset a2 b2).mp h2
  rw [land_eq_left_iff_subset]; intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true] at hk ⊢
  rcases hk with hk1 | hk2
  · exact Or.inl (hs1 k hk1)
  · exact Or.inr (hs2 k hk2)

private theorem u_mask_ior_left {x y z : Nat} (h : ((x &&& y) == x) = true) :
    ((x &&& (y ||| z)) == x) = true := by
  have hs := (land_eq_left_iff_subset x y).mp h
  rw [land_eq_left_iff_subset]; intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true]; exact Or.inl (hs k hk)

private theorem u_mask_ior_right {x y z : Nat} (h : ((x &&& z) == x) = true) :
    ((x &&& (y ||| z)) == x) = true := by
  have hs := (land_eq_left_iff_subset x z).mp h
  rw [land_eq_left_iff_subset]; intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true]; exact Or.inr (hs k hk)

private theorem u_mask_ior_sub {x1 x2 y : Nat}
    (h1 : ((x1 &&& y) == x1) = true) (h2 : ((x2 &&& y) == x2) = true) :
    (((x1 ||| x2) &&& y) == (x1 ||| x2)) = true := by
  have hs1 := (land_eq_left_iff_subset x1 y).mp h1
  have hs2 := (land_eq_left_iff_subset x2 y).mp h2
  rw [land_eq_left_iff_subset]; intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true] at hk
  rcases hk with hk1 | hk2
  · exact hs1 k hk1
  · exact hs2 k hk2

private theorem u_mask_clear_sub {a b c : Nat} (h : ((a &&& b) == a) = true) :
    (((uMaskClear a c) &&& (uMaskClear b c)) == (uMaskClear a c)) = true := by
  have hs := (land_eq_left_iff_subset a b).mp h
  rw [land_eq_left_iff_subset]; intro k hk
  unfold uMaskClear at hk ⊢
  rw [Nat.testBit_xor, Nat.testBit_and] at hk ⊢
  cases ha : a.testBit k
  · rw [ha] at hk; cases hk
  · have hb := hs k ha
    rw [ha] at hk
    rw [hb]
    cases hc : c.testBit k <;> (rw [hc] at hk; exact hk)

private theorem u_disj_sub {r a b : Nat}
    (hsub : ((a &&& b) == a) = true) (hdisj : ((r &&& b) == 0) = true) :
    ((r &&& a) == 0) = true := by
  have hs := (land_eq_left_iff_subset a b).mp hsub
  rw [land_eq_zero_iff_no_common_bit] at hdisj ⊢
  intro k ⟨hr, ha⟩; exact hdisj k ⟨hr, hs k ha⟩

private theorem u_eq_zero_of_sub_zero {a : Nat} (h : ((a &&& 0) == a) = true) : a = 0 := by
  have hs := (land_eq_left_iff_subset a 0).mp h
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.zero_testBit]
  cases hk : a.testBit k
  · rfl
  · have hz := hs k hk; rw [Nat.zero_testBit] at hz; cases hz

private theorem uSlotLe_refl (s : USlot) : uSlotLe s s = true :=
  u_and_join (u_and_join (u_mask_refl _) (u_mask_refl _)) (u_mask_refl _)

private theorem uSlotLe_empty (s : USlot) : uSlotLe emptyUSlot s = true :=
  u_and_join (u_and_join (u_mask_zero _) (u_mask_zero _)) (u_mask_zero _)

private theorem uSlotLe_trans {a b c : USlot}
    (hab : uSlotLe a b = true) (hbc : uSlotLe b c = true) : uSlotLe a c = true := by
  obtain ⟨h12a, h3a⟩ := u_and_split hab; obtain ⟨h1a, h2a⟩ := u_and_split h12a
  obtain ⟨h12b, h3b⟩ := u_and_split hbc; obtain ⟨h1b, h2b⟩ := u_and_split h12b
  exact u_and_join (u_and_join (u_mask_trans h1a h1b) (u_mask_trans h2a h2b)) (u_mask_trans h3a h3b)

private theorem uSlotLe_ior {a1 b1 a2 b2 : USlot}
    (h1 : uSlotLe a1 b1 = true) (h2 : uSlotLe a2 b2 = true) :
    uSlotLe (uSlotJoin a1 a2) (uSlotJoin b1 b2) = true := by
  obtain ⟨h12a, h3a⟩ := u_and_split h1; obtain ⟨h1a, h2a⟩ := u_and_split h12a
  obtain ⟨h12b, h3b⟩ := u_and_split h2; obtain ⟨h1b, h2b⟩ := u_and_split h12b
  exact u_and_join (u_and_join (u_mask_ior h1a h1b) (u_mask_ior h2a h2b)) (u_mask_ior h3a h3b)

private theorem uSlotLe_join_left {x y z : USlot} (h : uSlotLe x y = true) :
    uSlotLe x (uSlotJoin y z) = true := by
  obtain ⟨h12, h3⟩ := u_and_split h; obtain ⟨h1, h2⟩ := u_and_split h12
  exact u_and_join (u_and_join (u_mask_ior_left h1) (u_mask_ior_left h2)) (u_mask_ior_left h3)

private theorem uSlotLe_join_right {x y z : USlot} (h : uSlotLe x z = true) :
    uSlotLe x (uSlotJoin y z) = true := by
  obtain ⟨h12, h3⟩ := u_and_split h; obtain ⟨h1, h2⟩ := u_and_split h12
  exact u_and_join (u_and_join (u_mask_ior_right h1) (u_mask_ior_right h2)) (u_mask_ior_right h3)

private theorem uSlotLe_join_sub {x1 x2 y : USlot}
    (h1 : uSlotLe x1 y = true) (h2 : uSlotLe x2 y = true) :
    uSlotLe (uSlotJoin x1 x2) y = true := by
  obtain ⟨h12a, h3a⟩ := u_and_split h1; obtain ⟨h1a, h2a⟩ := u_and_split h12a
  obtain ⟨h12b, h3b⟩ := u_and_split h2; obtain ⟨h1b, h2b⟩ := u_and_split h12b
  exact u_and_join (u_and_join (u_mask_ior_sub h1a h1b) (u_mask_ior_sub h2a h2b)) (u_mask_ior_sub h3a h3b)

private theorem uQueueLeTail_empty (oy : USlot) : ∀ ys, uQueueLeTail oy emptyUSlot ys = true
  | [] => uSlotLe_empty oy
  | y :: yr => u_and_join (uSlotLe_empty y) (uQueueLeTail_empty oy yr)

private theorem uQueueLeTail_ov {oy ox : USlot} :
    ∀ {ys}, uQueueLeTail oy ox ys = true → uSlotLe ox oy = true
  | [], h => h
  | _ :: _yr, h => uQueueLeTail_ov (u_and_split h).2

private theorem uQueueLeTail_mono {o1 o2 oy : USlot} (ho : uSlotLe o1 o2 = true) :
    ∀ {zs}, uQueueLeTail oy o2 zs = true → uQueueLeTail oy o1 zs = true
  | [], h => uSlotLe_trans ho h
  | _ :: _zr, h =>
      let ⟨h1, h2⟩ := u_and_split h
      u_and_join (uSlotLe_trans ho h1) (uQueueLeTail_mono ho h2)

private theorem uQueueLeTail_trans {ox oy oz : USlot} :
    ∀ {ys zs}, uQueueLeTail oy ox ys = true → uQueueLeAux ys zs oy oz = true → uQueueLeTail oz ox zs = true
  | [], _, h1, h2 => uQueueLeTail_mono h1 h2
  | _ :: _yr, [], h1, h2 => uQueueLeTail_trans (u_and_split h1).2 (u_and_split h2).2
  | _ :: _yr, _ :: _zr, h1, h2 =>
      let ⟨hxy, hr1⟩ := u_and_split h1; let ⟨hyz, hr2⟩ := u_and_split h2
      u_and_join (uSlotLe_trans hxy hyz) (uQueueLeTail_trans hr1 hr2)

private theorem uQueueLeAux_trans {ox oy oz : USlot} :
    ∀ {xs ys zs}, uQueueLeAux xs ys ox oy = true → uQueueLeAux ys zs oy oz = true → uQueueLeAux xs zs ox oz = true
  | [], _, _, hab, hbc => uQueueLeTail_trans hab hbc
  | _ :: _xr, [], [], hab, hbc =>
      let ⟨h1, h2⟩ := u_and_split hab
      u_and_join (uSlotLe_trans h1 hbc) (uQueueLeAux_trans h2 hbc)
  | _ :: _xr, [], _ :: _zr, hab, hbc =>
      let ⟨h1, h2⟩ := u_and_split hab; let ⟨hc1, hc2⟩ := u_and_split hbc
      u_and_join (uSlotLe_trans h1 hc1) (uQueueLeAux_trans h2 hc2)
  | _ :: _xr, _ :: _yr, [], hab, hbc =>
      let ⟨h1, h2⟩ := u_and_split hab; let ⟨hc1, hc2⟩ := u_and_split hbc
      u_and_join (uSlotLe_trans h1 hc1) (uQueueLeAux_trans h2 hc2)
  | _ :: _xr, _ :: _yr, _ :: _zr, hab, hbc =>
      let ⟨h1, h2⟩ := u_and_split hab; let ⟨hc1, hc2⟩ := u_and_split hbc
      u_and_join (uSlotLe_trans h1 hc1) (uQueueLeAux_trans h2 hc2)

private theorem uQueueLe_summary {a b : UQueue} (h : uQueueLe a b = true) :
    uSlotLe a.summary b.summary = true := by
  rcases a with ⟨xs, ox⟩; rcases b with ⟨ys, oy⟩
  unfold uQueueLe UQueue.summary at *
  dsimp only [] at h ⊢
  induction xs generalizing ys with
  | nil =>
      have hov := uQueueLeTail_ov h
      have hnil : uSlotLe (uListUnion []) (uSlotJoin (uListUnion ys) oy) = true := uSlotLe_empty _
      exact uSlotLe_join_sub hnil (uSlotLe_join_right hov)
  | cons x xr ih =>
      cases ys with
      | nil =>
          obtain ⟨hx, hrest⟩ := u_and_split h
          have ihSub := ih [] hrest
          have hxSub : uSlotLe x (uSlotJoin (uListUnion []) oy) = true := uSlotLe_join_right hx
          have hxrSub : uSlotLe (uListUnion xr) (uSlotJoin (uListUnion []) oy) = true :=
            uSlotLe_trans (uSlotLe_join_left (uSlotLe_refl _)) ihSub
          have hoxSub : uSlotLe ox (uSlotJoin (uListUnion []) oy) = true :=
            uSlotLe_trans (uSlotLe_join_right (uSlotLe_refl _)) ihSub
          exact uSlotLe_join_sub (uSlotLe_join_sub hxSub hxrSub) hoxSub
      | cons y yr =>
          obtain ⟨hxy, hrest⟩ := u_and_split h
          have ihSub := ih yr hrest
          let tgt := uSlotJoin (uSlotJoin y (uListUnion yr)) oy
          have hxTgt : uSlotLe x tgt = true := uSlotLe_join_left (uSlotLe_join_left hxy)
          have htailTgt : uSlotLe (uSlotJoin (uListUnion yr) oy) tgt = true :=
            uSlotLe_join_sub
              (uSlotLe_join_left (uSlotLe_join_right (uSlotLe_refl _)))
              (uSlotLe_join_right (uSlotLe_refl _))
          have ihTgt : uSlotLe (uSlotJoin (uListUnion xr) ox) tgt = true :=
            uSlotLe_trans ihSub htailTgt
          have hxrTgt : uSlotLe (uListUnion xr) tgt = true :=
            uSlotLe_trans (uSlotLe_join_left (uSlotLe_refl _)) ihTgt
          have hoxTgt : uSlotLe ox tgt = true :=
            uSlotLe_trans (uSlotLe_join_right (uSlotLe_refl _)) ihTgt
          exact uSlotLe_join_sub (uSlotLe_join_sub hxTgt hxrTgt) hoxTgt

private theorem uQueueLe_trans {a b c : UQueue}
    (hab : uQueueLe a b = true) (hbc : uQueueLe b c = true) : uQueueLe a c = true :=
  uQueueLeAux_trans hab hbc

private theorem uQueueLeAux_take_empty_ov :
    ∀ (n : Nat) {xs ys : List USlot} {oy : USlot},
      n ≤ ys.length →
      uQueueLeAux xs ys emptyUSlot oy = true →
      uQueueLeAux (xs.take n) (ys.take n) emptyUSlot emptyUSlot = true
  | 0, _, _, _, _, _ => uSlotLe_empty emptyUSlot
  | _ + 1, _, [], _, hlen, _ => False.elim (by simp at hlen)
  | k + 1, [], y :: yr, _, _, _ => uQueueLeTail_empty emptyUSlot ((y :: yr).take (k + 1))
  | k + 1, _ :: xr, _ :: yr, _, hlen, h =>
      let ⟨h1, h2⟩ := u_and_split h
      have hlen' : k ≤ yr.length := by simp at hlen; omega
      u_and_join h1 (uQueueLeAux_take_empty_ov k hlen' h2)

private theorem uQueueLeAux_take_left :
    ∀ (n : Nat) {xs ys : List USlot} {oy : USlot},
      uQueueLeAux xs ys emptyUSlot oy = true →
      uQueueLeAux (xs.take n) ys emptyUSlot oy = true
  | 0, _, ys, oy, _ => uQueueLeTail_empty oy ys
  | _ + 1, [], ys, oy, _ => uQueueLeTail_empty oy ys
  | k + 1, _ :: _xr, [], _, h =>
      let ⟨h1, h2⟩ := u_and_split h
      u_and_join h1 (uQueueLeAux_take_left k h2)
  | k + 1, _ :: _xr, _ :: _yr, _, h =>
      let ⟨h1, h2⟩ := u_and_split h
      u_and_join h1 (uQueueLeAux_take_left k h2)

private theorem stepQueue_concretizes {qc qa : UQueue} (keep : Nat)
    (hov : (qc.overflow == emptyUSlot) = true) (hle : uQueueLe qc qa = true) :
    ((stepQueueConcrete qc keep).overflow == emptyUSlot) = true ∧
    uQueueLe (stepQueueConcrete qc keep) (stepQueueAbstract qa keep) = true := by
  have hovEq : qc.overflow = emptyUSlot := of_decide_eq_true hov
  refine ⟨hov, ?_⟩
  unfold uQueueLe at hle ⊢
  rw [hovEq] at hle
  by_cases hk : keep ≤ qa.front.length
  · simp only [stepQueueAbstract, hk, ↓reduceIte, stepQueueConcrete]
    have hq' := uQueueLeAux_take_empty_ov keep hk hle
    rw [hovEq]; exact hq'
  · simp only [stepQueueAbstract, hk, ↓reduceIte, stepQueueConcrete]
    have hq' := uQueueLeAux_take_left keep hle
    rw [hovEq]; exact hq'

private theorem unpack_uStateLe {a b : UState} (h : uStateLe a b = true) :
    uQueueLe a.q0 b.q0 = true ∧
    uQueueLe a.q1 b.q1 = true ∧
    uQueueLe a.q2 b.q2 = true ∧
    (!a.needsProxyFence || b.needsProxyFence) = true ∧
    (!a.globalDirty || b.globalDirty) = true ∧
    ((a.smemEpochReads &&& b.smemEpochReads) == a.smemEpochReads) = true ∧
    ((a.smemEpochWrites &&& b.smemEpochWrites) == a.smemEpochWrites) = true ∧
    ((a.mbarPendingSmem &&& b.mbarPendingSmem) == a.mbarPendingSmem) = true ∧
    (a.mbarDeficitBytes == b.mbarDeficitBytes) = true := by
  obtain ⟨h18, h9⟩ := u_and_split h
  obtain ⟨h17, h8⟩ := u_and_split h18
  obtain ⟨h16, h7⟩ := u_and_split h17
  obtain ⟨h15, h6⟩ := u_and_split h16
  obtain ⟨h14, h5⟩ := u_and_split h15
  obtain ⟨h13, h4⟩ := u_and_split h14
  obtain ⟨h12, h3⟩ := u_and_split h13
  obtain ⟨h1, h2⟩ := u_and_split h12
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩

private theorem pack_uStateLe {a b : UState}
    (h1 : uQueueLe a.q0 b.q0 = true)
    (h2 : uQueueLe a.q1 b.q1 = true)
    (h3 : uQueueLe a.q2 b.q2 = true)
    (h4 : (!a.needsProxyFence || b.needsProxyFence) = true)
    (h5 : (!a.globalDirty || b.globalDirty) = true)
    (h6 : ((a.smemEpochReads &&& b.smemEpochReads) == a.smemEpochReads) = true)
    (h7 : ((a.smemEpochWrites &&& b.smemEpochWrites) == a.smemEpochWrites) = true)
    (h8 : ((a.mbarPendingSmem &&& b.mbarPendingSmem) == a.mbarPendingSmem) = true)
    (h9 : (a.mbarDeficitBytes == b.mbarDeficitBytes) = true) :
    uStateLe a b = true :=
  u_and_join (u_and_join (u_and_join (u_and_join (u_and_join (u_and_join (u_and_join (u_and_join h1 h2) h3) h4) h5) h6) h7) h8) h9

private theorem bool_imp_trans {x y z : Bool}
    (hxy : (!x || y) = true) (hyz : (!y || z) = true) : (!x || z) = true := by
  cases x <;> cases y <;> cases z
  all_goals
    simp only [Bool.not_true, Bool.not_false, Bool.false_or, Bool.true_or] at hxy hyz ⊢
    try (first | rfl | exact hxy | exact hyz)

theorem uStateLe_trans {a b c : UState}
    (hab : uStateLe a b = true) (hbc : uStateLe b c = true) : uStateLe a c = true := by
  obtain ⟨q0a, q1a, q2a, fa, gda, era, ewa, mpa, mda⟩ := unpack_uStateLe hab
  obtain ⟨q0b, q1b, q2b, fb, gdb, erb, ewb, mpb, mdb⟩ := unpack_uStateLe hbc
  have mdc : (a.mbarDeficitBytes == c.mbarDeficitBytes) = true := by
    have e1 := of_decide_eq_true mda; have e2 := of_decide_eq_true mdb
    exact decide_eq_true (e1.trans e2)
  exact pack_uStateLe (uQueueLe_trans q0a q0b) (uQueueLe_trans q1a q1b) (uQueueLe_trans q2a q2b)
    (bool_imp_trans fa fb) (bool_imp_trans gda gdb)
    (u_mask_trans era erb) (u_mask_trans ewa ewb) (u_mask_trans mpa mpb) mdc

theorem uConcretizes_trans {c a b : UState}
    (hca : uConcretizes c a = true) (hab : uStateLe a b = true) : uConcretizes c b = true := by
  obtain ⟨h13, hle⟩ := u_and_split hca
  exact u_and_join h13 (uStateLe_trans hle hab)

theorem stepUniversalSafe_mono {spec : HwSpec} {a b : UState} {op : UAsyncOp}
    (hle : uStateLe a b = true) (hs : stepUniversalSafe spec b op = true) :
    stepUniversalSafe spec a op = true := by
  obtain ⟨hq0, hq1, hq2, hf, hgd, her, hew, hmp, hmd⟩ := unpack_uStateLe hle
  obtain ⟨s0w12, s0sw⟩ := u_and_split (uQueueLe_summary hq0); obtain ⟨s0wr, s0sr⟩ := u_and_split s0w12
  obtain ⟨s1w12, s1sw⟩ := u_and_split (uQueueLe_summary hq1); obtain ⟨s1wr, s1sr⟩ := u_and_split s1w12
  obtain ⟨s2w12, s2sw⟩ := u_and_split (uQueueLe_summary hq2); obtain ⟨s2wr, s2sr⟩ := u_and_split s2w12
  have allWrSub : ((a.allWriteRes &&& b.allWriteRes) == a.allWriteRes) = true :=
    u_mask_ior s0wr (u_mask_ior s1wr s2wr)
  have allSrSub : ((a.allAsyncSmemReads &&& b.allAsyncSmemReads) == a.allAsyncSmemReads) = true :=
    u_mask_ior s0sr (u_mask_ior s1sr s2sr)
  have allSwSub' : ((a.allAsyncSmemWrites &&& b.allAsyncSmemWrites) == a.allAsyncSmemWrites) = true :=
    u_mask_ior s0sw (u_mask_ior s1sw s2sw)
  cases op with
  | waitQueue _ _ | proxyFence | warpSync | mbarArriveExpect _ _ | mbarAsyncTx _ _ _
  | globalDataWrite | gpuReleaseFence => rfl
  | crossCtaSignal isRel =>
      unfold stepUniversalSafe at hs ⊢
      cases isRel with
      | true => rfl
      | false =>
          cases haG : a.globalDirty <;> cases hbG : b.globalDirty
          all_goals
            rw [haG, hbG] at hgd; rw [hbG] at hs
            simp only [Bool.not_true, Bool.not_false, Bool.false_or, Bool.true_or] at hgd hs ⊢
            try (first | rfl | exact hgd | exact hs)
  | syncAlu _ _ _ => exact u_disj_sub allWrSub hs
  | ctaBarrier =>
      unfold stepUniversalSafe at hs ⊢
      cases hbd : spec.barrierDrainsSharedWrites with
      | false => rfl
      | true =>
          rw [hbd] at hs
          simp only [Bool.not_true, Bool.false_or] at hs ⊢
          have hb0 : b.allAsyncSmemWrites = 0 := of_decide_eq_true hs
          rw [hb0] at allSwSub'
          exact decide_eq_true (u_eq_zero_of_sub_zero allSwSub')
  | mbarWait _ badParity =>
      unfold stepUniversalSafe at hs ⊢
      obtain ⟨hbp, hdef⟩ := u_and_split hs
      have hmdEq : a.mbarDeficitBytes = b.mbarDeficitBytes := of_decide_eq_true hmd
      rw [hmdEq]
      exact u_and_join hbp hdef
  | issueAsync qid rRes wRes sRead sWrite reqFence =>
      unfold stepUniversalSafe at hs ⊢
      obtain ⟨h14, h5⟩ := u_and_split hs
      obtain ⟨h13, h4⟩ := u_and_split h14
      obtain ⟨h12, h3⟩ := u_and_split h13
      obtain ⟨h1, h2⟩ := u_and_split h12
      have hfA : (!reqFence || !a.needsProxyFence) = true := by
        cases reqFence with
        | false => rfl
        | true =>
            cases haF : a.needsProxyFence <;> cases hbF : b.needsProxyFence
            all_goals
              rw [haF, hbF] at hf; rw [hbF] at h1
              simp only [Bool.not_true, Bool.not_false, Bool.false_or, Bool.true_or] at hf h1 ⊢
              try (first | rfl | exact hf | exact h1)
      have hrawA := u_disj_sub allWrSub h2
      have otherSub : ((a.otherQueuesWriteRes qid &&& b.otherQueuesWriteRes qid) == a.otherQueuesWriteRes qid) = true := by
        cases qid with
        | zero => exact u_mask_ior s1wr s2wr
        | succ q' =>
            cases q' with
            | zero => exact u_mask_ior s0wr s2wr
            | succ _ => exact u_mask_ior s0wr s1wr
      have hwawA : ((wRes &&& (if spec.sameQueueWriteInOrderMask.testBit qid then a.otherQueuesWriteRes qid else a.allWriteRes)) == 0) = true := by
        cases hio : spec.sameQueueWriteInOrderMask.testBit qid
        · rw [hio] at h3; simp only [Bool.false_eq_true, ↓reduceIte] at h3 ⊢
          exact u_disj_sub allWrSub h3
        · rw [hio] at h3; simp only [↓reduceIte] at h3 ⊢
          exact u_disj_sub otherSub h3
      have hsrA := u_disj_sub (u_mask_ior allSwSub' hmp) h4
      have hswA := u_disj_sub allSrSub h5
      exact u_and_join (u_and_join (u_and_join (u_and_join hfA hrawA) hwawA) hsrA) hswA
  | sharedAccess regMask isR isW =>
      unfold stepUniversalSafe at hs ⊢
      obtain ⟨hasync, hepoch⟩ := u_and_split hs
      obtain ⟨hasR, hasW⟩ := u_and_split hasync
      have hasRA : (!isR || ((regMask &&& (a.allAsyncSmemWrites ||| a.mbarPendingSmem)) == 0)) = true := by
        cases isR with
        | false => rfl
        | true =>
            simp only [Bool.not_true, Bool.false_or] at hasR ⊢
            exact u_disj_sub (u_mask_ior allSwSub' hmp) hasR
      have hasWA : (!isW || ((regMask &&& a.allAsyncSmemReads) == 0)) = true := by
        cases isW with
        | false => rfl
        | true =>
            simp only [Bool.not_true, Bool.false_or] at hasW ⊢
            exact u_disj_sub allSrSub hasW
      have hepA : ((!isW || ((regMask &&& a.smemEpochReads) == 0)) &&
                   (!isR || ((regMask &&& a.smemEpochWrites) == 0))) = true := by
        obtain ⟨hepW, hepR⟩ := u_and_split hepoch
        have hepWA : (!isW || ((regMask &&& a.smemEpochReads) == 0)) = true := by
          cases isW with
          | false => rfl
          | true =>
              simp only [Bool.not_true, Bool.false_or] at hepW ⊢
              exact u_disj_sub her hepW
        have hepRA : (!isR || ((regMask &&& a.smemEpochWrites) == 0)) = true := by
          cases isR with
          | false => rfl
          | true =>
              simp only [Bool.not_true, Bool.false_or] at hepR ⊢
              exact u_disj_sub hew hepR
        exact u_and_join hepWA hepRA
      exact u_and_join (u_and_join hasRA hasWA) hepA

theorem stepUniversal_concretizes {c a : UState} (op : UAsyncOp)
    (hc : uConcretizes c a = true) :
    uConcretizes (stepUniversalConcrete c op) (stepUniversalAbstract a op) = true := by
  obtain ⟨h13, hle⟩ := u_and_split hc
  obtain ⟨h12, ho2⟩ := u_and_split h13
  obtain ⟨ho0, ho1⟩ := u_and_split h12
  obtain ⟨hq0, hq1, hq2, hf, hgd, her, hew, hmp, hmd⟩ := unpack_uStateLe hle
  have hmdEq : c.mbarDeficitBytes = a.mbarDeficitBytes := of_decide_eq_true hmd
  cases op with
  | issueAsync qid _ wRes sRead sWrite _ =>
      let sl : USlot := { writeRes := wRes, smemRead := sRead, smemWrite := sWrite }
      have hsl : uSlotLe sl sl = true := uSlotLe_refl sl
      cases qid with
      | zero =>
          exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
            (pack_uStateLe (u_and_join hsl hq0) hq1 hq2 hf hgd her hew hmp hmd)
      | succ q' =>
          cases q' with
          | zero =>
              exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
                (pack_uStateLe hq0 (u_and_join hsl hq1) hq2 hf hgd her hew hmp hmd)
          | succ _ =>
              exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
                (pack_uStateLe hq0 hq1 (u_and_join hsl hq2) hf hgd her hew hmp hmd)
  | waitQueue qid keep =>
      cases qid with
      | zero =>
          obtain ⟨ho0', hq0'⟩ := stepQueue_concretizes keep ho0 hq0
          exact u_and_join (u_and_join (u_and_join ho0' ho1) ho2)
            (pack_uStateLe hq0' hq1 hq2 hf hgd her hew hmp hmd)
      | succ q' =>
          cases q' with
          | zero =>
              obtain ⟨ho1', hq1'⟩ := stepQueue_concretizes keep ho1 hq1
              exact u_and_join (u_and_join (u_and_join ho0 ho1') ho2)
                (pack_uStateLe hq0 hq1' hq2 hf hgd her hew hmp hmd)
          | succ _ =>
              obtain ⟨ho2', hq2'⟩ := stepQueue_concretizes keep ho2 hq2
              exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2')
                (pack_uStateLe hq0 hq1 hq2' hf hgd her hew hmp hmd)
  | syncAlu _ _ setsFence =>
      have hf' : (!(c.needsProxyFence || setsFence) || (a.needsProxyFence || setsFence)) = true := by
        cases hcF : c.needsProxyFence <;> cases haF : a.needsProxyFence <;> cases setsFence <;>
          rw [hcF, haF] at hf <;> first | rfl | cases hf
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 hf' hgd her hew hmp hmd)
  | proxyFence =>
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 rfl hgd her hew hmp hmd)
  | warpSync => exact hc
  | ctaBarrier =>
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 hf hgd (u_mask_zero _) (u_mask_zero _) hmp hmd)
  | sharedAccess regMask isR isW =>
      have her' : (((if isR then c.smemEpochReads ||| regMask else c.smemEpochReads) &&&
                    (if isR then a.smemEpochReads ||| regMask else a.smemEpochReads)) ==
                   (if isR then c.smemEpochReads ||| regMask else c.smemEpochReads)) = true := by
        cases isR <;> simp only [Bool.false_eq_true, ↓reduceIte]
        · exact her
        · exact u_mask_ior her (u_mask_refl _)
      have hew' : (((if isW then c.smemEpochWrites ||| regMask else c.smemEpochWrites) &&&
                    (if isW then a.smemEpochWrites ||| regMask else a.smemEpochWrites)) ==
                   (if isW then c.smemEpochWrites ||| regMask else c.smemEpochWrites)) = true := by
        cases isW <;> simp only [Bool.false_eq_true, ↓reduceIte]
        · exact hew
        · exact u_mask_ior hew (u_mask_refl _)
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 hf hgd her' hew' hmp hmd)
  | mbarArriveExpect stageMask expBytes =>
      have hmd' : (c.mbarDeficitBytes + expBytes == a.mbarDeficitBytes + expBytes) = true := by
        rw [hmdEq]; exact decide_eq_true rfl
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 hf hgd her hew (u_mask_ior hmp (u_mask_refl stageMask)) hmd')
  | mbarAsyncTx _ txBytes pred =>
      cases pred with
      | false => exact hc
      | true =>
          simp only [stepUniversalAbstract, stepUniversalConcrete, ↓reduceIte]
          have hmd' : (c.mbarDeficitBytes - txBytes == a.mbarDeficitBytes - txBytes) = true := by
            rw [hmdEq]; exact decide_eq_true rfl
          exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
            (pack_uStateLe hq0 hq1 hq2 hf hgd her hew hmp hmd')
  | mbarWait _ _ =>
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 hf hgd her hew (u_mask_clear_sub hmp) hmd)
  | globalDataWrite =>
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 hf rfl her hew hmp hmd)
  | gpuReleaseFence =>
      exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
        (pack_uStateLe hq0 hq1 hq2 hf rfl her hew hmp hmd)
  | crossCtaSignal isRel =>
      cases isRel with
      | false => exact hc
      | true =>
          simp only [stepUniversalAbstract, stepUniversalConcrete, ↓reduceIte]
          exact u_and_join (u_and_join (u_and_join ho0 ho1) ho2)
            (pack_uStateLe hq0 hq1 hq2 hf rfl her hew hmp hmd)

theorem abstractExecBlockSafe_concretizes {spec : HwSpec} {c a a' : UState} {ops : List UAsyncOp}
    (hc : uConcretizes c a = true)
    (hex : abstractExecBlockSafe spec a ops = some a') :
    UniversalTraceSafe spec c ops ∧ uConcretizes (runUniversalBlock c ops) a' = true := by
  induction ops generalizing c a with
  | nil =>
      unfold abstractExecBlockSafe at hex
      injection hex with heq; subst heq; exact ⟨trivial, hc⟩
  | cons op rest ih =>
      unfold abstractExecBlockSafe at hex
      cases hsa : stepUniversalSafe spec a op with
      | false => rw [hsa] at hex; cases hex
      | true =>
          rw [hsa] at hex; simp only [↓reduceIte] at hex
          have hsc := stepUniversalSafe_mono (u_and_split hc).2 hsa
          obtain ⟨htr, hcOut⟩ := ih (stepUniversal_concretizes op hc) hex
          exact ⟨⟨hsc, htr⟩, hcOut⟩

def checkUniversalSuccsTrieLe (stOut : UState) (t : PosTrie UState) : List Nat → Bool
  | [] => true
  | s :: rest =>
      match t.get s with
      | none => false
      | some stSucc => uStateLe stOut stSucc && checkUniversalSuccsTrieLe stOut t rest

private theorem checkUniversalSuccsTrieLe_mem {stOut : UState} {t : PosTrie UState}
    {succs : List Nat} {s : Nat}
    (hmem : s ∈ succs) (hok : checkUniversalSuccsTrieLe stOut t succs = true) :
    ∃ stSucc, t.get s = some stSucc ∧ uStateLe stOut stSucc = true := by
  induction succs with
  | nil => cases hmem
  | cons hd tl ih =>
      unfold checkUniversalSuccsTrieLe at hok
      cases hg : t.get hd with
      | none => rw [hg] at hok; cases hok
      | some stHd =>
          rw [hg] at hok
          obtain ⟨h1, h2⟩ := u_and_split hok
          cases hmem with
          | head => exact ⟨stHd, hg, h1⟩
          | tail _ htl => exact ih htl h2

def checkUniversalBlocksTrie (spec : HwSpec) (t : PosTrie UState) : Nat → UniversalCfg → Bool
  | _, [] => true
  | idx, bb :: rest =>
      match t.get idx with
      | none => false
      | some stIn =>
          match abstractExecBlockSafe spec stIn bb.ops with
          | none => false
          | some stOut =>
              checkUniversalSuccsTrieLe stOut t bb.succs &&
              checkUniversalBlocksTrie spec t (idx + 1) rest

private theorem checkUniversalBlocksTrie_at {spec : HwSpec} {t : PosTrie UState} {base : Nat} {blks : UniversalCfg}
    (hok : checkUniversalBlocksTrie spec t base blks = true) :
    ∀ k bb, blks[k]? = some bb →
      ∃ stIn stOut,
        t.get (base + k) = some stIn ∧
        abstractExecBlockSafe spec stIn bb.ops = some stOut ∧
        checkUniversalSuccsTrieLe stOut t bb.succs = true := by
  induction blks generalizing base with
  | nil => intro _ _ hk; simp at hk
  | cons hd tl ih =>
      unfold checkUniversalBlocksTrie at hok
      cases hg : t.get base with
      | none => rw [hg] at hok; cases hok
      | some stIn =>
          rw [hg] at hok; dsimp only [] at hok
          cases hex : abstractExecBlockSafe spec stIn hd.ops with
          | none => rw [hex] at hok; cases hok
          | some stOut =>
              rw [hex] at hok
              obtain ⟨h1, h2⟩ := u_and_split hok
              intro k bb hk
              cases k with
              | zero =>
                  simp only [List.getElem?_cons_zero] at hk
                  injection hk with heq; subst heq
                  simp only [Nat.add_zero]
                  exact ⟨stIn, stOut, hg, hex, h1⟩
              | succ k' =>
                  simp only [List.getElem?_cons_succ] at hk
                  have hsub := ih h2 k' bb hk
                  have hidx : base + 1 + k' = base + (k' + 1) := by omega
                  rw [hidx] at hsub; exact hsub

def checkUniversalCfgTrieSafe (spec : HwSpec) (cfg : UniversalCfg) (t : PosTrie UState) : Bool :=
  match cfg with
  | [] => true
  | _ =>
      let entryOk := match t.get 0 with
        | none => false
        | some st0 => uStateLe emptyUState st0
      entryOk && checkUniversalBlocksTrie spec t 0 cfg

/-- **Master Constructive Soundness Theorem (`UniversalCfgSafe`)**:
Proves asynchronous queue safety, `mbarrier` `expect_tx` exactness, proxy-fence discipline, and
cross-warp shared-memory barrier safety for **ANY** GPU architecture `spec : HwSpec`! -/
theorem checkUniversalCfgTrieSafe_sound {spec : HwSpec} {cfg : UniversalCfg} {t : PosTrie UState}
    (h : checkUniversalCfgTrieSafe spec cfg t = true) : UniversalCfgSafe spec cfg := by
  cases cfg with
  | nil => intro _ _ _ _ hbb; simp at hbb
  | cons b0 brest =>
      unfold checkUniversalCfgTrieSafe at h
      obtain ⟨he0, hb0⟩ := u_and_split h
      cases hg0 : t.get 0 with
      | none => rw [hg0] at he0; cases he0
      | some st0 =>
          rw [hg0] at he0
          have hblks := checkUniversalBlocksTrie_at hb0
          have hreachInv : ∀ pc st, UniversalCfgReachable spec (b0 :: brest) pc st →
              pc < (b0 :: brest).length →
              ∃ stIn, t.get pc = some stIn ∧ uConcretizes st stIn = true := by
            intro pc st hreach
            induction hreach with
            | entry =>
                intro _
                have hc0 : uConcretizes emptyUState st0 = true :=
                  u_and_join (u_and_join (u_and_join rfl rfl) rfl) he0
                exact ⟨st0, hg0, hc0⟩
            | @step p s bbP stP _ hbbP _ hsMem ih =>
                intro _
                have hpLt : p < (b0 :: brest).length :=
                  if hlt : p < (b0 :: brest).length then hlt
                  else False.elim (by
                    have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
                    rw [hn] at hbbP; cases hbbP)
                obtain ⟨stInP, hstInP, hcP⟩ := ih hpLt
                obtain ⟨stInP', stOutP, hstInP', hexP, hsuccP⟩ := hblks p bbP hbbP
                simp only [Nat.zero_add] at hstInP'
                rw [hstInP] at hstInP'; injection hstInP' with heqS; subst heqS
                obtain ⟨_, hcOut⟩ := abstractExecBlockSafe_concretizes hcP hexP
                obtain ⟨stSucc, hstSucc, hleEdge⟩ := checkUniversalSuccsTrieLe_mem hsMem hsuccP
                exact ⟨stSucc, hstSucc, uConcretizes_trans hcOut hleEdge⟩
          intro pc st bb hreach hbb
          have hpcLt : pc < (b0 :: brest).length :=
            if hlt : pc < (b0 :: brest).length then hlt
            else False.elim (by
              have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
              rw [hn] at hbb; cases hbb)
          obtain ⟨stIn, hstIn, hc⟩ := hreachInv pc st hreach hpcLt
          obtain ⟨stIn', _, hstIn', hex, _⟩ := hblks pc bb hbb
          simp only [Nat.zero_add] at hstIn'
          rw [hstIn] at hstIn'; injection hstIn' with heqS; subst heqS
          exact (abstractExecBlockSafe_concretizes hc hex).1

-- ===========================================================================
-- 4. Universal Concrete Counterexample Path Refutation
-- ===========================================================================

structure UniversalFailWitness where
  blocks : List Nat
  deriving Repr, DecidableEq, Inhabited

theorem concreteExecBlockSafe_sound {spec : HwSpec} {st st' : UState} {ops : List UAsyncOp}
    (h : concreteExecBlockSafe spec st ops = some st') :
    UniversalTraceSafe spec st ops ∧ runUniversalBlock st ops = st' := by
  induction ops generalizing st with
  | nil =>
      unfold concreteExecBlockSafe at h
      injection h with heq; subst heq; exact ⟨trivial, rfl⟩
  | cons op rest ih =>
      unfold concreteExecBlockSafe at h
      cases hs : stepUniversalSafe spec st op with
      | false => rw [hs] at h; cases h
      | true =>
          rw [hs] at h; simp only [↓reduceIte] at h
          obtain ⟨htr, hrun⟩ := ih h
          exact ⟨⟨hs, htr⟩, hrun⟩

private theorem concreteExecBlockSafe_none_not_safe {spec : HwSpec} {st : UState} {ops : List UAsyncOp}
    (hn : (concreteExecBlockSafe spec st ops).isNone = true) :
    ¬ UniversalTraceSafe spec st ops := by
  induction ops generalizing st with
  | nil => simp [concreteExecBlockSafe] at hn
  | cons op rest ih =>
      intro ⟨hs, htr⟩
      unfold concreteExecBlockSafe at hn
      rw [hs] at hn; simp only [↓reduceIte] at hn
      exact ih hn htr

def replayUniversalWitnessAux (spec : HwSpec) (cfg : UniversalCfg) : UState → Nat → List Nat → Bool
  | st, cur, [] =>
      match cfg[cur]? with
      | none => false
      | some bb => (concreteExecBlockSafe spec st bb.ops).isNone
  | st, cur, next :: rest =>
      match cfg[cur]? with
      | none => false
      | some bb =>
          if decide (next ∈ bb.succs) then
            match concreteExecBlockSafe spec st bb.ops with
            | none => false
            | some st' => replayUniversalWitnessAux spec cfg st' next rest
          else
            false

def checkUniversalFailWitness (spec : HwSpec) (cfg : UniversalCfg) (w : UniversalFailWitness) : Bool :=
  match w.blocks with
  | [] => false
  | b0 :: rest => (b0 == 0) && replayUniversalWitnessAux spec cfg emptyUState b0 rest

private theorem replayUniversalWitnessAux_refutes {spec : HwSpec} {cfg : UniversalCfg} {st : UState}
    {cur : Nat} {rest : List Nat}
    (hreach : UniversalCfgReachable spec cfg cur st)
    (hw : replayUniversalWitnessAux spec cfg st cur rest = true)
    (hsafe : UniversalCfgSafe spec cfg) : False := by
  induction rest generalizing st cur with
  | nil =>
      unfold replayUniversalWitnessAux at hw
      cases hbb : cfg[cur]? with
      | none => rw [hbb] at hw; cases hw
      | some bb =>
          rw [hbb] at hw
          exact concreteExecBlockSafe_none_not_safe hw (hsafe cur st bb hreach hbb)
  | cons next tail ih =>
      unfold replayUniversalWitnessAux at hw
      cases hbb : cfg[cur]? with
      | none => rw [hbb] at hw; cases hw
      | some bb =>
          rw [hbb] at hw; dsimp only [] at hw
          by_cases hmem : next ∈ bb.succs
          · simp only [decide_eq_true hmem, ↓reduceIte] at hw
            cases hex : concreteExecBlockSafe spec st bb.ops with
            | none => rw [hex] at hw; cases hw
            | some st' =>
                rw [hex] at hw
                obtain ⟨htr, hrun⟩ := concreteExecBlockSafe_sound hex
                have hreachNext : UniversalCfgReachable spec cfg next st' := by
                  rw [← hrun]
                  exact UniversalCfgReachable.step hreach hbb htr hmem
                exact ih hreachNext hw
          · simp [decide_eq_false hmem] at hw

/-- **Master Universal Refutation Theorem**:
Replaying a concrete path `w` on `UniversalCfg` proves `¬ UniversalCfgSafe spec cfg` for ANY `spec : HwSpec`! -/
theorem checkUniversalFailWitness_not_safe {spec : HwSpec} {cfg : UniversalCfg} {w : UniversalFailWitness}
    (h : checkUniversalFailWitness spec cfg w = true) : ¬ UniversalCfgSafe spec cfg := by
  intro hsafe
  unfold checkUniversalFailWitness at h
  cases hblks : w.blocks with
  | nil => rw [hblks] at h; cases h
  | cons b0 rest =>
      rw [hblks] at h
      obtain ⟨h1, h2⟩ := u_and_split h
      have hb0 : b0 = 0 := of_decide_eq_true h1
      subst hb0
      exact replayUniversalWitnessAux_refutes UniversalCfgReachable.entry h2 hsafe

/-- Certified demonstration 1: Reusing `cub::TempStorage` (`sharedAccess 1 true true`) back-to-back
with only `warpSync` (`__syncwarp()`) instead of `ctaBarrier` (`__syncthreads()`) is refuted! -/
theorem universal_cub_temp_storage_race_refuted :
    ¬ UniversalCfgSafe nvidiaHopperSm90Spec [
      { ops := [.sharedAccess 1 true true, .warpSync, .sharedAccess 1 true true], succs := [] }
    ] :=
  checkUniversalFailWitness_not_safe (w := ⟨[0]⟩) (by decide)

/-- Certified demonstration 2: Skipping a predicated TMA copy (`mbarAsyncTx 1 8192 false`) after
`mbarArriveExpect 1 16384` leaves `8192B` deficit and refutes `mbarWait`! -/
theorem universal_conditional_tma_expect_tx_deadlock_refuted :
    ¬ UniversalCfgSafe nvidiaHopperSm90Spec [
      { ops := [.mbarArriveExpect 1 16384, .mbarAsyncTx 1 8192 true, .mbarAsyncTx 1 8192 false, .mbarWait 1 false],
        succs := [] }
    ] :=
  checkUniversalFailWitness_not_safe (w := ⟨[0]⟩) (by decide)

/-- Certified demonstration 3: Same-queue `vmcnt` (`qid = 0`) WAW is accepted on `amdCdna3Gfx942Spec`
(`sameQueueWriteInOrderMask = 1`) yet rejected on `nvidiaHopperSm90Spec` (`sameQueueWriteInOrderMask = 0`)
from the **exact same `UniversalCfgSafe` engine**! -/
theorem universal_spec_distinguishes_in_order_waw :
    let wawCfg : UniversalCfg := [{ ops := [.issueAsync 0 0 1 0 0, .issueAsync 0 0 1 0 0], succs := [] }]
    let invTrie : PosTrie UState := PosTrie.ofList [emptyUState]
    checkUniversalCfgTrieSafe amdCdna3Gfx942Spec wawCfg invTrie = true ∧
    ¬ UniversalCfgSafe nvidiaHopperSm90Spec wawCfg :=
  ⟨by decide, checkUniversalFailWitness_not_safe (w := ⟨[0]⟩) (by decide)⟩

/-- Certified demonstration 4: Split-K global zeroing (`globalDataWrite`) followed by CTA-local
`__syncthreads()` (`ctaBarrier`) and a plain relaxed lock store (`crossCtaSignal false`) is refuted! -/
theorem universal_cross_cta_missing_release_fence_refuted :
    ¬ UniversalCfgSafe nvidiaHopperSm90Spec [
      { ops := [.globalDataWrite, .ctaBarrier, .crossCtaSignal false], succs := [] }
    ] :=
  checkUniversalFailWitness_not_safe (w := ⟨[0]⟩) (by decide)

end OpLean.Hardware

