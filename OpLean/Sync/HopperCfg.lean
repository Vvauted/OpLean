/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.FastCfgCert

/-!
# NVIDIA Hopper / Blackwell (`sm_90a` / `sm_100a`) Cyclic CFG Asynchronous Pipeline Verifier (`OpLean.Sync.HopperCfg`)

Zero-Mathlib, constructive (`[propext, Quot.sound]` only) scoreboard & barrier state machine over
arbitrary multi-block / cyclic Hopper PTX and CuTe warpgroup CFGs (`FlashMLA`, `DeepGEMM`,
`FlashAttention-3`):

1. **WGMMA Commit-Group FIFO (`wgmma.fence`, `wgmma.mma_async`, `wgmma.commit_group`, `wgmma.wait_group N`)**:
   - Tracks uncommitted accumulator bitmask (`uncommitted.accMask`) and SMEM descriptor stages
     (`uncommitted.smemMask`), plus committed FIFO slots `wgmmaQueue : List HopperWgmmaSlot`.
   - Enforces `wgmma.fence.sync.aligned` (`cute::warpgroup_arrive()`) before `wgmma.mma_async` after
     any SIMT ALU accumulator write (`needsFence`).
   - Rejects SIMT ALU / epilogue `st.shared` / `st.global` reads or writes on in-flight WGMMA
     accumulators (`uncommitted` or any slot remaining after `wgmma.wait_group N`).
   - Rejects overwriting a shared-memory descriptor stage while any uncommitted or unawaited WGMMA
     group still reads from that SMEM stage (WAR hazard).
2. **`cp.async` & TMA / `mbarrier` Stage Readiness (`tmaPendingMask`, `cpQueue`)**:
   - Tracks asynchronous TMA (`cp.async.bulk`) and `cp.async` stage fills (`tmaPendingMask`,
     `cpUncommitted`, `cpQueue`), rejecting premature `wgmma.mma_async` or `ld.shared` reads before
     `mbarrier.try_wait.parity` / `cp.async.wait_group N`.
3. **Constructive Master Theorems (`[propext, Quot.sound]`)**:
   - `checkHopperCfgTrieSafe_sound`: $O(B \log B)$ `PosTrie` inductive invariant verifier.
   - `hopperQueueJoin_wait_exact`: `MOP = MFP` merge distributivity of `wgmma.wait_group N`.
   - `checkHopperFailWitness_not_safe`: concrete counterexample path refutation (`¬ HopperCfgSafe`).
-/

@[expose] public section

namespace OpLean.Sync

open OpLean.AMDGPU

/-! ## 1. Hopper Asynchronous Instructions & Pipeline Scoreboard State -/

def natMaskClear (a clear : Nat) : Nat :=
  a ^^^ (a &&& clear)

theorem testBit_natMaskClear (a clear k : Nat) :
    (natMaskClear a clear).testBit k = (a.testBit k && !(clear.testBit k)) := by
  unfold natMaskClear
  rw [Nat.testBit_xor, Nat.testBit_and]
  cases a.testBit k <;> cases clear.testBit k <;> rfl

inductive HopperInstr where
  | wgmmaFence
  | wgmmaIssue (accMask smemStageMask : Nat)
  | wgmmaCommit
  | wgmmaWait (keep : Nat)
  | simtAlu (readAccMask writeAccMask : Nat)
  | tmaLoad (smemStageMask : Nat)
  | mbarrierWait (smemStageMask : Nat) (isConstParityInLoop : Bool := false)
  | cpAsyncLoad (smemStageMask : Nat)
  | cpAsyncCommit
  | cpAsyncWait (keep : Nat)
  | smemRead (smemStageMask : Nat)
  | smemWrite (smemStageMask : Nat)
  | ctaBarrier
  deriving Repr, DecidableEq, Inhabited

structure HopperWgmmaSlot where
  accMask : Nat := 0
  smemMask : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def emptyWgmmaSlot : HopperWgmmaSlot := {}

def wgmmaSlotJoin (a b : HopperWgmmaSlot) : HopperWgmmaSlot where
  accMask := a.accMask ||| b.accMask
  smemMask := a.smemMask ||| b.smemMask

def wgmmaSlotLe (a b : HopperWgmmaSlot) : Bool :=
  ((a.accMask &&& b.accMask) == a.accMask) &&
  ((a.smemMask &&& b.smemMask) == a.smemMask)

def wgmmaQueueAccMask : List HopperWgmmaSlot → Nat
  | [] => 0
  | s :: rest => s.accMask ||| wgmmaQueueAccMask rest

def wgmmaQueueSmemMask : List HopperWgmmaSlot → Nat
  | [] => 0
  | s :: rest => s.smemMask ||| wgmmaQueueSmemMask rest

def natQueueMask : List Nat → Nat
  | [] => 0
  | m :: rest => m ||| natQueueMask rest

structure HopperState where
  needsFence : Bool := false
  uncommitted : HopperWgmmaSlot := {}
  wgmmaQueue : List HopperWgmmaSlot := []
  wgmmaOverflow : HopperWgmmaSlot := {}
  tmaPendingMask : Nat := 0
  cpUncommitted : Nat := 0
  cpQueue : List Nat := []
  deriving Repr, DecidableEq, Inhabited

def emptyHopperState : HopperState := {}

def HopperState.inFlightAccMask (st : HopperState) : Nat :=
  st.uncommitted.accMask ||| (wgmmaQueueAccMask st.wgmmaQueue ||| st.wgmmaOverflow.accMask)

def HopperState.inFlightWgmmaSmem (st : HopperState) : Nat :=
  st.uncommitted.smemMask ||| (wgmmaQueueSmemMask st.wgmmaQueue ||| st.wgmmaOverflow.smemMask)

def HopperState.pendingSmemFill (st : HopperState) : Nat :=
  st.tmaPendingMask ||| st.cpUncommitted ||| natQueueMask st.cpQueue

def stepHopperSafe (st : HopperState) (op : HopperInstr) : Bool :=
  match op with
  | .wgmmaFence | .wgmmaCommit | .wgmmaWait _ | .cpAsyncCommit | .cpAsyncWait _ => true
  | .ctaBarrier => true
  | .wgmmaIssue _ smemStage =>
      !st.needsFence &&
      ((smemStage &&& st.pendingSmemFill) == 0)
  | .simtAlu rAcc wAcc =>
      (((rAcc ||| wAcc) &&& st.inFlightAccMask) == 0)
  | .tmaLoad smemStage =>
      ((smemStage &&& st.inFlightWgmmaSmem) == 0)
  | .mbarrierWait _ badConstParity =>
      !badConstParity
  | .cpAsyncLoad smemStage =>
      ((smemStage &&& st.inFlightWgmmaSmem) == 0)
  | .smemRead smemStage =>
      ((smemStage &&& st.pendingSmemFill) == 0)
  | .smemWrite smemStage =>
      ((smemStage &&& st.inFlightWgmmaSmem) == 0)

def stepHopperNext (st : HopperState) (op : HopperInstr) : HopperState :=
  match op with
  | .wgmmaFence =>
      { st with needsFence := false }
  | .wgmmaIssue accM smemM =>
      { st with
        uncommitted := wgmmaSlotJoin st.uncommitted { accMask := accM, smemMask := smemM } }
  | .wgmmaCommit =>
      { st with
        uncommitted := emptyWgmmaSlot
        wgmmaQueue := st.uncommitted :: st.wgmmaQueue }
  | .wgmmaWait keep =>
      { st with wgmmaQueue := st.wgmmaQueue.take keep }
  | .simtAlu _ wAcc =>
      { st with needsFence := st.needsFence || (wAcc != 0) }
  | .tmaLoad smemM =>
      { st with tmaPendingMask := st.tmaPendingMask ||| smemM }
  | .mbarrierWait smemM _ =>
      { st with tmaPendingMask := natMaskClear st.tmaPendingMask smemM }
  | .cpAsyncLoad smemM =>
      { st with cpUncommitted := st.cpUncommitted ||| smemM }
  | .cpAsyncCommit =>
      { st with cpUncommitted := 0, cpQueue := st.cpUncommitted :: st.cpQueue }
  | .cpAsyncWait keep =>
      { st with cpQueue := st.cpQueue.take keep }
  | .smemRead _ => st
  | .smemWrite _ => st
  | .ctaBarrier => st

def absStepHopperNext (st : HopperState) (op : HopperInstr) : HopperState :=
  match op with
  | .wgmmaWait keep =>
      if keep ≤ st.wgmmaQueue.length then
        { st with wgmmaQueue := st.wgmmaQueue.take keep, wgmmaOverflow := emptyWgmmaSlot }
      else
        st
  | _ => stepHopperNext st op

def absHopperExecBlockSafe : HopperState → List HopperInstr → Option HopperState
  | st, [] => some st
  | st, op :: ops =>
      if stepHopperSafe st op then
        absHopperExecBlockSafe (absStepHopperNext st op) ops
      else
        none

def HopperTraceSafe : HopperState → List HopperInstr → Prop
  | _, [] => True
  | st, op :: ops => stepHopperSafe st op = true ∧ HopperTraceSafe (stepHopperNext st op) ops

def runHopperBlock : HopperState → List HopperInstr → HopperState
  | st, [] => st
  | st, op :: ops => runHopperBlock (stepHopperNext st op) ops

def hopperExecBlockSafe : HopperState → List HopperInstr → Option HopperState
  | st, [] => some st
  | st, op :: ops =>
      if stepHopperSafe st op then
        hopperExecBlockSafe (stepHopperNext st op) ops
      else
        none

theorem hopperExecBlockSafe_sound {st st' : HopperState} {ops : List HopperInstr}
    (h : hopperExecBlockSafe st ops = some st') :
    HopperTraceSafe st ops ∧ runHopperBlock st ops = st' := by
  induction ops generalizing st with
  | nil =>
      unfold hopperExecBlockSafe at h
      injection h with heq
      subst heq
      exact ⟨trivial, rfl⟩
  | cons op rest ih =>
      unfold hopperExecBlockSafe at h
      cases hs : stepHopperSafe st op with
      | false => rw [hs] at h; cases h
      | true =>
          rw [hs] at h
          simp only [↓reduceIte] at h
          obtain ⟨htr, hrun⟩ := ih h
          exact ⟨⟨hs, htr⟩, hrun⟩

structure HopperBasicBlock where
  ops : List HopperInstr
  succs : List Nat
  deriving Repr, Inhabited

abbrev HopperCfg := List HopperBasicBlock

inductive HopperCfgReachable (cfg : HopperCfg) : Nat → HopperState → Prop where
  | entry : HopperCfgReachable cfg 0 emptyHopperState
  | step {pc succ : Nat} {bb : HopperBasicBlock} {st : HopperState} :
      HopperCfgReachable cfg pc st →
      cfg[pc]? = some bb →
      HopperTraceSafe st bb.ops →
      succ ∈ bb.succs →
      HopperCfgReachable cfg succ (runHopperBlock st bb.ops)

def HopperCfgSafe (cfg : HopperCfg) : Prop :=
  ∀ pc st bb,
    HopperCfgReachable cfg pc st →
    cfg[pc]? = some bb →
    HopperTraceSafe st bb.ops

/-! ## 2. Exact `MOP = MFP` Queue Join Distributivity & Monotonicity -/

def wgmmaQueueJoin : List HopperWgmmaSlot → List HopperWgmmaSlot → List HopperWgmmaSlot
  | [], ys => ys
  | xs, [] => xs
  | x :: xr, y :: yr => wgmmaSlotJoin x y :: wgmmaQueueJoin xr yr

def natQueueJoin : List Nat → List Nat → List Nat
  | [], ys => ys
  | xs, [] => xs
  | x :: xr, y :: yr => (x ||| y) :: natQueueJoin xr yr

/-- `MOP = MFP`: `wgmma.wait_group N` (`List.take N`) distributes strictly without precision loss
over `wgmmaQueueJoin`. -/
theorem hopperQueueJoin_wait_exact (q₁ q₂ : List HopperWgmmaSlot) (n : Nat) :
    (wgmmaQueueJoin q₁ q₂).take n = wgmmaQueueJoin (q₁.take n) (q₂.take n) := by
  induction n generalizing q₁ q₂ with
  | zero =>
      cases q₁ <;> cases q₂ <;> rfl
  | succ k ih =>
      cases q₁ with
      | nil =>
          cases q₂ <;> rfl
      | cons x xr =>
          cases q₂ with
          | nil => rfl
          | cons y yr =>
              simp [wgmmaQueueJoin, ih]

def wgmmaQueueLeTail (oy ox : HopperWgmmaSlot) : List HopperWgmmaSlot → Bool
  | [] => wgmmaSlotLe ox oy
  | y :: yr => wgmmaSlotLe ox y && wgmmaQueueLeTail oy ox yr

def wgmmaQueueLeAux (xs ys : List HopperWgmmaSlot) (ox oy : HopperWgmmaSlot) : Bool :=
  match xs with
  | [] => wgmmaQueueLeTail oy ox ys
  | x :: xr =>
      match ys with
      | [] => wgmmaSlotLe x oy && wgmmaQueueLeAux xr [] ox oy
      | y :: yr => wgmmaSlotLe x y && wgmmaQueueLeAux xr yr ox oy

def natQueueLe : List Nat → List Nat → Bool
  | [], _ => true
  | x :: xr, [] => (x == 0) && natQueueLe xr []
  | x :: xr, y :: yr => ((x &&& y) == x) && natQueueLe xr yr

def hopperStateLe (a b : HopperState) : Bool :=
  (!a.needsFence || b.needsFence) &&
  wgmmaSlotLe a.uncommitted b.uncommitted &&
  wgmmaQueueLeAux a.wgmmaQueue b.wgmmaQueue a.wgmmaOverflow b.wgmmaOverflow &&
  ((a.tmaPendingMask &&& b.tmaPendingMask) == a.tmaPendingMask) &&
  ((a.cpUncommitted &&& b.cpUncommitted) == a.cpUncommitted) &&
  natQueueLe a.cpQueue b.cpQueue

def hopperConcretizes (c a : HopperState) : Bool :=
  (c.wgmmaOverflow == emptyWgmmaSlot) && hopperStateLe c a

def hopperStateJoin (a b : HopperState) : HopperState where
  needsFence := a.needsFence || b.needsFence
  uncommitted := wgmmaSlotJoin a.uncommitted b.uncommitted
  wgmmaQueue := wgmmaQueueJoin a.wgmmaQueue b.wgmmaQueue
  wgmmaOverflow := wgmmaSlotJoin a.wgmmaOverflow b.wgmmaOverflow
  tmaPendingMask := a.tmaPendingMask ||| b.tmaPendingMask
  cpUncommitted := a.cpUncommitted ||| b.cpUncommitted
  cpQueue := natQueueJoin a.cpQueue b.cpQueue

private theorem mask_subset_refl (a : Nat) : ((a &&& a) == a) = true := by
  rw [land_eq_left_iff_subset]; intro _ hk; exact hk

private theorem mask_subset_zero (b : Nat) : ((0 &&& b) == 0) = true := by
  rw [land_eq_left_iff_subset]; intro k hk; rw [Nat.zero_testBit] at hk; cases hk

private theorem mask_eq_zero_of_subset_zero {x : Nat} (h : ((x &&& 0) == x) = true) : x = 0 := by
  have hs := (land_eq_left_iff_subset x 0).mp h
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.zero_testBit]
  cases hk : x.testBit k
  · rfl
  · have hz := hs k hk; rw [Nat.zero_testBit] at hz; cases hz

private theorem mask_subset_trans {a b c : Nat}
    (hab : ((a &&& b) == a) = true)
    (hbc : ((b &&& c) == b) = true) :
    ((a &&& c) == a) = true := by
  have h1 := (land_eq_left_iff_subset a b).mp hab
  have h2 := (land_eq_left_iff_subset b c).mp hbc
  rw [land_eq_left_iff_subset]
  intro k hk
  exact h2 k (h1 k hk)

private theorem mask_subset_ior {a1 b1 a2 b2 : Nat}
    (h1 : ((a1 &&& b1) == a1) = true)
    (h2 : ((a2 &&& b2) == a2) = true) :
    (((a1 ||| a2) &&& (b1 ||| b2)) == (a1 ||| a2)) = true := by
  have hs1 := (land_eq_left_iff_subset a1 b1).mp h1
  have hs2 := (land_eq_left_iff_subset a2 b2).mp h2
  rw [land_eq_left_iff_subset]
  intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true] at hk ⊢
  rcases hk with hk1 | hk2
  · exact Or.inl (hs1 k hk1)
  · exact Or.inr (hs2 k hk2)

private theorem mask_subset_clear {a b c : Nat}
    (h : ((a &&& b) == a) = true) :
    (((natMaskClear a c) &&& (natMaskClear b c)) == (natMaskClear a c)) = true := by
  have hs := (land_eq_left_iff_subset a b).mp h
  rw [land_eq_left_iff_subset]
  intro k hk
  rw [testBit_natMaskClear, Bool.and_eq_true] at hk ⊢
  exact ⟨hs k hk.1, hk.2⟩

private theorem mask_disjoint_of_subset {r a b : Nat}
    (hsub : ((a &&& b) == a) = true)
    (hdisj : ((r &&& b) == 0) = true) :
    ((r &&& a) == 0) = true := by
  have hs := (land_eq_left_iff_subset a b).mp hsub
  rw [land_eq_zero_iff_no_common_bit] at hdisj ⊢
  intro k ⟨hr, ha⟩
  exact hdisj k ⟨hr, hs k ha⟩

private theorem and_split {p q : Bool} (h : (p && q) = true) : p = true ∧ q = true :=
  Bool.and_eq_true_iff.mp h

private theorem and_join {p q : Bool} (hp : p = true) (hq : q = true) : (p && q) = true :=
  Bool.and_eq_true_iff.mpr ⟨hp, hq⟩

private theorem wgmmaSlotLe_trans {a b c : HopperWgmmaSlot}
    (hab : wgmmaSlotLe a b = true) (hbc : wgmmaSlotLe b c = true) :
    wgmmaSlotLe a c = true := by
  obtain ⟨ha1, hs1⟩ := and_split hab
  obtain ⟨ha2, hs2⟩ := and_split hbc
  exact and_join (mask_subset_trans ha1 ha2) (mask_subset_trans hs1 hs2)

private theorem mask_subset_ior_left {x y z : Nat}
    (h : ((x &&& y) == x) = true) :
    ((x &&& (y ||| z)) == x) = true := by
  have hs := (land_eq_left_iff_subset x y).mp h
  rw [land_eq_left_iff_subset]
  intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true]
  exact Or.inl (hs k hk)

private theorem mask_subset_ior_right {x y z : Nat}
    (h : ((x &&& z) == x) = true) :
    ((x &&& (y ||| z)) == x) = true := by
  have hs := (land_eq_left_iff_subset x z).mp h
  rw [land_eq_left_iff_subset]
  intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true]
  exact Or.inr (hs k hk)

private theorem mask_ior_subset {x1 x2 y : Nat}
    (h1 : ((x1 &&& y) == x1) = true)
    (h2 : ((x2 &&& y) == x2) = true) :
    (((x1 ||| x2) &&& y) == (x1 ||| x2)) = true := by
  have hs1 := (land_eq_left_iff_subset x1 y).mp h1
  have hs2 := (land_eq_left_iff_subset x2 y).mp h2
  rw [land_eq_left_iff_subset]
  intro k hk
  rw [Nat.testBit_or, Bool.or_eq_true] at hk
  rcases hk with hk1 | hk2
  · exact hs1 k hk1
  · exact hs2 k hk2

private theorem wgmmaSlotLe_empty_left (s : HopperWgmmaSlot) :
    wgmmaSlotLe emptyWgmmaSlot s = true :=
  and_join (mask_subset_zero _) (mask_subset_zero _)

private theorem wgmmaQueueLeTail_empty_left (oy : HopperWgmmaSlot) :
    ∀ ys, wgmmaQueueLeTail oy emptyWgmmaSlot ys = true
  | [] => wgmmaSlotLe_empty_left oy
  | y :: yr => and_join (wgmmaSlotLe_empty_left y) (wgmmaQueueLeTail_empty_left oy yr)

private theorem wgmmaQueueLeTail_ov {oy ox : HopperWgmmaSlot} :
    ∀ {ys}, wgmmaQueueLeTail oy ox ys = true → wgmmaSlotLe ox oy = true
  | [], h => h
  | _ :: _yr, h => wgmmaQueueLeTail_ov (and_split h).2

private theorem wgmmaQueueLeTail_mono_left {o1 o2 oy : HopperWgmmaSlot}
    (ho : wgmmaSlotLe o1 o2 = true) :
    ∀ {zs}, wgmmaQueueLeTail oy o2 zs = true → wgmmaQueueLeTail oy o1 zs = true
  | [], h => wgmmaSlotLe_trans ho h
  | _ :: _zr, h =>
      let ⟨h1, h2⟩ := and_split h
      and_join (wgmmaSlotLe_trans ho h1) (wgmmaQueueLeTail_mono_left ho h2)

private theorem wgmmaQueueLeTail_trans {ox oy oz : HopperWgmmaSlot} :
    ∀ {ys zs}, wgmmaQueueLeTail oy ox ys = true →
      wgmmaQueueLeAux ys zs oy oz = true →
      wgmmaQueueLeTail oz ox zs = true
  | [], _, h1, h2 => wgmmaQueueLeTail_mono_left h1 h2
  | _ :: _yr, [], h1, h2 =>
      wgmmaQueueLeTail_trans (and_split h1).2 (and_split h2).2
  | _ :: _yr, _ :: _zr, h1, h2 =>
      let ⟨hxy, hrest1⟩ := and_split h1
      let ⟨hyz, hrest2⟩ := and_split h2
      and_join (wgmmaSlotLe_trans hxy hyz) (wgmmaQueueLeTail_trans hrest1 hrest2)

private theorem wgmmaQueueLeAux_trans {ox oy oz : HopperWgmmaSlot} :
    ∀ {xs ys zs}, wgmmaQueueLeAux xs ys ox oy = true →
      wgmmaQueueLeAux ys zs oy oz = true →
      wgmmaQueueLeAux xs zs ox oz = true
  | [], _, _, hab, hbc => wgmmaQueueLeTail_trans hab hbc
  | _ :: _xr, [], [], hab, hbc =>
      let ⟨h1, h2⟩ := and_split hab
      and_join (wgmmaSlotLe_trans h1 hbc) (wgmmaQueueLeAux_trans h2 hbc)
  | _ :: _xr, [], _ :: _zr, hab, hbc =>
      let ⟨h1, h2⟩ := and_split hab
      let ⟨hc1, hc2⟩ := and_split hbc
      and_join (wgmmaSlotLe_trans h1 hc1) (wgmmaQueueLeAux_trans h2 hc2)
  | _ :: _xr, _ :: _yr, [], hab, hbc =>
      let ⟨h1, h2⟩ := and_split hab
      let ⟨hc1, hc2⟩ := and_split hbc
      and_join (wgmmaSlotLe_trans h1 hc1) (wgmmaQueueLeAux_trans h2 hc2)
  | _ :: _xr, _ :: _yr, _ :: _zr, hab, hbc =>
      let ⟨h1, h2⟩ := and_split hab
      let ⟨hc1, hc2⟩ := and_split hbc
      and_join (wgmmaSlotLe_trans h1 hc1) (wgmmaQueueLeAux_trans h2 hc2)

private theorem wgmmaQueueLeAux_masks {q1 q2 : List HopperWgmmaSlot} {o1 o2 : HopperWgmmaSlot}
    (h : wgmmaQueueLeAux q1 q2 o1 o2 = true) :
    (((wgmmaQueueAccMask q1 ||| o1.accMask) &&& (wgmmaQueueAccMask q2 ||| o2.accMask)) ==
      (wgmmaQueueAccMask q1 ||| o1.accMask)) = true ∧
    (((wgmmaQueueSmemMask q1 ||| o1.smemMask) &&& (wgmmaQueueSmemMask q2 ||| o2.smemMask)) ==
      (wgmmaQueueSmemMask q1 ||| o1.smemMask)) = true := by
  induction q1 generalizing q2 with
  | nil =>
      obtain ⟨ha, hs⟩ := and_split (wgmmaQueueLeTail_ov h)
      simp only [wgmmaQueueAccMask, wgmmaQueueSmemMask, Nat.zero_or]
      exact ⟨mask_subset_ior_right ha, mask_subset_ior_right hs⟩
  | cons x xr ih =>
      cases q2 with
      | nil =>
          obtain ⟨hx, hrest⟩ := and_split h
          obtain ⟨hxa, hxs⟩ := and_split hx
          obtain ⟨iha, ihs⟩ := ih hrest
          simp only [wgmmaQueueAccMask, wgmmaQueueSmemMask, Nat.or_assoc]
          exact ⟨mask_ior_subset (mask_subset_ior_right hxa) iha,
                 mask_ior_subset (mask_subset_ior_right hxs) ihs⟩
      | cons y yr =>
          obtain ⟨hxy, hrest⟩ := and_split h
          obtain ⟨hxa, hxs⟩ := and_split hxy
          obtain ⟨iha, ihs⟩ := ih hrest
          simp only [wgmmaQueueAccMask, wgmmaQueueSmemMask, Nat.or_assoc]
          exact ⟨mask_ior_subset (mask_subset_ior_left hxa) (mask_subset_ior_right iha),
                 mask_ior_subset (mask_subset_ior_left hxs) (mask_subset_ior_right ihs)⟩

private theorem wgmmaQueueLeAux_take_empty_ov :
    ∀ (n : Nat) {xs ys : List HopperWgmmaSlot} {oy : HopperWgmmaSlot},
      n ≤ ys.length →
      wgmmaQueueLeAux xs ys emptyWgmmaSlot oy = true →
      wgmmaQueueLeAux (xs.take n) (ys.take n) emptyWgmmaSlot emptyWgmmaSlot = true
  | 0, _, _, _, _, _ => wgmmaSlotLe_empty_left emptyWgmmaSlot
  | k + 1, xs, [], _, hlen, _ => False.elim (by simp at hlen)
  | k + 1, [], y :: yr, _, _, _ =>
      wgmmaQueueLeTail_empty_left emptyWgmmaSlot ((y :: yr).take (k + 1))
  | k + 1, _ :: xr, _ :: yr, _, hlen, h =>
      let ⟨h1, h2⟩ := and_split h
      have hlen' : k ≤ yr.length := by simp at hlen; omega
      and_join h1 (wgmmaQueueLeAux_take_empty_ov k hlen' h2)

private theorem wgmmaQueueLeAux_take_left :
    ∀ (n : Nat) {xs ys : List HopperWgmmaSlot} {oy : HopperWgmmaSlot},
      wgmmaQueueLeAux xs ys emptyWgmmaSlot oy = true →
      wgmmaQueueLeAux (xs.take n) ys emptyWgmmaSlot oy = true
  | 0, _, ys, oy, _ => wgmmaQueueLeTail_empty_left oy ys
  | _ + 1, [], ys, oy, _ => wgmmaQueueLeTail_empty_left oy ys
  | k + 1, _ :: _xr, [], _, h =>
      let ⟨h1, h2⟩ := and_split h
      and_join h1 (wgmmaQueueLeAux_take_left k h2)
  | k + 1, _ :: _xr, _ :: _yr, _, h =>
      let ⟨h1, h2⟩ := and_split h
      and_join h1 (wgmmaQueueLeAux_take_left k h2)

private theorem natQueueLe_empty_zero {q : List Nat}
    (h : natQueueLe q [] = true) : natQueueMask q = 0 := by
  induction q with
  | nil => rfl
  | cons x xr ih =>
      obtain ⟨hx0, hrest⟩ := and_split h
      have hx : x = 0 := of_decide_eq_true hx0
      subst hx
      simp [natQueueMask, ih hrest]

private theorem natQueueLe_mask {q1 q2 : List Nat}
    (h : natQueueLe q1 q2 = true) :
    ((natQueueMask q1 &&& natQueueMask q2) == natQueueMask q1) = true := by
  induction q1 generalizing q2 with
  | nil => exact mask_subset_zero _
  | cons x xr ih =>
      cases q2 with
      | nil =>
          rw [natQueueLe_empty_zero h]
          exact mask_subset_zero _
      | cons y yr =>
          obtain ⟨h1, h2⟩ := and_split h
          exact mask_subset_ior h1 (ih h2)

private theorem natQueueLe_take {q1 q2 : List Nat} (n : Nat)
    (h : natQueueLe q1 q2 = true) :
    natQueueLe (q1.take n) (q2.take n) = true := by
  induction n generalizing q1 q2 with
  | zero => rfl
  | succ k ih =>
      cases q1 with
      | nil => rfl
      | cons x xr =>
          cases q2 with
          | nil =>
              obtain ⟨h1, h2⟩ := and_split h
              have ih2 := ih h2
              rw [List.take_nil] at ih2
              exact and_join h1 ih2
          | cons y yr =>
              obtain ⟨h1, h2⟩ := and_split h
              exact and_join h1 (ih h2)

private theorem natQueueLe_trans {a b c : List Nat}
    (hab : natQueueLe a b = true) (hbc : natQueueLe b c = true) :
    natQueueLe a c = true := by
  induction a generalizing b c with
  | nil => rfl
  | cons x xr ih =>
      cases b with
      | nil =>
          obtain ⟨hab1, hab2⟩ := and_split hab
          have hx : x = 0 := of_decide_eq_true hab1
          subst hx
          have hnilC : natQueueLe [] c = true := rfl
          cases c with
          | nil =>
              exact and_join rfl (ih hab2 hnilC)
          | cons z zr =>
              exact and_join (mask_subset_zero z) (ih hab2 hnilC)
      | cons y yr =>
          obtain ⟨hab1, hab2⟩ := and_split hab
          cases c with
          | nil =>
              obtain ⟨hbc1, hbc2⟩ := and_split hbc
              have hy : y = 0 := of_decide_eq_true hbc1
              subst hy
              have hxz := mask_eq_zero_of_subset_zero hab1
              subst hxz
              exact and_join rfl (ih hab2 hbc2)
          | cons z zr =>
              obtain ⟨hbc1, hbc2⟩ := and_split hbc
              exact and_join (mask_subset_trans hab1 hbc1) (ih hab2 hbc2)

private theorem unpack_hopperStateLe {a b : HopperState} (h : hopperStateLe a b = true) :
    (!a.needsFence || b.needsFence) = true ∧
    wgmmaSlotLe a.uncommitted b.uncommitted = true ∧
    wgmmaQueueLeAux a.wgmmaQueue b.wgmmaQueue a.wgmmaOverflow b.wgmmaOverflow = true ∧
    ((a.tmaPendingMask &&& b.tmaPendingMask) == a.tmaPendingMask) = true ∧
    ((a.cpUncommitted &&& b.cpUncommitted) == a.cpUncommitted) = true ∧
    natQueueLe a.cpQueue b.cpQueue = true := by
  obtain ⟨h15, h6⟩ := and_split h
  obtain ⟨h14, h5⟩ := and_split h15
  obtain ⟨h13, h4⟩ := and_split h14
  obtain ⟨h12, h3⟩ := and_split h13
  obtain ⟨h1, h2⟩ := and_split h12
  exact ⟨h1, h2, h3, h4, h5, h6⟩

private theorem pack_hopperStateLe {a b : HopperState}
    (h1 : (!a.needsFence || b.needsFence) = true)
    (h2 : wgmmaSlotLe a.uncommitted b.uncommitted = true)
    (h3 : wgmmaQueueLeAux a.wgmmaQueue b.wgmmaQueue a.wgmmaOverflow b.wgmmaOverflow = true)
    (h4 : ((a.tmaPendingMask &&& b.tmaPendingMask) == a.tmaPendingMask) = true)
    (h5 : ((a.cpUncommitted &&& b.cpUncommitted) == a.cpUncommitted) = true)
    (h6 : natQueueLe a.cpQueue b.cpQueue = true) :
    hopperStateLe a b = true :=
  and_join (and_join (and_join (and_join (and_join h1 h2) h3) h4) h5) h6

theorem hopperStateLe_trans {a b c : HopperState}
    (hab : hopperStateLe a b = true) (hbc : hopperStateLe b c = true) :
    hopperStateLe a c = true := by
  obtain ⟨hf1, hu1, hq1, ht1, hcu1, hcq1⟩ := unpack_hopperStateLe hab
  obtain ⟨hf2, hu2, hq2, ht2, hcu2, hcq2⟩ := unpack_hopperStateLe hbc
  have hf3 : (!a.needsFence || c.needsFence) = true := by
    cases haF : a.needsFence <;> cases hbF : b.needsFence <;> cases hcF : c.needsFence
    all_goals
      rw [haF, hbF] at hf1
      rw [hbF, hcF] at hf2
      simp only [Bool.not_true, Bool.not_false, Bool.false_or, Bool.true_or] at hf1 hf2 ⊢
      try (first | rfl | exact hf1 | exact hf2)
  exact pack_hopperStateLe hf3 (wgmmaSlotLe_trans hu1 hu2) (wgmmaQueueLeAux_trans hq1 hq2)
    (mask_subset_trans ht1 ht2) (mask_subset_trans hcu1 hcu2) (natQueueLe_trans hcq1 hcq2)

theorem hopperConcretizes_trans {c a b : HopperState}
    (hca : hopperConcretizes c a = true) (hab : hopperStateLe a b = true) :
    hopperConcretizes c b = true := by
  obtain ⟨hov, hle⟩ := and_split hca
  exact and_join hov (hopperStateLe_trans hle hab)

theorem stepHopperSafe_mono {a b : HopperState} {op : HopperInstr}
    (hle : hopperStateLe a b = true) (hs : stepHopperSafe b op = true) :
    stepHopperSafe a op = true := by
  obtain ⟨hf, hu, hq, ht, hcu, hcq⟩ := unpack_hopperStateLe hle
  obtain ⟨hua, hus⟩ := and_split hu
  obtain ⟨hqa, hqs⟩ := wgmmaQueueLeAux_masks hq
  have hAccSub : ((a.inFlightAccMask &&& b.inFlightAccMask) == a.inFlightAccMask) = true :=
    mask_subset_ior hua hqa
  have hWgmmaSmemSub : ((a.inFlightWgmmaSmem &&& b.inFlightWgmmaSmem) == a.inFlightWgmmaSmem) = true :=
    mask_subset_ior hus hqs
  have hFillSub : ((a.pendingSmemFill &&& b.pendingSmemFill) == a.pendingSmemFill) = true :=
    mask_subset_ior (mask_subset_ior ht hcu) (natQueueLe_mask hcq)
  cases op with
  | wgmmaFence | wgmmaCommit | wgmmaWait _ | cpAsyncCommit | cpAsyncWait _ | ctaBarrier => rfl
  | mbarrierWait _ _ => exact hs
  | wgmmaIssue _ smemStage =>
      obtain ⟨hbnf, hbdisj⟩ := and_split hs
      have hanf : (!a.needsFence) = true := by
        cases haF : a.needsFence <;> cases hbF : b.needsFence
        all_goals
          rw [haF, hbF] at hf
          rw [hbF] at hbnf
          simp only [Bool.not_true, Bool.not_false, Bool.false_or, Bool.true_or] at hf hbnf ⊢
          try (first | rfl | exact hf | exact hbnf)
      exact and_join hanf (mask_disjoint_of_subset hFillSub hbdisj)
  | simtAlu _ _ =>
      exact mask_disjoint_of_subset hAccSub hs
  | tmaLoad _ | cpAsyncLoad _ | smemWrite _ =>
      exact mask_disjoint_of_subset hWgmmaSmemSub hs
  | smemRead _ =>
      exact mask_disjoint_of_subset hFillSub hs

theorem stepHopperConcretizes {c a : HopperState} (op : HopperInstr)
    (hc : hopperConcretizes c a = true) :
    hopperConcretizes (stepHopperNext c op) (absStepHopperNext a op) = true := by
  obtain ⟨hcov, hle⟩ := and_split hc
  have hcovEq : c.wgmmaOverflow = emptyWgmmaSlot := of_decide_eq_true hcov
  obtain ⟨hf, hu, hq, ht, hcu, hcq⟩ := unpack_hopperStateLe hle
  cases op with
  | wgmmaFence =>
      exact and_join hcov (pack_hopperStateLe rfl hu hq ht hcu hcq)
  | wgmmaIssue accM smemM =>
      obtain ⟨hua, hus⟩ := and_split hu
      have hu' : wgmmaSlotLe (wgmmaSlotJoin c.uncommitted { accMask := accM, smemMask := smemM })
          (wgmmaSlotJoin a.uncommitted { accMask := accM, smemMask := smemM }) = true :=
        and_join (mask_subset_ior hua (mask_subset_refl accM))
                 (mask_subset_ior hus (mask_subset_refl smemM))
      exact and_join hcov (pack_hopperStateLe hf hu' hq ht hcu hcq)
  | wgmmaCommit =>
      have hemp : wgmmaSlotLe emptyWgmmaSlot emptyWgmmaSlot = true :=
        wgmmaSlotLe_empty_left emptyWgmmaSlot
      exact and_join hcov (pack_hopperStateLe hf hemp (and_join hu hq) ht hcu hcq)
  | wgmmaWait keep =>
      rw [hcovEq] at hq
      by_cases hk : keep ≤ a.wgmmaQueue.length
      · simp only [absStepHopperNext, hk, ↓reduceIte, stepHopperNext]
        have hq' := wgmmaQueueLeAux_take_empty_ov keep hk hq
        have hqGoal : wgmmaQueueLeAux (c.wgmmaQueue.take keep) (a.wgmmaQueue.take keep)
            c.wgmmaOverflow emptyWgmmaSlot = true := by
          rw [hcovEq]; exact hq'
        exact and_join hcov (pack_hopperStateLe hf hu hqGoal ht hcu hcq)
      · simp only [absStepHopperNext, hk, ↓reduceIte, stepHopperNext]
        have hq' := wgmmaQueueLeAux_take_left keep hq
        have hqGoal : wgmmaQueueLeAux (c.wgmmaQueue.take keep) a.wgmmaQueue
            c.wgmmaOverflow a.wgmmaOverflow = true := by
          rw [hcovEq]; exact hq'
        exact and_join hcov (pack_hopperStateLe hf hu hqGoal ht hcu hcq)
  | simtAlu _ wAcc =>
      have hf' : (!(c.needsFence || (wAcc != 0)) || (a.needsFence || (wAcc != 0))) = true := by
        cases hcF : c.needsFence <;> cases haF : a.needsFence <;> cases hw : (wAcc != 0) <;>
          rw [hcF, haF] at hf <;> first | rfl | cases hf
      exact and_join hcov (pack_hopperStateLe hf' hu hq ht hcu hcq)
  | tmaLoad smemM =>
      exact and_join hcov (pack_hopperStateLe hf hu hq (mask_subset_ior ht (mask_subset_refl smemM)) hcu hcq)
  | mbarrierWait smemM _ =>
      exact and_join hcov (pack_hopperStateLe hf hu hq (mask_subset_clear ht) hcu hcq)
  | cpAsyncLoad smemM =>
      exact and_join hcov (pack_hopperStateLe hf hu hq ht (mask_subset_ior hcu (mask_subset_refl smemM)) hcq)
  | cpAsyncCommit =>
      exact and_join hcov (pack_hopperStateLe hf hu hq ht (mask_subset_zero _) (and_join hcu hcq))
  | cpAsyncWait keep =>
      exact and_join hcov (pack_hopperStateLe hf hu hq ht hcu (natQueueLe_take keep hcq))
  | smemRead _ | smemWrite _ | ctaBarrier =>
      exact and_join hcov (pack_hopperStateLe hf hu hq ht hcu hcq)

theorem absHopperExecBlockSafe_concretizes {c a a' : HopperState} {ops : List HopperInstr}
    (hc : hopperConcretizes c a = true)
    (hex : absHopperExecBlockSafe a ops = some a') :
    HopperTraceSafe c ops ∧ hopperConcretizes (runHopperBlock c ops) a' = true := by
  induction ops generalizing c a with
  | nil =>
      unfold absHopperExecBlockSafe at hex
      injection hex with heq
      subst heq
      exact ⟨trivial, hc⟩
  | cons op rest ih =>
      unfold absHopperExecBlockSafe at hex
      cases hsa : stepHopperSafe a op with
      | false => rw [hsa] at hex; cases hex
      | true =>
          rw [hsa] at hex
          simp only [↓reduceIte] at hex
          have hsc := stepHopperSafe_mono (and_split hc).2 hsa
          have hcNext := stepHopperConcretizes op hc
          obtain ⟨htr, hcOut⟩ := ih hcNext hex
          exact ⟨⟨hsc, htr⟩, hcOut⟩

/-! ## 3. `PosTrie` Inductive Invariant Soundness (`checkHopperCfgTrieSafe_sound`) -/

def checkHopperSuccsTrieLe (stOut : HopperState) (t : PosTrie HopperState) : List Nat → Bool
  | [] => true
  | s :: rest =>
      match t.get s with
      | none => false
      | some stSucc => hopperStateLe stOut stSucc && checkHopperSuccsTrieLe stOut t rest

private theorem checkHopperSuccsTrieLe_mem {stOut : HopperState} {t : PosTrie HopperState}
    {succs : List Nat} {s : Nat}
    (hmem : s ∈ succs) (hok : checkHopperSuccsTrieLe stOut t succs = true) :
    ∃ stSucc, t.get s = some stSucc ∧ hopperStateLe stOut stSucc = true := by
  induction succs with
  | nil => cases hmem
  | cons hd tl ih =>
      unfold checkHopperSuccsTrieLe at hok
      cases hg : t.get hd with
      | none => rw [hg] at hok; cases hok
      | some stHd =>
          rw [hg] at hok
          obtain ⟨h1, h2⟩ := and_split hok
          cases hmem with
          | head => exact ⟨stHd, hg, h1⟩
          | tail _ htl => exact ih htl h2

def checkHopperBlocksTrie (t : PosTrie HopperState) : Nat → HopperCfg → Bool
  | _, [] => true
  | idx, bb :: rest =>
      match t.get idx with
      | none => false
      | some stIn =>
          match absHopperExecBlockSafe stIn bb.ops with
          | none => false
          | some stOut =>
              checkHopperSuccsTrieLe stOut t bb.succs &&
              checkHopperBlocksTrie t (idx + 1) rest

private theorem checkHopperBlocksTrie_at {t : PosTrie HopperState} {base : Nat} {blks : HopperCfg}
    (hok : checkHopperBlocksTrie t base blks = true) :
    ∀ k bb, blks[k]? = some bb →
      ∃ stIn stOut,
        t.get (base + k) = some stIn ∧
        absHopperExecBlockSafe stIn bb.ops = some stOut ∧
        checkHopperSuccsTrieLe stOut t bb.succs = true := by
  induction blks generalizing base with
  | nil =>
      intro k _ hk; simp at hk
  | cons hd tl ih =>
      unfold checkHopperBlocksTrie at hok
      cases hg : t.get base with
      | none => rw [hg] at hok; cases hok
      | some stIn =>
          rw [hg] at hok
          dsimp only [] at hok
          cases hex : absHopperExecBlockSafe stIn hd.ops with
          | none => rw [hex] at hok; cases hok
          | some stOut =>
              rw [hex] at hok
              obtain ⟨h1, h2⟩ := and_split hok
              intro k bb hk
              cases k with
              | zero =>
                  simp only [List.getElem?_cons_zero] at hk
                  injection hk with heq
                  subst heq
                  simp only [Nat.add_zero]
                  exact ⟨stIn, stOut, hg, hex, h1⟩
              | succ k' =>
                  simp only [List.getElem?_cons_succ] at hk
                  have hsub := ih h2 k' bb hk
                  have hidx : base + 1 + k' = base + (k' + 1) := by omega
                  rw [hidx] at hsub
                  exact hsub

def checkHopperCfgTrieSafe (cfg : HopperCfg) (t : PosTrie HopperState) : Bool :=
  match cfg with
  | [] => true
  | _ =>
      let entryOk := match t.get 0 with
        | none => false
        | some st0 => hopperStateLe emptyHopperState st0
      entryOk && checkHopperBlocksTrie t 0 cfg

/-- Master constructive soundness theorem for Hopper SM90/SM100 cyclic CFG verification. -/
theorem checkHopperCfgTrieSafe_sound {cfg : HopperCfg} {t : PosTrie HopperState}
    (h : checkHopperCfgTrieSafe cfg t = true) : HopperCfgSafe cfg := by
  cases cfg with
  | nil =>
      intro pc st bb _ hbb; simp at hbb
  | cons b0 brest =>
      unfold checkHopperCfgTrieSafe at h
      obtain ⟨he0, hb0⟩ := and_split h
      cases hg0 : t.get 0 with
      | none => rw [hg0] at he0; cases he0
      | some st0 =>
          rw [hg0] at he0
          have hblks := checkHopperBlocksTrie_at hb0
          have hreachInv : ∀ pc st, HopperCfgReachable (b0 :: brest) pc st →
              pc < (b0 :: brest).length →
              ∃ stIn, t.get pc = some stIn ∧ hopperConcretizes st stIn = true := by
            intro pc st hreach
            induction hreach with
            | entry =>
                intro _
                have hc0 : hopperConcretizes emptyHopperState st0 = true :=
                  and_join rfl he0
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
                rw [hstInP] at hstInP'
                injection hstInP' with heqS
                subst heqS
                obtain ⟨_, hcOut⟩ := absHopperExecBlockSafe_concretizes hcP hexP
                obtain ⟨stSucc, hstSucc, hleEdge⟩ := checkHopperSuccsTrieLe_mem hsMem hsuccP
                exact ⟨stSucc, hstSucc, hopperConcretizes_trans hcOut hleEdge⟩
          intro pc st bb hreach hbb
          have hpcLt : pc < (b0 :: brest).length :=
            if hlt : pc < (b0 :: brest).length then hlt
            else False.elim (by
              have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
              rw [hn] at hbb; cases hbb)
          obtain ⟨stIn, hstIn, hc⟩ := hreachInv pc st hreach hpcLt
          obtain ⟨stIn', _, hstIn', hex, _⟩ := hblks pc bb hbb
          simp only [Nat.zero_add] at hstIn'
          rw [hstIn] at hstIn'
          injection hstIn' with heqS
          subst heqS
          exact (absHopperExecBlockSafe_concretizes hc hex).1

def checkHopperCfgSafe (cfg : HopperCfg) (inv : List HopperState) : Bool :=
  (inv.length == cfg.length) &&
  match PosTrie.ofList inv with
  | .leaf => cfg.isEmpty
  | .node v b0 b1 => checkHopperCfgTrieSafe cfg (.node v b0 b1)

theorem checkHopperCfgSafe_sound {cfg : HopperCfg} {inv : List HopperState}
    (h : checkHopperCfgSafe cfg inv = true) : HopperCfgSafe cfg := by
  unfold checkHopperCfgSafe at h
  obtain ⟨_, h2⟩ := and_split h
  cases htr : PosTrie.ofList inv with
  | leaf =>
      rw [htr] at h2
      have hnil : cfg = [] := List.isEmpty_iff.mp h2
      subst hnil
      intro _ _ _ _ hbb; simp at hbb
  | node v b0 b1 =>
      rw [htr] at h2
      exact checkHopperCfgTrieSafe_sound h2

/-! ## 4. Concrete Counterexample Path Refutation (`checkHopperFailWitness_not_safe`) -/

structure HopperFailWitness where
  blocks : List Nat
  deriving Repr, DecidableEq, Inhabited

def replayHopperWitnessAux (cfg : HopperCfg) : HopperState → Nat → List Nat → Bool
  | st, cur, [] =>
      match cfg[cur]? with
      | none => false
      | some bb => (hopperExecBlockSafe st bb.ops).isNone
  | st, cur, next :: rest =>
      match cfg[cur]? with
      | none => false
      | some bb =>
          if decide (next ∈ bb.succs) then
            match hopperExecBlockSafe st bb.ops with
            | none => false
            | some st' => replayHopperWitnessAux cfg st' next rest
          else
            false

def checkHopperFailWitness (cfg : HopperCfg) (w : HopperFailWitness) : Bool :=
  match w.blocks with
  | [] => false
  | b0 :: rest => (b0 == 0) && replayHopperWitnessAux cfg emptyHopperState b0 rest

private theorem hopperExecBlockSafe_none_not_safe {st : HopperState} {ops : List HopperInstr}
    (hn : (hopperExecBlockSafe st ops).isNone = true) :
    ¬ HopperTraceSafe st ops := by
  induction ops generalizing st with
  | nil => simp [hopperExecBlockSafe] at hn
  | cons op rest ih =>
      intro ⟨hs, htr⟩
      unfold hopperExecBlockSafe at hn
      rw [hs] at hn
      simp only [↓reduceIte] at hn
      exact ih hn htr

private theorem replayHopperWitnessAux_refutes {cfg : HopperCfg} {st : HopperState}
    {cur : Nat} {rest : List Nat}
    (hreach : HopperCfgReachable cfg cur st)
    (hw : replayHopperWitnessAux cfg st cur rest = true)
    (hsafe : HopperCfgSafe cfg) : False := by
  induction rest generalizing st cur with
  | nil =>
      unfold replayHopperWitnessAux at hw
      cases hbb : cfg[cur]? with
      | none => rw [hbb] at hw; cases hw
      | some bb =>
          rw [hbb] at hw
          exact hopperExecBlockSafe_none_not_safe hw (hsafe cur st bb hreach hbb)
  | cons next tail ih =>
      unfold replayHopperWitnessAux at hw
      cases hbb : cfg[cur]? with
      | none => rw [hbb] at hw; cases hw
      | some bb =>
          rw [hbb] at hw
          dsimp only [] at hw
          by_cases hmem : next ∈ bb.succs
          · simp only [decide_eq_true hmem, ↓reduceIte] at hw
            cases hex : hopperExecBlockSafe st bb.ops with
            | none => rw [hex] at hw; cases hw
            | some st' =>
                rw [hex] at hw
                obtain ⟨htr, hrun⟩ := hopperExecBlockSafe_sound hex
                have hreachNext : HopperCfgReachable cfg next st' := by
                  rw [← hrun]
                  exact HopperCfgReachable.step hreach hbb htr hmem
                exact ih hreachNext hw
          · simp [decide_eq_false hmem] at hw

/-- Master refutation theorem: if `checkHopperFailWitness cfg w = true`, then `cfg` is provably
NOT `HopperCfgSafe` (a concrete reachable execution triggers a WGMMA / TMA / `mbarrier` hazard). -/
theorem checkHopperFailWitness_not_safe {cfg : HopperCfg} {w : HopperFailWitness}
    (h : checkHopperFailWitness cfg w = true) : ¬ HopperCfgSafe cfg := by
  intro hsafe
  unfold checkHopperFailWitness at h
  cases hblks : w.blocks with
  | nil => rw [hblks] at h; cases h
  | cons b0 rest =>
      rw [hblks] at h
      obtain ⟨h1, h2⟩ := and_split h
      have hb0 : b0 = 0 := of_decide_eq_true h1
      subst hb0
      exact replayHopperWitnessAux_refutes HopperCfgReachable.entry h2 hsafe

/-! ## 5. Monomorphic AST Combinators & Certified Hopper Examples -/

def hops0 : List HopperInstr := @List.nil HopperInstr
def hopsc (x : HopperInstr) (xs : List HopperInstr) : List HopperInstr := @List.cons HopperInstr x xs
def hopsCat (a b : List HopperInstr) : List HopperInstr := @List.append HopperInstr a b

def hbbs0 : HopperCfg := @List.nil HopperBasicBlock
def hbbsc (x : HopperBasicBlock) (xs : HopperCfg) : HopperCfg := @List.cons HopperBasicBlock x xs
def hbbsCat (a b : HopperCfg) : List HopperBasicBlock := @List.append HopperBasicBlock a b

def htLeaf : PosTrie HopperState := @PosTrie.leaf HopperState
def htSome (v : HopperState) (b0 b1 : PosTrie HopperState) : PosTrie HopperState :=
  @PosTrie.node HopperState (@Option.some HopperState v) b0 b1
def htNone (b0 b1 : PosTrie HopperState) : PosTrie HopperState :=
  @PosTrie.node HopperState (@Option.none HopperState) b0 b1

/-- Certified double-buffered Hopper `wgmma` ping-pong K-loop (`wait_group 1` keeps 1 group in
flight across stages 0/1 while `wait_group 0` drains before epilogue SIMT ALU reduction). -/
theorem hopper_doublebuf_wgmma_wait1_safe :
    let prolog : HopperBasicBlock := {
      ops := [.tmaLoad 1, .tmaLoad 2, .mbarrierWait 1, .wgmmaFence, .wgmmaIssue 1 1, .wgmmaCommit]
      succs := [1]
    }
    let loopBody : HopperBasicBlock := {
      ops := [.mbarrierWait 2, .wgmmaFence, .wgmmaIssue 2 2, .wgmmaCommit, .wgmmaWait 1,
              .tmaLoad 1, .mbarrierWait 1, .wgmmaFence, .wgmmaIssue 1 1, .wgmmaCommit, .wgmmaWait 1]
      succs := [1, 2]
    }
    let epilog : HopperBasicBlock := {
      ops := [.wgmmaWait 0, .simtAlu 3 3]
      succs := []
    }
    let st1 : HopperState := { wgmmaQueue := [{ accMask := 1, smemMask := 1 }], tmaPendingMask := 2 }
    checkHopperCfgSafe [prolog, loopBody, epilog] [emptyHopperState, st1, st1] = true := by
  decide

/-- Buggy Hopper epilogue using `wgmma.wait_group 1` instead of `wait_group 0` before SIMT ALU
reads accumulator register `0` (`accMask = 1`) is refuted by concrete witness `[0, 1]`! -/
theorem hopper_bug_wait1_epilog_refuted :
    let b0 : HopperBasicBlock := {
      ops := [.wgmmaFence, .wgmmaIssue 1 1, .wgmmaCommit]
      succs := [1]
    }
    let b1 : HopperBasicBlock := {
      ops := [.wgmmaWait 1, .simtAlu 1 0]
      succs := []
    }
    ¬ HopperCfgSafe [b0, b1] :=
  checkHopperFailWitness_not_safe (w := ⟨[0, 1]⟩) (by decide)

end OpLean.Sync
