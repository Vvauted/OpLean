/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.ScoreboardCore

/-!
# Zero-Mathlib Bitmask & Binary-Trie Accelerated CFG Scoreboard Reflection (`OpLean.AMDGPU.FastCfgCert`)

Pure `Init`-only, constructive ($0$ `Classical.choice`, $0$ `native_decide`) reflection engine for
`CfgSafe` and `CfgRegSafe` over large production AMDGPU `.co` control-flow graphs:
1. **GMP-accelerated `Nat` register bitmasks (`regsToMask`)** with compact 3-field `MaskSlot`
   (zero `List Nat` slot payloads, zero per-slot well-formedness overhead).
2. **Pre-built $O(\log B)$ binary radix trie (`PosTrie`) + single-pass block execution
   (`maskExecBlockSafe`)**: eliminates `PosTrie.ofList` kernel zeta-duplication, eliminates
   `DecidableEq` synchronization passes, and fuses safety checking with state stepping in one pass.
3. **Monomorphic AST constructors (`rn0..rn4`, `opsCat`, `bbsCat`, `mtSome`)**: eliminates
   polymorphic list elaboration overhead on multi-thousand-instruction kernels.
-/

@[expose] public section

namespace OpLean.AMDGPU

/-! ## 1. Exact `List Nat` ↔ `Nat` Bitmask Algebra -/

/-- Pack a list of scoreboard register indices into a single `Nat` bitmask. -/
def regsToMask : List Nat → Nat
  | [] => 0
  | r :: rs => (1 <<< r) ||| regsToMask rs

@[simp]
theorem fast_one_shiftLeft_eq_two_pow (r : Nat) : (1 <<< r) = 2 ^ r := by
  simp [Nat.shiftLeft_eq]

theorem testBit_one_shiftLeft (r k : Nat) : (1 <<< r).testBit k = (r == k) := by
  rw [fast_one_shiftLeft_eq_two_pow, Nat.testBit_two_pow]
  by_cases h : r = k <;> simp [h]

theorem testBit_regsToMask (rs : List Nat) (k : Nat) :
    (regsToMask rs).testBit k = rs.any (· == k) := by
  induction rs with
  | nil => simp [regsToMask]
  | cons r rest ih =>
      rw [regsToMask, Nat.testBit_or, testBit_one_shiftLeft, List.any_cons, ih]

theorem land_eq_zero_iff_no_common_bit (m1 m2 : Nat) :
    ((m1 &&& m2) == 0) = true ↔ ∀ k, ¬ (m1.testBit k = true ∧ m2.testBit k = true) := by
  rw [beq_iff_eq]
  constructor
  · intro h0 k ⟨h1, h2⟩
    have hk : (m1 &&& m2).testBit k = true := by simp [Nat.testBit_and, h1, h2]
    rw [h0] at hk
    simp at hk
  · intro hall
    apply Nat.eq_of_testBit_eq
    intro k
    simp only [Nat.testBit_and, Nat.zero_testBit]
    cases h1 : m1.testBit k <;> cases h2 : m2.testBit k
    · rfl
    · rfl
    · rfl
    · exact False.elim (hall k ⟨h1, h2⟩)

theorem land_eq_left_iff_subset (m1 m2 : Nat) :
    ((m1 &&& m2) == m1) = true ↔ ∀ k, m1.testBit k = true → m2.testBit k = true := by
  rw [beq_iff_eq]
  constructor
  · intro heq k h1
    have hk : (m1 &&& m2).testBit k = m1.testBit k := congrArg (fun x => x.testBit k) heq
    rw [Nat.testBit_and, h1, Bool.true_and] at hk
    exact hk
  · intro hsub
    apply Nat.eq_of_testBit_eq
    intro k
    rw [Nat.testBit_and]
    cases h1 : m1.testBit k
    · simp
    · simp [hsub k h1]

private theorem reverse_drop_sub_eq_take_reverse_core {α : Type} (q : List α) (k : Nat) :
    (q.drop (q.length - k)).reverse = q.reverse.take k := by
  apply List.ext_getElem?
  intro i
  if hi : i < min k q.length then
    have hlenD : i < (q.drop (q.length - k)).reverse.length := by simp; omega
    have htakeLen : i < (q.reverse.take k).length := by simp; omega
    rw [List.getElem?_eq_getElem hlenD, List.getElem?_eq_getElem htakeLen]
    simp only [List.getElem_reverse, List.getElem_take, List.getElem_drop, List.length_drop]
    congr 2
    omega
  else
    have h1 : (q.drop (q.length - k)).reverse.length ≤ i := by simp; omega
    have h2 : (q.reverse.take k).length ≤ i := by simp; omega
    rw [List.getElem?_eq_none h1, List.getElem?_eq_none h2]

/-! ## 2. Compact Bitmask Abstract Scoreboard & Direct Concrete Soundness -/

/-- Compact 3-field bitmask FIFO slot (`regMask` replaces explicit `List Nat` payloads). -/
structure MaskSlot where
  regMask : Nat
  writesLds : Bool
  writesHbm : Bool
  ldsReadMask : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def emptyMaskSlot : MaskSlot := ⟨0, false, false, 0⟩

def MaskSlot.ofAbs (p : AbsPendingOp) : MaskSlot :=
  ⟨regsToMask p.writtenRegs, p.writesLds, p.writesHbm, regsToMask p.ldsReadRegs⟩

def maskSlotConcretizes (p : PendingOp) (s : MaskSlot) : Prop :=
  (∀ r, p.writtenRegs.any (· == r) = true → s.regMask.testBit r = true) ∧
  (p.writesLds = true → s.writesLds = true) ∧
  (p.writesHbm = true → s.writesHbm = true) ∧
  (∀ r, p.ldsReadRegs.any (· == r) = true → s.ldsReadMask.testBit r = true)

def maskSlotLe (a b : MaskSlot) : Bool :=
  ((a.regMask &&& b.regMask) == a.regMask) &&
    (!a.writesLds || b.writesLds) &&
    (!a.writesHbm || b.writesHbm) &&
    ((a.ldsReadMask &&& b.ldsReadMask) == a.ldsReadMask)

theorem maskSlotLe_concretizes {a b : MaskSlot} {p : PendingOp}
    (hle : maskSlotLe a b = true) (hp : maskSlotConcretizes p a) :
    maskSlotConcretizes p b := by
  unfold maskSlotLe at hle
  simp only [Bool.and_eq_true] at hle
  rcases hle with ⟨⟨⟨hsubM, hlds⟩, hhbm⟩, hsubR⟩
  have hsub := (land_eq_left_iff_subset a.regMask b.regMask).mp hsubM
  have hsubR' := (land_eq_left_iff_subset a.ldsReadMask b.ldsReadMask).mp hsubR
  refine ⟨fun r hr => hsub r (hp.1 r hr), ?_, ?_, fun r hr => hsubR' r (hp.2.2.2 r hr)⟩
  · intro hl
    have hal := hp.2.1 hl
    rw [hal] at hlds
    simpa using hlds
  · intro hh
    have hah := hp.2.2.1 hh
    rw [hah] at hhbm
    simpa using hhbm

/-- Bitmask queue caching `unionMask` across `front` and `overflow` for $O(1)$ hazard checks. -/
structure MaskQueue where
  front : List MaskSlot
  overflow : MaskSlot
  unionMask : Nat
  ldsPending : Bool
  ldsReadUnionMask : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def emptyMaskQueue : MaskQueue := ⟨[], emptyMaskSlot, 0, false, 0⟩

def computeUnionMask (front : List MaskSlot) (ov : MaskSlot) : Nat :=
  front.foldl (fun acc s => acc ||| s.regMask) ov.regMask

def computeLdsPending (front : List MaskSlot) (ov : MaskSlot) : Bool :=
  front.any (·.writesLds) || ov.writesLds

def computeLdsReadUnionMask (front : List MaskSlot) (ov : MaskSlot) : Nat :=
  front.foldl (fun acc s => acc ||| s.ldsReadMask) ov.ldsReadMask

def MaskQueue.ofAbs (aq : AbsQueue) : MaskQueue :=
  let fr := aq.front.map MaskSlot.ofAbs
  let ov := MaskSlot.ofAbs aq.overflow
  ⟨fr, ov, computeUnionMask fr ov, computeLdsPending fr ov, computeLdsReadUnionMask fr ov⟩

def maskQueueWf (mq : MaskQueue) : Bool :=
  (mq.unionMask == computeUnionMask mq.front mq.overflow) &&
  (mq.ldsPending == computeLdsPending mq.front mq.overflow) &&
  (mq.ldsReadUnionMask == computeLdsReadUnionMask mq.front mq.overflow)

/-- The mask queue certifies an *empty* concrete queue (no front slot, blank overflow). -/
def maskQueueIsEmpty (mq : MaskQueue) : Bool :=
  mq.front.isEmpty && mq.overflow.regMask == 0 && !mq.overflow.writesLds &&
    !mq.overflow.writesHbm && mq.overflow.ldsReadMask == 0

def maskQueueConcretizes (qOldestFirst : List PendingOp) (mq : MaskQueue) : Prop :=
  (∀ (i : Nat) (p : PendingOp), qOldestFirst.reverse[i]? = some p →
    maskSlotConcretizes p (mq.front[i]?.getD mq.overflow)) ∧
  (maskQueueIsEmpty mq = true → qOldestFirst = [])

theorem maskQueueConcretizes_empty : maskQueueConcretizes [] emptyMaskQueue := by
  refine ⟨fun i p hi => ?_, fun _ => rfl⟩
  simp at hi

def maskPushQueue (s : MaskSlot) (mq : MaskQueue) : MaskQueue :=
  ⟨s :: mq.front, mq.overflow, s.regMask ||| mq.unionMask,
    s.writesLds || mq.ldsPending, s.ldsReadMask ||| mq.ldsReadUnionMask⟩

def maskWaitQueue (k : Nat) (mq : MaskQueue) : MaskQueue :=
  if k ≤ mq.front.length then
    let fr := mq.front.take k
    ⟨fr, emptyMaskSlot, computeUnionMask fr emptyMaskSlot,
      computeLdsPending fr emptyMaskSlot, computeLdsReadUnionMask fr emptyMaskSlot⟩
  else mq

@[inline] def maskQueueHasSmem (mq : MaskQueue) : Bool :=
  (mq.unionMask >>> sbSgprOffset) != 0

def maskWaitLgkmQueue (k : Nat) (mq : MaskQueue) : MaskQueue :=
  if k == 0 then emptyMaskQueue
  else if maskQueueHasSmem mq then mq
  else maskWaitQueue k mq

def maskQueueLeTail (oy ox : MaskSlot) : List MaskSlot → Bool
  | [] => maskSlotLe ox oy
  | y :: yr => maskSlotLe ox y && maskQueueLeTail oy ox yr

def maskQueueLeAux (xs ys : List MaskSlot) (ox oy : MaskSlot) : Bool :=
  match xs with
  | [] => maskQueueLeTail oy ox ys
  | x :: xr =>
      match ys with
      | [] => maskSlotLe x oy && maskQueueLeAux xr [] ox oy
      | y :: yr => maskSlotLe x y && maskQueueLeAux xr yr ox oy

def maskQueueLe (a b : MaskQueue) : Bool :=
  maskQueueLeAux a.front b.front a.overflow b.overflow &&
    (!maskQueueIsEmpty b || maskQueueIsEmpty a)

private theorem maskQueueLeTail_at (ys : List MaskSlot) (ox oy : MaskSlot)
    (hle : maskQueueLeTail oy ox ys = true) (i : Nat) :
    maskSlotLe ox (ys[i]?.getD oy) = true := by
  induction ys generalizing i with
  | nil => simpa [maskQueueLeTail] using hle
  | cons y yr ih =>
      simp only [maskQueueLeTail, Bool.and_eq_true] at hle
      cases i with
      | zero => simpa using hle.1
      | succ k => simpa using ih hle.2 k

private theorem maskQueueLeAux_at (xs ys : List MaskSlot) (ox oy : MaskSlot)
    (hle : maskQueueLeAux xs ys ox oy = true) (i : Nat) :
    maskSlotLe (xs[i]?.getD ox) (ys[i]?.getD oy) = true := by
  induction xs generalizing ys i with
  | nil => exact maskQueueLeTail_at ys ox oy hle i
  | cons x xr ih =>
      cases ys with
      | nil =>
          simp only [maskQueueLeAux, Bool.and_eq_true] at hle
          cases i with
          | zero => simpa using hle.1
          | succ k => simpa using ih [] hle.2 k
      | cons y yr =>
          simp only [maskQueueLeAux, Bool.and_eq_true] at hle
          cases i with
          | zero => simpa using hle.1
          | succ k => simpa using ih yr hle.2 k

theorem maskQueueLe_concretizes {a b : MaskQueue} {q : List PendingOp}
    (hle : maskQueueLe a b = true) (hc : maskQueueConcretizes q a) :
    maskQueueConcretizes q b := by
  unfold maskQueueLe at hle
  rw [Bool.and_eq_true] at hle
  refine ⟨fun i p hi => ?_, fun hb => ?_⟩
  · exact maskSlotLe_concretizes (maskQueueLeAux_at a.front b.front a.overflow b.overflow hle.1 i)
      (hc.1 i p hi)
  · have h2 := hle.2
    rw [hb] at h2
    exact hc.2 (by simpa using h2)

private theorem foldl_or_testBit (xs : List MaskSlot) (init k : Nat) :
    (xs.foldl (fun acc s => acc ||| s.regMask) init).testBit k =
      (init.testBit k || xs.any (fun s => s.regMask.testBit k)) := by
  induction xs generalizing init with
  | nil => simp
  | cons s rest ih =>
      simp only [List.foldl_cons, List.any_cons, ih, Nat.testBit_or, Bool.or_assoc]

theorem maskRegPending_sound {r : Nat} {q : List PendingOp} {mq : MaskQueue}
    (hw : maskQueueWf mq = true)
    (hpend : regPendingIn r q = true)
    (hc : maskQueueConcretizes q mq) :
    mq.unionMask.testBit r = true := by
  unfold maskQueueWf at hw
  simp only [Bool.and_eq_true, beq_iff_eq] at hw
  rw [hw.1.1]
  unfold computeUnionMask
  rw [foldl_or_testBit]
  unfold regPendingIn at hpend
  rw [List.any_eq_true] at hpend
  obtain ⟨op, hopmem, hopr⟩ := hpend
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.1 i op hiopt).1 r hopr
  cases hget : mq.front[i]? with
  | none =>
      rw [hget] at hs
      simp only [Option.getD_none] at hs
      simp [hs]
  | some ms =>
      rw [hget] at hs
      simp only [Option.getD_some] at hs
      have hany : mq.front.any (fun s => s.regMask.testBit r) = true :=
        List.any_eq_true.mpr ⟨ms, List.mem_of_getElem? hget, hs⟩
      simp [hany]

theorem maskLdsPending_sound {q : List PendingOp} {mq : MaskQueue}
    (hw : maskQueueWf mq = true)
    (hlds : q.any (fun op => op.writesLds) = true)
    (hc : maskQueueConcretizes q mq) :
    mq.ldsPending = true := by
  unfold maskQueueWf at hw
  simp only [Bool.and_eq_true, beq_iff_eq] at hw
  rw [hw.1.2]
  unfold computeLdsPending
  rw [List.any_eq_true] at hlds
  obtain ⟨op, hopmem, hoplds⟩ := hlds
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.1 i op hiopt).2.1 hoplds
  cases hget : mq.front[i]? with
  | none =>
      rw [hget] at hs
      simp only [Option.getD_none] at hs
      simp [hs]
  | some ms =>
      rw [hget] at hs
      simp only [Option.getD_some] at hs
      have hany : mq.front.any (·.writesLds) = true :=
        List.any_eq_true.mpr ⟨ms, List.mem_of_getElem? hget, hs⟩
      simp [hany]

theorem maskHbmPending_sound {q : List PendingOp} {mq : MaskQueue}
    (hhbm : q.any (fun op => op.writesHbm) = true)
    (hc : maskQueueConcretizes q mq) :
    (mq.front.any (·.writesHbm) || mq.overflow.writesHbm) = true := by
  rw [List.any_eq_true] at hhbm
  obtain ⟨op, hopmem, hophbm⟩ := hhbm
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.1 i op hiopt).2.2.1 hophbm
  cases hget : mq.front[i]? with
  | none =>
      rw [hget] at hs
      simp only [Option.getD_none] at hs
      simp [hs]
  | some ms =>
      rw [hget] at hs
      simp only [Option.getD_some] at hs
      have hany : mq.front.any (·.writesHbm) = true :=
        List.any_eq_true.mpr ⟨ms, List.mem_of_getElem? hget, hs⟩
      simp [hany]

private theorem foldl_or_ldsRead_testBit (xs : List MaskSlot) (init k : Nat) :
    (xs.foldl (fun acc s => acc ||| s.ldsReadMask) init).testBit k =
      (init.testBit k || xs.any (fun s => s.ldsReadMask.testBit k)) := by
  induction xs generalizing init with
  | nil => simp
  | cons s rest ih =>
      simp only [List.foldl_cons, List.any_cons, ih, Nat.testBit_or, Bool.or_assoc]

theorem maskLdsReadPending_sound {regs : List Nat} {q : List PendingOp} {mq : MaskQueue}
    (hw : maskQueueWf mq = true)
    (hpend : regs.any (fun r => decide (r < sbSgprOffset) && q.any (fun op => op.ldsReadRegs.any (· == r))) = true)
    (hc : maskQueueConcretizes q mq) :
    ∃ r, (regsToMask (regs.filter (· < sbSgprOffset))).testBit r = true ∧ mq.ldsReadUnionMask.testBit r = true := by
  unfold maskQueueWf at hw
  simp only [Bool.and_eq_true, beq_iff_eq] at hw
  rw [List.any_eq_true] at hpend
  obtain ⟨r, hrMem, hrCond⟩ := hpend
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hrCond
  rcases hrCond with ⟨hrLt, hqAny⟩
  rw [List.any_eq_true] at hqAny
  obtain ⟨op, hopmem, hopr⟩ := hqAny
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.1 i op hiopt).2.2.2 r hopr
  refine ⟨r, ?_, ?_⟩
  · rw [testBit_regsToMask, List.any_eq_true]
    exact ⟨r, List.mem_filter.mpr ⟨hrMem, by simpa using hrLt⟩, by simp⟩
  · rw [hw.2]
    unfold computeLdsReadUnionMask
    rw [foldl_or_ldsRead_testBit]
    cases hget : mq.front[i]? with
    | none =>
        rw [hget] at hs
        simp only [Option.getD_none] at hs
        simp [hs]
    | some ms =>
        rw [hget] at hs
        simp only [Option.getD_some] at hs
        have hany : mq.front.any (fun s => s.ldsReadMask.testBit r) = true :=
          List.any_eq_true.mpr ⟨ms, List.mem_of_getElem? hget, hs⟩
        simp [hany]

theorem maskPushQueue_wf {s : MaskSlot} {mq : MaskQueue} (hmq : maskQueueWf mq = true) :
    maskQueueWf (maskPushQueue s mq) = true := by
  unfold maskQueueWf at hmq ⊢
  simp only [Bool.and_eq_true, beq_iff_eq] at hmq ⊢
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · unfold maskPushQueue computeUnionMask
    simp only [List.foldl_cons]
    apply Nat.eq_of_testBit_eq
    intro k
    rw [Nat.testBit_or, hmq.1.1]
    unfold computeUnionMask
    rw [foldl_or_testBit, foldl_or_testBit, Nat.testBit_or]
    cases mq.overflow.regMask.testBit k <;> cases s.regMask.testBit k <;>
      cases mq.front.any (fun x => x.regMask.testBit k) <;> rfl
  · unfold maskPushQueue computeLdsPending
    rw [hmq.1.2]
    unfold computeLdsPending
    simp only [List.any_cons]
    cases s.writesLds <;> cases mq.front.any (·.writesLds) <;> cases mq.overflow.writesLds <;> rfl
  · unfold maskPushQueue computeLdsReadUnionMask
    simp only [List.foldl_cons]
    apply Nat.eq_of_testBit_eq
    intro k
    rw [Nat.testBit_or, hmq.2]
    unfold computeLdsReadUnionMask
    rw [foldl_or_ldsRead_testBit, foldl_or_ldsRead_testBit, Nat.testBit_or]
    cases mq.overflow.ldsReadMask.testBit k <;> cases s.ldsReadMask.testBit k <;>
      cases mq.front.any (fun x => x.ldsReadMask.testBit k) <;> rfl

theorem maskPushQueue_concretizes {q : List PendingOp} {mq : MaskQueue}
    (hc : maskQueueConcretizes q mq) (wRegs : List Nat) (wm : Nat)
    (hwm : wm = regsToMask wRegs) (wLds wHbm : Bool)
    (rRegs : List Nat := []) (rm : Nat := 0) (hrm : rm = regsToMask rRegs := by rfl) :
    maskQueueConcretizes
      (q ++ [{ writtenRegs := wRegs, writesLds := wLds, writesHbm := wHbm, ldsReadRegs := rRegs }])
      (maskPushQueue ⟨wm, wLds, wHbm, rm⟩ mq) := by
  refine ⟨fun i p hi => ?_, fun he => by simp [maskQueueIsEmpty, maskPushQueue] at he⟩
  rw [List.reverse_append] at hi
  simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append] at hi
  cases i with
  | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
      subst hi
      simp only [maskPushQueue, List.getElem?_cons_zero, Option.getD_some]
      refine ⟨fun r hr => ?_, fun hl => hl, fun hh => hh, fun r hr => ?_⟩
      · rw [hwm, testBit_regsToMask]; exact hr
      · rw [hrm, testBit_regsToMask]; exact hr
  | succ k =>
      simp only [List.getElem?_cons_succ] at hi
      simpa [maskPushQueue] using hc.1 k p hi

theorem maskWaitQueue_wf (k : Nat) {mq : MaskQueue} (hmq : maskQueueWf mq = true) :
    maskQueueWf (maskWaitQueue k mq) = true := by
  unfold maskWaitQueue
  split
  · simp [maskQueueWf]
  · exact hmq

theorem maskWaitQueue_concretizes (k : Nat) {q : List PendingOp} {mq : MaskQueue}
    (hc : maskQueueConcretizes q mq) :
    maskQueueConcretizes (q.drop (q.length - k)) (maskWaitQueue k mq) := by
  refine ⟨fun i p hi => ?_, fun he => ?_⟩
  rotate_left
  · unfold maskWaitQueue at he
    split at he
    · next hkle =>
        have hk0 : k = 0 := by
          cases k with
          | zero => rfl
          | succ k' =>
              cases hfr : mq.front with
              | nil => rw [hfr] at hkle; simp at hkle
              | cons x xs => rw [hfr] at he; simp [maskQueueIsEmpty] at he
        subst hk0
        simp
    · rw [hc.2 he]; simp
  rw [reverse_drop_sub_eq_take_reverse_core, List.getElem?_take] at hi
  split at hi
  · next hik =>
      unfold maskWaitQueue
      split
      · next hkle =>
          have hiLen : i < mq.front.length := by omega
          have htake : (mq.front.take k)[i]? = some mq.front[i] := by simp [hik, hiLen]
          have horig : mq.front[i]? = some mq.front[i] := by simp [hiLen]
          rw [htake]
          simp only [Option.getD_some]
          have hcon := hc.1 i p hi
          rw [horig] at hcon
          simpa using hcon
      · exact hc.1 i p hi
  · cases hi

theorem maskWaitLgkmQueue_wf (k : Nat) {mq : MaskQueue} (hmq : maskQueueWf mq = true) :
    maskQueueWf (maskWaitLgkmQueue k mq) = true := by
  unfold maskWaitLgkmQueue
  split
  · simp [maskQueueWf, emptyMaskQueue, emptyMaskSlot, computeUnionMask, computeLdsPending, computeLdsReadUnionMask]
  · split
    · exact hmq
    · exact maskWaitQueue_wf k hmq

private theorem queueHasSmem_implies_maskQueueHasSmem {q : List PendingOp} {mq : MaskQueue}
    (hw : maskQueueWf mq = true) (hc : maskQueueConcretizes q mq) (hq : queueHasSmem q = true) :
    maskQueueHasSmem mq = true := by
  unfold queueHasSmem pendingHasSmem at hq
  rw [List.any_eq_true] at hq
  obtain ⟨op, hopMem, hopSmem⟩ := hq
  rw [List.any_eq_true] at hopSmem
  obtain ⟨r, hrMem, hrGe⟩ := hopSmem
  have hpend : regPendingIn r q = true :=
    List.any_eq_true.mpr ⟨op, hopMem, List.any_eq_true.mpr ⟨r, hrMem, by simp⟩⟩
  have hbit := maskRegPending_sound hw hpend hc
  have hshiftBit : (mq.unionMask >>> sbSgprOffset).testBit (r - sbSgprOffset) = true := by
    rw [Nat.testBit_shiftRight, Nat.add_sub_cancel' (by simpa using hrGe)]
    exact hbit
  have hne : mq.unionMask >>> sbSgprOffset ≠ 0 := by
    intro h0
    rw [h0, Nat.zero_testBit] at hshiftBit
    cases hshiftBit
  simp [maskQueueHasSmem, hne]

private theorem maskQueueConcretizes_waitDrop {q : List PendingOp} {mq : MaskQueue} (k : Nat)
    (hc : maskQueueConcretizes q mq) :
    maskQueueConcretizes (q.drop (q.length - k)) mq := by
  refine ⟨fun i p hi => ?_, fun he => by rw [hc.2 he]; simp⟩
  rw [reverse_drop_sub_eq_take_reverse_core, List.getElem?_take] at hi
  split at hi
  · exact hc.1 i p hi
  · cases hi

theorem maskWaitLgkmQueue_concretizes (k : Nat) {q : List PendingOp} {mq : MaskQueue}
    (hw : maskQueueWf mq = true) (hc : maskQueueConcretizes q mq) :
    maskQueueConcretizes (waitLgkmQueue k q) (maskWaitLgkmQueue k mq) := by
  unfold waitLgkmQueue maskWaitLgkmQueue
  by_cases hk0 : k = 0
  · subst hk0
    simp [maskQueueConcretizes_empty]
  · have hkeq : (k == 0) = false := beq_false_of_ne hk0
    simp only [hkeq, Bool.false_eq_true, ↓reduceIte]
    by_cases hq : queueHasSmem q = true
    · have hm := queueHasSmem_implies_maskQueueHasSmem hw hc hq
      simp only [hq, hm, ↓reduceIte]
      exact hc
    · have hqf : queueHasSmem q = false := Bool.eq_false_iff.mpr hq
      simp only [hqf, Bool.false_eq_true, ↓reduceIte]
      split
      · exact maskQueueConcretizes_waitDrop k hc
      · exact maskWaitQueue_concretizes k hc
structure MaskScoreboard where
  vm : MaskQueue
  lgkm : MaskQueue
  vs : MaskQueue := emptyMaskQueue
  deriving Repr, DecidableEq, Inhabited

def emptyMask : MaskScoreboard := ⟨emptyMaskQueue, emptyMaskQueue, emptyMaskQueue⟩

def MaskScoreboard.ofAbs (a : AbsScoreboard) : MaskScoreboard :=
  ⟨MaskQueue.ofAbs a.vm, MaskQueue.ofAbs a.lgkm, MaskQueue.ofAbs a.vs⟩

def maskScoreboardWf (m : MaskScoreboard) : Bool :=
  maskQueueWf m.vm && maskQueueWf m.lgkm && maskQueueWf m.vs

def maskConcretizes (st : ScoreboardState) (m : MaskScoreboard) : Prop :=
  maskQueueConcretizes st.vmQueue m.vm ∧
  maskQueueConcretizes st.lgkmQueue m.lgkm ∧
  maskQueueConcretizes st.vsQueue m.vs

theorem maskConcretizes_empty : maskConcretizes ⟨[], [], []⟩ emptyMask :=
  ⟨maskQueueConcretizes_empty, maskQueueConcretizes_empty, maskQueueConcretizes_empty⟩

def maskLe (a b : MaskScoreboard) : Bool :=
  maskQueueLe a.vm b.vm && maskQueueLe a.lgkm b.lgkm && maskQueueLe a.vs b.vs

theorem maskLe_concretizes {a b : MaskScoreboard} {st : ScoreboardState}
    (hle : maskLe a b = true) (hc : maskConcretizes st a) :
    maskConcretizes st b := by
  unfold maskLe at hle
  simp only [Bool.and_eq_true] at hle
  exact ⟨maskQueueLe_concretizes hle.1.1 hc.1,
         maskQueueLe_concretizes hle.1.2 hc.2.1,
         maskQueueLe_concretizes hle.2 hc.2.2⟩

def maskAllPending (m : MaskScoreboard) : Nat :=
  m.vm.unionMask ||| m.lgkm.unionMask ||| m.vs.unionMask

def maskNonVmPending (m : MaskScoreboard) : Nat :=
  m.lgkm.unionMask ||| m.vs.unionMask

def maskStepRegSafe (m : MaskScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueVm readRegs writeRegs _ =>
      ((regsToMask readRegs &&& maskAllPending m) == 0) &&
      ((regsToMask writeRegs &&& maskNonVmPending m) == 0)
  | .issueVmLds readRegs =>
      (regsToMask readRegs &&& maskAllPending m) == 0
  | .issueVs readRegs =>
      (regsToMask readRegs &&& maskAllPending m) == 0
  | .issueLgkm readRegs writeRegs _ _ =>
      ((regsToMask readRegs &&& maskAllPending m) == 0) &&
      ((regsToMask (writeRegs.filter (· != kSbSmemNoDstTag)) &&& maskAllPending m) == 0)
  | .valuOrMfma readRegs writeRegs =>
      ((regsToMask readRegs &&& maskAllPending m) == 0) &&
      ((regsToMask writeRegs &&& maskAllPending m) == 0)
  | .waitcnt _ _ => true
  | .waitVscnt _ => true
  | .sBarrier => true

def maskStepLdsSafe (m : MaskScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueVm _ writeRegs _ => (regsToMask (writeRegs.filter (· < sbSgprOffset)) &&& m.lgkm.ldsReadUnionMask) == 0
  | .issueLgkm _ writeRegs readsLds _ =>
      !(readsLds && (m.lgkm.ldsPending || m.vm.ldsPending)) &&
      ((regsToMask (writeRegs.filter (· < sbSgprOffset)) &&& m.lgkm.ldsReadUnionMask) == 0)
  | .valuOrMfma _ writeRegs => (regsToMask (writeRegs.filter (· < sbSgprOffset)) &&& m.lgkm.ldsReadUnionMask) == 0
  | .sBarrier =>
      maskQueueIsEmpty m.lgkm && maskQueueIsEmpty m.vs &&
        !(m.vm.front.any (·.writesHbm) || m.vm.overflow.writesHbm) &&
        !(m.lgkm.ldsPending || m.vm.ldsPending)
  | _ => true

def maskStepSafe (m : MaskScoreboard) (op : SbOp) : Bool :=
  maskStepRegSafe m op && maskStepLdsSafe m op

def maskStepNext (m : MaskScoreboard) (op : SbOp) : MaskScoreboard :=
  match op with
  | .issueVm _ writeRegs wHbm =>
      { m with vm := maskPushQueue ⟨regsToMask writeRegs, false, wHbm, 0⟩ m.vm }
  | .issueVmLds _ =>
      { m with vm := maskPushQueue ⟨0, true, false, 0⟩ m.vm }
  | .issueVs _ =>
      { m with vs := maskPushQueue ⟨0, false, true, 0⟩ m.vs }
  | .issueLgkm readRegs writeRegs _ wLds =>
      { m with lgkm := maskPushQueue ⟨regsToMask writeRegs, wLds, false, if wLds then regsToMask readRegs else 0⟩ m.lgkm }
  | .valuOrMfma _ _ => m
  | .waitcnt vm lgkm =>
      { m with vm := maskWaitQueue vm m.vm, lgkm := maskWaitLgkmQueue lgkm m.lgkm }
  | .waitVscnt vsc =>
      { m with vs := maskWaitQueue vsc m.vs }
  | .sBarrier => m

private theorem disjoint_allPending_concrete (regs : List Nat) {st : ScoreboardState} {m : MaskScoreboard}
    (hw : maskScoreboardWf m = true)
    (hc : maskConcretizes st m)
    (hd : ((regsToMask regs &&& maskAllPending m) == 0) = true) :
    (!anyRegPending regs st) = true := by
  unfold maskScoreboardWf at hw
  simp only [Bool.and_eq_true] at hw
  have hno := (land_eq_zero_iff_no_common_bit _ _).mp hd
  cases hp : anyRegPending regs st
  · rfl
  · unfold anyRegPending at hp
    rw [List.any_eq_true] at hp
    obtain ⟨r, hr, hrp⟩ := hp
    have hb1 : (regsToMask regs).testBit r = true := by
      rw [testBit_regsToMask, List.any_eq_true]
      exact ⟨r, hr, by simp⟩
    have hb2 : (maskAllPending m).testBit r = true := by
      unfold maskAllPending
      simp only [Bool.or_eq_true] at hrp
      rcases hrp with (hvm | hlg) | hvs
      · simp [Nat.testBit_or, maskRegPending_sound hw.1.1 hvm hc.1]
      · simp [Nat.testBit_or, maskRegPending_sound hw.1.2 hlg hc.2.1]
      · simp [Nat.testBit_or, maskRegPending_sound hw.2 hvs hc.2.2]
    exact False.elim (hno r ⟨hb1, hb2⟩)

private theorem disjoint_nonVmPending_concrete (regs : List Nat) {st : ScoreboardState} {m : MaskScoreboard}
    (hw : maskScoreboardWf m = true)
    (hc : maskConcretizes st m)
    (hd : ((regsToMask regs &&& maskNonVmPending m) == 0) = true) :
    (!nonVmRegPending regs st) = true := by
  unfold maskScoreboardWf at hw
  simp only [Bool.and_eq_true] at hw
  have hno := (land_eq_zero_iff_no_common_bit _ _).mp hd
  cases hp : nonVmRegPending regs st
  · rfl
  · unfold nonVmRegPending at hp
    rw [List.any_eq_true] at hp
    obtain ⟨r, hr, hrp⟩ := hp
    have hb1 : (regsToMask regs).testBit r = true := by
      rw [testBit_regsToMask, List.any_eq_true]
      exact ⟨r, hr, by simp⟩
    have hb2 : (maskNonVmPending m).testBit r = true := by
      unfold maskNonVmPending
      simp only [Bool.or_eq_true] at hrp
      rcases hrp with hlg | hvs
      · simp [Nat.testBit_or, maskRegPending_sound hw.1.2 hlg hc.2.1]
      · simp [Nat.testBit_or, maskRegPending_sound hw.2 hvs hc.2.2]
    exact False.elim (hno r ⟨hb1, hb2⟩)

theorem maskStepRegSafe_concrete {m : MaskScoreboard} {st : ScoreboardState} {op : SbOp}
    (hw : maskScoreboardWf m = true) (hc : maskConcretizes st m)
    (hs : maskStepRegSafe m op = true) :
    stepRegSafe st op = true := by
  cases op with
  | issueVm r w _ =>
      simp only [maskStepRegSafe, Bool.and_eq_true] at hs
      simp only [stepRegSafe, Bool.and_eq_true]
      exact ⟨disjoint_allPending_concrete r hw hc hs.1, disjoint_nonVmPending_concrete w hw hc hs.2⟩
  | issueVmLds r =>
      exact disjoint_allPending_concrete r hw hc hs
  | issueVs r =>
      exact disjoint_allPending_concrete r hw hc hs
  | issueLgkm r w _ _ =>
      simp only [maskStepRegSafe, Bool.and_eq_true] at hs
      simp only [stepRegSafe, Bool.and_eq_true]
      exact ⟨disjoint_allPending_concrete r hw hc hs.1,
        disjoint_allPending_concrete (w.filter (· != kSbSmemNoDstTag)) hw hc hs.2⟩
  | valuOrMfma r w =>
      simp only [maskStepRegSafe, Bool.and_eq_true] at hs
      simp only [stepRegSafe, Bool.and_eq_true]
      exact ⟨disjoint_allPending_concrete r hw hc hs.1, disjoint_allPending_concrete w hw hc hs.2⟩
  | waitcnt _ _ => rfl
  | waitVscnt _ => rfl
  | sBarrier => rfl

private theorem disjoint_ldsReadPending_concrete (regs : List Nat) {st : ScoreboardState} {m : MaskScoreboard}
    (hw : maskQueueWf m.lgkm = true) (hc : maskQueueConcretizes st.lgkmQueue m.lgkm)
    (hd : ((regsToMask (regs.filter (· < sbSgprOffset)) &&& m.lgkm.ldsReadUnionMask) == 0) = true) :
    (!ldsReadRegPending regs st) = true := by
  have hno := (land_eq_zero_iff_no_common_bit _ _).mp hd
  cases hp : ldsReadRegPending regs st
  · rfl
  · unfold ldsReadRegPending at hp
    obtain ⟨r, hr1, hr2⟩ := maskLdsReadPending_sound hw hp hc
    exact False.elim (hno r ⟨hr1, hr2⟩)

theorem maskStepLdsSafe_concrete {m : MaskScoreboard} {st : ScoreboardState} {op : SbOp}
    (hw : maskScoreboardWf m = true) (hc : maskConcretizes st m)
    (hs : maskStepLdsSafe m op = true) :
    stepLdsSafe st op = true := by
  unfold maskScoreboardWf at hw
  simp only [Bool.and_eq_true] at hw
  cases op with
  | issueVm _ w _ =>
      exact disjoint_ldsReadPending_concrete w hw.1.2 hc.2.1 hs
  | issueLgkm _ w readsLds _ =>
      unfold maskStepLdsSafe at hs
      unfold stepLdsSafe
      simp only [Bool.and_eq_true] at hs ⊢
      refine ⟨?_, disjoint_ldsReadPending_concrete w hw.1.2 hc.2.1 hs.2⟩
      cases readsLds
      · rfl
      · simp only [Bool.true_and] at hs ⊢
        cases hp : ldsWritePending st
        · rfl
        · unfold ldsWritePending at hp
          simp only [Bool.or_eq_true] at hp
          rcases hp with hlg | hvm
          · have hm := maskLdsPending_sound hw.1.2 hlg hc.2.1
            simp [hm] at hs
          · have hm := maskLdsPending_sound hw.1.1 hvm hc.1
            simp [hm] at hs
  | valuOrMfma _ w =>
      exact disjoint_ldsReadPending_concrete w hw.1.2 hc.2.1 hs
  | sBarrier =>
      unfold maskStepLdsSafe at hs
      unfold stepLdsSafe barrierSafe
      simp only [Bool.and_eq_true] at hs ⊢
      obtain ⟨⟨⟨hlgE, hvsE⟩, hvmH⟩, hldsP⟩ := hs
      refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
      · rw [hc.2.1.2 hlgE]; rfl
      · rw [hc.2.2.2 hvsE]; rfl
      · cases h : st.vmQueue.any (fun op => op.writesHbm)
        · rfl
        · rw [maskHbmPending_sound h hc.1] at hvmH
          cases hvmH
      · cases hp : ldsWritePending st
        · rfl
        · unfold ldsWritePending at hp
          simp only [Bool.or_eq_true] at hp
          rcases hp with hlg | hvm
          · have hm := maskLdsPending_sound hw.1.2 hlg hc.2.1
            simp [hm] at hldsP
          · have hm := maskLdsPending_sound hw.1.1 hvm hc.1
            simp [hm] at hldsP
  | _ => rfl

theorem maskStepNext_concrete {m : MaskScoreboard} {st : ScoreboardState} (op : SbOp)
    (hw : maskScoreboardWf m = true) (hc : maskConcretizes st m) :
    maskScoreboardWf (maskStepNext m op) = true ∧
    maskConcretizes (stepNext st op) (maskStepNext m op) := by
  unfold maskScoreboardWf at hw
  simp only [Bool.and_eq_true] at hw
  cases op with
  | issueVm _ w wHbm =>
      refine ⟨?_, ⟨maskPushQueue_concretizes hc.1 w (regsToMask w) rfl false wHbm, hc.2.1, hc.2.2⟩⟩
      simp [maskScoreboardWf, maskStepNext, maskPushQueue_wf hw.1.1, hw.1.2, hw.2]
  | issueVmLds _ =>
      refine ⟨?_, ⟨maskPushQueue_concretizes hc.1 [] 0 rfl true false, hc.2.1, hc.2.2⟩⟩
      simp [maskScoreboardWf, maskStepNext, maskPushQueue_wf hw.1.1, hw.1.2, hw.2]
  | issueVs _ =>
      refine ⟨?_, ⟨hc.1, hc.2.1, maskPushQueue_concretizes hc.2.2 [] 0 rfl false true⟩⟩
      simp [maskScoreboardWf, maskStepNext, hw.1.1, hw.1.2, maskPushQueue_wf hw.2]
  | issueLgkm r w _ wLds =>
      refine ⟨?_, ⟨hc.1, maskPushQueue_concretizes hc.2.1 w (regsToMask w) rfl wLds false
        (if wLds then r else []) (if wLds then regsToMask r else 0)
        (by cases wLds <;> simp [regsToMask]), hc.2.2⟩⟩
      simp [maskScoreboardWf, maskStepNext, hw.1.1, maskPushQueue_wf hw.1.2, hw.2]
  | valuOrMfma _ _ =>
      exact ⟨by simp [maskScoreboardWf, maskStepNext, hw.1.1, hw.1.2, hw.2], hc⟩
  | waitcnt vm lg =>
      refine ⟨?_, ⟨maskWaitQueue_concretizes vm hc.1, maskWaitLgkmQueue_concretizes lg hw.1.2 hc.2.1, hc.2.2⟩⟩
      simp [maskScoreboardWf, maskStepNext, maskWaitQueue_wf vm hw.1.1, maskWaitLgkmQueue_wf lg hw.1.2, hw.2]
  | waitVscnt vsc =>
      refine ⟨?_, ⟨hc.1, hc.2.1, maskWaitQueue_concretizes vsc hc.2.2⟩⟩
      simp [maskScoreboardWf, maskStepNext, hw.1.1, hw.1.2, maskWaitQueue_wf vsc hw.2]
  | sBarrier =>
      exact ⟨by simp [maskScoreboardWf, maskStepNext, hw.1.1, hw.1.2, hw.2], hc⟩

/-- Single-pass block verifier & state transformer for full `CfgSafe` (zero double-traversal). -/
def maskExecBlockSafe (m : MaskScoreboard) : List SbOp → Option MaskScoreboard
  | [] => some m
  | op :: rest =>
      if maskStepSafe m op then
        maskExecBlockSafe (maskStepNext m op) rest
      else none

/-- Single-pass block verifier & state transformer for `CfgRegSafe` (zero double-traversal). -/
def maskExecBlockRegSafe (m : MaskScoreboard) : List SbOp → Option MaskScoreboard
  | [] => some m
  | op :: rest =>
      if maskStepRegSafe m op then
        maskExecBlockRegSafe (maskStepNext m op) rest
      else none

theorem maskExecBlockSafe_concrete {m mOut : MaskScoreboard} {st : ScoreboardState} {ops : List SbOp}
    (hw : maskScoreboardWf m = true) (hc : maskConcretizes st m)
    (hex : maskExecBlockSafe m ops = some mOut) :
    checkScoreboardAux st ops = true ∧ maskConcretizes (ops.foldl stepNext st) mOut := by
  induction ops generalizing m st with
  | nil =>
      unfold maskExecBlockSafe at hex
      injection hex with hm
      subst hm
      exact ⟨rfl, hc⟩
  | cons op rest ih =>
      unfold maskExecBlockSafe at hex
      split at hex
      · next hs =>
          simp only [maskStepSafe, Bool.and_eq_true] at hs
          have hstep : stepSafe st op = true := by
            simp only [stepSafe, Bool.and_eq_true]
            exact ⟨maskStepRegSafe_concrete hw hc hs.1, maskStepLdsSafe_concrete hw hc hs.2⟩
          have hnx := maskStepNext_concrete op hw hc
          obtain ⟨hchk, hcon⟩ := ih hnx.1 hnx.2 hex
          simp only [checkScoreboardAux, Bool.and_eq_true, List.foldl_cons]
          exact ⟨⟨hstep, hchk⟩, hcon⟩
      · cases hex

theorem maskExecBlockRegSafe_concrete {m mOut : MaskScoreboard} {st : ScoreboardState} {ops : List SbOp}
    (hw : maskScoreboardWf m = true) (hc : maskConcretizes st m)
    (hex : maskExecBlockRegSafe m ops = some mOut) :
    checkScoreboardRegAux st ops = true ∧ maskConcretizes (ops.foldl stepNext st) mOut := by
  induction ops generalizing m st with
  | nil =>
      unfold maskExecBlockRegSafe at hex
      injection hex with hm
      subst hm
      exact ⟨rfl, hc⟩
  | cons op rest ih =>
      unfold maskExecBlockRegSafe at hex
      split at hex
      · next hs =>
          have hstep := maskStepRegSafe_concrete hw hc hs
          have hnx := maskStepNext_concrete op hw hc
          obtain ⟨hchk, hcon⟩ := ih hnx.1 hnx.2 hex
          simp only [checkScoreboardRegAux, Bool.and_eq_true, List.foldl_cons]
          exact ⟨⟨hstep, hchk⟩, hcon⟩
      · cases hex

/-! ## 3. Pre-Built $O(\log B)$ Binary Radix Trie (`PosTrie`) & Single-Pass Whole-CFG Certifier -/

/-- Binary radix trie indexed by LSB-first bits of `key` (depth 16 covers up to 65,536 blocks). -/
inductive PosTrie (α : Type) where
  | leaf
  | node (val : Option α) (bit0 bit1 : PosTrie α)
  deriving Repr, DecidableEq, Inhabited

namespace PosTrie

def getAux {α : Type} : Nat → Nat → PosTrie α → Option α
  | _, _, .leaf => none
  | 0, _, .node v _ _ => v
  | fuel + 1, k, .node v b0 b1 =>
      if k == 0 then v
      else if (k &&& 1) == 0 then getAux fuel (k >>> 1) b0
      else getAux fuel (k >>> 1) b1

@[inline] def mkNode0 {α : Type} (v : Option α) (c0 b1 : PosTrie α) : PosTrie α :=
  match c0 with
  | .leaf => .node v .leaf b1
  | .node cv l r => .node v (.node cv l r) b1

@[inline] def mkNode1 {α : Type} (v : Option α) (b0 c1 : PosTrie α) : PosTrie α :=
  match c1 with
  | .leaf => .node v b0 .leaf
  | .node cv l r => .node v b0 (.node cv l r)

def insertAux {α : Type} : Nat → Nat → α → PosTrie α → PosTrie α
  | 0, _, x, .leaf => .node (some x) .leaf .leaf
  | 0, _, x, .node _ b0 b1 => .node (some x) b0 b1
  | fuel + 1, k, x, .leaf =>
      if k == 0 then .node (some x) .leaf .leaf
      else if (k &&& 1) == 0 then mkNode0 none (insertAux fuel (k >>> 1) x .leaf) .leaf
      else mkNode1 none .leaf (insertAux fuel (k >>> 1) x .leaf)
  | fuel + 1, k, x, .node v b0 b1 =>
      if k == 0 then .node (some x) b0 b1
      else if (k &&& 1) == 0 then mkNode0 v (insertAux fuel (k >>> 1) x b0) b1
      else mkNode1 v b0 (insertAux fuel (k >>> 1) x b1)

def get {α : Type} (t : PosTrie α) (k : Nat) : Option α :=
  getAux 16 k t

def ofListAux {α : Type} (idx : Nat) (acc : PosTrie α) : List α → PosTrie α
  | [] => acc
  | x :: xs => ofListAux (idx + 1) (insertAux 16 idx x acc) xs

def ofList {α : Type} (xs : List α) : PosTrie α :=
  ofListAux 0 .leaf xs

end PosTrie

def checkSuccsTrieLe (mOut : MaskScoreboard) (t : PosTrie MaskScoreboard) (nBlocks : Nat) : List Nat → Bool
  | [] => true
  | s :: rest =>
      decide (s < nBlocks) &&
      (match t.get s with
       | some mSucc => maskLe mOut mSucc
       | none => false) &&
      checkSuccsTrieLe mOut t nBlocks rest

private theorem checkSuccsTrieLe_mem {mOut : MaskScoreboard} {t : PosTrie MaskScoreboard}
    {nBlocks : Nat} {succs : List Nat} {s : Nat} (hs : s ∈ succs)
    (hok : checkSuccsTrieLe mOut t nBlocks succs = true) :
    s < nBlocks ∧ ∃ mSucc, t.get s = some mSucc ∧ maskLe mOut mSucc = true := by
  induction succs with
  | nil => cases hs
  | cons hd tl ih =>
      simp only [checkSuccsTrieLe, Bool.and_eq_true, decide_eq_true_iff] at hok
      rcases List.mem_cons.mp hs with rfl | htl
      · cases hg : t.get s with
        | none => rw [hg] at hok; cases hok.1.2
        | some mS => rw [hg] at hok; exact ⟨hok.1.1, mS, rfl, hok.1.2⟩
      · exact ih htl hok.2

def checkBlocksTrieSafe (t : PosTrie MaskScoreboard) (nBlocks pc : Nat) : List BasicBlock → Bool
  | [] => true
  | bb :: bbs =>
      match t.get pc with
      | none => false
      | some mIn =>
          maskScoreboardWf mIn &&
          (match maskExecBlockSafe mIn bb.ops with
           | none => false
           | some mOut =>
               checkSuccsTrieLe mOut t nBlocks bb.succs &&
               checkBlocksTrieSafe t nBlocks (pc + 1) bbs)

def checkBlocksTrieRegSafe (t : PosTrie MaskScoreboard) (nBlocks pc : Nat) : List BasicBlock → Bool
  | [] => true
  | bb :: bbs =>
      match t.get pc with
      | none => false
      | some mIn =>
          maskScoreboardWf mIn &&
          (match maskExecBlockRegSafe mIn bb.ops with
           | none => false
           | some mOut =>
               checkSuccsTrieLe mOut t nBlocks bb.succs &&
               checkBlocksTrieRegSafe t nBlocks (pc + 1) bbs)

/-- Direct constructor-trie `CfgSafe` checker (zero `PosTrie.ofList` or `DecidableEq` work). -/
def checkCfgTrieSafe (cfg : SbCfg) (t : PosTrie MaskScoreboard) : Bool :=
  match cfg with
  | [] => true
  | _ =>
      (match t.get 0 with
       | some m0 => maskLe emptyMask m0
       | none => false) &&
      checkBlocksTrieSafe t cfg.length 0 cfg

/-- Direct constructor-trie `CfgRegSafe` checker (zero `PosTrie.ofList` or `DecidableEq` work). -/
def checkCfgTrieRegSafe (cfg : SbCfg) (t : PosTrie MaskScoreboard) : Bool :=
  match cfg with
  | [] => true
  | _ =>
      (match t.get 0 with
       | some m0 => maskLe emptyMask m0
       | none => false) &&
      checkBlocksTrieRegSafe t cfg.length 0 cfg

private theorem checkBlocksTrieSafe_at {t : PosTrie MaskScoreboard} {nBlocks base : Nat}
    {bbs : List BasicBlock}
    (hok : checkBlocksTrieSafe t nBlocks base bbs = true) :
    ∀ k bb, bbs[k]? = some bb →
      ∃ mIn mOut,
        t.get (base + k) = some mIn ∧
        maskScoreboardWf mIn = true ∧
        maskExecBlockSafe mIn bb.ops = some mOut ∧
        checkSuccsTrieLe mOut t nBlocks bb.succs = true := by
  induction bbs generalizing base with
  | nil => intro k bb h; simp at h
  | cons hd tl ih =>
      unfold checkBlocksTrieSafe at hok
      cases hg : t.get base with
      | none => rw [hg] at hok; cases hok
      | some mIn =>
          rw [hg] at hok
          simp only [Bool.and_eq_true] at hok
          cases hex : maskExecBlockSafe mIn hd.ops with
          | none => rw [hex] at hok; cases hok.2
          | some mOut =>
              rw [hex] at hok
              simp only [Bool.and_eq_true] at hok
              intro k bb hbb
              cases k with
              | zero =>
                  simp only [List.getElem?_cons_zero, Option.some.injEq] at hbb
                  subst hbb
                  simp only [Nat.add_zero]
                  exact ⟨mIn, mOut, hg, hok.1, hex, hok.2.1⟩
              | succ j =>
                  simp only [List.getElem?_cons_succ] at hbb
                  have hrec := ih hok.2.2 j bb hbb
                  have hadd : base + (j + 1) = (base + 1) + j := by omega
                  rw [hadd]
                  exact hrec

private theorem checkBlocksTrieRegSafe_at {t : PosTrie MaskScoreboard} {nBlocks base : Nat}
    {bbs : List BasicBlock}
    (hok : checkBlocksTrieRegSafe t nBlocks base bbs = true) :
    ∀ k bb, bbs[k]? = some bb →
      ∃ mIn mOut,
        t.get (base + k) = some mIn ∧
        maskScoreboardWf mIn = true ∧
        maskExecBlockRegSafe mIn bb.ops = some mOut ∧
        checkSuccsTrieLe mOut t nBlocks bb.succs = true := by
  induction bbs generalizing base with
  | nil => intro k bb h; simp at h
  | cons hd tl ih =>
      unfold checkBlocksTrieRegSafe at hok
      cases hg : t.get base with
      | none => rw [hg] at hok; cases hok
      | some mIn =>
          rw [hg] at hok
          simp only [Bool.and_eq_true] at hok
          cases hex : maskExecBlockRegSafe mIn hd.ops with
          | none => rw [hex] at hok; cases hok.2
          | some mOut =>
              rw [hex] at hok
              simp only [Bool.and_eq_true] at hok
              intro k bb hbb
              cases k with
              | zero =>
                  simp only [List.getElem?_cons_zero, Option.some.injEq] at hbb
                  subst hbb
                  simp only [Nat.add_zero]
                  exact ⟨mIn, mOut, hg, hok.1, hex, hok.2.1⟩
              | succ j =>
                  simp only [List.getElem?_cons_succ] at hbb
                  have hrec := ih hok.2.2 j bb hbb
                  have hadd : base + (j + 1) = (base + 1) + j := by omega
                  rw [hadd]
                  exact hrec

/-- Master constructive constructor-trie `CfgSafe` reflection theorem. -/
theorem checkCfgTrieSafe_sound {cfg : SbCfg} {t : PosTrie MaskScoreboard}
    (h : checkCfgTrieSafe cfg t = true) : CfgSafe cfg := by
  cases cfg with
  | nil =>
      intro pc st bb _ hbb
      simp at hbb
  | cons b0 brest =>
      unfold checkCfgTrieSafe at h
      simp only [Bool.and_eq_true] at h
      cases hg0 : t.get 0 with
      | none => rw [hg0] at h; cases h.1
      | some m0 =>
          rw [hg0] at h
          have hblks := checkBlocksTrieSafe_at h.2
          have hReach : ∀ pc st, CfgReachable (b0 :: brest) pc st →
              pc < (b0 :: brest).length →
              ∃ mIn, t.get pc = some mIn ∧ maskConcretizes st mIn := by
            intro pc st hr
            induction hr with
            | entry =>
                intro _
                exact ⟨m0, hg0, maskLe_concretizes h.1 maskConcretizes_empty⟩
            | @step p s bbP stP _ hbbP hsMem ih =>
                intro _
                have hpLt : p < (b0 :: brest).length :=
                  if hlt : p < (b0 :: brest).length then hlt
                  else False.elim (by
                    have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
                    rw [hn] at hbbP; cases hbbP)
                obtain ⟨mInP, hmInP, hcP⟩ := ih hpLt
                obtain ⟨mInP', mOutP, hmInP', hwfP, hexP, hsuccP⟩ := hblks p bbP hbbP
                simp only [Nat.zero_add] at hmInP'
                rw [hmInP] at hmInP'
                injection hmInP' with heqM
                subst heqM
                obtain ⟨_, hcOut⟩ := maskExecBlockSafe_concrete hwfP hcP hexP
                obtain ⟨_, mSucc, hmSucc, hleEdge⟩ := checkSuccsTrieLe_mem hsMem hsuccP
                exact ⟨mSucc, hmSucc, maskLe_concretizes hleEdge hcOut⟩
          intro pc st bb hr hbb
          have hpcLt : pc < (b0 :: brest).length :=
            if hlt : pc < (b0 :: brest).length then hlt
            else False.elim (by
              have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
              rw [hn] at hbb; cases hbb)
          obtain ⟨mIn, hmIn, hc⟩ := hReach pc st hr hpcLt
          obtain ⟨mIn', mOut, hmIn', hwf, hex, _⟩ := hblks pc bb hbb
          simp only [Nat.zero_add] at hmIn'
          rw [hmIn] at hmIn'
          injection hmIn' with heqM
          subst heqM
          obtain ⟨hchk, _⟩ := maskExecBlockSafe_concrete hwf hc hex
          exact (checkScoreboardAux_iff st bb.ops).mp hchk

/-- Master constructive constructor-trie `CfgRegSafe` reflection theorem. -/
theorem checkCfgTrieRegSafe_sound {cfg : SbCfg} {t : PosTrie MaskScoreboard}
    (h : checkCfgTrieRegSafe cfg t = true) : CfgRegSafe cfg := by
  cases cfg with
  | nil =>
      intro pc st bb _ hbb
      simp at hbb
  | cons b0 brest =>
      unfold checkCfgTrieRegSafe at h
      simp only [Bool.and_eq_true] at h
      cases hg0 : t.get 0 with
      | none => rw [hg0] at h; cases h.1
      | some m0 =>
          rw [hg0] at h
          have hblks := checkBlocksTrieRegSafe_at h.2
          have hReach : ∀ pc st, CfgReachable (b0 :: brest) pc st →
              pc < (b0 :: brest).length →
              ∃ mIn, t.get pc = some mIn ∧ maskConcretizes st mIn := by
            intro pc st hr
            induction hr with
            | entry =>
                intro _
                exact ⟨m0, hg0, maskLe_concretizes h.1 maskConcretizes_empty⟩
            | @step p s bbP stP _ hbbP hsMem ih =>
                intro _
                have hpLt : p < (b0 :: brest).length :=
                  if hlt : p < (b0 :: brest).length then hlt
                  else False.elim (by
                    have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
                    rw [hn] at hbbP; cases hbbP)
                obtain ⟨mInP, hmInP, hcP⟩ := ih hpLt
                obtain ⟨mInP', mOutP, hmInP', hwfP, hexP, hsuccP⟩ := hblks p bbP hbbP
                simp only [Nat.zero_add] at hmInP'
                rw [hmInP] at hmInP'
                injection hmInP' with heqM
                subst heqM
                obtain ⟨_, hcOut⟩ := maskExecBlockRegSafe_concrete hwfP hcP hexP
                obtain ⟨_, mSucc, hmSucc, hleEdge⟩ := checkSuccsTrieLe_mem hsMem hsuccP
                exact ⟨mSucc, hmSucc, maskLe_concretizes hleEdge hcOut⟩
          intro pc st bb hr hbb
          have hpcLt : pc < (b0 :: brest).length :=
            if hlt : pc < (b0 :: brest).length then hlt
            else False.elim (by
              have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
              rw [hn] at hbb; cases hbb)
          obtain ⟨mIn, hmIn, hc⟩ := hReach pc st hr hpcLt
          obtain ⟨mIn', mOut, hmIn', hwf, hex, _⟩ := hblks pc bb hbb
          simp only [Nat.zero_add] at hmIn'
          rw [hmIn] at hmIn'
          injection hmIn' with heqM
          subst heqM
          obtain ⟨hchk, _⟩ := maskExecBlockRegSafe_concrete hwf hc hex
          exact (checkScoreboardRegAux_iff st bb.ops).mp hchk

/-- List-based wrapper for `CfgSafe` (`minv.length == cfg.length` + `checkCfgTrieSafe`). -/
def checkCfgMaskSafe (cfg : SbCfg) (minv : List MaskScoreboard) : Bool :=
  (minv.length == cfg.length) &&
  match PosTrie.ofList minv with
  | .leaf => cfg.isEmpty
  | .node v b0 b1 => checkCfgTrieSafe cfg (.node v b0 b1)

/-- List-based wrapper for `CfgRegSafe` (`minv.length == cfg.length` + `checkCfgTrieRegSafe`). -/
def checkCfgMaskRegSafe (cfg : SbCfg) (minv : List MaskScoreboard) : Bool :=
  (minv.length == cfg.length) &&
  match PosTrie.ofList minv with
  | .leaf => cfg.isEmpty
  | .node v b0 b1 => checkCfgTrieRegSafe cfg (.node v b0 b1)

/-- Master list-based `CfgSafe` reflection theorem. -/
theorem checkCfgMaskSafe_sound {cfg : SbCfg} {minv : List MaskScoreboard}
    (h : checkCfgMaskSafe cfg minv = true) : CfgSafe cfg := by
  unfold checkCfgMaskSafe at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨_, ht⟩
  cases htr : PosTrie.ofList minv with
  | leaf =>
      rw [htr] at ht
      have hnil : cfg = [] := List.isEmpty_iff.mp ht
      subst hnil
      intro pc st bb _ hbb
      simp at hbb
  | node v b0 b1 =>
      rw [htr] at ht
      exact checkCfgTrieSafe_sound ht

/-- Master list-based `CfgRegSafe` reflection theorem. -/
theorem checkCfgMaskRegSafe_sound {cfg : SbCfg} {minv : List MaskScoreboard}
    (h : checkCfgMaskRegSafe cfg minv = true) : CfgRegSafe cfg := by
  unfold checkCfgMaskRegSafe at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨_, ht⟩
  cases htr : PosTrie.ofList minv with
  | leaf =>
      rw [htr] at ht
      have hnil : cfg = [] := List.isEmpty_iff.mp ht
      subst hnil
      intro pc st bb _ hbb
      simp at hbb
  | node v b0 b1 =>
      rw [htr] at ht
      exact checkCfgTrieRegSafe_sound ht

/-! ## 4. Monomorphic Zero-Metavar AST Combinators for Fast Certificate Elaboration -/

def rn0 : List Nat := @List.nil Nat
def rn1 (a : Nat) : List Nat := @List.cons Nat a (@List.nil Nat)
def rn2 (a b : Nat) : List Nat := @List.cons Nat a (@List.cons Nat b (@List.nil Nat))
def rn3 (a b c : Nat) : List Nat := @List.cons Nat a (@List.cons Nat b (@List.cons Nat c (@List.nil Nat)))
def rn4 (a b c d : Nat) : List Nat := @List.cons Nat a (rn3 b c d)
def rnc (a : Nat) (xs : List Nat) : List Nat := @List.cons Nat a xs
def rnCat (a b : List Nat) : List Nat := @List.append Nat a b

def ops0 : List SbOp := @List.nil SbOp
def opsc (x : SbOp) (xs : List SbOp) : List SbOp := @List.cons SbOp x xs
def opsCat (a b : List SbOp) : List SbOp := @List.append SbOp a b

def bbs0 : SbCfg := @List.nil BasicBlock
def bbsc (x : BasicBlock) (xs : SbCfg) : SbCfg := @List.cons BasicBlock x xs
def bbsCat (a b : SbCfg) : SbCfg := @List.append BasicBlock a b

def mslots0 : List MaskSlot := @List.nil MaskSlot
def mslotsc (x : MaskSlot) (xs : List MaskSlot) : List MaskSlot := @List.cons MaskSlot x xs
def mslotsCat (a b : List MaskSlot) : List MaskSlot := @List.append MaskSlot a b

def mtLeaf : PosTrie MaskScoreboard := @PosTrie.leaf MaskScoreboard
def mtSome (v : MaskScoreboard) (b0 b1 : PosTrie MaskScoreboard) : PosTrie MaskScoreboard :=
  @PosTrie.node MaskScoreboard (@Option.some MaskScoreboard v) b0 b1
def mtNone (b0 b1 : PosTrie MaskScoreboard) : PosTrie MaskScoreboard :=
  @PosTrie.node MaskScoreboard (@Option.none MaskScoreboard) b0 b1

end OpLean.AMDGPU
