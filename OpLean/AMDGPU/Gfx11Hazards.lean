/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.EncodeSound

/-!
# gfx11 Software Hazards: `VALUTransUse` and `WMMA` D→A/B/C (`OpLean.AMDGPU.Gfx11Hazards`)

On gfx1100 the hardware does not interlock two VALU dependencies; LLVM's `GCNHazardRecognizer`
(`fixVALUTransUseHazard`, `fixWMMAHazards`) inserts waits instead. Of the gfx11 software hazards
only these two can arise from the instructions OpLean emits (`v_exp_f32`/`v_rcp_f32` are the only
TRANS ops; `v_wmma` is the only WMMA; `Cdna3InstrRdna3Ok` keeps every scalar operand below SGPR 106,
so no emitted instruction writes VCC (`s106`/`s107`), M0 or EXEC (`Cdna3InstrRdna3Ok_sgprWrites_lt`;
VALU writes go to VGPRs only in the modelled subset, which has no `v_cmp`/carry-out ops) and the
VCC/M0/EXEC/lane-mask write hazards, which all need such a write, are unreachable; the remaining
gfx11 rules concern instructions we never emit or other chips).

This file gives
1. an abstract instruction view `Gfx11HzOp` (VGPR bit masks) and the classification
   `Cdna3Instr.gfx11HzOp` (trusted: which instructions are VALU / TRANS / WMMA and which VGPRs they
   read and write);
2. the declarative hazard predicates `TransUseHazard` / `WmmaHazard` on a straight-line trace and
   `Gfx11HazardFree`;
3. an abstract state machine (`gfx11StepSafe`, `gfx11StepNext`) with a pointwise order;
4. a CFG checker `gfx11CheckInv blocks inv` that validates per-block invariants, and its soundness
   theorem `gfx11CheckInv_sound`: every trace along every CFG path from the entry block is
   hazard-free (`CfgGfx11HazardFree`);
5. the untrusted invariant inference `gfx11HzAnalyze` and the program-level checker
   `gfx11HazardCheckProgram` with `gfx11HazardCheckProgram_sound`.

**The hazard rules (stricter than LLVM 18).**
* *TRANS use.* A VALU or WMMA `c` reading VGPR `r` is hazardous if an earlier TRANS op `p` wrote
  `r`, at most 5 VALUs (including WMMAs and `v_nop`) lie strictly between them, and no
  `s_waitcnt_depctr 0x0fff` lies between them. LLVM additionally lets two intervening TRANS ops or
  any VMEM/FLAT/DS/EXP instruction expire the hazard; we do not.
* *WMMA.* A WMMA `c` with operands `A`, `B`, `C` is hazardous if the last VALU before it is a WMMA
  `p` whose destination `D` overlaps `A` or `B`, or overlaps `C` unless `p` and `c` have the same
  opcode and `D = C` exactly (LLVM exempts any `C` overlap with the same opcode and no source
  modifiers; OpLean emits no modifiers).
Since our hazard set contains LLVM's, `Gfx11HazardFree` implies freedom from the LLVM hazards.
-/

@[expose] public section

namespace OpLean.AMDGPU

open OpLean.Lang

-- ===========================================================================
-- 1. Abstract instructions
-- ===========================================================================

/-- Hazard-relevant view of one instruction. VGPR sets are bit masks (bit `i` = `v[i]`). -/
inductive Gfx11HzOp where
  /-- A VALU reading VGPR mask `rd`, writing `wr`; `trans` marks a TRANS op (`v_exp_f32`,
  `v_rcp_f32`). `v_nop` is `.valu 0 0 false`. -/
  | valu (rd wr : Nat) (trans : Bool)
  /-- A WMMA with opcode `opc`, destination mask `d`, `A ∪ B` mask `ab`, and accumulator mask `c`. -/
  | wmma (opc d ab c : Nat)
  /-- `s_waitcnt_depctr simm16`. -/
  | depctr (simm16 : Nat)
  /-- Any instruction that is not a VALU (SALU, SMEM, DS, VMEM, branches, `s_waitcnt`, …). -/
  | other
  deriving Repr, DecidableEq, Inhabited

namespace Gfx11HzOp

/-- VGPRs read by a VALU or WMMA. -/
def readsV : Gfx11HzOp → Nat
  | .valu rd _ _ => rd
  | .wmma _ _ ab c => ab ||| c
  | _ => 0

/-- VGPRs written by a TRANS op (empty for every other instruction). -/
def transWr : Gfx11HzOp → Nat
  | .valu _ wr true => wr
  | _ => 0

/-- Counts in the hazard windows as a VALU (LLVM `SIInstrInfo::isVALU`). -/
def isValu : Gfx11HzOp → Bool
  | .valu .. | .wmma .. => true
  | _ => false

/-- `s_waitcnt_depctr 0x0fff` (`va_vdst = 0`): the exact wait LLVM uses to expire `VALUTransUse`. -/
def clearsTrans : Gfx11HzOp → Bool
  | .depctr i => i == 0x0fff
  | _ => false

end Gfx11HzOp

-- ===========================================================================
-- 2. Declarative hazard predicates
-- ===========================================================================

/-- `VALUTransUse` hazard somewhere in the straight-line trace `tr`: a TRANS op `p`, then `mid`
(at most 5 VALUs, no `s_waitcnt_depctr 0x0fff`), then a VALU/WMMA `c` reading a VGPR `p` wrote. -/
def TransUseHazard (tr : List Gfx11HzOp) : Prop :=
  ∃ pre p mid c post, tr = pre ++ p :: (mid ++ c :: post) ∧
    p.transWr &&& c.readsV ≠ 0 ∧
    mid.countP (·.isValu) ≤ 5 ∧
    ∀ op ∈ mid, op.clearsTrans = false

/-- `WMMA` D→A/B/C hazard somewhere in `tr`: a WMMA, no VALU, then a WMMA reading its result
(the same-opcode `D = C` accumulation chain is exempt). -/
def WmmaHazard (tr : List Gfx11HzOp) : Prop :=
  ∃ pre opc d ab c mid opc' d' ab' c' post,
    tr = pre ++ Gfx11HzOp.wmma opc d ab c :: (mid ++ Gfx11HzOp.wmma opc' d' ab' c' :: post) ∧
    (∀ op ∈ mid, op.isValu = false) ∧
    (d &&& ab' ≠ 0 ∨ (d &&& c' ≠ 0 ∧ ¬ (opc = opc' ∧ d = c')))

/-- A straight-line instruction trace free of both gfx11 software hazards. -/
def Gfx11HazardFree (tr : List Gfx11HzOp) : Prop :=
  ¬ TransUseHazard tr ∧ ¬ WmmaHazard tr

-- ===========================================================================
-- 3. Mask lemmas
-- ===========================================================================

/-- Mask inclusion. -/
def MaskSub (a b : Nat) : Prop := ∀ i, a.testBit i = true → b.testBit i = true

/-- Decidable mask inclusion used by the checker. -/
def hzMaskLe (a b : Nat) : Bool := (a ||| b) == b

theorem hzMaskLe_iff {a b : Nat} : hzMaskLe a b = true ↔ MaskSub a b := by
  unfold hzMaskLe MaskSub
  constructor
  · intro h i hi
    have h' : a ||| b = b := by simpa using h
    have hb := congrArg (fun x => x.testBit i) h'
    simp only [Nat.testBit_or, hi, Bool.true_or] at hb
    exact hb.symm
  · intro h
    have : a ||| b = b := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_or]
      cases ha : a.testBit i
      · simp
      · simp [h i ha]
    simp [this]

theorem MaskSub.refl (a : Nat) : MaskSub a a := fun _ h => h

theorem MaskSub.trans {a b c : Nat} (h₁ : MaskSub a b) (h₂ : MaskSub b c) : MaskSub a c :=
  fun i h => h₂ i (h₁ i h)

theorem MaskSub.zero (a : Nat) : MaskSub 0 a := by
  intro i h; simp at h

theorem MaskSub.or_left (a b : Nat) : MaskSub a (a ||| b) := by
  intro i h; simp [Nat.testBit_or, h]

theorem MaskSub.or_right (a b : Nat) : MaskSub b (a ||| b) := by
  intro i h; simp [Nat.testBit_or, h]

theorem MaskSub.or_mono {a b c d : Nat} (h₁ : MaskSub a c) (h₂ : MaskSub b d) :
    MaskSub (a ||| b) (c ||| d) := by
  intro i h
  rw [Nat.testBit_or] at h ⊢
  cases ha : a.testBit i
  · rw [ha, Bool.false_or] at h; simp [h₂ i h]
  · simp [h₁ i ha]

theorem land_eq_zero_iff {a b : Nat} :
    a &&& b = 0 ↔ ∀ i, a.testBit i = true → b.testBit i = false := by
  constructor
  · intro h i ha
    have hb := congrArg (fun x => x.testBit i) h
    simp only [Nat.testBit_and, ha, Bool.true_and, Nat.zero_testBit] at hb
    exact hb
  · intro h
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, Nat.zero_testBit]
    cases ha : a.testBit i
    · simp
    · simp [h i ha]

/-- Shrinking the second operand preserves disjointness. -/
theorem land_zero_of_sub {r a b : Nat} (hs : MaskSub a b) (h : r &&& b = 0) : r &&& a = 0 := by
  rw [land_eq_zero_iff] at h ⊢
  intro i hr
  cases ha : a.testBit i
  · rfl
  · have := h i hr; rw [hs i ha] at this; exact this

/-- Growing the second operand preserves overlap. -/
theorem land_ne_zero_of_sub {r a b : Nat} (hs : MaskSub a b) (h : r &&& a ≠ 0) : r &&& b ≠ 0 :=
  fun hb => h (land_zero_of_sub hs hb)

-- ===========================================================================
-- 4. Abstract state machine
-- ===========================================================================

/-- Abstract hazard state at a program point.
* `t0 … t5`: `tk` = VGPRs written by a TRANS op with exactly `k` VALUs executed since (and no
  `s_waitcnt_depctr 0x0fff`); a TRANS write older than 5 VALUs can no longer be hazardous.
* `wd`: union of the destination masks of the WMMAs that may be the most recent VALU.
* `wk`, `we`: if `wk ≠ 0`, every path on which the most recent VALU is a WMMA has opcode `wk - 1`
  and destination mask exactly `we` (used for the `D = C` accumulation exemption); `wk = 0` means
  no such information. -/
structure Gfx11HzState where
  t0 : Nat := 0
  t1 : Nat := 0
  t2 : Nat := 0
  t3 : Nat := 0
  t4 : Nat := 0
  t5 : Nat := 0
  wd : Nat := 0
  wk : Nat := 0
  we : Nat := 0
  deriving Repr, DecidableEq, Inhabited

namespace Gfx11HzState

/-- Every TRANS write still inside the 5-VALU window. -/
def live (s : Gfx11HzState) : Nat := s.t0 ||| s.t1 ||| s.t2 ||| s.t3 ||| s.t4 ||| s.t5

/-- The TRANS writes that are exactly `v` VALUs old. -/
def slot (s : Gfx11HzState) : Nat → Nat
  | 0 => s.t0
  | 1 => s.t1
  | 2 => s.t2
  | 3 => s.t3
  | 4 => s.t4
  | 5 => s.t5
  | _ => 0

/-- Pointwise order: `a.le b` means `b` over-approximates every hazard `a` can cause. -/
def le (a b : Gfx11HzState) : Bool :=
  hzMaskLe a.t0 b.t0 && hzMaskLe a.t1 b.t1 && hzMaskLe a.t2 b.t2 && hzMaskLe a.t3 b.t3 &&
  hzMaskLe a.t4 b.t4 && hzMaskLe a.t5 b.t5 && hzMaskLe a.wd b.wd &&
  (b.wk == 0 || a.wd == 0 || (a.wk == b.wk && a.we == b.we))

/-- Least upper bound (used only by the untrusted invariant inference). -/
def join (a b : Gfx11HzState) : Gfx11HzState :=
  let ke : Nat × Nat :=
    if a.wd == 0 then (b.wk, b.we)
    else if b.wd == 0 then (a.wk, a.we)
    else if a.wk == b.wk && a.we == b.we then (a.wk, a.we) else (0, 0)
  ⟨a.t0 ||| b.t0, a.t1 ||| b.t1, a.t2 ||| b.t2, a.t3 ||| b.t3, a.t4 ||| b.t4, a.t5 ||| b.t5,
   a.wd ||| b.wd, ke.1, ke.2⟩

/-- Propositional form of `le`. -/
def Le (a b : Gfx11HzState) : Prop :=
  MaskSub a.t0 b.t0 ∧ MaskSub a.t1 b.t1 ∧ MaskSub a.t2 b.t2 ∧ MaskSub a.t3 b.t3 ∧
  MaskSub a.t4 b.t4 ∧ MaskSub a.t5 b.t5 ∧ MaskSub a.wd b.wd ∧
  (b.wk = 0 ∨ a.wd = 0 ∨ (a.wk = b.wk ∧ a.we = b.we))

theorem le_iff {a b : Gfx11HzState} : a.le b = true ↔ a.Le b := by
  simp only [le, Le, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, hzMaskLe_iff, and_assoc, or_assoc]

theorem Le.refl (a : Gfx11HzState) : a.Le a :=
  ⟨.refl _, .refl _, .refl _, .refl _, .refl _, .refl _, .refl _, Or.inr (Or.inr ⟨rfl, rfl⟩)⟩

theorem Le.trans {a b c : Gfx11HzState} (h₁ : a.Le b) (h₂ : b.Le c) : a.Le c := by
  obtain ⟨a0, a1, a2, a3, a4, a5, aw, ak⟩ := h₁
  obtain ⟨b0, b1, b2, b3, b4, b5, bw, bk⟩ := h₂
  refine ⟨a0.trans b0, a1.trans b1, a2.trans b2, a3.trans b3, a4.trans b4, a5.trans b5,
    aw.trans bw, ?_⟩
  rcases bk with hc | hb | ⟨hk, he⟩
  · exact Or.inl hc
  · right; left
    apply Nat.eq_of_testBit_eq
    intro i
    cases hi : a.wd.testBit i
    · simp
    · have := aw i hi; rw [hb] at this; simp at this
  · rcases ak with hb' | ha | ⟨hk', he'⟩
    · left; rw [← hk, hb']
    · right; left; exact ha
    · right; right; exact ⟨hk'.trans hk, he'.trans he⟩

theorem bot_Le (s : Gfx11HzState) : ({} : Gfx11HzState).Le s :=
  ⟨.zero _, .zero _, .zero _, .zero _, .zero _, .zero _, .zero _, Or.inr (Or.inl rfl)⟩

theorem slot_sub_live (s : Gfx11HzState) {v : Nat} (hv : v ≤ 5) : MaskSub (s.slot v) s.live := by
  intro i h
  unfold live
  match v, hv with
  | 0, _ => simp [slot] at h; simp [Nat.testBit_or, h]
  | 1, _ => simp [slot] at h; simp [Nat.testBit_or, h]
  | 2, _ => simp [slot] at h; simp [Nat.testBit_or, h]
  | 3, _ => simp [slot] at h; simp [Nat.testBit_or, h]
  | 4, _ => simp [slot] at h; simp [Nat.testBit_or, h]
  | 5, _ => simp [slot] at h; simp [Nat.testBit_or, h]

theorem live_mono {a b : Gfx11HzState} (h : a.Le b) : MaskSub a.live b.live := by
  obtain ⟨h0, h1, h2, h3, h4, h5, _, _⟩ := h
  exact .or_mono (.or_mono (.or_mono (.or_mono (.or_mono h0 h1) h2) h3) h4) h5

end Gfx11HzState

/-- Is `op` hazard-free in abstract state `s`? -/
def gfx11StepSafe (s : Gfx11HzState) : Gfx11HzOp → Bool
  | .valu rd _ _ => rd &&& s.live == 0
  | .wmma opc _ ab c =>
      (ab ||| c) &&& s.live == 0 && ab &&& s.wd == 0 &&
        (c &&& s.wd == 0 || (s.wk == opc + 1 && s.we == c))
  | _ => true

/-- Abstract effect of `op`. -/
def gfx11StepNext (s : Gfx11HzState) : Gfx11HzOp → Gfx11HzState
  | .valu _ wr t => ⟨if t then wr else 0, s.t0, s.t1, s.t2, s.t3, s.t4, 0, 0, 0⟩
  | .wmma opc d _ _ => ⟨0, s.t0, s.t1, s.t2, s.t3, s.t4, d, opc + 1, d⟩
  | .depctr i => if i == 0x0fff then ⟨0, 0, 0, 0, 0, 0, s.wd, s.wk, s.we⟩ else s
  | .other => s

/-- Run a block: (every op safe?, final state). -/
def gfx11RunOps : Gfx11HzState → List Gfx11HzOp → Bool × Gfx11HzState
  | s, [] => (true, s)
  | s, op :: rest =>
      let r := gfx11RunOps (gfx11StepNext s op) rest
      (gfx11StepSafe s op && r.1, r.2)

theorem gfx11StepSafe_anti {a b : Gfx11HzState} (hle : a.Le b) (op : Gfx11HzOp)
    (h : gfx11StepSafe b op = true) : gfx11StepSafe a op = true := by
  have hlive := Gfx11HzState.live_mono hle
  obtain ⟨_, _, _, _, _, _, hwd, hk⟩ := hle
  cases op with
  | valu rd wr t =>
      simp only [gfx11StepSafe, beq_iff_eq] at h ⊢
      exact land_zero_of_sub hlive h
  | wmma opc d ab c =>
      simp only [gfx11StepSafe, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h ⊢
      obtain ⟨⟨h1, h2⟩, h3⟩ := h
      refine ⟨⟨land_zero_of_sub hlive h1, land_zero_of_sub hwd h2⟩, ?_⟩
      rcases h3 with h3 | ⟨hk3, he3⟩
      · exact Or.inl (land_zero_of_sub hwd h3)
      · rcases hk with hk | hz | ⟨hk', he'⟩
        · omega
        · left; rw [hz]; simp
        · right; exact ⟨hk'.trans hk3, he'.trans he3⟩
  | depctr _ => rfl
  | other => rfl

theorem gfx11StepNext_mono {a b : Gfx11HzState} (hle : a.Le b) (op : Gfx11HzOp) :
    (gfx11StepNext a op).Le (gfx11StepNext b op) := by
  obtain ⟨h0, h1, h2, h3, h4, h5, hwd, hk⟩ := hle
  cases op with
  | valu rd wr t =>
      exact ⟨.refl _, h0, h1, h2, h3, h4, .refl _, Or.inr (Or.inl rfl)⟩
  | wmma opc d ab c =>
      exact ⟨.refl _, h0, h1, h2, h3, h4, .refl _, Or.inr (Or.inr ⟨rfl, rfl⟩)⟩
  | depctr i =>
      simp only [gfx11StepNext]
      split
      · exact ⟨.refl _, .refl _, .refl _, .refl _, .refl _, .refl _, hwd, hk⟩
      · exact ⟨h0, h1, h2, h3, h4, h5, hwd, hk⟩
  | other => exact ⟨h0, h1, h2, h3, h4, h5, hwd, hk⟩

theorem gfx11RunOps_anti {a b : Gfx11HzState} (hle : a.Le b) :
    ∀ ops, (gfx11RunOps b ops).1 = true →
      (gfx11RunOps a ops).1 = true ∧ (gfx11RunOps a ops).2.Le (gfx11RunOps b ops).2 := by
  intro ops
  induction ops generalizing a b with
  | nil => intro _; exact ⟨rfl, hle⟩
  | cons op rest ih =>
      intro h
      simp only [gfx11RunOps, Bool.and_eq_true] at h ⊢
      obtain ⟨hs, hr⟩ := h
      have := ih (gfx11StepNext_mono hle op) hr
      exact ⟨⟨gfx11StepSafe_anti hle op hs, this.1⟩, this.2⟩

theorem gfx11RunOps_append (s : Gfx11HzState) (xs ys : List Gfx11HzOp) :
    gfx11RunOps s (xs ++ ys) =
      ((gfx11RunOps s xs).1 && (gfx11RunOps (gfx11RunOps s xs).2 ys).1,
        (gfx11RunOps (gfx11RunOps s xs).2 ys).2) := by
  induction xs generalizing s with
  | nil => simp [gfx11RunOps]
  | cons x xs ih =>
      simp only [List.cons_append, gfx11RunOps, ih, Bool.and_assoc]

-- ===========================================================================
-- 5. Soundness of the abstract machine w.r.t. the declarative hazards
-- ===========================================================================

private theorem stepNext_valu_slot (s : Gfx11HzState) (rd wr : Nat) (t : Bool) {v : Nat}
    (hv : v ≤ 4) : (gfx11StepNext s (.valu rd wr t)).slot (v + 1) = s.slot v := by
  match v, hv with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl
  | 4, _ => rfl

private theorem stepNext_wmma_slot (s : Gfx11HzState) (opc d ab c : Nat) {v : Nat}
    (hv : v ≤ 4) : (gfx11StepNext s (.wmma opc d ab c)).slot (v + 1) = s.slot v := by
  match v, hv with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl
  | 4, _ => rfl

/-- A TRANS write `w` that is `v` VALUs old stays tracked (`v + #VALUs ≤ 5`, no clearing wait). -/
private theorem track_trans {w : Nat} :
    ∀ (mid : List Gfx11HzOp) (s : Gfx11HzState) (v : Nat),
      MaskSub w (s.slot v) → v + mid.countP (·.isValu) ≤ 5 →
      (∀ op ∈ mid, op.clearsTrans = false) →
      MaskSub w ((gfx11RunOps s mid).2.slot (v + mid.countP (·.isValu)))
  | [], s, v, h, _, _ => by simpa [gfx11RunOps] using h
  | op :: rest, s, v, h, hcnt, hcl => by
      have hcl' : ∀ o ∈ rest, o.clearsTrans = false := fun o ho => hcl o (List.mem_cons_of_mem _ ho)
      simp only [gfx11RunOps]
      cases op with
      | valu rd wr t =>
          have hc : (Gfx11HzOp.valu rd wr t :: rest).countP (·.isValu) =
              rest.countP (·.isValu) + 1 := by simp [Gfx11HzOp.isValu]
          rw [hc] at hcnt ⊢
          have hv : v ≤ 4 := by omega
          have h' : MaskSub w ((gfx11StepNext s (.valu rd wr t)).slot (v + 1)) := by
            rw [stepNext_valu_slot s rd wr t hv]; exact h
          have := track_trans rest _ (v + 1) h' (by omega) hcl'
          rwa [show v + 1 + rest.countP (·.isValu) = v + (rest.countP (·.isValu) + 1) by omega]
            at this
      | wmma opc d ab c =>
          have hc : (Gfx11HzOp.wmma opc d ab c :: rest).countP (·.isValu) =
              rest.countP (·.isValu) + 1 := by simp [Gfx11HzOp.isValu]
          rw [hc] at hcnt ⊢
          have hv : v ≤ 4 := by omega
          have h' : MaskSub w ((gfx11StepNext s (.wmma opc d ab c)).slot (v + 1)) := by
            rw [stepNext_wmma_slot s opc d ab c hv]; exact h
          have := track_trans rest _ (v + 1) h' (by omega) hcl'
          rwa [show v + 1 + rest.countP (·.isValu) = v + (rest.countP (·.isValu) + 1) by omega]
            at this
      | depctr i =>
          have hc : (Gfx11HzOp.depctr i :: rest).countP (·.isValu) = rest.countP (·.isValu) := by
            simp [Gfx11HzOp.isValu]
          rw [hc] at hcnt ⊢
          have hi : (i == 0x0fff) = false := by
            have := hcl (.depctr i) List.mem_cons_self
            simpa [Gfx11HzOp.clearsTrans] using this
          have hs : gfx11StepNext s (.depctr i) = s := by simp [gfx11StepNext, hi]
          rw [hs]
          exact track_trans rest s v h hcnt hcl'
      | other =>
          have hc : (Gfx11HzOp.other :: rest).countP (·.isValu) = rest.countP (·.isValu) := by
            simp [Gfx11HzOp.isValu]
          rw [hc] at hcnt ⊢
          exact track_trans rest s v h hcnt hcl'

/-- Ops that are not VALUs keep the "last VALU was a WMMA" information. -/
private theorem track_wmma :
    ∀ (mid : List Gfx11HzOp) (s : Gfx11HzState), (∀ op ∈ mid, op.isValu = false) →
      (gfx11RunOps s mid).2.wd = s.wd ∧ (gfx11RunOps s mid).2.wk = s.wk ∧
        (gfx11RunOps s mid).2.we = s.we
  | [], s, _ => ⟨rfl, rfl, rfl⟩
  | op :: rest, s, h => by
      have h' : ∀ o ∈ rest, o.isValu = false := fun o ho => h o (List.mem_cons_of_mem _ ho)
      have hop := h op List.mem_cons_self
      simp only [gfx11RunOps]
      cases op with
      | valu => simp [Gfx11HzOp.isValu] at hop
      | wmma => simp [Gfx11HzOp.isValu] at hop
      | depctr i =>
          obtain ⟨a, b, c⟩ := track_wmma rest (gfx11StepNext s (.depctr i)) h'
          rw [a, b, c]
          simp only [gfx11StepNext]
          split <;> exact ⟨rfl, rfl, rfl⟩
      | other => exact track_wmma rest s h'

theorem gfx11RunOps_not_transUse {tr : List Gfx11HzOp} (s : Gfx11HzState)
    (h : (gfx11RunOps s tr).1 = true) : ¬ TransUseHazard tr := by
  rintro ⟨pre, p, mid, c, post, rfl, hov, hcnt, hcl⟩
  rw [gfx11RunOps_append] at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨_, h⟩ := h
  generalize (gfx11RunOps s pre).2 = s1 at h
  simp only [gfx11RunOps, Bool.and_eq_true] at h
  obtain ⟨_, h⟩ := h
  rw [gfx11RunOps_append] at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨_, h⟩ := h
  simp only [gfx11RunOps, Bool.and_eq_true] at h
  obtain ⟨hc, _⟩ := h
  -- `p` is a TRANS op writing `wr`
  cases p with
  | valu rd wr t =>
      cases t with
      | false => simp [Gfx11HzOp.transWr] at hov
      | true =>
          have h0 : MaskSub wr ((gfx11StepNext s1 (.valu rd wr true)).slot 0) :=
            MaskSub.refl wr
          have htr := track_trans mid _ 0 h0 (by omega) hcl
          generalize (gfx11RunOps (gfx11StepNext s1 (.valu rd wr true)) mid).2 = S at htr hc
          have hlive : MaskSub wr S.live :=
            htr.trans (Gfx11HzState.slot_sub_live S (by omega))
          simp only [Gfx11HzOp.transWr] at hov
          have hov' : c.readsV &&& S.live ≠ 0 := by
            rw [Nat.and_comm] at hov
            exact land_ne_zero_of_sub hlive hov
          cases c with
          | valu rd' wr' t' =>
              simp only [gfx11StepSafe, beq_iff_eq] at hc
              exact hov' hc
          | wmma opc d ab cc =>
              simp only [gfx11StepSafe, Bool.and_eq_true, beq_iff_eq] at hc
              exact hov' hc.1.1
          | depctr _ => simp [Gfx11HzOp.readsV] at hov'
          | other => simp [Gfx11HzOp.readsV] at hov'
  | wmma => simp [Gfx11HzOp.transWr] at hov
  | depctr => simp [Gfx11HzOp.transWr] at hov
  | other => simp [Gfx11HzOp.transWr] at hov

theorem gfx11RunOps_not_wmma {tr : List Gfx11HzOp} (s : Gfx11HzState)
    (h : (gfx11RunOps s tr).1 = true) : ¬ WmmaHazard tr := by
  rintro ⟨pre, opc, d, ab, c, mid, opc', d', ab', c', post, rfl, hmid, hov⟩
  rw [gfx11RunOps_append] at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨_, h⟩ := h
  generalize (gfx11RunOps s pre).2 = s1 at h
  simp only [gfx11RunOps, Bool.and_eq_true] at h
  obtain ⟨_, h⟩ := h
  rw [gfx11RunOps_append] at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨_, h⟩ := h
  simp only [gfx11RunOps, Bool.and_eq_true] at h
  obtain ⟨hc, _⟩ := h
  obtain ⟨hwd, hwk, hwe⟩ := track_wmma mid (gfx11StepNext s1 (.wmma opc d ab c)) hmid
  generalize (gfx11RunOps (gfx11StepNext s1 (.wmma opc d ab c)) mid).2 = S at hwd hwk hwe hc
  change S.wd = d at hwd
  change S.wk = opc + 1 at hwk
  change S.we = d at hwe
  simp only [gfx11StepSafe, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hc
  obtain ⟨⟨_, hab⟩, hcc⟩ := hc
  rw [hwd] at hab
  rcases hov with hov | ⟨hov, hne⟩
  · exact hov (by rw [Nat.and_comm]; exact hab)
  · rcases hcc with hcc | ⟨hk, he⟩
    · rw [hwd, Nat.and_comm] at hcc; exact hov hcc
    · rw [hwk] at hk; rw [hwe] at he
      exact hne ⟨by omega, he⟩

/-- **Abstract soundness on straight-line code.** If every op of `tr` is safe from any abstract
state, `tr` contains neither gfx11 hazard. -/
theorem gfx11RunOps_hazardFree {tr : List Gfx11HzOp} (s : Gfx11HzState)
    (h : (gfx11RunOps s tr).1 = true) : Gfx11HazardFree tr :=
  ⟨gfx11RunOps_not_transUse s h, gfx11RunOps_not_wmma s h⟩

-- ===========================================================================
-- 6. Instruction classification (trusted hardware facts)
-- ===========================================================================

/-- Bit mask of `v[base … base+n-1]`. -/
def gfx11SpanMask (base n : Nat) : Nat := ((1 <<< n) - 1) <<< base

/-- VGPRs named by a VALU operand span. The 9-bit source/dest field of a VGPR/AGPR span encodes a
VGPR on gfx11 (`encodeSrc512Spec`); an SGPR span names no VGPR. At least one register is counted. -/
def gfx11VgprMask (r : GRegSpan) : Nat :=
  if r.kind == .sgpr then 0 else gfx11SpanMask r.base (max r.count 1)

def gfx11ValuSrcMask : GValuSrc → Nat
  | .reg r => gfx11VgprMask r
  | .imm _ => 0

/-- Number of encoded source operands (`VOP1` 1, `VOP2`/2-source `VOP3` 2, 3-source `VOP3` 3);
mirrors `lowerCdna3InstrRdna3`, which encodes exactly these sources (with `v0`/inline `0` defaults). -/
def gfx11ValuArity : GValuOp → Nat
  | .mov | .exp | .frcp => 1
  | .add | .xor | .and_ | .shr | .shl | .fadd | .fsub | .fmul | .fmax | .mulLo => 2
  | .fma | .perm | .lshlAdd | .madU24 => 3

/-- TRANS ops on gfx11 (`TRANS = 1` in LLVM's `VOP1Instructions.td`): `v_exp_f32`, `v_rcp_f32`. -/
def gfx11ValuIsTrans : GValuOp → Bool
  | .exp | .frcp => true
  | _ => false

def gfx11ReadMask3 (n : Nat) (m0 m1 m2 : Nat) : Nat :=
  match n with
  | 1 => m0
  | 2 => m0 ||| m1
  | _ => m0 ||| m1 ||| m2

/-- Hazard view of an emitted instruction. VALU sources are taken with the same `getD` defaults the
encoder uses, so the masks are those of the encoded operands. WMMA operands always cover 8 VGPRs
from their base (wave32 bf16 `A`/`B` and f32 `C`/`D`), whatever the span's `count`. -/
def _root_.OpLean.Lang.Cdna3Instr.gfx11HzOp : Cdna3Instr → Gfx11HzOp
  | .vAlu op dst srcs =>
      .valu (gfx11ReadMask3 (gfx11ValuArity op)
          (gfx11VgprMask (srcs[0]?.getD (GRegSpan.v 0)))
          (gfx11VgprMask (srcs[1]?.getD (GRegSpan.v 0)))
          (gfx11VgprMask (srcs[2]?.getD (GRegSpan.v 0))))
        (gfx11VgprMask dst) (gfx11ValuIsTrans op)
  | .vAluOp op dst srcs =>
      .valu (gfx11ReadMask3 (gfx11ValuArity op)
          (gfx11ValuSrcMask (srcs[0]?.getD (.imm 0)))
          (gfx11ValuSrcMask (srcs[1]?.getD (.imm 0)))
          (gfx11ValuSrcMask (srcs[2]?.getD (.imm 0))))
        (gfx11VgprMask dst) (gfx11ValuIsTrans op)
  | .vWmma m vdst srcA srcB accSrc =>
      .wmma ((rdna3WmmaOpcode? m).getD 0) (gfx11SpanMask vdst.base 8)
        (gfx11SpanMask srcA.base 8 ||| gfx11SpanMask srcB.base 8) (gfx11SpanMask accSrc.base 8)
  | .vNop => .valu 0 0 false
  | .sWaitcntDepctr simm => .depctr simm
  | _ => .other

/-- Hazard view of a block's instruction sequence. -/
def gfx11BlockOps (b : Cdna3Block) : List Gfx11HzOp := b.instrs.map Cdna3Instr.gfx11HzOp

-- ===========================================================================
-- 7. CFG paths and the checker
-- ===========================================================================

/-- `Gfx11HzPath blocks b tr`: some CFG path from the entry block `0` reaches block index `b`
after executing the instructions whose hazard view is `tr` (successor lists are block indices,
as in `Cdna3Program.toSbCfg`). -/
inductive Gfx11HzPath (blocks : List Cdna3Block) : Nat → List Gfx11HzOp → Prop where
  | entry : Gfx11HzPath blocks 0 []
  | step {b s : Nat} {tr : List Gfx11HzOp} {blk : Cdna3Block} :
      Gfx11HzPath blocks b tr → blocks[b]? = some blk → s ∈ blk.succs →
      Gfx11HzPath blocks s (tr ++ gfx11BlockOps blk)

/-- **Specification.** Every instruction sequence along every CFG path from the entry, through the
end of the block it reaches, is free of the gfx11 `VALUTransUse` and `WMMA` hazards. (Every prefix
of a hazard-free trace is hazard-free, so this covers executions that stop inside a block.) -/
def CfgGfx11HazardFree (blocks : List Cdna3Block) : Prop :=
  ∀ b tr blk, Gfx11HzPath blocks b tr → blocks[b]? = some blk →
    Gfx11HazardFree (tr ++ gfx11BlockOps blk)

/-- Validate the per-block invariants `ss` (`ss[k]` for block `i + k`) against `bs`: every block is
safe from its invariant and its output state is below the invariant of every successor. The
fall-through successor `i + 1` is compared against the next list element (linear time). -/
def gfx11CheckGo (n : Nat) (allInv : List Gfx11HzState) :
    List Cdna3Block → List Gfx11HzState → Nat → Bool
  | [], [], _ => true
  | b :: bs, s :: ss, i =>
      let r := gfx11RunOps s (gfx11BlockOps b)
      r.1 && b.succs.all (fun t =>
        if t == i + 1 then (match ss with | s' :: _ => r.2.le s' | [] => true)
        else (decide (n ≤ t) || r.2.le (allInv.getD t {}))) &&
      gfx11CheckGo n allInv bs ss (i + 1)
  | _, _, _ => false

/-- Invariant certificate check: the entry state is below `inv[0]` and `gfx11CheckGo` passes. -/
def gfx11CheckInv (blocks : List Cdna3Block) (inv : List Gfx11HzState) : Bool :=
  ({} : Gfx11HzState).le (inv.headD {}) && gfx11CheckGo blocks.length inv blocks inv 0

private theorem gfx11CheckGo_length {n : Nat} {allInv : List Gfx11HzState} :
    ∀ (bs : List Cdna3Block) (ss : List Gfx11HzState) (i : Nat),
      gfx11CheckGo n allInv bs ss i = true → bs.length = ss.length
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by simp [gfx11CheckGo] at h
  | _ :: _, [], _, h => by simp [gfx11CheckGo] at h
  | b :: bs, s :: ss, i, h => by
      simp only [gfx11CheckGo, Bool.and_eq_true] at h
      simp [gfx11CheckGo_length bs ss (i + 1) h.2]

private theorem gfx11CheckGo_spec {n : Nat} {allInv : List Gfx11HzState} :
    ∀ (bs : List Cdna3Block) (ss : List Gfx11HzState) (i : Nat),
      allInv.drop i = ss → n = i + bs.length →
      gfx11CheckGo n allInv bs ss i = true →
      ∀ (k : Nat) (blk : Cdna3Block), bs[k]? = some blk → ∃ s, ss[k]? = some s ∧
        (gfx11RunOps s (gfx11BlockOps blk)).1 = true ∧
        ∀ t ∈ blk.succs, t < n → ∃ s', allInv[t]? = some s' ∧
          ((gfx11RunOps s (gfx11BlockOps blk)).2.le s') = true
  | [], _, _, _, _, _, k, blk, hk => by simp at hk
  | _ :: _, [], _, _, _, h, _, _, _ => by simp [gfx11CheckGo] at h
  | b :: bs, s :: ss, i, hdrop, hn, h, k, blk, hk => by
      have hlen := gfx11CheckGo_length (n := n) (allInv := allInv) (b :: bs) (s :: ss) i h
      simp only [gfx11CheckGo, Bool.and_eq_true, List.all_eq_true] at h
      obtain ⟨⟨hsafe, hsucc⟩, hrest⟩ := h
      have hdrop' : allInv.drop (i + 1) = ss := by
        have := congrArg (List.drop 1) hdrop
        simpa [List.drop_drop, Nat.add_comm] using this
      have hAllLen : allInv.length = n := by
        have h1 : (allInv.drop i).length = (s :: ss).length := by rw [hdrop]
        simp only [List.length_drop, List.length_cons] at h1 hlen hn
        omega
      cases k with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
          subst hk
          refine ⟨s, rfl, hsafe, ?_⟩
          intro t ht htn
          have hcheck := hsucc t ht
          have htlen : t < allInv.length := by omega
          refine ⟨allInv[t], List.getElem?_eq_getElem htlen, ?_⟩
          by_cases hti : t = i + 1
          · subst hti
            simp only [beq_self_eq_true, ↓reduceIte] at hcheck
            cases ss with
            | nil =>
                simp only [List.length_cons, List.length_nil] at hlen hn
                omega
            | cons s' ss' =>
                have : allInv[i + 1]? = some s' := by
                  have h2 := congrArg (fun l => l[0]?) hdrop'
                  simpa [List.getElem?_drop] using h2
                rw [List.getElem?_eq_getElem htlen] at this
                simp only [Option.some.injEq] at this
                rw [this]; exact hcheck
          · have hne : (t == i + 1) = false := by simpa using hti
            simp only [hne, Bool.false_eq_true, ↓reduceIte, Bool.or_eq_true,
              decide_eq_true_eq] at hcheck
            rcases hcheck with hge | hle
            · omega
            · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem htlen] at hle; exact hle
      | succ k =>
          simp only [List.getElem?_cons_succ] at hk ⊢
          exact gfx11CheckGo_spec bs ss (i + 1) hdrop' (by simp at hn; omega) hrest k blk hk

/-- **Checker soundness.** A passing invariant certificate implies that every trace along every
CFG path from the entry is free of the gfx11 `VALUTransUse` and `WMMA` hazards. -/
theorem gfx11CheckInv_sound {blocks : List Cdna3Block} {inv : List Gfx11HzState}
    (h : gfx11CheckInv blocks inv = true) : CfgGfx11HazardFree blocks := by
  simp only [gfx11CheckInv, Bool.and_eq_true] at h
  obtain ⟨hentry, hgo⟩ := h
  have spec := gfx11CheckGo_spec (n := blocks.length) (allInv := inv) blocks inv 0
    (by simp) (by simp) hgo
  have hlen := gfx11CheckGo_length (n := blocks.length) (allInv := inv) blocks inv 0 hgo
  -- path invariant
  have key : ∀ b tr, Gfx11HzPath blocks b tr →
      (gfx11RunOps {} tr).1 = true ∧
      (b < blocks.length → ∃ s, inv[b]? = some s ∧ (gfx11RunOps {} tr).2.Le s) := by
    intro b tr hp
    induction hp with
    | entry =>
        refine ⟨rfl, fun hb => ?_⟩
        have h0 : 0 < inv.length := by omega
        refine ⟨inv[0], List.getElem?_eq_getElem h0, ?_⟩
        have : inv.headD {} = inv[0] := by
          cases inv with
          | nil => simp at h0
          | cons x xs => rfl
        rw [← this]
        exact Gfx11HzState.le_iff.mp hentry
    | @step b s tr blk _ hblk hs ih =>
        obtain ⟨hsafe, hinv⟩ := ih
        have hb : b < blocks.length := (List.getElem?_eq_some_iff.mp hblk).1
        obtain ⟨sb, hsb, hle⟩ := hinv hb
        obtain ⟨sb', hsb', hrun, hsuccs⟩ := spec b blk hblk
        rw [hsb] at hsb'; cases hsb'
        have hanti := gfx11RunOps_anti hle (gfx11BlockOps blk) hrun
        refine ⟨?_, fun hslt => ?_⟩
        · rw [gfx11RunOps_append]; simp [hsafe, hanti.1]
        · obtain ⟨s', hs', hle'⟩ := hsuccs s hs hslt
          refine ⟨s', hs', ?_⟩
          rw [gfx11RunOps_append]
          exact hanti.2.trans (Gfx11HzState.le_iff.mp hle')
  intro b tr blk hp hblk
  obtain ⟨hsafe, hinv⟩ := key b tr hp
  have hb : b < blocks.length := (List.getElem?_eq_some_iff.mp hblk).1
  obtain ⟨sb, hsb, hle⟩ := hinv hb
  obtain ⟨sb', hsb', hrun, _⟩ := spec b blk hblk
  rw [hsb] at hsb'; cases hsb'
  have hanti := gfx11RunOps_anti hle (gfx11BlockOps blk) hrun
  apply gfx11RunOps_hazardFree ({} : Gfx11HzState)
  rw [gfx11RunOps_append]; simp [hsafe, hanti.1]

/-- The invariant facts a passing `gfx11CheckInv` certificate provides: the entry state is below
`inv[0]`, and every block is safe from its invariant with its output below the invariant of every
listed successor. Used for the execution-level bridge `gfx11CheckInv_exec_sound`
(`OpLean.Lang.Gfx11Emit`). -/
theorem gfx11CheckInv_spec {blocks : List Cdna3Block} {inv : List Gfx11HzState}
    (h : gfx11CheckInv blocks inv = true) :
    (0 < blocks.length → ∃ s, inv[0]? = some s ∧ ({} : Gfx11HzState).Le s) ∧
    ∀ (b : Nat) (blk : Cdna3Block), blocks[b]? = some blk → ∃ s, inv[b]? = some s ∧
      (gfx11RunOps s (gfx11BlockOps blk)).1 = true ∧
      ∀ t ∈ blk.succs, t < blocks.length → ∃ s', inv[t]? = some s' ∧
        (gfx11RunOps s (gfx11BlockOps blk)).2.Le s' := by
  simp only [gfx11CheckInv, Bool.and_eq_true] at h
  obtain ⟨hentry, hgo⟩ := h
  have spec := gfx11CheckGo_spec (n := blocks.length) (allInv := inv) blocks inv 0
    (by simp) (by simp) hgo
  have hlen := gfx11CheckGo_length (n := blocks.length) (allInv := inv) blocks inv 0 hgo
  refine ⟨fun hb => ?_, fun b blk hblk => ?_⟩
  · have h0 : 0 < inv.length := by omega
    refine ⟨inv[0], List.getElem?_eq_getElem h0, ?_⟩
    have : inv.headD {} = inv[0] := by
      cases inv with
      | nil => simp at h0
      | cons x xs => rfl
    rw [← this]
    exact Gfx11HzState.le_iff.mp hentry
  · obtain ⟨s, hs, hrun, hsucc⟩ := spec b blk hblk
    refine ⟨s, hs, hrun, fun t ht htn => ?_⟩
    obtain ⟨s', hs', hle⟩ := hsucc t ht htn
    exact ⟨s', hs', Gfx11HzState.le_iff.mp hle⟩

-- ===========================================================================
-- 8. Untrusted invariant inference and the program-level check
-- ===========================================================================

/-- Non-fall-through CFG edges `(src, dst)` (`dst ≠ src + 1`). -/
def gfx11JumpEdges (blocks : List Cdna3Block) : List (Nat × Nat) :=
  blocks.zipIdx.flatMap fun (b, i) => (b.succs.filter (· != i + 1)).map (i, ·)

/-- One forward (Gauss–Seidel) pass: block `i`'s in-state joins the out-state of block `i - 1`
(this pass) if it falls into `i`, and the previous pass's out-states of the jump edges into `i`. -/
def gfx11HzPass (J : List (Nat × Nat)) (oldOuts : List Gfx11HzState) :
    List Cdna3Block → Nat → List Nat → Gfx11HzState → List Gfx11HzState × List Gfx11HzState
  | [], _, _, _ => ([], [])
  | b :: bs, i, psuccs, pout =>
      let base : Gfx11HzState := if i == 0 then {} else if psuccs.contains i then pout else {}
      let sin := (J.filter (·.2 == i)).foldl (fun acc e => acc.join (oldOuts.getD e.1 {})) base
      let sout := (gfx11RunOps sin (gfx11BlockOps b)).2
      let r := gfx11HzPass J oldOuts bs (i + 1) b.succs sout
      (sin :: r.1, sout :: r.2)

/-- Forward passes from the out-states `outs` until they are stable (a pass returns them
unchanged) or the fuel runs out. -/
def gfx11HzIter (blocks : List Cdna3Block) (J : List (Nat × Nat)) :
    Nat → List Gfx11HzState → List Gfx11HzState
  | 0, outs => outs
  | n + 1, outs =>
      let outs' := (gfx11HzPass J outs blocks 0 [] {}).2
      if outs' == outs then outs else gfx11HzIter blocks J n outs'

/-- Fuel of the fixed-point iteration, derived from the size of the lattice: an out-state holds
seven VGPR masks (`t0 … t5`, `wd`, bits below `gfx1100.vgprs`) and the `(wk, we)` information,
which a join can only drop, so a strictly ascending chain of out-states of one block has at most
`7·vgprs + 2` steps and a strictly ascending chain of out-state vectors at most
`blocks · (7·vgprs + 2)`. Starting from the bottom vector, the passes ascend (the transfer
functions are monotone), so `gfx11HzFuel` passes reach the fixed point. The result is untrusted
in any case: `gfx11CheckInv` re-validates it, so a shorter iteration could only make the check
fail (incompleteness), never pass wrongly. -/
def gfx11HzFuel (blocks : List Cdna3Block) : Nat :=
  blocks.length * (7 * gfx1100.vgprs + 2) + 1

/-- Untrusted invariant inference: forward passes from the bottom state until the out-states are
stable (`gfx11HzIter`, at most `gfx11HzFuel` passes), then the in-states of one more pass;
`gfx11CheckInv` validates the result. -/
def gfx11HzAnalyze (blocks : List Cdna3Block) : List Gfx11HzState :=
  let J := gfx11JumpEdges blocks
  (gfx11HzPass J (gfx11HzIter blocks J (gfx11HzFuel blocks) (blocks.map fun _ => {})) blocks 0 [] {}).1

/-- **Program-level hazard property.** A gfx1100 program runs in wave32 (the hazard rules above are
the wave32 ones; wave64 adds `VALUPartialForwarding` and `VALUMaskWrite`) and is free of the gfx11
software hazards along every CFG path. Programs for other targets are unconstrained. -/
def Gfx11HazardSafe (p : Cdna3Program) : Prop :=
  p.arch = "gfx1100" → p.wavefrontSize = 32 ∧ CfgGfx11HazardFree p.blocks

/-- Decidable program-level checker (run by `decide +kernel` in the certificates). -/
def gfx11HazardCheckProgram (p : Cdna3Program) : Bool :=
  p.arch != "gfx1100" || (p.wavefrontSize == 32 && gfx11CheckInv p.blocks (gfx11HzAnalyze p.blocks))

theorem gfx11HazardCheckProgram_sound {p : Cdna3Program}
    (h : gfx11HazardCheckProgram p = true) : Gfx11HazardSafe p := by
  intro harch
  simp only [gfx11HazardCheckProgram, harch, bne_self_eq_false, Bool.false_or,
    Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1, gfx11CheckInv_sound h.2⟩

-- ===========================================================================
-- 9. Unit tests (the LLVM 18 `post-RA-hazard-rec` cases, in the abstract view)
-- ===========================================================================

def gfx11Test_tExp : Gfx11HzOp := .valu (gfx11SpanMask 2 1) (gfx11SpanMask 1 1) true    -- v_exp v1, v2
def gfx11Test_tUse : Gfx11HzOp := .valu (gfx11SpanMask 1 1) (gfx11SpanMask 3 1) false   -- v_mov v3, v1
def gfx11Test_tAlu : Gfx11HzOp := .valu (gfx11SpanMask 9 1) (gfx11SpanMask 10 1) false  -- unrelated VALU
def gfx11Test_tWait : Gfx11HzOp := .depctr 0x0fff

theorem gfx11_transuse_adjacent :
    (gfx11RunOps {} [gfx11Test_tExp, gfx11Test_tUse]).1 = false ∧ (gfx11RunOps {} [gfx11Test_tExp, gfx11Test_tWait, gfx11Test_tUse]).1 = true := by
  decide

theorem gfx11_transuse_window :
    (gfx11RunOps {} ([gfx11Test_tExp] ++ List.replicate 5 gfx11Test_tAlu ++ [gfx11Test_tUse])).1 = false ∧
    (gfx11RunOps {} ([gfx11Test_tExp] ++ List.replicate 6 gfx11Test_tAlu ++ [gfx11Test_tUse])).1 = true ∧
    (gfx11RunOps {} ([gfx11Test_tExp] ++ List.replicate 7 .other ++ [gfx11Test_tUse])).1 = false := by
  decide

def gfx11Test_wA : Gfx11HzOp := .wmma 65 (gfx11SpanMask 16 8) (gfx11SpanMask 8 8 ||| gfx11SpanMask 24 8)
  (gfx11SpanMask 16 8)
def gfx11Test_wDtoA : Gfx11HzOp := .wmma 65 (gfx11SpanMask 40 8) (gfx11SpanMask 16 8 ||| gfx11SpanMask 24 8)
  (gfx11SpanMask 40 8)

theorem gfx11_wmma_cases :
    (gfx11RunOps {} [gfx11Test_wA, gfx11Test_wDtoA]).1 = false ∧
    (gfx11RunOps {} [gfx11Test_wA, .other, .depctr 0x0fff, gfx11Test_wDtoA]).1 = false ∧
    (gfx11RunOps {} [gfx11Test_wA, .valu 0 0 false, gfx11Test_wDtoA]).1 = true ∧
    (gfx11RunOps {} [gfx11Test_wA, gfx11Test_wA]).1 = true := by
  decide

-- ===========================================================================
-- 10. Scalar-register footprint: VCC / M0 / EXEC are never written or named
-- ===========================================================================

/-- Explicit SGPR codes an instruction writes (`s_load` destinations and SALU destinations; VALU,
WMMA, VMEM and DS instructions of the modelled subset write no SGPR). -/
def _root_.OpLean.Lang.Cdna3Instr.sgprWrites : Cdna3Instr → List Nat
  | .sLoad count sdst _ _ => List.range' sdst count
  | .sMovB32 dst _ | .sMovkI32 dst _ | .sAddU32 dst _ _ | .sSubU32 dst _ _ | .sMulI32 dst _ _
  | .sAddImm1U32 dst _ | .sAddImmU32 dst _ _ | .sLshlB32 dst _ _ => [dst]
  | _ => []

/-- Explicit SGPR codes named as sources by SALU, SMEM and the `saddr` field of global memory
instructions (VALU SGPR sources are bounded by `GRegSpan512Ok`/`GValuSrcOk` the same way). -/
def _root_.OpLean.Lang.Cdna3Instr.scalarSgprReads : Cdna3Instr → List Nat
  | .sLoad _ _ sbase _ => [sbase, sbase + 1]
  | .globalLoad _ _ _ saddr _ | .globalStore _ _ _ saddr _ => [saddr, saddr + 1]
  | .sMovB32 _ src0 | .sAddImm1U32 _ src0 | .sAddImmU32 _ src0 _ | .sLshlB32 _ src0 _
  | .sCmpLgZeroU32 src0 => [src0]
  | .sAddU32 _ src0 src1 | .sSubU32 _ src0 src1 | .sMulI32 _ src0 src1 | .sCmpLtU32 src0 src1 =>
      [src0, src1]
  | _ => []

/-- **VCC/M0/EXEC are unreachable.** Every SGPR an encodable gfx1100 instruction writes is below
`s106` (`vcc_lo`), so no emitted instruction writes VCC, M0 (`s125`) or EXEC (`s126`/`s127`). -/
theorem Cdna3InstrRdna3Ok_sgprWrites_lt {pc : Nat} {tp? : Option Nat} {ins : Cdna3Instr}
    (h : Cdna3InstrRdna3Ok pc tp? ins) : ∀ r ∈ ins.sgprWrites, r < 106 := by
  intro r hr
  cases ins <;>
    simp (config := { failIfUnchanged := false }) [Cdna3Instr.sgprWrites, Cdna3InstrRdna3Ok]
      at hr h ⊢ <;> omega

/-- Every SGPR an encodable gfx1100 SALU/SMEM/global instruction reads explicitly is below `s106`. -/
theorem Cdna3InstrRdna3Ok_scalarSgprReads_lt {pc : Nat} {tp? : Option Nat} {ins : Cdna3Instr}
    (h : Cdna3InstrRdna3Ok pc tp? ins) : ∀ r ∈ ins.scalarSgprReads, r < 106 := by
  intro r hr
  cases ins <;>
    simp (config := { failIfUnchanged := false }) [Cdna3Instr.scalarSgprReads, Cdna3InstrRdna3Ok]
      at hr h ⊢ <;> omega

end OpLean.AMDGPU
