/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightCross
public import OpLean.High.MultiWaveGemm
public import OpLean.High.GemmAblationDefs
public import OpLean.High.FlashAttentionRdna3Defs

/-!
# Summarized `crossCheck` Certificates for Unhoisted GEMM & FlashAttention-2
(`OpLean.High.InflightCrossCertsU`)

Proves `crossCheck (compileKernel (lowerHKernel hk)) = true` for unhoisted cooperative matrix
kernels by mapping each compiled `Cdna3Program` once to a compact `List (List XIns)` block summary
(`sumProg`) stripping queue-neutral ALU instructions.
-/

@[expose] public section

namespace OpLean.High.CrossCertsU

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High

-- ===========================================================================
-- 1. Compact Per-Block Instruction Summary (`XIns`) & Equivalence to `crossCheck`
-- ===========================================================================

structure XIns where
  qTag : Nat
  a : Nat
  b : Nat
  isBar : Bool
  isGS : Bool
  tgt : Nat
  deriving DecidableEq, Repr

def xInsNoop : XIns := ⟨0, 0, 0, false, false, 0⟩

def toXIns (arch : String) (ins : Cdna3Instr) : XIns :=
  let (qTag, a, b) :=
    match ins with
    | .sWaitcnt vm lgkm => (1, vm, lgkm)
    | .sWaitcntVscnt n => (2, n, 0)
    | _ =>
        match hwQueue? arch ins with
        | some .vm => (3, if isPlainGlobalLoad ins then 1 else 0, 0)
        | some .lgkm => (4, if isSmemInstr ins then 1 else 0, 0)
        | some .vs => (5, 0, 0)
        | none => (0, 0, 0)
  let tgt := match ctrlTarget? ins with | none => 0 | some t => t + 1
  ⟨qTag, a, b, isBarrierInstr ins, isGlobalStore ins, tgt⟩

def sumInstrs (arch : String) (instrs : List Cdna3Instr) : List XIns :=
  (instrs.map (toXIns arch)).filter (· != xInsNoop)

def sumProg (prog : Cdna3Program) : List (List XIns) :=
  prog.blocks.map fun blk => sumInstrs prog.arch blk.instrs

def xQStepI (x : XState) (xi : XIns) : XState :=
  match xi.qTag with
  | 1 => { x with vm := x.vm.drop (x.vm.length - xi.a), lgkm := xWaitLgkm xi.b x.lgkm }
  | 2 => { x with vs := x.vs - (x.vs - xi.a) }
  | 3 => { x with vm := x.vm ++ [xi.a == 1] }
  | 4 => { x with lgkm := x.lgkm ++ [xi.a == 1] }
  | 5 => { x with vs := x.vs + 1 }
  | _ => x

def xStepI (x : XState) (xi : XIns) : XState :=
  { xQStepI x xi with dirty := if xi.isBar then !x.vm.isEmpty else x.dirty }

def xOkI (x : XState) (xi : XIns) : Bool :=
  (!xi.isBar || (x.lgkm.isEmpty && x.vs == 0 && x.vm.all id)) &&
  (!xi.isGS || !x.dirty)

def xBlockOkI (inv : List (List XState)) : XState → List XIns → Bool
  | _, [] => true
  | x, xi :: rest =>
      xOkI x xi &&
      (match xi.tgt with
       | 0 => true
       | t + 1 => (inv.getD t []).contains (xStepI x xi)) &&
      xBlockOkI inv (xStepI x xi) rest

def xFlowI : XState → List XIns → List (Nat × XState)
  | _, [] => []
  | x, xi :: rest =>
      (match xi.tgt with
       | 0 => []
       | t + 1 => [(t, xStepI x xi)]) ++ xFlowI (xStepI x xi) rest

def xIterBlockS (inv : List (List XState)) (xis : List XIns) (b : Nat) : List (List XState) :=
  (inv.getD b []).foldl (fun acc x => (xFlowI x xis).foldl xAddAt acc) inv

def xInitS (S : List (List XIns)) : List (List XState) :=
  (List.replicate S.length []).modify 0 (fun _ => [XState.init])

def xIterFS (acc : List (List XState)) (p : List XIns × Nat) : List (List XState) :=
  xIterBlockS acc p.1 p.2

def xIterS (S : List (List XIns)) (inv : List (List XState)) : List (List XState) :=
  S.zipIdx.foldl xIterFS inv

def xCheckFS (S : List (List XIns)) (inv : List (List XState)) (b : Nat) : Bool :=
  match S[b]? with
  | some xis => (inv.getD b []).all fun x => xBlockOkI inv x xis
  | none => true

def xCheckS (S : List (List XIns)) (inv : List (List XState)) : Bool :=
  (inv.getD 0 []).contains XState.init &&
  (List.range S.length).all (xCheckFS S inv)

def maskInvS (inv : List (List XState)) (m : List Bool) : List (List XState) :=
  List.zipWith (fun l b => if b then l else []) inv m

def expandRle {α : Type _} : List (Nat × α) → List α
  | [] => []
  | (n, x) :: rest => List.replicate n x ++ expandRle rest

private theorem ite_one_zero_beq_one (b : Bool) : ((if b then 1 else 0) == 1) = b := by
  cases b <;> rfl

theorem xQStepI_toXIns (arch : String) (x : XState) (ins : Cdna3Instr) :
    xQStepI x (toXIns arch ins) = xQStep arch x ins := by
  unfold toXIns xQStep
  cases ins with
  | sWaitcnt _ _ => rfl
  | sWaitcntVscnt _ => rfl
  | _ =>
      dsimp only [xQStepI]
      cases hwQueue? arch _ with
      | none => rfl
      | some q =>
          cases q <;> dsimp only [xQStepI]
          · rw [ite_one_zero_beq_one]; rfl
          · rw [ite_one_zero_beq_one]; rfl
          · rfl

theorem xStepI_toXIns (arch : String) (x : XState) (ins : Cdna3Instr) :
    xStepI x (toXIns arch ins) = xStep arch x ins := by
  unfold xStepI xStep
  rw [xQStepI_toXIns]
  rfl

theorem xOkI_toXIns (arch : String) (x : XState) (ins : Cdna3Instr) :
    xOkI x (toXIns arch ins) = xOk x ins := rfl

theorem toXIns_tgt (arch : String) (ins : Cdna3Instr) :
    (toXIns arch ins).tgt = match ctrlTarget? ins with | none => 0 | some t => t + 1 := by
  unfold toXIns
  cases ins <;> rfl

theorem xBlockOkI_filter_noop (inv : List (List XState)) :
    ∀ (xis : List XIns) (x : XState),
      xBlockOkI inv x (xis.filter (· != xInsNoop)) = xBlockOkI inv x xis
  | [], _ => rfl
  | xi :: rest, x => by
      rw [List.filter_cons]
      cases h : (xi != xInsNoop) with
      | true =>
          simp only [↓reduceIte, xBlockOkI, xBlockOkI_filter_noop inv rest]
      | false =>
          have hEq : xi = xInsNoop := by
            simpa [bne_iff_ne] using h
          subst hEq
          cases x
          show xBlockOkI inv _ (rest.filter (· != xInsNoop)) = xBlockOkI inv _ rest
          exact xBlockOkI_filter_noop inv rest _

theorem xBlockOkI_sumInstrs (arch : String) (inv : List (List XState)) :
    ∀ (instrs : List Cdna3Instr) (x : XState),
      xBlockOkI inv x (sumInstrs arch instrs) = xBlockOk arch inv x instrs
  | [], _ => rfl
  | ins :: rest, x => by
      have ih := xBlockOkI_sumInstrs arch inv rest (xStep arch x ins)
      unfold sumInstrs at ih ⊢
      rw [xBlockOkI_filter_noop]
      simp only [List.map_cons, xBlockOkI, xBlockOk, xOkI_toXIns, xStepI_toXIns, toXIns_tgt]
      rw [← xBlockOkI_filter_noop inv (rest.map (toXIns arch)) (xStep arch x ins), ih]
      cases ctrlTarget? ins <;> rfl

theorem xFlowI_filter_noop :
    ∀ (xis : List XIns) (x : XState),
      xFlowI x (xis.filter (· != xInsNoop)) = xFlowI x xis
  | [], _ => rfl
  | xi :: rest, x => by
      rw [List.filter_cons]
      cases h : (xi != xInsNoop) with
      | true =>
          simp only [↓reduceIte, xFlowI, xFlowI_filter_noop rest]
      | false =>
          have hEq : xi = xInsNoop := by
            simpa [bne_iff_ne] using h
          subst hEq
          cases x
          show xFlowI _ (rest.filter (· != xInsNoop)) = xFlowI _ rest
          exact xFlowI_filter_noop rest _

theorem xFlowI_sumInstrs (arch : String) :
    ∀ (instrs : List Cdna3Instr) (x : XState),
      xFlowI x (sumInstrs arch instrs) = xFlow arch x instrs
  | [], _ => rfl
  | ins :: rest, x => by
      have ih := xFlowI_sumInstrs arch rest (xStep arch x ins)
      unfold sumInstrs at ih ⊢
      rw [xFlowI_filter_noop]
      simp only [List.map_cons, xFlowI, xFlow, xStepI_toXIns, toXIns_tgt]
      rw [← xFlowI_filter_noop (rest.map (toXIns arch)) (xStep arch x ins), ih]
      cases ctrlTarget? ins <;> rfl

theorem xIter_eq_xIterS (prog : Cdna3Program) (inv : List (List XState)) :
    xIter prog inv = xIterS (sumProg prog) inv := by
  unfold xIter xIterS sumProg
  have hZip : ∀ (bs : List Cdna3Block) (idx : Nat) (acc : List (List XState)),
      (bs.zipIdx idx).foldl (fun a p => xIterBlock prog.arch a p.1 p.2) acc =
      ((bs.map fun blk => sumInstrs prog.arch blk.instrs).zipIdx idx).foldl xIterFS acc := by
    intro bs
    induction bs with
    | nil => intros; rfl
    | cons blk rest ih =>
        intro idx acc
        simp only [List.map_cons, List.zipIdx_cons, List.foldl_cons]
        have hBlk : xIterBlock prog.arch acc blk idx =
            xIterFS acc (sumInstrs prog.arch blk.instrs, idx) := by
          unfold xIterBlock xIterFS xIterBlockS
          dsimp only
          congr 1; funext a x
          rw [xFlowI_sumInstrs]
        rw [hBlk, ih]
  exact hZip prog.blocks 0 inv

theorem xCheck_eq_xCheckS (prog : Cdna3Program) (inv : List (List XState)) :
    xCheck prog inv = xCheckS (sumProg prog) inv := by
  unfold xCheck xCheckS sumProg
  rw [List.length_map]
  congr 1
  congr 1
  funext b
  unfold xCheckFS
  rw [List.getElem?_map]
  cases prog.blocks[b]? with
  | none => rfl
  | some blk =>
      dsimp only
      congr 1
      funext x
      exact (xBlockOkI_sumInstrs prog.arch inv blk.instrs x).symm

-- ===========================================================================
-- 2. Chunked Fixed-Point & `crossCheck_of_sum`
-- ===========================================================================

theorem modify_eq_self_ofS {α : Type _} (l : List α) (i : Nat) (f : α → α)
    (h : ∀ a, l[i]? = some a → f a = a) : l.modify i f = l := by
  apply List.ext_getElem?
  intro j
  rw [List.getElem?_modify]
  by_cases hij : i = j
  · subst hij
    cases hl : l[i]? with
    | none => rfl
    | some a => simp [h a hl]
  · cases l[j]? <;> simp [hij]

theorem xAddAt_eq_selfS {inv : List (List XState)} {p : Nat × XState}
    (h : (inv.getD p.1 []).contains p.2 = true) : xAddAt inv p = inv := by
  unfold xAddAt
  apply modify_eq_self_ofS
  intro l hl
  have : inv.getD p.1 [] = l := by simp [List.getD_eq_getElem?_getD, hl]
  rw [this] at h
  rw [h]; rfl

theorem xFlowI_closed {inv : List (List XState)} :
    ∀ (xis : List XIns) (x : XState), xBlockOkI inv x xis = true →
      ∀ p ∈ xFlowI x xis, (inv.getD p.1 []).contains p.2 = true
  | [], _, _, p, hp => by simp [xFlowI] at hp
  | xi :: rest, x, h, p, hp => by
      simp only [xBlockOkI, Bool.and_eq_true] at h
      simp only [xFlowI, List.mem_append] at hp
      rcases hp with hp | hp
      · cases ht : xi.tgt with
        | zero => rw [ht] at hp; simp at hp
        | succ t =>
            rw [ht] at hp
            simp only [List.mem_singleton] at hp
            subst hp
            have := h.1.2
            rw [ht] at this
            exact this
      · exact xFlowI_closed rest _ h.2 p hp

theorem foldl_xAddAt_eq_selfS {inv : List (List XState)} :
    ∀ (ps : List (Nat × XState)), (∀ p ∈ ps, (inv.getD p.1 []).contains p.2 = true) →
      ps.foldl xAddAt inv = inv
  | [], _ => rfl
  | p :: ps, h => by
      rw [List.foldl_cons, xAddAt_eq_selfS (h p List.mem_cons_self)]
      exact foldl_xAddAt_eq_selfS ps (fun q hq => h q (List.mem_cons_of_mem _ hq))

theorem xIterBlockS_eq_self {inv : List (List XState)} {xis : List XIns} {b : Nat}
    (h : ∀ x ∈ inv.getD b [], xBlockOkI inv x xis = true) :
    xIterBlockS inv xis b = inv := by
  unfold xIterBlockS
  have key : ∀ xs : List XState, (∀ x ∈ xs, xBlockOkI inv x xis = true) →
      xs.foldl (fun acc x => (xFlowI x xis).foldl xAddAt acc) inv = inv := by
    intro xs
    induction xs with
    | nil => intro _; rfl
    | cons x xs ih =>
        intro hx
        rw [List.foldl_cons, foldl_xAddAt_eq_selfS _ (xFlowI_closed _ _ (hx x List.mem_cons_self))]
        exact ih (fun y hy => hx y (List.mem_cons_of_mem _ hy))
  exact key _ h

theorem xIterS_eq_of_xCheckS {S : List (List XIns)} {inv : List (List XState)}
    (h : xCheckS S inv = true) : xIterS S inv = inv := by
  unfold xCheckS at h
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  unfold xIterS
  have key : ∀ L : List (List XIns × Nat), (∀ p ∈ L, S[p.2]? = some p.1) →
      L.foldl xIterFS inv = inv := by
    intro L
    induction L with
    | nil => intro _; rfl
    | cons p L ih =>
        intro hL
        have hp := hL p List.mem_cons_self
        have hb : p.2 < S.length := (List.getElem?_eq_some_iff.1 hp).1
        have hc := h.2 p.2 hb
        simp only [xCheckFS, hp, List.all_eq_true] at hc
        rw [List.foldl_cons]
        unfold xIterFS
        rw [xIterBlockS_eq_self hc]
        exact ih (fun q hq => hL q (List.mem_cons_of_mem _ hq))
  exact key _ (fun p hp => List.mem_zipIdx_iff_getElem?.1 hp)

theorem crossCheck_of_sum {prog : Cdna3Program} {S : List (List XIns)} {inv : List (List XState)}
    (hSum : sumProg prog = S)
    (h1 : xIterS S (xInitS S) = inv)
    (hne : (inv == xInitS S) = false)
    (h3 : xCheckS S inv = true) : crossCheck prog = true := by
  have hLen : prog.blocks.length = S.length := by
    rw [← hSum]; simp [sumProg]
  let initP := (List.replicate prog.blocks.length ([] : List XState)).modify 0 (fun _ => [XState.init])
  have hInitEq : initP = xInitS S := by
    simp only [initP, xInitS, hLen]
  have hIter1 : xIter prog initP = inv := by
    rw [xIter_eq_xIterS, hSum, hInitEq, h1]
  have hIter2 : xIter prog inv = inv := by
    rw [xIter_eq_xIterS, hSum, xIterS_eq_of_xCheckS h3]
  have hne' : (inv == initP) = false := by rw [hInitEq]; exact hne
  have hx : xInv prog = inv := by
    unfold xInv
    show xFix prog (prog.blocks.length + 1 + 1) initP = inv
    rw [xFix]
    simp only [hIter1, hne']
    rw [xFix]
    simp [hIter2]
  unfold crossCheck
  rw [hx, xCheck_eq_xCheckS, hSum]
  exact h3

theorem foldl_of_chunks_auxS {α β : Type _} (f : β → α → β) (c : Nat) (acc : Nat → β)
    (L : List α) : ∀ (k j : Nat),
    (∀ i < k, ((L.drop ((j + i) * c)).take c).foldl f (acc (j + i)) = acc (j + i + 1)) →
    L.length ≤ (j + k) * c → (L.drop (j * c)).foldl f (acc j) = acc (j + k)
  | 0, j, _, hl => by
      rw [List.drop_eq_nil_of_le (by simpa using hl)]
      rfl
  | k + 1, j, h, hl => by
      rw [← List.take_append_drop c (L.drop (j * c)), List.foldl_append, List.drop_drop]
      have h0 := h 0 (Nat.zero_lt_succ k)
      rw [Nat.add_zero] at h0
      rw [h0, show j * c + c = (j + 1) * c by rw [Nat.succ_mul]]
      have ih := foldl_of_chunks_auxS f c acc L k (j + 1)
        (fun i hi => by
          have := h (i + 1) (by omega)
          rw [show j + (i + 1) = j + 1 + i by omega] at this
          exact this)
        (by rw [show j + 1 + k = j + (k + 1) by omega]; exact hl)
      rw [ih, show j + 1 + k = j + (k + 1) by omega]

theorem foldl_of_chunksS {α β : Type _} (f : β → α → β) (c : Nat) (acc : Nat → β)
    (L : List α) (k : Nat)
    (h : ∀ i < k, ((L.drop (i * c)).take c).foldl f (acc i) = acc (i + 1))
    (hl : L.length ≤ k * c) : L.foldl f (acc 0) = acc k := by
  have := foldl_of_chunks_auxS f c acc L k 0
    (fun i hi => by rw [Nat.zero_add]; exact h i hi) (by rw [Nat.zero_add]; exact hl)
  simpa using this

theorem all_of_chunks_auxS {α : Type _} (F : α → Bool) (c : Nat) (L : List α) : ∀ (k j : Nat),
    (∀ i < k, ((L.drop ((j + i) * c)).take c).all F = true) →
    L.length ≤ (j + k) * c → (L.drop (j * c)).all F = true
  | 0, j, _, hl => by
      rw [List.drop_eq_nil_of_le (by simpa using hl)]
      rfl
  | k + 1, j, h, hl => by
      rw [← List.take_append_drop c (L.drop (j * c)), List.all_append, List.drop_drop]
      have h0 := h 0 (Nat.zero_lt_succ k)
      rw [Nat.add_zero] at h0
      rw [h0, show j * c + c = (j + 1) * c by rw [Nat.succ_mul], Bool.true_and]
      exact all_of_chunks_auxS F c L k (j + 1)
        (fun i hi => by
          have := h (i + 1) (by omega)
          rw [show j + (i + 1) = j + 1 + i by omega] at this
          exact this)
        (by rw [show j + 1 + k = j + (k + 1) by omega]; exact hl)

theorem all_of_chunksS {α : Type _} (F : α → Bool) (c : Nat) (L : List α) (k : Nat)
    (h : ∀ i < k, ((L.drop (i * c)).take c).all F = true) (hl : L.length ≤ k * c) :
    L.all F = true := by
  have := all_of_chunks_auxS F c L k 0
    (fun i hi => by rw [Nat.zero_add]; exact h i hi) (by rw [Nat.zero_add]; exact hl)
  simpa using this

theorem xIterS_of_chunks {S : List (List XIns)} (c k : Nat) (acc : Nat → List (List XState))
    (h0 : acc 0 = xInitS S)
    (h : ∀ i < k, ((S.zipIdx.drop (i * c)).take c).foldl xIterFS (acc i) = acc (i + 1))
    (hl : S.length ≤ k * c) : xIterS S (xInitS S) = acc k := by
  unfold xIterS
  rw [← h0]
  exact foldl_of_chunksS _ c acc _ k h (by simpa using hl)

theorem xCheckS_of_chunks {S : List (List XIns)} {inv : List (List XState)} (c k : Nat)
    (h0 : (inv.getD 0 []).contains XState.init = true)
    (h : ∀ i < k, (((List.range S.length).drop (i * c)).take c).all (xCheckFS S inv) = true)
    (hl : S.length ≤ k * c) : xCheckS S inv = true := by
  unfold xCheckS
  rw [h0, Bool.true_and]
  exact all_of_chunksS _ c _ k h (by simpa using hl)

-- ===========================================================================
-- `multiWaveWmmaGemm64Rdna3HK` (803 blocks, 6 chunks of 150)
-- ===========================================================================

set_option maxRecDepth 32768 in
def multiWaveWmmaGemm64Rdna3_sum : List (List XIns) :=
  expandRle [(1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 2⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 3⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 4⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 5⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 6⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 7⟩]),
    (1, [⟨0, 0, 0, false, false, 8⟩]),
    (1, [⟨0, 0, 0, false, false, 9⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 10⟩]),
    (1, [⟨0, 0, 0, false, false, 11⟩]),
    (1, [⟨0, 0, 0, false, false, 12⟩]),
    (1, [⟨0, 0, 0, false, false, 13⟩]),
    (1, [⟨0, 0, 0, false, false, 14⟩]),
    (1, [⟨0, 0, 0, false, false, 15⟩]),
    (1, [⟨0, 0, 0, false, false, 16⟩]),
    (1, [⟨0, 0, 0, false, false, 17⟩]),
    (1, [⟨0, 0, 0, false, false, 18⟩]),
    (1, [⟨0, 0, 0, false, false, 19⟩]),
    (1, [⟨0, 0, 0, false, false, 20⟩]),
    (1, [⟨0, 0, 0, false, false, 21⟩]),
    (1, [⟨0, 0, 0, false, false, 22⟩]),
    (1, [⟨0, 0, 0, false, false, 23⟩]),
    (1, [⟨0, 0, 0, false, false, 24⟩]),
    (1, [⟨0, 0, 0, false, false, 25⟩]),
    (1, [⟨0, 0, 0, false, false, 26⟩]),
    (1, [⟨0, 0, 0, false, false, 27⟩]),
    (1, [⟨0, 0, 0, false, false, 28⟩]),
    (1, [⟨0, 0, 0, false, false, 29⟩]),
    (1, [⟨0, 0, 0, false, false, 30⟩]),
    (1, [⟨0, 0, 0, false, false, 31⟩]),
    (1, [⟨0, 0, 0, false, false, 32⟩]),
    (1, [⟨0, 0, 0, false, false, 33⟩]),
    (1, [⟨0, 0, 0, false, false, 34⟩]),
    (1, [⟨0, 0, 0, false, false, 35⟩]),
    (1, [⟨0, 0, 0, false, false, 36⟩]),
    (1, [⟨0, 0, 0, false, false, 37⟩]),
    (1, [⟨0, 0, 0, false, false, 38⟩]),
    (1, [⟨0, 0, 0, false, false, 39⟩]),
    (1, [⟨0, 0, 0, false, false, 40⟩]),
    (1, [⟨0, 0, 0, false, false, 41⟩]),
    (1, [⟨0, 0, 0, false, false, 42⟩]),
    (1, [⟨0, 0, 0, false, false, 43⟩]),
    (1, [⟨0, 0, 0, false, false, 44⟩]),
    (1, [⟨0, 0, 0, false, false, 45⟩]),
    (1, [⟨0, 0, 0, false, false, 46⟩]),
    (1, [⟨0, 0, 0, false, false, 47⟩]),
    (1, [⟨0, 0, 0, false, false, 48⟩]),
    (1, [⟨0, 0, 0, false, false, 49⟩]),
    (1, [⟨0, 0, 0, false, false, 50⟩]),
    (1, [⟨0, 0, 0, false, false, 51⟩]),
    (1, [⟨0, 0, 0, false, false, 52⟩]),
    (1, [⟨0, 0, 0, false, false, 53⟩]),
    (1, [⟨0, 0, 0, false, false, 54⟩]),
    (1, [⟨0, 0, 0, false, false, 55⟩]),
    (1, [⟨0, 0, 0, false, false, 56⟩]),
    (1, [⟨0, 0, 0, false, false, 57⟩]),
    (1, [⟨0, 0, 0, false, false, 58⟩]),
    (1, [⟨0, 0, 0, false, false, 59⟩]),
    (1, [⟨0, 0, 0, false, false, 60⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 61⟩]),
    (1, [⟨0, 0, 0, false, false, 62⟩]),
    (1, [⟨0, 0, 0, false, false, 63⟩]),
    (1, [⟨0, 0, 0, false, false, 64⟩]),
    (1, [⟨0, 0, 0, false, false, 65⟩]),
    (1, [⟨0, 0, 0, false, false, 66⟩]),
    (1, [⟨0, 0, 0, false, false, 67⟩]),
    (1, [⟨0, 0, 0, false, false, 68⟩]),
    (1, [⟨0, 0, 0, false, false, 69⟩]),
    (1, [⟨0, 0, 0, false, false, 70⟩]),
    (1, [⟨0, 0, 0, false, false, 71⟩]),
    (1, [⟨0, 0, 0, false, false, 72⟩]),
    (1, [⟨0, 0, 0, false, false, 73⟩]),
    (1, [⟨0, 0, 0, false, false, 74⟩]),
    (1, [⟨0, 0, 0, false, false, 75⟩]),
    (1, [⟨0, 0, 0, false, false, 76⟩]),
    (1, [⟨0, 0, 0, false, false, 77⟩]),
    (1, [⟨0, 0, 0, false, false, 78⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 79⟩]),
    (1, [⟨0, 0, 0, false, false, 80⟩]),
    (1, [⟨0, 0, 0, false, false, 81⟩]),
    (1, [⟨0, 0, 0, false, false, 82⟩]),
    (1, [⟨0, 0, 0, false, false, 83⟩]),
    (1, [⟨0, 0, 0, false, false, 84⟩]),
    (1, [⟨0, 0, 0, false, false, 85⟩]),
    (1, [⟨0, 0, 0, false, false, 86⟩]),
    (1, [⟨0, 0, 0, false, false, 87⟩]),
    (1, [⟨0, 0, 0, false, false, 88⟩]),
    (1, [⟨0, 0, 0, false, false, 89⟩]),
    (1, [⟨0, 0, 0, false, false, 90⟩]),
    (1, [⟨0, 0, 0, false, false, 91⟩]),
    (1, [⟨0, 0, 0, false, false, 92⟩]),
    (1, [⟨1, 1, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 93⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 94⟩]),
    (1, [⟨0, 0, 0, false, false, 95⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 96⟩]),
    (1, [⟨0, 0, 0, false, false, 97⟩]),
    (1, [⟨0, 0, 0, false, false, 98⟩]),
    (1, [⟨0, 0, 0, false, false, 99⟩]),
    (1, [⟨0, 0, 0, false, false, 100⟩]),
    (1, [⟨0, 0, 0, false, false, 101⟩]),
    (1, [⟨0, 0, 0, false, false, 102⟩]),
    (1, [⟨0, 0, 0, false, false, 103⟩]),
    (1, [⟨0, 0, 0, false, false, 104⟩]),
    (1, [⟨0, 0, 0, false, false, 105⟩]),
    (1, [⟨0, 0, 0, false, false, 106⟩]),
    (1, [⟨0, 0, 0, false, false, 107⟩]),
    (1, [⟨0, 0, 0, false, false, 108⟩]),
    (1, [⟨1, 0, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 109⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 110⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 111⟩]),
    (1, [⟨0, 0, 0, true, false, 0⟩, ⟨0, 0, 0, false, false, 112⟩]),
    (1, [⟨0, 0, 0, false, false, 113⟩, ⟨0, 0, 0, false, false, 520⟩]),
    (1, [⟨0, 0, 0, false, false, 114⟩]),
    (1, [⟨0, 0, 0, false, false, 115⟩]),
    (1, [⟨0, 0, 0, false, false, 116⟩]),
    (1, [⟨0, 0, 0, false, false, 117⟩]),
    (1, [⟨0, 0, 0, false, false, 118⟩]),
    (1, [⟨0, 0, 0, false, false, 119⟩]),
    (1, [⟨0, 0, 0, false, false, 120⟩]),
    (1, [⟨0, 0, 0, false, false, 121⟩]),
    (1, [⟨0, 0, 0, false, false, 122⟩]),
    (1, [⟨0, 0, 0, false, false, 123⟩]),
    (1, [⟨0, 0, 0, false, false, 124⟩]),
    (1, [⟨0, 0, 0, false, false, 125⟩]),
    (1, [⟨0, 0, 0, false, false, 126⟩]),
    (1, [⟨0, 0, 0, false, false, 127⟩]),
    (1, [⟨0, 0, 0, false, false, 128⟩]),
    (1, [⟨0, 0, 0, false, false, 129⟩]),
    (1, [⟨0, 0, 0, false, false, 130⟩]),
    (1, [⟨0, 0, 0, false, false, 131⟩]),
    (1, [⟨0, 0, 0, false, false, 132⟩]),
    (1, [⟨0, 0, 0, false, false, 133⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 134⟩]),
    (1, [⟨0, 0, 0, false, false, 135⟩]),
    (1, [⟨0, 0, 0, false, false, 136⟩]),
    (1, [⟨0, 0, 0, false, false, 137⟩]),
    (1, [⟨0, 0, 0, false, false, 138⟩]),
    (1, [⟨0, 0, 0, false, false, 139⟩]),
    (1, [⟨0, 0, 0, false, false, 140⟩]),
    (1, [⟨0, 0, 0, false, false, 141⟩]),
    (1, [⟨0, 0, 0, false, false, 142⟩]),
    (1, [⟨0, 0, 0, false, false, 143⟩]),
    (1, [⟨0, 0, 0, false, false, 144⟩]),
    (1, [⟨0, 0, 0, false, false, 145⟩]),
    (1, [⟨0, 0, 0, false, false, 146⟩]),
    (1, [⟨0, 0, 0, false, false, 147⟩]),
    (1, [⟨0, 0, 0, false, false, 148⟩]),
    (1, [⟨0, 0, 0, false, false, 149⟩]),
    (1, [⟨0, 0, 0, false, false, 150⟩]),
    (1, [⟨0, 0, 0, false, false, 151⟩]),
    (1, [⟨0, 0, 0, false, false, 152⟩]),
    (1, [⟨0, 0, 0, false, false, 153⟩]),
    (1, [⟨0, 0, 0, false, false, 154⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 155⟩]),
    (1, [⟨0, 0, 0, false, false, 156⟩]),
    (1, [⟨0, 0, 0, false, false, 157⟩]),
    (1, [⟨0, 0, 0, false, false, 158⟩]),
    (1, [⟨0, 0, 0, false, false, 159⟩]),
    (1, [⟨0, 0, 0, false, false, 160⟩]),
    (1, [⟨0, 0, 0, false, false, 161⟩]),
    (1, [⟨0, 0, 0, false, false, 162⟩]),
    (1, [⟨0, 0, 0, false, false, 163⟩]),
    (1, [⟨0, 0, 0, false, false, 164⟩]),
    (1, [⟨0, 0, 0, false, false, 165⟩]),
    (1, [⟨0, 0, 0, false, false, 166⟩]),
    (1, [⟨0, 0, 0, false, false, 167⟩]),
    (1, [⟨0, 0, 0, false, false, 168⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 169⟩]),
    (1, [⟨0, 0, 0, false, false, 170⟩]),
    (1, [⟨0, 0, 0, false, false, 171⟩]),
    (1, [⟨0, 0, 0, false, false, 172⟩]),
    (1, [⟨0, 0, 0, false, false, 173⟩]),
    (1, [⟨0, 0, 0, false, false, 174⟩]),
    (1, [⟨0, 0, 0, false, false, 175⟩]),
    (1, [⟨0, 0, 0, false, false, 176⟩]),
    (1, [⟨0, 0, 0, false, false, 177⟩]),
    (1, [⟨0, 0, 0, false, false, 178⟩]),
    (1, [⟨0, 0, 0, false, false, 179⟩]),
    (1, [⟨0, 0, 0, false, false, 180⟩]),
    (1, [⟨0, 0, 0, false, false, 181⟩]),
    (1, [⟨0, 0, 0, false, false, 182⟩]),
    (1, [⟨0, 0, 0, false, false, 183⟩]),
    (1, [⟨0, 0, 0, false, false, 184⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 185⟩]),
    (1, [⟨0, 0, 0, false, false, 186⟩]),
    (1, [⟨0, 0, 0, false, false, 187⟩]),
    (1, [⟨0, 0, 0, false, false, 188⟩]),
    (1, [⟨0, 0, 0, false, false, 189⟩]),
    (1, [⟨0, 0, 0, false, false, 190⟩]),
    (1, [⟨0, 0, 0, false, false, 191⟩]),
    (1, [⟨0, 0, 0, false, false, 192⟩]),
    (1, [⟨0, 0, 0, false, false, 193⟩]),
    (1, [⟨0, 0, 0, false, false, 194⟩]),
    (1, [⟨0, 0, 0, false, false, 195⟩]),
    (1, [⟨0, 0, 0, false, false, 196⟩]),
    (1, [⟨0, 0, 0, false, false, 197⟩]),
    (1, [⟨0, 0, 0, false, false, 198⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 199⟩]),
    (1, [⟨0, 0, 0, false, false, 200⟩]),
    (1, [⟨0, 0, 0, false, false, 201⟩]),
    (1, [⟨0, 0, 0, false, false, 202⟩]),
    (1, [⟨0, 0, 0, false, false, 203⟩]),
    (1, [⟨0, 0, 0, false, false, 204⟩]),
    (1, [⟨0, 0, 0, false, false, 205⟩]),
    (1, [⟨0, 0, 0, false, false, 206⟩]),
    (1, [⟨0, 0, 0, false, false, 207⟩]),
    (1, [⟨0, 0, 0, false, false, 208⟩]),
    (1, [⟨0, 0, 0, false, false, 209⟩]),
    (1, [⟨0, 0, 0, false, false, 210⟩]),
    (1, [⟨0, 0, 0, false, false, 211⟩]),
    (1, [⟨0, 0, 0, false, false, 212⟩]),
    (1, [⟨0, 0, 0, false, false, 213⟩]),
    (1, [⟨0, 0, 0, false, false, 214⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 215⟩]),
    (1, [⟨0, 0, 0, false, false, 216⟩]),
    (1, [⟨0, 0, 0, false, false, 217⟩]),
    (1, [⟨0, 0, 0, false, false, 218⟩]),
    (1, [⟨0, 0, 0, false, false, 219⟩]),
    (1, [⟨0, 0, 0, false, false, 220⟩]),
    (1, [⟨0, 0, 0, false, false, 221⟩]),
    (1, [⟨0, 0, 0, false, false, 222⟩]),
    (1, [⟨0, 0, 0, false, false, 223⟩]),
    (1, [⟨0, 0, 0, false, false, 224⟩]),
    (1, [⟨0, 0, 0, false, false, 225⟩]),
    (1, [⟨0, 0, 0, false, false, 226⟩]),
    (1, [⟨0, 0, 0, false, false, 227⟩]),
    (1, [⟨0, 0, 0, false, false, 228⟩]),
    (1, [⟨0, 0, 0, false, false, 229⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 230⟩]),
    (1, [⟨0, 0, 0, false, false, 231⟩]),
    (1, [⟨0, 0, 0, false, false, 232⟩]),
    (1, [⟨0, 0, 0, false, false, 233⟩]),
    (1, [⟨0, 0, 0, false, false, 234⟩]),
    (1, [⟨0, 0, 0, false, false, 235⟩]),
    (1, [⟨0, 0, 0, false, false, 236⟩]),
    (1, [⟨0, 0, 0, false, false, 237⟩]),
    (1, [⟨0, 0, 0, false, false, 238⟩]),
    (1, [⟨0, 0, 0, false, false, 239⟩]),
    (1, [⟨0, 0, 0, false, false, 240⟩]),
    (1, [⟨0, 0, 0, false, false, 241⟩]),
    (1, [⟨0, 0, 0, false, false, 242⟩]),
    (1, [⟨0, 0, 0, false, false, 243⟩]),
    (1, [⟨0, 0, 0, false, false, 244⟩]),
    (1, [⟨0, 0, 0, false, false, 245⟩]),
    (1, [⟨0, 0, 0, false, false, 246⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 247⟩]),
    (1, [⟨0, 0, 0, false, false, 248⟩]),
    (1, [⟨0, 0, 0, false, false, 249⟩]),
    (1, [⟨0, 0, 0, false, false, 250⟩]),
    (1, [⟨0, 0, 0, false, false, 251⟩]),
    (1, [⟨0, 0, 0, false, false, 252⟩]),
    (1, [⟨0, 0, 0, false, false, 253⟩]),
    (1, [⟨0, 0, 0, false, false, 254⟩]),
    (1, [⟨0, 0, 0, false, false, 255⟩]),
    (1, [⟨0, 0, 0, false, false, 256⟩]),
    (1, [⟨0, 0, 0, false, false, 257⟩]),
    (1, [⟨0, 0, 0, false, false, 258⟩]),
    (1, [⟨0, 0, 0, false, false, 259⟩]),
    (1, [⟨0, 0, 0, false, false, 260⟩]),
    (1, [⟨0, 0, 0, false, false, 261⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 262⟩]),
    (1, [⟨0, 0, 0, false, false, 263⟩]),
    (1, [⟨0, 0, 0, false, false, 264⟩]),
    (1, [⟨0, 0, 0, false, false, 265⟩]),
    (1, [⟨0, 0, 0, false, false, 266⟩]),
    (1, [⟨0, 0, 0, false, false, 267⟩]),
    (1, [⟨0, 0, 0, false, false, 268⟩]),
    (1, [⟨0, 0, 0, false, false, 269⟩]),
    (1, [⟨0, 0, 0, false, false, 270⟩]),
    (1, [⟨0, 0, 0, false, false, 271⟩]),
    (1, [⟨0, 0, 0, false, false, 272⟩]),
    (1, [⟨0, 0, 0, false, false, 273⟩]),
    (1, [⟨0, 0, 0, false, false, 274⟩]),
    (1, [⟨0, 0, 0, false, false, 275⟩]),
    (1, [⟨0, 0, 0, false, false, 276⟩]),
    (1, [⟨0, 0, 0, false, false, 277⟩]),
    (1, [⟨0, 0, 0, false, false, 278⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 279⟩]),
    (1, [⟨0, 0, 0, false, false, 280⟩]),
    (1, [⟨0, 0, 0, false, false, 281⟩]),
    (1, [⟨0, 0, 0, false, false, 282⟩]),
    (1, [⟨0, 0, 0, false, false, 283⟩]),
    (1, [⟨0, 0, 0, false, false, 284⟩]),
    (1, [⟨0, 0, 0, false, false, 285⟩]),
    (1, [⟨0, 0, 0, false, false, 286⟩]),
    (1, [⟨0, 0, 0, false, false, 287⟩]),
    (1, [⟨0, 0, 0, false, false, 288⟩]),
    (1, [⟨0, 0, 0, false, false, 289⟩]),
    (1, [⟨0, 0, 0, false, false, 290⟩]),
    (1, [⟨0, 0, 0, false, false, 291⟩]),
    (1, [⟨0, 0, 0, false, false, 292⟩]),
    (1, [⟨1, 1, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 293⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 294⟩]),
    (1, [⟨0, 0, 0, false, false, 295⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 296⟩]),
    (1, [⟨0, 0, 0, false, false, 297⟩]),
    (1, [⟨0, 0, 0, false, false, 298⟩]),
    (1, [⟨0, 0, 0, false, false, 299⟩]),
    (1, [⟨0, 0, 0, false, false, 300⟩]),
    (1, [⟨0, 0, 0, false, false, 301⟩]),
    (1, [⟨0, 0, 0, false, false, 302⟩]),
    (1, [⟨0, 0, 0, false, false, 303⟩]),
    (1, [⟨0, 0, 0, false, false, 304⟩]),
    (1, [⟨0, 0, 0, false, false, 305⟩]),
    (1, [⟨0, 0, 0, false, false, 306⟩]),
    (1, [⟨0, 0, 0, false, false, 307⟩]),
    (1, [⟨0, 0, 0, false, false, 308⟩]),
    (1, [⟨1, 0, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 309⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 310⟩]),
    (1, [⟨0, 0, 0, false, false, 311⟩]),
    (1, [⟨0, 0, 0, false, false, 312⟩]),
    (1, [⟨0, 0, 0, false, false, 313⟩]),
    (1, [⟨0, 0, 0, false, false, 314⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 315⟩]),
    (1, [⟨0, 0, 0, true, false, 0⟩, ⟨0, 0, 0, false, false, 316⟩]),
    (1, [⟨0, 0, 0, false, false, 317⟩]),
    (1, [⟨0, 0, 0, false, false, 318⟩]),
    (1, [⟨0, 0, 0, false, false, 319⟩]),
    (1, [⟨0, 0, 0, false, false, 320⟩]),
    (1, [⟨0, 0, 0, false, false, 321⟩]),
    (1, [⟨0, 0, 0, false, false, 322⟩]),
    (1, [⟨0, 0, 0, false, false, 323⟩]),
    (1, [⟨0, 0, 0, false, false, 324⟩]),
    (1, [⟨0, 0, 0, false, false, 325⟩]),
    (1, [⟨0, 0, 0, false, false, 326⟩]),
    (1, [⟨0, 0, 0, false, false, 327⟩]),
    (1, [⟨0, 0, 0, false, false, 328⟩]),
    (1, [⟨0, 0, 0, false, false, 329⟩]),
    (1, [⟨0, 0, 0, false, false, 330⟩]),
    (1, [⟨0, 0, 0, false, false, 331⟩]),
    (1, [⟨0, 0, 0, false, false, 332⟩]),
    (1, [⟨0, 0, 0, false, false, 333⟩]),
    (1, [⟨0, 0, 0, false, false, 334⟩]),
    (1, [⟨0, 0, 0, false, false, 335⟩]),
    (1, [⟨0, 0, 0, false, false, 336⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 337⟩]),
    (1, [⟨0, 0, 0, false, false, 338⟩]),
    (1, [⟨0, 0, 0, false, false, 339⟩]),
    (1, [⟨0, 0, 0, false, false, 340⟩]),
    (1, [⟨0, 0, 0, false, false, 341⟩]),
    (1, [⟨0, 0, 0, false, false, 342⟩]),
    (1, [⟨0, 0, 0, false, false, 343⟩]),
    (1, [⟨0, 0, 0, false, false, 344⟩]),
    (1, [⟨0, 0, 0, false, false, 345⟩]),
    (1, [⟨0, 0, 0, false, false, 346⟩]),
    (1, [⟨0, 0, 0, false, false, 347⟩]),
    (1, [⟨0, 0, 0, false, false, 348⟩]),
    (1, [⟨0, 0, 0, false, false, 349⟩]),
    (1, [⟨0, 0, 0, false, false, 350⟩]),
    (1, [⟨0, 0, 0, false, false, 351⟩]),
    (1, [⟨0, 0, 0, false, false, 352⟩]),
    (1, [⟨0, 0, 0, false, false, 353⟩]),
    (1, [⟨0, 0, 0, false, false, 354⟩]),
    (1, [⟨0, 0, 0, false, false, 355⟩]),
    (1, [⟨0, 0, 0, false, false, 356⟩]),
    (1, [⟨0, 0, 0, false, false, 357⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 358⟩]),
    (1, [⟨0, 0, 0, false, false, 359⟩]),
    (1, [⟨0, 0, 0, false, false, 360⟩]),
    (1, [⟨0, 0, 0, false, false, 361⟩]),
    (1, [⟨0, 0, 0, false, false, 362⟩]),
    (1, [⟨0, 0, 0, false, false, 363⟩]),
    (1, [⟨0, 0, 0, false, false, 364⟩]),
    (1, [⟨0, 0, 0, false, false, 365⟩]),
    (1, [⟨0, 0, 0, false, false, 366⟩]),
    (1, [⟨0, 0, 0, false, false, 367⟩]),
    (1, [⟨0, 0, 0, false, false, 368⟩]),
    (1, [⟨0, 0, 0, false, false, 369⟩]),
    (1, [⟨0, 0, 0, false, false, 370⟩]),
    (1, [⟨0, 0, 0, false, false, 371⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 372⟩]),
    (1, [⟨0, 0, 0, false, false, 373⟩]),
    (1, [⟨0, 0, 0, false, false, 374⟩]),
    (1, [⟨0, 0, 0, false, false, 375⟩]),
    (1, [⟨0, 0, 0, false, false, 376⟩]),
    (1, [⟨0, 0, 0, false, false, 377⟩]),
    (1, [⟨0, 0, 0, false, false, 378⟩]),
    (1, [⟨0, 0, 0, false, false, 379⟩]),
    (1, [⟨0, 0, 0, false, false, 380⟩]),
    (1, [⟨0, 0, 0, false, false, 381⟩]),
    (1, [⟨0, 0, 0, false, false, 382⟩]),
    (1, [⟨0, 0, 0, false, false, 383⟩]),
    (1, [⟨0, 0, 0, false, false, 384⟩]),
    (1, [⟨0, 0, 0, false, false, 385⟩]),
    (1, [⟨0, 0, 0, false, false, 386⟩]),
    (1, [⟨0, 0, 0, false, false, 387⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 388⟩]),
    (1, [⟨0, 0, 0, false, false, 389⟩]),
    (1, [⟨0, 0, 0, false, false, 390⟩]),
    (1, [⟨0, 0, 0, false, false, 391⟩]),
    (1, [⟨0, 0, 0, false, false, 392⟩]),
    (1, [⟨0, 0, 0, false, false, 393⟩]),
    (1, [⟨0, 0, 0, false, false, 394⟩]),
    (1, [⟨0, 0, 0, false, false, 395⟩]),
    (1, [⟨0, 0, 0, false, false, 396⟩]),
    (1, [⟨0, 0, 0, false, false, 397⟩]),
    (1, [⟨0, 0, 0, false, false, 398⟩]),
    (1, [⟨0, 0, 0, false, false, 399⟩]),
    (1, [⟨0, 0, 0, false, false, 400⟩]),
    (1, [⟨0, 0, 0, false, false, 401⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 402⟩]),
    (1, [⟨0, 0, 0, false, false, 403⟩]),
    (1, [⟨0, 0, 0, false, false, 404⟩]),
    (1, [⟨0, 0, 0, false, false, 405⟩]),
    (1, [⟨0, 0, 0, false, false, 406⟩]),
    (1, [⟨0, 0, 0, false, false, 407⟩]),
    (1, [⟨0, 0, 0, false, false, 408⟩]),
    (1, [⟨0, 0, 0, false, false, 409⟩]),
    (1, [⟨0, 0, 0, false, false, 410⟩]),
    (1, [⟨0, 0, 0, false, false, 411⟩]),
    (1, [⟨0, 0, 0, false, false, 412⟩]),
    (1, [⟨0, 0, 0, false, false, 413⟩]),
    (1, [⟨0, 0, 0, false, false, 414⟩]),
    (1, [⟨0, 0, 0, false, false, 415⟩]),
    (1, [⟨0, 0, 0, false, false, 416⟩]),
    (1, [⟨0, 0, 0, false, false, 417⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 418⟩]),
    (1, [⟨0, 0, 0, false, false, 419⟩]),
    (1, [⟨0, 0, 0, false, false, 420⟩]),
    (1, [⟨0, 0, 0, false, false, 421⟩]),
    (1, [⟨0, 0, 0, false, false, 422⟩]),
    (1, [⟨0, 0, 0, false, false, 423⟩]),
    (1, [⟨0, 0, 0, false, false, 424⟩]),
    (1, [⟨0, 0, 0, false, false, 425⟩]),
    (1, [⟨0, 0, 0, false, false, 426⟩]),
    (1, [⟨0, 0, 0, false, false, 427⟩]),
    (1, [⟨0, 0, 0, false, false, 428⟩]),
    (1, [⟨0, 0, 0, false, false, 429⟩]),
    (1, [⟨0, 0, 0, false, false, 430⟩]),
    (1, [⟨0, 0, 0, false, false, 431⟩]),
    (1, [⟨0, 0, 0, false, false, 432⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 433⟩]),
    (1, [⟨0, 0, 0, false, false, 434⟩]),
    (1, [⟨0, 0, 0, false, false, 435⟩]),
    (1, [⟨0, 0, 0, false, false, 436⟩]),
    (1, [⟨0, 0, 0, false, false, 437⟩]),
    (1, [⟨0, 0, 0, false, false, 438⟩]),
    (1, [⟨0, 0, 0, false, false, 439⟩]),
    (1, [⟨0, 0, 0, false, false, 440⟩]),
    (1, [⟨0, 0, 0, false, false, 441⟩]),
    (1, [⟨0, 0, 0, false, false, 442⟩]),
    (1, [⟨0, 0, 0, false, false, 443⟩]),
    (1, [⟨0, 0, 0, false, false, 444⟩]),
    (1, [⟨0, 0, 0, false, false, 445⟩]),
    (1, [⟨0, 0, 0, false, false, 446⟩]),
    (1, [⟨0, 0, 0, false, false, 447⟩]),
    (1, [⟨0, 0, 0, false, false, 448⟩]),
    (1, [⟨0, 0, 0, false, false, 449⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 450⟩]),
    (1, [⟨0, 0, 0, false, false, 451⟩]),
    (1, [⟨0, 0, 0, false, false, 452⟩]),
    (1, [⟨0, 0, 0, false, false, 453⟩]),
    (1, [⟨0, 0, 0, false, false, 454⟩]),
    (1, [⟨0, 0, 0, false, false, 455⟩]),
    (1, [⟨0, 0, 0, false, false, 456⟩]),
    (1, [⟨0, 0, 0, false, false, 457⟩]),
    (1, [⟨0, 0, 0, false, false, 458⟩]),
    (1, [⟨0, 0, 0, false, false, 459⟩]),
    (1, [⟨0, 0, 0, false, false, 460⟩]),
    (1, [⟨0, 0, 0, false, false, 461⟩]),
    (1, [⟨0, 0, 0, false, false, 462⟩]),
    (1, [⟨0, 0, 0, false, false, 463⟩]),
    (1, [⟨0, 0, 0, false, false, 464⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 465⟩]),
    (1, [⟨0, 0, 0, false, false, 466⟩]),
    (1, [⟨0, 0, 0, false, false, 467⟩]),
    (1, [⟨0, 0, 0, false, false, 468⟩]),
    (1, [⟨0, 0, 0, false, false, 469⟩]),
    (1, [⟨0, 0, 0, false, false, 470⟩]),
    (1, [⟨0, 0, 0, false, false, 471⟩]),
    (1, [⟨0, 0, 0, false, false, 472⟩]),
    (1, [⟨0, 0, 0, false, false, 473⟩]),
    (1, [⟨0, 0, 0, false, false, 474⟩]),
    (1, [⟨0, 0, 0, false, false, 475⟩]),
    (1, [⟨0, 0, 0, false, false, 476⟩]),
    (1, [⟨0, 0, 0, false, false, 477⟩]),
    (1, [⟨0, 0, 0, false, false, 478⟩]),
    (1, [⟨0, 0, 0, false, false, 479⟩]),
    (1, [⟨0, 0, 0, false, false, 480⟩]),
    (1, [⟨0, 0, 0, false, false, 481⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 482⟩]),
    (1, [⟨0, 0, 0, false, false, 483⟩]),
    (1, [⟨0, 0, 0, false, false, 484⟩]),
    (1, [⟨0, 0, 0, false, false, 485⟩]),
    (1, [⟨0, 0, 0, false, false, 486⟩]),
    (1, [⟨0, 0, 0, false, false, 487⟩]),
    (1, [⟨0, 0, 0, false, false, 488⟩]),
    (1, [⟨0, 0, 0, false, false, 489⟩]),
    (1, [⟨0, 0, 0, false, false, 490⟩]),
    (1, [⟨0, 0, 0, false, false, 491⟩]),
    (1, [⟨0, 0, 0, false, false, 492⟩]),
    (1, [⟨0, 0, 0, false, false, 493⟩]),
    (1, [⟨0, 0, 0, false, false, 494⟩]),
    (1, [⟨0, 0, 0, false, false, 495⟩]),
    (1, [⟨1, 1, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 496⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 497⟩]),
    (1, [⟨0, 0, 0, false, false, 498⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 499⟩]),
    (1, [⟨0, 0, 0, false, false, 500⟩]),
    (1, [⟨0, 0, 0, false, false, 501⟩]),
    (1, [⟨0, 0, 0, false, false, 502⟩]),
    (1, [⟨0, 0, 0, false, false, 503⟩]),
    (1, [⟨0, 0, 0, false, false, 504⟩]),
    (1, [⟨0, 0, 0, false, false, 505⟩]),
    (1, [⟨0, 0, 0, false, false, 506⟩]),
    (1, [⟨0, 0, 0, false, false, 507⟩]),
    (1, [⟨0, 0, 0, false, false, 508⟩]),
    (1, [⟨0, 0, 0, false, false, 509⟩]),
    (1, [⟨0, 0, 0, false, false, 510⟩]),
    (1, [⟨0, 0, 0, false, false, 511⟩]),
    (1, [⟨1, 0, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 512⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 513⟩]),
    (1, [⟨0, 0, 0, false, false, 514⟩]),
    (1, [⟨0, 0, 0, false, false, 515⟩]),
    (1, [⟨0, 0, 0, false, false, 516⟩]),
    (1, [⟨0, 0, 0, false, false, 517⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 518⟩]),
    (1, [⟨0, 0, 0, true, false, 0⟩, ⟨0, 0, 0, false, false, 519⟩]),
    (1, [⟨0, 0, 0, false, false, 112⟩]),
    (1, [⟨0, 0, 0, false, false, 521⟩]),
    (1, [⟨0, 0, 0, false, false, 522⟩]),
    (1, [⟨0, 0, 0, false, false, 523⟩]),
    (1, [⟨0, 0, 0, false, false, 524⟩]),
    (1, [⟨0, 0, 0, false, false, 525⟩]),
    (1, [⟨0, 0, 0, false, false, 526⟩]),
    (1, [⟨0, 0, 0, false, false, 527⟩]),
    (1, [⟨0, 0, 0, false, false, 528⟩]),
    (1, [⟨0, 0, 0, false, false, 529⟩]),
    (1, [⟨0, 0, 0, false, false, 530⟩]),
    (1, [⟨0, 0, 0, false, false, 531⟩]),
    (1, [⟨0, 0, 0, false, false, 532⟩]),
    (1, [⟨0, 0, 0, false, false, 533⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 534⟩]),
    (1, [⟨0, 0, 0, false, false, 535⟩]),
    (1, [⟨0, 0, 0, false, false, 536⟩]),
    (1, [⟨0, 0, 0, false, false, 537⟩]),
    (1, [⟨0, 0, 0, false, false, 538⟩]),
    (1, [⟨0, 0, 0, false, false, 539⟩]),
    (1, [⟨0, 0, 0, false, false, 540⟩]),
    (1, [⟨0, 0, 0, false, false, 541⟩]),
    (1, [⟨0, 0, 0, false, false, 542⟩]),
    (1, [⟨0, 0, 0, false, false, 543⟩]),
    (1, [⟨0, 0, 0, false, false, 544⟩]),
    (1, [⟨0, 0, 0, false, false, 545⟩]),
    (1, [⟨0, 0, 0, false, false, 546⟩]),
    (1, [⟨0, 0, 0, false, false, 547⟩]),
    (1, [⟨0, 0, 0, false, false, 548⟩]),
    (1, [⟨0, 0, 0, false, false, 549⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 550⟩]),
    (1, [⟨0, 0, 0, false, false, 551⟩]),
    (1, [⟨0, 0, 0, false, false, 552⟩]),
    (1, [⟨0, 0, 0, false, false, 553⟩]),
    (1, [⟨0, 0, 0, false, false, 554⟩]),
    (1, [⟨0, 0, 0, false, false, 555⟩]),
    (1, [⟨0, 0, 0, false, false, 556⟩]),
    (1, [⟨0, 0, 0, false, false, 557⟩]),
    (1, [⟨0, 0, 0, false, false, 558⟩]),
    (1, [⟨0, 0, 0, false, false, 559⟩]),
    (1, [⟨0, 0, 0, false, false, 560⟩]),
    (1, [⟨0, 0, 0, false, false, 561⟩]),
    (1, [⟨0, 0, 0, false, false, 562⟩]),
    (1, [⟨0, 0, 0, false, false, 563⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 564⟩]),
    (1, [⟨0, 0, 0, false, false, 565⟩]),
    (1, [⟨0, 0, 0, false, false, 566⟩]),
    (1, [⟨0, 0, 0, false, false, 567⟩]),
    (1, [⟨0, 0, 0, false, false, 568⟩]),
    (1, [⟨0, 0, 0, false, false, 569⟩]),
    (1, [⟨0, 0, 0, false, false, 570⟩]),
    (1, [⟨0, 0, 0, false, false, 571⟩]),
    (1, [⟨0, 0, 0, false, false, 572⟩]),
    (1, [⟨0, 0, 0, false, false, 573⟩]),
    (1, [⟨0, 0, 0, false, false, 574⟩]),
    (1, [⟨0, 0, 0, false, false, 575⟩]),
    (1, [⟨0, 0, 0, false, false, 576⟩]),
    (1, [⟨0, 0, 0, false, false, 577⟩]),
    (1, [⟨0, 0, 0, false, false, 578⟩]),
    (1, [⟨0, 0, 0, false, false, 579⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 580⟩]),
    (1, [⟨0, 0, 0, false, false, 581⟩]),
    (1, [⟨0, 0, 0, false, false, 582⟩]),
    (1, [⟨0, 0, 0, false, false, 583⟩]),
    (1, [⟨0, 0, 0, false, false, 584⟩]),
    (1, [⟨0, 0, 0, false, false, 585⟩]),
    (1, [⟨0, 0, 0, false, false, 586⟩]),
    (1, [⟨0, 0, 0, false, false, 587⟩]),
    (1, [⟨0, 0, 0, false, false, 588⟩]),
    (1, [⟨0, 0, 0, false, false, 589⟩]),
    (1, [⟨0, 0, 0, false, false, 590⟩]),
    (1, [⟨0, 0, 0, false, false, 591⟩]),
    (1, [⟨0, 0, 0, false, false, 592⟩]),
    (1, [⟨0, 0, 0, false, false, 593⟩]),
    (1, [⟨0, 0, 0, false, false, 594⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 595⟩]),
    (1, [⟨0, 0, 0, false, false, 596⟩]),
    (1, [⟨0, 0, 0, false, false, 597⟩]),
    (1, [⟨0, 0, 0, false, false, 598⟩]),
    (1, [⟨0, 0, 0, false, false, 599⟩]),
    (1, [⟨0, 0, 0, false, false, 600⟩]),
    (1, [⟨0, 0, 0, false, false, 601⟩]),
    (1, [⟨0, 0, 0, false, false, 602⟩]),
    (1, [⟨0, 0, 0, false, false, 603⟩]),
    (1, [⟨0, 0, 0, false, false, 604⟩]),
    (1, [⟨0, 0, 0, false, false, 605⟩]),
    (1, [⟨0, 0, 0, false, false, 606⟩]),
    (1, [⟨0, 0, 0, false, false, 607⟩]),
    (1, [⟨0, 0, 0, false, false, 608⟩]),
    (1, [⟨0, 0, 0, false, false, 609⟩]),
    (1, [⟨0, 0, 0, false, false, 610⟩]),
    (1, [⟨0, 0, 0, false, false, 611⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 612⟩]),
    (1, [⟨0, 0, 0, false, false, 613⟩]),
    (1, [⟨0, 0, 0, false, false, 614⟩]),
    (1, [⟨0, 0, 0, false, false, 615⟩]),
    (1, [⟨0, 0, 0, false, false, 616⟩]),
    (1, [⟨0, 0, 0, false, false, 617⟩]),
    (1, [⟨0, 0, 0, false, false, 618⟩]),
    (1, [⟨0, 0, 0, false, false, 619⟩]),
    (1, [⟨0, 0, 0, false, false, 620⟩]),
    (1, [⟨0, 0, 0, false, false, 621⟩]),
    (1, [⟨0, 0, 0, false, false, 622⟩]),
    (1, [⟨0, 0, 0, false, false, 623⟩]),
    (1, [⟨0, 0, 0, false, false, 624⟩]),
    (1, [⟨0, 0, 0, false, false, 625⟩]),
    (1, [⟨0, 0, 0, false, false, 626⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 627⟩]),
    (1, [⟨0, 0, 0, false, false, 628⟩]),
    (1, [⟨0, 0, 0, false, false, 629⟩]),
    (1, [⟨0, 0, 0, false, false, 630⟩]),
    (1, [⟨0, 0, 0, false, false, 631⟩]),
    (1, [⟨0, 0, 0, false, false, 632⟩]),
    (1, [⟨0, 0, 0, false, false, 633⟩]),
    (1, [⟨0, 0, 0, false, false, 634⟩]),
    (1, [⟨0, 0, 0, false, false, 635⟩]),
    (1, [⟨0, 0, 0, false, false, 636⟩]),
    (1, [⟨0, 0, 0, false, false, 637⟩]),
    (1, [⟨0, 0, 0, false, false, 638⟩]),
    (1, [⟨0, 0, 0, false, false, 639⟩]),
    (1, [⟨0, 0, 0, false, false, 640⟩]),
    (1, [⟨0, 0, 0, false, false, 641⟩]),
    (1, [⟨0, 0, 0, false, false, 642⟩]),
    (1, [⟨0, 0, 0, false, false, 643⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 644⟩]),
    (1, [⟨1, 65535, 4, false, false, 0⟩, ⟨0, 0, 0, false, false, 645⟩]),
    (1, [⟨0, 0, 0, false, false, 646⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 647⟩]),
    (1, [⟨0, 0, 0, false, false, 648⟩]),
    (1, [⟨0, 0, 0, false, false, 649⟩]),
    (1, [⟨0, 0, 0, false, false, 650⟩]),
    (1, [⟨0, 0, 0, false, false, 651⟩]),
    (1, [⟨0, 0, 0, false, false, 652⟩]),
    (1, [⟨0, 0, 0, false, false, 653⟩]),
    (1, [⟨0, 0, 0, false, false, 654⟩]),
    (1, [⟨0, 0, 0, false, false, 655⟩]),
    (1, [⟨0, 0, 0, false, false, 656⟩]),
    (1, [⟨0, 0, 0, false, false, 657⟩]),
    (1, [⟨0, 0, 0, false, false, 658⟩]),
    (1, [⟨0, 0, 0, false, false, 659⟩]),
    (1, [⟨0, 0, 0, false, false, 660⟩]),
    (1, [⟨0, 0, 0, false, false, 661⟩]),
    (1, [⟨0, 0, 0, false, false, 662⟩]),
    (1, [⟨0, 0, 0, false, false, 663⟩]),
    (1, [⟨0, 0, 0, false, false, 664⟩]),
    (1, [⟨0, 0, 0, false, false, 665⟩]),
    (1, [⟨0, 0, 0, false, false, 666⟩]),
    (1, [⟨0, 0, 0, false, false, 667⟩]),
    (1, [⟨0, 0, 0, false, false, 668⟩]),
    (1, [⟨0, 0, 0, false, false, 669⟩]),
    (1, [⟨0, 0, 0, false, false, 670⟩]),
    (1, [⟨0, 0, 0, false, false, 671⟩]),
    (1, [⟨0, 0, 0, false, false, 672⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 673⟩]),
    (1, [⟨0, 0, 0, false, false, 674⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 675⟩]),
    (1, [⟨0, 0, 0, false, false, 676⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 677⟩]),
    (1, [⟨0, 0, 0, false, false, 678⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 679⟩]),
    (1, [⟨0, 0, 0, false, false, 680⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 681⟩]),
    (1, [⟨0, 0, 0, false, false, 682⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 683⟩]),
    (1, [⟨0, 0, 0, false, false, 684⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 685⟩]),
    (1, [⟨0, 0, 0, false, false, 686⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 687⟩]),
    (1, [⟨0, 0, 0, false, false, 688⟩]),
    (1, [⟨0, 0, 0, false, false, 689⟩]),
    (1, [⟨0, 0, 0, false, false, 690⟩]),
    (1, [⟨0, 0, 0, false, false, 691⟩]),
    (1, [⟨0, 0, 0, false, false, 692⟩]),
    (1, [⟨0, 0, 0, false, false, 693⟩]),
    (1, [⟨0, 0, 0, false, false, 694⟩]),
    (1, [⟨0, 0, 0, false, false, 695⟩]),
    (1, [⟨0, 0, 0, false, false, 696⟩]),
    (1, [⟨0, 0, 0, false, false, 697⟩]),
    (1, [⟨0, 0, 0, false, false, 698⟩]),
    (1, [⟨0, 0, 0, false, false, 699⟩]),
    (1, [⟨0, 0, 0, false, false, 700⟩]),
    (1, [⟨0, 0, 0, false, false, 701⟩]),
    (1, [⟨0, 0, 0, false, false, 702⟩]),
    (1, [⟨0, 0, 0, false, false, 703⟩]),
    (1, [⟨0, 0, 0, false, false, 704⟩]),
    (1, [⟨0, 0, 0, false, false, 705⟩]),
    (1, [⟨0, 0, 0, false, false, 706⟩]),
    (1, [⟨0, 0, 0, false, false, 707⟩]),
    (1, [⟨0, 0, 0, false, false, 708⟩]),
    (1, [⟨0, 0, 0, false, false, 709⟩]),
    (1, [⟨0, 0, 0, false, false, 710⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 711⟩]),
    (1, [⟨0, 0, 0, false, false, 712⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 713⟩]),
    (1, [⟨0, 0, 0, false, false, 714⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 715⟩]),
    (1, [⟨0, 0, 0, false, false, 716⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 717⟩]),
    (1, [⟨0, 0, 0, false, false, 718⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 719⟩]),
    (1, [⟨0, 0, 0, false, false, 720⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 721⟩]),
    (1, [⟨0, 0, 0, false, false, 722⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 723⟩]),
    (1, [⟨0, 0, 0, false, false, 724⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 725⟩]),
    (1, [⟨0, 0, 0, false, false, 726⟩]),
    (1, [⟨0, 0, 0, false, false, 727⟩]),
    (1, [⟨0, 0, 0, false, false, 728⟩]),
    (1, [⟨0, 0, 0, false, false, 729⟩]),
    (1, [⟨0, 0, 0, false, false, 730⟩]),
    (1, [⟨0, 0, 0, false, false, 731⟩]),
    (1, [⟨0, 0, 0, false, false, 732⟩]),
    (1, [⟨0, 0, 0, false, false, 733⟩]),
    (1, [⟨0, 0, 0, false, false, 734⟩]),
    (1, [⟨0, 0, 0, false, false, 735⟩]),
    (1, [⟨0, 0, 0, false, false, 736⟩]),
    (1, [⟨0, 0, 0, false, false, 737⟩]),
    (1, [⟨0, 0, 0, false, false, 738⟩]),
    (1, [⟨0, 0, 0, false, false, 739⟩]),
    (1, [⟨0, 0, 0, false, false, 740⟩]),
    (1, [⟨0, 0, 0, false, false, 741⟩]),
    (1, [⟨0, 0, 0, false, false, 742⟩]),
    (1, [⟨0, 0, 0, false, false, 743⟩]),
    (1, [⟨0, 0, 0, false, false, 744⟩]),
    (1, [⟨0, 0, 0, false, false, 745⟩]),
    (1, [⟨0, 0, 0, false, false, 746⟩]),
    (1, [⟨0, 0, 0, false, false, 747⟩]),
    (1, [⟨0, 0, 0, false, false, 748⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 749⟩]),
    (1, [⟨0, 0, 0, false, false, 750⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 751⟩]),
    (1, [⟨0, 0, 0, false, false, 752⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 753⟩]),
    (1, [⟨0, 0, 0, false, false, 754⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 755⟩]),
    (1, [⟨0, 0, 0, false, false, 756⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 757⟩]),
    (1, [⟨0, 0, 0, false, false, 758⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 759⟩]),
    (1, [⟨0, 0, 0, false, false, 760⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 761⟩]),
    (1, [⟨0, 0, 0, false, false, 762⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 763⟩]),
    (1, [⟨0, 0, 0, false, false, 764⟩]),
    (1, [⟨0, 0, 0, false, false, 765⟩]),
    (1, [⟨0, 0, 0, false, false, 766⟩]),
    (1, [⟨0, 0, 0, false, false, 767⟩]),
    (1, [⟨0, 0, 0, false, false, 768⟩]),
    (1, [⟨0, 0, 0, false, false, 769⟩]),
    (1, [⟨0, 0, 0, false, false, 770⟩]),
    (1, [⟨0, 0, 0, false, false, 771⟩]),
    (1, [⟨0, 0, 0, false, false, 772⟩]),
    (1, [⟨0, 0, 0, false, false, 773⟩]),
    (1, [⟨0, 0, 0, false, false, 774⟩]),
    (1, [⟨0, 0, 0, false, false, 775⟩]),
    (1, [⟨0, 0, 0, false, false, 776⟩]),
    (1, [⟨0, 0, 0, false, false, 777⟩]),
    (1, [⟨0, 0, 0, false, false, 778⟩]),
    (1, [⟨0, 0, 0, false, false, 779⟩]),
    (1, [⟨0, 0, 0, false, false, 780⟩]),
    (1, [⟨0, 0, 0, false, false, 781⟩]),
    (1, [⟨0, 0, 0, false, false, 782⟩]),
    (1, [⟨0, 0, 0, false, false, 783⟩]),
    (1, [⟨0, 0, 0, false, false, 784⟩]),
    (1, [⟨0, 0, 0, false, false, 785⟩]),
    (1, [⟨0, 0, 0, false, false, 786⟩]),
    (1, [⟨0, 0, 0, false, false, 787⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 788⟩]),
    (1, [⟨0, 0, 0, false, false, 789⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 790⟩]),
    (1, [⟨0, 0, 0, false, false, 791⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 792⟩]),
    (1, [⟨0, 0, 0, false, false, 793⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 794⟩]),
    (1, [⟨0, 0, 0, false, false, 795⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 796⟩]),
    (1, [⟨0, 0, 0, false, false, 797⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 798⟩]),
    (1, [⟨0, 0, 0, false, false, 799⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 800⟩]),
    (1, [⟨0, 0, 0, false, false, 801⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 802⟩]),
    (1, [⟨2, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 803⟩]),
    (1, [])]

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_sum_eq : sumProg (compileKernel (lowerHKernel multiWaveWmmaGemm64Rdna3HK)) = multiWaveWmmaGemm64Rdna3_sum := by decide +kernel

set_option maxRecDepth 32768 in
def multiWaveWmmaGemm64Rdna3_xinv : List (List XState) :=
  expandRle [(1, [⟨[], [], 0, false⟩]),
    (1, [⟨[], [true], 0, false⟩]),
    (1, [⟨[], [true, true], 0, false⟩]),
    (1, [⟨[], [true, true, true], 0, false⟩]),
    (1, [⟨[], [true, true, true, true], 0, false⟩]),
    (1, [⟨[], [true, true, true, true, true], 0, false⟩]),
    (3, [⟨[], [true, true, true, true, true, true], 0, false⟩]),
    (51, [⟨[], [], 0, false⟩]),
    (18, [⟨[true], [], 0, false⟩]),
    (14, [⟨[true, true], [], 0, false⟩]),
    (1, [⟨[true], [], 0, false⟩]),
    (2, [⟨[true], [false], 0, false⟩]),
    (13, [⟨[true], [], 0, false⟩]),
    (1, [⟨[], [], 0, false⟩]),
    (1, [⟨[], [false], 0, false⟩]),
    (23, [⟨[], [], 0, false⟩]),
    (21, [⟨[true], [], 0, false⟩]),
    (14, [⟨[true, true], [], 0, false⟩]),
    (16, [⟨[true, true], [false], 0, false⟩]),
    (14, [⟨[true, true], [false, false], 0, false⟩]),
    (16, [⟨[true, true], [false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false, false, false], 0, false⟩]),
    (14, [⟨[true, true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (1, [⟨[true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (2, [⟨[true], [false, false, false, false, false, false, false, false, false], 0, false⟩]),
    (13, [⟨[true], [], 0, false⟩]),
    (1, [⟨[], [], 0, false⟩]),
    (5, [⟨[], [false], 0, false⟩]),
    (22, [⟨[], [], 0, false⟩]),
    (21, [⟨[true], [], 0, false⟩]),
    (14, [⟨[true, true], [], 0, false⟩]),
    (16, [⟨[true, true], [false], 0, false⟩]),
    (14, [⟨[true, true], [false, false], 0, false⟩]),
    (16, [⟨[true, true], [false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false, false, false], 0, false⟩]),
    (14, [⟨[true, true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (1, [⟨[true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (2, [⟨[true], [false, false, false, false, false, false, false, false, false], 0, false⟩]),
    (13, [⟨[true], [], 0, false⟩]),
    (1, [⟨[], [], 0, false⟩]),
    (5, [⟨[], [false], 0, false⟩]),
    (16, [⟨[], [], 0, false⟩]),
    (16, [⟨[], [false], 0, false⟩]),
    (14, [⟨[], [false, false], 0, false⟩]),
    (16, [⟨[], [false, false, false], 0, false⟩]),
    (15, [⟨[], [false, false, false, false], 0, false⟩]),
    (17, [⟨[], [false, false, false, false, false], 0, false⟩]),
    (15, [⟨[], [false, false, false, false, false, false], 0, false⟩]),
    (17, [⟨[], [false, false, false, false, false, false, false], 0, false⟩]),
    (1, [⟨[], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (2, [⟨[], [false, false, false, false], 0, false⟩]),
    (26, [⟨[], [], 0, false⟩]),
    (2, [⟨[], [], 1, false⟩]),
    (2, [⟨[], [], 2, false⟩]),
    (2, [⟨[], [], 3, false⟩]),
    (2, [⟨[], [], 4, false⟩]),
    (2, [⟨[], [], 5, false⟩]),
    (2, [⟨[], [], 6, false⟩]),
    (2, [⟨[], [], 7, false⟩]),
    (24, [⟨[], [], 8, false⟩]),
    (2, [⟨[], [], 9, false⟩]),
    (2, [⟨[], [], 10, false⟩]),
    (2, [⟨[], [], 11, false⟩]),
    (2, [⟨[], [], 12, false⟩]),
    (2, [⟨[], [], 13, false⟩]),
    (2, [⟨[], [], 14, false⟩]),
    (2, [⟨[], [], 15, false⟩]),
    (24, [⟨[], [], 16, false⟩]),
    (2, [⟨[], [], 17, false⟩]),
    (2, [⟨[], [], 18, false⟩]),
    (2, [⟨[], [], 19, false⟩]),
    (2, [⟨[], [], 20, false⟩]),
    (2, [⟨[], [], 21, false⟩]),
    (2, [⟨[], [], 22, false⟩]),
    (2, [⟨[], [], 23, false⟩]),
    (25, [⟨[], [], 24, false⟩]),
    (2, [⟨[], [], 25, false⟩]),
    (2, [⟨[], [], 26, false⟩]),
    (2, [⟨[], [], 27, false⟩]),
    (2, [⟨[], [], 28, false⟩]),
    (2, [⟨[], [], 29, false⟩]),
    (2, [⟨[], [], 30, false⟩]),
    (2, [⟨[], [], 31, false⟩]),
    (1, [⟨[], [], 32, false⟩]),
    (1, [⟨[], [], 0, false⟩])]

set_option maxRecDepth 32768 in
def multiWaveWmmaGemm64Rdna3_masks : List (List Bool) :=
  [expandRle [(151, true),
    (368, false),
    (1, true),
    (283, false)],
   expandRle [(301, true),
    (218, false),
    (1, true),
    (283, false)],
   expandRle [(451, true),
    (68, false),
    (1, true),
    (283, false)],
   expandRle [(601, true),
    (202, false)],
   expandRle [(751, true),
    (52, false)]]

def multiWaveWmmaGemm64Rdna3_acc (i : Nat) : List (List XState) :=
  if i = 0 then xInitS multiWaveWmmaGemm64Rdna3_sum else if i = 6 then multiWaveWmmaGemm64Rdna3_xinv
  else maskInvS multiWaveWmmaGemm64Rdna3_xinv (multiWaveWmmaGemm64Rdna3_masks.getD (i - 1) [])

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_pass_0 : ((multiWaveWmmaGemm64Rdna3_sum.zipIdx.drop (0 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm64Rdna3_acc 0) = multiWaveWmmaGemm64Rdna3_acc (0 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_pass_1 : ((multiWaveWmmaGemm64Rdna3_sum.zipIdx.drop (1 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm64Rdna3_acc 1) = multiWaveWmmaGemm64Rdna3_acc (1 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_pass_2 : ((multiWaveWmmaGemm64Rdna3_sum.zipIdx.drop (2 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm64Rdna3_acc 2) = multiWaveWmmaGemm64Rdna3_acc (2 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_pass_3 : ((multiWaveWmmaGemm64Rdna3_sum.zipIdx.drop (3 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm64Rdna3_acc 3) = multiWaveWmmaGemm64Rdna3_acc (3 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_pass_4 : ((multiWaveWmmaGemm64Rdna3_sum.zipIdx.drop (4 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm64Rdna3_acc 4) = multiWaveWmmaGemm64Rdna3_acc (4 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_pass_5 : ((multiWaveWmmaGemm64Rdna3_sum.zipIdx.drop (5 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm64Rdna3_acc 5) = multiWaveWmmaGemm64Rdna3_acc (5 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_xIter : xIterS multiWaveWmmaGemm64Rdna3_sum (xInitS multiWaveWmmaGemm64Rdna3_sum) = multiWaveWmmaGemm64Rdna3_xinv := by
  rw [xIterS_of_chunks (S := multiWaveWmmaGemm64Rdna3_sum) 150 6 multiWaveWmmaGemm64Rdna3_acc rfl
    (fun i hi => match i, hi with
      | 0, _ => multiWaveWmmaGemm64Rdna3_pass_0
      | 1, _ => multiWaveWmmaGemm64Rdna3_pass_1
      | 2, _ => multiWaveWmmaGemm64Rdna3_pass_2
      | 3, _ => multiWaveWmmaGemm64Rdna3_pass_3
      | 4, _ => multiWaveWmmaGemm64Rdna3_pass_4
      | 5, _ => multiWaveWmmaGemm64Rdna3_pass_5
      | _ + 6, h => absurd h (by omega))
    (by decide +kernel)]
  rfl

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_check_0 : (((List.range multiWaveWmmaGemm64Rdna3_sum.length).drop (0 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm64Rdna3_sum multiWaveWmmaGemm64Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_check_1 : (((List.range multiWaveWmmaGemm64Rdna3_sum.length).drop (1 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm64Rdna3_sum multiWaveWmmaGemm64Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_check_2 : (((List.range multiWaveWmmaGemm64Rdna3_sum.length).drop (2 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm64Rdna3_sum multiWaveWmmaGemm64Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_check_3 : (((List.range multiWaveWmmaGemm64Rdna3_sum.length).drop (3 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm64Rdna3_sum multiWaveWmmaGemm64Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_check_4 : (((List.range multiWaveWmmaGemm64Rdna3_sum.length).drop (4 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm64Rdna3_sum multiWaveWmmaGemm64Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_check_5 : (((List.range multiWaveWmmaGemm64Rdna3_sum.length).drop (5 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm64Rdna3_sum multiWaveWmmaGemm64Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_xCheck : xCheckS multiWaveWmmaGemm64Rdna3_sum multiWaveWmmaGemm64Rdna3_xinv = true :=
  xCheckS_of_chunks 150 6 (by decide +kernel)
    (fun i hi => match i, hi with
      | 0, _ => multiWaveWmmaGemm64Rdna3_check_0
      | 1, _ => multiWaveWmmaGemm64Rdna3_check_1
      | 2, _ => multiWaveWmmaGemm64Rdna3_check_2
      | 3, _ => multiWaveWmmaGemm64Rdna3_check_3
      | 4, _ => multiWaveWmmaGemm64Rdna3_check_4
      | 5, _ => multiWaveWmmaGemm64Rdna3_check_5
      | _ + 6, h => absurd h (by omega))
    (by decide +kernel)

set_option maxRecDepth 32768 in
/-- `crossCheck` for the compiled `multiWaveWmmaGemm64Rdna3HK`, from the summarized chunked pass and check. -/
theorem multiWaveWmmaGemm64Rdna3_crossCheck : crossCheck (compileKernel (lowerHKernel multiWaveWmmaGemm64Rdna3HK)) = true :=
  crossCheck_of_sum multiWaveWmmaGemm64Rdna3_sum_eq multiWaveWmmaGemm64Rdna3_xIter (by decide +kernel) multiWaveWmmaGemm64Rdna3_xCheck

-- ===========================================================================
-- `multiWaveWmmaGemm128Rdna3HK` (1199 blocks, 8 chunks of 150)
-- ===========================================================================

set_option maxRecDepth 32768 in
def multiWaveWmmaGemm128Rdna3_sum : List (List XIns) :=
  expandRle [(1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 2⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 3⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 4⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 5⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 6⟩]),
    (1, [⟨4, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 7⟩]),
    (1, [⟨0, 0, 0, false, false, 8⟩]),
    (1, [⟨0, 0, 0, false, false, 9⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 10⟩]),
    (1, [⟨0, 0, 0, false, false, 11⟩]),
    (1, [⟨0, 0, 0, false, false, 12⟩]),
    (1, [⟨0, 0, 0, false, false, 13⟩]),
    (1, [⟨0, 0, 0, false, false, 14⟩]),
    (1, [⟨0, 0, 0, false, false, 15⟩]),
    (1, [⟨0, 0, 0, false, false, 16⟩]),
    (1, [⟨0, 0, 0, false, false, 17⟩]),
    (1, [⟨0, 0, 0, false, false, 18⟩]),
    (1, [⟨0, 0, 0, false, false, 19⟩]),
    (1, [⟨0, 0, 0, false, false, 20⟩]),
    (1, [⟨0, 0, 0, false, false, 21⟩]),
    (1, [⟨0, 0, 0, false, false, 22⟩]),
    (1, [⟨0, 0, 0, false, false, 23⟩]),
    (1, [⟨0, 0, 0, false, false, 24⟩]),
    (1, [⟨0, 0, 0, false, false, 25⟩]),
    (1, [⟨0, 0, 0, false, false, 26⟩]),
    (1, [⟨0, 0, 0, false, false, 27⟩]),
    (1, [⟨0, 0, 0, false, false, 28⟩]),
    (1, [⟨0, 0, 0, false, false, 29⟩]),
    (1, [⟨0, 0, 0, false, false, 30⟩]),
    (1, [⟨0, 0, 0, false, false, 31⟩]),
    (1, [⟨0, 0, 0, false, false, 32⟩]),
    (1, [⟨0, 0, 0, false, false, 33⟩]),
    (1, [⟨0, 0, 0, false, false, 34⟩]),
    (1, [⟨0, 0, 0, false, false, 35⟩]),
    (1, [⟨0, 0, 0, false, false, 36⟩]),
    (1, [⟨0, 0, 0, false, false, 37⟩]),
    (1, [⟨0, 0, 0, false, false, 38⟩]),
    (1, [⟨0, 0, 0, false, false, 39⟩]),
    (1, [⟨0, 0, 0, false, false, 40⟩]),
    (1, [⟨0, 0, 0, false, false, 41⟩]),
    (1, [⟨0, 0, 0, false, false, 42⟩]),
    (1, [⟨0, 0, 0, false, false, 43⟩]),
    (1, [⟨0, 0, 0, false, false, 44⟩]),
    (1, [⟨0, 0, 0, false, false, 45⟩]),
    (1, [⟨0, 0, 0, false, false, 46⟩]),
    (1, [⟨0, 0, 0, false, false, 47⟩]),
    (1, [⟨0, 0, 0, false, false, 48⟩]),
    (1, [⟨0, 0, 0, false, false, 49⟩]),
    (1, [⟨0, 0, 0, false, false, 50⟩]),
    (1, [⟨0, 0, 0, false, false, 51⟩]),
    (1, [⟨0, 0, 0, false, false, 52⟩]),
    (1, [⟨0, 0, 0, false, false, 53⟩]),
    (1, [⟨0, 0, 0, false, false, 54⟩]),
    (1, [⟨0, 0, 0, false, false, 55⟩]),
    (1, [⟨0, 0, 0, false, false, 56⟩]),
    (1, [⟨0, 0, 0, false, false, 57⟩]),
    (1, [⟨0, 0, 0, false, false, 58⟩]),
    (1, [⟨0, 0, 0, false, false, 59⟩]),
    (1, [⟨0, 0, 0, false, false, 60⟩]),
    (1, [⟨0, 0, 0, false, false, 61⟩]),
    (1, [⟨0, 0, 0, false, false, 62⟩]),
    (1, [⟨0, 0, 0, false, false, 63⟩]),
    (1, [⟨0, 0, 0, false, false, 64⟩]),
    (1, [⟨0, 0, 0, false, false, 65⟩]),
    (1, [⟨0, 0, 0, false, false, 66⟩]),
    (1, [⟨0, 0, 0, false, false, 67⟩]),
    (1, [⟨0, 0, 0, false, false, 68⟩]),
    (1, [⟨0, 0, 0, false, false, 69⟩]),
    (1, [⟨0, 0, 0, false, false, 70⟩]),
    (1, [⟨0, 0, 0, false, false, 71⟩]),
    (1, [⟨0, 0, 0, false, false, 72⟩]),
    (1, [⟨0, 0, 0, false, false, 73⟩]),
    (1, [⟨0, 0, 0, false, false, 74⟩]),
    (1, [⟨0, 0, 0, false, false, 75⟩]),
    (1, [⟨0, 0, 0, false, false, 76⟩]),
    (1, [⟨0, 0, 0, false, false, 77⟩]),
    (1, [⟨0, 0, 0, false, false, 78⟩]),
    (1, [⟨0, 0, 0, false, false, 79⟩]),
    (1, [⟨0, 0, 0, false, false, 80⟩]),
    (1, [⟨0, 0, 0, false, false, 81⟩]),
    (1, [⟨0, 0, 0, false, false, 82⟩]),
    (1, [⟨0, 0, 0, false, false, 83⟩]),
    (1, [⟨0, 0, 0, false, false, 84⟩]),
    (1, [⟨0, 0, 0, false, false, 85⟩]),
    (1, [⟨0, 0, 0, false, false, 86⟩]),
    (1, [⟨0, 0, 0, false, false, 87⟩]),
    (1, [⟨0, 0, 0, false, false, 88⟩]),
    (1, [⟨0, 0, 0, false, false, 89⟩]),
    (1, [⟨0, 0, 0, false, false, 90⟩]),
    (1, [⟨0, 0, 0, false, false, 91⟩]),
    (1, [⟨0, 0, 0, false, false, 92⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 93⟩]),
    (1, [⟨0, 0, 0, false, false, 94⟩]),
    (1, [⟨0, 0, 0, false, false, 95⟩]),
    (1, [⟨0, 0, 0, false, false, 96⟩]),
    (1, [⟨0, 0, 0, false, false, 97⟩]),
    (1, [⟨0, 0, 0, false, false, 98⟩]),
    (1, [⟨0, 0, 0, false, false, 99⟩]),
    (1, [⟨0, 0, 0, false, false, 100⟩]),
    (1, [⟨0, 0, 0, false, false, 101⟩]),
    (1, [⟨0, 0, 0, false, false, 102⟩]),
    (1, [⟨0, 0, 0, false, false, 103⟩]),
    (1, [⟨0, 0, 0, false, false, 104⟩]),
    (1, [⟨0, 0, 0, false, false, 105⟩]),
    (1, [⟨0, 0, 0, false, false, 106⟩]),
    (1, [⟨0, 0, 0, false, false, 107⟩]),
    (1, [⟨0, 0, 0, false, false, 108⟩]),
    (1, [⟨0, 0, 0, false, false, 109⟩]),
    (1, [⟨0, 0, 0, false, false, 110⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 111⟩]),
    (1, [⟨0, 0, 0, false, false, 112⟩]),
    (1, [⟨0, 0, 0, false, false, 113⟩]),
    (1, [⟨0, 0, 0, false, false, 114⟩]),
    (1, [⟨0, 0, 0, false, false, 115⟩]),
    (1, [⟨0, 0, 0, false, false, 116⟩]),
    (1, [⟨0, 0, 0, false, false, 117⟩]),
    (1, [⟨0, 0, 0, false, false, 118⟩]),
    (1, [⟨0, 0, 0, false, false, 119⟩]),
    (1, [⟨0, 0, 0, false, false, 120⟩]),
    (1, [⟨0, 0, 0, false, false, 121⟩]),
    (1, [⟨0, 0, 0, false, false, 122⟩]),
    (1, [⟨0, 0, 0, false, false, 123⟩]),
    (1, [⟨0, 0, 0, false, false, 124⟩]),
    (1, [⟨1, 1, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 125⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 126⟩]),
    (1, [⟨0, 0, 0, false, false, 127⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 128⟩]),
    (1, [⟨0, 0, 0, false, false, 129⟩]),
    (1, [⟨0, 0, 0, false, false, 130⟩]),
    (1, [⟨0, 0, 0, false, false, 131⟩]),
    (1, [⟨0, 0, 0, false, false, 132⟩]),
    (1, [⟨0, 0, 0, false, false, 133⟩]),
    (1, [⟨0, 0, 0, false, false, 134⟩]),
    (1, [⟨0, 0, 0, false, false, 135⟩]),
    (1, [⟨0, 0, 0, false, false, 136⟩]),
    (1, [⟨0, 0, 0, false, false, 137⟩]),
    (1, [⟨0, 0, 0, false, false, 138⟩]),
    (1, [⟨0, 0, 0, false, false, 139⟩]),
    (1, [⟨0, 0, 0, false, false, 140⟩]),
    (1, [⟨1, 0, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 141⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 142⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 143⟩]),
    (1, [⟨0, 0, 0, true, false, 0⟩, ⟨0, 0, 0, false, false, 144⟩]),
    (1, [⟨0, 0, 0, false, false, 145⟩, ⟨0, 0, 0, false, false, 692⟩]),
    (1, [⟨0, 0, 0, false, false, 146⟩]),
    (1, [⟨0, 0, 0, false, false, 147⟩]),
    (1, [⟨0, 0, 0, false, false, 148⟩]),
    (1, [⟨0, 0, 0, false, false, 149⟩]),
    (1, [⟨0, 0, 0, false, false, 150⟩]),
    (1, [⟨0, 0, 0, false, false, 151⟩]),
    (1, [⟨0, 0, 0, false, false, 152⟩]),
    (1, [⟨0, 0, 0, false, false, 153⟩]),
    (1, [⟨0, 0, 0, false, false, 154⟩]),
    (1, [⟨0, 0, 0, false, false, 155⟩]),
    (1, [⟨0, 0, 0, false, false, 156⟩]),
    (1, [⟨0, 0, 0, false, false, 157⟩]),
    (1, [⟨0, 0, 0, false, false, 158⟩]),
    (1, [⟨0, 0, 0, false, false, 159⟩]),
    (1, [⟨0, 0, 0, false, false, 160⟩]),
    (1, [⟨0, 0, 0, false, false, 161⟩]),
    (1, [⟨0, 0, 0, false, false, 162⟩]),
    (1, [⟨0, 0, 0, false, false, 163⟩]),
    (1, [⟨0, 0, 0, false, false, 164⟩]),
    (1, [⟨0, 0, 0, false, false, 165⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 166⟩]),
    (1, [⟨0, 0, 0, false, false, 167⟩]),
    (1, [⟨0, 0, 0, false, false, 168⟩]),
    (1, [⟨0, 0, 0, false, false, 169⟩]),
    (1, [⟨0, 0, 0, false, false, 170⟩]),
    (1, [⟨0, 0, 0, false, false, 171⟩]),
    (1, [⟨0, 0, 0, false, false, 172⟩]),
    (1, [⟨0, 0, 0, false, false, 173⟩]),
    (1, [⟨0, 0, 0, false, false, 174⟩]),
    (1, [⟨0, 0, 0, false, false, 175⟩]),
    (1, [⟨0, 0, 0, false, false, 176⟩]),
    (1, [⟨0, 0, 0, false, false, 177⟩]),
    (1, [⟨0, 0, 0, false, false, 178⟩]),
    (1, [⟨0, 0, 0, false, false, 179⟩]),
    (1, [⟨0, 0, 0, false, false, 180⟩]),
    (1, [⟨0, 0, 0, false, false, 181⟩]),
    (1, [⟨0, 0, 0, false, false, 182⟩]),
    (1, [⟨0, 0, 0, false, false, 183⟩]),
    (1, [⟨0, 0, 0, false, false, 184⟩]),
    (1, [⟨0, 0, 0, false, false, 185⟩]),
    (1, [⟨0, 0, 0, false, false, 186⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 187⟩]),
    (1, [⟨0, 0, 0, false, false, 188⟩]),
    (1, [⟨0, 0, 0, false, false, 189⟩]),
    (1, [⟨0, 0, 0, false, false, 190⟩]),
    (1, [⟨0, 0, 0, false, false, 191⟩]),
    (1, [⟨0, 0, 0, false, false, 192⟩]),
    (1, [⟨0, 0, 0, false, false, 193⟩]),
    (1, [⟨0, 0, 0, false, false, 194⟩]),
    (1, [⟨0, 0, 0, false, false, 195⟩]),
    (1, [⟨0, 0, 0, false, false, 196⟩]),
    (1, [⟨0, 0, 0, false, false, 197⟩]),
    (1, [⟨0, 0, 0, false, false, 198⟩]),
    (1, [⟨0, 0, 0, false, false, 199⟩]),
    (1, [⟨0, 0, 0, false, false, 200⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 201⟩]),
    (1, [⟨0, 0, 0, false, false, 202⟩]),
    (1, [⟨0, 0, 0, false, false, 203⟩]),
    (1, [⟨0, 0, 0, false, false, 204⟩]),
    (1, [⟨0, 0, 0, false, false, 205⟩]),
    (1, [⟨0, 0, 0, false, false, 206⟩]),
    (1, [⟨0, 0, 0, false, false, 207⟩]),
    (1, [⟨0, 0, 0, false, false, 208⟩]),
    (1, [⟨0, 0, 0, false, false, 209⟩]),
    (1, [⟨0, 0, 0, false, false, 210⟩]),
    (1, [⟨0, 0, 0, false, false, 211⟩]),
    (1, [⟨0, 0, 0, false, false, 212⟩]),
    (1, [⟨0, 0, 0, false, false, 213⟩]),
    (1, [⟨0, 0, 0, false, false, 214⟩]),
    (1, [⟨0, 0, 0, false, false, 215⟩]),
    (1, [⟨0, 0, 0, false, false, 216⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 217⟩]),
    (1, [⟨0, 0, 0, false, false, 218⟩]),
    (1, [⟨0, 0, 0, false, false, 219⟩]),
    (1, [⟨0, 0, 0, false, false, 220⟩]),
    (1, [⟨0, 0, 0, false, false, 221⟩]),
    (1, [⟨0, 0, 0, false, false, 222⟩]),
    (1, [⟨0, 0, 0, false, false, 223⟩]),
    (1, [⟨0, 0, 0, false, false, 224⟩]),
    (1, [⟨0, 0, 0, false, false, 225⟩]),
    (1, [⟨0, 0, 0, false, false, 226⟩]),
    (1, [⟨0, 0, 0, false, false, 227⟩]),
    (1, [⟨0, 0, 0, false, false, 228⟩]),
    (1, [⟨0, 0, 0, false, false, 229⟩]),
    (1, [⟨0, 0, 0, false, false, 230⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 231⟩]),
    (1, [⟨0, 0, 0, false, false, 232⟩]),
    (1, [⟨0, 0, 0, false, false, 233⟩]),
    (1, [⟨0, 0, 0, false, false, 234⟩]),
    (1, [⟨0, 0, 0, false, false, 235⟩]),
    (1, [⟨0, 0, 0, false, false, 236⟩]),
    (1, [⟨0, 0, 0, false, false, 237⟩]),
    (1, [⟨0, 0, 0, false, false, 238⟩]),
    (1, [⟨0, 0, 0, false, false, 239⟩]),
    (1, [⟨0, 0, 0, false, false, 240⟩]),
    (1, [⟨0, 0, 0, false, false, 241⟩]),
    (1, [⟨0, 0, 0, false, false, 242⟩]),
    (1, [⟨0, 0, 0, false, false, 243⟩]),
    (1, [⟨0, 0, 0, false, false, 244⟩]),
    (1, [⟨0, 0, 0, false, false, 245⟩]),
    (1, [⟨0, 0, 0, false, false, 246⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 247⟩]),
    (1, [⟨0, 0, 0, false, false, 248⟩]),
    (1, [⟨0, 0, 0, false, false, 249⟩]),
    (1, [⟨0, 0, 0, false, false, 250⟩]),
    (1, [⟨0, 0, 0, false, false, 251⟩]),
    (1, [⟨0, 0, 0, false, false, 252⟩]),
    (1, [⟨0, 0, 0, false, false, 253⟩]),
    (1, [⟨0, 0, 0, false, false, 254⟩]),
    (1, [⟨0, 0, 0, false, false, 255⟩]),
    (1, [⟨0, 0, 0, false, false, 256⟩]),
    (1, [⟨0, 0, 0, false, false, 257⟩]),
    (1, [⟨0, 0, 0, false, false, 258⟩]),
    (1, [⟨0, 0, 0, false, false, 259⟩]),
    (1, [⟨0, 0, 0, false, false, 260⟩]),
    (1, [⟨0, 0, 0, false, false, 261⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 262⟩]),
    (1, [⟨0, 0, 0, false, false, 263⟩]),
    (1, [⟨0, 0, 0, false, false, 264⟩]),
    (1, [⟨0, 0, 0, false, false, 265⟩]),
    (1, [⟨0, 0, 0, false, false, 266⟩]),
    (1, [⟨0, 0, 0, false, false, 267⟩]),
    (1, [⟨0, 0, 0, false, false, 268⟩]),
    (1, [⟨0, 0, 0, false, false, 269⟩]),
    (1, [⟨0, 0, 0, false, false, 270⟩]),
    (1, [⟨0, 0, 0, false, false, 271⟩]),
    (1, [⟨0, 0, 0, false, false, 272⟩]),
    (1, [⟨0, 0, 0, false, false, 273⟩]),
    (1, [⟨0, 0, 0, false, false, 274⟩]),
    (1, [⟨0, 0, 0, false, false, 275⟩]),
    (1, [⟨0, 0, 0, false, false, 276⟩]),
    (1, [⟨0, 0, 0, false, false, 277⟩]),
    (1, [⟨0, 0, 0, false, false, 278⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 279⟩]),
    (1, [⟨0, 0, 0, false, false, 280⟩]),
    (1, [⟨0, 0, 0, false, false, 281⟩]),
    (1, [⟨0, 0, 0, false, false, 282⟩]),
    (1, [⟨0, 0, 0, false, false, 283⟩]),
    (1, [⟨0, 0, 0, false, false, 284⟩]),
    (1, [⟨0, 0, 0, false, false, 285⟩]),
    (1, [⟨0, 0, 0, false, false, 286⟩]),
    (1, [⟨0, 0, 0, false, false, 287⟩]),
    (1, [⟨0, 0, 0, false, false, 288⟩]),
    (1, [⟨0, 0, 0, false, false, 289⟩]),
    (1, [⟨0, 0, 0, false, false, 290⟩]),
    (1, [⟨0, 0, 0, false, false, 291⟩]),
    (1, [⟨0, 0, 0, false, false, 292⟩]),
    (1, [⟨0, 0, 0, false, false, 293⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 294⟩]),
    (1, [⟨0, 0, 0, false, false, 295⟩]),
    (1, [⟨0, 0, 0, false, false, 296⟩]),
    (1, [⟨0, 0, 0, false, false, 297⟩]),
    (1, [⟨0, 0, 0, false, false, 298⟩]),
    (1, [⟨0, 0, 0, false, false, 299⟩]),
    (1, [⟨0, 0, 0, false, false, 300⟩]),
    (1, [⟨0, 0, 0, false, false, 301⟩]),
    (1, [⟨0, 0, 0, false, false, 302⟩]),
    (1, [⟨0, 0, 0, false, false, 303⟩]),
    (1, [⟨0, 0, 0, false, false, 304⟩]),
    (1, [⟨0, 0, 0, false, false, 305⟩]),
    (1, [⟨0, 0, 0, false, false, 306⟩]),
    (1, [⟨0, 0, 0, false, false, 307⟩]),
    (1, [⟨0, 0, 0, false, false, 308⟩]),
    (1, [⟨0, 0, 0, false, false, 309⟩]),
    (1, [⟨0, 0, 0, false, false, 310⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 311⟩]),
    (1, [⟨0, 0, 0, false, false, 312⟩]),
    (1, [⟨0, 0, 0, false, false, 313⟩]),
    (1, [⟨0, 0, 0, false, false, 314⟩]),
    (1, [⟨0, 0, 0, false, false, 315⟩]),
    (1, [⟨0, 0, 0, false, false, 316⟩]),
    (1, [⟨0, 0, 0, false, false, 317⟩]),
    (1, [⟨0, 0, 0, false, false, 318⟩]),
    (1, [⟨0, 0, 0, false, false, 319⟩]),
    (1, [⟨0, 0, 0, false, false, 320⟩]),
    (1, [⟨0, 0, 0, false, false, 321⟩]),
    (1, [⟨0, 0, 0, false, false, 322⟩]),
    (1, [⟨0, 0, 0, false, false, 323⟩]),
    (1, [⟨0, 0, 0, false, false, 324⟩]),
    (1, [⟨1, 1, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 325⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 326⟩]),
    (1, [⟨0, 0, 0, false, false, 327⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 328⟩]),
    (1, [⟨0, 0, 0, false, false, 329⟩]),
    (1, [⟨0, 0, 0, false, false, 330⟩]),
    (1, [⟨0, 0, 0, false, false, 331⟩]),
    (1, [⟨0, 0, 0, false, false, 332⟩]),
    (1, [⟨0, 0, 0, false, false, 333⟩]),
    (1, [⟨0, 0, 0, false, false, 334⟩]),
    (1, [⟨0, 0, 0, false, false, 335⟩]),
    (1, [⟨0, 0, 0, false, false, 336⟩]),
    (1, [⟨0, 0, 0, false, false, 337⟩]),
    (1, [⟨0, 0, 0, false, false, 338⟩]),
    (1, [⟨0, 0, 0, false, false, 339⟩]),
    (1, [⟨0, 0, 0, false, false, 340⟩]),
    (1, [⟨1, 0, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 341⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 342⟩]),
    (1, [⟨0, 0, 0, false, false, 343⟩]),
    (1, [⟨0, 0, 0, false, false, 344⟩]),
    (1, [⟨0, 0, 0, false, false, 345⟩]),
    (1, [⟨0, 0, 0, false, false, 346⟩]),
    (1, [⟨0, 0, 0, false, false, 347⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 348⟩]),
    (1, [⟨0, 0, 0, false, false, 349⟩]),
    (1, [⟨0, 0, 0, false, false, 350⟩]),
    (1, [⟨0, 0, 0, false, false, 351⟩]),
    (1, [⟨0, 0, 0, false, false, 352⟩]),
    (1, [⟨0, 0, 0, false, false, 353⟩]),
    (1, [⟨0, 0, 0, false, false, 354⟩]),
    (1, [⟨0, 0, 0, false, false, 355⟩]),
    (1, [⟨0, 0, 0, false, false, 356⟩]),
    (1, [⟨0, 0, 0, false, false, 357⟩]),
    (1, [⟨0, 0, 0, false, false, 358⟩]),
    (1, [⟨0, 0, 0, false, false, 359⟩]),
    (1, [⟨0, 0, 0, false, false, 360⟩]),
    (1, [⟨0, 0, 0, false, false, 361⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 362⟩]),
    (1, [⟨0, 0, 0, false, false, 363⟩]),
    (1, [⟨0, 0, 0, false, false, 364⟩]),
    (1, [⟨0, 0, 0, false, false, 365⟩]),
    (1, [⟨0, 0, 0, false, false, 366⟩]),
    (1, [⟨0, 0, 0, false, false, 367⟩]),
    (1, [⟨0, 0, 0, false, false, 368⟩]),
    (1, [⟨0, 0, 0, false, false, 369⟩]),
    (1, [⟨0, 0, 0, false, false, 370⟩]),
    (1, [⟨0, 0, 0, false, false, 371⟩]),
    (1, [⟨0, 0, 0, false, false, 372⟩]),
    (1, [⟨0, 0, 0, false, false, 373⟩]),
    (1, [⟨0, 0, 0, false, false, 374⟩]),
    (1, [⟨0, 0, 0, false, false, 375⟩]),
    (1, [⟨0, 0, 0, false, false, 376⟩]),
    (1, [⟨0, 0, 0, false, false, 377⟩]),
    (1, [⟨0, 0, 0, false, false, 378⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 379⟩]),
    (1, [⟨0, 0, 0, false, false, 380⟩]),
    (1, [⟨0, 0, 0, false, false, 381⟩]),
    (1, [⟨0, 0, 0, false, false, 382⟩]),
    (1, [⟨0, 0, 0, false, false, 383⟩]),
    (1, [⟨0, 0, 0, false, false, 384⟩]),
    (1, [⟨0, 0, 0, false, false, 385⟩]),
    (1, [⟨0, 0, 0, false, false, 386⟩]),
    (1, [⟨0, 0, 0, false, false, 387⟩]),
    (1, [⟨0, 0, 0, false, false, 388⟩]),
    (1, [⟨0, 0, 0, false, false, 389⟩]),
    (1, [⟨0, 0, 0, false, false, 390⟩]),
    (1, [⟨0, 0, 0, false, false, 391⟩]),
    (1, [⟨0, 0, 0, false, false, 392⟩]),
    (1, [⟨0, 0, 0, false, false, 393⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 394⟩]),
    (1, [⟨0, 0, 0, false, false, 395⟩]),
    (1, [⟨0, 0, 0, false, false, 396⟩]),
    (1, [⟨0, 0, 0, false, false, 397⟩]),
    (1, [⟨0, 0, 0, false, false, 398⟩]),
    (1, [⟨0, 0, 0, false, false, 399⟩]),
    (1, [⟨0, 0, 0, false, false, 400⟩]),
    (1, [⟨0, 0, 0, false, false, 401⟩]),
    (1, [⟨0, 0, 0, false, false, 402⟩]),
    (1, [⟨0, 0, 0, false, false, 403⟩]),
    (1, [⟨0, 0, 0, false, false, 404⟩]),
    (1, [⟨0, 0, 0, false, false, 405⟩]),
    (1, [⟨0, 0, 0, false, false, 406⟩]),
    (1, [⟨0, 0, 0, false, false, 407⟩]),
    (1, [⟨0, 0, 0, false, false, 408⟩]),
    (1, [⟨0, 0, 0, false, false, 409⟩]),
    (1, [⟨0, 0, 0, false, false, 410⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 411⟩]),
    (1, [⟨1, 65535, 2, false, false, 0⟩, ⟨0, 0, 0, false, false, 412⟩]),
    (1, [⟨0, 0, 0, false, false, 413⟩]),
    (1, [⟨0, 0, 0, false, false, 414⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 415⟩]),
    (1, [⟨0, 0, 0, false, false, 416⟩]),
    (1, [⟨0, 0, 0, false, false, 417⟩]),
    (1, [⟨0, 0, 0, true, false, 0⟩, ⟨0, 0, 0, false, false, 418⟩]),
    (1, [⟨0, 0, 0, false, false, 419⟩]),
    (1, [⟨0, 0, 0, false, false, 420⟩]),
    (1, [⟨0, 0, 0, false, false, 421⟩]),
    (1, [⟨0, 0, 0, false, false, 422⟩]),
    (1, [⟨0, 0, 0, false, false, 423⟩]),
    (1, [⟨0, 0, 0, false, false, 424⟩]),
    (1, [⟨0, 0, 0, false, false, 425⟩]),
    (1, [⟨0, 0, 0, false, false, 426⟩]),
    (1, [⟨0, 0, 0, false, false, 427⟩]),
    (1, [⟨0, 0, 0, false, false, 428⟩]),
    (1, [⟨0, 0, 0, false, false, 429⟩]),
    (1, [⟨0, 0, 0, false, false, 430⟩]),
    (1, [⟨0, 0, 0, false, false, 431⟩]),
    (1, [⟨0, 0, 0, false, false, 432⟩]),
    (1, [⟨0, 0, 0, false, false, 433⟩]),
    (1, [⟨0, 0, 0, false, false, 434⟩]),
    (1, [⟨0, 0, 0, false, false, 435⟩]),
    (1, [⟨0, 0, 0, false, false, 436⟩]),
    (1, [⟨0, 0, 0, false, false, 437⟩]),
    (1, [⟨0, 0, 0, false, false, 438⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 439⟩]),
    (1, [⟨0, 0, 0, false, false, 440⟩]),
    (1, [⟨0, 0, 0, false, false, 441⟩]),
    (1, [⟨0, 0, 0, false, false, 442⟩]),
    (1, [⟨0, 0, 0, false, false, 443⟩]),
    (1, [⟨0, 0, 0, false, false, 444⟩]),
    (1, [⟨0, 0, 0, false, false, 445⟩]),
    (1, [⟨0, 0, 0, false, false, 446⟩]),
    (1, [⟨0, 0, 0, false, false, 447⟩]),
    (1, [⟨0, 0, 0, false, false, 448⟩]),
    (1, [⟨0, 0, 0, false, false, 449⟩]),
    (1, [⟨0, 0, 0, false, false, 450⟩]),
    (1, [⟨0, 0, 0, false, false, 451⟩]),
    (1, [⟨0, 0, 0, false, false, 452⟩]),
    (1, [⟨0, 0, 0, false, false, 453⟩]),
    (1, [⟨0, 0, 0, false, false, 454⟩]),
    (1, [⟨0, 0, 0, false, false, 455⟩]),
    (1, [⟨0, 0, 0, false, false, 456⟩]),
    (1, [⟨0, 0, 0, false, false, 457⟩]),
    (1, [⟨0, 0, 0, false, false, 458⟩]),
    (1, [⟨0, 0, 0, false, false, 459⟩]),
    (1, [⟨3, 1, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 460⟩]),
    (1, [⟨0, 0, 0, false, false, 461⟩]),
    (1, [⟨0, 0, 0, false, false, 462⟩]),
    (1, [⟨0, 0, 0, false, false, 463⟩]),
    (1, [⟨0, 0, 0, false, false, 464⟩]),
    (1, [⟨0, 0, 0, false, false, 465⟩]),
    (1, [⟨0, 0, 0, false, false, 466⟩]),
    (1, [⟨0, 0, 0, false, false, 467⟩]),
    (1, [⟨0, 0, 0, false, false, 468⟩]),
    (1, [⟨0, 0, 0, false, false, 469⟩]),
    (1, [⟨0, 0, 0, false, false, 470⟩]),
    (1, [⟨0, 0, 0, false, false, 471⟩]),
    (1, [⟨0, 0, 0, false, false, 472⟩]),
    (1, [⟨0, 0, 0, false, false, 473⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 474⟩]),
    (1, [⟨0, 0, 0, false, false, 475⟩]),
    (1, [⟨0, 0, 0, false, false, 476⟩]),
    (1, [⟨0, 0, 0, false, false, 477⟩]),
    (1, [⟨0, 0, 0, false, false, 478⟩]),
    (1, [⟨0, 0, 0, false, false, 479⟩]),
    (1, [⟨0, 0, 0, false, false, 480⟩]),
    (1, [⟨0, 0, 0, false, false, 481⟩]),
    (1, [⟨0, 0, 0, false, false, 482⟩]),
    (1, [⟨0, 0, 0, false, false, 483⟩]),
    (1, [⟨0, 0, 0, false, false, 484⟩]),
    (1, [⟨0, 0, 0, false, false, 485⟩]),
    (1, [⟨0, 0, 0, false, false, 486⟩]),
    (1, [⟨0, 0, 0, false, false, 487⟩]),
    (1, [⟨0, 0, 0, false, false, 488⟩]),
    (1, [⟨0, 0, 0, false, false, 489⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 490⟩]),
    (1, [⟨0, 0, 0, false, false, 491⟩]),
    (1, [⟨0, 0, 0, false, false, 492⟩]),
    (1, [⟨0, 0, 0, false, false, 493⟩]),
    (1, [⟨0, 0, 0, false, false, 494⟩]),
    (1, [⟨0, 0, 0, false, false, 495⟩]),
    (1, [⟨0, 0, 0, false, false, 496⟩]),
    (1, [⟨0, 0, 0, false, false, 497⟩]),
    (1, [⟨0, 0, 0, false, false, 498⟩]),
    (1, [⟨0, 0, 0, false, false, 499⟩]),
    (1, [⟨0, 0, 0, false, false, 500⟩]),
    (1, [⟨0, 0, 0, false, false, 501⟩]),
    (1, [⟨0, 0, 0, false, false, 502⟩]),
    (1, [⟨0, 0, 0, false, false, 503⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 504⟩]),
    (1, [⟨0, 0, 0, false, false, 505⟩]),
    (1, [⟨0, 0, 0, false, false, 506⟩]),
    (1, [⟨0, 0, 0, false, false, 507⟩]),
    (1, [⟨0, 0, 0, false, false, 508⟩]),
    (1, [⟨0, 0, 0, false, false, 509⟩]),
    (1, [⟨0, 0, 0, false, false, 510⟩]),
    (1, [⟨0, 0, 0, false, false, 511⟩]),
    (1, [⟨0, 0, 0, false, false, 512⟩]),
    (1, [⟨0, 0, 0, false, false, 513⟩]),
    (1, [⟨0, 0, 0, false, false, 514⟩]),
    (1, [⟨0, 0, 0, false, false, 515⟩]),
    (1, [⟨0, 0, 0, false, false, 516⟩]),
    (1, [⟨0, 0, 0, false, false, 517⟩]),
    (1, [⟨0, 0, 0, false, false, 518⟩]),
    (1, [⟨0, 0, 0, false, false, 519⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 520⟩]),
    (1, [⟨0, 0, 0, false, false, 521⟩]),
    (1, [⟨0, 0, 0, false, false, 522⟩]),
    (1, [⟨0, 0, 0, false, false, 523⟩]),
    (1, [⟨0, 0, 0, false, false, 524⟩]),
    (1, [⟨0, 0, 0, false, false, 525⟩]),
    (1, [⟨0, 0, 0, false, false, 526⟩]),
    (1, [⟨0, 0, 0, false, false, 527⟩]),
    (1, [⟨0, 0, 0, false, false, 528⟩]),
    (1, [⟨0, 0, 0, false, false, 529⟩]),
    (1, [⟨0, 0, 0, false, false, 530⟩]),
    (1, [⟨0, 0, 0, false, false, 531⟩]),
    (1, [⟨0, 0, 0, false, false, 532⟩]),
    (1, [⟨0, 0, 0, false, false, 533⟩]),
    (1, [⟨0, 0, 0, false, false, 534⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 535⟩]),
    (1, [⟨0, 0, 0, false, false, 536⟩]),
    (1, [⟨0, 0, 0, false, false, 537⟩]),
    (1, [⟨0, 0, 0, false, false, 538⟩]),
    (1, [⟨0, 0, 0, false, false, 539⟩]),
    (1, [⟨0, 0, 0, false, false, 540⟩]),
    (1, [⟨0, 0, 0, false, false, 541⟩]),
    (1, [⟨0, 0, 0, false, false, 542⟩]),
    (1, [⟨0, 0, 0, false, false, 543⟩]),
    (1, [⟨0, 0, 0, false, false, 544⟩]),
    (1, [⟨0, 0, 0, false, false, 545⟩]),
    (1, [⟨0, 0, 0, false, false, 546⟩]),
    (1, [⟨0, 0, 0, false, false, 547⟩]),
    (1, [⟨0, 0, 0, false, false, 548⟩]),
    (1, [⟨0, 0, 0, false, false, 549⟩]),
    (1, [⟨0, 0, 0, false, false, 550⟩]),
    (1, [⟨0, 0, 0, false, false, 551⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 552⟩]),
    (1, [⟨0, 0, 0, false, false, 553⟩]),
    (1, [⟨0, 0, 0, false, false, 554⟩]),
    (1, [⟨0, 0, 0, false, false, 555⟩]),
    (1, [⟨0, 0, 0, false, false, 556⟩]),
    (1, [⟨0, 0, 0, false, false, 557⟩]),
    (1, [⟨0, 0, 0, false, false, 558⟩]),
    (1, [⟨0, 0, 0, false, false, 559⟩]),
    (1, [⟨0, 0, 0, false, false, 560⟩]),
    (1, [⟨0, 0, 0, false, false, 561⟩]),
    (1, [⟨0, 0, 0, false, false, 562⟩]),
    (1, [⟨0, 0, 0, false, false, 563⟩]),
    (1, [⟨0, 0, 0, false, false, 564⟩]),
    (1, [⟨0, 0, 0, false, false, 565⟩]),
    (1, [⟨0, 0, 0, false, false, 566⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 567⟩]),
    (1, [⟨0, 0, 0, false, false, 568⟩]),
    (1, [⟨0, 0, 0, false, false, 569⟩]),
    (1, [⟨0, 0, 0, false, false, 570⟩]),
    (1, [⟨0, 0, 0, false, false, 571⟩]),
    (1, [⟨0, 0, 0, false, false, 572⟩]),
    (1, [⟨0, 0, 0, false, false, 573⟩]),
    (1, [⟨0, 0, 0, false, false, 574⟩]),
    (1, [⟨0, 0, 0, false, false, 575⟩]),
    (1, [⟨0, 0, 0, false, false, 576⟩]),
    (1, [⟨0, 0, 0, false, false, 577⟩]),
    (1, [⟨0, 0, 0, false, false, 578⟩]),
    (1, [⟨0, 0, 0, false, false, 579⟩]),
    (1, [⟨0, 0, 0, false, false, 580⟩]),
    (1, [⟨0, 0, 0, false, false, 581⟩]),
    (1, [⟨0, 0, 0, false, false, 582⟩]),
    (1, [⟨0, 0, 0, false, false, 583⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 584⟩]),
    (1, [⟨0, 0, 0, false, false, 585⟩]),
    (1, [⟨0, 0, 0, false, false, 586⟩]),
    (1, [⟨0, 0, 0, false, false, 587⟩]),
    (1, [⟨0, 0, 0, false, false, 588⟩]),
    (1, [⟨0, 0, 0, false, false, 589⟩]),
    (1, [⟨0, 0, 0, false, false, 590⟩]),
    (1, [⟨0, 0, 0, false, false, 591⟩]),
    (1, [⟨0, 0, 0, false, false, 592⟩]),
    (1, [⟨0, 0, 0, false, false, 593⟩]),
    (1, [⟨0, 0, 0, false, false, 594⟩]),
    (1, [⟨0, 0, 0, false, false, 595⟩]),
    (1, [⟨0, 0, 0, false, false, 596⟩]),
    (1, [⟨0, 0, 0, false, false, 597⟩]),
    (1, [⟨1, 1, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 598⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 599⟩]),
    (1, [⟨0, 0, 0, false, false, 600⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 601⟩]),
    (1, [⟨0, 0, 0, false, false, 602⟩]),
    (1, [⟨0, 0, 0, false, false, 603⟩]),
    (1, [⟨0, 0, 0, false, false, 604⟩]),
    (1, [⟨0, 0, 0, false, false, 605⟩]),
    (1, [⟨0, 0, 0, false, false, 606⟩]),
    (1, [⟨0, 0, 0, false, false, 607⟩]),
    (1, [⟨0, 0, 0, false, false, 608⟩]),
    (1, [⟨0, 0, 0, false, false, 609⟩]),
    (1, [⟨0, 0, 0, false, false, 610⟩]),
    (1, [⟨0, 0, 0, false, false, 611⟩]),
    (1, [⟨0, 0, 0, false, false, 612⟩]),
    (1, [⟨0, 0, 0, false, false, 613⟩]),
    (1, [⟨1, 0, 65535, false, false, 0⟩, ⟨0, 0, 0, false, false, 614⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 615⟩]),
    (1, [⟨0, 0, 0, false, false, 616⟩]),
    (1, [⟨0, 0, 0, false, false, 617⟩]),
    (1, [⟨0, 0, 0, false, false, 618⟩]),
    (1, [⟨0, 0, 0, false, false, 619⟩]),
    (1, [⟨0, 0, 0, false, false, 620⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 621⟩]),
    (1, [⟨0, 0, 0, false, false, 622⟩]),
    (1, [⟨0, 0, 0, false, false, 623⟩]),
    (1, [⟨0, 0, 0, false, false, 624⟩]),
    (1, [⟨0, 0, 0, false, false, 625⟩]),
    (1, [⟨0, 0, 0, false, false, 626⟩]),
    (1, [⟨0, 0, 0, false, false, 627⟩]),
    (1, [⟨0, 0, 0, false, false, 628⟩]),
    (1, [⟨0, 0, 0, false, false, 629⟩]),
    (1, [⟨0, 0, 0, false, false, 630⟩]),
    (1, [⟨0, 0, 0, false, false, 631⟩]),
    (1, [⟨0, 0, 0, false, false, 632⟩]),
    (1, [⟨0, 0, 0, false, false, 633⟩]),
    (1, [⟨0, 0, 0, false, false, 634⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 635⟩]),
    (1, [⟨0, 0, 0, false, false, 636⟩]),
    (1, [⟨0, 0, 0, false, false, 637⟩]),
    (1, [⟨0, 0, 0, false, false, 638⟩]),
    (1, [⟨0, 0, 0, false, false, 639⟩]),
    (1, [⟨0, 0, 0, false, false, 640⟩]),
    (1, [⟨0, 0, 0, false, false, 641⟩]),
    (1, [⟨0, 0, 0, false, false, 642⟩]),
    (1, [⟨0, 0, 0, false, false, 643⟩]),
    (1, [⟨0, 0, 0, false, false, 644⟩]),
    (1, [⟨0, 0, 0, false, false, 645⟩]),
    (1, [⟨0, 0, 0, false, false, 646⟩]),
    (1, [⟨0, 0, 0, false, false, 647⟩]),
    (1, [⟨0, 0, 0, false, false, 648⟩]),
    (1, [⟨0, 0, 0, false, false, 649⟩]),
    (1, [⟨0, 0, 0, false, false, 650⟩]),
    (1, [⟨0, 0, 0, false, false, 651⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 652⟩]),
    (1, [⟨0, 0, 0, false, false, 653⟩]),
    (1, [⟨0, 0, 0, false, false, 654⟩]),
    (1, [⟨0, 0, 0, false, false, 655⟩]),
    (1, [⟨0, 0, 0, false, false, 656⟩]),
    (1, [⟨0, 0, 0, false, false, 657⟩]),
    (1, [⟨0, 0, 0, false, false, 658⟩]),
    (1, [⟨0, 0, 0, false, false, 659⟩]),
    (1, [⟨0, 0, 0, false, false, 660⟩]),
    (1, [⟨0, 0, 0, false, false, 661⟩]),
    (1, [⟨0, 0, 0, false, false, 662⟩]),
    (1, [⟨0, 0, 0, false, false, 663⟩]),
    (1, [⟨0, 0, 0, false, false, 664⟩]),
    (1, [⟨0, 0, 0, false, false, 665⟩]),
    (1, [⟨0, 0, 0, false, false, 666⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 667⟩]),
    (1, [⟨0, 0, 0, false, false, 668⟩]),
    (1, [⟨0, 0, 0, false, false, 669⟩]),
    (1, [⟨0, 0, 0, false, false, 670⟩]),
    (1, [⟨0, 0, 0, false, false, 671⟩]),
    (1, [⟨0, 0, 0, false, false, 672⟩]),
    (1, [⟨0, 0, 0, false, false, 673⟩]),
    (1, [⟨0, 0, 0, false, false, 674⟩]),
    (1, [⟨0, 0, 0, false, false, 675⟩]),
    (1, [⟨0, 0, 0, false, false, 676⟩]),
    (1, [⟨0, 0, 0, false, false, 677⟩]),
    (1, [⟨0, 0, 0, false, false, 678⟩]),
    (1, [⟨0, 0, 0, false, false, 679⟩]),
    (1, [⟨0, 0, 0, false, false, 680⟩]),
    (1, [⟨0, 0, 0, false, false, 681⟩]),
    (1, [⟨0, 0, 0, false, false, 682⟩]),
    (1, [⟨0, 0, 0, false, false, 683⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 684⟩]),
    (1, [⟨1, 65535, 2, false, false, 0⟩, ⟨0, 0, 0, false, false, 685⟩]),
    (1, [⟨0, 0, 0, false, false, 686⟩]),
    (1, [⟨0, 0, 0, false, false, 687⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 688⟩]),
    (1, [⟨0, 0, 0, false, false, 689⟩]),
    (1, [⟨0, 0, 0, false, false, 690⟩]),
    (1, [⟨0, 0, 0, true, false, 0⟩, ⟨0, 0, 0, false, false, 691⟩]),
    (1, [⟨0, 0, 0, false, false, 144⟩]),
    (1, [⟨0, 0, 0, false, false, 693⟩]),
    (1, [⟨0, 0, 0, false, false, 694⟩]),
    (1, [⟨0, 0, 0, false, false, 695⟩]),
    (1, [⟨0, 0, 0, false, false, 696⟩]),
    (1, [⟨0, 0, 0, false, false, 697⟩]),
    (1, [⟨0, 0, 0, false, false, 698⟩]),
    (1, [⟨0, 0, 0, false, false, 699⟩]),
    (1, [⟨0, 0, 0, false, false, 700⟩]),
    (1, [⟨0, 0, 0, false, false, 701⟩]),
    (1, [⟨0, 0, 0, false, false, 702⟩]),
    (1, [⟨0, 0, 0, false, false, 703⟩]),
    (1, [⟨0, 0, 0, false, false, 704⟩]),
    (1, [⟨0, 0, 0, false, false, 705⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 706⟩]),
    (1, [⟨0, 0, 0, false, false, 707⟩]),
    (1, [⟨0, 0, 0, false, false, 708⟩]),
    (1, [⟨0, 0, 0, false, false, 709⟩]),
    (1, [⟨0, 0, 0, false, false, 710⟩]),
    (1, [⟨0, 0, 0, false, false, 711⟩]),
    (1, [⟨0, 0, 0, false, false, 712⟩]),
    (1, [⟨0, 0, 0, false, false, 713⟩]),
    (1, [⟨0, 0, 0, false, false, 714⟩]),
    (1, [⟨0, 0, 0, false, false, 715⟩]),
    (1, [⟨0, 0, 0, false, false, 716⟩]),
    (1, [⟨0, 0, 0, false, false, 717⟩]),
    (1, [⟨0, 0, 0, false, false, 718⟩]),
    (1, [⟨0, 0, 0, false, false, 719⟩]),
    (1, [⟨0, 0, 0, false, false, 720⟩]),
    (1, [⟨0, 0, 0, false, false, 721⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 722⟩]),
    (1, [⟨0, 0, 0, false, false, 723⟩]),
    (1, [⟨0, 0, 0, false, false, 724⟩]),
    (1, [⟨0, 0, 0, false, false, 725⟩]),
    (1, [⟨0, 0, 0, false, false, 726⟩]),
    (1, [⟨0, 0, 0, false, false, 727⟩]),
    (1, [⟨0, 0, 0, false, false, 728⟩]),
    (1, [⟨0, 0, 0, false, false, 729⟩]),
    (1, [⟨0, 0, 0, false, false, 730⟩]),
    (1, [⟨0, 0, 0, false, false, 731⟩]),
    (1, [⟨0, 0, 0, false, false, 732⟩]),
    (1, [⟨0, 0, 0, false, false, 733⟩]),
    (1, [⟨0, 0, 0, false, false, 734⟩]),
    (1, [⟨0, 0, 0, false, false, 735⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 736⟩]),
    (1, [⟨0, 0, 0, false, false, 737⟩]),
    (1, [⟨0, 0, 0, false, false, 738⟩]),
    (1, [⟨0, 0, 0, false, false, 739⟩]),
    (1, [⟨0, 0, 0, false, false, 740⟩]),
    (1, [⟨0, 0, 0, false, false, 741⟩]),
    (1, [⟨0, 0, 0, false, false, 742⟩]),
    (1, [⟨0, 0, 0, false, false, 743⟩]),
    (1, [⟨0, 0, 0, false, false, 744⟩]),
    (1, [⟨0, 0, 0, false, false, 745⟩]),
    (1, [⟨0, 0, 0, false, false, 746⟩]),
    (1, [⟨0, 0, 0, false, false, 747⟩]),
    (1, [⟨0, 0, 0, false, false, 748⟩]),
    (1, [⟨0, 0, 0, false, false, 749⟩]),
    (1, [⟨0, 0, 0, false, false, 750⟩]),
    (1, [⟨0, 0, 0, false, false, 751⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 752⟩]),
    (1, [⟨0, 0, 0, false, false, 753⟩]),
    (1, [⟨0, 0, 0, false, false, 754⟩]),
    (1, [⟨0, 0, 0, false, false, 755⟩]),
    (1, [⟨0, 0, 0, false, false, 756⟩]),
    (1, [⟨0, 0, 0, false, false, 757⟩]),
    (1, [⟨0, 0, 0, false, false, 758⟩]),
    (1, [⟨0, 0, 0, false, false, 759⟩]),
    (1, [⟨0, 0, 0, false, false, 760⟩]),
    (1, [⟨0, 0, 0, false, false, 761⟩]),
    (1, [⟨0, 0, 0, false, false, 762⟩]),
    (1, [⟨0, 0, 0, false, false, 763⟩]),
    (1, [⟨0, 0, 0, false, false, 764⟩]),
    (1, [⟨0, 0, 0, false, false, 765⟩]),
    (1, [⟨0, 0, 0, false, false, 766⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 767⟩]),
    (1, [⟨0, 0, 0, false, false, 768⟩]),
    (1, [⟨0, 0, 0, false, false, 769⟩]),
    (1, [⟨0, 0, 0, false, false, 770⟩]),
    (1, [⟨0, 0, 0, false, false, 771⟩]),
    (1, [⟨0, 0, 0, false, false, 772⟩]),
    (1, [⟨0, 0, 0, false, false, 773⟩]),
    (1, [⟨0, 0, 0, false, false, 774⟩]),
    (1, [⟨0, 0, 0, false, false, 775⟩]),
    (1, [⟨0, 0, 0, false, false, 776⟩]),
    (1, [⟨0, 0, 0, false, false, 777⟩]),
    (1, [⟨0, 0, 0, false, false, 778⟩]),
    (1, [⟨0, 0, 0, false, false, 779⟩]),
    (1, [⟨0, 0, 0, false, false, 780⟩]),
    (1, [⟨0, 0, 0, false, false, 781⟩]),
    (1, [⟨0, 0, 0, false, false, 782⟩]),
    (1, [⟨0, 0, 0, false, false, 783⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 784⟩]),
    (1, [⟨0, 0, 0, false, false, 785⟩]),
    (1, [⟨0, 0, 0, false, false, 786⟩]),
    (1, [⟨0, 0, 0, false, false, 787⟩]),
    (1, [⟨0, 0, 0, false, false, 788⟩]),
    (1, [⟨0, 0, 0, false, false, 789⟩]),
    (1, [⟨0, 0, 0, false, false, 790⟩]),
    (1, [⟨0, 0, 0, false, false, 791⟩]),
    (1, [⟨0, 0, 0, false, false, 792⟩]),
    (1, [⟨0, 0, 0, false, false, 793⟩]),
    (1, [⟨0, 0, 0, false, false, 794⟩]),
    (1, [⟨0, 0, 0, false, false, 795⟩]),
    (1, [⟨0, 0, 0, false, false, 796⟩]),
    (1, [⟨0, 0, 0, false, false, 797⟩]),
    (1, [⟨0, 0, 0, false, false, 798⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 799⟩]),
    (1, [⟨0, 0, 0, false, false, 800⟩]),
    (1, [⟨0, 0, 0, false, false, 801⟩]),
    (1, [⟨0, 0, 0, false, false, 802⟩]),
    (1, [⟨0, 0, 0, false, false, 803⟩]),
    (1, [⟨0, 0, 0, false, false, 804⟩]),
    (1, [⟨0, 0, 0, false, false, 805⟩]),
    (1, [⟨0, 0, 0, false, false, 806⟩]),
    (1, [⟨0, 0, 0, false, false, 807⟩]),
    (1, [⟨0, 0, 0, false, false, 808⟩]),
    (1, [⟨0, 0, 0, false, false, 809⟩]),
    (1, [⟨0, 0, 0, false, false, 810⟩]),
    (1, [⟨0, 0, 0, false, false, 811⟩]),
    (1, [⟨0, 0, 0, false, false, 812⟩]),
    (1, [⟨0, 0, 0, false, false, 813⟩]),
    (1, [⟨0, 0, 0, false, false, 814⟩]),
    (1, [⟨0, 0, 0, false, false, 815⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 816⟩]),
    (1, [⟨1, 65535, 4, false, false, 0⟩, ⟨0, 0, 0, false, false, 817⟩]),
    (1, [⟨0, 0, 0, false, false, 818⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 819⟩]),
    (1, [⟨0, 0, 0, false, false, 820⟩]),
    (1, [⟨0, 0, 0, false, false, 821⟩]),
    (1, [⟨0, 0, 0, false, false, 822⟩]),
    (1, [⟨0, 0, 0, false, false, 823⟩]),
    (1, [⟨0, 0, 0, false, false, 824⟩]),
    (1, [⟨0, 0, 0, false, false, 825⟩]),
    (1, [⟨0, 0, 0, false, false, 826⟩]),
    (1, [⟨0, 0, 0, false, false, 827⟩]),
    (1, [⟨0, 0, 0, false, false, 828⟩]),
    (1, [⟨0, 0, 0, false, false, 829⟩]),
    (1, [⟨0, 0, 0, false, false, 830⟩]),
    (1, [⟨0, 0, 0, false, false, 831⟩]),
    (1, [⟨0, 0, 0, false, false, 832⟩]),
    (1, [⟨0, 0, 0, false, false, 833⟩]),
    (1, [⟨0, 0, 0, false, false, 834⟩]),
    (1, [⟨0, 0, 0, false, false, 835⟩]),
    (1, [⟨0, 0, 0, false, false, 836⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 837⟩]),
    (1, [⟨0, 0, 0, false, false, 838⟩]),
    (1, [⟨0, 0, 0, false, false, 839⟩]),
    (1, [⟨0, 0, 0, false, false, 840⟩]),
    (1, [⟨0, 0, 0, false, false, 841⟩]),
    (1, [⟨0, 0, 0, false, false, 842⟩]),
    (1, [⟨0, 0, 0, false, false, 843⟩]),
    (1, [⟨0, 0, 0, false, false, 844⟩]),
    (1, [⟨0, 0, 0, false, false, 845⟩]),
    (1, [⟨0, 0, 0, false, false, 846⟩]),
    (1, [⟨0, 0, 0, false, false, 847⟩]),
    (1, [⟨0, 0, 0, false, false, 848⟩]),
    (1, [⟨0, 0, 0, false, false, 849⟩]),
    (1, [⟨0, 0, 0, false, false, 850⟩]),
    (1, [⟨0, 0, 0, false, false, 851⟩]),
    (1, [⟨0, 0, 0, false, false, 852⟩]),
    (1, [⟨0, 0, 0, false, false, 853⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 854⟩]),
    (1, [⟨0, 0, 0, false, false, 855⟩]),
    (1, [⟨0, 0, 0, false, false, 856⟩]),
    (1, [⟨0, 0, 0, false, false, 857⟩]),
    (1, [⟨0, 0, 0, false, false, 858⟩]),
    (1, [⟨0, 0, 0, false, false, 859⟩]),
    (1, [⟨0, 0, 0, false, false, 860⟩]),
    (1, [⟨0, 0, 0, false, false, 861⟩]),
    (1, [⟨0, 0, 0, false, false, 862⟩]),
    (1, [⟨0, 0, 0, false, false, 863⟩]),
    (1, [⟨0, 0, 0, false, false, 864⟩]),
    (1, [⟨0, 0, 0, false, false, 865⟩]),
    (1, [⟨0, 0, 0, false, false, 866⟩]),
    (1, [⟨0, 0, 0, false, false, 867⟩]),
    (1, [⟨0, 0, 0, false, false, 868⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 869⟩]),
    (1, [⟨0, 0, 0, false, false, 870⟩]),
    (1, [⟨0, 0, 0, false, false, 871⟩]),
    (1, [⟨0, 0, 0, false, false, 872⟩]),
    (1, [⟨0, 0, 0, false, false, 873⟩]),
    (1, [⟨0, 0, 0, false, false, 874⟩]),
    (1, [⟨0, 0, 0, false, false, 875⟩]),
    (1, [⟨0, 0, 0, false, false, 876⟩]),
    (1, [⟨0, 0, 0, false, false, 877⟩]),
    (1, [⟨0, 0, 0, false, false, 878⟩]),
    (1, [⟨0, 0, 0, false, false, 879⟩]),
    (1, [⟨0, 0, 0, false, false, 880⟩]),
    (1, [⟨0, 0, 0, false, false, 881⟩]),
    (1, [⟨0, 0, 0, false, false, 882⟩]),
    (1, [⟨0, 0, 0, false, false, 883⟩]),
    (1, [⟨0, 0, 0, false, false, 884⟩]),
    (1, [⟨0, 0, 0, false, false, 885⟩]),
    (1, [⟨4, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 886⟩]),
    (1, [⟨1, 65535, 2, false, false, 0⟩, ⟨0, 0, 0, false, false, 887⟩]),
    (1, [⟨0, 0, 0, false, false, 888⟩]),
    (1, [⟨0, 0, 0, false, false, 889⟩]),
    (1, [⟨1, 65535, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 890⟩]),
    (1, [⟨0, 0, 0, false, false, 891⟩]),
    (1, [⟨0, 0, 0, false, false, 892⟩]),
    (1, [⟨0, 0, 0, false, false, 893⟩]),
    (1, [⟨0, 0, 0, false, false, 894⟩]),
    (1, [⟨0, 0, 0, false, false, 895⟩]),
    (1, [⟨0, 0, 0, false, false, 896⟩]),
    (1, [⟨0, 0, 0, false, false, 897⟩]),
    (1, [⟨0, 0, 0, false, false, 898⟩]),
    (1, [⟨0, 0, 0, false, false, 899⟩]),
    (1, [⟨0, 0, 0, false, false, 900⟩]),
    (1, [⟨0, 0, 0, false, false, 901⟩]),
    (1, [⟨0, 0, 0, false, false, 902⟩]),
    (1, [⟨0, 0, 0, false, false, 903⟩]),
    (1, [⟨0, 0, 0, false, false, 904⟩]),
    (1, [⟨0, 0, 0, false, false, 905⟩]),
    (1, [⟨0, 0, 0, false, false, 906⟩]),
    (1, [⟨0, 0, 0, false, false, 907⟩]),
    (1, [⟨0, 0, 0, false, false, 908⟩]),
    (1, [⟨0, 0, 0, false, false, 909⟩]),
    (1, [⟨0, 0, 0, false, false, 910⟩]),
    (1, [⟨0, 0, 0, false, false, 911⟩]),
    (1, [⟨0, 0, 0, false, false, 912⟩]),
    (1, [⟨0, 0, 0, false, false, 913⟩]),
    (1, [⟨0, 0, 0, false, false, 914⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 915⟩]),
    (1, [⟨0, 0, 0, false, false, 916⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 917⟩]),
    (1, [⟨0, 0, 0, false, false, 918⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 919⟩]),
    (1, [⟨0, 0, 0, false, false, 920⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 921⟩]),
    (1, [⟨0, 0, 0, false, false, 922⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 923⟩]),
    (1, [⟨0, 0, 0, false, false, 924⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 925⟩]),
    (1, [⟨0, 0, 0, false, false, 926⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 927⟩]),
    (1, [⟨0, 0, 0, false, false, 928⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 929⟩]),
    (1, [⟨0, 0, 0, false, false, 930⟩]),
    (1, [⟨0, 0, 0, false, false, 931⟩]),
    (1, [⟨0, 0, 0, false, false, 932⟩]),
    (1, [⟨0, 0, 0, false, false, 933⟩]),
    (1, [⟨0, 0, 0, false, false, 934⟩]),
    (1, [⟨0, 0, 0, false, false, 935⟩]),
    (1, [⟨0, 0, 0, false, false, 936⟩]),
    (1, [⟨0, 0, 0, false, false, 937⟩]),
    (1, [⟨0, 0, 0, false, false, 938⟩]),
    (1, [⟨0, 0, 0, false, false, 939⟩]),
    (1, [⟨0, 0, 0, false, false, 940⟩]),
    (1, [⟨0, 0, 0, false, false, 941⟩]),
    (1, [⟨0, 0, 0, false, false, 942⟩]),
    (1, [⟨0, 0, 0, false, false, 943⟩]),
    (1, [⟨0, 0, 0, false, false, 944⟩]),
    (1, [⟨0, 0, 0, false, false, 945⟩]),
    (1, [⟨0, 0, 0, false, false, 946⟩]),
    (1, [⟨0, 0, 0, false, false, 947⟩]),
    (1, [⟨0, 0, 0, false, false, 948⟩]),
    (1, [⟨0, 0, 0, false, false, 949⟩]),
    (1, [⟨0, 0, 0, false, false, 950⟩]),
    (1, [⟨0, 0, 0, false, false, 951⟩]),
    (1, [⟨0, 0, 0, false, false, 952⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 953⟩]),
    (1, [⟨0, 0, 0, false, false, 954⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 955⟩]),
    (1, [⟨0, 0, 0, false, false, 956⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 957⟩]),
    (1, [⟨0, 0, 0, false, false, 958⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 959⟩]),
    (1, [⟨0, 0, 0, false, false, 960⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 961⟩]),
    (1, [⟨0, 0, 0, false, false, 962⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 963⟩]),
    (1, [⟨0, 0, 0, false, false, 964⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 965⟩]),
    (1, [⟨0, 0, 0, false, false, 966⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 967⟩]),
    (1, [⟨0, 0, 0, false, false, 968⟩]),
    (1, [⟨0, 0, 0, false, false, 969⟩]),
    (1, [⟨0, 0, 0, false, false, 970⟩]),
    (1, [⟨0, 0, 0, false, false, 971⟩]),
    (1, [⟨0, 0, 0, false, false, 972⟩]),
    (1, [⟨0, 0, 0, false, false, 973⟩]),
    (1, [⟨0, 0, 0, false, false, 974⟩]),
    (1, [⟨0, 0, 0, false, false, 975⟩]),
    (1, [⟨0, 0, 0, false, false, 976⟩]),
    (1, [⟨0, 0, 0, false, false, 977⟩]),
    (1, [⟨0, 0, 0, false, false, 978⟩]),
    (1, [⟨0, 0, 0, false, false, 979⟩]),
    (1, [⟨0, 0, 0, false, false, 980⟩]),
    (1, [⟨0, 0, 0, false, false, 981⟩]),
    (1, [⟨0, 0, 0, false, false, 982⟩]),
    (1, [⟨0, 0, 0, false, false, 983⟩]),
    (1, [⟨0, 0, 0, false, false, 984⟩]),
    (1, [⟨0, 0, 0, false, false, 985⟩]),
    (1, [⟨0, 0, 0, false, false, 986⟩]),
    (1, [⟨0, 0, 0, false, false, 987⟩]),
    (1, [⟨0, 0, 0, false, false, 988⟩]),
    (1, [⟨0, 0, 0, false, false, 989⟩]),
    (1, [⟨0, 0, 0, false, false, 990⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 991⟩]),
    (1, [⟨0, 0, 0, false, false, 992⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 993⟩]),
    (1, [⟨0, 0, 0, false, false, 994⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 995⟩]),
    (1, [⟨0, 0, 0, false, false, 996⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 997⟩]),
    (1, [⟨0, 0, 0, false, false, 998⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 999⟩]),
    (1, [⟨0, 0, 0, false, false, 1000⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1001⟩]),
    (1, [⟨0, 0, 0, false, false, 1002⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1003⟩]),
    (1, [⟨0, 0, 0, false, false, 1004⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1005⟩]),
    (1, [⟨0, 0, 0, false, false, 1006⟩]),
    (1, [⟨0, 0, 0, false, false, 1007⟩]),
    (1, [⟨0, 0, 0, false, false, 1008⟩]),
    (1, [⟨0, 0, 0, false, false, 1009⟩]),
    (1, [⟨0, 0, 0, false, false, 1010⟩]),
    (1, [⟨0, 0, 0, false, false, 1011⟩]),
    (1, [⟨0, 0, 0, false, false, 1012⟩]),
    (1, [⟨0, 0, 0, false, false, 1013⟩]),
    (1, [⟨0, 0, 0, false, false, 1014⟩]),
    (1, [⟨0, 0, 0, false, false, 1015⟩]),
    (1, [⟨0, 0, 0, false, false, 1016⟩]),
    (1, [⟨0, 0, 0, false, false, 1017⟩]),
    (1, [⟨0, 0, 0, false, false, 1018⟩]),
    (1, [⟨0, 0, 0, false, false, 1019⟩]),
    (1, [⟨0, 0, 0, false, false, 1020⟩]),
    (1, [⟨0, 0, 0, false, false, 1021⟩]),
    (1, [⟨0, 0, 0, false, false, 1022⟩]),
    (1, [⟨0, 0, 0, false, false, 1023⟩]),
    (1, [⟨0, 0, 0, false, false, 1024⟩]),
    (1, [⟨0, 0, 0, false, false, 1025⟩]),
    (1, [⟨0, 0, 0, false, false, 1026⟩]),
    (1, [⟨0, 0, 0, false, false, 1027⟩]),
    (1, [⟨0, 0, 0, false, false, 1028⟩]),
    (1, [⟨0, 0, 0, false, false, 1029⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1030⟩]),
    (1, [⟨0, 0, 0, false, false, 1031⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1032⟩]),
    (1, [⟨0, 0, 0, false, false, 1033⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1034⟩]),
    (1, [⟨0, 0, 0, false, false, 1035⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1036⟩]),
    (1, [⟨0, 0, 0, false, false, 1037⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1038⟩]),
    (1, [⟨0, 0, 0, false, false, 1039⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1040⟩]),
    (1, [⟨0, 0, 0, false, false, 1041⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1042⟩]),
    (1, [⟨0, 0, 0, false, false, 1043⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1044⟩]),
    (1, [⟨0, 0, 0, false, false, 1045⟩]),
    (1, [⟨0, 0, 0, false, false, 1046⟩]),
    (1, [⟨0, 0, 0, false, false, 1047⟩]),
    (1, [⟨0, 0, 0, false, false, 1048⟩]),
    (1, [⟨0, 0, 0, false, false, 1049⟩]),
    (1, [⟨0, 0, 0, false, false, 1050⟩]),
    (1, [⟨0, 0, 0, false, false, 1051⟩]),
    (1, [⟨0, 0, 0, false, false, 1052⟩]),
    (1, [⟨0, 0, 0, false, false, 1053⟩]),
    (1, [⟨0, 0, 0, false, false, 1054⟩]),
    (1, [⟨0, 0, 0, false, false, 1055⟩]),
    (1, [⟨0, 0, 0, false, false, 1056⟩]),
    (1, [⟨0, 0, 0, false, false, 1057⟩]),
    (1, [⟨0, 0, 0, false, false, 1058⟩]),
    (1, [⟨0, 0, 0, false, false, 1059⟩]),
    (1, [⟨0, 0, 0, false, false, 1060⟩]),
    (1, [⟨0, 0, 0, false, false, 1061⟩]),
    (1, [⟨0, 0, 0, false, false, 1062⟩]),
    (1, [⟨0, 0, 0, false, false, 1063⟩]),
    (1, [⟨0, 0, 0, false, false, 1064⟩]),
    (1, [⟨0, 0, 0, false, false, 1065⟩]),
    (1, [⟨0, 0, 0, false, false, 1066⟩]),
    (1, [⟨0, 0, 0, false, false, 1067⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1068⟩]),
    (1, [⟨0, 0, 0, false, false, 1069⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1070⟩]),
    (1, [⟨0, 0, 0, false, false, 1071⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1072⟩]),
    (1, [⟨0, 0, 0, false, false, 1073⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1074⟩]),
    (1, [⟨0, 0, 0, false, false, 1075⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1076⟩]),
    (1, [⟨0, 0, 0, false, false, 1077⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1078⟩]),
    (1, [⟨0, 0, 0, false, false, 1079⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1080⟩]),
    (1, [⟨0, 0, 0, false, false, 1081⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1082⟩]),
    (1, [⟨0, 0, 0, false, false, 1083⟩]),
    (1, [⟨0, 0, 0, false, false, 1084⟩]),
    (1, [⟨0, 0, 0, false, false, 1085⟩]),
    (1, [⟨0, 0, 0, false, false, 1086⟩]),
    (1, [⟨0, 0, 0, false, false, 1087⟩]),
    (1, [⟨0, 0, 0, false, false, 1088⟩]),
    (1, [⟨0, 0, 0, false, false, 1089⟩]),
    (1, [⟨0, 0, 0, false, false, 1090⟩]),
    (1, [⟨0, 0, 0, false, false, 1091⟩]),
    (1, [⟨0, 0, 0, false, false, 1092⟩]),
    (1, [⟨0, 0, 0, false, false, 1093⟩]),
    (1, [⟨0, 0, 0, false, false, 1094⟩]),
    (1, [⟨0, 0, 0, false, false, 1095⟩]),
    (1, [⟨0, 0, 0, false, false, 1096⟩]),
    (1, [⟨0, 0, 0, false, false, 1097⟩]),
    (1, [⟨0, 0, 0, false, false, 1098⟩]),
    (1, [⟨0, 0, 0, false, false, 1099⟩]),
    (1, [⟨0, 0, 0, false, false, 1100⟩]),
    (1, [⟨0, 0, 0, false, false, 1101⟩]),
    (1, [⟨0, 0, 0, false, false, 1102⟩]),
    (1, [⟨0, 0, 0, false, false, 1103⟩]),
    (1, [⟨0, 0, 0, false, false, 1104⟩]),
    (1, [⟨0, 0, 0, false, false, 1105⟩]),
    (1, [⟨0, 0, 0, false, false, 1106⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1107⟩]),
    (1, [⟨0, 0, 0, false, false, 1108⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1109⟩]),
    (1, [⟨0, 0, 0, false, false, 1110⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1111⟩]),
    (1, [⟨0, 0, 0, false, false, 1112⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1113⟩]),
    (1, [⟨0, 0, 0, false, false, 1114⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1115⟩]),
    (1, [⟨0, 0, 0, false, false, 1116⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1117⟩]),
    (1, [⟨0, 0, 0, false, false, 1118⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1119⟩]),
    (1, [⟨0, 0, 0, false, false, 1120⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1121⟩]),
    (1, [⟨0, 0, 0, false, false, 1122⟩]),
    (1, [⟨0, 0, 0, false, false, 1123⟩]),
    (1, [⟨0, 0, 0, false, false, 1124⟩]),
    (1, [⟨0, 0, 0, false, false, 1125⟩]),
    (1, [⟨0, 0, 0, false, false, 1126⟩]),
    (1, [⟨0, 0, 0, false, false, 1127⟩]),
    (1, [⟨0, 0, 0, false, false, 1128⟩]),
    (1, [⟨0, 0, 0, false, false, 1129⟩]),
    (1, [⟨0, 0, 0, false, false, 1130⟩]),
    (1, [⟨0, 0, 0, false, false, 1131⟩]),
    (1, [⟨0, 0, 0, false, false, 1132⟩]),
    (1, [⟨0, 0, 0, false, false, 1133⟩]),
    (1, [⟨0, 0, 0, false, false, 1134⟩]),
    (1, [⟨0, 0, 0, false, false, 1135⟩]),
    (1, [⟨0, 0, 0, false, false, 1136⟩]),
    (1, [⟨0, 0, 0, false, false, 1137⟩]),
    (1, [⟨0, 0, 0, false, false, 1138⟩]),
    (1, [⟨0, 0, 0, false, false, 1139⟩]),
    (1, [⟨0, 0, 0, false, false, 1140⟩]),
    (1, [⟨0, 0, 0, false, false, 1141⟩]),
    (1, [⟨0, 0, 0, false, false, 1142⟩]),
    (1, [⟨0, 0, 0, false, false, 1143⟩]),
    (1, [⟨0, 0, 0, false, false, 1144⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1145⟩]),
    (1, [⟨0, 0, 0, false, false, 1146⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1147⟩]),
    (1, [⟨0, 0, 0, false, false, 1148⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1149⟩]),
    (1, [⟨0, 0, 0, false, false, 1150⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1151⟩]),
    (1, [⟨0, 0, 0, false, false, 1152⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1153⟩]),
    (1, [⟨0, 0, 0, false, false, 1154⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1155⟩]),
    (1, [⟨0, 0, 0, false, false, 1156⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1157⟩]),
    (1, [⟨0, 0, 0, false, false, 1158⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1159⟩]),
    (1, [⟨0, 0, 0, false, false, 1160⟩]),
    (1, [⟨0, 0, 0, false, false, 1161⟩]),
    (1, [⟨0, 0, 0, false, false, 1162⟩]),
    (1, [⟨0, 0, 0, false, false, 1163⟩]),
    (1, [⟨0, 0, 0, false, false, 1164⟩]),
    (1, [⟨0, 0, 0, false, false, 1165⟩]),
    (1, [⟨0, 0, 0, false, false, 1166⟩]),
    (1, [⟨0, 0, 0, false, false, 1167⟩]),
    (1, [⟨0, 0, 0, false, false, 1168⟩]),
    (1, [⟨0, 0, 0, false, false, 1169⟩]),
    (1, [⟨0, 0, 0, false, false, 1170⟩]),
    (1, [⟨0, 0, 0, false, false, 1171⟩]),
    (1, [⟨0, 0, 0, false, false, 1172⟩]),
    (1, [⟨0, 0, 0, false, false, 1173⟩]),
    (1, [⟨0, 0, 0, false, false, 1174⟩]),
    (1, [⟨0, 0, 0, false, false, 1175⟩]),
    (1, [⟨0, 0, 0, false, false, 1176⟩]),
    (1, [⟨0, 0, 0, false, false, 1177⟩]),
    (1, [⟨0, 0, 0, false, false, 1178⟩]),
    (1, [⟨0, 0, 0, false, false, 1179⟩]),
    (1, [⟨0, 0, 0, false, false, 1180⟩]),
    (1, [⟨0, 0, 0, false, false, 1181⟩]),
    (1, [⟨0, 0, 0, false, false, 1182⟩]),
    (1, [⟨0, 0, 0, false, false, 1183⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1184⟩]),
    (1, [⟨0, 0, 0, false, false, 1185⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1186⟩]),
    (1, [⟨0, 0, 0, false, false, 1187⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1188⟩]),
    (1, [⟨0, 0, 0, false, false, 1189⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1190⟩]),
    (1, [⟨0, 0, 0, false, false, 1191⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1192⟩]),
    (1, [⟨0, 0, 0, false, false, 1193⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1194⟩]),
    (1, [⟨0, 0, 0, false, false, 1195⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1196⟩]),
    (1, [⟨0, 0, 0, false, false, 1197⟩]),
    (1, [⟨5, 0, 0, false, true, 0⟩, ⟨0, 0, 0, false, false, 1198⟩]),
    (1, [⟨2, 0, 0, false, false, 0⟩, ⟨0, 0, 0, false, false, 1199⟩]),
    (1, [])]

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_sum_eq : sumProg (compileKernel (lowerHKernel multiWaveWmmaGemm128Rdna3HK)) = multiWaveWmmaGemm128Rdna3_sum := by decide +kernel

set_option maxRecDepth 32768 in
def multiWaveWmmaGemm128Rdna3_xinv : List (List XState) :=
  expandRle [(1, [⟨[], [], 0, false⟩]),
    (1, [⟨[], [true], 0, false⟩]),
    (1, [⟨[], [true, true], 0, false⟩]),
    (1, [⟨[], [true, true, true], 0, false⟩]),
    (1, [⟨[], [true, true, true, true], 0, false⟩]),
    (1, [⟨[], [true, true, true, true, true], 0, false⟩]),
    (3, [⟨[], [true, true, true, true, true, true], 0, false⟩]),
    (83, [⟨[], [], 0, false⟩]),
    (18, [⟨[true], [], 0, false⟩]),
    (14, [⟨[true, true], [], 0, false⟩]),
    (1, [⟨[true], [], 0, false⟩]),
    (2, [⟨[true], [false], 0, false⟩]),
    (13, [⟨[true], [], 0, false⟩]),
    (1, [⟨[], [], 0, false⟩]),
    (1, [⟨[], [false], 0, false⟩]),
    (23, [⟨[], [], 0, false⟩]),
    (21, [⟨[true], [], 0, false⟩]),
    (14, [⟨[true, true], [], 0, false⟩]),
    (16, [⟨[true, true], [false], 0, false⟩]),
    (14, [⟨[true, true], [false, false], 0, false⟩]),
    (16, [⟨[true, true], [false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false, false, false], 0, false⟩]),
    (14, [⟨[true, true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (1, [⟨[true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (2, [⟨[true], [false, false, false, false, false, false, false, false, false], 0, false⟩]),
    (13, [⟨[true], [], 0, false⟩]),
    (1, [⟨[], [], 0, false⟩]),
    (6, [⟨[], [false], 0, false⟩]),
    (14, [⟨[], [], 0, false⟩]),
    (17, [⟨[], [false], 0, false⟩]),
    (15, [⟨[], [false, false], 0, false⟩]),
    (17, [⟨[], [false, false, false], 0, false⟩]),
    (1, [⟨[], [false, false, false, false], 0, false⟩]),
    (3, [⟨[], [false, false], 0, false⟩]),
    (24, [⟨[], [], 0, false⟩]),
    (21, [⟨[true], [], 0, false⟩]),
    (14, [⟨[true, true], [], 0, false⟩]),
    (16, [⟨[true, true], [false], 0, false⟩]),
    (14, [⟨[true, true], [false, false], 0, false⟩]),
    (16, [⟨[true, true], [false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false], 0, false⟩]),
    (15, [⟨[true, true], [false, false, false, false, false, false], 0, false⟩]),
    (17, [⟨[true, true], [false, false, false, false, false, false, false], 0, false⟩]),
    (14, [⟨[true, true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (1, [⟨[true], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (2, [⟨[true], [false, false, false, false, false, false, false, false, false], 0, false⟩]),
    (13, [⟨[true], [], 0, false⟩]),
    (1, [⟨[], [], 0, false⟩]),
    (6, [⟨[], [false], 0, false⟩]),
    (14, [⟨[], [], 0, false⟩]),
    (17, [⟨[], [false], 0, false⟩]),
    (15, [⟨[], [false, false], 0, false⟩]),
    (17, [⟨[], [false, false, false], 0, false⟩]),
    (1, [⟨[], [false, false, false, false], 0, false⟩]),
    (3, [⟨[], [false, false], 0, false⟩]),
    (18, [⟨[], [], 0, false⟩]),
    (16, [⟨[], [false], 0, false⟩]),
    (14, [⟨[], [false, false], 0, false⟩]),
    (16, [⟨[], [false, false, false], 0, false⟩]),
    (15, [⟨[], [false, false, false, false], 0, false⟩]),
    (17, [⟨[], [false, false, false, false, false], 0, false⟩]),
    (15, [⟨[], [false, false, false, false, false, false], 0, false⟩]),
    (17, [⟨[], [false, false, false, false, false, false, false], 0, false⟩]),
    (1, [⟨[], [false, false, false, false, false, false, false, false], 0, false⟩]),
    (2, [⟨[], [false, false, false, false], 0, false⟩]),
    (18, [⟨[], [], 0, false⟩]),
    (17, [⟨[], [false], 0, false⟩]),
    (15, [⟨[], [false, false], 0, false⟩]),
    (17, [⟨[], [false, false, false], 0, false⟩]),
    (1, [⟨[], [false, false, false, false], 0, false⟩]),
    (3, [⟨[], [false, false], 0, false⟩]),
    (25, [⟨[], [], 0, false⟩]),
    (2, [⟨[], [], 1, false⟩]),
    (2, [⟨[], [], 2, false⟩]),
    (2, [⟨[], [], 3, false⟩]),
    (2, [⟨[], [], 4, false⟩]),
    (2, [⟨[], [], 5, false⟩]),
    (2, [⟨[], [], 6, false⟩]),
    (2, [⟨[], [], 7, false⟩]),
    (24, [⟨[], [], 8, false⟩]),
    (2, [⟨[], [], 9, false⟩]),
    (2, [⟨[], [], 10, false⟩]),
    (2, [⟨[], [], 11, false⟩]),
    (2, [⟨[], [], 12, false⟩]),
    (2, [⟨[], [], 13, false⟩]),
    (2, [⟨[], [], 14, false⟩]),
    (2, [⟨[], [], 15, false⟩]),
    (24, [⟨[], [], 16, false⟩]),
    (2, [⟨[], [], 17, false⟩]),
    (2, [⟨[], [], 18, false⟩]),
    (2, [⟨[], [], 19, false⟩]),
    (2, [⟨[], [], 20, false⟩]),
    (2, [⟨[], [], 21, false⟩]),
    (2, [⟨[], [], 22, false⟩]),
    (2, [⟨[], [], 23, false⟩]),
    (25, [⟨[], [], 24, false⟩]),
    (2, [⟨[], [], 25, false⟩]),
    (2, [⟨[], [], 26, false⟩]),
    (2, [⟨[], [], 27, false⟩]),
    (2, [⟨[], [], 28, false⟩]),
    (2, [⟨[], [], 29, false⟩]),
    (2, [⟨[], [], 30, false⟩]),
    (2, [⟨[], [], 31, false⟩]),
    (24, [⟨[], [], 32, false⟩]),
    (2, [⟨[], [], 33, false⟩]),
    (2, [⟨[], [], 34, false⟩]),
    (2, [⟨[], [], 35, false⟩]),
    (2, [⟨[], [], 36, false⟩]),
    (2, [⟨[], [], 37, false⟩]),
    (2, [⟨[], [], 38, false⟩]),
    (2, [⟨[], [], 39, false⟩]),
    (25, [⟨[], [], 40, false⟩]),
    (2, [⟨[], [], 41, false⟩]),
    (2, [⟨[], [], 42, false⟩]),
    (2, [⟨[], [], 43, false⟩]),
    (2, [⟨[], [], 44, false⟩]),
    (2, [⟨[], [], 45, false⟩]),
    (2, [⟨[], [], 46, false⟩]),
    (2, [⟨[], [], 47, false⟩]),
    (24, [⟨[], [], 48, false⟩]),
    (2, [⟨[], [], 49, false⟩]),
    (2, [⟨[], [], 50, false⟩]),
    (2, [⟨[], [], 51, false⟩]),
    (2, [⟨[], [], 52, false⟩]),
    (2, [⟨[], [], 53, false⟩]),
    (2, [⟨[], [], 54, false⟩]),
    (2, [⟨[], [], 55, false⟩]),
    (25, [⟨[], [], 56, false⟩]),
    (2, [⟨[], [], 57, false⟩]),
    (2, [⟨[], [], 58, false⟩]),
    (2, [⟨[], [], 59, false⟩]),
    (2, [⟨[], [], 60, false⟩]),
    (2, [⟨[], [], 61, false⟩]),
    (2, [⟨[], [], 62, false⟩]),
    (2, [⟨[], [], 63, false⟩]),
    (1, [⟨[], [], 64, false⟩]),
    (1, [⟨[], [], 0, false⟩])]

set_option maxRecDepth 32768 in
def multiWaveWmmaGemm128Rdna3_masks : List (List Bool) :=
  [expandRle [(151, true),
    (540, false),
    (1, true),
    (507, false)],
   expandRle [(301, true),
    (390, false),
    (1, true),
    (507, false)],
   expandRle [(451, true),
    (240, false),
    (1, true),
    (507, false)],
   expandRle [(601, true),
    (90, false),
    (1, true),
    (507, false)],
   expandRle [(751, true),
    (448, false)],
   expandRle [(901, true),
    (298, false)],
   expandRle [(1051, true),
    (148, false)]]

def multiWaveWmmaGemm128Rdna3_acc (i : Nat) : List (List XState) :=
  if i = 0 then xInitS multiWaveWmmaGemm128Rdna3_sum else if i = 8 then multiWaveWmmaGemm128Rdna3_xinv
  else maskInvS multiWaveWmmaGemm128Rdna3_xinv (multiWaveWmmaGemm128Rdna3_masks.getD (i - 1) [])

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_0 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (0 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 0) = multiWaveWmmaGemm128Rdna3_acc (0 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_1 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (1 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 1) = multiWaveWmmaGemm128Rdna3_acc (1 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_2 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (2 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 2) = multiWaveWmmaGemm128Rdna3_acc (2 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_3 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (3 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 3) = multiWaveWmmaGemm128Rdna3_acc (3 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_4 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (4 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 4) = multiWaveWmmaGemm128Rdna3_acc (4 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_5 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (5 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 5) = multiWaveWmmaGemm128Rdna3_acc (5 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_6 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (6 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 6) = multiWaveWmmaGemm128Rdna3_acc (6 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_pass_7 : ((multiWaveWmmaGemm128Rdna3_sum.zipIdx.drop (7 * 150)).take 150).foldl
    xIterFS (multiWaveWmmaGemm128Rdna3_acc 7) = multiWaveWmmaGemm128Rdna3_acc (7 + 1) := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_xIter : xIterS multiWaveWmmaGemm128Rdna3_sum (xInitS multiWaveWmmaGemm128Rdna3_sum) = multiWaveWmmaGemm128Rdna3_xinv := by
  rw [xIterS_of_chunks (S := multiWaveWmmaGemm128Rdna3_sum) 150 8 multiWaveWmmaGemm128Rdna3_acc rfl
    (fun i hi => match i, hi with
      | 0, _ => multiWaveWmmaGemm128Rdna3_pass_0
      | 1, _ => multiWaveWmmaGemm128Rdna3_pass_1
      | 2, _ => multiWaveWmmaGemm128Rdna3_pass_2
      | 3, _ => multiWaveWmmaGemm128Rdna3_pass_3
      | 4, _ => multiWaveWmmaGemm128Rdna3_pass_4
      | 5, _ => multiWaveWmmaGemm128Rdna3_pass_5
      | 6, _ => multiWaveWmmaGemm128Rdna3_pass_6
      | 7, _ => multiWaveWmmaGemm128Rdna3_pass_7
      | _ + 8, h => absurd h (by omega))
    (by decide +kernel)]
  rfl

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_0 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (0 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_1 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (1 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_2 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (2 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_3 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (3 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_4 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (4 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_5 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (5 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_6 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (6 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_check_7 : (((List.range multiWaveWmmaGemm128Rdna3_sum.length).drop (7 * 150)).take 150).all
    (xCheckFS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv) = true := by decide +kernel

set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_xCheck : xCheckS multiWaveWmmaGemm128Rdna3_sum multiWaveWmmaGemm128Rdna3_xinv = true :=
  xCheckS_of_chunks 150 8 (by decide +kernel)
    (fun i hi => match i, hi with
      | 0, _ => multiWaveWmmaGemm128Rdna3_check_0
      | 1, _ => multiWaveWmmaGemm128Rdna3_check_1
      | 2, _ => multiWaveWmmaGemm128Rdna3_check_2
      | 3, _ => multiWaveWmmaGemm128Rdna3_check_3
      | 4, _ => multiWaveWmmaGemm128Rdna3_check_4
      | 5, _ => multiWaveWmmaGemm128Rdna3_check_5
      | 6, _ => multiWaveWmmaGemm128Rdna3_check_6
      | 7, _ => multiWaveWmmaGemm128Rdna3_check_7
      | _ + 8, h => absurd h (by omega))
    (by decide +kernel)

set_option maxRecDepth 32768 in
/-- `crossCheck` for the compiled `multiWaveWmmaGemm128Rdna3HK`, from the summarized chunked pass and check. -/
theorem multiWaveWmmaGemm128Rdna3_crossCheck : crossCheck (compileKernel (lowerHKernel multiWaveWmmaGemm128Rdna3HK)) = true :=
  crossCheck_of_sum multiWaveWmmaGemm128Rdna3_sum_eq multiWaveWmmaGemm128Rdna3_xIter (by decide +kernel) multiWaveWmmaGemm128Rdna3_xCheck

end OpLean.High.CrossCertsU
