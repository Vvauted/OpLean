/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Grid.GridSound

/-!
# Pointer provenance: discharging footprint confinement on real binaries (`OpLean.Grid.PtrProv`)

Every emitted OpLean kernel addresses global memory as `s[k:k+1] + offset + zext(v[x])`, where the
pointer pair `s[k:k+1]` is loaded once by a prologue `s_load_dwordx2 s[k:k+1], s[0:1], o` from the
kernel-argument segment and never written again. `ptrProvCheck prog spec` checks this decidably:

* the straight-line prologue walk `preWalk` from `(0, 0)` (sequential positions and fall-through
  edges, no control flow, no barrier, no global memory access) loads every designated pair and ends
  at an `s_waitcnt … lgkmcnt(0)`;
* no instruction anywhere writes `s0`, `s1`, or a designated pair except that pair's own
  `s_load_dwordx2`;
* every `global_load` uses an *input* pair, every `global_store` an *output* pair, with an
  immediate offset below `2^31`; there are no buffer instructions.

`ptrProv_fpConfined` proves, by an invariant over **every state reachable by the free-running
in-flight machine** (`InflightFtExec`) from any launch state whose `s[0:1]` hold `b0, b1`, that every
pending global memory operation was issued with its pointer pair equal to the kernel-argument
value. Hence its HBM footprint lies in the 8 GiB window `InWin (ptrOf o)` above that pointer, and
`FpConfined O` holds for `O` the union of the output windows, provided the host places the input
windows disjoint from the output windows (`WindowsSeparated`). This is exactly the hypothesis
`hConf` of `inflightGrid_sound_of_confined`.
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.AMDGPU

variable [HwFp]

-- ===========================================================================
-- 1. The decidable check
-- ===========================================================================

/-- Designated pointer pairs `(k, o)`: `s[k:k+1]` is loaded from kernel-argument byte offset `o`;
input pairs are read by `global_load`, output pairs written by `global_store`. -/
structure PtrProvSpec where
  inPairs : List (Nat × Nat)
  outPairs : List (Nat × Nat)
  /-- Number of steps of the prologue walk. -/
  preLen : Nat
  deriving Repr, DecidableEq

def PtrProvSpec.pairs (sp : PtrProvSpec) : List (Nat × Nat) := sp.inPairs ++ sp.outPairs

/-- Next position of the straight-line prologue walk. -/
def preNext (prog : Cdna3Program) (p : CfgPos) : Option CfgPos :=
  match cfgInstrAt prog p with
  | some _ => some (p.1, p.2 + 1)
  | none => cfgFtNext prog p

/-- The prologue walk: `n` sequential / fall-through steps from `p`. -/
def preWalk (prog : Cdna3Program) : Nat → CfgPos → List CfgPos
  | 0, p => [p]
  | n + 1, p => p :: (match preNext prog p with
      | some q => preWalk prog n q
      | none => [])

/-- Instructions allowed strictly inside the prologue walk. -/
def preInstrOk : Cdna3Instr → Bool
  | .sBranch _ | .sCbranchScc0 _ | .sCbranchScc1 _ | .sEndpgm | .sBarrier
  | .globalLoad .. | .globalStore .. | .bufferLoad .. | .bufferStore .. | .bufferLoadLds .. => false
  | _ => true

/-- Per-instruction provenance check. -/
def instrProvOk (sp : PtrProvSpec) (ins : Cdna3Instr) : Bool :=
  !instrWritesSgpr ins 0 && !instrWritesSgpr ins 1 &&
  sp.pairs.all (fun ko => (!instrWritesSgpr ins ko.1 && !instrWritesSgpr ins (ko.1 + 1)) ||
    ins == .sLoad 2 ko.1 0 ko.2) &&
  (match ins with
   | .globalLoad _ _ _ s imm => sp.inPairs.any (fun ko => ko.1 == s) && decide (imm < 2 ^ 31)
   | .globalStore _ _ _ s imm => sp.outPairs.any (fun ko => ko.1 == s) && decide (imm < 2 ^ 31)
   | .bufferLoad .. | .bufferStore .. | .bufferLoadLds .. => false
   | _ => true)

def isWaitLgkm0 : Option Cdna3Instr → Bool
  | some (.sWaitcnt _ 0) => true
  | _ => false

/-- **The provenance check.** -/
def ptrProvCheck (prog : Cdna3Program) (sp : PtrProvSpec) : Bool :=
  let L := preWalk prog sp.preLen (0, 0)
  L.length == sp.preLen + 1 && decide L.Nodup &&
  isWaitLgkm0 ((L.getLast?).bind (cfgInstrAt prog)) &&
  L.dropLast.all (fun p => match cfgInstrAt prog p with
    | some ins => preInstrOk ins
    | none => true) &&
  sp.pairs.all (fun ko => L.dropLast.any (fun p => cfgInstrAt prog p == some (.sLoad 2 ko.1 0 ko.2))) &&
  prog.blocks.all (fun b => b.instrs.all (instrProvOk sp))

-- ===========================================================================
-- 2. Walk facts
-- ===========================================================================

omit [HwFp] in
theorem preWalk_zero (prog : Cdna3Program) (n : Nat) (p : CfgPos) :
    (preWalk prog n p)[0]? = some p := by
  cases n <;> rfl

omit [HwFp] in
theorem preWalk_succ (prog : Cdna3Program) :
    ∀ (n : Nat) (p : CfgPos) (i : Nat) (q : CfgPos), (preWalk prog n p)[i]? = some q →
      i + 1 < (preWalk prog n p).length → (preWalk prog n p)[i + 1]? = preNext prog q
  | 0, p, i, q, _, hl => by simp [preWalk] at hl
  | n + 1, p, 0, q, hq, hl => by
      simp only [preWalk, List.getElem?_cons_zero, Option.some.injEq] at hq
      subst hq
      simp only [preWalk, List.getElem?_cons_succ, List.length_cons] at hl ⊢
      cases hpn : preNext prog p with
      | none => simp [hpn] at hl
      | some q' => simp only [preWalk_zero]
  | n + 1, p, i + 1, q, hq, hl => by
      simp only [preWalk, List.getElem?_cons_succ, List.length_cons] at hq hl ⊢
      cases hpn : preNext prog p with
      | none => simp [hpn] at hq
      | some q' =>
          simp only [hpn] at hq hl ⊢
          exact preWalk_succ prog n q' i q hq (by omega)

omit [HwFp] in
theorem nodup_idx {L : List CfgPos} (hnd : L.Nodup) {i j : Nat} {q : CfgPos}
    (hi : L[i]? = some q) (hj : L[j]? = some q) : i = j := by
  rw [List.getElem?_eq_some_iff] at hi hj
  obtain ⟨hi, rfl⟩ := hi
  obtain ⟨hj, hq⟩ := hj
  exact (hnd.getElem_inj_iff).1 hq.symm

omit [HwFp] in
theorem instrs_all_of {prog : Cdna3Program} {f : Cdna3Instr → Bool}
    (h : prog.blocks.all (fun b => b.instrs.all f) = true) {p : CfgPos} {ins : Cdna3Instr}
    (hp : cfgInstrAt prog p = some ins) : f ins = true := by
  unfold cfgInstrAt at hp
  cases hb : prog.blocks[p.1]? with
  | none => rw [hb] at hp; cases hp
  | some blk =>
      rw [hb] at hp
      exact List.all_eq_true.1 (List.all_eq_true.1 h blk (List.mem_of_getElem? hb)) ins
        (List.mem_of_getElem? hp)

omit [HwFp] in
theorem cfgSucc_of_preInstrOk {ins : Cdna3Instr} (h : preInstrOk ins = true) (p : CfgPos)
    (b : Bool) : cfgSucc p ins b = some (p.1, p.2 + 1) := by
  cases ins <;> simp_all [preInstrOk, cfgSucc]

/-- The abstract facts extracted from `ptrProvCheck`. -/
structure ProvFacts (prog : Cdna3Program) (sp : PtrProvSpec) (L : List CfgPos) : Prop where
  start : L[0]? = some (0, 0)
  nodup : L.Nodup
  succ : ∀ i q, L[i]? = some q → i + 1 < L.length → L[i + 1]? = preNext prog q
  last : ∀ q, L[L.length - 1]? = some q → isWaitLgkm0 (cfgInstrAt prog q) = true
  pre : ∀ i q ins, i + 1 < L.length → L[i]? = some q → cfgInstrAt prog q = some ins →
    preInstrOk ins = true
  desig : ∀ k o, (k, o) ∈ sp.pairs → ∃ j, j + 1 < L.length ∧ ∃ q, L[j]? = some q ∧
    cfgInstrAt prog q = some (.sLoad 2 k 0 o)
  prov : ∀ p ins, cfgInstrAt prog p = some ins → instrProvOk sp ins = true

omit [HwFp] in
theorem provFacts_of_check {prog : Cdna3Program} {sp : PtrProvSpec}
    (h : ptrProvCheck prog sp = true) :
    ProvFacts prog sp (preWalk prog sp.preLen (0, 0)) := by
  simp only [ptrProvCheck, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hlen, hnd⟩, hlast⟩, hpre⟩, hdes⟩, hprov⟩ := h
  set L := preWalk prog sp.preLen (0, 0) with hL
  refine ⟨preWalk_zero _ _ _, hnd, fun i q hq hl => preWalk_succ prog _ _ i q hq hl,
    fun q hq => ?_, fun i q ins hi hq hins => ?_, fun k o hko => ?_,
    fun p ins hp => instrs_all_of hprov hp⟩
  · have hne : L ≠ [] := by intro h; rw [h] at hlen; simp at hlen
    have : L.getLast? = some q := by
      rw [List.getLast?_eq_getElem?]; exact hq
    rw [this] at hlast; exact hlast
  · have hmem : q ∈ L.dropLast := by
      rw [List.mem_iff_getElem?]
      refine ⟨i, ?_⟩
      rw [List.getElem?_dropLast]
      simp only [show i < L.length - 1 by omega, ↓reduceIte, hq]
    have := List.all_eq_true.1 hpre q hmem
    rw [hins] at this; exact this
  · obtain ⟨q, hq, hqi⟩ := List.any_eq_true.1 (List.all_eq_true.1 hdes (k, o) hko)
    rw [List.mem_iff_getElem?] at hq
    obtain ⟨j, hj⟩ := hq
    rw [List.getElem?_dropLast] at hj
    split at hj
    · exact ⟨j, by omega, q, hj, by simpa using hqi⟩
    · cases hj

-- ===========================================================================
-- 3. The invariant
-- ===========================================================================

def isGlobalMem : Cdna3Instr → Bool
  | .globalLoad .. | .globalStore .. => true
  | _ => false

section Inv

variable (prog : Cdna3Program) (sp : PtrProvSpec) (L : List CfgPos) (ka : Nat → BitVec 32)
  (b0 b1 : BitVec 32)

def provKb : Nat := (bvAddr64 b0 b1).toNat

def RegsBase {W : Nat} (r : BvWavePriv W) : Prop := r.sgprs 0 = b0 ∧ r.sgprs 1 = b1

def RegsOk {W : Nat} (r : BvWavePriv W) (k o : Nat) : Prop :=
  r.sgprs k = ka (provKb b0 b1 + o) ∧ r.sgprs (k + 1) = ka (provKb b0 b1 + o + 4)

def RegsPost {W : Nat} (r : BvWavePriv W) : Prop :=
  ∀ k o, (k, o) ∈ sp.pairs → RegsOk ka b0 b1 r k o

def PendDesig {W : Nat} (pend : List (InflightOp W)) (k o : Nat) : Prop :=
  ∃ e ∈ pend, e.ins = .sLoad 2 k 0 o

def RegsPre {W : Nat} (r : BvWavePriv W) (pend : List (InflightOp W)) (i : Nat) : Prop :=
  ∀ k o, (k, o) ∈ sp.pairs →
    (∃ j < i, ∃ q, L[j]? = some q ∧ cfgInstrAt prog q = some (.sLoad 2 k 0 o)) →
    RegsOk ka b0 b1 r k o ∨ PendDesig pend k o

def EntryInv {W : Nat} (e : InflightOp W) : Prop :=
  RegsBase b0 b1 e.issueRegs ∧ hwQueue? prog.arch e.ins = some e.queue ∧
  instrInflightWf prog.arch e.ins = true ∧ instrProvOk sp e.ins = true ∧
  (isGlobalMem e.ins = true → RegsPost sp ka b0 b1 e.issueRegs) ∧
  (∀ k o v, (k, o) ∈ sp.pairs → e.ins = .sLoad 2 k 0 o → e.result = some v →
    v.sgprs k = ka (provKb b0 b1 + o) ∧ v.sgprs (k + 1) = ka (provKb b0 b1 + o + 4))

/-- Per-wave part of the invariant. -/
def WaveProv {W : Nat} (r : BvWavePriv W) (pos : Option CfgPos) (pend : List (InflightOp W)) :
    Prop :=
  RegsBase b0 b1 r ∧ (∀ e ∈ pend, EntryInv prog sp ka b0 b1 e) ∧
  (∀ p i, pos = some p → L[i]? = some p → RegsPre prog sp L ka b0 b1 r pend i) ∧
  ((pos = none ∨ ∃ p, pos = some p ∧ p ∉ L) → RegsPost sp ka b0 b1 r)

/-- The invariant of a workgroup state. -/
def ProvInv {NW W : Nat} (s : InflightState NW W) : Prop :=
  s.wg.kernarg = ka ∧ ∀ w, WaveProv prog sp L ka b0 b1 (s.wg.waves w) (s.pos w) (s.pend w)

end Inv

section InvProof

variable {prog : Cdna3Program} {sp : PtrProvSpec} {L : List CfgPos} {ka : Nat → BitVec 32}
  {b0 b1 : BitVec 32} {W : Nat}

omit [HwFp] in
theorem regsPre_of_post {r : BvWavePriv W} {pend : List (InflightOp W)} {i : Nat}
    (h : RegsPost sp ka b0 b1 r) : RegsPre prog sp L ka b0 b1 r pend i :=
  fun k o hko _ => Or.inl (h k o hko)

omit [HwFp] in
/-- From a post-prologue wave, any new position is fine. -/
theorem posOk_of_post {r : BvWavePriv W} {pend : List (InflightOp W)} (pos : Option CfgPos)
    (h : RegsPost sp ka b0 b1 r) :
    (∀ p i, pos = some p → L[i]? = some p → RegsPre prog sp L ka b0 b1 r pend i) ∧
    ((pos = none ∨ ∃ p, pos = some p ∧ p ∉ L) → RegsPost sp ka b0 b1 r) :=
  ⟨fun _ _ _ _ => regsPre_of_post h, fun _ => h⟩

omit [HwFp] in
/-- Advancing along the prologue walk from index `i` (not the last) to `i + 1`. -/
theorem posOk_advance (hF : ProvFacts prog sp L) {r r' : BvWavePriv W}
    {pend pend' : List (InflightOp W)} {p : CfgPos} {i : Nat}
    (hi : L[i]? = some p) (hlt : i + 1 < L.length)
    (hpre : RegsPre prog sp L ka b0 b1 r pend i)
    (hok : ∀ k o, (k, o) ∈ sp.pairs → RegsOk ka b0 b1 r k o ∨ PendDesig pend k o →
      RegsOk ka b0 b1 r' k o ∨ PendDesig pend' k o)
    (hnew : ∀ k o, (k, o) ∈ sp.pairs → cfgInstrAt prog p = some (.sLoad 2 k 0 o) →
      RegsOk ka b0 b1 r' k o ∨ PendDesig pend' k o) :
    (∀ p' i', preNext prog p = some p' → L[i']? = some p' → RegsPre prog sp L ka b0 b1 r' pend' i') ∧
    (∀ p', preNext prog p = some p' → p' ∈ L) := by
  have hsucc := hF.succ i p hi hlt
  refine ⟨fun p' i' hp' hi' => ?_, fun p' hp' => ?_⟩
  · rw [hp'] at hsucc
    have := nodup_idx hF.nodup hsucc hi'
    subst this
    intro k o hko ⟨j, hj, q, hq, hqi⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    · exact hok k o hko (hpre k o hko ⟨j, hj, q, hq, hqi⟩)
    · rw [hi] at hq; cases hq
      exact hnew k o hko hqi
  · rw [hp'] at hsucc
    exact List.mem_of_getElem? hsucc

omit [HwFp] in
theorem last_idx_of_mem (hF : ProvFacts prog sp L) {p : CfgPos} {i : Nat} (hi : L[i]? = some p) :
    i + 1 < L.length ∨ (i = L.length - 1) := by
  have := (List.getElem?_eq_some_iff.1 hi).1
  omega

omit [HwFp] in
theorem not_last_of_noWait (hF : ProvFacts prog sp L) {p : CfgPos} {i : Nat} (hi : L[i]? = some p)
    (hw : isWaitLgkm0 (cfgInstrAt prog p) = false) : i + 1 < L.length := by
  rcases last_idx_of_mem hF hi with h | rfl
  · exact h
  · rw [hF.last p hi] at hw; cases hw

omit [HwFp] in
theorem designated_queue {ar : String} {k o : Nat} {q : MemQueue}
    (h : hwQueue? ar (.sLoad 2 k 0 o) = some q) : q = .lgkm := by
  simp [hwQueue?] at h; exact h.symm

omit [HwFp] in
theorem instrProvOk_sgpr {ins : Cdna3Instr} (h : instrProvOk sp ins = true) {k o : Nat}
    (hko : (k, o) ∈ sp.pairs) :
    (instrWritesSgpr ins k = false ∧ instrWritesSgpr ins (k + 1) = false) ∨
      ins = .sLoad 2 k 0 o := by
  simp only [instrProvOk, Bool.and_eq_true, Bool.not_eq_true'] at h
  have := List.all_eq_true.1 h.1.2 (k, o) hko
  simp only [Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at this
  exact this

omit [HwFp] in
theorem instrProvOk_base {ins : Cdna3Instr} (h : instrProvOk sp ins = true) :
    instrWritesSgpr ins 0 = false ∧ instrWritesSgpr ins 1 = false := by
  simp only [instrProvOk, Bool.and_eq_true, Bool.not_eq_true'] at h
  exact ⟨h.1.1.1, h.1.1.2⟩

theorem sLoad2_sgprs {V : BvWaveState W} (k o : Nat) :
    (execBvInstr (.sLoad 2 k 0 o) V).sgprs k =
        V.kernarg ((bvAddr64 (V.sgprs 0) (V.sgprs 1)).toNat + o) ∧
      (execBvInstr (.sLoad 2 k 0 o) V).sgprs (k + 1) =
        V.kernarg ((bvAddr64 (V.sgprs 0) (V.sgprs 1)).toNat + o + 4) := by
  simp [execBvInstr, bvLoadKernargs, List.range_succ, bvSetIdx]

omit [HwFp] in
/-- Position bookkeeping for a step of one wave from `p` to `pos'`. -/
theorem wavePos_step (hF : ProvFacts prog sp L) {r r' : BvWavePriv W}
    {pend pend' : List (InflightOp W)} {p : CfgPos} {pos' : Option CfgPos}
    (hpre : ∀ i, L[i]? = some p → RegsPre prog sp L ka b0 b1 r pend i)
    (hpost : p ∉ L → RegsPost sp ka b0 b1 r)
    (hregs : ∀ k o, (k, o) ∈ sp.pairs → RegsOk ka b0 b1 r k o → RegsOk ka b0 b1 r' k o)
    (hok : ∀ k o, (k, o) ∈ sp.pairs → PendDesig pend k o →
      RegsOk ka b0 b1 r' k o ∨ PendDesig pend' k o)
    (hnew : ∀ k o, (k, o) ∈ sp.pairs → cfgInstrAt prog p = some (.sLoad 2 k 0 o) →
      RegsOk ka b0 b1 r' k o ∨ PendDesig pend' k o)
    (hseq : ∀ i, L[i]? = some p → i + 1 < L.length → pos' = preNext prog p)
    (hlast : ∀ i, L[i]? = some p → i = L.length - 1 → RegsPost sp ka b0 b1 r') :
    (∀ p' i', pos' = some p' → L[i']? = some p' → RegsPre prog sp L ka b0 b1 r' pend' i') ∧
    ((pos' = none ∨ ∃ p', pos' = some p' ∧ p' ∉ L) → RegsPost sp ka b0 b1 r') := by
  by_cases hpL : p ∈ L
  · obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 hpL
    rcases last_idx_of_mem hF hi with hlt | hl
    · have hpos := hseq i hi hlt
      subst hpos
      obtain ⟨h1, h2⟩ := posOk_advance hF hi hlt (hpre i hi)
        (fun k o hko h => h.elim (fun h => Or.inl (hregs k o hko h)) (hok k o hko)) hnew
      refine ⟨fun p' i' hp' hi' => h1 p' i' hp' hi', fun h => ?_⟩
      exfalso
      rcases h with h | ⟨p', hp', hn⟩
      · have := hF.succ i p hi hlt
        rw [h] at this
        exact absurd this (by simp [List.getElem?_eq_getElem hlt])
      · exact hn (h2 p' hp')
    · exact posOk_of_post pos' (hlast i hi hl)
  · exact posOk_of_post pos' (fun k o hko => hregs k o hko (hpost hpL k o hko))

omit [HwFp] in
/-- Position bookkeeping when a wave does not move. -/
theorem wavePos_same {r r' : BvWavePriv W} {pend pend' : List (InflightOp W)} {pos : Option CfgPos}
    (hregs : ∀ k o, (k, o) ∈ sp.pairs → RegsOk ka b0 b1 r k o → RegsOk ka b0 b1 r' k o)
    (hok : ∀ k o, (k, o) ∈ sp.pairs → PendDesig pend k o →
      RegsOk ka b0 b1 r' k o ∨ PendDesig pend' k o)
    (h1 : ∀ p i, pos = some p → L[i]? = some p → RegsPre prog sp L ka b0 b1 r pend i)
    (h2 : (pos = none ∨ ∃ p, pos = some p ∧ p ∉ L) → RegsPost sp ka b0 b1 r) :
    (∀ p i, pos = some p → L[i]? = some p → RegsPre prog sp L ka b0 b1 r' pend' i) ∧
    ((pos = none ∨ ∃ p, pos = some p ∧ p ∉ L) → RegsPost sp ka b0 b1 r') :=
  ⟨fun p i hp hi k o hko hj => (h1 p i hp hi k o hko hj).elim
      (fun h => Or.inl (hregs k o hko h)) (hok k o hko),
   fun h k o hko => hregs k o hko (h2 h k o hko)⟩

omit [HwFp] in
theorem queueCount_pos {e : InflightOp W} {pend : List (InflightOp W)} (he : e ∈ pend)
    {q : MemQueue} (hq : e.queue = q) : 0 < queueCount q pend := by
  unfold queueCount
  exact List.length_pos_of_mem (List.mem_filter.2 ⟨he, by simp [hq]⟩)

omit [HwFp] in
theorem mem_set_ins {pend : List (InflightOp W)} {i : Nat} {e e' : InflightOp W}
    (hget : pend[i]? = some e) (hins : e'.ins = e.ins) {x : InflightOp W} (hx : x ∈ pend) :
    ∃ y ∈ pend.set i e', y.ins = x.ins := by
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hx
  by_cases hji : j = i
  · subst hji; rw [hget] at hj; cases hj
    refine ⟨e', ?_, hins⟩
    exact List.mem_of_getElem? (i := j) (by
      rw [List.getElem?_set_self]; exact (List.getElem?_eq_some_iff.1 hget).1)
  · refine ⟨x, List.mem_of_getElem? (i := j) ?_, rfl⟩
    rw [List.getElem?_set_ne (Ne.symm hji)]; exact hj

/-- **One-step preservation of the provenance invariant.** -/
theorem provInv_step (hF : ProvFacts prog sp L)
    (hWf : ∀ p ins, cfgInstrAt prog p = some ins → instrInflightWf prog.arch ins = true)
    {NW : Nat} {s s' : InflightState NW W} (hI : ProvInv prog sp L ka b0 b1 s)
    (hst : InflightFtStep prog s s') : ProvInv prog sp L ka b0 b1 s' := by
  obtain ⟨hka, hW⟩ := hI
  cases hst with
  | exec w p ins hp hi hq hs =>
      refine ⟨hka, fun u => ?_⟩
      by_cases hu : u = w
      · subst hu
        obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        have hprov := hF.prov p ins hi
        have hframe : ∀ x, instrWritesSgpr ins x = false →
            (privOfWaveState (execBvInstr ins (waveView s.wg u))).sgprs x =
              (s.wg.waves u).sgprs x := fun x hx => execBvInstr_sgprs_frame ins _ x hx
        have hregs : ∀ k o, (k, o) ∈ sp.pairs → RegsOk ka b0 b1 (s.wg.waves u) k o →
            RegsOk ka b0 b1 (privOfWaveState (execBvInstr ins (waveView s.wg u))) k o := by
          intro k o hko hok
          rcases instrProvOk_sgpr hprov hko with ⟨h1, h2⟩ | heq
          · exact ⟨(hframe k h1).trans hok.1, (hframe (k + 1) h2).trans hok.2⟩
          · subst heq; simp [hwQueue?] at hq
        have hbase := instrProvOk_base hprov
        simp only [applyWaveResult, updWave, ↓reduceIte]
        refine ⟨⟨(hframe 0 hbase.1).trans hb.1, (hframe 1 hbase.2).trans hb.2⟩, hent, ?_⟩
        have := wavePos_step (pend' := s.pend u) (pos' := cfgSucc p ins
            (execBvInstr ins (waveView s.wg u)).scc) hF
          (fun i hi' => hpre p i hp hi') (fun hn => hpost (Or.inr ⟨p, hp, hn⟩)) hregs
          (fun _ _ _ h => Or.inr h)
          (fun k o _ h => by rw [hi] at h; cases h; simp [hwQueue?] at hq)
          (fun i hi' hlt => by
            rw [cfgSucc_of_preInstrOk (hF.pre i p ins hlt hi' hi)]
            simp [preNext, hi])
          (fun i hi' hl => by
            have := hF.last p (hl ▸ hi')
            rw [hi] at this
            cases ins <;> simp_all [isWaitLgkm0, isSyncInstr])
        exact this
      · obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [applyWaveResult, updWave, hu, ↓reduceIte]
        exact ⟨hb, hent, hpre, hpost⟩
  | issue w p ins q hp hi hq =>
      refine ⟨hka, fun u => ?_⟩
      by_cases hu : u = w
      · subst hu
        obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        have hprov := hF.prov p ins hi
        simp only [updWave, ↓reduceIte]
        have hglob : isGlobalMem ins = true → RegsPost sp ka b0 b1 (s.wg.waves u) := by
          intro hg
          refine hpost (Or.inr ⟨p, hp, fun hpL => ?_⟩)
          obtain ⟨i, hi'⟩ := List.mem_iff_getElem?.1 hpL
          rcases last_idx_of_mem hF hi' with hlt | hl
          · have := hF.pre i p ins hlt hi' hi
            cases ins <;> simp_all [isGlobalMem, preInstrOk]
          · have := hF.last p (hl ▸ hi')
            rw [hi] at this
            cases ins <;> simp_all [isGlobalMem, isWaitLgkm0]
        refine ⟨hb, fun e he => ?_, ?_⟩
        · rcases List.mem_append.1 he with he | he
          · exact hent e he
          · simp only [List.mem_singleton] at he
            subst he
            exact ⟨hb, hq, hWf p ins hi, hprov, hglob, fun _ _ _ _ _ h => by cases h⟩
        · exact wavePos_step hF
            (fun i hi' => hpre p i hp hi') (fun hn => hpost (Or.inr ⟨p, hp, hn⟩))
            (fun _ _ _ h => h)
            (fun k o _ ⟨e, he, hei⟩ => Or.inr ⟨e, List.mem_append_left _ he, hei⟩)
            (fun k o _ h => by
              rw [hi] at h; cases h
              exact Or.inr ⟨_, List.mem_append_right _ (List.mem_singleton_self _), rfl⟩)
            (fun i hi' hlt => by
              rw [cfgSucc_of_preInstrOk (hF.pre i p ins hlt hi' hi)]
              simp [preNext, hi])
            (fun i hi' hl => by
              have := hF.last p (hl ▸ hi')
              rw [hi] at this
              cases ins <;> simp_all [isWaitLgkm0, hwQueue?])
      · obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, hu, ↓reduceIte]
        exact ⟨hb, hent, hpre, hpost⟩
  | waitcnt w p vm lgkm hp hi h1 h2 =>
      refine ⟨hka, fun u => ?_⟩
      by_cases hu : u = w
      · subst hu
        obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, ↓reduceIte]
        refine ⟨hb, hent, wavePos_step hF
          (fun i hi' => hpre p i hp hi') (fun hn => hpost (Or.inr ⟨p, hp, hn⟩))
          (fun _ _ _ h => h) (fun _ _ _ h => Or.inr h)
          (fun k o _ h => by rw [hi] at h; cases h)
          (fun i hi' hlt => by simp [preNext, hi])
          (fun i hi' hl k o hko => ?_)⟩
        have hlg : lgkm = 0 := by
          have := hF.last p (hl ▸ hi')
          rw [hi] at this
          cases lgkm with
          | zero => rfl
          | succ n => simp [isWaitLgkm0] at this
        subst hlg
        obtain ⟨j, hj, q', hq', hqi⟩ := hF.desig k o hko
        rcases hpre p i hp hi' k o hko ⟨j, by omega, q', hq', hqi⟩ with h | ⟨e, he, hei⟩
        · exact h
        · exfalso
          have hq := (hent e he).2.1
          rw [hei] at hq
          have := queueCount_pos he (designated_queue hq)
          omega
      · obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, hu, ↓reduceIte]
        exact ⟨hb, hent, hpre, hpost⟩
  | waitVs w p k hp hi h1 =>
      refine ⟨hka, fun u => ?_⟩
      by_cases hu : u = w
      · subst hu
        obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, ↓reduceIte]
        refine ⟨hb, hent, wavePos_step hF
          (fun i hi' => hpre p i hp hi') (fun hn => hpost (Or.inr ⟨p, hp, hn⟩))
          (fun _ _ _ h => h) (fun _ _ _ h => Or.inr h)
          (fun k o _ h => by rw [hi] at h; cases h)
          (fun i hi' hlt => by simp [preNext, hi])
          (fun i hi' hl => ?_)⟩
        have := hF.last p (hl ▸ hi')
        rw [hi] at this
        simp [isWaitLgkm0] at this
      · obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, hu, ↓reduceIte]
        exact ⟨hb, hent, hpre, hpost⟩
  | perform w i e hget hok =>
      refine ⟨hka, fun u => ?_⟩
      by_cases hu : u = w
      · subst hu
        obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, ↓reduceIte]
        have heI := hent e (List.mem_of_getElem? hget)
        refine ⟨hb, fun x hx => ?_, wavePos_same (fun _ _ _ h => h)
          (fun k o _ ⟨y, hy, hyi⟩ => by
            obtain ⟨z, hz, hzi⟩ := mem_set_ins
              (e' := { e with result := some (e.perform s.wg (s.wg.waves u)) }) hget rfl hy
            exact Or.inr ⟨z, hz, hzi.trans hyi⟩) hpre hpost⟩
        rcases List.mem_or_eq_of_mem_set hx with hx | rfl
        · exact hent x hx
        · obtain ⟨h1, h2, h3, h4, h5, _⟩ := heI
          refine ⟨h1, h2, h3, h4, h5, fun k o v hko hins hres => ?_⟩
          simp only [Option.some.injEq] at hres
          subst hres
          have hinsE : e.ins = .sLoad 2 k 0 o := hins
          have hop : e.operandRegs (s.wg.waves u) = e.issueRegs := by
            simp [InflightOp.operandRegs, hinsE, readsRegsAtPerform]
          show (execBvInstr e.ins (wgViewWith s.wg (e.operandRegs (s.wg.waves u)))).sgprs k = _ ∧
            (execBvInstr e.ins (wgViewWith s.wg (e.operandRegs (s.wg.waves u)))).sgprs (k + 1) = _
          rw [hinsE, hop]
          obtain ⟨e1, e2⟩ := sLoad2_sgprs (V := wgViewWith s.wg e.issueRegs) k o
          rw [e1, e2]
          simp [wgViewWith, hka, h1.1, h1.2, provKb]
      · obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, hu, ↓reduceIte]
        exact ⟨hb, hent, hpre, hpost⟩
  | retire w i e v hget hres hro =>
      refine ⟨hka, fun u => ?_⟩
      by_cases hu : u = w
      · subst hu
        obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, ↓reduceIte]
        have hmem := List.mem_of_getElem? hget
        obtain ⟨heb, heq, hewf, heprov, _, hedes⟩ := hent e hmem
        have hsg := retireRegs_sgprs heq hewf (s.wg.waves u) v
        have hbase := instrProvOk_base heprov
        have hregs : ∀ k o, (k, o) ∈ sp.pairs → RegsOk ka b0 b1 (s.wg.waves u) k o →
            RegsOk ka b0 b1 (retireRegs e.ins (s.wg.waves u) v) k o := by
          intro k o hko hok
          rcases instrProvOk_sgpr heprov hko with ⟨h1, h2⟩ | heI
          · unfold RegsOk; rw [hsg, hsg, h1, h2]; exact ⟨hok.1, hok.2⟩
          · have := hedes k o v hko heI hres
            unfold RegsOk; rw [hsg, hsg]
            simp only [heI, instrWritesSgpr, decide_true, Bool.and_self, ↓reduceIte,
              show k < k + 2 by omega, show k ≤ k + 1 by omega, show k + 1 < k + 2 by omega,
              Nat.le_refl]
            exact this
        refine ⟨⟨by rw [hsg, hbase.1]; exact hb.1, by rw [hsg, hbase.2]; exact hb.2⟩,
          fun x hx => hent x (List.mem_of_mem_eraseIdx hx), wavePos_same hregs ?_ hpre hpost⟩
        intro k o hko ⟨y, hy, hyi⟩
        obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hy
        by_cases hji : j = i
        · subst hji; rw [hget] at hj; cases hj
          left
          have := hedes k o v hko hyi hres
          rw [RegsOk, hsg, hsg]
          simp only [hyi, instrWritesSgpr, decide_true, Bool.and_self, ↓reduceIte,
            show k < k + 2 by omega, show k ≤ k + 1 by omega, show k + 1 < k + 2 by omega,
            Nat.le_refl]
          exact this
        · right
          exact ⟨y, (List.mem_eraseIdx_iff_getElem?).2 ⟨j, hji, hj⟩, hyi⟩
      · obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, hu, ↓reduceIte]
        exact ⟨hb, hent, hpre, hpost⟩
  | fallThrough w p hp hi =>
      refine ⟨hka, fun u => ?_⟩
      by_cases hu : u = w
      · subst hu
        obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, ↓reduceIte]
        refine ⟨hb, hent, wavePos_step hF
          (fun i hi' => hpre p i hp hi') (fun hn => hpost (Or.inr ⟨p, hp, hn⟩))
          (fun _ _ _ h => h) (fun _ _ _ h => Or.inr h)
          (fun k o _ h => by rw [hi] at h; cases h)
          (fun i hi' hlt => by simp [preNext, hi])
          (fun i hi' hl => ?_)⟩
        have := hF.last p (hl ▸ hi')
        rw [hi] at this
        simp [isWaitLgkm0] at this
      · obtain ⟨hb, hent, hpre, hpost⟩ := hW u
        simp only [updWave, hu, ↓reduceIte]
        exact ⟨hb, hent, hpre, hpost⟩
  | «barrier» hall hex =>
      refine ⟨hka, fun u => ?_⟩
      obtain ⟨hb, hent, hpre, hpost⟩ := hW u
      refine ⟨hb, hent, ?_⟩
      dsimp only
      cases hpu : s.pos u with
      | none =>
          exact posOk_of_post _ (hpost (Or.inl hpu))
      | some p =>
          have hbar := hall u p hpu
          exact wavePos_step hF
            (fun i hi' => hpre p i hpu hi') (fun hn => hpost (Or.inr ⟨p, hpu, hn⟩))
            (fun _ _ _ h => h) (fun _ _ _ h => Or.inr h)
            (fun k o _ h => by rw [hbar] at h; cases h)
            (fun i hi' hlt => by
              have := hF.pre i p .sBarrier hlt hi' hbar
              simp [preInstrOk] at this)
            (fun i hi' hl => by
              have := hF.last p (hl ▸ hi')
              rw [hbar] at this
              simp [isWaitLgkm0] at this)

theorem provInv_exec (hF : ProvFacts prog sp L)
    (hWf : ∀ p ins, cfgInstrAt prog p = some ins → instrInflightWf prog.arch ins = true)
    {NW : Nat} {s s' : InflightState NW W} (hex : InflightFtExec prog s s') :
    ProvInv prog sp L ka b0 b1 s → ProvInv prog sp L ka b0 b1 s' := by
  induction hex with
  | refl => exact id
  | step hst _ ih => exact fun h => ih (provInv_step hF hWf h hst)

omit [HwFp] in
theorem provInv_init (hF : ProvFacts prog sp L) {NW : Nat} (st₀ : BvWorkgroupState NW W)
    (hka : st₀.kernarg = ka) (hbase : ∀ w, (st₀.waves w).sgprs 0 = b0 ∧ (st₀.waves w).sgprs 1 = b1) :
    ProvInv prog sp L ka b0 b1 (inflightInit st₀) := by
  refine ⟨hka, fun w => ⟨hbase w, fun e he => by simp [inflightInit] at he, ?_, ?_⟩⟩
  · intro p i hp hi
    simp only [inflightInit, Option.some.injEq] at hp
    subst hp
    have := nodup_idx hF.nodup hi hF.start
    subst this
    intro k o _ ⟨j, hj, _⟩
    exact absurd hj (Nat.not_lt_zero _)
  · intro h
    exfalso
    rcases h with h | ⟨p, hp, hn⟩
    · simp [inflightInit] at h
    · simp only [inflightInit, Option.some.injEq] at hp
      subst hp
      exact hn (List.mem_of_getElem? hF.start)

end InvProof

-- ===========================================================================
-- 4. Footprint confinement
-- ===========================================================================

/-- Address `a` lies in the 8 GiB window above `b`. -/
def InWin (b a : BitVec 64) : Prop := (a - b).toNat < 2 ^ 33

/-- The pointer loaded from kernel-argument byte offset `o` (kernel-argument base `kb`). -/
def provPtr (ka : Nat → BitVec 32) (kb o : Nat) : BitVec 64 := bvAddr64 (ka (kb + o)) (ka (kb + o + 4))

/-- Union of the output windows. -/
def OutRegion (sp : PtrProvSpec) (ka : Nat → BitVec 32) (kb : Nat) (a : BitVec 64) : Prop :=
  ∃ k o, (k, o) ∈ sp.outPairs ∧ InWin (provPtr ka kb o) a

/-- Host placement: every input window is disjoint from every output window. -/
def WindowsSeparated (sp : PtrProvSpec) (ka : Nat → BitVec 32) (kb : Nat) : Prop :=
  ∀ k o k' o', (k, o) ∈ sp.inPairs → (k', o') ∈ sp.outPairs → ∀ a,
    InWin (provPtr ka kb o) a → ¬ InWin (provPtr ka kb o') a

omit [HwFp] in
theorem inWin_addr (b : BitVec 64) {imm : Nat} (hoff : imm < 2 ^ 31) (x : BitVec 32) {d : Nat}
    (hd : d < 4) : InWin b (b + BitVec.ofNat 64 imm + x.zeroExtend 64 + BitVec.ofNat 64 (4 * d)) := by
  unfold InWin
  have hx := x.isLt
  have : b + BitVec.ofNat 64 imm + x.zeroExtend 64 + BitVec.ofNat 64 (4 * d) - b =
      BitVec.ofNat 64 (imm + x.toNat + 4 * d) := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_sub, BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_setWidth]
    omega
  rw [this, BitVec.toNat_ofNat]
  omega

omit [HwFp] in
theorem dwords_le_four (w : GWidth) : w.dwords ≤ 4 := by
  cases w <;> decide

omit [HwFp] in
theorem instrFp_hbm_empty {W : Nat} {ins : Cdna3Instr} (hg : isGlobalMem ins = false)
    (hb : ∀ (sp : PtrProvSpec), instrProvOk sp ins = true → True) (sp : PtrProvSpec)
    (hp : instrProvOk sp ins = true) (p : BvWavePriv W) :
    (∀ a, ¬ (instrFp ins p).hbmR a) ∧ (∀ a, ¬ (instrFp ins p).hbmW a) := by
  cases ins <;> simp_all [isGlobalMem, instrFp, MemFp.empty, instrProvOk]

/-- **Pointer provenance gives footprint confinement** at every state reachable in isolation. -/
theorem ptrProv_fpConfined {prog : Cdna3Program} {sp : PtrProvSpec}
    (hchk : ptrProvCheck prog sp = true)
    (hWf : ∀ p ins, cfgInstrAt prog p = some ins → instrInflightWf prog.arch ins = true)
    {NW W : Nat} (st₀ : BvWorkgroupState NW W) {ka : Nat → BitVec 32} {b0 b1 : BitVec 32}
    (hka : st₀.kernarg = ka)
    (hbase : ∀ w, (st₀.waves w).sgprs 0 = b0 ∧ (st₀.waves w).sgprs 1 = b1)
    (hsep : WindowsSeparated sp ka (provKb b0 b1)) :
    ∀ s, InflightFtExec prog (inflightInit st₀) s →
      FpConfined (OutRegion sp ka (provKb b0 b1)) s := by
  intro s hex w e he hres
  have hF := provFacts_of_check hchk
  obtain ⟨_, hW⟩ := provInv_exec hF hWf hex (provInv_init hF st₀ hka hbase)
  obtain ⟨_, hent, _, _⟩ := hW w
  obtain ⟨heb, _, _, heprov, heglob, _⟩ := hent e he
  have hop : ∀ c : BvWavePriv W, isGlobalMem e.ins = true → e.operandRegs c = e.issueRegs := by
    intro c hg
    unfold InflightOp.operandRegs
    cases hi : e.ins <;> simp_all [isGlobalMem, readsRegsAtPerform]
  cases hins : isGlobalMem e.ins with
  | false =>
      obtain ⟨hR, hW'⟩ := instrFp_hbm_empty hins (fun _ _ => trivial) sp heprov
        (e.operandRegs (s.wg.waves w))
      exact ⟨fun a ha => absurd ha (hR a), fun a ha => absurd ha (hW' a)⟩
  | true =>
      have hpost := heglob hins
      have hfp : e.fp (s.wg.waves w) = instrFp e.ins e.issueRegs := by
        simp only [InflightOp.fp, hop _ hins]
      rw [hfp]
      cases hi : e.ins
      case globalLoad wdt vd va sa imm =>
          rw [hi] at heprov
          simp only [instrProvOk, Bool.and_eq_true, List.any_eq_true, beq_iff_eq,
            decide_eq_true_eq] at heprov
          obtain ⟨_, ⟨⟨k, o⟩, hko, rfl⟩, hoff⟩ := heprov
          have hok := hpost k o (List.mem_append_left _ hko)
          refine ⟨fun a ha => ?_, fun a ha => ?_⟩
          · obtain ⟨l, d, hd, rfl⟩ := ha
            rw [hok.1, hok.2]
            intro ⟨k', o', hko', hw⟩
            exact hsep k o k' o' hko hko' _
              (inWin_addr _ hoff _ (Nat.lt_of_lt_of_le hd (dwords_le_four wdt))) hw
          · exact absurd ha (by simp [instrFp, MemFp.empty])
      case globalStore wdt vs va sa imm =>
          rw [hi] at heprov
          simp only [instrProvOk, Bool.and_eq_true, List.any_eq_true, beq_iff_eq,
            decide_eq_true_eq] at heprov
          obtain ⟨_, ⟨⟨k, o⟩, hko, rfl⟩, hoff⟩ := heprov
          have hok := hpost k o (List.mem_append_right _ hko)
          refine ⟨fun a ha => absurd ha (by simp [instrFp, MemFp.empty]), fun a ha => ?_⟩
          obtain ⟨l, d, hd, rfl⟩ := ha
          rw [hok.1, hok.2]
          exact ⟨k, o, hko, inWin_addr _ hoff _ (Nat.lt_of_lt_of_le hd (dwords_le_four wdt))⟩
      all_goals (rw [hi] at hins; simp [isGlobalMem] at hins)

end OpLean.Grid
