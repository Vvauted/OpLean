/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightCross

/-!
# WGP-Mode L0 Coherence: a Decidable Hardware Condition (`OpLean.Lang.InflightWgp`)

The emitted kernel descriptor sets `WGP_MODE` (`COMPUTE_PGM_RSRC1`, `0x60AF0000`): the waves of a
workgroup may run on both CUs of a work-group processor, each CU with its own vector L0 cache.
A global store goes through to L2, but a later global load by a wave on the *other* CU may hit a
stale line in that CU's L0 unless the program invalidates it (`buffer_gl0_inv`) or loads with
`glc`. The kernels emit neither, and every semantics of this development (`execBvInstr`,
`CfgAsyncStep`, `InflightStep`) models global memory as one coherent `hbm`. That model is
faithful to the hardware only if no global load can read, across a barrier, a value written by
a global store of another wave.

This file gives a simple, address-independent sufficient condition and a CFG checker for it:

* `wgpCoherentOk σ`: along the lock-step instruction trace `σ`, no global load (`global_load`,
  `buffer_load`, `buffer_load … lds`) lies in a barrier epoch strictly after the epoch of a global
  store. (Same-epoch store/load pairs of *different* waves are already excluded by race freedom,
  `DrfAlongLockstep`; a wave's own store/load pairs are ordered by its own cache path. A load that
  is still in flight across a barrier is handled by `crossCheck`.)
* `wgpCheck prog`: a decidable check on the compiled CFG (an abstract interpretation with the
  state "a global store happened in the current / an earlier epoch"), sound for every lock-step
  walk: `wgpCheck_sound`.

* `wgpTailCheck prog`: a coarser, linear-time sufficient check (no barrier and no backward branch
  past the first global store in block order), sound for every lock-step walk:
  `wgpTailCheck_sound`. The fixpoint of `wgpCheck` is quadratic in the number of blocks and too
  expensive for `decide +kernel` on the compiled GEMM kernels (600 to 800 blocks); `wgpTailCheck`
  accepts all of them.

The check is a *hardware-coherence side condition*: it is not used by the proofs of the link
theorems (whose `hbm` is coherent by construction); `wgpTailCheck` is part of
`HKernel.inflightCheck` so that the kernels to which the in-flight theorems are applied are also
ones for which the coherent-memory model is faithful in WGP mode.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-! ## 1. The trace condition -/

/-- An instruction that reads global memory. -/
def readsGlobal : Cdna3Instr → Bool
  | .globalLoad .. | .bufferLoad .. | .bufferLoadLds .. => true
  | _ => false

/-- **WGP-mode coherence condition** on a lock-step trace: no global load lies in an epoch strictly
after the epoch of a global store. -/
def wgpCoherentOk (σ : List Cdna3Instr) : Prop :=
  ∀ (s l : Nat) (is il : Cdna3Instr), σ[s]? = some is → σ[l]? = some il →
    isGlobalStore is = true → readsGlobal il = true → ¬ instrEpochOf σ s < instrEpochOf σ l

/-! ## 2. The abstract state and the CFG checker -/

/-- Abstract state: a global store happened in the current epoch (`cur`) / in an earlier epoch
(`past`). -/
structure WState where
  cur : Bool
  past : Bool
  deriving DecidableEq, Repr

def WState.init : WState := ⟨false, false⟩

def wStep (x : WState) (ins : Cdna3Instr) : WState :=
  if isBarrierInstr ins then ⟨false, x.past || x.cur⟩
  else if isGlobalStore ins then ⟨true, x.past⟩
  else x

/-- A global load is allowed only if no global store happened in an earlier epoch. -/
def wOk (x : WState) (ins : Cdna3Instr) : Bool := !readsGlobal ins || !x.past

def wBlockOk (inv : List (List WState)) : WState → List Cdna3Instr → Bool
  | _, [] => true
  | x, ins :: rest =>
      wOk x ins &&
      (match ctrlTarget? ins with
       | some t => (inv.getD t []).contains (wStep x ins)
       | none => true) &&
      wBlockOk inv (wStep x ins) rest

def wCheckInv (prog : Cdna3Program) (inv : List (List WState)) : Bool :=
  (inv.getD 0 []).contains WState.init &&
  (List.range prog.blocks.length).all fun b =>
    match prog.blocks[b]? with
    | some blk => (inv.getD b []).all fun x => wBlockOk inv x blk.instrs
    | none => true

def wFlow : WState → List Cdna3Instr → List (Nat × WState)
  | _, [] => []
  | x, ins :: rest =>
      (match ctrlTarget? ins with
       | some t => [(t, wStep x ins)]
       | none => []) ++ wFlow (wStep x ins) rest

def wAddAt (inv : List (List WState)) (p : Nat × WState) : List (List WState) :=
  inv.modify p.1 (fun l => if l.contains p.2 then l else l ++ [p.2])

def wIter (prog : Cdna3Program) (inv : List (List WState)) : List (List WState) :=
  prog.blocks.zipIdx.foldl (fun acc p =>
    (acc.getD p.2 []).foldl (fun acc' x => (wFlow x p.1.instrs).foldl wAddAt acc') acc) inv

def wFix (prog : Cdna3Program) : Nat → List (List WState) → List (List WState)
  | 0, inv => inv
  | n + 1, inv => let inv' := wIter prog inv; if inv' == inv then inv else wFix prog n inv'

/-- Candidate invariant (at most four abstract states per block, so `4 · #blocks + 2` rounds
suffice for the fixpoint; the checker below validates whatever is computed). -/
def wInv (prog : Cdna3Program) : List (List WState) :=
  wFix prog (4 * prog.blocks.length + 2)
    ((List.replicate prog.blocks.length []).modify 0 (fun _ => [WState.init]))

/-- **The WGP-coherence checker** on the compiled CFG. -/
def wgpCheck (prog : Cdna3Program) : Bool := wCheckInv prog (wInv prog)

/-! ## 3. Soundness on traces -/

def wTraceOk : WState → List Cdna3Instr → Bool
  | _, [] => true
  | x, ins :: rest => wOk x ins && wTraceOk (wStep x ins) rest

omit [OpLean.Lang.HwFp] in
theorem wTraceOk_spec :
    ∀ (σ : List Cdna3Instr) (x : WState), wTraceOk x σ = true →
      ∀ j (hj : j < σ.length), wOk ((σ.take j).foldl wStep x) σ[j] = true
  | [], _, _, j, hj => absurd hj (Nat.not_lt_zero _)
  | ins :: rest, x, h, 0, _ => by
      simp only [wTraceOk, Bool.and_eq_true] at h
      simpa using h.1
  | ins :: rest, x, h, j + 1, hj => by
      simp only [wTraceOk, Bool.and_eq_true] at h
      simpa using wTraceOk_spec rest _ h.2 j (by simp at hj; omega)

section TraceSound

variable (σ : List Cdna3Instr)

/-- Abstract state before index `j`. -/
abbrev ws (j : Nat) : WState := (σ.take j).foldl wStep WState.init

omit [OpLean.Lang.HwFp] in
theorem ws_succ {j : Nat} (hj : j < σ.length) : ws σ (j + 1) = wStep (ws σ j) σ[j] := by
  simp only [ws]
  rw [List.take_add_one, List.foldl_append, List.getElem?_eq_getElem hj]
  rfl

omit [OpLean.Lang.HwFp] in
theorem isGlobalStore_not_barrier {ins : Cdna3Instr} (h : isGlobalStore ins = true) :
    isBarrierInstr ins = false := by
  cases ins <;> simp_all [isGlobalStore, isBarrierInstr]

omit [OpLean.Lang.HwFp] in
/-- The abstract state records every earlier store: in the current epoch by `cur`, in an earlier
epoch by `past`. -/
theorem ws_spec : ∀ j, j ≤ σ.length → ∀ s, s < j → ∀ is, σ[s]? = some is → isGlobalStore is = true →
    (instrEpochOf σ s = instrEpochOf σ j → (ws σ j).cur = true) ∧
    (instrEpochOf σ s < instrEpochOf σ j → (ws σ j).past = true)
  | 0, _, s, hs, _, _, _ => absurd hs (Nat.not_lt_zero _)
  | j + 1, hj, s, hs, is, hsi, hst => by
      have hjn : j < σ.length := by omega
      have hE := instrEpochOf_succ σ j
      rw [List.getElem?_eq_getElem hjn] at hE
      rw [ws_succ σ hjn]
      have hmono := instrEpochOf_mono σ (show s ≤ j by omega)
      by_cases hb : isBarrierInstr σ[j] = true
      · have hσj : σ[j] = .sBarrier := (isBarrierInstr_iff _).1 hb
        rw [hσj] at hE
        simp only [ite_true] at hE
        simp only [wStep, hb, ite_true]
        have hsj : s < j := by
          rcases Nat.lt_or_ge s j with h | h
          · exact h
          · have : s = j := by omega
            subst this
            rw [List.getElem?_eq_getElem hjn, hσj] at hsi
            cases hsi; simp [isGlobalStore] at hst
        obtain ⟨ih1, ih2⟩ := ws_spec j (by omega) s hsj is hsi hst
        refine ⟨fun h => by omega, fun _ => ?_⟩
        rcases Nat.lt_or_ge (instrEpochOf σ s) (instrEpochOf σ j) with h | h
        · simp [ih2 h]
        · simp [ih1 (by omega)]
      · have hnb : σ[j] ≠ .sBarrier := fun h => hb ((isBarrierInstr_iff _).2 h)
        simp only [Option.some.injEq, hnb, ite_false, Nat.add_zero] at hE
        rw [hE]
        simp only [Bool.not_eq_true] at hb
        by_cases hsj : s = j
        · subst hsj
          rw [List.getElem?_eq_getElem hjn] at hsi
          cases hsi
          simp only [wStep, hb, hst, Bool.false_eq_true, ite_false, ite_true]
          exact ⟨fun _ => trivial, fun h => by omega⟩
        · obtain ⟨ih1, ih2⟩ := ws_spec j (by omega) s (by omega) is hsi hst
          refine ⟨fun h => ?_, fun h => ?_⟩
          · have := ih1 h
            unfold wStep; simp only [hb, Bool.false_eq_true, ite_false]
            split <;> simp_all
          · have := ih2 h
            unfold wStep; simp only [hb, Bool.false_eq_true, ite_false]
            split <;> simp_all

omit [OpLean.Lang.HwFp] in
/-- **Trace soundness.** -/
theorem wgpCoherentOk_of_wTraceOk (h : wTraceOk WState.init σ = true) : wgpCoherentOk σ := by
  intro s l is il hs hl hst hrd hlt
  have hln : l < σ.length := (List.getElem?_eq_some_iff.1 hl).1
  have hsl : s < l := by
    refine Nat.lt_of_not_le fun hc => ?_
    have := instrEpochOf_mono σ hc
    omega
  have hp := (ws_spec σ l (by omega) s hsl is hs hst).2 hlt
  have hok := wTraceOk_spec σ WState.init h l hln
  rw [List.getElem?_eq_getElem hln] at hl
  cases hl
  simp only [ws] at hp
  simp [wOk, hrd, hp] at hok

end TraceSound

/-! ## 4. Lock-step walks follow the checked CFG -/

omit [OpLean.Lang.HwFp] in
theorem wCheckInv_spec {prog : Cdna3Program} {inv : List (List WState)}
    (h : wCheckInv prog inv = true) :
    WState.init ∈ inv.getD 0 [] ∧
      ∀ b blk, prog.blocks[b]? = some blk → ∀ x ∈ inv.getD b [],
        wBlockOk inv x blk.instrs = true := by
  unfold wCheckInv at h
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, List.contains_iff_mem] at h
  refine ⟨h.1, fun b blk hb x hx => ?_⟩
  have hbn : b < prog.blocks.length := (List.getElem?_eq_some_iff.1 hb).1
  have := h.2 b hbn
  rw [hb] at this
  simp only [List.all_eq_true] at this
  exact this x hx

def WPosOk (prog : Cdna3Program) (inv : List (List WState)) (pos : Option CfgPos)
    (x : WState) : Prop :=
  ∀ b i, pos = some (b, i) → ∀ blk, prog.blocks[b]? = some blk →
    wBlockOk inv x (blk.instrs.drop i) = true

theorem lockWalk_wTraceOk {NW W : Nat} {prog : Cdna3Program} {inv : List (List WState)}
    (hc : wCheckInv prog inv = true) {pos : Option CfgPos} {st : BvWorkgroupState NW W}
    {σ : List Cdna3Instr} (hw : LockWalk prog pos st σ) :
    ∀ x, WPosOk prog inv pos x → wTraceOk x σ = true := by
  induction hw with
  | halted => intro _ _; rfl
  | fallOff => intro _ _; rfl
  | step p ins bc st hins _ _ ih =>
      intro x hx
      obtain ⟨pb, pi⟩ := p
      unfold cfgInstrAt at hins
      cases hblk : prog.blocks[pb]? with
      | none => rw [hblk] at hins; simp at hins
      | some blk =>
          rw [hblk] at hins
          simp only at hins
          have hpi : pi < blk.instrs.length := (List.getElem?_eq_some_iff.1 hins).1
          have hget : blk.instrs[pi] = ins := by
            rw [List.getElem?_eq_getElem hpi] at hins; cases hins; rfl
          have hx' := hx pb pi rfl blk hblk
          rw [List.drop_eq_getElem_cons hpi, hget] at hx'
          simp only [wBlockOk, Bool.and_eq_true] at hx'
          obtain ⟨⟨hok, hbr⟩, hrest⟩ := hx'
          simp only [wTraceOk, hok, Bool.true_and]
          apply ih
          have toTgt : ∀ t, ctrlTarget? ins = some t →
              WPosOk prog inv (some (t, 0)) (wStep x ins) := by
            intro t ht b' i' hp blk' hblk'
            simp only [Option.some.injEq, Prod.mk.injEq] at hp
            obtain ⟨rfl, rfl⟩ := hp
            rw [ht] at hbr
            simp only [List.contains_iff_mem] at hbr
            simpa using (wCheckInv_spec hc).2 t blk' hblk' _ hbr
          have toNext : WPosOk prog inv (some (pb, pi + 1)) (wStep x ins) := by
            intro b' i' hp blk' hblk'
            simp only [Option.some.injEq, Prod.mk.injEq] at hp
            obtain ⟨rfl, rfl⟩ := hp
            rw [hblk] at hblk'; cases hblk'
            exact hrest
          unfold cfgSucc
          split
          · intro _ _ hp; simp at hp
          · exact toTgt _ rfl
          · split
            · exact toTgt _ rfl
            · exact toNext
          · split
            · exact toTgt _ rfl
            · exact toNext
          · exact toNext

/-- **Soundness of `wgpCheck`.** If the checker accepts the program, every lock-step walk from the
entry satisfies the WGP-mode coherence condition, whatever the loop trip counts. -/
theorem wgpCheck_sound {NW W : Nat} {prog : Cdna3Program} (hc : wgpCheck prog = true)
    {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st σ) : wgpCoherentOk σ := by
  apply wgpCoherentOk_of_wTraceOk
  apply lockWalk_wTraceOk hc hw
  intro b i hp blk hblk
  simp only [Option.some.injEq, Prod.mk.injEq] at hp
  obtain ⟨rfl, rfl⟩ := hp
  simpa using (wCheckInv_spec hc).2 0 blk hblk _ (wCheckInv_spec hc).1

/-! ## 5. A linear-time sufficient check (`wgpTailCheck`)

`wgpCheck` computes a fixpoint over the blocks; evaluated by the kernel (`decide +kernel`) on the
compiled GEMM kernels (600 to 800 blocks) it is quadratic in the number of blocks and exceeds the
memory budget. `wgpTailCheck` is a coarser condition, linear in the program size: with `P` the
first position (in block order) holding a global store, no instruction before `P` is a global
store, and from `P` on there is no `s_barrier` and every branch target lies at or after `P`. Then a
walk that has executed a global store stays at or after `P` and meets no further barrier, so every
later load is in the epoch of the store. Soundness (`wgpTailOk_sound`) holds for every choice of
`P`; `firstStorePos` only makes the check succeed. -/

/-- Lexicographic order on CFG positions. -/
def posLe (p q : CfgPos) : Bool :=
  decide (p.1 < q.1) || (decide (p.1 = q.1) && decide (p.2 ≤ q.2))

/-- The per-instruction test of `wgpTailOk`. -/
def wTailInstrOk (P : CfgPos) (b i : Nat) (ins : Cdna3Instr) : Bool :=
  if posLe P (b, i) then
    !isBarrierInstr ins && (match ctrlTarget? ins with | some t => posLe P (t, 0) | none => true)
  else !isGlobalStore ins

/-- No global store before `P`; from `P` on no barrier and only branches to positions `≥ P`. -/
def wgpTailOk (prog : Cdna3Program) (P : CfgPos) : Bool :=
  prog.blocks.zipIdx.all fun bp => bp.1.instrs.zipIdx.all fun ip => wTailInstrOk P bp.2 ip.2 ip.1

/-- The first position holding a global store (`(#blocks, 0)` if there is none). -/
def firstStorePos (prog : Cdna3Program) : CfgPos :=
  ((prog.blocks.zipIdx.flatMap fun bp =>
      (bp.1.instrs.zipIdx.filter fun ip => isGlobalStore ip.1).map fun ip => (bp.2, ip.2)).head?).getD
    (prog.blocks.length, 0)

/-- **The linear WGP-coherence checker**: a sufficient condition for the trace property that
`wgpCheck` certifies, cheap enough for `decide +kernel` on the compiled kernels. -/
def wgpTailCheck (prog : Cdna3Program) : Bool := wgpTailOk prog (firstStorePos prog)

omit [OpLean.Lang.HwFp] in
theorem wgpTailOk_spec {prog : Cdna3Program} {P : CfgPos} (h : wgpTailOk prog P = true)
    {p : CfgPos} {ins : Cdna3Instr} (hi : cfgInstrAt prog p = some ins) :
    wTailInstrOk P p.1 p.2 ins = true := by
  obtain ⟨b, i⟩ := p
  unfold cfgInstrAt at hi
  cases hb : prog.blocks[b]? with
  | none => rw [hb] at hi; simp at hi
  | some blk =>
      rw [hb] at hi
      simp only at hi
      unfold wgpTailOk at h
      rw [List.all_eq_true] at h
      have h1 := h (blk, b) (List.mem_zipIdx_iff_getElem?.2 hb)
      rw [List.all_eq_true] at h1
      exact h1 (ins, i) (List.mem_zipIdx_iff_getElem?.2 hi)

omit [OpLean.Lang.HwFp] in
theorem posLe_succ {P p : CfgPos} (h : posLe P p = true) : posLe P (p.1, p.2 + 1) = true := by
  simp only [posLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h ⊢
  omega

/-- From a position at or after `P`, a walk meets no barrier. -/
theorem lockWalk_tail_noBarrier {NW W : Nat} {prog : Cdna3Program} {P : CfgPos}
    (hc : wgpTailOk prog P = true) {pos : Option CfgPos} {st : BvWorkgroupState NW W}
    {σ : List Cdna3Instr} (hw : LockWalk prog pos st σ) :
    (∀ p, pos = some p → posLe P p = true) → ∀ ins ∈ σ, isBarrierInstr ins = false := by
  induction hw with
  | halted => intro _ _ h; simp at h
  | fallOff => intro _ _ h; simp at h
  | step p ins bc st hins _ _ ih =>
      intro hp x hx
      have hP := hp p rfl
      have hok := wgpTailOk_spec hc hins
      simp only [wTailInstrOk, hP, ite_true, Bool.and_eq_true, Bool.not_eq_true'] at hok
      obtain ⟨hnb, htgt⟩ := hok
      rcases List.mem_cons.1 hx with rfl | hx
      · exact hnb
      · refine ih ?_ x hx
        intro q hq
        unfold cfgSucc at hq
        split at hq
        · simp at hq
        · cases hq; simpa [ctrlTarget?] using htgt
        · split at hq
          · cases hq; simpa [ctrlTarget?] using htgt
          · cases hq; exact posLe_succ hP
        · split at hq
          · cases hq; simpa [ctrlTarget?] using htgt
          · cases hq; exact posLe_succ hP
        · cases hq; exact posLe_succ hP

/-- Along a walk, no barrier follows a global store. -/
theorem lockWalk_tail {NW W : Nat} {prog : Cdna3Program} {P : CfgPos}
    (hc : wgpTailOk prog P = true) {pos : Option CfgPos} {st : BvWorkgroupState NW W}
    {σ : List Cdna3Instr} (hw : LockWalk prog pos st σ) :
    ∀ (s j : Nat) (is : Cdna3Instr), σ[s]? = some is → isGlobalStore is = true → s ≤ j →
      σ[j]? ≠ some .sBarrier := by
  induction hw with
  | halted => intro s _ _ hs; simp at hs
  | fallOff => intro s _ _ hs; simp at hs
  | step p ins bc st hins hb hrest ih =>
      intro s j is hs hst hsj
      have hok := wgpTailOk_spec hc hins
      by_cases hP : posLe P p = true
      · have hall := lockWalk_tail_noBarrier hc (LockWalk.step p ins bc st hins hb hrest)
          (fun q hq => by cases hq; exact hP)
        intro hj
        have := hall _ (List.mem_of_getElem? hj)
        simp [isBarrierInstr] at this
      · simp only [wTailInstrOk, hP, Bool.false_eq_true, ite_false, Bool.not_eq_true'] at hok
        cases s with
        | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hs
            subst hs; rw [hok] at hst; exact absurd hst Bool.false_ne_true
        | succ s =>
            cases j with
            | zero => omega
            | succ j =>
                simp only [List.getElem?_cons_succ] at hs ⊢
                exact ih s j is hs hst (by omega)

omit [OpLean.Lang.HwFp] in
theorem instrEpochOf_eq_of_noBarrier (σ : List Cdna3Instr) {s : Nat}
    (h : ∀ j, s ≤ j → σ[j]? ≠ some .sBarrier) :
    ∀ l, s ≤ l → instrEpochOf σ l = instrEpochOf σ s := by
  intro l hl
  induction hl with
  | refl => rfl
  | step hle ih =>
      rw [instrEpochOf_succ, ih]
      have := h _ hle
      simp [this]

/-- **Soundness of `wgpTailOk`** (for every position `P`): every lock-step walk from the entry
satisfies the WGP-mode coherence condition. -/
theorem wgpTailOk_sound {NW W : Nat} {prog : Cdna3Program} {P : CfgPos}
    (hc : wgpTailOk prog P = true) {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st σ) : wgpCoherentOk σ := by
  intro s l is il hs hl hst _ hlt
  have hnb := lockWalk_tail hc hw s
  rcases Nat.lt_or_ge l s with h | h
  · have := instrEpochOf_mono σ (Nat.le_of_lt h)
    omega
  · have := instrEpochOf_eq_of_noBarrier σ (fun j hj => hnb j is hs hst hj) l h
    omega

/-- **Soundness of `wgpTailCheck`.** -/
theorem wgpTailCheck_sound {NW W : Nat} {prog : Cdna3Program} (hc : wgpTailCheck prog = true)
    {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st σ) : wgpCoherentOk σ :=
  wgpTailOk_sound hc hw

end OpLean.Lang
