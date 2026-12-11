/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SuiteAuto

/-!
# Verified symbolic evaluator for word-level StrongIR kernels (`OpLean.High.Auto.WordSym`)

`SymWord` is the word-level instance of the SymTile design (`~/expansion/designs/proof-automation.md`).
It runs inside Lean's kernel over the `HStmt` AST and replaces the per-kernel `h_wp`/`h_wg_wp` +
`setReg`/`lowerMapOp`/butterfly-congruence proof scripts by one decidable evaluation.

* Symbolic values `WE` are *lane-polymorphic*: one term describes the value of a tile register in
  every wave/lane. Arithmetic is never unfolded (`.map op` stays an uninterpreted application of
  `evalHMapWord op`), so the evaluator is independent of the floating-point model.
* `symStep wg s a` evaluates statement `s` from abstract state `a` (register map + ordered HBM store
  log). Unsupported statements, reads of unknown registers, or loads after stores return `none`.
* One soundness theorem per judgment:
  - `symStep_wg_sound` : `HWgExec` (multi-wave, schedule-universal butterfly kernels, `condBranch`);
  - `symStep_wave_sound` : `HExecWP` (single wave, predicated tails, `condBranch`).
* `WE.canonWg` / `WE.canonWave` give the extracted lane-index normal form ("what the kernel
  computes"), with `evalWg_eq_canonWg` / `evalWave_eq_canonWave`.
* End-to-end theorems `symWg_refines_hbm` / `symWave_refines_hbm_*` chain the evaluator with the
  generic lowering theorems and always produce the HBM frame clause.
-/

@[expose] public section

namespace OpLean.High.Auto

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite

-- ===========================================================================
-- 1. Syntax: symbolic values, store log, abstract state
-- ===========================================================================


variable [OpLean.Lang.HwFp]

/-- Lane-polymorphic symbolic word value of a tile register. -/
inductive WE where
  /-- `loadTile` of tensor `tid` (element `wgX * ctaThreads + loopOff + lane`). -/
  | ld (tid : Nat)
  /-- `loadTileTail` of tensor `tid` with length parameter `lenId`, block size `bs`, pad `pad`. -/
  | tailLd (tid lenId bs pad : Nat)
  /-- Elementwise map (`evalHMapWord op a b c`, uninterpreted). -/
  | map (op : HMapOp) (a b c : WE)
  /-- Cross-lane butterfly reduction tree. -/
  | bfly (kind : HReduceKind) (stages : Nat) (x : WE)
  /-- Merge of the two arms of `condBranch` on scalar parameter `cid`. -/
  | cond (cid : Nat) (t e : WE)
  deriving Repr, DecidableEq, Inhabited

/-- One HBM store (newest first in `WState.outs`). -/
inductive WOut where
  | full (tid : Nat) (v : WE)
  | tail (tid lenId bs : Nat) (v : WE)
  deriving Repr, DecidableEq, Inhabited

structure WState where
  regs : List (Nat × WE) := []
  outs : List WOut := []
  deriving Repr, DecidableEq, Inhabited

def lookupReg : List (Nat × WE) → Nat → Option WE
  | [], _ => none
  | (r, v) :: rest, k => if r = k then some v else lookupReg rest k

/-- Merge register maps of the two `condBranch` arms (registers written in only one arm are dropped). -/
def mergeRegs (c : Nat) (re : List (Nat × WE)) : List (Nat × WE) → List (Nat × WE)
  | [] => []
  | (r, vt) :: rest =>
      match lookupReg re r with
      | some ve => (r, .cond c vt ve) :: mergeRegs c re rest
      | none => mergeRegs c re rest

/-- Merge store logs of the two `condBranch` arms (same shape required). -/
def mergeOuts (c : Nat) : List WOut → List WOut → Option (List WOut)
  | [], [] => some []
  | .full t1 v1 :: r1, .full t2 v2 :: r2 =>
      if t1 = t2 then (mergeOuts c r1 r2).map (.full t1 (.cond c v1 v2) :: ·) else none
  | .tail t1 n1 b1 v1 :: r1, .tail t2 n2 b2 v2 :: r2 =>
      if t1 = t2 ∧ n1 = n2 ∧ b1 = b2 then (mergeOuts c r1 r2).map (.tail t1 n1 b1 (.cond c v1 v2) :: ·)
      else none
  | _, _ => none

/-- The symbolic evaluator. `wg = true` selects the `HWgExec` statement subset (no tails). -/
def symStep (wg : Bool) : HStmt → WState → Option WState
  | .skip, a => some a
  | .syncThreads, a => some a
  | .seq s₁ s₂, a => (symStep wg s₁ a).bind (symStep wg s₂)
  | .parGrid _ _ _ b, a => symStep wg b a
  | .condBranch _ c t e, a =>
      (symStep wg t a).bind fun at' =>
        (symStep wg e a).bind fun ae =>
          (mergeOuts c at'.outs ae.outs).map fun os => { regs := mergeRegs c ae.regs at'.regs, outs := os }
  | .loadTile dst tid _ _ .b32, a =>
      if a.outs = [] then some { a with regs := (dst.id, .ld tid) :: a.regs } else none
  | .storeTile src tid _ _ .b32, a =>
      (lookupReg a.regs src.id).map fun v => { a with outs := .full tid v :: a.outs }
  | .tileMap dst op srcs _, a =>
      let r0 := srcs[0]?.getD dst
      let r1 := srcs[1]?.getD r0
      let r2 := srcs[2]?.getD r1
      match lookupReg a.regs r0.id, lookupReg a.regs r1.id, lookupReg a.regs r2.id with
      | some v0, some v1, some v2 => some { a with regs := (dst.id, .map op v0 v1 v2) :: a.regs }
      | _, _, _ => none
  | .tileReduce dst src kind _ stages, a =>
      (lookupReg a.regs src.id).map fun v => { a with regs := (dst.id, .bfly kind stages v) :: a.regs }
  | .loadTileTail dst tid lenId bs pad, a =>
      if wg = false ∧ a.outs = [] then some { a with regs := (dst.id, .tailLd tid lenId bs pad) :: a.regs }
      else none
  | .storeTileTail src tid lenId bs, a =>
      if wg = false then
        (lookupReg a.regs src.id).map fun v => { a with outs := .tail tid lenId bs v :: a.outs }
      else none
  | _, _ => none

-- ===========================================================================
-- 2. Generic lemmas on the abstract state
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem lookupReg_cons (r k : Nat) (v : WE) (rest : List (Nat × WE)) :
    lookupReg ((r, v) :: rest) k = if r = k then some v else lookupReg rest k := rfl

omit [OpLean.Lang.HwFp] in
theorem lookupReg_mergeRegs (c : Nat) (re rt : List (Nat × WE)) (k : Nat) :
    lookupReg (mergeRegs c re rt) k =
      (lookupReg rt k).bind (fun vt => (lookupReg re k).map (WE.cond c vt)) := by
  induction rt with
  | nil => rfl
  | cons p rest ih =>
      obtain ⟨r, vt⟩ := p
      simp only [mergeRegs]
      cases hre : lookupReg re r with
      | none =>
          simp only [ih, lookupReg_cons]
          by_cases hrk : r = k
          · subst hrk; simp [hre]
          · simp [hrk]
      | some ve =>
          simp only [lookupReg_cons, ih]
          by_cases hrk : r = k
          · subst hrk; simp [hre]
          · simp [hrk]

omit [OpLean.Lang.HwFp] in
theorem lookupReg_mergeRegs_some {c : Nat} {re rt : List (Nat × WE)} {k : Nat} {v : WE}
    (h : lookupReg (mergeRegs c re rt) k = some v) :
    ∃ vt ve, lookupReg rt k = some vt ∧ lookupReg re k = some ve ∧ v = .cond c vt ve := by
  rw [lookupReg_mergeRegs] at h
  cases h1 : lookupReg rt k with
  | none => simp [h1] at h
  | some vt =>
      cases h2 : lookupReg re k with
      | none => simp [h1, h2] at h
      | some ve => simp [h1, h2] at h; exact ⟨vt, ve, rfl, rfl, h.symm⟩

-- ===========================================================================
-- 3. Environment
-- ===========================================================================

/-- Symbolic environment: the initial HBM, kernel arguments, workgroup id and loop offset. -/
structure WEnv where
  hbm0 : BitVec 64 → BitVec 32
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  wgX : Nat
  loopOff : Nat := 0

-- ===========================================================================
-- 4. Multi-wave adapter (`HWgExec`)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
/-- Butterfly guard elimination: when the tree covers exactly the `n = 2^k` participating lanes,
the zero-guard introduced by `WE.canonWg`/`WE.canonWave` is irrelevant. -/
theorem butterflyTree_guard_elim (kind : HReduceKind) (f : Nat → BitVec 32) (k n t : Nat)
    (hn : 2 ^ k = n) (ht : t < n) :
    butterflyTree kind (fun i => if i < n then f i else 0#32) k t = butterflyTree kind f k t := by
  subst hn
  exact suiteButterflyTree_congr_lt kind _ f k (fun j hj => by simp [hj]) k (le_refl k) t ht

omit [OpLean.Lang.HwFp] in
theorem wl_lt {NW W : Nat} (w : Fin NW) (l : Fin W) : w.val * W + l.val < NW * W := by
  have h1 := w.isLt; have h2 := l.isLt
  calc w.val * W + l.val < w.val * W + W := by omega
    _ = (w.val + 1) * W := by rw [Nat.succ_mul]
    _ <= NW * W := Nat.mul_le_mul_right _ h1

section Wg
variable (NW W : Nat) (E : WEnv)

/-- Element address of lane `(w, l)` of tensor `tid` in the `HWgExec` semantics. -/
abbrev addrWg (tid : Nat) (w : Fin NW) (l : Fin W) : BitVec 64 :=
  hElemAddr64 (E.ptrs tid) E.wgX (NW * W) E.loopOff (w.val * W + l.val)

def WE.evalWg : WE → Fin NW → Fin W → BitVec 32
  | .ld tid, w, l => E.hbm0 (addrWg NW W E tid w l)
  | .tailLd .., _, _ => 0#32
  | .map op a b c, w, l => evalHMapWord op (a.evalWg w l) (b.evalWg w l) (c.evalWg w l)
  | .bfly kind stages x, w, l =>
      butterflyTree kind (fun idx =>
        if hW : 0 < W then
          if hw : idx / W < NW then x.evalWg ⟨idx / W, hw⟩ ⟨idx % W, Nat.mod_lt _ hW⟩
          else 0#32
        else 0#32) (max 1 stages) (w.val * W + l.val)
  | .cond c t e, w, l => if E.u32s c ≠ 0#32 then t.evalWg w l else e.evalWg w l

def WOut.relWg : WOut → (BitVec 64 → BitVec 32) → (BitVec 64 → BitVec 32) → Prop
  | .full tid v, h, h' =>
      (∀ w l, h' (addrWg NW W E tid w l) = v.evalWg NW W E w l) ∧
      (∀ a, (∀ w l, a ≠ addrWg NW W E tid w l) → h' a = h a)
  | .tail .., _, _ => False

/-- `StoresWg os h`: HBM `h` is the result of applying the store log `os` (newest first) to `hbm0`. -/
def StoresWg : List WOut → (BitVec 64 → BitVec 32) → Prop
  | [], h => h = E.hbm0
  | o :: os, h' => ∃ h, StoresWg os h ∧ o.relWg NW W E h h'

def WState.AbsWg (a : WState) (st : HWgState NW W) : Prop :=
  st.ptrs = E.ptrs ∧ st.u32s = E.u32s ∧ st.wgX = E.wgX ∧
  (∀ r v, lookupReg a.regs r = some v → ∀ w l, st.tregs w l r = v.evalWg NW W E w l) ∧
  StoresWg NW W E a.outs st.hbm

theorem WE.evalWg_cond_of_ne {c : Nat} (hc : E.u32s c ≠ 0#32) (t e : WE) :
    (WE.cond c t e).evalWg NW W E = t.evalWg NW W E := by
  funext w l; simp [WE.evalWg, hc]

theorem WE.evalWg_cond_of_eq {c : Nat} (hc : E.u32s c = 0#32) (t e : WE) :
    (WE.cond c t e).evalWg NW W E = e.evalWg NW W E := by
  funext w l; simp [WE.evalWg, hc]

theorem storesWg_merge {c : Nat} :
    ∀ (o1 o2 o : List WOut) (h : BitVec 64 → BitVec 32), mergeOuts c o1 o2 = some o →
      (E.u32s c ≠ 0#32 → StoresWg NW W E o1 h → StoresWg NW W E o h) ∧
      (E.u32s c = 0#32 → StoresWg NW W E o2 h → StoresWg NW W E o h) := by
  intro o1
  induction o1 with
  | nil =>
      intro o2 o h hm
      cases o2 with
      | nil => simp only [mergeOuts, Option.some.injEq] at hm; subst hm; exact ⟨fun _ x => x, fun _ x => x⟩
      | cons _ _ => simp [mergeOuts] at hm
  | cons x r1 ih =>
      intro o2 o h' hm
      cases o2 with
      | nil => cases x <;> simp [mergeOuts] at hm
      | cons y r2 =>
          cases x with
          | full t1 v1 =>
              cases y with
              | full t2 v2 =>
                  simp only [mergeOuts] at hm
                  split at hm
                  · rename_i ht; subst ht
                    cases hr : mergeOuts c r1 r2 with
                    | none => simp [hr] at hm
                    | some r =>
                        simp only [hr, Option.map_some, Option.some.injEq] at hm
                        subst hm
                        have ihr := ih r2 r
                        refine ⟨fun hc hs => ?_, fun hc hs => ?_⟩
                        · obtain ⟨h, hs1, hrel⟩ := hs
                          refine ⟨h, (ihr h hr).1 hc hs1, ?_⟩
                          simpa only [WOut.relWg, WE.evalWg_cond_of_ne NW W E hc] using hrel
                        · obtain ⟨h, hs1, hrel⟩ := hs
                          refine ⟨h, (ihr h hr).2 hc hs1, ?_⟩
                          simpa only [WOut.relWg, WE.evalWg_cond_of_eq NW W E hc] using hrel
                  · simp at hm
              | tail => simp [mergeOuts] at hm
          | tail t1 n1 b1 v1 =>
              cases y with
              | full => simp [mergeOuts] at hm
              | tail t2 n2 b2 v2 =>
                  refine ⟨fun _ hs => ?_, fun _ hs => ?_⟩
                  · obtain ⟨_, _, hrel⟩ := hs; exact hrel.elim
                  · obtain ⟨_, _, hrel⟩ := hs; exact hrel.elim

theorem absWg_merge {c : Nat} {at' ae : WState} {os : List WOut} {st : HWgState NW W}
    (hm : mergeOuts c at'.outs ae.outs = some os) :
    (E.u32s c ≠ 0#32 → at'.AbsWg NW W E st →
      WState.AbsWg NW W E { regs := mergeRegs c ae.regs at'.regs, outs := os } st) ∧
    (E.u32s c = 0#32 → ae.AbsWg NW W E st →
      WState.AbsWg NW W E { regs := mergeRegs c ae.regs at'.regs, outs := os } st) := by
  have hS := storesWg_merge NW W E at'.outs ae.outs os st.hbm hm
  refine ⟨fun hc hA => ?_, fun hc hA => ?_⟩
  · obtain ⟨h1, h2, h3, hR, hSt⟩ := hA
    refine ⟨h1, h2, h3, fun r v hv w l => ?_, hS.1 hc hSt⟩
    obtain ⟨vt, ve, hvt, _, rfl⟩ := lookupReg_mergeRegs_some hv
    rw [hR r vt hvt w l, WE.evalWg_cond_of_ne NW W E hc]
  · obtain ⟨h1, h2, h3, hR, hSt⟩ := hA
    refine ⟨h1, h2, h3, fun r v hv w l => ?_, hS.2 hc hSt⟩
    obtain ⟨vt, ve, _, hve, rfl⟩ := lookupReg_mergeRegs_some hv
    rw [hR r ve hve w l, WE.evalWg_cond_of_eq NW W E hc]

theorem absWg_setReg {a : WState} {st : HWgState NW W} (hA : a.AbsWg NW W E st)
    (id : Nat) (v : WE) (vals : Fin NW → Fin W → BitVec 32)
    (hv : ∀ w l, vals w l = v.evalWg NW W E w l) (hbm' : BitVec 64 → BitVec 32)
    (hH : StoresWg NW W E a.outs hbm') (lds' : Nat → BitVec 32) :
    WState.AbsWg NW W E { a with regs := (id, v) :: a.regs }
      { st with tregs := hSetWgReg st.tregs id vals, hbm := hbm', lds := lds' } := by
  obtain ⟨h1, h2, h3, hR, _⟩ := hA
  refine ⟨h1, h2, h3, fun r u hu w l => ?_, hH⟩
  simp only [lookupReg_cons] at hu
  by_cases hr : id = r
  · subst hr; simp only [ite_true, Option.some.injEq] at hu; subst hu
    simp [hSetWgReg, hv]
  · simp only [hr, ite_false] at hu
    simp only [hSetWgReg, beq_iff_eq, Ne.symm hr, ite_false]
    exact hR r u hu w l

theorem symStep_wg_sound (hk : HKernel) :
    ∀ (s : HStmt) (a a' : WState), symStep true s a = some a' →
    ∀ (st : HWgState NW W) (Q : HWgState NW W → Prop), a.AbsWg NW W E st →
      (∀ st', a'.AbsWg NW W E st' → Q st') → HWgExec hk NW W E.loopOff s st Q := by
  intro s
  induction s with
  | skip =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.some.injEq] at h; subst h
      exact .skip st (hQ st hA)
  | syncThreads =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.some.injEq] at h; subst h
      exact .syncThreads st (hQ st hA)
  | seq s₁ s₂ ih₁ ih₂ =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.bind_eq_some_iff] at h
      obtain ⟨a1, h1, h2⟩ := h
      exact .seq (WState.AbsWg NW W E a1) Q (ih₁ a a1 h1 st _ hA (fun _ x => x))
        (fun st1 hst1 => ih₂ a1 a' h2 st1 Q hst1 hQ)
  | parGrid tag dims waves body ih =>
      intro a a' h st Q hA hQ
      simp only [symStep] at h
      exact .parGrid (ih a a' h st Q hA hQ)
  | forLoop => intro a a' h; simp [symStep] at h
  | pipelinedLoop => intro a a' h; simp [symStep] at h
  | condBranch tag c t e iht ihe =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨at', ht, ae, he, os, hm, rfl⟩ := h
      have hM := absWg_merge NW W E (st := st) hm
      have hU : st.u32s = E.u32s := hA.2.1
      by_cases hc : st.u32s c = 0#32
      · refine .condBranch_false hc (ihe a ae he st Q hA (fun st' hA' => hQ st' ?_))
        exact (absWg_merge NW W E hm).2 (hU ▸ hc) hA'
      · refine .condBranch_true hc (iht a at' ht st Q hA (fun st' hA' => hQ st' ?_))
        exact (absWg_merge NW W E hm).1 (hU ▸ hc) hA'
  | loadTile dst tid elems tx width =>
      intro a a' h st Q hA hQ
      cases width <;> simp only [symStep, reduceCtorEq, Option.ite_none_right_eq_some,
        Option.some.injEq] at h
      obtain ⟨hOuts, rfl⟩ := h
      refine .loadTile dst tid elems tx st (hQ _ ?_)
      have hH : st.hbm = E.hbm0 := by
        have := hA.2.2.2.2; rw [hOuts] at this; exact this
      have := absWg_setReg NW W E hA dst.id (.ld tid)
        (fun w l => st.hbm (hElemAddr64 (st.ptrs tid) st.wgX (NW * W) E.loopOff (w.val * W + l.val)))
        (fun w l => by simp only [WE.evalWg, addrWg, hH, hA.1, hA.2.2.1]) st.hbm hA.2.2.2.2 st.lds
      simpa using this
  | storeTile src tid elems tx width =>
      intro a a' h st Q hA hQ
      cases width <;> simp only [symStep, Option.map_eq_some_iff, reduceCtorEq] at h
      obtain ⟨v, hv, rfl⟩ := h
      refine .storeTile src tid elems tx st (fun outHbm hOut hFr => hQ _ ?_)
      obtain ⟨h1, h2, h3, hR, hS⟩ := hA
      refine ⟨h1, h2, h3, hR, st.hbm, hS, fun w l => ?_, fun x hx => ?_⟩
      · have := hOut w l
        simp only [h1, h3] at this
        show outHbm (addrWg NW W E tid w l) = _
        rw [this, hR _ v hv w l]
      · exact hFr x (fun w l => by simpa [h1, h3] using hx w l)
  | tileMap dst op srcs flops =>
      intro a a' h st Q hA hQ
      simp only [symStep] at h
      split at h
      · rename_i v0 v1 v2 h0 h1 h2
        simp only [Option.some.injEq] at h; subst h
        refine .tileMap dst op srcs flops st (hQ _ ?_)
        have := absWg_setReg NW W E hA dst.id (.map op v0 v1 v2) _ (fun w l => by
          simp only [WE.evalWg]
          rw [← hA.2.2.2.1 _ v0 h0 w l, ← hA.2.2.2.1 _ v1 h1 w l, ← hA.2.2.2.1 _ v2 h2 w l])
          st.hbm hA.2.2.2.2 st.lds
        simpa using this
      · simp at h
  | tileReduce dst src kind flops stages =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.map_eq_some_iff] at h
      obtain ⟨v, hv, rfl⟩ := h
      refine .tileReduce dst src kind flops stages st (hQ _ ?_)
      have hR := hA.2.2.2.1 _ v hv
      exact absWg_setReg NW W E hA dst.id (.bfly kind stages v) _ (fun w l => by
        simp only [WE.evalWg, hR]) st.hbm hA.2.2.2.2 _
  | loadTileTail => intro a a' h; simp [symStep] at h
  | storeTileTail => intro a a' h; simp [symStep] at h
  | loadMatrixTile => intro a a' h; simp [symStep] at h
  | storeMatrixTile => intro a a' h; simp [symStep] at h
  | tileZero => intro a a' h; simp [symStep] at h
  | stageToSmem => intro a a' h; simp [symStep] at h
  | loadFromSmem => intro a a' h; simp [symStep] at h
  | tileMapElem => intro a a' h; simp [symStep] at h
  | tileRowReduce16 => intro a a' h; simp [symStep] at h
  | tilePackBf16ToSmem => intro a a' h; simp [symStep] at h
  | tileContract => intro a a' h; simp [symStep] at h
  | tileScan => intro a a' h; simp [symStep] at h
  | loadRows => intro a a' h; simp [symStep] at h
  | storeRows => intro a a' h; simp [symStep] at h

/-- Canonical lane-index form of a symbolic value: a function of the global thread index
`j = w * W + l`. This is the extracted "what the kernel computes" term. -/
def WE.canonWg : WE → Nat → BitVec 32
  | .ld tid, j => E.hbm0 (hElemAddr64 (E.ptrs tid) E.wgX (NW * W) E.loopOff j)
  | .tailLd .., _ => 0#32
  | .map op a b c, j => evalHMapWord op (a.canonWg j) (b.canonWg j) (c.canonWg j)
  | .bfly kind stages x, j =>
      if 2 ^ (max 1 stages) = NW * W then butterflyTree kind (fun i => x.canonWg i) (max 1 stages) j
      else butterflyTree kind (fun i => if i < NW * W then x.canonWg i else 0#32) (max 1 stages) j
  | .cond c t e, j => if E.u32s c ≠ 0#32 then t.canonWg j else e.canonWg j

theorem evalWg_eq_canonWg (hW : 0 < W) :
    ∀ (x : WE) (w : Fin NW) (l : Fin W), x.evalWg NW W E w l = x.canonWg NW W E (w.val * W + l.val) := by
  intro x
  induction x with
  | ld tid => intro w l; rfl
  | tailLd => intro w l; rfl
  | map op a b c iha ihb ihc => intro w l; simp only [WE.evalWg, WE.canonWg, iha, ihb, ihc]
  | bfly kind stages x ih =>
      intro w l
      have hG :
          butterflyTree kind (fun idx =>
            if hW : 0 < W then
              if hw : idx / W < NW then x.evalWg NW W E ⟨idx / W, hw⟩ ⟨idx % W, Nat.mod_lt _ hW⟩
              else 0#32
            else 0#32) (max 1 stages) (w.val * W + l.val) =
          butterflyTree kind (fun i => if i < NW * W then x.canonWg NW W E i else 0#32) (max 1 stages)
            (w.val * W + l.val) := by
        simp only [hW, dite_true]
        congr 1
        funext i
        by_cases hi : i < NW * W
        · have hw : i / W < NW := (Nat.div_lt_iff_lt_mul hW).2 hi
          simp only [hw, dite_true, hi, ite_true, ih]
          congr 1
          exact Nat.div_add_mod' i W
        · have hw : ¬ i / W < NW := fun h => hi ((Nat.div_lt_iff_lt_mul hW).1 h)
          simp [hw, hi]
      simp only [WE.evalWg]
      rw [hG]
      simp only [WE.canonWg]
      split
      · rename_i hp
        exact butterflyTree_guard_elim kind _ _ _ _ hp (wl_lt w l)
      · rfl
  | cond c t e iht ihe => intro w l; simp only [WE.evalWg, WE.canonWg, iht, ihe]

end Wg

-- ===========================================================================
-- 5. Single-wave adapter (`HExecWP`)
-- ===========================================================================

section Wave
variable (W : Nat) (E : WEnv)

abbrev addrWave (tid bs : Nat) (l : Fin W) : BitVec 64 :=
  hElemAddr64 (E.ptrs tid) E.wgX bs E.loopOff l.val

def WE.evalWave : WE → Fin W → BitVec 32
  | .ld tid, l => E.hbm0 (addrWave W E tid W l)
  | .tailLd tid lenId bs pad, l =>
      if E.wgX * bs + l.val < (E.u32s lenId).toNat then E.hbm0 (addrWave W E tid bs l)
      else BitVec.ofNat 32 pad
  | .map op a b c, l => evalHMapWord op (a.evalWave l) (b.evalWave l) (c.evalWave l)
  | .bfly kind stages x, l =>
      butterflyTree kind (fun idx => if hidx : idx < W then x.evalWave ⟨idx, hidx⟩ else 0#32)
        (max 1 stages) l.val
  | .cond c t e, l => if E.u32s c ≠ 0#32 then t.evalWave l else e.evalWave l

/-- Address injectivity of the lanes of one store (discharged from the kernel's 32-bit bound). -/
abbrev LaneInj (tid bs : Nat) : Prop :=
  ∀ l₁ l₂ : Fin W, addrWave W E tid bs l₁ = addrWave W E tid bs l₂ → l₁ = l₂

def WOut.relWave : WOut → (BitVec 64 → BitVec 32) → (BitVec 64 → BitVec 32) → Prop
  | .full tid v, h, h' =>
      (LaneInj W E tid W → ∀ l, h' (addrWave W E tid W l) = v.evalWave W E l) ∧
      (∀ a, (∀ l, a ≠ addrWave W E tid W l) → h' a = h a)
  | .tail tid lenId bs v, h, h' =>
      (LaneInj W E tid bs → ∀ l : Fin W, E.wgX * bs + l.val < (E.u32s lenId).toNat →
        h' (addrWave W E tid bs l) = v.evalWave W E l) ∧
      (∀ a, (∀ l : Fin W, E.wgX * bs + l.val < (E.u32s lenId).toNat → a ≠ addrWave W E tid bs l) →
        h' a = h a)

def StoresWave : List WOut → (BitVec 64 → BitVec 32) → Prop
  | [], h => h = E.hbm0
  | o :: os, h' => ∃ h, StoresWave os h ∧ o.relWave W E h h'

def WState.AbsWave (a : WState) (st : HWaveState W) : Prop :=
  st.ptrs = E.ptrs ∧ st.u32s = E.u32s ∧ st.wgX = E.wgX ∧
  (∀ r v, lookupReg a.regs r = some v → ∀ l, st.tregs l r = v.evalWave W E l) ∧
  StoresWave W E a.outs st.hbm

theorem WE.evalWave_cond_of_ne {c : Nat} (hc : E.u32s c ≠ 0#32) (t e : WE) :
    (WE.cond c t e).evalWave W E = t.evalWave W E := by
  funext l; simp [WE.evalWave, hc]

theorem WE.evalWave_cond_of_eq {c : Nat} (hc : E.u32s c = 0#32) (t e : WE) :
    (WE.cond c t e).evalWave W E = e.evalWave W E := by
  funext l; simp [WE.evalWave, hc]

theorem storesWave_merge {c : Nat} :
    ∀ (o1 o2 o : List WOut) (h : BitVec 64 → BitVec 32), mergeOuts c o1 o2 = some o →
      (E.u32s c ≠ 0#32 → StoresWave W E o1 h → StoresWave W E o h) ∧
      (E.u32s c = 0#32 → StoresWave W E o2 h → StoresWave W E o h) := by
  intro o1
  induction o1 with
  | nil =>
      intro o2 o h hm
      cases o2 with
      | nil => simp only [mergeOuts, Option.some.injEq] at hm; subst hm; exact ⟨fun _ x => x, fun _ x => x⟩
      | cons _ _ => simp [mergeOuts] at hm
  | cons x r1 ih =>
      intro o2 o h' hm
      cases o2 with
      | nil => cases x <;> simp [mergeOuts] at hm
      | cons y r2 =>
          cases x with
          | full t1 v1 =>
              cases y with
              | full t2 v2 =>
                  simp only [mergeOuts] at hm
                  split at hm
                  · rename_i ht; subst ht
                    cases hr : mergeOuts c r1 r2 with
                    | none => simp [hr] at hm
                    | some r =>
                        simp only [hr, Option.map_some, Option.some.injEq] at hm
                        subst hm
                        refine ⟨fun hc hs => ?_, fun hc hs => ?_⟩
                        · obtain ⟨h, hs1, hrel⟩ := hs
                          refine ⟨h, (ih r2 r h hr).1 hc hs1, ?_⟩
                          simpa only [WOut.relWave, WE.evalWave_cond_of_ne W E hc] using hrel
                        · obtain ⟨h, hs1, hrel⟩ := hs
                          refine ⟨h, (ih r2 r h hr).2 hc hs1, ?_⟩
                          simpa only [WOut.relWave, WE.evalWave_cond_of_eq W E hc] using hrel
                  · simp at hm
              | tail => simp [mergeOuts] at hm
          | tail t1 n1 b1 v1 =>
              cases y with
              | full => simp [mergeOuts] at hm
              | tail t2 n2 b2 v2 =>
                  simp only [mergeOuts] at hm
                  split at hm
                  · rename_i ht; obtain ⟨rfl, rfl, rfl⟩ := ht
                    cases hr : mergeOuts c r1 r2 with
                    | none => simp [hr] at hm
                    | some r =>
                        simp only [hr, Option.map_some, Option.some.injEq] at hm
                        subst hm
                        refine ⟨fun hc hs => ?_, fun hc hs => ?_⟩
                        · obtain ⟨h, hs1, hrel⟩ := hs
                          refine ⟨h, (ih r2 r h hr).1 hc hs1, ?_⟩
                          simpa only [WOut.relWave, WE.evalWave_cond_of_ne W E hc] using hrel
                        · obtain ⟨h, hs1, hrel⟩ := hs
                          refine ⟨h, (ih r2 r h hr).2 hc hs1, ?_⟩
                          simpa only [WOut.relWave, WE.evalWave_cond_of_eq W E hc] using hrel
                  · simp at hm

theorem absWave_merge {c : Nat} {at' ae : WState} {os : List WOut} {st : HWaveState W}
    (hm : mergeOuts c at'.outs ae.outs = some os) :
    (E.u32s c ≠ 0#32 → at'.AbsWave W E st →
      WState.AbsWave W E { regs := mergeRegs c ae.regs at'.regs, outs := os } st) ∧
    (E.u32s c = 0#32 → ae.AbsWave W E st →
      WState.AbsWave W E { regs := mergeRegs c ae.regs at'.regs, outs := os } st) := by
  have hS := storesWave_merge W E at'.outs ae.outs os st.hbm hm
  refine ⟨fun hc hA => ?_, fun hc hA => ?_⟩
  · obtain ⟨h1, h2, h3, hR, hSt⟩ := hA
    refine ⟨h1, h2, h3, fun r v hv l => ?_, hS.1 hc hSt⟩
    obtain ⟨vt, ve, hvt, _, rfl⟩ := lookupReg_mergeRegs_some hv
    rw [hR r vt hvt l, WE.evalWave_cond_of_ne W E hc]
  · obtain ⟨h1, h2, h3, hR, hSt⟩ := hA
    refine ⟨h1, h2, h3, fun r v hv l => ?_, hS.2 hc hSt⟩
    obtain ⟨vt, ve, _, hve, rfl⟩ := lookupReg_mergeRegs_some hv
    rw [hR r ve hve l, WE.evalWave_cond_of_eq W E hc]

theorem absWave_setReg {a : WState} {st : HWaveState W} (hA : a.AbsWave W E st)
    (id : Nat) (v : WE) (vals : Fin W → BitVec 32)
    (hv : ∀ l, vals l = v.evalWave W E l) (lds' : Nat → BitVec 32) :
    WState.AbsWave W E { a with regs := (id, v) :: a.regs }
      { st with tregs := hSetReg st.tregs id vals, lds := lds' } := by
  obtain ⟨h1, h2, h3, hR, hS⟩ := hA
  refine ⟨h1, h2, h3, fun r u hu l => ?_, hS⟩
  simp only [lookupReg_cons] at hu
  by_cases hr : id = r
  · subst hr; simp only [ite_true, Option.some.injEq] at hu; subst hu
    simp [hSetReg, hv]
  · simp only [hr, ite_false] at hu
    simp only [hSetReg, beq_iff_eq, Ne.symm hr, ite_false]
    exact hR r u hu l

theorem symStep_wave_sound (hk : HKernel) :
    ∀ (s : HStmt) (a a' : WState), symStep false s a = some a' →
    ∀ (st : HWaveState hk.ctaThreads) (Q : HWaveState hk.ctaThreads → Prop),
      a.AbsWave hk.ctaThreads E st →
      (∀ st', a'.AbsWave hk.ctaThreads E st' → Q st') → HExecWP hk E.loopOff s st Q := by
  intro s
  induction s with
  | skip =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.some.injEq] at h; subst h
      exact HExecWP.skip st (hQ st hA)
  | syncThreads =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.some.injEq] at h; subst h
      exact HExecWP.syncThreads st (hQ st hA)
  | seq s₁ s₂ ih₁ ih₂ =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.bind_eq_some_iff] at h
      obtain ⟨a1, h1, h2⟩ := h
      exact HExecWP.seq (WState.AbsWave hk.ctaThreads E a1) Q (ih₁ a a1 h1 st _ hA (fun _ x => x))
        (fun st1 hst1 => ih₂ a1 a' h2 st1 Q hst1 hQ)
  | parGrid tag dims waves body ih =>
      intro a a' h st Q hA hQ
      simp only [symStep] at h
      exact HExecWP.parGrid (ih a a' h st Q hA hQ)
  | forLoop => intro a a' h; simp [symStep] at h
  | pipelinedLoop => intro a a' h; simp [symStep] at h
  | condBranch tag c t e iht ihe =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨at', ht, ae, he, os, hm, rfl⟩ := h
      have hU : st.u32s = E.u32s := hA.2.1
      refine HExecWP.condBranch (fun hc => ?_) (fun hc => ?_)
      · exact iht a at' ht st Q hA (fun st' hA' => hQ st' ((absWave_merge _ E hm).1 (hU ▸ hc) hA'))
      · exact ihe a ae he st Q hA (fun st' hA' => hQ st' ((absWave_merge _ E hm).2 (hU ▸ hc) hA'))
  | loadTile dst tid elems tx width =>
      intro a a' h st Q hA hQ
      cases width <;> simp only [symStep, reduceCtorEq, Option.ite_none_right_eq_some,
        Option.some.injEq] at h
      obtain ⟨hOuts, rfl⟩ := h
      refine ⟨_, HExec.loadTile dst tid elems tx st, hQ _ ?_⟩
      have hH : st.hbm = E.hbm0 := by
        have := hA.2.2.2.2; rw [hOuts] at this; exact this
      have := absWave_setReg _ E hA dst.id (.ld tid)
        (fun l => st.hbm (hElemAddr64 (st.ptrs tid) st.wgX hk.ctaThreads E.loopOff l.val)) (fun l => by
        simp only [WE.evalWave, addrWave, hH, hA.1, hA.2.2.1]) st.lds
      simpa using this
  | storeTile src tid elems tx width =>
      intro a a' h st Q hA hQ
      cases width <;> simp only [symStep, Option.map_eq_some_iff, reduceCtorEq] at h
      obtain ⟨v, hv, rfl⟩ := h
      refine ⟨_, HExec.storeTile src tid elems tx st, hQ _ ?_⟩
      obtain ⟨h1, h2, h3, hR, hS⟩ := hA
      refine ⟨h1, h2, h3, hR, st.hbm, hS, fun hInj l => ?_, fun x hx => ?_⟩
      · simp only [addrWave, h1, h3] at hInj ⊢
        rw [bvWriteLanes_eq_of_inj _ _ _ (fun l₁ l₂ heq => hInj l₁ l₂ heq) l, hR _ v hv l]
      · simp only [addrWave, h1, h3] at hx ⊢
        exact bvWriteLanes_outside _ _ _ (fun l heq => hx l heq.symm)
  | tileMap dst op srcs flops =>
      intro a a' h st Q hA hQ
      simp only [symStep] at h
      split at h
      · rename_i v0 v1 v2 h0 h1 h2
        simp only [Option.some.injEq] at h; subst h
        refine ⟨_, HExec.tileMap dst op srcs flops st, hQ _ ?_⟩
        have := absWave_setReg _ E hA dst.id (.map op v0 v1 v2) _ (fun l => by
          simp only [WE.evalWave]
          rw [← hA.2.2.2.1 _ v0 h0 l, ← hA.2.2.2.1 _ v1 h1 l, ← hA.2.2.2.1 _ v2 h2 l]) st.lds
        simpa using this
      · simp at h
  | tileReduce dst src kind flops stages =>
      intro a a' h st Q hA hQ
      simp only [symStep, Option.map_eq_some_iff] at h
      obtain ⟨v, hv, rfl⟩ := h
      refine ⟨_, HExec.tileReduce dst src kind flops stages st, hQ _ ?_⟩
      have hR := hA.2.2.2.1 _ v hv
      exact absWave_setReg _ E hA dst.id (.bfly kind stages v) _ (fun l => by
        simp only [WE.evalWave, hR]) _
  | loadTileTail dst tid lenId bs pad =>
      intro a a' h st Q hA hQ
      simp only [symStep, true_and, Option.ite_none_right_eq_some, Option.some.injEq] at h
      obtain ⟨hOuts, rfl⟩ := h
      refine ⟨_, HExec.loadTileTail dst tid lenId bs pad st, hQ _ ?_⟩
      have hH : st.hbm = E.hbm0 := by
        have := hA.2.2.2.2; rw [hOuts] at this; exact this
      exact absWave_setReg _ E hA dst.id (.tailLd tid lenId bs pad) _ (fun l => by
        simp only [WE.evalWave, addrWave, hH, hA.1, hA.2.1, hA.2.2.1]) _
  | storeTileTail src tid lenId bs =>
      intro a a' h st Q hA hQ
      simp only [symStep, ite_true, Option.map_eq_some_iff] at h
      obtain ⟨v, hv, rfl⟩ := h
      refine ⟨_, HExec.storeTileTail src tid lenId bs st, hQ _ ?_⟩
      obtain ⟨h1, h2, h3, hR, hS⟩ := hA
      refine ⟨h1, h2, h3, hR, st.hbm, hS, fun hInj l hl => ?_, fun x hx => ?_⟩
      · simp only [addrWave, h1, h2, h3] at hInj hl ⊢
        rw [tailWriteHbm_inBounds _ _ _ _ _ _ _ hInj l hl, hR _ v hv l]
      · simp only [addrWave, h1, h2, h3] at hx ⊢
        exact tailWriteHbm_oob _ _ _ _ _ _ _ x hx
  | loadMatrixTile => intro a a' h; simp [symStep] at h
  | storeMatrixTile => intro a a' h; simp [symStep] at h
  | tileZero => intro a a' h; simp [symStep] at h
  | stageToSmem => intro a a' h; simp [symStep] at h
  | loadFromSmem => intro a a' h; simp [symStep] at h
  | tileMapElem => intro a a' h; simp [symStep] at h
  | tileRowReduce16 => intro a a' h; simp [symStep] at h
  | tilePackBf16ToSmem => intro a a' h; simp [symStep] at h
  | tileContract => intro a a' h; simp [symStep] at h
  | tileScan => intro a a' h; simp [symStep] at h
  | loadRows => intro a a' h; simp [symStep] at h
  | storeRows => intro a a' h; simp [symStep] at h

/-- Canonical lane-index form for single-wave kernels (function of the lane index). -/
def WE.canonWave : WE → Nat → BitVec 32
  | .ld tid, j => E.hbm0 (hElemAddr64 (E.ptrs tid) E.wgX W E.loopOff j)
  | .tailLd tid lenId bs pad, j =>
      if E.wgX * bs + j < (E.u32s lenId).toNat then E.hbm0 (hElemAddr64 (E.ptrs tid) E.wgX bs E.loopOff j)
      else BitVec.ofNat 32 pad
  | .map op a b c, j => evalHMapWord op (a.canonWave j) (b.canonWave j) (c.canonWave j)
  | .bfly kind stages x, j =>
      if 2 ^ (max 1 stages) = W then butterflyTree kind (fun i => x.canonWave i) (max 1 stages) j
      else butterflyTree kind (fun i => if i < W then x.canonWave i else 0#32) (max 1 stages) j
  | .cond c t e, j => if E.u32s c ≠ 0#32 then t.canonWave j else e.canonWave j

theorem evalWave_eq_canonWave :
    ∀ (x : WE) (l : Fin W), x.evalWave W E l = x.canonWave W E l.val := by
  intro x
  induction x with
  | ld tid => intro l; rfl
  | tailLd => intro l; rfl
  | map op a b c iha ihb ihc => intro l; simp only [WE.evalWave, WE.canonWave, iha, ihb, ihc]
  | bfly kind stages x ih =>
      intro l
      have hG : butterflyTree kind (fun idx => if hidx : idx < W then x.evalWave W E ⟨idx, hidx⟩ else 0#32)
          (max 1 stages) l.val =
          butterflyTree kind (fun i => if i < W then x.canonWave W E i else 0#32) (max 1 stages) l.val := by
        congr 1
        funext i
        by_cases hi : i < W
        · simp [hi, ih]
        · simp [hi]
      simp only [WE.evalWave]
      rw [hG]
      simp only [WE.canonWave]
      split
      · rename_i hp
        exact butterflyTree_guard_elim kind _ _ _ _ hp l.isLt
      · rfl
  | cond c t e iht ihe => intro l; simp only [WE.evalWave, WE.canonWave, iht, ihe]

end Wave

end OpLean.High.Auto
