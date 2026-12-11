/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveMatrixRefinement

/-!
# Executable evaluator for the matrix judgments (`OpLean.Compiler.Language.MatrixEval`)

The scalar tile shapes of `KernelAst` are certified through the symbolic evaluators `symStep`
(`WordSym`) and `epStep` (`EpilogueSym`). This file provides the matrix counterpart: an
executable evaluator for the full fragment of the two matrix judgments

* `wgEval hk NW : HStmt → HWgMatrixState NW → Option (HWgMatrixState NW)` for the multi-wave
  judgment `HWgMatrixExecWP` (WMMA fragments `tileContract`, LDS staging `stageToSmem` /
  `loadFromSmem` / `tilePackBf16ToSmem`, `tileMapElem`, `tileRowReduce16`, matrix HBM tiles with
  hoisted or unhoisted (`byWg`, `batched*`) address modes, `forLoop` and `pipelinedLoop` with
  loop-carried tile state, barriers, any `seq`/`parGrid` nesting), and
* `waveEval hk : HStmt → HMatrixState → Option HMatrixState` for the single-wave judgment
  `HMatrixExecWP`.

The evaluator is the source-level denotation of a matrix `StrongIR` program on a given launch:
values are the bit-level words the judgment speaks about (`bvEvalValuOp` with the `HwFp` model for
transcendental ops, `wmmaTileStep` for WMMA), and `none` means the program left the certified
fragment (an unsupported statement, a 32-bit address overflow, or an inconsistent loop counter).
Loops are evaluated by iterating the body's denotation (`loopRun`); the loop invariants that the
judgment needs are *generated from the loop structure*: `Inv i st := loopRun body i st₀ = some st`.

Proved once:
* `wgEval_sound` / `waveEval_sound`: `eval s st = some st'` gives the judgment with postcondition
  `(· = st')` (so every functional fact about `st'` is a judgment fact);
* `wgEval_complete` / `waveEval_complete`: conversely every derivation of the judgment for a
  postcondition `Q` forces `eval s st = some st'` with `Q st'`. Hence every hand-written judgment
  proof in the library (GEMMs, FlashAttention-2, …) transfers to a statement about the evaluator,
  and the evaluator never fails where a derivation exists.
-/

@[expose] public section

namespace OpLean.Compiler.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High

set_option linter.concreteInstances false

-- ===========================================================================
-- 1. Loop iteration
-- ===========================================================================

/-- `loopRun F n a`: run the steps `F 0, …, F (n-1)` from `a`, failing as soon as one fails. -/
def loopRun {α : Type} (F : Nat → α → Option α) : Nat → α → Option α
  | 0, a => some a
  | n + 1, a => (loopRun F n a).bind (F n)

theorem loopRun_succ {α : Type} (F : Nat → α → Option α) (n : Nat) (a : α) :
    loopRun F (n + 1) a = (loopRun F n a).bind (F n) := rfl

/-- A successful run of `m` steps has successful prefixes. -/
theorem loopRun_prefix {α : Type} (F : Nat → α → Option α) (a : α) :
    ∀ m b, loopRun F m a = some b → ∀ i ≤ m, ∃ c, loopRun F i a = some c := by
  intro m
  induction m with
  | zero => intro b h i hi; exact ⟨b, by rw [Nat.le_zero.1 hi]; exact h⟩
  | succ m ih =>
      intro b h i hi
      rcases Nat.lt_or_ge i (m + 1) with hlt | hge
      · rw [loopRun_succ, Option.bind_eq_some_iff] at h
        obtain ⟨c, hc, _⟩ := h
        exact ih c hc i (by omega)
      · exact ⟨b, by rw [show i = m + 1 by omega]; exact h⟩

/-- Inside a successful run of `m` steps, step `i < m` succeeds from the state reached after `i`. -/
theorem loopRun_step_of_lt {α : Type} (F : Nat → α → Option α) (a : α)
    {n : Nat} {bN : α} (hN : loopRun F n a = some bN) {i : Nat} (hi : i < n) {c : α}
    (hc : loopRun F i a = some c) : ∃ d, F i c = some d ∧ loopRun F (i + 1) a = some d := by
  obtain ⟨d, hd⟩ := loopRun_prefix F a n bN hN (i + 1) hi
  rw [loopRun_succ, hc] at hd
  exact ⟨d, hd, by rw [loopRun_succ, hc]; exact hd⟩

/-- Building a successful run from an invariant. -/
theorem loopRun_of_inv {α : Type} (F : Nat → α → Option α) (Inv : Nat → α → Prop) (n : Nat)
    (a : α) (h0 : Inv 0 a) (hS : ∀ i < n, ∀ x, Inv i x → ∃ y, F i x = some y ∧ Inv (i + 1) y) :
    ∀ i ≤ n, ∃ x, loopRun F i a = some x ∧ Inv i x := by
  intro i
  induction i with
  | zero => intro _; exact ⟨a, rfl, h0⟩
  | succ i ih =>
      intro hi
      obtain ⟨x, hx, hInv⟩ := ih (by omega)
      obtain ⟨y, hy, hInv'⟩ := hS i (by omega) x hInv
      exact ⟨y, by rw [loopRun_succ, hx]; exact hy, hInv'⟩

-- ===========================================================================
-- 2. The multi-wave evaluator
-- ===========================================================================

section Wg

variable [OpLean.Lang.HwFp]

/-- Loop-counter increment of the matrix judgments. -/
@[inline] def wgIncr {NW : Nat} (iterId : Nat) (st : HWgMatrixState NW) : HWgMatrixState NW :=
  { st with loopIters := bvSetIdx st.loopIters (iterId % 18) (st.loopIters iterId + 1#32) }

/-- **Executable evaluator of `HWgMatrixExecWP`** (see the module docstring). -/
def wgEval (hk : HKernel) (NW : Nat) : HStmt → HWgMatrixState NW → Option (HWgMatrixState NW)
  | .skip, st => some st
  | .syncThreads, st => some st
  | .seq a b, st => (wgEval hk NW a st).bind (wgEval hk NW b)
  | .parGrid _ _ _ body, st => wgEval hk NW body st
  | .tileZero dst, st =>
      some { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun _ _ => 0#32) }
  | .loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY _ _ _ layout, st =>
      let kTile := iterScale * (st.loopIters iterId).toNat + iterBias
      let ld := (st.u32s ldParamId).toNat
      match layout.rowMode with
      | .byWg =>
          let wg := if isRowByWgY then st.wgY else st.wgX
          if (∀ w : Fin NW, 2 * ((16 * (NW * wg + w.val) + 16) * ld + (16 * kTile + 16)) < 2 ^ 32)
          then some { st with
             vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
               st.hbm (st.ptrs tid + BitVec.ofNat 64
                 (matTileByteOff (NW * wg + w.val) kTile ld l + 4 * d))) }
          else none
      | rm =>
          let rowBase := evalMatrixRowBase rm isRowByWgY st.wgX st.wgY (st.loopIters iterId).toNat NW st.u32s
          if (∀ w : Fin NW, 2 * ((rowBase + 16 * w.val + 16) * ld + (16 * kTile + 16)) < 2 ^ 32)
          then some { st with
             vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 4 (fun l d =>
               st.hbm (st.ptrs tid + BitVec.ofNat 64
                 (matTileRowByteOff rowBase w.val kTile ld l + 4 * d))) }
          else none
  | .stageToSmem smemId src stageIdx _, st =>
      let spec := lookupSmemTile hk.smemTiles smemId
      some { st with
         lds := stageToSmemWgLds NW st.lds (spec.stageOffset stageIdx)
           (fun w l d => st.readTile w src l d) }
  | .loadFromSmem dst smemId stageIdx _ waveSel, st =>
      let spec := lookupSmemTile hk.smemTiles smemId
      let off := spec.stageOffset stageIdx
      some { st with
         vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) 8 (fun l d =>
           let sliceOff := 512 * evalSmemWaveSel w.val waveSel
           if d < 4 then st.lds (off + sliceOff + matSmemFragOff 0 l + 4 * d)
           else st.lds (off + sliceOff + matSmemFragOff 1 l + 4 * (d - 4))) }
  | .tileMapElem dst op src0 src1 _, st =>
      some { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun l ele =>
          bvEvalValuOp (lowerMapOp op) (evalHTileSrc st w l ele src0)
            (if op.isUnaryWgMat then 0#32 else evalHTileSrc st w l ele src1) 0#32) }
  | .tileRowReduce16 dst op _, st =>
      some { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase dst) dst.dwords (fun l ele =>
          rowReduce16Op (lowerMapOp op) (fun l' => st.vregs w l' (tileRegBase dst + ele)) l) }
  | .tilePackBf16ToSmem smemId src stageIdx, st =>
      let spec := lookupSmemTile hk.smemTiles smemId
      some { st with
         lds := packBf16ToSmemWgLds NW st.lds (spec.stageOffset stageIdx)
           (fun w l ele => st.readTile w src l ele) }
  | .tileContract accDst srcA srcB accSrc _, st =>
      some { st with
        vregs := fun w => hWriteSpan (st.vregs w) (tileRegBase accDst) 8
          (wmmaTileStep (st.vregs w) srcA srcB accSrc) }
  | .storeMatrixTile srcAcc tid ldParamId _ _ _ layout, st =>
      let ld := (st.u32s ldParamId).toNat
      match layout.rowMode with
      | .byWg =>
          if (∀ w : Fin NW, 16 * (NW * st.wgX + waveGridCol w.val layout) + 16 ≤ ld) ∧
             (∀ w : Fin NW,
               4 * ((16 * (NW * st.wgY + waveGridRow w.val layout) + 16) * ld +
                    (16 * (NW * st.wgX + waveGridCol w.val layout) + 16)) < 2 ^ 32)
          then some { st with
             hbm := matStoreWgHbm NW st.hbm (st.ptrs tid) st.wgX st.wgY ld layout
               (fun w l ele => st.readTile w srcAcc l ele) }
          else none
      | _ =>
          let rowBase := evalStoreRowBase layout st.wgX st.wgY NW st.u32s
          if (∀ w : Fin NW, 16 * waveGridCol w.val layout + 16 ≤ ld) ∧
             (∀ w : Fin NW,
               4 * ((rowBase + 16 * waveGridRow w.val layout + 16) * ld +
                    (16 * waveGridCol w.val layout + 16)) < 2 ^ 32)
          then some { st with
             hbm := matStoreWgRowHbm NW st.hbm (st.ptrs tid) rowBase 0 ld layout
               (fun w l ele => st.readTile w srcAcc l ele) }
          else none
  | .forLoop _ iterId trips body, st =>
      let n := (evalPipelinedLoopLim hk.u32Params st.u32s trips).toNat
      let st0 := { st with
        loopIters := bvSetIdx st.loopIters (iterId % 18) 0#32
        loopLims := bvSetIdx st.loopLims (iterId % 18) (BitVec.ofNat 32 n) }
      match loopRun (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          (wgEval hk NW body s).map (wgIncr iterId) else none) n st0 with
      | some sN => if sN.loopIters iterId = BitVec.ofNat 32 n then some sN else none
      | none => none
  | .pipelinedLoop _ iterId _ prolog s0 s1 epilog, st =>
      if st.loopIters iterId = 0#32 then
        let n := (st.loopLims iterId).toNat
        match wgEval hk NW prolog st with
        | none => none
        | some sP =>
            match loopRun (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
                ((wgEval hk NW s0 s).bind (wgEval hk NW s1)).map (wgIncr iterId) else none) n sP with
            | some sN =>
                if sN.loopIters iterId = BitVec.ofNat 32 n then wgEval hk NW epilog sN else none
            | none => none
      else none
  | _, _ => none

/-- Static fragment check of the multi-wave matrix evaluator (no scalar tiles, no conditionals). -/
def wgMatFragment : HStmt → Bool
  | .skip | .syncThreads | .tileZero _ | .loadMatrixTile .. | .stageToSmem ..
  | .loadFromSmem .. | .tileMapElem .. | .tileRowReduce16 .. | .tilePackBf16ToSmem ..
  | .tileContract .. | .storeMatrixTile .. => true
  | .seq a b => wgMatFragment a && wgMatFragment b
  | .parGrid _ _ _ b | .forLoop _ _ _ b => wgMatFragment b
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      wgMatFragment p && wgMatFragment s0 && wgMatFragment s1 && wgMatFragment e
  | _ => false

/-- **Soundness of the multi-wave matrix evaluator** (proved once): a successful evaluation is a
derivation of `HWgMatrixExecWP` with postcondition "the final state is the evaluated one". -/
theorem wgEval_sound (hk : HKernel) (NW : Nat) :
    ∀ (s : HStmt) (st st' : HWgMatrixState NW), wgEval hk NW s st = some st' →
      HWgMatrixExecWP hk NW s st (· = st') := by
  intro s
  induction s with
  | skip => intro st st' h; cases h; exact .skip _ rfl
  | syncThreads => intro st st' h; cases h; exact .syncThreads _ rfl
  | seq a b iha ihb =>
      intro st st' h
      simp only [wgEval, Option.bind_eq_some_iff] at h
      obtain ⟨st1, h1, h2⟩ := h
      exact .seq (· = st1) _ (iha _ _ h1) (fun x hx => hx ▸ ihb _ _ h2)
  | parGrid tag dims waves body ih =>
      intro st st' h
      exact .parGrid (ih _ _ h)
  | tileZero dst => intro st st' h; cases h; exact .tileZero _ _ rfl
  | stageToSmem => intro st st' h; cases h; exact .stageToSmem _ _ _ _ _ rfl
  | loadFromSmem => intro st st' h; cases h; exact .loadFromSmem _ _ _ _ _ _ rfl
  | tileMapElem => intro st st' h; cases h; exact .tileMapElem _ _ _ _ _ _ rfl
  | tileRowReduce16 => intro st st' h; cases h; exact .tileRowReduce16 _ _ _ _ rfl
  | tilePackBf16ToSmem => intro st st' h; cases h; exact .tilePackBf16ToSmem _ _ _ _ rfl
  | tileContract => intro st st' h; cases h; exact .tileContract _ _ _ _ _ _ rfl
  | loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout =>
      intro st st' h
      apply HWgMatrixExecWP.loadMatrixTile
      simp only [wgEval] at h
      cases hrm : layout.rowMode <;>
        simp only [hrm, Option.ite_none_right_eq_some, Option.some.injEq] at h ⊢ <;>
        exact ⟨h.1, h.2⟩
  | storeMatrixTile srcAcc tid ldParamId pse pst width layout =>
      intro st st' h
      apply HWgMatrixExecWP.storeMatrixTile
      simp only [wgEval] at h
      cases hrm : layout.rowMode <;>
        simp only [hrm, Option.ite_none_right_eq_some, Option.some.injEq] at h ⊢ <;>
        exact ⟨h.1.1, h.1.2, h.2⟩
  | forLoop tag iterId trips body ih =>
      intro st st' h
      simp only [wgEval] at h
      set n := (evalPipelinedLoopLim hk.u32Params st.u32s trips).toNat with hn
      set st0 : HWgMatrixState NW := { st with
        loopIters := bvSetIdx st.loopIters (iterId % 18) 0#32
        loopLims := bvSetIdx st.loopLims (iterId % 18) (BitVec.ofNat 32 n) } with hst0
      set F : Nat → HWgMatrixState NW → Option (HWgMatrixState NW) :=
        fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          (wgEval hk NW body s).map (wgIncr iterId) else none with hF
      split at h
      · rename_i sN hN
        split at h
        · rename_i hEnd
          cases h
          refine HWgMatrixExecWP.forLoop (fun i x => loopRun F i st0 = some x) n
            (by rw [hn, BitVec.ofNat_toNat, BitVec.setWidth_eq]) (BitVec.isLt _) rfl
            (fun i hi x hx => ?_) (fun i hi x hx => ?_) (fun x hx => ?_)
          · obtain ⟨d, hd, _⟩ := loopRun_step_of_lt
              F st0 hN hi hx
            simp only [hF] at hd
            split at hd
            · assumption
            · cases hd
          · obtain ⟨d, hd, hd'⟩ := loopRun_step_of_lt
              F st0 hN hi hx
            have hd2 := hd
            simp only [hF] at hd2
            split at hd2
            · rw [Option.map_eq_some_iff] at hd2
              obtain ⟨z, hz, hzd⟩ := hd2
              refine HWgMatrixExecWP.mono (ih x z hz) (fun y hy => ?_)
              subst hy
              show loopRun F (i + 1) st0 = some (wgIncr iterId y)
              rw [hd', ← hzd]
            · cases hd2
          · have hx' := Option.some.inj (hx.symm.trans hN)
            subst hx'
            exact ⟨hEnd, rfl⟩
        · cases h
      · cases h
  | pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog ihP ih0 ih1 ihE =>
      intro st st' h
      simp only [wgEval] at h
      split at h
      · rename_i h0
        set n := (st.loopLims iterId).toNat with hn
        set G : Nat → HWgMatrixState NW → Option (HWgMatrixState NW) :=
          fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
            ((wgEval hk NW s0 s).bind (wgEval hk NW s1)).map (wgIncr iterId) else none with hG
        split at h
        · cases h
        · rename_i sP hP
          split at h
          · rename_i sN hN
            split at h
            · rename_i hEnd
              refine HWgMatrixExecWP.pipelinedLoop (fun i x => loopRun G i sP = some x)
                (fun i m => ∃ x, loopRun G i sP = some x ∧ wgEval hk NW s0 x = some m) n h0
                (by rw [hn, BitVec.ofNat_toNat, BitVec.setWidth_eq]) (BitVec.isLt _)
                (HWgMatrixExecWP.mono (ihP _ _ hP) (fun y hy => by subst hy; rfl))
                (fun i hi x hx => ?_) (fun i hi x hx => ?_) (fun i hi m hm => ?_)
                (fun x hx => ?_) (fun x hx => ?_)
              · obtain ⟨d, hd, _⟩ := loopRun_step_of_lt
                  G sP hN hi hx
                simp only [hG] at hd
                split at hd
                · assumption
                · cases hd
              · obtain ⟨d, hd, _⟩ := loopRun_step_of_lt
                  G sP hN hi hx
                simp only [hG] at hd
                split at hd
                · rw [Option.map_eq_some_iff] at hd
                  obtain ⟨z, hz, _⟩ := hd
                  rw [Option.bind_eq_some_iff] at hz
                  obtain ⟨m, hm, _⟩ := hz
                  exact HWgMatrixExecWP.mono (ih0 x m hm) (fun y hy => ⟨x, hx, hy ▸ hm⟩)
                · cases hd
              · obtain ⟨x, hx, hm0⟩ := hm
                obtain ⟨d, hd, hd'⟩ := loopRun_step_of_lt
                  G sP hN hi hx
                have hd2 := hd
                simp only [hG] at hd2
                split at hd2
                · rw [Option.map_eq_some_iff] at hd2
                  obtain ⟨z, hz, hzd⟩ := hd2
                  rw [Option.bind_eq_some_iff] at hz
                  obtain ⟨m', hm', hz1⟩ := hz
                  rw [hm0] at hm'
                  cases hm'
                  refine HWgMatrixExecWP.mono (ih1 m z hz1) (fun y hy => ?_)
                  subst hy
                  show loopRun G (i + 1) sP = some (wgIncr iterId y)
                  rw [hd', ← hzd]
                · cases hd2
              · have hx' : x = sN := Option.some.inj (hx.symm.trans hN)
                subst hx'
                exact hEnd
              · have hx' : x = sN := Option.some.inj (hx.symm.trans hN)
                subst hx'
                exact ihE _ _ h
            · cases h
          · cases h
      · cases h
  | condBranch => intro st st' h; cases h
  | loadTile => intro st st' h; cases h
  | storeTile => intro st st' h; cases h
  | loadTileTail => intro st st' h; cases h
  | storeTileTail => intro st st' h; cases h
  | tileMap => intro st st' h; cases h
  | tileReduce => intro st st' h; cases h
  | tileScan => intro st st' h; cases h
  | loadRows => intro st st' h; cases h
  | storeRows => intro st st' h; cases h

/-- **Completeness of the multi-wave matrix evaluator** (proved once): every derivation of
`HWgMatrixExecWP` for a postcondition `Q` forces a successful evaluation ending in a state that
satisfies `Q`. -/
theorem wgEval_complete {hk : HKernel} {NW : Nat} {s : HStmt} {st : HWgMatrixState NW}
    {Q : HWgMatrixState NW → Prop} (h : HWgMatrixExecWP hk NW s st Q) :
    ∃ st', wgEval hk NW s st = some st' ∧ Q st' := by
  induction h with
  | skip st hQ => exact ⟨st, rfl, hQ⟩
  | syncThreads st hQ => exact ⟨st, rfl, hQ⟩
  | mono _ hPQ ih =>
      obtain ⟨st', h1, h2⟩ := ih
      exact ⟨st', h1, hPQ _ h2⟩
  | seq P Q _ _ ih₁ ih₂ =>
      obtain ⟨st1, h1, hP⟩ := ih₁
      obtain ⟨st', h2, hQ⟩ := ih₂ st1 hP
      exact ⟨st', by simp only [wgEval, h1, Option.bind_some, h2], hQ⟩
  | parGrid _ ih => exact ih
  | tileZero dst st hQ => exact ⟨_, rfl, hQ⟩
  | stageToSmem _ _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | loadFromSmem _ _ _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | tileMapElem _ _ _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | tileRowReduce16 _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | tilePackBf16ToSmem _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | tileContract _ _ _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout
      st hQ =>
      simp only at hQ
      simp only [wgEval]
      cases hrm : layout.rowMode <;> simp only [hrm] at hQ ⊢ <;>
        exact ⟨_, ite_eq_left hQ.1, hQ.2⟩
  | storeMatrixTile srcAcc tid ldParamId pse pst width layout st hQ =>
      simp only at hQ
      simp only [wgEval]
      cases hrm : layout.rowMode <;> simp only [hrm] at hQ ⊢ <;>
        exact ⟨_, ite_eq_left ⟨hQ.1, hQ.2.1⟩, hQ.2.2⟩
  | @forLoop Inv n tag iterId trips body st Q hn hn32 h0 hIter _ hEnd ihB =>
      have hnn : (evalPipelinedLoopLim hk.u32Params st.u32s trips).toNat = n := by
        rw [hn, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hn32]
      obtain ⟨sN, hRun, hInvN⟩ := loopRun_of_inv
        (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          (wgEval hk NW body s).map (wgIncr iterId) else none) Inv n _ h0
        (fun i hi x hx => by
          obtain ⟨z, hz, hInv⟩ := ihB i hi x hx
          exact ⟨wgIncr iterId z, by simp only [hIter i hi x hx, ↓reduceIte, hz, Option.map_some],
            hInv⟩) n (Nat.le_refl n)
      obtain ⟨hIt, hQ⟩ := hEnd sN hInvN
      refine ⟨sN, ?_, hQ⟩
      simp only [wgEval, hnn, hRun, hIt, ↓reduceIte]
  | @pipelinedLoop Inv Mid n tag iterId halfTrips prolog s0 s1 epilog st Q h0 hL hn32 _ hIter _ _
      hEnd _ ihP ih0 ih1 ihE =>
      have hnn : (st.loopLims iterId).toNat = n := by
        rw [hL, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hn32]
      obtain ⟨sP, hP, hInv0⟩ := ihP
      obtain ⟨sN, hRun, hInvN⟩ := loopRun_of_inv
        (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          ((wgEval hk NW s0 s).bind (wgEval hk NW s1)).map (wgIncr iterId) else none) Inv n sP hInv0
        (fun i hi x hx => by
          obtain ⟨m, hm, hMid⟩ := ih0 i hi x hx
          obtain ⟨z, hz, hInv⟩ := ih1 i hi m hMid
          exact ⟨wgIncr iterId z, by
            simp only [hIter i hi x hx, ↓reduceIte, hm, Option.bind_some, hz, Option.map_some],
            hInv⟩) n (Nat.le_refl n)
      obtain ⟨st', hE, hQ⟩ := ihE sN hInvN
      refine ⟨st', ?_, hQ⟩
      simp only [wgEval, h0, ↓reduceIte, hnn, hP, hRun, hEnd sN hInvN, hE]

/-- Every judgment fact is a fact about the evaluated state. -/
theorem wgEval_post {hk : HKernel} {NW : Nat} {s : HStmt} {st st' : HWgMatrixState NW}
    {Q : HWgMatrixState NW → Prop} (h : HWgMatrixExecWP hk NW s st Q)
    (he : wgEval hk NW s st = some st') : Q st' := by
  obtain ⟨st'', h1, h2⟩ := wgEval_complete h
  rw [he] at h1
  cases h1
  exact h2

end Wg

-- ===========================================================================
-- 3. The single-wave evaluator
-- ===========================================================================

section Wave

variable [OpLean.Lang.HwFp]

/-- Loop-counter increment of the single-wave matrix judgment. -/
@[inline] def waveIncr (iterId : Nat) (st : HMatrixState) : HMatrixState :=
  { st with loopIters := bvSetIdx st.loopIters (iterId % 18) (st.loopIters iterId + 1#32) }

/-- **Executable evaluator of `HMatrixExecWP`** (single-wave WMMA programs). -/
def waveEval (hk : HKernel) : HStmt → HMatrixState → Option HMatrixState
  | .skip, st => some st
  | .syncThreads, st => some st
  | .seq a b, st => (waveEval hk a st).bind (waveEval hk b)
  | .parGrid _ _ _ body, st => waveEval hk body st
  | .tileZero dst, st =>
      some { st with vregs := hWriteSpan st.vregs (tileRegBase dst) dst.dwords (fun _ _ => 0#32) }
  | .loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY _ _ _ _, st =>
      let wg := if isRowByWgY then st.wgY else st.wgX
      let kTile := iterScale * (st.loopIters iterId).toNat + iterBias
      let ld := (st.u32s ldParamId).toNat
      if 2 * ((16 * wg + 16) * ld + (16 * kTile + 16)) < 2 ^ 32 then
        some { st with
         vregs := hWriteSpan st.vregs (tileRegBase dst) 4 (fun l d =>
           st.hbm (st.ptrs tid + BitVec.ofNat 64 (matTileByteOff wg kTile ld l + 4 * d))) }
      else none
  | .stageToSmem smemId src stageIdx _, st =>
      let spec := lookupSmemTile hk.smemTiles smemId
      some { st with
         lds := stageToSmemLds st.lds (spec.stageOffset stageIdx) (fun l d => st.readTile src l d) }
  | .loadFromSmem dst smemId stageIdx _ _, st =>
      let spec := lookupSmemTile hk.smemTiles smemId
      let off := spec.stageOffset stageIdx
      some { st with
         vregs := hWriteSpan st.vregs (tileRegBase dst) 8 (fun l d =>
           if d < 4 then st.lds (off + matSmemFragOff 0 l + 4 * d)
           else st.lds (off + matSmemFragOff 1 l + 4 * (d - 4))) }
  | .tileContract accDst srcA srcB accSrc _, st =>
      some { st with
        vregs := hWriteSpan st.vregs (tileRegBase accDst) 8 (wmmaTileStep st.vregs srcA srcB accSrc) }
  | .storeMatrixTile srcAcc tid ldParamId _ _ _ _, st =>
      let ld := (st.u32s ldParamId).toNat
      if 16 ≤ ld ∧ 4 * ((16 * st.wgY + 16) * ld + (16 * st.wgX + 16)) < 2 ^ 32 then
        some { st with
         hbm := matStoreHbm st.hbm (st.ptrs tid) st.wgX st.wgY ld
           (fun l ele => st.readTile srcAcc l ele) }
      else none
  | .pipelinedLoop _ iterId _ prolog s0 s1 epilog, st =>
      if st.loopIters iterId = 0#32 then
        let n := (st.loopLims iterId).toNat
        match waveEval hk prolog st with
        | none => none
        | some sP =>
            match loopRun (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
                ((waveEval hk s0 s).bind (waveEval hk s1)).map (waveIncr iterId) else none) n sP with
            | some sN =>
                if sN.loopIters iterId = BitVec.ofNat 32 n then waveEval hk epilog sN else none
            | none => none
      else none
  | _, _ => none

/-- **Soundness of the single-wave matrix evaluator** (proved once). -/
theorem waveEval_sound (hk : HKernel) :
    ∀ (s : HStmt) (st st' : HMatrixState), waveEval hk s st = some st' →
      HMatrixExecWP hk s st (· = st') := by
  intro s
  induction s with
  | skip => intro st st' h; cases h; exact .skip _ rfl
  | syncThreads => intro st st' h; cases h; exact .syncThreads _ rfl
  | seq a b iha ihb =>
      intro st st' h
      simp only [waveEval, Option.bind_eq_some_iff] at h
      obtain ⟨st1, h1, h2⟩ := h
      exact .seq (· = st1) _ (iha _ _ h1) (fun x hx => hx ▸ ihb _ _ h2)
  | parGrid tag dims waves body ih =>
      intro st st' h
      exact .parGrid (ih _ _ h)
  | tileZero dst => intro st st' h; cases h; exact .tileZero _ _ rfl
  | stageToSmem => intro st st' h; cases h; exact .stageToSmem _ _ _ _ _ rfl
  | loadFromSmem => intro st st' h; cases h; exact .loadFromSmem _ _ _ _ _ _ rfl
  | tileContract => intro st st' h; cases h; exact .tileContract _ _ _ _ _ _ rfl
  | loadMatrixTile =>
      intro st st' h
      simp only [waveEval, Option.ite_none_right_eq_some, Option.some.injEq] at h
      exact .loadMatrixTile _ _ _ _ _ _ _ _ _ _ _ _ ⟨h.1, h.2⟩
  | storeMatrixTile =>
      intro st st' h
      simp only [waveEval, Option.ite_none_right_eq_some, Option.some.injEq] at h
      exact .storeMatrixTile _ _ _ _ _ _ _ _ ⟨h.1.1, h.1.2, h.2⟩
  | pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog ihP ih0 ih1 ihE =>
      intro st st' h
      simp only [waveEval] at h
      split at h
      · rename_i h0
        set n := (st.loopLims iterId).toNat with hn
        set G : Nat → HMatrixState → Option HMatrixState :=
          fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
            ((waveEval hk s0 s).bind (waveEval hk s1)).map (waveIncr iterId) else none with hG
        split at h
        · cases h
        · rename_i sP hP
          split at h
          · rename_i sN hN
            split at h
            · rename_i hEnd
              refine HMatrixExecWP.pipelinedLoop (fun i x => loopRun G i sP = some x)
                (fun i m => ∃ x, loopRun G i sP = some x ∧ waveEval hk s0 x = some m) n h0
                (by rw [hn, BitVec.ofNat_toNat, BitVec.setWidth_eq]) (BitVec.isLt _)
                (HMatrixExecWP.mono (ihP _ _ hP) (fun y hy => by subst hy; rfl))
                (fun i hi x hx => ?_) (fun i hi x hx => ?_) (fun i hi m hm => ?_)
                (fun x hx => ?_) (fun x hx => ?_)
              · obtain ⟨d, hd, _⟩ := loopRun_step_of_lt
                  G sP hN hi hx
                simp only [hG] at hd
                split at hd
                · assumption
                · cases hd
              · obtain ⟨d, hd, _⟩ := loopRun_step_of_lt
                  G sP hN hi hx
                simp only [hG] at hd
                split at hd
                · rw [Option.map_eq_some_iff] at hd
                  obtain ⟨z, hz, _⟩ := hd
                  rw [Option.bind_eq_some_iff] at hz
                  obtain ⟨m, hm, _⟩ := hz
                  exact HMatrixExecWP.mono (ih0 x m hm) (fun y hy => ⟨x, hx, hy ▸ hm⟩)
                · cases hd
              · obtain ⟨x, hx, hm0⟩ := hm
                obtain ⟨d, hd, hd'⟩ := loopRun_step_of_lt
                  G sP hN hi hx
                have hd2 := hd
                simp only [hG] at hd2
                split at hd2
                · rw [Option.map_eq_some_iff] at hd2
                  obtain ⟨z, hz, hzd⟩ := hd2
                  rw [Option.bind_eq_some_iff] at hz
                  obtain ⟨m', hm', hz1⟩ := hz
                  rw [hm0] at hm'
                  cases hm'
                  refine HMatrixExecWP.mono (ih1 m z hz1) (fun y hy => ?_)
                  subst hy
                  show loopRun G (i + 1) sP = some (waveIncr iterId y)
                  rw [hd', ← hzd]
                · cases hd2
              · have hx' : x = sN := Option.some.inj (hx.symm.trans hN)
                subst hx'
                exact hEnd
              · have hx' : x = sN := Option.some.inj (hx.symm.trans hN)
                subst hx'
                exact ihE _ _ h
            · cases h
          · cases h
      · cases h
  | forLoop => intro st st' h; cases h
  | tileMapElem => intro st st' h; cases h
  | tileRowReduce16 => intro st st' h; cases h
  | tilePackBf16ToSmem => intro st st' h; cases h
  | condBranch => intro st st' h; cases h
  | loadTile => intro st st' h; cases h
  | storeTile => intro st st' h; cases h
  | loadTileTail => intro st st' h; cases h
  | storeTileTail => intro st st' h; cases h
  | tileMap => intro st st' h; cases h
  | tileReduce => intro st st' h; cases h
  | tileScan => intro st st' h; cases h
  | loadRows => intro st st' h; cases h
  | storeRows => intro st st' h; cases h

/-- **Completeness of the single-wave matrix evaluator** (proved once). -/
theorem waveEval_complete {hk : HKernel} {s : HStmt} {st : HMatrixState}
    {Q : HMatrixState → Prop} (h : HMatrixExecWP hk s st Q) :
    ∃ st', waveEval hk s st = some st' ∧ Q st' := by
  induction h with
  | skip st hQ => exact ⟨st, rfl, hQ⟩
  | syncThreads st hQ => exact ⟨st, rfl, hQ⟩
  | mono _ hPQ ih =>
      obtain ⟨st', h1, h2⟩ := ih
      exact ⟨st', h1, hPQ _ h2⟩
  | seq P Q _ _ ih₁ ih₂ =>
      obtain ⟨st1, h1, hP⟩ := ih₁
      obtain ⟨st', h2, hQ⟩ := ih₂ st1 hP
      exact ⟨st', by simp only [waveEval, h1, Option.bind_some, h2], hQ⟩
  | parGrid _ ih => exact ih
  | tileZero dst st hQ => exact ⟨_, rfl, hQ⟩
  | stageToSmem _ _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | loadFromSmem _ _ _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | tileContract _ _ _ _ _ st hQ => exact ⟨_, rfl, hQ⟩
  | loadMatrixTile _ _ _ _ _ _ _ _ _ _ _ st hQ =>
      simp only at hQ
      exact ⟨_, by simp only [waveEval]; exact ite_eq_left hQ.1, hQ.2⟩
  | storeMatrixTile _ _ _ _ _ _ _ st hQ =>
      simp only at hQ
      exact ⟨_, by simp only [waveEval]; exact ite_eq_left ⟨hQ.1, hQ.2.1⟩, hQ.2.2⟩
  | @pipelinedLoop Inv Mid n tag iterId halfTrips prolog s0 s1 epilog st Q h0 hL hn32 _ hIter _ _
      hEnd _ ihP ih0 ih1 ihE =>
      have hnn : (st.loopLims iterId).toNat = n := by
        rw [hL, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hn32]
      obtain ⟨sP, hP, hInv0⟩ := ihP
      obtain ⟨sN, hRun, hInvN⟩ := loopRun_of_inv
        (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          ((waveEval hk s0 s).bind (waveEval hk s1)).map (waveIncr iterId) else none) Inv n sP hInv0
        (fun i hi x hx => by
          obtain ⟨m, hm, hMid⟩ := ih0 i hi x hx
          obtain ⟨z, hz, hInv⟩ := ih1 i hi m hMid
          exact ⟨waveIncr iterId z, by
            simp only [hIter i hi x hx, ↓reduceIte, hm, Option.bind_some, hz, Option.map_some],
            hInv⟩) n (Nat.le_refl n)
      obtain ⟨st', hE, hQ⟩ := ihE sN hInvN
      refine ⟨st', ?_, hQ⟩
      simp only [waveEval, h0, ↓reduceIte, hnn, hP, hRun, hEnd sN hInvN, hE]

theorem waveEval_post {hk : HKernel} {s : HStmt} {st st' : HMatrixState}
    {Q : HMatrixState → Prop} (h : HMatrixExecWP hk s st Q)
    (he : waveEval hk s st = some st') : Q st' := by
  obtain ⟨st'', h1, h2⟩ := waveEval_complete h
  rw [he] at h1
  cases h1
  exact h2

end Wave

end OpLean.Compiler.Language
