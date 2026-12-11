/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Scalar

/-!
# IR: agreement with the single-wave scalar judgment (`OpLean.Compiler.IR.ScalarWave`)

For a one-wave kernel with `ctaThreads = 32`, on the single-wave scalar fragment (incl. predicated
tail loads/stores) the reference interpreter `HStmt.run` agrees with the functional judgment
`HExec` through the embedding `TState.toWave`.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- Static fragment of the single-wave scalar judgment `HExec`. -/
def waveScalarFragment : HStmt → Bool
  | .skip | .syncThreads => true
  | .loadTile _ _ _ _ .b32 | .storeTile _ _ _ _ .b32 | .tileMap .. | .tileReduce ..
  | .loadTileTail .. | .storeTileTail .. => true
  | .seq a b => waveScalarFragment a && waveScalarFragment b
  | .parGrid _ _ _ b => waveScalarFragment b
  | .condBranch _ _ t e => waveScalarFragment t && waveScalarFragment e
  | _ => false

/-- Embedding of a one-wave IR state into the single-wave scalar state (`ctaThreads = 32`). -/
def TState.toWave {hk : HKernel} (h : hk.ctaThreads = 32) (t : TState 1) :
    HWaveState hk.ctaThreads :=
  ⟨t.hbm, t.lds, t.wgX, t.ptrs, t.u32s, fun l r => t.regs 0 (Fin.cast h l) (sReg r)⟩

theorem bvWriteLanes_cast {W W' : Nat} (h : W = W') (mem : BitVec 64 → BitVec 32)
    (f : Nat → BitVec 64) (g : Fin W' → BitVec 32) :
    bvWriteLanes (W := W) mem (fun l => f l.val) (fun l => g (Fin.cast h l)) =
      bvWriteLanes (W := W') mem (fun l => f l.val) g := by
  subst h; rfl

theorem tailStoreLds_cast {W W' : Nat} (h : W = W') (lds0 : Nat → BitVec 32)
    (tr : Fin W' → Nat → BitVec 32) (srcId wgX blockSize N : Nat) :
    tailStoreLds (W := W) lds0 (fun l => tr (Fin.cast h l)) srcId wgX blockSize N =
      tailStoreLds (W := W') lds0 tr srcId wgX blockSize N := by
  subst h; rfl

theorem tailWriteHbm_cast {W W' : Nat} (h : W = W') (hbm0 : BitVec 64 → BitVec 32)
    (ptr : BitVec 64) (wgX blockSize N loopOff : Nat) (val : Fin W' → BitVec 32) :
    tailWriteHbm (W := W) hbm0 ptr wgX blockSize N loopOff (fun l => val (Fin.cast h l)) =
      tailWriteHbm (W := W') hbm0 ptr wgX blockSize N loopOff val := by
  subst h; rfl

theorem toWave_setSReg {hk : HKernel} (h : hk.ctaThreads = 32) (t : TState 1) (id : Nat)
    (v : Fin 1 → Fin 32 → BitVec 32) (v' : Fin hk.ctaThreads → BitVec 32)
    (hv : ∀ l, v 0 (Fin.cast h l) = v' l) :
    TState.toWave h { t with regs := setSReg t.regs id v } =
      { TState.toWave h t with tregs := hSetReg (TState.toWave h t).tregs id v' } := by
  simp only [TState.toWave, HWaveState.mk.injEq, true_and]
  funext l r
  by_cases hr : r = id
  · subst hr; simp [setSReg, hSetReg, hv]
  · have h' : sReg r ≠ sReg id := by simp only [sReg]; omega
    simp [setSReg, hSetReg, hr, h']

section Agree

variable [OpLean.Lang.HwFp]

/-- **Agreement with the single-wave scalar judgment** (proved once). -/
theorem run_agree_wave (hk : HKernel) (h : hk.ctaThreads = 32) :
    ∀ s : HStmt, waveScalarFragment s = true → ∀ t t' : TState 1,
      s.run hk 1 t = some t' → HExec hk 0 s (t.toWave h) (t'.toWave h) := by
  intro s
  induction s with
  | skip => intro _ t t' hr; cases hr; exact .skip _
  | syncThreads => intro _ t t' hr; cases hr; exact .syncThreads _
  | seq a b iha ihb =>
      intro hf t t' hr
      simp only [waveScalarFragment, Bool.and_eq_true] at hf
      simp only [HStmt.run, Option.bind_eq_some_iff] at hr
      obtain ⟨t1, h1, h2⟩ := hr
      exact .seq (iha hf.1 _ _ h1) (ihb hf.2 _ _ h2)
  | parGrid tag dims waves body ih =>
      intro hf t t' hr
      exact .parGrid (ih hf t t' hr)
  | condBranch tag condId th el iht ihe =>
      intro hf t t' hr
      simp only [waveScalarFragment, Bool.and_eq_true] at hf
      simp only [HStmt.run] at hr
      by_cases hc : t.u32s condId ≠ 0#32
      · rw [if_pos hc] at hr
        exact .condBranch_true hc (iht hf.1 _ _ hr)
      · rw [if_neg hc] at hr
        exact .condBranch_false (not_not.1 hc) (ihe hf.2 _ _ hr)
  | loadTile dst tid elems tx width =>
      intro hf t t' hr
      cases width <;> (try simp [waveScalarFragment] at hf)
      simp only [HStmt.run, leafStep, waveLeaf, Option.some.injEq] at hr
      subst hr
      rw [toWave_setSReg h t dst.id _ _ (fun l => rfl)]
      exact .loadTile dst tid elems tx _
  | storeTile src tid elems tx width =>
      intro hf t t' hr
      cases width <;> (try simp [waveScalarFragment] at hf)
      simp only [HStmt.run, leafStep, waveLeaf, Option.some.injEq] at hr
      subst hr
      have e : TState.toWave h { t with
          hbm := bvWriteLanes t.hbm
            (fun l : Fin 32 => hElemAddr64 (t.ptrs tid) t.wgX hk.ctaThreads 0 l.val)
            (fun l => t.tregs 0 l src.id) } =
          { TState.toWave h t with
            hbm := bvWriteLanes (TState.toWave h t).hbm
              (fun l => hElemAddr64 ((TState.toWave h t).ptrs tid) (TState.toWave h t).wgX
                hk.ctaThreads 0 l.val)
              (fun l => (TState.toWave h t).tregs l src.id) } := by
        simp only [TState.toWave, HWaveState.mk.injEq, and_true]
        exact (bvWriteLanes_cast h t.hbm
          (fun k => hElemAddr64 (t.ptrs tid) t.wgX hk.ctaThreads 0 k)
          (fun l => t.tregs 0 l src.id)).symm
      rw [e]
      exact .storeTile src tid elems tx _
  | tileMap dst op srcs flops =>
      intro _ t t' hr
      simp only [HStmt.run, leafStep, waveLeaf, Option.some.injEq] at hr
      subst hr
      rw [toWave_setSReg h t dst.id _ _ (fun l => rfl)]
      exact .tileMap dst op srcs flops _
  | tileReduce dst src kind flops stages =>
      intro _ t t' hr
      simp only [HStmt.run, leafStep, waveLeaf, Option.some.injEq] at hr
      subst hr
      have hin : (fun idx => if hidx : idx < hk.ctaThreads then
            (TState.toWave h t).tregs ⟨idx, hidx⟩ src.id else 0#32) = waveReduceInput t src.id := by
        funext idx
        by_cases hi : idx < 32
        · rw [dif_pos (h ▸ hi), waveReduceInput, dif_pos hi]
          rfl
        · rw [dif_neg (by rw [h]; exact hi), waveReduceInput, dif_neg hi]
      have e : TState.toWave h { t with
          «lds» := fun a =>
            if a % 4 == 0 && a / 4 < hk.ctaThreads then
              butterflyTree kind (waveReduceInput t src.id) (max 1 stages) (a / 4)
            else t.lds a
          regs := setSReg t.regs dst.id (fun _ l =>
            butterflyTree kind (waveReduceInput t src.id) (max 1 stages) l.val) } =
          { TState.toWave h t with
            «lds» := fun a =>
              let tree := butterflyTree kind (fun idx => if hidx : idx < hk.ctaThreads then
                (TState.toWave h t).tregs ⟨idx, hidx⟩ src.id else 0#32) (max 1 stages)
              if a % 4 == 0 && a / 4 < hk.ctaThreads then tree (a / 4) else (TState.toWave h t).lds a
            tregs := hSetReg (TState.toWave h t).tregs dst.id (fun l =>
              butterflyTree kind (fun idx => if hidx : idx < hk.ctaThreads then
                (TState.toWave h t).tregs ⟨idx, hidx⟩ src.id else 0#32) (max 1 stages) l.val) } := by
        rw [hin]
        have e2 := toWave_setSReg h { t with
          «lds» := fun a =>
            if a % 4 == 0 && a / 4 < hk.ctaThreads then
              butterflyTree kind (waveReduceInput t src.id) (max 1 stages) (a / 4)
            else t.lds a } dst.id (fun _ l =>
            butterflyTree kind (waveReduceInput t src.id) (max 1 stages) l.val)
          (fun l => butterflyTree kind (waveReduceInput t src.id) (max 1 stages) l.val)
          (fun l => rfl)
        exact e2
      rw [e]
      exact .tileReduce dst src kind flops stages _
  | loadTileTail dst tid lenParamId blockSize padVal =>
      intro _ t t' hr
      simp only [HStmt.run, leafStep, waveLeaf, Option.some.injEq] at hr
      subst hr
      have e2 := toWave_setSReg h { t with
          «lds» := tailLoadLds t.lds t.hbm (t.ptrs tid) t.wgX blockSize
            (t.u32s lenParamId).toNat 0 padVal } dst.id (fun _ l =>
            if t.wgX * blockSize + l.val < (t.u32s lenParamId).toNat then
              t.hbm (hElemAddr64 (t.ptrs tid) t.wgX blockSize 0 l.val)
            else BitVec.ofNat 32 padVal)
          (fun l => if t.wgX * blockSize + l.val < (t.u32s lenParamId).toNat then
              t.hbm (hElemAddr64 (t.ptrs tid) t.wgX blockSize 0 l.val)
            else BitVec.ofNat 32 padVal) (fun l => rfl)
      rw [e2]
      exact .loadTileTail dst tid lenParamId blockSize padVal _
  | storeTileTail src tid lenParamId blockSize =>
      intro _ t t' hr
      simp only [HStmt.run, leafStep, waveLeaf, Option.some.injEq] at hr
      subst hr
      have e : TState.toWave h { t with
          «lds» := tailStoreLds t.lds (t.tregs 0) src.id t.wgX blockSize (t.u32s lenParamId).toNat
          hbm := tailWriteHbm t.hbm (t.ptrs tid) t.wgX blockSize (t.u32s lenParamId).toNat 0
            (fun l => t.tregs 0 l src.id) } =
          { TState.toWave h t with
            «lds» := tailStoreLds (TState.toWave h t).lds (TState.toWave h t).tregs src.id
              (TState.toWave h t).wgX blockSize ((TState.toWave h t).u32s lenParamId).toNat
            hbm := tailWriteHbm (TState.toWave h t).hbm ((TState.toWave h t).ptrs tid)
              (TState.toWave h t).wgX blockSize ((TState.toWave h t).u32s lenParamId).toNat 0
              (fun l => (TState.toWave h t).tregs l src.id) } := by
        simp only [TState.toWave, HWaveState.mk.injEq, and_true]
        exact ⟨(tailWriteHbm_cast h t.hbm (t.ptrs tid) t.wgX blockSize
            (t.u32s lenParamId).toNat 0 (fun l => t.tregs 0 l src.id)).symm,
          (tailStoreLds_cast h t.lds (t.tregs 0) src.id t.wgX blockSize
            (t.u32s lenParamId).toNat).symm⟩
      rw [e]
      exact .storeTileTail src tid lenParamId blockSize _
  | forLoop => intro hf; simp [waveScalarFragment] at hf
  | pipelinedLoop => intro hf; simp [waveScalarFragment] at hf
  | loadMatrixTile => intro hf; simp [waveScalarFragment] at hf
  | storeMatrixTile => intro hf; simp [waveScalarFragment] at hf
  | tileZero => intro hf; simp [waveScalarFragment] at hf
  | stageToSmem => intro hf; simp [waveScalarFragment] at hf
  | loadFromSmem => intro hf; simp [waveScalarFragment] at hf
  | tileMapElem => intro hf; simp [waveScalarFragment] at hf
  | tileRowReduce16 => intro hf; simp [waveScalarFragment] at hf
  | tilePackBf16ToSmem => intro hf; simp [waveScalarFragment] at hf
  | tileContract => intro hf; simp [waveScalarFragment] at hf
  | tileScan => intro hf; simp [waveScalarFragment] at hf
  | loadRows => intro hf; simp [waveScalarFragment] at hf
  | storeRows => intro hf; simp [waveScalarFragment] at hf

end Agree

end OpLean.Compiler.IR
