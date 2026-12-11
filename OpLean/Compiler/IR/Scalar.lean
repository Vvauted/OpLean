/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Semantics

/-!
# IR: agreement with the scalar judgments (`OpLean.Compiler.IR.Scalar`)

On the scalar tile fragments (tile loads/stores, maps, butterfly reductions through LDS,
conditionals) the reference interpreter `HStmt.run` agrees with the multi-wave scalar judgment
`HWgExec` (through the embedding `TState.toWg`, scalar tile register `r` = VGPR `8 + 4 r`).
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- Static fragment of the multi-wave scalar judgment `HWgExec`. -/
def wgScalarFragment : HStmt → Bool
  | .skip | .syncThreads => true
  | .loadTile _ _ _ _ .b32 | .storeTile _ _ _ _ .b32 | .tileMap .. | .tileReduce .. => true
  | .seq a b => wgScalarFragment a && wgScalarFragment b
  | .parGrid _ _ _ b => wgScalarFragment b
  | .condBranch _ _ t e => wgScalarFragment t && wgScalarFragment e
  | _ => false

theorem TState.tregs_eq {NW : Nat} (t : TState NW) :
    t.tregs = fun w l r => t.regs w l (sReg r) := rfl

/-- Writing scalar tile register `id` is `hSetWgReg` on the scalar view. -/
theorem tregs_setSReg {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (id : Nat)
    (v : Fin NW → Fin 32 → BitVec 32) :
    (fun w l r => setSReg regs id v w l (sReg r)) =
      hSetWgReg (fun w l r => regs w l (sReg r)) id v := by
  funext w l r
  by_cases h : r = id
  · subst h; simp [setSReg, hSetWgReg]
  · have h' : sReg r ≠ sReg id := by simp only [sReg]; omega
    simp [setSReg, hSetWgReg, h, h']

/-- Any HBM meeting the window and frame conditions of a multi-wave store is the canonical one. -/
theorem eq_wgWriteLanes {NW : Nat} (hbm out : BitVec 64 → BitVec 32)
    (adr : Fin NW → Fin 32 → BitVec 64) (val : Fin NW → Fin 32 → BitVec 32)
    (hW : ∀ w l, out (adr w l) = val w l)
    (hF : ∀ a, (∀ w l, a ≠ adr w l) → out a = hbm a) :
    out = wgWriteLanes hbm adr val := by
  funext a
  unfold wgWriteLanes
  split
  · rename_i v hv
    obtain ⟨w, _, hw⟩ := List.exists_of_findSome?_eq_some hv
    rw [Option.map_eq_some_iff] at hw
    obtain ⟨l, hl, rfl⟩ := hw
    have hA : adr w l = a := by simpa using List.find?_some hl
    rw [← hA, hW]
  · rename_i hn
    apply hF
    intro w l hal
    rw [List.findSome?_eq_none_iff] at hn
    have h1 := hn w (List.mem_finRange w)
    rw [Option.map_eq_none_iff, List.find?_eq_none] at h1
    exact h1 l (List.mem_finRange l) (by simp [hal])

section Agree

variable [OpLean.Lang.HwFp]

/-- **Agreement with the multi-wave scalar judgment** (proved once): on the scalar fragment, a
successful run is an `HWgExec` derivation on the embedded state ending in the embedded result. -/
theorem run_agree_wg (hk : HKernel) (n : Nat) :
    ∀ s : HStmt, wgScalarFragment s = true → ∀ t t' : TState (n + 2),
      s.run hk (n + 2) t = some t' → HWgExec hk (n + 2) 32 0 s t.toWg (· = t'.toWg) := by
  intro s
  induction s with
  | skip => intro _ t t' h; cases h; exact .skip _ rfl
  | syncThreads => intro _ t t' h; cases h; exact .syncThreads _ rfl
  | seq a b iha ihb =>
      intro hf t t' h
      simp only [wgScalarFragment, Bool.and_eq_true] at hf
      simp only [HStmt.run, Option.bind_eq_some_iff] at h
      obtain ⟨t1, h1, h2⟩ := h
      exact .seq (· = t1.toWg) _ (iha hf.1 _ _ h1) (fun x hx => hx ▸ ihb hf.2 _ _ h2)
  | parGrid tag dims waves body ih =>
      intro hf t t' h
      exact .parGrid (ih hf t t' h)
  | condBranch tag condId th el iht ihe =>
      intro hf t t' h
      simp only [wgScalarFragment, Bool.and_eq_true] at hf
      simp only [HStmt.run] at h
      by_cases hc : t.u32s condId ≠ 0#32
      · rw [if_pos hc] at h
        exact .condBranch_true hc (iht hf.1 _ _ h)
      · rw [if_neg hc] at h
        exact .condBranch_false (not_not.1 hc) (ihe hf.2 _ _ h)
  | loadTile dst tid elems tx width =>
      intro hf t t' h
      cases width <;> (try simp [wgScalarFragment] at hf)
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at h
      subst h
      exact .loadTile dst tid elems tx _
        (by simp only [TState.toWg, TState.tregs_eq, tregs_setSReg])
  | storeTile src tid elems tx width =>
      intro hf t t' h
      cases width <;> (try simp [wgScalarFragment] at hf)
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at h
      subst h
      refine .storeTile src tid elems tx _ (fun out hW hF => ?_)
      have := eq_wgWriteLanes t.hbm out _ _ hW hF
      subst this
      rfl
  | tileMap dst op srcs flops =>
      intro _ t t' h
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at h
      subst h
      exact .tileMap dst op srcs flops _
        (by simp only [TState.toWg, TState.tregs_eq, tregs_setSReg])
  | tileReduce dst src kind flops stages =>
      intro _ t t' h
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at h
      subst h
      refine .tileReduce dst src kind flops stages _ ?_
      have hin : (fun idx => if hW : 0 < 32 then
            if hw : idx / 32 < n + 2 then
              t.toWg.tregs ⟨idx / 32, hw⟩ ⟨idx % 32, Nat.mod_lt _ hW⟩ src.id
            else 0#32
          else 0#32) = wgReduceInput t src.id := by
        funext idx
        rw [dite_eq_left (by decide : 0 < 32)]
        rfl
      simp only [hin]
      simp only [TState.toWg, TState.tregs_eq, tregs_setSReg, wgReduceInput]
  | forLoop => intro hf; simp [wgScalarFragment] at hf
  | pipelinedLoop => intro hf; simp [wgScalarFragment] at hf
  | loadMatrixTile => intro hf; simp [wgScalarFragment] at hf
  | storeMatrixTile => intro hf; simp [wgScalarFragment] at hf
  | loadTileTail => intro hf; simp [wgScalarFragment] at hf
  | storeTileTail => intro hf; simp [wgScalarFragment] at hf
  | tileZero => intro hf; simp [wgScalarFragment] at hf
  | stageToSmem => intro hf; simp [wgScalarFragment] at hf
  | loadFromSmem => intro hf; simp [wgScalarFragment] at hf
  | tileMapElem => intro hf; simp [wgScalarFragment] at hf
  | tileRowReduce16 => intro hf; simp [wgScalarFragment] at hf
  | tilePackBf16ToSmem => intro hf; simp [wgScalarFragment] at hf
  | tileContract => intro hf; simp [wgScalarFragment] at hf
  | tileScan => intro hf; simp [wgScalarFragment] at hf
  | loadRows => intro hf; simp [wgScalarFragment] at hf
  | storeRows => intro hf; simp [wgScalarFragment] at hf

end Agree

end OpLean.Compiler.IR
