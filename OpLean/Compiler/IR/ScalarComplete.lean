/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Scalar

/-!
# IR: completeness w.r.t. the multi-wave scalar judgment (`OpLean.Compiler.IR.ScalarComplete`)

Every `HWgExec` derivation (from an embedded IR state, under the lane-window bound of the launch)
forces the reference interpreter to succeed with a final state satisfying the derivation's
postcondition. Hence every functional fact proved through `HWgExec` — in particular every store
log produced by the symbolic evaluator `symStep` (`symStep_wg_sound`) — is a fact about
`HStmt.run`: the stage-1 `tileWg` specs follow from the IR spec.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- Lane addresses of a full multi-wave tile are injective under the lane-window bound. -/
theorem wgAddr_inj (p : BitVec 64) (wgX NW : Nat)
    (hB : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32) (w₁ w₂ : Fin NW) (l₁ l₂ : Fin 32)
    (h : hElemAddr64 p wgX (NW * 32) 0 (w₁.val * 32 + l₁.val) =
      hElemAddr64 p wgX (NW * 32) 0 (w₂.val * 32 + l₂.val)) : w₁ = w₂ ∧ l₁ = l₂ := by
  unfold hElemAddr64 at h
  have hSub : BitVec.ofNat 64 (4 * (wgX * (NW * 32) + 0 + (w₁.val * 32 + l₁.val))) =
      BitVec.ofNat 64 (4 * (wgX * (NW * 32) + 0 + (w₂.val * 32 + l₂.val))) := by
    simpa using congrArg (fun x => x - p) h
  have hNat := congrArg BitVec.toNat hSub
  have h1 : w₁.val * 32 + l₁.val < NW * 32 := by have := w₁.isLt; have := l₁.isLt; omega
  have h2 : w₂.val * 32 + l₂.val < NW * 32 := by have := w₂.isLt; have := l₂.isLt; omega
  have h64 : (2 ^ 32 : Nat) < 2 ^ 64 := by decide
  have hlt1 : 4 * (wgX * (NW * 32) + 0 + (w₁.val * 32 + l₁.val)) < 2 ^ 64 := by omega
  have hlt2 : 4 * (wgX * (NW * 32) + 0 + (w₂.val * 32 + l₂.val)) < 2 ^ 64 := by omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hNat
  have hl1 := l₁.isLt
  have hl2 := l₂.isLt
  exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩

theorem wgWriteLanes_at {NW : Nat} (hbm : BitVec 64 → BitVec 32)
    (adr : Fin NW → Fin 32 → BitVec 64) (val : Fin NW → Fin 32 → BitVec 32)
    (hinj : ∀ w₁ w₂ l₁ l₂, adr w₁ l₁ = adr w₂ l₂ → w₁ = w₂ ∧ l₁ = l₂) (w : Fin NW) (l : Fin 32) :
    wgWriteLanes hbm adr val (adr w l) = val w l := by
  unfold wgWriteLanes
  split
  · rename_i v hv
    obtain ⟨w', _, hw⟩ := List.exists_of_findSome?_eq_some hv
    rw [Option.map_eq_some_iff] at hw
    obtain ⟨l', hl, rfl⟩ := hw
    have hA : adr w' l' = adr w l := by simpa using List.find?_some hl
    obtain ⟨rfl, rfl⟩ := hinj _ _ _ _ hA
    rfl
  · rename_i hn
    rw [List.findSome?_eq_none_iff] at hn
    have h1 := hn w (List.mem_finRange w)
    rw [Option.map_eq_none_iff, List.find?_eq_none] at h1
    exact absurd (by simp) (h1 l (List.mem_finRange l))

theorem wgWriteLanes_frame {NW : Nat} (hbm : BitVec 64 → BitVec 32)
    (adr : Fin NW → Fin 32 → BitVec 64) (val : Fin NW → Fin 32 → BitVec 32) (a : BitVec 64)
    (ha : ∀ w l, a ≠ adr w l) : wgWriteLanes hbm adr val a = hbm a := by
  unfold wgWriteLanes
  split
  · rename_i v hv
    obtain ⟨w', _, hw⟩ := List.exists_of_findSome?_eq_some hv
    rw [Option.map_eq_some_iff] at hw
    obtain ⟨l', hl, _⟩ := hw
    have hA : adr w' l' = a := by simpa using List.find?_some hl
    exact absurd hA.symm (ha w' l')
  · rfl

section Complete

variable [OpLean.Lang.HwFp]

/-- **Completeness w.r.t. `HWgExec`** (proved once). -/
theorem run_complete_wg (hk : HKernel) (n : Nat) :
    ∀ (s : HStmt) (hst : HWgState (n + 2) 32) (Q : HWgState (n + 2) 32 → Prop),
      HWgExec hk (n + 2) 32 0 s hst Q →
      ∀ t : TState (n + 2), t.toWg = hst →
        4 * (t.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32 →
        ∃ t', s.run hk (n + 2) t = some t' ∧ Q t'.toWg ∧ t'.wgX = t.wgX := by
  intro s hst Q h
  generalize hlo : (0 : Nat) = lo at h
  induction h with
  | skip st hq => intro t ht _; subst ht; exact ⟨t, rfl, hq, rfl⟩
  | syncThreads st hq => intro t ht _; subst ht; exact ⟨t, rfl, hq, rfl⟩
  | mono _ hPQ ih =>
      intro t ht hb
      obtain ⟨t', h1, h2, h3⟩ := ih t ht hb
      exact ⟨t', h1, hPQ _ h2, h3⟩
  | seq P Q _ _ ih₁ ih₂ =>
      intro t ht hb
      obtain ⟨t1, h1, hP, hx1⟩ := ih₁ t ht hb
      obtain ⟨t', h2, hQ, hx2⟩ := ih₂ _ hP t1 rfl (by rw [hx1]; exact hb)
      exact ⟨t', by simp only [HStmt.run, h1, Option.bind_some, h2], hQ, hx2.trans hx1⟩
  | parGrid _ ih => intro t ht hb; exact ih t ht hb
  | condBranch_true hc _ ih =>
      intro t ht hb
      subst ht
      obtain ⟨t', h1, hQ, hx⟩ := ih t rfl hb
      exact ⟨t', by simp only [HStmt.run]; rw [if_pos (show t.u32s _ ≠ 0#32 from hc)]; exact h1, hQ, hx⟩
  | condBranch_false hc _ ih =>
      intro t ht hb
      subst ht
      obtain ⟨t', h1, hQ, hx⟩ := ih t rfl hb
      have hc' : ¬ t.u32s _ ≠ 0#32 := not_not.2 hc
      exact ⟨t', by simp only [HStmt.run]; rw [if_neg hc']; exact h1, hQ, hx⟩
  | loadTile dst tid elems tx st hq =>
      intro t ht _
      subst ht hlo
      refine ⟨_, rfl, ?_, rfl⟩
      simpa only [TState.toWg, TState.tregs_eq, tregs_setSReg] using hq
  | storeTile src tid elems tx st hq =>
      intro t ht hb
      subst ht hlo
      refine ⟨_, rfl, hq _ (fun w l => wgWriteLanes_at _ _ _
        (fun w₁ w₂ l₁ l₂ hA => wgAddr_inj _ _ _ hb w₁ w₂ l₁ l₂ hA) w l)
        (fun a ha => wgWriteLanes_frame _ _ _ a ha), rfl⟩
  | tileMap dst op srcs flops st hq =>
      intro t ht _
      subst ht
      refine ⟨_, rfl, ?_, rfl⟩
      simpa only [TState.toWg, TState.tregs_eq, tregs_setSReg] using hq
  | tileReduce dst src kind flops stages st hq =>
      intro t ht _
      subst ht
      refine ⟨_, rfl, ?_, rfl⟩
      have hin : (fun idx => if hW : 0 < 32 then
            if hw : idx / 32 < n + 2 then
              t.toWg.tregs ⟨idx / 32, hw⟩ ⟨idx % 32, Nat.mod_lt _ hW⟩ src.id
            else 0#32
          else 0#32) = wgReduceInput t src.id := by
        funext idx
        rw [dite_eq_left (by decide : 0 < 32)]
        rfl
      simp only [hin] at hq
      simpa only [TState.toWg, TState.tregs_eq, tregs_setSReg, wgReduceInput] using hq

end Complete

end OpLean.Compiler.IR
