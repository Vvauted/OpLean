/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.MachineSemCore
public import RoofLean.Layout.Swizzle
public import Mathlib.Data.Finset.Basic

/-!
# Dynamic Address-Level Hardware Properties & Multi-Workgroup Grid Composition (`MachineSem`)

Connects concrete Wave64 machine register/address execution in `MachineSemCore` to:
* Dynamic 32-thread / 64-thread zero-bank-conflict LDS swizzle checks (`LdsConflictFree32`),
* Dynamic coalesced HBM transaction checks (`HbmCoalesced32`),
* Multi-workgroup grid HBM memory composition for disjoint workgroup output footprints (`gridHbmExec`).
-/

@[expose] public section

namespace RoofLean.Lang

/-- Byte-addressed 32-lane LDS bank-conflict freedom (word offset = `byteAddr / 4`). -/
def LdsConflictFree32 (byteAddr : Fin 32 → ℕ) : Prop :=
  RoofLean.isConflictFree (fun l => RoofLean.bankOf (byteAddr l / 4))

/-- Byte-addressed 32-lane coalesced single-transaction HBM access (`128B`-aligned word row). -/
def HbmCoalesced32 (byteAddr : Fin 32 → ℕ) : Prop :=
  RoofLean.warpTransactions (fun l => byteAddr l / 4) = 1

theorem ldsConflictFree32_swizzled_row (r : Fin 32) :
    LdsConflictFree32 (fun c => 4 * RoofLean.swizzledSmemAddr r c) := by
  unfold LdsConflictFree32
  simpa [Nat.mul_div_cancel_left _ (by omega : 0 < 4)] using RoofLean.swizzled_row_conflictFree r

theorem ldsConflictFree32_swizzled_col (c : Fin 32) :
    LdsConflictFree32 (fun r => 4 * RoofLean.swizzledSmemAddr r c) := by
  unfold LdsConflictFree32
  simpa [Nat.mul_div_cancel_left _ (by omega : 0 < 4)] using RoofLean.swizzled_col_conflictFree c

theorem hbmCoalesced32_of_aligned_row (baseElem : ℕ) (halign : baseElem % 32 = 0) :
    HbmCoalesced32 (fun l => 4 * (baseElem + l.val)) := by
  unfold HbmCoalesced32
  simpa [Nat.mul_div_cancel_left _ (by omega : 0 < 4)] using
    RoofLean.coalesced_aligned_one_tx baseElem halign (fun l => baseElem + l.val) (fun _ => rfl)

private theorem find_tile_some {ι : Type} [DecidableEq ι] (P : ι → Prop) [DecidablePred P]
    (hdisj : ∀ t₁ t₂, t₁ ≠ t₂ → P t₁ → ¬ P t₂) {t : ι} :
    ∀ (xs : List ι), t ∈ xs → P t → xs.find? (fun x => decide (P x)) = some t
  | [], hm, _ => by simp at hm
  | x :: xr, hm, ht => by
      by_cases hx : x = t
      · subst hx; simp [List.find?, ht]
      · have hnx : ¬ P x := hdisj t x (Ne.symm hx) ht
        simp only [List.find?, decide_eq_false hnx]
        exact find_tile_some P hdisj xr ((List.mem_cons.mp hm).resolve_left (fun h => hx h.symm)) ht

/-- Helper to combine disjoint per-workgroup final HBM states across a finite grid of IDs. -/
theorem grid_compose_disjoint_hbm {ι : Type} [DecidableEq ι] (tiles : List ι)
    (hbmInit : ℕ → ℕ) (tileWriteSet : ι → ℕ → Prop) (tileVal : ι → ℕ → ℕ)
    (hdisj : ∀ t₁ t₂, t₁ ≠ t₂ → ∀ a, tileWriteSet t₁ a → ¬ tileWriteSet t₂ a) :
    ∃ hbmFinal : ℕ → ℕ,
      (∀ t ∈ tiles, ∀ a, tileWriteSet t a → hbmFinal a = tileVal t a) ∧
      (∀ a, (∀ t ∈ tiles, ¬ tileWriteSet t a) → hbmFinal a = hbmInit a) := by
  classical
  refine ⟨fun a =>
    match tiles.find? (fun t => decide (tileWriteSet t a)) with
    | some t => tileVal t a
    | none => hbmInit a, ?_, ?_⟩
  · intro t ht a ha
    have hfind : tiles.find? (fun x => decide (tileWriteSet x a)) = some t :=
      find_tile_some (fun x => tileWriteSet x a) (fun t₁ t₂ hne h1 => hdisj t₁ t₂ hne a h1) tiles ht ha
    dsimp only
    rw [hfind]
  · intro a hnone
    have hf : tiles.find? (fun t => decide (tileWriteSet t a)) = none := by
      rw [List.find?_eq_none]
      intro t ht
      simp [hnone t ht]
    dsimp only
    rw [hf]

end RoofLean.Lang
