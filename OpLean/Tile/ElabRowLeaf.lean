/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabRow

/-!
# Row elaboration: IR leaf facts (`OpLean.Tile.ElabRowLeaf`)

Closed forms of `HStmt.run` on the leaves used by row programs (multi-wave, `NW ≥ 2`):
`loadTile`, `storeTile`, `tileMap`, `tileReduce` (scalar clauses of `wgLeaf`), `tileZero` and
`tileMapElem .mov` on one-dword registers (matrix clauses through `wgEval`); the canonical
lane-ordered HBM write `wgWriteLanes` at a uniquely written address / at an unwritten address;
butterfly congruence; the tile-semantics facts of `copy view → fr` and `map`.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## Leaves -/

section Leaves

variable [HwFp]

theorem leafStep_wg (hk : HKernel) : ∀ (NW : Nat), 2 ≤ NW → ∀ (s : HStmt) (t : TState NW),
    leafStep hk NW s t = wgLeaf hk NW s t
  | 0, h, _, _ => absurd h (by omega)
  | 1, h, _, _ => absurd h (by omega)
  | _ + 2, _, _, _ => rfl

variable (hk : HKernel) {NW : Nat}

theorem ofMat_vregs (t : TState NW) (V : Fin NW → Fin 32 → Nat → BitVec 32) :
    t.ofMat { t.toMat with vregs := V } = { t with regs := V } := rfl

theorem tileRegBase_vec1 {r : Nat} (hr : r < 40) : tileRegBase (TileReg.vec r) = sReg r := by
  simp [tileRegBase, TileReg.vec, sReg, Nat.mod_eq_of_lt hr]

theorem hWriteSpan1_eq_setSReg (regs : Fin NW → Fin 32 → Nat → BitVec 32) {r : Nat} (hr : r < 40)
    (vals : Fin NW → Fin 32 → Nat → BitVec 32) :
    (fun w => hWriteSpan (regs w) (tileRegBase (TileReg.vec r)) 1 (vals w)) =
      setSReg regs r (fun w l => vals w l 0) := by
  funext w l i
  rw [hWriteSpan_eq, tileRegBase_vec1 hr]
  simp only [setSReg]
  by_cases hi : i = sReg r
  · subst hi; simp
  · rw [if_neg hi, if_neg (by omega)]

theorem run_loadTile (hNW : 2 ≤ NW) (f tid el xx : Nat) (t : TState NW) :
    HStmt.run hk NW (.loadTile (.vec f) tid el xx .b32) t =
      some { t with regs := setSReg t.regs f (fun w l =>
        t.hbm (hElemAddr64 (t.ptrs tid) t.wgX (NW * 32) 0 (w.val * 32 + l.val))) } := by
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]; rfl

theorem run_storeTile (hNW : 2 ≤ NW) (f tid el xx : Nat) (t : TState NW) :
    HStmt.run hk NW (.storeTile (.vec f) tid el xx .b32) t =
      some { t with
        hbm := wgWriteLanes t.hbm
          (fun w l => hElemAddr64 (t.ptrs tid) t.wgX (NW * 32) 0 (w.val * 32 + l.val))
          (fun w l => t.tregs w l f) } := by
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]; rfl

theorem run_tileMap (hNW : 2 ≤ NW) (d : Nat) (op : HMapOp) (srcs : List TileReg) (fl : Nat)
    (t : TState NW) :
    HStmt.run hk NW (.tileMap (.vec d) op srcs fl) t =
      some { t with regs := setSReg t.regs d (fun w l =>
        evalHMapWord op (t.tregs w l (srcs[0]?.getD (TileReg.vec d)).id)
          (t.tregs w l ((srcs[1]?.getD (srcs[0]?.getD (TileReg.vec d))).id))
          (t.tregs w l ((srcs[2]?.getD (srcs[1]?.getD (srcs[0]?.getD (TileReg.vec d)))).id))) } := by
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]; rfl

theorem run_tileReduce (hNW : 2 ≤ NW) (d s : Nat) (kind : HReduceKind) (fl stg : Nat)
    (t : TState NW) :
    ∃ lds', HStmt.run hk NW (.tileReduce (.vec d) (.vec s) kind fl stg) t =
      some { t with «lds» := lds', regs := setSReg t.regs d (fun w l =>
        butterflyTree kind (wgReduceInput t s) (max 1 stg) (w.val * 32 + l.val)) } := by
  refine ⟨fun a => if a % 4 == 0 && a / 4 < NW * 32 then butterflyTree kind (wgReduceInput t s) (max 1 stg) (a / 4) else t.lds a, ?_⟩
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]; rfl

theorem run_tileZero (hNW : 2 ≤ NW) {r : Nat} (hr : r < 40) (t : TState NW) :
    HStmt.run hk NW (.tileZero (.vec r)) t = some { t with regs := setSReg t.regs r (fun _ _ => 0#32) } := by
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]
  show (wgEval hk NW (.tileZero (.vec r)) t.toMat).map t.ofMat = _
  simp only [wgEval, Option.map_some]
  rw [ofMat_vregs]
  congr 2
  exact hWriteSpan1_eq_setSReg t.regs hr _

theorem run_mapElemMov (hNW : 2 ≤ NW) {r : Nat} (hr : r < 40) (src : HTileSrc) (t : TState NW) :
    HStmt.run hk NW (.tileMapElem (.vec r) .mov src src) t =
      some { t with regs := setSReg t.regs r (fun w l => evalHTileSrc t.toMat w l 0 src) } := by
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]
  show (wgEval hk NW (.tileMapElem (.vec r) .mov src src 1) t.toMat).map t.ofMat = _
  simp only [wgEval, Option.map_some]
  rw [ofMat_vregs]
  congr 2
  exact hWriteSpan1_eq_setSReg t.regs hr _

end Leaves

/-! ## Scalar tile registers -/

theorem setSReg_same {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (r : Nat)
    (v : Fin NW → Fin 32 → BitVec 32) (w : Fin NW) (l : Fin 32) :
    setSReg regs r v w l (sReg r) = v w l := by simp [setSReg]

theorem setSReg_ne {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) {r i : Nat}
    (v : Fin NW → Fin 32 → BitVec 32) (w : Fin NW) (l : Fin 32) (h : i ≠ sReg r) :
    setSReg regs r v w l i = regs w l i := by simp [setSReg, h]

theorem sReg_ne {a b : Nat} (h : a ≠ b) : sReg a ≠ sReg b := by simp only [sReg]; omega

theorem sReg_lt {a b : Nat} (h : a < b) : sReg a < sReg b := by simp only [sReg]; omega

/-! ## Lane-ordered HBM writes -/

theorem findSome?_unique {α β : Type} (g : α → Option β) (x0 : α) :
    ∀ (l : List α), x0 ∈ l → (∀ x ∈ l, x ≠ x0 → g x = none) → l.findSome? g = g x0
  | [], h, _ => absurd h List.not_mem_nil
  | a :: l, h, hn => by
      rw [List.findSome?_cons]
      by_cases ha : a = x0
      · subst ha
        cases hg : g a with
        | some b => rfl
        | none =>
            rw [List.findSome?_eq_none_iff]
            intro x hx
            by_cases hx0 : x = a
            · rw [hx0, hg]
            · exact hn x (List.mem_cons_of_mem _ hx) hx0
      · rw [hn a List.mem_cons_self ha]
        exact findSome?_unique g x0 l ((List.mem_cons.1 h).resolve_left (Ne.symm ha))
          (fun x hx => hn x (List.mem_cons_of_mem _ hx))

theorem find?_unique {α : Type} (q : α → Bool) (x0 : α) :
    ∀ (l : List α), x0 ∈ l → q x0 = true → (∀ x ∈ l, q x = true → x = x0) → l.find? q = some x0
  | [], h, _, _ => absurd h List.not_mem_nil
  | a :: l, h, hq, hu => by
      rw [List.find?_cons]
      by_cases ha : q a = true
      · rw [ha]; simp only [Option.some.injEq]; exact hu a List.mem_cons_self ha
      · rw [show q a = false by simpa using ha]
        have hne : a ≠ x0 := fun he => ha (he ▸ hq)
        exact find?_unique q x0 l ((List.mem_cons.1 h).resolve_left (Ne.symm hne)) hq
          (fun x hx => hu x (List.mem_cons_of_mem _ hx))

theorem wgWriteLanes_hit {NW : Nat} (hbm : BitVec 64 → BitVec 32) (adr : Fin NW → Fin 32 → BitVec 64)
    (val : Fin NW → Fin 32 → BitVec 32) (w0 : Fin NW) (l0 : Fin 32) (a : BitVec 64)
    (ha : adr w0 l0 = a) (hu : ∀ w l, adr w l = a → w = w0 ∧ l = l0) :
    wgWriteLanes hbm adr val a = val w0 l0 := by
  unfold wgWriteLanes
  have hl : (List.finRange 32).find? (fun l => adr w0 l == a) = some l0 :=
    find?_unique _ l0 _ (List.mem_finRange _) (by simp [ha])
      (fun l _ hl => (hu w0 l (by simpa using hl)).2)
  rw [findSome?_unique _ w0 _ (List.mem_finRange _) (fun w _ hw => by
    rw [List.find?_eq_none.2 (fun l _ hl => hw (hu w l (by simpa using hl)).1)]; rfl), hl]
  rfl

theorem wgWriteLanes_miss {NW : Nat} (hbm : BitVec 64 → BitVec 32) (adr : Fin NW → Fin 32 → BitVec 64)
    (val : Fin NW → Fin 32 → BitVec 32) (a : BitVec 64) (h : ∀ w l, adr w l ≠ a) :
    wgWriteLanes hbm adr val a = hbm a := by
  unfold wgWriteLanes
  rw [List.findSome?_eq_none_iff.2 (fun w _ => by
    rw [List.find?_eq_none.2 (fun l _ hl => h w l (by simpa using hl))]; rfl)]

/-! ## Butterfly congruence -/

theorem butterflyTree_congr (kind : HReduceKind) (f g : Nat → BitVec 32) :
    ∀ (k i : Nat), (∀ x, x < 2 ^ k → f (i ^^^ x) = g (i ^^^ x)) →
      butterflyTree kind f k i = butterflyTree kind g k i
  | 0, i, h => by simpa [butterflyTree] using h 0 (by simp)
  | k + 1, i, h => by
      simp only [butterflyTree]
      have hk : (2 : Nat) ^ k < 2 ^ (k + 1) := Nat.pow_lt_pow_right (by omega) (by omega)
      rw [butterflyTree_congr kind f g k (i ^^^ 2 ^ k) (fun x hx => by
            have hx' : 2 ^ k ^^^ x < 2 ^ (k + 1) :=
              Nat.xor_lt_two_pow (by omega) (by omega)
            rw [Nat.xor_assoc]; exact h _ hx'),
        butterflyTree_congr kind f g k i (fun x hx => h x (by omega))]

/-- Butterfly on a prefix: only the inputs below `2^k` matter at an index below `2^k`. -/
theorem butterflyTree_congr_lt (kind : HReduceKind) (f g : Nat → BitVec 32) (k : Nat)
    (h : ∀ x, x < 2 ^ k → f x = g x) (i : Nat) (hi : i < 2 ^ k) :
    butterflyTree kind f k i = butterflyTree kind g k i :=
  butterflyTree_congr kind f g k i (fun x hx => h _ (Nat.xor_lt_two_pow hi hx))

end OpLean.TileLang
