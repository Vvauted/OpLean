/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabVec

/-!
# Vector-row elaboration: IR leaf facts (`OpLean.Tile.ElabVecLeaf`)

Closed forms of `HStmt.run` on the code of vector-row programs (multi-wave, `NW ≥ 2`): row-tile
loads and stores (`rowLoadRegs` at / off its registers, `rowStoreHbm` at a uniquely written
address / at an unwritten one), blocks of element-wise maps (`setBlock`), and the **butterfly
split** `bfly_split`: a butterfly over `2^(a+b)` lanes is a butterfly over the high `b` index bits
of the butterflies over the low `a` bits — the order in which `vRed` computes it (workgroup
butterflies first, then the cross-element stages).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## Row tiles -/

section Rows

variable {NW : Nat}

theorem rowLoadRegs_other (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64) (Y R d : Nat) :
    ∀ (n e0 : Nat) (regs : Fin NW → Fin 32 → Nat → BitVec 32) (i : Nat),
      (∀ e, e < n → i ≠ sReg (d + (e0 + e))) →
      ∀ w l, rowLoadRegs hbm ptr Y R d regs e0 n w l i = regs w l i
  | 0, _, _, _, _, _, _ => rfl
  | n + 1, e0, regs, i, hi, w, l => by
      simp only [rowLoadRegs]
      rw [rowLoadRegs_other hbm ptr Y R d n (e0 + 1) _ i (fun e he => by
        have := hi (e + 1) (by omega); rw [show e0 + 1 + e = e0 + (e + 1) by omega]; exact this) w l]
      simp only [setSReg]
      rw [if_neg (by have := hi 0 (by omega); simpa using this)]

theorem rowLoadRegs_at (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64) (Y R d : Nat) :
    ∀ (n e0 : Nat) (regs : Fin NW → Fin 32 → Nat → BitVec 32) (e : Nat), e < n →
      ∀ w l, rowLoadRegs hbm ptr Y R d regs e0 n w l (sReg (d + (e0 + e))) =
        hbm (rowAddr ptr Y R (NW * 32) (e0 + e) (w.val * 32 + l.val))
  | 0, _, _, _, h, _, _ => absurd h (Nat.not_lt_zero _)
  | n + 1, e0, regs, e, he, w, l => by
      simp only [rowLoadRegs]
      rcases Nat.eq_zero_or_pos e with h0 | hpos
      · subst h0
        rw [rowLoadRegs_other hbm ptr Y R d n (e0 + 1) _ (sReg (d + (e0 + 0)))
          (fun e' _ => sReg_ne (by omega)) w l]
        simp [setSReg]
      · have := rowLoadRegs_at hbm ptr Y R d n (e0 + 1)
          (setSReg regs (d + e0) fun w l => hbm (rowAddr ptr Y R (NW * 32) e0 (w.val * 32 + l.val)))
          (e - 1) (by omega) w l
        rw [show e0 + 1 + (e - 1) = e0 + e by omega] at this
        exact this

/-- `rowStoreHbm` at an address no lane of any element writes. -/
theorem rowStoreHbm_miss (regs : Fin NW → Fin 32 → Nat → BitVec 32) (ptr : BitVec 64) (Y R s : Nat) :
    ∀ (n e0 : Nat) (hbm : BitVec 64 → BitVec 32) (a : BitVec 64),
      (∀ e' (w' : Fin NW) (l' : Fin 32), e0 ≤ e' → e' < e0 + n →
        rowAddr ptr Y R (NW * 32) e' (w'.val * 32 + l'.val) = a → False) →
      rowStoreHbm regs ptr Y R s hbm e0 n a = hbm a
  | 0, _, _, _, _ => rfl
  | n + 1, e0, hbm, a, hn => by
      simp only [rowStoreHbm]
      rw [rowStoreHbm_miss regs ptr Y R s n (e0 + 1) _ a (fun e' w' l' h1 h2 hh =>
        hn e' w' l' (by omega) (by omega) hh)]
      exact wgWriteLanes_miss _ _ _ a (fun w' l' hh => hn e0 w' l' (le_refl _) (by omega) hh)

/-- `rowStoreHbm` at an address written by exactly one lane of one element. -/
theorem rowStoreHbm_hit (regs : Fin NW → Fin 32 → Nat → BitVec 32) (ptr : BitVec 64) (Y R s : Nat) :
    ∀ (n e0 : Nat) (hbm : BitVec 64 → BitVec 32) (e : Nat) (w : Fin NW) (l : Fin 32),
      e0 ≤ e → e < e0 + n →
      (∀ e' w' l', e0 ≤ e' → e' < e0 + n →
        rowAddr ptr Y R (NW * 32) e' (w'.val * 32 + l'.val) =
          rowAddr ptr Y R (NW * 32) e (w.val * 32 + l.val) → e' = e ∧ w' = w ∧ l' = l) →
      rowStoreHbm regs ptr Y R s hbm e0 n (rowAddr ptr Y R (NW * 32) e (w.val * 32 + l.val)) =
        regs w l (sReg (s + e))
  | 0, _, _, _, _, _, h1, h2, _ => absurd h2 (by omega)
  | n + 1, e0, hbm, e, w, l, h1, h2, hu => by
      simp only [rowStoreHbm]
      by_cases he : e = e0
      · subst he
        rw [rowStoreHbm_miss regs ptr Y R s n (e + 1) _ _ (fun e' w' l' h1' h2' hh =>
          by have := (hu e' w' l' (by omega) (by omega) hh).1; omega)]
        exact wgWriteLanes_hit _ _ _ w l _ rfl (fun w' l' hh => by
          have := hu e w' l' (le_refl _) (by omega) hh; exact ⟨this.2.1, this.2.2⟩)
      · exact rowStoreHbm_hit regs ptr Y R s n (e0 + 1) _ e w l (by omega) (by omega)
          (fun e' w' l' h1' h2' hh => hu e' w' l' (by omega) (by omega) hh)

end Rows

/-! ## IR leaves -/

section Leaves

variable [HwFp] (hk : HKernel) {NW : Nat}

theorem run_loadRows (hNW : 2 ≤ NW) (d tid R k : Nat) (t : TState NW) :
    HStmt.run hk NW (.loadRows (.vec d) tid R k) t =
      some { t with regs := rowLoadRegs t.hbm (t.ptrs tid) t.wgY R d t.regs 0 k } := by
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]; rfl

theorem run_storeRows (hNW : 2 ≤ NW) (d tid R k : Nat) (t : TState NW) :
    HStmt.run hk NW (.storeRows (.vec d) tid R k) t =
      some { t with hbm := rowStoreHbm t.regs (t.ptrs tid) t.wgY R d t.hbm 0 k } := by
  show leafStep hk NW _ t = _
  rw [leafStep_wg hk NW hNW]; rfl

theorem run_seqN_succ (f : Nat → HStmt) (n : Nat) (t : TState NW) :
    HStmt.run hk NW (seqN f (n + 1)) t = (HStmt.run hk NW (seqN f n) t).bind (HStmt.run hk NW (f n)) :=
  rfl

end Leaves

/-! ## Register blocks -/

/-- Registers `dst + e` (`e < n`) set to `V e`. -/
def setBlock {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (dst : Nat)
    (V : Nat → Fin NW → Fin 32 → BitVec 32) : Nat → Fin NW → Fin 32 → Nat → BitVec 32
  | 0 => regs
  | n + 1 => setSReg (setBlock regs dst V n) (dst + n) (V n)

theorem setBlock_at {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (dst : Nat)
    (V : Nat → Fin NW → Fin 32 → BitVec 32) :
    ∀ (n e : Nat), e < n → ∀ w l, setBlock regs dst V n w l (sReg (dst + e)) = V e w l
  | 0, _, h, _, _ => absurd h (Nat.not_lt_zero _)
  | n + 1, e, h, w, l => by
      simp only [setBlock]
      by_cases he : e = n
      · subst he; rw [setSReg_same]
      · rw [setSReg_ne _ _ _ _ (sReg_ne (by omega))]
        exact setBlock_at regs dst V n e (by omega) w l

theorem setBlock_other {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (dst : Nat)
    (V : Nat → Fin NW → Fin 32 → BitVec 32) :
    ∀ (n i : Nat), (∀ e, e < n → i ≠ sReg (dst + e)) → ∀ w l, setBlock regs dst V n w l i = regs w l i
  | 0, _, _, _, _ => rfl
  | n + 1, i, h, w, l => by
      simp only [setBlock]
      rw [setSReg_ne _ _ _ _ (h n (by omega))]
      exact setBlock_other regs dst V n i (fun e he => h e (by omega)) w l

/-- Below the block nothing changes. -/
theorem setBlock_low {NW : Nat} (regs : Fin NW → Fin 32 → Nat → BitVec 32) (dst : Nat)
    (V : Nat → Fin NW → Fin 32 → BitVec 32) (n i : Nat) (hi : i < sReg dst) (w : Fin NW) (l : Fin 32) :
    setBlock regs dst V n w l i = regs w l i :=
  setBlock_other regs dst V n i (fun e _ h => by subst h; simp only [sReg] at hi; omega) w l

section Map

variable [HwFp] (hk : HKernel) {NW : Nat}

/-- **A block of element-wise maps** whose sources lie outside the destination block. -/
theorem run_vMapN (hNW : 2 ≤ NW) (k dst : Nat) (op : HMapOp) (srcs : List (Nat × Bool)) (fl : Nat)
    (hsrc : ∀ r ∈ srcs, ∀ e, e < k → ∀ e', e' < e → oreg r e ≠ dst + e') (t : TState NW) :
    HStmt.run hk NW (vMapN k dst op srcs fl) t =
      some { t with regs := setBlock t.regs dst (fun e w l =>
        let rs := srcs.map fun r => TileReg.vec (oreg r e)
        let r0 := rs[0]?.getD (TileReg.vec (dst + e))
        let r1 := rs[1]?.getD r0
        let r2 := rs[2]?.getD r1
        evalHMapWord op (t.tregs w l r0.id) (t.tregs w l r1.id) (t.tregs w l r2.id)) k } := by
  unfold vMapN
  generalize hV : (fun e (w : Fin NW) (l : Fin 32) =>
        let rs := srcs.map fun r => TileReg.vec (oreg r e)
        let r0 := rs[0]?.getD (TileReg.vec (dst + e))
        let r1 := rs[1]?.getD r0
        let r2 := rs[2]?.getD r1
        evalHMapWord op (t.tregs w l r0.id) (t.tregs w l r1.id) (t.tregs w l r2.id)) = V
  induction k with
  | zero => rfl
  | succ n ih =>
      rw [run_seqN_succ, ih (fun r hr e he e' he' => hsrc r hr e (by omega) e' he'),
        Option.bind_some, run_tileMap hk hNW]
      congr 2
      simp only [setBlock]
      congr 1
      funext w l
      conv_rhs => rw [← hV]
      -- the sources of element `n` are unchanged by the previous maps of the block
      have hS : ∀ (j : Nat), (∀ e', e' < n → j ≠ dst + e') →
          setBlock t.regs dst V n w l (sReg j) = t.regs w l (sReg j) := fun j hj =>
        setBlock_other _ _ _ _ _ (fun e he h => hj e he (by simp only [sReg] at h; omega)) w l
      have hlist : ∀ (m : Nat) (r : TileReg), r ∈ (srcs.map fun r => TileReg.vec (oreg r n)) →
          ∀ e', e' < n → r.id ≠ dst + e' := by
        intro m r hr e' he'
        simp only [List.mem_map] at hr
        obtain ⟨r0, hr0, rfl⟩ := hr
        exact hsrc r0 hr0 n (by omega) e' he'
      simp only [TState.tregs]
      generalize hrs : (srcs.map fun r => TileReg.vec (oreg r n)) = rs at hlist ⊢
      have hg : ∀ (x : TileReg), (x ∈ rs ∨ x = TileReg.vec (dst + n)) →
          setBlock t.regs dst V n w l (sReg x.id) = t.regs w l (sReg x.id) := by
        rintro x (hx | rfl)
        · exact hS x.id (hlist 0 x hx)
        · exact hS _ (fun e' he' h => by simp only [TileReg.vec] at h; omega)
      have hmem : ∀ (i : Nat) (d : TileReg), (d ∈ rs ∨ d = TileReg.vec (dst + n)) →
          (rs[i]?.getD d ∈ rs ∨ rs[i]?.getD d = TileReg.vec (dst + n)) := by
        intro i d hd
        cases h : rs[i]? with
        | none => simpa using hd
        | some x => left; exact List.mem_of_getElem? h
      have h0 := hmem 0 _ (Or.inr rfl)
      have h1 := hmem 1 _ h0
      have h2 := hmem 2 _ h1
      rw [hg _ h0, hg _ h1, hg _ h2]

end Map

/-! ## The butterfly split -/

theorem testBit_mul_pow_add (x y a i : Nat) (hy : y < 2 ^ a) :
    (x * 2 ^ a + y).testBit i = if i < a then y.testBit i else x.testBit (i - a) := by
  by_cases hi : i < a
  · rw [if_pos hi]
    have hmod : (x * 2 ^ a + y) % 2 ^ a = y := by
      rw [Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hy]
    have h := Nat.testBit_mod_two_pow (x * 2 ^ a + y) a i
    rw [hmod] at h
    rw [h]; simp [hi]
  · rw [if_neg hi]
    have hdiv : (x * 2 ^ a + y) / 2 ^ a = x := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos a), Nat.div_eq_of_lt hy,
        Nat.zero_add]
    have := Nat.testBit_div_two_pow (x * 2 ^ a + y) (n := a) (i := i - a)
    rw [hdiv, show i - a + a = i by omega] at this
    exact this.symm

theorem xor_two_pow_split (e L a s : Nat) (hL : L < 2 ^ a) :
    (e * 2 ^ a + L) ^^^ 2 ^ (a + s) = (e ^^^ 2 ^ s) * 2 ^ a + L := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, testBit_mul_pow_add _ _ _ _ hL, testBit_mul_pow_add _ _ _ _ hL,
    Nat.testBit_two_pow]
  by_cases hi : i < a
  · simp only [if_pos hi]
    have : a + s ≠ i := by omega
    simp [this]
  · simp only [if_neg hi, Nat.testBit_xor, Nat.testBit_two_pow]
    by_cases h2 : a + s = i
    · rw [decide_eq_true h2, decide_eq_true (show s = i - a by omega)]
    · rw [decide_eq_false h2, decide_eq_false (show ¬ s = i - a by omega)]

theorem xor_low_split (e L a x : Nat) (hL : L < 2 ^ a) (hx : x < 2 ^ a) :
    (e * 2 ^ a + L) ^^^ x = e * 2 ^ a + (L ^^^ x) := by
  apply Nat.eq_of_testBit_eq
  intro i
  have hLx : L ^^^ x < 2 ^ a := Nat.xor_lt_two_pow hL hx
  rw [Nat.testBit_xor, testBit_mul_pow_add _ _ _ _ hL, testBit_mul_pow_add _ _ _ _ hLx]
  by_cases hi : i < a
  · simp only [if_pos hi, Nat.testBit_xor]
  · simp only [if_neg hi]
    have : x.testBit i = false := by
      apply Nat.testBit_lt_two_pow
      exact lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) (by omega))
    rw [this, Bool.xor_false]

/-- A butterfly of depth `k ≤ a` at `e · 2^a + L` only sees the block `e`. -/
theorem bfly_low (kind : HReduceKind) (f : Nat → BitVec 32) (a e : Nat) :
    ∀ (k L : Nat), k ≤ a → L < 2 ^ a →
      butterflyTree kind f k (e * 2 ^ a + L) = butterflyTree kind (fun L' => f (e * 2 ^ a + L')) k L
  | 0, _, _, _ => rfl
  | k + 1, L, hk, hL => by
      have h2k : 2 ^ k < 2 ^ a := Nat.pow_lt_pow_right (by omega) (by omega)
      simp only [butterflyTree]
      rw [xor_low_split e L a _ hL h2k, bfly_low kind f a e k _ (by omega) (Nat.xor_lt_two_pow hL h2k),
        bfly_low kind f a e k L (by omega) hL]

/-- **Butterfly split**: the butterfly over `2^(a+b)` lanes at `e · 2^a + L` (`L < 2^a`) is the
butterfly over `e` of the butterflies over the low `a` bits. -/
theorem bfly_split (kind : HReduceKind) (f : Nat → BitVec 32) (a : Nat) :
    ∀ (b e L : Nat), L < 2 ^ a →
      butterflyTree kind f (a + b) (e * 2 ^ a + L) =
        butterflyTree kind (fun e' => butterflyTree kind (fun L' => f (e' * 2 ^ a + L')) a L) b e
  | 0, e, L, hL => by
      simp only [Nat.add_zero]
      exact bfly_low kind f a e a L (le_refl _) hL
  | b + 1, e, L, hL => by
      rw [show a + (b + 1) = (a + b) + 1 by omega]
      simp only [butterflyTree]
      rw [xor_two_pow_split e L a b hL, bfly_split kind f a b _ L hL, bfly_split kind f a b e L hL]

end OpLean.TileLang
