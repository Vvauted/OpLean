/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabBasic

/-!
# Tile elaboration: register-level leaf lemmas (`OpLean.Tile.ElabLeaf`)

IR-side facts used by the leaf simulations: the `seqN` invariant rule, the frame predicate `Same`,
congruence of `AccRep`, the accumulator zeroing loop, the epilogue on one accumulator register
(`epiStmt_spec`), WMMA operand extraction from loaded LDS fragments (`extract_of_loaded`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

variable [HwFp]

/-! ## `seqN` -/

theorem wgEval_seqN {hk : HKernel} {NW : Nat} (f : Nat → HStmt) (Inv : Nat → HWgMatrixState NW → Prop) :
    ∀ n, (∀ k m, k < n → Inv k m → ∃ m', wgEval hk NW (f k) m = some m' ∧ Inv (k + 1) m') →
      ∀ m, Inv 0 m → ∃ m', wgEval hk NW (seqN f n) m = some m' ∧ Inv n m'
  | 0, _, m, h => ⟨m, rfl, h⟩
  | n + 1, hs, m, h => by
      obtain ⟨m1, h1, hI1⟩ := wgEval_seqN f Inv n (fun k m hk hI => hs k m (by omega) hI) m h
      obtain ⟨m2, h2, hI2⟩ := hs n m1 (by omega) hI1
      exact ⟨m2, by simp only [seqN, wgEval, h1, Option.bind_some, h2], hI2⟩

omit [HwFp] in
theorem wgMatFragment_seqN (f : Nat → HStmt) (hf : ∀ k, wgMatFragment (f k) = true) :
    ∀ n, wgMatFragment (seqN f n) = true
  | 0 => rfl
  | n + 1 => by simp [seqN, wgMatFragment, wgMatFragment_seqN f hf n, hf n]

/-! ## Frame predicate -/

/-- The control/launch fields of two matrix states agree. -/
structure Same {NW : Nat} (m m' : HWgMatrixState NW) : Prop where
  wgX : m'.wgX = m.wgX
  wgY : m'.wgY = m.wgY
  ptrs : m'.ptrs = m.ptrs
  u32s : m'.u32s = m.u32s
  iters : m'.loopIters = m.loopIters

omit [HwFp] in
theorem Same.refl {NW : Nat} (m : HWgMatrixState NW) : Same m m := ⟨rfl, rfl, rfl, rfl, rfl⟩

omit [HwFp] in
theorem Same.trans {NW : Nat} {m₁ m₂ m₃ : HWgMatrixState NW} (h₁ : Same m₁ m₂) (h₂ : Same m₂ m₃) :
    Same m₁ m₃ :=
  ⟨h₂.wgX.trans h₁.wgX, h₂.wgY.trans h₁.wgY, h₂.ptrs.trans h₁.ptrs, h₂.u32s.trans h₁.u32s,
    h₂.iters.trans h₁.iters⟩

/-! ## Accumulator registers -/

omit [HwFp] in
theorem idx_lt {sr sc ra cb : Nat} (h1 : sr < ra) (h2 : sc < cb) : sr * cb + sc < ra * cb := by
  have : (sr + 1) * cb ≤ ra * cb := Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul, Nat.one_mul] at this; omega

omit [HwFp] in
theorem AccRep.congr {NW : Nat} {g : AccGeo} {base : Nat} {T : Tile}
    {v v' : Fin NW → Fin 32 → Nat → BitVec 32} (h : AccRep NW g base T v) (hb : base + g.n ≤ 28)
    (hv : ∀ w l x, 16 + 8 * base ≤ x → x < 16 + 8 * (base + g.n) → v' w l x = v w l x) :
    AccRep NW g base T v' := by
  intro w l sr sc ele hsr hsc he
  have hi := idx_lt hsr hsc
  have hn : g.n = g.ra * g.cb := rfl
  have h1 := h w l sr sc ele hsr hsc he
  rw [tileRegBase_acc _ (by omega)] at h1 ⊢
  rw [hv w l _ (by omega) (by omega)]
  exact h1

namespace CtxOk

variable {c : ECtx} {p : Prog} (hc : CtxOk c p)
include hc

omit [HwFp] in
theorem a0_le (f : Nat) : c.a0 ≤ c.accBase f := by rw [c.accBase_eq]; omega

omit [HwFp] in
theorem acc_lt28 {f : Nat} {g : AccGeo} (hg : c.geos[f]? = some g) : c.accBase f + g.n ≤ 28 := by
  have := c.acc_le hg; have := hc.regs; omega

omit [HwFp] in
theorem acc_sep {f f' : Nat} {g g' : AccGeo} (hg : c.geos[f]? = some g) (hg' : c.geos[f']? = some g')
    (hne : f ≠ f') : c.accBase f + g.n ≤ c.accBase f' ∨ c.accBase f' + g'.n ≤ c.accBase f := by
  rcases Nat.lt_or_gt_of_ne hne with h | h
  · exact Or.inl (c.acc_disj hg h)
  · exact Or.inr (c.acc_disj hg' h)

omit [HwFp] in
/-- A register update outside every accumulator span keeps all fragment representations. -/
theorem frags_keep_low {st : BState} {v v' : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : ∀ f g T, c.geos[f]? = some g → st.fr f = some T → AccRep p.waves g (c.accBase f) T v)
    (hv : ∀ w l x, 16 + 8 * c.a0 ≤ x → v' w l x = v w l x) :
    ∀ f g T, c.geos[f]? = some g → st.fr f = some T → AccRep p.waves g (c.accBase f) T v' := by
  intro f g T hg hT
  refine AccRep.congr (h f g T hg hT) (hc.acc_lt28 hg) fun w l x h1 _ => hv w l x ?_
  have := hc.a0_le f; omega

omit [HwFp] in
/-- An update of fragment `f₀`'s span (and of the low registers) keeps the other fragments. -/
theorem frags_keep_other {st st' : BState} {f₀ : Nat} {g₀ : AccGeo} (hg₀ : c.geos[f₀]? = some g₀)
    {v v' : Fin p.waves → Fin 32 → Nat → BitVec 32}
    (h : ∀ f g T, c.geos[f]? = some g → st.fr f = some T → AccRep p.waves g (c.accBase f) T v)
    (hst : ∀ f, f ≠ f₀ → st'.fr f = st.fr f)
    (hv : ∀ w l x, 16 + 8 * c.a0 ≤ x → (x < 16 + 8 * c.accBase f₀ ∨ 16 + 8 * (c.accBase f₀ + g₀.n) ≤ x) →
      v' w l x = v w l x)
    (hnew : ∀ T, st'.fr f₀ = some T → AccRep p.waves g₀ (c.accBase f₀) T v') :
    ∀ f g T, c.geos[f]? = some g → st'.fr f = some T → AccRep p.waves g (c.accBase f) T v' := by
  intro f g T hg hT
  by_cases hf : f = f₀
  · subst hf; rw [hg₀] at hg; cases hg; exact hnew T hT
  · rw [hst f hf] at hT
    refine AccRep.congr (h f g T hg hT) (hc.acc_lt28 hg) fun w l x h1 h2 => hv w l x ?_ ?_
    · have := hc.a0_le f; omega
    · rcases hc.acc_sep hg hg₀ hf with h3 | h3 <;> omega

end CtxOk

/-! ## Zeroing an accumulator -/

omit [HwFp] in
theorem hWriteSpan_out (v : Fin 32 → Nat → BitVec 32) {base count x : Nat}
    {vals : Fin 32 → Nat → BitVec 32} (l : Fin 32) (h : x < base ∨ base + count ≤ x) :
    hWriteSpan v base count vals l x = v l x := by
  rcases h with h | h
  · exact hWriteSpan_lt _ l h
  · exact hWriteSpan_ge _ l h

theorem zero_loop (hk : HKernel) (NW base n : Nat) (hb : base + n ≤ 28) (m : HWgMatrixState NW) :
    ∃ m', wgEval hk NW (seqN (fun k => .tileZero (TileReg.acc (base + k) 8)) n) m = some m' ∧
      Same m m' ∧ m'.hbm = m.hbm ∧ m'.lds = m.lds ∧
      ∀ w l x, m'.vregs w l x = if 16 + 8 * base ≤ x ∧ x < 16 + 8 * (base + n) then 0#32 else m.vregs w l x := by
  have := wgEval_seqN (hk := hk) (fun k => .tileZero (TileReg.acc (base + k) 8))
    (fun k m' => Same m m' ∧ m'.hbm = m.hbm ∧ m'.lds = m.lds ∧
      ∀ w l x, m'.vregs w l x = if 16 + 8 * base ≤ x ∧ x < 16 + 8 * (base + k) then 0#32 else m.vregs w l x) n
    (fun k m' hk' ⟨hs, hh, hl, hv⟩ => ⟨_, rfl, ⟨hs.wgX, hs.wgY, hs.ptrs, hs.u32s, hs.iters⟩, hh, hl, fun w l x => by
      show hWriteSpan (m'.vregs w) (tileRegBase (TileReg.acc (base + k) 8)) 8 (fun _ _ => 0#32) l x = _
      rw [tileRegBase_acc _ (by omega)]
      by_cases h1 : 16 + 8 * (base + k) ≤ x ∧ x < 16 + 8 * (base + k) + 8
      · obtain ⟨d, rfl⟩ : ∃ d, x = 16 + 8 * (base + k) + d := ⟨x - (16 + 8 * (base + k)), by omega⟩
        rw [hWriteSpan_in _ l (by omega), if_pos (by omega)]
      · rw [hWriteSpan_out _ l (by omega), hv]
        by_cases h2 : 16 + 8 * base ≤ x ∧ x < 16 + 8 * (base + k)
        · rw [if_pos h2, if_pos (by omega)]
        · rw [if_neg h2, if_neg (by omega)]⟩) m ⟨Same.refl m, rfl, rfl, fun w l x => by simp⟩
  exact this

/-! ## Epilogue on one accumulator register -/

omit [HwFp] in
theorem tileRegBase_zReg : tileRegBase zReg = 12 := rfl

omit [HwFp] in
theorem tileRegBase_gReg : tileRegBase gReg = 8 := rfl

/-- One element-wise map on an accumulator register (first operand = the register itself). -/
theorem mapElem_acc (hk : HKernel) (NW id : Nat) (hid28 : id < 28) (op : HMapOp) (src1 : HTileSrc)
    (fl : Nat) (m : HWgMatrixState NW) :
    ∃ m', wgEval hk NW (.tileMapElem (TileReg.acc id 8) op (.reg (TileReg.acc id 8)) src1 fl) m = some m' ∧
      Same m m' ∧ m'.hbm = m.hbm ∧ m'.lds = m.lds ∧
      (∀ w l ele, ele < 8 → m'.vregs w l (16 + 8 * id + ele) =
        bvEvalValuOp (lowerMapOp op) (m.vregs w l (16 + 8 * id + ele))
          (if op.isUnaryWgMat then 0#32 else evalHTileSrc m w l ele src1) 0#32) ∧
      (∀ w l x, (x < 16 + 8 * id ∨ 16 + 8 * id + 8 ≤ x) → m'.vregs w l x = m.vregs w l x) := by
  refine ⟨_, rfl, ⟨rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, fun w l ele he => ?_, fun w l x hx => ?_⟩
  · simp only [TileReg.acc, tileRegBase, Nat.mod_eq_of_lt hid28, ite_true]
    rw [hWriteSpan_in _ l he]
    simp only [evalHTileSrc, tileRegBase, Nat.mod_eq_of_lt hid28, ite_true]
  · simp only [TileReg.acc, tileRegBase, Nat.mod_eq_of_lt hid28, ite_true]
    rw [hWriteSpan_out _ l hx]

theorem epi_param (hk : HKernel) (NW id : Nat) (hid : 1 ≤ id) (hid28 : id < 28) (op : HMapOp)
    (hop : op.isUnaryWgMat = false) (i : Nat) (m : HWgMatrixState NW) :
    ∃ m', wgEval hk NW (.seq (bcastParam i)
        (.tileMapElem (TileReg.acc id 8) op (.reg (TileReg.acc id 8)) (.reg zReg))) m = some m' ∧
      Same m m' ∧ m'.hbm = m.hbm ∧ m'.lds = m.lds ∧
      (∀ w l ele, ele < 8 → m'.vregs w l (16 + 8 * id + ele) =
        bvEvalValuOp (lowerMapOp op) (m.vregs w l (16 + 8 * id + ele)) (m.u32s i) 0#32) ∧
      (∀ w l x, (x < 12 ∨ 20 ≤ x) → (x < 16 + 8 * id ∨ 16 + 8 * id + 8 ≤ x) →
        m'.vregs w l x = m.vregs w l x) := by
  let m1 : HWgMatrixState NW := { m with
    vregs := fun w => hWriteSpan (m.vregs w) (tileRegBase zReg) zReg.dwords (fun l ele =>
      bvEvalValuOp (lowerMapOp .mov) (evalHTileSrc m w l ele (.u32Param i))
        (if HMapOp.isUnaryWgMat .mov then 0#32 else evalHTileSrc m w l ele (.u32Param i)) 0#32) }
  obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := mapElem_acc hk NW id hid28 op (.reg zReg) 1 m1
  refine ⟨m2, by simp only [bcastParam, wgEval, Option.bind_some]; exact h2,
    Same.trans (m₂ := m1) ⟨rfl, rfl, rfl, rfl, rfl⟩ hs2, hh2, hl2,
    fun w l ele he => ?_, fun w l x h1 h2 => ?_⟩
  · rw [hv2 w l ele he]
    have e1 : m1.vregs w l (16 + 8 * id + ele) = m.vregs w l (16 + 8 * id + ele) :=
      hWriteSpan_out _ l (by rw [tileRegBase_zReg]; right; show 12 + 8 ≤ _; omega)
    have e2 : m1.vregs w l (tileRegBase zReg + ele) = m.u32s i := by
      show hWriteSpan _ _ _ _ l _ = _
      rw [hWriteSpan_in _ l (show ele < zReg.dwords from he)]; rfl
    simp only [evalHTileSrc, hop, Bool.false_eq_true, ite_false, e1, e2]
  · rw [hk2 w l x h2]
    exact hWriteSpan_out _ l (by rw [tileRegBase_zReg]; show x < 12 ∨ 12 + 8 ≤ x; omega)

theorem epiStmt_spec (hk : HKernel) (NW id nL : Nat) (hid : 1 ≤ id) (hid28 : id < 28) :
    ∀ (e : EpilogueAst) (m : HWgMatrixState NW), ∃ m',
      wgEval hk NW (epiStmt (TileReg.acc id 8) nL e) m = some m' ∧ Same m m' ∧ m'.hbm = m.hbm ∧
      m'.lds = m.lds ∧
      (∀ w l ele, ele < 8 → m'.vregs w l (16 + 8 * id + ele) =
        e.eval (fun q => m.u32s (nL + q)) (m.vregs w l (16 + 8 * id + ele))) ∧
      (∀ w l x, (x < 12 ∨ 20 ≤ x) → (x < 16 + 8 * id ∨ 16 + 8 * id + 8 ≤ x) →
        m'.vregs w l x = m.vregs w l x)
  | .id, m => ⟨m, rfl, Same.refl m, rfl, rfl, fun _ _ _ _ => rfl, fun _ _ _ _ _ => rfl⟩
  | .relu, m => by
      let m1 : HWgMatrixState NW := { m with
        vregs := fun w => hWriteSpan (m.vregs w) (tileRegBase zReg) zReg.dwords (fun _ _ => 0#32) }
      obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := mapElem_acc hk NW id hid28 .fmax (.reg zReg) 1 m1
      refine ⟨m2, by simp only [epiStmt, wgEval, Option.bind_some]; exact h2,
        Same.trans (m₂ := m1) ⟨rfl, rfl, rfl, rfl, rfl⟩ hs2, hh2, hl2,
        fun w l ele he => ?_, fun w l x h1 h2 => ?_⟩
      · rw [hv2 w l ele he]
        have e1 : m1.vregs w l (16 + 8 * id + ele) = m.vregs w l (16 + 8 * id + ele) :=
          hWriteSpan_out _ l (by rw [tileRegBase_zReg]; right; show 12 + 8 ≤ _; omega)
        have e2 : m1.vregs w l (tileRegBase zReg + ele) = 0#32 := hWriteSpan_in _ l he
        simp only [evalHTileSrc, HMapOp.isUnaryWgMat, Bool.false_eq_true, ite_false, e1, e2,
          lowerMapOp, bvEvalValuOp, EpilogueAst.eval]
      · rw [hk2 w l x h2]
        exact hWriteSpan_out _ l (by rw [tileRegBase_zReg]; show x < 12 ∨ 12 + 8 ≤ x; omega)
  | .exp2, m => by
      obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := mapElem_acc hk NW id hid28 .exp (.reg (TileReg.acc id 8)) 1 m
      exact ⟨m2, h2, hs2, hh2, hl2, fun w l ele he => by rw [hv2 w l ele he]; rfl,
        fun w l x _ h2 => hk2 w l x h2⟩
  | .square, m => by
      obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := mapElem_acc hk NW id hid28 .fmul (.reg (TileReg.acc id 8)) 1 m
      exact ⟨m2, h2, hs2, hh2, hl2, fun w l ele he => by
        rw [hv2 w l ele he]
        simp only [evalHTileSrc, tileRegBase_acc id hid28, HMapOp.isUnaryWgMat, Bool.false_eq_true,
          ite_false, lowerMapOp, bvEvalValuOp, EpilogueAst.eval], fun w l x _ h2 => hk2 w l x h2⟩
  | .scale q, m => by
      obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := epi_param hk NW id hid hid28 .fmul rfl (nL + 3 + q) m
      exact ⟨m2, h2, hs2, hh2, hl2, fun w l ele he => by
        rw [hv2 w l ele he]
        simp only [lowerMapOp, bvEvalValuOp, EpilogueAst.eval, Nat.add_assoc], hk2⟩
  | .bias q, m => by
      obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := epi_param hk NW id hid hid28 .fadd rfl (nL + 3 + q) m
      exact ⟨m2, h2, hs2, hh2, hl2, fun w l ele he => by
        rw [hv2 w l ele he]
        simp only [lowerMapOp, bvEvalValuOp, EpilogueAst.eval, Nat.add_assoc], hk2⟩
  | .clampLo q, m => by
      obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := epi_param hk NW id hid hid28 .fmax rfl (nL + 3 + q) m
      exact ⟨m2, h2, hs2, hh2, hl2, fun w l ele he => by
        rw [hv2 w l ele he]
        simp only [lowerMapOp, bvEvalValuOp, EpilogueAst.eval, Nat.add_assoc], hk2⟩
  | .seq a b, m => by
      obtain ⟨m1, h1, hs1, hh1, hl1, hv1, hk1⟩ := epiStmt_spec hk NW id nL hid hid28 a m
      obtain ⟨m2, h2, hs2, hh2, hl2, hv2, hk2⟩ := epiStmt_spec hk NW id nL hid hid28 b m1
      refine ⟨m2, by simp only [epiStmt, wgEval, h1, Option.bind_some, h2], hs1.trans hs2,
        hh2.trans hh1, hl2.trans hl1, fun w l ele he => ?_, fun w l x h1 h2 => ?_⟩
      · rw [hv2 w l ele he, hv1 w l ele he, hs1.u32s, EpilogueAst.eval_seq]
      · rw [hk2 w l x h1 h2, hk1 w l x h1 h2]

/-! ## WMMA operands from LDS -/

/-- Fragment register at `base` of every wave holds the `512`-byte LDS slice `sel w` of the stage at
`off` in the `loadFromSmem` layout. -/
def FragLoaded (NW : Nat) (lds : Nat → BitVec 32) (base off : Nat) (sel : Fin NW → Nat)
    (v : Fin NW → Fin 32 → Nat → BitVec 32) : Prop :=
  ∀ w l d, d < 8 → v w l (base + d) =
    if d < 4 then lds (off + 512 * sel w + matSmemFragOff 0 l + 4 * d)
    else lds (off + 512 * sel w + matSmemFragOff 1 l + 4 * (d - 4))

omit [HwFp] in
theorem extract_of_loaded {NW m off : Nat} {T : Tile} {lds : Nat → BitVec 32}
    {v : Fin NW → Fin 32 → Nat → BitVec 32} {base t : Nat} {sel : Fin NW → Nat}
    (hS : ShRep NW m off T lds) (ht : t < m) (hsel : ∀ w, sel w < NW)
    (hL : FragLoaded NW lds base (off + 512 * NW * t) sel v) (w : Fin NW) (row : Nat)
    (hrow : row < 16) (k : Nat) (hk : k < 16) :
    wmmaExtractBf16 (v w) row base k = (T (16 * sel w + row) (16 * t + k)).truncate 16 := by
  unfold wmmaExtractBf16
  rw [dif_pos (by omega)]
  simp only
  rw [hL w ⟨row, by omega⟩ (k / 2) (by omega)]
  have hrow' : (⟨row, by omega⟩ : Fin 32).val % 16 = row := Nat.mod_eq_of_lt hrow
  by_cases hk4 : k / 2 < 4
  · rw [if_pos hk4, hS t (sel w) 0 ⟨row, by omega⟩ (k / 2) ht (hsel w) (by omega) hk4]
    simp only [hrow']
    by_cases hpar : k % 2 = 0
    · simp only [hpar, beq_self_eq_true, ↓reduceIte, unpackBf16Lo_packBf16Pair]
      congr 2; omega
    · have : (k % 2 == 0) = false := by simp; omega
      simp only [this, Bool.false_eq_true, ↓reduceIte, unpackBf16Hi_packBf16Pair]
      congr 2; omega
  · rw [if_neg hk4, hS t (sel w) 1 ⟨row, by omega⟩ (k / 2 - 4) ht (hsel w) (by omega) (by omega)]
    simp only [hrow']
    by_cases hpar : k % 2 = 0
    · simp only [hpar, beq_self_eq_true, ↓reduceIte, unpackBf16Lo_packBf16Pair]
      congr 2; omega
    · have : (k % 2 == 0) = false := by simp; omega
      simp only [this, Bool.false_eq_true, ↓reduceIte, unpackBf16Hi_packBf16Pair]
      congr 2; omega

end OpLean.TileLang
