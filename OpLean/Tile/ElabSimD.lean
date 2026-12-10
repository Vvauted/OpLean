/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabSimC

/-!
# Tile elaboration: leaf simulation of `copy acc → view` (`OpLean.Tile.ElabSimD`)

`copy (fr f) → view v at (16·NW·by, 16·NW·bx)` elaborates to one cooperative `storeMatrixTile` per
accumulator sub-tile `(sr, sc)` (layout `layC`: wave `w` stores its sub-tile
`(ra·(w / wc) + sr, cb·(w % wc) + sc)`). `sim_store`: afterwards HBM holds the tile on the view's
addresses (`4·n` bytes from the buffer pointer, `n` the flat element index), and the write log of the
reference semantics (`logWrite`) is represented exactly (`Rep.out`, `Rep.frame`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

theorem firstHit_eq_none {α : Type} (f : Nat → Option α) :
    ∀ n, firstHit f n = none → ∀ i, i < n → f i = none
  | 0, _, i, hi => absurd hi (Nat.not_lt_zero _)
  | n + 1, h, i, hi => by
      simp only [firstHit] at h
      cases hn : firstHit f n with
      | some x => rw [hn] at h; cases h
      | none =>
          rw [hn] at h
          by_cases hin : i < n
          · exact firstHit_eq_none f n hn i hin
          · rw [show i = n by omega]; exact h

theorem hit_none_inv {V : GView} {P : Nat → Nat} {bx by_ r0 c0 R C n : Nat}
    (h : V.hit P bx by_ r0 c0 R C n = none) :
    ∀ i j, i < R → j < C → V.Inb P (r0 + i) (c0 + j) → V.elem P bx by_ (r0 + i) (c0 + j) ≠ n := by
  intro i j hi hj hin he
  unfold GView.hit at h
  have h1 := firstHit_eq_none _ R h i hi
  have h2 := firstHit_eq_none _ C h1 j hj

  rw [if_pos ⟨hin, he⟩] at h2
  cases h2

variable [HwFp] {c : ECtx} {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {sc : List Nat}

omit [HwFp] in
theorem div16_lt {i ra wr : Nat} (h : i < 16 * wr * ra) : i / 16 / ra < wr := by
  have hra : 0 < ra := by
    rcases Nat.eq_zero_or_pos ra with h0 | h0
    · subst h0; simp at h
    · exact h0
  apply Nat.div_lt_of_lt_mul
  apply Nat.div_lt_of_lt_mul
  rw [Nat.mul_comm ra wr, ← Nat.mul_assoc]; exact h

theorem sim_store (hc : CtxOk c p) (hI : IRLaunch p c.lins E.L sz hbm0 ptrs u32s) (hk : HKernel)
    {f v : Nat} {r col : AExpr} {h : HStmt} (he : c.elabStore p f v r col = some h)
    {st st' : BState} (hex : exec hwModel p E (.copy (.fr f) (.view v r col) false) st = some st')
    {m : HWgMatrixState p.waves} (hR : Rep c p E sz hbm0 ptrs u32s sc st m) :
    ∃ m', wgEval hk p.waves h m = some m' ∧ Rep c p E sz hbm0 ptrs u32s sc st' m' := by
  obtain ⟨V, B, g, j, hv, hg, hj, hcond, rfl⟩ := elabStore_inv he
  obtain ⟨hBdt, hrole, hoff, hbxs, hbys, hcs, hle, hj16, hra, hcb, rfl, rfl⟩ := hcond
  obtain ⟨hV, hB⟩ := viewBuf_spec hv
  obtain ⟨F, hF, hgo⟩ := hc.geo hg
  obtain ⟨T, hT, -, hrb, hcolb, rfl⟩ := exec_store hv hF hex
  have hNW := hc.waves
  have hFr : F.rows = 16 * p.waves := by rw [hgo.rows, hra, Nat.mul_assoc, hgo.grid]
  have hFc : F.cols = 16 * p.waves := by
    rw [hgo.cols, hcb, Nat.mul_assoc, Nat.mul_comm g.wc g.wr, hgo.grid]
  have hcvt : (fun i j => hwModel.cvt F.dt B.dt (T i j)) = T := by
    funext i j; simp only [hgo.dt, hBdt, hwModel, hwCvt]
  have hr0e : AExpr.eval { cy := 16 * p.waves } E.bx E.by_ st.it = 16 * p.waves * E.by_ := by
    simp [AExpr.eval, wsum]
  have hc0e : AExpr.eval { cx := 16 * p.waves } E.bx E.by_ st.it = 16 * p.waves * E.bx := by
    simp [AExpr.eval, wsum]
  rw [hFr, hr0e] at hrb
  rw [hFc, hc0e] at hcolb
  rw [hcvt, hFr, hFc, hr0e, hc0e]
  have hwc : 0 < g.wc := by
    have := hgo.pow2
    rcases Nat.eq_zero_or_pos g.wc with h0 | h0
    · rw [h0] at this; simp at this
    · exact h0
  generalize hP : E.L.P = P at *
  generalize hldd : V.rs.eval P = ld at *
  generalize hrowsd : V.rows.eval P = rows at *
  generalize hcolsd : V.cols.eval P = cols at *
  have hViews := hI.views V (List.mem_of_getElem? hV)
  rw [hP, hrowsd, hldd] at hViews
  obtain ⟨hsz, h32⟩ := hViews
  obtain ⟨hrs32, hu32j⟩ := hI.params j V.rs (linIdx?_spec hj)
  rw [hP, hldd] at hrs32 hu32j
  have hcolsle : cols ≤ ld := by
    rw [← hcolsd, ← hldd]; exact ((Lin.leB_iff _ _).1 hle).eval_le P
  generalize hr0 : 16 * p.waves * E.by_ = r0 at *
  generalize hc0 : 16 * p.waves * E.bx = c0 at *
  have hn : g.n = g.ra * g.cb := rfl
  have hnoV := hI.noOvf V.buf B hB
  rw [hBdt, bytes_f32] at hnoV
  -- addresses of the tile elements
  let A : Nat → Nat → BitVec 64 := fun i jj => ptrs V.buf + BitVec.ofNat 64 (4 * ((r0 + i) * ld + (c0 + jj)))
  have hidx : ∀ i jj, i < 16 * p.waves → jj < 16 * p.waves → (r0 + i) * ld + (c0 + jj) < rows * ld := by
    intro i jj hi hjj
    have : (r0 + i + 1) * ld ≤ rows * ld := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hidx32 : ∀ i jj, i < 16 * p.waves → jj < 16 * p.waves → 4 * ((r0 + i) * ld + (c0 + jj)) < 2 ^ 32 := by
    intro i jj hi hjj; have := hidx i jj hi hjj; omega
  have hAinj : ∀ i jj i' jj', i < 16 * p.waves → jj < 16 * p.waves → i' < 16 * p.waves → jj' < 16 * p.waves →
      A i jj = A i' jj' → i = i' ∧ jj = jj' := by
    intro i jj i' jj' hi hjj hi' hjj' heq
    have h1 := bv64_add_ofNat_inj_wg (by have := hidx32 i jj hi hjj; omega)
      (by have := hidx32 i' jj' hi' hjj'; omega) heq
    have h2 := rowMajor_inj (W := ld) (i := r0 + i) (j := c0 + jj) (i' := r0 + i') (j' := c0 + jj')
      (by omega) (by omega) (by omega)
    omega
  -- sub-tile index of a tile element
  let κ : Nat → Nat → Nat := fun i jj => (i / 16 % g.ra) * g.cb + jj / 16 % g.cb
  have hκlt : ∀ i jj, κ i jj < g.n := fun i jj =>
    hn ▸ idx_lt (Nat.mod_lt _ hgo.raPos) (Nat.mod_lt _ hgo.cbPos)
  let lay : Nat → MatrixTileSpec := fun k => layC p.waves g (k / g.cb) (k % g.cb)
  have hgr : ∀ k (w : Fin p.waves), k < g.n →
      waveGridRow w.val (lay k) < p.waves ∧ waveGridCol w.val (lay k) < p.waves ∧
      waveGridRow w.val (lay k) % g.ra = k / g.cb ∧ waveGridCol w.val (lay k) % g.cb = k % g.cb := by
    intro k w hk
    obtain ⟨hsr, hsc⟩ := div_mod_lt (hn ▸ hk)
    simp only [lay, layC, waveGridRow, waveGridCol]
    have hq : w.val / g.wc < g.wr := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hgo.grid]; exact w.isLt)
    have hq' : w.val % g.wc < g.wc := Nat.mod_lt _ hwc
    refine ⟨?_, ?_, ?_, ?_⟩
    · have : g.ra * (w.val / g.wc + 1) ≤ g.ra * g.wr := Nat.mul_le_mul_left _ hq
      rw [Nat.mul_add, Nat.mul_one, hra, Nat.mul_comm g.wc g.wr, hgo.grid] at this
      rw [hra] at hsr ⊢; omega
    · have : g.cb * (w.val % g.wc + 1) ≤ g.cb * g.wc := Nat.mul_le_mul_left _ hq'
      rw [hcb] at this hsc ⊢
      rw [Nat.mul_add, Nat.mul_one, hgo.grid] at this
      omega
    · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hsr]
    · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hsc]
  -- store addresses are tile-element addresses with sub-tile index `k`
  have hstoreAddr : ∀ k (w : Fin p.waves) (rr cc' : Nat), k < g.n → rr < 16 → cc' < 16 →
      ∀ wgX wgY, wgX = E.bx → wgY = E.by_ →
      ptrs V.buf + BitVec.ofNat 64 (4 * ((16 * (p.waves * wgY + waveGridRow w.val (lay k)) + rr) * ld +
        (16 * (p.waves * wgX + waveGridCol w.val (lay k)) + cc'))) =
        A (16 * waveGridRow w.val (lay k) + rr) (16 * waveGridCol w.val (lay k) + cc') := by
    intro k w rr cc' hk hrr hcc wgX wgY hx hy
    subst hx hy
    have e : (16 * (p.waves * E.by_ + waveGridRow w.val (lay k)) + rr) * ld +
        (16 * (p.waves * E.bx + waveGridCol w.val (lay k)) + cc') =
        (r0 + (16 * waveGridRow w.val (lay k) + rr)) * ld + (c0 + (16 * waveGridCol w.val (lay k) + cc')) := by
      rw [← hr0, ← hc0]; ring
    simp only [A]; rw [e]
  have hκstore : ∀ k (w : Fin p.waves) (rr cc' : Nat), k < g.n → rr < 16 → cc' < 16 →
      16 * waveGridRow w.val (lay k) + rr < 16 * p.waves ∧ 16 * waveGridCol w.val (lay k) + cc' < 16 * p.waves ∧
      κ (16 * waveGridRow w.val (lay k) + rr) (16 * waveGridCol w.val (lay k) + cc') = k := by
    intro k w rr cc' hk hrr hcc
    obtain ⟨h1, h2, h3, h4⟩ := hgr k w hk
    refine ⟨by omega, by omega, ?_⟩
    simp only [κ]
    rw [show (16 * waveGridRow w.val (lay k) + rr) / 16 = waveGridRow w.val (lay k) by omega,
      show (16 * waveGridCol w.val (lay k) + cc') / 16 = waveGridCol w.val (lay k) by omega, h3, h4]
    exact Nat.div_add_mod' k g.cb
  -- the IR store loop
  obtain ⟨m', h1, hs, hl, hvr, hin, hfr⟩ := wgEval_seqN (hk := hk)
    (fun k => .storeMatrixTile (c.accReg f k) V.buf j 32 32 .b32 (lay k))
    (fun k m'' => Same m m'' ∧ m''.lds = m.lds ∧ m''.vregs = m.vregs ∧
      (∀ i jj, i < 16 * p.waves → jj < 16 * p.waves → κ i jj < k → m''.hbm (A i jj) = T i jj) ∧
      (∀ a, (∀ i jj, i < 16 * p.waves → jj < 16 * p.waves → κ i jj < k → A i jj ≠ a) → m''.hbm a = m.hbm a))
    g.n
    (fun k m'' hk ⟨hs, hl, hvr, hin, hfr⟩ => by
      obtain ⟨hsr, hsc⟩ := div_mod_lt (hn ▸ hk)
      have hld' : (m''.u32s j).toNat = ld := by
        rw [hs.u32s, hR.hu32s, hu32j, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hrs32]
      have hptr : m''.ptrs V.buf = ptrs V.buf := by rw [hs.ptrs, hR.hptrs]
      have hX : m''.wgX = E.bx := by rw [hs.wgX, hR.hwgX]
      have hY : m''.wgY = E.by_ := by rw [hs.wgY, hR.hwgY]
      have hC1' : ∀ w : Fin p.waves, 16 * (p.waves * E.bx + waveGridCol w.val (lay k)) + 16 ≤ ld := by
        intro w
        have := (hgr k w hk).2.1
        have e1 : 16 * (p.waves * E.bx + waveGridCol w.val (lay k)) + 16 =
            c0 + 16 * waveGridCol w.val (lay k) + 16 := by rw [← hc0]; ring
        rw [e1]; omega
      have hC2' : ∀ w : Fin p.waves, 4 * ((16 * (p.waves * E.by_ + waveGridRow w.val (lay k)) + 16) *
          ld + (16 * (p.waves * E.bx + waveGridCol w.val (lay k)) + 16)) < 2 ^ 32 := by
        intro w
        have hgr1 := (hgr k w hk).1
        have hgr2 := (hgr k w hk).2.1
        have e1 : 16 * (p.waves * E.by_ + waveGridRow w.val (lay k)) + 16 =
            r0 + 16 * waveGridRow w.val (lay k) + 16 := by rw [← hr0]; ring
        have e2 : 16 * (p.waves * E.bx + waveGridCol w.val (lay k)) + 16 =
            c0 + 16 * waveGridCol w.val (lay k) + 16 := by rw [← hc0]; ring
        rw [e1, e2]
        have e3 : (r0 + 16 * waveGridRow w.val (lay k) + 16) * ld ≤ rows * ld :=
          Nat.mul_le_mul_right _ (by omega)
        omega
      have hC1 : ∀ w : Fin p.waves, 16 * (p.waves * m''.wgX + waveGridCol w.val (lay k)) + 16 ≤
          (m''.u32s j).toNat := by
        intro w; rw [hld', hX]; exact hC1' w
      have hC2 : ∀ w : Fin p.waves, 4 * ((16 * (p.waves * m''.wgY + waveGridRow w.val (lay k)) + 16) *
          (m''.u32s j).toNat + (16 * (p.waves * m''.wgX + waveGridCol w.val (lay k)) + 16)) < 2 ^ 32 := by
        intro w; rw [hld', hX, hY]; exact hC2' w
      have hlayRM : (lay k).rowMode = .byWg := rfl
      simp only [wgEval, hlayRM]
      rw [if_pos ⟨hC1, hC2⟩]
      refine ⟨_, rfl, ⟨hs.wgX, hs.wgY, hs.ptrs, hs.u32s, hs.iters⟩, hl, hvr, ?_, ?_⟩
      · intro i jj hi hjj hκ
        dsimp only
        rw [hptr, hld', hX, hY]
        by_cases hκk : κ i jj = k
        · -- written by this store
          have hq : i / 16 / g.ra < g.wr := div16_lt (by rw [hra, Nat.mul_assoc, hgo.grid]; exact hi)
          have hq' : jj / 16 / g.cb < g.wc := div16_lt (by
            rw [show 16 * g.wc * g.cb = 16 * (g.cb * g.wc) by ring, hcb, hgo.grid]; exact hjj)
          let w : Fin p.waves := ⟨i / 16 / g.ra * g.wc + jj / 16 / g.cb, by
            have : (i / 16 / g.ra + 1) * g.wc ≤ g.wr * g.wc := Nat.mul_le_mul_right _ hq
            rw [Nat.add_mul, Nat.one_mul, hgo.grid] at this; omega⟩
          have hwd : w.val / g.wc = i / 16 / g.ra := by
            simp only [w]; rw [Nat.add_comm, Nat.add_mul_div_right _ _ hwc, Nat.div_eq_of_lt hq', Nat.zero_add]
          have hwm : w.val % g.wc = jj / 16 / g.cb := by
            simp only [w]; rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hq']
          have hk1 : k / g.cb = i / 16 % g.ra := by rw [← hκk]; exact (idx_div (Nat.mod_lt _ hgo.cbPos)).1
          have hk2 : k % g.cb = jj / 16 % g.cb := by rw [← hκk]; exact (idx_div (Nat.mod_lt _ hgo.cbPos)).2
          have hrow : waveGridRow w.val (lay k) = i / 16 := by
            simp only [lay, layC, waveGridRow]; rw [hwd, hk1]; exact Nat.div_add_mod (i / 16) g.ra
          have hcol : waveGridCol w.val (lay k) = jj / 16 := by
            simp only [lay, layC, waveGridCol]; rw [hwm, hk2]; exact Nat.div_add_mod (jj / 16) g.cb
          have hAij : A (16 * waveGridRow w.val (lay k) + i % 16) (16 * waveGridCol w.val (lay k) + jj % 16) =
              A i jj := by
            rw [hrow, hcol, show 16 * (i / 16) + i % 16 = i by omega,
              show 16 * (jj / 16) + jj % 16 = jj by omega]
          rw [← hAij, ← hstoreAddr k w (i % 16) (jj % 16) hk (Nat.mod_lt _ (by omega))
            (Nat.mod_lt _ (by omega)) E.bx E.by_ rfl rfl]
          rw [matStoreWgHbm_in_tile p.waves _ _ _ _ _ _ _ hC1' hC2' (by simp [lay, layC]; exact hgo.raPos)
            (by simp [lay, layC]; exact hgo.cbPos) (by simp [lay, layC]; exact hwc) w
            (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))]
          simp only [HWgMatrixState.readTile, hvr, ECtx.accReg]
          have hA := hR.frags f g T hg hT w ⟨i % 16 % 2 * 16 + jj % 16, by omega⟩ (k / g.cb) (k % g.cb)
            (i % 16 / 2) hsr hsc (by omega)
          rw [show c.accBase f + k / g.cb * g.cb + k % g.cb = c.accBase f + k by
            rw [Nat.add_assoc, Nat.div_add_mod']] at hA
          rw [hA]
          simp only [wmmaRowOf, wmmaColOf]
          congr 1
          · rw [hwd, hk1]
            have : (i % 16 % 2 * 16 + jj % 16) / 16 = i % 16 % 2 := by omega
            rw [this]
            have e1 := Nat.div_add_mod (i / 16) g.ra
            omega
          · rw [hwm, hk2]
            have e1 := Nat.div_add_mod (jj / 16) g.cb
            omega
        · -- earlier store: not overwritten
          rw [matStoreWgHbm_outside, hin i jj hi hjj (by omega)]
          intro w rr cc' hrr hcc' heq
          rw [hstoreAddr k w rr cc' hk hrr hcc' E.bx E.by_ rfl rfl] at heq
          obtain ⟨e1, e2, e3⟩ := hκstore k w rr cc' hk hrr hcc'
          obtain ⟨rfl, rfl⟩ := hAinj _ _ _ _ e1 e2 hi hjj heq
          exact hκk e3
      · intro a ha
        dsimp only
        rw [hptr, hld', hX, hY]
        rw [matStoreWgHbm_outside, hfr a (fun i jj hi hjj hκ => ha i jj hi hjj (by omega))]
        intro w rr cc' hrr hcc' heq
        rw [hstoreAddr k w rr cc' hk hrr hcc' E.bx E.by_ rfl rfl] at heq
        obtain ⟨e1, e2, e3⟩ := hκstore k w rr cc' hk hrr hcc'
        exact ha _ _ e1 e2 (by omega) heq) m
    ⟨Same.refl m, rfl, rfl, fun _ _ _ _ h => absurd h (Nat.not_lt_zero _), fun _ _ => rfl⟩
  -- the representation afterwards
  have hel : ∀ i jj, V.elem P E.bx E.by_ (r0 + i) (c0 + jj) = (r0 + i) * ld + (c0 + jj) := by
    intro i jj; rw [elem_simple P _ _ _ _ hoff hbxs hbys hcs, hldd]
  have hinb : ∀ i jj, i < 16 * p.waves → jj < 16 * p.waves → V.Inb P (r0 + i) (c0 + jj) := by
    intro i jj hi hjj; simp only [GView.Inb]; rw [hrowsd, hcolsd]; omega
  have hhit : ∀ i jj, i < 16 * p.waves → jj < 16 * p.waves →
      V.hit P E.bx E.by_ r0 c0 (16 * p.waves) (16 * p.waves) ((r0 + i) * ld + (c0 + jj)) = some (i, jj) := by
    intro i jj hi hjj
    rw [← hel]
    exact GView.hit_elem V P E.bx E.by_ r0 c0 _ _ i jj hi hjj (hinb i jj hi hjj) (fun i' jj' hi' hjj' _ he => by
      rw [hel, hel] at he
      have := rowMajor_inj (W := ld) (i := r0 + i') (j := c0 + jj') (i' := r0 + i) (j' := c0 + jj)
        (by omega) (by omega) he
      omega)
  have hAaddr : ∀ i jj, A i jj = addr4 ptrs V.buf ((r0 + i) * ld + (c0 + jj)) := fun _ _ => rfl
  have hnewOut : ∀ i jj, i < 16 * p.waves → jj < 16 * p.waves →
      logWrite st.out V P E.bx E.by_ r0 c0 (16 * p.waves) (16 * p.waves) T V.buf ((r0 + i) * ld + (c0 + jj)) =
        some (T i jj) := by
    intro i jj hi hjj
    simp only [logWrite, if_true, hhit i jj hi hjj]
  have hdom : ∀ b n, st.out b n ≠ none →
      logWrite st.out V P E.bx E.by_ r0 c0 (16 * p.waves) (16 * p.waves) T b n ≠ none := by
    intro b n hne
    simp only [logWrite]
    split
    · split
      · simp
      · exact hne
    · exact hne
  refine ⟨m', h1, ⟨hs.wgX.trans hR.hwgX, hs.wgY.trans hR.hwgY, hs.ptrs.trans hR.hptrs,
    hs.u32s.trans hR.hu32s, fun x hx => by rw [hs.iters]; exact hR.iters x hx,
    fun f' g' T' hg' hT' => by rw [hvr]; exact hR.frags f' g' T' hg' hT',
    fun s' k' T' hk' hT' => by rw [hl]; exact hR.shs s' k' T' hk' hT', ?_, ?_, ?_⟩⟩
  · -- outOk
    intro b n hne
    simp only [logWrite] at hne
    split at hne
    · rename_i hb; subst hb
      split at hne
      · rename_i ij hij
        obtain ⟨hi, hjj, -, he⟩ := GView.hit_some V P E.bx E.by_ _ _ _ _ n ij hij
        rw [hel] at he
        refine ⟨⟨B, hB, hrole, hBdt⟩, ?_⟩
        have := hidx _ _ hi hjj
        omega
      · exact hR.outOk _ n hne
    · exact hR.outOk b n hne
  · -- out
    intro b n w' hw'
    simp only [logWrite] at hw'
    split at hw'
    · rename_i hb; subst hb
      split at hw'
      · rename_i ij hij
        obtain ⟨hi, hjj, -, he⟩ := GView.hit_some V P E.bx E.by_ _ _ _ _ n ij hij
        rw [hel] at he
        simp only [Option.some.injEq] at hw'
        rw [← hw', ← he, ← hAaddr]
        exact hin _ _ hi hjj (hκlt _ _)
      · rename_i hij
        rw [hfr _ (fun i jj hi hjj _ heq => ?_)]
        · exact hR.out _ n w' hw'
        · have hn' := (hR.outOk _ n (by rw [hw']; simp)).2
          rw [hAaddr] at heq
          have := bv64_add_ofNat_inj_wg (by have := hidx32 i jj hi hjj; omega) (by omega) heq
          exact hit_none_inv hij i jj hi hjj (hinb i jj hi hjj) (by rw [hel]; omega)
    · rename_i hb
      rw [hfr _ (fun i jj hi hjj _ heq => ?_)]
      · exact hR.out b n w' hw'
      · obtain ⟨⟨B', hB', hro', hdt'⟩, hn'⟩ := hR.outOk b n (by rw [hw']; simp)
        have h1 := hI.noOvf b B' hB'
        have h3 := hI.disj b V.buf B' B hb hB' hB
        rw [hdt', bytes_f32] at h1 h3
        rw [hBdt, bytes_f32] at h3
        have := hidx i jj hi hjj
        exact addr_ne _ _ _ _ (by omega) (by omega) (by omega) heq.symm
  · -- frame
    intro a ha
    dsimp only at ha ⊢
    rw [hfr a (fun i jj hi hjj _ heq => ha V.buf ((r0 + i) * ld + (c0 + jj))
      (by rw [hnewOut i jj hi hjj]; simp) (by rw [← hAaddr]; exact heq))]
    exact hR.frame a (fun b n hne => ha b n (hdom b n hne))

end OpLean.TileLang
