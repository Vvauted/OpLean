/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabSimB

/-!
# Tile elaboration: leaf simulation of `gemm sh sh acc` (`OpLean.Tile.ElabSimC`)

Per K-step `t`: the `A` operands of the wave's sub-tile rows and the `B` operands of its sub-tile
columns are loaded from stage `t` of the shared regions (`loadFromSmem` with the wave-row /
wave-column selectors of the `wr × wc` wave grid), then one `tileContract (.wmmaBf16 16 16 16)` per
accumulator sub-tile. `sim_gemm`: after `K/16` steps the accumulator registers represent
`C + A·Bᵀ` accumulated K-step by K-step exactly as the reference semantics (`gacc`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

variable [HwFp]

/-- The accumulator after `t` K-steps of the reference GEMM. -/
def gacc (A B Cv : Tile) (t : Nat) : Tile := fun i j =>
  (List.range t).foldl (fun acc t' =>
    hwMma .bf16 .bf16 .f32 (fun k => A i (16 * t' + k.val)) (fun k => B j (16 * t' + k.val)) acc) (Cv i j)

theorem gacc_zero (A B Cv : Tile) : gacc A B Cv 0 = Cv := by funext i j; simp [gacc]

theorem gacc_succ (A B Cv : Tile) (t i j : Nat) :
    gacc A B Cv (t + 1) i j =
      hwMma .bf16 .bf16 .f32 (fun k => A i (16 * t + k.val)) (fun k => B j (16 * t + k.val)) (gacc A B Cv t i j) := by
  simp [gacc, List.range_succ]

omit [HwFp] in
theorem selRow {wc ra sr : Nat} (h : 2 ^ Nat.log2 wc = wc) (w : Nat) :
    evalSmemWaveSel w (.waveRow (Nat.log2 wc) ra sr) = ra * (w / wc) + sr := by
  simp only [evalSmemWaveSel, Nat.shiftRight_eq_div_pow, h, Nat.mul_comm]

omit [HwFp] in
theorem selCol {wc cb sc : Nat} (h : 2 ^ Nat.log2 wc = wc) (w : Nat) :
    evalSmemWaveSel w (.waveCol (wc - 1) cb sc) = cb * (w % wc) + sc := by
  simp only [evalSmemWaveSel]
  conv => lhs; rw [← h]
  rw [Nat.and_two_pow_sub_one_eq_mod, h, Nat.mul_comm]

/-- Loading `n` WMMA operands from one stage. -/
theorem load_frags (hk : HKernel) (NW smemId stage idBase n : Nat) (spec : SmemTileSpec)
    (hspec : lookupSmemTile hk.smemTiles smemId = spec) (hid : idBase + 2 * n ≤ 40)
    (selF : Nat → SmemWaveSel) (m : HWgMatrixState NW) :
    ∃ m', wgEval hk NW (seqN (fun k => .loadFromSmem (TileReg.vec (idBase + 2 * k) 8) smemId stage
        .b128 (selF k)) n) m = some m' ∧
      Same m m' ∧ m'.hbm = m.hbm ∧ m'.lds = m.lds ∧
      (∀ w l x, (x < 8 + 4 * idBase ∨ 8 + 4 * idBase + 8 * n ≤ x) → m'.vregs w l x = m.vregs w l x) ∧
      ∀ k, k < n → FragLoaded NW m.lds (8 + 4 * idBase + 8 * k) (spec.stageOffset stage)
        (fun w => evalSmemWaveSel w.val (selF k)) m'.vregs := by
  obtain ⟨m', h1, hs, hh, hl, hv, hL⟩ := wgEval_seqN (hk := hk)
    (fun k => .loadFromSmem (TileReg.vec (idBase + 2 * k) 8) smemId stage .b128 (selF k))
    (fun k m'' => Same m m'' ∧ m''.hbm = m.hbm ∧ m''.lds = m.lds ∧
      (∀ w l x, (x < 8 + 4 * idBase ∨ 8 + 4 * idBase + 8 * k ≤ x) → m''.vregs w l x = m.vregs w l x) ∧
      ∀ k', k' < k → FragLoaded NW m.lds (8 + 4 * idBase + 8 * k') (spec.stageOffset stage)
        (fun w => evalSmemWaveSel w.val (selF k')) m''.vregs) n
    (fun k m'' hkn ⟨hs, hh, hl, hv, hL⟩ => by
      refine ⟨_, rfl, ⟨hs.wgX, hs.wgY, hs.ptrs, hs.u32s, hs.iters⟩, hh, hl, fun w l x hx => ?_,
        fun k' hk' w l d hd => ?_⟩
      · simp only [hWriteSpan_eq]
        rw [tileRegBase_vec (idBase + 2 * k) 8 (by omega)]
        rw [if_neg (by omega)]; exact hv w l x (by omega)
      · simp only [hWriteSpan_eq, hspec, hl]
        rw [tileRegBase_vec (idBase + 2 * k) 8 (by omega)]
        by_cases hkk : k' = k
        · subst hkk
          rw [if_pos (by omega)]
          simp only [show 8 + 4 * idBase + 8 * k' + d - (8 + 4 * (idBase + 2 * k')) = d by omega]
        · rw [if_neg (by omega)]
          exact hL k' (by omega) w l d hd) m
    ⟨Same.refl m, rfl, rfl, fun _ _ _ _ => rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
  exact ⟨m', h1, hs, hh, hl, hv, hL⟩

omit [HwFp] in
theorem div_mod_lt {κ ra cb : Nat} (h : κ < ra * cb) : κ / cb < ra ∧ κ % cb < cb := by
  have hcb : 0 < cb := by
    rcases Nat.eq_zero_or_pos cb with h0 | h0
    · subst h0; simp at h
    · exact h0
  exact ⟨Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h), Nat.mod_lt _ hcb⟩

omit [HwFp] in
theorem idx_div {sr sc cb : Nat} (h : sc < cb) : (sr * cb + sc) / cb = sr ∧ (sr * cb + sc) % cb = sc := by
  have hcb : 0 < cb := by omega
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hcb, Nat.div_eq_of_lt h, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]

omit [HwFp] in
theorem acc_dwords (i d : Nat) : (TileReg.acc i d).dwords = d := rfl
omit [HwFp] in
theorem vec_dwords (i d : Nat) : (TileReg.vec i d).dwords = d := rfl
omit [HwFp] in
theorem vec_id (i d : Nat) : (TileReg.vec i d).id = i := rfl

/-- One K-step of contractions on all accumulator sub-tiles. -/
theorem contract_loop (hk : HKernel) (NW : Nat) (g : AccGeo) (base RA t ma offA offB : Nat)
    (A B Cv : Tile) (hb : base + g.n ≤ 28) (hRA : g.ra ≤ RA) (hops : 3 + 2 * RA + 2 * g.cb ≤ 40)
    (hbase : 1 + RA + g.cb ≤ base) (hgrid : g.wr * g.wc = NW) (hra : g.ra = g.wc) (hcb : g.cb = g.wr)
    (hwc : 0 < g.wc)
    (htm : t < ma) (lds : Nat → BitVec 32) (hSA : ShRep NW ma offA A lds) (hSB : ShRep NW ma offB B lds)
    (m : HWgMatrixState NW)
    (hA : ∀ sr, sr < g.ra → FragLoaded NW lds (20 + 8 * sr) (offA + 512 * NW * t)
      (fun w => g.ra * (w.val / g.wc) + sr) m.vregs)
    (hB : ∀ sc, sc < g.cb → FragLoaded NW lds (20 + 8 * RA + 8 * sc) (offB + 512 * NW * t)
      (fun w => g.cb * (w.val % g.wc) + sc) m.vregs)
    (hC : AccRep NW g base (gacc A B Cv t) m.vregs) :
    ∃ m', wgEval hk NW (seqN (fun k => .tileContract (TileReg.acc (base + k) 8) (fragA (k / g.cb))
        (.vec (3 + 2 * RA + 2 * (k % g.cb)) 8) (TileReg.acc (base + k) 8) (.wmmaBf16 16 16 16)) g.n) m =
        some m' ∧ Same m m' ∧ m'.hbm = m.hbm ∧ m'.lds = m.lds ∧
      (∀ w l x, (x < 16 + 8 * base ∨ 16 + 8 * (base + g.n) ≤ x) → m'.vregs w l x = m.vregs w l x) ∧
      AccRep NW g base (gacc A B Cv (t + 1)) m'.vregs := by
  have hn : g.n = g.ra * g.cb := rfl
  have hselA : ∀ (w : Fin NW) sr, sr < g.ra → g.ra * (w.val / g.wc) + sr < NW := by
    intro w sr hsr
    have h1 : w.val / g.wc < g.wr := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hgrid]; exact w.isLt)
    have h2 : g.ra * (w.val / g.wc + 1) ≤ g.ra * g.wr := Nat.mul_le_mul_left _ h1
    rw [Nat.mul_add, Nat.mul_one, hra, Nat.mul_comm g.wc g.wr, hgrid] at h2
    rw [hra] at hsr ⊢; omega
  have hselB : ∀ (w : Fin NW) sc, sc < g.cb → g.cb * (w.val % g.wc) + sc < NW := by
    intro w sc hsc
    have h1 : w.val % g.wc < g.wc := Nat.mod_lt _ hwc
    have h2 : g.cb * (w.val % g.wc + 1) ≤ g.cb * g.wc := Nat.mul_le_mul_left _ h1
    rw [hcb] at hsc h2 ⊢
    rw [Nat.mul_add, Nat.mul_one, hgrid] at h2
    omega
  let rowOf : Nat → Fin NW → Fin 32 → Nat → Nat := fun κ w l ele =>
    16 * (g.ra * (w.val / g.wc) + κ / g.cb) + wmmaRowOf l ele
  let colOf : Nat → Fin NW → Fin 32 → Nat := fun κ w l =>
    16 * (g.cb * (w.val % g.wc) + κ % g.cb) + wmmaColOf l
  obtain ⟨m', h1, hs, hh, hl, hv, hacc⟩ := wgEval_seqN (hk := hk)
    (fun k => .tileContract (TileReg.acc (base + k) 8) (fragA (k / g.cb))
        (.vec (3 + 2 * RA + 2 * (k % g.cb)) 8) (TileReg.acc (base + k) 8) (.wmmaBf16 16 16 16))
    (fun k m'' => Same m m'' ∧ m''.hbm = m.hbm ∧ m''.lds = m.lds ∧
      (∀ w l x, (x < 16 + 8 * base ∨ 16 + 8 * (base + g.n) ≤ x) → m''.vregs w l x = m.vregs w l x) ∧
      ∀ κ w l ele, κ < g.n → ele < 8 → m''.vregs w l (16 + 8 * (base + κ) + ele) =
        gacc A B Cv (if κ < k then t + 1 else t) (rowOf κ w l ele) (colOf κ w l)) g.n
    (fun κ₀ m'' hκ₀ ⟨hs, hh, hl, hv, hacc⟩ => by
      obtain ⟨hsr, hsc⟩ := div_mod_lt (hn ▸ hκ₀)
      refine ⟨_, rfl, ⟨hs.wgX, hs.wgY, hs.ptrs, hs.u32s, hs.iters⟩, hh, hl, fun w l x hx => ?_,
        fun κ w l ele hκ he => ?_⟩
      · simp only [hWriteSpan_eq, acc_dwords]
        rw [tileRegBase_acc (base + κ₀) (by omega), if_neg (by omega)]; exact hv w l x hx
      · simp only [hWriteSpan_eq, acc_dwords]
        rw [tileRegBase_acc (base + κ₀) (by omega)]
        by_cases hκκ : κ = κ₀
        · subst hκκ
          rw [if_pos (by omega), if_pos (show κ < κ + 1 by omega)]
          simp only [show 16 + 8 * (base + κ) + ele - (16 + 8 * (base + κ)) = ele by omega,
            wmmaTileStep]
          rw [tileRegBase_acc (base + κ) (by omega), hacc κ w l ele hκ he, if_neg (Nat.lt_irrefl κ),
            gacc_succ]
          simp only [hwMma, rowOf, colOf]
          congr 1
          · funext k
            have hrow : wmmaRowOf l ele < 16 := by simp only [wmmaRowOf]; omega
            have hFA : FragLoaded NW lds (8 + 4 * ((fragA (κ / g.cb)).id % 40)) (offA + 512 * NW * t)
                (fun w => g.ra * (w.val / g.wc) + κ / g.cb) m''.vregs := by
              intro w' l' d hd
              have hid : (fragA (κ / g.cb)).id % 40 = 3 + 2 * (κ / g.cb) := by
                simp only [fragA, vec_id]; omega
              rw [hid, hv w' l' _ (by omega), show 8 + 4 * (3 + 2 * (κ / g.cb)) = 20 + 8 * (κ / g.cb) by ring]
              exact hA _ hsr w' l' d hd
            rw [extract_of_loaded hSA htm (fun w' => hselA w' _ hsr) hFA w _ hrow k.val k.isLt]
          · funext k
            have hcol : wmmaColOf l < 16 := by simp only [wmmaColOf]; omega
            have hFB : FragLoaded NW lds (8 + 4 * ((TileReg.vec (3 + 2 * RA + 2 * (κ % g.cb)) 8).id % 40))
                (offB + 512 * NW * t) (fun w => g.cb * (w.val % g.wc) + κ % g.cb) m''.vregs := by
              intro w' l' d hd
              rw [vec_id, Nat.mod_eq_of_lt (by omega), hv w' l' _ (by omega),
                show 8 + 4 * (3 + 2 * RA + 2 * (κ % g.cb)) = 20 + 8 * RA + 8 * (κ % g.cb) by ring]
              exact hB _ hsc w' l' d hd
            rw [extract_of_loaded hSB htm (fun w' => hselB w' _ hsc) hFB w _ hcol k.val k.isLt]
        · rw [if_neg (by omega), hacc κ w l ele hκ he]
          by_cases hlt : κ < κ₀
          · rw [if_pos hlt, if_pos (by omega)]
          · rw [if_neg hlt, if_neg (by omega)]) m
    ⟨Same.refl m, rfl, rfl, fun _ _ _ _ => rfl, fun κ w l ele hκ he => by
      obtain ⟨hsr, hsc⟩ := div_mod_lt (hn ▸ hκ)
      have := hC w l (κ / g.cb) (κ % g.cb) ele hsr hsc he
      rw [tileRegBase_acc _ (by have := idx_lt hsr hsc; omega)] at this
      rw [if_neg (Nat.not_lt_zero κ), show base + κ = base + κ / g.cb * g.cb + κ % g.cb by
        rw [Nat.add_assoc, Nat.div_add_mod']]
      exact this⟩
  refine ⟨m', h1, hs, hh, hl, hv, fun w l sr sc ele hsr hsc he => ?_⟩
  have hi := idx_lt hsr hsc
  obtain ⟨hd1, hd2⟩ := idx_div (sr := sr) hsc
  rw [tileRegBase_acc _ (by omega), show base + sr * g.cb + sc = base + (sr * g.cb + sc) by omega,
    hacc _ w l ele hi he, if_pos (show sr * g.cb + sc < g.n from hi)]
  simp only [rowOf, colOf, hd1, hd2]

theorem wgEval_seq3 {hk : HKernel} {NW : Nat} {x y z : HStmt} {m m1 m2 m3 : HWgMatrixState NW}
    (h1 : wgEval hk NW x m = some m1) (h2 : wgEval hk NW y m1 = some m2)
    (h3 : wgEval hk NW z m2 = some m3) : wgEval hk NW (.seq x (.seq y z)) m = some m3 := by
  simp only [wgEval, h1, Option.bind_some, h2, h3]

section GemmSim

variable {c : ECtx} {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {sc : List Nat}

theorem sim_gemm (hc : CtxOk c p) (hk : HKernel) (hsm : hk.smemTiles = smSpecs p.waves 0 0 c.stg)
    {a b cc : Nat} {h : HStmt} (he : c.elabGemm a b cc = some h)
    {st st' : BState} (hex : exec hwModel p E (.gemm (.sh a) (.sh b) cc) st = some st')
    {m : HWgMatrixState p.waves} (hR : Rep c p E sz hbm0 ptrs u32s sc st m) :
    ∃ m', wgEval hk p.waves h m = some m' ∧ Rep c p E sz hbm0 ptrs u32s sc st' m' := by
  obtain ⟨ma, mb, g, hma, hmb, hg, ⟨hab, hra, hcb⟩, rfl⟩ := elabGemm_inv he
  subst hab
  obtain ⟨Sa, hSa, hSadt, -, hSacols, -⟩ := hc.shared hma
  obtain ⟨Sb, hSb, hSbdt, -, -, -⟩ := hc.shared hmb
  obtain ⟨Fc, hFc, hgo⟩ := hc.geo hg
  obtain ⟨A, B, Cv, hA, hB, hCv, rfl⟩ := exec_gemm hSa hSb hFc hex
  have hNW := hc.waves
  have hRA := hc.raLe cc g hg
  have hCB := hc.cbLe cc g hg
  have hops := hc.ops
  have h28 := hc.acc_lt28 hg
  have ha0 := hc.a0_le cc
  have ha0' : c.a0 = 1 + c.RA + c.CB := rfl
  have hwc : 0 < g.wc := by
    have := hgo.pow2
    rcases Nat.eq_zero_or_pos g.wc with h0 | h0
    · rw [h0] at this; simp at this
    · exact h0
  have hSA := hR.shs a ma A hma hA
  have hSB := hR.shs b ma B hmb hB
  have hC0 := hR.frags cc g Cv hg hCv
  have hspecA : lookupSmemTile hk.smemTiles a = smSpec p.waves a (c.smOff p.waves a) ma := by
    rw [hsm]; exact c.lookup_spec _ a ma hma
  have hspecB : lookupSmemTile hk.smemTiles b = smSpec p.waves b (c.smOff p.waves b) ma := by
    rw [hsm]; exact c.lookup_spec _ b ma hmb
  have htile : (fun i j => (List.range (Sa.cols / 16)).foldl (fun acc t =>
      hwModel.mma Sa.dt Sb.dt Fc.dt (fun k => A i (16 * t + k.val)) (fun k => B j (16 * t + k.val)) acc)
      (Cv i j)) = gacc A B Cv ma := by
    funext i j
    rw [hSacols, hSadt, hSbdt, hgo.dt, show 16 * ma / 16 = ma by omega]
    rfl
  rw [htile]
  obtain ⟨m', h1, hs, hh, hl, hv, hacc⟩ := wgEval_seqN (hk := hk) (c.gemmStep a b cc g)
    (fun t m'' => Same m m'' ∧ m''.hbm = m.hbm ∧ m''.lds = m.lds ∧
      (∀ w l x, 16 + 8 * c.a0 ≤ x → (x < 16 + 8 * c.accBase cc ∨ 16 + 8 * (c.accBase cc + g.n) ≤ x) →
        m''.vregs w l x = m.vregs w l x) ∧
      AccRep p.waves g (c.accBase cc) (gacc A B Cv t) m''.vregs) ma
    (fun t m'' ht ⟨hs, hh, hl, hv, hacc⟩ => by
      obtain ⟨m1, e1, hs1, hh1, hl1, hv1, hL1⟩ := load_frags hk p.waves a t 3 g.ra _ hspecA (by omega)
        (fun sr => .waveRow (Nat.log2 g.wc) g.ra sr) m''
      obtain ⟨m2, e2, hs2, hh2, hl2, hv2, hL2⟩ := load_frags hk p.waves b t (3 + 2 * c.RA) g.cb _ hspecB
        (by omega) (fun s => .waveCol (g.wc - 1) g.cb s) m1
      have hFA : ∀ sr, sr < g.ra → FragLoaded p.waves m''.lds (20 + 8 * sr)
          (c.smOff p.waves a + 512 * p.waves * t) (fun w => g.ra * (w.val / g.wc) + sr) m2.vregs := by
        intro sr hsr w l d hd
        have := hL1 sr hsr w l d hd
        simp only [smSpec_stageOffset _ _ _ _ _ hNW, selRow hgo.pow2] at this
        rw [hv2 w l _ (by left; omega), show 20 + 8 * sr + d = 8 + 4 * 3 + 8 * sr + d by ring]
        exact this
      have hFB : ∀ s, s < g.cb → FragLoaded p.waves m''.lds (20 + 8 * c.RA + 8 * s)
          (c.smOff p.waves b + 512 * p.waves * t) (fun w => g.cb * (w.val % g.wc) + s) m2.vregs := by
        intro s hs' w l d hd
        have := hL2 s hs' w l d hd
        simp only [smSpec_stageOffset _ _ _ _ _ hNW, selCol hgo.pow2, hl1] at this
        rw [show 20 + 8 * c.RA + 8 * s + d = 8 + 4 * (3 + 2 * c.RA) + 8 * s + d by ring]
        exact this
      have hC2 : AccRep p.waves g (c.accBase cc) (gacc A B Cv t) m2.vregs :=
        AccRep.congr hacc h28 fun w l x h1 h2 => by
          rw [hv2 w l x (by right; omega), hv1 w l x (by right; omega)]
      obtain ⟨m3, e3, hs3, hh3, hl3, hv3, hacc3⟩ := contract_loop hk p.waves g (c.accBase cc) c.RA t ma
        (c.smOff p.waves a) (c.smOff p.waves b) A B Cv h28 hRA (by omega) (by omega) hgo.grid hra hcb
        hwc ht m''.lds (hl ▸ hSA) (hl ▸ hSB) m2 hFA hFB hC2
      refine ⟨m3, wgEval_seq3 e1 e2 e3, hs.trans (hs1.trans (hs2.trans hs3)), ?_, ?_, ?_, hacc3⟩
      · rw [hh3, hh2, hh1, hh]
      · rw [hl3, hl2, hl1, hl]
      · intro w l x hx1 hx2
        rw [hv3 w l x hx2, hv2 w l x (by right; omega), hv1 w l x (by right; omega), hv w l x hx1 hx2]) m
    ⟨Same.refl m, rfl, rfl, fun _ _ _ _ _ => rfl, by rw [gacc_zero]; exact hC0⟩
  refine ⟨m', h1, hR.update hs rfl ?_ ?_ rfl hh⟩
  · refine hc.frags_keep_other hg hR.frags (fun f' hf' => by simp [upd, hf']) hv ?_
    intro T hT
    simp only [upd, if_true, Option.some.injEq] at hT
    subst hT
    exact hacc
  · rw [hl]; exact hR.shs

end GemmSim

end OpLean.TileLang
