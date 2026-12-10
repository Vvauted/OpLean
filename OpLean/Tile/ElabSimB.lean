/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabSimA

/-!
# Tile elaboration: leaf simulation of the cooperative copy `view → sh` (`OpLean.Tile.ElabSimB`)

`copy (view v at (16·NW·b, c0)) → sh s` elaborates to `m` pairs `loadMatrixTile; stageToSmem`
(one per 16-column K-tile): every wave loads its 16 rows of the K-tile as packed `bf16` pairs
from HBM and stores them, XOR-swizzled, into its 512-byte slice of the stage. `sim_load`: the
resulting LDS region represents the copied tile (`ShRep`), nothing else changes.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

variable [HwFp] {c : ECtx} {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {sc : List Nat}

omit [HwFp] in
theorem bytes_bf16 : DType.bytes .bf16 = 2 := rfl
omit [HwFp] in
theorem bytes_f32 : DType.bytes .f32 = 4 := rfl

omit [HwFp] in
theorem elem_simple {V : GView} (P : Nat → Nat) (bx by_ i j : Nat) (hoff : V.off = [])
    (hbxs : V.bxs = []) (hbys : V.bys = []) (hcs : V.cs = Lin.const 1) :
    V.elem P bx by_ i j = i * V.rs.eval P + j := by
  simp [GView.elem, hoff, hbxs, hbys, hcs]

omit [HwFp] in
/-- An input address of buffer `b` is not the address of a logged output element. -/
theorem in_ne_out {p : Prog} {L : Launch} {lins : List Lin} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} (hI : IRLaunch p lins L sz hbm0 ptrs u32s)
    {b : Nat} {B : GBuf} (hB : p.bufs[b]? = some B) (hrole : B.role = .input) {x : Nat}
    (hx : x < B.dt.bytes * sz b) {b' n : Nat} (hout : (∃ B', p.bufs[b']? = some B' ∧ B'.role = .output ∧
      B'.dt = .f32) ∧ n < sz b') : addr4 ptrs b' n ≠ ptrs b + BitVec.ofNat 64 x := by
  obtain ⟨⟨B', hB', hro, hdt⟩, hn⟩ := hout
  have hne : b' ≠ b := by
    rintro rfl; rw [hB] at hB'; cases hB'; rw [hrole] at hro; cases hro
  have h1 := hI.noOvf b' B' hB'
  have h2 := hI.noOvf b B hB
  have h3 := hI.disj b' b B' B hne hB' hB
  rw [hdt, bytes_f32] at h1 h3
  apply addr_ne _ _ _ _ (by omega) (by omega)
  omega

theorem sim_load (hc : CtxOk c p) (hI : IRLaunch p c.lins E.L sz hbm0 ptrs u32s) (hk : HKernel)
    (hsm : hk.smemTiles = smSpecs p.waves 0 0 c.stg)
    {v s : Nat} {r col : AExpr} {h : HStmt} (he : c.elabLoad p sc v r col s = some h)
    {st st' : BState} (hex : exec hwModel p E (.copy (.view v r col) (.sh s) false) st = some st')
    {m : HWgMatrixState p.waves} (hR : Rep c p E sz hbm0 ptrs u32s sc st m) :
    ∃ m', wgEval hk p.waves h m = some m' ∧ Rep c p E sz hbm0 ptrs u32s sc st' m' := by
  obtain ⟨V, B, S, km, j, it, k16, byY, hv, hS, hkm, hj, hit, hrow, hcond, rfl⟩ := elabLoad_inv he
  obtain ⟨hBdt, hSdt, hoff, hbxs, hbys, hcs, hle, hev, hj16, hcx, hcy, hc16, hk16, hsc⟩ := hcond
  obtain ⟨hV, hB⟩ := viewBuf_spec hv
  obtain ⟨S', hS', -, hSrows, hScols, hkmpos⟩ := hc.shared hkm
  rw [hS] at hS'; cases hS'
  obtain ⟨hrole, hrb, hcb, rfl⟩ := exec_load hv hS hex
  have hNW := hc.waves
  -- abbreviations
  generalize hP : E.L.P = P at *
  generalize hr0 : r.eval E.bx E.by_ st.it = r0 at *
  generalize hc0 : col.eval E.bx E.by_ st.it = c0 at *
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
  have hr0v : r0 = 16 * p.waves * (if byY then E.by_ else E.bx) := by
    rw [← hr0]; exact rowSel_spec hrow _ _ _
  have hc0v : c0 = col.c + k16 * st.it it := by
    rw [← hc0]; simp only [AExpr.eval, hcx, hcy, Nat.zero_mul, Nat.add_zero, iterForm_spec hit]
  have hldev : 2 ∣ ld := by rw [← hldd]; exact linEven_spec hev P
  have hSr : S.rows = 16 * p.waves := hSrows
  have hSc : S.cols = 16 * km := hScols
  rw [hSr] at hrb; rw [hSc] at hcb
  -- the K-tile index computed by the IR
  have hkt : ∀ m'' : HWgMatrixState p.waves, m''.loopIters = m.loopIters → ∀ t,
      16 * (k16 / 16 * (m''.loopIters it).toNat + (col.c / 16 + t)) = c0 + 16 * t := by
    intro m'' hm'' t
    rw [hm'', hc0v]
    rcases hsc with h0 | hin
    · subst h0
      have := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hc16)
      simp only [Nat.zero_div, Nat.zero_mul, Nat.zero_add]; omega
    · obtain ⟨hli, hlt⟩ := hR.iters it hin
      rw [hli, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt, Nat.mul_add, Nat.mul_add, ← Nat.mul_assoc,
        Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hk16),
        Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hc16)]
      ring
  -- the copied tile
  let T' : Tile := fun i jj => hwModel.cvt B.dt S.dt
    (if V.Inb P (r0 + i) (c0 + jj) then E.L.G V.buf (V.elem P E.bx E.by_ (r0 + i) (c0 + jj)) else 0)
  have hT' : ∀ i jj, i < 16 * p.waves → jj < 16 * km → T' i jj = E.L.G V.buf ((r0 + i) * ld + (c0 + jj)) := by
    intro i jj hi hjj
    have hin : V.Inb P (r0 + i) (c0 + jj) := by
      simp only [GView.Inb]; rw [hrowsd, hcolsd]; omega
    simp only [T', if_pos hin, hBdt, hSdt, hwModel, hwCvt]
    rw [elem_simple P _ _ _ _ hoff hbxs hbys hcs, hldd]
  let off := c.smOff p.waves s
  have hspec : lookupSmemTile hk.smemTiles s = smSpec p.waves s off km := by
    rw [hsm]; exact c.lookup_spec p.waves s km hkm
  -- the input words
  have hword : ∀ i jj, i < 16 * p.waves → jj + 1 < 16 * km → jj % 2 = 0 →
      m.hbm (ptrs V.buf + BitVec.ofNat 64 (2 * ((r0 + i) * ld + (c0 + jj)))) =
        packBf16Pair ((T' i jj).truncate 16) ((T' i (jj + 1)).truncate 16) := by
    intro i jj hi hjj hev2
    have hc0e : c0 % 2 = 0 := by
      rw [hc0v]
      have h1 : 2 ∣ col.c := Nat.dvd_trans ⟨8, rfl⟩ (Nat.dvd_of_mod_eq_zero hc16)
      have h2 : 2 ∣ k16 := Nat.dvd_trans ⟨8, rfl⟩ (Nat.dvd_of_mod_eq_zero hk16)
      have := Nat.dvd_add h1 (Nat.dvd_mul_right_of_dvd h2 (st.it it))
      omega
    have hee : 2 ∣ (r0 + i) * ld + (c0 + jj) :=
      Nat.dvd_add (Nat.dvd_mul_left_of_dvd hldev _) (by omega)
    obtain ⟨q, hq⟩ := hee
    have hrow1 : (r0 + i + 1) * ld ≤ rows * ld := Nat.mul_le_mul_right _ (by omega)
    have hlt : 2 * q + 1 < sz V.buf := by
      rw [Nat.add_mul, Nat.one_mul] at hrow1; omega
    rw [hq, show 2 * (2 * q) = 4 * q by ring, hR.frame _ (fun b n hn => in_ne_out hI hB hrole
      (by rw [hBdt, bytes_bf16]; omega) (hR.outOk b n hn)),
      hI.inBf16 V.buf B q hB hrole hBdt hlt, hT' i jj hi (by omega), hT' i (jj + 1) hi hjj, hq,
      show c0 + (jj + 1) = c0 + jj + 1 by omega, ← Nat.add_assoc, hq]
  -- the IR loop
  obtain ⟨m', h1, hs, hh, hvr, hlds, hstg⟩ := wgEval_seqN (hk := hk)
    (fun t => .seq (.loadMatrixTile gReg V.buf j it (k16 / 16) (col.c / 16 + t) byY
      256 16 .b128 (layAB p.waves)) (.stageToSmem s gReg t .b128))
    (fun t m'' => Same m m'' ∧ m''.hbm = m.hbm ∧
      (∀ w l x, (x < 8 ∨ 12 ≤ x) → m''.vregs w l x = m.vregs w l x) ∧
      (∀ a, (a < off ∨ off + 512 * p.waves * t ≤ a) → m''.lds a = m.lds a) ∧
      (∀ t' w hb (l : Fin 32) d, t' < t → w < p.waves → hb < 2 → d < 4 →
        m''.lds (off + 512 * p.waves * t' + 512 * w + matSmemFragOff hb l + 4 * d) =
          packBf16Pair ((T' (16 * w + l.val % 16) (16 * t' + 8 * hb + 2 * d)).truncate 16)
            ((T' (16 * w + l.val % 16) (16 * t' + 8 * hb + 2 * d + 1)).truncate 16))) km
    (fun t m'' htk ⟨hs, hh, hvr, hlds, hstg⟩ => by
      have hkt' := hkt m'' hs.iters t
      have hwg : (if byY then m''.wgY else m''.wgX) = (if byY then E.by_ else E.bx) := by
        rw [hs.wgY, hs.wgX, hR.hwgY, hR.hwgX]
      have hld' : (m''.u32s j).toNat = ld := by
        rw [hs.u32s, hR.hu32s, hu32j, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hrs32]
      have hptr : m''.ptrs V.buf = ptrs V.buf := by rw [hs.ptrs, hR.hptrs]
      generalize hkT : k16 / 16 * (m''.loopIters it).toNat + (col.c / 16 + t) = kT at hkt'
      generalize hWG : (if byY then E.by_ else E.bx) = wg at hwg hr0v
      have hbound : ∀ w : Fin p.waves,
          2 * ((16 * (p.waves * (if byY then m''.wgY else m''.wgX) + w.val) + 16) * (m''.u32s j).toNat +
            (16 * kT + 16)) < 2 ^ 32 := by
        intro w
        rw [hwg, hld']
        have hw := w.isLt
        have h1 : (16 * (p.waves * wg + w.val) + 16) * ld ≤ rows * ld := Nat.mul_le_mul_right _ (by
          have : 16 * (p.waves * wg + w.val) + 16 ≤ r0 + 16 * p.waves := by rw [hr0v]; ring_nf; omega
          omega)
        have h2 : 16 * kT + 16 ≤ ld := by
          have : 16 * (t + 1) ≤ 16 * km := by omega
          omega
        omega
      simp only [wgEval, layAB, hkT]
      rw [if_pos hbound]
      simp only [Option.bind_some]
      refine ⟨_, rfl, ?_, ?_, ?_, ?_, ?_⟩
      · exact ⟨hs.wgX, hs.wgY, hs.ptrs, hs.u32s, hs.iters⟩
      · exact hh
      · intro w l x hx
        simp only [hWriteSpan_eq, tileRegBase_gReg]
        rw [if_neg (by omega)]; exact hvr w l x hx
      · intro a ha
        simp only [hspec, smSpec_stageOffset _ _ _ _ _ hNW]
        rw [stageToSmemWgLds_outside _ _ _ _ (by
          rcases ha with ha | ha
          · left; omega
          · right
            have : 512 * p.waves * (t + 1) = 512 * p.waves * t + 512 * p.waves := by ring
            omega)]
        exact hlds a (by
          rcases ha with ha | ha
          · left; exact ha
          · right
            have : 512 * p.waves * t ≤ 512 * p.waves * (t + 1) := Nat.mul_le_mul_left _ (by omega)
            omega)
      · intro t' w hb l d ht' hw hhb hd
        simp only [hspec, smSpec_stageOffset _ _ _ _ _ hNW]
        by_cases htt : t' = t
        · subst htt
          rw [stageToSmemWgLds_read_frag p.waves _ _ _ ⟨w, hw⟩ hb l hd]
          simp only [HWgMatrixState.readTile, tileRegBase_gReg]
          rw [hWriteSpan_in _ _ hd, hptr, hld', hwg]
          simp only [matTileByteOff, hh]
          have hmod2 : (2 * (l.val % 16) + hb % 2) / 2 = l.val % 16 := by omega
          have hmod2' : (2 * (l.val % 16) + hb % 2) % 2 = hb := by omega
          rw [hmod2, hmod2']
          have hl16 := Nat.mod_lt l.val (show 0 < 16 by omega)
          have hrow : 16 * (p.waves * wg + w) + l.val % 16 = r0 + (16 * w + l.val % 16) := by
            rw [hr0v]; ring
          rw [hrow, show 2 * ((r0 + (16 * w + l.val % 16)) * ld + (16 * kT + hb * 8)) + 4 * d =
            2 * ((r0 + (16 * w + l.val % 16)) * ld + (c0 + (16 * t' + 8 * hb + 2 * d))) by omega]
          exact hword _ _ (by omega) (by omega) (by omega)
        · have ht'' : t' < t := by omega
          rw [stageToSmemWgLds_outside _ _ _ _ (by
            left
            have := shAddr_lt (NW := p.waves) (hb := hb) l ht'' hw hd
            omega)]
          exact hstg t' w hb l d ht'' hw hhb hd) m
    ⟨Same.refl m, rfl, fun _ _ _ _ => rfl, fun _ _ => rfl, fun _ _ _ _ _ h => absurd h (Nat.not_lt_zero _)⟩
  refine ⟨m', h1, hR.update hs rfl ?_ ?_ rfl hh⟩
  · exact hc.frags_keep_low hR.frags fun w l x hx => hvr w l x (by right; simp [ECtx.a0] at hx ⊢; omega)
  · refine hc.shs_keep hkm hR.shs (fun s' hs' => by simp [upd, hs']) hlds ?_
    intro T hT
    simp only [upd, if_true, Option.some.injEq] at hT
    subst hT
    intro t w hb l d ht hw hhb hd
    exact hstg t w hb l d ht hw hhb hd

end OpLean.TileLang
