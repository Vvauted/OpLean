/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabRowSim
public import OpLean.Tile.QNan
public import OpLean.Tile.ElabGrid

/-!
# Row elaboration: statements (`OpLean.Tile.ElabRowStmt`)

`sim_rStore` (the lane-ordered `storeTile` writes exactly the logged row), `sim_rFill`,
`sim_rMap`, `sim_rReduce` (every lane of the IR butterfly of a word reduction holds the lane-free
tile reduction, `bfly_word_lane_indep`) and the structural
simulation `rStmt_sim` of every elaborated row statement against `exec hwModel`.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

section Sim

variable [HwFp] {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}

theorem sim_rStore (hI : IRLaunch p (collectLins p) E.L sz hbm0 ptrs u32s) (hk : HKernel)
    (hNW : 2 ≤ p.waves) {f v : Nat} {r c : AExpr} {h : HStmt} (he : rStore p f v r c = some h)
    {st st' : BState} (hex : exec hwModel p E (.copy (.fr f) (.view v r c) false) st = some st')
    {t : TState p.waves} (hR : RepR p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepR p E sz hbm0 ptrs u32s st' t' := by
  unfold rStore at he
  cases hv : p.viewBuf v with
  | none => rw [hv] at he; cases he
  | some VB =>
    obtain ⟨V, B⟩ := VB
    rw [hv] at he
    simp only at he
    by_cases hcond : B.dt = .f32 ∧ rowViewB p.waves V = true ∧ rowOrigin r c = true ∧
        isRowFrag p f = true
    · rw [if_pos hcond] at he
      cases he
      obtain ⟨hBdt, hrv, hro, hrf⟩ := hcond
      obtain ⟨F, hF, hFr, hFc, hFdt⟩ := isRowFrag_spec hrf
      obtain ⟨rfl, rfl⟩ := rowOrigin_spec hro
      obtain ⟨T, hT, hrole, hrb, hcb, rfl⟩ := exec_store hv hF hex
      obtain ⟨hV, hB⟩ := viewBuf_spec hv
      rw [eval_cx1, hFr] at hrb
      rw [eval_zero, hFc] at hcb
      refine ⟨_, run_storeTile hk hNW f V.buf (32 * p.waves) 1 t, ?_⟩
      have hViews := hI.views V (List.mem_of_getElem? hV)
      obtain ⟨-, -, -, -, hrs⟩ := rowView_spec hrv
      rw [hrs, eval_const] at hViews
      have hOut : ∃ B', p.bufs[V.buf]? = some B' ∧ B'.role = .output ∧ B'.dt = .f32 :=
        ⟨B, hB, hrole, hBdt⟩
      have hszb : E.bx * (32 * p.waves) + 32 * p.waves ≤ sz V.buf := by
        have : (E.bx + 1) * (32 * p.waves) ≤ V.rows.eval E.L.P * (32 * p.waves) :=
          Nat.mul_le_mul_right _ hrb
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      have hadr : ∀ (w : Fin p.waves) (l : Fin 32),
          hElemAddr64 (t.ptrs V.buf) t.wgX (p.waves * 32) 0 (w.val * 32 + l.val) =
            addr4 ptrs V.buf (E.bx * (32 * p.waves) + (32 * w.val + l.val)) := by
        intro w l; rw [hR.hptrs, hR.hwgX]; simp only [hElemAddr64, addr4]; congr 3; ring
      have hval : ∀ (w : Fin p.waves) (l : Fin 32), t.tregs w l f = T 0 (32 * w.val + l.val) :=
        fun w l => hR.frags f T (isRowFrag_lane hrf) hT w l
      have hcvt : (fun i j => hwModel.cvt F.dt B.dt (T i j)) = T := by
        funext i j; rw [hFdt, hBdt]; rfl
      rw [hcvt, eval_cx1, eval_zero, hFr, hFc]
      have hlane : ∀ (w : Fin p.waves) (l : Fin 32), 32 * w.val + l.val < 32 * p.waves := by
        intro w l; have := w.isLt; have := l.isLt; omega
      -- the hits of the logged row
      have hit : ∀ j, j < 32 * p.waves →
          V.hit E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) (E.bx * (32 * p.waves) + j) = some (0, j) := by
        intro j hj
        have := V.hit_elem E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) 0 j (by omega) hj
          ⟨by omega, by omega⟩ (fun i j' hi hj' _ he => by
            rw [elem_row hrv, elem_row hrv] at he
            have hi0 : i = 0 := by omega
            subst hi0
            simp only [Nat.add_zero, Nat.zero_add] at he
            exact ⟨rfl, by omega⟩)
        rwa [elem_row hrv, Nat.add_zero, Nat.zero_add] at this
      have hitInv : ∀ n ij, V.hit E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) n = some ij →
          ij.1 = 0 ∧ ij.2 < 32 * p.waves ∧ n = E.bx * (32 * p.waves) + ij.2 := by
        intro n ij hh
        obtain ⟨h1, h2, -, h4⟩ := V.hit_some E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) n ij hh
        rw [elem_row hrv] at h4
        have : ij.1 = 0 := by omega
        rw [this, Nat.add_zero, Nat.zero_add] at h4
        exact ⟨this, h2, h4.symm⟩
      -- lane addresses are injective output addresses
      have hlaneOut : ∀ (w : Fin p.waves) (l : Fin 32),
          (∃ B', p.bufs[V.buf]? = some B' ∧ B'.role = .output ∧ B'.dt = .f32) ∧
            E.bx * (32 * p.waves) + (32 * w.val + l.val) < sz V.buf :=
        fun w l => ⟨hOut, by have := hlane w l; omega⟩
      have hlogSome : ∀ (w : Fin p.waves) (l : Fin 32),
          logWrite st.out V E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) T V.buf
            (E.bx * (32 * p.waves) + (32 * w.val + l.val)) ≠ none := by
        intro w l
        simp only [logWrite, if_pos rfl, hit _ (hlane w l)]
        simp
      have hlogMono : ∀ b n, st.out b n ≠ none →
          logWrite st.out V E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) T b n ≠ none := by
        intro b n hn
        unfold logWrite
        split
        · split
          · simp
          · exact hn
        · exact hn
      refine
        { hwgX := hR.hwgX, hptrs := hR.hptrs, hu32s := hR.hu32s, frags := hR.frags,
          zero := hR.zero, negInf := hR.negInf, scal := hR.scal, outOk := ?_, out := ?_, frame := ?_ }
      · intro b n hn
        simp only at hn
        unfold logWrite at hn
        split at hn
        · rename_i hb
          subst hb
          cases hh : V.hit E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) n with
          | some ij =>
              obtain ⟨-, hj, rfl⟩ := hitInv n ij hh
              exact ⟨hOut, by omega⟩
          | none => rw [hh] at hn; exact hR.outOk _ n hn
        · exact hR.outOk b n hn
      · intro b n w0 hw
        simp only at hw ⊢
        unfold logWrite at hw
        split at hw
        · rename_i hb
          subst hb
          cases hh : V.hit E.L.P E.bx E.by_ E.bx 0 1 (32 * p.waves) n with
          | some ij =>
              rw [hh] at hw
              simp only [Option.some.injEq] at hw
              subst hw
              obtain ⟨hi0, hj, rfl⟩ := hitInv _ ij hh
              obtain ⟨i, j⟩ := ij
              simp only at hi0 hj ⊢
              subst hi0
              have hw32 : j / 32 < p.waves := by omega
              rw [wgWriteLanes_hit _ _ _ ⟨j / 32, hw32⟩ ⟨j % 32, Nat.mod_lt _ (by omega)⟩ _
                (by rw [hadr]; congr 2; simp only; omega)
                (fun w l hwl => by
                  rw [hadr] at hwl
                  have := (addr4_inj hI (hlaneOut w l) ⟨hOut, by omega⟩ hwl).2
                  have hw := w.isLt; have hl := l.isLt
                  exact ⟨Fin.ext (by simp only; omega), Fin.ext (by simp only; omega)⟩)]
              rw [hval]
              congr 1
              simp only; omega
          | none =>
              rw [hh] at hw
              simp only at hw
              have hnOk := hR.outOk _ n (by rw [hw]; simp)
              rw [wgWriteLanes_miss _ _ _ _ (fun w l hwl => by
                rw [hadr] at hwl
                have := (addr4_inj hI (hlaneOut w l) hnOk hwl).2
                exact hit_none_inv hh 0 (32 * w.val + l.val) (by omega) (hlane w l)
                  ⟨by omega, by omega⟩ (by rw [elem_row hrv]; simp only [Nat.add_zero, Nat.zero_add]; omega))]
              exact hR.out _ n w0 hw
        · rename_i hb
          have hnOk := hR.outOk b n (by rw [hw]; simp)
          rw [wgWriteLanes_miss _ _ _ _ (fun w l hwl => by
            rw [hadr] at hwl
            exact hb (addr4_inj hI (hlaneOut w l) hnOk hwl).1.symm)]
          exact hR.out b n w0 hw
      · intro a ha
        simp only at ha ⊢
        rw [wgWriteLanes_miss _ _ _ _ (fun w l hwl => by
          rw [hadr] at hwl
          exact ha _ _ (hlogSome w l) hwl)]
        exact hR.frame a (fun b n hn => ha b n (hlogMono b n hn))
    · rw [if_neg hcond] at he; cases he

theorem sim_rFill (hk : HKernel) (hNW : 2 ≤ p.waves) {f : Nat} {w0 : Word} {h : HStmt}
    (he : rFill p f w0 = some h) {st st' : BState}
    (hex : exec hwModel p E (.fill (.fr f) w0) st = some st')
    {t : TState p.waves} (hR : RepR p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepR p E sz hbm0 ptrs u32s st' t' := by
  unfold rFill at he
  by_cases hf : isLaneFrag p f = true
  · rw [if_pos hf] at he
    obtain ⟨F, hF, -⟩ := isLaneFrag_spec hf
    have hst := exec_fill_fr (M := hwModel) hF hex
    subst hst
    by_cases h0 : w0 = 0#32
    · rw [if_pos h0] at he; cases he
      refine ⟨_, run_tileMap hk hNW f .mov _ 0 t, hR.of rfl rfl rfl rfl rfl
        (hR.regsOk.upd hf _ rfl _ fun w l => ?_)⟩
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
        Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
      rw [hR.zero w l, h0]; rfl
    · rw [if_neg h0] at he
      by_cases h1 : w0 = 0xFF800000#32
      · rw [if_pos h1] at he; cases he
        refine ⟨_, run_tileMap hk hNW f .mov _ 0 t, hR.of rfl rfl rfl rfl rfl
          (hR.regsOk.upd hf _ rfl _ fun w l => ?_)⟩
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
          Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
        rw [hR.negInf w l, h1]; rfl
      · rw [if_neg h1] at he; cases he
  · rw [if_neg hf] at he; cases he

theorem sim_rMap (hk : HKernel) (hNW : 2 ≤ p.waves) (hpow : 2 ^ rStg p.waves = 32 * p.waves)
    (h1 : 1 ≤ rStg p.waves) {dst : Nat} {e : WordExpr} {ops : List Operand} {h : HStmt}
    (he : rMap p p.«body».rScalars dst e ops = some h) {st st' : BState}
    (hex : exec hwModel p E (.map dst e ops) st = some st')
    {t : TState p.waves} (hR : RepR p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepR p E sz hbm0 ptrs u32s st' t' := by
  unfold rMap at he
  by_cases hc : isLaneFrag p dst = true ∧ (fragCols p dst = 32 * p.waves ∨ wNoRed e = true)
  · rw [if_pos hc] at he
    obtain ⟨hlf, hcols⟩ := hc
    cases hrE : rExpr p p.«body».rScalars (rStg p.waves) ops (tR p p.«body».rScalars) e with
    | none => rw [hrE] at he; cases he
    | some x =>
        obtain ⟨s, r, n⟩ := x
        rw [hrE] at he
        simp only at he
        by_cases hn : n ≤ 40
        · rw [if_pos hn] at he; cases he
          obtain ⟨Fd, hFd, hready, rfl⟩ := exec_map hex
          obtain ⟨t1, e1, hP, hv⟩ := rExpr_sim (E := E) hk hNW hpow h1 hready e _ s r n hrE le_rfl t
            hR.regsOk
          have hR1 : RegsOk p E p.«body».rScalars st t1.regs :=
            hR.regsOk.frame fun w l i hi => hP.low w l i hi
          refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_tileMap hk hNW], ?_⟩
          refine hR.of rfl hP.hbm hP.wgX hP.ptrs hP.u32s (hR1.upd hlf _ rfl _ fun w l => ?_)
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
            Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec]
          show t1.regs w l (sReg r) = _
          rw [hv w l]
          have hfc : fragCols p dst = Fd.cols := by simp [fragCols, List.getD_eq_getElem?_getD, hFd]
          rcases hcols with hcols | hnr
          · rw [hfc] at hcols
            simp only [hcols, rStg]
            rfl
          · exact eval_noRed _ _ _ _ e hnr _
        · rw [if_neg hn] at he; cases he
  · rw [if_neg hc] at he; cases he

theorem sim_rReduce (hk : HKernel) (hNW : 2 ≤ p.waves) (hpow : 2 ^ rStg p.waves = 32 * p.waves)
    (h1 : 1 ≤ rStg p.waves) {dst src : Nat} {op : WordRedOp} {scratch : Option Nat} {h : HStmt}
    (he : rReduce p dst src op = some h) {st st' : BState}
    (hex : exec hwModel p E (.reduce dst src (.word op) .rows scratch) st = some st')
    {t : TState p.waves} (hR : RepR p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepR p E sz hbm0 ptrs u32s st' t' := by
  unfold rReduce at he
  by_cases hc : isRowFrag p src = true ∧ isLaneFrag p dst = true
  · rw [if_pos hc] at he; cases he
    obtain ⟨hsrc, hdst⟩ := hc
    obtain ⟨Fs, S, hFs, hS, hout, hfr⟩ := exec_reduceRows hex
    obtain ⟨F, hF, -, hFc, -⟩ := isRowFrag_spec hsrc
    rw [hF] at hFs; cases hFs
    obtain ⟨lds', e2⟩ := run_tileReduce hk hNW dst src (wordRedOpToHReduceKind op) 1 (rStg p.waves) t
    refine ⟨_, e2, hR.of hout rfl rfl rfl rfl (hR.regsOk.upd hdst _ hfr _ fun w l => ?_)⟩
    have hlane : 32 * w.val + l.val < 2 ^ Nat.log2 (32 * p.waves) := by
      have hh : 2 ^ Nat.log2 (32 * p.waves) = 32 * p.waves := hpow
      rw [hh]; have := w.isLt; have := l.isLt; omega
    rw [reduce_lane hpow h1 t src (fun x => S 0 x) (hR.frags src S (isRowFrag_lane hsrc) hS), hFc]
    show _ = bfly (RedOp.word op).comb (fun j' => S 0 j') (Nat.log2 (32 * p.waves)) 0
    rw [← bfly_word_lane_indep op _ _ _ hlane, bfly_eq_wordButterfly, wordButterfly_eq_butterflyTree]
    rfl
  · rw [if_neg hc] at he; cases he

theorem rStmt_inv_seq {nS : Nat} {a b : Stmt} {h : HStmt} (he : rStmt p nS (.seq a b) = some h) :
    ∃ x y, rStmt p nS a = some x ∧ rStmt p nS b = some y ∧ h = .seq x y := by
  simp only [rStmt, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
  obtain ⟨x, hx, y, hy, rfl⟩ := he
  exact ⟨x, y, hx, hy, rfl⟩

/-- **Simulation of elaborated row statements.** -/
theorem rStmt_sim (hI : IRLaunch p (collectLins p) E.L sz hbm0 ptrs u32s) (hk : HKernel)
    (hNW : 2 ≤ p.waves) (hpow : 2 ^ rStg p.waves = 32 * p.waves) (h1 : 1 ≤ rStg p.waves) :
    ∀ (s : Stmt) (h : HStmt) (st st' : BState) (t : TState p.waves),
      rStmt p p.«body».rScalars s = some h → exec hwModel p E s st = some st' →
      RepR p E sz hbm0 ptrs u32s st t →
      ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepR p E sz hbm0 ptrs u32s st' t' := by
  intro s
  induction s with
  | «skip» =>
      intro h st st' t he hex hR
      simp only [rStmt, Option.some.injEq] at he; subst he
      simp only [exec, Option.some.injEq] at hex; subst hex
      exact ⟨t, rfl, hR⟩
  | «barrier» =>
      intro h st st' t he hex hR
      simp only [rStmt, Option.some.injEq] at he; subst he
      simp only [exec, Option.some.injEq] at hex; subst hex
      exact ⟨t, rfl, hR⟩
  | «seq» a b iha ihb =>
      intro h st st' t he hex hR
      obtain ⟨x, y, hx, hy, rfl⟩ := rStmt_inv_seq he
      simp only [exec, Option.bind_eq_some_iff] at hex
      obtain ⟨st1, e1, e2⟩ := hex
      obtain ⟨t1, r1, hR1⟩ := iha x st st1 t hx e1 hR
      obtain ⟨t2, r2, hR2⟩ := ihb y st1 st' t1 hy e2 hR1
      exact ⟨t2, by rw [run_seq, r1, Option.bind_some, r2], hR2⟩
  | «loop» => intro h st st' t he; simp [rStmt] at he
  | ite => intro h st st' t he; simp [rStmt] at he
  | copy src dst mask =>
      intro h st st' t he hex hR
      cases src <;> cases dst <;> cases mask <;> simp only [rStmt, reduceCtorEq] at he <;>
        try cases he
      · exact sim_rLoad hI hk hNW he hex hR
      · exact sim_rStore hI hk hNW he hex hR
  | fill dst w =>
      intro h st st' t he hex hR
      cases dst <;> simp only [rStmt, reduceCtorEq] at he <;> try cases he
      exact sim_rFill hk hNW he hex hR
  | gemm => intro h st st' t he; simp [rStmt] at he
  | map dst e ops =>
      intro h st st' t he hex hR
      simp only [rStmt] at he
      exact sim_rMap hk hNW hpow h1 he hex hR
  | epi => intro h st st' t he; simp [rStmt] at he
  | reduce dst src op dim scratch =>
      intro h st st' t he hex hR
      cases op <;> cases dim <;> simp only [rStmt, reduceCtorEq] at he <;> try cases he
      exact sim_rReduce hk hNW hpow h1 he hex hR

end Sim

end OpLean.TileLang
