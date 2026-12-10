/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabSimD

/-!
# Tile elaboration: correctness at the IR level (`OpLean.Tile.ElabCorrect`)

* `sim`: compositional simulation — if a statement elaborates (`ECtx.elabS`) and the reference
  semantics runs it (`exec hwModel`), then from every IR matrix state representing the tile state
  (`Rep`) the IR evaluator `wgEval` runs the elaborated statement to a state representing the
  result (structural cases `seq`, serial `loop ↦ forLoop` with the loop-counter invariant, and the
  leaf simulations of `OpLean.Tile.ElabSim{A,B,C,D}`).
* **`elab_correct`** (per block): for a well-typed program with `p.elab = some hk` and an IR launch
  representing the tile launch (`IRLaunch`), the reference interpreter `HStmt.run` of the IR runs
  the elaborated kernel body from the initial IR state of block `(bx, by)` and its final HBM holds
  exactly the block's write log of the tile semantics (`blockRun`) at the output addresses, and the
  launch HBM everywhere else.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## Inversion of the structural elaboration cases -/

section Inv

variable {c : ECtx} {p : Prog} {nS : Nat}

theorem elabS_seq_inv {sc : List Nat} {a b : Stmt} {h : HStmt}
    (he : c.elabS p nS sc (.seq a b) = some h) :
    ∃ x y, c.elabS p nS sc a = some x ∧ c.elabS p nS sc b = some y ∧ h = .seq x y := by
  simp only [ECtx.elabS, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
  obtain ⟨x, hx, y, hy, rfl⟩ := he
  exact ⟨x, y, hx, hy, rfl⟩

theorem elabS_loop_inv {sc : List Nat} {it stg : Nat} {trips : Lin} {body : Stmt} {h : HStmt}
    (he : c.elabS p nS sc (.loop it trips stg body) = some h) :
    it ∉ sc ∧ it < 18 ∧ ∃ j hb, linIdx? c.lins trips = some j ∧ c.elabS p nS (it :: sc) body = some hb ∧
      findParamIdx? (c.u32Names nS) (pname j) = some j ∧ j < 16 ∧
      h = .forLoop "k" it (.param (pname j)) (.seq hb .syncThreads) := by
  simp only [ECtx.elabS] at he
  split at he
  · cases he
  · rename_i hit
    rcases hj : linIdx? c.lins trips with _ | j
    · simp [hj] at he
    · simp only [hj, Option.bind_eq_some_iff] at he
      obtain ⟨hb, hb1, hb2⟩ := he
      split at hb2
      · rename_i hcond
        simp only [Option.some.injEq] at hb2
        have hjs := linIdx?_spec hj
        have hjl : j < c.lins.length := by
          by_contra hh; rw [List.getElem?_eq_none (by omega)] at hjs; cases hjs
        exact ⟨fun h => hit (Or.inl h), by omega, j, hb, rfl, hb1,
          findParamIdx_u32Names c nS j hjl, hcond, hb2.symm⟩
      · cases hb2

theorem elabS_binds : ∀ (s : Stmt) (sc : List Nat) (h : HStmt), c.elabS p nS sc s = some h →
    ∀ x ∈ sc, x ∉ s.binds := by
  intro s
  induction s with
  | seq a b iha ihb =>
      intro sc h he x hx
      obtain ⟨y, z, hy, hz, -⟩ := elabS_seq_inv he
      simp only [Stmt.binds, List.mem_append, not_or]
      exact ⟨iha sc y hy x hx, ihb sc z hz x hx⟩
  | loop it trips stg body ih =>
      intro sc h he x hx
      obtain ⟨hit, -, j, hb, -, hb1, -⟩ := elabS_loop_inv he
      simp only [Stmt.binds, List.mem_cons, not_or]
      exact ⟨fun h => hit (h ▸ hx), ih (it :: sc) hb hb1 x (List.mem_cons_of_mem _ hx)⟩
  | ite cnd a b iha ihb =>
      intro sc h he; simp [ECtx.elabS] at he
  | _ => intro _ _ _ _ _; simp [Stmt.binds]

theorem epiStmt_frag (r : TileReg) (nL : Nat) : ∀ e : EpilogueAst, wgMatFragment (epiStmt r nL e) = true
  | .id | .exp2 | .square | .scale _ | .bias _ | .clampLo _ => rfl
  | .relu => rfl
  | .seq a b => by simp [epiStmt, wgMatFragment, epiStmt_frag r nL a, epiStmt_frag r nL b]

theorem elabS_frag : ∀ (s : Stmt) (sc : List Nat) (h : HStmt), c.elabS p nS sc s = some h →
    wgMatFragment h = true := by
  intro s
  induction s with
  | skip => intro sc h he; simp [ECtx.elabS] at he; subst he; rfl
  | barrier => intro sc h he; simp [ECtx.elabS] at he; subst he; rfl
  | seq a b iha ihb =>
      intro sc h he
      obtain ⟨y, z, hy, hz, rfl⟩ := elabS_seq_inv he
      simp [wgMatFragment, iha sc y hy, ihb sc z hz]
  | loop it trips stg body ih =>
      intro sc h he
      obtain ⟨-, -, j, hb, -, hb1, -, -, rfl⟩ := elabS_loop_inv he
      simp [wgMatFragment, ih _ hb hb1]
  | ite cnd a b iha ihb => intro sc h he; simp [ECtx.elabS] at he
  | copy src dst mask =>
      intro sc h he
      cases src <;> cases dst <;> cases mask <;> simp only [ECtx.elabS] at he <;> try cases he
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, rfl⟩ := elabLoad_inv he
        exact wgMatFragment_seqN _ (fun _ => rfl) _
      · obtain ⟨_, _, _, _, _, _, _, _, rfl⟩ := elabStore_inv he
        exact wgMatFragment_seqN _ (fun _ => rfl) _
  | fill dst w =>
      intro sc h he
      cases dst <;> simp only [ECtx.elabS] at he <;> try cases he
      simp only [Option.bind_eq_some_iff] at he
      obtain ⟨g, -, hg⟩ := he
      split at hg
      · cases hg; exact wgMatFragment_seqN _ (fun _ => rfl) _
      · cases hg
  | gemm a b cc =>
      intro sc h he
      cases a <;> cases b <;> simp only [ECtx.elabS] at he <;> try cases he
      obtain ⟨_, _, _, _, _, _, _, rfl⟩ := elabGemm_inv he
      refine wgMatFragment_seqN _ (fun t => ?_) _
      simp only [ECtx.gemmStep, wgMatFragment, Bool.and_eq_true]
      exact ⟨wgMatFragment_seqN _ (fun _ => rfl) _, wgMatFragment_seqN _ (fun _ => rfl) _,
        wgMatFragment_seqN _ (fun _ => rfl) _⟩
  | map => intro sc h he; simp [ECtx.elabS] at he
  | epi f e =>
      intro sc h he
      simp only [ECtx.elabS, Option.map_eq_some_iff] at he
      obtain ⟨g, -, rfl⟩ := he
      exact wgMatFragment_seqN _ (fun _ => epiStmt_frag _ _ _) _
  | reduce => intro sc h he; simp [ECtx.elabS] at he

end Inv

/-! ## The compositional simulation -/

section Sim

variable [HwFp] {c : ECtx} {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}

/-- `Rep` only depends on the iterators in scope. -/
theorem Rep.scope {sc sc' : List Nat} {st st' : BState} {m m' : HWgMatrixState p.waves}
    (h : Rep c p E sz hbm0 ptrs u32s sc st m)
    (hst : st'.sh = st.sh ∧ st'.fr = st.fr ∧ st'.out = st.out)
    (hm : m'.hbm = m.hbm ∧ m'.lds = m.lds ∧ m'.wgX = m.wgX ∧ m'.wgY = m.wgY ∧ m'.ptrs = m.ptrs ∧
      m'.u32s = m.u32s ∧ m'.vregs = m.vregs)
    (hit : ∀ x ∈ sc', m'.loopIters x = BitVec.ofNat 32 (st'.it x) ∧ st'.it x < 2 ^ 32) :
    Rep c p E sz hbm0 ptrs u32s sc' st' m' where
  hwgX := hm.2.2.1.trans h.hwgX
  hwgY := hm.2.2.2.1.trans h.hwgY
  hptrs := hm.2.2.2.2.1.trans h.hptrs
  hu32s := hm.2.2.2.2.2.1.trans h.hu32s
  iters := hit
  frags := fun f g T hg hT => by rw [hm.2.2.2.2.2.2]; rw [hst.2.1] at hT; exact h.frags f g T hg hT
  shs := fun s k T hk hT => by rw [hm.2.1]; rw [hst.1] at hT; exact h.shs s k T hk hT
  outOk := fun b n hn => by rw [hst.2.2] at hn; exact h.outOk b n hn
  out := fun b n w hw => by rw [hm.1]; rw [hst.2.2] at hw; exact h.out b n w hw
  frame := fun a ha => by rw [hm.1]; exact h.frame a (by rw [← hst.2.2]; exact ha)

theorem iterN_some_prefix {α : Type} (f : Nat → α → Option α) (s : α) :
    ∀ n s', iterN f (n + 1) s = some s' → ∃ s₁, iterN f n s = some s₁ ∧ f n s₁ = some s' := by
  intro n s' h
  simp only [iterN, Option.bind_eq_some_iff] at h
  exact h

theorem sim (hc : CtxOk c p) (hI : IRLaunch p c.lins E.L sz hbm0 ptrs u32s) (hk : HKernel) (nS : Nat)
    (hsm : hk.smemTiles = smSpecs p.waves 0 0 c.stg) (hu : hk.u32Params = c.u32Names nS) :
    ∀ (s : Stmt) (sc : List Nat) (h : HStmt) (st st' : BState) (m : HWgMatrixState p.waves),
      c.elabS p nS sc s = some h → exec hwModel p E s st = some st' →
      Rep c p E sz hbm0 ptrs u32s sc st m →
      ∃ m', wgEval hk p.waves h m = some m' ∧ Rep c p E sz hbm0 ptrs u32s sc st' m' ∧
        ∀ x, x ∉ s.binds → st'.it x = st.it x := by
  intro s
  induction s with
  | skip =>
      intro sc h st st' m he hex hR
      simp [ECtx.elabS] at he; subst he
      simp only [exec, Option.some.injEq] at hex; subst hex
      exact ⟨m, rfl, hR, fun _ _ => rfl⟩
  | barrier =>
      intro sc h st st' m he hex hR
      simp [ECtx.elabS] at he; subst he
      simp only [exec, Option.some.injEq] at hex; subst hex
      exact ⟨m, rfl, hR, fun _ _ => rfl⟩
  | seq a b iha ihb =>
      intro sc h st st' m he hex hR
      obtain ⟨x, y, hx, hy, rfl⟩ := elabS_seq_inv he
      simp only [exec, Option.bind_eq_some_iff] at hex
      obtain ⟨st1, h1, h2⟩ := hex
      obtain ⟨m1, e1, hR1, hit1⟩ := iha sc x st st1 m hx h1 hR
      obtain ⟨m2, e2, hR2, hit2⟩ := ihb sc y st1 st' m1 hy h2 hR1
      refine ⟨m2, by simp only [wgEval, e1, Option.bind_some, e2], hR2, fun z hz => ?_⟩
      simp only [Stmt.binds, List.mem_append, not_or] at hz
      rw [hit2 z hz.2, hit1 z hz.1]
  | loop it trips stg body ih =>
      intro sc h st st' m he hex hR
      obtain ⟨hitsc, hit18, j, hb, hj, hb1, hfind, hj16, rfl⟩ := elabS_loop_inv he
      have hnb : it ∉ body.binds := elabS_binds body (it :: sc) hb hb1 it List.mem_cons_self
      obtain ⟨hn32, hu32⟩ := hI.params j trips (linIdx?_spec hj)
      simp only [exec] at hex
      generalize hn : trips.eval E.L.P = n at hex hn32 hu32
      have hlim : (evalPipelinedLoopLim hk.u32Params m.u32s (.param (pname j))).toNat = n := by
        simp only [evalPipelinedLoopLim, hu, hfind, Nat.mod_eq_of_lt hj16, hR.hu32s, hu32,
          BitVec.toNat_ofNat, Nat.mod_eq_of_lt hn32]
      let m0 : HWgMatrixState p.waves := { m with
        loopIters := bvSetIdx m.loopIters (it % 18) 0#32
        loopLims := bvSetIdx m.loopLims (it % 18) (BitVec.ofNat 32 n) }
      let F := fun i s => if HWgMatrixState.loopIters s it = BitVec.ofNat 32 i then
          Option.map (wgIncr it) ((wgEval hk p.waves hb s).bind fun x => some x) else none
      -- the loop invariant
      have key : ∀ k, k ≤ n → ∀ stk, iterN (fun i s => exec hwModel p E body { s with it := upd s.it it i }) k st = some stk →
          ∃ mk, loopRun F k m0 = some mk ∧ Rep c p E sz hbm0 ptrs u32s sc stk mk ∧
            mk.loopIters it = BitVec.ofNat 32 k ∧ ∀ x, x ∉ it :: body.binds → stk.it x = st.it x := by
        intro k
        induction k with
        | zero =>
            intro _ stk hst
            simp only [iterN, Option.some.injEq] at hst; subst hst
            refine ⟨m0, rfl, hR.scope ⟨rfl, rfl, rfl⟩ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ ?_, ?_, fun _ _ => rfl⟩
            · intro x hx
              have hxit : x ≠ it := fun h => hitsc (h ▸ hx)
              simp only [m0]
              rw [bvSetIdx_of_ne _ _ (by rw [Nat.mod_eq_of_lt hit18]; exact hxit)]
              exact hR.iters x hx
            · simp [m0, Nat.mod_eq_of_lt hit18]
        | succ k ihk =>
            intro hk stk hst
            obtain ⟨st1, h1, h2⟩ := iterN_some_prefix _ _ k stk hst
            obtain ⟨mk, ek, hRk, hitk, hstk⟩ := ihk (by omega) st1 h1
            -- the body under the iterator
            have hRb : Rep c p E sz hbm0 ptrs u32s (it :: sc) { st1 with it := upd st1.it it k } mk :=
              hRk.scope ⟨rfl, rfl, rfl⟩ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by
                intro x hx
                rcases List.mem_cons.1 hx with rfl | hx
                · simp only [upd_same]; exact ⟨hitk, by omega⟩
                · have hxit : x ≠ it := fun h => hitsc (h ▸ hx)
                  simp only [upd_ne _ _ hxit]; exact hRk.iters x hx)
            obtain ⟨mb, eb, hRb', hitb⟩ := ih (it :: sc) hb _ stk mk hb1 h2 hRb
            have hstit : stk.it it = k := by rw [hitb it hnb]; simp
            refine ⟨wgIncr it mb, ?_, ?_, ?_, ?_⟩
            · rw [loopRun_succ, ek, Option.bind_some]
              simp only [F, hitk, if_true, wgEval, eb, Option.bind_some, Option.map_some]
            · refine hRb'.scope ⟨rfl, rfl, rfl⟩ ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ ?_
              intro x hx
              have hxit : x ≠ it := fun h => hitsc (h ▸ hx)
              simp only [wgIncr]
              rw [bvSetIdx_of_ne _ _ (by rw [Nat.mod_eq_of_lt hit18]; exact hxit)]
              exact hRb'.iters x (List.mem_cons_of_mem _ hx)
            · simp only [wgIncr, Nat.mod_eq_of_lt hit18, bvSetIdx_same]
              rw [(hRb'.iters it List.mem_cons_self).1, hstit, BitVec.ofNat_add]
            · intro x hx
              simp only [List.mem_cons, not_or] at hx
              rw [hitb x hx.2]
              simp only [upd_ne _ _ hx.1]
              exact hstk x (by simp [hx.1, hx.2])
      obtain ⟨mn, en, hRn, hitn, hstn⟩ := key n le_rfl st' hex
      refine ⟨mn, ?_, hRn, fun x hx => hstn x hx⟩
      simp only [wgEval, hlim]
      simp only [F, m0] at en
      rw [en]
      simp [hitn]
  | ite cnd a b iha ihb => intro sc h st st' m he; simp [ECtx.elabS] at he
  | copy src dst mask =>
      intro sc h st st' m he hex hR
      cases src <;> cases dst <;> cases mask <;> simp only [ECtx.elabS] at he <;> try cases he
      · obtain ⟨m', e', hR'⟩ := sim_load hc hI hk hsm he hex hR
        obtain ⟨V, B, S, _, _, _, _, _, hv, hS, _⟩ := elabLoad_inv he
        obtain ⟨-, -, -, rfl⟩ := exec_load hv hS hex
        exact ⟨m', e', hR', fun _ _ => rfl⟩
      · obtain ⟨m', e', hR'⟩ := sim_store hc hI hk he hex hR
        obtain ⟨V, B, g, _, hv, hg, _⟩ := elabStore_inv he
        obtain ⟨F, hF, -⟩ := hc.geo hg
        obtain ⟨_, -, -, -, -, rfl⟩ := exec_store hv hF hex
        exact ⟨m', e', hR', fun _ _ => rfl⟩
  | fill dst w =>
      intro sc h st st' m he hex hR
      cases dst <;> simp only [ECtx.elabS] at he <;> try cases he
      simp only [Option.bind_eq_some_iff] at he
      obtain ⟨g, hg, hh⟩ := he
      split at hh
      · rename_i hw
        cases hh; subst hw
        obtain ⟨m', e', hR'⟩ := sim_fill hc hk hg hex hR
        obtain ⟨F, hF, -⟩ := hc.geo hg
        have := exec_fill_fr hF hex
        subst this
        exact ⟨m', e', hR', fun _ _ => rfl⟩
      · cases hh
  | gemm a b cc =>
      intro sc h st st' m he hex hR
      cases a <;> cases b <;> simp only [ECtx.elabS] at he <;> try cases he
      obtain ⟨m', e', hR'⟩ := sim_gemm hc hk hsm he hex hR
      obtain ⟨ma, mb, g, hma, hmb, hg, -, -⟩ := elabGemm_inv he
      obtain ⟨Sa, hSa, -⟩ := hc.shared hma
      obtain ⟨Sb, hSb, -⟩ := hc.shared hmb
      obtain ⟨Fc, hFc, -⟩ := hc.geo hg
      obtain ⟨_, _, _, -, -, -, rfl⟩ := exec_gemm hSa hSb hFc hex
      exact ⟨m', e', hR', fun _ _ => rfl⟩
  | map => intro sc h st st' m he; simp [ECtx.elabS] at he
  | epi f e =>
      intro sc h st st' m he hex hR
      simp only [ECtx.elabS, Option.map_eq_some_iff] at he
      obtain ⟨g, hg, rfl⟩ := he
      obtain ⟨m', e', hR'⟩ := sim_epi hc hI hk hg hex hR
      obtain ⟨_, -, rfl⟩ := exec_epi hex
      exact ⟨m', e', hR', fun _ _ => rfl⟩
  | reduce => intro sc h st st' m he; simp [ECtx.elabS] at he

end Sim

/-! ## The block-level theorem -/

theorem run_eq_wgEval' [HwFp] (hk : HKernel) (NW : Nat) (hNW : 2 ≤ NW) (s : HStmt)
    (hs : wgMatFragment s = true) (t : TState NW) :
    s.run hk NW t = (wgEval hk NW s t.toMat).map t.ofMat := by
  obtain ⟨n, rfl⟩ : ∃ n, NW = n + 2 := ⟨NW - 2, by omega⟩
  exact run_eq_wgEval hk n s hs t

theorem mkCtx_lins {p : Prog} {c : ECtx} (h : mkCtx p = some c) : c.lins = collectLins p := by
  unfold mkCtx at h
  split at h
  · dsimp only at h
    split at h
    · simp only [Option.some.injEq] at h; subst h; rfl
    · cases h
  · cases h

theorem elab_inv {p : Prog} {hk : HKernel} (he : p.elab = some hk) :
    ∃ c body, mkCtx p = some c ∧ c.elabS p p.body.nScalars [] p.body = some body ∧
      hk = c.kernel p p.body.nScalars body := by
  simp only [Prog.elab, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
  obtain ⟨c, hc, body, hb, rfl⟩ := he
  exact ⟨c, body, hc, hb, rfl⟩

/-- **Correctness of the elaboration at the IR level (per block).** For a well-typed program whose
elaboration succeeds, every launch satisfying the launch facts, every IR launch representing it
(`IRLaunch`: buffer placement, input contents, view address bounds, parameter values) and every
block `(bx, by)` of the grid: the tile semantics runs the block (D2), the IR reference interpreter
runs the elaborated kernel body from the initial IR state of the block, and the final IR HBM holds
the block's write log at the output addresses (`addr4 ptrs b n` for element `n` of buffer `b`) and
the launch HBM at every other address. -/
theorem elab_correct [HwFp] (p : Prog) (hk : HKernel) (he : p.elab = some hk) (hW : WellTyped p)
    (L : Launch) (hL : LaunchPre p L) (bx by_ : Nat) (hbx : bx < p.gridX.eval L.P)
    (hby : by_ < p.gridY.eval L.P) (sz : Nat → Nat) (hbm0 : BitVec 64 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hI : IRLaunch p (collectLins p) L sz hbm0 ptrs u32s) (wgZ : Nat) :
    ∃ st t, blockRun hwModel p L bx by_ = some st ∧
      hk.body.run hk p.waves (TState.init hk p.waves hbm0 ptrs u32s bx by_ wgZ) = some t ∧
      (∀ b n w, st.out b n = some w → t.hbm (addr4 ptrs b n) = w) ∧
      (∀ a, (∀ b n, st.out b n ≠ none → addr4 ptrs b n ≠ a) → t.hbm a = hbm0 a) ∧
      (∀ b n, st.out b n ≠ none → (∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n < sz b) := by
  obtain ⟨c, body, hc, hb, rfl⟩ := elab_inv he
  have hok := mkCtx_ok hc
  rw [← mkCtx_lins hc] at hI
  obtain ⟨st, hst, -⟩ := block_total hwModel p L hW hL bx by_ hbx hby
  let E : Env := ⟨L, bx, by_⟩
  let t0 : TState p.waves := TState.init (c.kernel p p.body.nScalars body) p.waves hbm0 ptrs u32s bx by_ wgZ
  have hR0 : Rep c p E sz hbm0 ptrs u32s [] BState.init t0.toMat :=
    { hwgX := rfl, hwgY := rfl, hptrs := rfl, hu32s := rfl
      iters := fun _ h => absurd h List.not_mem_nil
      frags := fun _ _ _ _ h => by cases h
      shs := fun _ _ _ _ h => by cases h
      outOk := fun _ _ h => absurd rfl h
      out := fun _ _ _ h => by cases h
      frame := fun _ _ => rfl }
  obtain ⟨m', e', hR', -⟩ := sim hok hI (c.kernel p p.body.nScalars body) p.body.nScalars rfl rfl
    p.body [] body BState.init st t0.toMat hb hst hR0
  refine ⟨st, t0.ofMat m', hst, ?_, fun b n w hw => hR'.out b n w hw, fun a ha => hR'.frame a ha,
    fun b n hn => hR'.outOk b n hn⟩
  show HStmt.run _ p.waves (.parGrid p.name [.param "GX", .param "GY"] p.waves body) t0 = _
  simp only [HStmt.run]
  rw [run_eq_wgEval' _ p.waves hok.waves body (elabS_frag p.body [] body hb) t0, e']
  rfl

end OpLean.TileLang
