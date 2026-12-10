/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabLeaf

/-!
# Tile elaboration: leaf simulations I (`OpLean.Tile.ElabSimA`)

Characterisation of the reference semantics on the elaborated leaves, frame lemmas of `Rep`, and the
simulations of `fill acc 0`, `epi acc e` and the cooperative `copy view → sh`.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## The reference semantics on the elaborated leaves -/

section ExecChar

variable [HwFp] {M : ElemModel} {p : Prog} {E : Env} {st st' : BState}

theorem lt_of_getElem? {α : Type} {l : List α} {i : Nat} {a : α} (h : l[i]? = some a) : i < l.length := by
  by_contra hh; rw [List.getElem?_eq_none (by omega)] at h; cases h

theorem exec_fill_fr {f : Nat} {w : Word} {F : FBuf} (hF : p.frags[f]? = some F)
    (h : exec M p E (.fill (.fr f) w) st = some st') :
    st' = { st with fr := upd st.fr f (some fun _ _ => w) } := by
  have hf := lt_of_getElem? hF
  simp only [exec, Prog.locShape, hF, Option.map_some, writeLoc, hf, if_true, Option.some.injEq] at h
  exact h.symm

theorem exec_epi {f : Nat} {e : EpilogueAst} (h : exec M p E (.epi f e) st = some st') :
    ∃ T, st.fr f = some T ∧
      st' = { st with fr := upd st.fr f (some fun i j => e.eval E.L.scalars (T i j)) } := by
  simp only [exec] at h
  cases hT : st.fr f with
  | none => rw [hT] at h; cases h
  | some T => rw [hT] at h; simp only [Option.some.injEq] at h; exact ⟨T, rfl, h.symm⟩

theorem exec_load {v s : Nat} {r col : AExpr} {V : GView} {B : GBuf} {S : SBuf}
    (hv : p.viewBuf v = some (V, B)) (hs : p.shared[s]? = some S)
    (h : exec M p E (.copy (.view v r col) (.sh s) false) st = some st') :
    B.role = .input ∧ r.eval E.bx E.by_ st.it + S.rows ≤ V.rows.eval E.L.P ∧
      col.eval E.bx E.by_ st.it + S.cols ≤ V.cols.eval E.L.P ∧
      st' = { st with sh := (upd st.sh s (some fun i j => M.cvt B.dt S.dt
        (if V.Inb E.L.P (r.eval E.bx E.by_ st.it + i) (col.eval E.bx E.by_ st.it + j) then
          E.L.G V.buf (V.elem E.L.P E.bx E.by_ (r.eval E.bx E.by_ st.it + i) (col.eval E.bx E.by_ st.it + j))
        else 0))) } := by
  obtain ⟨hV, hB⟩ := viewBuf_spec hv
  have hsl := lt_of_getElem? hs
  simp only [exec, Prog.copyShape, Prog.locShape, hs, Option.map_some, Prog.locDt, hV, hB,
    Option.bind_some, readLoc, hv] at h
  by_cases hc : B.role = .input ∧ (false = true ∨
      (r.eval E.bx E.by_ st.it + S.rows ≤ V.rows.eval E.L.P ∧
        col.eval E.bx E.by_ st.it + S.cols ≤ V.cols.eval E.L.P))
  · rw [if_pos hc] at h
    simp only [Option.bind_some, writeLoc, hsl, if_true, Option.some.injEq] at h
    obtain ⟨h1, h2 | h2⟩ := hc
    · cases h2
    · exact ⟨h1, h2.1, h2.2, h.symm⟩
  · rw [if_neg hc] at h; cases h

theorem exec_store {f v : Nat} {r col : AExpr} {V : GView} {B : GBuf} {F : FBuf}
    (hv : p.viewBuf v = some (V, B)) (hF : p.frags[f]? = some F)
    (h : exec M p E (.copy (.fr f) (.view v r col) false) st = some st') :
    ∃ T, st.fr f = some T ∧ B.role = .output ∧ r.eval E.bx E.by_ st.it + F.rows ≤ V.rows.eval E.L.P ∧
      col.eval E.bx E.by_ st.it + F.cols ≤ V.cols.eval E.L.P ∧
      st' = { st with out := (logWrite st.out V E.L.P E.bx E.by_ (r.eval E.bx E.by_ st.it)
        (col.eval E.bx E.by_ st.it) F.rows F.cols (fun i j => M.cvt F.dt B.dt (T i j))) } := by
  obtain ⟨hV, hB⟩ := viewBuf_spec hv
  simp only [exec, Prog.copyShape, Prog.locShape, hF, Option.map_some, Prog.locDt, hV, hB,
    Option.bind_some, readLoc] at h
  cases hT : st.fr f with
  | none => rw [hT] at h; cases h
  | some T =>
      rw [hT] at h
      simp only [Option.bind_some, writeLoc, hv] at h
      by_cases hc : B.role = .output ∧ (false = true ∨
          (r.eval E.bx E.by_ st.it + F.rows ≤ V.rows.eval E.L.P ∧
            col.eval E.bx E.by_ st.it + F.cols ≤ V.cols.eval E.L.P))
      · rw [if_pos hc] at h
        simp only [Option.some.injEq] at h
        obtain ⟨h1, h2 | h2⟩ := hc
        · cases h2
        · exact ⟨T, rfl, h1, h2.1, h2.2, h.symm⟩
      · rw [if_neg hc] at h; cases h

theorem exec_gemm {a b cc : Nat} {Sa Sb : SBuf} {Fc : FBuf} (ha : p.shared[a]? = some Sa)
    (hb : p.shared[b]? = some Sb) (hF : p.frags[cc]? = some Fc)
    (h : exec M p E (.gemm (.sh a) (.sh b) cc) st = some st') :
    ∃ A B Cv, st.sh a = some A ∧ st.sh b = some B ∧ st.fr cc = some Cv ∧
      st' = { st with fr := upd st.fr cc (some fun i j =>
        (List.range (Sa.cols / 16)).foldl (fun acc t =>
          M.mma Sa.dt Sb.dt Fc.dt (fun k => A i (16 * t + k.val)) (fun k => B j (16 * t + k.val)) acc)
          (Cv i j)) } := by
  simp only [exec, Prog.locShape, ha, hb, Option.map_some, Prog.locDt, hF, readLoc] at h
  cases hA : st.sh a with
  | none => rw [hA] at h; cases h
  | some A =>
      cases hB : st.sh b with
      | none => rw [hA, hB] at h; cases h
      | some B =>
          cases hC : st.fr cc with
          | none => rw [hA, hB, hC] at h; cases h
          | some Cv =>
              rw [hA, hB, hC] at h
              simp only [Option.some.injEq] at h
              exact ⟨A, B, Cv, rfl, rfl, rfl, h.symm⟩

end ExecChar

/-! ## Frame lemmas of `Rep` -/

section RepFrame

variable {c : ECtx} {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {sc : List Nat}

theorem Rep.update {st st' : BState} {m m' : HWgMatrixState p.waves}
    (hR : Rep c p E sz hbm0 ptrs u32s sc st m) (hs : Same m m') (hit : st'.it = st.it)
    (hfr : ∀ f g T, c.geos[f]? = some g → st'.fr f = some T → AccRep p.waves g (c.accBase f) T m'.vregs)
    (hsh : ∀ s k T, c.stg[s]? = some k → st'.sh s = some T →
      ShRep p.waves k (c.smOff p.waves s) T m'.lds)
    (hout : st'.out = st.out) (hh : m'.hbm = m.hbm) : Rep c p E sz hbm0 ptrs u32s sc st' m' where
  hwgX := hs.wgX.trans hR.hwgX
  hwgY := hs.wgY.trans hR.hwgY
  hptrs := hs.ptrs.trans hR.hptrs
  hu32s := hs.u32s.trans hR.hu32s
  iters := fun x hx => by rw [hs.iters, hit]; exact hR.iters x hx
  frags := hfr
  shs := hsh
  outOk := fun b n h => by rw [hout] at h; exact hR.outOk b n h
  out := fun b n w h => by rw [hout] at h; rw [hh]; exact hR.out b n w h
  frame := fun a ha => by rw [hh]; exact hR.frame a (by rw [← hout]; exact ha)

theorem fragOff_lt (hb : Nat) (l : Fin 32) {d : Nat} (hd : d < 4) : matSmemFragOff hb l + 4 * d < 512 := by
  have hlt16 : l.val % 16 < 16 := Nat.mod_lt l.val (by omega)
  have hx : (hb % 2) ^^^ ((l.val % 16) % 2) < 2 := by
    rcases Nat.mod_two_eq_zero_or_one hb with h1 | h1 <;>
      rcases Nat.mod_two_eq_zero_or_one (l.val % 16) with h2 | h2 <;> simp [h1, h2]
  simp only [matSmemFragOff]
  omega

theorem shAddr_lt {NW k t w hb d : Nat} (l : Fin 32) (ht : t < k) (hw : w < NW) (hd : d < 4) :
    512 * NW * t + 512 * w + matSmemFragOff hb l + 4 * d < 512 * NW * k := by
  have h1 := fragOff_lt hb l hd
  have h2 : 512 * NW * (t + 1) ≤ 512 * NW * k := Nat.mul_le_mul_left _ ht
  have h3 : 512 * NW * (t + 1) = 512 * NW * t + 512 * NW := by ring
  have h4 : 512 * w + 512 ≤ 512 * NW := by omega
  omega

theorem ShRep.congr {NW k off : Nat} {T : Tile} {lds lds' : Nat → BitVec 32} (h : ShRep NW k off T lds)
    (hl : ∀ a, off ≤ a → a < off + 512 * NW * k → lds' a = lds a) : ShRep NW k off T lds' := by
  intro t w hb l d ht hw hhb hd
  have := shAddr_lt (hb := hb) l ht hw hd
  rw [hl _ (by omega) (by omega)]
  exact h t w hb l d ht hw hhb hd

theorem CtxOk.shs_keep (hc : CtxOk c p) {st st' : BState} {lds lds' : Nat → BitVec 32} {s₀ k₀ : Nat}
    (hk₀ : c.stg[s₀]? = some k₀)
    (h : ∀ s k T, c.stg[s]? = some k → st.sh s = some T → ShRep p.waves k (c.smOff p.waves s) T lds)
    (hst : ∀ s, s ≠ s₀ → st'.sh s = st.sh s)
    (hl : ∀ a, (a < c.smOff p.waves s₀ ∨ c.smOff p.waves s₀ + 512 * p.waves * k₀ ≤ a) → lds' a = lds a)
    (hnew : ∀ T, st'.sh s₀ = some T → ShRep p.waves k₀ (c.smOff p.waves s₀) T lds') :
    ∀ s k T, c.stg[s]? = some k → st'.sh s = some T → ShRep p.waves k (c.smOff p.waves s) T lds' := by
  intro s k T hk hT
  by_cases hs : s = s₀
  · subst hs; rw [hk₀] at hk; cases hk; exact hnew T hT
  · rw [hst s hs] at hT
    refine ShRep.congr (h s k T hk hT) fun a h1 h2 => hl a ?_
    rcases Nat.lt_or_gt_of_ne hs with h3 | h3
    · have := c.sm_disj (NW := p.waves) hk h3; omega
    · have := c.sm_disj (NW := p.waves) hk₀ h3; omega

end RepFrame

/-! ## Inversion of the leaf elaborations -/

section Inv

variable {c : ECtx} {p : Prog}

theorem getD_of_getElem? {α : Type} [Inhabited α] {l : List α} {i : Nat} {a : α} (h : l[i]? = some a) :
    l.getD i default = a := by
  simp [List.getD_eq_getElem?_getD, h]

theorem elabLoad_inv {sc : List Nat} {v s : Nat} {r col : AExpr} {h : HStmt}
    (he : c.elabLoad p sc v r col s = some h) :
    ∃ V B S km j it k16 byY, p.viewBuf v = some (V, B) ∧ p.shared[s]? = some S ∧ c.stg[s]? = some km ∧
      linIdx? c.lins V.rs = some j ∧ iterForm col.its = some (it, k16) ∧ rowSel p.waves r = some byY ∧
      (B.dt = .bf16 ∧ S.dt = .bf16 ∧ V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧ V.cs = Lin.const 1 ∧
          Lin.leB V.cols V.rs = true ∧ linEven V.rs = true ∧ j < 16 ∧ col.cx = 0 ∧ col.cy = 0 ∧
          col.c % 16 = 0 ∧ k16 % 16 = 0 ∧ (k16 = 0 ∨ it ∈ sc)) ∧
      h = seqN (fun t => .seq (.loadMatrixTile gReg V.buf j it (k16 / 16) (col.c / 16 + t) byY
          256 16 .b128 (layAB p.waves)) (.stageToSmem s gReg t .b128)) km := by
  unfold ECtx.elabLoad at he
  rcases hv : p.viewBuf v with _ | ⟨V, B⟩
  · simp [hv] at he
  have hgd : p.views.getD v default = V := getD_of_getElem? (viewBuf_spec hv).1
  rw [hv, hgd] at he
  rcases hS : p.shared[s]? with _ | S
  · simp [hS] at he
  rcases hkm : c.stg[s]? with _ | km
  · simp [hS, hkm] at he
  rcases hj : linIdx? c.lins V.rs with _ | j
  · simp [hS, hkm, hj] at he
  rcases hit : iterForm col.its with _ | ⟨it, k16⟩
  · simp [hS, hkm, hj, hit] at he
  rcases hrow : rowSel p.waves r with _ | byY
  · simp [hS, hkm, hj, hit, hrow] at he
  simp only [hS, hkm, hj, hit, hrow] at he
  split at he
  · rename_i hcond
    simp only [Option.some.injEq] at he
    exact ⟨V, B, S, km, j, it, k16, byY, rfl, rfl, rfl, hj, rfl, rfl, hcond, he.symm⟩
  · cases he

theorem elabStore_inv {f v : Nat} {r col : AExpr} {h : HStmt}
    (he : c.elabStore p f v r col = some h) :
    ∃ V B g j, p.viewBuf v = some (V, B) ∧ c.geos[f]? = some g ∧ linIdx? c.lins V.rs = some j ∧
      (B.dt = .f32 ∧ B.role = .output ∧ V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧
          V.cs = Lin.const 1 ∧ Lin.leB V.cols V.rs = true ∧ j < 16 ∧ g.ra = g.wc ∧ g.cb = g.wr ∧
          r = { cy := 16 * p.waves } ∧ col = { cx := 16 * p.waves }) ∧
      h = seqN (fun k => .storeMatrixTile (c.accReg f k) V.buf j 32 32 .b32
          (layC p.waves g (k / g.cb) (k % g.cb))) g.n := by
  unfold ECtx.elabStore at he
  rcases hv : p.viewBuf v with _ | ⟨V, B⟩
  · simp [hv] at he
  have hgd : p.views.getD v default = V := getD_of_getElem? (viewBuf_spec hv).1
  rw [hv, hgd] at he
  rcases hg : c.geos[f]? with _ | g
  · simp [hg] at he
  rcases hj : linIdx? c.lins V.rs with _ | j
  · simp [hg, hj] at he
  simp only [hg, hj] at he
  split at he
  · rename_i hcond
    simp only [Option.some.injEq] at he
    exact ⟨V, B, g, j, rfl, rfl, hj, hcond, he.symm⟩
  · cases he

theorem elabGemm_inv {a b cc : Nat} {h : HStmt} (he : c.elabGemm a b cc = some h) :
    ∃ ma mb g, c.stg[a]? = some ma ∧ c.stg[b]? = some mb ∧ c.geos[cc]? = some g ∧
      (ma = mb ∧ g.ra = g.wc ∧ g.cb = g.wr) ∧ h = seqN (c.gemmStep a b cc g) ma := by
  unfold ECtx.elabGemm at he
  rcases ha : c.stg[a]? with _ | ma
  · simp [ha] at he
  rcases hb : c.stg[b]? with _ | mb
  · simp [ha, hb] at he
  rcases hg : c.geos[cc]? with _ | g
  · simp [ha, hb, hg] at he
  simp only [ha, hb, hg] at he
  split at he
  · rename_i hcond
    simp only [Option.some.injEq] at he
    exact ⟨ma, mb, g, rfl, rfl, rfl, hcond, he.symm⟩
  · cases he

end Inv

/-! ## Leaf simulations: fill, epilogue -/

section Sims

variable [HwFp] {c : ECtx} {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {sc : List Nat}

theorem sim_fill (hc : CtxOk c p) (hk : HKernel) {f : Nat} {g : AccGeo} (hg : c.geos[f]? = some g)
    {st st' : BState} (hex : exec hwModel p E (.fill (.fr f) 0) st = some st')
    {m : HWgMatrixState p.waves} (hR : Rep c p E sz hbm0 ptrs u32s sc st m) :
    ∃ m', wgEval hk p.waves (seqN (fun k => .tileZero (c.accReg f k)) g.n) m = some m' ∧
      Rep c p E sz hbm0 ptrs u32s sc st' m' := by
  obtain ⟨F, hF, -⟩ := hc.geo hg
  have hst := exec_fill_fr hF hex
  subst hst
  obtain ⟨m', h1, hs, hh, hl, hv⟩ := zero_loop hk p.waves (c.accBase f) g.n (hc.acc_lt28 hg) m
  refine ⟨m', h1, hR.update hs rfl ?_ ?_ rfl hh⟩
  · refine hc.frags_keep_other hg hR.frags (fun f' hf' => by simp [upd, hf'])
      (fun w l x h1 h2 => by rw [hv, if_neg (by omega)]) ?_
    intro T hT
    simp only [upd, if_true, Option.some.injEq] at hT
    subst hT
    intro w l sr sc ele hsr hsc he
    have hi := idx_lt hsr hsc
    have hn : g.n = g.ra * g.cb := rfl
    have := hc.acc_lt28 hg
    rw [tileRegBase_acc _ (by omega), hv, if_pos (by omega)]; rfl
  · rw [hl]; exact hR.shs

theorem sim_epi (hc : CtxOk c p) (hI : IRLaunch p c.lins E.L sz hbm0 ptrs u32s) (hk : HKernel)
    {f : Nat} {g : AccGeo} (hg : c.geos[f]? = some g) {e : EpilogueAst}
    {st st' : BState} (hex : exec hwModel p E (.epi f e) st = some st')
    {m : HWgMatrixState p.waves} (hR : Rep c p E sz hbm0 ptrs u32s sc st m) :
    ∃ m', wgEval hk p.waves (seqN (fun k => epiStmt (c.accReg f k) c.lins.length e) g.n) m = some m' ∧
      Rep c p E sz hbm0 ptrs u32s sc st' m' := by
  obtain ⟨T, hT, rfl⟩ := exec_epi hex
  have hU : (fun q => m.u32s (c.lins.length + q)) = E.L.scalars := by
    funext q; rw [hR.hu32s]; exact hI.scalars q
  have h28 := hc.acc_lt28 hg
  have ha0 := hc.a0_le f
  have ha1 : 1 ≤ c.a0 := by simp [ECtx.a0]; omega
  let base := c.accBase f
  obtain ⟨m', h1, hs, hh, hl, hreg, hout⟩ := wgEval_seqN (hk := hk)
    (fun k => epiStmt (c.accReg f k) c.lins.length e)
    (fun k m'' => Same m m'' ∧ m''.hbm = m.hbm ∧ m''.lds = m.lds ∧
      (∀ κ w l ele, κ < g.n → ele < 8 → m''.vregs w l (16 + 8 * (base + κ) + ele) =
        if κ < k then e.eval E.L.scalars (m.vregs w l (16 + 8 * (base + κ) + ele))
        else m.vregs w l (16 + 8 * (base + κ) + ele)) ∧
      (∀ w l x, 16 + 8 * c.a0 ≤ x → (x < 16 + 8 * base ∨ 16 + 8 * (base + g.n) ≤ x) →
        m''.vregs w l x = m.vregs w l x)) g.n
    (fun k m'' hkn ⟨hs, hh, hl, hreg, hout⟩ => by
      obtain ⟨m3, h3, hs3, hh3, hl3, hv3, hk3⟩ :=
        epiStmt_spec hk p.waves (base + k) c.lins.length (by omega) (by omega) e m''
      refine ⟨m3, h3, hs.trans hs3, hh3.trans hh, hl3.trans hl, fun κ w l ele hκ he => ?_,
        fun w l x h1 h2 => ?_⟩
      · by_cases hκk : κ = k
        · subst hκk
          rw [hv3 w l ele he, hs.u32s, hU, hreg κ w l ele hκ he, if_neg (by omega), if_pos (by omega)]
        · rw [hk3 w l _ (by omega) (by omega), hreg κ w l ele hκ he]
          by_cases hlt : κ < k
          · rw [if_pos hlt, if_pos (by omega)]
          · rw [if_neg hlt, if_neg (by omega)]
      · rw [hk3 w l x (by omega) (by omega), hout w l x h1 h2]) m
    ⟨Same.refl m, rfl, rfl, fun κ w l ele _ _ => by simp, fun _ _ _ _ _ => rfl⟩
  refine ⟨m', h1, hR.update hs rfl ?_ ?_ rfl hh⟩
  · refine hc.frags_keep_other hg hR.frags (fun f' hf' => by simp [upd, hf']) hout ?_
    intro T' hT'
    simp only [upd, if_true, Option.some.injEq] at hT'
    subst hT'
    intro w l sr sc ele hsr hsc he
    have hi := idx_lt hsr hsc
    have hn : g.n = g.ra * g.cb := rfl
    have hA := hR.frags f g T hg hT w l sr sc ele hsr hsc he
    rw [tileRegBase_acc _ (by omega)] at hA ⊢
    rw [show c.accBase f + sr * g.cb + sc = base + (sr * g.cb + sc) by simp [base]; omega,
      hreg _ w l ele (by omega) he, if_pos (by omega)]
    rw [show c.accBase f + sr * g.cb + sc = base + (sr * g.cb + sc) by simp [base]; omega] at hA
    rw [hA]
  · rw [hl]; exact hR.shs

end Sims

end OpLean.TileLang
