/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabVecSim

/-!
# Vector-row elaboration: statements (`OpLean.Tile.ElabVecStmt`)

The leaf statements preserve `RepV`: `sim_vLoad` (the row-tile load of row `by`, also a broadcast
row of a zero-stride view), `sim_vStore` (the row-tile store writes exactly the logged row),
`sim_vFill`, `sim_vMap`, `sim_vReduce` (the butterfly over the whole row, lane-faithful, for the
word reductions and the `f32` maximum), and the structural simulation `vStmt_sim` of every
elaborated statement against `exec hwModel` (barriers between the parts of a `seq`).

`RowLaunch` is the launch fact of zero-stride (broadcast) views that `IRLaunch` does not state:
the broadcast row lies inside its buffer and inside the 32-bit byte-offset range.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- Launch facts of row views beyond `IRLaunch`: the columns of every view lie inside its buffer
and inside the 32-bit byte-offset range (needed for zero-row-stride views). -/
def RowLaunch (p : Prog) (L : Launch) (sz : Nat → Nat) : Prop :=
  ∀ V ∈ p.views, V.cols.eval L.P ≤ sz V.buf ∧ 4 * V.cols.eval L.P < 2 ^ 32

/-! ## Facts -/

theorem linConst?_spec {a : Lin} {R : Nat} (h : linConst? a = some R) (P : Nat → Nat) :
    a.eval P = R := by
  match a, h with
  | [], h => simp only [linConst?, Option.some.injEq] at h; subst h; rfl
  | [c], h =>
      simp only [linConst?, Option.some.injEq] at h; subst h
      simpa [Lin.const] using eval_const P c
  | _ :: _ :: _, h => simp [linConst?] at h

theorem vViewRS_spec {p : Prog} {V : GView} {R : Nat} (h : vViewRS p V = some R) :
    V.off = [] ∧ V.bxs = [] ∧ V.bys = [] ∧ V.cs = Lin.const 1 ∧ (∀ P, V.rs.eval P = R) ∧
      (R = 0 ∨ vC p ≤ R) := by
  unfold vViewRS at h
  split at h
  · rename_i hc
    cases hl : linConst? V.rs with
    | none => rw [hl] at h; cases h
    | some R' =>
        rw [hl] at h
        simp only at h
        split at h
        · rename_i hR
          cases h
          exact ⟨hc.1, hc.2.1, hc.2.2.1, hc.2.2.2, fun P => linConst?_spec hl P, hR⟩
        · cases h
  · cases h

theorem vOrigin_spec {r c : AExpr} (h : vOrigin r c = true) : r = { cy := 1 } ∧ c = {} := by
  simpa [vOrigin] using h

theorem eval_cy1 (bx by_ : Nat) (I : Nat → Nat) : AExpr.eval { cy := 1 } bx by_ I = by_ := by
  simp [AExpr.eval, wsum]

/-- The 32-bit byte offset of a row tile does not wrap. -/
theorem rowAddr_of_lt (ptr : BitVec 64) (Y R cta e t : Nat) (h : 4 * (Y * R + e * cta + t) < 2 ^ 32) :
    rowAddr ptr Y R cta e t = ptr + BitVec.ofNat 64 (4 * (Y * R + (e * cta + t))) := by
  unfold rowAddr
  congr 1
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt h, Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  ring_nf

/-- Decomposition of a column of a `k · 32 NW` row into element, wave and lane. -/
theorem col_decomp {NW : Nat} (j : Nat) (hj : j < 32 * NW * (j / (32 * NW) + 1)) :
    j = j / (32 * NW) * (32 * NW) + (32 * (j % (32 * NW) / 32) + j % (32 * NW) % 32) := by
  have h1 := Nat.div_add_mod j (32 * NW)
  have h2 := Nat.div_add_mod (j % (32 * NW)) 32
  rw [Nat.mul_comm (j / (32 * NW))]
  omega

section Sim

variable [HwFp] {p : Prog} {E : Env} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}

theorem RepV.regsOk {st : BState} {t : TState p.waves} (h : RepV p E sz hbm0 ptrs u32s st t) :
    RegsOkV p E p.«body».rScalars st t.regs :=
  ⟨h.frags, h.zero, h.negInf, h.one, h.scal⟩

/-- `RepV` from its parts (HBM unchanged). -/
theorem RepV.of {st st' : BState} {t t' : TState p.waves} (h : RepV p E sz hbm0 ptrs u32s st t)
    (hout : st'.out = st.out) (hhbm : t'.hbm = t.hbm) (hY : t'.wgY = t.wgY) (hp : t'.ptrs = t.ptrs)
    (hu : t'.u32s = t.u32s) (hRg : RegsOkV p E p.«body».rScalars st' t'.regs) :
    RepV p E sz hbm0 ptrs u32s st' t' where
  hwgY := hY.trans h.hwgY
  hptrs := hp.trans h.hptrs
  hu32s := hu.trans h.hu32s
  frags := hRg.frags
  outOk := fun b n hn => h.outOk b n (by rw [← hout]; exact hn)
  out := fun b n w hw => by rw [hhbm]; exact h.out b n w (by rw [← hout]; exact hw)
  frame := fun a ha => by rw [hhbm]; exact h.frame a (by rw [← hout]; exact ha)
  zero := hRg.zero
  negInf := hRg.negInf
  one := hRg.one
  scal := hRg.scal

theorem rowLoadRegs_eq_setBlock {NW : Nat} (hbm : BitVec 64 → BitVec 32) (ptr : BitVec 64)
    (Y R d n : Nat) (regs : Fin NW → Fin 32 → Nat → BitVec 32) :
    rowLoadRegs hbm ptr Y R d regs 0 n =
      setBlock regs d (fun e w l => hbm (rowAddr ptr Y R (NW * 32) e (w.val * 32 + l.val))) n := by
  funext w l i
  by_cases hi : ∃ e, e < n ∧ i = sReg (d + e)
  · obtain ⟨e, he, rfl⟩ := hi
    have := rowLoadRegs_at hbm ptr Y R d n 0 regs e he w l
    rw [Nat.zero_add] at this
    rw [this, setBlock_at _ _ _ _ _ he]
  · push_neg at hi
    rw [rowLoadRegs_other hbm ptr Y R d n 0 regs i (fun e he => by rw [Nat.zero_add]; exact hi e he),
      setBlock_other _ _ _ _ _ hi]

theorem sim_vLoad (hI : IRLaunch p (collectLins p) E.L sz hbm0 ptrs u32s) (hRL : RowLaunch p E.L sz)
    (hk : HKernel) (hO : VOk p) {v f : Nat} {r c : AExpr} {h : HStmt} (he : vLoad p v r c f = some h)
    {st st' : BState} (hex : exec hwModel p E (.copy (.view v r c) (.fr f) false) st = some st')
    {t : TState p.waves} (hR : RepV p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepV p E sz hbm0 ptrs u32s st' t' := by
  unfold vLoad at he
  cases hv : p.viewBuf v with
  | none => rw [hv] at he; cases he
  | some VB =>
    obtain ⟨V, B⟩ := VB
    rw [hv] at he
    simp only at he
    cases hRS : vViewRS p V with
    | none => rw [hRS] at he; cases he
    | some R =>
      rw [hRS] at he
      simp only at he
      by_cases hcond : B.dt = .f32 ∧ vOrigin r c = true ∧ isVRowFrag p f = true
      · rw [if_pos hcond] at he
        cases he
        obtain ⟨hBdt, hro, hrf⟩ := hcond
        obtain ⟨F, hF, hFr, hFc, hFdt⟩ := isVRowFrag_spec hrf
        obtain ⟨rfl, rfl⟩ := vOrigin_spec hro
        obtain ⟨hrole, hrb, hcb, rfl⟩ := exec_loadFr hv hF hex
        obtain ⟨hV, hB⟩ := viewBuf_spec hv
        obtain ⟨hoff, hbxs, hbys, hcs, hrs, hR0⟩ := vViewRS_spec hRS
        rw [eval_cy1, hFr] at hrb
        rw [eval_zero, hFc] at hcb
        refine ⟨_, run_loadRows hk hO.nw (fR p f) V.buf R (vK p) t, ?_⟩
        refine hR.of rfl rfl rfl rfl rfl ?_
        show RegsOkV p E _ _ (rowLoadRegs t.hbm (t.ptrs V.buf) t.wgY R (fR p f) t.regs 0 (vK p))
        rw [rowLoadRegs_eq_setBlock]
        refine hR.regsOk.upd (isVRowFrag_lane hrf) _ rfl _ fun e w l he => ?_
        -- the loaded word
        have hViews := hI.views V (List.mem_of_getElem? hV)
        rw [hrs] at hViews
        have hRLv := hRL V (List.mem_of_getElem? hV)
        have hw := w.isLt
        have hl := l.isLt
        have hcta := hO.cols
        have hj : e * (32 * p.waves) + (32 * w.val + l.val) < vC p := by
          rw [hcta]
          calc e * (32 * p.waves) + (32 * w.val + l.val) < e * (32 * p.waves) + 32 * p.waves := by omega
            _ = (e + 1) * (32 * p.waves) := by ring
            _ ≤ vK p * (32 * p.waves) := Nat.mul_le_mul_right _ he
        have hbnd : E.by_ * R + (e * (32 * p.waves) + (32 * w.val + l.val)) < sz V.buf ∧
            4 * (E.by_ * R + (e * (32 * p.waves) + (32 * w.val + l.val))) < 2 ^ 32 := by
          rcases hR0 with h0 | hCR
          · subst h0; simp only [Nat.mul_zero, Nat.zero_add]; constructor <;> omega
          · have : (E.by_ + 1) * R ≤ V.rows.eval E.L.P * R := Nat.mul_le_mul_right _ hrb
            rw [Nat.add_mul, Nat.one_mul] at this
            constructor <;> omega
        have hin : V.Inb E.L.P (E.by_ + 0) (0 + (e * (32 * p.waves) + (32 * w.val + l.val))) :=
          ⟨by omega, by omega⟩
        rw [hFr, hFc, repl_row _ _ _ (by rw [hcta]; have := hO.kpos; nlinarith)]
        simp only [eval_cy1, eval_zero, hBdt, hFdt, cvt_f32, if_pos hin]
        rw [elem_simple _ _ _ _ _ hoff hbxs hbys hcs, hrs, hR.hptrs, hR.hwgY,
          show w.val * 32 + l.val = 32 * w.val + l.val by ring,
          show p.waves * 32 = 32 * p.waves from Nat.mul_comm _ _,
          rowAddr_of_lt _ _ _ _ _ _ (by rw [Nat.add_assoc]; exact hbnd.2)]
        simp only [Nat.add_zero, Nat.zero_add]
        rw [hR.frame _ (fun b' n' hn' => in_ne_out hI hB hrole
            (by rw [hBdt, bytes_f32]; omega) (hR.outOk b' n' hn')),
          hI.inF32 V.buf B _ hB hrole hBdt hbnd.1]
      · rw [if_neg hcond] at he; cases he

theorem sim_vStore (hI : IRLaunch p (collectLins p) E.L sz hbm0 ptrs u32s) (hk : HKernel)
    (hO : VOk p) {f v : Nat} {r c : AExpr} {h : HStmt} (he : vStore p f v r c = some h)
    {st st' : BState} (hex : exec hwModel p E (.copy (.fr f) (.view v r c) false) st = some st')
    {t : TState p.waves} (hR : RepV p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepV p E sz hbm0 ptrs u32s st' t' := by
  unfold vStore at he
  cases hv : p.viewBuf v with
  | none => rw [hv] at he; cases he
  | some VB =>
    obtain ⟨V, B⟩ := VB
    rw [hv] at he
    simp only at he
    cases hRS : vViewRS p V with
    | none => rw [hRS] at he; cases he
    | some R =>
      rw [hRS] at he
      simp only at he
      by_cases hcond : B.dt = .f32 ∧ vC p ≤ R ∧ vOrigin r c = true ∧ isVRowFrag p f = true
      · rw [if_pos hcond] at he
        cases he
        obtain ⟨hBdt, hCR, hro, hrf⟩ := hcond
        obtain ⟨F, hF, hFr, hFc, hFdt⟩ := isVRowFrag_spec hrf
        obtain ⟨rfl, rfl⟩ := vOrigin_spec hro
        obtain ⟨T, hT, hrole, hrb, hcb, rfl⟩ := exec_store hv hF hex
        obtain ⟨hV, hB⟩ := viewBuf_spec hv
        obtain ⟨hoff, hbxs, hbys, hcs, hrs, -⟩ := vViewRS_spec hRS
        rw [eval_cy1, hFr] at hrb
        rw [eval_zero, hFc] at hcb
        refine ⟨_, run_storeRows hk hO.nw (fR p f) V.buf R (vK p) t, ?_⟩
        have hViews := hI.views V (List.mem_of_getElem? hV)
        rw [hrs] at hViews
        have hcta := hO.cols
        have hkpos := hO.kpos
        have hOut : ∃ B', p.bufs[V.buf]? = some B' ∧ B'.role = .output ∧ B'.dt = .f32 :=
          ⟨B, hB, hrole, hBdt⟩
        have hszb : E.by_ * R + R ≤ sz V.buf ∧ 4 * (E.by_ * R + R) < 2 ^ 32 := by
          have : (E.by_ + 1) * R ≤ V.rows.eval E.L.P * R := Nat.mul_le_mul_right _ hrb
          rw [Nat.add_mul, Nat.one_mul] at this
          constructor <;> omega
        have helem : ∀ i j, V.elem E.L.P E.bx E.by_ i j = i * R + j := fun i j => by
          rw [elem_simple _ _ _ _ _ hoff hbxs hbys hcs, hrs]
        -- element / lane decomposition of a column
        have hlane : ∀ (e : Nat) (w : Fin p.waves) (l : Fin 32), e < vK p →
            e * (32 * p.waves) + (32 * w.val + l.val) < vC p := by
          intro e w l he
          have hw := w.isLt; have hl := l.isLt
          rw [hcta]
          calc e * (32 * p.waves) + (32 * w.val + l.val) < e * (32 * p.waves) + 32 * p.waves := by omega
            _ = (e + 1) * (32 * p.waves) := by ring
            _ ≤ vK p * (32 * p.waves) := Nat.mul_le_mul_right _ he
        have hdec : ∀ j, j < vC p → ∃ (e : Nat) (w : Fin p.waves) (l : Fin 32), e < vK p ∧
            j = e * (32 * p.waves) + (32 * w.val + l.val) := by
          intro j hj
          have hcpos : 0 < 32 * p.waves := by have := hO.nw; omega
          refine ⟨j / (32 * p.waves), ⟨j % (32 * p.waves) / 32, by
            have := Nat.mod_lt j hcpos; omega⟩, ⟨j % (32 * p.waves) % 32, Nat.mod_lt _ (by omega)⟩,
            by rw [hcta] at hj; exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hj), ?_⟩
          have h1 := Nat.div_add_mod j (32 * p.waves)
          have h2 := Nat.div_add_mod (j % (32 * p.waves)) 32
          simp only
          rw [Nat.mul_comm (j / (32 * p.waves))]
          omega
        have hdecU : ∀ (e e' : Nat) (w w' : Fin p.waves) (l l' : Fin 32), e < vK p → e' < vK p →
            e * (32 * p.waves) + (32 * w.val + l.val) = e' * (32 * p.waves) + (32 * w'.val + l'.val) →
            e = e' ∧ w = w' ∧ l = l' := by
          intro e e' w w' l l' he he' heq
          have hw := w.isLt; have hl := l.isLt; have hw' := w'.isLt; have hl' := l'.isLt
          have hcpos : 0 < 32 * p.waves := by omega
          have hq : (e * (32 * p.waves) + (32 * w.val + l.val)) / (32 * p.waves) = e := by
            rw [Nat.add_comm, Nat.add_mul_div_right _ _ hcpos, Nat.div_eq_of_lt (by omega), Nat.zero_add]
          have hq' : (e' * (32 * p.waves) + (32 * w'.val + l'.val)) / (32 * p.waves) = e' := by
            rw [Nat.add_comm, Nat.add_mul_div_right _ _ hcpos, Nat.div_eq_of_lt (by omega), Nat.zero_add]
          have hee : e = e' := by rw [← hq, ← hq', heq]
          subst hee
          exact ⟨rfl, Fin.ext (by omega), Fin.ext (by omega)⟩
        -- the lane addresses
        have hA : ∀ (e : Nat) (w : Fin p.waves) (l : Fin 32), e < vK p →
            rowAddr (t.ptrs V.buf) t.wgY R (p.waves * 32) e (w.val * 32 + l.val) =
              addr4 ptrs V.buf (E.by_ * R + (e * (32 * p.waves) + (32 * w.val + l.val))) := by
          intro e w l he
          have := hlane e w l he
          rw [hR.hptrs, hR.hwgY, rowAddr_of_lt _ _ _ _ _ _ (by
            rw [show p.waves * 32 = 32 * p.waves by ring, show w.val * 32 + l.val = 32 * w.val + l.val by ring]
            omega)]
          simp only [addr4]
          congr 3
          ring
        have hnOut : ∀ j, j < vC p → (∃ B', p.bufs[V.buf]? = some B' ∧ B'.role = .output ∧ B'.dt = .f32) ∧
            E.by_ * R + j < sz V.buf := fun j hj => ⟨hOut, by omega⟩
        have hAinj : ∀ (e e' : Nat) (w w' : Fin p.waves) (l l' : Fin 32), e < vK p → e' < vK p →
            rowAddr (t.ptrs V.buf) t.wgY R (p.waves * 32) e' (w'.val * 32 + l'.val) =
              rowAddr (t.ptrs V.buf) t.wgY R (p.waves * 32) e (w.val * 32 + l.val) →
            e' = e ∧ w' = w ∧ l' = l := by
          intro e e' w w' l l' he he' heq
          rw [hA e w l he, hA e' w' l' he'] at heq
          have := (addr4_inj hI (hnOut _ (hlane e' w' l' he')) (hnOut _ (hlane e w l he)) heq).2
          exact hdecU e' e w' w l' l he' he (by omega)
        have hval : ∀ (e : Nat) (w : Fin p.waves) (l : Fin 32), e < vK p →
            t.regs w l (sReg (fR p f + e)) = T 0 (e * (32 * p.waves) + (32 * w.val + l.val)) :=
          fun e w l he => hR.frags f T (isVRowFrag_lane hrf) hT w l e he
        have hcvt : (fun i j => hwModel.cvt F.dt B.dt (T i j)) = T := by
          funext i j; rw [hFdt, hBdt]; rfl
        rw [hcvt, eval_cy1, eval_zero, hFr, hFc]
        -- the hits of the logged row
        have hit : ∀ j, j < vC p →
            V.hit E.L.P E.bx E.by_ E.by_ 0 1 (vC p) (E.by_ * R + j) = some (0, j) := by
          intro j hj
          have := V.hit_elem E.L.P E.bx E.by_ E.by_ 0 1 (vC p) 0 j (by omega) hj
            ⟨by omega, by omega⟩ (fun i j' hi hj' _ he => by
              rw [helem, helem] at he
              have hi0 : i = 0 := by omega
              subst hi0
              simp only [Nat.add_zero, Nat.zero_add] at he
              exact ⟨rfl, by omega⟩)
          rwa [helem, Nat.add_zero, Nat.zero_add] at this
        have hitInv : ∀ n ij, V.hit E.L.P E.bx E.by_ E.by_ 0 1 (vC p) n = some ij →
            ij.1 = 0 ∧ ij.2 < vC p ∧ n = E.by_ * R + ij.2 := by
          intro n ij hh
          obtain ⟨h1, h2, -, h4⟩ := V.hit_some E.L.P E.bx E.by_ E.by_ 0 1 (vC p) n ij hh
          rw [helem] at h4
          have : ij.1 = 0 := by omega
          rw [this, Nat.add_zero, Nat.zero_add] at h4
          exact ⟨this, h2, h4.symm⟩
        have hlogSome : ∀ j, j < vC p →
            logWrite st.out V E.L.P E.bx E.by_ E.by_ 0 1 (vC p) T V.buf (E.by_ * R + j) ≠ none := by
          intro j hj
          simp only [logWrite, if_pos rfl, hit _ hj]
          simp
        have hlogMono : ∀ b n, st.out b n ≠ none →
            logWrite st.out V E.L.P E.bx E.by_ E.by_ 0 1 (vC p) T b n ≠ none := by
          intro b n hn
          unfold logWrite
          split
          · split
            · simp
            · exact hn
          · exact hn
        -- an address of a written lane is a logged element
        have hnotA : ∀ a, (∀ j, j < vC p → addr4 ptrs V.buf (E.by_ * R + j) ≠ a) →
            ∀ e' (w' : Fin p.waves) (l' : Fin 32), 0 ≤ e' → e' < 0 + vK p →
              rowAddr (t.ptrs V.buf) t.wgY R (p.waves * 32) e' (w'.val * 32 + l'.val) = a → False := by
          intro a ha e' w' l' _ he' hh
          rw [hA e' w' l' (by omega)] at hh
          exact ha _ (hlane e' w' l' (by omega)) hh
        refine
          { hwgY := hR.hwgY, hptrs := hR.hptrs, hu32s := hR.hu32s, frags := hR.frags,
            zero := hR.zero, negInf := hR.negInf, one := hR.one, scal := hR.scal,
            outOk := ?_, out := ?_, frame := ?_ }
        · intro b n hn
          simp only at hn
          unfold logWrite at hn
          split at hn
          · rename_i hb
            subst hb
            cases hh : V.hit E.L.P E.bx E.by_ E.by_ 0 1 (vC p) n with
            | some ij =>
                obtain ⟨-, hj, rfl⟩ := hitInv n ij hh
                exact hnOut _ hj
            | none => rw [hh] at hn; exact hR.outOk _ n hn
          · exact hR.outOk b n hn
        · intro b n w0 hw
          simp only at hw ⊢
          unfold logWrite at hw
          split at hw
          · rename_i hb
            subst hb
            cases hh : V.hit E.L.P E.bx E.by_ E.by_ 0 1 (vC p) n with
            | some ij =>
                rw [hh] at hw
                simp only [Option.some.injEq] at hw
                subst hw
                obtain ⟨hi0, hj, rfl⟩ := hitInv _ ij hh
                obtain ⟨i, j⟩ := ij
                simp only at hi0 hj ⊢
                subst hi0
                obtain ⟨e, w, l, he, rfl⟩ := hdec j hj
                rw [← hA e w l he, rowStoreHbm_hit _ _ _ _ _ (vK p) 0 _ e w l (Nat.zero_le _)
                  (by omega) (fun e' w' l' _ he' hh => hAinj e e' w w' l l' he (by omega) hh)]
                exact hval e w l he
            | none =>
                rw [hh] at hw
                simp only at hw
                have hnOk := hR.outOk _ n (by rw [hw]; simp)
                rw [rowStoreHbm_miss _ _ _ _ _ _ _ _ _ (hnotA _ (fun j hj heq => by
                  have := (addr4_inj hI (hnOut j hj) hnOk heq).2
                  subst this
                  rw [hit j hj] at hh; cases hh))]
                exact hR.out _ n w0 hw
          · rename_i hb
            have hnOk := hR.outOk b n (by rw [hw]; simp)
            rw [rowStoreHbm_miss _ _ _ _ _ _ _ _ _ (hnotA _ (fun j hj heq =>
              hb (addr4_inj hI (hnOut j hj) hnOk heq).1.symm))]
            exact hR.out b n w0 hw
        · intro a ha
          simp only at ha ⊢
          rw [rowStoreHbm_miss _ _ _ _ _ _ _ _ _ (hnotA _ (fun j hj => ha _ _ (hlogSome j hj)))]
          exact hR.frame a (fun b n hn => ha b n (hlogMono b n hn))
      · rw [if_neg hcond] at he; cases he

theorem evalHMapWord_mov (x y z : BitVec 32) : evalHMapWord .mov x y z = x := rfl

theorem sim_vFill (hk : HKernel) (hO : VOk p) {f : Nat} {w0 : Word} {h : HStmt}
    (he : vFill p f w0 = some h) {st st' : BState}
    (hex : exec hwModel p E (.fill (.fr f) w0) st = some st')
    {t : TState p.waves} (hR : RepV p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepV p E sz hbm0 ptrs u32s st' t' := by
  unfold vFill at he
  by_cases hf : isVLaneFrag p f = true
  · rw [if_pos hf] at he
    obtain ⟨F, hF, -⟩ := isVLaneFrag_spec hf
    have hst := exec_fill_fr (M := hwModel) hF hex
    subst hst
    have hfl := isVLaneFrag_lt hf
    have hsrcC : ∀ (c : Nat), vzR p ≤ c → ∀ r ∈ [(c, false)], ∀ e, e < vK p → ∀ e', e' < e →
        oreg r e ≠ fR p f + e' := by
      intro c hc r hr e he e' he'
      simp only [List.mem_singleton] at hr; subst hr
      have := fR_lt hfl (show e' < vK p by omega)
      simp only [oreg, Bool.false_eq_true, if_false]; omega
    by_cases h0 : w0 = 0#32
    · rw [if_pos h0] at he; cases he
      refine ⟨_, run_vMapN hk hO.nw _ _ _ _ _ (hsrcC _ le_rfl) t, hR.of rfl rfl rfl rfl rfl
        (hR.regsOk.upd hf _ rfl _ fun e w l he => ?_)⟩
      simp only [List.map_cons, List.map_nil, List.getElem?_cons_zero, List.getElem?_cons_succ,
        List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec, oreg,
        Bool.false_eq_true, if_false, evalHMapWord_mov]
      rw [hR.zero w l, h0]
    · rw [if_neg h0] at he
      by_cases h1 : w0 = 0xFF800000#32
      · rw [if_pos h1] at he; cases he
        refine ⟨_, run_vMapN hk hO.nw _ _ _ _ _ (hsrcC _ (by simp only [vnR]; omega)) t,
          hR.of rfl rfl rfl rfl rfl (hR.regsOk.upd hf _ rfl _ fun e w l he => ?_)⟩
        simp only [List.map_cons, List.map_nil, List.getElem?_cons_zero, List.getElem?_cons_succ,
          List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec, oreg,
          Bool.false_eq_true, if_false, evalHMapWord_mov]
        rw [hR.negInf w l, h1]
      · rw [if_neg h1] at he; cases he
  · rw [if_neg hf] at he; cases he

/-- Shape of the result reference of expression code: a temporary block, the block of a lane
fragment, or a single constant / scalar register. -/
def ResOk (p : Prog) (nS : Nat) (r : Nat × Bool) : Prop :=
  (r.2 = true ∧ vtR p nS ≤ r.1) ∨ (r.2 = true ∧ ∃ f', isVLaneFrag p f' = true ∧ r.1 = fR p f') ∨
    (r.2 = false ∧ vzR p ≤ r.1)

omit [HwFp] in
theorem vOperand_res {nS : Nat} {ops : List Operand} {kk : Nat} {r : Nat × Bool}
    (h : vOperand p nS ops kk = some r) : ResOk p nS r := by
  unfold vOperand at h
  generalize ops.getD kk (.lit 0) = op at h
  cases op with
  | fr f bc =>
      simp only at h
      by_cases hf : isVLaneFrag p f = true
      · rw [if_pos hf] at h; cases h; exact Or.inr (Or.inl ⟨rfl, f, hf, rfl⟩)
      · rw [if_neg hf] at h; cases h
  | scalar q =>
      simp only at h
      by_cases hq : q < nS
      · rw [if_pos hq] at h; cases h; exact Or.inr (Or.inr ⟨rfl, by simp only [vcR]; omega⟩)
      · rw [if_neg hq] at h; cases h
  | lit x =>
      simp only at h
      by_cases hx : x = 0#32
      · rw [if_pos hx] at h; cases h; exact Or.inr (Or.inr ⟨rfl, le_rfl⟩)
      · rw [if_neg hx] at h
        by_cases hx' : x = 0xFF800000#32
        · rw [if_pos hx'] at h; cases h; exact Or.inr (Or.inr ⟨rfl, by simp only [vnR]; omega⟩)
        · rw [if_neg hx'] at h; cases h

omit [HwFp] in
theorem vExpr_res {nS : Nat} {ops : List Operand} :
    ∀ (ex : WordExpr) (nx : Nat) (s : HStmt) (r : Nat × Bool) (n' : Nat),
      vExpr p nS ops nx ex = some (s, r, n') → vtR p nS ≤ nx → (ResOk p nS r ∧ nx ≤ n')
  | .input kk, nx, s, r, n', h, hnx => by
      simp only [vExpr, Option.map_eq_some_iff] at h
      obtain ⟨r', hr', he⟩ := h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      exact ⟨vOperand_res hr', le_rfl⟩
  | .un op a, nx, s, r, n', h, hnx => by
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          have := (vExpr_res a nx sa ra n1 ha hnx).2
          exact ⟨Or.inl ⟨rfl, by simp only; omega⟩, by omega⟩
  | .bin op a b, nx, s, r, n', h, hnx => by
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only at h
          cases hb : vExpr p nS ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h
              simp only [Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, rfl, rfl⟩ := h
              have h1 := (vExpr_res a nx sa ra n1 ha hnx).2
              have h2 := (vExpr_res b n1 sb rb n2 hb (by omega)).2
              exact ⟨Or.inl ⟨rfl, by simp only; omega⟩, by omega⟩
  | .fma a b c, nx, s, r, n', h, hnx => by
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only at h
          cases hb : vExpr p nS ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h
              simp only at h
              cases hc : vExpr p nS ops n2 c with
              | none => rw [hc] at h; cases h
              | some z =>
                  obtain ⟨sc, rc, n3⟩ := z
                  rw [hc] at h
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, rfl, rfl⟩ := h
                  have h1 := (vExpr_res a nx sa ra n1 ha hnx).2
                  have h2 := (vExpr_res b n1 sb rb n2 hb (by omega)).2
                  have h3 := (vExpr_res c n2 sc rc n3 hc (by omega)).2
                  exact ⟨Or.inl ⟨rfl, by simp only; omega⟩, by omega⟩
  | .reduce op a, nx, s, r, n', h, hnx => by
      simp only [vExpr] at h
      cases ha : vExpr p nS ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          have := (vExpr_res a nx sa ra n1 ha hnx).2
          refine ⟨Or.inl ⟨rfl, by simp only; omega⟩, ?_⟩
          have : 0 ≤ vM p * vK p := Nat.zero_le _
          nlinarith
  | .cond .., _, _, _, _, h, _ => by simp [vExpr] at h

omit [HwFp] in
theorem resOk_src {nS : Nat} {f : Nat} (hfl : f < p.frags.length) {r : Nat × Bool}
    (hr : ResOk p nS r) : ∀ e, e < vK p → ∀ e', e' < e → oreg r e ≠ fR p f + e' := by
  intro e he e' he'
  have hf' := fR_lt hfl (show e' < vK p by omega)
  rcases hr with ⟨h2, h1⟩ | ⟨h2, f', hf'', h1⟩ | ⟨h2, h1⟩
  · obtain ⟨b, v⟩ := r
    simp only at h2 h1; subst h2
    simp only [oreg, if_true, vtR] at h1 ⊢; omega
  · obtain ⟨b, v⟩ := r
    simp only at h2 h1; subst h2; subst h1
    simp only [oreg, if_true]
    intro heq
    by_cases hff : f' = f
    · subst hff; simp only [fR] at heq; omega
    · exact hff (fR_inj (p := p) (f := f') (f' := f) he (show e' < vK p by omega) heq).1
  · obtain ⟨b, v⟩ := r
    simp only at h2 h1; subst h2
    simp only [oreg, Bool.false_eq_true, if_false]; omega

omit [HwFp] in
theorem exec_reduceRowsV {M : ElemModel} [HwFp] {dst src : Nat} {op : RedOp} {scratch : Option Nat}
    {st st' : BState}
    (h : exec M p E (.reduce dst src op .rows scratch) st = some st') :
    ∃ Fs S, p.frags[src]? = some Fs ∧ st.fr src = some S ∧ st'.out = st.out ∧
      st'.fr = upd st.fr dst (some fun i _ => op.finish
        (bfly op.comb (fun j' => S i j') (Nat.log2 Fs.cols) 0)) := by
  simp only [exec] at h
  cases hFs : p.frags[src]? with
  | none => rw [hFs] at h; cases h
  | some Fs =>
      cases hFd : p.frags[dst]? with
      | none => rw [hFs, hFd] at h; cases h
      | some Fd =>
          cases hS : st.fr src with
          | none => rw [hFs, hFd, hS] at h; cases h
          | some S =>
              rw [hFs, hFd, hS] at h
              cases scratch with
              | none => simp only [Option.some.injEq] at h; subst h; exact ⟨Fs, S, rfl, rfl, rfl, rfl⟩
              | some s => simp only [Option.some.injEq] at h; subst h; exact ⟨Fs, S, rfl, rfl, rfl, rfl⟩

omit [HwFp] in
/-- The tile butterfly of a reduction operator is the IR butterfly of its kind. -/
theorem bfly_eq_butterflyTree_red (op : RedOp) (f : Nat → Word) :
    ∀ n i, bfly op.comb f n i = butterflyTree (redKind op) f n i := by
  cases op with
  | word op =>
      intro n i
      rw [bfly_eq_wordButterfly, wordButterfly_eq_butterflyTree]; rfl
  | fmax =>
      intro n
      induction n with
      | zero => intro i; rfl
      | succ n ih =>
          intro i
          simp only [bfly, butterflyTree, ih]
          simp [RedOp.comb, redKind, butterflyStepVal, HReduceKind.isFloat]

theorem sim_vMap (hk : HKernel) (hO : VOk p) {dst : Nat} {e : WordExpr} {ops : List Operand}
    {h : HStmt} (he : vMapS p p.«body».rScalars dst e ops = some h) {st st' : BState}
    (hex : exec hwModel p E (.map dst e ops) st = some st')
    {t : TState p.waves} (hR : RepV p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepV p E sz hbm0 ptrs u32s st' t' := by
  unfold vMapS at he
  by_cases hc : isVLaneFrag p dst = true ∧ (fragCols p dst = vC p ∨ wNoRed e = true)
  · rw [if_pos hc] at he
    obtain ⟨hlf, hcols⟩ := hc
    cases hrE : vExpr p p.«body».rScalars ops (vtR p p.«body».rScalars) e with
    | none => rw [hrE] at he; cases he
    | some x =>
        obtain ⟨s, r, n⟩ := x
        rw [hrE] at he
        simp only at he
        by_cases hn : n ≤ 40
        · rw [if_pos hn] at he; cases he
          obtain ⟨Fd, hFd, hready, rfl⟩ := exec_map hex
          obtain ⟨t1, e1, hP, hv⟩ := vExpr_sim (E := E) hk hO hready e _ s r n hrE le_rfl t hR.regsOk
          have hR1 : RegsOkV p E p.«body».rScalars st t1.regs :=
            hR.regsOk.frame fun w l i hi => hP.low w l i hi
          have hres := (vExpr_res e _ s r n hrE le_rfl).1
          refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_vMapN hk hO.nw _ _ _ _ _
            (fun r' hr' => by
              simp only [List.mem_singleton] at hr'; subst hr'
              exact resOk_src (isVLaneFrag_lt hlf) hres) t1], ?_⟩
          refine hR.of rfl hP.hbm hP.wgY hP.ptrs hP.u32s (hR1.upd hlf _ rfl _ fun e' w l he' => ?_)
          simp only [List.map_cons, List.map_nil, List.getElem?_cons_zero, List.getElem?_cons_succ,
            List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec,
            evalHMapWord_mov]
          rw [hv w l e' he']
          have hfc : fragCols p dst = Fd.cols := by simp [fragCols, List.getD_eq_getElem?_getD, hFd]
          rcases hcols with hcols | hnr
          · rw [hfc] at hcols
            rw [hcols]
            rfl
          · exact eval_noRed _ _ _ _ e hnr _
        · rw [if_neg hn] at he; cases he
  · rw [if_neg hc] at he; cases he

theorem sim_vReduce (hk : HKernel) (hO : VOk p) {dst src : Nat} {op : RedOp} {scratch : Option Nat}
    {h : HStmt} (he : vReduceS p p.«body».rScalars dst src op = some h) {st st' : BState}
    (hex : exec hwModel p E (.reduce dst src op .rows scratch) st = some st')
    {t : TState p.waves} (hR : RepV p E sz hbm0 ptrs u32s st t) :
    ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepV p E sz hbm0 ptrs u32s st' t' := by
  unfold vReduceS at he
  by_cases hc : isVRowFrag p src = true ∧ isVLaneFrag p dst = true ∧
      vtR p p.«body».rScalars + (vM p + 1) * vK p ≤ 40
  · rw [if_pos hc] at he; cases he
    obtain ⟨hsrc, hdst, -⟩ := hc
    obtain ⟨Fs, S, hFs, hS, hout, hfr⟩ := exec_reduceRowsV hex
    obtain ⟨F, hF, -, hFc, -⟩ := isVRowFrag_spec hsrc
    rw [hF] at hFs; cases hFs
    have hsl := isVLaneFrag_lt (isVRowFrag_lane hsrc)
    obtain ⟨t1, e1, b1, b2, b3, b4, b5, blow, bval⟩ := run_vRed hk hO (crossKind_red op)
      (fR p src, true) (vtR p p.«body».rScalars) (fun j => S 0 j) t
      (fun e he => by
        have := fR_lt hsl he; simp only [oreg, if_true, vtR] at this ⊢; omega)
      (by simp only [voR, vtR]; omega) hR.one
      (fun w l e he => hR.frags src S (isVRowFrag_lane hsrc) hS w l e he)
    have hR1 : RegsOkV p E p.«body».rScalars st t1.regs :=
      hR.regsOk.frame fun w l i hi => blow w l i hi
    refine ⟨_, by rw [run_seq, e1, Option.bind_some, run_vMapN hk hO.nw _ _ _ _ _
      (fun r' hr' => by
        have hres : ResOk p p.«body».rScalars r' := by
          cases op with
          | word wop =>
              simp only [vFinSrcs, List.mem_singleton] at hr'; subst hr'
              exact Or.inl ⟨rfl, by simp only; omega⟩
          | fmax =>
              simp only [vFinSrcs, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hr'
              rcases hr' with rfl | rfl
              · exact Or.inl ⟨rfl, by simp only; omega⟩
              · exact Or.inr (Or.inr ⟨rfl, le_rfl⟩)
        exact resOk_src (nS := p.«body».rScalars) (isVLaneFrag_lt hdst) hres) t1], ?_⟩
    refine hR.of hout b1 b3 b4 b5 (hR1.upd hdst _ hfr _ fun e w l he => ?_)
    have hcol : e * (32 * p.waves) + (32 * w.val + l.val) < 2 ^ Nat.log2 Fs.cols := by
      have hpw := rStg_pow hO.pw2
      rw [hFc, hO.log2C, Nat.pow_add, hpw, hO.km]
      have := w.isLt; have := l.isLt
      have : (e + 1) * (32 * p.waves) ≤ vK p * (32 * p.waves) := Nat.mul_le_mul_right _ he
      rw [Nat.add_mul, Nat.one_mul] at this
      rw [Nat.mul_comm (32 * p.waves) (vK p)]
      omega
    cases op with
    | word wop =>
        simp only [vFinOp, vFinSrcs, List.map_cons, List.map_nil, List.getElem?_cons_zero,
          List.getElem?_cons_succ, List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs,
          TileReg.vec, evalHMapWord_mov, oreg_vec]
        rw [bval w l e he]
        show _ = bfly (RedOp.word wop).comb (fun j' => S 0 j') (Nat.log2 Fs.cols) 0
        rw [← bfly_word_lane_indep wop _ _ _ hcol, bfly_eq_butterflyTree_red, hFc, hO.log2C]
    | fmax =>
        simp only [vFinOp, vFinSrcs, List.map_cons, List.map_nil, List.getElem?_cons_zero,
          List.getElem?_cons_succ, List.getElem?_nil, Option.getD_some, Option.getD_none, TState.tregs,
          TileReg.vec, oreg_vec, oreg, Bool.false_eq_true, if_false, if_true]
        rw [bval w l e he, hR1.zero w l]
        show f32Sub _ 0#32 = RedOp.fmax.finish (bfly RedOp.fmax.comb (fun j' => S 0 j') (Nat.log2 Fs.cols) 0)
        rw [f32Sub_zero_canon, ← finish_lane RedOp.fmax _ _ _ hcol, bfly_eq_butterflyTree_red, hFc, hO.log2C]
        rfl
  · rw [if_neg hc] at he; cases he

theorem vStmt_inv_seq {nS : Nat} {a b : Stmt} {h : HStmt} (he : vStmt p nS (.seq a b) = some h) :
    ∃ x y, vStmt p nS a = some x ∧ vStmt p nS b = some y ∧ h = .seq x (.seq .syncThreads y) := by
  simp only [vStmt, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
  obtain ⟨x, hx, y, hy, rfl⟩ := he
  exact ⟨x, y, hx, hy, rfl⟩

/-- **Simulation of elaborated vector-row statements.** -/
theorem vStmt_sim (hI : IRLaunch p (collectLins p) E.L sz hbm0 ptrs u32s) (hRL : RowLaunch p E.L sz)
    (hk : HKernel) (hO : VOk p) :
    ∀ (s : Stmt) (h : HStmt) (st st' : BState) (t : TState p.waves),
      vStmt p p.«body».rScalars s = some h → exec hwModel p E s st = some st' →
      RepV p E sz hbm0 ptrs u32s st t →
      ∃ t', HStmt.run hk p.waves h t = some t' ∧ RepV p E sz hbm0 ptrs u32s st' t' := by
  intro s
  induction s with
  | «skip» =>
      intro h st st' t he hex hR
      simp only [vStmt, Option.some.injEq] at he; subst he
      simp only [exec, Option.some.injEq] at hex; subst hex
      exact ⟨t, rfl, hR⟩
  | «barrier» =>
      intro h st st' t he hex hR
      simp only [vStmt, Option.some.injEq] at he; subst he
      simp only [exec, Option.some.injEq] at hex; subst hex
      exact ⟨t, rfl, hR⟩
  | «seq» a b iha ihb =>
      intro h st st' t he hex hR
      obtain ⟨x, y, hx, hy, rfl⟩ := vStmt_inv_seq he
      simp only [exec, Option.bind_eq_some_iff] at hex
      obtain ⟨st1, e1, e2⟩ := hex
      obtain ⟨t1, r1, hR1⟩ := iha x st st1 t hx e1 hR
      obtain ⟨t2, r2, hR2⟩ := ihb y st1 st' t1 hy e2 hR1
      exact ⟨t2, by rw [run_seq, r1, Option.bind_some, run_seq]; exact r2, hR2⟩
  | «loop» => intro h st st' t he; simp [vStmt] at he
  | ite => intro h st st' t he; simp [vStmt] at he
  | copy src dst mask =>
      intro h st st' t he hex hR
      cases src <;> cases dst <;> cases mask <;> simp only [vStmt, reduceCtorEq] at he <;>
        try cases he
      · exact sim_vLoad hI hRL hk hO he hex hR
      · exact sim_vStore hI hk hO he hex hR
  | fill dst w =>
      intro h st st' t he hex hR
      cases dst <;> simp only [vStmt, reduceCtorEq] at he <;> try cases he
      exact sim_vFill hk hO he hex hR
  | gemm => intro h st st' t he; simp [vStmt] at he
  | map dst e ops =>
      intro h st st' t he hex hR
      simp only [vStmt] at he
      exact sim_vMap hk hO he hex hR
  | epi => intro h st st' t he; simp [vStmt] at he
  | reduce dst src op dim scratch =>
      intro h st st' t he hex hR
      cases dim <;> simp only [vStmt, reduceCtorEq] at he <;> try cases he
      exact sim_vReduce hk hO he hex hR

end Sim

end OpLean.TileLang
