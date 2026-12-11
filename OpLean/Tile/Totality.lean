/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Typing

/-!
# Tile language: totality of the semantics of well-typed programs (`OpLean.Tile.Totality`)

**D2.** `WellTyped p → LaunchPre p L → GridDefined M p L` (`grid_defined`), for every element
model `M`: every block of the grid runs to a final state (no undeclared buffer, no read of an
uninitialised buffer, no unmasked out-of-bounds global access, no read of an output / write to an
input, no out-of-range gather row), and the write sets of distinct blocks are disjoint, so the
grid composition is defined and independent of the block order. This replaces the "interpreter
does not fail" launch hypothesis by a theorem.

Invariant of a workgroup run (`exec_total`): iterators of the scope within their trip counts
(`EnvOk`), the buffers of the typing context initialised (`Initd`), and every logged global write
inside the block's own tile of its (unique) output view (`OutOwn`). Disjointness of the blocks
(`ownedBy_disjoint`) then follows from `ProgOk` (single view per output buffer, injective view,
ownership/stride cover of the grid axes).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language

/-! ## Invariants -/

/-- Ownership of a logical index along an axis. -/
def OwnAx (o : Own) (bx by_ i : Nat) : Prop :=
  match o with
  | .full => True
  | .tile .x T => T * bx ≤ i ∧ i < T * bx + T
  | .tile .y T => T * by_ ≤ i ∧ i < T * by_ + T

/-- The global element `(b, n)` lies in block `(bx, by)`'s own tile of an output view of `b`. -/
def OwnedBy (p : Prog) (P : Nat → Nat) (bx by_ b n : Nat) : Prop :=
  ∃ (v : Nat) (V : GView) (B : GBuf), p.views[v]? = some V ∧ p.bufs[V.buf]? = some B ∧
    B.role = .output ∧ V.buf = b ∧
    ∃ i j, V.Inb P i j ∧ V.elem P bx by_ i j = n ∧ OwnAx V.ownR bx by_ i ∧ OwnAx V.ownC bx by_ j

/-- The buffers of a context are initialised. -/
def Initd (Γ : Ctx) (st : BState) : Prop :=
  ∀ b ∈ Γ, match b with
    | .sh s => (st.sh s).isSome = true
    | .fr f => (st.fr f).isSome = true

/-- Every logged write of the block is in its own tile. -/
def OutOwn (p : Prog) (E : Env) (st : BState) : Prop :=
  ∀ b n, st.out b n ≠ none → OwnedBy p E.L.P E.bx E.by_ b n

/-- Block ids in the grid, scope iterators within their trip counts. -/
def EnvOk (p : Prog) (E : Env) (σ : Scope) (st : BState) : Prop :=
  AExpr.InRange E.L.P p.gridX p.gridY σ E.bx E.by_ st.it

theorem viewBuf_spec {p : Prog} {v : Nat} {V : GView} {B : GBuf} (h : p.viewBuf v = some (V, B)) :
    p.views[v]? = some V ∧ p.bufs[V.buf]? = some B := by
  unfold Prog.viewBuf at h
  cases hv : p.views[v]? with
  | none => rw [hv] at h; cases h
  | some V' =>
      rw [hv] at h
      simp only [Option.bind_some] at h
      cases hb : p.bufs[V'.buf]? with
      | none => rw [hb] at h; cases h
      | some B' =>
          rw [hb] at h; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          exact ⟨rfl, hb⟩

theorem AExpr.eval_dropX (e : AExpr) (bx by_ : Nat) (I : Nat → Nat) :
    e.eval bx by_ I = e.cx * bx + ({ e with cx := 0 } : AExpr).eval bx by_ I := by
  simp only [AExpr.eval]; omega

theorem AExpr.eval_dropY (e : AExpr) (bx by_ : Nat) (I : Nat → Nat) :
    e.eval bx by_ I = e.cy * by_ + ({ e with cy := 0 } : AExpr).eval bx by_ I := by
  simp only [AExpr.eval]; omega

/-- Ownership checks give owned indices. -/
theorem OwnOk.ownAx {p : Prog} {σ : Scope} {o : Own} {e : AExpr} {ext : Nat} (h : OwnOk p σ o e ext)
    {P : Nat → Nat} (hf : ∀ f ∈ p.facts, f.1.eval P ≤ f.2.eval P) {bx by_ : Nat} {I : Nat → Nat}
    (hr : AExpr.InRange P p.gridX p.gridY σ bx by_ I) (i : Nat) (hi : i < ext) :
    OwnAx o bx by_ (e.eval bx by_ I + i) := by
  match o, h with
  | .full, _ => trivial
  | .tile .x T, ⟨hx, _, hd⟩ =>
      have hb := hd.bound hf hr
      have he := AExpr.eval_dropX e bx by_ I
      simp only [Lin.eval_const] at hb
      simp only [OwnAx]; rw [hx] at he; omega
  | .tile .y T, ⟨hy, _, hd⟩ =>
      have hb := hd.bound hf hr
      have he := AExpr.eval_dropY e bx by_ I
      simp only [Lin.eval_const] at hb
      simp only [OwnAx]; rw [hy] at he; omega

/-! ## Locations -/

section Loc


theorem readLoc_total (p : Prog) (σ : Scope) (Γ : Ctx) (E : Env) (st : BState) (mask : Bool)
    (R C : Nat) (src : Loc) (hS : p.SrcOk σ Γ mask R C src) (hI : Initd Γ st)
    (hr : EnvOk p E σ st) (hL : LaunchPre p E.L) : ∃ T, readLoc p E st mask R C src = some T := by
  cases src with
  | sh s =>
      have := hI _ hS.2
      simp only at this
      obtain ⟨T, hT⟩ := Option.isSome_iff_exists.1 this
      exact ⟨T, hT⟩
  | fr f =>
      have := hI _ hS.2
      simp only at this
      obtain ⟨T, hT⟩ := Option.isSome_iff_exists.1 this
      exact ⟨T, hT⟩
  | view v r c =>
      obtain ⟨⟨V, B⟩, hvb, hrole, hm⟩ := OptP.elim hS
      dsimp only at hrole hm
      simp only [readLoc, hvb]
      refine ⟨_, if_pos ⟨hrole, ?_⟩⟩
      rcases hm with hm | ⟨h1, h2⟩
      · exact Or.inl hm
      · exact Or.inr ⟨h1.bound hL.1 hr, h2.bound hL.1 hr⟩
  | gather v idx ir ic c =>
      obtain ⟨⟨V, B⟩, hvb, h2⟩ := OptP.elim hS
      obtain ⟨⟨X, BX⟩, hxb, hrV, hrX, hir, hic, hm⟩ := OptP.elim h2
      dsimp only at hrV hrX hir hic hm
      simp only [readLoc, hvb, hxb]
      have b1 := hir.bound hL.1 hr
      have b2 := hic.bound hL.1 hr
      refine ⟨_, if_pos ⟨hrV, hrX, b1, by omega, ?_⟩⟩
      rcases hm with hm | ⟨hc, hg⟩
      · exact Or.inl hm
      · refine Or.inr ⟨hc.bound hL.1 hr, fun i hi => ?_⟩
        have hob := hL.2 _ hg
        simp only [hvb, hxb, OptP] at hob
        exact hob E.bx E.by_ _ _ ⟨by omega, by omega⟩

/-- Writes to a view of an owned tile keep the ownership invariant. -/
theorem outOwn_logWrite {p : Prog} {σ : Scope} {E : Env} {st : BState} {v : Nat} {V : GView}
    {B : GBuf} (hvb : p.viewBuf v = some (V, B)) (hrole : B.role = .output) {r c : AExpr} {R C : Nat}
    (hoR : OwnOk p σ V.ownR r R) (hoC : OwnOk p σ V.ownC c C) (hr : EnvOk p E σ st)
    (hf : ∀ f ∈ p.facts, f.1.eval E.L.P ≤ f.2.eval E.L.P) (T : Tile) (hO : OutOwn p E st) :
    OutOwn p E { st with out := (logWrite st.out V E.L.P E.bx E.by_
      (r.eval E.bx E.by_ st.it) (c.eval E.bx E.by_ st.it) R C T) } := by
  intro b n hne
  obtain ⟨hv, hb⟩ := viewBuf_spec hvb
  simp only [logWrite] at hne
  by_cases hbv : b = V.buf
  · rw [if_pos hbv] at hne
    cases hh : V.hit E.L.P E.bx E.by_ (r.eval E.bx E.by_ st.it) (c.eval E.bx E.by_ st.it) R C n with
    | none => rw [hh] at hne; exact hO b n hne
    | some ij =>
        obtain ⟨hi, hj, hin, he⟩ := GView.hit_some _ _ _ _ _ _ _ _ _ ij hh
        exact ⟨v, V, B, hv, hb, hrole, hbv.symm, _, _, hin, he,
          hoR.ownAx hf hr _ hi, hoC.ownAx hf hr _ hj⟩
  · rw [if_neg hbv] at hne; exact hO b n hne

end Loc


/-! ## Initialisation bookkeeping -/

theorem Initd.mono {Γ : Ctx} {st st' : BState} (h : Initd Γ st)
    (hsh : ∀ s, (st.sh s).isSome = true → (st'.sh s).isSome = true)
    (hfr : ∀ f, (st.fr f).isSome = true → (st'.fr f).isSome = true) : Initd Γ st' := by
  intro b hb
  have := h b hb
  cases b with
  | sh s => exact hsh s this
  | fr f => exact hfr f this

theorem Initd.insert_sh {Γ : Ctx} {st : BState} {s : Nat} (h : Initd Γ st) (hs : (st.sh s).isSome = true) :
    Initd (Γ.insert (.sh s)) st := by
  intro b hb
  rw [List.mem_insert_iff] at hb
  rcases hb with rfl | hb
  · exact hs
  · exact h b hb

theorem Initd.insert_fr {Γ : Ctx} {st : BState} {f : Nat} (h : Initd Γ st) (hf : (st.fr f).isSome = true) :
    Initd (Γ.insert (.fr f)) st := by
  intro b hb
  rw [List.mem_insert_iff] at hb
  rcases hb with rfl | hb
  · exact hf
  · exact h b hb

theorem upd_isSome {α : Type} (g : Nat → Option α) (k : Nat) (T : α) (i : Nat) (h : (g i).isSome = true) :
    (upd g k (some T) i).isSome = true := by
  unfold upd; split <;> simp_all

/-- Writing a location: defined under `DstOk`, keeps `it`, ownership and initialisation, and
initialises an on-chip destination. -/
theorem writeLoc_total (p : Prog) (σ : Scope) (E : Env) (st : BState) (mask : Bool) (R C : Nat)
    (T : Tile) (dst : Loc) (hD : p.DstOk σ mask R C dst) (hr : EnvOk p E σ st)
    (hf : ∀ f ∈ p.facts, f.1.eval E.L.P ≤ f.2.eval E.L.P) (hO : OutOwn p E st) :
    ∃ st', writeLoc p E st mask R C T dst = some st' ∧ st'.it = st.it ∧ OutOwn p E st' ∧
      (∀ s, (st.sh s).isSome = true → (st'.sh s).isSome = true) ∧
      (∀ f, (st.fr f).isSome = true → (st'.fr f).isSome = true) ∧
      (∀ Γ, Initd Γ st → Initd (dst.outCtx Γ) st') := by
  cases dst with
  | sh s =>
      have hD' : s < p.shared.length := hD
      refine ⟨{ st with sh := upd st.sh s (some T) }, by simp [writeLoc, hD'], rfl, hO,
        fun s' h => upd_isSome _ _ _ _ h, fun _ h => h, fun Γ hI => ?_⟩
      show Initd (Γ.insert (.sh s)) { st with sh := upd st.sh s (some T) }
      exact Initd.insert_sh (Initd.mono (st' := { st with sh := upd st.sh s (some T) }) hI
        (fun s' h => upd_isSome _ _ _ _ h) (fun _ h => h)) (by simp)
  | fr f =>
      have hD' : f < p.frags.length := hD
      refine ⟨{ st with fr := upd st.fr f (some (repl R C T)) }, by simp [writeLoc, hD'], rfl, hO,
        fun _ h => h, fun f' h => upd_isSome _ _ _ _ h, fun Γ hI => ?_⟩
      show Initd (Γ.insert (.fr f)) { st with fr := upd st.fr f (some (repl R C T)) }
      exact Initd.insert_fr (Initd.mono (st' := { st with fr := upd st.fr f (some (repl R C T)) }) hI
        (fun _ h => h) (fun f' h => upd_isSome _ _ _ _ h)) (by simp)
  | view v r c =>
      obtain ⟨⟨V, B⟩, hvb, hrole, hm, hoR, hoC⟩ := OptP.elim hD
      dsimp only at hrole hm hoR hoC
      have hcond : B.role = .output ∧ (mask = true ∨ (r.eval E.bx E.by_ st.it + R ≤ V.rows.eval E.L.P ∧
          c.eval E.bx E.by_ st.it + C ≤ V.cols.eval E.L.P)) := by
        refine ⟨hrole, ?_⟩
        rcases hm with hm | ⟨h1, h2⟩
        · exact Or.inl hm
        · exact Or.inr ⟨h1.bound hf hr, h2.bound hf hr⟩
      refine ⟨{ st with out := (logWrite st.out V E.L.P E.bx E.by_ (r.eval E.bx E.by_ st.it)
          (c.eval E.bx E.by_ st.it) R C T) }, ?_, rfl, outOwn_logWrite hvb hrole hoR hoC hr hf T hO,
        fun _ h => h, fun _ h => h, fun Γ hI => hI⟩
      simp only [writeLoc, hvb]
      exact if_pos hcond
  | gather => exact absurd hD id


/-! ## Workgroup totality -/

section Exec

variable (M : ElemModel) [HwFp]

omit [HwFp] in
theorem readLoc_onChip (p : Prog) (Γ : Ctx) (E : Env) (st : BState) (hI : Initd Γ st) (R C : Nat)
    (l : Loc) (h : Prog.OnChipIn Γ l) : ∃ T, readLoc p E st false R C l = some T := by
  cases l with
  | sh s => exact Option.isSome_iff_exists.1 (hI _ h)
  | fr f => exact Option.isSome_iff_exists.1 (hI _ h)
  | view => exact absurd h id
  | gather => exact absurd h id

/-- **Leaf totality.** -/
theorem leaf_total (p : Prog) (σ : Scope) (Γ : Ctx) (E : Env) (st : BState) (s : Stmt)
    (hl : LeafOk p σ Γ s) (hI : Initd Γ st) (hr : EnvOk p E σ st) (hO : OutOwn p E st)
    (hL : LaunchPre p E.L) :
    ∃ st', exec M p E s st = some st' ∧ Initd (leafOut s Γ) st' ∧ OutOwn p E st' ∧ st'.it = st.it := by
  cases s with
  | copy src dst mask =>
      obtain ⟨⟨R, C⟩, hcs, h1⟩ := OptP.elim hl
      obtain ⟨ds, hds, h2⟩ := OptP.elim h1
      obtain ⟨dd, hdd, hS, hD, -, -, -⟩ := OptP.elim h2
      obtain ⟨T, hT⟩ := readLoc_total p σ Γ E st mask R C src hS hI hr hL
      obtain ⟨st', hw, hit, hO', -, -, hInit⟩ :=
        writeLoc_total p σ E st mask R C (fun i j => M.cvt ds dd (T i j)) dst hD hr hL.1 hO
      refine ⟨st', ?_, hInit Γ hI, hO', hit⟩
      simp only [exec, hcs, hds, hdd, hT, Option.bind_some, hw]
  | fill dst w =>
      obtain ⟨⟨R, C⟩, hsh, hD, -⟩ := OptP.elim hl
      obtain ⟨st', hw, hit, hO', -, -, hInit⟩ :=
        writeLoc_total p σ E st false R C (fun _ _ => w) dst hD hr hL.1 hO
      exact ⟨st', by simp only [exec, hsh, hw], hInit Γ hI, hO', hit⟩
  | gemm a b c =>
      obtain ⟨⟨Ma, K⟩, ha, h1⟩ := OptP.elim hl
      obtain ⟨⟨Nb, K'⟩, hb, h2⟩ := OptP.elim h1
      obtain ⟨da, hda, h3⟩ := OptP.elim h2
      obtain ⟨db, hdb, h4⟩ := OptP.elim h3
      obtain ⟨Fc, hFc, hina, hinb, hinc, -⟩ := OptP.elim h4
      obtain ⟨A, hA⟩ := readLoc_onChip p Γ E st hI Ma K a hina
      obtain ⟨B, hB⟩ := readLoc_onChip p Γ E st hI Nb K b hinb
      obtain ⟨Cv, hC⟩ := Option.isSome_iff_exists.1 (hI _ hinc)
      simp only [exec, ha, hb, hda, hdb, hFc, hA, hB, hC, Option.some.injEq, exists_eq_left']
      exact ⟨Initd.mono hI (fun _ h => h) (fun f h => upd_isSome _ _ _ _ h), hO, trivial⟩
  | map dst e ops =>
      obtain ⟨Fd, hFd, -, -, -, hops⟩ := OptP.elim hl
      have hready : ops.all (Operand.ready st) = true := List.all_eq_true.2 fun o ho => by
        have := hops o ho
        cases o with
        | fr f bc => exact hI _ this.1
        | scalar => rfl
        | lit => rfl
      simp only [exec, hFd, hready, if_true, Option.some.injEq, exists_eq_left']
      refine ⟨?_, hO, trivial⟩
      exact Initd.insert_fr (Initd.mono hI (fun _ h => h) (fun f h => upd_isSome _ _ _ _ h)) (by simp)
  | epi f e =>
      obtain ⟨F, hF, -, hin⟩ := OptP.elim hl
      obtain ⟨T, hT⟩ := Option.isSome_iff_exists.1 (hI _ hin)
      simp only [exec, hT, Option.some.injEq, exists_eq_left']
      exact ⟨Initd.mono hI (fun _ h => h) (fun f h => upd_isSome _ _ _ _ h), hO, trivial⟩
  | reduce dst src op dim scratch =>
      obtain ⟨Fs, hFs, h1⟩ := OptP.elim hl
      obtain ⟨Fd, hFd, hin, -, -, -⟩ := OptP.elim h1
      obtain ⟨S, hS⟩ := Option.isSome_iff_exists.1 (hI _ hin)
      cases scratch with
      | none =>
          simp only [exec, hFs, hFd, hS, Option.some.injEq, exists_eq_left']
          refine ⟨?_, hO, trivial⟩
          exact Initd.insert_fr (Initd.mono hI (fun _ h => h) (fun f h => upd_isSome _ _ _ _ h)) (by simp)
      | some s =>
          simp only [exec, hFs, hFd, hS, Option.some.injEq, exists_eq_left']
          refine ⟨?_, hO, trivial⟩
          intro b hb
          simp only [leafOut, List.mem_filter, List.mem_insert_iff, decide_eq_true_eq] at hb
          obtain ⟨hb1, hb2⟩ := hb
          rcases hb1 with rfl | hb1
          · simp [upd]
          · have := hI b hb1
            cases b with
            | sh s' =>
                have hs : s' ≠ s := fun h => hb2 (h ▸ rfl)
                simpa [upd, hs] using this
            | fr f => exact upd_isSome _ _ _ _ this
  | _ => exact absurd hl id

omit [HwFp] in
theorem lookup_mem {σ : Scope} {k : Nat} {t : Lin} (h : σ.lookup k = some t) : k ∈ σ.map Prod.fst := by
  induction σ with
  | nil => simp [List.lookup] at h
  | cons x xs ih =>
      obtain ⟨a, b⟩ := x
      simp only [List.lookup] at h
      by_cases hka : k = a
      · simp [hka]
      · have : (k == a) = false := by simp [hka]
        rw [this] at h
        simp [ih h]

/-- **Workgroup totality**: a typed statement runs from every state satisfying the invariant, and
re-establishes it (iterators of the scope unchanged). -/
theorem exec_total (p : Prog) (E : Env) (hL : LaunchPre p E.L) :
    ∀ {σ Γ s Γ'}, HasType p σ Γ s Γ' → ∀ st, Initd Γ st → EnvOk p E σ st → OutOwn p E st →
      ∃ st', exec M p E s st = some st' ∧ Initd Γ' st' ∧ OutOwn p E st' ∧
        ∀ k t, σ.lookup k = some t → st'.it k = st.it k := by
  intro σ Γ s Γ' h
  induction h with
  | skip => intro st hI _ hO; exact ⟨st, rfl, hI, hO, fun _ _ _ => rfl⟩
  | barrier => intro st hI _ hO; exact ⟨st, rfl, hI, hO, fun _ _ _ => rfl⟩
  | seq _ _ ih1 ih2 =>
      intro st hI hr hO
      obtain ⟨s1, e1, i1, o1, k1⟩ := ih1 st hI hr hO
      have hr1 : EnvOk _ E _ s1 := ⟨hr.1, hr.2.1, fun i t hl => (k1 i t hl) ▸ hr.2.2 i t hl⟩
      obtain ⟨s2, e2, i2, o2, k2⟩ := ih2 s1 i1 hr1 o1
      exact ⟨s2, by simp [exec, e1, e2], i2, o2, fun k t hl => (k2 k t hl).trans (k1 k t hl)⟩
  | @loop σ Γ Γb it trips stg body hit _ hsub ih =>
      intro st hI hr hO
      have key : ∀ m, m ≤ trips.eval E.L.P → ∃ s, iterN (fun i s => exec M p E body
          { s with it := upd s.it it i }) m st = some s ∧ Initd Γ s ∧ OutOwn p E s ∧
          ∀ k t, σ.lookup k = some t → s.it k = st.it k := by
        intro m
        induction m with
        | zero => intro _; exact ⟨st, rfl, hI, hO, fun _ _ _ => rfl⟩
        | succ m ihm =>
            intro hm
            obtain ⟨s, es, is, os, ks⟩ := ihm (by omega)
            have hr' : EnvOk p E ((it, trips) :: σ) { s with it := upd s.it it m } := by
              refine ⟨hr.1, hr.2.1, fun i t hl => ?_⟩
              simp only [List.lookup] at hl
              by_cases hi : i = it
              · subst hi
                simp only [beq_self_eq_true, Option.some.injEq] at hl
                subst hl
                simp only [upd_same]; omega
              · have : (i == it) = false := by simp [hi]
                rw [this] at hl
                simp only [upd_ne _ _ hi, ks i t hl]
                exact hr.2.2 i t hl
            obtain ⟨s2, e2, i2, o2, k2⟩ := ih { s with it := upd s.it it m }
              (Initd.mono is (fun _ h => h) (fun _ h => h)) hr' os
            refine ⟨s2, by simp only [iterN, es, Option.bind_some]; exact e2,
              fun b hb => i2 b (hsub b hb), o2, fun k t hl => ?_⟩
            have hk : k ≠ it := fun h => hit (h ▸ lookup_mem hl)
            have hl2 : ((it, trips) :: σ).lookup k = some t := by
              simp only [List.lookup]
              have : (k == it) = false := by simp [hk]
              rw [this]; exact hl
            rw [k2 k t hl2]
            simp only [upd_ne _ _ hk, ks k t hl]
      obtain ⟨s, es, is, os, ks⟩ := key _ le_rfl
      exact ⟨s, es, is, os, ks⟩
  | @ite σ Γ Γ₁ Γ₂ c t e _ _ _ ih1 ih2 =>
      intro st hI hr hO
      by_cases hcond : c.holds E st
      · obtain ⟨s1, e1, i1, o1, k1⟩ := ih1 st hI hr hO
        refine ⟨s1, by simp [exec, hcond, e1], fun b hb => i1 b (List.mem_filter.1 hb).1, o1, k1⟩
      · obtain ⟨s2, e2, i2, o2, k2⟩ := ih2 st hI hr hO
        refine ⟨s2, by simp [exec, hcond, e2], fun b hb => i2 b ?_, o2, k2⟩
        simpa using (List.mem_filter.1 hb).2
  | leaf _ hl =>
      intro st hI hr hO
      obtain ⟨st', e, i, o, hit⟩ := leaf_total M p _ _ E st _ hl hI hr hO hL
      exact ⟨st', e, i, o, fun k t _ => by rw [hit]⟩

/-- **Block totality**: every block of the grid of a well-typed program runs, and writes only in
its own tiles. -/
theorem block_total (p : Prog) (L : Launch) (hW : WellTyped p) (hL : LaunchPre p L) (bx by_ : Nat)
    (hbx : bx < p.gridX.eval L.P) (hby : by_ < p.gridY.eval L.P) :
    ∃ st, blockRun M p L bx by_ = some st ∧ OutOwn p ⟨L, bx, by_⟩ st := by
  obtain ⟨-, ⟨Γ, hT⟩, -, -⟩ := hW
  obtain ⟨st, e, -, o, -⟩ := exec_total M p ⟨L, bx, by_⟩ hL hT BState.init
    (fun b hb => by cases hb) ⟨hbx, hby, fun i t hl => by simp [List.lookup] at hl⟩
    (fun b n h => absurd rfl h)
  exact ⟨st, e, o⟩

end Exec


/-! ## Grid: disjointness of the blocks and totality of the composition -/

theorem mem_blocks {gx gy : Nat} {b : Nat × Nat} : b ∈ blocks gx gy ↔ b.1 < gx ∧ b.2 < gy := by
  obtain ⟨x, y⟩ := b
  simp only [blocks, List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨a, ha, a1, ha1, rfl, rfl⟩; exact ⟨ha1, ha⟩
  · rintro ⟨hx, hy⟩; exact ⟨y, hy, x, hx, rfl, rfl⟩

theorem foldlM_some {α β : Type} (F : α → β → Option α) :
    ∀ (l : List β) (a : α), (∀ a b, b ∈ l → ∃ a', F a b = some a') → ∃ m, l.foldlM F a = some m
  | [], a, _ => ⟨a, rfl⟩
  | b :: bs, a, h => by
      obtain ⟨a', ha'⟩ := h a b (by simp)
      obtain ⟨m, hm⟩ := foldlM_some F bs a' (fun x y hy => h x y (by simp [hy]))
      exact ⟨m, by simp [List.foldlM_cons, ha', hm]⟩

theorem sep_eq {a b S o₁ o₂ : Nat} (h : a * S + o₁ = b * S + o₂) (h₁ : o₁ < S) (h₂ : o₂ < S) :
    a = b := by
  have hS : 0 < S := by omega
  have e₁ : (a * S + o₁) / S = a := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt h₁, Nat.zero_add]
  have e₂ : (b * S + o₂) / S = b := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt h₂, Nat.zero_add]
  rw [← e₁, ← e₂, h]

theorem own_eq {T a b i : Nat} (h₁ : T * a ≤ i) (h₂ : i < T * a + T) (h₃ : T * b ≤ i)
    (h₄ : i < T * b + T) : a = b := by
  have ha : a < b + 1 := Nat.lt_of_mul_lt_mul_left (a := T) (by rw [Nat.mul_succ]; omega)
  have hb : b < a + 1 := Nat.lt_of_mul_lt_mul_left (a := T) (by rw [Nat.mul_succ]; omega)
  omega

theorem ownAx_eq_x {o : Own} (hu : o.usesAxis .x = true) {bx₁ by₁ bx₂ by₂ i : Nat}
    (h₁ : OwnAx o bx₁ by₁ i) (h₂ : OwnAx o bx₂ by₂ i) : bx₁ = bx₂ := by
  rcases o with _ | ⟨_ | _, T⟩
  · simp [Own.usesAxis] at hu
  · exact own_eq h₁.1 h₁.2 h₂.1 h₂.2
  · simp [Own.usesAxis] at hu

theorem ownAx_eq_y {o : Own} (hu : o.usesAxis .y = true) {bx₁ by₁ bx₂ by₂ i : Nat}
    (h₁ : OwnAx o bx₁ by₁ i) (h₂ : OwnAx o bx₂ by₂ i) : by₁ = by₂ := by
  rcases o with _ | ⟨_ | _, T⟩
  · simp [Own.usesAxis] at hu
  · simp [Own.usesAxis] at hu
  · exact own_eq h₁.1 h₁.2 h₂.1 h₂.2

theorem eq_of_mem_of_length_le_one {α : Type} {a b : α} :
    ∀ {l : List α}, a ∈ l → b ∈ l → l.length ≤ 1 → a = b
  | [], ha, _, _ => absurd ha (List.not_mem_nil)
  | [x], ha, hb, _ => by simp at ha hb; rw [ha, hb]
  | _ :: _ :: _, _, _, h => by simp at h

theorem sepBy_bound {rs rows S : Lin} (h : SepBy rs rows S) (P : Nat → Nat) {i j : Nat}
    (hi : i < rows.eval P) (hj : j < rs.eval P) : i * rs.eval P + j < S.eval P := by
  rcases rs with _ | ⟨k, _ | ⟨_, _⟩⟩
  · exact absurd h id
  · have hk : Lin.eval P [k] = k := Lin.eval_const P k
    have hS := (show Lin.Le (Lin.smul k rows) S from h).eval_le P
    rw [Lin.eval_smul] at hS
    rw [hk] at hj ⊢
    have : (i + 1) * k ≤ rows.eval P * k := Nat.mul_le_mul_right _ hi
    rw [Nat.succ_mul] at this
    rw [Nat.mul_comm] at hS
    omega
  · exact absurd h id

/-- **Disjointness of the blocks' own tiles**: two distinct blocks of the grid never own the same
global element. -/
theorem ownedBy_disjoint (p : Prog) (hP : ProgOk p) (P : Nat → Nat) {bx₁ by₁ bx₂ by₂ : Nat}
    (hx₁ : bx₁ < p.gridX.eval P) (hy₁ : by₁ < p.gridY.eval P)
    (hx₂ : bx₂ < p.gridX.eval P) (hy₂ : by₂ < p.gridY.eval P)
    (hne : (bx₁, by₁) ≠ (bx₂, by₂)) {b n : Nat}
    (o₁ : OwnedBy p P bx₁ by₁ b n) (o₂ : OwnedBy p P bx₂ by₂ b n) : False := by
  obtain ⟨v₁, V, B₁, hv₁, hb₁, hr₁, hbuf₁, i₁, j₁, ⟨hi₁, hj₁⟩, he₁, ha₁, hc₁⟩ := o₁
  obtain ⟨v₂, V₂, B₂, hv₂, hb₂, hr₂, hbuf₂, i₂, j₂, ⟨hi₂, hj₂⟩, he₂, ha₂, hc₂⟩ := o₂
  have hmem₁ : V ∈ p.views := List.mem_of_getElem? hv₁
  have hmem₂ : V₂ ∈ p.views := List.mem_of_getElem? hv₂
  have hblt : V.buf < p.bufs.length := (List.getElem?_eq_some_iff.1 hb₁).1
  have huniq := hP.2.2.2 V.buf hblt
  rw [hb₁] at huniq
  have hlen := huniq hr₁
  have hV : V = V₂ := eq_of_mem_of_length_le_one
    (List.mem_filter.2 ⟨hmem₁, by simp⟩) (List.mem_filter.2 ⟨hmem₂, by simp [hbuf₂, hbuf₁]⟩) hlen
  subst hV
  have hok : OutViewOk p V := by
    have := hP.2.2.1 V hmem₁
    rw [hb₁] at this
    exact this hr₁
  obtain ⟨hcs, hcolrs, covx, covy⟩ := hok
  have hW : V.cols.eval P ≤ V.rs.eval P := hcolrs.eval_le P
  simp only [GView.elem, hcs, Lin.eval_const, Nat.mul_one] at he₁ he₂
  have heq : bx₁ * V.bxs.eval P + by₁ * V.bys.eval P + (i₁ * V.rs.eval P + j₁) =
      bx₂ * V.bxs.eval P + by₂ * V.bys.eval P + (i₂ * V.rs.eval P + j₂) := by omega
  have baseEq : bx₁ * V.bxs.eval P + by₁ * V.bys.eval P = bx₂ * V.bxs.eval P + by₂ * V.bys.eval P →
      i₁ = i₂ ∧ j₁ = j₂ := fun hb =>
    rowMajor_inj (W := V.rs.eval P) (by omega) (by omega) (by omega)
  have gx1 : p.gridX = Lin.const 1 → bx₁ = bx₂ := fun h => by
    rw [h, Lin.eval_const] at hx₁ hx₂; omega
  have gy1 : p.gridY = Lin.const 1 → by₁ = by₂ := fun h => by
    rw [h, Lin.eval_const] at hy₁ hy₂; omega
  have sepX : V.bys = [] → SepBy V.rs V.rows V.bxs → bx₁ = bx₂ := fun h0 hs => by
    rw [h0, Lin.eval_nil, Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.add_zero] at heq
    exact sep_eq heq (sepBy_bound hs P hi₁ (by omega)) (sepBy_bound hs P hi₂ (by omega))
  have sepY : V.bxs = [] → SepBy V.rs V.rows V.bys → by₁ = by₂ := fun h0 hs => by
    rw [h0, Lin.eval_nil, Nat.mul_zero, Nat.mul_zero, Nat.zero_add, Nat.zero_add] at heq
    exact sep_eq heq (sepBy_bound hs P hi₁ (by omega)) (sepBy_bound hs P hi₂ (by omega))
  have ownX : (V.ownR.usesAxis .x = true ∨ V.ownC.usesAxis .x = true) → i₁ = i₂ ∧ j₁ = j₂ →
      bx₁ = bx₂ := fun hu hij => by
    obtain ⟨rfl, rfl⟩ := hij
    rcases hu with hu | hu
    · exact ownAx_eq_x hu ha₁ ha₂
    · exact ownAx_eq_x hu hc₁ hc₂
  have ownY : (V.ownR.usesAxis .y = true ∨ V.ownC.usesAxis .y = true) → i₁ = i₂ ∧ j₁ = j₂ →
      by₁ = by₂ := fun hu hij => by
    obtain ⟨rfl, rfl⟩ := hij
    rcases hu with hu | hu
    · exact ownAx_eq_y hu ha₁ ha₂
    · exact ownAx_eq_y hu hc₁ hc₂
  have both : bx₁ = bx₂ ∧ by₁ = by₂ := by
    rcases covx with cx | ⟨hbx0, hux⟩ | ⟨hby0, hsx⟩ <;>
      rcases covy with cy | ⟨hby0', huy⟩ | ⟨hbx0', hsy⟩
    · exact ⟨gx1 cx, gy1 cy⟩
    · have ex := gx1 cx
      exact ⟨ex, ownY huy (baseEq (by rw [hby0', ex]; simp)) ⟩
    · exact ⟨gx1 cx, sepY hbx0' hsy⟩
    · have ey := gy1 cy
      exact ⟨ownX hux (baseEq (by rw [hbx0, ey]; simp)), ey⟩
    · have hij := baseEq (by rw [hbx0, hby0']; simp)
      exact ⟨ownX hux hij, ownY huy hij⟩
    · have ey := sepY hbx0' hsy
      exact ⟨ownX hux (baseEq (by rw [hbx0, ey]; simp)), ey⟩
    · exact ⟨sepX hby0 hsx, gy1 cy⟩
    · have ex := sepX hby0 hsx
      exact ⟨ex, ownY huy (baseEq (by rw [hby0', ex]; simp))⟩
    · exact ⟨sepX hby0 hsx, sepY hbx0' hsy⟩
  exact hne (by rw [both.1, both.2])

/-- **D2 — totality of the grid semantics.** For every element model, a well-typed program
launched under its launch precondition has a defined grid semantics: every block runs, and no two
blocks write the same global element. -/
theorem grid_defined (M : ElemModel) [HwFp] (p : Prog) (L : Launch) (hW : WellTyped p)
    (hL : LaunchPre p L) : GridDefined M p L := by
  constructor
  · unfold gridRun
    apply foldlM_some
    intro mem b hb
    obtain ⟨hx, hy⟩ := mem_blocks.1 hb
    obtain ⟨st, h, -⟩ := block_total M p L hW hL b.1 b.2 hx hy
    exact ⟨_, by rw [h]; rfl⟩
  · intro b₁ hb₁ b₂ hb₂ hne s₁ s₂ h₁ h₂ buf n
    by_contra hc
    simp only [not_or] at hc
    obtain ⟨hx₁, hy₁⟩ := mem_blocks.1 hb₁
    obtain ⟨hx₂, hy₂⟩ := mem_blocks.1 hb₂
    obtain ⟨st₁, e₁, o₁⟩ := block_total M p L hW hL b₁.1 b₁.2 hx₁ hy₁
    obtain ⟨st₂, e₂, o₂⟩ := block_total M p L hW hL b₂.1 b₂.2 hx₂ hy₂
    rw [h₁] at e₁; cases e₁
    rw [h₂] at e₂; cases e₂
    exact ownedBy_disjoint p hW.1 L.P hx₁ hy₁ hx₂ hy₂ (by simpa using hne) (o₁ buf n hc.1) (o₂ buf n hc.2)

/-- D2 for the hardware element model. -/
theorem grid_defined_hw [HwFp] (p : Prog) (L : Launch) (hW : WellTyped p) (hL : LaunchPre p L) :
    GridDefined hwModel p L :=
  grid_defined hwModel p L hW hL

end OpLean.TileLang
