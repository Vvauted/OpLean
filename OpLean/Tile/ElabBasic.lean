/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Elab

/-!
# Tile elaboration: basic facts (`OpLean.Tile.ElabBasic`)

Specifications of the elaboration helpers (`seqN`, `optMap`, `linIdx?`, `iterForm`, `rowSel`,
`linEven`, `smSpecs`), the allocation facts of `mkCtx` (fragment geometries, register bounds,
disjoint register spans and LDS regions), span-write / address arithmetic, and the frame lemmas
of the representation relation `Rep`.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## Helpers -/

theorem optMap_getElem? {α β : Type} {f : α → Option β} :
    ∀ {xs : List α} {ys : List β}, optMap f xs = some ys → ∀ i : Nat, ys[i]? = (xs[i]?).bind f
  | [], ys, h, i => by simp only [optMap, Option.some.injEq] at h; subst h; simp
  | x :: xs, ys, h, i => by
      simp only [optMap, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨y, hy, ys', hys', rfl⟩ := h
      cases i with
      | zero => simp [hy]
      | succ i => simpa using optMap_getElem? hys' i

theorem optMap_length {α β : Type} {f : α → Option β} :
    ∀ {xs : List α} {ys : List β}, optMap f xs = some ys → ys.length = xs.length
  | [], ys, h => by simp only [optMap, Option.some.injEq] at h; subst h; rfl
  | x :: xs, ys, h => by
      simp only [optMap, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨y, _, ys', hys', rfl⟩ := h
      simp [optMap_length hys']

theorem linIdx?_spec : ∀ {ls : List Lin} {l : Lin} {j : Nat}, linIdx? ls l = some j → ls[j]? = some l
  | [], _, _, h => by simp [linIdx?] at h
  | x :: xs, l, j, h => by
      unfold linIdx? at h
      by_cases hx : x = l
      · rw [if_pos hx] at h; cases h; simp [hx]
      · rw [if_neg hx] at h
        simp only [Option.map_eq_some_iff] at h
        obtain ⟨j', hj', rfl⟩ := h
        simpa using linIdx?_spec hj'

theorem wsum_replicate_zero (I : Nat → Nat) (k : Nat) :
    ∀ (s n : Nat), wsum I s (List.replicate n 0 ++ [k]) = k * I (s + n)
  | s, 0 => by simp [wsum]
  | s, n + 1 => by
      simp only [List.replicate_succ, List.cons_append, wsum, Nat.zero_mul, Nat.zero_add,
        wsum_replicate_zero I k (s + 1) n]
      congr 2; omega

theorem wsum_allZero (I : Nat → Nat) : ∀ (s : Nat) (l : List Nat), l.all (· == 0) = true → wsum I s l = 0
  | _, [], _ => rfl
  | s, x :: xs, h => by
      simp only [List.all_cons, Bool.and_eq_true, beq_iff_eq] at h
      simp [wsum, h.1, wsum_allZero I (s + 1) xs h.2]

theorem iterForm_spec {its : List Nat} {it k : Nat} (h : iterForm its = some (it, k)) (I : Nat → Nat) :
    wsum I 0 its = k * I it := by
  unfold iterForm at h
  split at h
  · rename_i heq
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rw [heq, wsum_replicate_zero]
    simp
  · split at h
    · rename_i hz
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      simp [wsum_allZero I 0 its hz]
    · cases h

theorem rowSel_spec {NW : Nat} {r : AExpr} {byY : Bool} (h : rowSel NW r = some byY)
    (bx by_ : Nat) (I : Nat → Nat) :
    r.eval bx by_ I = 16 * NW * (if byY then by_ else bx) := by
  unfold rowSel at h
  split at h
  · rename_i hr; cases h; subst hr; simp [AExpr.eval, wsum]
  · split at h
    · rename_i hr; cases h; subst hr; simp [AExpr.eval, wsum]
    · cases h

theorem wsum_even (w : Nat → Nat) : ∀ (s : Nat) (l : List Nat), l.all (· % 2 == 0) = true →
    2 ∣ wsum w s l
  | _, [], _ => ⟨0, rfl⟩
  | s, x :: xs, h => by
      simp only [List.all_cons, Bool.and_eq_true, beq_iff_eq] at h
      simp only [wsum]
      exact Nat.dvd_add (Nat.dvd_mul_right_of_dvd (Nat.dvd_of_mod_eq_zero h.1) _)
        (wsum_even w (s + 1) xs h.2)

theorem linEven_spec {l : Lin} (h : linEven l = true) (P : Nat → Nat) : 2 ∣ l.eval P :=
  wsum_even _ 0 l h

theorem foldr_max_ge : ∀ {l : List Nat} {x : Nat}, x ∈ l → x ≤ l.foldr max 0
  | [], _, h => by cases h
  | y :: ys, x, h => by
      simp only [List.mem_cons] at h
      simp only [List.foldr_cons]
      rcases h with rfl | h
      · exact Nat.le_max_left _ _
      · exact Nat.le_trans (foldr_max_ge h) (Nat.le_max_right _ _)

/-! ## Shared specs -/

theorem lookupSmemTile_smSpecs (NW : Nat) :
    ∀ (ms : List Nat) (k off i m : Nat), ms[i]? = some m →
      lookupSmemTile (smSpecs NW k off ms) (k + i) =
        smSpec NW (k + i) (off + ((ms.take i).map (512 * NW * ·)).sum) m
  | [], _, _, _, _, h => by simp at h
  | m0 :: ms, k, off, 0, m, h => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h; subst h
      simp [lookupSmemTile, smSpecs, smSpec]
  | m0 :: ms, k, off, i + 1, m, h => by
      simp only [List.getElem?_cons_succ] at h
      have ih := lookupSmemTile_smSpecs NW ms (k + 1) (off + 512 * NW * m0) i m h
      have hne : (smSpec NW k off m0).id ≠ k + (i + 1) := by simp [smSpec]
      unfold lookupSmemTile at ih ⊢
      simp only [smSpecs, List.find?_cons]
      rw [show ((smSpec NW k off m0).id == k + (i + 1)) = false from beq_false_of_ne hne]
      simp only
      rw [show k + (i + 1) = k + 1 + i by omega, ih]
      simp only [List.take_succ_cons, List.map_cons, List.sum_cons, Nat.add_assoc]

theorem smSpec_stageOffset (NW s off m t : Nat) (hNW : 2 ≤ NW) :
    (smSpec NW s off m).stageOffset t = off + 512 * NW * t := by
  have h1 : ¬ (NW ≤ 1) := by omega
  simp only [SmemTileSpec.stageOffset, SmemTileSpec.singleStageBytes, smSpec, h1, if_false]
  ring

/-! ## The allocation context -/

/-- Facts about a context produced by `mkCtx`. -/
structure CtxOk (c : ECtx) (p : Prog) : Prop where
  waves : 2 ≤ p.waves
  geos : ∀ f : Nat, c.geos[f]? = (p.frags[f]?).bind (accGeo? p.waves)
  stg : ∀ s : Nat, c.stg[s]? = (p.shared[s]?).bind (shStages? p.waves)
  regs : c.a0 + c.nAcc ≤ 28
  ops : c.RA + c.CB ≤ 18
  nlins : c.lins.length ≤ 16
  raLe : ∀ (f : Nat) g, c.geos[f]? = some g → g.ra ≤ c.RA
  cbLe : ∀ (f : Nat) g, c.geos[f]? = some g → g.cb ≤ c.CB

theorem mkCtx_ok {p : Prog} {c : ECtx} (h : mkCtx p = some c) : CtxOk c p := by
  unfold mkCtx at h
  split at h
  · rename_i geos stg hg hs
    dsimp only at h
    split at h
    · rename_i hcnd
      simp only [Option.some.injEq] at h; subst h
      obtain ⟨h1, h2, h3, h4⟩ := hcnd
      refine ⟨h1, optMap_getElem? hg, optMap_getElem? hs, h2, h3, h4, ?_, ?_⟩
      · intro f g hf
        exact foldr_max_ge (List.mem_map.2 ⟨g, List.mem_of_getElem? hf, rfl⟩)
      · intro f g hf
        exact foldr_max_ge (List.mem_map.2 ⟨g, List.mem_of_getElem? hf, rfl⟩)
    · cases h
  · cases h

/-- Shape facts of an accumulator geometry. -/
structure GeoOk (NW : Nat) (F : FBuf) (g : AccGeo) : Prop where
  layout : F.layout = .wmma .c g.wr g.wc
  dt : F.dt = .f32
  grid : g.wr * g.wc = NW
  wrPos : 0 < g.wr
  pow2 : 2 ^ Nat.log2 g.wc = g.wc
  rows : F.rows = 16 * g.wr * g.ra
  cols : F.cols = 16 * g.wc * g.cb
  raPos : 0 < g.ra
  cbPos : 0 < g.cb

theorem accGeo?_ok {NW : Nat} {F : FBuf} {g : AccGeo} (h : accGeo? NW F = some g) : GeoOk NW F g := by
  unfold accGeo? at h
  split at h
  · rename_i wr wc hl
    split at h
    · rename_i hc
      simp only [Option.some.injEq] at h; subst h
      obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := hc
      have hwc : 0 < wc := by
        rcases Nat.eq_zero_or_pos wc with h0 | h0
        · subst h0; simp at h4
        · exact h0
      refine ⟨hl, h1, h2, h3, h4, ?_, ?_, ?_, ?_⟩
      · simp only; have := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h5); rw [Nat.mul_comm] at this; omega
      · simp only; have := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h6); rw [Nat.mul_comm] at this; omega
      · simp only
        exact Nat.div_pos (Nat.le_of_dvd h7 (Nat.dvd_of_mod_eq_zero h5)) (by omega)
      · simp only
        exact Nat.div_pos (Nat.le_of_dvd h8 (Nat.dvd_of_mod_eq_zero h6)) (by omega)
    · cases h
  · cases h

theorem shStages?_ok {NW : Nat} {S : SBuf} {m : Nat} (h : shStages? NW S = some m) :
    S.dt = .bf16 ∧ S.rows = 16 * NW ∧ S.cols = 16 * m ∧ 0 < m := by
  unfold shStages? at h
  split at h
  · rename_i hc
    simp only [Option.some.injEq] at h; subst h
    obtain ⟨h1, h2, h3, h4⟩ := hc
    refine ⟨h1, h2, ?_, ?_⟩
    · have := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h3); omega
    · have := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h3); omega
  · cases h

namespace CtxOk

variable {c : ECtx} {p : Prog} (hc : CtxOk c p)
include hc

theorem geo {f : Nat} {g : AccGeo} (h : c.geos[f]? = some g) :
    ∃ F, p.frags[f]? = some F ∧ GeoOk p.waves F g := by
  rw [hc.geos f] at h
  cases hF : p.frags[f]? with
  | none => rw [hF] at h; cases h
  | some F => rw [hF] at h; exact ⟨F, rfl, accGeo?_ok h⟩

theorem shared {s m : Nat} (h : c.stg[s]? = some m) :
    ∃ S, p.shared[s]? = some S ∧ S.dt = .bf16 ∧ S.rows = 16 * p.waves ∧ S.cols = 16 * m ∧ 0 < m := by
  rw [hc.stg s] at h
  cases hS : p.shared[s]? with
  | none => rw [hS] at h; cases h
  | some S => rw [hS] at h; exact ⟨S, rfl, shStages?_ok h⟩

end CtxOk

theorem sum_take_succ {l : List Nat} {i x : Nat} (h : l[i]? = some x) :
    (l.take (i + 1)).sum = (l.take i).sum + x := by
  rw [List.take_add_one, h]; simp

theorem sum_take_mono {l : List Nat} {i j : Nat} (h : i ≤ j) : (l.take i).sum ≤ (l.take j).sum := by
  induction l generalizing i j with
  | nil => simp
  | cons x xs ih =>
      cases i with
      | zero => simp
      | succ i =>
          cases j with
          | zero => omega
          | succ j => simp only [List.take_succ_cons, List.sum_cons]; have := ih (i := i) (j := j) (by omega); omega

theorem sum_take_le_sum : ∀ (l : List Nat) (i : Nat), (l.take i).sum ≤ l.sum
  | [], _ => by simp
  | x :: xs, 0 => by simp
  | x :: xs, i + 1 => by
      simp only [List.take_succ_cons, List.sum_cons]; have := sum_take_le_sum xs i; omega

theorem sum_take_lt {l : List Nat} {i j x : Nat} (h : l[i]? = some x) (hij : i < j) :
    (l.take i).sum + x ≤ (l.take j).sum := by
  rw [← sum_take_succ h]; exact sum_take_mono (by omega)

theorem sum_take_le {l : List Nat} {i x : Nat} (h : l[i]? = some x) :
    (l.take i).sum + x ≤ l.sum := by
  rw [← sum_take_succ h]; exact sum_take_le_sum l _

namespace ECtx

variable (c : ECtx)

theorem accBase_eq (f : Nat) : c.accBase f = c.a0 + ((c.geos.map AccGeo.n).take f).sum := by
  simp [accBase, List.map_take]

theorem smOff_eq (NW s : Nat) : c.smOff NW s = ((c.stg.map (512 * NW * ·)).take s).sum := by
  simp [smOff, List.map_take]

theorem acc_le {f : Nat} {g : AccGeo} (h : c.geos[f]? = some g) : c.accBase f + g.n ≤ c.a0 + c.nAcc := by
  have h' : (c.geos.map AccGeo.n)[f]? = some g.n := by simp [h]
  rw [accBase_eq, nAcc]; have := sum_take_le h'; omega

theorem acc_disj {f f' : Nat} {g : AccGeo} (h : c.geos[f]? = some g) (hff : f < f') :
    c.accBase f + g.n ≤ c.accBase f' := by
  have h' : (c.geos.map AccGeo.n)[f]? = some g.n := by simp [h]
  rw [accBase_eq, accBase_eq]; have := sum_take_lt h' hff; omega

theorem sm_disj {NW s s' m : Nat} (h : c.stg[s]? = some m) (hss : s < s') :
    c.smOff NW s + 512 * NW * m ≤ c.smOff NW s' := by
  have h' : (c.stg.map (512 * NW * ·))[s]? = some (512 * NW * m) := by simp [h]
  rw [smOff_eq, smOff_eq]; exact sum_take_lt h' hss

theorem lookup_spec (NW s m : Nat) (h : c.stg[s]? = some m) :
    lookupSmemTile (smSpecs NW 0 0 c.stg) s = smSpec NW s (c.smOff NW s) m := by
  have := lookupSmemTile_smSpecs NW c.stg 0 0 s m h
  simp only [Nat.zero_add] at this
  rw [this, smOff]

end ECtx

/-! ## Registers, span writes, addresses -/

theorem hWriteSpan_eq (v : Fin 32 → Nat → BitVec 32) (base count : Nat)
    (vals : Fin 32 → Nat → BitVec 32) (l : Fin 32) (x : Nat) :
    hWriteSpan v base count vals l x = if base ≤ x ∧ x < base + count then vals l (x - base) else v l x := by
  split
  · rename_i hx
    obtain ⟨d, rfl⟩ : ∃ d, x = base + d := ⟨x - base, by omega⟩
    rw [hWriteSpan_in _ l (by omega)]; simp
  · rename_i hx
    rcases Nat.lt_or_ge x base with h | h
    · exact hWriteSpan_lt _ l h
    · exact hWriteSpan_ge _ l (by omega)

theorem tileRegBase_acc (id : Nat) (h : id < 28) : tileRegBase (TileReg.acc id 8) = 16 + 8 * id := by
  simp [tileRegBase, TileReg.acc, Nat.mod_eq_of_lt h]

theorem tileRegBase_vec (id d : Nat) (h : id < 40) : tileRegBase (TileReg.vec id d) = 8 + 4 * id := by
  simp [tileRegBase, TileReg.vec, Nat.mod_eq_of_lt h]

theorem addr_toNat (ptr : BitVec 64) (x : Nat) (h : ptr.toNat + x < 2 ^ 64) :
    (ptr + BitVec.ofNat 64 x).toNat = ptr.toNat + x := by
  rw [BitVec.toNat_add, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : x < 2 ^ 64),
    Nat.mod_eq_of_lt h]

theorem addr_ne (p1 p2 : BitVec 64) (x y : Nat) (h1 : p1.toNat + x < 2 ^ 64) (h2 : p2.toNat + y < 2 ^ 64)
    (hne : p1.toNat + x ≠ p2.toNat + y) : p1 + BitVec.ofNat 64 x ≠ p2 + BitVec.ofNat 64 y := by
  intro heq
  have := congrArg BitVec.toNat heq
  rw [addr_toNat _ _ h1, addr_toNat _ _ h2] at this
  exact hne this

/-! ## Parameter names -/

theorem pname_inj {i j : Nat} (h : pname i = pname j) : i = j := by
  have h1 := congrArg String.toList h
  simp only [pname, String.toList_ofList] at h1
  have h2 := congrArg List.length h1
  simp only [List.length_replicate] at h2
  omega

theorem pname_ne_sname (i k : Nat) : pname i ≠ sname k := by
  intro h
  have h1 := congrArg String.toList h
  simp only [pname, sname, String.toList_ofList, List.replicate_succ] at h1
  exact absurd (List.head_eq_of_cons_eq h1) (by decide)

theorem find_zipIdx_first {nm : String} : ∀ (l : List String) (k j : Nat), l[j]? = some nm →
    (∀ i, i < j → l[i]? ≠ some nm) →
    ((l.zipIdx k).find? (fun p => p.1 == nm)).map (·.2) = some (k + j)
  | [], _, _, h, _ => by simp at h
  | a :: l, k, 0, h, _ => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h
      simp [List.zipIdx_cons, List.find?_cons]
  | a :: l, k, j + 1, h, hne => by
      have ha : a ≠ nm := fun hh => hne 0 (by omega) (by simp [hh])
      rw [List.zipIdx_cons, List.find?_cons]
      have hb : ((a, k).1 == nm) = false := by simp [ha]
      rw [hb]
      simp only
      rw [find_zipIdx_first l (k + 1) j (by simpa using h) (fun i hi => by simpa using hne (i + 1) (by omega))]
      congr 1; omega

/-- The loop trip-count parameter `pname j` is found at index `j` of the parameter list. -/
theorem findParamIdx_u32Names (c : ECtx) (nS j : Nat) (hj : j < c.lins.length) :
    findParamIdx? (c.u32Names nS) (pname j) = some j := by
  unfold findParamIdx?
  have h := find_zipIdx_first (nm := pname j) (c.u32Names nS) 0 j
    (by rw [ECtx.u32Names, List.getElem?_append_left (by simp; omega), List.getElem?_map, List.getElem?_range hj]; rfl)
    (fun i hi he => by
      simp only [ECtx.u32Names, List.getElem?_append_left (by simp; omega : i < ((List.range c.lins.length).map pname).length),
        List.getElem?_map, List.getElem?_range (by omega : i < c.lins.length), Option.map_some,
        Option.some.injEq] at he
      exact absurd (pname_inj he) (by omega))
  simpa using h

end OpLean.TileLang
