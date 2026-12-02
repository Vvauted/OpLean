/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.TileIR
public import OpLean.Tile.VerifiedTileDsl
public import Mathlib.Tactic.FieldSimp

/-!
# Proof-Carrying Verified Rewrite Engine (`OpLean.Tile.VerifiedRewrite`)

Unifies high-level bug fixing (CEGR) and HBM/algebraic optimization under one abstraction:
every rule `rw : VerifiedTileRewrite` proves `denoteReal` equivalence on `ℝ` **once**, while
`applyEverywhere_sound` and `applyChain_sound` lift single-step soundness to arbitrary DAG depths
and arbitrary multi-step rewrite sequences (`applyChain`).
-/

@[expose] public section

namespace OpLean.Tile

open OpLean.Tile

-- ===========================================================================
-- 1. First-Class `VerifiedTileRewrite` & Compositional Soundness Combinators
-- ===========================================================================

structure VerifiedTileRewrite where
  name         : String
  targetBug?   : Option HlFailCode := none
  reducesCost  : Bool := false
  applyStep    : TileExpr → Option TileExpr
  denote_sound : ∀ env e e',
    applyStep e = some e' → e'.denoteReal env = e.denoteReal env

def applyOnce (rw : VerifiedTileRewrite) (e : TileExpr) : TileExpr :=
  (rw.applyStep e).getD e

theorem applyOnce_sound (rw : VerifiedTileRewrite) (env : TileRealEnv) (e : TileExpr) :
    (applyOnce rw e).denoteReal env = e.denoteReal env := by
  unfold applyOnce
  cases hs : rw.applyStep e with
  | none => rfl
  | some e' => exact rw.denote_sound env e e' hs

/-- Bottom-up rewrite pass over a `TileExpr` DAG, followed by `applyOnce rw` at the root. -/
def applyEverywhere (rw : VerifiedTileRewrite) (e : TileExpr) : TileExpr :=
  let sub :=
    match e with
    | .input .. | .scalarConst .. | .varRef .. => e
    | .broadcast a m => .broadcast (applyEverywhere rw a) m
    | .cast a fmt => .cast (applyEverywhere rw a) fmt
    | .unary op a => .unary op (applyEverywhere rw a)
    | .binary op l r => .binary op (applyEverywhere rw l) (applyEverywhere rw r)
    | .whereExpr c t f rt =>
        .whereExpr (applyEverywhere rw c) (applyEverywhere rw t) (applyEverywhere rw f) rt
    | .reduce k a kd => .reduce k (applyEverywhere rw a) kd
    | .scan k a => .scan k (applyEverywhere rw a)
    | .dot l r a fmt =>
        .dot (applyEverywhere rw l) (applyEverywhere rw r) (applyEverywhere rw a) fmt
    | .letBind vid rhs body =>
        .letBind vid (applyEverywhere rw rhs) (applyEverywhere rw body)
  applyOnce rw sub

theorem applyEverywhere_sound (rw : VerifiedTileRewrite) (env : TileRealEnv) (e : TileExpr) :
    (applyEverywhere rw e).denoteReal env = e.denoteReal env := by
  induction e generalizing env with
  | input _ _ _ _ _ => exact applyOnce_sound rw env _
  | scalarConst _ _ _ => exact applyOnce_sound rw env _
  | varRef _ => exact applyOnce_sound rw env _
  | broadcast a m iha =>
      simpa [applyEverywhere, TileExpr.denoteReal, iha env] using
        applyOnce_sound rw env (.broadcast (applyEverywhere rw a) m)
  | cast a fmt iha =>
      simpa [applyEverywhere, TileExpr.denoteReal, iha env] using
        applyOnce_sound rw env (.cast (applyEverywhere rw a) fmt)
  | unary op a iha =>
      have ha := iha env
      calc
        (applyEverywhere rw (.unary op a)).denoteReal env
            = (TileExpr.unary op (applyEverywhere rw a)).denoteReal env :=
              applyOnce_sound rw env _
        _   = (TileExpr.unary op a).denoteReal env := by
              simp [TileExpr.denoteReal, ha]
  | binary op l r ihl ihr =>
      have hl := ihl env
      have hr := ihr env
      calc
        (applyEverywhere rw (.binary op l r)).denoteReal env
            = (TileExpr.binary op (applyEverywhere rw l) (applyEverywhere rw r)).denoteReal env :=
              applyOnce_sound rw env _
        _   = (TileExpr.binary op l r).denoteReal env := by
              simp [TileExpr.denoteReal, hl, hr]
  | whereExpr c t f rt ihc iht ihf =>
      have hc := ihc env
      have ht := iht env
      have hf := ihf env
      calc
        (applyEverywhere rw (.whereExpr c t f rt)).denoteReal env
            = (TileExpr.whereExpr (applyEverywhere rw c) (applyEverywhere rw t) (applyEverywhere rw f) rt).denoteReal env :=
              applyOnce_sound rw env _
        _   = (TileExpr.whereExpr c t f rt).denoteReal env := by
              cases rt <;> simp [TileExpr.denoteReal, hc, ht, hf]
  | reduce k a kd iha =>
      have ha := iha env
      calc
        (applyEverywhere rw (.reduce k a kd)).denoteReal env
            = (TileExpr.reduce k (applyEverywhere rw a) kd).denoteReal env :=
              applyOnce_sound rw env _
        _   = (TileExpr.reduce k a kd).denoteReal env := by
              cases k <;> simp [TileExpr.denoteReal, ha]
  | scan k a iha =>
      have ha := iha env
      calc
        (applyEverywhere rw (.scan k a)).denoteReal env
            = (TileExpr.scan k (applyEverywhere rw a)).denoteReal env :=
              applyOnce_sound rw env _
        _   = (TileExpr.scan k a).denoteReal env := by
              cases k <;> simp [TileExpr.denoteReal, ha]
  | dot l r a fmt ihl ihr iha =>
      have hl := ihl env
      have hr := ihr env
      have ha := iha env
      calc
        (applyEverywhere rw (.dot l r a fmt)).denoteReal env
            = (TileExpr.dot (applyEverywhere rw l) (applyEverywhere rw r) (applyEverywhere rw a) fmt).denoteReal env :=
              applyOnce_sound rw env _
        _   = (TileExpr.dot l r a fmt).denoteReal env := by
              simp [TileExpr.denoteReal, hl, hr, ha]
  | letBind vid rhs body ihr ihb =>
      have hr := ihr env
      have hb := ihb (env.bindVar vid ((applyEverywhere rw rhs).denoteReal env))
      calc
        (applyEverywhere rw (.letBind vid rhs body)).denoteReal env
            = (TileExpr.letBind vid (applyEverywhere rw rhs) (applyEverywhere rw body)).denoteReal env :=
              applyOnce_sound rw env _
        _   = (TileExpr.letBind vid rhs body).denoteReal env := by
              simp only [TileExpr.denoteReal] at hb ⊢
              rw [hb, hr]

def applyChain (chain : List VerifiedTileRewrite) (e : TileExpr) : TileExpr :=
  chain.foldl (fun acc rw => applyEverywhere rw acc) e

theorem applyChain_sound (chain : List VerifiedTileRewrite) (env : TileRealEnv) (e : TileExpr) :
    (applyChain chain e).denoteReal env = e.denoteReal env := by
  induction chain generalizing e with
  | nil => rfl
  | cons rw rest ih =>
      unfold applyChain
      dsimp only [List.foldl]
      change (applyChain rest (applyEverywhere rw e)).denoteReal env = e.denoteReal env
      rw [ih (applyEverywhere rw e), applyEverywhere_sound rw env e]

-- ===========================================================================
-- 2. Variable Freshness, Closedness & CSE Substitution Lemmas
-- ===========================================================================

def TileExpr.closed : TileExpr → Bool
  | .varRef _ => false
  | .letBind _ _ _ => false
  | .input .. | .scalarConst .. => true
  | .broadcast a _ | .cast a _ | .unary _ a | .reduce _ a _ | .scan _ a => a.closed
  | .binary _ l r => l.closed && r.closed
  | .whereExpr c t f _ => c.closed && t.closed && f.closed
  | .dot l r a _ => l.closed && r.closed && a.closed

private theorem denoteReal_vars_ext (e : TileExpr) (n : ℕ) (hn : 0 < n) (ts : Nat → Fin n → ℝ)
    (ps : Nat → ℝ) (vs1 vs2 : Nat → Fin n → ℝ) (h : vs1 = vs2) :
    e.denoteReal ⟨n, hn, ts, ps, vs1⟩ = e.denoteReal ⟨n, hn, ts, ps, vs2⟩ := by
  subst h; rfl

private theorem denoteReal_bindVar_fn (e : TileExpr) (env : TileRealEnv) (vid : Nat)
    {v1 v2 : Fin env.n → ℝ} (hv : v1 = v2) :
    e.denoteReal (env.bindVar vid v1) = e.denoteReal (env.bindVar vid v2) := by
  subst hv; rfl

private theorem denoteReal_bindVar_self_eq (body : TileExpr) (env : TileRealEnv) (v : Nat)
    (val1 val2 : Fin env.n → ℝ) :
    body.denoteReal ((env.bindVar v val1).bindVar v val2) =
      body.denoteReal (env.bindVar v val2) := by
  cases env with
  | mk n hn ts ps vs =>
      apply denoteReal_vars_ext
      funext k
      by_cases hk : (k == v) = true <;> simp [TileRealEnv.bindVar, hk]

private theorem denoteReal_bindVar_comm (body : TileExpr) (env : TileRealEnv) {v1 v2 : Nat}
    (hne : v1 ≠ v2) (val1 val2 : Fin env.n → ℝ) :
    body.denoteReal ((env.bindVar v1 val1).bindVar v2 val2) =
      body.denoteReal ((env.bindVar v2 val2).bindVar v1 val1) := by
  cases env with
  | mk n hn ts ps vs =>
      apply denoteReal_vars_ext
      funext k
      by_cases hk1 : (k == v1) = true <;> by_cases hk2 : (k == v2) = true
      · exfalso
        exact hne ((eq_of_beq hk1).symm.trans (eq_of_beq hk2))
      · simp [TileRealEnv.bindVar, hk1, hk2]
      · simp [TileRealEnv.bindVar, hk1, hk2]
      · simp [TileRealEnv.bindVar, hk1, hk2]

private theorem denoteReal_bindVar_unused_aux (e : TileExpr) (vid : Nat) :
    ∀ (env : TileRealEnv) (val : Fin env.n → ℝ),
      e.usesVar vid = false →
      e.denoteReal (env.bindVar vid val) = e.denoteReal env := by
  induction e with
  | input _ _ _ _ _ =>
      intro env val _; rfl
  | scalarConst _ _ _ =>
      intro env val _; rfl
  | varRef v =>
      intro env val hnu
      unfold TileExpr.usesVar at hnu
      have hne : (v == vid) = false := hnu
      simp [TileExpr.denoteReal, TileRealEnv.bindVar, hne]
  | broadcast a _ iha =>
      intro env val hnu; exact iha env val hnu
  | cast a _ iha =>
      intro env val hnu; exact iha env val hnu
  | unary op a iha =>
      intro env val hnu
      have ha := iha env val hnu
      simp only [TileExpr.denoteReal, ha]; rfl
  | binary op l r ihl ihr =>
      intro env val hnu
      unfold TileExpr.usesVar at hnu
      rw [Bool.or_eq_false_iff] at hnu
      have hl := ihl env val hnu.1
      have hr := ihr env val hnu.2
      simp only [TileExpr.denoteReal, hl, hr]; rfl
  | whereExpr c t f rt ihc iht ihf =>
      intro env val hnu
      unfold TileExpr.usesVar at hnu
      rw [Bool.or_eq_false_iff, Bool.or_eq_false_iff] at hnu
      have hc := ihc env val hnu.1.1
      have ht := iht env val hnu.1.2
      have hf := ihf env val hnu.2
      cases rt <;> (simp only [TileExpr.denoteReal, hc, ht, hf]; rfl)
  | reduce k a kd iha =>
      intro env val hnu
      have ha := iha env val hnu
      cases k <;> (simp only [TileExpr.denoteReal, ha]; rfl)
  | scan k a iha =>
      intro env val hnu
      have ha := iha env val hnu
      cases k <;> (simp only [TileExpr.denoteReal, ha]; rfl)
  | dot l r a fmt ihl ihr iha =>
      intro env val hnu
      unfold TileExpr.usesVar at hnu
      rw [Bool.or_eq_false_iff, Bool.or_eq_false_iff] at hnu
      have hl := ihl env val hnu.1.1
      have hr := ihr env val hnu.1.2
      have ha := iha env val hnu.2
      simp only [TileExpr.denoteReal, hl, hr, ha]; rfl
  | letBind v rhs body ihr ihb =>
      intro env val hnu
      unfold TileExpr.usesVar at hnu
      rw [Bool.or_eq_false_iff] at hnu
      have hr : rhs.denoteReal (env.bindVar vid val) = rhs.denoteReal env := ihr env val hnu.1
      simp only [TileExpr.denoteReal]
      have hcongr : body.denoteReal ((env.bindVar vid val).bindVar v (rhs.denoteReal (env.bindVar vid val))) =
          body.denoteReal ((env.bindVar vid val).bindVar v (rhs.denoteReal env)) := by
        cases env with
        | mk n hn ts ps vs =>
            have hSub : (rhs.denoteReal (TileRealEnv.bindVar ⟨n, hn, ts, ps, vs⟩ vid val)) =
                rhs.denoteReal ⟨n, hn, ts, ps, vs⟩ := hr
            rw [hSub]
      rw [hcongr]
      by_cases heq : (v == vid) = true
      · have hveq : v = vid := eq_of_beq heq
        subst hveq
        exact denoteReal_bindVar_self_eq body env v val (rhs.denoteReal env)
      · have hne : (v == vid) = false := Bool.eq_false_iff.mpr heq
        have hbNot : body.usesVar vid = false := by
          simpa [hne] using hnu.2
        have hneProp : vid ≠ v := fun h => heq (by subst h; simp)
        rw [denoteReal_bindVar_comm body env hneProp val (rhs.denoteReal env)]
        exact ihb (env.bindVar v (rhs.denoteReal env)) val hbNot

theorem denoteReal_bindVar_unused (env : TileRealEnv) (vid : Nat) (val : Fin env.n → ℝ) (e : TileExpr)
    (hnu : e.usesVar vid = false) :
    e.denoteReal (env.bindVar vid val) = e.denoteReal env :=
  denoteReal_bindVar_unused_aux e vid env val hnu

theorem denoteReal_closed_bindVar (env : TileRealEnv) (vid : Nat) (val : Fin env.n → ℝ) (e : TileExpr)
    (hc : e.closed = true) :
    e.denoteReal (env.bindVar vid val) = e.denoteReal env := by
  apply denoteReal_bindVar_unused
  induction e with
  | varRef _ => cases hc
  | letBind _ _ _ => cases hc
  | input _ _ _ _ _ => rfl
  | scalarConst _ _ _ => rfl
  | broadcast a _ iha => exact iha hc
  | cast a _ iha => exact iha hc
  | unary _ a iha => exact iha hc
  | reduce _ a _ iha => exact iha hc
  | scan _ a iha => exact iha hc
  | binary _ l r ihl ihr =>
      simp only [TileExpr.closed, Bool.and_eq_true] at hc
      simp [TileExpr.usesVar, ihl hc.1, ihr hc.2]
  | whereExpr c t f _ ihc iht ihf =>
      simp only [TileExpr.closed, Bool.and_eq_true] at hc
      simp [TileExpr.usesVar, ihc hc.1.1, iht hc.1.2, ihf hc.2]
  | dot l r a _ ihl ihr iha =>
      simp only [TileExpr.closed, Bool.and_eq_true] at hc
      simp [TileExpr.usesVar, ihl hc.1.1, ihr hc.1.2, iha hc.2]

private theorem maxVarId_lt_not_usesVar (ex : TileExpr) (k : Nat) (hk : ex.maxVarId < k) :
    ex.usesVar k = false := by
  induction ex with
  | input _ _ _ _ _ => rfl
  | scalarConst _ _ _ => rfl
  | varRef v =>
      simp only [TileExpr.maxVarId] at hk
      have hne : (v == k) = false := Bool.eq_false_iff.mpr (fun h => Nat.ne_of_lt hk (eq_of_beq h))
      simp [TileExpr.usesVar, hne]
  | broadcast a _ iha => exact iha hk
  | cast a _ iha => exact iha hk
  | unary _ a iha => exact iha hk
  | reduce _ a _ iha => exact iha hk
  | scan _ a iha => exact iha hk
  | binary _ a b iha ihb =>
      simp only [TileExpr.maxVarId] at hk
      have ha := iha (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk)
      have hb := ihb (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk)
      simp [TileExpr.usesVar, ha, hb]
  | whereExpr c t f _ ihc iht ihf =>
      simp only [TileExpr.maxVarId] at hk
      have hc := ihc (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk)
      have htf := Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk
      have ht := iht (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) htf)
      have hf := ihf (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) htf)
      simp [TileExpr.usesVar, hc, ht, hf]
  | dot l r a _ ihl ihr iha =>
      simp only [TileExpr.maxVarId] at hk
      have hl := ihl (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk)
      have hra := Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk
      have hr := ihr (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hra)
      have ha := iha (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hra)
      simp [TileExpr.usesVar, hl, hr, ha]
  | letBind v r b ihr ihb =>
      simp only [TileExpr.maxVarId] at hk
      have hv : (v == k) = false := Bool.eq_false_iff.mpr (fun h =>
        Nat.ne_of_lt (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk) (eq_of_beq h))
      have hrb := Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk
      have hr := ihr (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hrb)
      have hb := ihb (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hrb)
      simp [TileExpr.usesVar, hr, hv, hb]

private theorem not_mentionsVar_gt_maxVarId (e : TileExpr) (k : Nat) (hk : e.maxVarId < k) :
    e.mentionsVar k = false := by
  induction e with
  | input _ _ _ _ _ => rfl
  | scalarConst _ _ _ => rfl
  | varRef v =>
      simp only [TileExpr.maxVarId] at hk
      have hne : (v == k) = false := Bool.eq_false_iff.mpr (fun h => Nat.ne_of_lt hk (eq_of_beq h))
      simp [TileExpr.mentionsVar, hne]
  | broadcast a _ iha => exact iha hk
  | cast a _ iha => exact iha hk
  | unary _ a iha => exact iha hk
  | reduce _ a _ iha => exact iha hk
  | scan _ a iha => exact iha hk
  | binary _ l r ihl ihr =>
      simp only [TileExpr.maxVarId] at hk
      have hl := ihl (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk)
      have hr := ihr (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk)
      simp [TileExpr.mentionsVar, hl, hr]
  | whereExpr c t f _ ihc iht ihf =>
      simp only [TileExpr.maxVarId] at hk
      have hc := ihc (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk)
      have htf := Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk
      have ht := iht (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) htf)
      have hf := ihf (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) htf)
      simp [TileExpr.mentionsVar, hc, ht, hf]
  | dot l r a _ ihl ihr iha =>
      simp only [TileExpr.maxVarId] at hk
      have hl := ihl (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk)
      have hra := Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk
      have hr := ihr (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hra)
      have ha := iha (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hra)
      simp [TileExpr.mentionsVar, hl, hr, ha]
  | letBind v r b ihr ihb =>
      simp only [TileExpr.maxVarId] at hk
      have hv : (v == k) = false := Bool.eq_false_iff.mpr (fun h =>
        Nat.ne_of_lt (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hk) (eq_of_beq h))
      have hrb := Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hk
      have hr := ihr (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hrb)
      have hb := ihb (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hrb)
      simp [TileExpr.mentionsVar, hv, hr, hb]

def replaceClosedSub (sub : TileExpr) (freshId : Nat) (e : TileExpr) : TileExpr :=
  if e == sub then .varRef freshId
  else
    match e with
    | .input .. | .scalarConst .. | .varRef .. => e
    | .broadcast a m => .broadcast (replaceClosedSub sub freshId a) m
    | .cast a fmt => .cast (replaceClosedSub sub freshId a) fmt
    | .unary op a => .unary op (replaceClosedSub sub freshId a)
    | .binary op l r => .binary op (replaceClosedSub sub freshId l) (replaceClosedSub sub freshId r)
    | .whereExpr c t f rt =>
        .whereExpr (replaceClosedSub sub freshId c) (replaceClosedSub sub freshId t) (replaceClosedSub sub freshId f) rt
    | .reduce k a kd => .reduce k (replaceClosedSub sub freshId a) kd
    | .scan k a => .scan k (replaceClosedSub sub freshId a)
    | .dot l r a fmt =>
        .dot (replaceClosedSub sub freshId l) (replaceClosedSub sub freshId r) (replaceClosedSub sub freshId a) fmt
    | .letBind vid rhs body =>
        .letBind vid (replaceClosedSub sub freshId rhs) (replaceClosedSub sub freshId body)

theorem replaceClosedSub_sound (sub : TileExpr) (hclosed : sub.closed = true) (freshId : Nat) :
    ∀ (env : TileRealEnv) (e : TileExpr),
      e.mentionsVar freshId = false →
      (replaceClosedSub sub freshId e).denoteReal (env.bindVar freshId (sub.denoteReal env)) =
        e.denoteReal env := by
  intro env e hnm
  induction e generalizing env with
  | input tid fmt hm pad am =>
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.input tid fmt hm pad am = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · rfl
  | scalarConst v fmt ph =>
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.scalarConst v fmt ph = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · rfl
  | varRef v =>
      unfold TileExpr.mentionsVar at hnm
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.varRef v = sub := eq_of_beq heq
        subst h; cases hclosed
      · simp [TileExpr.denoteReal, TileRealEnv.bindVar, hnm]
  | broadcast a m iha =>
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.broadcast a m = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · exact iha env hnm
  | cast a fmt iha =>
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.cast a fmt = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · exact iha env hnm
  | unary op a iha =>
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.unary op a = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · have ha := iha env hnm
        simp only [TileExpr.denoteReal, ha]; rfl
  | binary op l r ihl ihr =>
      unfold TileExpr.mentionsVar at hnm
      rw [Bool.or_eq_false_iff] at hnm
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.binary op l r = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · have hl := ihl env hnm.1
        have hr := ihr env hnm.2
        simp only [TileExpr.denoteReal, hl, hr]; rfl
  | whereExpr c t f rt ihc iht ihf =>
      unfold TileExpr.mentionsVar at hnm
      rw [Bool.or_eq_false_iff, Bool.or_eq_false_iff] at hnm
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.whereExpr c t f rt = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · have hc := ihc env hnm.1.1
        have ht := iht env hnm.1.2
        have hf := ihf env hnm.2
        cases rt <;> (simp only [TileExpr.denoteReal, hc, ht, hf]; rfl)
  | reduce k a kd iha =>
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.reduce k a kd = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · have ha := iha env hnm
        cases k <;> (simp only [TileExpr.denoteReal, ha]; rfl)
  | scan k a iha =>
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.scan k a = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · have ha := iha env hnm
        cases k <;> (simp only [TileExpr.denoteReal, ha]; rfl)
  | dot l r a fmt ihl ihr iha =>
      unfold TileExpr.mentionsVar at hnm
      rw [Bool.or_eq_false_iff, Bool.or_eq_false_iff] at hnm
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.dot l r a fmt = sub := eq_of_beq heq
        rw [h]; simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · have hl := ihl env hnm.1.1
        have hr := ihr env hnm.1.2
        have ha := iha env hnm.2
        simp only [TileExpr.denoteReal, hl, hr, ha]; rfl
  | letBind vid rhs body ihr ihb =>
      unfold TileExpr.mentionsVar at hnm
      rw [Bool.or_eq_false_iff, Bool.or_eq_false_iff] at hnm
      have hne : (vid == freshId) = false := hnm.1.1
      have hneProp : vid ≠ freshId := fun h => by subst h; simp at hne
      unfold replaceClosedSub
      split
      · rename_i heq
        have h : TileExpr.letBind vid rhs body = sub := eq_of_beq heq
        subst h; cases hclosed
      · simp only [TileExpr.denoteReal]
        have hr := ihr env hnm.1.2
        rw [hr]
        have hb := ihb (env.bindVar vid (rhs.denoteReal env)) hnm.2
        have hsubC : sub.denoteReal (env.bindVar vid (rhs.denoteReal env)) = sub.denoteReal env :=
          denoteReal_closed_bindVar env vid (rhs.denoteReal env) sub hclosed
        rw [denoteReal_bindVar_comm _ env hneProp.symm (sub.denoteReal env) (rhs.denoteReal env)]
        rw [denoteReal_bindVar_fn (replaceClosedSub sub freshId body) (env.bindVar vid (rhs.denoteReal env)) freshId hsubC.symm]
        exact hb

-- ===========================================================================
-- 3. Algebraic Helpers for Rules 1–3 on Exact `ℝ`
-- ===========================================================================

private theorem real_noncausal_lse_eq_online {n : ℕ} (hn : 0 < n) (f : Fin n → ℝ) (i : Fin n) :
    Finset.univ.sup' (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩) f +
      Real.log (∑ j ∈ Finset.univ.filter (fun j : Fin n => j.val ≤ i.val),
        Real.exp (f j - Finset.univ.sup' (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩) f)) =
      Real.log (∑ j ∈ Finset.univ.filter (fun j : Fin n => j.val ≤ i.val), Real.exp (f j)) := by
  let hne : (Finset.univ : Finset (Fin n)).Nonempty := Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩
  let m : ℝ := Finset.univ.sup' hne f
  let S : Finset (Fin n) := Finset.univ.filter (fun j : Fin n => j.val ≤ i.val)
  have hiMem : i ∈ S := by simp [S]
  have hsNe : S.Nonempty := ⟨i, hiMem⟩
  exact onlineLse_eval_eq_exact S hsNe f ⟨m, ∑ j ∈ S, Real.exp (f j - m)⟩ rfl

private theorem real_suffix_sub_eq_reverse_scan {n : ℕ} (f : Fin n → ℝ) (i : Fin n) :
    (∑ j : Fin n, f j) - (∑ j ∈ Finset.univ.filter (fun j : Fin n => j.val ≤ i.val), f j) + f i =
      ∑ j ∈ Finset.univ.filter (fun j : Fin n => i.val ≤ j.val), f j := by
  let S_le := Finset.univ.filter (fun j : Fin n => j.val ≤ i.val)
  let S_gt := Finset.univ.filter (fun j : Fin n => i.val < j.val)
  let S_ge := Finset.univ.filter (fun j : Fin n => i.val ≤ j.val)
  have hpart : (∑ j ∈ S_le, f j) + (∑ j ∈ S_gt, f j) = ∑ j : Fin n, f j := by
    have hEq : (Finset.univ.filter (fun j : Fin n => ¬(j.val ≤ i.val))) = S_gt := by
      ext j; simp [S_gt]
    have hsum := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin n))
      (fun j : Fin n => j.val ≤ i.val) f
    rw [hEq] at hsum
    exact hsum
  have hsub : (∑ j : Fin n, f j) - (∑ j ∈ S_le, f j) = ∑ j ∈ S_gt, f j := by
    rw [← hpart]; ring
  have hge : S_ge = insert i S_gt := by
    ext j
    simp only [S_ge, S_gt, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    constructor
    · intro hle
      rcases Nat.eq_or_lt_of_le hle with heq | hlt
      · left; exact Fin.ext heq.symm
      · right; exact hlt
    · intro hm
      rcases hm with rfl | hgt
      · exact le_rfl
      · exact le_of_lt hgt
  have hnotMem : i ∉ S_gt := by simp [S_gt]
  change (∑ j : Fin n, f j) - (∑ j ∈ S_le, f j) + f i = ∑ j ∈ S_ge, f j
  rw [hsub, hge, Finset.sum_insert hnotMem]
  ring

private theorem real_naive_var_eq_centered_var {n : ℕ} (hn : 0 < n) (f : Fin n → ℝ) :
    let m : ℝ := (∑ j : Fin n, f j) / (n : ℝ)
    let c := fun j : Fin n => f j - m
    (∑ j : Fin n, f j * f j) / (n : ℝ) - m * m =
      max ((∑ j : Fin n, c j * c j) / (n : ℝ)) 0 := by
  intro m c
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hnonneg : 0 ≤ (∑ j : Fin n, c j * c j) / (n : ℝ) := by
    apply div_nonneg _ (Nat.cast_nonneg n)
    exact Finset.sum_nonneg fun j _ => mul_self_nonneg (c j)
  rw [max_eq_left hnonneg]
  have hsumC : ∑ j : Fin n, c j * c j =
      (∑ j : Fin n, f j * f j) - 2 * m * (∑ j : Fin n, f j) + (n : ℝ) * (m * m) := by
    have hpt : ∀ j : Fin n, c j * c j = f j * f j + (-(2 * m * f j) + m * m) := by
      intro j; dsimp only [c]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  rw [hsumC]
  dsimp only [m]
  field_simp
  ring

-- ===========================================================================
-- 4. Eight Core Formally Proved `VerifiedTileRewrite` Rules
-- ===========================================================================

def matchMeanExpr? : TileExpr → Option TileExpr
  | .binary .div (.reduce .sum x _) (.scalarConst .sliceLen _ _) => some x
  | .binary .mul (.reduce .sum x _) (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _)) => some x
  | .binary .mul (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _)) (.reduce .sum x _) => some x
  | _ => none

private theorem matchMeanExpr_denote (env : TileRealEnv) {e x : TileExpr}
    (hm : matchMeanExpr? e = some x) :
    e.denoteReal env = fun _ => (∑ j : Fin env.n, x.denoteReal env j) / (env.n : ℝ) := by
  funext i
  match e with
  | .binary .div (.reduce .sum x1 _) (.scalarConst .sliceLen _ _) =>
      simp only [matchMeanExpr?, Option.some.injEq] at hm
      subst hm
      simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
  | .binary .mul (.reduce .sum x1 _) (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _)) =>
      simp only [matchMeanExpr?, Option.some.injEq] at hm
      subst hm
      simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
      ring
  | .binary .mul (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _)) (.reduce .sum x1 _) =>
      simp only [matchMeanExpr?, Option.some.injEq] at hm
      subst hm
      simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
      ring

def matchMeanSqExpr? : TileExpr → Option TileExpr
  | .binary .div (.reduce .sum (.binary .mul x1 x2) _) (.scalarConst .sliceLen _ _) =>
      if x1 == x2 then some x1 else none
  | .binary .mul (.reduce .sum (.binary .mul x1 x2) _)
      (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _)) =>
      if x1 == x2 then some x1 else none
  | .binary .mul (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _))
      (.reduce .sum (.binary .mul x1 x2) _) =>
      if x1 == x2 then some x1 else none
  | _ => none

private theorem matchMeanSqExpr_denote (env : TileRealEnv) {e x : TileExpr}
    (hm : matchMeanSqExpr? e = some x) :
    e.denoteReal env = fun _ => (∑ j : Fin env.n, x.denoteReal env j * x.denoteReal env j) / (env.n : ℝ) := by
  funext i
  match e with
  | .binary .div (.reduce .sum (.binary .mul x1 x2) _) (.scalarConst .sliceLen _ _) =>
      simp only [matchMeanSqExpr?, beq_iff_eq] at hm
      split at hm
      · rename_i heq; subst heq; injection hm with hx; subst hx
        simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
      · contradiction
  | .binary .mul (.reduce .sum (.binary .mul x1 x2) _)
      (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _)) =>
      simp only [matchMeanSqExpr?, beq_iff_eq] at hm
      split at hm
      · rename_i heq; subst heq; injection hm with hx; subst hx
        simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
        ring
      · contradiction
  | .binary .mul (.binary .div (.scalarConst (.rat 1 1) _ _) (.scalarConst .sliceLen _ _))
      (.reduce .sum (.binary .mul x1 x2) _) =>
      simp only [matchMeanSqExpr?, beq_iff_eq] at hm
      split at hm
      · rename_i heq; subst heq; injection hm with hx; subst hx
        simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
        ring
      · contradiction

def matchMaxExpr? : TileExpr → Option TileExpr
  | .reduce .max x _ => some x
  | _ => none

private theorem matchMaxExpr_eq {e x : TileExpr} (hm : matchMaxExpr? e = some x) :
    ∃ kd, e = .reduce .max x kd := by
  cases e with
  | reduce k a kd =>
      cases k <;> simp only [matchMaxExpr?] at hm
      · contradiction
      · injection hm with h; subst h; exact ⟨kd, rfl⟩
      all_goals contradiction
  | _ => simp [matchMaxExpr?] at hm

private theorem matchMaxExpr_denote (env : TileRealEnv) {e x : TileExpr}
    (hm : matchMaxExpr? e = some x) :
    e.denoteReal env = fun _ => Finset.univ.sup' (Finset.univ_nonempty_iff.mpr ⟨⟨0, env.hn⟩⟩) (x.denoteReal env) := by
  obtain ⟨kd, rfl⟩ := matchMaxExpr_eq hm
  rfl

def matchExpCumLog? : TileExpr → Option (TileExpr × TileExpr)
  | .unary .log (.scan .cumsumFwd (.unary .exp (.binary .sub x s))) => some (x, s)
  | _ => none

private theorem matchExpCumLog_denote (env : TileRealEnv) {e x s : TileExpr}
    (hm : matchExpCumLog? e = some (x, s)) :
    e.denoteReal env = fun i =>
      Real.log (∑ j ∈ Finset.univ.filter (fun j : Fin env.n => j.val ≤ i.val),
        Real.exp (x.denoteReal env j - s.denoteReal env j)) := by
  match e with
  | .unary .log (.scan .cumsumFwd (.unary .exp (.binary .sub x1 s1))) =>
      simp only [matchExpCumLog?, Option.some.injEq, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl⟩
      rfl

private theorem matchExpCumLog_none_of_max {l x : TileExpr} (hm : matchMaxExpr? l = some x) :
    matchExpCumLog? l = none := by
  obtain ⟨kd, rfl⟩ := matchMaxExpr_eq hm; rfl

/-- Rule 1 step: `max(x) + log(cumsumFwd(exp(x - max(x))))` -> `scan .causalOnlineLse x`. -/
def stepNonCausalLse : TileExpr → Option TileExpr
  | .binary .add l r =>
      match matchMaxExpr? l, matchExpCumLog? r with
      | some x1, some (x2, mSub) =>
          match matchMaxExpr? mSub with
          | some x3 => if x1 == x2 && x1 == x3 then some (.scan .causalOnlineLse x1) else none
          | none => none
      | _, _ =>
          match matchExpCumLog? l, matchMaxExpr? r with
          | some (x2, mSub), some x1 =>
              match matchMaxExpr? mSub with
              | some x3 => if x1 == x2 && x1 == x3 then some (.scan .causalOnlineLse x1) else none
              | none => none
          | _, _ => none
  | .letBind m (.reduce .max x1 _) (.binary .add (.varRef m1) rBody) =>
      match matchExpCumLog? rBody with
      | some (x2, .varRef m2) =>
          if m1 == m && m2 == m && !x1.usesVar m && x1 == x2 then
            some (.scan .causalOnlineLse x1)
          else none
      | _ => none
  | _ => none

/-- **Rule 1 (`rw_noncausal_lse_to_online_scan`)**:
Rewrites `max(x) + log(cumsumFwd(exp(x - max(x))))` into `scan .causalOnlineLse x`,
fixing `HL_NONCAUSAL_SCAN_UNDERFLOW`. -/
def rw_noncausal_lse_to_online_scan : VerifiedTileRewrite where
  name := "rw_noncausal_lse_to_online_scan"
  targetBug? := some .nonCausalScanUnderflow
  reducesCost := true
  applyStep := stepNonCausalLse
  denote_sound := by
    intro env e e' h
    cases env with
    | mk n hn ts ps vs =>
        let env0 : TileRealEnv := ⟨n, hn, ts, ps, vs⟩
        rcases e with _ | _ | _ | _ | _ | ⟨op, l, r⟩ | _ | _ | _ | _ | ⟨m, rhs, body⟩ | _ <;>
          try (simp [stepNonCausalLse] at h; done)
        · cases op <;> try (simp [stepNonCausalLse] at h; done)
          cases hl : matchMaxExpr? l with
          | some x1 =>
              cases hr : matchExpCumLog? r with
              | some p =>
                  rcases p with ⟨x2, mSub⟩
                  cases hm : matchMaxExpr? mSub with
                  | none => simp [stepNonCausalLse, hl, hr, hm] at h
                  | some x3 =>
                      simp only [stepNonCausalLse, hl, hr, hm, Bool.and_eq_true, beq_iff_eq] at h
                      split at h
                      · rename_i heq; rcases heq with ⟨rfl, rfl⟩
                        injection h with he'; subst he'
                        funext i
                        dsimp only [TileExpr.denoteReal, MathBinOp.evalReal]
                        rw [matchMaxExpr_denote env0 hl, matchExpCumLog_denote env0 hr, matchMaxExpr_denote env0 hm]
                        exact (real_noncausal_lse_eq_online hn (x1.denoteReal env0) i).symm
                      · contradiction
              | none =>
                  have hlNone := matchExpCumLog_none_of_max hl
                  simp [stepNonCausalLse, hl, hr, hlNone] at h
          | none =>
              cases hl2 : matchExpCumLog? l with
              | none => simp [stepNonCausalLse, hl, hl2] at h
              | some p =>
                  rcases p with ⟨x2, mSub⟩
                  cases hr2 : matchMaxExpr? r with
                  | none => simp [stepNonCausalLse, hl, hl2, hr2] at h
                  | some x1 =>
                      cases hm : matchMaxExpr? mSub with
                      | none => simp [stepNonCausalLse, hl, hl2, hr2, hm] at h
                      | some x3 =>
                          simp only [stepNonCausalLse, hl, hl2, hr2, hm, Bool.and_eq_true, beq_iff_eq] at h
                          split at h
                          · rename_i heq; rcases heq with ⟨rfl, rfl⟩
                            injection h with he'; subst he'
                            funext i
                            dsimp only [TileExpr.denoteReal, MathBinOp.evalReal]
                            rw [matchExpCumLog_denote env0 hl2, matchMaxExpr_denote env0 hr2, matchMaxExpr_denote env0 hm]
                            dsimp only
                            rw [add_comm]
                            exact (real_noncausal_lse_eq_online hn (x1.denoteReal env0) i).symm
                          · contradiction
        · rcases rhs with _ | _ | _ | _ | _ | _ | _ | ⟨kr, x1, _⟩ | _ | _ | _ | _ <;>
            try (simp [stepNonCausalLse] at h; done)
          cases kr <;> try (simp [stepNonCausalLse] at h; done)
          rcases body with _ | _ | _ | _ | _ | ⟨opA, bL, rBody⟩ | _ | _ | _ | _ | _ | _ <;>
            try (simp [stepNonCausalLse] at h; done)
          cases opA <;> try (simp [stepNonCausalLse] at h; done)
          rcases bL with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | m1 <;>
            try (simp [stepNonCausalLse] at h; done)
          cases hr : matchExpCumLog? rBody with
          | none => simp [stepNonCausalLse, hr] at h
          | some p =>
              rcases p with ⟨x2, mRef⟩
              cases mRef with
              | varRef m2 =>
                  simp only [stepNonCausalLse, hr, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at h
                  split at h
                  · rename_i heq; rcases heq with ⟨⟨⟨rfl, rfl⟩, hnu⟩, rfl⟩
                    injection h with he'; subst he'
                    have hne : (Finset.univ : Finset (Fin n)).Nonempty :=
                      Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩
                    let valM : Fin n → ℝ := fun _ => Finset.univ.sup' hne (x1.denoteReal env0)
                    have hx1 := denoteReal_bindVar_unused env0 m2 valM x1 hnu
                    funext i
                    dsimp only [TileExpr.denoteReal, MathBinOp.evalReal]
                    change Real.log _ = (env0.bindVar m2 valM).vars m2 i + (rBody.denoteReal (env0.bindVar m2 valM)) i
                    rw [matchExpCumLog_denote (env0.bindVar m2 valM) hr]
                    have hx1Struct :
                        TileExpr.denoteReal ⟨env0.n, env0.hn, env0.tensors, env0.params,
                          fun k => if (k == m2) = true then valM else env0.vars k⟩ x1 =
                        TileExpr.denoteReal env0 x1 := hx1
                    simp only [TileExpr.denoteReal, TileRealEnv.bindVar, beq_self_eq_true, ↓reduceIte, hx1Struct]
                    exact (real_noncausal_lse_eq_online hn (x1.denoteReal env0) i).symm
                  · contradiction
              | _ => simp [stepNonCausalLse, hr] at h

def matchSubSumCumsum? : TileExpr → Option TileExpr
  | .binary .sub (.reduce .sum x1 _) (.scan .cumsumFwd x2) =>
      if x1 == x2 then some x1 else none
  | _ => none

private theorem matchSubSumCumsum_denote (env : TileRealEnv) {e x : TileExpr}
    (hm : matchSubSumCumsum? e = some x) :
    e.denoteReal env = fun i =>
      (∑ j : Fin env.n, x.denoteReal env j) -
        ∑ j ∈ Finset.univ.filter (fun j : Fin env.n => j.val ≤ i.val), x.denoteReal env j := by
  match e with
  | .binary .sub (.reduce .sum x1 _) (.scan .cumsumFwd x2) =>
      simp only [matchSubSumCumsum?, beq_iff_eq] at hm
      split at hm
      · rename_i heq; subst heq; injection hm with hx; subst hx; rfl
      · contradiction

/-- Rule 2 step: `(sum(x) - cumsumFwd(x)) + x` -> `scan .cumsumRev x`. -/
def stepSuffixSub : TileExpr → Option TileExpr
  | .binary .add l r =>
      match matchSubSumCumsum? l with
      | some x1 => if x1 == r then some (.scan .cumsumRev x1) else none
      | none =>
          match matchSubSumCumsum? r with
          | some x1 => if x1 == l then some (.scan .cumsumRev x1) else none
          | none => none
  | _ => none

/-- **Rule 2 (`rw_suffix_sub_to_reverse_scan`)**:
Rewrites `(sum(x) - cumsumFwd(x)) + x` into `scan .cumsumRev x`,
fixing `HL_SCAN_SUBTRACTION_CANCELLATION`. -/
def rw_suffix_sub_to_reverse_scan : VerifiedTileRewrite where
  name := "rw_suffix_sub_to_reverse_scan"
  targetBug? := some .scanSubtractionCancellation
  reducesCost := true
  applyStep := stepSuffixSub
  denote_sound := by
    intro env e e' h
    rcases e with _ | _ | _ | _ | _ | ⟨op, l, r⟩ | _ | _ | _ | _ | _ | _ <;>
      try (simp [stepSuffixSub] at h; done)
    cases op <;> try (simp [stepSuffixSub] at h; done)
    unfold stepSuffixSub at h
    cases hl : matchSubSumCumsum? l with
    | some x1 =>
        simp only [hl, beq_iff_eq] at h
        split at h
        · rename_i heq; subst heq; injection h with he'; subst he'
          funext i
          dsimp only [TileExpr.denoteReal, MathBinOp.evalReal]
          rw [matchSubSumCumsum_denote env hl]
          exact (real_suffix_sub_eq_reverse_scan (x1.denoteReal env) i).symm
        · contradiction
    | none =>
        simp only [hl] at h
        cases hr : matchSubSumCumsum? r with
        | none => simp [hr] at h
        | some x1 =>
            simp only [hr, beq_iff_eq] at h
            split at h
            · rename_i heq; subst heq; injection h with he'; subst he'
              funext i
              dsimp only [TileExpr.denoteReal, MathBinOp.evalReal]
              rw [matchSubSumCumsum_denote env hr, add_comm]
              exact (real_suffix_sub_eq_reverse_scan (x1.denoteReal env) i).symm
            · contradiction

/-- Rule 3 step: uncentered variance -> centered two-pass clamped variance. -/
def stepNaiveVar : TileExpr → Option TileExpr
  | .binary .sub lhs (.binary .mul m1 m2) =>
      match matchMeanSqExpr? lhs, matchMeanExpr? m1, matchMeanExpr? m2 with
      | some xSq, some xM1, some xM2 =>
          if xSq == xM1 && xSq == xM2 then
            let vM := xSq.maxVarId + 1
            let vC := xSq.maxVarId + 2
            let fmt := xSq.inferFmt
            let nExpr := TileExpr.scalarConst .sliceLen fmt .noTail
            let zeroExpr := TileExpr.scalarConst (.rat 0 1) fmt .zero
            let centered := TileExpr.whereExpr tileBoundsMaskExpr (.binary .sub xSq (.varRef vM)) zeroExpr true
            let varExpr := TileExpr.binary .div (.reduce .sum (.binary .mul (.varRef vC) (.varRef vC)) false) nExpr
            some (.letBind vM (.binary .div (.reduce .sum xSq false) nExpr)
              (.letBind vC centered (.binary .max varExpr zeroExpr)))
          else none
      | _, _, _ => none
  | _ => none

/-- **Rule 3 (`rw_naive_var_to_centered_var`)**:
Rewrites one-pass uncentered variance `(sum(x*x)/N) - (sum(x)/N)*(sum(x)/N)` (and `*(1/N)` variants)
into two-pass shift-invariant centered clamped variance `max(sum(where(mask, x - mean, 0)^2)/N, 0)`. -/
def rw_naive_var_to_centered_var : VerifiedTileRewrite where
  name := "rw_naive_var_to_centered_var"
  targetBug? := some .naiveVarianceCancellation
  reducesCost := false
  applyStep := stepNaiveVar
  denote_sound := by
    intro env e e' h
    cases env with
    | mk n hn ts ps vs =>
        rcases e with _ | _ | _ | _ | _ | ⟨op, lhs, rhs⟩ | _ | _ | _ | _ | _ | _ <;>
          try (simp [stepNaiveVar] at h; done)
        cases op <;> try (simp [stepNaiveVar] at h; done)
        rcases rhs with _ | _ | _ | _ | _ | ⟨opM, m1, m2⟩ | _ | _ | _ | _ | _ | _ <;>
          try (simp [stepNaiveVar] at h; done)
        cases opM <;> try (simp [stepNaiveVar] at h; done)
        unfold stepNaiveVar at h
        cases hSq : matchMeanSqExpr? lhs with
        | none => simp [hSq] at h
        | some xSq =>
            cases hM1 : matchMeanExpr? m1 with
            | none => simp [hSq, hM1] at h
            | some xM1 =>
                cases hM2 : matchMeanExpr? m2 with
                | none => simp [hSq, hM1, hM2] at h
                | some xM2 =>
                    simp only [hSq, hM1, hM2, Bool.and_eq_true, beq_iff_eq] at h
                    split at h
                    · rename_i heq
                      rcases heq with ⟨rfl, rfl⟩
                      injection h with he'; subst he'
                      let env0 : TileRealEnv := ⟨n, hn, ts, ps, vs⟩
                      have hL := matchMeanSqExpr_denote env0 hSq
                      have h1D := matchMeanExpr_denote env0 hM1
                      have h2D := matchMeanExpr_denote env0 hM2
                      have hMaxGt1 := maxVarId_lt_not_usesVar xSq (xSq.maxVarId + 1) (Nat.lt_succ_self _)
                      let meanFn : Fin n → ℝ := fun _ => (∑ j : Fin n, xSq.denoteReal env0 j) / (n : ℝ)
                      have hxUn : xSq.denoteReal (env0.bindVar (xSq.maxVarId + 1) meanFn) = xSq.denoteReal env0 :=
                        denoteReal_bindVar_unused env0 (xSq.maxVarId + 1) meanFn xSq hMaxGt1
                      have hxUnStruct : TileExpr.denoteReal ⟨n, hn, ts, ps, fun k =>
                          if (k == xSq.maxVarId + 1) = true then
                            (fun _ => (∑ j : Fin n, TileExpr.denoteReal ⟨n, hn, ts, ps, vs⟩ xSq j) / (n : ℝ))
                          else vs k⟩ xSq = TileExpr.denoteReal ⟨n, hn, ts, ps, vs⟩ xSq :=
                        hxUn
                      funext i
                      simp only [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal,
                        TileRealEnv.bindVar, beq_self_eq_true, ↓reduceIte]
                      dsimp only [env0] at hL h1D h2D
                      simp only [hxUnStruct, hL, h1D, h2D]
                      norm_num
                      exact (real_naive_var_eq_centered_var hn (xSq.denoteReal ⟨n, hn, ts, ps, vs⟩)).symm
                    · contradiction

/-- Rule 4 step: narrow `reduce .sum` -> `reduce .sum (cast arg .fp32)`. -/
def stepNarrowSum : TileExpr → Option TileExpr
  | .reduce .sum arg kd =>
      if arg.inferFmt.isNarrowFloat then some (.reduce .sum (.cast arg .fp32) kd) else none
  | _ => none

/-- **Rule 4 (`rw_narrow_sum_upcast_fp32`)**:
Promotes narrow `fp16`/`fp8` `reduce .sum` operands to `.fp32`, eliminating `add.f16` overflow. -/
def rw_narrow_sum_upcast_fp32 : VerifiedTileRewrite where
  name := "rw_narrow_sum_upcast_fp32"
  targetBug? := some .lowPrecisionReduceOverflow
  reducesCost := false
  applyStep := stepNarrowSum
  denote_sound := by
    intro env e e' h
    rcases e with _ | _ | _ | _ | _ | _ | _ | ⟨k, arg, kd⟩ | _ | _ | _ | _ <;>
      try (simp [stepNarrowSum] at h; done)
    cases k <;> try (simp [stepNarrowSum] at h; done)
    simp only [stepNarrowSum] at h
    split at h
    · injection h with he'; subst he'; rfl
    · contradiction

def isTailRestoringWhere : TileExpr → Bool
  | .whereExpr _ _ _ true => true
  | _ => false

def isPotentiallyNonHomomorphicArg : TileExpr → Bool
  | .binary .eq _ _ | .binary .ne _ _ | .unary .exp _ | .unary .exp2 _ | .unary .cos _ => true
  | .cast (.binary .eq _ _) _ | .cast (.binary .ne _ _) _ => true
  | _ => false

def stepUnmaskedPadGuard : TileExpr → Option TileExpr
  | .reduce .sum arg kd =>
      if !isTailRestoringWhere arg && isPotentiallyNonHomomorphicArg arg then
        let z := TileExpr.scalarConst (.rat 0 1) arg.inferFmt .zero
        some (.reduce .sum (.whereExpr tileBoundsMaskExpr arg z true) kd)
      else none
  | .scan .cumsumRev arg =>
      if !isTailRestoringWhere arg && isPotentiallyNonHomomorphicArg arg then
        let z := TileExpr.scalarConst (.rat 0 1) arg.inferFmt .zero
        some (.scan .cumsumRev (.whereExpr tileBoundsMaskExpr arg z true))
      else none
  | _ => none

/-- **Rule 5 (`rw_unmasked_eq_pad_guard`)**:
Wraps non-homomorphic arguments inside `where(mask, arg, 0, restoresTail := true)` before
`reduce .sum` or `scan .cumsumRev`, fixing `HL_NONHOMOMORPHIC_PAD_REDUCE`. -/
def rw_unmasked_eq_pad_guard : VerifiedTileRewrite where
  name := "rw_unmasked_eq_pad_guard"
  targetBug? := some .nonHomomorphicPadReduce
  reducesCost := false
  applyStep := stepUnmaskedPadGuard
  denote_sound := by
    intro env e e' h
    rcases e with _ | _ | _ | _ | _ | _ | _ | ⟨k, arg, kd⟩ | ⟨k, arg⟩ | _ | _ | _ <;>
      try (simp [stepUnmaskedPadGuard] at h; done)
    · cases k <;> try (simp [stepUnmaskedPadGuard] at h; done)
      simp only [stepUnmaskedPadGuard] at h
      split at h
      · injection h with he'; subst he'; rfl
      · contradiction
    · cases k <;> try (simp [stepUnmaskedPadGuard] at h; done)
      simp only [stepUnmaskedPadGuard] at h
      split at h
      · injection h with he'; subst he'; rfl
      · contradiction

def stepFuseMap : TileExpr → Option TileExpr
  | .letBind vid rhs (.varRef v2) =>
      if v2 == vid then some rhs else none
  | .cast (.cast a .fp32) .fp32 => some (.cast a .fp32)
  | .binary op a (.scalarConst (.rat num den) _ _) =>
      match op with
      | .add => if num == 0 && den == 1 then some a else none
      | .mul => if num == 1 && den == 1 then some a else none
      | _ => none
  | _ => none

/-- **Rule 6 (`rw_fuse_map_map`)**:
Eliminates redundant `letBind`/identity arithmetic/redundant double casts. -/
def rw_fuse_map_map : VerifiedTileRewrite where
  name := "rw_fuse_map_map"
  targetBug? := none
  reducesCost := true
  applyStep := stepFuseMap
  denote_sound := by
    intro env e e' h
    rcases e with _ | _ | _ | ⟨a, fmt⟩ | _ | ⟨op, a, b⟩ | _ | _ | _ | _ | ⟨vid, rhs, body⟩ | _ <;>
      try (simp [stepFuseMap] at h; done)
    · rcases a with _ | _ | _ | ⟨inner, f1⟩ | _ | _ | _ | _ | _ | _ | _ | _ <;>
        try (simp [stepFuseMap] at h; done)
      cases f1 <;> cases fmt <;> try (simp [stepFuseMap] at h; done)
      simp only [stepFuseMap, Option.some.injEq] at h
      subst h; rfl
    · rcases b with _ | ⟨cv, _, _⟩ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ <;>
        try (simp [stepFuseMap] at h; done)
      cases cv with
      | rat num den =>
          cases op <;> simp only [stepFuseMap] at h
          · simp only [Bool.and_eq_true, beq_iff_eq] at h
            split at h
            · rename_i heq; rcases heq with ⟨rfl, rfl⟩
              injection h with he'; subst he'
              funext i; simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
            · contradiction
          · contradiction
          · simp only [Bool.and_eq_true, beq_iff_eq] at h
            split at h
            · rename_i heq; rcases heq with ⟨rfl, rfl⟩
              injection h with he'; subst he'
              funext i; simp [TileExpr.denoteReal, MathBinOp.evalReal, TileConstVal.denoteReal]
            · contradiction
          all_goals contradiction
      | _ => simp [stepFuseMap] at h
    · rcases body with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | v2 <;>
        try (simp [stepFuseMap] at h; done)
      simp only [stepFuseMap, beq_iff_eq] at h
      split at h
      · rename_i heq; subst heq; injection h with hr; subst hr
        simp [TileExpr.denoteReal, TileRealEnv.bindVar]
      · contradiction

def matchSigmoidArg? : TileExpr → Option TileExpr
  | .unary .sigmoid a => some a
  | _ => none

private theorem matchSigmoidArg_eq {r b : TileExpr} (h : matchSigmoidArg? r = some b) :
    r = .unary .sigmoid b := by
  cases r with
  | unary u a =>
      cases u <;> simp only [matchSigmoidArg?] at h <;> try contradiction
      injection h with ha; subst ha; rfl
  | _ => simp [matchSigmoidArg?] at h

def stepFuseNormAct : TileExpr → Option TileExpr
  | .binary .mul l r =>
      match matchSigmoidArg? r with
      | some b => if l == b then some (.unary .silu l) else none
      | none =>
          match matchSigmoidArg? l with
          | some b => if r == b then some (.unary .silu r) else none
          | none => none
  | _ => none

/-- **Rule 7 (`rw_fuse_norm_act`)**:
Fuses explicit `x * sigmoid(x)` / `sigmoid(x) * x` into fused `unary .silu x`. -/
def rw_fuse_norm_act : VerifiedTileRewrite where
  name := "rw_fuse_norm_act"
  targetBug? := none
  reducesCost := true
  applyStep := stepFuseNormAct
  denote_sound := by
    intro env e e' h
    rcases e with _ | _ | _ | _ | _ | ⟨op, l, r⟩ | _ | _ | _ | _ | _ | _ <;>
      try (simp [stepFuseNormAct] at h; done)
    cases op <;> try (simp [stepFuseNormAct] at h; done)
    unfold stepFuseNormAct at h
    cases hr : matchSigmoidArg? r with
    | some b =>
        simp only [hr, beq_iff_eq] at h
        split at h
        · rename_i heq; injection h with he'; subst he'
          obtain hEq := matchSigmoidArg_eq hr
          subst hEq; rw [heq]; rfl
        · contradiction
    | none =>
        simp only [hr] at h
        cases hl : matchSigmoidArg? l with
        | none => simp [hl] at h
        | some b =>
            simp only [hl, beq_iff_eq] at h
            split at h
            · rename_i heq; injection h with he'; subst he'
              obtain hEq := matchSigmoidArg_eq hl
              subst hEq; rw [heq]
              funext i
              dsimp only [TileExpr.denoteReal, MathBinOp.evalReal, TileUnaryOp.evalReal]
              exact mul_comm _ _
            · contradiction

def countExactSub (sub e : TileExpr) : Nat :=
  if e == sub then 1
  else
    match e with
    | .input .. | .scalarConst .. | .varRef .. => 0
    | .broadcast a _ | .cast a _ | .unary _ a | .reduce _ a _ | .scan _ a => countExactSub sub a
    | .binary _ l r => countExactSub sub l + countExactSub sub r
    | .whereExpr c t f _ => countExactSub sub c + countExactSub sub t + countExactSub sub f
    | .dot l r a _ => countExactSub sub l + countExactSub sub r + countExactSub sub a
    | .letBind _ rhs body => countExactSub sub rhs + countExactSub sub body

/-- Flat structurally-recursive collector of all closed non-trivial candidate subexpressions. -/
def collectClosedCands : TileExpr → List TileExpr
  | e@(.input _ _ _ _ am) => if am != 0 then [e] else []
  | .scalarConst .. | .varRef .. => []
  | .broadcast a _ => collectClosedCands a
  | e@(.cast a _) =>
      let kids := collectClosedCands a
      if e.closed && e.nodeSize ≥ 3 then e :: kids else kids
  | e@(.unary _ a) =>
      let kids := collectClosedCands a
      if e.closed && e.nodeSize ≥ 3 then e :: kids else kids
  | e@(.binary _ l r) =>
      let kids := collectClosedCands l ++ collectClosedCands r
      if e.closed && e.nodeSize ≥ 3 then e :: kids else kids
  | e@(.whereExpr c t f _) =>
      let kids := collectClosedCands c ++ collectClosedCands t ++ collectClosedCands f
      if e.closed && e.nodeSize ≥ 3 then e :: kids else kids
  | e@(.reduce _ a _) =>
      let kids := collectClosedCands a
      if e.closed then e :: kids else kids
  | e@(.scan _ a) =>
      let kids := collectClosedCands a
      if e.closed then e :: kids else kids
  | e@(.dot l r a _) =>
      let kids := collectClosedCands l ++ collectClosedCands r ++ collectClosedCands a
      if e.closed then e :: kids else kids
  | .letBind _ r b => collectClosedCands r ++ collectClosedCands b

private theorem collectClosedCands_closed (e c : TileExpr) (hc : c ∈ collectClosedCands e) :
    c.closed = true := by
  induction e with
  | scalarConst _ _ _ => cases hc
  | varRef _ => cases hc
  | input tid fmt hm pad am =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_singleton] at hc; subst hc; rfl
      · cases hc
  | broadcast a _ iha => exact iha hc
  | letBind _ r b ihr ihb =>
      simp only [collectClosedCands, List.mem_append] at hc
      rcases hc with h1 | h2
      · exact ihr h1
      · exact ihb h2
  | cast a _ iha =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_cons] at hc
        rcases hc with rfl | h1
        · rename_i h; exact (Bool.and_eq_true_iff.mp h).1
        · exact iha h1
      · exact iha hc
  | unary _ a iha =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_cons] at hc
        rcases hc with rfl | h1
        · rename_i h; exact (Bool.and_eq_true_iff.mp h).1
        · exact iha h1
      · exact iha hc
  | reduce _ a _ iha =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_cons] at hc
        rcases hc with rfl | h1
        · assumption
        · exact iha h1
      · exact iha hc
  | scan _ a iha =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_cons] at hc
        rcases hc with rfl | h1
        · assumption
        · exact iha h1
      · exact iha hc
  | binary _ l r ihl ihr =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_cons, List.mem_append] at hc
        rcases hc with rfl | h1 | h2
        · rename_i h; exact (Bool.and_eq_true_iff.mp h).1
        · exact ihl h1
        · exact ihr h2
      · simp only [List.mem_append] at hc
        rcases hc with h1 | h2
        · exact ihl h1
        · exact ihr h2
  | whereExpr c0 t f _ ihc iht ihf =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_cons, List.mem_append] at hc
        rcases hc with rfl | (h1 | h2) | h3
        · rename_i h; exact (Bool.and_eq_true_iff.mp h).1
        · exact ihc h1
        · exact iht h2
        · exact ihf h3
      · simp only [List.mem_append] at hc
        rcases hc with (h1 | h2) | h3
        · exact ihc h1
        · exact iht h2
        · exact ihf h3
  | dot l r a _ ihl ihr iha =>
      simp only [collectClosedCands] at hc
      split at hc
      · simp only [List.mem_cons, List.mem_append] at hc
        rcases hc with rfl | (h1 | h2) | h3
        · assumption
        · exact ihl h1
        · exact ihr h2
        · exact iha h3
      · simp only [List.mem_append] at hc
        rcases hc with (h1 | h2) | h3
        · exact ihl h1
        · exact ihr h2
        · exact iha h3

def pickBestRepeatedSub? (root : TileExpr) : Option TileExpr :=
  let cands := (collectClosedCands root).filter (fun c => Nat.ble 2 (countExactSub c root))
  cands.foldl (fun best cur =>
    match best with
    | none => some cur
    | some b => if cur.nodeSize > b.nodeSize then some cur else some b
  ) none

private theorem pickBestRepeatedSub_closed {root sub : TileExpr}
    (hp : pickBestRepeatedSub? root = some sub) : sub.closed = true := by
  unfold pickBestRepeatedSub? at hp
  have allClosed : ∀ cur ∈ ((collectClosedCands root).filter (fun c => Nat.ble 2 (countExactSub c root))),
      cur.closed = true := by
    intro cur hm
    simp only [List.mem_filter] at hm
    exact collectClosedCands_closed root cur hm.1
  have foldMem : ∀ (xs : List TileExpr) (init : Option TileExpr) (b : TileExpr),
      (∀ x ∈ xs, x.closed = true) →
      (match init with | some i => i.closed = true | none => True) →
      xs.foldl (fun (best : Option TileExpr) (cur : TileExpr) =>
        match best with | none => some cur | some b => if cur.nodeSize > b.nodeSize then some cur else some b) init = some b →
      b.closed = true := by
    intro xs
    induction xs with
    | nil =>
        intro init b _ hi hfold
        cases init with
        | none => cases hfold
        | some i => injection hfold with hEq; subst hEq; exact hi
    | cons x rest ih =>
        intro init b hall hi hfold
        dsimp only [List.foldl] at hfold
        have hx : x.closed = true := hall x (by simp)
        have hrest : ∀ y ∈ rest, y.closed = true := fun y hy => hall y (by simp [hy])
        cases init with
        | none => exact ih (some x) b hrest hx hfold
        | some i =>
            dsimp only at hfold
            split at hfold
            · exact ih (some x) b hrest hx hfold
            · exact ih (some i) b hrest hi hfold
  exact foldMem _ none sub allClosed trivial hp

def stepCseLetShare (e : TileExpr) : Option TileExpr :=
  match pickBestRepeatedSub? e with
  | none => none
  | some sub =>
      let freshId := e.maxVarId + 1
      some (.letBind freshId sub (replaceClosedSub sub freshId e))

/-- **Rule 8 (`rw_cse_let_share`)**:
Hoists any non-trivial repeated closed subexpression occurring `≥ 2` times into a shared `letBind`. -/
def rw_cse_let_share : VerifiedTileRewrite where
  name := "rw_cse_let_share"
  targetBug? := none
  reducesCost := true
  applyStep := stepCseLetShare
  denote_sound := by
    intro env e e' h
    unfold stepCseLetShare at h
    cases hp : pickBestRepeatedSub? e with
    | none => simp [hp] at h
    | some sub =>
        simp [hp] at h
        subst h
        have hclosed := pickBestRepeatedSub_closed hp
        have hnm := not_mentionsVar_gt_maxVarId e (e.maxVarId + 1) (Nat.lt_succ_self _)
        exact replaceClosedSub_sound sub hclosed (e.maxVarId + 1) env e hnm

-- ===========================================================================
-- 5. Rewrite Catalog & Two-Stage Kernel Fusion
-- ===========================================================================

def allVerifiedRewrites : List VerifiedTileRewrite := [
  rw_noncausal_lse_to_online_scan,
  rw_suffix_sub_to_reverse_scan,
  rw_naive_var_to_centered_var,
  rw_narrow_sum_upcast_fp32,
  rw_unmasked_eq_pad_guard,
  rw_fuse_map_map,
  rw_fuse_norm_act,
  rw_cse_let_share
]

def rewritesForBug (code : HlFailCode) : List VerifiedTileRewrite :=
  allVerifiedRewrites.filter (fun rw => rw.targetBug? == some code)

def findVerifiedRewrite? (name : String) : Option VerifiedTileRewrite :=
  allVerifiedRewrites.find? (fun rw => rw.name == name)

def optRewrites : List VerifiedTileRewrite :=
  allVerifiedRewrites.filter (fun rw => rw.reducesCost)

/-- Substitutes every `.input prodOutTid ...` in `consumer` with `producerExpr`, fusing a 2-stage
producer-consumer pair in exact `ℝ` semantics! -/
def fuseInputExpr (prodOutTid : Nat) (prodExpr : TileExpr) : TileExpr → TileExpr
  | e@(.input tid _ _ _ _) => if tid == prodOutTid then prodExpr else e
  | e@(.scalarConst ..) | e@(.varRef ..) => e
  | .broadcast a m => .broadcast (fuseInputExpr prodOutTid prodExpr a) m
  | .cast a f => .cast (fuseInputExpr prodOutTid prodExpr a) f
  | .unary op a => .unary op (fuseInputExpr prodOutTid prodExpr a)
  | .binary op l r => .binary op (fuseInputExpr prodOutTid prodExpr l) (fuseInputExpr prodOutTid prodExpr r)
  | .whereExpr c t f rt =>
      .whereExpr (fuseInputExpr prodOutTid prodExpr c) (fuseInputExpr prodOutTid prodExpr t) (fuseInputExpr prodOutTid prodExpr f) rt
  | .reduce k a kd => .reduce k (fuseInputExpr prodOutTid prodExpr a) kd
  | .scan k a => .scan k (fuseInputExpr prodOutTid prodExpr a)
  | .dot l r a f =>
      .dot (fuseInputExpr prodOutTid prodExpr l) (fuseInputExpr prodOutTid prodExpr r) (fuseInputExpr prodOutTid prodExpr a) f
  | .letBind v r b => .letBind v (fuseInputExpr prodOutTid prodExpr r) (fuseInputExpr prodOutTid prodExpr b)

theorem fuseInputExpr_sound (env : TileRealEnv) (prodOutTid : Nat) (prodExpr consumer : TileExpr)
    (hclosed : prodExpr.closed = true)
    (hbind : env.tensors prodOutTid = prodExpr.denoteReal env) :
    (fuseInputExpr prodOutTid prodExpr consumer).denoteReal env = consumer.denoteReal env := by
  induction consumer generalizing env with
  | input tid _ _ _ _ =>
      unfold fuseInputExpr
      split
      · rename_i heq
        have h : tid = prodOutTid := eq_of_beq heq
        subst h; rw [← hbind]; rfl
      · rfl
  | scalarConst _ _ _ => rfl
  | varRef _ => rfl
  | broadcast a _ iha => exact iha env hbind
  | cast a _ iha => exact iha env hbind
  | unary op a iha =>
      have ha := iha env hbind
      simp only [fuseInputExpr, TileExpr.denoteReal, ha]
  | binary op l r ihl ihr =>
      have hl := ihl env hbind
      have hr := ihr env hbind
      simp only [fuseInputExpr, TileExpr.denoteReal, hl, hr]
  | whereExpr c t f rt ihc iht ihf =>
      have hc := ihc env hbind
      have ht := iht env hbind
      have hf := ihf env hbind
      cases rt <;> simp only [fuseInputExpr, TileExpr.denoteReal, hc, ht, hf]
  | reduce k a kd iha =>
      have ha := iha env hbind
      cases k <;> simp only [fuseInputExpr, TileExpr.denoteReal, ha]
  | scan k a iha =>
      have ha := iha env hbind
      cases k <;> simp only [fuseInputExpr, TileExpr.denoteReal, ha]
  | dot l r a fmt ihl ihr iha =>
      have hl := ihl env hbind
      have hr := ihr env hbind
      have ha := iha env hbind
      simp only [fuseInputExpr, TileExpr.denoteReal, hl, hr, ha]
  | letBind vid rhs body ihr ihb =>
      simp only [fuseInputExpr, TileExpr.denoteReal]
      have hr := ihr env hbind
      rw [hr]
      have hbind' : (env.bindVar vid (rhs.denoteReal env)).tensors prodOutTid =
          prodExpr.denoteReal (env.bindVar vid (rhs.denoteReal env)) := by
        rw [denoteReal_closed_bindVar env vid _ prodExpr hclosed]
        exact hbind
      exact ihb (env.bindVar vid (rhs.denoteReal env)) hbind'

end OpLean.Tile
