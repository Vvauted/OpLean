/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.FastCfgCert

/-!
# Path-Sensitive Scalar Predicate Feasibility & Certified Branch Pruning (`OpLean.AMDGPU.ScalarFeasibility`)

Eliminates unreachable-branch false alarms on binary CFGs by coupling concrete scalar execution
(`ConcreteScalar`: `SGPR` integer values + `SCC` condition flag) with an affine-relational interval
abstract domain (`AbsScalarState`):

* **Affine + Interval Relational Domain**: tracks symbolic `SGPR = symBase + delta` relations
  alongside per-symbol `[lo, hi]` bounds (using even symbol IDs `2 * r` for initial `SGPR` arguments
  and odd symbol IDs `2 * k + 1` for intermediate loads/clobbers), capturing both:
  1. Constant / ping-pong parity flags (`s_mov_b32 sK, 0`, `s_xor_b32 sK, sK, 1`, `s_cmp_eq_*`), and
  2. Early-exit relational guards (`s38 := s7 + 32`; `if s7 <= 0 then exit` refines `s7 >= 1`,
     proving `32 < s38` holds unconditionally and pruning dead bypass branches such as dense
     `fmha_v4_fwd` `label_anti_drain0_shared`).
* **Constructive Soundness (`[propext, Quot.sound]`, 0 `Classical.choice`, 0 Mathlib)**:
  - `checkScalarPathInfeasible_sound`: if `checkScalarPathInfeasible cfg path = true`, then for
    **every** initial scalar state `sc₀` and **every** nondeterministic memory/load oracle `oracle`,
    `path` is dynamically unreachable (`¬ ConcreteScalarPathFeasible cfg oracle sc₀ path`).
-/

@[expose] public section

namespace OpLean.AMDGPU

/-! ## 1. Scalar Operations, Branch Terminators & Concrete Semantics -/

inductive ScalarCmpKind where
  | eq
  | ne
  | lt
  | le
  | gt
  | ge
  deriving Repr, DecidableEq, Inhabited

def ScalarCmpKind.eval (k : ScalarCmpKind) (a b : Int) : Bool :=
  match k with
  | .eq => decide (a = b)
  | .ne => decide (a ≠ b)
  | .lt => decide (a < b)
  | .le => decide (a ≤ b)
  | .gt => decide (a > b)
  | .ge => decide (a ≥ b)

def ScalarCmpKind.negate : ScalarCmpKind → ScalarCmpKind
  | .eq => .ne
  | .ne => .eq
  | .lt => .ge
  | .le => .gt
  | .gt => .le
  | .ge => .lt

theorem ScalarCmpKind.eval_negate (k : ScalarCmpKind) (a b : Int) :
    k.negate.eval a b = !(k.eval a b) := by
  cases k
  · by_cases h : a = b <;> simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h]
  · by_cases h : a = b <;> simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h]
  · by_cases h : a < b
    · have hge : ¬(a ≥ b) := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hge]
    · have hge : a ≥ b := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hge]
  · by_cases h : a ≤ b
    · have hgt : ¬(a > b) := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hgt]
    · have hgt : a > b := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hgt]
  · by_cases h : a > b
    · have hle : ¬(a ≤ b) := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hle]
    · have hle : a ≤ b := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hle]
  · by_cases h : a ≥ b
    · have hlt : ¬(a < b) := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hlt]
    · have hlt : a < b := by omega
      simp [ScalarCmpKind.negate, ScalarCmpKind.eval, h, hlt]

inductive ScalarOp where
  | movConst (dst : Nat) (imm : Int)
  | movReg (dst src : Nat)
  | addConst (dst src : Nat) (imm : Int)
  | shlConst (dst src : Nat) (sh : Nat)
  | andConst (dst src : Nat) (mask : Nat)
  | xorConst1 (dst src : Nat)
  | cselectConst (dst : Nat) (tVal fVal : Int)
  | cselectRegConst (dst tReg : Nat) (fVal : Int)
  | clobber (dst : Nat)
  | cmpRegConst (kind : ScalarCmpKind) (src : Nat) (imm : Int)
  | cmpRegReg (kind : ScalarCmpKind) (lhs rhs : Nat)
  | clobberScc
  deriving Repr, DecidableEq, Inhabited

inductive ScalarTerminator where
  | uncond (succs : List Nat)
  | condScc1 (taken : Nat) (fallthrough : Nat)
  | condScc0 (taken : Nat) (fallthrough : Nat)
  deriving Repr, DecidableEq, Inhabited

def ScalarTerminator.allSuccs : ScalarTerminator → List Nat
  | .uncond ss => ss
  | .condScc1 t f => [t, f]
  | .condScc0 t f => [t, f]

structure ScalarBasicBlock where
  scalarOps : List ScalarOp
  term : ScalarTerminator
  deriving Repr, Inhabited

abbrev ScalarCfg := List ScalarBasicBlock

structure ConcreteScalar where
  regs : Nat → Int
  scc : Bool
  step : Nat := 0

def updateReg (f : Nat → Int) (r : Nat) (v : Int) : Nat → Int :=
  fun x => if x == r then v else f x

def stepConcreteScalar (oracle : Nat → Int) (st : ConcreteScalar) (op : ScalarOp) : ConcreteScalar :=
  match op with
  | .movConst dst imm =>
      { st with regs := updateReg st.regs dst imm, step := st.step + 1 }
  | .movReg dst src =>
      { st with regs := updateReg st.regs dst (st.regs src), step := st.step + 1 }
  | .addConst dst src imm =>
      { st with regs := updateReg st.regs dst (st.regs src + imm), step := st.step + 1 }
  | .shlConst dst src sh =>
      let m : Int := Int.ofNat (1 <<< sh)
      { st with regs := updateReg st.regs dst (st.regs src * m), step := st.step + 1 }
  | .andConst dst _ mask =>
      let raw := oracle st.step
      let bounded : Int := Int.ofNat (raw.toNat % (mask + 1))
      { st with regs := updateReg st.regs dst bounded, step := st.step + 1 }
  | .xorConst1 dst src =>
      let v := st.regs src
      let nextV : Int :=
        if v = 0 then 1
        else if v = 1 then 0
        else oracle st.step
      { st with regs := updateReg st.regs dst nextV, step := st.step + 1 }
  | .cselectConst dst tVal fVal =>
      let v := if st.scc then tVal else fVal
      { st with regs := updateReg st.regs dst v, step := st.step + 1 }
  | .cselectRegConst dst tReg fVal =>
      let v := if st.scc then st.regs tReg else fVal
      { st with regs := updateReg st.regs dst v, step := st.step + 1 }
  | .clobber dst =>
      { st with regs := updateReg st.regs dst (oracle st.step), step := st.step + 1 }
  | .cmpRegConst kind src imm =>
      { st with scc := kind.eval (st.regs src) imm, step := st.step + 1 }
  | .cmpRegReg kind lhs rhs =>
      { st with scc := kind.eval (st.regs lhs) (st.regs rhs), step := st.step + 1 }
  | .clobberScc =>
      { st with scc := decide (oracle st.step ≠ 0), step := st.step + 1 }

def runConcreteScalarOps (oracle : Nat → Int) : ConcreteScalar → List ScalarOp → ConcreteScalar
  | st, [] => st
  | st, op :: ops => runConcreteScalarOps oracle (stepConcreteScalar oracle st op) ops

def branchAllows (term : ScalarTerminator) (scc : Bool) (succ : Nat) : Bool :=
  match term with
  | .uncond ss => decide (succ ∈ ss)
  | .condScc1 t f => if scc then succ == t else succ == f
  | .condScc0 t f => if !scc then succ == t else succ == f

def ConcreteScalarPathAux (cfg : ScalarCfg) (oracle : Nat → Int) :
    ConcreteScalar → Nat → List Nat → Prop
  | _, _, [] => True
  | sc, cur, next :: rest =>
      ∃ bb, cfg[cur]? = some bb ∧
        let sc' := runConcreteScalarOps oracle sc bb.scalarOps
        branchAllows bb.term sc'.scc next = true ∧
        ConcreteScalarPathAux cfg oracle sc' next rest

def ConcreteScalarPathFeasible (cfg : ScalarCfg) (oracle : Nat → Int) (sc₀ : ConcreteScalar)
    (path : List Nat) : Prop :=
  match path with
  | [] => False
  | b0 :: rest => b0 = 0 ∧ ConcreteScalarPathAux cfg oracle sc₀ b0 rest

/-! ## 2. Affine-Relational + Interval Abstract Domain (`AbsScalarState`) -/

inductive AffineExpr where
  | const (c : Int)
  | symAdd (sym : Nat) (delta : Int)
  deriving Repr, DecidableEq, Inhabited

structure SBounds where
  lo? : Option Int := none
  hi? : Option Int := none
  deriving Repr, DecidableEq, Inhabited

def SBounds.satisfies (b : SBounds) (v : Int) : Prop :=
  (match b.lo? with | none => True | some lo => lo ≤ v) ∧
  (match b.hi? with | none => True | some hi => v ≤ hi)

def SBounds.isEmpty (b : SBounds) : Bool :=
  match b.lo?, b.hi? with
  | some lo, some hi => decide (hi < lo)
  | _, _ => false

theorem SBounds.not_satisfies_of_isEmpty {b : SBounds} {v : Int}
    (he : b.isEmpty = true) (hs : b.satisfies v) : False := by
  rcases b with ⟨lo?, hi?⟩
  cases lo? <;> cases hi? <;> simp [SBounds.isEmpty, SBounds.satisfies] at he hs
  omega

def SBounds.tightenLo (b : SBounds) (newLo : Int) : SBounds :=
  let lo' := match b.lo? with | none => some newLo | some l => some (max l newLo)
  { b with lo? := lo' }

def SBounds.tightenHi (b : SBounds) (newHi : Int) : SBounds :=
  let hi' := match b.hi? with | none => some newHi | some h => some (min h newHi)
  { b with hi? := hi' }

theorem SBounds.satisfies_tightenLo {b : SBounds} {v newLo : Int}
    (hs : b.satisfies v) (hge : newLo ≤ v) :
    (b.tightenLo newLo).satisfies v := by
  rcases b with ⟨lo?, hi?⟩
  cases lo? <;> simp [SBounds.tightenLo, SBounds.satisfies] at hs ⊢
  · exact ⟨hge, hs⟩
  · exact ⟨by omega, hs.2⟩

theorem SBounds.satisfies_tightenHi {b : SBounds} {v newHi : Int}
    (hs : b.satisfies v) (hle : v ≤ newHi) :
    (b.tightenHi newHi).satisfies v := by
  rcases b with ⟨lo?, hi?⟩
  cases hi? with
  | none =>
      simp [SBounds.tightenHi, SBounds.satisfies] at hs ⊢
      exact ⟨hs, hle⟩
  | some h =>
      simp [SBounds.tightenHi, SBounds.satisfies] at hs ⊢
      exact ⟨hs.1, by omega⟩

inductive PendingCmp where
  | none
  | constResult (b : Bool)
  | symBound (kind : ScalarCmpKind) (symId : Nat) (rhs : Int)
  deriving Repr, DecidableEq, Inhabited

def alistGet? {α : Type} (xs : List (Nat × α)) (k : Nat) : Option α :=
  match xs with
  | [] => none
  | (k', v) :: rest => if k' == k then some v else alistGet? rest k

def alistSet {α : Type} (xs : List (Nat × α)) (k : Nat) (v : α) : List (Nat × α) :=
  (k, v) :: xs.filter (fun p => p.1 != k)

theorem alistGet_set_same {α : Type} (xs : List (Nat × α)) (k : Nat) (v : α) :
    alistGet? (alistSet xs k v) k = some v := by
  simp [alistSet, alistGet?]

theorem alistGet_filter_neq {α : Type} (xs : List (Nat × α)) {k x : Nat}
    (hne : (k == x) = false) :
    alistGet? (xs.filter (fun p => p.1 != k)) x = alistGet? xs x := by
  induction xs with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨k', v'⟩
      by_cases hk : k' = k
      · subst hk
        simp [alistGet?, hne, ih]
      · have hneB : (k' != k) = true := by simp [hk]
        simp [hneB, alistGet?, ih]

theorem alistGet_set_other {α : Type} (xs : List (Nat × α)) {k x : Nat} (v : α)
    (hne : (x == k) = false) :
    alistGet? (alistSet xs k v) x = alistGet? xs x := by
  have hkx : (k == x) = false := by
    cases h1 : k == x
    · rfl
    · have heq : k = x := of_decide_eq_true h1
      subst heq
      simp at hne
  simp [alistSet, alistGet?, hkx, alistGet_filter_neq xs hkx]

structure AbsScalarState where
  bot : Bool := false
  nextFresh : Nat := 0
  regExprs : List (Nat × AffineExpr) := []
  symBounds : List (Nat × SBounds) := []
  sccVal : PendingCmp := .none
  deriving Repr, Inhabited

def initAbsScalar : AbsScalarState := {}

/-- Initial register `r` defaults to even symbol ID `2 * r`; fresh clobber symbols use odd IDs `2 * k + 1`. -/
def getRegExpr (st : AbsScalarState) (r : Nat) : AffineExpr :=
  (alistGet? st.regExprs r).getD (.symAdd (2 * r) 0)

def getSymBounds (st : AbsScalarState) (sym : Nat) : SBounds :=
  (alistGet? st.symBounds sym).getD {}

def exprBounds (st : AbsScalarState) : AffineExpr → SBounds
  | .const c => { lo? := some c, hi? := some c }
  | .symAdd sym d =>
      let b := getSymBounds st sym
      { lo? := b.lo?.map (· + d), hi? := b.hi?.map (· + d) }

def evalCmpLtBounds (lb rb : SBounds) : Option Bool :=
  match lb.hi?, rb.lo? with
  | some lhi, some rlo =>
      if decide (lhi < rlo) then some true
      else match lb.lo?, rb.hi? with
        | some llo, some rhi => if decide (rhi ≤ llo) then some false else none
        | _, _ => none
  | _, _ =>
      match lb.lo?, rb.hi? with
      | some llo, some rhi => if decide (rhi ≤ llo) then some false else none
      | _, _ => none

def evalCmpLeBounds (lb rb : SBounds) : Option Bool :=
  match lb.hi?, rb.lo? with
  | some lhi, some rlo =>
      if decide (lhi ≤ rlo) then some true
      else match lb.lo?, rb.hi? with
        | some llo, some rhi => if decide (rhi < llo) then some false else none
        | _, _ => none
  | _, _ =>
      match lb.lo?, rb.hi? with
      | some llo, some rhi => if decide (rhi < llo) then some false else none
      | _, _ => none

def evalCmpEqBounds (lb rb : SBounds) : Option Bool :=
  match lb.lo?, lb.hi?, rb.lo?, rb.hi? with
  | some llo, some lhi, some rlo, some rhi =>
      if decide (llo = lhi ∧ rlo = rhi ∧ llo = rlo) then some true
      else if decide (lhi < rlo ∨ rhi < llo) then some false
      else none
  | _, some lhi, some rlo, _ =>
      if decide (lhi < rlo) then some false else none
  | some llo, _, _, some rhi =>
      if decide (rhi < llo) then some false else none
  | _, _, _, _ => none

def evalCmpFromBounds (kind : ScalarCmpKind) (lb rb : SBounds) : Option Bool :=
  match kind with
  | .lt => evalCmpLtBounds lb rb
  | .le => evalCmpLeBounds lb rb
  | .gt => evalCmpLtBounds rb lb
  | .ge => evalCmpLeBounds rb lb
  | .eq => evalCmpEqBounds lb rb
  | .ne => (evalCmpEqBounds lb rb).map (!·)

def evalAffineCmp (st : AbsScalarState) (kind : ScalarCmpKind) (e1 e2 : AffineExpr) : PendingCmp :=
  match e1, e2 with
  | .const c1, .const c2 => .constResult (kind.eval c1 c2)
  | .symAdd s1 d1, .symAdd s2 d2 =>
      if s1 == s2 then
        .constResult (kind.eval d1 d2)
      else
        match evalCmpFromBounds kind (exprBounds st (.symAdd s1 d1)) (exprBounds st (.symAdd s2 d2)) with
        | some b => .constResult b
        | none => .none
  | .symAdd sym d, .const c =>
      match evalCmpFromBounds kind (exprBounds st (.symAdd sym d)) (exprBounds st (.const c)) with
      | some b => .constResult b
      | none => .symBound kind sym (c - d)
  | .const c, .symAdd sym d =>
      match evalCmpFromBounds kind (exprBounds st (.const c)) (exprBounds st (.symAdd sym d)) with
      | some b => .constResult b
      | none =>
          let flipped : ScalarCmpKind :=
            match kind with
            | .eq => .eq | .ne => .ne | .lt => .gt | .le => .ge | .gt => .lt | .ge => .le
          .symBound flipped sym (c - d)

def sccKnownBool? (st : AbsScalarState) : Option Bool :=
  match st.sccVal with
  | .constResult b => some b
  | _ => none

def allocFreshOddSym (st : AbsScalarState) (dst : Nat) (sb : SBounds) : AbsScalarState :=
  let sym := 2 * st.nextFresh + 1
  { st with
    nextFresh := st.nextFresh + 1
    regExprs := alistSet st.regExprs dst (.symAdd sym 0)
    symBounds := alistSet st.symBounds sym sb }

def stepAbsScalar (st : AbsScalarState) (op : ScalarOp) : AbsScalarState :=
  if st.bot then st else
  match op with
  | .movConst dst imm =>
      { st with regExprs := alistSet st.regExprs dst (.const imm) }
  | .movReg dst src =>
      let e := getRegExpr st src
      { st with regExprs := alistSet st.regExprs dst e }
  | .addConst dst src imm =>
      let e' := match getRegExpr st src with
        | .const c => AffineExpr.const (c + imm)
        | .symAdd s d => AffineExpr.symAdd s (d + imm)
      { st with regExprs := alistSet st.regExprs dst e' }
  | .shlConst dst src sh =>
      let m : Int := Int.ofNat (1 <<< sh)
      match getRegExpr st src with
      | .const c => { st with regExprs := alistSet st.regExprs dst (.const (c * m)) }
      | .symAdd s d =>
          let b := exprBounds st (.symAdd s d)
          allocFreshOddSym st dst { lo? := b.lo?.map (· * m), hi? := b.hi?.map (· * m) }
  | .andConst dst _ mask =>
      allocFreshOddSym st dst { lo? := some 0, hi? := some (Int.ofNat mask) }
  | .xorConst1 dst src =>
      match getRegExpr st src with
      | .const c =>
          if c = 0 then { st with regExprs := alistSet st.regExprs dst (.const 1) }
          else if c = 1 then { st with regExprs := alistSet st.regExprs dst (.const 0) }
          else allocFreshOddSym st dst {}
      | .symAdd _ _ =>
          allocFreshOddSym st dst {}
  | .cselectConst dst tVal fVal =>
      match sccKnownBool? st with
      | some true => { st with regExprs := alistSet st.regExprs dst (.const tVal) }
      | some false => { st with regExprs := alistSet st.regExprs dst (.const fVal) }
      | none =>
          allocFreshOddSym st dst { lo? := some (min tVal fVal), hi? := some (max tVal fVal) }
  | .cselectRegConst dst tReg fVal =>
      match sccKnownBool? st with
      | some true => { st with regExprs := alistSet st.regExprs dst (getRegExpr st tReg) }
      | some false => { st with regExprs := alistSet st.regExprs dst (.const fVal) }
      | none => allocFreshOddSym st dst {}
  | .clobber dst =>
      allocFreshOddSym st dst {}
  | .cmpRegConst kind src imm =>
      { st with sccVal := evalAffineCmp st kind (getRegExpr st src) (.const imm) }
  | .cmpRegReg kind lhs rhs =>
      { st with sccVal := evalAffineCmp st kind (getRegExpr st lhs) (getRegExpr st rhs) }
  | .clobberScc =>
      { st with sccVal := .none }

def runAbsScalarOps : AbsScalarState → List ScalarOp → AbsScalarState
  | st, [] => st
  | st, op :: ops => runAbsScalarOps (stepAbsScalar st op) ops

def computeRefinedBounds (b : SBounds) (kind : ScalarCmpKind) (rhs : Int) : SBounds :=
  match kind with
  | .eq => (b.tightenLo rhs).tightenHi rhs
  | .ne =>
      match b.lo?, b.hi? with
      | some lo, _ => if lo == rhs then b.tightenLo (rhs + 1) else
          match b.hi? with | some hi => if hi == rhs then b.tightenHi (rhs - 1) else b | none => b
      | none, some hi => if hi == rhs then b.tightenHi (rhs - 1) else b
      | none, none => b
  | .lt => b.tightenHi (rhs - 1)
  | .le => b.tightenHi rhs
  | .gt => b.tightenLo (rhs + 1)
  | .ge => b.tightenLo rhs

def refineSymBound (st : AbsScalarState) (kind : ScalarCmpKind) (sym : Nat) (rhs : Int) : AbsScalarState :=
  let b' := computeRefinedBounds (getSymBounds st sym) kind rhs
  if b'.isEmpty then { st with bot := true }
  else { st with symBounds := alistSet st.symBounds sym b' }

def assumeScc (st : AbsScalarState) (want : Bool) : AbsScalarState :=
  if st.bot then st else
  match st.sccVal with
  | .none => { st with sccVal := .constResult want }
  | .constResult b =>
      if b == want then st else { st with bot := true }
  | .symBound kind sym rhs =>
      let effKind := if want then kind else kind.negate
      let st' := refineSymBound st effKind sym rhs
      { st' with sccVal := .constResult want }

def transferEdge (st : AbsScalarState) (term : ScalarTerminator) (succ : Nat) : AbsScalarState :=
  if st.bot then st else
  match term with
  | .uncond ss =>
      if decide (succ ∈ ss) then st else { st with bot := true }
  | .condScc1 t f =>
      if t == f then
        if succ == t then st else { st with bot := true }
      else if succ == t then
        assumeScc st true
      else if succ == f then
        assumeScc st false
      else
        { st with bot := true }
  | .condScc0 t f =>
      if t == f then
        if succ == t then st else { st with bot := true }
      else if succ == t then
        assumeScc st false
      else if succ == f then
        assumeScc st true
      else
        { st with bot := true }

def checkPathInfeasibleAux (cfg : ScalarCfg) : AbsScalarState → Nat → List Nat → Bool
  | st, _, [] => st.bot
  | st, cur, next :: rest =>
      if st.bot then true else
      match cfg[cur]? with
      | none => true
      | some bb =>
          let stMid := runAbsScalarOps st bb.scalarOps
          let stNext := transferEdge stMid bb.term next
          if stNext.bot then true
          else checkPathInfeasibleAux cfg stNext next rest

/-- Decidable path-infeasibility checker: returns `true` when `path` is guaranteed unreachable
under ALL initial `SGPR` arguments and ALL memory load / oracle outcomes. -/
def checkScalarPathInfeasible (cfg : ScalarCfg) (path : List Nat) : Bool :=
  match path with
  | [] => true
  | b0 :: rest =>
      if b0 != 0 then true
      else checkPathInfeasibleAux cfg initAbsScalar b0 rest

/-! ## 3. Well-Formed Odd Symbol Invariant & Master Soundness Proof -/

def AffineExpr.eval (symEnv : Nat → Int) : AffineExpr → Int
  | .const c => c
  | .symAdd s d => symEnv s + d

def PendingCmp.sound (symEnv : Nat → Int) (scc : Bool) : PendingCmp → Prop
  | .none => True
  | .constResult b => scc = b
  | .symBound kind sym rhs => scc = kind.eval (symEnv sym) rhs

def oddSymLt (sym bound : Nat) : Prop :=
  sym % 2 = 0 ∨ sym < 2 * bound + 1

def exprOddWf (bound : Nat) : AffineExpr → Prop
  | .const _ => True
  | .symAdd s _ => oddSymLt s bound

def AbsOddWf (st : AbsScalarState) : Prop :=
  (∀ r e, alistGet? st.regExprs r = some e → exprOddWf st.nextFresh e) ∧
  (∀ s b, alistGet? st.symBounds s = some b → oddSymLt s st.nextFresh) ∧
  (match st.sccVal with | .symBound _ s _ => oddSymLt s st.nextFresh | _ => True)

def AbsSound (st : AbsScalarState) (sc : ConcreteScalar) : Prop :=
  st.bot = false ∧
  AbsOddWf st ∧
  ∃ symEnv : Nat → Int,
    (∀ r, sc.regs r = (getRegExpr st r).eval symEnv) ∧
    (∀ s, (getSymBounds st s).satisfies (symEnv s)) ∧
    st.sccVal.sound symEnv sc.scc

theorem oddSymLt_mono {s n : Nat} (h : oddSymLt s n) : oddSymLt s (n + 1) := by
  rcases h with hev | hlt
  · exact Or.inl hev
  · exact Or.inr (by omega)

theorem oddSymLt_neq_fresh {s n : Nat} (h : oddSymLt s n) : (s == 2 * n + 1) = false := by
  have hne : s ≠ 2 * n + 1 := by
    rcases h with hev | hlt <;> omega
  simp [hne]

theorem getRegExpr_oddSymLt {st : AbsScalarState} (hwf : AbsOddWf st) (r : Nat) :
    exprOddWf st.nextFresh (getRegExpr st r) := by
  unfold getRegExpr
  cases hg : alistGet? st.regExprs r with
  | none =>
      simp only [Option.getD, exprOddWf]
      exact Or.inl (by omega)
  | some e =>
      simp only [Option.getD]
      exact hwf.1 r e hg

private theorem ite_bot_false {α : Type} {b : Bool} (hb : b = false) (x y : α) :
    (if b = true then x else y) = y := by
  rw [hb]; rfl

theorem exprBounds_satisfies {st : AbsScalarState} {symEnv : Nat → Int}
    (hb : ∀ s, (getSymBounds st s).satisfies (symEnv s)) (e : AffineExpr) :
    (exprBounds st e).satisfies (e.eval symEnv) := by
  cases e with
  | const c => simp [exprBounds, AffineExpr.eval, SBounds.satisfies]
  | symAdd s d =>
      have hs := hb s
      unfold SBounds.satisfies at hs
      rcases hs with ⟨hlo, hhi⟩
      dsimp only [exprBounds, AffineExpr.eval, SBounds.satisfies]
      constructor
      · cases hgl : (getSymBounds st s).lo? with
        | none => dsimp only [Option.map]
        | some lo =>
            rw [hgl] at hlo
            dsimp only [Option.map] at hlo ⊢
            omega
      · cases hgh : (getSymBounds st s).hi? with
        | none => dsimp only [Option.map]
        | some hi =>
            rw [hgh] at hhi
            dsimp only [Option.map] at hhi ⊢
            omega

private theorem evalCmpLtBounds_sound {lb rb : SBounds} {x y : Int} {res : Bool}
    (hx : lb.satisfies x) (hy : rb.satisfies y)
    (he : evalCmpLtBounds lb rb = some res) :
    decide (x < y) = res := by
  rcases lb with ⟨llo, lhi⟩
  rcases rb with ⟨rlo, rhi⟩
  simp only [SBounds.satisfies] at hx hy
  unfold evalCmpLtBounds at he
  cases lhi <;> cases rlo <;> cases llo <;> cases rhi <;>
    dsimp only [] at he hx hy
  all_goals
    try (split at he <;> try split at he)
    all_goals
      try (injection he with hres; subst hres)
      try cases he
      try (by_cases hlt : x < y <;> simp_all <;> omega)

private theorem evalCmpLeBounds_sound {lb rb : SBounds} {x y : Int} {res : Bool}
    (hx : lb.satisfies x) (hy : rb.satisfies y)
    (he : evalCmpLeBounds lb rb = some res) :
    decide (x ≤ y) = res := by
  rcases lb with ⟨llo, lhi⟩
  rcases rb with ⟨rlo, rhi⟩
  simp only [SBounds.satisfies] at hx hy
  unfold evalCmpLeBounds at he
  cases lhi <;> cases rlo <;> cases llo <;> cases rhi <;>
    dsimp only [] at he hx hy
  all_goals
    try (split at he <;> try split at he)
    all_goals
      try (injection he with hres; subst hres)
      try cases he
      try (by_cases hle : x ≤ y <;> simp_all <;> omega)

private theorem evalCmpEqBounds_sound {lb rb : SBounds} {x y : Int} {res : Bool}
    (hx : lb.satisfies x) (hy : rb.satisfies y)
    (he : evalCmpEqBounds lb rb = some res) :
    decide (x = y) = res := by
  rcases lb with ⟨llo, lhi⟩
  rcases rb with ⟨rlo, rhi⟩
  simp only [SBounds.satisfies] at hx hy
  unfold evalCmpEqBounds at he
  cases llo <;> cases lhi <;> cases rlo <;> cases rhi <;>
    dsimp only [] at he hx hy
  all_goals
    try (split at he <;> try split at he)
    all_goals
      try (injection he with hres; subst hres)
      try cases he
      try (by_cases heq : x = y <;> simp_all <;> omega)

theorem evalCmpFromBounds_sound {kind : ScalarCmpKind} {lb rb : SBounds} {x y : Int} {res : Bool}
    (hx : lb.satisfies x) (hy : rb.satisfies y)
    (he : evalCmpFromBounds kind lb rb = some res) :
    kind.eval x y = res := by
  cases kind with
  | lt => exact evalCmpLtBounds_sound hx hy he
  | le => exact evalCmpLeBounds_sound hx hy he
  | gt =>
      have h := evalCmpLtBounds_sound hy hx he
      simpa [ScalarCmpKind.eval, gt_iff_lt] using h
  | ge =>
      have h := evalCmpLeBounds_sound hy hx he
      simpa [ScalarCmpKind.eval, ge_iff_le] using h
  | eq => exact evalCmpEqBounds_sound hx hy he
  | ne =>
      unfold evalCmpFromBounds at he
      cases hq : evalCmpEqBounds lb rb with
      | none => rw [hq] at he; cases he
      | some b =>
          rw [hq] at he
          simp only [Option.map] at he
          injection he with hres
          subst hres
          have heq := evalCmpEqBounds_sound hx hy hq
          by_cases hxy : x = y <;> simp_all [ScalarCmpKind.eval]

theorem evalAffineCmp_sound {st : AbsScalarState} {symEnv : Nat → Int}
    (hb : ∀ s, (getSymBounds st s).satisfies (symEnv s))
    (kind : ScalarCmpKind) (e1 e2 : AffineExpr)
    (he1 : exprOddWf st.nextFresh e1)
    (he2 : exprOddWf st.nextFresh e2) :
    (evalAffineCmp st kind e1 e2).sound symEnv (kind.eval (e1.eval symEnv) (e2.eval symEnv)) ∧
    (match evalAffineCmp st kind e1 e2 with
     | .symBound _ s _ => oddSymLt s st.nextFresh
     | _ => True) := by
  have hb1 := exprBounds_satisfies hb e1
  have hb2 := exprBounds_satisfies hb e2
  cases e1 with
  | const c1 =>
      cases e2 with
      | const c2 =>
          simp [evalAffineCmp, PendingCmp.sound, AffineExpr.eval]
      | symAdd sym d =>
          unfold evalAffineCmp
          dsimp only []
          cases hcb : evalCmpFromBounds kind (exprBounds st (.const c1)) (exprBounds st (.symAdd sym d)) with
          | some b =>
              exact ⟨evalCmpFromBounds_sound hb1 hb2 hcb, trivial⟩
          | none =>
              refine ⟨?_, he2⟩
              simp only [PendingCmp.sound, AffineExpr.eval]
              cases kind <;> simp [ScalarCmpKind.eval] <;> omega
  | symAdd s1 d1 =>
      cases e2 with
      | const c2 =>
          unfold evalAffineCmp
          dsimp only []
          cases hcb : evalCmpFromBounds kind (exprBounds st (.symAdd s1 d1)) (exprBounds st (.const c2)) with
          | some b =>
              exact ⟨evalCmpFromBounds_sound hb1 hb2 hcb, trivial⟩
          | none =>
              refine ⟨?_, he1⟩
              simp only [PendingCmp.sound, AffineExpr.eval]
              cases kind <;> simp [ScalarCmpKind.eval] <;> omega
      | symAdd s2 d2 =>
          unfold evalAffineCmp
          dsimp only []
          by_cases hss : s1 = s2
          · subst hss
            simp only [beq_self_eq_true, ↓reduceIte, PendingCmp.sound, AffineExpr.eval]
            refine ⟨?_, trivial⟩
            cases kind <;> simp [ScalarCmpKind.eval] <;> omega
          · have hssB : (s1 == s2) = false := by simp [hss]
            rw [hssB]
            simp only [Bool.false_eq_true, ↓reduceIte]
            cases hcb : evalCmpFromBounds kind (exprBounds st (.symAdd s1 d1)) (exprBounds st (.symAdd s2 d2)) with
            | some b =>
                exact ⟨evalCmpFromBounds_sound hb1 hb2 hcb, trivial⟩
            | none => exact ⟨trivial, trivial⟩

private theorem alistSet_oddWf_expr {xs : List (Nat × AffineExpr)} {n dst : Nat} {eNew : AffineExpr}
    (hwf : ∀ r e, alistGet? xs r = some e → exprOddWf n e)
    (heNew : exprOddWf n eNew) :
    ∀ r e, alistGet? (alistSet xs dst eNew) r = some e → exprOddWf n e := by
  intro r e hg
  by_cases hrd : r = dst
  · subst hrd
    rw [alistGet_set_same] at hg
    injection hg with heq
    subst heq
    exact heNew
  · have hne : (r == dst) = false := by simp [hrd]
    rw [alistGet_set_other _ _ hne] at hg
    exact hwf r e hg

private theorem allocFreshOddSym_sound {st : AbsScalarState} {sc : ConcreteScalar}
    {dst : Nat} {v : Int} {sb : SBounds}
    (hnb : st.bot = false) (hwf : AbsOddWf st)
    {symEnv : Nat → Int}
    (hregs : ∀ r, sc.regs r = (getRegExpr st r).eval symEnv)
    (hbnds : ∀ s, (getSymBounds st s).satisfies (symEnv s))
    (hscc : st.sccVal.sound symEnv sc.scc)
    (hvsb : sb.satisfies v) :
    AbsSound (allocFreshOddSym st dst sb) { sc with regs := updateReg sc.regs dst v, step := sc.step + 1 } := by
  let fresh := 2 * st.nextFresh + 1
  let symEnv' := updateReg symEnv fresh v
  refine ⟨hnb, ?_, ⟨symEnv', ?_, ?_, ?_⟩⟩
  · refine ⟨?_, ?_, ?_⟩
    · intro r e hg
      simp only [allocFreshOddSym] at hg ⊢
      by_cases hrd : r = dst
      · subst hrd
        rw [alistGet_set_same] at hg
        injection hg with heq
        subst heq
        exact Or.inr (by omega)
      · have hne : (r == dst) = false := by simp [hrd]
        rw [alistGet_set_other _ _ hne] at hg
        have h0 := hwf.1 r e hg
        cases e with
        | const _ => trivial
        | symAdd s _ => exact oddSymLt_mono h0
    · intro s b hg
      simp only [allocFreshOddSym] at hg ⊢
      by_cases hsf : s = fresh
      · subst hsf
        exact Or.inr (by dsimp [fresh]; omega)
      · have hne : (s == fresh) = false := by simp [hsf]
        have hne' : (s == 2 * st.nextFresh + 1) = false := hne
        rw [alistGet_set_other _ _ hne'] at hg
        exact oddSymLt_mono (hwf.2.1 s b hg)
    · simp only [allocFreshOddSym]
      cases hsccV : st.sccVal with
      | symBound k s rhs =>
          have h0 := hwf.2.2
          rw [hsccV] at h0
          exact oddSymLt_mono h0
      | _ => trivial
  · intro r
    by_cases hrd : r = dst
    · subst hrd
      have hsame : getRegExpr (allocFreshOddSym st r sb) r = .symAdd fresh 0 := by
        simp [allocFreshOddSym, getRegExpr, alistGet_set_same, fresh]
      rw [hsame]
      simp [AffineExpr.eval, symEnv', updateReg]
    · have hne : (r == dst) = false := by simp [hrd]
      simp only [updateReg, hne, Bool.false_eq_true, ↓reduceIte]
      rw [hregs r]
      have hOldWf := getRegExpr_oddSymLt hwf r
      have hSameExpr : getRegExpr (allocFreshOddSym st dst sb) r = getRegExpr st r := by
        simp [allocFreshOddSym, getRegExpr, alistGet_set_other _ _ hne]
      rw [hSameExpr]
      cases hge : getRegExpr st r with
      | const c => rfl
      | symAdd s d =>
          rw [hge] at hOldWf
          have hsf : (s == fresh) = false := oddSymLt_neq_fresh hOldWf
          simp [AffineExpr.eval, symEnv', updateReg, hsf]
  · intro s
    by_cases hsf : s = fresh
    · subst hsf
      have hsameB : getSymBounds (allocFreshOddSym st dst sb) fresh = sb := by
        simp [allocFreshOddSym, getSymBounds, alistGet_set_same, fresh]
      rw [hsameB]
      simpa [symEnv', updateReg] using hvsb
    · have hne : (s == fresh) = false := by simp [hsf]
      have hne' : (s == 2 * st.nextFresh + 1) = false := hne
      have hsameB : getSymBounds (allocFreshOddSym st dst sb) s = getSymBounds st s := by
        simp [allocFreshOddSym, getSymBounds, alistGet_set_other _ _ hne']
      rw [hsameB]
      cases hgb : alistGet? st.symBounds s with
      | none =>
          simp [getSymBounds, hgb, SBounds.satisfies]
      | some b =>
          have h0 := hwf.2.1 s b hgb
          have hsf2 : (s == fresh) = false := oddSymLt_neq_fresh h0
          have hbOld := hbnds s
          simp only [getSymBounds, hgb, Option.getD] at hbOld ⊢
          simpa [symEnv', updateReg, hsf2] using hbOld
  · simp only [allocFreshOddSym]
    cases hsccV : st.sccVal with
    | none => trivial
    | constResult b =>
        rw [hsccV] at hscc
        exact hscc
    | symBound k s rhs =>
        have h0 := hwf.2.2
        rw [hsccV] at h0 hscc
        have hsf : (s == fresh) = false := oddSymLt_neq_fresh h0
        simpa [PendingCmp.sound, symEnv', updateReg, hsf] using hscc

private theorem setRegExpr_sound {st : AbsScalarState} {sc : ConcreteScalar}
    (dst : Nat) (eNew : AffineExpr)
    (hnb : st.bot = false) (hwf : AbsOddWf st)
    {symEnv : Nat → Int}
    (hregs : ∀ r, sc.regs r = (getRegExpr st r).eval symEnv)
    (hbnds : ∀ s, (getSymBounds st s).satisfies (symEnv s))
    (hscc : st.sccVal.sound symEnv sc.scc)
    (heWf : exprOddWf st.nextFresh eNew) :
    AbsSound { st with regExprs := alistSet st.regExprs dst eNew }
      { sc with regs := updateReg sc.regs dst (eNew.eval symEnv), step := sc.step + 1 } := by
  refine ⟨hnb, ⟨alistSet_oddWf_expr hwf.1 heWf, hwf.2.1, hwf.2.2⟩, ⟨symEnv, ?_, hbnds, hscc⟩⟩
  intro r
  by_cases hrd : r = dst
  · subst hrd
    simp [updateReg, getRegExpr, alistGet_set_same]
  · have hne : (r == dst) = false := by simp [hrd]
    simp [updateReg, hne, getRegExpr, alistGet_set_other _ _ hne, hregs r]

theorem stepAbsScalar_sound (oracle : Nat → Int) {st : AbsScalarState} {sc : ConcreteScalar}
    (op : ScalarOp) (hs : AbsSound st sc) :
    AbsSound (stepAbsScalar st op) (stepConcreteScalar oracle sc op) := by
  rcases hs with ⟨hnb, hwf, ⟨symEnv, hregs, hbnds, hscc⟩⟩
  cases op with
  | movConst dst imm =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      exact setRegExpr_sound dst (.const imm) hnb hwf hregs hbnds hscc trivial
  | movReg dst src =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      rw [hregs src]
      exact setRegExpr_sound dst (getRegExpr st src) hnb hwf hregs hbnds hscc (getRegExpr_oddSymLt hwf src)
  | addConst dst src imm =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      have hsrc := hregs src
      have heWf := getRegExpr_oddSymLt hwf src
      cases hge : getRegExpr st src with
      | const c =>
          rw [hge] at hsrc
          dsimp only [AffineExpr.eval] at hsrc
          rw [hsrc]
          exact setRegExpr_sound dst (.const (c + imm)) hnb hwf hregs hbnds hscc trivial
      | symAdd s d =>
          rw [hge] at hsrc heWf
          dsimp only [AffineExpr.eval] at hsrc
          have hadd : symEnv s + d + imm = (AffineExpr.symAdd s (d + imm)).eval symEnv := by
            simp [AffineExpr.eval]; omega
          rw [hsrc, hadd]
          exact setRegExpr_sound dst (.symAdd s (d + imm)) hnb hwf hregs hbnds hscc heWf
  | shlConst dst src sh =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      let m : Int := Int.ofNat (1 <<< sh)
      have hmNonneg : (0 : Int) ≤ m := Int.natCast_nonneg _
      have hsrc := hregs src
      cases hge : getRegExpr st src with
      | const c =>
          rw [hge] at hsrc
          dsimp only [AffineExpr.eval] at hsrc
          rw [hsrc]
          exact setRegExpr_sound dst (.const (c * m)) hnb hwf hregs hbnds hscc trivial
      | symAdd s d =>
          dsimp only []
          have hbs := exprBounds_satisfies hbnds (.symAdd s d)
          rw [hge] at hsrc
          rw [← hsrc] at hbs
          rcases hbs with ⟨hlo, hhi⟩
          refine allocFreshOddSym_sound hnb hwf hregs hbnds hscc ⟨?_, ?_⟩
          · cases hglo : (exprBounds st (.symAdd s d)).lo? with
            | none => dsimp only [Option.map]
            | some lo =>
                rw [hglo] at hlo
                dsimp only [Option.map] at hlo ⊢
                exact Int.mul_le_mul_of_nonneg_right hlo hmNonneg
          · cases hghi : (exprBounds st (.symAdd s d)).hi? with
            | none => dsimp only [Option.map]
            | some hi =>
                rw [hghi] at hhi
                dsimp only [Option.map] at hhi ⊢
                exact Int.mul_le_mul_of_nonneg_right hhi hmNonneg
  | andConst dst _ mask =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      let raw := oracle sc.step
      let bounded : Int := Int.ofNat (raw.toNat % (mask + 1))
      have hlt : raw.toNat % (mask + 1) < mask + 1 := Nat.mod_lt _ (Nat.succ_pos mask)
      have hsat : ({ lo? := some 0, hi? := some (Int.ofNat mask) } : SBounds).satisfies bounded := by
        dsimp only [SBounds.satisfies, bounded]
        exact ⟨Int.natCast_nonneg _, Int.ofNat_le.mpr (Nat.le_of_lt_succ hlt)⟩
      exact allocFreshOddSym_sound hnb hwf hregs hbnds hscc hsat
  | xorConst1 dst src =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      have hsrc := hregs src
      cases hge : getRegExpr st src with
      | const c =>
          rw [hge] at hsrc
          dsimp only [AffineExpr.eval] at hsrc
          by_cases hc0 : c = 0
          · subst hc0
            simp only [↓reduceIte, hsrc]
            exact setRegExpr_sound dst (.const 1) hnb hwf hregs hbnds hscc trivial
          · by_cases hc1 : c = 1
            · subst hc1
              simp only [hc0, ↓reduceIte, hsrc]
              exact setRegExpr_sound dst (.const 0) hnb hwf hregs hbnds hscc trivial
            · simp only [hc0, hc1, ↓reduceIte, hsrc]
              exact allocFreshOddSym_sound hnb hwf hregs hbnds hscc ⟨trivial, trivial⟩
      | symAdd s d =>
          dsimp only []
          exact allocFreshOddSym_sound hnb hwf hregs hbnds hscc ⟨trivial, trivial⟩
  | cselectConst dst tVal fVal =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      cases hkn : sccKnownBool? st with
      | some b =>
          have hsccEq : sc.scc = b := by
            unfold sccKnownBool? at hkn
            cases hv : st.sccVal <;> rw [hv] at hkn hscc <;> try cases hkn
            exact hscc
          cases b with
          | false =>
              dsimp only []
              rw [hsccEq]
              simp only [Bool.false_eq_true, ↓reduceIte]
              rw [← hsccEq]
              exact setRegExpr_sound dst (.const fVal) hnb hwf hregs hbnds hscc trivial
          | true =>
              dsimp only []
              rw [hsccEq]
              simp only [↓reduceIte]
              rw [← hsccEq]
              exact setRegExpr_sound dst (.const tVal) hnb hwf hregs hbnds hscc trivial
      | none =>
          dsimp only []
          have hsat : ({ lo? := some (min tVal fVal), hi? := some (max tVal fVal) } : SBounds).satisfies
              (if sc.scc then tVal else fVal) := by
            cases sc.scc <;> simp [SBounds.satisfies] <;> omega
          exact allocFreshOddSym_sound hnb hwf hregs hbnds hscc hsat
  | cselectRegConst dst tReg fVal =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      cases hkn : sccKnownBool? st with
      | some b =>
          have hsccEq : sc.scc = b := by
            unfold sccKnownBool? at hkn
            cases hv : st.sccVal <;> rw [hv] at hkn hscc <;> try cases hkn
            exact hscc
          cases b with
          | false =>
              dsimp only []
              rw [hsccEq]
              simp only [Bool.false_eq_true, ↓reduceIte]
              rw [← hsccEq]
              exact setRegExpr_sound dst (.const fVal) hnb hwf hregs hbnds hscc trivial
          | true =>
              dsimp only []
              rw [hsccEq]
              simp only [↓reduceIte]
              rw [← hsccEq, hregs tReg]
              exact setRegExpr_sound dst (getRegExpr st tReg) hnb hwf hregs hbnds hscc (getRegExpr_oddSymLt hwf tReg)
      | none =>
          dsimp only []
          exact allocFreshOddSym_sound hnb hwf hregs hbnds hscc ⟨trivial, trivial⟩
  | clobber dst =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      exact allocFreshOddSym_sound hnb hwf hregs hbnds hscc ⟨trivial, trivial⟩
  | cmpRegConst kind src imm =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      have ⟨hcSnd, hcWf⟩ := evalAffineCmp_sound hbnds kind (getRegExpr st src) (.const imm)
        (getRegExpr_oddSymLt hwf src) trivial
      refine ⟨hnb, ⟨hwf.1, hwf.2.1, hcWf⟩, ⟨symEnv, hregs, hbnds, ?_⟩⟩
      simpa [hregs src, AffineExpr.eval] using hcSnd
  | cmpRegReg kind lhs rhs =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      have ⟨hcSnd, hcWf⟩ := evalAffineCmp_sound hbnds kind (getRegExpr st lhs) (getRegExpr st rhs)
        (getRegExpr_oddSymLt hwf lhs) (getRegExpr_oddSymLt hwf rhs)
      refine ⟨hnb, ⟨hwf.1, hwf.2.1, hcWf⟩, ⟨symEnv, hregs, hbnds, ?_⟩⟩
      simpa [hregs lhs, hregs rhs] using hcSnd
  | clobberScc =>
      unfold stepAbsScalar stepConcreteScalar
      rw [ite_bot_false hnb]
      dsimp only []
      exact ⟨hnb, ⟨hwf.1, hwf.2.1, trivial⟩, ⟨symEnv, hregs, hbnds, trivial⟩⟩

theorem runAbsScalarOps_sound (oracle : Nat → Int) {st : AbsScalarState} {sc : ConcreteScalar}
    (ops : List ScalarOp) (hs : AbsSound st sc) :
    AbsSound (runAbsScalarOps st ops) (runConcreteScalarOps oracle sc ops) := by
  induction ops generalizing st sc with
  | nil => exact hs
  | cons op rest ih =>
      exact ih (stepAbsScalar_sound oracle op hs)

private theorem computeRefinedBounds_satisfies {b : SBounds} {v rhs : Int} {kind : ScalarCmpKind}
    (hb : b.satisfies v) (hk : kind.eval v rhs = true) :
    (computeRefinedBounds b kind rhs).satisfies v := by
  unfold computeRefinedBounds
  cases kind with
  | eq =>
      simp only [ScalarCmpKind.eval, decide_eq_true_eq] at hk
      subst hk
      exact SBounds.satisfies_tightenHi (SBounds.satisfies_tightenLo hb (Int.le_refl _)) (Int.le_refl _)
  | lt =>
      simp only [ScalarCmpKind.eval, decide_eq_true_eq] at hk
      exact SBounds.satisfies_tightenHi hb (by omega)
  | le =>
      simp only [ScalarCmpKind.eval, decide_eq_true_eq] at hk
      exact SBounds.satisfies_tightenHi hb hk
  | gt =>
      simp only [ScalarCmpKind.eval, decide_eq_true_eq] at hk
      exact SBounds.satisfies_tightenLo hb (by omega)
  | ge =>
      simp only [ScalarCmpKind.eval, decide_eq_true_eq] at hk
      exact SBounds.satisfies_tightenLo hb hk
  | ne =>
      simp only [ScalarCmpKind.eval, decide_eq_true_eq] at hk
      rcases b with ⟨lo?, hi?⟩
      cases lo? with
      | none =>
          cases hi? with
          | none => exact hb
          | some hi =>
              dsimp only []
              by_cases hhr : hi = rhs
              · subst hhr
                simp only [beq_self_eq_true, ↓reduceIte]
                have hvh : v ≤ hi := hb.2
                exact SBounds.satisfies_tightenHi hb (by omega)
              · have hne : (hi == rhs) = false := by simp [hhr]
                simp [hne, hb]
      | some lo =>
          dsimp only []
          by_cases hlr : lo = rhs
          · subst hlr
            simp only [beq_self_eq_true, ↓reduceIte]
            have hlv : lo ≤ v := hb.1
            exact SBounds.satisfies_tightenLo hb (by omega)
          · have hne : (lo == rhs) = false := by simp [hlr]
            simp only [hne, Bool.false_eq_true, ↓reduceIte]
            cases hi? with
            | none => exact hb
            | some hi =>
                by_cases hhr : hi = rhs
                · subst hhr
                  simp only [beq_self_eq_true, ↓reduceIte]
                  have hvh : v ≤ hi := hb.2
                  exact SBounds.satisfies_tightenHi hb (by omega)
                · have hne2 : (hi == rhs) = false := by simp [hhr]
                  simp [hne2, hb]

theorem assumeScc_sound {st : AbsScalarState} {sc : ConcreteScalar} {want : Bool}
    (hs : AbsSound st sc) (hwant : sc.scc = want) :
    AbsSound (assumeScc st want) sc := by
  rcases hs with ⟨hnb, hwf, ⟨symEnv, hregs, hbnds, hscc⟩⟩
  unfold assumeScc
  rw [ite_bot_false hnb]
  cases hv : st.sccVal with
  | none =>
      dsimp only []
      exact ⟨hnb, ⟨hwf.1, hwf.2.1, trivial⟩, ⟨symEnv, hregs, hbnds, hwant⟩⟩
  | constResult b =>
      dsimp only []
      rw [hv] at hscc
      simp only [PendingCmp.sound] at hscc
      have hbw : (b == want) = true := by rw [← hscc, hwant]; simp
      rw [hbw]
      simp only [↓reduceIte]
      exact ⟨hnb, hwf, ⟨symEnv, hregs, hbnds, by rw [hv]; exact hscc⟩⟩
  | symBound kind sym rhs =>
      dsimp only []
      have hsymWf : oddSymLt sym st.nextFresh := by
        have h0 := hwf.2.2; rw [hv] at h0; exact h0
      rw [hv] at hscc
      simp only [PendingCmp.sound] at hscc
      let effKind := if want then kind else kind.negate
      have heffTrue : effKind.eval (symEnv sym) rhs = true := by
        cases want with
        | false =>
            simp only [effKind, Bool.false_eq_true, ↓reduceIte]
            rw [ScalarCmpKind.eval_negate, ← hscc, hwant]
            rfl
        | true =>
            simp only [effKind, ↓reduceIte]
            rw [← hscc, hwant]
      let b' := computeRefinedBounds (getSymBounds st sym) effKind rhs
      have hbSat : b'.satisfies (symEnv sym) := computeRefinedBounds_satisfies (hbnds sym) heffTrue
      unfold refineSymBound
      change AbsSound
        { (if b'.isEmpty = true then { st with bot := true }
           else { st with symBounds := alistSet st.symBounds sym b' }) with
          sccVal := .constResult want } sc
      cases hem : b'.isEmpty with
      | true =>
          exact False.elim (SBounds.not_satisfies_of_isEmpty hem hbSat)
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          refine ⟨hnb, ⟨hwf.1, ?_, trivial⟩, ⟨symEnv, hregs, ?_, hwant⟩⟩
          · intro s b hg
            by_cases hss : s = sym
            · subst hss; exact hsymWf
            · have hne : (s == sym) = false := by simp [hss]
              rw [alistGet_set_other _ _ hne] at hg
              exact hwf.2.1 s b hg
          · intro s
            by_cases hss : s = sym
            · subst hss
              unfold getSymBounds
              dsimp only []
              rw [alistGet_set_same]
              exact hbSat
            · have hne : (s == sym) = false := by simp [hss]
              have hsameB : getSymBounds { st with symBounds := alistSet st.symBounds sym b', sccVal := .constResult want } s =
                  getSymBounds st s := by
                simp [getSymBounds, alistGet_set_other _ _ hne]
              rw [hsameB]
              exact hbnds s

theorem transferEdge_sound {st : AbsScalarState} {sc : ConcreteScalar}
    {term : ScalarTerminator} {succ : Nat}
    (hs : AbsSound st sc) (hbr : branchAllows term sc.scc succ = true) :
    AbsSound (transferEdge st term succ) sc := by
  rcases hs with ⟨hnb, hwf, hex⟩
  have hsFull : AbsSound st sc := ⟨hnb, hwf, hex⟩
  unfold transferEdge
  rw [ite_bot_false hnb]
  cases term with
  | uncond ss =>
      dsimp only []
      dsimp only [branchAllows] at hbr
      rw [hbr]
      exact hsFull
  | condScc1 t f =>
      dsimp only []
      dsimp only [branchAllows] at hbr
      by_cases htf : t = f
      · subst htf
        have hst : (succ == t) = true := by cases sc.scc <;> simpa using hbr
        simp [hst, hsFull]
      · have htfB : (t == f) = false := by simp [htf]
        rw [htfB]
        simp only [Bool.false_eq_true, ↓reduceIte]
        cases hsccB : sc.scc with
        | true =>
            rw [hsccB] at hbr
            simp only [↓reduceIte] at hbr
            rw [hbr]
            simp only [↓reduceIte]
            exact assumeScc_sound hsFull hsccB
        | false =>
            rw [hsccB] at hbr
            simp only [Bool.false_eq_true, ↓reduceIte] at hbr
            have hsuF : succ = f := of_decide_eq_true hbr
            subst hsuF
            have hftB : (succ == t) = false := by
              have hne : succ ≠ t := fun h => htf h.symm
              simp [hne]
            rw [hftB]
            simp only [Bool.false_eq_true, ↓reduceIte, beq_self_eq_true]
            exact assumeScc_sound hsFull hsccB
  | condScc0 t f =>
      dsimp only []
      dsimp only [branchAllows] at hbr
      by_cases htf : t = f
      · subst htf
        have hst : (succ == t) = true := by cases sc.scc <;> simpa using hbr
        simp [hst, hsFull]
      · have htfB : (t == f) = false := by simp [htf]
        rw [htfB]
        simp only [Bool.false_eq_true, ↓reduceIte]
        cases hsccB : sc.scc with
        | false =>
            rw [hsccB] at hbr
            simp only [Bool.not_false, ↓reduceIte] at hbr
            rw [hbr]
            simp only [↓reduceIte]
            exact assumeScc_sound hsFull hsccB
        | true =>
            rw [hsccB] at hbr
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr
            have hsuF : succ = f := of_decide_eq_true hbr
            subst hsuF
            have hftB : (succ == t) = false := by
              have hne : succ ≠ t := fun h => htf h.symm
              simp [hne]
            rw [hftB]
            simp only [Bool.false_eq_true, ↓reduceIte, beq_self_eq_true]
            exact assumeScc_sound hsFull hsccB

theorem checkPathInfeasibleAux_sound {cfg : ScalarCfg} {oracle : Nat → Int}
    {st : AbsScalarState} {sc : ConcreteScalar} {cur : Nat} {rest : List Nat}
    (hs : AbsSound st sc)
    (hinf : checkPathInfeasibleAux cfg st cur rest = true)
    (hfeas : ConcreteScalarPathAux cfg oracle sc cur rest) : False := by
  induction rest generalizing st sc cur with
  | nil =>
      unfold checkPathInfeasibleAux at hinf
      rw [hs.1] at hinf
      cases hinf
  | cons next tail ih =>
      obtain ⟨bb, hbb, hbr, htail⟩ := hfeas
      unfold checkPathInfeasibleAux at hinf
      rw [hs.1] at hinf
      simp only [Bool.false_eq_true, ↓reduceIte] at hinf
      rw [hbb] at hinf
      dsimp only [] at hinf
      have hsMid := runAbsScalarOps_sound oracle bb.scalarOps hs
      have hsNext := transferEdge_sound hsMid hbr
      rw [hsNext.1] at hinf
      simp only [Bool.false_eq_true, ↓reduceIte] at hinf
      exact ih hsNext hinf htail

theorem initAbsScalar_sound (sc₀ : ConcreteScalar) : AbsSound initAbsScalar sc₀ := by
  refine ⟨rfl, ⟨?_, ?_, trivial⟩, ⟨fun s => sc₀.regs (s / 2), ?_, ?_, trivial⟩⟩
  · intro _ _ hg; cases hg
  · intro _ _ hg; cases hg
  · intro r
    have hdiv : (2 * r) / 2 = r := by omega
    simp [initAbsScalar, getRegExpr, alistGet?, AffineExpr.eval, hdiv]
  · intro _
    simp [initAbsScalar, getSymBounds, alistGet?, SBounds.satisfies]

/-- Master constructive soundness theorem for path-sensitive scalar branch pruning:
if `checkScalarPathInfeasible cfg path = true`, then for EVERY initial scalar state `sc₀`
(all runtime kernel arguments) and EVERY memory/load oracle `oracle`, `path` is dynamically
unreachable! -/
theorem checkScalarPathInfeasible_sound {cfg : ScalarCfg} {path : List Nat}
    (h : checkScalarPathInfeasible cfg path = true) :
    ∀ (oracle : Nat → Int) (sc₀ : ConcreteScalar),
      ¬ ConcreteScalarPathFeasible cfg oracle sc₀ path := by
  intro oracle sc₀ hfeas
  cases path with
  | nil => exact hfeas
  | cons b0 rest =>
      rcases hfeas with ⟨hb0, haux⟩
      subst hb0
      unfold checkScalarPathInfeasible at h
      simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
      exact checkPathInfeasibleAux_sound (initAbsScalar_sound sc₀) h haux

/-- Certified regression example mirroring dense `fmha_v4_fwd`:
* Block 0 computes `s38 := s7 + 32` and `s39 := 0`, then guards `s_cmp_le s7, 0; s_cbranch_scc1 exit(3)`
  (fallthrough to Block 1 refines `s7 ≥ 1`).
* Block 1 advances `s39 := s39 + 32` (`= 32`) and checks `s_cmp_lt s39, s38; s_cbranch_scc0 bugTail(2) else loop(1)`.
* `checkScalarPathInfeasible` proves the `[0, 1, 2]` bypass into `bugTail(2)` is **100% unreachable**! -/
theorem dense_fmha_bypass_infeasible_certified :
    let b0 : ScalarBasicBlock := {
      scalarOps := [.addConst 38 7 32, .movConst 39 0, .cmpRegConst .le 7 0]
      term := .condScc1 3 1
    }
    let b1 : ScalarBasicBlock := {
      scalarOps := [.addConst 39 39 32, .cmpRegReg .lt 39 38]
      term := .condScc0 2 1
    }
    let b2 : ScalarBasicBlock := { scalarOps := [], term := .uncond [] }
    let b3 : ScalarBasicBlock := { scalarOps := [], term := .uncond [] }
    checkScalarPathInfeasible [b0, b1, b2, b3] [0, 1, 2] = true := by
  decide

end OpLean.AMDGPU
