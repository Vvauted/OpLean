/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.HighLevelSem
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Tactic.Ring

/-!
# Unified MathTileIR (`OpLean.Tile.TileIR`)

Core L3 pure-functional SSA/DAG intermediate representation for **OpLean v2**:

1. **12 Orthogonal Combinators (`TileExpr`)**:
   - `input`, `scalarConst`, `broadcast`, `cast`, `unary`, `binary`, `whereExpr`,
     `reduce`, `scan`, `dot`, `letBind`, `varRef`.
   - Completely decoupled from threads, pointers, barriers, and operator name strings.
2. **Three Single-Source Total Interpreters**:
   - `TileExpr.denoteReal`: Exact real-number (`ℝ`) tensor semantics (`Fin env.n → ℝ`).
   - `TileKernel.costModel`: Compositional HBM traffic / pass / op cost algebra (`TileCost`).
   - `TileKernel.lowerToHlSpecWithMap`: Deterministic lowering to L2 `HlKernelSpec` with
     `(hlReg, tileNodeId)` provenance for CEGR counterexample localization.
3. **Structured Non-Template Operator Catalog**:
   - All 4 repaired operators (`tileLogCumSumExp`, `tileCumprodBackward`, `tileGroupNormSilu`,
     `tileGroupNormBackward`) plus 2 newly composed operators (`tileFusedResidualRmsNorm`,
     `tileOnlineSoftmax`), each carrying a kernel-checked `HlKernelSafe` proof.
-/

@[expose] public section

namespace OpLean.Tile

-- ===========================================================================
-- 1. Core Orthogonal Combinators (`TileExpr` & `TileKernel`)
-- ===========================================================================

inductive TileAxis where
  | batch
  | row
  | col
  | reduceAxis
  deriving Repr, DecidableEq, Inhabited

inductive TileUnaryOp where
  | neg
  | abs
  | exp
  | exp2
  | log
  | log2
  | sqrt
  | rsqrt
  | sigmoid
  | silu
  | cos
  | sin
  deriving Repr, DecidableEq, Inhabited

inductive MathBinOp where
  | add
  | sub
  | mul
  | div
  | max
  | min
  | eq
  | ne
  | lt
  deriving Repr, DecidableEq, Inhabited

inductive TileScanOp where
  | cumsumFwd
  | cumsumRev
  | cumprodFwd
  | causalOnlineLse
  deriving Repr, DecidableEq, Inhabited

/-- Symbolic constant values representable at L3 without losing exact `ℝ` algebra.
`sliceLen` denotes the positive reduction extent `N = env.n`; `laneIdx` denotes valid lane offsets
`0, 1, ..., N - 1` inside `[0, N)`. -/
inductive TileConstVal where
  | rat (num : Int) (den : Nat)
  | sliceLen
  | laneIdx
  | param (paramId : Nat)
  | negInf
  | posInf
  deriving Repr, DecidableEq, Inhabited

/-- Pure functional Tile expression DAG (12 orthogonal combinators). -/
inductive TileExpr where
  | input       (tensorId : Nat) (fmt : HlFloatFmt) (hasMask : Bool) (pad : HlPadVal) (axesMask : Nat)
  | scalarConst (val : TileConstVal) (fmt : HlFloatFmt) (padHint : HlPadVal)
  | broadcast   (arg : TileExpr) (axesMask : Nat)
  | cast        (arg : TileExpr) (targetFmt : HlFloatFmt)
  | unary       (op : TileUnaryOp) (arg : TileExpr)
  | binary      (op : MathBinOp) (lhs rhs : TileExpr)
  | whereExpr   (cond tVal fVal : TileExpr) (restoresTail : Bool)
  | reduce      (kind : HlReduceKind) (arg : TileExpr) (keepDims : Bool)
  | scan        (kind : TileScanOp) (arg : TileExpr)
  | dot         (lhs rhs acc : TileExpr) (outFmt : HlFloatFmt)
  | letBind     (varId : Nat) (rhs body : TileExpr)
  | varRef      (varId : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- Addressing mode metadata kept at the `MathTileKernel` boundary (invisible to L3 `ℝ` math). -/
inductive TileTensorAccess where
  | slice1D
  | channelDiv (divParamId : Nat)
  | scalarPerCta
  | scalarPerChannelAtomic
  deriving Repr, DecidableEq, Inhabited

structure TileTensorDecl where
  id     : Nat
  fmt    : HlFloatFmt := .fp32
  name   : String := ""
  access : TileTensorAccess := .slice1D
  isOutput : Bool := false
  deriving Repr, DecidableEq, Inhabited

structure MathTileKernel where
  name       : String
  gridAxes   : Nat := 1
  tensors    : List TileTensorDecl := []
  paramCount : Nat := 0
  outputs    : List (Nat × TileExpr) := []
  deriving Repr, DecidableEq, Inhabited

-- ===========================================================================
-- 2. Pure Structural Helpers (`inferFmt`, `isTileExpr`, `usesVar`, `maxVarId`)
-- ===========================================================================

def tileConstValBeq : TileConstVal → TileConstVal → Bool
  | .rat n1 d1, .rat n2 d2 => decide (n1 = n2) && Nat.beq d1 d2
  | .sliceLen, .sliceLen | .laneIdx, .laneIdx | .negInf, .negInf | .posInf, .posInf => true
  | .param a, .param b => Nat.beq a b
  | _, _ => false

def tileUnaryBeq : TileUnaryOp → TileUnaryOp → Bool
  | .neg, .neg | .abs, .abs | .exp, .exp | .exp2, .exp2 | .log, .log | .log2, .log2
  | .sqrt, .sqrt | .rsqrt, .rsqrt | .sigmoid, .sigmoid | .silu, .silu
  | .cos, .cos | .sin, .sin => true
  | _, _ => false

def mathBinBeq : MathBinOp → MathBinOp → Bool
  | .add, .add | .sub, .sub | .mul, .mul | .div, .div | .max, .max
  | .min, .min | .eq, .eq | .ne, .ne | .lt, .lt => true
  | _, _ => false

def tileScanBeq : TileScanOp → TileScanOp → Bool
  | .cumsumFwd, .cumsumFwd | .cumsumRev, .cumsumRev
  | .cumprodFwd, .cumprodFwd | .causalOnlineLse, .causalOnlineLse => true
  | _, _ => false

def tileExprBeq : TileExpr → TileExpr → Bool
  | .input i1 f1 m1 p1 a1, .input i2 f2 m2 p2 a2 =>
      Nat.beq i1 i2 && hlFloatFmtBeq f1 f2 && Bool.beq m1 m2 && hlPadBeq p1 p2 && Nat.beq a1 a2
  | .scalarConst v1 f1 p1, .scalarConst v2 f2 p2 =>
      tileConstValBeq v1 v2 && hlFloatFmtBeq f1 f2 && hlPadBeq p1 p2
  | .broadcast a1 m1, .broadcast a2 m2 => Nat.beq m1 m2 && tileExprBeq a1 a2
  | .cast a1 f1, .cast a2 f2 => hlFloatFmtBeq f1 f2 && tileExprBeq a1 a2
  | .unary o1 a1, .unary o2 a2 => tileUnaryBeq o1 o2 && tileExprBeq a1 a2
  | .binary o1 l1 r1, .binary o2 l2 r2 => mathBinBeq o1 o2 && tileExprBeq l1 l2 && tileExprBeq r1 r2
  | .whereExpr c1 t1 f1 r1, .whereExpr c2 t2 f2 r2 =>
      Bool.beq r1 r2 && tileExprBeq c1 c2 && tileExprBeq t1 t2 && tileExprBeq f1 f2
  | .reduce k1 a1 kd1, .reduce k2 a2 kd2 =>
      hlReduceKindBeq k1 k2 && Bool.beq kd1 kd2 && tileExprBeq a1 a2
  | .scan k1 a1, .scan k2 a2 => tileScanBeq k1 k2 && tileExprBeq a1 a2
  | .dot l1 r1 a1 f1, .dot l2 r2 a2 f2 =>
      hlFloatFmtBeq f1 f2 && tileExprBeq l1 l2 && tileExprBeq r1 r2 && tileExprBeq a1 a2
  | .letBind v1 r1 b1, .letBind v2 r2 b2 =>
      Nat.beq v1 v2 && tileExprBeq r1 r2 && tileExprBeq b1 b2
  | .varRef v1, .varRef v2 => Nat.beq v1 v2
  | _, _ => false

def tileExprBeqList : TileExpr → TileExpr → Bool := tileExprBeq

def TileConstVal.isZero : TileConstVal → Bool
  | .rat n _ => n == 0
  | _ => false

def TileConstVal.isOne : TileConstVal → Bool
  | .rat n d => (d == 1 && n == 1) || (d != 0 && n == Int.ofNat d)
  | _ => false

def TileConstVal.isPos : TileConstVal → Bool
  | .rat n d => n > 0 && d != 0
  | .sliceLen => true
  | .param _ => true
  | _ => false

def TileExpr.inferFmt : TileExpr → HlFloatFmt
  | .input _ fmt _ _ _ => fmt
  | .scalarConst _ fmt _ => fmt
  | .broadcast arg _ => arg.inferFmt
  | .cast _ targetFmt => targetFmt
  | .unary op arg =>
      match op with
      | .neg | .abs => arg.inferFmt
      | _ => if hlFloatFmtBeq arg.inferFmt .fp64 then .fp64 else .fp32
  | .binary op lhs rhs =>
      match op with
      | .eq | .ne | .lt => .boolTy
      | _ => lhs.inferFmt.promote rhs.inferFmt
  | .whereExpr _ t f _ => t.inferFmt.promote f.inferFmt
  | .reduce _ arg _ => arg.inferFmt
  | .scan kind arg =>
      match kind with
      | .causalOnlineLse => if hlFloatFmtBeq arg.inferFmt .fp64 then .fp64 else .fp32
      | _ => arg.inferFmt
  | .dot _ _ _ outFmt => outFmt
  | .letBind _ _ body => body.inferFmt
  | .varRef _ => .fp32

def tileExprBeqIsTileWith (varIsTile : Nat → Bool) : TileExpr → Bool
  | .input _ _ _ _ axesMask => !(Nat.beq axesMask 0)
  | .scalarConst v _ _ => match v with | .laneIdx => true | _ => false
  | .broadcast a axesMask => !(Nat.beq axesMask 0) || tileExprBeqIsTileWith varIsTile a
  | .cast a _ => tileExprBeqIsTileWith varIsTile a
  | .unary _ a => tileExprBeqIsTileWith varIsTile a
  | .binary _ l r => tileExprBeqIsTileWith varIsTile l || tileExprBeqIsTileWith varIsTile r
  | .whereExpr c t f _ =>
      tileExprBeqIsTileWith varIsTile c || tileExprBeqIsTileWith varIsTile t || tileExprBeqIsTileWith varIsTile f
  | .reduce _ _ _ => false
  | .scan _ _ => true
  | .dot _ _ _ _ => true
  | .letBind vid rhs body =>
      let rhsTile := tileExprBeqIsTileWith varIsTile rhs
      tileExprBeqIsTileWith (fun v => if Nat.beq v vid then rhsTile else varIsTile v) body
  | .varRef vid => varIsTile vid

def TileExpr.isTileExpr (e : TileExpr) : Bool :=
  tileExprBeqIsTileWith (fun _ => false) e

def TileExpr.usesCausalOnlineLse : TileExpr → Bool
  | .scan .causalOnlineLse _ => true
  | .broadcast a _ | .cast a _ | .unary _ a | .reduce _ a _ | .scan _ a => a.usesCausalOnlineLse
  | .binary _ l r => l.usesCausalOnlineLse || r.usesCausalOnlineLse
  | .whereExpr c t f _ => c.usesCausalOnlineLse || t.usesCausalOnlineLse || f.usesCausalOnlineLse
  | .dot l r a _ => l.usesCausalOnlineLse || r.usesCausalOnlineLse || a.usesCausalOnlineLse
  | .letBind _ r b => r.usesCausalOnlineLse || b.usesCausalOnlineLse
  | .input .. | .scalarConst .. | .varRef .. => false

def TileExpr.usesVar (vid : Nat) : TileExpr → Bool
  | .varRef v => v == vid
  | .letBind v rhs body => rhs.usesVar vid || (if v == vid then false else body.usesVar vid)
  | .broadcast a _ | .cast a _ | .unary _ a | .reduce _ a _ | .scan _ a => a.usesVar vid
  | .binary _ l r => l.usesVar vid || r.usesVar vid
  | .whereExpr c t f _ => c.usesVar vid || t.usesVar vid || f.usesVar vid
  | .dot l r a _ => l.usesVar vid || r.usesVar vid || a.usesVar vid
  | .input .. | .scalarConst .. => false

/-- Any variable ID appearing as either a binder or reference in `e`. -/
def TileExpr.mentionsVar (vid : Nat) : TileExpr → Bool
  | .varRef v => v == vid
  | .letBind v rhs body => v == vid || rhs.mentionsVar vid || body.mentionsVar vid
  | .broadcast a _ | .cast a _ | .unary _ a | .reduce _ a _ | .scan _ a => a.mentionsVar vid
  | .binary _ l r => l.mentionsVar vid || r.mentionsVar vid
  | .whereExpr c t f _ => c.mentionsVar vid || t.mentionsVar vid || f.mentionsVar vid
  | .dot l r a _ => l.mentionsVar vid || r.mentionsVar vid || a.mentionsVar vid
  | .input .. | .scalarConst .. => false

def TileExpr.maxVarId : TileExpr → Nat
  | .varRef v => v
  | .letBind v rhs body => Nat.max v (Nat.max rhs.maxVarId body.maxVarId)
  | .broadcast a _ | .cast a _ | .unary _ a | .reduce _ a _ | .scan _ a => a.maxVarId
  | .binary _ l r => Nat.max l.maxVarId r.maxVarId
  | .whereExpr c t f _ => Nat.max c.maxVarId (Nat.max t.maxVarId f.maxVarId)
  | .dot l r a _ => Nat.max l.maxVarId (Nat.max r.maxVarId a.maxVarId)
  | .input .. | .scalarConst .. => 0

def TileExpr.nodeSize : TileExpr → Nat
  | .input .. | .scalarConst .. | .varRef .. => 1
  | .broadcast a _ | .cast a _ | .unary _ a | .reduce _ a _ | .scan _ a => 1 + a.nodeSize
  | .binary _ l r => 1 + l.nodeSize + r.nodeSize
  | .whereExpr c t f _ => 1 + c.nodeSize + t.nodeSize + f.nodeSize
  | .dot l r a _ => 1 + l.nodeSize + r.nodeSize + a.nodeSize
  | .letBind _ r b => 1 + r.nodeSize + b.nodeSize

/-- Canonical bounds mask (`offs < sliceLen`), structurally equal to the domain predicate on `Fin env.n`. -/
def tileBoundsMaskExpr : TileExpr :=
  .binary .lt (.scalarConst .laneIdx .int32 .noTail) (.scalarConst .sliceLen .int32 .noTail)

-- ===========================================================================
-- 3. Interpreter 1: Exact `ℝ` Denotational Semantics (`TileExpr.denoteReal`)
-- ===========================================================================

/-- Real-valued tensor evaluation environment over non-empty valid domain `Fin n`. -/
structure TileRealEnv where
  n : ℕ
  hn : 0 < n
  tensors : Nat → Fin n → ℝ
  params : Nat → ℝ
  vars : Nat → Fin n → ℝ

def TileRealEnv.bindVar (env : TileRealEnv) (vid : Nat) (val : Fin env.n → ℝ) : TileRealEnv :=
  { env with vars := fun k => if k == vid then val else env.vars k }

noncomputable def TileConstVal.denoteReal (env : TileRealEnv) : TileConstVal → (Fin env.n → ℝ)
  | .rat num den =>
      let d : ℝ := if den == 0 then 1 else (den : ℝ)
      fun _ => (num : ℝ) / d
  | .sliceLen => fun _ => (env.n : ℝ)
  | .laneIdx => fun i => (i.val : ℝ)
  | .param pid => fun _ => env.params pid
  | .negInf => fun _ => 0
  | .posInf => fun _ => 0

noncomputable def TileUnaryOp.evalReal : TileUnaryOp → ℝ → ℝ
  | .neg => fun v => -v
  | .abs => fun v => |v|
  | .exp => Real.exp
  | .exp2 => fun v => Real.exp (v * Real.log 2)
  | .log => Real.log
  | .log2 => fun v => Real.log v / Real.log 2
  | .sqrt => Real.sqrt
  | .rsqrt => fun v => (Real.sqrt v)⁻¹
  | .sigmoid => fun v => (1 + Real.exp (-v))⁻¹
  | .silu => fun v => v * (1 + Real.exp (-v))⁻¹
  | .cos => Real.cos
  | .sin => Real.sin

noncomputable def MathBinOp.evalReal : MathBinOp → ℝ → ℝ → ℝ
  | .add => (· + ·)
  | .sub => (· - ·)
  | .mul => (· * ·)
  | .div => (· / ·)
  | .max => Max.max
  | .min => Min.min
  | .eq => fun a b => if a = b then 1 else 0
  | .ne => fun a b => if a ≠ b then 1 else 0
  | .lt => fun a b => if a < b then 1 else 0

/-- Single-source exact real-number denotation `TileExpr → (Fin env.n → ℝ)`. -/
noncomputable def TileExpr.denoteReal (env : TileRealEnv) : TileExpr → (Fin env.n → ℝ)
  | .input tid _ _ _ _ => env.tensors tid
  | .scalarConst v _ _ => v.denoteReal env
  | .broadcast a _ => a.denoteReal env
  | .cast a _ => a.denoteReal env
  | .unary op a => fun i => op.evalReal (a.denoteReal env i)
  | .binary op l r => fun i => op.evalReal (l.denoteReal env i) (r.denoteReal env i)
  | .whereExpr c t f restoresTail =>
      if restoresTail then t.denoteReal env
      else fun i => if c.denoteReal env i ≠ 0 then t.denoteReal env i else f.denoteReal env i
  | .reduce kind a _ =>
      let f := a.denoteReal env
      have hne : (Finset.univ : Finset (Fin env.n)).Nonempty :=
        Finset.univ_nonempty_iff.mpr ⟨⟨0, env.hn⟩⟩
      match kind with
      | .sum => fun _ => ∑ j : Fin env.n, f j
      | .max => fun _ => Finset.univ.sup' hne f
      | .min => fun _ => Finset.univ.inf' hne f
      | .prod => fun _ => ∏ j : Fin env.n, f j
  | .scan kind a =>
      let f := a.denoteReal env
      match kind with
      | .cumsumFwd => fun i => ∑ j ∈ Finset.univ.filter (fun j : Fin env.n => j.val ≤ i.val), f j
      | .cumsumRev => fun i => ∑ j ∈ Finset.univ.filter (fun j : Fin env.n => i.val ≤ j.val), f j
      | .cumprodFwd => fun i => ∏ j ∈ Finset.univ.filter (fun j : Fin env.n => j.val ≤ i.val), f j
      | .causalOnlineLse => fun i =>
          Real.log (∑ j ∈ Finset.univ.filter (fun j : Fin env.n => j.val ≤ i.val), Real.exp (f j))
  | .dot l r acc _ =>
      let lf := l.denoteReal env
      let rf := r.denoteReal env
      let af := acc.denoteReal env
      fun i => af i + ∑ j : Fin env.n, lf j * rf j
  | .letBind vid rhs body =>
      body.denoteReal (env.bindVar vid (rhs.denoteReal env))
  | .varRef vid => env.vars vid

-- ===========================================================================
-- 4. Interpreter 2: Compositional HBM Cost Algebra (`TileCost`)
-- ===========================================================================

structure TileCost where
  hbmReadBytes  : Nat := 0
  hbmWriteBytes : Nat := 0
  hbmPasses     : Nat := 0
  reduceCount   : Nat := 0
  scanCount     : Nat := 0
  opCount       : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def TileCost.add (a b : TileCost) : TileCost :=
  { hbmReadBytes := a.hbmReadBytes + b.hbmReadBytes
    hbmWriteBytes := a.hbmWriteBytes + b.hbmWriteBytes
    hbmPasses := a.hbmPasses + b.hbmPasses
    reduceCount := a.reduceCount + b.reduceCount
    scanCount := a.scanCount + b.scanCount
    opCount := a.opCount + b.opCount }

def TileCost.totalBytes (c : TileCost) : Nat :=
  c.hbmReadBytes + c.hbmWriteBytes

def TileCost.lt (a b : TileCost) : Bool :=
  if a.hbmPasses != b.hbmPasses then a.hbmPasses < b.hbmPasses
  else if a.totalBytes != b.totalBytes then a.totalBytes < b.totalBytes
  else a.opCount < b.opCount

def hlFmtByteSize : HlFloatFmt → Nat
  | .fp8 => 1
  | .bf16 | .fp16 => 2
  | .fp32 | .int32 => 4
  | .fp64 | .int64 => 8
  | .boolTy => 1

def TileExpr.costModel (sliceElems : Nat := 1024) : TileExpr → TileCost
  | .input _ fmt _ _ axesMask =>
      let elems := if axesMask == 0 then 1 else sliceElems
      { hbmReadBytes := elems * hlFmtByteSize fmt
        hbmPasses := if axesMask == 0 then 0 else 1
        opCount := 1 }
  | .scalarConst .. | .varRef .. => { opCount := 1 }
  | .broadcast a _ | .cast a _ =>
      let ca := a.costModel sliceElems
      { ca with opCount := ca.opCount + 1 }
  | .unary _ a =>
      let ca := a.costModel sliceElems
      { ca with opCount := ca.opCount + 1 }
  | .binary _ l r =>
      let c := (l.costModel sliceElems).add (r.costModel sliceElems)
      { c with opCount := c.opCount + 1 }
  | .whereExpr c t f _ =>
      let sum := ((c.costModel sliceElems).add (t.costModel sliceElems)).add (f.costModel sliceElems)
      { sum with opCount := sum.opCount + 1 }
  | .reduce _ a _ =>
      let ca := a.costModel sliceElems
      { ca with reduceCount := ca.reduceCount + 1, opCount := ca.opCount + 1 }
  | .scan kind a =>
      let ca := a.costModel sliceElems
      let extraOps := match kind with | .causalOnlineLse => 2 | _ => 1
      { ca with scanCount := ca.scanCount + 1, opCount := ca.opCount + extraOps }
  | .dot l r a _ =>
      let c := ((l.costModel sliceElems).add (r.costModel sliceElems)).add (a.costModel sliceElems)
      { c with opCount := c.opCount + 2 }
  | .letBind _ rhs body =>
      let c := (rhs.costModel sliceElems).add (body.costModel sliceElems)
      { c with opCount := c.opCount + 1 }

def MathTileKernel.costModel (tk : MathTileKernel) (sliceElems : Nat := 1024) : TileCost :=
  tk.outputs.foldl (fun acc (_, expr) =>
    let ce := expr.costModel sliceElems
    let wBytes := (if expr.isTileExpr then sliceElems else 1) * hlFmtByteSize expr.inferFmt
    let wPasses := if expr.isTileExpr then 1 else 0
    acc.add { ce with hbmWriteBytes := ce.hbmWriteBytes + wBytes, hbmPasses := ce.hbmPasses + wPasses }
  ) {}

-- ===========================================================================
-- 5. Interpreter 3: Deterministic Lowering to L2 `HlKernelSpec`
-- ===========================================================================

structure LowerHlSt where
  nextReg : Nat := 0
  opsRev : List HlOp := []
  envVars : List (Nat × Nat) := []
  nodeToRegRev : List (Nat × Nat) := []
  nodeIdx : Nat := 0
  deriving Inhabited

def LowerHlSt.alloc (st : LowerHlSt) : Nat × LowerHlSt :=
  (st.nextReg, { st with nextReg := st.nextReg + 1 })

def LowerHlSt.emit (st : LowerHlSt) (op : HlOp) : LowerHlSt :=
  { st with opsRev := op :: st.opsRev }

def LowerHlSt.recordNode (st : LowerHlSt) (reg : Nat) : Nat × LowerHlSt :=
  let nid := st.nodeIdx
  (nid, { st with nodeIdx := nid + 1, nodeToRegRev := (reg, nid) :: st.nodeToRegRev })

def LowerHlSt.lookupVar (st : LowerHlSt) (vid : Nat) : Nat :=
  match st.envVars.find? (fun p => Nat.beq p.1 vid) with
  | some (_, r) => r
  | none => 0

def TileUnaryOp.toHl : TileUnaryOp → HlUnaryKind
  | .neg => .neg
  | .abs => .abs
  | .exp => .expE
  | .exp2 => .exp2
  | .log => .logE
  | .log2 => .log2
  | .sqrt => .sqrt
  | .rsqrt => .rsqrt
  | .sigmoid => .sigmoid
  | .silu => .sigmoid
  | .cos => .cos
  | .sin => .sin

def MathBinOp.toHl : MathBinOp → HlBinKind
  | .add => .add
  | .sub => .sub
  | .mul => .mul
  | .div => .div
  | .max => .maximum
  | .min => .minimum
  | .eq => .eqCmp
  | .ne => .neCmp
  | .lt => .ltCmp

def TileScanOp.toHl : TileScanOp → HlScanKind
  | .cumsumFwd => .cumsumForward
  | .cumsumRev => .cumsumReverse
  | .cumprodFwd => .cumprodForward
  | .causalOnlineLse => .causalOnlineAssociative

def lowerTileExprAux (tilePtrReg scalarPtrReg : Nat) (st : LowerHlSt) : TileExpr → Nat × LowerHlSt
  | .input _ fmt hasMask pad axesMask =>
      let isDyn := !(Nat.beq axesMask 0)
      let ptr := if isDyn then tilePtrReg else scalarPtrReg
      let (r, st1) := st.alloc
      let st2 := st1.emit (.loadTile r ptr fmt hasMask pad isDyn)
      let (_, st3) := st2.recordNode r
      (r, st3)
  | .scalarConst val fmt _ =>
      match val with
      | .laneIdx =>
          let (r, st1) := st.alloc
          let st2 := st1.emit (.arangeVal r)
          let (_, st3) := st2.recordNode r
          (r, st3)
      | _ =>
          let (r, st1) := st.alloc
          let isNegInf := match val with | .negInf => true | _ => false
          let isPosInf := match val with | .posInf => true | _ => false
          let st2 := st1.emit (.constScalar r fmt val.isZero val.isOne val.isPos isNegInf isPosInf)
          let (_, st3) := st2.recordNode r
          (r, st3)
  | .broadcast arg _ =>
      lowerTileExprAux tilePtrReg scalarPtrReg st arg
  | .cast arg targetFmt =>
      let (ra, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st arg
      let (r, st2) := st1.alloc
      let st3 := st2.emit (.castFmt r ra targetFmt)
      let (_, st4) := st3.recordNode r
      (r, st4)
  | .unary op arg =>
      let (ra, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st arg
      match op with
      | .silu =>
          let (rSig, st2) := st1.alloc
          let st3 := st2.emit (.unaryOp rSig ra .sigmoid)
          let (r, st4) := st3.alloc
          let st5 := st4.emit (.binOp r ra rSig .mul)
          let (_, st6) := st5.recordNode r
          (r, st6)
      | _ =>
          let (r, st2) := st1.alloc
          let st3 := st2.emit (.unaryOp r ra op.toHl)
          let (_, st4) := st3.recordNode r
          (r, st4)
  | .binary op lhs rhs =>
      -- Crucial for moment detection in `HighLevelSem`: identical operands under `.mul` must share ONE reg ID!
      if mathBinBeq op .mul && tileExprBeq lhs rhs then
        let (rl, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st lhs
        let (r, st2) := st1.alloc
        let st3 := st2.emit (.binOp r rl rl .mul)
        let (_, st4) := st3.recordNode r
        (r, st4)
      else
        let (rl, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st lhs
        let (rr, st2) := lowerTileExprAux tilePtrReg scalarPtrReg st1 rhs
        let (r, st3) := st2.alloc
        let st4 := st3.emit (.binOp r rl rr op.toHl)
        let (_, st5) := st4.recordNode r
        (r, st5)
  | .whereExpr cond tVal fVal restoresTail =>
      let (rc, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st cond
      let (rt, st2) := lowerTileExprAux tilePtrReg scalarPtrReg st1 tVal
      let (rf, st3) := lowerTileExprAux tilePtrReg scalarPtrReg st2 fVal
      let (r, st4) := st3.alloc
      let st5 := st4.emit (.whereMask r rc rt rf restoresTail)
      let (_, st6) := st5.recordNode r
      (r, st6)
  | .reduce kind arg _ =>
      let (ra, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st arg
      let (r, st2) := st1.alloc
      let st3 := st2.emit (.reduceOp r ra kind)
      let (_, st4) := st3.recordNode r
      (r, st4)
  | .scan kind arg =>
      let (ra, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st arg
      let (r, st2) := st1.alloc
      let st3 := st2.emit (.scanOp r ra kind.toHl)
      let (_, st4) := st3.recordNode r
      (r, st4)
  | .dot lhs rhs acc outFmt =>
      let (rl, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st lhs
      let (rr, st2) := lowerTileExprAux tilePtrReg scalarPtrReg st1 rhs
      let (ra, st3) := lowerTileExprAux tilePtrReg scalarPtrReg st2 acc
      let (r, st4) := st3.alloc
      let st5 := st4.emit (.dotOp r rl rr ra outFmt)
      let (_, st6) := st5.recordNode r
      (r, st6)
  | .letBind vid rhs body =>
      let (rr, st1) := lowerTileExprAux tilePtrReg scalarPtrReg st rhs
      let prevEnv := st1.envVars
      let (rb, st2) := lowerTileExprAux tilePtrReg scalarPtrReg { st1 with envVars := (vid, rr) :: prevEnv } body
      (rb, { st2 with envVars := prevEnv })
  | .varRef vid =>
      (st.lookupVar vid, st)

def isAtomicOutput (tk : MathTileKernel) (outTid : Nat) : Bool :=
  match tk.tensors.find? (fun td => Nat.beq td.id outTid) with
  | some td => match td.access with | .scalarPerChannelAtomic => true | _ => false
  | none => false

/-- Deterministic L3 → L2 compiler producing both `HlKernelSpec` and `(hlReg, tileNodeId)`
provenance pairs for CEGR counterexample localization. -/
def MathTileKernel.lowerToHlSpecWithMap (tk : MathTileKernel) : HlKernelSpec × List (Nat × Nat) :=
  let pidMask : HlPidMask := {
    p0 := Nat.ble 1 tk.gridAxes
    p1 := Nat.ble 2 tk.gridAxes
    p2 := Nat.ble 3 tk.gridAxes
  }
  let st0 : LowerHlSt := {}
  let (rScalar0, st1) := st0.alloc
  let st2 := st1.emit (.pidVal rScalar0 0)
  let (scalarPtrReg, st3) :=
    if Nat.ble 2 tk.gridAxes then
      let (rp1, sA) := st2.alloc
      let sB := sA.emit (.pidVal rp1 1)
      let (rSum01, sC) := sB.alloc
      let sD := sC.emit (.binOp rSum01 rScalar0 rp1 .add)
      if Nat.ble 3 tk.gridAxes then
        let (rp2, sE) := sD.alloc
        let sF := sE.emit (.pidVal rp2 2)
        let (rSum012, sG) := sF.alloc
        (rSum012, sG.emit (.binOp rSum012 rSum01 rp2 .add))
      else
        (rSum01, sD)
    else
      (rScalar0, st2)
  let (rRange, st4) := st3.alloc
  let st5 := st4.emit (.arangeVal rRange)
  let (tilePtrReg, st6) := st5.alloc
  let st7 := st6.emit (.binOp tilePtrReg scalarPtrReg rRange .add)
  let finalSt := tk.outputs.foldl (fun acc (outTid, expr) =>
    let (valReg, acc1) := lowerTileExprAux tilePtrReg scalarPtrReg acc expr
    let ptr := if expr.isTileExpr then tilePtrReg else scalarPtrReg
    acc1.emit (.storeTile ptr valReg (isAtomicOutput tk outTid))
  ) st7
  let spec : HlKernelSpec := {
    gridPidMask := pidMask
    checkLowPrec := true
    cfg := [{ ops := finalSt.opsRev.reverse, succs := [] }]
  }
  (spec, finalSt.nodeToRegRev.reverse)

def MathTileKernel.lowerToHlSpec (tk : MathTileKernel) : HlKernelSpec :=
  tk.lowerToHlSpecWithMap.1

-- ===========================================================================
-- 6. Six Structured Non-Template `MathTileKernel`s (4 Repaired + 2 Newly Composed)
-- ===========================================================================

def maskExpr : TileExpr := tileBoundsMaskExpr

/-- **Kernel 1**: Online causal associative `LogCumSumExp` (`scan .causalOnlineLse`). -/
def tileLogCumSumExp : MathTileKernel :=
  let x := TileExpr.input 0 .fp32 true .negInf 1
  { name := "tile_logcumsumexp_kernel"
    gridAxes := 1
    tensors := [
      { id := 0, fmt := .fp32, name := "x_ptr", access := .slice1D },
      { id := 1, fmt := .fp32, name := "out_ptr", access := .slice1D, isOutput := true }
    ]
    paramCount := 0
    outputs := [(1, .scan .causalOnlineLse x)] }

/-- **Kernel 2**: Sign-preserving reverse suffix sum `cumprod_backward` (`scan .cumsumRev`). -/
def tileCumprodBackward : MathTileKernel :=
  let g := TileExpr.input 0 .fp32 true .zero 1
  let inp := TileExpr.input 1 .fp32 true .zero 1
  let out := TileExpr.input 2 .fp32 true .zero 1
  let go := TileExpr.binary .mul g out
  let revCs := TileExpr.scan .cumsumRev go
  let zeroScalar := TileExpr.scalarConst (.rat 0 1) .fp32 .zero
  let oneScalar := TileExpr.scalarConst (.rat 1 1) .fp32 .zero
  let isZ := TileExpr.binary .eq inp zeroScalar
  let safeInp := TileExpr.whereExpr isZ oneScalar inp false
  let rawGrad := TileExpr.binary .div revCs safeInp
  let maskedGrad := TileExpr.whereExpr isZ zeroScalar (.whereExpr maskExpr rawGrad zeroScalar true) false
  let gradExpr :=
    TileExpr.letBind 0 g (
      TileExpr.letBind 1 inp (
        TileExpr.letBind 2 (.binary .mul (.varRef 0) out) maskedGrad
      )
    )
  { name := "tile_cumprod_backward_kernel"
    gridAxes := 1
    tensors := [
      { id := 0, fmt := .fp32, name := "grad_ptr", access := .slice1D },
      { id := 1, fmt := .fp32, name := "input_ptr", access := .slice1D },
      { id := 2, fmt := .fp32, name := "output_ptr", access := .slice1D },
      { id := 3, fmt := .fp32, name := "grad_input_ptr", access := .slice1D, isOutput := true }
    ]
    paramCount := 0
    outputs := [(3, gradExpr)] }

/-- **Kernel 3**: Shift-invariant centered two-pass `GroupNorm + SiLU`. -/
def tileGroupNormSilu : MathTileKernel :=
  let x := TileExpr.input 0 .fp32 true .zero 1
  let w := TileExpr.input 1 .fp32 true .one 1
  let b := TileExpr.input 2 .fp32 true .zero 1
  let nLen := TileExpr.scalarConst .sliceLen .fp32 .noTail
  let eps := TileExpr.scalarConst (.param 0) .fp32 .noTail
  let zero := TileExpr.scalarConst (.rat 0 1) .fp32 .zero
  let expr :=
    TileExpr.letBind 0 x (
      TileExpr.letBind 1 (.binary .div (.reduce .sum (.varRef 0) false) nLen) (
        TileExpr.letBind 2 (.whereExpr maskExpr (.binary .sub (.varRef 0) (.varRef 1)) zero true) (
          TileExpr.letBind 3 (.binary .max (.binary .div (.reduce .sum (.binary .mul (.varRef 2) (.varRef 2)) false) nLen) zero) (
            TileExpr.letBind 4 (.unary .rsqrt (.binary .add (.varRef 3) eps)) (
              TileExpr.letBind 5 (.binary .add (.binary .mul (.binary .mul (.varRef 2) (.varRef 4)) w) b) (
                .unary .silu (.varRef 5)
              )
            )
          )
        )
      )
    )
  { name := "tile_group_norm_silu_kernel"
    gridAxes := 2
    tensors := [
      { id := 0, fmt := .fp32, name := "input_ptr", access := .slice1D },
      { id := 1, fmt := .fp32, name := "weight_ptr", access := .slice1D },
      { id := 2, fmt := .fp32, name := "bias_ptr", access := .slice1D },
      { id := 3, fmt := .fp32, name := "output_ptr", access := .slice1D, isOutput := true }
    ]
    paramCount := 1
    outputs := [(3, expr)] }

/-- **Kernel 4**: FP32-accumulated `GroupNorm` backward (`fp16` I/O, `.to(tl.float32)` reductions). -/
def tileGroupNormBackward : MathTileKernel :=
  let x := TileExpr.cast (.input 0 .fp16 true .zero 1) .fp32
  let w := TileExpr.cast (.input 1 .fp16 false .zero 0) .fp32
  let mean := TileExpr.cast (.input 2 .fp16 false .zero 0) .fp32
  let rstd := TileExpr.cast (.input 3 .fp16 false .zero 0) .fp32
  let dy := TileExpr.cast (.input 4 .fp16 true .zero 1) .fp32
  let nLen := TileExpr.scalarConst .sliceLen .fp32 .noTail
  let dxExpr :=
    TileExpr.letBind 0 x (
      TileExpr.letBind 1 dy (
        TileExpr.letBind 2 w (
          TileExpr.letBind 3 mean (
            TileExpr.letBind 4 rstd (
              TileExpr.letBind 5 (.binary .mul (.binary .sub (.varRef 0) (.varRef 3)) (.varRef 4)) (
                TileExpr.letBind 6 (.binary .mul (.varRef 2) (.varRef 1)) (
                  TileExpr.letBind 7 (.binary .div (.reduce .sum (.binary .mul (.varRef 5) (.varRef 6)) false) nLen) (
                    TileExpr.letBind 8 (.binary .div (.reduce .sum (.varRef 6) false) nLen) (
                      .cast
                        (.binary .mul
                          (.binary .sub (.varRef 6) (.binary .add (.binary .mul (.varRef 5) (.varRef 7)) (.varRef 8)))
                          (.varRef 4))
                        .fp16
                    )
                  )
                )
              )
            )
          )
        )
      )
    )
  { name := "tile_group_norm_backward_kernel"
    gridAxes := 2
    tensors := [
      { id := 0, fmt := .fp16, name := "X_ptr", access := .slice1D },
      { id := 1, fmt := .fp16, name := "W_ptr", access := .scalarPerCta },
      { id := 2, fmt := .fp16, name := "Mean_ptr", access := .scalarPerCta },
      { id := 3, fmt := .fp16, name := "RSTD_ptr", access := .scalarPerCta },
      { id := 4, fmt := .fp16, name := "DY_ptr", access := .slice1D },
      { id := 5, fmt := .fp16, name := "DX_ptr", access := .slice1D, isOutput := true }
    ]
    paramCount := 0
    outputs := [(5, dxExpr)] }

/-- **Kernel 5 (Newly Composed)**: Fused Residual Add + RMSNorm (`h = x + res; out = h * rsqrt(sum(h^2)/N + eps) * w`). -/
def tileFusedResidualRmsNorm : MathTileKernel :=
  let x := TileExpr.cast (.input 0 .fp16 true .zero 1) .fp32
  let res := TileExpr.cast (.input 1 .fp16 true .zero 1) .fp32
  let w := TileExpr.cast (.input 2 .fp16 true .one 1) .fp32
  let nLen := TileExpr.scalarConst .sliceLen .fp32 .noTail
  let eps := TileExpr.scalarConst (.param 0) .fp32 .noTail
  let h := TileExpr.binary .add x res
  let outExpr :=
    TileExpr.letBind 0 h (
      TileExpr.letBind 1 (.binary .div (.reduce .sum (.binary .mul (.varRef 0) (.varRef 0)) false) nLen) (
        TileExpr.letBind 2 (.unary .rsqrt (.binary .add (.varRef 1) eps)) (
          .cast (.binary .mul (.binary .mul (.varRef 0) (.varRef 2)) w) .fp16
        )
      )
    )
  { name := "tile_fused_residual_rmsnorm_kernel"
    gridAxes := 1
    tensors := [
      { id := 0, fmt := .fp16, name := "x_ptr", access := .slice1D },
      { id := 1, fmt := .fp16, name := "res_ptr", access := .slice1D },
      { id := 2, fmt := .fp16, name := "w_ptr", access := .slice1D },
      { id := 3, fmt := .fp16, name := "out_ptr", access := .slice1D, isOutput := true }
    ]
    paramCount := 1
    outputs := [(3, outExpr)] }

/-- **Kernel 6 (Newly Composed)**: Numerically stable row Softmax (`m = max(x); e = where(mask, exp(x - m), 0); e / sum(e)`). -/
def tileOnlineSoftmax : MathTileKernel :=
  let x := TileExpr.input 0 .fp32 true .negInf 1
  let zero := TileExpr.scalarConst (.rat 0 1) .fp32 .zero
  let outExpr :=
    TileExpr.letBind 0 x (
      TileExpr.letBind 1 (.reduce .max (.varRef 0) false) (
        TileExpr.letBind 2 (.whereExpr maskExpr (.unary .exp (.binary .sub (.varRef 0) (.varRef 1))) zero true) (
          .binary .div (.varRef 2) (.reduce .sum (.varRef 2) false)
        )
      )
    )
  { name := "tile_online_softmax_kernel"
    gridAxes := 1
    tensors := [
      { id := 0, fmt := .fp32, name := "x_ptr", access := .slice1D },
      { id := 1, fmt := .fp32, name := "out_ptr", access := .slice1D, isOutput := true }
    ]
    paramCount := 0
    outputs := [(1, outExpr)] }

def allMathTileKernels : List MathTileKernel := [
  tileLogCumSumExp,
  tileCumprodBackward,
  tileGroupNormSilu,
  tileGroupNormBackward,
  tileFusedResidualRmsNorm,
  tileOnlineSoftmax
]

def findMathTileKernel? (name : String) : Option MathTileKernel :=
  allMathTileKernels.find? (fun tk => tk.name == name)

-- Kernel-checked L2 safety theorems for all 6 `TileKernel`s
theorem tileLogCumSumExp_hlSafe : HlKernelSafe tileLogCumSumExp.lowerToHlSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

theorem tileCumprodBackward_hlSafe : HlKernelSafe tileCumprodBackward.lowerToHlSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

theorem tileGroupNormSilu_hlSafe : HlKernelSafe tileGroupNormSilu.lowerToHlSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

theorem tileGroupNormBackward_hlSafe : HlKernelSafe tileGroupNormBackward.lowerToHlSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

theorem tileFusedResidualRmsNorm_hlSafe : HlKernelSafe tileFusedResidualRmsNorm.lowerToHlSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

theorem tileOnlineSoftmax_hlSafe : HlKernelSafe tileOnlineSoftmax.lowerToHlSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

end OpLean.Tile
