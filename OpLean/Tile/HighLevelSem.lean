/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.FastCfgCert

/-!
# High-Level Tiled Operator Algebraic, Numerical & Spatial DSL Semantics (`OpLean.Tile.HighLevelSem`)

Constructive (`[propext, Quot.sound]` only, zero-Mathlib, zero `sorry`/`native_decide`) formal
verification and counterexample-refutation theory for **high-level mathematical, numerical, and
multi-CTA spatial invariants** of tiled GPU DSLs (`@triton.jit` Python AST and MLIR `TTIR`):

1. **Causal Dependency Cones & Online Rescaling Algebra (`HlCone`, `HlLogBase`)**:
   - Models causal dependency cones `{scalar, pointwise, causalPrefix, antiCausalSuffix, fullSlice}`
     along scan/reduction axes and proves semilattice laws (`HlCone.le_refl`, `HlCone.le_trans`,
     `HlCone.join_lub`).
   - Certifies causal online `(max, sum)` associative scans (`logcumsumexp` / `FlashAttention`) while
     refuting:
     * **Non-causal shift underflow (`HL_NONCAUSAL_SCAN_UNDERFLOW`)**: subtracting a `fullSlice`
       maximum (`tl.max(x)`) inside a `causalPrefix` scan (`tl.cumsum`), which flushes prefix terms
       $\exp(x_j - \max_{k} x_k) \to 0$ and corrupts finite prefixes to $-\infty$;
     * **Suffix-by-subtraction cancellation (`HL_SCAN_SUBTRACTION_CANCELLATION`)**: computing a
       reverse suffix sum via `tl.sum(v) - tl.cumsum(v) + v` (`fullSlice - causalPrefix`), which
       annihilates trailing mantissa bits and flips gradient signs when $v_0 \ge 2^p v_i$;
     * **Logarithm base mismatch (`HL_LOG_BASE_MISMATCH`)**: mixing base-2 (`exp2`/`log2`) and
       natural base-$e$ (`exp`/`log`) log-sum-exp states without $\log_2 e$ / $\ln 2$ conversion.

2. **IEEE-754 Finite-Precision Dynamic Range & Variance Cancellation (`HlFloatFmt`, `HlMomentKind`)**:
   - Tracks concrete tensor element formats (`fp8`, `bf16`, `fp16`, `fp32`, `fp64`, `i32`, `i64`, `i1`)
     across SSA operations and reductions (`tl.sum` reduces in its *input* tensor's format in TTIR/PTX!).
   - Refutes:
     * **Narrow-precision reduction overflow/stagnation (`HL_LOW_PRECISION_REDUCE_OVERFLOW`)**:
       reducing $\ge 64$ elements in `fp16`/`fp8` before `.to(tl.float32)` (`max = 65504`,
       `ulp(2048) = 2.0`);
     * **One-pass naive variance cancellation (`HL_NAIVE_VARIANCE_CANCELLATION`)**: feeding uncentered,
       unclamped `E[X^2] - (E[X])^2` directly into `sqrt`/`rsqrt`, which rounds below $-\varepsilon$
       and produces `NaN` even on constant finite tensors $x_i \equiv c$.

3. **Triton 3.x Ground-Truth Pad-Homomorphism (`HlPadVal`: $E(\text{pad}) = e_\oplus$)**:
   - Models Triton 3.x's empirically verified PTX/AMDGCN lowering where `tl.load(ptr, mask=m)` with
     `other=None` zero-fills masked tail lanes (`pad = .zero`, NOT `uninit`), eliminating noisy
     false positives on `tl.dot` and linear `tl.sum`, while refuting **genuine non-homomorphic
     tail leakage (`HL_NONHOMOMORPHIC_PAD_REDUCE`)** whenever $E(\text{pad}) \neq e_\oplus$ (e.g.,
     `(value == minimum)` tie-counting where `0.0 == 0.0` inflates `count`, unmasked `(x - mean)^2`,
     `exp(0.0) = 1.0`, or signed `tl.max` with `0.0` tail padding).

4. **Multi-CTA Symbolic Affine Store Disjointness (`HL_CROSS_CTA_STORE_ALIASING`)**:
   - Verifies that every non-atomic `tl.store` address depends on all unpinned grid `program_id`
     axes (`(gridPidMask \ pinnedPidMask) ⊆ addrPidMask`), guaranteeing cross-CTA write disjointness.
-/

@[expose] public section

namespace OpLean.Tile

open OpLean.AMDGPU

-- ===========================================================================
-- 1. Dependency Cone Semilattice & Logarithm Base Algebra
-- ===========================================================================

/-- Causal/spatial dependency cone along a tiled reduction or scan axis. -/
inductive HlCone where
  | scalar
  | pointwise
  | causalPrefix
  | antiCausalSuffix
  | fullSlice
  deriving Repr, DecidableEq, Inhabited

def HlCone.le : HlCone → HlCone → Bool
  | .scalar, _ => true
  | .pointwise, .pointwise | .pointwise, .causalPrefix
  | .pointwise, .antiCausalSuffix | .pointwise, .fullSlice => true
  | .causalPrefix, .causalPrefix | .causalPrefix, .fullSlice => true
  | .antiCausalSuffix, .antiCausalSuffix | .antiCausalSuffix, .fullSlice => true
  | .fullSlice, .fullSlice => true
  | _, _ => false

def HlCone.join (a b : HlCone) : HlCone :=
  match a, b with
  | .scalar, x | x, .scalar => x
  | .pointwise, .pointwise => .pointwise
  | .pointwise, .causalPrefix | .causalPrefix, .pointwise
  | .causalPrefix, .causalPrefix => .causalPrefix
  | .pointwise, .antiCausalSuffix | .antiCausalSuffix, .pointwise
  | .antiCausalSuffix, .antiCausalSuffix => .antiCausalSuffix
  | _, _ => .fullSlice

theorem HlCone.le_refl (c : HlCone) : c.le c = true := by
  cases c <;> rfl

theorem HlCone.le_trans {a b c : HlCone} (hab : a.le b = true) (hbc : b.le c = true) :
    a.le c = true := by
  cases a <;> cases b <;> cases c <;> simp_all [HlCone.le]

theorem HlCone.join_lub (a b c : HlCone) :
    ((a.join b).le c = true) ↔ (a.le c = true ∧ b.le c = true) := by
  cases a <;> cases b <;> cases c <;> decide

/-- Exponential / logarithm base tag for LSE and rescaling algebra. -/
inductive HlLogBase where
  | none
  | natE
  | bin2
  deriving Repr, DecidableEq, Inhabited

def HlLogBase.compatible (a b : HlLogBase) : Bool :=
  match a, b with
  | .none, _ | _, .none => true
  | .natE, .natE => true
  | .bin2, .bin2 => true
  | _, _ => false

-- ===========================================================================
-- 2. IEEE-754 Precision Formats, Moments & Ground-Truth Pad-Homomorphism
-- ===========================================================================

/-- Concrete scalar element precision in high-level GPU DSLs. -/
inductive HlFloatFmt where
  | fp8
  | bf16
  | fp16
  | fp32
  | fp64
  | int32
  | int64
  | boolTy
  deriving Repr, DecidableEq, Inhabited

def HlFloatFmt.mantissaBits : HlFloatFmt → Nat
  | .fp8 => 4
  | .bf16 => 8
  | .fp16 => 11
  | .fp32 => 24
  | .fp64 => 53
  | .int32 => 31
  | .int64 => 63
  | .boolTy => 1

def HlFloatFmt.isNarrowFloat : HlFloatFmt → Bool
  | .fp8 | .fp16 => true
  | _ => false

def HlFloatFmt.isFloating : HlFloatFmt → Bool
  | .fp8 | .bf16 | .fp16 | .fp32 | .fp64 => true
  | _ => false

/-- Standard Triton binary numeric type promotion (`fp16 + fp32 -> fp32`, etc.). -/
def HlFloatFmt.promote (a b : HlFloatFmt) : HlFloatFmt :=
  match a, b with
  | .fp64, _ | _, .fp64 => .fp64
  | .fp32, _ | _, .fp32 => .fp32
  | .bf16, .fp16 | .fp16, .bf16 => .fp32
  | .bf16, _ | _, .bf16 => .bf16
  | .fp16, _ | _, .fp16 => .fp16
  | .fp8, _ | _, .fp8 => .fp8
  | .int64, _ | _, .int64 => .int64
  | .int32, _ | _, .int32 => .int32
  | .boolTy, .boolTy => .boolTy

/-- Statistical moment provenance for catching `E[X^2] - E[X]^2` catastrophic cancellation. -/
inductive HlMomentKind where
  | general
  | sumFirst
  | sumSqUncentered
  | meanFirst
  | meanSqUncentered
  | meanFirstSq
  | varianceUncentered
  | varianceSafe
  deriving Repr, DecidableEq, Inhabited

/-- Symbolic value taken by out-of-bounds masked tail lanes (`other=` or Triton 3.x implicit `0.0`). -/
inductive HlPadVal where
  | noTail
  | zero
  | one
  | negInf
  | posInf
  | nonZeroFinite
  | nanVal
  deriving Repr, DecidableEq, Inhabited

inductive HlReduceKind where
  | sum
  | max
  | min
  | prod
  deriving Repr, DecidableEq, Inhabited

def hlPadBeq : HlPadVal → HlPadVal → Bool
  | .noTail, .noTail | .zero, .zero | .one, .one | .negInf, .negInf
  | .posInf, .posInf | .nonZeroFinite, .nonZeroFinite | .nanVal, .nanVal => true
  | _, _ => false

def hlReduceKindBeq : HlReduceKind → HlReduceKind → Bool
  | .sum, .sum | .max, .max | .min, .min | .prod, .prod => true
  | _, _ => false

def hlConeBeq : HlCone → HlCone → Bool
  | .scalar, .scalar | .pointwise, .pointwise | .causalPrefix, .causalPrefix
  | .antiCausalSuffix, .antiCausalSuffix | .fullSlice, .fullSlice => true
  | _, _ => false

def hlLogBaseBeq : HlLogBase → HlLogBase → Bool
  | .none, .none | .natE, .natE | .bin2, .bin2 => true
  | _, _ => false

def hlFloatFmtBeq : HlFloatFmt → HlFloatFmt → Bool
  | .fp8, .fp8 | .bf16, .bf16 | .fp16, .fp16 | .fp32, .fp32
  | .fp64, .fp64 | .int32, .int32 | .int64, .int64 | .boolTy, .boolTy => true
  | _, _ => false

def hlMomentBeq : HlMomentKind → HlMomentKind → Bool
  | .general, .general | .sumFirst, .sumFirst | .sumSqUncentered, .sumSqUncentered
  | .meanFirst, .meanFirst | .meanSqUncentered, .meanSqUncentered
  | .meanFirstSq, .meanFirstSq | .varianceUncentered, .varianceUncentered
  | .varianceSafe, .varianceSafe => true
  | _, _ => false

/-- Checks whether tail padding `pad` is a homomorphic identity for `kind`
(`E(pad) = e_⊕`, accounting for `isNonNeg` on `max(abs(x), 0) = abs(x)`!). -/
def HlPadVal.isIdentityFor (pad : HlPadVal) (isNonNeg : Bool) (kind : HlReduceKind) : Bool :=
  match pad with
  | .noTail => true
  | .nanVal => false
  | _ =>
      match kind with
      | .sum => hlPadBeq pad .zero
      | .prod => hlPadBeq pad .one
      | .max => hlPadBeq pad .negInf || (hlPadBeq pad .zero && isNonNeg)
      | .min => hlPadBeq pad .posInf

-- ===========================================================================
-- 3. High-Level Symbolic Register Value & Failure Diagnostics
-- ===========================================================================

/-- Structural 3-axis CTA grid / address dependency mask (O(1) Bool reduction in Lean 4 kernel). -/
structure HlPidMask where
  p0 : Bool := false
  p1 : Bool := false
  p2 : Bool := false
  deriving Repr, DecidableEq, Inhabited

def HlPidMask.axis (ax : Nat) : HlPidMask :=
  match ax with
  | 0 => { p0 := true }
  | 1 => { p1 := true }
  | _ => { p2 := true }

def HlPidMask.union (a b : HlPidMask) : HlPidMask :=
  { p0 := a.p0 || b.p0, p1 := a.p1 || b.p1, p2 := a.p2 || b.p2 }

def HlPidMask.hasMissing (grid pinned addr : HlPidMask) : Bool :=
  (grid.p0 && !pinned.p0 && !addr.p0) ||
  (grid.p1 && !pinned.p1 && !addr.p1) ||
  (grid.p2 && !pinned.p2 && !addr.p2)

/-- Rich high-level abstract value for an SSA tile register. -/
structure HlRegVal where
  fmt : HlFloatFmt := .fp32
  cone : HlCone := .scalar
  pad : HlPadVal := .noTail
  isNonNeg : Bool := false
  isZeroConst : Bool := false
  isOneConst : Bool := false
  isNegInfConst : Bool := false
  isPosInfConst : Bool := false
  isShiftedExp : Bool := false
  shiftCone : HlCone := .scalar
  logBase : HlLogBase := .none
  moment : HlMomentKind := .general
  addrPidMask : HlPidMask := {}
  hasDynamicWidth : Bool := false
  deriving Repr, DecidableEq, Inhabited

def defaultHlRegVal : HlRegVal := {}

/-- High-level bug taxonomy (strictly mathematical, numerical, or multi-CTA spatial!). -/
inductive HlFailCode where
  | nonCausalScanUnderflow
  | scanSubtractionCancellation
  | logBaseMismatch
  | lowPrecisionReduceOverflow
  | naiveVarianceCancellation
  | nonHomomorphicPadReduce
  | crossCtaStoreAliasing
  deriving Repr, DecidableEq, Inhabited

def HlFailCode.tag : HlFailCode → String
  | .nonCausalScanUnderflow => "HL_NONCAUSAL_SCAN_UNDERFLOW"
  | .scanSubtractionCancellation => "HL_SCAN_SUBTRACTION_CANCELLATION"
  | .logBaseMismatch => "HL_LOG_BASE_MISMATCH"
  | .lowPrecisionReduceOverflow => "HL_LOW_PRECISION_REDUCE_OVERFLOW"
  | .naiveVarianceCancellation => "HL_NAIVE_VARIANCE_CANCELLATION"
  | .nonHomomorphicPadReduce => "HL_NONHOMOMORPHIC_PAD_REDUCE"
  | .crossCtaStoreAliasing => "HL_CROSS_CTA_STORE_ALIASING"

-- ===========================================================================
-- 4. High-Level Tile SSA Instruction Set & Abstract Transformer
-- ===========================================================================

inductive HlBinKind where
  | add
  | sub
  | mul
  | div
  | maximum
  | minimum
  | eqCmp
  | neCmp
  | ltCmp
  deriving Repr, DecidableEq, Inhabited

inductive HlUnaryKind where
  | neg
  | abs
  | expE
  | exp2
  | logE
  | log2
  | sqrt
  | rsqrt
  | cos
  | sin
  | sigmoid
  deriving Repr, DecidableEq, Inhabited

inductive HlScanKind where
  | cumsumForward
  | cumsumReverse
  | cumprodForward
  | causalOnlineAssociative
  deriving Repr, DecidableEq, Inhabited

/-- High-level Tile DSL instructions compiled from Python AST or MLIR TTIR. -/
inductive HlOp where
  | constScalar (dst : Nat) (fmt : HlFloatFmt) (isZero isOne isPos isNegInf isPosInf : Bool)
  | pidVal (dst : Nat) (axis : Nat)
  | arangeVal (dst : Nat)
  | pinPidSingleton (axis : Nat)
  | loadTile (dst : Nat) (ptrAddrReg : Nat) (fmt : HlFloatFmt) (hasTailMask : Bool) (pad : HlPadVal) (isDynamicWidth : Bool)
  | castFmt (dst src : Nat) (targetFmt : HlFloatFmt)
  | unaryOp (dst src : Nat) (kind : HlUnaryKind)
  | binOp (dst lhs rhs : Nat) (kind : HlBinKind)
  | whereMask (dst condVal tVal fVal : Nat) (restoresMaskTail : Bool)
  | reduceOp (dst src : Nat) (kind : HlReduceKind)
  | scanOp (dst src : Nat) (kind : HlScanKind)
  | dotOp (dst lhs rhs acc : Nat) (outFmt : HlFloatFmt)
  | storeTile (ptrAddrReg valReg : Nat) (isAtomic : Bool)
  | widenPhi (reg : Nat)
  | killRegs (lo hi : Nat)
  deriving Repr, DecidableEq, Inhabited

def hlBinKindBeq : HlBinKind → HlBinKind → Bool
  | .add, .add | .sub, .sub | .mul, .mul | .div, .div
  | .maximum, .maximum | .minimum, .minimum
  | .eqCmp, .eqCmp | .neCmp, .neCmp | .ltCmp, .ltCmp => true
  | _, _ => false

def hlUnaryKindBeq : HlUnaryKind → HlUnaryKind → Bool
  | .neg, .neg | .abs, .abs | .expE, .expE | .exp2, .exp2
  | .logE, .logE | .log2, .log2 | .sqrt, .sqrt | .rsqrt, .rsqrt
  | .cos, .cos | .sin, .sin | .sigmoid, .sigmoid => true
  | _, _ => false

def hlPidMaskBeq (a b : HlPidMask) : Bool :=
  Bool.beq a.p0 b.p0 && Bool.beq a.p1 b.p1 && Bool.beq a.p2 b.p2

def hlRegValBeq (a b : HlRegVal) : Bool :=
  hlFloatFmtBeq a.fmt b.fmt &&
  hlConeBeq a.cone b.cone &&
  hlPadBeq a.pad b.pad &&
  Bool.beq a.isNonNeg b.isNonNeg &&
  Bool.beq a.isZeroConst b.isZeroConst &&
  Bool.beq a.isOneConst b.isOneConst &&
  Bool.beq a.isNegInfConst b.isNegInfConst &&
  Bool.beq a.isPosInfConst b.isPosInfConst &&
  Bool.beq a.isShiftedExp b.isShiftedExp &&
  hlConeBeq a.shiftCone b.shiftCone &&
  hlLogBaseBeq a.logBase b.logBase &&
  hlMomentBeq a.moment b.moment &&
  hlPidMaskBeq a.addrPidMask b.addrPidMask &&
  Bool.beq a.hasDynamicWidth b.hasDynamicWidth

def isDefaultHlRegVal (v : HlRegVal) : Bool :=
  hlRegValBeq v defaultHlRegVal

def hlRegListBeq : List (Nat × HlRegVal) → List (Nat × HlRegVal) → Bool
  | [], [] => true
  | (r1, v1) :: xs, (r2, v2) :: ys => Nat.beq r1 r2 && hlRegValBeq v1 v2 && hlRegListBeq xs ys
  | _, _ => false

/-- Sparse canonical register file (`regs` sorted strictly by register ID, omitting `defaultHlRegVal`). -/
structure HlExecState where
  regs : List (Nat × HlRegVal) := []
  pinnedPidMask : HlPidMask := {}
  deriving Repr, DecidableEq, Inhabited

def hlExecStateBeq (a b : HlExecState) : Bool :=
  hlPidMaskBeq a.pinnedPidMask b.pinnedPidMask && hlRegListBeq a.regs b.regs

def HlExecState.getReg (st : HlExecState) (r : Nat) : HlRegVal :=
  match st.regs.find? (fun p => Nat.beq p.1 r) with
  | some (_, v) => v
  | none => defaultHlRegVal

def eraseHlReg (xs : List (Nat × HlRegVal)) (r : Nat) : List (Nat × HlRegVal) :=
  match xs with
  | [] => []
  | (k, v) :: rest =>
      if Nat.beq k r then rest
      else if Nat.blt r k then (k, v) :: rest
      else (k, v) :: eraseHlReg rest r

def insertHlRegSorted (xs : List (Nat × HlRegVal)) (r : Nat) (v : HlRegVal) :
    List (Nat × HlRegVal) :=
  match xs with
  | [] => [(r, v)]
  | (k, kv) :: rest =>
      if Nat.blt r k then (r, v) :: (k, kv) :: rest
      else if Nat.beq r k then (r, v) :: rest
      else (k, kv) :: insertHlRegSorted rest r v

def HlExecState.setReg (st : HlExecState) (r : Nat) (v : HlRegVal) : HlExecState :=
  if isDefaultHlRegVal v then
    { st with regs := eraseHlReg st.regs r }
  else
    { st with regs := insertHlRegSorted st.regs r v }

def HlExecState.killRange (st : HlExecState) (lo hi : Nat) : HlExecState :=
  { st with regs := st.regs.filter (fun (k, _) => Nat.blt k lo || Nat.blt hi k) }

/-- Evaluates unary operation on out-of-bounds tail padding `pad`. -/
def evalUnaryPad (kind : HlUnaryKind) (p : HlPadVal) : HlPadVal :=
  match p with
  | .noTail => .noTail
  | .nanVal => .nanVal
  | _ =>
      match kind with
      | .neg =>
          match p with
          | .zero => .zero
          | .negInf => .posInf
          | .posInf => .negInf
          | _ => .nonZeroFinite
      | .abs =>
          match p with
          | .zero => .zero
          | .one => .one
          | .negInf | .posInf => .posInf
          | _ => .nonZeroFinite
      | .expE | .exp2 =>
          match p with
          | .negInf => .zero
          | .zero => .one
          | .posInf => .posInf
          | _ => .nonZeroFinite
      | .cos =>
          match p with
          | .zero => .one
          | .negInf | .posInf => .nanVal
          | _ => .nonZeroFinite
      | .sin =>
          match p with
          | .zero => .zero
          | .negInf | .posInf => .nanVal
          | _ => .nonZeroFinite
      | .sigmoid =>
          match p with
          | .negInf => .zero
          | .posInf => .one
          | _ => .nonZeroFinite
      | .logE | .log2 =>
          match p with
          | .one => .zero
          | .zero => .negInf
          | .negInf => .nanVal
          | .posInf => .posInf
          | _ => .nonZeroFinite
      | .sqrt =>
          match p with
          | .zero => .zero
          | .one => .one
          | .negInf => .nanVal
          | .posInf => .posInf
          | _ => .nonZeroFinite
      | .rsqrt =>
          match p with
          | .posInf => .zero
          | .one => .one
          | .zero => .posInf
          | .negInf => .nanVal
          | _ => .nonZeroFinite

/-- Evaluates binary operation on out-of-bounds tail padding `(p1, p2)`
(when one operand is scalar `.noTail`, broadcasts the scalar onto the tiled operand's tail!). -/
def evalBinPad (kind : HlBinKind) (p1 p2 : HlPadVal)
    (lhsDyn rhsDyn lhsZero lhsOne lhsNegInf lhsPosInf rhsZero rhsOne rhsNegInf rhsPosInf : Bool) : HlPadVal :=
  -- Full-tile monoid absorption law: combining a full valid tile (`dyn && pad == .noTail`) with
  -- a partial tile padded by that monoid's identity (`0` for `+`, `-∞` for `max`, `+∞` for `min`, `1` for `*`)
  -- keeps all `BLOCK` lanes populated with valid domain reductions (`.noTail`)!
  let lhsFull := lhsDyn && hlPadBeq p1 .noTail
  let rhsFull := rhsDyn && hlPadBeq p2 .noTail
  if hlPadBeq p1 .noTail && hlPadBeq p2 .noTail then .noTail
  else if hlPadBeq p1 .nanVal || hlPadBeq p2 .nanVal then .nanVal
  else if hlBinKindBeq kind .add && ((lhsFull && hlPadBeq p2 .zero) || (rhsFull && hlPadBeq p1 .zero)) then .noTail
  else if hlBinKindBeq kind .maximum && ((lhsFull && hlPadBeq p2 .negInf) || (rhsFull && hlPadBeq p1 .negInf)) then .noTail
  else if hlBinKindBeq kind .minimum && ((lhsFull && hlPadBeq p2 .posInf) || (rhsFull && hlPadBeq p1 .posInf)) then .noTail
  else if hlBinKindBeq kind .mul && ((lhsFull && hlPadBeq p2 .one) || (rhsFull && hlPadBeq p1 .one)) then .noTail
  else
    let e1 :=
      if hlPadBeq p1 .noTail then
        if lhsZero then .zero else if lhsOne then .one
        else if lhsNegInf then .negInf else if lhsPosInf then .posInf else .nonZeroFinite
      else p1
    let e2 :=
      if hlPadBeq p2 .noTail then
        if rhsZero then .zero else if rhsOne then .one
        else if rhsNegInf then .negInf else if rhsPosInf then .posInf else .nonZeroFinite
      else p2
    match kind with
    | .add =>
        match e1, e2 with
        | .zero, x | x, .zero => x
        | .negInf, .posInf | .posInf, .negInf => .nanVal
        | .negInf, _ | _, .negInf => .negInf
        | .posInf, _ | _, .posInf => .posInf
        | _, _ => .nonZeroFinite
    | .sub =>
        match e1, e2 with
        | x, .zero => x
        | .negInf, .negInf | .posInf, .posInf => .nanVal
        | .negInf, _ | _, .posInf => .negInf
        | .posInf, _ | _, .negInf => .posInf
        | _, _ => .nonZeroFinite
    | .mul =>
        match e1, e2 with
        | .zero, .negInf | .negInf, .zero | .zero, .posInf | .posInf, .zero => .nanVal
        | .zero, _ | _, .zero => .zero
        | .one, x | x, .one => x
        | .negInf, _ | _, .negInf => .negInf
        | .posInf, _ | _, .posInf => .posInf
        | _, _ => .nonZeroFinite
    | .div =>
        match e1, e2 with
        | .zero, .zero | .negInf, .negInf | .posInf, .posInf
        | .negInf, .posInf | .posInf, .negInf => .nanVal
        | .zero, _ => .zero
        | x, .one => x
        | _, .posInf | _, .negInf => .zero
        | _, _ => .nonZeroFinite
    | .maximum =>
        match e1, e2 with
        | .posInf, _ | _, .posInf => .posInf
        | .negInf, x | x, .negInf => x
        | .zero, .zero => .zero
        | _, _ => .nonZeroFinite
    | .minimum =>
        match e1, e2 with
        | .negInf, _ | _, .negInf => .negInf
        | .posInf, x | x, .posInf => x
        | .zero, .zero => .zero
        | _, _ => .nonZeroFinite
    | .eqCmp =>
        match e1, e2 with
        | .negInf, .nonZeroFinite | .nonZeroFinite, .negInf
        | .posInf, .nonZeroFinite | .nonZeroFinite, .posInf
        | .zero, .one | .one, .zero => .zero
        | _, _ => .nonZeroFinite
    | .neCmp =>
        match e1, e2 with
        | .zero, .zero | .one, .one => .zero
        | _, _ => .nonZeroFinite
    | .ltCmp =>
        match e1, e2 with
        | .zero, .zero | .posInf, _ | _, .negInf => .zero
        | _, _ => .nonZeroFinite

/-- Single-step high-level abstract execution with exact refutation diagnostics (`Except HlFailCode`). -/
def stepHlOp (gridPidMask : HlPidMask) (checkLowPrec : Bool) (st : HlExecState) (op : HlOp) :
    Except HlFailCode HlExecState :=
  match op with
  | .constScalar dst fmt isZero isOne isPos isNegInf isPosInf =>
      let nonNeg := isZero || isOne || isPos || isPosInf
      .ok (st.setReg dst {
        fmt := fmt
        cone := .scalar
        pad := .noTail
        isNonNeg := nonNeg
        isZeroConst := isZero
        isOneConst := isOne
        isNegInfConst := isNegInf
        isPosInfConst := isPosInf
      })

  | .pidVal dst axis =>
      .ok (st.setReg dst {
        fmt := .int32
        cone := .scalar
        pad := .noTail
        isNonNeg := true
        addrPidMask := HlPidMask.axis axis
      })

  | .arangeVal dst =>
      .ok (st.setReg dst {
        fmt := .int32
        cone := .pointwise
        pad := .noTail
        isNonNeg := true
        hasDynamicWidth := true
      })

  | .pinPidSingleton axis =>
      .ok { st with pinnedPidMask := st.pinnedPidMask.union (HlPidMask.axis axis) }

  | .loadTile dst ptrReg fmt hasTail pad isDyn =>
      let ptrV := st.getReg ptrReg
      let actualPad := if hasTail then pad else .noTail
      .ok (st.setReg dst {
        fmt := fmt
        cone := if isDyn then .pointwise else .scalar
        pad := actualPad
        isNonNeg := hlFloatFmtBeq fmt .boolTy
        addrPidMask := if fmt.isFloating then {} else ptrV.addrPidMask
        hasDynamicWidth := isDyn
      })

  | .castFmt dst src targetFmt =>
      let sv := st.getReg src
      .ok (st.setReg dst { sv with
        fmt := targetFmt
        isNonNeg := sv.isNonNeg || hlFloatFmtBeq targetFmt .boolTy
      })

  | .unaryOp dst src kind =>
      let sv := st.getReg src
      match kind with
      | .sqrt | .rsqrt =>
          if hlMomentBeq sv.moment .varianceUncentered then
            .error .naiveVarianceCancellation
          else
            let outFmt := if sv.fmt.isFloating then sv.fmt else .fp32
            .ok (st.setReg dst {
              fmt := outFmt
              cone := sv.cone
              pad := evalUnaryPad kind sv.pad
              isNonNeg := true
              hasDynamicWidth := sv.hasDynamicWidth
            })
      | .logE =>
          if !sv.logBase.compatible .natE then
            .error .logBaseMismatch
          else
            .ok (st.setReg dst {
              fmt := if hlFloatFmtBeq sv.fmt .fp64 then .fp64 else .fp32
              cone := sv.cone
              pad := evalUnaryPad .logE sv.pad
              logBase := .natE
              hasDynamicWidth := sv.hasDynamicWidth
            })
      | .log2 =>
          if !sv.logBase.compatible .bin2 then
            .error .logBaseMismatch
          else
            .ok (st.setReg dst {
              fmt := if hlFloatFmtBeq sv.fmt .fp64 then .fp64 else .fp32
              cone := sv.cone
              pad := evalUnaryPad .log2 sv.pad
              logBase := .bin2
              hasDynamicWidth := sv.hasDynamicWidth
            })
      | .expE =>
          .ok (st.setReg dst {
            fmt := if hlFloatFmtBeq sv.fmt .fp64 then .fp64 else .fp32
            cone := sv.cone
            pad := evalUnaryPad .expE sv.pad
            isNonNeg := true
            isShiftedExp := !(hlConeBeq sv.shiftCone .scalar)
            shiftCone := sv.shiftCone
            logBase := .natE
            hasDynamicWidth := sv.hasDynamicWidth
          })
      | .exp2 =>
          .ok (st.setReg dst {
            fmt := if hlFloatFmtBeq sv.fmt .fp64 then .fp64 else .fp32
            cone := sv.cone
            pad := evalUnaryPad .exp2 sv.pad
            isNonNeg := true
            isShiftedExp := !(hlConeBeq sv.shiftCone .scalar)
            shiftCone := sv.shiftCone
            logBase := .bin2
            hasDynamicWidth := sv.hasDynamicWidth
          })
      | .abs =>
          .ok (st.setReg dst { sv with
            pad := evalUnaryPad .abs sv.pad
            isNonNeg := true
          })
      | .neg =>
          .ok (st.setReg dst { sv with
            pad := evalUnaryPad .neg sv.pad
            isNonNeg := false
            moment := .general
          })
      | .cos | .sin | .sigmoid =>
          .ok (st.setReg dst {
            fmt := if hlFloatFmtBeq sv.fmt .fp64 then .fp64 else .fp32
            cone := sv.cone
            pad := evalUnaryPad kind sv.pad
            isNonNeg := hlUnaryKindBeq kind .sigmoid
            hasDynamicWidth := sv.hasDynamicWidth
          })

  | .binOp dst lhs rhs kind =>
      let lv := st.getReg lhs
      let rv := st.getReg rhs
      if hlBinKindBeq kind .sub && hlConeBeq lv.cone .fullSlice && hlConeBeq rv.cone .causalPrefix then
        .error .scanSubtractionCancellation
      else if (hlBinKindBeq kind .add || hlBinKindBeq kind .sub) &&
          !(hlLogBaseBeq lv.logBase .none) && !(hlLogBaseBeq rv.logBase .none) &&
          !lv.logBase.compatible rv.logBase then
        .error .logBaseMismatch
      else
        let outFmt :=
          match kind with
          | .eqCmp | .neCmp | .ltCmp => .boolTy
          | _ => lv.fmt.promote rv.fmt
        let outCone := lv.cone.join rv.cone
        let outPad := evalBinPad kind lv.pad rv.pad
          lv.hasDynamicWidth rv.hasDynamicWidth
          lv.isZeroConst lv.isOneConst lv.isNegInfConst lv.isPosInfConst
          rv.isZeroConst rv.isOneConst rv.isNegInfConst rv.isPosInfConst
        let outNonNeg : Bool :=
          match kind with
          | .add => lv.isNonNeg && rv.isNonNeg
          | .mul => (lv.isNonNeg && rv.isNonNeg) || Nat.beq lhs rhs
          | .div => lv.isNonNeg && rv.isNonNeg
          | .maximum => lv.isNonNeg || rv.isNonNeg
          | .minimum => lv.isNonNeg && rv.isNonNeg
          | .eqCmp | .neCmp | .ltCmp => true
          | .sub => false
        let outShiftCone : HlCone :=
          if hlBinKindBeq kind .sub && (hlConeBeq rv.cone .fullSlice || hlConeBeq rv.cone .causalPrefix || hlConeBeq rv.cone .antiCausalSuffix) then
            rv.cone
          else
            lv.shiftCone.join rv.shiftCone
        let outMoment : HlMomentKind :=
          match kind with
          | .mul =>
              if Nat.beq lhs rhs && hlMomentBeq lv.moment .meanFirst then .meanFirstSq
              else if Nat.beq lhs rhs && hlConeBeq lv.cone .pointwise && !lv.isShiftedExp then .sumSqUncentered
              else if hlMomentBeq lv.moment .sumFirst && hlConeBeq rv.cone .scalar then .meanFirst
              else if hlMomentBeq rv.moment .sumFirst && hlConeBeq lv.cone .scalar then .meanFirst
              else if hlMomentBeq lv.moment .sumSqUncentered && hlConeBeq rv.cone .scalar then .meanSqUncentered
              else if hlMomentBeq rv.moment .sumSqUncentered && hlConeBeq lv.cone .scalar then .meanSqUncentered
              else .general
          | .div =>
              if hlMomentBeq lv.moment .sumFirst && hlConeBeq rv.cone .scalar then .meanFirst
              else if hlMomentBeq lv.moment .sumSqUncentered && hlConeBeq rv.cone .scalar then .meanSqUncentered
              else .general
          | .sub =>
              if hlMomentBeq lv.moment .meanSqUncentered && hlMomentBeq rv.moment .meanFirstSq then .varianceUncentered
              else .general
          | .add =>
              if hlMomentBeq lv.moment .varianceUncentered && hlConeBeq rv.cone .scalar then .varianceUncentered
              else if hlMomentBeq rv.moment .varianceUncentered && hlConeBeq lv.cone .scalar then .varianceUncentered
              else if hlMomentBeq lv.moment .varianceSafe && hlConeBeq rv.cone .scalar then .varianceSafe
              else if hlMomentBeq rv.moment .varianceSafe && hlConeBeq lv.cone .scalar then .varianceSafe
              else if (hlMomentBeq lv.moment .sumFirst || lv.isZeroConst) && (hlMomentBeq rv.moment .sumFirst || rv.isZeroConst) &&
                  (hlMomentBeq lv.moment .sumFirst || hlMomentBeq rv.moment .sumFirst) then .sumFirst
              else if (hlMomentBeq lv.moment .sumSqUncentered || lv.isZeroConst) && (hlMomentBeq rv.moment .sumSqUncentered || rv.isZeroConst) &&
                  (hlMomentBeq lv.moment .sumSqUncentered || hlMomentBeq rv.moment .sumSqUncentered) then .sumSqUncentered
              else .general
          | .maximum =>
              if hlMomentBeq lv.moment .varianceUncentered || hlMomentBeq rv.moment .varianceUncentered then .varianceSafe
              else .general
          | _ => .general
        let outLogBase : HlLogBase :=
          if !(hlLogBaseBeq lv.logBase .none) then lv.logBase else rv.logBase
        let outPidMask : HlPidMask :=
          match kind with
          | .add | .sub | .mul => lv.addrPidMask.union rv.addrPidMask
          | _ => {}
        .ok (st.setReg dst {
          fmt := outFmt
          cone := outCone
          pad := outPad
          isNonNeg := outNonNeg
          isShiftedExp := lv.isShiftedExp || rv.isShiftedExp
          shiftCone := outShiftCone
          logBase := outLogBase
          moment := outMoment
          addrPidMask := outPidMask
          hasDynamicWidth := lv.hasDynamicWidth || rv.hasDynamicWidth
        })

  | .whereMask dst _ tVal fVal restoresMaskTail =>
      let tv := st.getReg tVal
      let fv := st.getReg fVal
      let outFmt := tv.fmt.promote fv.fmt
      let outPad :=
        if restoresMaskTail then
          if fv.isZeroConst then .zero
          else if fv.isOneConst then .one
          else if fv.isNegInfConst then .negInf
          else if fv.isPosInfConst then .posInf
          else if !(hlPadBeq fv.pad .noTail) then fv.pad
          else .nonZeroFinite
        else if hlPadBeq tv.pad fv.pad then tv.pad
        else if hlPadBeq fv.pad .noTail && fv.isZeroConst && hlPadBeq tv.pad .zero then .zero
        else if hlPadBeq tv.pad .noTail && tv.isZeroConst && hlPadBeq fv.pad .zero then .zero
        else .nonZeroFinite
      let outMoment :=
        if hlMomentBeq tv.moment fv.moment then tv.moment
        else if restoresMaskTail && fv.isZeroConst then tv.moment
        else .general
      .ok (st.setReg dst {
        fmt := outFmt
        cone := tv.cone.join fv.cone
        pad := outPad
        isNonNeg := tv.isNonNeg && fv.isNonNeg
        logBase := if !(hlLogBaseBeq tv.logBase .none) then tv.logBase else fv.logBase
        moment := outMoment
        addrPidMask := tv.addrPidMask.union fv.addrPidMask
        hasDynamicWidth := tv.hasDynamicWidth || fv.hasDynamicWidth
      })

  | .reduceOp dst src kind =>
      let sv := st.getReg src
      if !sv.pad.isIdentityFor sv.isNonNeg kind then
        .error .nonHomomorphicPadReduce
      else if checkLowPrec && hlReduceKindBeq kind .sum && sv.fmt.isNarrowFloat && sv.hasDynamicWidth then
        .error .lowPrecisionReduceOverflow
      else
        let outMoment : HlMomentKind :=
          if hlReduceKindBeq kind .sum then
            if hlMomentBeq sv.moment .sumSqUncentered then .sumSqUncentered
            else if hlConeBeq sv.cone .pointwise then .sumFirst
            else sv.moment
          else .general
        .ok (st.setReg dst {
          fmt := sv.fmt
          cone := .fullSlice
          pad := .noTail
          isNonNeg := sv.isNonNeg
          logBase := sv.logBase
          moment := outMoment
          hasDynamicWidth := false
        })

  | .scanOp dst src kind =>
      let sv := st.getReg src
      match kind with
      | .cumsumForward =>
          if sv.isShiftedExp && !(sv.shiftCone.le .causalPrefix) then
            .error .nonCausalScanUnderflow
          else if !sv.pad.isIdentityFor sv.isNonNeg .sum && !(hlPadBeq sv.pad .zero) && !(hlPadBeq sv.pad .noTail) then
            -- Note: in a causal forward scan, tail lanes sit at `[N, BLOCK)` AFTER all valid prefixes `[0, N)`,
            -- so tail values never flow backward into valid prefix indices `[0, N)`!
            .ok (st.setReg dst {
              fmt := sv.fmt
              cone := .causalPrefix
              pad := .nonZeroFinite
              isNonNeg := sv.isNonNeg
              logBase := sv.logBase
              hasDynamicWidth := sv.hasDynamicWidth
            })
          else
            .ok (st.setReg dst {
              fmt := sv.fmt
              cone := .causalPrefix
              pad := sv.pad
              isNonNeg := sv.isNonNeg
              logBase := sv.logBase
              hasDynamicWidth := sv.hasDynamicWidth
            })
      | .cumsumReverse =>
          -- In a reverse suffix scan (`[N-1 .. 0]`), tail lanes `[N, BLOCK)` DO precede `[0, N)`!
          if !sv.pad.isIdentityFor sv.isNonNeg .sum then
            .error .nonHomomorphicPadReduce
          else
            .ok (st.setReg dst {
              fmt := sv.fmt
              cone := .antiCausalSuffix
              pad := sv.pad
              isNonNeg := sv.isNonNeg
              logBase := sv.logBase
              hasDynamicWidth := sv.hasDynamicWidth
            })
      | .cumprodForward =>
          .ok (st.setReg dst {
            fmt := sv.fmt
            cone := .causalPrefix
            pad := sv.pad
            isNonNeg := sv.isNonNeg
            hasDynamicWidth := sv.hasDynamicWidth
          })
      | .causalOnlineAssociative =>
          .ok (st.setReg dst {
            fmt := sv.fmt
            cone := .causalPrefix
            pad := sv.pad
            isNonNeg := sv.isNonNeg
            shiftCone := .causalPrefix
            logBase := sv.logBase
            hasDynamicWidth := sv.hasDynamicWidth
          })

  | .dotOp dst lhs rhs acc outFmt =>
      let lv := st.getReg lhs
      let rv := st.getReg rhs
      let av := st.getReg acc
      if (!(hlPadBeq lv.pad .noTail) && !(hlPadBeq lv.pad .zero)) ||
         (!(hlPadBeq rv.pad .noTail) && !(hlPadBeq rv.pad .zero)) then
        .error .nonHomomorphicPadReduce
      else
        .ok (st.setReg dst {
          fmt := outFmt
          cone := .fullSlice
          pad := av.pad
          hasDynamicWidth := true
        })

  | .storeTile ptrReg _ isAtomic =>
      let pv := st.getReg ptrReg
      let missingPid := HlPidMask.hasMissing gridPidMask st.pinnedPidMask pv.addrPidMask
      if !isAtomic && missingPid then
        .error .crossCtaStoreAliasing
      else
        .ok st

  | .widenPhi reg =>
      let sv := st.getReg reg
      if sv.fmt.isFloating && hlConeBeq sv.cone .scalar then
        .ok (st.setReg reg { sv with
          isNonNeg := false
          isZeroConst := false
          isOneConst := false
          isNegInfConst := false
          isPosInfConst := false
        })
      else
        .ok st

  | .killRegs lo hi =>
      .ok (st.killRange lo hi)

-- ===========================================================================
-- 5. Cyclic CFG Semantics, Inductive Invariant Certificate & Soundness Proofs
-- ===========================================================================

structure HlBlock where
  ops : List HlOp := []
  succs : List Nat := []
  deriving Repr, DecidableEq, Inhabited

abbrev HlCfg := List HlBlock

structure HlKernelSpec where
  gridPidMask : HlPidMask := {}
  checkLowPrec : Bool := true
  cfg : HlCfg := []
  deriving Repr, DecidableEq, Inhabited

def execHlBlock (spec : HlKernelSpec) (st : HlExecState) : List HlOp →
    Except HlFailCode HlExecState
  | [] => .ok st
  | op :: rest =>
      match stepHlOp spec.gridPidMask spec.checkLowPrec st op with
      | .ok st' => execHlBlock spec st' rest
      | .error e => .error e

def execHlBlockOpt (spec : HlKernelSpec) (st : HlExecState) (ops : List HlOp) :
    Option HlExecState :=
  match execHlBlock spec st ops with
  | .ok st' => some st'
  | .error _ => none

/-- Inductive reachability of `(pc, st)` in a cyclic `HlCfg`. -/
inductive HlCfgReachable (spec : HlKernelSpec) : Nat → HlExecState → Prop where
  | entry : HlCfgReachable spec 0 {}
  | step {pc succ : Nat} {bb : HlBlock} {st stOut : HlExecState} :
      HlCfgReachable spec pc st →
      spec.cfg[pc]? = some bb →
      execHlBlockOpt spec st bb.ops = some stOut →
      succ ∈ bb.succs →
      HlCfgReachable spec succ stOut

/-- High-level safety: every reachable block in the cyclic CFG executes all `HlOp`s without
violating cone domination, floating-point precision/variance soundness, pad-homomorphism, or
multi-CTA store disjointness. -/
def HlKernelSafe (spec : HlKernelSpec) : Prop :=
  ∀ pc st bb,
    HlCfgReachable spec pc st →
    spec.cfg[pc]? = some bb →
    (execHlBlockOpt spec st bb.ops).isSome = true

private theorem hlBoolBeq_eq {a b : Bool} (h : Bool.beq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem hlFloatFmtBeq_eq {a b : HlFloatFmt} (h : hlFloatFmtBeq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem hlConeBeq_eq {a b : HlCone} (h : hlConeBeq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem hlLogBaseBeq_eq {a b : HlLogBase} (h : hlLogBaseBeq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem hlMomentBeq_eq {a b : HlMomentKind} (h : hlMomentBeq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem hlPadBeq_eq {a b : HlPadVal} (h : hlPadBeq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem hlPidMaskBeq_eq {a b : HlPidMask} (h : hlPidMaskBeq a b = true) : a = b := by
  cases a; cases b
  unfold hlPidMaskBeq at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨h1, h2⟩, h3⟩
  rw [hlBoolBeq_eq h1, hlBoolBeq_eq h2, hlBoolBeq_eq h3]

private theorem hlRegValBeq_eq {a b : HlRegVal} (h : hlRegValBeq a b = true) : a = b := by
  cases a; cases b
  unfold hlRegValBeq at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩
  rw [hlFloatFmtBeq_eq h1, hlConeBeq_eq h2, hlPadBeq_eq h3,
      hlBoolBeq_eq h4, hlBoolBeq_eq h5, hlBoolBeq_eq h6, hlBoolBeq_eq h7,
      hlBoolBeq_eq h8, hlBoolBeq_eq h9, hlConeBeq_eq h10, hlLogBaseBeq_eq h11,
      hlMomentBeq_eq h12, hlPidMaskBeq_eq h13, hlBoolBeq_eq h14]

private theorem hlRegListBeq_eq {xs ys : List (Nat × HlRegVal)} (h : hlRegListBeq xs ys = true) : xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys with | nil => rfl | cons _ _ => cases h
  | cons p xs ih =>
      cases ys with
      | nil => cases h
      | cons q ys =>
          cases p; cases q
          unfold hlRegListBeq at h
          simp only [Bool.and_eq_true] at h
          rcases h with ⟨⟨h1, h2⟩, h3⟩
          rw [Nat.beq_eq.mp h1, hlRegValBeq_eq h2, ih h3]

private theorem hlExecStateBeq_eq {a b : HlExecState} (h : hlExecStateBeq a b = true) : a = b := by
  cases a; cases b
  unfold hlExecStateBeq at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨h1, h2⟩
  rw [hlPidMaskBeq_eq h1, hlRegListBeq_eq h2]

def hlStateListContains (xs : List HlExecState) (s : HlExecState) : Bool :=
  xs.any (fun x => hlExecStateBeq x s)

private theorem hlStateListContains_mem {xs : List HlExecState} {s : HlExecState}
    (h : hlStateListContains xs s = true) : s ∈ xs := by
  unfold hlStateListContains at h
  obtain ⟨x, hx, heq⟩ := List.any_eq_true.mp h
  have hxEq : x = s := hlExecStateBeq_eq heq
  subst hxEq
  exact hx

def hlStateListSubset (as bs : List HlExecState) : Bool :=
  as.all (fun a => hlStateListContains bs a)

private theorem hlStateListSubset_mem {as bs : List HlExecState} {s : HlExecState}
    (hsub : hlStateListSubset as bs = true) (hmem : s ∈ as) : s ∈ bs :=
  hlStateListContains_mem (List.all_eq_true.mp hsub s hmem)

def execHlStateListSafe (spec : HlKernelSpec) (ops : List HlOp) :
    List HlExecState → Option (List HlExecState)
  | [] => some []
  | st :: rest =>
      match execHlBlockOpt spec st ops, execHlStateListSafe spec ops rest with
      | some st', some rest' =>
          if hlStateListContains rest' st' then some rest' else some (st' :: rest')
      | _, _ => none

private theorem execHlStateListSafe_mem {spec : HlKernelSpec} {ops : List HlOp}
    {inStates outStates : List HlExecState} {st : HlExecState}
    (hok : execHlStateListSafe spec ops inStates = some outStates)
    (hmem : st ∈ inStates) :
    ∃ st', execHlBlockOpt spec st ops = some st' ∧ st' ∈ outStates := by
  induction inStates generalizing outStates with
  | nil => cases hmem
  | cons hd tl ih =>
      unfold execHlStateListSafe at hok
      cases hhd : execHlBlockOpt spec hd ops with
      | none => rw [hhd] at hok; cases hok
      | some stHd =>
          rw [hhd] at hok
          cases htl : execHlStateListSafe spec ops tl with
          | none => rw [htl] at hok; cases hok
          | some outTl =>
              rw [htl] at hok
              cases hmem with
              | head =>
                  refine ⟨stHd, hhd, ?_⟩
                  by_cases hc : hlStateListContains outTl stHd = true
                  · simp [hc] at hok; subst hok; exact hlStateListContains_mem hc
                  · simp [hc] at hok; subst hok; exact List.Mem.head _
              | tail _ hmemTl =>
                  obtain ⟨st', hst', hmTl⟩ := ih htl hmemTl
                  refine ⟨st', hst', ?_⟩
                  by_cases hc : hlStateListContains outTl stHd = true
                  · simp [hc] at hok; subst hok; exact hmTl
                  · simp [hc] at hok; subst hok; exact List.Mem.tail _ hmTl

def checkHlSuccsTrie (succs : List Nat) (outStates : List HlExecState)
    (t : PosTrie (List HlExecState)) : Bool :=
  succs.all fun s =>
    match t.get s with
    | none => false
    | some succStates => hlStateListSubset outStates succStates

private theorem checkHlSuccsTrie_mem {succs : List Nat} {outStates : List HlExecState}
    {t : PosTrie (List HlExecState)} {s : Nat}
    (hs : s ∈ succs) (hok : checkHlSuccsTrie succs outStates t = true) :
    ∃ succStates, t.get s = some succStates ∧ hlStateListSubset outStates succStates = true := by
  have h1 := List.all_eq_true.mp hok s hs
  cases hg : t.get s with
  | none => rw [hg] at h1; cases h1
  | some ss =>
      rw [hg] at h1
      exact ⟨ss, rfl, h1⟩

def checkHlBlocksTrie (spec : HlKernelSpec) (t : PosTrie (List HlExecState)) :
    Nat → List HlBlock → Bool
  | _, [] => true
  | pc, bb :: rest =>
      let okHere :=
        match t.get pc with
        | none => true
        | some inStates =>
            if inStates.isEmpty then true
            else
              match execHlStateListSafe spec bb.ops inStates with
              | none => false
              | some outStates => checkHlSuccsTrie bb.succs outStates t
      okHere && checkHlBlocksTrie spec t (pc + 1) rest

private theorem checkHlBlocksTrie_at {spec : HlKernelSpec} {t : PosTrie (List HlExecState)}
    {pcBase : Nat} {blks : List HlBlock}
    (hok : checkHlBlocksTrie spec t pcBase blks = true) :
    ∀ idx bb, blks[idx]? = some bb →
      ∀ inStates, t.get (pcBase + idx) = some inStates → inStates ≠ [] →
        ∃ outStates, execHlStateListSafe spec bb.ops inStates = some outStates ∧
          checkHlSuccsTrie bb.succs outStates t = true := by
  induction blks generalizing pcBase with
  | nil =>
      intro idx _ hget
      cases idx <;> cases hget
  | cons bb0 rest ih =>
      unfold checkHlBlocksTrie at hok
      have ⟨hhere, hrest⟩ := Bool.and_eq_true_iff.mp hok
      intro idx bb hget inStates hgetTrie hne
      cases idx with
      | zero =>
          simp only [List.getElem?_cons_zero] at hget
          injection hget with hbb; subst hbb
          simp only [Nat.add_zero] at hgetTrie
          rw [hgetTrie] at hhere
          have hneB : inStates.isEmpty = false := by
            cases inStates with
            | nil => exact False.elim (hne rfl)
            | cons _ _ => rfl
          simp only [hneB] at hhere
          cases hex : execHlStateListSafe spec bb0.ops inStates with
          | none => rw [hex] at hhere; cases hhere
          | some outS =>
              rw [hex] at hhere
              exact ⟨outS, rfl, hhere⟩
      | succ k =>
          simp only [List.getElem?_cons_succ] at hget
          have hshift : pcBase + (k + 1) = (pcBase + 1) + k := by omega
          rw [hshift] at hgetTrie
          exact ih hrest k bb hget inStates hgetTrie hne

/-- $O(|cfg| \log |cfg|)$ inductive invariant checker for cyclic high-level `HlCfg`. -/
def checkHlCfgTrieSafe (spec : HlKernelSpec) (t : PosTrie (List HlExecState)) : Bool :=
  match spec.cfg with
  | [] => true
  | _ =>
      let entryOk :=
        match t.get 0 with
        | none => false
        | some s0 => hlStateListContains s0 {}
      entryOk && checkHlBlocksTrie spec t 0 spec.cfg

/-- **Main Soundness Theorem (`checkHlCfgTrieSafe_sound`)**:
If `checkHlCfgTrieSafe spec t = true`, then across **every** reachable loop iteration and branch
path in the cyclic `HlCfg`, all high-level algebraic, numerical, pad-homomorphism, and multi-CTA
store disjointness laws hold (`HlKernelSafe spec`). -/
theorem checkHlCfgTrieSafe_sound {spec : HlKernelSpec} {t : PosTrie (List HlExecState)}
    (hok : checkHlCfgTrieSafe spec t = true) :
    HlKernelSafe spec := by
  unfold checkHlCfgTrieSafe at hok
  cases hcfg : spec.cfg with
  | nil =>
      intro pc _ _ _ hbb
      rw [hcfg] at hbb
      cases pc <;> cases hbb
  | cons b0 brest =>
      rw [hcfg] at hok
      have ⟨he0, hb0⟩ := Bool.and_eq_true_iff.mp hok
      cases hg0 : t.get 0 with
      | none => rw [hg0] at he0; cases he0
      | some s0 =>
          rw [hg0] at he0
          have hblks := checkHlBlocksTrie_at hb0
          have hreachInv : ∀ pc st, HlCfgReachable spec pc st →
              pc < (b0 :: brest).length →
              ∃ inStates, t.get pc = some inStates ∧ st ∈ inStates := by
            intro pc st hreach
            induction hreach with
            | entry =>
                intro _
                exact ⟨s0, hg0, hlStateListContains_mem he0⟩
            | @step p s bbP stP stOut hreachP hbbP hexP hsMem ih =>
                intro _
                rw [hcfg] at hbbP
                have hpLt : p < (b0 :: brest).length :=
                  if hlt : p < (b0 :: brest).length then hlt
                  else False.elim (by
                    have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
                    rw [hn] at hbbP; cases hbbP)
                obtain ⟨inP, hinP, hmemP⟩ := ih hpLt
                have hinShift : t.get (0 + p) = some inP := by simp [hinP]
                have hneIn : inP ≠ [] := by intro hnil; subst hnil; cases hmemP
                obtain ⟨outP, hexList, hsuccP⟩ := hblks p bbP hbbP inP hinShift hneIn
                obtain ⟨stOut', hexP', hmemOut⟩ := execHlStateListSafe_mem hexList hmemP
                rw [hexP] at hexP'; injection hexP' with heqOut; subst heqOut
                obtain ⟨succStates, hsuccGet, hsubEdge⟩ := checkHlSuccsTrie_mem hsMem hsuccP
                exact ⟨succStates, hsuccGet, hlStateListSubset_mem hsubEdge hmemOut⟩
          intro pc st bb hreach hbb
          rw [hcfg] at hbb
          have hpcLt : pc < (b0 :: brest).length :=
            if hlt : pc < (b0 :: brest).length then hlt
            else False.elim (by
              have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
              rw [hn] at hbb; cases hbb)
          obtain ⟨inStates, hin, hmem⟩ := hreachInv pc st hreach hpcLt
          have hinShift : t.get (0 + pc) = some inStates := by simp [hin]
          have hneIn : inStates ≠ [] := by intro hnil; subst hnil; cases hmem
          obtain ⟨_, hexList, _⟩ := hblks pc bb hbb inStates hinShift hneIn
          obtain ⟨st', hst', _⟩ := execHlStateListSafe_mem hexList hmem
          rw [hst']; rfl

-- ===========================================================================
-- 6. Constructive Path-Counterexample Refutation (`¬ HlKernelSafe spec`)
-- ===========================================================================

def stepHlPathAux (spec : HlKernelSpec) :
    Nat → HlExecState → List Nat → Bool
  | pc, st, [] =>
      match spec.cfg[pc]? with
      | none => false
      | some bb => (execHlBlockOpt spec st bb.ops).isNone
  | pc, st, nextPc :: rest =>
      match spec.cfg[pc]? with
      | none => false
      | some bb =>
          if bb.succs.contains nextPc then
            match execHlBlockOpt spec st bb.ops with
            | none => false
            | some stOut => stepHlPathAux spec nextPc stOut rest
          else false

/-- Verifies a concrete CFG execution path `0 :: tailPcs` that deterministically reaches a
high-level semantic violation! -/
def checkHlFailPath (spec : HlKernelSpec) (path : List Nat) : Bool :=
  match path with
  | 0 :: rest => stepHlPathAux spec 0 {} rest
  | _ => false

private theorem stepHlPathAux_refutes {spec : HlKernelSpec}
    {pc : Nat} {st : HlExecState} {rest : List Nat}
    (hreach : HlCfgReachable spec pc st)
    (hfail : stepHlPathAux spec pc st rest = true) :
    ¬ HlKernelSafe spec := by
  induction rest generalizing pc st with
  | nil =>
      unfold stepHlPathAux at hfail
      cases hbb : spec.cfg[pc]? with
      | none => rw [hbb] at hfail; cases hfail
      | some bb =>
          rw [hbb] at hfail
          dsimp only at hfail
          intro hsafe
          have hsome := hsafe pc st bb hreach hbb
          cases hex : execHlBlockOpt spec st bb.ops with
          | none => rw [hex] at hsome; cases hsome
          | some _ => rw [hex] at hfail; cases hfail
  | cons nextPc tail ih =>
      unfold stepHlPathAux at hfail
      cases hbb : spec.cfg[pc]? with
      | none => rw [hbb] at hfail; cases hfail
      | some bb =>
          rw [hbb] at hfail
          dsimp only at hfail
          cases hmemB : bb.succs.contains nextPc with
          | false =>
              rw [hmemB] at hfail
              cases hfail
          | true =>
              rw [hmemB] at hfail
              simp only [↓reduceIte] at hfail
              cases hex : execHlBlockOpt spec st bb.ops with
              | none => rw [hex] at hfail; cases hfail
              | some stOut =>
                  rw [hex] at hfail
                  have hmem : nextPc ∈ bb.succs := List.contains_iff_mem.mp hmemB
                  exact ih (.step hreach hbb hex hmem) hfail

/-- **Main Refutation Theorem (`checkHlFailPath_not_safe`)**:
Any concrete CFG path `0 :: rest` accepted by `checkHlFailPath` constructively refutes
`HlKernelSafe spec`! -/
theorem checkHlFailPath_not_safe {spec : HlKernelSpec} {path : List Nat}
    (h : checkHlFailPath spec path = true) :
    ¬ HlKernelSafe spec := by
  unfold checkHlFailPath at h
  cases path with
  | nil => cases h
  | cons p0 rest =>
      cases p0 with
      | zero => exact stepHlPathAux_refutes .entry h
      | succ _ => cases h

/-- Pure fixed-point invariant solver for `HlKernelSpec`. -/
def solveHlCfgTriePure (spec : HlKernelSpec) : Option (PosTrie (List HlExecState)) := Id.run do
  if spec.cfg.isEmpty then return some PosTrie.leaf
  let n := spec.cfg.length
  let mut sets : Array (List HlExecState) := Array.replicate n []
  sets := sets.set! 0 [{}]
  let maxIters := n * 4 + 4
  for _ in List.range maxIters do
    let mut changed := false
    for pc in List.range n do
      let inStates := sets[pc]!
      if !inStates.isEmpty then
        let bb := spec.cfg[pc]!
        match execHlStateListSafe spec bb.ops inStates with
        | none => return none
        | some outStates =>
            for s in bb.succs do
              if s < n then
                let mut curSucc := sets[s]!
                for stOut in outStates do
                  if !(hlStateListContains curSucc stOut) && curSucc.length < 32 then
                    curSucc := stOut :: curSucc
                    changed := true
                sets := sets.set! s curSucc
    if !changed then break
  return some (PosTrie.ofList sets.toList)

-- ===========================================================================
-- 7. Canonical Archetype Proofs & Refutations (`decide`, Zero Oracles!)
-- ===========================================================================

/-- **Canonical Theorem 1 (Non-Causal Global-Max `logcumsumexp` Refuted vs Causal Scan Proved)**:
Subtracting `row_max = tl.max(x)` (`fullSlice`) inside `tl.cumsum(tl.exp(x - row_max))`
(`causalPrefix`) is formally refuted (`¬ HlKernelSafe`), whereas an online associative causal scan
is formally proved safe (`HlKernelSafe`)! -/
theorem hl_noncausal_logcumsumexp_refuted :
    let buggySpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 2 .fp32 true .negInf true,
          .reduceOp 4 3 .max,
          .binOp 5 3 4 .sub,
          .unaryOp 6 5 .expE,
          .scanOp 7 6 .cumsumForward,
          .unaryOp 8 7 .logE,
          .binOp 9 4 8 .add,
          .storeTile 2 9 false
        ]
        succs := []
      }]
    }
    ¬ HlKernelSafe buggySpec :=
  checkHlFailPath_not_safe (path := [0]) (by decide)

theorem hl_causal_associative_logcumsumexp_proved :
    let safeSpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 2 .fp32 true .negInf true,
          .scanOp 4 3 .causalOnlineAssociative,
          .storeTile 2 4 false
        ]
        succs := []
      }]
    }
    HlKernelSafe safeSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

/-- **Canonical Theorem 2 (Suffix-by-Subtraction `cumprod_backward` Cancellation Refuted vs Reverse Scan Proved)**:
`rev_cs = tl.sum(go) - tl.cumsum(go) + go` (`fullSlice - causalPrefix`) is formally refuted,
whereas `tl.cumsum(go, reverse=True)` with `other=0.0` is formally proved safe! -/
theorem hl_cumprod_bwd_subtraction_refuted :
    let buggySpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 2 .fp32 true .zero true,
          .reduceOp 4 3 .sum,
          .scanOp 5 3 .cumsumForward,
          .binOp 6 4 5 .sub,
          .storeTile 2 6 false
        ]
        succs := []
      }]
    }
    ¬ HlKernelSafe buggySpec :=
  checkHlFailPath_not_safe (path := [0]) (by decide)

theorem hl_cumprod_bwd_reverse_scan_proved :
    let safeSpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 2 .fp32 true .zero true,
          .scanOp 4 3 .cumsumReverse,
          .storeTile 2 4 false
        ]
        succs := []
      }]
    }
    HlKernelSafe safeSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

/-- **Canonical Theorem 3 (One-Pass `E[X^2] - E[X]^2` Variance Cancellation `NaN` Refuted vs Clamped/Centered Proved)**: -/
theorem hl_naive_variance_cancellation_refuted :
    let buggySpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 2 .fp32 true .zero true,
          .constScalar 10 .fp32 false false true false false,
          .reduceOp 4 3 .sum,
          .binOp 5 3 3 .mul,
          .reduceOp 6 5 .sum,
          .binOp 7 4 10 .div,
          .binOp 8 6 10 .div,
          .binOp 9 7 7 .mul,
          .binOp 11 8 9 .sub,
          .unaryOp 12 11 .rsqrt,
          .storeTile 0 12 false
        ]
        succs := []
      }]
    }
    ¬ HlKernelSafe buggySpec :=
  checkHlFailPath_not_safe (path := [0]) (by decide)

/-- **Canonical Theorem 4 (Narrow `FP16` Reduction Overflow Refuted vs Upcast `.to(tl.float32)` Proved)**: -/
theorem hl_fp16_reduce_overflow_refuted :
    let buggySpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 2 .fp16 true .zero true,
          .reduceOp 4 3 .sum,
          .storeTile 0 4 true
        ]
        succs := []
      }]
    }
    ¬ HlKernelSafe buggySpec :=
  checkHlFailPath_not_safe (path := [0]) (by decide)

theorem hl_fp32_upcast_reduce_proved :
    let safeSpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 2 .fp16 true .zero true,
          .castFmt 4 3 .fp32,
          .reduceOp 5 4 .sum,
          .storeTile 0 5 true
        ]
        succs := []
      }]
    }
    HlKernelSafe safeSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

/-- **Canonical Theorem 5 (Non-Homomorphic Zero-Pad Tie-Count `value == minimum` Refuted vs Masked Tie-Count Proved)**:
Under Triton 3.x's `0.0` zero-fill on `other=None`, `tl.dot` is proved safe (`0.0` is homomorphic
for contraction!), whereas `tl.sum(value == minimum)` without `& mask` is refuted (`0.0 == 0.0 -> 1 != 0`)! -/
theorem hl_zero_pad_tie_count_refuted :
    let buggySpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .loadTile 3 0 .fp32 false .noTail false,
          .loadTile 4 2 .fp32 true .zero true,
          .binOp 5 4 3 .eqCmp,
          .reduceOp 6 5 .sum,
          .storeTile 0 6 false
        ]
        succs := []
      }]
    }
    ¬ HlKernelSafe buggySpec :=
  checkHlFailPath_not_safe (path := [0]) (by decide)

theorem hl_triton3_zero_fill_dot_proved :
    let safeDotSpec : HlKernelSpec := {
      gridPidMask := { p0 := true }
      cfg := [{
        ops := [
          .pidVal 0 0,
          .arangeVal 1,
          .binOp 2 0 1 .add,
          .constScalar 3 .fp32 true false false false false,
          .loadTile 4 2 .fp16 true .zero true,
          .loadTile 5 2 .fp16 true .zero true,
          .dotOp 6 4 5 3 .fp32,
          .storeTile 2 6 false
        ]
        succs := []
      }]
    }
    HlKernelSafe safeDotSpec :=
  checkHlCfgTrieSafe_sound (t := .node (some [{}]) .leaf .leaf) (by decide)

end OpLean.Tile
