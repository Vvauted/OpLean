/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

/-!
# High-Level Tile & Triton DSL Formal Semantics (`OpLean.Tile.TritonSem`)

Vendor-agnostic, zero-Mathlib, constructive (`[propext, Quot.sound]` only) formal verification and
counterexample-refutation engine for high-level tiled GPU languages (Triton `@triton.jit` Python DSL,
Tile-IR, and high-level CUDA tile templates).

Bridges the **semantic gap** that low-level machine-code scoreboards cannot see:
1. **Tail-Tile Masking & Out-of-Bounds (`tl.load` / `tl.store` `mask=` Completeness)**:
   - Verifies 1D (`offs < N`) and 2D (`(offs_m < M) & (offs_n < N)`) mask coverage across arbitrary
     non-divisible runtime shapes `(M, N, K)` and `0`-token (`M = 0` / `N = 0`) edge launches.
2. **Reduction Identity & Padding Default Compatibility (`other=` Algebra)**:
   - Tracks in-bounds value classes (`inVal`) *separately* from masked-out tail-lane padding values
     (`tailPad` from `other=None`, `other=0.0`, `other=-inf`, `other=+inf`, `other=1.0`).
   - Proves & refutes silent tail-lane corruption in `tl.max` (requires `other = -∞`; `other = 0.0`
     corrupts negative inputs!), `tl.min` (requires `other = +∞`), `tl.sum` / `tl.dot` (requires
     `other = 0.0`; `other = None` injects uninitialized garbage and `other = -∞` triggers
     `0 * (-∞) = NaN`!), and `tl.prod` (requires `other = 1.0`).
3. **IEEE-754 Special-Value & All-Masked Online Softmax / Dynamic Quantization `NaN` Immunity**:
   - Models `{zero, pos, neg, posInf, negInf, nan, uninit}`, catching `(-∞) - (-∞) = NaN` on
     all-masked attention rows (`kv_len = 0` / causal / sliding-window), `0.0 * (±∞) = NaN` when
     masking via multiplication instead of `tl.where`, and `0.0 / 0.0 = NaN` in unguarded `amax = 0`
     per-token/per-group FP8/INT8 quantization or `ignore_index` loss normalization.
4. **32-bit vs 64-bit Pointer Offset Overflow (`tl.program_id` `int32` > $2^{31}-1$)**:
   - Verifies that pointer offset expressions `pid * stride + offs` cast to `int64` whenever tensor
     element counts can reach the `≥ 2^31` large-tensor regime.
-/

@[expose] public section

namespace OpLean.Tile

private theorem tile_and_split {p q : Bool} (h : (p && q) = true) : p = true ∧ q = true :=
  Bool.and_eq_true_iff.mp h

private theorem tile_and_join {p q : Bool} (hp : p = true) (hq : q = true) : (p && q) = true :=
  Bool.and_eq_true_iff.mpr ⟨hp, hq⟩

-- ===========================================================================
-- 1. Symbolic Runtime Tile Launch Environment & Address Width
-- ===========================================================================

/-- Abstract IEEE-754 + uninitialized-register value class for high-level tile lanes. -/
inductive TileScalarClass where
  | zero
  | posFinite
  | negFinite
  | posInf
  | negInf
  | nan
  | uninit
  deriving Repr, DecidableEq, Inhabited

def TileScalarClass.isCleanFiniteOrZero : TileScalarClass → Bool
  | .zero | .posFinite | .negFinite => true
  | _ => false

def TileScalarClass.isBadCorrupted : TileScalarClass → Bool
  | .nan | .uninit => true
  | _ => false

/-- Two-region tile register value:
* `hasActiveLanes`: whether at least one lane in the tile is in-bounds (`false` on empty/`0`-len or all-masked tiles!).
* `activeVal`: abstract value class of in-bounds lanes.
* `hasTailLanes`: whether at least one lane in the `BLOCK_SIZE` tile is out-of-bounds (`dim % BLOCK != 0`).
* `tailVal`: value occupying out-of-bounds masked lanes (set by `tl.load(..., other=...)` or `tl.where`). -/
structure TileRegVal where
  hasActiveLanes : Bool := true
  activeVal : TileScalarClass := .posFinite
  hasTailLanes : Bool := false
  tailVal : TileScalarClass := .zero
  deriving Repr, DecidableEq, Inhabited

/-- Padding `other=` specification on `tl.load`. -/
inductive TilePadSpec where
  | omittedUninit
  | zero
  | one
  | negInf
  | posInf
  deriving Repr, DecidableEq, Inhabited

def TilePadSpec.toScalarClass : TilePadSpec → TileScalarClass
  | .omittedUninit => .uninit
  | .zero => .zero
  | .one => .posFinite
  | .negInf => .negInf
  | .posInf => .posInf

/-- Pointer offset integer bit-width (`int32` default in Triton vs explicit `.to(tl.int64)`). -/
inductive PtrIdxWidth where
  | i32
  | i64
  deriving Repr, DecidableEq, Inhabited

/-- Dimension mask discipline attached to `tl.load` or `tl.store`. -/
inductive TileMaskSpec where
  | unmasked
  | masked1D (dimId : Nat)
  | masked2DFull (rowDimId colDimId : Nat)
  | masked2DRowOnly (rowDimId colDimId : Nat)
  | masked2DColOnly (rowDimId colDimId : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- Concrete/symbolic runtime launch point in the verification envelope:
* `dimHasZeroMask`: bit `d` is set iff runtime dimension `d` has length `0` (`N = 0` / `0` non-ignored tokens).
* `dimHasTailMask`: bit `d` is set iff `dim[d] % BLOCK != 0` (partial tail tile exists!).
* `largeTensorOver2B`: whether `pid * stride` can reach `≥ 2^31` (`int32` sign-overflow regime).
* `inputClass`: value regime of loaded tensor elements (`.negFinite` all-negative logits, `.zero` all-zero row, `.posFinite`, etc.). -/
structure TileLaunchPoint where
  dimZeroMask : Nat := 0
  dimTailMask : Nat := 0
  largeTensorOver2B : Bool := false
  inputClass : TileScalarClass := .posFinite
  deriving Repr, DecidableEq, Inhabited

def TileLaunchPoint.dimIsZero (pt : TileLaunchPoint) (d : Nat) : Bool :=
  pt.dimZeroMask.testBit d

def TileLaunchPoint.dimHasTail (pt : TileLaunchPoint) (d : Nat) : Bool :=
  pt.dimTailMask.testBit d

-- ===========================================================================
-- 2. Exact IEEE-754 Special-Value & Reduction Semantics Over `TileScalarClass`
-- ===========================================================================

def scalarMax (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .nan
  | .posInf, _ | _, .posInf => .posInf
  | .posFinite, _ | _, .posFinite => .posFinite
  | .zero, _ | _, .zero => .zero
  | .negFinite, _ | _, .negFinite => .negFinite
  | .negInf, .negInf => .negInf

def scalarMin (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .nan
  | .negInf, _ | _, .negInf => .negInf
  | .negFinite, _ | _, .negFinite => .negFinite
  | .zero, _ | _, .zero => .zero
  | .posFinite, _ | _, .posFinite => .posFinite
  | .posInf, .posInf => .posInf

def scalarAdd (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .nan
  | .posInf, .negInf | .negInf, .posInf => .nan
  | .posInf, _ | _, .posInf => .posInf
  | .negInf, _ | _, .negInf => .negInf
  | .zero, x | x, .zero => x
  | .posFinite, .posFinite => .posFinite
  | .negFinite, .negFinite => .negFinite
  | .posFinite, .negFinite | .negFinite, .posFinite => .zero

def scalarSub (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .nan
  | .posInf, .posInf | .negInf, .negInf => .nan
  | .posInf, _ | _, .negInf => .posInf
  | .negInf, _ | _, .posInf => .negInf
  | .zero, .zero => .zero
  | .posFinite, .zero | .zero, .negFinite | .posFinite, .negFinite => .posFinite
  | .negFinite, .zero | .zero, .posFinite | .negFinite, .posFinite => .negFinite
  | .posFinite, .posFinite | .negFinite, .negFinite => .zero

def scalarMul (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .nan
  | .zero, .posInf | .posInf, .zero | .zero, .negInf | .negInf, .zero => .nan
  | .zero, _ | _, .zero => .zero
  | .posInf, .posFinite | .posFinite, .posInf | .posInf, .posInf => .posInf
  | .negInf, .negFinite | .negFinite, .negInf | .negInf, .negInf => .posInf
  | .posInf, .negFinite | .negFinite, .posInf | .posFinite, .negInf | .negInf, .posFinite
  | .posInf, .negInf | .negInf, .posInf => .negInf
  | .posFinite, .posFinite | .negFinite, .negFinite => .posFinite
  | .posFinite, .negFinite | .negFinite, .posFinite => .negFinite

def scalarDiv (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .nan
  | .zero, .zero => .nan
  | .posInf, .posInf | .posInf, .negInf | .negInf, .posInf | .negInf, .negInf => .nan
  | .posFinite, .zero | .posInf, .zero | .posInf, .posFinite | .negInf, .negFinite => .posInf
  | .negFinite, .zero | .negInf, .zero | .posInf, .negFinite | .negInf, .posFinite => .negInf
  | .zero, _ => .zero
  | _, .posInf | _, .negInf => .zero
  | .posFinite, .posFinite | .negFinite, .negFinite => .posFinite
  | .posFinite, .negFinite | .negFinite, .posFinite => .negFinite

def scalarExp (a : TileScalarClass) : TileScalarClass :=
  match a with
  | .uninit => .uninit
  | .nan => .nan
  | .negInf => .zero
  | .posInf => .posInf
  | .zero | .posFinite | .negFinite => .posFinite

def scalarAbs (a : TileScalarClass) : TileScalarClass :=
  match a with
  | .negFinite => .posFinite
  | .negInf => .posInf
  | other => other

-- ===========================================================================
-- 3. High-Level Tile / Triton IR Instructions & Operational Checker
-- ===========================================================================

inductive ReduceKind where
  | max
  | min
  | sum
  | prod
  deriving Repr, DecidableEq, Inhabited

/-- High-level Tile / Triton DSL operations over virtual tile registers `dst, src : Nat`. -/
inductive TileOp where
  /-- Early return when `dim[dimId] == 0` (`if N == 0: return`). -/
  | guardReturnIfZeroDim (dimId : Nat)
  /-- `dst := tl.load(ptr + offs, mask=maskSpec, other=padSpec)` using `ptrWidth` offset arithmetic. -/
  | tlLoad (dst : Nat) (maskSpec : TileMaskSpec) (padSpec : TilePadSpec) (ptrWidth : PtrIdxWidth := .i64)
  /-- `tl.store(ptr + offs, val=src, mask=maskSpec)` using `ptrWidth` offset arithmetic. -/
  | tlStore (src : Nat) (maskSpec : TileMaskSpec) (ptrWidth : PtrIdxWidth := .i64)
  /-- `dst := tl.where(mask_valid, src, padSpec)` — safely replaces tail lanes without `0 * (-∞)`! -/
  | tlWhereMask (dst src : Nat) (padSpec : TilePadSpec)
  /-- `dst := src * (mask ? 1.0 : 0.0)` — multiplicative masking (`0.0 * (±∞) = NaN` hazard!). -/
  | tlMulMaskZero (dst src : Nat)
  /-- `dst := tl.max / tl.min / tl.sum / tl.prod(src)`. -/
  | tlReduce (dst src : Nat) (kind : ReduceKind)
  /-- `dst := tl.dot(lhs, rhs)` (requires `tailVal == .zero` on any partial tail dimension!). -/
  | tlDot (dst lhs rhs : Nat)
  /-- `dst := tl.abs(src)`. -/
  | tlAbs (dst src : Nat)
  /-- Online-softmax / row-softmax step on scores `src` (`guardAllNegInf = true` guards `m == -∞`). -/
  | tlSoftmax (dst src : Nat) (guardAllNegInf : Bool)
  /-- Dynamic quantization `dst := src * (qmax / amaxReg)` (`clampAmaxEps = true` clamps `amax > 0`). -/
  | tlDynamicQuant (dst src amaxReg : Nat) (clampAmaxEps : Bool)
  /-- Mean / loss normalization dividing `src` by runtime count `dim[countDimId]` (`guardZeroCount`). -/
  | tlDivByCount (dst src countDimId : Nat) (guardZeroCount : Bool)
  deriving Repr, DecidableEq, Inhabited

structure TileKernel where
  numDims : Nat := 1
  supportsEmptyDim : Bool := true
  supportsTailTiles : Bool := true
  supportsLargeTensors : Bool := false
  supportsNegativeInputs : Bool := true
  supportsZeroInputs : Bool := true
  body : List TileOp
  deriving Repr, DecidableEq, Inhabited

structure TileExecState where
  returnedEarly : Bool := false
  regs : List (Nat × TileRegVal) := []
  deriving Repr, DecidableEq, Inhabited

def getTileReg (st : TileExecState) (r : Nat) : TileRegVal :=
  match st.regs.find? (fun p => p.1 == r) with
  | some (_, v) => v
  | none => { hasActiveLanes := false, activeVal := .uninit, hasTailLanes := true, tailVal := .uninit }

def setTileReg (st : TileExecState) (r : Nat) (v : TileRegVal) : TileExecState :=
  { st with regs := (r, v) :: st.regs.filter (fun p => p.1 != r) }

/-- Evaluates whether `maskSpec` covers all out-of-bounds lanes at launch point `pt`, returning
`(maskCoversAllOob, hasActiveLanes, hasTailLanes)`. -/
def evalMaskCoverage (pt : TileLaunchPoint) (m : TileMaskSpec) : Bool × Bool × Bool :=
  match m with
  | .unmasked =>
      let anyZero := pt.dimZeroMask != 0
      let anyTail := pt.dimTailMask != 0
      (!anyZero && !anyTail, !anyZero, anyTail || anyZero)
  | .masked1D d =>
      let z := pt.dimIsZero d
      let tl := pt.dimHasTail d || z
      (true, !z, tl)
  | .masked2DFull r c =>
      let z := pt.dimIsZero r || pt.dimIsZero c
      let tl := pt.dimHasTail r || pt.dimHasTail c || z
      (true, !z, tl)
  | .masked2DRowOnly r c =>
      let z := pt.dimIsZero r || pt.dimIsZero c
      let colOobUncovered := !pt.dimIsZero r && (pt.dimIsZero c || pt.dimHasTail c)
      (!colOobUncovered, !z, pt.dimHasTail r || pt.dimHasTail c || z)
  | .masked2DColOnly r c =>
      let z := pt.dimIsZero r || pt.dimIsZero c
      let rowOobUncovered := !pt.dimIsZero c && (pt.dimIsZero r || pt.dimHasTail r)
      (!rowOobUncovered, !z, pt.dimHasTail r || pt.dimHasTail c || z)

/-- Reduction safety & exactness: if `v` has tail lanes (`hasTailLanes = true`) AND active lanes
(`hasActiveLanes = true`), merging `tailVal` into the reduction must NOT alter the true active
reduction result or inject `.uninit` / `.nan`! -/
def evalReduction (v : TileRegVal) (kind : ReduceKind) : Bool × TileRegVal :=
  let comb :=
    match kind with
    | .max => scalarMax
    | .min => scalarMin
    | .sum => scalarAdd
    | .prod => scalarMul
  if !v.hasActiveLanes then
    -- Empty / all-masked reduction returns neutral or tail value
    let r := if v.hasTailLanes then v.tailVal else .zero
    (r != .uninit && r != .nan, { hasActiveLanes := true, activeVal := r, hasTailLanes := false, tailVal := .zero })
  else if !v.hasTailLanes then
    (!v.activeVal.isBadCorrupted, { hasActiveLanes := true, activeVal := v.activeVal, hasTailLanes := false, tailVal := .zero })
  else
    let withTail := comb v.activeVal v.tailVal
    -- Tail padding is exact iff combining `activeVal` with `tailVal` neither introduces NaN/uninit
    -- nor corrupts `activeVal` (e.g., `scalarMax .negFinite .zero = .zero != .negFinite`!)
    let exactId :=
      match kind with
      | .max => withTail == v.activeVal
      | .min => withTail == v.activeVal
      | .sum => v.tailVal == .zero && !withTail.isBadCorrupted
      | .prod => v.tailVal == .posFinite && !withTail.isBadCorrupted
    (exactId && !withTail.isBadCorrupted,
     { hasActiveLanes := true, activeVal := withTail, hasTailLanes := false, tailVal := .zero })

/-- Single-instruction safety predicate at launch point `pt`. -/
def stepTileOpSafe (pt : TileLaunchPoint) (st : TileExecState) (op : TileOp) : Bool :=
  if st.returnedEarly then true
  else match op with
  | .guardReturnIfZeroDim _ => true
  | .tlLoad _ maskSpec _ ptrWidth =>
      let ptrOk := !(pt.largeTensorOver2B && ptrWidth == .i32)
      let (covOk, _, _) := evalMaskCoverage pt maskSpec
      ptrOk && covOk
  | .tlStore src maskSpec ptrWidth =>
      let ptrOk := !(pt.largeTensorOver2B && ptrWidth == .i32)
      let (covOk, hasAct, _) := evalMaskCoverage pt maskSpec
      let v := getTileReg st src
      let valOk := !hasAct || !v.activeVal.isBadCorrupted
      ptrOk && covOk && valOk
  | .tlWhereMask _ src _ =>
      let v := getTileReg st src
      !v.hasActiveLanes || !v.activeVal.isBadCorrupted
  | .tlMulMaskZero _ src =>
      let v := getTileReg st src
      let actProd := if v.hasActiveLanes then scalarMul v.activeVal .posFinite else .zero
      let tailProd := if v.hasTailLanes then scalarMul v.tailVal .zero else .zero
      !actProd.isBadCorrupted && !tailProd.isBadCorrupted
  | .tlReduce _ src kind =>
      (evalReduction (getTileReg st src) kind).1
  | .tlDot _ lhs rhs =>
      let a := getTileReg st lhs
      let b := getTileReg st rhs
      let aTailOk := !a.hasTailLanes || a.tailVal == .zero
      let bTailOk := !b.hasTailLanes || b.tailVal == .zero
      let actOk := (!a.hasActiveLanes || !a.activeVal.isBadCorrupted) &&
                   (!b.hasActiveLanes || !b.activeVal.isBadCorrupted)
      aTailOk && bTailOk && actOk
  | .tlAbs _ src =>
      let v := getTileReg st src
      !v.hasActiveLanes || !v.activeVal.isBadCorrupted
  | .tlSoftmax _ src guardNegInf =>
      let v := getTileReg st src
      let mVal :=
        if v.hasActiveLanes then
          if v.hasTailLanes then scalarMax v.activeVal v.tailVal else v.activeVal
        else v.tailVal
      if mVal == .negInf then
        guardNegInf
      else
        let tailNeutral := !v.hasActiveLanes || !v.hasTailLanes || (mVal == v.activeVal && v.tailVal == .negInf)
        !mVal.isBadCorrupted && tailNeutral
  | .tlDynamicQuant _ src amaxReg clampEps =>
      let v := getTileReg st src
      let am := getTileReg st amaxReg
      let effAmax := if clampEps && am.activeVal == .zero then .posFinite else am.activeVal
      let invScale := scalarDiv .posFinite effAmax
      let qAct := if v.hasActiveLanes then scalarMul v.activeVal invScale else .zero
      !qAct.isBadCorrupted
  | .tlDivByCount _ src countDim guardZero =>
      let v := getTileReg st src
      if pt.dimIsZero countDim then
        guardZero
      else
        !v.hasActiveLanes || !v.activeVal.isBadCorrupted

/-- Operational state transition for `TileOp`. -/
def stepTileOpNext (pt : TileLaunchPoint) (st : TileExecState) (op : TileOp) : TileExecState :=
  if st.returnedEarly then st
  else match op with
  | .guardReturnIfZeroDim d =>
      if pt.dimIsZero d then { st with returnedEarly := true } else st
  | .tlLoad dst maskSpec padSpec _ =>
      let (_, hasAct, hasTail) := evalMaskCoverage pt maskSpec
      setTileReg st dst {
        hasActiveLanes := hasAct
        activeVal := if hasAct then pt.inputClass else padSpec.toScalarClass
        hasTailLanes := hasTail
        tailVal := padSpec.toScalarClass
      }
  | .tlStore _ _ _ => st
  | .tlWhereMask dst src padSpec =>
      let v := getTileReg st src
      setTileReg st dst { v with tailVal := padSpec.toScalarClass }
  | .tlMulMaskZero dst src =>
      let v := getTileReg st src
      setTileReg st dst {
        v with
        activeVal := if v.hasActiveLanes then scalarMul v.activeVal .posFinite else .zero
        tailVal := if v.hasTailLanes then scalarMul v.tailVal .zero else .zero
      }
  | .tlReduce dst src kind =>
      setTileReg st dst (evalReduction (getTileReg st src) kind).2
  | .tlDot dst lhs rhs =>
      let a := getTileReg st lhs
      let b := getTileReg st rhs
      let prod := if a.hasActiveLanes && b.hasActiveLanes then scalarMul a.activeVal b.activeVal else .zero
      setTileReg st dst { hasActiveLanes := true, activeVal := prod, hasTailLanes := false, tailVal := .zero }
  | .tlAbs dst src =>
      let v := getTileReg st src
      setTileReg st dst { v with activeVal := scalarAbs v.activeVal, tailVal := scalarAbs v.tailVal }
  | .tlSoftmax dst src guardNegInf =>
      let v := getTileReg st src
      let mVal :=
        if v.hasActiveLanes then
          if v.hasTailLanes then scalarMax v.activeVal v.tailVal else v.activeVal
        else v.tailVal
      let outVal :=
        if mVal == .negInf then
          if guardNegInf then .zero else .nan
        else
          scalarExp (scalarSub (if v.hasActiveLanes then v.activeVal else mVal) mVal)
      setTileReg st dst { hasActiveLanes := v.hasActiveLanes, activeVal := outVal, hasTailLanes := v.hasTailLanes, tailVal := .zero }
  | .tlDynamicQuant dst src amaxReg clampEps =>
      let v := getTileReg st src
      let am := getTileReg st amaxReg
      let effAmax := if clampEps && am.activeVal == .zero then .posFinite else am.activeVal
      let invScale := scalarDiv .posFinite effAmax
      let qAct := if v.hasActiveLanes then scalarMul v.activeVal invScale else .zero
      setTileReg st dst { v with activeVal := qAct, tailVal := .zero }
  | .tlDivByCount dst src countDim guardZero =>
      let v := getTileReg st src
      let outVal :=
        if pt.dimIsZero countDim then
          if guardZero then .zero else .nan
        else
          scalarDiv v.activeVal .posFinite
      setTileReg st dst { v with activeVal := outVal }

def TileBodySafeAt (pt : TileLaunchPoint) : TileExecState → List TileOp → Prop
  | _, [] => True
  | st, op :: rest => stepTileOpSafe pt st op = true ∧ TileBodySafeAt pt (stepTileOpNext pt st op) rest

def checkTileBodyAt (pt : TileLaunchPoint) : TileExecState → List TileOp → Bool
  | _, [] => true
  | st, op :: rest => stepTileOpSafe pt st op && checkTileBodyAt pt (stepTileOpNext pt st op) rest

theorem checkTileBodyAt_sound {pt : TileLaunchPoint} {st : TileExecState} {ops : List TileOp}
    (h : checkTileBodyAt pt st ops = true) : TileBodySafeAt pt st ops := by
  induction ops generalizing st with
  | nil => trivial
  | cons op rest ih =>
      obtain ⟨h1, h2⟩ := tile_and_split h
      exact ⟨h1, ih h2⟩

theorem checkTileBodyAt_refutes {pt : TileLaunchPoint} {st : TileExecState} {ops : List TileOp}
    (h : checkTileBodyAt pt st ops = false) : ¬ TileBodySafeAt pt st ops := by
  induction ops generalizing st with
  | nil => cases h
  | cons op rest ih =>
      intro ⟨h1, h2⟩
      unfold checkTileBodyAt at h
      rw [h1, Bool.true_and] at h
      exact ih h h2

/-- Whether launch point `pt` lies inside the declared operating domain of `k`. -/
def TileKernel.admitsPoint (k : TileKernel) (pt : TileLaunchPoint) : Bool :=
  let zeroAllowed := k.supportsEmptyDim || (pt.dimZeroMask == 0)
  let tailAllowed := k.supportsTailTiles || (pt.dimTailMask == 0)
  let largeAllowed := k.supportsLargeTensors || !pt.largeTensorOver2B
  let inputAllowed :=
    match pt.inputClass with
    | .posFinite => true
    | .negFinite => k.supportsNegativeInputs
    | .zero => k.supportsZeroInputs
    | _ => false
  let maskBounded := (pt.dimZeroMask < (1 <<< k.numDims)) && (pt.dimTailMask < (1 <<< k.numDims))
  zeroAllowed && tailAllowed && largeAllowed && inputAllowed && maskBounded

/-- Universal specification: a `TileKernel` is safe iff `TileBodySafeAt pt {} k.body` holds for
EVERY admissible runtime launch point `pt`. -/
def TileKernelSafe (k : TileKernel) : Prop :=
  ∀ pt : TileLaunchPoint, k.admitsPoint pt = true → TileBodySafeAt pt {} k.body

/-- Generates the finite exhaustive verification grid for `k.numDims` (`≤ 4`). -/
def enumerateLaunchGrid (k : TileKernel) : List TileLaunchPoint := Id.run do
  let bound := 1 <<< (min 4 k.numDims)
  let inputs : List TileScalarClass :=
    [.posFinite] ++
    (if k.supportsNegativeInputs then [.negFinite] else []) ++
    (if k.supportsZeroInputs then [.zero] else [])
  let largeOpts : List Bool := if k.supportsLargeTensors then [false, true] else [false]
  let mut out : List TileLaunchPoint := []
  for zm in List.range bound do
    if !k.supportsEmptyDim && zm != 0 then continue
    for tm in List.range bound do
      if !k.supportsTailTiles && tm != 0 then continue
      for lg in largeOpts do
        for ic in inputs do
          let pt : TileLaunchPoint := { dimZeroMask := zm, dimTailMask := tm, largeTensorOver2B := lg, inputClass := ic }
          if k.admitsPoint pt then
            out := pt :: out
  return out

/-- Constructive counterexample refutation theorem: ANY admissible `TileLaunchPoint` failing
`checkTileBodyAt` constructively refutes `TileKernelSafe k`! -/
theorem checkTileBugWitness_refutes {k : TileKernel} {pt : TileLaunchPoint}
    (hadm : k.admitsPoint pt = true)
    (hfail : checkTileBodyAt pt {} k.body = false) :
    ¬ TileKernelSafe k := by
  intro hsafe
  exact checkTileBodyAt_refutes hfail (hsafe pt hadm)

/-- Exhaustive finite-grid soundness for `numDims ≤ 4`: checks every `(dimZeroMask, dimTailMask,
largeTensorOver2B, inputClass)` tuple in `enumerateLaunchGrid`. -/
def checkTileGridSafe (k : TileKernel) : Bool :=
  (enumerateLaunchGrid k).all (fun pt => checkTileBodyAt pt {} k.body)

theorem checkTileGridSafe_mem_sound {k : TileKernel} {pt : TileLaunchPoint}
    (hok : checkTileGridSafe k = true)
    (hmem : pt ∈ enumerateLaunchGrid k) :
    TileBodySafeAt pt {} k.body :=
  checkTileBodyAt_sound (List.all_eq_true.mp hok pt hmem)

-- ===========================================================================
-- 4. Certified Refutations of Classic Real-World Triton Operator Bugs
-- ===========================================================================

/-- **Bug Archetype 1 (`other=0.0` before `tl.max`)**:
Loading negative logits with `tl.load(ptr + offs, mask=offs < V, other=0.0)` and reducing via
`tl.max` silently returns `0.0` instead of the negative maximum whenever `V % BLOCK != 0`! -/
theorem triton_bug_max_with_zero_other_refuted :
    let buggyMaxKernel : TileKernel := {
      numDims := 1
      body := [
        .guardReturnIfZeroDim 0,
        .tlLoad 0 (.masked1D 0) .zero .i64,
        .tlReduce 1 0 .max,
        .tlStore 1 .unmasked .i64
      ]
    }
    ¬ TileKernelSafe buggyMaxKernel :=
  checkTileBugWitness_refutes (pt := { dimZeroMask := 0, dimTailMask := 1, inputClass := .negFinite })
    (by decide) (by decide)

/-- **Bug Archetype 2 (`int32` `pid * stride` > 2GB Pointer Overflow)**:
Indexing `ptr + pid * stride + offs` in `int32` (`PtrIdxWidth.i32`) on large `BT * V ≥ 2^31` tensors
overflows 32-bit signed offsets! -/
theorem triton_bug_i32_large_stride_overflow_refuted :
    let buggyI32Kernel : TileKernel := {
      numDims := 1
      supportsLargeTensors := true
      body := [
        .guardReturnIfZeroDim 0,
        .tlLoad 0 (.masked1D 0) .zero .i32,
        .tlStore 0 (.masked1D 0) .i32
      ]
    }
    ¬ TileKernelSafe buggyI32Kernel :=
  checkTileBugWitness_refutes (pt := { dimZeroMask := 0, dimTailMask := 0, largeTensorOver2B := true, inputClass := .posFinite })
    (by decide) (by decide)

/-- **Bug Archetype 3 (All-Masked / `0`-Token Softmax or Loss `NaN`)**:
Computing softmax or dividing by `n_non_ignore` when `dim[0] == 0` without a zero-count guard
produces `(-∞) - (-∞) = NaN` / `0 / 0 = NaN`! -/
theorem triton_bug_all_masked_softmax_nan_refuted :
    let buggySoftmaxKernel : TileKernel := {
      numDims := 1
      supportsEmptyDim := true
      body := [
        .tlLoad 0 (.masked1D 0) .negInf .i64,
        .tlSoftmax 1 0 false,
        .tlStore 1 (.masked1D 0) .i64
      ]
    }
    ¬ TileKernelSafe buggySoftmaxKernel :=
  checkTileBugWitness_refutes (pt := { dimZeroMask := 1, dimTailMask := 0, inputClass := .posFinite })
    (by decide) (by decide)

/-- **Bug Archetype 4 (`0.0 * (-∞) = NaN` Multiplicative Masking)**:
Masking a `negInf`-padded register via `x * mask` instead of `tl.where(mask, x, 0.0)` produces IEEE-754 `NaN`! -/
theorem triton_bug_mul_mask_neginf_nan_refuted :
    let buggyMulMaskKernel : TileKernel := {
      numDims := 1
      body := [
        .guardReturnIfZeroDim 0,
        .tlLoad 0 (.masked1D 0) .negInf .i64,
        .tlMulMaskZero 1 0,
        .tlStore 1 (.masked1D 0) .i64
      ]
    }
    ¬ TileKernelSafe buggyMulMaskKernel :=
  checkTileBugWitness_refutes (pt := { dimZeroMask := 0, dimTailMask := 1, inputClass := .posFinite })
    (by decide) (by decide)

/-- **Bug Archetype 5 (Dynamic FP8/INT8 Quantization `amax == 0` Zero-Row `NaN`)**:
Quantizing an all-zero token row via `x * (448.0 / tl.max(tl.abs(x)))` without clamping `amax > 0`
computes `0.0 * (+∞) = NaN`! -/
theorem triton_bug_zero_row_dynamic_quant_nan_refuted :
    let buggyQuantKernel : TileKernel := {
      numDims := 1
      supportsZeroInputs := true
      body := [
        .guardReturnIfZeroDim 0,
        .tlLoad 0 (.masked1D 0) .zero .i64,
        .tlAbs 1 0,
        .tlReduce 2 1 .max,
        .tlDynamicQuant 3 0 2 false,
        .tlStore 3 (.masked1D 0) .i64
      ]
    }
    ¬ TileKernelSafe buggyQuantKernel :=
  checkTileBugWitness_refutes (pt := { dimZeroMask := 0, dimTailMask := 0, inputClass := .zero })
    (by decide) (by decide)

end OpLean.Tile
