/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.FastCfgCert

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

def scalarClassBeq : TileScalarClass → TileScalarClass → Bool
  | .zero, .zero | .posFinite, .posFinite | .negFinite, .negFinite
  | .posInf, .posInf | .negInf, .negInf | .nan, .nan | .uninit, .uninit => true
  | _, _ => false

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

def defaultTileRegVal : TileRegVal :=
  { hasActiveLanes := true, activeVal := .posFinite, hasTailLanes := false, tailVal := .zero }

def isDefaultTileRegVal (v : TileRegVal) : Bool :=
  v.hasActiveLanes && !v.hasTailLanes &&
  (match v.activeVal with | .posFinite => true | _ => false) &&
  (match v.tailVal with | .zero => true | _ => false)

def getTileReg (st : TileExecState) (r : Nat) : TileRegVal :=
  match st.regs.find? (fun p => Nat.beq p.1 r) with
  | some (_, v) => v
  | none => defaultTileRegVal

def eraseRegSorted (r : Nat) : List (Nat × TileRegVal) → List (Nat × TileRegVal)
  | [] => []
  | (k, vk) :: rest =>
      if Nat.beq r k then rest
      else if Nat.blt r k then (k, vk) :: rest
      else (k, vk) :: eraseRegSorted r rest

def insertRegSorted (r : Nat) (v : TileRegVal) : List (Nat × TileRegVal) → List (Nat × TileRegVal)
  | [] => [(r, v)]
  | (k, vk) :: rest =>
      if Nat.beq r k then (r, v) :: rest
      else if Nat.blt r k then (r, v) :: (k, vk) :: rest
      else (k, vk) :: insertRegSorted r v rest

def setTileReg (st : TileExecState) (r : Nat) (v : TileRegVal) : TileExecState :=
  if isDefaultTileRegVal v then
    { st with regs := eraseRegSorted r st.regs }
  else
    { st with regs := insertRegSorted r v st.regs }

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

-- ===========================================================================
-- 5. Cyclic Tile SSA CFG, Symbolic Axis-Mask Algebra & Subset-Mask `PosTrie`
-- ===========================================================================

open OpLean.AMDGPU

def scalarNeg (a : TileScalarClass) : TileScalarClass :=
  match a with
  | .posFinite => .negFinite
  | .negFinite => .posFinite
  | .posInf => .negInf
  | .negInf => .posInf
  | other => other

def scalarLog (a : TileScalarClass) : TileScalarClass :=
  match a with
  | .uninit => .uninit
  | .nan | .negFinite | .negInf => .nan
  | .zero => .negInf
  | .posInf => .posInf
  | .posFinite => .zero

def scalarEq (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .zero
  | x, y => if scalarClassBeq x y then .posFinite else .zero

def scalarNe (a b : TileScalarClass) : TileScalarClass :=
  match a, b with
  | .uninit, _ | _, .uninit => .uninit
  | .nan, _ | _, .nan => .posFinite
  | x, y => if scalarClassBeq x y then .zero else .posFinite

inductive TileUnOp where
  | id
  | abs
  | exp
  | log
  | neg
  deriving Repr, DecidableEq, Inhabited

def evalTileUnOp : TileUnOp → TileScalarClass → TileScalarClass
  | .id => fun x => x
  | .abs => scalarAbs
  | .exp => scalarExp
  | .log => scalarLog
  | .neg => scalarNeg

inductive TileBinOp where
  | add
  | sub
  | mul
  | div
  | max
  | min
  | cmpEq
  | cmpNe
  deriving Repr, DecidableEq, Inhabited

def evalTileBinOp : TileBinOp → TileScalarClass → TileScalarClass → TileScalarClass
  | .add => scalarAdd
  | .sub => scalarSub
  | .mul => scalarMul
  | .div => scalarDiv
  | .max => scalarMax
  | .min => scalarMin
  | .cmpEq => scalarEq
  | .cmpNe => scalarNe

/-- Structural condition predicate derived from `tl.where(cond, t, f)` / `t if cond else f` ASTs. -/
inductive TileSelectCond where
  /-- Tile boundary mask covering `maskedAxes` (`t` in-bounds, `f` on masked-out tail lanes). -/
  | axisMask (maskedAxes : Nat)
  /-- Scalar/lane test `reg == -∞` (e.g. `tl.where(c == -float("inf"), 0.0, c)`). -/
  | eqNegInf (reg : Nat)
  /-- Scalar/lane test `reg != -∞` or `reg > -∞` (e.g. `tl.where(lse > -inf, exp(m - lse), 0.0)`). -/
  | gtNegInf (reg : Nat)
  /-- Scalar/lane test `reg == +∞` (e.g. `float("-inf") if p_lse == float("inf") else p_lse`). -/
  | eqPosInf (reg : Nat)
  /-- Scalar/lane test `reg == 0` or `reg <= 0` (e.g. `tl.where(scale == 0, 0.0, 1.0 / scale)`). -/
  | eqZero (reg : Nat)
  /-- Scalar/lane test `reg != 0` or `reg > 0` (e.g. `tl.where(p_se > 0.0, p_out * p_scale, 0.0)`). -/
  | neZero (reg : Nat)
  /-- Uninterpreted runtime boolean condition: joins both branches conservatively in abstract domain. -/
  | opaqueCond
  deriving Repr, DecidableEq, Inhabited

/-- Primitive SSA instruction over virtual tile registers `0 .. numRegs - 1`, lowered from
Python `@triton.jit` Recursive-Descent ASTs or MLIR `TTIR` modules. -/
inductive TileSsaOp where
  | earlyReturnIfZero (dimMask : Nat)
  | killRegs (lo hi : Nat)
  | constScalar (dst : Nat) (cls : TileScalarClass)
  | move (dst src : Nat)
  | load (dst : Nat) (reqAxes maskedAxes : Nat) (pad : TilePadSpec) (ptrWidth : PtrIdxWidth)
  | store (src : Nat) (reqAxes maskedAxes : Nat) (ptrWidth : PtrIdxWidth)
  | unOp (dst src : Nat) (op : TileUnOp)
  | binOp (dst lhs rhs : Nat) (op : TileBinOp)
  | select (dst : Nat) (cond : TileSelectCond) (tSrc fSrc : Nat)
  | reduce (dst src : Nat) (kind : ReduceKind)
  | dot (dst lhs rhs acc aContractAxes bContractAxes : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- SSA reduction semantics: checks tail-padding neutrality and `.uninit` freedom while propagating
register `.nan` values downstream so masked `0`-lane `tl.store`s do not false-positive and active
`tl.store`s / `tl.dot`s catch `.nan` poisoning accurately. -/
def evalReductionSsa (v : TileRegVal) (kind : ReduceKind) : Bool × TileRegVal :=
  let comb :=
    match kind with
    | .max => scalarMax
    | .min => scalarMin
    | .sum => scalarAdd
    | .prod => scalarMul
  if !v.hasActiveLanes then
    let r := if v.hasTailLanes then v.tailVal else .zero
    (!scalarClassBeq r .uninit, { hasActiveLanes := true, activeVal := r, hasTailLanes := false, tailVal := .zero })
  else if !v.hasTailLanes then
    (!scalarClassBeq v.activeVal .uninit, { hasActiveLanes := true, activeVal := v.activeVal, hasTailLanes := false, tailVal := .zero })
  else if scalarClassBeq v.tailVal .uninit then
    (false, { hasActiveLanes := true, activeVal := .uninit, hasTailLanes := false, tailVal := .zero })
  else if scalarClassBeq v.activeVal .nan then
    (!scalarClassBeq v.tailVal .uninit, { hasActiveLanes := true, activeVal := .nan, hasTailLanes := false, tailVal := .zero })
  else
    let withTail := comb v.activeVal v.tailVal
    let exactId :=
      match kind with
      | .max => scalarClassBeq withTail v.activeVal
      | .min => scalarClassBeq withTail v.activeVal
      | .sum => scalarClassBeq v.tailVal .zero && !withTail.isBadCorrupted
      | .prod => scalarClassBeq v.tailVal .posFinite && !withTail.isBadCorrupted
    (exactId && !withTail.isBadCorrupted,
     { hasActiveLanes := true, activeVal := withTail, hasTailLanes := false, tailVal := .zero })

/-- Symbolic axis-mask coverage algebra at launch point `pt`:
* `reqAxes`: bitmask of symbolic `tl.arange` / `tt.make_range` axes indexing the pointer.
* `maskedAxes`: bitmask of symbolic axes bounded by `< dim_len` in `mask=`.
Returns `(coversAllOob, hasActiveLanes, hasTailLanes)`. -/
def evalAxesCoverage (pt : TileLaunchPoint) (reqAxes maskedAxes : Nat) : Bool × Bool × Bool :=
  let zeroAxes := reqAxes &&& pt.dimZeroMask
  let tailAxes := reqAxes &&& pt.dimTailMask
  if !Nat.beq zeroAxes 0 then
    (!Nat.beq (maskedAxes &&& zeroAxes) 0, false, true)
  else
    let unmaskedTail := tailAxes ^^^ (tailAxes &&& maskedAxes)
    (Nat.beq unmaskedTail 0, true, !Nat.beq tailAxes 0)

def evalSelectCondConcrete (st : TileExecState) (c : TileSelectCond) : Option Bool :=
  match c with
  | .axisMask _ => none
  | .eqNegInf r => some (scalarClassBeq (getTileReg st r).activeVal .negInf)
  | .gtNegInf r =>
      let v := (getTileReg st r).activeVal
      some (!scalarClassBeq v .negInf && !v.isBadCorrupted)
  | .eqPosInf r => some (scalarClassBeq (getTileReg st r).activeVal .posInf)
  | .eqZero r => some (scalarClassBeq (getTileReg st r).activeVal .zero)
  | .neZero r =>
      let v := (getTileReg st r).activeVal
      some (!scalarClassBeq v .zero && !v.isBadCorrupted)
  | .opaqueCond => none

/-- Concrete single-instruction safety predicate for `TileSsaOp`.
Intermediate IEEE-754 `NaN` values in registers do NOT trap immediately (allowing valid idioms like
`tl.where(lse > -inf, tl.exp(m - lse), 0.0)` to discard masked `NaN`s!); faults occur when:
1. `load` or `store` has unmasked out-of-bounds axes or 32-bit `i32` overflow on `≥ 2^31` tensors;
2. `store` writes `.nan` or `.uninit` to active memory lanes;
3. `reduce` merges non-identity or `.uninit` tail padding into active results;
4. `dot` consumes non-zero/uninitialized tail lanes on contraction tiles or `.nan`/`.uninit` inputs. -/
def stepTileSsaSafe (pt : TileLaunchPoint) (st : TileExecState) (op : TileSsaOp) : Bool :=
  if st.returnedEarly then true
  else match op with
  | .earlyReturnIfZero _ | .killRegs _ _ | .constScalar _ _ | .move _ _ | .unOp _ _ _
  | .binOp _ _ _ _ | .select _ _ _ _ => true
  | .load _ reqAxes maskedAxes _ ptrWidth =>
      let isI32 := match ptrWidth with | .i32 => true | .i64 => false
      let ptrOk := !(pt.largeTensorOver2B && isI32)
      let (covOk, _, _) := evalAxesCoverage pt reqAxes maskedAxes
      ptrOk && covOk
  | .store src reqAxes maskedAxes ptrWidth =>
      let isI32 := match ptrWidth with | .i32 => true | .i64 => false
      let ptrOk := !(pt.largeTensorOver2B && isI32)
      let (covOk, hasAct, _) := evalAxesCoverage pt reqAxes maskedAxes
      let v := getTileReg st src
      let valOk := !hasAct || !v.activeVal.isBadCorrupted
      ptrOk && covOk && valOk
  | .reduce _ src kind =>
      (evalReductionSsa (getTileReg st src) kind).1
  | .dot _ lhs rhs acc aContractAxes bContractAxes =>
      let a := getTileReg st lhs
      let b := getTileReg st rhs
      let c := getTileReg st acc
      let aContractTail := !Nat.beq ((pt.dimTailMask ||| pt.dimZeroMask) &&& aContractAxes) 0
      let bContractTail := !Nat.beq ((pt.dimTailMask ||| pt.dimZeroMask) &&& bContractAxes) 0
      let aTailOk := !aContractTail || !a.hasTailLanes || scalarClassBeq a.tailVal .zero
      let bTailOk := !bContractTail || !b.hasTailLanes || scalarClassBeq b.tailVal .zero
      let actOk := (!a.hasActiveLanes || !a.activeVal.isBadCorrupted) &&
                   (!b.hasActiveLanes || !b.activeVal.isBadCorrupted) &&
                   (!c.hasActiveLanes || !c.activeVal.isBadCorrupted)
      aTailOk && bTailOk && actOk

def stepTileSsaConcrete (pt : TileLaunchPoint) (st : TileExecState) (op : TileSsaOp) : TileExecState :=
  if st.returnedEarly then st
  else match op with
  | .earlyReturnIfZero dimMask =>
      if !Nat.beq (pt.dimZeroMask &&& dimMask) 0 then { st with returnedEarly := true } else st
  | .killRegs lo hi =>
      { st with regs := st.regs.filter (fun p => Nat.blt p.1 lo || Nat.ble hi p.1) }
  | .constScalar dst cls =>
      setTileReg st dst { hasActiveLanes := true, activeVal := cls, hasTailLanes := false, tailVal := .zero }
  | .move dst src =>
      setTileReg st dst (getTileReg st src)
  | .load dst reqAxes maskedAxes pad _ =>
      let (_, hasAct, hasTail) := evalAxesCoverage pt reqAxes maskedAxes
      setTileReg st dst {
        hasActiveLanes := hasAct
        activeVal := if hasAct then pt.inputClass else pad.toScalarClass
        hasTailLanes := hasTail
        tailVal := pad.toScalarClass
      }
  | .store _ _ _ _ => st
  | .unOp dst src u =>
      let v := getTileReg st src
      let fn := evalTileUnOp u
      setTileReg st dst {
        hasActiveLanes := v.hasActiveLanes
        activeVal := fn v.activeVal
        hasTailLanes := v.hasTailLanes
        tailVal := if v.hasTailLanes then fn v.tailVal else .zero
      }
  | .binOp dst lhs rhs bop =>
      let a := getTileReg st lhs
      let b := getTileReg st rhs
      let fn := evalTileBinOp bop
      let hasAct := a.hasActiveLanes && b.hasActiveLanes
      let hasTail := a.hasTailLanes || b.hasTailLanes
      let tA := if a.hasTailLanes then a.tailVal else a.activeVal
      let tB := if b.hasTailLanes then b.tailVal else b.activeVal
      setTileReg st dst {
        hasActiveLanes := hasAct
        activeVal := if hasAct then fn a.activeVal b.activeVal else fn tA tB
        hasTailLanes := hasTail
        tailVal := if hasTail then fn tA tB else .zero
      }
  | .select dst cond tSrc fSrc =>
      let vt := getTileReg st tSrc
      let vf := getTileReg st fSrc
      match cond with
      | .axisMask _ =>
          let tailReplacement := if vf.hasTailLanes then vf.tailVal else vf.activeVal
          setTileReg st dst {
            hasActiveLanes := vt.hasActiveLanes
            activeVal := if vt.hasActiveLanes then vt.activeVal else tailReplacement
            hasTailLanes := vt.hasTailLanes
            tailVal := if vt.hasTailLanes then tailReplacement else .zero
          }
      | _ =>
          match evalSelectCondConcrete st cond with
          | some true => setTileReg st dst vt
          | some false => setTileReg st dst vf
          | none =>
              let hasTail := vt.hasTailLanes || vf.hasTailLanes
              let hasAct :=
                if vt.hasTailLanes && vf.hasTailLanes then vt.hasActiveLanes || vf.hasActiveLanes
                else if vt.hasTailLanes then vt.hasActiveLanes
                else if vf.hasTailLanes then vf.hasActiveLanes
                else vt.hasActiveLanes || vf.hasActiveLanes
              let aT := vt.activeVal
              let aF := vf.activeVal
              let actComb :=
                if scalarClassBeq aT .uninit || scalarClassBeq aF .uninit then .uninit
                else if scalarClassBeq aT .nan || scalarClassBeq aF .nan then .nan
                else if scalarClassBeq aT .zero then aF
                else aT
              let tT := if vt.hasTailLanes then vt.tailVal else vt.activeVal
              let tF := if vf.hasTailLanes then vf.tailVal else vf.activeVal
              let tailComb :=
                if scalarClassBeq tT .uninit || scalarClassBeq tF .uninit then .uninit
                else if scalarClassBeq tT .nan || scalarClassBeq tF .nan then .nan
                else if scalarClassBeq tT .zero then tF
                else tT
              setTileReg st dst {
                hasActiveLanes := hasAct
                activeVal := if hasAct then actComb else tailComb
                hasTailLanes := hasTail
                tailVal := if hasTail then tailComb else .zero
              }
  | .reduce dst src kind =>
      setTileReg st dst (evalReductionSsa (getTileReg st src) kind).2
  | .dot dst lhs rhs acc aContractAxes bContractAxes =>
      let a := getTileReg st lhs
      let b := getTileReg st rhs
      let c := getTileReg st acc
      let aContractTail := !Nat.beq ((pt.dimTailMask ||| pt.dimZeroMask) &&& aContractAxes) 0
      let bContractTail := !Nat.beq ((pt.dimTailMask ||| pt.dimZeroMask) &&& bContractAxes) 0
      let prod :=
        if !aContractTail || !a.hasTailLanes || scalarClassBeq a.tailVal .zero then
          if !bContractTail || !b.hasTailLanes || scalarClassBeq b.tailVal .zero then
            if a.hasActiveLanes && b.hasActiveLanes then scalarMul a.activeVal b.activeVal else .zero
          else b.tailVal
        else a.tailVal
      let sum := scalarAdd prod (if c.hasActiveLanes then c.activeVal else .zero)
      setTileReg st dst { hasActiveLanes := true, activeVal := sum, hasTailLanes := false, tailVal := .zero }

structure TileCfgBlock where
  ops : List TileSsaOp
  succs : List Nat
  deriving Repr, Inhabited

abbrev TileCfg := List TileCfgBlock

structure TileKernelMeta where
  numDims : Nat := 1
  numRegs : Nat := 16
  supportsEmptyDim : Bool := true
  supportsTailTiles : Bool := true
  supportsLargeTensors : Bool := false
  supportsNegativeInputs : Bool := true
  supportsZeroInputs : Bool := true
  supportsInfInputs : Bool := false
  deriving Repr, DecidableEq, Inhabited

def TileKernelMeta.admitsPoint (m : TileKernelMeta) (pt : TileLaunchPoint) : Bool :=
  let zeroAllowed := m.supportsEmptyDim || Nat.beq pt.dimZeroMask 0
  let tailAllowed := m.supportsTailTiles || Nat.beq pt.dimTailMask 0
  let largeAllowed := m.supportsLargeTensors || !pt.largeTensorOver2B
  let inputAllowed :=
    match pt.inputClass with
    | .posFinite => true
    | .negFinite => m.supportsNegativeInputs
    | .zero => m.supportsZeroInputs
    | .negInf => m.supportsInfInputs
    | _ => false
  let bound := 1 <<< m.numDims
  let maskBounded := Nat.blt pt.dimZeroMask bound && Nat.blt pt.dimTailMask bound &&
                     Nat.beq (pt.dimZeroMask &&& pt.dimTailMask) 0
  zeroAllowed && tailAllowed && largeAllowed && inputAllowed && maskBounded

def enumerateCfgLaunchGrid (m : TileKernelMeta) : List TileLaunchPoint :=
  let d := if Nat.blt m.numDims 4 then m.numDims else 4
  let bound := 1 <<< d
  let zms := if m.supportsEmptyDim then List.range bound else [0]
  let tms := if m.supportsTailTiles then List.range bound else [0]
  let inputs : List TileScalarClass :=
    [.posFinite] ++
    (if m.supportsNegativeInputs then [.negFinite] else []) ++
    (if m.supportsZeroInputs then [.zero] else []) ++
    (if m.supportsInfInputs then [.negInf] else [])
  let largeOpts : List Bool := if m.supportsLargeTensors then [false, true] else [false]
  zms.flatMap fun zm =>
    tms.flatMap fun tm =>
      if !Nat.beq (zm &&& tm) 0 then []
      else
        largeOpts.flatMap fun lg =>
          inputs.filterMap fun ic =>
            let pt : TileLaunchPoint := { dimZeroMask := zm, dimTailMask := tm, largeTensorOver2B := lg, inputClass := ic }
            if m.admitsPoint pt then some pt else none

def TileSsaTraceSafe (pt : TileLaunchPoint) : TileExecState → List TileSsaOp → Prop
  | _, [] => True
  | st, op :: ops => stepTileSsaSafe pt st op = true ∧ TileSsaTraceSafe pt (stepTileSsaConcrete pt st op) ops

def runTileSsaBlock (pt : TileLaunchPoint) : TileExecState → List TileSsaOp → TileExecState
  | st, [] => st
  | st, op :: ops => runTileSsaBlock pt (stepTileSsaConcrete pt st op) ops

def concreteExecTileBlockSafe (pt : TileLaunchPoint) : TileExecState → List TileSsaOp → Option TileExecState
  | st, [] => some st
  | st, op :: ops =>
      if stepTileSsaSafe pt st op then
        concreteExecTileBlockSafe pt (stepTileSsaConcrete pt st op) ops
      else
        none

inductive TileCfgReachable (pt : TileLaunchPoint) (cfg : TileCfg) : Nat → TileExecState → Prop where
  | entry : TileCfgReachable pt cfg 0 {}
  | step {pc succ : Nat} {bb : TileCfgBlock} {st : TileExecState} :
      TileCfgReachable pt cfg pc st →
      cfg[pc]? = some bb →
      TileSsaTraceSafe pt st bb.ops →
      succ ∈ bb.succs →
      TileCfgReachable pt cfg succ (runTileSsaBlock pt st bb.ops)

def TileCfgSafeAt (pt : TileLaunchPoint) (cfg : TileCfg) : Prop :=
  ∀ pc st bb,
    TileCfgReachable pt cfg pc st →
    cfg[pc]? = some bb →
    TileSsaTraceSafe pt st bb.ops

def TileCfgKernelSafe (m : TileKernelMeta) (cfg : TileCfg) : Prop :=
  ∀ pt : TileLaunchPoint, m.admitsPoint pt = true → TileCfgSafeAt pt cfg

theorem concreteExecTileBlockSafe_sound {pt : TileLaunchPoint} {st st' : TileExecState} {ops : List TileSsaOp}
    (h : concreteExecTileBlockSafe pt st ops = some st') :
    TileSsaTraceSafe pt st ops ∧ runTileSsaBlock pt st ops = st' := by
  induction ops generalizing st with
  | nil =>
      unfold concreteExecTileBlockSafe at h
      injection h with heq; subst heq; exact ⟨trivial, rfl⟩
  | cons op rest ih =>
      unfold concreteExecTileBlockSafe at h
      cases hs : stepTileSsaSafe pt st op with
      | false => rw [hs] at h; cases h
      | true =>
          rw [hs] at h; simp only [↓reduceIte] at h
          obtain ⟨htr, hrun⟩ := ih h
          exact ⟨⟨hs, htr⟩, hrun⟩

private theorem concreteExecTileBlockSafe_none_not_safe {pt : TileLaunchPoint} {st : TileExecState} {ops : List TileSsaOp}
    (hn : (concreteExecTileBlockSafe pt st ops).isNone = true) :
    ¬ TileSsaTraceSafe pt st ops := by
  induction ops generalizing st with
  | nil => simp [concreteExecTileBlockSafe] at hn
  | cons op rest ih =>
      intro ⟨hs, htr⟩
      unfold concreteExecTileBlockSafe at hn
      rw [hs] at hn; simp only [↓reduceIte] at hn
      exact ih hn htr

/-- Replay concrete path `blocks` on `TileCfg` at launch point `pt` to certify a bug! -/
def replayTileCfgWitnessAux (pt : TileLaunchPoint) (cfg : TileCfg) : TileExecState → Nat → List Nat → Bool
  | st, cur, [] =>
      match cfg[cur]? with
      | none => false
      | some bb => (concreteExecTileBlockSafe pt st bb.ops).isNone
  | st, cur, next :: rest =>
      match cfg[cur]? with
      | none => false
      | some bb =>
          if decide (next ∈ bb.succs) then
            match concreteExecTileBlockSafe pt st bb.ops with
            | none => false
            | some st' => replayTileCfgWitnessAux pt cfg st' next rest
          else
            false

structure TileCfgFailWitness where
  point : TileLaunchPoint
  blocks : List Nat
  deriving Repr, DecidableEq, Inhabited

def checkTileCfgFailWitness (m : TileKernelMeta) (cfg : TileCfg) (w : TileCfgFailWitness) : Bool :=
  m.admitsPoint w.point &&
  match w.blocks with
  | [] => false
  | b0 :: rest => (b0 == 0) && replayTileCfgWitnessAux w.point cfg {} b0 rest

private theorem replayTileCfgWitnessAux_refutes {pt : TileLaunchPoint} {cfg : TileCfg} {st : TileExecState}
    {cur : Nat} {rest : List Nat}
    (hreach : TileCfgReachable pt cfg cur st)
    (hw : replayTileCfgWitnessAux pt cfg st cur rest = true)
    (hsafe : TileCfgSafeAt pt cfg) : False := by
  induction rest generalizing st cur with
  | nil =>
      unfold replayTileCfgWitnessAux at hw
      cases hbb : cfg[cur]? with
      | none => rw [hbb] at hw; cases hw
      | some bb =>
          rw [hbb] at hw
          exact concreteExecTileBlockSafe_none_not_safe hw (hsafe cur st bb hreach hbb)
  | cons next tail ih =>
      unfold replayTileCfgWitnessAux at hw
      cases hbb : cfg[cur]? with
      | none => rw [hbb] at hw; cases hw
      | some bb =>
          rw [hbb] at hw; dsimp only [] at hw
          by_cases hmem : next ∈ bb.succs
          · simp only [decide_eq_true hmem, ↓reduceIte] at hw
            cases hex : concreteExecTileBlockSafe pt st bb.ops with
            | none => rw [hex] at hw; cases hw
            | some st' =>
                rw [hex] at hw
                obtain ⟨htr, hrun⟩ := concreteExecTileBlockSafe_sound hex
                have hreachNext : TileCfgReachable pt cfg next st' := by
                  rw [← hrun]
                  exact TileCfgReachable.step hreach hbb htr hmem
                exact ih hreachNext hw
          · simp [decide_eq_false hmem] at hw

/-- **Master Cyclic Tile CFG Counterexample Refutation Theorem (`[propext, Quot.sound]` only)**:
Replaying a concrete CFG path `w.blocks` from entry block `0` at admissible launch point `w.point`
constructively proves `¬ TileCfgKernelSafe m cfg`! -/
theorem checkTileCfgFailWitness_not_safe {m : TileKernelMeta} {cfg : TileCfg} {w : TileCfgFailWitness}
    (h : checkTileCfgFailWitness m cfg w = true) : ¬ TileCfgKernelSafe m cfg := by
  intro hksafe
  unfold checkTileCfgFailWitness at h
  obtain ⟨hadm, hpath⟩ := tile_and_split h
  have hsafe := hksafe w.point hadm
  cases hblks : w.blocks with
  | nil => rw [hblks] at hpath; cases hpath
  | cons b0 rest =>
      rw [hblks] at hpath
      obtain ⟨hb0, hr⟩ := tile_and_split hpath
      have hb0Eq : b0 = 0 := of_decide_eq_true hb0
      subst hb0Eq
      exact replayTileCfgWitnessAux_refutes TileCfgReachable.entry hr hsafe

-- ---------------------------------------------------------------------------
-- Exact Finite-State Inductive Set-Trie Invariant (`PosTrie (List TileExecState)`)
-- ---------------------------------------------------------------------------
-- Because `TileExecState` at a fixed `pt : TileLaunchPoint` ranges over a small finite domain
-- (`≤ 2` states per loop-carried accumulator across `for` loops, e.g. `{zero}` at entry and
-- `{posFinite}` after iteration 1!), storing the exact reachable state list `List TileExecState`
-- per basic block in a `PosTrie (List TileExecState)` gives **ZERO over-approximation false
-- positives** on `tl.where` branch correlations while remaining 100% sound over unbounded cyclic
-- loops (`TileCfgReachable`)!

private theorem scalarClassBeq_eq {a b : TileScalarClass} (h : scalarClassBeq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem scalarClassBeq_refl (a : TileScalarClass) : scalarClassBeq a a = true := by
  cases a <;> rfl

private theorem boolBeq_eq {a b : Bool} (h : Bool.beq a b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem boolBeq_refl (a : Bool) : Bool.beq a a = true := by
  cases a <;> rfl

def tileRegValBeq (a b : TileRegVal) : Bool :=
  Bool.beq a.hasActiveLanes b.hasActiveLanes &&
  scalarClassBeq a.activeVal b.activeVal &&
  Bool.beq a.hasTailLanes b.hasTailLanes &&
  scalarClassBeq a.tailVal b.tailVal

private theorem tileRegValBeq_eq {a b : TileRegVal} (h : tileRegValBeq a b = true) : a = b := by
  cases a; cases b
  unfold tileRegValBeq at h; dsimp only [] at h
  obtain ⟨h123, h4⟩ := tile_and_split h
  obtain ⟨h12, h3⟩ := tile_and_split h123
  obtain ⟨h1, h2⟩ := tile_and_split h12
  rw [boolBeq_eq h1, scalarClassBeq_eq h2, boolBeq_eq h3, scalarClassBeq_eq h4]

private theorem tileRegValBeq_refl (a : TileRegVal) : tileRegValBeq a a = true := by
  cases a; simp [tileRegValBeq, boolBeq_refl, scalarClassBeq_refl]

def regListBeq : List (Nat × TileRegVal) → List (Nat × TileRegVal) → Bool
  | [], [] => true
  | (r1, v1) :: xs, (r2, v2) :: ys => Nat.beq r1 r2 && tileRegValBeq v1 v2 && regListBeq xs ys
  | _, _ => false

private theorem regListBeq_eq {xs ys : List (Nat × TileRegVal)} (h : regListBeq xs ys = true) : xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys with | nil => rfl | cons _ _ => cases h
  | cons p xs ih =>
      cases ys with
      | nil => cases h
      | cons q ys =>
          cases p; cases q
          unfold regListBeq at h
          obtain ⟨h12, h3⟩ := tile_and_split h
          obtain ⟨h1, h2⟩ := tile_and_split h12
          rw [Nat.beq_eq.mp h1, tileRegValBeq_eq h2, ih h3]

private theorem regListBeq_refl (xs : List (Nat × TileRegVal)) : regListBeq xs xs = true := by
  induction xs with
  | nil => rfl
  | cons p xs ih =>
      cases p; simp [regListBeq, tileRegValBeq_refl, ih]

def tileExecStateBeq (a b : TileExecState) : Bool :=
  Bool.beq a.returnedEarly b.returnedEarly && regListBeq a.regs b.regs

private theorem tileExecStateBeq_eq {a b : TileExecState} (h : tileExecStateBeq a b = true) : a = b := by
  cases a; cases b
  unfold tileExecStateBeq at h; dsimp only [] at h
  obtain ⟨h1, h2⟩ := tile_and_split h
  rw [boolBeq_eq h1, regListBeq_eq h2]

private theorem tileExecStateBeq_refl (a : TileExecState) : tileExecStateBeq a a = true := by
  cases a; simp [tileExecStateBeq, boolBeq_refl, regListBeq_refl]

def tileLaunchPointBeq (a b : TileLaunchPoint) : Bool :=
  Nat.beq a.dimZeroMask b.dimZeroMask &&
  Nat.beq a.dimTailMask b.dimTailMask &&
  Bool.beq a.largeTensorOver2B b.largeTensorOver2B &&
  scalarClassBeq a.inputClass b.inputClass

def stateListContains (xs : List TileExecState) (s : TileExecState) : Bool :=
  xs.any (fun x => tileExecStateBeq x s)

def stateListSubset (xs ys : List TileExecState) : Bool :=
  xs.all (fun x => stateListContains ys x)

private theorem stateListContains_mem {xs : List TileExecState} {s : TileExecState}
    (h : stateListContains xs s = true) : s ∈ xs := by
  unfold stateListContains at h
  obtain ⟨x, hxMem, hxEq⟩ := List.any_eq_true.mp h
  rw [← tileExecStateBeq_eq hxEq]; exact hxMem

private theorem mem_stateListContains {xs : List TileExecState} {s : TileExecState}
    (h : s ∈ xs) : stateListContains xs s = true := by
  unfold stateListContains
  exact List.any_eq_true.mpr ⟨s, h, tileExecStateBeq_refl s⟩

private theorem stateListSubset_mem {xs ys : List TileExecState} {s : TileExecState}
    (hsub : stateListSubset xs ys = true) (hmem : s ∈ xs) : s ∈ ys := by
  unfold stateListSubset at hsub
  exact stateListContains_mem (List.all_eq_true.mp hsub s hmem)

def execStateListBlockSafe (pt : TileLaunchPoint) (bbOps : List TileSsaOp) :
    List TileExecState → Option (List TileExecState)
  | [] => some []
  | st :: rest =>
      match concreteExecTileBlockSafe pt st bbOps, execStateListBlockSafe pt bbOps rest with
      | some st', some rest' =>
          some (if stateListContains rest' st' then rest' else st' :: rest')
      | _, _ => none

private theorem execStateListBlockSafe_mem {pt : TileLaunchPoint} {bbOps : List TileSsaOp}
    {inStates outStates : List TileExecState} {st : TileExecState}
    (hex : execStateListBlockSafe pt bbOps inStates = some outStates)
    (hmem : st ∈ inStates) :
    TileSsaTraceSafe pt st bbOps ∧ (runTileSsaBlock pt st bbOps) ∈ outStates := by
  induction inStates generalizing outStates with
  | nil => cases hmem
  | cons hd tl ih =>
      unfold execStateListBlockSafe at hex
      cases h1 : concreteExecTileBlockSafe pt hd bbOps with
      | none => rw [h1] at hex; cases hex
      | some hdOut =>
          rw [h1] at hex
          cases h2 : execStateListBlockSafe pt bbOps tl with
          | none => rw [h2] at hex; cases hex
          | some tlOut =>
              rw [h2] at hex
              injection hex with hout
              cases hmem with
              | head =>
                  obtain ⟨htr, hrun⟩ := concreteExecTileBlockSafe_sound h1
                  refine ⟨htr, ?_⟩
                  rw [← hout, hrun]
                  cases hc : stateListContains tlOut hdOut
                  · simp
                  · simp only [↓reduceIte]; exact stateListContains_mem hc
              | tail _ htl =>
                  obtain ⟨htr, hmemTl⟩ := ih h2 htl
                  refine ⟨htr, ?_⟩
                  rw [← hout]
                  cases hc : stateListContains tlOut hdOut
                  · simp [hmemTl]
                  · simp only [↓reduceIte]; exact hmemTl

def checkTileSuccsStateTrie (outStates : List TileExecState) (t : PosTrie (List TileExecState)) :
    List Nat → Bool
  | [] => true
  | s :: rest =>
      match t.get s with
      | none => false
      | some succStates =>
          stateListSubset outStates succStates && checkTileSuccsStateTrie outStates t rest

private theorem checkTileSuccsStateTrie_mem {outStates : List TileExecState}
    {t : PosTrie (List TileExecState)} {succs : List Nat} {s : Nat}
    (hmem : s ∈ succs) (hok : checkTileSuccsStateTrie outStates t succs = true) :
    ∃ succStates, t.get s = some succStates ∧ stateListSubset outStates succStates = true := by
  induction succs with
  | nil => cases hmem
  | cons hd tl ih =>
      unfold checkTileSuccsStateTrie at hok
      cases hg : t.get hd with
      | none => rw [hg] at hok; cases hok
      | some stHd =>
          rw [hg] at hok
          obtain ⟨h1, h2⟩ := tile_and_split hok
          cases hmem with
          | head => exact ⟨stHd, hg, h1⟩
          | tail _ htl => exact ih htl h2

def checkTileBlocksStateTrie (pt : TileLaunchPoint) (t : PosTrie (List TileExecState)) :
    Nat → TileCfg → Bool
  | _, [] => true
  | idx, bb :: rest =>
      match t.get idx with
      | none => false
      | some inStates =>
          match execStateListBlockSafe pt bb.ops inStates with
          | none => false
          | some outStates =>
              checkTileSuccsStateTrie outStates t bb.succs &&
              checkTileBlocksStateTrie pt t (idx + 1) rest

private theorem checkTileBlocksStateTrie_at {pt : TileLaunchPoint}
    {t : PosTrie (List TileExecState)} {base : Nat} {blks : TileCfg}
    (hok : checkTileBlocksStateTrie pt t base blks = true) :
    ∀ k bb, blks[k]? = some bb →
      ∃ inStates outStates,
        t.get (base + k) = some inStates ∧
        execStateListBlockSafe pt bb.ops inStates = some outStates ∧
        checkTileSuccsStateTrie outStates t bb.succs = true := by
  induction blks generalizing base with
  | nil => intro _ _ hk; simp at hk
  | cons hd tl ih =>
      unfold checkTileBlocksStateTrie at hok
      cases hg : t.get base with
      | none => rw [hg] at hok; cases hok
      | some inStates =>
          rw [hg] at hok; dsimp only [] at hok
          cases hex : execStateListBlockSafe pt hd.ops inStates with
          | none => rw [hex] at hok; cases hok
          | some outStates =>
              rw [hex] at hok
              obtain ⟨h1, h2⟩ := tile_and_split hok
              intro k bb hk
              cases k with
              | zero =>
                  simp only [List.getElem?_cons_zero] at hk
                  injection hk with heq; subst heq
                  simp only [Nat.add_zero]
                  exact ⟨inStates, outStates, hg, hex, h1⟩
              | succ k' =>
                  simp only [List.getElem?_cons_succ] at hk
                  have hsub := ih h2 k' bb hk
                  have hidx : base + 1 + k' = base + (k' + 1) := by omega
                  rw [hidx] at hsub; exact hsub

def checkTileCfgPointTrieSafe (pt : TileLaunchPoint) (cfg : TileCfg)
    (t : PosTrie (List TileExecState)) : Bool :=
  match cfg with
  | [] => true
  | _ =>
      let entryOk := match t.get 0 with
        | none => false
        | some s0 => stateListContains s0 {}
      entryOk && checkTileBlocksStateTrie pt t 0 cfg

/-- **Master Cyclic Tile CFG Inductive Soundness Theorem (`[propext, Quot.sound]` only)**:
Certifies `TileCfgSafeAt pt cfg` across arbitrary `if/else` diamonds and unbounded `for`/`while`
back-edges with **exact** path-sensitive state sets! -/
theorem checkTileCfgPointTrieSafe_sound {pt : TileLaunchPoint} {cfg : TileCfg}
    {t : PosTrie (List TileExecState)}
    (h : checkTileCfgPointTrieSafe pt cfg t = true) : TileCfgSafeAt pt cfg := by
  cases cfg with
  | nil => intro _ _ _ _ hbb; simp at hbb
  | cons b0 brest =>
      unfold checkTileCfgPointTrieSafe at h
      obtain ⟨he0, hb0⟩ := tile_and_split h
      cases hg0 : t.get 0 with
      | none => rw [hg0] at he0; cases he0
      | some s0 =>
          rw [hg0] at he0
          have hblks := checkTileBlocksStateTrie_at hb0
          have hreachInv : ∀ pc st, TileCfgReachable pt (b0 :: brest) pc st →
              pc < (b0 :: brest).length →
              ∃ inStates, t.get pc = some inStates ∧ st ∈ inStates := by
            intro pc st hreach
            induction hreach with
            | entry =>
                intro _
                exact ⟨s0, hg0, stateListContains_mem he0⟩
            | @step p s bbP stP _ hbbP _ hsMem ih =>
                intro _
                have hpLt : p < (b0 :: brest).length :=
                  if hlt : p < (b0 :: brest).length then hlt
                  else False.elim (by
                    have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
                    rw [hn] at hbbP; cases hbbP)
                obtain ⟨inP, hinP, hmemP⟩ := ih hpLt
                obtain ⟨inP', outP, hinP', hexP, hsuccP⟩ := hblks p bbP hbbP
                simp only [Nat.zero_add] at hinP'
                rw [hinP] at hinP'; injection hinP' with heqS; subst heqS
                obtain ⟨_, hmemOut⟩ := execStateListBlockSafe_mem hexP hmemP
                obtain ⟨succStates, hsuccGet, hsubEdge⟩ := checkTileSuccsStateTrie_mem hsMem hsuccP
                exact ⟨succStates, hsuccGet, stateListSubset_mem hsubEdge hmemOut⟩
          intro pc st bb hreach hbb
          have hpcLt : pc < (b0 :: brest).length :=
            if hlt : pc < (b0 :: brest).length then hlt
            else False.elim (by
              have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
              rw [hn] at hbb; cases hbb)
          obtain ⟨inStates, hin, hmem⟩ := hreachInv pc st hreach hpcLt
          obtain ⟨inStates', _, hin', hex, _⟩ := hblks pc bb hbb
          simp only [Nat.zero_add] at hin'
          rw [hin] at hin'; injection hin' with heqS; subst heqS
          exact (execStateListBlockSafe_mem hex hmem).1

/-- Exhaustive grid + cyclic CFG inductive invariant certificate for a full `TileCfg`! -/
def checkTileCfgGridTriesSafe (cfg : TileCfg)
    (certs : List (TileLaunchPoint × PosTrie (List TileExecState)))
    (grid : List TileLaunchPoint) : Bool :=
  grid.all fun pt =>
    match certs.find? (fun p => tileLaunchPointBeq p.1 pt) with
    | none => false
    | some (_, trie) => checkTileCfgPointTrieSafe pt cfg trie

theorem checkTileCfgGridTriesSafe_mem_sound {cfg : TileCfg}
    {certs : List (TileLaunchPoint × PosTrie (List TileExecState))}
    {grid : List TileLaunchPoint} {pt : TileLaunchPoint}
    (hok : checkTileCfgGridTriesSafe cfg certs grid = true)
    (hmem : pt ∈ grid) :
    TileCfgSafeAt pt cfg := by
  have hpt := List.all_eq_true.mp hok pt hmem
  cases hf : certs.find? (fun p => tileLaunchPointBeq p.1 pt) with
  | none => rw [hf] at hpt; cases hpt
  | some pair =>
      rw [hf] at hpt
      exact checkTileCfgPointTrieSafe_sound hpt

/-- Linear $O(|grid|)$ parallel walk over `grid` and deduplicated `tries` (eliminates quadratic `find?`!). -/
def checkTileCfgGridZipSafe (cfg : TileCfg)
    (tries : List (PosTrie (List TileExecState)))
    (grid : List TileLaunchPoint) : Bool :=
  match grid, tries with
  | [], [] => true
  | pt :: pts, tr :: trs => checkTileCfgPointTrieSafe pt cfg tr && checkTileCfgGridZipSafe cfg trs pts
  | _, _ => false

theorem checkTileCfgGridZipSafe_mem_sound {cfg : TileCfg}
    {tries : List (PosTrie (List TileExecState))}
    {grid : List TileLaunchPoint} {pt : TileLaunchPoint}
    (hok : checkTileCfgGridZipSafe cfg tries grid = true)
    (hmem : pt ∈ grid) :
    TileCfgSafeAt pt cfg := by
  induction grid generalizing tries with
  | nil => cases hmem
  | cons p ps ih =>
      cases tries with
      | nil => cases hok
      | cons tr trs =>
          unfold checkTileCfgGridZipSafe at hok
          have ⟨hhead, htail⟩ := Bool.and_eq_true_iff.mp hok
          cases hmem with
          | head => exact checkTileCfgPointTrieSafe_sound hhead
          | tail _ hm => exact ih htail hm

/-- Pure kernel-reducible fixed-point solver + certificate verifier (`0` source-AST blowup!). -/
def solveTileCfgPointTriePure (pt : TileLaunchPoint) (cfg : TileCfg) :
    Option (PosTrie (List TileExecState)) := Id.run do
  if cfg.isEmpty then return some PosTrie.leaf
  let n := cfg.length
  let mut sets : Array (List TileExecState) := Array.replicate n []
  sets := sets.set! 0 [{}]
  let maxIters := n * 4 + 4
  for _ in List.range maxIters do
    let mut changed := false
    for pc in List.range n do
      let inStates := sets[pc]!
      if !inStates.isEmpty then
        let bb := cfg[pc]!
        match execStateListBlockSafe pt bb.ops inStates with
        | none => return none
        | some outStates =>
            for s in bb.succs do
              if s < n then
                let mut curSucc := sets[s]!
                for stOut in outStates do
                  if !(stateListContains curSucc stOut) && curSucc.length < 32 then
                    curSucc := stOut :: curSucc
                    changed := true
                sets := sets.set! s curSucc
    if !changed then break
  return some (PosTrie.ofList sets.toList)

def checkTileCfgPointSolved (pt : TileLaunchPoint) (cfg : TileCfg) : Bool :=
  match solveTileCfgPointTriePure pt cfg with
  | none => false
  | some trie => checkTileCfgPointTrieSafe pt cfg trie

theorem checkTileCfgPointSolved_sound {pt : TileLaunchPoint} {cfg : TileCfg}
    (h : checkTileCfgPointSolved pt cfg = true) : TileCfgSafeAt pt cfg := by
  unfold checkTileCfgPointSolved at h
  cases hs : solveTileCfgPointTriePure pt cfg with
  | none => rw [hs] at h; cases h
  | some trie =>
      rw [hs] at h
      exact checkTileCfgPointTrieSafe_sound h

def checkTileCfgGridSolved (cfg : TileCfg) (grid : List TileLaunchPoint) : Bool :=
  grid.all (fun pt => checkTileCfgPointSolved pt cfg)

theorem checkTileCfgGridSolved_mem_sound {cfg : TileCfg} {grid : List TileLaunchPoint}
    {pt : TileLaunchPoint}
    (hok : checkTileCfgGridSolved cfg grid = true) (hmem : pt ∈ grid) :
    TileCfgSafeAt pt cfg :=
  checkTileCfgPointSolved_sound (List.all_eq_true.mp hok pt hmem)

end OpLean.Tile
