/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Complexity

/-!
# Strong Structured High-Level GPU IR (`OpLean.High.StrongIR`)

Expressive N-D tensor + loop + memory-hierarchy IR separating concerns cleanly across abstraction
layers:
* **Author / Agent surface**: writes multi-dimensional `TensorLayout`s, explicit `SmemTileSpec`
  (with stage counts & `GSwizzle` bank discipline), structured loops (`forLoop`, `pipelinedLoop`),
  and tensor compute (`tileMap`, `tileContract`, `tileReduce`, `tileScan`) directly in `HKernel`,
  proving high-level functional specs (`SpecProp`), exact `hKernelCost` bounds, and asymptotic
  `OpLean.Lang.Complexity` (`IsBigO_nat`, `IsLittleO_nat`, `IsBigO3`, `HIsComputeBound`).
* **Compiler (`OpLean.High.Lowering`) + `AutoVerify`**: automatically handles physical register
  allocation, AMDHSA ABI packing, minimal `s_waitcnt` sync synthesis, `GSyncTripleArch` loop/ping-pong
  invariants, `GLayoutSafe`, `GAbiValid`, `GRealizable`, and cost/complexity transfer proofs.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang

/-- N-dimensional symbolic strided global tensor layout descriptor. -/
structure TensorLayout where
  name : String
  dims : List GDimExpr
  strides : List GDimExpr
  elemBytes : Nat := 4
  readOnly : Bool := false
  deriving Repr, DecidableEq, Inhabited

namespace TensorLayout

/-- Power-of-two byte shift implied by `elemBytes` (`1 → 0`, `2 → 1`, `4 → 2`, `8 → 3`, `16 → 4`). -/
def elemShift (t : TensorLayout) : Nat :=
  if t.elemBytes ≥ 16 then 4
  else if t.elemBytes ≥ 8 then 3
  else if t.elemBytes ≥ 4 then 2
  else if t.elemBytes ≥ 2 then 1
  else 0

end TensorLayout

def isPow2Bool (n : Nat) : Bool :=
  n > 0 && (n &&& (n - 1)) == 0

def GWidth.byteShift : GWidth → Nat
  | .b32 => 2
  | .b64 => 3
  | .b128 => 4

/-- Selects which wave's 512B slice of a cooperative `SmemTileSpec` is read by `loadFromSmem`. -/
inductive SmemWaveSel where
  | single
  | waveRow (waveColShift stride bias : Nat)
  | waveCol (waveColMask stride bias : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- On-chip shared-memory (LDS/SMEM) staged tile descriptor with explicit swizzle discipline. -/
structure SmemTileSpec where
  id : Nat
  name : String
  rows : Nat
  cols : Nat
  elemBytes : Nat := 4
  stages : Nat := 1
  swizzle : GSwizzle := .xorSwizzle 3 3
  offsetBytes : Nat := 0
  waveSlices : Nat := 1
  deriving Repr, DecidableEq, Inhabited

namespace SmemTileSpec

def singleStageBytes (s : SmemTileSpec) : Nat :=
  if s.waveSlices ≤ 1 then s.rows * s.cols * s.elemBytes
  else s.rows * s.cols * s.elemBytes * s.waveSlices

def byteSize (s : SmemTileSpec) : Nat :=
  s.singleStageBytes * s.stages

def stageOffset (s : SmemTileSpec) (stageIdx : Nat) : Nat :=
  s.offsetBytes + stageIdx * s.singleStageBytes

/-- Bank-conflict replay penalty implied by the high-level swizzle schedule.
`xorSwizzle` and non-zero `padded` layouts achieve `0` replays; `linear` layouts induce replays. -/
def bankReplays (s : SmemTileSpec) : Nat :=
  match s.swizzle with
  | .xorSwizzle _ _ => 0
  | .padded _ pad => if pad == 0 then 31 else 0
  | .linear _ => 31

/-- Row stride in bytes for one SMEM tile stage (`cols * elemBytes`). -/
def rowBytes (s : SmemTileSpec) : Nat :=
  s.cols * s.elemBytes

/-- Number of `width`-sized fragments spanning one SMEM tile row (`rowBytes / width.bytes`). -/
def rowFrags (s : SmemTileSpec) (width : GWidth) : Nat :=
  s.rowBytes / (4 * width.dwords)

/-- Log2 byte shift per SMEM tile row (`5` for `16×16×2B` = `32B`). -/
def rowByteShift (s : SmemTileSpec) : Nat :=
  Nat.log2 (max 1 s.rowBytes)

/-- Log2 fragments-per-row shift (`1` for `2` `.b128` fragments/row). -/
def rowFragShift (s : SmemTileSpec) (width : GWidth) : Nat :=
  Nat.log2 (max 1 (s.rowFrags width))

/-- Whether `stageToSmem`/`loadFromSmem` at `width` uses the XOR-swizzled multi-fragment
matrix SMEM schedule (`xorSwizzle` + `≥ 2` `.b128` row fragments covering wave32).
Standard `16×16×2B` `.b128` (`rows = 16, rowFrags = 2`) falls out directly from this geometry. -/
def usesMatrixFragLayout (s : SmemTileSpec) (width : GWidth) : Bool :=
  match s.swizzle with
  | .xorSwizzle _ _ =>
      width == .b128 && s.rows > 0 && s.cols > 0 && s.elemBytes > 0 &&
      s.rowFrags width ≥ 2 && s.rows * s.rowFrags width == 32
  | _ => false

/-- Number of sequential SMEM fragment loads issued by `loadFromSmem`. -/
def loadFragCount (s : SmemTileSpec) (width : GWidth) : Nat :=
  if s.usesMatrixFragLayout width then s.rowFrags width else 1

@[simp] theorem usesMatrixFragLayout_b32 (s : SmemTileSpec) :
    s.usesMatrixFragLayout .b32 = false := by
  unfold usesMatrixFragLayout
  cases s.swizzle <;> simp

@[simp] theorem usesMatrixFragLayout_b64 (s : SmemTileSpec) :
    s.usesMatrixFragLayout .b64 = false := by
  unfold usesMatrixFragLayout
  cases s.swizzle <;> simp

end SmemTileSpec

def lookupSmemTile (smems : List SmemTileSpec) (id : Nat) : SmemTileSpec :=
  (smems.find? (·.id == id)).getD { id := id, name := "default", rows := 8, cols := 8 }

/-- Logical high-level tile register class decoupled from physical hardware register allocation. -/
structure TileReg where
  id : Nat
  isAccum : Bool := false
  dwords : Nat := 1
  deriving Repr, DecidableEq, Inhabited

namespace TileReg

@[inline] def vec (id : Nat) (dwords : Nat := 1) : TileReg := ⟨id, false, dwords⟩
@[inline] def acc (id : Nat) (dwords : Nat := 4) : TileReg := ⟨id, true, dwords⟩

end TileReg

/-- Elementwise / scalar-vector compute operations on tiles. -/
inductive HMapOp where
  | mov
  | add
  | mul
  | fma
  | exp
  | xor
  | fadd
  | fsub
  | fmul
  | fmax
  | frcp
  | perm
  deriving Repr, DecidableEq, Inhabited

/-- Operand source for multi-dword elementwise tile operations (`tileMapElem`). -/
inductive HTileSrc where
  | reg (tr : TileReg)
  | u32Param (paramId : Nat)
  | negInf
  deriving Repr, DecidableEq, Inhabited

/-- Tensor-core contraction kind. -/
inductive HContractKind where
  | mfmaBf16 (m n k : Nat) (mnemonic : String := "v_mfma_f32_16x16x16_bf16")
  | wmmaBf16 (m n k : Nat) (mnemonic : String := "v_wmma_f32_16x16x16_bf16")
  deriving Repr, DecidableEq, Inhabited

/-- Structured intra-tile reduction kind. -/
inductive HReduceKind where
  | sum
  | sumU32
  | max
  | onlineLse
  | centeredVar
  /-- IEEE-754  maximum (, combine ). -/
  | fmax
  deriving Repr, DecidableEq, Inhabited

/-- Reductions whose butterfly combine is  ( combines by
,  by ). -/
def HReduceKind.isFloat : HReduceKind → Bool
  | .sumU32 => false
  | .fmax => false
  | _ => true

/-- Structured intra-tile causal / reverse scan kind. -/
inductive HScanKind where
  | cumsumFwd
  | cumsumRev
  | onlineLseScan
  deriving Repr, DecidableEq, Inhabited

/-- Row-index batching mode for matrix HBM tile loads and stores (`wgY`, loop iter, or head batch `wgX`). -/
inductive MatrixRowMode where
  | byWg
  | batchedWgY (headRowsParamId : Nat)
  | batchedLoop (headRowsParamId : Nat)
  | batchedZero (headRowsParamId : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- Structured geometry and fragment descriptor for high-level matrix HBM tile operations. -/
structure MatrixTileSpec where
  rows : Nat := 16
  cols : Nat := 16
  elemBytes : Nat := 2
  fragStores : Nat := 8
  ctaTileWaves : Nat := 1
  waveRowDiv : Nat := 1
  waveRowsPerWave : Nat := 1
  waveColsPerWave : Nat := 1
  subTileRow : Nat := 0
  subTileCol : Nat := 0
  rowMode : MatrixRowMode := .byWg
  deriving Repr, DecidableEq, Inhabited

namespace MatrixTileSpec

def rowShift (m : MatrixTileSpec) : Nat := Nat.log2 (max 1 m.rows)
def colShift (m : MatrixTileSpec) : Nat := Nat.log2 (max 1 m.cols)
def elemByteShift (m : MatrixTileSpec) : Nat := Nat.log2 (max 1 m.elemBytes)
def chunksPerRow (m : MatrixTileSpec) : Nat := max 1 (32 / max 1 m.rows)
def chunkShift (m : MatrixTileSpec) : Nat := Nat.log2 m.chunksPerRow
def chunkElems (m : MatrixTileSpec) : Nat := m.cols / m.chunksPerRow
def chunkByteShift (m : MatrixTileSpec) : Nat := Nat.log2 (max 1 (m.chunkElems * m.elemBytes))
def fragStrideShift (m : MatrixTileSpec) : Nat := Nat.log2 (max 1 m.fragStores)

end MatrixTileSpec

/-- Structured loop, grid, memory-hierarchy, and compute AST for high-level GPU algorithms. -/
inductive HStmt where
  | skip
  | seq (s₁ s₂ : HStmt)
  | parGrid (tag : String) (gridDims : List GDimExpr) (wavesPerCta : Nat) (body : HStmt)
  | forLoop (tag : String) (iterId : Nat) (trips : GDimExpr) (body : HStmt)
  | pipelinedLoop (tag : String) (iterId : Nat) (halfTrips : GDimExpr)
      (prolog stage0 stage1 epilog : HStmt)
  | condBranch (tag : String) (condId : Nat) (thenBr elseBr : HStmt)
  | loadTile (dst : TileReg) (tensorId tileElems tx : Nat) (width : GWidth := .b32)
  | storeTile (src : TileReg) (tensorId tileElems tx : Nat) (width : GWidth := .b32)
  | loadMatrixTile (dst : TileReg) (tensorId ldParamId iterId iterScale iterBias : Nat)
      (isRowByWgY : Bool) (elems tx : Nat) (width : GWidth := .b128)
      (layout : MatrixTileSpec := {})
  | storeMatrixTile (srcAcc : TileReg) (tensorId ldParamId perStoreElems perStoreTx : Nat)
      (width : GWidth := .b32) (layout : MatrixTileSpec := { elemBytes := 4 })
  | loadTileTail (dst : TileReg) (tensorId lenParamId blockSize : Nat) (padVal : Nat := 0)
  | storeTileTail (src : TileReg) (tensorId lenParamId blockSize : Nat)
  | tileZero (dst : TileReg)
  | stageToSmem (smemId : Nat) (src : TileReg) (stageIdx : Nat := 0) (width : GWidth := .b32)
  | loadFromSmem (dst : TileReg) (smemId : Nat) (stageIdx : Nat := 0) (width : GWidth := .b32)
      (waveSel : SmemWaveSel := .single)
  | tileMap (dst : TileReg) (op : HMapOp) (srcs : List TileReg) (flopsPerLane : Nat := 1)
  | tileMapElem (dst : TileReg) (op : HMapOp) (src0 src1 : HTileSrc) (flopsPerElem : Nat := 1)
  | tileRowReduce16 (dst : TileReg) (op : HMapOp) (flopsPerElem : Nat := 1)
  | tilePackBf16ToSmem (smemId : Nat) (src : TileReg) (stageIdx : Nat := 0)
  | tileContract (accDst srcA srcB accSrc : TileReg) (kind : HContractKind)
  | tileReduce (dst src : TileReg) (kind : HReduceKind) (flopsPerLane : Nat := 1) (stages : Nat := 6)
  | tileScan (dst src : TileReg) (kind : HScanKind) (flopsPerLane : Nat := 2) (stages : Nat := 6)
  | syncThreads
  /-- Row tile load: lane  () of the workgroup ( lanes) loads, for each
  element , the word of tensor  at element index
   into scalar tile register  (:
  the same row for every workgroup — a broadcast load). -/
  | loadRows (dst : TileReg) (tensorId rowStride elems : Nat)
  /-- Row tile store: the inverse of  (element  from scalar tile register
  ). -/
  | storeRows (src : TileReg) (tensorId rowStride elems : Nat)
  deriving Repr, DecidableEq, Inhabited

def HStmt.hasCollectiveLds : HStmt → Bool
  | .tileReduce .. | .tileScan .. | .loadTileTail .. | .storeTileTail .. => true
  | .seq a b => a.hasCollectiveLds || b.hasCollectiveLds
  | .parGrid _ _ _ b => b.hasCollectiveLds
  | .forLoop _ _ _ b => b.hasCollectiveLds
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      p.hasCollectiveLds || s0.hasCollectiveLds || s1.hasCollectiveLds || e.hasCollectiveLds
  | .condBranch _ _ t e => t.hasCollectiveLds || e.hasCollectiveLds
  | _ => false

def HStmt.hasStoreMatrixTile : HStmt → Bool
  | .storeMatrixTile .. => true
  | .seq a b => a.hasStoreMatrixTile || b.hasStoreMatrixTile
  | .parGrid _ _ _ b => b.hasStoreMatrixTile
  | .forLoop _ _ _ b => b.hasStoreMatrixTile
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      p.hasStoreMatrixTile || s0.hasStoreMatrixTile || s1.hasStoreMatrixTile || e.hasStoreMatrixTile
  | .condBranch _ _ t e => t.hasStoreMatrixTile || e.hasStoreMatrixTile
  | _ => false

/-- Optional loop-invariant matrix address hoisting configuration into `v[1..7]`. -/
structure MatrixAddrHoistSpec where
  ctaTileWaves : Nat := 8
  ldParamId : Nat := 0
  waveRowColShift : Nat := 1
  waveRowStride : Nat := 2
  waveColMask : Nat := 1
  waveColStride : Nat := 4
  deriving Repr, DecidableEq, Inhabited

/-- Fold a list of grid-axis expressions into total workgroup count. -/
def gridCtaCount (dims : List GDimExpr) : GDimExpr :=
  match dims with
  | [] => .const 1
  | [d] => d
  | d :: rest => .mul d (gridCtaCount rest)

/-- Complete structured high-level kernel declaration. -/
structure HKernel where
  name : String
  arch : String := "gfx942"
  dimParams : List String := []
  tensors : List TensorLayout := []
  u32Params : List String := []
  smemTiles : List SmemTileSpec := []
  minWaves : Nat := 1
  blockDim : Nat × Nat × Nat := (64, 1, 1)
  hoistMatrixAddrs : Option MatrixAddrHoistSpec := none
  body : HStmt
  deriving Repr, DecidableEq, Inhabited

def HKernel.ctaThreads (hk : HKernel) : Nat :=
  max 1 (hk.blockDim.1 * hk.blockDim.2.1 * hk.blockDim.2.2)

def HKernel.waveSize (hk : HKernel) : Nat :=
  if hk.arch == "gfx1100" then 32 else 64

-- ===========================================================================
-- Exact First-Class HardwareCost & Roofline Semantics on `HStmt` / `HKernel`
-- ===========================================================================

/-- Exact symbolic `HardwareCost` semantics of structured `HStmt` under parameter env `env`. -/
def hStmtCost (env : String → Nat) (smems : List SmemTileSpec) : HStmt → HardwareCost
  | .skip => HardwareCost.zero
  | .seq s₁ s₂ => HardwareCost.seq (hStmtCost env smems s₁) (hStmtCost env smems s₂)
  | .parGrid _ gridDims waves body =>
      HardwareCost.parN ((gridCtaCount gridDims).eval env)
        (HardwareCost.parN waves (hStmtCost env smems body))
  | .forLoop _ _ trips body =>
      HardwareCost.repeatN (trips.eval env) (hStmtCost env smems body)
  | .pipelinedLoop _ _ halfTrips prolog stage0 stage1 epilog =>
      HardwareCost.seq (hStmtCost env smems prolog)
        (HardwareCost.seq
          (HardwareCost.repeatN (halfTrips.eval env)
            (HardwareCost.seq (hStmtCost env smems stage0) (hStmtCost env smems stage1)))
          (hStmtCost env smems epilog))
  | .condBranch _ _ t e =>
      HardwareCost.maxCost (hStmtCost env smems t) (hStmtCost env smems e)
  | .loadTile _ _ elems tx _ =>
      { HardwareCost.zero with hbmReadElems := elems, hbmTransactions := tx, span := 1 }
  | .storeTile _ _ elems tx _ =>
      { HardwareCost.zero with hbmWriteElems := elems, hbmTransactions := tx, span := 1 }
  | .loadMatrixTile _ _ _ _ _ _ _ elems tx _ _ =>
      { HardwareCost.zero with hbmReadElems := elems, hbmTransactions := tx, span := 1 }
  | .storeMatrixTile _ _ _ perStoreElems perStoreTx _ layout =>
      HardwareCost.repeatN layout.fragStores
        { HardwareCost.zero with hbmWriteElems := perStoreElems, hbmTransactions := perStoreTx, span := 1 }
  | .loadTileTail _ _ _ blockSize _ =>
      let partialCost := HardwareCost.seq
        { HardwareCost.zero with syncBarriers := 1, span := 1 }
        (HardwareCost.seq
          (HardwareCost.repeatN blockSize
            { HardwareCost.zero with hbmReadElems := 1, hbmTransactions := 1, span := 1 })
          { HardwareCost.zero with syncBarriers := 1, span := 1 })
      let fastCost : HardwareCost :=
        { HardwareCost.zero with hbmReadElems := blockSize, hbmTransactions := 1, span := 1 }
      HardwareCost.maxCost (HardwareCost.maxCost partialCost fastCost) HardwareCost.zero
  | .storeTileTail _ _ _ blockSize =>
      let partialCost := HardwareCost.seq
        { HardwareCost.zero with syncBarriers := 1, span := 1 }
        (HardwareCost.repeatN blockSize
          { HardwareCost.zero with hbmWriteElems := 1, hbmTransactions := 1, span := 1 })
      let fastCost : HardwareCost :=
        { HardwareCost.zero with hbmWriteElems := blockSize, hbmTransactions := 1, span := 1 }
      HardwareCost.maxCost (HardwareCost.maxCost partialCost fastCost) HardwareCost.zero
  | .tileZero _ => HardwareCost.zero
  | .stageToSmem smemId _ _ _ =>
      let r := (lookupSmemTile smems smemId).bankReplays
      { HardwareCost.zero with smemExtraReplays := r, span := 1 + r }
  | .loadFromSmem _ smemId _ width _ =>
      let spec := lookupSmemTile smems smemId
      let r := spec.bankReplays
      if spec.usesMatrixFragLayout width then
        let frags := spec.loadFragCount width
        { HardwareCost.zero with smemExtraReplays := r * frags, span := frags * (1 + r) }
      else
        { HardwareCost.zero with smemExtraReplays := r, span := 1 + r }
  | .tileMap _ _ _ flopsPerLane =>
      { HardwareCost.zero with flops := 64 * flopsPerLane, span := 1 }
  | .tileMapElem dst _ _ _ flopsPerElem =>
      { HardwareCost.zero with flops := dst.dwords * (64 * flopsPerElem), span := dst.dwords }
  | .tileRowReduce16 dst _ flopsPerElem =>
      { HardwareCost.zero with flops := dst.dwords * 4 * (64 * flopsPerElem), span := dst.dwords * 8 }
  | .tilePackBf16ToSmem smemId _ _ =>
      let r := (lookupSmemTile smems smemId).bankReplays
      { HardwareCost.zero with smemExtraReplays := 8 * r, span := 8 * (1 + r) }
  | .tileContract _ _ _ _ kind =>
      match kind with
      | .mfmaBf16 m n k _ | .wmmaBf16 m n k _ =>
          { HardwareCost.zero with flops := 2 * m * n * k, span := 1 }
  | .tileReduce _ _ _ flopsPerLane stages =>
      let stg := max 1 stages
      { HardwareCost.zero with
        flops := stg * (64 * flopsPerLane)
        syncBarriers := 1 + stg * 2
        span := 1 + stg * 3 }
  | .tileScan _ _ _ flopsPerLane stages =>
      let stg := max 1 stages
      { HardwareCost.zero with
        flops := stg * (64 * flopsPerLane)
        syncBarriers := 1 + stg * 2
        span := 1 + stg * 3 }
  | .syncThreads =>
      { HardwareCost.zero with syncBarriers := 1, span := 1 }
  | .loadRows _ _ _ elems =>
      { HardwareCost.zero with hbmReadElems := elems, hbmTransactions := elems, span := elems }
  | .storeRows _ _ _ elems =>
      { HardwareCost.zero with hbmWriteElems := elems, hbmTransactions := elems, span := elems }

/-- Total `HardwareCost` of an `HKernel`. -/
def hKernelCost (hk : HKernel) (env : String → Nat) : HardwareCost :=
  hStmtCost env hk.smemTiles hk.body

/-- Roofline arithmetic intensity (FLOPs per HBM byte transferred) of an `HKernel`. -/
noncomputable def hKernelAI (hk : HKernel) (env : String → Nat) (elemBytes : Nat) : ℝ :=
  arithmeticIntensity (hKernelCost hk env) elemBytes

/-- Compute-boundness predicate at Roofline ridge point `ridge`. -/
def HIsComputeBound (hk : HKernel) (env : String → Nat) (elemBytes : Nat) (ridge : ℝ) : Prop :=
  ridge ≤ hKernelAI hk env elemBytes

end OpLean.High
