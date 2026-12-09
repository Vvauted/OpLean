/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.GemmAblationDefs

/-!
# Schedule Candidates of the Hoisted 128x128 GEMMs (`OpLean.High.SchedCands`)

The Track C generator (`~/frontier/trackC/lean/Variants2.lean`) and the RL action space
(`~/expansion/rl/lean/RLCert.lean`), verbatim:

* `mk1Deep name gpos spA spB`: kernel C (1-deep prefetch) with the two global loads inserted at
  position `gpos` and the two LDS stage stores at `spA`/`spB` of the 14-statement compute list
  of both half bodies (`mk1Deep _ 0 4 4` is kernel C);
* `mk2Deep name gpos spA spB`: kernel D (2-deep prefetch), same knobs (`mk2Deep _ 0 10 10` is D);
* `mkPerm name p0 p1`: kernel C with the 18 atoms of the two half bodies in the orders
  `p0`/`p1` (atom ids: 0..13 compute list, 14/15 global loads A/B, 16/17 stage stores A/B).
-/

@[expose] public section

namespace OpLean.High.SchedCands

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples

/-- Right-nested sequence; last element stands alone (matches the hand-written kernels). -/
def seqL : List HStmt → HStmt
  | [] => .skip
  | [s] => s
  | s :: r => .seq s (seqL r)

/-- Insert `xs` after the first `k` elements of `l`. -/
def insertAt (l xs : List HStmt) (k : Nat) : List HStmt := l.take k ++ xs ++ l.drop k

/-- 1-deep half body. `gpos` = position of the two global loads, `spA`/`spB` = positions of the
two LDS stage stores, all counted in the 15-element compute list below (0 = before first frag
load). The original kernel C is gpos=0, spA=spB=4. -/
def body1g (gA gB sA sB fA0 fB0 fA1 fB1 a00 a01 a02 a03 a10 a11 a12 a13 : TileReg)
    (iterBias sc sl gpos spA spB : Nat) : HStmt :=
  let comp : List HStmt :=
    [ .loadFromSmem fA0 0 sc .b128 (.waveRow 1 2 0)
    , .loadFromSmem fB0 1 sc .b128 (.waveCol 1 4 0)
    , .loadFromSmem fA1 0 sc .b128 (.waveRow 1 2 1)
    , .loadFromSmem fB1 1 sc .b128 (.waveCol 1 4 1)
    , .tileContract a00 fA0 fB0 a00 (.wmmaBf16 16 16 16)
    , .tileContract a10 fA1 fB0 a10 (.wmmaBf16 16 16 16)
    , .loadFromSmem fB0 1 sc .b128 (.waveCol 1 4 2)
    , .tileContract a01 fA0 fB1 a01 (.wmmaBf16 16 16 16)
    , .tileContract a11 fA1 fB1 a11 (.wmmaBf16 16 16 16)
    , .loadFromSmem fB1 1 sc .b128 (.waveCol 1 4 3)
    , .tileContract a02 fA0 fB0 a02 (.wmmaBf16 16 16 16)
    , .tileContract a12 fA1 fB0 a12 (.wmmaBf16 16 16 16)
    , .tileContract a03 fA0 fB1 a03 (.wmmaBf16 16 16 16)
    , .tileContract a13 fA1 fB1 a13 (.wmmaBf16 16 16 16) ]
  let gl : List HStmt :=
    [ .loadMatrixTile gA 0 0 0 2 iterBias true 256 16 .b128 mw128LayoutAB
    , .loadMatrixTile gB 1 0 0 2 iterBias false 256 16 .b128 mw128LayoutAB ]
  let stA : HStmt := .stageToSmem 0 sA sl .b128
  let stB : HStmt := .stageToSmem 1 sB sl .b128
  -- insert stores (B first so that indices refer to the original list when spA ≤ spB)
  let c1 := insertAt comp [stB] spB
  let c2 := insertAt c1 [stA] spA
  let c3 := insertAt c2 gl gpos
  seqL (c3 ++ [.syncThreads])

def body1 (gA gB fA0 fB0 fA1 fB1 a00 a01 a02 a03 a10 a11 a12 a13 : TileReg)
    (iterBias sc sl gpos spA spB : Nat) : HStmt :=
  body1g gA gB gA gB fA0 fB0 fA1 fB1 a00 a01 a02 a03 a10 a11 a12 a13 iterBias sc sl gpos spA spB

def hoistSpec : MatrixAddrHoistSpec :=
  { ctaTileWaves := 8, ldParamId := 0, waveRowColShift := 1, waveRowStride := 2,
    waveColMask := 1, waveColStride := 4 }

def stores : List HStmt :=
  [ .storeMatrixTile (.acc 0 8) 2 1 32 32 .b32 (mw128FastLayoutC 0 0)
  , .storeMatrixTile (.acc 1 8) 2 1 32 32 .b32 (mw128FastLayoutC 0 1)
  , .storeMatrixTile (.acc 2 8) 2 1 32 32 .b32 (mw128FastLayoutC 0 2)
  , .storeMatrixTile (.acc 3 8) 2 1 32 32 .b32 (mw128FastLayoutC 0 3)
  , .storeMatrixTile (.acc 4 8) 2 1 32 32 .b32 (mw128FastLayoutC 1 0)
  , .storeMatrixTile (.acc 5 8) 2 1 32 32 .b32 (mw128FastLayoutC 1 1)
  , .storeMatrixTile (.acc 6 8) 2 1 32 32 .b32 (mw128FastLayoutC 1 2)
  , .storeMatrixTile (.acc 7 8) 2 1 32 32 .b32 (mw128FastLayoutC 1 3) ]

def mk1Deep (name : String) (gpos spA spB : Nat) : HKernel where
  name := name
  arch := "gfx1100"
  dimParams := ["MT", "NT", "K", "N", "KH"]
  blockDim := (256, 1, 1)
  minWaves := 12
  tensors :=
    [ { name := "A", dims := [.param "MT", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "B", dims := [.param "N", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "C", dims := [.param "MT", .param "N"], strides := [.param "N", .const 1],
        elemBytes := 4, readOnly := false } ]
  u32Params := ["K", "N", "KH"]
  smemTiles := multiWaveSmemTiles128
  hoistMatrixAddrs := some hoistSpec
  body :=
    let gA0 : TileReg := .vec 0 4
    let gB0 : TileReg := .vec 1 4
    let gA1 : TileReg := .vec 26 4
    let gB1 : TileReg := .vec 27 4
    let fA0 : TileReg := .vec 18 8
    let fA1 : TileReg := .vec 20 8
    let fB0 : TileReg := .vec 22 8
    let fB1 : TileReg := .vec 24 8
    let a (i : Nat) : TileReg := .acc i 8
    .parGrid "mw128_ablation_grid" [.param "MT", .param "NT"] 8 <|
      seqL ((List.range 8).map (fun i => HStmt.tileZero (a i)) ++
        [ .pipelinedLoop "k" 0 (.param "KH")
            (.seq (.loadMatrixTile gA0 0 0 0 0 0 true 256 16 .b128 mw128LayoutAB)
            (.seq (.loadMatrixTile gB0 1 0 0 0 0 false 256 16 .b128 mw128LayoutAB)
            (.seq (.stageToSmem 0 gA0 0 .b128)
            (.seq (.stageToSmem 1 gB0 0 .b128)
              .syncThreads))))
            (body1 gA1 gB1 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7)
              1 0 1 gpos spA spB)
            (body1 gA0 gB0 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7)
              2 1 0 gpos spA spB)
            (mw128FastComputeStage 0 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7))
        ] ++ stores)


/-- 2-deep (GemmFast-style) kernel with parametric positions in both half bodies. sp=10 is D. -/
def mk2Deep (name : String) (gpos spA spB : Nat) : HKernel where
  name := name
  arch := "gfx1100"
  dimParams := ["MT", "NT", "K", "N", "KH"]
  blockDim := (256, 1, 1)
  minWaves := 12
  tensors :=
    [ { name := "A", dims := [.param "MT", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "B", dims := [.param "N", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "C", dims := [.param "MT", .param "N"], strides := [.param "N", .const 1],
        elemBytes := 4, readOnly := false } ]
  u32Params := ["K", "N", "KH"]
  smemTiles := multiWaveSmemTiles128
  hoistMatrixAddrs := some hoistSpec
  body :=
    let gA0 : TileReg := .vec 0 4
    let gB0 : TileReg := .vec 1 4
    let gA1 : TileReg := .vec 26 4
    let gB1 : TileReg := .vec 27 4
    let fA0 : TileReg := .vec 18 8
    let fA1 : TileReg := .vec 20 8
    let fB0 : TileReg := .vec 22 8
    let fB1 : TileReg := .vec 24 8
    let a (i : Nat) : TileReg := .acc i 8
    .parGrid "mw128_fast_wmma_gemm_grid" [.param "MT", .param "NT"] 8 <|
      seqL ((List.range 8).map (fun i => HStmt.tileZero (a i)) ++
        [ .pipelinedLoop "k" 0 (.param "KH")
            (.seq (.loadMatrixTile gA0 0 0 0 0 0 true 256 16 .b128 mw128LayoutAB)
            (.seq (.loadMatrixTile gB0 1 0 0 0 0 false 256 16 .b128 mw128LayoutAB)
            (.seq (.loadMatrixTile gA1 0 0 0 0 1 true 256 16 .b128 mw128LayoutAB)
            (.seq (.loadMatrixTile gB1 1 0 0 0 1 false 256 16 .b128 mw128LayoutAB)
            (.seq (.stageToSmem 0 gA0 0 .b128)
            (.seq (.stageToSmem 1 gB0 0 .b128)
              .syncThreads))))))
            (body1g gA0 gB0 gA1 gB1 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7)
              2 0 1 gpos spA spB)
            (body1g gA1 gB1 gA0 gB0 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7)
              3 1 0 gpos spA spB)
            (.seq (.loadFromSmem fA0 0 0 .b128 (.waveRow 1 2 0))
            (.seq (.loadFromSmem fB0 1 0 .b128 (.waveCol 1 4 0))
            (.seq (.loadFromSmem fA1 0 0 .b128 (.waveRow 1 2 1))
            (.seq (.loadFromSmem fB1 1 0 .b128 (.waveCol 1 4 1))
            (.seq (.tileContract (a 0) fA0 fB0 (a 0) (.wmmaBf16 16 16 16))
            (.seq (.tileContract (a 4) fA1 fB0 (a 4) (.wmmaBf16 16 16 16))
            (.seq (.loadFromSmem fB0 1 0 .b128 (.waveCol 1 4 2))
            (.seq (.tileContract (a 1) fA0 fB1 (a 1) (.wmmaBf16 16 16 16))
            (.seq (.tileContract (a 5) fA1 fB1 (a 5) (.wmmaBf16 16 16 16))
            (.seq (.loadFromSmem fB1 1 0 .b128 (.waveCol 1 4 3))
            (.seq (.stageToSmem 0 gA1 1 .b128)
            (.seq (.stageToSmem 1 gB1 1 .b128)
            (.seq (.tileContract (a 2) fA0 fB0 (a 2) (.wmmaBf16 16 16 16))
            (.seq (.tileContract (a 6) fA1 fB0 (a 6) (.wmmaBf16 16 16 16))
            (.seq (.tileContract (a 3) fA0 fB1 (a 3) (.wmmaBf16 16 16 16))
            (.seq (.tileContract (a 7) fA1 fB1 (a 7) (.wmmaBf16 16 16 16))
            (.seq .syncThreads
                  (mw128FastComputeStage 1 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7)))))))))))))))))))
        ] ++ stores)

def atoms1 (gA gB sA sB fA0 fB0 fA1 fB1 a00 a01 a02 a03 a10 a11 a12 a13 : TileReg)
    (iterBias sc sl : Nat) : List HStmt :=
  [ .loadFromSmem fA0 0 sc .b128 (.waveRow 1 2 0)
  , .loadFromSmem fB0 1 sc .b128 (.waveCol 1 4 0)
  , .loadFromSmem fA1 0 sc .b128 (.waveRow 1 2 1)
  , .loadFromSmem fB1 1 sc .b128 (.waveCol 1 4 1)
  , .tileContract a00 fA0 fB0 a00 (.wmmaBf16 16 16 16)
  , .tileContract a10 fA1 fB0 a10 (.wmmaBf16 16 16 16)
  , .loadFromSmem fB0 1 sc .b128 (.waveCol 1 4 2)
  , .tileContract a01 fA0 fB1 a01 (.wmmaBf16 16 16 16)
  , .tileContract a11 fA1 fB1 a11 (.wmmaBf16 16 16 16)
  , .loadFromSmem fB1 1 sc .b128 (.waveCol 1 4 3)
  , .tileContract a02 fA0 fB0 a02 (.wmmaBf16 16 16 16)
  , .tileContract a12 fA1 fB0 a12 (.wmmaBf16 16 16 16)
  , .tileContract a03 fA0 fB1 a03 (.wmmaBf16 16 16 16)
  , .tileContract a13 fA1 fB1 a13 (.wmmaBf16 16 16 16)
  , .loadMatrixTile gA 0 0 0 2 iterBias true 256 16 .b128 mw128LayoutAB
  , .loadMatrixTile gB 1 0 0 2 iterBias false 256 16 .b128 mw128LayoutAB
  , .stageToSmem 0 sA sl .b128
  , .stageToSmem 1 sB sl .b128 ]

def bodyP (gA gB fA0 fB0 fA1 fB1 a00 a01 a02 a03 a10 a11 a12 a13 : TileReg)
    (iterBias sc sl : Nat) (p : List Nat) : HStmt :=
  let ats := atoms1 gA gB gA gB fA0 fB0 fA1 fB1 a00 a01 a02 a03 a10 a11 a12 a13 iterBias sc sl
  seqL (p.filterMap (fun i => ats[i]?) ++ [.syncThreads])

def isPerm18 (p : List Nat) : Bool := p.length == 18 && (List.range 18).all p.contains

def mkPerm (name : String) (p0 p1 : List Nat) : HKernel :=
  let base := mk1Deep name 0 4 4
  let gA0 : TileReg := .vec 0 4
  let gB0 : TileReg := .vec 1 4
  let gA1 : TileReg := .vec 26 4
  let gB1 : TileReg := .vec 27 4
  let fA0 : TileReg := .vec 18 8
  let fA1 : TileReg := .vec 20 8
  let fB0 : TileReg := .vec 22 8
  let fB1 : TileReg := .vec 24 8
  let a (i : Nat) : TileReg := .acc i 8
  let body : HStmt :=
    .parGrid "mw128_ablation_grid" [.param "MT", .param "NT"] 8 <|
      seqL ((List.range 8).map (fun i => HStmt.tileZero (a i)) ++
        [ .pipelinedLoop "k" 0 (.param "KH")
            (.seq (.loadMatrixTile gA0 0 0 0 0 0 true 256 16 .b128 mw128LayoutAB)
            (.seq (.loadMatrixTile gB0 1 0 0 0 0 false 256 16 .b128 mw128LayoutAB)
            (.seq (.stageToSmem 0 gA0 0 .b128)
            (.seq (.stageToSmem 1 gB0 0 .b128)
              .syncThreads))))
            (bodyP gA1 gB1 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7) 1 0 1 p0)
            (bodyP gA0 gB0 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7) 2 1 0 p1)
            (mw128FastComputeStage 0 fA0 fB0 fA1 fB1 (a 0) (a 1) (a 2) (a 3) (a 4) (a 5) (a 6) (a 7))
        ] ++ stores)
  { base with body := body }


end OpLean.High.SchedCands
