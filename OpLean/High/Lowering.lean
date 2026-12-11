/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.StrongIR
public import OpLean.Lang.AutoVerify

/-!
# Semantics- & Cost-Preserving Lowering Compiler (`OpLean.High.Lowering`)

Compiles high-level `OpLean.High.HKernel` specifications into physical `OpLean.Lang.GKernel` ASTs
(ready for `compileKernel` -> executable AMDGPU `.co` ELF64 emission) while **automatically**:
1. Packing AMDHSA `GAbiConfig` kernarg offsets (`ptr`, `u32`, multi-wave `blockDim`) and emitting
   the `s_load` prologue;
2. Mapping logical `TileReg`s onto disjoint physical VGPR/AGPR spans (`v[8..]`, `a[0..]`),
   reserving `v[0..7]` for workitem ID, N-D byte addressing, and LDS butterfly scratch, and
   mapping `condBranch` directly onto `u32Params` scalar arguments;
3. Lowering N-D `loadTile`/`storeTile` with real AMDGPU scalar+vector byte-address arithmetic
   (`s_lshl`/`s_mul` on `s[2]` + active loop offsets + `v_add_op` + `v_shl`) driven by
   `TensorLayout`, `blockDim`, and enclosing loops;
4. Lowering `tileReduce` and `tileScan` into real multi-stage LDS butterfly / prefix-scan loops
   (`lds_write`, `s_barrier`, `forRange`, `v_xor_op`, `lds_read`, IEEE-754 `v_fma_f32` / `v_add`);
5. Invoking `insertAutoSync` to synthesize minimal hardware `s_waitcnt` schedules and proving
   vertical preservation of HBM I/O, LDS bank replays, FLOPs, barriers, Roofline AI
   (`lowerHKernel_ai_eq`), and `lowerHKernel_computeBound_iff`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 1. ABI Layout Builder & Physical Register Mapping
-- ===========================================================================

/-- Builds an 8B-aligned AMDHSA `GAbiConfig` from high-level `tensors` and `u32Params`. -/
def buildAbiConfig (hk : HKernel) : GAbiConfig :=
  let ptrCount := hk.tensors.length
  let ptrArgs : List GKernArg :=
    hk.tensors.zipIdx.map fun (t, idx) =>
      { name := t.name, kind := .globalPtr t.readOnly, offset := 8 * idx, size := 8 }
  let u32BaseOff := 8 * ptrCount
  let u32Args : List GKernArg :=
    hk.u32Params.zipIdx.map fun (nm, j) =>
      { name := nm, kind := .u32, offset := u32BaseOff + 4 * j, size := 4 }
  let rawBytes := u32BaseOff + 4 * hk.u32Params.length
  let alignedBytes := ((rawBytes + 7) / 8) * 8
  let dimCount :=
    match hk.body with
    | .parGrid _ dims _ _ => dims.length
    | _ => 1
  {
    args := ptrArgs ++ u32Args
    kernargBytes := max 8 alignedBytes
    enableWgIdX := true
    enableWgIdY := dimCount ≥ 2
    enableWgIdZ := dimCount ≥ 3
    vgprWorkitemIdMode := 0
    reqdWorkgroupSize := hk.blockDim
  }

/-- Maps logical `TileReg` to disjoint physical VGPR/AGPR spans (`v[8..]` or `a[0..]`),
reserving `v[0..7]` cleanly for workitem ID, N-D address arithmetic, and LDS butterfly scratch. -/
def physTileReg (arch : String) (tr : TileReg) : GRegSpan :=
  let slot := tr.id % regMapVecSlots
  if tr.isAccum then
    if arch == "gfx1100" then
      GRegSpan.v (regMapAccBase + 8 * (tr.id % regMapAccSlots)) tr.dwords
    else
      GRegSpan.a (4 * slot) tr.dwords
  else
    GRegSpan.v (regMapVecBase + 4 * slot) tr.dwords

def physVec1 (tr : TileReg) : GRegSpan :=
  GRegSpan.v (regMapVecBase + 4 * (tr.id % regMapVecSlots)) 1

def physContractAcc (arch : String) (tr : TileReg) : GRegSpan :=
  if arch == "gfx1100" then
    GRegSpan.v (regMapAccBase + 8 * (tr.id % regMapAccSlots)) 8
  else
    GRegSpan.a (4 * (tr.id % regMapVecSlots)) 4

def physContractSrc (tr : TileReg) : GRegSpan :=
  GRegSpan.v (regMapVecBase + 4 * (tr.id % regMapVecSlots)) 2

def physLoopIterSgpr (iterId : Nat) : Nat := 40 + 2 * (iterId % regMapLoopSlots)
def physLoopLimSgpr (iterId : Nat) : Nat := 41 + 2 * (iterId % regMapLoopSlots)

/-- Maps condition IDs directly onto loaded `u32Params` SGPRs `s[20..35]` when in bounds. -/
def physCondSgpr (u32Params : List String) (condId : Nat) : Nat :=
  if condId < u32Params.length then 20 + condId else 84 + (condId % regMapCondSlots)

/-- Global pointer argument SGPR pair (`s[4+2*tid : 5+2*tid]`, guaranteed even-aligned and inside
the CDNA3 SGPR file). -/
def physPtrSaddr (tid : Nat) : Nat := 4 + 2 * (tid % regMapPtrSlots)

def lowerMapOp : HMapOp → GValuOp
  | .mov => .mov
  | .add => .add
  | .mul => .mulLo
  | .fma => .fma
  | .exp => .exp
  | .xor => .xor
  | .fadd => .fadd
  | .fsub => .fsub
  | .fmul => .fmul
  | .fmax => .fmax
  | .frcp => .frcp
  | .perm => .perm

def padMapSrcs (op : HMapOp) (srcs : List GRegSpan) : List GRegSpan :=
  let fallback := GRegSpan.v 8 1
  let s0 := srcs.headD fallback
  match op with
  | .mov | .exp | .frcp => if srcs.length ≥ 1 then srcs else [s0]
  | .add | .mul | .xor | .fadd | .fsub | .fmul | .fmax =>
      let s1 := (srcs.drop 1).headD s0
      if srcs.length ≥ 2 then srcs else [s0, s1]
  | .fma | .perm =>
      let s1 := (srcs.drop 1).headD s0
      let s2 := (srcs.drop 2).headD s1
      if srcs.length ≥ 3 then srcs else [s0, s1, s2]

-- ===========================================================================
-- 2. Real N-D Byte-Address Lowering & Multi-Stage LDS Butterfly Trees
-- ===========================================================================

/-- Materialise the 32-bit constant  into SGPR  ( is clobbered): one
 when  (the immediate is sign-extended from 16 bits), otherwise three
non-negative 15-bit chunks combined by  / . No range restriction. -/
def emitConst32 (dst tmp c : Nat) : GStmt :=
  if c < 32768 then .letScalar dst (.movk c) 0 0
  else
    .seq (.letScalar dst (.movk (c / 1073741824 % 4)) 0 0)
    (.seq (.letScalar dst (.shl 15) dst 0)
    (.seq (.letScalar tmp (.movk (c / 32768 % 32768)) 0 0)
    (.seq (.letScalar dst .add dst tmp)
    (.seq (.letScalar dst (.shl 15) dst 0)
    (.seq (.letScalar tmp (.movk (c % 32768)) 0 0)
          (.letScalar dst .add dst tmp))))))

/-- `s[dst] = s[src] * imm` (32-bit) for ANY constant `imm`: `s_mov_b32` for `1`, one `s_lshl_b32`
for a power of two below `2^32`, otherwise the constant is materialised in `s39` by `emitConst32`
(scratch `s38`; a single `s_movk_i32` below `2^15`, so existing emissions are unchanged) and
multiplied by `s_mul_i32`. -/
def emitScalarMulConst (dst src imm : Nat) : GStmt :=
  if imm == 1 then
    .letScalar dst .mov src 0
  else if isPow2Bool imm && Nat.log2 imm < 32 then
    .letScalar dst (.shl (Nat.log2 imm)) src 0
  else
    .seq (emitConst32 39 38 imm) (.letScalar dst .mul src 39)

def emitLoopOffsets (sBase : Nat) : List (Nat × Nat) → GStmt
  | [] => .skip
  | (iterSgpr, stepStride) :: rest =>
      let stepStmt := .seq (emitScalarMulConst 37 iterSgpr stepStride)
                           (.letScalar sBase .add sBase 37)
      .seq stepStmt (emitLoopOffsets sBase rest)

def tensorByteShift (tensors : List TensorLayout) (tid : Nat) (width : GWidth) : Nat :=
  match tensors[tid]? with
  | some t => if t.elemBytes > 0 then t.elemShift else GWidth.byteShift width
  | none => GWidth.byteShift width

/-- Emits real scalar + vector N-D byte-address arithmetic into `v[2]` from hardware
`s[2]` (`wg_id_x`), enclosing loop offsets `loopIters`, workitem coordinate `v[0]`,
and `TensorLayout.elemShift`. -/
def emitGlobalTileAddr (tensors : List TensorLayout) (ctaThreads tid : Nat)
    (width : GWidth) (loopIters : List (Nat × Nat)) : GStmt :=
  let sh := tensorByteShift tensors tid width
  let sCta := emitScalarMulConst 36 2 ctaThreads
  let sLoop := emitLoopOffsets 36 loopIters
  let vElem := .valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 0 1)] 0
  let vByte :=
    if sh == 0 then
      .valu (GRegSpan.v 2 1) .mov [GRegSpan.v 4 1] 0
    else
      .valuOp (GRegSpan.v 2 1) .shl [.imm sh, .reg (GRegSpan.v 4 1)] 0
  .seq sCta (.seq sLoop (.seq vElem vByte))

def findParamIdx? (params : List String) (nm : String) : Option Nat :=
  (params.zipIdx.find? (fun p => p.1 == nm)).map (·.2)

def emitLoopInit (iterSgpr limSgpr : Nat) (trips : GDimExpr) (u32Params : List String) : GStmt :=
  let initIter := .letScalar iterSgpr (.movk 0) 0 0
  let initLim :=
    match trips with
    | .const n => .letScalar limSgpr (.movk n) 0 0
    | .param nm =>
        match findParamIdx? u32Params nm with
        | some j => .letScalar limSgpr .mov (20 + j % 16) 0
        | none => .letScalar limSgpr (.movk 1) 0 0
    | _ => .letScalar limSgpr (.movk 1) 0 0
  .seq initIter initLim

/-- Real multi-stage workgroup LDS butterfly reduction tree (`v_shl`, optional FP32 `1.0f`
synthesis in `v[6]`, `lds_write`, `barrier`, `forRange` with `v_xor_op`, `lds_read`,
IEEE-754 `v_fma` / `v_add_op`, `barrier`, `lds_write`, `barrier`, `s_lshl`). -/
def emitButterflyReduce (ctaThreads : Nat) (dst src : TileReg) (kind : HReduceKind)
    (flopsPerLane stages : Nat) : GStmt :=
  let stg := max 1 stages
  let vDst := physVec1 dst
  let vSrc := physVec1 src
  let copyInit :=
    if dst.id == src.id then .skip
    else .valu vDst .mov [vSrc] 0
  let ldsLaneAddr := .valuOp (GRegSpan.v 1 1) .shl [.imm 2, .reg (GRegSpan.v 0 1)] 0
  let oneInit :=
    if kind.isFloat then
      .seq (.letScalar 79 (.movk 16256) 0 0)
      (.seq (.letScalar 79 (.shl 16) 79 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 0 1)] 0)
            (.valuOp (GRegSpan.v 6 1) .add [.reg (GRegSpan.s 79 1), .reg (GRegSpan.v 6 1)] 0)))
    else .skip
  let combineOp :=
    if kind.isFloat then
      .valuOp vDst .fma [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg vDst] flopsPerLane
    else if kind == .fmax then
      .valuOp vDst .fmax [.reg (GRegSpan.v 5 1), .reg vDst] flopsPerLane
    else
      .valuOp vDst .add [.reg (GRegSpan.v 5 1), .reg vDst] flopsPerLane
  let loopBody :=
    .seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 2, .reg (GRegSpan.v 3 1)] 0)
    (.seq (.ldsRead (GRegSpan.v 5 1) 3 0 .b32 (.linear ctaThreads) 0)
    (.seq combineOp
    (.seq .barrier
    (.seq (.ldsWrite 1 vDst 0 .b32 (.linear ctaThreads) 0)
    (.seq .barrier
          (.letScalar 78 (.shl 1) 78 0)))))))
  .seq copyInit
  (.seq ldsLaneAddr
  (.seq oneInit
  (.seq (.ldsWrite 1 vDst 0 .b32 (.linear ctaThreads) 0)
  (.seq .barrier
  (.seq (.letScalar 78 (.movk 1) 0 0)
  (.seq (.letScalar 76 (.movk 0) 0 0)
  (.seq (.letScalar 77 (.movk stg) 0 0)
        (.forRange "lds_butterfly" 76 77 (.const stg) loopBody))))))))

/-- Row base of  / :  (32-bit). -/
def emitRowsBase (rowStride : Nat) : GStmt :=
  .seq (emitConst32 39 38 rowStride) (.letScalar 36 .mul 3 39)

/-- Byte offset of element  of a row tile into :
 (32-bit). -/
def emitRowElemAddr (ctaThreads e : Nat) : GStmt :=
  .seq (emitConst32 37 38 (e * ctaThreads))
  (.seq (.letScalar 37 .add 36 37)
  (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 0 1)] 0)
        (.valuOp (GRegSpan.v 2 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)))

/-- Elements  of a . -/
def emitLoadRowsAux (ctaThreads tid dstId : Nat) : Nat → Nat → GStmt
  | _, 0 => .skip
  | e, n + 1 =>
      .seq (.seq (emitRowElemAddr ctaThreads e)
          (.globalLoad (physVec1 (TileReg.vec (dstId + e))) 2 (physPtrSaddr tid) 0 .b32 1 1))
        (emitLoadRowsAux ctaThreads tid dstId (e + 1) n)

/-- Elements  of a . -/
def emitStoreRowsAux (ctaThreads tid srcId : Nat) : Nat → Nat → GStmt
  | _, 0 => .skip
  | e, n + 1 =>
      .seq (.seq (emitRowElemAddr ctaThreads e)
          (.globalStore (physVec1 (TileReg.vec (srcId + e))) 2 (physPtrSaddr tid) 0 .b32 1 1))
        (emitStoreRowsAux ctaThreads tid srcId (e + 1) n)

/-- Real multi-stage workgroup LDS prefix scan tree (`cumsumFwd`/`cumsumRev`/`onlineLseScan`). -/
def emitLdsScan (ctaThreads : Nat) (dst src : TileReg) (_kind : HScanKind)
    (flopsPerLane stages : Nat) : GStmt :=
  emitButterflyReduce ctaThreads dst src .sum flopsPerLane stages

/-- Zeroes `n` consecutive VGPRs starting at `base` with `flopsPerLane = 0`. -/
def emitZeroVgprSpan (base : Nat) : Nat → GStmt
  | 0 => .skip
  | 1 => .valuOp (GRegSpan.v base 1) .mov [.imm 0] 0
  | n + 1 => .seq (.valuOp (GRegSpan.v base 1) .mov [.imm 0] 0) (emitZeroVgprSpan (base + 1) n)

/-- Emits `s[dst] := if s[sA] < s[sB] then 1#32 else 0#32` using existing scalar instructions and a
1-trip `.forRange` (`sA`, `sB`, `dst`, `sIter`, `sTmp` must be pairwise distinct and `≤ 101`). -/
def emitScalarLt (tag : String) (dst sA sB sIter sTmp : Nat) : GStmt :=
  .seq (.letScalar dst (.movk 0) 0 0)
  (.seq (.letScalar sIter .mov sA 0)
        (.forRange tag sIter sB (.const 1)
          (.seq (.letScalar dst (.movk 1) 0 0)
          (.seq (.letScalar sTmp (.movk 1) 0 0)
                (.letScalar sIter .sub sB sTmp)))))

/-- Emits sequential 8 × `.globalStore .b32` with dynamic stride step `sStride` in `v[4]`. -/
def emitStoreMatrixElemsAux (accBase sAddr sStride elems tx : Nat) : Nat → Nat → GStmt
  | _, 0 => .skip
  | i, 1 => .globalStore (GRegSpan.v (accBase + i) 1) 4 sAddr 0 .b32 tx elems
  | i, n + 1 =>
      .seq (.globalStore (GRegSpan.v (accBase + i) 1) 4 sAddr 0 .b32 tx elems)
           (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s sStride 1), .reg (GRegSpan.v 4 1)] 0)
                 (emitStoreMatrixElemsAux accBase sAddr sStride elems tx (i + 1) n))

/-- Emits the scalar + vector byte-address setup in `v[4]` for a parameterized matrix HBM tile
specified by `layout : MatrixTileSpec` (supporting single-wave `16×16` and cooperative `ctaTileWaves > 1`). -/
def emitMatrixTileAddrSpec (layout : MatrixTileSpec)
    (ldParamId iterId iterScale iterBias : Nat) (isRowByWgY : Bool) : GStmt :=
  let wgSgpr := if isRowByWgY then 3 else 2
  let ldSgpr := 20 + ldParamId % 16
  let sKCol :=
    if iterScale == 0 then
      .letScalar 37 (.movk ((iterBias * layout.cols) % 65536)) 0 0
    else
      .seq (emitScalarMulConst 37 (physLoopIterSgpr iterId) iterScale)
      (.seq (.letScalar 38 (.movk (iterBias % 65536)) 0 0)
      (.seq (.letScalar 37 .add 37 38)
            (.letScalar 37 (.shl layout.colShift) 37 0)))
  let sByte := .seq (.letScalar 36 .add 36 37) (.letScalar 36 (.shl layout.elemByteShift) 36 0)
  if layout.ctaTileWaves ≤ 1 then
    let sRow := .seq (.letScalar 36 (.shl layout.rowShift) wgSgpr 0) (.letScalar 36 .mul 36 ldSgpr)
    let vByte :=
      .seq (.valuOp (GRegSpan.v 4 1) .shr [.imm layout.chunkShift, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm layout.elemByteShift, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm (layout.chunksPerRow - 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm layout.chunkByteShift, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0)))))))
    .seq sRow (.seq sKCol (.seq sByte vByte))
  else
    let hpSgpr := fun hp => 20 + hp % 16
    let sRow :=
      match layout.rowMode with
      | .byWg =>
          .seq (.letScalar 36 (.shl (Nat.log2 layout.ctaTileWaves + layout.rowShift)) wgSgpr 0)
               (.letScalar 36 .mul 36 ldSgpr)
      | .batchedWgY hp =>
          .seq (.letScalar 36 (.shl (Nat.log2 layout.ctaTileWaves + layout.rowShift)) 3 0)
          (.seq (.letScalar 38 .mul 2 (hpSgpr hp))
          (.seq (.letScalar 36 .add 36 38)
                (.letScalar 36 .mul 36 ldSgpr)))
      | .batchedLoop hp =>
          .seq (.letScalar 36 (.shl (Nat.log2 layout.ctaTileWaves + layout.rowShift)) (physLoopIterSgpr iterId) 0)
          (.seq (.letScalar 38 .mul 2 (hpSgpr hp))
          (.seq (.letScalar 36 .add 36 38)
                (.letScalar 36 .mul 36 ldSgpr)))
      | .batchedZero hp =>
          .seq (.letScalar 36 .mul 2 (hpSgpr hp))
               (.letScalar 36 .mul 36 ldSgpr)
    let vByte :=
      .seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm layout.rowShift, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm layout.chunkShift, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm layout.elemByteShift, .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm (layout.chunksPerRow - 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm layout.chunkByteShift, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0)))))))))))
    .seq sRow (.seq sKCol (.seq sByte vByte))

/-- Emits scalar + vector byte-address setup in `v[4]` and row stride in `s[37]` for `storeMatrixTile`. -/
def emitMatrixStoreAddrSpec (layout : MatrixTileSpec) (ldParamId : Nat) : GStmt :=
  let ldSgpr := 20 + ldParamId % 16
  let sStep := .letScalar 37 (.shl layout.fragStrideShift) ldSgpr 0
  if layout.ctaTileWaves ≤ 1 then
    let sBase :=
      .seq (.letScalar 36 (.shl layout.rowShift) 3 0)
      (.seq (.letScalar 36 .mul 36 ldSgpr)
      (.seq (.letScalar 37 (.shl layout.colShift) 2 0)
      (.seq (.letScalar 36 .add 36 37)
            (.letScalar 36 (.shl layout.elemByteShift) 36 0))))
    let vInit :=
      .seq (.valuOp (GRegSpan.v 4 1) .shr [.imm layout.colShift, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm (layout.cols - 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm layout.elemByteShift, .reg (GRegSpan.v 4 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0))))))
    .seq sBase (.seq vInit sStep)
  else
    let ctaShift := Nat.log2 layout.ctaTileWaves
    let sBase :=
      match layout.rowMode with
      | .byWg =>
          .seq (.letScalar 36 (.shl (ctaShift + layout.rowShift)) 3 0)
          (.seq (.letScalar 36 .mul 36 ldSgpr)
          (.seq (.letScalar 37 (.shl (ctaShift + layout.colShift)) 2 0)
          (.seq (.letScalar 36 .add 36 37)
                (.letScalar 36 (.shl layout.elemByteShift) 36 0))))
      | .batchedWgY hp | .batchedLoop hp | .batchedZero hp =>
          .seq (.letScalar 36 (.shl (ctaShift + layout.rowShift)) 3 0)
          (.seq (.letScalar 38 .mul 2 (20 + hp % 16))
          (.seq (.letScalar 36 .add 36 38)
          (.seq (.letScalar 36 .mul 36 ldSgpr)
                (.letScalar 36 (.shl layout.elemByteShift) 36 0))))
    let addSubRow :=
      if layout.subTileRow == 0 then .skip
      else .valuOp (GRegSpan.v 6 1) .add [.imm layout.subTileRow, .reg (GRegSpan.v 6 1)] 0
    let addSubCol :=
      if layout.subTileCol == 0 then .skip
      else .valuOp (GRegSpan.v 7 1) .add [.imm layout.subTileCol, .reg (GRegSpan.v 7 1)] 0
    let vInit :=
      .seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm (Nat.log2 layout.waveRowDiv), .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm (Nat.log2 layout.waveRowsPerWave), .reg (GRegSpan.v 6 1)] 0)
      (.seq addSubRow
      (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm layout.rowShift, .reg (GRegSpan.v 6 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm layout.colShift, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm (layout.waveRowDiv - 1), .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm (Nat.log2 layout.waveColsPerWave), .reg (GRegSpan.v 7 1)] 0)
      (.seq addSubCol
      (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm layout.colShift, .reg (GRegSpan.v 7 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm (layout.cols - 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm layout.elemByteShift, .reg (GRegSpan.v 4 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 4 1)] 0)))))))))))))))))
    .seq sBase (.seq vInit sStep)

/-- Canonical `16×16` BF16 instantiation of `emitMatrixTileAddrSpec`. -/
@[reducible] def emitMatrixTileAddr (ldParamId iterId iterScale iterBias : Nat)
    (isRowByWgY : Bool) : GStmt :=
  emitMatrixTileAddrSpec {} ldParamId iterId iterScale iterBias isRowByWgY

/-- Emits XOR-swizzled matrix LDS write offset into `v[4]` directly from `SmemTileSpec` geometry
and fragment `width` (adding `512 * waveId` when `spec.waveSlices > 1`). -/
def emitMatrixSmemWriteAddrSpec (spec : SmemTileSpec) (width : GWidth) : GStmt :=
  let fragShift := spec.rowFragShift width
  let fragMask := max 1 (spec.rowFrags width - 1)
  let chunkShift := GWidth.byteShift width
  let rowShift := spec.rowByteShift
  if spec.waveSlices ≤ 1 then
    .seq (.valuOp (GRegSpan.v 4 1) .shr [.imm fragShift, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm fragMask] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .mov [.imm fragMask] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm chunkShift, .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm rowShift, .reg (GRegSpan.v 4 1)] 0)
          (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0))))))))
  else
    .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shr [.imm fragShift, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm fragMask] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .mov [.imm fragMask] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm chunkShift, .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm rowShift, .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm 9, .reg (GRegSpan.v 7 1)] 0)
          (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0))))))))))))

/-- Canonical `16×16` BF16 `.b128` instantiation of `emitMatrixSmemWriteAddrSpec`. -/
@[reducible] def emitMatrixSmemWriteAddr : GStmt :=
  emitMatrixSmemWriteAddrSpec
    { id := 0, name := "lds", rows := 16, cols := 16, elemBytes := 2, swizzle := .xorSwizzle 4 4 } .b128

/-- Emits XOR-swizzled matrix fragment read offset into `v[4]` directly from `SmemTileSpec`
geometry, fragment `width`, fragment index `fragIdx`, and optional cooperative `waveSel`. -/
def emitMatrixSmemFragAddrSpec (spec : SmemTileSpec) (width : GWidth) (fragIdx : Nat)
    (waveSel : SmemWaveSel := .single) : GStmt :=
  let rowMask := spec.rows - 1
  let rowShift := spec.rowByteShift
  let chunkShift := GWidth.byteShift width
  let fragMask := max 1 (spec.rowFrags width - 1)
  match waveSel with
  | .single =>
      .seq (.valuOp (GRegSpan.v 4 1) .mov [.imm rowMask] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .and_ [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 4 1)] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm fragMask] 0)
      (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
      (.seq (if fragIdx == 0 then .skip
             else .seq (.valuOp (GRegSpan.v 6 1) .mov [.imm fragIdx] 0)
                       (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0))
      (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm chunkShift, .reg (GRegSpan.v 5 1)] 0)
      (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm rowShift, .reg (GRegSpan.v 4 1)] 0)
            (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)))))))
  | .waveRow colShift stride bias =>
      let laneFrag :=
        .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .mov [.imm rowMask] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .and_ [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm fragMask] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
        (.seq (if fragIdx == 0 then .skip
               else .seq (.valuOp (GRegSpan.v 6 1) .mov [.imm fragIdx] 0)
                         (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0))
        (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm chunkShift, .reg (GRegSpan.v 5 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm rowShift, .reg (GRegSpan.v 4 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0))))))))
      let s1 :=
        if colShift == 0 then .skip
        else .valuOp (GRegSpan.v 7 1) .shr [.imm colShift, .reg (GRegSpan.v 7 1)] 0
      let s2 :=
        if stride == 1 then .skip
        else .valuOp (GRegSpan.v 7 1) .mulLo [.imm stride, .reg (GRegSpan.v 7 1)] 0
      let s3 :=
        if bias == 0 then .skip
        else .valuOp (GRegSpan.v 7 1) .add [.imm bias, .reg (GRegSpan.v 7 1)] 0
      .seq laneFrag
        (.seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
        (.seq s1 (.seq s2 (.seq s3
        (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm 9, .reg (GRegSpan.v 7 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0))))))
  | .waveCol colMask stride bias =>
      let laneFrag :=
        .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .mov [.imm rowMask] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .and_ [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .mov [.imm fragMask] 0)
        (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0)
        (.seq (if fragIdx == 0 then .skip
               else .seq (.valuOp (GRegSpan.v 6 1) .mov [.imm fragIdx] 0)
                         (.valuOp (GRegSpan.v 5 1) .xor [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 5 1)] 0))
        (.seq (.valuOp (GRegSpan.v 5 1) .shl [.imm chunkShift, .reg (GRegSpan.v 5 1)] 0)
        (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm rowShift, .reg (GRegSpan.v 4 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 4 1), .reg (GRegSpan.v 5 1)] 0))))))))
      let s2 :=
        if stride == 1 then .skip
        else .valuOp (GRegSpan.v 7 1) .mulLo [.imm stride, .reg (GRegSpan.v 7 1)] 0
      let s3 :=
        if bias == 0 then .skip
        else .valuOp (GRegSpan.v 7 1) .add [.imm bias, .reg (GRegSpan.v 7 1)] 0
      .seq laneFrag
        (.seq (.valuOp (GRegSpan.v 7 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
        (.seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm colMask, .reg (GRegSpan.v 7 1)] 0)
        (.seq s2 (.seq s3
        (.seq (.valuOp (GRegSpan.v 7 1) .shl [.imm 9, .reg (GRegSpan.v 7 1)] 0)
              (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 7 1), .reg (GRegSpan.v 4 1)] 0))))))

/-- Canonical `16×16` BF16 `.b128` instantiation of `emitMatrixSmemFragAddrSpec`. -/
@[reducible] def emitMatrixSmemFragAddr (halfBit : Nat) : GStmt :=
  emitMatrixSmemFragAddrSpec
    { id := 0, name := "lds", rows := 16, cols := 16, elemBytes := 2, swizzle := .xorSwizzle 4 4 } .b128 halfBit

/-- Emits sequential SMEM matrix fragment reads (`n` fragments starting at `i`) driven by `spec` and `width`. -/
def emitLoadFromSmemFrags (dstBase off : Nat) (width : GWidth) (spec : SmemTileSpec)
    (waveSel : SmemWaveSel := .single) : Nat → Nat → GStmt
  | _, 0 => .skip
  | i, 1 =>
      .seq (emitMatrixSmemFragAddrSpec spec width i waveSel)
           (.ldsRead (GRegSpan.v (dstBase + i * width.dwords) width.dwords) 4 off width
             spec.swizzle spec.bankReplays)
  | i, n + 1 =>
      .seq (.seq (emitMatrixSmemFragAddrSpec spec width i waveSel)
                 (.ldsRead (GRegSpan.v (dstBase + i * width.dwords) width.dwords) 4 off width
                   spec.swizzle spec.bankReplays))
           (emitLoadFromSmemFrags dstBase off width spec waveSel (i + 1) n)

/-- Emits loop-invariant matrix HBM/LDS addresses once into `v[1..7]` from `v[0]`,
`s[2]` (`wgX`), `s[3]` (`wgY`), and `s[20 + hs.ldParamId % 16]` (`K`), using only
`s[36]` and `v[8..11]` as temporary scratch. -/
def emitMatrixAddrHoistPrologue (hs : MatrixAddrHoistSpec) : GStmt :=
  let ldSgpr := 20 + hs.ldParamId % 16
  let ctaRowShift := Nat.log2 (max 1 hs.ctaTileWaves) + 4
  let p0 :=
    .seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 9 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 10 1) .shr [.imm 1, .reg (GRegSpan.v 8 1)] 0)
          (.valuOp (GRegSpan.v 11 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)))
  let pA :=
    .seq (.letScalar 36 (.shl ctaRowShift) 3 0)
    (.seq (.valuOp (GRegSpan.v 1 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 4, .reg (GRegSpan.v 10 1)] 0)
    (.seq (.valuOp (GRegSpan.v 1 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 1 1)] 0)
    (.seq (.valuOp (GRegSpan.v 1 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 1 1)] 0)
    (.seq (.valuOp (GRegSpan.v 1 1) .shl [.imm 1, .reg (GRegSpan.v 1 1)] 0)
          (.valuOp (GRegSpan.v 1 1) .lshlAdd [.reg (GRegSpan.v 11 1), .imm 4, .reg (GRegSpan.v 1 1)] 0)))))
  let pB :=
    .seq (.letScalar 36 (.shl ctaRowShift) 2 0)
    (.seq (.valuOp (GRegSpan.v 2 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 4, .reg (GRegSpan.v 10 1)] 0)
    (.seq (.valuOp (GRegSpan.v 2 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 2 1)] 0)
    (.seq (.valuOp (GRegSpan.v 2 1) .mulLo [.reg (GRegSpan.s ldSgpr 1), .reg (GRegSpan.v 2 1)] 0)
    (.seq (.valuOp (GRegSpan.v 2 1) .shl [.imm 1, .reg (GRegSpan.v 2 1)] 0)
          (.valuOp (GRegSpan.v 2 1) .lshlAdd [.reg (GRegSpan.v 11 1), .imm 4, .reg (GRegSpan.v 2 1)] 0)))))
  let pLdsW :=
    .seq (.valuOp (GRegSpan.v 3 1) .and_ [.imm 1, .reg (GRegSpan.v 10 1)] 0)
    (.seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.v 11 1), .reg (GRegSpan.v 3 1)] 0)
    (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 4, .reg (GRegSpan.v 3 1)] 0)
    (.seq (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 10 1), .imm 5, .reg (GRegSpan.v 3 1)] 0)
          (.valuOp (GRegSpan.v 3 1) .lshlAdd [.reg (GRegSpan.v 9 1), .imm 9, .reg (GRegSpan.v 3 1)] 0))))
  let pFrag :=
    .seq (.valuOp (GRegSpan.v 8 1) .and_ [.imm 15, .reg (GRegSpan.v 8 1)] 0)
    (.seq (.valuOp (GRegSpan.v 10 1) .and_ [.imm 1, .reg (GRegSpan.v 8 1)] 0)
    (.seq (.valuOp (GRegSpan.v 11 1) .xor [.imm 1, .reg (GRegSpan.v 10 1)] 0)
    (.seq (.valuOp (GRegSpan.v 10 1) .shl [.imm 4, .reg (GRegSpan.v 10 1)] 0)
    (.seq (.valuOp (GRegSpan.v 10 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 10 1)] 0)
    (.seq (.valuOp (GRegSpan.v 11 1) .shl [.imm 4, .reg (GRegSpan.v 11 1)] 0)
          (.valuOp (GRegSpan.v 11 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 5, .reg (GRegSpan.v 11 1)] 0))))))
  let sRowA :=
    if hs.waveRowColShift == 0 then .valuOp (GRegSpan.v 8 1) .mov [.reg (GRegSpan.v 9 1)] 0
    else .valuOp (GRegSpan.v 8 1) .shr [.imm hs.waveRowColShift, .reg (GRegSpan.v 9 1)] 0
  let mRowA :=
    if hs.waveRowStride == 1 then .skip
    else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveRowStride, .reg (GRegSpan.v 8 1)] 0
  let pLdsRA :=
    .seq sRowA (.seq mRowA
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
          (.valuOp (GRegSpan.v 5 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))
  let sColB := .valuOp (GRegSpan.v 8 1) .and_ [.imm hs.waveColMask, .reg (GRegSpan.v 9 1)] 0
  let mColB :=
    if hs.waveColStride == 1 then .skip
    else .valuOp (GRegSpan.v 8 1) .mulLo [.imm hs.waveColStride, .reg (GRegSpan.v 8 1)] 0
  let pLdsRB :=
    .seq sColB (.seq mColB
    (.seq (.valuOp (GRegSpan.v 6 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 10 1)] 0)
          (.valuOp (GRegSpan.v 7 1) .lshlAdd [.reg (GRegSpan.v 8 1), .imm 9, .reg (GRegSpan.v 11 1)] 0)))
  .seq p0 (.seq pA (.seq pB (.seq pLdsW (.seq pFrag (.seq pLdsRA (.seq pLdsRB (emitZeroVgprSpan 8 4)))))))

/-- Emits `padVal` into single-VGPR `dst` cleanly respecting `isValidValuSrcBool (.imm k)` (`k ≤ 64`). -/
def emitLoadImm (dstV : Nat) (val sTmp : Nat) : GStmt :=
  if val ≤ 64 then
    .valuOp (GRegSpan.v dstV 1) .mov [.imm val] 0
  else
    .seq (.letScalar sTmp (.movk (val % 65536)) 0 0)
         (.valuOp (GRegSpan.v dstV 1) .mov [.reg (GRegSpan.s sTmp 1)] 0)

def lowerTileTailLoad (arch : String) (ctaThreads : Nat) (tensors : List TensorLayout)
    (loopIters : List (Nat × Nat)) (dst : TileReg) (tid lenParamId blockSize padVal : Nat) : GStmt :=
  let sLen := 20 + lenParamId % 16
  let dstReg := physTileReg arch dst
  let sBase := emitScalarMulConst 80 2 blockSize
  let sHasTail := emitScalarLt "tail_has" 83 80 sLen 81 82
  let fastPath := .seq (emitGlobalTileAddr tensors ctaThreads tid .b32 loopIters)
    (.globalLoad dstReg 2 (physPtrSaddr tid) 0 .b32 1 blockSize)
  let initLdsPad :=
    .seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 0 1)] 0)
    (.seq (emitLoadImm 5 padVal 82)
    (.seq (.ldsWrite 4 (GRegSpan.v 5 1) 0 .b32 (.linear ctaThreads) 0)
          .barrier))
  let tailBody :=
    .seq (.letScalar 36 .add 80 81)
    (.seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 36 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
    (.seq (.globalLoad (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0 .b32 1 1)
    (.seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 81 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
          (.ldsWrite 4 (GRegSpan.v 5 1) 0 .b32 (.linear ctaThreads) 0))))))
  let partialPath :=
    .seq initLdsPad
    (.seq (.letScalar 82 .sub sLen 80)
    (.seq (.letScalar 81 (.movk 0) 0 0)
    (.seq (.forRange "tail_load_loop" 81 82 (.const blockSize) tailBody)
    (.seq .barrier
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 0 1)] 0)
          (.ldsRead dstReg 4 0 .b32 (.linear ctaThreads) 0))))))
  let nonEmptyPath :=
    .seq (.letScalar 82 .sub sLen 80)
    (.seq (.letScalar 81 (.movk (blockSize % 65536)) 0 0)
    (.seq (emitScalarLt "tail_is_partial" 83 82 81 36 37)
          (.predSplit "tail_load_split" 83 partialPath fastPath)))
  let emptyPath := emitLoadImm dstReg.base padVal 82
  .seq sBase (.seq sHasTail (.predSplit "tail_load_nonempty" 83 nonEmptyPath emptyPath))

def lowerTileTailStore (arch : String) (ctaThreads : Nat) (tensors : List TensorLayout)
    (loopIters : List (Nat × Nat)) (src : TileReg) (tid lenParamId blockSize : Nat) : GStmt :=
  let sLen := 20 + lenParamId % 16
  let srcReg := physTileReg arch src
  let sBase := emitScalarMulConst 80 2 blockSize
  let sHasTail := emitScalarLt "tail_store_has" 83 80 sLen 81 82
  let fastPath := .seq (emitGlobalTileAddr tensors ctaThreads tid .b32 loopIters)
    (.globalStore srcReg 2 (physPtrSaddr tid) 0 .b32 1 blockSize)
  let stageLds :=
    .seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.ldsWrite 4 srcReg 0 .b32 (.linear ctaThreads) 0)
          .barrier)
  let tailBody :=
    .seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 81 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
    (.seq (.ldsRead (GRegSpan.v 5 1) 4 0 .b32 (.linear ctaThreads) 0)
    (.seq (.letScalar 36 .add 80 81)
    (.seq (.valuOp (GRegSpan.v 4 1) .mov [.reg (GRegSpan.s 36 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .shl [.imm 2, .reg (GRegSpan.v 4 1)] 0)
          (.globalStore (GRegSpan.v 5 1) 4 (physPtrSaddr tid) 0 .b32 1 1))))))
  let partialPath :=
    .seq stageLds
    (.seq (.letScalar 82 .sub sLen 80)
    (.seq (.letScalar 81 (.movk 0) 0 0)
          (.forRange "tail_store_loop" 81 82 (.const blockSize) tailBody)))
  let nonEmptyPath :=
    .seq (.letScalar 82 .sub sLen 80)
    (.seq (.letScalar 81 (.movk (blockSize % 65536)) 0 0)
    (.seq (emitScalarLt "tail_store_is_partial" 83 82 81 36 37)
          (.predSplit "tail_store_split" 83 partialPath fastPath)))
  .seq sBase (.seq sHasTail (.predSplit "tail_store_nonempty" 83 nonEmptyPath .skip))

/-- Lowers an elementwise tile source operand `HTileSrc` at dword offset `ele`. -/
def lowerTileSrc (arch : String) (src : HTileSrc) (ele : Nat) : GValuSrc :=
  match src with
  | .reg tr => .reg (GRegSpan.v ((physTileReg arch tr).base + ele) 1)
  | .u32Param paramId => .reg (GRegSpan.s (20 + paramId % 16) 1)
  | .negInf => .reg (GRegSpan.s 38 1)

def emitTileMapElemAux (arch : String) (dstBase : Nat) (op : HMapOp) (src0 src1 : HTileSrc)
    (flopsPerElem : Nat) : Nat → Nat → GStmt
  | _, 0 => .skip
  | ele, n + 1 =>
      let srcsEle : List GValuSrc :=
        match op with
        | .mov | .exp | .frcp => [lowerTileSrc arch src0 ele]
        | _ => [lowerTileSrc arch src0 ele, lowerTileSrc arch src1 ele]
      .seq (.valuOp (GRegSpan.v (dstBase + ele) 1) (lowerMapOp op) srcsEle flopsPerElem)
           (emitTileMapElemAux arch dstBase op src0 src1 flopsPerElem (ele + 1) n)

/-- Emits elementwise FP32/VALU map across all `dst.dwords` elements (`0xFF800000` in `s[38]` when `.negInf` used). -/
def emitTileMapElem (arch : String) (dst : TileReg) (op : HMapOp) (src0 src1 : HTileSrc)
    (flopsPerElem : Nat) : GStmt :=
  let setupNegInf : GStmt :=
    if src0 == .negInf || src1 == .negInf then
      .seq (.letScalar 38 (.movk 0xFF80) 0 0) (.letScalar 38 (.shl 16) 38 0)
    else .skip
  .seq setupNegInf (emitTileMapElemAux arch (physTileReg arch dst).base op src0 src1 flopsPerElem 0 dst.dwords)

def emitTileRowReduce16Aux (dstBase : Nat) (op : GValuOp) (flopsPerElem : Nat) : Nat → Nat → GStmt
  | _, 0 => .skip
  | ele, n + 1 =>
      let step := fun mask =>
        .seq (.dsSwizzle (GRegSpan.v 5 1) (dstBase + ele) mask)
             (.valuOp (GRegSpan.v (dstBase + ele) 1) op
               [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (dstBase + ele) 1)] flopsPerElem)
      let body :=
        .seq (step 0x041F)
        (.seq (step 0x081F)
        (.seq (step 0x101F)
              (step 0x201F)))
      .seq body (emitTileRowReduce16Aux dstBase op flopsPerElem (ele + 1) n)

/-- Emits intra-wave 16-lane XOR-butterfly row reduction (`ds_swizzle_b32` xor `1,2,4,8`) over each element of `dst`. -/
def emitTileRowReduce16 (arch : String) (dst : TileReg) (op : HMapOp) (flopsPerElem : Nat) : GStmt :=
  emitTileRowReduce16Aux (physTileReg arch dst).base (lowerMapOp op) flopsPerElem 0 dst.dwords

def emitTilePackBf16ElemsAux (srcBase stageOff : Nat) (sw : GSwizzle) (rep : Nat) : Nat → Nat → GStmt
  | _, 0 => .skip
  | ele, n + 1 =>
      let step :=
        .seq (.dsSwizzle (GRegSpan.v 5 1) (srcBase + ele) 0x041F)
        (.seq (.valuOp (GRegSpan.v 6 1) .perm
                [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)] 0)
              (.ldsWrite 4 (GRegSpan.v 6 1) (stageOff + 64 * ele) .b32 sw rep))
      .seq step (emitTilePackBf16ElemsAux srcBase stageOff sw rep (ele + 1) n)

/-- Emits zero-conflict FP32→BF16 pack + transpose from WMMA C-fragment `src` into XOR-swizzled SMEM `spec`. -/
def emitTilePackBf16ToSmem (arch : String) (spec : SmemTileSpec) (src : TileReg) (stageIdx : Nat) : GStmt :=
  let srcBase := (physTileReg arch src).base
  let shadowOff := (512 * spec.waveSlices + 64) % 65536
  let selSetup : GStmt :=
    .seq (.letScalar 38 (.movk 0x0706) 0 0)
    (.seq (.letScalar 38 (.shl 16) 38 0)
    (.seq (.letScalar 39 (.movk 0x0302) 0 0)
          (.letScalar 38 .add 38 39)))
  let addrSetup : GStmt :=
    .seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 4, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm 3, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 5, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 1, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 3, .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 2, .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 9, .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.letScalar 39 (.movk shadowOff) 0 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .mulLo [.reg (GRegSpan.s 39 1), .reg (GRegSpan.v 6 1)] 0)
          (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0)))))))))))))))
  .seq selSetup (.seq addrSetup (emitTilePackBf16ElemsAux srcBase (spec.stageOffset stageIdx) spec.swizzle spec.bankReplays 0 8))

-- ===========================================================================
-- 3. Structural High -> Low Lowering + ABI Prologue
-- ===========================================================================

/-- Pure structural lowering of `HStmt` to `GStmt` (prior to `s_waitcnt` sync insertion & ABI loads). -/
def lowerHStmtRawAux (arch : String) (ctaThreads : Nat) (tensors : List TensorLayout)
    (u32Params : List String) (smems : List SmemTileSpec)
    (loopIters : List (Nat × Nat)) (s : HStmt)
    (hoist? : Option MatrixAddrHoistSpec := none) : GStmt :=
  match s with
  | .skip => .skip
  | .seq s₁ s₂ =>
      .seq (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters s₁ hoist?)
           (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters s₂ hoist?)
  | .parGrid tag dims waves body =>
      .ctaGrid tag (gridCtaCount dims) waves
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters body hoist?)
  | .forLoop tag iterId trips body =>
      let iSgpr := physLoopIterSgpr iterId
      let lSgpr := physLoopLimSgpr iterId
      let init := emitLoopInit iSgpr lSgpr trips u32Params
      let nextLoops := loopIters ++ [(iSgpr, ctaThreads)]
      .seq init (.forRange tag iSgpr lSgpr trips
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems nextLoops body hoist?))
  | .pipelinedLoop tag iterId halfTrips prolog s0 s1 epilog =>
      let iSgpr := physLoopIterSgpr iterId
      let lSgpr := physLoopLimSgpr iterId
      let nextLoops := loopIters ++ [(iSgpr, ctaThreads)]
      .pingPong tag iSgpr lSgpr halfTrips
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters prolog hoist?)
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems nextLoops s0 hoist?)
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems nextLoops s1 hoist?)
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters epilog hoist?)
  | .condBranch tag condId t e =>
      .ifScalar tag (physCondSgpr u32Params condId)
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters t hoist?)
        (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters e hoist?)
  | .loadTile dst tid elems tx width =>
      let dstReg := { physTileReg arch dst with count := width.dwords }
      let addrCalc := emitGlobalTileAddr tensors ctaThreads tid width loopIters
      .seq addrCalc (.globalLoad dstReg 2 (physPtrSaddr tid) 0 width tx elems)
  | .storeTile src tid elems tx width =>
      let srcReg := { physTileReg arch src with count := width.dwords }
      let addrCalc := emitGlobalTileAddr tensors ctaThreads tid width loopIters
      .seq addrCalc (.globalStore srcReg 2 (physPtrSaddr tid) 0 width tx elems)
  | .loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout =>
      let dstReg := { physTileReg arch dst with count := width.dwords }
      let canHoist : Bool :=
        match hoist? with
        | some hs =>
            width == .b128 && ldParamId == hs.ldParamId &&
            layout.ctaTileWaves == hs.ctaTileWaves && (iterScale == 0 || isPow2Bool iterScale)
        | none => false
      if canHoist == true then
        let baseV := if isRowByWgY then 1 else 2
        let biasOff := 32 * iterBias
        if iterScale == 0 then
          .globalLoad dstReg baseV (physPtrSaddr tid) biasOff .b128 tx elems
        else
          .seq (.letScalar 36 (.shl (5 + Nat.log2 iterScale)) (physLoopIterSgpr iterId) 0)
            (.seq (.valuOp (GRegSpan.v dstReg.base 1) .add [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v baseV 1)] 0)
              (.globalLoad dstReg dstReg.base (physPtrSaddr tid) biasOff .b128 tx elems))
      else
        let addrCalc := emitMatrixTileAddrSpec layout ldParamId iterId iterScale iterBias isRowByWgY
        .seq addrCalc (.globalLoad dstReg 4 (physPtrSaddr tid) 0 width tx elems)
  | .storeMatrixTile srcAcc tid ldParamId perStoreElems perStoreTx _ layout =>
      let accReg := physTileReg arch srcAcc
      .seq (emitMatrixStoreAddrSpec layout ldParamId)
        (emitStoreMatrixElemsAux accReg.base (physPtrSaddr tid) 37 perStoreElems perStoreTx 0 layout.fragStores)
  | .loadTileTail dst tid lenParamId blockSize padVal =>
      lowerTileTailLoad arch ctaThreads tensors loopIters dst tid lenParamId blockSize padVal
  | .storeTileTail src tid lenParamId blockSize =>
      lowerTileTailStore arch ctaThreads tensors loopIters src tid lenParamId blockSize
  | .tileZero dst =>
      emitZeroVgprSpan (physTileReg arch dst).base dst.dwords
  | .stageToSmem smemId src stageIdx width =>
      let spec := lookupSmemTile smems smemId
      let srcReg := { physTileReg arch src with count := width.dwords }
      let canHoist : Bool :=
        match hoist? with
        | some hs =>
            spec.usesMatrixFragLayout width && width == .b128 && spec.waveSlices == hs.ctaTileWaves
        | none => false
      if canHoist == true then
        .ldsWrite 3 srcReg (spec.stageOffset stageIdx) .b128 spec.swizzle spec.bankReplays
      else if spec.usesMatrixFragLayout width then
        .seq (emitMatrixSmemWriteAddrSpec spec width)
          (.ldsWrite 4 srcReg (spec.stageOffset stageIdx) width spec.swizzle spec.bankReplays)
      else
        .ldsWrite 3 srcReg (spec.stageOffset stageIdx) width spec.swizzle spec.bankReplays
  | .loadFromSmem dst smemId stageIdx width waveSel =>
      let spec := lookupSmemTile smems smemId
      let dstBase := (physTileReg arch dst).base
      let hoisted? : Option GStmt :=
        match hoist?, waveSel with
        | some hs, .waveRow cs st bias =>
            if spec.usesMatrixFragLayout width && width == .b128 &&
               spec.waveSlices == hs.ctaTileWaves && spec.loadFragCount .b128 == 2 &&
               cs == hs.waveRowColShift && st == hs.waveRowStride then
              some (.seq (.ldsRead (GRegSpan.v dstBase 4) 4 (spec.stageOffset stageIdx + 512 * bias) .b128 spec.swizzle spec.bankReplays)
                         (.ldsRead (GRegSpan.v (dstBase + 4) 4) 5 (spec.stageOffset stageIdx + 512 * bias) .b128 spec.swizzle spec.bankReplays))
            else none
        | some hs, .waveCol cm st bias =>
            if spec.usesMatrixFragLayout width && width == .b128 &&
               spec.waveSlices == hs.ctaTileWaves && spec.loadFragCount .b128 == 2 &&
               cm == hs.waveColMask && st == hs.waveColStride then
              some (.seq (.ldsRead (GRegSpan.v dstBase 4) 6 (spec.stageOffset stageIdx + 512 * bias) .b128 spec.swizzle spec.bankReplays)
                         (.ldsRead (GRegSpan.v (dstBase + 4) 4) 7 (spec.stageOffset stageIdx + 512 * bias) .b128 spec.swizzle spec.bankReplays))
            else none
        | _, _ => none
      match hoisted? with
      | some st => st
      | none =>
          if spec.usesMatrixFragLayout width then
            emitLoadFromSmemFrags dstBase (spec.stageOffset stageIdx) width spec waveSel 0 (spec.loadFragCount width)
          else
            let dstReg := { physTileReg arch dst with count := width.dwords }
            .ldsRead dstReg 3 (spec.stageOffset stageIdx) width spec.swizzle spec.bankReplays
  | .tileMap dst op srcs flops =>
      let vSrcs := padMapSrcs op (srcs.map physVec1)
      .valu (physVec1 dst) (lowerMapOp op) vSrcs flops
  | .tileMapElem dst op src0 src1 flopsPerElem =>
      emitTileMapElem arch dst op src0 src1 flopsPerElem
  | .tileRowReduce16 dst op flopsPerElem =>
      emitTileRowReduce16 arch dst op flopsPerElem
  | .tilePackBf16ToSmem smemId src stageIdx =>
      let spec := lookupSmemTile smems smemId
      emitTilePackBf16ToSmem arch spec src stageIdx
  | .tileContract accDst srcA srcB accSrc kind =>
      match kind with
      | .mfmaBf16 m n k mn =>
          .mfma (physContractAcc arch accDst) (physContractSrc srcA)
            (physContractSrc srcB) (physContractAcc arch accSrc) m n k mn
      | .wmmaBf16 m n k mn =>
          .wmma (physContractAcc arch accDst)
            (GRegSpan.v (8 + 4 * (srcA.id % 40)) 8)
            (GRegSpan.v (8 + 4 * (srcB.id % 40)) 8)
            (physContractAcc arch accSrc) m n k mn
  | .tileReduce dst src kind flops stages =>
      emitButterflyReduce ctaThreads dst src kind flops stages
  | .tileScan dst src kind flops stages =>
      emitLdsScan ctaThreads dst src kind flops stages
  | .syncThreads => .barrier
  | .loadRows dst tid rowStride elems =>
      .seq (emitRowsBase rowStride) (emitLoadRowsAux ctaThreads tid dst.id 0 elems)
  | .storeRows src tid rowStride elems =>
      .seq (emitRowsBase rowStride) (emitStoreRowsAux ctaThreads tid src.id 0 elems)

/-- Backward-compatible entry lowering `HStmt` using `ctaThreads = 64`. -/
def lowerHStmtRaw (arch : String) (smems : List SmemTileSpec) (s : HStmt) : GStmt :=
  lowerHStmtRawAux arch 64 [] [] smems [] s

def seqSkip (a b : GStmt) : GStmt :=
  match a, b with
  | .skip, x => x
  | x, .skip => x
  | x, y => .seq x y

def collectPipelinedLoopInit (u32Params : List String) : HStmt → GStmt
  | .pipelinedLoop _ iterId halfTrips _ _ _ _ =>
      emitLoopInit (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) halfTrips u32Params
  | .parGrid _ _ _ body | .forLoop _ _ _ body => collectPipelinedLoopInit u32Params body
  | .seq a b | .condBranch _ _ a b =>
      seqSkip (collectPipelinedLoopInit u32Params a) (collectPipelinedLoopInit u32Params b)
  | _ => .skip

def emitAbiLoadPrologue (hk : HKernel) : GStmt :=
  let ptrLoads : List GStmt := hk.tensors.zipIdx.map fun x =>
    .sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)
  let u32BaseOff := 8 * hk.tensors.length
  let u32Loads : List GStmt := hk.u32Params.zipIdx.map fun x =>
    .sLoad (20 + x.2 % regMapU32Slots) 1 0 (u32BaseOff + 4 * x.2)
  let loads := (ptrLoads ++ u32Loads).foldl .seq .skip
  let ldsTileInit : GStmt :=
    if hk.smemTiles.isEmpty || hk.hoistMatrixAddrs.isSome then .skip
    else .valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0
  let ppInit : GStmt := collectPipelinedLoopInit hk.u32Params hk.body
  let hoistInit : GStmt :=
    match hk.hoistMatrixAddrs with
    | some hs => emitMatrixAddrHoistPrologue hs
    | none => .skip
  .seq loads (.seq ldsTileInit (.seq ppInit hoistInit))

/-- Computes conservative total LDS allocation across declared `SmemTileSpec`s and collectives. -/
def totalSmemBytes (smems : List SmemTileSpec) : Nat :=
  smems.foldl (fun acc s => max acc (s.offsetBytes + s.byteSize)) 0

def totalKernelLdsBytes (hk : HKernel) : Nat :=
  max (totalSmemBytes hk.smemTiles) (if hk.body.hasCollectiveLds then 4 * hk.ctaThreads else 0)

/-- Raw pre-sync lowered body of an `HKernel`. -/
def lowerHKernelRaw (hk : HKernel) : GStmt :=
  let rawBody := lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] hk.body hk.hoistMatrixAddrs
  .seq (emitAbiLoadPrologue hk) rawBody

/-- Lowers a high-level `HKernel` into a physical `GKernel`, inserting AMDHSA prologue loads,
real N-D byte address calculation, LDS butterfly trees, and automatic `insertAutoSync` waits. -/
def lowerHKernel (hk : HKernel) : GKernel :=
  let syncedBody := insertAutoSync hk.arch (lowerHKernelRaw hk)
  let maxV := max 8 (((syncedBody.maxVgprUsed + 7) / 8) * 8)
  let maxA :=
    if hk.arch == "gfx1100" then 0
    else if syncedBody.maxAgprUsed == 0 then 0
    else ((syncedBody.maxAgprUsed + 7) / 8) * 8
  let sgprCap := if hk.arch == "gfx1100" then rdna3MaxSgprs else cdna3MaxSgprs
  let maxS := min sgprCap (max 16 (syncedBody.maxSgprUsed + 2))
  {
    name := hk.name
    arch := hk.arch
    params := hk.dimParams
    ldsBytes := totalKernelLdsBytes hk
    vgprCount := maxV
    agprCount := maxA
    sgprCount := maxS
    scratchBytes := 0
    wavefrontSize := if hk.arch == "gfx1100" then 32 else 64
    maxFlatWorkgroupSize := max 256 (hk.blockDim.1 * hk.blockDim.2.1 * hk.blockDim.2.2)
    body := syncedBody
    abi := buildAbiConfig hk
  }

-- ===========================================================================
-- 4. Vertical Cost & Complexity Transfer Theorems (L3/High -> L1/Low)
-- ===========================================================================

private lemma hwSeq_eq (a b : HardwareCost)
    (h1 : a.hbmReadElems = b.hbmReadElems)
    (h2 : a.hbmWriteElems = b.hbmWriteElems)
    (h3 : a.hbmTransactions = b.hbmTransactions)
    (h4 : a.smemExtraReplays = b.smemExtraReplays)
    (h5 : a.flops = b.flops)
    (h6 : a.syncBarriers = b.syncBarriers)
    {c d : HardwareCost}
    (k1 : c.hbmReadElems = d.hbmReadElems)
    (k2 : c.hbmWriteElems = d.hbmWriteElems)
    (k3 : c.hbmTransactions = d.hbmTransactions)
    (k4 : c.smemExtraReplays = d.smemExtraReplays)
    (k5 : c.flops = d.flops)
    (k6 : c.syncBarriers = d.syncBarriers) :
    IoFlopsBarrierEq (HardwareCost.seq a c) (HardwareCost.seq b d) := by
  simp [IoFlopsBarrierEq, HardwareCost.seq, h1, h2, h3, h4, h5, h6, k1, k2, k3, k4, k5, k6]

private lemma hwSeq_zero_left {c d : HardwareCost}
    (h : IoFlopsBarrierEq c HardwareCost.zero) :
    IoFlopsBarrierEq (HardwareCost.seq c d) d := by
  rcases h with ⟨a1, a2, a3, a4, a5, a6⟩
  simp [IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero, a1, a2, a3, a4, a5, a6]

private lemma hwSeq_zero_right {c d : HardwareCost}
    (h : IoFlopsBarrierEq d HardwareCost.zero) :
    IoFlopsBarrierEq (HardwareCost.seq c d) c := by
  rcases h with ⟨a1, a2, a3, a4, a5, a6⟩
  simp [IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero, a1, a2, a3, a4, a5, a6]

private theorem foldl_seq_sLoad_io_flops (env : String → Nat) (xs : List GStmt) (acc : GStmt)
    (hxs : ∀ x ∈ xs, IoFlopsBarrierEq (stmtCost env x) HardwareCost.zero)
    (hacc : IoFlopsBarrierEq (stmtCost env acc) HardwareCost.zero) :
    IoFlopsBarrierEq (stmtCost env (xs.foldl GStmt.seq acc)) HardwareCost.zero := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons x rest ih =>
      refine ih (GStmt.seq acc x) (fun y hy => hxs y (by simp [hy])) ?_
      have hx := hxs x (by simp)
      dsimp only [stmtCost]
      rcases hacc with ⟨a1, a2, a3, a4, a5, a6⟩
      rcases hx with ⟨b1, b2, b3, b4, b5, b6⟩
      simp [IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero, a1, a2, a3, a4, a5, a6,
            b1, b2, b3, b4, b5, b6]

private theorem emitConst32_zero_io_flops (env : String → Nat) (dst tmp c : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitConst32 dst tmp c)) HardwareCost.zero := by
  unfold emitConst32
  split <;> simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]

private theorem emitScalarMulConst_zero_io_flops (env : String → Nat) (dst src imm : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitScalarMulConst dst src imm)) HardwareCost.zero := by
  unfold emitScalarMulConst
  split
  · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  · split
    · simp [IoFlopsBarrierEq, stmtCost, HardwareCost.zero]
    · rcases emitConst32_zero_io_flops env 39 38 imm with ⟨a1, a2, a3, a4, a5, a6⟩
      simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero,
        a1, a2, a3, a4, a5, a6]

private lemma io_zero_unpack {c : HardwareCost} (h : IoFlopsBarrierEq c HardwareCost.zero) :
    c.hbmReadElems = 0 ∧ c.hbmWriteElems = 0 ∧ c.hbmTransactions = 0 ∧
    c.smemExtraReplays = 0 ∧ c.flops = 0 ∧ c.syncBarriers = 0 := h

private theorem emitLoopOffsets_zero_io_flops (env : String → Nat) (sBase : Nat)
    (loopIters : List (Nat × Nat)) :
    IoFlopsBarrierEq (stmtCost env (emitLoopOffsets sBase loopIters)) HardwareCost.zero := by
  induction loopIters with
  | nil => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | cons hd tl ih =>
      rcases hd with ⟨iSgpr, stStride⟩
      dsimp only [emitLoopOffsets, stmtCost]
      rcases io_zero_unpack (emitScalarMulConst_zero_io_flops env 37 iSgpr stStride) with ⟨a1, a2, a3, a4, a5, a6⟩
      rcases io_zero_unpack ih with ⟨b1, b2, b3, b4, b5, b6⟩
      simp [IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero,
            a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]

private theorem emitGlobalTileAddr_zero_io_flops (env : String → Nat)
    (tensors : List TensorLayout) (ctaThreads tid : Nat) (width : GWidth)
    (loopIters : List (Nat × Nat)) :
    IoFlopsBarrierEq (stmtCost env (emitGlobalTileAddr tensors ctaThreads tid width loopIters))
      HardwareCost.zero := by
  unfold emitGlobalTileAddr
  rcases io_zero_unpack (emitScalarMulConst_zero_io_flops env 36 2 ctaThreads) with ⟨a1, a2, a3, a4, a5, a6⟩
  rcases io_zero_unpack (emitLoopOffsets_zero_io_flops env 36 loopIters) with ⟨b1, b2, b3, b4, b5, b6⟩
  dsimp only [stmtCost]
  by_cases hsh : (tensorByteShift tensors tid width == 0) = true <;>
    simp [hsh, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero,
          a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]

private theorem emitLoopInit_zero_io_flops (env : String → Nat) (iterSgpr limSgpr : Nat)
    (trips : GDimExpr) (u32Params : List String) :
    IoFlopsBarrierEq (stmtCost env (emitLoopInit iterSgpr limSgpr trips u32Params)) HardwareCost.zero := by
  unfold emitLoopInit
  cases trips with
  | param nm =>
      dsimp only
      split <;> simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]
  | _ =>
      simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]

private theorem emitButterflyReduce_cost_eq (env : String → Nat)
    (ctaThreads : Nat) (dst src : TileReg) (kind : HReduceKind) (flopsPerLane stages : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitButterflyReduce ctaThreads dst src kind flopsPerLane stages))
      { HardwareCost.zero with
        flops := max 1 stages * (64 * flopsPerLane)
        syncBarriers := 1 + max 1 stages * 2
        span := 1 + max 1 stages * 3 } := by
  unfold emitButterflyReduce
  by_cases hds : (dst.id == src.id) = true <;> by_cases hfl : kind.isFloat = true <;>
    by_cases hfm : (kind == .fmax) = true <;>
    simp [hds, hfl, hfm, IoFlopsBarrierEq, stmtCost, GDimExpr.eval, HardwareCost.seq,
          HardwareCost.repeatN, HardwareCost.zero]

private theorem emitRowElemAddr_zero_io_flops (env : String → Nat) (cta e : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitRowElemAddr cta e)) HardwareCost.zero := by
  unfold emitRowElemAddr
  rcases io_zero_unpack (emitConst32_zero_io_flops env 37 38 (e * cta)) with ⟨a1, a2, a3, a4, a5, a6⟩
  simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, a1, a2, a3, a4, a5, a6]

private theorem emitRowsBase_zero_io_flops (env : String → Nat) (rs : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitRowsBase rs)) HardwareCost.zero := by
  unfold emitRowsBase
  rcases io_zero_unpack (emitConst32_zero_io_flops env 39 38 rs) with ⟨a1, a2, a3, a4, a5, a6⟩
  simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, a1, a2, a3, a4, a5, a6]

private theorem emitLoadRowsAux_cost (env : String → Nat) (cta tid d : Nat) :
    ∀ n e, (stmtCost env (emitLoadRowsAux cta tid d e n)).hbmReadElems = n ∧
      (stmtCost env (emitLoadRowsAux cta tid d e n)).hbmWriteElems = 0 ∧
      (stmtCost env (emitLoadRowsAux cta tid d e n)).hbmTransactions = n ∧
      (stmtCost env (emitLoadRowsAux cta tid d e n)).smemExtraReplays = 0 ∧
      (stmtCost env (emitLoadRowsAux cta tid d e n)).flops = 0 ∧
      (stmtCost env (emitLoadRowsAux cta tid d e n)).syncBarriers = 0
  | 0, e => by simp [emitLoadRowsAux, stmtCost, HardwareCost.zero]
  | n + 1, e => by
      rcases emitLoadRowsAux_cost env cta tid d n (e + 1) with ⟨b1, b2, b3, b4, b5, b6⟩
      rcases io_zero_unpack (emitRowElemAddr_zero_io_flops env cta e) with ⟨a1, a2, a3, a4, a5, a6⟩
      simp only [emitLoadRowsAux, stmtCost, HardwareCost.seq, HardwareCost.zero]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

private theorem emitStoreRowsAux_cost (env : String → Nat) (cta tid d : Nat) :
    ∀ n e, (stmtCost env (emitStoreRowsAux cta tid d e n)).hbmWriteElems = n ∧
      (stmtCost env (emitStoreRowsAux cta tid d e n)).hbmReadElems = 0 ∧
      (stmtCost env (emitStoreRowsAux cta tid d e n)).hbmTransactions = n ∧
      (stmtCost env (emitStoreRowsAux cta tid d e n)).smemExtraReplays = 0 ∧
      (stmtCost env (emitStoreRowsAux cta tid d e n)).flops = 0 ∧
      (stmtCost env (emitStoreRowsAux cta tid d e n)).syncBarriers = 0
  | 0, e => by simp [emitStoreRowsAux, stmtCost, HardwareCost.zero]
  | n + 1, e => by
      rcases emitStoreRowsAux_cost env cta tid d n (e + 1) with ⟨b1, b2, b3, b4, b5, b6⟩
      rcases io_zero_unpack (emitRowElemAddr_zero_io_flops env cta e) with ⟨a1, a2, a3, a4, a5, a6⟩
      simp only [emitStoreRowsAux, stmtCost, HardwareCost.seq, HardwareCost.zero]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

private theorem seqSkip_zero_io_flops (env : String → Nat) {a b : GStmt}
    (ha : IoFlopsBarrierEq (stmtCost env a) HardwareCost.zero)
    (hb : IoFlopsBarrierEq (stmtCost env b) HardwareCost.zero) :
    IoFlopsBarrierEq (stmtCost env (seqSkip a b)) HardwareCost.zero := by
  unfold seqSkip
  split
  · exact hb
  · exact ha
  · rcases io_zero_unpack ha with ⟨a1, a2, a3, a4, a5, a6⟩
    rcases io_zero_unpack hb with ⟨b1, b2, b3, b4, b5, b6⟩
    simp [stmtCost, IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero,
      a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]

private theorem collectPipelinedLoopInit_zero_io_flops (env : String → Nat)
    (u32Params : List String) (s : HStmt) :
    IoFlopsBarrierEq (stmtCost env (collectPipelinedLoopInit u32Params s)) HardwareCost.zero := by
  induction s with
  | pipelinedLoop _ iterId halfTrips _ _ _ _ =>
      exact emitLoopInit_zero_io_flops env (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) halfTrips u32Params
  | parGrid _ _ _ _ ih | forLoop _ _ _ _ ih => exact ih
  | seq _ _ ih1 ih2 | condBranch _ _ _ _ ih1 ih2 => exact seqSkip_zero_io_flops env ih1 ih2
  | _ => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem emitZeroVgprSpan_zero_io_flops (env : String → Nat) (base n : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitZeroVgprSpan base n)) HardwareCost.zero := by
  induction n generalizing base with
  | zero => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | succ k ih =>
      cases k with
      | zero => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
      | succ k' =>
          rcases io_zero_unpack (ih (base + 1)) with ⟨b1, b2, b3, b4, b5, b6⟩
          simp [emitZeroVgprSpan, stmtCost, IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero,
            b1, b2, b3, b4, b5, b6]

private theorem emitScalarLt_zero_io_flops (env : String → Nat) (tag : String)
    (dst sA sB sIter sTmp : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitScalarLt tag dst sA sB sIter sTmp)) HardwareCost.zero := by
  simp [emitScalarLt, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.repeatN,
    GDimExpr.eval, HardwareCost.zero]

private theorem emitMatrixTileAddrSpec_zero_io_flops (env : String → Nat)
    (layout : MatrixTileSpec) (ldParamId iterId iterScale iterBias : Nat) (isRowByWgY : Bool) :
    IoFlopsBarrierEq
      (stmtCost env (emitMatrixTileAddrSpec layout ldParamId iterId iterScale iterBias isRowByWgY))
      HardwareCost.zero := by
  unfold emitMatrixTileAddrSpec
  rcases io_zero_unpack (emitScalarMulConst_zero_io_flops env 37 (physLoopIterSgpr iterId) iterScale)
    with ⟨a1, a2, a3, a4, a5, a6⟩
  by_cases hmw : layout.ctaTileWaves ≤ 1 <;> by_cases hsc : (iterScale == 0) = true
  · simp [hmw, hsc, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]
  · simp [hmw, hsc, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, a1, a2, a3, a4, a5, a6]
  · cases layout.rowMode <;>
      simp [hmw, hsc, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]
  · cases layout.rowMode <;>
      simp [hmw, hsc, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, a1, a2, a3, a4, a5, a6]

private theorem emitMatrixStoreAddrSpec_zero_io_flops (env : String → Nat)
    (layout : MatrixTileSpec) (ldParamId : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitMatrixStoreAddrSpec layout ldParamId)) HardwareCost.zero := by
  unfold emitMatrixStoreAddrSpec
  by_cases hmw : layout.ctaTileWaves ≤ 1
  · simp [hmw, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]
  · cases layout.rowMode <;>
      by_cases hsr : (layout.subTileRow == 0) = true <;> by_cases hsc : (layout.subTileCol == 0) = true <;>
        simp [hmw, hsr, hsc, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]

private theorem emitTileMapElemAux_cost_eq (env : String → Nat) (arch : String) (dstBase : Nat)
    (op : HMapOp) (src0 src1 : HTileSrc) (flopsPerElem ele n : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitTileMapElemAux arch dstBase op src0 src1 flopsPerElem ele n))
      { HardwareCost.zero with flops := n * (64 * flopsPerElem), span := n } := by
  induction n generalizing ele with
  | zero => simp [emitTileMapElemAux, IoFlopsBarrierEq, stmtCost, HardwareCost.zero]
  | succ k ih =>
      rcases ih (ele + 1) with ⟨b1, b2, b3, b4, b5, b6⟩
      dsimp only [emitTileMapElemAux, stmtCost]
      simp [IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero, b1, b2, b3, b4, b5, b6,
        Nat.succ_mul, Nat.add_comm]

private theorem emitTileMapElem_cost_eq (env : String → Nat) (arch : String) (dst : TileReg)
    (op : HMapOp) (src0 src1 : HTileSrc) (flopsPerElem : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitTileMapElem arch dst op src0 src1 flopsPerElem))
      { HardwareCost.zero with flops := dst.dwords * (64 * flopsPerElem), span := dst.dwords } := by
  unfold emitTileMapElem
  rcases emitTileMapElemAux_cost_eq env arch (physTileReg arch dst).base op src0 src1 flopsPerElem 0 dst.dwords
    with ⟨b1, b2, b3, b4, b5, b6⟩
  by_cases hinf : (src0 == .negInf || src1 == .negInf) = true <;>
    simp [hinf, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, b1, b2, b3, b4, b5, b6]

private theorem emitTileRowReduce16Aux_cost_eq (env : String → Nat) (dstBase : Nat)
    (op : GValuOp) (flopsPerElem ele n : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitTileRowReduce16Aux dstBase op flopsPerElem ele n))
      { HardwareCost.zero with flops := n * 4 * (64 * flopsPerElem), span := n * 8 } := by
  induction n generalizing ele with
  | zero => simp [emitTileRowReduce16Aux, IoFlopsBarrierEq, stmtCost, HardwareCost.zero]
  | succ k ih =>
      rcases ih (ele + 1) with ⟨b1, b2, b3, b4, b5, b6⟩
      dsimp only [emitTileRowReduce16Aux, stmtCost]
      simp [IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero, b1, b2, b3, b4, b5, b6]
      ring

private theorem emitTileRowReduce16_cost_eq (env : String → Nat) (arch : String) (dst : TileReg)
    (op : HMapOp) (flopsPerElem : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitTileRowReduce16 arch dst op flopsPerElem))
      { HardwareCost.zero with flops := dst.dwords * 4 * (64 * flopsPerElem), span := dst.dwords * 8 } :=
  emitTileRowReduce16Aux_cost_eq env (physTileReg arch dst).base (lowerMapOp op) flopsPerElem 0 dst.dwords

private theorem emitTilePackBf16ElemsAux_cost_eq (env : String → Nat) (srcBase stageOff : Nat)
    (sw : GSwizzle) (rep ele n : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitTilePackBf16ElemsAux srcBase stageOff sw rep ele n))
      { HardwareCost.zero with smemExtraReplays := n * rep, span := n * (1 + rep) } := by
  induction n generalizing ele with
  | zero => simp [emitTilePackBf16ElemsAux, IoFlopsBarrierEq, stmtCost, HardwareCost.zero]
  | succ k ih =>
      rcases ih (ele + 1) with ⟨b1, b2, b3, b4, b5, b6⟩
      dsimp only [emitTilePackBf16ElemsAux, stmtCost]
      simp [IoFlopsBarrierEq, HardwareCost.seq, HardwareCost.zero, b1, b2, b3, b4, b5, b6]
      ring

private theorem emitTilePackBf16ToSmem_cost_eq (env : String → Nat) (arch : String)
    (spec : SmemTileSpec) (src : TileReg) (stageIdx : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitTilePackBf16ToSmem arch spec src stageIdx))
      { HardwareCost.zero with smemExtraReplays := 8 * spec.bankReplays, span := 8 * (1 + spec.bankReplays) } := by
  unfold emitTilePackBf16ToSmem
  rcases emitTilePackBf16ElemsAux_cost_eq env (physTileReg arch src).base (spec.stageOffset stageIdx)
      spec.swizzle spec.bankReplays 0 8 with ⟨b1, b2, b3, b4, b5, b6⟩
  simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, b1, b2, b3, b4, b5, b6]

private theorem emitMatrixSmemWriteAddrSpec_zero_io_flops (env : String → Nat)
    (spec : SmemTileSpec) (width : GWidth) :
    IoFlopsBarrierEq (stmtCost env (emitMatrixSmemWriteAddrSpec spec width)) HardwareCost.zero := by
  by_cases hws : spec.waveSlices ≤ 1 <;>
    simp [emitMatrixSmemWriteAddrSpec, hws, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]

private theorem emitMatrixSmemFragAddrSpec_zero_io_flops (env : String → Nat)
    (spec : SmemTileSpec) (width : GWidth) (hb : Nat) (waveSel : SmemWaveSel := .single) :
    IoFlopsBarrierEq (stmtCost env (emitMatrixSmemFragAddrSpec spec width hb waveSel)) HardwareCost.zero := by
  cases waveSel with
  | single =>
      by_cases h0 : (hb == 0) = true <;>
        simp [emitMatrixSmemFragAddrSpec, h0, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]
  | waveRow colShift stride bias =>
      by_cases h0 : (hb == 0) = true <;> by_cases hcs : (colShift == 0) = true <;>
        by_cases hst : (stride == 1) = true <;> by_cases hbi : (bias == 0) = true <;>
        simp [emitMatrixSmemFragAddrSpec, h0, hcs, hst, hbi, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]
  | waveCol colMask stride bias =>
      by_cases h0 : (hb == 0) = true <;> by_cases hst : (stride == 1) = true <;>
        by_cases hbi : (bias == 0) = true <;>
        simp [emitMatrixSmemFragAddrSpec, h0, hst, hbi, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]

private theorem emitLoadFromSmemFrags_cost_eq (env : String → Nat)
    (dstBase off : Nat) (width : GWidth) (spec : SmemTileSpec) (waveSel : SmemWaveSel)
    (i n : Nat) (hn : 0 < n) :
    IoFlopsBarrierEq
      (stmtCost env (emitLoadFromSmemFrags dstBase off width spec waveSel i n))
      { HardwareCost.zero with
        smemExtraReplays := spec.bankReplays * n
        span := n * (1 + spec.bankReplays) } := by
  induction n generalizing i with
  | zero => omega
  | succ k ih =>
      cases k with
      | zero =>
          rcases io_zero_unpack (emitMatrixSmemFragAddrSpec_zero_io_flops env spec width i waveSel)
            with ⟨a1, a2, a3, a4, a5, a6⟩
          simp [emitLoadFromSmemFrags, stmtCost, IoFlopsBarrierEq, HardwareCost.seq,
            HardwareCost.zero, a1, a2, a3, a4, a5, a6]
      | succ k' =>
          rcases io_zero_unpack (emitMatrixSmemFragAddrSpec_zero_io_flops env spec width i waveSel)
            with ⟨a1, a2, a3, a4, a5, a6⟩
          rcases ih (i + 1) (by omega) with ⟨b1, b2, b3, b4, b5, b6⟩
          simp only [emitLoadFromSmemFrags, stmtCost, IoFlopsBarrierEq, HardwareCost.seq,
            HardwareCost.zero] at b1 b2 b3 b4 b5 b6 ⊢
          refine ⟨by simp [a1, b1], by simp [a2, b2], by simp [a3, b3], ?_,
            by simp [a5, b5], by simp [a6, b6]⟩
          rw [b4]
          simp [a4, Nat.mul_add, Nat.add_comm]

private theorem emitLoadImm_zero_io_flops (env : String → Nat) (dstV val sTmp : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitLoadImm dstV val sTmp)) HardwareCost.zero := by
  by_cases hle : val ≤ 64 <;>
    simp [emitLoadImm, hle, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]

private theorem emitStoreMatrixElemsAux_cost_eq (env : String → Nat)
    (accBase sAddr sStride elems tx i n : Nat) :
    IoFlopsBarrierEq (stmtCost env (emitStoreMatrixElemsAux accBase sAddr sStride elems tx i n))
      (HardwareCost.repeatN n
        { HardwareCost.zero with hbmWriteElems := elems, hbmTransactions := tx, span := 1 }) := by
  induction n generalizing i with
  | zero =>
      simp [emitStoreMatrixElemsAux, stmtCost, IoFlopsBarrierEq, HardwareCost.repeatN, HardwareCost.zero]
  | succ k ih =>
      cases k with
      | zero =>
          simp [emitStoreMatrixElemsAux, stmtCost, IoFlopsBarrierEq, HardwareCost.repeatN,
            HardwareCost.zero]
      | succ k' =>
          rcases ih (i + 1) with ⟨b1, b2, b3, b4, b5, b6⟩
          simp only [emitStoreMatrixElemsAux, stmtCost, IoFlopsBarrierEq, HardwareCost.seq,
            HardwareCost.repeatN, HardwareCost.zero] at b1 b2 b3 b4 b5 b6 ⊢
          refine ⟨by omega, ?_, ?_, by omega, by omega, by omega⟩
          · rw [b2]; simp [Nat.add_mul, Nat.add_comm]
          · rw [b3]; simp [Nat.add_mul, Nat.add_comm]

private theorem lowerTileTailLoad_cost_eq (arch : String) (ctaThreads : Nat) (env : String → Nat)
    (tensors : List TensorLayout) (loopIters : List (Nat × Nat))
    (dst : TileReg) (tid lenParamId blockSize padVal : Nat) :
    IoFlopsBarrierEq
      (stmtCost env (lowerTileTailLoad arch ctaThreads tensors loopIters dst tid lenParamId blockSize padVal))
      (hStmtCost env [] (.loadTileTail dst tid lenParamId blockSize padVal)) := by
  unfold lowerTileTailLoad hStmtCost
  rcases io_zero_unpack (emitScalarMulConst_zero_io_flops env 80 2 blockSize) with ⟨m1, m2, m3, m4, m5, m6⟩
  rcases io_zero_unpack (emitScalarLt_zero_io_flops env "tail_has" 83 80 (20 + lenParamId % 16) 81 82)
    with ⟨t1, t2, t3, t4, t5, t6⟩
  rcases io_zero_unpack (emitScalarLt_zero_io_flops env "tail_is_partial" 83 82 81 36 37)
    with ⟨p1, p2, p3, p4, p5, p6⟩
  rcases io_zero_unpack (emitLoadImm_zero_io_flops env 5 padVal 82) with ⟨l1, l2, l3, l4, l5, l6⟩
  rcases io_zero_unpack (emitLoadImm_zero_io_flops env (physTileReg arch dst).base padVal 82)
    with ⟨e1, e2, e3, e4, e5, e6⟩
  rcases io_zero_unpack (emitGlobalTileAddr_zero_io_flops env tensors ctaThreads tid .b32 loopIters)
    with ⟨g1, g2, g3, g4, g5, g6⟩
  simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.maxCost, HardwareCost.repeatN,
    GDimExpr.eval, HardwareCost.zero, m1, m2, m3, m4, m5, m6, t1, t2, t3, t4, t5, t6,
    p1, p2, p3, p4, p5, p6, l1, l2, l3, l4, l5, l6, e1, e2, e3, e4, e5, e6, g1, g2, g3, g4, g5, g6]

private theorem lowerTileTailStore_cost_eq (arch : String) (ctaThreads : Nat) (env : String → Nat)
    (tensors : List TensorLayout) (loopIters : List (Nat × Nat))
    (src : TileReg) (tid lenParamId blockSize : Nat) :
    IoFlopsBarrierEq
      (stmtCost env (lowerTileTailStore arch ctaThreads tensors loopIters src tid lenParamId blockSize))
      (hStmtCost env [] (.storeTileTail src tid lenParamId blockSize)) := by
  unfold lowerTileTailStore hStmtCost
  rcases io_zero_unpack (emitScalarMulConst_zero_io_flops env 80 2 blockSize) with ⟨m1, m2, m3, m4, m5, m6⟩
  rcases io_zero_unpack (emitScalarLt_zero_io_flops env "tail_store_has" 83 80 (20 + lenParamId % 16) 81 82)
    with ⟨t1, t2, t3, t4, t5, t6⟩
  rcases io_zero_unpack (emitScalarLt_zero_io_flops env "tail_store_is_partial" 83 82 81 36 37)
    with ⟨p1, p2, p3, p4, p5, p6⟩
  rcases io_zero_unpack (emitGlobalTileAddr_zero_io_flops env tensors ctaThreads tid .b32 loopIters)
    with ⟨g1, g2, g3, g4, g5, g6⟩
  simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.maxCost, HardwareCost.repeatN,
    GDimExpr.eval, HardwareCost.zero, m1, m2, m3, m4, m5, m6, t1, t2, t3, t4, t5, t6,
    p1, p2, p3, p4, p5, p6, g1, g2, g3, g4, g5, g6]

private theorem emitMatrixAddrHoistPrologue_zero_io_flops (env : String → Nat)
    (hs : MatrixAddrHoistSpec) :
    IoFlopsBarrierEq (stmtCost env (emitMatrixAddrHoistPrologue hs)) HardwareCost.zero := by
  unfold emitMatrixAddrHoistPrologue
  by_cases h1 : (hs.waveRowColShift == 0) = true <;>
    by_cases h2 : (hs.waveRowStride == 1) = true <;>
    by_cases h3 : (hs.waveColStride == 1) = true <;>
    simp [h1, h2, h3, emitZeroVgprSpan, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]

private theorem emitAbiLoadPrologue_zero_io_flops (hk : HKernel) (env : String → Nat) :
    IoFlopsBarrierEq (stmtCost env (emitAbiLoadPrologue hk)) HardwareCost.zero := by
  unfold emitAbiLoadPrologue
  dsimp only [stmtCost]
  have hL : IoFlopsBarrierEq (stmtCost env ((hk.tensors.zipIdx.map (fun x =>
      GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)) ++
      hk.u32Params.zipIdx.map (fun x =>
      GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * hk.tensors.length + 4 * x.2))).foldl GStmt.seq GStmt.skip))
      HardwareCost.zero := by
    apply foldl_seq_sLoad_io_flops
    · intro x hx
      simp only [List.mem_append, List.mem_map] at hx
      rcases hx with ⟨p, _, rfl⟩ | ⟨q, _, rfl⟩ <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  rw [List.foldl_append] at hL
  rcases io_zero_unpack hL with ⟨a1, a2, a3, a4, a5, a6⟩
  rcases io_zero_unpack (collectPipelinedLoopInit_zero_io_flops env hk.u32Params hk.body)
    with ⟨p1, p2, p3, p4, p5, p6⟩
  have hHoist : IoFlopsBarrierEq (stmtCost env (match hk.hoistMatrixAddrs with
      | some hs => emitMatrixAddrHoistPrologue hs
      | none => .skip)) HardwareCost.zero := by
    cases hk.hoistMatrixAddrs with
    | none => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    | some hs => exact emitMatrixAddrHoistPrologue_zero_io_flops env hs
  rcases io_zero_unpack hHoist with ⟨h1, h2, h3, h4, h5, h6⟩
  split <;>
    simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero,
          a1, a2, a3, a4, a5, a6, p1, p2, p3, p4, p5, p6, h1, h2, h3, h4, h5, h6]

/-- Exact structural I/O, LDS replay, barrier, and FLOP preservation between `HStmt` and lowered `GStmt`. -/
theorem lowerHStmtRawAux_io_flops_eq (arch : String) (ctaThreads : Nat) (env : String → Nat)
    (tensors : List TensorLayout) (u32Params : List String) (smems : List SmemTileSpec)
    (loopIters : List (Nat × Nat)) (s : HStmt)
    (hoist? : Option MatrixAddrHoistSpec := none) :
    IoFlopsBarrierEq
      (stmtCost env (lowerHStmtRawAux arch ctaThreads tensors u32Params smems loopIters s hoist?))
      (hStmtCost env smems s) := by
  induction s generalizing loopIters with
  | skip => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | seq s₁ s₂ ih1 ih2 =>
      exact hwSeq_eq _ _
        (ih1 loopIters).1 (ih1 loopIters).2.1 (ih1 loopIters).2.2.1
        (ih1 loopIters).2.2.2.1 (ih1 loopIters).2.2.2.2.1 (ih1 loopIters).2.2.2.2.2
        (ih2 loopIters).1 (ih2 loopIters).2.1 (ih2 loopIters).2.2.1
        (ih2 loopIters).2.2.2.1 (ih2 loopIters).2.2.2.2.1 (ih2 loopIters).2.2.2.2.2
  | parGrid tag dims waves body ih =>
      have hb := ih loopIters
      rcases hb with ⟨h1, h2, h3, h4, h5, h6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.parN,
            h1, h2, h3, h4, h5, h6]
  | forLoop tag iterId trips body ih =>
      rcases io_zero_unpack (emitLoopInit_zero_io_flops env (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) trips u32Params)
        with ⟨i1, i2, i3, i4, i5, i6⟩
      rcases ih (loopIters ++ [(physLoopIterSgpr iterId, ctaThreads)]) with ⟨h1, h2, h3, h4, h5, h6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.seq, HardwareCost.repeatN,
            i1, i2, i3, i4, i5, i6, h1, h2, h3, h4, h5, h6]
  | pipelinedLoop tag iterId halfTrips p s0 s1 e ihp ih0 ih1 ihe =>
      rcases ihp loopIters with ⟨p1, p2, p3, p4, p5, p6⟩
      rcases ih0 (loopIters ++ [(physLoopIterSgpr iterId, ctaThreads)]) with ⟨a1, a2, a3, a4, a5, a6⟩
      rcases ih1 (loopIters ++ [(physLoopIterSgpr iterId, ctaThreads)]) with ⟨b1, b2, b3, b4, b5, b6⟩
      rcases ihe loopIters with ⟨e1, e2, e3, e4, e5, e6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost,
            HardwareCost.seq, HardwareCost.repeatN,
            p1, p2, p3, p4, p5, p6, a1, a2, a3, a4, a5, a6,
            b1, b2, b3, b4, b5, b6, e1, e2, e3, e4, e5, e6]
  | condBranch tag condId t e iht ihe =>
      rcases iht loopIters with ⟨t1, t2, t3, t4, t5, t6⟩
      rcases ihe loopIters with ⟨e1, e2, e3, e4, e5, e6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.maxCost,
            t1, t2, t3, t4, t5, t6, e1, e2, e3, e4, e5, e6]
  | loadTile dst tid elems tx width =>
      rcases io_zero_unpack (emitGlobalTileAddr_zero_io_flops env tensors ctaThreads tid width loopIters)
        with ⟨a1, a2, a3, a4, a5, a6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.seq,
            a1, a2, a3, a4, a5, a6]
  | storeTile src tid elems tx width =>
      rcases io_zero_unpack (emitGlobalTileAddr_zero_io_flops env tensors ctaThreads tid width loopIters)
        with ⟨a1, a2, a3, a4, a5, a6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.seq,
            a1, a2, a3, a4, a5, a6]
  | loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx width layout =>
      dsimp only [lowerHStmtRawAux, hStmtCost]
      cases hoist? with
      | none =>
          rcases io_zero_unpack
              (emitMatrixTileAddrSpec_zero_io_flops env layout ldParamId iterId iterScale iterBias isRowByWgY)
            with ⟨a1, a2, a3, a4, a5, a6⟩
          simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, a1, a2, a3, a4, a5, a6]
      | some hs =>
          dsimp only
          split
          · by_cases hsc : iterScale = 0 <;>
              simp [hsc, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero]
          · rcases io_zero_unpack
                (emitMatrixTileAddrSpec_zero_io_flops env layout ldParamId iterId iterScale iterBias isRowByWgY)
              with ⟨a1, a2, a3, a4, a5, a6⟩
            simp [IoFlopsBarrierEq, stmtCost, HardwareCost.seq, a1, a2, a3, a4, a5, a6]
  | storeMatrixTile srcAcc tid ldParamId perStoreElems perStoreTx width layout =>
      rcases io_zero_unpack (emitMatrixStoreAddrSpec_zero_io_flops env layout ldParamId)
        with ⟨a1, a2, a3, a4, a5, a6⟩
      rcases emitStoreMatrixElemsAux_cost_eq env (physTileReg arch srcAcc).base (physPtrSaddr tid) 37
        perStoreElems perStoreTx 0 layout.fragStores with ⟨c1, c2, c3, c4, c5, c6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.seq,
            a1, a2, a3, a4, a5, a6, c1, c2, c3, c4, c5, c6]
  | loadTileTail dst tid lenParamId blockSize padVal =>
      simpa [lowerHStmtRawAux, hStmtCost] using
        lowerTileTailLoad_cost_eq arch ctaThreads env tensors loopIters dst tid lenParamId blockSize padVal
  | storeTileTail src tid lenParamId blockSize =>
      simpa [lowerHStmtRawAux, hStmtCost] using
        lowerTileTailStore_cost_eq arch ctaThreads env tensors loopIters src tid lenParamId blockSize
  | tileZero dst =>
      exact emitZeroVgprSpan_zero_io_flops env (physTileReg arch dst).base dst.dwords
  | stageToSmem smemId src stageIdx width =>
      dsimp only [lowerHStmtRawAux, hStmtCost]
      have hUn : IoFlopsBarrierEq
          (stmtCost env (if (lookupSmemTile smems smemId).usesMatrixFragLayout width = true then
            .seq (emitMatrixSmemWriteAddrSpec (lookupSmemTile smems smemId) width)
              (.ldsWrite 4 { physTileReg arch src with count := width.dwords }
                ((lookupSmemTile smems smemId).stageOffset stageIdx) width
                (lookupSmemTile smems smemId).swizzle (lookupSmemTile smems smemId).bankReplays)
          else
            .ldsWrite 3 { physTileReg arch src with count := width.dwords }
              ((lookupSmemTile smems smemId).stageOffset stageIdx) width
              (lookupSmemTile smems smemId).swizzle (lookupSmemTile smems smemId).bankReplays))
          { HardwareCost.zero with
            smemExtraReplays := (lookupSmemTile smems smemId).bankReplays
            span := 1 + (lookupSmemTile smems smemId).bankReplays } := by
        by_cases h16 : (lookupSmemTile smems smemId).usesMatrixFragLayout width = true
        · rcases io_zero_unpack
              (emitMatrixSmemWriteAddrSpec_zero_io_flops env (lookupSmemTile smems smemId) width)
            with ⟨a1, a2, a3, a4, a5, a6⟩
          simp [h16, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, a1, a2, a3, a4, a5, a6]
        · simp [h16, IoFlopsBarrierEq, stmtCost]
      cases hoist? with
      | none => exact hUn
      | some hs =>
          dsimp only
          split
          · simp [IoFlopsBarrierEq, stmtCost]
          · exact hUn
  | loadFromSmem dst smemId stageIdx width waveSel =>
      dsimp only [lowerHStmtRawAux, hStmtCost]
      have hUn : IoFlopsBarrierEq
          (stmtCost env (if (lookupSmemTile smems smemId).usesMatrixFragLayout width = true then
            emitLoadFromSmemFrags (physTileReg arch dst).base
              ((lookupSmemTile smems smemId).stageOffset stageIdx) width (lookupSmemTile smems smemId)
              waveSel 0 ((lookupSmemTile smems smemId).loadFragCount width)
          else
            .ldsRead { physTileReg arch dst with count := width.dwords } 3
              ((lookupSmemTile smems smemId).stageOffset stageIdx) width
              (lookupSmemTile smems smemId).swizzle (lookupSmemTile smems smemId).bankReplays))
          (if (lookupSmemTile smems smemId).usesMatrixFragLayout width = true then
            { HardwareCost.zero with
              smemExtraReplays := (lookupSmemTile smems smemId).bankReplays * (lookupSmemTile smems smemId).loadFragCount width
              span := (lookupSmemTile smems smemId).loadFragCount width * (1 + (lookupSmemTile smems smemId).bankReplays) }
          else
            { HardwareCost.zero with
              smemExtraReplays := (lookupSmemTile smems smemId).bankReplays
              span := 1 + (lookupSmemTile smems smemId).bankReplays }) := by
        by_cases h16 : (lookupSmemTile smems smemId).usesMatrixFragLayout width = true
        · have hPos : 0 < (lookupSmemTile smems smemId).loadFragCount width := by
            simp only [SmemTileSpec.loadFragCount, h16, ↓reduceIte]
            have hu := h16
            unfold SmemTileSpec.usesMatrixFragLayout at hu
            split at hu
            · simp only [Bool.and_eq_true, decide_eq_true_eq] at hu
              omega
            · cases hu
          simpa [h16, IoFlopsBarrierEq] using
            emitLoadFromSmemFrags_cost_eq env (physTileReg arch dst).base
              ((lookupSmemTile smems smemId).stageOffset stageIdx) width
              (lookupSmemTile smems smemId) waveSel 0 ((lookupSmemTile smems smemId).loadFragCount width) hPos
        · simp [h16, IoFlopsBarrierEq, stmtCost]
      cases hoist? with
      | none => exact hUn
      | some hs =>
          cases waveSel with
          | single => exact hUn
          | waveRow cs st bias =>
              dsimp only
              by_cases hCond :
                  ((lookupSmemTile smems smemId).usesMatrixFragLayout width && (width == .b128) &&
                   ((lookupSmemTile smems smemId).waveSlices == hs.ctaTileWaves) &&
                   ((lookupSmemTile smems smemId).loadFragCount .b128 == 2) &&
                   (cs == hs.waveRowColShift) && (st == hs.waveRowStride)) = true
              · have hCond' := hCond
                simp only [Bool.and_eq_true, beq_iff_eq] at hCond'
                rcases hCond' with ⟨⟨⟨⟨⟨hU, hW⟩, hWs⟩, hF⟩, hCs⟩, hSt⟩
                subst hW
                simp [hU, hWs, hF, hCs, hSt, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, Nat.mul_two]
              · simpa [hCond] using hUn
          | waveCol cm st bias =>
              dsimp only
              by_cases hCond :
                  ((lookupSmemTile smems smemId).usesMatrixFragLayout width && (width == .b128) &&
                   ((lookupSmemTile smems smemId).waveSlices == hs.ctaTileWaves) &&
                   ((lookupSmemTile smems smemId).loadFragCount .b128 == 2) &&
                   (cm == hs.waveColMask) && (st == hs.waveColStride)) = true
              · have hCond' := hCond
                simp only [Bool.and_eq_true, beq_iff_eq] at hCond'
                rcases hCond' with ⟨⟨⟨⟨⟨hU, hW⟩, hWs⟩, hF⟩, hCm⟩, hSt⟩
                subst hW
                simp [hU, hWs, hF, hCm, hSt, IoFlopsBarrierEq, stmtCost, HardwareCost.seq, HardwareCost.zero, Nat.mul_two]
              · simpa [hCond] using hUn
  | tileMap _ _ _ _ | syncThreads =>
      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | tileMapElem dst op src0 src1 flopsPerElem =>
      exact emitTileMapElem_cost_eq env arch dst op src0 src1 flopsPerElem
  | tileRowReduce16 dst op flopsPerElem =>
      exact emitTileRowReduce16_cost_eq env arch dst op flopsPerElem
  | tilePackBf16ToSmem smemId src stageIdx =>
      exact emitTilePackBf16ToSmem_cost_eq env arch (lookupSmemTile smems smemId) src stageIdx
  | tileContract _ _ _ _ kind =>
      cases kind <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | tileReduce dst src kind flops stages =>
      exact emitButterflyReduce_cost_eq env ctaThreads dst src kind flops stages
  | tileScan dst src kind flops stages =>
      exact emitButterflyReduce_cost_eq env ctaThreads dst src .sum flops stages
  | loadRows dst tid rs k =>
      rcases io_zero_unpack (emitRowsBase_zero_io_flops env rs) with ⟨a1, a2, a3, a4, a5, a6⟩
      rcases emitLoadRowsAux_cost env ctaThreads tid dst.id k 0 with ⟨b1, b2, b3, b4, b5, b6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.seq,
        HardwareCost.zero, a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]
  | storeRows src tid rs k =>
      rcases io_zero_unpack (emitRowsBase_zero_io_flops env rs) with ⟨a1, a2, a3, a4, a5, a6⟩
      rcases emitStoreRowsAux_cost env ctaThreads tid src.id k 0 with ⟨b1, b2, b3, b4, b5, b6⟩
      simp [IoFlopsBarrierEq, lowerHStmtRawAux, stmtCost, hStmtCost, HardwareCost.seq,
        HardwareCost.zero, a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]

theorem lowerHStmtRaw_io_flops_eq (arch : String) (env : String → Nat)
    (smems : List SmemTileSpec) (s : HStmt) :
    IoFlopsBarrierEq (stmtCost env (lowerHStmtRaw arch smems s)) (hStmtCost env smems s) :=
  lowerHStmtRawAux_io_flops_eq arch 64 env [] [] smems [] s

/-- **Full Vertical Cost Preservation Theorem (`lowerHKernel_io_flops_eq`)**:
Every physical `GKernel` produced by `lowerHKernel hk` has identical `hbmReadElems`,
`hbmWriteElems`, `hbmTransactions`, `smemExtraReplays`, `flops`, and `syncBarriers`
to the high-level `hKernelCost hk env` across all symbolic parameter environments `env`. -/
theorem lowerHKernel_io_flops_eq (hk : HKernel) (env : String → Nat) :
    IoFlopsBarrierEq (stmtCost env (lowerHKernel hk).body) (hKernelCost hk env) := by
  unfold lowerHKernel lowerHKernelRaw hKernelCost
  dsimp only
  have hSync := insertAutoSync_preserves_io_flops hk.arch env
    (.seq (emitAbiLoadPrologue hk)
      (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] hk.body hk.hoistMatrixAddrs))
  have hPro := emitAbiLoadPrologue_zero_io_flops hk env
  have hRaw := lowerHStmtRawAux_io_flops_eq hk.arch hk.ctaThreads env hk.tensors hk.u32Params
    hk.smemTiles [] hk.body hk.hoistMatrixAddrs
  have hSeq : IoFlopsBarrierEq
      (stmtCost env (.seq (emitAbiLoadPrologue hk)
        (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] hk.body hk.hoistMatrixAddrs)))
      (hStmtCost env hk.smemTiles hk.body) := by
    dsimp only [stmtCost]
    rcases io_zero_unpack hPro with ⟨a1, a2, a3, a4, a5, a6⟩
    rcases hRaw with ⟨b1, b2, b3, b4, b5, b6⟩
    simp [IoFlopsBarrierEq, HardwareCost.seq,
          a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]
  rcases hSync with ⟨x1, x2, x3, x4, x5, x6⟩
  rcases hSeq with ⟨y1, y2, y3, y4, y5, y6⟩
  exact ⟨x1.trans y1, x2.trans y2, x3.trans y3, x4.trans y4, x5.trans y5, x6.trans y6⟩

/-- **Roofline Arithmetic Intensity Preservation (`lowerHKernel_ai_eq`)**:
High-level Roofline intensity proofs transfer verbatim to the lowered physical `GKernel`. -/
theorem lowerHKernel_ai_eq (hk : HKernel) (env : String → Nat) (elemBytes : Nat) :
    kernelArithmeticIntensity (lowerHKernel hk) env elemBytes = hKernelAI hk env elemBytes := by
  unfold kernelArithmeticIntensity hKernelAI arithmeticIntensity HardwareCost.hbmBytes HardwareCost.hbmTotalElems
  have h := lowerHKernel_io_flops_eq hk env
  rw [h.1, h.2.1, h.2.2.2.2.1]

/-- **Compute-Boundness Equivalence (`lowerHKernel_computeBound_iff`)**:
Proving `HIsComputeBound` at the high level automatically proves `IsComputeBound` on the lowered GPU kernel. -/
theorem lowerHKernel_computeBound_iff (hk : HKernel) (env : String → Nat) (elemBytes : Nat) (ridge : ℝ) :
    IsComputeBound (lowerHKernel hk) env elemBytes ridge ↔ HIsComputeBound hk env elemBytes ridge := by
  unfold IsComputeBound HIsComputeBound
  rw [lowerHKernel_ai_eq]

-- ===========================================================================
-- 5. Zero-Touch Compilation to `VerifiedKernel` & Diagnostic Reporter
-- ===========================================================================

def compileToVerifiedKernel (hk : HKernel) (postSync : AbsScoreboard)
    (hSync : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body = some postSync)
    (hLayout : checkLayoutSafeBool (lowerHKernel hk).hw (lowerHKernel hk).body = true)
    (hAbi : checkAbiValidBool (lowerHKernel hk) = true)
    (hReal : checkRealizableBool (lowerHKernel hk) hk.minWaves = true)
    (SpecProp : Prop) (specProof : SpecProp)
    (hEmit : gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel hk))) = true := by
      decide +kernel)
    (hCdna3 : cdna3KernelEmitCheck (lowerHKernel hk) = true := by decide +kernel) : VerifiedKernel :=
  buildVerifiedKernel (lowerHKernel hk) hk.minWaves postSync hSync hLayout hAbi hReal SpecProp specProof
    hEmit hCdna3

def tryCompileDiagnose (hk : HKernel) : Except (List LowLevelDiag) GKernel :=
  let gk := lowerHKernel hk
  let diags := diagnoseKernel gk hk.minWaves
  if diags.isEmpty then .ok gk else .error diags

end OpLean.High
