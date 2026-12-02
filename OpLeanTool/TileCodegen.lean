/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import OpLean.Tile.TileIR
import OpLeanTool.Common

/-!
# Generic Recursive Triton Code Generator (`OpLeanTool.TileCodegen`)

Single generic compiler transforming **any** `OpLean.Tile.TileKernel` (`MathTileIR` DAG) into
executable, self-contained `@triton.jit` Python source code without operator-specific templates.

Supports arbitrary `TileExpr` compositions (`letBind` SSA sharing, `whereExpr` tail guards,
online associative LSE scans, reverse suffix scans, centered variance, fused `residual + rmsnorm`,
`silu` activations, multi-output stores, and 1D/2D/3D CTA grids).
-/

namespace OpLeanTool

open OpLean.Tile

def hlFmtToTritonDtype : HlFloatFmt → String
  | .fp8 => "tl.float8e4nv"
  | .bf16 => "tl.bfloat16"
  | .fp16 => "tl.float16"
  | .fp32 => "tl.float32"
  | .fp64 => "tl.float64"
  | .int32 => "tl.int32"
  | .int64 => "tl.int64"
  | .boolTy => "tl.int1"

private def padToTritonExpr (pad : HlPadVal) (fmt : HlFloatFmt) : String :=
  match pad with
  | .noTail | .zero =>
      match fmt with
      | .boolTy => "False"
      | .int32 | .int64 => "0"
      | _ => "0.0"
  | .one =>
      match fmt with
      | .boolTy => "True"
      | .int32 | .int64 => "1"
      | _ => "1.0"
  | .negInf => "-float(\"inf\")"
  | .posInf => "float(\"inf\")"
  | .nonZeroFinite => "1.0"
  | .nanVal => "float(\"nan\")"

private def formatRatLit (num : Int) (den : Nat) (fmt : HlFloatFmt) : String :=
  let d := if den == 0 then 1 else den
  match fmt with
  | .boolTy => if num == 0 then "False" else "True"
  | .int32 | .int64 =>
      if d == 1 then toString num
      else toString (num / Int.ofNat d)
  | _ =>
      if d == 1 then s!"{num}.0"
      else s!"({num}.0 / {d}.0)"

private structure CodegenSt where
  nextSsa : Nat := 0
  lines : Array String := #[]
  varEnv : List (Nat × String) := []
  tensorDecls : List TileTensorDecl := []
  gridAxes : Nat := 1
  deriving Inhabited

private def CodegenSt.freshVar (st : CodegenSt) (pfx : String := "t") : String × CodegenSt :=
  (s!"{pfx}_{st.nextSsa}", { st with nextSsa := st.nextSsa + 1 })

private def CodegenSt.emit (st : CodegenSt) (ln : String) : CodegenSt :=
  { st with lines := st.lines.push s!"    {ln}" }

private def CodegenSt.lookupVar (st : CodegenSt) (vid : Nat) : String :=
  match st.varEnv.find? (fun p => p.1 == vid) with
  | some (_, nm) => nm
  | none => "0.0"

private def tensorPtrIdent (decls : List TileTensorDecl) (tid : Nat) : String :=
  match decls.find? (fun d => d.id == tid) with
  | some d =>
      if d.name.isEmpty then s!"t{tid}_ptr" else sanitizeIdent d.name
  | none => s!"t{tid}_ptr"

private def tensorAccessKind (decls : List TileTensorDecl) (tid : Nat) : TileTensorAccess :=
  match decls.find? (fun d => d.id == tid) with
  | some d => d.access
  | none => .slice1D

private partial def emitTileExpr (st : CodegenSt) (e : TileExpr) : String × CodegenSt :=
  match e with
  | .input tid fmt hasMask pad axesMask =>
      let ptr := tensorPtrIdent st.tensorDecls tid
      let acc := tensorAccessKind st.tensorDecls tid
      let isDyn := axesMask != 0
      let (v, st1) := st.freshVar "ld"
      let addrExpr :=
        if !isDyn then
          s!"{ptr} + cta_idx"
        else
          match acc with
          | .channelDiv dp => s!"{ptr} + (offs // p{dp}) * stride_d + cta_idx * stride_b"
          | _ => s!"{ptr} + base + offs * stride_d"
      let loadCall :=
        if hasMask && isDyn then
          let oth := padToTritonExpr pad fmt
          s!"tl.load({addrExpr}, mask=mask, other={oth})"
        else
          s!"tl.load({addrExpr})"
      let line :=
        if hlFloatFmtBeq fmt .fp32 then
          s!"{v} = {loadCall}.to(tl.float32)"
        else if fmt.isFloating then
          s!"{v} = {loadCall}.to({hlFmtToTritonDtype fmt})"
        else
          s!"{v} = {loadCall}"
      (v, st1.emit line)

  | .scalarConst val fmt _ =>
      match val with
      | .laneIdx => ("offs", st)
      | .sliceLen =>
          let (v, st1) := st.freshVar "c"
          let rhs :=
            if fmt.isFloating then s!"N.to({hlFmtToTritonDtype fmt})" else "N"
          (v, st1.emit s!"{v} = {rhs}")
      | .param pid =>
          let (v, st1) := st.freshVar "c"
          (v, st1.emit s!"{v} = p{pid}")
      | .negInf => ("-float(\"inf\")", st)
      | .posInf => ("float(\"inf\")", st)
      | .rat num den => (formatRatLit num den fmt, st)

  | .broadcast arg _ =>
      emitTileExpr st arg

  | .cast arg targetFmt =>
      let (va, st1) := emitTileExpr st arg
      let (v, st2) := st1.freshVar "cast"
      let rhs :=
        match arg with
        | .scalarConst .laneIdx _ _ => s!"({va}).to({hlFmtToTritonDtype targetFmt})"
        | .scalarConst .. => s!"tl.full([], {va}, dtype={hlFmtToTritonDtype targetFmt})"
        | _ => s!"({va}).to({hlFmtToTritonDtype targetFmt})"
      (v, st2.emit s!"{v} = {rhs}")

  | .unary op arg =>
      let (va, st1) := emitTileExpr st arg
      let (v, st2) := st1.freshVar "un"
      let rhs :=
        match op with
        | .neg => s!"-({va})"
        | .abs => s!"tl.abs({va})"
        | .exp => s!"tl.exp({va})"
        | .exp2 => s!"tl.exp2({va})"
        | .log => s!"tl.log({va})"
        | .log2 => s!"tl.log2({va})"
        | .sqrt => s!"tl.sqrt({va})"
        | .rsqrt => s!"tl.rsqrt({va})"
        | .sigmoid => s!"tl.sigmoid({va})"
        | .silu => s!"({va}) * tl.sigmoid({va})"
        | .cos => s!"tl.cos({va})"
        | .sin => s!"tl.sin({va})"
      (v, st2.emit s!"{v} = {rhs}")

  | .binary op lhs rhs =>
      let (vl, st1) := emitTileExpr st lhs
      let (vr, st2) := emitTileExpr st1 rhs
      let (v, st3) := st2.freshVar "bin"
      let expr :=
        match op with
        | .add => s!"{vl} + {vr}"
        | .sub => s!"{vl} - {vr}"
        | .mul => s!"{vl} * {vr}"
        | .div => s!"{vl} / {vr}"
        | .max => s!"tl.maximum({vl}, {vr})"
        | .min => s!"tl.minimum({vl}, {vr})"
        | .eq => s!"({vl} == {vr})"
        | .ne => s!"({vl} != {vr})"
        | .lt => s!"({vl} < {vr})"
      (v, st3.emit s!"{v} = {expr}")

  | .whereExpr cond tVal fVal _ =>
      let (vc, st1) :=
        if cond == tileBoundsMaskExpr then ("mask", st)
        else emitTileExpr st cond
      let (vt, st2) := emitTileExpr st1 tVal
      let fValClean :=
        match fVal with
        | .scalarConst (.rat 0 _) _ _ =>
            if hlFloatFmtBeq tVal.inferFmt .boolTy then "False"
            else if tVal.inferFmt.isFloating then "0.0"
            else "0"
        | _ => ""
      let (vf, st3) :=
        if !fValClean.isEmpty then (fValClean, st2)
        else emitTileExpr st2 fVal
      let (v, st4) := st3.freshVar "wh"
      (v, st4.emit s!"{v} = tl.where({vc}, {vt}, {vf})")

  | .reduce kind arg _ =>
      let (va, st1) := emitTileExpr st arg
      let (v, st2) := st1.freshVar "red"
      let argExpr :=
        if hlReduceKindBeq kind .sum && hlFloatFmtBeq arg.inferFmt .boolTy then
          s!"{va}.to(tl.int32)"
        else va
      let fnNm :=
        match kind with
        | .sum => "tl.sum"
        | .max => "tl.max"
        | .min => "tl.min"
        | .prod => "tl.prod"
      (v, st2.emit s!"{v} = {fnNm}({argExpr}, axis=0)")

  | .scan kind arg =>
      let (va, st1) := emitTileExpr st arg
      match kind with
      | .cumsumFwd =>
          let (v, st2) := st1.freshVar "sc"
          (v, st2.emit s!"{v} = tl.cumsum({va}, axis=0)")
      | .cumsumRev =>
          let (v, st2) := st1.freshVar "sc"
          (v, st2.emit s!"{v} = tl.cumsum({va}, axis=0, reverse=True)")
      | .cumprodFwd =>
          let (v, st2) := st1.freshVar "sc"
          (v, st2.emit s!"{v} = tl.cumprod({va}, axis=0)")
      | .causalOnlineLse =>
          let (vInit, st2) := st1.freshVar "init_s"
          let (vm, st3) := st2.freshVar "m_sc"
          let (vs, st4) := st3.freshVar "s_sc"
          let (vOut, st5) := st4.freshVar "lse"
          let st6 := st5.emit s!"{vInit} = tl.where({va} == -float(\"inf\"), 0.0, 1.0)"
          let st7 := st6.emit s!"{vm}, {vs} = tl.associative_scan(({va}, {vInit}), axis=0, combine_fn=_oplean_lse_combine)"
          let st8 := st7.emit s!"{vOut} = tl.where({vm} == -float(\"inf\"), -float(\"inf\"), {vm} + tl.log({vs}))"
          (vOut, st8)

  | .dot lhs rhs acc _ =>
      let (vl, st1) := emitTileExpr st lhs
      let (vr, st2) := emitTileExpr st1 rhs
      let (va, st3) := emitTileExpr st2 acc
      let (v, st4) := st3.freshVar "dot"
      (v, st4.emit s!"{v} = tl.dot({vl}, {vr}, acc={va})")

  | .letBind vid rhs body =>
      let (vrhs, st1) := emitTileExpr st rhs
      let prevEnv := st1.varEnv
      let (vbody, st2) := emitTileExpr { st1 with varEnv := (vid, vrhs) :: prevEnv } body
      (vbody, { st2 with varEnv := prevEnv })

  | .varRef vid =>
      (st.lookupVar vid, st)

private def emitSingleTileKernelDef (tk : MathTileKernel) : String :=
  let ptrParams := tk.tensors.map (fun d =>
    if d.name.isEmpty then s!"t{d.id}_ptr" else sanitizeIdent d.name)
  let scalarParams := (List.range tk.paramCount).map (fun i => s!"p{i}")
  let sigParams := ptrParams ++ scalarParams ++ ["N", "stride_d", "stride_b", "BLOCK: tl.constexpr"]
  let preamble : List String :=
    let ctaLines :=
      if tk.gridAxes ≤ 1 then
        [
          "    pid0 = tl.program_id(0).to(tl.int64)",
          "    cta_idx = pid0"
        ]
      else if tk.gridAxes == 2 then
        [
          "    pid0 = tl.program_id(0).to(tl.int64)",
          "    pid1 = tl.program_id(1).to(tl.int64)",
          "    cta_idx = pid0 * tl.num_programs(1).to(tl.int64) + pid1"
        ]
      else
        [
          "    pid0 = tl.program_id(0).to(tl.int64)",
          "    pid1 = tl.program_id(1).to(tl.int64)",
          "    pid2 = tl.program_id(2).to(tl.int64)",
          "    cta_idx = (pid0 * tl.num_programs(1).to(tl.int64) + pid1) * tl.num_programs(2).to(tl.int64) + pid2"
        ]
    ctaLines ++ [
      "    base = cta_idx * stride_b",
      "    offs = tl.arange(0, BLOCK)",
      "    mask = offs < N"
    ]
  let initSt : CodegenSt := {
    tensorDecls := tk.tensors
    gridAxes := tk.gridAxes
  }
  let finalSt := tk.outputs.foldl (fun st (outTid, expr) =>
    let (vRes, st1) := emitTileExpr st expr
    let outPtr := tensorPtrIdent tk.tensors outTid
    let acc := tensorAccessKind tk.tensors outTid
    let outFmt := (tk.tensors.find? (fun d => d.id == outTid)).map (·.fmt) |>.getD expr.inferFmt
    let castVal :=
      if hlFloatFmtBeq outFmt (expr.inferFmt) || !outFmt.isFloating then vRes
      else s!"{vRes}.to({hlFmtToTritonDtype outFmt})"
    if expr.isTileExpr then
      st1.emit s!"tl.store({outPtr} + base + offs * stride_d, {castVal}, mask=mask)"
    else if acc == .scalarPerChannelAtomic then
      st1.emit s!"tl.atomic_add({outPtr} + cta_idx, {castVal})"
    else
      st1.emit s!"tl.store({outPtr} + cta_idx, {castVal})"
  ) initSt
  let defLine := s!"def {sanitizeIdent tk.name}({String.intercalate ", " sigParams}):"
  String.intercalate "\n" (["@triton.jit", defLine] ++ preamble ++ finalSt.lines.toList ++ [""])

private def lseHelperLines : List String :=
  [
    "@triton.jit",
    "def _oplean_lse_combine(m_a, s_a, m_b, s_b):",
    "    m_new = tl.maximum(m_a, m_b)",
    "    da = tl.where(m_a == -float(\"inf\"), 0.0, s_a * tl.exp(m_a - m_new))",
    "    db = tl.where(m_b == -float(\"inf\"), 0.0, s_b * tl.exp(m_b - m_new))",
    "    return m_new, da + db",
    ""
  ]

/-- Single universal Triton `@triton.jit` code generator for a `MathTileKernel` DAG. -/
def emitTileKernelTriton (tk : MathTileKernel) (headerComments : List String := []) : String :=
  let needLseHelper := tk.outputs.any (fun (_, e) => e.usesCausalOnlineLse)
  let hdr :=
    ["# Auto-generated by OpLean v2 Generic TileCodegen (MathTileIR -> Triton)"] ++
    headerComments.map (fun c => s!"# {c}") ++
    ["import triton", "import triton.language as tl", ""]
  let lseHelper := if needLseHelper then lseHelperLines else []
  String.intercalate "\n" (hdr ++ lseHelper) ++ emitSingleTileKernelDef tk

/-- Emits a single `.py` module containing all `MathTileKernel`s with shared imports and helpers. -/
def emitTileModuleTriton (tks : List MathTileKernel) (headerComments : List String := []) : String :=
  let needLseHelper := tks.any (fun tk => tk.outputs.any (fun (_, e) => e.usesCausalOnlineLse))
  let hdr :=
    ["# Auto-generated by OpLean v2 Generic TileCodegen (MathTileIR -> Triton)"] ++
    headerComments.map (fun c => s!"# {c}") ++
    ["import triton", "import triton.language as tl", ""]
  let lseHelper := if needLseHelper then lseHelperLines else []
  let defs := tks.map emitSingleTileKernelDef
  String.intercalate "\n" (hdr ++ lseHelper ++ defs)

end OpLeanTool
