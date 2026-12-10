/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Language.Ast
public import OpLean.Compiler.Language.Rep
public import OpLean.High.InflightScalarWg
public import OpLean.High.Auto.EpilogueSym
public import OpLean.High.InflightEmit
public import OpLean.High.InitFidelity
public import OpLean.High.EmittedProgress
public import OpLean.High.InflightSingleWave
public import OpLean.High.GemmAblationHoisted1Deep
public import OpLean.High.InflightMatrixKernels

/-!
# Verified Automatic Compiler for `gpu_program` ASTs (`OpLean.Compiler.Language.Compile`)

Compiles compiler-independent deep ASTs (`WordKernelAst`, `GemmKernelAst`, `LaneKernelAst`)
paired with an external hardware schedule `CompileConfig` directly down to certified RDNA3
`vk.emitted` binaries (`InflightFtRun vk.emitted` from **arbitrary** hardware launch states
`AbiLaunchAgree`, constructive non-vacuity, unconditional deadlock-free progress, and
`VerticalElfCoCertEmitted`), with **zero per-kernel functional proof** and **zero manual `hLower`**:

1. **Word-family compiler (`compileWordAst`)**:
   Compiles arbitrary `WordExpr` trees (loads, unary/binary FP32/U32 maps, FMA, cross-wave
   butterfly reductions, and arbitrarily nested scalar conditionals) at any power-of-two
   wavefront count `NW` (`cfg.numWaves`). Proved once by structural induction on `WordExpr`
   (`compileWordExpr_symStep_sound` → `compileWordAst_emitted_inflight_anyLaunch_sound`).
2. **Composable-epilogue cooperative GEMM compiler (`compileGemmAst`)**:
   Compiles `GemmKernelAst` with arbitrarily composed `EpilogueAst` trees and external
   schedule parameters (`gemmPipeDepth ∈ {1, 2}`, `hoistAddrs ∈ {false, true}`). Proved once
   by structural induction on `EpilogueAst` (`compileEpilogue_epStep_sound`,
   `compileEpilogue_collectLims`, `compileEpilogue_storeSites`, `compileEpilogue_smemReplays`
   → `compileGemmAst_emitted_inflight_anyLaunch_sound` &
   `compileGemmAst_id_1deep_emitted_inflight_anyLaunch_sound`).
3. **Single-wave Lane / LLM AST compiler (`compileLaneAst`)**:
   Compiles arbitrary `LStmt` lane programs into certified `vk.emitted` binaries under
   arbitrary hardware launch junk (`compileLaneAst_emitted_inflight_anyLaunch_sound`).
-/

@[expose] public section

namespace OpLean.Compiler.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite OpLean.High.Auto
open OpLean.High.Examples OpLean.Language OpLean.Llm

-- ===========================================================================
-- 1. Preset Hardware Schedule Configurations (`CompileConfig` from `Rep.lean`)
-- ===========================================================================

/-- Default 2-wave (64-lane) `CompileConfig` for word kernels. -/
def cfgWaves2 : CompileConfig :=
  { numWaves := 2 }

/-- Default 4-wave (128-lane) `CompileConfig` for word kernels. -/
def cfgWaves4 : CompileConfig :=
  { numWaves := 4 }

/-- Default 8-wave (256-lane) `CompileConfig` for word kernels. -/
def cfgWaves8 : CompileConfig :=
  { numWaves := 8 }

/-- Default 8-wave 2-deep hoisted-address `CompileConfig` for cooperative `128×128×32` GEMM. -/
def cfgGemm2DeepHoisted : CompileConfig :=
  { numWaves := 8, pipeDepth := 2, hoistAddrs := true }

/-- 8-wave 1-deep hoisted-address `CompileConfig` for cooperative `128×128` GEMM. -/
def cfgGemm1DeepHoisted : CompileConfig :=
  { numWaves := 8, pipeDepth := 1, hoistAddrs := true }

/-- 8-wave 1-deep unhoisted `CompileConfig` for cooperative `128×128` GEMM. -/
def cfgGemm1DeepUnhoisted : CompileConfig :=
  { numWaves := 8, pipeDepth := 1, hoistAddrs := false }

-- ===========================================================================
-- 2. Word-Family Automatic Verified Compiler (`compileWordAst`)
-- ===========================================================================

/-- Lower unary AST operator to `StrongIR` `HMapOp`. -/
def wordUnOpToHMapOp : WordUnOp → HMapOp
  | .exp2 => .exp
  | .rcp => .frcp

/-- Lower binary AST operator to `StrongIR` `HMapOp`. -/
def wordBinOpToHMapOp : WordBinOp → HMapOp
  | .uadd => .add
  | .umul => .mul
  | .uxor => .xor
  | .fadd => .fadd
  | .fsub => .fsub
  | .fmul => .fmul
  | .fmax => .fmax

/-- Lower butterfly reduction AST operator to `StrongIR` `HReduceKind`. -/
def wordRedOpToHReduceKind : WordRedOp → HReduceKind
  | .fsum => .sum
  | .usum => .sumU32

/-- Result of compiling a `WordExpr`: emitted `StrongIR` statement, destination tile register id,
and next unused virtual tile register id. -/
structure WordCompRes where
  stmt : HStmt
  dst : Nat
  next : Nat
  deriving Repr, DecidableEq

/-- Automatic register-allocating compiler from `WordExpr` to `WordCompRes`.
Writes only virtual tile registers in `[nextReg, next)` and emits no HBM stores. -/
def compileWordExpr (ctaThreads stages : Nat) : Nat → WordExpr → WordCompRes
  | nextReg, .input tid =>
      { stmt := .loadTile (.vec nextReg) tid ctaThreads 1 .b32,
        dst := nextReg,
        next := nextReg + 1 }
  | nextReg, .un op a =>
      let pa := compileWordExpr ctaThreads stages nextReg a
      { stmt := .seq pa.stmt (.tileMap (.vec pa.next) (wordUnOpToHMapOp op) [.vec pa.dst] 1),
        dst := pa.next,
        next := pa.next + 1 }
  | nextReg, .bin op a b =>
      let pa := compileWordExpr ctaThreads stages nextReg a
      let pb := compileWordExpr ctaThreads stages pa.next b
      { stmt := .seq pa.stmt (.seq pb.stmt
          (.tileMap (.vec pb.next) (wordBinOpToHMapOp op) [.vec pa.dst, .vec pb.dst] 1)),
        dst := pb.next,
        next := pb.next + 1 }
  | nextReg, .fma a b c =>
      let pa := compileWordExpr ctaThreads stages nextReg a
      let pb := compileWordExpr ctaThreads stages pa.next b
      let pc := compileWordExpr ctaThreads stages pb.next c
      { stmt := .seq pa.stmt (.seq pb.stmt (.seq pc.stmt
          (.tileMap (.vec pc.next) .fma [.vec pa.dst, .vec pb.dst, .vec pc.dst] 2))),
        dst := pc.next,
        next := pc.next + 1 }
  | nextReg, .reduce op a =>
      let pa := compileWordExpr ctaThreads stages nextReg a
      { stmt := .seq pa.stmt (.tileReduce (.vec pa.next) (.vec pa.dst) (wordRedOpToHReduceKind op) 1 stages),
        dst := pa.next,
        next := pa.next + 1 }
  | nextReg, .cond pid t e =>
      let pt := compileWordExpr ctaThreads stages nextReg t
      let pe := compileWordExpr ctaThreads stages nextReg e
      let d := max pt.next pe.next
      { stmt := .condBranch s!"cond_{pid}_{d}" pid
          (.seq pt.stmt (.tileMap (.vec d) .mov [.vec pt.dst] 0))
          (.seq pe.stmt (.tileMap (.vec d) .mov [.vec pe.dst] 0)),
        dst := d,
        next := d + 1 }

/-- Build `numInputs` read-only 1D `f32`/`u32` input tensors followed by 1 read-write output
tensor at index `numInputs`. -/
def mkWordTensors (numInputs : Nat) : List TensorLayout :=
  (List.range numInputs).map (fun i =>
    { name := s!"in{i}", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }) ++
  [{ name := "out", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false }]

/-- Compile a `WordKernelAst` under an external `CompileConfig` to a `StrongIR` `HKernel`. -/
def compileWordAst (w : WordKernelAst) (cfg : CompileConfig) (suffix : String := "") : HKernel where
  name := w.name ++ suffix
  «arch» := "gfx1100"
  dimParams := ["N"]
  tensors := mkWordTensors w.numInputs
  u32Params := if w.u32Params.isEmpty then ["n"] else w.u32Params
  smemTiles := []
  minWaves := cfg.numWaves
  blockDim := (32 * cfg.numWaves, 1, 1)
  «body» :=
    let ctaThreads := 32 * cfg.numWaves
    let stages := Nat.log2 ctaThreads
    let res := compileWordExpr ctaThreads stages 0 w.expr
    .parGrid "cta" [.param "N"] cfg.numWaves
      (.seq res.stmt (.storeTile (.vec res.dst) w.numInputs ctaThreads 1 .b32))

section WordSound

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
private theorem compileWordExpr_bounds (ctaThreads stages : Nat) :
    ∀ (e : WordExpr) (nextReg : Nat),
      nextReg ≤ (compileWordExpr ctaThreads stages nextReg e).dst ∧
      (compileWordExpr ctaThreads stages nextReg e).dst < (compileWordExpr ctaThreads stages nextReg e).next
  | .input _, nextReg => by simp [compileWordExpr]
  | .un _ a, nextReg => by
      have ha := compileWordExpr_bounds ctaThreads stages a nextReg
      simp only [compileWordExpr]; omega
  | .bin _ a b, nextReg => by
      have ha := compileWordExpr_bounds ctaThreads stages a nextReg
      have hb := compileWordExpr_bounds ctaThreads stages b (compileWordExpr ctaThreads stages nextReg a).next
      simp only [compileWordExpr]; omega
  | .fma a b c, nextReg => by
      have ha := compileWordExpr_bounds ctaThreads stages a nextReg
      have hb := compileWordExpr_bounds ctaThreads stages b (compileWordExpr ctaThreads stages nextReg a).next
      have hc := compileWordExpr_bounds ctaThreads stages c
        (compileWordExpr ctaThreads stages (compileWordExpr ctaThreads stages nextReg a).next b).next
      simp only [compileWordExpr]; omega
  | .reduce _ a, nextReg => by
      have ha := compileWordExpr_bounds ctaThreads stages a nextReg
      simp only [compileWordExpr]; omega
  | .cond _ t e, nextReg => by
      have ht := compileWordExpr_bounds ctaThreads stages t nextReg
      have he := compileWordExpr_bounds ctaThreads stages e nextReg
      simp only [compileWordExpr]; omega

private theorem evalHMapWord_un (op : WordUnOp) (x : BitVec 32) :
    evalHMapWord (wordUnOpToHMapOp op) x x x = op.eval x := by
  cases op <;> rfl

private theorem evalHMapWord_bin (op : WordBinOp) (a b : BitVec 32) :
    evalHMapWord (wordBinOpToHMapOp op) a b b = op.eval a b := by
  cases op <;> rfl

omit [OpLean.Lang.HwFp] in
theorem wordButterfly_eq_butterflyTree (op : WordRedOp) (f : Nat → BitVec 32) :
    ∀ k i, wordButterfly op f k i = butterflyTree (wordRedOpToHReduceKind op) f k i
  | 0, _ => rfl
  | k + 1, i => by
      cases op <;>
        simp [wordButterfly, WordRedOp.combine, wordRedOpToHReduceKind,
          butterflyTree, butterflyStepVal, HReduceKind.isFloat,
          wordButterfly_eq_butterflyTree]

/-- **Proved-once structural soundness of `compileWordExpr` against `WordSym.symStep`.**
Holds for **every** `WordExpr` tree (arbitrary operator depth, butterfly reductions, and
arbitrarily nested conditionals) with zero per-kernel proof! -/
theorem compileWordExpr_symStep_sound {NW stages : Nat}
    (hPow : 2 ^ (max 1 stages) = NW * 32) (ctaThreads : Nat) :
    ∀ (e : WordExpr) (nextReg : Nat) (a : Auto.WState),
      a.outs = [] →
      let res := compileWordExpr ctaThreads stages nextReg e
      ∃ a' : Auto.WState,
        symStep true res.stmt a = some a' ∧
        a'.outs = [] ∧
        (∀ r < nextReg, ∀ v, lookupReg a.regs r = some v →
          ∃ v', lookupReg a'.regs r = some v' ∧
            ∀ E i, v'.canonWg NW 32 E i = v.canonWg NW 32 E i) ∧
        (∃ vdst, lookupReg a'.regs res.dst = some vdst ∧
          ∀ E i, vdst.canonWg NW 32 E i =
            e.eval stages
              (fun tid j => E.hbm0 (hElemAddr64 (E.ptrs tid) E.wgX (NW * 32) E.loopOff j))
              E.u32s i) := by
  intro e
  induction e with
  | input tid =>
      intro nextReg a hOuts
      refine ⟨{ a with regs := (nextReg, .ld tid) :: a.regs }, ?_, hOuts, ?_, ?_⟩
      · simp [compileWordExpr, symStep, hOuts, TileReg.vec]
      · intro r hr v hlv
        exact ⟨v, by simp [lookupReg_cons, Nat.ne_of_gt hr, hlv], fun _ _ => rfl⟩
      · exact ⟨.ld tid, by simp [compileWordExpr, lookupReg_cons], fun _ _ => rfl⟩
  | un op x ih =>
      intro nextReg a hOuts
      have hbx := compileWordExpr_bounds ctaThreads stages x nextReg
      obtain ⟨a1, hSym1, hOuts1, hPres1, vx, hVx, hValX⟩ := ih nextReg a hOuts
      refine ⟨{ a1 with regs :=
          ((compileWordExpr ctaThreads stages nextReg x).next,
            .map (wordUnOpToHMapOp op) vx vx vx) :: a1.regs },
        ?_, hOuts1, ?_, ?_⟩
      · simp only [compileWordExpr, symStep, Option.bind_eq_some_iff]
        refine ⟨a1, hSym1, ?_⟩
        simp [TileReg.vec, hVx]
      · intro r hr v hlv
        obtain ⟨v1, hl1, heq1⟩ := hPres1 r hr v hlv
        have hne : (compileWordExpr ctaThreads stages nextReg x).next ≠ r := by omega
        exact ⟨v1, by simp [lookupReg_cons, hne, hl1], heq1⟩
      · refine ⟨.map (wordUnOpToHMapOp op) vx vx vx, by simp [compileWordExpr, lookupReg_cons],
          fun E i => ?_⟩
        simp only [WE.canonWg, hValX E i, WordExpr.eval, evalHMapWord_un]
  | bin op x y ihx ihy =>
      intro nextReg a hOuts
      have hbx := compileWordExpr_bounds ctaThreads stages x nextReg
      have hby := compileWordExpr_bounds ctaThreads stages y
        (compileWordExpr ctaThreads stages nextReg x).next
      obtain ⟨a1, hSym1, hOuts1, hPres1, vx, hVx, hValX⟩ := ihx nextReg a hOuts
      obtain ⟨a2, hSym2, hOuts2, hPres2, vy, hVy, hValY⟩ :=
        ihy (compileWordExpr ctaThreads stages nextReg x).next a1 hOuts1
      obtain ⟨vx', hVx', hEqVx⟩ := hPres2 _ hbx.2 vx hVx
      refine ⟨{ a2 with regs :=
          ((compileWordExpr ctaThreads stages
            (compileWordExpr ctaThreads stages nextReg x).next y).next,
            .map (wordBinOpToHMapOp op) vx' vy vy) :: a2.regs },
        ?_, hOuts2, ?_, ?_⟩
      · simp only [compileWordExpr, symStep, Option.bind_eq_some_iff]
        refine ⟨a1, hSym1, a2, hSym2, ?_⟩
        simp [TileReg.vec, hVx', hVy]
      · intro r hr v hlv
        obtain ⟨v1, hl1, heq1⟩ := hPres1 r hr v hlv
        obtain ⟨v2, hl2, heq2⟩ := hPres2 r (by omega) v1 hl1
        have hne : (compileWordExpr ctaThreads stages
            (compileWordExpr ctaThreads stages nextReg x).next y).next ≠ r := by omega
        exact ⟨v2, by simp [lookupReg_cons, hne, hl2], fun E i => (heq2 E i).trans (heq1 E i)⟩
      · refine ⟨.map (wordBinOpToHMapOp op) vx' vy vy, by simp [compileWordExpr, lookupReg_cons],
          fun E i => ?_⟩
        simp only [WE.canonWg, hEqVx E i, hValX E i, hValY E i, WordExpr.eval, evalHMapWord_bin]
  | fma x y z ihx ihy ihz =>
      intro nextReg a hOuts
      have hbx := compileWordExpr_bounds ctaThreads stages x nextReg
      have hby := compileWordExpr_bounds ctaThreads stages y
        (compileWordExpr ctaThreads stages nextReg x).next
      have hbz := compileWordExpr_bounds ctaThreads stages z
        (compileWordExpr ctaThreads stages (compileWordExpr ctaThreads stages nextReg x).next y).next
      obtain ⟨a1, hSym1, hOuts1, hPres1, vx, hVx, hValX⟩ := ihx nextReg a hOuts
      obtain ⟨a2, hSym2, hOuts2, hPres2, vy, hVy, hValY⟩ :=
        ihy (compileWordExpr ctaThreads stages nextReg x).next a1 hOuts1
      obtain ⟨a3, hSym3, hOuts3, hPres3, vz, hVz, hValZ⟩ :=
        ihz (compileWordExpr ctaThreads stages (compileWordExpr ctaThreads stages nextReg x).next y).next
          a2 hOuts2
      obtain ⟨vx1, hVx1, hEqVx1⟩ := hPres2 _ hbx.2 vx hVx
      obtain ⟨vx2, hVx2, hEqVx2⟩ := hPres3 _ (by omega) vx1 hVx1
      obtain ⟨vy2, hVy2, hEqVy2⟩ := hPres3 _ hby.2 vy hVy
      refine ⟨{ a3 with regs :=
          ((compileWordExpr ctaThreads stages
            (compileWordExpr ctaThreads stages
              (compileWordExpr ctaThreads stages nextReg x).next y).next z).next,
            .map .fma vx2 vy2 vz) :: a3.regs },
        ?_, hOuts3, ?_, ?_⟩
      · simp only [compileWordExpr, symStep, Option.bind_eq_some_iff]
        refine ⟨a1, hSym1, a2, hSym2, a3, hSym3, ?_⟩
        simp [TileReg.vec, hVx2, hVy2, hVz]
      · intro r hr v hlv
        obtain ⟨v1, hl1, heq1⟩ := hPres1 r hr v hlv
        obtain ⟨v2, hl2, heq2⟩ := hPres2 r (by omega) v1 hl1
        obtain ⟨v3, hl3, heq3⟩ := hPres3 r (by omega) v2 hl2
        have hne : (compileWordExpr ctaThreads stages
            (compileWordExpr ctaThreads stages
              (compileWordExpr ctaThreads stages nextReg x).next y).next z).next ≠ r := by omega
        exact ⟨v3, by simp [lookupReg_cons, hne, hl3],
          fun E i => ((heq3 E i).trans (heq2 E i)).trans (heq1 E i)⟩
      · refine ⟨.map .fma vx2 vy2 vz, by simp [compileWordExpr, lookupReg_cons], fun E i => ?_⟩
        simp only [WE.canonWg, hEqVx2 E i, hEqVx1 E i, hValX E i, hEqVy2 E i, hValY E i, hValZ E i,
          WordExpr.eval, evalHMapWord, lowerMapOp, bvEvalValuOp]
  | reduce op x ih =>
      intro nextReg a hOuts
      have hbx := compileWordExpr_bounds ctaThreads stages x nextReg
      obtain ⟨a1, hSym1, hOuts1, hPres1, vx, hVx, hValX⟩ := ih nextReg a hOuts
      refine ⟨{ a1 with regs :=
          ((compileWordExpr ctaThreads stages nextReg x).next,
            .bfly (wordRedOpToHReduceKind op) stages vx) :: a1.regs },
        ?_, hOuts1, ?_, ?_⟩
      · simp only [compileWordExpr, symStep, Option.bind_eq_some_iff]
        refine ⟨a1, hSym1, ?_⟩
        simp [TileReg.vec, hVx]
      · intro r hr v hlv
        obtain ⟨v1, hl1, heq1⟩ := hPres1 r hr v hlv
        have hne : (compileWordExpr ctaThreads stages nextReg x).next ≠ r := by omega
        exact ⟨v1, by simp [lookupReg_cons, hne, hl1], heq1⟩
      · refine ⟨.bfly (wordRedOpToHReduceKind op) stages vx,
          by simp [compileWordExpr, lookupReg_cons], fun E i => ?_⟩
        simp only [WE.canonWg, hPow, ↓reduceIte, WordExpr.eval]
        have hfun : (fun j => vx.canonWg NW 32 E j) =
            (fun j => x.eval stages
              (fun tid k => E.hbm0 (hElemAddr64 (E.ptrs tid) E.wgX (NW * 32) E.loopOff k))
              E.u32s j) := funext (hValX E)
        rw [hfun, ← wordButterfly_eq_butterflyTree]
  | cond pid t e iht ihe =>
      intro nextReg a hOuts
      have hbt := compileWordExpr_bounds ctaThreads stages t nextReg
      have hbe := compileWordExpr_bounds ctaThreads stages e nextReg
      obtain ⟨at1, hSymT, hOutsT, hPresT, vt, hVt, hValT⟩ := iht nextReg a hOuts
      obtain ⟨ae1, hSymE, hOutsE, hPresE, ve, hVe, hValE⟩ := ihe nextReg a hOuts
      let d := max (compileWordExpr ctaThreads stages nextReg t).next
                   (compileWordExpr ctaThreads stages nextReg e).next
      let at2 : Auto.WState := { at1 with regs := (d, .map .mov vt vt vt) :: at1.regs }
      let ae2 : Auto.WState := { ae1 with regs := (d, .map .mov ve ve ve) :: ae1.regs }
      refine ⟨{ regs := mergeRegs pid ae2.regs at2.regs, outs := [] }, ?_, rfl, ?_, ?_⟩
      · simp only [compileWordExpr, symStep, Option.bind_eq_some_iff]
        refine ⟨at2, ⟨at1, hSymT, by simp [TileReg.vec, hVt, at2, d]⟩,
                ae2, ⟨ae1, hSymE, by simp [TileReg.vec, hVe, ae2, d]⟩, ?_⟩
        simp [at2, ae2, hOutsT, hOutsE, mergeOuts]
      · intro r hr v hlv
        obtain ⟨vt_r, hlt_r, heqt_r⟩ := hPresT r hr v hlv
        obtain ⟨ve_r, hle_r, heqe_r⟩ := hPresE r hr v hlv
        have hne : d ≠ r := by omega
        have hlt2 : lookupReg at2.regs r = some vt_r := by simp [at2, lookupReg_cons, hne, hlt_r]
        have hle2 : lookupReg ae2.regs r = some ve_r := by simp [ae2, lookupReg_cons, hne, hle_r]
        refine ⟨.cond pid vt_r ve_r, ?_, fun E i => ?_⟩
        · rw [lookupReg_mergeRegs, hlt2, Option.bind_some, hle2, Option.map_some]
        · simp only [WE.canonWg, heqt_r E i, heqe_r E i, ite_self]
      · have hlt_d : lookupReg at2.regs d = some (.map .mov vt vt vt) := by
          simp [at2, lookupReg_cons]
        have hle_d : lookupReg ae2.regs d = some (.map .mov ve ve ve) := by
          simp [ae2, lookupReg_cons]
        refine ⟨.cond pid (.map .mov vt vt vt) (.map .mov ve ve ve), ?_, fun E i => ?_⟩
        · show lookupReg (mergeRegs pid ae2.regs at2.regs) d = _
          rw [lookupReg_mergeRegs, hlt_d, Option.bind_some, hle_d, Option.map_some]
        · simp only [WE.canonWg, evalHMapWord, lowerMapOp, bvEvalValuOp,
            hValT E i, hValE E i, WordExpr.eval]

/-- Proved-once symbolic evaluation of `compileWordAst` produces the single output store
`[.full w.numInputs v]` whose canonical value equals `w.expr.eval`. -/
theorem compileWordAst_symStep_sound (w : WordKernelAst) (cfg : CompileConfig)
    (suffix : String := "") {NW : Nat}
    (hNW : cfg.numWaves = NW)
    (hPow : 2 ^ (max 1 (Nat.log2 (32 * NW))) = NW * 32) :
    ∃ v : WE,
      (symStep true (compileWordAst w cfg suffix).body {}).map Auto.WState.outs =
        some [.full w.numInputs v] ∧
      ∀ E i, v.canonWg NW 32 E i =
        w.expr.eval (Nat.log2 (32 * NW))
          (fun tid j => E.hbm0 (hElemAddr64 (E.ptrs tid) E.wgX (NW * 32) E.loopOff j))
          E.u32s i := by
  subst hNW
  obtain ⟨a1, hSym1, hOuts1, _, vdst, hVdst, hVal⟩ :=
    compileWordExpr_symStep_sound hPow (32 * cfg.numWaves) w.expr 0 {} rfl
  refine ⟨vdst, ?_, hVal⟩
  simp only [compileWordAst, symStep, Option.map_eq_some_iff, Option.bind_eq_some_iff]
  refine ⟨{ a1 with outs := [.full w.numInputs vdst] }, ?_, rfl⟩
  refine ⟨a1, hSym1, ?_⟩
  simp [TileReg.vec, hVdst, hOuts1]

/-- **End-to-end verified compiler theorem for `WordKernelAst` on `vk.emitted` from ANY hardware
launch state `stLaunch` (`AbiLaunchAgree`).**

Zero per-kernel functional proof and zero manual `hLower`: any `WordKernelAst` compiled with
`compileWordAst w cfg suffix` into a `VerifiedKernel` passing the decidable gates `inflightCheck`,
`laneAsyncCheck`, and `defUseOk` automatically satisfies:
1. **Bit-exact functional correctness + HBM frame** on EVERY complete free-running asynchronous
   in-flight run `InflightFtRun vk.emitted stLaunch stF` from arbitrary uninitialized non-ABI
   registers / `scc` / padding SGPRs;
2. **Constructive non-vacuity**: a complete `InflightFtRun vk.emitted stLaunch stF` actually exists;
3. **Unconditional deadlock-free progress** (`inflightFt_progress`); and
4. **Full ELF64 `.co` vertical certification** (`VerticalElfCoCertEmitted vk noteBytes`). -/
theorem compileWordAst_emitted_inflight_anyLaunch_sound
    (w : WordKernelAst) (cfg : CompileConfig) (suffix : String := "") {NW : Nat}
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hNW : cfg.numWaves = NW)
    (hPow : 2 ^ (max 1 (Nat.log2 (32 * NW))) = NW * 32)
    (hVk : vk.kernel = lowerHKernel (compileWordAst w cfg suffix))
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hC : (compileWordAst w cfg suffix).laneAsyncCheck NW = true)
    (hDU : vk.defUseOk = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (compileWordAst w cfg suffix) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated (compileWordAst w cfg suffix) NW ptrs wgX)
    (stLaunch : BvWorkgroupState NW 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let stages := Nat.log2 (32 * NW)
    let inputs : Nat → Nat → BitVec 32 := fun tid j =>
      hbmInit (hElemAddr64 (ptrs tid) wgX (NW * 32) 0 j)
    (∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted stLaunch stF →
      (∀ (wave : Fin NW) (l : Fin 32),
        stF.hbm (hElemAddr64 (ptrs w.numInputs) wgX (NW * 32) 0 (wave.val * 32 + l.val)) =
          w.expr.eval stages inputs u32s (wave.val * 32 + l.val)) ∧
      (∀ a : BitVec 64,
        (∀ (wave : Fin NW) (l : Fin 32),
          a ≠ hElemAddr64 (ptrs w.numInputs) wgX (NW * 32) 0 (wave.val * 32 + l.val)) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState NW 32, InflightFtRun vk.emitted stLaunch stF) ∧
    (∀ s : InflightState NW 32,
      (∃ wave : Fin NW, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep vk.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted vk noteBytes) := by
  intro stages inputs
  let hk := compileWordAst w cfg suffix
  obtain ⟨v, hSym, hVal⟩ := compileWordAst_symStep_sound w cfg suffix hNW hPow
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hSymF, hOutsF⟩ := hSym
  have hExec : HWgExec hk NW 32 0 hk.body
      ⟨hbmInit, fun _ => 0#32, wgX, ptrs, u32s, fun _ _ _ => 0#32⟩
      (fun st => StoresWg NW 32 (initEnv hbmInit ptrs u32s wgX) aF.outs st.hbm) :=
    symStep_wg_sound NW 32 (initEnv hbmInit ptrs u32s wgX) hk hk.body {} aF hSymF _ _
      (initAbsWg NW 32 hbmInit ptrs u32s wgX) (fun _ h => h.2.2.2.2)
  have hCert0 : LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF bvF ∧
        StoresWg NW 32 (initEnv hbmInit ptrs u32s wgX) aF.outs hstF.hbm) :=
    lockTraceCert_of_wg hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep hExec
  have habi : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk
    rw [hVk]; rfl
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF bvF ∧
        StoresWg NW 32 (initEnv hbmInit ptrs u32s wgX) aF.outs hstF.hbm) := by
    rw [habi, hVk]; exact hCert0
  have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbmInit (fun _ => 0#32)
      kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch
  have hCertLds : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbmInit (fun _ => 0#32) kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF bvF ∧
        StoresWg NW 32 (initEnv hbmInit ptrs u32s wgX) aF.outs hstF.hbm) := by
    simpa using hCert
  refine ⟨fun stF hRun => ?_, ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  · obtain ⟨stF₀, hHbmEq, _, hstF, hm, hSt⟩ :=
      inflightFt_emitted_anyLaunch_of_lockTraceCert vk hI hDU hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCert hLaunch hRun
    rw [hOutsF] at hSt
    obtain ⟨h0, hh0, hValW, hFr⟩ := hSt
    refine ⟨fun wave l => ?_, fun a ha => ?_⟩
    · rw [hHbmEq, hm.hbm_eq, hValW wave l, evalWg_eq_canonWg NW 32 _ (Fin.pos l)]
      exact hVal (initEnv hbmInit ptrs u32s wgX) (wave.val * 32 + l.val)
    · rw [hHbmEq, hm.hbm_eq]
      exact (hFr a ha).trans (congrFun hh0 a)
  · obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_exists vk hI hDU hbmInit (fun _ => 0#32) kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCertLds hLds
    exact ⟨stF, hRunEx⟩

end WordSound

-- ===========================================================================
-- 3. Composable-Epilogue Cooperative GEMM Compiler (`compileGemmAst`)
-- ===========================================================================

/-- Scratch tile used for uniform parameter / zero broadcast in compiled GEMM epilogues. -/
def epilogueScratch : TileReg := .vec 0 8

/-- Automatic compiler from arbitrarily composed `EpilogueAst` to `StrongIR` `HStmt`. -/
def compileEpilogue : EpilogueAst → HStmt
  | .id => .skip
  | .relu =>
      .seq (.tileZero epilogueScratch)
        (AccOp.scr .fmax epilogueScratch 1).toStmt
  | .exp2 =>
      (AccOp.self .exp 1).toStmt
  | .square =>
      (AccOp.self .fmul 1).toStmt
  | .scale p =>
      .seq (.tileMapElem epilogueScratch .mov (.u32Param (3 + p)) (.reg epilogueScratch) 0)
        (AccOp.scr .fmul epilogueScratch 1).toStmt
  | .bias p =>
      .seq (.tileMapElem epilogueScratch .mov (.u32Param (3 + p)) (.reg epilogueScratch) 0)
        (AccOp.scr .fadd epilogueScratch 1).toStmt
  | .clampLo p =>
      .seq (.tileMapElem epilogueScratch .mov (.u32Param (3 + p)) (.reg epilogueScratch) 0)
        (AccOp.scr .fmax epilogueScratch 1).toStmt
  | .seq e₁ e₂ =>
      .seq (compileEpilogue e₁) (compileEpilogue e₂)

/-- Standard 8-wave `2×4` matrix address hoisting specification for `128×128` WMMA GEMM. -/
def gemm128HoistSpec : MatrixAddrHoistSpec where
  ctaTileWaves := 8
  ldParamId := 0
  waveRowColShift := 1
  waveRowStride := 2
  waveColMask := 1
  waveColStride := 4

/-- Compile a `GemmKernelAst` paired with an external `CompileConfig` into a `StrongIR` `HKernel`.
* `pipeDepth = 1` (with `epilogue = .id` and `extraParams = []`): emits the 1-deep `2×4`
  `128×128` WMMA GEMM in either hoisted (`hoistAddrs = true`) or unhoisted (`hoistAddrs = false`) mode.
* `pipeDepth = 2` (or any non-trivial epilogue): emits the 8-wave, 2-deep VMEM-prefetched,
  hoisted-address, 120-VGPR `128×128×32` WMMA GEMM with the compiled `EpilogueAst` fused before store! -/
def compileGemmAst (g : GemmKernelAst) (cfg : CompileConfig) (suffix : String := "") : HKernel :=
  let kname := g.name ++ suffix
  if cfg.pipeDepth == 1 && g.epilogue == .id && g.extraParams.isEmpty then
    mkGemm128Ablation1DeepHK kname (if cfg.hoistAddrs then some gemm128HoistSpec else none)
  else
    mkFastGemm128HK kname (kname ++ "_grid") g.extraParams (some (compileEpilogue g.epilogue))

section GemmSound

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
private theorem acc8Op?_self_exp :
    acc8Op? (AccOp.self .exp 1).toStmt = some (.self .exp 1) := by decide

omit [OpLean.Lang.HwFp] in
private theorem acc8Op?_self_fmul :
    acc8Op? (AccOp.self .fmul 1).toStmt = some (.self .fmul 1) := by decide

omit [OpLean.Lang.HwFp] in
private theorem acc8Op?_scr_fmax :
    acc8Op? (AccOp.scr .fmax epilogueScratch 1).toStmt = some (.scr .fmax epilogueScratch 1) := by decide

omit [OpLean.Lang.HwFp] in
private theorem acc8Op?_scr_fmul :
    acc8Op? (AccOp.scr .fmul epilogueScratch 1).toStmt = some (.scr .fmul epilogueScratch 1) := by decide

omit [OpLean.Lang.HwFp] in
private theorem acc8Op?_scr_fadd :
    acc8Op? (AccOp.scr .fadd epilogueScratch 1).toStmt = some (.scr .fadd epilogueScratch 1) := by decide

omit [OpLean.Lang.HwFp] in
private theorem acc8Op?_not_tileMapElem {s₁ s₂ : HStmt}
    (h : ∀ d op a b f, s₁ ≠ .tileMapElem d op a b f) :
    acc8Op? (.seq s₁ s₂) = none := by
  unfold acc8Op?
  cases s₁ with
  | tileMapElem d op a b f => exact absurd rfl (h d op a b f)
  | _ => rfl

omit [OpLean.Lang.HwFp] in
private theorem acc8Op?_mov_scratch (p : Nat) (s₂ : HStmt) :
    acc8Op? (.seq (.tileMapElem epilogueScratch .mov (.u32Param p) (.reg epilogueScratch) 0) s₂) = none := by
  unfold acc8Op?
  simp only [List.find?_cons, List.find?_nil]
  have h1 : decide (HStmt.seq (.tileMapElem epilogueScratch .mov (.u32Param p) (.reg epilogueScratch) 0) s₂ =
      (AccOp.self .mov 0).toStmt) = false := by
    simp [AccOp.toStmt, mkFastAcc8Seq, epilogueScratch]
  have h2 : decide (HStmt.seq (.tileMapElem epilogueScratch .mov (.u32Param p) (.reg epilogueScratch) 0) s₂ =
      (AccOp.scr .mov epilogueScratch 0).toStmt) = false := by
    simp [AccOp.toStmt, mkFastAcc8Seq, epilogueScratch]
  simp [h1, h2]

omit [OpLean.Lang.HwFp] in
private theorem compileEpilogue_ne_tileMapElem (e : EpilogueAst) :
    ∀ d op a b f, compileEpilogue e ≠ .tileMapElem d op a b f := by
  cases e <;> intro d op a b f <;> simp [compileEpilogue, AccOp.toStmt, mkFastAcc8Seq]

omit [OpLean.Lang.HwFp] in
private theorem epilogueScratch_ok : scratchOk epilogueScratch = true := by decide

/-- **Proved-once structural soundness of `compileEpilogue` against `EpilogueSym.epStep`.**
Holds for **every** arbitrarily nested `EpilogueAst`! -/
theorem compileEpilogue_epStep_sound :
    ∀ (e : EpilogueAst) (a : EpState),
      ∃ a' : EpState,
        epStep (compileEpilogue e) a = some a' ∧
        ∀ (u32s : Nat → BitVec 32) (x : BitVec 32),
          a'.acc.interp u32s x = e.eval u32s (a.acc.interp u32s x)
  | .id, a =>
      ⟨a, rfl, fun _ _ => rfl⟩
  | .exp2, a =>
      ⟨{ a with acc := .un .exp a.acc }, by
        change epStep (AccOp.self .exp 1).toStmt a = _
        have hSeq : ∃ s₁ s₂, (AccOp.self .exp 1).toStmt = .seq s₁ s₂ := ⟨_, _, rfl⟩
        rcases hSeq with ⟨s₁, s₂, hEq⟩
        have hAcc := acc8Op?_self_exp
        rw [hEq] at hAcc ⊢
        simp [epStep, hAcc, epAcc8, HMapOp.isUnaryWgMat],
       fun _ _ => rfl⟩
  | .square, a =>
      ⟨{ a with acc := .binSelf .fmul a.acc }, by
        change epStep (AccOp.self .fmul 1).toStmt a = _
        have hSeq : ∃ s₁ s₂, (AccOp.self .fmul 1).toStmt = .seq s₁ s₂ := ⟨_, _, rfl⟩
        rcases hSeq with ⟨s₁, s₂, hEq⟩
        have hAcc := acc8Op?_self_fmul
        rw [hEq] at hAcc ⊢
        simp [epStep, hAcc, epAcc8, HMapOp.isUnaryWgMat, HMapOp.isBinaryWgMat],
       fun _ _ => rfl⟩
  | .relu, a =>
      let a1 : EpState := { a with scratch := setScratch epilogueScratch .zero a.scratch }
      ⟨{ a1 with acc := .binC .fmax a.acc .zero }, by
        have hNone : acc8Op? (.seq (.tileZero epilogueScratch)
            (AccOp.scr .fmax epilogueScratch 1).toStmt) = none :=
          acc8Op?_not_tileMapElem (fun _ _ _ _ _ h => by cases h)
        have hStep1 : epStep (.tileZero epilogueScratch) a = some a1 := by
          simp [epStep, epLeaf, epilogueScratch_ok, a1]
        have hStep2 : epStep (AccOp.scr .fmax epilogueScratch 1).toStmt a1 =
            some { a1 with acc := .binC .fmax a.acc .zero } := by
          have hSeq : ∃ s₁ s₂, (AccOp.scr .fmax epilogueScratch 1).toStmt = .seq s₁ s₂ := ⟨_, _, rfl⟩
          rcases hSeq with ⟨s₁, s₂, hEq⟩
          have hAcc := acc8Op?_scr_fmax
          rw [hEq] at hAcc ⊢
          simp [epStep, hAcc, epAcc8, HMapOp.isUnaryWgMat, HMapOp.isBinaryWgMat,
            a1, setScratch, lookupScratch]
        simp only [compileEpilogue, epStep, hNone, Option.bind_eq_some_iff]
        exact ⟨a1, hStep1, hStep2⟩,
       fun _ _ => rfl⟩
  | .scale p, a =>
      let a1 : EpState := { a with scratch := setScratch epilogueScratch (.u32 (3 + p)) a.scratch }
      ⟨{ a1 with acc := .binC .fmul a.acc (.u32 (3 + p)) }, by
        have hNone := acc8Op?_mov_scratch (3 + p) (AccOp.scr .fmul epilogueScratch 1).toStmt
        have hStep1 : epStep (.tileMapElem epilogueScratch .mov (.u32Param (3 + p))
            (.reg epilogueScratch) 0) a = some a1 := by
          simp [epStep, epLeaf, epilogueScratch_ok, a1]
        have hStep2 : epStep (AccOp.scr .fmul epilogueScratch 1).toStmt a1 =
            some { a1 with acc := .binC .fmul a.acc (.u32 (3 + p)) } := by
          have hSeq : ∃ s₁ s₂, (AccOp.scr .fmul epilogueScratch 1).toStmt = .seq s₁ s₂ := ⟨_, _, rfl⟩
          rcases hSeq with ⟨s₁, s₂, hEq⟩
          have hAcc := acc8Op?_scr_fmul
          rw [hEq] at hAcc ⊢
          simp [epStep, hAcc, epAcc8, HMapOp.isUnaryWgMat, HMapOp.isBinaryWgMat,
            a1, setScratch, lookupScratch]
        simp only [compileEpilogue, epStep, hNone, Option.bind_eq_some_iff]
        exact ⟨a1, hStep1, hStep2⟩,
       fun _ _ => rfl⟩
  | .bias p, a =>
      let a1 : EpState := { a with scratch := setScratch epilogueScratch (.u32 (3 + p)) a.scratch }
      ⟨{ a1 with acc := .binC .fadd a.acc (.u32 (3 + p)) }, by
        have hNone := acc8Op?_mov_scratch (3 + p) (AccOp.scr .fadd epilogueScratch 1).toStmt
        have hStep1 : epStep (.tileMapElem epilogueScratch .mov (.u32Param (3 + p))
            (.reg epilogueScratch) 0) a = some a1 := by
          simp [epStep, epLeaf, epilogueScratch_ok, a1]
        have hStep2 : epStep (AccOp.scr .fadd epilogueScratch 1).toStmt a1 =
            some { a1 with acc := .binC .fadd a.acc (.u32 (3 + p)) } := by
          have hSeq : ∃ s₁ s₂, (AccOp.scr .fadd epilogueScratch 1).toStmt = .seq s₁ s₂ := ⟨_, _, rfl⟩
          rcases hSeq with ⟨s₁, s₂, hEq⟩
          have hAcc := acc8Op?_scr_fadd
          rw [hEq] at hAcc ⊢
          simp [epStep, hAcc, epAcc8, HMapOp.isUnaryWgMat, HMapOp.isBinaryWgMat,
            a1, setScratch, lookupScratch]
        simp only [compileEpilogue, epStep, hNone, Option.bind_eq_some_iff]
        exact ⟨a1, hStep1, hStep2⟩,
       fun _ _ => rfl⟩
  | .clampLo p, a =>
      let a1 : EpState := { a with scratch := setScratch epilogueScratch (.u32 (3 + p)) a.scratch }
      ⟨{ a1 with acc := .binC .fmax a.acc (.u32 (3 + p)) }, by
        have hNone := acc8Op?_mov_scratch (3 + p) (AccOp.scr .fmax epilogueScratch 1).toStmt
        have hStep1 : epStep (.tileMapElem epilogueScratch .mov (.u32Param (3 + p))
            (.reg epilogueScratch) 0) a = some a1 := by
          simp [epStep, epLeaf, epilogueScratch_ok, a1]
        have hStep2 : epStep (AccOp.scr .fmax epilogueScratch 1).toStmt a1 =
            some { a1 with acc := .binC .fmax a.acc (.u32 (3 + p)) } := by
          have hSeq : ∃ s₁ s₂, (AccOp.scr .fmax epilogueScratch 1).toStmt = .seq s₁ s₂ := ⟨_, _, rfl⟩
          rcases hSeq with ⟨s₁, s₂, hEq⟩
          have hAcc := acc8Op?_scr_fmax
          rw [hEq] at hAcc ⊢
          simp [epStep, hAcc, epAcc8, HMapOp.isUnaryWgMat, HMapOp.isBinaryWgMat,
            a1, setScratch, lookupScratch]
        simp only [compileEpilogue, epStep, hNone, Option.bind_eq_some_iff]
        exact ⟨a1, hStep1, hStep2⟩,
       fun _ _ => rfl⟩
  | .seq e₁ e₂, a => by
      obtain ⟨a1, h1, hf1⟩ := compileEpilogue_epStep_sound e₁ a
      obtain ⟨a2, h2, hf2⟩ := compileEpilogue_epStep_sound e₂ a1
      have hNone := acc8Op?_not_tileMapElem (compileEpilogue_ne_tileMapElem e₁) (s₂ := compileEpilogue e₂)
      refine ⟨a2, ?_, fun u32s x => ?_⟩
      · simp only [compileEpilogue, epStep, hNone, Option.bind_eq_some_iff]
        exact ⟨a1, h1, h2⟩
      · rw [hf2 u32s x, hf1 u32s x]; rfl

omit [OpLean.Lang.HwFp] in
/-- Proved once: `compileEpilogue` contains no pipelined loops (`collectPipelinedLoopLims` is identity). -/
theorem compileEpilogue_collectLims (params : List String) (u32s : Nat → BitVec 32) :
    ∀ (e : EpilogueAst) (lims : Nat → BitVec 32),
      collectPipelinedLoopLims params u32s (compileEpilogue e) lims = lims
  | .id, _ => rfl
  | .relu, _ => rfl
  | .exp2, _ => rfl
  | .square, _ => rfl
  | .scale _, _ => rfl
  | .bias _, _ => rfl
  | .clampLo _, _ => rfl
  | .seq e₁ e₂, lims => by
      simp only [compileEpilogue, collectPipelinedLoopLims,
        compileEpilogue_collectLims params u32s e₁,
        compileEpilogue_collectLims params u32s e₂]

omit [OpLean.Lang.HwFp] in
/-- Proved once: `compileEpilogue` emits zero matrix stores. -/
theorem compileEpilogue_storeSites : ∀ (e : EpilogueAst), (compileEpilogue e).storeSites = []
  | .id => rfl
  | .relu => rfl
  | .exp2 => rfl
  | .square => rfl
  | .scale _ => rfl
  | .bias _ => rfl
  | .clampLo _ => rfl
  | .seq e₁ e₂ => by
      simp [compileEpilogue, HStmt.storeSites,
        compileEpilogue_storeSites e₁, compileEpilogue_storeSites e₂]

omit [OpLean.Lang.HwFp] in
/-- Proved once: every compiled `GemmKernelAst` (2-deep) has the exact same HBM store sites as
`multiWaveWmmaGemm128FastRdna3HK`, so `gemm128_storeBounds` applies uniformly! -/
theorem mkFastGemm128_compileEpilogue_storeSites (name gridName : String)
    (extraParams : List String) (e : EpilogueAst) :
    (mkFastGemm128HK name gridName extraParams (some (compileEpilogue e))).body.storeSites =
      multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by
  simp [mkFastGemm128HK, multiWaveWmmaGemm128FastRdna3HK, mkFastGemm128Body,
    HStmt.storeSites, compileEpilogue_storeSites]

omit [OpLean.Lang.HwFp] in
/-- Proved once: every compiled `EpilogueAst` incurs zero LDS bank replays. -/
theorem compileEpilogue_smemReplays (env : String → Nat) :
    ∀ (e : EpilogueAst), (hStmtCost env multiWaveSmemTiles128 (compileEpilogue e)).smemExtraReplays = 0
  | .id => rfl
  | .relu => rfl
  | .exp2 => rfl
  | .square => rfl
  | .scale _ => rfl
  | .bias _ => rfl
  | .clampLo _ => rfl
  | .seq e₁ e₂ => by
      simp [compileEpilogue, hStmtCost, HardwareCost.seq,
        compileEpilogue_smemReplays env e₁, compileEpilogue_smemReplays env e₂]

omit [OpLean.Lang.HwFp] in
/-- Proved once: EVERY compiled 2-deep `GemmKernelAst` has **zero LDS bank replays**! -/
theorem compileGemmAst_2deep_zero_bankReplays (g : GemmKernelAst) (cfg : CompileConfig)
    (suffix : String := "") (hDepth : cfg.pipeDepth = 2) (env : String → Nat) :
    (hKernelCost (compileGemmAst g cfg suffix) env).smemExtraReplays = 0 := by
  have hIf : (cfg.pipeDepth == 1 && g.epilogue == .id && g.extraParams.isEmpty) = false := by
    simp [hDepth]
  simp only [compileGemmAst, hIf, Bool.false_eq_true, ↓reduceIte]
  exact mkFastGemm128_smemExtraReplays _ _ _ (some (compileEpilogue g.epilogue))
    (fun env' => compileEpilogue_smemReplays env' g.epilogue) env

/-- Exact equivalence between the pure source `GemmKernelAst.evalTile` denotation (from
`OpLean.Language.Ast` / `GemmKernelAst.evalGpuM_total`) and `wmmaBlockDotBv`. -/
theorem gemmEvalTile_eq_wmmaBlockDotBv (g : GemmKernelAst)
    (u32s : Nat → BitVec 32) (wgX wgY kBlocks : Nat)
    (Amat BmatT : Nat → Nat → BitVec 16)
    (r c : Fin 128) :
    g.evalTile (BM := 128) (BN := 128) (BK := 16) u32s kBlocks
      (fun t rr kk => Amat (128 * wgY + rr.val) (16 * t.val + kk.val))
      (fun t cc kk => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val)) r c =
      g.epilogue.eval u32s
        (wmmaBlockDotBv Amat BmatT kBlocks (128 * wgY + r.val) (128 * wgX + c.val)) := by
  have hFold : ∀ m : Nat,
      (Fin.foldl m
        (fun (acc : Tile2D .f32 128 128) (t : Fin m) =>
          Tile.mma
            (fun (rr : Fin 128) (kk : Fin 16) => Amat (128 * wgY + rr.val) (16 * t.val + kk.val))
            (fun (cc : Fin 128) (kk : Fin 16) => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val))
            acc)
        (fun _ _ => 0#32)) r c =
      wmmaBlockDotBv Amat BmatT m (128 * wgY + r.val) (128 * wgX + c.val) := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih =>
        rw [Fin.foldl_succ_last, wmmaBlockDotBv_succ]
        simp only [Tile.mma, Fin.foldl_succ_last, Fin.foldl_zero,
          Nat.mul_zero, Nat.zero_add, Fin.is_lt, ↓reduceDIte, Fin.val_last, Fin.val_castSucc]
        rw [ih]
  unfold GemmKernelAst.evalTile
  rw [hFold kBlocks]

/-- **End-to-end verified compiler theorem for ANY `GemmKernelAst` (arbitrarily composed
`EpilogueAst`) compiled under a 2-deep `CompileConfig` down to `vk.emitted` from ANY hardware
launch state `stLaunch` (`AbiLaunchAgree`).**

Zero per-kernel functional proof and zero manual `hLower`:
1. **Bit-exact functional correctness + HBM frame** on EVERY complete `InflightFtRun vk.emitted
   stLaunch stF`, directly matching BOTH `g.evalTile` (the source `gpu_program` AST denotation)
   AND `g.epilogue.eval u32s (wmmaBlockDotBv ...)`;
2. **Constructive non-vacuity**: `∃ stF, InflightFtRun vk.emitted stLaunch stF`;
3. **Unconditional deadlock-free progress** (`inflightFt_progress`);
4. **Full ELF64 `.co` vertical certification** (`VerticalElfCoCertEmitted vk noteBytes`); and
5. **Zero LDS bank replays** (`compileGemmAst_2deep_zero_bankReplays`). -/
theorem compileGemmAst_emitted_inflight_anyLaunch_sound
    (g : GemmKernelAst) (cfg : CompileConfig) (suffix : String := "")
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hDepth : cfg.pipeDepth = 2)
    (hVk : vk.kernel = lowerHKernel (compileGemmAst g cfg suffix))
    (hI : (compileGemmAst g cfg suffix).inflightCheck 8 = true)
    (hDU : vk.defUseOk = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (compileGemmAst g cfg suffix) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.kernel.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let kBlocks := 2 * (u32s 2).toNat + 2
    let aTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t rr kk => Amat (128 * wgY + rr.val) (16 * t.val + kk.val)
    let bTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t cc kk => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val)
    (∀ stF : BvWorkgroupState 8 32,
      InflightFtRun vk.emitted stLaunch stF →
      (∀ r c : Fin 128,
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r.val) * (u32s 1).toNat + (128 * wgX + c.val)))) =
          g.evalTile u32s kBlocks aTiles bTiles r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 8 32, InflightFtRun vk.emitted stLaunch stF) ∧
    (∀ s : InflightState 8 32,
      (∃ wave : Fin 8, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep vk.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted vk noteBytes) := by
  intro kBlocks aTiles bTiles
  have hIf : (cfg.pipeDepth == 1 && g.epilogue == .id && g.extraParams.isEmpty) = false := by
    simp [hDepth]
  have hHK : compileGemmAst g cfg suffix =
      mkFastGemm128HK (g.name ++ suffix) ((g.name ++ suffix) ++ "_grid")
        g.extraParams (some (compileEpilogue g.epilogue)) := by
    simp [compileGemmAst, hIf]
  obtain ⟨aF, hSym, hInterp⟩ := compileEpilogue_epStep_sound g.epilogue {}
  have hExecWP := wgFastGemm128_epilogue_execWP
    (g.name ++ suffix) ((g.name ++ suffix) ++ "_grid")
    g.extraParams (some (compileEpilogue g.epilogue)) ptrs u32s
    (fun ep hEp lims => by
      cases hEp
      exact compileEpilogue_collectLims _ u32s g.epilogue lims)
    hbmInit wgX wgY Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (g.epilogue.eval u32s)
    (fastEpilogue_hEp_of_sym
      (mkFastGemm128HK (g.name ++ suffix) ((g.name ++ suffix) ++ "_grid")
        g.extraParams (some (compileEpilogue g.epilogue)))
      (compileEpilogue g.epilogue) ptrs u32s hbmInit wgX wgY Amat BmatT aF hSym
      (g.epilogue.eval u32s) (fun x => hInterp u32s x))
  have hBounds : HStoreBoundsOk 8 (compileGemmAst g cfg suffix).body.storeSites u32s wgX wgY := by
    rw [hHK, mkFastGemm128_compileEpilogue_storeSites]
    exact gemm128_storeBounds (fun _ hx => hx) u32s wgX wgY hN128 hBoundC
  rw [← hHK] at hExecWP
  refine ⟨fun stF hRun => ?_, ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  · obtain ⟨hstF, hHbmEq, _, hPost, hFrame⟩ :=
      lowerHKernel_emitted_inflightFt_anyLaunch_of_check vk hVk hI hDU ptrs u32s wgX wgY hBounds
        kernarg hka hbmInit wgZ hExecWP hLaunch hRun
    refine ⟨fun r c => ?_, fun a ha => by rw [hHbmEq]; exact hFrame a ha⟩
    rw [hHbmEq, hPost r.val c.val r.isLt c.isLt,
      gemmEvalTile_eq_wmmaBlockDotBv g u32s wgX wgY kBlocks Amat BmatT r c]
  · obtain ⟨hC, _, _, _⟩ := HKernel.inflightCheck_sound hI
    have hCert0 := lockTraceCert_of_asyncCheck (HKernel.cfgAsyncCheck_sound hC).1
      ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ hExecWP
    have habi : vk.compiled.abi = buildAbiConfig (compileGemmAst g cfg suffix) := by
      show vk.kernel.abi = buildAbiConfig (compileGemmAst g cfg suffix)
      rw [hVk]; rfl
    have hCertLds : LockTraceCert vk.kernel
        (abiInitBvWorkgroupStateLds 8 32 vk.compiled.abi hbmInit (fun _ => 0#32) kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
        (fun bvF => ∃ hstF : HWgMatrixState 8, bvF.hbm = hstF.hbm ∧ bvF.lds = hstF.lds ∧
          (∀ r c : Nat, r < 128 → c < 128 →
            hstF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
              g.epilogue.eval u32s (wmmaBlockDotBv Amat BmatT kBlocks (128 * wgY + r) (128 * wgX + c))) ∧
          (∀ a : BitVec 64,
            (∀ r c : Nat, r < 128 → c < 128 →
              ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
            hstF.hbm a = hbmInit a)) := by
      rw [habi, hVk]
      simpa using hCert0
    have hAbiEq : vk.compiled.abi = vk.kernel.abi := rfl
    have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbmInit (fun _ => 0#32)
        kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch := by
      rw [hAbiEq]
      simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch
    have hGI : vk.kernel.inflightCheck 8 32 = true := by
      rw [hVk]; exact HKernel.inflightCheck_gkernel hI
    obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_exists vk hGI hDU hbmInit (fun _ => 0#32) kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCertLds hLds
    exact ⟨stF, hRunEx⟩

/-- **1-deep schedule variant soundness (`hoistAddrs = true` or `false`)**: compiling the SAME
identity `GemmKernelAst` under `cfgGemm1DeepHoisted` or `cfgGemm1DeepUnhoisted` yields a certified
`vk.emitted` binary computing the exact same `g.evalTile` GEMM specification from ANY hardware
launch state `stLaunch`! Uses `cfgAsyncCheckG` so BOTH hoisted and unhoisted schedules are covered
by a single theorem. -/
theorem compileGemmAst_id_1deep_emitted_inflight_anyLaunch_sound
    (g : GemmKernelAst) (cfg : CompileConfig) (suffix : String := "")
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hDepth : cfg.pipeDepth = 1) (hEp : g.epilogue = .id) (hEx : g.extraParams = [])
    (hVk : vk.kernel = lowerHKernel (compileGemmAst g cfg suffix))
    (hC : (compileGemmAst g cfg suffix).cfgAsyncCheckG 8 = true)
    (hW : progInflightWf (compileKernel (lowerHKernel (compileGemmAst g cfg suffix))) = true)
    (hG : wgpTailCheck (compileKernel (lowerHKernel (compileGemmAst g cfg suffix))) = true)
    (hX : crossCheck (compileKernel (lowerHKernel (compileGemmAst g cfg suffix))) = true)
    (hDU : vk.defUseOk = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (compileGemmAst g cfg suffix) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.kernel.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let kBlocks := 2 * (u32s 2).toNat + 1
    let aTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t rr kk => Amat (128 * wgY + rr.val) (16 * t.val + kk.val)
    let bTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t cc kk => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val)
    (∀ stF : BvWorkgroupState 8 32,
      InflightFtRun vk.emitted stLaunch stF →
      (∀ r c : Fin 128,
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r.val) * (u32s 1).toNat + (128 * wgX + c.val)))) =
          g.evalTile u32s kBlocks aTiles bTiles r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 8 32, InflightFtRun vk.emitted stLaunch stF) ∧
    (∀ s : InflightState 8 32,
      (∃ wave : Fin 8, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep vk.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted vk noteBytes) := by
  intro kBlocks aTiles bTiles
  have hHK : compileGemmAst g cfg suffix =
      mkGemm128Ablation1DeepHK (g.name ++ suffix)
        (if cfg.hoistAddrs then some gemm128HoistSpec else none) := by
    simp [compileGemmAst, hDepth, hEp, hEx]
  have hExecWP := wgGemm128Ablation1Deep_execWP
    (g.name ++ suffix) (if cfg.hoistAddrs then some gemm128HoistSpec else none)
    ptrs u32s hbmInit wgX wgY Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  have hSites : (compileGemmAst g cfg suffix).body.storeSites =
      multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by
    rw [hHK]
    rfl
  have hBounds : HStoreBoundsOk 8 (compileGemmAst g cfg suffix).body.storeSites u32s wgX wgY := by
    rw [hSites]
    exact gemm128_storeBounds (fun _ hx => hx) u32s wgX wgY hN128 hBoundC
  rw [← hHK] at hExecWP
  have hGI : vk.kernel.inflightCheck 8 32 = true := by
    rw [hVk]; exact HKernel.cfgAsyncCheckG_gkernelInflightCheck hC hW hG hX
  have hA : (compileGemmAst g cfg suffix).asyncCheckG 8 = true := by
    unfold HKernel.cfgAsyncCheckG at hC
    simp only [Bool.and_eq_true] at hC
    exact hC.1.1
  have hCert0 := lockTraceCert_of_asyncCheckG hA ptrs u32s wgX wgY hBounds
    kernarg hka hbmInit wgZ hExecWP
  have habi : vk.compiled.abi = buildAbiConfig (compileGemmAst g cfg suffix) := by
    show vk.kernel.abi = buildAbiConfig (compileGemmAst g cfg suffix)
    rw [hVk]; rfl
  have hAbiEq : vk.compiled.abi = vk.kernel.abi := rfl
  have hLaunch' : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch := by
    rw [hAbiEq]; exact hLaunch
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState 8 32 vk.compiled.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgMatrixState 8, bvF.hbm = hstF.hbm ∧ bvF.lds = hstF.lds ∧
        (∀ r c : Nat, r < 128 → c < 128 →
          hstF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT kBlocks (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          hstF.hbm a = hbmInit a)) := by
    rw [habi, hVk]; exact hCert0
  have hCertLds : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds 8 32 vk.compiled.abi hbmInit (fun _ => 0#32) kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgMatrixState 8, bvF.hbm = hstF.hbm ∧ bvF.lds = hstF.lds ∧
        (∀ r c : Nat, r < 128 → c < 128 →
          hstF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT kBlocks (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          hstF.hbm a = hbmInit a)) := by
    simpa using hCert
  have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbmInit (fun _ => 0#32)
      kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch'
  refine ⟨fun stF hRun => ?_, ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  · obtain ⟨stF₀, hHbmEq, _, hstF, hHbm0, _, hPost, hFrame⟩ :=
      inflightFt_emitted_anyLaunch_of_lockTraceCert vk hGI hDU hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCert hLaunch' hRun
    refine ⟨fun r c => ?_, fun a ha => by rw [hHbmEq, hHbm0]; exact hFrame a ha⟩
    rw [hHbmEq, hHbm0, hPost r.val c.val r.isLt c.isLt,
      gemmEvalTile_eq_wmmaBlockDotBv g u32s wgX wgY kBlocks Amat BmatT r c, hEp]
    rfl
  · obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_exists vk hGI hDU hbmInit (fun _ => 0#32) kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCertLds hLds
    exact ⟨stF, hRunEx⟩

end GemmSound

-- ===========================================================================
-- 4. Single-Wave Lane / LLM AST Automatic Verified Compiler (`compileLaneAst`)
-- ===========================================================================

/-- Complete single-wave lane/LLM kernel AST (register-free `LStmt` + tensor/u32 interface). -/
structure LaneKernelAst where
  name : String
  tensors : List TensorLayout
  u32Params : List String := []
  stmt : LStmt

/-- Compile a `LaneKernelAst` automatically to a `LaneKernel` (`compileS` register allocation +
operand materialization + `toGKernel`). -/
def compileLaneAst (l : LaneKernelAst) : LaneKernel :=
  LaneKernel.ofStmt l.name l.tensors l.u32Params l.stmt

section LaneSound

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

/-- **End-to-end verified compiler theorem for ANY `LaneKernelAst` (`LStmt`) compiled to
`vk.emitted` from ANY hardware launch state `stLaunch` (`AbiLaunchAgree`).**

Zero per-kernel functional proof: proves exact `LStmt.den` semantics on every free-running
`InflightFtRun vk.emitted stLaunch stF` from arbitrary uninitialized non-ABI registers / `scc` /
padding SGPRs, plus unconditional deadlock-free progress and `VerticalElfCoCertEmitted`. -/
theorem compileLaneAst_emitted_inflight_anyLaunch_sound
    (l : LaneKernelAst) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = (compileLaneAst l).toGKernel)
    (hwf : (compileLaneAst l).stmtWf l.stmt = true)
    (hI : vk.kernel.inflightCheck 1 32 = true)
    (hDU : vk.defUseOk = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (compileLaneAst l).shell ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (stLaunch : BvWorkgroupState 1 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbmInit kernarg
      wgX wgY wgZ stLaunch) :
    (∀ stF : BvWorkgroupState 1 32,
      InflightFtRun vk.emitted stLaunch stF →
      stF.hbm = l.stmt.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbmInit) ∧
    (∀ s : InflightState 1 32,
      (∃ wave : Fin 1, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep vk.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted vk noteBytes) := by
  have hFunc : ∃ wsF : BvWaveState 32,
      BvCfgExec vk.compiled
        (abiInitBvWaveState 32 vk.compiled.abi hbmInit kernarg wgX wgY wgZ) wsF ∧
      wsF.hbm = l.stmt.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbmInit := by
    unfold VerifiedKernel.compiled
    rw [hVk]
    exact LaneKernel.ofStmt_refines l.name l.tensors l.u32Params l.stmt hwf
      ptrs u32s kernarg hka hbmInit wgX wgY wgZ
  obtain ⟨wsF, hCfg, hDen⟩ := hFunc
  rw [← abiInitBvWorkgroupState_waveView_zero (W := 32) vk.compiled.abi hbmInit kernarg wgX wgY wgZ]
    at hCfg
  have hWalk := walkCert_of_bvCfgExec hCfg
  refine ⟨fun stF hRun => ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  obtain ⟨stF₀, hHbmEq, _, hView⟩ :=
    inflightFt_emitted_anyLaunch_of_walkCert vk hI hDU hbmInit kernarg wgX wgY wgZ hWalk hLaunch hRun
  have h0 : stF₀.hbm = wsF.hbm := by
    have := congrArg BvWaveState.hbm hView
    simpa [waveView] using this
  exact hHbmEq.trans (h0.trans hDen)

/-- **Any-launch + Any-LDS strengthening for LDS-read-free `LaneKernelAst`s** (`progNoLdsRead`):
even arbitrary initial LDS contents `ldsInit` cannot affect final `stF.hbm`! -/
theorem compileLaneAst_emitted_inflight_anyLaunch_anyLds_sound
    (l : LaneKernelAst) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = (compileLaneAst l).toGKernel)
    (hwf : (compileLaneAst l).stmtWf l.stmt = true)
    (hI : vk.kernel.inflightCheck 1 32 = true)
    (hDU : vk.defUseOk = true)
    (hNoLds : progNoLdsRead vk.compiled = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (compileLaneAst l).shell ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (wgX wgY wgZ : BitVec 32)
    (stLaunch : BvWorkgroupState 1 32)
    (hLaunch : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbmInit ldsInit kernarg
      wgX wgY wgZ stLaunch) :
    (∀ stF : BvWorkgroupState 1 32,
      InflightFtRun vk.emitted stLaunch stF →
      stF.hbm = l.stmt.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbmInit) ∧
    (∀ s : InflightState 1 32,
      (∃ wave : Fin 1, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep vk.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted vk noteBytes) := by
  have hFunc : ∃ wsF : BvWaveState 32,
      BvCfgExec vk.compiled
        (abiInitBvWaveState 32 vk.compiled.abi hbmInit kernarg wgX wgY wgZ) wsF ∧
      wsF.hbm = l.stmt.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbmInit := by
    unfold VerifiedKernel.compiled
    rw [hVk]
    exact LaneKernel.ofStmt_refines l.name l.tensors l.u32Params l.stmt hwf
      ptrs u32s kernarg hka hbmInit wgX wgY wgZ
  obtain ⟨wsF, hCfg, hDen⟩ := hFunc
  rw [← abiInitBvWorkgroupState_waveView_zero (W := 32) vk.compiled.abi hbmInit kernarg wgX wgY wgZ]
    at hCfg
  have hWalk := walkCert_of_bvCfgExec hCfg
  have F := GKernel.inflightCheck_sound hI
  refine ⟨fun stF hRun => ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  obtain ⟨stF₁, hRun₁, hHbm₁, _⟩ :=
    vk.emitted_defTransfer_of_defUseOk hDU F.wf hLaunch hRun
  obtain ⟨stF₀, hRun₀, hHbm₀, _⟩ :=
    inflightRun_noLdsRead_ldsIndep hNoLds
      (st₁ := abiInitBvWorkgroupStateLds 1 32 vk.compiled.abi hbmInit ldsInit kernarg wgX wgY wgZ)
      (st₂ := abiInitBvWorkgroupState 1 32 vk.compiled.abi hbmInit kernarg wgX wgY wgZ)
      rfl rfl rfl hRun₁
  have hView := inflight_of_walkCert hI vk.compiled_cfgSafe
    (ctrlUniform_abiInit _ _ _ _ _ _ _ _) hWalk stF₀ hRun₀
  have h0 : stF₀.hbm = wsF.hbm := by
    have := congrArg BvWaveState.hbm hView
    simpa [waveView] using this
  exact hHbm₁.trans (hHbm₀.trans (h0.trans hDen))

end LaneSound

end OpLean.Compiler.Language
