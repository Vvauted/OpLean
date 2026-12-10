/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Compile
public import OpLean.Compiler.Language.OneWaveRun

/-!
# Unified source AST and the proved-once end-to-end compiler theorem
(`OpLean.Compiler.Language.Unified`)

`KernelAst` is the single source language of the automatic compiler. Each constructor is one
*kernel shape*; the shape fixes which of the generic `StrongIR` lowering judgments certifies the
emitted code (they cover disjoint `HStmt` fragments, so the shapes are disjoint by design):

| constructor | source | judgment / evaluator reused |
|---|---|---|
| `word w cfg s`      | `WordKernelAst` expression tree, `cfg.numWaves` waves | `HWgExec` via `compileWordExpr_symStep_sound` |
| `gemm g cfg s`      | `GemmKernelAst` (composable epilogue), 8-wave `128×128` | `HWgMatrixExecWP` via `compileEpilogue_epStep_sound` |
| `tileWg hk nw`      | `StrongIR` scalar tile program, `nw` waves (loads, maps, butterfly reductions, scalar conditionals, any number of stores) | `HWgExec` via `symStep_wg_sound` |
| `tileWave hk`       | `StrongIR` single-wave scalar tile program incl. predicated tail loads/stores | `HExecWP` via `symStep_wave_sound` |
| `gemmFast n g ps ep?`| `StrongIR` fused 8-wave GEMM, no epilogue or any epilogue statement accepted by `epStep` | `HWgMatrixExecWP` via `fastEpilogue_hEp_of_sym` |
| `gemm1Deep n hoist` | `StrongIR` 1-deep 8-wave `128×128` GEMM, hoisted or unhoisted addresses | `HWgMatrixExecWP` via `wgGemm128Ablation1Deep_execWP` |
| `lane l`            | Lane DSL (`LStmt`: per-lane let-bindings, computed-address loads/stores, `ds_swizzle`) | `LaneKernel.ofStmt_refines` (`BvCfgExec`) |

Every kernel gets the same end-to-end statement `InflightSound` (`KernelAst.compile_sound`):
on **every** complete free-running in-flight run of `vk.emitted` from **any** hardware launch
state agreeing with the ABI (`AbiLaunchAgree`), the final HBM satisfies the source semantics
`KernelAst.Spec` (values + frame); a complete run exists; the in-flight machine never deadlocks;
and the ELF64 `.co` certificate holds. The hypotheses are only the decidable gates
`KernelAst.Gates` (checked by kernel evaluation per kernel) and the launch preconditions
`KernelAst.LaunchOk` (kernarg layout, 32-bit address bounds, output-window separation).
-/

@[expose] public section

namespace OpLean.Compiler.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite OpLean.High.Auto
open OpLean.High.Examples OpLean.Language OpLean.Llm

set_option linter.concreteInstances false

-- ===========================================================================
-- 1. Syntax
-- ===========================================================================

/-- A kernel launch: kernel arguments (pointers, `u32` scalars, raw kernarg words), the initial
HBM, and the workgroup id. -/
structure KLaunch where
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  kernarg : Nat → BitVec 32
  hbm : BitVec 64 → BitVec 32
  wgX : Nat
  wgY : Nat
  wgZ : Nat

/-- **The unified source AST** (see the module docstring for the shapes). -/
inductive KernelAst where
  | word (w : WordKernelAst) (cfg : CompileConfig) (suffix : String)
  | gemm (g : GemmKernelAst) (cfg : CompileConfig) (suffix : String)
  | tileWg (hk : HKernel) (numWaves : Nat)
  | tileWave (hk : HKernel)
  | gemmFast (name gridName : String) (extraParams : List String) (epilogue : Option HStmt)
  | gemm1Deep (name : String) (hoist : Option MatrixAddrHoistSpec)
  | lane (l : LaneKernelAst)

namespace KernelAst

/-- Number of wavefronts of the emitted workgroup. -/
def numWaves : KernelAst → Nat
  | .word _ cfg _ => cfg.numWaves
  | .gemm .. => 8
  | .tileWg _ nw => nw
  | .tileWave _ => 1
  | .gemmFast .. => 8
  | .gemm1Deep .. => 8
  | .lane _ => 1

/-- The `StrongIR` kernel (or Lane shell) produced by the front end. -/
def toHKernel : KernelAst → HKernel
  | .word w cfg s => compileWordAst w cfg s
  | .gemm g cfg s => compileGemmAst g cfg s
  | .tileWg hk _ => hk
  | .tileWave hk => hk
  | .gemmFast n gn ps epi => mkFastGemm128HK n gn ps epi
  | .gemm1Deep n hoist => mkGemm128Ablation1DeepHK n hoist
  | .lane l => (compileLaneAst l).shell

/-- The symbolic epilogue transform of an optional fused-GEMM epilogue (`none` = identity). -/
def epTransform? : Option HStmt → Option EpState
  | none => some {}
  | some ep => epStep ep {}

/-- **The compiler**: source AST → machine-level `GKernel` (then `compileKernel`, `vk.emitted`). -/
def compile : KernelAst → GKernel
  | .lane l => (compileLaneAst l).toGKernel
  | k => lowerHKernel k.toHKernel

end KernelAst

-- ===========================================================================
-- 2. Reference semantics
-- ===========================================================================

section Semantics

variable [OpLean.Lang.HwFp]

/-- `kBlocks` of the 2-deep fused GEMM (`KH = u32s 2`). -/
abbrev gemmKBlocks (L : KLaunch) : Nat := 2 * (L.u32s 2).toNat + 2

/-- HBM address of `C[128·wgY + r, 128·wgX + c]` (`N = u32s 1`, `C` = tensor 2). -/
abbrev gemmCAddr (L : KLaunch) (r c : Nat) : BitVec 64 :=
  L.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * L.wgY + r) * (L.u32s 1).toNat + (128 * L.wgX + c)))

/-- `Amat` / `BmatT` are BF16 views of the initial HBM (row-major `A`, row-major `Bᵀ`,
`K = u32s 0`, two BF16 per word). -/
def GemmInit (L : KLaunch) (kBlocks : Nat) (Amat BmatT : Nat → Nat → BitVec 16) : Prop :=
  (∀ r j, r < 128 → 2 * j < 16 * kBlocks →
    L.hbm (L.ptrs 0 + BitVec.ofNat 64 (2 * ((128 * L.wgY + r) * (L.u32s 0).toNat + 2 * j))) =
      packBf16Pair (Amat (128 * L.wgY + r) (2 * j)) (Amat (128 * L.wgY + r) (2 * j + 1))) ∧
  (∀ c j, c < 128 → 2 * j < 16 * kBlocks →
    L.hbm (L.ptrs 1 + BitVec.ofNat 64 (2 * ((128 * L.wgX + c) * (L.u32s 0).toNat + 2 * j))) =
      packBf16Pair (BmatT (128 * L.wgX + c) (2 * j)) (BmatT (128 * L.wgX + c) (2 * j + 1)))

/-- HBM frame of the GEMM shapes: everything outside the `128×128` output tile is unchanged. -/
def GemmFrame (L : KLaunch) (h : BitVec 64 → BitVec 32) : Prop :=
  ∀ a : BitVec 64, (∀ r c : Nat, r < 128 → c < 128 → gemmCAddr L r c ≠ a) → h a = L.hbm a

/-- Source semantics of the expression-tree word shape (values + frame). -/
def wordSpec (w : WordKernelAst) (NW : Nat) (L : KLaunch) (h : BitVec 64 → BitVec 32) : Prop :=
  let stages := Nat.log2 (32 * NW)
  let inputs : Nat → Nat → BitVec 32 := fun tid j =>
    L.hbm (hElemAddr64 (L.ptrs tid) L.wgX (NW * 32) 0 j)
  (∀ (wave : Fin NW) (l : Fin 32),
    h (hElemAddr64 (L.ptrs w.numInputs) L.wgX (NW * 32) 0 (wave.val * 32 + l.val)) =
      w.expr.eval stages inputs L.u32s (wave.val * 32 + l.val)) ∧
  (∀ a : BitVec 64,
    (∀ (wave : Fin NW) (l : Fin 32),
      a ≠ hElemAddr64 (L.ptrs w.numInputs) L.wgX (NW * 32) 0 (wave.val * 32 + l.val)) →
    h a = L.hbm a)

/-- Source semantics of the GEMM-AST shape: for every BF16 view of the inputs, the output tile is
`g.evalTile` (= `epilogue (Σ_k A·Bᵀ)`), and the rest of HBM is unchanged. -/
def gemmSpec (g : GemmKernelAst) (L : KLaunch) (h : BitVec 64 → BitVec 32) : Prop :=
  (∀ Amat BmatT : Nat → Nat → BitVec 16, GemmInit L (gemmKBlocks L) Amat BmatT →
    ∀ r c : Fin 128,
      h (gemmCAddr L r.val c.val) =
        g.evalTile (BM := 128) (BN := 128) (BK := 16) L.u32s (gemmKBlocks L)
          (fun (t : Fin (gemmKBlocks L)) (rr : Fin 128) (kk : Fin 16) =>
            Amat (128 * L.wgY + rr.val) (16 * t.val + kk.val))
          (fun (t : Fin (gemmKBlocks L)) (cc : Fin 128) (kk : Fin 16) =>
            BmatT (128 * L.wgX + cc.val) (16 * t.val + kk.val)) r c) ∧
  GemmFrame L h

/-- Source semantics of the fused-GEMM shape with a symbolic epilogue transform `f`. -/
def gemmFastSpec (f : BitVec 32 → BitVec 32) (L : KLaunch) (h : BitVec 64 → BitVec 32) : Prop :=
  (∀ Amat BmatT : Nat → Nat → BitVec 16, GemmInit L (gemmKBlocks L) Amat BmatT →
    ∀ r c : Nat, r < 128 → c < 128 →
      h (gemmCAddr L r c) =
        f (wmmaBlockDotBv Amat BmatT (gemmKBlocks L) (128 * L.wgY + r) (128 * L.wgX + c))) ∧
  GemmFrame L h

/-- Source semantics of the 1-deep GEMM shape (`kBlocks = 2·KH + 1`). -/
def gemm1DeepSpec (L : KLaunch) (h : BitVec 64 → BitVec 32) : Prop :=
  (∀ Amat BmatT : Nat → Nat → BitVec 16, GemmInit L (2 * (L.u32s 2).toNat + 1) Amat BmatT →
    ∀ r c : Nat, r < 128 → c < 128 →
      h (gemmCAddr L r c) =
        wmmaBlockDotBv Amat BmatT (2 * (L.u32s 2).toNat + 1) (128 * L.wgY + r) (128 * L.wgX + c)) ∧
  GemmFrame L h

namespace KernelAst

/-- **Reference semantics** `k.Spec L h`: the final HBM `h` is a correct result of running the
source program `k` on launch `L`. For the tile shapes this is the store log produced by the
executable symbolic evaluator (`symStep`, values are lane-polymorphic expressions `WE` denoting
per-lane words); for the Lane DSL it is the denotation `LStmt.den`. -/
def Spec : KernelAst → KLaunch → (BitVec 64 → BitVec 32) → Prop
  | .word w cfg _, L, h => wordSpec w cfg.numWaves L h
  | .gemm g _ _, L, h => gemmSpec g L h
  | .tileWg hk nw, L, h =>
      match symStep true hk.body {} with
      | some a => StoresWg nw 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) a.outs h
      | none => False
  | .tileWave hk, L, h =>
      match symStep false hk.body {} with
      | some a => StoresWave 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) a.outs h
      | none => False
  | .gemmFast _ _ _ epi, L, h =>
      match KernelAst.epTransform? epi with
      | some aF => gemmFastSpec (aF.acc.interp L.u32s) L h
      | none => False
  | .gemm1Deep _ _, L, h => gemm1DeepSpec L h
  | .lane l, L, h =>
      h = l.stmt.den ⟨L.ptrs, L.u32s, BitVec.ofNat 32 L.wgX, BitVec.ofNat 32 L.wgY⟩ [] L.hbm

end KernelAst

end Semantics

-- ===========================================================================
-- 3. Decidable gates and launch preconditions
-- ===========================================================================

namespace KernelAst

/-- Decidable gate of the multi-wave matrix lowering: either the full `HKernel.inflightCheck`
(`cfgAsyncCheck`-based) or its `cfgAsyncCheckG`-based variant (unhoisted `forLoop` schedules). -/
def MatrixGate (hk : HKernel) (NW : Nat) : Prop :=
  hk.inflightCheck NW = true ∨
  (hk.cfgAsyncCheckG NW = true ∧ progInflightWf (compileKernel (lowerHKernel hk)) = true ∧
    wgpTailCheck (compileKernel (lowerHKernel hk)) = true ∧
    crossCheck (compileKernel (lowerHKernel hk)) = true)

/-- **Decidable gates** (each conjunct is a `Bool` check closed by kernel evaluation, or by the
summarized certificates of `InflightCrossCerts` for the large GEMM bodies). -/
def Gates : KernelAst → VerifiedKernel → Prop
  | .word w cfg s, vk =>
      2 ^ (max 1 (Nat.log2 (32 * cfg.numWaves))) = cfg.numWaves * 32 ∧
      vk.kernel.inflightCheck cfg.numWaves 32 = true ∧
      (compileWordAst w cfg s).laneAsyncCheck cfg.numWaves = true ∧
      vk.defUseOk = true
  | .gemm g cfg s, vk =>
      cfg.pipeDepth = 2 ∧ (compileGemmAst g cfg s).inflightCheck 8 = true ∧ vk.defUseOk = true
  | .tileWg hk nw, vk =>
      (symStep true hk.body {}).isSome = true ∧
      vk.kernel.inflightCheck nw 32 = true ∧ hk.laneAsyncCheck nw = true ∧ vk.defUseOk = true
  | .tileWave hk, vk =>
      (symStep false hk.body {}).isSome = true ∧ hk.ctaThreads = 32 ∧
      hk.wfForRefinement 1 hk.ctaThreads = true ∧
      vk.kernel.inflightCheck 1 32 = true ∧ vk.defUseOk = true
  | .gemmFast n gn ps epi, vk =>
      (epTransform? epi).isSome = true ∧ (mkFastGemm128HK n gn ps epi).inflightCheck 8 = true ∧
      vk.defUseOk = true
  | .gemm1Deep n hoist, vk => MatrixGate (mkGemm128Ablation1DeepHK n hoist) 8 ∧ vk.defUseOk = true
  | .lane l, vk =>
      (compileLaneAst l).stmtWf l.stmt = true ∧ vk.kernel.inflightCheck 1 32 = true ∧
      vk.defUseOk = true

/-- 32-bit address bounds of the fused 8-wave GEMM shapes. -/
def GemmBounds (L : KLaunch) : Prop :=
  2 * ((128 * L.wgY + 128) * (L.u32s 0).toNat + (16 * (2 * (L.u32s 2).toNat + 2) + 16)) < 2 ^ 32 ∧
  2 * ((128 * L.wgX + 128) * (L.u32s 0).toNat + (16 * (2 * (L.u32s 2).toNat + 2) + 16)) < 2 ^ 32 ∧
  128 * L.wgX + 128 ≤ (L.u32s 1).toNat ∧
  4 * ((128 * L.wgY + 128) * (L.u32s 1).toNat + (128 * L.wgX + 128)) < 2 ^ 32

/-- 32-bit address bounds of the 1-deep 8-wave GEMM shape. -/
def GemmBounds1 (L : KLaunch) : Prop :=
  2 * ((128 * L.wgY + 128) * (L.u32s 0).toNat + (16 * (2 * (L.u32s 2).toNat + 1) + 16)) < 2 ^ 32 ∧
  2 * ((128 * L.wgX + 128) * (L.u32s 0).toNat + (16 * (2 * (L.u32s 2).toNat + 1) + 16)) < 2 ^ 32 ∧
  128 * L.wgX + 128 ≤ (L.u32s 1).toNat ∧
  4 * ((128 * L.wgY + 128) * (L.u32s 1).toNat + (128 * L.wgX + 128)) < 2 ^ 32

/-- **Launch preconditions**: kernarg layout, 32-bit address bounds, output-window separation. -/
def LaunchOk : KernelAst → KLaunch → Prop
  | .word w cfg s, L =>
      HKernelKernargMatches (compileWordAst w cfg s) L.ptrs L.u32s L.kernarg ∧
      4 * (L.wgX * (cfg.numWaves * 32) + cfg.numWaves * 32) < 2 ^ 32 ∧
      LaneWindowsSeparated (compileWordAst w cfg s) cfg.numWaves L.ptrs L.wgX
  | .gemm g cfg s, L =>
      HKernelKernargMatches (compileGemmAst g cfg s) L.ptrs L.u32s L.kernarg ∧ GemmBounds L
  | .tileWg hk nw, L =>
      HKernelKernargMatches hk L.ptrs L.u32s L.kernarg ∧
      4 * (L.wgX * (nw * 32) + nw * 32) < 2 ^ 32 ∧ LaneWindowsSeparated hk nw L.ptrs L.wgX
  | .tileWave hk, L =>
      HKernelKernargMatches hk L.ptrs L.u32s L.kernarg ∧ 4 * (L.wgX * 32 + 32) < 2 ^ 32
  | .gemmFast n gn ps epi, L =>
      HKernelKernargMatches (mkFastGemm128HK n gn ps epi) L.ptrs L.u32s L.kernarg ∧
      GemmBounds L
  | .gemm1Deep n hoist, L =>
      HKernelKernargMatches (mkGemm128Ablation1DeepHK n hoist) L.ptrs L.u32s L.kernarg ∧ GemmBounds1 L
  | .lane l, L => HKernelKernargMatches (compileLaneAst l).shell L.ptrs L.u32s L.kernarg

end KernelAst

-- ===========================================================================
-- 4. The end-to-end statement
-- ===========================================================================

section Sound

variable [OpLean.Lang.HwFp]

/-- **End-to-end in-flight soundness** of `vk.emitted` from launch state `stLaunch` w.r.t. the HBM
postcondition `Post`: (1) every complete free-running in-flight run ends in an HBM satisfying
`Post`; (2) a complete run exists; (3) the in-flight machine never deadlocks; (4) the ELF64 `.co`
certificate. -/
def InflightSound (NW : Nat) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (stLaunch : BvWorkgroupState NW 32) (Post : (BitVec 64 → BitVec 32) → Prop) : Prop :=
  (∀ stF : BvWorkgroupState NW 32, InflightFtRun vk.emitted stLaunch stF → Post stF.hbm) ∧
  (∃ stF : BvWorkgroupState NW 32, InflightFtRun vk.emitted stLaunch stF) ∧
  (∀ s : InflightState NW 32,
    (∃ wave : Fin NW, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
    ∃ s', InflightFtStep vk.emitted s s') ∧
  Nonempty (VerticalElfCoCertEmitted vk noteBytes)

-- ---------------------------------------------------------------------------
-- 4a. GEMM input views always exist (the `∀ Amat BmatT` of the GEMM specs is not vacuous)
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
theorem packBf16Pair_unpack (w : BitVec 32) :
    packBf16Pair (unpackBf16Lo w) (unpackBf16Hi w) = w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases h16 : i < 16
  · simp [packBf16Pair, unpackBf16Lo, unpackBf16Hi, h16, hi]
  · have h' : i - 16 < 16 := by omega
    have hsub : 16 + (i - 16) = i := by omega
    simp [packBf16Pair, unpackBf16Lo, unpackBf16Hi, h16, hi, h', hsub]

/-- BF16 view of a row-major operand stored two-per-word at `base` with row length `K = u32s 0`. -/
def gemmDecode (L : KLaunch) (base : BitVec 64) (row k : Nat) : BitVec 16 :=
  let w := L.hbm (base + BitVec.ofNat 64 (2 * (row * (L.u32s 0).toNat + 2 * (k / 2))))
  if k % 2 = 0 then unpackBf16Lo w else unpackBf16Hi w

omit [OpLean.Lang.HwFp] in
theorem gemmInit_decode (L : KLaunch) (kBlocks : Nat) :
    GemmInit L kBlocks (gemmDecode L (L.ptrs 0)) (gemmDecode L (L.ptrs 1)) := by
  have hE : ∀ j : Nat, (2 * j) / 2 = j ∧ (2 * j) % 2 = 0 ∧ (2 * j + 1) / 2 = j ∧
      (2 * j + 1) % 2 ≠ 0 := fun j => ⟨by omega, by omega, by omega, by omega⟩
  refine ⟨fun r j _ _ => ?_, fun c j _ _ => ?_⟩
  · obtain ⟨h1, h2, h3, h4⟩ := hE j
    simp only [gemmDecode, h1, h2, h3, h4, ↓reduceIte, packBf16Pair_unpack]
  · obtain ⟨h1, h2, h3, h4⟩ := hE j
    simp only [gemmDecode, h1, h2, h3, h4, ↓reduceIte, packBf16Pair_unpack]

-- ---------------------------------------------------------------------------
-- 4b. Shape theorems
-- ---------------------------------------------------------------------------

/-- Shape `tileWg`: any `StrongIR` multi-wave scalar program accepted by `symStep`. -/
theorem tileWg_inflightSound (hk : HKernel) (NW : Nat) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk) (aF : Auto.WState) (hSym : symStep true hk.body {} = some aF)
    (hI : vk.kernel.inflightCheck NW 32 = true) (hC : hk.laneAsyncCheck NW = true)
    (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches hk L.ptrs L.u32s L.kernarg)
    (hBound : 4 * (L.wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW L.ptrs L.wgX)
    (stLaunch : BvWorkgroupState NW 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound NW vk noteBytes stLaunch
      (fun h => StoresWg NW 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs h) := by
  have hExec : HWgExec hk NW 32 0 hk.body
      ⟨L.hbm, fun _ => 0#32, L.wgX, L.ptrs, L.u32s, fun _ _ _ => 0#32⟩
      (fun st => StoresWg NW 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs st.hbm) :=
    symStep_wg_sound NW 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) hk hk.body {} aF hSym _ _
      (initAbsWg NW 32 L.hbm L.ptrs L.u32s L.wgX) (fun _ h => h.2.2.2.2)
  have hCert0 := lockTraceCert_of_wg hC L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ
    hBound hSep hExec
  have habi : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk
    rw [hVk]; rfl
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 L.ptrs L.u32s hstF bvF ∧
        StoresWg NW 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs hstF.hbm) := by
    rw [habi, hVk]; exact hCert0
  have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi L.hbm (fun _ => 0#32)
      L.kernarg (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch
  have hCertLds : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 L.ptrs L.u32s hstF bvF ∧
        StoresWg NW 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs hstF.hbm) := by
    simpa using hCert
  refine ⟨fun stF hRun => ?_, ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  · obtain ⟨stF₀, hHbmEq, _, hstF, hm, hSt⟩ :=
      inflightFt_emitted_anyLaunch_of_lockTraceCert vk hI hDU L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCert hLaunch hRun
    rw [hHbmEq, hm.hbm_eq]
    exact hSt
  · obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_exists vk hI hDU L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCertLds hLds
    exact ⟨stF, hRunEx⟩

/-- Generic single-wave lift: a `BvCfgExec` functional theorem from the canonical ABI state gives
the full end-to-end statement from any launch state. -/
theorem oneWave_inflightSound (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hI : vk.kernel.inflightCheck 1 32 = true) (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (P : (BitVec 64 → BitVec 32) → Prop)
    (hex : ∃ wsF : BvWaveState 32,
      BvCfgExec vk.compiled (abiInitBvWaveState 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF ∧
      P wsF.hbm)
    (stLaunch : BvWorkgroupState 1 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbm kernarg wgX wgY wgZ
      stLaunch) :
    InflightSound 1 vk noteBytes stLaunch P := by
  obtain ⟨wsF, hCfg, hP⟩ := hex
  have hCfg' := hCfg
  rw [← abiInitBvWorkgroupState_waveView_zero (W := 32) vk.compiled.abi hbm kernarg wgX wgY wgZ]
    at hCfg'
  have hWalk := walkCert_of_bvCfgExec hCfg'
  refine ⟨fun stF hRun => ?_,
    inflightFtRun_emitted_anyLaunch_exists_of_bvCfgExec vk hI hDU hbm kernarg wgX wgY wgZ hCfg hLaunch,
    fun s hs => inflightFt_progress vk.emitted s hs, verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  obtain ⟨stF₀, hHbmEq, _, hView⟩ :=
    inflightFt_emitted_anyLaunch_of_walkCert vk hI hDU hbm kernarg wgX wgY wgZ hWalk hLaunch hRun
  have h0 : stF₀.hbm = wsF.hbm := by
    have := congrArg BvWaveState.hbm hView
    simpa [waveView] using this
  rw [hHbmEq, h0]
  exact hP

/-- Shape `tileWave`: any `StrongIR` single-wave scalar program (incl. predicated tails) accepted
by `symStep false`. -/
theorem tileWave_inflightSound (hk : HKernel) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk) (aF : Auto.WState) (hSym : symStep false hk.body {} = some aF)
    (hW : hk.ctaThreads = 32) (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (hI : vk.kernel.inflightCheck 1 32 = true) (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches hk L.ptrs L.u32s L.kernarg)
    (hBound : 4 * (L.wgX * 32 + 32) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 1 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 1 vk noteBytes stLaunch
      (fun h => StoresWave 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs h) := by
  have hex : ∀ {W : Nat}, hk.ctaThreads = W →
      ∃ wsF : BvWaveState W,
        BvCfgExec vk.compiled
          (abiInitBvWaveState W vk.kernel.abi L.hbm L.kernarg
            (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)) wsF ∧
        StoresWave W (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs wsF.hbm := by
    intro W hW'
    subst hW'
    exact symWave_refines_hbm hk vk hVk hwf L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ
      (by rw [hW]; exact hBound) aF hSym
  exact oneWave_inflightSound vk noteBytes hI hDU L.hbm L.kernarg _ _ _ _ (hex hW) stLaunch hLaunch

/-- Shape `lane`: any Lane-DSL program passing `stmtWf`. -/
theorem lane_inflightSound (l : LaneKernelAst) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = (compileLaneAst l).toGKernel)
    (hwf : (compileLaneAst l).stmtWf l.stmt = true)
    (hI : vk.kernel.inflightCheck 1 32 = true) (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches (compileLaneAst l).shell L.ptrs L.u32s L.kernarg)
    (stLaunch : BvWorkgroupState 1 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 1 vk noteBytes stLaunch
      (fun h => h = l.stmt.den ⟨L.ptrs, L.u32s, BitVec.ofNat 32 L.wgX, BitVec.ofNat 32 L.wgY⟩ []
        L.hbm) := by
  have hFunc : ∃ wsF : BvWaveState 32,
      BvCfgExec vk.compiled
        (abiInitBvWaveState 32 vk.compiled.abi L.hbm L.kernarg
          (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)) wsF ∧
      wsF.hbm = l.stmt.den ⟨L.ptrs, L.u32s, BitVec.ofNat 32 L.wgX, BitVec.ofNat 32 L.wgY⟩ []
        L.hbm := by
    unfold VerifiedKernel.compiled
    rw [hVk]
    exact LaneKernel.ofStmt_refines l.name l.tensors l.u32Params l.stmt hwf
      L.ptrs L.u32s L.kernarg hka L.hbm _ _ _
  exact oneWave_inflightSound vk noteBytes hI hDU L.hbm L.kernarg _ _ _ _ hFunc stLaunch hLaunch

omit [OpLean.Lang.HwFp] in
/-- Statements accepted by the epilogue evaluator contain no HBM matrix stores and no pipelined
loops (proved once by induction). -/
theorem epStep_storeSites_lims :
    ∀ (s : HStmt) (a a' : EpState), epStep s a = some a' →
      s.storeSites = [] ∧
      ∀ (params : List String) (u32s : Nat → BitVec 32) (lims : Nat → BitVec 32),
        collectPipelinedLoopLims params u32s s lims = lims := by
  intro s
  induction s with
  | seq s₁ s₂ ih₁ ih₂ =>
      intro a a' h
      simp only [epStep] at h
      split at h
      · rename_i o ho
        have hs := acc8Op?_spec ho
        rw [hs]
        cases o <;>
          exact ⟨by simp [AccOp.toStmt, mkFastAcc8Seq, HStmt.storeSites],
            fun _ _ _ => by simp [AccOp.toStmt, mkFastAcc8Seq, collectPipelinedLoopLims]⟩
      · simp only [Option.bind_eq_some_iff] at h
        obtain ⟨a1, h1, h2⟩ := h
        obtain ⟨hs1, hl1⟩ := ih₁ a a1 h1
        obtain ⟨hs2, hl2⟩ := ih₂ a1 a' h2
        refine ⟨by simp [HStmt.storeSites, hs1, hs2], fun ps u lims => ?_⟩
        simp only [collectPipelinedLoopLims, hl1, hl2]
  | _ =>
      intro a a' h
      first
        | exact ⟨rfl, fun _ _ _ => rfl⟩
        | simp [epStep, epLeaf] at h

omit [OpLean.Lang.HwFp] in
theorem mkFastGemm128_storeSites_of_epStep (name gridName : String) (extraParams : List String)
    (ep : HStmt) (hEp : ep.storeSites = []) :
    (mkFastGemm128HK name gridName extraParams (some ep)).body.storeSites =
      multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by
  simp [mkFastGemm128HK, multiWaveWmmaGemm128FastRdna3HK, mkFastGemm128Body,
    HStmt.storeSites, hEp]

omit [OpLean.Lang.HwFp] in
theorem mkFastGemm128_storeSites_of_epTransform (name gridName : String)
    (extraParams : List String) (epi : Option HStmt) (aF : EpState)
    (hSym : KernelAst.epTransform? epi = some aF) :
    (mkFastGemm128HK name gridName extraParams epi).body.storeSites =
      multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by
  cases epi with
  | none => simp [mkFastGemm128HK, multiWaveWmmaGemm128FastRdna3HK, mkFastGemm128Body, HStmt.storeSites]
  | some ep =>
      exact mkFastGemm128_storeSites_of_epStep name gridName extraParams ep
        (epStep_storeSites_lims ep {} aF hSym).1

/-- The fused-GEMM body (no epilogue, or any `epStep`-accepted epilogue) satisfies the source
semantics as an `HWgMatrixExecWP` judgment, for every BF16 view of the inputs. -/
theorem gemmFast_execWP (name gridName : String) (extraParams : List String) (epi : Option HStmt)
    (aF : EpState) (hSym : KernelAst.epTransform? epi = some aF) (L : KLaunch)
    (hB : KernelAst.GemmBounds L) :
    ∀ Amat BmatT : Nat → Nat → BitVec 16, GemmInit L (gemmKBlocks L) Amat BmatT →
      HWgMatrixExecWP (mkFastGemm128HK name gridName extraParams epi) 8
        (mkFastGemm128HK name gridName extraParams epi).body
        { hbm := L.hbm, «lds» := fun _ => 0#32, wgX := L.wgX, wgY := L.wgY, ptrs := L.ptrs,
          u32s := L.u32s, loopIters := fun _ => 0#32,
          loopLims := collectPipelinedLoopLims (mkFastGemm128HK name gridName extraParams epi).u32Params
            L.u32s (mkFastGemm128HK name gridName extraParams epi).body (fun _ => 0#32),
          vregs := fun _ _ _ => 0#32 }
        (fun stF =>
          (∀ r c : Nat, r < 128 → c < 128 →
            stF.hbm (gemmCAddr L r c) =
              aF.acc.interp L.u32s
                (wmmaBlockDotBv Amat BmatT (gemmKBlocks L) (128 * L.wgY + r) (128 * L.wgX + c))) ∧
          (∀ a : BitVec 64, (∀ r c : Nat, r < 128 → c < 128 → gemmCAddr L r c ≠ a) →
            stF.hbm a = L.hbm a)) := by
  obtain ⟨hBoundA, hBoundB, hN128, hBoundC⟩ := hB
  intro Amat BmatT hInit
  obtain ⟨hInitA, hInitB⟩ := hInit
  cases epi with
  | none =>
      simp only [KernelAst.epTransform?, Option.some.injEq] at hSym
      subst hSym
      exact wgFastGemm128_epilogue_execWP name gridName extraParams none L.ptrs L.u32s
        (fun _ h' _ => by cases h')
        L.hbm L.wgX L.wgY Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
        (EpV.interp L.u32s .x)
        (fun _ _ _ _ _ _ hAcc => fastAccInv_to_transform hAcc)
  | some ep =>
      have hEpLims := (epStep_storeSites_lims ep {} aF hSym).2
      exact wgFastGemm128_epilogue_execWP name gridName extraParams (some ep) L.ptrs L.u32s
        (fun ep' hEp' lims => by cases hEp'; exact hEpLims _ L.u32s lims)
        L.hbm L.wgX L.wgY Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
        (aF.acc.interp L.u32s)
        (fastEpilogue_hEp_of_sym _ ep L.ptrs L.u32s L.hbm L.wgX L.wgY Amat BmatT aF hSym
          (aF.acc.interp L.u32s) (fun _ => rfl))

/-- Shape `gemmFast`: the 8-wave 2-deep fused `128×128×32` GEMM with no epilogue or ANY
epilogue statement accepted by the symbolic epilogue evaluator `epStep`. -/
theorem gemmFast_inflightSound (name gridName : String) (extraParams : List String)
    (epi : Option HStmt) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel (mkFastGemm128HK name gridName extraParams epi))
    (aF : EpState) (hSym : KernelAst.epTransform? epi = some aF)
    (hI : (mkFastGemm128HK name gridName extraParams epi).inflightCheck 8 = true)
    (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches (mkFastGemm128HK name gridName extraParams epi)
      L.ptrs L.u32s L.kernarg)
    (hB : KernelAst.GemmBounds L)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 8 vk noteBytes stLaunch (gemmFastSpec (aF.acc.interp L.u32s) L) := by
  have hExecWP := gemmFast_execWP name gridName extraParams epi aF hSym L hB
  obtain ⟨hBoundA, hBoundB, hN128, hBoundC⟩ := hB
  let hk := mkFastGemm128HK name gridName extraParams epi
  have hBounds : HStoreBoundsOk 8 hk.body.storeSites L.u32s L.wgX L.wgY := by
    show HStoreBoundsOk 8 (mkFastGemm128HK name gridName extraParams epi).body.storeSites
      L.u32s L.wgX L.wgY
    rw [mkFastGemm128_storeSites_of_epTransform name gridName extraParams epi aF hSym]
    exact gemm128_storeBounds (fun _ hx => hx) L.u32s L.wgX L.wgY hN128 hBoundC
  have hFrameRun : ∀ Amat BmatT, GemmInit L (gemmKBlocks L) Amat BmatT →
      ∀ stF : BvWorkgroupState 8 32, InflightFtRun vk.emitted stLaunch stF →
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (gemmCAddr L r c) =
          aF.acc.interp L.u32s
            (wmmaBlockDotBv Amat BmatT (gemmKBlocks L) (128 * L.wgY + r) (128 * L.wgX + c))) ∧
      GemmFrame L stF.hbm := by
    intro Amat BmatT hInit stF hRun
    obtain ⟨hstF, hHbmEq, _, hPost, hFrame⟩ :=
      lowerHKernel_emitted_inflightFt_anyLaunch_of_check vk hVk hI hDU L.ptrs L.u32s L.wgX L.wgY
        hBounds L.kernarg hka L.hbm L.wgZ (hExecWP Amat BmatT hInit) hLaunch hRun
    exact ⟨fun r c hr hc => by rw [hHbmEq]; exact hPost r c hr hc,
      fun a ha => by rw [hHbmEq]; exact hFrame a ha⟩
  refine ⟨fun stF hRun => ⟨fun Amat BmatT hInit => (hFrameRun Amat BmatT hInit stF hRun).1,
      (hFrameRun _ _ (gemmInit_decode L (gemmKBlocks L)) stF hRun).2⟩, ?_,
    fun s hs => inflightFt_progress vk.emitted s hs, verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  obtain ⟨hC, _, _, _⟩ := HKernel.inflightCheck_sound hI
  have hCert0 := lockTraceCert_of_asyncCheck (HKernel.cfgAsyncCheck_sound hC).1
    L.ptrs L.u32s L.wgX L.wgY hBounds L.kernarg hka L.hbm L.wgZ
    (hExecWP _ _ (gemmInit_decode L (gemmKBlocks L)))
  have habi : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk
    rw [hVk]; rfl
  have hCertLds := hCert0
  rw [← habi, ← hVk] at hCertLds
  have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi L.hbm (fun _ => 0#32)
      L.kernarg (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch
  have hGI : vk.kernel.inflightCheck 8 32 = true := by
    rw [hVk]; exact HKernel.inflightCheck_gkernel hI
  obtain ⟨stF, hRunEx, _⟩ :=
    inflightFtRun_emitted_anyLaunch_exists vk hGI hDU L.hbm (fun _ => 0#32) L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)
      (by simpa using hCertLds) hLds
  exact ⟨stF, hRunEx⟩

/-- Shape `gemm`: `GemmKernelAst` under a 2-deep `CompileConfig` (reuses
`compileGemmAst_emitted_inflight_anyLaunch_sound`). -/
theorem gemm_inflightSound (g : GemmKernelAst) (cfg : CompileConfig) (suffix : String)
    (vk : VerifiedKernel) (noteBytes : ByteArray) (hDepth : cfg.pipeDepth = 2)
    (hVk : vk.kernel = lowerHKernel (compileGemmAst g cfg suffix))
    (hI : (compileGemmAst g cfg suffix).inflightCheck 8 = true)
    (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches (compileGemmAst g cfg suffix) L.ptrs L.u32s L.kernarg)
    (hB : KernelAst.GemmBounds L)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 8 vk noteBytes stLaunch (gemmSpec g L) := by
  obtain ⟨hBoundA, hBoundB, hN128, hBoundC⟩ := hB
  have key := fun (Amat BmatT : Nat → Nat → BitVec 16)
      (hInit : GemmInit L (gemmKBlocks L) Amat BmatT) =>
    compileGemmAst_emitted_inflight_anyLaunch_sound g cfg suffix vk noteBytes hDepth hVk hI hDU
      L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ Amat BmatT hInit.1 hInit.2
      hBoundA hBoundB hN128 hBoundC stLaunch hLaunch
  obtain ⟨_, hEx, hProg, hElf⟩ := key _ _ (gemmInit_decode L (gemmKBlocks L))
  refine ⟨fun stF hRun => ⟨fun Amat BmatT hInit r c => ((key Amat BmatT hInit).1 stF hRun).1 r c,
      fun a ha => ((key _ _ (gemmInit_decode L (gemmKBlocks L))).1 stF hRun).2 a ha⟩,
    hEx, hProg, hElf⟩

/-- **Generic multi-wave matrix adapter.** Any family of `HWgMatrixExecWP` judgments for the body
of `hk` (indexed by `i` with precondition `Pre i`, e.g. a BF16 view of the inputs), whose
postconditions constrain only HBM, yields the full end-to-end statement under `MatrixGate`.
This is the plug-in point for every matrix shape (and for a future matrix symbolic evaluator). -/
theorem matrixWg_inflightSound {ι : Type} (hk : HKernel) (NW : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk) (hG : KernelAst.MatrixGate hk NW)
    (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches hk L.ptrs L.u32s L.kernarg)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites L.u32s L.wgX L.wgY)
    (Pre : ι → Prop) (R : ι → (BitVec 64 → BitVec 32) → Prop)
    (hExec : ∀ i, Pre i → HWgMatrixExecWP hk NW hk.body
      { hbm := L.hbm, «lds» := fun _ => 0#32, wgX := L.wgX, wgY := L.wgY, ptrs := L.ptrs,
        u32s := L.u32s, loopIters := fun _ => 0#32,
        loopLims := collectPipelinedLoopLims hk.u32Params L.u32s hk.body (fun _ => 0#32),
        vregs := fun _ _ _ => 0#32 }
      (fun st => R i st.hbm))
    (hNE : ∃ i, Pre i)
    (stLaunch : BvWorkgroupState NW 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound NW vk noteBytes stLaunch (fun h => ∀ i, Pre i → R i h) := by
  have hGI : vk.kernel.inflightCheck NW 32 = true := by
    rw [hVk]
    rcases hG with hI | ⟨hC, hW, hT, hX⟩
    · exact HKernel.inflightCheck_gkernel hI
    · exact HKernel.cfgAsyncCheckG_gkernelInflightCheck hC hW hT hX
  have hCert0 : ∀ i, Pre i → LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun st => ∃ hstF : HWgMatrixState NW, st.hbm = hstF.hbm ∧ st.lds = hstF.lds ∧
        R i hstF.hbm) := by
    intro i hi
    rcases hG with hI | ⟨hC, _, _, _⟩
    · exact lockTraceCert_of_asyncCheck
        (HKernel.cfgAsyncCheck_sound (HKernel.inflightCheck_sound hI).1).1
        L.ptrs L.u32s L.wgX L.wgY hBounds L.kernarg hka L.hbm L.wgZ (hExec i hi)
    · have hA : hk.asyncCheckG NW = true := by
        unfold HKernel.cfgAsyncCheckG at hC
        simp only [Bool.and_eq_true] at hC
        exact hC.1.1
      exact lockTraceCert_of_asyncCheckG hA L.ptrs L.u32s L.wgX L.wgY hBounds L.kernarg hka
        L.hbm L.wgZ (hExec i hi)
  have habi : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk
    rw [hVk]; rfl
  have hCert : ∀ i, Pre i → LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun st => ∃ hstF : HWgMatrixState NW, st.hbm = hstF.hbm ∧ st.lds = hstF.lds ∧
        R i hstF.hbm) := by
    intro i hi
    rw [habi, hVk]; exact hCert0 i hi
  refine ⟨fun stF hRun i hi => ?_, ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  · obtain ⟨stF₀, hHbmEq, _, hstF, hH0, _, hR⟩ :=
      inflightFt_emitted_anyLaunch_of_lockTraceCert vk hGI hDU L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) (hCert i hi)
        hLaunch hRun
    rw [hHbmEq, hH0]
    exact hR
  · obtain ⟨i, hi⟩ := hNE
    have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi L.hbm (fun _ => 0#32)
        L.kernarg (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)
        stLaunch := by
      simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch
    obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_exists vk hGI hDU L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)
        (by simpa using hCert i hi) hLds
    exact ⟨stF, hRunEx⟩

/-- Shape `gemm1Deep`: the 1-deep 8-wave `128×128` WMMA GEMM (hoisted or unhoisted addresses). -/
theorem gemm1Deep_inflightSound (name : String) (hoist : Option MatrixAddrHoistSpec)
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel (mkGemm128Ablation1DeepHK name hoist))
    (hG : KernelAst.MatrixGate (mkGemm128Ablation1DeepHK name hoist) 8)
    (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches (mkGemm128Ablation1DeepHK name hoist) L.ptrs L.u32s L.kernarg)
    (hB : KernelAst.GemmBounds1 L)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 8 vk noteBytes stLaunch (gemm1DeepSpec L) := by
  obtain ⟨hBoundA, hBoundB, hN128, hBoundC⟩ := hB
  have hSites : (mkGemm128Ablation1DeepHK name hoist).body.storeSites =
      multiWaveWmmaGemm128FastRdna3HK.body.storeSites := rfl
  have hBounds : HStoreBoundsOk 8 (mkGemm128Ablation1DeepHK name hoist).body.storeSites
      L.u32s L.wgX L.wgY := by
    rw [hSites]
    exact gemm128_storeBounds (fun _ hx => hx) L.u32s L.wgX L.wgY hN128 hBoundC
  have hExec : ∀ p : (Nat → Nat → BitVec 16) × (Nat → Nat → BitVec 16),
      GemmInit L (2 * (L.u32s 2).toNat + 1) p.1 p.2 →
      HWgMatrixExecWP (mkGemm128Ablation1DeepHK name hoist) 8 (mkGemm128Ablation1DeepHK name hoist).body
        { hbm := L.hbm, «lds» := fun _ => 0#32, wgX := L.wgX, wgY := L.wgY, ptrs := L.ptrs,
          u32s := L.u32s, loopIters := fun _ => 0#32,
          loopLims := collectPipelinedLoopLims (mkGemm128Ablation1DeepHK name hoist).u32Params L.u32s
            (mkGemm128Ablation1DeepHK name hoist).body (fun _ => 0#32),
          vregs := fun _ _ _ => 0#32 }
        (fun st =>
          (∀ r c : Nat, r < 128 → c < 128 →
            st.hbm (L.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * L.wgY + r) * (L.u32s 1).toNat + (128 * L.wgX + c)))) =
              wmmaBlockDotBv p.1 p.2 (2 * (L.u32s 2).toNat + 1) (128 * L.wgY + r) (128 * L.wgX + c)) ∧
          (∀ a : BitVec 64,
            (∀ r c : Nat, r < 128 → c < 128 →
              L.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * L.wgY + r) * (L.u32s 1).toNat + (128 * L.wgX + c))) ≠ a) →
            st.hbm a = L.hbm a)) := by
    intro p hp
    exact wgGemm128Ablation1Deep_execWP name hoist L.ptrs L.u32s L.hbm L.wgX L.wgY p.1 p.2
      hp.1 hp.2 hBoundA hBoundB hN128 hBoundC
  have h := matrixWg_inflightSound (ι := (Nat → Nat → BitVec 16) × (Nat → Nat → BitVec 16))
    (mkGemm128Ablation1DeepHK name hoist) 8 vk noteBytes hVk hG hDU
    L hka hBounds (fun p => GemmInit L (2 * (L.u32s 2).toNat + 1) p.1 p.2)
    (fun p (h : BitVec 64 → BitVec 32) => (∀ r c : Nat, r < 128 → c < 128 →
        h (L.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * L.wgY + r) * (L.u32s 1).toNat + (128 * L.wgX + c)))) =
          wmmaBlockDotBv p.1 p.2 (2 * (L.u32s 2).toNat + 1) (128 * L.wgY + r) (128 * L.wgX + c)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          L.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * L.wgY + r) * (L.u32s 1).toNat + (128 * L.wgX + c))) ≠ a) →
        h a = L.hbm a))
    hExec ⟨(gemmDecode L (L.ptrs 0), gemmDecode L (L.ptrs 1)), gemmInit_decode L _⟩ stLaunch hLaunch
  obtain ⟨hF, hEx, hProg, hElf⟩ := h
  refine ⟨fun stF hRun => ⟨fun Amat BmatT hInit => ?_, ?_⟩, hEx, hProg, hElf⟩
  · exact (hF stF hRun (Amat, BmatT) hInit).1
  · exact (hF stF hRun (gemmDecode L (L.ptrs 0), gemmDecode L (L.ptrs 1))
      (gemmInit_decode L (2 * (L.u32s 2).toNat + 1))).2

end Sound

-- ===========================================================================
-- 5. The proved-once end-to-end compiler theorem
-- ===========================================================================

section Master

variable [OpLean.Lang.HwFp]

/-- **Proved-once end-to-end theorem of the automatic compiler, for every `KernelAst`.**

For every source kernel `k`, every `VerifiedKernel` `vk` built from `k.compile` that passes the
decidable gates `k.Gates vk`, every launch `L` meeting `k.LaunchOk L`, and EVERY hardware launch
state `stLaunch` agreeing with the ABI on the kernarg pointer / workgroup ids / dispatch registers
(arbitrary junk in all other VGPRs, SGPRs, padding SGPRs, AGPRs, `scc`):
1. every complete free-running in-flight run of `vk.emitted` ends with an HBM satisfying the
   source semantics `k.Spec L` (values + frame);
2. a complete run exists (non-vacuity);
3. the in-flight machine never deadlocks;
4. the ELF64 `.co` certificate holds.
No per-kernel machine-level proof is involved. -/
theorem KernelAst.compile_sound (k : KernelAst) (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = k.compile) (hG : k.Gates vk) (L : KLaunch) (hL : k.LaunchOk L)
    (stLaunch : BvWorkgroupState k.numWaves 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound k.numWaves vk noteBytes stLaunch (k.Spec L) := by
  cases k with
  | word w cfg s =>
      obtain ⟨hPow, hI, hC, hDU⟩ := hG
      obtain ⟨hka, hBound, hSep⟩ := hL
      exact compileWordAst_emitted_inflight_anyLaunch_sound w cfg s vk noteBytes rfl hPow hVk
        hI hC hDU L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ hBound hSep stLaunch hLaunch
  | gemm g cfg s =>
      obtain ⟨hDepth, hI, hDU⟩ := hG
      obtain ⟨hka, hB⟩ := hL
      exact gemm_inflightSound g cfg s vk noteBytes hDepth hVk hI hDU L hka hB stLaunch hLaunch
  | tileWg hk nw =>
      obtain ⟨hS, hI, hC, hDU⟩ := hG
      obtain ⟨hka, hBound, hSep⟩ := hL
      obtain ⟨aF, hSym⟩ := Option.isSome_iff_exists.1 hS
      have h := tileWg_inflightSound hk nw vk noteBytes hVk aF hSym hI hC hDU L hka hBound hSep
        stLaunch hLaunch
      have hEq : KernelAst.Spec (.tileWg hk nw) L =
          fun h => StoresWg nw 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs h := by
        funext h; simp only [KernelAst.Spec, hSym]
      rw [hEq]; exact h
  | tileWave hk =>
      obtain ⟨hS, hW, hwf, hI, hDU⟩ := hG
      obtain ⟨hka, hBound⟩ := hL
      obtain ⟨aF, hSym⟩ := Option.isSome_iff_exists.1 hS
      have h := tileWave_inflightSound hk vk noteBytes hVk aF hSym hW hwf hI hDU L hka hBound
        stLaunch hLaunch
      have hEq : KernelAst.Spec (.tileWave hk) L =
          fun h => StoresWave 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs h := by
        funext h; simp only [KernelAst.Spec, hSym]
      rw [hEq]; exact h
  | gemmFast n gn ps epi =>
      obtain ⟨hS, hI, hDU⟩ := hG
      obtain ⟨hka, hB⟩ := hL
      obtain ⟨aF, hSym⟩ := Option.isSome_iff_exists.1 hS
      have h := gemmFast_inflightSound n gn ps epi vk noteBytes hVk aF hSym hI hDU L hka hB
        stLaunch hLaunch
      have hEq : KernelAst.Spec (.gemmFast n gn ps epi) L = gemmFastSpec (aF.acc.interp L.u32s) L := by
        funext h; simp only [KernelAst.Spec, hSym]
      rw [hEq]; exact h
  | gemm1Deep n hoist =>
      obtain ⟨hMG, hDU⟩ := hG
      obtain ⟨hka, hB⟩ := hL
      exact gemm1Deep_inflightSound n hoist vk noteBytes hVk hMG hDU L hka hB stLaunch hLaunch
  | lane l =>
      obtain ⟨hwf, hI, hDU⟩ := hG
      exact lane_inflightSound l vk noteBytes hVk hwf hI hDU L hL stLaunch hLaunch

end Master

-- ===========================================================================
-- 6. Spec extraction lemmas (for users proving math about `KernelAst.Spec`)
-- ===========================================================================

section SpecLemmas

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
/-- The canonical (zero-junk) hardware launch state satisfies `AbiLaunchAgree`; hence every
`KernelAst.compile_sound` instance also covers the canonical launch. -/
theorem abiLaunchAgree_refl {NW W : Nat} (pad : Nat) (abiCfg : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    AbiLaunchAgree pad abiCfg hbm kernarg wgX wgY wgZ
      (abiLaunchBvWorkgroupState pad NW W abiCfg hbm kernarg wgX wgY wgZ) :=
  ⟨rfl, rfl, rfl, fun _ => DefAgree.refl _ _⟩

/-- `tileWg` with a single full-tile store: values (canonical lane-index form) + frame. -/
theorem KernelAst.spec_tileWg_single {hk : HKernel} {nw : Nat} {L : KLaunch}
    {h : BitVec 64 → BitVec 32} {tid : Nat} {v : WE}
    (hSym : (symStep true hk.body {}).map Auto.WState.outs = some [.full tid v])
    (hS : (KernelAst.tileWg hk nw).Spec L h) :
    (∀ (w : Fin nw) (l : Fin 32),
      h (hElemAddr64 (L.ptrs tid) L.wgX (nw * 32) 0 (w.val * 32 + l.val)) =
        v.canonWg nw 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) (w.val * 32 + l.val)) ∧
    (∀ a : BitVec 64,
      (∀ (w : Fin nw) (l : Fin 32), a ≠ hElemAddr64 (L.ptrs tid) L.wgX (nw * 32) 0 (w.val * 32 + l.val)) →
      h a = L.hbm a) := by
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS', hOuts⟩ := hSym
  simp only [KernelAst.Spec, hS'] at hS
  rw [hOuts] at hS
  obtain ⟨h0, hh0, hVal, hFr⟩ := hS
  exact ⟨fun w l => by rw [hVal w l, evalWg_eq_canonWg nw 32 _ (Fin.pos l)],
    fun a ha => (hFr a ha).trans (congrFun hh0 a)⟩

/-- `tileWave` with a single predicated-tail store: in-bounds values + frame. -/
theorem KernelAst.spec_tileWave_tail {hk : HKernel} {L : KLaunch}
    {h : BitVec 64 → BitVec 32} {tid lenId bs : Nat} {v : WE}
    (hSym : (symStep false hk.body {}).map Auto.WState.outs = some [.tail tid lenId bs v])
    (hBs : 4 * (L.wgX * bs + 0 + 32) < 2 ^ 32)
    (hS : (KernelAst.tileWave hk).Spec L h) :
    (∀ l : Fin 32, L.wgX * bs + l.val < (L.u32s lenId).toNat →
      h (hElemAddr64 (L.ptrs tid) L.wgX bs 0 l.val) =
        v.canonWave 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) l.val) ∧
    (∀ a : BitVec 64,
      (∀ l : Fin 32, L.wgX * bs + l.val < (L.u32s lenId).toNat →
        a ≠ hElemAddr64 (L.ptrs tid) L.wgX bs 0 l.val) →
      h a = L.hbm a) := by
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS', hOuts⟩ := hSym
  simp only [KernelAst.Spec, hS'] at hS
  rw [hOuts] at hS
  obtain ⟨h0, hh0, hVal, hFr⟩ := hS
  have hInj : LaneInj 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) tid bs :=
    suiteElemAddr64_inj (L.ptrs tid) L.wgX bs 0 hBs
  exact ⟨fun l hl => by rw [hVal hInj l hl, evalWave_eq_canonWave],
    fun a ha => (hFr a ha).trans (congrFun hh0 a)⟩

/-- `tileWave` with a single full-tile store: values + frame. -/
theorem KernelAst.spec_tileWave_full {hk : HKernel} {L : KLaunch}
    {h : BitVec 64 → BitVec 32} {tid : Nat} {v : WE}
    (hSym : (symStep false hk.body {}).map Auto.WState.outs = some [.full tid v])
    (hBound : 4 * (L.wgX * 32 + 32) < 2 ^ 32)
    (hS : (KernelAst.tileWave hk).Spec L h) :
    (∀ l : Fin 32, h (hElemAddr64 (L.ptrs tid) L.wgX 32 0 l.val) =
        v.canonWave 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) l.val) ∧
    (∀ a : BitVec 64, (∀ l : Fin 32, a ≠ hElemAddr64 (L.ptrs tid) L.wgX 32 0 l.val) →
      h a = L.hbm a) := by
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS', hOuts⟩ := hSym
  simp only [KernelAst.Spec, hS'] at hS
  rw [hOuts] at hS
  obtain ⟨h0, hh0, hVal, hFr⟩ := hS
  have hInj : LaneInj 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) tid 32 :=
    suiteElemAddr64_inj (L.ptrs tid) L.wgX 32 0 (by simpa using hBound)
  exact ⟨fun l => by rw [hVal hInj l, evalWave_eq_canonWave],
    fun a ha => (hFr a ha).trans (congrFun hh0 a)⟩

/-- `gemmFast`: the spec with the extracted epilogue transform. -/
theorem KernelAst.spec_gemmFast {n gn : String} {ps : List String} {epi : Option HStmt}
    {aF : EpState} (hSym : KernelAst.epTransform? epi = some aF) {L : KLaunch}
    {h : BitVec 64 → BitVec 32}
    (hS : (KernelAst.gemmFast n gn ps epi).Spec L h) :
    gemmFastSpec (aF.acc.interp L.u32s) L h := by
  simp only [KernelAst.Spec, hSym] at hS
  exact hS

end SpecLemmas

end OpLean.Compiler.Language
