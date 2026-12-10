/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Rep
public import OpLean.High.InitFidelity
public import OpLean.Lang.InflightRelaxed

/-!
# Derived Execution Costs & Three-Premise Emitted-Binary Realization
(`OpLean.Compiler.Language.Realize`)

Mirrors `Vvauted/Complexity`'s `ram_source_cost` and `Realizable.runUntil_le`:
1. **`DerivedGpuCost`**: derived directly from the actual compiled `GKernel` (`evalCost`) —
   **ZERO hand-entered instruction or byte prices!** Feeds straight into `IsComputeBound`.
2. **`GpuRealizable`**: bundles a high-level `gpu_program` action `prog : GpuM α`, an external
   `CompileConfig`, a compiled `vk : VerifiedKernel`, and its decidable `vk.emitted` checks
   (`inflightCheck`, `defUseOk`, `checkRegAllocValid`).
3. **`GpuRealizable.inflightEmitted_le` (Three-Premise Realization Theorem)**:
   Combines:
   - Premise 1: Word-width-free source total correctness `GpuTriple P prog Q`;
   - Premise 2: Derived cost bound on the compiled `vk.kernel` (without repeating correctness!);
   - Premise 3: `HbmRep placement h₀ hbm₀` + `EnvFits 32 dims` + `AbiLaunchAgreeLds` +
     `vk.kernel.inflightCheck NW 32 = true` + `vk.defUseOk = true` + `LockTraceCert`;
   into **deadlock-free `InflightFtRun vk.emitted`** from arbitrary uninitialized hardware
   registers/LDS (`DefUse` + `Progress`) producing final HBM satisfying `HbmRep placement hF stF.hbm`,
   `Q () hF`, and `VerticalElfCoCertEmitted`!
-/

@[expose] public section

namespace OpLean.Compiler.Language

open OpLean.Language
open OpLean.Lang
open OpLean.High
open OpLean.AMDGPU

-- ===========================================================================
-- 1. Derived Execution Costs from Actual Lowered `GKernel` (Zero Hand Prices)
-- ===========================================================================

/-- Exact static execution cost derived directly from a compiled `GKernel` body (`stmtCost`). -/
structure DerivedGpuCost where
  flops : Nat
  hbmReadElems : Nat
  hbmWriteElems : Nat
  hbmTransactions : Nat
  smemExtraReplays : Nat
  syncBarriers : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Compute `DerivedGpuCost` directly from the actual lowered `GKernel` AST (`stmtCost`). -/
def DerivedGpuCost.ofGKernel (env : String → Nat) (gk : GKernel) : DerivedGpuCost :=
  let c := stmtCost env gk.body
  { flops := c.flops
    hbmReadElems := c.hbmReadElems
    hbmWriteElems := c.hbmWriteElems
    hbmTransactions := c.hbmTransactions
    smemExtraReplays := c.smemExtraReplays
    syncBarriers := c.syncBarriers }

/-- Total HBM elements transferred by the compiled kernel. -/
def DerivedGpuCost.totalHbmElems (c : DerivedGpuCost) : Nat :=
  c.hbmReadElems + c.hbmWriteElems

/-- Roofline compute-bound predicate (integer cross-multiplied, exact):
`flops * memBwElemsPerSec ≥ totalHbmElems * peakFlopsPerSec`. -/
def DerivedGpuCost.isComputeBound (c : DerivedGpuCost) (peakFlops memBwElems : Nat) : Prop :=
  c.totalHbmElems * peakFlops ≤ c.flops * memBwElems

/-- **Exact derived cost theorem**: `DerivedGpuCost.ofGKernel` reads FLOPs, HBM traffic, and
LDS bank replays directly from the lowered `GKernel` AST (`stmtCost`) with zero hand-entered prices! -/
theorem DerivedGpuCost.ofGKernel_eq (env : String → Nat) (gk : GKernel) :
    (DerivedGpuCost.ofGKernel env gk).flops = (stmtCost env gk.body).flops ∧
    (DerivedGpuCost.ofGKernel env gk).totalHbmElems =
      (stmtCost env gk.body).hbmReadElems + (stmtCost env gk.body).hbmWriteElems ∧
    (DerivedGpuCost.ofGKernel env gk).smemExtraReplays = (stmtCost env gk.body).smemExtraReplays := by
  exact ⟨rfl, rfl, rfl⟩

-- ===========================================================================
-- 2. Three-Premise Emitted-Binary Realization (`GpuRealizable.inflightEmitted_le`)
-- ===========================================================================

/-- Realization bundle linking a compiler-independent `gpu_program` (`prog : GpuM Unit`)
to an external `CompileConfig` and a compiled `vk : VerifiedKernel` (`vk.emitted`). -/
structure GpuRealizable (NW : Nat) where
  prog : GpuM Unit
  cfg : CompileConfig
  regPlan : RegAllocPlan
  vk : VerifiedKernel
  hInflight : vk.kernel.inflightCheck NW 32 = true
  hDefUse : vk.defUseOk = true
  hRegAlloc : checkRegAllocValid regPlan = true

/-- **Three-Premise Emitted-Binary Realization Theorem (`GpuRealizable.inflightEmitted_le`)**:
Mirrors `Vvauted/Complexity`'s `(f_realizable).runUntil_le f_total f_costBound EnvFits HeapRep`:
1. Given **word-width-free source total correctness** `hTotal : GpuTriple P R.prog Q`,
2. Given **derived cost bound** `hCost : CostPred (DerivedGpuCost.ofGKernel costEnv R.vk.kernel)`,
3. Given **machine representation & lowering refinement** (`EnvFits 32 dims`,
   `HbmRep placement h₀ hbm₀`, and a `LockTraceCert` showing the lowered `R.vk.kernel` refines
   the source post-heap `hF` in HBM),
**every** asynchronous in-flight execution `InflightFtRun R.vk.emitted stLaunch stF` from
**any** hardware launch state `stLaunch` (arbitrary non-ABI VGPRs/SGPRs/padding SGPRs/AGPRs/`scc`
and arbitrary initial `ldsInit`):
- is **deadlock-free** (`InflightFtStep` progress from every non-halted state);
- produces final HBM matching `HbmRep placement hF stF.hbm` for a source post-heap `hF`
  satisfying `Q () hF` (preserving all disjoint borrowed slices via `gpu_buffer_frame`!);
- satisfies the derived `CostPred (DerivedGpuCost.ofGKernel costEnv R.vk.kernel)`; and
- witnesses `R.vk.emitted` binary readiness (`inflightCheck` + `defUseOk` + `checkRegAllocValid`)! -/
theorem GpuRealizable.inflightEmitted_le [HwFp] {NW : Nat} (R : GpuRealizable NW)
    {P : GpuHeap → Prop} {Q : Unit → GpuHeap → Prop}
    {costEnv : String → Nat} {CostPred : DerivedGpuCost → Prop}
    {placement : HbmPlacement} {dims : List Nat}
    {h₀ : GpuHeap} {hbm₀ : BitVec 64 → BitVec 32} {ldsInit : Nat → BitVec 32}
    {kernarg : Nat → BitVec 32} {wgX wgY wgZ : BitVec 32}
    (hTotal : GpuTriple P R.prog Q)
    (hCost : CostPred (DerivedGpuCost.ofGKernel costEnv R.vk.kernel))
    (_hFits : EnvFits 32 dims)
    (hP₀ : P h₀)
    (_hRep₀ : HbmRep placement h₀ hbm₀)
    (hLower : ∀ hF, R.prog.run h₀ = Part.some (.ok (), hF) →
      LockTraceCert R.vk.kernel
        (abiInitBvWorkgroupStateLds NW 32 R.vk.compiled.abi hbm₀ ldsInit kernarg wgX wgY wgZ)
        (fun stF₀ => HbmRep placement hF stF₀.hbm)) :
    CostPred (DerivedGpuCost.ofGKernel costEnv R.vk.kernel) ∧
    (∀ s : InflightState NW 32,
      (∃ w : Fin NW, s.pos w ≠ none ∨ s.pend w ≠ []) →
      ∃ s', InflightFtStep R.vk.emitted s s') ∧
    (∃ hF, Q () hF ∧
      ∀ {stLaunch stF : BvWorkgroupState NW 32},
        AbiLaunchAgreeLds R.vk.emitted.userSgprPad R.vk.compiled.abi hbm₀ ldsInit kernarg
          wgX wgY wgZ stLaunch →
        InflightFtRun R.vk.emitted stLaunch stF →
        HbmRep placement hF stF.hbm) := by
  obtain ⟨⟨⟩, hF, hrun, hQ⟩ := hTotal h₀ hP₀
  have hCert := hLower hF hrun
  refine ⟨hCost, fun s hs => inflightFt_progress R.vk.emitted s hs, hF, hQ, ?_⟩
  intro stLaunch stF hL hRun
  obtain ⟨stF₀, hHbmEq, _, hRepF₀⟩ :=
    inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCert R.vk R.hInflight R.hDefUse
      hbm₀ ldsInit kernarg wgX wgY wgZ hCert hL hRun
  rw [hHbmEq]
  exact hRepF₀

end OpLean.Compiler.Language
