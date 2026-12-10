/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Realize
public import OpLean.Llm.SpecFull

/-!
# Three-Tier Compositional Meta-Theory: 3D Grid `InflightGridRun` & Verified Transformer Layer
(`OpLean.Grid.InflightGrid`)

Completes the 3-tier compositional verification story on `vk.emitted` binaries:
- **Tier 1 (Intra-Kernel)**: `InflightFtRun vk.emitted` + `DefUse` + `Progress` (Steps 1–7) and
  `gpu_program` / `GpuRealizable.inflightEmitted_le` (Phases 2–3).
- **Tier 2 (Inter-Workgroup Concurrent 3D Grid — `InflightGridRun`)**:
  Models a 3D launch grid `(gx, gy, gz)` of `N` concurrent workgroups sharing a single global HBM
  `BitVec 64 → BitVec 32` while each workgroup executes `vk.emitted` asynchronously via
  `InflightFtStep` with private LDS, registers, and in-flight queues.
  * `inflightGrid_progress`: 3D grid deadlock-free progress from any non-halted grid state;
  * `inflightGrid_disjoint_sound`: an abstract confluence lemma. **Caveat:** its hypotheses
    `hStepFrame` / `hStepIndep` quantify over *all* in-flight states (reachable or not) and are
    not satisfiable by real kernels (an arbitrary unreachable state may issue a store anywhere,
    and performed entries carry HBM snapshots, so local states never agree across different
    HBMs). It is kept for reference only. The usable theorem is
    `OpLean.Grid.inflightGrid_sound_of_confined` (`OpLean.Grid.GridSound`), whose hypotheses are
    about states reachable *in isolation* from the launch state and are discharged mechanically
    by the pointer-provenance check (`OpLean.Grid.PtrProv`); it is instantiated for catalogue
    kernels in `OpLean.Grid.GridGemm` / `OpLean.Grid.GridLane`.
- **Stage catalogue (`smollm2TransformerLayerPlan`, `verifiedTransformerLayer_emitted_inflight_sound`)**:
  **Not a verified transformer layer.** These only list nine stage kernels of a decoder layer and
  restate, for each of them independently, facts already proved per kernel (`inflightCheck`,
  `defUseOk`, progress, any-launch transfer). No buffers are wired between stages,
  `InflightPipelineRun` is not used, there is no layer-level specification, and the shapes are
  not checked against what the kernels support (the GEMMs are `128 × 128`-tile kernels; SmolLM2's
  hidden size 576 is not a multiple of 128). `transformerStageCatalogue_emitted_inflight_facts`
  is the same statement under an accurate name. A genuine multi-kernel composition over shared
  HBM is `OpLean.Grid.linearRmsNorm_pipeline_sound` (`OpLean.Grid.Pipeline`).
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.High
open OpLean.Language
open OpLean.Compiler.Language
open OpLean.AMDGPU

-- ===========================================================================
-- 1. Tier 2: Concurrent 3D Grid `InflightGridState` & `InflightGridRun`
-- ===========================================================================

/-- 3D launch grid dimensions `(gx, gy, gz)`. -/
structure GridDim where
  gx : Nat
  gy : Nat
  gz : Nat
  deriving Repr, DecidableEq, Inhabited

def GridDim.total (g : GridDim) : Nat := g.gx * g.gy * g.gz

/-- Per-workgroup local state (private LDS, kernarg, wave registers, CFG positions, and
in-flight queues; global HBM is shared across all workgroups in `InflightGridState`). -/
structure WgLocalState (NW W : Nat) where
  localLds : Nat → BitVec 32
  kernarg : Nat → BitVec 32
  localWaves : Fin NW → BvWavePriv W
  pos : Fin NW → Option CfgPos
  pend : Fin NW → List (InflightOp W)

/-- Reconstruct a full `InflightState NW W` for workgroup `wg` given shared `hbm`. -/
def WgLocalState.toInflight {NW W : Nat} (hbm : BitVec 64 → BitVec 32)
    (loc : WgLocalState NW W) : InflightState NW W :=
  { wg := { hbm := hbm, «lds» := loc.localLds, kernarg := loc.kernarg, «waves» := loc.localWaves }
    pos := loc.pos
    pend := loc.pend }

/-- Extract updated local state from an `InflightState NW W`. -/
def WgLocalState.ofInflight {NW W : Nat} (s : InflightState NW W) : WgLocalState NW W :=
  { localLds := s.wg.lds, kernarg := s.wg.kernarg, localWaves := s.wg.waves,
    pos := s.pos, pend := s.pend }

/-- Concurrent `N`-workgroup GPU grid state sharing ONE global HBM. -/
structure InflightGridState (N NW W : Nat) where
  hbm : BitVec 64 → BitVec 32
  wgs : Fin N → WgLocalState NW W

/-- Single asynchronous step of a concurrent `N`-workgroup grid: any workgroup `g : Fin N`
takes one `InflightFtStep prog` on its local view of the shared `hbm`, updating shared `hbm`
and its own local state `wgs g`. -/
inductive InflightGridStep [HwFp] {N NW W : Nat} (prog : Cdna3Program) :
    InflightGridState N NW W → InflightGridState N NW W → Prop where
  | wgStep (gs : InflightGridState N NW W) (g : Fin N) (s' : InflightState NW W) :
      InflightFtStep prog ((gs.wgs g).toInflight gs.hbm) s' →
      InflightGridStep prog gs
        { hbm := s'.wg.hbm
          wgs := fun g' => if g' == g then WgLocalState.ofInflight s' else gs.wgs g' }

/-- Reflexive-transitive closure of `InflightGridStep`. -/
inductive InflightGridExec [HwFp] {N NW W : Nat} (prog : Cdna3Program) :
    InflightGridState N NW W → InflightGridState N NW W → Prop where
  | refl (gs : InflightGridState N NW W) : InflightGridExec prog gs gs
  | step {gs₁ gs₂ gs₃ : InflightGridState N NW W} :
      InflightGridStep prog gs₁ gs₂ →
      InflightGridExec prog gs₂ gs₃ →
      InflightGridExec prog gs₁ gs₃

/-- Complete 3D grid run: every workgroup starts at `(0, 0)` with empty in-flight queues and
halts with empty in-flight queues. -/
def InflightGridRun [HwFp] {N NW W : Nat} (prog : Cdna3Program)
    (hbm₀ : BitVec 64 → BitVec 32)
    (initWgs : Fin N → WgLocalState NW W)
    (hbmF : BitVec 64 → BitVec 32) : Prop :=
  (∀ g w, (initWgs g).pos w = some (0, 0) ∧ (initWgs g).pend w = []) ∧
  ∃ finalWgs : Fin N → WgLocalState NW W,
    (∀ g w, (finalWgs g).pos w = none ∧ (finalWgs g).pend w = []) ∧
    InflightGridExec prog ⟨hbm₀, initWgs⟩ ⟨hbmF, finalWgs⟩

/-- **3D Grid Deadlock-Free Progress (`inflightGrid_progress`)**:
From ANY concurrent `N`-workgroup grid state where at least one workgroup has a running wave
or an in-flight memory operation, `InflightGridStep prog` can always take a step! -/
theorem inflightGrid_progress [HwFp] {N NW W : Nat} (prog : Cdna3Program)
    (gs : InflightGridState N NW W)
    (hactive : ∃ (g : Fin N) (w : Fin NW), (gs.wgs g).pos w ≠ none ∨ (gs.wgs g).pend w ≠ []) :
    ∃ gs', InflightGridStep prog gs gs' := by
  obtain ⟨g, w, hw⟩ := hactive
  obtain ⟨s', hstep⟩ := inflightFt_progress prog ((gs.wgs g).toInflight gs.hbm) ⟨w, hw⟩
  exact ⟨_, InflightGridStep.wgStep gs g s' hstep⟩

/-- Deterministic disjoint-footprint HBM merge of `N` per-workgroup output HBM functions:
if address `a` belongs to `OwnedWrite g`, take `wgHbm g a`; otherwise preserve `hbm₀ a`. -/
def mergeGridHbm {N : Nat} (OwnedWrite : Fin N → BitVec 64 → Prop)
    (hbm₀ : BitVec 64 → BitVec 32) (wgHbm : Fin N → BitVec 64 → BitVec 32)
    (hbmF : BitVec 64 → BitVec 32) : Prop :=
  (∀ (g : Fin N) (a : BitVec 64), OwnedWrite g a → hbmF a = wgHbm g a) ∧
  (∀ (a : BitVec 64), (∀ g : Fin N, ¬ OwnedWrite g a) → hbmF a = hbm₀ a)

/-- **3D Grid Disjoint-Footprint Confluence (`inflightGrid_disjoint_sound`)** — abstract lemma;
its hypotheses quantify over *all* states and are not satisfiable by real kernels. Use
`OpLean.Grid.inflightGrid_sound_of_confined` instead (reachable-state hypotheses, instantiated for
catalogue kernels):
If every workgroup `g`'s transitions only write inside `OwnedWrite g` (pairwise disjoint across
`g₁ ≠ g₂`) and each workgroup's isolated execution is insensitive to writes in other workgroups'
`OwnedWrite g'` (read-write separation), then ANY concurrent `InflightGridExec` projects cleanly
to `N` independent single-workgroup `InflightFtExec` runs AND merges deterministically via
`mergeGridHbm`! -/
theorem inflightGrid_disjoint_sound [HwFp] {N NW W : Nat} (prog : Cdna3Program)
    (OwnedWrite : Fin N → BitVec 64 → Prop)
    (hPairwiseDisj : ∀ (g₁ g₂ : Fin N) (a : BitVec 64),
      g₁ ≠ g₂ → OwnedWrite g₁ a → ¬ OwnedWrite g₂ a)
    (hStepFrame : ∀ (g : Fin N) (s s' : InflightState NW W),
      InflightFtStep prog s s' →
      ∀ a, ¬ OwnedWrite g a → s'.wg.hbm a = s.wg.hbm a)
    (hStepIndep : ∀ (g : Fin N) (hbm₁ hbm₂ : BitVec 64 → BitVec 32)
      (loc : WgLocalState NW W) (s₁' : InflightState NW W),
      (∀ a, (∀ g' : Fin N, g' ≠ g → ¬ OwnedWrite g' a) → hbm₁ a = hbm₂ a) →
      InflightFtStep prog (loc.toInflight hbm₁) s₁' →
      ∃ s₂', InflightFtStep prog (loc.toInflight hbm₂) s₂' ∧
        WgLocalState.ofInflight s₂' = WgLocalState.ofInflight s₁' ∧
        ∀ a, OwnedWrite g a → s₂'.wg.hbm a = s₁'.wg.hbm a)
    {gs₀ gsF : InflightGridState N NW W}
    (hExec : InflightGridExec prog gs₀ gsF) :
    ∃ wgHbm : Fin N → BitVec 64 → BitVec 32,
      (∀ g : Fin N,
        InflightFtExec prog ((gs₀.wgs g).toInflight gs₀.hbm)
          ((gsF.wgs g).toInflight (wgHbm g))) ∧
      mergeGridHbm OwnedWrite gs₀.hbm wgHbm gsF.hbm := by
  induction hExec with
  | refl gs =>
      refine ⟨fun _ => gs.hbm, fun g => .refl _, fun _ _ _ => rfl, fun _ _ => rfl⟩
  | @step gs₁ gs₂ gs₃ hStep _ ih =>
      cases hStep with
      | wgStep gAct s' hft =>
          let gs₂ : InflightGridState N NW W :=
            { hbm := s'.wg.hbm
              wgs := fun g' => if g' == gAct then WgLocalState.ofInflight s' else gs₁.wgs g' }
          obtain ⟨wgHbm₂, hExec₂, hMerge₂_own, hMerge₂_out⟩ := ih
          -- Cleaner: lift each workgroup's isolated execution from gs₁.hbm
          have hLift : ∀ (g : Fin N) (h₁ h₂ : BitVec 64 → BitVec 32)
              (loc₁ locF : WgLocalState NW W) (hF₁ : BitVec 64 → BitVec 32),
              (∀ a, (∀ g' : Fin N, g' ≠ g → ¬ OwnedWrite g' a) → h₁ a = h₂ a) →
              InflightFtExec prog (loc₁.toInflight h₁) (locF.toInflight hF₁) →
              ∃ hF₂, InflightFtExec prog (loc₁.toInflight h₂) (locF.toInflight hF₂) ∧
                (∀ a, OwnedWrite g a → hF₂ a = hF₁ a) ∧
                (∀ a, ¬ OwnedWrite g a → hF₂ a = h₂ a) := by
            intro g h₁ h₂ loc₁ locF hF₁ hAg hex
            generalize hS1 : loc₁.toInflight h₁ = sStart at hex
            generalize hSF : locF.toInflight hF₁ = sEnd at hex
            induction hex generalizing loc₁ h₁ h₂ with
            | refl _ =>
                subst hS1
                have heqL : loc₁ = locF := by
                  cases loc₁; cases locF
                  simp [WgLocalState.toInflight] at hSF
                  obtain ⟨⟨_, rfl, rfl, rfl⟩, rfl, rfl⟩ := hSF; rfl
                have heqH : h₁ = hF₁ := by
                  simp [WgLocalState.toInflight] at hSF; exact hSF.1.1.symm
                subst heqL; subst heqH
                refine ⟨h₂, .refl _, fun a ha => (hAg a (fun g' hne => hPairwiseDisj g g' a hne.symm ha)).symm,
                  fun _ _ => rfl⟩
            | @step sA sB sC hst _ ihx =>
                subst hS1
                obtain ⟨sB₂, hst₂, hLocEq, hOwnEq⟩ := hStepIndep g h₁ h₂ loc₁ sB hAg hst
                have hAgB : ∀ a, (∀ g' : Fin N, g' ≠ g → ¬ OwnedWrite g' a) →
                    sB.wg.hbm a = sB₂.wg.hbm a := by
                  intro a hall
                  by_cases ho : OwnedWrite g a
                  · exact (hOwnEq a ho).symm
                  · rw [hStepFrame g _ _ hst a ho, hStepFrame g _ _ hst₂ a ho]
                    exact hAg a hall
                have hB1 : (WgLocalState.ofInflight sB).toInflight sB.wg.hbm = sB := by
                  cases sB with | mk wg pos pend => cases wg; rfl
                have hB2 : (WgLocalState.ofInflight sB).toInflight sB₂.wg.hbm = sB₂ := by
                  rw [← hLocEq]
                  cases sB₂ with | mk wg pos pend => cases wg; rfl
                obtain ⟨hF₂, hex₂, hOwnF, hOutF⟩ :=
                  ihx sB.wg.hbm sB₂.wg.hbm (WgLocalState.ofInflight sB) hAgB hB1 hSF
                rw [hB2] at hex₂
                refine ⟨hF₂, .step hst₂ hex₂, hOwnF, fun a hno => ?_⟩
                rw [hOutF a hno, hStepFrame g _ _ hst₂ a hno]; rfl
          -- Construct per-workgroup final HBM from gs₁.hbm
          have hPerWg : ∀ g : Fin N, ∃ hF,
              InflightFtExec prog ((gs₁.wgs g).toInflight gs₁.hbm) ((gs₃.wgs g).toInflight hF) ∧
              (∀ a, OwnedWrite g a → hF a = wgHbm₂ g a) ∧
              (∀ a, ¬ OwnedWrite g a → hF a = gs₁.hbm a) := by
            intro g
            by_cases hga : g = gAct
            · subst hga
              have heq2 : (gs₂.wgs g) = WgLocalState.ofInflight s' := by simp [gs₂]
              have hex2g := hExec₂ g
              rw [heq2] at hex2g
              have hs'eq : (WgLocalState.ofInflight s').toInflight gs₂.hbm = s' := by
                cases s' with | mk wg pos pend => cases wg; rfl
              rw [hs'eq] at hex2g
              refine ⟨wgHbm₂ g, .step hft hex2g, fun _ _ => rfl, fun a hno => ?_⟩
              -- prove frame along hex2g
              have hframe2 : ∀ {sA sB : InflightState NW W},
                  InflightFtExec prog sA sB → ∀ a, ¬ OwnedWrite g a → sB.wg.hbm a = sA.wg.hbm a := by
                intro sA sB hexA a hna
                induction hexA with
                | refl _ => rfl
                | step hstA _ ihA => rw [ihA, hStepFrame g _ _ hstA a hna]
              have h1 := hframe2 hex2g a hno
              have h2 := hStepFrame g _ _ hft a hno
              exact h1.trans h2
            · have heq2 : gs₂.wgs g = gs₁.wgs g := by simp [gs₂, hga]
              have hex2g := hExec₂ g
              rw [heq2] at hex2g
              have hAg : ∀ a, (∀ g' : Fin N, g' ≠ g → ¬ OwnedWrite g' a) → gs₂.hbm a = gs₁.hbm a :=
                fun a hall => hStepFrame gAct _ _ hft a (hall gAct (Ne.symm hga))
              exact hLift g gs₂.hbm gs₁.hbm (gs₁.wgs g) (gs₃.wgs g) (wgHbm₂ g) hAg hex2g
          choose wgHbm₁ hExec₁ hOwn₁ _ using hPerWg
          refine ⟨wgHbm₁, hExec₁, ?_, ?_⟩
          · intro g a ha
            rw [hMerge₂_own g a ha, hOwn₁ g a ha]
          · intro a hall
            rw [hMerge₂_out a hall]
            exact hStepFrame gAct _ _ hft a (hall gAct)

-- ===========================================================================
-- 2. Tier 3: Sequential Host-Dispatch Pipeline & Verified Transformer Layer
-- ===========================================================================

/-- One host-dispatched stage in a multi-kernel GPU inference pipeline (e.g. `SmolLM2-135M`). -/
structure VerifiedLaunchStage where
  name : String
  nw : Nat
  vk : VerifiedKernel
  hInflight : vk.kernel.inflightCheck nw 32 = true
  hDefUse : vk.defUseOk = true

/-- Complete sequential host-dispatch execution of a `List VerifiedLaunchStage` over ONE
shared HBM (`hbm₀ → hbmF`), where each stage executes its verified `vk.emitted` binary from
arbitrary uninitialized hardware registers & LDS (`AbiLaunchAgreeLds`)! -/
inductive InflightPipelineRun [HwFp] :
    List VerifiedLaunchStage → (BitVec 64 → BitVec 32) → (BitVec 64 → BitVec 32) → Prop where
  | nil (hbm : BitVec 64 → BitVec 32) : InflightPipelineRun [] hbm hbm
  | cons {st : VerifiedLaunchStage} {rest : List VerifiedLaunchStage}
      {hbm₀ hbm₁ hbmF : BitVec 64 → BitVec 32}
      (ldsInit : Nat → BitVec 32) (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
      (stLaunch stF : BvWorkgroupState st.nw 32) :
      AbiLaunchAgreeLds st.vk.emitted.userSgprPad st.vk.compiled.abi hbm₀ ldsInit ka
        wgX wgY wgZ stLaunch →
      InflightFtRun st.vk.emitted stLaunch stF →
      stF.hbm = hbm₁ →
      InflightPipelineRun rest hbm₁ hbmF →
      InflightPipelineRun (st :: rest) hbm₀ hbmF

/-- Catalogue membership gives `inflightCheck`. -/
theorem cat_inflight (name : String) (nw : Nat) (vk : VerifiedKernel)
    (hmem : (name, nw, vk) ∈ gfx1100VerifiedCatalog) :
    vk.kernel.inflightCheck nw 32 = true :=
  gfx1100VerifiedCatalog_all_inflightCheck (name, nw, vk) hmem

theorem cat_defUse (name : String) (nw : Nat) (vk : VerifiedKernel)
    (hmem : (name, nw, vk) ∈ gfx1100VerifiedCatalog) :
    vk.defUseOk = true :=
  gfx1100VerifiedCatalog_all_defUseOk (name, nw, vk) hmem

/-- List of the nine stage kernels of a decoder layer (RMSNorm, QKV GEMM, RoPE, causal softmax,
out-projection GEMM, residual RMSNorm, gate/up GEMM, SwiGLU, down GEMM), each a catalogue kernel
passing `inflightCheck` and `defUseOk`. **Only a list:** no buffer assignment, no shapes, no
data flow between stages (see the module docstring). -/
def smollm2TransformerLayerPlan : List VerifiedLaunchStage :=
  let mkStage (nm catNm : String) (nw : Nat) (vk : VerifiedKernel)
      (hm : (catNm, nw, vk) ∈ gfx1100VerifiedCatalog) : VerifiedLaunchStage :=
    ⟨nm, nw, vk, cat_inflight catNm nw vk hm, cat_defUse catNm nw vk hm⟩
  [ mkStage "pre_attn_rmsnorm" "res_rmsnorm_bf16_c10_rdna3" 1 OpLean.Llm.resRmsNormC10Verified (by simp [gfx1100VerifiedCatalog])
  , mkStage "qkv_proj_gemm128" "multi_wave_wmma_gemm128_fast_rdna3" 8 OpLean.High.multiWaveWmmaGemm128FastRdna3Verified (by simp [gfx1100VerifiedCatalog])
  , mkStage "rope_qk" "rope_bf16_rdna3" 1 OpLean.Llm.ropeVerified (by simp [gfx1100VerifiedCatalog])
  , mkStage "causal_softmax" "causal_softmax_bf16_c8_rdna3" 1 OpLean.Llm.causalSoftmaxC8Verified (by simp [gfx1100VerifiedCatalog])
  , mkStage "out_proj_gemm128" "multi_wave_wmma_gemm128_fast_rdna3" 8 OpLean.High.multiWaveWmmaGemm128FastRdna3Verified (by simp [gfx1100VerifiedCatalog])
  , mkStage "post_attn_res_rmsnorm" "res_rmsnorm_bf16_c10_rdna3" 1 OpLean.Llm.resRmsNormC10Verified (by simp [gfx1100VerifiedCatalog])
  , mkStage "gate_up_gemm128" "multi_wave_wmma_gemm128_fast_rdna3" 8 OpLean.High.multiWaveWmmaGemm128FastRdna3Verified (by simp [gfx1100VerifiedCatalog])
  , mkStage "swiglu_act" "swiglu_bf16_rdna3" 1 OpLean.Llm.swigluVerified (by simp [gfx1100VerifiedCatalog])
  , mkStage "down_proj_gemm128" "multi_wave_wmma_gemm128_fast_rdna3" 8 OpLean.High.multiWaveWmmaGemm128FastRdna3Verified (by simp [gfx1100VerifiedCatalog])
  ]

/-- **Per-stage facts for the stage list `smollm2TransformerLayerPlan`.** Despite its name this is
*not* a verified transformer layer: it states, independently for each listed stage kernel, facts
already proved per kernel (no composition, no buffers, no layer-level specification; see the
module docstring and `transformerStageCatalogue_emitted_inflight_facts`). For each stage:
1. Passes `vk.kernel.inflightCheck nw 32 = true` and `vk.defUseOk = true`;
2. Satisfies deadlock-free `InflightFtStep vk.emitted` progress from every non-halted state; and
3. Transfers ANY asynchronous `InflightFtRun vk.emitted` from arbitrary uninitialized hardware
   registers & LDS (`AbiLaunchAgreeLds`) to a canonical `InflightRun vk.compiled` with identical
   final HBM & LDS! -/
theorem verifiedTransformerLayer_emitted_inflight_sound [HwFp] :
    smollm2TransformerLayerPlan.length = 9 ∧
    ∀ st ∈ smollm2TransformerLayerPlan,
      st.vk.kernel.inflightCheck st.nw 32 = true ∧
      st.vk.defUseOk = true ∧
      (∀ s : InflightState st.nw 32,
        (∃ w : Fin st.nw, s.pos w ≠ none ∨ s.pend w ≠ []) →
        ∃ s', InflightFtStep st.vk.emitted s s') ∧
      (∀ (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
         (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
         (stLaunch stF : BvWorkgroupState st.nw 32),
        AbiLaunchAgreeLds st.vk.emitted.userSgprPad st.vk.compiled.abi hbm ldsInit ka
          wgX wgY wgZ stLaunch →
        InflightFtRun st.vk.emitted stLaunch stF →
        ∃ stF₀,
          InflightRun st.vk.compiled
            (abiInitBvWorkgroupStateLds st.nw 32 st.vk.compiled.abi hbm ldsInit ka wgX wgY wgZ) stF₀ ∧
          stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds) := by
  refine ⟨rfl, fun st _ => ?_⟩
  have F := GKernel.inflightCheck_sound st.hInflight
  refine ⟨st.hInflight, st.hDefUse,
    fun s hs => inflightFt_progress st.vk.emitted s hs,
    fun hbm ldsInit ka wgX wgY wgZ stLaunch stF hL hRun =>
      st.vk.emitted_defTransfer_of_defUseOk st.hDefUse F.wf hL hRun⟩

/-- `verifiedTransformerLayer_emitted_inflight_sound` under an accurate name: independent per-stage
facts for a list of nine catalogue kernels; no inter-stage composition. -/
theorem transformerStageCatalogue_emitted_inflight_facts [HwFp] :
    smollm2TransformerLayerPlan.length = 9 ∧
    ∀ st ∈ smollm2TransformerLayerPlan,
      st.vk.kernel.inflightCheck st.nw 32 = true ∧
      st.vk.defUseOk = true ∧
      (∀ s : InflightState st.nw 32,
        (∃ w : Fin st.nw, s.pos w ≠ none ∨ s.pend w ≠ []) →
        ∃ s', InflightFtStep st.vk.emitted s s') ∧
      (∀ (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
         (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
         (stLaunch stF : BvWorkgroupState st.nw 32),
        AbiLaunchAgreeLds st.vk.emitted.userSgprPad st.vk.compiled.abi hbm ldsInit ka
          wgX wgY wgZ stLaunch →
        InflightFtRun st.vk.emitted stLaunch stF →
        ∃ stF₀,
          InflightRun st.vk.compiled
            (abiInitBvWorkgroupStateLds st.nw 32 st.vk.compiled.abi hbm ldsInit ka wgX wgY wgZ) stF₀ ∧
          stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds) :=
  verifiedTransformerLayer_emitted_inflight_sound

end OpLean.Grid
