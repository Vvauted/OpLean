/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabExamples
public import OpLean.Tile.Fits

/-!
# Tile elaboration: completeness of the allocation (`OpLean.Tile.ElabComplete`)

The first piece of D4. **`mkCtx_complete`**: for a well-typed program whose fragments are WMMA
accumulator tiles and whose shared buffers are cooperative `bf16` staging buffers, the static
register / LDS allocation (`mkCtx`) succeeds as soon as the **IR register budget** `IRBudget`
holds: fragment VGPRs (`FBuf.vgprs`) plus the staging and WMMA-operand VGPRs `8·(1 + opRA + opCB)`
fit into the `224` VGPRs of the fixed accumulator map. The resource condition `Fits hw p`
(`OpLean.Tile.Fits`, design v2.1 A1) contains this term (`Fits.accMap`, `Fits.operands`):
`Fits.irBudget`, and `mkCtx_complete_of_fits` needs no budget hypothesis beyond `WellTyped` and
`Fits hw` (the `u32` slot bound of the size parameters is `Fits.lins`). Statement-level
completeness of `elabS` is by construction: each elaborated construct is accepted exactly under the
syntactic conditions checked in `ECtx.elabLoad` / `elabStore` / `elabGemm` / the loop case.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High

/-- Accumulator geometry read off a WMMA layout (total). -/
def accGeoOf (F : FBuf) : AccGeo :=
  match F.layout with
  | .wmma _ wr wc => ⟨wr, wc, F.rows / (16 * wr), F.cols / (16 * wc)⟩
  | _ => default

/-- WMMA operand registers of the program's GEMMs (maximal sub-tile rows / columns per wave). -/
def opRA (p : Prog) : Nat := ((p.frags.map accGeoOf).map (·.ra)).foldr max 0
def opCB (p : Prog) : Nat := ((p.frags.map accGeoOf).map (·.cb)).foldr max 0

/-- IR register budget: fragment VGPRs + staging / operand VGPRs `≤ 224`, operand ids `< 40`. -/
def IRBudget (p : Prog) : Prop :=
  (p.frags.map FBuf.vgprs).sum + 8 * (1 + opRA p + opCB p) ≤ regMapVgprWatermark - regMapAccBase ∧
    opRA p + opCB p ≤ regMapOperandSlots

instance (p : Prog) : Decidable (IRBudget p) := by unfold IRBudget; infer_instance

/-- Fragments are `f32` WMMA accumulator tiles with a power-of-two wave-grid width. -/
def AccFrags (p : Prog) : Prop :=
  ∀ F ∈ p.frags, ∃ wr wc, F.layout = .wmma .c wr wc ∧ F.dt = .f32 ∧ 2 ^ Nat.log2 wc = wc ∧
    0 < F.rows ∧ 0 < F.cols

/-- Shared buffers are cooperative `bf16` staging buffers (`16·NW` rows, 16-column stages). -/
def StagingShared (p : Prog) : Prop :=
  ∀ S ∈ p.shared, S.dt = .bf16 ∧ S.rows = 16 * p.waves ∧ S.cols % 16 = 0 ∧ 0 < S.cols

theorem optMap_of_forall {α β : Type} {f : α → Option β} {g : α → β} :
    ∀ (xs : List α), (∀ x ∈ xs, f x = some (g x)) → optMap f xs = some (xs.map g)
  | [], _ => rfl
  | x :: xs, h => by
      simp only [optMap, h x List.mem_cons_self, Option.bind_some,
        optMap_of_forall xs (fun y hy => h y (List.mem_cons_of_mem _ hy)), Option.map_some, List.map_cons]

theorem sum_vgprs : ∀ (l : List FBuf), (∀ F ∈ l, ∃ wr wc, F.layout = .wmma .c wr wc) →
    (l.map FBuf.vgprs).sum = 8 * ((l.map accGeoOf).map AccGeo.n).sum
  | [], _ => rfl
  | F :: l, h => by
      obtain ⟨wr, wc, hl⟩ := h F List.mem_cons_self
      simp only [List.map_cons, List.sum_cons, sum_vgprs l (fun F' hF' => h F' (List.mem_cons_of_mem _ hF'))]
      simp only [FBuf.vgprs, accGeoOf, hl, AccGeo.n]
      ring

/-- **Completeness of the register / LDS allocation.** -/
theorem mkCtx_complete (p : Prog) (hW : WellTyped p) (hN : 2 ≤ p.waves) (hF : AccFrags p)
    (hS : StagingShared p) (hlins : (collectLins p).length ≤ 16) (hB : IRBudget p) :
    ∃ c, mkCtx p = some c ∧ c.geos = p.frags.map accGeoOf ∧ c.a0 + c.nAcc ≤ 28 := by
  have hWF : ∀ f ∈ p.frags, f.WF p.waves := hW.1.2.1
  have hg : optMap (accGeo? p.waves) p.frags = some (p.frags.map accGeoOf) := by
    refine optMap_of_forall _ fun F hFm => ?_
    obtain ⟨wr, wc, hl, hdt, hpow, hr, hc⟩ := hF F hFm
    have hwf := hWF F hFm
    simp only [FBuf.WF, hl] at hwf
    obtain ⟨hgrid, hrm, hcm⟩ := hwf
    have hwr : 0 < wr := by
      rcases Nat.eq_zero_or_pos wr with h0 | h0
      · rw [h0, Nat.zero_mul] at hgrid; omega
      · exact h0
    simp only [accGeo?, hl, accGeoOf]
    rw [if_pos ⟨hdt, hgrid, hwr, hpow, hrm, hcm, hr, hc⟩]
  have hs : optMap (shStages? p.waves) p.shared = some (p.shared.map (·.cols / 16)) := by
    refine optMap_of_forall _ fun S hSm => ?_
    simp only [shStages?]
    rw [if_pos (hS S hSm)]
  have hsum := sum_vgprs p.frags (fun F hFm => by
    obtain ⟨wr, wc, hl, -⟩ := hF F hFm; exact ⟨wr, wc, hl⟩)
  let c : ECtx := { lins := collectLins p, geos := p.frags.map accGeoOf, stg := p.shared.map (·.cols / 16),
                    RA := opRA p, CB := opCB p }
  have hc : c.a0 + c.nAcc ≤ 28 := by
    have h1 := hB.1
    simp only [ECtx.a0, ECtx.nAcc, c]
    omega
  refine ⟨c, ?_, rfl, hc⟩
  unfold mkCtx
  rw [hg, hs]
  exact if_pos ⟨hN, hc, hB.2, hlins⟩

theorem opRA_eq (p : Prog) : opRA p = p.opRows := by
  unfold opRA Prog.opRows
  rw [List.map_map]
  congr 2
  funext F
  obtain ⟨R, C, dt, l⟩ := F
  cases l <;> rfl

theorem opCB_eq (p : Prog) : opCB p = p.opCols := by
  unfold opCB Prog.opCols
  rw [List.map_map]
  congr 2
  funext F
  obtain ⟨R, C, dt, l⟩ := F
  cases l <;> rfl

/-- **The resource condition implies the IR register budget** (the accumulator-map and operand-slot
capacities of `Fits`). -/
theorem Fits.irBudget {hw : OpLean.AMDGPU.HwTarget} {p : Prog} (h : Fits hw p) : IRBudget p := by
  have h1 := h.accMap
  have h2 := h.operands
  refine ⟨?_, ?_⟩ <;> rw [opRA_eq, opCB_eq] <;> omega

/-- **Completeness of the allocation from the typing and the resource condition.** -/
theorem mkCtx_complete_of_fits {hw : OpLean.AMDGPU.HwTarget} (p : Prog) (hW : WellTyped p)
    (hFit : Fits hw p) (hF : AccFrags p) (hS : StagingShared p) :
    ∃ c, mkCtx p = some c ∧ c.geos = p.frags.map accGeoOf ∧ c.a0 + c.nAcc ≤ 28 :=
  mkCtx_complete p hW hW.1.two_le_waves hF hS hFit.lins hFit.irBudget

/-- The GEMM satisfies the IR budget (`64` fragment VGPRs + `56` staging / operand VGPRs) but its
operand registers exceed the `32` reserved VGPRs of `Fits.vgprs` (hence the separate operand term). -/
theorem gemm128_irBudget : IRBudget (gemm128 .relu) ∧ 8 * (1 + opRA (gemm128 .relu) + opCB (gemm128 .relu)) = 56 := by
  decide +kernel

/-- The GEMM fits `gfx1100` (for every epilogue with at most 13 kernel scalars). -/
theorem gemm128_fits (epi : EpilogueAst) (h : epiNScalars epi ≤ 13) : Fits OpLean.AMDGPU.gfx1100 (gemm128 epi) := by
  have hl : (collectLins (gemm128 epi)).length = 3 := by rw [gemm128_collectLins]; rfl
  have hid : Fits OpLean.AMDGPU.gfx1100 (gemm128 .id) := by decide +kernel
  refine ⟨hid.vgprs, hid.accMap, hid.operands, hid.lds, hid.ptrs, ?_, ?_⟩
  · rw [hl]
    simp [gemm128, Stmt.seqs, Stmt.rScalars, gemm128LoopBody]
    omega
  · simp [gemm128, Stmt.seqs, Stmt.binds, gemm128LoopBody]

theorem gemm128_mkCtx_complete :
    ∃ c, mkCtx (gemm128 .relu) = some c ∧ c.geos = (gemm128 .relu).frags.map accGeoOf ∧ c.a0 + c.nAcc ≤ 28 :=
  mkCtx_complete _ ((Prog.typeCheck_iff _).1 gemm128_relu_typeCheck) (by decide)
    (by intro F hF; simp [gemm128] at hF; subst hF; exact ⟨2, 4, rfl, rfl, by decide, by decide, by decide⟩)
    (by intro S hS; simp [gemm128] at hS; rcases hS with rfl | rfl <;> decide)
    (by decide +kernel) gemm128_irBudget.1

end OpLean.TileLang
