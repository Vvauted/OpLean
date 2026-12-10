/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Grid.GridCatalog

/-!
# Whole-grid soundness of the lane-window kernels (`OpLean.Grid.GridLane`)

For each one-dimensional lane-window kernel of `gfx1100VerifiedCatalog` (15 Class S multi-wave
kernels and 10 Class W single-wave kernels), launched on a grid of `gx` workgroups sharing one HBM
and one kernel-argument buffer: **every complete concurrent execution** of `vk.emitted` ends with
an HBM that, on every workgroup's output window, equals the final HBM of a complete *isolated*
run of that workgroup from the common initial HBM, and is unchanged outside all windows
(`*_grid_sound`). By `laneGrid_transfer`, every window-local property that the per-workgroup
functional theorem (`*_emitted_inflight_refines_hbm`) guarantees for isolated runs therefore holds
for the concurrent result.

Hypotheses: kernel-argument match, the grid bound `4 · (gx · T) < 2^32`, the per-workgroup
separation hypothesis of the catalogue theorem (Class S), and the host placement hypothesis
`WindowsSeparated`. The pointer-provenance check is discharged by `decide +kernel`.
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite

variable [HwFp]

omit [HwFp] in
theorem lane_bound {gx T wgX : Nat} (hX : wgX < gx) (hB : 4 * (gx * T) < 2 ^ 32) :
    4 * (wgX * T + T) < 2 ^ 32 := by
  have : (wgX + 1) * T ≤ gx * T := Nat.mul_le_mul_right _ hX
  rw [Nat.succ_mul] at this; omega

/-- Transfer of window-local properties from isolated runs to the concurrent result. -/
theorem laneGrid_transfer {NW : Nat} {prog : Cdna3Program} {st₀ : BvWorkgroupState NW 32}
    {tile : BitVec 64 → Prop} {hF : BitVec 64 → BitVec 32}
    (h : ∃ stF : BvWorkgroupState NW 32, InflightFtRun prog st₀ stF ∧ ∀ a, tile a → hF a = stF.hbm a)
    (Q : (BitVec 64 → BitVec 32) → Prop)
    (hQ : ∀ h₁ h₂ : BitVec 64 → BitVec 32, (∀ a, tile a → h₁ a = h₂ a) → Q h₁ → Q h₂)
    (hIso : ∀ stF, InflightFtRun prog st₀ stF → Q stF.hbm) : Q hF := by
  obtain ⟨stF, hR, he⟩ := h
  exact hQ _ _ (fun a ha => (he a ha).symm) (hIso stF hR)

omit [HwFp] in
theorem expSumNorm64Wg2Fp32Rdna3_ptrProv : ptrProvCheck expSumNorm64Wg2Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem expSumNorm64Wg2Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm64Wg2Fp32Rdna3Verified.emitted (gridInit (vkLaunch expSumNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 2 32,
      InflightFtRun expSumNorm64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState expSumNorm64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32 expSumNorm64Wg2Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 2 (ptrs 2) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 2 (ptrs 2) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound expSumNorm64Wg2Fp32Rdna3Verified expSumNorm64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ expSumNorm64Wg2Fp32Rdna3_ptrProv kernarg gx (ptrs 2) 64
    (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem expSumNorm128Wg4Fp32Rdna3_ptrProv : ptrProvCheck expSumNorm128Wg4Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem expSumNorm128Wg4Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm128Wg4Fp32Rdna3Verified.emitted (gridInit (vkLaunch expSumNorm128Wg4Fp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 4 32,
      InflightFtRun expSumNorm128Wg4Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState expSumNorm128Wg4Fp32Rdna3Verified.emitted.userSgprPad 4 32 expSumNorm128Wg4Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 4 (ptrs 2) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 4 (ptrs 2) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound expSumNorm128Wg4Fp32Rdna3Verified expSumNorm128Wg4Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ expSumNorm128Wg4Fp32Rdna3_ptrProv kernarg gx (ptrs 2) 128
    (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem rmsVarNorm64Wg2Fp32Rdna3_ptrProv : ptrProvCheck rmsVarNorm64Wg2Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem rmsVarNorm64Wg2Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches rmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm64Wg2Fp32Rdna3Verified.emitted (gridInit (vkLaunch rmsVarNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 2 32,
      InflightFtRun rmsVarNorm64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState rmsVarNorm64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32 rmsVarNorm64Wg2Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 2 (ptrs 2) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 2 (ptrs 2) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound rmsVarNorm64Wg2Fp32Rdna3Verified rmsVarNorm64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ rmsVarNorm64Wg2Fp32Rdna3_ptrProv kernarg gx (ptrs 2) 64
    (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem rmsVarNorm128Wg4Fp32Rdna3_ptrProv : ptrProvCheck rmsVarNorm128Wg4Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ = true := by
  decide +kernel

theorem rmsVarNorm128Wg4Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm128Wg4Fp32Rdna3Verified.emitted (gridInit (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 4 32,
      InflightFtRun rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState rmsVarNorm128Wg4Fp32Rdna3Verified.emitted.userSgprPad 4 32 rmsVarNorm128Wg4Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 4 (ptrs 3) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 4 (ptrs 3) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound rmsVarNorm128Wg4Fp32Rdna3Verified rmsVarNorm128Wg4Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ rmsVarNorm128Wg4Fp32Rdna3_ptrProv kernarg gx (ptrs 3) 128
    (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem layerNormCore64Wg2Fp32Rdna3_ptrProv : ptrProvCheck layerNormCore64Wg2Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ = true := by
  decide +kernel

theorem layerNormCore64Wg2Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches layerNormCore64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated layerNormCore64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec layerNormCore64Wg2Fp32Rdna3Verified.emitted (gridInit (vkLaunch layerNormCore64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 2 32,
      InflightFtRun layerNormCore64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState layerNormCore64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32 layerNormCore64Wg2Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 2 (ptrs 3) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 2 (ptrs 3) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound layerNormCore64Wg2Fp32Rdna3Verified layerNormCore64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ layerNormCore64Wg2Fp32Rdna3_ptrProv kernarg gx (ptrs 3) 64
    (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem residualRmsVarNorm64Wg2Fp32Rdna3_ptrProv : ptrProvCheck residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16), (10, 24)], [(12, 32)], 20⟩ = true := by
  decide +kernel

theorem residualRmsVarNorm64Wg2Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches residualRmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated residualRmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16), (10, 24)], [(12, 32)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted (gridInit (vkLaunch residualRmsVarNorm64Wg2Fp32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 2 32,
      InflightFtRun residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32 residualRmsVarNorm64Wg2Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 2 (ptrs 4) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 2 (ptrs 4) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound residualRmsVarNorm64Wg2Fp32Rdna3Verified residualRmsVarNorm64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16), (10, 24)], [(12, 32)], 20⟩ residualRmsVarNorm64Wg2Fp32Rdna3_ptrProv kernarg gx (ptrs 4) 64
    (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem l2EnergyNorm256Wg8Fp32Rdna3_ptrProv : ptrProvCheck l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem l2EnergyNorm256Wg8Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches l2EnergyNorm256Wg8Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated l2EnergyNorm256Wg8Fp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted (gridInit (vkLaunch l2EnergyNorm256Wg8Fp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 8 32,
      InflightFtRun l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted.userSgprPad 8 32 l2EnergyNorm256Wg8Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 8 (ptrs 2) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 8 (ptrs 2) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound l2EnergyNorm256Wg8Fp32Rdna3Verified l2EnergyNorm256Wg8Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ l2EnergyNorm256Wg8Fp32Rdna3_ptrProv kernarg gx (ptrs 2) 256
    (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg2WaveAddU32Rdna3_ptrProv : ptrProvCheck wg2WaveAddU32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem wg2WaveAddU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg2WaveAddU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg2WaveAddU32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg2WaveAddU32Rdna3Verified.emitted (gridInit (vkLaunch wg2WaveAddU32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 2 32,
      InflightFtRun wg2WaveAddU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg2WaveAddU32Rdna3Verified.emitted.userSgprPad 2 32 wg2WaveAddU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 2 (ptrs 2) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 2 (ptrs 2) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg2WaveAddU32Rdna3Verified wg2WaveAddU32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ wg2WaveAddU32Rdna3_ptrProv kernarg gx (ptrs 2) 64
    (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg4WaveBiasReluFp32Rdna3_ptrProv : ptrProvCheck wg4WaveBiasReluFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ = true := by
  decide +kernel

theorem wg4WaveBiasReluFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveBiasReluFp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveBiasReluFp32Rdna3Verified.emitted (gridInit (vkLaunch wg4WaveBiasReluFp32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 4 32,
      InflightFtRun wg4WaveBiasReluFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg4WaveBiasReluFp32Rdna3Verified.emitted.userSgprPad 4 32 wg4WaveBiasReluFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 4 (ptrs 3) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 4 (ptrs 3) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg4WaveBiasReluFp32Rdna3Verified wg4WaveBiasReluFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ wg4WaveBiasReluFp32Rdna3_ptrProv kernarg gx (ptrs 3) 128
    (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg8WaveAxpyFp32Rdna3_ptrProv : ptrProvCheck wg8WaveAxpyFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ = true := by
  decide +kernel

theorem wg8WaveAxpyFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveAxpyFp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveAxpyFp32Rdna3Verified.emitted (gridInit (vkLaunch wg8WaveAxpyFp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 8 32,
      InflightFtRun wg8WaveAxpyFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg8WaveAxpyFp32Rdna3Verified.emitted.userSgprPad 8 32 wg8WaveAxpyFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 8 (ptrs 3) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 8 (ptrs 3) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg8WaveAxpyFp32Rdna3Verified wg8WaveAxpyFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ wg8WaveAxpyFp32Rdna3_ptrProv kernarg gx (ptrs 3) 256
    (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg2WaveSumReduceU32Rdna3_ptrProv : ptrProvCheck wg2WaveSumReduceU32Rdna3Verified.emitted ⟨[(4, 0)], [(6, 8)], 14⟩ = true := by
  decide +kernel

theorem wg2WaveSumReduceU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg2WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg2WaveSumReduceU32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0)], [(6, 8)], 14⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg2WaveSumReduceU32Rdna3Verified.emitted (gridInit (vkLaunch wg2WaveSumReduceU32Rdna3Verified 2 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 2 32,
      InflightFtRun wg2WaveSumReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg2WaveSumReduceU32Rdna3Verified.emitted.userSgprPad 2 32 wg2WaveSumReduceU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 2 (ptrs 1) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 2 (ptrs 1) 64 (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg2WaveSumReduceU32Rdna3Verified wg2WaveSumReduceU32Rdna3_gInflightCheck ⟨[(4, 0)], [(6, 8)], 14⟩ wg2WaveSumReduceU32Rdna3_ptrProv kernarg gx (ptrs 1) 64
    (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 2) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg4WaveDotReduceU32Rdna3_ptrProv : ptrProvCheck wg4WaveDotReduceU32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem wg4WaveDotReduceU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg4WaveDotReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveDotReduceU32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveDotReduceU32Rdna3Verified.emitted (gridInit (vkLaunch wg4WaveDotReduceU32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 4 32,
      InflightFtRun wg4WaveDotReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg4WaveDotReduceU32Rdna3Verified.emitted.userSgprPad 4 32 wg4WaveDotReduceU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 4 (ptrs 2) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 4 (ptrs 2) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg4WaveDotReduceU32Rdna3Verified wg4WaveDotReduceU32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ wg4WaveDotReduceU32Rdna3_ptrProv kernarg gx (ptrs 2) 128
    (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg4WaveCondReduceU32Rdna3_ptrProv : ptrProvCheck wg4WaveCondReduceU32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem wg4WaveCondReduceU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg4WaveCondReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveCondReduceU32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveCondReduceU32Rdna3Verified.emitted (gridInit (vkLaunch wg4WaveCondReduceU32Rdna3Verified 4 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 4 32,
      InflightFtRun wg4WaveCondReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg4WaveCondReduceU32Rdna3Verified.emitted.userSgprPad 4 32 wg4WaveCondReduceU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 4 (ptrs 2) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 4 (ptrs 2) 128 (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg4WaveCondReduceU32Rdna3Verified wg4WaveCondReduceU32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ wg4WaveCondReduceU32Rdna3_ptrProv kernarg gx (ptrs 2) 128
    (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 4) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg8WaveSumReduceU32Rdna3_ptrProv : ptrProvCheck wg8WaveSumReduceU32Rdna3Verified.emitted ⟨[(4, 0)], [(6, 8)], 14⟩ = true := by
  decide +kernel

theorem wg8WaveSumReduceU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg8WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveSumReduceU32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0)], [(6, 8)], 14⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveSumReduceU32Rdna3Verified.emitted (gridInit (vkLaunch wg8WaveSumReduceU32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 8 32,
      InflightFtRun wg8WaveSumReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg8WaveSumReduceU32Rdna3Verified.emitted.userSgprPad 8 32 wg8WaveSumReduceU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 8 (ptrs 1) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 8 (ptrs 1) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg8WaveSumReduceU32Rdna3Verified wg8WaveSumReduceU32Rdna3_gInflightCheck ⟨[(4, 0)], [(6, 8)], 14⟩ wg8WaveSumReduceU32Rdna3_ptrProv kernarg gx (ptrs 1) 256
    (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem wg8WaveCondDotOrSumFp32Rdna3_ptrProv : ptrProvCheck wg8WaveCondDotOrSumFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem wg8WaveCondDotOrSumFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg8WaveCondDotOrSumFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveCondDotOrSumFp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveCondDotOrSumFp32Rdna3Verified.emitted (gridInit (vkLaunch wg8WaveCondDotOrSumFp32Rdna3Verified 8 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 8 32,
      InflightFtRun wg8WaveCondDotOrSumFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg8WaveCondDotOrSumFp32Rdna3Verified.emitted.userSgprPad 8 32 wg8WaveCondDotOrSumFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 8 (ptrs 2) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 8 (ptrs 2) 256 (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound wg8WaveCondDotOrSumFp32Rdna3Verified wg8WaveCondDotOrSumFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ wg8WaveCondDotOrSumFp32Rdna3_ptrProv kernarg gx (ptrs 2) 256
    (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun (_ : Nat) (_ : Fin 8) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB) (hSep wgX hX)
        stF hRun).2 a (fun w l he => ha ⟨w, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem dualPathReduceRdna3_ptrProv : ptrProvCheck dualPathReduceRdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem dualPathReduceRdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches dualPathReduceRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec dualPathReduceRdna3Verified.emitted (gridInit (vkLaunch dualPathReduceRdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun dualPathReduceRdna3Verified.emitted
        (abiLaunchBvWorkgroupState dualPathReduceRdna3Verified.emitted.userSgprPad 1 32 dualPathReduceRdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound dualPathReduceRdna3Verified dualPathReduceRdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ dualPathReduceRdna3_ptrProv kernarg gx (ptrs 2) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (dualPathReduceRdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l he => ha ⟨0, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem expSumNorm32Fp32Rdna3_ptrProv : ptrProvCheck expSumNorm32Fp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem expSumNorm32Fp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm32Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm32Fp32Rdna3Verified.emitted (gridInit (vkLaunch expSumNorm32Fp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun expSumNorm32Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState expSumNorm32Fp32Rdna3Verified.emitted.userSgprPad 1 32 expSumNorm32Fp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound expSumNorm32Fp32Rdna3Verified expSumNorm32Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ expSumNorm32Fp32Rdna3_ptrProv kernarg gx (ptrs 2) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l he => ha ⟨0, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem tailVecAddU32Rdna3_ptrProv : ptrProvCheck tailVecAddU32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem tailVecAddU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailVecAddU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailVecAddU32Rdna3Verified.emitted (gridInit (vkLaunch tailVecAddU32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun tailVecAddU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailVecAddU32Rdna3Verified.emitted.userSgprPad 1 32 tailVecAddU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound tailVecAddU32Rdna3Verified tailVecAddU32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ tailVecAddU32Rdna3_ptrProv kernarg gx (ptrs 2) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (tailVecAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l hc he => ha ⟨0, l, hc, he.symm⟩)) hC hExec

omit [HwFp] in
theorem tailFmaAxpyFp32Rdna3_ptrProv : ptrProvCheck tailFmaAxpyFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ = true := by
  decide +kernel

theorem tailFmaAxpyFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailFmaAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailFmaAxpyFp32Rdna3Verified.emitted (gridInit (vkLaunch tailFmaAxpyFp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun tailFmaAxpyFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailFmaAxpyFp32Rdna3Verified.emitted.userSgprPad 1 32 tailFmaAxpyFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 3) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 3) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound tailFmaAxpyFp32Rdna3Verified tailFmaAxpyFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ tailFmaAxpyFp32Rdna3_ptrProv kernarg gx (ptrs 3) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l hc he => ha ⟨0, l, hc, he.symm⟩)) hC hExec

omit [HwFp] in
theorem tailBiasReluFp32Rdna3_ptrProv : ptrProvCheck tailBiasReluFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ = true := by
  decide +kernel

theorem tailBiasReluFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailBiasReluFp32Rdna3Verified.emitted (gridInit (vkLaunch tailBiasReluFp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun tailBiasReluFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailBiasReluFp32Rdna3Verified.emitted.userSgprPad 1 32 tailBiasReluFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 3) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 3) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound tailBiasReluFp32Rdna3Verified tailBiasReluFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ tailBiasReluFp32Rdna3_ptrProv kernarg gx (ptrs 3) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l hc he => ha ⟨0, l, hc, he.symm⟩)) hC hExec

omit [HwFp] in
theorem tailDotReduceU32Rdna3_ptrProv : ptrProvCheck tailDotReduceU32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem tailDotReduceU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailDotReduceU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailDotReduceU32Rdna3Verified.emitted (gridInit (vkLaunch tailDotReduceU32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun tailDotReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailDotReduceU32Rdna3Verified.emitted.userSgprPad 1 32 tailDotReduceU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound tailDotReduceU32Rdna3Verified tailDotReduceU32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ tailDotReduceU32Rdna3_ptrProv kernarg gx (ptrs 2) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (wgX : Nat) (_ : Fin 1) (l : Fin 32) => wgX * 32 + l.val < (u32s 0).toNat) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (tailDotReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l hc he => ha ⟨0, l, hc, he.symm⟩)) hC hExec

omit [HwFp] in
theorem condAddOrMulU32Rdna3_ptrProv : ptrProvCheck condAddOrMulU32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem condAddOrMulU32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches condAddOrMulU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec condAddOrMulU32Rdna3Verified.emitted (gridInit (vkLaunch condAddOrMulU32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun condAddOrMulU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condAddOrMulU32Rdna3Verified.emitted.userSgprPad 1 32 condAddOrMulU32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound condAddOrMulU32Rdna3Verified condAddOrMulU32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ condAddOrMulU32Rdna3_ptrProv kernarg gx (ptrs 2) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (condAddOrMulU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l he => ha ⟨0, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem condFaddOrFsubFp32Rdna3_ptrProv : ptrProvCheck condFaddOrFsubFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem condFaddOrFsubFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches condFaddOrFsubFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec condFaddOrFsubFp32Rdna3Verified.emitted (gridInit (vkLaunch condFaddOrFsubFp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun condFaddOrFsubFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condFaddOrFsubFp32Rdna3Verified.emitted.userSgprPad 1 32 condFaddOrFsubFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound condFaddOrFsubFp32Rdna3Verified condFaddOrFsubFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ condFaddOrFsubFp32Rdna3_ptrProv kernarg gx (ptrs 2) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l he => ha ⟨0, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem condFmaOrFmulFp32Rdna3_ptrProv : ptrProvCheck condFmaOrFmulFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ = true := by
  decide +kernel

theorem condFmaOrFmulFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches condFmaOrFmulFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec condFmaOrFmulFp32Rdna3Verified.emitted (gridInit (vkLaunch condFmaOrFmulFp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun condFmaOrFmulFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condFmaOrFmulFp32Rdna3Verified.emitted.userSgprPad 1 32 condFmaOrFmulFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 3) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 3) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound condFmaOrFmulFp32Rdna3Verified condFmaOrFmulFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ condFmaOrFmulFp32Rdna3_ptrProv kernarg gx (ptrs 3) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l he => ha ⟨0, l, trivial, he.symm⟩)) hC hExec

omit [HwFp] in
theorem condReluOrPassFp32Rdna3_ptrProv : ptrProvCheck condReluOrPassFp32Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ = true := by
  decide +kernel

theorem condReluOrPassFp32Rdna3_grid_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches condReluOrPassFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec condReluOrPassFp32Rdna3Verified.emitted (gridInit (vkLaunch condReluOrPassFp32Rdna3Verified 1 kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun condReluOrPassFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condReluOrPassFp32Rdna3Verified.emitted.userSgprPad 1 32 condReluOrPassFp32Rdna3Verified.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)) stF ∧
      ∀ a, @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ @laneTile 1 (ptrs 2) 32 (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) wgX a) → gsF.hbm a = hbm₀ a) :=
  laneGrid_sound condReluOrPassFp32Rdna3Verified condReluOrPassFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ condReluOrPassFp32Rdna3_ptrProv kernarg gx (ptrs 2) 32
    (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun (_ : Nat) (_ : Fin 1) (_ : Fin 32) => True) hbm₀ hsep hB
    (fun wgX hX h _ stF hRun a ha =>
      (condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h wgX 0 0 (lane_bound hX hB)
        stF hRun).2 a (fun l he => ha ⟨0, l, trivial, he.symm⟩)) hC hExec

end OpLean.Grid
