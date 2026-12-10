/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.ScheduleInst

/-!
# Masked schedules: non-divisible shapes (`OpLean.Tensor.ScheduleMasked`)

A `TiledSchedule` whose tiled index space `gy·TM × gx·TN` **covers** (rather than equals) the
output shape `rows × cols`: tile elements outside the shape are masked (neither computed nor
written). `MaskedChecks` replaces the shape equalities by `rows ≤ gy·TM`, `cols ≤ gx·TN`;
`MaskedTileContract` restricts the per-workgroup postcondition and frame to in-shape elements.
`maskedSchedule_sound` is the corresponding schedule-correctness theorem. Instances: the three
`tail_*` kernels on vectors of any length `n` (`1 × 32` tiles, `gx ≥ ⌈n / 32⌉` workgroups).
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid

namespace TiledSchedule

variable {N : Nat} (s : TiledSchedule N)

/-- Local element `(r, c)` of workgroup `g`'s tile lies inside the output shape. -/
def InShape (g : Fin N) (r c : Nat) : Prop :=
  s.TM * (s.tile g).2 + r < s.out.rows ∧ s.TN * (s.tile g).1 + c < s.out.cols

/-- Checks of a masked schedule: the tiles cover the output shape. -/
structure MaskedChecks : Prop where
  rows : s.out.rows ≤ s.gy * s.TM
  cols : s.out.cols ≤ s.gx * s.TN
  ld : s.out.cols ≤ s.out.ld
  noWrap : 4 * (s.out.rows * s.out.ld) < 2 ^ 64
  inGrid : ∀ g, (s.tile g).1 < s.gx ∧ (s.tile g).2 < s.gy
  inj : ∀ g₁ g₂, s.tile g₁ = s.tile g₂ → g₁ = g₂
  surj : ∀ bx by_, bx < s.gx → by_ < s.gy → ∃ g, s.tile g = (bx, by_)

end TiledSchedule

variable [HwFp]

/-- Tile contract with masking. -/
structure MaskedTileContract {N : Nat} (vk : VerifiedKernel) (NW : Nat) (kernarg : Nat → BitVec 32)
    (sp : PtrProvSpec) (s : TiledSchedule N) (hbm₀ : HBM) (val : MatF32) : Prop where
  func : ∀ g stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg s.wg g hbm₀) stF →
    ∀ r c, r < s.TM → c < s.TN → s.InShape g r c →
      stF.hbm (s.tileAddr g r c) = val (s.TM * (s.tile g).2 + r) (s.TN * (s.tile g).1 + c)
  frame : ∀ g (h : HBM), (∀ a, ¬ OutRegion sp kernarg 0 a → h a = hbm₀ a) →
    ∀ stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg s.wg g h) stF →
      ∀ a, (∀ r c, r < s.TM → c < s.TN → s.InShape g r c → s.tileAddr g r c ≠ a) → stF.hbm a = h a

/-- **Schedule correctness with masking** (non-divisible shapes). -/
theorem maskedSchedule_sound {N NW : Nat} (s : TiledSchedule N) (hS : s.MaskedChecks)
    (vk : VerifiedKernel) (hI : vk.kernel.inflightCheck NW 32 = true)
    (sp : PtrProvSpec) (hchk : ptrProvCheck vk.emitted sp = true)
    (kernarg : Nat → BitVec 32) (hsep : WindowsSeparated sp kernarg 0)
    (hbm₀ : HBM) (val : MatF32) (hT : MaskedTileContract vk NW kernarg sp s hbm₀ val)
    {gsF : InflightGridState N NW 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec vk.emitted (gridInit (vkLaunch vk NW kernarg s.wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm s.out val ∧ (∀ a, ¬ footF32 s.out a → gsF.hbm a = hbm₀ a) := by
  let tile : Fin N → BitVec 64 → Prop := fun g a =>
    ∃ r c, r < s.TM ∧ c < s.TN ∧ s.InShape g r c ∧ s.tileAddr g r c = a
  let Post : Fin N → HBM → Prop := fun g h => ∀ r c, r < s.TM → c < s.TN → s.InShape g r c →
    h (s.tileAddr g r c) = val (s.TM * (s.tile g).2 + r) (s.TN * (s.tile g).1 + c)
  obtain ⟨hP, hO⟩ := vkGrid_sound vk hI sp hchk kernarg s.wg hbm₀ hsep tile Post
    (fun g h h' hag hp r c hr hc hin => (hag _ ⟨r, c, hr, hc, hin, rfl⟩).symm.trans (hp r c hr hc hin))
    (fun g₁ g₂ a hne ⟨r₁, c₁, hr₁, hc₁, ⟨b₁, b₁'⟩, h₁⟩ ⟨r₂, c₂, hr₂, hc₂, ⟨b₂, b₂'⟩, h₂⟩ => by
      obtain ⟨ei, ej⟩ := addrF32_inj hS.ld hS.noWrap b₁ b₁' b₂ b₂' (h₁.trans h₂.symm)
      obtain ⟨ex, ey, -, -⟩ := tile2_disjoint (TM := s.TM) (TN := s.TN)
        (i := s.TM * (s.tile g₁).2 + r₁) (j := s.TN * (s.tile g₁).1 + c₁)
        ⟨hr₁, hc₁, rfl, rfl⟩ ⟨hr₂, hc₂, ei, ej⟩
      exact hne (hS.inj g₁ g₂ (Prod.ext ex ey)))
    (fun g stF hRun => hT.func g stF hRun)
    (fun g h hadm stF hRun a ha =>
      hT.frame g h hadm stF hRun a (fun r c hr hc hin he => ha ⟨r, c, hr, hc, hin, he⟩))
    hC hExec
  constructor
  · intro i j hi hj
    obtain ⟨bx, by_, r, c, hbx, hby, hr, hc, rfl, rfl⟩ :=
      tile2_cover (TM := s.TM) (TN := s.TN) (gx := s.gx) (gy := s.gy) (i := i) (j := j)
        (Nat.lt_of_lt_of_le hi hS.rows) (Nat.lt_of_lt_of_le hj hS.cols)
    obtain ⟨g, hg⟩ := hS.surj bx by_ hbx hby
    have := hP g r c hr hc (by simp only [TiledSchedule.InShape, hg]; exact ⟨hi, hj⟩)
    simp only [TiledSchedule.tileAddr, hg] at this
    exact this
  · intro a ha
    apply hO a
    rintro g ⟨r, c, hr, hc, ⟨b₁, b₂⟩, rfl⟩
    exact ha ⟨_, _, b₁, b₂, rfl⟩

-- ===========================================================================
-- Tail schedules: `1 × 32` tiles over a vector of any length `n`
-- ===========================================================================

/-- The masked schedule realised by the `tail_*` kernels on a length-`n` vector. -/
def tailSchedule (p : BitVec 64) (gx n : Nat) : TiledSchedule gx :=
  ⟨gx, 1, 1, 32, wg1D, fun g => (g.val, 0), vecView p n⟩

omit [HwFp] in
theorem tailSchedule_checks (p : BitVec 64) (gx n : Nat) (hn : n ≤ gx * 32)
    (hB : 4 * (gx * 32) < 2 ^ 32) : (tailSchedule p gx n).MaskedChecks where
  rows := by simp [tailSchedule, vecView]
  cols := by simpa [tailSchedule, vecView] using hn
  ld := le_rfl
  noWrap := by simp only [tailSchedule, vecView]; omega
  inGrid := fun g => ⟨by simp [tailSchedule], by simp [tailSchedule]⟩
  inj := fun g₁ g₂ h => by simp only [tailSchedule, Prod.mk.injEq] at h; exact Fin.ext h.1
  surj := fun bx by_ hbx hby => ⟨⟨bx, by simpa [tailSchedule] using hbx⟩, by
    simp only [tailSchedule] at hby ⊢; simp; omega⟩

omit [HwFp] in
theorem tailSchedule_addr (p : BitVec 64) (gx n : Nat) (g : Fin gx) (c : Nat) :
    (tailSchedule p gx n).tileAddr g 0 c = hElemAddr64 p g.val 32 0 c := by
  simp only [TiledSchedule.tileAddr, tailSchedule, vecView, MatView.addrF32, hElemAddr64]
  congr 3
  omega

omit [HwFp] in
theorem tailSchedule_inShape (p : BitVec 64) (gx n : Nat) (g : Fin gx) (r c : Nat) (hr : r < 1) :
    (tailSchedule p gx n).InShape g r c ↔ g.val * 32 + c < n := by
  simp only [TiledSchedule.InShape, tailSchedule, vecView]
  omega

/-- Masked tile contract of a single-wave tail kernel from its per-workgroup theorem. -/
theorem tail_tileContract (vk : VerifiedKernel) (kernarg : Nat → BitVec 32) (sp : PtrProvSpec)
    (p : BitVec 64) (gx n : Nat) (hbm₀ : HBM) (val : MatF32)
    (hVal : ∀ g : Fin gx, ∀ stF, InflightFtRun vk.emitted (vkLaunch vk 1 kernarg wg1D g hbm₀) stF →
      ∀ l : Fin 32, g.val * 32 + l.val < n →
        stF.hbm (hElemAddr64 p g.val 32 0 l.val) = val 0 (32 * g.val + l.val))
    (hFrame : ∀ g : Fin gx, ∀ h : HBM, (∀ a, ¬ OutRegion sp kernarg 0 a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun vk.emitted (vkLaunch vk 1 kernarg wg1D g h) stF →
      ∀ a, (∀ l : Fin 32, g.val * 32 + l.val < n → a ≠ hElemAddr64 p g.val 32 0 l.val) →
        stF.hbm a = h a) :
    MaskedTileContract vk 1 kernarg sp (tailSchedule p gx n) hbm₀ val := by
  refine ⟨fun g stF hRun r c hr hc hin => ?_, fun g h hadm stF hRun a ha => ?_⟩
  · have hr0 : r = 0 := by simp [tailSchedule] at hr; omega
    subst hr0
    have hc' : c < 32 := by simpa [tailSchedule] using hc
    rw [tailSchedule_addr]
    have := hVal g stF hRun ⟨c, hc'⟩ ((tailSchedule_inShape p gx n g 0 c (by decide)).1 hin)
    simpa [tailSchedule] using this
  · refine hFrame g h hadm stF hRun a (fun l hl he => ha 0 l.val (by simp [tailSchedule])
      (by simpa [tailSchedule] using l.isLt)
      ((tailSchedule_inShape p gx n g 0 l.val (by decide)).2 hl) ?_)
    rw [tailSchedule_addr]; exact he.symm

/-- **Masked schedule correctness for `tailVecAddU32Rdna3`** (element-wise `u32` addition) on a vector of any length
`n = u32s 0 ≤ 32 gx`. -/
theorem tailVecAddU32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailVecAddU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hn : (u32s 0).toNat ≤ gx * 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailVecAddU32Rdna3Verified.emitted
      (gridInit (vkLaunch tailVecAddU32Rdna3Verified 1 kernarg (tailSchedule (ptrs 2) gx (u32s 0).toNat).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (tailSchedule (ptrs 2) gx (u32s 0).toNat).out (fun _ j => vecRead hbm₀ (ptrs 0) j + vecRead hbm₀ (ptrs 1) j) ∧
      (∀ a, ¬ footF32 (tailSchedule (ptrs 2) gx (u32s 0).toNat).out a → gsF.hbm a = hbm₀ a) :=
  maskedSchedule_sound _ (tailSchedule_checks _ gx _ hn hB) tailVecAddU32Rdna3Verified tailVecAddU32Rdna3_gInflightCheck
    ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ tailVecAddU32Rdna3_ptrProv kernarg hsep hbm₀ _
    (tail_tileContract _ kernarg ⟨[(4, 0), (6, 8)], [(8, 16)], 18⟩ (ptrs 2) gx _ hbm₀ _
      (fun g stF hRun l hl => by
        rw [(tailVecAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀ g.val 0 0
          (lane_bound g.isLt hB) stF hRun).1 l hl]
        have hq : (32 * g.val + l.val) / 32 = g.val := by omega
        have hr : (32 * g.val + l.val) % 32 = l.val := by omega
        simp only [vecRead, hq, hr])
      (fun g h _ stF hRun a ha => (tailVecAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h g.val 0 0
          (lane_bound g.isLt hB) stF hRun).2 a ha))
    hC hExec

/-- **Masked schedule correctness for `tailFmaAxpyFp32Rdna3`** (element-wise `fma`) on a vector of any length
`n = u32s 0 ≤ 32 gx`. -/
theorem tailFmaAxpyFp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailFmaAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hn : (u32s 0).toNat ≤ gx * 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailFmaAxpyFp32Rdna3Verified.emitted
      (gridInit (vkLaunch tailFmaAxpyFp32Rdna3Verified 1 kernarg (tailSchedule (ptrs 3) gx (u32s 0).toNat).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (tailSchedule (ptrs 3) gx (u32s 0).toNat).out (fun _ j => f32Fma (vecRead hbm₀ (ptrs 0) j) (vecRead hbm₀ (ptrs 1) j) (vecRead hbm₀ (ptrs 2) j)) ∧
      (∀ a, ¬ footF32 (tailSchedule (ptrs 3) gx (u32s 0).toNat).out a → gsF.hbm a = hbm₀ a) :=
  maskedSchedule_sound _ (tailSchedule_checks _ gx _ hn hB) tailFmaAxpyFp32Rdna3Verified tailFmaAxpyFp32Rdna3_gInflightCheck
    ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ tailFmaAxpyFp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (tail_tileContract _ kernarg ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ (ptrs 3) gx _ hbm₀ _
      (fun g stF hRun l hl => by
        rw [(tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀ g.val 0 0
          (lane_bound g.isLt hB) stF hRun).1 l hl]
        have hq : (32 * g.val + l.val) / 32 = g.val := by omega
        have hr : (32 * g.val + l.val) % 32 = l.val := by omega
        simp only [vecRead, hq, hr])
      (fun g h _ stF hRun a ha => (tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h g.val 0 0
          (lane_bound g.isLt hB) stF hRun).2 a ha))
    hC hExec

/-- **Masked schedule correctness for `tailBiasReluFp32Rdna3`** (element-wise bias + clamp) on a vector of any length
`n = u32s 0 ≤ 32 gx`. -/
theorem tailBiasReluFp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches tailBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hn : (u32s 0).toNat ≤ gx * 32) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec tailBiasReluFp32Rdna3Verified.emitted
      (gridInit (vkLaunch tailBiasReluFp32Rdna3Verified 1 kernarg (tailSchedule (ptrs 3) gx (u32s 0).toNat).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (tailSchedule (ptrs 3) gx (u32s 0).toNat).out (fun _ j => f32Max (f32Add (vecRead hbm₀ (ptrs 0) j) (vecRead hbm₀ (ptrs 1) j)) (vecRead hbm₀ (ptrs 2) j)) ∧
      (∀ a, ¬ footF32 (tailSchedule (ptrs 3) gx (u32s 0).toNat).out a → gsF.hbm a = hbm₀ a) :=
  maskedSchedule_sound _ (tailSchedule_checks _ gx _ hn hB) tailBiasReluFp32Rdna3Verified tailBiasReluFp32Rdna3_gInflightCheck
    ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ tailBiasReluFp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (tail_tileContract _ kernarg ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ (ptrs 3) gx _ hbm₀ _
      (fun g stF hRun l hl => by
        rw [(tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀ g.val 0 0
          (lane_bound g.isLt hB) stF hRun).1 l hl]
        have hq : (32 * g.val + l.val) / 32 = g.val := by omega
        have hr : (32 * g.val + l.val) % 32 = l.val := by omega
        simp only [vecRead, hq, hr])
      (fun g h _ stF hRun a ha => (tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h g.val 0 0
          (lane_bound g.isLt hB) stF hRun).2 a ha))
    hC hExec

end OpLean.Tensor
