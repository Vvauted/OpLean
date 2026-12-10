/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.LaneTensor

/-!
# Schedules and schedule correctness (`OpLean.Tensor.Schedule`)

Algorithm / schedule separation (design amendment A6): a tensor operator says *what* is computed
(`OpLean.Tensor.Spec`); a **schedule** says *how* one launch computes it — a tiling of the
operator's 2-D output index space into `TM × TN` tiles on a `gx × gy` grid, the workgroup ids of
the launch, the placement of the output tensor, and the tile kernel (an emitted binary) that does
each tile's work.

* `TiledSchedule` — grid, tile sizes, launch ids `wg`, tile coordinates `tile`, output view.
* `TiledSchedule.Checks` — the schedule's checks: the output view is exactly the tiled index space
  (`rows = gy·TM`, `cols = gx·TN`, `cols ≤ ld`, no 64-bit wrap) and `tile` is a bijection from the
  launched workgroups onto the grid. (All conditions are on natural numbers.)
* `TileContract` — what the tile kernel must guarantee per workgroup, stated against per-workgroup
  postconditions exactly as the catalogue theorems are stated today: from the initial HBM, the
  workgroup writes `val` on its tile (`func`), and from any HBM that agrees with the initial one
  outside the kernel's output windows it writes nothing outside its tile (`frame`).
* `tiledSchedule_sound` — **schedule correctness**: if the schedule passes its checks, the tile
  kernel passes the in-flight and pointer-provenance gates and satisfies the tile contract, and the
  host placement separates input and output windows, then **every complete concurrent execution**
  of the launch holds `val` on the whole output tensor and changes nothing outside it. (Tiling
  coverage/disjointness + the grid theorem `vkGrid_sound`.)

Instances realised by the current kernels: `gemmSchedule` (`128 × 128` tiles, `wg2D`), for which
the tile contract of every hoisted GEMM is derived from its per-workgroup theorem
(`hoistedGemm_tileContract`), and `laneSchedule` (`1 × T` tiles, `wg1D`), with tile contracts from
the lane kernels' per-workgroup theorems; `*_schedule_sound` re-derive the one-launch tensor
theorems through the schedule path.
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid

/-- A tiled schedule of one operator launch over `N` workgroups. Tile `(bx, by)` owns output
elements `(TM·by + r, TN·bx + c)`, `r < TM`, `c < TN`. -/
structure TiledSchedule (N : Nat) where
  gx : Nat
  gy : Nat
  TM : Nat
  TN : Nat
  /-- Workgroup ids of the launch. -/
  wg : Fin N → Nat × Nat × Nat
  /-- Tile coordinates `(bx, by)` of each workgroup. -/
  tile : Fin N → Nat × Nat
  /-- Placement of the output tensor (`f32`). -/
  out : MatView

namespace TiledSchedule

variable {N : Nat} (s : TiledSchedule N)

/-- Output address of local element `(r, c)` of workgroup `g`'s tile. -/
def tileAddr (g : Fin N) (r c : Nat) : BitVec 64 :=
  s.out.addrF32 (s.TM * (s.tile g).2 + r) (s.TN * (s.tile g).1 + c)

/-- The schedule's checks. -/
structure Checks : Prop where
  rows : s.out.rows = s.gy * s.TM
  cols : s.out.cols = s.gx * s.TN
  ld : s.out.cols ≤ s.out.ld
  noWrap : 4 * (s.out.rows * s.out.ld) < 2 ^ 64
  inGrid : ∀ g, (s.tile g).1 < s.gx ∧ (s.tile g).2 < s.gy
  inj : ∀ g₁ g₂, s.tile g₁ = s.tile g₂ → g₁ = g₂
  surj : ∀ bx by_, bx < s.gx → by_ < s.gy → ∃ g, s.tile g = (bx, by_)

end TiledSchedule

variable [HwFp]

/-- **Tile contract** of the kernel `vk` (with `NW` waves, kernel arguments `kernarg`,
pointer-provenance spec `sp`) for schedule `s`, initial HBM `hbm₀` and output value `val`. -/
structure TileContract {N : Nat} (vk : VerifiedKernel) (NW : Nat) (kernarg : Nat → BitVec 32)
    (sp : PtrProvSpec) (s : TiledSchedule N) (hbm₀ : HBM) (val : MatF32) : Prop where
  func : ∀ g stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg s.wg g hbm₀) stF →
    ∀ r c, r < s.TM → c < s.TN →
      stF.hbm (s.tileAddr g r c) = val (s.TM * (s.tile g).2 + r) (s.TN * (s.tile g).1 + c)
  frame : ∀ g (h : HBM), (∀ a, ¬ OutRegion sp kernarg 0 a → h a = hbm₀ a) →
    ∀ stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg s.wg g h) stF →
      ∀ a, (∀ r c, r < s.TM → c < s.TN → s.tileAddr g r c ≠ a) → stF.hbm a = h a

/-- **Schedule correctness.** A schedule passing its checks, run with a tile kernel that passes the
gates and satisfies the tile contract, computes `val` on the whole output tensor, under every
complete concurrent execution of the grid, and changes nothing outside the output tensor. -/
theorem tiledSchedule_sound {N NW : Nat} (s : TiledSchedule N) (hS : s.Checks)
    (vk : VerifiedKernel) (hI : vk.kernel.inflightCheck NW 32 = true)
    (sp : PtrProvSpec) (hchk : ptrProvCheck vk.emitted sp = true)
    (kernarg : Nat → BitVec 32) (hsep : WindowsSeparated sp kernarg 0)
    (hbm₀ : HBM) (val : MatF32) (hT : TileContract vk NW kernarg sp s hbm₀ val)
    {gsF : InflightGridState N NW 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec vk.emitted (gridInit (vkLaunch vk NW kernarg s.wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm s.out val ∧ (∀ a, ¬ footF32 s.out a → gsF.hbm a = hbm₀ a) := by
  -- global index bounds of tile elements
  have hidx : ∀ g r c, r < s.TM → c < s.TN →
      s.TM * (s.tile g).2 + r < s.out.rows ∧ s.TN * (s.tile g).1 + c < s.out.cols := by
    intro g r c hr hc
    obtain ⟨h1, h2⟩ := hS.inGrid g
    rw [hS.rows, hS.cols]
    constructor
    · have := tile1_bound (T := s.TM) h2 hr; rw [Nat.mul_comm s.TM]; exact this
    · have := tile1_bound (T := s.TN) h1 hc; rw [Nat.mul_comm s.TN]; exact this
  let tile : Fin N → BitVec 64 → Prop := fun g a => ∃ r c, r < s.TM ∧ c < s.TN ∧ s.tileAddr g r c = a
  let Post : Fin N → HBM → Prop := fun g h => ∀ r c, r < s.TM → c < s.TN →
    h (s.tileAddr g r c) = val (s.TM * (s.tile g).2 + r) (s.TN * (s.tile g).1 + c)
  obtain ⟨hP, hO⟩ := vkGrid_sound vk hI sp hchk kernarg s.wg hbm₀ hsep tile Post
    (fun g h h' hag hp r c hr hc => (hag _ ⟨r, c, hr, hc, rfl⟩).symm.trans (hp r c hr hc))
    (fun g₁ g₂ a hne ⟨r₁, c₁, hr₁, hc₁, h₁⟩ ⟨r₂, c₂, hr₂, hc₂, h₂⟩ => by
      obtain ⟨b₁, b₁'⟩ := hidx g₁ r₁ c₁ hr₁ hc₁
      obtain ⟨b₂, b₂'⟩ := hidx g₂ r₂ c₂ hr₂ hc₂
      obtain ⟨ei, ej⟩ := addrF32_inj hS.ld hS.noWrap b₁ b₁' b₂ b₂' (h₁.trans h₂.symm)
      obtain ⟨ex, ey, -, -⟩ := tile2_disjoint (TM := s.TM) (TN := s.TN)
        (i := s.TM * (s.tile g₁).2 + r₁) (j := s.TN * (s.tile g₁).1 + c₁)
        ⟨hr₁, hc₁, rfl, rfl⟩ ⟨hr₂, hc₂, ei, ej⟩
      exact hne (hS.inj g₁ g₂ (Prod.ext ex ey)))
    (fun g stF hRun => hT.func g stF hRun)
    (fun g h hadm stF hRun a ha =>
      hT.frame g h hadm stF hRun a (fun r c hr hc he => ha ⟨r, c, hr, hc, he⟩))
    hC hExec
  constructor
  · intro i j hi hj
    rw [hS.rows] at hi
    rw [hS.cols] at hj
    obtain ⟨bx, by_, r, c, hbx, hby, hr, hc, rfl, rfl⟩ :=
      tile2_cover (TM := s.TM) (TN := s.TN) (gx := s.gx) (gy := s.gy) (i := i) (j := j) hi hj
    obtain ⟨g, hg⟩ := hS.surj bx by_ hbx hby
    have := hP g r c hr hc
    simp only [TiledSchedule.tileAddr, hg] at this
    exact this
  · intro a ha
    apply hO a
    rintro g ⟨r, c, hr, hc, rfl⟩
    obtain ⟨b₁, b₂⟩ := hidx g r c hr hc
    exact ha ⟨_, _, b₁, b₂, rfl⟩

-- ===========================================================================
-- GEMM schedules: `128 × 128` tiles on a `gx × gy` grid (`wg2D`)
-- ===========================================================================

/-- The schedule realised by the hoisted GEMMs. -/
def gemmSchedule (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gx gy : Nat) :
    TiledSchedule (gx * gy) :=
  ⟨gx, gy, 128, 128, wg2D gx, fun g => ((wg2D gx g).1, (wg2D gx g).2.1), gemmCView ptrs u32s gx gy⟩

omit [HwFp] in
theorem gemmSchedule_checks (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gx gy : Nat)
    (hN : 128 * gx ≤ (u32s 1).toNat) (hBoundC : 4 * ((128 * gy) * (u32s 1).toNat + 128 * gx) < 2 ^ 32) :
    (gemmSchedule ptrs u32s gx gy).Checks where
  rows := by simp [gemmSchedule, gemmCView, Nat.mul_comm]
  cols := by simp [gemmSchedule, gemmCView, Nat.mul_comm]
  ld := hN
  noWrap := by simp only [gemmSchedule, gemmCView]; omega
  inGrid := by
    intro g
    have hg : g.val < gx * gy := g.isLt
    have hgx : 0 < gx := Nat.pos_of_ne_zero (by rintro rfl; simp at hg)
    simp only [gemmSchedule, wg2D]
    exact ⟨Nat.mod_lt _ hgx, (Nat.div_lt_iff_lt_mul hgx).2 (Nat.lt_of_lt_of_eq hg (Nat.mul_comm _ _))⟩
  inj := by
    intro g₁ g₂ h
    simp only [gemmSchedule, wg2D, Prod.mk.injEq] at h
    apply Fin.ext
    rw [← Nat.mod_add_div g₁.val gx, ← Nat.mod_add_div g₂.val gx, h.1, h.2]
  surj := by
    intro bx by_ hbx hby
    simp only [gemmSchedule] at hbx hby
    have hlt : by_ * gx + bx < gx * gy := by
      have : by_ * gx + bx < (by_ + 1) * gx := by rw [Nat.succ_mul]; omega
      have : (by_ + 1) * gx ≤ gy * gx := Nat.mul_le_mul_right _ hby
      rw [Nat.mul_comm gx gy]; omega
    have hgx : 0 < gx := by omega
    refine ⟨⟨by_ * gx + bx, hlt⟩, ?_⟩
    simp only [gemmSchedule, wg2D, Prod.mk.injEq]
    constructor
    · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hbx]
    · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hgx, Nat.div_eq_of_lt hbx, Nat.zero_add]

/-- **Tile contract of every hoisted GEMM**, from its per-workgroup theorem in catalogue form
(the same hypothesis shape as `hoistedGemmGrid_sound`). -/
theorem hoistedGemm_tileContract (vk : VerifiedKernel) (preLen : Nat)
    (hk : HKernel) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg) (hlen : 3 ≤ hk.tensors.length)
    (gx gy Kt : Nat) (hbm₀ : HBM) (A Bt : MatBf16) (val : MatF32)
    (hIn : GemmTensorInputs ptrs u32s gx gy Kt hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec preLen) kernarg 0)
    (hThm : ∀ (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat),
      (∀ r j, r < 128 → 2 * j < 16 * Kt →
        hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
          packBf16Pair (A (128 * wgY + r) (2 * j)) (A (128 * wgY + r) (2 * j + 1))) →
      (∀ c j, c < 128 → 2 * j < 16 * Kt →
        hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
          packBf16Pair (Bt (128 * wgX + c) (2 * j)) (Bt (128 * wgX + c) (2 * j + 1))) →
      2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * Kt + 16)) < 2 ^ 32 →
      2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * Kt + 16)) < 2 ^ 32 →
      128 * wgX + 128 ≤ (u32s 1).toNat →
      4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32 →
      ∀ stF : BvWorkgroupState 8 32,
        InflightFtRun vk.emitted (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 8 32
          vk.compiled.abi hbmInit kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY)
          (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            val (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a)) :
    TileContract vk 8 kernarg (gemmSpec preLen) (gemmSchedule ptrs u32s gx gy) hbm₀ val := by
  have hG := hIn.toGrid
  have hpA : provPtr kernarg 0 0 = ptrs 0 := provPtr_of_kernarg (idx := 0) hka (by omega)
  have hpB : provPtr kernarg 0 8 = ptrs 1 := provPtr_of_kernarg (idx := 1) hka (by omega)
  have hinA : ((4 : Nat), (0 : Nat)) ∈ (gemmSpec preLen).inPairs := by simp [gemmSpec]
  have hinB : ((6 : Nat), (8 : Nat)) ∈ (gemmSpec preLen).inPairs := by simp [gemmSpec]
  have hwg := (gemmSchedule_checks ptrs u32s gx gy hG.hN hG.hBoundC).inGrid
  -- the per-workgroup theorem for any admissible HBM
  have key : ∀ (g : Fin (gx * gy)) (h : HBM), (∀ a, ¬ OutRegion (gemmSpec preLen) kernarg 0 a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun vk.emitted (vkLaunch vk 8 kernarg (wg2D gx) g h) stF →
        (∀ r c, r < 128 → c < 128 →
          stF.hbm ((gemmSchedule ptrs u32s gx gy).tileAddr g r c) =
            val (128 * (g.val / gx) + r) (128 * (g.val % gx) + c)) ∧
        (∀ a, (∀ r c, r < 128 → c < 128 → (gemmSchedule ptrs u32s gx gy).tileAddr g r c ≠ a) →
          stF.hbm a = h a) := by
    intro g h hadm stF hRun
    obtain ⟨hX, hY⟩ := hwg g
    simp only [gemmSchedule, wg2D] at hX hY
    set wgX := g.val % gx
    set wgY := g.val / gx
    refine hThm h wgX wgY 0 ?_ ?_ ?_ ?_ ?_ ?_ stF hRun
    · intro r j hr hj
      have hrow : (128 * wgY + r) * (u32s 0).toNat ≤ (128 * gy) * (u32s 0).toNat :=
        Nat.mul_le_mul_right _ (by omega)
      have hx : 2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j) < 2 ^ 33 := by
        have := hG.hBoundA; omega
      rw [hadm _ (notOut_of_inWin hsep hinA (hpA ▸ inWin_ofNat _ hx))]
      exact hG.hA _ j (by omega) hj
    · intro c j hc hj
      have hcol : (128 * wgX + c) * (u32s 0).toNat ≤ (128 * gx) * (u32s 0).toNat :=
        Nat.mul_le_mul_right _ (by omega)
      have hx : 2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j) < 2 ^ 33 := by
        have := hG.hBoundB; omega
      rw [hadm _ (notOut_of_inWin hsep hinB (hpB ▸ inWin_ofNat _ hx))]
      exact hG.hB _ j (by omega) hj
    · have : (128 * wgY + 128) * (u32s 0).toNat ≤ (128 * gy) * (u32s 0).toNat :=
        Nat.mul_le_mul_right _ (by omega)
      have := hG.hBoundA; omega
    · have : (128 * wgX + 128) * (u32s 0).toNat ≤ (128 * gx) * (u32s 0).toNat :=
        Nat.mul_le_mul_right _ (by omega)
      have := hG.hBoundB; omega
    · have := hG.hN; omega
    · have : (128 * wgY + 128) * (u32s 1).toNat ≤ (128 * gy) * (u32s 1).toNat :=
        Nat.mul_le_mul_right _ (by omega)
      have := hG.hBoundC; omega
  exact ⟨fun g stF hRun => (key g hbm₀ (fun _ _ => rfl) stF hRun).1,
    fun g h hadm stF hRun => (key g h hadm stF hRun).2⟩

-- ===========================================================================
-- Lane schedules: `1 × T` tiles (one row of `T` per workgroup, `wg1D`)
-- ===========================================================================

/-- The schedule realised by the lane-window kernels: workgroup `g` owns row `g` of the
`gx × T` output. -/
def laneSchedule (p : BitVec 64) (gx T : Nat) : TiledSchedule gx :=
  ⟨1, gx, 1, T, wg1D, fun g => (0, g.val), laneView p gx T⟩

omit [HwFp] in
theorem laneSchedule_checks (p : BitVec 64) (gx T : Nat) (hB : 4 * (gx * T) < 2 ^ 32) :
    (laneSchedule p gx T).Checks where
  rows := by simp [laneSchedule, laneView]
  cols := by simp [laneSchedule, laneView]
  ld := le_rfl
  noWrap := by simp only [laneSchedule, laneView]; omega
  inGrid := fun g => ⟨by simp [laneSchedule], by simp [laneSchedule]⟩
  inj := fun g₁ g₂ h => by simp only [laneSchedule, Prod.mk.injEq] at h; exact Fin.ext h.2
  surj := fun bx by_ hbx hby => ⟨⟨by_, by simpa [laneSchedule] using hby⟩, by
    simp only [laneSchedule] at hbx ⊢; simp; omega⟩

omit [HwFp] in
theorem laneSchedule_addr (p : BitVec 64) (gx T : Nat) (g : Fin gx) (c : Nat) :
    (laneSchedule p gx T).tileAddr g 0 c = hElemAddr64 p g.val T 0 c := by
  simp [TiledSchedule.tileAddr, laneSchedule, laneView, MatView.addrF32, hElemAddr64]

/-- **Tile contract of a lane kernel** from its per-workgroup theorem (value part for runs from the
initial HBM, frame part for runs from any HBM). -/
theorem lane_tileContract {NW T gx : Nat} (vk : VerifiedKernel) (kernarg : Nat → BitVec 32)
    (sp : PtrProvSpec) (p : BitVec 64) (hbm₀ : HBM) (val : MatF32)
    (idx : Fin NW → Fin 32 → Nat) (hidx : ∀ w l, idx w l < T)
    (hcov : ∀ c, c < T → ∃ w l, idx w l = c)
    (hVal : ∀ g : Fin gx, ∀ stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg wg1D g hbm₀) stF →
      ∀ w l, stF.hbm (hElemAddr64 p g.val T 0 (idx w l)) = val g.val (idx w l))
    (hFrame : ∀ g : Fin gx, ∀ h : HBM, (∀ a, ¬ OutRegion sp kernarg 0 a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg wg1D g h) stF →
      ∀ a, (∀ w l, a ≠ hElemAddr64 p g.val T 0 (idx w l)) → stF.hbm a = h a) :
    TileContract vk NW kernarg sp (laneSchedule p gx T) hbm₀ val := by
  refine ⟨fun g stF hRun r c hr hc => ?_, fun g h hadm stF hRun a ha => ?_⟩
  · have hr0 : r = 0 := by simp [laneSchedule] at hr; omega
    subst hr0
    obtain ⟨w, l, rfl⟩ := hcov c (by simpa [laneSchedule] using hc)
    rw [laneSchedule_addr]
    simpa [laneSchedule] using hVal g stF hRun w l
  · refine hFrame g h hadm stF hRun a (fun w l he => ha 0 (idx w l) (by simp [laneSchedule])
      (by simpa [laneSchedule] using hidx w l) ?_)
    rw [laneSchedule_addr]; exact he.symm

end OpLean.Tensor
