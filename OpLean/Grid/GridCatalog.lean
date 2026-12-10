/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Grid.PtrProv

/-!
# Whole-grid soundness for catalogue kernels (`OpLean.Grid.GridCatalog`)

Instantiates `inflightGrid_sound_of_confined` for emitted catalogue binaries:

* `vkGrid_sound`: for any `VerifiedKernel` passing `inflightCheck` and the pointer-provenance
  check `ptrProvCheck vk.emitted sp`, launched as a grid whose workgroup `g` has ids `wg g` and
  shares one kernel-argument buffer, every complete concurrent execution of `vk.emitted`
  satisfies every workgroup's postcondition and leaves memory outside the tiles unchanged —
  given the per-workgroup functional theorem for initial HBMs that agree with the real one outside
  the output windows, and the host placement hypothesis `WindowsSeparated`.
* `gemm128Grid_sound`: the `128 × 128`-tile GEMM shape on a `gx × gy` grid, from any per-workgroup
  GEMM theorem of the catalogue form.
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High

variable [HwFp]

-- ===========================================================================
-- 1. Generic instantiation for emitted binaries
-- ===========================================================================

/-- Launch state of workgroup `g` of a grid with workgroup ids `wg g`. -/
def vkLaunch {N : Nat} (vk : VerifiedKernel) (NW : Nat) (kernarg : Nat → BitVec 32)
    (wg : Fin N → Nat × Nat × Nat) (g : Fin N) (h : BitVec 64 → BitVec 32) :
    BvWorkgroupState NW 32 :=
  abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi h kernarg
    (BitVec.ofNat 32 (wg g).1) (BitVec.ofNat 32 (wg g).2.1) (BitVec.ofNat 32 (wg g).2.2)

omit [HwFp] in
theorem provKb_zero : provKb 0 0 = 0 := by decide

omit [HwFp] in
theorem abiLaunch_sgpr01 (pad NW W : Nat) (ac : GAbiConfig) (h : BitVec 64 → BitVec 32)
    (ka : Nat → BitVec 32) (x y z : BitVec 32) (w : Fin NW) :
    ((abiLaunchBvWorkgroupState pad NW W ac h ka x y z).waves w).sgprs 0 = 0 ∧
      ((abiLaunchBvWorkgroupState pad NW W ac h ka x y z).waves w).sgprs 1 = 0 :=
  ⟨rfl, rfl⟩

/-- **Whole-grid soundness of an emitted binary.** -/
theorem vkGrid_sound {N NW : Nat} (vk : VerifiedKernel) (hI : vk.kernel.inflightCheck NW 32 = true)
    (sp : PtrProvSpec) (hchk : ptrProvCheck vk.emitted sp = true)
    (kernarg : Nat → BitVec 32) (wg : Fin N → Nat × Nat × Nat) (hbm₀ : BitVec 64 → BitVec 32)
    (hsep : WindowsSeparated sp kernarg 0)
    (tile : Fin N → BitVec 64 → Prop) (Post : Fin N → (BitVec 64 → BitVec 32) → Prop)
    (hPostLocal : ∀ g (h h' : BitVec 64 → BitVec 32), (∀ a, tile g a → h a = h' a) →
      Post g h → Post g h')
    (hDisj : ∀ g₁ g₂ a, g₁ ≠ g₂ → tile g₁ a → ¬ tile g₂ a)
    (hFunc : ∀ g stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg wg g hbm₀) stF →
      Post g stF.hbm)
    (hFrame : ∀ g (h : BitVec 64 → BitVec 32), (∀ a, ¬ OutRegion sp kernarg 0 a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun vk.emitted (vkLaunch vk NW kernarg wg g h) stF →
        ∀ a, ¬ tile g a → stF.hbm a = h a)
    {gsF : InflightGridState N NW 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec vk.emitted (gridInit (vkLaunch vk NW kernarg wg) hbm₀) gsF) :
    (∀ g, Post g gsF.hbm) ∧ (∀ a, (∀ g, ¬ tile g a) → gsF.hbm a = hbm₀ a) := by
  have hWf := instrInflightWf_emitted_of_compiled vk (GKernel.inflightCheck_sound hI).wf
  refine inflightGrid_sound_of_confined vk.emitted (vkLaunch vk NW kernarg wg)
    (fun _ _ => rfl) (fun _ _ _ => rfl) hbm₀ (OutRegion sp kernarg 0) tile Post hPostLocal hDisj
    (fun g => ?_) hFunc hFrame hC hExec
  have := ptrProv_fpConfined hchk hWf (vkLaunch vk NW kernarg wg g hbm₀) (ka := kernarg)
    (b0 := 0) (b1 := 0) rfl (fun w => abiLaunch_sgpr01 _ _ _ _ _ _ _ _ _ w)
    (by rw [provKb_zero]; exact hsep)
  rw [provKb_zero] at this
  exact this

-- ===========================================================================
-- 2. Address facts
-- ===========================================================================

omit [HwFp] in
theorem inWin_ofNat (b : BitVec 64) {x : Nat} (hx : x < 2 ^ 33) :
    InWin b (b + BitVec.ofNat 64 x) := by
  unfold InWin
  have hb := b.isLt
  simp only [BitVec.toNat_sub, BitVec.toNat_add, BitVec.toNat_ofNat]
  omega

omit [HwFp] in
theorem notOut_of_inWin {sp : PtrProvSpec} {ka : Nat → BitVec 32} {k o : Nat}
    (hsep : WindowsSeparated sp ka 0) (hko : (k, o) ∈ sp.inPairs) {a : BitVec 64}
    (ha : InWin (provPtr ka 0 o) a) : ¬ OutRegion sp ka 0 a :=
  fun ⟨k', o', hko', hw⟩ => hsep k o k' o' hko hko' a ha hw

omit [HwFp] in
theorem provPtr_of_kernarg {hk : HKernel} {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}
    {kernarg : Nat → BitVec 32} (hka : HKernelKernargMatches hk ptrs u32s kernarg) {idx : Nat}
    (hidx : idx < hk.tensors.length) : provPtr kernarg 0 (8 * idx) = ptrs idx := by
  unfold provPtr
  obtain ⟨h1, h2⟩ := hka.1 idx hidx
  simp only [Nat.zero_add, h1, h2, bvAddr64_bvSplitPtr64]

omit [HwFp] in
theorem ofNat_add_inj (b : BitVec 64) {x y : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64)
    (h : b + BitVec.ofNat 64 x = b + BitVec.ofNat 64 y) : x = y := by
  have := congrArg BitVec.toNat h
  have hb := b.isLt
  simp only [BitVec.toNat_add, BitVec.toNat_ofNat] at this
  omega

omit [HwFp] in
theorem rowcol_inj {N R₁ C₁ R₂ C₂ : Nat} (hC₁ : C₁ < N) (hC₂ : C₂ < N)
    (h : R₁ * N + C₁ = R₂ * N + C₂) : R₁ = R₂ ∧ C₁ = C₂ := by
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hC₁
  have e1 : (C₁ + R₁ * N) / N = R₁ := by
    rw [Nat.add_mul_div_right _ _ hN, Nat.div_eq_of_lt hC₁, Nat.zero_add]
  have e2 : (C₂ + R₂ * N) / N = R₂ := by
    rw [Nat.add_mul_div_right _ _ hN, Nat.div_eq_of_lt hC₂, Nat.zero_add]
  have hR : R₁ = R₂ := by
    rw [← e1, ← e2, Nat.add_comm C₁, Nat.add_comm C₂, h]
  subst hR
  exact ⟨rfl, by omega⟩

-- ===========================================================================
-- 3. The `128 × 128`-tile GEMM shape
-- ===========================================================================

/-- Workgroup ids of a row-major `gx × gy` grid. -/
def wg2D (gx : Nat) {N : Nat} (g : Fin N) : Nat × Nat × Nat := (g.val % gx, g.val / gx, 0)

/-- Address of element `(128 wgY + r, 128 wgX + c)` of the row-major `fp32` output `C`. -/
def gemmCAddr (ptrC : BitVec 64) (Ncols wgX wgY r c : Nat) : BitVec 64 :=
  ptrC + BitVec.ofNat 64 (4 * ((128 * wgY + r) * Ncols + (128 * wgX + c)))

omit [HwFp] in
theorem gemmCAddr_inj {ptrC : BitVec 64} {Ncols gx gy : Nat}
    (hN : 128 * gx ≤ Ncols) (hBoundC : 4 * ((128 * gy) * Ncols + 128 * gx) < 2 ^ 32)
    {X₁ Y₁ r₁ c₁ X₂ Y₂ r₂ c₂ : Nat} (hX₁ : X₁ < gx) (hY₁ : Y₁ < gy) (hr₁ : r₁ < 128)
    (hc₁ : c₁ < 128) (hX₂ : X₂ < gx) (hY₂ : Y₂ < gy) (hr₂ : r₂ < 128) (hc₂ : c₂ < 128)
    (h : gemmCAddr ptrC Ncols X₁ Y₁ r₁ c₁ = gemmCAddr ptrC Ncols X₂ Y₂ r₂ c₂) :
    X₁ = X₂ ∧ Y₁ = Y₂ := by
  have hb : ∀ X Y r c, X < gx → Y < gy → r < 128 → c < 128 →
      4 * ((128 * Y + r) * Ncols + (128 * X + c)) < 2 ^ 64 := by
    intro X Y r c hX hY hr hc
    have : (128 * Y + r) * Ncols ≤ (128 * gy) * Ncols := Nat.mul_le_mul_right _ (by omega)
    omega
  have := ofNat_add_inj ptrC (hb _ _ _ _ hX₁ hY₁ hr₁ hc₁) (hb _ _ _ _ hX₂ hY₂ hr₂ hc₂) h
  have h' : (128 * Y₁ + r₁) * Ncols + (128 * X₁ + c₁) = (128 * Y₂ + r₂) * Ncols + (128 * X₂ + c₂) := by
    omega
  obtain ⟨hR, hCc⟩ := rowcol_inj (by omega) (by omega) h'
  omega

theorem gemm128Grid_sound {NW : Nat} (vk : VerifiedKernel) (hI : vk.kernel.inflightCheck NW 32 = true)
    (sp : PtrProvSpec) (hchk : ptrProvCheck vk.emitted sp = true)
    (kernarg : Nat → BitVec 32) (gx gy : Nat) (ptrC : BitVec 64) (Ncols : Nat)
    (hbm₀ : BitVec 64 → BitVec 32) (val : Nat → Nat → BitVec 32)
    (hsep : WindowsSeparated sp kernarg 0)
    (hN : 128 * gx ≤ Ncols) (hBoundC : 4 * ((128 * gy) * Ncols + 128 * gx) < 2 ^ 32)
    (hThm : ∀ (wgX wgY : Nat), wgX < gx → wgY < gy → ∀ h : BitVec 64 → BitVec 32,
      (∀ a, ¬ OutRegion sp kernarg 0 a → h a = hbm₀ a) →
      ∀ stF : BvWorkgroupState NW 32,
        InflightFtRun vk.emitted (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32
          vk.compiled.abi h kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY)
          (BitVec.ofNat 32 0)) stF →
        (∀ r c, r < 128 → c < 128 →
          stF.hbm (gemmCAddr ptrC Ncols wgX wgY r c) = val (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a, (∀ r c, r < 128 → c < 128 → gemmCAddr ptrC Ncols wgX wgY r c ≠ a) →
          stF.hbm a = h a))
    {gsF : InflightGridState (gx * gy) NW 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec vk.emitted (gridInit (vkLaunch vk NW kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr ptrC Ncols wgX wgY r c) = val (128 * wgY + r) (128 * wgX + c)) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr ptrC Ncols wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) := by
  have hwg : ∀ g : Fin (gx * gy), g.val % gx < gx ∧ g.val / gx < gy := by
    intro g
    have hg := g.isLt
    have hgx : 0 < gx := Nat.pos_of_ne_zero (by rintro rfl; simp at hg)
    exact ⟨Nat.mod_lt _ hgx, (Nat.div_lt_iff_lt_mul hgx).2 (by simpa [Nat.mul_comm] using hg)⟩
  let tile : Fin (gx * gy) → BitVec 64 → Prop := fun g a =>
    ∃ r c, r < 128 ∧ c < 128 ∧ gemmCAddr ptrC Ncols (g.val % gx) (g.val / gx) r c = a
  let Post : Fin (gx * gy) → (BitVec 64 → BitVec 32) → Prop := fun g h =>
    ∀ r c, r < 128 → c < 128 → h (gemmCAddr ptrC Ncols (g.val % gx) (g.val / gx) r c) =
      val (128 * (g.val / gx) + r) (128 * (g.val % gx) + c)
  obtain ⟨hP, hO⟩ := vkGrid_sound vk hI sp hchk kernarg (wg2D gx) hbm₀ hsep tile Post
    (fun g h h' hag hp r c hr hc => (hag _ ⟨r, c, hr, hc, rfl⟩).symm.trans (hp r c hr hc))
    (fun g₁ g₂ a hne ⟨r₁, c₁, hr₁, hc₁, h₁⟩ ⟨r₂, c₂, hr₂, hc₂, h₂⟩ => by
      obtain ⟨hX, hY⟩ := gemmCAddr_inj hN hBoundC (hwg g₁).1 (hwg g₁).2 hr₁ hc₁ (hwg g₂).1
        (hwg g₂).2 hr₂ hc₂ (h₁.trans h₂.symm)
      apply hne
      apply Fin.ext
      rw [← Nat.mod_add_div g₁.val gx, ← Nat.mod_add_div g₂.val gx, hX, hY])
    (fun g stF hRun => (hThm _ _ (hwg g).1 (hwg g).2 hbm₀ (fun _ _ => rfl) stF hRun).1)
    (fun g h hadm stF hRun a ha =>
      (hThm _ _ (hwg g).1 (hwg g).2 h hadm stF hRun).2 a
        (fun r c hr hc he => ha ⟨r, c, hr, hc, he⟩))
    hC hExec
  refine ⟨fun wgX wgY r c hX hY hr hc => ?_, fun a ha => hO a ?_⟩
  · have hlt : wgY * gx + wgX < gx * gy := by
      have : wgY * gx + wgX < (wgY + 1) * gx := by rw [Nat.succ_mul]; omega
      have : (wgY + 1) * gx ≤ gy * gx := Nat.mul_le_mul_right _ hY
      rw [Nat.mul_comm gx gy]; omega
    have hgx : 0 < gx := by omega
    have e1 : (wgY * gx + wgX) % gx = wgX := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hX]
    have e2 : (wgY * gx + wgX) / gx = wgY := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hgx, Nat.div_eq_of_lt hX, Nat.zero_add]
    have := hP ⟨wgY * gx + wgX, hlt⟩ r c hr hc
    simp only [e1, e2] at this
    exact this
  · intro g ⟨r, c, hr, hc, he⟩
    exact ha _ _ r c (hwg g).1 (hwg g).2 hr hc he

-- ===========================================================================
-- 4. The hoisted `128 × 128` GEMM family (tensors `A`, `B`, `C` at kernel-argument offsets
--    `0`, `8`, `16`, loaded into `s[4:5]`, `s[6:7]`, `s[8:9]`)
-- ===========================================================================

/-- Pointer-provenance specification shared by the three-tensor GEMM kernels. -/
def gemmSpec (preLen : Nat) : PtrProvSpec := ⟨[(4, 0), (6, 8)], [(8, 16)], preLen⟩

/-- Grid hypotheses on the inputs of a `gx × gy` grid of `128 × 128`-tile GEMM workgroups with
`16 * Kt` reduction columns: `A` (row-major, `bf16` pairs, leading dimension `u32s 0`) and `Bᵀ`. -/
structure GemmGridInputs (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gx gy Kt : Nat)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16) : Prop where
  hA : ∀ row j, row < 128 * gy → 2 * j < 16 * Kt →
    hbm₀ (ptrs 0 + BitVec.ofNat 64 (2 * (row * (u32s 0).toNat + 2 * j))) =
      packBf16Pair (Amat row (2 * j)) (Amat row (2 * j + 1))
  hB : ∀ col j, col < 128 * gx → 2 * j < 16 * Kt →
    hbm₀ (ptrs 1 + BitVec.ofNat 64 (2 * (col * (u32s 0).toNat + 2 * j))) =
      packBf16Pair (BmatT col (2 * j)) (BmatT col (2 * j + 1))
  hBoundA : 2 * ((128 * gy) * (u32s 0).toNat + (16 * Kt + 16)) < 2 ^ 32
  hBoundB : 2 * ((128 * gx) * (u32s 0).toNat + (16 * Kt + 16)) < 2 ^ 32
  hN : 128 * gx ≤ (u32s 1).toNat
  hBoundC : 4 * ((128 * gy) * (u32s 1).toNat + 128 * gx) < 2 ^ 32

/-- **Grid soundness template for the hoisted GEMM family**, from a per-workgroup theorem of the
catalogue form (`*_emitted_inflight_refines_hbm_bv` partially applied to `ptrs u32s kernarg hka`
and, after `hbmInit wgX wgY wgZ`, to `Amat BmatT`). -/
theorem hoistedGemmGrid_sound (vk : VerifiedKernel) (hI : vk.kernel.inflightCheck 8 32 = true)
    (preLen : Nat) (hchk : ptrProvCheck vk.emitted (gemmSpec preLen) = true)
    (hk : HKernel) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg) (hlen : 3 ≤ hk.tensors.length)
    (gx gy Kt : Nat) (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (val : Nat → Nat → BitVec 32)
    (hIn : GemmGridInputs ptrs u32s gx gy Kt hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec preLen) kernarg 0)
    (hThm : ∀ (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat),
      (∀ r j, r < 128 → 2 * j < 16 * Kt →
        hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
          packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1))) →
      (∀ c j, c < 128 → 2 * j < 16 * Kt →
        hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
          packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1))) →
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
          stF.hbm a = hbmInit a))
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec vk.emitted (gridInit (vkLaunch vk 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) = val (128 * wgY + r) (128 * wgX + c)) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) := by
  have hpA : provPtr kernarg 0 0 = ptrs 0 := provPtr_of_kernarg (idx := 0) hka (by omega)
  have hpB : provPtr kernarg 0 8 = ptrs 1 := provPtr_of_kernarg (idx := 1) hka (by omega)
  have hinA : ((4 : Nat), (0 : Nat)) ∈ (gemmSpec preLen).inPairs := by simp [gemmSpec]
  have hinB : ((6 : Nat), (8 : Nat)) ∈ (gemmSpec preLen).inPairs := by simp [gemmSpec]
  refine gemm128Grid_sound vk hI (gemmSpec preLen) hchk kernarg gx gy (ptrs 2) (u32s 1).toNat
    hbm₀ val hsep hIn.hN hIn.hBoundC
    (fun wgX wgY hX hY h hadm stF hRun => hThm h wgX wgY 0 ?_ ?_ ?_ ?_ ?_ ?_ stF hRun) hC hExec
  · intro r j hr hj
    have hrow : (128 * wgY + r) * (u32s 0).toNat ≤ (128 * gy) * (u32s 0).toNat :=
      Nat.mul_le_mul_right _ (by omega)
    have hx : 2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j) < 2 ^ 33 := by
      have := hIn.hBoundA; omega
    rw [hadm _ (notOut_of_inWin hsep hinA (hpA ▸ inWin_ofNat _ hx))]
    exact hIn.hA _ j (by omega) hj
  · intro c j hc hj
    have hcol : (128 * wgX + c) * (u32s 0).toNat ≤ (128 * gx) * (u32s 0).toNat :=
      Nat.mul_le_mul_right _ (by omega)
    have hx : 2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j) < 2 ^ 33 := by
      have := hIn.hBoundB; omega
    rw [hadm _ (notOut_of_inWin hsep hinB (hpB ▸ inWin_ofNat _ hx))]
    exact hIn.hB _ j (by omega) hj
  · have : (128 * wgY + 128) * (u32s 0).toNat ≤ (128 * gy) * (u32s 0).toNat :=
      Nat.mul_le_mul_right _ (by omega)
    have := hIn.hBoundA; omega
  · have : (128 * wgX + 128) * (u32s 0).toNat ≤ (128 * gx) * (u32s 0).toNat :=
      Nat.mul_le_mul_right _ (by omega)
    have := hIn.hBoundB; omega
  · have := hIn.hN; omega
  · have : (128 * wgY + 128) * (u32s 1).toNat ≤ (128 * gy) * (u32s 1).toNat :=
      Nat.mul_le_mul_right _ (by omega)
    have := hIn.hBoundC; omega

-- ===========================================================================
-- 5. One-dimensional lane-window kernels (Class S / W / LW): workgroup `g` writes
--    `hElemAddr64 ptrO g T 0 (idx w l)` for the lanes with `cond g w l`
-- ===========================================================================

/-- Workgroup ids of a one-dimensional grid. -/
def wg1D {N : Nat} (g : Fin N) : Nat × Nat × Nat := (g.val, 0, 0)

/-- The output window of workgroup `wgX`. -/
def laneTile {NW : Nat} (ptrO : BitVec 64) (T : Nat) (idx : Fin NW → Fin 32 → Nat)
    (cond : Nat → Fin NW → Fin 32 → Prop) (wgX : Nat) (a : BitVec 64) : Prop :=
  ∃ w l, cond wgX w l ∧ hElemAddr64 ptrO wgX T 0 (idx w l) = a

omit [HwFp] in
theorem laneTile_disj {NW : Nat} {ptrO : BitVec 64} {T gx : Nat} {idx : Fin NW → Fin 32 → Nat}
    (hidx : ∀ w l, idx w l < T) {cond : Nat → Fin NW → Fin 32 → Prop}
    (hB : 4 * (gx * T) < 2 ^ 32) {g₁ g₂ : Nat} (h₁ : g₁ < gx) (h₂ : g₂ < gx) {a : BitVec 64}
    (ha₁ : laneTile ptrO T idx cond g₁ a) (ha₂ : laneTile ptrO T idx cond g₂ a) : g₁ = g₂ := by
  obtain ⟨w₁, l₁, _, e₁⟩ := ha₁
  obtain ⟨w₂, l₂, _, e₂⟩ := ha₂
  have hi₁ := hidx w₁ l₁
  have hi₂ := hidx w₂ l₂
  have b₁ : g₁ * T + 0 + idx w₁ l₁ < gx * T := by
    have : (g₁ + 1) * T ≤ gx * T := Nat.mul_le_mul_right _ h₁
    rw [Nat.succ_mul] at this; omega
  have b₂ : g₂ * T + 0 + idx w₂ l₂ < gx * T := by
    have : (g₂ + 1) * T ≤ gx * T := Nat.mul_le_mul_right _ h₂
    rw [Nat.succ_mul] at this; omega
  have := ofNat_add_inj ptrO (x := 4 * (g₁ * T + 0 + idx w₁ l₁)) (y := 4 * (g₂ * T + 0 + idx w₂ l₂))
    (by omega) (by omega) (e₁.trans e₂.symm)
  exact (rowcol_inj (N := T) hi₁ hi₂ (by omega)).1

/-- **Concurrent = isolated, per output window.** For a lane-window kernel launched on a
one-dimensional grid of `gx` workgroups, every complete concurrent execution of `vk.emitted`
ends with an HBM that, on every workgroup's output window, agrees with a complete isolated run of
that workgroup from the common initial HBM, and is unchanged outside all windows. Combined with
the per-workgroup functional theorem this gives the grid-level functional result. -/
theorem laneGrid_sound {NW : Nat} (vk : VerifiedKernel) (hI : vk.kernel.inflightCheck NW 32 = true)
    (sp : PtrProvSpec) (hchk : ptrProvCheck vk.emitted sp = true)
    (kernarg : Nat → BitVec 32) (gx : Nat) (ptrO : BitVec 64) (T : Nat)
    (idx : Fin NW → Fin 32 → Nat) (hidx : ∀ w l, idx w l < T)
    (cond : Nat → Fin NW → Fin 32 → Prop) (hbm₀ : BitVec 64 → BitVec 32)
    (hsep : WindowsSeparated sp kernarg 0) (hB : 4 * (gx * T) < 2 ^ 32)
    (hFrame : ∀ wgX, wgX < gx → ∀ h : BitVec 64 → BitVec 32,
      (∀ a, ¬ OutRegion sp kernarg 0 a → h a = hbm₀ a) →
      ∀ stF : BvWorkgroupState NW 32,
        InflightFtRun vk.emitted (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32
          vk.compiled.abi h kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0)
          (BitVec.ofNat 32 0)) stF →
        ∀ a, ¬ laneTile ptrO T idx cond wgX a → stF.hbm a = h a)
    {gsF : InflightGridState gx NW 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec vk.emitted (gridInit (vkLaunch vk NW kernarg wg1D) hbm₀) gsF) :
    (∀ wgX, wgX < gx → ∃ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32
        vk.compiled.abi hbm₀ kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 0)
        (BitVec.ofNat 32 0)) stF ∧
      ∀ a, laneTile ptrO T idx cond wgX a → gsF.hbm a = stF.hbm a) ∧
    (∀ a, (∀ wgX, wgX < gx → ¬ laneTile ptrO T idx cond wgX a) → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hP, hO⟩ := vkGrid_sound vk hI sp hchk kernarg wg1D hbm₀ hsep
    (fun g a => laneTile ptrO T idx cond g.val a)
    (fun g h => ∃ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted (vkLaunch vk NW kernarg wg1D g hbm₀) stF ∧
      ∀ a, laneTile ptrO T idx cond g.val a → h a = stF.hbm a)
    (fun g h h' hag ⟨stF, hR, he⟩ => ⟨stF, hR, fun a ha => (hag a ha).symm.trans (he a ha)⟩)
    (fun g₁ g₂ a hne h₁ h₂ => hne (Fin.ext (laneTile_disj hidx hB g₁.isLt g₂.isLt h₁ h₂)))
    (fun g stF hRun => ⟨stF, hRun, fun _ _ => rfl⟩)
    (fun g h hadm stF hRun => hFrame g.val g.isLt h hadm stF hRun) hC hExec
  exact ⟨fun wgX hX => hP ⟨wgX, hX⟩, fun a ha => hO a (fun g => ha g.val g.isLt)⟩

end OpLean.Grid
