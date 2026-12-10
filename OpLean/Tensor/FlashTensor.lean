/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.ScheduleMasked
public import OpLean.High.InflightAll
public import OpLean.Grid.GridProvAll

/-!
# One launch = multi-head attention (`OpLean.Tensor.FlashTensor`)

The FlashAttention-2 catalogue kernel (`flash_attn2_rdna3`: `Br = Bc = 64`, `D = 64`, 4 waves,
online softmax) as a **whole-tensor** theorem: on a grid of `BH × T` workgroups (`wgX` = head,
`wgY` = query block; `T = u32s 2` key/query blocks of 64, sequence length `N = 64 T`), every
complete concurrent execution of the emitted binary holds the multi-head attention output
`flashAttention Q K Vᵀ scale T` (bit level: the kernel's online-softmax recurrence `fa2Run`
per `64 × 64` query block, `HwFp` for `exp2` / `rcp` / WMMA) on the whole
`64·BH·T × 64` output tensor, and changes nothing else. Inputs: `Q`, `K` (`64·BH·T × 64`, bf16,
row-major), `Vᵀ` (`64·BH × 64·T`, bf16).

The schedule: `flashSchedule` (`64 × 64` tiles, tile row `wgX·T + wgY`), whose checks and tile
contract (from `flashAttn2Rdna3_emitted_inflight_refines_hbm_bv`) are proved here, then
`tiledSchedule_sound`.

Numerical note (design review R6): the kernel feeds `P` to the second WMMA truncated to bf16
(`extractLsb' 16 16`) while the row sum uses the untruncated `P`; the bit-level spec states
exactly this dataflow.
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid

variable [HwFp]

/-- **Multi-head attention, FlashAttention-2 dataflow** (bit level): element `(i, c)` of the
output, `i = 64 (h T + q) + r`, is the kernel's online-softmax result for head `h`, query block
`q`, row `r`, feature `c`. -/
def flashAttention (Q K Vt : MatBf16) (scale : BitVec 32) (T : Nat) : MatF32 := fun i c =>
  fa2FinalOut Q K Vt scale (i / 64 / T) (i / 64 % T) T (i % 64) c

/-- The schedule of the FlashAttention launch on `BH × T` workgroups. -/
def flashSchedule (ptrO : BitVec 64) (BH T : Nat) : TiledSchedule (BH * T) :=
  ⟨1, BH * T, 64, 64, wg2D BH, fun g => (0, (g.val % BH) * T + g.val / BH), ⟨ptrO, 64 * (BH * T), 64, 64⟩⟩

omit [HwFp] in
theorem flash_wg_bounds {BH T : Nat} (g : Fin (BH * T)) : g.val % BH < BH ∧ g.val / BH < T := by
  have hg : g.val < BH * T := g.isLt
  have hBH : 0 < BH := Nat.pos_of_ne_zero (by rintro rfl; simp at hg)
  exact ⟨Nat.mod_lt _ hBH, (Nat.div_lt_iff_lt_mul hBH).2 (Nat.lt_of_lt_of_eq hg (Nat.mul_comm _ _))⟩

omit [HwFp] in
theorem flash_tile_lt {BH T x y : Nat} (hx : x < BH) (hy : y < T) : x * T + y < BH * T := by
  have : (x + 1) * T ≤ BH * T := Nat.mul_le_mul_right _ hx
  rw [Nat.succ_mul] at this; omega

omit [HwFp] in
theorem flashSchedule_checks (ptrO : BitVec 64) (BH T : Nat)
    (hB : 4 * (64 * (BH * T) * 64) < 2 ^ 64) : (flashSchedule ptrO BH T).Checks where
  rows := by simp [flashSchedule, Nat.mul_comm]
  cols := by simp [flashSchedule]
  ld := le_rfl
  noWrap := by simp only [flashSchedule]; exact hB
  inGrid := by
    intro g
    obtain ⟨h1, h2⟩ := flash_wg_bounds g
    simp only [flashSchedule]
    exact ⟨by decide, flash_tile_lt h1 h2⟩
  inj := by
    intro g₁ g₂ h
    simp only [flashSchedule, Prod.mk.injEq, true_and] at h
    obtain ⟨a₁, b₁⟩ := flash_wg_bounds g₁
    obtain ⟨a₂, b₂⟩ := flash_wg_bounds g₂
    obtain ⟨e1, e2⟩ := divmod_unique b₁ b₂ h
    apply Fin.ext
    rw [← Nat.mod_add_div g₁.val BH, ← Nat.mod_add_div g₂.val BH, e1, e2]
  surj := by
    intro bx by_ hbx hby
    simp only [flashSchedule] at hbx hby
    have hT : 0 < T := Nat.pos_of_ne_zero (by rintro rfl; simp at hby)
    have hBH : 0 < BH := Nat.pos_of_ne_zero (by rintro rfl; simp at hby)
    have hx : by_ / T < BH := (Nat.div_lt_iff_lt_mul hT).2 hby
    have hy : by_ % T < T := Nat.mod_lt _ hT
    have hlt : (by_ % T) * BH + by_ / T < BH * T := by
      have := flash_tile_lt (BH := T) (T := BH) hy hx; rw [Nat.mul_comm T BH] at this; exact this
    refine ⟨⟨(by_ % T) * BH + by_ / T, hlt⟩, ?_⟩
    simp only [flashSchedule, Prod.mk.injEq]
    have e1 : ((by_ % T) * BH + by_ / T) % BH = by_ / T := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hx]
    have e2 : ((by_ % T) * BH + by_ / T) / BH = by_ % T := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hBH, Nat.div_eq_of_lt hx, Nat.zero_add]
    rw [e1, e2]
    exact ⟨by omega, by rw [Nat.mul_comm]; exact Nat.div_add_mod by_ T⟩

omit [HwFp] in
theorem flash_wg_bounds4 {BH T wgX wgY : Nat} (hX : wgX < BH) (hY : wgY < T)
    (bQK : 2 * ((64 * (BH * T) + 64) * 64 + 64) < 2 ^ 32)
    (bVT : 2 * ((64 * BH) * (64 * T) + (64 * T + 16)) < 2 ^ 32)
    (bO : 4 * ((64 * (BH * T) + 64) * 64 + 64) < 2 ^ 32) :
    2 * ((64 * (wgX * T + wgY) + 64) * 64 + 64) < 2 ^ 32 ∧
    2 * ((64 * (wgX * T + T) + 64) * 64 + 64) < 2 ^ 32 ∧
    2 * ((64 * wgX + 64) * (64 * T) + (64 * T + 16)) < 2 ^ 32 ∧
    4 * ((64 * (wgX * T + wgY) + 64) * 64 + 64) < 2 ^ 32 := by
  have h1 : wgX * T + wgY < BH * T := flash_tile_lt hX hY
  have h2 : wgX * T + T ≤ BH * T := by
    have : (wgX + 1) * T ≤ BH * T := Nat.mul_le_mul_right _ hX
    rw [Nat.succ_mul] at this; exact this
  -- normalise to left-literal linear forms (omega struggles with `x * c` for large literals)
  have n1 : 2 * ((64 * (BH * T) + 64) * 64 + 64) = 8192 * (BH * T) + 8320 := by ring
  have n2 : 2 * ((64 * BH) * (64 * T) + (64 * T + 16)) = 8192 * (BH * T) + 128 * T + 32 := by ring
  have n3 : 4 * ((64 * (BH * T) + 64) * 64 + 64) = 16384 * (BH * T) + 16640 := by ring
  have g1 : 2 * ((64 * (wgX * T + wgY) + 64) * 64 + 64) = 8192 * (wgX * T) + 8192 * wgY + 8320 := by
    ring
  have g2 : 2 * ((64 * (wgX * T + T) + 64) * 64 + 64) = 8192 * (wgX * T) + 8192 * T + 8320 := by
    ring
  have g3 : 2 * ((64 * wgX + 64) * (64 * T) + (64 * T + 16)) =
      8192 * (wgX * T) + 8320 * T + 32 := by ring
  have g4 : 4 * ((64 * (wgX * T + wgY) + 64) * 64 + 64) = 16384 * (wgX * T) + 16384 * wgY + 16640 := by
    ring
  rw [n1] at bQK
  rw [n2] at bVT
  rw [n3] at bO
  rw [g1, g2, g3, g4]
  generalize wgX * T = P at *
  generalize BH * T = Q at *
  refine ⟨by omega, by omega, by omega, by omega⟩

/-- Tensor-level input hypotheses of the FlashAttention launch. -/
structure FlashTensorInputs (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (BH : Nat)
    (hbm₀ : HBM) (Q K Vt : MatBf16) : Prop where
  hN : (u32s 0).toNat = 64 * (u32s 2).toNat
  hD : (u32s 1).toNat = 64
  hQ : HoldsBf16 hbm₀ ⟨ptrs 0, 64 * (BH * (u32s 2).toNat), 64, 64⟩ Q
  hK : HoldsBf16 hbm₀ ⟨ptrs 1, 64 * (BH * (u32s 2).toNat), 64, 64⟩ K
  hV : HoldsBf16 hbm₀ ⟨ptrs 2, 64 * BH, 64 * (u32s 2).toNat, 64 * (u32s 2).toNat⟩ Vt
  hBoundQK : 2 * ((64 * (BH * (u32s 2).toNat) + 64) * 64 + 64) < 2 ^ 32
  hBoundVT : 2 * ((64 * BH) * (64 * (u32s 2).toNat) + (64 * (u32s 2).toNat + 16)) < 2 ^ 32
  hBoundO : 4 * ((64 * (BH * (u32s 2).toNat) + 64) * 64 + 64) < 2 ^ 32

/-- Pointer-provenance spec of the FlashAttention kernel. -/
def flashSpec : PtrProvSpec := ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 124⟩

theorem flash_tileContract (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches flashAttn2Rdna3HK ptrs u32s kernarg)
    (BH : Nat) (hbm₀ : HBM) (Q K Vt : MatBf16) (hIn : FlashTensorInputs ptrs u32s BH hbm₀ Q K Vt)
    (hsep : WindowsSeparated flashSpec kernarg 0) :
    TileContract flashAttn2Rdna3Verified 4 kernarg flashSpec
      (flashSchedule (ptrs 3) BH (u32s 2).toNat) hbm₀
      (flashAttention Q K Vt (u32s 3) (u32s 2).toNat) := by
  have hp0 : provPtr kernarg 0 0 = ptrs 0 := provPtr_of_kernarg (idx := 0) hka (by decide)
  have hp1 : provPtr kernarg 0 8 = ptrs 1 := provPtr_of_kernarg (idx := 1) hka (by decide)
  have hp2 : provPtr kernarg 0 16 = ptrs 2 := provPtr_of_kernarg (idx := 2) hka (by decide)
  have hin0 : ((4 : Nat), (0 : Nat)) ∈ flashSpec.inPairs := by simp [flashSpec]
  have hin1 : ((6 : Nat), (8 : Nat)) ∈ flashSpec.inPairs := by simp [flashSpec]
  have hin2 : ((8 : Nat), (16 : Nat)) ∈ flashSpec.inPairs := by simp [flashSpec]
  have hQp := (holdsBf16_iff_pairs hbm₀ _ Q (by simp)).1 hIn.hQ
  have hKp := (holdsBf16_iff_pairs hbm₀ _ K (by simp)).1 hIn.hK
  have hVp := (holdsBf16_iff_pairs hbm₀ _ Vt (by simp only; omega)).1 hIn.hV
  have bQK := hIn.hBoundQK
  have bVT := hIn.hBoundVT
  have bO := hIn.hBoundO
  obtain ⟨T, hTdef⟩ : ∃ T, (u32s 2).toNat = T := ⟨_, rfl⟩
  rw [hTdef] at bQK bVT bO hQp hKp hVp ⊢
  have key : ∀ (g : Fin (BH * T)) (h : HBM),
      (∀ a, ¬ OutRegion flashSpec kernarg 0 a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun flashAttn2Rdna3Verified.emitted
        (vkLaunch flashAttn2Rdna3Verified 4 kernarg (wg2D BH) g h) stF →
        (∀ r c, r < 64 → c < 64 →
          stF.hbm (ptrs 3 + BitVec.ofNat 64 (4 * ((64 * ((g.val % BH) * T + g.val / BH) + r) * 64 + c))) =
            fa2FinalOut Q K Vt (u32s 3) (g.val % BH) (g.val / BH) T r c) ∧
        (∀ a, (∀ r c, r < 64 → c < 64 →
          ptrs 3 + BitVec.ofNat 64 (4 * ((64 * ((g.val % BH) * T + g.val / BH) + r) * 64 + c)) ≠ a) →
          stF.hbm a = h a) := by
    intro g h hadm stF hRun
    obtain ⟨hX, hY⟩ := flash_wg_bounds g
    set wgX := g.val % BH
    set wgY := g.val / BH
    have hrowQ : wgX * T + wgY < BH * T := flash_tile_lt hX hY
    have hrowK : ∀ kv, kv < T → wgX * T + kv < BH * T := fun kv hkv => flash_tile_lt hX hkv
    have hxT : wgX * T + T ≤ BH * T := by
      have : (wgX + 1) * T ≤ BH * T := Nat.mul_le_mul_right _ hX
      rw [Nat.succ_mul] at this; exact this
    have hvx : (64 * wgX + 64) * (64 * T) ≤ (64 * BH) * (64 * T) :=
      Nat.mul_le_mul_right _ (by omega)
    have hpw := flashAttn2Rdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka h wgX wgY 0
      Q K Vt hIn.hN hIn.hD
    rw [hTdef] at hpw
    refine hpw ?_ ?_ ?_ ?_ ?_ ?_ ?_ stF hRun
    · intro r j hr hj
      have hx : 2 * ((64 * (wgX * T + wgY) + r) * 64 + 2 * j) < 2 ^ 33 := by omega
      rw [hadm _ (notOut_of_inWin hsep hin0 (hp0 ▸ inWin_ofNat _ hx))]
      exact hQp _ j (by simp only; omega) (by simp only; omega)
    · intro kv r j hkv hr hj
      have := hrowK kv hkv
      have hx : 2 * ((64 * (wgX * T + kv) + r) * 64 + 2 * j) < 2 ^ 33 := by omega
      rw [hadm _ (notOut_of_inWin hsep hin1 (hp1 ▸ inWin_ofNat _ hx))]
      exact hKp _ j (by simp only; omega) (by simp only; omega)
    · intro d kv j hd hkv h1 h2
      have hdrow : (64 * wgX + d) * (64 * T) ≤ (64 * BH) * (64 * T) :=
        Nat.mul_le_mul_right _ (by omega)
      have hkvT : 64 * kv + 64 ≤ 64 * T := by omega
      have hx : 2 * ((64 * wgX + d) * (64 * T) + 2 * j) < 2 ^ 33 := by omega
      rw [hadm _ (notOut_of_inWin hsep hin2 (hp2 ▸ inWin_ofNat _ hx))]
      exact hVp _ j (by simp only; omega) (by simp only; omega)
    · exact (flash_wg_bounds4 hX hY bQK bVT bO).1
    · exact (flash_wg_bounds4 hX hY bQK bVT bO).2.1
    · exact (flash_wg_bounds4 hX hY bQK bVT bO).2.2.1
    · exact (flash_wg_bounds4 hX hY bQK bVT bO).2.2.2
  have haddr : ∀ (g : Fin (BH * T)) r c,
      (flashSchedule (ptrs 3) BH T).tileAddr g r c =
        ptrs 3 + BitVec.ofNat 64 (4 * ((64 * ((g.val % BH) * T + g.val / BH) + r) * 64 + c)) := by
    intro g r c
    simp only [TiledSchedule.tileAddr, flashSchedule, MatView.addrF32, Nat.mul_zero, Nat.zero_add]
  have hval : ∀ (g : Fin (BH * T)) r c, r < 64 →
      flashAttention Q K Vt (u32s 3) T ((flashSchedule (ptrs 3) BH T).TM *
        ((flashSchedule (ptrs 3) BH T).tile g).2 + r)
        ((flashSchedule (ptrs 3) BH T).TN * ((flashSchedule (ptrs 3) BH T).tile g).1 + c) =
      fa2FinalOut Q K Vt (u32s 3) (g.val % BH) (g.val / BH) T r c := by
    intro g r c hr
    obtain ⟨hX, hY⟩ := flash_wg_bounds g
    have hT : 0 < T := Nat.lt_of_le_of_lt (Nat.zero_le _) hY
    simp only [flashSchedule, flashAttention, Nat.mul_zero, Nat.zero_add]
    have e1 : ∀ X, (64 * X + r) / 64 = X := fun X => by omega
    have e2 : ∀ X, (64 * X + r) % 64 = r := fun X => by omega
    have e3 : ((g.val % BH) * T + g.val / BH) / T = g.val % BH := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hT, Nat.div_eq_of_lt hY, Nat.zero_add]
    have e4 : ((g.val % BH) * T + g.val / BH) % T = g.val / BH := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hY]
    rw [e1, e2, e3, e4]
  refine ⟨fun g stF hRun r c hr hc => ?_, fun g h hadm stF hRun a ha => ?_⟩
  · simp only [flashSchedule] at hr hc
    rw [haddr, hval g r c hr]
    exact (key g hbm₀ (fun _ _ => rfl) stF hRun).1 r c hr hc
  · refine (key g h hadm stF hRun).2 a (fun r c hr hc he => ha r c ?_ ?_ ?_)
    · simp only [flashSchedule]; exact hr
    · simp only [flashSchedule]; exact hc
    · rw [haddr]; exact he

/-- **Tensor-level soundness of FlashAttention-2**: one launch on `BH × T` workgroups computes
the multi-head attention output on the whole `64·BH·T × 64` tensor. -/
theorem flashAttn2Rdna3_tensor_sound (BH : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches flashAttn2Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (Q K Vt : MatBf16) (hIn : FlashTensorInputs ptrs u32s BH hbm₀ Q K Vt)
    (hsep : WindowsSeparated flashSpec kernarg 0)
    {gsF : InflightGridState (BH * (u32s 2).toNat) 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec flashAttn2Rdna3Verified.emitted
      (gridInit (vkLaunch flashAttn2Rdna3Verified 4 kernarg (wg2D BH)) hbm₀) gsF) :
    HoldsF32 gsF.hbm ⟨ptrs 3, 64 * (BH * (u32s 2).toNat), 64, 64⟩
        (flashAttention Q K Vt (u32s 3) (u32s 2).toNat) ∧
      (∀ a, ¬ footF32 ⟨ptrs 3, 64 * (BH * (u32s 2).toNat), 64, 64⟩ a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (flashSchedule (ptrs 3) BH (u32s 2).toNat)
    (flashSchedule_checks _ _ _ (by have := hIn.hBoundO; omega))
    flashAttn2Rdna3Verified
    (HKernel.cfgAsyncCheckG_gkernelInflightCheck flashAttn2Rdna3_cfgAsyncCheckG
      flashAttn2Rdna3_progInflightWf flashAttn2Rdna3_wgpTailCheck CrossCertsU.flashAttn2Rdna3_crossCheck)
    flashSpec flashAttn2Rdna3_ptrProv kernarg hsep hbm₀ _
    (flash_tileContract ptrs u32s kernarg hka BH hbm₀ Q K Vt hIn hsep) hC hExec

end OpLean.Tensor
