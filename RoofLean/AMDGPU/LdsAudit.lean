/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.Cdna3
public import Mathlib.Algebra.BigOperators.Fin

/-!
# AMD CDNA3 (`gfx942`) Multi-Width LDS Bank-Conflict & Swizzle Audit

Models AMD CDNA3 32-bank Local Data Share (LDS) serialization across instruction widths:
* **`b32`** (`ds_read_b32`/`ds_write_b32`): 2 phases of 32 lanes × 1 bank (`ldsReplaysWave64_b32`).
* **`b64`** (`ds_read_b64`/`ds_write_b64`): 4 phases of 16 lanes × 2 consecutive banks (`ldsReplaysWave64_b64`).
* **`b128`** (`ds_read_b128`/`ds_write_b128`): 8 phases of 8 lanes × 4 consecutive banks (`ldsReplaysWave64_b128`).

Proves parametric conflict-freedom of XOR-swizzled `b128`/`b64` layouts and `+1` dword padding,
plus the exact 56-replay (8-way × 8-phase) bank-conflict penalty for unswizzled 128B-stride `ds_read_b128`.
-/

@[expose] public section

namespace RoofLean.AMDGPU

private lemma xor_lt_8 {a b : ℕ} (ha : a < 8) (hb : b < 8) : a ^^^ b < 8 :=
  Nat.xor_lt_two_pow (n := 3) ha hb

private lemma xor_lt_16 {a b : ℕ} (ha : a < 16) (hb : b < 16) : a ^^^ b < 16 :=
  Nat.xor_lt_two_pow (n := 4) ha hb

private lemma xor_cancel_right {a b c : ℕ} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

private lemma xor_cancel_left {a b c : ℕ} (h : c ^^^ a = c ^^^ b) : a = b := by
  rw [Nat.xor_comm c a, Nat.xor_comm c b] at h
  exact xor_cancel_right h

/-! ## Multi-Width Wave64 LDS Bank Serialization Model -/

/-- `b32` wave64 LDS replay count (2 half-wavefront phases of 32 lanes). -/
def ldsReplaysWave64_b32 (addrs : Fin 64 → ℕ) : ℕ :=
  ldsReplaysWave64 addrs

/-- Effective 32-bank map for phase `phase ∈ 0..3` of a `ds_*_b64` wave64 access
(16 lanes per phase × 2 consecutive 4-byte dwords). -/
def ldsPhaseBanks64 (addrs : Fin 64 → ℕ) (phase : Fin 4) (j : Fin 32) : Fin 32 :=
  bankOf (addrs ⟨phase.val * 16 + j.val / 2, by omega⟩ + j.val % 2)

/-- Total extra hardware LDS replay cycles for a wave64 `b64` instruction across all 4 phases. -/
def ldsReplaysWave64_b64 (addrs : Fin 64 → ℕ) : ℕ :=
  ∑ p : Fin 4, extraReplaysOf (ldsPhaseBanks64 addrs p)

/-- Effective 32-bank map for phase `phase ∈ 0..7` of a `ds_*_b128` wave64 access
(8 lanes per phase × 4 consecutive 4-byte dwords). -/
def ldsPhaseBanks128 (addrs : Fin 64 → ℕ) (phase : Fin 8) (j : Fin 32) : Fin 32 :=
  bankOf (addrs ⟨phase.val * 8 + j.val / 4, by omega⟩ + j.val % 4)

/-- Total extra hardware LDS replay cycles for a wave64 `b128` instruction across all 8 phases. -/
def ldsReplaysWave64_b128 (addrs : Fin 64 → ℕ) : ℕ :=
  ∑ p : Fin 8, extraReplaysOf (ldsPhaseBanks128 addrs p)

/-! ## Swizzled & Padded Multi-Width LDS Tile Addressers -/

/-- XOR-swizzled 8×8 tile of 128-bit (`b128`, 4-dword) elements in 32-dword rows. -/
def swizzledB128Addr (row col : Fin 8) : ℕ :=
  row.val * 32 + (col.val ^^^ row.val) * 4

/-- XOR-swizzled 16×16 tile of 64-bit (`b64`, 2-dword) elements in 32-dword rows. -/
def swizzledB64Addr (row col : Fin 16) : ℕ :=
  row.val * 32 + (col.val ^^^ row.val) * 2

/-- `+1` dword padded 32×32 tile of 32-bit elements (`stride = 33`). -/
def paddedB32Addr (row col : Fin 32) : ℕ :=
  paddedSmemAddr row col

/-! ## Certified Multi-Width Conflict-Freedom & Naive Conflict Theorems -/

/-- Across ALL 8 hardware phases of wave64 `ds_read_b128` / `ds_write_b128`, XOR-swizzled 8×8 tiles
incur **0** LDS bank conflicts along both rows and columns. -/
theorem cdna3_lds_b128_swizzle_conflict_free (rowFn colFn : Fin 8 → Fin 8) :
    ldsReplaysWave64_b128 (fun l : Fin 64 =>
      swizzledB128Addr (rowFn ⟨l.val / 8, by omega⟩) ⟨l.val % 8, by omega⟩) = 0 ∧
    ldsReplaysWave64_b128 (fun l : Fin 64 =>
      swizzledB128Addr ⟨l.val % 8, by omega⟩ (colFn ⟨l.val / 8, by omega⟩)) = 0 := by
  constructor
  · unfold ldsReplaysWave64_b128
    have hp : ∀ p : Fin 8, extraReplaysOf (ldsPhaseBanks128 (fun l : Fin 64 =>
        swizzledB128Addr (rowFn ⟨l.val / 8, by omega⟩) ⟨l.val % 8, by omega⟩) p) = 0 := by
      intro p
      apply conflictFree_extraReplays_zero
      intro j₁ j₂ h
      have hv := congrArg Fin.val h
      unfold ldsPhaseBanks128 bankOf swizzledB128Addr at hv
      dsimp only at hv
      have hp8 : p.val < 8 := p.isLt
      have hj₁ : j₁.val < 32 := j₁.isLt
      have hj₂ : j₂.val < 32 := j₂.isLt
      have hdiv₁ : (p.val * 8 + j₁.val / 4) / 8 = p.val := by omega
      have hdiv₂ : (p.val * 8 + j₂.val / 4) / 8 = p.val := by omega
      have hmod₁ : (p.val * 8 + j₁.val / 4) % 8 = j₁.val / 4 := by omega
      have hmod₂ : (p.val * 8 + j₂.val / 4) % 8 = j₂.val / 4 := by omega
      simp only [hdiv₁, hdiv₂, hmod₁, hmod₂] at hv
      set r := (rowFn p).val
      have hr8 : r < 8 := (rowFn p).isLt
      have hx₁ : j₁.val / 4 ^^^ r < 8 := xor_lt_8 (by omega) hr8
      have hx₂ : j₂.val / 4 ^^^ r < 8 := xor_lt_8 (by omega) hr8
      have hq : j₁.val / 4 ^^^ r = j₂.val / 4 ^^^ r ∧ j₁.val % 4 = j₂.val % 4 := by omega
      have hlane : j₁.val / 4 = j₂.val / 4 := xor_cancel_right hq.1
      ext
      omega
    simp [hp]
  · unfold ldsReplaysWave64_b128
    have hp : ∀ p : Fin 8, extraReplaysOf (ldsPhaseBanks128 (fun l : Fin 64 =>
        swizzledB128Addr ⟨l.val % 8, by omega⟩ (colFn ⟨l.val / 8, by omega⟩)) p) = 0 := by
      intro p
      apply conflictFree_extraReplays_zero
      intro j₁ j₂ h
      have hv := congrArg Fin.val h
      unfold ldsPhaseBanks128 bankOf swizzledB128Addr at hv
      dsimp only at hv
      have hp8 : p.val < 8 := p.isLt
      have hj₁ : j₁.val < 32 := j₁.isLt
      have hj₂ : j₂.val < 32 := j₂.isLt
      have hdiv₁ : (p.val * 8 + j₁.val / 4) / 8 = p.val := by omega
      have hdiv₂ : (p.val * 8 + j₂.val / 4) / 8 = p.val := by omega
      have hmod₁ : (p.val * 8 + j₁.val / 4) % 8 = j₁.val / 4 := by omega
      have hmod₂ : (p.val * 8 + j₂.val / 4) % 8 = j₂.val / 4 := by omega
      simp only [hdiv₁, hdiv₂, hmod₁, hmod₂] at hv
      set c := (colFn p).val
      have hc8 : c < 8 := (colFn p).isLt
      have hx₁ : c ^^^ j₁.val / 4 < 8 := xor_lt_8 hc8 (by omega)
      have hx₂ : c ^^^ j₂.val / 4 < 8 := xor_lt_8 hc8 (by omega)
      have hq : c ^^^ j₁.val / 4 = c ^^^ j₂.val / 4 ∧ j₁.val % 4 = j₂.val % 4 := by omega
      have hlane : j₁.val / 4 = j₂.val / 4 := xor_cancel_left hq.1
      ext
      omega
    simp [hp]

/-- Across ALL 4 hardware phases of wave64 `ds_read_b64` / `ds_write_b64`, XOR-swizzled 16×16 tiles
incur **0** LDS bank conflicts along both rows and columns. -/
theorem cdna3_lds_b64_swizzle_conflict_free (rowFn colFn : Fin 4 → Fin 16) :
    ldsReplaysWave64_b64 (fun l : Fin 64 =>
      swizzledB64Addr (rowFn ⟨l.val / 16, by omega⟩) ⟨l.val % 16, by omega⟩) = 0 ∧
    ldsReplaysWave64_b64 (fun l : Fin 64 =>
      swizzledB64Addr ⟨l.val % 16, by omega⟩ (colFn ⟨l.val / 16, by omega⟩)) = 0 := by
  constructor
  · unfold ldsReplaysWave64_b64
    have hp : ∀ p : Fin 4, extraReplaysOf (ldsPhaseBanks64 (fun l : Fin 64 =>
        swizzledB64Addr (rowFn ⟨l.val / 16, by omega⟩) ⟨l.val % 16, by omega⟩) p) = 0 := by
      intro p
      apply conflictFree_extraReplays_zero
      intro j₁ j₂ h
      have hv := congrArg Fin.val h
      unfold ldsPhaseBanks64 bankOf swizzledB64Addr at hv
      dsimp only at hv
      have hp4 : p.val < 4 := p.isLt
      have hj₁ : j₁.val < 32 := j₁.isLt
      have hj₂ : j₂.val < 32 := j₂.isLt
      have hdiv₁ : (p.val * 16 + j₁.val / 2) / 16 = p.val := by omega
      have hdiv₂ : (p.val * 16 + j₂.val / 2) / 16 = p.val := by omega
      have hmod₁ : (p.val * 16 + j₁.val / 2) % 16 = j₁.val / 2 := by omega
      have hmod₂ : (p.val * 16 + j₂.val / 2) % 16 = j₂.val / 2 := by omega
      simp only [hdiv₁, hdiv₂, hmod₁, hmod₂] at hv
      set r := (rowFn p).val
      have hr16 : r < 16 := (rowFn p).isLt
      have hx₁ : j₁.val / 2 ^^^ r < 16 := xor_lt_16 (by omega) hr16
      have hx₂ : j₂.val / 2 ^^^ r < 16 := xor_lt_16 (by omega) hr16
      have hq : j₁.val / 2 ^^^ r = j₂.val / 2 ^^^ r ∧ j₁.val % 2 = j₂.val % 2 := by omega
      have hlane : j₁.val / 2 = j₂.val / 2 := xor_cancel_right hq.1
      ext
      omega
    simp [hp]
  · unfold ldsReplaysWave64_b64
    have hp : ∀ p : Fin 4, extraReplaysOf (ldsPhaseBanks64 (fun l : Fin 64 =>
        swizzledB64Addr ⟨l.val % 16, by omega⟩ (colFn ⟨l.val / 16, by omega⟩)) p) = 0 := by
      intro p
      apply conflictFree_extraReplays_zero
      intro j₁ j₂ h
      have hv := congrArg Fin.val h
      unfold ldsPhaseBanks64 bankOf swizzledB64Addr at hv
      dsimp only at hv
      have hp4 : p.val < 4 := p.isLt
      have hj₁ : j₁.val < 32 := j₁.isLt
      have hj₂ : j₂.val < 32 := j₂.isLt
      have hdiv₁ : (p.val * 16 + j₁.val / 2) / 16 = p.val := by omega
      have hdiv₂ : (p.val * 16 + j₂.val / 2) / 16 = p.val := by omega
      have hmod₁ : (p.val * 16 + j₁.val / 2) % 16 = j₁.val / 2 := by omega
      have hmod₂ : (p.val * 16 + j₂.val / 2) % 16 = j₂.val / 2 := by omega
      simp only [hdiv₁, hdiv₂, hmod₁, hmod₂] at hv
      set c := (colFn p).val
      have hc16 : c < 16 := (colFn p).isLt
      have hx₁ : c ^^^ j₁.val / 2 < 16 := xor_lt_16 hc16 (by omega)
      have hx₂ : c ^^^ j₂.val / 2 < 16 := xor_lt_16 hc16 (by omega)
      have hq : c ^^^ j₁.val / 2 = c ^^^ j₂.val / 2 ∧ j₁.val % 2 = j₂.val % 2 := by omega
      have hlane : j₁.val / 2 = j₂.val / 2 := xor_cancel_left hq.1
      ext
      omega
    simp [hp]

/-- `+1` dword padding (`stride = 33`) eliminates bank conflicts across both 32-lane phases of a
wave64 `ds_read_b32` / `ds_write_b32` instruction along both rows and columns. -/
theorem cdna3_lds_padded_b32_conflict_free (row0 row1 col0 col1 : Fin 32) :
    ldsReplaysWave64_b32 (fun l : Fin 64 =>
      if h : l.val < 32 then paddedB32Addr row0 ⟨l.val, h⟩
      else paddedB32Addr row1 ⟨l.val - 32, by omega⟩) = 0 ∧
    ldsReplaysWave64_b32 (fun l : Fin 64 =>
      if h : l.val < 32 then paddedB32Addr ⟨l.val, h⟩ col0
      else paddedB32Addr ⟨l.val - 32, by omega⟩ col1) = 0 := by
  constructor
  · unfold ldsReplaysWave64_b32 ldsReplaysWave64 paddedB32Addr
    have h0 :
        (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val, by omega⟩ : Fin 64).val < 32 then
            paddedSmemAddr row0 ⟨(⟨l.val, by omega⟩ : Fin 64).val, h⟩
          else paddedSmemAddr row1 ⟨(⟨l.val, by omega⟩ : Fin 64).val - 32, by omega⟩)) =
        (fun l : Fin 32 => bankOf (paddedSmemAddr row0 l)) := by
      funext l
      have hl := l.isLt
      simp only [hl, ↓reduceDIte, Fin.eta]
    have h1 :
        (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val + 32, by omega⟩ : Fin 64).val < 32 then
            paddedSmemAddr row0 ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val, h⟩
          else paddedSmemAddr row1 ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val - 32, by omega⟩)) =
        (fun l : Fin 32 => bankOf (paddedSmemAddr row1 l)) := by
      funext l
      have hge : ¬ l.val + 32 < 32 := by omega
      simp only [hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
    dsimp only
    rw [h0, h1, padded33_row_extraReplays row0, padded33_row_extraReplays row1]
  · unfold ldsReplaysWave64_b32 ldsReplaysWave64 paddedB32Addr
    have h0 :
        (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val, by omega⟩ : Fin 64).val < 32 then
            paddedSmemAddr ⟨(⟨l.val, by omega⟩ : Fin 64).val, h⟩ col0
          else paddedSmemAddr ⟨(⟨l.val, by omega⟩ : Fin 64).val - 32, by omega⟩ col1)) =
        (fun l : Fin 32 => bankOf (paddedSmemAddr l col0)) := by
      funext l
      have hl := l.isLt
      simp only [hl, ↓reduceDIte, Fin.eta]
    have h1 :
        (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val + 32, by omega⟩ : Fin 64).val < 32 then
            paddedSmemAddr ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val, h⟩ col0
          else paddedSmemAddr ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val - 32, by omega⟩ col1)) =
        (fun l : Fin 32 => bankOf (paddedSmemAddr l col1)) := by
      funext l
      have hge : ¬ l.val + 32 < 32 := by omega
      simp only [hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
    dsimp only
    rw [h0, h1, padded33_col_extraReplays col0, padded33_col_extraReplays col1]

private def naiveMod4Banks (j : Fin 32) : Fin 32 :=
  ⟨j.val % 4, by omega⟩

private lemma naive_mod4_extraReplays : extraReplaysOf naiveMod4Banks = 7 := by
  decide

/-- Unswizzled 128-byte column stride (`lane * 32` dwords) on wave64 `ds_read_b128` triggers an
8-way bank conflict in all 8 hardware phases, costing `8 × 7 = 56` extra LDS replay cycles. -/
theorem cdna3_lds_b128_naive_stride32_conflict :
    ldsReplaysWave64_b128 (fun l : Fin 64 => l.val * 32) = 56 := by
  unfold ldsReplaysWave64_b128
  have hphase : ∀ p : Fin 8,
      ldsPhaseBanks128 (fun l : Fin 64 => l.val * 32) p = naiveMod4Banks := by
    intro p
    funext j
    ext
    unfold ldsPhaseBanks128 bankOf naiveMod4Banks
    dsimp only
    have hj := j.isLt
    omega
  simp [hphase, naive_mod4_extraReplays]

end RoofLean.AMDGPU
