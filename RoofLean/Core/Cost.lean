/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import Mathlib.Basic.Real.Basic

/-!
# Hardware Cost Algebra and Roofline Model

Models multi-dimensional GPU hardware resource consumption (`HardwareCost`):
HBM read/write element counts, 128-byte coalesced memory transactions, shared memory bank-conflict
extra replays, FLOPs, barrier synchronization count, and parallel span.

Provides compositional sequential (`seq`), parallel (`par`), loop (`repeatN`), and grid (`parN`)
combinators together with algebraic laws and formal Roofline arithmetic intensity theorems.
-/

@[expose] public section

namespace RoofLean

/-- Multi-dimensional hardware cost record for a GPU kernel or tile operation. -/
@[ext]
structure HardwareCost where
  hbmReadElems : ℕ
  hbmWriteElems : ℕ
  hbmTransactions : ℕ
  smemExtraReplays : ℕ
  flops : ℕ
  syncBarriers : ℕ
  span : ℕ
  deriving Repr, DecidableEq, Inhabited

namespace HardwareCost

/-- Zero hardware cost (identity for sequential and parallel composition). -/
def zero : HardwareCost where
  hbmReadElems := 0
  hbmWriteElems := 0
  hbmTransactions := 0
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 0
  span := 0

/-- Sequential composition: all traffic, compute, replays, barriers, and span add. -/
def seq (c₁ c₂ : HardwareCost) : HardwareCost where
  hbmReadElems := c₁.hbmReadElems + c₂.hbmReadElems
  hbmWriteElems := c₁.hbmWriteElems + c₂.hbmWriteElems
  hbmTransactions := c₁.hbmTransactions + c₂.hbmTransactions
  smemExtraReplays := c₁.smemExtraReplays + c₂.smemExtraReplays
  flops := c₁.flops + c₂.flops
  syncBarriers := c₁.syncBarriers + c₂.syncBarriers
  span := c₁.span + c₂.span

instance : Add HardwareCost := ⟨seq⟩

/-- Parallel composition (e.g., independent warps or CTAs): work/traffic add, span/barriers take max. -/
def par (c₁ c₂ : HardwareCost) : HardwareCost where
  hbmReadElems := c₁.hbmReadElems + c₂.hbmReadElems
  hbmWriteElems := c₁.hbmWriteElems + c₂.hbmWriteElems
  hbmTransactions := c₁.hbmTransactions + c₂.hbmTransactions
  smemExtraReplays := c₁.smemExtraReplays + c₂.smemExtraReplays
  flops := c₁.flops + c₂.flops
  syncBarriers := max c₁.syncBarriers c₂.syncBarriers
  span := max c₁.span c₂.span

/-- Sequential repetition of a kernel block `k` times. -/
def repeatN (k : ℕ) (c : HardwareCost) : HardwareCost where
  hbmReadElems := k * c.hbmReadElems
  hbmWriteElems := k * c.hbmWriteElems
  hbmTransactions := k * c.hbmTransactions
  smemExtraReplays := k * c.smemExtraReplays
  flops := k * c.flops
  syncBarriers := k * c.syncBarriers
  span := k * c.span

/-- Parallel grid composition across `p` independent CTAs / workgroups. -/
def parN (p : ℕ) (c : HardwareCost) : HardwareCost where
  hbmReadElems := p * c.hbmReadElems
  hbmWriteElems := p * c.hbmWriteElems
  hbmTransactions := p * c.hbmTransactions
  smemExtraReplays := p * c.smemExtraReplays
  flops := p * c.flops
  syncBarriers := c.syncBarriers
  span := c.span

/-- Total HBM elements transferred (reads + writes). -/
def hbmTotalElems (c : HardwareCost) : ℕ :=
  c.hbmReadElems + c.hbmWriteElems

/-- Total HBM bytes transferred for elements of size `elemBytes`. -/
def hbmBytes (c : HardwareCost) (elemBytes : ℕ) : ℕ :=
  c.hbmTotalElems * elemBytes

@[simp]
lemma add_def (c₁ c₂ : HardwareCost) : c₁ + c₂ = seq c₁ c₂ := rfl

@[simp]
lemma seq_hbmReadElems (c₁ c₂ : HardwareCost) :
    (seq c₁ c₂).hbmReadElems = c₁.hbmReadElems + c₂.hbmReadElems := rfl

@[simp]
lemma seq_hbmWriteElems (c₁ c₂ : HardwareCost) :
    (seq c₁ c₂).hbmWriteElems = c₁.hbmWriteElems + c₂.hbmWriteElems := rfl

@[simp]
lemma seq_hbmTransactions (c₁ c₂ : HardwareCost) :
    (seq c₁ c₂).hbmTransactions = c₁.hbmTransactions + c₂.hbmTransactions := rfl

@[simp]
lemma seq_smemExtraReplays (c₁ c₂ : HardwareCost) :
    (seq c₁ c₂).smemExtraReplays = c₁.smemExtraReplays + c₂.smemExtraReplays := rfl

@[simp]
lemma seq_flops (c₁ c₂ : HardwareCost) :
    (seq c₁ c₂).flops = c₁.flops + c₂.flops := rfl

@[simp]
lemma seq_syncBarriers (c₁ c₂ : HardwareCost) :
    (seq c₁ c₂).syncBarriers = c₁.syncBarriers + c₂.syncBarriers := rfl

@[simp]
lemma seq_span (c₁ c₂ : HardwareCost) :
    (seq c₁ c₂).span = c₁.span + c₂.span := rfl

theorem seq_assoc (c₁ c₂ c₃ : HardwareCost) :
    seq (seq c₁ c₂) c₃ = seq c₁ (seq c₂ c₃) := by
  ext <;> simp [seq, Nat.add_assoc]

@[simp]
theorem zero_seq (c : HardwareCost) : seq zero c = c := by
  ext <;> simp [seq, zero]

@[simp]
theorem seq_zero (c : HardwareCost) : seq c zero = c := by
  ext <;> simp [seq, zero]

theorem par_comm (c₁ c₂ : HardwareCost) : par c₁ c₂ = par c₂ c₁ := by
  ext <;> simp [par, Nat.add_comm, Nat.max_comm]

theorem par_assoc (c₁ c₂ c₃ : HardwareCost) :
    par (par c₁ c₂) c₃ = par c₁ (par c₂ c₃) := by
  ext <;> simp [par, Nat.add_assoc, Nat.max_assoc]

@[simp]
theorem repeatN_hbmReadElems (k : ℕ) (c : HardwareCost) :
    (repeatN k c).hbmReadElems = k * c.hbmReadElems := rfl

@[simp]
theorem repeatN_hbmWriteElems (k : ℕ) (c : HardwareCost) :
    (repeatN k c).hbmWriteElems = k * c.hbmWriteElems := rfl

@[simp]
theorem parN_hbmReadElems (p : ℕ) (c : HardwareCost) :
    (parN p c).hbmReadElems = p * c.hbmReadElems := rfl

@[simp]
theorem parN_hbmWriteElems (p : ℕ) (c : HardwareCost) :
    (parN p c).hbmWriteElems = p * c.hbmWriteElems := rfl

@[simp]
theorem parN_span (p : ℕ) (c : HardwareCost) :
    (parN p c).span = c.span := rfl

theorem repeatN_zero_eq (c : HardwareCost) : repeatN 0 c = zero := by
  ext <;> simp [repeatN, zero]

theorem repeatN_succ (k : ℕ) (c : HardwareCost) :
    repeatN (k + 1) c = seq (repeatN k c) c := by
  ext <;> simp [repeatN, seq, Nat.add_mul]

end HardwareCost

/-- Roofline arithmetic intensity (FLOPs per HBM byte transferred). -/
noncomputable def arithmeticIntensity (c : HardwareCost) (elemBytes : ℕ) : ℝ :=
  (c.flops : ℝ) / (c.hbmBytes elemBytes : ℝ)

/-- Read-side Roofline arithmetic intensity (FLOPs per HBM read byte). -/
noncomputable def readArithmeticIntensity (c : HardwareCost) (elemBytes : ℕ) : ℝ :=
  (c.flops : ℝ) / (((c.hbmReadElems * elemBytes : ℕ) : ℝ))

-- Hardware architectural constants for NVIDIA Hopper (H100 SXM5).
namespace H100Specs

def h100FP16RidgePoint : ℕ := 295
def h100FP8RidgePoint : ℕ := 590
def warpSize : ℕ := 32
def smemBanks : ℕ := 32
def sectorBytes : ℕ := 128

end H100Specs

/-- Reducing total HBM traffic by exact factor `B > 0` while preserving FLOPs multiplies
Roofline arithmetic intensity by exact factor `B`. -/
theorem arithmeticIntensity_scale_hbm
    (c₁ c₂ : HardwareCost) (eb B : ℕ)
    (_heb : 0 < eb) (hB : 0 < B) (_htot : 0 < c₂.hbmTotalElems)
    (hflops : c₁.flops = c₂.flops)
    (hhbm : c₂.hbmTotalElems * B = c₁.hbmTotalElems) :
    arithmeticIntensity c₂ eb = (B : ℝ) * arithmeticIntensity c₁ eb := by
  unfold arithmeticIntensity HardwareCost.hbmBytes
  have hB_pos : (0 : ℝ) < (B : ℝ) := Nat.cast_pos.mpr hB
  have hB_ne : (B : ℝ) ≠ 0 := ne_of_gt hB_pos
  have h1 : (c₁.hbmTotalElems * eb : ℕ) = c₂.hbmTotalElems * B * eb := by
    rw [hhbm]
  rw [h1, hflops]
  push_cast
  calc
    (c₂.flops : ℝ) / ((c₂.hbmTotalElems : ℝ) * (eb : ℝ))
      = ((B : ℝ) * (c₂.flops : ℝ)) / ((B : ℝ) * ((c₂.hbmTotalElems : ℝ) * (eb : ℝ))) := by
        rw [mul_div_mul_left _ _ hB_ne]
    _ = (B : ℝ) * ((c₂.flops : ℝ) / ((c₂.hbmTotalElems : ℝ) * (B : ℝ) * (eb : ℝ))) := by
        rw [mul_div_assoc]
        congr 1
        rw [mul_left_comm, ← mul_assoc]

/-- Reducing HBM read elements by exact factor `B > 0` while preserving FLOPs multiplies
read-side arithmetic intensity by exact factor `B`. -/
theorem readArithmeticIntensity_scale_hbm
    (c₁ c₂ : HardwareCost) (eb B : ℕ)
    (_heb : 0 < eb) (hB : 0 < B) (_hread : 0 < c₂.hbmReadElems)
    (hflops : c₁.flops = c₂.flops)
    (hhbm : c₂.hbmReadElems * B = c₁.hbmReadElems) :
    readArithmeticIntensity c₂ eb = (B : ℝ) * readArithmeticIntensity c₁ eb := by
  unfold readArithmeticIntensity
  have hB_pos : (0 : ℝ) < (B : ℝ) := Nat.cast_pos.mpr hB
  have hB_ne : (B : ℝ) ≠ 0 := ne_of_gt hB_pos
  have h1 : (c₁.hbmReadElems * eb : ℕ) = c₂.hbmReadElems * B * eb := by
    rw [hhbm]
  rw [h1, hflops]
  push_cast
  calc
    (c₂.flops : ℝ) / ((c₂.hbmReadElems : ℝ) * (eb : ℝ))
      = ((B : ℝ) * (c₂.flops : ℝ)) / ((B : ℝ) * ((c₂.hbmReadElems : ℝ) * (eb : ℝ))) := by
        rw [mul_div_mul_left _ _ hB_ne]
    _ = (B : ℝ) * ((c₂.flops : ℝ) / ((c₂.hbmReadElems : ℝ) * (B : ℝ) * (eb : ℝ))) := by
        rw [mul_div_assoc]
        congr 1
        rw [mul_left_comm, ← mul_assoc]

end RoofLean
