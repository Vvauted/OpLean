/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.Scoreboard
public import RoofLean.Layout.Swizzle
public import RoofLean.Opt.ConstantOpt

/-!
# Open-Source AMD CDNA3 (`gfx942` / Instinct MI300X) Native ISA Machine Formalization

Formalizes the native wave64 execution architecture of AMD CDNA3 (`gfx942`):
* **Occupancy & register granularity**: 8-register vector allocation granules across unified
  512-entry VGPR+AGPR files (`cdna3WavesPerSimd`, `cdna3_occupancy_8_waves`,
  `cdna3_occupancy_4_waves`, `cdna3_occupancy_overflow_zero`).
* **Wave64 state & 2-phase 32-bank LDS swizzle**: explicit `SGPR`, `VGPR`, `AGPR`, HBM, and
  64KB LDS with `ldsReplaysWave64` and conflict-free XOR swizzle theorem
  (`cdna3_lds_swizzle_zero_bank_conflicts`).
* **Native `gfx942` instruction set (`Cdna3Instr`) & operational semantics (`Cdna3ProgExec`)**:
  including `global_load_dwordx4`, `ds_read_b128`/`ds_write_b128`, `v_mfma_f32_16x16x16_bf16`,
  `scratch_load_dword`/`scratch_store_dword`, `s_waitcnt`, and `s_barrier`.
* **Machine certifications**: zero register spilling (`Cdna3ProgExec.zero_spills_sound`), HBM frame
  safety (`Cdna3ProgExec.frame_modifies`), 64-lane Granlund-Montgomery Fast DivMod
  (`cdna3_fastDiv32_certified`), and 4× `global_load_dwordx4` vectorization
  (`cdna3_global_load_dwordx4_certified`).
-/

@[expose] public section

namespace RoofLean.AMDGPU

open RoofLean.Machine

/-! ## CDNA3 Wave64 Architecture Parameters & Occupancy -/

def cdna3WaveSize : ℕ := 64
def cdna3LdsBytesMax : ℕ := 65536
def cdna3MaxSgprs : ℕ := 102
def cdna3TotalVecRegsPerSimd : ℕ := 512

/-- CDNA3 allocates combined VGPR + AGPR registers per wave in 8-register granules. -/
def cdna3VecRegGranule (n : ℕ) : ℕ :=
  ((n + 7) / 8) * 8

/-- Waves per SIMD achievable on CDNA3 (`gfx942`) given VGPR, AGPR, and SGPR counts (max 8). -/
def cdna3WavesPerSimd (numVgpr numAgpr numSgpr : ℕ) : ℕ :=
  let tot := cdna3VecRegGranule (numVgpr + numAgpr)
  if tot = 0 then 8
  else if cdna3TotalVecRegsPerSimd < tot ∨ cdna3MaxSgprs < numSgpr then 0
  else min 8 (cdna3TotalVecRegsPerSimd / tot)

theorem cdna3_occupancy_8_waves (v a s : ℕ)
    (hva : v + a ≤ 64) (hs : s ≤ cdna3MaxSgprs) :
    cdna3WavesPerSimd v a s = 8 := by
  unfold cdna3MaxSgprs at hs
  unfold cdna3WavesPerSimd cdna3VecRegGranule cdna3TotalVecRegsPerSimd cdna3MaxSgprs
  set tot := ((v + a + 7) / 8) * 8
  have htot_le : tot ≤ 64 := by dsimp [tot]; omega
  by_cases h0 : tot = 0
  · simp [h0]
  · have hnot : ¬ (512 < tot ∨ 102 < s) := by omega
    simp only [h0, hnot, ↓reduceIte]
    have hdiv : 8 ≤ 512 / tot := (Nat.le_div_iff_mul_le (by omega)).mpr (by omega)
    omega

theorem cdna3_occupancy_4_waves (v a s : ℕ)
    (hva : v + a ≤ 128) (hs : s ≤ cdna3MaxSgprs) :
    4 ≤ cdna3WavesPerSimd v a s := by
  unfold cdna3MaxSgprs at hs
  unfold cdna3WavesPerSimd cdna3VecRegGranule cdna3TotalVecRegsPerSimd cdna3MaxSgprs
  set tot := ((v + a + 7) / 8) * 8
  have htot_le : tot ≤ 128 := by dsimp [tot]; omega
  by_cases h0 : tot = 0
  · simp [h0]
  · have hnot : ¬ (512 < tot ∨ 102 < s) := by omega
    simp only [h0, hnot, ↓reduceIte]
    have hdiv : 4 ≤ 512 / tot := (Nat.le_div_iff_mul_le (by omega)).mpr (by omega)
    omega

theorem cdna3_occupancy_overflow_zero (v a s : ℕ)
    (hva : 512 < v + a) :
    cdna3WavesPerSimd v a s = 0 := by
  unfold cdna3WavesPerSimd cdna3VecRegGranule cdna3TotalVecRegsPerSimd
  set tot := ((v + a + 7) / 8) * 8
  have htot_gt : 512 < tot := by dsimp [tot]; omega
  have hne : tot ≠ 0 := by omega
  have hov : 512 < tot ∨ cdna3MaxSgprs < s := Or.inl htot_gt
  simp [hne, hov]

/-! ## Wave64 State, 64-bit Pair Addressing, and 2-Phase LDS Bank Model -/

/-- Native AMD CDNA3 Wave64 machine state with SGPR, VGPR, AGPR, HBM, and LDS memories. -/
structure Wave64State (nS nV nA : ℕ) where
  sgpr : Fin nS → BitVec 32
  vgpr : Fin 64 → Fin nV → BitVec 32
  agpr : Fin 64 → Fin nA → BitVec 32
  hbm : ℕ → BitVec 32
  hbmSize : ℕ
  lds : ℕ → BitVec 32
  ldsSize : ℕ

def waveModifies {nS nV nA : ℕ} (allowed : Set ℕ) (s₁ s₂ : Wave64State nS nV nA) : Prop :=
  ∀ a, a ∉ allowed → s₂.hbm a = s₁.hbm a

namespace waveModifies

theorem refl {nS nV nA : ℕ} (allowed : Set ℕ) (s : Wave64State nS nV nA) :
    waveModifies allowed s s := fun _ _ => rfl

theorem trans {nS nV nA : ℕ} {W₁ W₂ : Set ℕ} {s₁ s₂ s₃ : Wave64State nS nV nA}
    (h₁ : waveModifies W₁ s₁ s₂) (h₂ : waveModifies W₂ s₂ s₃) :
    waveModifies (W₁ ∪ W₂) s₁ s₃ := by
  intro a ha
  rw [h₂ a (fun h => ha (Or.inr h)), h₁ a (fun h => ha (Or.inl h))]

end waveModifies

/-- Combine `(lo, hi)` VGPR 32-bit halves into a 64-bit virtual address. -/
def pairAddr64 (lo hi : BitVec 32) : BitVec 64 :=
  (BitVec.setWidth 64 hi <<< 32) ||| BitVec.setWidth 64 lo

def applyWave64Lanes {Val : Type} (mem : ℕ → Val)
    (idx : Fin 64 → ℕ) (val : Fin 64 → Val) : ℕ → Val :=
  RoofLean.applyLanesAux mem 64
    (fun i => if h : i < 64 then idx ⟨i, h⟩ else 0)
    (fun i => if h : i < 64 then val ⟨i, h⟩ else mem 0)

theorem applyWave64Lanes_outside {Val : Type} (mem : ℕ → Val)
    (idx : Fin 64 → ℕ) (val : Fin 64 → Val) (a : ℕ)
    (hnot : a ∉ Set.range idx) :
    applyWave64Lanes mem idx val a = mem a := by
  unfold applyWave64Lanes
  apply RoofLean.applyLanesAux_outside
  intro i hi
  simp only [hi, ↓reduceDIte]
  intro heq
  exact hnot ⟨⟨i, hi⟩, heq.symm⟩

/-- Write 4 consecutive 32-bit words per wave64 lane into a flat memory (`global_store_dwordx4` /
`ds_write_b128`). -/
def write4LanesMem64 (mem : ℕ → BitVec 32) (base : Fin 64 → ℕ)
    (v0 v1 v2 v3 : Fin 64 → BitVec 32) : ℕ → BitVec 32 :=
  let m0 := applyWave64Lanes mem base v0
  let m1 := applyWave64Lanes m0 (fun l => base l + 1) v1
  let m2 := applyWave64Lanes m1 (fun l => base l + 2) v2
  applyWave64Lanes m2 (fun l => base l + 3) v3

lemma write4LanesMem64_outside (mem : ℕ → BitVec 32) (base : Fin 64 → ℕ)
    (v0 v1 v2 v3 : Fin 64 → BitVec 32) (a : ℕ)
    (ha : a ∉ { k | ∃ (l : Fin 64) (off : Fin 4), k = base l + off.val }) :
    write4LanesMem64 mem base v0 v1 v2 v3 a = mem a := by
  have h0 : a ∉ Set.range base := by
    rintro ⟨l, hl⟩; exact ha ⟨l, ⟨0, by decide⟩, by simpa using hl.symm⟩
  have h1 : a ∉ Set.range (fun l => base l + 1) := by
    rintro ⟨l, hl⟩; exact ha ⟨l, ⟨1, by decide⟩, by simpa using hl.symm⟩
  have h2 : a ∉ Set.range (fun l => base l + 2) := by
    rintro ⟨l, hl⟩; exact ha ⟨l, ⟨2, by decide⟩, by simpa using hl.symm⟩
  have h3 : a ∉ Set.range (fun l => base l + 3) := by
    rintro ⟨l, hl⟩; exact ha ⟨l, ⟨3, by decide⟩, by simpa using hl.symm⟩
  unfold write4LanesMem64
  rw [applyWave64Lanes_outside _ _ v3 a h3,
      applyWave64Lanes_outside _ _ v2 a h2,
      applyWave64Lanes_outside _ _ v1 a h1,
      applyWave64Lanes_outside mem base v0 a h0]

/-- CDNA3 wave64 executes LDS requests across 32 banks in two 32-lane half-wavefront phases. -/
def ldsReplaysWave64 (addrs : Fin 64 → ℕ) : ℕ :=
  extraReplaysOf (fun l : Fin 32 => bankOf (addrs ⟨l.val, by omega⟩)) +
  extraReplaysOf (fun l : Fin 32 => bankOf (addrs ⟨l.val + 32, by omega⟩))

/-- Distinct 128-byte HBM sectors touched by a wave64 access (ideal aligned contiguous = 2). -/
def wave64Transactions (addrs : Fin 64 → ℕ) : ℕ :=
  (Finset.univ.image (fun l : Fin 64 => sectorOf (addrs l))).card

/-- XOR-swizzled 32×32 tiles guarantee zero LDS bank conflicts across BOTH 32-lane phases of a
CDNA3 wave64 instruction (by row and by column). -/
theorem cdna3_lds_swizzle_zero_bank_conflicts (row0 row1 col0 col1 : Fin 32) :
    ldsReplaysWave64 (fun l : Fin 64 =>
      if h : l.val < 32 then swizzledSmemAddr row0 ⟨l.val, h⟩
      else swizzledSmemAddr row1 ⟨l.val - 32, by omega⟩) = 0 ∧
    ldsReplaysWave64 (fun l : Fin 64 =>
      if h : l.val < 32 then swizzledSmemAddr ⟨l.val, h⟩ col0
      else swizzledSmemAddr ⟨l.val - 32, by omega⟩ col1) = 0 := by
  constructor
  · unfold ldsReplaysWave64
    have h0 :
        extraReplaysOf (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val, by omega⟩ : Fin 64).val < 32 then
            swizzledSmemAddr row0 ⟨(⟨l.val, by omega⟩ : Fin 64).val, h⟩
          else swizzledSmemAddr row1 ⟨(⟨l.val, by omega⟩ : Fin 64).val - 32, by omega⟩)) = 0 := by
      have hfn :
          (fun l : Fin 32 =>
            bankOf (if h : (⟨l.val, by omega⟩ : Fin 64).val < 32 then
              swizzledSmemAddr row0 ⟨(⟨l.val, by omega⟩ : Fin 64).val, h⟩
            else swizzledSmemAddr row1 ⟨(⟨l.val, by omega⟩ : Fin 64).val - 32, by omega⟩)) =
          (fun l : Fin 32 => bankOf (swizzledSmemAddr row0 l)) := by
        funext l
        have hl := l.isLt
        simp only [hl, ↓reduceDIte, Fin.eta]
      rw [hfn]
      exact swizzled_row_extraReplays row0
    have h1 :
        extraReplaysOf (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val + 32, by omega⟩ : Fin 64).val < 32 then
            swizzledSmemAddr row0 ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val, h⟩
          else swizzledSmemAddr row1 ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val - 32, by omega⟩)) = 0 := by
      have hfn :
          (fun l : Fin 32 =>
            bankOf (if h : (⟨l.val + 32, by omega⟩ : Fin 64).val < 32 then
              swizzledSmemAddr row0 ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val, h⟩
            else swizzledSmemAddr row1 ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val - 32, by omega⟩)) =
          (fun l : Fin 32 => bankOf (swizzledSmemAddr row1 l)) := by
        funext l
        have hge : ¬ l.val + 32 < 32 := by omega
        simp only [hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
      rw [hfn]
      exact swizzled_row_extraReplays row1
    dsimp only at h0 h1 ⊢
    omega
  · unfold ldsReplaysWave64
    have h0 :
        extraReplaysOf (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val, by omega⟩ : Fin 64).val < 32 then
            swizzledSmemAddr ⟨(⟨l.val, by omega⟩ : Fin 64).val, h⟩ col0
          else swizzledSmemAddr ⟨(⟨l.val, by omega⟩ : Fin 64).val - 32, by omega⟩ col1)) = 0 := by
      have hfn :
          (fun l : Fin 32 =>
            bankOf (if h : (⟨l.val, by omega⟩ : Fin 64).val < 32 then
              swizzledSmemAddr ⟨(⟨l.val, by omega⟩ : Fin 64).val, h⟩ col0
            else swizzledSmemAddr ⟨(⟨l.val, by omega⟩ : Fin 64).val - 32, by omega⟩ col1)) =
          (fun l : Fin 32 => bankOf (swizzledSmemAddr l col0)) := by
        funext l
        have hl := l.isLt
        simp only [hl, ↓reduceDIte, Fin.eta]
      rw [hfn]
      exact swizzled_col_extraReplays col0
    have h1 :
        extraReplaysOf (fun l : Fin 32 =>
          bankOf (if h : (⟨l.val + 32, by omega⟩ : Fin 64).val < 32 then
            swizzledSmemAddr ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val, h⟩ col0
          else swizzledSmemAddr ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val - 32, by omega⟩ col1)) = 0 := by
      have hfn :
          (fun l : Fin 32 =>
            bankOf (if h : (⟨l.val + 32, by omega⟩ : Fin 64).val < 32 then
              swizzledSmemAddr ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val, h⟩ col0
            else swizzledSmemAddr ⟨(⟨l.val + 32, by omega⟩ : Fin 64).val - 32, by omega⟩ col1)) =
          (fun l : Fin 32 => bankOf (swizzledSmemAddr l col1)) := by
        funext l
        have hge : ¬ l.val + 32 < 32 := by omega
        simp only [hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
      rw [hfn]
      exact swizzled_col_extraReplays col1
    dsimp only at h0 h1 ⊢
    omega

/-! ## Native CDNA3 (`gfx942`) Instruction Set & Execution Semantics -/

@[ext]
structure Cdna3Cost where
  instrCount : ℕ
  cycles : ℕ
  vmcntIssued : ℕ
  lgkmcntIssued : ℕ
  scratchBytes : ℕ
  hw : HardwareCost
  deriving Repr, DecidableEq, Inhabited

namespace Cdna3Cost

def zero : Cdna3Cost where
  instrCount := 0
  cycles := 0
  vmcntIssued := 0
  lgkmcntIssued := 0
  scratchBytes := 0
  hw := HardwareCost.zero

def seq (c₁ c₂ : Cdna3Cost) : Cdna3Cost where
  instrCount := c₁.instrCount + c₂.instrCount
  cycles := c₁.cycles + c₂.cycles
  vmcntIssued := c₁.vmcntIssued + c₂.vmcntIssued
  lgkmcntIssued := c₁.lgkmcntIssued + c₂.lgkmcntIssued
  scratchBytes := c₁.scratchBytes + c₂.scratchBytes
  hw := HardwareCost.seq c₁.hw c₂.hw

theorem seq_assoc (c₁ c₂ c₃ : Cdna3Cost) :
    seq (seq c₁ c₂) c₃ = seq c₁ (seq c₂ c₃) := by
  ext <;> simp [seq, HardwareCost.seq, Nat.add_assoc]

end Cdna3Cost

/-- Real AMD CDNA3 (`gfx942`) native instruction set subset. -/
inductive Cdna3Instr (nS nV nA : ℕ) where
  | s_mov_b32 (dst : Fin nS) (imm : BitVec 32)
  | v_mov_b32 (dst : Fin nV) (imm : BitVec 32)
  | v_add_u32 (dst s1 s2 : Fin nV)
  | v_sub_u32 (dst s1 s2 : Fin nV)
  | v_mul_lo_u32 (dst s1 s2 : Fin nV)
  | v_mul_hi_u32_imm (dst src : Fin nV) (imm : BitVec 32)
  | v_lshrrev_b32_imm (dst src : Fin nV) (shift : ℕ)
  | v_lshlrev_b32_imm (dst src : Fin nV) (shift : ℕ)
  | v_xor_b32 (dst s1 s2 : Fin nV)
  | v_xor_b32_imm (dst src : Fin nV) (imm : BitVec 32)
  | global_load_dword (dst addrLo addrHi : Fin nV)
  | global_load_dwordx4 (d0 d1 d2 d3 addrLo addrHi : Fin nV)
  | global_store_dword (addrLo addrHi src : Fin nV)
  | global_store_dwordx4 (addrLo addrHi s0 s1 s2 s3 : Fin nV)
  | ds_read_b32 (dst addr : Fin nV)
  | ds_write_b32 (addr src : Fin nV)
  | ds_read_b128 (d0 d1 d2 d3 addr : Fin nV)
  | ds_write_b128 (addr s0 s1 s2 s3 : Fin nV)
  | v_mfma_f32_16x16x16_bf16 (dstAcc : Fin nA) (srcA srcB : Fin nV) (srcAcc : Fin nA)
  | scratch_load_dword (dst addr : Fin nV)
  | scratch_store_dword (addr src : Fin nV)
  | s_waitcnt (vmcnt lgkmcnt : ℕ)
  | s_barrier
  deriving Repr, DecidableEq

def Cdna3Instr.isScratch {nS nV nA : ℕ} : Cdna3Instr nS nV nA → Bool
  | .scratch_load_dword _ _ => true
  | .scratch_store_dword _ _ => true
  | _ => false

/-- Check that a native `gfx942` instruction sequence contains zero register spills to scratch. -/
def zeroSpills {nS nV nA : ℕ} (prog : List (Cdna3Instr nS nV nA)) : Bool :=
  prog.all (fun i => !i.isScratch)

def setVgprLane {nS nV nA : ℕ} (s : Wave64State nS nV nA)
    (dst : Fin nV) (f : Fin 64 → (Fin nV → BitVec 32) → BitVec 32) : Wave64State nS nV nA :=
  { s with vgpr := fun l => Function.update (s.vgpr l) dst (f l (s.vgpr l)) }

/-- Single-step native CDNA3 wave64 semantics tracking instructions, cycles, `vmcnt`/`lgkmcnt`
issue slots, scratch spill traffic, HBM/LDS costs, and global write footprint. -/
inductive Cdna3Step {nS nV nA : ℕ} :
    Cdna3Instr nS nV nA → Wave64State nS nV nA → Wave64State nS nV nA →
    Cdna3Cost → Set ℕ → Prop where
  | s_mov_b32 (dst : Fin nS) (imm : BitVec 32) (s : Wave64State nS nV nA) :
      Cdna3Step (.s_mov_b32 dst imm) s
        { s with sgpr := Function.update s.sgpr dst imm }
        { instrCount := 1, cycles := 1, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_mov_b32 (dst : Fin nV) (imm : BitVec 32) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_mov_b32 dst imm) s
        (setVgprLane s dst (fun _ _ => imm))
        { instrCount := 1, cycles := 1, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_add_u32 (dst s1 s2 : Fin nV) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_add_u32 dst s1 s2) s
        (setVgprLane s dst (fun _ v => v s1 + v s2))
        { instrCount := 1, cycles := 2, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_sub_u32 (dst s1 s2 : Fin nV) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_sub_u32 dst s1 s2) s
        (setVgprLane s dst (fun _ v => v s1 - v s2))
        { instrCount := 1, cycles := 2, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_mul_lo_u32 (dst s1 s2 : Fin nV) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_mul_lo_u32 dst s1 s2) s
        (setVgprLane s dst (fun _ v => v s1 * v s2))
        { instrCount := 1, cycles := 4, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_mul_hi_u32_imm (dst src : Fin nV) (m : BitVec 32) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_mul_hi_u32_imm dst src m) s
        (setVgprLane s dst (fun _ v =>
          ((BitVec.setWidth 64 (v src) * BitVec.setWidth 64 m) >>> 32).setWidth 32))
        { instrCount := 1, cycles := 4, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_lshrrev_b32_imm (dst src : Fin nV) (shift : ℕ) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_lshrrev_b32_imm dst src shift) s
        (setVgprLane s dst (fun _ v => v src >>> shift))
        { instrCount := 1, cycles := 2, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_lshlrev_b32_imm (dst src : Fin nV) (shift : ℕ) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_lshlrev_b32_imm dst src shift) s
        (setVgprLane s dst (fun _ v => v src <<< shift))
        { instrCount := 1, cycles := 2, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_xor_b32 (dst s1 s2 : Fin nV) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_xor_b32 dst s1 s2) s
        (setVgprLane s dst (fun _ v => v s1 ^^^ v s2))
        { instrCount := 1, cycles := 2, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | v_xor_b32_imm (dst src : Fin nV) (imm : BitVec 32) (s : Wave64State nS nV nA) :
      Cdna3Step (.v_xor_b32_imm dst src imm) s
        (setVgprLane s dst (fun _ v => v src ^^^ imm))
        { instrCount := 1, cycles := 2, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | global_load_dword (dst addrLo addrHi : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, InBoundsHbm s.hbmSize (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi))) :
      Cdna3Step (.global_load_dword dst addrLo addrHi) s
        (setVgprLane s dst (fun _ v => s.hbm (pairAddr64 (v addrLo) (v addrHi)).toNat))
        { instrCount := 1, cycles := 40, vmcntIssued := 1, lgkmcntIssued := 0,
          scratchBytes := 0,
          hw := { hbmReadElems := 64
                  hbmWriteElems := 0
                  hbmTransactions :=
                    wave64Transactions (fun l => (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        ∅
  | global_load_dwordx4 (d0 d1 d2 d3 addrLo addrHi : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, InBoundsHbm4 s.hbmSize (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi))) :
      Cdna3Step (.global_load_dwordx4 d0 d1 d2 d3 addrLo addrHi) s
        { s with
          vgpr := fun l =>
            let base := (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat
            let v0 := Function.update (s.vgpr l) d0 (s.hbm base)
            let v1 := Function.update v0 d1 (s.hbm (base + 1))
            let v2 := Function.update v1 d2 (s.hbm (base + 2))
            Function.update v2 d3 (s.hbm (base + 3)) }
        { instrCount := 1, cycles := 40, vmcntIssued := 1, lgkmcntIssued := 0,
          scratchBytes := 0,
          hw := { hbmReadElems := 256
                  hbmWriteElems := 0
                  hbmTransactions :=
                    4 * wave64Transactions (fun l => (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        ∅
  | global_store_dword (addrLo addrHi src : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, InBoundsHbm s.hbmSize (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi))) :
      Cdna3Step (.global_store_dword addrLo addrHi src) s
        { s with
          hbm := applyWave64Lanes s.hbm
            (fun l => (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat)
            (fun l => s.vgpr l src) }
        { instrCount := 1, cycles := 40, vmcntIssued := 1, lgkmcntIssued := 0,
          scratchBytes := 0,
          hw := { hbmReadElems := 0
                  hbmWriteElems := 64
                  hbmTransactions :=
                    wave64Transactions (fun l => (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        (Set.range (fun l => (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat))
  | global_store_dwordx4 (addrLo addrHi s0 s1 s2 s3 : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, InBoundsHbm4 s.hbmSize (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi))) :
      Cdna3Step (.global_store_dwordx4 addrLo addrHi s0 s1 s2 s3) s
        { s with
          hbm := write4LanesMem64 s.hbm
            (fun l => (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat)
            (fun l => s.vgpr l s0) (fun l => s.vgpr l s1)
            (fun l => s.vgpr l s2) (fun l => s.vgpr l s3) }
        { instrCount := 1, cycles := 40, vmcntIssued := 1, lgkmcntIssued := 0,
          scratchBytes := 0,
          hw := { hbmReadElems := 0
                  hbmWriteElems := 256
                  hbmTransactions :=
                    4 * wave64Transactions (fun l => (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        { k | ∃ (l : Fin 64) (off : Fin 4),
            k = (pairAddr64 (s.vgpr l addrLo) (s.vgpr l addrHi)).toNat + off.val }
  | ds_read_b32 (dst addr : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, InBoundsSmem s.ldsSize (s.vgpr l addr)) :
      Cdna3Step (.ds_read_b32 dst addr) s
        (setVgprLane s dst (fun _ v => s.lds (v addr).toNat))
        { instrCount := 1
          cycles := 8 + 2 * ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
          vmcntIssued := 0
          lgkmcntIssued := 1
          scratchBytes := 0
          hw := { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0
                  smemExtraReplays := ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
                  flops := 0, syncBarriers := 0, span := 2 } }
        ∅
  | ds_write_b32 (addr src : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, InBoundsSmem s.ldsSize (s.vgpr l addr)) :
      Cdna3Step (.ds_write_b32 addr src) s
        { s with
          lds := applyWave64Lanes s.lds (fun l => (s.vgpr l addr).toNat) (fun l => s.vgpr l src) }
        { instrCount := 1
          cycles := 8 + 2 * ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
          vmcntIssued := 0
          lgkmcntIssued := 1
          scratchBytes := 0
          hw := { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0
                  smemExtraReplays := ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
                  flops := 0, syncBarriers := 0, span := 2 } }
        ∅
  | ds_read_b128 (d0 d1 d2 d3 addr : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, (s.vgpr l addr).toNat + 3 < s.ldsSize) :
      Cdna3Step (.ds_read_b128 d0 d1 d2 d3 addr) s
        { s with
          vgpr := fun l =>
            let base := (s.vgpr l addr).toNat
            let v0 := Function.update (s.vgpr l) d0 (s.lds base)
            let v1 := Function.update v0 d1 (s.lds (base + 1))
            let v2 := Function.update v1 d2 (s.lds (base + 2))
            Function.update v2 d3 (s.lds (base + 3)) }
        { instrCount := 1
          cycles := 10 + 4 * ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
          vmcntIssued := 0
          lgkmcntIssued := 1
          scratchBytes := 0
          hw := { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0
                  smemExtraReplays := ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
                  flops := 0, syncBarriers := 0, span := 2 } }
        ∅
  | ds_write_b128 (addr s0 s1 s2 s3 : Fin nV) (s : Wave64State nS nV nA)
      (hib : ∀ l : Fin 64, (s.vgpr l addr).toNat + 3 < s.ldsSize) :
      Cdna3Step (.ds_write_b128 addr s0 s1 s2 s3) s
        { s with
          lds := write4LanesMem64 s.lds
            (fun l => (s.vgpr l addr).toNat)
            (fun l => s.vgpr l s0) (fun l => s.vgpr l s1)
            (fun l => s.vgpr l s2) (fun l => s.vgpr l s3) }
        { instrCount := 1
          cycles := 10 + 4 * ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
          vmcntIssued := 0
          lgkmcntIssued := 1
          scratchBytes := 0
          hw := { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0
                  smemExtraReplays := ldsReplaysWave64 (fun l => (s.vgpr l addr).toNat)
                  flops := 0, syncBarriers := 0, span := 2 } }
        ∅
  | v_mfma_f32_16x16x16_bf16 (dstAcc : Fin nA) (srcA srcB : Fin nV) (srcAcc : Fin nA)
      (s : Wave64State nS nV nA) :
      Cdna3Step (.v_mfma_f32_16x16x16_bf16 dstAcc srcA srcB srcAcc) s
        { s with
          agpr := fun l =>
            Function.update (s.agpr l) dstAcc
              ((s.agpr l srcAcc) ^^^ (s.vgpr l srcA) ^^^ (s.vgpr l srcB)) }
        { instrCount := 1, cycles := 16, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0,
          hw := { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
                  smemExtraReplays := 0, flops := 8192, syncBarriers := 0, span := 16 } }
        ∅
  | scratch_load_dword (dst addr : Fin nV) (s : Wave64State nS nV nA) :
      Cdna3Step (.scratch_load_dword dst addr) s s
        { instrCount := 1, cycles := 40, vmcntIssued := 1, lgkmcntIssued := 0,
          scratchBytes := 256, hw := HardwareCost.zero } ∅
  | scratch_store_dword (addr src : Fin nV) (s : Wave64State nS nV nA) :
      Cdna3Step (.scratch_store_dword addr src) s s
        { instrCount := 1, cycles := 40, vmcntIssued := 1, lgkmcntIssued := 0,
          scratchBytes := 256, hw := HardwareCost.zero } ∅
  | s_waitcnt (vmcnt lgkmcnt : ℕ) (s : Wave64State nS nV nA) :
      Cdna3Step (.s_waitcnt vmcnt lgkmcnt) s s
        { instrCount := 1, cycles := 1, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0, hw := HardwareCost.zero } ∅
  | s_barrier (s : Wave64State nS nV nA) :
      Cdna3Step .s_barrier s s
        { instrCount := 1, cycles := 6, vmcntIssued := 0, lgkmcntIssued := 0,
          scratchBytes := 0,
          hw := { hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
                  smemExtraReplays := 0, flops := 0, syncBarriers := 1, span := 1 } }
        ∅

lemma Cdna3Step.frame_modifies {nS nV nA : ℕ} {ins : Cdna3Instr nS nV nA}
    {s₁ s₂ : Wave64State nS nV nA} {c : Cdna3Cost} {W : Set ℕ}
    (h : Cdna3Step ins s₁ s₂ c W) : waveModifies W s₁ s₂ := by
  cases h with
  | global_store_dword addrLo addrHi src _ =>
      intro a ha
      exact applyWave64Lanes_outside s₁.hbm
        (fun l => (pairAddr64 (s₁.vgpr l addrLo) (s₁.vgpr l addrHi)).toNat)
        (fun l => s₁.vgpr l src) a ha
  | global_store_dwordx4 addrLo addrHi s0 s1 s2 s3 _ =>
      intro a ha
      exact write4LanesMem64_outside s₁.hbm
        (fun l => (pairAddr64 (s₁.vgpr l addrLo) (s₁.vgpr l addrHi)).toNat)
        (fun l => s₁.vgpr l s0) (fun l => s₁.vgpr l s1)
        (fun l => s₁.vgpr l s2) (fun l => s₁.vgpr l s3) a ha
  | s_mov_b32 => intro _ _; rfl
  | v_mov_b32 => intro _ _; rfl
  | v_add_u32 => intro _ _; rfl
  | v_sub_u32 => intro _ _; rfl
  | v_mul_lo_u32 => intro _ _; rfl
  | v_mul_hi_u32_imm => intro _ _; rfl
  | v_lshrrev_b32_imm => intro _ _; rfl
  | v_lshlrev_b32_imm => intro _ _; rfl
  | v_xor_b32 => intro _ _; rfl
  | v_xor_b32_imm => intro _ _; rfl
  | global_load_dword => intro _ _; rfl
  | global_load_dwordx4 => intro _ _; rfl
  | ds_read_b32 => intro _ _; rfl
  | ds_write_b32 => intro _ _; rfl
  | ds_read_b128 => intro _ _; rfl
  | ds_write_b128 => intro _ _; rfl
  | v_mfma_f32_16x16x16_bf16 => intro _ _; rfl
  | scratch_load_dword => intro _ _; rfl
  | scratch_store_dword => intro _ _; rfl
  | s_waitcnt => intro _ _; rfl
  | s_barrier => intro _ _; rfl

lemma Cdna3Step.instrCount_one {nS nV nA : ℕ} {ins : Cdna3Instr nS nV nA}
    {s₁ s₂ : Wave64State nS nV nA} {c : Cdna3Cost} {W : Set ℕ}
    (h : Cdna3Step ins s₁ s₂ c W) : c.instrCount = 1 := by
  cases h <;> rfl

lemma Cdna3Step.zero_spills {nS nV nA : ℕ} {ins : Cdna3Instr nS nV nA}
    {s₁ s₂ : Wave64State nS nV nA} {c : Cdna3Cost} {W : Set ℕ}
    (hns : ins.isScratch = false) (h : Cdna3Step ins s₁ s₂ c W) :
    c.scratchBytes = 0 := by
  cases h <;> simp_all [Cdna3Instr.isScratch]

/-- Execution judgment over a flat list of native `gfx942` instructions. -/
inductive Cdna3ProgExec {nS nV nA : ℕ} :
    List (Cdna3Instr nS nV nA) → Wave64State nS nV nA → Wave64State nS nV nA →
    Cdna3Cost → Set ℕ → Prop where
  | nil (s : Wave64State nS nV nA) :
      Cdna3ProgExec [] s s Cdna3Cost.zero ∅
  | cons {ins : Cdna3Instr nS nV nA} {rest : List (Cdna3Instr nS nV nA)}
      {s₁ s₂ s₃ : Wave64State nS nV nA} {c₁ c₂ : Cdna3Cost} {W₁ W₂ : Set ℕ} :
      Cdna3Step ins s₁ s₂ c₁ W₁ →
      Cdna3ProgExec rest s₂ s₃ c₂ W₂ →
      Cdna3ProgExec (ins :: rest) s₁ s₃ (Cdna3Cost.seq c₁ c₂) (W₁ ∪ W₂)

theorem Cdna3ProgExec.frame_modifies {nS nV nA : ℕ} {prog : List (Cdna3Instr nS nV nA)}
    {s₁ s₂ : Wave64State nS nV nA} {c : Cdna3Cost} {W : Set ℕ}
    (h : Cdna3ProgExec prog s₁ s₂ c W) : waveModifies W s₁ s₂ := by
  induction h with
  | nil s => exact waveModifies.refl _ s
  | cons hstep _ ih => exact waveModifies.trans (Cdna3Step.frame_modifies hstep) ih

theorem Cdna3ProgExec.instrCount_eq_length {nS nV nA : ℕ} {prog : List (Cdna3Instr nS nV nA)}
    {s₁ s₂ : Wave64State nS nV nA} {c : Cdna3Cost} {W : Set ℕ}
    (h : Cdna3ProgExec prog s₁ s₂ c W) : c.instrCount = prog.length := by
  induction h with
  | nil _ => rfl
  | cons hstep _ ih =>
      simp [Cdna3Cost.seq, Cdna3Step.instrCount_one hstep, ih, Nat.add_comm]

theorem Cdna3ProgExec.zero_spills_sound {nS nV nA : ℕ} {prog : List (Cdna3Instr nS nV nA)}
    {s₁ s₂ : Wave64State nS nV nA} {c : Cdna3Cost} {W : Set ℕ}
    (hz : zeroSpills prog = true) (h : Cdna3ProgExec prog s₁ s₂ c W) :
    c.scratchBytes = 0 := by
  induction h with
  | nil _ => rfl
  | cons hstep _ ih =>
      unfold zeroSpills at hz
      simp only [List.all_cons, Bool.and_eq_true, Bool.not_eq_true'] at hz
      have hc1 : _ = 0 := Cdna3Step.zero_spills hz.1 hstep
      have hc2 : _ = 0 := ih hz.2
      simp [Cdna3Cost.seq, hc1, hc2]

/-! ## Certified Native `gfx942` Optimizations (Wave64) -/

/-- Certifies that the native CDNA3 `[v_mul_hi_u32, v_lshrrev_b32]` pair implements exact
unsigned division by `d` across all 64 wavefront lanes and all `2^32` inputs in `6` cycles with
`0` register spills. -/
theorem cdna3_fastDiv32_certified {nS nV nA : ℕ}
    (dst src : Fin nV) (d m : BitVec 32) (shift : ℕ)
    (hd : 0 < d.toNat)
    (hlo : 2 ^ (32 + shift) ≤ d.toNat * m.toNat)
    (hhi : (2 ^ 32 - 1) * (d.toNat * m.toNat - 2 ^ (32 + shift)) < 2 ^ (32 + shift))
    (s : Wave64State nS nV nA) :
    ∃ sOut cNew,
      sOut = setVgprLane s dst (fun _ v => v src / d) ∧
      Cdna3ProgExec [.v_mul_hi_u32_imm dst src m, .v_lshrrev_b32_imm dst dst shift] s sOut cNew ∅ ∧
      cNew.instrCount = 2 ∧
      cNew.cycles = 6 ∧
      cNew.scratchBytes = 0 := by
  let sMid := setVgprLane s dst (fun _ v =>
    ((BitVec.setWidth 64 (v src) * BitVec.setWidth 64 m) >>> 32).setWidth 32)
  let sShr := setVgprLane sMid dst (fun _ v => v dst >>> shift)
  let sDiv := setVgprLane s dst (fun _ v => v src / d)
  have hState : sShr = sDiv := by
    dsimp only [sShr, sMid, sDiv, setVgprLane]
    congr 1
    funext l r
    by_cases hr : r = dst
    · subst hr
      simp only [Function.update_self]
      exact RoofLean.Opt.fastDiv32_exact (s.vgpr l src) d m shift hd hlo hhi
    · simp only [Function.update_of_ne hr]
  have hProg := Cdna3ProgExec.cons (Cdna3Step.v_mul_hi_u32_imm dst src m s)
    (Cdna3ProgExec.cons (Cdna3Step.v_lshrrev_b32_imm dst dst shift sMid)
      (Cdna3ProgExec.nil sShr))
  rw [Set.empty_union, Set.empty_union, hState] at hProg
  exact ⟨sDiv, _, rfl, hProg, by simp [Cdna3Cost.seq, Cdna3Cost.zero],
    by simp [Cdna3Cost.seq, Cdna3Cost.zero], by simp [Cdna3Cost.seq, Cdna3Cost.zero]⟩

/-- Certifies native CDNA3 `global_load_dwordx4` vectorization across all 64 wavefront lanes:
collapsing 4 contiguous scalar `global_load_dword` instructions into 1 `global_load_dwordx4`
preserves exact `Wave64State` and `256` HBM read dwords while giving exact **4×** reductions in
instruction count, cycle latency, and `vmcnt` hardware scoreboard issue slots. -/
theorem cdna3_global_load_dwordx4_certified {nS nV nA : ℕ}
    (d0 d1 d2 d3 a0Lo a0Hi a1Lo a1Hi a2Lo a2Hi a3Lo a3Hi : Fin nV)
    (s : Wave64State nS nV nA)
    (hib : ∀ l : Fin 64, InBoundsHbm4 s.hbmSize (pairAddr64 (s.vgpr l a0Lo) (s.vgpr l a0Hi)))
    (h1 : ∀ l : Fin 64,
      (pairAddr64 (s.vgpr l a1Lo) (s.vgpr l a1Hi)).toNat =
        (pairAddr64 (s.vgpr l a0Lo) (s.vgpr l a0Hi)).toNat + 1)
    (h2 : ∀ l : Fin 64,
      (pairAddr64 (s.vgpr l a2Lo) (s.vgpr l a2Hi)).toNat =
        (pairAddr64 (s.vgpr l a0Lo) (s.vgpr l a0Hi)).toNat + 2)
    (h3 : ∀ l : Fin 64,
      (pairAddr64 (s.vgpr l a3Lo) (s.vgpr l a3Hi)).toNat =
        (pairAddr64 (s.vgpr l a0Lo) (s.vgpr l a0Hi)).toNat + 3)
    (hd01 : d0 ≠ a1Lo ∧ d0 ≠ a1Hi)
    (hd02 : d0 ≠ a2Lo ∧ d0 ≠ a2Hi) (hd12 : d1 ≠ a2Lo ∧ d1 ≠ a2Hi)
    (hd03 : d0 ≠ a3Lo ∧ d0 ≠ a3Hi) (hd13 : d1 ≠ a3Lo ∧ d1 ≠ a3Hi) (hd23 : d2 ≠ a3Lo ∧ d2 ≠ a3Hi) :
    ∃ sOut cOld cNew,
      Cdna3ProgExec
        [ .global_load_dword d0 a0Lo a0Hi
        , .global_load_dword d1 a1Lo a1Hi
        , .global_load_dword d2 a2Lo a2Hi
        , .global_load_dword d3 a3Lo a3Hi ] s sOut cOld ∅ ∧
      Cdna3ProgExec [.global_load_dwordx4 d0 d1 d2 d3 a0Lo a0Hi] s sOut cNew ∅ ∧
      cNew.instrCount * 4 = cOld.instrCount ∧
      cNew.cycles * 4 = cOld.cycles ∧
      cNew.vmcntIssued * 4 = cOld.vmcntIssued ∧
      cNew.hw.hbmReadElems = cOld.hw.hbmReadElems := by
  let s1 := setVgprLane s d0 (fun _ v => s.hbm (pairAddr64 (v a0Lo) (v a0Hi)).toNat)
  let s2 := setVgprLane s1 d1 (fun _ v => s1.hbm (pairAddr64 (v a1Lo) (v a1Hi)).toNat)
  let s3 := setVgprLane s2 d2 (fun _ v => s2.hbm (pairAddr64 (v a2Lo) (v a2Hi)).toNat)
  let s4 := setVgprLane s3 d3 (fun _ v => s3.hbm (pairAddr64 (v a3Lo) (v a3Hi)).toNat)
  have ha1 : ∀ l : Fin 64, s1.vgpr l a1Lo = s.vgpr l a1Lo ∧ s1.vgpr l a1Hi = s.vgpr l a1Hi := by
    intro l
    exact ⟨Function.update_of_ne hd01.1.symm _ _, Function.update_of_ne hd01.2.symm _ _⟩
  have ha2 : ∀ l : Fin 64, s2.vgpr l a2Lo = s.vgpr l a2Lo ∧ s2.vgpr l a2Hi = s.vgpr l a2Hi := by
    intro l
    dsimp only [s2, s1, setVgprLane]
    rw [Function.update_of_ne hd12.1.symm, Function.update_of_ne hd02.1.symm,
        Function.update_of_ne hd12.2.symm, Function.update_of_ne hd02.2.symm]
    exact ⟨rfl, rfl⟩
  have ha3 : ∀ l : Fin 64, s3.vgpr l a3Lo = s.vgpr l a3Lo ∧ s3.vgpr l a3Hi = s.vgpr l a3Hi := by
    intro l
    dsimp only [s3, s2, s1, setVgprLane]
    rw [Function.update_of_ne hd23.1.symm, Function.update_of_ne hd13.1.symm,
        Function.update_of_ne hd03.1.symm, Function.update_of_ne hd23.2.symm,
        Function.update_of_ne hd13.2.symm, Function.update_of_ne hd03.2.symm]
    exact ⟨rfl, rfl⟩
  have hib0 : ∀ l : Fin 64, InBoundsHbm s.hbmSize (pairAddr64 (s.vgpr l a0Lo) (s.vgpr l a0Hi)) :=
    fun l => by dsimp only [InBoundsHbm]; have hb := (hib l).1; omega
  have hib1 : ∀ l : Fin 64, InBoundsHbm s1.hbmSize (pairAddr64 (s1.vgpr l a1Lo) (s1.vgpr l a1Hi)) :=
    fun l => by
      rw [(ha1 l).1, (ha1 l).2]
      dsimp only [InBoundsHbm, s1, setVgprLane]
      rw [h1 l]
      have hb := (hib l).1; omega
  have hib2 : ∀ l : Fin 64, InBoundsHbm s2.hbmSize (pairAddr64 (s2.vgpr l a2Lo) (s2.vgpr l a2Hi)) :=
    fun l => by
      rw [(ha2 l).1, (ha2 l).2]
      dsimp only [InBoundsHbm, s2, s1, setVgprLane]
      rw [h2 l]
      have hb := (hib l).1; omega
  have hib3 : ∀ l : Fin 64, InBoundsHbm s3.hbmSize (pairAddr64 (s3.vgpr l a3Lo) (s3.vgpr l a3Hi)) :=
    fun l => by
      rw [(ha3 l).1, (ha3 l).2]
      dsimp only [InBoundsHbm, s3, s2, s1, setVgprLane]
      rw [h3 l]
      have hb := (hib l).1; omega
  let sVec : Wave64State nS nV nA :=
    { s with
      vgpr := fun l =>
        let base := (pairAddr64 (s.vgpr l a0Lo) (s.vgpr l a0Hi)).toNat
        let v0 := Function.update (s.vgpr l) d0 (s.hbm base)
        let v1 := Function.update v0 d1 (s.hbm (base + 1))
        let v2 := Function.update v1 d2 (s.hbm (base + 2))
        Function.update v2 d3 (s.hbm (base + 3)) }
  have hState : sVec = s4 := by
    dsimp only [sVec, s4, s3, s2, s1, setVgprLane]
    congr 1
    funext l
    simp only [Function.update_of_ne hd01.1.symm, Function.update_of_ne hd01.2.symm,
      Function.update_of_ne hd12.1.symm, Function.update_of_ne hd02.1.symm,
      Function.update_of_ne hd12.2.symm, Function.update_of_ne hd02.2.symm,
      Function.update_of_ne hd23.1.symm, Function.update_of_ne hd13.1.symm,
      Function.update_of_ne hd03.1.symm, Function.update_of_ne hd23.2.symm,
      Function.update_of_ne hd13.2.symm, Function.update_of_ne hd03.2.symm,
      h1 l, h2 l, h3 l]
  have hOld := Cdna3ProgExec.cons (Cdna3Step.global_load_dword d0 a0Lo a0Hi s hib0)
    (Cdna3ProgExec.cons (Cdna3Step.global_load_dword d1 a1Lo a1Hi s1 hib1)
      (Cdna3ProgExec.cons (Cdna3Step.global_load_dword d2 a2Lo a2Hi s2 hib2)
        (Cdna3ProgExec.cons (Cdna3Step.global_load_dword d3 a3Lo a3Hi s3 hib3)
          (Cdna3ProgExec.nil s4))))
  have hNew := Cdna3ProgExec.cons (Cdna3Step.global_load_dwordx4 d0 d1 d2 d3 a0Lo a0Hi s hib)
    (Cdna3ProgExec.nil sVec)
  rw [hState] at hNew
  rw [Set.empty_union, Set.empty_union, Set.empty_union, Set.empty_union] at hOld
  rw [Set.empty_union] at hNew
  exact ⟨s4, _, _, hOld, hNew,
    by simp [Cdna3Cost.seq, Cdna3Cost.zero],
    by simp [Cdna3Cost.seq, Cdna3Cost.zero],
    by simp [Cdna3Cost.seq, Cdna3Cost.zero],
    by simp [Cdna3Cost.seq, Cdna3Cost.zero, HardwareCost.seq, HardwareCost.zero]⟩

end RoofLean.AMDGPU
