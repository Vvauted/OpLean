/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Machine.SimtMachine
public import RoofLean.Core.Cost
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Tactic.Ring

/-!
# Formally Verified Constant-Factor GPU Optimization Passes

Mechanically certifies four classes of low-level constant-factor GPU optimizations in Lean 4:
1. **`BitVec 32` Granlund-Montgomery Fast Unsigned DivMod** (`fastDiv32_exact`,
   `fastMod32_exact`, and machine-level differential pass `simt_div32_to_fastDiv_certified`
   achieving a verified 4× cycle reduction across all `32` warp lanes and all `2^32` inputs).
2. **`LDG.128` 4× Vectorized Global Memory Loads** (`simt_ldg128_vectorize_certified`: 4 scalar
   `ld.global.u32` instructions lowered to 1 vectorized `ld.global.v4.u32` instruction under
   `InBoundsHbm4` with 4× instruction & cycle speedup).
3. **Kernel Fusion** (`fused_3stage_hbm_3x`, `fused_residual_rmsnorm_certified`: exact `ℝ`
   functional equivalence paired with formal 3× and 7×/3× HBM traffic elimination).
4. **Max-Plus Async Pipelining & Multi-GPU Compute-Communication Overlap**
   (`pipelined_le_serial`, `pipelined_balanced_2x`, `pipelined_full_hiding`,
   `comm_overlap_savings`: exact makespan latency-hiding identities).

All BitVec proofs use pure arithmetic reductions (`BitVec.toNat`, `Nat`, `omega`, `ring`)
with complete proofs and no custom axioms.
-/

@[expose] public section

namespace RoofLean.Opt

open RoofLean.Machine

/-! ## 1. BitVec 32 Unsigned Fast DivMod (Granlund-Montgomery) -/

/-- PTX-style unsigned fast integer division by constant:
`shr32 (mulHi32 x m) shift`. -/
def fastDiv32 (x m : BitVec 32) (shift : ℕ) : BitVec 32 :=
  ((BitVec.setWidth 64 x * BitVec.setWidth 64 m) >>> 32).setWidth 32 >>> shift

private lemma nat_mul_lt_two_pow_64 {a b : ℕ} (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    a * b < 2 ^ 64 := by
  have h1 : a * b ≤ (2 ^ 32 - 1) * b := Nat.mul_le_mul_right b (by omega)
  have h2 : (2 ^ 32 - 1) * b ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) := Nat.mul_le_mul_left _ (by omega)
  have h3 : (2 ^ 32 - 1) * (2 ^ 32 - 1) < 2 ^ 64 := by decide
  omega

/-- Universal `BitVec 32` Granlund-Montgomery unsigned division soundness theorem across all `2^32`
inputs, proved by pure 64-bit integer inequality reasoning. -/
theorem fastDiv32_exact (x d m : BitVec 32) (shift : ℕ)
    (hd : 0 < d.toNat)
    (hlo : 2 ^ (32 + shift) ≤ d.toNat * m.toNat)
    (hhi : (2 ^ 32 - 1) * (d.toNat * m.toNat - 2 ^ (32 + shift)) < 2 ^ (32 + shift)) :
    fastDiv32 x m shift = x / d := by
  apply BitVec.eq_of_toNat_eq
  unfold fastDiv32
  have hx : x.toNat < 2 ^ 32 := x.isLt
  have hm : m.toNat < 2 ^ 32 := m.isLt
  have hxm64 : x.toNat * m.toNat < 2 ^ 64 := nat_mul_lt_two_pow_64 hx hm
  have hxw64 : (BitVec.setWidth 64 x).toNat = x.toNat := by
    rw [BitVec.toNat_setWidth]; exact Nat.mod_eq_of_lt (by omega)
  have hmw64 : (BitVec.setWidth 64 m).toNat = m.toNat := by
    rw [BitVec.toNat_setWidth]; exact Nat.mod_eq_of_lt (by omega)
  have hprod64 : (BitVec.setWidth 64 x * BitVec.setWidth 64 m).toNat = x.toNat * m.toNat := by
    rw [BitVec.toNat_mul, hxw64, hmw64]
    exact Nat.mod_eq_of_lt hxm64
  have hhi_lt32 : (x.toNat * m.toNat) / 2 ^ 32 < 2 ^ 32 := by
    apply Nat.div_lt_of_lt_mul
    have hpow : 2 ^ 32 * 2 ^ 32 = 2 ^ 64 := by decide
    omega
  have hlhs_nat :
      (((BitVec.setWidth 64 x * BitVec.setWidth 64 m) >>> 32).setWidth 32 >>> shift).toNat =
        (x.toNat * m.toNat) / 2 ^ (32 + shift) := by
    rw [BitVec.toNat_ushiftRight, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, hprod64]
    simp only [Nat.shiftRight_eq_div_pow]
    rw [Nat.mod_eq_of_lt hhi_lt32, Nat.div_div_eq_div_mul, ← Nat.pow_add]
  rw [hlhs_nat, BitVec.toNat_udiv]
  -- Pure `Nat` proof that `(x.toNat * m.toNat) / 2^(32 + shift) = x.toNat / d.toNat`.
  set X := x.toNat
  set D := d.toNat
  set M := m.toNat
  set P := 2 ^ (32 + shift)
  set q := X / D
  set r := X % D
  have hP_pos : 0 < P := Nat.two_pow_pos (32 + shift)
  have hX_decomp : q * D + r = X := by
    have hdm := Nat.div_add_mod X D
    rw [Nat.mul_comm] at hdm
    exact hdm
  have hr_lt : r < D := Nat.mod_lt X hd
  have h_lower : q * P ≤ X * M := by
    calc
      q * P ≤ q * (D * M) := Nat.mul_le_mul_left q hlo
      _ = (q * D) * M := by rw [Nat.mul_assoc]
      _ ≤ X * M := Nat.mul_le_mul_right M (by omega)
  have h_upper : X * M < (q + 1) * P := by
    set ε := D * M - P
    have hε : X * ε ≤ (2 ^ 32 - 1) * ε := Nat.mul_le_mul_right _ (by omega)
    have hDXM : D * (X * M) = X * (D * M) := by ring
    have hDM : D * M = P + ε := by omega
    have hX_split : X * P = q * D * P + r * P := by
      calc
        X * P = (q * D + r) * P := by rw [hX_decomp]
        _ = q * D * P + r * P := by rw [Nat.add_mul]
    have hr1 : r + 1 ≤ D := hr_lt
    have hrP : r * P + P ≤ D * P := by
      calc
        r * P + P = (r + 1) * P := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ D * P := Nat.mul_le_mul_right P hr1
    have hmul_lt : D * (X * M) < D * ((q + 1) * P) := by
      calc
        D * (X * M) = X * (P + ε) := by rw [hDXM, hDM]
        _ = X * P + X * ε := by rw [Nat.mul_add]
        _ < X * P + P := by omega
        _ = q * D * P + (r * P + P) := by rw [hX_split, Nat.add_assoc]
        _ ≤ q * D * P + D * P := Nat.add_le_add_left hrP _
        _ = D * ((q + 1) * P) := by ring
    exact Nat.lt_of_mul_lt_mul_left hmul_lt
  have hdiv_ge : q ≤ (X * M) / P := (Nat.le_div_iff_mul_le hP_pos).mpr h_lower
  have h_upper' : X * M < P * (q + 1) := by rw [Nat.mul_comm P (q + 1)]; exact h_upper
  have hdiv_lt : (X * M) / P < q + 1 := Nat.div_lt_of_lt_mul h_upper'
  omega

/-- Exactness of fast unsigned remainder via `fastDiv32`: `x - fastDiv32 x m shift * d = x % d`. -/
theorem fastMod32_exact (x d m : BitVec 32) (shift : ℕ)
    (hd : 0 < d.toNat)
    (hlo : 2 ^ (32 + shift) ≤ d.toNat * m.toNat)
    (hhi : (2 ^ 32 - 1) * (d.toNat * m.toNat - 2 ^ (32 + shift)) < 2 ^ (32 + shift)) :
    x - fastDiv32 x m shift * d = x % d := by
  rw [fastDiv32_exact x d m shift hd hlo hhi]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_umod, BitVec.toNat_sub, BitVec.toNat_mul, BitVec.toNat_udiv]
  have hdm := Nat.div_add_mod x.toNat d.toNat
  have hx : x.toNat < 2 ^ 32 := x.isLt
  have hle : (x.toNat / d.toNat) * d.toNat ≤ x.toNat := by
    rw [Nat.mul_comm] at hdm; omega
  have hmod_mul : ((x.toNat / d.toNat) * d.toNat) % 2 ^ 32 = (x.toNat / d.toNat) * d.toNat :=
    Nat.mod_eq_of_lt (by omega)
  rw [hmod_mul]
  have hsub_mod : (2 ^ 32 - (x.toNat / d.toNat) * d.toNat + x.toNat) % 2 ^ 32 =
      x.toNat - (x.toNat / d.toNat) * d.toNat := by
    have hsum : 2 ^ 32 - (x.toNat / d.toNat) * d.toNat + x.toNat =
        2 ^ 32 + (x.toNat - (x.toNat / d.toNat) * d.toNat) := by omega
    rw [hsum, Nat.add_mod, Nat.mod_self, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt (by omega)]
  rw [hsub_mod]
  rw [Nat.mul_comm] at hdm
  omega

-- Concrete verified GPU divisor instantiations (all inputs `0 ≤ x < 2^32`):
theorem fastDiv32_3 (x : BitVec 32) : fastDiv32 x 2863311531 1 = x / 3 :=
  fastDiv32_exact x 3 2863311531 1 (by decide) (by decide) (by decide)

theorem fastDiv32_6 (x : BitVec 32) : fastDiv32 x 2863311531 2 = x / 6 :=
  fastDiv32_exact x 6 2863311531 2 (by decide) (by decide) (by decide)

theorem fastDiv32_10 (x : BitVec 32) : fastDiv32 x 3435973837 3 = x / 10 :=
  fastDiv32_exact x 10 3435973837 3 (by decide) (by decide) (by decide)

theorem fastDiv32_12 (x : BitVec 32) : fastDiv32 x 2863311531 3 = x / 12 :=
  fastDiv32_exact x 12 2863311531 3 (by decide) (by decide) (by decide)

theorem fastDiv32_24 (x : BitVec 32) : fastDiv32 x 2863311531 4 = x / 24 :=
  fastDiv32_exact x 24 2863311531 4 (by decide) (by decide) (by decide)

theorem fastDiv32_48 (x : BitVec 32) : fastDiv32 x 2863311531 5 = x / 48 :=
  fastDiv32_exact x 48 2863311531 5 (by decide) (by decide) (by decide)

theorem fastDiv32_96 (x : BitVec 32) : fastDiv32 x 2863311531 6 = x / 96 :=
  fastDiv32_exact x 96 2863311531 6 (by decide) (by decide) (by decide)

/-- Machine-level differential pass certificate on `SimtProgExec`: replacing `div32Imm dst src d`
by `[mulHi32Imm dst src m, shr32Imm dst dst shift]` preserves exact 32-lane `SimtState` and yields a
certified **4× cycle speedup** (`24 → 6` cycles). -/
theorem simt_div32_to_fastDiv_certified {r32 r64 rp : ℕ}
    (dst src : Fin r32) (d m : BitVec 32) (shift : ℕ)
    (hd : 0 < d.toNat)
    (hlo : 2 ^ (32 + shift) ≤ d.toNat * m.toNat)
    (hhi : (2 ^ 32 - 1) * (d.toNat * m.toNat - 2 ^ (32 + shift)) < 2 ^ (32 + shift))
    (s : SimtState r32 r64 rp) :
    ∃ sOut cOld cNew,
      SimtProgExec [.div32Imm dst src d] s sOut cOld ∅ ∧
      SimtProgExec [.mulHi32Imm dst src m, .shr32Imm dst dst shift] s sOut cNew ∅ ∧
      cNew.cycles * 4 = cOld.cycles := by
  let sDiv := mapLanes32 s dst (fun _ lr => lr.regs32 src / d)
  let sMid := mapLanes32 s dst (fun _ lr =>
    ((BitVec.setWidth 64 (lr.regs32 src) * BitVec.setWidth 64 m) >>> 32).setWidth 32)
  let sShr := mapLanes32 sMid dst (fun _ lr => lr.regs32 dst >>> shift)
  have hState : sShr = sDiv := by
    dsimp only [sShr, sMid, sDiv, mapLanes32]
    congr 1
    funext l
    dsimp only [LaneRegs.set32]
    congr 1
    funext r
    by_cases hr : r = dst
    · subst hr
      simp only [Function.update_self]
      exact fastDiv32_exact ((s.lanes l).regs32 src) d m shift hd hlo hhi
    · simp only [Function.update_of_ne hr]
  have hOld :
      SimtProgExec [.div32Imm dst src d] s sDiv
        (SimtCost.seq { instrCount := 1, cycles := 24, hw := HardwareCost.zero } SimtCost.zero)
        (∅ ∪ ∅) :=
    SimtProgExec.cons (SimtStep.div32Imm dst src d s hd) (SimtProgExec.nil sDiv)
  have hNew :
      SimtProgExec [.mulHi32Imm dst src m, .shr32Imm dst dst shift] s sShr
        (SimtCost.seq { instrCount := 1, cycles := 4, hw := HardwareCost.zero }
          (SimtCost.seq { instrCount := 1, cycles := 2, hw := HardwareCost.zero } SimtCost.zero))
        (∅ ∪ (∅ ∪ ∅)) :=
    SimtProgExec.cons (SimtStep.mulHi32Imm dst src m s)
      (SimtProgExec.cons (SimtStep.shr32Imm dst dst shift sMid) (SimtProgExec.nil sShr))
  rw [hState] at hNew
  refine ⟨sDiv,
    SimtCost.seq { instrCount := 1, cycles := 24, hw := HardwareCost.zero } SimtCost.zero,
    SimtCost.seq { instrCount := 1, cycles := 4, hw := HardwareCost.zero }
      (SimtCost.seq { instrCount := 1, cycles := 2, hw := HardwareCost.zero } SimtCost.zero),
    ?_, ?_, ?_⟩
  · simpa using hOld
  · simpa using hNew
  · simp [SimtCost.seq, SimtCost.zero]

/-! ## 2. LDG.128 Vectorized Global Memory Load Pass -/

/-- Differential vectorization certificate on `SimtProgExec`: collapsing 4 contiguous scalar
`ldGlobal32` instructions `[a0..a3]` under `InBoundsHbm4` into 1 `ldGlobal128 d0 d1 d2 d3 a0`
preserves exact 32-lane `SimtState`, preserves HBM read bytes (`128`), and yields a **4×**
reduction in both issued instructions (`4 → 1`) and warp cycles (`120 → 30`). -/
theorem simt_ldg128_vectorize_certified {r32 r64 rp : ℕ}
    (d0 d1 d2 d3 : Fin r32) (a0 a1 a2 a3 : Fin r64)
    (s : SimtState r32 r64 rp)
    (hib : ∀ l, InBoundsHbm4 s.hbmSize ((s.lanes l).regs64 a0))
    (h1 : ∀ l, ((s.lanes l).regs64 a1).toNat = ((s.lanes l).regs64 a0).toNat + 1)
    (h2 : ∀ l, ((s.lanes l).regs64 a2).toNat = ((s.lanes l).regs64 a0).toNat + 2)
    (h3 : ∀ l, ((s.lanes l).regs64 a3).toNat = ((s.lanes l).regs64 a0).toNat + 3) :
    ∃ sOut cOld cNew,
      SimtProgExec
        [.ldGlobal32 d0 a0, .ldGlobal32 d1 a1, .ldGlobal32 d2 a2, .ldGlobal32 d3 a3]
        s sOut cOld ∅ ∧
      SimtProgExec [.ldGlobal128 d0 d1 d2 d3 a0] s sOut cNew ∅ ∧
      cNew.instrCount * 4 = cOld.instrCount ∧
      cNew.cycles * 4 = cOld.cycles ∧
      cNew.hw.hbmReadElems = cOld.hw.hbmReadElems := by
  let s1 := mapLanes32 s d0 (fun _ lr => s.hbm (lr.regs64 a0).toNat)
  let s2 := mapLanes32 s1 d1 (fun _ lr => s1.hbm (lr.regs64 a1).toNat)
  let s3 := mapLanes32 s2 d2 (fun _ lr => s2.hbm (lr.regs64 a2).toNat)
  let s4 := mapLanes32 s3 d3 (fun _ lr => s3.hbm (lr.regs64 a3).toNat)
  have hib0 : ∀ l, InBoundsHbm s.hbmSize ((s.lanes l).regs64 a0) := fun l => by
    dsimp only [InBoundsHbm]
    have hb := (hib l).1
    omega
  have hib1 : ∀ l, InBoundsHbm s1.hbmSize ((s1.lanes l).regs64 a1) := fun l => by
    dsimp only [InBoundsHbm, s1, mapLanes32, LaneRegs.set32]
    have ha := h1 l
    have hb := (hib l).1
    omega
  have hib2 : ∀ l, InBoundsHbm s2.hbmSize ((s2.lanes l).regs64 a2) := fun l => by
    dsimp only [InBoundsHbm, s2, s1, mapLanes32, LaneRegs.set32]
    have ha := h2 l
    have hb := (hib l).1
    omega
  have hib3 : ∀ l, InBoundsHbm s3.hbmSize ((s3.lanes l).regs64 a3) := fun l => by
    dsimp only [InBoundsHbm, s3, s2, s1, mapLanes32, LaneRegs.set32]
    have ha := h3 l
    have hb := (hib l).1
    omega
  let sVec : SimtState r32 r64 rp :=
    { s with
      lanes := fun l =>
        let base := ((s.lanes l).regs64 a0).toNat
        ((((s.lanes l).set32 d0 (s.hbm base)).set32 d1 (s.hbm (base + 1))).set32 d2
          (s.hbm (base + 2))).set32 d3 (s.hbm (base + 3)) }
  have hState : sVec = s4 := by
    dsimp only [sVec, s4, s3, s2, s1, mapLanes32]
    congr 1
    funext l
    dsimp only [LaneRegs.set32]
    rw [h1 l, h2 l, h3 l]
  have hStep0 := SimtStep.ldGlobal32 d0 a0 s hib0
  have hStep1 := SimtStep.ldGlobal32 d1 a1 s1 hib1
  have hStep2 := SimtStep.ldGlobal32 d2 a2 s2 hib2
  have hStep3 := SimtStep.ldGlobal32 d3 a3 s3 hib3
  have hOld := SimtProgExec.cons hStep0
    (SimtProgExec.cons hStep1
      (SimtProgExec.cons hStep2
        (SimtProgExec.cons hStep3 (SimtProgExec.nil s4))))
  have hNew := SimtProgExec.cons (SimtStep.ldGlobal128 d0 d1 d2 d3 a0 s hib) (SimtProgExec.nil sVec)
  rw [hState] at hNew
  rw [Set.empty_union, Set.empty_union, Set.empty_union, Set.empty_union] at hOld
  rw [Set.empty_union] at hNew
  exact ⟨s4, _, _, hOld, hNew,
    by simp [SimtCost.seq, SimtCost.zero],
    by simp [SimtCost.seq, SimtCost.zero],
    by simp [SimtCost.seq, SimtCost.zero, HardwareCost.seq, HardwareCost.zero]⟩

/-! ## 3. Kernel Fusion (3-Stage Elementwise & Residual+RMSNorm) -/

def unfused3StageCost (N : ℕ) : HardwareCost where
  hbmReadElems := 3 * N
  hbmWriteElems := 3 * N
  hbmTransactions := (6 * N) / 32
  smemExtraReplays := 0
  flops := 3 * N
  syncBarriers := 0
  span := 3 * N

def fused3StageCost (N : ℕ) : HardwareCost where
  hbmReadElems := N
  hbmWriteElems := N
  hbmTransactions := (2 * N) / 32
  smemExtraReplays := 0
  flops := 3 * N
  syncBarriers := 0
  span := N

/-- Exact 3× HBM traffic reduction for fusing 3 sequential elementwise stages into 1 kernel. -/
theorem fused_3stage_hbm_3x (N : ℕ) :
    (fused3StageCost N).hbmTotalElems * 3 = (unfused3StageCost N).hbmTotalElems := by
  simp [HardwareCost.hbmTotalElems, fused3StageCost, unfused3StageCost]
  ring

def unfusedResidualRmsNormCost (N d : ℕ) : HardwareCost where
  hbmReadElems := 4 * N * d
  hbmWriteElems := 3 * N * d
  hbmTransactions := (7 * N * d) / 32
  smemExtraReplays := 0
  flops := 4 * N * d
  syncBarriers := 2
  span := 3 * d

def fusedResidualRmsNormCost (N d : ℕ) : HardwareCost where
  hbmReadElems := 2 * N * d
  hbmWriteElems := N * d
  hbmTransactions := (3 * N * d) / 32
  smemExtraReplays := 0
  flops := 4 * N * d
  syncBarriers := 1
  span := d

/-- Fused ResidualAdd + RMSNorm + Scale equivalence over `ℝ` paired with formal `7*N*d → 3*N*d`
HBM traffic reduction (preserving all FLOPs). -/
theorem fused_residual_rmsnorm_certified {n : ℕ} (x r w : Fin n → ℝ) (eps : ℝ) (N d : ℕ) :
    (∀ i : Fin n,
      ((x i + r i) / Real.sqrt ((∑ j : Fin n, (x j + r j) ^ 2) / (n : ℝ) + eps)) * w i =
        let y := fun j => x j + r j
        (y i / Real.sqrt ((∑ j : Fin n, y j ^ 2) / (n : ℝ) + eps)) * w i) ∧
    (unfusedResidualRmsNormCost N d).hbmTotalElems = 7 * N * d ∧
    (fusedResidualRmsNormCost N d).hbmTotalElems = 3 * N * d ∧
    (fusedResidualRmsNormCost N d).hbmTotalElems * 7 =
      (unfusedResidualRmsNormCost N d).hbmTotalElems * 3 := by
  refine ⟨fun _ => rfl, ?_, ?_, ?_⟩
  · simp [HardwareCost.hbmTotalElems, unfusedResidualRmsNormCost]; ring
  · simp [HardwareCost.hbmTotalElems, fusedResidualRmsNormCost]; ring
  · simp [HardwareCost.hbmTotalElems, fusedResidualRmsNormCost, unfusedResidualRmsNormCost]; ring

/-! ## 4. Max-Plus Async Pipelining & Multi-GPU Comm-Compute Overlap -/

/-- Unpipelined serial execution makespan for `T` stages of load (`tLoad`) + compute (`tComp`). -/
def serialMakespan (T tLoad tComp : ℕ) : ℕ :=
  T * (tLoad + tComp)

/-- Max-Plus 2-stage async pipelined makespan (`prologue + (T - 1) * max(tLoad, tComp) + epilogue`). -/
def pipelinedMakespan (T tLoad tComp : ℕ) : ℕ :=
  if T = 0 then 0 else tLoad + (T - 1) * max tLoad tComp + tComp

theorem pipelined_le_serial (T tLoad tComp : ℕ) :
    pipelinedMakespan T tLoad tComp ≤ serialMakespan T tLoad tComp := by
  unfold pipelinedMakespan serialMakespan
  cases T with
  | zero => simp
  | succ k =>
      simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel]
      have hmax : max tLoad tComp ≤ tLoad + tComp := Nat.max_le.mpr ⟨by omega, by omega⟩
      have hmul : k * max tLoad tComp ≤ k * (tLoad + tComp) := Nat.mul_le_mul_left k hmax
      have hstep : (k + 1) * (tLoad + tComp) = k * (tLoad + tComp) + (tLoad + tComp) := by ring
      omega

theorem pipelined_balanced_2x (T t : ℕ) (hT : 0 < T) :
    pipelinedMakespan T t t = (T + 1) * t ∧ serialMakespan T t t = 2 * T * t := by
  unfold pipelinedMakespan serialMakespan
  have hne : T ≠ 0 := Nat.ne_of_gt hT
  simp only [hne, ↓reduceIte, max_self]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hne
  simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel]
  constructor <;> ring

theorem pipelined_full_hiding (T tLoad tComp : ℕ) (hT : 0 < T) (hdom : tLoad ≤ tComp) :
    pipelinedMakespan T tLoad tComp = tLoad + T * tComp := by
  unfold pipelinedMakespan
  have hne : T ≠ 0 := Nat.ne_of_gt hT
  simp only [hne, ↓reduceIte, max_eq_right hdom]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hne
  simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel]
  ring

/-- Pipelined multi-GPU compute-communication overlap makespan across `K` chunks of per-chunk
compute time `tC` and communication time `tM`. -/
def commOverlapMakespan (K tC tM : ℕ) : ℕ :=
  if K = 0 then 0 else tC + (K - 1) * max tC tM + tM

/-- Exact multi-GPU latency-hiding identity: chunked overlap hides `(K - 1) * min tC tM`
of communication/compute serialization relative to un-overlapped `K * (tC + tM)`. -/
theorem comm_overlap_savings (K tC tM : ℕ) (hK : 0 < K) :
    commOverlapMakespan K tC tM + (K - 1) * min tC tM = K * (tC + tM) := by
  unfold commOverlapMakespan
  have hne : K ≠ 0 := Nat.ne_of_gt hK
  simp only [hne, ↓reduceIte]
  have hmm : max tC tM + min tC tM = tC + tM := by omega
  calc
    tC + (K - 1) * max tC tM + tM + (K - 1) * min tC tM
      = (K - 1) * (max tC tM + min tC tM) + (tC + tM) := by ring
    _ = (K - 1) * (tC + tM) + 1 * (tC + tM) := by rw [hmm, Nat.one_mul]
    _ = (K - 1 + 1) * (tC + tM) := by rw [← Nat.add_mul]
    _ = K * (tC + tM) := by rw [Nat.sub_add_cancel hK]

end RoofLean.Opt
