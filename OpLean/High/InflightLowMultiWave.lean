/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.LinearGTrace
public import OpLean.High.InflightEmitCore
public import OpLean.High.InflightGenericChecks
public import OpLean.Examples.FusedFmaReduceRdna3
public import OpLean.Examples.SwizzledTransposeMultiWaveRdna3
public import OpLean.Examples.IndustrialWmmaGemmRdna3

/-!
# Emitted-Binary In-Flight Soundness for All 3 Multi-Wave Low-Level RDNA3 Kernels
(`OpLean.High.InflightLowMultiWave`)

Bridges the schedule-universal multi-wave `RoofWgWP` proofs of the three Class LM low-level
`roof_kernel` RDNA3 (`gfx1100`) kernels to `LockTraceCert` and free-running asynchronous in-flight
execution (`InflightFtRun vk.emitted`) from `abiLaunchBvWorkgroupState vk.emitted.userSgprPad`
(with full HBM frame preservation and `[HwFp]` parameterization):

1. `fusedFmaReduceRdna3_emitted_inflight_refines_hbm` (`4 × Wave32 = 128` threads, conditional
   7-stage butterfly reduction vs elementwise IEEE-754 single-rounding `f32Fma`)
2. `swizzledTranspose64Rdna3_emitted_inflight_refines_hbm` (`4 × Wave32 = 128` threads, `64×64`
   conflict-free `xor(6,5)`-swizzled matrix transpose across 32-iteration load/store loops)
3. `industrialWmmaGemmRdna3_emitted_inflight_refines_hbm` (`8 × Wave32 = 256` threads, `128×128×32`
   16KB double-buffered `2×4` WMMA ping-pong GEMM over unbounded `kLoop`)
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.Lang.SymbolicExec.BitVec

set_option linter.concreteInstances false
set_option linter.unusedSectionVars false

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. `FusedFmaReduceRdna3` (`NW = 4`, Conditional FMA + 7-Stage Butterfly)
-- ===========================================================================

section FusedFmaReduce

open OpLean.Examples
open OpLean.Examples.FusedFmaReduceRdna3

private def ffInner : GStmt :=
  match FusedFmaReduceRdna3.body with
  | .ctaGrid _ _ _ b => b
  | s => s

private def ffProlog : GStmt := (splitSeqAt 15 ffInner).1

private def ffPrologAddr : GStmt := (splitSeqAt 10 ffProlog).1
private def ffPrologLoads : GStmt := (splitSeqAt 10 ffProlog).2

private def ffThen : GStmt :=
  match (splitSeqAt 15 ffInner).2 with
  | .ifScalar _ _ t _ => t
  | s => s

private def ffElse : GStmt :=
  match (splitSeqAt 15 ffInner).2 with
  | .ifScalar _ _ _ e => e
  | s => s

private def ffThenPreAlu : GStmt := (splitSeqAt 4 ffThen).1
private def ffThenPreWrite : GStmt := (splitSeqAt 2 (splitSeqAt 4 ffThen).2).1
private def ffThenPreAll : GStmt := (splitSeqAt 10 ffThen).1
private def ffThenPostBarInit : GStmt := (splitSeqAt 3 (splitSeqAt 7 ffThen).2).1

private def ffLoopBody : GStmt :=
  match (splitSeqAt 10 ffThen).2 with
  | .seq (.forRange _ _ _ _ b) _ => b
  | s => s

private def ffThenStore : GStmt :=
  match (splitSeqAt 10 ffThen).2 with
  | .seq (.forRange _ _ _ _ _) st => st
  | s => s

private def ffIterRead : GStmt := (splitSeqAt 5 ffLoopBody).1
private def ffIterReadWithBar : GStmt := (splitSeqAt 6 ffLoopBody).1
private def ffIterWrite : GStmt := (splitSeqAt 2 (splitSeqAt 6 ffLoopBody).2).1
private def ffIterRest : GStmt := (splitSeqAt 6 ffLoopBody).2
private def ffIterShift : GStmt := (splitSeqAt 3 ffIterRest).2

private def ownedWaveInHbm (aPtr bPtr cPtr : BitVec 64) (wgX : Nat)
    (w : Fin 4) (a : BitVec 64) : Prop :=
  ∃ l : Fin 32,
    a = elemAddr64 aPtr wgX (w.val * 32 + l.val) ∨
    a = elemAddr64 bPtr wgX (w.val * 32 + l.val) ∨
    a = elemAddr64 cPtr wgX (w.val * 32 + l.val)

private theorem ffPrologAddr_wp {prog : Cdna3Program} {base exitId : Nat}
    (G wgX : Nat) (aPtr bPtr cPtr outPtr : BitVec 64) (mode wgY wgZ : BitVec 32)
    (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32) (h128wg : 128 * wgX < 2 ^ 32)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
    let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 wgX) wgY wgZ
    RoofWgWP prog base exitId ffPrologAddr st₀ (fun stA =>
      ∀ w : Fin 4,
        (stA.waves w).sgprs 4 = (bvSplitPtr64 aPtr).1 ∧
        (stA.waves w).sgprs 5 = (bvSplitPtr64 aPtr).2 ∧
        (stA.waves w).sgprs 6 = (bvSplitPtr64 bPtr).1 ∧
        (stA.waves w).sgprs 7 = (bvSplitPtr64 bPtr).2 ∧
        (stA.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1 ∧
        (stA.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2 ∧
        (∀ l : Fin 32, (stA.waves w).vgprs l 2 =
          BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val))))) := by
  dsimp only
  let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
  let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
    (BitVec.ofNat 32 wgX) wgY wgZ
  refine roofWgWP_of_readOnly
    (P := fun w ws =>
      ws.sgprs 4 = (bvSplitPtr64 aPtr).1 ∧ ws.sgprs 5 = (bvSplitPtr64 aPtr).2 ∧
      ws.sgprs 6 = (bvSplitPtr64 bPtr).1 ∧ ws.sgprs 7 = (bvSplitPtr64 bPtr).2 ∧
      ws.sgprs 8 = (bvSplitPtr64 cPtr).1 ∧ ws.sgprs 9 = (bvSplitPtr64 cPtr).2 ∧
      (∀ l : Fin 32, ws.vgprs l 2 = BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))))
    (fun w => by
      have hw := w.isLt
      have hv0 : ∀ l : Fin 32, (waveView st₀ w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) :=
        fun l => by simp [st₀, waveView, abiInitBvWorkgroupState_waves_vgprs]
      have hOff : ∀ l : Fin 32,
          ((BitVec.ofNat 32 (128 * wgX) + BitVec.ofNat 32 (w.val * 32 + l.val)) <<< ((2#32).toNat % 32)) =
            BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
        intro l; have := l.isLt
        simpa [Nat.mul_comm 128 wgX] using bv32_shl2_elem (128 * wgX) (w.val * 32 + l.val) (by omega)
      dsimp only [ffPrologAddr, ffProlog, ffInner]
      roof_bv_exec [bv32_shl7 _ h128wg, hv0]
      refine ⟨⟨by roof_bv_peel, by roof_bv_peel,
               by roof_bv_peel, by roof_bv_peel,
               by roof_bv_peel, by roof_bv_peel,
               fun l => by roof_bv_peel; exact hOff l⟩,
              by roof_bv_peel, by roof_bv_peel⟩)
    (fun _ hP _ _ w => hP w)

private theorem ffProlog_fp
    (G wgX : Nat) (aPtr bPtr cPtr outPtr : BitVec 64) (mode wgY wgZ : BitVec 32)
    (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32) (h128wg : 128 * wgX < 2 ^ 32)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
    let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 wgX) wgY wgZ
    EpochFpOk (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
      (ownedWaveInHbm aPtr bPtr cPtr wgX) (straightTrace 32 ffProlog) st₀ := by
  intro ka st₀
  have hTA := gtrace_straight (W := 32) (s := ffPrologAddr) (by decide) st₀
  have hFpA : EpochFpOk (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
      (fun _ _ => False) (straightTrace 32 ffPrologAddr) st₀ :=
    EpochFpOk.of_noMem hTA (by decide) (by decide)
  have ⟨_, hPostA⟩ := roofWgWP_linear_lockRun (by decide) (s := ffPrologAddr) (by decide) (by decide)
    (ffPrologAddr_wp G wgX aPtr bPtr cPtr outPtr mode wgY wgZ hbound h128wg hbmInit)
    (DrfAlongLockstep.of_readOnly hTA (by decide) (by decide))
  let stA := MProg.lockRun (straightTrace 32 ffPrologAddr) st₀
  have hTL := gtrace_straight (W := 32) (s := ffPrologLoads) (by decide) stA
  have hFpL0 := EpochFpOk.globalLoad_b32_frame 2 (fun sa => sa == 4 || sa == 6 || sa == 8)
    hTL (by decide) (by decide)
    (fun sa hsa => by
      simp only [Bool.or_eq_true, beq_iff_eq] at hsa
      rcases hsa with (rfl | rfl) | rfl <;> exact ⟨by decide, by decide⟩)
    (by decide)
  have hFpL : EpochFpOk (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
      (ownedWaveInHbm aPtr bPtr cPtr wgX) (straightTrace 32 ffPrologLoads) stA := by
    refine hFpL0.mono (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun u a h => ?_)
    rcases h with ⟨sa, hsa, l, rfl⟩
    obtain ⟨hs4, hs5, hs6, hs7, hs8, hs9, hv2⟩ := hPostA u
    have hV2Ext : ((stA.waves u).vgprs l 2).zeroExtend 64 =
        BitVec.ofNat 64 (4 * (wgX * 128 + (u.val * 32 + l.val))) := by
      rw [hv2 l]
      have : 4 * (wgX * 128 + (u.val * 32 + l.val)) < 2 ^ 32 := by
        have := u.isLt; have := l.isLt; omega
      roof_bv_word
    rw [hV2Ext]
    simp only [Bool.or_eq_true, beq_iff_eq] at hsa
    rcases hsa with (rfl | rfl) | rfl
    · exact ⟨l, Or.inl (by rw [hs4, hs5, bvAddr64_bvSplitPtr64]; rfl)⟩
    · exact ⟨l, Or.inr (Or.inl (by rw [hs6, hs7, bvAddr64_bvSplitPtr64]; rfl))⟩
    · exact ⟨l, Or.inr (Or.inr (by rw [hs8, hs9, bvAddr64_bvSplitPtr64]; rfl))⟩
  rw [straightTrace_splitSeqAt 32 10 ffProlog (by decide) (by decide)]
  exact (hFpA.mono (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
    (fun _ _ h => False.elim h)).append hFpL

private theorem ffProlog_wp {prog : Cdna3Program} {base exitId : Nat}
    (G wgX : Nat) (aPtr bPtr cPtr outPtr : BitVec 64) (mode wgY wgZ : BitVec 32)
    (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32) (h128wg : 128 * wgX < 2 ^ 32)
    (aAt bAt cAt : Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hA : ∀ t : Fin 128, hbmInit (elemAddr64 aPtr wgX t.val) = natToF32Bits (aAt t.val))
    (hB : ∀ t : Fin 128, hbmInit (elemAddr64 bPtr wgX t.val) = natToF32Bits (bAt t.val))
    (hC : ∀ t : Fin 128, hbmInit (elemAddr64 cPtr wgX t.val) = natToF32Bits (cAt t.val))
    (hElemLt : ∀ t : Fin 128,
      aAt t.val < 2 ^ 24 ∧ bAt t.val < 2 ^ 24 ∧ cAt t.val < 2 ^ 24 ∧
      aAt t.val * bAt t.val + cAt t.val < 2 ^ 24) :
    let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
    let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 wgX) wgY wgZ
    let val0 : Nat → Nat := fun j => aAt j * bAt j + cAt j
    RoofWgWP prog base exitId ffProlog st₀ (fun st1 =>
      st1.hbm = hbmInit ∧
      ∀ w : Fin 4, WavePostFmaInv outPtr mode wgX val0 w (st1.waves w)) := by
  dsimp only
  let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
  let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
    (BitVec.ofNat 32 wgX) wgY wgZ
  let val0 : Nat → Nat := fun j => aAt j * bAt j + cAt j
  refine roofWgWP_of_readOnly
    (P := fun w ws => WavePostFmaInv outPtr mode wgX val0 w (privOfWaveState ws)) ?_
    (fun _ hP _ _ => ⟨rfl, hP⟩)
  intro w
  have hw := w.isLt
  have hOff : ∀ l : Fin 32,
      ((BitVec.ofNat 32 (128 * wgX) + BitVec.ofNat 32 (w.val * 32 + l.val)) <<< ((2#32).toNat % 32)) =
        BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
    intro l; have := l.isLt
    simpa [Nat.mul_comm 128 wgX] using bv32_shl2_elem (128 * wgX) (w.val * 32 + l.val) (by omega)
  have hOff64 : ∀ l : Fin 32,
      ((BitVec.ofNat 32 (128 * wgX) + BitVec.ofNat 32 (w.val * 32 + l.val)) <<<
          ((2#32).toNat % 32)).zeroExtend 64 =
        BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
    intro l; have := l.isLt
    simpa [Nat.mul_comm 128 wgX] using bv32_shl2_elem_to64 (128 * wgX) (w.val * 32 + l.val) (by omega)
  have hAt : ∀ l : Fin 32,
      hbmInit (aPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val)))) =
        natToF32Bits (aAt (w.val * 32 + l.val)) := fun l =>
    hA ⟨w.val * 32 + l.val, by have := l.isLt; omega⟩
  have hBt : ∀ l : Fin 32,
      hbmInit (bPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val)))) =
        natToF32Bits (bAt (w.val * 32 + l.val)) := fun l =>
    hB ⟨w.val * 32 + l.val, by have := l.isLt; omega⟩
  have hCt : ∀ l : Fin 32,
      hbmInit (cPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val)))) =
        natToF32Bits (cAt (w.val * 32 + l.val)) := fun l =>
    hC ⟨w.val * 32 + l.val, by have := l.isLt; omega⟩
  have hFma : ∀ l : Fin 32,
      f32Fma (natToF32Bits (aAt (w.val * 32 + l.val)))
          (natToF32Bits (bAt (w.val * 32 + l.val)))
        (natToF32Bits (cAt (w.val * 32 + l.val))) =
        natToF32Bits (val0 (w.val * 32 + l.val)) := by
    intro l
    have hE := hElemLt ⟨w.val * 32 + l.val, by have := l.isLt; omega⟩
    exact f32Fma_nat _ _ _ hE.1 hE.2.1 hE.2.2.2
  have hv0_init : ∀ l : Fin 32, (waveView st₀ w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) :=
    fun l => by simp [st₀, waveView, abiInitBvWorkgroupState_waves_vgprs]
  dsimp only [ffProlog, ffInner]
  roof_bv_exec [bv32_shl7 _ h128wg, hv0_init, hOff64, hAt, hBt, hCt, hFma]
  refine ⟨⟨by roof_bv_peel; roof_bv_simp, by roof_bv_peel; roof_bv_simp,
           by roof_bv_peel; roof_bv_simp,
           fun l => by roof_bv_peel; roof_bv_simp [hv0_init l],
           fun l => by roof_bv_peel; exact hOff l,
           fun l => by roof_bv_peel⟩,
          by roof_bv_peel, by roof_bv_peel⟩

private theorem ffStore_fp {st : BvWorkgroupState 4 32} (outPtr : BitVec 64) (wgX : Nat)
    (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hs10 : ∀ w : Fin 4, (st.waves w).sgprs 10 = (bvSplitPtr64 outPtr).1)
    (hs11 : ∀ w : Fin 4, (st.waves w).sgprs 11 = (bvSplitPtr64 outPtr).2)
    (hv2 : ∀ (w : Fin 4) (l : Fin 32),
      (st.waves w).vgprs l 2 = BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))) :
    EpochFpOk (fun _ _ => False) (fun _ _ => False)
      (ownedWaveHbm outPtr wgX) (fun _ _ => False) (straightTrace 32 ffThenStore) st := by
  have hT := gtrace_straight (W := 32) (s := ffThenStore) (by decide) st
  have hFp0 := EpochFpOk.globalStore_frame 2 10 (fun w ofs => w == .b32 && ofs == 0)
    hT (by decide) (by decide) (by decide) (by decide) (by decide)
  refine hFp0.mono (fun _ _ h => h) (fun _ _ h => h) (fun u a h => ?_) (fun _ _ h => h)
  rcases h with ⟨wd, ofs, hP, l, d, hd, rfl⟩
  simp only [Bool.and_eq_true, beq_iff_eq] at hP
  obtain ⟨rfl, rfl⟩ := hP
  have hd0 : d = 0 := by simpa [GWidth.dwords] using hd
  subst hd0
  have hV2Ext : ((st.waves u).vgprs l 2).zeroExtend 64 =
      BitVec.ofNat 64 (4 * (wgX * 128 + (u.val * 32 + l.val))) := by
    rw [hv2 u l]
    have : 4 * (wgX * 128 + (u.val * 32 + l.val)) < 2 ^ 32 := by
      have := u.isLt; have := l.isLt; omega
    roof_bv_word
  rw [hs10 u, hs11 u, bvAddr64_bvSplitPtr64, hV2Ext]
  exact ⟨l, by simp [elemAddr64]⟩

private theorem ffThenStore_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 4 32} (outPtr : BitVec 64) (wgX : Nat)
    (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hbmInit : BitVec 64 → BitVec 32) (hHbm : st.hbm = hbmInit)
    (outVal : Nat → Nat)
    (hs10 : ∀ w : Fin 4, (st.waves w).sgprs 10 = (bvSplitPtr64 outPtr).1)
    (hs11 : ∀ w : Fin 4, (st.waves w).sgprs 11 = (bvSplitPtr64 outPtr).2)
    (hv2 : ∀ (w : Fin 4) (l : Fin 32),
      (st.waves w).vgprs l 2 = BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val))))
    (hv3 : ∀ (w : Fin 4) (l : Fin 32),
      (st.waves w).vgprs l 3 = natToF32Bits (outVal (w.val * 32 + l.val))) :
    RoofWgWP prog base exitId ffThenStore st (fun stF =>
      (∀ t : Fin 128, stF.hbm (elemAddr64 outPtr wgX t.val) = natToF32Bits (outVal t.val)) ∧
      (∀ a : BitVec 64, ¬ ctaOutAddrs64 outPtr wgX a → stF.hbm a = hbmInit a)) := by
  refine roofWgWP_of_hbmWrite (ownedWaveHbm outPtr wgX)
    (ownedWaveHbm_disj outPtr wgX hbound)
    (fun w => st.waves w)
    (fun w a =>
      if h : ∃ l : Fin 32, a = elemAddr64 outPtr wgX (w.val * 32 + l.val) then
        natToF32Bits (outVal (w.val * 32 + (Classical.choose h).val))
      else st.hbm a) ?_ ?_
  · intro w hbmCur _
    have hw := w.isLt
    have hV2Ext : ∀ l : Fin 32,
        (BitVec.ofNat 32 (4 * (wgX * 128 + (w.val * 32 + l.val)))).zeroExtend 64 =
          BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) := by
      intro l; have := l.isLt
      have : 4 * (wgX * 128 + (w.val * 32 + l.val)) < 2 ^ 32 := by omega
      roof_bv_word
    dsimp only [ffThenStore, ffThen, ffInner]
    roof_bv_exec [hs10 w, hs11 w, hv2 w, hv3 w, hV2Ext]
    refine ⟨by roof_bv_peel, ?_, ?_, ?_⟩
    · intro a ha
      have ha' : ∀ l : Fin 32,
          outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l.val))) ≠ a :=
        fun l heq => ha ⟨l, heq.symm⟩
      roof_mem_frame [ha']
    · apply BvWavePriv.ext_fields <;> roof_bv_peel
    · intro a ⟨l₀, hl₀⟩
      subst hl₀
      have hEx : ∃ l : Fin 32,
          elemAddr64 outPtr wgX (w.val * 32 + l₀.val) =
            elemAddr64 outPtr wgX (w.val * 32 + l.val) := ⟨l₀, rfl⟩
      split_ifs
      have hch := Classical.choose_spec hEx
      have hinj := elemAddr64_inj outPtr wgX hbound
        ⟨w.val * 32 + l₀.val, by have := l₀.isLt; omega⟩
        ⟨w.val * 32 + (Classical.choose hEx).val, by have := (Classical.choose hEx).isLt; omega⟩ hch
      have hlEq : l₀ = Classical.choose hEx := Fin.ext (by
        have hval := congrArg Fin.val hinj; dsimp only at hval; omega)
      have hInj : ∀ l₁ l₂ : Fin 32,
          outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l₁.val))) =
            outPtr + BitVec.ofNat 64 (4 * (wgX * 128 + (w.val * 32 + l₂.val))) → l₁ = l₂ :=
        fun l₁ l₂ heq => by
          have hinj' := elemAddr64_inj outPtr wgX hbound
            ⟨w.val * 32 + l₁.val, by have := l₁.isLt; omega⟩
            ⟨w.val * 32 + l₂.val, by have := l₂.isLt; omega⟩ heq
          have hval := congrArg Fin.val hinj'; dsimp only at hval
          exact Fin.ext (by omega)
      rw [← hlEq]; dsimp only [elemAddr64]
      rw [bvWriteLanes_eq_of_inj hbmCur _ _ hInj l₀]
  · intro outHbm hIn hUn
    refine ⟨fun t => ?_, fun a ha => ?_⟩
    · let w : Fin 4 := ⟨t.val / 32, by have := t.isLt; omega⟩
      let l : Fin 32 := ⟨t.val % 32, by have := t.isLt; omega⟩
      have hwt : w.val * 32 + l.val = t.val := by dsimp [w, l]; omega
      have hmem : ownedWaveHbm outPtr wgX w (elemAddr64 outPtr wgX t.val) := ⟨l, by rw [hwt]⟩
      dsimp only
      rw [hIn w _ hmem]
      have hEx : ∃ l' : Fin 32,
          elemAddr64 outPtr wgX t.val = elemAddr64 outPtr wgX (w.val * 32 + l'.val) :=
        ⟨l, by rw [hwt]⟩
      split_ifs
      have hch := Classical.choose_spec hEx
      have hinj := elemAddr64_inj outPtr wgX hbound t
        ⟨w.val * 32 + (Classical.choose hEx).val, by have := (Classical.choose hEx).isLt; omega⟩ hch
      have hidx : w.val * 32 + (Classical.choose hEx).val = t.val := (congrArg Fin.val hinj).symm
      rw [hidx]
    · have hnot : ∀ w : Fin 4, ¬ ownedWaveHbm outPtr wgX w a :=
        fun w ⟨l, heq⟩ => ha ⟨⟨w.val * 32 + l.val, by have := w.isLt; have := l.isLt; omega⟩, heq⟩
      dsimp only
      rw [hUn a hnot, hHbm]

private theorem ffThenPreAlu_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 4 32}
    (hv0 : ∀ (w : Fin 4) (l : Fin 32), (st.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) :
    RoofWgWP prog base exitId ffThenPreAlu st (fun st' =>
      ∀ (w : Fin 4) (l : Fin 32),
        (st'.waves w).vgprs l 1 = BitVec.ofNat 32 (4 * (w.val * 32 + l.val))) := by
  refine roofWgWP_of_readOnly
    (P := fun w ws => ∀ l : Fin 32, ws.vgprs l 1 = BitVec.ofNat 32 (4 * (w.val * 32 + l.val)))
    (fun w => by
      have hw := w.isLt
      have hShlBv : ∀ l : Fin 32,
          BitVec.ofNat 32 (w.val * 32 + l.val) <<< ((2#32).toNat % 32) =
            BitVec.ofNat 32 (4 * (w.val * 32 + l.val)) := fun l =>
        bv32_shl2_tid _ (by have := l.isLt; omega)
      dsimp only [ffThenPreAlu, ffThen, ffInner]
      roof_bv_exec [hv0 w, bv32_movk_f32_one]
      exact ⟨fun l => by roof_bv_peel; exact hShlBv l, by roof_bv_peel, by roof_bv_peel⟩)
    (fun _ hP _ _ w => hP w)

private theorem ffThenPreAll_wp {prog : Cdna3Program} {base exitId : Nat}
    {st1 : BvWorkgroupState 4 32} (outPtr : BitVec 64) (mode : BitVec 32) (wgX : Nat)
    (val0 : Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hHbm : st1.hbm = hbmInit)
    (hP : ∀ w : Fin 4, WavePostFmaInv outPtr mode wgX val0 w (st1.waves w)) :
    RoofWgWP prog base exitId ffThenPreAll (setAllWavesScc st1 true)
      (WgButterflyInv outPtr wgX val0 hbmInit 0) := by
  let st1T := setAllWavesScc st1 true
  let privOutA : Fin 4 → BvWavePriv 32 := fun w =>
    let ws := st1T.waves w
    { sgprs := fun r =>
        if r = 13 then natToF32Bits 1
        else if r = 12 then 1#32
        else if r = 14 then 0#32
        else if r = 15 then 7#32
        else ws.sgprs r
      vgprs := fun l r =>
        if r = 8 then natToF32Bits 1
        else if r = 1 then BitVec.ofNat 32 (4 * (w.val * 32 + l.val))
        else ws.vgprs l r
      agprs := ws.agprs
      scc := true }
  let ldsOutA : Fin 4 → Nat → BitVec 32 := fun w a =>
    if h : ∃ l : Fin 32, a = 4 * (w.val * 32 + l.val) then
      natToF32Bits (val0 (w.val * 32 + (Classical.choose h).val))
    else st1T.lds a
  dsimp only [ffThenPreAll, ffThen, ffInner]
  refine roofWgWP_of_ldsWrite ownedWaveLds ownedWaveLds_disj privOutA ldsOutA ?_ ?_
  · intro w ldsCur _
    have hwP := hP w
    have hw := w.isLt
    have hShl : ∀ l : Fin 32,
        (BitVec.ofNat 32 (w.val * 32 + l.val) <<< ((2#32).toNat % 32)).toNat =
          4 * (w.val * 32 + l.val) := fun l => bv32_shl2_tid_toNat _ (by have := l.isLt; omega)
    have hShlBv : ∀ l : Fin 32,
        BitVec.ofNat 32 (w.val * 32 + l.val) <<< ((2#32).toNat % 32) =
          BitVec.ofNat 32 (4 * (w.val * 32 + l.val)) := fun l =>
      bv32_shl2_tid _ (by have := l.isLt; omega)
    roof_bv_exec [hwP.v0, hwP.v3, hShl, bv32_movk_f32_one]
    refine ⟨by roof_bv_peel, ?_, ?_, ?_⟩
    · intro a ha
      exact bvWriteLanesNat_outside ldsCur _ _ (fun l heq => ha ⟨l, heq.symm⟩)
    · apply BvWavePriv.ext_fields
      · funext reg; dsimp only [privOutA, st1T, setAllWavesScc]
        split_ifs with h13 h12 h14 h15
        · subst h13; roof_bv_peel
        · subst h12; roof_bv_peel
        · subst h14; roof_bv_peel
        · subst h15; roof_bv_peel
        · roof_bv_peel
      · funext l reg; dsimp only [privOutA, st1T, setAllWavesScc]
        split_ifs with hr8 hr1
        · subst hr8; roof_bv_peel
        · subst hr1; roof_bv_peel; exact hShlBv l
        · roof_bv_peel
      · dsimp only [privOutA, st1T, setAllWavesScc]; roof_bv_peel
      · dsimp only [privOutA, st1T, setAllWavesScc]; roof_bv_peel; try decide
    · intro a ⟨l₀, hl₀⟩
      subst hl₀; dsimp only [ldsOutA]
      have hEx : ∃ l : Fin 32, 4 * (w.val * 32 + l₀.val) = 4 * (w.val * 32 + l.val) := ⟨l₀, rfl⟩
      split_ifs
      have hch := Classical.choose_spec hEx
      have hlEq : l₀ = Classical.choose hEx := Fin.ext (by omega)
      rw [← hlEq]
      exact bvWriteLanesNat_eq_of_inj ldsCur _ _ (fun l₁ l₂ heq => Fin.ext (by omega)) l₀
  · intro outLds hIn _
    refine ⟨hHbm, fun w => ?_, fun t ht => ?_⟩
    · have hwP := hP w
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      all_goals dsimp only [privOutA, st1T, setAllWavesScc]
      · simp [hwP.s10]
      · simp [hwP.s11]
      · simp
      · simp
      · simp
      · intro l; exact hwP.v0 l
      · intro l; rfl
      · intro l; exact hwP.v2 l
      · intro l; simp only [bSum]; exact hwP.v3 l
      · intro l; rfl
    · let w : Fin 4 := ⟨t / 32, by omega⟩
      let l : Fin 32 := ⟨t % 32, by omega⟩
      have hwt : w.val * 32 + l.val = t := by dsimp [w, l]; omega
      dsimp only
      rw [hIn w _ ⟨l, by rw [hwt]⟩]
      dsimp only [ldsOutA]
      have hEx : ∃ l' : Fin 32, 4 * t = 4 * (w.val * 32 + l'.val) := ⟨l, by rw [hwt]⟩
      rw [dif_pos hEx]
      have hch := Classical.choose_spec hEx
      simp only [bSum]
      rw [show w.val * 32 + (Classical.choose hEx).val = t by omega]

private theorem ffIterRead_wp {prog : Cdna3Program} {base exitId : Nat}
    (outPtr : BitVec 64) (wgX : Nat) (val0 : Nat → Nat)
    (hbmInit : BitVec 64 → BitVec 32) (hTotLt : (List.range 128).foldl (fun s j => s + val0 j) 0 < 2 ^ 24)
    (k : Nat) (hk : k < 7) (stB : BvWorkgroupState 4 32)
    (hB : WgButterflyInv outPtr wgX val0 hbmInit k stB) :
    RoofWgWP prog base exitId ffIterReadWithBar (setAllWavesScc stB true) (fun stMid =>
      stMid.hbm = hbmInit ∧ stMid.lds = stB.lds ∧
      ∀ w : Fin 4, WaveButterflyMidInv outPtr wgX val0 w k (stMid.waves w)) := by
  dsimp only [ffIterReadWithBar, ffLoopBody, ffThen, ffInner]
  refine roofWgWP_of_readOnly
    (P := fun w ws => WaveButterflyMidInv outPtr wgX val0 w k (privOfWaveState ws)) ?_
    (fun _ hMid _ _ => ⟨hB.hbm_eq, rfl, hMid⟩)
  intro w
  have hwB := hB.waves_inv w
  have hw := w.isLt
  have hXor : ∀ l : Fin 32,
      BitVec.ofNat 32 (2 ^ k) ^^^ BitVec.ofNat 32 (w.val * 32 + l.val) =
        BitVec.ofNat 32 ((w.val * 32 + l.val) ^^^ 2 ^ k) := fun l =>
    bv32_xor_comm_pow2 k (w.val * 32 + l.val) hk (by have := l.isLt; omega)
  have hXorAddr : ∀ l : Fin 32,
      ((BitVec.ofNat 32 (2 ^ k) ^^^ BitVec.ofNat 32 (w.val * 32 + l.val)) <<<
          ((2#32).toNat % 32)).toNat =
        4 * ((w.val * 32 + l.val) ^^^ 2 ^ k) := fun l => by
    rw [hXor l]; exact bv32_shl2_xor k _ hk (by have := l.isLt; omega)
  have hRead : ∀ l : Fin 32,
      stB.lds (4 * ((w.val * 32 + l.val) ^^^ 2 ^ k)) =
        natToF32Bits (bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k)) := by
    intro l; have := l.isLt
    exact hB.lds_vals _ (Nat.xor_lt_two_pow (n := 7) (by omega) (Nat.pow_lt_pow_right (by omega) hk))
  have hFmaStep : ∀ l : Fin 32,
      f32Fma (natToF32Bits (bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k)))
          (natToF32Bits 1)
        (natToF32Bits (bSum val0 k (w.val * 32 + l.val))) =
        natToF32Bits (bSum val0 (k + 1) (w.val * 32 + l.val)) := by
    intro l; have := l.isLt
    have h2k : 2 ^ k < 128 := Nat.pow_lt_pow_right (by omega) hk
    have hxLt : (w.val * 32 + l.val) ^^^ 2 ^ k < 128 := Nat.xor_lt_two_pow (n := 7) (by omega) h2k
    have h1 : bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k) < 2 ^ 24 :=
      Nat.lt_of_le_of_lt (bSum_le_total val0 k _ (by omega) hxLt) hTotLt
    have h3 : bSum val0 k ((w.val * 32 + l.val) ^^^ 2 ^ k) * 1 +
        bSum val0 k (w.val * 32 + l.val) < 2 ^ 24 := by
      have hsum : bSum val0 (k + 1) (w.val * 32 + l.val) < 2 ^ 24 :=
        Nat.lt_of_le_of_lt (bSum_le_total val0 (k + 1) _ (by omega) (by omega)) hTotLt
      simp only [bSum] at hsum; omega
    rw [f32Fma_nat _ 1 _ h1 (by decide) h3, Nat.mul_one, Nat.add_comm]; rfl
  roof_bv_exec [hwB.s10, hwB.s11, hwB.s12, hwB.s14, hwB.s15,
    hwB.v0, hwB.v1, hwB.v2, hwB.v3, hwB.v8, hXorAddr, hRead, hFmaStep]
  refine ⟨⟨by roof_bv_peel; exact hwB.s10, by roof_bv_peel; exact hwB.s11,
           by roof_bv_peel; exact hwB.s12, by roof_bv_peel; exact hwB.s14,
           by roof_bv_peel; exact hwB.s15,
           fun l => by roof_bv_peel; exact hwB.v0 l,
           fun l => by roof_bv_peel; exact hwB.v1 l,
           fun l => by roof_bv_peel; exact hwB.v2 l,
           fun l => by roof_bv_peel,
           fun l => by roof_bv_peel; exact hwB.v8 l⟩,
          by roof_bv_peel, by roof_bv_peel⟩

private theorem ffIterRest_wp {prog : Cdna3Program} {base exitId : Nat}
    (outPtr : BitVec 64) (wgX : Nat) (val0 : Nat → Nat)
    (hbmInit : BitVec 64 → BitVec 32) (k : Nat) (hk : k < 7)
    (stMid : BvWorkgroupState 4 32)
    (hHbm : stMid.hbm = hbmInit)
    (hMid : ∀ w : Fin 4, WaveButterflyMidInv outPtr wgX val0 w k (stMid.waves w)) :
    RoofWgWP prog base exitId ffIterRest stMid (fun stEnd =>
      WgButterflyInv outPtr wgX val0 hbmInit (k + 1) (bumpAllWavesIter stEnd 14)) := by
  let privOutB : Fin 4 → BvWavePriv 32 := fun w =>
    let ws := stMid.waves w
    { sgprs := fun r => if r = 12 then BitVec.ofNat 32 (2 ^ (k + 1)) else ws.sgprs r
      vgprs := ws.vgprs
      agprs := ws.agprs
      scc := decide (ws.sgprs 12 <<< (1 &&& 31) ≠ 0#32) }
  let ldsOutB : Fin 4 → Nat → BitVec 32 := fun w a =>
    if h : ∃ l : Fin 32, a = 4 * (w.val * 32 + l.val) then
      natToF32Bits (bSum val0 (k + 1) (w.val * 32 + (Classical.choose h).val))
    else stMid.lds a
  dsimp only [ffIterRest, ffLoopBody, ffThen, ffInner]
  refine roofWgWP_of_ldsWrite ownedWaveLds ownedWaveLds_disj privOutB ldsOutB ?_ ?_
  · intro w ldsCur _
    have hwM := hMid w
    have hw := w.isLt
    have hV1Nat : ∀ l : Fin 32,
        (BitVec.ofNat 32 (4 * (w.val * 32 + l.val))).toNat = 4 * (w.val * 32 + l.val) := by
      intro l; have := l.isLt; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
    roof_bv_exec [hwM.s10, hwM.s11, hwM.s12, hwM.s14, hwM.s15, hwM.v1, hwM.v3, hV1Nat]
    refine ⟨by roof_bv_peel, ?_, ?_, ?_⟩
    · intro a ha
      exact bvWriteLanesNat_outside ldsCur _ _ (fun l heq => ha ⟨l, heq.symm⟩)
    · apply BvWavePriv.ext_fields
      · funext reg; dsimp only [privOutB]
        split_ifs with h12
        · subst h12; roof_bv_peel; exact bv32_shl1_pow2 k hk
        · roof_bv_peel
      · dsimp only [privOutB]; roof_bv_peel
      · dsimp only [privOutB]; roof_bv_peel
      · dsimp only [privOutB]; roof_bv_peel; with_unfolding_all rfl
    · intro a ⟨l₀, hl₀⟩
      subst hl₀; dsimp only [ldsOutB]
      have hEx : ∃ l : Fin 32, 4 * (w.val * 32 + l₀.val) = 4 * (w.val * 32 + l.val) := ⟨l₀, rfl⟩
      split_ifs
      have hch := Classical.choose_spec hEx
      have hlEq : l₀ = Classical.choose hEx := Fin.ext (by omega)
      rw [← hlEq, bvWriteLanesNat_eq_of_inj ldsCur _ _ (fun l₁ l₂ heq => Fin.ext (by omega)) l₀]
  · intro outLdsB hInB _
    refine ⟨by dsimp only [bumpAllWavesIter]; exact hHbm, fun w => ?_, fun t ht => ?_⟩
    · have hwM := hMid w
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      all_goals dsimp only [bumpAllWavesIter, privOutB]
      · simp; exact hwM.s10
      · simp; exact hwM.s11
      · simp
      · simp [hwM.s14]; roof_bv_word
      · simp; exact hwM.s15
      · intro l; exact hwM.v0 l
      · intro l; exact hwM.v1 l
      · intro l; exact hwM.v2 l
      · intro l; exact hwM.v3 l
      · intro l; exact hwM.v8 l
    · dsimp only [bumpAllWavesIter]
      let w : Fin 4 := ⟨t / 32, by omega⟩
      let l : Fin 32 := ⟨t % 32, by omega⟩
      have hwt : w.val * 32 + l.val = t := by dsimp [w, l]; omega
      rw [hInB w _ ⟨l, by rw [hwt]⟩]
      dsimp only [ldsOutB]
      have hEx : ∃ l' : Fin 32, 4 * t = 4 * (w.val * 32 + l'.val) := ⟨l, by rw [hwt]⟩
      split_ifs
      have hch := Classical.choose_spec hEx
      rw [show w.val * 32 + (Classical.choose hEx).val = t by omega]

private theorem ffLdsWrite1_fp {st : BvWorkgroupState 4 32} (g : GStmt)
    (hStr : IsStraightGStmt g = true) (hBar : g.hasBarrier = false)
    (hF1 : g.checkAll (fun ins => !instrWritesVgpr ins 1) (fun _ => true) = true)
    (hMem : g.checkAll (isFramedDsWrite 1 (fun w ofs => w == .b32 && ofs == 0)) (fun _ => true) = true)
    (hv1 : ∀ (w : Fin 4) (l : Fin 32), (st.waves w).vgprs l 1 = BitVec.ofNat 32 (4 * (w.val * 32 + l.val))) :
    EpochFpOk ownedWaveLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
      (straightTrace 32 g) st := by
  have hT := gtrace_straight (W := 32) hStr st
  have hFp0 := EpochFpOk.dsWrite_frame 1 (fun w ofs => w == .b32 && ofs == 0) hT hBar hF1 hMem
  refine hFp0.mono (fun u a h => ?_) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
  rcases h with ⟨wd, ofs, hP, l, d, hd, rfl⟩
  simp only [Bool.and_eq_true, beq_iff_eq] at hP
  obtain ⟨rfl, rfl⟩ := hP
  have hd0 : d = 0 := by simpa [GWidth.dwords] using hd
  subst hd0
  rw [hv1 u l, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by have := u.isLt; have := l.isLt; omega)]
  exact ⟨l, by omega⟩

private theorem ffButterflyLoop_trace_drf
    (outPtr : BitVec 64) (wgX : Nat) (val0 : Nat → Nat)
    (hbound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hbmInit : BitVec 64 → BitVec 32)
    (hTotLt : (List.range 128).foldl (fun s j => s + val0 j) 0 < 2 ^ 24) :
    ∀ (rem k : Nat), k + rem = 7 →
      ∀ (pre : MProg 32) (stEpoch : BvWorkgroupState 4 32),
        EpochFpOk (fun _ _ => False) (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
          pre stEpoch →
        WgButterflyInv outPtr wgX val0 hbmInit k (MProg.lockRun pre stEpoch) →
        ∃ trLoop : MProg 32,
          GTrace (.forRange "butterfly_128" 14 15 (.const 7) ffLoopBody)
            (MProg.lockRun pre stEpoch) trLoop ∧
          DrfAlongLockstep (pre ++ trLoop ++ straightTrace 32 ffThenStore) stEpoch ∧
          let stF := MProg.lockRun (pre ++ trLoop ++ straightTrace 32 ffThenStore) stEpoch
          (∀ t : Fin 128,
            stF.hbm (elemAddr64 outPtr wgX t.val) =
              natToF32Bits ((List.range 128).foldl (fun s j => s + val0 j) 0)) ∧
          (∀ a : BitVec 64, ¬ ctaOutAddrs64 outPtr wgX a → stF.hbm a = hbmInit a) := by
  intro rem
  induction rem with
  | zero =>
      intro k hk pre stEpoch hPreFp hInv7
      have hk7 : k = 7 := by omega
      subst hk7
      let st7 := MProg.lockRun pre stEpoch
      have hExitCond : ∀ w : Fin 4, ¬ (st7.waves w).sgprs 14 < (st7.waves w).sgprs 15 := by
        intro w
        rw [(hInv7.waves_inv w).s14, (hInv7.waves_inv w).s15, BitVec.lt_def]
        decide
      have hTLoop : GTrace (.forRange "butterfly_128" 14 15 (.const 7) ffLoopBody) st7
          [MItem.op (privOp (privSetScc false))] := GTrace.forRange_exit hExitCond
      let st7F := setAllWavesScc st7 false
      have hRunScc : MProg.lockRun [MItem.op (privOp (privSetScc false))] st7 = st7F :=
        MProg.lockRun_setScc false st7
      have hFpStore := ffStore_fp (st := st7F) outPtr wgX hbound
        (fun w => (hInv7.waves_inv w).s10)
        (fun w => (hInv7.waves_inv w).s11)
        (fun w => (hInv7.waves_inv w).v2)
      have hDrfStore : DrfAlongLockstep (straightTrace 32 ffThenStore) st7F :=
        hFpStore.drf (fun _ _ _ _ h => False.elim h)
          (fun u₁ u₂ a hne hw => ⟨fun h => h, ownedWaveHbm_disj outPtr wgX hbound u₁ u₂ a hne hw⟩)
      have ⟨_, hOut, hFrame⟩ := roofWgWP_linear_lockRun (by decide) (s := ffThenStore)
        (by decide) (by decide)
        (ffThenStore_wp (st := st7F) outPtr wgX hbound hbmInit hInv7.hbm_eq
          (fun _ => (List.range 128).foldl (fun s j => s + val0 j) 0)
          (fun w => (hInv7.waves_inv w).s10)
          (fun w => (hInv7.waves_inv w).s11)
          (fun w => (hInv7.waves_inv w).v2)
          (fun w l => by
            dsimp only [st7F, setAllWavesScc]
            rw [(hInv7.waves_inv w).v3 l]
            exact congrArg natToF32Bits
              (bSum_eq_range_sum val0 7 (w.val * 32 + l.val) (by have := w.isLt; have := l.isLt; omega))))
        hDrfStore
      have hFpAll : EpochFpOk (fun _ _ => False) (fun _ _ => False)
          (ownedWaveHbm outPtr wgX) (fun _ _ => False)
          (pre ++ [MItem.op (privOp (privSetScc false))] ++ straightTrace 32 ffThenStore) stEpoch := by
        refine ((hPreFp.mono (fun _ _ h => h) (fun _ _ h => h)
          (fun _ _ h => False.elim h) (fun _ _ h => h)).append
          (EpochFpOk.privOp _ _ _ _ _ st7)).append ?_
        rwa [MProg.lockRun_append, hRunScc]
      have hDrfAll := hFpAll.drf (fun _ _ _ _ h => False.elim h)
        (fun u₁ u₂ a hne hw => ⟨fun h => h, ownedWaveHbm_disj outPtr wgX hbound u₁ u₂ a hne hw⟩)
      refine ⟨[MItem.op (privOp (privSetScc false))], hTLoop, hDrfAll, ?_⟩
      dsimp only
      rw [MProg.lockRun_append, MProg.lockRun_append, hRunScc]
      exact ⟨hOut, hFrame⟩
  | succ r ih =>
      intro k hkr pre stEpoch hPreFp hInvK
      have hk : k < 7 := by omega
      let stK := MProg.lockRun pre stEpoch
      have hCond : ∀ w : Fin 4, (stK.waves w).sgprs 14 < (stK.waves w).sgprs 15 := by
        intro w
        rw [(hInvK.waves_inv w).s14, (hInvK.waves_inv w).s15, BitVec.lt_def,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by decide)]
        exact hk
      let stKT := setAllWavesScc stK true
      -- Read half + first barrier (`ffIterReadWithBar`):
      have hTR := gtrace_straight (W := 32) (s := ffIterRead) (by decide) stKT
      have hDrfRWB : DrfAlongLockstep (stripTrace 32 ffIterReadWithBar) stKT := by
        have hEq : stripTrace 32 ffIterReadWithBar = straightTrace 32 ffIterRead := by rfl
        rw [hEq]
        exact DrfAlongLockstep.of_readOnly hTR (by decide) (by decide)
      have ⟨hTRWB, hMidHbm, _, hMidInv⟩ := roofWgWP_straight_lockRun (by decide)
        (s := ffIterReadWithBar) (by decide)
        (ffIterRead_wp outPtr wgX val0 hbmInit hTotLt k hk stK hInvK) hDrfRWB
      let stMid := MProg.lockRun (straightTrace 32 ffIterReadWithBar) stKT
      -- Write half + second barrier + shift (`ffIterRest`):
      have hFpW : EpochFpOk ownedWaveLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 ffIterWrite) stMid :=
        ffLdsWrite1_fp ffIterWrite (by decide) (by decide) (by decide) (by decide)
          (fun w l => (hMidInv w).v1 l)
      have hDrfW : DrfAlongLockstep (straightTrace 32 ffIterWrite) stMid :=
        hFpW.drf (fun u₁ u₂ a hne hw => ⟨fun h => h, ownedWaveLds_disj u₁ u₂ a hne hw⟩)
          (fun _ _ _ _ h => False.elim h)
      let stAfterW := MProg.lockRun (straightTrace 32 ffIterWrite) stMid
      have hTS := gtrace_straight (W := 32) (s := ffIterShift) (by decide) stAfterW
      have hFpS : EpochFpOk (fun _ _ => False) (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 ffIterShift) stAfterW :=
        EpochFpOk.of_noMem hTS (by decide) (by decide)
      have hStripRest : stripTrace 32 ffIterRest =
          straightTrace 32 ffIterWrite ++ straightTrace 32 ffIterShift := rfl
      have hDrfRest : DrfAlongLockstep (stripTrace 32 ffIterRest) stMid := by
        rw [hStripRest]
        exact (hFpW.append (hFpS.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h))).drf
          (fun u₁ u₂ a hne hw => ⟨fun h => h, ownedWaveLds_disj u₁ u₂ a hne hw⟩)
          (fun _ _ _ _ h => False.elim h)
      have ⟨hTRest, hNextInv⟩ := roofWgWP_straight_lockRun (by decide)
        (s := ffIterRest) (by decide)
        (ffIterRest_wp outPtr wgX val0 hbmInit k hk stMid hMidHbm hMidInv) hDrfRest
      have hTB : GTrace ffLoopBody stKT
          (straightTrace 32 ffIterReadWithBar ++ straightTrace 32 ffIterRest) :=
        gtrace_splitSeqAt 6 ffLoopBody (by decide) (by decide) hTRWB hTRest
      let preNext : MProg 32 :=
        straightTrace 32 ffIterShift ++ [MItem.op (privOp (privBumpIter 14))]
      have hFpPreNext : EpochFpOk (fun _ _ => False) (fun _ _ => False)
          (fun _ _ => False) (fun _ _ => False) preNext stAfterW :=
        hFpS.append (EpochFpOk.privOp _ _ _ _ _ _)
      have hRunRestEq :
          bumpAllWavesIter (MProg.lockRun (straightTrace 32 ffIterRest) stMid) 14 =
            MProg.lockRun preNext stAfterW := by
        have hStrRest : straightTrace 32 ffIterRest =
            straightTrace 32 ffIterWrite ++ MItem.barrier :: straightTrace 32 ffIterShift := rfl
        rw [hStrRest, MProg.lockRun_append, MProg.lockRun_cons_barrier]
        dsimp only [preNext, stAfterW]
        rw [MProg.lockRun_append, MProg.lockRun_bumpIter]
      have hNextInv' : WgButterflyInv outPtr wgX val0 hbmInit (k + 1)
          (MProg.lockRun preNext stAfterW) := by
        rwa [← hRunRestEq]
      obtain ⟨trTail, hTTail, hDrfTail, hPostTail⟩ :=
        ih (k + 1) (by omega) preNext stAfterW hFpPreNext hNextInv'
      have hTBodyRunEq :
          bumpAllWavesIter (MProg.lockRun
            (straightTrace 32 ffIterReadWithBar ++ straightTrace 32 ffIterRest) stKT) 14 =
          MProg.lockRun preNext stAfterW := by
        rw [MProg.lockRun_append]; exact hRunRestEq
      have hTTail' : GTrace (.forRange "butterfly_128" 14 15 (.const 7) ffLoopBody)
          (bumpAllWavesIter (MProg.lockRun
            (straightTrace 32 ffIterReadWithBar ++ straightTrace 32 ffIterRest) stKT) 14) trTail := by
        rwa [hTBodyRunEq]
      let trLoop := MItem.op (privOp (privSetScc true)) ::
        ((straightTrace 32 ffIterReadWithBar ++ straightTrace 32 ffIterRest) ++
          MItem.op (privOp (privBumpIter 14)) :: trTail)
      have hTLoop : GTrace (.forRange "butterfly_128" 14 15 (.const 7) ffLoopBody) stK trLoop :=
        GTrace.forRange_iter hCond hTB hTTail'
      -- Assemble DRF across the two barriers of iteration `k`:
      have hStrRWB : straightTrace 32 ffIterReadWithBar =
          straightTrace 32 ffIterRead ++ [MItem.barrier] := rfl
      have hStrRest : straightTrace 32 ffIterRest =
          straightTrace 32 ffIterWrite ++ MItem.barrier :: straightTrace 32 ffIterShift := rfl
      have hFpEp1 : EpochFpOk (fun _ _ => False) (fun _ _ => True)
          (fun _ _ => False) (fun _ _ => False)
          (pre ++ [MItem.op (privOp (privSetScc true))] ++ straightTrace 32 ffIterRead) stEpoch := by
        refine ((hPreFp.mono (fun _ _ h => h) (fun _ _ _ => trivial)
          (fun _ _ h => h) (fun _ _ h => h)).append
          (EpochFpOk.privOp _ _ _ _ _ stK)).append ?_
        have hRun1 : MProg.lockRun (pre ++ [MItem.op (privOp (privSetScc true))]) stEpoch = stKT := by
          rw [MProg.lockRun_append, MProg.lockRun_setScc]
        rw [hRun1]
        have hFpR := EpochFpOk.of_flags false true false false hTR (by decide) (by decide)
        exact hFpR.mono (fun _ _ h => Bool.noConfusion h) (fun _ _ _ => trivial)
          (fun _ _ h => Bool.noConfusion h) (fun _ _ h => Bool.noConfusion h)
      have hDrfEp1 := hFpEp1.drf (fun _ _ _ _ h => False.elim h) (fun _ _ _ _ h => False.elim h)
      have hRunEp1 : MProg.lockRun
          (pre ++ [MItem.op (privOp (privSetScc true))] ++ straightTrace 32 ffIterRead) stEpoch =
          stMid := by
        rw [MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_setScc]
        dsimp only [stMid]
        rw [hStrRWB, MProg.lockRun_append, MProg.lockRun_barrier]
      have hListEq :
          pre ++ trLoop ++ straightTrace 32 ffThenStore =
          (pre ++ [MItem.op (privOp (privSetScc true))] ++ straightTrace 32 ffIterRead) ++
            MItem.barrier ::
              (straightTrace 32 ffIterWrite ++
                MItem.barrier :: (preNext ++ trTail ++ straightTrace 32 ffThenStore)) := by
        dsimp only [trLoop, preNext]
        rw [hStrRWB, hStrRest]
        simp [List.append_assoc]
      have hDrfAfterBar1 :
          DrfAlongLockstep
            (straightTrace 32 ffIterWrite ++
              MItem.barrier :: (preNext ++ trTail ++ straightTrace 32 ffThenStore)) stMid :=
        DrfAlongLockstep.append_barrier hDrfW hDrfTail
      have hDrfFull : DrfAlongLockstep (pre ++ trLoop ++ straightTrace 32 ffThenStore) stEpoch := by
        rw [hListEq]
        refine DrfAlongLockstep.append_barrier hDrfEp1 ?_
        rwa [hRunEp1]
      refine ⟨trLoop, hTLoop, hDrfFull, ?_⟩
      dsimp only at hPostTail ⊢
      have hStateEq :
          MProg.lockRun (pre ++ trLoop ++ straightTrace 32 ffThenStore) stEpoch =
          MProg.lockRun (preNext ++ trTail ++ straightTrace 32 ffThenStore) stAfterW := by
        rw [hListEq, MProg.lockRun_append, MProg.lockRun_cons_barrier, hRunEp1,
            MProg.lockRun_append, MProg.lockRun_cons_barrier]
      rwa [hStateEq]

/-- **`LockTraceCert` for 4-Wave `FusedFmaReduceRdna3`.** -/
theorem fusedFmaReduceRdna3_lockTraceCert
    (G wgX : Nat) (aPtr bPtr cPtr outPtr : BitVec 64) (mode wgY wgZ : BitVec 32)
    (hwgX : wgX < G) (hG : G < 2 ^ 18)
    (aAt bAt cAt : Nat → Nat)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA : ∀ t : Fin 128, hbmInit (elemAddr64 aPtr wgX t.val) = natToF32Bits (aAt t.val))
    (hB : ∀ t : Fin 128, hbmInit (elemAddr64 bPtr wgX t.val) = natToF32Bits (bAt t.val))
    (hC : ∀ t : Fin 128, hbmInit (elemAddr64 cPtr wgX t.val) = natToF32Bits (cAt t.val))
    (hElemLt : ∀ t : Fin 128,
      aAt t.val < 2 ^ 24 ∧ bAt t.val < 2 ^ 24 ∧ cAt t.val < 2 ^ 24 ∧
      aAt t.val * bAt t.val + cAt t.val < 2 ^ 24)
    (hSumLt : mode ≠ 0#32 →
      (List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0 < 2 ^ 24)
    (hSep : mode = 0#32 → ∀ t₁ t₂ : Fin 128, t₁ ≠ t₂ →
      elemAddr64 outPtr wgX t₁.val ≠ elemAddr64 aPtr wgX t₂.val ∧
      elemAddr64 outPtr wgX t₁.val ≠ elemAddr64 bPtr wgX t₂.val ∧
      elemAddr64 outPtr wgX t₁.val ≠ elemAddr64 cPtr wgX t₂.val) :
    let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
    let st₀ := abiInitBvWorkgroupState 4 32 FusedFmaReduceRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 wgX) wgY wgZ
    LockTraceCert FusedFmaReduceRdna3.kernel st₀ (fun stF =>
      (∀ t : Fin 128,
        if mode ≠ 0#32 then
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits ((List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0)
        else
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits (aAt t.val * bAt t.val + cAt t.val)) ∧
      (∀ a : BitVec 64, ¬ ctaOutAddrs64 outPtr wgX a → stF.hbm a = hbmInit a)) := by
  intro ka st₀
  let val0 : Nat → Nat := fun j => aAt j * bAt j + cAt j
  have hbound : 4 * (wgX * 128 + 128) < 2 ^ 32 := by omega
  have h128wg : 128 * wgX < 2 ^ 32 := by omega
  have hFpPro := ffProlog_fp G wgX aPtr bPtr cPtr outPtr mode wgY wgZ hbound h128wg hbmInit
  have hDrfPro : DrfAlongLockstep (straightTrace 32 ffProlog) st₀ :=
    hFpPro.drf (fun _ _ _ _ h => False.elim h) (fun _ _ _ _ h => False.elim h)
  have ⟨hTPro, hHbm1, hP1⟩ := roofWgWP_linear_lockRun (by decide) (s := ffProlog)
    (by decide) (by decide)
    (ffProlog_wp G wgX aPtr bPtr cPtr outPtr mode wgY wgZ hbound h128wg
      aAt bAt cAt hbmInit hA hB hC hElemLt) hDrfPro
  let st1 := MProg.lockRun (straightTrace 32 ffProlog) st₀
  by_cases hm : mode = 0#32
  · -- `mode = 0`: else branch (direct elementwise store)
    have hCondF : ∀ w : Fin 4, (st1.waves w).sgprs 12 = 0#32 := fun w => by
      rw [(hP1 w).s12, hm]
    let st1F := setAllWavesScc st1 false
    have hTElse := gtrace_straight (W := 32) (s := ffElse) (by decide) st1F
    have hElseEq : ffElse = ffThenStore := rfl
    have hFpStore : EpochFpOk (fun _ _ => False) (fun _ _ => False)
        (ownedWaveHbm outPtr wgX) (fun _ _ => False) (straightTrace 32 ffElse) st1F := by
      rw [hElseEq]
      exact ffStore_fp (st := st1F) outPtr wgX hbound
        (fun w => (hP1 w).s10) (fun w => (hP1 w).s11) (fun w => (hP1 w).v2)
    have hDrfStore : DrfAlongLockstep (straightTrace 32 ffElse) st1F :=
      hFpStore.drf (fun _ _ _ _ h => False.elim h)
        (fun u₁ u₂ a hne hw => ⟨fun h => h, ownedWaveHbm_disj outPtr wgX hbound u₁ u₂ a hne hw⟩)
    have ⟨_, hOut, hFrame⟩ := roofWgWP_linear_lockRun (by decide) (s := ffThenStore)
      (by decide) (by decide)
      (ffThenStore_wp (st := st1F) outPtr wgX hbound hbmInit hHbm1 val0
        (fun w => (hP1 w).s10) (fun w => (hP1 w).s11) (fun w => (hP1 w).v2) (fun w => (hP1 w).v3))
      (by rwa [← hElseEq])
    have hTIf : GTrace (.ifScalar "reduce_mode" 12 ffThen ffElse) st1
        (MItem.op (privOp (privSetScc false)) :: straightTrace 32 ffElse) :=
      GTrace.ifScalar_false hCondF hTElse
    have hTInner : GTrace ffInner st₀
        (straightTrace 32 ffProlog ++
          (MItem.op (privOp (privSetScc false)) :: straightTrace 32 ffElse)) :=
      gtrace_splitSeqAt 15 ffInner (by decide) (by decide) hTPro hTIf
    have hFpFull : EpochFpOk (fun _ _ => False) (fun _ _ => False)
        (ownedWaveHbm outPtr wgX) (ownedWaveInHbm aPtr bPtr cPtr wgX)
        (straightTrace 32 ffProlog ++
          [MItem.op (privOp (privSetScc false))] ++ straightTrace 32 ffElse) st₀ := by
      refine ((hFpPro.mono (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => False.elim h) (fun _ _ h => h)).append
        (EpochFpOk.privOp _ _ _ _ _ st1)).append ?_
      rw [MProg.lockRun_append, MProg.lockRun_setScc]
      exact hFpStore.mono (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => False.elim h)
    have hDrfFull := hFpFull.drf (fun _ _ _ _ h => False.elim h) (fun u₁ u₂ a hne hw => by
      refine ⟨?_, ownedWaveHbm_disj outPtr wgX hbound u₁ u₂ a hne hw⟩
      rcases hw with ⟨l₁, rfl⟩
      rintro ⟨l₂, hIn⟩
      have hneT : (⟨u₁.val * 32 + l₁.val, by have := u₁.isLt; have := l₁.isLt; omega⟩ : Fin 128) ≠
          ⟨u₂.val * 32 + l₂.val, by have := u₂.isLt; have := l₂.isLt; omega⟩ := by
        intro heq
        have hv := congrArg Fin.val heq; dsimp only at hv
        have := l₁.isLt; have := l₂.isLt
        exact hne (Fin.ext (by omega))
      obtain ⟨h1, h2, h3⟩ := hSep hm _ _ hneT
      rcases hIn with hEq | hEq | hEq
      · exact h1 hEq
      · exact h2 hEq
      · exact h3 hEq)
    refine ⟨_, GTrace.ctaGrid hTInner, by simpa [List.append_assoc] using hDrfFull, ?_⟩
    have hRunEq : MProg.lockRun
        (straightTrace 32 ffProlog ++
          (MItem.op (privOp (privSetScc false)) :: straightTrace 32 ffElse)) st₀ =
        MProg.lockRun (straightTrace 32 ffThenStore) st1F := by
      rw [MProg.lockRun_append, MProg.lockRun_cons_setScc, hElseEq]
    rw [hRunEq]
    refine ⟨fun t => ?_, hFrame⟩
    simp only [hm, ne_eq, not_true_eq_false, ↓reduceIte]
    exact hOut t
  · -- `mode ≠ 0`: then branch (LDS staging + 7-stage butterfly reduction)
    have hCondT : ∀ w : Fin 4, (st1.waves w).sgprs 12 ≠ 0#32 := fun w => by
      rw [(hP1 w).s12]; exact hm
    let st1T := setAllWavesScc st1 true
    -- Pre-barrier ALU + LDS write:
    have hTAlu := gtrace_straight (W := 32) (s := ffThenPreAlu) (by decide) st1T
    have hFpAlu := EpochFpOk.of_noMem hTAlu (by decide) (by decide)
    have ⟨_, hv1Mid⟩ := roofWgWP_linear_lockRun (by decide) (s := ffThenPreAlu)
      (by decide) (by decide)
      (ffThenPreAlu_wp (st := st1T) (fun w => (hP1 w).v0))
      (DrfAlongLockstep.of_readOnly hTAlu (by decide) (by decide))
    let stAlu := MProg.lockRun (straightTrace 32 ffThenPreAlu) st1T
    have hFpPreW : EpochFpOk ownedWaveLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
        (straightTrace 32 ffThenPreWrite) stAlu :=
      ffLdsWrite1_fp ffThenPreWrite (by decide) (by decide) (by decide) (by decide) hv1Mid
    let stAfterPreW := MProg.lockRun (straightTrace 32 ffThenPreWrite) stAlu
    have hTPostInit := gtrace_straight (W := 32) (s := ffThenPostBarInit) (by decide) stAfterPreW
    have hFpPostInit := EpochFpOk.of_noMem hTPostInit (by decide) (by decide)
    have hStripPreAll : stripTrace 32 ffThenPreAll =
        straightTrace 32 ffThenPreAlu ++ straightTrace 32 ffThenPreWrite ++
          straightTrace 32 ffThenPostBarInit := rfl
    have hDrfPreAll : DrfAlongLockstep (stripTrace 32 ffThenPreAll) st1T := by
      rw [hStripPreAll]
      have hFp12 : EpochFpOk ownedWaveLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 ffThenPreAlu ++ straightTrace 32 ffThenPreWrite) st1T :=
        (hFpAlu.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h)).append hFpPreW
      have hFp123 : EpochFpOk ownedWaveLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => False)
          ((straightTrace 32 ffThenPreAlu ++ straightTrace 32 ffThenPreWrite) ++
            straightTrace 32 ffThenPostBarInit) st1T := by
        refine hFp12.append ?_
        rw [MProg.lockRun_append]
        exact hFpPostInit.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h)
      exact hFp123.drf (fun u₁ u₂ a hne hw => ⟨fun h => h, ownedWaveLds_disj u₁ u₂ a hne hw⟩)
        (fun _ _ _ _ h => False.elim h)
    have ⟨hTPreAll, hInv0⟩ := roofWgWP_straight_lockRun (by decide)
      (s := ffThenPreAll) (by decide)
      (ffThenPreAll_wp outPtr mode wgX val0 hbmInit hHbm1 hP1) hDrfPreAll
    have hStrPreAll : straightTrace 32 ffThenPreAll =
        straightTrace 32 ffThenPreAlu ++ straightTrace 32 ffThenPreWrite ++
          MItem.barrier :: straightTrace 32 ffThenPostBarInit := rfl
    have hRunPreAllEq : MProg.lockRun (straightTrace 32 ffThenPreAll) st1T =
        MProg.lockRun (straightTrace 32 ffThenPostBarInit) stAfterPreW := by
      rw [hStrPreAll, MProg.lockRun_append, MProg.lockRun_cons_barrier, MProg.lockRun_append]
    rw [hRunPreAllEq] at hInv0
    obtain ⟨trLoop, hTLoop, hDrfAfterBar0, hOut, hFrame⟩ :=
      ffButterflyLoop_trace_drf outPtr wgX val0 hbound hbmInit (hSumLt hm) 7 0 rfl
        (straightTrace 32 ffThenPostBarInit) stAfterPreW hFpPostInit hInv0
    have hTStore := gtrace_straight (W := 32) (s := ffThenStore) (by decide)
      (MProg.lockRun trLoop (MProg.lockRun (straightTrace 32 ffThenPostBarInit) stAfterPreW))
    have hTThenTail : GTrace (splitSeqAt 10 ffThen).2
        (MProg.lockRun (straightTrace 32 ffThenPreAll) st1T)
        (trLoop ++ straightTrace 32 ffThenStore) := by
      rw [hRunPreAllEq]
      exact GTrace.seq hTLoop hTStore
    have hTThen : GTrace ffThen st1T
        (straightTrace 32 ffThenPreAll ++ (trLoop ++ straightTrace 32 ffThenStore)) :=
      gtrace_splitSeqAt 10 ffThen (by decide) (by decide) hTPreAll hTThenTail
    have hTIf : GTrace (.ifScalar "reduce_mode" 12 ffThen ffElse) st1
        (MItem.op (privOp (privSetScc true)) ::
          (straightTrace 32 ffThenPreAll ++ (trLoop ++ straightTrace 32 ffThenStore))) :=
      GTrace.ifScalar_true hCondT hTThen
    have hTInner : GTrace ffInner st₀
        (straightTrace 32 ffProlog ++
          (MItem.op (privOp (privSetScc true)) ::
            (straightTrace 32 ffThenPreAll ++ (trLoop ++ straightTrace 32 ffThenStore)))) :=
      gtrace_splitSeqAt 15 ffInner (by decide) (by decide) hTPro hTIf
    -- Epoch 0 (`prolog ++ [setScc true] ++ preAlu ++ preWrite`) before first barrier:
    have hFpEp0 : EpochFpOk ownedWaveLds (fun _ _ => False) (fun _ _ => False)
        (ownedWaveInHbm aPtr bPtr cPtr wgX)
        (((straightTrace 32 ffProlog ++ [MItem.op (privOp (privSetScc true))]) ++
            straightTrace 32 ffThenPreAlu) ++ straightTrace 32 ffThenPreWrite) st₀ := by
      have h1 : EpochFpOk ownedWaveLds (fun _ _ => False) (fun _ _ => False)
          (ownedWaveInHbm aPtr bPtr cPtr wgX)
          (straightTrace 32 ffProlog ++ [MItem.op (privOp (privSetScc true))]) st₀ :=
        (hFpPro.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h)).append (EpochFpOk.privOp _ _ _ _ _ st1)
      have hRun1 : MProg.lockRun
          (straightTrace 32 ffProlog ++ [MItem.op (privOp (privSetScc true))]) st₀ = st1T := by
        rw [MProg.lockRun_append, MProg.lockRun_setScc]
      have h2 := h1.append (by
        rw [hRun1]
        exact hFpAlu.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => False.elim h))
      refine h2.append ?_
      rw [MProg.lockRun_append, hRun1]
      exact hFpPreW.mono (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => False.elim h)
    have hDrfEp0 := hFpEp0.drf
      (fun u₁ u₂ a hne hw => ⟨fun h => h, ownedWaveLds_disj u₁ u₂ a hne hw⟩)
      (fun _ _ _ _ h => False.elim h)
    have hRunEp0 : MProg.lockRun
        (((straightTrace 32 ffProlog ++ [MItem.op (privOp (privSetScc true))]) ++
            straightTrace 32 ffThenPreAlu) ++ straightTrace 32 ffThenPreWrite) st₀ =
        stAfterPreW := by
      rw [MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_setScc]
    have hListEq :
        straightTrace 32 ffProlog ++
          (MItem.op (privOp (privSetScc true)) ::
            (straightTrace 32 ffThenPreAll ++ (trLoop ++ straightTrace 32 ffThenStore))) =
        (((straightTrace 32 ffProlog ++ [MItem.op (privOp (privSetScc true))]) ++
            straightTrace 32 ffThenPreAlu) ++ straightTrace 32 ffThenPreWrite) ++
          MItem.barrier ::
            (straightTrace 32 ffThenPostBarInit ++ trLoop ++ straightTrace 32 ffThenStore) := by
      rw [hStrPreAll]; simp [List.append_assoc]
    have hDrfFull : DrfAlongLockstep
        (straightTrace 32 ffProlog ++
          (MItem.op (privOp (privSetScc true)) ::
            (straightTrace 32 ffThenPreAll ++ (trLoop ++ straightTrace 32 ffThenStore)))) st₀ := by
      rw [hListEq]
      refine DrfAlongLockstep.append_barrier hDrfEp0 ?_
      rwa [hRunEp0]
    refine ⟨_, GTrace.ctaGrid hTInner, hDrfFull, ?_⟩
    have hStateEq : MProg.lockRun
        (straightTrace 32 ffProlog ++
          (MItem.op (privOp (privSetScc true)) ::
            (straightTrace 32 ffThenPreAll ++ (trLoop ++ straightTrace 32 ffThenStore)))) st₀ =
        MProg.lockRun
          (straightTrace 32 ffThenPostBarInit ++ trLoop ++ straightTrace 32 ffThenStore)
          stAfterPreW := by
      rw [hListEq, MProg.lockRun_append, MProg.lockRun_cons_barrier, hRunEp0]
    rw [hStateEq]
    refine ⟨fun t => ?_, hFrame⟩
    simp only [hm, ne_eq, not_false_eq_true, ↓reduceIte]
    exact hOut t

/-- **Emitted-Binary In-Flight Soundness for 4-Wave `FusedFmaReduceRdna3` (`vk.emitted`).** -/
theorem fusedFmaReduceRdna3_emitted_inflight_refines_hbm
    (G wgX : Nat) (aPtr bPtr cPtr outPtr : BitVec 64) (mode wgY wgZ : BitVec 32)
    (hwgX : wgX < G) (hG : G < 2 ^ 18)
    (aAt bAt cAt : Nat → Nat)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA : ∀ t : Fin 128, hbmInit (elemAddr64 aPtr wgX t.val) = natToF32Bits (aAt t.val))
    (hB : ∀ t : Fin 128, hbmInit (elemAddr64 bPtr wgX t.val) = natToF32Bits (bAt t.val))
    (hC : ∀ t : Fin 128, hbmInit (elemAddr64 cPtr wgX t.val) = natToF32Bits (cAt t.val))
    (hElemLt : ∀ t : Fin 128,
      aAt t.val < 2 ^ 24 ∧ bAt t.val < 2 ^ 24 ∧ cAt t.val < 2 ^ 24 ∧
      aAt t.val * bAt t.val + cAt t.val < 2 ^ 24)
    (hSumLt : mode ≠ 0#32 →
      (List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0 < 2 ^ 24)
    (hSep : mode = 0#32 → ∀ t₁ t₂ : Fin 128, t₁ ≠ t₂ →
      elemAddr64 outPtr wgX t₁.val ≠ elemAddr64 aPtr wgX t₂.val ∧
      elemAddr64 outPtr wgX t₁.val ≠ elemAddr64 bPtr wgX t₂.val ∧
      elemAddr64 outPtr wgX t₁.val ≠ elemAddr64 cPtr wgX t₂.val) :
    let vk := OpLean.Examples.FusedFmaReduceRdna3.verified
    let ka := mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G)
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 4 32 vk.compiled.abi
          hbmInit ka (BitVec.ofNat 32 wgX) wgY wgZ) stF →
      (∀ t : Fin 128,
        if mode ≠ 0#32 then
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits ((List.range 128).foldl (fun s j => s + (aAt j * bAt j + cAt j)) 0)
        else
          stF.hbm (elemAddr64 outPtr wgX t.val) =
            natToF32Bits (aAt t.val * bAt t.val + cAt t.val)) ∧
      (∀ a : BitVec 64, ¬ ctaOutAddrs64 outPtr wgX a → stF.hbm a = hbmInit a) :=
  inflightFt_emitted_of_lockTraceCert_vk OpLean.Examples.FusedFmaReduceRdna3.verified
    fusedFmaReduceRdna3_gInflightCheck hbmInit
    (mkKernarg aPtr bPtr cPtr outPtr mode (BitVec.ofNat 32 G))
    (BitVec.ofNat 32 wgX) wgY wgZ
    (fusedFmaReduceRdna3_lockTraceCert G wgX aPtr bPtr cPtr outPtr mode wgY wgZ
      hwgX hG aAt bAt cAt hbmInit hA hB hC hElemLt hSumLt hSep)

end FusedFmaReduce

-- ===========================================================================
-- 2. `SwizzledTransposeMultiWaveRdna3` (`NW = 4`, 64×64 XOR-Swizzled Transpose)
-- ===========================================================================

section SwizzledTranspose64

open OpLean.Examples
open OpLean.Examples.SwizzledTransposeMultiWaveRdna3

private def stInner : GStmt :=
  match SwizzledTransposeMultiWaveRdna3.body with
  | .ctaGrid _ _ _ b => b
  | s => s

private def stProlog : GStmt := (splitSeqAt 11 stInner).1

private def stLoadBody : GStmt :=
  match (splitSeqAt 11 stInner).2 with
  | .seq (.forRange _ _ _ _ b) _ => b
  | s => s

private def stLoadPre : GStmt := (splitSeqAt 12 stLoadBody).1
private def stLoadWrite : GStmt := (splitSeqAt 12 stLoadBody).2

private def stResetIter : GStmt := .letScalar 14 (.movk 0) 0 0

private def stStoreBody : GStmt :=
  match (splitSeqAt 11 stInner).2 with
  | .seq _ (.seq _ (.seq _ (.forRange _ _ _ _ b))) => b
  | s => s

private def stStorePre : GStmt := (splitSeqAt 12 stStoreBody).1
private def stStoreWrite : GStmt := (splitSeqAt 12 stStoreBody).2

/-- 1024-cell quadrant of the swizzled 64×64 LDS tile owned exclusively by wave `u : Fin 4`
across all 32 iterations of `load_64x64`. -/
private def quadrantLds (u : Fin 4) (a : Nat) : Prop :=
  ∃ r c : Fin 64, r.val % 2 = u.val / 2 ∧ c.val / 32 = u.val % 2 ∧ a = 4 * swiz64 r.val c.val

private theorem quadrantLds_disj :
    ∀ u₁ u₂ : Fin 4, ∀ a, u₁ ≠ u₂ → quadrantLds u₁ a → ¬ quadrantLds u₂ a := by
  rintro u₁ u₂ a hne ⟨r₁, c₁, hr₁, hc₁, rfl⟩ ⟨r₂, c₂, hr₂, hc₂, heq⟩
  have ⟨hrEq, hcEq⟩ := swiz64_inj r₁.isLt c₁.isLt r₂.isLt c₂.isLt (by omega)
  have := u₁.isLt; have := u₂.isLt
  exact hne (Fin.ext (by omega))

/-- 1024-cell quadrant of the 64×64 output HBM tile owned exclusively by wave `u : Fin 4`
across all 32 iterations of `store_64x64`. -/
private def quadrantHbm (outPtr : BitVec 64) (bm ti tj : Nat) (u : Fin 4) (a : BitVec 64) : Prop :=
  ∃ r c : Fin 64, r.val % 2 = u.val / 2 ∧ c.val / 32 = u.val % 2 ∧
    a = outCellAddr64 outPtr bm ti tj r.val c.val

private theorem quadrantHbm_disj (bm bn ti tj : Nat) (outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 18) :
    ∀ u₁ u₂ : Fin 4, ∀ a, u₁ ≠ u₂ →
      quadrantHbm outPtr bm ti tj u₁ a → ¬ quadrantHbm outPtr bm ti tj u₂ a := by
  rintro u₁ u₂ a hne ⟨r₁, c₁, hr₁, hc₁, rfl⟩ ⟨r₂, c₂, hr₂, hc₂, heq⟩
  have hlt1 : 4 * ((tj * 64 + r₁.val) * (64 * bm) + ti * 64 + c₁.val) < 2 ^ 32 :=
    tile_cell_lt_2p32 bn bm tj ti r₁.val c₁.val htj hti r₁.isLt c₁.isLt
      (by rw [Nat.mul_comm]; exact hdim)
  have hlt2 : 4 * ((tj * 64 + r₂.val) * (64 * bm) + ti * 64 + c₂.val) < 2 ^ 32 :=
    tile_cell_lt_2p32 bn bm tj ti r₂.val c₂.val htj hti r₂.isLt c₂.isLt
      (by rw [Nat.mul_comm]; exact hdim)
  simp only [outCellAddr64] at heq
  have hn := congrArg BitVec.toNat (SwizzledTransposeMultiWaveRdna3.bv64_add_left_cancel heq)
  simp only [BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt (by omega : 4 * ((tj * 64 + r₁.val) * (64 * bm) + (ti * 64 + c₁.val)) < 2 ^ 64),
    Nat.mod_eq_of_lt (by omega : 4 * ((tj * 64 + r₂.val) * (64 * bm) + (ti * 64 + c₂.val)) < 2 ^ 64)] at hn
  have hdiv : (tj * 64 + r₁.val) * (64 * bm) + (ti * 64 + c₁.val) =
      (tj * 64 + r₂.val) * (64 * bm) + (ti * 64 + c₂.val) := by omega
  have _ := c₁.isLt; have _ := c₂.isLt
  have hrEq : tj * 64 + r₁.val = tj * 64 + r₂.val := by
    by_contra hneR
    rcases Nat.lt_or_gt_of_ne hneR with hltR | hgtR
    · have hm := Nat.mul_le_mul_right (64 * bm) (by omega : (tj * 64 + r₁.val) + 1 ≤ tj * 64 + r₂.val)
      rw [Nat.add_mul, Nat.one_mul] at hm; omega
    · have hm := Nat.mul_le_mul_right (64 * bm) (by omega : (tj * 64 + r₂.val) + 1 ≤ tj * 64 + r₁.val)
      rw [Nat.add_mul, Nat.one_mul] at hm; omega
  have hcEq : c₁.val = c₂.val := by rw [hrEq] at hdiv; omega
  have := u₁.isLt; have := u₂.isLt
  exact hne (Fin.ext (by omega))

private theorem stProlog_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (wgZ : BitVec 32)
    (hTi64 : 64 * ti < 2 ^ 32) (hTj64 : 64 * tj < 2 ^ 32)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := mkKernarg inPtr outPtr (BitVec.ofNat 32 (64 * bm)) (BitVec.ofNat 32 (64 * bn))
    let st₀ := abiInitBvWorkgroupState 4 32 SwizzledTransposeMultiWaveRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    RoofWgWP prog base exitId stProlog st₀ (WgLoadInv bm bn inPtr outPtr ti tj hbmInit 0) := by
  dsimp only [stProlog, stInner]
  refine roofWgWP_of_readOnly
    (P := fun w ws => WaveLoadInv bm bn inPtr outPtr ti tj w 0 (privOfWaveState ws))
    (fun w => by
      roof_bv_exec [bv32_shl6 _ hTj64, bv32_shl6 _ hTi64, bv32_tid_and63 w, bv32_tid_shr6 w]
      refine ⟨?_, by roof_bv_peel, by roof_bv_peel⟩
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        (first | (intro l; roof_bv_peel) | roof_bv_peel) <;>
        (try roof_bv_simp) <;>
        (congr 1; exact Nat.mul_comm _ _))
    (fun _ hP _ _ => ⟨rfl, hP, fun _ _ hr _ => by omega⟩)

private theorem stLoadPre_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn ti tj k : Nat) (inPtr outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hk : k < 32) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) (stL : BvWorkgroupState 4 32)
    (hL : WgLoadInv bm bn inPtr outPtr ti tj hbmInit k stL) :
    RoofWgWP prog base exitId stLoadPre (setAllWavesScc stL true) (fun stM =>
      ∀ (w : Fin 4) (l : Fin 32),
        (stM.waves w).vgprs l 3 =
          BitVec.ofNat 32 (4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))) := by
  dsimp only [stLoadPre, stLoadBody, stInner]
  refine roofWgWP_of_readOnly
    (P := fun w ws => ∀ l : Fin 32,
      ws.vgprs l 3 = BitVec.ofNat 32 (4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)))
    (fun w => by
      have hwInv := hL.waves_inv w
      have hw := w.isLt
      have hinBound : ∀ l : Fin 32,
          4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + tj * 64 +
            (32 * (w.val % 2) + l.val)) < 2 ^ 32 :=
        fun l => tile_cell_lt_2p32 bm bn ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
          hti htj (by omega) (by omega) hdim
      have hinOff : ∀ l : Fin 32,
          ((((BitVec.ofNat 32 (tj * 64) +
              ((BitVec.ofNat 32 (ti * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bn))) +
              BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32)).zeroExtend 64) =
            BitVec.ofNat 64 (4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + (tj * 64 + (32 * (w.val % 2) + l.val)))) :=
        fun l => bv32_tile_off_to64 (ti * 64) (2 * k + w.val / 2) (64 * bn) (tj * 64)
          (32 * (w.val % 2) + l.val) (hinBound l)
      have hswBv : ∀ l : Fin 32,
          (((BitVec.ofNat 32 (2 * k + w.val / 2) <<< ((6#32).toNat % 32)) +
              (BitVec.ofNat 32 (32 * (w.val % 2) + l.val) ^^^
                (31#32 &&& BitVec.ofNat 32 (2 * k + w.val / 2)))) <<< ((2#32).toNat % 32)) =
            BitVec.ofNat 32 (4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)) :=
        fun l => bv32_swiz64_bv (by omega) (by omega)
      roof_bv_exec [hL.hbm_eq, hwInv.s4, hwInv.s5, hwInv.s9, hwInv.s10, hwInv.s11, hwInv.s14,
        hwInv.v1, hwInv.v6, bv32_lshl1_add_woff hk w, hinOff]
      exact ⟨fun l => by roof_bv_peel; exact hswBv l, by roof_bv_peel, by roof_bv_peel⟩)
    (fun _ hP _ _ w => hP w)

private theorem stLoadIter_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn ti tj k : Nat) (inPtr outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hk : k < 32) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) (stL : BvWorkgroupState 4 32)
    (hL : WgLoadInv bm bn inPtr outPtr ti tj hbmInit k stL) :
    RoofWgWP prog base exitId stLoadBody (setAllWavesScc stL true) (fun stEnd =>
      WgLoadInv bm bn inPtr outPtr ti tj hbmInit (k + 1) (bumpAllWavesIter stEnd 14)) := by
  let privOutLoad : Fin 4 → BvWavePriv 32 := fun w =>
    let ws := (setAllWavesScc stL true).waves w
    { sgprs := ws.sgprs
      vgprs := fun l r =>
        if r = 7 then BitVec.ofNat 32 (2 * k + w.val / 2)
        else if r = 2 then BitVec.ofNat 32
          (4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + (tj * 64 + (32 * (w.val % 2) + l.val))))
        else if r = 4 then
          hbmInit (inCellAddr64 inPtr bn ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))
        else if r = 8 then BitVec.ofNat 32 ((2 * k + w.val / 2) % 32)
        else if r = 3 then BitVec.ofNat 32 (4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))
        else ws.vgprs l r
      agprs := ws.agprs
      scc := true }
  let ldsOutLoad : Fin 4 → Nat → BitVec 32 := fun w a =>
    if h : ∃ l : Fin 32, a = 4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) then
      let l := Classical.choose h
      hbmInit (inCellAddr64 inPtr bn ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))
    else stL.lds a
  dsimp only [stLoadBody, stInner]
  refine roofWgWP_of_ldsWrite (ownedLoadLds k) (ownedLoadLds_disj k hk) privOutLoad ldsOutLoad ?_ ?_
  · intro w ldsCur _
    have hwInv := hL.waves_inv w
    have hw := w.isLt
    have hinBound : ∀ l : Fin 32,
        4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + tj * 64 +
          (32 * (w.val % 2) + l.val)) < 2 ^ 32 :=
      fun l => tile_cell_lt_2p32 bm bn ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
        hti htj (by omega) (by omega) hdim
    have hinOff32 : ∀ l : Fin 32,
        ((((BitVec.ofNat 32 (tj * 64) +
            ((BitVec.ofNat 32 (ti * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bn))) +
            BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32))) =
          BitVec.ofNat 32 (4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + (tj * 64 + (32 * (w.val % 2) + l.val)))) :=
      fun l => bv32_tile_off32 (ti * 64) (2 * k + w.val / 2) (64 * bn) (tj * 64)
        (32 * (w.val % 2) + l.val) (hinBound l)
    have hinOff : ∀ l : Fin 32,
        ((((BitVec.ofNat 32 (tj * 64) +
            ((BitVec.ofNat 32 (ti * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bn))) +
            BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32)).zeroExtend 64) =
          BitVec.ofNat 64 (4 * ((ti * 64 + (2 * k + w.val / 2)) * (64 * bn) + (tj * 64 + (32 * (w.val % 2) + l.val)))) :=
      fun l => bv32_tile_off_to64 (ti * 64) (2 * k + w.val / 2) (64 * bn) (tj * 64)
        (32 * (w.val % 2) + l.val) (hinBound l)
    have hswBv : ∀ l : Fin 32,
        (((BitVec.ofNat 32 (2 * k + w.val / 2) <<< ((6#32).toNat % 32)) +
            (BitVec.ofNat 32 (32 * (w.val % 2) + l.val) ^^^
              (31#32 &&& BitVec.ofNat 32 (2 * k + w.val / 2)))) <<< ((2#32).toNat % 32)) =
          BitVec.ofNat 32 (4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)) :=
      fun l => bv32_swiz64_bv (by omega) (by omega)
    have hswNat : ∀ l : Fin 32,
        (((BitVec.ofNat 32 (2 * k + w.val / 2) <<< ((6#32).toNat % 32)) +
            (BitVec.ofNat 32 (32 * (w.val % 2) + l.val) ^^^
              (31#32 &&& BitVec.ofNat 32 (2 * k + w.val / 2)))) <<< ((2#32).toNat % 32)).toNat =
          4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) :=
      fun l => bv32_swiz64_toNat (by omega) (by omega)
    roof_bv_exec [hL.hbm_eq, hwInv.s4, hwInv.s5, hwInv.s6, hwInv.s7, hwInv.s8, hwInv.s9,
      hwInv.s10, hwInv.s11, hwInv.s14, hwInv.s15, hwInv.v0, hwInv.v1, hwInv.v6,
      bv32_lshl1_add_woff hk w, hinOff, hswNat]
    refine ⟨by roof_bv_peel, ?_, ?_, ?_⟩
    · intro a ha
      exact bvWriteLanesNat_outside ldsCur _ _ (fun l heq => ha ⟨l, heq.symm⟩)
    · apply BvWavePriv.ext_fields
      · dsimp only [privOutLoad]; roof_bv_peel
      · funext l reg; dsimp only [privOutLoad, privOfWaveState, waveView]
        split_ifs with hr7 hr2 hr4 hr8 hr3
        · subst hr7; roof_bv_peel
        · subst hr2; roof_bv_peel; exact hinOff32 l
        · subst hr4; roof_bv_peel; roof_bv_simp [inCellAddr64]
        · subst hr8; roof_bv_peel; roof_bv_simp [bv32_and31_eq (by omega : 2 * k + w.val / 2 < 64)]
        · subst hr3; roof_bv_peel; exact hswBv l
        · roof_bv_peel
      · dsimp only [privOutLoad]; roof_bv_peel
      · dsimp only [privOutLoad]; roof_bv_peel
    · intro a ⟨l₀, hl₀⟩
      subst hl₀; dsimp only [ldsOutLoad]
      have hEx : ∃ l : Fin 32, 4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₀.val) =
          4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) := ⟨l₀, rfl⟩
      split_ifs
      have hch := Classical.choose_spec hEx
      have ⟨_, hc⟩ := swiz64_inj (by omega) (by omega) (by omega) (by omega) (by omega :
        swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₀.val) =
        swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + (Classical.choose hEx).val))
      have hlEq : l₀ = Classical.choose hEx := Fin.ext (by omega)
      have hInj : ∀ l₁ l₂ : Fin 32,
          4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₁.val) =
          4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₂.val) → l₁ = l₂ := fun l₁ l₂ heq => by
        have := l₁.isLt; have := l₂.isLt
        have ⟨_, hcc⟩ := swiz64_inj (by omega) (by omega) (by omega) (by omega) (by omega :
          swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₁.val) =
          swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l₂.val))
        exact Fin.ext (by omega)
      rw [← hlEq, bvWriteLanesNat_eq_of_inj ldsCur _ _ hInj l₀]
      roof_bv_simp [inCellAddr64]
  · intro outLds hIn hUn
    refine ⟨by dsimp only [bumpAllWavesIter, setAllWavesScc]; exact hL.hbm_eq, fun w => ?_, fun r c hr hc => ?_⟩
    · have hwInv := hL.waves_inv w
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      all_goals dsimp only [bumpAllWavesIter, privOutLoad, setAllWavesScc]
      · simp [hwInv.s4]
      · simp [hwInv.s5]
      · simp [hwInv.s6]
      · simp [hwInv.s7]
      · simp [hwInv.s8]
      · simp [hwInv.s9]
      · simp [hwInv.s10]
      · simp [hwInv.s11]
      · simp [hwInv.s14]; roof_bv_word
      · simp [hwInv.s15]
      · intro l; exact hwInv.v0 l
      · intro l; exact hwInv.v1 l
      · intro l; exact hwInv.v6 l
    · dsimp only [bumpAllWavesIter, setAllWavesScc]
      by_cases hrlt : r < 2 * k
      · have hnot : ∀ w : Fin 4, ¬ ownedLoadLds k w (4 * swiz64 r c) := by
          intro w ⟨l, heq⟩
          have := w.isLt; have := l.isLt
          have ⟨hrr, _⟩ := swiz64_inj (by omega) hc (by omega) (by omega) (by omega :
            swiz64 r c = swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l.val))
          omega
        rw [hUn _ hnot]
        exact hL.lds_rows r c hrlt hc
      · let w : Fin 4 := ⟨2 * (r - 2 * k) + c / 32, by omega⟩
        let l : Fin 32 := ⟨c % 32, by omega⟩
        have hwval : 2 * k + w.val / 2 = r := by dsimp [w]; omega
        have hlval : 32 * (w.val % 2) + l.val = c := by dsimp [w, l]; omega
        rw [hIn w _ ⟨l, by rw [hwval, hlval]⟩]
        dsimp only [ldsOutLoad]
        have hEx : ∃ l' : Fin 32, 4 * swiz64 r c =
            4 * swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + l'.val) := ⟨l, by rw [hwval, hlval]⟩
        split_ifs
        have hch := Classical.choose_spec hEx
        let lCh : Nat := (Classical.choose hEx).val
        have hlChLt : lCh < 32 := (Classical.choose hEx).isLt
        have hsw : swiz64 r c = swiz64 (2 * k + w.val / 2) (32 * (w.val % 2) + lCh) := by
          dsimp only [lCh]; omega
        rw [hwval] at hsw
        have ⟨_, hcc⟩ := swiz64_inj (by omega) hc (by omega) (by omega) hsw
        exact congrArg hbmInit (congr (congrArg (inCellAddr64 inPtr bn ti tj) hwval) hcc.symm)

private theorem stResetIter_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (hbmInit : BitVec 64 → BitVec 32)
    (stN : BvWorkgroupState 4 32)
    (hN : WgLoadInv bm bn inPtr outPtr ti tj hbmInit 32 stN) :
    RoofWgWP prog base exitId stResetIter (setAllWavesScc stN false)
      (WgStoreInv bm bn inPtr outPtr ti tj hbmInit stN.lds 0) := by
  dsimp only [stResetIter]
  refine roofWgWP_of_readOnly
    (P := fun w ws => WaveStoreInv bm bn outPtr ti tj w 0 (privOfWaveState ws))
    (fun w => by
      have hwN := hN.waves_inv w
      roof_bv_exec
      refine ⟨⟨by roof_bv_peel; roof_bv_simp [hwN.s6],
               by roof_bv_peel; roof_bv_simp [hwN.s7],
               by roof_bv_peel; roof_bv_simp [hwN.s8],
               by roof_bv_peel; roof_bv_simp [hwN.s10],
               by roof_bv_peel; roof_bv_simp [hwN.s11],
               by roof_bv_peel,
               by roof_bv_peel; roof_bv_simp [hwN.s15],
               fun l => by roof_bv_peel; roof_bv_simp [hwN.v0],
               fun l => by roof_bv_peel; roof_bv_simp [hwN.v1],
               fun l => by roof_bv_peel; roof_bv_simp [hwN.v6]⟩,
              by roof_bv_peel, by roof_bv_peel⟩)
    (fun _ hPS _ _ => ⟨rfl, hPS, fun _ _ _ hc => by omega, fun _ _ => hN.hbm_eq ▸ rfl⟩)

private theorem stStorePre_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn ti tj k : Nat) (inPtr outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hk : k < 32) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) (ldsFrozen : Nat → BitVec 32)
    (stS : BvWorkgroupState 4 32)
    (hS : WgStoreInv bm bn inPtr outPtr ti tj hbmInit ldsFrozen k stS) :
    RoofWgWP prog base exitId stStorePre (setAllWavesScc stS true) (fun stM =>
      ∀ w : Fin 4,
        (stM.waves w).sgprs 6 = (bvSplitPtr64 outPtr).1 ∧
        (stM.waves w).sgprs 7 = (bvSplitPtr64 outPtr).2 ∧
        (∀ l : Fin 32, (stM.waves w).vgprs l 2 = BitVec.ofNat 32
          (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val)))))) := by
  dsimp only [stStorePre, stStoreBody, stInner]
  refine roofWgWP_of_readOnly
    (P := fun w ws =>
      ws.sgprs 6 = (bvSplitPtr64 outPtr).1 ∧ ws.sgprs 7 = (bvSplitPtr64 outPtr).2 ∧
      (∀ l : Fin 32, ws.vgprs l 2 = BitVec.ofNat 32
        (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val))))))
    (fun w => by
      have hwInv := hS.waves_inv w
      have hw := w.isLt
      have houtBound : ∀ l : Fin 32,
          4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + ti * 64 +
            (32 * (w.val % 2) + l.val)) < 2 ^ 32 := fun l => by
        have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
          htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim); omega
      have houtOff32 : ∀ l : Fin 32,
          ((((BitVec.ofNat 32 (ti * 64) +
              ((BitVec.ofNat 32 (tj * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bm))) +
              BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32))) =
            BitVec.ofNat 32 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val)))) :=
        fun l => bv32_tile_off32 (tj * 64) (2 * k + w.val / 2) (64 * bm) (ti * 64)
          (32 * (w.val % 2) + l.val) (houtBound l)
      have hswNat : ∀ l : Fin 32,
          (((BitVec.ofNat 32 (32 * (w.val % 2) + l.val) <<< ((6#32).toNat % 32)) +
              (BitVec.ofNat 32 (2 * k + w.val / 2) ^^^
                (31#32 &&& BitVec.ofNat 32 (32 * (w.val % 2) + l.val)))) <<< ((2#32).toNat % 32)).toNat =
            4 * swiz64 (32 * (w.val % 2) + l.val) (2 * k + w.val / 2) :=
        fun l => bv32_swiz64_toNat (by have := l.isLt; omega) (by omega)
      roof_bv_exec [hwInv.s6, hwInv.s7, hwInv.s8, hwInv.s10, hwInv.s11, hwInv.s14,
        hwInv.v1, hwInv.v6, bv32_lshl1_add_woff hk w, hswNat]
      exact ⟨⟨by roof_bv_peel, by roof_bv_peel,
              fun l => by roof_bv_peel; exact houtOff32 l⟩,
             by roof_bv_peel, by roof_bv_peel⟩)
    (fun _ hP _ _ w => hP w)

private theorem stStoreIter_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn ti tj k : Nat) (inPtr outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hk : k < 32) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) (stN : BvWorkgroupState 4 32)
    (hN : WgLoadInv bm bn inPtr outPtr ti tj hbmInit 32 stN)
    (stS : BvWorkgroupState 4 32)
    (hS : WgStoreInv bm bn inPtr outPtr ti tj hbmInit stN.lds k stS) :
    RoofWgWP prog base exitId stStoreBody (setAllWavesScc stS true) (fun stEnd =>
      WgStoreInv bm bn inPtr outPtr ti tj hbmInit stN.lds (k + 1) (bumpAllWavesIter stEnd 14)) := by
  let privOutStore : Fin 4 → BvWavePriv 32 := fun w =>
    let ws := (setAllWavesScc stS true).waves w
    { sgprs := ws.sgprs
      vgprs := fun l r =>
        if r = 7 then BitVec.ofNat 32 (2 * k + w.val / 2)
        else if r = 8 then BitVec.ofNat 32 ((32 * (w.val % 2) + l.val) % 32)
        else if r = 3 then BitVec.ofNat 32 (4 * swiz64 (32 * (w.val % 2) + l.val) (2 * k + w.val / 2))
        else if r = 5 then
          hbmInit (inCellAddr64 inPtr bn ti tj (32 * (w.val % 2) + l.val) (2 * k + w.val / 2))
        else if r = 2 then BitVec.ofNat 32
          (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val))))
        else ws.vgprs l r
      agprs := ws.agprs
      scc := true }
  let hbmOutStore : Fin 4 → BitVec 64 → BitVec 32 := fun w a =>
    if h : ∃ l : Fin 32,
        a = outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) then
      let l := Classical.choose h
      hbmInit (inCellAddr64 inPtr bn ti tj (32 * (w.val % 2) + l.val) (2 * k + w.val / 2))
    else stS.hbm a
  dsimp only [stStoreBody, stInner]
  refine roofWgWP_of_hbmWrite (ownedStoreHbm outPtr bm ti tj k)
    (ownedStoreHbm_disj bm bn ti tj k outPtr hti htj hk hdim)
    privOutStore hbmOutStore ?_ ?_
  · intro w hbmCur _
    have hwInv := hS.waves_inv w
    have hw := w.isLt
    have houtBound : ∀ l : Fin 32,
        4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + ti * 64 +
          (32 * (w.val % 2) + l.val)) < 2 ^ 32 := fun l => by
      have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
        htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim); omega
    have houtOff32 : ∀ l : Fin 32,
        ((((BitVec.ofNat 32 (ti * 64) +
            ((BitVec.ofNat 32 (tj * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bm))) +
            BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32))) =
          BitVec.ofNat 32 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val)))) :=
      fun l => bv32_tile_off32 (tj * 64) (2 * k + w.val / 2) (64 * bm) (ti * 64)
        (32 * (w.val % 2) + l.val) (houtBound l)
    have houtOff : ∀ l : Fin 32,
        ((((BitVec.ofNat 32 (ti * 64) +
            ((BitVec.ofNat 32 (tj * 64) + BitVec.ofNat 32 (2 * k + w.val / 2)) * BitVec.ofNat 32 (64 * bm))) +
            BitVec.ofNat 32 (32 * (w.val % 2) + l.val)) <<< ((2#32).toNat % 32)).zeroExtend 64) =
          BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + (ti * 64 + (32 * (w.val % 2) + l.val)))) :=
      fun l => bv32_tile_off_to64 (tj * 64) (2 * k + w.val / 2) (64 * bm) (ti * 64)
        (32 * (w.val % 2) + l.val) (houtBound l)
    have hswBv : ∀ l : Fin 32,
        (((BitVec.ofNat 32 (32 * (w.val % 2) + l.val) <<< ((6#32).toNat % 32)) +
            (BitVec.ofNat 32 (2 * k + w.val / 2) ^^^
              (31#32 &&& BitVec.ofNat 32 (32 * (w.val % 2) + l.val)))) <<< ((2#32).toNat % 32)) =
          BitVec.ofNat 32 (4 * swiz64 (32 * (w.val % 2) + l.val) (2 * k + w.val / 2)) :=
      fun l => bv32_swiz64_bv (by have := l.isLt; omega) (by omega)
    have hswNat : ∀ l : Fin 32,
        (((BitVec.ofNat 32 (32 * (w.val % 2) + l.val) <<< ((6#32).toNat % 32)) +
            (BitVec.ofNat 32 (2 * k + w.val / 2) ^^^
              (31#32 &&& BitVec.ofNat 32 (32 * (w.val % 2) + l.val)))) <<< ((2#32).toNat % 32)).toNat =
          4 * swiz64 (32 * (w.val % 2) + l.val) (2 * k + w.val / 2) :=
      fun l => bv32_swiz64_toNat (by have := l.isLt; omega) (by omega)
    roof_bv_exec [hwInv.s6, hwInv.s7, hwInv.s8, hwInv.s10, hwInv.s11, hwInv.s14, hwInv.s15,
      hwInv.v0, hwInv.v1, hwInv.v6, bv32_lshl1_add_woff hk w, houtOff, hswNat]
    refine ⟨by roof_bv_peel, ?_, ?_, ?_⟩
    · intro a ha
      have ha' : ∀ l : Fin 32,
          outPtr + BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
            (ti * 64 + (32 * (w.val % 2) + l.val)))) ≠ a := fun l heq => ha ⟨l, heq.symm⟩
      roof_mem_frame [ha']
    · apply BvWavePriv.ext_fields
      · dsimp only [privOutStore]; roof_bv_peel
      · funext l reg; dsimp only [privOutStore, privOfWaveState, waveView]
        split_ifs with hr7 hr8 hr3 hr5 hr2
        · subst hr7; roof_bv_peel
        · subst hr8; roof_bv_peel; exact bv32_and31_eq (by have := l.isLt; omega)
        · subst hr3; roof_bv_peel; exact hswBv l
        · subst hr5; roof_bv_peel; roof_bv_simp [hS.lds_eq]; exact hN.lds_rows _ _ (by have := l.isLt; omega) (by omega)
        · subst hr2; roof_bv_peel; exact houtOff32 l
        · roof_bv_peel
      · dsimp only [privOutStore]; roof_bv_peel
      · dsimp only [privOutStore]; roof_bv_peel
    · intro a ⟨l₀, hl₀⟩
      subst hl₀; dsimp only [hbmOutStore]
      have hEx : ∃ l : Fin 32,
          outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l₀.val) =
          outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) := ⟨l₀, rfl⟩
      split_ifs
      have hch := Classical.choose_spec hEx
      have hlEq := outCellAddr64_inj outPtr bm ti tj (2 * k + w.val / 2) w houtBound l₀ _ hch
      have hInj : ∀ l₁ l₂ : Fin 32,
          outPtr + BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
            (ti * 64 + (32 * (w.val % 2) + l₁.val)))) =
          outPtr + BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
            (ti * 64 + (32 * (w.val % 2) + l₂.val)))) → l₁ = l₂ :=
        fun l₁ l₂ heq => outCellAddr64_inj outPtr bm ti tj (2 * k + w.val / 2) w houtBound l₁ l₂ heq
      rw [← hlEq]; dsimp only [outCellAddr64]
      rw [bvWriteLanes_eq_of_inj hbmCur _ _ hInj l₀, hS.lds_eq]
      exact hN.lds_rows _ _ (by have := l₀.isLt; omega) (by omega)
  · intro outHbm hIn hUn
    refine ⟨hS.lds_eq, fun w => ?_, fun r c hr hc => ?_, fun a ha => ?_⟩
    · have hwInv := hS.waves_inv w
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      all_goals dsimp only [bumpAllWavesIter, privOutStore, setAllWavesScc]
      · simp [hwInv.s6]
      · simp [hwInv.s7]
      · simp [hwInv.s8]
      · simp [hwInv.s10]
      · simp [hwInv.s11]
      · simp [hwInv.s14]; roof_bv_word
      · simp [hwInv.s15]
      · intro l; exact hwInv.v0 l
      · intro l; exact hwInv.v1 l
      · intro l; exact hwInv.v6 l
    · dsimp only [bumpAllWavesIter, setAllWavesScc]
      by_cases hclt : c < 2 * k
      · have hnot : ∀ w : Fin 4, ¬ ownedStoreHbm outPtr bm ti tj k w
            (outCellAddr64 outPtr bm ti tj c r) := by
          intro w ⟨l, heq⟩
          have hw := w.isLt; have hl := l.isLt
          have hltA : 4 * ((tj * 64 + c) * (64 * bm) + ti * 64 + r) < 2 ^ 32 := by
            have := tile_cell_lt_2p32 bn bm tj ti c r htj hti (by omega) hr
              (by rw [Nat.mul_comm]; exact hdim); omega
          have hltB : 4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + ti * 64 +
              (32 * (w.val % 2) + l.val)) < 2 ^ 32 := by
            have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w.val / 2) (32 * (w.val % 2) + l.val)
              htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim); omega
          simp only [outCellAddr64] at heq
          have hn := congrArg BitVec.toNat (SwizzledTransposeMultiWaveRdna3.bv64_add_left_cancel heq)
          simp only [BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt (by omega : 4 * ((tj * 64 + c) * (64 * bm) + (ti * 64 + r)) < 2 ^ 64),
            Nat.mod_eq_of_lt (by omega : 4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) +
              (ti * 64 + (32 * (w.val % 2) + l.val))) < 2 ^ 64)] at hn
          have hm := Nat.mul_le_mul_right (64 * bm)
            (by omega : (tj * 64 + c) + 1 ≤ tj * 64 + (2 * k + w.val / 2))
          rw [Nat.add_mul, Nat.one_mul] at hm; omega
        rw [hUn _ hnot]
        exact hS.hbm_cols r c hr hclt
      · let w : Fin 4 := ⟨2 * (c - 2 * k) + r / 32, by omega⟩
        let l : Fin 32 := ⟨r % 32, by omega⟩
        have hwval : 2 * k + w.val / 2 = c := by dsimp [w]; omega
        have hlval : 32 * (w.val % 2) + l.val = r := by dsimp [w, l]; omega
        rw [hIn w _ ⟨l, by rw [hwval, hlval]⟩]
        dsimp only [hbmOutStore]
        have hEx : ∃ l' : Fin 32, outCellAddr64 outPtr bm ti tj c r =
            outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l'.val) :=
          ⟨l, by rw [hwval, hlval]⟩
        split_ifs
        have hch := Classical.choose_spec hEx
        have houtBound : ∀ l₀ : Fin 32,
            4 * ((tj * 64 + (2 * k + w.val / 2)) * (64 * bm) + ti * 64 +
              (32 * (w.val % 2) + l₀.val)) < 2 ^ 32 := fun l₀ => by
          have := tile_cell_lt_2p32 bn bm tj ti (2 * k + w.val / 2)
            (32 * (w.val % 2) + l₀.val) htj hti (by omega) (by omega)
            (by rw [Nat.mul_comm]; exact hdim); omega
        have heq0 : outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + l.val) =
            outCellAddr64 outPtr bm ti tj (2 * k + w.val / 2) (32 * (w.val % 2) + (Classical.choose hEx).val) :=
          Eq.trans (congr (congrArg (outCellAddr64 outPtr bm ti tj) hwval) hlval) hch
        have hlEq := outCellAddr64_inj outPtr bm ti tj (2 * k + w.val / 2) w houtBound l _ heq0
        rw [← hlEq, hwval, hlval]
    · dsimp only [bumpAllWavesIter, setAllWavesScc]
      have hnot : ∀ w : Fin 4, ¬ ownedStoreHbm outPtr bm ti tj k w a := fun w ⟨l, heq⟩ =>
        ha (32 * (w.val % 2) + l.val) (2 * k + w.val / 2) (by have := l.isLt; omega)
          (by have := w.isLt; omega) heq
      rw [hUn a hnot]
      exact hS.hbm_frame a (fun r c hr hc => ha r c hr (by omega))

private theorem stLoadLoop_trace_fp
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) :
    ∀ (rem k : Nat), k + rem = 32 →
      ∀ stL : BvWorkgroupState 4 32,
        WgLoadInv bm bn inPtr outPtr ti tj hbmInit k stL →
        ∃ trL : MProg 32,
          GTrace (.forRange "load_64x64" 14 15 (.const 32) stLoadBody) stL trL ∧
          EpochFpOk quadrantLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => True) trL stL ∧
          ∃ stN : BvWorkgroupState 4 32,
            WgLoadInv bm bn inPtr outPtr ti tj hbmInit 32 stN ∧
            MProg.lockRun trL stL = setAllWavesScc stN false := by
  intro rem
  induction rem with
  | zero =>
      intro k hk stL hL
      have hk32 : k = 32 := by omega
      subst hk32
      have hCond : ∀ w : Fin 4, ¬ (stL.waves w).sgprs 14 < (stL.waves w).sgprs 15 := by
        intro w; rw [(hL.waves_inv w).s14, (hL.waves_inv w).s15, BitVec.lt_def]; decide
      exact ⟨_, GTrace.forRange_exit hCond, EpochFpOk.privOp _ _ _ _ _ stL,
             stL, hL, MProg.lockRun_setScc false stL⟩
  | succ r ih =>
      intro k hkr stL hL
      have hk : k < 32 := by omega
      have hCond : ∀ w : Fin 4, (stL.waves w).sgprs 14 < (stL.waves w).sgprs 15 := by
        intro w
        rw [(hL.waves_inv w).s14, (hL.waves_inv w).s15, BitVec.lt_def,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by decide)]
        exact hk
      let stLT := setAllWavesScc stL true
      have hTPre := gtrace_straight (W := 32) (s := stLoadPre) (by decide) stLT
      have hFpPre0 := EpochFpOk.of_flags false false false true hTPre (by decide) (by decide)
      have hFpPre : EpochFpOk quadrantLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 stLoadPre) stLT :=
        hFpPre0.mono (fun _ _ h => Bool.noConfusion h) (fun _ _ h => Bool.noConfusion h)
          (fun _ _ h => Bool.noConfusion h) (fun _ _ _ => trivial)
      have ⟨_, hv3Mid⟩ := roofWgWP_linear_lockRun (by decide) (s := stLoadPre) (by decide) (by decide)
        (stLoadPre_wp bm bn ti tj k inPtr outPtr hti htj hk hdim hbmInit stL hL)
        (DrfAlongLockstep.of_readOnly hTPre (by decide) (by decide))
      let stMid := MProg.lockRun (straightTrace 32 stLoadPre) stLT
      have hTW := gtrace_straight (W := 32) (s := stLoadWrite) (by decide) stMid
      have hFpW0 := EpochFpOk.dsWrite_frame 3 (fun w ofs => w == .b32 && ofs == 0)
        hTW (by decide) (by decide) (by decide)
      have hFpW : EpochFpOk quadrantLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 stLoadWrite) stMid := by
        refine hFpW0.mono (fun u a h => ?_) (fun _ _ h => h) (fun _ _ h => h)
          (fun _ _ h => False.elim h)
        rcases h with ⟨wd, ofs, hP, l, d, hd, rfl⟩
        simp only [Bool.and_eq_true, beq_iff_eq] at hP
        obtain ⟨rfl, rfl⟩ := hP
        have hd0 : d = 0 := by simpa [GWidth.dwords] using hd
        subst hd0
        have hu := u.isLt; have hl := l.isLt
        have hlt32 : 4 * swiz64 (2 * k + u.val / 2) (32 * (u.val % 2) + l.val) < 2 ^ 32 := by
          unfold swiz64
          have : (32 * (u.val % 2) + l.val) ^^^ ((2 * k + u.val / 2) % 32) < 64 :=
            Nat.xor_lt_two_pow (n := 6) (by omega) (by omega)
          omega
        rw [hv3Mid u l, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt32]
        exact ⟨⟨2 * k + u.val / 2, by omega⟩, ⟨32 * (u.val % 2) + l.val, by omega⟩,
               by dsimp; omega, by dsimp; omega, by simp⟩
      have hFpBody : EpochFpOk quadrantLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 stLoadBody) stLT := by
        rw [straightTrace_splitSeqAt 32 12 stLoadBody (by decide) (by decide)]
        exact hFpPre.append hFpW
      have hDrfBody : DrfAlongLockstep (straightTrace 32 stLoadBody) stLT :=
        hFpBody.drf (fun u₁ u₂ a hne hw => ⟨fun h => h, quadrantLds_disj u₁ u₂ a hne hw⟩)
          (fun _ _ _ _ h => False.elim h)
      have ⟨hTBody, hNextInv⟩ := roofWgWP_linear_lockRun (by decide) (s := stLoadBody)
        (by decide) (by decide)
        (stLoadIter_wp bm bn ti tj k inPtr outPtr hti htj hk hdim hbmInit stL hL) hDrfBody
      let stNext := bumpAllWavesIter (MProg.lockRun (straightTrace 32 stLoadBody) stLT) 14
      obtain ⟨trRest, hTRest, hFpRest, stN, hN, hRunRest⟩ := ih (k + 1) (by omega) stNext hNextInv
      let trAll := MItem.op (privOp (privSetScc true)) ::
        (straightTrace 32 stLoadBody ++ MItem.op (privOp (privBumpIter 14)) :: trRest)
      have hFpAll : EpochFpOk quadrantLds (fun _ _ => False) (fun _ _ => False) (fun _ _ => True)
          trAll stL := by
        have hEq : trAll =
            (([MItem.op (privOp (privSetScc true))] ++ straightTrace 32 stLoadBody) ++
              [MItem.op (privOp (privBumpIter 14))]) ++ trRest := by
          simp [trAll, List.append_assoc]
        rw [hEq]
        have h1 := (EpochFpOk.privOp _ _ _ _ (privSetScc true) stL).append (by
          rw [MProg.lockRun_setScc]; exact hFpBody)
        have h2 := h1.append (EpochFpOk.privOp _ _ _ _ (privBumpIter 14) _)
        refine h2.append ?_
        have hRun2 : MProg.lockRun
            (([MItem.op (privOp (privSetScc true))] ++ straightTrace 32 stLoadBody) ++
              [MItem.op (privOp (privBumpIter 14))]) stL = stNext := by
          rw [MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_setScc, MProg.lockRun_bumpIter]
        rwa [hRun2]
      refine ⟨trAll, GTrace.forRange_iter hCond hTBody hTRest, hFpAll, stN, hN, ?_⟩
      dsimp only [trAll]
      rw [MProg.lockRun_cons_setScc, MProg.lockRun_append, MProg.lockRun_cons_bumpIter]
      exact hRunRest

private theorem stStoreLoop_trace_fp
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32)
    (stN : BvWorkgroupState 4 32)
    (hN : WgLoadInv bm bn inPtr outPtr ti tj hbmInit 32 stN) :
    ∀ (rem k : Nat), k + rem = 32 →
      ∀ stS : BvWorkgroupState 4 32,
        WgStoreInv bm bn inPtr outPtr ti tj hbmInit stN.lds k stS →
        ∃ trS : MProg 32,
          GTrace (.forRange "store_64x64" 14 15 (.const 32) stStoreBody) stS trS ∧
          EpochFpOk (fun _ _ => False) (fun _ _ => True)
            (quadrantHbm outPtr bm ti tj) (fun _ _ => False) trS stS ∧
          let stF := MProg.lockRun trS stS
          (∀ r c : Fin 64,
            stF.hbm (outCellAddr64 outPtr bm ti tj c.val r.val) =
              hbmInit (inCellAddr64 inPtr bn ti tj r.val c.val)) ∧
          (∀ a : BitVec 64, ¬ tileOutAddrs64 bm outPtr ti tj a → stF.hbm a = hbmInit a) := by
  intro rem
  induction rem with
  | zero =>
      intro k hk stS hS
      have hk32 : k = 32 := by omega
      subst hk32
      have hCond : ∀ w : Fin 4, ¬ (stS.waves w).sgprs 14 < (stS.waves w).sgprs 15 := by
        intro w; rw [(hS.waves_inv w).s14, (hS.waves_inv w).s15, BitVec.lt_def]; decide
      refine ⟨_, GTrace.forRange_exit hCond, EpochFpOk.privOp _ _ _ _ _ stS, ?_⟩
      dsimp only
      rw [MProg.lockRun_setScc]
      exact ⟨fun r c => hS.hbm_cols r.val c.val r.isLt c.isLt,
             fun a ha => hS.hbm_frame a (fun r c hr hc heq => ha ⟨⟨c, hc⟩, ⟨r, hr⟩, heq⟩)⟩
  | succ r ih =>
      intro k hkr stS hS
      have hk : k < 32 := by omega
      have hCond : ∀ w : Fin 4, (stS.waves w).sgprs 14 < (stS.waves w).sgprs 15 := by
        intro w
        rw [(hS.waves_inv w).s14, (hS.waves_inv w).s15, BitVec.lt_def,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by decide)]
        exact hk
      let stST := setAllWavesScc stS true
      have hTPre := gtrace_straight (W := 32) (s := stStorePre) (by decide) stST
      have hFpPre0 := EpochFpOk.of_flags false true false false hTPre (by decide) (by decide)
      have hFpPre : EpochFpOk (fun _ _ => False) (fun _ _ => True)
          (quadrantHbm outPtr bm ti tj) (fun _ _ => False)
          (straightTrace 32 stStorePre) stST :=
        hFpPre0.mono (fun _ _ h => Bool.noConfusion h) (fun _ _ _ => trivial)
          (fun _ _ h => Bool.noConfusion h) (fun _ _ h => Bool.noConfusion h)
      have ⟨_, hAddrMid⟩ := roofWgWP_linear_lockRun (by decide) (s := stStorePre)
        (by decide) (by decide)
        (stStorePre_wp bm bn ti tj k inPtr outPtr hti htj hk hdim hbmInit stN.lds stS hS)
        (DrfAlongLockstep.of_readOnly hTPre (by decide) (by decide))
      let stMid := MProg.lockRun (straightTrace 32 stStorePre) stST
      have hTW := gtrace_straight (W := 32) (s := stStoreWrite) (by decide) stMid
      have hFpW0 := EpochFpOk.globalStore_frame 2 6 (fun w ofs => w == .b32 && ofs == 0)
        hTW (by decide) (by decide) (by decide) (by decide) (by decide)
      have hFpW : EpochFpOk (fun _ _ => False) (fun _ _ => True)
          (quadrantHbm outPtr bm ti tj) (fun _ _ => False)
          (straightTrace 32 stStoreWrite) stMid := by
        refine hFpW0.mono (fun _ _ h => h) (fun _ _ h => False.elim h) (fun u a h => ?_)
          (fun _ _ h => h)
        rcases h with ⟨wd, ofs, hP, l, d, hd, rfl⟩
        simp only [Bool.and_eq_true, beq_iff_eq] at hP
        obtain ⟨rfl, rfl⟩ := hP
        have hd0 : d = 0 := by simpa [GWidth.dwords] using hd
        subst hd0
        obtain ⟨hs6, hs7, hv2⟩ := hAddrMid u
        have hu := u.isLt; have hl := l.isLt
        have houtBound : 4 * ((tj * 64 + (2 * k + u.val / 2)) * (64 * bm) +
            (ti * 64 + (32 * (u.val % 2) + l.val))) < 2 ^ 32 := by
          have := tile_cell_lt_2p32 bn bm tj ti (2 * k + u.val / 2) (32 * (u.val % 2) + l.val)
            htj hti (by omega) (by omega) (by rw [Nat.mul_comm]; exact hdim); omega
        have hV2Ext : ((stMid.waves u).vgprs l 2).zeroExtend 64 =
            BitVec.ofNat 64 (4 * ((tj * 64 + (2 * k + u.val / 2)) * (64 * bm) +
              (ti * 64 + (32 * (u.val % 2) + l.val)))) := by
          rw [hv2 l]; roof_bv_word
        rw [hs6, hs7, bvAddr64_bvSplitPtr64, hV2Ext]
        exact ⟨⟨2 * k + u.val / 2, by omega⟩, ⟨32 * (u.val % 2) + l.val, by omega⟩,
               by dsimp; omega, by dsimp; omega, by simp [outCellAddr64]⟩
      have hFpBody : EpochFpOk (fun _ _ => False) (fun _ _ => True)
          (quadrantHbm outPtr bm ti tj) (fun _ _ => False)
          (straightTrace 32 stStoreBody) stST := by
        rw [straightTrace_splitSeqAt 32 12 stStoreBody (by decide) (by decide)]
        exact hFpPre.append hFpW
      have hDrfBody : DrfAlongLockstep (straightTrace 32 stStoreBody) stST :=
        hFpBody.drf (fun _ _ _ _ h => False.elim h)
          (fun u₁ u₂ a hne hw => ⟨fun h => h, quadrantHbm_disj bm bn ti tj outPtr hti htj hdim u₁ u₂ a hne hw⟩)
      have ⟨hTBody, hNextInv⟩ := roofWgWP_linear_lockRun (by decide) (s := stStoreBody)
        (by decide) (by decide)
        (stStoreIter_wp bm bn ti tj k inPtr outPtr hti htj hk hdim hbmInit stN hN stS hS) hDrfBody
      let stNext := bumpAllWavesIter (MProg.lockRun (straightTrace 32 stStoreBody) stST) 14
      obtain ⟨trRest, hTRest, hFpRest, hOut, hFrame⟩ := ih (k + 1) (by omega) stNext hNextInv
      let trAll := MItem.op (privOp (privSetScc true)) ::
        (straightTrace 32 stStoreBody ++ MItem.op (privOp (privBumpIter 14)) :: trRest)
      have hFpAll : EpochFpOk (fun _ _ => False) (fun _ _ => True)
          (quadrantHbm outPtr bm ti tj) (fun _ _ => False) trAll stS := by
        have hEq : trAll =
            (([MItem.op (privOp (privSetScc true))] ++ straightTrace 32 stStoreBody) ++
              [MItem.op (privOp (privBumpIter 14))]) ++ trRest := by
          simp [trAll, List.append_assoc]
        rw [hEq]
        have h1 := (EpochFpOk.privOp _ _ _ _ (privSetScc true) stS).append (by
          rw [MProg.lockRun_setScc]; exact hFpBody)
        have h2 := h1.append (EpochFpOk.privOp _ _ _ _ (privBumpIter 14) _)
        refine h2.append ?_
        have hRun2 : MProg.lockRun
            (([MItem.op (privOp (privSetScc true))] ++ straightTrace 32 stStoreBody) ++
              [MItem.op (privOp (privBumpIter 14))]) stS = stNext := by
          rw [MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_setScc, MProg.lockRun_bumpIter]
        rwa [hRun2]
      refine ⟨trAll, GTrace.forRange_iter hCond hTBody hTRest, hFpAll, ?_⟩
      dsimp only [trAll]
      rw [MProg.lockRun_cons_setScc, MProg.lockRun_append, MProg.lockRun_cons_bumpIter]
      exact ⟨hOut, hFrame⟩

/-- **`LockTraceCert` for 4-Wave `SwizzledTransposeMultiWaveRdna3`.** -/
theorem swizzledTranspose64Rdna3_lockTraceCert
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (wgZ : BitVec 32)
    (_hbm_pos : 0 < bm) (_hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := mkKernarg inPtr outPtr (BitVec.ofNat 32 (64 * bm)) (BitVec.ofNat 32 (64 * bn))
    let st₀ := abiInitBvWorkgroupState 4 32 SwizzledTransposeMultiWaveRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    LockTraceCert SwizzledTransposeMultiWaveRdna3.kernel st₀ (fun stF =>
      (∀ r c : Fin 64,
        stF.hbm (outCellAddr64 outPtr bm ti tj c.val r.val) =
          hbmInit (inCellAddr64 inPtr bn ti tj r.val c.val)) ∧
      (∀ a : BitVec 64, ¬ tileOutAddrs64 bm outPtr ti tj a → stF.hbm a = hbmInit a)) := by
  intro ka st₀
  have hTi64 : 64 * ti < 2 ^ 32 := by
    have h1 : 64 * ti ≤ 64 * bm := Nat.mul_le_mul_left _ (by omega)
    have h2 : 64 * bm ≤ 64 * (bm * bn) :=
      Nat.mul_le_mul_left 64 (Nat.le_mul_of_pos_right bm (by omega))
    omega
  have hTj64 : 64 * tj < 2 ^ 32 := by
    have h1 : 64 * tj ≤ 64 * bn := Nat.mul_le_mul_left _ (by omega)
    have h2 : 64 * bn ≤ 64 * (bm * bn) :=
      Nat.mul_le_mul_left 64 (Nat.le_mul_of_pos_left bn (by omega))
    omega
  have hTPro := gtrace_straight (W := 32) (s := stProlog) (by decide) st₀
  have hFpPro := EpochFpOk.of_noMem hTPro (by decide) (by decide)
  have ⟨_, hInv0⟩ := roofWgWP_linear_lockRun (by decide) (s := stProlog) (by decide) (by decide)
    (stProlog_wp bm bn ti tj inPtr outPtr wgZ hTi64 hTj64 hbmInit)
    (DrfAlongLockstep.of_readOnly hTPro (by decide) (by decide))
  let st1 := MProg.lockRun (straightTrace 32 stProlog) st₀
  obtain ⟨trL, hTL, hFpL, stN, hN, hRunL⟩ :=
    stLoadLoop_trace_fp bm bn ti tj inPtr outPtr hti htj hdim hbmInit 32 0 rfl st1 hInv0
  let stAfterL := setAllWavesScc stN false
  have hTReset := gtrace_straight (W := 32) (s := stResetIter) (by decide) stAfterL
  have hFpReset := EpochFpOk.of_noMem hTReset (by decide) (by decide)
  have ⟨_, hStore0⟩ := roofWgWP_linear_lockRun (by decide) (s := stResetIter) (by decide) (by decide)
    (stResetIter_wp bm bn ti tj inPtr outPtr hbmInit stN hN)
    (DrfAlongLockstep.of_readOnly hTReset (by decide) (by decide))
  let stS0 := MProg.lockRun (straightTrace 32 stResetIter) stAfterL
  obtain ⟨trS, hTS, hFpS, hOut, hFrame⟩ :=
    stStoreLoop_trace_fp bm bn ti tj inPtr outPtr hti htj hdim hbmInit stN hN 32 0 rfl stS0 hStore0
  -- Combine `GTrace`:
  have hTTail : GTrace (splitSeqAt 11 stInner).2 st1
      (trL ++ ([MItem.barrier] ++ (straightTrace 32 stResetIter ++ trS))) := by
    refine GTrace.seq hTL ?_
    rw [hRunL]
    exact GTrace.seq GTrace.barrier (GTrace.seq hTReset hTS)
  have hTInner : GTrace stInner st₀
      (straightTrace 32 stProlog ++
        (trL ++ ([MItem.barrier] ++ (straightTrace 32 stResetIter ++ trS)))) :=
    gtrace_splitSeqAt 11 stInner (by decide) (by decide) hTPro hTTail
  -- Combine `DrfAlongLockstep` across the single barrier:
  have hDrfEp0 : DrfAlongLockstep (straightTrace 32 stProlog ++ trL) st₀ :=
    ((hFpPro.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
      (fun _ _ h => h) (fun _ _ _ => trivial)).append hFpL).drf
      (fun u₁ u₂ a hne hw => ⟨fun h => h, quadrantLds_disj u₁ u₂ a hne hw⟩)
      (fun _ _ _ _ h => False.elim h)
  have hDrfEp1 : DrfAlongLockstep (straightTrace 32 stResetIter ++ trS) stAfterL :=
    ((hFpReset.mono (fun _ _ h => h) (fun _ _ _ => trivial)
      (fun _ _ h => False.elim h) (fun _ _ h => h)).append hFpS).drf
      (fun _ _ _ _ h => False.elim h)
      (fun u₁ u₂ a hne hw => ⟨fun h => h, quadrantHbm_disj bm bn ti tj outPtr hti htj hdim u₁ u₂ a hne hw⟩)
  have hListEq :
      straightTrace 32 stProlog ++
        (trL ++ ([MItem.barrier] ++ (straightTrace 32 stResetIter ++ trS))) =
      (straightTrace 32 stProlog ++ trL) ++
        MItem.barrier :: (straightTrace 32 stResetIter ++ trS) := by
    simp [List.append_assoc]
  have hRunEp0 : MProg.lockRun (straightTrace 32 stProlog ++ trL) st₀ = stAfterL := by
    rw [MProg.lockRun_append, hRunL]
  have hDrfFull : DrfAlongLockstep
      (straightTrace 32 stProlog ++
        (trL ++ ([MItem.barrier] ++ (straightTrace 32 stResetIter ++ trS)))) st₀ := by
    rw [hListEq]
    refine DrfAlongLockstep.append_barrier hDrfEp0 ?_
    rwa [hRunEp0]
  refine ⟨_, GTrace.ctaGrid hTInner, hDrfFull, ?_⟩
  rw [hListEq, MProg.lockRun_append, MProg.lockRun_cons_barrier, hRunEp0, MProg.lockRun_append]
  exact ⟨hOut, hFrame⟩

/-- **Emitted-Binary In-Flight Soundness for 4-Wave `SwizzledTransposeMultiWaveRdna3` (`vk.emitted`).** -/
theorem swizzledTranspose64Rdna3_emitted_inflight_refines_hbm
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (wgZ : BitVec 32)
    (hbm_pos : 0 < bm) (hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 18)
    (hbmInit : BitVec 64 → BitVec 32) :
    let vk := OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified
    let ka := mkKernarg inPtr outPtr (BitVec.ofNat 32 (64 * bm)) (BitVec.ofNat 32 (64 * bn))
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 4 32 vk.compiled.abi
          hbmInit ka (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ) stF →
      (∀ r c : Fin 64,
        stF.hbm (outCellAddr64 outPtr bm ti tj c.val r.val) =
          hbmInit (inCellAddr64 inPtr bn ti tj r.val c.val)) ∧
      (∀ a : BitVec 64, ¬ tileOutAddrs64 bm outPtr ti tj a → stF.hbm a = hbmInit a) :=
  inflightFt_emitted_of_lockTraceCert_vk OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified
    swizzledTranspose64Rdna3_gInflightCheck hbmInit
    (mkKernarg inPtr outPtr (BitVec.ofNat 32 (64 * bm)) (BitVec.ofNat 32 (64 * bn)))
    (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    (swizzledTranspose64Rdna3_lockTraceCert bm bn ti tj inPtr outPtr wgZ
      hbm_pos hbn_pos hti htj hdim hbmInit)

end SwizzledTranspose64

-- ===========================================================================
-- 3. `IndustrialWmmaGemmRdna3` (`NW = 8`, 128×128×32 Double-Buffered WMMA GEMM)
-- ===========================================================================

section IndustrialWmmaGemm

set_option maxRecDepth 8192

open OpLean.Examples
open OpLean.Examples.IndustrialWmmaGemmRdna3

private def indPingPongHalfTrips : GDimExpr :=
  match IndustrialWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ ht _ _ _ _) => ht
  | _ => .const 0

private def writeStageNoBar (waitK regA regB aBase bBase : Nat) : GStmt :=
  .seq (.waitVm waitK)
    (.seq (.ldsWrite 3 (GRegSpan.v regA 4) aBase .b128 (.xorSwizzle 4 4) 0)
      (.seq (.ldsWrite 3 (GRegSpan.v regB 4) bBase .b128 (.xorSwizzle 4 4) 0)
        (.waitLgkm 0)))

private def writeStageWithBar (waitK regA regB aBase bBase : Nat) : GStmt :=
  .seq (.waitVm waitK)
    (.seq (.ldsWrite 3 (GRegSpan.v regA 4) aBase .b128 (.xorSwizzle 4 4) 0)
      (.seq (.ldsWrite 3 (GRegSpan.v regB 4) bBase .b128 (.xorSwizzle 4 4) 0)
        (.seq (.waitLgkm 0) .barrier)))

private def stageLdsPair (aBase bBase : Nat) (u : Fin 8) (a : Nat) : Prop :=
  ownedLdsImage aBase u a ∨ ownedLdsImage bBase u a

private theorem stageLdsPair_disj {aBase bBase : Nat}
    (ha : aBase % 4 = 0) (hb : bBase % 4 = 0) (hab : bBase = aBase + 4096) :
    ∀ u₁ u₂ : Fin 8, ∀ a, u₁ ≠ u₂ → stageLdsPair aBase bBase u₁ a → ¬ stageLdsPair aBase bBase u₂ a := by
  intro u₁ u₂ a hne h₁ h₂
  rcases h₁ with h₁ | h₁ <;> rcases h₂ with h₂ | h₂
  · exact ownedLdsImage_disj ha u₁ u₂ a hne h₁ h₂
  · have ⟨_, l₁⟩ := ownedLdsImage_range ha h₁
    have ⟨g₂, _⟩ := ownedLdsImage_range hb h₂
    have := u₁.isLt; omega
  · have ⟨g₁, _⟩ := ownedLdsImage_range hb h₁
    have ⟨_, l₂⟩ := ownedLdsImage_range ha h₂
    have := u₂.isLt; omega
  · exact ownedLdsImage_disj hb u₁ u₂ a hne h₁ h₂

private theorem stageLdsPair_0_lt8192 {u : Fin 8} {a : Nat}
    (h : stageLdsPair 0 4096 u a) : a < 8192 := by
  have := u.isLt
  rcases h with h | h
  · have ⟨_, l⟩ := ownedLdsImage_range (by decide) h; omega
  · have ⟨_, l⟩ := ownedLdsImage_range (by decide) h; omega

private theorem stageLdsPair_1_ge8192 {u : Fin 8} {a : Nat}
    (h : stageLdsPair 8192 12288 u a) : 8192 ≤ a := by
  rcases h with h | h
  · have ⟨g, _⟩ := ownedLdsImage_range (by decide) h; omega
  · have ⟨g, _⟩ := ownedLdsImage_range (by decide) h; omega

private theorem writeStageNoBar_fp {st : BvWorkgroupState 8 32}
    (waitK regA regB aBase bBase : Nat) (ha : aBase % 4 = 0) (hb : bBase % 4 = 0)
    (hMem : (writeStageNoBar waitK regA regB aBase bBase).checkAll
      (isFramedDsWrite 3 (fun w ofs => w == .b128 && (ofs == aBase || ofs == bBase)))
      (fun _ => true) = true)
    (hv3 : ∀ (w : Fin 8) (l : Fin 32),
      (st.waves w).vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l)) :
    EpochFpOk (stageLdsPair aBase bBase) (fun _ _ => False)
      (fun _ _ => False) (fun _ _ => False)
      (straightTrace 32 (writeStageNoBar waitK regA regB aBase bBase)) st := by
  have hStr : IsStraightGStmt (writeStageNoBar waitK regA regB aBase bBase) = true := rfl
  have hBar : (writeStageNoBar waitK regA regB aBase bBase).hasBarrier = false := rfl
  have hF3 : (writeStageNoBar waitK regA regB aBase bBase).checkAll
      (fun ins => !instrWritesVgpr ins 3) (fun _ => true) = true := rfl
  have hT := gtrace_straight (W := 32) hStr st
  have hFp0 := EpochFpOk.dsWrite_frame 3
    (fun w ofs => w == .b128 && (ofs == aBase || ofs == bBase)) hT hBar hF3 hMem
  refine hFp0.mono (fun u a h => ?_) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
  rcases h with ⟨wd, ofs, hP, l, d, hd, rfl⟩
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hP
  obtain ⟨rfl, hOff⟩ := hP
  simp only [GWidth.dwords] at hd
  rw [hv3 u l, bv32_swiz512_toNat]
  rcases hOff with rfl | rfl
  · exact Or.inl ⟨l, d, hd, rfl⟩
  · exact Or.inr ⟨l, d, hd, rfl⟩

private def isStage0DsReadOrGlobalLoad : Cdna3Instr → Bool
  | .dsRead .b128 _ adr ofs =>
      ((adr == 4 || adr == 5) && decide (ofs ≤ 768)) ||
      ((adr == 6 || adr == 7) && decide (ofs ≤ 5888))
  | .globalLoad .. => true
  | ins => !instrTouchesMem ins

private theorem isStage0DsReadOrGlobalLoad_elim (ins : Cdna3Instr)
    (h : isStage0DsReadOrGlobalLoad ins = true) :
    (∃ vdst adr ofs, ins = .dsRead .b128 vdst adr ofs ∧
      (((adr = 4 ∨ adr = 5) ∧ ofs ≤ 768) ∨ ((adr = 6 ∨ adr = 7) ∧ ofs ≤ 5888))) ∨
    (∃ wd vdst va sa ofs, ins = .globalLoad wd vdst va sa ofs) ∨
    instrTouchesMem ins = false := by
  cases ins with
  | dsRead wd vdst adr ofs =>
      cases wd with
      | «b128» =>
          simp only [isStage0DsReadOrGlobalLoad, Bool.or_eq_true, Bool.and_eq_true,
            beq_iff_eq, decide_eq_true_eq] at h
          exact Or.inl ⟨vdst, adr, ofs, rfl, h⟩
      | «b32» | «b64» =>
          simp [isStage0DsReadOrGlobalLoad, instrTouchesMem] at h
  | globalLoad wd vdst va sa ofs =>
      exact Or.inr (Or.inl ⟨wd, vdst, va, sa, ofs, rfl⟩)
  | _ =>
      simp only [isStage0DsReadOrGlobalLoad, Bool.not_eq_true'] at h
      exact Or.inr (Or.inr h)

private theorem dsRead_stage0_lt8192 {g : GStmt} {st : BvWorkgroupState 8 32} {tr : MProg 32}
    (hT : GTrace g st tr) (hB : g.hasBarrier = false)
    (hF4 : g.checkAll (fun ins => !instrWritesVgpr ins 4) (fun _ => true) = true)
    (hF5 : g.checkAll (fun ins => !instrWritesVgpr ins 5) (fun _ => true) = true)
    (hF6 : g.checkAll (fun ins => !instrWritesVgpr ins 6) (fun _ => true) = true)
    (hF7 : g.checkAll (fun ins => !instrWritesVgpr ins 7) (fun _ => true) = true)
    (hMem : g.checkAll isStage0DsReadOrGlobalLoad (fun _ => true) = true)
    (hV : ∀ (u : Fin 8) (l : Fin 32),
      ((st.waves u).vgprs l 4).toNat ≤ 3312 ∧
      ((st.waves u).vgprs l 5).toNat ≤ 3312 ∧
      ((st.waves u).vgprs l 6).toNat ≤ 2288 ∧
      ((st.waves u).vgprs l 7).toNat ≤ 2288) :
    EpochFpOk (fun _ _ => False) (fun _ a => a < 8192) (fun _ _ => False) (fun _ _ => True) tr st := by
  have hNoBar := hT.no_barrier hB
  have hOps := hT.ops_checkAll hMem
  refine ⟨hNoBar, fun k o u hk => ?_⟩
  rcases hOps o (List.mem_of_getElem? hk) with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · rcases isStage0DsReadOrGlobalLoad_elim ins hins with
      ⟨vdst, adr, ofs, rfl, hCase⟩ | ⟨wd, vdst, va, sa, ofs, rfl⟩ | hnm
    · refine ⟨fun _ h => False.elim h, fun a ha => ?_,
              fun _ h => False.elim h, fun _ _ => trivial⟩
      obtain ⟨l, d, hd, rfl⟩ := ha
      simp only [GWidth.dwords] at hd
      obtain ⟨hv4, hv5, hv6, hv7⟩ := hV u l
      rcases hCase with ⟨rfl | rfl, hOfs⟩ | ⟨rfl | rfl, hOfs⟩
      · rw [hT.lockAt_vgpr_frame 4 hF4 k u l]; omega
      · rw [hT.lockAt_vgpr_frame 5 hF5 k u l]; omega
      · rw [hT.lockAt_vgpr_frame 6 hF6 k u l]; omega
      · rw [hT.lockAt_vgpr_frame 7 hF7 k u l]; omega
    · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ _ => trivial⟩
    · dsimp only [instrOp]
      rw [instrFp_of_not_touchesMem _ _ hnm]
      exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
             fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩
  · exact ⟨fun _ h => False.elim h, fun _ h => False.elim h,
           fun _ h => False.elim h, fun _ h => False.elim h⟩

private theorem v4567_stage0_bounds {st : BvWorkgroupState 8 32}
    (hv4 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l))
    (hv5 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1)))
    (hv6 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l))
    (hv7 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1)))
    (u : Fin 8) (l : Fin 32) :
    ((st.waves u).vgprs l 4).toNat ≤ 3312 ∧
    ((st.waves u).vgprs l 5).toNat ≤ 3312 ∧
    ((st.waves u).vgprs l 6).toNat ≤ 2288 ∧
    ((st.waves u).vgprs l 7).toNat ≤ 2288 := by
  have hu := u.isLt; have hl := l.isLt
  have hx : (l.val % 16) ^^^ 1 < 16 := Nat.xor_lt_two_pow (n := 4) (by omega) (by decide)
  rw [hv4 u l, hv5 u l, hv6 u l, hv7 u l]
  unfold swizReadLoByte TiledWmmaGemmRdna3.swizReadLoByte
  simp only [BitVec.toNat_ofNat]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [Nat.mod_eq_of_lt (by omega)]; omega
  · rw [Nat.mod_eq_of_lt (by omega)]; omega
  · rw [Nat.mod_eq_of_lt (by omega)]; omega
  · rw [Nat.mod_eq_of_lt (by omega)]; omega

private def store4Stmt (rowGrp : Nat) : GStmt :=
  .seq (.globalStore (.v (56 + rowGrp) 1) 24 8 0 .b32 1 32)
  (.seq (.globalStore (.v (72 + rowGrp) 1) 24 8 64 .b32 1 32)
  (.seq (.globalStore (.v (88 + rowGrp) 1) 24 8 128 .b32 1 32)
        (.globalStore (.v (104 + rowGrp) 1) 24 8 192 .b32 1 32)))

private def bumpV24Stmt : GStmt :=
  .valuOp (.v 24 1) .add [.reg (.s 17 1), .reg (.v 24 1)] 1

private theorem store4Stmt_fp_and_frame {st : BvWorkgroupState 8 32}
    (bm bn ti tj rowGrp : Nat) (hGrp : rowGrp < 16) (cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (hs8 : ∀ w : Fin 8, (st.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1)
    (hs9 : ∀ w : Fin 8, (st.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2)
    (hs17 : ∀ w : Fin 8, (st.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn)))
    (hv24 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 24 = BitVec.ofNat 32
      (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16)))) :
    let tr4 := straightTrace 32 (store4Stmt rowGrp)
    EpochFpOk (fun _ _ => False) (fun _ _ => False)
      (waveCTileAddrs64 (128 * bn) cPtr ti tj) (fun _ _ => False) tr4 st ∧
    let st' := MProg.lockRun tr4 st
    (∀ w : Fin 8, (st'.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1) ∧
    (∀ w : Fin 8, (st'.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2) ∧
    (∀ w : Fin 8, (st'.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn))) ∧
    (∀ (w : Fin 8) (l : Fin 32), (st'.waves w).vgprs l 24 = (st.waves w).vgprs l 24) := by
  have hStr : IsStraightGStmt (store4Stmt rowGrp) = true := rfl
  have hBar : (store4Stmt rowGrp).hasBarrier = false := rfl
  have hFV : (store4Stmt rowGrp).checkAll (fun ins => !instrWritesVgpr ins 24) (fun _ => true) = true := rfl
  have hFS8 : (store4Stmt rowGrp).checkAll (fun ins => !instrWritesSgpr ins 8) (fun it => it != 8) = true := rfl
  have hFS9 : (store4Stmt rowGrp).checkAll (fun ins => !instrWritesSgpr ins 9) (fun it => it != 9) = true := rfl
  have hFS17 : (store4Stmt rowGrp).checkAll (fun ins => !instrWritesSgpr ins 17) (fun it => it != 17) = true := rfl
  have hMem : (store4Stmt rowGrp).checkAll
      (isFramedGlobalStore 24 8 (fun w ofs => w == .b32 && (ofs == 0 || ofs == 64 || ofs == 128 || ofs == 192)))
      (fun _ => true) = true := rfl
  have hT := gtrace_straight (W := 32) hStr st
  have hFp0 := EpochFpOk.globalStore_frame 24 8
    (fun w ofs => w == .b32 && (ofs == 0 || ofs == 64 || ofs == 128 || ofs == 192))
    hT hBar hFV hFS8 hFS9 hMem
  have hFp : EpochFpOk (fun _ _ => False) (fun _ _ => False)
      (waveCTileAddrs64 (128 * bn) cPtr ti tj) (fun _ _ => False)
      (straightTrace 32 (store4Stmt rowGrp)) st := by
    refine hFp0.mono (fun _ _ h => h) (fun _ _ h => h) (fun u a h => ?_) (fun _ _ h => h)
    rcases h with ⟨wd, ofs, hP, l, d, hd, rfl⟩
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hP
    obtain ⟨rfl, hOff⟩ := hP
    have hd0 : d = 0 := by simpa [GWidth.dwords] using hd
    subst hd0
    rw [hs8 u, hs9 u, bvAddr64_bvSplitPtr64, hv24 u l]
    have hl := l.isLt
    rcases hOff with ((rfl | rfl) | rfl) | rfl
    · have hEq := bv64_epilog_store_addr bm bn ti tj rowGrp 0 hGrp (by decide) cPtr u l hti htj hDimC
      exact ⟨⟨2 * rowGrp + l.val / 16, by omega⟩, ⟨16 * 0 + l.val % 16, by omega⟩, by simpa [Nat.add_assoc] using hEq⟩
    · have hEq := bv64_epilog_store_addr bm bn ti tj rowGrp 1 hGrp (by decide) cPtr u l hti htj hDimC
      exact ⟨⟨2 * rowGrp + l.val / 16, by omega⟩, ⟨16 * 1 + l.val % 16, by omega⟩, by simpa [Nat.add_assoc] using hEq⟩
    · have hEq := bv64_epilog_store_addr bm bn ti tj rowGrp 2 hGrp (by decide) cPtr u l hti htj hDimC
      exact ⟨⟨2 * rowGrp + l.val / 16, by omega⟩, ⟨16 * 2 + l.val % 16, by omega⟩, by simpa [Nat.add_assoc] using hEq⟩
    · have hEq := bv64_epilog_store_addr bm bn ti tj rowGrp 3 hGrp (by decide) cPtr u l hti htj hDimC
      exact ⟨⟨2 * rowGrp + l.val / 16, by omega⟩, ⟨16 * 3 + l.val % 16, by omega⟩, by simpa [Nat.add_assoc] using hEq⟩
  exact ⟨hFp,
    fun w => (hT.lockRun_sgpr_frame 8 hFS8 w).trans (hs8 w),
    fun w => (hT.lockRun_sgpr_frame 9 hFS9 w).trans (hs9 w),
    fun w => (hT.lockRun_sgpr_frame 17 hFS17 w).trans (hs17 w),
    fun w l => hT.lockRun_vgpr_frame 24 hFV w l⟩

private theorem storeRowGroupWith_fp {st : BvWorkgroupState 8 32}
    (bm bn ti tj rowGrp : Nat) (hGrp : rowGrp < 15) (cPtr : BitVec 64) (tail : GStmt)
    (hti : ti < bm) (htj : tj < bn) (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (hs8 : ∀ w : Fin 8, (st.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1)
    (hs9 : ∀ w : Fin 8, (st.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2)
    (hs17 : ∀ w : Fin 8, (st.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn)))
    (hv24 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 24 = BitVec.ofNat 32
      (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16))))
    (hTail : ∀ stNext : BvWorkgroupState 8 32,
      (∀ w : Fin 8, (stNext.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1) →
      (∀ w : Fin 8, (stNext.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2) →
      (∀ w : Fin 8, (stNext.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn))) →
      (∀ (w : Fin 8) (l : Fin 32), (stNext.waves w).vgprs l 24 = BitVec.ofNat 32
        (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * (rowGrp + 1) + l.val / 16) * (128 * bn) +
          (tj * 128 + (w.val % 2) * 64 + l.val % 16)))) →
      EpochFpOk (fun _ _ => False) (fun _ _ => False)
        (waveCTileAddrs64 (128 * bn) cPtr ti tj) (fun _ _ => False)
        (straightTrace 32 tail) stNext) :
    EpochFpOk (fun _ _ => False) (fun _ _ => False)
      (waveCTileAddrs64 (128 * bn) cPtr ti tj) (fun _ _ => False)
      (straightTrace 32 (storeRowGroupWith rowGrp tail)) st := by
  have hSplit : straightTrace 32 (storeRowGroupWith rowGrp tail) =
      (straightTrace 32 (store4Stmt rowGrp) ++ straightTrace 32 bumpV24Stmt) ++
        straightTrace 32 tail := by
    simp [storeRowGroupWith, store4Stmt, bumpV24Stmt, List.append_assoc]
  rw [hSplit]
  obtain ⟨hFp4, hs8', hs9', hs17', hv24'⟩ := store4Stmt_fp_and_frame (st := st)
    bm bn ti tj rowGrp (by omega) cPtr hti htj hDimC hs8 hs9 hs17 hv24
  let st1 := MProg.lockRun (straightTrace 32 (store4Stmt rowGrp)) st
  have hTB := gtrace_straight (W := 32) (s := bumpV24Stmt) rfl st1
  have hFpB : EpochFpOk (fun _ _ => False) (fun _ _ => False)
      (waveCTileAddrs64 (128 * bn) cPtr ti tj) (fun _ _ => False)
      (straightTrace 32 bumpV24Stmt) st1 :=
    (EpochFpOk.of_noMem hTB rfl rfl).mono
      (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => False.elim h) (fun _ _ h => h)
  refine (hFp4.append hFpB).append ?_
  rw [MProg.lockRun_append]
  let st2 := MProg.lockRun (straightTrace 32 bumpV24Stmt) st1
  have hv24_1 : ∀ (w : Fin 8) (l : Fin 32), (st1.waves w).vgprs l 24 = BitVec.ofNat 32
      (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16))) :=
    fun w l => (hv24' w l).trans (hv24 w l)
  have ⟨_, hv24_2⟩ := roofWgWP_linear_lockRun (by decide) (s := bumpV24Stmt) rfl rfl
    (Q := fun st' => ∀ (w : Fin 8) (l : Fin 32), (st'.waves w).vgprs l 24 = BitVec.ofNat 32
      (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * (rowGrp + 1) + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16))))
    (fun {prog base exitId} =>
      roofWgWP_of_readOnly
        (P := fun w ws => ∀ l : Fin 32, ws.vgprs l 24 = BitVec.ofNat 32
          (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * (rowGrp + 1) + l.val / 16) * (128 * bn) +
            (tj * 128 + (w.val % 2) * 64 + l.val % 16))))
        (fun w => by
          dsimp only [bumpV24Stmt]
          roof_bv_exec [hs17' w, hv24_1 w]
          exact ⟨fun l => by
                   roof_bv_peel
                   rw [hs17' w]
                   exact bv32_epilog_bump_v24 bm bn ti tj rowGrp hGrp w l hti htj hDimC,
                 by roof_bv_peel, by roof_bv_peel⟩)
        (fun _ hP _ _ w l => hP w l))
    (DrfAlongLockstep.of_readOnly hTB rfl rfl)
  exact hTail st2
    (fun w => (hTB.lockRun_sgpr_frame 8 rfl w).trans (hs8' w))
    (fun w => (hTB.lockRun_sgpr_frame 9 rfl w).trans (hs9' w))
    (fun w => (hTB.lockRun_sgpr_frame 17 rfl w).trans (hs17' w))
    hv24_2

private theorem epilogStores_fp {st : BvWorkgroupState 8 32}
    (bm bn ti tj : Nat) (cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn) (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (hs8 : ∀ w : Fin 8, (st.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1)
    (hs9 : ∀ w : Fin 8, (st.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2)
    (hs17 : ∀ w : Fin 8, (st.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn)))
    (hv24 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 24 = BitVec.ofNat 32
      (4 * ((ti * 128 + (w.val / 2) * 32 + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16)))) :
    EpochFpOk (fun _ _ => False) (fun _ _ => False)
      (waveCTileAddrs64 (128 * bn) cPtr ti tj) (fun _ _ => False)
      (straightTrace 32 (dropSeq 71 ppEpilog)) st := by
  change EpochFpOk _ _ _ _
    (straightTrace 32
      (storeRowGroupWith 0 (storeRowGroupWith 1 (storeRowGroupWith 2
      (storeRowGroupWith 3 (storeRowGroupWith 4 (storeRowGroupWith 5
      (storeRowGroupWith 6 (storeRowGroupWith 7 (storeRowGroupWith 8
      (storeRowGroupWith 9 (storeRowGroupWith 10 (storeRowGroupWith 11
      (storeRowGroupWith 12 (storeRowGroupWith 13 (storeRowGroupWith 14
        storeRowGroupLastStmt)))))))))))))))) st
  have hv24_0 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 24 = BitVec.ofNat 32
      (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * 0 + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16))) := by
    simpa using hv24
  refine storeRowGroupWith_fp bm bn ti tj 0 (by decide) cPtr _ hti htj hDimC hs8 hs9 hs17 hv24_0 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 1 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 2 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 3 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 4 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 5 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 6 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 7 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 8 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 9 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 10 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 11 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 12 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 13 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun _ s8 s9 s17 v24 => ?_)
  refine storeRowGroupWith_fp bm bn ti tj 14 (by decide) cPtr _ hti htj hDimC s8 s9 s17 v24 (fun st15 s8 s9 s17 v24 => ?_)
  have hLastEq : straightTrace 32 storeRowGroupLastStmt = straightTrace 32 (store4Stmt 15) := rfl
  rw [hLastEq]
  exact (store4Stmt_fp_and_frame (st := st15) bm bn ti tj 15 (by decide) cPtr hti htj hDimC s8 s9 s17 v24).1

set_option maxHeartbeats 2400000 in
private theorem indPingPongLoop_trace_drf
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn)
    (hDimC' : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (hkLlt : kLoop < 2 ^ 32)
    (hNlt : 128 * bn < 2 ^ 32) (hTi128 : 128 * ti < 2 ^ 32) (hTj128 : 128 * tj < 2 ^ 32)
    (hBoundA : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hBoundB : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 128) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 128 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 128), k < 32 * (kLoop + 1) → B k (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (t : Nat) (row col : Fin 128), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 128 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 128 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 128 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 128 + c.val))))
    (hW : WmmaIntExact HwFp.wmmaDot) :
    ∀ (rem i : Nat), i + rem = kLoop →
      ∀ (pre : MProg 32) (stEpoch : BvWorkgroupState 8 32),
        EpochFpOk (fun _ _ => False) (fun _ a => 8192 ≤ a) (fun _ _ => False) (fun _ _ => True)
          pre stEpoch →
        WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i (MProg.lockRun pre stEpoch) →
        ∃ trL : MProg 32,
          GTrace (.pingPong "k_double_buf" 20 13 indPingPongHalfTrips .skip ppPhase0 ppPhase1 ppEpilog)
            (MProg.lockRun pre stEpoch) trL ∧
          DrfAlongLockstep (pre ++ trL) stEpoch ∧
          let stF := MProg.lockRun (pre ++ trL) stEpoch
          (∀ row col : Fin 128,
            stF.hbm (cCellAddr64 cPtr (128 * bn) (ti * 128 + row.val) (tj * 128 + col.val)) =
              natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
                (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0)) ∧
          (∀ memAddr : BitVec 64, ¬ cTileAddrs128 (128 * bn) cPtr ti tj memAddr →
            stF.hbm memAddr = hbmInit memAddr) := by
  intro rem
  induction rem with
  | zero =>
      intro i hi pre stEpoch hPreFp hInvN
      have hik : i = kLoop := by omega
      subst i
      let stN := MProg.lockRun pre stEpoch
      have hExit : ∀ w : Fin 8, ¬ (stN.waves w).sgprs 20 < (stN.waves w).sgprs 13 := by
        intro w
        rw [(hInvN.waves_inv w).s20, (hInvN.waves_inv w).s13, BitVec.lt_def]
        omega
      let stNF := setAllWavesScc stN false
      have hwInv : ∀ w : Fin 8,
          WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w kLoop (stNF.waves w) :=
        fun w => waveHeaderInv_setScc bm bn kLoop ti tj aPtr bPtr cPtr A B w kLoop (hInvN.waves_inv w) false
      -- Epilog chunk 1: `writeStageWithBar 2 8 12 0 4096` (`(splitSeqAt 5 ppEpilog).1`)
      have hFpE0 : EpochFpOk (stageLdsPair 0 4096) (fun _ _ => False)
          (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) stNF :=
        writeStageNoBar_fp 2 8 12 0 4096 (by decide) (by decide) (by decide)
          (fun w l => (hwInv w).v3 l)
      have hDrfE0 : DrfAlongLockstep
          (stripTrace 32 (splitSeqAt 5 ppEpilog).1) stNF := by
        have hEq : stripTrace 32 (splitSeqAt 5 ppEpilog).1 =
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096) := rfl
        rw [hEq]
        exact hFpE0.drf (fun u₁ u₂ a hne hw =>
          ⟨fun h => h, stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
          (fun _ _ _ _ h => False.elim h)
      have ⟨_, hStage0⟩ := roofWgWP_straight_lockRun (by decide)
        (s := (splitSeqAt 5 ppEpilog).1) (by decide)
        (fun {prog base exitId} =>
          writeABStage_wg_wp (st := stNF) 2 8 12 0 4096 (2 * kLoop) ti tj rfl (by decide) A B
            (fun w l => (hwInv w).v3 l)
            (fun w l d hd => (hwInv w).evenA l d hd)
            (fun w l d hd => (hwInv w).evenB l d hd)
            (Q := fun st' => ∃ outLds0, st' = { stNF with «lds» := outLds0 } ∧
              LdsStageLoaded 0 4096 (2 * kLoop) ti tj A B outLds0)
            (fun outLds0 hS => ⟨outLds0, rfl, hS⟩))
        hDrfE0
      obtain ⟨outLds0, hStAfterE0Eq, hStage0Loaded⟩ := hStage0
      let stAfterE0 := MProg.lockRun (straightTrace 32 (splitSeqAt 5 ppEpilog).1) stNF
      have hStage0' : LdsStageLoaded 0 4096 (2 * kLoop) ti tj A B stAfterE0.lds := by
        dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact hStage0Loaded
      -- Epilog chunk 2: `wmma2x4Stmt 0 4096` (`(splitSeqAt 24 (splitSeqAt 5 ppEpilog).2).1`)
      have hTW0 := gtrace_straight (W := 32) (s := wmma2x4Stmt 0 4096) (by decide) stAfterE0
      have hFpW0 : EpochFpOk (fun _ _ => False) (fun _ a => a < 8192)
          (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 (wmma2x4Stmt 0 4096)) stAfterE0 :=
        dsRead_stage0_lt8192
          hTW0 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
          (v4567_stage0_bounds
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v4 l)
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v5 l)
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v6 l)
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v7 l))
      have ⟨_, hh1, hs1, hframe1, hAcc1⟩ := roofWgWP_linear_lockRun (by decide)
        (s := wmma2x4Stmt 0 4096) (by decide) (by decide)
        (fun {prog base exitId} =>
          wmma2x4_wg_wp (st := stAfterE0) A B ti tj (2 * kLoop) 0 4096
            (fun r k => hA_val r (16 * (2 * kLoop) + k.val) (by omega))
            (fun k c => hB_val (16 * (2 * kLoop) + k.val) c (by omega))
            (fun row col => hAccPref (2 * kLoop) row col (by omega))
            hStage0'
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v4 l)
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v5 l)
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v6 l)
            (fun w l => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v7 l)
            (fun w ms ns l ele => by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).acc ms ns l ele)
            (fun st1 hh1 _ _ hs1 hfr1 hAcc1 =>
              And.intro hh1 (And.intro hs1 (And.intro hfr1 hAcc1))))
        (DrfAlongLockstep.of_readOnly hTW0 (by decide) (by decide))
      let st1 := MProg.lockRun (straightTrace 32 (wmma2x4Stmt 0 4096)) stAfterE0
      -- Epilog chunk 3: `writeStageWithBar 0 16 20 8192 12288`
      have hv3_1 : ∀ (w : Fin 8) (l : Fin 32),
          (st1.waves w).vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l) := by
        intro w l; rw [hframe1 w l 3 (by decide)]; dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v3 l
      have hFpE1 : EpochFpOk (stageLdsPair 8192 12288) (fun _ _ => False)
          (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 (writeStageNoBar 0 16 20 8192 12288)) st1 :=
        writeStageNoBar_fp 0 16 20 8192 12288 (by decide) (by decide) (by decide) hv3_1
      have hDrfE1 : DrfAlongLockstep
          (stripTrace 32 (writeStageWithBar 0 16 20 8192 12288)) st1 := by
        have hEq : stripTrace 32 (writeStageWithBar 0 16 20 8192 12288) =
            straightTrace 32 (writeStageNoBar 0 16 20 8192 12288) := rfl
        rw [hEq]
        exact hFpE1.drf (fun u₁ u₂ a hne hw =>
          ⟨fun h => h, stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
          (fun _ _ _ _ h => False.elim h)
      have ⟨_, outLds1, hStAfterE1Eq, hStage1Loaded⟩ := roofWgWP_straight_lockRun (by decide)
        (s := writeStageWithBar 0 16 20 8192 12288) (by decide)
        (fun {prog base exitId} =>
          writeABStage_wg_wp (st := st1) 0 16 20 8192 12288 (2 * kLoop + 1) ti tj rfl (by decide) A B
            hv3_1
            (fun w l d hd => by rw [hframe1 w l (16 + d) (by omega)]; dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).oddA l d hd)
            (fun w l d hd => by rw [hframe1 w l (20 + d) (by omega)]; dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).oddB l d hd)
            (Q := fun st' => ∃ outLds1, st' = { st1 with «lds» := outLds1 } ∧
              LdsStageLoaded 8192 12288 (2 * kLoop + 1) ti tj A B outLds1)
            (fun outLds1 hS => ⟨outLds1, rfl, hS⟩))
        hDrfE1
      let stAfterE1 := MProg.lockRun (straightTrace 32 (writeStageWithBar 0 16 20 8192 12288)) st1
      have hStage1' : LdsStageLoaded 8192 12288 (2 * kLoop + 1) ti tj A B stAfterE1.lds := by
        dsimp only [stAfterE1]; rw [hStAfterE1Eq]; exact hStage1Loaded
      -- Epilog chunk 4: `wmma2x4Stmt 8192 12288`
      have hTW1 := gtrace_straight (W := 32) (s := wmma2x4Stmt 8192 12288) (by decide) stAfterE1
      have hFpW1 : EpochFpOk (fun _ _ => False) (fun _ a => 8192 ≤ a)
          (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 (wmma2x4Stmt 8192 12288)) stAfterE1 :=
        EpochFpOk.dsRead_offset_ge 8192 hTW1 (by decide) (by decide)
      have ⟨_, hh2, hs2, hframe2, hAcc2⟩ := roofWgWP_linear_lockRun (by decide)
        (s := wmma2x4Stmt 8192 12288) (by decide) (by decide)
        (fun {prog base exitId} =>
          wmma2x4_wg_wp (st := stAfterE1) A B ti tj (2 * kLoop + 1) 8192 12288
            (fun r k => hA_val r (16 * (2 * kLoop + 1) + k.val) (by omega))
            (fun k c => hB_val (16 * (2 * kLoop + 1) + k.val) c (by omega))
            (fun row col => hAccPref (2 * kLoop + 1) row col (by omega))
            hStage1'
            (fun w l => by dsimp only [stAfterE1]; rw [hStAfterE1Eq, hframe1 w l 4 (by decide)]; dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v4 l)
            (fun w l => by dsimp only [stAfterE1]; rw [hStAfterE1Eq, hframe1 w l 5 (by decide)]; dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v5 l)
            (fun w l => by dsimp only [stAfterE1]; rw [hStAfterE1Eq, hframe1 w l 6 (by decide)]; dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v6 l)
            (fun w l => by dsimp only [stAfterE1]; rw [hStAfterE1Eq, hframe1 w l 7 (by decide)]; dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v7 l)
            (fun w ms ns l ele => by dsimp only [stAfterE1]; rw [hStAfterE1Eq]; exact hAcc1 w ms ns l ele)
            (fun st2 hh2 _ _ hs2 hfr2 hAcc2 =>
              And.intro hh2 (And.intro hs2 (And.intro hfr2 hAcc2))))
        (DrfAlongLockstep.of_readOnly hTW1 (by decide) (by decide))
      let st2 := MProg.lockRun (straightTrace 32 (wmma2x4Stmt 8192 12288)) stAfterE1
      -- Epilog chunk 5: C address calculation (`(splitSeqAt 13 (dropSeq 58 ppEpilog)).1`)
      let epCAddr := (splitSeqAt 13 (dropSeq 58 ppEpilog)).1
      have hTCAddr := gtrace_straight (W := 32) (s := epCAddr) (by decide) st2
      have hFpCAddr := EpochFpOk.of_noMem hTCAddr (by decide) (by decide)
      have heqS2 : ∀ w : Fin 8, (st2.waves w).sgprs = (stNF.waves w).sgprs := fun w =>
        (hs2 w).1.trans (by dsimp only [stAfterE1]; rw [hStAfterE1Eq]; exact (hs1 w).1.trans (by dsimp only [stAfterE0]; rw [hStAfterE0Eq]))
      have ⟨_, hh3, hs8_3, hs9_3, hs17_3, hscc3, hv24_3, hAcc3⟩ := roofWgWP_linear_lockRun (by decide)
        (s := epCAddr) (by decide) (by decide)
        (fun {prog base exitId} =>
          epilog_c_addr_wg_wp (st := st2) bm bn kLoop ti tj cPtr hti htj hDimC' hNlt hTi128 hTj128
            (fun w => by rw [heqS2 w]; exact (hwInv w).s8)
            (fun w => by rw [heqS2 w]; exact (hwInv w).s9)
            (fun w => by rw [heqS2 w]; exact (hwInv w).s11)
            (fun w => by rw [heqS2 w]; exact (hwInv w).s14)
            (fun w => by rw [heqS2 w]; exact (hwInv w).s15)
            (fun w => by rw [heqS2 w]; exact (hwInv w).s17)
            (fun w l => by
              rw [hframe2 w l 0 (by decide)]; dsimp only [stAfterE1]; rw [hStAfterE1Eq, hframe1 w l 0 (by decide)]
              dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact (hwInv w).v0 l)
            A B
            (fun w ms ns l ele => by
              simpa [show 16 * (2 * kLoop + 1 + 1) = 32 * (kLoop + 1) by omega] using hAcc2 w ms ns l ele)
            (fun st3 hh3 _ _ hs8' hs9' hs17' hscc3 hv24' hAcc3 =>
              And.intro hh3 (And.intro hs8' (And.intro hs9' (And.intro hs17'
                (And.intro hscc3 (And.intro hv24' hAcc3)))))))
        (DrfAlongLockstep.of_readOnly hTCAddr (by decide) (by decide))
      let st3 := MProg.lockRun (straightTrace 32 epCAddr) st2
      -- Epilog chunk 6: 16 store-row groups (`dropSeq 71 ppEpilog`)
      have hFpStores := epilogStores_fp (st := st3) bm bn ti tj cPtr hti htj hDimC'
        hs8_3 hs9_3 hs17_3 hv24_3
      have hDrfStores : DrfAlongLockstep (straightTrace 32 (dropSeq 71 ppEpilog)) st3 :=
        hFpStores.drf (fun _ _ _ _ h => False.elim h)
          (fun u₁ u₂ a hne hw => ⟨fun h => h, waveCTileAddrs64_disj hti htj hDimC' u₁ u₂ a hne hw⟩)
      have hscc3' : ∀ w : Fin 8, (st3.waves w).scc = false := fun w =>
        (hscc3 w).trans ((hs2 w).2.trans (by
          dsimp only [stAfterE1]; rw [hStAfterE1Eq]; exact (hs1 w).2.trans (by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; rfl)))
      have hHbm3 : st3.hbm = hbmInit :=
        hh3.trans (hh2.trans (by
          dsimp only [stAfterE1]; rw [hStAfterE1Eq]; exact hh1.trans (by dsimp only [stAfterE0]; rw [hStAfterE0Eq]; exact hInvN.hbm_eq)))
      have ⟨_, hOut, hFrame⟩ := roofWgWP_linear_lockRun (by decide)
        (s := dropSeq 71 ppEpilog) (by decide) (by decide)
        (fun {prog base exitId} =>
          epilog_stores_wg_wp (st := st3) bm bn kLoop ti tj cPtr hti htj hDimC'
            hs8_3 hs9_3 hs17_3 hscc3' hv24_3 A B hbmInit hHbm3 hAcc3)
        hDrfStores
      -- `ppEpilog` is a straight-line `GStmt`!
      have hTEpilog := gtrace_straight (W := 32) (s := ppEpilog) (by decide) stNF
      have hTLoop : GTrace
          (.pingPong "k_double_buf" 20 13 indPingPongHalfTrips .skip ppPhase0 ppPhase1 ppEpilog)
          stN (MItem.op (privOp (privSetScc false)) :: straightTrace 32 ppEpilog) :=
        GTrace.pingPongLoop_exit hExit hTEpilog
      -- Decompose `straightTrace 32 ppEpilog` across its 2 barriers:
      have hEpTraceEq : straightTrace 32 ppEpilog =
          straightTrace 32 (writeStageNoBar 2 8 12 0 4096) ++
          MItem.barrier ::
            ((straightTrace 32 (wmma2x4Stmt 0 4096) ++
              straightTrace 32 (writeStageNoBar 0 16 20 8192 12288)) ++
            MItem.barrier ::
              ((straightTrace 32 (wmma2x4Stmt 8192 12288) ++ straightTrace 32 epCAddr) ++
                straightTrace 32 (dropSeq 71 ppEpilog))) := rfl
      -- DRF of Epoch A (`pre ++ [setScc false] ++ writeStageNoBar 2 8 12 0 4096`):
      have hFpEpA : EpochFpOk (stageLdsPair 0 4096) (fun _ a => 8192 ≤ a)
          (fun _ _ => False) (fun _ _ => True)
          ((pre ++ [MItem.op (privOp (privSetScc false))]) ++
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) stEpoch := by
        refine ((hPreFp.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h)).append
          (EpochFpOk.privOp _ _ _ _ _ stN)).append ?_
        rw [MProg.lockRun_append, MProg.lockRun_setScc]
        exact hFpE0.mono (fun _ _ h => h) (fun _ _ h => False.elim h)
          (fun _ _ h => h) (fun _ _ h => False.elim h)
      have hDrfEpA := hFpEpA.drf
        (fun u₁ u₂ a hne hw =>
          ⟨by have := stageLdsPair_0_lt8192 hw; omega,
           stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
        (fun _ _ _ _ h => False.elim h)
      have hRunEpA : MProg.lockRun
          ((pre ++ [MItem.op (privOp (privSetScc false))]) ++
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) stEpoch = stAfterE0 := by
        rw [MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_setScc]
        dsimp only [stAfterE0]
        have h1 : straightTrace 32 (splitSeqAt 5 ppEpilog).1 =
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096) ++ [MItem.barrier] := rfl
        rw [h1, MProg.lockRun_append, MProg.lockRun_barrier]
      -- DRF of Epoch B (`wmma2x4Stmt 0 4096 ++ writeStageNoBar 0 16 20 8192 12288`):
      have hFpEpB : EpochFpOk (stageLdsPair 8192 12288) (fun _ a => a < 8192)
          (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 (wmma2x4Stmt 0 4096) ++
            straightTrace 32 (writeStageNoBar 0 16 20 8192 12288)) stAfterE0 :=
        (hFpW0.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h)).append
        (hFpE1.mono (fun _ _ h => h) (fun _ _ h => False.elim h)
          (fun _ _ h => h) (fun _ _ h => False.elim h))
      have hDrfEpB := hFpEpB.drf
        (fun u₁ u₂ a hne hw =>
          ⟨by have := stageLdsPair_1_ge8192 hw; omega,
           stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
        (fun _ _ _ _ h => False.elim h)
      have hRunEpB : MProg.lockRun
          (straightTrace 32 (wmma2x4Stmt 0 4096) ++
            straightTrace 32 (writeStageNoBar 0 16 20 8192 12288)) stAfterE0 = stAfterE1 := by
        rw [MProg.lockRun_append]
        dsimp only [stAfterE1]
        have h1 : straightTrace 32 (writeStageWithBar 0 16 20 8192 12288) =
            straightTrace 32 (writeStageNoBar 0 16 20 8192 12288) ++ [MItem.barrier] := rfl
        rw [h1, MProg.lockRun_append, MProg.lockRun_barrier]
      -- DRF of Epoch C (`wmma2x4Stmt 8192 12288 ++ epCAddr ++ epilogStores`):
      have hFpW1NoHbmR : EpochFpOk (fun _ _ => False) (fun _ _ => True)
          (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 (wmma2x4Stmt 8192 12288)) stAfterE1 :=
        (EpochFpOk.of_flags false true false false hTW1 (by decide) (by decide)).mono
          (fun _ _ h => Bool.noConfusion h) (fun _ _ _ => trivial)
          (fun _ _ h => Bool.noConfusion h) (fun _ _ h => Bool.noConfusion h)
      have hFpEpC : EpochFpOk (fun _ _ => False) (fun _ _ => True)
          (waveCTileAddrs64 (128 * bn) cPtr ti tj) (fun _ _ => False)
          ((straightTrace 32 (wmma2x4Stmt 8192 12288) ++ straightTrace 32 epCAddr) ++
            straightTrace 32 (dropSeq 71 ppEpilog)) stAfterE1 := by
        refine ((hFpW1NoHbmR.mono (fun _ _ h => h) (fun _ _ h => h)
          (fun _ _ h => False.elim h) (fun _ _ h => h)).append
          (hFpCAddr.mono (fun _ _ h => h) (fun _ _ _ => trivial)
            (fun _ _ h => False.elim h) (fun _ _ h => h))).append ?_
        rw [MProg.lockRun_append]
        exact hFpStores.mono (fun _ _ h => h) (fun _ _ _ => trivial)
          (fun _ _ h => h) (fun _ _ h => h)
      have hDrfEpC := hFpEpC.drf (fun _ _ _ _ h => False.elim h)
        (fun u₁ u₂ a hne hw => ⟨fun h => h, waveCTileAddrs64_disj hti htj hDimC' u₁ u₂ a hne hw⟩)
      have hListEq :
          pre ++ (MItem.op (privOp (privSetScc false)) :: straightTrace 32 ppEpilog) =
          ((pre ++ [MItem.op (privOp (privSetScc false))]) ++
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) ++
          MItem.barrier ::
            ((straightTrace 32 (wmma2x4Stmt 0 4096) ++
              straightTrace 32 (writeStageNoBar 0 16 20 8192 12288)) ++
            MItem.barrier ::
              ((straightTrace 32 (wmma2x4Stmt 8192 12288) ++ straightTrace 32 epCAddr) ++
                straightTrace 32 (dropSeq 71 ppEpilog))) := by
        rw [hEpTraceEq]; simp [List.append_assoc]
      have hDrfAll : DrfAlongLockstep
          (pre ++ (MItem.op (privOp (privSetScc false)) :: straightTrace 32 ppEpilog)) stEpoch := by
        rw [hListEq]
        refine DrfAlongLockstep.append_barrier hDrfEpA ?_
        rw [hRunEpA]
        refine DrfAlongLockstep.append_barrier hDrfEpB ?_
        rwa [hRunEpB]
      refine ⟨_, hTLoop, hDrfAll, ?_⟩
      dsimp only
      rw [hListEq, MProg.lockRun_append, MProg.lockRun_cons_barrier, hRunEpA,
          MProg.lockRun_append, MProg.lockRun_cons_barrier, hRunEpB,
          MProg.lockRun_append, MProg.lockRun_append]
      exact ⟨hOut, hFrame⟩
  | succ r ih =>
      intro i hir pre stEpoch hPreFp hInvI
      have hi : i < kLoop := by omega
      let stI := MProg.lockRun pre stEpoch
      have hCond : ∀ w : Fin 8, (stI.waves w).sgprs 20 < (stI.waves w).sgprs 13 := by
        intro w
        rw [(hInvI.waves_inv w).s20, (hInvI.waves_inv w).s13, BitVec.lt_def,
            BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt hkLlt]
        exact hi
      let stIT := setAllWavesScc stI true
      have hwInv : ∀ w : Fin 8,
          WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w i (stIT.waves w) :=
        fun w => waveHeaderInv_setScc bm bn kLoop ti tj aPtr bPtr cPtr A B w i (hInvI.waves_inv w) true
      -- `ppPhase0`: pre-barrier Stage 0 write + post-barrier Stage 0 prefetch & WMMA:
      have hFpP0W : EpochFpOk (stageLdsPair 0 4096) (fun _ _ => False)
          (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) stIT :=
        writeStageNoBar_fp 2 8 12 0 4096 (by decide) (by decide) (by decide)
          (fun w l => (hwInv w).v3 l)
      have hDrfP0W : DrfAlongLockstep (stripTrace 32 (splitSeqAt 5 ppPhase0).1) stIT := by
        have hEq : stripTrace 32 (splitSeqAt 5 ppPhase0).1 =
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096) := rfl
        rw [hEq]
        exact hFpP0W.drf (fun u₁ u₂ a hne hw =>
          ⟨fun h => h, stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
          (fun _ _ _ _ h => False.elim h)
      have ⟨_, outLds0, hStP0BarEq, hStage0Loaded⟩ := roofWgWP_straight_lockRun (by decide)
        (s := (splitSeqAt 5 ppPhase0).1) (by decide)
        (fun {prog base exitId} =>
          writeABStage_wg_wp (st := stIT) 2 8 12 0 4096 (2 * i) ti tj rfl (by decide) A B
            (fun w l => (hwInv w).v3 l)
            (fun w l d hd => (hwInv w).evenA l d hd)
            (fun w l d hd => (hwInv w).evenB l d hd)
            (Q := fun st' => ∃ outLds0, st' = { stIT with «lds» := outLds0 } ∧
              LdsStageLoaded 0 4096 (2 * i) ti tj A B outLds0)
            (fun outLds0 hS => ⟨outLds0, rfl, hS⟩))
        hDrfP0W
      let stAfterP0Bar := MProg.lockRun (straightTrace 32 (splitSeqAt 5 ppPhase0).1) stIT
      let p0Post := (splitSeqAt 5 ppPhase0).2
      have hTP0Post := gtrace_straight (W := 32) (s := p0Post) (by decide) stAfterP0Bar
      have hFpP0Post : EpochFpOk (fun _ _ => False) (fun _ a => a < 8192)
          (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 p0Post) stAfterP0Bar :=
        dsRead_stage0_lt8192
          hTP0Post (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
          (v4567_stage0_bounds
            (fun w l => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v4 l)
            (fun w l => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v5 l)
            (fun w l => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v6 l)
            (fun w l => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v7 l))
      have ⟨_, hMid⟩ := roofWgWP_linear_lockRun (by decide) (s := p0Post) (by decide) (by decide)
        (Q := WgPingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i)
        (fun {prog base exitId} => by
          change RoofWgWP prog base exitId (.seq (prefetchABStmt 8 12) (wmma2x4Stmt 0 4096)) stAfterP0Bar
            (WgPingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i)
          refine roofWgWP_seq ?_
          refine prefetchAB_wg_wp (st := stAfterP0Bar) kLoop ti tj (2 * i + 1) 8 12 aPtr bPtr A B hbmInit
            (Or.inl rfl) rfl (by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact hInvI.hbm_eq) (by omega)
            (fun w l => hBoundA w (2 * i + 2) l (by omega))
            (fun w l => hBoundB w (2 * i + 2) l (by omega))
            (fun w => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).s4)
            (fun w => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).s5)
            (fun w => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).s6)
            (fun w => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).s7)
            (fun w => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).s16)
            (fun w l => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v1 l)
            (fun w l => by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v2 l)
            hA_mem hB_mem (fun st1 hh1 hl1 _ hs1 hframe1 hv1' hv2' heA' heB' => ?_)
          have hStage1 : LdsStageLoaded 0 4096 (2 * i) ti tj A B st1.lds := by
            rw [hl1]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact hStage0Loaded
          refine wmma2x4_wg_wp A B ti tj (2 * i) 0 4096
            (fun r k => hA_val r (16 * (2 * i) + k.val) (by omega))
            (fun k c => hB_val (16 * (2 * i) + k.val) c (by omega))
            (fun row col => hAccPref (2 * i) row col (by omega))
            hStage1
            (fun w l => by rw [hframe1 w l 4 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v4 l)
            (fun w l => by rw [hframe1 w l 5 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v5 l)
            (fun w l => by rw [hframe1 w l 6 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v6 l)
            (fun w l => by rw [hframe1 w l 7 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v7 l)
            (fun w ms ns l ele => by
              rw [hframe1 w l (accBase ms ns + ele.val) (by unfold accBase; omega) (by unfold accBase; omega) (by unfold accBase; omega)]
              dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).acc ms ns l ele)
            (fun stF hhF _ _ hsF hframeF hAccF => ?_)
          refine (⟨hhF.trans hh1, fun w => ?_⟩ : WgPingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i stF)
          have heqS : (stF.waves w).sgprs = (stIT.waves w).sgprs :=
            (hsF w).1.trans ((hs1 w).1.trans (by dsimp only [stAfterP0Bar]; rw [hStP0BarEq]))
          exact ⟨by rw [heqS]; exact (hwInv w).s4, by rw [heqS]; exact (hwInv w).s5,
            by rw [heqS]; exact (hwInv w).s6, by rw [heqS]; exact (hwInv w).s7,
            by rw [heqS]; exact (hwInv w).s8, by rw [heqS]; exact (hwInv w).s9,
            by rw [heqS]; exact (hwInv w).s11, by rw [heqS]; exact (hwInv w).s12,
            by rw [heqS]; exact (hwInv w).s13, by rw [heqS]; exact (hwInv w).s14,
            by rw [heqS]; exact (hwInv w).s15, by rw [heqS]; exact (hwInv w).s16,
            by rw [heqS]; exact (hwInv w).s17, by rw [heqS]; exact (hwInv w).s20,
            fun l => by rw [hframeF w l 0 (by decide), hframe1 w l 0 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v0 l,
            fun l => by rw [hframeF w l 1 (by decide)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using hv1' w l,
            fun l => by rw [hframeF w l 2 (by decide)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using hv2' w l,
            fun l => by rw [hframeF w l 3 (by decide), hframe1 w l 3 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v3 l,
            fun l => by rw [hframeF w l 4 (by decide), hframe1 w l 4 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v4 l,
            fun l => by rw [hframeF w l 5 (by decide), hframe1 w l 5 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v5 l,
            fun l => by rw [hframeF w l 6 (by decide), hframe1 w l 6 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v6 l,
            fun l => by rw [hframeF w l 7 (by decide), hframe1 w l 7 (by decide) (by decide) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).v7 l,
            fun l d hd => by rw [hframeF w l (8 + d) (by omega)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using heA' w l d hd,
            fun l d hd => by rw [hframeF w l (12 + d) (by omega)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using heB' w l d hd,
            fun l d hd => by rw [hframeF w l (16 + d) (by omega), hframe1 w l (16 + d) (by omega) (by omega) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).oddA l d hd,
            fun l d hd => by rw [hframeF w l (20 + d) (by omega), hframe1 w l (20 + d) (by omega) (by omega) (by omega)]; dsimp only [stAfterP0Bar]; rw [hStP0BarEq]; exact (hwInv w).oddB l d hd,
            hAccF w⟩)
        (DrfAlongLockstep.of_readOnly hTP0Post (by decide) (by decide))
      have hRunP0Eq : MProg.lockRun (straightTrace 32 ppPhase0) stIT =
          MProg.lockRun (straightTrace 32 p0Post) stAfterP0Bar := by
        rw [straightTrace_splitSeqAt 32 5 ppPhase0 (by decide) (by decide), MProg.lockRun_append]
      let stM := MProg.lockRun (straightTrace 32 ppPhase0) stIT
      have hMid' : WgPingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i stM := by
        dsimp only [stM]; rwa [hRunP0Eq]
      have hwMid := hMid'.waves_mid
      -- `ppPhase1`: pre-barrier Stage 1 write + post-barrier Stage 1 prefetch & WMMA:
      have hFpP1W : EpochFpOk (stageLdsPair 8192 12288) (fun _ _ => False)
          (fun _ _ => False) (fun _ _ => False)
          (straightTrace 32 (writeStageNoBar 2 16 20 8192 12288)) stM :=
        writeStageNoBar_fp 2 16 20 8192 12288 (by decide) (by decide) (by decide)
          (fun w l => (hwMid w).v3 l)
      have hDrfP1W : DrfAlongLockstep (stripTrace 32 (splitSeqAt 5 ppPhase1).1) stM := by
        have hEq : stripTrace 32 (splitSeqAt 5 ppPhase1).1 =
            straightTrace 32 (writeStageNoBar 2 16 20 8192 12288) := rfl
        rw [hEq]
        exact hFpP1W.drf (fun u₁ u₂ a hne hw =>
          ⟨fun h => h, stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
          (fun _ _ _ _ h => False.elim h)
      have ⟨_, outLds1, hStP1BarEq, hStage1Loaded⟩ := roofWgWP_straight_lockRun (by decide)
        (s := (splitSeqAt 5 ppPhase1).1) (by decide)
        (fun {prog base exitId} =>
          writeABStage_wg_wp (st := stM) 2 16 20 8192 12288 (2 * i + 1) ti tj rfl (by decide) A B
            (fun w l => (hwMid w).v3 l)
            (fun w l d hd => (hwMid w).oddA l d hd)
            (fun w l d hd => (hwMid w).oddB l d hd)
            (Q := fun st' => ∃ outLds1, st' = { stM with «lds» := outLds1 } ∧
              LdsStageLoaded 8192 12288 (2 * i + 1) ti tj A B outLds1)
            (fun outLds1 hS => ⟨outLds1, rfl, hS⟩))
        hDrfP1W
      let stAfterP1Bar := MProg.lockRun (straightTrace 32 (splitSeqAt 5 ppPhase1).1) stM
      let p1Post := (splitSeqAt 5 ppPhase1).2
      have hTP1Post := gtrace_straight (W := 32) (s := p1Post) (by decide) stAfterP1Bar
      have hFpP1Post : EpochFpOk (fun _ _ => False) (fun _ a => 8192 ≤ a)
          (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 p1Post) stAfterP1Bar :=
        EpochFpOk.dsRead_offset_ge 8192 hTP1Post (by decide) (by decide)
      have ⟨_, hNextInv0⟩ := roofWgWP_linear_lockRun (by decide) (s := p1Post) (by decide) (by decide)
        (Q := fun stF => WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit (i + 1) (bumpAllWavesIter stF 20))
        (fun {prog base exitId} => by
          change RoofWgWP prog base exitId (.seq (prefetchABStmt 16 20) (wmma2x4Stmt 8192 12288)) stAfterP1Bar
            (fun stF => WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit (i + 1) (bumpAllWavesIter stF 20))
          refine roofWgWP_seq ?_
          refine prefetchAB_wg_wp (st := stAfterP1Bar) kLoop ti tj (2 * i + 2) 16 20 aPtr bPtr A B hbmInit
            (Or.inr rfl) rfl (by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact hMid'.hbm_eq) (by omega)
            (fun w l => hBoundA w (2 * i + 3) l (by omega))
            (fun w l => hBoundB w (2 * i + 3) l (by omega))
            (fun w => by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).s4)
            (fun w => by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).s5)
            (fun w => by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).s6)
            (fun w => by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).s7)
            (fun w => by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).s16)
            (fun w l => by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v1 l)
            (fun w l => by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v2 l)
            hA_mem hB_mem (fun st1 hh1 hl1 _ hs1 hframe1 hv1' hv2' hoA' hoB' => ?_)
          have hStage1 : LdsStageLoaded 8192 12288 (2 * i + 1) ti tj A B st1.lds := by
            rw [hl1]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact hStage1Loaded
          refine wmma2x4_wg_wp A B ti tj (2 * i + 1) 8192 12288
            (fun r k => hA_val r (16 * (2 * i + 1) + k.val) (by omega))
            (fun k c => hB_val (16 * (2 * i + 1) + k.val) c (by omega))
            (fun row col => hAccPref (2 * i + 1) row col (by omega))
            hStage1
            (fun w l => by rw [hframe1 w l 4 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v4 l)
            (fun w l => by rw [hframe1 w l 5 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v5 l)
            (fun w l => by rw [hframe1 w l 6 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v6 l)
            (fun w l => by rw [hframe1 w l 7 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v7 l)
            (fun w ms ns l ele => by
              rw [hframe1 w l (accBase ms ns + ele.val) (by unfold accBase; omega) (by unfold accBase; omega) (by unfold accBase; omega)]
              dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).acc ms ns l ele)
            (fun stF hhF _ _ hsF hframeF hAccF => ?_)
          refine (⟨hhF.trans hh1, fun w => ?_⟩ :
            WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit (i + 1) (bumpAllWavesIter stF 20))
          have heqS : (stF.waves w).sgprs = (stM.waves w).sgprs :=
            (hsF w).1.trans ((hs1 w).1.trans (by dsimp only [stAfterP1Bar]; rw [hStP1BarEq]))
          refine ⟨by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s4],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s5],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s6],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s7],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s8],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s9],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s11],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s12],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s13],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s14],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s15],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s16],
            by simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s17],
            by simp only [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s20]; exact bv32_bump_iter i (by omega),
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 0 (by decide), hframe1 w l 0 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v0 l,
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 1 (by decide)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hv1' w l,
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 2 (by decide)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hv2' w l,
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 3 (by decide), hframe1 w l 3 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v3 l,
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 4 (by decide), hframe1 w l 4 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v4 l,
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 5 (by decide), hframe1 w l 5 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v5 l,
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 6 (by decide), hframe1 w l 6 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v6 l,
            fun l => by dsimp only [bumpAllWavesIter]; rw [hframeF w l 7 (by decide), hframe1 w l 7 (by decide) (by decide) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; exact (hwMid w).v7 l,
            fun l d hd => by dsimp only [bumpAllWavesIter]; rw [hframeF w l (8 + d) (by omega), hframe1 w l (8 + d) (by omega) (by omega) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; simpa [show 2 * i + 2 = 2 * (i + 1) by omega] using (hwMid w).evenA l d hd,
            fun l d hd => by dsimp only [bumpAllWavesIter]; rw [hframeF w l (12 + d) (by omega), hframe1 w l (12 + d) (by omega) (by omega) (by omega)]; dsimp only [stAfterP1Bar]; rw [hStP1BarEq]; simpa [show 2 * i + 2 = 2 * (i + 1) by omega] using (hwMid w).evenB l d hd,
            fun l d hd => by dsimp only [bumpAllWavesIter]; rw [hframeF w l (16 + d) (by omega)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hoA' w l d hd,
            fun l d hd => by dsimp only [bumpAllWavesIter]; rw [hframeF w l (20 + d) (by omega)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hoB' w l d hd,
            fun ms ns l ele => by dsimp only [bumpAllWavesIter]; simpa [show 2 * i + 1 + 1 = 2 * (i + 1) by omega] using hAccF w ms ns l ele⟩)
        (DrfAlongLockstep.of_readOnly hTP1Post (by decide) (by decide))
      have hRunP1Eq : MProg.lockRun (straightTrace 32 ppPhase1) stM =
          MProg.lockRun (straightTrace 32 p1Post) stAfterP1Bar := by
        rw [straightTrace_splitSeqAt 32 5 ppPhase1 (by decide) (by decide), MProg.lockRun_append]
      let preNext : MProg 32 :=
        straightTrace 32 p1Post ++ [MItem.op (privOp (privBumpIter 20))]
      have hFpPreNext : EpochFpOk (fun _ _ => False) (fun _ a => 8192 ≤ a)
          (fun _ _ => False) (fun _ _ => True) preNext stAfterP1Bar :=
        hFpP1Post.append (EpochFpOk.privOp _ _ _ _ _ _)
      have hRunNextEq :
          bumpAllWavesIter (MProg.lockRun (straightTrace 32 ppPhase1) stM) 20 =
          MProg.lockRun preNext stAfterP1Bar := by
        rw [hRunP1Eq]
        dsimp only [preNext]
        rw [MProg.lockRun_append, MProg.lockRun_bumpIter]
      have hNextInv : WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit (i + 1)
          (MProg.lockRun preNext stAfterP1Bar) := by
        rw [← hRunNextEq, hRunP1Eq]; exact hNextInv0
      obtain ⟨trRest, hTRest, hDrfRest, hPostRest⟩ :=
        ih (i + 1) (by omega) preNext stAfterP1Bar hFpPreNext hNextInv
      have hTP0 := gtrace_straight (W := 32) (s := ppPhase0) (by decide) stIT
      have hTP1 := gtrace_straight (W := 32) (s := ppPhase1) (by decide) stM
      have hTRest' : GTrace
          (.pingPong "k_double_buf" 20 13 indPingPongHalfTrips .skip ppPhase0 ppPhase1 ppEpilog)
          (bumpAllWavesIter (MProg.lockRun (straightTrace 32 ppPhase1) stM) 20) trRest := by
        rwa [hRunNextEq]
      let trLoop := MItem.op (privOp (privSetScc true)) ::
        (straightTrace 32 ppPhase0 ++ straightTrace 32 ppPhase1 ++
          MItem.op (privOp (privBumpIter 20)) :: trRest)
      have hTLoop : GTrace
          (.pingPong "k_double_buf" 20 13 indPingPongHalfTrips .skip ppPhase0 ppPhase1 ppEpilog)
          stI trLoop :=
        GTrace.pingPongLoop_iter hCond hTP0 hTP1 hTRest'
      -- Assemble DRF across `ppPhase0`'s barrier and `ppPhase1`'s barrier:
      have hP0TraceEq : straightTrace 32 ppPhase0 =
          straightTrace 32 (writeStageNoBar 2 8 12 0 4096) ++
            MItem.barrier :: straightTrace 32 p0Post := rfl
      have hP1TraceEq : straightTrace 32 ppPhase1 =
          straightTrace 32 (writeStageNoBar 2 16 20 8192 12288) ++
            MItem.barrier :: straightTrace 32 p1Post := rfl
      -- Epoch 1 (`pre ++ [setScc true] ++ writeStageNoBar 2 8 12 0 4096`):
      have hFpEp1 : EpochFpOk (stageLdsPair 0 4096) (fun _ a => 8192 ≤ a)
          (fun _ _ => False) (fun _ _ => True)
          ((pre ++ [MItem.op (privOp (privSetScc true))]) ++
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) stEpoch := by
        refine ((hPreFp.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h)).append
          (EpochFpOk.privOp _ _ _ _ _ stI)).append ?_
        rw [MProg.lockRun_append, MProg.lockRun_setScc]
        exact hFpP0W.mono (fun _ _ h => h) (fun _ _ h => False.elim h)
          (fun _ _ h => h) (fun _ _ h => False.elim h)
      have hDrfEp1 := hFpEp1.drf
        (fun u₁ u₂ a hne hw =>
          ⟨by have := stageLdsPair_0_lt8192 hw; omega,
           stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
        (fun _ _ _ _ h => False.elim h)
      have hRunEp1 : MProg.lockRun
          ((pre ++ [MItem.op (privOp (privSetScc true))]) ++
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) stEpoch = stAfterP0Bar := by
        rw [MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_setScc]
        dsimp only [stAfterP0Bar]
        have h1 : straightTrace 32 (splitSeqAt 5 ppPhase0).1 =
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096) ++ [MItem.barrier] := rfl
        rw [h1, MProg.lockRun_append, MProg.lockRun_barrier]
      -- Epoch 2 (`p0Post ++ writeStageNoBar 2 16 20 8192 12288`):
      have hFpEp2 : EpochFpOk (stageLdsPair 8192 12288) (fun _ a => a < 8192)
          (fun _ _ => False) (fun _ _ => True)
          (straightTrace 32 p0Post ++
            straightTrace 32 (writeStageNoBar 2 16 20 8192 12288)) stAfterP0Bar := by
        refine (hFpP0Post.mono (fun _ _ h => False.elim h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h)).append ?_
        rw [← hRunP0Eq]
        exact hFpP1W.mono (fun _ _ h => h) (fun _ _ h => False.elim h)
          (fun _ _ h => h) (fun _ _ h => False.elim h)
      have hDrfEp2 := hFpEp2.drf
        (fun u₁ u₂ a hne hw =>
          ⟨by have := stageLdsPair_1_ge8192 hw; omega,
           stageLdsPair_disj (by decide) (by decide) rfl u₁ u₂ a hne hw⟩)
        (fun _ _ _ _ h => False.elim h)
      have hRunEp2 : MProg.lockRun
          (straightTrace 32 p0Post ++
            straightTrace 32 (writeStageNoBar 2 16 20 8192 12288)) stAfterP0Bar = stAfterP1Bar := by
        rw [MProg.lockRun_append, ← hRunP0Eq]
        dsimp only [stAfterP1Bar]
        have h1 : straightTrace 32 (splitSeqAt 5 ppPhase1).1 =
            straightTrace 32 (writeStageNoBar 2 16 20 8192 12288) ++ [MItem.barrier] := rfl
        rw [h1, MProg.lockRun_append, MProg.lockRun_barrier]
      have hListEq :
          pre ++ trLoop =
          ((pre ++ [MItem.op (privOp (privSetScc true))]) ++
            straightTrace 32 (writeStageNoBar 2 8 12 0 4096)) ++
          MItem.barrier ::
            ((straightTrace 32 p0Post ++
              straightTrace 32 (writeStageNoBar 2 16 20 8192 12288)) ++
            MItem.barrier :: (preNext ++ trRest)) := by
        dsimp only [trLoop, preNext]
        rw [hP0TraceEq, hP1TraceEq]
        simp [List.append_assoc]
      have hDrfAll : DrfAlongLockstep (pre ++ trLoop) stEpoch := by
        rw [hListEq]
        refine DrfAlongLockstep.append_barrier hDrfEp1 ?_
        rw [hRunEp1]
        refine DrfAlongLockstep.append_barrier hDrfEp2 ?_
        rwa [hRunEp2]
      refine ⟨trLoop, hTLoop, hDrfAll, ?_⟩
      dsimp only at hPostRest ⊢
      have hStateEq : MProg.lockRun (pre ++ trLoop) stEpoch =
          MProg.lockRun (preNext ++ trRest) stAfterP1Bar := by
        rw [hListEq, MProg.lockRun_append, MProg.lockRun_cons_barrier, hRunEp1,
            MProg.lockRun_append, MProg.lockRun_cons_barrier, hRunEp2]
      rwa [hStateEq]

set_option maxHeartbeats 800000 in
/-- **`LockTraceCert` for 8-Wave `IndustrialWmmaGemmRdna3`.** -/
theorem industrialWmmaGemmRdna3_lockTraceCert
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (wgZ : BitVec 32)
    (_hbm_pos : 0 < bm) (_hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn)
    (hDimA : 2 * (128 * bm) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimB : 2 * (128 * bn) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimC : 4 * (128 * bm) * (128 * bn) < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 128) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 128 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 128), k < 32 * (kLoop + 1) → B k (tj * 128 + c.val) < 256)
    (hAcc : ∀ (row col : Fin 128),
      (List.range (32 * (kLoop + 1))).foldl
        (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 128 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 128 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 128 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 128 + c.val))))
    (hW : WmmaIntExact HwFp.wmmaDot) :
    let K := 32 * (kLoop + 1)
    let M := 128 * bm
    let N := 128 * bn
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    let st₀ := abiInitBvWorkgroupState 8 32 IndustrialWmmaGemmRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    LockTraceCert IndustrialWmmaGemmRdna3.kernel st₀ (fun stF =>
      (∀ row col : Fin 128,
        stF.hbm (cCellAddr64 cPtr N (ti * 128 + row.val) (tj * 128 + col.val)) =
          natToF32Bits ((List.range K).foldl
            (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ cTileAddrs128 N cPtr ti tj memAddr →
        stF.hbm memAddr = hbmInit memAddr)) := by
  intro K M N ka st₀
  have hDimC' : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimC
  have hKlt : 32 * (kLoop + 1) < 2 ^ 32 := by
    have : 32 * (kLoop + 1) ≤ 2 * (128 * bm) * (32 * (kLoop + 1)) :=
      Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hkLlt : kLoop < 2 ^ 32 := by omega
  have hNlt : 128 * bn < 2 ^ 32 := by
    have : 128 * bn ≤ 4 * (128 * bm) * (128 * bn) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hN8 : 8 * (128 * bn) < 2 ^ 32 := by
    have hm2 : 2 ≤ 128 * bm := by omega
    have hmul := Nat.mul_le_mul_right (128 * bn) hm2
    omega
  have hTi128 : 128 * ti < 2 ^ 32 := by
    have h1 : 128 * ti ≤ 128 * bm := Nat.mul_le_mul_left _ (by omega)
    have hbm1 : 128 * bm ≤ 4 * (128 * bm) * (128 * bn) := by
      calc 128 * bm ≤ 4 * (128 * bm) := Nat.le_mul_of_pos_left _ (by omega)
        _ ≤ (4 * (128 * bm)) * (128 * bn) := Nat.le_mul_of_pos_right _ (by omega)
    omega
  have hTj128 : 128 * tj < 2 ^ 32 := by
    have h1 : 128 * tj ≤ 128 * bn := Nat.mul_le_mul_left _ (by omega)
    omega
  have hDimA' : 2 * ((128 * bm) * (32 * (kLoop + 1))) < 2 ^ 32 := by
    rw [← Nat.mul_assoc]; exact hDimA
  have hDimB' : 2 * ((128 * bn) * (32 * (kLoop + 1))) < 2 ^ 32 := by
    rw [← Nat.mul_assoc]; exact hDimB
  have hProdA : ∀ (w : Fin 8) (l : Fin 32),
      (32 * (kLoop + 1)) * (ti * 128 + w.val * 16 + l.val % 16) < 2 ^ 31 := by
    intro w l; have := w.isLt; have := l.isLt
    have h1 : (32 * (kLoop + 1)) * (ti * 128 + w.val * 16 + l.val % 16) ≤ (32 * (kLoop + 1)) * (128 * bm) :=
      Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_comm (32 * (kLoop + 1)) (128 * bm)] at h1; omega
  have hProdB : ∀ (w : Fin 8) (l : Fin 32),
      (32 * (kLoop + 1)) * (tj * 128 + w.val * 16 + l.val % 16) < 2 ^ 31 := by
    intro w l; have := w.isLt; have := l.isLt
    have h1 : (32 * (kLoop + 1)) * (tj * 128 + w.val * 16 + l.val % 16) ≤ (32 * (kLoop + 1)) * (128 * bn) :=
      Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_comm (32 * (kLoop + 1)) (128 * bn)] at h1; omega
  have hAccSub : ∀ (m : Nat) (row col : Fin 128), m ≤ 32 * (kLoop + 1) →
      (List.range m).foldl
        (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 ≤
      (List.range (32 * (kLoop + 1))).foldl
        (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 := by
    intro m row col hm
    rw [show 32 * (kLoop + 1) = m + (32 * (kLoop + 1) - m) by omega, List.range_add, List.foldl_append]
    generalize ((List.range m).foldl
      (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0) = baseSum
    clear hm
    induction (List.range (32 * (kLoop + 1) - m)) generalizing baseSum with
    | nil => simp
    | cons x xs ih =>
        simp only [List.map_cons, List.foldl_cons]
        have := ih (baseSum + A (ti * 128 + row.val) (m + x) * B (m + x) (tj * 128 + col.val))
        omega
  have hAccPref : ∀ (t : Nat) (row col : Fin 128), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24 := by
    intro t row col ht
    rw [range_foldl_step16 (fun k => A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) t]
    exact Nat.lt_of_le_of_lt (hAccSub (16 * (t + 1)) row col (by omega)) (hAcc row col)
  have hBoundA : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32 := by
    intro w kTile l hkT; have := w.isLt; have := l.isLt
    have hm1 : (ti * 128 + w.val * 16 + l.val % 16) + 1 ≤ 128 * bm := by omega
    have hmul : ((ti * 128 + w.val * 16 + l.val % 16) + 1) * (32 * (kLoop + 1)) ≤ (128 * bm) * (32 * (kLoop + 1)) :=
      Nat.mul_le_mul_right _ hm1
    have hstep : (ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1)) + 32 * (kLoop + 1) =
        ((ti * 128 + w.val * 16 + l.val % 16) + 1) * (32 * (kLoop + 1)) := by
      simp only [Nat.add_mul, Nat.one_mul]
    omega
  have hBoundB : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32 := by
    intro w kTile l hkT; have := w.isLt; have := l.isLt
    have hm1 : (tj * 128 + w.val * 16 + l.val % 16) + 1 ≤ 128 * bn := by omega
    have hmul : ((tj * 128 + w.val * 16 + l.val % 16) + 1) * (32 * (kLoop + 1)) ≤ (128 * bn) * (32 * (kLoop + 1)) :=
      Nat.mul_le_mul_right _ hm1
    have hstep : (tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1)) + 32 * (kLoop + 1) =
        ((tj * 128 + w.val * 16 + l.val % 16) + 1) * (32 * (kLoop + 1)) := by
      simp only [Nat.add_mul, Nat.one_mul]
    omega
  -- `ppProlog`:
  have hTPro := gtrace_straight (W := 32) (s := ppProlog) (by decide) st₀
  have hFpPro : EpochFpOk (fun _ _ => False) (fun _ a => 8192 ≤ a)
      (fun _ _ => False) (fun _ _ => True) (straightTrace 32 ppProlog) st₀ :=
    (EpochFpOk.of_flags false false false true hTPro (by decide) (by decide)).mono
      (fun _ _ h => Bool.noConfusion h) (fun _ _ h => Bool.noConfusion h)
      (fun _ _ h => Bool.noConfusion h) (fun _ _ _ => trivial)
  have ⟨_, hInv0⟩ := roofWgWP_linear_lockRun (by decide) (s := ppProlog) (by decide) (by decide)
    (prolog_wg_wp bm bn kLoop ti tj aPtr bPtr cPtr wgZ hKlt hN8 hTi128 hTj128
      hProdA hProdB hBoundA hBoundB A B hbmInit hA_mem hB_mem)
    (DrfAlongLockstep.of_readOnly hTPro (by decide) (by decide))
  obtain ⟨trL, hTL, hDrfFull, hOut, hFrame⟩ :=
    indPingPongLoop_trace_drf bm bn kLoop ti tj aPtr bPtr cPtr hti htj hDimC' hkLlt
      hNlt hTi128 hTj128 hBoundA hBoundB A B hA_val hB_val hAccPref hbmInit hA_mem hB_mem hW
      kLoop 0 (Nat.zero_add kLoop) (straightTrace 32 ppProlog) st₀ hFpPro hInv0
  have hTPing : GTrace
      (.pingPong "k_double_buf" 20 13 indPingPongHalfTrips ppProlog ppPhase0 ppPhase1 ppEpilog)
      st₀ (straightTrace 32 ppProlog ++ trL) :=
    GTrace.pingPong_iff_loop.2 ⟨_, _, hTPro, hTL, rfl⟩
  exact ⟨_, GTrace.ctaGrid hTPing, hDrfFull, hOut, hFrame⟩

/-- **Emitted-Binary In-Flight Soundness for 8-Wave `IndustrialWmmaGemmRdna3` (`vk.emitted`).** -/
theorem industrialWmmaGemmRdna3_emitted_inflight_refines_hbm
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (wgZ : BitVec 32)
    (hbm_pos : 0 < bm) (hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn)
    (hDimA : 2 * (128 * bm) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimB : 2 * (128 * bn) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimC : 4 * (128 * bm) * (128 * bn) < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 128) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 128 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 128), k < 32 * (kLoop + 1) → B k (tj * 128 + c.val) < 256)
    (hAcc : ∀ (row col : Fin 128),
      (List.range (32 * (kLoop + 1))).foldl
        (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 128 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 128 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 128 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 128 + c.val))))
    (hW : WmmaIntExact HwFp.wmmaDot) :
    let K := 32 * (kLoop + 1)
    let M := 128 * bm
    let N := 128 * bn
    let vk := OpLean.Examples.IndustrialWmmaGemmRdna3.verified
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 8 32 vk.compiled.abi
          hbmInit ka (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ) stF →
      (∀ row col : Fin 128,
        stF.hbm (cCellAddr64 cPtr N (ti * 128 + row.val) (tj * 128 + col.val)) =
          natToF32Bits ((List.range K).foldl
            (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ cTileAddrs128 N cPtr ti tj memAddr →
        stF.hbm memAddr = hbmInit memAddr) :=
  inflightFt_emitted_of_lockTraceCert_vk OpLean.Examples.IndustrialWmmaGemmRdna3.verified
    industrialWmmaGemmRdna3_gInflightCheck hbmInit
    (mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 (128 * bm)) (BitVec.ofNat 32 (128 * bn))
      (BitVec.ofNat 32 (32 * (kLoop + 1))) (BitVec.ofNat 32 kLoop))
    (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    (industrialWmmaGemmRdna3_lockTraceCert bm bn kLoop ti tj aPtr bPtr cPtr wgZ
      hbm_pos hbn_pos hti htj hDimA hDimB hDimC A B hA_val hB_val hAcc
      hbmInit hA_mem hB_mem hW)

end IndustrialWmmaGemm

end OpLean.High
