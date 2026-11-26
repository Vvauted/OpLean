/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Lang.CompileSemSound

/-!
# Verified Kernel 4: ABI-Complete Split-Buffer `all_reduce` (`RoofLean.Examples.AllReduceKernel`)

Full AMDHSA Wave64 kernel authored in `roof_kernel` featuring:
* Real AMDHSA kernarg ABI (`peerA`, `peerB`, `out`, `mode`, `scale`, `bias`) fetched from `s[0:1]`,
* Real 64-lane byte address arithmetic `(wg_x * 64 + tid) * 4`,
* Asymmetric conditional prefetch branches (`pred_split "peer_buffer_mode" s[10]`),
* Path-sensitive scoreboard proof (`roof_sync` + `roof_sync_split`),
* **Direct compiled machine-code to HBM refinement theorem (`allReduce_machine_refines_hbm`)** on
  `Cdna3CfgExec AllReduceKernel.compiled` for all workgroups, all 64-bit pointers, and all lanes!
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel AllReduceKernel (N) where
  lds := 4096
  vgpr := 16
  agpr := 0
  sgpr := 16
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 0
    wg_z := 0
    wi_mode := 0
    block_dim := (64, 1, 1)
    kargs [
      ptr_ro "peerA" at 0,
      ptr_ro "peerB" at 8,
      ptr_rw "out" at 16,
      arg_u32 "mode" at 24,
      arg_u32 "scale" at 28,
      arg_u32 "bias" at 32
    ]
  }
  body {
    cta_grid "allreduce_grid" ctas (N / 256) waves 4 {
      note "fetch_kernargs_and_lane_addr"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      s_load_x1 s[10], s[0:1], off 24
      s_load_x1 s[11], s[0:1], off 28
      s_load_x1 s[12], s[0:1], off 32
      wait_lgkm 0
      v_lshl_add v[1], s[2], 6, v[0]
      v_shl v[2], 2, v[1]
      pred_split "peer_buffer_mode" s[10]
        then {
          global_load v[4], addr v[2], saddr s[4:5], off 0 width b32 tx 2 elems 64
          global_load v[5], addr v[2], saddr s[6:7], off 0 width b32 tx 2 elems 64
          wait_vm 1
          v_mov v[6], v[4]
          wait_vm 0
          v_add_op v[6], v[6], v[5]
        }
        else {
          global_load v[7], addr v[2], saddr s[4:5], off 0 width b32 tx 2 elems 64
          wait_vm 0
          v_mul_lo v[6], v[7], s[11]
          v_add_op v[6], s[12], v[6]
        }
      global_store v[6], addr v[2], saddr s[8:9], off 0 width b32 tx 2 elems 64
      wait_vm 0
    }
  }

namespace AllReduceKernel

/-- Path-sensitive scoreboard safety proof across kernarg loads and asymmetric prefetch branches. -/
theorem sync_safe :
    GSyncTriple emptyAbs AllReduceKernel.body emptyAbs := by
  roof_sync
  · roof_sync_split (post := emptyAbs)
  · roof_sync

theorem layout_safe :
    GLayoutSafe AllReduceKernel.body := by
  roof_layout using [AllReduceKernel.kernel, AllReduceKernel.body]

theorem abi_valid :
    GAbiValid AllReduceKernel.kernel := by
  roof_layout using [AllReduceKernel.kernel]

theorem realizable_8waves :
    GRealizable AllReduceKernel.kernel 8 := by
  roof_layout using [AllReduceKernel.kernel, AllReduceKernel.body]

def costModel (env : String → ℕ) : HardwareCost :=
  let ctas4 := (env "N" / 256) * 4
  { hbmReadElems := 128 * ctas4
    hbmWriteElems := 64 * ctas4
    hbmTransactions := 6 * ctas4
    smemExtraReplays := 0
    flops := 256 * ctas4
    syncBarriers := 0
    span := 7 }

theorem cost_bound (env : String → ℕ) :
    GCostBound env AllReduceKernel.body (costModel env) := by
  unfold costModel
  roof_cost using [AllReduceKernel.body]
  all_goals norm_num
  all_goals exact le_of_eq (by ring)

/-- Host-side ABI kernarg buffer construction matching offsets `[0, 8, 16, 24, 28, 32]`. -/
def mkKernarg (peerAPtr peerBPtr outPtr mode scale bias : ℕ) : ℕ → ℕ :=
  let a := splitPtr64 peerAPtr
  let b := splitPtr64 peerBPtr
  let o := splitPtr64 outPtr
  fun kaOff =>
    if kaOff == 0 then a.1
    else if kaOff == 4 then a.2
    else if kaOff == 8 then b.1
    else if kaOff == 12 then b.2
    else if kaOff == 16 then o.1
    else if kaOff == 20 then o.2
    else if kaOff == 24 then mode
    else if kaOff == 28 then scale
    else if kaOff == 32 then bias
    else 0

private lemma byteOff_inj (outPtr wgX : ℕ) :
    ∀ l₁ l₂ : Fin 64,
      outPtr + 4 * (wgX * 64 + l₁.val) = outPtr + 4 * (wgX * 64 + l₂.val) → l₁ = l₂ := by
  intro l₁ l₂ h
  ext
  omega

private structure SplitPost (st : Cdna3WaveState 64)
    (outPtr wgX : ℕ) (expectedOut : Fin 64 → ℕ) (hbmInit : ℕ → ℕ) : Prop where
  hbm_eq : st.hbm = hbmInit
  s8 : st.sgprs 8 = (splitPtr64 outPtr).1
  s9 : st.sgprs 9 = (splitPtr64 outPtr).2
  v2 : ∀ l : Fin 64, st.vgprs l 2 = 4 * (wgX * 64 + l.val)
  v6 : ∀ l : Fin 64, st.vgprs l 6 = expectedOut l

/-- Direct machine-code to HBM refinement theorem on the compiled ELF64 program `AllReduceKernel.compiled`. -/
theorem allReduce_machine_refines_hbm
    (wgX peerAPtr peerBPtr outPtr mode scale bias : ℕ) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg peerAPtr peerBPtr outPtr mode scale bias
    let st₀ := abiInitWaveState 64 AllReduceKernel.kernel.abi hbmInit ka wgX 0 0
    ∃ stF,
      Cdna3CfgExec AllReduceKernel.compiled st₀ stF ∧
      (∀ l : Fin 64,
        stF.hbm (outPtr + 4 * (wgX * 64 + l.val)) =
          if mode ≠ 0 then
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) +
              hbmInit (peerBPtr + 4 * (wgX * 64 + l.val))
          else
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) * scale + bias) ∧
      (∀ a, (∀ l : Fin 64, a ≠ outPtr + 4 * (wgX * 64 + l.val)) → stF.hbm a = hbmInit a) := by
  intro ka st₀
  let valA : Fin 64 → ℕ := fun l => hbmInit (peerAPtr + 4 * (wgX * 64 + l.val))
  let valB : Fin 64 → ℕ := fun l => hbmInit (peerBPtr + 4 * (wgX * 64 + l.val))
  let valOut : Fin 64 → ℕ := fun l =>
    if mode ≠ 0 then valA l + valB l else valA l * scale + bias
  have hMain :
      ∃ st₂,
        (∀ hm : ProgBlocksMatch AllReduceKernel.compiled 0
            (compileStmtAux 0 (compileStmtLen AllReduceKernel.body) AllReduceKernel.body),
          Cdna3CfgSteps AllReduceKernel.compiled 0 st₀ (compileStmtLen AllReduceKernel.body) st₂) ∧
        st₂.hbm = writeLanes hbmInit (fun l : Fin 64 => outPtr + 4 * (wgX * 64 + l.val)) valOut := by
    -- Split prolog state explicitly so both branch arms reason over concrete registers
    let stWait :=
      execCdna3Instr (.sWaitcnt 65535 0)
      (execCdna3Instr (.sLoad 1 12 0 32)
      (execCdna3Instr (.sLoad 1 11 0 28)
      (execCdna3Instr (.sLoad 1 10 0 24)
      (execCdna3Instr (.sLoad 2 8 0 16)
      (execCdna3Instr (.sLoad 2 6 0 8)
      (execCdna3Instr (.sLoad 2 4 0 0) st₀))))))
    let st1 :=
      execCdna3Instr (.vAluOp .shl (GRegSpan.v 2) [.imm 2, .reg (GRegSpan.v 1)])
      (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 1) [.reg (GRegSpan.s 2), .imm 6, .reg (GRegSpan.v 0)])
        stWait)
    have hst1_hbm : st1.hbm = hbmInit := rfl
    have hwait_s2 : stWait.sgprs 2 = wgX := by
      simp only [stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, List.range_succ, List.range_zero, List.nil_append,
                 List.foldl_cons, List.foldl_nil]; simp
    have hst1_s4 : st1.sgprs 4 = (splitPtr64 peerAPtr).1 := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s5 : st1.sgprs 5 = (splitPtr64 peerAPtr).2 := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s6 : st1.sgprs 6 = (splitPtr64 peerBPtr).1 := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s7 : st1.sgprs 7 = (splitPtr64 peerBPtr).2 := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s8 : st1.sgprs 8 = (splitPtr64 outPtr).1 := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s9 : st1.sgprs 9 = (splitPtr64 outPtr).2 := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s10 : st1.sgprs 10 = mode := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s11 : st1.sgprs 11 = scale := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hst1_s12 : st1.sgprs 12 = bias := by
      simp only [st1, stWait, execCdna3Instr, loadKernargs, setIdx, addr64, st₀, abiInitWaveState,
                 AllReduceKernel.kernel, ka, mkKernarg, List.range_succ, List.range_zero,
                 List.nil_append, List.foldl_cons, List.foldl_nil]; simp
    have hwait_v0 : ∀ l : Fin 64, stWait.vgprs l 0 = l.val := fun _ => rfl
    have hst1_v2 : ∀ l : Fin 64, st1.vgprs l 2 = 4 * (wgX * 64 + l.val) := by
      intro l
      simp only [st1, execCdna3Instr, writeSpanDwords_vgpr1]
      simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
                 List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
                 setLaneReg_same, hwait_s2, hwait_v0 l, Nat.shiftLeft_eq]
      ring
    have hst1_a64A : addr64 (st1.sgprs 4) (st1.sgprs 5) = peerAPtr := by
      rw [hst1_s4, hst1_s5, addr64_splitPtr64]
    have hst1_a64B : addr64 (st1.sgprs 6) (st1.sgprs 7) = peerBPtr := by
      rw [hst1_s6, hst1_s7, addr64_splitPtr64]
    have hSplitBranch :
        ∀ (splitBase splitExit : ℕ) (stInit : Cdna3WaveState 64),
          stInit.hbm = hbmInit →
          addr64 (stInit.sgprs 4) (stInit.sgprs 5) = peerAPtr →
          addr64 (stInit.sgprs 6) (stInit.sgprs 7) = peerBPtr →
          stInit.sgprs 8 = (splitPtr64 outPtr).1 →
          stInit.sgprs 9 = (splitPtr64 outPtr).2 →
          stInit.sgprs 10 = mode →
          stInit.sgprs 11 = scale →
          stInit.sgprs 12 = bias →
          (∀ l : Fin 64, stInit.vgprs l 2 = 4 * (wgX * 64 + l.val)) →
        ∃ stM,
          (∀ hm : ProgBlocksMatch AllReduceKernel.compiled splitBase
              (compileStmtAux splitBase splitExit
                (.predSplit "peer_buffer_mode" 10
                  (.seq (.globalLoad (GRegSpan.v 4) 2 4 0 .b32 2 64)
                  (.seq (.globalLoad (GRegSpan.v 5) 2 6 0 .b32 2 64)
                  (.seq (.waitVm 1)
                  (.seq (.valu (GRegSpan.v 6) .mov [GRegSpan.v 4])
                  (.seq (.waitVm 0)
                        (.valuOp (GRegSpan.v 6) .add [.reg (GRegSpan.v 6), .reg (GRegSpan.v 5)]))))))
                  (.seq (.globalLoad (GRegSpan.v 7) 2 4 0 .b32 2 64)
                  (.seq (.waitVm 0)
                  (.seq (.valuOp (GRegSpan.v 6) .mulLo [.reg (GRegSpan.v 7), .reg (GRegSpan.s 11)])
                        (.valuOp (GRegSpan.v 6) .add [.reg (GRegSpan.s 12), .reg (GRegSpan.v 6)])))))),
            Cdna3CfgSteps AllReduceKernel.compiled splitBase stInit splitExit stM) ∧
          SplitPost stM outPtr wgX valOut hbmInit := by
      intro splitBase splitExit stInit hhbm ha64A ha64B hs8 hs9 hs10 hs11 hs12 hv2
      by_cases hmode : mode ≠ 0
      · let stT0 := { stInit with scc := true }
        let stT :=
          execCdna3Instr (.vAluOp .add (GRegSpan.v 6) [.reg (GRegSpan.v 6), .reg (GRegSpan.v 5)])
          (execCdna3Instr (.sWaitcnt 0 65535)
          (execCdna3Instr (.vAlu .mov (GRegSpan.v 6) [GRegSpan.v 4])
          (execCdna3Instr (.sWaitcnt 1 65535)
          (execCdna3Instr (.globalLoad .b32 (GRegSpan.v 5) 2 6 0)
          (execCdna3Instr (.globalLoad .b32 (GRegSpan.v 4) 2 4 0) stT0)))))
        refine ⟨stT, fun hm => ?_, ?_⟩
        · refine compileStmtAux_steps_predSplit_true hm (by rw [hs10]; exact hmode) fun hmT => ?_
          refine compileStmtAux_steps_seq_atomic hmT rfl rfl fun hmT => ?_
          refine compileStmtAux_steps_seq_atomic hmT rfl rfl fun hmT => ?_
          refine compileStmtAux_steps_seq_atomic hmT rfl rfl fun hmT => ?_
          refine compileStmtAux_steps_seq_atomic hmT rfl rfl fun hmT => ?_
          refine compileStmtAux_steps_seq_atomic hmT rfl rfl fun hmT => ?_
          exact compileStmtAux_steps_atomicInstr rfl rfl hmT _
        · refine ⟨hhbm, hs8, hs9, hv2, fun l => ?_⟩
          simp only [stT, stT0, execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
          simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
                     List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, setLaneReg_same,
                     setLaneReg_of_ne _ _ (by omega : (2 : ℕ) ≠ 4),
                     setLaneReg_of_ne _ _ (by omega : (4 : ℕ) ≠ 5),
                     setLaneReg_of_ne _ _ (by omega : (5 : ℕ) ≠ 6),
                     hhbm, ha64A, ha64B, hv2 l, Nat.add_zero, Nat.mul_zero]
          simp only [valOut, valA, valB]; simp [hmode]
      · have hmode0 : mode = 0 := not_not.mp hmode
        let stE0 := { stInit with scc := false }
        let stE :=
          execCdna3Instr (.vAluOp .add (GRegSpan.v 6) [.reg (GRegSpan.s 12), .reg (GRegSpan.v 6)])
          (execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 6) [.reg (GRegSpan.v 7), .reg (GRegSpan.s 11)])
          (execCdna3Instr (.sWaitcnt 0 65535)
          (execCdna3Instr (.globalLoad .b32 (GRegSpan.v 7) 2 4 0) stE0)))
        refine ⟨stE, fun hm => ?_, ?_⟩
        · refine compileStmtAux_steps_predSplit_false hm (by rw [hs10]; exact hmode0) fun hmE => ?_
          refine compileStmtAux_steps_seq_atomic hmE rfl rfl fun hmE => ?_
          refine compileStmtAux_steps_seq_atomic hmE rfl rfl fun hmE => ?_
          refine compileStmtAux_steps_seq_atomic hmE rfl rfl fun hmE => ?_
          exact compileStmtAux_steps_atomicInstr rfl rfl hmE _
        · refine ⟨hhbm, hs8, hs9, hv2, fun l => ?_⟩
          simp only [stE, stE0, execCdna3Instr, GWidth.dwords, writeSpanDwords_vgpr1]
          simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
                     List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
                     setLaneReg_same,
                     hhbm, ha64A, hs11, hs12, hv2 l, Nat.add_zero, Nat.mul_zero,
                     valOut, valA, hmode, ↓reduceIte]
          ring
    let splitBase := 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1
    let splitExit := splitBase + compileStmtLen
      (.predSplit "peer_buffer_mode" 10
        (.seq (.globalLoad (GRegSpan.v 4) 2 4 0 .b32 2 64)
        (.seq (.globalLoad (GRegSpan.v 5) 2 6 0 .b32 2 64)
        (.seq (.waitVm 1)
        (.seq (.valu (GRegSpan.v 6) .mov [GRegSpan.v 4])
        (.seq (.waitVm 0)
              (.valuOp (GRegSpan.v 6) .add [.reg (GRegSpan.v 6), .reg (GRegSpan.v 5)]))))))
        (.seq (.globalLoad (GRegSpan.v 7) 2 4 0 .b32 2 64)
        (.seq (.waitVm 0)
        (.seq (.valuOp (GRegSpan.v 6) .mulLo [.reg (GRegSpan.v 7), .reg (GRegSpan.s 11)])
              (.valuOp (GRegSpan.v 6) .add [.reg (GRegSpan.s 12), .reg (GRegSpan.v 6)])))))
    obtain ⟨stM, hSplitSteps, hSplitPost⟩ :=
      hSplitBranch splitBase splitExit st1
        hst1_hbm hst1_a64A hst1_a64B hst1_s8 hst1_s9 hst1_s10 hst1_s11 hst1_s12 hst1_v2
    let stEnd :=
      execCdna3Instr (.sWaitcnt 0 65535)
        (execCdna3Instr (.globalStore .b32 (GRegSpan.v 6) 2 8 0) stM)
    refine ⟨stEnd, fun hm => ?_, ?_⟩
    · refine compileStmtAux_steps_ctaGrid hm fun hm => ?_
      refine compileStmtAux_steps_seq_comment hm fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
      refine compileStmtAux_steps_seq hm
        (fun hmS => by simpa [splitBase, splitExit, compileStmtLen] using hSplitSteps hmS) fun hmE => ?_
      refine compileStmtAux_steps_seq_atomic hmE rfl rfl fun hmE => ?_
      exact compileStmtAux_steps_atomicInstr rfl rfl hmE _
    · have ha64Out : addr64 (stM.sgprs 8) (stM.sgprs 9) = outPtr := by
        rw [hSplitPost.s8, hSplitPost.s9, addr64_splitPtr64]
      simp only [stEnd, execCdna3Instr, writeLanesWidth_b32, readSpanDword, GRegSpan.v,
                 hSplitPost.hbm_eq, ha64Out, Nat.add_zero]
      have hv2fn : (fun l : Fin 64 => outPtr + stM.vgprs l 2) =
          (fun l : Fin 64 => outPtr + 4 * (wgX * 64 + l.val)) := funext fun l => by
        rw [hSplitPost.v2 l]
      have hv6fn : (fun l : Fin 64 => stM.vgprs l 6) = valOut := funext hSplitPost.v6
      rw [hv2fn, hv6fn]
  obtain ⟨stF, hsteps, hhbm⟩ := hMain
  refine ⟨stF, compileKernel_exec_of_body AllReduceKernel.kernel hsteps, ?_, ?_⟩
  · intro l
    rw [hhbm]
    exact writeLanes_eq_of_inj hbmInit (fun l : Fin 64 => outPtr + 4 * (wgX * 64 + l.val)) valOut
      (byteOff_inj outPtr wgX) l
  · intro a ha
    rw [hhbm]
    exact writeLanes_outside hbmInit (fun l : Fin 64 => outPtr + 4 * (wgX * 64 + l.val)) valOut
      (fun l h => ha l h.symm)

def verified : VerifiedKernel where
  kernel := AllReduceKernel.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ (wgX peerAPtr peerBPtr outPtr mode scale bias : ℕ) (hbmInit : ℕ → ℕ),
    let ka := mkKernarg peerAPtr peerBPtr outPtr mode scale bias
    let st₀ := abiInitWaveState 64 AllReduceKernel.kernel.abi hbmInit ka wgX 0 0
    ∃ stF,
      Cdna3CfgExec AllReduceKernel.compiled st₀ stF ∧
      (∀ l : Fin 64,
        stF.hbm (outPtr + 4 * (wgX * 64 + l.val)) =
          if mode ≠ 0 then
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) +
              hbmInit (peerBPtr + 4 * (wgX * 64 + l.val))
          else
            hbmInit (peerAPtr + 4 * (wgX * 64 + l.val)) * scale + bias) ∧
      (∀ a, (∀ l : Fin 64, a ≠ outPtr + 4 * (wgX * 64 + l.val)) → stF.hbm a = hbmInit a)
  specProof := allReduce_machine_refines_hbm

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end AllReduceKernel

end RoofLean.Examples
