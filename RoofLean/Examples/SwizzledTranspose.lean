/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Lang.MachineSem
public import RoofLean.Lang.CompileSemSound

/-!
# Verified Kernel 1: ABI-Complete 32×32 XOR-Swizzled Transpose (`RoofLean.Examples.SwizzledTranspose`)

Full AMDHSA Wave64 matrix transpose authored in `roof_kernel` featuring:
* Real AMDHSA kernarg ABI (`in_ptr`, `out_ptr`, `M`, `N`) fetched via `s_load_x2` from `s[0:1]`,
* Real 2D workgroup coordinates `(s[2], s[3])` and Wave64 lane decomposition (`v[0]`),
* Real global byte offsets (`global_load`/`global_store`) and 32×32 XOR-swizzled LDS addressing
  (`v_xor_op`, `v_lshl_add`, `v_shl`) over two 16-iteration `for_range` loops separated by `barrier`,
* **Direct compiled machine-code to HBM refinement theorem (`transpose_machine_refines_hbm` &
  `transpose_grid_machine_refines_hbm`)** on `Cdna3CfgExec SwizzledTranspose.compiled`, plus dynamic
  `LdsConflictFree32` and `HbmCoalesced32` proofs on the executed hardware addresses!
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel SwizzledTranspose (M N) where
  lds := 4096
  vgpr := 16
  agpr := 0
  sgpr := 24
  abi {
    kernarg_bytes := 24
    wg_x := 1
    wg_y := 1
    wg_z := 0
    wi_mode := 0
    block_dim := (64, 1, 1)
    kargs [
      ptr_ro "in_ptr" at 0,
      ptr_rw "out_ptr" at 8,
      arg_u32 "M" at 16,
      arg_u32 "N" at 20
    ]
  }
  body {
    cta_grid "transpose_32x32_tiles" ctas (M / 32) * (N / 32) waves 4 {
      note "fetch_abi_and_tile_coords"
      s_load_x2 s[4:5], s[0:1], off 0
      s_load_x2 s[6:7], s[0:1], off 8
      s_load_x2 s[8:9], s[0:1], off 16
      wait_lgkm 0
      s_lshl s[10], s[2], 5
      s_lshl s[11], s[3], 5
      s_movk s[14], 0
      s_movk s[15], 16
      v_and v[1], 31, v[0]
      v_shr v[6], 5, v[0]
      for_range "load_32x32" s[14] < s[15] trips 16 {
        v_lshl_add v[7], s[14], 1, v[6]
        v_add_op v[2], s[11], v[7]
        v_add_op v[3], s[10], v[1]
        v_mul_lo v[2], v[2], s[9]
        v_add_op v[2], v[3], v[2]
        v_shl v[2], 2, v[2]
        global_load v[4], addr v[2], saddr s[4:5], off 0 width b32 tx 2 elems 64
        v_xor_op v[3], v[7], v[1]
        v_lshl_add v[3], v[7], 5, v[3]
        v_shl v[3], 2, v[3]
        wait_vm 0
        lds_write addr v[3], v[4], off 0 width b32 swizzle xor(5,5) replays 0
        wait_lgkm 0
      }
      barrier
      s_movk s[14], 0
      for_range "store_32x32" s[14] < s[15] trips 16 {
        v_lshl_add v[7], s[14], 1, v[6]
        v_xor_op v[3], v[1], v[7]
        v_lshl_add v[3], v[1], 5, v[3]
        v_shl v[3], 2, v[3]
        lds_read v[5], addr v[3], off 0 width b32 swizzle xor(5,5) replays 0
        v_add_op v[2], s[10], v[7]
        v_add_op v[3], s[11], v[1]
        v_mul_lo v[2], v[2], s[8]
        v_add_op v[2], v[3], v[2]
        v_shl v[2], 2, v[2]
        wait_lgkm 0
        global_store v[5], addr v[2], saddr s[6:7], off 0 width b32 tx 2 elems 64
        wait_vm 0
      }
    }
  }

namespace SwizzledTranspose

/-- Sound AMDGPU CFG scoreboard safety across ABI loads, loops, barrier, and stores. -/
theorem sync_safe :
    GSyncTriple emptyAbs SwizzledTranspose.body emptyAbs := by
  roof_sync
  · roof_sync_loop emptyAbs
  · roof_sync
    roof_sync_loop emptyAbs

/-- Static layout & zero-bank-conflict discipline. -/
theorem layout_safe :
    GLayoutSafe SwizzledTranspose.body := by
  roof_layout using [SwizzledTranspose.kernel, SwizzledTranspose.body]

/-- AMDHSA kernarg & workgroup ABI validity. -/
theorem abi_valid :
    GAbiValid SwizzledTranspose.kernel := by
  roof_layout using [SwizzledTranspose.kernel]

/-- Zero scratch spill, register budget, 64KB LDS limit, and max occupancy (8 waves/SIMD). -/
theorem realizable_8waves :
    GRealizable SwizzledTranspose.kernel 8 := by
  roof_layout using [SwizzledTranspose.kernel, SwizzledTranspose.body]

/-- Exact hardware cost specification for `(M / 32) * (N / 32)` tiles of size 32×32 (4 waves/CTA). -/
def costModel (env : String → ℕ) : HardwareCost :=
  let nTiles := (env "M" / 32) * (env "N" / 32) * 4
  { hbmReadElems := 1024 * nTiles
    hbmWriteElems := 1024 * nTiles
    hbmTransactions := 64 * nTiles
    smemExtraReplays := 0
    flops := 18560 * nTiles
    syncBarriers := 1
    span := 355 }

theorem cost_bound (env : String → ℕ) :
    GCostBound env SwizzledTranspose.body (costModel env) := by
  unfold costModel
  roof_cost using [SwizzledTranspose.body]

/-- Host-side ABI kernarg buffer construction (`in_ptr`, `out_ptr`, `M`, `N`). -/
def mkKernarg (inPtr outPtr M N : ℕ) : ℕ → ℕ :=
  let i64 := splitPtr64 inPtr
  let o64 := splitPtr64 outPtr
  fun kaOff =>
    if kaOff == 0 then i64.1
    else if kaOff == 4 then i64.2
    else if kaOff == 8 then o64.1
    else if kaOff == 12 then o64.2
    else if kaOff == 16 then M
    else if kaOff == 20 then N
    else 0

private lemma fin64_and31 (l : Fin 64) : l.val &&& 31 = l.val % 32 := by
  revert l; decide

private lemma fin64_shr5 (l : Fin 64) : l.val >>> 5 = l.val / 32 := by
  revert l; decide

private structure LoadInv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 inPtr).1
  s5 : st.sgprs 5 = (splitPtr64 inPtr).2
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s9 : st.sgprs 9 = 32 * bn
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  lds_rows : ∀ (r : ℕ) (c : Fin 32), r < 2 * k →
    ∀ hr : r < 32,
      st.lds (4 * swizzledSmemAddr ⟨r, hr⟩ c) =
        hbmInit (inPtr + 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))

private structure StoreInv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit ldsTile : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  lds_eq : st.lds = ldsTile
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  hbm_cols : ∀ (r : Fin 32) (c : ℕ), c < 2 * k →
    st.hbm (outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) =
      hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c)))
  hbm_frame : ∀ a,
    (∀ (r : Fin 32) (c : ℕ), c < 2 * k →
      a ≠ outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) →
    st.hbm a = hbmInit a

private def loadBodyStmt : GStmt :=
  .seq (.valuOp (GRegSpan.v 7) .lshlAdd [.reg (GRegSpan.s 14), .imm 1, .reg (GRegSpan.v 6)])
  (.seq (.valuOp (GRegSpan.v 2) .add [.reg (GRegSpan.s 11), .reg (GRegSpan.v 7)])
  (.seq (.valuOp (GRegSpan.v 3) .add [.reg (GRegSpan.s 10), .reg (GRegSpan.v 1)])
  (.seq (.valuOp (GRegSpan.v 2) .mulLo [.reg (GRegSpan.v 2), .reg (GRegSpan.s 9)])
  (.seq (.valuOp (GRegSpan.v 2) .add [.reg (GRegSpan.v 3), .reg (GRegSpan.v 2)])
  (.seq (.valuOp (GRegSpan.v 2) .shl [.imm 2, .reg (GRegSpan.v 2)])
  (.seq (.globalLoad (GRegSpan.v 4) 2 4 0 .b32 2 64)
  (.seq (.valuOp (GRegSpan.v 3) .xor [.reg (GRegSpan.v 7), .reg (GRegSpan.v 1)])
  (.seq (.valuOp (GRegSpan.v 3) .lshlAdd [.reg (GRegSpan.v 7), .imm 5, .reg (GRegSpan.v 3)])
  (.seq (.valuOp (GRegSpan.v 3) .shl [.imm 2, .reg (GRegSpan.v 3)])
  (.seq (.waitVm 0)
  (.seq (.ldsWrite 3 (GRegSpan.v 4) 0 .b32 (.xorSwizzle 5 5) 0) (.waitLgkm 0))))))))))))

private def storeBodyStmt : GStmt :=
  .seq (.valuOp (GRegSpan.v 7) .lshlAdd [.reg (GRegSpan.s 14), .imm 1, .reg (GRegSpan.v 6)])
  (.seq (.valuOp (GRegSpan.v 3) .xor [.reg (GRegSpan.v 1), .reg (GRegSpan.v 7)])
  (.seq (.valuOp (GRegSpan.v 3) .lshlAdd [.reg (GRegSpan.v 1), .imm 5, .reg (GRegSpan.v 3)])
  (.seq (.valuOp (GRegSpan.v 3) .shl [.imm 2, .reg (GRegSpan.v 3)])
  (.seq (.ldsRead (GRegSpan.v 5) 3 0 .b32 (.xorSwizzle 5 5) 0)
  (.seq (.valuOp (GRegSpan.v 2) .add [.reg (GRegSpan.s 10), .reg (GRegSpan.v 7)])
  (.seq (.valuOp (GRegSpan.v 3) .add [.reg (GRegSpan.s 11), .reg (GRegSpan.v 1)])
  (.seq (.valuOp (GRegSpan.v 2) .mulLo [.reg (GRegSpan.v 2), .reg (GRegSpan.s 8)])
  (.seq (.valuOp (GRegSpan.v 2) .add [.reg (GRegSpan.v 3), .reg (GRegSpan.v 2)])
  (.seq (.valuOp (GRegSpan.v 2) .shl [.imm 2, .reg (GRegSpan.v 2)])
  (.seq (.waitLgkm 0)
  (.seq (.globalStore (GRegSpan.v 5) 2 6 0 .b32 2 64) (.waitVm 0))))))))))))

private def execLoadStage1 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.globalLoad .b32 (GRegSpan.v 4) 2 4 0)
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 2) [.imm 2, .reg (GRegSpan.v 2)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.v 3), .reg (GRegSpan.v 2)])
  (execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 2) [.reg (GRegSpan.v 2), .reg (GRegSpan.s 9)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 3) [.reg (GRegSpan.s 10), .reg (GRegSpan.v 1)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.s 11), .reg (GRegSpan.v 7)])
  (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 7) [.reg (GRegSpan.s 14), .imm 1, .reg (GRegSpan.v 6)])
    st))))))

private def execLoadStage2 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 0 65535)
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 3) [.imm 2, .reg (GRegSpan.v 3)])
  (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 3) [.reg (GRegSpan.v 7), .imm 5, .reg (GRegSpan.v 3)])
  (execCdna3Instr (.vAluOp .xor (GRegSpan.v 3) [.reg (GRegSpan.v 7), .reg (GRegSpan.v 1)])
    st)))

private def execLoadStage3 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.dsWrite .b32 3 (GRegSpan.v 4) 0) st)

private structure LoadStage1Inv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 inPtr).1
  s5 : st.sgprs 5 = (splitPtr64 inPtr).2
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s9 : st.sgprs 9 = 32 * bn
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  v7 : ∀ l : Fin 64, st.vgprs l 7 = 2 * k + l.val / 32
  v4 : ∀ l : Fin 64, st.vgprs l 4 =
    hbmInit (inPtr + 4 * ((ti * 32 + (2 * k + l.val / 32)) * (32 * bn) + (tj * 32 + l.val % 32)))
  lds_rows : ∀ (r : ℕ) (c : Fin 32), r < 2 * k →
    ∀ hr : r < 32,
      st.lds (4 * swizzledSmemAddr ⟨r, hr⟩ c) =
        hbmInit (inPtr + 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))

private structure LoadStage2Inv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 inPtr).1
  s5 : st.sgprs 5 = (splitPtr64 inPtr).2
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s9 : st.sgprs 9 = 32 * bn
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  v3 : ∀ (l : Fin 64) (hl : 2 * k + l.val / 32 < 32), st.vgprs l 3 =
    4 * swizzledSmemAddr ⟨2 * k + l.val / 32, hl⟩ ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩
  v4 : ∀ l : Fin 64, st.vgprs l 4 =
    hbmInit (inPtr + 4 * ((ti * 32 + (2 * k + l.val / 32)) * (32 * bn) + (tj * 32 + l.val % 32)))
  lds_rows : ∀ (r : ℕ) (c : Fin 32), r < 2 * k →
    ∀ hr : r < 32,
      st.lds (4 * swizzledSmemAddr ⟨r, hr⟩ c) =
        hbmInit (inPtr + 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))

private theorem loadBody_cfg (base exitId : ℕ) (st : Cdna3WaveState 64)
    (hm : ProgBlocksMatch SwizzledTranspose.compiled base (compileStmtAux base exitId loadBodyStmt)) :
    Cdna3CfgSteps SwizzledTranspose.compiled base st exitId
      (execLoadStage3 (execLoadStage2 (execLoadStage1 st))) := by
  unfold loadBodyStmt at hm
  unfold execLoadStage3 execLoadStage2 execLoadStage1
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

private theorem loadStage1_spec (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64)
    (hInv : LoadInv bm bn inPtr outPtr ti tj hbmInit k st) :
    LoadStage1Inv bm bn inPtr outPtr ti tj hbmInit k (execLoadStage1 st) := by
  let s1 := execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 7) [.reg (GRegSpan.s 14), .imm 1, .reg (GRegSpan.v 6)]) st
  let s2 := execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.s 11), .reg (GRegSpan.v 7)]) s1
  let s3 := execCdna3Instr (.vAluOp .add (GRegSpan.v 3) [.reg (GRegSpan.s 10), .reg (GRegSpan.v 1)]) s2
  let s4 := execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 2) [.reg (GRegSpan.v 2), .reg (GRegSpan.s 9)]) s3
  let s5 := execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.v 3), .reg (GRegSpan.v 2)]) s4
  let s6 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 2) [.imm 2, .reg (GRegSpan.v 2)]) s5
  let s7 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v 4) 2 4 0) s6
  have hs1_s : s1.sgprs = st.sgprs := exec_vAluOp_v1_sgprs ..
  have hs2_s : s2.sgprs = s1.sgprs := exec_vAluOp_v1_sgprs ..
  have hs3_s : s3.sgprs = s2.sgprs := exec_vAluOp_v1_sgprs ..
  have hs4_s : s4.sgprs = s3.sgprs := exec_vAluOp_v1_sgprs ..
  have hs5_s : s5.sgprs = s4.sgprs := exec_vAluOp_v1_sgprs ..
  have hs6_s : s6.sgprs = s5.sgprs := exec_vAluOp_v1_sgprs ..
  have hs7_s : s7.sgprs = st.sgprs := by
    dsimp only [s7]; rw [exec_globalLoad_b32_v1_sgprs, hs6_s, hs5_s, hs4_s, hs3_s, hs2_s, hs1_s]
  have hs7_hbm : s7.hbm = st.hbm := by
    dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_globalLoad_b32_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm]
  have hs6_hbm : s6.hbm = st.hbm := by
    dsimp only [s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm]
  have hs7_lds : s7.lds = st.lds := by
    dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_globalLoad_b32_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds,
        exec_vAluOp_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds]
  have hs1_v7 : ∀ l : Fin 64, s1.vgprs l 7 = 2 * k + l.val / 32 := by
    intro l; dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
               hInv.s14, hInv.v6 l, Nat.shiftLeft_eq]
    ring
  have hs1_v1 : ∀ l : Fin 64, s1.vgprs l 1 = l.val % 32 := fun l => by
    dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hInv.v1 l
  have hs1_v6 : ∀ l : Fin 64, s1.vgprs l 6 = l.val / 32 := fun l => by
    dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hInv.v6 l
  have hs2_v2 : ∀ l : Fin 64, s2.vgprs l 2 = ti * 32 + (2 * k + l.val / 32) := by
    intro l; dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
               hs1_s, hInv.s11, hs1_v7 l]
  have hs2_v1 : ∀ l : Fin 64, s2.vgprs l 1 = l.val % 32 := fun l => by
    dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hs1_v1 l
  have hs2_v7 : ∀ l : Fin 64, s2.vgprs l 7 = 2 * k + l.val / 32 := fun l => by
    dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hs1_v7 l
  have hs2_v6 : ∀ l : Fin 64, s2.vgprs l 6 = l.val / 32 := fun l => by
    dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hs1_v6 l
  have hs3_v3 : ∀ l : Fin 64, s3.vgprs l 3 = tj * 32 + l.val % 32 := by
    intro l; dsimp only [s3]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
               hs2_s, hs1_s, hInv.s10, hs2_v1 l]
  have hs3_v2 : ∀ l : Fin 64, s3.vgprs l 2 = ti * 32 + (2 * k + l.val / 32) := fun l => by
    dsimp only [s3]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hs2_v2 l
  have hs4_v2 : ∀ l : Fin 64, s4.vgprs l 2 = (ti * 32 + (2 * k + l.val / 32)) * (32 * bn) := by
    intro l; dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
               hs3_s, hs2_s, hs1_s, hInv.s9, hs3_v2 l]
  have hs4_v3 : ∀ l : Fin 64, s4.vgprs l 3 = tj * 32 + l.val % 32 := fun l => by
    dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hs3_v3 l
  have hs5_v2 : ∀ l : Fin 64, s5.vgprs l 2 =
      (tj * 32 + l.val % 32) + (ti * 32 + (2 * k + l.val / 32)) * (32 * bn) := by
    intro l; dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs4_v3 l, hs4_v2 l]
  have hs6_v2 : ∀ l : Fin 64, s6.vgprs l 2 =
      4 * ((ti * 32 + (2 * k + l.val / 32)) * (32 * bn) + (tj * 32 + l.val % 32)) := by
    intro l; dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs5_v2 l, Nat.shiftLeft_eq]
    ring
  change LoadStage1Inv bm bn inPtr outPtr ti tj hbmInit k s7
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hs7_hbm, hInv.hbm_eq]
  · rw [hs7_s]; exact hInv.s4
  · rw [hs7_s]; exact hInv.s5
  · rw [hs7_s]; exact hInv.s6
  · rw [hs7_s]; exact hInv.s7
  · rw [hs7_s]; exact hInv.s8
  · rw [hs7_s]; exact hInv.s9
  · rw [hs7_s]; exact hInv.s10
  · rw [hs7_s]; exact hInv.s11
  · rw [hs7_s]; exact hInv.s14
  · rw [hs7_s]; exact hInv.s15
  · intro l; dsimp only [s7, s6, s5, s4, s3]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs2_v1 l
  · intro l; dsimp only [s7, s6, s5, s4, s3]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs2_v6 l
  · intro l; dsimp only [s7, s6, s5, s4, s3]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs2_v7 l
  · intro l; dsimp only [s7]; rw [exec_globalLoad_b32_v1_vgpr_eq, hs6_hbm, hInv.hbm_eq, hs6_s,
        hs5_s, hs4_s, hs3_s, hs2_s, hs1_s, hInv.s4, hInv.s5, addr64_splitPtr64, Nat.add_zero, hs6_v2 l]
  · intro r c hr hr32; rw [hs7_lds]; exact hInv.lds_rows r c hr hr32

private theorem loadStage2_spec (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64)
    (hInv : LoadStage1Inv bm bn inPtr outPtr ti tj hbmInit k st) :
    LoadStage2Inv bm bn inPtr outPtr ti tj hbmInit k (execLoadStage2 st) := by
  let t1 := execCdna3Instr (.vAluOp .xor (GRegSpan.v 3) [.reg (GRegSpan.v 7), .reg (GRegSpan.v 1)]) st
  let t2 := execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 3) [.reg (GRegSpan.v 7), .imm 5, .reg (GRegSpan.v 3)]) t1
  let t3 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 3) [.imm 2, .reg (GRegSpan.v 3)]) t2
  let t4 := execCdna3Instr (.sWaitcnt 0 65535) t3
  have ht4_s : t4.sgprs = st.sgprs := by
    dsimp only [t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
  have ht4_hbm : t4.hbm = st.hbm := by
    dsimp only [t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm]
  have ht4_lds : t4.lds = st.lds := by
    dsimp only [t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds]
  have ht1_v3 : ∀ l : Fin 64, t1.vgprs l 3 = (2 * k + l.val / 32) ^^^ (l.val % 32) := by
    intro l; dsimp only [t1]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hInv.v7 l, hInv.v1 l]
    rfl
  have ht1_v7 : ∀ l : Fin 64, t1.vgprs l 7 = 2 * k + l.val / 32 := fun l => by
    dsimp only [t1]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v7 l
  have ht2_v3 : ∀ l : Fin 64, t2.vgprs l 3 =
      (2 * k + l.val / 32) * 32 + ((2 * k + l.val / 32) ^^^ (l.val % 32)) := by
    intro l; dsimp only [t2]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, ht1_v7 l, ht1_v3 l, Nat.shiftLeft_eq]
  have ht3_v3 : ∀ l : Fin 64, t3.vgprs l 3 =
      4 * ((2 * k + l.val / 32) * 32 + ((l.val % 32) ^^^ (2 * k + l.val / 32))) := by
    intro l; dsimp only [t3]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, ht2_v3 l, Nat.shiftLeft_eq]
    rw [Nat.xor_comm (2 * k + l.val / 32) (l.val % 32)]
    ring
  change LoadStage2Inv bm bn inPtr outPtr ti tj hbmInit k t4
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [ht4_hbm, hInv.hbm_eq]
  · rw [ht4_s]; exact hInv.s4
  · rw [ht4_s]; exact hInv.s5
  · rw [ht4_s]; exact hInv.s6
  · rw [ht4_s]; exact hInv.s7
  · rw [ht4_s]; exact hInv.s8
  · rw [ht4_s]; exact hInv.s9
  · rw [ht4_s]; exact hInv.s10
  · rw [ht4_s]; exact hInv.s11
  · rw [ht4_s]; exact hInv.s14
  · rw [ht4_s]; exact hInv.s15
  · intro l; dsimp only [t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega),
        exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega), exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]
    exact hInv.v1 l
  · intro l; dsimp only [t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega),
        exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega), exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]
    exact hInv.v6 l
  · intro l _; dsimp only [t4]; rw [exec_sWaitcnt_eq, ht3_v3 l]; rfl
  · intro l; dsimp only [t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega),
        exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega), exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]
    exact hInv.v4 l
  · intro r c hr hr32; rw [ht4_lds]; exact hInv.lds_rows r c hr hr32

private theorem loadStage3_spec (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (k : ℕ) (hk : k < 16) (st : Cdna3WaveState 64)
    (hInv : LoadStage2Inv bm bn inPtr outPtr ti tj hbmInit k st) :
    LoadInv bm bn inPtr outPtr ti tj hbmInit (k + 1)
      (execCdna3Instr (.sAddImm1U32 14 14) (execLoadStage3 st)) := by
  have hstepR : ∀ l : Fin 64, 2 * k + l.val / 32 < 32 := fun l => by
    have hl := l.isLt; omega
  have hLdsInj : ∀ l₁ l₂ : Fin 64,
      4 * swizzledSmemAddr ⟨2 * k + l₁.val / 32, hstepR l₁⟩ ⟨l₁.val % 32, Nat.mod_lt l₁.val (by omega)⟩ =
      4 * swizzledSmemAddr ⟨2 * k + l₂.val / 32, hstepR l₂⟩ ⟨l₂.val % 32, Nat.mod_lt l₂.val (by omega)⟩ →
      l₁ = l₂ := by
    intro l₁ l₂ heq
    have heq0 : swizzledSmemAddr ⟨2 * k + l₁.val / 32, hstepR l₁⟩ ⟨l₁.val % 32, Nat.mod_lt l₁.val (by omega)⟩ =
        swizzledSmemAddr ⟨2 * k + l₂.val / 32, hstepR l₂⟩ ⟨l₂.val % 32, Nat.mod_lt l₂.val (by omega)⟩ := by omega
    by_contra hne
    have hdiv_or_mod :
        ((⟨2 * k + l₁.val / 32, hstepR l₁⟩, ⟨l₁.val % 32, Nat.mod_lt l₁.val (by omega)⟩) : Fin 32 × Fin 32) ≠
        (⟨2 * k + l₂.val / 32, hstepR l₂⟩, ⟨l₂.val % 32, Nat.mod_lt l₂.val (by omega)⟩) := by
      intro hp
      have h1 := congrArg (fun p => p.1.val) hp
      have h2 := congrArg (fun p => p.2.val) hp
      dsimp only at h1 h2
      exact hne (Fin.ext (by omega))
    exact swizzled_injective_2d hdiv_or_mod heq0
  have hl_rw :
      (execCdna3Instr (.sAddImm1U32 14 14) (execLoadStage3 st)).lds =
      writeLanes st.lds
        (fun l : Fin 64 =>
          4 * swizzledSmemAddr ⟨2 * k + l.val / 32, hstepR l⟩ ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩)
        (fun l : Fin 64 =>
          hbmInit (inPtr + 4 * ((ti * 32 + (2 * k + l.val / 32)) * (32 * bn) + (tj * 32 + l.val % 32)))) := by
    rw [exec_sAddImm1U32_lds, execLoadStage3, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_lds]
    have hf1 : (fun l : Fin 64 => st.vgprs l 3 + 0) =
        (fun l : Fin 64 =>
          4 * swizzledSmemAddr ⟨2 * k + l.val / 32, hstepR l⟩ ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩) :=
      funext fun l => by rw [Nat.add_zero]; exact hInv.v3 l (hstepR l)
    have hf2 : (fun l : Fin 64 => st.vgprs l 4) =
        (fun l : Fin 64 =>
          hbmInit (inPtr + 4 * ((ti * 32 + (2 * k + l.val / 32)) * (32 * bn) + (tj * 32 + l.val % 32)))) :=
      funext hInv.v4
    rw [hf1, hf2]
  have hs_same : ∀ r, r ≠ 14 →
      (execCdna3Instr (.sAddImm1U32 14 14) (execLoadStage3 st)).sgprs r = st.sgprs r := fun r hne => by
    rw [exec_sAddImm1U32_sgpr_ne _ _ _ _ hne, execLoadStage3, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_sgprs]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [exec_sAddImm1U32_hbm, execLoadStage3, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_hbm, hInv.hbm_eq]
  · rw [hs_same 4 (by omega)]; exact hInv.s4
  · rw [hs_same 5 (by omega)]; exact hInv.s5
  · rw [hs_same 6 (by omega)]; exact hInv.s6
  · rw [hs_same 7 (by omega)]; exact hInv.s7
  · rw [hs_same 8 (by omega)]; exact hInv.s8
  · rw [hs_same 9 (by omega)]; exact hInv.s9
  · rw [hs_same 10 (by omega)]; exact hInv.s10
  · rw [hs_same 11 (by omega)]; exact hInv.s11
  · rw [exec_sAddImm1U32_sgpr_eq, execLoadStage3, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_sgprs, hInv.s14]
  · rw [hs_same 15 (by omega)]; exact hInv.s15
  · intro l; rw [exec_sAddImm1U32_vgprs, execLoadStage3, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_vgprs]; exact hInv.v1 l
  · intro l; rw [exec_sAddImm1U32_vgprs, execLoadStage3, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_vgprs]; exact hInv.v6 l
  · intro r c hr hr32
    rw [hl_rw]
    by_cases hcur : r < 2 * k
    · rw [writeLanes_outside]
      · exact hInv.lds_rows r c hcur hr32
      · intro l heq
        have heq0 : swizzledSmemAddr ⟨2 * k + l.val / 32, hstepR l⟩ ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩ =
            swizzledSmemAddr ⟨r, hr32⟩ c := by omega
        have hpair :
            ((⟨2 * k + l.val / 32, hstepR l⟩, ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩) : Fin 32 × Fin 32) ≠
            (⟨r, hr32⟩, c) := by
          intro hp
          have h1 := congrArg (fun p => p.1.val) hp
          dsimp only at h1
          omega
        exact swizzled_injective_2d hpair heq0
    · have hrEq : r = 2 * k ∨ r = 2 * k + 1 := by omega
      let half : ℕ := if r = 2 * k then 0 else 1
      let l₀ : Fin 64 := ⟨half * 32 + c.val, by have := c.isLt; dsimp only [half]; split_ifs <;> omega⟩
      have hl0_div : l₀.val / 32 = half := by
        dsimp only [l₀, half]; have := c.isLt; split_ifs <;> omega
      have hl0_mod : l₀.val % 32 = c.val := by
        dsimp only [l₀, half]; have := c.isLt; split_ifs <;> omega
      have hr_eq_l0 : 2 * k + l₀.val / 32 = r := by
        rw [hl0_div]; dsimp only [half]
        rcases hrEq with rfl | rfl <;> simp
      have haddr_eq : 4 * swizzledSmemAddr ⟨r, hr32⟩ c =
          4 * swizzledSmemAddr ⟨2 * k + l₀.val / 32, hstepR l₀⟩ ⟨l₀.val % 32, Nat.mod_lt l₀.val (by omega)⟩ := by
        congr 1
        have hfin1 : (⟨r, hr32⟩ : Fin 32) = ⟨2 * k + l₀.val / 32, hstepR l₀⟩ := Fin.ext hr_eq_l0.symm
        have hfin2 : c = ⟨l₀.val % 32, Nat.mod_lt l₀.val (by omega)⟩ := Fin.ext hl0_mod.symm
        rw [hfin1, hfin2]
      rw [haddr_eq, writeLanes_eq_of_inj _ _ _ hLdsInj l₀, hr_eq_l0, hl0_mod]

private theorem loadBody_step (bm bn inPtr outPtr ti tj : ℕ) (hbmInit : ℕ → ℕ)
    (base exitId k : ℕ) (hk : k < 16) (st : Cdna3WaveState 64)
    (hInv : LoadInv bm bn inPtr outPtr ti tj hbmInit k st) :
    ∃ st',
      (ProgBlocksMatch SwizzledTranspose.compiled base (compileStmtAux base exitId loadBodyStmt) →
        Cdna3CfgSteps SwizzledTranspose.compiled base st exitId st') ∧
      LoadInv bm bn inPtr outPtr ti tj hbmInit (k + 1)
        (execCdna3Instr (.sAddImm1U32 14 14) st') :=
  ⟨execLoadStage3 (execLoadStage2 (execLoadStage1 st)),
   loadBody_cfg base exitId st,
   loadStage3_spec bm bn inPtr outPtr ti tj hbmInit k hk _
     (loadStage2_spec bm bn inPtr outPtr ti tj hbmInit k _
       (loadStage1_spec bm bn inPtr outPtr ti tj hbmInit k st hInv))⟩

def tileOutAddrs (bm outPtr ti tj : ℕ) (a : ℕ) : Prop :=
  ∃ (r c : Fin 32), a = outPtr + 4 * ((tj * 32 + c.val) * (32 * bm) + (ti * 32 + r.val))

private lemma outCellAddr_inj (bm outPtr ti tj c₁ c₂ r₁ r₂ : ℕ)
    (hbm_pos : 0 < bm) (hr₁ : r₁ < 32) (hr₂ : r₂ < 32)
    (heq : outPtr + 4 * ((tj * 32 + c₁) * (32 * bm) + (ti * 32 + r₁)) =
           outPtr + 4 * ((tj * 32 + c₂) * (32 * bm) + (ti * 32 + r₂))) :
    c₁ = c₂ ∧ r₁ = r₂ := by
  have h0 : (tj * 32 + c₁) * (32 * bm) + (ti * 32 + r₁) =
            (tj * 32 + c₂) * (32 * bm) + (ti * 32 + r₂) := by omega
  have h1 : (tj * 32 + c₁) * (32 * bm) + r₁ =
            (tj * 32 + c₂) * (32 * bm) + r₂ := by omega
  have h32 : 32 ≤ 32 * bm := Nat.le_mul_of_pos_right 32 hbm_pos
  have hc : c₁ = c₂ := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hm : (tj * 32 + c₁ + 1) * (32 * bm) ≤ (tj * 32 + c₂) * (32 * bm) :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
    · have hm : (tj * 32 + c₂ + 1) * (32 * bm) ≤ (tj * 32 + c₁) * (32 * bm) :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
  subst hc
  exact ⟨rfl, by omega⟩

private lemma globalOutAddr_inj (bm outPtr x₁ x₂ y₁ y₂ : ℕ)
    (hy₁ : y₁ < 32 * bm) (hy₂ : y₂ < 32 * bm)
    (heq : outPtr + 4 * (x₁ * (32 * bm) + y₁) = outPtr + 4 * (x₂ * (32 * bm) + y₂)) :
    x₁ = x₂ ∧ y₁ = y₂ := by
  have h1 : x₁ * (32 * bm) + y₁ = x₂ * (32 * bm) + y₂ := by omega
  have hx : x₁ = x₂ := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hm : (x₁ + 1) * (32 * bm) ≤ x₂ * (32 * bm) := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
    · have hm : (x₂ + 1) * (32 * bm) ≤ x₁ * (32 * bm) := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
  subst hx
  exact ⟨rfl, by omega⟩

private lemma tileOutAddrs_disjoint (bm outPtr : ℕ) :
    ∀ t₁ t₂ : ℕ × ℕ, t₁.1 < bm → t₂.1 < bm → t₁ ≠ t₂ →
      ∀ a, tileOutAddrs bm outPtr t₁.1 t₁.2 a → ¬ tileOutAddrs bm outPtr t₂.1 t₂.2 a := by
  rintro ⟨ti₁, tj₁⟩ ⟨ti₂, tj₂⟩ hti₁ hti₂ hne a ⟨r₁, c₁, ha₁⟩ ⟨r₂, c₂, ha₂⟩
  rw [ha₁] at ha₂
  have hy₁ : ti₁ * 32 + r₁.val < 32 * bm := by
    have hr := r₁.isLt
    have hm : (ti₁ + 1) * 32 ≤ bm * 32 := Nat.mul_le_mul_right 32 hti₁
    omega
  have hy₂ : ti₂ * 32 + r₂.val < 32 * bm := by
    have hr := r₂.isLt
    have hm : (ti₂ + 1) * 32 ≤ bm * 32 := Nat.mul_le_mul_right 32 hti₂
    omega
  obtain ⟨hx, hy⟩ := globalOutAddr_inj bm outPtr (tj₁ * 32 + c₁.val) (tj₂ * 32 + c₂.val)
    (ti₁ * 32 + r₁.val) (ti₂ * 32 + r₂.val) hy₁ hy₂ ha₂
  have hc1 := c₁.isLt; have hc2 := c₂.isLt
  have hr1 := r₁.isLt; have hr2 := r₂.isLt
  apply hne
  ext <;> simp <;> omega

private def execStoreStage1 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.dsRead .b32 (GRegSpan.v 5) 3 0)
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 3) [.imm 2, .reg (GRegSpan.v 3)])
  (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 3) [.reg (GRegSpan.v 1), .imm 5, .reg (GRegSpan.v 3)])
  (execCdna3Instr (.vAluOp .xor (GRegSpan.v 3) [.reg (GRegSpan.v 1), .reg (GRegSpan.v 7)])
  (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 7) [.reg (GRegSpan.s 14), .imm 1, .reg (GRegSpan.v 6)])
    st))))

private def execStoreStage2 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 2) [.imm 2, .reg (GRegSpan.v 2)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.v 3), .reg (GRegSpan.v 2)])
  (execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 2) [.reg (GRegSpan.v 2), .reg (GRegSpan.s 8)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 3) [.reg (GRegSpan.s 11), .reg (GRegSpan.v 1)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.s 10), .reg (GRegSpan.v 7)])
    st)))))

private def execStoreStage3 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 0 65535)
  (execCdna3Instr (.globalStore .b32 (GRegSpan.v 5) 2 6 0) st)

private structure StoreStage1Inv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit ldsTile : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  lds_eq : st.lds = ldsTile
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  v7 : ∀ l : Fin 64, st.vgprs l 7 = 2 * k + l.val / 32
  v5 : ∀ l : Fin 64, st.vgprs l 5 =
    hbmInit (inPtr + 4 * ((ti * 32 + l.val % 32) * (32 * bn) + (tj * 32 + (2 * k + l.val / 32))))
  hbm_cols : ∀ (r : Fin 32) (c : ℕ), c < 2 * k →
    st.hbm (outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) =
      hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c)))
  hbm_frame : ∀ a,
    (∀ (r : Fin 32) (c : ℕ), c < 2 * k →
      a ≠ outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) →
    st.hbm a = hbmInit a

private structure StoreStage2Inv (bm bn inPtr outPtr ti tj : ℕ) (hbmInit ldsTile : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64) : Prop where
  lds_eq : st.lds = ldsTile
  s6 : st.sgprs 6 = (splitPtr64 outPtr).1
  s7 : st.sgprs 7 = (splitPtr64 outPtr).2
  s8 : st.sgprs 8 = 32 * bm
  s10 : st.sgprs 10 = tj * 32
  s11 : st.sgprs 11 = ti * 32
  s14 : st.sgprs 14 = k
  s15 : st.sgprs 15 = 16
  v1 : ∀ l : Fin 64, st.vgprs l 1 = l.val % 32
  v6 : ∀ l : Fin 64, st.vgprs l 6 = l.val / 32
  v2 : ∀ l : Fin 64, st.vgprs l 2 =
    4 * ((tj * 32 + (2 * k + l.val / 32)) * (32 * bm) + (ti * 32 + l.val % 32))
  v5 : ∀ l : Fin 64, st.vgprs l 5 =
    hbmInit (inPtr + 4 * ((ti * 32 + l.val % 32) * (32 * bn) + (tj * 32 + (2 * k + l.val / 32))))
  hbm_cols : ∀ (r : Fin 32) (c : ℕ), c < 2 * k →
    st.hbm (outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) =
      hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c)))
  hbm_frame : ∀ a,
    (∀ (r : Fin 32) (c : ℕ), c < 2 * k →
      a ≠ outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))) →
    st.hbm a = hbmInit a

private theorem storeBody_cfg (base exitId : ℕ) (st : Cdna3WaveState 64)
    (hm : ProgBlocksMatch SwizzledTranspose.compiled base (compileStmtAux base exitId storeBodyStmt)) :
    Cdna3CfgSteps SwizzledTranspose.compiled base st exitId
      (execStoreStage3 (execStoreStage2 (execStoreStage1 st))) := by
  unfold storeBodyStmt at hm
  unfold execStoreStage3 execStoreStage2 execStoreStage1
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

private theorem storeStage1_spec (bm bn inPtr outPtr ti tj : ℕ) (hbmInit ldsTile : ℕ → ℕ)
    (hlds : ∀ (r c : Fin 32), ldsTile (4 * swizzledSmemAddr r c) =
      hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val))))
    (k : ℕ) (hk : k < 16) (st : Cdna3WaveState 64)
    (hInv : StoreInv bm bn inPtr outPtr ti tj hbmInit ldsTile k st) :
    StoreStage1Inv bm bn inPtr outPtr ti tj hbmInit ldsTile k (execStoreStage1 st) := by
  have hstepC : ∀ l : Fin 64, 2 * k + l.val / 32 < 32 := fun l => by
    have hl := l.isLt; omega
  let s1 := execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 7) [.reg (GRegSpan.s 14), .imm 1, .reg (GRegSpan.v 6)]) st
  let s2 := execCdna3Instr (.vAluOp .xor (GRegSpan.v 3) [.reg (GRegSpan.v 1), .reg (GRegSpan.v 7)]) s1
  let s3 := execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 3) [.reg (GRegSpan.v 1), .imm 5, .reg (GRegSpan.v 3)]) s2
  let s4 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 3) [.imm 2, .reg (GRegSpan.v 3)]) s3
  let s5 := execCdna3Instr (.dsRead .b32 (GRegSpan.v 5) 3 0) s4
  have hs5_s : s5.sgprs = st.sgprs := by
    dsimp only [s5, s4, s3, s2, s1]
    rw [exec_dsRead_b32_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs,
        exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
  have hs5_lds : s5.lds = st.lds := by
    dsimp only [s5, s4, s3, s2, s1]
    rw [exec_dsRead_b32_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds,
        exec_vAluOp_v1_lds, exec_vAluOp_v1_lds]
  have hs4_lds : s4.lds = st.lds := by
    dsimp only [s4, s3, s2, s1]
    rw [exec_vAluOp_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds]
  have hs5_hbm : s5.hbm = st.hbm := by
    dsimp only [s5, s4, s3, s2, s1]
    rw [exec_dsRead_b32_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm]
  have hs1_v7 : ∀ l : Fin 64, s1.vgprs l 7 = 2 * k + l.val / 32 := by
    intro l; dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
               hInv.s14, hInv.v6 l, Nat.shiftLeft_eq]
    ring
  have hs1_v1 : ∀ l : Fin 64, s1.vgprs l 1 = l.val % 32 := fun l => by
    dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hInv.v1 l
  have hs1_v6 : ∀ l : Fin 64, s1.vgprs l 6 = l.val / 32 := fun l => by
    dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hInv.v6 l
  have hs2_v3 : ∀ l : Fin 64, s2.vgprs l 3 = (l.val % 32) ^^^ (2 * k + l.val / 32) := by
    intro l; dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs1_v1 l, hs1_v7 l]
    rfl
  have hs2_v1 : ∀ l : Fin 64, s2.vgprs l 1 = l.val % 32 := fun l => by
    dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs1_v1 l
  have hs3_v3 : ∀ l : Fin 64, s3.vgprs l 3 =
      (l.val % 32) * 32 + ((2 * k + l.val / 32) ^^^ (l.val % 32)) := by
    intro l; dsimp only [s3]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs2_v1 l, hs2_v3 l, Nat.shiftLeft_eq]
    rw [Nat.xor_comm (l.val % 32) (2 * k + l.val / 32)]
  have hs4_v3 : ∀ l : Fin 64, s4.vgprs l 3 =
      4 * swizzledSmemAddr ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩ ⟨2 * k + l.val / 32, hstepC l⟩ := by
    intro l; dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs3_v3 l, swizzledSmemAddr,
               Nat.shiftLeft_eq]
    ring
  change StoreStage1Inv bm bn inPtr outPtr ti tj hbmInit ldsTile k s5
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hs5_lds, hInv.lds_eq]
  · rw [hs5_s]; exact hInv.s6
  · rw [hs5_s]; exact hInv.s7
  · rw [hs5_s]; exact hInv.s8
  · rw [hs5_s]; exact hInv.s10
  · rw [hs5_s]; exact hInv.s11
  · rw [hs5_s]; exact hInv.s14
  · rw [hs5_s]; exact hInv.s15
  · intro l; dsimp only [s5, s4, s3, s2]
    rw [exec_dsRead_b32_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs1_v1 l
  · intro l; dsimp only [s5, s4, s3, s2]
    rw [exec_dsRead_b32_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs1_v6 l
  · intro l; dsimp only [s5, s4, s3, s2]
    rw [exec_dsRead_b32_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs1_v7 l
  · intro l; dsimp only [s5]
    rw [exec_dsRead_b32_v1_vgpr_eq, hs4_lds, hInv.lds_eq, Nat.add_zero, hs4_v3 l, hlds]
  · intro r c hc; rw [hs5_hbm]; exact hInv.hbm_cols r c hc
  · intro a ha; rw [hs5_hbm]; exact hInv.hbm_frame a ha

private theorem storeStage2_spec (bm bn inPtr outPtr ti tj : ℕ) (hbmInit ldsTile : ℕ → ℕ)
    (k : ℕ) (st : Cdna3WaveState 64)
    (hInv : StoreStage1Inv bm bn inPtr outPtr ti tj hbmInit ldsTile k st) :
    StoreStage2Inv bm bn inPtr outPtr ti tj hbmInit ldsTile k (execStoreStage2 st) := by
  let t1 := execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.s 10), .reg (GRegSpan.v 7)]) st
  let t2 := execCdna3Instr (.vAluOp .add (GRegSpan.v 3) [.reg (GRegSpan.s 11), .reg (GRegSpan.v 1)]) t1
  let t3 := execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 2) [.reg (GRegSpan.v 2), .reg (GRegSpan.s 8)]) t2
  let t4 := execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.v 3), .reg (GRegSpan.v 2)]) t3
  let t5 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 2) [.imm 2, .reg (GRegSpan.v 2)]) t4
  let t6 := execCdna3Instr (.sWaitcnt 65535 0) t5
  have ht1_s : t1.sgprs = st.sgprs := exec_vAluOp_v1_sgprs ..
  have ht2_s : t2.sgprs = t1.sgprs := exec_vAluOp_v1_sgprs ..
  have ht6_s : t6.sgprs = st.sgprs := by
    dsimp only [t6, t5, t4, t3]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, ht2_s, ht1_s]
  have ht6_lds : t6.lds = st.lds := by
    dsimp only [t6, t5, t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds, exec_vAluOp_v1_lds,
        exec_vAluOp_v1_lds, exec_vAluOp_v1_lds]
  have ht6_hbm : t6.hbm = st.hbm := by
    dsimp only [t6, t5, t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm]
  have ht1_v2 : ∀ l : Fin 64, t1.vgprs l 2 = tj * 32 + (2 * k + l.val / 32) := by
    intro l; dsimp only [t1]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, hInv.s10, hInv.v7 l]
  have ht1_v1 : ∀ l : Fin 64, t1.vgprs l 1 = l.val % 32 := fun l => by
    dsimp only [t1]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact hInv.v1 l
  have ht2_v3 : ∀ l : Fin 64, t2.vgprs l 3 = ti * 32 + l.val % 32 := by
    intro l; dsimp only [t2]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, ht1_s, hInv.s11, ht1_v1 l]
  have ht2_v2 : ∀ l : Fin 64, t2.vgprs l 2 = tj * 32 + (2 * k + l.val / 32) := fun l => by
    dsimp only [t2]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact ht1_v2 l
  have ht3_v2 : ∀ l : Fin 64, t3.vgprs l 2 = (tj * 32 + (2 * k + l.val / 32)) * (32 * bm) := by
    intro l; dsimp only [t3]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, ht2_s, ht1_s, hInv.s8, ht2_v2 l]
  have ht3_v3 : ∀ l : Fin 64, t3.vgprs l 3 = ti * 32 + l.val % 32 := fun l => by
    dsimp only [t3]; rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]; exact ht2_v3 l
  have ht4_v2 : ∀ l : Fin 64, t4.vgprs l 2 =
      (ti * 32 + l.val % 32) + (tj * 32 + (2 * k + l.val / 32)) * (32 * bm) := by
    intro l; dsimp only [t4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, ht3_v3 l, ht3_v2 l]
  have ht5_v2 : ∀ l : Fin 64, t5.vgprs l 2 =
      4 * ((tj * 32 + (2 * k + l.val / 32)) * (32 * bm) + (ti * 32 + l.val % 32)) := by
    intro l; dsimp only [t5]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, ht4_v2 l, Nat.shiftLeft_eq]
    ring
  change StoreStage2Inv bm bn inPtr outPtr ti tj hbmInit ldsTile k t6
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [ht6_lds, hInv.lds_eq]
  · rw [ht6_s]; exact hInv.s6
  · rw [ht6_s]; exact hInv.s7
  · rw [ht6_s]; exact hInv.s8
  · rw [ht6_s]; exact hInv.s10
  · rw [ht6_s]; exact hInv.s11
  · rw [ht6_s]; exact hInv.s14
  · rw [ht6_s]; exact hInv.s15
  · intro l; dsimp only [t6, t5, t4, t3, t2]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega),
        exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega), exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega),
        exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega), exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]
    exact ht1_v1 l
  · intro l; dsimp only [t6, t5, t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hInv.v6 l
  · intro l; dsimp only [t6]; rw [exec_sWaitcnt_eq, ht5_v2 l]
  · intro l; dsimp only [t6, t5, t4, t3, t2, t1]
    rw [exec_sWaitcnt_eq, exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hInv.v5 l
  · intro r c hc; rw [ht6_hbm]; exact hInv.hbm_cols r c hc
  · intro a ha; rw [ht6_hbm]; exact hInv.hbm_frame a ha

private theorem storeStage3_spec (bm bn inPtr outPtr ti tj : ℕ) (hbm_pos : 0 < bm)
    (hbmInit ldsTile : ℕ → ℕ) (k : ℕ) (hk : k < 16) (st : Cdna3WaveState 64)
    (hInv : StoreStage2Inv bm bn inPtr outPtr ti tj hbmInit ldsTile k st) :
    StoreInv bm bn inPtr outPtr ti tj hbmInit ldsTile (k + 1)
      (execCdna3Instr (.sAddImm1U32 14 14) (execStoreStage3 st)) := by
  let outAddrFn : Fin 64 → ℕ := fun l =>
    outPtr + 4 * ((tj * 32 + (2 * k + l.val / 32)) * (32 * bm) + (ti * 32 + l.val % 32))
  let outValFn : Fin 64 → ℕ := fun l =>
    hbmInit (inPtr + 4 * ((ti * 32 + l.val % 32) * (32 * bn) + (tj * 32 + (2 * k + l.val / 32))))
  have hOutInj : ∀ l₁ l₂ : Fin 64, outAddrFn l₁ = outAddrFn l₂ → l₁ = l₂ := by
    intro l₁ l₂ heq
    dsimp only [outAddrFn] at heq
    obtain ⟨hc, hr⟩ := outCellAddr_inj bm outPtr ti tj
      (2 * k + l₁.val / 32) (2 * k + l₂.val / 32) (l₁.val % 32) (l₂.val % 32)
      hbm_pos (Nat.mod_lt l₁.val (by omega)) (Nat.mod_lt l₂.val (by omega)) heq
    exact Fin.ext (by omega)
  have hbm_rw : (execCdna3Instr (.sAddImm1U32 14 14) (execStoreStage3 st)).hbm =
      writeLanes st.hbm outAddrFn outValFn := by
    rw [exec_sAddImm1U32_hbm, execStoreStage3, exec_sWaitcnt_eq, exec_globalStore_b32_v1_hbm]
    have hf1 : (fun l : Fin 64 => addr64 (st.sgprs 6) (st.sgprs 7) + 0 + st.vgprs l 2) = outAddrFn :=
      funext fun l => by
        rw [hInv.s6, hInv.s7, addr64_splitPtr64, Nat.add_zero, hInv.v2 l]
    have hf2 : (fun l : Fin 64 => st.vgprs l 5) = outValFn :=
      funext hInv.v5
    rw [hf1, hf2]
  have hs_same : ∀ r, r ≠ 14 →
      (execCdna3Instr (.sAddImm1U32 14 14) (execStoreStage3 st)).sgprs r = st.sgprs r := fun r hne => by
    rw [exec_sAddImm1U32_sgpr_ne _ _ _ _ hne, execStoreStage3, exec_sWaitcnt_eq, exec_globalStore_b32_v1_sgprs]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [exec_sAddImm1U32_lds, execStoreStage3, exec_sWaitcnt_eq, exec_globalStore_b32_v1_lds, hInv.lds_eq]
  · rw [hs_same 6 (by omega)]; exact hInv.s6
  · rw [hs_same 7 (by omega)]; exact hInv.s7
  · rw [hs_same 8 (by omega)]; exact hInv.s8
  · rw [hs_same 10 (by omega)]; exact hInv.s10
  · rw [hs_same 11 (by omega)]; exact hInv.s11
  · rw [exec_sAddImm1U32_sgpr_eq, execStoreStage3, exec_sWaitcnt_eq, exec_globalStore_b32_v1_sgprs, hInv.s14]
  · rw [hs_same 15 (by omega)]; exact hInv.s15
  · intro l; rw [exec_sAddImm1U32_vgprs, execStoreStage3, exec_sWaitcnt_eq, exec_globalStore_b32_v1_vgprs]; exact hInv.v1 l
  · intro l; rw [exec_sAddImm1U32_vgprs, execStoreStage3, exec_sWaitcnt_eq, exec_globalStore_b32_v1_vgprs]; exact hInv.v6 l
  · intro r c hc
    rw [hbm_rw]
    by_cases hcur : c < 2 * k
    · rw [writeLanes_outside]
      · exact hInv.hbm_cols r c hcur
      · intro l heq
        dsimp only [outAddrFn] at heq
        obtain ⟨hce, _⟩ := outCellAddr_inj bm outPtr ti tj
          (2 * k + l.val / 32) c (l.val % 32) r.val
          hbm_pos (Nat.mod_lt l.val (by omega)) r.isLt heq
        omega
    · have hcEq : c = 2 * k ∨ c = 2 * k + 1 := by omega
      let half : ℕ := if c = 2 * k then 0 else 1
      let l₀ : Fin 64 := ⟨half * 32 + r.val, by have := r.isLt; dsimp only [half]; split_ifs <;> omega⟩
      have hl0_div : l₀.val / 32 = half := by
        dsimp only [l₀, half]; have := r.isLt; split_ifs <;> omega
      have hl0_mod : l₀.val % 32 = r.val := by
        dsimp only [l₀, half]; have := r.isLt; split_ifs <;> omega
      have hc_eq_l0 : 2 * k + l₀.val / 32 = c := by
        rw [hl0_div]; dsimp only [half]
        rcases hcEq with rfl | rfl <;> simp
      have haddr_eq : outPtr + 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val)) = outAddrFn l₀ := by
        dsimp only [outAddrFn]; rw [hc_eq_l0, hl0_mod]
      rw [haddr_eq, writeLanes_eq_of_inj _ outAddrFn outValFn hOutInj l₀]
      dsimp only [outValFn]; rw [hc_eq_l0, hl0_mod]
  · intro a ha
    rw [hbm_rw, writeLanes_outside]
    · exact hInv.hbm_frame a (fun r c hc => ha r c (by omega))
    · intro l heq
      exact ha ⟨l.val % 32, Nat.mod_lt l.val (by omega)⟩ (2 * k + l.val / 32)
        (by have hl := l.isLt; omega)
        (by dsimp only [outAddrFn] at heq; exact heq.symm)

private theorem storeBody_step (bm bn inPtr outPtr ti tj : ℕ) (hbm_pos : 0 < bm)
    (hbmInit ldsTile : ℕ → ℕ)
    (hlds : ∀ (r c : Fin 32), ldsTile (4 * swizzledSmemAddr r c) =
      hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val))))
    (base exitId k : ℕ) (hk : k < 16) (st : Cdna3WaveState 64)
    (hInv : StoreInv bm bn inPtr outPtr ti tj hbmInit ldsTile k st) :
    ∃ st',
      (ProgBlocksMatch SwizzledTranspose.compiled base (compileStmtAux base exitId storeBodyStmt) →
        Cdna3CfgSteps SwizzledTranspose.compiled base st exitId st') ∧
      StoreInv bm bn inPtr outPtr ti tj hbmInit ldsTile (k + 1)
        (execCdna3Instr (.sAddImm1U32 14 14) st') :=
  ⟨execStoreStage3 (execStoreStage2 (execStoreStage1 st)),
   storeBody_cfg base exitId st,
   storeStage3_spec bm bn inPtr outPtr ti tj hbm_pos hbmInit ldsTile k hk _
     (storeStage2_spec bm bn inPtr outPtr ti tj hbmInit ldsTile k _
       (storeStage1_spec bm bn inPtr outPtr ti tj hbmInit ldsTile hlds k hk st hInv))⟩

private lemma swizzledTranspose_wgx : SwizzledTranspose.kernel.abi.enableWgIdX = true := rfl
private lemma swizzledTranspose_wgy : SwizzledTranspose.kernel.abi.enableWgIdY = true := rfl

/-- Full single-workgroup machine-code refinement + dynamic swizzle/coalescing certificate on
the compiled ELF64 program `SwizzledTranspose.compiled`. -/
theorem transpose_machine_refines_hbm
    (bm bn inPtr outPtr ti tj : ℕ) (hbm_pos : 0 < bm) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg inPtr outPtr (32 * bm) (32 * bn)
    let st₀ := abiInitWaveState 64 SwizzledTranspose.kernel.abi hbmInit ka tj ti 0
    (∃ stF,
      Cdna3CfgExec SwizzledTranspose.compiled st₀ stF ∧
      (∀ r c : Fin 32,
        stF.hbm (outPtr + 4 * ((tj * 32 + c.val) * (32 * bm) + (ti * 32 + r.val))) =
          hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val)))) ∧
      (∀ a, ¬ tileOutAddrs bm outPtr ti tj a → stF.hbm a = hbmInit a)) ∧
    (∀ r : Fin 32, LdsConflictFree32 (fun c => 4 * swizzledSmemAddr r c)) ∧
    (∀ c : Fin 32, LdsConflictFree32 (fun r => 4 * swizzledSmemAddr r c)) ∧
    (∀ r : ℕ, HbmCoalesced32 (fun c : Fin 32 => 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))) ∧
    (∀ c : ℕ, HbmCoalesced32 (fun r : Fin 32 => 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val)))) := by
  intro ka st₀
  refine ⟨?_, ldsConflictFree32_swizzled_row, ldsConflictFree32_swizzled_col, ?_, ?_⟩
  · let st1 := execCdna3Instr (.sLoad 2 4 0 0) st₀
    let st2 := execCdna3Instr (.sLoad 2 6 0 8) st1
    let st3 := execCdna3Instr (.sLoad 2 8 0 16) st2
    let st4 := execCdna3Instr (.sWaitcnt 65535 0) st3
    let st5 := execCdna3Instr (.sLshlB32 10 2 5) st4
    let st6 := execCdna3Instr (.sLshlB32 11 3 5) st5
    let st7 := execCdna3Instr (.sMovkI32 14 0) st6
    let stS := execCdna3Instr (.sMovkI32 15 16) st7
    let st9 := execCdna3Instr (.vAluOp .and_ (GRegSpan.v 1) [.imm 31, .reg (GRegSpan.v 0)]) stS
    let stP := execCdna3Instr (.vAluOp .shr (GRegSpan.v 6) [.imm 5, .reg (GRegSpan.v 0)]) st9
    have hs0_0 : st₀.sgprs 0 = 0 := by simp only [st₀, abiInitWaveState]; rfl
    have hs0_1 : st₀.sgprs 1 = 0 := by simp only [st₀, abiInitWaveState]; rfl
    have hs0_2 : st₀.sgprs 2 = tj := by
      simp only [st₀, abiInitWaveState, swizzledTranspose_wgx]; simp
    have hs0_3 : st₀.sgprs 3 = ti := by
      simp only [st₀, abiInitWaveState, swizzledTranspose_wgx, swizzledTranspose_wgy]; simp
    have hk0 : st₀.kernarg = ka := rfl
    have hk1 : st1.kernarg = ka := by dsimp only [st1]; rw [exec_sLoad_kernarg, hk0]
    have hk2 : st2.kernarg = ka := by dsimp only [st2]; rw [exec_sLoad_kernarg, hk1]
    have hka0 : ka 0 = (splitPtr64 inPtr).1 := rfl
    have hka4 : ka 4 = (splitPtr64 inPtr).2 := rfl
    have hka8 : ka 8 = (splitPtr64 outPtr).1 := rfl
    have hka12 : ka 12 = (splitPtr64 outPtr).2 := rfl
    have hka16 : ka 16 = 32 * bm := rfl
    have hka20 : ka 20 = 32 * bn := rfl
    have hs1_0 : st1.sgprs 0 = 0 :=
      (sLoad2_sgpr_of_ne st₀ 4 0 0 0 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_0
    have hs1_1 : st1.sgprs 1 = 0 :=
      (sLoad2_sgpr_of_ne st₀ 4 0 0 1 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_1
    have hs1_2 : st1.sgprs 2 = tj :=
      (sLoad2_sgpr_of_ne st₀ 4 0 0 2 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_2
    have hs1_3 : st1.sgprs 3 = ti :=
      (sLoad2_sgpr_of_ne st₀ 4 0 0 3 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_3
    have hs1_4 : st1.sgprs 4 = (splitPtr64 inPtr).1 :=
      (sLoad2_sgpr_self0 st₀ 4 0 0 hs0_0 hs0_1).trans (hk0 ▸ hka0)
    have hs1_5 : st1.sgprs 5 = (splitPtr64 inPtr).2 :=
      (sLoad2_sgpr_self1 st₀ 4 0 0 hs0_0 hs0_1).trans (hk0 ▸ hka4)
    have hs2_0 : st2.sgprs 0 = 0 :=
      (sLoad2_sgpr_of_ne st1 6 0 8 0 hs1_0 hs1_1 (by omega) (by omega)).trans hs1_0
    have hs2_1 : st2.sgprs 1 = 0 :=
      (sLoad2_sgpr_of_ne st1 6 0 8 1 hs1_0 hs1_1 (by omega) (by omega)).trans hs1_1
    have hs2_2 : st2.sgprs 2 = tj :=
      (sLoad2_sgpr_of_ne st1 6 0 8 2 hs1_0 hs1_1 (by omega) (by omega)).trans hs1_2
    have hs2_3 : st2.sgprs 3 = ti :=
      (sLoad2_sgpr_of_ne st1 6 0 8 3 hs1_0 hs1_1 (by omega) (by omega)).trans hs1_3
    have hs2_4 : st2.sgprs 4 = (splitPtr64 inPtr).1 :=
      (sLoad2_sgpr_of_ne st1 6 0 8 4 hs1_0 hs1_1 (by omega) (by omega)).trans hs1_4
    have hs2_5 : st2.sgprs 5 = (splitPtr64 inPtr).2 :=
      (sLoad2_sgpr_of_ne st1 6 0 8 5 hs1_0 hs1_1 (by omega) (by omega)).trans hs1_5
    have hs2_6 : st2.sgprs 6 = (splitPtr64 outPtr).1 :=
      (sLoad2_sgpr_self0 st1 6 0 8 hs1_0 hs1_1).trans (hk1 ▸ hka8)
    have hs2_7 : st2.sgprs 7 = (splitPtr64 outPtr).2 :=
      (sLoad2_sgpr_self1 st1 6 0 8 hs1_0 hs1_1).trans (hk1 ▸ hka12)
    have hs3_2 : st3.sgprs 2 = tj :=
      (sLoad2_sgpr_of_ne st2 8 0 16 2 hs2_0 hs2_1 (by omega) (by omega)).trans hs2_2
    have hs3_3 : st3.sgprs 3 = ti :=
      (sLoad2_sgpr_of_ne st2 8 0 16 3 hs2_0 hs2_1 (by omega) (by omega)).trans hs2_3
    have hs3_4 : st3.sgprs 4 = (splitPtr64 inPtr).1 :=
      (sLoad2_sgpr_of_ne st2 8 0 16 4 hs2_0 hs2_1 (by omega) (by omega)).trans hs2_4
    have hs3_5 : st3.sgprs 5 = (splitPtr64 inPtr).2 :=
      (sLoad2_sgpr_of_ne st2 8 0 16 5 hs2_0 hs2_1 (by omega) (by omega)).trans hs2_5
    have hs3_6 : st3.sgprs 6 = (splitPtr64 outPtr).1 :=
      (sLoad2_sgpr_of_ne st2 8 0 16 6 hs2_0 hs2_1 (by omega) (by omega)).trans hs2_6
    have hs3_7 : st3.sgprs 7 = (splitPtr64 outPtr).2 :=
      (sLoad2_sgpr_of_ne st2 8 0 16 7 hs2_0 hs2_1 (by omega) (by omega)).trans hs2_7
    have hs3_8 : st3.sgprs 8 = 32 * bm :=
      (sLoad2_sgpr_self0 st2 8 0 16 hs2_0 hs2_1).trans (hk2 ▸ hka16)
    have hs3_9 : st3.sgprs 9 = 32 * bn :=
      (sLoad2_sgpr_self1 st2 8 0 16 hs2_0 hs2_1).trans (hk2 ▸ hka20)
    have hS4 : stS.sgprs 4 = (splitPtr64 inPtr).1 := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega), exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega),
          exec_sWaitcnt_eq, hs3_4]
    have hS5 : stS.sgprs 5 = (splitPtr64 inPtr).2 := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega), exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega),
          exec_sWaitcnt_eq, hs3_5]
    have hS6 : stS.sgprs 6 = (splitPtr64 outPtr).1 := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega), exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega),
          exec_sWaitcnt_eq, hs3_6]
    have hS7 : stS.sgprs 7 = (splitPtr64 outPtr).2 := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega), exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega),
          exec_sWaitcnt_eq, hs3_7]
    have hS8 : stS.sgprs 8 = 32 * bm := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega), exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega),
          exec_sWaitcnt_eq, hs3_8]
    have hS9 : stS.sgprs 9 = 32 * bn := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega), exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega),
          exec_sWaitcnt_eq, hs3_9]
    have hS10 : stS.sgprs 10 = tj * 32 := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega), exec_sLshlB32_sgpr_eq,
          exec_sWaitcnt_eq, hs3_2, Nat.shiftLeft_eq]
    have hS11 : stS.sgprs 11 = ti * 32 := by
      dsimp only [stS, st7, st6, st5, st4]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_ne _ _ _ _ (by omega),
          exec_sLshlB32_sgpr_eq, exec_sLshlB32_sgpr_ne _ _ _ _ _ (by omega),
          exec_sWaitcnt_eq, hs3_3, Nat.shiftLeft_eq]
    have hS14 : stS.sgprs 14 = 0 := by
      dsimp only [stS, st7]
      rw [exec_sMovkI32_sgpr_ne _ _ _ _ (by omega), exec_sMovkI32_sgpr_eq]
    have hS15 : stS.sgprs 15 = 16 := by
      dsimp only [stS]; rw [exec_sMovkI32_sgpr_eq]
    have hS_hbm : stS.hbm = hbmInit := by
      dsimp only [stS, st7, st6, st5, st4, st3, st2, st1]
      rw [exec_sMovkI32_hbm, exec_sMovkI32_hbm, exec_sLshlB32_hbm, exec_sLshlB32_hbm,
          exec_sWaitcnt_eq, exec_sLoad_hbm, exec_sLoad_hbm, exec_sLoad_hbm]
      rfl
    have hS_v0 : ∀ l : Fin 64, stS.vgprs l 0 = l.val := by
      intro l
      dsimp only [stS, st7, st6, st5, st4, st3, st2, st1]
      rw [exec_sMovkI32_vgprs, exec_sMovkI32_vgprs, exec_sLshlB32_vgprs, exec_sLshlB32_vgprs,
          exec_sWaitcnt_eq, exec_sLoad_vgprs, exec_sLoad_vgprs, exec_sLoad_vgprs]
      rfl
    have hP0 : LoadInv bm bn inPtr outPtr ti tj hbmInit 0 stP := by
      have hpS : stP.sgprs = stS.sgprs := by
        dsimp only [stP, st9]
        rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun _ _ h0 _ => by omega⟩
      · dsimp only [stP, st9]
        rw [exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, hS_hbm]
      · rw [hpS, hS4]
      · rw [hpS, hS5]
      · rw [hpS, hS6]
      · rw [hpS, hS7]
      · rw [hpS, hS8]
      · rw [hpS, hS9]
      · rw [hpS, hS10]
      · rw [hpS, hS11]
      · rw [hpS, hS14]
      · rw [hpS, hS15]
      · intro l
        dsimp only [stP]
        rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]
        dsimp only [st9]
        rw [exec_vAluOp_v1_vgpr_eq]
        simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
                   List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hS_v0 l]
        rw [Nat.and_comm, fin64_and31 l]
      · intro l
        have h9_v0 : st9.vgprs l 0 = l.val := by
          dsimp only [st9]
          rw [exec_vAluOp_v1_vgpr_ne _ _ _ _ (by omega)]
          exact hS_v0 l
        dsimp only [stP]
        rw [exec_vAluOp_v1_vgpr_eq]
        simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
                   List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, h9_v0]
        exact fin64_shr5 l
    let innerBody : GStmt :=
      .seq (.comment "fetch_abi_and_tile_coords")
      (.seq (.sLoad 4 2 0 0)
      (.seq (.sLoad 6 2 0 8)
      (.seq (.sLoad 8 2 0 16)
      (.seq (.waitLgkm 0)
      (.seq (.letScalar 10 (.shl 5) 2 0)
      (.seq (.letScalar 11 (.shl 5) 3 0)
      (.seq (.letScalar 14 (.movk 0) 0 0)
      (.seq (.letScalar 15 (.movk 16) 0 0)
      (.seq (.valuOp (.v 1) .and_ [.imm 31, .reg (.v 0)] 1)
      (.seq (.valuOp (.v 6) .shr [.imm 5, .reg (.v 0)] 1)
      (.seq (.forRange "load_32x32" 14 15 (.const 16) loadBodyStmt)
      (.seq .barrier
      (.seq (.letScalar 14 (.movk 0) 0 0)
            (.forRange "store_32x32" 14 15 (.const 16) storeBodyStmt))))))))))))))
    have hbody_eq : SwizzledTranspose.kernel.body =
        .ctaGrid "transpose_32x32_tiles"
          (((GDimExpr.param "M").div (.const 32)).mul ((GDimExpr.param "N").div (.const 32))) 4 innerBody := rfl
    have hmBody : ProgBlocksMatch SwizzledTranspose.compiled 0
        (compileStmtAux 0 (compileStmtLen SwizzledTranspose.body) innerBody) := by
      have hm0 := progBlocksMatch_compileKernel SwizzledTranspose.kernel
      change ProgBlocksMatch SwizzledTranspose.compiled 0
        (compileStmtAux 0 (compileStmtLen SwizzledTranspose.body) SwizzledTranspose.kernel.body) at hm0
      rw [hbody_eq, compileStmtAux_ctaGrid] at hm0
      exact hm0
    obtain ⟨hC0, r0⟩ := match_seq_split hmBody
    obtain ⟨hC1, r1⟩ := match_seq_split r0
    obtain ⟨hC2, r2⟩ := match_seq_split r1
    obtain ⟨hC3, r3⟩ := match_seq_split r2
    obtain ⟨hC4, r4⟩ := match_seq_split r3
    obtain ⟨hC5, r5⟩ := match_seq_split r4
    obtain ⟨hC6, r6⟩ := match_seq_split r5
    obtain ⟨hC7, r7⟩ := match_seq_split r6
    obtain ⟨hC8, r8⟩ := match_seq_split r7
    obtain ⟨hC9, r9⟩ := match_seq_split r8
    obtain ⟨hC10, r10⟩ := match_seq_split r9
    obtain ⟨hLoadLoop, r11⟩ := match_seq_split r10
    obtain ⟨hBar, r12⟩ := match_seq_split r11
    obtain ⟨hMov0, hStoreLoop⟩ := match_seq_split r12
    have hp0 := compileStmtAux_steps_comment hC0 st₀
    have hp1 : Cdna3CfgSteps SwizzledTranspose.compiled _ st₀ _ st1 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC1 st₀
    have hp2 : Cdna3CfgSteps SwizzledTranspose.compiled _ st1 _ st2 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC2 st1
    have hp3 : Cdna3CfgSteps SwizzledTranspose.compiled _ st2 _ st3 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC3 st2
    have hp4 : Cdna3CfgSteps SwizzledTranspose.compiled _ st3 _ st4 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC4 st3
    have hp5 : Cdna3CfgSteps SwizzledTranspose.compiled _ st4 _ st5 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC5 st4
    have hp6 : Cdna3CfgSteps SwizzledTranspose.compiled _ st5 _ st6 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC6 st5
    have hp7 : Cdna3CfgSteps SwizzledTranspose.compiled _ st6 _ st7 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC7 st6
    have hp8 : Cdna3CfgSteps SwizzledTranspose.compiled _ st7 _ stS :=
      compileStmtAux_steps_atomicInstr rfl rfl hC8 st7
    have hp9 : Cdna3CfgSteps SwizzledTranspose.compiled _ stS _ st9 :=
      compileStmtAux_steps_atomicInstr rfl rfl hC9 stS
    have hp10 : Cdna3CfgSteps SwizzledTranspose.compiled _ st9 _ stP :=
      compileStmtAux_steps_atomicInstr rfl rfl hC10 st9
    have hPrologSteps : Cdna3CfgSteps SwizzledTranspose.compiled 0 st₀ _ stP :=
      hp0.trans (hp1.trans (hp2.trans (hp3.trans (hp4.trans (hp5.trans
        (hp6.trans (hp7.trans (hp8.trans (hp9.trans hp10)))))))))
    have hLoad := compileStmtAux_steps_forRange hLoadLoop
      (LoadInv bm bn inPtr outPtr ti tj hbmInit) 16 stP hP0
      (fun k hk st hinv =>
        have hinvT : LoadInv bm bn inPtr outPtr ti tj hbmInit k { st with scc := true } :=
          ⟨hinv.hbm_eq, hinv.s4, hinv.s5, hinv.s6, hinv.s7, hinv.s8, hinv.s9, hinv.s10,
           hinv.s11, hinv.s14, hinv.s15, hinv.v1, hinv.v6, hinv.lds_rows⟩
        ⟨by rw [hinv.s14, hinv.s15]; exact hk,
         loadBody_step bm bn inPtr outPtr ti tj hbmInit _ _ k hk { st with scc := true } hinvT⟩)
      (fun st hinv => by rw [hinv.s14, hinv.s15]; omega)
    obtain ⟨stL, hLInv, hLSteps⟩ := hLoad
    have hBarStep := compileStmtAux_steps_atomicInstr rfl rfl hBar { stL with scc := false }
    let stB0 := execCdna3Instr (.sMovkI32 14 0) (execCdna3Instr .sBarrier { stL with scc := false })
    have hMovStep := compileStmtAux_steps_atomicInstr rfl rfl hMov0
      (execCdna3Instr .sBarrier { stL with scc := false })
    have hSInv0 : StoreInv bm bn inPtr outPtr ti tj hbmInit stL.lds 0 stB0 :=
      ⟨by simp only [stB0, execCdna3Instr],
       by simp only [stB0, execCdna3Instr, setIdx_of_ne _ (by omega : (6 : ℕ) ≠ 14), hLInv.s6],
       by simp only [stB0, execCdna3Instr, setIdx_of_ne _ (by omega : (7 : ℕ) ≠ 14), hLInv.s7],
       by simp only [stB0, execCdna3Instr, setIdx_of_ne _ (by omega : (8 : ℕ) ≠ 14), hLInv.s8],
       by simp only [stB0, execCdna3Instr, setIdx_of_ne _ (by omega : (10 : ℕ) ≠ 14), hLInv.s10],
       by simp only [stB0, execCdna3Instr, setIdx_of_ne _ (by omega : (11 : ℕ) ≠ 14), hLInv.s11],
       by simp only [stB0, execCdna3Instr, setIdx_same],
       by simp only [stB0, execCdna3Instr, setIdx_of_ne _ (by omega : (15 : ℕ) ≠ 14), hLInv.s15],
       hLInv.v1, hLInv.v6, fun _ _ h0 => by omega, fun a _ => congrFun hLInv.hbm_eq a⟩
    have hlds16 : ∀ (r c : Fin 32), stL.lds (4 * swizzledSmemAddr r c) =
        hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val))) :=
      fun r c => hLInv.lds_rows r.val c (by omega) r.isLt
    have hStore := compileStmtAux_steps_forRange hStoreLoop
      (StoreInv bm bn inPtr outPtr ti tj hbmInit stL.lds) 16 stB0 hSInv0
      (fun k hk st hinv =>
        have hinvT : StoreInv bm bn inPtr outPtr ti tj hbmInit stL.lds k { st with scc := true } :=
          ⟨hinv.lds_eq, hinv.s6, hinv.s7, hinv.s8, hinv.s10, hinv.s11, hinv.s14, hinv.s15,
           hinv.v1, hinv.v6, hinv.hbm_cols, hinv.hbm_frame⟩
        ⟨by rw [hinv.s14, hinv.s15]; exact hk,
         storeBody_step bm bn inPtr outPtr ti tj hbm_pos hbmInit stL.lds hlds16 _ _ k hk { st with scc := true } hinvT⟩)
      (fun st hinv => by rw [hinv.s14, hinv.s15]; omega)
    obtain ⟨stS_end, hSInv16, hSSteps⟩ := hStore
    let stFinal := { stS_end with scc := false }
    have hAllSteps : Cdna3CfgSteps SwizzledTranspose.compiled 0 st₀
        (compileStmtLen SwizzledTranspose.body) stFinal :=
      hPrologSteps.trans (hLSteps.trans (hBarStep.trans (hMovStep.trans hSSteps)))
    refine ⟨stFinal, compileKernel_exec_of_body SwizzledTranspose.kernel (fun _ => hAllSteps), ?_, ?_⟩
    · intro r c
      exact hSInv16.hbm_cols r c.val (by have := c.isLt; omega)
    · intro a ha
      refine hSInv16.hbm_frame a fun r c hc hne => ?_
      exact ha ⟨r, ⟨c, by omega⟩, hne⟩
  · intro r
    simpa [Nat.mul_add, Nat.add_assoc] using
      hbmCoalesced32_of_aligned_row ((ti * 32 + r) * (32 * bn) + tj * 32)
        (by rw [show (ti * 32 + r) * (32 * bn) + tj * 32 = 32 * ((ti * 32 + r) * bn + tj) by ring]
            exact Nat.mul_mod_right 32 _)
  · intro c
    simpa [Nat.mul_add, Nat.add_assoc] using
      hbmCoalesced32_of_aligned_row ((tj * 32 + c) * (32 * bm) + ti * 32)
        (by rw [show (tj * 32 + c) * (32 * bm) + ti * 32 = 32 * ((tj * 32 + c) * bm + ti) by ring]
            exact Nat.mul_mod_right 32 _)

/-- Multi-workgroup `(bm × bn)` grid HBM composition over disjoint tile output footprints. -/
theorem transpose_grid_machine_refines_hbm
    (bm bn inPtr outPtr : ℕ) (hbm_pos : 0 < bm) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg inPtr outPtr (32 * bm) (32 * bn)
    ∃ hbmFinal : ℕ → ℕ,
      (∀ (ti : Fin bm) (tj : Fin bn),
        let st₀ := abiInitWaveState 64 SwizzledTranspose.kernel.abi hbmInit ka tj.val ti.val 0
        ∃ stF,
          Cdna3CfgExec SwizzledTranspose.compiled st₀ stF ∧
          (∀ a, tileOutAddrs bm outPtr ti.val tj.val a → stF.hbm a = hbmFinal a)) ∧
      (∀ (ti : Fin bm) (tj : Fin bn) (r c : Fin 32),
        hbmFinal (outPtr + 4 * ((tj.val * 32 + c.val) * (32 * bm) + (ti.val * 32 + r.val))) =
          hbmInit (inPtr + 4 * ((ti.val * 32 + r.val) * (32 * bn) + (tj.val * 32 + c.val)))) ∧
      (∀ a, (∀ (ti : Fin bm) (tj : Fin bn), ¬ tileOutAddrs bm outPtr ti.val tj.val a) →
        hbmFinal a = hbmInit a) := by
  intro ka
  let tiles : List (Fin bm × Fin bn) :=
    (List.finRange bm).flatMap (fun ti => (List.finRange bn).map (fun tj => (ti, tj)))
  classical
  let tileHbm : (Fin bm × Fin bn) → (ℕ → ℕ) := fun t =>
    (Classical.choose (transpose_machine_refines_hbm bm bn inPtr outPtr t.1.val t.2.val hbm_pos hbmInit).1).hbm
  have hcomp := grid_compose_disjoint_hbm tiles hbmInit
    (fun t => tileOutAddrs bm outPtr t.1.val t.2.val) tileHbm
    (fun t₁ t₂ hne a h1 => by
      have hneNat : (t₁.1.val, t₁.2.val) ≠ (t₂.1.val, t₂.2.val) := by
        intro heq
        apply hne
        have h1eq := congrArg Prod.fst heq
        have h2eq := congrArg Prod.snd heq
        ext <;> assumption
      exact tileOutAddrs_disjoint bm outPtr (t₁.1.val, t₁.2.val) (t₂.1.val, t₂.2.val)
        t₁.1.isLt t₂.1.isLt hneNat a h1)
  obtain ⟨hbmFinal, hOnTile, hOutTile⟩ := hcomp
  refine ⟨hbmFinal, ?_, ?_, ?_⟩
  · intro ti tj
    have hmem : (ti, tj) ∈ tiles := by
      simp [tiles]
    have hspec := Classical.choose_spec
      (transpose_machine_refines_hbm bm bn inPtr outPtr ti.val tj.val hbm_pos hbmInit).1
    refine ⟨_, hspec.1, fun a ha => ?_⟩
    exact (hOnTile (ti, tj) hmem a ha).symm
  · intro ti tj r c
    have hmem : (ti, tj) ∈ tiles := by
      simp [tiles]
    have hspec := Classical.choose_spec
      (transpose_machine_refines_hbm bm bn inPtr outPtr ti.val tj.val hbm_pos hbmInit).1
    have ha : tileOutAddrs bm outPtr ti.val tj.val
        (outPtr + 4 * ((tj.val * 32 + c.val) * (32 * bm) + (ti.val * 32 + r.val))) := ⟨r, c, rfl⟩
    rw [hOnTile (ti, tj) hmem _ ha]
    exact hspec.2.1 r c
  · intro a ha
    refine hOutTile a fun t _ => ha t.1 t.2

def verified : VerifiedKernel where
  kernel := SwizzledTranspose.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ (bm bn inPtr outPtr ti tj : ℕ) (_ : 0 < bm) (hbmInit : ℕ → ℕ),
    let ka := mkKernarg inPtr outPtr (32 * bm) (32 * bn)
    let st₀ := abiInitWaveState 64 SwizzledTranspose.kernel.abi hbmInit ka tj ti 0
    (∃ stF,
      Cdna3CfgExec SwizzledTranspose.compiled st₀ stF ∧
      (∀ r c : Fin 32,
        stF.hbm (outPtr + 4 * ((tj * 32 + c.val) * (32 * bm) + (ti * 32 + r.val))) =
          hbmInit (inPtr + 4 * ((ti * 32 + r.val) * (32 * bn) + (tj * 32 + c.val)))) ∧
      (∀ a, ¬ tileOutAddrs bm outPtr ti tj a → stF.hbm a = hbmInit a)) ∧
    (∀ r : Fin 32, LdsConflictFree32 (fun c => 4 * swizzledSmemAddr r c)) ∧
    (∀ c : Fin 32, LdsConflictFree32 (fun r => 4 * swizzledSmemAddr r c)) ∧
    (∀ r : ℕ, HbmCoalesced32 (fun c : Fin 32 => 4 * ((ti * 32 + r) * (32 * bn) + (tj * 32 + c.val)))) ∧
    (∀ c : ℕ, HbmCoalesced32 (fun r : Fin 32 => 4 * ((tj * 32 + c) * (32 * bm) + (ti * 32 + r.val))))
  specProof := transpose_machine_refines_hbm

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end SwizzledTranspose

end RoofLean.Examples
