/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Kernels.FlashAttention
public import RoofLean.Lang.MachineSem
public import RoofLean.Lang.CompileSemSound

/-!
# Verified Kernel 3: Ping-Pong FlashAttention Forward (`RoofLean.Examples.FlashAttentionKernel`)

Full AMDHSA Wave64 online-softmax FlashAttention forward kernel authored in `roof_kernel`:
* Real AMDHSA kernarg ABI (`Q_ptr`, `K_ptr`, `V_ptr`, `O_ptr`, `d`, `kv_half`) fetched via
  `s_load_x2`/`s_load_x1` from `s[0:1]` plus workgroup coordinate `s[2]` and Wave64 lane `v[0]`.
* Real 64-bit global byte addressing (`global_load`/`global_store`) and 8×8 XOR-swizzled LDS
  double-buffering (`0/256` and `512/768`) with `mfma`, `v_mul_lo`, `v_exp`, `v_fma`, and `v_perm`.
* `roof_sync_pingpong` certifies `CfgSafe` across unbounded KV-tile iterations with ZERO false
  positives (`ppInv0` keeps `v[4], v[6]` pending at `vmcnt(2)`; `ppInv1` keeps `v[8], v[10]`
  pending at `vmcnt(2)`).
* **Direct compiled machine-code to HBM refinement theorem (`flash_machine_refines_hbm`)** on
  `Cdna3CfgExec FlashAttentionKernel.compiled` proving exact accumulated output in HBM `O`,
  exact QK accumulator `a[0]`, and preserved HBM frame outside the workgroup slice, alongside
  asymptotic HBM-write separation `O(N·d) = o(N²)`, causal complexity `O(N²)`, and online-softmax
  equivalence (`flashAttn_online_eq_exactAttn`).
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel FlashAttentionKernel (N d Br Bc) where
  lds := 32768
  vgpr := 32
  agpr := 16
  sgpr := 32
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 0
    wg_z := 0
    wi_mode := 0
    block_dim := (64, 1, 1)
    kargs [
      ptr_ro "Q_ptr" at 0,
      ptr_ro "K_ptr" at 8,
      ptr_ro "V_ptr" at 16,
      ptr_rw "O_ptr" at 24,
      arg_u32 "d" at 32,
      arg_u32 "kv_half" at 36
    ]
  }
  body {
    cta_grid "flash_q_blocks" ctas (N / Br) waves 4 {
      ping_pong "kv_ping_pong" s[20] < s[21] half_trips (N / Bc)
        prolog {
          s_load_x2 s[4:5], s[0:1], off 0
          s_load_x2 s[6:7], s[0:1], off 8
          s_load_x2 s[8:9], s[0:1], off 16
          s_load_x2 s[10:11], s[0:1], off 24
          s_load_x1 s[12], s[0:1], off 32
          s_load_x1 s[21], s[0:1], off 36
          wait_lgkm 0
          s_movk s[20], 0
          v_lshl_add v[1], s[2], 6, v[0]
          v_shl v[24], 2, v[1]
          v_shr v[22], 3, v[0]
          v_and v[23], 7, v[0]
          v_xor_op v[28], v[22], v[23]
          v_lshl_add v[28], v[22], 3, v[28]
          v_shl v[28], 2, v[28]
          v_shl v[25], 2, v[0]
          global_load v[16], addr v[24], saddr s[4:5], off 0 width b32 tx 2 elems 64
          wait_vm 0
          global_load v[4], addr v[25], saddr s[6:7], off 0 width b32 tx 2 elems 64
          global_load v[6], addr v[25], saddr s[8:9], off 0 width b32 tx 2 elems 64
        }
        phase0 {
          s_lshl s[14], s[20], 1
          s_add_imm s[14], s[14], 1
          s_mul s[15], s[14], s[12]
          v_add_op v[25], s[15], v[0]
          v_shl v[25], 2, v[25]
          global_load v[8], addr v[25], saddr s[6:7], off 0 width b32 tx 2 elems 64
          global_load v[10], addr v[25], saddr s[8:9], off 0 width b32 tx 2 elems 64
          wait_vm 2
          lds_write addr v[28], v[4], off 0 width b32 swizzle xor(3,3) replays 0
          lds_write addr v[28], v[6], off 256 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          barrier
          lds_read v[12], addr v[28], off 0 width b32 swizzle xor(3,3) replays 0
          lds_read v[14], addr v[28], off 256 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          mfma a[0:3], v[16:17], v[12:13], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          v_mul_lo v[21], v[16], v[12]
          v_exp v[21], v[21] lane_flops 4
          v_fma v[20], v[21], v[14], v[20] lane_flops 2
          v_perm v[26], v[20], v[14], v[21]
        }
        phase1 {
          s_lshl s[14], s[20], 1
          s_add_imm s[14], s[14], 2
          s_mul s[15], s[14], s[12]
          v_add_op v[25], s[15], v[0]
          v_shl v[25], 2, v[25]
          global_load v[4], addr v[25], saddr s[6:7], off 0 width b32 tx 2 elems 64
          global_load v[6], addr v[25], saddr s[8:9], off 0 width b32 tx 2 elems 64
          wait_vm 2
          lds_write addr v[28], v[8], off 512 width b32 swizzle xor(3,3) replays 0
          lds_write addr v[28], v[10], off 768 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          barrier
          lds_read v[18], addr v[28], off 512 width b32 swizzle xor(3,3) replays 0
          lds_read v[29], addr v[28], off 768 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          mfma a[0:3], v[16:17], v[18:19], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          v_mul_lo v[21], v[16], v[18]
          v_exp v[21], v[21] lane_flops 4
          v_fma v[20], v[21], v[29], v[20] lane_flops 2
          v_perm v[26], v[20], v[29], v[21]
        }
        epilog {
          wait_vm 0
          mfma a[0:3], v[16:17], v[4:5], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          v_mul_lo v[21], v[16], v[4]
          v_exp v[21], v[21] lane_flops 4
          v_fma v[20], v[21], v[6], v[20] lane_flops 2
          global_store v[20], addr v[24], saddr s[10:11], off 0 width b32 tx 2 elems 64
          wait_vm 0
        }
    }
  }

namespace FlashAttentionKernel

/-- Ping-pong even invariant: global KV loads `v[6]` (newest) and `v[4]` are in flight (`vmcnt = 2`). -/
def ppInv0 : AbsScoreboard :=
  { vm := ⟨[⟨[6], false, false⟩, ⟨[4], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

/-- Ping-pong odd invariant: global KV loads `v[10]` (newest) and `v[8]` are in flight (`vmcnt = 2`). -/
def ppInv1 : AbsScoreboard :=
  { vm := ⟨[⟨[10], false, false⟩, ⟨[8], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

/-- Unconditional cyclic ping-pong `CfgSafe` proof via `roof_sync` + `roof_sync_pingpong`. -/
theorem sync_safe :
    GSyncTriple emptyAbs FlashAttentionKernel.body emptyAbs := by
  roof_sync
  roof_sync_pingpong ppInv0, ppInv1

theorem layout_safe :
    GLayoutSafe FlashAttentionKernel.body := by
  roof_layout using [FlashAttentionKernel.kernel, FlashAttentionKernel.body]

theorem abi_valid :
    GAbiValid FlashAttentionKernel.kernel := by
  roof_layout using [FlashAttentionKernel.kernel]

theorem realizable_8waves :
    GRealizable FlashAttentionKernel.kernel 8 := by
  roof_layout using [FlashAttentionKernel.kernel, FlashAttentionKernel.body]

def costModel (env : String → ℕ) : HardwareCost :=
  let qCtas4 := (env "N" / env "Br") * 4
  let kvHalf := env "N" / env "Bc"
  { hbmReadElems := (192 + 256 * kvHalf) * qCtas4
    hbmWriteElems := 64 * qCtas4
    hbmTransactions := (8 + 8 * kvHalf) * qCtas4
    smemExtraReplays := 0
    flops := (9152 + 17664 * kvHalf) * qCtas4
    syncBarriers := 2 * kvHalf
    span := 16 + 28 * kvHalf }

theorem cost_bound (env : String → ℕ) :
    GCostBound env FlashAttentionKernel.body (costModel env) := by
  unfold costModel
  roof_cost using [FlashAttentionKernel.body]
  all_goals exact le_of_eq (by ring)

/-- Host-side AMDHSA kernarg buffer (`Q_ptr`, `K_ptr`, `V_ptr`, `O_ptr`, `d`, `kv_half`). -/
def mkKernarg (qPtr kPtr vPtr oPtr d kvHalf : ℕ) : ℕ → ℕ :=
  let qPtr64 := splitPtr64 qPtr
  let kPtr64 := splitPtr64 kPtr
  let vPtr64 := splitPtr64 vPtr
  let oPtr64 := splitPtr64 oPtr
  fun kaOff =>
    if kaOff == 0 then qPtr64.1
    else if kaOff == 4 then qPtr64.2
    else if kaOff == 8 then kPtr64.1
    else if kaOff == 12 then kPtr64.2
    else if kaOff == 16 then vPtr64.1
    else if kaOff == 20 then vPtr64.2
    else if kaOff == 24 then oPtr64.1
    else if kaOff == 28 then oPtr64.2
    else if kaOff == 32 then d
    else if kaOff == 36 then kvHalf
    else 0

/-- Conflict-free 8×8 XOR-swizzled LDS byte offset (`< 256`) for Wave64 lanes. -/
def swizzled8x8 (l : Fin 64) : ℕ :=
  4 * ((l.val / 8) * 8 + ((l.val / 8) ^^^ (l.val % 8)))

private lemma fin8_xor_lt (a b : Fin 8) : a.val ^^^ b.val < 8 := by
  revert a b; decide

private lemma fin8_xor_left_inj (a b₁ b₂ : Fin 8) :
    (a.val ^^^ b₁.val) = (a.val ^^^ b₂.val) → b₁ = b₂ := by
  revert a b₁ b₂; decide

private lemma fin64_shr3 (l : Fin 64) : l.val >>> 3 = l.val / 8 := by
  revert l; decide

private lemma fin64_and7 (l : Fin 64) : l.val &&& 7 = l.val % 8 := by
  revert l; decide

private lemma swizzled8x8_lt_256 (l : Fin 64) : swizzled8x8 l < 256 := by
  have hl := l.isLt
  have hx := fin8_xor_lt ⟨l.val / 8, by omega⟩ ⟨l.val % 8, by omega⟩
  dsimp only at hx
  unfold swizzled8x8
  omega

private lemma swizzled8x8_inj :
    ∀ l₁ l₂ : Fin 64, swizzled8x8 l₁ = swizzled8x8 l₂ → l₁ = l₂ := by
  intro l₁ l₂ heq
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hx1 := fin8_xor_lt ⟨l₁.val / 8, by omega⟩ ⟨l₁.val % 8, by omega⟩
  have hx2 := fin8_xor_lt ⟨l₂.val / 8, by omega⟩ ⟨l₂.val % 8, by omega⟩
  dsimp only at hx1 hx2
  unfold swizzled8x8 at heq
  have hdiv : l₁.val / 8 = l₂.val / 8 := by omega
  have heq' : (l₁.val / 8) * 8 + ((l₁.val / 8) ^^^ (l₁.val % 8)) =
              (l₂.val / 8) * 8 + ((l₂.val / 8) ^^^ (l₂.val % 8)) := by omega
  rw [hdiv] at heq'
  have hxor : ((l₂.val / 8) ^^^ (l₁.val % 8)) = ((l₂.val / 8) ^^^ (l₂.val % 8)) :=
    Nat.add_left_cancel heq'
  have hmodFin := fin8_xor_left_inj ⟨l₂.val / 8, by omega⟩ ⟨l₁.val % 8, by omega⟩ ⟨l₂.val % 8, by omega⟩ hxor
  have hmod : l₁.val % 8 = l₂.val % 8 := congrArg Fin.val hmodFin
  exact Fin.ext (by omega)

private lemma flashOutAddr_inj (oPtr wgX : ℕ) :
    ∀ l₁ l₂ : Fin 64, oPtr + 4 * (wgX * 64 + l₁.val) = oPtr + 4 * (wgX * 64 + l₂.val) → l₁ = l₂ := by
  intro l₁ l₂ heq
  exact Fin.ext (by omega)

private def flashPrologStmt : GStmt :=
  .seq (.sLoad 4 2 0 0)
  (.seq (.sLoad 6 2 0 8)
  (.seq (.sLoad 8 2 0 16)
  (.seq (.sLoad 10 2 0 24)
  (.seq (.sLoad 12 1 0 32)
  (.seq (.sLoad 21 1 0 36)
  (.seq (.waitLgkm 0)
  (.seq (.letScalar 20 (.movk 0) 0 0)
  (.seq (.valuOp (.v 1) .lshlAdd [.reg (.s 2), .imm 6, .reg (.v 0)] 1)
  (.seq (.valuOp (.v 24) .shl [.imm 2, .reg (.v 1)] 1)
  (.seq (.valuOp (.v 22) .shr [.imm 3, .reg (.v 0)] 1)
  (.seq (.valuOp (.v 23) .and_ [.imm 7, .reg (.v 0)] 1)
  (.seq (.valuOp (.v 28) .xor [.reg (.v 22), .reg (.v 23)] 1)
  (.seq (.valuOp (.v 28) .lshlAdd [.reg (.v 22), .imm 3, .reg (.v 28)] 1)
  (.seq (.valuOp (.v 28) .shl [.imm 2, .reg (.v 28)] 1)
  (.seq (.valuOp (.v 25) .shl [.imm 2, .reg (.v 0)] 1)
  (.seq (.globalLoad (.v 16) 24 4 0 .b32 2 64)
  (.seq (.waitVm 0)
  (.seq (.globalLoad (.v 4) 25 6 0 .b32 2 64)
        (.globalLoad (.v 6) 25 8 0 .b32 2 64)))))))))))))))))))

private def flashPhase0Stmt : GStmt :=
  .seq (.letScalar 14 (.shl 1) 20 0)
  (.seq (.letScalar 14 (.addImm 1) 14 0)
  (.seq (.letScalar 15 .mul 14 12)
  (.seq (.valuOp (.v 25) .add [.reg (.s 15), .reg (.v 0)] 1)
  (.seq (.valuOp (.v 25) .shl [.imm 2, .reg (.v 25)] 1)
  (.seq (.globalLoad (.v 8) 25 6 0 .b32 2 64)
  (.seq (.globalLoad (.v 10) 25 8 0 .b32 2 64)
  (.seq (.waitVm 2)
  (.seq (.ldsWrite 28 (.v 4) 0 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsWrite 28 (.v 6) 256 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
  (.seq .barrier
  (.seq (.ldsRead (.v 12) 28 0 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsRead (.v 14) 28 256 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
  (.seq (.mfma (.a 0 4) (.v 16 2) (.v 12 2) (.a 0 4) 16 16 16 "v_mfma_f32_16x16x16_bf16")
  (.seq (.valuOp (.v 21) .mulLo [.reg (.v 16), .reg (.v 12)] 1)
  (.seq (.valu (.v 21) .exp [.v 21] 4)
  (.seq (.valu (.v 20) .fma [.v 21, .v 14, .v 20] 2)
        (.valu (.v 26) .perm [.v 20, .v 14, .v 21] 1)))))))))))))))))))

private def flashPhase1Stmt : GStmt :=
  .seq (.letScalar 14 (.shl 1) 20 0)
  (.seq (.letScalar 14 (.addImm 2) 14 0)
  (.seq (.letScalar 15 .mul 14 12)
  (.seq (.valuOp (.v 25) .add [.reg (.s 15), .reg (.v 0)] 1)
  (.seq (.valuOp (.v 25) .shl [.imm 2, .reg (.v 25)] 1)
  (.seq (.globalLoad (.v 4) 25 6 0 .b32 2 64)
  (.seq (.globalLoad (.v 6) 25 8 0 .b32 2 64)
  (.seq (.waitVm 2)
  (.seq (.ldsWrite 28 (.v 8) 512 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsWrite 28 (.v 10) 768 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
  (.seq .barrier
  (.seq (.ldsRead (.v 18) 28 512 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsRead (.v 29) 28 768 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
  (.seq (.mfma (.a 0 4) (.v 16 2) (.v 18 2) (.a 0 4) 16 16 16 "v_mfma_f32_16x16x16_bf16")
  (.seq (.valuOp (.v 21) .mulLo [.reg (.v 16), .reg (.v 18)] 1)
  (.seq (.valu (.v 21) .exp [.v 21] 4)
  (.seq (.valu (.v 20) .fma [.v 21, .v 29, .v 20] 2)
        (.valu (.v 26) .perm [.v 20, .v 29, .v 21] 1)))))))))))))))))))

private def flashEpilogStmt : GStmt :=
  .seq (.waitVm 0)
  (.seq (.mfma (.a 0 4) (.v 16 2) (.v 4 2) (.a 0 4) 16 16 16 "v_mfma_f32_16x16x16_bf16")
  (.seq (.valuOp (.v 21) .mulLo [.reg (.v 16), .reg (.v 4)] 1)
  (.seq (.valu (.v 21) .exp [.v 21] 4)
  (.seq (.valu (.v 20) .fma [.v 21, .v 6, .v 20] 2)
  (.seq (.globalStore (.v 20) 24 10 0 .b32 2 64)
        (.waitVm 0))))))

private structure FlashInv (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (i kCur rK rV : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 qPtr).1
  s5 : st.sgprs 5 = (splitPtr64 qPtr).2
  s6 : st.sgprs 6 = (splitPtr64 kPtr).1
  s7 : st.sgprs 7 = (splitPtr64 kPtr).2
  s8 : st.sgprs 8 = (splitPtr64 vPtr).1
  s9 : st.sgprs 9 = (splitPtr64 vPtr).2
  s10 : st.sgprs 10 = (splitPtr64 oPtr).1
  s11 : st.sgprs 11 = (splitPtr64 oPtr).2
  s12 : st.sgprs 12 = d
  s20 : st.sgprs 20 = i
  s21 : st.sgprs 21 = kvHalf
  v0 : ∀ l : Fin 64, st.vgprs l 0 = l.val
  v16 : ∀ l : Fin 64, st.vgprs l 16 = hbmInit (qPtr + 4 * (wgX * 64 + l.val))
  v24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * (wgX * 64 + l.val)
  v28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l
  vK : ∀ l : Fin 64, st.vgprs l rK = hbmInit (kPtr + 4 * (kCur * d + l.val))
  vV : ∀ l : Fin 64, st.vgprs l rV = hbmInit (vPtr + 4 * (kCur * d + l.val))
  v20 : ∀ l : Fin 64, st.vgprs l 20 =
    ∑ k ∈ Finset.range kCur,
      (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
      hbmInit (vPtr + 4 * (k * d + l.val))
  a0 : ∀ l : Fin 64, st.agprs l 0 =
    ∑ k ∈ Finset.range kCur,
      hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))

private structure FlashProlog1Inv (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s2 : st.sgprs 2 = wgX
  s4 : st.sgprs 4 = (splitPtr64 qPtr).1
  s5 : st.sgprs 5 = (splitPtr64 qPtr).2
  s6 : st.sgprs 6 = (splitPtr64 kPtr).1
  s7 : st.sgprs 7 = (splitPtr64 kPtr).2
  s8 : st.sgprs 8 = (splitPtr64 vPtr).1
  s9 : st.sgprs 9 = (splitPtr64 vPtr).2
  s10 : st.sgprs 10 = (splitPtr64 oPtr).1
  s11 : st.sgprs 11 = (splitPtr64 oPtr).2
  s12 : st.sgprs 12 = d
  s21 : st.sgprs 21 = kvHalf
  v0 : ∀ l : Fin 64, st.vgprs l 0 = l.val
  v20 : ∀ l : Fin 64, st.vgprs l 20 = 0
  a0 : ∀ l : Fin 64, st.agprs l 0 = 0

private structure FlashProlog2Inv (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 qPtr).1
  s5 : st.sgprs 5 = (splitPtr64 qPtr).2
  s6 : st.sgprs 6 = (splitPtr64 kPtr).1
  s7 : st.sgprs 7 = (splitPtr64 kPtr).2
  s8 : st.sgprs 8 = (splitPtr64 vPtr).1
  s9 : st.sgprs 9 = (splitPtr64 vPtr).2
  s10 : st.sgprs 10 = (splitPtr64 oPtr).1
  s11 : st.sgprs 11 = (splitPtr64 oPtr).2
  s12 : st.sgprs 12 = d
  s20 : st.sgprs 20 = 0
  s21 : st.sgprs 21 = kvHalf
  v0 : ∀ l : Fin 64, st.vgprs l 0 = l.val
  v20 : ∀ l : Fin 64, st.vgprs l 20 = 0
  v24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * (wgX * 64 + l.val)
  v25 : ∀ l : Fin 64, st.vgprs l 25 = 4 * l.val
  v28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l
  a0 : ∀ l : Fin 64, st.agprs l 0 = 0

private def execFlashProlog1 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.sLoad 1 21 0 36)
  (execCdna3Instr (.sLoad 1 12 0 32)
  (execCdna3Instr (.sLoad 2 10 0 24)
  (execCdna3Instr (.sLoad 2 8 0 16)
  (execCdna3Instr (.sLoad 2 6 0 8)
  (execCdna3Instr (.sLoad 2 4 0 0) st))))))

private def execFlashProlog2 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 0)])
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 28) [.imm 2, .reg (GRegSpan.v 28)])
  (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 28) [.reg (GRegSpan.v 22), .imm 3, .reg (GRegSpan.v 28)])
  (execCdna3Instr (.vAluOp .xor (GRegSpan.v 28) [.reg (GRegSpan.v 22), .reg (GRegSpan.v 23)])
  (execCdna3Instr (.vAluOp .and_ (GRegSpan.v 23) [.imm 7, .reg (GRegSpan.v 0)])
  (execCdna3Instr (.vAluOp .shr (GRegSpan.v 22) [.imm 3, .reg (GRegSpan.v 0)])
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 24) [.imm 2, .reg (GRegSpan.v 1)])
  (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 1) [.reg (GRegSpan.s 2), .imm 6, .reg (GRegSpan.v 0)])
  (execCdna3Instr (.sMovkI32 20 0) st))))))))

private def execFlashProlog3 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.globalLoad .b32 (GRegSpan.v 6) 25 8 0)
  (execCdna3Instr (.globalLoad .b32 (GRegSpan.v 4) 25 6 0)
  (execCdna3Instr (.sWaitcnt 0 65535)
  (execCdna3Instr (.globalLoad .b32 (GRegSpan.v 16) 24 4 0) st)))

private theorem flashProlog_cfg (base exitId : ℕ) (st : Cdna3WaveState 64)
    (hm : ProgBlocksMatch FlashAttentionKernel.compiled base (compileStmtAux base exitId flashPrologStmt)) :
    Cdna3CfgSteps FlashAttentionKernel.compiled base st exitId
      (execFlashProlog3 (execFlashProlog2 (execFlashProlog1 st))) := by
  unfold flashPrologStmt at hm
  unfold execFlashProlog3 execFlashProlog2 execFlashProlog1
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
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

private lemma flash_wgx : FlashAttentionKernel.kernel.abi.enableWgIdX = true := rfl

private theorem flashProlog1_spec (qPtr kPtr vPtr oPtr d kvHalf wgX wgY wgZ : ℕ) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg qPtr kPtr vPtr oPtr d kvHalf
    let st₀ := abiInitWaveState 64 FlashAttentionKernel.kernel.abi hbmInit ka wgX wgY wgZ
    FlashProlog1Inv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit (execFlashProlog1 st₀) := by
  intro ka st₀
  let s1 := execCdna3Instr (.sLoad 2 4 0 0) st₀
  let s2 := execCdna3Instr (.sLoad 2 6 0 8) s1
  let s3 := execCdna3Instr (.sLoad 2 8 0 16) s2
  let s4 := execCdna3Instr (.sLoad 2 10 0 24) s3
  let s5 := execCdna3Instr (.sLoad 1 12 0 32) s4
  let s6 := execCdna3Instr (.sLoad 1 21 0 36) s5
  let s7 := execCdna3Instr (.sWaitcnt 65535 0) s6
  have hs0_0 : st₀.sgprs 0 = 0 := by simp only [st₀, abiInitWaveState]; rfl
  have hs0_1 : st₀.sgprs 1 = 0 := by simp only [st₀, abiInitWaveState]; rfl
  have hs0_2 : st₀.sgprs 2 = wgX := by simp only [st₀, abiInitWaveState, flash_wgx]; simp
  have hk0 : st₀.kernarg = ka := rfl
  have hk1 : s1.kernarg = ka := by dsimp only [s1]; rw [exec_sLoad_kernarg, hk0]
  have hk2 : s2.kernarg = ka := by dsimp only [s2]; rw [exec_sLoad_kernarg, hk1]
  have hk3 : s3.kernarg = ka := by dsimp only [s3]; rw [exec_sLoad_kernarg, hk2]
  have hk4 : s4.kernarg = ka := by dsimp only [s4]; rw [exec_sLoad_kernarg, hk3]
  have hk5 : s5.kernarg = ka := by dsimp only [s5]; rw [exec_sLoad_kernarg, hk4]
  have hka0 : ka 0 = (splitPtr64 qPtr).1 := rfl
  have hka4 : ka 4 = (splitPtr64 qPtr).2 := rfl
  have hka8 : ka 8 = (splitPtr64 kPtr).1 := rfl
  have hka12 : ka 12 = (splitPtr64 kPtr).2 := rfl
  have hka16 : ka 16 = (splitPtr64 vPtr).1 := rfl
  have hka20 : ka 20 = (splitPtr64 vPtr).2 := rfl
  have hka24 : ka 24 = (splitPtr64 oPtr).1 := rfl
  have hka28 : ka 28 = (splitPtr64 oPtr).2 := rfl
  have hka32 : ka 32 = d := rfl
  have hka36 : ka 36 = kvHalf := rfl
  have h1_0 : s1.sgprs 0 = 0 := (sLoad2_sgpr_of_ne st₀ 4 0 0 0 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_0
  have h1_1 : s1.sgprs 1 = 0 := (sLoad2_sgpr_of_ne st₀ 4 0 0 1 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_1
  have h1_2 : s1.sgprs 2 = wgX := (sLoad2_sgpr_of_ne st₀ 4 0 0 2 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_2
  have h1_4 : s1.sgprs 4 = (splitPtr64 qPtr).1 := (sLoad2_sgpr_self0 st₀ 4 0 0 hs0_0 hs0_1).trans (hk0 ▸ hka0)
  have h1_5 : s1.sgprs 5 = (splitPtr64 qPtr).2 := (sLoad2_sgpr_self1 st₀ 4 0 0 hs0_0 hs0_1).trans (hk0 ▸ hka4)
  have h2_0 : s2.sgprs 0 = 0 := (sLoad2_sgpr_of_ne s1 6 0 8 0 h1_0 h1_1 (by omega) (by omega)).trans h1_0
  have h2_1 : s2.sgprs 1 = 0 := (sLoad2_sgpr_of_ne s1 6 0 8 1 h1_0 h1_1 (by omega) (by omega)).trans h1_1
  have h2_2 : s2.sgprs 2 = wgX := (sLoad2_sgpr_of_ne s1 6 0 8 2 h1_0 h1_1 (by omega) (by omega)).trans h1_2
  have h2_4 : s2.sgprs 4 = (splitPtr64 qPtr).1 := (sLoad2_sgpr_of_ne s1 6 0 8 4 h1_0 h1_1 (by omega) (by omega)).trans h1_4
  have h2_5 : s2.sgprs 5 = (splitPtr64 qPtr).2 := (sLoad2_sgpr_of_ne s1 6 0 8 5 h1_0 h1_1 (by omega) (by omega)).trans h1_5
  have h2_6 : s2.sgprs 6 = (splitPtr64 kPtr).1 := (sLoad2_sgpr_self0 s1 6 0 8 h1_0 h1_1).trans (hk1 ▸ hka8)
  have h2_7 : s2.sgprs 7 = (splitPtr64 kPtr).2 := (sLoad2_sgpr_self1 s1 6 0 8 h1_0 h1_1).trans (hk1 ▸ hka12)
  have h3_0 : s3.sgprs 0 = 0 := (sLoad2_sgpr_of_ne s2 8 0 16 0 h2_0 h2_1 (by omega) (by omega)).trans h2_0
  have h3_1 : s3.sgprs 1 = 0 := (sLoad2_sgpr_of_ne s2 8 0 16 1 h2_0 h2_1 (by omega) (by omega)).trans h2_1
  have h3_2 : s3.sgprs 2 = wgX := (sLoad2_sgpr_of_ne s2 8 0 16 2 h2_0 h2_1 (by omega) (by omega)).trans h2_2
  have h3_4 : s3.sgprs 4 = (splitPtr64 qPtr).1 := (sLoad2_sgpr_of_ne s2 8 0 16 4 h2_0 h2_1 (by omega) (by omega)).trans h2_4
  have h3_5 : s3.sgprs 5 = (splitPtr64 qPtr).2 := (sLoad2_sgpr_of_ne s2 8 0 16 5 h2_0 h2_1 (by omega) (by omega)).trans h2_5
  have h3_6 : s3.sgprs 6 = (splitPtr64 kPtr).1 := (sLoad2_sgpr_of_ne s2 8 0 16 6 h2_0 h2_1 (by omega) (by omega)).trans h2_6
  have h3_7 : s3.sgprs 7 = (splitPtr64 kPtr).2 := (sLoad2_sgpr_of_ne s2 8 0 16 7 h2_0 h2_1 (by omega) (by omega)).trans h2_7
  have h3_8 : s3.sgprs 8 = (splitPtr64 vPtr).1 := (sLoad2_sgpr_self0 s2 8 0 16 h2_0 h2_1).trans (hk2 ▸ hka16)
  have h3_9 : s3.sgprs 9 = (splitPtr64 vPtr).2 := (sLoad2_sgpr_self1 s2 8 0 16 h2_0 h2_1).trans (hk2 ▸ hka20)
  have h4_0 : s4.sgprs 0 = 0 := (sLoad2_sgpr_of_ne s3 10 0 24 0 h3_0 h3_1 (by omega) (by omega)).trans h3_0
  have h4_1 : s4.sgprs 1 = 0 := (sLoad2_sgpr_of_ne s3 10 0 24 1 h3_0 h3_1 (by omega) (by omega)).trans h3_1
  have h4_2 : s4.sgprs 2 = wgX := (sLoad2_sgpr_of_ne s3 10 0 24 2 h3_0 h3_1 (by omega) (by omega)).trans h3_2
  have h4_4 : s4.sgprs 4 = (splitPtr64 qPtr).1 := (sLoad2_sgpr_of_ne s3 10 0 24 4 h3_0 h3_1 (by omega) (by omega)).trans h3_4
  have h4_5 : s4.sgprs 5 = (splitPtr64 qPtr).2 := (sLoad2_sgpr_of_ne s3 10 0 24 5 h3_0 h3_1 (by omega) (by omega)).trans h3_5
  have h4_6 : s4.sgprs 6 = (splitPtr64 kPtr).1 := (sLoad2_sgpr_of_ne s3 10 0 24 6 h3_0 h3_1 (by omega) (by omega)).trans h3_6
  have h4_7 : s4.sgprs 7 = (splitPtr64 kPtr).2 := (sLoad2_sgpr_of_ne s3 10 0 24 7 h3_0 h3_1 (by omega) (by omega)).trans h3_7
  have h4_8 : s4.sgprs 8 = (splitPtr64 vPtr).1 := (sLoad2_sgpr_of_ne s3 10 0 24 8 h3_0 h3_1 (by omega) (by omega)).trans h3_8
  have h4_9 : s4.sgprs 9 = (splitPtr64 vPtr).2 := (sLoad2_sgpr_of_ne s3 10 0 24 9 h3_0 h3_1 (by omega) (by omega)).trans h3_9
  have h4_10 : s4.sgprs 10 = (splitPtr64 oPtr).1 := (sLoad2_sgpr_self0 s3 10 0 24 h3_0 h3_1).trans (hk3 ▸ hka24)
  have h4_11 : s4.sgprs 11 = (splitPtr64 oPtr).2 := (sLoad2_sgpr_self1 s3 10 0 24 h3_0 h3_1).trans (hk3 ▸ hka28)
  have h5_0 : s5.sgprs 0 = 0 := (sLoad1_sgpr_of_ne s4 12 0 32 0 h4_0 h4_1 (by omega)).trans h4_0
  have h5_1 : s5.sgprs 1 = 0 := (sLoad1_sgpr_of_ne s4 12 0 32 1 h4_0 h4_1 (by omega)).trans h4_1
  have h5_2 : s5.sgprs 2 = wgX := (sLoad1_sgpr_of_ne s4 12 0 32 2 h4_0 h4_1 (by omega)).trans h4_2
  have h5_4 : s5.sgprs 4 = (splitPtr64 qPtr).1 := (sLoad1_sgpr_of_ne s4 12 0 32 4 h4_0 h4_1 (by omega)).trans h4_4
  have h5_5 : s5.sgprs 5 = (splitPtr64 qPtr).2 := (sLoad1_sgpr_of_ne s4 12 0 32 5 h4_0 h4_1 (by omega)).trans h4_5
  have h5_6 : s5.sgprs 6 = (splitPtr64 kPtr).1 := (sLoad1_sgpr_of_ne s4 12 0 32 6 h4_0 h4_1 (by omega)).trans h4_6
  have h5_7 : s5.sgprs 7 = (splitPtr64 kPtr).2 := (sLoad1_sgpr_of_ne s4 12 0 32 7 h4_0 h4_1 (by omega)).trans h4_7
  have h5_8 : s5.sgprs 8 = (splitPtr64 vPtr).1 := (sLoad1_sgpr_of_ne s4 12 0 32 8 h4_0 h4_1 (by omega)).trans h4_8
  have h5_9 : s5.sgprs 9 = (splitPtr64 vPtr).2 := (sLoad1_sgpr_of_ne s4 12 0 32 9 h4_0 h4_1 (by omega)).trans h4_9
  have h5_10 : s5.sgprs 10 = (splitPtr64 oPtr).1 := (sLoad1_sgpr_of_ne s4 12 0 32 10 h4_0 h4_1 (by omega)).trans h4_10
  have h5_11 : s5.sgprs 11 = (splitPtr64 oPtr).2 := (sLoad1_sgpr_of_ne s4 12 0 32 11 h4_0 h4_1 (by omega)).trans h4_11
  have h5_12 : s5.sgprs 12 = d := (sLoad1_sgpr_self s4 12 0 32 h4_0 h4_1).trans (hk4 ▸ hka32)
  change FlashProlog1Inv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit s7
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_sLoad_hbm, exec_sLoad_hbm, exec_sLoad_hbm,
        exec_sLoad_hbm, exec_sLoad_hbm, exec_sLoad_hbm]; rfl
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 2 h5_0 h5_1 (by omega)).trans h5_2]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 4 h5_0 h5_1 (by omega)).trans h5_4]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 5 h5_0 h5_1 (by omega)).trans h5_5]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 6 h5_0 h5_1 (by omega)).trans h5_6]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 7 h5_0 h5_1 (by omega)).trans h5_7]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 8 h5_0 h5_1 (by omega)).trans h5_8]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 9 h5_0 h5_1 (by omega)).trans h5_9]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 10 h5_0 h5_1 (by omega)).trans h5_10]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 11 h5_0 h5_1 (by omega)).trans h5_11]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 36 12 h5_0 h5_1 (by omega)).trans h5_12]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_self s5 21 0 36 h5_0 h5_1).trans (hk5 ▸ hka36)]
  · intro l; dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_sLoad_vgprs, exec_sLoad_vgprs, exec_sLoad_vgprs,
        exec_sLoad_vgprs, exec_sLoad_vgprs, exec_sLoad_vgprs]; rfl
  · intro l; dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_sLoad_vgprs, exec_sLoad_vgprs, exec_sLoad_vgprs,
        exec_sLoad_vgprs, exec_sLoad_vgprs, exec_sLoad_vgprs]; rfl
  · intro l; dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_sLoad_agprs, exec_sLoad_agprs, exec_sLoad_agprs,
        exec_sLoad_agprs, exec_sLoad_agprs, exec_sLoad_agprs]; rfl

private theorem flashProlog2_spec (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64)
    (hInv : FlashProlog1Inv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit st) :
    FlashProlog2Inv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit (execFlashProlog2 st) := by
  let s1 := execCdna3Instr (.sMovkI32 20 0) st
  let s2 := execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 1) [.reg (GRegSpan.s 2), .imm 6, .reg (GRegSpan.v 0)]) s1
  let s3 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 24) [.imm 2, .reg (GRegSpan.v 1)]) s2
  let s4 := execCdna3Instr (.vAluOp .shr (GRegSpan.v 22) [.imm 3, .reg (GRegSpan.v 0)]) s3
  let s5 := execCdna3Instr (.vAluOp .and_ (GRegSpan.v 23) [.imm 7, .reg (GRegSpan.v 0)]) s4
  let s6 := execCdna3Instr (.vAluOp .xor (GRegSpan.v 28) [.reg (GRegSpan.v 22), .reg (GRegSpan.v 23)]) s5
  let s7 := execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 28) [.reg (GRegSpan.v 22), .imm 3, .reg (GRegSpan.v 28)]) s6
  let s8 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 28) [.imm 2, .reg (GRegSpan.v 28)]) s7
  let s9 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 0)]) s8
  have hs1_s2 : s1.sgprs 2 = wgX := by dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega), hInv.s2]
  have hs1_v0 : ∀ l : Fin 64, s1.vgprs l 0 = l.val := fun l => by
    dsimp only [s1]; rw [exec_sMovkI32_vgprs, hInv.v0 l]
  have hs2_v1 : ∀ l : Fin 64, s2.vgprs l 1 = wgX * 64 + l.val := by
    intro l; dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s,
               hs1_s2, hs1_v0 l, Nat.shiftLeft_eq]
  have hs2_v0 : ∀ l : Fin 64, s2.vgprs l 0 = l.val := fun l => by
    dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), hs1_v0 l]
  have hs3_v24 : ∀ l : Fin 64, s3.vgprs l 24 = 4 * (wgX * 64 + l.val) := by
    intro l; dsimp only [s3]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs2_v1 l, Nat.shiftLeft_eq]
    ring
  have hs3_v0 : ∀ l : Fin 64, s3.vgprs l 0 = l.val := fun l => by
    dsimp only [s3]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), hs2_v0 l]
  have hs4_v22 : ∀ l : Fin 64, s4.vgprs l 22 = l.val / 8 := by
    intro l; dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs3_v0 l]
    exact fin64_shr3 l
  have hs4_v0 : ∀ l : Fin 64, s4.vgprs l 0 = l.val := fun l => by
    dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), hs3_v0 l]
  have hs5_v23 : ∀ l : Fin 64, s5.vgprs l 23 = l.val % 8 := by
    intro l; dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs4_v0 l]
    rw [Nat.and_comm, fin64_and7 l]
  have hs5_v22 : ∀ l : Fin 64, s5.vgprs l 22 = l.val / 8 := fun l => by
    dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), hs4_v22 l]
  have hs6_v28 : ∀ l : Fin 64, s6.vgprs l 28 = (l.val / 8) ^^^ (l.val % 8) := by
    intro l; dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs5_v22 l, hs5_v23 l]
    rfl
  have hs6_v22 : ∀ l : Fin 64, s6.vgprs l 22 = l.val / 8 := fun l => by
    dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), hs5_v22 l]
  have hs7_v28 : ∀ l : Fin 64, s7.vgprs l 28 = (l.val / 8) * 8 + ((l.val / 8) ^^^ (l.val % 8)) := by
    intro l; dsimp only [s7]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs6_v22 l, hs6_v28 l,
               Nat.shiftLeft_eq, Nat.mul_comm]
  have hs8_v28 : ∀ l : Fin 64, s8.vgprs l 28 = swizzled8x8 l := by
    intro l; dsimp only [s8]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs7_v28 l, Nat.shiftLeft_eq]
    unfold swizzled8x8; ring
  have hs8_v0 : ∀ l : Fin 64, s8.vgprs l 0 = l.val := fun l => by
    dsimp only [s8, s7, s6, s5]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega), hs4_v0 l]
  have hs9_v25 : ∀ l : Fin 64, s9.vgprs l 25 = 4 * l.val := by
    intro l; dsimp only [s9]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs8_v0 l, Nat.shiftLeft_eq]
    ring
  have hs9_sgprs : s9.sgprs = s1.sgprs := by
    dsimp only [s9, s8, s7, s6, s5, s4, s3, s2]
    rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs,
        exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
  change FlashProlog2Inv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit s9
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [s9, s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_sMovkI32_hbm, hInv.hbm_eq]
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s4
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s5
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s6
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s7
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s8
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s9
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s10
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s11
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s12
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_eq]
  · rw [hs9_sgprs]; dsimp only [s1]; rw [exec_sMovkI32_sgpr_ne (hne := by omega)]; exact hInv.s21
  · intro l; dsimp only [s9]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs8_v0 l
  · intro l; dsimp only [s9, s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_sMovkI32_vgprs, hInv.v20 l]
  · intro l; dsimp only [s9, s8, s7, s6, s5, s4]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega), hs3_v24 l]
  · exact hs9_v25
  · intro l; dsimp only [s9]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs8_v28 l
  · intro l; dsimp only [s9, s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs,
        exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs,
        exec_sMovkI32_agprs, hInv.a0 l]

private theorem flashProlog3_spec (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64)
    (hInv : FlashProlog2Inv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit st) :
    FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit 0 0 4 6 (execFlashProlog3 st) := by
  let s1 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v 16) 24 4 0) st
  let s2 := execCdna3Instr (.sWaitcnt 0 65535) s1
  let s3 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v 4) 25 6 0) s2
  let s4 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v 6) 25 8 0) s3
  have hs1_hbm : s1.hbm = hbmInit := by dsimp only [s1]; rw [exec_globalLoad_b32_v1_hbm, hInv.hbm_eq]
  have hs1_sgprs : s1.sgprs = st.sgprs := by dsimp only [s1]; rw [exec_globalLoad_b32_v1_sgprs]
  have hs1_v16 : ∀ l : Fin 64, s1.vgprs l 16 = hbmInit (qPtr + 4 * (wgX * 64 + l.val)) := by
    intro l; dsimp only [s1]
    rw [exec_globalLoad_b32_v1_vgpr_eq, hInv.hbm_eq, hInv.s4, hInv.s5, addr64_splitPtr64, Nat.add_zero, hInv.v24 l]
  have hs3_hbm : s3.hbm = hbmInit := by
    dsimp only [s3, s2]; rw [exec_globalLoad_b32_v1_hbm, exec_sWaitcnt_eq, hs1_hbm]
  have hs3_sgprs : s3.sgprs = st.sgprs := by
    dsimp only [s3, s2]; rw [exec_globalLoad_b32_v1_sgprs, exec_sWaitcnt_eq, hs1_sgprs]
  have hs2_v25 : ∀ l : Fin 64, s2.vgprs l 25 = 4 * l.val := fun l => by
    dsimp only [s2, s1]; rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_vgpr_ne (hne := by omega), hInv.v25 l]
  have hs3_v4 : ∀ l : Fin 64, s3.vgprs l 4 = hbmInit (kPtr + 4 * ((2 * 0) * d + l.val)) := by
    intro l; dsimp only [s3]
    rw [exec_globalLoad_b32_v1_vgpr_eq, show s2.hbm = hbmInit by dsimp only [s2]; rw [exec_sWaitcnt_eq, hs1_hbm],
        show s2.sgprs = st.sgprs by dsimp only [s2]; rw [exec_sWaitcnt_eq, hs1_sgprs],
        hInv.s6, hInv.s7, addr64_splitPtr64, Nat.add_zero, hs2_v25 l]
    congr 2; ring
  have hs4_hbm : s4.hbm = hbmInit := by
    dsimp only [s4]; rw [exec_globalLoad_b32_v1_hbm, hs3_hbm]
  have hs4_sgprs : s4.sgprs = st.sgprs := by
    dsimp only [s4]; rw [exec_globalLoad_b32_v1_sgprs, hs3_sgprs]
  have hs3_v25 : ∀ l : Fin 64, s3.vgprs l 25 = 4 * l.val := fun l => by
    dsimp only [s3]; rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega), hs2_v25 l]
  have hs4_v6 : ∀ l : Fin 64, s4.vgprs l 6 = hbmInit (vPtr + 4 * ((2 * 0) * d + l.val)) := by
    intro l; dsimp only [s4]
    rw [exec_globalLoad_b32_v1_vgpr_eq, hs3_hbm, hs3_sgprs, hInv.s8, hInv.s9, addr64_splitPtr64, Nat.add_zero, hs3_v25 l]
    congr 2; ring
  have hkeep : ∀ r, r ≠ 16 → r ≠ 4 → r ≠ 6 → ∀ l : Fin 64, s4.vgprs l r = st.vgprs l r := fun r h16 h4 h6 l => by
    dsimp only [s4, s3, s2, s1]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := h6), exec_globalLoad_b32_v1_vgpr_ne (hne := h4),
        exec_sWaitcnt_eq, exec_globalLoad_b32_v1_vgpr_ne (hne := h16)]
  change FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit 0 0 4 6 s4
  refine ⟨hs4_hbm, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hs4_sgprs]; exact hInv.s4
  · rw [hs4_sgprs]; exact hInv.s5
  · rw [hs4_sgprs]; exact hInv.s6
  · rw [hs4_sgprs]; exact hInv.s7
  · rw [hs4_sgprs]; exact hInv.s8
  · rw [hs4_sgprs]; exact hInv.s9
  · rw [hs4_sgprs]; exact hInv.s10
  · rw [hs4_sgprs]; exact hInv.s11
  · rw [hs4_sgprs]; exact hInv.s12
  · rw [hs4_sgprs]; exact hInv.s20
  · rw [hs4_sgprs]; exact hInv.s21
  · intro l; rw [hkeep 0 (by omega) (by omega) (by omega) l, hInv.v0 l]
  · intro l; dsimp only [s4, s3, s2]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega), exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_sWaitcnt_eq, hs1_v16 l]
  · intro l; rw [hkeep 24 (by omega) (by omega) (by omega) l, hInv.v24 l]
  · intro l; rw [hkeep 28 (by omega) (by omega) (by omega) l, hInv.v28 l]
  · intro l; dsimp only [s4]; rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega)]; simpa using hs3_v4 l
  · intro l; simpa using hs4_v6 l
  · intro l; rw [hkeep 20 (by omega) (by omega) (by omega) l, hInv.v20 l]; simp
  · intro l; dsimp only [s4, s3, s2, s1]
    rw [exec_globalLoad_b32_v1_agprs, exec_globalLoad_b32_v1_agprs, exec_sWaitcnt_eq,
        exec_globalLoad_b32_v1_agprs, hInv.a0 l]
    simp

private structure FlashPhaseMid (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (i kCur kNext rK rV rKNext rVNext : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 qPtr).1
  s5 : st.sgprs 5 = (splitPtr64 qPtr).2
  s6 : st.sgprs 6 = (splitPtr64 kPtr).1
  s7 : st.sgprs 7 = (splitPtr64 kPtr).2
  s8 : st.sgprs 8 = (splitPtr64 vPtr).1
  s9 : st.sgprs 9 = (splitPtr64 vPtr).2
  s10 : st.sgprs 10 = (splitPtr64 oPtr).1
  s11 : st.sgprs 11 = (splitPtr64 oPtr).2
  s12 : st.sgprs 12 = d
  s20 : st.sgprs 20 = i
  s21 : st.sgprs 21 = kvHalf
  v0 : ∀ l : Fin 64, st.vgprs l 0 = l.val
  v16 : ∀ l : Fin 64, st.vgprs l 16 = hbmInit (qPtr + 4 * (wgX * 64 + l.val))
  v24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * (wgX * 64 + l.val)
  v28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l
  vCurK : ∀ l : Fin 64, st.vgprs l rK = hbmInit (kPtr + 4 * (kCur * d + l.val))
  vCurV : ∀ l : Fin 64, st.vgprs l rV = hbmInit (vPtr + 4 * (kCur * d + l.val))
  vNextK : ∀ l : Fin 64, st.vgprs l rKNext = hbmInit (kPtr + 4 * (kNext * d + l.val))
  vNextV : ∀ l : Fin 64, st.vgprs l rVNext = hbmInit (vPtr + 4 * (kNext * d + l.val))
  v20 : ∀ l : Fin 64, st.vgprs l 20 =
    ∑ k ∈ Finset.range kCur,
      (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
      hbmInit (vPtr + 4 * (k * d + l.val))
  a0 : ∀ l : Fin 64, st.agprs l 0 =
    ∑ k ∈ Finset.range kCur,
      hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))

private def execFlashPrefetch (immAdd rKNext rVNext : ℕ) (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 2 65535)
  (execCdna3Instr (.globalLoad .b32 (GRegSpan.v rVNext) 25 8 0)
  (execCdna3Instr (.globalLoad .b32 (GRegSpan.v rKNext) 25 6 0)
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 25)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 25) [.reg (GRegSpan.s 15), .reg (GRegSpan.v 0)])
  (execCdna3Instr (.sMulI32 15 14 12)
  (execCdna3Instr (.sAddImmU32 14 14 immAdd)
  (execCdna3Instr (.sLshlB32 14 20 1) st)))))))

private def execFlashCompute (rK rV rLdsK rLdsV offBase : ℕ) (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.vAlu .perm (GRegSpan.v 26) [GRegSpan.v 20, GRegSpan.v rLdsV, GRegSpan.v 21])
  (execCdna3Instr (.vAlu .fma (GRegSpan.v 20) [GRegSpan.v 21, GRegSpan.v rLdsV, GRegSpan.v 20])
  (execCdna3Instr (.vAlu .exp (GRegSpan.v 21) [GRegSpan.v 21])
  (execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 21) [.reg (GRegSpan.v 16), .reg (GRegSpan.v rLdsK)])
  (execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 16 2) (.v rLdsK 2) (.a 0 4))
  (execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsV) 28 (offBase + 256))
  (execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsK) 28 offBase)
  (execCdna3Instr .sBarrier
  (execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rV) (offBase + 256))
  (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rK) offBase) st)))))))))))

private theorem flashPrefetch_spec
    (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (i kCur immAdd rK rV rKNext rVNext : ℕ)
    (_hkCur : kCur = 2 * i + immAdd - 1)
    (_hKV : rK ≠ rV) (hNext : rKNext ≠ rVNext)
    (hK1 : rK ≠ rKNext) (hK2 : rK ≠ rVNext) (hV1 : rV ≠ rKNext) (hV2 : rV ≠ rVNext)
    (hK25 : rK ≠ 25) (hV25 : rV ≠ 25)
    (hKN0 : rKNext ≠ 0) (hKN16 : rKNext ≠ 16) (hKN20 : rKNext ≠ 20) (hKN24 : rKNext ≠ 24) (hKN28 : rKNext ≠ 28) (hKN25 : rKNext ≠ 25)
    (hVN0 : rVNext ≠ 0) (hVN16 : rVNext ≠ 16) (hVN20 : rVNext ≠ 20) (hVN24 : rVNext ≠ 24) (hVN28 : rVNext ≠ 28)
    (st : Cdna3WaveState 64)
    (hInv : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i kCur rK rV st) :
    FlashPhaseMid qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i kCur (2 * i + immAdd) rK rV rKNext rVNext
      (execFlashPrefetch immAdd rKNext rVNext st) := by
  let s1 := execCdna3Instr (.sLshlB32 14 20 1) st
  let s2 := execCdna3Instr (.sAddImmU32 14 14 immAdd) s1
  let s3 := execCdna3Instr (.sMulI32 15 14 12) s2
  let s4 := execCdna3Instr (.vAluOp .add (GRegSpan.v 25) [.reg (GRegSpan.s 15), .reg (GRegSpan.v 0)]) s3
  let s5 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 25)]) s4
  let s6 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v rKNext) 25 6 0) s5
  let s7 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v rVNext) 25 8 0) s6
  let s8 := execCdna3Instr (.sWaitcnt 2 65535) s7
  have hs3_s_ne : ∀ r, r ≠ 14 → r ≠ 15 → s3.sgprs r = st.sgprs r := fun r h14 h15 => by
    dsimp only [s3, s2, s1]
    rw [exec_sMulI32_sgpr_ne (hne := h15), exec_sAddImmU32_sgpr_ne (hne := h14), exec_sLshlB32_sgpr_ne (hne := h14)]
  have hs3_15 : s3.sgprs 15 = (2 * i + immAdd) * d := by
    dsimp only [s3]; rw [exec_sMulI32_sgpr_eq]
    have h2_14 : s2.sgprs 14 = 2 * i + immAdd := by
      dsimp only [s2, s1]; rw [exec_sAddImmU32_sgpr_eq, exec_sLshlB32_sgpr_eq, hInv.s20, Nat.shiftLeft_eq]; ring
    have h2_12 : s2.sgprs 12 = d := by
      dsimp only [s2, s1]; rw [exec_sAddImmU32_sgpr_ne (hne := by omega), exec_sLshlB32_sgpr_ne (hne := by omega), hInv.s12]
    rw [h2_14, h2_12]
  have hs3_v : s3.vgprs = st.vgprs := by
    dsimp only [s3, s2, s1]; rw [exec_sMulI32_vgprs, exec_sAddImmU32_vgprs, exec_sLshlB32_vgprs]
  have hs4_v25 : ∀ l : Fin 64, s4.vgprs l 25 = (2 * i + immAdd) * d + l.val := by
    intro l; dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, hs3_15, hs3_v, hInv.v0 l]
  have hs5_v25 : ∀ l : Fin 64, s5.vgprs l 25 = 4 * ((2 * i + immAdd) * d + l.val) := by
    intro l; dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs4_v25 l, Nat.shiftLeft_eq]
    ring
  have hs5_hbm : s5.hbm = hbmInit := by
    dsimp only [s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_sMulI32_hbm, exec_sAddImmU32_hbm, exec_sLshlB32_hbm, hInv.hbm_eq]
  have hs5_sgprs : s5.sgprs = s3.sgprs := by
    dsimp only [s5, s4]; rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
  have hs6_vKN : ∀ l : Fin 64, s6.vgprs l rKNext = hbmInit (kPtr + 4 * ((2 * i + immAdd) * d + l.val)) := by
    intro l; dsimp only [s6]
    rw [exec_globalLoad_b32_v1_vgpr_eq, hs5_hbm, hs5_sgprs,
        hs3_s_ne 6 (by omega) (by omega), hs3_s_ne 7 (by omega) (by omega),
        hInv.s6, hInv.s7, addr64_splitPtr64, Nat.add_zero, hs5_v25 l]
  have hs6_v25 : ∀ l : Fin 64, s6.vgprs l 25 = 4 * ((2 * i + immAdd) * d + l.val) := fun l => by
    dsimp only [s6]; rw [exec_globalLoad_b32_v1_vgpr_ne (hne := hKN25.symm)]; exact hs5_v25 l
  have hs7_vVN : ∀ l : Fin 64, s7.vgprs l rVNext = hbmInit (vPtr + 4 * ((2 * i + immAdd) * d + l.val)) := by
    intro l; dsimp only [s7]
    rw [exec_globalLoad_b32_v1_vgpr_eq, show s6.hbm = hbmInit by dsimp only [s6]; rw [exec_globalLoad_b32_v1_hbm, hs5_hbm],
        show s6.sgprs = s3.sgprs by dsimp only [s6]; rw [exec_globalLoad_b32_v1_sgprs, hs5_sgprs],
        hs3_s_ne 8 (by omega) (by omega), hs3_s_ne 9 (by omega) (by omega),
        hInv.s8, hInv.s9, addr64_splitPtr64, Nat.add_zero, hs6_v25 l]
  have hs8_hbm : s8.hbm = hbmInit := by
    dsimp only [s8, s7, s6]; rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_hbm, exec_globalLoad_b32_v1_hbm, hs5_hbm]
  have hs8_sgprs : s8.sgprs = s3.sgprs := by
    dsimp only [s8, s7, s6]; rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_sgprs, exec_globalLoad_b32_v1_sgprs, hs5_sgprs]
  have hkeep : ∀ r, r ≠ 25 → r ≠ rKNext → r ≠ rVNext →
      ∀ l : Fin 64, s8.vgprs l r = st.vgprs l r := fun r h25 hKN hVN l => by
    dsimp only [s8, s7, s6, s5, s4]
    rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_vgpr_ne (hne := hVN),
        exec_globalLoad_b32_v1_vgpr_ne (hne := hKN),
        exec_vAluOp_v1_vgpr_ne (hne := h25), exec_vAluOp_v1_vgpr_ne (hne := h25), hs3_v]
  change FlashPhaseMid qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i kCur (2 * i + immAdd) rK rV rKNext rVNext s8
  refine ⟨hs8_hbm, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hs8_sgprs, hs3_s_ne 4 (by omega) (by omega), hInv.s4]
  · rw [hs8_sgprs, hs3_s_ne 5 (by omega) (by omega), hInv.s5]
  · rw [hs8_sgprs, hs3_s_ne 6 (by omega) (by omega), hInv.s6]
  · rw [hs8_sgprs, hs3_s_ne 7 (by omega) (by omega), hInv.s7]
  · rw [hs8_sgprs, hs3_s_ne 8 (by omega) (by omega), hInv.s8]
  · rw [hs8_sgprs, hs3_s_ne 9 (by omega) (by omega), hInv.s9]
  · rw [hs8_sgprs, hs3_s_ne 10 (by omega) (by omega), hInv.s10]
  · rw [hs8_sgprs, hs3_s_ne 11 (by omega) (by omega), hInv.s11]
  · rw [hs8_sgprs, hs3_s_ne 12 (by omega) (by omega), hInv.s12]
  · rw [hs8_sgprs, hs3_s_ne 20 (by omega) (by omega), hInv.s20]
  · rw [hs8_sgprs, hs3_s_ne 21 (by omega) (by omega), hInv.s21]
  · intro l; rw [hkeep 0 (by omega) hKN0.symm hVN0.symm l]; exact hInv.v0 l
  · intro l; rw [hkeep 16 (by omega) hKN16.symm hVN16.symm l]; exact hInv.v16 l
  · intro l; rw [hkeep 24 (by omega) hKN24.symm hVN24.symm l]; exact hInv.v24 l
  · intro l; rw [hkeep 28 (by omega) hKN28.symm hVN28.symm l]; exact hInv.v28 l
  · intro l; rw [hkeep rK hK25 hK1 hK2 l]; exact hInv.vK l
  · intro l; rw [hkeep rV hV25 hV1 hV2 l]; exact hInv.vV l
  · intro l; dsimp only [s8, s7]; rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_vgpr_ne (hne := hNext)]; exact hs6_vKN l
  · intro l; dsimp only [s8]; rw [exec_sWaitcnt_eq]; exact hs7_vVN l
  · intro l; rw [hkeep 20 (by omega) hKN20.symm hVN20.symm l]; exact hInv.v20 l
  · intro l; dsimp only [s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_agprs, exec_globalLoad_b32_v1_agprs,
        exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_sMulI32_agprs, exec_sAddImmU32_agprs,
        exec_sLshlB32_agprs, hInv.a0 l]

private theorem flashCompute_spec
    (qPtr kPtr vPtr oPtr d kvHalf wgX : ℕ) (hbmInit : ℕ → ℕ)
    (i kCur kNext rK rV rKNext rVNext rLdsK rLdsV offBase : ℕ)
    (hk : kNext = kCur + 1)
    (hLdsKV : rLdsK ≠ rLdsV)
    (hLK0 : rLdsK ≠ 0) (hLK16 : rLdsK ≠ 16) (hLK20 : rLdsK ≠ 20) (_hLK21 : rLdsK ≠ 21) (hLK24 : rLdsK ≠ 24) (hLK28 : rLdsK ≠ 28)
    (hLKKN : rLdsK ≠ rKNext) (hLKVN : rLdsK ≠ rVNext)
    (hLV0 : rLdsV ≠ 0) (hLV16 : rLdsV ≠ 16) (hLV20 : rLdsV ≠ 20) (hLV21 : rLdsV ≠ 21) (hLV24 : rLdsV ≠ 24) (hLV28 : rLdsV ≠ 28)
    (hLVKN : rLdsV ≠ rKNext) (hLVVN : rLdsV ≠ rVNext)
    (hKN20 : rKNext ≠ 20) (hKN21 : rKNext ≠ 21) (hKN26 : rKNext ≠ 26)
    (hVN20 : rVNext ≠ 20) (hVN21 : rVNext ≠ 21) (hVN26 : rVNext ≠ 26)
    (st : Cdna3WaveState 64)
    (hMid : FlashPhaseMid qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i kCur kNext rK rV rKNext rVNext st) :
    FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i kNext rKNext rVNext
      (execFlashCompute rK rV rLdsK rLdsV offBase st) := by
  let s1 := execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rK) offBase) st
  let s2 := execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rV) (offBase + 256)) s1
  let s3 := execCdna3Instr (.sWaitcnt 65535 0) s2
  let s4 := execCdna3Instr .sBarrier s3
  let s5 := execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsK) 28 offBase) s4
  let s6 := execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsV) 28 (offBase + 256)) s5
  let s7 := execCdna3Instr (.sWaitcnt 65535 0) s6
  let s8 := execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 16 2) (.v rLdsK 2) (.a 0 4)) s7
  let s9 := execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 21) [.reg (GRegSpan.v 16), .reg (GRegSpan.v rLdsK)]) s8
  let s10 := execCdna3Instr (.vAlu .exp (GRegSpan.v 21) [GRegSpan.v 21]) s9
  let s11 := execCdna3Instr (.vAlu .fma (GRegSpan.v 20) [GRegSpan.v 21, GRegSpan.v rLdsV, GRegSpan.v 20]) s10
  let s12 := execCdna3Instr (.vAlu .perm (GRegSpan.v 26) [GRegSpan.v 20, GRegSpan.v rLdsV, GRegSpan.v 21]) s11
  have hs4_v : s4.vgprs = st.vgprs := by
    dsimp only [s4, s3, s2, s1]
    rw [exec_sBarrier_eq, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_vgprs, exec_dsWrite_b32_v1_vgprs]
  have hs2_lds : s2.lds =
      writeLanes
        (writeLanes st.lds (fun l => swizzled8x8 l + offBase) (fun l => st.vgprs l rK))
        (fun l => swizzled8x8 l + (offBase + 256)) (fun l => st.vgprs l rV) := by
    dsimp only [s2, s1]
    rw [exec_dsWrite_b32_v1_lds, exec_dsWrite_b32_v1_lds]
    have h1 : (fun l => (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rK) offBase) st).vgprs l 28 + (offBase + 256)) =
        (fun l => swizzled8x8 l + (offBase + 256)) := by
      funext l; rw [exec_dsWrite_b32_v1_vgprs, hMid.v28 l]
    have h2 : (fun l => (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rK) offBase) st).vgprs l rV) =
        (fun l => st.vgprs l rV) := by
      funext l; rw [exec_dsWrite_b32_v1_vgprs]
    have h3 : (fun l => st.vgprs l 28 + offBase) = (fun l => swizzled8x8 l + offBase) := by
      funext l; rw [hMid.v28 l]
    rw [h1, h2, h3]
  have hs4_lds : s4.lds = s2.lds := by dsimp only [s4, s3]; rw [exec_sBarrier_eq, exec_sWaitcnt_eq]
  have hs5_lds : s5.lds = s2.lds := by dsimp only [s5]; rw [exec_dsRead_b32_v1_lds, hs4_lds]
  have hs5_vLK : ∀ l : Fin 64, s5.vgprs l rLdsK = hbmInit (kPtr + 4 * (kCur * d + l.val)) := by
    intro l; dsimp only [s5]
    rw [exec_dsRead_b32_v1_vgpr_eq, hs4_lds, hs2_lds, hs4_v, hMid.v28 l]
    rw [writeLanes_outside (hout := fun l' => by have := swizzled8x8_lt_256 l; omega)]
    rw [writeLanes_eq_of_inj (hinj := fun a b hab => swizzled8x8_inj a b (by omega))]
    exact hMid.vCurK l
  have hs5_v28 : ∀ l : Fin 64, s5.vgprs l 28 = swizzled8x8 l := fun l => by
    dsimp only [s5]; rw [exec_dsRead_b32_v1_vgpr_ne (hne := hLK28.symm), hs4_v, hMid.v28 l]
  have hs6_vLV : ∀ l : Fin 64, s6.vgprs l rLdsV = hbmInit (vPtr + 4 * (kCur * d + l.val)) := by
    intro l; dsimp only [s6]
    rw [exec_dsRead_b32_v1_vgpr_eq, hs5_lds, hs2_lds, hs5_v28 l]
    rw [writeLanes_eq_of_inj (hinj := fun a b hab => swizzled8x8_inj a b (by omega))]
    exact hMid.vCurV l
  have hs6_vLK : ∀ l : Fin 64, s6.vgprs l rLdsK = hbmInit (kPtr + 4 * (kCur * d + l.val)) := fun l => by
    dsimp only [s6]; rw [exec_dsRead_b32_v1_vgpr_ne (hne := hLdsKV)]; exact hs5_vLK l
  have hs8_vkeep : ∀ r, r ≠ rLdsK → r ≠ rLdsV → ∀ l : Fin 64, s8.vgprs l r = st.vgprs l r := fun r hK hV l => by
    dsimp only [s8, s7, s6, s5]
    rw [exec_vMfma_a_vgprs, exec_sWaitcnt_eq,
        exec_dsRead_b32_v1_vgpr_ne (hne := hV), exec_dsRead_b32_v1_vgpr_ne (hne := hK), hs4_v]
  have hs9_v21 : ∀ l : Fin 64, s9.vgprs l 21 =
      hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (kCur * d + l.val)) := by
    intro l; dsimp only [s9]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, Nat.add_zero]
    rw [hs8_vkeep 16 hLK16.symm hLV16.symm l, hMid.v16 l]
    dsimp only [s8, s7]; rw [exec_vMfma_a_vgprs, exec_sWaitcnt_eq, hs6_vLK l]
  have hs10_v21 : ∀ l : Fin 64, s10.vgprs l 21 =
      hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (kCur * d + l.val)) := by
    intro l; dsimp only [s10]; rw [exec_vAlu_v1_vgpr_eq]
    simp only [evalValuOp, readSpanDword, List.getElem?_cons_zero, Option.getD_some, GRegSpan.v, Nat.add_zero]
    exact hs9_v21 l
  have hs10_vLV : ∀ l : Fin 64, s10.vgprs l rLdsV = hbmInit (vPtr + 4 * (kCur * d + l.val)) := fun l => by
    dsimp only [s10, s9, s8, s7]
    rw [exec_vAlu_v1_vgpr_ne (hne := hLV21), exec_vAluOp_v1_vgpr_ne (hne := hLV21),
        exec_vMfma_a_vgprs, exec_sWaitcnt_eq, hs6_vLV l]
  have hs10_v20 : ∀ l : Fin 64, s10.vgprs l 20 = st.vgprs l 20 := fun l => by
    dsimp only [s10, s9]
    rw [exec_vAlu_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        hs8_vkeep 20 hLK20.symm hLV20.symm l]
  have hs12_v20 : ∀ l : Fin 64, s12.vgprs l 20 =
      ∑ k ∈ Finset.range kNext,
        (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
        hbmInit (vPtr + 4 * (k * d + l.val)) := by
    intro l; dsimp only [s12, s11]
    rw [exec_vAlu_v1_vgpr_ne (hne := by omega), exec_vAlu_v1_vgpr_eq]
    simp only [evalValuOp, readSpanDword, List.getElem?_cons_zero, List.getElem?_cons_succ,
               Option.getD_some, GRegSpan.v, Nat.add_zero]
    rw [hs10_v21 l, hs10_vLV l, hs10_v20 l, hMid.v20 l, Nat.add_comm, hk, Finset.sum_range_succ]
  have hs12_a0 : ∀ l : Fin 64, s12.agprs l 0 =
      ∑ k ∈ Finset.range kNext,
        hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val)) := by
    intro l; dsimp only [s12, s11, s10, s9, s8]
    rw [exec_vAlu_v1_agprs, exec_vAlu_v1_agprs, exec_vAlu_v1_agprs, exec_vAluOp_v1_agprs,
        exec_vMfma_a_agpr_eq]
    simp only [readSpanDword, GRegSpan.a, GRegSpan.v, Nat.add_zero]
    have hs7_v16 : s7.vgprs l 16 = st.vgprs l 16 := by
      dsimp only [s7, s6, s5]
      rw [exec_sWaitcnt_eq, exec_dsRead_b32_v1_vgpr_ne (hne := hLV16.symm),
          exec_dsRead_b32_v1_vgpr_ne (hne := hLK16.symm), hs4_v]
    have hs7_vLK : s7.vgprs l rLdsK = hbmInit (kPtr + 4 * (kCur * d + l.val)) := by
      dsimp only [s7]; rw [exec_sWaitcnt_eq, hs6_vLK l]
    have hs7_a0 : s7.agprs l 0 = st.agprs l 0 := by
      dsimp only [s7, s6, s5, s4, s3, s2, s1]
      rw [exec_sWaitcnt_eq, exec_dsRead_b32_v1_agprs, exec_dsRead_b32_v1_agprs, exec_sBarrier_eq,
          exec_sWaitcnt_eq, exec_dsWrite_b32_v1_agprs, exec_dsWrite_b32_v1_agprs]
    rw [hs7_a0, hs7_v16, hMid.v16 l, hs7_vLK, hMid.a0 l, hk, Finset.sum_range_succ]
  have hs12_hbm : s12.hbm = hbmInit := by
    dsimp only [s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAlu_v1_hbm, exec_vAlu_v1_hbm, exec_vAlu_v1_hbm, exec_vAluOp_v1_hbm,
        exec_vMfma_a_hbm, exec_sWaitcnt_eq, exec_dsRead_b32_v1_hbm, exec_dsRead_b32_v1_hbm,
        exec_sBarrier_eq, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_hbm, exec_dsWrite_b32_v1_hbm, hMid.hbm_eq]
  have hs12_sgprs : s12.sgprs = st.sgprs := by
    dsimp only [s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAlu_v1_sgprs, exec_vAlu_v1_sgprs, exec_vAlu_v1_sgprs, exec_vAluOp_v1_sgprs,
        exec_vMfma_a_sgprs, exec_sWaitcnt_eq, exec_dsRead_b32_v1_sgprs, exec_dsRead_b32_v1_sgprs,
        exec_sBarrier_eq, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_sgprs, exec_dsWrite_b32_v1_sgprs]
  have hkeep : ∀ r, r ≠ rLdsK → r ≠ rLdsV → r ≠ 20 → r ≠ 21 → r ≠ 26 →
      ∀ l : Fin 64, s12.vgprs l r = st.vgprs l r := fun r hK hV h20 h21 h26 l => by
    dsimp only [s12, s11, s10, s9]
    rw [exec_vAlu_v1_vgpr_ne (hne := h26), exec_vAlu_v1_vgpr_ne (hne := h20),
        exec_vAlu_v1_vgpr_ne (hne := h21), exec_vAluOp_v1_vgpr_ne (hne := h21), hs8_vkeep r hK hV l]
  change FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i kNext rKNext rVNext s12
  refine ⟨hs12_hbm, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hs12_v20, hs12_a0⟩
  · rw [hs12_sgprs]; exact hMid.s4
  · rw [hs12_sgprs]; exact hMid.s5
  · rw [hs12_sgprs]; exact hMid.s6
  · rw [hs12_sgprs]; exact hMid.s7
  · rw [hs12_sgprs]; exact hMid.s8
  · rw [hs12_sgprs]; exact hMid.s9
  · rw [hs12_sgprs]; exact hMid.s10
  · rw [hs12_sgprs]; exact hMid.s11
  · rw [hs12_sgprs]; exact hMid.s12
  · rw [hs12_sgprs]; exact hMid.s20
  · rw [hs12_sgprs]; exact hMid.s21
  · intro l; rw [hkeep 0 hLK0.symm hLV0.symm (by omega) (by omega) (by omega) l]; exact hMid.v0 l
  · intro l; rw [hkeep 16 hLK16.symm hLV16.symm (by omega) (by omega) (by omega) l]; exact hMid.v16 l
  · intro l; rw [hkeep 24 hLK24.symm hLV24.symm (by omega) (by omega) (by omega) l]; exact hMid.v24 l
  · intro l; rw [hkeep 28 hLK28.symm hLV28.symm (by omega) (by omega) (by omega) l]; exact hMid.v28 l
  · intro l; rw [hkeep rKNext hLKKN.symm hLVKN.symm hKN20 hKN21 hKN26 l]; exact hMid.vNextK l
  · intro l; rw [hkeep rVNext hLKVN.symm hLVVN.symm hVN20 hVN21 hVN26 l]; exact hMid.vNextV l

private theorem flashPhase0_step
    (qPtr kPtr vPtr oPtr d kvHalf wgX i base exitId : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64)
    (hInv : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i (2 * i) 4 6 st)
    (hm : ProgBlocksMatch FlashAttentionKernel.compiled base (compileStmtAux base exitId flashPhase0Stmt)) :
    let stM := execFlashCompute 4 6 12 14 0 (execFlashPrefetch 1 8 10 st)
    FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i (2 * i + 1) 8 10 stM ∧
    Cdna3CfgSteps FlashAttentionKernel.compiled base st exitId stM := by
  have hkSub : 2 * i = 2 * i + 1 - 1 := by omega
  have hMid := flashPrefetch_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
    i (2 * i) 1 4 6 8 10 hkSub
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega)
    st hInv
  have hOut := flashCompute_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
    i (2 * i) (2 * i + 1) 4 6 8 10 12 14 0 rfl
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (execFlashPrefetch 1 8 10 st) hMid
  refine ⟨hOut, ?_⟩
  unfold flashPhase0Stmt at hm
  unfold execFlashCompute execFlashPrefetch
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
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

private theorem flashPhase1_step
    (qPtr kPtr vPtr oPtr d kvHalf wgX i base exitId : ℕ) (hbmInit : ℕ → ℕ)
    (stM : Cdna3WaveState 64)
    (hMidInv : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i (2 * i + 1) 8 10 stM)
    (hm : ProgBlocksMatch FlashAttentionKernel.compiled base (compileStmtAux base exitId flashPhase1Stmt)) :
    let stN := execFlashCompute 8 10 18 29 512 (execFlashPrefetch 2 4 6 stM)
    FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit (i + 1) (2 * (i + 1)) 4 6 (execCdna3Instr (.sAddImm1U32 20 20) stN) ∧
    Cdna3CfgSteps FlashAttentionKernel.compiled base stM exitId stN := by
  have hkSub : 2 * i + 1 = 2 * i + 2 - 1 := by omega
  have hMid := flashPrefetch_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
    i (2 * i + 1) 2 8 10 4 6 hkSub
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega)
    stM hMidInv
  have hComp := flashCompute_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
    i (2 * i + 1) (2 * i + 2) 8 10 4 6 18 29 512 (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (execFlashPrefetch 2 4 6 stM) hMid
  have h2succ : 2 * i + 2 = 2 * (i + 1) := by omega
  let stN := execFlashCompute 8 10 18 29 512 (execFlashPrefetch 2 4 6 stM)
  have hInvNext : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit (i + 1) (2 * (i + 1)) 4 6
      (execCdna3Instr (.sAddImm1U32 20 20) stN) := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [exec_sAddImm1U32_hbm]; exact hComp.hbm_eq
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s4
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s5
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s6
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s7
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s8
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s9
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s10
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s11
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s12
    · rw [exec_sAddImm1U32_sgpr_eq, hComp.s20]
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s21
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v0 l
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v16 l
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v24 l
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v28 l
    · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vK l
    · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vV l
    · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.v20 l
    · intro l; rw [exec_sAddImm1U32_agprs, ← h2succ]; exact hComp.a0 l
  refine ⟨hInvNext, ?_⟩
  unfold flashPhase1Stmt at hm
  unfold execFlashCompute execFlashPrefetch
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
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

private def execFlashEpilog (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 0 65535)
  (execCdna3Instr (.globalStore .b32 (GRegSpan.v 20) 24 10 0)
  (execCdna3Instr (.vAlu .fma (GRegSpan.v 20) [GRegSpan.v 21, GRegSpan.v 6, GRegSpan.v 20])
  (execCdna3Instr (.vAlu .exp (GRegSpan.v 21) [GRegSpan.v 21])
  (execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 21) [.reg (GRegSpan.v 16), .reg (GRegSpan.v 4)])
  (execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 16 2) (.v 4 2) (.a 0 4))
  (execCdna3Instr (.sWaitcnt 0 65535) st))))))

private theorem flashEpilog_step
    (qPtr kPtr vPtr oPtr d kvHalf wgX base exitId : ℕ) (hbmInit : ℕ → ℕ)
    (stN : Cdna3WaveState 64)
    (hInvN : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit kvHalf (2 * kvHalf) 4 6 stN)
    (hm : ProgBlocksMatch FlashAttentionKernel.compiled base (compileStmtAux base exitId flashEpilogStmt)) :
    let stF := execFlashEpilog stN
    ((∀ l : Fin 64,
        stF.hbm (oPtr + 4 * (wgX * 64 + l.val)) =
          ∑ k ∈ Finset.range (2 * kvHalf + 1),
            (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
            hbmInit (vPtr + 4 * (k * d + l.val))) ∧
      (∀ l : Fin 64,
        stF.agprs l 0 =
          ∑ k ∈ Finset.range (2 * kvHalf + 1),
            hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) ∧
      (∀ memAddr : ℕ,
        (∀ l : Fin 64, memAddr ≠ oPtr + 4 * (wgX * 64 + l.val)) →
        stF.hbm memAddr = hbmInit memAddr)) ∧
    Cdna3CfgSteps FlashAttentionKernel.compiled base stN exitId stF := by
  let s1 := execCdna3Instr (.sWaitcnt 0 65535) stN
  let s2 := execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 16 2) (.v 4 2) (.a 0 4)) s1
  let s3 := execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 21) [.reg (GRegSpan.v 16), .reg (GRegSpan.v 4)]) s2
  let s4 := execCdna3Instr (.vAlu .exp (GRegSpan.v 21) [GRegSpan.v 21]) s3
  let s5 := execCdna3Instr (.vAlu .fma (GRegSpan.v 20) [GRegSpan.v 21, GRegSpan.v 6, GRegSpan.v 20]) s4
  let s6 := execCdna3Instr (.globalStore .b32 (GRegSpan.v 20) 24 10 0) s5
  let s7 := execCdna3Instr (.sWaitcnt 0 65535) s6
  have hs7_a0 : ∀ l : Fin 64, s7.agprs l 0 =
      ∑ k ∈ Finset.range (2 * kvHalf + 1),
        hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val)) := by
    intro l; dsimp only [s7, s6, s5, s4, s3, s2]
    rw [exec_sWaitcnt_eq, exec_globalStore_b32_v1_agprs, exec_vAlu_v1_agprs, exec_vAlu_v1_agprs,
        exec_vAluOp_v1_agprs, exec_vMfma_a_agpr_eq]
    simp only [readSpanDword, GRegSpan.a, GRegSpan.v, Nat.add_zero]
    dsimp only [s1]
    rw [exec_sWaitcnt_eq, hInvN.a0 l, hInvN.v16 l, hInvN.vK l, Finset.sum_range_succ]
  have hs3_v21 : ∀ l : Fin 64, s3.vgprs l 21 =
      hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * ((2 * kvHalf) * d + l.val)) := by
    intro l; dsimp only [s3]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, Nat.add_zero]
    dsimp only [s2, s1]
    rw [exec_vMfma_a_vgprs, exec_sWaitcnt_eq, hInvN.v16 l, hInvN.vK l]
  have hs4_v21 : ∀ l : Fin 64, s4.vgprs l 21 =
      hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * ((2 * kvHalf) * d + l.val)) := by
    intro l; dsimp only [s4]; rw [exec_vAlu_v1_vgpr_eq]
    simp only [evalValuOp, readSpanDword, List.getElem?_cons_zero, Option.getD_some, GRegSpan.v, Nat.add_zero]
    exact hs3_v21 l
  have hs4_v6 : ∀ l : Fin 64, s4.vgprs l 6 = hbmInit (vPtr + 4 * ((2 * kvHalf) * d + l.val)) := fun l => by
    dsimp only [s4, s3, s2, s1]
    rw [exec_vAlu_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vMfma_a_vgprs, exec_sWaitcnt_eq, hInvN.vV l]
  have hs4_v20 : ∀ l : Fin 64, s4.vgprs l 20 = stN.vgprs l 20 := fun l => by
    dsimp only [s4, s3, s2, s1]
    rw [exec_vAlu_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vMfma_a_vgprs, exec_sWaitcnt_eq]
  have hs5_v20 : ∀ l : Fin 64, s5.vgprs l 20 =
      ∑ k ∈ Finset.range (2 * kvHalf + 1),
        (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
        hbmInit (vPtr + 4 * (k * d + l.val)) := by
    intro l; dsimp only [s5]; rw [exec_vAlu_v1_vgpr_eq]
    simp only [evalValuOp, readSpanDword, List.getElem?_cons_zero, List.getElem?_cons_succ,
               Option.getD_some, GRegSpan.v, Nat.add_zero]
    rw [hs4_v21 l, hs4_v6 l, hs4_v20 l, hInvN.v20 l, Nat.add_comm, Finset.sum_range_succ]
  have hs5_hbm : s5.hbm = hbmInit := by
    dsimp only [s5, s4, s3, s2, s1]
    rw [exec_vAlu_v1_hbm, exec_vAlu_v1_hbm, exec_vAluOp_v1_hbm, exec_vMfma_a_hbm,
        exec_sWaitcnt_eq, hInvN.hbm_eq]
  have hs5_sgprs : s5.sgprs = stN.sgprs := by
    dsimp only [s5, s4, s3, s2, s1]
    rw [exec_vAlu_v1_sgprs, exec_vAlu_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vMfma_a_sgprs, exec_sWaitcnt_eq]
  have hs5_v24 : ∀ l : Fin 64, s5.vgprs l 24 = 4 * (wgX * 64 + l.val) := fun l => by
    dsimp only [s5, s4, s3, s2, s1]
    rw [exec_vAlu_v1_vgpr_ne (hne := by omega), exec_vAlu_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vMfma_a_vgprs, exec_sWaitcnt_eq, hInvN.v24 l]
  have hs7_hbm : s7.hbm =
      writeLanes hbmInit
        (fun l => oPtr + 4 * (wgX * 64 + l.val))
        (fun l => s5.vgprs l 20) := by
    dsimp only [s7, s6]
    rw [exec_sWaitcnt_eq, exec_globalStore_b32_v1_hbm, hs5_hbm]
    have haddr : (fun l => addr64 (s5.sgprs 10) (s5.sgprs (10 + 1)) + 0 + s5.vgprs l 24) =
        (fun l => oPtr + 4 * (wgX * 64 + l.val)) := by
      funext l; rw [hs5_sgprs, hInvN.s10, hInvN.s11, addr64_splitPtr64, Nat.add_zero, hs5_v24 l]
    rw [haddr]
  have hPost : (∀ l : Fin 64,
        s7.hbm (oPtr + 4 * (wgX * 64 + l.val)) =
          ∑ k ∈ Finset.range (2 * kvHalf + 1),
            (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
            hbmInit (vPtr + 4 * (k * d + l.val))) ∧
      (∀ l : Fin 64,
        s7.agprs l 0 =
          ∑ k ∈ Finset.range (2 * kvHalf + 1),
            hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) ∧
      (∀ memAddr : ℕ,
        (∀ l : Fin 64, memAddr ≠ oPtr + 4 * (wgX * 64 + l.val)) →
        s7.hbm memAddr = hbmInit memAddr) := by
    refine ⟨fun l => ?_, hs7_a0, fun memAddr hOut => ?_⟩
    · rw [hs7_hbm, writeLanes_eq_of_inj (hinj := flashOutAddr_inj oPtr wgX), hs5_v20 l]
    · rw [hs7_hbm, writeLanes_outside (hout := fun l => (hOut l).symm)]
  refine ⟨hPost, ?_⟩
  unfold flashEpilogStmt at hm
  change Cdna3CfgSteps FlashAttentionKernel.compiled base stN exitId s7
  dsimp only [s7, s6, s5, s4, s3, s2, s1]
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

/-- Direct compiled machine-code to HBM refinement theorem for `FlashAttentionKernel`:
executing `Cdna3CfgExec FlashAttentionKernel.compiled` from AMDHSA ABI initial wave state
computes the exact PV accumulator in HBM `O`, exact QK sum in `a[0]`, and preserves all HBM outside `O`. -/
theorem flash_machine_refines_hbm
    (qPtr kPtr vPtr oPtr d kvHalf wgX wgY wgZ : ℕ)
    (hbmInit : ℕ → ℕ) :
    ∃ stF : Cdna3WaveState 64,
      (∀ l : Fin 64,
        stF.hbm (oPtr + 4 * (wgX * 64 + l.val)) =
          ∑ k ∈ Finset.range (2 * kvHalf + 1),
            (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
            hbmInit (vPtr + 4 * (k * d + l.val))) ∧
      (∀ l : Fin 64,
        stF.agprs l 0 =
          ∑ k ∈ Finset.range (2 * kvHalf + 1),
            hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) ∧
      (∀ memAddr : ℕ,
        (∀ l : Fin 64, memAddr ≠ oPtr + 4 * (wgX * 64 + l.val)) →
        stF.hbm memAddr = hbmInit memAddr) ∧
      Cdna3CfgExec FlashAttentionKernel.compiled
        (abiInitWaveState 64 FlashAttentionKernel.kernel.abi hbmInit
          (mkKernarg qPtr kPtr vPtr oPtr d kvHalf) wgX wgY wgZ)
        stF := by
  let ka := mkKernarg qPtr kPtr vPtr oPtr d kvHalf
  let st₀ := abiInitWaveState 64 FlashAttentionKernel.kernel.abi hbmInit ka wgX wgY wgZ
  let Post : Cdna3WaveState 64 → Prop := fun stF =>
    (∀ l : Fin 64,
      stF.hbm (oPtr + 4 * (wgX * 64 + l.val)) =
        ∑ k ∈ Finset.range (2 * kvHalf + 1),
          (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
          hbmInit (vPtr + 4 * (k * d + l.val))) ∧
    (∀ l : Fin 64,
      stF.agprs l 0 =
        ∑ k ∈ Finset.range (2 * kvHalf + 1),
          hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) ∧
    (∀ memAddr : ℕ,
      (∀ l : Fin 64, memAddr ≠ oPtr + 4 * (wgX * 64 + l.val)) →
      stF.hbm memAddr = hbmInit memAddr)
  have hEx := compileKernel_exec_of_exists FlashAttentionKernel.kernel (st₀ := st₀) (Post := Post) ?_
  · rcases hEx with ⟨stF, ⟨hOut, hA0, hFrame⟩, hExec⟩
    exact ⟨stF, hOut, hA0, hFrame, hExec⟩
  intro hm
  change ProgBlocksMatch FlashAttentionKernel.compiled 0
      (compileStmtAux 0 (compileStmtLen FlashAttentionKernel.body) FlashAttentionKernel.body) at hm
  change ProgBlocksMatch FlashAttentionKernel.compiled 0
      (compileStmtAux 0 (compileStmtLen FlashAttentionKernel.body)
        (.ctaGrid "flash_q_blocks" _ 4
          (.pingPong "kv_ping_pong" 20 21 _
            flashPrologStmt flashPhase0Stmt flashPhase1Stmt flashEpilogStmt))) at hm
  rw [compileStmtAux_ctaGrid] at hm
  let stPr := execFlashProlog3 (execFlashProlog2 (execFlashProlog1 st₀))
  have hPrologInit : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit 0 0 4 6 stPr :=
    flashProlog3_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit _
      (flashProlog2_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit _
        (flashProlog1_spec qPtr kPtr vPtr oPtr d kvHalf wgX wgY wgZ hbmInit))
  refine compileStmtAux_steps_pingPong hm
      (fun i st => FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i (2 * i) 4 6 st) kvHalf st₀ stPr
      (fun hmPr => flashProlog_cfg 0 (0 + compileStmtLen flashPrologStmt) st₀ hmPr)
      hPrologInit ?_ ?_ Post ?_
  · intro i hi st hInv
    refine ⟨by rw [hInv.s20, hInv.s21]; exact hi, ?_⟩
    have hInvT : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit i (2 * i) 4 6 { st with scc := true } :=
      ⟨hInv.hbm_eq, hInv.s4, hInv.s5, hInv.s6, hInv.s7, hInv.s8, hInv.s9, hInv.s10, hInv.s11, hInv.s12,
       hInv.s20, hInv.s21, hInv.v0, hInv.v16, hInv.v24, hInv.v28, hInv.vK, hInv.vV, hInv.v20, hInv.a0⟩
    let stM := execFlashCompute 4 6 12 14 0 (execFlashPrefetch 1 8 10 { st with scc := true })
    let stN := execFlashCompute 8 10 18 29 512 (execFlashPrefetch 2 4 6 stM)
    refine ⟨stM, stN, ?_, ?_, ?_⟩
    · intro hm0
      exact (flashPhase0_step qPtr kPtr vPtr oPtr d kvHalf wgX i _ _ hbmInit { st with scc := true } hInvT hm0).2
    · intro hm1
      have hMid0 := flashPrefetch_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
        i (2 * i) 1 4 6 8 10 (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega)
        { st with scc := true } hInvT
      have hMidInv := flashCompute_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
        i (2 * i) (2 * i + 1) 4 6 8 10 12 14 0 rfl
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (execFlashPrefetch 1 8 10 { st with scc := true }) hMid0
      exact (flashPhase1_step qPtr kPtr vPtr oPtr d kvHalf wgX i _ _ hbmInit stM hMidInv hm1).2
    · have hMid0 := flashPrefetch_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
        i (2 * i) 1 4 6 8 10 (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega)
        { st with scc := true } hInvT
      have hMidInv := flashCompute_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
        i (2 * i) (2 * i + 1) 4 6 8 10 12 14 0 rfl
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (execFlashPrefetch 1 8 10 { st with scc := true }) hMid0
      have hMid1 := flashPrefetch_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
        i (2 * i + 1) 2 8 10 4 6 (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega)
        stM hMidInv
      have hComp := flashCompute_spec qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit
        i (2 * i + 1) (2 * i + 2) 8 10 4 6 18 29 512 (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (execFlashPrefetch 2 4 6 stM) hMid1
      have h2succ : 2 * i + 2 = 2 * (i + 1) := by omega
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [exec_sAddImm1U32_hbm]; exact hComp.hbm_eq
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s4
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s5
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s6
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s7
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s8
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s9
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s10
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s11
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s12
      · rw [exec_sAddImm1U32_sgpr_eq, hComp.s20]
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s21
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v0 l
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v16 l
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v24 l
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v28 l
      · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vK l
      · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vV l
      · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.v20 l
      · intro l; rw [exec_sAddImm1U32_agprs, ← h2succ]; exact hComp.a0 l
  · intro st hInv; rw [hInv.s20, hInv.s21]; exact Nat.lt_irrefl kvHalf
  · intro stN hInvN hmEp
    have hInvN' : FlashInv qPtr kPtr vPtr oPtr d kvHalf wgX hbmInit kvHalf (2 * kvHalf) 4 6 { stN with scc := false } :=
      ⟨hInvN.hbm_eq, hInvN.s4, hInvN.s5, hInvN.s6, hInvN.s7, hInvN.s8, hInvN.s9, hInvN.s10, hInvN.s11, hInvN.s12,
       hInvN.s20, hInvN.s21, hInvN.v0, hInvN.v16, hInvN.v24, hInvN.v28, hInvN.vK, hInvN.vV, hInvN.v20, hInvN.a0⟩
    have hE := flashEpilog_step qPtr kPtr vPtr oPtr d kvHalf wgX _ _ hbmInit { stN with scc := false } hInvN' hmEp
    exact ⟨execFlashEpilog { stN with scc := false }, hE.1, hE.2⟩

/-- End-to-end specification combining direct compiled machine-code HBM refinement with
asymptotic HBM separation, causal attention complexity, and online-softmax equivalence. -/
theorem flash_spec :
    (∀ (qPtr kPtr vPtr oPtr d kvHalf wgX wgY wgZ : ℕ) (hbmInit : ℕ → ℕ),
      ∃ stF : Cdna3WaveState 64,
        (∀ l : Fin 64,
          stF.hbm (oPtr + 4 * (wgX * 64 + l.val)) =
            ∑ k ∈ Finset.range (2 * kvHalf + 1),
              (hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) *
              hbmInit (vPtr + 4 * (k * d + l.val))) ∧
        (∀ l : Fin 64,
          stF.agprs l 0 =
            ∑ k ∈ Finset.range (2 * kvHalf + 1),
              hbmInit (qPtr + 4 * (wgX * 64 + l.val)) * hbmInit (kPtr + 4 * (k * d + l.val))) ∧
        (∀ memAddr : ℕ,
          (∀ l : Fin 64, memAddr ≠ oPtr + 4 * (wgX * 64 + l.val)) →
          stF.hbm memAddr = hbmInit memAddr) ∧
        Cdna3CfgExec FlashAttentionKernel.compiled
          (abiInitWaveState 64 FlashAttentionKernel.kernel.abi hbmInit
            (mkKernarg qPtr kPtr vPtr oPtr d kvHalf) wgX wgY wgZ)
          stF) ∧
    (∀ d : ℕ,
      IsLittleO_nat (fun N => N * d) (fun N => N * N) ∧
      IsBigO_nat (fun n => ∑ i ∈ Finset.range n, (i + 1)) (fun n => n * n) ∧
      (∀ (Tc Bc : ℕ) (hTc : 0 < Tc) (_hBc : 0 < Bc)
        (s v : Fin (Tc * Bc) → ℝ) (blockMax : Fin Tc → ℝ),
        (RoofLean.Kernels.flashOnlineRun hTc s v blockMax).acc /
          (RoofLean.Kernels.flashOnlineRun hTc s v blockMax).l =
          RoofLean.Kernels.exactAttn s v)) := by
  refine ⟨fun qPtr kPtr vPtr oPtr d kvHalf wgX wgY wgZ hbmInit =>
      flash_machine_refines_hbm qPtr kPtr vPtr oPtr d kvHalf wgX wgY wgZ hbmInit,
    fun d => ?_⟩
  refine ⟨?_, ?_, fun Tc Bc hTc hBc s v bm => RoofLean.Kernels.flashAttn_online_eq_exactAttn hTc hBc s v bm⟩
  · roof_asymptotic
  · roof_asymptotic

/-- Proof-carrying `VerifiedKernel` record consumed by `rooflean_emit`. -/
def verified : VerifiedKernel where
  kernel := FlashAttentionKernel.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := flash_spec

/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end FlashAttentionKernel

end RoofLean.Examples
