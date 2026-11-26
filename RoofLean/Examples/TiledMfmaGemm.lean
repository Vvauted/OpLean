/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic
public import RoofLean.Kernels.TiledGemm
public import RoofLean.Lang.MachineSem
public import RoofLean.Lang.CompileSemSound

/-!
# Verified Kernel 2: Double-Buffered Ping-Pong MI300X MFMA GEMM (`RoofLean.Examples.TiledMfmaGemm`)

Full AMDHSA Wave64 double-buffered tensor-core `v_mfma_f32_16x16x16_bf16` kernel authored with
explicit `ping_pong` register alternation (`v[4]`/`v[6]` <-> `v[8]`/`v[10]`):
* Real AMDHSA kernarg ABI (`A_ptr`, `B_ptr`, `C_ptr`, `N`, `K`, `k_half`) fetched via
  `s_load_x2`/`s_load_x1` from `s[0:1]` plus 2D workgroup coordinates `(s[2], s[3])` and Wave64
  lane decomposition (`v[0]`).
* Real 64-bit global byte addressing (`global_load`/`global_store a[0]`) and 8×8 XOR-swizzled LDS
  double-buffering across offsets `0/256` and `512/768`.
* `roof_sync_pingpong` certifies `CfgSafe` across unbounded K-loop iterations with zero
  false positives (`ppInv0` keeps `v[4]`, `v[6]` pending at `vmcnt(2)`; `ppInv1` keeps `v[8]`, `v[10]`
  pending at `vmcnt(2)`).
* **Direct compiled machine-code to HBM refinement theorem (`gemm_machine_refines_hbm`)** on
  `Cdna3CfgExec TiledMfmaGemm.compiled` proving exact accumulated inner product in HBM `C` and
  preserved HBM frame outside the workgroup tile, alongside algebraic block-tiled GEMM equivalence
  (`RoofLean.Kernels.tiledMatmulDiv_eq_matmulSpec`).
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang
open RoofLean.Kernels

roof_kernel TiledMfmaGemm (M N K B) where
  lds := 32768
  vgpr := 32
  agpr := 32
  sgpr := 32
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 1
    wg_z := 0
    wi_mode := 0
    block_dim := (64, 1, 1)
    kargs [
      ptr_ro "A_ptr" at 0,
      ptr_ro "B_ptr" at 8,
      ptr_rw "C_ptr" at 16,
      arg_u32 "N" at 24,
      arg_u32 "K" at 28,
      arg_u32 "k_half" at 32
    ]
  }
  body {
    cta_grid "gemm_grid" ctas (M / B) * (N / B) waves 4 {
      ping_pong "k_double_buf" s[20] < s[21] half_trips (K / 32)
        prolog {
          s_load_x2 s[4:5], s[0:1], off 0
          s_load_x2 s[6:7], s[0:1], off 8
          s_load_x2 s[8:9], s[0:1], off 16
          s_load_x1 s[10], s[0:1], off 24
          s_load_x1 s[11], s[0:1], off 28
          s_load_x1 s[21], s[0:1], off 32
          wait_lgkm 0
          s_movk s[20], 0
          s_lshl s[12], s[2], 3
          s_lshl s[13], s[3], 3
          v_shr v[22], 3, v[0]
          v_and v[23], 7, v[0]
          v_add_op v[1], s[13], v[22]
          v_add_op v[2], s[12], v[23]
          v_mul_lo v[3], v[1], s[11]
          v_mul_lo v[24], v[1], s[10]
          v_add_op v[24], v[24], v[2]
          v_shl v[24], 2, v[24]
          v_xor_op v[28], v[22], v[23]
          v_lshl_add v[28], v[22], 3, v[28]
          v_shl v[28], 2, v[28]
          v_shl v[25], 2, v[3]
          v_shl v[26], 2, v[2]
          global_load v[4], addr v[25], saddr s[4:5], off 0 width b32 tx 2 elems 64
          global_load v[6], addr v[26], saddr s[6:7], off 0 width b32 tx 2 elems 64
        }
        phase0 {
          s_lshl s[14], s[20], 1
          s_add_imm s[14], s[14], 1
          s_mul s[15], s[14], s[10]
          v_add_op v[25], s[14], v[3]
          v_shl v[25], 2, v[25]
          v_add_op v[26], s[15], v[2]
          v_shl v[26], 2, v[26]
          global_load v[8], addr v[25], saddr s[4:5], off 0 width b32 tx 2 elems 64
          global_load v[10], addr v[26], saddr s[6:7], off 0 width b32 tx 2 elems 64
          wait_vm 2
          lds_write addr v[28], v[4], off 0 width b32 swizzle xor(3,3) replays 0
          lds_write addr v[28], v[6], off 256 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          barrier
          lds_read v[12], addr v[28], off 0 width b32 swizzle xor(3,3) replays 0
          lds_read v[14], addr v[28], off 256 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          mfma a[0:3], v[12:13], v[14:15], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
        }
        phase1 {
          s_lshl s[14], s[20], 1
          s_add_imm s[14], s[14], 2
          s_mul s[15], s[14], s[10]
          v_add_op v[25], s[14], v[3]
          v_shl v[25], 2, v[25]
          v_add_op v[26], s[15], v[2]
          v_shl v[26], 2, v[26]
          global_load v[4], addr v[25], saddr s[4:5], off 0 width b32 tx 2 elems 64
          global_load v[6], addr v[26], saddr s[6:7], off 0 width b32 tx 2 elems 64
          wait_vm 2
          lds_write addr v[28], v[8], off 512 width b32 swizzle xor(3,3) replays 0
          lds_write addr v[28], v[10], off 768 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          barrier
          lds_read v[16], addr v[28], off 512 width b32 swizzle xor(3,3) replays 0
          lds_read v[18], addr v[28], off 768 width b32 swizzle xor(3,3) replays 0
          wait_lgkm 0
          mfma a[0:3], v[16:17], v[18:19], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
        }
        epilog {
          wait_vm 0
          mfma a[0:3], v[4:5], v[6:7], a[0:3] shape (16, 16, 16) "v_mfma_f32_16x16x16_bf16"
          global_store a[0], addr v[24], saddr s[8:9], off 0 width b32 tx 2 elems 64
          wait_vm 0
        }
    }
  }

namespace TiledMfmaGemm

/-- Ping-pong even invariant: global tile loads `v[6]` (newest) and `v[4]` are in flight (`vmcnt = 2`). -/
def ppInv0 : AbsScoreboard :=
  { vm := ⟨[⟨[6], false, false⟩, ⟨[4], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

/-- Ping-pong odd invariant: global tile loads `v[10]` (newest) and `v[8]` are in flight (`vmcnt = 2`). -/
def ppInv1 : AbsScoreboard :=
  { vm := ⟨[⟨[10], false, false⟩, ⟨[8], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }

/-- Complete cyclic ping-pong `CfgSafe` synchronization proof: `roof_sync` steps grid entry,
`roof_sync_pingpong` certifies prolog prefetch and both overlapped `wait_vm 2` / LDS / `mfma` phases. -/
theorem sync_safe :
    GSyncTriple emptyAbs TiledMfmaGemm.body emptyAbs := by
  roof_sync
  roof_sync_pingpong ppInv0, ppInv1

theorem layout_safe :
    GLayoutSafe TiledMfmaGemm.body := by
  roof_layout using [TiledMfmaGemm.kernel, TiledMfmaGemm.body]

theorem abi_valid :
    GAbiValid TiledMfmaGemm.kernel := by
  roof_layout using [TiledMfmaGemm.kernel]

theorem realizable_8waves :
    GRealizable TiledMfmaGemm.kernel 8 := by
  roof_layout using [TiledMfmaGemm.kernel, TiledMfmaGemm.body]

/-- Parametric per-grid `HardwareCost` exact model derived from the kernel AST. -/
def costModel (env : String → ℕ) : HardwareCost :=
  let ctas4 := (env "M" / env "B") * (env "N" / env "B") * 4
  let kHalf := env "K" / 32
  { hbmReadElems := (128 + 256 * kHalf) * ctas4
    hbmWriteElems := 64 * ctas4
    hbmTransactions := (6 + 8 * kHalf) * ctas4
    smemExtraReplays := 0
    flops := (9024 + 16896 * kHalf) * ctas4
    syncBarriers := 2 * kHalf
    span := 17 + 24 * kHalf }

theorem cost_bound (env : String → ℕ) :
    GCostBound env TiledMfmaGemm.body (costModel env) := by
  unfold costModel
  roof_cost using [TiledMfmaGemm.body]
  all_goals exact le_of_eq (by ring)

/-- Host-side ABI kernarg buffer construction (`A_ptr`, `B_ptr`, `C_ptr`, `N`, `K`, `k_half`). -/
def mkKernarg (aPtr bPtr cPtr N K kHalf : ℕ) : ℕ → ℕ :=
  let aPtr64 := splitPtr64 aPtr
  let bPtr64 := splitPtr64 bPtr
  let cPtr64 := splitPtr64 cPtr
  fun kaOff =>
    if kaOff == 0 then aPtr64.1
    else if kaOff == 4 then aPtr64.2
    else if kaOff == 8 then bPtr64.1
    else if kaOff == 12 then bPtr64.2
    else if kaOff == 16 then cPtr64.1
    else if kaOff == 20 then cPtr64.2
    else if kaOff == 24 then N
    else if kaOff == 28 then K
    else if kaOff == 32 then kHalf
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

private lemma gemmOutAddr_inj (cPtr N wgX wgY : ℕ) (hN : 8 ≤ N) :
    ∀ l₁ l₂ : Fin 64,
      cPtr + 4 * ((wgY * 8 + l₁.val / 8) * N + (wgX * 8 + l₁.val % 8)) =
      cPtr + 4 * ((wgY * 8 + l₂.val / 8) * N + (wgX * 8 + l₂.val % 8)) →
      l₁ = l₂ := by
  intro l₁ l₂ heq
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have h0 : (wgY * 8 + l₁.val / 8) * N + (wgX * 8 + l₁.val % 8) =
            (wgY * 8 + l₂.val / 8) * N + (wgX * 8 + l₂.val % 8) := by omega
  have hrow : wgY * 8 + l₁.val / 8 = wgY * 8 + l₂.val / 8 := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hm : (wgY * 8 + l₁.val / 8 + 1) * N ≤ (wgY * 8 + l₂.val / 8) * N :=
        Nat.mul_le_mul_right N (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
    · have hm : (wgY * 8 + l₂.val / 8 + 1) * N ≤ (wgY * 8 + l₁.val / 8) * N :=
        Nat.mul_le_mul_right N (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega
  rw [hrow] at h0
  exact Fin.ext (by omega)

private def gemmPrologStmt : GStmt :=
  .seq (.sLoad 4 2 0 0)
  (.seq (.sLoad 6 2 0 8)
  (.seq (.sLoad 8 2 0 16)
  (.seq (.sLoad 10 1 0 24)
  (.seq (.sLoad 11 1 0 28)
  (.seq (.sLoad 21 1 0 32)
  (.seq (.waitLgkm 0)
  (.seq (.letScalar 20 (.movk 0) 0 0)
  (.seq (.letScalar 12 (.shl 3) 2 0)
  (.seq (.letScalar 13 (.shl 3) 3 0)
  (.seq (.valuOp (.v 22) .shr [.imm 3, .reg (.v 0)] 1)
  (.seq (.valuOp (.v 23) .and_ [.imm 7, .reg (.v 0)] 1)
  (.seq (.valuOp (.v 1) .add [.reg (.s 13), .reg (.v 22)] 1)
  (.seq (.valuOp (.v 2) .add [.reg (.s 12), .reg (.v 23)] 1)
  (.seq (.valuOp (.v 3) .mulLo [.reg (.v 1), .reg (.s 11)] 1)
  (.seq (.valuOp (.v 24) .mulLo [.reg (.v 1), .reg (.s 10)] 1)
  (.seq (.valuOp (.v 24) .add [.reg (.v 24), .reg (.v 2)] 1)
  (.seq (.valuOp (.v 24) .shl [.imm 2, .reg (.v 24)] 1)
  (.seq (.valuOp (.v 28) .xor [.reg (.v 22), .reg (.v 23)] 1)
  (.seq (.valuOp (.v 28) .lshlAdd [.reg (.v 22), .imm 3, .reg (.v 28)] 1)
  (.seq (.valuOp (.v 28) .shl [.imm 2, .reg (.v 28)] 1)
  (.seq (.valuOp (.v 25) .shl [.imm 2, .reg (.v 3)] 1)
  (.seq (.valuOp (.v 26) .shl [.imm 2, .reg (.v 2)] 1)
  (.seq (.globalLoad (.v 4) 25 4 0 .b32 2 64)
        (.globalLoad (.v 6) 26 6 0 .b32 2 64))))))))))))))))))))))))

private def gemmPhase0Stmt : GStmt :=
  .seq (.letScalar 14 (.shl 1) 20 0)
  (.seq (.letScalar 14 (.addImm 1) 14 0)
  (.seq (.letScalar 15 .mul 14 10)
  (.seq (.valuOp (.v 25) .add [.reg (.s 14), .reg (.v 3)] 1)
  (.seq (.valuOp (.v 25) .shl [.imm 2, .reg (.v 25)] 1)
  (.seq (.valuOp (.v 26) .add [.reg (.s 15), .reg (.v 2)] 1)
  (.seq (.valuOp (.v 26) .shl [.imm 2, .reg (.v 26)] 1)
  (.seq (.globalLoad (.v 8) 25 4 0 .b32 2 64)
  (.seq (.globalLoad (.v 10) 26 6 0 .b32 2 64)
  (.seq (.waitVm 2)
  (.seq (.ldsWrite 28 (.v 4) 0 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsWrite 28 (.v 6) 256 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
  (.seq .barrier
  (.seq (.ldsRead (.v 12) 28 0 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsRead (.v 14) 28 256 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
        (.mfma (.a 0 4) (.v 12 2) (.v 14 2) (.a 0 4) 16 16 16 "v_mfma_f32_16x16x16_bf16")))))))))))))))))

private def gemmPhase1Stmt : GStmt :=
  .seq (.letScalar 14 (.shl 1) 20 0)
  (.seq (.letScalar 14 (.addImm 2) 14 0)
  (.seq (.letScalar 15 .mul 14 10)
  (.seq (.valuOp (.v 25) .add [.reg (.s 14), .reg (.v 3)] 1)
  (.seq (.valuOp (.v 25) .shl [.imm 2, .reg (.v 25)] 1)
  (.seq (.valuOp (.v 26) .add [.reg (.s 15), .reg (.v 2)] 1)
  (.seq (.valuOp (.v 26) .shl [.imm 2, .reg (.v 26)] 1)
  (.seq (.globalLoad (.v 4) 25 4 0 .b32 2 64)
  (.seq (.globalLoad (.v 6) 26 6 0 .b32 2 64)
  (.seq (.waitVm 2)
  (.seq (.ldsWrite 28 (.v 8) 512 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsWrite 28 (.v 10) 768 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
  (.seq .barrier
  (.seq (.ldsRead (.v 16) 28 512 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.ldsRead (.v 18) 28 768 .b32 (.xorSwizzle 3 3) 0)
  (.seq (.waitLgkm 0)
        (.mfma (.a 0 4) (.v 16 2) (.v 18 2) (.a 0 4) 16 16 16 "v_mfma_f32_16x16x16_bf16")))))))))))))))))

private def gemmEpilogStmt : GStmt :=
  .seq (.waitVm 0)
  (.seq (.mfma (.a 0 4) (.v 4 2) (.v 6 2) (.a 0 4) 16 16 16 "v_mfma_f32_16x16x16_bf16")
  (.seq (.globalStore (.a 0 1) 24 8 0 .b32 2 64)
        (.waitVm 0)))

private structure GemmInv (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (i : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 aPtr).1
  s5 : st.sgprs 5 = (splitPtr64 aPtr).2
  s6 : st.sgprs 6 = (splitPtr64 bPtr).1
  s7 : st.sgprs 7 = (splitPtr64 bPtr).2
  s8 : st.sgprs 8 = (splitPtr64 cPtr).1
  s9 : st.sgprs 9 = (splitPtr64 cPtr).2
  s10 : st.sgprs 10 = N
  s11 : st.sgprs 11 = K
  s20 : st.sgprs 20 = i
  s21 : st.sgprs 21 = kHalf
  v2 : ∀ l : Fin 64, st.vgprs l 2 = wgX * 8 + l.val % 8
  v3 : ∀ l : Fin 64, st.vgprs l 3 = (wgY * 8 + l.val / 8) * K
  v24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))
  v28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l
  v4 : ∀ l : Fin 64, st.vgprs l 4 = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + 2 * i))
  v6 : ∀ l : Fin 64, st.vgprs l 6 = hbmInit (bPtr + 4 * ((2 * i) * N + (wgX * 8 + l.val % 8)))
  a0 : ∀ l : Fin 64, st.agprs l 0 =
    ∑ k ∈ Finset.range (2 * i),
      hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
      hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))

private structure GemmProlog1Inv (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s2 : st.sgprs 2 = wgX
  s3 : st.sgprs 3 = wgY
  s4 : st.sgprs 4 = (splitPtr64 aPtr).1
  s5 : st.sgprs 5 = (splitPtr64 aPtr).2
  s6 : st.sgprs 6 = (splitPtr64 bPtr).1
  s7 : st.sgprs 7 = (splitPtr64 bPtr).2
  s8 : st.sgprs 8 = (splitPtr64 cPtr).1
  s9 : st.sgprs 9 = (splitPtr64 cPtr).2
  s10 : st.sgprs 10 = N
  s11 : st.sgprs 11 = K
  s21 : st.sgprs 21 = kHalf
  v0 : ∀ l : Fin 64, st.vgprs l 0 = l.val
  a0 : ∀ l : Fin 64, st.agprs l 0 = 0

private structure GemmProlog2Inv (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 aPtr).1
  s5 : st.sgprs 5 = (splitPtr64 aPtr).2
  s6 : st.sgprs 6 = (splitPtr64 bPtr).1
  s7 : st.sgprs 7 = (splitPtr64 bPtr).2
  s8 : st.sgprs 8 = (splitPtr64 cPtr).1
  s9 : st.sgprs 9 = (splitPtr64 cPtr).2
  s10 : st.sgprs 10 = N
  s11 : st.sgprs 11 = K
  s20 : st.sgprs 20 = 0
  s21 : st.sgprs 21 = kHalf
  v1 : ∀ l : Fin 64, st.vgprs l 1 = wgY * 8 + l.val / 8
  v2 : ∀ l : Fin 64, st.vgprs l 2 = wgX * 8 + l.val % 8
  v22 : ∀ l : Fin 64, st.vgprs l 22 = l.val / 8
  v23 : ∀ l : Fin 64, st.vgprs l 23 = l.val % 8
  a0 : ∀ l : Fin 64, st.agprs l 0 = 0

private structure GemmProlog3Inv (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 aPtr).1
  s5 : st.sgprs 5 = (splitPtr64 aPtr).2
  s6 : st.sgprs 6 = (splitPtr64 bPtr).1
  s7 : st.sgprs 7 = (splitPtr64 bPtr).2
  s8 : st.sgprs 8 = (splitPtr64 cPtr).1
  s9 : st.sgprs 9 = (splitPtr64 cPtr).2
  s10 : st.sgprs 10 = N
  s11 : st.sgprs 11 = K
  s20 : st.sgprs 20 = 0
  s21 : st.sgprs 21 = kHalf
  v2 : ∀ l : Fin 64, st.vgprs l 2 = wgX * 8 + l.val % 8
  v3 : ∀ l : Fin 64, st.vgprs l 3 = (wgY * 8 + l.val / 8) * K
  v24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))
  v25 : ∀ l : Fin 64, st.vgprs l 25 = 4 * ((wgY * 8 + l.val / 8) * K)
  v28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l
  a0 : ∀ l : Fin 64, st.agprs l 0 = 0

private def execGemmProlog1 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.sLoad 1 21 0 32)
  (execCdna3Instr (.sLoad 1 11 0 28)
  (execCdna3Instr (.sLoad 1 10 0 24)
  (execCdna3Instr (.sLoad 2 8 0 16)
  (execCdna3Instr (.sLoad 2 6 0 8)
  (execCdna3Instr (.sLoad 2 4 0 0) st))))))

private def execGemmProlog2 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.s 12), .reg (GRegSpan.v 23)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 1) [.reg (GRegSpan.s 13), .reg (GRegSpan.v 22)])
  (execCdna3Instr (.vAluOp .and_ (GRegSpan.v 23) [.imm 7, .reg (GRegSpan.v 0)])
  (execCdna3Instr (.vAluOp .shr (GRegSpan.v 22) [.imm 3, .reg (GRegSpan.v 0)])
  (execCdna3Instr (.sLshlB32 13 3 3)
  (execCdna3Instr (.sLshlB32 12 2 3)
  (execCdna3Instr (.sMovkI32 20 0) st))))))

private def execGemmProlog3 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 3)])
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 28) [.imm 2, .reg (GRegSpan.v 28)])
  (execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 28) [.reg (GRegSpan.v 22), .imm 3, .reg (GRegSpan.v 28)])
  (execCdna3Instr (.vAluOp .xor (GRegSpan.v 28) [.reg (GRegSpan.v 22), .reg (GRegSpan.v 23)])
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 24) [.imm 2, .reg (GRegSpan.v 24)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 24) [.reg (GRegSpan.v 24), .reg (GRegSpan.v 2)])
  (execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 24) [.reg (GRegSpan.v 1), .reg (GRegSpan.s 10)])
  (execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 3) [.reg (GRegSpan.v 1), .reg (GRegSpan.s 11)]) st)))))))

private def execGemmProlog4 (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.globalLoad .b32 (GRegSpan.v 6) 26 6 0)
  (execCdna3Instr (.globalLoad .b32 (GRegSpan.v 4) 25 4 0)
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 26) [.imm 2, .reg (GRegSpan.v 2)]) st))

private theorem gemmProlog_cfg (base exitId : ℕ) (st : Cdna3WaveState 64)
    (hm : ProgBlocksMatch TiledMfmaGemm.compiled base (compileStmtAux base exitId gemmPrologStmt)) :
    Cdna3CfgSteps TiledMfmaGemm.compiled base st exitId
      (execGemmProlog4 (execGemmProlog3 (execGemmProlog2 (execGemmProlog1 st)))) := by
  unfold gemmPrologStmt at hm
  unfold execGemmProlog4 execGemmProlog3 execGemmProlog2 execGemmProlog1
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
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

private lemma gemm_wgx : TiledMfmaGemm.kernel.abi.enableWgIdX = true := rfl
private lemma gemm_wgy : TiledMfmaGemm.kernel.abi.enableWgIdY = true := rfl

private theorem gemmProlog1_spec (aPtr bPtr cPtr N K kHalf wgX wgY wgZ : ℕ) (hbmInit : ℕ → ℕ) :
    let ka := mkKernarg aPtr bPtr cPtr N K kHalf
    let st₀ := abiInitWaveState 64 TiledMfmaGemm.kernel.abi hbmInit ka wgX wgY wgZ
    GemmProlog1Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit (execGemmProlog1 st₀) := by
  intro ka st₀
  let s1 := execCdna3Instr (.sLoad 2 4 0 0) st₀
  let s2 := execCdna3Instr (.sLoad 2 6 0 8) s1
  let s3 := execCdna3Instr (.sLoad 2 8 0 16) s2
  let s4 := execCdna3Instr (.sLoad 1 10 0 24) s3
  let s5 := execCdna3Instr (.sLoad 1 11 0 28) s4
  let s6 := execCdna3Instr (.sLoad 1 21 0 32) s5
  let s7 := execCdna3Instr (.sWaitcnt 65535 0) s6
  have hs0_0 : st₀.sgprs 0 = 0 := by simp only [st₀, abiInitWaveState]; rfl
  have hs0_1 : st₀.sgprs 1 = 0 := by simp only [st₀, abiInitWaveState]; rfl
  have hs0_2 : st₀.sgprs 2 = wgX := by simp only [st₀, abiInitWaveState, gemm_wgx]; simp
  have hs0_3 : st₀.sgprs 3 = wgY := by simp only [st₀, abiInitWaveState, gemm_wgx, gemm_wgy]; simp
  have hk0 : st₀.kernarg = ka := rfl
  have hk1 : s1.kernarg = ka := by dsimp only [s1]; rw [exec_sLoad_kernarg, hk0]
  have hk2 : s2.kernarg = ka := by dsimp only [s2]; rw [exec_sLoad_kernarg, hk1]
  have hk3 : s3.kernarg = ka := by dsimp only [s3]; rw [exec_sLoad_kernarg, hk2]
  have hk4 : s4.kernarg = ka := by dsimp only [s4]; rw [exec_sLoad_kernarg, hk3]
  have hk5 : s5.kernarg = ka := by dsimp only [s5]; rw [exec_sLoad_kernarg, hk4]
  have hka0 : ka 0 = (splitPtr64 aPtr).1 := rfl
  have hka4 : ka 4 = (splitPtr64 aPtr).2 := rfl
  have hka8 : ka 8 = (splitPtr64 bPtr).1 := rfl
  have hka12 : ka 12 = (splitPtr64 bPtr).2 := rfl
  have hka16 : ka 16 = (splitPtr64 cPtr).1 := rfl
  have hka20 : ka 20 = (splitPtr64 cPtr).2 := rfl
  have hka24 : ka 24 = N := rfl
  have hka28 : ka 28 = K := rfl
  have hka32 : ka 32 = kHalf := rfl
  have h1_0 : s1.sgprs 0 = 0 := (sLoad2_sgpr_of_ne st₀ 4 0 0 0 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_0
  have h1_1 : s1.sgprs 1 = 0 := (sLoad2_sgpr_of_ne st₀ 4 0 0 1 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_1
  have h1_2 : s1.sgprs 2 = wgX := (sLoad2_sgpr_of_ne st₀ 4 0 0 2 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_2
  have h1_3 : s1.sgprs 3 = wgY := (sLoad2_sgpr_of_ne st₀ 4 0 0 3 hs0_0 hs0_1 (by omega) (by omega)).trans hs0_3
  have h1_4 : s1.sgprs 4 = (splitPtr64 aPtr).1 := (sLoad2_sgpr_self0 st₀ 4 0 0 hs0_0 hs0_1).trans (hk0 ▸ hka0)
  have h1_5 : s1.sgprs 5 = (splitPtr64 aPtr).2 := (sLoad2_sgpr_self1 st₀ 4 0 0 hs0_0 hs0_1).trans (hk0 ▸ hka4)
  have h2_0 : s2.sgprs 0 = 0 := (sLoad2_sgpr_of_ne s1 6 0 8 0 h1_0 h1_1 (by omega) (by omega)).trans h1_0
  have h2_1 : s2.sgprs 1 = 0 := (sLoad2_sgpr_of_ne s1 6 0 8 1 h1_0 h1_1 (by omega) (by omega)).trans h1_1
  have h2_2 : s2.sgprs 2 = wgX := (sLoad2_sgpr_of_ne s1 6 0 8 2 h1_0 h1_1 (by omega) (by omega)).trans h1_2
  have h2_3 : s2.sgprs 3 = wgY := (sLoad2_sgpr_of_ne s1 6 0 8 3 h1_0 h1_1 (by omega) (by omega)).trans h1_3
  have h2_4 : s2.sgprs 4 = (splitPtr64 aPtr).1 := (sLoad2_sgpr_of_ne s1 6 0 8 4 h1_0 h1_1 (by omega) (by omega)).trans h1_4
  have h2_5 : s2.sgprs 5 = (splitPtr64 aPtr).2 := (sLoad2_sgpr_of_ne s1 6 0 8 5 h1_0 h1_1 (by omega) (by omega)).trans h1_5
  have h2_6 : s2.sgprs 6 = (splitPtr64 bPtr).1 := (sLoad2_sgpr_self0 s1 6 0 8 h1_0 h1_1).trans (hk1 ▸ hka8)
  have h2_7 : s2.sgprs 7 = (splitPtr64 bPtr).2 := (sLoad2_sgpr_self1 s1 6 0 8 h1_0 h1_1).trans (hk1 ▸ hka12)
  have h3_0 : s3.sgprs 0 = 0 := (sLoad2_sgpr_of_ne s2 8 0 16 0 h2_0 h2_1 (by omega) (by omega)).trans h2_0
  have h3_1 : s3.sgprs 1 = 0 := (sLoad2_sgpr_of_ne s2 8 0 16 1 h2_0 h2_1 (by omega) (by omega)).trans h2_1
  have h3_2 : s3.sgprs 2 = wgX := (sLoad2_sgpr_of_ne s2 8 0 16 2 h2_0 h2_1 (by omega) (by omega)).trans h2_2
  have h3_3 : s3.sgprs 3 = wgY := (sLoad2_sgpr_of_ne s2 8 0 16 3 h2_0 h2_1 (by omega) (by omega)).trans h2_3
  have h3_4 : s3.sgprs 4 = (splitPtr64 aPtr).1 := (sLoad2_sgpr_of_ne s2 8 0 16 4 h2_0 h2_1 (by omega) (by omega)).trans h2_4
  have h3_5 : s3.sgprs 5 = (splitPtr64 aPtr).2 := (sLoad2_sgpr_of_ne s2 8 0 16 5 h2_0 h2_1 (by omega) (by omega)).trans h2_5
  have h3_6 : s3.sgprs 6 = (splitPtr64 bPtr).1 := (sLoad2_sgpr_of_ne s2 8 0 16 6 h2_0 h2_1 (by omega) (by omega)).trans h2_6
  have h3_7 : s3.sgprs 7 = (splitPtr64 bPtr).2 := (sLoad2_sgpr_of_ne s2 8 0 16 7 h2_0 h2_1 (by omega) (by omega)).trans h2_7
  have h3_8 : s3.sgprs 8 = (splitPtr64 cPtr).1 := (sLoad2_sgpr_self0 s2 8 0 16 h2_0 h2_1).trans (hk2 ▸ hka16)
  have h3_9 : s3.sgprs 9 = (splitPtr64 cPtr).2 := (sLoad2_sgpr_self1 s2 8 0 16 h2_0 h2_1).trans (hk2 ▸ hka20)
  have h4_0 : s4.sgprs 0 = 0 := (sLoad1_sgpr_of_ne s3 10 0 24 0 h3_0 h3_1 (by omega)).trans h3_0
  have h4_1 : s4.sgprs 1 = 0 := (sLoad1_sgpr_of_ne s3 10 0 24 1 h3_0 h3_1 (by omega)).trans h3_1
  have h4_2 : s4.sgprs 2 = wgX := (sLoad1_sgpr_of_ne s3 10 0 24 2 h3_0 h3_1 (by omega)).trans h3_2
  have h4_3 : s4.sgprs 3 = wgY := (sLoad1_sgpr_of_ne s3 10 0 24 3 h3_0 h3_1 (by omega)).trans h3_3
  have h4_4 : s4.sgprs 4 = (splitPtr64 aPtr).1 := (sLoad1_sgpr_of_ne s3 10 0 24 4 h3_0 h3_1 (by omega)).trans h3_4
  have h4_5 : s4.sgprs 5 = (splitPtr64 aPtr).2 := (sLoad1_sgpr_of_ne s3 10 0 24 5 h3_0 h3_1 (by omega)).trans h3_5
  have h4_6 : s4.sgprs 6 = (splitPtr64 bPtr).1 := (sLoad1_sgpr_of_ne s3 10 0 24 6 h3_0 h3_1 (by omega)).trans h3_6
  have h4_7 : s4.sgprs 7 = (splitPtr64 bPtr).2 := (sLoad1_sgpr_of_ne s3 10 0 24 7 h3_0 h3_1 (by omega)).trans h3_7
  have h4_8 : s4.sgprs 8 = (splitPtr64 cPtr).1 := (sLoad1_sgpr_of_ne s3 10 0 24 8 h3_0 h3_1 (by omega)).trans h3_8
  have h4_9 : s4.sgprs 9 = (splitPtr64 cPtr).2 := (sLoad1_sgpr_of_ne s3 10 0 24 9 h3_0 h3_1 (by omega)).trans h3_9
  have h4_10 : s4.sgprs 10 = N := (sLoad1_sgpr_self s3 10 0 24 h3_0 h3_1).trans (hk3 ▸ hka24)
  have h5_0 : s5.sgprs 0 = 0 := (sLoad1_sgpr_of_ne s4 11 0 28 0 h4_0 h4_1 (by omega)).trans h4_0
  have h5_1 : s5.sgprs 1 = 0 := (sLoad1_sgpr_of_ne s4 11 0 28 1 h4_0 h4_1 (by omega)).trans h4_1
  have h5_2 : s5.sgprs 2 = wgX := (sLoad1_sgpr_of_ne s4 11 0 28 2 h4_0 h4_1 (by omega)).trans h4_2
  have h5_3 : s5.sgprs 3 = wgY := (sLoad1_sgpr_of_ne s4 11 0 28 3 h4_0 h4_1 (by omega)).trans h4_3
  have h5_4 : s5.sgprs 4 = (splitPtr64 aPtr).1 := (sLoad1_sgpr_of_ne s4 11 0 28 4 h4_0 h4_1 (by omega)).trans h4_4
  have h5_5 : s5.sgprs 5 = (splitPtr64 aPtr).2 := (sLoad1_sgpr_of_ne s4 11 0 28 5 h4_0 h4_1 (by omega)).trans h4_5
  have h5_6 : s5.sgprs 6 = (splitPtr64 bPtr).1 := (sLoad1_sgpr_of_ne s4 11 0 28 6 h4_0 h4_1 (by omega)).trans h4_6
  have h5_7 : s5.sgprs 7 = (splitPtr64 bPtr).2 := (sLoad1_sgpr_of_ne s4 11 0 28 7 h4_0 h4_1 (by omega)).trans h4_7
  have h5_8 : s5.sgprs 8 = (splitPtr64 cPtr).1 := (sLoad1_sgpr_of_ne s4 11 0 28 8 h4_0 h4_1 (by omega)).trans h4_8
  have h5_9 : s5.sgprs 9 = (splitPtr64 cPtr).2 := (sLoad1_sgpr_of_ne s4 11 0 28 9 h4_0 h4_1 (by omega)).trans h4_9
  have h5_10 : s5.sgprs 10 = N := (sLoad1_sgpr_of_ne s4 11 0 28 10 h4_0 h4_1 (by omega)).trans h4_10
  have h5_11 : s5.sgprs 11 = K := (sLoad1_sgpr_self s4 11 0 28 h4_0 h4_1).trans (hk4 ▸ hka28)
  change GemmProlog1Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit s7
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_sLoad_hbm, exec_sLoad_hbm, exec_sLoad_hbm,
        exec_sLoad_hbm, exec_sLoad_hbm, exec_sLoad_hbm]; rfl
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 2 h5_0 h5_1 (by omega)).trans h5_2]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 3 h5_0 h5_1 (by omega)).trans h5_3]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 4 h5_0 h5_1 (by omega)).trans h5_4]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 5 h5_0 h5_1 (by omega)).trans h5_5]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 6 h5_0 h5_1 (by omega)).trans h5_6]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 7 h5_0 h5_1 (by omega)).trans h5_7]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 8 h5_0 h5_1 (by omega)).trans h5_8]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 9 h5_0 h5_1 (by omega)).trans h5_9]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 10 h5_0 h5_1 (by omega)).trans h5_10]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_of_ne s5 21 0 32 11 h5_0 h5_1 (by omega)).trans h5_11]
  · dsimp only [s7, s6]; rw [exec_sWaitcnt_eq, (sLoad1_sgpr_self s5 21 0 32 h5_0 h5_1).trans (hk5 ▸ hka32)]
  · intro l; dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_sLoad_vgprs, exec_sLoad_vgprs, exec_sLoad_vgprs,
        exec_sLoad_vgprs, exec_sLoad_vgprs, exec_sLoad_vgprs]; rfl
  · intro l; dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_sLoad_agprs, exec_sLoad_agprs, exec_sLoad_agprs,
        exec_sLoad_agprs, exec_sLoad_agprs, exec_sLoad_agprs]; rfl

private theorem gemmProlog2_spec (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64)
    (hInv : GemmProlog1Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit st) :
    GemmProlog2Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit (execGemmProlog2 st) := by
  let s1 := execCdna3Instr (.sMovkI32 20 0) st
  let s2 := execCdna3Instr (.sLshlB32 12 2 3) s1
  let s3 := execCdna3Instr (.sLshlB32 13 3 3) s2
  let s4 := execCdna3Instr (.vAluOp .shr (GRegSpan.v 22) [.imm 3, .reg (GRegSpan.v 0)]) s3
  let s5 := execCdna3Instr (.vAluOp .and_ (GRegSpan.v 23) [.imm 7, .reg (GRegSpan.v 0)]) s4
  let s6 := execCdna3Instr (.vAluOp .add (GRegSpan.v 1) [.reg (GRegSpan.s 13), .reg (GRegSpan.v 22)]) s5
  let s7 := execCdna3Instr (.vAluOp .add (GRegSpan.v 2) [.reg (GRegSpan.s 12), .reg (GRegSpan.v 23)]) s6
  have hs3_s : ∀ r, r ≠ 12 → r ≠ 13 → r ≠ 20 → s3.sgprs r = st.sgprs r := fun r h12 h13 h20 => by
    dsimp only [s3, s2, s1]
    rw [exec_sLshlB32_sgpr_ne (hne := h13), exec_sLshlB32_sgpr_ne (hne := h12),
        exec_sMovkI32_sgpr_ne (hne := h20)]
  have hs7_s : s7.sgprs = s3.sgprs := by
    dsimp only [s7, s6, s5, s4]
    rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
  have hs3_12 : s3.sgprs 12 = wgX * 8 := by
    dsimp only [s3, s2, s1]
    rw [exec_sLshlB32_sgpr_ne (hne := by omega), exec_sLshlB32_sgpr_eq,
        exec_sMovkI32_sgpr_ne (hne := by omega), hInv.s2, Nat.shiftLeft_eq]
  have hs3_13 : s3.sgprs 13 = wgY * 8 := by
    dsimp only [s3, s2, s1]
    rw [exec_sLshlB32_sgpr_eq, exec_sLshlB32_sgpr_ne (hne := by omega),
        exec_sMovkI32_sgpr_ne (hne := by omega), hInv.s3, Nat.shiftLeft_eq]
  have hs3_20 : s3.sgprs 20 = 0 := by
    dsimp only [s3, s2, s1]
    rw [exec_sLshlB32_sgpr_ne (hne := by omega), exec_sLshlB32_sgpr_ne (hne := by omega),
        exec_sMovkI32_sgpr_eq]
  have hs3_v0 : ∀ l : Fin 64, s3.vgprs l 0 = l.val := fun l => by
    dsimp only [s3, s2, s1]
    rw [exec_sLshlB32_vgprs, exec_sLshlB32_vgprs, exec_sMovkI32_vgprs]; exact hInv.v0 l
  have hs4_v22 : ∀ l : Fin 64, s4.vgprs l 22 = l.val / 8 := by
    intro l; dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs3_v0 l]
    exact fin64_shr3 l
  have hs4_v0 : ∀ l : Fin 64, s4.vgprs l 0 = l.val := fun l => by
    dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs3_v0 l
  have hs5_v23 : ∀ l : Fin 64, s5.vgprs l 23 = l.val % 8 := by
    intro l; dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs4_v0 l]
    rw [Nat.and_comm, fin64_and7 l]
  have hs5_v22 : ∀ l : Fin 64, s5.vgprs l 22 = l.val / 8 := fun l => by
    dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs4_v22 l
  have hs6_v1 : ∀ l : Fin 64, s6.vgprs l 1 = wgY * 8 + l.val / 8 := by
    intro l; dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s]
    dsimp only [s5, s4]; rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, hs3_13, hs5_v22 l]
  have hs6_v22 : ∀ l : Fin 64, s6.vgprs l 22 = l.val / 8 := fun l => by
    dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs5_v22 l
  have hs6_v23 : ∀ l : Fin 64, s6.vgprs l 23 = l.val % 8 := fun l => by
    dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs5_v23 l
  have hs7_v2 : ∀ l : Fin 64, s7.vgprs l 2 = wgX * 8 + l.val % 8 := by
    intro l; dsimp only [s7]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s]
    dsimp only [s6, s5, s4]
    rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, hs3_12, hs6_v23 l]
  change GemmProlog2Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit s7
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_sLshlB32_hbm, exec_sLshlB32_hbm, exec_sMovkI32_hbm, hInv.hbm_eq]
  · rw [hs7_s, hs3_s 4 (by omega) (by omega) (by omega), hInv.s4]
  · rw [hs7_s, hs3_s 5 (by omega) (by omega) (by omega), hInv.s5]
  · rw [hs7_s, hs3_s 6 (by omega) (by omega) (by omega), hInv.s6]
  · rw [hs7_s, hs3_s 7 (by omega) (by omega) (by omega), hInv.s7]
  · rw [hs7_s, hs3_s 8 (by omega) (by omega) (by omega), hInv.s8]
  · rw [hs7_s, hs3_s 9 (by omega) (by omega) (by omega), hInv.s9]
  · rw [hs7_s, hs3_s 10 (by omega) (by omega) (by omega), hInv.s10]
  · rw [hs7_s, hs3_s 11 (by omega) (by omega) (by omega), hInv.s11]
  · rw [hs7_s, hs3_20]
  · rw [hs7_s, hs3_s 21 (by omega) (by omega) (by omega), hInv.s21]
  · intro l; dsimp only [s7]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs6_v1 l
  · exact hs7_v2
  · intro l; dsimp only [s7]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs6_v22 l
  · intro l; dsimp only [s7]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs6_v23 l
  · intro l; dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs,
        exec_sLshlB32_agprs, exec_sLshlB32_agprs, exec_sMovkI32_agprs, hInv.a0 l]

private theorem gemmProlog3_spec (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64)
    (hInv : GemmProlog2Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit st) :
    GemmProlog3Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit (execGemmProlog3 st) := by
  let s1 := execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 3) [.reg (GRegSpan.v 1), .reg (GRegSpan.s 11)]) st
  let s2 := execCdna3Instr (.vAluOp .mulLo (GRegSpan.v 24) [.reg (GRegSpan.v 1), .reg (GRegSpan.s 10)]) s1
  let s3 := execCdna3Instr (.vAluOp .add (GRegSpan.v 24) [.reg (GRegSpan.v 24), .reg (GRegSpan.v 2)]) s2
  let s4 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 24) [.imm 2, .reg (GRegSpan.v 24)]) s3
  let s5 := execCdna3Instr (.vAluOp .xor (GRegSpan.v 28) [.reg (GRegSpan.v 22), .reg (GRegSpan.v 23)]) s4
  let s6 := execCdna3Instr (.vAluOp .lshlAdd (GRegSpan.v 28) [.reg (GRegSpan.v 22), .imm 3, .reg (GRegSpan.v 28)]) s5
  let s7 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 28) [.imm 2, .reg (GRegSpan.v 28)]) s6
  let s8 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 3)]) s7
  have hs1_s : s1.sgprs = st.sgprs := exec_vAluOp_v1_sgprs ..
  have hs2_s : s2.sgprs = s1.sgprs := exec_vAluOp_v1_sgprs ..
  have hs8_s : s8.sgprs = st.sgprs := by
    dsimp only [s8, s7, s6, s5, s4, s3]
    rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs,
        exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, hs2_s, hs1_s]
  have hs1_v3 : ∀ l : Fin 64, s1.vgprs l 3 = (wgY * 8 + l.val / 8) * K := by
    intro l; dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, hInv.v1 l, hInv.s11]
  have hs1_v1 : ∀ l : Fin 64, s1.vgprs l 1 = wgY * 8 + l.val / 8 := fun l => by
    dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v1 l
  have hs2_v24 : ∀ l : Fin 64, s2.vgprs l 24 = (wgY * 8 + l.val / 8) * N := by
    intro l; dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, hs1_s, hInv.s10, hs1_v1 l]
  have hs2_v2 : ∀ l : Fin 64, s2.vgprs l 2 = wgX * 8 + l.val % 8 := fun l => by
    dsimp only [s2]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; dsimp only [s1]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v2 l
  have hs3_v24 : ∀ l : Fin 64, s3.vgprs l 24 =
      (wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8) := by
    intro l; dsimp only [s3]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs2_v24 l, hs2_v2 l]
  have hs4_v24 : ∀ l : Fin 64, s4.vgprs l 24 =
      4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8)) := by
    intro l; dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs3_v24 l, Nat.shiftLeft_eq]
    ring
  have hs4_v22 : ∀ l : Fin 64, s4.vgprs l 22 = l.val / 8 := fun l => by
    dsimp only [s4, s3, s2, s1]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hInv.v22 l
  have hs4_v23 : ∀ l : Fin 64, s4.vgprs l 23 = l.val % 8 := fun l => by
    dsimp only [s4, s3, s2, s1]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hInv.v23 l
  have hs5_v28 : ∀ l : Fin 64, s5.vgprs l 28 = (l.val / 8) ^^^ (l.val % 8) := by
    intro l; dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs4_v22 l, hs4_v23 l]
    rfl
  have hs5_v22 : ∀ l : Fin 64, s5.vgprs l 22 = l.val / 8 := fun l => by
    dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs4_v22 l
  have hs6_v28 : ∀ l : Fin 64, s6.vgprs l 28 =
      (l.val / 8) * 8 + ((l.val / 8) ^^^ (l.val % 8)) := by
    intro l; dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs5_v22 l, hs5_v28 l, Nat.shiftLeft_eq]
  have hs7_v28 : ∀ l : Fin 64, s7.vgprs l 28 = swizzled8x8 l := by
    intro l; dsimp only [s7]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs6_v28 l, swizzled8x8, Nat.shiftLeft_eq]
    ring
  have hs7_v3 : ∀ l : Fin 64, s7.vgprs l 3 = (wgY * 8 + l.val / 8) * K := fun l => by
    dsimp only [s7, s6, s5, s4, s3, s2]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs1_v3 l
  have hs8_v25 : ∀ l : Fin 64, s8.vgprs l 25 = 4 * ((wgY * 8 + l.val / 8) * K) := by
    intro l; dsimp only [s8]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs7_v3 l, Nat.shiftLeft_eq]
    ring
  change GemmProlog3Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit s8
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, hInv.hbm_eq]
  · rw [hs8_s]; exact hInv.s4
  · rw [hs8_s]; exact hInv.s5
  · rw [hs8_s]; exact hInv.s6
  · rw [hs8_s]; exact hInv.s7
  · rw [hs8_s]; exact hInv.s8
  · rw [hs8_s]; exact hInv.s9
  · rw [hs8_s]; exact hInv.s10
  · rw [hs8_s]; exact hInv.s11
  · rw [hs8_s]; exact hInv.s20
  · rw [hs8_s]; exact hInv.s21
  · intro l; dsimp only [s8, s7, s6, s5, s4, s3]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs2_v2 l
  · intro l; dsimp only [s8]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs7_v3 l
  · intro l; dsimp only [s8, s7, s6, s5]
    rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]
    exact hs4_v24 l
  · exact hs8_v25
  · intro l; dsimp only [s8]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs7_v28 l
  · intro l; dsimp only [s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs,
        exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, hInv.a0 l]

private theorem gemmProlog4_spec (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64)
    (hInv : GemmProlog3Inv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit st) :
    GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit 0 (execGemmProlog4 st) := by
  let s1 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 26) [.imm 2, .reg (GRegSpan.v 2)]) st
  let s2 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v 4) 25 4 0) s1
  let s3 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v 6) 26 6 0) s2
  have hs1_s : s1.sgprs = st.sgprs := exec_vAluOp_v1_sgprs ..
  have hs2_s : s2.sgprs = s1.sgprs := exec_globalLoad_b32_v1_sgprs ..
  have hs3_s : s3.sgprs = st.sgprs := by
    dsimp only [s3]; rw [exec_globalLoad_b32_v1_sgprs, hs2_s, hs1_s]
  have hs1_hbm : s1.hbm = st.hbm := exec_vAluOp_v1_hbm ..
  have hs2_hbm : s2.hbm = s1.hbm := exec_globalLoad_b32_v1_hbm ..
  have hs3_hbm : s3.hbm = st.hbm := by
    dsimp only [s3]; rw [exec_globalLoad_b32_v1_hbm, hs2_hbm, hs1_hbm]
  have hs1_v26 : ∀ l : Fin 64, s1.vgprs l 26 = 4 * (wgX * 8 + l.val % 8) := by
    intro l; dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hInv.v2 l, Nat.shiftLeft_eq]
    ring
  have hs1_v25 : ∀ l : Fin 64, s1.vgprs l 25 = 4 * ((wgY * 8 + l.val / 8) * K) := fun l => by
    dsimp only [s1]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v25 l
  have hs2_v4 : ∀ l : Fin 64, s2.vgprs l 4 = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + 2 * 0)) := by
    intro l; dsimp only [s2]; rw [exec_globalLoad_b32_v1_vgpr_eq, hs1_hbm, hInv.hbm_eq, hs1_s,
        hInv.s4, hInv.s5, addr64_splitPtr64, Nat.add_zero, hs1_v25 l]
    congr 2
  have hs2_v26 : ∀ l : Fin 64, s2.vgprs l 26 = 4 * (wgX * 8 + l.val % 8) := fun l => by
    dsimp only [s2]; rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega)]; exact hs1_v26 l
  have hs3_v6 : ∀ l : Fin 64, s3.vgprs l 6 = hbmInit (bPtr + 4 * ((2 * 0) * N + (wgX * 8 + l.val % 8))) := by
    intro l; dsimp only [s3]; rw [exec_globalLoad_b32_v1_vgpr_eq, hs2_hbm, hs1_hbm, hInv.hbm_eq,
        hs2_s, hs1_s, hInv.s6, hInv.s7, addr64_splitPtr64, Nat.add_zero, hs2_v26 l]
    congr 2; ring
  change GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit 0 s3
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hs3_hbm, hInv.hbm_eq]
  · rw [hs3_s]; exact hInv.s4
  · rw [hs3_s]; exact hInv.s5
  · rw [hs3_s]; exact hInv.s6
  · rw [hs3_s]; exact hInv.s7
  · rw [hs3_s]; exact hInv.s8
  · rw [hs3_s]; exact hInv.s9
  · rw [hs3_s]; exact hInv.s10
  · rw [hs3_s]; exact hInv.s11
  · rw [hs3_s]; exact hInv.s20
  · rw [hs3_s]; exact hInv.s21
  · intro l; dsimp only [s3, s2, s1]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v2 l
  · intro l; dsimp only [s3, s2, s1]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v3 l
  · intro l; dsimp only [s3, s2, s1]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v24 l
  · intro l; dsimp only [s3, s2, s1]
    rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_globalLoad_b32_v1_vgpr_ne (hne := by omega),
        exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hInv.v28 l
  · intro l; dsimp only [s3]; rw [exec_globalLoad_b32_v1_vgpr_ne (hne := by omega)]; exact hs2_v4 l
  · exact hs3_v6
  · intro l; dsimp only [s3, s2, s1]
    rw [exec_globalLoad_b32_v1_agprs, exec_globalLoad_b32_v1_agprs, exec_vAluOp_v1_agprs, hInv.a0 l]
    simp

private structure GemmPhaseMid (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (i kCur kNext rA rB rANext rBNext offBase : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 aPtr).1
  s5 : st.sgprs 5 = (splitPtr64 aPtr).2
  s6 : st.sgprs 6 = (splitPtr64 bPtr).1
  s7 : st.sgprs 7 = (splitPtr64 bPtr).2
  s8 : st.sgprs 8 = (splitPtr64 cPtr).1
  s9 : st.sgprs 9 = (splitPtr64 cPtr).2
  s10 : st.sgprs 10 = N
  s11 : st.sgprs 11 = K
  s20 : st.sgprs 20 = i
  s21 : st.sgprs 21 = kHalf
  v2 : ∀ l : Fin 64, st.vgprs l 2 = wgX * 8 + l.val % 8
  v3 : ∀ l : Fin 64, st.vgprs l 3 = (wgY * 8 + l.val / 8) * K
  v24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))
  v28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l
  vCurA : ∀ l : Fin 64, st.vgprs l rA = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + kCur))
  vCurB : ∀ l : Fin 64, st.vgprs l rB = hbmInit (bPtr + 4 * (kCur * N + (wgX * 8 + l.val % 8)))
  vNextA : ∀ l : Fin 64, st.vgprs l rANext = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + kNext))
  vNextB : ∀ l : Fin 64, st.vgprs l rBNext = hbmInit (bPtr + 4 * (kNext * N + (wgX * 8 + l.val % 8)))
  a0 : ∀ l : Fin 64, st.agprs l 0 =
    ∑ k ∈ Finset.range kCur,
      hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
      hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))

private def execGemmPrefetch (immAdd rANext rBNext : ℕ) (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 2 65535)
  (execCdna3Instr (.globalLoad .b32 (GRegSpan.v rBNext) 26 6 0)
  (execCdna3Instr (.globalLoad .b32 (GRegSpan.v rANext) 25 4 0)
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 26) [.imm 2, .reg (GRegSpan.v 26)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 26) [.reg (GRegSpan.s 15), .reg (GRegSpan.v 2)])
  (execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 25)])
  (execCdna3Instr (.vAluOp .add (GRegSpan.v 25) [.reg (GRegSpan.s 14), .reg (GRegSpan.v 3)])
  (execCdna3Instr (.sMulI32 15 14 10)
  (execCdna3Instr (.sAddImmU32 14 14 immAdd)
  (execCdna3Instr (.sLshlB32 14 20 1) st)))))))))

private def execGemmCompute (rA rB rLdsA rLdsB offBase : ℕ) (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v rLdsA 2) (.v rLdsB 2) (.a 0 4))
  (execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsB) 28 (offBase + 256))
  (execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsA) 28 offBase)
  (execCdna3Instr .sBarrier
  (execCdna3Instr (.sWaitcnt 65535 0)
  (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rB) (offBase + 256))
  (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rA) offBase) st)))))))

private theorem gemmPrefetch_spec
    (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (i immAdd rA rB rANext rBNext offBase : ℕ)
    (hrA25 : rA ≠ 25) (hrA26 : rA ≠ 26)
    (hrB25 : rB ≠ 25) (hrB26 : rB ≠ 26)
    (hrA1 : rA ≠ rANext) (hrA2 : rA ≠ rBNext)
    (hrB1 : rB ≠ rANext) (hrB2 : rB ≠ rBNext)
    (hnext : rANext ≠ rBNext)
    (hrN2 : rANext ≠ 2) (hrN3 : rANext ≠ 3) (hrN24 : rANext ≠ 24) (hrN28 : rANext ≠ 28) (hrN26 : rANext ≠ 26)
    (hrB2' : rBNext ≠ 2) (hrB3' : rBNext ≠ 3) (hrB24 : rBNext ≠ 24) (hrB28 : rBNext ≠ 28)
    (st : Cdna3WaveState 64)
    (hbm_eq : st.hbm = hbmInit)
    (hs4 : st.sgprs 4 = (splitPtr64 aPtr).1) (hs5 : st.sgprs 5 = (splitPtr64 aPtr).2)
    (hs6 : st.sgprs 6 = (splitPtr64 bPtr).1) (hs7 : st.sgprs 7 = (splitPtr64 bPtr).2)
    (hs8 : st.sgprs 8 = (splitPtr64 cPtr).1) (hs9 : st.sgprs 9 = (splitPtr64 cPtr).2)
    (hs10 : st.sgprs 10 = N) (hs11 : st.sgprs 11 = K)
    (hs20 : st.sgprs 20 = i) (hs21 : st.sgprs 21 = kHalf)
    (hv2 : ∀ l : Fin 64, st.vgprs l 2 = wgX * 8 + l.val % 8)
    (hv3 : ∀ l : Fin 64, st.vgprs l 3 = (wgY * 8 + l.val / 8) * K)
    (hv24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8)))
    (hv28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l)
    (hvA : ∀ l : Fin 64, st.vgprs l rA = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + (2 * i + immAdd - 1))))
    (hvB : ∀ l : Fin 64, st.vgprs l rB = hbmInit (bPtr + 4 * ((2 * i + immAdd - 1) * N + (wgX * 8 + l.val % 8))))
    (ha0 : ∀ l : Fin 64, st.agprs l 0 =
      ∑ k ∈ Finset.range (2 * i + immAdd - 1),
        hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
        hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))) :
    GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i
      (2 * i + immAdd - 1) (2 * i + immAdd) rA rB rANext rBNext offBase
      (execGemmPrefetch immAdd rANext rBNext st) := by
  let s1 := execCdna3Instr (.sLshlB32 14 20 1) st
  let s2 := execCdna3Instr (.sAddImmU32 14 14 immAdd) s1
  let s3 := execCdna3Instr (.sMulI32 15 14 10) s2
  let s4 := execCdna3Instr (.vAluOp .add (GRegSpan.v 25) [.reg (GRegSpan.s 14), .reg (GRegSpan.v 3)]) s3
  let s5 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 25) [.imm 2, .reg (GRegSpan.v 25)]) s4
  let s6 := execCdna3Instr (.vAluOp .add (GRegSpan.v 26) [.reg (GRegSpan.s 15), .reg (GRegSpan.v 2)]) s5
  let s7 := execCdna3Instr (.vAluOp .shl (GRegSpan.v 26) [.imm 2, .reg (GRegSpan.v 26)]) s6
  let s8 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v rANext) 25 4 0) s7
  let s9 := execCdna3Instr (.globalLoad .b32 (GRegSpan.v rBNext) 26 6 0) s8
  let s10 := execCdna3Instr (.sWaitcnt 2 65535) s9
  have hs3_s_ne : ∀ r, r ≠ 14 → r ≠ 15 → s3.sgprs r = st.sgprs r := fun r h14 h15 => by
    dsimp only [s3, s2, s1]
    rw [exec_sMulI32_sgpr_ne (hne := h15), exec_sAddImmU32_sgpr_ne (hne := h14), exec_sLshlB32_sgpr_ne (hne := h14)]
  have hs3_14 : s3.sgprs 14 = 2 * i + immAdd := by
    dsimp only [s3, s2, s1]
    rw [exec_sMulI32_sgpr_ne (hne := by omega), exec_sAddImmU32_sgpr_eq,
        exec_sLshlB32_sgpr_eq, hs20, Nat.shiftLeft_eq]
    ring
  have hs3_15 : s3.sgprs 15 = (2 * i + immAdd) * N := by
    dsimp only [s3]
    rw [exec_sMulI32_sgpr_eq]
    have h2_14 : s2.sgprs 14 = 2 * i + immAdd := by
      dsimp only [s2, s1]; rw [exec_sAddImmU32_sgpr_eq, exec_sLshlB32_sgpr_eq, hs20, Nat.shiftLeft_eq]; ring
    have h2_10 : s2.sgprs 10 = N := by
      dsimp only [s2, s1]; rw [exec_sAddImmU32_sgpr_ne (hne := by omega), exec_sLshlB32_sgpr_ne (hne := by omega), hs10]
    rw [h2_14, h2_10]
  have hs10_s : s10.sgprs = s3.sgprs := by
    dsimp only [s10, s9, s8, s7, s6, s5, s4]
    rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_sgprs, exec_globalLoad_b32_v1_sgprs,
        exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
  have hs10_hbm : s10.hbm = st.hbm := by
    dsimp only [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_hbm, exec_globalLoad_b32_v1_hbm,
        exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_sMulI32_hbm, exec_sAddImmU32_hbm, exec_sLshlB32_hbm]
  have hs3_v : s3.vgprs = st.vgprs := by
    dsimp only [s3, s2, s1]; rw [exec_sMulI32_vgprs, exec_sAddImmU32_vgprs, exec_sLshlB32_vgprs]
  have hs4_v25 : ∀ l : Fin 64, s4.vgprs l 25 = (wgY * 8 + l.val / 8) * K + (2 * i + immAdd) := by
    intro l; dsimp only [s4]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s, hs3_14, hs3_v, hv3 l]
    ring
  have hs5_v25 : ∀ l : Fin 64, s5.vgprs l 25 = 4 * ((wgY * 8 + l.val / 8) * K + (2 * i + immAdd)) := by
    intro l; dsimp only [s5]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs4_v25 l, Nat.shiftLeft_eq]
    ring
  have hs5_v2 : ∀ l : Fin 64, s5.vgprs l 2 = wgX * 8 + l.val % 8 := fun l => by
    dsimp only [s5, s4]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega), hs3_v, hv2 l]
  have hs6_v26 : ∀ l : Fin 64, s6.vgprs l 26 = (2 * i + immAdd) * N + (wgX * 8 + l.val % 8) := by
    intro l; dsimp only [s6]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, GRegSpan.s]
    dsimp only [s5, s4]; rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, hs3_15, hs5_v2 l]
  have hs7_v26 : ∀ l : Fin 64, s7.vgprs l 26 = 4 * ((2 * i + immAdd) * N + (wgX * 8 + l.val % 8)) := by
    intro l; dsimp only [s7]; rw [exec_vAluOp_v1_vgpr_eq]
    simp only [evalValuOp, evalValuSrc, readSpanDword, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some, GRegSpan.v, hs6_v26 l, Nat.shiftLeft_eq]
    ring
  have hs7_sgprs : s7.sgprs = s3.sgprs := by
    dsimp only [s7, s6, s5, s4]
    rw [exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs, exec_vAluOp_v1_sgprs]
  have hs7_hbm : s7.hbm = st.hbm := by
    dsimp only [s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm, exec_vAluOp_v1_hbm,
        exec_sMulI32_hbm, exec_sAddImmU32_hbm, exec_sLshlB32_hbm]
  have hs7_v25 : ∀ l : Fin 64, s7.vgprs l 25 = 4 * ((wgY * 8 + l.val / 8) * K + (2 * i + immAdd)) := fun l => by
    dsimp only [s7, s6]; rw [exec_vAluOp_v1_vgpr_ne (hne := by omega), exec_vAluOp_v1_vgpr_ne (hne := by omega)]; exact hs5_v25 l
  have hs8_vN : ∀ l : Fin 64, s8.vgprs l rANext = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + (2 * i + immAdd))) := by
    intro l; dsimp only [s8]; rw [exec_globalLoad_b32_v1_vgpr_eq, hs7_hbm, hbm_eq, hs7_sgprs,
        hs3_s_ne 4 (by omega) (by omega), hs3_s_ne 5 (by omega) (by omega), hs4, hs5,
        addr64_splitPtr64, Nat.add_zero, hs7_v25 l]
  have hs8_v26 : ∀ l : Fin 64, s8.vgprs l 26 = 4 * ((2 * i + immAdd) * N + (wgX * 8 + l.val % 8)) := fun l => by
    dsimp only [s8]; rw [exec_globalLoad_b32_v1_vgpr_ne (hne := hrN26.symm)]; exact hs7_v26 l
  have hs9_vBN : ∀ l : Fin 64, s9.vgprs l rBNext = hbmInit (bPtr + 4 * ((2 * i + immAdd) * N + (wgX * 8 + l.val % 8))) := by
    intro l; dsimp only [s9]; rw [exec_globalLoad_b32_v1_vgpr_eq]
    have hs8_hbm : s8.hbm = st.hbm := by dsimp only [s8]; rw [exec_globalLoad_b32_v1_hbm, hs7_hbm]
    have hs8_sgprs : s8.sgprs = s3.sgprs := by dsimp only [s8]; rw [exec_globalLoad_b32_v1_sgprs, hs7_sgprs]
    rw [hs8_hbm, hbm_eq, hs8_sgprs, hs3_s_ne 6 (by omega) (by omega), hs3_s_ne 7 (by omega) (by omega),
        hs6, hs7, addr64_splitPtr64, Nat.add_zero, hs8_v26 l]
  have hkeep : ∀ r, r ≠ 25 → r ≠ 26 → r ≠ rANext → r ≠ rBNext →
      ∀ l : Fin 64, s10.vgprs l r = st.vgprs l r := fun r h25 h26 hNA hNB l => by
    dsimp only [s10, s9, s8, s7, s6, s5, s4]
    rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_vgpr_ne (hne := hNB),
        exec_globalLoad_b32_v1_vgpr_ne (hne := hNA), exec_vAluOp_v1_vgpr_ne (hne := h26),
        exec_vAluOp_v1_vgpr_ne (hne := h26), exec_vAluOp_v1_vgpr_ne (hne := h25),
        exec_vAluOp_v1_vgpr_ne (hne := h25), hs3_v]
  change GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i
      (2 * i + immAdd - 1) (2 * i + immAdd) rA rB rANext rBNext offBase s10
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hs10_hbm, hbm_eq]
  · rw [hs10_s, hs3_s_ne 4 (by omega) (by omega), hs4]
  · rw [hs10_s, hs3_s_ne 5 (by omega) (by omega), hs5]
  · rw [hs10_s, hs3_s_ne 6 (by omega) (by omega), hs6]
  · rw [hs10_s, hs3_s_ne 7 (by omega) (by omega), hs7]
  · rw [hs10_s, hs3_s_ne 8 (by omega) (by omega), hs8]
  · rw [hs10_s, hs3_s_ne 9 (by omega) (by omega), hs9]
  · rw [hs10_s, hs3_s_ne 10 (by omega) (by omega), hs10]
  · rw [hs10_s, hs3_s_ne 11 (by omega) (by omega), hs11]
  · rw [hs10_s, hs3_s_ne 20 (by omega) (by omega), hs20]
  · rw [hs10_s, hs3_s_ne 21 (by omega) (by omega), hs21]
  · intro l; rw [hkeep 2 (by omega) (by omega) hrN2.symm hrB2'.symm l]; exact hv2 l
  · intro l; rw [hkeep 3 (by omega) (by omega) hrN3.symm hrB3'.symm l]; exact hv3 l
  · intro l; rw [hkeep 24 (by omega) (by omega) hrN24.symm hrB24.symm l]; exact hv24 l
  · intro l; rw [hkeep 28 (by omega) (by omega) hrN28.symm hrB28.symm l]; exact hv28 l
  · intro l; rw [hkeep rA hrA25 hrA26 hrA1 hrA2 l]; exact hvA l
  · intro l; rw [hkeep rB hrB25 hrB26 hrB1 hrB2 l]; exact hvB l
  · intro l
    dsimp only [s10, s9]
    rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_vgpr_ne (hne := hnext)]
    exact hs8_vN l
  · intro l
    dsimp only [s10]
    rw [exec_sWaitcnt_eq]
    exact hs9_vBN l
  · intro l
    dsimp only [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_sWaitcnt_eq, exec_globalLoad_b32_v1_agprs, exec_globalLoad_b32_v1_agprs,
        exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs, exec_vAluOp_v1_agprs,
        exec_sMulI32_agprs, exec_sAddImmU32_agprs, exec_sLshlB32_agprs]
    exact ha0 l

private structure GemmMidInv (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (i kCur rA rB : ℕ) (st : Cdna3WaveState 64) : Prop where
  hbm_eq : st.hbm = hbmInit
  s4 : st.sgprs 4 = (splitPtr64 aPtr).1
  s5 : st.sgprs 5 = (splitPtr64 aPtr).2
  s6 : st.sgprs 6 = (splitPtr64 bPtr).1
  s7 : st.sgprs 7 = (splitPtr64 bPtr).2
  s8 : st.sgprs 8 = (splitPtr64 cPtr).1
  s9 : st.sgprs 9 = (splitPtr64 cPtr).2
  s10 : st.sgprs 10 = N
  s11 : st.sgprs 11 = K
  s20 : st.sgprs 20 = i
  s21 : st.sgprs 21 = kHalf
  v2 : ∀ l : Fin 64, st.vgprs l 2 = wgX * 8 + l.val % 8
  v3 : ∀ l : Fin 64, st.vgprs l 3 = (wgY * 8 + l.val / 8) * K
  v24 : ∀ l : Fin 64, st.vgprs l 24 = 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))
  v28 : ∀ l : Fin 64, st.vgprs l 28 = swizzled8x8 l
  vA : ∀ l : Fin 64, st.vgprs l rA = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + kCur))
  vB : ∀ l : Fin 64, st.vgprs l rB = hbmInit (bPtr + 4 * (kCur * N + (wgX * 8 + l.val % 8)))
  a0 : ∀ l : Fin 64, st.agprs l 0 =
    ∑ k ∈ Finset.range kCur,
      hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
      hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))

private theorem gemmCompute_spec
    (aPtr bPtr cPtr N K kHalf wgX wgY : ℕ) (hbmInit : ℕ → ℕ)
    (i kCur kNext rA rB rANext rBNext rLdsA rLdsB offBase : ℕ)
    (hk : kNext = kCur + 1)
    (hLdsAB : rLdsA ≠ rLdsB)
    (hLA2 : rLdsA ≠ 2) (hLA3 : rLdsA ≠ 3) (hLA24 : rLdsA ≠ 24) (hLA28 : rLdsA ≠ 28)
    (hLAN : rLdsA ≠ rANext) (hLABN : rLdsA ≠ rBNext)
    (hLB2 : rLdsB ≠ 2) (hLB3 : rLdsB ≠ 3) (hLB24 : rLdsB ≠ 24) (hLB28 : rLdsB ≠ 28)
    (hLBN : rLdsB ≠ rANext) (hLBBN : rLdsB ≠ rBNext)
    (st : Cdna3WaveState 64)
    (hMid : GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i kCur kNext rA rB rANext rBNext offBase st) :
    GemmMidInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i kNext rANext rBNext
      (execGemmCompute rA rB rLdsA rLdsB offBase st) := by
  let s1 := execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rA) offBase) st
  let s2 := execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rB) (offBase + 256)) s1
  let s3 := execCdna3Instr (.sWaitcnt 65535 0) s2
  let s4 := execCdna3Instr .sBarrier s3
  let s5 := execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsA) 28 offBase) s4
  let s6 := execCdna3Instr (.dsRead .b32 (GRegSpan.v rLdsB) 28 (offBase + 256)) s5
  let s7 := execCdna3Instr (.sWaitcnt 65535 0) s6
  let s8 := execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v rLdsA 2) (.v rLdsB 2) (.a 0 4)) s7
  have hs4_v : s4.vgprs = st.vgprs := by
    dsimp only [s4, s3, s2, s1]
    rw [exec_sBarrier_eq, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_vgprs, exec_dsWrite_b32_v1_vgprs]
  have hs2_lds : s2.lds =
      writeLanes
        (writeLanes st.lds (fun l => swizzled8x8 l + offBase) (fun l => st.vgprs l rA))
        (fun l => swizzled8x8 l + (offBase + 256)) (fun l => st.vgprs l rB) := by
    dsimp only [s2, s1]
    rw [exec_dsWrite_b32_v1_lds, exec_dsWrite_b32_v1_lds]
    have h1 : (fun l => (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rA) offBase) st).vgprs l 28 + (offBase + 256)) =
        (fun l => swizzled8x8 l + (offBase + 256)) := by
      funext l; rw [exec_dsWrite_b32_v1_vgprs, hMid.v28 l]
    have h2 : (fun l => (execCdna3Instr (.dsWrite .b32 28 (GRegSpan.v rA) offBase) st).vgprs l rB) =
        (fun l => st.vgprs l rB) := by
      funext l; rw [exec_dsWrite_b32_v1_vgprs]
    have h3 : (fun l => st.vgprs l 28 + offBase) = (fun l => swizzled8x8 l + offBase) := by
      funext l; rw [hMid.v28 l]
    rw [h1, h2, h3]
  have hs4_lds : s4.lds = s2.lds := by
    dsimp only [s4, s3]; rw [exec_sBarrier_eq, exec_sWaitcnt_eq]
  have hs5_vLA : ∀ l : Fin 64, s5.vgprs l rLdsA = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + kCur)) := by
    intro l; dsimp only [s5]
    rw [exec_dsRead_b32_v1_vgpr_eq, hs4_lds, hs2_lds, hs4_v, hMid.v28 l]
    rw [writeLanes_outside (hout := fun l' => by have := swizzled8x8_lt_256 l; omega)]
    rw [writeLanes_eq_of_inj (hinj := fun a b hab => swizzled8x8_inj a b (by omega))]
    exact hMid.vCurA l
  have hs5_v28 : ∀ l : Fin 64, s5.vgprs l 28 = swizzled8x8 l := fun l => by
    dsimp only [s5]; rw [exec_dsRead_b32_v1_vgpr_ne (hne := hLA28.symm), hs4_v, hMid.v28 l]
  have hs5_lds : s5.lds = s2.lds := by
    dsimp only [s5]; rw [exec_dsRead_b32_v1_lds, hs4_lds]
  have hs6_vLB : ∀ l : Fin 64, s6.vgprs l rLdsB = hbmInit (bPtr + 4 * (kCur * N + (wgX * 8 + l.val % 8))) := by
    intro l; dsimp only [s6]
    rw [exec_dsRead_b32_v1_vgpr_eq, hs5_lds, hs2_lds, hs5_v28 l]
    rw [writeLanes_eq_of_inj (hinj := fun a b hab => swizzled8x8_inj a b (by omega))]
    exact hMid.vCurB l
  have hs8_hbm : s8.hbm = hbmInit := by
    dsimp only [s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vMfma_a_hbm, exec_sWaitcnt_eq, exec_dsRead_b32_v1_hbm, exec_dsRead_b32_v1_hbm,
        exec_sBarrier_eq, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_hbm, exec_dsWrite_b32_v1_hbm, hMid.hbm_eq]
  have hs8_sgprs : s8.sgprs = st.sgprs := by
    dsimp only [s8, s7, s6, s5, s4, s3, s2, s1]
    rw [exec_vMfma_a_sgprs, exec_sWaitcnt_eq, exec_dsRead_b32_v1_sgprs, exec_dsRead_b32_v1_sgprs,
        exec_sBarrier_eq, exec_sWaitcnt_eq, exec_dsWrite_b32_v1_sgprs, exec_dsWrite_b32_v1_sgprs]
  have hkeep : ∀ r, r ≠ rLdsA → r ≠ rLdsB → ∀ l : Fin 64, s8.vgprs l r = st.vgprs l r := fun r hA hB l => by
    dsimp only [s8, s7, s6, s5]
    rw [exec_vMfma_a_vgprs, exec_sWaitcnt_eq,
        exec_dsRead_b32_v1_vgpr_ne (hne := hB), exec_dsRead_b32_v1_vgpr_ne (hne := hA), hs4_v]
  have hs8_a0 : ∀ l : Fin 64, s8.agprs l 0 =
      ∑ k ∈ Finset.range kNext,
        hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
        hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8))) := by
    intro l; dsimp only [s8]
    rw [exec_vMfma_a_agpr_eq]
    simp only [readSpanDword, GRegSpan.a, GRegSpan.v, Nat.add_zero]
    dsimp only [s7]
    rw [exec_sWaitcnt_eq]
    have hs6_a0 : s6.agprs l 0 = st.agprs l 0 := by
      dsimp only [s6, s5, s4, s3, s2, s1]
      rw [exec_dsRead_b32_v1_agprs, exec_dsRead_b32_v1_agprs, exec_sBarrier_eq,
          exec_sWaitcnt_eq, exec_dsWrite_b32_v1_agprs, exec_dsWrite_b32_v1_agprs]
    have hs6_LA : s6.vgprs l rLdsA = hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + kCur)) := by
      dsimp only [s6]; rw [exec_dsRead_b32_v1_vgpr_ne (hne := hLdsAB)]; exact hs5_vLA l
    rw [hs6_a0, hs6_LA, hs6_vLB l, hMid.a0 l, hk, Finset.sum_range_succ]
  change GemmMidInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i kNext rANext rBNext s8
  refine ⟨hs8_hbm, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hs8_a0⟩
  · rw [hs8_sgprs]; exact hMid.s4
  · rw [hs8_sgprs]; exact hMid.s5
  · rw [hs8_sgprs]; exact hMid.s6
  · rw [hs8_sgprs]; exact hMid.s7
  · rw [hs8_sgprs]; exact hMid.s8
  · rw [hs8_sgprs]; exact hMid.s9
  · rw [hs8_sgprs]; exact hMid.s10
  · rw [hs8_sgprs]; exact hMid.s11
  · rw [hs8_sgprs]; exact hMid.s20
  · rw [hs8_sgprs]; exact hMid.s21
  · intro l; rw [hkeep 2 hLA2.symm hLB2.symm l]; exact hMid.v2 l
  · intro l; rw [hkeep 3 hLA3.symm hLB3.symm l]; exact hMid.v3 l
  · intro l; rw [hkeep 24 hLA24.symm hLB24.symm l]; exact hMid.v24 l
  · intro l; rw [hkeep 28 hLA28.symm hLB28.symm l]; exact hMid.v28 l
  · intro l; rw [hkeep rANext hLAN.symm hLBN.symm l]; exact hMid.vNextA l
  · intro l; rw [hkeep rBNext hLABN.symm hLBBN.symm l]; exact hMid.vNextB l

private theorem gemmPhase0_step
    (aPtr bPtr cPtr N K kHalf wgX wgY i base exitId : ℕ) (hbmInit : ℕ → ℕ)
    (st : Cdna3WaveState 64)
    (hInv : GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i st)
    (hm : ProgBlocksMatch TiledMfmaGemm.compiled base (compileStmtAux base exitId gemmPhase0Stmt)) :
    let stM := execGemmCompute 4 6 12 14 0 (execGemmPrefetch 1 8 10 st)
    GemmMidInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i + 1) 8 10 stM ∧
    Cdna3CfgSteps TiledMfmaGemm.compiled base st exitId stM := by
  have hMid : GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i) (2 * i + 1) 4 6 8 10 0
      (execGemmPrefetch 1 8 10 st) := by
    have hkSub : 2 * i + 1 - 1 = 2 * i := Nat.add_sub_cancel (2 * i) 1
    simpa [hkSub] using gemmPrefetch_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
      i 1 4 6 8 10 0
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      st hInv.hbm_eq hInv.s4 hInv.s5 hInv.s6 hInv.s7 hInv.s8 hInv.s9 hInv.s10 hInv.s11 hInv.s20 hInv.s21
      hInv.v2 hInv.v3 hInv.v24 hInv.v28
      (by simpa [hkSub] using hInv.v4) (by simpa [hkSub] using hInv.v6) (by simpa [hkSub] using hInv.a0)
  have hOut : GemmMidInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i + 1) 8 10
      (execGemmCompute 4 6 12 14 0 (execGemmPrefetch 1 8 10 st)) :=
    gemmCompute_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
      i (2 * i) (2 * i + 1) 4 6 8 10 12 14 0 rfl
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      (execGemmPrefetch 1 8 10 st) hMid
  refine ⟨hOut, ?_⟩
  unfold gemmPhase0Stmt at hm
  unfold execGemmCompute execGemmPrefetch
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

private theorem gemmPhase1_step
    (aPtr bPtr cPtr N K kHalf wgX wgY i base exitId : ℕ) (hbmInit : ℕ → ℕ)
    (stM : Cdna3WaveState 64)
    (hMid : GemmMidInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i + 1) 8 10 stM)
    (hm : ProgBlocksMatch TiledMfmaGemm.compiled base (compileStmtAux base exitId gemmPhase1Stmt)) :
    let stN := execGemmCompute 8 10 16 18 512 (execGemmPrefetch 2 4 6 stM)
    GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit (i + 1) (execCdna3Instr (.sAddImm1U32 20 20) stN) ∧
    Cdna3CfgSteps TiledMfmaGemm.compiled base stM exitId stN := by
  have hkSub : 2 * i + 2 - 1 = 2 * i + 1 := by omega
  have hP := gemmPrefetch_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
    i 2 8 10 4 6 512
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    stM hMid.hbm_eq hMid.s4 hMid.s5 hMid.s6 hMid.s7 hMid.s8 hMid.s9 hMid.s10 hMid.s11 hMid.s20 hMid.s21
    hMid.v2 hMid.v3 hMid.v24 hMid.v28
    (by simpa [hkSub] using hMid.vA) (by simpa [hkSub] using hMid.vB) (by simpa [hkSub] using hMid.a0)
  have hPhaseMid : GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i + 1) (2 * i + 2) 8 10 4 6 512
      (execGemmPrefetch 2 4 6 stM) := by
    simpa [hkSub] using hP
  have hComp := gemmCompute_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
    i (2 * i + 1) (2 * i + 2) 8 10 4 6 16 18 512 (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (execGemmPrefetch 2 4 6 stM) hPhaseMid
  have h2succ : 2 * i + 2 = 2 * (i + 1) := by omega
  let stN := execGemmCompute 8 10 16 18 512 (execGemmPrefetch 2 4 6 stM)
  have hInvNext : GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit (i + 1)
      (execCdna3Instr (.sAddImm1U32 20 20) stN) := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [exec_sAddImm1U32_hbm]; exact hComp.hbm_eq
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s4
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s5
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s6
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s7
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s8
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s9
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s10
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s11
    · rw [exec_sAddImm1U32_sgpr_eq, hComp.s20]
    · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s21
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v2 l
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v3 l
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v24 l
    · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v28 l
    · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vA l
    · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vB l
    · intro l; rw [exec_sAddImm1U32_agprs, ← h2succ]; exact hComp.a0 l
  refine ⟨hInvNext, ?_⟩
  unfold gemmPhase1Stmt at hm
  unfold execGemmCompute execGemmPrefetch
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

private def execGemmEpilog (st : Cdna3WaveState 64) : Cdna3WaveState 64 :=
  execCdna3Instr (.sWaitcnt 0 65535)
  (execCdna3Instr (.globalStore .b32 (GRegSpan.a 0 1) 24 8 0)
  (execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 4 2) (.v 6 2) (.a 0 4))
  (execCdna3Instr (.sWaitcnt 0 65535) st)))

private theorem gemmEpilog_step
    (aPtr bPtr cPtr N K kHalf wgX wgY base exitId : ℕ) (hbmInit : ℕ → ℕ)
    (hN : 8 ≤ N) (stN : Cdna3WaveState 64)
    (hInvN : GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit kHalf stN)
    (hm : ProgBlocksMatch TiledMfmaGemm.compiled base (compileStmtAux base exitId gemmEpilogStmt)) :
    let stF := execGemmEpilog stN
    ((∀ l : Fin 64,
        stF.hbm (cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) =
          ∑ k ∈ Finset.range (2 * kHalf + 1),
            hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
            hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))) ∧
      (∀ memAddr : ℕ,
        (∀ l : Fin 64, memAddr ≠ cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) →
        stF.hbm memAddr = hbmInit memAddr)) ∧
    Cdna3CfgSteps TiledMfmaGemm.compiled base stN exitId stF := by
  let s1 := execCdna3Instr (.sWaitcnt 0 65535) stN
  let s2 := execCdna3Instr (.vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 4 2) (.v 6 2) (.a 0 4)) s1
  let s3 := execCdna3Instr (.globalStore .b32 (GRegSpan.a 0 1) 24 8 0) s2
  let s4 := execCdna3Instr (.sWaitcnt 0 65535) s3
  have hs2_a0 : ∀ l : Fin 64, s2.agprs l 0 =
      ∑ k ∈ Finset.range (2 * kHalf + 1),
        hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
        hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8))) := by
    intro l; dsimp only [s2]
    rw [exec_vMfma_a_agpr_eq]
    simp only [readSpanDword, GRegSpan.a, GRegSpan.v, Nat.add_zero]
    dsimp only [s1]
    rw [exec_sWaitcnt_eq, hInvN.a0 l, hInvN.v4 l, hInvN.v6 l, Finset.sum_range_succ]
  have hs2_hbm : s2.hbm = hbmInit := by
    dsimp only [s2, s1]; rw [exec_vMfma_a_hbm, exec_sWaitcnt_eq, hInvN.hbm_eq]
  have hs2_s8 : s2.sgprs 8 = (splitPtr64 cPtr).1 := by
    dsimp only [s2, s1]; rw [exec_vMfma_a_sgprs, exec_sWaitcnt_eq, hInvN.s8]
  have hs2_s9 : s2.sgprs 9 = (splitPtr64 cPtr).2 := by
    dsimp only [s2, s1]; rw [exec_vMfma_a_sgprs, exec_sWaitcnt_eq, hInvN.s9]
  have hs2_v24 : ∀ l : Fin 64, s2.vgprs l 24 = 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8)) := fun l => by
    dsimp only [s2, s1]; rw [exec_vMfma_a_vgprs, exec_sWaitcnt_eq, hInvN.v24 l]
  have hs4_hbm : s4.hbm =
      writeLanes hbmInit
        (fun l => cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8)))
        (fun l => s2.agprs l 0) := by
    dsimp only [s4, s3]
    rw [exec_sWaitcnt_eq, exec_globalStore_b32_a_hbm, hs2_hbm]
    have haddr : (fun l => addr64 (s2.sgprs 8) (s2.sgprs (8 + 1)) + 0 + s2.vgprs l 24) =
        (fun l => cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) := by
      funext l; rw [hs2_s8, hs2_s9, addr64_splitPtr64, Nat.add_zero, hs2_v24 l]
    rw [haddr]
  have hPost : (∀ l : Fin 64,
        s4.hbm (cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) =
          ∑ k ∈ Finset.range (2 * kHalf + 1),
            hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
            hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))) ∧
      (∀ memAddr : ℕ,
        (∀ l : Fin 64, memAddr ≠ cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) →
        s4.hbm memAddr = hbmInit memAddr) := by
    refine ⟨fun l => ?_, fun memAddr hOut => ?_⟩
    · rw [hs4_hbm, writeLanes_eq_of_inj (hinj := gemmOutAddr_inj cPtr N wgX wgY hN), hs2_a0 l]
    · rw [hs4_hbm, writeLanes_outside (hout := fun l => (hOut l).symm)]
  refine ⟨hPost, ?_⟩
  unfold gemmEpilogStmt at hm
  change Cdna3CfgSteps TiledMfmaGemm.compiled base stN exitId s4
  dsimp only [s4, s3, s2, s1]
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  refine compileStmtAux_steps_seq_atomic hm rfl rfl fun hm => ?_
  exact compileStmtAux_steps_atomicInstr rfl rfl hm _

/-- Direct compiled machine-code to HBM refinement theorem for `TiledMfmaGemm`:
executing `Cdna3CfgExec TiledMfmaGemm.compiled` from AMDHSA ABI initial wave state with
kernargs `(A_ptr, B_ptr, C_ptr, N, K, k_half)` and workgroup IDs `(wgX, wgY)` writes the exact
inner product over `2 * kHalf + 1` steps into each `C` tile lane and preserves all HBM outside it. -/
theorem gemm_machine_refines_hbm
    (aPtr bPtr cPtr N K kHalf wgX wgY wgZ : ℕ)
    (hbmInit : ℕ → ℕ)
    (hN : 8 ≤ N) :
    ∃ stF : Cdna3WaveState 64,
      (∀ l : Fin 64,
        stF.hbm (cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) =
          ∑ k ∈ Finset.range (2 * kHalf + 1),
            hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
            hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))) ∧
      (∀ memAddr : ℕ,
        (∀ l : Fin 64, memAddr ≠ cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) →
        stF.hbm memAddr = hbmInit memAddr) ∧
      Cdna3CfgExec TiledMfmaGemm.compiled
        (abiInitWaveState 64 TiledMfmaGemm.kernel.abi hbmInit
          (mkKernarg aPtr bPtr cPtr N K kHalf) wgX wgY wgZ)
        stF := by
  let ka := mkKernarg aPtr bPtr cPtr N K kHalf
  let st₀ := abiInitWaveState 64 TiledMfmaGemm.kernel.abi hbmInit ka wgX wgY wgZ
  let Post : Cdna3WaveState 64 → Prop := fun stF =>
    (∀ l : Fin 64,
      stF.hbm (cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) =
        ∑ k ∈ Finset.range (2 * kHalf + 1),
          hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
          hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))) ∧
    (∀ memAddr : ℕ,
      (∀ l : Fin 64, memAddr ≠ cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) →
      stF.hbm memAddr = hbmInit memAddr)
  have hEx := compileKernel_exec_of_exists TiledMfmaGemm.kernel (st₀ := st₀) (Post := Post) ?_
  · rcases hEx with ⟨stF, ⟨hOut, hFrame⟩, hExec⟩
    exact ⟨stF, hOut, hFrame, hExec⟩
  intro hm
  change ProgBlocksMatch TiledMfmaGemm.compiled 0
      (compileStmtAux 0 (compileStmtLen TiledMfmaGemm.body) TiledMfmaGemm.body) at hm
  change ProgBlocksMatch TiledMfmaGemm.compiled 0
      (compileStmtAux 0 (compileStmtLen TiledMfmaGemm.body)
        (.ctaGrid "gemm_grid" _ 4
          (.pingPong "k_double_buf" 20 21 _
            gemmPrologStmt gemmPhase0Stmt gemmPhase1Stmt gemmEpilogStmt))) at hm
  rw [compileStmtAux_ctaGrid] at hm
  let stPr := execGemmProlog4 (execGemmProlog3 (execGemmProlog2 (execGemmProlog1 st₀)))
  have hPrologInit : GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit 0 stPr :=
    gemmProlog4_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit _
      (gemmProlog3_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit _
        (gemmProlog2_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit _
          (gemmProlog1_spec aPtr bPtr cPtr N K kHalf wgX wgY wgZ hbmInit)))
  refine compileStmtAux_steps_pingPong hm
      (GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit) kHalf st₀ stPr
      (fun hmPr => gemmProlog_cfg 0 (0 + compileStmtLen gemmPrologStmt) st₀ hmPr)
      hPrologInit ?_ ?_ Post ?_
  · intro i hi st hInv
    refine ⟨by rw [hInv.s20, hInv.s21]; exact hi, ?_⟩
    have hInvT : GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i { st with scc := true } :=
      ⟨hInv.hbm_eq, hInv.s4, hInv.s5, hInv.s6, hInv.s7, hInv.s8, hInv.s9, hInv.s10, hInv.s11,
       hInv.s20, hInv.s21, hInv.v2, hInv.v3, hInv.v24, hInv.v28, hInv.v4, hInv.v6, hInv.a0⟩
    let stM := execGemmCompute 4 6 12 14 0 (execGemmPrefetch 1 8 10 { st with scc := true })
    let stN := execGemmCompute 8 10 16 18 512 (execGemmPrefetch 2 4 6 stM)
    refine ⟨stM, stN, ?_, ?_, ?_⟩
    · intro hm0
      exact (gemmPhase0_step aPtr bPtr cPtr N K kHalf wgX wgY i _ _ hbmInit { st with scc := true } hInvT hm0).2
    · intro hm1
      have hMid : GemmMidInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i + 1) 8 10 stM := by
        have hMid0 : GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i) (2 * i + 1) 4 6 8 10 0
            (execGemmPrefetch 1 8 10 { st with scc := true }) := by
          have hkSub : 2 * i + 1 - 1 = 2 * i := Nat.add_sub_cancel (2 * i) 1
          simpa [hkSub] using gemmPrefetch_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
            i 1 4 6 8 10 0
            (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
            (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
            { st with scc := true } hInvT.hbm_eq hInvT.s4 hInvT.s5 hInvT.s6 hInvT.s7 hInvT.s8 hInvT.s9
            hInvT.s10 hInvT.s11 hInvT.s20 hInvT.s21 hInvT.v2 hInvT.v3 hInvT.v24 hInvT.v28
            (by simpa [hkSub] using hInvT.v4) (by simpa [hkSub] using hInvT.v6) (by simpa [hkSub] using hInvT.a0)
        exact gemmCompute_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
          i (2 * i) (2 * i + 1) 4 6 8 10 12 14 0 rfl
          (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
          (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
          (execGemmPrefetch 1 8 10 { st with scc := true }) hMid0
      exact (gemmPhase1_step aPtr bPtr cPtr N K kHalf wgX wgY i _ _ hbmInit stM hMid hm1).2
    · have hkSub0 : 2 * i + 1 - 1 = 2 * i := Nat.add_sub_cancel (2 * i) 1
      have hMid0 : GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i) (2 * i + 1) 4 6 8 10 0
          (execGemmPrefetch 1 8 10 { st with scc := true }) := by
        simpa [hkSub0] using gemmPrefetch_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
          i 1 4 6 8 10 0
          (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
          (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
          { st with scc := true } hInvT.hbm_eq hInvT.s4 hInvT.s5 hInvT.s6 hInvT.s7 hInvT.s8 hInvT.s9
          hInvT.s10 hInvT.s11 hInvT.s20 hInvT.s21 hInvT.v2 hInvT.v3 hInvT.v24 hInvT.v28
          (by simpa [hkSub0] using hInvT.v4) (by simpa [hkSub0] using hInvT.v6) (by simpa [hkSub0] using hInvT.a0)
      have hMid := gemmCompute_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
        i (2 * i) (2 * i + 1) 4 6 8 10 12 14 0 rfl
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (execGemmPrefetch 1 8 10 { st with scc := true }) hMid0
      have hkSub1 : 2 * i + 2 - 1 = 2 * i + 1 := by omega
      have hP1 := gemmPrefetch_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
        i 2 8 10 4 6 512
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        stM hMid.hbm_eq hMid.s4 hMid.s5 hMid.s6 hMid.s7 hMid.s8 hMid.s9 hMid.s10 hMid.s11 hMid.s20 hMid.s21
        hMid.v2 hMid.v3 hMid.v24 hMid.v28
        (by simpa [hkSub1] using hMid.vA) (by simpa [hkSub1] using hMid.vB) (by simpa [hkSub1] using hMid.a0)
      have hPhaseMid1 : GemmPhaseMid aPtr bPtr cPtr N K kHalf wgX wgY hbmInit i (2 * i + 1) (2 * i + 2) 8 10 4 6 512
          (execGemmPrefetch 2 4 6 stM) := by
        simpa [hkSub1] using hP1
      have hComp := gemmCompute_spec aPtr bPtr cPtr N K kHalf wgX wgY hbmInit
        i (2 * i + 1) (2 * i + 2) 8 10 4 6 16 18 512 (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (execGemmPrefetch 2 4 6 stM) hPhaseMid1
      have h2succ : 2 * i + 2 = 2 * (i + 1) := by omega
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [exec_sAddImm1U32_hbm]; exact hComp.hbm_eq
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s4
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s5
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s6
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s7
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s8
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s9
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s10
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s11
      · rw [exec_sAddImm1U32_sgpr_eq, hComp.s20]
      · rw [exec_sAddImm1U32_sgpr_ne (hne := by omega)]; exact hComp.s21
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v2 l
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v3 l
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v24 l
      · intro l; rw [exec_sAddImm1U32_vgprs]; exact hComp.v28 l
      · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vA l
      · intro l; rw [exec_sAddImm1U32_vgprs, ← h2succ]; exact hComp.vB l
      · intro l; rw [exec_sAddImm1U32_agprs, ← h2succ]; exact hComp.a0 l
  · intro st hInv; rw [hInv.s20, hInv.s21]; exact Nat.lt_irrefl kHalf
  · intro stN hInvN hmEp
    have hInvN' : GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit kHalf { stN with scc := false } :=
      ⟨hInvN.hbm_eq, hInvN.s4, hInvN.s5, hInvN.s6, hInvN.s7, hInvN.s8, hInvN.s9, hInvN.s10, hInvN.s11,
       hInvN.s20, hInvN.s21, hInvN.v2, hInvN.v3, hInvN.v24, hInvN.v28, hInvN.v4, hInvN.v6, hInvN.a0⟩
    have hE := gemmEpilog_step aPtr bPtr cPtr N K kHalf wgX wgY _ _ hbmInit hN { stN with scc := false } hInvN' hmEp
    exact ⟨execGemmEpilog { stN with scc := false }, hE.1, hE.2⟩

/-- End-to-end functional correctness specification combining machine-code HBM refinement
with the algebraic block-tiled GEMM equivalence. -/
theorem gemm_spec :
    (∀ (aPtr bPtr cPtr N K kHalf wgX wgY wgZ : ℕ) (hbmInit : ℕ → ℕ), 8 ≤ N →
      ∃ stF : Cdna3WaveState 64,
        (∀ l : Fin 64,
          stF.hbm (cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) =
            ∑ k ∈ Finset.range (2 * kHalf + 1),
              hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + k)) *
              hbmInit (bPtr + 4 * (k * N + (wgX * 8 + l.val % 8)))) ∧
        (∀ memAddr : ℕ,
          (∀ l : Fin 64, memAddr ≠ cPtr + 4 * ((wgY * 8 + l.val / 8) * N + (wgX * 8 + l.val % 8))) →
          stF.hbm memAddr = hbmInit memAddr) ∧
        Cdna3CfgExec TiledMfmaGemm.compiled
          (abiInitWaveState 64 TiledMfmaGemm.kernel.abi hbmInit
            (mkKernarg aPtr bPtr cPtr N K kHalf) wgX wgY wgZ)
          stF) ∧
    (∀ {α : Type} [CommSemiring α] {M N K B : ℕ} (hK : K = (K / B) * B)
      (A : Fin M → Fin K → α) (Bmat : Fin K → Fin N → α) (i : Fin M) (j : Fin N),
      tiledMatmulDiv hK A Bmat i j = matmulSpec A Bmat i j) :=
  ⟨fun aPtr bPtr cPtr N K kHalf wgX wgY wgZ hbmInit hN =>
     gemm_machine_refines_hbm aPtr bPtr cPtr N K kHalf wgX wgY wgZ hbmInit hN,
   fun hK A Bmat i j => tiledMatmulDiv_eq_matmulSpec hK A Bmat i j⟩

/-- Proof-carrying `VerifiedKernel` record consumed by `rooflean_emit`. -/
def verified : VerifiedKernel where
  kernel := TiledMfmaGemm.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := gemm_spec

/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end TiledMfmaGemm

end RoofLean.Examples
