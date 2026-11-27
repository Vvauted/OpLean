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
  have hMain : ∃ stF, Cdna3CfgExec TiledMfmaGemm.compiled st₀ stF ∧ Post stF := by
    dsimp only [st₀, ka, Post]
    apply RoofWP.to_cfgExec TiledMfmaGemm.kernel
    roof_exec [mkKernarg]
    refine RoofWP.pingPong (GemmInv aPtr bPtr cPtr N K kHalf wgX wgY hbmInit) kHalf ?_ ?_ ?_ ?_
    · roof_exec [mkKernarg]
      roof_struct
      · simp only [swizzled8x8]; ring
      · congr 2; ring
      · congr 2; ring
      · simp
    · intro i hi st hInv
      refine ⟨by roof_simp [hInv.s20, hInv.s21]; exact hi, ?_⟩
      roof_exec [hInv.hbm_eq, hInv.s4, hInv.s5, hInv.s6, hInv.s7, hInv.s10, hInv.s11,
        hInv.s20, hInv.v2, hInv.v3, hInv.v24, hInv.v28, hInv.v4, hInv.v6, hInv.a0]
      roof_frame hInv
      · congr 2; ring
      · congr 2; ring
      · have hLA0 :
            writeLanes
              (writeLanes st.lds (fun l => swizzled8x8 l)
                (fun l => hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + 2 * i))))
              (fun l => swizzled8x8 l + 256)
              (fun l => hbmInit (bPtr + 4 * ((2 * i) * N + (wgX * 8 + l.val % 8))))
              (swizzled8x8 l) =
            hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + 2 * i)) := by
          rw [writeLanes_outside (hout := fun l' => by have := swizzled8x8_lt_256 l; omega)]
          exact writeLanes_eq_of_inj _ _ _ swizzled8x8_inj l
        have hLB0 :
            writeLanes
              (writeLanes st.lds (fun l => swizzled8x8 l)
                (fun l => hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + 2 * i))))
              (fun l => swizzled8x8 l + 256)
              (fun l => hbmInit (bPtr + 4 * ((2 * i) * N + (wgX * 8 + l.val % 8))))
              (swizzled8x8 l + 256) =
            hbmInit (bPtr + 4 * ((2 * i) * N + (wgX * 8 + l.val % 8))) :=
          writeLanes_eq_of_inj _ _ _ (fun a b hab => swizzled8x8_inj a b (by omega)) l
        have hLA1 :
            writeLanes
              (writeLanes
                (writeLanes
                  (writeLanes st.lds (fun l => swizzled8x8 l)
                    (fun l => hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + 2 * i))))
                  (fun l => swizzled8x8 l + 256)
                  (fun l => hbmInit (bPtr + 4 * ((2 * i) * N + (wgX * 8 + l.val % 8)))))
                (fun l => swizzled8x8 l + 512)
                (fun l => hbmInit (aPtr + (i * 2 + 1 + (wgY * 8 + l.val / 8) * K) * 4)))
              (fun l => swizzled8x8 l + 768)
              (fun l => hbmInit (bPtr + ((i * 2 + 1) * N + (wgX * 8 + l.val % 8)) * 4))
              (swizzled8x8 l + 512) =
            hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + (2 * i + 1))) := by
          rw [writeLanes_outside (hout := fun l' => by have := swizzled8x8_lt_256 l; omega)]
          rw [writeLanes_eq_of_inj _ _ _ (fun a b hab => swizzled8x8_inj a b (by omega)) l]
          congr 2; ring
        have hLB1 :
            writeLanes
              (writeLanes
                (writeLanes
                  (writeLanes st.lds (fun l => swizzled8x8 l)
                    (fun l => hbmInit (aPtr + 4 * ((wgY * 8 + l.val / 8) * K + 2 * i))))
                  (fun l => swizzled8x8 l + 256)
                  (fun l => hbmInit (bPtr + 4 * ((2 * i) * N + (wgX * 8 + l.val % 8)))))
                (fun l => swizzled8x8 l + 512)
                (fun l => hbmInit (aPtr + (i * 2 + 1 + (wgY * 8 + l.val / 8) * K) * 4)))
              (fun l => swizzled8x8 l + 768)
              (fun l => hbmInit (bPtr + ((i * 2 + 1) * N + (wgX * 8 + l.val % 8)) * 4))
              (swizzled8x8 l + 768) =
            hbmInit (bPtr + 4 * ((2 * i + 1) * N + (wgX * 8 + l.val % 8))) := by
          rw [writeLanes_eq_of_inj _ _ _ (fun a b hab => swizzled8x8_inj a b (by omega)) l]
          congr 2; ring
        rw [hLA0, hLB0, hLA1, hLB1]
        rw [show 2 * (i + 1) = (2 * i + 1) + 1 by ring, Finset.sum_range_succ, Finset.sum_range_succ]
    · intro st hInv; rw [hInv.s20, hInv.s21]; exact Nat.lt_irrefl kHalf
    · intro stN hInvN
      roof_exec [hInvN.hbm_eq, hInvN.s8, hInvN.s9, hInvN.v24, hInvN.v4, hInvN.v6, hInvN.a0]
      refine ⟨fun l => ?_, fun memAddr hOut => ?_⟩
      · rw [writeLanes_eq_of_inj _ _ _ (gemmOutAddr_inj cPtr N wgX wgY hN) l, Finset.sum_range_succ]
      · exact writeLanes_outside _ _ _ (fun l heq => hOut l heq.symm)
  obtain ⟨stF, hExec, hOut, hFrame⟩ := hMain
  exact ⟨stF, hOut, hFrame, hExec⟩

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
