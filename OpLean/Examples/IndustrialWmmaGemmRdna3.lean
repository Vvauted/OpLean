/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Syntax
public import OpLean.Lang.Tactic
public import OpLean.Lang.WorkgroupSem
public import OpLean.Examples.TiledWmmaGemmRdna3

/-!
# Verified Industrial Multi-Wave RDNA3 (`gfx1100`) WMMA GEMM (`IndustrialWmmaGemmRdna3`)

Industrial-grade AMDHSA Wave32 (`gfx1100`, AMD Radeon RX 7900 XT) `128×128×32` workgroup-tiled
BF16→FP32 tensor-core GEMM (`C[M, N] = A[M, K] × B[K, N]`, TN layout):
* **8 Wave32s per workgroup** (`block_dim := (256, 1, 1)`), 2D workgroup grid `(M/128) × (N/128)`.
* **16KB double-buffered XOR-swizzled LDS** (`lds := 16384`, stages `0/4096` and `8192/12288`)
  shared cooperatively across all 8 waves, delivering an exact **8× HBM read reduction** compared
  to single-wave `TiledWmmaGemmRdna3`.
* **`2×4` register-blocked WMMA (`v[56:119]`, 8 tiles = 32×64 FP32 outputs per wave)** using
  pipelined `lds_read`s with `wait_lgkm 2`, overlapped `global_load_b128` prefetches (`wait_vm 2`),
  and decoupled `global_store_b32` drain (`wait_vs 0`).
* **120 VGPRs (`12` waves/SIMD)**, zero scratch spill (`scratchBytes = 0`), conflict-free `b128`
  swizzle, and schedule-universal `BvWgExec` IEEE-754 machine-code-to-HBM refinement.
-/

@[expose] public section

namespace OpLean.Examples

open OpLean
open OpLean.AMDGPU
open OpLean.Lang
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

roof_kernel IndustrialWmmaGemmRdna3 (M N K) where
  arch := "gfx1100"
  wavefront := 32
  lds := 16384
  vgpr := 120
  agpr := 0
  sgpr := 32
  abi {
    kernarg_bytes := 40
    wg_x := 1
    wg_y := 1
    wg_z := 0
    wi_mode := 0
    block_dim := (256, 1, 1)
    kargs [
      ptr_ro "A_ptr" at 0,
      ptr_ro "B_ptr" at 8,
      ptr_rw "C_ptr" at 16,
      arg_u32 "M" at 24,
      arg_u32 "N" at 28,
      arg_u32 "K" at 32,
      arg_u32 "k_loop" at 36
    ]
  }
  body {
    cta_grid "industrial_wmma_gemm_rdna3" ctas (M / 128) * (N / 128) waves 8 {
      ping_pong "k_double_buf" s[20] < s[13] half_trips (K / 32) - 1
        prolog {
          note "fetch_abi_and_tile_coords"
          s_load_x2 s[4:5], s[0:1], off 0
          s_load_x2 s[6:7], s[0:1], off 8
          s_load_x2 s[8:9], s[0:1], off 16
          s_load_x2 s[10:11], s[0:1], off 24
          s_load_x2 s[12:13], s[0:1], off 32
          wait_lgkm 0
          s_lshl s[14], s[2], 7
          s_lshl s[15], s[3], 7
          s_movk s[16], 32
          s_lshl s[17], s[11], 3
          s_movk s[20], 0
          v_and v[24], 15, v[0]
          v_shr v[25], 4, v[0]
          v_and v[26], 1, v[25]
          v_shr v[27], 5, v[0]
          v_lshl_add v[28], v[27], 4, v[24]
          v_add_op v[1], s[15], v[28]
          v_mul_lo v[1], s[12], v[1]
          v_shl v[1], 1, v[1]
          v_lshl_add v[1], v[26], 4, v[1]
          v_add_op v[2], s[14], v[28]
          v_mul_lo v[2], s[12], v[2]
          v_shl v[2], 1, v[2]
          v_lshl_add v[2], v[26], 4, v[2]
          v_xor_op v[29], v[26], v[24]
          v_shl v[29], 4, v[29]
          v_lshl_add v[3], v[25], 8, v[29]
          v_shr v[29], 1, v[27]
          v_and v[30], 1, v[27]
          v_shl v[28], 4, v[24]
          v_xor_op v[31], 1, v[24]
          v_shl v[31], 4, v[31]
          v_lshl_add v[4], v[29], 10, v[28]
          v_lshl_add v[5], v[29], 10, v[31]
          v_lshl_add v[6], v[30], 11, v[28]
          v_lshl_add v[7], v[30], 11, v[31]
          v_and v[56], 0, v[0]
          v_and v[57], 0, v[0]
          v_and v[58], 0, v[0]
          v_and v[59], 0, v[0]
          v_and v[60], 0, v[0]
          v_and v[61], 0, v[0]
          v_and v[62], 0, v[0]
          v_and v[63], 0, v[0]
          v_and v[64], 0, v[0]
          v_and v[65], 0, v[0]
          v_and v[66], 0, v[0]
          v_and v[67], 0, v[0]
          v_and v[68], 0, v[0]
          v_and v[69], 0, v[0]
          v_and v[70], 0, v[0]
          v_and v[71], 0, v[0]
          v_and v[72], 0, v[0]
          v_and v[73], 0, v[0]
          v_and v[74], 0, v[0]
          v_and v[75], 0, v[0]
          v_and v[76], 0, v[0]
          v_and v[77], 0, v[0]
          v_and v[78], 0, v[0]
          v_and v[79], 0, v[0]
          v_and v[80], 0, v[0]
          v_and v[81], 0, v[0]
          v_and v[82], 0, v[0]
          v_and v[83], 0, v[0]
          v_and v[84], 0, v[0]
          v_and v[85], 0, v[0]
          v_and v[86], 0, v[0]
          v_and v[87], 0, v[0]
          v_and v[88], 0, v[0]
          v_and v[89], 0, v[0]
          v_and v[90], 0, v[0]
          v_and v[91], 0, v[0]
          v_and v[92], 0, v[0]
          v_and v[93], 0, v[0]
          v_and v[94], 0, v[0]
          v_and v[95], 0, v[0]
          v_and v[96], 0, v[0]
          v_and v[97], 0, v[0]
          v_and v[98], 0, v[0]
          v_and v[99], 0, v[0]
          v_and v[100], 0, v[0]
          v_and v[101], 0, v[0]
          v_and v[102], 0, v[0]
          v_and v[103], 0, v[0]
          v_and v[104], 0, v[0]
          v_and v[105], 0, v[0]
          v_and v[106], 0, v[0]
          v_and v[107], 0, v[0]
          v_and v[108], 0, v[0]
          v_and v[109], 0, v[0]
          v_and v[110], 0, v[0]
          v_and v[111], 0, v[0]
          v_and v[112], 0, v[0]
          v_and v[113], 0, v[0]
          v_and v[114], 0, v[0]
          v_and v[115], 0, v[0]
          v_and v[116], 0, v[0]
          v_and v[117], 0, v[0]
          v_and v[118], 0, v[0]
          v_and v[119], 0, v[0]
          global_load v[8:11], addr v[1], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[12:15], addr v[2], saddr s[6:7], off 0 width b128 tx 4 elems 128
          v_add_op v[1], s[16], v[1]
          v_add_op v[2], s[16], v[2]
          global_load v[16:19], addr v[1], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[20:23], addr v[2], saddr s[6:7], off 0 width b128 tx 4 elems 128
        }
        phase0 {
          wait_vm 2
          lds_write addr v[3], v[8:11], off 0 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[3], v[12:15], off 4096 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          v_add_op v[1], s[16], v[1]
          v_add_op v[2], s[16], v[2]
          global_load v[8:11], addr v[1], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[12:15], addr v[2], saddr s[6:7], off 0 width b128 tx 4 elems 128
          lds_read v[24:27], addr v[4], off 0 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[5], off 256 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[4], off 512 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[5], off 768 width b128 swizzle xor(4,4) replays 0
          lds_read v[40:43], addr v[6], off 4096 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 4352 width b128 swizzle xor(4,4) replays 0
          lds_read v[48:51], addr v[6], off 4608 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 4864 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[56:63], v[24:31], v[40:47], v[56:63] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[64:71], v[32:39], v[40:47], v[64:71] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[40:43], addr v[6], off 5120 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 5376 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[72:79], v[24:31], v[48:55], v[72:79] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[80:87], v[32:39], v[48:55], v[80:87] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[48:51], addr v[6], off 5632 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 5888 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[88:95], v[24:31], v[40:47], v[88:95] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[96:103], v[32:39], v[40:47], v[96:103] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wait_lgkm 0
          wmma v[104:111], v[24:31], v[48:55], v[104:111] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[112:119], v[32:39], v[48:55], v[112:119] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
        }
        phase1 {
          wait_vm 2
          lds_write addr v[3], v[16:19], off 8192 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[3], v[20:23], off 12288 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          v_add_op v[1], s[16], v[1]
          v_add_op v[2], s[16], v[2]
          global_load v[16:19], addr v[1], saddr s[4:5], off 0 width b128 tx 4 elems 128
          global_load v[20:23], addr v[2], saddr s[6:7], off 0 width b128 tx 4 elems 128
          lds_read v[24:27], addr v[4], off 8192 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[5], off 8448 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[4], off 8704 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[5], off 8960 width b128 swizzle xor(4,4) replays 0
          lds_read v[40:43], addr v[6], off 12288 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 12544 width b128 swizzle xor(4,4) replays 0
          lds_read v[48:51], addr v[6], off 12800 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 13056 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[56:63], v[24:31], v[40:47], v[56:63] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[64:71], v[32:39], v[40:47], v[64:71] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[40:43], addr v[6], off 13312 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 13568 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[72:79], v[24:31], v[48:55], v[72:79] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[80:87], v[32:39], v[48:55], v[80:87] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[48:51], addr v[6], off 13824 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 14080 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[88:95], v[24:31], v[40:47], v[88:95] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[96:103], v[32:39], v[40:47], v[96:103] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wait_lgkm 0
          wmma v[104:111], v[24:31], v[48:55], v[104:111] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[112:119], v[32:39], v[48:55], v[112:119] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
        }
        epilog {
          wait_vm 2
          lds_write addr v[3], v[8:11], off 0 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[3], v[12:15], off 4096 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          lds_read v[24:27], addr v[4], off 0 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[5], off 256 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[4], off 512 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[5], off 768 width b128 swizzle xor(4,4) replays 0
          lds_read v[40:43], addr v[6], off 4096 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 4352 width b128 swizzle xor(4,4) replays 0
          lds_read v[48:51], addr v[6], off 4608 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 4864 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[56:63], v[24:31], v[40:47], v[56:63] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[64:71], v[32:39], v[40:47], v[64:71] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[40:43], addr v[6], off 5120 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 5376 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[72:79], v[24:31], v[48:55], v[72:79] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[80:87], v[32:39], v[48:55], v[80:87] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[48:51], addr v[6], off 5632 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 5888 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[88:95], v[24:31], v[40:47], v[88:95] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[96:103], v[32:39], v[40:47], v[96:103] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wait_lgkm 0
          wmma v[104:111], v[24:31], v[48:55], v[104:111] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[112:119], v[32:39], v[48:55], v[112:119] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wait_vm 0
          lds_write addr v[3], v[16:19], off 8192 width b128 swizzle xor(4,4) replays 0
          lds_write addr v[3], v[20:23], off 12288 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 0
          barrier
          lds_read v[24:27], addr v[4], off 8192 width b128 swizzle xor(4,4) replays 0
          lds_read v[28:31], addr v[5], off 8448 width b128 swizzle xor(4,4) replays 0
          lds_read v[32:35], addr v[4], off 8704 width b128 swizzle xor(4,4) replays 0
          lds_read v[36:39], addr v[5], off 8960 width b128 swizzle xor(4,4) replays 0
          lds_read v[40:43], addr v[6], off 12288 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 12544 width b128 swizzle xor(4,4) replays 0
          lds_read v[48:51], addr v[6], off 12800 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 13056 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[56:63], v[24:31], v[40:47], v[56:63] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[64:71], v[32:39], v[40:47], v[64:71] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[40:43], addr v[6], off 13312 width b128 swizzle xor(4,4) replays 0
          lds_read v[44:47], addr v[7], off 13568 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[72:79], v[24:31], v[48:55], v[72:79] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[80:87], v[32:39], v[48:55], v[80:87] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          lds_read v[48:51], addr v[6], off 13824 width b128 swizzle xor(4,4) replays 0
          lds_read v[52:55], addr v[7], off 14080 width b128 swizzle xor(4,4) replays 0
          wait_lgkm 2
          wmma v[88:95], v[24:31], v[40:47], v[88:95] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[96:103], v[32:39], v[40:47], v[96:103] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wait_lgkm 0
          wmma v[104:111], v[24:31], v[48:55], v[104:111] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          wmma v[112:119], v[32:39], v[48:55], v[112:119] shape (16, 16, 16) "v_wmma_f32_16x16x16_bf16"
          v_and v[25], 15, v[0]
          v_shr v[26], 4, v[0]
          v_and v[26], 1, v[26]
          v_shr v[27], 5, v[0]
          v_shr v[28], 1, v[27]
          v_and v[29], 1, v[27]
          v_lshl_add v[27], v[28], 5, v[26]
          v_add_op v[24], s[15], v[27]
          v_mul_lo v[24], s[11], v[24]
          v_lshl_add v[27], v[29], 6, v[25]
          v_add_op v[27], s[14], v[27]
          v_add_op v[24], v[24], v[27]
          v_shl v[24], 2, v[24]
          global_store v[56], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[72], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[88], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[104], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[57], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[73], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[89], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[105], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[58], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[74], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[90], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[106], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[59], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[75], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[91], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[107], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[60], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[76], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[92], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[108], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[61], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[77], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[93], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[109], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[62], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[78], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[94], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[110], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[63], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[79], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[95], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[111], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[64], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[80], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[96], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[112], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[65], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[81], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[97], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[113], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[66], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[82], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[98], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[114], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[67], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[83], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[99], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[115], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[68], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[84], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[100], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[116], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[69], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[85], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[101], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[117], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[70], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[86], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[102], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[118], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          v_add_op v[24], s[17], v[24]
          global_store v[71], addr v[24], saddr s[8:9], off 0 width b32 tx 1 elems 32
          global_store v[87], addr v[24], saddr s[8:9], off 64 width b32 tx 1 elems 32
          global_store v[103], addr v[24], saddr s[8:9], off 128 width b32 tx 1 elems 32
          global_store v[119], addr v[24], saddr s[8:9], off 192 width b32 tx 1 elems 32
          wait_vs 0
          wait_vm 0
        }
    }
  }

namespace IndustrialWmmaGemmRdna3

/-- Ping-pong even invariant: both even (`v[8:15]`) and odd (`v[16:23]`) global `b128`
prefetches are in flight (`vmcnt = 4`), newest-first in `vm`. -/
def ppInv0 : AbsScoreboard :=
  { vm := ⟨[⟨[20, 21, 22, 23], false, false, []⟩,
            ⟨[16, 17, 18, 19], false, false, []⟩,
            ⟨[12, 13, 14, 15], false, false, []⟩,
            ⟨[8, 9, 10, 11], false, false, []⟩], emptyAbsSlot⟩
    lgkm := emptyAbsQueue }

/-- Ping-pong mid-loop invariant after `phase0`: `v[16:23]` (older) plus newly prefetched even tile
`v[8:15]` (newest) are in flight (`vmcnt = 4`). -/
def ppInv1 : AbsScoreboard :=
  { vm := ⟨[⟨[12, 13, 14, 15], false, false, []⟩,
            ⟨[8, 9, 10, 11], false, false, []⟩,
            ⟨[20, 21, 22, 23], false, false, []⟩,
            ⟨[16, 17, 18, 19], false, false, []⟩], emptyAbsSlot⟩
    lgkm := emptyAbsQueue }

omit [OpLean.Lang.HwFp] in
/-- Sound AMDGPU CFG scoreboard safety (`vmcnt`/`lgkmcnt`/`vscnt`) across unbounded `k_loop`. -/
theorem sync_safe :
    GSyncTripleArch "gfx1100" emptyAbs IndustrialWmmaGemmRdna3.body emptyAbs := by
  roof_sync
  roof_sync_pingpong ppInv0, ppInv1

private def ppProlog : GStmt :=
  match IndustrialWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ pr _ _ _) => pr
  | s => s

private def ppPhase0 : GStmt :=
  match IndustrialWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ _ p0 _ _) => p0
  | s => s

private def ppPhase1 : GStmt :=
  match IndustrialWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ _ _ p1 _) => p1
  | s => s

private def ppEpilog : GStmt :=
  match IndustrialWmmaGemmRdna3.body with
  | .ctaGrid _ _ _ (.pingPong _ _ _ _ _ _ _ ep) => ep
  | s => s

omit [OpLean.Lang.HwFp] in
private lemma maxVgprUsed_takeSeqWith (n k : Nat) (s tail : GStmt)
    (h1 : (takeSeqWith n s .skip).maxVgprUsed ≤ k) (h2 : tail.maxVgprUsed ≤ k) :
    (takeSeqWith n s tail).maxVgprUsed ≤ k := by
  induction n generalizing s with
  | zero => exact h2
  | succ m ih =>
      cases s with
      | seq a b =>
          simp only [takeSeqWith, GStmt.maxVgprUsed, Nat.max_le] at h1 ⊢
          exact ⟨h1.1, ih b h1.2⟩
      | _ => simpa [takeSeqWith] using h1

omit [OpLean.Lang.HwFp] in
private lemma maxAgprUsed_takeSeqWith (n k : Nat) (s tail : GStmt)
    (h1 : (takeSeqWith n s .skip).maxAgprUsed ≤ k) (h2 : tail.maxAgprUsed ≤ k) :
    (takeSeqWith n s tail).maxAgprUsed ≤ k := by
  induction n generalizing s with
  | zero => exact h2
  | succ m ih =>
      cases s with
      | seq a b =>
          simp only [takeSeqWith, GStmt.maxAgprUsed, Nat.max_le] at h1 ⊢
          exact ⟨h1.1, ih b h1.2⟩
      | _ => simpa [takeSeqWith] using h1

omit [OpLean.Lang.HwFp] in
private lemma maxSgprUsed_takeSeqWith (n k : Nat) (s tail : GStmt)
    (h1 : (takeSeqWith n s .skip).maxSgprUsed ≤ k) (h2 : tail.maxSgprUsed ≤ k) :
    (takeSeqWith n s tail).maxSgprUsed ≤ k := by
  induction n generalizing s with
  | zero => exact h2
  | succ m ih =>
      cases s with
      | seq a b =>
          simp only [takeSeqWith, GStmt.maxSgprUsed, Nat.max_le] at h1 ⊢
          exact ⟨h1.1, ih b h1.2⟩
      | _ => simpa [takeSeqWith] using h1

omit [OpLean.Lang.HwFp] in
private lemma stmtCost_takeSeqWith (env : String → Nat) (n : Nat) (s tail : GStmt)
    (h : hasSeqDepth n s = true) :
    stmtCost env (takeSeqWith n s tail) =
      HardwareCost.seq (stmtCost env (takeSeqWith n s .skip)) (stmtCost env tail) := by
  induction n generalizing s with
  | zero =>
      simp only [takeSeqWith, stmtCost, HardwareCost.seq, HardwareCost.zero]
      cases stmtCost env tail
      simp
  | succ k ih =>
      cases s with
      | seq a b =>
          simp only [takeSeqWith, stmtCost, ih b h]
          cases stmtCost env a
          cases stmtCost env (takeSeqWith k b .skip)
          cases stmtCost env tail
          simp [HardwareCost.seq, Nat.add_assoc]
      | _ => simp [hasSeqDepth] at h

private def stmtEnvFree : GStmt → Bool
  | .skip | .comment _ | .letScalar .. | .sLoad .. | .valu .. | .valuOp ..
  | .mfma .. | .wmma .. | .hbmLoad .. | .hbmLoadToLds .. | .hbmStore ..
  | .globalLoad .. | .globalStore .. | .ldsRead .. | .ldsWrite .. | .dsSwizzle ..
  | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ | .barrier => true
  | .seq s₁ s₂ | .ifScalar _ _ s₁ s₂ | .predSplit _ _ s₁ s₂ =>
      stmtEnvFree s₁ && stmtEnvFree s₂
  | .call _ b => stmtEnvFree b
  | .forRange .. | .pingPong .. | .ctaGrid .. => false

omit [OpLean.Lang.HwFp] in
private lemma stmtCost_envFree (env : String → Nat) :
    ∀ s : GStmt, stmtEnvFree s = true → stmtCost env s = stmtCost (fun _ => 0) s
  | .seq a b, h => by
      simp only [stmtEnvFree, Bool.and_eq_true] at h
      simp [stmtCost, stmtCost_envFree env a h.1, stmtCost_envFree env b h.2]
  | .ifScalar _ _ a b, h => by
      simp only [stmtEnvFree, Bool.and_eq_true] at h
      simp [stmtCost, stmtCost_envFree env a h.1, stmtCost_envFree env b h.2]
  | .predSplit _ _ a b, h => by
      simp only [stmtEnvFree, Bool.and_eq_true] at h
      simp [stmtCost, stmtCost_envFree env a h.1, stmtCost_envFree env b h.2]
  | .call _ b, h => stmtCost_envFree env b h
  | .forRange .., h => by simp [stmtEnvFree] at h
  | .pingPong .., h => by simp [stmtEnvFree] at h
  | .ctaGrid .., h => by simp [stmtEnvFree] at h
  | .skip, _ | .comment _, _ | .letScalar .., _ | .sLoad .., _ | .valu .., _ | .valuOp .., _
  | .mfma .., _ | .wmma .., _ | .hbmLoad .., _ | .hbmLoadToLds .., _ | .hbmStore .., _
  | .globalLoad .., _ | .globalStore .., _ | .ldsRead .., _ | .ldsWrite .., _ | .dsSwizzle .., _
  | .waitVm _, _ | .waitLgkm _, _ | .waitBoth .., _ | .waitVs _, _ | .barrier, _ => rfl

omit [OpLean.Lang.HwFp] in
/-- Verified resource, alignment, swizzle, and operand-encoding safety for `gfx1100` Wave32 WMMA. -/
theorem layout_safe :
    GLayoutSafe IndustrialWmmaGemmRdna3.body := by
  roof_layout using [IndustrialWmmaGemmRdna3.kernel, IndustrialWmmaGemmRdna3.body]

omit [OpLean.Lang.HwFp] in
/-- Verified AMDHSA 40-byte kernarg ABI layout and `(256, 1, 1)` workgroup metadata. -/
theorem abi_valid :
    GAbiValid IndustrialWmmaGemmRdna3.kernel := by
  roof_layout using [IndustrialWmmaGemmRdna3.kernel]

omit [OpLean.Lang.HwFp] in
/-- Certified `12`-wave/SIMD occupancy (`vgpr := 120`, `sgpr := 32`, `lds := 16384B` on `gfx1100`). -/
theorem realizable_12waves :
    GRealizable IndustrialWmmaGemmRdna3.kernel 12 := by
  have hPrologV : ppProlog.maxVgprUsed ≤ 120 := by
    rw [← takeSeqWith_dropSeq_eq 37 ppProlog (by decide)]
    refine maxVgprUsed_takeSeqWith 37 120 ppProlog (dropSeq 37 ppProlog) ?_ ?_
    · decide
    · rw [← takeSeqWith_dropSeq_eq 32 (dropSeq 37 ppProlog) (by decide)]
      exact maxVgprUsed_takeSeqWith 32 120 _ _ (by decide) (by decide)
  have hEpilogV : ppEpilog.maxVgprUsed ≤ 120 := by
    rw [← takeSeqWith_dropSeq_eq 58 ppEpilog (by decide)]
    refine maxVgprUsed_takeSeqWith 58 120 ppEpilog (dropSeq 58 ppEpilog) (by decide) ?_
    rw [← takeSeqWith_dropSeq_eq 47 (dropSeq 58 ppEpilog) (by decide)]
    exact maxVgprUsed_takeSeqWith 47 120 _ _ (by decide) (by decide)
  have hPrologA : ppProlog.maxAgprUsed ≤ 0 := by
    rw [← takeSeqWith_dropSeq_eq 37 ppProlog (by decide)]
    refine maxAgprUsed_takeSeqWith 37 0 ppProlog (dropSeq 37 ppProlog) (by decide) ?_
    rw [← takeSeqWith_dropSeq_eq 32 (dropSeq 37 ppProlog) (by decide)]
    exact maxAgprUsed_takeSeqWith 32 0 _ _ (by decide) (by decide)
  have hEpilogA : ppEpilog.maxAgprUsed ≤ 0 := by
    rw [← takeSeqWith_dropSeq_eq 58 ppEpilog (by decide)]
    refine maxAgprUsed_takeSeqWith 58 0 ppEpilog (dropSeq 58 ppEpilog) (by decide) ?_
    rw [← takeSeqWith_dropSeq_eq 47 (dropSeq 58 ppEpilog) (by decide)]
    exact maxAgprUsed_takeSeqWith 47 0 _ _ (by decide) (by decide)
  have hPrologS : ppProlog.maxSgprUsed ≤ 32 := by
    rw [← takeSeqWith_dropSeq_eq 37 ppProlog (by decide)]
    refine maxSgprUsed_takeSeqWith 37 32 ppProlog (dropSeq 37 ppProlog) (by decide) ?_
    rw [← takeSeqWith_dropSeq_eq 32 (dropSeq 37 ppProlog) (by decide)]
    exact maxSgprUsed_takeSeqWith 32 32 _ _ (by decide) (by decide)
  have hEpilogS : ppEpilog.maxSgprUsed ≤ 32 := by
    rw [← takeSeqWith_dropSeq_eq 58 ppEpilog (by decide)]
    refine maxSgprUsed_takeSeqWith 58 32 ppEpilog (dropSeq 58 ppEpilog) (by decide) ?_
    rw [← takeSeqWith_dropSeq_eq 47 (dropSeq 58 ppEpilog) (by decide)]
    exact maxSgprUsed_takeSeqWith 47 32 _ _ (by decide) (by decide)
  have hP0V : ppPhase0.maxVgprUsed ≤ 120 := by decide
  have hP1V : ppPhase1.maxVgprUsed ≤ 120 := by decide
  have hP0A : ppPhase0.maxAgprUsed ≤ 0 := by decide
  have hP1A : ppPhase1.maxAgprUsed ≤ 0 := by decide
  have hP0S : ppPhase0.maxSgprUsed ≤ 32 := by decide
  have hP1S : ppPhase1.maxSgprUsed ≤ 32 := by decide
  dsimp only [GRealizable, GKernel.usedVgprs, GKernel.usedAgprs, GKernel.usedSgprs]
  have hUsedV : IndustrialWmmaGemmRdna3.body.maxVgprUsed ≤ 120 := by
    change (GStmt.ctaGrid "industrial_wmma_gemm_rdna3" _ 8
      (GStmt.pingPong "k_double_buf" 20 13 _ ppProlog ppPhase0 ppPhase1 ppEpilog)).maxVgprUsed ≤ 120
    simp only [GStmt.maxVgprUsed, Nat.max_le]
    exact ⟨hPrologV, hP0V, hP1V, hEpilogV⟩
  have hUsedA : IndustrialWmmaGemmRdna3.body.maxAgprUsed ≤ 0 := by
    change (GStmt.ctaGrid "industrial_wmma_gemm_rdna3" _ 8
      (GStmt.pingPong "k_double_buf" 20 13 _ ppProlog ppPhase0 ppPhase1 ppEpilog)).maxAgprUsed ≤ 0
    simp only [GStmt.maxAgprUsed, Nat.max_le]
    exact ⟨hPrologA, hP0A, hP1A, hEpilogA⟩
  have hUsedS : IndustrialWmmaGemmRdna3.body.maxSgprUsed ≤ 32 := by
    change (GStmt.ctaGrid "industrial_wmma_gemm_rdna3" _ 8
      (GStmt.pingPong "k_double_buf" 20 13 _ ppProlog ppPhase0 ppPhase1 ppEpilog)).maxSgprUsed ≤ 32
    simp only [GStmt.maxSgprUsed, Nat.max_le]
    exact ⟨by decide, by decide, hPrologS, hP0S, hP1S, hEpilogS⟩
  refine ⟨by decide, by decide, hUsedV, hUsedA, hUsedS, by decide, ?_⟩
  simp [IndustrialWmmaGemmRdna3.kernel]
  decide

/-- Parametric per-grid `HardwareCost` exact model derived from the industrial ping-pong AST. -/
def costModel (env : String → Nat) : HardwareCost :=
  let nCtas := (env "M" / 128) * (env "N" / 128)
  let kHalf := env "K" / 32 - 1
  { hbmReadElems := nCtas * (8 * (512 + kHalf * 512))
    hbmWriteElems := nCtas * (8 * 2048)
    hbmTransactions := nCtas * (8 * (80 + kHalf * 16))
    smemExtraReplays := 0
    flops := nCtas * (8 * (138688 + kHalf * 131328))
    syncBarriers := 2 + kHalf * 2
    span := 233 + kHalf * 54 }

omit [OpLean.Lang.HwFp] in
theorem cost_bound (env : String → Nat) :
    GCostBound env IndustrialWmmaGemmRdna3.body (costModel env) := by
  have hPrologCost : stmtCost env ppProlog =
      { hbmReadElems := 512, hbmWriteElems := 0, hbmTransactions := 16,
        smemExtraReplays := 0, flops := 5824, syncBarriers := 0, span := 95 } := by
    rw [← takeSeqWith_dropSeq_eq 37 ppProlog (by decide), stmtCost_takeSeqWith env 37 ppProlog _ (by decide)]
    rw [← takeSeqWith_dropSeq_eq 32 (dropSeq 37 ppProlog) (by decide),
        stmtCost_takeSeqWith env 32 (dropSeq 37 ppProlog) _ (by decide)]
    rw [stmtCost_envFree env (takeSeqWith 37 ppProlog .skip) (by decide),
        stmtCost_envFree env (takeSeqWith 32 (dropSeq 37 ppProlog) .skip) (by decide),
        stmtCost_envFree env (dropSeq 32 (dropSeq 37 ppProlog)) (by decide)]
    decide
  have hPhase0Cost : stmtCost env ppPhase0 =
      { hbmReadElems := 256, hbmWriteElems := 0, hbmTransactions := 8,
        smemExtraReplays := 0, flops := 65664, syncBarriers := 1, span := 27 } := by
    rw [stmtCost_envFree env ppPhase0 (by decide)]; decide
  have hPhase1Cost : stmtCost env ppPhase1 =
      { hbmReadElems := 256, hbmWriteElems := 0, hbmTransactions := 8,
        smemExtraReplays := 0, flops := 65664, syncBarriers := 1, span := 27 } := by
    rw [stmtCost_envFree env ppPhase1 (by decide)]; decide
  have hEpilogCost : stmtCost env ppEpilog =
      { hbmReadElems := 0, hbmWriteElems := 2048, hbmTransactions := 64,
        smemExtraReplays := 0, flops := 132864, syncBarriers := 2, span := 138 } := by
    rw [← takeSeqWith_dropSeq_eq 30 ppEpilog (by decide), stmtCost_takeSeqWith env 30 ppEpilog _ (by decide)]
    rw [← takeSeqWith_dropSeq_eq 30 (dropSeq 30 ppEpilog) (by decide),
        stmtCost_takeSeqWith env 30 (dropSeq 30 ppEpilog) _ (by decide)]
    rw [← takeSeqWith_dropSeq_eq 30 (dropSeq 30 (dropSeq 30 ppEpilog)) (by decide),
        stmtCost_takeSeqWith env 30 (dropSeq 30 (dropSeq 30 ppEpilog)) _ (by decide)]
    rw [← takeSeqWith_dropSeq_eq 30 (dropSeq 30 (dropSeq 30 (dropSeq 30 ppEpilog))) (by decide),
        stmtCost_takeSeqWith env 30 (dropSeq 30 (dropSeq 30 (dropSeq 30 ppEpilog))) _ (by decide)]
    rw [stmtCost_envFree env (takeSeqWith 30 ppEpilog .skip) (by decide),
        stmtCost_envFree env (takeSeqWith 30 (dropSeq 30 ppEpilog) .skip) (by decide),
        stmtCost_envFree env (takeSeqWith 30 (dropSeq 30 (dropSeq 30 ppEpilog)) .skip) (by decide),
        stmtCost_envFree env (takeSeqWith 30 (dropSeq 30 (dropSeq 30 (dropSeq 30 ppEpilog))) .skip) (by decide),
        stmtCost_envFree env (dropSeq 30 (dropSeq 30 (dropSeq 30 (dropSeq 30 ppEpilog)))) (by decide)]
    decide
  unfold GCostBound costModel
  change stmtCost env (.ctaGrid "industrial_wmma_gemm_rdna3" _ 8
    (.pingPong "k_double_buf" 20 13 _ ppProlog ppPhase0 ppPhase1 ppEpilog)) ≤ₕ _
  simp only [stmtCost, GDimExpr.eval, hPrologCost, hPhase0Cost, hPhase1Cost, hEpilogCost,
    HardwareCost.seq, HardwareCost.repeatN, HardwareCost.parN, HardwareCost.le]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (
    simp only [Nat.add_zero, Nat.zero_add, Nat.reduceAdd, Nat.reduceMul]
    first | omega | (apply Nat.mul_le_mul_left; omega))

omit [OpLean.Lang.HwFp] in
/-- Certified **8× HBM read traffic reduction** over single-wave `TiledWmmaGemmRdna3` via 128×128
shared-LDS cooperative workgroup tiling across all 8 Wave32s (`128 ∣ M`, `128 ∣ N`). -/
theorem hbm_read_8x_reduction (env : String → Nat)
    (hm : 128 ∣ env "M") (hn : 128 ∣ env "N") :
    (TiledWmmaGemmRdna3.costModel env).hbmReadElems =
      8 * (IndustrialWmmaGemmRdna3.costModel env).hbmReadElems := by
  rcases hm with ⟨bm, hbm⟩
  rcases hn with ⟨bn, hbn⟩
  unfold TiledWmmaGemmRdna3.costModel IndustrialWmmaGemmRdna3.costModel
  rw [hbm, hbn]
  simp only [Nat.one_mul]
  have h1 : 128 * bm / 16 = 8 * bm := by omega
  have h2 : 128 * bn / 16 = 8 * bn := by omega
  have h3 : 128 * bm / 128 = bm := by omega
  have h4 : 128 * bn / 128 = bn := by omega
  rw [h1, h2, h3, h4]
  have hr : (8 * bm) * (8 * bn) = 64 * (bm * bn) := by
    calc (8 * bm) * (8 * bn) = 8 * (bm * (8 * bn)) := Nat.mul_assoc 8 bm (8 * bn)
      _ = 8 * ((8 * bn) * bm) := by rw [Nat.mul_comm bm (8 * bn)]
      _ = 8 * (8 * (bn * bm)) := by rw [Nat.mul_assoc 8 bn bm]
      _ = (8 * 8) * (bm * bn) := by rw [← Nat.mul_assoc 8 8 (bn * bm), Nat.mul_comm bn bm]
      _ = 64 * (bm * bn) := rfl
  rw [hr]
  have h64 : 64 * (bm * bn) = 8 * (bm * bn * 8) := by
    calc 64 * (bm * bn) = (8 * 8) * (bm * bn) := rfl
      _ = 8 * (8 * (bm * bn)) := Nat.mul_assoc 8 8 (bm * bn)
      _ = 8 * (bm * bn * 8) := by rw [Nat.mul_comm 8 (bm * bn)]
  rw [h64, Nat.mul_assoc, Nat.mul_assoc]

omit [OpLean.Lang.HwFp] in
/-- Zero LDS bank conflicts across all 4 Wave32 hardware phases for every double-buffer bank
(`0`, `4096`, `8192`, `12288`) and every sub-tile `t : Fin 8`. -/
theorem industrial_lds_b128_conflict_free (stageOff : Nat)
    (hStage : stageOff = 0 ∨ stageOff = 4096 ∨ stageOff = 8192 ∨ stageOff = 12288)
    (t : Fin 8) (p : Fin 4) :
    isConflictFree (TiledWmmaGemmRdna3.ldsPhaseBanks32_b128
      (TiledWmmaGemmRdna3.swizWriteByte (stageOff + 512 * t.val)) p) ∧
    isConflictFree (TiledWmmaGemmRdna3.ldsPhaseBanks32_b128
      (TiledWmmaGemmRdna3.swizReadLoByte (stageOff + 512 * t.val)) p) ∧
    isConflictFree (TiledWmmaGemmRdna3.ldsPhaseBanks32_b128
      (TiledWmmaGemmRdna3.swizReadHiByte (stageOff + 512 * t.val)) p) := by
  have halign : (stageOff + 512 * t.val) % 128 = 0 := by
    rcases hStage with rfl | rfl | rfl | rfl <;> omega
  exact TiledWmmaGemmRdna3.rdna3_wmma_lds_b128_conflict_free (stageOff + 512 * t.val) halign p

-- ---------------------------------------------------------------------------
-- Multi-Wave HBM & LDS Geometry, Split Helpers & Decoupled Stage Predicate
-- ---------------------------------------------------------------------------

/-- Host-side AMDHSA kernarg buffer (`A_ptr`, `B_ptr`, `C_ptr`, `M`, `N`, `K`, `k_loop`). -/
@[roof_simps, inline] def mkKernarg (aPtr bPtr cPtr : BitVec 64)
    (m n k kLoop : BitVec 32) : Nat → BitVec 32 :=
  TiledWmmaGemmRdna3.mkKernarg aPtr bPtr cPtr m n k kLoop

/-- Byte address of output `C[row, col]` (`FP32` row-major matrix of width `stride` at `cPtr`). -/
@[inline] def cCellAddr64 (cPtr : BitVec 64) (stride row col : Nat) : BitVec 64 :=
  TiledWmmaGemmRdna3.cCellAddr64 cPtr stride row col

/-- Output address footprint set of CTA `(ti, tj)` (`128×128` C tile). -/
def cTileAddrs128 (stride : Nat) (cPtr : BitVec 64) (ti tj : Nat) (a : BitVec 64) : Prop :=
  ∃ row col : Fin 128, a = cCellAddr64 cPtr stride (ti * 128 + row.val) (tj * 128 + col.val)

/-- Output `32×64` FP32 HBM tile owned exclusively by wave `w : Fin 8` (`wm = w/2`, `wn = w%2`)
inside CTA `(ti, tj)`. -/
def waveCTileAddrs64 (stride : Nat) (cPtr : BitVec 64) (ti tj : Nat) (w : Fin 8)
    (a : BitVec 64) : Prop :=
  ∃ (row : Fin 32) (col : Fin 64),
    a = cCellAddr64 cPtr stride
          (ti * 128 + (w.val / 2) * 32 + row.val)
          (tj * 128 + (w.val % 2) * 64 + col.val)

omit [OpLean.Lang.HwFp] in
private lemma cCellAddr64_inj {cPtr : BitVec 64} {stride r₁ c₁ r₂ c₂ : Nat}
    (hc1 : c₁ < stride) (hc2 : c₂ < stride)
    (hb1 : 4 * (r₁ * stride + c₁) < 2 ^ 32)
    (hb2 : 4 * (r₂ * stride + c₂) < 2 ^ 32)
    (heq : cCellAddr64 cPtr stride r₁ c₁ = cCellAddr64 cPtr stride r₂ c₂) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  unfold cCellAddr64 TiledWmmaGemmRdna3.cCellAddr64 at heq
  have h1 : BitVec.ofNat 64 (4 * (r₁ * stride + c₁)) = BitVec.ofNat 64 (4 * (r₂ * stride + c₂)) := by
    bv_omega
  have hto : (BitVec.ofNat 64 (4 * (r₁ * stride + c₁))).toNat =
      (BitVec.ofNat 64 (4 * (r₂ * stride + c₂))).toNat := congrArg BitVec.toNat h1
  have h64_1 : 4 * (r₁ * stride + c₁) < 2 ^ 64 := by omega
  have h64_2 : 4 * (r₂ * stride + c₂) < 2 ^ 64 := by omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h64_1, Nat.mod_eq_of_lt h64_2] at hto
  have hlin : r₁ * stride + c₁ = r₂ * stride + c₂ := by omega
  have hr : r₁ = r₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have := Nat.mul_le_mul_right stride (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at this
      omega
    · have := Nat.mul_le_mul_right stride (Nat.succ_le_of_lt hgt)
      rw [Nat.succ_mul] at this
      omega
  subst hr
  exact ⟨rfl, by omega⟩

omit [OpLean.Lang.HwFp] in
private lemma waveCTileAddrs64_disj {bm bn ti tj : Nat} {cPtr : BitVec 64}
    (hti : ti < bm) (htj : tj < bn) (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32) :
    ∀ (w₁ w₂ : Fin 8) (a : BitVec 64), w₁ ≠ w₂ →
      waveCTileAddrs64 (128 * bn) cPtr ti tj w₁ a →
      ¬ waveCTileAddrs64 (128 * bn) cPtr ti tj w₂ a := by
  intro w₁ w₂ a hne ⟨r₁, c₁, ha₁⟩ ⟨r₂, c₂, ha₂⟩
  have hr1 : ti * 128 + (w₁.val / 2) * 32 + r₁.val < 128 * bm := by
    have := w₁.isLt; have := r₁.isLt; omega
  have hr2 : ti * 128 + (w₂.val / 2) * 32 + r₂.val < 128 * bm := by
    have := w₂.isLt; have := r₂.isLt; omega
  have hc1 : tj * 128 + (w₁.val % 2) * 64 + c₁.val < 128 * bn := by
    have := w₁.isLt; have := c₁.isLt; omega
  have hc2 : tj * 128 + (w₂.val % 2) * 64 + c₂.val < 128 * bn := by
    have := w₂.isLt; have := c₂.isLt; omega
  have hb1 : 4 * ((ti * 128 + (w₁.val / 2) * 32 + r₁.val) * (128 * bn) +
      (tj * 128 + (w₁.val % 2) * 64 + c₁.val)) < 2 ^ 32 := by
    have := Nat.mul_le_mul_right (128 * bn) (by omega : ti * 128 + (w₁.val / 2) * 32 + r₁.val + 1 ≤ 128 * bm)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have hb2 : 4 * ((ti * 128 + (w₂.val / 2) * 32 + r₂.val) * (128 * bn) +
      (tj * 128 + (w₂.val % 2) * 64 + c₂.val)) < 2 ^ 32 := by
    have := Nat.mul_le_mul_right (128 * bn) (by omega : ti * 128 + (w₂.val / 2) * 32 + r₂.val + 1 ≤ 128 * bm)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have ⟨hrEq, hcEq⟩ := cCellAddr64_inj hc1 hc2 hb1 hb2 (ha₁.symm.trans ha₂)
  have h1 : r₁.val < 32 := r₁.isLt
  have h2 : r₂.val < 32 := r₂.isLt
  have h3 : c₁.val < 64 := c₁.isLt
  have h4 : c₂.val < 64 := c₂.isLt
  exact hne (Fin.ext (by omega))

omit [OpLean.Lang.HwFp] in
private lemma waveCTileAddrs64_of_cell (stride : Nat) (cPtr : BitVec 64) (ti tj : Nat)
    (row col : Fin 128) :
    let w : Fin 8 := ⟨2 * (row.val / 32) + col.val / 64, by have := row.isLt; have := col.isLt; omega⟩
    let r' : Fin 32 := ⟨row.val % 32, Nat.mod_lt _ (by decide)⟩
    let c' : Fin 64 := ⟨col.val % 64, Nat.mod_lt _ (by decide)⟩
    cCellAddr64 cPtr stride (ti * 128 + row.val) (tj * 128 + col.val) =
      cCellAddr64 cPtr stride
        (ti * 128 + (w.val / 2) * 32 + r'.val)
        (tj * 128 + (w.val % 2) * 64 + c'.val) ∧
    waveCTileAddrs64 stride cPtr ti tj w
      (cCellAddr64 cPtr stride (ti * 128 + row.val) (tj * 128 + col.val)) := by
  have hr := row.isLt; have hc := col.isLt
  dsimp only
  have heq1 : ti * 128 + row.val =
      ti * 128 + ((2 * (row.val / 32) + col.val / 64) / 2) * 32 + row.val % 32 := by omega
  have heq2 : tj * 128 + col.val =
      tj * 128 + ((2 * (row.val / 32) + col.val / 64) % 2) * 64 + col.val % 64 := by omega
  refine ⟨?_, ⟨⟨row.val % 32, Nat.mod_lt _ (by decide)⟩, ⟨col.val % 64, Nat.mod_lt _ (by decide)⟩, ?_⟩⟩
  · simp only [Nat.add_assoc] at heq1 heq2 ⊢
    rw [heq1, heq2]
  · simp only [Nat.add_assoc] at heq1 heq2 ⊢
    rw [heq1, heq2]

omit [OpLean.Lang.HwFp] in
private lemma waveCTileAddrs64_subset {stride : Nat} {cPtr : BitVec 64} {ti tj : Nat} {w : Fin 8}
    {a : BitVec 64} (h : waveCTileAddrs64 stride cPtr ti tj w a) :
    cTileAddrs128 stride cPtr ti tj a := by
  rcases h with ⟨r, c, rfl⟩
  have hw := w.isLt; have hr := r.isLt; have hc := c.isLt
  refine ⟨⟨(w.val / 2) * 32 + r.val, by omega⟩, ⟨(w.val % 2) * 64 + c.val, by omega⟩, ?_⟩
  simp only [Nat.add_assoc]

/-- Computable closed-form FP32 value written by the epilog store to C cell address `a`. -/
@[inline] def expectedCAtAddr (cPtr : BitVec 64) (stride K : Nat) (A B : Nat → Nat → Nat)
    (a : BitVec 64) : BitVec 32 :=
  let elemIdx := (a - cPtr).toNat / 4
  let row := elemIdx / stride
  let col := elemIdx % stride
  natToF32Bits ((List.range K).foldl (fun s k => s + A row k * B k col) 0)

omit [OpLean.Lang.HwFp] in
private lemma expectedCAtAddr_eq {cPtr : BitVec 64} {stride K row col : Nat}
    (A B : Nat → Nat → Nat) (hc : col < stride) (hb : 4 * (row * stride + col) < 2 ^ 32) :
    expectedCAtAddr cPtr stride K A B (cCellAddr64 cPtr stride row col) =
      natToF32Bits ((List.range K).foldl (fun s k => s + A row k * B k col) 0) := by
  unfold expectedCAtAddr cCellAddr64 TiledWmmaGemmRdna3.cCellAddr64
  have hsub : cPtr + BitVec.ofNat 64 (4 * (row * stride + col)) - cPtr =
      BitVec.ofNat 64 (4 * (row * stride + col)) := by bv_omega
  rw [hsub]
  have h64 : 4 * (row * stride + col) < 2 ^ 64 := by omega
  have hto : (BitVec.ofNat 64 (4 * (row * stride + col))).toNat = 4 * (row * stride + col) := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h64]
  rw [hto]
  have hd : (4 * (row * stride + col)) / 4 = row * stride + col := by omega
  rw [hd]
  have hrow : (row * stride + col) / stride = row := by
    rw [Nat.mul_comm row stride, Nat.mul_add_div (by omega) row col, Nat.div_eq_of_lt hc]
    omega
  have hcol : (row * stride + col) % stride = col := by
    rw [Nat.mul_comm row stride, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]
  dsimp only
  rw [hrow, hcol]

-- Swizzle arithmetic & bitvector helpers:
@[inline] def swizWriteByte (baseOff : Nat) (l : Fin 32) : Nat :=
  TiledWmmaGemmRdna3.swizWriteByte baseOff l

@[inline] def swizReadLoByte (baseOff : Nat) (l : Fin 32) : Nat :=
  TiledWmmaGemmRdna3.swizReadLoByte baseOff l

@[inline] def swizReadHiByte (baseOff : Nat) (l : Fin 32) : Nat :=
  TiledWmmaGemmRdna3.swizReadHiByte baseOff l

omit [OpLean.Lang.HwFp] in
private lemma xor_lt_16 {a b : Nat} (ha : a < 16) (hb : b < 16) : a ^^^ b < 16 :=
  Nat.xor_lt_two_pow (n := 4) ha hb

omit [OpLean.Lang.HwFp] in
private lemma xor_cancel_right {a b c : Nat} (h : a ^^^ c = b ^^^ c) : a = b := by
  have h1 := congrArg (· ^^^ c) h
  simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using h1

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_le496 (baseOff : Nat) (l : Fin 32) :
    swizWriteByte baseOff l ≤ baseOff + 496 := by
  have hl := l.isLt
  have hx : (l.val % 16) ^^^ (l.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
  unfold swizWriteByte TiledWmmaGemmRdna3.swizWriteByte
  omega

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_lt512 (baseOff : Nat) (l : Fin 32) :
    swizWriteByte baseOff l < baseOff + 512 := by
  have := swizWriteByte_le496 baseOff l
  omega

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_ge (baseOff : Nat) (l : Fin 32) :
    baseOff ≤ swizWriteByte baseOff l := by
  unfold swizWriteByte TiledWmmaGemmRdna3.swizWriteByte; omega

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_mod4 (baseOff : Nat) (hb : baseOff % 4 = 0) (l : Fin 32) :
    swizWriteByte baseOff l % 4 = 0 := by
  unfold swizWriteByte TiledWmmaGemmRdna3.swizWriteByte; omega

omit [OpLean.Lang.HwFp] in
private lemma swizWriteByte_inj (baseOff : Nat) (l₁ l₂ : Fin 32) {d₁ d₂ : Nat}
    (hd1 : d₁ < 4) (hd2 : d₂ < 4)
    (heq : swizWriteByte baseOff l₁ + 4 * d₁ = swizWriteByte baseOff l₂ + 4 * d₂) :
    l₁ = l₂ ∧ d₁ = d₂ := by
  have h1 := l₁.isLt; have h2 := l₂.isLt
  have hx1 : (l₁.val % 16) ^^^ (l₁.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
  have hx2 : (l₂.val % 16) ^^^ (l₂.val / 16) < 16 := xor_lt_16 (by omega) (by omega)
  unfold swizWriteByte TiledWmmaGemmRdna3.swizWriteByte at heq
  have hdiv : l₁.val / 16 = l₂.val / 16 := by omega
  have hxEq : ((l₁.val % 16) ^^^ (l₁.val / 16)) = ((l₂.val % 16) ^^^ (l₂.val / 16)) ∧ d₁ = d₂ := by omega
  rw [hdiv] at hxEq
  have hmod : l₁.val % 16 = l₂.val % 16 := xor_cancel_right hxEq.1
  exact ⟨Fin.ext (by omega), hxEq.2⟩

omit [OpLean.Lang.HwFp] in
private lemma swizReadLo_eq_write (baseOff : Nat) (l : Fin 32) (hl : l.val < 16) :
    swizReadLoByte baseOff l = swizWriteByte baseOff l := by
  unfold swizReadLoByte swizWriteByte TiledWmmaGemmRdna3.swizReadLoByte TiledWmmaGemmRdna3.swizWriteByte
  simp [Nat.div_eq_of_lt hl, Nat.mod_eq_of_lt hl, Nat.xor_zero]

omit [OpLean.Lang.HwFp] in
private lemma swizReadHi_eq_write (baseOff : Nat) (l : Fin 32) (hl : l.val < 16) :
    swizReadHiByte baseOff l = swizWriteByte baseOff ⟨16 + l.val, by omega⟩ := by
  unfold swizReadHiByte swizWriteByte TiledWmmaGemmRdna3.swizReadHiByte TiledWmmaGemmRdna3.swizWriteByte
  have h1 : (16 + l.val) / 16 = 1 := by omega
  have h2 : (16 + l.val) % 16 = l.val % 16 := by omega
  rw [h1, h2]

omit [OpLean.Lang.HwFp] in
private lemma range_foldl_step16 (f : Nat → Nat) (t : Nat) :
    (List.range (16 * t)).foldl (fun s k => s + f k) 0 +
      (List.finRange 16).foldl (fun s k => s + f (16 * t + k.val)) 0 =
    (List.range (16 * (t + 1))).foldl (fun s k => s + f k) 0 := by
  have hshift : ∀ (xs : List (Fin 16)) (a0 : Nat),
      a0 + xs.foldl (fun s k => s + f (16 * t + k.val)) 0 =
        xs.foldl (fun s k => s + f (16 * t + k.val)) a0 := by
    intro xs
    induction xs with
    | nil => intro a0; simp
    | cons x rest ih =>
        intro a0
        simp only [List.foldl_cons, Nat.zero_add]
        have hx1 := ih (f (16 * t + x.val))
        have hx2 := ih (a0 + f (16 * t + x.val))
        omega
  have h16 : List.range 16 = (List.finRange 16).map Fin.val := by decide
  have hr : List.range (16 * (t + 1)) = List.range (16 * t) ++
      (List.finRange 16).map (fun k : Fin 16 => 16 * t + k.val) := by
    rw [show 16 * (t + 1) = 16 * t + 16 by omega, List.range_add, h16, List.map_map]
    congr 1
  rw [hr, List.foldl_append, List.foldl_map]
  exact hshift (List.finRange 16) ((List.range (16 * t)).foldl (fun s k => s + f k) 0)

/-- Disjointness domain for single `lds_write` instruction at offset `ldsOff`. -/
def ownedLdsImage (ldsOff : Nat) (w : Fin 8) (a : Nat) : Prop :=
  ∃ (l : Fin 32) (d : Nat), d < 4 ∧ a = swizWriteByte (ldsOff + 512 * w.val) l + 4 * d

omit [OpLean.Lang.HwFp] in
private lemma ownedLdsImage_range {ldsOff : Nat} (_hlOff : ldsOff % 4 = 0) {w : Fin 8} {a : Nat}
    (ha : ownedLdsImage ldsOff w a) :
    ldsOff + 512 * w.val ≤ a ∧ a < ldsOff + 512 * w.val + 512 := by
  rcases ha with ⟨l, d, hd, rfl⟩
  have hge := swizWriteByte_ge (ldsOff + 512 * w.val) l
  have hle := swizWriteByte_le496 (ldsOff + 512 * w.val) l
  omega

omit [OpLean.Lang.HwFp] in
private lemma ownedLdsImage_disj {ldsOff : Nat} (hlOff : ldsOff % 4 = 0) :
    ∀ (w₁ w₂ : Fin 8) (a : Nat), w₁ ≠ w₂ →
      ownedLdsImage ldsOff w₁ a → ¬ ownedLdsImage ldsOff w₂ a := by
  intro w₁ w₂ a hne h1 h2
  have ⟨g1, l1⟩ := ownedLdsImage_range hlOff h1
  have ⟨g2, l2⟩ := ownedLdsImage_range hlOff h2
  exact hne (Fin.ext (by omega))

/-- **Decoupled stage-buffer predicate**: `ldsMem` holds the exact swizzled `128×16` BF16 `A` rows
(at `aBase + 512*tw`) and `B` columns (at `bBase + 512*tw`) for all 8 sub-tiles `tw : Fin 8` of
K-slice `t`. Decouples multi-wave `lds_write` epochs from the `2×4` WMMA compute stage. -/
structure LdsStageLoaded (aBase bBase t ti tj : Nat) (A B : Nat → Nat → Nat)
    (ldsMem : Nat → BitVec 32) : Prop where
  aWritten : ∀ (tw : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
    ldsMem (swizWriteByte (aBase + 512 * tw.val) l + 4 * d) =
      packBf16Pair
        (natToBf16Bits (A (ti * 128 + tw.val * 16 + l.val % 16) (16 * t + 8 * (l.val / 16) + 2 * d)))
        (natToBf16Bits (A (ti * 128 + tw.val * 16 + l.val % 16) (16 * t + 8 * (l.val / 16) + 2 * d + 1)))
  bWritten : ∀ (tw : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
    ldsMem (swizWriteByte (bBase + 512 * tw.val) l + 4 * d) =
      packBf16Pair
        (natToBf16Bits (B (16 * t + 8 * (l.val / 16) + 2 * d) (tj * 128 + tw.val * 16 + l.val % 16)))
        (natToBf16Bits (B (16 * t + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + tw.val * 16 + l.val % 16)))

/-- Single `16×16×16` WMMA sub-tile accuracy theorem directly from loaded fragment registers and
`LdsStageLoaded`. Reused across all 8 `(ms, ns)` WMMA tiles in `phase0`, `phase1`, and `epilog`. -/
private theorem wmma_lds_subtile_step
    (A B : Nat → Nat → Nat) (ti tj t : Nat) (twA twB : Fin 8)
    (baseA baseB baseC : Nat)
    (hA_val : ∀ (r : Fin 16) (k : Fin 16), A (ti * 128 + twA.val * 16 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 16), B (16 * t + k.val) (tj * 128 + twB.val * 16 + c.val) < 256)
    (hAcc : ∀ (row col : Fin 16),
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 128 + twA.val * 16 + row.val) k * B k (tj * 128 + twB.val * 16 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + twA.val * 16 + row.val) (16 * t + k.val) *
          B (16 * t + k.val) (tj * 128 + twB.val * 16 + col.val)) 0 < 2 ^ 24)
    {aBase bBase : Nat} (ldsMem : Nat → BitVec 32)
    (hStage : LdsStageLoaded aBase bBase t ti tj A B ldsMem)
    (vgprs : Fin 32 → Nat → BitVec 32)
    (hA0 : ∀ (r : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨r.val, by omega⟩ (baseA + d) =
        ldsMem (swizReadLoByte (aBase + 512 * twA.val) ⟨r.val, by omega⟩ + 4 * d))
    (hA1 : ∀ (r : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨r.val, by omega⟩ (baseA + 4 + d) =
        ldsMem (swizReadHiByte (aBase + 512 * twA.val) ⟨r.val, by omega⟩ + 4 * d))
    (hB0 : ∀ (c : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨c.val, by omega⟩ (baseB + d) =
        ldsMem (swizReadLoByte (bBase + 512 * twB.val) ⟨c.val, by omega⟩ + 4 * d))
    (hB1 : ∀ (c : Fin 16) (d : Nat), d < 4 →
      vgprs ⟨c.val, by omega⟩ (baseB + 4 + d) =
        ldsMem (swizReadHiByte (bBase + 512 * twB.val) ⟨c.val, by omega⟩ + 4 * d))
    (l : Fin 32) (ele : Fin 8)
    (hPre : vgprs l (baseC + ele.val) =
      natToF32Bits ((List.range (16 * t)).foldl
        (fun s k => s + A (ti * 128 + twA.val * 16 + wmmaRowOf l ele.val) k *
          B k (tj * 128 + twB.val * 16 + wmmaColOf l)) 0))
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    HwFp.wmmaDot
      (fun k : Fin 16 => wmmaExtractBf16 vgprs (wmmaRowOf l ele.val) baseA k.val)
      (fun k : Fin 16 => wmmaExtractBf16 vgprs (wmmaColOf l) baseB k.val)
      (vgprs l (baseC + ele.val)) =
    natToF32Bits ((List.range (16 * (t + 1))).foldl
      (fun s k => s + A (ti * 128 + twA.val * 16 + wmmaRowOf l ele.val) k *
        B k (tj * 128 + twB.val * 16 + wmmaColOf l)) 0) := by
  have hRowLt : wmmaRowOf l ele.val < 16 := by simp [wmmaRowOf]; have := l.isLt; omega
  have hColLt : wmmaColOf l < 16 := by simp [wmmaColOf]; omega
  let row : Fin 16 := ⟨wmmaRowOf l ele.val, hRowLt⟩
  let col : Fin 16 := ⟨wmmaColOf l, hColLt⟩
  have hAreg : ∀ (r : Fin 16) (p : Fin 8),
      vgprs ⟨r.val, by omega⟩ (baseA + p.val) =
        packBf16Pair
          (natToBf16Bits (A (ti * 128 + twA.val * 16 + r.val) (16 * t + 2 * p.val)))
          (natToBf16Bits (A (ti * 128 + twA.val * 16 + r.val) (16 * t + 2 * p.val + 1))) := by
    intro r p
    have hr := r.isLt; have hp := p.isLt
    by_cases hp4 : p.val < 4
    · rw [hA0 r p.val hp4, swizReadLo_eq_write _ ⟨r.val, by omega⟩ hr]
      rw [hStage.aWritten twA ⟨r.val, by omega⟩ p.val hp4]
      simp [Nat.mod_eq_of_lt hr, Nat.div_eq_of_lt hr]
    · have hpSub : p.val - 4 < 4 := by omega
      rw [show baseA + p.val = baseA + 4 + (p.val - 4) by omega,
          hA1 r (p.val - 4) hpSub, swizReadHi_eq_write _ ⟨r.val, by omega⟩ hr]
      rw [hStage.aWritten twA ⟨16 + r.val, by omega⟩ (p.val - 4) hpSub]
      simp only [show (16 + r.val) % 16 = r.val by omega,
        show (16 + r.val) / 16 = 1 by omega, Nat.mul_one,
        show 16 * t + 8 + 2 * (p.val - 4) = 16 * t + 2 * p.val by omega]
  have hBreg : ∀ (c : Fin 16) (p : Fin 8),
      vgprs ⟨c.val, by omega⟩ (baseB + p.val) =
        packBf16Pair
          (natToBf16Bits (B (16 * t + 2 * p.val) (tj * 128 + twB.val * 16 + c.val)))
          (natToBf16Bits (B (16 * t + 2 * p.val + 1) (tj * 128 + twB.val * 16 + c.val))) := by
    intro c p
    have hc := c.isLt; have hp := p.isLt
    by_cases hp4 : p.val < 4
    · rw [hB0 c p.val hp4, swizReadLo_eq_write _ ⟨c.val, by omega⟩ hc]
      rw [hStage.bWritten twB ⟨c.val, by omega⟩ p.val hp4]
      simp [Nat.mod_eq_of_lt hc, Nat.div_eq_of_lt hc]
    · have hpSub : p.val - 4 < 4 := by omega
      rw [show baseB + p.val = baseB + 4 + (p.val - 4) by omega,
          hB1 c (p.val - 4) hpSub, swizReadHi_eq_write _ ⟨c.val, by omega⟩ hc]
      rw [hStage.bWritten twB ⟨16 + c.val, by omega⟩ (p.val - 4) hpSub]
      simp only [show (16 + c.val) % 16 = c.val by omega,
        show (16 + c.val) / 16 = 1 by omega, Nat.mul_one,
        show 16 * t + 8 + 2 * (p.val - 4) = 16 * t + 2 * p.val by omega]
  rw [hPre]
  have hDot := wmmaDot_of_loadedRegs vgprs baseA baseB
    (fun r k => A (ti * 128 + twA.val * 16 + r.val) (16 * t + k.val))
    (fun k c => B (16 * t + k.val) (tj * 128 + twB.val * 16 + c.val))
    ((List.range (16 * t)).foldl
      (fun s k => s + A (ti * 128 + twA.val * 16 + wmmaRowOf l ele.val) k *
        B k (tj * 128 + twB.val * 16 + wmmaColOf l)) 0)
    hA_val hB_val hAreg hBreg row col (hAcc row col)
  rw [show row.val = wmmaRowOf l ele.val from rfl, show col.val = wmmaColOf l from rfl] at hDot
  rw [hDot]
  congr 1
  exact range_foldl_step16
    (fun k => A (ti * 128 + twA.val * 16 + wmmaRowOf l ele.val) k *
      B k (tj * 128 + twB.val * 16 + wmmaColOf l)) t

-- ---------------------------------------------------------------------------
-- Multi-Wave Workgroup Invariants & Modular Proof Chunks
-- ---------------------------------------------------------------------------

/-- Accumulator VGPR base (`56..112` in steps of 8) for wave sub-tile `(ms, ns) ∈ Fin 2 × Fin 4`. -/
@[inline] def accBase (ms : Fin 2) (ns : Fin 4) : Nat :=
  56 + 8 * (ms.val + 2 * ns.val)

/-- Private state invariant held by wave `w : Fin 8` at loop header `i` (`kTiles = 2 * i`). -/
structure WaveHeaderInv (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (w : Fin 8) (i : Nat) (wp : BvWavePriv 32) : Prop where
  s4 : wp.sgprs 4 = (bvSplitPtr64 aPtr).1
  s5 : wp.sgprs 5 = (bvSplitPtr64 aPtr).2
  s6 : wp.sgprs 6 = (bvSplitPtr64 bPtr).1
  s7 : wp.sgprs 7 = (bvSplitPtr64 bPtr).2
  s8 : wp.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : wp.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : wp.sgprs 11 = BitVec.ofNat 32 (128 * bn)
  s12 : wp.sgprs 12 = BitVec.ofNat 32 (32 * (kLoop + 1))
  s13 : wp.sgprs 13 = BitVec.ofNat 32 kLoop
  s14 : wp.sgprs 14 = BitVec.ofNat 32 (128 * tj)
  s15 : wp.sgprs 15 = BitVec.ofNat 32 (128 * ti)
  s16 : wp.sgprs 16 = 32#32
  s17 : wp.sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn))
  s20 : wp.sgprs 20 = BitVec.ofNat 32 i
  v0 : ∀ l : Fin 32, wp.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v1 : ∀ l : Fin 32, wp.vgprs l 1 = BitVec.ofNat 32
    (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 1))
  v2 : ∀ l : Fin 32, wp.vgprs l 2 = BitVec.ofNat 32
    (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 1))
  v3 : ∀ l : Fin 32, wp.vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l)
  v4 : ∀ l : Fin 32, wp.vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l)
  v5 : ∀ l : Fin 32, wp.vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1))
  v6 : ∀ l : Fin 32, wp.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l)
  v7 : ∀ l : Fin 32, wp.vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1))
  evenA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (8 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i) + 8 * (l.val / 16) + 2 * d + 1)))
  evenB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (12 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i) + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i) + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16)))
  oddA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (16 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1)))
  oddB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (20 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16)))
  acc : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
    wp.vgprs l (accBase ms ns + ele.val) = natToF32Bits
      ((List.range (16 * (2 * i))).foldl
        (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
          B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)

/-- Full 8-wave workgroup ping-pong loop header invariant. -/
structure WgPingPongInv (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32) (i : Nat)
    (st : BvWorkgroupState 8 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  waves_inv : ∀ w : Fin 8, WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w i (st.waves w)

/-- Private state invariant for wave `w : Fin 8` between `phase0` and `phase1`
(`evenA/B` prefetched for tile `2*i + 2`, accumulators updated through tile `2*i + 1`). -/
structure WaveMidInv (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (w : Fin 8) (i : Nat) (wp : BvWavePriv 32) : Prop where
  s4 : wp.sgprs 4 = (bvSplitPtr64 aPtr).1
  s5 : wp.sgprs 5 = (bvSplitPtr64 aPtr).2
  s6 : wp.sgprs 6 = (bvSplitPtr64 bPtr).1
  s7 : wp.sgprs 7 = (bvSplitPtr64 bPtr).2
  s8 : wp.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : wp.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : wp.sgprs 11 = BitVec.ofNat 32 (128 * bn)
  s12 : wp.sgprs 12 = BitVec.ofNat 32 (32 * (kLoop + 1))
  s13 : wp.sgprs 13 = BitVec.ofNat 32 kLoop
  s14 : wp.sgprs 14 = BitVec.ofNat 32 (128 * tj)
  s15 : wp.sgprs 15 = BitVec.ofNat 32 (128 * ti)
  s16 : wp.sgprs 16 = 32#32
  s17 : wp.sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn))
  s20 : wp.sgprs 20 = BitVec.ofNat 32 i
  v0 : ∀ l : Fin 32, wp.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v1 : ∀ l : Fin 32, wp.vgprs l 1 = BitVec.ofNat 32
    (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 2))
  v2 : ∀ l : Fin 32, wp.vgprs l 2 = BitVec.ofNat 32
    (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (2 * i + 2))
  v3 : ∀ l : Fin 32, wp.vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l)
  v4 : ∀ l : Fin 32, wp.vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l)
  v5 : ∀ l : Fin 32, wp.vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1))
  v6 : ∀ l : Fin 32, wp.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l)
  v7 : ∀ l : Fin 32, wp.vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1))
  evenA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (8 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d + 1)))
  evenB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (12 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i + 2) + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16)))
  oddA : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (16 + d) = packBf16Pair
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d)))
      (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1)))
  oddB : ∀ (l : Fin 32) (d : Nat), d < 4 →
    wp.vgprs l (20 + d) = packBf16Pair
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
      (natToBf16Bits (B (16 * (2 * i + 1) + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16)))
  acc : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
    wp.vgprs l (accBase ms ns + ele.val) = natToF32Bits
      ((List.range (16 * (2 * i + 1))).foldl
        (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
          B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)

structure WgPingPongMid (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32) (i : Nat)
    (st : BvWorkgroupState 8 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  waves_mid : ∀ w : Fin 8, WaveMidInv bm bn kLoop ti tj aPtr bPtr cPtr A B w i (st.waves w)

-- BitVec 32 helper equations for prolog & addressing:
omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_r16 (w : Fin 8) (l : Fin 32) :
    (15#32 &&& BitVec.ofNat 32 (w.val * 32 + l.val)) = BitVec.ofNat 32 (l.val % 16) := by
  have := w.isLt; have := l.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_2wh (w : Fin 8) (l : Fin 32) :
    (BitVec.ofNat 32 (w.val * 32 + l.val) >>> ((4#32).toNat % 32)) =
      BitVec.ofNat 32 (2 * w.val + l.val / 16) := by
  have := w.isLt; have := l.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_h16 (w : Fin 8) (l : Fin 32) :
    (1#32 &&& BitVec.ofNat 32 (2 * w.val + l.val / 16)) = BitVec.ofNat 32 (l.val / 16) := by
  have := w.isLt; have := l.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_w (w : Fin 8) (l : Fin 32) :
    (BitVec.ofNat 32 (w.val * 32 + l.val) >>> ((5#32).toNat % 32)) = BitVec.ofNat 32 w.val := by
  have := w.isLt; have := l.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_rowLocal (w : Fin 8) (l : Fin 32) :
    ((BitVec.ofNat 32 w.val <<< ((4#32).toNat % 32)) + BitVec.ofNat 32 (l.val % 16)) =
      BitVec.ofNat 32 (w.val * 16 + l.val % 16) := by
  have := w.isLt; have := l.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_swizWr (w : Fin 8) (l : Fin 32) :
    ((BitVec.ofNat 32 (2 * w.val + l.val / 16) <<< ((8#32).toNat % 32)) +
      ((BitVec.ofNat 32 (l.val / 16) ^^^ BitVec.ofNat 32 (l.val % 16)) <<< ((4#32).toNat % 32))) =
      BitVec.ofNat 32 (swizWriteByte (512 * w.val) l) := by
  have hw := w.isLt; have hl := l.isLt
  have hx : (l.val / 16) ^^^ (l.val % 16) < 16 := xor_lt_16 (by omega) (by omega)
  have hxcomm : (l.val / 16) ^^^ (l.val % 16) = (l.val % 16) ^^^ (l.val / 16) := Nat.xor_comm _ _
  have h1 : 256 * (2 * w.val + l.val / 16) + 16 * ((l.val / 16) ^^^ (l.val % 16)) =
      swizWriteByte (512 * w.val) l := by
    unfold swizWriteByte TiledWmmaGemmRdna3.swizWriteByte
    rw [hxcomm]; omega
  roof_bv_word [h1]

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_wm (w : Fin 8) :
    (BitVec.ofNat 32 w.val >>> ((1#32).toNat % 32)) = BitVec.ofNat 32 (w.val / 2) := by
  have := w.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_wn (w : Fin 8) :
    (1#32 &&& BitVec.ofNat 32 w.val) = BitVec.ofNat 32 (w.val % 2) := by
  have := w.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_r16_x16 (l : Fin 32) :
    (BitVec.ofNat 32 (l.val % 16) <<< ((4#32).toNat % 32)) = BitVec.ofNat 32 (16 * (l.val % 16)) := by
  have := l.isLt; roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_r16xor1_x16 (l : Fin 32) :
    ((1#32 ^^^ BitVec.ofNat 32 (l.val % 16)) <<< ((4#32).toNat % 32)) =
      BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1)) := by
  have hl := l.isLt
  have hx : 1 ^^^ (l.val % 16) < 16 := xor_lt_16 (by omega) (by omega)
  have hxcomm : 1 ^^^ (l.val % 16) = (l.val % 16) ^^^ 1 := Nat.xor_comm 1 _
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_ldsRdALo (w : Fin 8) (l : Fin 32) :
    ((BitVec.ofNat 32 (w.val / 2) <<< ((10#32).toNat % 32)) + BitVec.ofNat 32 (16 * (l.val % 16))) =
      BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l) := by
  have hw := w.isLt; have hl := l.isLt
  unfold swizReadLoByte TiledWmmaGemmRdna3.swizReadLoByte
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_ldsRdAHi (w : Fin 8) (l : Fin 32) :
    ((BitVec.ofNat 32 (w.val / 2) <<< ((10#32).toNat % 32)) + BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))) =
      BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1)) := by
  have hw := w.isLt; have hl := l.isLt
  have hx : (l.val % 16) ^^^ 1 < 16 := xor_lt_16 (by omega) (by decide)
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_ldsRdBLo (w : Fin 8) (l : Fin 32) :
    ((BitVec.ofNat 32 (w.val % 2) <<< ((11#32).toNat % 32)) + BitVec.ofNat 32 (16 * (l.val % 16))) =
      BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l) := by
  have hw := w.isLt; have hl := l.isLt
  unfold swizReadLoByte TiledWmmaGemmRdna3.swizReadLoByte
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_tid_ldsRdBHi (w : Fin 8) (l : Fin 32) :
    ((BitVec.ofNat 32 (w.val % 2) <<< ((11#32).toNat % 32)) + BitVec.ofNat 32 (16 * ((l.val % 16) ^^^ 1))) =
      BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1)) := by
  have hw := w.isLt; have hl := l.isLt
  have hx : (l.val % 16) ^^^ 1 < 16 := xor_lt_16 (by omega) (by decide)
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_ab_tile0_exact (ti K : Nat) (w : Fin 8) (l : Fin 32)
    (_hKlt : K < 2 ^ 32) (hTi128 : 128 * ti < 2 ^ 32)
    (_hProd : K * (ti * 128 + w.val * 16 + l.val % 16) < 2 ^ 31)
    (_hBound : 2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16) < 2 ^ 32) :
    ((BitVec.ofNat 32 (l.val / 16) <<< ((4#32).toNat % 32)) +
      ((BitVec.ofNat 32 K * (BitVec.ofNat 32 (128 * ti) + BitVec.ofNat 32 (w.val * 16 + l.val % 16))) <<<
        ((1#32).toNat % 32))) =
      BitVec.ofNat 32 (2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16)) := by
  have hl := l.isLt; have hw := w.isLt
  have h1 : (128 * ti) + (w.val * 16 + l.val % 16) = ti * 128 + w.val * 16 + l.val % 16 := by omega
  have h2 : K * (ti * 128 + w.val * 16 + l.val % 16) = (ti * 128 + w.val * 16 + l.val % 16) * K :=
    Nat.mul_comm _ _
  have hlt1 : ti * 128 + w.val * 16 + l.val % 16 < 2 ^ 32 := by omega
  roof_bv_word [h1, h2]

omit [OpLean.Lang.HwFp] in
private lemma ab_step_off (x k : Nat)
    (h : x + 32 * (k + 1) < 2 ^ 32) :
    32#32 + BitVec.ofNat 32 (x + 32 * k) = BitVec.ofNat 32 (x + 32 * (k + 1)) := by
  have h1 : x + 32 * k < 2 ^ 32 := by omega
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma ind_a_addr_eq (aPtr : BitVec 64) (K kTile ti : Nat) (w : Fin 8) (l : Fin 32) {d : Nat}
    (hBound : 2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32) :
    aPtr + (BitVec.ofNat 32 (2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) +
      16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 + BitVec.ofNat 64 (4 * d) =
      aPtr + BitVec.ofNat 64 (2 * ((ti * 128 + w.val * 16 + l.val % 16) * K +
        (16 * kTile + 8 * (l.val / 16) + 2 * d))) := by
  have h1 : (BitVec.ofNat 32 (2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) +
      16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 =
      BitVec.ofNat 64 (2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) +
        16 * (l.val / 16) + 32 * kTile) := by roof_bv_word
  have hlin : (2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile) + 4 * d =
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * K + (16 * kTile + 8 * (l.val / 16) + 2 * d)) := by
    omega
  rw [h1, BitVec.add_assoc, ← BitVec.ofNat_add, hlin]

omit [OpLean.Lang.HwFp] in
private lemma ind_b_addr_eq (bPtr : BitVec 64) (K kTile tj : Nat) (w : Fin 8) (l : Fin 32) {d : Nat}
    (hBound : 2 * ((tj * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32) :
    bPtr + (BitVec.ofNat 32 (2 * ((tj * 128 + w.val * 16 + l.val % 16) * K) +
      16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 + BitVec.ofNat 64 (4 * d) =
      bPtr + BitVec.ofNat 64 (2 * ((tj * 128 + w.val * 16 + l.val % 16) * K +
        (16 * kTile + 8 * (l.val / 16) + 2 * d))) := by
  have h1 : (BitVec.ofNat 32 (2 * ((tj * 128 + w.val * 16 + l.val % 16) * K) +
      16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 =
      BitVec.ofNat 64 (2 * ((tj * 128 + w.val * 16 + l.val % 16) * K) +
        16 * (l.val / 16) + 32 * kTile) := by roof_bv_word
  have hlin : (2 * ((tj * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile) + 4 * d =
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * K + (16 * kTile + 8 * (l.val / 16) + 2 * d)) := by
    omega
  rw [h1, BitVec.add_assoc, ← BitVec.ofNat_add, hlin]

omit [OpLean.Lang.HwFp] in
private lemma hbm_a_ind_b128_at (aPtr : BitVec 64) (K kTile ti : Nat) (w : Fin 8) (l : Fin 32)
    (A : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hBound : 2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hK : 16 * kTile + 16 ≤ K)
    (hA_mem : ∀ (r : Fin 128) (p : Nat), 2 * p + 1 < K →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 128 + r.val) * K + 2 * p))) =
        packBf16Pair (natToBf16Bits (A (ti * 128 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p + 1)))) :
    ∀ d < 4,
      hbmInit (aPtr +
        (BitVec.ofNat 32 (2 * ((ti * 128 + w.val * 16 + l.val % 16) * K) +
          16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 +
        BitVec.ofNat 64 (4 * d)) =
        packBf16Pair
          (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * kTile + 8 * (l.val / 16) + 2 * d)))
          (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * kTile + 8 * (l.val / 16) + 2 * d + 1))) := by
  intro d hd
  have hw := w.isLt; have hl := l.isLt
  rw [ind_a_addr_eq aPtr K kTile ti w l hBound]
  have hp : 2 * (8 * kTile + 4 * (l.val / 16) + d) = 16 * kTile + 8 * (l.val / 16) + 2 * d := by omega
  have ha := hA_mem ⟨w.val * 16 + l.val % 16, by omega⟩ (8 * kTile + 4 * (l.val / 16) + d) (by omega)
  dsimp only at ha
  rw [hp, ← Nat.add_assoc (ti * 128)] at ha
  exact ha

omit [OpLean.Lang.HwFp] in
private lemma hbm_b_ind_b128_at (bPtr : BitVec 64) (K kTile tj : Nat) (w : Fin 8) (l : Fin 32)
    (B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hBound : 2 * ((tj * 128 + w.val * 16 + l.val % 16) * K) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hK : 16 * kTile + 16 ≤ K)
    (hB_mem : ∀ (c : Fin 128) (p : Nat), 2 * p + 1 < K →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 128 + c.val) * K + 2 * p))) =
        packBf16Pair (natToBf16Bits (B (2 * p) (tj * 128 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 128 + c.val)))) :
    ∀ d < 4,
      hbmInit (bPtr +
        (BitVec.ofNat 32 (2 * ((tj * 128 + w.val * 16 + l.val % 16) * K) +
          16 * (l.val / 16) + 32 * kTile)).zeroExtend 64 +
        BitVec.ofNat 64 (4 * d)) =
        packBf16Pair
          (natToBf16Bits (B (16 * kTile + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
          (natToBf16Bits (B (16 * kTile + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16))) := by
  intro d hd
  have hw := w.isLt; have hl := l.isLt
  rw [ind_b_addr_eq bPtr K kTile tj w l hBound]
  have hp : 2 * (8 * kTile + 4 * (l.val / 16) + d) = 16 * kTile + 8 * (l.val / 16) + 2 * d := by omega
  have hb := hB_mem ⟨w.val * 16 + l.val % 16, by omega⟩ (8 * kTile + 4 * (l.val / 16) + d) (by omega)
  dsimp only at hb
  rw [hp, ← Nat.add_assoc (tj * 128)] at hb
  exact hb

-- ---------------------------------------------------------------------------
-- Prolog Proof (`8` chunks ≤ 16 instructions each, lifted via `roofWgWP_of_readOnly`)
-- ---------------------------------------------------------------------------

private lemma roofBvWP_mono {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s : GStmt} {st : BvWaveState W} {Q Q' : BvWaveState W → Prop}
    (h : RoofBvWP prog base exitId s st Q) (hQ : ∀ st', Q st' → Q' st') :
    RoofBvWP prog base exitId s st Q' := fun hm =>
  let ⟨stF, hs, hq⟩ := h hm
  ⟨stF, hs, hQ stF hq⟩

omit [OpLean.Lang.HwFp] in
private lemma natToF32Bits_zero : natToF32Bits 0 = 0#32 := by decide

omit [OpLean.Lang.HwFp] in
private lemma updLds_agprs {W : Nat} (st : BvWaveState W) (m : Nat → BitVec 32) (l : Fin W) (r : Nat) :
    (st.updLds m).agprs l r = st.agprs l r := by unfold BvWaveState.updLds; rfl

omit [OpLean.Lang.HwFp] in
private lemma updHbm_agprs {W : Nat} (st : BvWaveState W) (m : BitVec 64 → BitVec 32) (l : Fin W) (r : Nat) :
    (st.updHbm m).agprs l r = st.agprs l r := by unfold BvWaveState.updHbm; rfl

private structure PrologMid1 (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (w : Fin 8) (st : BvWaveState 32) : Prop where
  hbm_eq : ∀ _ : BitVec 64 → BitVec 32, st.hbm = st.hbm
  s4 : st.sgprs 4 = (bvSplitPtr64 aPtr).1
  s5 : st.sgprs 5 = (bvSplitPtr64 aPtr).2
  s6 : st.sgprs 6 = (bvSplitPtr64 bPtr).1
  s7 : st.sgprs 7 = (bvSplitPtr64 bPtr).2
  s8 : st.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : st.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : st.sgprs 11 = BitVec.ofNat 32 (128 * bn)
  s12 : st.sgprs 12 = BitVec.ofNat 32 (32 * (kLoop + 1))
  s13 : st.sgprs 13 = BitVec.ofNat 32 kLoop
  s14 : st.sgprs 14 = BitVec.ofNat 32 (128 * tj)
  s15 : st.sgprs 15 = BitVec.ofNat 32 (128 * ti)
  s16 : st.sgprs 16 = 32#32
  s17 : st.sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn))
  s20 : st.sgprs 20 = 0#32
  v0 : ∀ l : Fin 32, st.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)

private structure PrologMid2 (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (w : Fin 8) (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
    (st : BvWaveState 32) : Prop where
  hbm_eq : st.hbm = hbmInit
  lds_eq : st.lds = ldsInit
  s4 : st.sgprs 4 = (bvSplitPtr64 aPtr).1
  s5 : st.sgprs 5 = (bvSplitPtr64 aPtr).2
  s6 : st.sgprs 6 = (bvSplitPtr64 bPtr).1
  s7 : st.sgprs 7 = (bvSplitPtr64 bPtr).2
  s8 : st.sgprs 8 = (bvSplitPtr64 cPtr).1
  s9 : st.sgprs 9 = (bvSplitPtr64 cPtr).2
  s11 : st.sgprs 11 = BitVec.ofNat 32 (128 * bn)
  s12 : st.sgprs 12 = BitVec.ofNat 32 (32 * (kLoop + 1))
  s13 : st.sgprs 13 = BitVec.ofNat 32 kLoop
  s14 : st.sgprs 14 = BitVec.ofNat 32 (128 * tj)
  s15 : st.sgprs 15 = BitVec.ofNat 32 (128 * ti)
  s16 : st.sgprs 16 = 32#32
  s17 : st.sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn))
  s20 : st.sgprs 20 = 0#32
  v0 : ∀ l : Fin 32, st.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  v1 : ∀ l : Fin 32, st.vgprs l 1 = BitVec.ofNat 32
    (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
  v2 : ∀ l : Fin 32, st.vgprs l 2 = BitVec.ofNat 32
    (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
  v3 : ∀ l : Fin 32, st.vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l)
  v4 : ∀ l : Fin 32, st.vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l)
  v5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1))
  v6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l)
  v7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1))

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl7 (x : Nat) (hx : 128 * x < 2 ^ 32) :
    (BitVec.ofNat 32 x <<< ((7#32).toNat % 32)) = BitVec.ofNat 32 (128 * x) := by
  have hx0 : x < 2 ^ 32 := by omega
  roof_bv_word

omit [OpLean.Lang.HwFp] in
private lemma bv32_shl3 (x : Nat) (hx : 8 * x < 2 ^ 32) :
    (BitVec.ofNat 32 x <<< ((3#32).toNat % 32)) = BitVec.ofNat 32 (8 * x) := by
  have hx0 : x < 2 ^ 32 := by omega
  roof_bv_word

private lemma prolog_c1_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (wgZ : BitVec 32)
    (w : Fin 8)
    (hN8 : 8 * (128 * bn) < 2 ^ 32) (hTi128 : 128 * ti < 2 ^ 32) (hTj128 : 128 * tj < 2 ^ 32)
    (hbmInit : BitVec 64 → BitVec 32) (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st1,
      st1.hbm = hbmInit → st1.lds = (fun _ => 0#32) →
      PrologMid1 bn kLoop ti tj aPtr bPtr cPtr w st1 →
      RoofBvWP prog base' exitId tail st1 Q) :
    let K := 32 * (kLoop + 1)
    let M := 128 * bm
    let N := 128 * bn
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    let st₀ := waveView (abiInitBvWorkgroupState 8 32 IndustrialWmmaGemmRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ) w
    RoofBvWP prog base exitId (takeSeqWith 12 ppProlog tail) st₀ Q := by
  dsimp only
  rw [waveView_abiInit]
  roof_bv_exec
  refine hCont _ _ (by funext a; roof_bv_simp) (by funext a; roof_bv_simp) ?_
  refine ⟨fun _ => rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals first | (roof_bv_simp; done) |
    (intro l; roof_bv_simp) |
    (roof_bv_simp; exact bv32_shl7 _ hTj128) |
    (roof_bv_simp; exact bv32_shl7 _ hTi128) |
    (roof_bv_simp; exact bv32_shl3 _ hN8)

private lemma prolog_c2_wp {prog : Cdna3Program} {base exitId : Nat}
    (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (w : Fin 8) (hKlt : 32 * (kLoop + 1) < 2 ^ 32)
    (hTi128 : 128 * ti < 2 ^ 32) (hTj128 : 128 * tj < 2 ^ 32)
    (hProdA : ∀ l : Fin 32, (32 * (kLoop + 1)) * (ti * 128 + w.val * 16 + l.val % 16) < 2 ^ 31)
    (hProdB : ∀ l : Fin 32, (32 * (kLoop + 1)) * (tj * 128 + w.val * 16 + l.val % 16) < 2 ^ 31)
    (hBoundA0 : ∀ l : Fin 32,
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) < 2 ^ 32)
    (hBoundB0 : ∀ l : Fin 32,
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) < 2 ^ 32)
    (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
    (st1 : BvWaveState 32) (hh : st1.hbm = hbmInit) (hl : st1.lds = ldsInit)
    (h1 : PrologMid1 bn kLoop ti tj aPtr bPtr cPtr w st1)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st2,
      st2.hbm = hbmInit → st2.lds = ldsInit →
      PrologMid1 bn kLoop ti tj aPtr bPtr cPtr w st2 →
      (∀ l : Fin 32, st2.vgprs l 1 = BitVec.ofNat 32
        (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))) →
      (∀ l : Fin 32, st2.vgprs l 2 = BitVec.ofNat 32
        (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))) →
      (∀ l : Fin 32, st2.vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l)) →
      (∀ l : Fin 32, st2.vgprs l 24 = BitVec.ofNat 32 (l.val % 16)) →
      (∀ l : Fin 32, st2.vgprs l 27 = BitVec.ofNat 32 w.val) →
      RoofBvWP prog base' exitId tail st2 Q) :
    RoofBvWP prog base exitId (takeSeqWith 16 (dropSeq 12 ppProlog) tail) st1 Q := by
  roof_bv_exec [h1.s12, h1.s14, h1.s15, h1.v0,
    bv32_tid_r16, bv32_tid_2wh, bv32_tid_h16, bv32_tid_w, bv32_tid_rowLocal]
  refine hCont _ _ (by funext a; roof_bv_simp [hh]) (by funext a; roof_bv_simp [hl]) ?_ ?_ ?_ ?_ ?_ ?_
  · refine ⟨fun _ => rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · roof_bv_simp; exact h1.s4
    · roof_bv_simp; exact h1.s5
    · roof_bv_simp; exact h1.s6
    · roof_bv_simp; exact h1.s7
    · roof_bv_simp; exact h1.s8
    · roof_bv_simp; exact h1.s9
    · roof_bv_simp; exact h1.s11
    · roof_bv_simp; exact h1.s12
    · roof_bv_simp; exact h1.s13
    · roof_bv_simp; exact h1.s14
    · roof_bv_simp; exact h1.s15
    · roof_bv_simp; exact h1.s16
    · roof_bv_simp; exact h1.s17
    · roof_bv_simp; exact h1.s20
    · intro l; roof_bv_simp; exact h1.v0 l
  · intro l; roof_bv_simp; exact bv32_ab_tile0_exact ti _ w l hKlt hTi128 (hProdA l) (hBoundA0 l)
  · intro l; roof_bv_simp; exact bv32_ab_tile0_exact tj _ w l hKlt hTj128 (hProdB l) (hBoundB0 l)
  · intro l; roof_bv_simp; exact bv32_tid_swizWr w l
  · intro l; roof_bv_simp
  · intro l; roof_bv_simp

private lemma prolog_c3_wp {prog : Cdna3Program} {base exitId : Nat}
    (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (w : Fin 8)
    (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
    (st2 : BvWaveState 32) (hh : st2.hbm = hbmInit) (hl : st2.lds = ldsInit)
    (h1 : PrologMid1 bn kLoop ti tj aPtr bPtr cPtr w st2)
    (hv1 : ∀ l : Fin 32, st2.vgprs l 1 = BitVec.ofNat 32
      (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)))
    (hv2 : ∀ l : Fin 32, st2.vgprs l 2 = BitVec.ofNat 32
      (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)))
    (hv3 : ∀ l : Fin 32, st2.vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l))
    (hv24 : ∀ l : Fin 32, st2.vgprs l 24 = BitVec.ofNat 32 (l.val % 16))
    (hv27 : ∀ l : Fin 32, st2.vgprs l 27 = BitVec.ofNat 32 w.val)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st3, PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st3 →
      RoofBvWP prog base' exitId tail st3 Q) :
    RoofBvWP prog base exitId (takeSeqWith 9 (dropSeq 28 ppProlog) tail) st2 Q := by
  roof_bv_exec [hv24, hv27, bv32_tid_wm, bv32_tid_wn, bv32_tid_r16_x16, bv32_tid_r16xor1_x16]
  refine hCont _ _ ?_
  refine ⟨by funext a; roof_bv_simp [hh], by funext a; roof_bv_simp [hl],
    by roof_bv_simp; exact h1.s4, by roof_bv_simp; exact h1.s5,
    by roof_bv_simp; exact h1.s6, by roof_bv_simp; exact h1.s7,
    by roof_bv_simp; exact h1.s8, by roof_bv_simp; exact h1.s9,
    by roof_bv_simp; exact h1.s11, by roof_bv_simp; exact h1.s12,
    by roof_bv_simp; exact h1.s13, by roof_bv_simp; exact h1.s14,
    by roof_bv_simp; exact h1.s15, by roof_bv_simp; exact h1.s16,
    by roof_bv_simp; exact h1.s17, by roof_bv_simp; exact h1.s20,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals (intro l; roof_bv_simp)
  · exact h1.v0 l
  · exact hv1 l
  · exact hv2 l
  · exact hv3 l
  · exact bv32_tid_ldsRdALo w l
  · exact bv32_tid_ldsRdAHi w l
  · exact bv32_tid_ldsRdBLo w l
  · exact bv32_tid_ldsRdBHi w l

private lemma prolog_z0_wp {prog : Cdna3Program} {base exitId : Nat}
    (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (w : Fin 8)
    (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
    (st : BvWaveState 32) (hm : PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st', PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st' →
      (∀ r l, 56 ≤ r → r < 72 → st'.vgprs l r = 0#32) →
      RoofBvWP prog base' exitId tail st' Q) :
    RoofBvWP prog base exitId (takeSeqWith 16 (dropSeq 37 ppProlog) tail) st Q := by
  roof_bv_exec
  refine hCont _ _ ⟨by funext a; roof_bv_simp [hm.hbm_eq], by funext a; roof_bv_simp [hm.lds_eq],
    by roof_bv_simp; exact hm.s4, by roof_bv_simp; exact hm.s5,
    by roof_bv_simp; exact hm.s6, by roof_bv_simp; exact hm.s7,
    by roof_bv_simp; exact hm.s8, by roof_bv_simp; exact hm.s9,
    by roof_bv_simp; exact hm.s11, by roof_bv_simp; exact hm.s12,
    by roof_bv_simp; exact hm.s13, by roof_bv_simp; exact hm.s14,
    by roof_bv_simp; exact hm.s15, by roof_bv_simp; exact hm.s16,
    by roof_bv_simp; exact hm.s17, by roof_bv_simp; exact hm.s20,
    fun l => by roof_bv_simp; exact hm.v0 l,
    fun l => by roof_bv_simp; exact hm.v1 l,
    fun l => by roof_bv_simp; exact hm.v2 l,
    fun l => by roof_bv_simp; exact hm.v3 l,
    fun l => by roof_bv_simp; exact hm.v4 l,
    fun l => by roof_bv_simp; exact hm.v5 l,
    fun l => by roof_bv_simp; exact hm.v6 l,
    fun l => by roof_bv_simp; exact hm.v7 l⟩ ?_
  intro r l hr0 hr1
  obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
         rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl :
      r = 56 ∨ r = 57 ∨ r = 58 ∨ r = 59 ∨ r = 60 ∨ r = 61 ∨ r = 62 ∨ r = 63 ∨
      r = 64 ∨ r = 65 ∨ r = 66 ∨ r = 67 ∨ r = 68 ∨ r = 69 ∨ r = 70 ∨ r = 71 := by omega
  all_goals roof_bv_simp

private lemma prolog_z1_wp {prog : Cdna3Program} {base exitId : Nat}
    (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (w : Fin 8)
    (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
    (st : BvWaveState 32) (hm : PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st)
    (hz0 : ∀ r l, 56 ≤ r → r < 72 → st.vgprs l r = 0#32)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st', PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st' →
      (∀ r l, 56 ≤ r → r < 88 → st'.vgprs l r = 0#32) →
      RoofBvWP prog base' exitId tail st' Q) :
    RoofBvWP prog base exitId (takeSeqWith 16 (dropSeq 53 ppProlog) tail) st Q := by
  roof_bv_exec
  refine hCont _ _ ⟨by funext a; roof_bv_simp [hm.hbm_eq], by funext a; roof_bv_simp [hm.lds_eq],
    by roof_bv_simp; exact hm.s4, by roof_bv_simp; exact hm.s5,
    by roof_bv_simp; exact hm.s6, by roof_bv_simp; exact hm.s7,
    by roof_bv_simp; exact hm.s8, by roof_bv_simp; exact hm.s9,
    by roof_bv_simp; exact hm.s11, by roof_bv_simp; exact hm.s12,
    by roof_bv_simp; exact hm.s13, by roof_bv_simp; exact hm.s14,
    by roof_bv_simp; exact hm.s15, by roof_bv_simp; exact hm.s16,
    by roof_bv_simp; exact hm.s17, by roof_bv_simp; exact hm.s20,
    fun l => by roof_bv_simp; exact hm.v0 l,
    fun l => by roof_bv_simp; exact hm.v1 l,
    fun l => by roof_bv_simp; exact hm.v2 l,
    fun l => by roof_bv_simp; exact hm.v3 l,
    fun l => by roof_bv_simp; exact hm.v4 l,
    fun l => by roof_bv_simp; exact hm.v5 l,
    fun l => by roof_bv_simp; exact hm.v6 l,
    fun l => by roof_bv_simp; exact hm.v7 l⟩ ?_
  intro r l hr0 hr1
  by_cases hprev : r < 72
  · simp (disch := omega) only [updVgpr_vgprs_ne]; exact hz0 r l hr0 hprev
  · obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
           rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl :
        r = 72 ∨ r = 73 ∨ r = 74 ∨ r = 75 ∨ r = 76 ∨ r = 77 ∨ r = 78 ∨ r = 79 ∨
        r = 80 ∨ r = 81 ∨ r = 82 ∨ r = 83 ∨ r = 84 ∨ r = 85 ∨ r = 86 ∨ r = 87 := by omega
    all_goals roof_bv_simp

private lemma prolog_z2_wp {prog : Cdna3Program} {base exitId : Nat}
    (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (w : Fin 8)
    (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
    (st : BvWaveState 32) (hm : PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st)
    (hz1 : ∀ r l, 56 ≤ r → r < 88 → st.vgprs l r = 0#32)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st', PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st' →
      (∀ r l, 56 ≤ r → r < 104 → st'.vgprs l r = 0#32) →
      RoofBvWP prog base' exitId tail st' Q) :
    RoofBvWP prog base exitId (takeSeqWith 16 (dropSeq 69 ppProlog) tail) st Q := by
  roof_bv_exec
  refine hCont _ _ ⟨by funext a; roof_bv_simp [hm.hbm_eq], by funext a; roof_bv_simp [hm.lds_eq],
    by roof_bv_simp; exact hm.s4, by roof_bv_simp; exact hm.s5,
    by roof_bv_simp; exact hm.s6, by roof_bv_simp; exact hm.s7,
    by roof_bv_simp; exact hm.s8, by roof_bv_simp; exact hm.s9,
    by roof_bv_simp; exact hm.s11, by roof_bv_simp; exact hm.s12,
    by roof_bv_simp; exact hm.s13, by roof_bv_simp; exact hm.s14,
    by roof_bv_simp; exact hm.s15, by roof_bv_simp; exact hm.s16,
    by roof_bv_simp; exact hm.s17, by roof_bv_simp; exact hm.s20,
    fun l => by roof_bv_simp; exact hm.v0 l,
    fun l => by roof_bv_simp; exact hm.v1 l,
    fun l => by roof_bv_simp; exact hm.v2 l,
    fun l => by roof_bv_simp; exact hm.v3 l,
    fun l => by roof_bv_simp; exact hm.v4 l,
    fun l => by roof_bv_simp; exact hm.v5 l,
    fun l => by roof_bv_simp; exact hm.v6 l,
    fun l => by roof_bv_simp; exact hm.v7 l⟩ ?_
  intro r l hr0 hr1
  by_cases hprev : r < 88
  · simp (disch := omega) only [updVgpr_vgprs_ne]; exact hz1 r l hr0 hprev
  · obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
           rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl :
        r = 88 ∨ r = 89 ∨ r = 90 ∨ r = 91 ∨ r = 92 ∨ r = 93 ∨ r = 94 ∨ r = 95 ∨
        r = 96 ∨ r = 97 ∨ r = 98 ∨ r = 99 ∨ r = 100 ∨ r = 101 ∨ r = 102 ∨ r = 103 := by omega
    all_goals roof_bv_simp

private lemma prolog_z3_wp {prog : Cdna3Program} {base exitId : Nat}
    (bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (w : Fin 8)
    (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
    (st : BvWaveState 32) (hm : PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st)
    (hz2 : ∀ r l, 56 ≤ r → r < 104 → st.vgprs l r = 0#32)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st', PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st' →
      (∀ r l, 56 ≤ r → r < 120 → st'.vgprs l r = 0#32) →
      RoofBvWP prog base' exitId tail st' Q) :
    RoofBvWP prog base exitId (takeSeqWith 16 (dropSeq 85 ppProlog) tail) st Q := by
  roof_bv_exec
  refine hCont _ _ ⟨by funext a; roof_bv_simp [hm.hbm_eq], by funext a; roof_bv_simp [hm.lds_eq],
    by roof_bv_simp; exact hm.s4, by roof_bv_simp; exact hm.s5,
    by roof_bv_simp; exact hm.s6, by roof_bv_simp; exact hm.s7,
    by roof_bv_simp; exact hm.s8, by roof_bv_simp; exact hm.s9,
    by roof_bv_simp; exact hm.s11, by roof_bv_simp; exact hm.s12,
    by roof_bv_simp; exact hm.s13, by roof_bv_simp; exact hm.s14,
    by roof_bv_simp; exact hm.s15, by roof_bv_simp; exact hm.s16,
    by roof_bv_simp; exact hm.s17, by roof_bv_simp; exact hm.s20,
    fun l => by roof_bv_simp; exact hm.v0 l,
    fun l => by roof_bv_simp; exact hm.v1 l,
    fun l => by roof_bv_simp; exact hm.v2 l,
    fun l => by roof_bv_simp; exact hm.v3 l,
    fun l => by roof_bv_simp; exact hm.v4 l,
    fun l => by roof_bv_simp; exact hm.v5 l,
    fun l => by roof_bv_simp; exact hm.v6 l,
    fun l => by roof_bv_simp; exact hm.v7 l⟩ ?_
  intro r l hr0 hr1
  by_cases hprev : r < 104
  · simp (disch := omega) only [updVgpr_vgprs_ne]; exact hz2 r l hr0 hprev
  · obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
           rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl :
        r = 104 ∨ r = 105 ∨ r = 106 ∨ r = 107 ∨ r = 108 ∨ r = 109 ∨ r = 110 ∨ r = 111 ∨
        r = 112 ∨ r = 113 ∨ r = 114 ∨ r = 115 ∨ r = 116 ∨ r = 117 ∨ r = 118 ∨ r = 119 := by omega
    all_goals roof_bv_simp

private lemma prolog_pref_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (w : Fin 8)
    (hBoundA : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hBoundB : ∀ (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (A B : Nat → Nat → Nat) (ldsInit : Nat → BitVec 32) (hbmInit : BitVec 64 → BitVec 32)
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
    (st : BvWaveState 32) (hm : PrologMid2 bn kLoop ti tj aPtr bPtr cPtr w ldsInit hbmInit st)
    (hz3 : ∀ r l, 56 ≤ r → r < 120 → st.vgprs l r = 0#32) :
    RoofBvWP prog base exitId (dropSeq 101 ppProlog) st (fun st' =>
      WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w 0 (privOfWaveState st') ∧
      st'.hbm = hbmInit ∧ st'.lds = ldsInit) := by
  roof_bv_exec [hm.hbm_eq, hm.lds_eq, hm.s4, hm.s5, hm.s6, hm.s7, hm.s16, hm.v1, hm.v2]
  refine ⟨⟨by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s4,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s5,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s6,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s7,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s8,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s9,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s11,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s12,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s13,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s14,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s15,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s16,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s17,
    by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.s20,
    fun l => by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.v0 l,
    fun l => by
      dsimp only [privOfWaveState]; roof_bv_simp
      simpa [Nat.mul_zero, Nat.add_zero, Nat.mul_one] using
        ab_step_off (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0
          (hBoundA 1 l (by omega)),
    fun l => by
      dsimp only [privOfWaveState]; roof_bv_simp
      simpa [Nat.mul_zero, Nat.add_zero, Nat.mul_one] using
        ab_step_off (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0
          (hBoundB 1 l (by omega)),
    fun l => by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.v3 l,
    fun l => by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.v4 l,
    fun l => by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.v5 l,
    fun l => by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.v6 l,
    fun l => by dsimp only [privOfWaveState]; roof_bv_simp; exact hm.v7 l,
    ?_, ?_, ?_, ?_, ?_⟩, trivial, trivial⟩
  · intro l d hd; dsimp only [privOfWaveState]
    have hAll := hbm_a_ind_b128_at aPtr (32 * (kLoop + 1)) 0 ti w l A hbmInit
      (by simpa using hBoundA 0 l (by omega)) (by omega) hA_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 0 (by decide)
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 1 (by decide)
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 2 (by decide)
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 3 (by decide)
  · intro l d hd; dsimp only [privOfWaveState]
    have hAll := hbm_b_ind_b128_at bPtr (32 * (kLoop + 1)) 0 tj w l B hbmInit
      (by simpa using hBoundB 0 l (by omega)) (by omega) hB_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 0 (by decide)
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 1 (by decide)
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 2 (by decide)
    · roof_bv_simp; simpa [Nat.mul_zero, Nat.add_zero] using hAll 3 (by decide)
  · intro l d hd; dsimp only [privOfWaveState]
    have ha1 : 32#32 + BitVec.ofNat 32
          (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) =
        BitVec.ofNat 32
          (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * 1) := by
      simpa [Nat.mul_zero, Nat.add_zero, Nat.mul_one] using ab_step_off
        (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0
        (hBoundA 1 l (by omega))
    have hAll := hbm_a_ind_b128_at aPtr (32 * (kLoop + 1)) 1 ti w l A hbmInit
      (hBoundA 1 l (by omega)) (by omega) hA_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; rw [ha1]; simpa [Nat.mul_one] using hAll 0 (by decide)
    · roof_bv_simp; rw [ha1]; simpa [Nat.mul_one] using hAll 1 (by decide)
    · roof_bv_simp; rw [ha1]; simpa [Nat.mul_one] using hAll 2 (by decide)
    · roof_bv_simp; rw [ha1]; simpa [Nat.mul_one] using hAll 3 (by decide)
  · intro l d hd; dsimp only [privOfWaveState]
    have hb1 : 32#32 + BitVec.ofNat 32
          (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) =
        BitVec.ofNat 32
          (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * 1) := by
      simpa [Nat.mul_zero, Nat.add_zero, Nat.mul_one] using ab_step_off
        (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16)) 0
        (hBoundB 1 l (by omega))
    have hAll := hbm_b_ind_b128_at bPtr (32 * (kLoop + 1)) 1 tj w l B hbmInit
      (hBoundB 1 l (by omega)) (by omega) hB_mem
    obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
    · roof_bv_simp; rw [hb1]; simpa [Nat.mul_one] using hAll 0 (by decide)
    · roof_bv_simp; rw [hb1]; simpa [Nat.mul_one] using hAll 1 (by decide)
    · roof_bv_simp; rw [hb1]; simpa [Nat.mul_one] using hAll 2 (by decide)
    · roof_bv_simp; rw [hb1]; simpa [Nat.mul_one] using hAll 3 (by decide)
  · intro ms ns l ele
    have hms := ms.isLt; have hns := ns.isLt; have hele := ele.isLt
    have hlo : 56 ≤ accBase ms ns + ele.val := by unfold accBase; omega
    have hhi : accBase ms ns + ele.val < 120 := by unfold accBase; omega
    dsimp only [privOfWaveState]
    simp (disch := omega) only [updVgprRange_vgprs_out, updVgpr_vgprs_ne]
    rw [hz3 _ l hlo hhi]
    exact natToF32Bits_zero.symm

private theorem prolog_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (wgZ : BitVec 32)
    (hKlt : 32 * (kLoop + 1) < 2 ^ 32) (hN8 : 8 * (128 * bn) < 2 ^ 32)
    (hTi128 : 128 * ti < 2 ^ 32) (hTj128 : 128 * tj < 2 ^ 32)
    (hProdA : ∀ (w : Fin 8) (l : Fin 32), (32 * (kLoop + 1)) * (ti * 128 + w.val * 16 + l.val % 16) < 2 ^ 31)
    (hProdB : ∀ (w : Fin 8) (l : Fin 32), (32 * (kLoop + 1)) * (tj * 128 + w.val * 16 + l.val % 16) < 2 ^ 31)
    (hBoundA : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (hBoundB : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32)
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 128 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 128 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 128) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 128 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 128 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 128 + c.val)))) :
    let K := 32 * (kLoop + 1)
    let M := 128 * bm
    let N := 128 * bn
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    let st₀ := abiInitBvWorkgroupState 8 32 IndustrialWmmaGemmRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    RoofWgWP prog base exitId ppProlog st₀
      (WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit 0) := by
  dsimp only
  refine roofWgWP_of_readOnly (P := fun w ws => WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w 0 (privOfWaveState ws))
    (fun w => ?_) (fun stepOut hP _ _ => ⟨rfl, fun w => hP w⟩)
  change RoofBvWP prog base exitId
    (takeSeqWith 12 ppProlog
      (takeSeqWith 16 (dropSeq 12 ppProlog)
        (takeSeqWith 9 (dropSeq 28 ppProlog)
          (takeSeqWith 16 (dropSeq 37 ppProlog)
            (takeSeqWith 16 (dropSeq 53 ppProlog)
              (takeSeqWith 16 (dropSeq 69 ppProlog)
                (takeSeqWith 16 (dropSeq 85 ppProlog) (dropSeq 101 ppProlog)))))))) _ _
  refine prolog_c1_wp bm bn kLoop ti tj aPtr bPtr cPtr wgZ w hN8 hTi128 hTj128 hbmInit _ _
    (fun _ st1 hh1 hl1 h1 => ?_)
  refine prolog_c2_wp bn kLoop ti tj aPtr bPtr cPtr w hKlt hTi128 hTj128 (hProdA w) (hProdB w)
    (fun l => by simpa [Nat.mul_zero, Nat.add_zero] using hBoundA w 0 l (by omega))
    (fun l => by simpa [Nat.mul_zero, Nat.add_zero] using hBoundB w 0 l (by omega))
    (fun _ => 0#32) hbmInit st1 hh1 hl1 h1 _ _
    (fun _ st2 hh2 hl2 h2 hv1 hv2 hv3 hv24 hv27 => ?_)
  refine prolog_c3_wp bn kLoop ti tj aPtr bPtr cPtr w (fun _ => 0#32) hbmInit st2 hh2 hl2 h2
    hv1 hv2 hv3 hv24 hv27 _ _ (fun _ st3 hm3 => ?_)
  refine prolog_z0_wp bn kLoop ti tj aPtr bPtr cPtr w (fun _ => 0#32) hbmInit st3 hm3 _ _
    (fun _ st4 hm4 hz0 => ?_)
  refine prolog_z1_wp bn kLoop ti tj aPtr bPtr cPtr w (fun _ => 0#32) hbmInit st4 hm4 hz0 _ _
    (fun _ st5 hm5 hz1 => ?_)
  refine prolog_z2_wp bn kLoop ti tj aPtr bPtr cPtr w (fun _ => 0#32) hbmInit st5 hm5 hz1 _ _
    (fun _ st6 hm6 hz2 => ?_)
  refine prolog_z3_wp bn kLoop ti tj aPtr bPtr cPtr w (fun _ => 0#32) hbmInit st6 hm6 hz2 _ _
    (fun _ st7 hm7 hz3 => ?_)
  exact roofBvWP_mono (prolog_pref_wp bm bn kLoop ti tj aPtr bPtr cPtr w (hBoundA w) (hBoundB w) A B
    (fun _ => 0#32) hbmInit hA_mem hB_mem st7 hm7 hz3) (fun ws ⟨hp, hh, hl⟩ => ⟨hp, hh, hl⟩)

-- ---------------------------------------------------------------------------
-- Shared `lds_write` Epoch & Shared `2×4` WMMA Compute (`phase0/1` & `epilog`)
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
private lemma bv32_swiz512_toNat (w : Fin 8) (l : Fin 32) (ldsOff : Nat) :
    (BitVec.ofNat 32 (swizWriteByte (512 * w.val) l)).toNat + ldsOff =
      swizWriteByte (ldsOff + 512 * w.val) l := by
  have hw := w.isLt
  have hlt := swizWriteByte_lt512 (512 * w.val) l
  have hlt32 : swizWriteByte (512 * w.val) l < 2 ^ 32 := by omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt32]
  unfold swizWriteByte TiledWmmaGemmRdna3.swizWriteByte
  omega

private theorem ldsWrite_single_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 8 32} (regStart ldsOff : Nat) (hlOff : ldsOff % 4 = 0)
    (srcVal : Fin 8 → Fin 32 → Nat → BitVec 32)
    (hv3 : ∀ (w : Fin 8) (l : Fin 32),
      (st.waves w).vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l))
    (hSrc : ∀ (w : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
      (st.waves w).vgprs l (regStart + d) = srcVal w l d)
    {Q : BvWorkgroupState 8 32 → Prop}
    (hPost : ∀ outLds : Nat → BitVec 32,
      (∀ (w : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
        outLds (swizWriteByte (ldsOff + 512 * w.val) l + 4 * d) = srcVal w l d) →
      (∀ a : Nat, (∀ w : Fin 8, ¬ ownedLdsImage ldsOff w a) → outLds a = st.lds a) →
      Q { st with «lds» := outLds }) :
    RoofWgWP prog base exitId
      (.ldsWrite 3 (GRegSpan.v regStart 4) ldsOff .b128 (.xorSwizzle 4 4) 0) st Q := by
  let ldsOut : Fin 8 → Nat → BitVec 32 := fun w =>
    bvWriteLanesNatWidth .b128 (fun _ => 0#32) (swizWriteByte (ldsOff + 512 * w.val)) (srcVal w)
  refine roofWgWP_of_ldsWrite (ownedLdsImage ldsOff) (ownedLdsImage_disj hlOff) st.waves ldsOut
    (fun w ldsCur _ => ?_) (fun outLds hIn hOut => ?_)
  · dsimp only [waveView]
    roof_bv_exec [hv3 w, bv32_swiz512_toNat]
    refine ⟨trivial, ?_, ?_, ?_⟩
    · intro a hna
      rw [bvWriteLanesNatWidth_outside (w := .b128)]
      intro l d hd heq
      exact hna ⟨l, d, hd, heq.symm⟩
    · dsimp only [privOfWaveState]
      exact BvWavePriv.ext_fields
        (funext fun r => updLds_sgprs _ _ r)
        (funext fun l => funext fun r => updLds_vgprs _ _ l r)
        (funext fun l => funext fun r => updLds_agprs _ _ l r)
        (updLds_scc _ _)
    · intro a ha
      rcases ha with ⟨l, d, hd, rfl⟩
      dsimp only [ldsOut]
      have hInj : ∀ l₁ l₂ : Fin 32, ∀ k₁ k₂, k₁ < 4 → k₂ < 4 →
          swizWriteByte (ldsOff + 512 * w.val) l₁ + 4 * k₁ =
            swizWriteByte (ldsOff + 512 * w.val) l₂ + 4 * k₂ →
          l₁ = l₂ ∧ k₁ = k₂ :=
        fun l₁ l₂ _ _ h1 h2 he => swizWriteByte_inj _ l₁ l₂ h1 h2 he
      rw [bvWriteLanesNatWidth_b128_eq_of_inj _ _ _ hInj l hd,
          bvWriteLanesNatWidth_b128_eq_of_inj _ _ _ hInj l hd, hSrc w l d hd]
  · refine hPost outLds (fun w l d hd => ?_) hOut
    rw [hIn w _ ⟨l, d, hd, rfl⟩]
    dsimp only [ldsOut]
    exact bvWriteLanesNatWidth_b128_eq_of_inj _ _ _
      (fun l₁ l₂ _ _ h1 h2 he => swizWriteByte_inj _ l₁ l₂ h1 h2 he) l hd

private theorem writeABStage_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 8 32} (waitVmK regA regB aBase bBase t ti tj : Nat)
    (hbEq : bBase = aBase + 4096) (haOff : aBase % 4 = 0)
    (A B : Nat → Nat → Nat)
    (hv3 : ∀ (w : Fin 8) (l : Fin 32),
      (st.waves w).vgprs l 3 = BitVec.ofNat 32 (swizWriteByte (512 * w.val) l))
    (hRegA : ∀ (w : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
      (st.waves w).vgprs l (regA + d) = packBf16Pair
        (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * t + 8 * (l.val / 16) + 2 * d)))
        (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * t + 8 * (l.val / 16) + 2 * d + 1))))
    (hRegB : ∀ (w : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
      (st.waves w).vgprs l (regB + d) = packBf16Pair
        (natToBf16Bits (B (16 * t + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
        (natToBf16Bits (B (16 * t + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16))))
    {Q : BvWorkgroupState 8 32 → Prop}
    (hCont : ∀ outLds : Nat → BitVec 32,
      LdsStageLoaded aBase bBase t ti tj A B outLds →
      Q { st with «lds» := outLds }) :
    RoofWgWP prog base exitId
      (.seq (.waitVm waitVmK)
        (.seq (.ldsWrite 3 (GRegSpan.v regA 4) aBase .b128 (.xorSwizzle 4 4) 0)
          (.seq (.ldsWrite 3 (GRegSpan.v regB 4) bBase .b128 (.xorSwizzle 4 4) 0)
            (.seq (.waitLgkm 0) .barrier)))) st Q := by
  have hbOff : bBase % 4 = 0 := by omega
  refine roofWgWP_seq (roofWgWP_waitVm ?_)
  refine roofWgWP_seq (ldsWrite_single_wg_wp regA aBase haOff _ hv3 hRegA fun outLdsA hAwritten _ => ?_)
  refine roofWgWP_seq (ldsWrite_single_wg_wp (st := { st with «lds» := outLdsA }) regB bBase hbOff _ hv3 hRegB fun outLdsB hBwritten hUnowned => ?_)
  refine roofWgWP_seq (roofWgWP_waitLgkm ?_)
  refine roofWgWP_barrier ?_
  apply hCont outLdsB
  refine ⟨fun tw l d hd => ?_, hBwritten⟩
  have hnotB : ∀ w : Fin 8, ¬ ownedLdsImage bBase w (swizWriteByte (aBase + 512 * tw.val) l + 4 * d) := by
    intro w hbw
    have ⟨g1, _⟩ := ownedLdsImage_range hbOff hbw
    have hlt := swizWriteByte_le496 (aBase + 512 * tw.val) l
    have := tw.isLt
    omega
  rw [hUnowned _ hnotB]
  exact hAwritten tw l d hd

-- Shared 2×4 WMMA compute (`24` instrs, split into 4 tiny chunks `11, 5, 5, 3` via `splitSeqAt`)
private def wmma2x4Stmt (aBase bBase : Nat) : GStmt :=
  .seq (.ldsRead (GRegSpan.v 24 4) 4 aBase .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 28 4) 5 (aBase + 256) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 32 4) 4 (aBase + 512) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 36 4) 5 (aBase + 768) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 40 4) 6 bBase .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 44 4) 7 (bBase + 256) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 48 4) 6 (bBase + 512) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 52 4) 7 (bBase + 768) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.waitLgkm 2)
  (.seq (.wmma (GRegSpan.v 56 8) (GRegSpan.v 24 8) (GRegSpan.v 40 8) (GRegSpan.v 56 8) 16 16 16)
  (.seq (.wmma (GRegSpan.v 64 8) (GRegSpan.v 32 8) (GRegSpan.v 40 8) (GRegSpan.v 64 8) 16 16 16)
  (.seq (.ldsRead (GRegSpan.v 40 4) 6 (bBase + 1024) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 44 4) 7 (bBase + 1280) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.waitLgkm 2)
  (.seq (.wmma (GRegSpan.v 72 8) (GRegSpan.v 24 8) (GRegSpan.v 48 8) (GRegSpan.v 72 8) 16 16 16)
  (.seq (.wmma (GRegSpan.v 80 8) (GRegSpan.v 32 8) (GRegSpan.v 48 8) (GRegSpan.v 80 8) 16 16 16)
  (.seq (.ldsRead (GRegSpan.v 48 4) 6 (bBase + 1536) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.ldsRead (GRegSpan.v 52 4) 7 (bBase + 1792) .b128 (.xorSwizzle 4 4) 0)
  (.seq (.waitLgkm 2)
  (.seq (.wmma (GRegSpan.v 88 8) (GRegSpan.v 24 8) (GRegSpan.v 40 8) (GRegSpan.v 88 8) 16 16 16)
  (.seq (.wmma (GRegSpan.v 96 8) (GRegSpan.v 32 8) (GRegSpan.v 40 8) (GRegSpan.v 96 8) 16 16 16)
  (.seq (.waitLgkm 0)
  (.seq (.wmma (GRegSpan.v 104 8) (GRegSpan.v 24 8) (GRegSpan.v 48 8) (GRegSpan.v 104 8) 16 16 16)
        (.wmma (GRegSpan.v 112 8) (GRegSpan.v 32 8) (GRegSpan.v 48 8) (GRegSpan.v 112 8) 16 16 16)))))))))))))))))))))))

omit [OpLean.Lang.HwFp] in
private lemma bv32_lds_rdA_lo (aBase ms : Nat) (w : Fin 8) (l : Fin 32) :
    (BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l)).toNat + (aBase + 512 * ms) =
      swizReadLoByte (aBase + 512 * (2 * (w.val / 2) + ms)) l := by
  have hw := w.isLt; have hl := l.isLt
  have hlt : swizReadLoByte (1024 * (w.val / 2)) l < 2 ^ 32 := by
    unfold swizReadLoByte TiledWmmaGemmRdna3.swizReadLoByte; omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  unfold swizReadLoByte TiledWmmaGemmRdna3.swizReadLoByte
  omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_lds_rdA_hi (aBase ms : Nat) (w : Fin 8) (l : Fin 32) :
    (BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1))).toNat +
      (aBase + 512 * ms + 256) =
      swizReadHiByte (aBase + 512 * (2 * (w.val / 2) + ms)) l := by
  have hw := w.isLt; have hl := l.isLt
  have hx : (l.val % 16) ^^^ 1 < 16 := xor_lt_16 (by omega) (by decide)
  have hlt : 1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1) < 2 ^ 32 := by omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  unfold swizReadHiByte TiledWmmaGemmRdna3.swizReadHiByte
  omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_lds_rdB_lo (bBase ns : Nat) (w : Fin 8) (l : Fin 32) :
    (BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l)).toNat + (bBase + 512 * ns) =
      swizReadLoByte (bBase + 512 * (4 * (w.val % 2) + ns)) l := by
  have hw := w.isLt; have hl := l.isLt
  have hlt : swizReadLoByte (2048 * (w.val % 2)) l < 2 ^ 32 := by
    unfold swizReadLoByte TiledWmmaGemmRdna3.swizReadLoByte; omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  unfold swizReadLoByte TiledWmmaGemmRdna3.swizReadLoByte
  omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_lds_rdB_hi (bBase ns : Nat) (w : Fin 8) (l : Fin 32) :
    (BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1))).toNat +
      (bBase + 512 * ns + 256) =
      swizReadHiByte (bBase + 512 * (4 * (w.val % 2) + ns)) l := by
  have hw := w.isLt; have hl := l.isLt
  have hx : (l.val % 16) ^^^ 1 < 16 := xor_lt_16 (by omega) (by decide)
  have hlt : 2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1) < 2 ^ 32 := by omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  unfold swizReadHiByte TiledWmmaGemmRdna3.swizReadHiByte
  omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_lds_rdB_hi_off (bBase ns : Nat) (w : Fin 8) (l : Fin 32) (ldsOff : Nat)
    (hoff : ldsOff = bBase + 512 * ns + 256) :
    (BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1))).toNat + ldsOff =
      swizReadHiByte (bBase + 512 * (4 * (w.val % 2) + ns)) l := by
  subst hoff; exact bv32_lds_rdB_hi bBase ns w l

omit [OpLean.Lang.HwFp] in
private lemma accBase_disj {ms₁ ms₂ : Fin 2} {ns₁ ns₂ : Fin 4} {e₁ e₂ : Fin 8}
    (h : accBase ms₁ ns₁ + e₁.val = accBase ms₂ ns₂ + e₂.val) :
    ms₁ = ms₂ ∧ ns₁ = ns₂ ∧ e₁ = e₂ := by
  unfold accBase at h
  have := ms₁.isLt; have := ms₂.isLt; have := ns₁.isLt; have := ns₂.isLt
  have := e₁.isLt; have := e₂.isLt
  exact ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext (by omega)⟩

private structure Wmma2x4Mid (aBase bBase t ti tj : Nat) (A B : Nat → Nat → Nat)
    (w : Fin 8) (nsDone bIdx : Nat) (st : BvWaveState 32) : Prop where
  v4 : ∀ l : Fin 32, st.vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l)
  v5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1))
  v6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l)
  v7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1))
  fragA0 : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (24 + d) =
      st.lds (swizReadLoByte (aBase + 512 * (2 * (w.val / 2) + 0)) ⟨r.val, by omega⟩ + 4 * d)
  fragA0hi : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (28 + d) =
      st.lds (swizReadHiByte (aBase + 512 * (2 * (w.val / 2) + 0)) ⟨r.val, by omega⟩ + 4 * d)
  fragA1 : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (32 + d) =
      st.lds (swizReadLoByte (aBase + 512 * (2 * (w.val / 2) + 1)) ⟨r.val, by omega⟩ + 4 * d)
  fragA1hi : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (36 + d) =
      st.lds (swizReadHiByte (aBase + 512 * (2 * (w.val / 2) + 1)) ⟨r.val, by omega⟩ + 4 * d)
  fragB1 : ∀ (c : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨c.val, by omega⟩ (48 + d) =
      st.lds (swizReadLoByte (bBase + 512 * (4 * (w.val % 2) + bIdx)) ⟨c.val, by omega⟩ + 4 * d)
  fragB1hi : ∀ (c : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨c.val, by omega⟩ (52 + d) =
      st.lds (swizReadHiByte (bBase + 512 * (4 * (w.val % 2) + bIdx)) ⟨c.val, by omega⟩ + 4 * d)
  acc : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
    st.vgprs l (accBase ms ns + ele.val) =
      natToF32Bits ((List.range (16 * (if ns.val < nsDone then t + 1 else t))).foldl
        (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
          B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)

private structure Wmma2x4Stage (aBase bBase t ti tj : Nat) (A B : Nat → Nat → Nat)
    (w : Fin 8) (nsDone : Nat) (st : BvWaveState 32) : Prop where
  v4 : ∀ l : Fin 32, st.vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l)
  v5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1))
  v6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l)
  v7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1))
  fragA0 : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (24 + d) =
      st.lds (swizReadLoByte (aBase + 512 * (2 * (w.val / 2) + 0)) ⟨r.val, by omega⟩ + 4 * d)
  fragA0hi : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (28 + d) =
      st.lds (swizReadHiByte (aBase + 512 * (2 * (w.val / 2) + 0)) ⟨r.val, by omega⟩ + 4 * d)
  fragA1 : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (32 + d) =
      st.lds (swizReadLoByte (aBase + 512 * (2 * (w.val / 2) + 1)) ⟨r.val, by omega⟩ + 4 * d)
  fragA1hi : ∀ (r : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨r.val, by omega⟩ (36 + d) =
      st.lds (swizReadHiByte (aBase + 512 * (2 * (w.val / 2) + 1)) ⟨r.val, by omega⟩ + 4 * d)
  fragBEven : ∀ (c : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨c.val, by omega⟩ (40 + d) =
      st.lds (swizReadLoByte (bBase + 512 * (4 * (w.val % 2) + 2)) ⟨c.val, by omega⟩ + 4 * d)
  fragBEvenHi : ∀ (c : Fin 16) (d : Nat), d < 4 →
    st.vgprs ⟨c.val, by omega⟩ (44 + d) =
      st.lds (swizReadHiByte (bBase + 512 * (4 * (w.val % 2) + 2)) ⟨c.val, by omega⟩ + 4 * d)
  acc : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
    st.vgprs l (accBase ms ns + ele.val) =
      natToF32Bits ((List.range (16 * (if ns.val < nsDone then t + 1 else t))).foldl
        (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
          B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)

private lemma wmma2x4_c1_wp {prog : Cdna3Program} {base exitId : Nat}
    (A B : Nat → Nat → Nat) (ti tj t aBase bBase : Nat) (w : Fin 8)
    (hA_val : ∀ (r : Fin 128) (k : Fin 16), A (ti * 128 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 128), B (16 * t + k.val) (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (row col : Fin 128),
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (st : BvWaveState 32)
    (hStage : LdsStageLoaded aBase bBase t ti tj A B st.lds)
    (hv4 : ∀ l : Fin 32, st.vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l))
    (hv5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1)))
    (hv6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l))
    (hv7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1)))
    (hAccPre : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      st.vgprs l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (16 * t)).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st1,
      st1.hbm = st.hbm → st1.lds = st.lds → st1.sgprs = st.sgprs → st1.scc = st.scc →
      (∀ l : Fin 32, ∀ r < 24, st1.vgprs l r = st.vgprs l r) →
      Wmma2x4Mid aBase bBase t ti tj A B w 1 1 st1 →
      RoofBvWP prog base' exitId tail st1 Q)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId (takeSeqWith 11 (wmma2x4Stmt aBase bBase) tail) st Q := by
  have hw := w.isLt
  let twA0 : Fin 8 := ⟨2 * (w.val / 2) + 0, by omega⟩
  let twA1 : Fin 8 := ⟨2 * (w.val / 2) + 1, by omega⟩
  let twB0 : Fin 8 := ⟨4 * (w.val % 2) + 0, by omega⟩
  roof_bv_exec [hv4, hv5, hv6, hv7]
  refine hCont _ _ (by funext a; roof_bv_simp) (by funext a; roof_bv_simp)
    (by funext r; simp (disch := decide) only [updWmma_sgprs, updVgprRange_sgprs]) (by roof_bv_simp) ?_ ?_
  · intro l r hr
    simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
    simp (disch := omega) only [updVgprRange_vgprs_out]
  · refine ⟨fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hv4 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hv5 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hv6 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hv7 l,
      ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro r d hd
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
      rw [show 24 + d - 24 = d by omega]
      exact congrArg st.lds (by simpa [Nat.add_zero] using bv32_lds_rdA_lo aBase 0 w ⟨r.val, by omega⟩)
    · intro r d hd
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
      rw [show 28 + d - 28 = d by omega]
      exact congrArg st.lds (by simpa [Nat.add_zero] using bv32_lds_rdA_hi aBase 0 w ⟨r.val, by omega⟩)
    · intro r d hd
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
      rw [show 32 + d - 32 = d by omega]
      exact congrArg st.lds (by simpa using bv32_lds_rdA_lo aBase 1 w ⟨r.val, by omega⟩)
    · intro r d hd
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
      rw [show 36 + d - 36 = d by omega]
      exact congrArg (fun x => st.lds (x + 4 * d))
        (by rw [show aBase + 768 = aBase + 512 * 1 + 256 by omega]; exact bv32_lds_rdA_hi aBase 1 w ⟨r.val, by omega⟩)
    · intro c d hd
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
      simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
      rw [show 48 + d - 48 = d by omega]
      exact congrArg st.lds (by simpa using bv32_lds_rdB_lo bBase 1 w ⟨c.val, by omega⟩)
    · intro c d hd
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_in]
      simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
      rw [show 52 + d - 52 = d by omega]
      exact congrArg (fun x => st.lds (x + 4 * d))
        (by rw [show bBase + 768 = bBase + 512 * 1 + 256 by omega]; exact bv32_lds_rdB_hi bBase 1 w ⟨c.val, by omega⟩)
    · intro ms ns l ele
      have hms := ms.isLt; have hns := ns.isLt; have hele := ele.isLt
      by_cases hns0 : ns.val = 0
      · have hnsEq : ns = ⟨0, by decide⟩ := Fin.ext hns0
        subst hnsEq
        have hlt1 : (0 : Nat) < 1 := by decide
        by_cases hms0 : ms.val = 0
        · have hmsEq : ms = ⟨0, by decide⟩ := Fin.ext hms0
          subst hmsEq
          dsimp only
          simp only [accBase, hlt1, ↓reduceIte]
          rw [updWmma_vgprs_out _ (by decide) (by dsimp only [GRegSpan.v]; omega)]
          rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
          dsimp only [GRegSpan.v]; rw [show 56 + ele.val - 56 = ele.val by omega, bvReadSpanDword_vgpr]
          refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA0 twB0 24 40 56
            (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA0.val * 16 + r.val, by omega⟩ k)
            (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB0.val * 16 + c.val, by omega⟩)
            (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA0.val * 16 + r.val, by omega⟩ ⟨twB0.val * 16 + c.val, by omega⟩)
            st.lds hStage _ ?_ ?_ ?_ ?_ l ele ?_) ?_
          · intro r d hd; simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]; rw [show 24 + d - 24 = d by omega]; exact congrArg st.lds (by dsimp only [twA0]; simpa [Nat.add_zero] using bv32_lds_rdA_lo aBase 0 w ⟨r.val, by omega⟩)
          · intro r d hd; simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]; rw [show 28 + d - 28 = d by omega]; exact congrArg st.lds (by dsimp only [twA0]; simpa [Nat.add_zero] using bv32_lds_rdA_hi aBase 0 w ⟨r.val, by omega⟩)
          · intro c d hd; simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]; rw [show 40 + d - 40 = d by omega]; exact congrArg st.lds (by dsimp only [twB0]; simpa [Nat.add_zero] using bv32_lds_rdB_lo bBase 0 w ⟨c.val, by omega⟩)
          · intro c d hd; simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]; rw [show 44 + d - 44 = d by omega]; exact congrArg st.lds (by dsimp only [twB0]; simpa [Nat.add_zero] using bv32_lds_rdB_hi bBase 0 w ⟨c.val, by omega⟩)
          · simp (disch := omega) only [updVgprRange_vgprs_out]
            have hp : st.vgprs l (56 + ele.val) =
                natToF32Bits ((List.range (16 * t)).foldl
                  (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val) k *
                    B k (tj * 128 + (w.val % 2) * 64 + 0 * 16 + wmmaColOf l)) 0) := by
              simpa [accBase] using hAccPre ⟨0, by decide⟩ ⟨0, by decide⟩ l ele
            rw [hp]
            have hR : ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val =
                ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
            have hC : tj * 128 + (w.val % 2) * 64 + 0 * 16 + wmmaColOf l =
                tj * 128 + twB0.val * 16 + wmmaColOf l := by dsimp only [twB0]; omega
            simp only [Nat.add_assoc] at hR hC ⊢
            simp only [hR, hC]
          · have hR : ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val =
                ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
            have hC : tj * 128 + twB0.val * 16 + wmmaColOf l =
                tj * 128 + (w.val % 2) * 64 + 0 * 16 + wmmaColOf l := by dsimp only [twB0]; omega
            simp only [Nat.add_assoc] at hR hC ⊢
            simp only [hR, hC]
        · have hms1 : ms.val = 1 := by omega
          have hmsEq : ms = ⟨1, by decide⟩ := Fin.ext hms1
          subst hmsEq
          dsimp only
          simp only [accBase, hlt1, ↓reduceIte]
          rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
          dsimp only [GRegSpan.v]; rw [show 64 + ele.val - 64 = ele.val by omega, bvReadSpanDword_vgpr]
          refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA1 twB0 32 40 64
            (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA1.val * 16 + r.val, by omega⟩ k)
            (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB0.val * 16 + c.val, by omega⟩)
            (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA1.val * 16 + r.val, by omega⟩ ⟨twB0.val * 16 + c.val, by omega⟩)
            st.lds hStage _ ?_ ?_ ?_ ?_ l ele ?_) ?_
          · intro r d hd
            simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
            simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
            rw [show 32 + d - 32 = d by omega]; exact congrArg st.lds (by dsimp only [twA1]; simpa using bv32_lds_rdA_lo aBase 1 w ⟨r.val, by omega⟩)
          · intro r d hd
            simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
            simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
            rw [show 36 + d - 36 = d by omega]
            exact congrArg (fun x => st.lds (x + 4 * d))
              (by dsimp only [twA1]; rw [show aBase + 768 = aBase + 512 * 1 + 256 by omega]; exact bv32_lds_rdA_hi aBase 1 w ⟨r.val, by omega⟩)
          · intro c d hd
            simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
            simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
            rw [show 40 + d - 40 = d by omega]; exact congrArg st.lds (by dsimp only [twB0]; simpa [Nat.add_zero] using bv32_lds_rdB_lo bBase 0 w ⟨c.val, by omega⟩)
          · intro c d hd
            simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
            simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
            rw [show 44 + d - 44 = d by omega]; exact congrArg st.lds (by dsimp only [twB0]; simpa [Nat.add_zero] using bv32_lds_rdB_hi bBase 0 w ⟨c.val, by omega⟩)
          · simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
            simp (disch := omega) only [updVgprRange_vgprs_out]
            have hp : st.vgprs l (64 + ele.val) =
                natToF32Bits ((List.range (16 * t)).foldl
                  (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val) k *
                    B k (tj * 128 + (w.val % 2) * 64 + 0 * 16 + wmmaColOf l)) 0) := by
              simpa [accBase] using hAccPre ⟨1, by decide⟩ ⟨0, by decide⟩ l ele
            rw [hp]
            have hR : ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val =
                ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
            have hC : tj * 128 + (w.val % 2) * 64 + 0 * 16 + wmmaColOf l =
                tj * 128 + twB0.val * 16 + wmmaColOf l := by dsimp only [twB0]; omega
            simp only [Nat.add_assoc] at hR hC ⊢
            simp only [hR, hC]
          · have hR : ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val =
                ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
            have hC : tj * 128 + twB0.val * 16 + wmmaColOf l =
                tj * 128 + (w.val % 2) * 64 + 0 * 16 + wmmaColOf l := by dsimp only [twB0]; omega
            simp only [Nat.add_assoc] at hR hC ⊢
            simp only [hR, hC]
      · have hgt : 72 ≤ accBase ms ns + ele.val := by unfold accBase; omega
        have hfalse : ¬ (ns.val < 1) := by omega
        simp only [hfalse, ↓reduceIte]
        simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
        simp (disch := omega) only [updVgprRange_vgprs_out]
        exact hAccPre ms ns l ele

private lemma wmma2x4_c2_wp {prog : Cdna3Program} {base exitId : Nat}
    (A B : Nat → Nat → Nat) (ti tj t aBase bBase : Nat) (w : Fin 8)
    (hA_val : ∀ (r : Fin 128) (k : Fin 16), A (ti * 128 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 128), B (16 * t + k.val) (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (row col : Fin 128),
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (st1 : BvWaveState 32)
    (hStage : LdsStageLoaded aBase bBase t ti tj A B st1.lds)
    (hm : Wmma2x4Mid aBase bBase t ti tj A B w 1 1 st1)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st2,
      st2.hbm = st1.hbm → st2.lds = st1.lds → st2.sgprs = st1.sgprs → st2.scc = st1.scc →
      (∀ l : Fin 32, ∀ r < 24, st2.vgprs l r = st1.vgprs l r) →
      Wmma2x4Stage aBase bBase t ti tj A B w 2 st2 →
      RoofBvWP prog base' exitId tail st2 Q)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId (takeSeqWith 5 (dropSeq 11 (wmma2x4Stmt aBase bBase)) tail) st1 Q := by
  have hw := w.isLt
  let twA0 : Fin 8 := ⟨2 * (w.val / 2) + 0, by omega⟩
  let twA1 : Fin 8 := ⟨2 * (w.val / 2) + 1, by omega⟩
  let twB1 : Fin 8 := ⟨4 * (w.val % 2) + 1, by omega⟩
  roof_bv_exec [hm.v6, hm.v7]
  refine hCont _ _ (by funext a; roof_bv_simp) (by funext a; roof_bv_simp)
    (by funext r; simp (disch := decide) only [updWmma_sgprs, updVgprRange_sgprs]) (by roof_bv_simp) ?_ ?_
  · intro l r hr
    simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
    simp (disch := omega) only [updVgprRange_vgprs_out]
  · refine ⟨fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v4 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v5 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v6 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v7 l,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA0 r d hd,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA0hi r d hd,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA1 r d hd,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA1hi r d hd,
      fun c d hd => by
        simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
        simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
        simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
        rw [show 40 + d - 40 = d by omega]
        exact congrArg (fun x => st1.lds (x + 4 * d))
          (by rw [show bBase + 1024 = bBase + 512 * 2 by omega]; exact bv32_lds_rdB_lo bBase 2 w ⟨c.val, by omega⟩),
      fun c d hd => by
        simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
        simp (disch := omega) only [updVgprRange_vgprs_in]
        simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
        rw [show 44 + d - 44 = d by omega]
        exact congrArg (fun x => st1.lds (x + 4 * d))
          (by rw [show bBase + 1280 = bBase + 512 * 2 + 256 by omega]; exact bv32_lds_rdB_hi bBase 2 w ⟨c.val, by omega⟩),
      ?_⟩
    intro ms ns l ele
    have hms := ms.isLt; have hns := ns.isLt; have hele := ele.isLt
    by_cases hns1 : ns.val = 1
    · have hnsEq : ns = ⟨1, by decide⟩ := Fin.ext hns1
      subst hnsEq
      have hlt2 : (1 : Nat) < 2 := by decide
      by_cases hms0 : ms.val = 0
      · have hmsEq : ms = ⟨0, by decide⟩ := Fin.ext hms0
        subst hmsEq
        dsimp only
        simp only [accBase, hlt2, ↓reduceIte]
        rw [updWmma_vgprs_out _ (by decide) (by dsimp only [GRegSpan.v]; omega)]
        rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
        dsimp only [GRegSpan.v]; rw [show 72 + ele.val - 72 = ele.val by omega, bvReadSpanDword_vgpr]
        refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA0 twB1 24 48 72
          (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA0.val * 16 + r.val, by omega⟩ k)
          (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB1.val * 16 + c.val, by omega⟩)
          (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA0.val * 16 + r.val, by omega⟩ ⟨twB1.val * 16 + c.val, by omega⟩)
          st1.lds hStage _ ?_ ?_ ?_ ?_ l ele ?_) ?_
        · intro r d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA0 r d hd
        · intro r d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA0hi r d hd
        · intro c d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragB1 c d hd
        · intro c d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragB1hi c d hd
        · simp (disch := omega) only [updVgprRange_vgprs_out]
          have hp : st1.vgprs l (72 + ele.val) =
              natToF32Bits ((List.range (16 * t)).foldl
                (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val) k *
                  B k (tj * 128 + (w.val % 2) * 64 + 1 * 16 + wmmaColOf l)) 0) := by
            simpa [accBase] using hm.acc ⟨0, by decide⟩ ⟨1, by decide⟩ l ele
          rw [hp]
          have hR : ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val =
              ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
          have hC : tj * 128 + (w.val % 2) * 64 + 1 * 16 + wmmaColOf l =
              tj * 128 + twB1.val * 16 + wmmaColOf l := by dsimp only [twB1]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
        · have hR : ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val =
              ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
          have hC : tj * 128 + twB1.val * 16 + wmmaColOf l =
              tj * 128 + (w.val % 2) * 64 + 1 * 16 + wmmaColOf l := by dsimp only [twB1]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
      · have hms1 : ms.val = 1 := by omega
        have hmsEq : ms = ⟨1, by decide⟩ := Fin.ext hms1
        subst hmsEq
        dsimp only
        simp only [accBase, hlt2, ↓reduceIte]
        rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
        dsimp only [GRegSpan.v]; rw [show 80 + ele.val - 80 = ele.val by omega, bvReadSpanDword_vgpr]
        refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA1 twB1 32 48 80
          (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA1.val * 16 + r.val, by omega⟩ k)
          (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB1.val * 16 + c.val, by omega⟩)
          (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA1.val * 16 + r.val, by omega⟩ ⟨twB1.val * 16 + c.val, by omega⟩)
          st1.lds hStage _ ?_ ?_ ?_ ?_ l ele ?_) ?_
        · intro r d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA1 r d hd
        · intro r d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA1hi r d hd
        · intro c d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragB1 c d hd
        · intro c d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragB1hi c d hd
        · simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
          simp (disch := omega) only [updVgprRange_vgprs_out]
          have hp : st1.vgprs l (80 + ele.val) =
              natToF32Bits ((List.range (16 * t)).foldl
                (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val) k *
                  B k (tj * 128 + (w.val % 2) * 64 + 1 * 16 + wmmaColOf l)) 0) := by
            simpa [accBase] using hm.acc ⟨1, by decide⟩ ⟨1, by decide⟩ l ele
          rw [hp]
          have hR : ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val =
              ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
          have hC : tj * 128 + (w.val % 2) * 64 + 1 * 16 + wmmaColOf l =
              tj * 128 + twB1.val * 16 + wmmaColOf l := by dsimp only [twB1]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
        · have hR : ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val =
              ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
          have hC : tj * 128 + twB1.val * 16 + wmmaColOf l =
              tj * 128 + (w.val % 2) * 64 + 1 * 16 + wmmaColOf l := by dsimp only [twB1]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
    · have hneRange : accBase ms ns + ele.val < 72 ∨ 88 ≤ accBase ms ns + ele.val := by
        unfold accBase; omega
      have h56 : 56 ≤ accBase ms ns + ele.val := by unfold accBase; omega
      have heqIte : (ns.val < 2) = (ns.val < 1) := by
        have : ns.val = 0 ∨ 2 ≤ ns.val := by omega
        rcases this with h0 | h2
        · simp [h0]
        · simp [show ¬ ns.val < 2 by omega, show ¬ ns.val < 1 by omega]
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_out]
      simpa [heqIte] using hm.acc ms ns l ele

private lemma wmma2x4_c3_wp {prog : Cdna3Program} {base exitId : Nat}
    (A B : Nat → Nat → Nat) (ti tj t aBase bBase : Nat) (w : Fin 8)
    (hA_val : ∀ (r : Fin 128) (k : Fin 16), A (ti * 128 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 128), B (16 * t + k.val) (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (row col : Fin 128),
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (st2 : BvWaveState 32)
    (hStage : LdsStageLoaded aBase bBase t ti tj A B st2.lds)
    (hm : Wmma2x4Stage aBase bBase t ti tj A B w 2 st2)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' st3,
      st3.hbm = st2.hbm → st3.lds = st2.lds → st3.sgprs = st2.sgprs → st3.scc = st2.scc →
      (∀ l : Fin 32, ∀ r < 24, st3.vgprs l r = st2.vgprs l r) →
      Wmma2x4Mid aBase bBase t ti tj A B w 3 3 st3 →
      RoofBvWP prog base' exitId tail st3 Q)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId (takeSeqWith 5 (dropSeq 16 (wmma2x4Stmt aBase bBase)) tail) st2 Q := by
  have hw := w.isLt
  let twA0 : Fin 8 := ⟨2 * (w.val / 2) + 0, by omega⟩
  let twA1 : Fin 8 := ⟨2 * (w.val / 2) + 1, by omega⟩
  let twB2 : Fin 8 := ⟨4 * (w.val % 2) + 2, by omega⟩
  roof_bv_exec [hm.v6, hm.v7]
  refine hCont _ _ (by funext a; roof_bv_simp) (by funext a; roof_bv_simp)
    (by funext r; simp (disch := decide) only [updWmma_sgprs, updVgprRange_sgprs]) (by roof_bv_simp) ?_ ?_
  · intro l r hr
    simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
    simp (disch := omega) only [updVgprRange_vgprs_out]
  · refine ⟨fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v4 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v5 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v6 l,
      fun l => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.v7 l,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA0 r d hd,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA0hi r d hd,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA1 r d hd,
      fun r d hd => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; simp (disch := decide) only [updWmma_lds, updVgprRange_lds]; exact hm.fragA1hi r d hd,
      fun c d hd => by
        simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
        simp (disch := omega) only [updVgprRange_vgprs_out, updVgprRange_vgprs_in]
        simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
        rw [show 48 + d - 48 = d by omega]
        exact congrArg (fun x => st2.lds (x + 4 * d))
          (by rw [show bBase + 1536 = bBase + 512 * 3 by omega]; exact bv32_lds_rdB_lo bBase 3 w ⟨c.val, by omega⟩),
      fun c d hd => by
        simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
        simp (disch := omega) only [updVgprRange_vgprs_in]
        simp (disch := decide) only [updWmma_lds, updVgprRange_lds]
        rw [show 52 + d - 52 = d by omega]
        exact congrArg (fun x => st2.lds (x + 4 * d))
          (by rw [show bBase + 1792 = bBase + 512 * 3 + 256 by omega]; exact bv32_lds_rdB_hi bBase 3 w ⟨c.val, by omega⟩),
      ?_⟩
    intro ms ns l ele
    have hms := ms.isLt; have hns := ns.isLt; have hele := ele.isLt
    by_cases hns2 : ns.val = 2
    · have hnsEq : ns = ⟨2, by decide⟩ := Fin.ext hns2
      subst hnsEq
      have hlt3 : (2 : Nat) < 3 := by decide
      by_cases hms0 : ms.val = 0
      · have hmsEq : ms = ⟨0, by decide⟩ := Fin.ext hms0
        subst hmsEq
        dsimp only
        simp only [accBase, hlt3, ↓reduceIte]
        rw [updWmma_vgprs_out _ (by decide) (by dsimp only [GRegSpan.v]; omega)]
        rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
        dsimp only [GRegSpan.v]; rw [show 88 + ele.val - 88 = ele.val by omega, bvReadSpanDword_vgpr]
        refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA0 twB2 24 40 88
          (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA0.val * 16 + r.val, by omega⟩ k)
          (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB2.val * 16 + c.val, by omega⟩)
          (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA0.val * 16 + r.val, by omega⟩ ⟨twB2.val * 16 + c.val, by omega⟩)
          st2.lds hStage _ ?_ ?_ ?_ ?_ l ele ?_) ?_
        · intro r d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA0 r d hd
        · intro r d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA0hi r d hd
        · intro c d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragBEven c d hd
        · intro c d hd; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragBEvenHi c d hd
        · simp (disch := omega) only [updVgprRange_vgprs_out]
          have hp : st2.vgprs l (88 + ele.val) =
              natToF32Bits ((List.range (16 * t)).foldl
                (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val) k *
                  B k (tj * 128 + (w.val % 2) * 64 + 2 * 16 + wmmaColOf l)) 0) := by
            simpa [accBase] using hm.acc ⟨0, by decide⟩ ⟨2, by decide⟩ l ele
          rw [hp]
          have hR : ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val =
              ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
          have hC : tj * 128 + (w.val % 2) * 64 + 2 * 16 + wmmaColOf l =
              tj * 128 + twB2.val * 16 + wmmaColOf l := by dsimp only [twB2]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
        · have hR : ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val =
              ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
          have hC : tj * 128 + twB2.val * 16 + wmmaColOf l =
              tj * 128 + (w.val % 2) * 64 + 2 * 16 + wmmaColOf l := by dsimp only [twB2]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
      · have hms1 : ms.val = 1 := by omega
        have hmsEq : ms = ⟨1, by decide⟩ := Fin.ext hms1
        subst hmsEq
        dsimp only
        simp only [accBase, hlt3, ↓reduceIte]
        rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
        dsimp only [GRegSpan.v]; rw [show 96 + ele.val - 96 = ele.val by omega, bvReadSpanDword_vgpr]
        refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA1 twB2 32 40 96
          (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA1.val * 16 + r.val, by omega⟩ k)
          (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB2.val * 16 + c.val, by omega⟩)
          (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA1.val * 16 + r.val, by omega⟩ ⟨twB2.val * 16 + c.val, by omega⟩)
          st2.lds hStage _ ?_ ?_ ?_ ?_ l ele ?_) ?_
        · intro r d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA1 r d hd
        · intro r d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragA1hi r d hd
        · intro c d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragBEven c d hd
        · intro c d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; simp (disch := omega) only [updVgprRange_vgprs_out]; exact hm.fragBEvenHi c d hd
        · simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
          simp (disch := omega) only [updVgprRange_vgprs_out]
          have hp : st2.vgprs l (96 + ele.val) =
              natToF32Bits ((List.range (16 * t)).foldl
                (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val) k *
                  B k (tj * 128 + (w.val % 2) * 64 + 2 * 16 + wmmaColOf l)) 0) := by
            simpa [accBase] using hm.acc ⟨1, by decide⟩ ⟨2, by decide⟩ l ele
          rw [hp]
          have hR : ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val =
              ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
          have hC : tj * 128 + (w.val % 2) * 64 + 2 * 16 + wmmaColOf l =
              tj * 128 + twB2.val * 16 + wmmaColOf l := by dsimp only [twB2]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
        · have hR : ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val =
              ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
          have hC : tj * 128 + twB2.val * 16 + wmmaColOf l =
              tj * 128 + (w.val % 2) * 64 + 2 * 16 + wmmaColOf l := by dsimp only [twB2]; omega
          simp only [Nat.add_assoc] at hR hC ⊢
          simp only [hR, hC]
    · have hneRange : accBase ms ns + ele.val < 88 ∨ 104 ≤ accBase ms ns + ele.val := by
        unfold accBase; omega
      have h56 : 56 ≤ accBase ms ns + ele.val := by unfold accBase; omega
      have heqIte : (ns.val < 3) = (ns.val < 2) := by
        have : ns.val < 2 ∨ ns.val = 3 := by omega
        rcases this with h01 | h3
        · simp [h01, show ns.val < 3 by omega]
        · simp [h3]
      simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
      simp (disch := omega) only [updVgprRange_vgprs_out]
      simpa [heqIte] using hm.acc ms ns l ele

private lemma wmma2x4_c4_wp {prog : Cdna3Program} {base exitId : Nat}
    (A B : Nat → Nat → Nat) (ti tj t aBase bBase : Nat) (w : Fin 8)
    (hA_val : ∀ (r : Fin 128) (k : Fin 16), A (ti * 128 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 128), B (16 * t + k.val) (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (row col : Fin 128),
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (st3 : BvWaveState 32)
    (hStage : LdsStageLoaded aBase bBase t ti tj A B st3.lds)
    (hm : Wmma2x4Mid aBase bBase t ti tj A B w 3 3 st3)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId (dropSeq 21 (wmma2x4Stmt aBase bBase)) st3 (fun stF =>
      stF.hbm = st3.hbm ∧ stF.lds = st3.lds ∧ stF.sgprs = st3.sgprs ∧ stF.scc = st3.scc ∧
      (∀ l : Fin 32, ∀ r < 24, stF.vgprs l r = st3.vgprs l r) ∧
      (∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
        stF.vgprs l (accBase ms ns + ele.val) =
          natToF32Bits ((List.range (16 * (t + 1))).foldl
            (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
              B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))) := by
  have hw := w.isLt
  let twA0 : Fin 8 := ⟨2 * (w.val / 2) + 0, by omega⟩
  let twA1 : Fin 8 := ⟨2 * (w.val / 2) + 1, by omega⟩
  let twB3 : Fin 8 := ⟨4 * (w.val % 2) + 3, by omega⟩
  roof_bv_exec
  refine ⟨trivial, trivial, by funext r; simp (disch := decide) only [updWmma_sgprs],
    trivial, fun l r hr => by simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out], ?_⟩
  intro ms ns l ele
  have hms := ms.isLt; have hns := ns.isLt; have hele := ele.isLt
  by_cases hns3 : ns.val = 3
  · have hnsEq : ns = ⟨3, by decide⟩ := Fin.ext hns3
    subst hnsEq
    by_cases hms0 : ms.val = 0
    · have hmsEq : ms = ⟨0, by decide⟩ := Fin.ext hms0
      subst hmsEq
      dsimp only
      simp only [accBase]
      rw [updWmma_vgprs_out _ (by decide) (by dsimp only [GRegSpan.v]; omega)]
      rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
      dsimp only [GRegSpan.v]; rw [show 104 + ele.val - 104 = ele.val by omega, bvReadSpanDword_vgpr]
      refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA0 twB3 24 48 104
        (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA0.val * 16 + r.val, by omega⟩ k)
        (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB3.val * 16 + c.val, by omega⟩)
        (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA0.val * 16 + r.val, by omega⟩ ⟨twB3.val * 16 + c.val, by omega⟩)
        st3.lds hStage _ hm.fragA0 hm.fragA0hi hm.fragB1 hm.fragB1hi l ele ?_) ?_
      · have hp : st3.vgprs l (104 + ele.val) =
            natToF32Bits ((List.range (16 * t)).foldl
              (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val) k *
                B k (tj * 128 + (w.val % 2) * 64 + 3 * 16 + wmmaColOf l)) 0) := by
          simpa [accBase] using hm.acc ⟨0, by decide⟩ ⟨3, by decide⟩ l ele
        rw [hp]
        have hR : ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val =
            ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
        have hC : tj * 128 + (w.val % 2) * 64 + 3 * 16 + wmmaColOf l =
            tj * 128 + twB3.val * 16 + wmmaColOf l := by dsimp only [twB3]; omega
        simp only [Nat.add_assoc] at hR hC ⊢
        simp only [hR, hC]
      · have hR : ti * 128 + twA0.val * 16 + wmmaRowOf l ele.val =
            ti * 128 + (w.val / 2) * 32 + 0 * 16 + wmmaRowOf l ele.val := by dsimp only [twA0]; omega
        have hC : tj * 128 + twB3.val * 16 + wmmaColOf l =
            tj * 128 + (w.val % 2) * 64 + 3 * 16 + wmmaColOf l := by dsimp only [twB3]; omega
        simp only [Nat.add_assoc] at hR hC ⊢
        simp only [hR, hC]
    · have hms1 : ms.val = 1 := by omega
      have hmsEq : ms = ⟨1, by decide⟩ := Fin.ext hms1
      subst hmsEq
      dsimp only
      simp only [accBase]
      rw [updWmma_vgprs_in _ (by decide) (by dsimp only [GRegSpan.v]; omega) (by dsimp only [GRegSpan.v]; omega) l]
      dsimp only [GRegSpan.v]; rw [show 112 + ele.val - 112 = ele.val by omega, bvReadSpanDword_vgpr]
      refine Eq.trans (wmma_lds_subtile_step A B ti tj t twA1 twB3 32 48 112
        (fun r k => by simpa [Nat.add_assoc] using hA_val ⟨twA1.val * 16 + r.val, by omega⟩ k)
        (fun k c => by simpa [Nat.add_assoc] using hB_val k ⟨twB3.val * 16 + c.val, by omega⟩)
        (fun r c => by simpa [Nat.add_assoc] using hAccPref ⟨twA1.val * 16 + r.val, by omega⟩ ⟨twB3.val * 16 + c.val, by omega⟩)
        st3.lds hStage _ ?_ ?_ ?_ ?_ l ele ?_) ?_
      · intro r d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; exact hm.fragA1 r d hd
      · intro r d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; exact hm.fragA1hi r d hd
      · intro c d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; exact hm.fragB1 c d hd
      · intro c d hd; simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]; exact hm.fragB1hi c d hd
      · simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
        have hp : st3.vgprs l (112 + ele.val) =
            natToF32Bits ((List.range (16 * t)).foldl
              (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val) k *
                B k (tj * 128 + (w.val % 2) * 64 + 3 * 16 + wmmaColOf l)) 0) := by
          simpa [accBase] using hm.acc ⟨1, by decide⟩ ⟨3, by decide⟩ l ele
        rw [hp]
        have hR : ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val =
            ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
        have hC : tj * 128 + (w.val % 2) * 64 + 3 * 16 + wmmaColOf l =
            tj * 128 + twB3.val * 16 + wmmaColOf l := by dsimp only [twB3]; omega
        simp only [Nat.add_assoc] at hR hC ⊢
        simp only [hR, hC]
      · have hR : ti * 128 + twA1.val * 16 + wmmaRowOf l ele.val =
            ti * 128 + (w.val / 2) * 32 + 1 * 16 + wmmaRowOf l ele.val := by dsimp only [twA1]; omega
        have hC : tj * 128 + twB3.val * 16 + wmmaColOf l =
            tj * 128 + (w.val % 2) * 64 + 3 * 16 + wmmaColOf l := by dsimp only [twB3]; omega
        simp only [Nat.add_assoc] at hR hC ⊢
        simp only [hR, hC]
  · have hneRange : accBase ms ns + ele.val < 104 := by unfold accBase; omega
    have hlt3 : ns.val < 3 := by omega
    simp (disch := first | decide | (dsimp only [GRegSpan.v]; omega)) only [updWmma_vgprs_out]
    simpa [hlt3] using hm.acc ms ns l ele

private lemma wmma2x4_single_wp {prog : Cdna3Program} {base exitId : Nat}
    (A B : Nat → Nat → Nat) (ti tj t aBase bBase : Nat) (w : Fin 8)
    (hA_val : ∀ (r : Fin 128) (k : Fin 16), A (ti * 128 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 128), B (16 * t + k.val) (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (row col : Fin 128),
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (st : BvWaveState 32)
    (hStage : LdsStageLoaded aBase bBase t ti tj A B st.lds)
    (hv4 : ∀ l : Fin 32, st.vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l))
    (hv5 : ∀ l : Fin 32, st.vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1)))
    (hv6 : ∀ l : Fin 32, st.vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l))
    (hv7 : ∀ l : Fin 32, st.vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1)))
    (hAccPre : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      st.vgprs l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (16 * t)).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofBvWP prog base exitId (wmma2x4Stmt aBase bBase) st (fun stF =>
      stF.hbm = st.hbm ∧ stF.lds = st.lds ∧ stF.sgprs = st.sgprs ∧ stF.scc = st.scc ∧
      (∀ l : Fin 32, ∀ r < 24, stF.vgprs l r = st.vgprs l r) ∧
      (∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
        stF.vgprs l (accBase ms ns + ele.val) =
          natToF32Bits ((List.range (16 * (t + 1))).foldl
            (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
              B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))) := by
  change RoofBvWP prog base exitId
    (takeSeqWith 11 (wmma2x4Stmt aBase bBase)
      (takeSeqWith 5 (dropSeq 11 (wmma2x4Stmt aBase bBase))
        (takeSeqWith 5 (dropSeq 16 (wmma2x4Stmt aBase bBase))
          (dropSeq 21 (wmma2x4Stmt aBase bBase))))) st _
  refine wmma2x4_c1_wp A B ti tj t aBase bBase w hA_val hB_val hAccPref st hStage
    hv4 hv5 hv6 hv7 hAccPre _ _ (fun _ st1 hh1 hl1 hs1 hc1 hr1 hm1 => ?_)
  have hStage1 : LdsStageLoaded aBase bBase t ti tj A B st1.lds := by rw [hl1]; exact hStage
  refine wmma2x4_c2_wp A B ti tj t aBase bBase w hA_val hB_val hAccPref st1 hStage1 hm1 _ _
    (fun _ st2 hh2 hl2 hs2 hc2 hr2 hm2 => ?_)
  have hStage2 : LdsStageLoaded aBase bBase t ti tj A B st2.lds := by rw [hl2]; exact hStage1
  refine wmma2x4_c3_wp A B ti tj t aBase bBase w hA_val hB_val hAccPref st2 hStage2 hm2 _ _
    (fun _ st3 hh3 hl3 hs3 hc3 hr3 hm3 => ?_)
  have hStage3 : LdsStageLoaded aBase bBase t ti tj A B st3.lds := by rw [hl3]; exact hStage2
  exact roofBvWP_mono (wmma2x4_c4_wp A B ti tj t aBase bBase w hA_val hB_val hAccPref st3 hStage3 hm3)
    (fun stF ⟨hh4, hl4, hs4, hc4, hr4, hacc⟩ =>
      ⟨hh4.trans (hh3.trans (hh2.trans hh1)),
       hl4.trans (hl3.trans (hl2.trans hl1)),
       hs4.trans (hs3.trans (hs2.trans hs1)),
       hc4.trans (hc3.trans (hc2.trans hc1)),
       fun l r hr => (hr4 l r hr).trans ((hr3 l r hr).trans ((hr2 l r hr).trans (hr1 l r hr))),
       hacc⟩)

private theorem wmma2x4_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 8 32}
    (A B : Nat → Nat → Nat) (ti tj t aBase bBase : Nat)
    (hA_val : ∀ (r : Fin 128) (k : Fin 16), A (ti * 128 + r.val) (16 * t + k.val) < 256)
    (hB_val : ∀ (k : Fin 16) (c : Fin 128), B (16 * t + k.val) (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (row col : Fin 128),
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (hStage : LdsStageLoaded aBase bBase t ti tj A B st.lds)
    (hv4 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 4 = BitVec.ofNat 32 (swizReadLoByte (1024 * (w.val / 2)) l))
    (hv5 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 5 = BitVec.ofNat 32 (1024 * (w.val / 2) + 16 * ((l.val % 16) ^^^ 1)))
    (hv6 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 6 = BitVec.ofNat 32 (swizReadLoByte (2048 * (w.val % 2)) l))
    (hv7 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 7 = BitVec.ofNat 32 (2048 * (w.val % 2) + 16 * ((l.val % 16) ^^^ 1)))
    (hAccPre : ∀ (w : Fin 8) (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      (st.waves w).vgprs l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (16 * t)).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))
    {Q : BvWorkgroupState 8 32 → Prop}
    (hCont : ∀ stF : BvWorkgroupState 8 32,
      stF.hbm = st.hbm → stF.lds = st.lds → stF.kernarg = st.kernarg →
      (∀ w : Fin 8, (stF.waves w).sgprs = (st.waves w).sgprs ∧ (stF.waves w).scc = (st.waves w).scc) →
      (∀ (w : Fin 8) (l : Fin 32), ∀ r < 24, (stF.waves w).vgprs l r = (st.waves w).vgprs l r) →
      (∀ (w : Fin 8) (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
        (stF.waves w).vgprs l (accBase ms ns + ele.val) =
          natToF32Bits ((List.range (16 * (t + 1))).foldl
            (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
              B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)) →
      Q stF)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofWgWP prog base exitId (wmma2x4Stmt aBase bBase) st Q := by
  refine roofWgWP_of_readOnly
    (P := fun w ws => ws.sgprs = (st.waves w).sgprs ∧
      ws.scc = (st.waves w).scc ∧ (∀ l : Fin 32, ∀ r < 24, ws.vgprs l r = (st.waves w).vgprs l r) ∧
      (∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
        ws.vgprs l (accBase ms ns + ele.val) =
          natToF32Bits ((List.range (16 * (t + 1))).foldl
            (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
              B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)))
    (fun w => roofBvWP_mono
      (wmma2x4_single_wp A B ti tj t aBase bBase w hA_val hB_val hAccPref (waveView st w) hStage
        (hv4 w) (hv5 w) (hv6 w) (hv7 w) (hAccPre w))
      (fun ws ⟨hh, hl, hs, hc, hr, hacc⟩ => ⟨⟨hs, hc, hr, hacc⟩, hh, hl⟩))
    (fun stepOut hP _ _ => by
      refine hCont _ rfl rfl rfl (fun w => ⟨(hP w).1, (hP w).2.1⟩)
        (fun w => (hP w).2.2.1) (fun w => (hP w).2.2.2))

-- ---------------------------------------------------------------------------
-- Shared `phase0`, `phase1`, `epilog` & Full Multi-Wave Refinement Theorem
-- ---------------------------------------------------------------------------

private def prefetchABStmt (regA regB : Nat) : GStmt :=
  .seq (.valuOp (.v 1 1) .add [.reg (.s 16 1), .reg (.v 1 1)] 1)
  (.seq (.valuOp (.v 2 1) .add [.reg (.s 16 1), .reg (.v 2 1)] 1)
  (.seq (.globalLoad (.v regA 4) 1 4 0 .b128 4 128)
        (.globalLoad (.v regB 4) 2 6 0 .b128 4 128)))

private theorem prefetchAB_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 8 32} (kLoop ti tj prevK regA regB : Nat)
    (aPtr bPtr : BitVec 64) (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hRegA : 8 = regA ∨ 16 = regA) (hRegB : regB = regA + 4)
    (hHbm : st.hbm = hbmInit)
    (hNextK : 16 * (prevK + 1) + 16 ≤ 32 * (kLoop + 1))
    (hBoundA : ∀ (w : Fin 8) (l : Fin 32),
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (prevK + 1) < 2 ^ 32)
    (hBoundB : ∀ (w : Fin 8) (l : Fin 32),
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (prevK + 1) < 2 ^ 32)
    (hs4 : ∀ w : Fin 8, (st.waves w).sgprs 4 = (bvSplitPtr64 aPtr).1)
    (hs5 : ∀ w : Fin 8, (st.waves w).sgprs 5 = (bvSplitPtr64 aPtr).2)
    (hs6 : ∀ w : Fin 8, (st.waves w).sgprs 6 = (bvSplitPtr64 bPtr).1)
    (hs7 : ∀ w : Fin 8, (st.waves w).sgprs 7 = (bvSplitPtr64 bPtr).2)
    (hs16 : ∀ w : Fin 8, (st.waves w).sgprs 16 = 32#32)
    (hv1 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 1 = BitVec.ofNat 32
      (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * prevK))
    (hv2 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 2 = BitVec.ofNat 32
      (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * prevK))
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
    {Q : BvWorkgroupState 8 32 → Prop}
    (hCont : ∀ st' : BvWorkgroupState 8 32,
      st'.hbm = hbmInit → st'.lds = st.lds → st'.kernarg = st.kernarg →
      (∀ w : Fin 8, (st'.waves w).sgprs = (st.waves w).sgprs ∧ (st'.waves w).scc = (st.waves w).scc) →
      (∀ (w : Fin 8) (l : Fin 32), ∀ r, r ≠ 1 → r ≠ 2 → ¬ (regA ≤ r ∧ r < regA + 8) →
        (st'.waves w).vgprs l r = (st.waves w).vgprs l r) →
      (∀ (w : Fin 8) (l : Fin 32), (st'.waves w).vgprs l 1 = BitVec.ofNat 32
        (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (prevK + 1))) →
      (∀ (w : Fin 8) (l : Fin 32), (st'.waves w).vgprs l 2 = BitVec.ofNat 32
        (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (prevK + 1))) →
      (∀ (w : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
        (st'.waves w).vgprs l (regA + d) = packBf16Pair
          (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d)))
          (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d + 1)))) →
      (∀ (w : Fin 8) (l : Fin 32) (d : Nat), d < 4 →
        (st'.waves w).vgprs l (regB + d) = packBf16Pair
          (natToBf16Bits (B (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
          (natToBf16Bits (B (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16)))) →
      Q st') :
    RoofWgWP prog base exitId (prefetchABStmt regA regB) st Q := by
  subst hRegB
  dsimp only [prefetchABStmt]
  refine roofWgWP_of_readOnly
    (P := fun w ws => ws.sgprs = (st.waves w).sgprs ∧ ws.scc = (st.waves w).scc ∧
      (∀ (l : Fin 32) (r : Nat), r ≠ 1 → r ≠ 2 → ¬ (regA ≤ r ∧ r < regA + 8) →
        ws.vgprs l r = (st.waves w).vgprs l r) ∧
      (∀ l : Fin 32, ws.vgprs l 1 = BitVec.ofNat 32
        (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (prevK + 1))) ∧
      (∀ l : Fin 32, ws.vgprs l 2 = BitVec.ofNat 32
        (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * (prevK + 1))) ∧
      (∀ (l : Fin 32) (d : Nat), d < 4 →
        ws.vgprs l (regA + d) = packBf16Pair
          (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d)))
          (natToBf16Bits (A (ti * 128 + w.val * 16 + l.val % 16) (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d + 1)))) ∧
      (∀ (l : Fin 32) (d : Nat), d < 4 →
        ws.vgprs l (regA + 4 + d) = packBf16Pair
          (natToBf16Bits (B (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d) (tj * 128 + w.val * 16 + l.val % 16)))
          (natToBf16Bits (B (16 * (prevK + 1) + 8 * (l.val / 16) + 2 * d + 1) (tj * 128 + w.val * 16 + l.val % 16)))))
    (fun w => by
      rcases hRegA with rfl | rfl
      all_goals
        dsimp only [waveView]
        simp only [Nat.reduceAdd]
        roof_bv_exec [hHbm, hs4 w, hs5 w, hs6 w, hs7 w, hs16 w, hv1 w, hv2 w]
        refine ⟨⟨by funext r; simp only [updVgprRange_sgprs, updVgpr_sgprs], trivial,
          fun l r hr1 hr2 hrg => by simp (disch := omega) only [updVgprRange_vgprs_out, updVgpr_vgprs_ne],
          ?_, ?_, ?_, ?_⟩, trivial, trivial⟩
        · intro l
          exact ab_step_off (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
            prevK (hBoundA w l)
        · intro l
          exact ab_step_off (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
            prevK (hBoundB w l)
        · intro l d hd
          have ha1 := ab_step_off
            (2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
            prevK (hBoundA w l)
          have hAll := hbm_a_ind_b128_at aPtr (32 * (kLoop + 1)) (prevK + 1) ti w l A hbmInit
            (hBoundA w l) hNextK hA_mem
          obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
          · roof_bv_simp; rw [ha1]; simpa using hAll 0 (by decide)
          · roof_bv_simp; rw [ha1]; simpa using hAll 1 (by decide)
          · roof_bv_simp; rw [ha1]; simpa using hAll 2 (by decide)
          · roof_bv_simp; rw [ha1]; simpa using hAll 3 (by decide)
        · intro l d hd
          have hb1 := ab_step_off
            (2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16))
            prevK (hBoundB w l)
          have hAll := hbm_b_ind_b128_at bPtr (32 * (kLoop + 1)) (prevK + 1) tj w l B hbmInit
            (hBoundB w l) hNextK hB_mem
          obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by omega
          · roof_bv_simp; rw [hb1]; simpa using hAll 0 (by decide)
          · roof_bv_simp; rw [hb1]; simpa using hAll 1 (by decide)
          · roof_bv_simp; rw [hb1]; simpa using hAll 2 (by decide)
          · roof_bv_simp; rw [hb1]; simpa using hAll 3 (by decide))
    (fun stepOut hP _ _ =>
      hCont _ hHbm rfl rfl
        (fun w => ⟨(hP w).1, (hP w).2.1⟩)
        (fun w => (hP w).2.2.1)
        (fun w => (hP w).2.2.2.1)
        (fun w => (hP w).2.2.2.2.1)
        (fun w => (hP w).2.2.2.2.2.1)
        (fun w => (hP w).2.2.2.2.2.2))

omit [OpLean.Lang.HwFp] in
private lemma waveHeaderInv_setScc (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (w : Fin 8) (i : Nat) {wp : BvWavePriv 32}
    (h : WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w i wp) (b : Bool) :
    WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w i { wp with scc := b } :=
  ⟨h.s4, h.s5, h.s6, h.s7, h.s8, h.s9, h.s11, h.s12, h.s13, h.s14, h.s15, h.s16, h.s17, h.s20,
    h.v0, h.v1, h.v2, h.v3, h.v4, h.v5, h.v6, h.v7, h.evenA, h.evenB, h.oddA, h.oddB, h.acc⟩

private theorem phase0_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj i : Nat) (hi : i < kLoop)
    (aPtr bPtr cPtr : BitVec 64)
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
    (st : BvWorkgroupState 8 32)
    (hInv : WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i st)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofWgWP prog base exitId ppPhase0 (setAllWavesScc st true)
      (WgPingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i) := by
  have hwInv : ∀ w : Fin 8, WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w i ((setAllWavesScc st true).waves w) :=
    fun w => waveHeaderInv_setScc bm bn kLoop ti tj aPtr bPtr cPtr A B w i (hInv.waves_inv w) true
  roof_wg_split 5
  refine writeABStage_wg_wp 2 8 12 0 4096 (2 * i) ti tj rfl (by decide) A B
    (fun w l => (hwInv w).v3 l) (fun w l d hd => (hwInv w).evenA l d hd) (fun w l d hd => (hwInv w).evenB l d hd)
    (fun outLds hStage => ?_)
  roof_wg_split 4
  refine prefetchAB_wg_wp (st := { setAllWavesScc st true with «lds» := outLds }) kLoop ti tj (2 * i + 1) 8 12 aPtr bPtr A B hbmInit (Or.inl rfl) rfl hInv.hbm_eq (by omega)
    (fun w l => hBoundA w (2 * i + 2) l (by omega))
    (fun w l => hBoundB w (2 * i + 2) l (by omega))
    (fun w => (hwInv w).s4) (fun w => (hwInv w).s5) (fun w => (hwInv w).s6) (fun w => (hwInv w).s7)
    (fun w => (hwInv w).s16) (fun w l => (hwInv w).v1 l) (fun w l => (hwInv w).v2 l) hA_mem hB_mem
    (fun st1 hh1 hl1 _ hs1 hframe1 hv1' hv2' heA' heB' => ?_)
  have hStage1 : LdsStageLoaded 0 4096 (2 * i) ti tj A B st1.lds := by rw [hl1]; exact hStage
  refine wmma2x4_wg_wp A B ti tj (2 * i) 0 4096
    (fun r k => hA_val r (16 * (2 * i) + k.val) (by omega))
    (fun k c => hB_val (16 * (2 * i) + k.val) c (by omega))
    (fun row col => hAccPref (2 * i) row col (by omega))
    hStage1
    (fun w l => by rw [hframe1 w l 4 (by decide) (by decide) (by omega)]; exact (hwInv w).v4 l)
    (fun w l => by rw [hframe1 w l 5 (by decide) (by decide) (by omega)]; exact (hwInv w).v5 l)
    (fun w l => by rw [hframe1 w l 6 (by decide) (by decide) (by omega)]; exact (hwInv w).v6 l)
    (fun w l => by rw [hframe1 w l 7 (by decide) (by decide) (by omega)]; exact (hwInv w).v7 l)
    (fun w ms ns l ele => by rw [hframe1 w l (accBase ms ns + ele.val) (by unfold accBase; omega) (by unfold accBase; omega) (by unfold accBase; omega)]; exact (hwInv w).acc ms ns l ele)
    (fun stF hhF _ _ hsF hframeF hAccF => ?_)
  refine ⟨hhF.trans hh1, fun w => ?_⟩
  have heqS : (stF.waves w).sgprs = (st.waves w).sgprs := (hsF w).1.trans (hs1 w).1
  refine ⟨by rw [heqS]; exact (hwInv w).s4, by rw [heqS]; exact (hwInv w).s5,
    by rw [heqS]; exact (hwInv w).s6, by rw [heqS]; exact (hwInv w).s7,
    by rw [heqS]; exact (hwInv w).s8, by rw [heqS]; exact (hwInv w).s9,
    by rw [heqS]; exact (hwInv w).s11, by rw [heqS]; exact (hwInv w).s12,
    by rw [heqS]; exact (hwInv w).s13, by rw [heqS]; exact (hwInv w).s14,
    by rw [heqS]; exact (hwInv w).s15, by rw [heqS]; exact (hwInv w).s16,
    by rw [heqS]; exact (hwInv w).s17, by rw [heqS]; exact (hwInv w).s20,
    fun l => by rw [hframeF w l 0 (by decide), hframe1 w l 0 (by decide) (by decide) (by omega)]; exact (hwInv w).v0 l,
    fun l => by rw [hframeF w l 1 (by decide)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using hv1' w l,
    fun l => by rw [hframeF w l 2 (by decide)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using hv2' w l,
    fun l => by rw [hframeF w l 3 (by decide), hframe1 w l 3 (by decide) (by decide) (by omega)]; exact (hwInv w).v3 l,
    fun l => by rw [hframeF w l 4 (by decide), hframe1 w l 4 (by decide) (by decide) (by omega)]; exact (hwInv w).v4 l,
    fun l => by rw [hframeF w l 5 (by decide), hframe1 w l 5 (by decide) (by decide) (by omega)]; exact (hwInv w).v5 l,
    fun l => by rw [hframeF w l 6 (by decide), hframe1 w l 6 (by decide) (by decide) (by omega)]; exact (hwInv w).v6 l,
    fun l => by rw [hframeF w l 7 (by decide), hframe1 w l 7 (by decide) (by decide) (by omega)]; exact (hwInv w).v7 l,
    fun l d hd => by rw [hframeF w l (8 + d) (by omega)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using heA' w l d hd,
    fun l d hd => by rw [hframeF w l (12 + d) (by omega)]; simpa [show 2 * i + 1 + 1 = 2 * i + 2 by omega] using heB' w l d hd,
    fun l d hd => by rw [hframeF w l (16 + d) (by omega), hframe1 w l (16 + d) (by omega) (by omega) (by omega)]; exact (hwInv w).oddA l d hd,
    fun l d hd => by rw [hframeF w l (20 + d) (by omega), hframe1 w l (20 + d) (by omega) (by omega) (by omega)]; exact (hwInv w).oddB l d hd,
    hAccF w⟩

omit [OpLean.Lang.HwFp] in
private lemma bv32_bump_iter (i : Nat) (hi : i + 1 < 2 ^ 32) :
    BitVec.ofNat 32 i + 1#32 = BitVec.ofNat 32 (i + 1) := by
  have hi0 : i < 2 ^ 32 := by omega
  roof_bv_word

private theorem phase1_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj i : Nat) (hi : i < kLoop) (hkLlt : kLoop < 2 ^ 32)
    (aPtr bPtr cPtr : BitVec 64)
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
    (stM : BvWorkgroupState 8 32)
    (hMid : WgPingPongMid bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit i stM)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofWgWP prog base exitId ppPhase1 stM (fun stN =>
      WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit (i + 1) (bumpAllWavesIter stN 20)) := by
  have hwMid := hMid.waves_mid
  roof_wg_split 5
  refine writeABStage_wg_wp 2 16 20 8192 12288 (2 * i + 1) (ti := ti) (tj := tj) rfl (by decide) A B
    (fun w l => (hwMid w).v3 l) (fun w l d hd => (hwMid w).oddA l d hd) (fun w l d hd => (hwMid w).oddB l d hd)
    (fun outLds hStage => ?_)
  roof_wg_split 4
  refine prefetchAB_wg_wp (st := { stM with «lds» := outLds }) kLoop ti tj (2 * i + 2) 16 20 aPtr bPtr A B hbmInit (Or.inr rfl) rfl hMid.hbm_eq (by omega)
    (fun w l => hBoundA w (2 * i + 3) l (by omega))
    (fun w l => hBoundB w (2 * i + 3) l (by omega))
    (fun w => (hwMid w).s4) (fun w => (hwMid w).s5) (fun w => (hwMid w).s6) (fun w => (hwMid w).s7)
    (fun w => (hwMid w).s16) (fun w l => (hwMid w).v1 l) (fun w l => (hwMid w).v2 l) hA_mem hB_mem
    (fun st1 hh1 hl1 _ hs1 hframe1 hv1' hv2' hoA' hoB' => ?_)
  have hStage1 : LdsStageLoaded 8192 12288 (2 * i + 1) ti tj A B st1.lds := by rw [hl1]; exact hStage
  refine wmma2x4_wg_wp A B ti tj (2 * i + 1) 8192 12288
    (fun r k => hA_val r (16 * (2 * i + 1) + k.val) (by omega))
    (fun k c => hB_val (16 * (2 * i + 1) + k.val) c (by omega))
    (fun row col => hAccPref (2 * i + 1) row col (by omega))
    hStage1
    (fun w l => by rw [hframe1 w l 4 (by decide) (by decide) (by omega)]; exact (hwMid w).v4 l)
    (fun w l => by rw [hframe1 w l 5 (by decide) (by decide) (by omega)]; exact (hwMid w).v5 l)
    (fun w l => by rw [hframe1 w l 6 (by decide) (by decide) (by omega)]; exact (hwMid w).v6 l)
    (fun w l => by rw [hframe1 w l 7 (by decide) (by decide) (by omega)]; exact (hwMid w).v7 l)
    (fun w ms ns l ele => by rw [hframe1 w l (accBase ms ns + ele.val) (by unfold accBase; omega) (by unfold accBase; omega) (by unfold accBase; omega)]; exact (hwMid w).acc ms ns l ele)
    (fun stF hhF _ _ hsF hframeF hAccF => ?_)
  refine ⟨hhF.trans hh1, fun w => ?_⟩
  have heqS : (stF.waves w).sgprs = (stM.waves w).sgprs := (hsF w).1.trans (hs1 w).1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s4]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s5]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s6]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s7]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s8]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s9]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s11]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s12]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s13]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s14]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s15]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s16]
  · simp [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s17]
  · simp only [bumpAllWavesIter, bvSetIdx, heqS, (hwMid w).s20]
    exact bv32_bump_iter i (by omega)
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 0 (by decide), hframe1 w l 0 (by decide) (by decide) (by omega)]; exact (hwMid w).v0 l
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 1 (by decide)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hv1' w l
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 2 (by decide)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hv2' w l
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 3 (by decide), hframe1 w l 3 (by decide) (by decide) (by omega)]; exact (hwMid w).v3 l
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 4 (by decide), hframe1 w l 4 (by decide) (by decide) (by omega)]; exact (hwMid w).v4 l
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 5 (by decide), hframe1 w l 5 (by decide) (by decide) (by omega)]; exact (hwMid w).v5 l
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 6 (by decide), hframe1 w l 6 (by decide) (by decide) (by omega)]; exact (hwMid w).v6 l
  · intro l; dsimp only [bumpAllWavesIter]; rw [hframeF w l 7 (by decide), hframe1 w l 7 (by decide) (by decide) (by omega)]; exact (hwMid w).v7 l
  · intro l d hd; dsimp only [bumpAllWavesIter]; rw [hframeF w l (8 + d) (by omega), hframe1 w l (8 + d) (by omega) (by omega) (by omega)]
    simpa [show 2 * i + 2 = 2 * (i + 1) by omega] using (hwMid w).evenA l d hd
  · intro l d hd; dsimp only [bumpAllWavesIter]; rw [hframeF w l (12 + d) (by omega), hframe1 w l (12 + d) (by omega) (by omega) (by omega)]
    simpa [show 2 * i + 2 = 2 * (i + 1) by omega] using (hwMid w).evenB l d hd
  · intro l d hd; dsimp only [bumpAllWavesIter]; rw [hframeF w l (16 + d) (by omega)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hoA' w l d hd
  · intro l d hd; dsimp only [bumpAllWavesIter]; rw [hframeF w l (20 + d) (by omega)]; simpa [show 2 * i + 2 + 1 = 2 * (i + 1) + 1 by omega] using hoB' w l d hd
  · intro ms ns l ele; dsimp only [bumpAllWavesIter]; simpa [show 2 * i + 1 + 1 = 2 * (i + 1) by omega] using hAccF w ms ns l ele

-- Epilog C address calculation (`13` instrs) & uniform store-row-group verification (`16 × 4` global_store_b32):
omit [OpLean.Lang.HwFp] in
private lemma bv32_epilog_c_addr0 (bm bn ti tj : Nat) (w : Fin 8) (l : Fin 32)
    (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (_hNlt : 128 * bn < 2 ^ 32) (_hTi128 : 128 * ti < 2 ^ 32) (_hTj128 : 128 * tj < 2 ^ 32) :
    ((BitVec.ofNat 32 (128 * bn) *
        (BitVec.ofNat 32 (128 * ti) +
          ((BitVec.ofNat 32 (w.val / 2) <<< ((5#32).toNat % 32)) + BitVec.ofNat 32 (l.val / 16))) +
      (BitVec.ofNat 32 (128 * tj) +
        ((BitVec.ofNat 32 (w.val % 2) <<< ((6#32).toNat % 32)) + BitVec.ofNat 32 (l.val % 16)))) <<<
      ((2#32).toNat % 32)) =
    BitVec.ofNat 32 (4 * ((ti * 128 + (w.val / 2) * 32 + l.val / 16) * (128 * bn) +
      (tj * 128 + (w.val % 2) * 64 + l.val % 16))) := by
  have hw := w.isLt; have hl := l.isLt
  have hm1 : (ti * 128 + (w.val / 2) * 32 + l.val / 16 + 1) * (128 * bn) ≤ (128 * bm) * (128 * bn) :=
    Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul, Nat.one_mul] at hm1
  roof_bv_word
  rw [show 128 * ti + (w.val / 2 * 32 + l.val / 16) = ti * 128 + w.val / 2 * 32 + l.val / 16 by omega,
      show 128 * tj + (w.val % 2 * 64 + l.val % 16) = tj * 128 + w.val % 2 * 64 + l.val % 16 by omega,
      Nat.mul_comm (128 * bn), Nat.mul_comm _ 4]
  exact Nat.mod_eq_of_lt (by omega)

private lemma epilog_c_addr_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 8 32} (bm bn kLoop ti tj : Nat) (cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (hNlt : 128 * bn < 2 ^ 32) (hTi128 : 128 * ti < 2 ^ 32) (hTj128 : 128 * tj < 2 ^ 32)
    (hs8 : ∀ w : Fin 8, (st.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1)
    (hs9 : ∀ w : Fin 8, (st.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2)
    (hs11 : ∀ w : Fin 8, (st.waves w).sgprs 11 = BitVec.ofNat 32 (128 * bn))
    (hs14 : ∀ w : Fin 8, (st.waves w).sgprs 14 = BitVec.ofNat 32 (128 * tj))
    (hs15 : ∀ w : Fin 8, (st.waves w).sgprs 15 = BitVec.ofNat 32 (128 * ti))
    (hs17 : ∀ w : Fin 8, (st.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn)))
    (hv0 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    (A B : Nat → Nat → Nat)
    (hAcc : ∀ (w : Fin 8) (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      (st.waves w).vgprs l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))
    {Q : BvWorkgroupState 8 32 → Prop}
    (hCont : ∀ st' : BvWorkgroupState 8 32,
      st'.hbm = st.hbm → st'.lds = st.lds → st'.kernarg = st.kernarg →
      (∀ w : Fin 8, (st'.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1) →
      (∀ w : Fin 8, (st'.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2) →
      (∀ w : Fin 8, (st'.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn))) →
      (∀ w : Fin 8, (st'.waves w).scc = (st.waves w).scc) →
      (∀ (w : Fin 8) (l : Fin 32), (st'.waves w).vgprs l 24 = BitVec.ofNat 32
        (4 * ((ti * 128 + (w.val / 2) * 32 + l.val / 16) * (128 * bn) +
          (tj * 128 + (w.val % 2) * 64 + l.val % 16)))) →
      (∀ (w : Fin 8) (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
        (st'.waves w).vgprs l (accBase ms ns + ele.val) =
          natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
            (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
              B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)) →
      Q st') :
    RoofWgWP prog base exitId (splitSeqAt 13 (dropSeq 58 ppEpilog)).1 st Q := by
  refine roofWgWP_of_readOnly
    (P := fun w ws => ws.sgprs = (st.waves w).sgprs ∧ ws.scc = (st.waves w).scc ∧
      (∀ l : Fin 32, ws.vgprs l 24 = BitVec.ofNat 32
        (4 * ((ti * 128 + (w.val / 2) * 32 + l.val / 16) * (128 * bn) +
          (tj * 128 + (w.val % 2) * 64 + l.val % 16)))) ∧
      (∀ r, 56 ≤ r → ∀ l : Fin 32, ws.vgprs l r = (st.waves w).vgprs l r))
    (fun w => by
      dsimp only [waveView]
      roof_bv_exec [hs11 w, hs14 w, hs15 w, hv0 w,
        bv32_tid_r16, bv32_tid_2wh, bv32_tid_h16, bv32_tid_w, bv32_tid_wm, bv32_tid_wn]
      refine ⟨⟨by funext r; simp only [updVgpr_sgprs], trivial, ?_,
        fun r hr l => by simp (disch := omega) only [updVgpr_vgprs_ne]⟩, trivial, trivial⟩
      intro l
      exact bv32_epilog_c_addr0 bm bn ti tj w l hti htj hDimC hNlt hTi128 hTj128)
    (fun stepOut hP _ _ => by
      refine hCont _ rfl rfl rfl
        (fun w => by dsimp only [privOfWaveState]; rw [(hP w).1]; exact hs8 w)
        (fun w => by dsimp only [privOfWaveState]; rw [(hP w).1]; exact hs9 w)
        (fun w => by dsimp only [privOfWaveState]; rw [(hP w).1]; exact hs17 w)
        (fun w => (hP w).2.1)
        (fun w => (hP w).2.2.1)
        (fun w ms ns l ele => by
          have hr : 56 ≤ accBase ms ns + ele.val := by unfold accBase; omega
          dsimp only [privOfWaveState]; rw [(hP w).2.2.2 _ hr l]; exact hAcc w ms ns l ele))

private def storeRowGroupWith (rowGrp : Nat) (tail : GStmt) : GStmt :=
  .seq (.globalStore (.v (56 + rowGrp) 1) 24 8 0 .b32 1 32)
  (.seq (.globalStore (.v (72 + rowGrp) 1) 24 8 64 .b32 1 32)
  (.seq (.globalStore (.v (88 + rowGrp) 1) 24 8 128 .b32 1 32)
  (.seq (.globalStore (.v (104 + rowGrp) 1) 24 8 192 .b32 1 32)
  (.seq (.valuOp (.v 24 1) .add [.reg (.s 17 1), .reg (.v 24 1)] 1) tail))))

private def storeRowGroupLastStmt : GStmt :=
  .seq (.globalStore (.v 71 1) 24 8 0 .b32 1 32)
  (.seq (.globalStore (.v 87 1) 24 8 64 .b32 1 32)
  (.seq (.globalStore (.v 103 1) 24 8 128 .b32 1 32)
  (.seq (.globalStore (.v 119 1) 24 8 192 .b32 1 32)
  (.seq (.waitVs 0) (.waitVm 0)))))

omit [OpLean.Lang.HwFp] in
private lemma bv64_epilog_store_addr (bm bn ti tj rowGrp ns : Nat) (hGrp : rowGrp < 16) (hns : ns < 4)
    (cPtr : BitVec 64) (w : Fin 8) (l : Fin 32)
    (hti : ti < bm) (htj : tj < bn) (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32) :
    let baseOff := 64 * ns
    let v24Nat := 4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
      (tj * 128 + (w.val % 2) * 64 + l.val % 16))
    cPtr + BitVec.ofNat 64 baseOff + (BitVec.ofNat 32 v24Nat).zeroExtend 64 =
      cCellAddr64 cPtr (128 * bn)
        (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l.val / 16))
        (tj * 128 + (w.val % 2) * 64 + (16 * ns + l.val % 16)) := by
  have hw := w.isLt; have hl := l.isLt
  have hrow : ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16 < 128 * bm := by omega
  have hcol : tj * 128 + (w.val % 2) * 64 + 16 * ns + l.val % 16 < 128 * bn := by omega
  have hmul : (ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16 + 1) * (128 * bn) ≤ (128 * bm) * (128 * bn) :=
    Nat.mul_le_mul_right _ hrow
  rw [Nat.add_mul, Nat.one_mul] at hmul
  have hv32 : 4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
      (tj * 128 + (w.val % 2) * 64 + l.val % 16)) < 2 ^ 32 := by omega
  have hzx : (BitVec.ofNat 32 (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
      (tj * 128 + (w.val % 2) * 64 + l.val % 16)))).zeroExtend 64 =
      BitVec.ofNat 64 (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16))) := by roof_bv_word
  unfold cCellAddr64 TiledWmmaGemmRdna3.cCellAddr64
  dsimp only
  rw [hzx, BitVec.add_assoc, ← BitVec.ofNat_add]
  congr 2
  rw [show ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l.val / 16) =
    ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16 by omega]
  omega

omit [OpLean.Lang.HwFp] in
private lemma bv32_epilog_bump_v24 (bm bn ti tj rowGrp : Nat) (hGrp : rowGrp < 15)
    (w : Fin 8) (l : Fin 32) (hti : ti < bm) (_htj : tj < bn)
    (_hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32) :
    BitVec.ofNat 32 (8 * (128 * bn)) +
      BitVec.ofNat 32 (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16))) =
    BitVec.ofNat 32 (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * (rowGrp + 1) + l.val / 16) * (128 * bn) +
      (tj * 128 + (w.val % 2) * 64 + l.val % 16))) := by
  have hw := w.isLt; have hl := l.isLt
  have hrow1 : ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16 + 1 < 128 * bm := by omega
  have hmul : (ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16 + 2) * (128 * bn) ≤ (128 * bm) * (128 * bn) :=
    Nat.mul_le_mul_right _ (by omega)
  have heq : 8 * (128 * bn) + 4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
      (tj * 128 + (w.val % 2) * 64 + l.val % 16)) =
      4 * ((ti * 128 + (w.val / 2) * 32 + 2 * (rowGrp + 1) + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16)) := by
    rw [show 2 * (rowGrp + 1) = (2 * rowGrp + 2) by omega]
    have hm1 : (ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16 + 2) * (128 * bn) =
        (ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) + 2 * (128 * bn) := by
      simp only [Nat.add_mul]
    rw [show ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + 2) + l.val / 16 =
        ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16 + 2 by omega]
    rw [hm1]; omega
  rw [← BitVec.ofNat_add, heq]

private structure StoreGroupInv (bm bn kLoop ti tj : Nat) (cPtr : BitVec 64)
    (A B : Nat → Nat → Nat) (w : Fin 8) (ldsInit : Nat → BitVec 32)
    (hbmCur : BitVec 64 → BitVec 32) (sgInit : Nat → BitVec 32)
    (agInit : Fin 32 → Nat → BitVec 32) (vgInit : Fin 32 → Nat → BitVec 32)
    (rowGrp : Nat) (ws : BvWaveState 32) : Prop where
  lds_eq : ws.lds = ldsInit
  sgprs_eq : ws.sgprs = sgInit
  agprs_eq : ws.agprs = agInit
  scc_eq : ws.scc = false
  vgprs_ne24 : ∀ (l : Fin 32) (r : Nat), r ≠ 24 → ws.vgprs l r = vgInit l r
  v24 : ∀ l : Fin 32, ws.vgprs l 24 = BitVec.ofNat 32
    (4 * ((ti * 128 + (w.val / 2) * 32 + 2 * rowGrp + l.val / 16) * (128 * bn) +
      (tj * 128 + (w.val % 2) * 64 + l.val % 16)))
  hbm_frame : ∀ memAddr : BitVec 64,
    ¬ waveCTileAddrs64 (128 * bn) cPtr ti tj w memAddr → ws.hbm memAddr = hbmCur memAddr
  hbm_rows : ∀ (row : Fin 32) (col : Fin 64), row.val < 2 * rowGrp →
    ws.hbm (cCellAddr64 cPtr (128 * bn)
      (ti * 128 + (w.val / 2) * 32 + row.val)
      (tj * 128 + (w.val % 2) * 64 + col.val)) =
      expectedCAtAddr cPtr (128 * bn) (32 * (kLoop + 1)) A B
        (cCellAddr64 cPtr (128 * bn)
          (ti * 128 + (w.val / 2) * 32 + row.val)
          (tj * 128 + (w.val % 2) * 64 + col.val))

omit [OpLean.Lang.HwFp] in
private lemma write4RowGroup_step {bm bn kLoop ti tj : Nat} {cPtr : BitVec 64}
    (hti : ti < bm) (htj : tj < bn) (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (A B : Nat → Nat → Nat) (w : Fin 8) (rowGrp : Nat) (hGrp : rowGrp < 16)
    (ldsInit : Nat → BitVec 32) (hbmCur : BitVec 64 → BitVec 32)
    (sgInit : Nat → BitVec 32) (agInit : Fin 32 → Nat → BitVec 32) (vgInit : Fin 32 → Nat → BitVec 32)
    (ws : BvWaveState 32)
    (hs8 : sgInit 8 = (bvSplitPtr64 cPtr).1)
    (hs9 : sgInit 9 = (bvSplitPtr64 cPtr).2)
    (hAccInit : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      vgInit l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))
    (hm : StoreGroupInv bm bn kLoop ti tj cPtr A B w ldsInit hbmCur sgInit agInit vgInit rowGrp ws) :
    let m1 := bvWriteLanes ws.hbm (fun l => bvAddr64 (ws.sgprs 8) (ws.sgprs 9) + 0#64 + (ws.vgprs l 24).zeroExtend 64)
      (fun l => ws.vgprs l (56 + rowGrp))
    let m2 := bvWriteLanes m1 (fun l => bvAddr64 (ws.sgprs 8) (ws.sgprs 9) + 64#64 + (ws.vgprs l 24).zeroExtend 64)
      (fun l => ws.vgprs l (72 + rowGrp))
    let m3 := bvWriteLanes m2 (fun l => bvAddr64 (ws.sgprs 8) (ws.sgprs 9) + 128#64 + (ws.vgprs l 24).zeroExtend 64)
      (fun l => ws.vgprs l (88 + rowGrp))
    let m4 := bvWriteLanes m3 (fun l => bvAddr64 (ws.sgprs 8) (ws.sgprs 9) + 192#64 + (ws.vgprs l 24).zeroExtend 64)
      (fun l => ws.vgprs l (104 + rowGrp))
    (∀ memAddr : BitVec 64, ¬ waveCTileAddrs64 (128 * bn) cPtr ti tj w memAddr → m4 memAddr = hbmCur memAddr) ∧
    (∀ (row : Fin 32) (col : Fin 64), row.val < 2 * (rowGrp + 1) →
      m4 (cCellAddr64 cPtr (128 * bn)
        (ti * 128 + (w.val / 2) * 32 + row.val)
        (tj * 128 + (w.val % 2) * 64 + col.val)) =
        expectedCAtAddr cPtr (128 * bn) (32 * (kLoop + 1)) A B
          (cCellAddr64 cPtr (128 * bn)
            (ti * 128 + (w.val / 2) * 32 + row.val)
            (tj * 128 + (w.val % 2) * 64 + col.val))) := by
  have hw := w.isLt
  have hptr : bvAddr64 (ws.sgprs 8) (ws.sgprs 9) = cPtr := by
    rw [hm.sgprs_eq, hs8, hs9, bvAddr64_bvSplitPtr64]
  have hAeq : ∀ (ns : Nat) (hns : ns < 4),
      (fun l : Fin 32 => bvAddr64 (ws.sgprs 8) (ws.sgprs 9) + BitVec.ofNat 64 (64 * ns) + (ws.vgprs l 24).zeroExtend 64) =
      (fun l : Fin 32 => cCellAddr64 cPtr (128 * bn)
        (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l.val / 16))
        (tj * 128 + (w.val % 2) * 64 + (16 * ns + l.val % 16))) := by
    intro ns hns; funext l
    rw [hptr, hm.v24 l]
    exact bv64_epilog_store_addr bm bn ti tj rowGrp ns hGrp hns cPtr w l hti htj hDimC
  have ha0 := hAeq 0 (by decide)
  have ha1 := hAeq 1 (by decide)
  have ha2 := hAeq 2 (by decide)
  have ha3 := hAeq 3 (by decide)
  dsimp only
  simp only [show (0#64 : BitVec 64) = BitVec.ofNat 64 (64 * 0) from rfl,
    show (64#64 : BitVec 64) = BitVec.ofNat 64 (64 * 1) from rfl,
    show (128#64 : BitVec 64) = BitVec.ofNat 64 (64 * 2) from rfl,
    show (192#64 : BitVec 64) = BitVec.ofNat 64 (64 * 3) from rfl] at ha0 ha1 ha2 ha3 ⊢
  rw [ha0, ha1, ha2, ha3]
  have hCellBound : ∀ (r : Nat) (c : Nat), r < 32 → c < 64 →
      4 * ((ti * 128 + (w.val / 2) * 32 + r) * (128 * bn) + (tj * 128 + (w.val % 2) * 64 + c)) < 2 ^ 32 := by
    intro r c hr hc
    have hm1 : (ti * 128 + (w.val / 2) * 32 + r + 1) * (128 * bn) ≤ (128 * bm) * (128 * bn) :=
      Nat.mul_le_mul_right _ (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hm1; omega
  have hInjNs : ∀ (ns : Nat) (hns : ns < 4) (l₁ l₂ : Fin 32),
      cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l₁.val / 16))
        (tj * 128 + (w.val % 2) * 64 + (16 * ns + l₁.val % 16)) =
      cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l₂.val / 16))
        (tj * 128 + (w.val % 2) * 64 + (16 * ns + l₂.val % 16)) → l₁ = l₂ := by
    intro ns hns l₁ l₂ heq
    have hl1 := l₁.isLt; have hl2 := l₂.isLt
    have hc := cCellAddr64_inj (by omega) (by omega)
      (hCellBound _ _ (by omega) (by omega)) (hCellBound _ _ (by omega) (by omega)) heq
    exact Fin.ext (by omega)
  have hInTile : ∀ (ns : Nat) (hns : ns < 4) (l : Fin 32),
      waveCTileAddrs64 (128 * bn) cPtr ti tj w
        (cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l.val / 16))
          (tj * 128 + (w.val % 2) * 64 + (16 * ns + l.val % 16))) := by
    intro ns hns l; have hl := l.isLt
    refine ⟨⟨2 * rowGrp + l.val / 16, by omega⟩, ⟨16 * ns + l.val % 16, by omega⟩, ?_⟩
    simp only [Nat.add_assoc]
  constructor
  · intro memAddr hOut
    have hOutNs : ∀ (ns : Nat) (hns : ns < 4) (l : Fin 32),
        cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l.val / 16))
          (tj * 128 + (w.val % 2) * 64 + (16 * ns + l.val % 16)) ≠ memAddr :=
      fun ns hns l heq => hOut (heq ▸ hInTile ns hns l)
    rw [bvWriteLanes_outside _ _ _ (hOutNs 3 (by decide))]
    rw [bvWriteLanes_outside _ _ _ (hOutNs 2 (by decide))]
    rw [bvWriteLanes_outside _ _ _ (hOutNs 1 (by decide))]
    rw [bvWriteLanes_outside _ _ _ (hOutNs 0 (by decide))]
    exact hm.hbm_frame memAddr hOut
  · intro row col hrow
    have hr32 := row.isLt; have hc64 := col.isLt
    have hNotNs : ∀ (ns : Nat) (hns : ns < 4), row.val / 2 ≠ rowGrp ∨ col.val / 16 ≠ ns → ∀ l : Fin 32,
        cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l.val / 16))
          (tj * 128 + (w.val % 2) * 64 + (16 * ns + l.val % 16)) ≠
        cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + row.val)
          (tj * 128 + (w.val % 2) * 64 + col.val) := by
      intro ns hns hne l heq
      have hl := l.isLt
      have hc := cCellAddr64_inj (by omega) (by omega)
        (hCellBound _ _ (by omega) (by omega)) (hCellBound _ _ hr32 hc64) heq
      omega
    by_cases hPrev : row.val < 2 * rowGrp
    · have hnr : row.val / 2 ≠ rowGrp := by omega
      rw [bvWriteLanes_outside _ _ _ (hNotNs 3 (by decide) (Or.inl hnr))]
      rw [bvWriteLanes_outside _ _ _ (hNotNs 2 (by decide) (Or.inl hnr))]
      rw [bvWriteLanes_outside _ _ _ (hNotNs 1 (by decide) (Or.inl hnr))]
      rw [bvWriteLanes_outside _ _ _ (hNotNs 0 (by decide) (Or.inl hnr))]
      exact hm.hbm_rows row col hPrev
    · have hGrpEq : row.val / 2 = rowGrp := by omega
      let l₀ : Fin 32 := ⟨(row.val % 2) * 16 + col.val % 16, by omega⟩
      have haEqNs : ∀ (ns : Nat), ns = col.val / 16 →
          cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + row.val)
            (tj * 128 + (w.val % 2) * 64 + col.val) =
          cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + (2 * rowGrp + l₀.val / 16))
            (tj * 128 + (w.val % 2) * 64 + (16 * ns + l₀.val % 16)) := by
        intro ns hns
        have hrr : 2 * rowGrp + l₀.val / 16 = row.val := by dsimp only [l₀]; omega
        have hcc : 16 * ns + l₀.val % 16 = col.val := by dsimp only [l₀]; omega
        rw [hrr, hcc]
      have hExpEq : expectedCAtAddr cPtr (128 * bn) (32 * (kLoop + 1)) A B
          (cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + row.val)
            (tj * 128 + (w.val % 2) * 64 + col.val)) =
          natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
            (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + row.val) k *
              B k (tj * 128 + (w.val % 2) * 64 + col.val)) 0) :=
        expectedCAtAddr_eq A B (by omega) (hCellBound row.val col.val hr32 hc64)
      have hAccVal : ∀ (ns : Fin 4), ns.val = col.val / 16 →
          ws.vgprs l₀ ((56 + 16 * ns.val) + rowGrp) =
            expectedCAtAddr cPtr (128 * bn) (32 * (kLoop + 1)) A B
              (cCellAddr64 cPtr (128 * bn) (ti * 128 + (w.val / 2) * 32 + row.val)
                (tj * 128 + (w.val % 2) * 64 + col.val)) := by
        intro ns hnsEq
        let ms : Fin 2 := ⟨rowGrp / 8, by omega⟩
        let ele : Fin 8 := ⟨rowGrp % 8, by omega⟩
        have hreg : (56 + 16 * ns.val) + rowGrp = accBase ms ns + ele.val := by
          unfold accBase; dsimp only [ms, ele]; omega
        rw [hreg, hm.vgprs_ne24 l₀ (accBase ms ns + ele.val) (by unfold accBase; omega), hAccInit ms ns l₀ ele, hExpEq]
        have hwR : ms.val * 16 + wmmaRowOf l₀ ele.val = row.val := by
          simp only [wmmaRowOf, ms, ele, l₀]; omega
        have hwC : ns.val * 16 + wmmaColOf l₀ = col.val := by
          simp only [wmmaColOf, l₀]; omega
        simp only [Nat.add_assoc] at hwR hwC ⊢
        rw [hwR, hwC]
      by_cases hc3 : col.val / 16 = 3
      · rw [haEqNs 3 hc3.symm, bvWriteLanes_eq_of_inj _ _ _ (hInjNs 3 (by decide)) l₀, ← haEqNs 3 hc3.symm]
        exact hAccVal ⟨3, by decide⟩ hc3.symm
      · rw [bvWriteLanes_outside _ _ _ (hNotNs 3 (by decide) (Or.inr hc3))]
        by_cases hc2 : col.val / 16 = 2
        · rw [haEqNs 2 hc2.symm, bvWriteLanes_eq_of_inj _ _ _ (hInjNs 2 (by decide)) l₀, ← haEqNs 2 hc2.symm]
          exact hAccVal ⟨2, by decide⟩ hc2.symm
        · rw [bvWriteLanes_outside _ _ _ (hNotNs 2 (by decide) (Or.inr hc2))]
          by_cases hc1 : col.val / 16 = 1
          · rw [haEqNs 1 hc1.symm, bvWriteLanes_eq_of_inj _ _ _ (hInjNs 1 (by decide)) l₀, ← haEqNs 1 hc1.symm]
            exact hAccVal ⟨1, by decide⟩ hc1.symm
          · rw [bvWriteLanes_outside _ _ _ (hNotNs 1 (by decide) (Or.inr hc1))]
            have hc0 : col.val / 16 = 0 := by omega
            rw [haEqNs 0 hc0.symm, bvWriteLanes_eq_of_inj _ _ _ (hInjNs 0 (by decide)) l₀, ← haEqNs 0 hc0.symm]
            exact hAccVal ⟨0, by decide⟩ hc0.symm

private lemma storeRowGroup_wp {prog : Cdna3Program} {base exitId : Nat}
    {bm bn kLoop ti tj rowGrp : Nat} {cPtr : BitVec 64}
    (hGrp : rowGrp < 15) (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (A B : Nat → Nat → Nat) (w : Fin 8)
    (ldsInit : Nat → BitVec 32) (hbmCur : BitVec 64 → BitVec 32)
    (sgInit : Nat → BitVec 32) (agInit : Fin 32 → Nat → BitVec 32) (vgInit : Fin 32 → Nat → BitVec 32)
    (hs8 : sgInit 8 = (bvSplitPtr64 cPtr).1) (hs9 : sgInit 9 = (bvSplitPtr64 cPtr).2)
    (hs17 : sgInit 17 = BitVec.ofNat 32 (8 * (128 * bn)))
    (hAccInit : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      vgInit l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))
    (ws : BvWaveState 32)
    (hm : StoreGroupInv bm bn kLoop ti tj cPtr A B w ldsInit hbmCur sgInit agInit vgInit rowGrp ws)
    (tail : GStmt) (Q : BvWaveState 32 → Prop)
    (hCont : ∀ base' ws',
      StoreGroupInv bm bn kLoop ti tj cPtr A B w ldsInit hbmCur sgInit agInit vgInit (rowGrp + 1) ws' →
      RoofBvWP prog base' exitId tail ws' Q) :
    RoofBvWP prog base exitId (storeRowGroupWith rowGrp tail) ws Q := by
  have ⟨hF, hR⟩ := write4RowGroup_step hti htj hDimC A B w rowGrp (by omega)
    ldsInit hbmCur sgInit agInit vgInit ws hs8 hs9 hAccInit hm
  dsimp only [storeRowGroupWith]
  roof_bv_exec
  refine hCont _ _ ?_
  refine ⟨by simp only [updVgpr_lds_fn, updHbm_lds_fn, hm.lds_eq],
    by funext r; simp only [updVgpr_sgprs, updHbm_sgprs, hm.sgprs_eq],
    by funext l r; simp only [updVgpr_agprs, updHbm_agprs, hm.agprs_eq],
    by simp only [updVgpr_scc, updHbm_scc, hm.scc_eq], ?_, ?_, ?_, ?_⟩
  · intro l r hr
    simp (disch := omega) only [updVgpr_vgprs_ne, updHbm_vgprs]
    exact hm.vgprs_ne24 l r hr
  · intro l; roof_bv_simp
    rw [hm.sgprs_eq, hs17, hm.v24 l]
    exact bv32_epilog_bump_v24 bm bn ti tj rowGrp hGrp w l hti htj hDimC
  · intro memAddr hOut
    have h := hF memAddr hOut
    simp only [updVgpr_hbm, updHbm_hbm, updHbm_vgprs]
    simp only [BitVec.add_zero] at h
    exact h
  · intro row col hrow
    have h := hR row col hrow
    simp only [updVgpr_hbm, updHbm_hbm, updHbm_vgprs]
    simp only [BitVec.add_zero] at h
    exact h

private lemma storeRowGroupLast_wp {prog : Cdna3Program} {base exitId : Nat}
    {bm bn kLoop ti tj : Nat} {cPtr : BitVec 64}
    (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (A B : Nat → Nat → Nat) (w : Fin 8)
    (ldsInit : Nat → BitVec 32) (hbmCur : BitVec 64 → BitVec 32)
    (sgInit : Nat → BitVec 32) (agInit : Fin 32 → Nat → BitVec 32) (vgInit : Fin 32 → Nat → BitVec 32)
    (hs8 : sgInit 8 = (bvSplitPtr64 cPtr).1) (hs9 : sgInit 9 = (bvSplitPtr64 cPtr).2)
    (hAccInit : ∀ (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      vgInit l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0))
    (ws : BvWaveState 32)
    (hm : StoreGroupInv bm bn kLoop ti tj cPtr A B w ldsInit hbmCur sgInit agInit vgInit 15 ws) :
    RoofBvWP prog base exitId storeRowGroupLastStmt ws (fun ws' =>
      ws'.lds = ldsInit ∧
      ws'.sgprs = sgInit ∧
      ws'.agprs = agInit ∧
      ws'.scc = false ∧
      (∀ (l : Fin 32) (r : Nat), r ≠ 24 → ws'.vgprs l r = vgInit l r) ∧
      (∀ l : Fin 32, ws'.vgprs l 24 = BitVec.ofNat 32
        (4 * ((ti * 128 + (w.val / 2) * 32 + 30 + l.val / 16) * (128 * bn) +
          (tj * 128 + (w.val % 2) * 64 + l.val % 16)))) ∧
      (∀ memAddr : BitVec 64,
        ¬ waveCTileAddrs64 (128 * bn) cPtr ti tj w memAddr → ws'.hbm memAddr = hbmCur memAddr) ∧
      (∀ (row : Fin 32) (col : Fin 64),
        ws'.hbm (cCellAddr64 cPtr (128 * bn)
          (ti * 128 + (w.val / 2) * 32 + row.val)
          (tj * 128 + (w.val % 2) * 64 + col.val)) =
          expectedCAtAddr cPtr (128 * bn) (32 * (kLoop + 1)) A B
            (cCellAddr64 cPtr (128 * bn)
              (ti * 128 + (w.val / 2) * 32 + row.val)
              (tj * 128 + (w.val % 2) * 64 + col.val)))) := by
  have ⟨hF, hR⟩ := write4RowGroup_step hti htj hDimC A B w 15 (by omega)
    ldsInit hbmCur sgInit agInit vgInit ws hs8 hs9 hAccInit hm
  dsimp only [storeRowGroupLastStmt]
  roof_bv_exec
  refine ⟨hm.lds_eq,
    by funext r; simp only [updHbm_sgprs, hm.sgprs_eq],
    by funext l r; simp only [updHbm_agprs, hm.agprs_eq],
    hm.scc_eq,
    fun l r hr => by simp only [updHbm_vgprs]; exact hm.vgprs_ne24 l r hr,
    fun l => by simpa only [updHbm_vgprs] using hm.v24 l, ?_, ?_⟩
  · intro memAddr hOut
    have h := hF memAddr hOut
    simp only [BitVec.add_zero, Nat.reduceAdd] at h
    exact h
  · intro row col
    have h := hR row col (by have := row.isLt; omega)
    simp only [BitVec.add_zero, Nat.reduceAdd] at h
    exact h

private theorem epilog_stores_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState 8 32} (bm bn kLoop ti tj : Nat) (cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (hs8 : ∀ w : Fin 8, (st.waves w).sgprs 8 = (bvSplitPtr64 cPtr).1)
    (hs9 : ∀ w : Fin 8, (st.waves w).sgprs 9 = (bvSplitPtr64 cPtr).2)
    (hs17 : ∀ w : Fin 8, (st.waves w).sgprs 17 = BitVec.ofNat 32 (8 * (128 * bn)))
    (hscc : ∀ w : Fin 8, (st.waves w).scc = false)
    (hv24 : ∀ (w : Fin 8) (l : Fin 32), (st.waves w).vgprs l 24 = BitVec.ofNat 32
      (4 * ((ti * 128 + (w.val / 2) * 32 + l.val / 16) * (128 * bn) +
        (tj * 128 + (w.val % 2) * 64 + l.val % 16))))
    (A B : Nat → Nat → Nat) (hbmInit : BitVec 64 → BitVec 32)
    (hHbm : st.hbm = hbmInit)
    (hAcc : ∀ (w : Fin 8) (ms : Fin 2) (ns : Fin 4) (l : Fin 32) (ele : Fin 8),
      (st.waves w).vgprs l (accBase ms ns + ele.val) =
        natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
          (fun s k => s + A (ti * 128 + (w.val / 2) * 32 + ms.val * 16 + wmmaRowOf l ele.val) k *
            B k (tj * 128 + (w.val % 2) * 64 + ns.val * 16 + wmmaColOf l)) 0)) :
    RoofWgWP prog base exitId (dropSeq 71 ppEpilog) st (fun stF =>
      (∀ row col : Fin 128,
        stF.hbm (cCellAddr64 cPtr (128 * bn) (ti * 128 + row.val) (tj * 128 + col.val)) =
          natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
            (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ cTileAddrs128 (128 * bn) cPtr ti tj memAddr →
        stF.hbm memAddr = hbmInit memAddr)) := by
  let privOut : Fin 8 → BvWavePriv 32 := fun w =>
    { st.waves w with
      vgprs := fun l r =>
        if r = 24 then
          BitVec.ofNat 32 (4 * ((ti * 128 + (w.val / 2) * 32 + 30 + l.val / 16) * (128 * bn) +
            (tj * 128 + (w.val % 2) * 64 + l.val % 16)))
        else (st.waves w).vgprs l r }
  let hbmOut : Fin 8 → BitVec 64 → BitVec 32 := fun _ =>
    expectedCAtAddr cPtr (128 * bn) (32 * (kLoop + 1)) A B
  refine roofWgWP_of_hbmWrite (waveCTileAddrs64 (128 * bn) cPtr ti tj)
    (waveCTileAddrs64_disj hti htj hDimC) privOut hbmOut (fun w hbmCur _ => ?_) (fun outHbm hIn hOut => ?_)
  · have hChain : RoofBvWP prog base exitId (dropSeq 71 ppEpilog)
        { waveView st w with hbm := hbmCur }
        (fun ws' =>
          ws'.lds = st.lds ∧
          ws'.sgprs = (st.waves w).sgprs ∧
          ws'.agprs = (st.waves w).agprs ∧
          ws'.scc = false ∧
          (∀ (l : Fin 32) (r : Nat), r ≠ 24 → ws'.vgprs l r = (st.waves w).vgprs l r) ∧
          (∀ l : Fin 32, ws'.vgprs l 24 = BitVec.ofNat 32
            (4 * ((ti * 128 + (w.val / 2) * 32 + 30 + l.val / 16) * (128 * bn) +
              (tj * 128 + (w.val % 2) * 64 + l.val % 16)))) ∧
          (∀ memAddr : BitVec 64,
            ¬ waveCTileAddrs64 (128 * bn) cPtr ti tj w memAddr → ws'.hbm memAddr = hbmCur memAddr) ∧
          (∀ (row : Fin 32) (col : Fin 64),
            ws'.hbm (cCellAddr64 cPtr (128 * bn)
              (ti * 128 + (w.val / 2) * 32 + row.val)
              (tj * 128 + (w.val % 2) * 64 + col.val)) =
              expectedCAtAddr cPtr (128 * bn) (32 * (kLoop + 1)) A B
                (cCellAddr64 cPtr (128 * bn)
                  (ti * 128 + (w.val / 2) * 32 + row.val)
                  (tj * 128 + (w.val % 2) * 64 + col.val)))) := by
      change RoofBvWP prog base exitId
        (storeRowGroupWith 0 (storeRowGroupWith 1 (storeRowGroupWith 2
        (storeRowGroupWith 3 (storeRowGroupWith 4 (storeRowGroupWith 5
        (storeRowGroupWith 6 (storeRowGroupWith 7 (storeRowGroupWith 8
        (storeRowGroupWith 9 (storeRowGroupWith 10 (storeRowGroupWith 11
        (storeRowGroupWith 12 (storeRowGroupWith 13 (storeRowGroupWith 14
          storeRowGroupLastStmt)))))))))))))))
        { waveView st w with hbm := hbmCur } _
      have hInv0 : StoreGroupInv bm bn kLoop ti tj cPtr A B w st.lds hbmCur
          (st.waves w).sgprs (st.waves w).agprs (st.waves w).vgprs 0 { waveView st w with hbm := hbmCur } :=
        ⟨rfl, rfl, rfl, hscc w, fun _ _ _ => rfl, hv24 w, fun _ _ => rfl, fun row _ h => by omega⟩
      refine storeRowGroup_wp (rowGrp := 0) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ hInv0 _ _ (fun _ _ h1 => ?_)
      refine storeRowGroup_wp (rowGrp := 1) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h1 _ _ (fun _ _ h2 => ?_)
      refine storeRowGroup_wp (rowGrp := 2) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h2 _ _ (fun _ _ h3 => ?_)
      refine storeRowGroup_wp (rowGrp := 3) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h3 _ _ (fun _ _ h4 => ?_)
      refine storeRowGroup_wp (rowGrp := 4) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h4 _ _ (fun _ _ h5 => ?_)
      refine storeRowGroup_wp (rowGrp := 5) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h5 _ _ (fun _ _ h6 => ?_)
      refine storeRowGroup_wp (rowGrp := 6) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h6 _ _ (fun _ _ h7 => ?_)
      refine storeRowGroup_wp (rowGrp := 7) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h7 _ _ (fun _ _ h8 => ?_)
      refine storeRowGroup_wp (rowGrp := 8) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h8 _ _ (fun _ _ h9 => ?_)
      refine storeRowGroup_wp (rowGrp := 9) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h9 _ _ (fun _ _ h10 => ?_)
      refine storeRowGroup_wp (rowGrp := 10) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h10 _ _ (fun _ _ h11 => ?_)
      refine storeRowGroup_wp (rowGrp := 11) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h11 _ _ (fun _ _ h12 => ?_)
      refine storeRowGroup_wp (rowGrp := 12) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h12 _ _ (fun _ _ h13 => ?_)
      refine storeRowGroup_wp (rowGrp := 13) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h13 _ _ (fun _ _ h14 => ?_)
      refine storeRowGroup_wp (rowGrp := 14) (by decide) hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hs17 w) (hAcc w) _ h14 _ _ (fun _ _ h15 => ?_)
      exact storeRowGroupLast_wp hti htj hDimC A B w st.lds hbmCur _ _ _ (hs8 w) (hs9 w) (hAcc w) _ h15
    refine roofBvWP_mono hChain (fun wsF hRes => ?_)
    rcases hRes with ⟨hLds, hSg, hAg, hScc, hVgNe, hV24, hFrame, hRows⟩
    refine ⟨hLds, hFrame, ?_, ?_⟩
    · refine BvWavePriv.ext_fields hSg ?_ hAg (hScc.trans (hscc w).symm)
      funext l r
      dsimp only [privOfWaveState, privOut]
      by_cases hr24 : r = 24
      · subst hr24; simp only [↓reduceIte]; exact hV24 l
      · simp only [hr24, ↓reduceIte]; exact hVgNe l r hr24
    · intro memAddr ⟨row, col, hEq⟩
      subst hEq
      exact hRows row col
  · constructor
    · intro row col
      have hwc := waveCTileAddrs64_of_cell (128 * bn) cPtr ti tj row col
      let w : Fin 8 := ⟨2 * (row.val / 32) + col.val / 64, by have := row.isLt; have := col.isLt; omega⟩
      have hMem := hIn w _ hwc.2
      dsimp only [hbmOut] at hMem
      have hc : tj * 128 + col.val < 128 * bn := by have := col.isLt; omega
      have hb : 4 * ((ti * 128 + row.val) * (128 * bn) + (tj * 128 + col.val)) < 2 ^ 32 := by
        have hm1 : (ti * 128 + row.val + 1) * (128 * bn) ≤ (128 * bm) * (128 * bn) :=
          Nat.mul_le_mul_right _ (by have := row.isLt; omega)
        rw [Nat.add_mul, Nat.one_mul] at hm1; omega
      exact hMem.trans (expectedCAtAddr_eq A B hc hb)
    · intro memAddr hNotTile
      dsimp only
      rw [hOut memAddr (fun w hInW => hNotTile (waveCTileAddrs64_subset hInW)), hHbm]

private theorem epilog_wg_wp {prog : Cdna3Program} {base exitId : Nat}
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64)
    (hti : ti < bm) (htj : tj < bn)
    (hDimC : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32)
    (hNlt : 128 * bn < 2 ^ 32) (hTi128 : 128 * ti < 2 ^ 32) (hTj128 : 128 * tj < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 128) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 128 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 128), k < 32 * (kLoop + 1) → B k (tj * 128 + c.val) < 256)
    (hAccPref : ∀ (t : Nat) (row col : Fin 128), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (stN : BvWorkgroupState 8 32)
    (hInvN : WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit kLoop stN)
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    RoofWgWP prog base exitId ppEpilog (setAllWavesScc stN false) (fun stF =>
      (∀ row col : Fin 128,
        stF.hbm (cCellAddr64 cPtr (128 * bn) (ti * 128 + row.val) (tj * 128 + col.val)) =
          natToF32Bits ((List.range (32 * (kLoop + 1))).foldl
            (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ cTileAddrs128 (128 * bn) cPtr ti tj memAddr →
        stF.hbm memAddr = hbmInit memAddr)) := by
  have hwInv : ∀ w : Fin 8, WaveHeaderInv bm bn kLoop ti tj aPtr bPtr cPtr A B w kLoop ((setAllWavesScc stN false).waves w) :=
    fun w => waveHeaderInv_setScc bm bn kLoop ti tj aPtr bPtr cPtr A B w kLoop (hInvN.waves_inv w) false
  have hscc0 : ∀ w : Fin 8, ((setAllWavesScc stN false).waves w).scc = false := fun _ => rfl
  roof_wg_split 5
  refine writeABStage_wg_wp 2 8 12 0 4096 (2 * kLoop) (ti := ti) (tj := tj) rfl (by decide) A B
    (fun w l => (hwInv w).v3 l) (fun w l d hd => (hwInv w).evenA l d hd) (fun w l d hd => (hwInv w).evenB l d hd)
    (Q := fun st₁ => RoofWgWP prog (base + compileStmtLen (splitSeqAt 5 ppEpilog).1) exitId (splitSeqAt 5 ppEpilog).2 st₁ _)
    (fun outLds0 hStage0 => ?_)
  roof_wg_split 24
  refine wmma2x4_wg_wp (st := { setAllWavesScc stN false with «lds» := outLds0 }) A B ti tj (2 * kLoop) 0 4096
    (fun r k => hA_val r (16 * (2 * kLoop) + k.val) (by omega))
    (fun k c => hB_val (16 * (2 * kLoop) + k.val) c (by omega))
    (fun row col => hAccPref (2 * kLoop) row col (by omega))
    hStage0
    (fun w l => (hwInv w).v4 l) (fun w l => (hwInv w).v5 l) (fun w l => (hwInv w).v6 l) (fun w l => (hwInv w).v7 l)
    (fun w ms ns l ele => (hwInv w).acc ms ns l ele)
    (fun st1 hh1 _ _ hs1 hframe1 hAcc1 => ?_)
  roof_wg_split 5
  refine writeABStage_wg_wp (st := st1) 0 16 20 8192 12288 (2 * kLoop + 1) (ti := ti) (tj := tj) rfl (by decide) A B
    (fun w l => by rw [hframe1 w l 3 (by decide)]; exact (hwInv w).v3 l)
    (fun w l d hd => by rw [hframe1 w l (16 + d) (by omega)]; exact (hwInv w).oddA l d hd)
    (fun w l d hd => by rw [hframe1 w l (20 + d) (by omega)]; exact (hwInv w).oddB l d hd)
    (Q := fun st₁ => RoofWgWP prog _ exitId (splitSeqAt 5 (splitSeqAt 24 (splitSeqAt 5 ppEpilog).2).2).2 st₁ _)
    (fun outLds1 hStage1 => ?_)
  roof_wg_split 24
  refine wmma2x4_wg_wp (st := { st1 with «lds» := outLds1 }) A B ti tj (2 * kLoop + 1) 8192 12288
    (fun r k => hA_val r (16 * (2 * kLoop + 1) + k.val) (by omega))
    (fun k c => hB_val (16 * (2 * kLoop + 1) + k.val) c (by omega))
    (fun row col => hAccPref (2 * kLoop + 1) row col (by omega))
    hStage1
    (fun w l => by rw [hframe1 w l 4 (by decide)]; exact (hwInv w).v4 l)
    (fun w l => by rw [hframe1 w l 5 (by decide)]; exact (hwInv w).v5 l)
    (fun w l => by rw [hframe1 w l 6 (by decide)]; exact (hwInv w).v6 l)
    (fun w l => by rw [hframe1 w l 7 (by decide)]; exact (hwInv w).v7 l)
    hAcc1
    (fun st2 hh2 _ _ hs2 hframe2 hAcc2 => ?_)
  roof_wg_split 13
  have heqS2 : ∀ w : Fin 8, (st2.waves w).sgprs = ((setAllWavesScc stN false).waves w).sgprs :=
    fun w => (hs2 w).1.trans (hs1 w).1
  refine epilog_c_addr_wg_wp (st := st2) bm bn kLoop ti tj cPtr hti htj hDimC hNlt hTi128 hTj128
    (fun w => by rw [heqS2 w]; exact (hwInv w).s8) (fun w => by rw [heqS2 w]; exact (hwInv w).s9)
    (fun w => by rw [heqS2 w]; exact (hwInv w).s11) (fun w => by rw [heqS2 w]; exact (hwInv w).s14)
    (fun w => by rw [heqS2 w]; exact (hwInv w).s15) (fun w => by rw [heqS2 w]; exact (hwInv w).s17)
    (fun w l => by rw [hframe2 w l 0 (by decide), hframe1 w l 0 (by decide)]; exact (hwInv w).v0 l)
    A B (fun w ms ns l ele => by simpa [show 16 * (2 * kLoop + 1 + 1) = 32 * (kLoop + 1) by omega] using hAcc2 w ms ns l ele)
    (fun st3 hh3 _ _ hs8' hs9' hs17' hscc3 hv24' hAcc3 => ?_)
  have heqS3 : ∀ w : Fin 8, (st3.waves w).scc = false := fun w =>
    (hscc3 w).trans ((hs2 w).2.trans ((hs1 w).2.trans (hscc0 w)))
  exact epilog_stores_wg_wp bm bn kLoop ti tj cPtr hti htj hDimC hs8' hs9' hs17' heqS3 hv24'
    A B hbmInit (hh3.trans (hh2.trans (hh1.trans hInvN.hbm_eq))) hAcc3

/--
**Parameterized Multi-Wave Industrial Double-Buffered IEEE-754 BF16→FP32 Machine-Code-to-HBM
Refinement (`IndustrialWmmaGemmRdna3`, `gfx1100`, 8× Wave32)**:
Executes the compiled 8-wave workgroup CFG (`BvWgExec`, **universal over every valid wave schedule**
`∀ sched, ValidWaveSchedule 8 sched` via `WorkgroupSem`) from AMDHSA initial workgroup state
`abiInitBvWorkgroupState` for arbitrary grid `(bm, bn)`, CTA `(ti, tj)` (`ti < bm, tj < bn`), and
depth `K = 32 * (kLoop + 1)` (`kLoop ≥ 0`), proving:
1. Bit-exact IEEE-754 FP32 output `C[ti*128 + row, tj*128 + col] = ∑_{k=0}^{K-1} A[...] * B[...]`
   across all `128×128 = 16,384` elements of CTA `(ti, tj)`'s tile;
2. Complete HBM frame preservation outside CTA `(ti, tj)`'s `128×128` C tile.
-/
theorem industrialWmmaGemm_rdna3_wg_refines_hbm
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
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    let K := 32 * (kLoop + 1)
    let M := 128 * bm
    let N := 128 * bn
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    let st₀ := abiInitBvWorkgroupState 8 32 IndustrialWmmaGemmRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec IndustrialWmmaGemmRdna3.compiled st₀ stF ∧
      (∀ row col : Fin 128,
        stF.hbm (cCellAddr64 cPtr N (ti * 128 + row.val) (tj * 128 + col.val)) =
          natToF32Bits ((List.range K).foldl
            (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ cTileAddrs128 N cPtr ti tj memAddr → stF.hbm memAddr = hbmInit memAddr) := by
  dsimp only
  have hDimA' : 2 * ((128 * bm) * (32 * (kLoop + 1))) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimA
  have hDimB' : 2 * ((128 * bn) * (32 * (kLoop + 1))) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimB
  have hDimC' : 4 * ((128 * bm) * (128 * bn)) < 2 ^ 32 := by rw [← Nat.mul_assoc]; exact hDimC
  have hKlt : 32 * (kLoop + 1) < 2 ^ 32 := by
    have : 32 * (kLoop + 1) ≤ 2 * (128 * bm) * (32 * (kLoop + 1)) :=
      Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hkLlt : kLoop < 2 ^ 32 := by omega
  have hNlt : 128 * bn < 2 ^ 32 := by
    have : 128 * bn ≤ 4 * (128 * bm) * (128 * bn) :=
      Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hN8 : 8 * (128 * bn) < 2 ^ 32 := by
    have : 8 * (128 * bn) ≤ 4 * ((128 * bm) * (128 * bn)) := by
      have hm2 : 2 ≤ 128 * bm := by omega
      have hmul := Nat.mul_le_mul_right (128 * bn) hm2
      omega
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
  have hProdA : ∀ (w : Fin 8) (l : Fin 32),
      (32 * (kLoop + 1)) * (ti * 128 + w.val * 16 + l.val % 16) < 2 ^ 31 := by
    intro w l
    have hw := w.isLt; have hl := l.isLt
    have hm1 : ti * 128 + w.val * 16 + l.val % 16 < 128 * bm := by omega
    have h1 : (32 * (kLoop + 1)) * (ti * 128 + w.val * 16 + l.val % 16) ≤ (32 * (kLoop + 1)) * (128 * bm) :=
      Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_comm (32 * (kLoop + 1)) (128 * bm)] at h1
    omega
  have hProdB : ∀ (w : Fin 8) (l : Fin 32),
      (32 * (kLoop + 1)) * (tj * 128 + w.val * 16 + l.val % 16) < 2 ^ 31 := by
    intro w l
    have hw := w.isLt; have hl := l.isLt
    have hm1 : tj * 128 + w.val * 16 + l.val % 16 < 128 * bn := by omega
    have h1 : (32 * (kLoop + 1)) * (tj * 128 + w.val * 16 + l.val % 16) ≤ (32 * (kLoop + 1)) * (128 * bn) :=
      Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_comm (32 * (kLoop + 1)) (128 * bn)] at h1
    omega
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
        have ih' := ih (baseSum + A (ti * 128 + row.val) (m + x) * B (m + x) (tj * 128 + col.val))
        omega
  have hAccPref : ∀ (t : Nat) (row col : Fin 128), t < 2 * (kLoop + 1) →
      (List.range (16 * t)).foldl
        (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0 +
      (List.finRange 16).foldl
        (fun s k => s + A (ti * 128 + row.val) (16 * t + k.val) * B (16 * t + k.val) (tj * 128 + col.val)) 0 < 2 ^ 24 := by
    intro t row col ht
    rw [range_foldl_step16 (fun k => A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) t]
    have hle := hAccSub (16 * (t + 1)) row col (by omega)
    exact Nat.lt_of_le_of_lt hle (hAcc row col)
  have hBoundA : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32 := by
    intro w kTile l hkT
    have hw := w.isLt; have hl := l.isLt
    have hm1 : ti * 128 + w.val * 16 + l.val % 16 + 1 ≤ 128 * bm := by omega
    have hmul : (ti * 128 + w.val * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) ≤ (128 * bm) * (32 * (kLoop + 1)) :=
      Nat.mul_le_mul_right _ hm1
    have hstep : (ti * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1)) + 32 * (kLoop + 1) =
        (ti * 128 + w.val * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) := by
      simp only [Nat.add_mul, Nat.one_mul]
    omega
  have hBoundB : ∀ (w : Fin 8) (kTile : Nat) (l : Fin 32), kTile ≤ 2 * kLoop + 1 →
      2 * ((tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1))) + 16 * (l.val / 16) + 32 * kTile < 2 ^ 32 := by
    intro w kTile l hkT
    have hw := w.isLt; have hl := l.isLt
    have hm1 : tj * 128 + w.val * 16 + l.val % 16 + 1 ≤ 128 * bn := by omega
    have hmul : (tj * 128 + w.val * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) ≤ (128 * bn) * (32 * (kLoop + 1)) :=
      Nat.mul_le_mul_right _ hm1
    have hstep : (tj * 128 + w.val * 16 + l.val % 16) * (32 * (kLoop + 1)) + 32 * (kLoop + 1) =
        (tj * 128 + w.val * 16 + l.val % 16 + 1) * (32 * (kLoop + 1)) := by
      simp only [Nat.add_mul, Nat.one_mul]
    omega
  roof_wg_exec
  change RoofWgWP _ _ _ (.pingPong _ 20 13 _ ppProlog ppPhase0 ppPhase1 ppEpilog) _ _
  roof_wg_pingpong (WgPingPongInv bm bn kLoop ti tj aPtr bPtr cPtr A B hbmInit), kLoop
  · exact prolog_wg_wp bm bn kLoop ti tj aPtr bPtr cPtr wgZ hKlt hN8 hTi128 hTj128
      hProdA hProdB hBoundA hBoundB A B hbmInit hA_mem hB_mem
  · intro i hi st hInv
    refine ⟨fun w => by
      rw [(hInv.waves_inv w).s20, (hInv.waves_inv w).s13, BitVec.lt_def,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt hkLlt]
      exact hi, ?_⟩
    exact roofWgWP_mono (phase0_wg_wp bm bn kLoop ti tj i hi aPtr bPtr cPtr hBoundA hBoundB A B
      hA_val hB_val hAccPref hbmInit hA_mem hB_mem st hInv)
      (fun stM hMid => phase1_wg_wp bm bn kLoop ti tj i hi hkLlt aPtr bPtr cPtr hBoundA hBoundB A B
        hA_val hB_val hAccPref hbmInit hA_mem hB_mem stM hMid)
  · intro st hDone w
    rw [(hDone.waves_inv w).s20, (hDone.waves_inv w).s13, BitVec.lt_def]
    omega
  · intro stN hInvN
    exact epilog_wg_wp bm bn kLoop ti tj aPtr bPtr cPtr hti htj hDimC' hNlt hTi128 hTj128
      A B hA_val hB_val hAccPref hbmInit stN hInvN

/-- Proof-carrying `VerifiedKernel` record consumed by `oplean_emit` and `Tests`. -/
def verified : VerifiedKernel where
  kernel := IndustrialWmmaGemmRdna3.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  abiProof := abi_valid
  minWaves := 12
  realizeProof := realizable_12waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := _
  specProof := @industrialWmmaGemm_rdna3_wg_refines_hbm

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiled` CFG is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

omit [OpLean.Lang.HwFp] in
/-- Machine-checked corollary: `verified.compiledOptimized` (after verified fallthrough
elision) is hazard-free (`CfgSafe`) and semantically equivalent to `verified.compiled`. -/
theorem compiledOptimized_cfgSafe : CfgSafe verified.compiledOptimized.toSbCfg :=
  verified.compiledOptimized_cfgSafe

/-- Machine-checked end-to-end refinement on the fallthrough-elided binary `verified.compiledOptimized`. -/
theorem industrialWmmaGemm_rdna3_opt_wg_refines_hbm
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
    (hW : WmmaIntExact HwFp.wmmaDot := by assumption) :
    let K := 32 * (kLoop + 1)
    let M := 128 * bm
    let N := 128 * bn
    let ka := mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    let st₀ := abiInitBvWorkgroupState 8 32 IndustrialWmmaGemmRdna3.kernel.abi hbmInit ka
      (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ
    ∃ stF : BvWorkgroupState 8 32,
      BvWgFallthroughExec verified.compiledOptimized st₀ stF ∧
      (∀ row col : Fin 128,
        stF.hbm (cCellAddr64 cPtr N (ti * 128 + row.val) (tj * 128 + col.val)) =
          natToF32Bits ((List.range K).foldl
            (fun s k => s + A (ti * 128 + row.val) k * B k (tj * 128 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64, ¬ cTileAddrs128 N cPtr ti tj memAddr → stF.hbm memAddr = hbmInit memAddr) := by
  obtain ⟨stF, hexec, hres, hframe⟩ :=
    industrialWmmaGemm_rdna3_wg_refines_hbm bm bn kLoop ti tj aPtr bPtr cPtr wgZ
      _hbm_pos _hbn_pos hti htj hDimA hDimB hDimC A B hA_val hB_val hAcc hbmInit hA_mem hB_mem
  exact ⟨stF, (verified.compiledOptimized_bvWgExec_iff _ stF).mp hexec, hres, hframe⟩

end IndustrialWmmaGemmRdna3

end OpLean.Examples
