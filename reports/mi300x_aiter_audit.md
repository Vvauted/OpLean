# RoofLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report

- **Corpus directory**: `/home/vvauted/rooflean/tests/corpus/aiter_gfx942`
- **ISA ground truth**: Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, 1,150 instructions, 32 encodings)

## Summary Table

| Kernel File | Decode | Instrs | Blocks (Loops) | ELF Regs (V/A/S) | Used Regs (V/A/S) | Occ (ELF / Used) | Scratch | CFG Proof | Waitcnt Opts | LDS Widths (b32/b64/b128/DMA) | Verdict (Lean s) |
|---|---:|---:|---:|---|---|---|---:|---|---|---|---:|
| `all_reduce.co` | 100.0% | 763 | 97 (4) | 512/0/96 | 97/0/95 | 1 / 4 | 0B | `NONE` | 0 dead, 0 relax | 0/0/0 (DMA:0) | `FAIL` |
| `allreduce_rmsnorm_N8192.co` | 100.0% | 1437 | 108 (4) | 512/0/96 | 236/0/95 | 1 / 2 | 0B | `NONE` | 0 dead, 0 relax | 35/0/0 (DMA:1) | `FAIL` |
| `bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co` | 100.0% | 1159 | 55 (2) | 256/256/112 | 44/56/69 | 1 / 4 | 0B | `CfgRegSafe` | 0 dead, 0 relax | 24/4/56 (DMA:60) | `PROVED (9.1s)` |
| `flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` | 100.0% | 1375 | 29 (1) | 256/256/93 | 256/192/97 | 1 / 1 | 0B | `CfgRegSafe` | 0 dead, 0 relax | 0/0/48 (DMA:64) | `PROVED (17.8s)` |
| `fwd_hd128_bf16_causal_rtz.co` | 100.0% | 2486 | 68 (3) | 256/0/96 | 236/0/97 | 2 / 2 | 0B | `NONE` | 0 dead, 0 relax | 0/140/64 (DMA:60) | `FAIL` |

## Detailed Findings per Kernel

### `all_reduce.co` (`allreduce_kernel_func`)
- **Decoded**: 763/763 (100.00%), blocks=97, loop_headers=[6, 8, 54, 56], back_edges=[(90, 54), (57, 56), (50, 6), (9, 8)]
- **Resources**: ELF `(VGPR=512, AGPR=0, SGPR=96)` -> `1` waves/SIMD; live binary footprint `(VGPR=97, AGPR=0, SGPR=95)` -> `4` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `FAIL` (`FAIL`), reg_hazards=8, lds_order_hazards=0
- **Dead / Relaxable `s_waitcnt` candidates**: 0
- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), which allows ELF metadata to reserve full 512 vector regs despite lower live register usage.
- **Diagnostic Note**: Flagged hazards stem from path-insensitive joins across spin-poll / split-buffer conditional branches (e.g. merged `vmcnt` queues from asymmetric predecessor branches) requiring path-sensitive scalar predicates to refine.
- **Static / Hazard Issues**:
  - `AMDGPU_WAITCNT_HAZARD` (0x2630): Hazard at block 28 (BB_25_262c) 0x2630 `buffer_load_dwordx4`: pending [v8, v9, v10, v11] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27, 28].
  - `AMDGPU_WAITCNT_HAZARD` (0x2658): Hazard at block 31 (BB_28_2654) 0x2658 `buffer_load_dwordx4`: pending [v12, v13, v14, v15] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 30, 31].
  - `AMDGPU_WAITCNT_HAZARD` (0x2680): Hazard at block 34 (BB_31_267c) 0x2680 `buffer_load_dwordx4`: pending [v16, v17, v18, v19] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 32, 33, 34].
  - `AMDGPU_WAITCNT_HAZARD` (0x26a8): Hazard at block 37 (BB_34_26a4) 0x26a8 `buffer_load_dwordx4`: pending [v20, v21, v22, v23] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 32, 35, 36, 37].
  - `AMDGPU_WAITCNT_HAZARD` (0x26d0): Hazard at block 40 (BB_37_26cc) 0x26d0 `buffer_load_dwordx4`: pending [v24, v25, v26, v27] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 32, 35, 38, 39, 40].
  - `AMDGPU_WAITCNT_HAZARD` (0x26f8): Hazard at block 43 (BB_40_26f4) 0x26f8 `buffer_load_dwordx4`: pending [v28, v29, v30, v31] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 32, 35, 38, 41, 42, 43].
  - `AMDGPU_WAITCNT_HAZARD` (0x2720): Hazard at block 46 (BB_43_271c) 0x2720 `buffer_load_dwordx4`: pending [v32, v33, v34, v35] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 32, 35, 38, 41, 44, 45, 46].
  - `AMDGPU_WAITCNT_HAZARD` (0x2748): Hazard at block 49 (BB_46_2744) 0x2748 `buffer_load_dwordx4`: pending [v36, v37, v38, v39] via path [0, 1, 2, 3, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 32, 35, 38, 41, 44, 47, 48, 49].

### `allreduce_rmsnorm_N8192.co` (`allreduce_rmsnorm_N8192_kernel`)
- **Decoded**: 1437/1437 (100.00%), blocks=108, loop_headers=[6, 8, 65, 67], back_edges=[(101, 65), (68, 67), (50, 6), (9, 8)]
- **Resources**: ELF `(VGPR=512, AGPR=0, SGPR=96)` -> `1` waves/SIMD; live binary footprint `(VGPR=236, AGPR=0, SGPR=95)` -> `2` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `FAIL` (`FAIL`), reg_hazards=32, lds_order_hazards=0
- **Dead / Relaxable `s_waitcnt` candidates**: 0
- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), which allows ELF metadata to reserve full 512 vector regs despite lower live register usage.
- **Diagnostic Note**: Flagged hazards stem from path-insensitive joins across spin-poll / split-buffer conditional branches (e.g. merged `vmcnt` queues from asymmetric predecessor branches) requiring path-sensitive scalar predicates to refine.
- **Static / Hazard Issues**:
  - `AMDGPU_WAITCNT_HAZARD` (0x2aa4): Hazard at block 28 (BB_26_2aa0) 0x2aa4 `buffer_load_dwordx4`: pending [v36, v37, v38, v39] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27, 28].
  - `AMDGPU_WAITCNT_HAZARD` (0x2aac): Hazard at block 28 (BB_26_2aa0) 0x2aac `buffer_load_dwordx4`: pending [v40, v41, v42, v43] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27, 28].
  - `AMDGPU_WAITCNT_HAZARD` (0x2ab4): Hazard at block 28 (BB_26_2aa0) 0x2ab4 `buffer_load_dwordx4`: pending [v44, v45, v46, v47] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27, 28].
  - `AMDGPU_WAITCNT_HAZARD` (0x2abc): Hazard at block 28 (BB_26_2aa0) 0x2abc `buffer_load_dwordx4`: pending [v48, v49, v50, v51] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27, 28].
  - `AMDGPU_WAITCNT_HAZARD` (0x2ae4): Hazard at block 31 (BB_29_2ae0) 0x2ae4 `buffer_load_dwordx4`: pending [v52, v53, v54, v55] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 30, 31].
  - `AMDGPU_WAITCNT_HAZARD` (0x2aec): Hazard at block 31 (BB_29_2ae0) 0x2aec `buffer_load_dwordx4`: pending [v56, v57, v58, v59] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 30, 31].
  - `AMDGPU_WAITCNT_HAZARD` (0x2af4): Hazard at block 31 (BB_29_2ae0) 0x2af4 `buffer_load_dwordx4`: pending [v60, v61, v62, v63] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 30, 31].
  - `AMDGPU_WAITCNT_HAZARD` (0x2afc): Hazard at block 31 (BB_29_2ae0) 0x2afc `buffer_load_dwordx4`: pending [v64, v65, v66, v67] via path [0, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 30, 31].

### `bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co` (`_ZN5aiter42bf16gemm_fp32bf16_tn_32x64_bshuffle_splitkE`)
- **Decoded**: 1159/1159 (100.00%), blocks=55, loop_headers=[11, 18], back_edges=[(24, 18), (17, 11)]
- **Resources**: ELF `(VGPR=256, AGPR=256, SGPR=112)` -> `1` waves/SIMD; live binary footprint `(VGPR=44, AGPR=56, SGPR=69)` -> `4` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `PROVED` (`CfgRegSafe`), reg_hazards=0, lds_order_hazards=65
- **Dead / Relaxable `s_waitcnt` candidates**: 0
- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), which allows ELF metadata to reserve full 512 vector regs despite lower live register usage.
- **Note on `CfgRegSafe` vs `CfgSafe`**: ping-pong DMA/LDS overlap (`AMDGPU_BARRIER_LDS_HAZARD` at `0x2f9c`); register RAW/WAW safety (`CfgRegSafe`) holds unconditionally across all blocks and loop back-edges.

### `flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` (`flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32`)
- **Decoded**: 1375/1375 (100.00%), blocks=29, loop_headers=[6], back_edges=[(18, 6)]
- **Resources**: ELF `(VGPR=256, AGPR=256, SGPR=93)` -> `1` waves/SIMD; live binary footprint `(VGPR=256, AGPR=192, SGPR=97)` -> `1` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `PROVED` (`CfgRegSafe`), reg_hazards=0, lds_order_hazards=47
- **Dead / Relaxable `s_waitcnt` candidates**: 0
- **Note on `CfgRegSafe` vs `CfgSafe`**: ping-pong DMA/LDS overlap (`AMDGPU_BARRIER_LDS_HAZARD` at `0x2070`); register RAW/WAW safety (`CfgRegSafe`) holds unconditionally across all blocks and loop back-edges.

### `fwd_hd128_bf16_causal_rtz.co` (`_ZN5aiter30fmha_fwd_hd128_bf16_causal_rtzE`)
- **Decoded**: 2486/2486 (100.00%), blocks=68, loop_headers=[6, 21, 37], back_edges=[(66, 6), (51, 37), (35, 21)]
- **Resources**: ELF `(VGPR=256, AGPR=0, SGPR=96)` -> `2` waves/SIMD; live binary footprint `(VGPR=236, AGPR=0, SGPR=97)` -> `2` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `FAIL` (`FAIL`), reg_hazards=8, lds_order_hazards=163
- **Dead / Relaxable `s_waitcnt` candidates**: 0
- **Diagnostic Note**: Flagged hazards stem from path-insensitive joins across spin-poll / split-buffer conditional branches (e.g. merged `vmcnt` queues from asymmetric predecessor branches) requiring path-sensitive scalar predicates to refine.
- **Static / Hazard Issues**:
  - `AMDGPU_WAITCNT_HAZARD` (0x6204): Hazard at block 53 (BB_36_61fc) 0x6204 `v_perm_b32`: pending [v229, v228] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x620c): Hazard at block 53 (BB_36_61fc) 0x620c `v_perm_b32`: pending [v229, v228] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x6214): Hazard at block 53 (BB_36_61fc) 0x6214 `v_perm_b32`: pending [v231, v230] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x621c): Hazard at block 53 (BB_36_61fc) 0x621c `v_perm_b32`: pending [v231, v230] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x64d4): Hazard at block 56 (label_0C73) 0x64d4 `v_perm_b32`: pending [v225, v224] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 56].
  - `AMDGPU_WAITCNT_HAZARD` (0x64dc): Hazard at block 56 (label_0C73) 0x64dc `v_perm_b32`: pending [v225, v224] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 56].
  - `AMDGPU_WAITCNT_HAZARD` (0x64e4): Hazard at block 56 (label_0C73) 0x64e4 `v_perm_b32`: pending [v227, v226] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 56].
  - `AMDGPU_WAITCNT_HAZARD` (0x64ec): Hazard at block 56 (label_0C73) 0x64ec `v_perm_b32`: pending [v227, v226] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 52, 56].
