# RoofLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report

- **Corpus directory**: `tests/corpus/aiter_gfx942`
- **ISA ground truth**: Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, 1,150 instructions, 32 encodings)

## Executive Summary

| Metric | Count |
|---|---:|
| Total kernels audited | 5 |
| 100% instruction decode | 5 |
| Incomplete decode (`< 100%`) | 0 |
| Live Lean 4 kernel `PROVED` (`Eq.refl true`, zero `sorry` / `native_decide`) | 4 |
| Zero-TCB `BinaryLifters` `.text` -> CFG equivalence verified | 5 |
| Zero-TCB `binary_hardware_certified` (`Cfg*Safe ∧ CfgNopSafe`) | 0 |
| `CfgSafe` (full register + LDS barrier safety) | 2 |
| `CfgRegSafe` (unconditional reg RAW/WAW safety) | 4 |
| `CfgNopSafe` (CDNA3 synchronous `s_nop` wait-state safety) | 0 |
| Register hazard `FAIL` kernels | 1 |
| Register hazard `FAIL` kernels with 100% verified `FailWitness` (`¬ CfgRegSafe`) | 1 |
| Synchronous `s_nop` hazard kernels (`nop_hazard_count > 0`) | 5 |
| Decode / parse `ERROR` kernels | 0 |
| Register spills (`scratch_bytes > 0` or `scratch_*`) | 0 |
| Kernels with `DEAD`/`RELAXABLE_WAITCNT` candidates | 2 |
| Total `DEAD_WAITCNT` candidates | 0 |
| Total `RELAXABLE_WAITCNT` candidates | 16 |
| LDS alignment / bank-conflict failures | 0 |
| Occupancy gaps (`used_waves > elf_waves`, `LDS < 64KB`) | 0 |

## Summary Table

| Kernel File | Decode | Instrs | Blocks (Loops) | ELF Regs (V/A/S) | Used Regs (V/A/S) | Occ (ELF / Used) | Scratch | CFG Proof | Waitcnt Opts | LDS Widths (b32/b64/b128/DMA) | Verdict (Lean s) |
|---|---:|---:|---:|---|---|---|---:|---|---|---|---:|
| `all_reduce.co` | 100.0% | 763 | 97 (4) | 512/0/96 | 97/0/95 | 1 / 4 | 0B | `CfgSafe` | 0 dead, 8 relax | 0/0/0 (DMA:0) | `PROVED (2.7s)` |
| `allreduce_rmsnorm_N8192.co` | 100.0% | 1437 | 108 (4) | 512/0/96 | 236/0/95 | 1 / 2 | 0B | `CfgSafe` | 0 dead, 8 relax | 35/0/0 (DMA:1) | `PROVED (4.6s)` |
| `bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co` | 100.0% | 1159 | 55 (2) | 256/256/112 | 44/56/58 | 1 / 4 | 0B | `CfgRegSafe` | 0 dead, 0 relax | 24/4/56 (DMA:60) | `PROVED (2.4s)` |
| `flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` | 100.0% | 1375 | 29 (1) | 256/256/93 | 256/192/87 | 1 / 1 | 0B | `CfgRegSafe` | 0 dead, 0 relax | 0/0/48 (DMA:64) | `PROVED (3.5s)` |
| `fwd_hd128_bf16_causal_rtz.co` | 100.0% | 2486 | 68 (3) | 256/0/96 | 236/0/97 | 2 / 2 | 0B | `NONE` | 0 dead, 0 relax | 0/140/64 (DMA:60) | `FAIL` |

## Detailed Findings per Kernel

### `all_reduce.co` (`allreduce_kernel_func`)
- **Decoded**: 763/763 (100.00%), blocks=97, loop_headers=[6, 8, 54, 56], back_edges=[(90, 54), (57, 56), (50, 6), (9, 8)]
- **Resources**: ELF `(VGPR=512, AGPR=0, SGPR=96)` -> `1` waves/SIMD; live binary footprint `(VGPR=97, AGPR=0, SGPR=95)` -> `4` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `PROVED` (`CfgSafe`), reg_hazards=0, lds_order_hazards=0
- **Dead / Relaxable `s_waitcnt` candidates (8)**:
  - `RELAXABLE_WAITCNT` at block 0 `0x20b0`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` (in-flight vm=0, lgkm=14)
  - `RELAXABLE_WAITCNT` at block 53 `0x2af8`: `s_waitcnt vmcnt(7)` -> `s_waitcnt nop` (in-flight vm=8, lgkm=0)
  - `RELAXABLE_WAITCNT` at block 53 `0x2b08`: `s_waitcnt vmcnt(6)` -> `s_waitcnt nop` (in-flight vm=7, lgkm=1)
  - `RELAXABLE_WAITCNT` at block 53 `0x2b18`: `s_waitcnt vmcnt(5)` -> `s_waitcnt nop` (in-flight vm=6, lgkm=2)
  - `RELAXABLE_WAITCNT` at block 53 `0x2b28`: `s_waitcnt vmcnt(4)` -> `s_waitcnt nop` (in-flight vm=5, lgkm=3)
  - `RELAXABLE_WAITCNT` at block 53 `0x2b38`: `s_waitcnt vmcnt(3)` -> `s_waitcnt nop` (in-flight vm=4, lgkm=4)
  - `RELAXABLE_WAITCNT` at block 53 `0x2b48`: `s_waitcnt vmcnt(2)` -> `s_waitcnt nop` (in-flight vm=3, lgkm=5)
  - `RELAXABLE_WAITCNT` at block 53 `0x2b58`: `s_waitcnt vmcnt(1)` -> `s_waitcnt nop` (in-flight vm=2, lgkm=6)
- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), which allows ELF metadata to reserve full 512 vector regs despite lower live register usage.

### `allreduce_rmsnorm_N8192.co` (`allreduce_rmsnorm_N8192_kernel`)
- **Decoded**: 1437/1437 (100.00%), blocks=108, loop_headers=[6, 8, 65, 67], back_edges=[(101, 65), (68, 67), (50, 6), (9, 8)]
- **Resources**: ELF `(VGPR=512, AGPR=0, SGPR=96)` -> `1` waves/SIMD; live binary footprint `(VGPR=236, AGPR=0, SGPR=95)` -> `2` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `PROVED` (`CfgSafe`), reg_hazards=0, lds_order_hazards=0
- **Dead / Relaxable `s_waitcnt` candidates (8)**:
  - `RELAXABLE_WAITCNT` at block 0 `0x24d8`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(1)` (in-flight vm=0, lgkm=16)
  - `RELAXABLE_WAITCNT` at block 64 `0x4354`: `s_waitcnt vmcnt(7)` -> `s_waitcnt nop` (in-flight vm=64, lgkm=0)
  - `RELAXABLE_WAITCNT` at block 64 `0x4364`: `s_waitcnt vmcnt(6)` -> `s_waitcnt nop` (in-flight vm=7, lgkm=1)
  - `RELAXABLE_WAITCNT` at block 64 `0x4374`: `s_waitcnt vmcnt(5)` -> `s_waitcnt nop` (in-flight vm=6, lgkm=2)
  - `RELAXABLE_WAITCNT` at block 64 `0x4384`: `s_waitcnt vmcnt(4)` -> `s_waitcnt nop` (in-flight vm=5, lgkm=3)
  - `RELAXABLE_WAITCNT` at block 64 `0x4394`: `s_waitcnt vmcnt(3)` -> `s_waitcnt nop` (in-flight vm=4, lgkm=4)
  - `RELAXABLE_WAITCNT` at block 64 `0x43a4`: `s_waitcnt vmcnt(2)` -> `s_waitcnt nop` (in-flight vm=3, lgkm=5)
  - `RELAXABLE_WAITCNT` at block 64 `0x43b4`: `s_waitcnt vmcnt(1)` -> `s_waitcnt nop` (in-flight vm=2, lgkm=6)
- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), which allows ELF metadata to reserve full 512 vector regs despite lower live register usage.

### `bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co` (`_ZN5aiter42bf16gemm_fp32bf16_tn_32x64_bshuffle_splitkE`)
- **Decoded**: 1159/1159 (100.00%), blocks=55, loop_headers=[11, 18], back_edges=[(24, 18), (17, 11)]
- **Resources**: ELF `(VGPR=256, AGPR=256, SGPR=112)` -> `1` waves/SIMD; live binary footprint `(VGPR=44, AGPR=56, SGPR=58)` -> `4` waves/SIMD potential; LDS=65536B, scratch=0B
- **Scoreboard Certification**: `PROVED` (`CfgRegSafe`), reg_hazards=0, lds_order_hazards=65
- **Dead / Relaxable `s_waitcnt` candidates**: 0
- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), which allows ELF metadata to reserve full 512 vector regs despite lower live register usage.
- **Note on `CfgRegSafe` vs `CfgSafe`**: ping-pong DMA/LDS overlap (`AMDGPU_BARRIER_LDS_HAZARD` at `0x2f9c`); register RAW/WAW safety (`CfgRegSafe`) holds unconditionally across all blocks and loop back-edges.

### `flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` (`flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32`)
- **Decoded**: 1375/1375 (100.00%), blocks=29, loop_headers=[6], back_edges=[(18, 6)]
- **Resources**: ELF `(VGPR=256, AGPR=256, SGPR=93)` -> `1` waves/SIMD; live binary footprint `(VGPR=256, AGPR=192, SGPR=87)` -> `1` waves/SIMD potential; LDS=65536B, scratch=0B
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
  - `AMDGPU_WAITCNT_HAZARD` (0x6204): Hazard at block 53 (BB_36_61fc) 0x6204 `v_perm_b32`: pending [v229, v228] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 33, 34, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x620c): Hazard at block 53 (BB_36_61fc) 0x620c `v_perm_b32`: pending [v229, v228] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 33, 34, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x6214): Hazard at block 53 (BB_36_61fc) 0x6214 `v_perm_b32`: pending [v231, v230] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 33, 34, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x621c): Hazard at block 53 (BB_36_61fc) 0x621c `v_perm_b32`: pending [v231, v230] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 33, 34, 52, 53].
  - `AMDGPU_WAITCNT_HAZARD` (0x64d4): Hazard at block 56 (label_0C73) 0x64d4 `v_perm_b32`: pending [v225, v224] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 52, 56].
  - `AMDGPU_WAITCNT_HAZARD` (0x64dc): Hazard at block 56 (label_0C73) 0x64dc `v_perm_b32`: pending [v225, v224] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 52, 56].
  - `AMDGPU_WAITCNT_HAZARD` (0x64e4): Hazard at block 56 (label_0C73) 0x64e4 `v_perm_b32`: pending [v227, v226] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 52, 56].
  - `AMDGPU_WAITCNT_HAZARD` (0x64ec): Hazard at block 56 (label_0C73) 0x64ec `v_perm_b32`: pending [v227, v226] via path [0, 4, 5, 6, 7, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 52, 56].
