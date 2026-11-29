# OpLean AMD CDNA4 (`gfx950` / MI350X) Production Corpus Audit Report

- **Corpus directory**: `hsa/gfx950`
- **ISA ground truth**: Official GPUOpen AMD CDNA 4 XML (`amdgpu_isa_cdna4.xml`, release `2026-08-04`, including 128-bit `ENC_VOP3PX2` scaled MFMAs & `gfx950` `+1` XDL wait states)

## Executive Summary

| Metric | Count |
|---|---:|
| Total kernels audited | 1747 |
| 100% instruction decode | 1747 |
| Incomplete decode (`< 100%`) | 0 |
| Live Lean 4 kernel `PROVED` (`Eq.refl true`, zero `sorry` / `native_decide`) | 1095 |
| Zero-TCB `BinaryLifters` `.text` -> CFG equivalence verified | 1176 |
| Zero-TCB `binary_hardware_certified` (`Cfg*Safe ∧ CfgNopSafe`) | 0 |
| `CfgSafe` (full register + LDS barrier safety) | 615 |
| `CfgRegSafe` (unconditional reg RAW/WAW safety) | 1109 |
| `CfgNopSafe` (CDNA4 (`gfx950`) synchronous `s_nop` wait-state safety) | 109 |
| Register hazard `FAIL` kernels | 638 |
| Register hazard `FAIL` kernels with 100% verified `FailWitness` (`¬ CfgRegSafe`) | 638 |
| Register hazard `FAIL` kernels certified scalar-infeasible (unconditional / nonneg-kernarg) | 15 / 21 |
| Synchronous `s_nop` hazard kernels (`nop_hazard_count > 0`) | 1638 |
| Decode / parse `ERROR` kernels | 0 |
| Register spills (`scratch_bytes > 0` or `scratch_*`) | 0 |
| Kernels with `DEAD`/`RELAXABLE_WAITCNT` candidates | 1344 |
| Total `DEAD_WAITCNT` candidates | 8662 |
| Total `RELAXABLE_WAITCNT` candidates | 7815 |
| LDS alignment / bank-conflict failures | 0 |
| Occupancy gaps (`used_waves > elf_waves`, `LDS < 64KB`) | 61 |

## Breakdown by Operator Family

| Operator Family | Total | `PROVED` | `CfgRegSafe` (`CfgSafe`) | `CfgNopSafe` (`s_nop` Haz) | `FAIL` | `ERROR` | Spills | Waitcnt Opts (Kernels/Items) | LDS Fails |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fmoe` | 894 | 598 | 598 (486) | 0 (894) | 296 | 0 | 0 | 774 (9102) | 0 |
| `fmoe_2stages` | 182 | 182 | 182 (0) | 0 (182) | 0 | 0 | 0 | 128 (128) | 0 |
| `fmha_v3_bwd` | 139 | 139 | 139 (29) | 57 (82) | 0 | 0 | 0 | 78 (462) | 0 |
| `mla` | 91 | 7 | 7 (2) | 0 (91) | 84 | 0 | 0 | 91 (3043) | 0 |
| `pa` | 91 | 40 | 40 (40) | 18 (73) | 51 | 0 | 0 | 66 (1160) | 0 |
| `fmha_v4_fwd` | 56 | 16 | 30 (0) | 0 (56) | 40 | 0 | 0 | 49 (1903) | 0 |
| `f6gemm` | 45 | 5 | 5 (0) | 0 (45) | 40 | 0 | 0 | 30 (60) | 0 |
| `f6f4gemm` | 39 | 0 | 0 (0) | 0 (39) | 39 | 0 | 0 | 25 (50) | 0 |
| `f4gemm` | 36 | 0 | 0 (0) | 0 (36) | 36 | 0 | 0 | 1 (14) | 0 |
| `f4f6gemm` | 30 | 0 | 0 (0) | 0 (30) | 30 | 0 | 0 | 24 (48) | 0 |
| `bf16gemm` | 24 | 24 | 24 (0) | 0 (24) | 0 | 0 | 0 | 7 (133) | 0 |
| `mla_opus` | 24 | 6 | 6 (0) | 0 (24) | 18 | 0 | 0 | 19 (52) | 0 |
| `topksoftmax` | 24 | 24 | 24 (24) | 0 (24) | 0 | 0 | 0 | 0 (0) | 0 |
| `fmha_v3_fwd` | 20 | 4 | 4 (2) | 2 (18) | 16 | 0 | 0 | 14 (126) | 0 |
| `a16w8gemm` | 16 | 16 | 16 (16) | 16 (0) | 0 | 0 | 0 | 16 (32) | 0 |
| `reduce` | 16 | 16 | 16 (16) | 16 (0) | 0 | 0 | 0 | 16 (104) | 0 |
| `i8gemm` | 8 | 8 | 8 (0) | 0 (8) | 0 | 0 | 0 | 0 (0) | 0 |
| `fp8gemm_blockscale` | 6 | 6 | 6 (0) | 0 (6) | 0 | 0 | 0 | 0 (0) | 0 |
| `(root)` | 4 | 4 | 4 (0) | 0 (4) | 0 | 0 | 0 | 4 (20) | 0 |
| `mla_v4` | 2 | 0 | 0 (0) | 0 (2) | 2 | 0 | 0 | 2 (40) | 0 |

## Top `s_waitcnt` Optimization Candidates (showing up to 50 of 1344)

| Kernel File | CFG Proof | Dead | Relax | First Finding |
|---|---|---:|---:|---|
| `fmha_v4_fwd/fwd_hd128_fp8_sol_256x128.co` | `NONE` | 69 | 10 | `DEAD_WAITCNT` blk 3 `0x1798`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen40_msk1_ps.co` | `CfgSafe` | 0 | 75 | `RELAXABLE_WAITCNT` blk 0 `0x2988`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen48_msk1_ps.co` | `CfgSafe` | 0 | 75 | `RELAXABLE_WAITCNT` blk 0 `0x2954`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v4_fwd/fwd_hd128_mxfp8_sol_256x128.co` | `NONE` | 49 | 17 | `DEAD_WAITCNT` blk 3 `0x1790`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `bf16gemm/bf16gemm_bf16_tn_256x256.co` | `CfgRegSafe` | 0 | 64 | `RELAXABLE_WAITCNT` blk 33 `0x553c`: `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)` -> `s_waitcnt expcnt(0) lgkmcnt(0)` |
| `bf16gemm/bf16gemm_bf16_tn_256x256_bpreshuffle.co` | `CfgRegSafe` | 0 | 64 | `RELAXABLE_WAITCNT` blk 33 `0x52d4`: `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)` -> `s_waitcnt expcnt(0) lgkmcnt(0)` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen40_msk1_ps.co` | `CfgSafe` | 24 | 38 | `RELAXABLE_WAITCNT` blk 13 `0x3568`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen48_msk1_ps.co` | `CfgSafe` | 24 | 38 | `RELAXABLE_WAITCNT` blk 13 `0x3520`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/fwd_hd128_i8fp8_sol_256x128.co` | `NONE` | 51 | 5 | `DEAD_WAITCNT` blk 3 `0x1794`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_pf2_16x256.co` | `CfgSafe` | 11 | 43 | `RELAXABLE_WAITCNT` blk 0 `0x3008`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_pf2_16x256.co` | `CfgSafe` | 11 | 43 | `RELAXABLE_WAITCNT` blk 0 `0x3008`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmha_v4_fwd/fwd_hd128_f8f6_fp6p_sparse_64x64.co` | `NONE` | 23 | 27 | `RELAXABLE_WAITCNT` blk 1 `0x17a0`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(1)` |
| `fmha_v4_fwd/fwd_hd128_fp8_sparse_64x64.co` | `NONE` | 23 | 26 | `DEAD_WAITCNT` blk 1 `0x1790`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `fmha_v4_fwd/fwd_hd128_i8fp8_sparse_64x64.co` | `NONE` | 23 | 26 | `DEAD_WAITCNT` blk 1 `0x1790`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `fmha_v4_fwd/fwd_hd128_bf16_sol_64x64.co` | `CfgRegSafe` | 43 | 2 | `RELAXABLE_WAITCNT` blk 0 `0x1618`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/fwd_hd128_f6f8_sparse_64x64.co` | `NONE` | 21 | 24 | `DEAD_WAITCNT` blk 1 `0x1758`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `fmha_v4_fwd/fwd_hd128_f6f4_fp6p_sparse_64x64.co` | `NONE` | 19 | 25 | `RELAXABLE_WAITCNT` blk 1 `0x17a0`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/fwd_hd128_mxfp4_fp6p_sparse_64x64.co` | `NONE` | 19 | 25 | `RELAXABLE_WAITCNT` blk 1 `0x178c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/fwd_hd128_mxfp6_fp6p_sparse_64x64.co` | `NONE` | 19 | 25 | `RELAXABLE_WAITCNT` blk 0 `0x177c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_ps_64x256.co` | `CfgSafe` | 13 | 31 | `RELAXABLE_WAITCNT` blk 3 `0x315c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_64x256.co` | `CfgSafe` | 13 | 31 | `RELAXABLE_WAITCNT` blk 3 `0x315c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmha_v4_fwd/fwd_hd128_mxfp8_sparse_64x64.co` | `NONE` | 19 | 24 | `DEAD_WAITCNT` blk 1 `0x1768`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `fmha_v4_fwd/fwd_hd128_bf16_sparse_64x64.co` | `CfgRegSafe` | 39 | 1 | `RELAXABLE_WAITCNT` blk 0 `0x1618`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmoe/gelu/fmoe_bf16_blockscaleBf16_g1u1_flat_vs_gelu_1x128.co` | `CfgSafe` | 21 | 14 | `RELAXABLE_WAITCNT` blk 19 `0x3674`: `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)` -> `s_waitcnt expcnt(0) lgkmcnt(0)` |
| `fmoe/silu/fmoe_bf16_blockscaleBf16_g1u1_flat_vs_silu_1x128.co` | `CfgSafe` | 21 | 14 | `RELAXABLE_WAITCNT` blk 19 `0x3674`: `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)` -> `s_waitcnt expcnt(0) lgkmcnt(0)` |
| `pa/pa_bf16_perblockFp8_blk256_1tg_4w_qlen40_msk1_ps.co` | `CfgSafe` | 12 | 21 | `RELAXABLE_WAITCNT` blk 13 `0x3558`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk256_1tg_4w_qlen48_msk1_ps.co` | `CfgSafe` | 12 | 21 | `RELAXABLE_WAITCNT` blk 13 `0x3510`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/fwd_hd128_bf16fp8_sol_64x64.co` | `CfgRegSafe` | 25 | 3 | `RELAXABLE_WAITCNT` blk 0 `0x162c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_pf2_16x128.co` | `CfgSafe` | 12 | 16 | `RELAXABLE_WAITCNT` blk 0 `0x3000`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_pf2_16x128.co` | `CfgSafe` | 12 | 16 | `RELAXABLE_WAITCNT` blk 0 `0x3000`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_blockscaleBf16_g1u1_vs_1tg_gelu_16x128.co` | `CfgSafe` | 15 | 12 | `RELAXABLE_WAITCNT` blk 0 `0x3008`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleBf16_g1u1_vs_1tg_16x128.co` | `CfgSafe` | 15 | 12 | `RELAXABLE_WAITCNT` blk 0 `0x3008`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleBf16_g1u1_vs_1tg_silu_16x128.co` | `CfgSafe` | 15 | 12 | `RELAXABLE_WAITCNT` blk 0 `0x3008`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleBf16_g1u1_vs_silu_16x128.co` | `CfgSafe` | 15 | 12 | `RELAXABLE_WAITCNT` blk 0 `0x3008`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmha_v4_fwd/fwd_hd128_fp8_sparse_256x128.co` | `NONE` | 17 | 8 | `DEAD_WAITCNT` blk 1 `0x1790`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen16_msk1_ps.co` | `CfgSafe` | 24 | 1 | `RELAXABLE_WAITCNT` blk 8 `0x3000`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen32_msk1_ps.co` | `CfgSafe` | 24 | 1 | `RELAXABLE_WAITCNT` blk 10 `0x32d0`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_ps_64x128.co` | `CfgSafe` | 5 | 19 | `RELAXABLE_WAITCNT` blk 3 `0x315c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_64x128.co` | `CfgSafe` | 5 | 19 | `RELAXABLE_WAITCNT` blk 3 `0x315c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmha_v4_fwd/fwd_hd128_fp8.co` | `CfgRegSafe` | 14 | 8 | `RELAXABLE_WAITCNT` blk 10 `0x1c3c`: `s_waitcnt vmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/fwd_hd128_bf16fp8_sol_256x64.co` | `CfgRegSafe` | 15 | 4 | `RELAXABLE_WAITCNT` blk 0 `0x1620`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/fwd_hd128_bf16_sol_256x64.co` | `CfgRegSafe` | 6 | 12 | `RELAXABLE_WAITCNT` blk 0 `0x1618`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_multix_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_multix_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_tkw1_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_gelu_1tg_ps_32x512.co` | `CfgRegSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_vs_gelu_1tg_ps_32x512.co` | `CfgRegSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u1_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |

## Flagged Register Hazard Kernels (showing up to 50 of 638)

| Kernel File | Hazards | Blocks (Loops) | First Flagged Hazard |
|---|---:|---|---|
| `fmoe/silu/fmoe_bf16_pertokenMXfp4_g1u1_silu_prefill_1tg_4w_256mx1_128nx1_ps_fp32gate_route_weighted.co` | 5481 | 7593 (54) | blk 120 `0x40fc` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=a136,a137,a138,a139) |
| `fmoe/silu/fmoe_bf16_pertokenMXfp4_g1u1_silu_prefill_1tg_4w_256mx1_128nx1_ps_fp32gate_route.co` | 3914 | 5576 (41) | blk 72 `0x3640` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=a136,a137,a138,a139) |
| `fmoe/situv2/fmoe_bf16_pertokenMXfp4_g1u1_situv2_prefill_1tg_4w_256mx1_128nx1_ps_fp32gate_route.co` | 3084 | 2438 (13) | blk 32 `0x3598` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=a136,a137,a138,a139) |
| `mla/mla_a16w16_qh128_qseqlen4_gqaratio128.co` | 1354 | 284 (2) | blk 9 `0x2cd0` `v_lshrrev_b32` (pending=v0) |
| `mla/mla_a16w16_qh128_qseqlen4_gqaratio128_msk0.co` | 1338 | 263 (2) | blk 9 `0x2cac` `v_lshrrev_b32` (pending=v0) |
| `mla_opus/opus_mla_decode_a8w8_32mx4_64nx1.co` | 1197 | 146 (2) | blk 4 `0x18948` `global_load_dwordx4` (pending=v1) |
| `mla_opus/opus_mla_decode_a8w8_32mx4_64nx1.co` | 1179 | 145 (2) | blk 4 `0x11310` `global_load_dwordx4` (pending=v1) |
| `mla_opus/opus_mla_decode_a8w8_32mx4_64nx1.co` | 1137 | 151 (2) | blk 4 `0x27868` `global_load_dwordx4` (pending=v1) |
| `mla_v4/mla_a8w8_qh64_qseqlen1_gqaratio64_nm_ps.co` | 874 | 922 (33) | blk 107 `0x3ae8` `v_mov_b32` (pending=v0) |
| `mla/mla_a8w8_qh32_qseqlen4_gqaratio32_msk0.co` | 787 | 217 (2) | blk 10 `0x36cc` `v_and_b32` (pending=v0) |
| `mla_v4/mla_a8w8_qh64_qseqlen1_gqaratio64_nm.co` | 699 | 585 (10) | blk 31 `0x31e0` `v_lshrrev_b32` (pending=v0) |
| `fmha_v4_fwd/fwd_hd128_f6f8_sol_64x64.co` | 564 | 549 (17) | blk 519 `0x1f6b8` `global_load_dword` (pending=v20) |
| `f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m16384_n3072_k12288_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b44` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v62,v63) |
| `f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m16384_n3072_k9216_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v62,v63) |
| `f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m32768_n3072_k12288_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b48` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v62,v63) |
| `f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m32768_n3072_k9216_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v62,v63) |
| `f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m8192_n3072_k12288_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b44` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v62,v63) |
| `f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m9472_n5120_k13824_m82.co` | 469 | 62 (1) | blk 6 `0x1bac` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v62,v63) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m16384_n12288_k3072_m82b12.co` | 469 | 61 (0) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m16384_n3072_k12288_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b44` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m16384_n3072_k9216_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m16384_n9216_k3072_m82b12.co` | 469 | 61 (0) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m32768_n12288_k3072_m82b12.co` | 469 | 61 (0) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m32768_n3072_k12288_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b48` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m32768_n3072_k9216_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m32768_n9216_k3072_m82b12.co` | 469 | 61 (0) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m8192_n3072_k12288_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b44` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m8192_n3072_k9216_m82b12.co` | 469 | 62 (1) | blk 6 `0x1b3c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m9472_n5120_k13824_m82.co` | 469 | 62 (1) | blk 6 `0x1bac` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v76,v77,v78,v79) |
| `fmha_v4_fwd/fwd_hd128_f6f4_fp6p_sol_64x64.co` | 468 | 516 (17) | blk 490 `0x1d788` `v_log_f32` (pending=v22) |
| `fmha_v4_fwd/fwd_hd128_f8f6_fp6p_sol_64x64.co` | 468 | 467 (17) | blk 441 `0x1a484` `v_log_f32` (pending=v22) |
| `fmha_v4_fwd/fwd_hd128_fp8_sol_64x64.co` | 468 | 446 (17) | blk 420 `0x19788` `v_log_f32` (pending=v22) |
| `fmha_v4_fwd/fwd_hd128_i8fp8_sol_64x64.co` | 468 | 410 (17) | blk 384 `0x17364` `v_log_f32` (pending=v22) |
| `fmha_v4_fwd/fwd_hd128_mxfp4_fp6p_sol_64x64.co` | 468 | 501 (17) | blk 474 `0x1cb24` `v_log_f32` (pending=v22) |
| `fmha_v4_fwd/fwd_hd128_mxfp6_fp6p_sol_64x64.co` | 468 | 521 (17) | blk 495 `0x1df4c` `v_log_f32` (pending=v22) |
| `fmha_v4_fwd/fwd_hd128_mxfp8_sol_64x64.co` | 468 | 462 (17) | blk 436 `0x1975c` `v_log_f32` (pending=v22) |
| `f6gemm/f6gemm_bf16_per1x32Fp6_m32768_n3072_k12288_m82b12.co` | 467 | 69 (1) | blk 7 `0x1dfc` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v78,v79) |
| `f6gemm/f6gemm_bf16_per1x32Fp6_m8192_n3072_k3072_m82b12.co` | 467 | 68 (0) | blk 7 `0x1df4` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v78,v79) |
| `f6gemm/f6gemm_bf16_per1x32Fp6_m8192_n3072_k9216_m82b12.co` | 467 | 69 (1) | blk 7 `0x1e00` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v78,v79) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m10240_n12288_k4608_x4.co` | 454 | 72 (1) | blk 7 `0x1b74` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m10240_n4608_k4608_x4t.co` | 454 | 72 (1) | blk 7 `0x1b74` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m25600_n12288_k4608_s0t.co` | 454 | 72 (1) | blk 7 `0x1b30` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m25600_n4608_k12288_x4.co` | 454 | 72 (1) | blk 7 `0x1b74` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m25600_n4608_k4608_x5t.co` | 454 | 72 (1) | blk 7 `0x1b78` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m33280_n12288_k4608_x5t.co` | 454 | 72 (1) | blk 7 `0x1b78` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m33280_n4608_k12288_x10.co` | 454 | 72 (1) | blk 7 `0x1b80` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m33280_n4608_k4608_x5.co` | 454 | 72 (1) | blk 7 `0x1b80` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=v84,v85,v86,v87) |
| `fmoe/gelu/fmoe_bf16_pertokenMXfp4_g1u1_emsort_vs_gelu_16xstk.co` | 454 | 1073 (35) | blk 119 `0x509c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=a8,a9,a10,a11) |
| `fmoe/silu/fmoe_bf16_pertokenMXfp4_g1u1_emsort_vs_silu_16xstk.co` | 454 | 1073 (35) | blk 119 `0x509c` `v_mfma_scale_f32_16x16x128_f8f6f4` (pending=a8,a9,a10,a11) |
| `mla/mla_a16w16_qh16_qseqlen4_gqaratio16_lse_ps.co` | 429 | 115 (3) | blk 7 `0x2ea4` `v_lshrrev_b32` (pending=v0) |

## Flagged Synchronous `s_nop` Wait-State Hazard Kernels (showing up to 50 of 1638)

| Kernel File | `s_nop` Hazards | `CfgRegSafe` | First Flagged `s_nop` Hazard |
|---|---:|---|---|
| `fmha_v3_fwd/fwd_hd192_hd128_bf16_causal.co` | 641 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 154 `0x50b4` `v_cndmask_b32` |
| `fmha_v3_fwd/fwd_hd192_hd128_bf16_causal_group.co` | 641 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 155 `0x5134` `v_cndmask_b32` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_msk0_cprr_v3_ps.co` | 541 | `false` | `AMDGPU_SNOP_M0` blk 5 `0x2e58` `global_load_lds_dwordx4` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_msk0_lse_cprr_v3_ps.co` | 541 | `false` | `AMDGPU_SNOP_M0` blk 6 `0x2d7c` `global_load_lds_dwordx4` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_msk0_lse_v3_ps.co` | 541 | `false` | `AMDGPU_SNOP_M0` blk 6 `0x2d64` `global_load_lds_dwordx4` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_msk0_v3_ps.co` | 541 | `false` | `AMDGPU_SNOP_M0` blk 5 `0x2e40` `global_load_lds_dwordx4` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen64_msk1_ps.co` | 532 | `false` | `AMDGPU_SNOP_VGPR_DPP` blk 18 `0x3bd8` `v_mul_f32` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen64_msk1_ps.co` | 532 | `false` | `AMDGPU_SNOP_VGPR_DPP` blk 19 `0x3e10` `v_mul_f32` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_cprr_v3_ps.co` | 445 | `false` | `AMDGPU_SNOP_M0` blk 8 `0x2eec` `global_load_lds_dwordx4` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_lse_cprr_v3_ps.co` | 445 | `false` | `AMDGPU_SNOP_M0` blk 8 `0x2e10` `global_load_lds_dwordx4` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_lse_v3_ps.co` | 445 | `false` | `AMDGPU_SNOP_M0` blk 6 `0x2d94` `global_load_lds_dwordx4` |
| `mla/mla_a16w16_qh64_qseqlen1_gqaratio64_v3_ps.co` | 445 | `false` | `AMDGPU_SNOP_M0` blk 6 `0x2e84` `global_load_lds_dwordx4` |
| `bf16gemm/bf16gemm_fp32bf16_tn_160x64_bshuffle_splitk.co` | 420 | `true` | `AMDGPU_SNOP_M0` blk 12 `0x3138` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_160x64_bshuffle_splitk_clean.co` | 420 | `true` | `AMDGPU_SNOP_M0` blk 20 `0x3344` `buffer_load_dword` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen48_msk1_ps.co` | 399 | `true` | `AMDGPU_SNOP_VGPR_DPP` blk 17 `0x3850` `v_mul_f32` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen48_msk1_ps.co` | 399 | `true` | `AMDGPU_SNOP_VGPR_DPP` blk 17 `0x3a88` `v_mul_f32` |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk0.co` | 397 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 13 `0x31e4` `v_cndmask_b32` |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk1.co` | 397 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 13 `0x31e4` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_fp8_sol_64x64.co` | 392 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 9 `0x1bb8` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_mxfp8_sol_64x64.co` | 392 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 9 `0x1b84` `v_cndmask_b32` |
| `bf16gemm/bf16gemm_fp32bf16_tn_96x64_pf3_splitk.co` | 372 | `true` | `AMDGPU_SNOP_M0` blk 11 `0x30cc` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_96x64_splitk_clean.co` | 372 | `true` | `AMDGPU_SNOP_M0` blk 19 `0x3298` `buffer_load_dword` |
| `fmha_v3_fwd/fwd_hd192_hd128_bf16.co` | 372 | `true` | `AMDGPU_SNOP_M0` blk 10 `0x3e48` `buffer_load_dwordx4` |
| `fmha_v3_fwd/fwd_hd192_hd128_bf16_group.co` | 372 | `true` | `AMDGPU_SNOP_M0` blk 11 `0x3ec0` `buffer_load_dwordx4` |
| `fmha_v4_fwd/fwd_hd128_i8fp8_sol_64x64.co` | 358 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 9 `0x1b74` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_f8f6_fp6p_sol_64x64.co` | 357 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 9 `0x1bac` `v_cndmask_b32` |
| `mla/mla_a8w8_qh32_qseqlen4_gqaratio32_cprr_ps.co` | 350 | `false` | `AMDGPU_SNOP_M0` blk 10 `0x3144` `global_load_lds_dwordx4` |
| `mla/mla_a8w8_qh32_qseqlen4_gqaratio32_lse_cprr_ps.co` | 350 | `false` | `AMDGPU_SNOP_M0` blk 10 `0x3068` `global_load_lds_dwordx4` |
| `mla/mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps.co` | 350 | `false` | `AMDGPU_SNOP_M0` blk 8 `0x2ff8` `global_load_lds_dwordx4` |
| `mla/mla_a8w8_qh32_qseqlen4_gqaratio32_ps.co` | 350 | `false` | `AMDGPU_SNOP_M0` blk 8 `0x30d4` `global_load_lds_dwordx4` |
| `fmha_v4_fwd/fwd_hd128_f6f8_sol_64x64.co` | 346 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 9 `0x1b54` `v_cndmask_b32` |
| `fmha_v3_fwd/fwd_hd128_bf16_causal.co` | 343 | `false` | `AMDGPU_SNOP_M0` blk 10 `0x3b60` `buffer_load_dwordx4` |
| `fmha_v3_fwd/fwd_hd128_bf16_causal_group.co` | 343 | `false` | `AMDGPU_SNOP_M0` blk 11 `0x3be0` `buffer_load_dwordx4` |
| `bf16gemm/bf16gemm_fp32bf16_tn_128x64_bshuffle_splitk.co` | 336 | `true` | `AMDGPU_SNOP_M0` blk 11 `0x3088` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_128x64_bshuffle_splitk_clean.co` | 336 | `true` | `AMDGPU_SNOP_M0` blk 19 `0x3274` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_80x64_splitk_clean.co` | 330 | `true` | `AMDGPU_SNOP_M0` blk 19 `0x3230` `buffer_load_dword` |
| `fmha_v4_fwd/fwd_hd128_bf16fp8_sol_256x64.co` | 325 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 6 `0x194c` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_mxfp6_fp6p_sol_64x64.co` | 309 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 9 `0x1b20` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_bf16_sol_256x64.co` | 308 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 6 `0x1948` `v_cndmask_b32` |
| `mla/mla_a16w16_qh16_m32x4_n16x1_coex0_mask1.co` | 304 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 34 `0x3038` `v_cndmask_b32` |
| `mla/mla_dec_stage1_bf16_a16w16_subQ128_mqa128.co` | 304 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 32 `0x2f78` `v_cndmask_b32` |
| `mla/mla_pfl_bf16_a16w16_causal_subQ128_mqa128.co` | 304 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 34 `0x3010` `v_cndmask_b32` |
| `mla/mla_pfl_bf16_a16w16_causal_subQ16_mqa16.co` | 304 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 34 `0x3038` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_bf16fp8_sparse_256x64.co` | 299 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 5 `0x1944` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_bf16_sparse_256x64.co` | 298 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 5 `0x1940` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_bf16fp8.co` | 298 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 8 `0x1b44` `v_cndmask_b32` |
| `fmha_v4_fwd/fwd_hd128_bf16.co` | 297 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 8 `0x1b40` `v_cndmask_b32` |
| `bf16gemm/bf16gemm_fp32bf16_tn_64x64_pf3_splitk.co` | 288 | `true` | `AMDGPU_SNOP_M0` blk 11 `0x300c` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_64x64_splitk_clean.co` | 288 | `true` | `AMDGPU_SNOP_M0` blk 19 `0x31b8` `buffer_load_dword` |
| `f6gemm/f6gemm_bf16_per1x32Fp6_m16384_n12288_k3072_m84.co` | 288 | `false` | `AMDGPU_SNOP_M0` blk 5 `0x197c` `buffer_load_dwordx4` |

## Occupancy Gap Candidates (showing up to 30 of 28)

| Kernel File | ELF Occ | Used Occ | ELF Regs (V/A/S) | Used Regs (V/A/S) | LDS Bytes |
|---|---:|---:|---|---|---:|
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16.co` | 4 | 8 | 128/0/96 | 24/0/40 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16_group.co` | 4 | 8 | 128/0/96 | 24/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_fp16.co` | 4 | 8 | 128/0/96 | 24/0/40 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_fp16_group.co` | 4 | 8 | 128/0/96 | 24/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_shuffle.co` | 4 | 8 | 128/0/96 | 44/0/49 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_shuffle_group.co` | 4 | 8 | 128/0/96 | 44/0/49 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_bf16.co` | 4 | 8 | 128/0/96 | 40/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_bf16_group.co` | 4 | 8 | 128/0/96 | 40/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_fp16.co` | 4 | 8 | 128/0/96 | 40/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_fp16_group.co` | 4 | 8 | 128/0/96 | 40/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16.co` | 4 | 8 | 128/0/96 | 30/0/40 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16_group.co` | 4 | 8 | 128/0/96 | 30/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_fp16.co` | 4 | 8 | 128/0/96 | 30/0/40 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_fp16_group.co` | 4 | 8 | 128/0/96 | 30/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_shuffle.co` | 4 | 8 | 128/0/96 | 64/0/33 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_shuffle_group.co` | 4 | 8 | 128/0/96 | 64/0/43 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_bf16.co` | 4 | 8 | 128/0/96 | 48/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_bf16_group.co` | 4 | 8 | 128/0/96 | 48/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_fp16.co` | 4 | 8 | 128/0/96 | 48/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_fp16_group.co` | 4 | 8 | 128/0/96 | 48/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16.co` | 4 | 8 | 128/0/96 | 18/0/40 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16_group.co` | 4 | 8 | 128/0/96 | 18/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_fp16.co` | 4 | 8 | 128/0/96 | 18/0/40 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_fp16_group.co` | 4 | 8 | 128/0/96 | 18/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd64_odo_bf16.co` | 4 | 8 | 128/0/96 | 32/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd64_odo_bf16_group.co` | 4 | 8 | 128/0/96 | 32/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd64_odo_fp16.co` | 4 | 8 | 128/0/96 | 32/0/54 | 40960B |
| `fmha_v3_bwd/bwd_hd64_odo_fp16_group.co` | 4 | 8 | 128/0/96 | 32/0/54 | 40960B |