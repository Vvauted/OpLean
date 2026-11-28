# RoofLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report

- **Upstream corpus**: `https://github.com/ROCm/aiter` (commit `5bb98ce`, `hsa/gfx942`, `1,506` precompiled HSACO `.co` binaries)
- **ISA & pipeline ground truth**: Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, 1,150 instructions, 32 encodings) + CDNA3 `FeatureVmemWriteVgprInOrder` (`ScoreboardCore.nonVmRegPending` / `CfgScoreboard.absStepRegSafe_sound`)

## Executive Summary

| Metric | Count |
|---|---:|
| Total kernels audited | 1506 |
| 100% instruction decode | 1506 |
| Incomplete decode (`< 100%`) | 0 |
| `CfgSafe` (full register + LDS barrier safety) | 621 |
| `CfgRegSafe` (unconditional reg RAW/WAW safety) | 1147 |
| Register hazard `FAIL` kernels | 359 |
| Decode / parse `ERROR` kernels | 0 |
| Register spills (`scratch_bytes > 0` or `scratch_*`) | 0 |
| Kernels with `DEAD`/`RELAXABLE_WAITCNT` candidates | 1093 |
| Total `DEAD_WAITCNT` candidates | 2151 |
| Total `RELAXABLE_WAITCNT` candidates | 9913 |
| LDS alignment / bank-conflict failures | 0 |
| Occupancy gaps (`used_waves > elf_waves`, `LDS < 64KB`) | 36 |

## Breakdown by Operator Family

| Operator Family | Total | `CfgRegSafe` (`CfgSafe`) | `FAIL` | `ERROR` | Spills | Waitcnt Opts (Kernels/Items) | LDS Fails | `<100%` Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fmoe` | 845 | 646 (520) | 199 | 0 | 0 | 721 (8311) | 0 | 0 |
| `fmha_v3_bwd` | 204 | 153 (12) | 51 | 0 | 0 | 92 (1940) | 0 | 0 |
| `fmoe_2stages` | 186 | 186 (0) | 0 | 0 | 0 | 132 (132) | 0 | 0 |
| `fmha_v3_fwd` | 56 | 24 (0) | 32 | 0 | 0 | 32 (176) | 0 | 0 |
| `pa` | 56 | 25 (25) | 31 | 0 | 0 | 31 (599) | 0 | 0 |
| `(root)` | 45 | 31 (28) | 14 | 0 | 0 | 29 (185) | 0 | 0 |
| `mla` | 27 | 8 (1) | 19 | 0 | 0 | 27 (179) | 0 | 0 |
| `topksoftmax` | 24 | 24 (24) | 0 | 0 | 0 | 0 (0) | 0 | 0 |
| `bf16gemm` | 22 | 22 (0) | 0 | 0 | 0 | 5 (5) | 0 | 0 |
| `fmha_v4_fwd` | 20 | 8 (6) | 12 | 0 | 0 | 20 (523) | 0 | 0 |
| `i8gemm` | 9 | 9 (0) | 0 | 0 | 0 | 1 (9) | 0 | 0 |
| `fp8gemm_blockscale` | 6 | 6 (0) | 0 | 0 | 0 | 0 (0) | 0 | 0 |
| `mhc_seam` | 4 | 3 (3) | 1 | 0 | 0 | 3 (5) | 0 | 0 |
| `topk_per_row_decode` | 1 | 1 (1) | 1 | 0 | 0 | 0 (0) | 0 | 0 |
| `topk_per_row_prefill` | 1 | 1 (1) | 1 | 0 | 0 | 0 (0) | 0 | 0 |

## Top `s_waitcnt` Optimization Candidates (showing up to 50 of 1093)

| Kernel File | CFG Proof | Dead | Relax | First Finding |
|---|---|---:|---:|---|
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_psx_64x256.co` | `CfgSafe` | 25 | 135 | `RELAXABLE_WAITCNT` blk 3 `0x305c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_psx_64x256.co` | `CfgSafe` | 25 | 135 | `RELAXABLE_WAITCNT` blk 3 `0x305c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_64x256.co` | `CfgSafe` | 24 | 133 | `RELAXABLE_WAITCNT` blk 0 `0x2f08`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_64x256.co` | `CfgSafe` | 24 | 133 | `RELAXABLE_WAITCNT` blk 0 `0x2f08`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co` | `CfgSafe` | 0 | 86 | `RELAXABLE_WAITCNT` blk 6 `0x2a7c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen40_msk1_ps.co` | `CfgSafe` | 0 | 75 | `RELAXABLE_WAITCNT` blk 0 `0x2988`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen48_msk1_ps.co` | `CfgSafe` | 0 | 75 | `RELAXABLE_WAITCNT` blk 0 `0x2954`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_br_rtna_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_br_rtne_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_br_rtz_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_rtna_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_rtne_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_rtz_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_rtna_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_rtne_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_rtz_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_fp16_causal_br_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_fp16_causal_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_fp16_pssk.co` | `CfgRegSafe` | 4 | 69 | `RELAXABLE_WAITCNT` blk 0 `0x3e34`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_br_rtna_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_br_rtne_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_br_rtz_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_rtna_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_rtne_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_rtz_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_rtna_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_rtne_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_bf16_rtz_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_fp16_causal_br_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_fp16_causal_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `fmha_v3_bwd/bwd_hd192_128_fp16_pssk_group.co` | `CfgRegSafe` | 2 | 70 | `RELAXABLE_WAITCNT` blk 5 `0x3f3c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(2)` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen40_msk1_ps.co` | `CfgSafe` | 24 | 38 | `RELAXABLE_WAITCNT` blk 13 `0x3568`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen48_msk1_ps.co` | `CfgSafe` | 24 | 38 | `RELAXABLE_WAITCNT` blk 13 `0x3520`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16_sol_64x64.co` | `CfgRegSafe` | 16 | 29 | `RELAXABLE_WAITCNT` blk 0 `0x4600`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_fp8_sol_64x64.co` | `CfgSafe` | 14 | 27 | `RELAXABLE_WAITCNT` blk 0 `0x4600`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_i8fp8_sol_64x64.co` | `CfgSafe` | 14 | 27 | `RELAXABLE_WAITCNT` blk 0 `0x4600`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16fp8_sol_64x64.co` | `CfgSafe` | 14 | 24 | `RELAXABLE_WAITCNT` blk 0 `0x4600`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk256_1tg_4w_qlen40_msk1_ps.co` | `CfgSafe` | 12 | 21 | `RELAXABLE_WAITCNT` blk 13 `0x3558`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk256_1tg_4w_qlen48_msk1_ps.co` | `CfgSafe` | 12 | 21 | `RELAXABLE_WAITCNT` blk 13 `0x3510`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen16_msk1_ps.co` | `CfgSafe` | 24 | 1 | `RELAXABLE_WAITCNT` blk 8 `0x3000`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen32_msk1_ps.co` | `CfgSafe` | 24 | 1 | `RELAXABLE_WAITCNT` blk 10 `0x32d0`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_multix_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_multix_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_tkw1_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_gelu_1tg_ps_32x512.co` | `CfgRegSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_vs_gelu_1tg_ps_32x512.co` | `CfgRegSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u1_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x3044`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u1_multix_gelu_1tg_ps_32x512.co` | `CfgSafe` | 1 | 17 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |

## Flagged Register Hazard Kernels (showing up to 50 of 359)

| Kernel File | Hazards | Blocks (Loops) | First Flagged Hazard |
|---|---:|---|---|
| `fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3.co` | 1128 | 89 (4) | blk 5 `0x2824` `v_and_b32` (pending=v9,v9) |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 438 (8) | blk 78 `0x8900` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 586 (8) | blk 97 `0x9790` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 487 (8) | blk 87 `0x8fb0` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `pa/pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 641 (8) | blk 108 `0x9e40` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenFp8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 435 (8) | blk 77 `0x88b0` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenFp8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 583 (8) | blk 96 `0x9740` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenInt8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 483 (8) | blk 87 `0x8f60` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenInt8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 638 (8) | blk 108 `0x9df0` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk0.co` | 144 | 208 (6) | blk 16 `0x3600` `v_mov_b32` (pending=v17) |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk1.co` | 144 | 252 (6) | blk 16 `0x3600` `v_mov_b32` (pending=v17) |
| `pa/pa_fp16_noquant_gqa8_1tg_4w_mtp_msk0.co` | 144 | 188 (6) | blk 15 `0x3550` `v_mov_b32` (pending=v17) |
| `pa/pa_fp16_noquant_gqa8_1tg_4w_mtp_msk1.co` | 144 | 232 (6) | blk 15 `0x3550` `v_mov_b32` (pending=v17) |
| `fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3.co` | 104 | 184 (9) | blk 118 `0x8074` `v_mfma_f32_16x16x32_fp8_fp8` (pending=a32,a33) |
| `fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3.co` | 96 | 135 (6) | blk 67 `0x56e4` `global_atomic_pk_add_bf16` (pending=v64) |
| `pa/pa_bf16_pertokenFp8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 209 (6) | blk 129 `0xc7e4` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_bf16_pertokenFp8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 257 (6) | blk 151 `0xd6c8` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_bf16_pertokenInt8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 224 (6) | blk 139 `0xd114` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `pa/pa_bf16_pertokenInt8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 270 (6) | blk 160 `0xdff8` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenFp8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 207 (6) | blk 129 `0xc75c` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenFp8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 255 (6) | blk 151 `0xd640` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenInt8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 221 (6) | blk 138 `0xd08c` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenInt8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 267 (6) | blk 159 `0xdf70` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `mla/mla_a8w8_qh16_qseqlen4_gqaratio16.co` | 76 | 92 (2) | blk 20 `0x32b8` `v_mfma_f32_16x16x32_fp8_fp8` (pending=a80,a81) |
| `mla/mla_a8w8_qh64_qseqlen4_gqaratio16.co` | 76 | 88 (2) | blk 20 `0x32b8` `v_mfma_f32_16x16x32_fp8_fp8` (pending=a80,a81) |
| `mhc_seam/mhc_seam_v4s.co` | 72 | 13 (0) | blk 6 `0x2558` `v_mul_f32` (pending=v52) |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_32x192.co` | 70 | 73 (4) | blk 6 `0x3608` `v_lshrrev_b32` (pending=v44) |
| `fmoe/gelu/fmoe_fp16_pertokenFp8_g1u1_vs_gelu_1tg_32x192.co` | 70 | 69 (4) | blk 6 `0x3608` `v_lshrrev_b32` (pending=v44) |
| `fmoe/silu/fmoe_bf16_pertokenFp8_g1u1_vs_silu_1tg_32x192.co` | 70 | 71 (4) | blk 6 `0x3608` `v_lshrrev_b32` (pending=v44) |
| `fmoe/silu/fmoe_fp16_pertokenFp8_g1u1_vs_silu_1tg_32x192.co` | 70 | 67 (4) | blk 6 `0x3608` `v_lshrrev_b32` (pending=v44) |
| `fmoe/fmoe_fp8_blockscale_g1u1_novs_subGU_256.co` | 64 | 83 (4) | blk 33 `0x5ce4` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/fmoe_fp8_blockscale_g1u1_novs_subGU_256_ps.co` | 64 | 87 (5) | blk 36 `0x6010` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/fmoe_fp8_blockscale_g1u1_subGU_256.co` | 64 | 83 (4) | blk 33 `0x5cfc` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_gelu_1tg_32x256.co` | 64 | 85 (4) | blk 34 `0x61e0` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_gelu_1tg_ps_32x256.co` | 64 | 89 (5) | blk 37 `0x6328` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_novs_gelu_1tg_32x256.co` | 64 | 85 (4) | blk 34 `0x61c8` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_novs_gelu_1tg_ps_32x256.co` | 64 | 89 (5) | blk 37 `0x6310` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_32x256.co` | 64 | 85 (4) | blk 34 `0x61e0` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_ps_32x256.co` | 64 | 89 (5) | blk 37 `0x6328` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_32x256.co` | 64 | 86 (4) | blk 33 `0x5bd8` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_32x320.co` | 64 | 90 (4) | blk 35 `0x6274` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_32x384.co` | 64 | 100 (4) | blk 40 `0x6910` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_32x448.co` | 64 | 113 (4) | blk 46 `0x6fac` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_vs_gelu_1tg_32x512.co` | 64 | 117 (4) | blk 48 `0x7648` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_atm_opt_gelu_1tg_32x512.co` | 64 | 100 (4) | blk 41 `0x69fc` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_atm_opt_gelu_1tg_ps_32x512.co` | 64 | 103 (5) | blk 44 `0x6b44` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_smf_gelu_1tg_32x512.co` | 64 | 120 (4) | blk 52 `0x7f40` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_vs_atm_opt_gelu_1tg_32x512.co` | 64 | 100 (4) | blk 41 `0x69fc` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_vs_atm_opt_gelu_1tg_ps_32x512.co` | 64 | 103 (5) | blk 44 `0x6b44` `global_atomic_pk_add_bf16` (pending=v64) |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_vs_smf_gelu_1tg_32x512.co` | 64 | 120 (4) | blk 52 `0x7f40` `global_atomic_pk_add_bf16` (pending=v64) |

## Occupancy Gap Candidates (showing up to 30 of 36)

| Kernel File | ELF Occ | Used Occ | ELF Regs (V/A/S) | Used Regs (V/A/S) | LDS Bytes |
|---|---:|---:|---|---|---:|
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16_rtna.co` | 4 | 8 | 128/0/96 | 28/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16_rtna_group.co` | 4 | 8 | 128/0/96 | 28/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16_rtne.co` | 4 | 8 | 128/0/96 | 28/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16_rtne_group.co` | 4 | 8 | 128/0/96 | 28/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16_rtz.co` | 4 | 8 | 128/0/96 | 28/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_bf16_rtz_group.co` | 4 | 8 | 128/0/96 | 28/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_fp16.co` | 4 | 8 | 128/0/96 | 28/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd128_dq_convert_fp16_group.co` | 4 | 8 | 128/0/96 | 28/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_bf16.co` | 4 | 8 | 128/0/96 | 40/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_bf16_group.co` | 4 | 8 | 128/0/96 | 40/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_fp16.co` | 4 | 8 | 128/0/96 | 40/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd128_odo_fp16_group.co` | 4 | 8 | 128/0/96 | 40/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16_rtna.co` | 4 | 8 | 128/0/96 | 34/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16_rtna_group.co` | 4 | 8 | 128/0/96 | 34/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16_rtne.co` | 4 | 8 | 128/0/96 | 34/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16_rtne_group.co` | 4 | 8 | 128/0/96 | 34/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16_rtz.co` | 4 | 8 | 128/0/96 | 34/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_bf16_rtz_group.co` | 4 | 8 | 128/0/96 | 34/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_fp16.co` | 4 | 8 | 128/0/96 | 34/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd192_dq_convert_fp16_group.co` | 4 | 8 | 128/0/96 | 34/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_bf16.co` | 4 | 8 | 128/0/96 | 48/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_bf16_group.co` | 4 | 8 | 128/0/96 | 48/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_fp16.co` | 4 | 8 | 128/0/96 | 48/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd192_odo_fp16_group.co` | 4 | 8 | 128/0/96 | 48/0/56 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16_rtna.co` | 4 | 8 | 128/0/96 | 22/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16_rtna_group.co` | 4 | 8 | 128/0/96 | 22/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16_rtne.co` | 4 | 8 | 128/0/96 | 22/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16_rtne_group.co` | 4 | 8 | 128/0/96 | 22/0/47 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16_rtz.co` | 4 | 8 | 128/0/96 | 22/0/39 | 40960B |
| `fmha_v3_bwd/bwd_hd64_dq_convert_bf16_rtz_group.co` | 4 | 8 | 128/0/96 | 22/0/47 | 40960B |

## Live Lean-Checked Waitcnt Optimization Verification

While the full 1,506-kernel corpus scan runs abstract-scoreboard solving + monotone `s_waitcnt` relaxation (`--no-lean --check-relax`) in ~56s, representative `.co` binaries across 6 operator families were verified end-to-end through Lean 4's kernel (`audit-amdgpu --check-relax`, proving both the original binary CFG and the relaxed `s_waitcnt` CFG via `checkCfgInvariant_sound` / `checkCfgRegInvariant_sound` with zero `sorry` or `native_decide`):

| Kernel Binary (`hsa/gfx942/`) | Target Theorem | Instrs | Blocks (Loops) | Verified `waitcnt` Opts | `relaxed_lean_proved` | Lean Kernel Time |
|---|---|---:|---|---:|---|---:|
| `all_reduce.co` | `CfgSafe` | 763 | 97 (4) | 6 | `true` | 29.56s |
| `bf16gemm/bf16gemm_fp32bf16_tn_32x64_splitk_clean.co` | `CfgRegSafe` | 1519 | 84 (7) | 1 | `true` | 6.79s |
| `i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_112x256.co` | `CfgRegSafe` | 1111 | 26 (3) | 9 | `true` | 12.42s |
| `fmoe_2stages/fmoe_stage1_bf16_pertokenFp8_g1u1_16x64_6tg_pf2.co` | `CfgRegSafe` | 1138 | 30 (2) | 1 | `true` | 3.97s |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16fp8_sparse_64x64.co` | `CfgSafe` | 1880 | 41 (1) | 13 | `true` | 11.00s |
| `fmoe/silu/fmoe_bf16_pertokenFp8_g1u1_silu_1tg_ps_32x128.co` | `CfgSafe` | 2983 | 61 (5) | 6 | `true` | 15.81s |

## Red-Team Verified Upstream Bug Findings (120 Kernels Across 3 Families)

Multi-agent adversarial binary verification (checking raw instruction words, `VGPR`/`AGPR` `ACC` bits, scalar loop/branch guards, `EXEC` mask liveness, and CDNA3 hardware FIFO rules) confirmed **120** precompiled production `.co` kernels across 3 genuine upstream race families (ready-to-file issue writeups in `reports/aiter_github_issues_draft.md`):

1. **`fmha_v3_bwd/*dq_convert*.co` (24 kernels — Missing `s_waitcnt lgkmcnt(0)` on `DS -> VMEM` RAW)**:
   - Affects all `{hd64, hd128, hd192} × {bf16_rtna, bf16_rtne, bf16_rtz, fp16} × {non-group, _group}` acyclic transpose-and-convert kernels (`0` loops).
   - Each stage issues 2-way bank-conflicted intra-wave `ds_read_b32 v16/v17` followed only by `s_barrier` + `s_nop 1` + 5 ALU ops before `buffer_store_dword v16/v17` (`s_waitcnt lgkmcnt(0)` is placed *after* the global stores, or omitted before `s_endpgm` in the final stage). Because `s_barrier` does not drain `lgkmcnt` and CDNA3 provides no VGPR dependency interlock, `32/64` lanes risk storing pre-transpose `dQ` values.
2. **`fmha_v4_fwd/MI300/fwd_hd128_*_{sparse,sol}_256x64.co` (8 kernels — Unawaited VMEM RAW/WAW & `E4M3FNUZ` `NaN` Poisoning)**:
   - When a valid query tile (`s7 > 0`) has `0` active KV blocks (`s78 == 0`, explicitly supported by the prologue LUT clamping guard), `0x4408: s_waitcnt vmcnt(4)` drains only the 4 older LDS loads and branches (`0x4414: s_cbranch_scc0`) into `label_anti_drain0_shared` (`0x6cf4`) while 4 VGPR loads (`v196..v199` / `v224..v231`) remain in flight.
   - `label_anti_drain0_shared` immediately reads and overwrites those uninitialized VGPRs (`v_perm_b32` / `v_pk_mul_f32`), feeds them through LDS into `v_mfma_f32_32x32x16_fp8_fp8`, and poisons output tiles with `NaN` whenever stale physical VGPRs contain byte `0x80` (e.g., `-0.0f` or `-1.0f`, which decodes to `NaN` in `gfx942` `E4M3FNUZ`/`E5M2FNUZ`, yielding `0.0 * NaN = NaN`).
3. **`fmoe` `192`-Wide `g1u1` Kernels (88 kernels — Off-by-One VGPR Collision on `v44`)**:
   - Affects `80` `*32x192*.co` + `8` `*subGU_192*.co` (`43` in `fmoe/gelu/`, `43` in `fmoe/silu/`, `2` in `hsa/gfx942/` root).
   - Cross-tile comparison (`32x128`: `v42..v43` vs `v44`; `32x192`: `v43..v44` vs `v44`; `32x256`: `v44..v45` vs `v46`; `32x320`: `v47..v48` vs `v50`) proves an off-by-one scratch-VGPR base bug unique to `N = 192`. An unawaited `buffer_load_dword v44` (`ACC=0` -> VGPR `v44`; deterministically OOB on `s34=768 < v11=1024..2044`, which still asynchronously writes `0x00000000` back to `v44` via `vmcnt`) races against epilogue `v_lshrrev_b32 v44` / `v_and_b32 v44` computing permanent LDS swizzle bases `v3` and `v4` (`6` instructions before `s_waitcnt vmcnt(12)`), threatening 96 downstream `global_atomic_pk_add_bf16` stores.

## Codegen Cleanup & Triage Notes (Non-Race / Unreachable / Soundness Guards)

- **Formalizing `FeatureVmemWriteVgprInOrder` unlocked +153 provably safe kernels (`994 -> 1,147` `CfgRegSafe`, `76.16%`)**: Modeling CDNA3 in-order VGPR writeback across same-pipeline VMEM loads (`ScoreboardCore.nonVmRegPending`) eliminated all 150 benign `fmoe` `multix`/`g1u0` `v16`/`v17` VMEM→VMEM WAW flags as well as `all_reduce.co` and `allreduce_{layernorm,rmsnorm,rmsnorm_qnt}_N8192.co`, upgrading them to machine-checkable `CfgSafe` / `CfgRegSafe` proofs while preserving cross-pipeline LGKM→VMEM and VMEM→VALU WAW detection.
- **`mhc_seam/mhc_seam_v4s.co` (Codegen `vmcnt(63)` Clamping & Hardware Stall Defect)**: Emits 101 consecutive MUBUF loads followed by `9×` `0xbf8ccf7f` (`s_waitcnt vmcnt(63)`), where the assembler/generator clamped `vmcnt(97..65)` to the 6-bit architectural ceiling `63` (creating ~38 hardware issue stalls and 9 dead waits; group 9 at `0x2674` sits 65 VMEM ops after load `#41`, 2 ops outside the 63-op strict FIFO window).
- **`fmha_v3_bwd/bwd_hd128_bf16_a16_rt{na,ne,z}_pddv.co` (3 kernels — Duplicate SMEM Loads)**: Emits duplicate back-to-back `s_load_dword` pairs to `s21`/`s27` (`0x3eb0`/`0x3ec0` and `0x3eb8`/`0x3ec8`) from identical scalar addresses before `0x3f10: s_waitcnt lgkmcnt(0)` (benign codegen redundancy).
- **Dense `fmha_v4_fwd/MI300/fwd_hd128_{bf16,bf16fp8,fp8,i8fp8}_256x64.co` (4 kernels — Unreachable Bypass Edge)**: Unlike the 8 `_sparse_` / `_sol_` siblings, the 4 dense variants compute `s38 = s_kv_seq_len + step` after an early exit on `s_kv_seq_len <= 0`, making the `0`-iteration branch into `label_anti_drain0_shared` dynamically unreachable.
- **`topk_per_row_{decode,prefill}` (2 kernels — Sound Indirect-Branch Guard)**: Both kernels pass `cfg_safe = true` and `cfg_reg_safe = true` (`0` register hazards, `0` LDS alignment/bank-conflict failures), and are conservatively marked `FAIL` (`AMDGPU_INDIRECT_BRANCH`) so RoofLean never emits closed-world CFG proof certificates when indirect jumps are present (`1,145` emitted proof certificates + `359` register-hazard `FAIL` + `2` indirect-branch guards = `1,506` total).
