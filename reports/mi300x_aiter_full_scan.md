# RoofLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report

- **Corpus directory**: `/home/vvauted/.cache/aiter_gfx942_corpus/hsa/gfx942`
- **Upstream provenance**: `ROCm/aiter` commit `5bb98ce` (`hsa/gfx942`, `1,506` `.co` ELF binaries, scanned in `55s` with `--no-lean --check-relax`)
- **ISA ground truth**: Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, 1,150 instructions, 32 encodings)

## Executive Summary

| Metric | Count |
|---|---:|
| Total kernels audited | 1506 |
| 100% instruction decode | 1506 |
| Incomplete decode (`< 100%`) | 0 |
| `CfgSafe` (full register + LDS barrier safety) | 522 |
| `CfgRegSafe` (unconditional reg RAW/WAW safety) | 993 |
| Register hazard `FAIL` kernels | 513 |
| Decode / parse `ERROR` kernels | 0 |
| Register spills (`scratch_bytes > 0` or `scratch_*`) | 0 |
| Kernels with `DEAD`/`RELAXABLE_WAITCNT` candidates | 942 |
| Total `DEAD_WAITCNT` candidates | 2151 |
| Total `RELAXABLE_WAITCNT` candidates | 3532 |
| LDS alignment / bank-conflict failures | 2 |
| Occupancy gaps (`used_waves > elf_waves`, `LDS < 64KB`) | 36 |

## Breakdown by Operator Family

| Operator Family | Total | `CfgRegSafe` (`CfgSafe`) | `FAIL` | `ERROR` | Spills | Waitcnt Opts (Kernels/Items) | LDS Fails | `<100%` Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fmoe` | 845 | 516 (444) | 329 | 0 | 0 | 591 (2425) | 0 | 0 |
| `fmha_v3_bwd` | 204 | 153 (12) | 51 | 0 | 0 | 92 (1940) | 0 | 0 |
| `fmoe_2stages` | 186 | 186 (0) | 0 | 0 | 0 | 132 (132) | 0 | 0 |
| `fmha_v3_fwd` | 56 | 24 (0) | 32 | 0 | 0 | 32 (176) | 0 | 0 |
| `pa` | 56 | 12 (12) | 44 | 0 | 0 | 27 (318) | 0 | 0 |
| `(root)` | 45 | 22 (19) | 23 | 0 | 0 | 12 (24) | 0 | 0 |
| `mla` | 27 | 8 (1) | 19 | 0 | 0 | 27 (179) | 0 | 0 |
| `topksoftmax` | 24 | 24 (24) | 0 | 0 | 0 | 0 (0) | 0 | 0 |
| `bf16gemm` | 22 | 22 (0) | 0 | 0 | 0 | 5 (5) | 0 | 0 |
| `fmha_v4_fwd` | 20 | 6 (5) | 14 | 0 | 0 | 20 (470) | 0 | 0 |
| `i8gemm` | 9 | 9 (0) | 0 | 0 | 0 | 1 (9) | 0 | 0 |
| `fp8gemm_blockscale` | 6 | 6 (0) | 0 | 0 | 0 | 0 (0) | 0 | 0 |
| `mhc_seam` | 4 | 3 (3) | 1 | 0 | 0 | 3 (5) | 0 | 0 |
| `topk_per_row_decode` | 1 | 1 (1) | 1 | 0 | 0 | 0 (0) | 1 | 0 |
| `topk_per_row_prefill` | 1 | 1 (1) | 1 | 0 | 0 | 0 (0) | 1 | 0 |

## Top `s_waitcnt` Optimization Candidates (showing up to 50 of 942)

| Kernel File | CFG Proof | Dead | Relax | First Finding |
|---|---|---:|---:|---|
| `pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co` | `CfgSafe` | 0 | 86 | `RELAXABLE_WAITCNT` blk 6 `0x2a7c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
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
| `fmha_v4_fwd/MI300/fwd_hd128_fp8_sol_64x64.co` | `CfgSafe` | 14 | 27 | `RELAXABLE_WAITCNT` blk 0 `0x4600`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_i8fp8_sol_64x64.co` | `CfgSafe` | 14 | 27 | `RELAXABLE_WAITCNT` blk 0 `0x4600`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16_sparse_64x64.co` | `CfgRegSafe` | 9 | 7 | `RELAXABLE_WAITCNT` blk 0 `0x3800`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_fp8_sparse_64x64.co` | `CfgSafe` | 7 | 9 | `RELAXABLE_WAITCNT` blk 0 `0x3700`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v4_fwd/MI300/fwd_hd128_i8fp8_sparse_64x64.co` | `CfgSafe` | 7 | 9 | `RELAXABLE_WAITCNT` blk 0 `0x3800`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `mla/mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co` | `CfgRegSafe` | 7 | 7 | `DEAD_WAITCNT` blk 2 `0x2524`: `s_waitcnt lgkmcnt(0)` -> `remove (no-op: queues already drained below target)` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16fp8_sparse_64x64.co` | `CfgSafe` | 7 | 6 | `RELAXABLE_WAITCNT` blk 0 `0x3800`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `mla/mla_a8w8_qh16_qseqlen2_gqaratio16.co` | `CfgRegSafe` | 6 | 7 | `RELAXABLE_WAITCNT` blk 4 `0x28c8`: `s_waitcnt vmcnt(24)` -> `s_waitcnt vmcnt(25)` |
| `fmha_v3_bwd/bwd_hd192_odo_bf16.co` | `CfgSafe` | 0 | 12 | `RELAXABLE_WAITCNT` blk 3 `0x281c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v3_bwd/bwd_hd192_odo_bf16_group.co` | `CfgSafe` | 0 | 12 | `RELAXABLE_WAITCNT` blk 3 `0x2820`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v3_bwd/bwd_hd192_odo_fp16.co` | `CfgSafe` | 0 | 12 | `RELAXABLE_WAITCNT` blk 3 `0x281c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v3_bwd/bwd_hd192_odo_fp16_group.co` | `CfgSafe` | 0 | 12 | `RELAXABLE_WAITCNT` blk 3 `0x2820`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `mla/mla_a8w8_qh8_qseqlen1_gqaratio8_v1.co` | `CfgSafe` | 4 | 7 | `RELAXABLE_WAITCNT` blk 3 `0x22e0`: `s_waitcnt vmcnt(10)` -> `s_waitcnt vmcnt(11)` |
| `pa/pa_bf16_pertokenFp8_gqa8_2tg_4w_uhp.co` | `CfgSafe` | 6 | 5 | `RELAXABLE_WAITCNT` blk 3 `0x266c`: `s_waitcnt vmcnt(2)` -> `s_waitcnt vmcnt(3)` |
| `pa/pa_fp16_pertokenFp8_gqa8_2tg_4w_uhp.co` | `CfgSafe` | 6 | 5 | `RELAXABLE_WAITCNT` blk 3 `0x266c`: `s_waitcnt vmcnt(2)` -> `s_waitcnt vmcnt(3)` |
| `i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_112x256.co` | `CfgRegSafe` | 0 | 9 | `RELAXABLE_WAITCNT` blk 5 `0x2830`: `s_waitcnt vmcnt(18) lgkmcnt(0)` -> `s_waitcnt vmcnt(20) lgkmcnt(0)` |
| `fmha_v3_bwd/bwd_hd128_odo_bf16.co` | `CfgSafe` | 0 | 8 | `RELAXABLE_WAITCNT` blk 3 `0x2840`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v3_bwd/bwd_hd128_odo_bf16_group.co` | `CfgSafe` | 0 | 8 | `RELAXABLE_WAITCNT` blk 3 `0x2844`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v3_bwd/bwd_hd128_odo_fp16.co` | `CfgSafe` | 0 | 8 | `RELAXABLE_WAITCNT` blk 3 `0x2840`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmha_v3_bwd/bwd_hd128_odo_fp16_group.co` | `CfgSafe` | 0 | 8 | `RELAXABLE_WAITCNT` blk 3 `0x2844`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt nop` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_gelu_1tg_ps_32x320.co` | `CfgRegSafe` | 1 | 7 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_gelu_1tg_ps_32x384.co` | `CfgRegSafe` | 1 | 7 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_gelu_1tg_ps_32x448.co` | `CfgRegSafe` | 1 | 7 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_gelu_1tg_ps_32x512.co` | `CfgRegSafe` | 1 | 7 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |
| `fmoe/gelu/fmoe_bf16_pertokenInt8_g1u0_vs_gelu_1tg_ps_32x320.co` | `CfgRegSafe` | 1 | 7 | `RELAXABLE_WAITCNT` blk 3 `0x304c`: `s_waitcnt lgkmcnt(0)` -> `s_waitcnt lgkmcnt(4)` |

## LDS Alignment / Bank-Conflict Failures (showing up to 40 of 2)

| Kernel File | Misaligned | Conflicts | First LDS Issue |
|---|---:|---:|---|
| `topk_per_row_decode/asm_top_k_per_row_decode.co` | 23 | 0 | `AMDGPU_LDS_MISALIGNED` at `0x24cc` (ds_read2_b32) |
| `topk_per_row_prefill/asm_top_k_per_row_prefill.co` | 17 | 0 | `AMDGPU_LDS_MISALIGNED` at `0x2194` (ds_read2_b32) |

## Flagged Register Hazard Kernels (showing up to 50 of 513)

| Kernel File | Hazards | Blocks (Loops) | First Flagged Hazard |
|---|---:|---|---|
| `fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3.co` | 1394 | 89 (4) | blk 5 `0x2824` `v_and_b32` (pending=v9) |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 438 (8) | blk 78 `0x8900` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 586 (8) | blk 97 `0x9790` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 487 (8) | blk 87 `0x8fb0` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `pa/pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 641 (8) | blk 108 `0x9e40` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenFp8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 435 (8) | blk 77 `0x88b0` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenFp8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 583 (8) | blk 96 `0x9740` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenInt8_gqa16_1tg_4w_mtp_msk0.co` | 288 | 483 (8) | blk 87 `0x8f60` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `pa/pa_fp16_pertokenInt8_gqa16_1tg_4w_mtp_msk1.co` | 288 | 638 (8) | blk 108 `0x9df0` `v_mfma_i32_16x16x32_i8` (pending=v128,v129) |
| `fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3.co` | 190 | 184 (9) | blk 39 `0x3ad8` `buffer_load_dword` (pending=) |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk0.co` | 144 | 208 (6) | blk 16 `0x3600` `v_mov_b32` (pending=v17) |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk1.co` | 144 | 252 (6) | blk 16 `0x3600` `v_mov_b32` (pending=v17) |
| `pa/pa_fp16_noquant_gqa8_1tg_4w_mtp_msk0.co` | 144 | 188 (6) | blk 15 `0x3550` `v_mov_b32` (pending=v17) |
| `pa/pa_fp16_noquant_gqa8_1tg_4w_mtp_msk1.co` | 144 | 232 (6) | blk 15 `0x3550` `v_mov_b32` (pending=v17) |
| `mla/mla_dec_stage1_bf16_a16w16_subQ128_mqa128.co` | 134 | 129 (2) | blk 22 `0x2140` `global_load_lds_dword` (pending=) |
| `mla/mla_a16w16_qh16_m16x4_n16x1_coex0_mask1_ps.co` | 132 | 88 (3) | blk 15 `0x2d74` `global_load_lds_dword` (pending=) |
| `fmoe/situv2/fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x256.co` | 112 | 204 (4) | blk 62 `0x953c` `buffer_load_dword` (pending=) |
| `fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3.co` | 104 | 135 (6) | blk 62 `0x5010` `buffer_load_dwordx4` (pending=) |
| `fmoe/situv2/fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x192.co` | 96 | 169 (4) | blk 50 `0x8040` `buffer_load_dword` (pending=) |
| `pa/pa_bf16_pertokenFp8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 209 (6) | blk 129 `0xc7e4` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_bf16_pertokenFp8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 257 (6) | blk 151 `0xd6c8` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_bf16_pertokenInt8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 224 (6) | blk 139 `0xd114` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `pa/pa_bf16_pertokenInt8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 270 (6) | blk 160 `0xdff8` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenFp8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 207 (6) | blk 129 `0xc75c` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenFp8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 255 (6) | blk 151 `0xd640` `v_mfma_f32_16x16x32_fp8_fp8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenInt8_gqa8_1tg_4w_mtp_msk0.co` | 96 | 221 (6) | blk 138 `0xd08c` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `pa/pa_fp16_pertokenInt8_gqa8_1tg_4w_mtp_msk1.co` | 96 | 267 (6) | blk 159 `0xdf70` `v_mfma_i32_16x16x32_i8` (pending=v144,v145) |
| `fmoe/fmoe_fp8_blockscale_g1u1_novs_subGU_256.co` | 76 | 83 (4) | blk 20 `0x48f8` `buffer_load_dwordx4` (pending=) |
| `fmoe/fmoe_fp8_blockscale_g1u1_novs_subGU_256_ps.co` | 76 | 87 (5) | blk 23 `0x4c24` `buffer_load_dwordx4` (pending=) |
| `fmoe/fmoe_fp8_blockscale_g1u1_subGU_256.co` | 76 | 83 (4) | blk 20 `0x4910` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_gelu_1tg_32x256.co` | 76 | 85 (4) | blk 21 `0x4c34` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_gelu_1tg_ps_32x256.co` | 76 | 89 (5) | blk 24 `0x4d7c` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_novs_gelu_1tg_32x256.co` | 76 | 85 (4) | blk 20 `0x4c1c` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_novs_gelu_1tg_ps_32x256.co` | 76 | 89 (5) | blk 23 `0x4d64` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_32x256.co` | 76 | 85 (4) | blk 21 `0x4c34` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_bf16_blockscaleFp8_g1u1_vs_gelu_1tg_ps_32x256.co` | 76 | 89 (5) | blk 24 `0x4d7c` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_fp16_blockscaleFp8_g1u1_gelu_1tg_32x256.co` | 76 | 85 (4) | blk 21 `0x4c34` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_fp16_blockscaleFp8_g1u1_gelu_1tg_ps_32x256.co` | 76 | 89 (5) | blk 24 `0x4d7c` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_fp16_blockscaleFp8_g1u1_novs_gelu_1tg_32x256.co` | 76 | 81 (4) | blk 20 `0x4c1c` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_fp16_blockscaleFp8_g1u1_novs_gelu_1tg_ps_32x256.co` | 76 | 85 (5) | blk 23 `0x4d64` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_fp16_blockscaleFp8_g1u1_vs_gelu_1tg_32x256.co` | 76 | 81 (4) | blk 21 `0x4c34` `buffer_load_dwordx4` (pending=) |
| `fmoe/gelu/fmoe_fp16_blockscaleFp8_g1u1_vs_gelu_1tg_ps_32x256.co` | 76 | 85 (5) | blk 24 `0x4d7c` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_novs_silu_1tg_32x256.co` | 76 | 83 (4) | blk 20 `0x4bdc` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_novs_silu_1tg_ps_32x256.co` | 76 | 87 (5) | blk 23 `0x4d24` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_silu_1tg_32x256.co` | 76 | 83 (4) | blk 20 `0x4bf4` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_silu_1tg_ps_32x256.co` | 76 | 87 (5) | blk 23 `0x4d3c` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_32x256.co` | 76 | 83 (4) | blk 20 `0x4bf4` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x256.co` | 76 | 87 (5) | blk 23 `0x4d3c` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_fp16_blockscaleFp8_g1u1_novs_silu_1tg_32x256.co` | 76 | 79 (4) | blk 20 `0x4bdc` `buffer_load_dwordx4` (pending=) |
| `fmoe/silu/fmoe_fp16_blockscaleFp8_g1u1_novs_silu_1tg_ps_32x256.co` | 76 | 83 (5) | blk 23 `0x4d24` `buffer_load_dwordx4` (pending=) |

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

Five representative passing `.co` binaries across distinct operator families (`mhc_seam`, `fmha_v3_bwd`, `fmha_v4_fwd`, `fmoe`, `pa`) were audited end-to-end with live Lean kernel proof checking (`rooflean audit-amdgpu <target.co> --check-relax`). Every original CFG certificate and every relaxed-`s_waitcnt` CFG certificate compiled cleanly under `lake env lean` (`verdict=PROVED`, `relaxed_lean_proved=true`).

| Kernel File | Family | Instrs (Blks) | Verdict (`ProofTarget`) | Opt Findings | Sample Verified Relaxation | Live Lean Time | Relaxed Lean Proved |
|---|---|---:|---|---:|---|---:|---:|
| `mhc_seam/mhc_seam_gates_b40.co` | `mhc_seam` | 266 (7) | `PROVED` (`CfgSafe`) | 1 | blk 0 `0x1c70`: `s_waitcnt lgkmcnt(0)` -> `lgkmcnt(4)` | `2.327s` | `true` |
| `fmha_v3_bwd/bwd_hd64_odo_bf16.co` | `fmha_v3_bwd` | 467 (8) | `PROVED` (`CfgSafe`) | 4 | blk 3 `0x2820`: `s_waitcnt lgkmcnt(0)` -> `nop` | `2.092s` | `true` |
| `fmha_v4_fwd/MI300/fwd_hd128_fp8_sparse_64x64.co` | `fmha_v4_fwd` | 1,875 (41) | `PROVED` (`CfgSafe`) | 16 | blk 0 `0x3700`: `lgkmcnt(0)` -> `nop`; `0x373c` `DEAD_WAITCNT`; blk 6 `0x3df0`: `vmcnt(12)` -> `vmcnt(15)` | `10.011s` | `true` |
| `fmoe/silu/fmoe_fp16_pertokenFp8_g1u1_vs_tkw1_silu_1tg_32x128.co` | `fmoe` | 2,462 (49) | `PROVED` (`CfgSafe`) | 1 | blk 0 `0x2f08`: `s_waitcnt lgkmcnt(0)` -> `lgkmcnt(4)` | `19.619s` | `true` |
| `pa/pa_fp16_pertokenFp8_gqa8_2tg_4w.co` | `pa` | 2,785 (54) | `PROVED` (`CfgSafe`) | 1 | blk 3 `0x267c`: `s_waitcnt vmcnt(2)` -> `vmcnt(3)` | `17.194s` | `true` |

## `.co` -> `export-llm` Formalization & Triage Case Studies

Three real production binaries were exported into structured LLM formalization bundles (`context.json`, `prompt.md`, and `*_formalize_stub.lean`) via `rooflean export-llm`. All three generated `.lean` stubs compiled cleanly under `lake env lean` (`rc=0`).

| Kernel File | Instrs (Blks) | Verdict | Hazards / Waitcnt Opts | Stub `lake env lean` | Triage Finding from Counterexample Slice |
|---|---:|---|---:|---:|---|
| `fmha_v3_bwd/bwd_hd64_odo_bf16.co` | 467 (8) | `PROVED_CFG_SAFE` | 0 / 4 | `0` (`2.400s`) | Emits executable `CfgSafe` certificate directly + 4 provable `lgkmcnt(0) -> nop` waitcnt relaxations. |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16fp8.co` | 3,359 (92) | `FAIL` | 12 / 11 | `0` (`5.336s`) | Along path `[0, 5, 7, 8, 9, 10, 11, 12, 14, 15, 67]`, Block 12 issues 4 LDS-DMA loads (`0x3d10..0x3d70`) followed by 4 VGPR `buffer_load_dword`s into `v196..v199` (`0x3d90..0x3dd8`). Block 15 (`0x41cc`) issues `s_waitcnt vmcnt(4)` (draining only the older LDS-DMA ops, leaving `v196..v199` in flight) and conditionally branches (`0x41d8 s_cbranch_scc0 0x67ac`) into Block 67 (`label_anti_drain0_shared`), whose entry `0x67ac..0x67e4` immediately reads `v196..v199` via `v_perm_b32` with no intervening `s_waitcnt vmcnt(0)`. Either `s39 < s38` guarantees Block 67 is only entered after later loop-drained states (requiring a loop-trip / predicate refinement proof), or single-tile entry via `12 -> 14 -> 15 -> 67` lacks an explicit `vmcnt(0)` guard. |
| `fmha_v3_bwd/bwd_hd128_bf16_a16_rtz_pddv.co` | 4,680 (111) | `FAIL` | 2 / 0 | `0` (`21.265s`) | Straight-line entry Block 0 (`succs=[1]`, no branches/loops) issues `s_load_dword s96, s[0:1], 0x180` (`0x3eb0`, `c0021800 00000180`) and `s_load_dword s95, s[0:1], 0x240` (`0x3eb8`, `c00217c0 00000240`), then immediately re-issues byte-for-byte identical instructions at `0x3ec0` (`s96`) and `0x3ec8` (`s95`) before `0x3f10 s_waitcnt lgkmcnt(0)`. Confirmed duplicate kernarg prologue emission triggering SMEM WAW hazards in hardware FIFO order. |
