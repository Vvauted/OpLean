# OpLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report

- **Upstream corpus**: `https://github.com/ROCm/aiter` (commit `5bb98ce`, `hsa/gfx942`, `1,506` precompiled HSACO `.co` binaries)
- **ISA & pipeline ground truth**:
  - Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, `1,150` instructions, `32` encodings)
  - Asynchronous scoreboard FIFOs (`vmcnt` / `lgkmcnt`) + CDNA3 `FeatureVmemWriteVgprInOrder` (`ScoreboardCore.nonVmRegPending` / `FastCfgCert.checkCfgTrieSafe_sound` / `FastCfgCert.checkCfgTrieRegSafe_sound`)
  - Synchronous CDNA3 (`gfx942`, `SIDPGFX942FullSpeedModel`) software `s_nop` wait-state hazards (`HardwareHazards.checkCfgNopTrieSafe_sound`)
  - Zero-TCB in-kernel 32-bit `.text` machine-word decoding (`Cdna3FullIsaSpec` + `BinaryLifters`) and exact `MOP = MFP` counterexample refutation (`Completeness.checkRegFailWitness_not_cfgRegSafe`)
- **Axiom footprint**: Pure constructive Lean 4 kernel proofs (`[propext, Quot.sound]` only — zero `Classical.choice`, zero `sorry`, zero `native_decide`)

## Executive Summary

| Metric | Count |
|---|---:|
| Total kernels audited | 1506 |
| 100% instruction decode | 1506 |
| Incomplete decode (`< 100%`) | 0 |
| Live Lean 4 kernel `PROVED` (`100%` of passing kernels, `Eq.refl true`, `[propext, Quot.sound]`) | 1145 |
| — `PROVED` `CfgSafe` (`23` also proving `CfgNopSafe`) | 619 |
| — `PROVED` `CfgRegSafe` (`74` also proving `CfgNopSafe`) | 526 |
| Zero-TCB `BinaryLifters` `.text` -> CFG equivalence verified (`100%` of `PROVED` kernels) | 1503 |
| `CfgSafe` (full register + LDS barrier safety on decoded CFG) | 621 |
| `CfgRegSafe` (unconditional reg RAW/WAW safety on decoded CFG) | 1147 |
| `CfgNopSafe` (CDNA3 synchronous `s_nop` wait-state safety) | 145 |
| Register hazard `FAIL` kernels | 359 |
| Register hazard `FAIL` kernels with `100%` verified `FailWitness` (`¬ CfgRegSafe`) | 359 |
| Individual register hazard sites verified by `checkRegFailWitness == true` (`100.0%`) | 15887 / 15887 |
| Synchronous `s_nop` hazard kernels (`nop_hazard_count > 0`) | 1361 |
| Total synchronous `s_nop` hazard sites across corpus | 170846 |
| Corrupted AMDHSA `.kd` mid-instruction entry binaries (`AMDGPU_KD_ENTRY_MISMATCH`) | 2 |
| Guarded indirect-branch binaries (`AMDGPU_INDIRECT_BRANCH`) | 2 |
| Decode / parse / Lean kernel `ERROR` kernels | 0 |
| Register spills (`scratch_bytes > 0` or `scratch_*`) | 0 |
| Kernels with `DEAD`/`RELAXABLE_WAITCNT` candidates | 1093 |
| Total `DEAD_WAITCNT` candidates | 2151 |
| Total `RELAXABLE_WAITCNT` candidates | 9913 |
| LDS alignment / bank-conflict failures | 0 |
| Occupancy gaps (`used_waves > elf_waves`, `LDS < 64KB`) | 36 |

## Formal Verification Architecture, Benchmarks & Hardware Coverage

### 1. Zero-Mathlib Constructive Kernel Proofs Across All 1,145 Passing Kernels

By isolating propositional scoreboard and CFG semantics in zero-Mathlib `OpLean/AMDGPU/ScoreboardCore.lean` and proving invariant soundness over compact 3-field `UInt64` bitmask slots, single-pass `maskExecBlockSafe`, and pre-built `.node` constructor `PosTrie`s (`OpLean/AMDGPU/FastCfgCert.lean`), **all `1,145 / 1,145` (`100.0%`) passing kernels** across `hsa/gfx942` were live-checked inside Lean 4's kernel (`287` striped 4-kernel batches across `5` dynamic workers in `~86.5` wall-clock minutes = `4.53s` effective throughput per proved kernel; worker-amortized median `18.75s`, mean `21.58s`, max `56.09s`, `0` errors).

Single-kernel end-to-end benchmarks (`oplean audit-amdgpu --check-relax`, proving both the original `.co` CFG + `s_nop` certificate where `CfgNopSafe` holds and the relaxed `s_waitcnt` CFG certificate, plus optional `--certify-binary` zero-TCB raw-word proof):

| Kernel Binary (`hsa/gfx942/`) | Theorem Proved | Instrs | Blocks | Verified `waitcnt` Opts | `relaxed_proved` | CFG Lean Time | `--certify-binary` Time |
|---|---|---:|---:|---:|---|---:|---:|
| `fmha_v3_bwd/bwd_hd64_odo_bf16.co` | `CfgSafe ∧ CfgNopSafe` | 467 | 8 | 4 | `true` | 7.48s | 20.76s |
| `all_reduce.co` | `CfgSafe` | 763 | 97 | 8 | `true` | 17.19s | 41.44s |
| `i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_112x256.co` | `CfgRegSafe` | 1111 | 26 | 9 | `true` | 3.61s | 65.77s |
| `bf16gemm/bf16gemm_fp32bf16_tn_32x64_splitk_clean.co` | `CfgRegSafe` | 1519 | 84 | 1 | `true` | 3.87s | 74.74s |
| `mhc_seam/mhc_seam_v3_b2.co` | `CfgSafe ∧ CfgNopSafe` | 1738 | 31 | 2 | `true` | 11.96s | 106.58s |
| `fmha_v3_bwd/bwd_hd192_128_bf16_causal_br_rtna_pssk.co` | `CfgRegSafe ∧ CfgNopSafe` | 4425 | 90 | 73 | `true` | 85.13s | — |
| `pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co` | `CfgSafe` | 10223 | 174 | 86 | `true` | 24.18s | — |

### 2. Zero-TCB In-Kernel Binary-to-CFG Lifting (`BinaryLifters.lean`)

To remove the host ELF/disassembler frontend from the Trusted Computing Base, `OpLean/AMDGPU/Cdna3FullIsaSpec.lean` and `OpLean/AMDGPU/BinaryLifters.lean` decode raw 32-bit little-endian `.text` words, split basic blocks at branch targets, resolve `s_branch` / `s_cbranch_*` PC-relative `SIMM16` targets, reject indirect branches (`s_setpc_b64` / `s_swappc_b64`), and lift directly to `(SbCfg, NopCfg)` inside Lean 4's kernel (`checkBinaryFullHardwareTrieSafe_sound`, `checkBinaryRegAndNopTrieSafe_sound`, `checkBinarySbTrieSafe_sound`, `checkBinarySbRegTrieSafe_sound`):

- **`1,503 / 1,506` (`99.80%`)** of the entire corpus — and **`1,145 / 1,145` (`100.0%`) of all `PROVED` kernels** — satisfy `liftWordsToCfgs == some (ir.toSbCfg, nopCfg)`.
- The **only 3 binaries** rejected by `liftWordsToCfgs` are:
  1. `topk_per_row_decode/asm_top_k_per_row_decode.co` and `topk_per_row_prefill/asm_top_k_per_row_prefill.co` (`2` indirect-branch kernels, soundly rejected by `isIndirectBranchWord`), and
  2. `fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3.co` (`1` corrupted `.kd` descriptor entering at mid-instruction `0x2f80` with a loop back-edge to `0x2f74 < 0x2f80`, flagged alongside its sibling `..._16x128_flat_pf3.co` by `AMDGPU_KD_ENTRY_MISMATCH`).

### 3. Zero-Abstract-False-Positive Witness Exactness (`Completeness.lean`)

`OpLean/AMDGPU/Completeness.lean` proves that scoreboard slot union distributes *without loss of precision* over `push`, `take` (`s_waitcnt`), and register-membership queries (`slotHasReg_slotJoin`, `exactQueueJoin_push`, `exactQueueJoin_take`, establishing `MOP = MFP` on the CFG graph), and provides a constructive path-refutation checker (`checkRegFailWitness_not_cfgRegSafe : checkRegFailWitness cfg w = true → ¬ CfgRegSafe cfg`, `checkAuditRegCertificate_dichotomy`):

- **`359 / 359` (`100.0%`)** of register-hazard `FAIL` kernels — and **`15,887 / 15,887` (`100.0%`)** of individual flagged register-hazard sites — verify `checkRegFailWitness == true`, constructively proving the existence of a concrete `CfgReachable` path triggering the exact RAW/WAW violation (`¬ CfgRegSafe`).
- Consequently, **zero** flagged register hazards arise from abstract-domain lossiness; every single warning is guaranteed to be a genuine race unless the concrete CFG path is dynamically unreachable due to scalar branch predicates (and `oplean export-llm` emits a machine-checked `theorem cfg_not_reg_safe : ¬ CfgRegSafe kernelCfg` in `ProofStub.lean`).

### 4. Synchronous CDNA3 (`gfx942`) Software `s_nop` Hazard Breakdown (`HardwareHazards.lean`)

Formalizing `gfx942` (`SIDPGFX942FullSpeedModel`, `HasGFX940Insts = true`, `IsGFX950 = false`) countdown hazards per AMD CDNA3 ISA §4.5 and LLVM `GCNHazardRecognizer.cpp` shows `145` `CfgNopSafe` kernels (`97` `PROVED` as `Cfg*Safe ∧ CfgNopSafe`) and `1,361` kernels with `170,846` missing software `s_nop` wait-state sites:

| Hazard Code | CDNA3 (`gfx942`) Hardware Rule | Required Wait States | Flagged Kernels | Flagged Sites |
|---|---|---:|---:|---:|
| `AMDGPU_SNOP_VALU_SGPR_VMEM` | `VALU` writes `SGPR` (`v_readlane_b32`) -> `VMEM` reads `SGPR` (`srsrc`/`soffset`) | 5 | 3 | 56 |
| `AMDGPU_SNOP_VGPR_DPP` | `VALU` writes `VGPR` -> `VALU DPP` reads `VGPR` | 2 | 119 | 5118 |
| `AMDGPU_SNOP_MFMA_VALU` | `4`-pass XDL `v_mfma_*` writes `VGPR`/`AGPR` -> `VALU`/`DPP`/`DS` reads (`NumPasses + 3`) | 7 | 150 | 3680 |
| `AMDGPU_SNOP_M0` | `SALU` writes `M0` -> `VMEM LDS DMA` (`buffer_load_* lds`) | 1 | 1198 | 22504 |
| `AMDGPU_SNOP_VALU_SGPR_VALU` | `VALU` writes `SGPR`/`VCC` -> `VALU` reads `SGPR`/`VCC` (`gfx942` removed interlock) | 2 | 1126 | 139488 |

## Breakdown by Operator Family

| Operator Family | Total | `PROVED` | `CfgRegSafe` (`CfgSafe`) | `CfgNopSafe` (`s_nop` Haz) | `FAIL` | `ERROR` | Spills | Waitcnt Opts (Kernels/Items) | LDS Fails |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fmoe` | 845 | 646 | 646 (520) | 1 (844) | 199 | 0 | 0 | 721 (8311) | 0 |
| `fmha_v3_bwd` | 204 | 153 | 153 (12) | 128 (76) | 51 | 0 | 0 | 92 (1940) | 0 |
| `fmoe_2stages` | 186 | 186 | 186 (0) | 0 (186) | 0 | 0 | 0 | 132 (132) | 0 |
| `fmha_v3_fwd` | 56 | 24 | 24 (0) | 0 (56) | 32 | 0 | 0 | 32 (176) | 0 |
| `pa` | 56 | 25 | 25 (25) | 6 (50) | 31 | 0 | 0 | 31 (599) | 0 |
| `(root)` | 45 | 31 | 31 (28) | 4 (41) | 14 | 0 | 0 | 29 (185) | 0 |
| `mla` | 27 | 8 | 8 (1) | 1 (26) | 19 | 0 | 0 | 27 (179) | 0 |
| `topksoftmax` | 24 | 24 | 24 (24) | 0 (24) | 0 | 0 | 0 | 0 (0) | 0 |
| `bf16gemm` | 22 | 22 | 22 (0) | 0 (22) | 0 | 0 | 0 | 5 (5) | 0 |
| `fmha_v4_fwd` | 20 | 8 | 8 (6) | 0 (20) | 12 | 0 | 0 | 20 (523) | 0 |
| `i8gemm` | 9 | 9 | 9 (0) | 0 (9) | 0 | 0 | 0 | 1 (9) | 0 |
| `fp8gemm_blockscale` | 6 | 6 | 6 (0) | 0 (6) | 0 | 0 | 0 | 0 (0) | 0 |
| `mhc_seam` | 4 | 3 | 3 (3) | 3 (1) | 1 | 0 | 0 | 3 (5) | 0 |
| `topk_per_row_decode` | 1 | 0 | 1 (1) | 1 (0) | 1 | 0 | 0 | 0 (0) | 0 |
| `topk_per_row_prefill` | 1 | 0 | 1 (1) | 1 (0) | 1 | 0 | 0 | 0 (0) | 0 |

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

## Flagged Synchronous `s_nop` Wait-State Hazard Kernels (showing up to 50 of 1361)

| Kernel File | `s_nop` Hazards | `CfgRegSafe` | First Flagged `s_nop` Hazard |
|---|---:|---|---|
| `fmha_v4_fwd/MI300/fwd_hd128_i8fp8_sol_256x64.co` | 710 | `false` | `AMDGPU_SNOP_M0` blk 9 `0x393c` `buffer_load_dword` |
| `fmha_v4_fwd/MI300/fwd_hd128_fp8_sol_256x64.co` | 638 | `false` | `AMDGPU_SNOP_M0` blk 9 `0x4844` `buffer_load_dword` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen64_msk1_ps.co` | 532 | `false` | `AMDGPU_SNOP_VGPR_DPP` blk 18 `0x3bd8` `v_mul_f32` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen64_msk1_ps.co` | 532 | `false` | `AMDGPU_SNOP_VGPR_DPP` blk 19 `0x3e10` `v_mul_f32` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16fp8_sol_256x64.co` | 526 | `false` | `AMDGPU_SNOP_M0` blk 9 `0x4844` `buffer_load_dword` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16_sol_256x64.co` | 514 | `false` | `AMDGPU_SNOP_M0` blk 9 `0x4844` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd192x128_bf16_causal_rtna.co` | 473 | `true` | `AMDGPU_SNOP_M0` blk 6 `0x3858` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd192x128_bf16_causal_rtna_group.co` | 473 | `true` | `AMDGPU_SNOP_M0` blk 8 `0x38d0` `buffer_load_dword` |
| `fmha_v3_fwd/MI300/fwd_hd192x128_bf16_causal_rtna.co` | 467 | `true` | `AMDGPU_SNOP_M0` blk 6 `0x3858` `buffer_load_dword` |
| `fmha_v3_fwd/MI300/fwd_hd192x128_bf16_causal_rtna_group.co` | 467 | `true` | `AMDGPU_SNOP_M0` blk 8 `0x38d0` `buffer_load_dword` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16fp8_sol_64x64.co` | 451 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 10 `0x4b20` `v_cndmask_b32` |
| `fmha_v4_fwd/MI300/fwd_hd128_fp8_sol_64x64.co` | 451 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 10 `0x4b30` `v_cndmask_b32` |
| `fmha_v4_fwd/MI300/fwd_hd128_i8fp8_sol_64x64.co` | 451 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 10 `0x4b30` `v_cndmask_b32` |
| `fmha_v4_fwd/MI300/fwd_hd128_i8fp8_sparse_256x64.co` | 440 | `false` | `AMDGPU_SNOP_M0` blk 2 `0x3848` `buffer_load_dword` |
| `fmha_v4_fwd/MI300/fwd_hd128_bf16_sol_64x64.co` | 439 | `true` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 28 `0x5810` `v_cndmask_b32` |
| `fmha_v4_fwd/MI300/fwd_hd128_i8fp8.co` | 439 | `false` | `AMDGPU_SNOP_M0` blk 7 `0x3a14` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_160x64_bshuffle_splitk.co` | 420 | `true` | `AMDGPU_SNOP_M0` blk 12 `0x3138` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_160x64_bshuffle_splitk_clean.co` | 420 | `true` | `AMDGPU_SNOP_M0` blk 20 `0x3344` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd128_fp8_causal.co` | 417 | `false` | `AMDGPU_SNOP_M0` blk 7 `0x40b0` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd128_fp8_causal_group.co` | 417 | `false` | `AMDGPU_SNOP_M0` blk 9 `0x4130` `buffer_load_dword` |
| `fmha_v3_fwd/MI300/fwd_hd128_fp8_causal.co` | 401 | `false` | `AMDGPU_SNOP_M0` blk 7 `0x40ac` `buffer_load_dword` |
| `fmha_v3_fwd/MI300/fwd_hd128_fp8_causal_group.co` | 401 | `false` | `AMDGPU_SNOP_M0` blk 9 `0x412c` `buffer_load_dword` |
| `pa/pa_bf16_perblockFp8_blk1024_1tg_4w_qlen48_msk1_ps.co` | 399 | `true` | `AMDGPU_SNOP_VGPR_DPP` blk 17 `0x3850` `v_mul_f32` |
| `pa/pa_bf16_pertokenFp8_gqa16_1tg_4w_qlen48_msk1_ps.co` | 399 | `true` | `AMDGPU_SNOP_VGPR_DPP` blk 17 `0x3a88` `v_mul_f32` |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk0.co` | 397 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 13 `0x31e4` `v_cndmask_b32` |
| `pa/pa_bf16_noquant_gqa8_1tg_4w_mtp_msk1.co` | 397 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 13 `0x31e4` `v_cndmask_b32` |
| `fmha_v3_fwd/MI308/fwd_hd192x128_bf16_rtna.co` | 393 | `true` | `AMDGPU_SNOP_M0` blk 3 `0x3760` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd192x128_bf16_rtna_group.co` | 393 | `true` | `AMDGPU_SNOP_M0` blk 3 `0x37d8` `buffer_load_dword` |
| `fmha_v3_fwd/MI300/fwd_hd192x128_bf16_rtna.co` | 387 | `true` | `AMDGPU_SNOP_M0` blk 3 `0x3760` `buffer_load_dword` |
| `fmha_v3_fwd/MI300/fwd_hd192x128_bf16_rtna_group.co` | 387 | `true` | `AMDGPU_SNOP_M0` blk 3 `0x37d8` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd128_bf16_causal_rtna.co` | 376 | `false` | `AMDGPU_SNOP_M0` blk 6 `0x37e8` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd128_bf16_causal_rtna_group.co` | 376 | `false` | `AMDGPU_SNOP_M0` blk 8 `0x3868` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_96x64_pf3_splitk.co` | 372 | `true` | `AMDGPU_SNOP_M0` blk 11 `0x30cc` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_96x64_splitk_clean.co` | 372 | `true` | `AMDGPU_SNOP_M0` blk 19 `0x3298` `buffer_load_dword` |
| `fmha_v4_fwd/MI300/fwd_hd128_fp8_sparse_256x64.co` | 368 | `false` | `AMDGPU_SNOP_M0` blk 2 `0x384c` `buffer_load_dword` |
| `fmha_v4_fwd/MI300/fwd_hd128_fp8.co` | 367 | `false` | `AMDGPU_SNOP_VALU_SGPR_VALU` blk 7 `0x3a8c` `v_cndmask_b32` |
| `pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co` | 363 | `true` | `AMDGPU_SNOP_VGPR_DPP` blk 0 `0x2210` `v_mov_b32` |
| `fmha_v3_fwd/MI300/fwd_hd128_bf16_causal_rtna.co` | 362 | `false` | `AMDGPU_SNOP_M0` blk 6 `0x37e4` `buffer_load_dword` |
| `fmha_v3_fwd/MI300/fwd_hd128_bf16_causal_rtna_group.co` | 362 | `false` | `AMDGPU_SNOP_M0` blk 8 `0x3864` `buffer_load_dword` |
| `pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen2_msk1.co` | 348 | `true` | `AMDGPU_SNOP_VGPR_DPP` blk 8 `0x2bd4` `v_mul_f32` |
| `pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen3_msk1.co` | 348 | `true` | `AMDGPU_SNOP_VGPR_DPP` blk 8 `0x2bdc` `v_mul_f32` |
| `mla/mla_a16w16_qh16_m32x4_n16x1_coex0_mask1.co` | 339 | `false` | `AMDGPU_SNOP_M0` blk 21 `0x20e4` `buffer_load_dword` |
| `mla/mla_pfl_bf16_a16w16_causal_subQ128_mqa128.co` | 339 | `false` | `AMDGPU_SNOP_M0` blk 21 `0x20e8` `buffer_load_dword` |
| `mla/mla_pfl_bf16_a16w16_causal_subQ16_mqa16.co` | 339 | `false` | `AMDGPU_SNOP_M0` blk 21 `0x20e4` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_128x64_bshuffle_splitk.co` | 336 | `true` | `AMDGPU_SNOP_M0` blk 11 `0x3088` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_128x64_bshuffle_splitk_clean.co` | 336 | `true` | `AMDGPU_SNOP_M0` blk 19 `0x3274` `buffer_load_dword` |
| `bf16gemm/bf16gemm_fp32bf16_tn_80x64_splitk_clean.co` | 330 | `true` | `AMDGPU_SNOP_M0` blk 19 `0x3230` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd192x128_bf16_causal_rtne.co` | 313 | `true` | `AMDGPU_SNOP_M0` blk 6 `0x3858` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd192x128_bf16_causal_rtne_group.co` | 313 | `true` | `AMDGPU_SNOP_M0` blk 8 `0x38d0` `buffer_load_dword` |
| `fmha_v3_fwd/MI308/fwd_hd192x128_bf16_causal_rtz.co` | 313 | `true` | `AMDGPU_SNOP_M0` blk 6 `0x3858` `buffer_load_dword` |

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

## Red-Team Verified Upstream Bug Findings (5 Issue Classes in `reports/aiter_github_issues_draft.md`)

Multi-agent adversarial binary verification (checking raw instruction words, ELF `.kd` entry offsets, `VGPR`/`AGPR` `ACC` bits, scalar loop/branch guards, `EXEC` mask liveness, asynchronous `s_waitcnt` FIFOs, and CDNA3 synchronous `s_nop` rules) confirmed **five** distinct upstream bug families (ready-to-file issue writeups in `reports/aiter_github_issues_draft.md`):

1. **`fmha_v3_bwd/*dq_convert*.co` (24 kernels — Missing `s_waitcnt lgkmcnt(0)` on `DS -> VMEM` RAW)**:
   - Affects all `{hd64, hd128, hd192} × {bf16_rtna, bf16_rtne, bf16_rtz, fp16} × {non-group, _group}` acyclic transpose-and-convert kernels (`0` loops; 4/8/12 stages per kernel).
   - Each stage issues 2-way bank-conflicted intra-wave `ds_read_b32 v16/v17` (or `v18/v19`) followed only by `s_barrier` + `s_nop 1` + 5–6 ALU ops before `buffer_store_dword` (`s_waitcnt` is placed *after* the global stores). Because `s_barrier` does not drain `lgkmcnt` and CDNA3 provides no VGPR dependency interlock, `32/64` lanes per store risk writing pre-transpose `dQ` values.
2. **`fmha_v4_fwd/MI300/fwd_hd128_*_{sparse,sol}_256x64.co` (8 kernels — Unawaited VMEM RAW/WAW & `E4M3FNUZ` `NaN` Poisoning)**:
   - When `s_kv_seq_len > 0` (`s7 > 0`) and a query tile has `0` active KV blocks (`s78 == 0`, explicitly supported by the prologue LUT clamping guard), `0x4408: s_waitcnt vmcnt(4)` (or `vmcnt(8)`) drains only the 4 older LDS loads and branches (`0x4414: s_cbranch_scc0 0x6cf4`) into `label_anti_drain0_shared` while 4–8 VGPR loads (`v196..v199` / `v204..v207` / `v212..v215, v220..v223`) remain in flight.
   - `label_anti_drain0_shared` immediately reads and overwrites those uninitialized VGPRs (`v_perm_b32`), feeds them through LDS (`ds_write_b32`) into `v_mfma_f32_32x32x16_fp8_fp8` (in the 6 FP8 variants) or `v_mfma_f32_32x32x8_bf16`, poisoning output tiles with `NaN` whenever stale physical VGPRs contain byte `0x80` (e.g., `-0.0f` or `-1.0f`, which decodes to `NaN` in `gfx942` `E4M3FNUZ`/`E5M2FNUZ`, yielding `0.0 * NaN = NaN`).
3. **`fmoe` `192`-Wide `g1u1` Kernels (88 kernels — Off-by-One VGPR Collision on `v44`)**:
   - Affects `80` `*g1u1*32x192.co` + `8` `*g1u1*subGU_192*.co` (`43` in `fmoe/gelu/`, `43` in `fmoe/silu/`, `2` in `hsa/gfx942/` root).
   - Cross-tile comparison (`32x128`: `v42..v43` vs `v44`; `32x192`: `v43..v44` vs `v44`; `32x256`: `v44..v45` vs `v46`; `32x320`: `v47..v48` vs `v50`) proves an off-by-one scratch-VGPR base bug unique to `N = 192`. An unawaited `buffer_load_dword v44` (`ACC=0` -> VGPR `v44`; deterministically OOB on `s34=768 < v11=1024..2044`, which still asynchronously writes `0x00000000` back to `v44` via `vmcnt`) races against `v_lshrrev_b32 v44` / `v_and_b32 v44` (`0x350c..0x3534`, while `vmcnt >= 23` before `0x354c: s_waitcnt vmcnt(12)`) computing permanent LDS swizzle bases `v3` and `v4` reused across 96 static epilogue LDS ops feeding 64 static `global_atomic_pk_add_bf16` stores.
4. **`fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_{16x128_flat_pf3,emsort_16x128_pf3}.co` (2 kernels — Malformed AMDHSA `.kd` `0x1100` Entry Offset, Nominal `0x2f80` vs `0x2f00` `.text`)**:
   - Both ELF binaries place `.rodata` (`*.kd`) at `0x1e80` and `.text` (`STT_FUNC`) at `0x2f00` (`delta = 0x1080`), yet hardcode `kernel_code_entry_byte_offset` (`kd + 0x10`) to `0x1100` (`0x1e80 + 0x1100 = 0x2f80`, violating the AMDHSA 256-byte entry alignment ABI and pointing 4 bytes into an 8-byte `s_load_dword` at `0x2f7c..0x2f83`). On `gfx942`, `COMPUTE_PGM_LO >> 8` currently truncates `0x2f80` back to `0x2f00` only because `.rodata`'s low byte is `0x80` (`< 0x100`), breaking debuggers/analyzers and risking a 256-byte prologue skip (`0x3000`) if `.rodata` shifts by `+128` bytes.
5. **Missing CDNA3 (`gfx942`) Software `s_nop` Wait States in Hand-Written ASM Kernels (`1,361` kernels / `170,846` sites)**:
   - Most critically, `allreduce_{layernorm,rmsnorm,rmsnorm_qnt}_N8192.co` (`3` kernels / `56` sites) place only `2` SALU instructions instead of the mandatory **`5` wait states** (`AMDGPU_SNOP_VALU_SGPR_VMEM`) between `v_readlane_b32 s8, v235, 32` (IPC peer buffer descriptor low word) and `buffer_store_dwordx4 ..., s[8:11], 0 offen`, alongside missing `s_nop`s for `VALU -> DPP` (`119` kernels), 4/8-pass XDL `v_mfma -> VALU` (`150` kernels under LLVM `SIInstrInfo::getNumWaitStates`; `113` kernels / `2,758` sites even counting `P`-pass MFMA issue intervals as `P` cycles), `SALU M0 -> VMEM LDS DMA` (`1,198` kernels), and `gfx942`'s removed `VALU SGPR -> VALU` interlock (`1,126` kernels).

## Codegen Cleanup & Triage Notes (Non-Race / Unreachable / Soundness Guards)

- **Formalizing `FeatureVmemWriteVgprInOrder` unlocked +153 provably safe kernels (`994 -> 1,147` `CfgRegSafe`, `76.16%`)**: Modeling CDNA3 in-order VGPR writeback across same-pipeline VMEM loads (`ScoreboardCore.nonVmRegPending`) eliminated all 150 benign `fmoe` `multix`/`g1u0` `v16`/`v17` VMEM→VMEM WAW flags as well as `all_reduce.co` and `allreduce_{layernorm,rmsnorm,rmsnorm_qnt}_N8192.co`, upgrading them to machine-checkable `CfgSafe` / `CfgRegSafe` proofs while preserving cross-pipeline LGKM→VMEM and VMEM→VALU WAW detection.
- **`mhc_seam/mhc_seam_v4s.co` (Codegen `vmcnt(63)` Clamping & Hardware Stall Defect)**: Emits 101 consecutive MUBUF loads followed by `9×` `0xbf8ccf7f` (`s_waitcnt vmcnt(63)`), where the assembler/generator clamped `vmcnt(97..65)` to the 6-bit architectural ceiling `63` (creating ~38 hardware issue stalls and 9 dead waits; group 9 at `0x2674` sits 65 VMEM ops after load `#41`, 2 ops outside the 63-op strict FIFO window).
- **`fmha_v3_bwd/bwd_hd128_bf16_a16_rt{na,ne,z}_pddv.co` (3 kernels — Duplicate SMEM Loads)**: Emits duplicate back-to-back `s_load_dword` pairs to `s21`/`s27` (`0x3eb0`/`0x3ec0` and `0x3eb8`/`0x3ec8`) from identical scalar addresses before `0x3f10: s_waitcnt lgkmcnt(0)` (benign codegen redundancy).
- **Dense `fmha_v4_fwd/MI300/fwd_hd128_{bf16,bf16fp8,fp8,i8fp8}.co` (4 kernels — Unreachable Bypass Edge)**: Unlike the 8 `_sparse_` / `_sol_` `256x64` siblings, the 4 dense variants compute `s38 = s7 + 32` after an early exit on `s7 <= 0` (`s_kv_seq_len <= 0`), making the `0`-iteration branch into `label_anti_drain0_shared` dynamically unreachable.
- **`topk_per_row_{decode,prefill}` (2 kernels — Sound Indirect-Branch Guard)**: Both kernels pass `cfg_safe = true`, `cfg_reg_safe = true`, and `cfg_nop_safe = true` on decoded blocks (`0` register hazards, `0` `s_nop` hazards, `0` LDS alignment/bank-conflict failures), and are conservatively marked `FAIL` (`AMDGPU_INDIRECT_BRANCH`) so OpLean never emits closed-world CFG proof certificates when indirect jumps are present (`1,145` live-Lean `PROVED` certificates + `359` witness-refuted register-hazard `FAIL` + `2` indirect-branch guards = `1,506` total).
