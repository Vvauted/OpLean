# OpLean NVIDIA Hopper (`sm_90a`) & Blackwell (`sm_100a`) Asynchronous Pipeline Audit Report

- **Corpus root**: `Open-Source Hopper/Blackwell Corpus (DeepGEMM, FlashAttention-3, FlashMLA)`
- **Formal semantics**: `OpLean/Sync/HopperCfg.lean` (asynchronous `wgmma` / `tcgen05` FIFO commit/wait queues, `wgmma.fence` register-ownership discipline, and TMA / `mbarrier` shared-memory stage ownership over cyclic CFGs)
- **Kernel checker**: `@checkHopperCfgTrieSafe_sound` (`[propext, Quot.sound]` only, zero `sorry`, zero `native_decide`)

## Executive Summary

| Metric | Count |
|---|---:|
| Total Hopper / Blackwell warpgroup kernels audited | 15 |
| Hopper `sm_90a` (`wgmma` + TMA/`mbarrier`) kernels | 9 |
| Blackwell `sm_100a` (`tcgen05` / UMMA + TMA/`mbarrier`) kernels | 6 |
| `HopperCfgSafe` verified | 15 |
| Live Lean 4 kernel `PROVED` (`Eq.refl true`) | 15 |
| Asynchronous hazard `FAIL` kernels | 0 |

## Per-Kernel Verification Table

| Kernel File | Arch | Kind | Blocks (Loops) | Async Ops (WGMMA / Wait / TMA) | Accum Groups | Verdict (Lean s) |
|---|---|---|---:|---|---:|---|
| `DeepGEMM/deep_gemm/include/deep_gemm/experimental/sm100_fp8_gemm_nt_segmented_k256.cuh` | `sm_100a` | `cuda_cute` | 3 (1) | 2 / 1 / 3 | 1 | `PROVED` (0.19s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_bf16_gemm.cuh` | `sm_100a` | `cuda_cute` | 3 (1) | 2 / 2 / 2 | 1 | `PROVED` (0.18s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh` | `sm_100a` | `cuda_cute` | 3 (1) | 1 / 1 / 2 | 1 | `PROVED` (0.19s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh` | `sm_100a` | `cuda_cute` | 3 (1) | 2 / 1 / 3 | 1 | `PROVED` (0.19s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh` | `sm_90a` | `cuda_cute` | 1 (0) | 1 / 1 / 1 | 1 | `PROVED` (0.18s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bmk_bnk_mn.cuh` | `sm_90a` | `cuda_cute` | 1 (0) | 1 / 1 / 1 | 1 | `PROVED` (0.17s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh` | `sm_90a` | `cuda_cute` | 1 (0) | 1 / 1 / 1 | 1 | `PROVED` (0.18s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` | `sm_90a` | `cuda_cute` | 1 (0) | 1 / 1 / 2 | 1 | `PROVED` (0.17s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_mqa_logits.cuh` | `sm_90a` | `cuda_cute` | 1 (0) | 1 / 1 / 0 | 1 | `PROVED` (0.17s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh` | `sm_90a` | `cuda_cute` | 1 (0) | 1 / 1 / 0 | 1 | `PROVED` (0.16s) |
| `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_tf32_hc_prenorm_gemm.cuh` | `sm_90a` | `cuda_cute` | 1 (0) | 1 / 2 / 1 | 1 | `PROVED` (0.16s) |
| `FlashMLA/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh` | `sm_100a` | `cuda_cute` | 1 (0) | 2 / 3 / 0 | 1 | `PROVED` (0.17s) |
| `FlashMLA/csrc/cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.cuh` | `sm_100a` | `cuda_cute` | 3 (1) | 2 / 5 / 1 | 1 | `PROVED` (0.18s) |
| `fa3_hopper/hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp` | `sm_90a` | `cuda_cute` | 1 (0) | 13 / 10 / 3 | 5 | `PROVED` (0.21s) |
| `fa3_hopper/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | `sm_90a` | `cuda_cute` | 1 (0) | 12 / 13 / 18 | 2 | `PROVED` (0.23s) |
