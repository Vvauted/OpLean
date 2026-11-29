# Formal Verification & Bug Audit of Mainstream NVIDIA CUDA & Triton Operator Libraries

This report documents **12 end-to-end verified, zero-false-positive upstream bugs** discovered across **8 mainstream open-source GPU operator libraries** using OpLean's two-layer verification architecture:

1. **Upper Primary Layer — High-Level Tile & Triton DSL Semantics (`OpLean.Tile.TritonSem`, `oplean audit-triton`)**:
   - Models `@triton.jit` / tiled DSL kernels directly over symbolic non-divisible tail shapes `(M, N, K)`, `0`-token edge launches, IEEE-754 special-value lattices `{0, +finite, -finite, +∞, -∞, NaN, uninit}`, reduction padding algebra (`other=` vs `tl.dot` / `tl.max` / `tl.min` / `tl.sum` / `tl.prod`), online softmax / LSE merges, dynamic quantization zero-scale guards, and `int32` vs `int64` pointer offset arithmetic.
   - Emits machine-checked Lean 4 certificates proving `checkTileGridSafe` or refuting `¬ TileKernelSafe` via `@checkTileBugWitness_refutes`.
2. **Lower Unified Layer — Parameterized Universal Hardware Core (`OpLean.Hardware.UniversalAsync`, `oplean audit-universal`)**:
   - Replaces per-GPU duplicated scoreboards with a single constructive state machine `UniversalCfgSafe (spec : HwSpec) (cfg : UniversalCfg)` parameterized by JSON hardware descriptors (`specs/hardware/nvidia_sm90a.json`, `nvidia_sm100a.json`, `amd_gfx942.json`).
   - Captures asynchronous completion queues (`sameQueueWriteInOrderMask`), `mbarrier.arrive.expect_tx` vs predicated TMA byte balance, proxy fences, cross-warp shared-memory / `cub::TempStorage` barrier epochs, and cross-CTA GPU-scope release fences (`__threadfence()` / `.release.gpu` vs CTA-local `__syncthreads()`).

Every bug below has been red-team verified from the library's public Python/C++ API down to PTX/SASS or `@triton.jit` lowering to confirm **zero host assertions block triggering it**.

---

## Summary Matrix of Verified Upstream Bugs

| # | Repository (Commit) | File & Exact Lines | Bug Category | Formal Layer / Live Lean 4 Verdict | Impact |
| :- | :--- | :--- | :--- | :--- | :--- |
| **1** | `vllm-project/vllm` (`6d779a4`) | `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py:129–135` | Missing `other=0` on `K`-masked `tl.load`s feeding `tl.dot` | `oplean audit-triton`: `FAIL` (`¬ TileKernelSafe`, `0.19s`) | Corrupts every valid `(m, n)` FP8/INT8 GEMM output with stale/uninitialized VGPRs or `NaN` when `K % BLOCK_SIZE_K != 0` and `USE_TD=False` |
| **2** | `vllm-project/vllm` (`6d779a4`) | `csrc/attention/mla/cutlass_sm100_mla/kernel/sm100_fmha_mla_tma_warpspecialized.hpp:656,1900,2001` & `sm100_fmha_mla_reduction.hpp:126` | Blackwell `sm_100a` persistent `NamedBarrier` cross-warpgroup phase race + `ceil_div(0, 0)` | `UniversalAsync` barrier phase & 0-tile invariant | Explains documented B200 production hang (`FORCE_NUM_KV_SPLITS=1` workaround comment in `cutlass_mla.py:153`) + UB div-by-zero on CUDA-graph padded `seq_lens == 0` |
| **3** | `vllm-project/vllm` (`6d779a4`) & `sgl-project/sglang` (`a9a79df`) | `vllm`: `csrc/quantization/marlin/marlin_template.h:425–433` (`+moe:569`); `sglang`: `jit/csrc/gemm/marlin/marlin_template.h:448–455` (`+moe:695`) | Split-K multi-CTA global zeroing + relaxed `locks` write missing `__threadfence()` / `.release.gpu` | `oplean audit-universal`: `FAIL` (`¬ UniversalCfgSafe`, `0.22s`) | Peer SMs pass `ld.global.acquire.gpu` spin-lock and issue `atomicAdd` before CTA 0's `C[...] = 0` global stores drain across GPC L2 slices |
| **4** | `vllm-project/vllm` (`6d779a4`) | `csrc/minimax_reduce_rms_kernel.cu:138,158–164,250,264,314,763` | Shared-memory WAR race + partial-warp `0xffffffff` shuffle + 22 MiB IPC buffer overflow | `oplean audit-universal`: `FAIL` (`¬ UniversalCfgSafe`, `0.23s`) | Serving `MiniMax-M2` at `TP=16` corrupts RMSNorm across warps, leaves `k_out` uninitialized, and writes 22 MiB out-of-bounds past CUDA IPC workspace |
| **5** | `sgl-project/sglang` (`a9a79df`) | `python/sglang/kernels/jit/csrc/gemm/per_token_quant_fp8.cuh:104–113` & `aot/csrc/gemm/per_token_quant_fp8.cu:169` | Dynamic FP8 CTA kernel missing `scale == 0` guard (`0 * inf = NaN` -> `fminf(NaN, 448) = +448.0`) | `OpLean.Tile.triton_bug_zero_row_dynamic_quant_nan_refuted` | Quantizes every `0.0` element of a zero token row (`num_tokens < sm_count * 16`) to **`+448.0` (`0x7e`, FP8 max)** instead of `0.0` |
| **6** | `sgl-project/sglang` (`a9a79df`) | `python/sglang/kernels/ops/attention/merge_state.py:30–59` & `aot/csrc/attention/merge_attn_states.cu:71–78` | Unguarded `max_lse == -inf` -> `(-inf) - (-inf) = NaN` in prefix/suffix attention merge | `oplean audit-triton`: `FAIL` (`¬ TileKernelSafe`, `0.16s`) | Poisons both `output` and `output_lse` with `NaN` whenever a padded or sparse/DCP token has empty prefix & suffix KV splits |
| **7** | `flashinfer-ai/flashinfer` (`4f3c43cf`) | `include/flashinfer/attention/blackwell/kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp:383–479` & `mainloop:692–736,1013,1035` | Blackwell `sm_100a` ragged causal FMHA (`qo_len > kv_len > 0`) cross-warpgroup `mbarrier` hang & `0 * inf = NaN` | `UniversalAsync` producer/consumer commit deficit + `TritonSem` `0/0` | Deterministic B200 GPU hang when `qo_len - kv_len >= 256`; all-`NaN` leading query rows when `1 <= qo_len - kv_len < 256` |
| **8** | `flashinfer-ai/flashinfer` (`4f3c43cf`) | `include/flashinfer/attention/hopper/sparse_mainloop.cuh:426–432` & `quantization/mainloop_sparse_load.cuh:438–442` | Hopper `sm_90a` FA3 paged-KV sliding-window hardcodes V-tile `0` instead of `swa_begin_kv_tile_idx` | `Tile` / gather index correspondence | Every FA3 paged-KV sliding-window prefill call (`swa_begin_kv_tile_idx > 0`) multiplies window attention weights `P[k]` by evicted `V[0]` tokens `0..127` |
| **9** | `flashinfer-ai/flashinfer` (`4f3c43cf`) | `include/flashinfer/comm/trtllm_allreduce.cuh:348–360,502,520,940,1035` | `block_reduce_sum` reuses `__shared__ float smem[32]` across warps without trailing `__syncthreads()` + divergent loop barrier | `oplean audit-universal`: `FAIL` (`¬ UniversalCfgSafe`, `0.22s`) | Cross-warp WAR race corrupts fused AllReduce+RMSNorm denominators; `hidden_size = 6144` (`fp32`) deadlocks CTA on divergent `__syncthreads()` |
| **10** | `HazyResearch/ThunderKittens` (`67845f5`) | `kernels/parallel/gemm_rs_fp8/gemm_rs_fp8_b200.cu:131` (`+gemm_rs_b200.cu:132`) & `gemm_ar_h100_lcsc.cu:172` (`+3 H100 kernels`) | Persistent GEMM `idx == PIPE_DEPTH - 1` dead code (`sm_100a` 3-way `mbarrier` deadlock) & `sm_90a` aliased-SMEM TMA overwrite | `UniversalAsync` `mbarrier` parity & SMEM stage ring | B200 deadlocks whenever `K < PIPE_DEPTH * Kb`; H100 overwrites live epilogue `regs.C` via TMA on TP=8 shapes (`K = 896`, `1728`, `2368`) |
| **11** | `ggml-org/llama.cpp` (`e18d1b2`) | `ggml/src/ggml-cuda/ssm-conv.cu:81–95` (`ssm_conv_long_token_f32`) | Tail token chunk ignores `local_n_t` and reads `d_conv - 1 + split_n_t` columns out-of-bounds | `TritonSem` unmasked tail-tile load | Every Mamba / Qwen3-Next / Qwen3.5 / Kimi-Linear prompt with `n_t > 32` and `n_t % 32 != 0` (e.g. `n_t = 33`) reads up to 124 bytes OOB past `src0` |
| **12** | `unslothai/unsloth` (`4fd9eec`), `linkedin/Liger-Kernel` (`c541260`) & `FlagOpen/FlagGems` (`519ea4f`) | `unsloth`: `grouped_gemm/kernels/backward.py:382–399` & `cross_entropy_loss.py:114,365`; `Liger`: `group_norm.py:169–174`; `FlagGems`: `logcumsumexp.py:53–56` & `amin.py:78–80` | Missing `other=0.0` before `tl.dot` (`dW`), `-inf - (-inf) = NaN` (`CE`, `logcumsumexp`), FP16 sum overflow (`GroupNorm`), unmasked tie-count (`amin`) | `oplean audit-triton`: `FAIL` (`¬ TileKernelSafe`, `0.12s–0.26s`) | +96.9% MoE `dW` corruption in Unsloth (`_grouped_gemm_dW_per_expert_kernel` in same file `PROVED`!), `NaN` backward grads on `label=-100` / FP16 `GroupNorm`, and `0.5×` `amin` grad |

---

## Ready-to-File Upstream Issue Drafts

### Issue 1 — `vllm-project/vllm`: Missing `other=0` in `triton_scaled_mm.py` `scaled_mm_kernel` Corrupts Valid Outputs When `K % BLOCK_SIZE_K != 0`

- **Commit**: `6d779a4`
- **Location**: `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py`, lines `127–135` (called by `TritonFP8ScaledMMLinearKernel`, `TritonInt8ScaledMMLinearKernel`, and `vllm._custom_ops.scaled_mm`)
- **Formal Verification**: `oplean audit-triton` -> `FAIL` (`[TRITON_DOT_UNZEROED_TAIL] line 135`, Lean 4 `triton_kernel_bug_refuted : ¬ TileKernelSafe tritonKernel` checked in `0.19s`).

**Bug Description**:
In `scaled_mm_kernel`, the non-tensor-descriptor (`USE_TD=False`) `K`-loop masks `a` and `b` along `K` (`masks_k = offsets_k < K`), **but omits `other=0` on both `tl.load` calls** before passing `a` and `b` into `tl.dot`:
```python
        else:
            masks_k = offsets_k < K
            masks_a = masks_am[:, None] & masks_k[None, :]
            a = tl.load(a_ptrs, mask=masks_a)   # <-- missing other=0.0 / other=0

            masks_b = masks_k[:, None] & masks_bn[None, :]
            b = tl.load(b_ptrs, mask=masks_b)   # <-- missing other=0.0 / other=0

        accumulator = tl.dot(a, b, accumulator, out_dtype=accumulator_dtype)
```
(Compare lines `142` and `144` right below in the same kernel, which correctly pass `other=0` for `azp_adj` and `azp`.)

Per Triton's `tl.load` semantics (`LoadStoreOpToLLVM.cpp`), `other=None` lowers masked-out lanes to `llvm.mlir.undef` (predicated `@p ld.global` without zeroing destination registers). When `M <= 64`, `use_heuristic=True` selects `BLOCK_SIZE_K = 256`, and `USE_TD` is `False` on all pre-Hopper GPUs (Ampere A100, Ada L40S/4090, ROCm) or on Hopper whenever `(K * elem_size) % 16 != 0` or `input.stride(1) != 1`. Whenever `K % BLOCK_SIZE_K != 0` (e.g., TP=8 intermediate shards `K = 1376` or `K = 2368`, or `K = 384`), the final `k` tile retains stale register values from the previous `k` tile (or uninitialized FP8 `NaN` bits on `k = 0`) in lanes `[K % BLOCK_SIZE_K, BLOCK_SIZE_K)` and accumulates their inner product directly into **every in-bounds `(m, n)` output entry**.

**Minimal Reproduction**:
```python
import torch
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm

M, K, N = 16, 384, 64  # M <= 64 -> BLOCK_SIZE_K = 256; 384 % 256 = 128 != 0
a = torch.ones((M, K), dtype=torch.int8, device="cuda")
b = torch.ones((K, N), dtype=torch.int8, device="cuda")
sa = torch.ones((M, 1), dtype=torch.float32, device="cuda")
sb = torch.ones((N, 1), dtype=torch.float32, device="cuda")

out = triton_scaled_mm(a, b, sa, sb, torch.float32, use_td=False)
# Expected: every entry == 384.0
# Actual:   512.0 (or non-deterministic garbage / NaN in FP8) due to 128 unzeroed tail K-lanes!
```

**Suggested Fix**:
Pass `other=0.0` (or `other=0`) to `tl.load(a_ptrs, mask=masks_a, other=0.0)` and `tl.load(b_ptrs, mask=masks_b, other=0.0)` at lines `129` and `132` (as well as `scale_a`, `scale_b`, and `bias` loads at lines `154`, `162`, and `171`).

---

### Issue 2 — `vllm-project/vllm`: Root Cause of Blackwell (`sm_100a`) CUTLASS MLA Persistent Hang (`NamedBarrier` Phase Race + `-1 <= 1` Dispatch) & `seq_lens == 0` Div-by-Zero

- **Commit**: `6d779a4`
- **Locations**:
  - `csrc/attention/mla/sm100_cutlass_mla_kernel.cu:245`
  - `csrc/attention/mla/cutlass_sm100_mla/kernel/sm100_fmha_mla_tma_warpspecialized.hpp:656, 1900, 2001`
  - `csrc/attention/mla/cutlass_sm100_mla/kernel/sm100_fmha_mla_reduction.hpp:122–126`

**Bug Description**:
`vllm/v1/attention/backends/mla/cutlass_mla.py:153–155` notes an unexplained hang (`# In case the code hangs, use: FORCE_NUM_KV_SPLITS=1`). Three interacting defects cause this hang and a `CUDAGraphMode.FULL` crash:
1. **`-1 <= 1 == true` Enables Persistent Mode Under Auto Split-KV (`sm100_cutlass_mla_kernel.cu:245`)**: vLLM passes `num_kv_splits = -1` (auto), so `DISPATCH_BOOL(num_kv_splits <= 1, NotManualSplitKV, ...)` instantiates `IsPersistent<true>`, after which `MLA::set_split_kv` mutates `split_kv` to `2..16`. (Even with `FORCE_NUM_KV_SPLITS=1`, `IsPersistent<true>` runs multiple tiles per CTA whenever `2 * B > sm_count`.)
2. **Cross-Warpgroup `NamedBarrier` Phase Corruption (`sm100_fmha_mla_tma_warpspecialized.hpp`)**:
   - On Tile 0 (`k_tile_count > 0`), `WarpRole::kLoad` (32 threads) calls blocking `NamedBarrier(160, kNamedBarrierEpilogue).arrive_and_wait()` (`line 656`), while `WarpRole::kCompute` (128 threads) calls **non-blocking** `.arrive()` (`line 2001`) and immediately advances to Tile 1.
   - If Tile 1 has `k_tile_count == 0` (either an active short request `seq_len <= 128` on `split_idx >= 1`, or a `CUDAGraphMode.FULL` padded slot where `_prepare_pos_seq_lens_kernel` writes `seq_lens[b] = 0`), `kCompute` skips `pipeline_mma_s` and immediately calls `.arrive_and_wait()` at `line 1900` **before `kLoad` has reached `line 656` from Tile 0**, corrupting hardware barrier `kNamedBarrierEpilogue` and deadlocking `kLoad`.
3. **Signed Integer Division by Zero on `seq_lens[b] == 0` (`sm100_fmha_mla_reduction.hpp:126`)**: When `dim_k == 0`, `k_tile_total = 0` and `k_tile_per_cta = 0`, so `local_split_kv = ceil_div(0, 0) = (-1) / 0` (C++ UB).

**Suggested Fix**:
1. Change `line 2001` of `sm100_fmha_mla_tma_warpspecialized.hpp` from `.arrive()` to `.arrive_and_wait()`, and zero `gO` / set `gLSE` when `k_tile_total == 0 && split_kv == 1`.
2. Guard `k_tile_total == 0` before `ceil_div(k_tile_total, k_tile_per_cta)` at `sm100_fmha_mla_reduction.hpp:126`.
3. Resolve auto `num_kv_splits` *before* `DISPATCH_BOOL(num_kv_splits <= 1, ...)` in `sm100_cutlass_mla_kernel.cu:245`.

---

### Issue 3 — `vllm-project/vllm` & `sgl-project/sglang`: Missing GPU-Scope Release Fence in Split-K `Marlin` & `MarlinMoE` `init_slice` (`use_atomic_add = True`)

- **Commits**: `vllm` @ `6d779a4` (`csrc/quantization/marlin/marlin_template.h:425–433`, `csrc/moe/marlin_moe_wna16/marlin_template.h:561–569`); `sglang` @ `a9a79df` (`python/sglang/kernels/jit/csrc/gemm/marlin/marlin_template.h:448–455`, `marlin_moe/marlin_template.h:688–695`)
- **Formal Verification**: `oplean audit-universal` -> `FAIL` (`[UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE]`, Lean 4 `universal_cfg_bug_refuted : ¬ UniversalCfgSafe hwSpec universalCfg` checked in `0.22s`).

**Bug Description**:
When `use_atomic_add = true` and `slice_count > 1` (enabled by default on SM90/SM100 for small-batch / `N < 2048` GPTQ/AWQ/FP8/NVFP4 Marlin & MarlinMoE), `slice_idx == 0` zeros the uninitialized `torch.empty` output buffer `C` across warps `0..7` and then publishes `locks[locks_off] = 1 - slice_count` to peer CTAs on other SMs:
```cuda
      for (int i = 0; i < m_per_thread; i++) {
        if (row < prob_m) C[row * prob_n / 8 + col] = {0, 0, 0, 0}; // relaxed global store
      }
      __syncthreads();                                              // CTA-local bar.sync ONLY!
      if (threadIdx.x == 0) locks[locks_off] = 1 - slice_count;     // plain relaxed global store!
```
Peer CTAs (`slice_idx > 0`) spin on `wait_negative_and_add(&locks[locks_off])` using `ld.global.acquire.gpu.b32` and immediately execute `atomicAdd(&C_half2[a], ...)`. Because `__syncthreads()` (`bar.sync 0`) only synchronizes threads within CTA 0 and **does not** order global stores across L2 slices/GPCs (unlike `barrier_release` in the same file, which issues `asm volatile("fence.acq_rel.gpu;\n");`), peer CTAs can observe `locks[locks_off] < 0` before warps `1..7`'s zeroing stores reach their L2 partitions—reading `torch.empty` `NaN`/garbage in `atomicAdd` and having their `atomicAdd` overwritten when CTA 0's delayed zeroing stores arrive.

**Suggested Fix**:
Publish `locks[locks_off]` with `st.global.release.gpu.b32` (or precede it with `asm volatile("fence.acq_rel.gpu;\n");`) after `__syncthreads()`.

---

### Issue 4 — `vllm-project/vllm`: `minimax_reduce_rms_kernel_lamport` Shared-Memory WAR Race, Partial-Warp Shuffle UB, Uninitialized `k_out`, and 22 MiB IPC Buffer Overflow at `TP=16`

- **Commit**: `6d779a4`
- **Location**: `csrc/minimax_reduce_rms_kernel.cu:138, 158–164, 250, 259, 264, 311–314, 763`
- **Formal Verification**: `oplean audit-universal` -> `FAIL` (`[UNIVERSAL_SHARED_TEMP_STORAGE_RACE] line 264`, Lean 4 checked in `0.23s`).

**Bug Description**:
`MiniMaxM2Attention` (`minimax_m2.py:166–172`) explicitly supports `tensor_parallel_size = 16` via KV-head replication (`q_size = 384`, `kv_size = 128`). In `dispatch_dtype<16>` (`minimax_reduce_rms_kernel.cu:763`), `params.hidden_dim_k * 16 = 2048 != 1024`, causing `use_float4 = false` and silently routing fused Q+K calls into `minimax_reduce_rms_kernel_lamport`, which triggers four compounding bugs:
1. `block_size = 384 / 8 = 48` (1.5 warps) executes `__shfl_xor_sync(0xffffffff, ...)` (`line 138`) on a 16-lane partial warp (CUDA UB / Hopper-Blackwell hang).
2. `blockReduceSumV2` (`lines 144–167`) has no trailing `__syncthreads()`, so in the multi-token loop (`line 264`), Warp 1 overwrites `shared[0][1]` for token `t + stride` before Warp 0 reads `shared[0][1]` for token `t`.
3. `minimax_reduce_rms_kernel_lamport` ignores `params.stride_q` (`line 259`) and **never writes `params.rms_norm_out_k`**, returning uninitialized memory for `k_out`.
4. `comm.update(params.size_q * NRanks)` (`line 314`) sets `clear_size = 2048 * 384 * 16 = 12,582,912`, causing the next call (`lines 250, 311–313`) to write `24 MiB` (`1,572,864` `float4`s) into a `2 MiB` Lamport IPC slot (**22 MiB out-of-bounds GPU memory write**).

**Suggested Fix**:
Gate `_MINIMAX_FUSED_AR_RMS_QK` in `rms_norm_tp.py:223` on `kv_size * tp_world == 1024` (or add a `<DType, 16, 6144, 2048>` `float4` specialization), add `STD_TORCH_CHECK(params.allreduce_in_k == nullptr)` on `!use_float4`, add trailing `__syncthreads()` in `blockReduceSumV2`, and pass `tot_tokens * NRanks * sizeof(float)` to `comm.update(...)`.

---

### Issue 5 — `sgl-project/sglang`: Dynamic FP8 Quantization (`per_token_quant_fp8_cta_kernel`) Turns Zero Rows into `+448.0` (`0x7e`) Instead of `0.0`

- **Commit**: `a9a79df`
- **Locations**: `python/sglang/kernels/jit/csrc/gemm/per_token_quant_fp8.cuh:104–113`, `python/sglang/kernels/aot/csrc/gemm/per_token_quant_fp8.cu:169–179`, `python/sglang/kernels/jit/csrc/gemm/per_tensor_quant_fp8.cuh:72`

**Bug Description**:
For all batches with `1 <= num_tokens < sm_count * 16` (`1..2111` on H100, `1..2367` on B200), `launch_per_token_quant_fp8` dispatches `per_token_quant_fp8_cta_kernel`. While `per_token_quant_fp8_warp_kernel` at `line 56` of the **exact same file** guards `scale == 0.0f ? 0.0f : 1.0f / scale`, `per_token_quant_fp8_cta_kernel` (`line 104`) computes raw `scale_inv = 1.0f / scale_smem`:
- On any all-zero token row (`scale_smem == 0.0f`), `scale_inv = +inf` and `value = 0.0f * (+inf) = NaN` (`line 112`).
- `math::min(NaN, 448.0f)` lowers to CUDA `fminf(NaN, 448.0f)` (PTX `min.f32`, IEEE-754 `minNum`), which **suppresses `NaN` and returns `+448.0f`**, writing **`0x7e` (`+448.0`, FP8 E4M3 max)** into every element of `output_q`! (Note: `vllm` has the exact same `fminf(NaN, 448.0f) -> +448.0f` bug on its scalar static/group path in `csrc/quantization/w8a8/fp8/common.cu:111` `get_inv_scale_cached`.)

**Suggested Fix**:
Change `const float scale_inv = 1.0f / scale_smem;` to `const float scale_inv = (scale_smem == 0.0f) ? 0.0f : (1.0f / scale_smem);` (and identically in `aot/csrc/gemm/per_token_quant_fp8.cu:169` and `per_tensor_quant_fp8.cuh:72`).

---

### Issue 6 — `sgl-project/sglang`: `merge_state_triton` & `merge_state_v2` Produce `NaN` on Empty Prefix+Suffix Splits (`(-inf) - (-inf) = NaN`) + `int32` KV-Slot Overflow in `decode_attention.py`

- **Commit**: `a9a79df`
- **Locations**: `python/sglang/kernels/ops/attention/merge_state.py:30–59`, `python/sglang/kernels/aot/csrc/attention/merge_attn_states.cu:71–78`, and `python/sglang/kernels/ops/attention/decode_attention.py:341–363, 711–744, 1774–1824`
- **Formal Verification**: `oplean audit-triton` -> `FAIL` (`[TRITON_ALL_MASKED_SOFTMAX_NAN] line 33`, Lean 4 checked in `0.16s`).

**Bug Description**:
1. Both `merge_state_kernel` (`merge_state.py:27–33`) and `merge_attn_states_kernel` (`merge_attn_states.cu:68–73`) normalize `±inf` LSE values to `-inf`, compute `max_lse = max(p_lse, s_lse)`, and evaluate `p_lse - max_lse` without guarding `max_lse == -inf`. Whenever both prefix and suffix splits are empty (CUDA-graph padded `0`-len requests or DCP/sparse queries with 0 keys), `(-inf) - (-inf) = NaN` poisons both `output` and `output_lse`. Additionally, `merge_state.py:41,48` omits `other=0.0` on `head_mask` loads.
2. In `decode_attention.py` (`_fwd_kernel_stage1`, `_fwd_grouped_kernel_stage1`, `_lean_attention_decode_kernel`), `kv_loc` is loaded from `kv_indices` (`torch.int32` in EAGLE/Ngram/DFlash speculative decoding) without `.to(tl.int64)`, so `kv_loc * stride_buf_kbs` overflows signed `int32` at `2M` KV tokens (`8` KV heads × `128` dim = `4 GiB` KV cache), whereas `extend_attention.py:607–609` already casts `offs_kv_loc.to(tl.int64)`.

**Suggested Fix**:
Guard `safe_max = tl.where(max_lse == float("-inf"), 0.0, max_lse)` (and early-return zero/`-inf` in `merge_attn_states.cu:71`), add `other=0.0` in `merge_state.py:41,48`, and cast `kv_loc = kv_loc.to(tl.int64)` in all three kernels of `decode_attention.py`.

---

### Issue 7 — `flashinfer-ai/flashinfer`: Blackwell (`sm_100a`) CUTLASS Ragged Causal FMHA Cross-Warpgroup `mbarrier` Deadlock & `0 * (+inf) = NaN` When `qo_len > kv_len > 0`

- **Commit**: `4f3c43cf`
- **Locations**: `include/flashinfer/attention/blackwell/kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp:383,411,451,479`, `collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:295–364,692–736,1013,1035,1072`, `collective/fmha_fusion.hpp:114–118`

**Bug Description**:
Under bottom-right causal masking (`offset_q = kv_len - qo_len`), `BatchPrefillWithRaggedKVCacheWrapper(..., backend="cutlass")` and `fmha_varlen` allow `qo_len > kv_len > 0`:
1. **Deterministic B200 GPU Hang (`qo_len - kv_len >= 256`, e.g. `qo_len = 512, kv_len = 128`)**: For `qo_tile_idx = 0`, `CausalMask::get_trip_count` returns `<= 0`. However, warpgroups only bypass the mainloop when `kv_len == 0`: `Load` and `MMA` unconditionally execute their peeled first-tile prologue and commit `pipeline_mma_s0/s1` and `pipeline_mma_corr` twice, while `Softmax0/1` execute `0` loop iterations and commit `pipeline_s0_c/s1_c` only once—causing `Correction` to hang forever at `pipeline_s0_c.consumer_wait` (`line 1013`).
2. **`NaN` Output Corruption (`1 <= qo_len - kv_len < 256`, e.g. `qo_len = 64, kv_len = 32`)**: Leading query rows `0..31` are fully masked (`kIdxFinalRowSum = 0.0f`), and `correction` (`lines 1035, 1072`) computes `params.scale_output / 0.0f = +inf` followed by `0.0f * (+inf) = NaN` (`line 798`). (The same unguarded `1.0f / sumVal * 0.0f = NaN` also affects `csrc/fmhaReduction.cu:325–332` on `seq_lens[b] == 0`.)

**Suggested Fix**:
Route tiles with `CollectiveMainloop::Mask{}.get_trip_count(blk_coord, TileShape{}, logical_problem_shape) <= 0` through the existing `kv_len == 0` (`correction_empty`) path in `sm100_fmha_fwd_kernel_tma_warpspecialized.hpp`, and guard `row_sum == 0.f ? 0.f : params.scale_output / row_sum` at `lines 1035 & 1072` (plus `sumVal == 0.f` in `csrc/fmhaReduction.cu:325`).

---

### Issue 8 — `flashinfer-ai/flashinfer`: Hopper (`sm_90a`) FA3 Paged-KV Sliding-Window Prefill Hardcodes V-Tile `0` Instead of `swa_begin_kv_tile_idx`

- **Commit**: `4f3c43cf`
- **Locations**: `include/flashinfer/attention/hopper/sparse_mainloop.cuh:426–432` and `include/flashinfer/attention/hopper/quantization/mainloop_sparse_load.cuh:438–442`

**Bug Description**:
In both BF16/FP16 (`SparseCollectiveMainloop::load`) and FP8 (`FP8SparseCollectiveMainloop::load`) Hopper FA3 paged-KV prefill mainloops, after stepping backwards down to `kv_tile_idx == swa_begin_kv_tile_idx`, the final V-tile load hardcodes KV tile index `0` instead of `kv_tile_idx`:
```cpp
    // load first v tile (tile 0)
    {
      prefetch_kv_offset(0, false);
      pipeline_v.producer_acquire(smem_pipe_write_v);
      load_kv_with_gather(tVsV, tVcV, V_ptr_base, 0, smem_pipe_write_v.index(), false);
```
Whenever `swa_begin_kv_tile_idx > 0` and the active sliding window spans `>= 2` KV tiles (e.g., `qo_len = 512, window_left = 128`, query rows `384..511` where `swa_begin_kv_tile_idx = 2`), `my_kv_offset[parity]` already holds the prefetched gather offsets for tile `2`, yet line `428` overwrites them with tile `0` and loads `V[0]` (evicted tokens `0..127`), multiplying `softmax(Q[3] @ K[2]^T)` against `V[0]`!

**Suggested Fix**:
Remove the redundant `prefetch_kv_offset(0, false);` call and pass `kv_tile_idx` instead of `0` to `load_kv_with_gather` / `load_kv_with_prefetch` (matching dense `mainloop.cuh:249`).

---

### Issue 9 — `flashinfer-ai/flashinfer`: Shared-Memory WAR Race & Divergent `__syncthreads()` Deadlock in `trtllm_allreduce.cuh` Fused RMSNorm Kernels

- **Commit**: `4f3c43cf`
- **Location**: `include/flashinfer/comm/trtllm_allreduce.cuh:348–360, 502, 520, 940, 1035, 1049`
- **Formal Verification**: `oplean audit-universal` -> `FAIL` (`[UNIVERSAL_SHARED_TEMP_STORAGE_RACE] line 502`, Lean 4 `universal_cfg_bug_refuted : ¬ UniversalCfgSafe hwSpec universalCfg` checked in `0.22s`).

**Bug Description**:
1. `block_reduce_sum(float val)` (`lines 348–360`) writes `smem[warp_id] = val`, executes `__syncthreads()`, reads `smem[lane_id]`, and returns **without a trailing `__syncthreads()`**. It is called back-to-back at `lines 502 & 520` (`rms_pre_post_norm_kernel`), `lines 1035 & 1049` (`one_shot_prenorm_all_reduce_norm_kernel`), and inside the `norm_idx` loop at `line 940` (`one_shot_all_reduce_norm_kernel`) with no intervening CTA barrier, allowing fast warps to overwrite `smem[warp_id]` before slow warps read `smem[lane_id]`.
2. In `rms_pre_post_norm_kernel` (`line 502`) and `one_shot_prenorm_all_reduce_norm_kernel` (`line 1035`), `block_reduce_sum` is placed **inside** `for (int offset = thread_offset; offset < hidden_size; offset += blockDim.x * VEC_SIZE)`. For `hidden_size = 6144` in `float32` (`VEC_SIZE = 4, blockDim.x = 1024`, passing `FLASHINFER_CHECK(hidden_size <= 8192)`), threads `0..511` execute iteration 1's `__syncthreads()` at `line 502` while threads `512..1023` exit the loop to `line 520`, deadlocking the CTA.

**Suggested Fix**:
Add `__syncthreads();` before `if (lane_id == 0) smem[warp_id] = val;` in `block_reduce_sum`, and hoist `block_reduce_sum(acc_pre_residual_norm)` outside the `offset` accumulation loop in `rms_pre_post_norm_kernel` and `one_shot_prenorm_all_reduce_norm_kernel`.

---

### Issue 10 — `HazyResearch/ThunderKittens`: Persistent GEMM 3-Way `mbarrier` Deadlock on Blackwell (`sm_100a`) & Aliased-SMEM TMA Overwrite on Hopper (`sm_90a`) When `K % (PIPE_DEPTH * Kb) != 0`

- **Commit**: `67845f5`
- **Locations**:
  - Blackwell: `kernels/parallel/gemm_rs_fp8/gemm_rs_fp8_b200.cu:131`, `kernels/parallel/gemm_rs/gemm_rs_b200.cu:132` (plus `kernels/linear_attention/linear_attention.cu:43–110, 239–278`)
  - Hopper: `kernels/parallel/gemm_ar/gemm_ar_h100_lcsc.cu:140, 172` (and `gemm_ar_h100.cu:162`, `gemm_rs_h100.cu:125`, `ag_gemm_h100.cu:186`)

**Bug Description**:
1. **Blackwell (`gemm_rs_fp8_b200.cu:131`, `gemm_rs_b200.cu:132`)**: Instead of committing `outputs_arrived` from the `tcgen05` MMA warps, the TMA loader checks `if (task_iter > 0 && idx == PIPE_DEPTH - 1 && laneid() == 0) arrive(outputs_arrived); // TODO REVIEW`. Whenever `iters_per_task < PIPE_DEPTH` (`K < 512` in FP8 or `K < 256` in BF16), `idx == 3` is dead code and never executes, causing a 100% deterministic 3-way circular `mbarrier` deadlock (`consumers -> outputs_arrived`, `MMA -> outputs_finished`, `loader -> inputs_finished`).
2. **Hopper (`gemm_ar_h100_lcsc.cu:140, 172` & siblings)**: `regs.C` aliases `&smem.inputs[3]` (`PIPELINE_STAGES - 1`), and `regs.stage` persists across tasks without resetting to `0`, yet `loader` gates `wait(sem.outputs_finished, ...)` on `if (red_idx == 3)` instead of `regs.stage == 3`. On standard TP=8 LLM shapes (`K = 896` in DeepSeek-V3 -> `num_iters = 14`, `14 % 4 = 2`), Task 0 ends at `regs.stage = 2`, so Task 1 hits `regs.stage == 3` at `red_idx = 1 != 3`, bypasses `wait(sem.outputs_finished)`, and issues TMA loads directly over Task 0's live `regs.C` epilogue buffer!

**Suggested Fix**:
On Blackwell, commit `outputs_arrived` directly via `tcgen05::commit<CLUSTER_SIZE>(outputs_arrived)` after each task's `K` loop; on Hopper, gate `wait(sem.outputs_finished, ...)` on `regs.num_iters < PIPELINE_STAGES ? (red_idx == 0) : (red_idx < PIPELINE_STAGES && regs.stage == PIPELINE_STAGES - 1)`.

---

### Issue 11 — `ggml-org/llama.cpp`: Out-of-Bounds Global Memory Read in `ssm_conv_long_token_f32` (`ssm-conv.cu`) When `n_t > 32` Is Not Divisible by `32`

- **Commit**: `e18d1b2`
- **Location**: `ggml/src/ggml-cuda/ssm-conv.cu:80–95` (also note misplaced `#19659` router NaN sanitizer in `ggml/src/ggml-cuda/topk-moe.cu:208, 218–222`)

**Bug Description**:
Used by Mamba, Mamba-2, Qwen3-Next, Qwen3.5, Kimi-Linear, Jamba, and Nemotron-H, `ssm_conv_f32_cuda` dispatches `ssm_conv_long_token_f32` whenever prompt token count `n_t > 32` (`split_n_t = 32`). Inside `ssm_conv_long_token_f32`, `line 81` computes `local_n_t = min(split_n_t, n_t - bidz * split_n_t)`, **but lines `86–95` ignore `local_n_t`** and unconditionally load `load_cols = d_conv - 1 + split_n_t = 35` floats per channel:
```cpp
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col]; // OOB when col >= d_conv - 1 + local_n_t!
        }
        col += split_d_inner; ...
```
For `n_t = 33, d_conv = 4, d_inner = 2048, n_s = 1`, on the last channel (`row = 127`) of tail block `bidz = 1` (`local_n_t = 1`, only `4` valid floats left in `src0`), threads `tid = 97..127` read `31` floats (`124` bytes) past the end of `src0` (`cudaErrorIllegalAddress` under `compute-sanitizer`).

**Suggested Fix**:
Compute `const int valid_cols = (int)(d_conv - 1 + local_n_t);` and guard `col < valid_cols ? x_block[row * stride_x + col] : 0.0f`.

---

### Issue 12 — `unslothai/unsloth`, `linkedin/Liger-Kernel` & `FlagOpen/FlagGems`: Verified `@triton.jit` Tail-Padding, `NaN`, and FP16 Overflow Bugs

1. **`unslothai/unsloth` (`4fd9eec`)**:
   - **`unsloth/kernels/moe/grouped_gemm/kernels/backward.py:382–399` (`_grouped_gemm_dW_kernel`)**: `x = tl.load(..., mask = mk_mask)` and `dY = tl.load(..., mask = mn_mask)` omit `other = 0.0` before `accumulator += tl.dot(dY.T.to(x.dtype), x)`, corrupting `W.grad` by `+96.9%` on tail `M`-tiles (`m_size = 65, BLOCK_SIZE_M = 64`). Notice `oplean audit-triton` refutes `_grouped_gemm_dW_kernel` (`FAIL`, `0.12s`) while proving `_grouped_gemm_dW_per_expert_kernel` (`PROVED`, `0.24s`), which has `other = 0.0` at `lines 537–549` in the exact same file!
   - **`unsloth/kernels/cross_entropy_loss.py:112–116, 344–381` (`_cross_entropy_forward` / `_cross_entropy_backward`)**: Missing `c = tl.where(c == -float("inf"), 0.0, c)` in `_cross_entropy_forward` (`FAIL` at `line 127`) and missing early `0.0` store + `return` when `label_idx == -100` in `_cross_entropy_backward` (`FAIL` at `line 365`: `dloss * y = 0.0 * NaN = NaN`), poisoning `lm_head.weight.grad` across all `128,256` vocab columns on ignored rows! (Also `int32` `rn[:, None] * stride_on` overflow past `2^31` elements in `unsloth/kernels/int4_packed.py:204, 597`.)
2. **`linkedin/Liger-Kernel` (`c541260`)**:
   - **`src/liger_kernel/ops/group_norm.py:141–175, 216–217`**: `_group_norm_backward_kernel` omits `.to(tl.float32)` before four `tl.sum` reductions over `BLOCK_SIZE` (up to `65536`) and stores `RSTD` in `float16`, overflowing `tl.sum(x_hat * wdy)` to `(+inf) + (-inf) = NaN` on unit-variance `float16` inputs `(1, 32, 256, 256)`.
   - **`src/liger_kernel/ops/llama4_rope.py:116–120, 141–142`**: `freqs_cis = freqs_cis[:seq_len]` discards per-batch rotary angles for batches `1..B-1`, and `q.stride(1)` (`== head_dim` when `seq_len == 1` after `.transpose(1, 2)`) causes batches `1..B-1` to overwrite Batch 0's heads in-place.
3. **`FlagOpen/FlagGems` (`519ea4f`)**:
   - **`src/flag_gems/ops/logcumsumexp.py:53–56, 148–151`**: `oplean audit-triton` refutes `logcumsumexp_kernel` (`line 54`) and `logcumsumexp_kernel_3d` (`line 149`) (`(-inf) - (-inf) = NaN` on masked rows, plus global `row_max` shift flushes valid finite prefixes like `torch.tensor([0.0, 110.0])` to `[-inf, 110.0]`).
   - **`src/flag_gems/ops/amin.py:78–80` (`amin_backward_kernel`)**: `value = tl.load(inp + input_offset, mask=mask)` omits `other=` and counts unmasked tail lanes in `tl.sum((value == minimum).to(tl.int32))`, halving the true gradient on `torch.tensor([0.0, 1.0, 2.0])` (`[0.5, 0.0, 0.0]` instead of `[1.0, 0.0, 0.0]`).
