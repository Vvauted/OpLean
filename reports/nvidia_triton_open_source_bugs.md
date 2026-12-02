# Automated Formal Verification & Bug Audit of Open-Source Triton & CUDA PTX Operators

This report documents **10 zero-false-positive upstream operator bugs** that are **automatically detected and formally refuted by Lean 4's kernel (`lean=true`)** using `./.lake/build/bin/oplean` across **5 mainstream open-source GPU operator libraries** (`vLLM`, `Unsloth`, `SGLang`, `FlagGems`, and `FlashInfer`).

Every entry in this report satisfies three strict engineering gates:

1. **Zero Heuristic Variable-Name Parsing (`OpLeanTool/PythonAst.lean`, `OpLeanTool/TritonAudit.lean`)**:
   - `@triton.jit` Python files (`.py`) are tokenized with full `INDENT`/`DEDENT` tracking, parsed into a typed `PyFuncDef` AST (alongside an MLIR `TTIR` `tt.func` SSA frontend for `.ttir`/`.mlir` dumps), and lowered into cyclic `TileCfg` control-flow graphs with `if/elif/else` diamonds and `for`/`while` (`scf.for`) back-edges.
   - **$\alpha$-Renaming Invariance**: Systematically renaming every kernel parameter and local variable to `v0, v1, v2, ...` (`alphaRenamePyFunc` -> `renderPyFuncDef`) produces the **exact same `TileCfg`** and identical Lean 4 verdicts (`test_triton_sem_and_audit_triton_live_lean`).
2. **Machine-ISA-Only Hardware Synchronization (`OpLean/Hardware/UniversalAsync.lean`, `oplean audit-universal`)**:
   - `oplean audit-universal` rejects high-level `.cu`/`.cuh` C++ source files and operates strictly on machine-level PTX basic-block CFGs (`.ptx`), AMDGPU ISA assembly (`.s`), and XML-decoded ELF64 binaries (`.co`) parameterized by JSON hardware specs (`specs/hardware/nvidia_sm90a.json`, `nvidia_sm100a.json`, `amd_gfx942.json`).
3. **Differential Precision Within the Same Upstream File**:
   - On multi-kernel files, `oplean` refutes buggy kernels (`¬ TileCfgKernelSafe` via `@checkTileCfgFailWitness_not_safe`) while **simultaneously proving safe sibling kernels (`PROVED` via `@checkTileCfgGridZipSafe_mem_sound`)** in the exact same file—for example, refuting `_grouped_gemm_dW_kernel` while proving `_grouped_gemm_dW_per_expert_kernel` and `_grouped_gemm_dX_kernel` in `backward.py`, and refuting `softmax_backward_kernel_*` while proving `softmax_kernel_non_inner` in `softmax.py`.

---

## Summary Matrix of Tool-Detected & Lean-Refuted Upstream Bugs

| # | Repository (Commit) | File & Kernel(s) | Bug Category | CLI Command & Live Lean 4 Verdict | Proved Safe Siblings in Same File |
| :- | :--- | :--- | :--- | :--- | :--- |
| **1** | `vllm-project/vllm` (`6d779a4`) | `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py:129–135` (`scaled_mm_kernel`) | Missing `other=0` on `K`-masked `tl.load`s feeding contracted `tl.dot` | `audit-triton`: `FAIL` (`TRITON_DOT_UNZEROED_TAIL`, 25-block CFG witness `[0, 2, 3, 8, 11, 12]`, `lean=true`) | `USE_TD=True` tensor-descriptor branch inside same CFG (`blocks=[0, 1, ...]`) |
| **2** | `unslothai/unsloth` (`4fd9eec`) | `unsloth/kernels/moe/grouped_gemm/kernels/backward.py:382–399` (`_grouped_gemm_dW_kernel`) | Missing `other=0.0` on `mk_mask`/`mn_mask` `tl.load`s before `tl.dot(dY.T, x)` | `audit-triton`: `FAIL` (`TRITON_DOT_UNZEROED_TAIL`, 52-block CFG witness, `lean=true`) | `_grouped_gemm_dX_kernel` (`PROVED`) & `_grouped_gemm_dW_per_expert_kernel` (`PROVED`) |
| **3** | `unslothai/unsloth` (`4fd9eec`) | `unsloth/kernels/cross_entropy_loss.py:114–130, 365–381` (`_cross_entropy_forward`, `_cross_entropy_backward`) | Unguarded `(-inf) - (-inf) = NaN` LSE & `0.0 * NaN = NaN` grad on ignored `label == -100` rows with `-inf`/overflowed logits | `audit-triton`: `FAIL` (`TRITON_STORE_NAN_POISONING`, `lean=true`) | `_chunked_cross_entropy_forward` (`blocks=34, PROVED`), `_log1p`, `_softplus`, `_expm1_neg` (`PROVED`) |
| **4** | `unslothai/unsloth` (`4fd9eec`) | `unsloth/kernels/int4_packed.py:117, 203, 247, 588` (`_unpack_tile3`, `_dequant_kernel`, `_gemv_kernel`, `_dequant_repacked_kernel`) | Signed `int32` pointer offset overflow (`pid * stride >= 2^31`) on `>= 2B`-element tensors | `audit-triton --check-large-tensor`: `FAIL` (`TRITON_I32_PTR_OVERFLOW`, `lean=true`) | `_as_float` (`PROVED`), `_unpack_tile` (`PROVED`) |
| **5** | `sgl-project/sglang` (`a9a79df`) | `python/sglang/kernels/ops/attention/merge_state.py:30–59` (`merge_state_kernel`) | Unguarded `max_lse == -inf` -> `(-inf) - (-inf) = NaN` in prefix/suffix LSE merge + missing `other=0.0` on `head_mask` loads | `audit-triton`: `FAIL` (`TRITON_STORE_NAN_POISONING`, `blocks=[0, 1]`, `lean=true`) | — |
| **6** | `sgl-project/sglang` (`a9a79df`) | `python/sglang/kernels/ops/attention/decode_attention.py:341, 431, 711, 809, 1119, 1133, 1724` (4 decode kernels) | `int32` `kv_loc * stride_buf_kbs` overflow past `2^31` KV elements + empty-split `(-inf) - (-inf) = NaN` rescale | `audit-triton --check-large-tensor`: `FAIL` (`TRITON_I32_PTR_OVERFLOW` & `TRITON_STORE_NAN_POISONING`, `lean=true`) | `tanh` (`PROVED`), `remap_xcd` (`PROVED`), `cal_num_split_wgs` (`PROVED`) |
| **7** | `FlagOpen/FlagGems` (`519ea4f`) | `src/flag_gems/ops/softmax.py:210–226, 265–284` (`softmax_backward_kernel_non_inner`, `softmax_backward_kernel_inner`) | Masked `out_tile` & `out_grad_tile` loads omit `other=0.0` before `tl.sum` / multi-tile `scale += out_tile * out_grad_tile` | `audit-triton`: `FAIL` (`TRITON_SUM_UNMASKED_OR_UNINIT_TAIL`, `lean=true`) | `softmax_kernel_non_inner` (`PROVED`), `next_multiple_of` (`PROVED`), `prev_multiple_of` (`PROVED`) |
| **8** | `FlagOpen/FlagGems` (`519ea4f`) | `src/flag_gems/ops/amin.py:78–80` (`amin_backward_kernel`) & `logcumsumexp.py:53–58, 148–154` (`logcumsumexp_kernel`, `logcumsumexp_kernel_3d`) | Unmasked `other=None` tie-count `tl.sum` in `amin_backward_kernel`; unguarded `(-inf) - (-inf) = NaN` in `logcumsumexp_kernel*` | `audit-triton`: `FAIL` (`TRITON_SUM_UNMASKED_OR_UNINIT_TAIL` & `TRITON_STORE_NAN_POISONING`, `lean=true`) | `amin_kernel_1/2`, `amin_kernel`, `amax_kernel_1/2`, `amax_kernel`, `logcumsumexp_backward*` (all **9 `PROVED`**) |
| **9** | `vllm-project/vllm` (`6d779a4`) & `sgl-project/sglang` (`a9a79df`) | Compiled PTX of `marlin_template.h:425–433` (`vllm`) & `448–455` (`sglang`) Split-K `init_slice` | Global `C` zeroing + CTA-local `bar.sync 0` + relaxed `st.global.b32 [locks]` missing `.release.gpu` / `fence.acq_rel.gpu` | `audit-universal --hw-spec nvidia_sm90a.json`: `FAIL` (`UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE`, `lean=true`) | Fixed PTX with `st.global.release.gpu.b32` (`PROVED`, `lean=true`) |
| **10** | `vllm-project/vllm` (`6d779a4`) & `flashinfer-ai/flashinfer` (`4f3c43cf`) | Compiled PTX of `minimax_reduce_rms_kernel.cu:144–167, 264` & `trtllm_allreduce.cuh:348–360, 502, 520, 940` | Cross-warp shared-memory reduction (`st.shared` -> `bar.sync 0` -> `ld.shared`) reused without trailing `bar.sync 0` | `audit-universal --hw-spec nvidia_sm90a.json`: `FAIL` (`UNIVERSAL_SHARED_EPOCH_RACE`, `lean=true`) | Fixed PTX with trailing `bar.sync 0` (`PROVED`, `lean=true`) |

---

## Detailed Findings & Reproductions

### 1. `vllm-project/vllm` — Missing `other=0` in `triton_scaled_mm.py` `scaled_mm_kernel` (`TRITON_DOT_UNZEROED_TAIL`)

- **Commit**: `6d779a4`
- **File**: `vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py`, lines `127–135`
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton triton_scaled_mm.py
  # - scaled_mm_kernel (line 22): FAIL (blocks=25, lean=true)
  #   [TRITON_DOT_UNZEROED_TAIL] line 135 (blocks=[0, 2, 3, 8, 11, 12])
  ```

**Root Cause**:
In `scaled_mm_kernel`, the `USE_TD=False` branch masks `a` and `b` along contracted axis `K` (`masks_k = offsets_k < K`), but omits `other=0` on both `tl.load` calls before `tl.dot(a, b, accumulator)`:
```python
        else:
            masks_k = offsets_k < K
            masks_a = masks_am[:, None] & masks_k[None, :]
            a = tl.load(a_ptrs, mask=masks_a)   # <-- missing other=0

            masks_b = masks_k[:, None] & masks_bn[None, :]
            b = tl.load(b_ptrs, mask=masks_b)   # <-- missing other=0

        accumulator = tl.dot(a, b, accumulator, out_dtype=accumulator_dtype)
```
In Triton's LLVM lowering (`LoadStoreOpToLLVM.cpp`), `other=None` leaves masked-out lanes as `llvm.mlir.undef` (predicated `@p ld.global` with no register zeroing). Whenever `USE_TD=False` (all pre-Hopper GPUs, ROCm, or non-16B-aligned strides) and `K % BLOCK_SIZE_K != 0` (e.g., `M=16, K=384, N=64` where `BLOCK_SIZE_K = 256`), the tail `k` tile retains stale register values from the prior `k` iteration (or uninitialized FP8 `NaN` bits) in `[K % BLOCK_SIZE_K, BLOCK_SIZE_K)` and accumulates their inner product into **every valid `(m, n)` output entry**.

**Fix**: Pass `other=0.0` (or `other=0`) to `tl.load(a_ptrs, mask=masks_a, other=0)` and `tl.load(b_ptrs, mask=masks_b, other=0)` at lines `129` and `132`.

---

### 2. `unslothai/unsloth` — Missing `other=0.0` in MoE `_grouped_gemm_dW_kernel` (`TRITON_DOT_UNZEROED_TAIL`)

- **Commit**: `4fd9eec`
- **File**: `unsloth/kernels/moe/grouped_gemm/kernels/backward.py`, lines `382–399`
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton backward.py
  # - _grouped_gemm_dX_kernel (line 48):            PROVED (blocks=52, lean=true)
  # - _grouped_gemm_dW_kernel (line 239):           FAIL   (blocks=52, lean=true)
  #   [TRITON_DOT_UNZEROED_TAIL] line 397
  # - _grouped_gemm_dW_per_expert_kernel (line 440): PROVED (blocks=39, lean=true)
  ```

**Root Cause & Differential Verification**:
In `_grouped_gemm_dW_kernel`, `dW[e] = dY_e^T @ X_e` contracts along the token-row axis `M` (`m_size` tokens routed to expert `e`, which is dynamically variable and almost never divisible by `BLOCK_SIZE_M = 64`). On the non-TMA path (`lines 382–399`), `x = tl.load(..., mask = mk_mask)` and `dY = tl.load(..., mask = mn_mask)` omit `other = 0.0` before `accumulator += tl.dot(dY.T.to(x.dtype), x)`, corrupting `W.grad` by stale register values from earlier tiles whenever `m_size % BLOCK_SIZE_M != 0`.

Notably, `oplean` proves **both** sibling kernels in the exact same file safe:
- `_grouped_gemm_dW_per_expert_kernel` (`lines 537–549`) passes `other = 0.0` on both `x` and `dY` loads (`PROVED`);
- `_grouped_gemm_dX_kernel` (`lines 74–75, 171–186`) asserts `tl.static_assert(N % BLOCK_SIZE_N == 0)` and only omits `other=` along `row_mask` (`M`), which is the **non-contracted outer row axis** of `tl.dot(dY[M, N], w[N, K])` and is masked out again by `store_mask = row_mask` at `tl.store` (`PROVED`).

**Fix**: Add `other = 0.0` to `tl.load` at lines `384` and `391` of `backward.py` (matching `_grouped_gemm_dW_per_expert_kernel` at lines `540` and `548`).

---

### 3. `unslothai/unsloth` — Unguarded All-`-inf` / Ignored-Row `NaN` in `cross_entropy_loss.py` (`TRITON_STORE_NAN_POISONING`)

- **Commit**: `4fd9eec`
- **File**: `unsloth/kernels/cross_entropy_loss.py`, lines `114–130` (`_cross_entropy_forward`) and `365–381` (`_cross_entropy_backward`)
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton cross_entropy_loss.py
  # - _log1p / _softplus / _expm1_neg:      PROVED (lean=true)
  # - _cross_entropy_forward (line 57):     FAIL   (blocks=19, lean=true) -> [TRITON_STORE_NAN_POISONING] line 130
  # - _chunked_cross_entropy_forward:       PROVED (blocks=34, lean=true)
  # - _cross_entropy_backward (line 300):   FAIL   (blocks=16, lean=true) -> [TRITON_STORE_NAN_POISONING] line 381
  ```

**Root Cause & Exact Preconditions**:
1. Unlike `_chunked_cross_entropy_forward` in the **same file** (which explicitly guards `c = tl.where(c == -float("inf"), 0.0, c)` at line `220` and is `PROVED` by `oplean`), `_cross_entropy_forward` (`line 114`) computes `c = tl.max(logits, 0)` and `tl.exp(logits - c)` without guarding `c == -inf`, writing `NaN` to `logsumexp_ptr` whenever all logits in a row are `-inf` (e.g., masked vocabulary slices or `N_VOCAB == 0`).
2. In `_cross_entropy_backward` (`lines 344–381`), ignored padding tokens (`label_idx == -100`) set `dloss = 0.0` in host memory (`loss_backward`) rather than early-exiting in the kernel, and evaluate `y = tl.exp(logits - logsumexp)` followed by `y * dloss` (`line 369`). For normal finite logits on `label_idx == -100`, `y * 0.0 == 0.0`; however, if an uninitialized/masked padding row contains `-inf` (`logsumexp = -inf`) or `exp`-overflowing logits (`+inf`), IEEE-754 `NaN * 0.0` / `inf * 0.0` evaluates to `NaN`, poisoning `dlogits` across the entire row instead of zeroing ignored positions.

**Fix**: Add `c = tl.where(c == -float("inf"), 0.0, c)` in `_cross_entropy_forward` (matching `_chunked_cross_entropy_forward:220`), and short-circuit `dloss == 0.0` (or `label_idx == -100`) in `_cross_entropy_backward` by storing `0.0` directly without computing `tl.exp(logits - logsumexp) * dloss`.

---

### 4. `unslothai/unsloth` — Signed `int32` Pointer Offset Overflow in `int4_packed.py` (`TRITON_I32_PTR_OVERFLOW`)

- **Commit**: `4fd9eec`
- **File**: `unsloth/kernels/int4_packed.py`, lines `117, 203, 247, 588`
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton int4_packed.py --check-large-tensor
  # - _as_float / _unpack_tile:  PROVED (lean=true)
  # - _unpack_tile3 / _dequant_kernel / _gemv_kernel / _dequant_repacked_kernel:
  #   FAIL (lean=true) -> [TRITON_I32_PTR_OVERFLOW]
  ```

**Root Cause & Fix**: `pid` and tile row/column indices (`rm`, `rn`) stay in default 32-bit `tl.int32` when multiplied by matrix strides, overflowing signed `int32` (`2^31 - 1`) on large weight/activation buffers (`>= 2B` elements). Cast `pid` / row offsets with `.to(tl.int64)` prior to stride multiplication.

---

### 5. `sgl-project/sglang` — Empty Prefix+Suffix `NaN` & Unzeroed Tail Loads in `merge_state.py` (`TRITON_STORE_NAN_POISONING`)

- **Commit**: `a9a79df`
- **File**: `python/sglang/kernels/ops/attention/merge_state.py`, lines `27–59`
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton merge_state.py
  # - merge_state_kernel (line 9): FAIL (blocks=4, ops=68, lean=true)
  #   [TRITON_STORE_NAN_POISONING] line 37 (blocks=[0, 1])
  ```

**Root Cause**:
`merge_state_kernel` normalizes `±inf` LSE inputs to `-inf`, computes `max_lse = tl.maximum(p_lse, s_lse)`, and evaluates `p_scale = tl.exp(p_lse - max_lse)` and `out_se = p_scale + s_scale` (`lines 31–37`) without guarding `max_lse == -inf`. Whenever both prefix and suffix KV splits are empty (e.g., CUDA-graph `0`-length padded slots or sparse/DCP queries with `0` keys), `(-inf) - (-inf) = NaN` poisons both `output_lse` (`line 37`) and `output` (`line 59`). In addition, `tl.load(..., mask=head_mask)` at lines `41` and `48` omits `other=0.0`.

**Fix**: Guard `safe_max = tl.where(max_lse == float("-inf"), 0.0, max_lse)` before subtracting `safe_max`, and pass `other=0.0` at lines `41` and `48`.

---

### 6. `sgl-project/sglang` — `int32` KV-Cache Offset Overflow & Empty-Split `NaN` in `decode_attention.py`

- **Commit**: `a9a79df`
- **File**: `python/sglang/kernels/ops/attention/decode_attention.py`, lines `341, 431, 711, 809, 1119, 1133, 1724`
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton decode_attention.py --check-large-tensor
  # - tanh / remap_xcd / cal_num_split_wgs: PROVED (lean=true)
  # - _fwd_kernel_stage1 / _fwd_grouped_kernel_stage1 / _fwd_kernel_stage2 / _lean_attention_decode_kernel:
  #   FAIL (blocks=25..82, lean=true) -> [TRITON_I32_PTR_OVERFLOW], [TRITON_STORE_NAN_POISONING]
  ```

**Root Cause**:
1. In `_fwd_kernel_stage1` (`line 341`), `_fwd_grouped_kernel_stage1` (`line 711`), `_fwd_kernel_stage2` (`line 1119`), and `_lean_attention_decode_kernel` (`line 1724`), `kv_loc` / `offs_buf_o` is computed in 32-bit `int32` (`kv_loc * stride_buf_kbs`) without `.to(tl.int64)`, overflowing `2^31 - 1` once the KV cache reaches `2M` tokens at `8 × 128` heads/dim (whereas `extend_attention.py:607` explicitly casts `offs_kv_loc.to(tl.int64)`).
2. In `_fwd_kernel_stage1` (`line 431`), `_fwd_grouped_kernel_stage1` (`line 809`), and `_fwd_kernel_stage2` (`line 1133`), online-softmax rescaling computes `re_scale = tl.exp(e_max - n_e_max)` with `e_max = -inf` and `n_e_max = -inf` when a KV split has `0` valid tokens, producing `(-inf) - (-inf) = NaN`.

**Fix**: Cast `kv_loc = kv_loc.to(tl.int64)` (and stage-2 buffer offsets to `tl.int64`), and guard `safe_n_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)`.

---

### 7. `FlagOpen/FlagGems` — Missing `other=0.0` Before `tl.sum` in `softmax.py` Backward Kernels (`TRITON_SUM_UNMASKED_OR_UNINIT_TAIL`)

- **Commit**: `519ea4f`
- **File**: `src/flag_gems/ops/softmax.py`, lines `210–226` (`softmax_backward_kernel_non_inner`) and `265–284` (`softmax_backward_kernel_inner`)
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton softmax.py
  # - softmax_kernel_non_inner / next_multiple_of / prev_multiple_of: PROVED (lean=true)
  # - softmax_backward_kernel_non_inner (line 185): FAIL (lean=true) -> [TRITON_SUM_UNMASKED_OR_UNINIT_TAIL] line 212
  # - softmax_backward_kernel_inner (line 232):     FAIL (lean=true) -> [TRITON_SUM_UNMASKED_OR_UNINIT_TAIL] line 267
  ```

**Root Cause**:
Both softmax backward kernels load `out_tile` and `out_grad_tile` with `mask=mask` **without `other=0.0`** and reduce `out_tile * out_grad_tile` with `tl.sum`:
```python
        scale = tl.zeros([TILE_M, TILE_N], dtype=tl.float32)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = (m_offsets[:, None] < M) & (n_offsets[None, :] < N)
            out_tile = tl.load(out_ptr + offsets, mask=mask).to(tl.float32)          # <-- missing other=0.0!
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32) # <-- missing other=0.0!
            scale += out_tile * out_grad_tile
        scale = tl.sum(scale, axis=1)
```
On any multi-tile row where `N > TILE_N` and `N % TILE_N != 0` (or `ONE_TILE_PER_CTA=True` when uninitialized registers contain non-zero/`NaN` bits), masked-out lanes `[N % TILE_N, TILE_N)` in the final iteration retain the previous tile's floats in `out_tile` / `out_grad_tile` registers and accumulate `y * dy` **a second time** into `scale`, corrupting `in_grad = out_tile * (out_grad_tile - scale[:, None])` across the entire row!

**Fix**: Add `other=0.0` to all masked `out_tile` and `out_grad_tile` `tl.load` calls in `softmax_backward_kernel_non_inner` (`lines 210–211`) and `softmax_backward_kernel_inner` (`lines 265–266, 281–282, 361–362`).

---

### 8. `FlagOpen/FlagGems` — Unmasked Tie-Count `tl.sum` in `amin.py` & All-`-inf` `NaN` in `logcumsumexp.py`

- **Commit**: `519ea4f`
- **Files**: `src/flag_gems/ops/amin.py:78–80` and `src/flag_gems/ops/logcumsumexp.py:53–58, 148–154`
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-triton amin.py
  # - _logical_offset / amin_kernel_1 / amin_kernel_2 / amin_kernel: PROVED (lean=true)
  # - amin_backward_kernel (line 59): FAIL (lean=true) -> [TRITON_SUM_UNMASKED_OR_UNINIT_TAIL] line 79 (blocks=[0, 2])
  ./.lake/build/bin/oplean audit-triton logcumsumexp.py
  # - logcumsumexp_kernel / logcumsumexp_kernel_3d:          FAIL   (lean=true) -> [TRITON_STORE_NAN_POISONING]
  # - logcumsumexp_backward_combine / logcumsumexp_backward_kernel: PROVED (lean=true)
  ```

**Root Cause & Fix**:
1. **`amin_backward_kernel` (`amin.py:78–80`)**: `value = tl.load(inp + input_offset, mask=mask)` omits `other=` (unlike `amin_kernel_1:24`, which passes `other=float("inf")` and is `PROVED`), so out-of-bounds lanes compare equal to `minimum` whenever `minimum == 0.0` (e.g. `torch.tensor([0.0, 1.0, 2.0])` with `BLOCK_SIZE = 4`), inflating `tl.sum((value == minimum).to(tl.int32))` and halving the backward gradient (`[0.5, 0.0, 0.0]` instead of `[1.0, 0.0, 0.0]`). Fix by passing `other=float("inf")` and masking `(value == minimum) & mask`.
2. **`logcumsumexp_kernel` & `logcumsumexp_kernel_3d` (`logcumsumexp.py:53–58, 148–154`)**: Subtracts `global_max` (`r - global_max`) without guarding `global_max == -inf`, yielding `(-inf) - (-inf) = NaN` on all-`-inf` slices (whereas `logcumsumexp_backward_kernel` in the same file guards `is_neg_inf = max_val == float("-inf")` and is `PROVED`).

---

### 9. `vllm` & `sglang` — Missing `.release.gpu` / `fence.acq_rel.gpu` in Compiled Split-K `Marlin` PTX (`UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE`)

- **Commits**: `vllm` @ `6d779a4` (`csrc/quantization/marlin/marlin_template.h:425–433`, `csrc/moe/marlin_moe_wna16/marlin_template.h:561–569`); `sglang` @ `a9a79df` (`python/sglang/kernels/jit/csrc/gemm/marlin/marlin_template.h:448–455`)
- **CLI Verification (on `nvcc -ptx -arch=sm_90a` output)**:
  ```bash
  ./.lake/build/bin/oplean audit-universal marlin_splitk.ptx --hw-spec specs/hardware/nvidia_sm90a.json
  # [oplean] universal audit marlin_splitk.ptx (nvidia_sm90a): FAIL (blocks=1, lean=true)
  #   [UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE]: Cross-CTA lock store executed without GPU-scope fence.acq_rel.gpu / st.global.release.gpu.
  ```

**Root Cause & Fix**: In Split-K `use_atomic_add = true` mode, CTA `slice_idx == 0` zeros global `C` (`st.global.v4.u32`), executes CTA-local `bar.sync 0` (`__syncthreads()`), and writes `locks[locks_off] = 1 - slice_count` via a relaxed `st.global.b32`. Peer CTAs on other SMs spin on `ld.global.acquire.gpu.b32` (`wait_negative_and_add`) and immediately issue `atomicAdd` on `C` before CTA 0's global zeroing stores are guaranteed visible across GPC L2 partitions. Replace the lock write with `st.global.release.gpu.b32` (or precede it with `fence.acq_rel.gpu;`).

---

### 10. `vllm` & `flashinfer` — Cross-Warp Shared-Memory Reduction WAR Race in Compiled PTX (`UNIVERSAL_SHARED_EPOCH_RACE`)

- **Commits**: `vllm` @ `6d779a4` (`csrc/minimax_reduce_rms_kernel.cu:144–167, 264`); `flashinfer` @ `4f3c43cf` (`include/flashinfer/comm/trtllm_allreduce.cuh:348–360, 502, 520, 940, 1035`)
- **CLI Verification (on `nvcc -ptx -arch=sm_90a` output)**:
  ```bash
  ./.lake/build/bin/oplean audit-universal allreduce_norm.ptx --hw-spec specs/hardware/nvidia_sm90a.json
  # [oplean] universal audit allreduce_norm.ptx (nvidia_sm90a): FAIL (blocks=1, lean=true)
  #   [UNIVERSAL_SHARED_EPOCH_RACE]: Shared-memory read/write hazard across warps without an intervening CTA barrier (bar.sync / s_barrier).
  ```

**Root Cause & Fix**: Both `blockReduceSumV2` (`vllm`) and `block_reduce_sum` (`flashinfer`) lower to PTX `st.shared.f32` -> `bar.sync 0` -> `ld.shared.f32` **without a trailing `bar.sync 0`**, and are invoked back-to-back across loop iterations / pre- and post-residual RMSNorm reductions, allowing fast warps to overwrite shared reduction slots before slow warps complete `ld.shared.f32` from the prior reduction. Add a `bar.sync 0` (`__syncthreads()`) between consecutive shared-memory reductions.
