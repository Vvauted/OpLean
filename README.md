# RoofLean

GPU kernel verification in Lean 4: functional correctness, memory/cost bounds, and synchronization checks for AMD CDNA3 (`gfx942`) and NVIDIA SM90 PTX.

Everything is written in Lean 4 (no Python, no external SMT solvers, no `sorry`, no custom axioms).

## Quick start

Requires [elan](https://github.com/leanprover/elan) (toolchain pinned in `lean-toolchain`).

```bash
lake build
lake test
lake env lean RoofLean/AxiomsCheck.lean
```

CLI examples:

```bash
# Audit an AMDGPU CDNA3 assembly kernel (cyclic CFG s_waitcnt + LDS checks)
lake exe rooflean audit-amdgpu tests/fixtures/mi300x_cfg_gemm_loop_ok.s

# Decode and audit the included ROCm/aiter MI300X .co binaries
lake exe rooflean scan-amdgpu-corpus tests/corpus/aiter_gfx942 --check-relax

# Check an SM90 PTX kernel or a constant-factor optimization
lake exe rooflean verify-ptx tests/fixtures/hopper_gemm_ok.ptx
lake exe rooflean verify-opt tests/fixtures/div96_naive.ptx tests/fixtures/div96_fast.ptx
```

## Layout

- `RoofLean/Core/`, `Layout/`, `Sync/`, `Machine/`: HBM/SMEM cost model, 32-bank XOR swizzle, SM90 `mbarrier`, and a 32-lane SIMT machine model.
- `RoofLean/Kernels/`, `Opt/`: proofs for tiled GEMM, FlashAttention, swizzled transpose, fast divmod, 128-bit vector loads, kernel fusion, and pipelining.
- `RoofLean/AMDGPU/`: CDNA3 (`gfx942`) ISA spec generated from AMD GPUOpen XML (1,150 instructions), cyclic CFG `s_waitcnt` scoreboard invariants, and multi-width LDS bank-conflict checks.
- `RoofLean/AxiomsCheck.lean`: `#print axioms` check across all 59 proved theorems.
- `RoofLeanTool/`: Lean CLI (`rooflean`) and test runner (`rooflean_test`) with ELF/MsgPack `.co` decoder, ASM/PTX parsers, CFG solver, and Lean certificate emitter.
- `specs/amdgpu/`: CDNA3 ISA table extracted from GPUOpen XML.
- `tests/corpus/aiter_gfx942/`: 5 unmodified MI300X `.co` kernels from `ROCm/aiter`.

## MI300X (`ROCm/aiter`) corpus status

Results from `scan-amdgpu-corpus` on the 5 included MI300X `.co` binaries (details in [reports/mi300x_aiter_audit.md](reports/mi300x_aiter_audit.md)):

| Kernel | Decode | CFG proof | Note |
| --- | --- | --- | --- |
| `bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co` | 100% (1159/1159) | Proved (9.1s) | `CfgRegSafe` |
| `flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` | 100% (1375/1375) | Proved (17.8s) | `CfgRegSafe` |
| `all_reduce.co` | 100% (763/763) | Fail | path-insensitive join |
| `allreduce_rmsnorm_N8192.co` | 100% (1437/1437) | Fail | path-insensitive join |
| `fwd_hd128_bf16_causal_rtz.co` | 100% (2486/2486) | Fail | parity-merged ping-pong loop |
