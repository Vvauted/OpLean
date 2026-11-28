# RoofLean RDNA3 (`gfx1100`) Verified `.co` HIP Runner

Standalone C++17 HIP host loader for executing RoofLean's machine-checked RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT) ELF64 code objects on live ROCm hardware via `hipModuleLoad` / `hipModuleGetFunction` / `hipModuleLaunchKernel`.

## 1. Emit the Verified RDNA3 Code Objects

From the repository root (`/path/to/rooflean`):

```bash
lake build
lake exe rooflean_emit --all --out /tmp/rooflean_verified_co --manifest /tmp/rooflean_verified_co/cert_manifest.json
```

This writes the SHA-256 certification manifest plus all RDNA3 (`gfx1100`) `.co` binaries:
- `/tmp/rooflean_verified_co/all_reduce_rdna3_verified.co` (`AllReduceRdna3`, 40-byte kernarg ABI)
- `/tmp/rooflean_verified_co/swizzled_transpose_rdna3_verified.co` (`SwizzledTransposeRdna3`, 24-byte kernarg ABI, 4096B LDS)
- `/tmp/rooflean_verified_co/wmma_gemm_rdna3_verified.co` (`WmmaGemmRdna3`, 24-byte kernarg ABI, `v_wmma_f32_16x16x16_bf16`)
- `/tmp/rooflean_verified_co/tiled_wmma_gemm_rdna3_verified.co` (`TiledWmmaGemmRdna3`, 40-byte kernarg ABI, 2048B LDS, multi-CTA double-buffered `ping_pong` K-loop `v_wmma_f32_16x16x16_bf16`)
- `/tmp/rooflean_verified_co/industrial_wmma_gemm_rdna3_verified.co` (`IndustrialWmmaGemmRdna3`, 8 waves/CTA, 128×128×32 K-loop WMMA GEMM)
- `/tmp/rooflean_verified_co/swizzled_transpose_64_rdna3_verified.co` (`SwizzledTransposeMultiWaveRdna3`, 4 waves/CTA, 64×64 XOR-swizzled transpose, 16384B LDS)
- `/tmp/rooflean_verified_co/fused_fma_reduce_rdna3_verified.co` (`FusedFmaReduceRdna3`, 4 waves/CTA, 40-byte kernarg ABI, 512B LDS, fused FMA + 128-lane butterfly reduction)

## 2. Build the Host Runner

On Linux with ROCm 6.x (`hipcc` + `Makefile`):

```bash
cd hip_runner
make
```

Or on Windows / WSL2 without ROCm headers installed inside Linux, cross-compile a standalone binary that dynamically loads `amdhip64_6.dll` (`ROCm` Windows HIP driver runtime):

```powershell
x86_64-w64-mingw32-g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -static -DROOFLEAN_WIN_DLOPEN_HIP hip_runner\run_verified_co.cpp -o run_verified_co.exe
```

Or using CMake (`-DCMAKE_PREFIX_PATH=/opt/rocm`):

```bash
cmake -S hip_runner -B hip_runner/build -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build hip_runner/build
```

## 3. Run & Verify on RX 7900 XT (`gfx1100`)

The runner automatically selects the first detected `gfx1100` / `RX 7900` GPU (override with `--device <id>`).

Verify all four RDNA3 kernels against CPU golden references (plus `2048x2048x1024` benchmark for `TiledWmmaGemmRdna3`):

```bash
./hip_runner/run_verified_co --all-dir /tmp/rooflean_verified_co
```

Or run an individual `.co` file:

```bash
./hip_runner/run_verified_co --kernel all_reduce_rdna3 --co /tmp/rooflean_verified_co/all_reduce_rdna3_verified.co
./hip_runner/run_verified_co --kernel swizzled_transpose_rdna3 --co /tmp/rooflean_verified_co/swizzled_transpose_rdna3_verified.co
./hip_runner/run_verified_co --kernel wmma_gemm_rdna3 --co /tmp/rooflean_verified_co/wmma_gemm_rdna3_verified.co
./hip_runner/run_verified_co --kernel tiled_wmma_gemm_rdna3 --co /tmp/rooflean_verified_co/tiled_wmma_gemm_rdna3_verified.co
./hip_runner/run_verified_co --kernel industrial_wmma_gemm_rdna3 --co /tmp/rooflean_verified_co/industrial_wmma_gemm_rdna3_verified.co
./hip_runner/run_verified_co --kernel swizzled_transpose_64_rdna3 --co /tmp/rooflean_verified_co/swizzled_transpose_64_rdna3_verified.co
./hip_runner/run_verified_co --kernel fused_fma_reduce_rdna3 --co /tmp/rooflean_verified_co/fused_fma_reduce_rdna3_verified.co
```

## 4. Verified Hardware Output (`AMD Radeon RX 7900 XT`, `gfx1100`, HIP `60140252`)

```text
[run_verified_co] HIP runtime version: 60140252
[run_verified_co] Detected device 0: AMD Radeon(TM) Graphics (gcnArchName=gfx1036)
[run_verified_co] Detected device 1: AMD Radeon RX 7900 XT (gcnArchName=gfx1100)
[run_verified_co] Selected device 1: AMD Radeon RX 7900 XT (gcnArchName=gfx1100)
[PASS] AllReduceRdna3 (N=4096, Wave32, mode=1 & mode=0, elapsed=0.883 ms) verified against Lean spec
[PASS] SwizzledTransposeRdna3 (64x128, Wave32, 32x32 XOR swizzle, elapsed=0.0354 ms) verified against Lean spec
[PASS] WmmaGemmRdna3 (16x16x16 IEEE-754 BF16->FP32, Wave32, elapsed=0.0203 ms) bit-exact match
[PASS] TiledWmmaGemmRdna3 (64x64x32, k_loop=0, grid=(4,4,1), elapsed=0.0231 ms) bit-exact match (4096 elems)
[PASS] TiledWmmaGemmRdna3 (128x128x64, k_loop=1, grid=(8,8,1), elapsed=0.011 ms) bit-exact match (16384 elems)
[BENCH] TiledWmmaGemmRdna3 (2048x2048x1024, k_loop=31, grid=(128,128,1), avg=1.11344 ms, 7.71477 TFLOPS, 22.6019 GB/s, 64-pt bit-exact check OK)
```
