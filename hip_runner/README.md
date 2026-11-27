# RoofLean RDNA3 (`gfx1100`) Verified `.co` HIP Runner

Standalone C++17 HIP host loader for executing RoofLean's machine-checked RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT) ELF64 code objects on live ROCm hardware via `hipModuleLoad` / `hipModuleGetFunction` / `hipModuleLaunchKernel`.

## 1. Emit the Verified RDNA3 Code Objects

From the repository root (`/path/to/rooflean`):

```bash
lake build
lake exe rooflean_emit --all --out /tmp/rooflean_verified_co
```

This writes:
- `/tmp/rooflean_verified_co/all_reduce_rdna3_verified.co` (`AllReduceRdna3`, 40-byte kernarg ABI)
- `/tmp/rooflean_verified_co/swizzled_transpose_rdna3_verified.co` (`SwizzledTransposeRdna3`, 24-byte kernarg ABI, 4096B LDS)
- `/tmp/rooflean_verified_co/wmma_gemm_rdna3_verified.co` (`WmmaGemmRdna3`, 24-byte kernarg ABI, `v_wmma_f32_16x16x16_bf16`)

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

Verify all three RDNA3 kernels against CPU golden references:

```bash
./hip_runner/run_verified_co --all-dir /tmp/rooflean_verified_co
```

Or run an individual `.co` file:

```bash
./hip_runner/run_verified_co --kernel all_reduce_rdna3 --co /tmp/rooflean_verified_co/all_reduce_rdna3_verified.co
./hip_runner/run_verified_co --kernel swizzled_transpose_rdna3 --co /tmp/rooflean_verified_co/swizzled_transpose_rdna3_verified.co
./hip_runner/run_verified_co --kernel wmma_gemm_rdna3 --co /tmp/rooflean_verified_co/wmma_gemm_rdna3_verified.co
```
