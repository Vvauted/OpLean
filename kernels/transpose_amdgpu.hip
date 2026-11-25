// AMD CDNA3 (gfx942 / MI300X) 32x32 XOR-swizzled LDS transpose kernel.
// Emit native gfx942 ISA via open-source LLVM HIP toolchain and verify with RoofLean:
//   hipcc --offload-arch=gfx942 -O3 -S kernels/transpose_amdgpu.hip -o /tmp/transpose.s
//   python3 -m frontend.rooflean_cli verify-amdgpu /tmp/transpose.s

#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void transpose_lds_swizzle_gfx942(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int M,
    int N)
{
    __shared__ float tile[32][32];

    const int bx = blockIdx.x * 32;
    const int by = blockIdx.y * 32;
    const int x = threadIdx.x;  // [0..32)
    const int y = threadIdx.y;  // [0..32)

    const int in_col = bx + x;
    const int in_row = by + y;
    if (in_row < M && in_col < N) {
        tile[y][x ^ y] = inp[in_row * N + in_col];
    }
    __syncthreads();

    const int out_row = bx + y;
    const int out_col = by + x;
    if (out_row < N && out_col < M) {
        out[out_row * M + out_col] = tile[x][y ^ x];
    }
}
