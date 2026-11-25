// Compile on Hopper H100:
//   nvcc -O3 -arch=sm_90 kernels/transpose_sm90.cu -o build/transpose_sm90
// Profile with Nsight Compute:
//   ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum ./build/transpose_sm90 --variant smem_swizzle --M 4096 --N 4096 --iters 1 --warmup 0

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(err));                                 \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

constexpr int TILE_DIM = 32;

__global__ void transpose_naive_kernel(const float* __restrict__ inp,
                                       float* __restrict__ out,
                                       int M, int N) {
  int col = blockIdx.x * TILE_DIM + threadIdx.x;
  int row = blockIdx.y * TILE_DIM + threadIdx.y;
  if (row < M && col < N) {
    out[col * M + row] = inp[row * N + col];
  }
}

__global__ void transpose_smem_naive_kernel(const float* __restrict__ inp,
                                            float* __restrict__ out,
                                            int M, int N) {
  __shared__ float tile[TILE_DIM][TILE_DIM];
  int in_col = blockIdx.x * TILE_DIM + threadIdx.x;
  int in_row = blockIdx.y * TILE_DIM + threadIdx.y;
  if (in_row < M && in_col < N) {
    tile[threadIdx.y][threadIdx.x] = inp[in_row * N + in_col];
  }
  __syncthreads();

  int out_col = blockIdx.y * TILE_DIM + threadIdx.x;
  int out_row = blockIdx.x * TILE_DIM + threadIdx.y;
  if (out_row < N && out_col < M) {
    // Column read along threadIdx.x triggers 32-way SMEM bank conflicts (31 extra replays).
    out[out_row * M + out_col] = tile[threadIdx.x][threadIdx.y];
  }
}

__global__ void transpose_smem_swizzle_kernel(const float* __restrict__ inp,
                                              float* __restrict__ out,
                                              int M, int N) {
  // Exact 32x32 SMEM footprint (0 padding bytes), certified 0 bank conflicts by RoofLean.
  __shared__ float tile[TILE_DIM][TILE_DIM];
  int in_col = blockIdx.x * TILE_DIM + threadIdx.x;
  int in_row = blockIdx.y * TILE_DIM + threadIdx.y;
  if (in_row < M && in_col < N) {
    tile[threadIdx.y][threadIdx.x ^ threadIdx.y] = inp[in_row * N + in_col];
  }
  __syncthreads();

  int out_col = blockIdx.y * TILE_DIM + threadIdx.x;
  int out_row = blockIdx.x * TILE_DIM + threadIdx.y;
  if (out_row < N && out_col < M) {
    out[out_row * M + out_col] = tile[threadIdx.x][threadIdx.y ^ threadIdx.x];
  }
}

static void launch_variant(const std::string& variant,
                           const float* d_in, float* d_out,
                           int M, int N) {
  dim3 block(TILE_DIM, TILE_DIM);
  dim3 grid((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);
  if (variant == "naive") {
    transpose_naive_kernel<<<grid, block>>>(d_in, d_out, M, N);
  } else if (variant == "smem_naive") {
    transpose_smem_naive_kernel<<<grid, block>>>(d_in, d_out, M, N);
  } else if (variant == "smem_swizzle") {
    transpose_smem_swizzle_kernel<<<grid, block>>>(d_in, d_out, M, N);
  } else {
    std::fprintf(stderr, "Unknown variant: %s\n", variant.c_str());
    std::exit(EXIT_FAILURE);
  }
  CUDA_CHECK(cudaGetLastError());
}

static void run_bench(const std::string& variant,
                      const float* d_in, float* d_out,
                      const std::vector<float>& h_in,
                      int M, int N, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) {
    launch_variant(variant, d_in, d_out, M, N);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) {
    launch_variant(variant, d_in, d_out, M, N);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  float avg_ms = ms / static_cast<float>(iters);

  std::vector<float> h_out(static_cast<size_t>(M) * N, 0.0f);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_err = 0.0;
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      double diff = std::fabs(static_cast<double>(h_out[static_cast<size_t>(j) * M + i]) -
                              static_cast<double>(h_in[static_cast<size_t>(i) * N + j]));
      if (diff > max_err) max_err = diff;
    }
  }

  double total_bytes = 2.0 * static_cast<double>(M) * N * sizeof(float);
  double gbps = (total_bytes / 1e9) / (avg_ms / 1e3);
  std::printf("variant=%-13s M=%d N=%d avg_ms=%.4f eff_GBps=%.2f max_err=%.2e rooflean_hbm_bytes=%.0f\n",
              variant.c_str(), M, N, avg_ms, gbps, max_err, total_bytes);
  if (max_err > 1e-6) {
    std::fprintf(stderr, "Verification FAILED for variant=%s (max_err=%e)\n",
                 variant.c_str(), max_err);
    std::exit(EXIT_FAILURE);
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

int main(int argc, char** argv) {
  std::string variant = "all";
  int M = 4096;
  int N = 4096;
  int warmup = 20;
  int iters = 100;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--variant") == 0 && i + 1 < argc) {
      variant = argv[++i];
    } else if (std::strcmp(argv[i], "--M") == 0 && i + 1 < argc) {
      M = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--N") == 0 && i + 1 < argc) {
      N = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    }
  }

  size_t count = static_cast<size_t>(M) * N;
  std::vector<float> h_in(count);
  for (size_t i = 0; i < count; ++i) {
    h_in[i] = static_cast<float>((i % 1024) * 0.25);
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, count * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), count * sizeof(float), cudaMemcpyHostToDevice));

  if (variant == "all") {
    run_bench("naive", d_in, d_out, h_in, M, N, warmup, iters);
    run_bench("smem_naive", d_in, d_out, h_in, M, N, warmup, iters);
    run_bench("smem_swizzle", d_in, d_out, h_in, M, N, warmup, iters);
  } else {
    run_bench(variant, d_in, d_out, h_in, M, N, warmup, iters);
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return 0;
}
