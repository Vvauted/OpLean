// Copyright (c) 2026 RoofLean contributors. All rights reserved.
// Released under Apache 2.0 license.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define HIP_CHECK(expr)                                                               \
  do {                                                                                \
    hipError_t err__ = (expr);                                                        \
    if (err__ != hipSuccess) {                                                        \
      std::cerr << "[run_verified_co] HIP error at " << __FILE__ << ":" << __LINE__   \
                << " (" << #expr << "): " << hipGetErrorString(err__) << " ("         \
                << static_cast<int>(err__) << ")\n";                                  \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (false)

namespace {

// Exact AMDHSA 40-byte kernarg ABI verified by AllReduceRdna3.abi_valid
struct alignas(8) AllReduceRdna3Args {
  void* x_ptr;
  void* y_ptr;
  void* scale_ptr;
  void* out_ptr;
  std::uint32_t mode;
  std::uint32_t n;
};
static_assert(sizeof(AllReduceRdna3Args) == 40,
              "AllReduceRdna3 kernarg ABI must be 40 bytes");

// Exact AMDHSA 24-byte kernarg ABI verified by SwizzledTransposeRdna3.abi_valid
struct alignas(8) SwizzledTransposeRdna3Args {
  void* in_ptr;
  void* out_ptr;
  std::uint32_t M;
  std::uint32_t N;
};
static_assert(sizeof(SwizzledTransposeRdna3Args) == 24,
              "SwizzledTransposeRdna3 kernarg ABI must be 24 bytes");

// Exact AMDHSA 24-byte kernarg ABI verified by WmmaGemmRdna3.abi_valid
struct alignas(8) WmmaGemmRdna3Args {
  void* A_ptr;
  void* B_ptr;
  void* D_ptr;
};
static_assert(sizeof(WmmaGemmRdna3Args) == 24,
              "WmmaGemmRdna3 kernarg ABI must be 24 bytes");

inline std::uint16_t floatToBf16Exact(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16ToFloat(std::uint16_t b) {
  std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline std::uint32_t floatToBits(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

hipFunction_t loadKernelFunction(const std::string& coPath,
                                 const char* symbolName,
                                 hipModule_t* outModule) {
  HIP_CHECK(hipModuleLoad(outModule, coPath.c_str()));
  hipFunction_t fn = nullptr;
  HIP_CHECK(hipModuleGetFunction(&fn, *outModule, symbolName));
  return fn;
}

bool verifyAllReduceRdna3(const std::string& coPath) {
  constexpr std::uint32_t N = 4096;
  static_assert(N % 32 == 0, "AllReduceRdna3 grid expects N divisible by 32");
  const std::size_t bytes = static_cast<std::size_t>(N) * sizeof(std::uint32_t);

  std::vector<std::uint32_t> hX(N), hY(N), hScale(N), hOut(N, 0);
  for (std::uint32_t i = 0; i < N; ++i) {
    hX[i] = (i * 17u + 3u);
    hY[i] = (i * 31u + 5u);
    hScale[i] = ((i % 13u) + 1u);
  }

  void* dX = nullptr;
  void* dY = nullptr;
  void* dScale = nullptr;
  void* dOut = nullptr;
  HIP_CHECK(hipMalloc(&dX, bytes));
  HIP_CHECK(hipMalloc(&dY, bytes));
  HIP_CHECK(hipMalloc(&dScale, bytes));
  HIP_CHECK(hipMalloc(&dOut, bytes));

  HIP_CHECK(hipMemcpy(dX, hX.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dY, hY.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dScale, hScale.data(), bytes, hipMemcpyHostToDevice));

  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, "AllReduceRdna3", &mod);

  for (std::uint32_t mode : {1u, 0u}) {
    HIP_CHECK(hipMemset(dOut, 0, bytes));
    AllReduceRdna3Args args{dX, dY, dScale, dOut, mode, N};
    std::size_t argSize = sizeof(args);
    void* config[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER,
        &args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,
        &argSize,
        HIP_LAUNCH_PARAM_END,
    };

    HIP_CHECK(hipModuleLaunchKernel(fn, N / 32u, 1u, 1u, 32u, 1u, 1u,
                                    0u, nullptr, nullptr, config));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(hOut.data(), dOut, bytes, hipMemcpyDeviceToHost));

    for (std::uint32_t i = 0; i < N; ++i) {
      std::uint32_t expected =
          (mode != 0u) ? ((hX[i] + hY[i]) * hScale[i]) : (hX[i] + hY[i]);
      if (hOut[i] != expected) {
        std::cerr << "[FAIL] AllReduceRdna3 mode=" << mode << " idx=" << i
                  << " got=" << hOut[i] << " expected=" << expected << "\n";
        HIP_CHECK(hipModuleUnload(mod));
        HIP_CHECK(hipFree(dX));
        HIP_CHECK(hipFree(dY));
        HIP_CHECK(hipFree(dScale));
        HIP_CHECK(hipFree(dOut));
        return false;
      }
    }
  }

  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dX));
  HIP_CHECK(hipFree(dY));
  HIP_CHECK(hipFree(dScale));
  HIP_CHECK(hipFree(dOut));
  std::cout << "[PASS] AllReduceRdna3 (N=" << N
            << ", Wave32, mode=1 & mode=0) verified against Lean spec\n";
  return true;
}

bool verifySwizzledTransposeRdna3(const std::string& coPath) {
  constexpr std::uint32_t M = 64;
  constexpr std::uint32_t N = 128;
  static_assert(M % 32 == 0 && N % 32 == 0,
                "SwizzledTransposeRdna3 tiles are 32x32");
  const std::size_t count = static_cast<std::size_t>(M) * N;
  const std::size_t bytes = count * sizeof(std::uint32_t);

  std::vector<std::uint32_t> hIn(count), hOut(count, 0);
  for (std::uint32_t r = 0; r < M; ++r) {
    for (std::uint32_t c = 0; c < N; ++c) {
      hIn[r * N + c] = 0x10000000u + r * 1000u + c;
    }
  }

  void* dIn = nullptr;
  void* dOut = nullptr;
  HIP_CHECK(hipMalloc(&dIn, bytes));
  HIP_CHECK(hipMalloc(&dOut, bytes));
  HIP_CHECK(hipMemcpy(dIn, hIn.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dOut, 0, bytes));

  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, "SwizzledTransposeRdna3", &mod);

  SwizzledTransposeRdna3Args args{dIn, dOut, M, N};
  std::size_t argSize = sizeof(args);
  void* config[] = {
      HIP_LAUNCH_PARAM_BUFFER_POINTER,
      &args,
      HIP_LAUNCH_PARAM_BUFFER_SIZE,
      &argSize,
      HIP_LAUNCH_PARAM_END,
  };

  // wg_id_x iterates tile columns (N / 32), wg_id_y iterates tile rows (M / 32)
  HIP_CHECK(hipModuleLaunchKernel(fn, N / 32u, M / 32u, 1u, 32u, 1u, 1u,
                                  0u, nullptr, nullptr, config));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(hOut.data(), dOut, bytes, hipMemcpyDeviceToHost));

  for (std::uint32_t r = 0; r < M; ++r) {
    for (std::uint32_t c = 0; c < N; ++c) {
      std::uint32_t got = hOut[c * M + r];
      std::uint32_t expected = hIn[r * N + c];
      if (got != expected) {
        std::cerr << "[FAIL] SwizzledTransposeRdna3 (" << r << "," << c
                  << ") got=0x" << std::hex << got << " expected=0x"
                  << expected << std::dec << "\n";
        HIP_CHECK(hipModuleUnload(mod));
        HIP_CHECK(hipFree(dIn));
        HIP_CHECK(hipFree(dOut));
        return false;
      }
    }
  }

  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dOut));
  std::cout << "[PASS] SwizzledTransposeRdna3 (" << M << "x" << N
            << ", Wave32, 32x32 XOR swizzle) verified against Lean spec\n";
  return true;
}

bool verifyWmmaGemmRdna3(const std::string& coPath) {
  constexpr std::uint32_t M = 16;
  constexpr std::uint32_t N = 16;
  constexpr std::uint32_t K = 16;
  const std::size_t abBytes = static_cast<std::size_t>(M) * K * sizeof(std::uint16_t);
  const std::size_t dBytes = static_cast<std::size_t>(M) * N * sizeof(float);

  // Exact dyadic BF16 values so partial sums have zero rounding ambiguity in IEEE-754 FP32.
  const float aChoices[] = {0.5f, -0.25f, 1.5f, 0.75f, -1.25f, 2.0f};
  const float bChoices[] = {0.25f, 1.0f, -0.5f, 1.5f, 0.75f};

  std::vector<std::uint16_t> hA(M * K);
  std::vector<std::uint16_t> hBColMajor(N * K);
  std::vector<float> hD(M * N, 0.0f);

  for (std::uint32_t r = 0; r < M; ++r) {
    for (std::uint32_t k = 0; k < K; ++k) {
      float v = aChoices[(r * 5u + k) % 6u];
      hA[r * K + k] = floatToBf16Exact(v);
    }
  }
  // WmmaGemmRdna3 reads B column-major: B_col[c * 16 + k] = B(k, c).
  for (std::uint32_t c = 0; c < N; ++c) {
    for (std::uint32_t k = 0; k < K; ++k) {
      float v = bChoices[(k * 3u + c) % 5u];
      hBColMajor[c * K + k] = floatToBf16Exact(v);
    }
  }

  void* dA = nullptr;
  void* dB = nullptr;
  void* dD = nullptr;
  HIP_CHECK(hipMalloc(&dA, abBytes));
  HIP_CHECK(hipMalloc(&dB, abBytes));
  HIP_CHECK(hipMalloc(&dD, dBytes));

  HIP_CHECK(hipMemcpy(dA, hA.data(), abBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, hBColMajor.data(), abBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dD, 0, dBytes));

  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, "WmmaGemmRdna3", &mod);

  WmmaGemmRdna3Args args{dA, dB, dD};
  std::size_t argSize = sizeof(args);
  void* config[] = {
      HIP_LAUNCH_PARAM_BUFFER_POINTER,
      &args,
      HIP_LAUNCH_PARAM_BUFFER_SIZE,
      &argSize,
      HIP_LAUNCH_PARAM_END,
  };

  HIP_CHECK(hipModuleLaunchKernel(fn, 1u, 1u, 1u, 32u, 1u, 1u,
                                  0u, nullptr, nullptr, config));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(hD.data(), dD, dBytes, hipMemcpyDeviceToHost));

  for (std::uint32_t r = 0; r < M; ++r) {
    for (std::uint32_t c = 0; c < N; ++c) {
      float acc = 0.0f;
      for (std::uint32_t k = 0; k < K; ++k) {
        acc += bf16ToFloat(hA[r * K + k]) * bf16ToFloat(hBColMajor[c * K + k]);
      }
      std::uint32_t gotBits = floatToBits(hD[r * N + c]);
      std::uint32_t expBits = floatToBits(acc);
      if (gotBits != expBits) {
        std::cerr << "[FAIL] WmmaGemmRdna3 (" << r << "," << c
                  << ") got=" << hD[r * N + c] << " (0x" << std::hex << gotBits
                  << ") expected=" << acc << " (0x" << expBits << ")" << std::dec << "\n";
        HIP_CHECK(hipModuleUnload(mod));
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dD));
        return false;
      }
    }
  }

  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dD));
  std::cout << "[PASS] WmmaGemmRdna3 (16x16x16 IEEE-754 BF16->FP32, Wave32)"
               " bit-exact match\n";
  return true;
}

void printUsage(const char* argv0) {
  std::cerr << "Usage:\n"
            << "  " << argv0 << " --all-dir <dir>\n"
            << "  " << argv0
            << " --kernel <all_reduce_rdna3|swizzled_transpose_rdna3|wmma_gemm_rdna3> --co <path>\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string kernelName;
  std::string coPath;
  std::string allDir;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--kernel" && i + 1 < argc) {
      kernelName = argv[++i];
    } else if (arg == "--co" && i + 1 < argc) {
      coPath = argv[++i];
    } else if (arg == "--all-dir" && i + 1 < argc) {
      allDir = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "[run_verified_co] Unknown or incomplete argument: " << arg << "\n";
      printUsage(argv[0]);
      return 2;
    }
  }

  if (allDir.empty() && (kernelName.empty() || coPath.empty())) {
    printUsage(argv[0]);
    return 2;
  }

  int deviceCount = 0;
  HIP_CHECK(hipGetDeviceCount(&deviceCount));
  if (deviceCount <= 0) {
    std::cerr << "[run_verified_co] No HIP GPU device detected.\n";
    return 1;
  }
  HIP_CHECK(hipSetDevice(0));

  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::cout << "[run_verified_co] Device 0: " << prop.name
            << " (gcnArchName=" << prop.gcnArchName
            << ", warpSize=" << prop.warpSize << ")\n";
  if (std::string(prop.gcnArchName).find("gfx1100") == std::string::npos) {
    std::cerr << "[run_verified_co] WARNING: kernels target gfx1100 (RX 7900 XT), "
              << "detected " << prop.gcnArchName << "\n";
  }

  bool ok = true;
  if (!allDir.empty()) {
    const fs::path base(allDir);
    ok &= verifyAllReduceRdna3((base / "all_reduce_rdna3_verified.co").string());
    ok &= verifySwizzledTransposeRdna3((base / "swizzled_transpose_rdna3_verified.co").string());
    ok &= verifyWmmaGemmRdna3((base / "wmma_gemm_rdna3_verified.co").string());
  } else if (kernelName == "all_reduce_rdna3") {
    ok = verifyAllReduceRdna3(coPath);
  } else if (kernelName == "swizzled_transpose_rdna3") {
    ok = verifySwizzledTransposeRdna3(coPath);
  } else if (kernelName == "wmma_gemm_rdna3") {
    ok = verifyWmmaGemmRdna3(coPath);
  } else {
    std::cerr << "[run_verified_co] Unsupported kernel: " << kernelName << "\n";
    printUsage(argv[0]);
    return 2;
  }

  return ok ? 0 : 1;
}
