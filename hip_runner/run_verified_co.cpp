// Copyright (c) 2026 OpLean contributors. All rights reserved.
// Released under Apache 2.0 license.

#ifdef OPLEAN_WIN_DLOPEN_HIP
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <hip/hip_runtime.h>
#endif

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifdef OPLEAN_WIN_DLOPEN_HIP
namespace {

using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
using hipMemcpyKind = int;
constexpr hipMemcpyKind hipMemcpyHostToDevice = 1;
constexpr hipMemcpyKind hipMemcpyDeviceToHost = 2;
using hipModule_t = void*;
using hipFunction_t = void*;
using hipStream_t = void*;
using hipEvent_t = void*;

#define HIP_LAUNCH_PARAM_BUFFER_POINTER (reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x01)))
#define HIP_LAUNCH_PARAM_BUFFER_SIZE (reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x02)))
#define HIP_LAUNCH_PARAM_END (reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x03)))

struct WinHipDispatch {
  HMODULE dll = nullptr;
  const char* (*getErrorString)(hipError_t) = nullptr;
  hipError_t (*getDeviceCount)(int*) = nullptr;
  hipError_t (*setDevice)(int) = nullptr;
  hipError_t (*deviceGetName)(char*, int, int) = nullptr;
  hipError_t (*getDevicePropertiesR0600)(void*, int) = nullptr;
  hipError_t (*runtimeGetVersion)(int*) = nullptr;
  hipError_t (*mallocFn)(void**, std::size_t) = nullptr;
  hipError_t (*freeFn)(void*) = nullptr;
  hipError_t (*memcpyFn)(void*, const void*, std::size_t, hipMemcpyKind) = nullptr;
  hipError_t (*memsetFn)(void*, int, std::size_t) = nullptr;
  hipError_t (*deviceSynchronize)() = nullptr;
  hipError_t (*moduleLoad)(hipModule_t*, const char*) = nullptr;
  hipError_t (*moduleUnload)(hipModule_t) = nullptr;
  hipError_t (*moduleGetFunction)(hipFunction_t*, hipModule_t, const char*) = nullptr;
  hipError_t (*moduleLaunchKernel)(hipFunction_t, unsigned, unsigned, unsigned,
                                   unsigned, unsigned, unsigned, unsigned,
                                   hipStream_t, void**, void**) = nullptr;
  hipError_t (*eventCreate)(hipEvent_t*) = nullptr;
  hipError_t (*eventDestroy)(hipEvent_t) = nullptr;
  hipError_t (*eventRecord)(hipEvent_t, hipStream_t) = nullptr;
  hipError_t (*eventSynchronize)(hipEvent_t) = nullptr;
  hipError_t (*eventElapsedTime)(float*, hipEvent_t, hipEvent_t) = nullptr;
};

template <typename Fn>
Fn loadHipSym(HMODULE dll, const char* name) {
  FARPROC raw = GetProcAddress(dll, name);
  if (!raw) {
    std::cerr << "[run_verified_co] Missing HIP symbol in DLL: " << name << "\n";
    std::exit(1);
  }
  static_assert(sizeof(Fn) == sizeof(raw), "Function pointer size mismatch");
  Fn fn = nullptr;
  std::memcpy(&fn, &raw, sizeof(fn));
  return fn;
}

const WinHipDispatch& winHip() {
  static WinHipDispatch d = []() {
    WinHipDispatch w;
    w.dll = LoadLibraryA("amdhip64_6.dll");
    if (!w.dll) {
      w.dll = LoadLibraryA("amdhip64.dll");
    }
    if (!w.dll) {
      std::cerr << "[run_verified_co] Failed to load amdhip64_6.dll / amdhip64.dll\n";
      std::exit(1);
    }
    w.getErrorString = loadHipSym<decltype(w.getErrorString)>(w.dll, "hipGetErrorString");
    w.getDeviceCount = loadHipSym<decltype(w.getDeviceCount)>(w.dll, "hipGetDeviceCount");
    w.setDevice = loadHipSym<decltype(w.setDevice)>(w.dll, "hipSetDevice");
    w.deviceGetName = loadHipSym<decltype(w.deviceGetName)>(w.dll, "hipDeviceGetName");
    w.getDevicePropertiesR0600 =
        loadHipSym<decltype(w.getDevicePropertiesR0600)>(w.dll, "hipGetDevicePropertiesR0600");
    w.runtimeGetVersion = loadHipSym<decltype(w.runtimeGetVersion)>(w.dll, "hipRuntimeGetVersion");
    w.mallocFn = loadHipSym<decltype(w.mallocFn)>(w.dll, "hipMalloc");
    w.freeFn = loadHipSym<decltype(w.freeFn)>(w.dll, "hipFree");
    w.memcpyFn = loadHipSym<decltype(w.memcpyFn)>(w.dll, "hipMemcpy");
    w.memsetFn = loadHipSym<decltype(w.memsetFn)>(w.dll, "hipMemset");
    w.deviceSynchronize = loadHipSym<decltype(w.deviceSynchronize)>(w.dll, "hipDeviceSynchronize");
    w.moduleLoad = loadHipSym<decltype(w.moduleLoad)>(w.dll, "hipModuleLoad");
    w.moduleUnload = loadHipSym<decltype(w.moduleUnload)>(w.dll, "hipModuleUnload");
    w.moduleGetFunction =
        loadHipSym<decltype(w.moduleGetFunction)>(w.dll, "hipModuleGetFunction");
    w.moduleLaunchKernel =
        loadHipSym<decltype(w.moduleLaunchKernel)>(w.dll, "hipModuleLaunchKernel");
    w.eventCreate = loadHipSym<decltype(w.eventCreate)>(w.dll, "hipEventCreate");
    w.eventDestroy = loadHipSym<decltype(w.eventDestroy)>(w.dll, "hipEventDestroy");
    w.eventRecord = loadHipSym<decltype(w.eventRecord)>(w.dll, "hipEventRecord");
    w.eventSynchronize = loadHipSym<decltype(w.eventSynchronize)>(w.dll, "hipEventSynchronize");
    w.eventElapsedTime = loadHipSym<decltype(w.eventElapsedTime)>(w.dll, "hipEventElapsedTime");
    return w;
  }();
  return d;
}

inline const char* hipGetErrorString(hipError_t e) { return winHip().getErrorString(e); }
inline hipError_t hipGetDeviceCount(int* c) { return winHip().getDeviceCount(c); }
inline hipError_t hipSetDevice(int d) { return winHip().setDevice(d); }
inline hipError_t hipDeviceGetName(char* n, int l, int d) { return winHip().deviceGetName(n, l, d); }
inline hipError_t hipGetDevicePropertiesR0600(void* p, int d) {
  return winHip().getDevicePropertiesR0600(p, d);
}
inline hipError_t hipRuntimeGetVersion(int* v) { return winHip().runtimeGetVersion(v); }
inline hipError_t hipMalloc(void** p, std::size_t s) { return winHip().mallocFn(p, s); }
inline hipError_t hipFree(void* p) { return winHip().freeFn(p); }
inline hipError_t hipMemcpy(void* dst, const void* src, std::size_t s, hipMemcpyKind k) {
  return winHip().memcpyFn(dst, src, s, k);
}
inline hipError_t hipMemset(void* dst, int v, std::size_t s) { return winHip().memsetFn(dst, v, s); }
inline hipError_t hipDeviceSynchronize() { return winHip().deviceSynchronize(); }
inline hipError_t hipModuleLoad(hipModule_t* m, const char* p) { return winHip().moduleLoad(m, p); }
inline hipError_t hipModuleUnload(hipModule_t m) { return winHip().moduleUnload(m); }
inline hipError_t hipModuleGetFunction(hipFunction_t* f, hipModule_t m, const char* s) {
  return winHip().moduleGetFunction(f, m, s);
}
inline hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz,
                                        unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                        hipStream_t st, void** kp, void** extra) {
  return winHip().moduleLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, st, kp, extra);
}
inline hipError_t hipEventCreate(hipEvent_t* ev) { return winHip().eventCreate(ev); }
inline hipError_t hipEventDestroy(hipEvent_t ev) { return winHip().eventDestroy(ev); }
inline hipError_t hipEventRecord(hipEvent_t ev, hipStream_t st) {
  return winHip().eventRecord(ev, st);
}
inline hipError_t hipEventSynchronize(hipEvent_t ev) { return winHip().eventSynchronize(ev); }
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t a, hipEvent_t b) {
  return winHip().eventElapsedTime(ms, a, b);
}

}  // namespace
#endif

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

// Exact AMDHSA 40-byte kernarg ABI verified by FusedFmaReduceRdna3.abi_valid
struct alignas(8) FusedFmaReduceRdna3Args {
  void* a_ptr;
  void* b_ptr;
  void* c_ptr;
  void* out_ptr;
  std::uint32_t mode;
  std::uint32_t n_ctas;
};
static_assert(sizeof(FusedFmaReduceRdna3Args) == 40,
              "FusedFmaReduceRdna3 kernarg ABI must be 40 bytes");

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

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));
  float totalMs = 0.0f;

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

    HIP_CHECK(hipEventRecord(evStart, nullptr));
    HIP_CHECK(hipModuleLaunchKernel(fn, N / 32u, 1u, 1u, 32u, 1u, 1u,
                                    0u, nullptr, nullptr, config));
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, evStart, evStop));
    totalMs += ms;
    HIP_CHECK(hipMemcpy(hOut.data(), dOut, bytes, hipMemcpyDeviceToHost));

    for (std::uint32_t i = 0; i < N; ++i) {
      std::uint32_t expected =
          (mode != 0u) ? ((hX[i] + hY[i]) * hScale[i]) : (hX[i] + hY[i]);
      if (hOut[i] != expected) {
        std::cerr << "[FAIL] AllReduceRdna3 mode=" << mode << " idx=" << i
                  << " got=" << hOut[i] << " expected=" << expected << "\n";
        HIP_CHECK(hipEventDestroy(evStart));
        HIP_CHECK(hipEventDestroy(evStop));
        HIP_CHECK(hipModuleUnload(mod));
        HIP_CHECK(hipFree(dX));
        HIP_CHECK(hipFree(dY));
        HIP_CHECK(hipFree(dScale));
        HIP_CHECK(hipFree(dOut));
        return false;
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dX));
  HIP_CHECK(hipFree(dY));
  HIP_CHECK(hipFree(dScale));
  HIP_CHECK(hipFree(dOut));
  std::cout << "[PASS] AllReduceRdna3 (N=" << N
            << ", Wave32, mode=1 & mode=0, elapsed=" << totalMs
            << " ms) verified against Lean spec\n";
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

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));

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
  HIP_CHECK(hipEventRecord(evStart, nullptr));
  HIP_CHECK(hipModuleLaunchKernel(fn, N / 32u, M / 32u, 1u, 32u, 1u, 1u,
                                  0u, nullptr, nullptr, config));
  HIP_CHECK(hipEventRecord(evStop, nullptr));
  HIP_CHECK(hipEventSynchronize(evStop));
  float ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&ms, evStart, evStop));
  HIP_CHECK(hipMemcpy(hOut.data(), dOut, bytes, hipMemcpyDeviceToHost));

  for (std::uint32_t r = 0; r < M; ++r) {
    for (std::uint32_t c = 0; c < N; ++c) {
      std::uint32_t got = hOut[c * M + r];
      std::uint32_t expected = hIn[r * N + c];
      if (got != expected) {
        std::cerr << "[FAIL] SwizzledTransposeRdna3 (" << r << "," << c
                  << ") got=0x" << std::hex << got << " expected=0x"
                  << expected << std::dec << "\n";
        HIP_CHECK(hipEventDestroy(evStart));
        HIP_CHECK(hipEventDestroy(evStop));
        HIP_CHECK(hipModuleUnload(mod));
        HIP_CHECK(hipFree(dIn));
        HIP_CHECK(hipFree(dOut));
        return false;
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dOut));
  std::cout << "[PASS] SwizzledTransposeRdna3 (" << M << "x" << N
            << ", Wave32, 32x32 XOR swizzle, elapsed=" << ms
            << " ms) verified against Lean spec\n";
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

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));

  WmmaGemmRdna3Args args{dA, dB, dD};
  std::size_t argSize = sizeof(args);
  void* config[] = {
      HIP_LAUNCH_PARAM_BUFFER_POINTER,
      &args,
      HIP_LAUNCH_PARAM_BUFFER_SIZE,
      &argSize,
      HIP_LAUNCH_PARAM_END,
  };

  HIP_CHECK(hipEventRecord(evStart, nullptr));
  HIP_CHECK(hipModuleLaunchKernel(fn, 1u, 1u, 1u, 32u, 1u, 1u,
                                  0u, nullptr, nullptr, config));
  HIP_CHECK(hipEventRecord(evStop, nullptr));
  HIP_CHECK(hipEventSynchronize(evStop));
  float ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&ms, evStart, evStop));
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
        HIP_CHECK(hipEventDestroy(evStart));
        HIP_CHECK(hipEventDestroy(evStop));
        HIP_CHECK(hipModuleUnload(mod));
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dD));
        return false;
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dD));
  std::cout << "[PASS] WmmaGemmRdna3 (16x16x16 IEEE-754 BF16->FP32, Wave32, elapsed="
            << ms << " ms) bit-exact match\n";
  return true;
}

struct TiledWmmaGemmRdna3Args {
  void* a;
  void* b;
  void* c;
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t kLoop;
};

static_assert(sizeof(TiledWmmaGemmRdna3Args) == 40,
              "TiledWmmaGemmRdna3Args must match 40-byte AMDHSA ABI");

bool verifyTiledWmmaGemmRdna3Case(hipFunction_t fn,
                                 std::uint32_t m,
                                 std::uint32_t n,
                                 std::uint32_t k,
                                 bool runBench) {
  if (m == 0 || n == 0 || m % 16 != 0 || n % 16 != 0 || k < 32 || k % 32 != 0) {
    std::cerr << "[FAIL] TiledWmmaGemmRdna3 invalid dimensions M=" << m
              << " N=" << n << " K=" << k << "\n";
    return false;
  }
  const std::uint32_t kLoop = k / 32u - 1u;
  const std::size_t aElems = static_cast<std::size_t>(m) * k;
  const std::size_t bElems = static_cast<std::size_t>(n) * k;
  const std::size_t cElems = static_cast<std::size_t>(m) * n;
  const std::size_t aBytes = aElems * sizeof(std::uint16_t);
  const std::size_t bBytes = bElems * sizeof(std::uint16_t);
  const std::size_t cBytes = cElems * sizeof(float);

  std::vector<std::uint16_t> hA(aElems);
  std::vector<std::uint16_t> hBColMajor(bElems);
  std::vector<float> hC(cElems, 0.0f);

  const std::uint32_t valMod = runBench ? 3u : 7u;
  for (std::uint32_t r = 0; r < m; ++r) {
    for (std::uint32_t kk = 0; kk < k; ++kk) {
      float va = static_cast<float>(((r * 5u + kk * 3u) % valMod) + 1u);
      hA[static_cast<std::size_t>(r) * k + kk] = floatToBf16Exact(va);
    }
  }
  for (std::uint32_t c = 0; c < n; ++c) {
    for (std::uint32_t kk = 0; kk < k; ++kk) {
      float vb = static_cast<float>(((kk * 2u + c * 7u) % valMod) + 1u);
      hBColMajor[static_cast<std::size_t>(c) * k + kk] = floatToBf16Exact(vb);
    }
  }

  void* dA = nullptr;
  void* dB = nullptr;
  void* dC = nullptr;
  HIP_CHECK(hipMalloc(&dA, aBytes));
  HIP_CHECK(hipMalloc(&dB, bBytes));
  HIP_CHECK(hipMalloc(&dC, cBytes));
  HIP_CHECK(hipMemcpy(dA, hA.data(), aBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, hBColMajor.data(), bBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dC, 0, cBytes));

  TiledWmmaGemmRdna3Args args{dA, dB, dC, m, n, k, kLoop};
  std::size_t argSize = sizeof(args);
  void* config[] = {
      HIP_LAUNCH_PARAM_BUFFER_POINTER,
      &args,
      HIP_LAUNCH_PARAM_BUFFER_SIZE,
      &argSize,
      HIP_LAUNCH_PARAM_END,
  };

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));

  const unsigned int gridX = n / 16u;
  const unsigned int gridY = m / 16u;

  float avgMs = 0.0f;
  if (runBench) {
    const int warmupIters = 3;
    const int benchIters = 10;
    for (int it = 0; it < warmupIters; ++it) {
      HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, 32u, 1u, 1u,
                                      0u, nullptr, nullptr, config));
    }
    HIP_CHECK(hipEventRecord(evStart, nullptr));
    for (int it = 0; it < benchIters; ++it) {
      HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, 32u, 1u, 1u,
                                      0u, nullptr, nullptr, config));
    }
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    float totalMs = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&totalMs, evStart, evStop));
    avgMs = totalMs / static_cast<float>(benchIters);
  } else {
    HIP_CHECK(hipEventRecord(evStart, nullptr));
    HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, 32u, 1u, 1u,
                                    0u, nullptr, nullptr, config));
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    HIP_CHECK(hipEventElapsedTime(&avgMs, evStart, evStop));
  }

  HIP_CHECK(hipMemcpy(hC.data(), dC, cBytes, hipMemcpyDeviceToHost));

  bool match = true;
  if (runBench) {
    for (std::uint32_t i = 0; i < 8u && match; ++i) {
      for (std::uint32_t j = 0; j < 8u; ++j) {
        const std::uint32_t r = (i * 257u + j * 13u) % m;
        const std::uint32_t c = (j * 263u + i * 17u) % n;
        float acc = 0.0f;
        for (std::uint32_t kk = 0; kk < k; ++kk) {
          acc += bf16ToFloat(hA[static_cast<std::size_t>(r) * k + kk]) *
                 bf16ToFloat(hBColMajor[static_cast<std::size_t>(c) * k + kk]);
        }
        const std::uint32_t gotBits = floatToBits(hC[static_cast<std::size_t>(r) * n + c]);
        const std::uint32_t expBits = floatToBits(acc);
        if (gotBits != expBits) {
          std::cerr << "[FAIL] TiledWmmaGemmRdna3 bench spot (" << r << "," << c
                    << ") got=" << hC[static_cast<std::size_t>(r) * n + c]
                    << " expected=" << acc << "\n";
          match = false;
          break;
        }
      }
    }
  } else {
    for (std::uint32_t r = 0; r < m && match; ++r) {
      for (std::uint32_t c = 0; c < n; ++c) {
        float acc = 0.0f;
        for (std::uint32_t kk = 0; kk < k; ++kk) {
          acc += bf16ToFloat(hA[static_cast<std::size_t>(r) * k + kk]) *
                 bf16ToFloat(hBColMajor[static_cast<std::size_t>(c) * k + kk]);
        }
        const std::uint32_t gotBits = floatToBits(hC[static_cast<std::size_t>(r) * n + c]);
        const std::uint32_t expBits = floatToBits(acc);
        if (gotBits != expBits) {
          std::cerr << "[FAIL] TiledWmmaGemmRdna3 (" << r << "," << c
                    << ") got=" << hC[static_cast<std::size_t>(r) * n + c]
                    << " (0x" << std::hex << gotBits
                    << ") expected=" << acc << " (0x" << expBits << ")" << std::dec << "\n";
          match = false;
          break;
        }
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dC));

  if (!match) {
    return false;
  }

  if (runBench) {
    const double flops = 2.0 * static_cast<double>(m) * n * k;
    const double tflops = flops / (static_cast<double>(avgMs) * 1e9);
    const double bytesMoved = static_cast<double>(aBytes + bBytes + cBytes);
    const double gbps = bytesMoved / (static_cast<double>(avgMs) * 1e6);
    std::cout << "[BENCH] TiledWmmaGemmRdna3 (" << m << "x" << n << "x" << k
              << ", k_loop=" << kLoop << ", grid=(" << gridX << "," << gridY << ",1)"
              << ", avg=" << avgMs << " ms, " << tflops << " TFLOPS, " << gbps
              << " GB/s, 64-pt bit-exact check OK)\n";
  } else {
    std::cout << "[PASS] TiledWmmaGemmRdna3 (" << m << "x" << n << "x" << k
              << ", k_loop=" << kLoop << ", grid=(" << gridX << "," << gridY << ",1)"
              << ", elapsed=" << avgMs << " ms) bit-exact match (" << cElems << " elems)\n";
  }
  return true;
}

bool verifyTiledWmmaGemmRdna3(const std::string& coPath) {
  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, "TiledWmmaGemmRdna3", &mod);
  bool ok = true;
  ok &= verifyTiledWmmaGemmRdna3Case(fn, 64u, 64u, 32u, false);
  ok &= verifyTiledWmmaGemmRdna3Case(fn, 128u, 128u, 64u, false);
  ok &= verifyTiledWmmaGemmRdna3Case(fn, 2048u, 2048u, 1024u, true);
  HIP_CHECK(hipModuleUnload(mod));
  return ok;
}

bool verifyIndustrialWmmaGemmRdna3Case(hipFunction_t fn,
                                       std::uint32_t m,
                                       std::uint32_t n,
                                       std::uint32_t k,
                                       bool runBench) {
  if (m == 0 || n == 0 || m % 128 != 0 || n % 128 != 0 || k < 32 || k % 32 != 0) {
    std::cerr << "[FAIL] IndustrialWmmaGemmRdna3 invalid dimensions M=" << m
              << " N=" << n << " K=" << k << "\n";
    return false;
  }
  const std::uint32_t kLoop = k / 32u - 1u;
  const std::size_t aElems = static_cast<std::size_t>(m) * k;
  const std::size_t bElems = static_cast<std::size_t>(n) * k;
  const std::size_t cElems = static_cast<std::size_t>(m) * n;
  const std::size_t aBytes = aElems * sizeof(std::uint16_t);
  const std::size_t bBytes = bElems * sizeof(std::uint16_t);
  const std::size_t cBytes = cElems * sizeof(float);

  std::vector<std::uint16_t> hA(aElems);
  std::vector<std::uint16_t> hBColMajor(bElems);
  std::vector<float> hC(cElems, 0.0f);

  const std::uint32_t valMod = runBench ? 3u : 7u;
  for (std::uint32_t r = 0; r < m; ++r) {
    for (std::uint32_t kk = 0; kk < k; ++kk) {
      float va = static_cast<float>(((r * 5u + kk * 3u) % valMod) + 1u);
      hA[static_cast<std::size_t>(r) * k + kk] = floatToBf16Exact(va);
    }
  }
  for (std::uint32_t c = 0; c < n; ++c) {
    for (std::uint32_t kk = 0; kk < k; ++kk) {
      float vb = static_cast<float>(((kk * 2u + c * 7u) % valMod) + 1u);
      hBColMajor[static_cast<std::size_t>(c) * k + kk] = floatToBf16Exact(vb);
    }
  }

  void* dA = nullptr;
  void* dB = nullptr;
  void* dC = nullptr;
  HIP_CHECK(hipMalloc(&dA, aBytes));
  HIP_CHECK(hipMalloc(&dB, bBytes));
  HIP_CHECK(hipMalloc(&dC, cBytes));
  HIP_CHECK(hipMemcpy(dA, hA.data(), aBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, hBColMajor.data(), bBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dC, 0, cBytes));

  TiledWmmaGemmRdna3Args args{dA, dB, dC, m, n, k, kLoop};
  std::size_t argSize = sizeof(args);
  void* config[] = {
      HIP_LAUNCH_PARAM_BUFFER_POINTER,
      &args,
      HIP_LAUNCH_PARAM_BUFFER_SIZE,
      &argSize,
      HIP_LAUNCH_PARAM_END,
  };

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));

  const unsigned int gridX = n / 128u;
  const unsigned int gridY = m / 128u;

  float avgMs = 0.0f;
  if (runBench) {
    const int warmupIters = 3;
    const int benchIters = 10;
    for (int it = 0; it < warmupIters; ++it) {
      HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, 256u, 1u, 1u,
                                      0u, nullptr, nullptr, config));
    }
    HIP_CHECK(hipEventRecord(evStart, nullptr));
    for (int it = 0; it < benchIters; ++it) {
      HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, 256u, 1u, 1u,
                                      0u, nullptr, nullptr, config));
    }
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    float totalMs = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&totalMs, evStart, evStop));
    avgMs = totalMs / static_cast<float>(benchIters);
  } else {
    HIP_CHECK(hipEventRecord(evStart, nullptr));
    HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, 256u, 1u, 1u,
                                    0u, nullptr, nullptr, config));
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    HIP_CHECK(hipEventElapsedTime(&avgMs, evStart, evStop));
  }

  HIP_CHECK(hipMemcpy(hC.data(), dC, cBytes, hipMemcpyDeviceToHost));

  bool match = true;
  if (runBench) {
    for (std::uint32_t i = 0; i < 8u && match; ++i) {
      for (std::uint32_t j = 0; j < 8u; ++j) {
        const std::uint32_t r = (i * 257u + j * 13u) % m;
        const std::uint32_t c = (j * 263u + i * 17u) % n;
        float acc = 0.0f;
        for (std::uint32_t kk = 0; kk < k; ++kk) {
          acc += bf16ToFloat(hA[static_cast<std::size_t>(r) * k + kk]) *
                 bf16ToFloat(hBColMajor[static_cast<std::size_t>(c) * k + kk]);
        }
        const std::uint32_t gotBits = floatToBits(hC[static_cast<std::size_t>(r) * n + c]);
        const std::uint32_t expBits = floatToBits(acc);
        if (gotBits != expBits) {
          std::cerr << "[FAIL] IndustrialWmmaGemmRdna3 bench spot (" << r << "," << c
                    << ") got=" << hC[static_cast<std::size_t>(r) * n + c]
                    << " expected=" << acc << "\n";
          match = false;
          break;
        }
      }
    }
  } else {
    for (std::uint32_t r = 0; r < m && match; ++r) {
      for (std::uint32_t c = 0; c < n; ++c) {
        float acc = 0.0f;
        for (std::uint32_t kk = 0; kk < k; ++kk) {
          acc += bf16ToFloat(hA[static_cast<std::size_t>(r) * k + kk]) *
                 bf16ToFloat(hBColMajor[static_cast<std::size_t>(c) * k + kk]);
        }
        const std::uint32_t gotBits = floatToBits(hC[static_cast<std::size_t>(r) * n + c]);
        const std::uint32_t expBits = floatToBits(acc);
        if (gotBits != expBits) {
          std::cerr << "[FAIL] IndustrialWmmaGemmRdna3 (" << r << "," << c
                    << ") got=" << hC[static_cast<std::size_t>(r) * n + c]
                    << " (0x" << std::hex << gotBits
                    << ") expected=" << acc << " (0x" << expBits << ")" << std::dec << "\n";
          match = false;
          break;
        }
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dC));

  if (!match) {
    return false;
  }

  if (runBench) {
    const double flops = 2.0 * static_cast<double>(m) * n * k;
    const double tflops = flops / (static_cast<double>(avgMs) * 1e9);
    const double bytesMoved = static_cast<double>(aBytes + bBytes + cBytes);
    const double gbps = bytesMoved / (static_cast<double>(avgMs) * 1e6);
    std::cout << "[BENCH] IndustrialWmmaGemmRdna3 (" << m << "x" << n << "x" << k
              << ", k_loop=" << kLoop << ", grid=(" << gridX << "," << gridY
              << ",1), block=(256,1,1), avg=" << avgMs << " ms, " << tflops
              << " TFLOPS, " << gbps << " GB/s, 64-pt bit-exact check OK)\n";
  } else {
    std::cout << "[PASS] IndustrialWmmaGemmRdna3 (" << m << "x" << n << "x" << k
              << ", k_loop=" << kLoop << ", grid=(" << gridX << "," << gridY
              << ",1), block=(256,1,1), elapsed=" << avgMs << " ms) bit-exact match ("
              << cElems << " elems)\n";
  }
  return true;
}

bool verifyIndustrialWmmaGemmRdna3(const std::string& coPath) {
  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, "IndustrialWmmaGemmRdna3", &mod);
  bool ok = true;
  ok &= verifyIndustrialWmmaGemmRdna3Case(fn, 128u, 128u, 32u, false);
  ok &= verifyIndustrialWmmaGemmRdna3Case(fn, 256u, 256u, 64u, false);
  ok &= verifyIndustrialWmmaGemmRdna3Case(fn, 2048u, 2048u, 1024u, true);
  ok &= verifyIndustrialWmmaGemmRdna3Case(fn, 4096u, 4096u, 2048u, true);
  HIP_CHECK(hipModuleUnload(mod));
  return ok;
}

struct alignas(8) StrongIrWmmaGemmRdna3Args {
  void* a;
  void* b;
  void* c;
  std::uint32_t k;
  std::uint32_t n;
  std::uint32_t kh;
  std::uint32_t pad;
};

static_assert(sizeof(StrongIrWmmaGemmRdna3Args) == 40,
              "StrongIR WMMA GEMM ABI must be 40 bytes");

bool verifyStrongIrWmmaGemmRdna3Case(hipFunction_t fn,
                                     const char* label,
                                     std::uint32_t tile,
                                     std::uint32_t threadsPerWg,
                                     std::uint32_t m,
                                     std::uint32_t n,
                                     std::uint32_t k,
                                     bool runBench,
                                     bool fastMode = false) {
  const bool invalidK = fastMode
      ? (k < 32u || (k % 32u) != 0u)
      : (k < 16u || (k % 16u) != 0u || ((k / 16u) % 2u) != 1u);
  if (m == 0 || n == 0 || m % tile != 0 || n % tile != 0 || invalidK) {
    std::cerr << "[FAIL] " << label << " invalid dimensions M=" << m
              << " N=" << n << " K=" << k << " tile=" << tile << "\n";
    return false;
  }
  const std::uint32_t kh = fastMode ? (k / 32u - 1u) : ((k / 16u - 1u) / 2u);
  const std::size_t aElems = static_cast<std::size_t>(m) * k;
  const std::size_t bElems = static_cast<std::size_t>(n) * k;
  const std::size_t cElems = static_cast<std::size_t>(m) * n;
  const std::size_t aBytes = aElems * sizeof(std::uint16_t);
  const std::size_t bBytes = bElems * sizeof(std::uint16_t);
  const std::size_t cBytes = cElems * sizeof(float);

  std::vector<std::uint16_t> hA(aElems);
  std::vector<std::uint16_t> hBColMajor(bElems);
  std::vector<float> hC(cElems, 0.0f);

  const std::uint32_t valMod = runBench ? 3u : 7u;
  for (std::uint32_t r = 0; r < m; ++r) {
    for (std::uint32_t kk = 0; kk < k; ++kk) {
      float va = static_cast<float>(((r * 5u + kk * 3u) % valMod) + 1u);
      hA[static_cast<std::size_t>(r) * k + kk] = floatToBf16Exact(va);
    }
  }
  for (std::uint32_t c = 0; c < n; ++c) {
    for (std::uint32_t kk = 0; kk < k; ++kk) {
      float vb = static_cast<float>(((kk * 2u + c * 7u) % valMod) + 1u);
      hBColMajor[static_cast<std::size_t>(c) * k + kk] = floatToBf16Exact(vb);
    }
  }

  void* dA = nullptr;
  void* dB = nullptr;
  void* dC = nullptr;
  HIP_CHECK(hipMalloc(&dA, aBytes));
  HIP_CHECK(hipMalloc(&dB, bBytes));
  HIP_CHECK(hipMalloc(&dC, cBytes));
  HIP_CHECK(hipMemcpy(dA, hA.data(), aBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, hBColMajor.data(), bBytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dC, 0, cBytes));

  StrongIrWmmaGemmRdna3Args args{dA, dB, dC, k, n, kh, 0u};
  std::size_t argSize = sizeof(args);
  void* config[] = {
      HIP_LAUNCH_PARAM_BUFFER_POINTER,
      &args,
      HIP_LAUNCH_PARAM_BUFFER_SIZE,
      &argSize,
      HIP_LAUNCH_PARAM_END,
  };

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));

  const unsigned int gridX = n / tile;
  const unsigned int gridY = m / tile;

  float avgMs = 0.0f;
  if (runBench) {
    const int warmupIters = 3;
    const int benchIters = 10;
    for (int it = 0; it < warmupIters; ++it) {
      HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, threadsPerWg, 1u, 1u,
                                      0u, nullptr, nullptr, config));
    }
    HIP_CHECK(hipEventRecord(evStart, nullptr));
    for (int it = 0; it < benchIters; ++it) {
      HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, threadsPerWg, 1u, 1u,
                                      0u, nullptr, nullptr, config));
    }
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    float totalMs = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&totalMs, evStart, evStop));
    avgMs = totalMs / static_cast<float>(benchIters);
  } else {
    HIP_CHECK(hipEventRecord(evStart, nullptr));
    HIP_CHECK(hipModuleLaunchKernel(fn, gridX, gridY, 1u, threadsPerWg, 1u, 1u,
                                    0u, nullptr, nullptr, config));
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    HIP_CHECK(hipEventElapsedTime(&avgMs, evStart, evStop));
  }

  HIP_CHECK(hipMemcpy(hC.data(), dC, cBytes, hipMemcpyDeviceToHost));

  bool match = true;
  if (runBench) {
    for (std::uint32_t i = 0; i < 8u && match; ++i) {
      for (std::uint32_t j = 0; j < 8u; ++j) {
        const std::uint32_t r = (i * 257u + j * 13u) % m;
        const std::uint32_t c = (j * 263u + i * 17u) % n;
        float acc = 0.0f;
        for (std::uint32_t kk = 0; kk < k; ++kk) {
          acc += bf16ToFloat(hA[static_cast<std::size_t>(r) * k + kk]) *
                 bf16ToFloat(hBColMajor[static_cast<std::size_t>(c) * k + kk]);
        }
        const std::uint32_t gotBits = floatToBits(hC[static_cast<std::size_t>(r) * n + c]);
        const std::uint32_t expBits = floatToBits(acc);
        if (gotBits != expBits) {
          std::cerr << "[FAIL] " << label << " bench spot (" << r << "," << c
                    << ") got=" << hC[static_cast<std::size_t>(r) * n + c]
                    << " expected=" << acc << "\n";
          match = false;
          break;
        }
      }
    }
  } else {
    for (std::uint32_t r = 0; r < m && match; ++r) {
      for (std::uint32_t c = 0; c < n; ++c) {
        float acc = 0.0f;
        for (std::uint32_t kk = 0; kk < k; ++kk) {
          acc += bf16ToFloat(hA[static_cast<std::size_t>(r) * k + kk]) *
                 bf16ToFloat(hBColMajor[static_cast<std::size_t>(c) * k + kk]);
        }
        const std::uint32_t gotBits = floatToBits(hC[static_cast<std::size_t>(r) * n + c]);
        const std::uint32_t expBits = floatToBits(acc);
        if (gotBits != expBits) {
          std::cerr << "[FAIL] " << label << " (" << r << "," << c
                    << ") got=" << hC[static_cast<std::size_t>(r) * n + c]
                    << " (0x" << std::hex << gotBits
                    << ") expected=" << acc << " (0x" << expBits << ")" << std::dec << "\n";
          match = false;
          break;
        }
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dC));

  if (!match) {
    return false;
  }

  if (runBench) {
    const double flops = 2.0 * static_cast<double>(m) * n * k;
    const double tflops = flops / (static_cast<double>(avgMs) * 1e9);
    const double bytesMoved = static_cast<double>(aBytes + bBytes + cBytes);
    const double gbps = bytesMoved / (static_cast<double>(avgMs) * 1e6);
    std::cout << "[BENCH] " << label << " (" << m << "x" << n << "x" << k
              << ", kh=" << kh << ", grid=(" << gridX << "," << gridY
              << ",1), block=(" << threadsPerWg << ",1,1), avg=" << avgMs << " ms, "
              << tflops << " TFLOPS, " << gbps << " GB/s, 64-pt bit-exact check OK)\n";
  } else {
    std::cout << "[PASS] " << label << " (" << m << "x" << n << "x" << k
              << ", kh=" << kh << ", grid=(" << gridX << "," << gridY
              << ",1), block=(" << threadsPerWg << ",1,1), elapsed=" << avgMs
              << " ms) bit-exact match (" << cElems << " elems)\n";
  }
  return true;
}

bool verifyStrongIrWmmaGemmRdna3(const std::string& coPath,
                                 const char* symName,
                                 std::uint32_t tile,
                                 std::uint32_t threadsPerWg,
                                 bool fastMode = false) {
  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, symName, &mod);
  bool ok = true;
  if (fastMode) {
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 128u, 128u, 32u, false, true);
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 256u, 256u, 64u, false, true);
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 2048u, 2048u, 1024u, true, true);
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 4096u, 4096u, 2048u, true, true);
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 4096u, 4096u, 4096u, true, true);
  } else {
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 128u, 128u, 48u, false, false);
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 256u, 256u, 80u, false, false);
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 2048u, 2048u, 1040u, true, false);
    ok &= verifyStrongIrWmmaGemmRdna3Case(fn, symName, tile, threadsPerWg, 4096u, 4096u, 2064u, true, false);
  }
  HIP_CHECK(hipModuleUnload(mod));
  return ok;
}

bool verifySwizzledTranspose64Rdna3(const std::string& coPath) {
  constexpr std::uint32_t M = 256u;
  constexpr std::uint32_t N = 256u;
  const std::size_t elems = static_cast<std::size_t>(M) * N;
  const std::size_t bytes = elems * sizeof(std::uint32_t);
  std::vector<std::uint32_t> hIn(elems);
  std::vector<std::uint32_t> hOut(elems, 0u);
  for (std::size_t i = 0; i < elems; ++i) {
    hIn[i] = static_cast<std::uint32_t>(i * 2654435761u) ^ 0xA5A55A5Au;
  }

  void* dIn = nullptr;
  void* dOut = nullptr;
  HIP_CHECK(hipMalloc(&dIn, bytes));
  HIP_CHECK(hipMalloc(&dOut, bytes));
  HIP_CHECK(hipMemcpy(dIn, hIn.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dOut, 0, bytes));

  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, "SwizzledTransposeMultiWaveRdna3", &mod);

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));

  SwizzledTransposeRdna3Args args{dIn, dOut, M, N};
  std::size_t argSize = sizeof(args);
  void* config[] = {
      HIP_LAUNCH_PARAM_BUFFER_POINTER,
      &args,
      HIP_LAUNCH_PARAM_BUFFER_SIZE,
      &argSize,
      HIP_LAUNCH_PARAM_END,
  };

  HIP_CHECK(hipEventRecord(evStart, nullptr));
  HIP_CHECK(hipModuleLaunchKernel(fn, N / 64u, M / 64u, 1u, 128u, 1u, 1u,
                                  0u, nullptr, nullptr, config));
  HIP_CHECK(hipEventRecord(evStop, nullptr));
  HIP_CHECK(hipEventSynchronize(evStop));
  float ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&ms, evStart, evStop));
  HIP_CHECK(hipMemcpy(hOut.data(), dOut, bytes, hipMemcpyDeviceToHost));

  for (std::uint32_t r = 0; r < M; ++r) {
    for (std::uint32_t c = 0; c < N; ++c) {
      std::uint32_t got = hOut[static_cast<std::size_t>(c) * M + r];
      std::uint32_t expected = hIn[static_cast<std::size_t>(r) * N + c];
      if (got != expected) {
        std::cerr << "[FAIL] SwizzledTransposeMultiWaveRdna3 (" << r << "," << c
                  << ") got=0x" << std::hex << got << " expected=0x"
                  << expected << std::dec << "\n";
        HIP_CHECK(hipEventDestroy(evStart));
        HIP_CHECK(hipEventDestroy(evStop));
        HIP_CHECK(hipModuleUnload(mod));
        HIP_CHECK(hipFree(dIn));
        HIP_CHECK(hipFree(dOut));
        return false;
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dOut));
  std::cout << "[PASS] SwizzledTransposeMultiWaveRdna3 (" << M << "x" << N
            << ", 4-wave 128T, 64x64 XOR swizzle, elapsed=" << ms
            << " ms) verified against Lean spec\n";
  return true;
}

bool verifyFusedFmaReduceRdna3(const std::string& coPath) {
  constexpr std::uint32_t G = 8u;
  constexpr std::uint32_t ctaThreads = 128u;
  constexpr std::uint32_t N = G * ctaThreads;
  const std::size_t bytes = static_cast<std::size_t>(N) * sizeof(float);

  std::vector<float> hA(N), hB(N), hC(N), hOut(N, 0.0f);
  for (std::uint32_t i = 0; i < N; ++i) {
    hA[i] = static_cast<float>((i % 5u) + 1u);
    hB[i] = static_cast<float>(((i * 3u) % 4u) + 1u);
    hC[i] = static_cast<float>(((i * 5u) % 5u) + 1u);
  }

  void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
  HIP_CHECK(hipMalloc(&dA, bytes));
  HIP_CHECK(hipMalloc(&dB, bytes));
  HIP_CHECK(hipMalloc(&dC, bytes));
  HIP_CHECK(hipMalloc(&dOut, bytes));
  HIP_CHECK(hipMemcpy(dA, hA.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, hB.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dC, hC.data(), bytes, hipMemcpyHostToDevice));

  hipModule_t mod = nullptr;
  hipFunction_t fn = loadKernelFunction(coPath, "FusedFmaReduceRdna3", &mod);

  hipEvent_t evStart = nullptr, evStop = nullptr;
  HIP_CHECK(hipEventCreate(&evStart));
  HIP_CHECK(hipEventCreate(&evStop));

  float msMode1 = 0.0f;
  float msMode0 = 0.0f;
  bool ok = true;

  for (std::uint32_t mode : {1u, 0u}) {
    HIP_CHECK(hipMemset(dOut, 0, bytes));
    FusedFmaReduceRdna3Args args{dA, dB, dC, dOut, mode, G};
    std::size_t argSize = sizeof(args);
    void* config[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER,
        &args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,
        &argSize,
        HIP_LAUNCH_PARAM_END,
    };

    HIP_CHECK(hipEventRecord(evStart, nullptr));
    HIP_CHECK(hipModuleLaunchKernel(fn, G, 1u, 1u, ctaThreads, 1u, 1u,
                                    0u, nullptr, nullptr, config));
    HIP_CHECK(hipEventRecord(evStop, nullptr));
    HIP_CHECK(hipEventSynchronize(evStop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, evStart, evStop));
    if (mode == 1u) {
      msMode1 = ms;
    } else {
      msMode0 = ms;
    }
    HIP_CHECK(hipMemcpy(hOut.data(), dOut, bytes, hipMemcpyDeviceToHost));

    for (std::uint32_t wg = 0; wg < G && ok; ++wg) {
      float ctaSum = 0.0f;
      for (std::uint32_t t = 0; t < ctaThreads; ++t) {
        std::size_t idx = static_cast<std::size_t>(wg) * ctaThreads + t;
        ctaSum += hA[idx] * hB[idx] + hC[idx];
      }
      for (std::uint32_t t = 0; t < ctaThreads; ++t) {
        std::size_t idx = static_cast<std::size_t>(wg) * ctaThreads + t;
        float expected = (mode != 0u) ? ctaSum : (hA[idx] * hB[idx] + hC[idx]);
        std::uint32_t gotBits = floatToBits(hOut[idx]);
        std::uint32_t expBits = floatToBits(expected);
        if (gotBits != expBits) {
          std::cerr << "[FAIL] FusedFmaReduceRdna3 (mode=" << mode << ", idx=" << idx
                    << ") got=" << hOut[idx] << " (0x" << std::hex << gotBits
                    << ") expected=" << expected << " (0x" << expBits << std::dec << ")\n";
          ok = false;
          break;
        }
      }
    }
  }

  HIP_CHECK(hipEventDestroy(evStart));
  HIP_CHECK(hipEventDestroy(evStop));
  HIP_CHECK(hipModuleUnload(mod));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dC));
  HIP_CHECK(hipFree(dOut));
  if (ok) {
    std::cout << "[PASS] FusedFmaReduceRdna3 (G=" << G << ", N=" << N
              << ", 4-wave 128T, mode=1 butterfly=" << msMode1
              << " ms, mode=0 elemwise=" << msMode0 << " ms) bit-exact match\n";
  }
  return ok;
}

bool detectDeviceInfo(int dev, std::string& outName, std::string& outArch) {
  outName.clear();
  outArch.clear();
#ifdef OPLEAN_WIN_DLOPEN_HIP
  char nameBuf[256] = {};
  if (hipDeviceGetName(nameBuf, static_cast<int>(sizeof(nameBuf)), dev) != hipSuccess) {
    return false;
  }
  outName = nameBuf;
  std::vector<char> raw(4096, '\0');
  if (hipGetDevicePropertiesR0600(raw.data(), dev) != hipSuccess) {
    return false;
  }
  for (std::size_t i = 0; i + 4 < raw.size(); ++i) {
    if (raw[i] == 'g' && raw[i + 1] == 'f' && raw[i + 2] == 'x' &&
        std::isdigit(static_cast<unsigned char>(raw[i + 3]))) {
      std::size_t j = i;
      while (j < raw.size() && raw[j] != '\0') {
        ++j;
      }
      outArch.assign(raw.data() + i, j - i);
      break;
    }
  }
  return true;
#else
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
    return false;
  }
  outName = prop.name;
  outArch = prop.gcnArchName;
  return true;
#endif
}

void printUsage(const char* argv0) {
  std::cerr << "Usage:\n"
            << "  " << argv0 << " [--device <id>] --all-dir <dir>\n"
            << "  " << argv0
            << " [--device <id>] --kernel <all_reduce_rdna3|swizzled_transpose_rdna3|wmma_gemm_rdna3|tiled_wmma_gemm_rdna3|industrial_wmma_gemm_rdna3|swizzled_transpose_64_rdna3|fused_fma_reduce_rdna3|double_buf_wmma_gemm_rdna3|multi_wave_wmma_gemm64_rdna3|multi_wave_wmma_gemm128_rdna3|multi_wave_wmma_gemm128_fast_rdna3> --co <path>\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string kernelName;
  std::string coPath;
  std::string allDir;
  int requestedDevice = -1;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--kernel" && i + 1 < argc) {
      kernelName = argv[++i];
    } else if (arg == "--co" && i + 1 < argc) {
      coPath = argv[++i];
    } else if (arg == "--all-dir" && i + 1 < argc) {
      allDir = argv[++i];
    } else if (arg == "--device" && i + 1 < argc) {
      requestedDevice = std::atoi(argv[++i]);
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

  int runtimeVer = 0;
  if (hipRuntimeGetVersion(&runtimeVer) == hipSuccess) {
    std::cout << "[run_verified_co] HIP runtime version: " << runtimeVer << "\n";
  }

  int chosenDev = requestedDevice;
  std::string chosenName, chosenArch;
  for (int d = 0; d < deviceCount; ++d) {
    std::string name, arch;
    if (detectDeviceInfo(d, name, arch)) {
      std::cout << "[run_verified_co] Detected device " << d << ": " << name
                << " (gcnArchName=" << (arch.empty() ? "unknown" : arch) << ")\n";
      if (requestedDevice < 0 && chosenDev < 0 &&
          (arch.find("gfx1100") != std::string::npos ||
           name.find("7900") != std::string::npos)) {
        chosenDev = d;
        chosenName = name;
        chosenArch = arch;
      }
      if (d == chosenDev) {
        chosenName = name;
        chosenArch = arch;
      }
    }
  }
  if (chosenDev < 0) {
    chosenDev = 0;
    detectDeviceInfo(0, chosenName, chosenArch);
  }
  if (chosenDev >= deviceCount) {
    std::cerr << "[run_verified_co] Invalid --device " << chosenDev
              << " (deviceCount=" << deviceCount << ")\n";
    return 2;
  }

  HIP_CHECK(hipSetDevice(chosenDev));
  std::cout << "[run_verified_co] Selected device " << chosenDev << ": " << chosenName
            << " (gcnArchName=" << (chosenArch.empty() ? "unknown" : chosenArch) << ")\n";
  if (chosenArch.find("gfx1100") == std::string::npos) {
    std::cerr << "[run_verified_co] WARNING: kernels target gfx1100 (RX 7900 XT), "
              << "detected " << (chosenArch.empty() ? "unknown" : chosenArch) << "\n";
  }

  bool ok = true;
  if (!allDir.empty()) {
    const fs::path base(allDir);
    ok &= verifyAllReduceRdna3((base / "all_reduce_rdna3_verified.co").string());
    ok &= verifySwizzledTransposeRdna3((base / "swizzled_transpose_rdna3_verified.co").string());
    ok &= verifyWmmaGemmRdna3((base / "wmma_gemm_rdna3_verified.co").string());
    ok &= verifyTiledWmmaGemmRdna3((base / "tiled_wmma_gemm_rdna3_verified.co").string());
    ok &= verifyIndustrialWmmaGemmRdna3((base / "industrial_wmma_gemm_rdna3_verified.co").string());
    ok &= verifySwizzledTranspose64Rdna3((base / "swizzled_transpose_64_rdna3_verified.co").string());
    ok &= verifyFusedFmaReduceRdna3((base / "fused_fma_reduce_rdna3_verified.co").string());
  } else if (kernelName == "all_reduce_rdna3") {
    ok = verifyAllReduceRdna3(coPath);
  } else if (kernelName == "swizzled_transpose_rdna3") {
    ok = verifySwizzledTransposeRdna3(coPath);
  } else if (kernelName == "wmma_gemm_rdna3") {
    ok = verifyWmmaGemmRdna3(coPath);
  } else if (kernelName == "tiled_wmma_gemm_rdna3") {
    ok = verifyTiledWmmaGemmRdna3(coPath);
  } else if (kernelName == "industrial_wmma_gemm_rdna3") {
    ok = verifyIndustrialWmmaGemmRdna3(coPath);
  } else if (kernelName == "swizzled_transpose_64_rdna3") {
    ok = verifySwizzledTranspose64Rdna3(coPath);
  } else if (kernelName == "fused_fma_reduce_rdna3") {
    ok = verifyFusedFmaReduceRdna3(coPath);
  } else if (kernelName == "double_buf_wmma_gemm_rdna3") {
    ok = verifyStrongIrWmmaGemmRdna3(coPath, "double_buf_wmma_gemm_rdna3", 16u, 32u);
  } else if (kernelName == "multi_wave_wmma_gemm64_rdna3") {
    ok = verifyStrongIrWmmaGemmRdna3(coPath, "multi_wave_wmma_gemm64_rdna3", 64u, 128u);
  } else if (kernelName == "multi_wave_wmma_gemm128_rdna3") {
    ok = verifyStrongIrWmmaGemmRdna3(coPath, "multi_wave_wmma_gemm128_rdna3", 128u, 256u);
  } else if (kernelName == "multi_wave_wmma_gemm128_fast_rdna3") {
    ok = verifyStrongIrWmmaGemmRdna3(coPath, "multi_wave_wmma_gemm128_fast_rdna3", 128u, 256u, true);
  } else {
    std::cerr << "[run_verified_co] Unsupported kernel: " << kernelName << "\n";
    printUsage(argv[0]);
    return 2;
  }

  return ok ? 0 : 1;
}
