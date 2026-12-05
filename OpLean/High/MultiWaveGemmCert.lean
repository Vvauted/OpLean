/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemm64Cert
public import OpLean.High.MultiWaveGemm128Cert

/-!
# Multi-Wave RDNA3 WMMA GEMM ELF64 `.co` Encoding Certificates (`OpLean.High.MultiWaveGemmCert`)

Thin umbrella re-exporting `OpLean.High.MultiWaveGemm64Cert` and `OpLean.High.MultiWaveGemm128Cert`.
Splitting the two `by decide` whole-program certificates keeps each module's elaborator memory
footprint bounded when built sequentially.
-/
