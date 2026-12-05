/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmDefs

/-!
# Multi-Wave RDNA3 WMMA GEMM ELF64 `.co` Encoding Certificates (`OpLean.High.MultiWaveGemmCert`)

Decidable whole-program RDNA3 ISA encoding verification (`checkProgramEncodeBool`) and complete
vertical ELF64 `.co` certificates (`VerticalElfCoCert`) for:
1. `multiWaveWmmaGemm64Rdna3Verified` (`64×64×16`, 4 waves)
2. `multiWaveWmmaGemm128Rdna3Verified` (`128×128×16`, 8 waves)
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm64Rdna3_encode_ok :
    checkProgramEncodeBool multiWaveWmmaGemm64Rdna3Verified.compiled = true := by decide

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128Rdna3_encode_ok :
    checkProgramEncodeBool multiWaveWmmaGemm128Rdna3Verified.compiled = true := by decide

theorem multiWaveWmmaGemm64Rdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm64Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm64Rdna3Verified noteBytes
    multiWaveWmmaGemm64Rdna3_encode_ok (by decide) (Or.inl rfl)

theorem multiWaveWmmaGemm128Rdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128Rdna3Verified noteBytes
    multiWaveWmmaGemm128Rdna3_encode_ok (by decide) (Or.inl rfl)

end OpLean.High
