/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmDefs

/-!
# Multi-Wave RDNA3 128×128×16 WMMA GEMM ELF64 `.co` Encoding Certificate (`OpLean.High.MultiWaveGemm128Cert`)

Decidable whole-program RDNA3 ISA encoding verification (`checkProgramEncodeBool`) and complete
vertical ELF64 `.co` certificate (`VerticalElfCoCert`) for `multiWaveWmmaGemm128Rdna3Verified`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang


variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128Rdna3_encode_ok :
    checkProgramEncodeBool multiWaveWmmaGemm128Rdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Rdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128Rdna3Verified noteBytes
    multiWaveWmmaGemm128Rdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128Rdna3_opt_encode_ok :
    checkProgramEncodeBool multiWaveWmmaGemm128Rdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128Rdna3Verified noteBytes
    multiWaveWmmaGemm128Rdna3_opt_encode_ok (by decide) (Or.inl rfl)

end OpLean.High
