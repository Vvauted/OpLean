/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs

/-!
# Zero-Abstraction-Tax Multi-Wave RDNA3 WMMA GEMM ELF64 `.co` Certificate (`OpLean.High.MultiWaveGemmFastCert`)

Decidable whole-program RDNA3 ISA encoding verification (`checkProgramEncodeBool`) and complete
vertical ELF64 `.co` certificate (`VerticalElfCoCert`) for `multiWaveWmmaGemm128FastRdna3Verified`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128FastRdna3_encode_ok :
    checkProgramEncodeBool multiWaveWmmaGemm128FastRdna3Verified.compiled = true := by decide

theorem multiWaveWmmaGemm128FastRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128FastRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128FastRdna3Verified noteBytes
    multiWaveWmmaGemm128FastRdna3_encode_ok (by decide) (Or.inl rfl)

end OpLean.High
