/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.FlashAttentionRdna3Defs

/-!
# RDNA3 FlashAttention-2 ELF64 `.co` Encoding Certificate (`OpLean.High.FlashAttentionRdna3Cert`)

Decidable whole-program RDNA3 ISA encoding verification (`checkProgramEncodeBool`) and complete
vertical ELF64 `.co` certificate (`VerticalElfCoCert`) for `flashAttn2Rdna3Verified`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 65536 in
theorem flashAttn2Rdna3_encode_ok :
    checkProgramEncodeBool flashAttn2Rdna3Verified.compiled = true := by decide

theorem flashAttn2Rdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert flashAttn2Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound flashAttn2Rdna3Verified noteBytes
    flashAttn2Rdna3_encode_ok (by decide) (Or.inl rfl)

end OpLean.High
