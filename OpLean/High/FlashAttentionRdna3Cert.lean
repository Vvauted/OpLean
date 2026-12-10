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


variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 65536 in
theorem flashAttn2Rdna3_encode_ok :
    checkProgramEncodeBool flashAttn2Rdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem flashAttn2Rdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert flashAttn2Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound flashAttn2Rdna3Verified noteBytes
    flashAttn2Rdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 65536 in
theorem flashAttn2Rdna3_opt_encode_ok :
    checkProgramEncodeBool flashAttn2Rdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem flashAttn2Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized flashAttn2Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt flashAttn2Rdna3Verified noteBytes
    flashAttn2Rdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem flashAttn2Rdna3_barrier_discipline_ok :
    flashAttn2Rdna3HK.body.checkBarrierDiscipline = true := by decide

omit [OpLean.Lang.HwFp] in
theorem flashAttn2Rdna3_smem_layout_safe :
    SmemLayoutSafe flashAttn2Rdna3HK.smemTiles 4 flashAttn2Rdna3HK.body = true := by decide

omit [OpLean.Lang.HwFp] in
theorem flashAttn2Rdna3_hbm_epoch_safe :
    flashAttn2Rdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem flashAttn2Rdna3_barrierDrf (env : HMatUnrollEnv 4 flashAttn2Rdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg flashAttn2Rdna3HK 4 env flashAttn2Rdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf flashAttn2Rdna3HK 4 env
    flashAttn2Rdna3_barrier_discipline_ok flashAttn2Rdna3_smem_layout_safe flashAttn2Rdna3_hbm_epoch_safe

theorem flashAttn2Rdna3_async_eq_lockstep (env : HMatUnrollEnv 4 flashAttn2Rdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 4 32)
    (hExec : BvWgAsyncExec (unrollHMatProg flashAttn2Rdna3HK 4 env flashAttn2Rdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg flashAttn2Rdna3HK 4 env flashAttn2Rdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg flashAttn2Rdna3HK 4 env flashAttn2Rdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep flashAttn2Rdna3HK 4 env
    flashAttn2Rdna3_barrier_discipline_ok flashAttn2Rdna3_smem_layout_safe flashAttn2Rdna3_hbm_epoch_safe
    st₀ stF hExec

end OpLean.High
