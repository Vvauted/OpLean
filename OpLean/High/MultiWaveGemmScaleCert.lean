/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmScaleDefs

/-!
# Zero-New-Primitive Fused GEMM + Runtime Scalar Scale ELF64 `.co` Certificate (`OpLean.High.MultiWaveGemmScaleCert`)

Decidable whole-program RDNA3 ISA encoding verification (`checkProgramEncodeBool`) and complete
vertical ELF64 `.co` certificates (`VerticalElfCoCert` & `VerticalElfCoCertOptimized`) for
`multiWaveWmmaGemm128ScaleRdna3Verified`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang


variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128ScaleRdna3_encode_ok :
    checkProgramEncodeBool multiWaveWmmaGemm128ScaleRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128ScaleRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128ScaleRdna3Verified noteBytes
    multiWaveWmmaGemm128ScaleRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128ScaleRdna3_opt_encode_ok :
    checkProgramEncodeBool multiWaveWmmaGemm128ScaleRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128ScaleRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128ScaleRdna3Verified noteBytes
    multiWaveWmmaGemm128ScaleRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleRdna3_barrier_discipline_ok :
    multiWaveWmmaGemm128ScaleRdna3HK.body.checkBarrierDiscipline = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleRdna3_smem_layout_safe :
    SmemLayoutSafe multiWaveWmmaGemm128ScaleRdna3HK.smemTiles 8 multiWaveWmmaGemm128ScaleRdna3HK.body = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleRdna3_hbm_epoch_safe :
    multiWaveWmmaGemm128ScaleRdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128ScaleRdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128ScaleRdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128ScaleRdna3HK 8 env multiWaveWmmaGemm128ScaleRdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128ScaleRdna3HK 8 env
    multiWaveWmmaGemm128ScaleRdna3_barrier_discipline_ok multiWaveWmmaGemm128ScaleRdna3_smem_layout_safe multiWaveWmmaGemm128ScaleRdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128ScaleRdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128ScaleRdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128ScaleRdna3HK 8 env multiWaveWmmaGemm128ScaleRdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128ScaleRdna3HK 8 env multiWaveWmmaGemm128ScaleRdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128ScaleRdna3HK 8 env multiWaveWmmaGemm128ScaleRdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128ScaleRdna3HK 8 env
    multiWaveWmmaGemm128ScaleRdna3_barrier_discipline_ok multiWaveWmmaGemm128ScaleRdna3_smem_layout_safe multiWaveWmmaGemm128ScaleRdna3_hbm_epoch_safe
    st₀ stF hExec

end OpLean.High
