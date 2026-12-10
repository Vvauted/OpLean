/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.GemmAblationDefs

/-!
# 1-Deep Hoisted `2×4` RDNA3 WMMA GEMM ELF64 `.co` Certificate (`OpLean.High.GemmAblationHoisted1DeepCert`)

Decidable whole-program RDNA3 ISA encoding verification (`checkProgramEncodeBool`), complete vertical
ELF64 `.co` certificates (`VerticalElfCoCert`, `VerticalElfCoCertOptimized`) and barrier-DRF /
async-equals-lockstep certificates for `gemm128Ablation2x4Hoisted1DeepVerified` (**Ablation Variant C**).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang


variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem gemm128Ablation2x4Hoisted1Deep_encode_ok :
    checkProgramEncodeBool gemm128Ablation2x4Hoisted1DeepVerified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem gemm128Ablation2x4Hoisted1Deep_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert gemm128Ablation2x4Hoisted1DeepVerified noteBytes) :=
  verifiedKernel_elfCo_sound gemm128Ablation2x4Hoisted1DeepVerified noteBytes
    gemm128Ablation2x4Hoisted1Deep_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem gemm128Ablation2x4Hoisted1Deep_opt_encode_ok :
    checkProgramEncodeBool gemm128Ablation2x4Hoisted1DeepVerified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem gemm128Ablation2x4Hoisted1Deep_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized gemm128Ablation2x4Hoisted1DeepVerified noteBytes) :=
  verifiedKernel_elfCo_sound_opt gemm128Ablation2x4Hoisted1DeepVerified noteBytes
    gemm128Ablation2x4Hoisted1Deep_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem gemm128Ablation2x4Hoisted1Deep_barrier_discipline_ok :
    gemm128Ablation2x4Hoisted1DeepHK.body.checkBarrierDiscipline = true := by decide

omit [OpLean.Lang.HwFp] in
theorem gemm128Ablation2x4Hoisted1Deep_smem_layout_safe :
    SmemLayoutSafe gemm128Ablation2x4Hoisted1DeepHK.smemTiles 8 gemm128Ablation2x4Hoisted1DeepHK.body = true := by decide

omit [OpLean.Lang.HwFp] in
theorem gemm128Ablation2x4Hoisted1Deep_hbm_epoch_safe :
    gemm128Ablation2x4Hoisted1DeepHK.body.checkSameEpochHbmSafe = true := by decide

theorem gemm128Ablation2x4Hoisted1Deep_barrierDrf (env : HMatUnrollEnv 8 gemm128Ablation2x4Hoisted1DeepHK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg gemm128Ablation2x4Hoisted1DeepHK 8 env gemm128Ablation2x4Hoisted1DeepHK.body) :=
  checkBarrierDiscipline_implies_barrierDrf gemm128Ablation2x4Hoisted1DeepHK 8 env
    gemm128Ablation2x4Hoisted1Deep_barrier_discipline_ok gemm128Ablation2x4Hoisted1Deep_smem_layout_safe gemm128Ablation2x4Hoisted1Deep_hbm_epoch_safe

theorem gemm128Ablation2x4Hoisted1Deep_async_eq_lockstep (env : HMatUnrollEnv 8 gemm128Ablation2x4Hoisted1DeepHK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg gemm128Ablation2x4Hoisted1DeepHK 8 env gemm128Ablation2x4Hoisted1DeepHK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg gemm128Ablation2x4Hoisted1DeepHK 8 env gemm128Ablation2x4Hoisted1DeepHK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg gemm128Ablation2x4Hoisted1DeepHK 8 env gemm128Ablation2x4Hoisted1DeepHK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep gemm128Ablation2x4Hoisted1DeepHK 8 env
    gemm128Ablation2x4Hoisted1Deep_barrier_discipline_ok gemm128Ablation2x4Hoisted1Deep_smem_layout_safe gemm128Ablation2x4Hoisted1Deep_hbm_epoch_safe
    st₀ stF hExec

end OpLean.High
