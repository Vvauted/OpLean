/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SuiteMatrixEpilogueDefs

/-!
# Suite B ELF64 `.co` & Barrier-DRF Certificates (`OpLean.High.SuiteMatrixEpilogueCert`)
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang


variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128BiasAddRdna3_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128BiasAddRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128BiasAddRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128BiasAddRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128BiasAddRdna3Verified noteBytes multiWaveWmmaGemm128BiasAddRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128BiasAddRdna3_opt_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128BiasAddRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128BiasAddRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128BiasAddRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128BiasAddRdna3Verified noteBytes multiWaveWmmaGemm128BiasAddRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128BiasAddRdna3_barrier_discipline_ok : multiWaveWmmaGemm128BiasAddRdna3HK.body.checkBarrierDiscipline = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128BiasAddRdna3_smem_layout_safe : SmemLayoutSafe multiWaveWmmaGemm128BiasAddRdna3HK.smemTiles 8 multiWaveWmmaGemm128BiasAddRdna3HK.body = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128BiasAddRdna3_hbm_epoch_safe : multiWaveWmmaGemm128BiasAddRdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128BiasAddRdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128BiasAddRdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128BiasAddRdna3HK 8 env multiWaveWmmaGemm128BiasAddRdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128BiasAddRdna3HK 8 env
    multiWaveWmmaGemm128BiasAddRdna3_barrier_discipline_ok multiWaveWmmaGemm128BiasAddRdna3_smem_layout_safe multiWaveWmmaGemm128BiasAddRdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128BiasAddRdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128BiasAddRdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128BiasAddRdna3HK 8 env multiWaveWmmaGemm128BiasAddRdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128BiasAddRdna3HK 8 env multiWaveWmmaGemm128BiasAddRdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128BiasAddRdna3HK 8 env multiWaveWmmaGemm128BiasAddRdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128BiasAddRdna3HK 8 env
    multiWaveWmmaGemm128BiasAddRdna3_barrier_discipline_ok multiWaveWmmaGemm128BiasAddRdna3_smem_layout_safe multiWaveWmmaGemm128BiasAddRdna3_hbm_epoch_safe st₀ stF hExec

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128ScaleReluRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleReluRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128ScaleReluRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128ScaleReluRdna3Verified noteBytes multiWaveWmmaGemm128ScaleReluRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_opt_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128ScaleReluRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleReluRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128ScaleReluRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128ScaleReluRdna3Verified noteBytes multiWaveWmmaGemm128ScaleReluRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleReluRdna3_barrier_discipline_ok : multiWaveWmmaGemm128ScaleReluRdna3HK.body.checkBarrierDiscipline = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleReluRdna3_smem_layout_safe : SmemLayoutSafe multiWaveWmmaGemm128ScaleReluRdna3HK.smemTiles 8 multiWaveWmmaGemm128ScaleReluRdna3HK.body = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ScaleReluRdna3_hbm_epoch_safe : multiWaveWmmaGemm128ScaleReluRdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128ScaleReluRdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128ScaleReluRdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128ScaleReluRdna3HK 8 env multiWaveWmmaGemm128ScaleReluRdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128ScaleReluRdna3HK 8 env
    multiWaveWmmaGemm128ScaleReluRdna3_barrier_discipline_ok multiWaveWmmaGemm128ScaleReluRdna3_smem_layout_safe multiWaveWmmaGemm128ScaleReluRdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128ScaleReluRdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128ScaleReluRdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128ScaleReluRdna3HK 8 env multiWaveWmmaGemm128ScaleReluRdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128ScaleReluRdna3HK 8 env multiWaveWmmaGemm128ScaleReluRdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128ScaleReluRdna3HK 8 env multiWaveWmmaGemm128ScaleReluRdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128ScaleReluRdna3HK 8 env
    multiWaveWmmaGemm128ScaleReluRdna3_barrier_discipline_ok multiWaveWmmaGemm128ScaleReluRdna3_smem_layout_safe multiWaveWmmaGemm128ScaleReluRdna3_hbm_epoch_safe st₀ stF hExec

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128AffineRdna3_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128AffineRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128AffineRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128AffineRdna3Verified noteBytes multiWaveWmmaGemm128AffineRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128AffineRdna3_opt_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128AffineRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128AffineRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128AffineRdna3Verified noteBytes multiWaveWmmaGemm128AffineRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineRdna3_barrier_discipline_ok : multiWaveWmmaGemm128AffineRdna3HK.body.checkBarrierDiscipline = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineRdna3_smem_layout_safe : SmemLayoutSafe multiWaveWmmaGemm128AffineRdna3HK.smemTiles 8 multiWaveWmmaGemm128AffineRdna3HK.body = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineRdna3_hbm_epoch_safe : multiWaveWmmaGemm128AffineRdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128AffineRdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128AffineRdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128AffineRdna3HK 8 env multiWaveWmmaGemm128AffineRdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128AffineRdna3HK 8 env
    multiWaveWmmaGemm128AffineRdna3_barrier_discipline_ok multiWaveWmmaGemm128AffineRdna3_smem_layout_safe multiWaveWmmaGemm128AffineRdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128AffineRdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128AffineRdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128AffineRdna3HK 8 env multiWaveWmmaGemm128AffineRdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128AffineRdna3HK 8 env multiWaveWmmaGemm128AffineRdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128AffineRdna3HK 8 env multiWaveWmmaGemm128AffineRdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128AffineRdna3HK 8 env
    multiWaveWmmaGemm128AffineRdna3_barrier_discipline_ok multiWaveWmmaGemm128AffineRdna3_smem_layout_safe multiWaveWmmaGemm128AffineRdna3_hbm_epoch_safe st₀ stF hExec

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128AffineReluRdna3_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128AffineReluRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineReluRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128AffineReluRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128AffineReluRdna3Verified noteBytes multiWaveWmmaGemm128AffineReluRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128AffineReluRdna3_opt_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128AffineReluRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineReluRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128AffineReluRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128AffineReluRdna3Verified noteBytes multiWaveWmmaGemm128AffineReluRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineReluRdna3_barrier_discipline_ok : multiWaveWmmaGemm128AffineReluRdna3HK.body.checkBarrierDiscipline = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineReluRdna3_smem_layout_safe : SmemLayoutSafe multiWaveWmmaGemm128AffineReluRdna3HK.smemTiles 8 multiWaveWmmaGemm128AffineReluRdna3HK.body = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128AffineReluRdna3_hbm_epoch_safe : multiWaveWmmaGemm128AffineReluRdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128AffineReluRdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128AffineReluRdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128AffineReluRdna3HK 8 env multiWaveWmmaGemm128AffineReluRdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128AffineReluRdna3HK 8 env
    multiWaveWmmaGemm128AffineReluRdna3_barrier_discipline_ok multiWaveWmmaGemm128AffineReluRdna3_smem_layout_safe multiWaveWmmaGemm128AffineReluRdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128AffineReluRdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128AffineReluRdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128AffineReluRdna3HK 8 env multiWaveWmmaGemm128AffineReluRdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128AffineReluRdna3HK 8 env multiWaveWmmaGemm128AffineReluRdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128AffineReluRdna3HK 8 env multiWaveWmmaGemm128AffineReluRdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128AffineReluRdna3HK 8 env
    multiWaveWmmaGemm128AffineReluRdna3_barrier_discipline_ok multiWaveWmmaGemm128AffineReluRdna3_smem_layout_safe multiWaveWmmaGemm128AffineReluRdna3_hbm_epoch_safe st₀ stF hExec

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128Exp2Rdna3_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128Exp2Rdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Exp2Rdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128Exp2Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128Exp2Rdna3Verified noteBytes multiWaveWmmaGemm128Exp2Rdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128Exp2Rdna3_opt_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128Exp2Rdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Exp2Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128Exp2Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128Exp2Rdna3Verified noteBytes multiWaveWmmaGemm128Exp2Rdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Exp2Rdna3_barrier_discipline_ok : multiWaveWmmaGemm128Exp2Rdna3HK.body.checkBarrierDiscipline = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Exp2Rdna3_smem_layout_safe : SmemLayoutSafe multiWaveWmmaGemm128Exp2Rdna3HK.smemTiles 8 multiWaveWmmaGemm128Exp2Rdna3HK.body = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Exp2Rdna3_hbm_epoch_safe : multiWaveWmmaGemm128Exp2Rdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128Exp2Rdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128Exp2Rdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128Exp2Rdna3HK 8 env multiWaveWmmaGemm128Exp2Rdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128Exp2Rdna3HK 8 env
    multiWaveWmmaGemm128Exp2Rdna3_barrier_discipline_ok multiWaveWmmaGemm128Exp2Rdna3_smem_layout_safe multiWaveWmmaGemm128Exp2Rdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128Exp2Rdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128Exp2Rdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128Exp2Rdna3HK 8 env multiWaveWmmaGemm128Exp2Rdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128Exp2Rdna3HK 8 env multiWaveWmmaGemm128Exp2Rdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128Exp2Rdna3HK 8 env multiWaveWmmaGemm128Exp2Rdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128Exp2Rdna3HK 8 env
    multiWaveWmmaGemm128Exp2Rdna3_barrier_discipline_ok multiWaveWmmaGemm128Exp2Rdna3_smem_layout_safe multiWaveWmmaGemm128Exp2Rdna3_hbm_epoch_safe st₀ stF hExec

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128SquareRdna3_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128SquareRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128SquareRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128SquareRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128SquareRdna3Verified noteBytes multiWaveWmmaGemm128SquareRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128SquareRdna3_opt_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128SquareRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128SquareRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128SquareRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128SquareRdna3Verified noteBytes multiWaveWmmaGemm128SquareRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128SquareRdna3_barrier_discipline_ok : multiWaveWmmaGemm128SquareRdna3HK.body.checkBarrierDiscipline = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128SquareRdna3_smem_layout_safe : SmemLayoutSafe multiWaveWmmaGemm128SquareRdna3HK.smemTiles 8 multiWaveWmmaGemm128SquareRdna3HK.body = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128SquareRdna3_hbm_epoch_safe : multiWaveWmmaGemm128SquareRdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128SquareRdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128SquareRdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128SquareRdna3HK 8 env multiWaveWmmaGemm128SquareRdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128SquareRdna3HK 8 env
    multiWaveWmmaGemm128SquareRdna3_barrier_discipline_ok multiWaveWmmaGemm128SquareRdna3_smem_layout_safe multiWaveWmmaGemm128SquareRdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128SquareRdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128SquareRdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128SquareRdna3HK 8 env multiWaveWmmaGemm128SquareRdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128SquareRdna3HK 8 env multiWaveWmmaGemm128SquareRdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128SquareRdna3HK 8 env multiWaveWmmaGemm128SquareRdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128SquareRdna3HK 8 env
    multiWaveWmmaGemm128SquareRdna3_barrier_discipline_ok multiWaveWmmaGemm128SquareRdna3_smem_layout_safe multiWaveWmmaGemm128SquareRdna3_hbm_epoch_safe st₀ stF hExec

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128ClampLowRdna3_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128ClampLowRdna3Verified.compiled = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ClampLowRdna3_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCert multiWaveWmmaGemm128ClampLowRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound multiWaveWmmaGemm128ClampLowRdna3Verified noteBytes multiWaveWmmaGemm128ClampLowRdna3_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 16384 in
theorem multiWaveWmmaGemm128ClampLowRdna3_opt_encode_ok : checkProgramEncodeBool multiWaveWmmaGemm128ClampLowRdna3Verified.compiledOptimized = true := by decide

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ClampLowRdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized multiWaveWmmaGemm128ClampLowRdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt multiWaveWmmaGemm128ClampLowRdna3Verified noteBytes multiWaveWmmaGemm128ClampLowRdna3_opt_encode_ok (by decide) (Or.inl rfl)

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ClampLowRdna3_barrier_discipline_ok : multiWaveWmmaGemm128ClampLowRdna3HK.body.checkBarrierDiscipline = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ClampLowRdna3_smem_layout_safe : SmemLayoutSafe multiWaveWmmaGemm128ClampLowRdna3HK.smemTiles 8 multiWaveWmmaGemm128ClampLowRdna3HK.body = true := by decide
omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128ClampLowRdna3_hbm_epoch_safe : multiWaveWmmaGemm128ClampLowRdna3HK.body.checkSameEpochHbmSafe = true := by decide

theorem multiWaveWmmaGemm128ClampLowRdna3_barrierDrf (env : HMatUnrollEnv 8 multiWaveWmmaGemm128ClampLowRdna3HK.body.storeSites) :
    BarrierDrfProg (unrollHMatProg multiWaveWmmaGemm128ClampLowRdna3HK 8 env multiWaveWmmaGemm128ClampLowRdna3HK.body) :=
  checkBarrierDiscipline_implies_barrierDrf multiWaveWmmaGemm128ClampLowRdna3HK 8 env
    multiWaveWmmaGemm128ClampLowRdna3_barrier_discipline_ok multiWaveWmmaGemm128ClampLowRdna3_smem_layout_safe multiWaveWmmaGemm128ClampLowRdna3_hbm_epoch_safe

theorem multiWaveWmmaGemm128ClampLowRdna3_async_eq_lockstep (env : HMatUnrollEnv 8 multiWaveWmmaGemm128ClampLowRdna3HK.body.storeSites)
    (st₀ stF : BvWorkgroupState 8 32)
    (hExec : BvWgAsyncExec (unrollHMatProg multiWaveWmmaGemm128ClampLowRdna3HK 8 env multiWaveWmmaGemm128ClampLowRdna3HK.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg multiWaveWmmaGemm128ClampLowRdna3HK 8 env multiWaveWmmaGemm128ClampLowRdna3HK.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg multiWaveWmmaGemm128ClampLowRdna3HK 8 env multiWaveWmmaGemm128ClampLowRdna3HK.body) st₀ :=
  checkBarrierDiscipline_implies_async_eq_lockstep multiWaveWmmaGemm128ClampLowRdna3HK 8 env
    multiWaveWmmaGemm128ClampLowRdna3_barrier_discipline_ok multiWaveWmmaGemm128ClampLowRdna3_smem_layout_safe multiWaveWmmaGemm128ClampLowRdna3_hbm_epoch_safe st₀ stF hExec

end OpLean.High
