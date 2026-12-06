/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.VerticalSoundness

/-!
# Verified `StrongIR` FlashAttention-2 on RDNA3 `gfx1100` (`OpLean.High.FlashAttentionRdna3Defs`)

Defines `flashAttn2Rdna3HK`, a 4-wave (`128` threads/CTA), `Br = 64, Bc = 64, D = 64` BF16→FP32
WMMA FlashAttention-2 kernel authored cleanly in high-level `StrongIR`:
- `120` VGPRs (`12` waves/SIMD), `0` register spills,
- `30 KB` XOR-swizzled LDS (`smemQ`: 8 KB, `smemK`: 8 KB, `smemV`: 8 KB, `smemP`: 6 KB incl.
  packed-BF16 odd-lane shadow dump region `[24576, 28736)`), `0` bank replays,
- base-2 `v_exp_f32` online softmax with 16-lane XOR-butterfly reductions (`tileRowReduce16`),
- `v_permlane`/swizzle-packed BF16 `P @ V` reuse through LDS (`tilePackBf16ToSmem`), and
- automated `VerifiedKernel`, `HopperCfgSafe`, `wfForWgMatrixRefinement`, and $O(\text{BH} \cdot \text{KV\_TILES}^2)$
  complexity + zero-replay proofs.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

-- ===========================================================================
-- 1. FlashAttention-2 Tile Registers, LDS Stages & HBM Batch Layouts
-- ===========================================================================

abbrev fa2Gmem0 : TileReg := .vec 0 4
abbrev fa2Gmem1 : TileReg := .vec 1 4
abbrev fa2FragA : TileReg := .vec 24 8
abbrev fa2FragB : TileReg := .vec 26 8
abbrev fa2AccO (d : Nat) : TileReg := .acc d 8
abbrev fa2AccM : TileReg := .acc 4 8
abbrev fa2AccL : TileReg := .acc 5 8
abbrev fa2AccS (c : Nat) : TileReg := .acc (6 + c) 8
abbrev fa2AccTmp : TileReg := .acc 10 8

def fa2SmemTiles : List SmemTileSpec :=
  [ { id := 0, name := "smemQ", rows := 16, cols := 16, elemBytes := 2, stages := 4,
      swizzle := .xorSwizzle 3 3, offsetBytes := 0, waveSlices := 4 }
  , { id := 1, name := "smemK", rows := 16, cols := 16, elemBytes := 2, stages := 4,
      swizzle := .xorSwizzle 3 3, offsetBytes := 8192, waveSlices := 4 }
  , { id := 2, name := "smemV", rows := 16, cols := 16, elemBytes := 2, stages := 4,
      swizzle := .xorSwizzle 3 3, offsetBytes := 16384, waveSlices := 4 }
  , { id := 3, name := "smemP", rows := 16, cols := 16, elemBytes := 2, stages := 3,
      swizzle := .xorSwizzle 3 3, offsetBytes := 24576, waveSlices := 4 } ]

@[inline] def fa2LayoutQ : MatrixTileSpec :=
  { elemBytes := 2, ctaTileWaves := 4, rowMode := .batchedWgY 0 }

@[inline] def fa2LayoutK : MatrixTileSpec :=
  { elemBytes := 2, ctaTileWaves := 4, rowMode := .batchedLoop 0 }

@[inline] def fa2LayoutV : MatrixTileSpec :=
  { elemBytes := 2, ctaTileWaves := 4, rowMode := .batchedZero 1 }

@[inline] def fa2LayoutO (d : Nat) : MatrixTileSpec :=
  { elemBytes := 4
    ctaTileWaves := 4
    waveRowDiv := 1
    waveRowsPerWave := 1
    waveColsPerWave := 4
    subTileRow := 0
    subTileCol := d
    rowMode := .batchedWgY 0 }

-- ===========================================================================
-- 2. Modular FlashAttention-2 `StrongIR` Phases
-- ===========================================================================

/-- Interleaved 2-deep VMEM prologue loading `Q` (`4` D-stages `[0..3]`) into `smemQ (id 0)`. -/
def fa2LoadQProlog : HStmt :=
  .seq (.loadMatrixTile fa2Gmem0 0 1 0 0 0 true 256 16 .b128 fa2LayoutQ)
  (.seq (.loadMatrixTile fa2Gmem1 0 1 0 0 1 true 256 16 .b128 fa2LayoutQ)
  (.seq (.stageToSmem 0 fa2Gmem0 0 .b128)
  (.seq (.loadMatrixTile fa2Gmem0 0 1 0 0 2 true 256 16 .b128 fa2LayoutQ)
  (.seq (.stageToSmem 0 fa2Gmem1 1 .b128)
  (.seq (.loadMatrixTile fa2Gmem1 0 1 0 0 3 true 256 16 .b128 fa2LayoutQ)
  (.seq (.stageToSmem 0 fa2Gmem0 2 .b128)
  (.seq (.stageToSmem 0 fa2Gmem1 3 .b128)
        .syncThreads)))))))

/-- Interleaved 2-deep VMEM load of `K` block (`kvTile`) across `D`-stages `0..3` into `smemK (id 1)`. -/
def fa2LoadKBlock : HStmt :=
  .seq (.loadMatrixTile fa2Gmem0 1 1 0 0 0 true 256 16 .b128 fa2LayoutK)
  (.seq (.loadMatrixTile fa2Gmem1 1 1 0 0 1 true 256 16 .b128 fa2LayoutK)
  (.seq (.stageToSmem 1 fa2Gmem0 0 .b128)
  (.seq (.loadMatrixTile fa2Gmem0 1 1 0 0 2 true 256 16 .b128 fa2LayoutK)
  (.seq (.stageToSmem 1 fa2Gmem1 1 .b128)
  (.seq (.loadMatrixTile fa2Gmem1 1 1 0 0 3 true 256 16 .b128 fa2LayoutK)
  (.seq (.stageToSmem 1 fa2Gmem0 2 .b128)
        (.stageToSmem 1 fa2Gmem1 3 .b128)))))))

/-- Interleaved 2-deep VMEM load of `VT` block (`kvTile`) across `N`-stages `0..3` into `smemV (id 2)`. -/
def fa2LoadVBlock : HStmt :=
  .seq (.loadMatrixTile fa2Gmem0 2 0 0 4 0 true 256 16 .b128 fa2LayoutV)
  (.seq (.loadMatrixTile fa2Gmem1 2 0 0 4 1 true 256 16 .b128 fa2LayoutV)
  (.seq (.stageToSmem 2 fa2Gmem0 0 .b128)
  (.seq (.loadMatrixTile fa2Gmem0 2 0 0 4 2 true 256 16 .b128 fa2LayoutV)
  (.seq (.stageToSmem 2 fa2Gmem1 1 .b128)
  (.seq (.loadMatrixTile fa2Gmem1 2 0 0 4 3 true 256 16 .b128 fa2LayoutV)
  (.seq (.stageToSmem 2 fa2Gmem0 2 .b128)
  (.seq (.stageToSmem 2 fa2Gmem1 3 .b128)
        .syncThreads)))))))

def fa2ComputeSStage (d : Nat) : HStmt :=
  .seq (.loadFromSmem fa2FragA 0 d .b128 (.waveRow 0 1 0))
  (.seq (.loadFromSmem fa2FragB 1 d .b128 (.waveCol 0 1 0))
  (.seq (.tileContract (fa2AccS 0) fa2FragA fa2FragB (fa2AccS 0) (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fa2FragB 1 d .b128 (.waveCol 0 1 1))
  (.seq (.tileContract (fa2AccS 1) fa2FragA fa2FragB (fa2AccS 1) (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fa2FragB 1 d .b128 (.waveCol 0 1 2))
  (.seq (.tileContract (fa2AccS 2) fa2FragA fa2FragB (fa2AccS 2) (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fa2FragB 1 d .b128 (.waveCol 0 1 3))
        (.tileContract (fa2AccS 3) fa2FragA fa2FragB (fa2AccS 3) (.wmmaBf16 16 16 16)))))))))

/-- Computes `S = Q · K^T` (`16×64` per wave) into `accS0..accS3` across `D`-stages `0..3`. -/
def fa2ComputeS : HStmt :=
  .seq (.tileZero (fa2AccS 0))
  (.seq (.tileZero (fa2AccS 1))
  (.seq (.tileZero (fa2AccS 2))
  (.seq (.tileZero (fa2AccS 3))
  (.seq (fa2ComputeSStage 0)
  (.seq (fa2ComputeSStage 1)
  (.seq (fa2ComputeSStage 2)
        (fa2ComputeSStage 3)))))))

/-- Base-2 online softmax (`scale_log2e`, block max reduction, rescale `l, O`, compute `P`, accumulate `l`). -/
def fa2OnlineSoftmax : HStmt :=
  .seq (.tileMapElem (fa2AccS 0) .fmul (.u32Param 3) (.reg (fa2AccS 0)) 1)
  (.seq (.tileMapElem (fa2AccS 1) .fmul (.u32Param 3) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem (fa2AccS 2) .fmul (.u32Param 3) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem (fa2AccS 3) .fmul (.u32Param 3) (.reg (fa2AccS 3)) 1)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg (fa2AccS 0)) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg fa2AccTmp) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg fa2AccTmp) (.reg (fa2AccS 3)) 1)
  (.seq (.tileRowReduce16 fa2AccTmp .fmax 4)
  (.seq (.tileMapElem fa2AccTmp .fmax (.reg fa2AccM) (.reg fa2AccTmp) 1)
  (.seq (.tileMapElem fa2AccM .fsub (.reg fa2AccM) (.reg fa2AccTmp) 1)
  (.seq (.tileMapElem fa2AccM .exp (.reg fa2AccM) (.reg fa2AccM) 1)
  (.seq (.tileMapElem fa2AccL .fmul (.reg fa2AccL) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 0) .fmul (.reg (fa2AccO 0)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 1) .fmul (.reg (fa2AccO 1)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 2) .fmul (.reg (fa2AccO 2)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccO 3) .fmul (.reg (fa2AccO 3)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem fa2AccM .mov (.reg fa2AccTmp) (.reg fa2AccTmp) 0)
  (.seq (.tileMapElem (fa2AccS 0) .fsub (.reg (fa2AccS 0)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 0) .exp (.reg (fa2AccS 0)) (.reg (fa2AccS 0)) 1)
  (.seq (.tileMapElem (fa2AccS 1) .fsub (.reg (fa2AccS 1)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 1) .exp (.reg (fa2AccS 1)) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem (fa2AccS 2) .fsub (.reg (fa2AccS 2)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 2) .exp (.reg (fa2AccS 2)) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem (fa2AccS 3) .fsub (.reg (fa2AccS 3)) (.reg fa2AccM) 1)
  (.seq (.tileMapElem (fa2AccS 3) .exp (.reg (fa2AccS 3)) (.reg (fa2AccS 3)) 1)
  (.seq (.tileMapElem fa2AccTmp .fadd (.reg (fa2AccS 0)) (.reg (fa2AccS 1)) 1)
  (.seq (.tileMapElem fa2AccTmp .fadd (.reg fa2AccTmp) (.reg (fa2AccS 2)) 1)
  (.seq (.tileMapElem fa2AccTmp .fadd (.reg fa2AccTmp) (.reg (fa2AccS 3)) 1)
  (.seq (.tileRowReduce16 fa2AccTmp .fadd 4)
        (.tileMapElem fa2AccL .fadd (.reg fa2AccL) (.reg fa2AccTmp) 1)))))))))))))))))))))))))))))

def fa2AccumPVStage (t : Nat) : HStmt :=
  .seq (.tilePackBf16ToSmem 3 (fa2AccS t) 0)
  (.seq .syncThreads
  (.seq (.loadFromSmem fa2FragA 3 0 .b128 (.waveRow 0 1 0))
  (.seq (.loadFromSmem fa2FragB 2 t .b128 (.waveCol 0 1 0))
  (.seq (.tileContract (fa2AccO 0) fa2FragA fa2FragB (fa2AccO 0) (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fa2FragB 2 t .b128 (.waveCol 0 1 1))
  (.seq (.tileContract (fa2AccO 1) fa2FragA fa2FragB (fa2AccO 1) (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fa2FragB 2 t .b128 (.waveCol 0 1 2))
  (.seq (.tileContract (fa2AccO 2) fa2FragA fa2FragB (fa2AccO 2) (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fa2FragB 2 t .b128 (.waveCol 0 1 3))
  (.seq (.tileContract (fa2AccO 3) fa2FragA fa2FragB (fa2AccO 3) (.wmmaBf16 16 16 16))
        .syncThreads))))))))))

/-- Accumulates `O += bf16(P) · V` across `N`-slices `t = 0..3` using `tilePackBf16ToSmem`. -/
def fa2AccumPV : HStmt :=
  .seq (fa2AccumPVStage 0)
  (.seq (fa2AccumPVStage 1)
  (.seq (fa2AccumPVStage 2)
        (fa2AccumPVStage 3)))

/-- Complete single KV-block iteration body (`load K, load VT, S = QK^T, online softmax, O += PV`). -/
def fa2KvLoopBody : HStmt :=
  .seq fa2LoadKBlock
  (.seq fa2LoadVBlock
  (.seq fa2ComputeS
  (.seq fa2OnlineSoftmax
        fa2AccumPV)))

/-- Normalizes `accO0..accO3` by `frcp(accL)` and stores `O` (`16×64` per wave) to HBM. -/
def fa2Epilogue : HStmt :=
  .seq (.tileMapElem fa2AccTmp .frcp (.reg fa2AccL) (.reg fa2AccL) 1)
  (.seq (.tileMapElem (fa2AccO 0) .fmul (.reg (fa2AccO 0)) (.reg fa2AccTmp) 1)
  (.seq (.tileMapElem (fa2AccO 1) .fmul (.reg (fa2AccO 1)) (.reg fa2AccTmp) 1)
  (.seq (.tileMapElem (fa2AccO 2) .fmul (.reg (fa2AccO 2)) (.reg fa2AccTmp) 1)
  (.seq (.tileMapElem (fa2AccO 3) .fmul (.reg (fa2AccO 3)) (.reg fa2AccTmp) 1)
  (.seq (.storeMatrixTile (fa2AccO 0) 3 1 32 32 .b32 (fa2LayoutO 0))
  (.seq (.storeMatrixTile (fa2AccO 1) 3 1 32 32 .b32 (fa2LayoutO 1))
  (.seq (.storeMatrixTile (fa2AccO 2) 3 1 32 32 .b32 (fa2LayoutO 2))
        (.storeMatrixTile (fa2AccO 3) 3 1 32 32 .b32 (fa2LayoutO 3)))))))))

-- ===========================================================================
-- 3. `HKernel` Definition & Automated Verification (`VerifiedKernel`)
-- ===========================================================================

/-- Complete 4-wave `Br=64, Bc=64, D=64` RDNA3 FlashAttention-2 kernel (`120` VGPRs, `12` waves/SIMD,
`30 KB` XOR-swizzled LDS). Expects `N = 64 * KV_TILES` (`KV_TILES > 0`) and `D = 64`. -/
def flashAttn2Rdna3HK : HKernel where
  name := "flash_attn2_rdna3"
  arch := "gfx1100"
  dimParams := ["BH", "N", "D", "KV_TILES", "SCALE_LOG2E"]
  blockDim := (128, 1, 1)
  minWaves := 12
  tensors :=
    [ { name := "Q", dims := [.mul (.param "BH") (.param "N"), .param "D"],
        strides := [.param "D", .const 1], elemBytes := 2, readOnly := true }
    , { name := "K", dims := [.mul (.param "BH") (.param "N"), .param "D"],
        strides := [.param "D", .const 1], elemBytes := 2, readOnly := true }
    , { name := "VT", dims := [.mul (.param "BH") (.param "D"), .param "N"],
        strides := [.param "N", .const 1], elemBytes := 2, readOnly := true }
    , { name := "O", dims := [.mul (.param "BH") (.param "N"), .param "D"],
        strides := [.param "D", .const 1], elemBytes := 4, readOnly := false } ]
  u32Params := ["N", "D", "KV_TILES", "SCALE_LOG2E"]
  smemTiles := fa2SmemTiles
  hoistMatrixAddrs := none
  body :=
    .parGrid "fa2_grid" [.param "BH", .div (.param "N") (.const 64)] 4 <|
      .seq (.tileZero (fa2AccO 0)) <|
      .seq (.tileZero (fa2AccO 1)) <|
      .seq (.tileZero (fa2AccO 2)) <|
      .seq (.tileZero (fa2AccO 3)) <|
      .seq (.tileZero fa2AccL) <|
      .seq (.tileMapElem fa2AccM .mov .negInf (.reg fa2AccM) 0) <|
      .seq fa2LoadQProlog <|
      .seq (.forLoop "kv_loop" 0 (.param "KV_TILES") fa2KvLoopBody) <|
      fa2Epilogue

theorem flashAttn2Rdna3_wf :
    HKernel.wfForWgMatrixRefinement flashAttn2Rdna3HK 4 = true := by
  decide

set_option maxRecDepth 2048 in
theorem flashAttn2Rdna3_hopper_safe :
    OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg flashAttn2Rdna3HK) :=
  lowerHKernelToHopper_safe flashAttn2Rdna3HK (by decide)

def fa2Env (bh kvTiles : Nat) : String → Nat
  | "BH" => bh
  | "N" => 64 * kvTiles
  | "D" => 64
  | "KV_TILES" => kvTiles
  | "SCALE_LOG2E" => 0x3E38AA3B
  | _ => 0

private lemma fa2_smemExtraReplays (env : String → Nat) :
    (hKernelCost flashAttn2Rdna3HK env).smemExtraReplays = 0 := by
  have hRep0 : (lookupSmemTile fa2SmemTiles 0).bankReplays = 0 := by decide
  have hRep1 : (lookupSmemTile fa2SmemTiles 1).bankReplays = 0 := by decide
  have hRep2 : (lookupSmemTile fa2SmemTiles 2).bankReplays = 0 := by decide
  have hRep3 : (lookupSmemTile fa2SmemTiles 3).bankReplays = 0 := by decide
  simp only [hKernelCost, flashAttn2Rdna3HK, fa2LoadQProlog, fa2KvLoopBody,
    fa2LoadKBlock, fa2LoadVBlock, fa2ComputeS, fa2ComputeSStage, fa2OnlineSoftmax,
    fa2AccumPV, fa2AccumPVStage, fa2Epilogue,
    hStmtCost, hRep0, hRep1, hRep2, hRep3,
    HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN,
    HardwareCost.zero, Nat.add_zero, Nat.mul_zero]
  split_ifs <;> rfl

private lemma fa2_flops (bh kvTiles : Nat) :
    (hKernelCost flashAttn2Rdna3HK (fa2Env bh kvTiles)).flops =
      bh * ((64 * kvTiles) / 64) * (kvTiles * 1169408 + 10240) := by
  have hL0 : (lookupSmemTile fa2SmemTiles 0).usesMatrixFragLayout .b128 = true := by decide
  have hL1 : (lookupSmemTile fa2SmemTiles 1).usesMatrixFragLayout .b128 = true := by decide
  have hL2 : (lookupSmemTile fa2SmemTiles 2).usesMatrixFragLayout .b128 = true := by decide
  have hL3 : (lookupSmemTile fa2SmemTiles 3).usesMatrixFragLayout .b128 = true := by decide
  simp only [hKernelCost, flashAttn2Rdna3HK, fa2LoadQProlog, fa2KvLoopBody,
    fa2LoadKBlock, fa2LoadVBlock, fa2ComputeS, fa2ComputeSStage, fa2OnlineSoftmax,
    fa2AccumPV, fa2AccumPVStage, fa2Epilogue,
    TileReg.acc, fa2Env, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero,
    hL0, hL1, hL2, hL3, ite_true, Nat.mul_zero, Nat.add_zero]
  ring

def flashAttn2Rdna3Prop : Prop :=
  IsBigO3
    (fun bh kvTiles _ => (hKernelCost flashAttn2Rdna3HK (fa2Env bh kvTiles)).flops)
    (fun bh kvTiles _ => bh * kvTiles * kvTiles) ∧
  (hKernelCost flashAttn2Rdna3HK (fa2Env 8 16)).smemExtraReplays = 0

theorem flashAttn2Rdna3_complexity_spec : flashAttn2Rdna3Prop := by
  refine ⟨⟨1179648, 1, by omega, fun bh kvTiles _ hbh hkv _ => ?_⟩, fa2_smemExtraReplays _⟩
  dsimp only
  rw [fa2_flops bh kvTiles, Nat.mul_div_cancel_left kvTiles (by decide : 0 < 64)]
  have h10 : 10240 ≤ 10240 * kvTiles := Nat.le_mul_of_pos_right 10240 (by omega)
  calc
    bh * kvTiles * (kvTiles * 1169408 + 10240)
        ≤ bh * kvTiles * (kvTiles * 1169408 + 10240 * kvTiles) :=
      Nat.mul_le_mul_left _ (Nat.add_le_add_left h10 _)
    _ = 1179648 * (bh * kvTiles * kvTiles) := by ring

set_option maxHeartbeats 800000 in
def flashAttn2Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel flashAttn2Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    flashAttn2Rdna3Prop flashAttn2Rdna3_complexity_spec

end OpLean.High
