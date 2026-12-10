/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import OpLean.Examples.SwizzledTranspose
import OpLean.Examples.TiledMfmaGemm
import OpLean.Examples.FlashAttentionKernel
import OpLean.Examples.AllReduceKernel
import Lean.Data.Json
import OpLean.AMDGPU.ElfDescriptorSound
import OpLean.Lang.BlockCoalesce
import OpLean.Lang.BlockCoalesceWg
import OpLean.Lang.BitVecMachineSem
import OpLean.Lang.WorkgroupSem
import OpLean.Examples.AllReduceRdna3
import OpLean.Examples.SwizzledTransposeRdna3
import OpLean.Examples.WmmaGemmRdna3
import OpLean.Examples.TiledWmmaGemmRdna3
import OpLean.Examples.IndustrialWmmaGemmRdna3
import OpLean.Examples.SwizzledTransposeMultiWaveRdna3
import OpLean.Examples.FusedFmaReduceRdna3
import OpLean.Lang.VerifiedEncoded
import OpLeanTool.Common
import OpLeanTool.Sha256
import OpLeanTool.AmdgpuCoEmitter

/-!
# Proof-Gated AMDGPU ELF64 `.co` Binary Emitter (`OpLean.EmitVerified`)

Only values of type `OpLean.Lang.VerifiedKernel` (carrying machine-checked proofs of
`GSyncTriple`, `GLayoutSafe`, `GAbiValid`, `GRealizable`, `GCostBound`, and kernel `SpecProp`) are
accepted by `emitVerifiedKernel` to emit verified CDNA3/RDNA3 ELF64 code objects (`*_verified.co`),
which are then round-trip decoded against `specs/amdgpu/{cdna3,rdna3}_isa_table.json`.

`oplean_emit --self-test` runs concrete Wave64/Wave32/multi-wave machine simulation
(`runCdna3Program`, `runBvProgram`, `runBvFallthroughProgram`, `runBvWorkgroupProgram`, and
`runBvWgFallthroughProgram`) over all 11 certified showcase kernels, and `--manifest` emits a
SHA-256 certification manifest covering code object bytes, kernel descriptors, ISA decode parity,
resource bounds, and proof obligations.
-/

namespace OpLean.EmitVerified

open OpLean.Lang
open OpLeanTool

attribute [local instance] refFp

/-- Catalog of certified kernels built with `roof_kernel` and `VerifiedKernel`. -/
def verifiedCatalog : List (String × VerifiedKernel) :=
  [ ("swizzled_transpose", OpLean.Examples.SwizzledTranspose.verified)
  , ("tiled_mfma_gemm", OpLean.Examples.TiledMfmaGemm.verified)
  , ("flash_attention", OpLean.Examples.FlashAttentionKernel.verified)
  , ("all_reduce", OpLean.Examples.AllReduceKernel.verified)
  , ("all_reduce_rdna3", OpLean.Examples.AllReduceRdna3.verified)
  , ("swizzled_transpose_rdna3", OpLean.Examples.SwizzledTransposeRdna3.verified)
  , ("wmma_gemm_rdna3", OpLean.Examples.WmmaGemmRdna3.verified)
  , ("tiled_wmma_gemm_rdna3", OpLean.Examples.TiledWmmaGemmRdna3.verified)
  , ("industrial_wmma_gemm_rdna3", OpLean.Examples.IndustrialWmmaGemmRdna3.verified)
  , ("swizzled_transpose_64_rdna3", OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified)
  , ("fused_fma_reduce_rdna3", OpLean.Examples.FusedFmaReduceRdna3.verified)
  ]

/-- Proof-gated emission: consumes a `VerifiedKernel`, anchors its machine-checked proofs,
and emits a round-trip verified AMDGPU ELF64 `.co` binary of `vk.encoded` to `outPath`
(`vk.emitted` on gfx1100; `vk.emitted` plus the CDNA3 `s_nop` wait states otherwise). -/
def emitVerifiedKernel (vk : VerifiedKernel) (isaPath outPath : System.FilePath) :
    IO CoEmitReport := do
  let _hSafe := vk.encoded_cfgSafe
  let _hReg := vk.encoded_cfgRegSafe
  let _hHz := vk.encoded_gfx11HazardSafe
  let _hNop := vk.encoded_cdna3NopSafe
  let _hEnc := vk.encoded_encode_ok
  let _hAbi := vk.abiProof
  let _hZeroSpill := vk.emitted_zeroSpill
  let _hLds := vk.emitted_ldsFit
  emitAndVerifyCo vk.encoded isaPath outPath

/-- Architecture-correct name of the hazard certificate of the encoded program: `Gfx11HazardSafe`
(gfx1100, `VerifiedKernel.encoded_gfx11HazardSafe`) or `Cdna3NopSafe` (every other target, encoded
with the CDNA3 tables, `VerifiedKernel.encoded_cdna3NopSafe`). -/
def hazardProofLabel (vk : VerifiedKernel) : String :=
  if vk.kernel.arch == "gfx1100" then "Gfx11HazardSafe" else "Cdna3NopSafe"


private def expectEq (actual expected : Nat) (msg : String) : IO Unit := do
  if actual != expected then
    throw (IO.userError s!"{msg}: expected {expected}, got {actual}")

/-- Concrete Wave64 machine-code execution self-test across all 4 compiled showcase kernels. -/
def runSelfTests : IO Unit := do
  -- 1. SwizzledTranspose (32x32 tile at wgX=0, wgY=0)
  let trInPtr := 0x1000
  let trOutPtr := 0x8000
  let trHbm : Nat → Nat := fun a => a + 17
  let trKa := OpLean.Examples.SwizzledTranspose.mkKernarg trInPtr trOutPtr 32 32
  let trSt0 := abiInitWaveState 64 OpLean.Examples.SwizzledTranspose.kernel.abi trHbm trKa 0 0 0
  let some trStF := runCdna3Program OpLean.Examples.SwizzledTranspose.compiled 2000 trSt0
    | throw (IO.userError "SwizzledTranspose runCdna3Program timed out")
  for r in List.range 32 do
    for c in List.range 32 do
      expectEq
        (trStF.hbm (trOutPtr + 4 * (c * 32 + r)))
        (trHbm (trInPtr + 4 * (r * 32 + c)))
        s!"SwizzledTranspose ({r},{c})"
  expectEq (trStF.hbm 0xDEAD0) (trHbm 0xDEAD0) "SwizzledTranspose sentinel frame"
  IO.println "[oplean_emit] self-test swizzled_transpose (32x32=1024 dwords) ... ok"

  -- 2. TiledMfmaGemm (8x5 * 5x8, kHalf=2 => 2*kHalf+1 = 5 inner-product steps)
  let gAPtr := 0x1000
  let gBPtr := 0x4000
  let gCPtr := 0x8000
  let gN := 8
  let gK := 5
  let gKHalf := 2
  let gHbm : Nat → Nat := fun a => (a / 4) % 13 + 1
  let gKa := OpLean.Examples.TiledMfmaGemm.mkKernarg gAPtr gBPtr gCPtr gN gK gKHalf
  let gSt0 := abiInitWaveState 64 OpLean.Examples.TiledMfmaGemm.kernel.abi gHbm gKa 0 0 0
  let some gStF := runCdna3Program OpLean.Examples.TiledMfmaGemm.compiled 2000 gSt0
    | throw (IO.userError "TiledMfmaGemm runCdna3Program timed out")
  for l in List.finRange 64 do
    let row := l.val / 8
    let col := l.val % 8
    let expected := (List.range (2 * gKHalf + 1)).foldl
      (fun acc k => acc + gHbm (gAPtr + 4 * (row * gK + k)) * gHbm (gBPtr + 4 * (k * gN + col))) 0
    expectEq (gStF.hbm (gCPtr + 4 * (row * gN + col))) expected s!"TiledMfmaGemm lane {l.val}"
  expectEq (gStF.hbm 0xDEAD0) (gHbm 0xDEAD0) "TiledMfmaGemm sentinel frame"
  IO.println "[oplean_emit] self-test tiled_mfma_gemm (64 lanes x 5 K-steps) ... ok"

  -- 3. FlashAttentionKernel (kvHalf=2 => 2*kvHalf+1 = 5 KV steps, verifying HBM O and a[0])
  let fQPtr := 0x1000
  let fKPtr := 0x2000
  let fVPtr := 0x4000
  let fOPtr := 0x8000
  let fd := 64
  let fKHalf := 2
  let fHbm : Nat → Nat := fun a => (a / 4) % 11 + 1
  let fKa := OpLean.Examples.FlashAttentionKernel.mkKernarg fQPtr fKPtr fVPtr fOPtr fd fKHalf
  let fSt0 := abiInitWaveState 64 OpLean.Examples.FlashAttentionKernel.kernel.abi fHbm fKa 0 0 0
  let some fStF := runCdna3Program OpLean.Examples.FlashAttentionKernel.compiled 2000 fSt0
    | throw (IO.userError "FlashAttentionKernel runCdna3Program timed out")
  for l in List.finRange 64 do
    let expO := (List.range (2 * fKHalf + 1)).foldl
      (fun acc k =>
        acc + (fHbm (fQPtr + 4 * l.val) * fHbm (fKPtr + 4 * (k * fd + l.val))) *
          fHbm (fVPtr + 4 * (k * fd + l.val)))
      0
    let expA := (List.range (2 * fKHalf + 1)).foldl
      (fun acc k => acc + fHbm (fQPtr + 4 * l.val) * fHbm (fKPtr + 4 * (k * fd + l.val)))
      0
    expectEq (fStF.hbm (fOPtr + 4 * l.val)) expO s!"FlashAttention O lane {l.val}"
    expectEq (fStF.agprs l 0) expA s!"FlashAttention a[0] lane {l.val}"
  expectEq (fStF.hbm 0xDEAD0) (fHbm 0xDEAD0) "FlashAttention sentinel frame"
  IO.println "[oplean_emit] self-test flash_attention (64 lanes O + a[0] x 5 KV-steps) ... ok"

  -- 4. AllReduceKernel (both mode=1 peer reduce and mode=0 scale+bias)
  let aAPtr := 0x1000
  let aBPtr := 0x2000
  let aOutPtr := 0x3000
  let aScale := 3
  let aBias := 7
  let aWgX := 1
  let aHbm : Nat → Nat := fun a => (a / 4) % 17 + 1
  let ka1 := OpLean.Examples.AllReduceKernel.mkKernarg aAPtr aBPtr aOutPtr 1 aScale aBias
  let st0_1 := abiInitWaveState 64 OpLean.Examples.AllReduceKernel.kernel.abi aHbm ka1 aWgX 0 0
  let some stF_1 := runCdna3Program OpLean.Examples.AllReduceKernel.compiled 2000 st0_1
    | throw (IO.userError "AllReduceKernel mode=1 runCdna3Program timed out")
  for l in List.finRange 64 do
    let memIdx := 4 * (aWgX * 64 + l.val)
    expectEq (stF_1.hbm (aOutPtr + memIdx)) (aHbm (aAPtr + memIdx) + aHbm (aBPtr + memIdx))
      s!"AllReduce mode=1 lane {l.val}"
  expectEq (stF_1.hbm 0xDEAD0) (aHbm 0xDEAD0) "AllReduce mode=1 sentinel frame"
  let ka0 := OpLean.Examples.AllReduceKernel.mkKernarg aAPtr aBPtr aOutPtr 0 aScale aBias
  let st0_0 := abiInitWaveState 64 OpLean.Examples.AllReduceKernel.kernel.abi aHbm ka0 aWgX 0 0
  let some stF_0 := runCdna3Program OpLean.Examples.AllReduceKernel.compiled 2000 st0_0
    | throw (IO.userError "AllReduceKernel mode=0 runCdna3Program timed out")
  for l in List.finRange 64 do
    let memIdx := 4 * (aWgX * 64 + l.val)
    expectEq (stF_0.hbm (aOutPtr + memIdx)) (aHbm (aAPtr + memIdx) * aScale + aBias)
      s!"AllReduce mode=0 lane {l.val}"
  expectEq (stF_0.hbm 0xDEAD0) (aHbm 0xDEAD0) "AllReduce mode=0 sentinel frame"
  IO.println "[oplean_emit] self-test all_reduce (mode=1 and mode=0 across 64 lanes) ... ok"

  -- 5. AllReduceRdna3 (gfx1100 Wave32, 64-bit pointer arithmetic, mode=1 and mode=0)
  let arXPtr : BitVec 64 := 0x100001000#64
  let arYPtr : BitVec 64 := 0x100002000#64
  let arSPtr : BitVec 64 := 0x100003000#64
  let arOPtr : BitVec 64 := 0x100004000#64
  let arWgX : Nat := 1
  let arHbm : BitVec 64 → BitVec 32 := fun a => BitVec.ofNat 32 (((a.toNat / 4) % 23) + 1)
  let arKa1 := OpLean.Examples.AllReduceRdna3.mkKernarg arXPtr arYPtr arSPtr arOPtr 1#32 64#32
  let arSt0_1 := abiInitBvWaveState 32 OpLean.Examples.AllReduceRdna3.kernel.abi arHbm arKa1
    (BitVec.ofNat 32 arWgX) 0#32 0#32
  let some arStF_1 := runBvProgram OpLean.Examples.AllReduceRdna3.compiled 200 arSt0_1
    | throw (IO.userError "AllReduceRdna3 mode=1 runBvProgram timed out")
  for l in List.finRange 32 do
    let byteOff := BitVec.ofNat 64 (4 * (arWgX * 32 + l.val))
    let expVal := (arHbm (arXPtr + byteOff) + arHbm (arYPtr + byteOff)) * arHbm (arSPtr + byteOff)
    expectEq (arStF_1.hbm (arOPtr + byteOff)).toNat expVal.toNat s!"AllReduceRdna3 mode=1 lane {l.val}"
  expectEq (arStF_1.hbm 0x1000DEAD0#64).toNat (arHbm 0x1000DEAD0#64).toNat "AllReduceRdna3 mode=1 sentinel frame"
  let arKa0 := OpLean.Examples.AllReduceRdna3.mkKernarg arXPtr arYPtr arSPtr arOPtr 0#32 64#32
  let arSt0_0 := abiInitBvWaveState 32 OpLean.Examples.AllReduceRdna3.kernel.abi arHbm arKa0
    (BitVec.ofNat 32 arWgX) 0#32 0#32
  let some arStF_0 := runBvProgram OpLean.Examples.AllReduceRdna3.compiled 200 arSt0_0
    | throw (IO.userError "AllReduceRdna3 mode=0 runBvProgram timed out")
  for l in List.finRange 32 do
    let byteOff := BitVec.ofNat 64 (4 * (arWgX * 32 + l.val))
    let expVal := arHbm (arXPtr + byteOff) + arHbm (arYPtr + byteOff)
    expectEq (arStF_0.hbm (arOPtr + byteOff)).toNat expVal.toNat s!"AllReduceRdna3 mode=0 lane {l.val}"
  expectEq (arStF_0.hbm 0x1000DEAD0#64).toNat (arHbm 0x1000DEAD0#64).toNat "AllReduceRdna3 mode=0 sentinel frame"
  IO.println "[oplean_emit] self-test all_reduce_rdna3 (mode=1 and mode=0 across 32 lanes) ... ok"

  -- 6. SwizzledTransposeRdna3 (gfx1100 Wave32, 32x32 XOR-swizzled tile at wgX=1, wgY=0 of 64x64)
  let trRInPtr : BitVec 64 := 0x200001000#64
  let trROutPtr : BitVec 64 := 0x200020000#64
  let trRM := 64
  let trRN := 64
  let trRWgX := 1
  let trRWgY := 0
  let trRHbm : BitVec 64 → BitVec 32 := fun a => BitVec.ofNat 32 (((a.toNat / 4) % 997) + 3)
  let trRKa := OpLean.Examples.SwizzledTransposeRdna3.mkKernarg trRInPtr trROutPtr
    (BitVec.ofNat 32 trRM) (BitVec.ofNat 32 trRN)
  let trRSt0 := abiInitBvWaveState 32 OpLean.Examples.SwizzledTransposeRdna3.kernel.abi trRHbm trRKa
    (BitVec.ofNat 32 trRWgX) (BitVec.ofNat 32 trRWgY) 0#32
  let some trRStF := runBvProgram OpLean.Examples.SwizzledTransposeRdna3.compiled 5000 trRSt0
    | throw (IO.userError "SwizzledTransposeRdna3 runBvProgram timed out")
  for r in List.range 32 do
    for c in List.range 32 do
      let gr := trRWgY * 32 + r
      let gc := trRWgX * 32 + c
      expectEq
        (trRStF.hbm (trROutPtr + BitVec.ofNat 64 (4 * (gc * trRM + gr)))).toNat
        (trRHbm (trRInPtr + BitVec.ofNat 64 (4 * (gr * trRN + gc)))).toNat
        s!"SwizzledTransposeRdna3 ({r},{c})"
  expectEq (trRStF.hbm 0x2000DEAD0#64).toNat (trRHbm 0x2000DEAD0#64).toNat "SwizzledTransposeRdna3 sentinel frame"
  IO.println "[oplean_emit] self-test swizzled_transpose_rdna3 (32x32=1024 dwords) ... ok"

  -- 7. WmmaGemmRdna3 (gfx1100 Wave32, 16x16x16 IEEE-754 BF16->FP32 WMMA)
  let wAPtr : BitVec 64 := 0x300001000#64
  let wBPtr : BitVec 64 := 0x300002000#64
  let wDPtr : BitVec 64 := 0x300003000#64
  let wA (r k : Nat) : Nat := (r + k) % 7 + 1
  let wB (k c : Nat) : Nat := (2 * k + c) % 5 + 1
  let wHbm : BitVec 64 → BitVec 32 := fun a =>
    let an := a.toNat
    if wAPtr.toNat ≤ an && an < wAPtr.toNat + 512 && (an - wAPtr.toNat) % 4 == 0 then
      let idx := (an - wAPtr.toNat) / 4
      let r := idx / 8
      let p := idx % 8
      packBf16Pair (natToBf16Bits (wA r (2 * p))) (natToBf16Bits (wA r (2 * p + 1)))
    else if wBPtr.toNat ≤ an && an < wBPtr.toNat + 512 && (an - wBPtr.toNat) % 4 == 0 then
      let idx := (an - wBPtr.toNat) / 4
      let c := idx / 8
      let p := idx % 8
      packBf16Pair (natToBf16Bits (wB (2 * p) c)) (natToBf16Bits (wB (2 * p + 1) c))
    else
      BitVec.ofNat 32 (((an / 4) % 31) + 1)
  let wKa := OpLean.Examples.WmmaGemmRdna3.mkKernarg wAPtr wBPtr wDPtr
  let wSt0 := abiInitBvWaveState 32 OpLean.Examples.WmmaGemmRdna3.kernel.abi wHbm wKa 0#32 0#32 0#32
  let some wStF := runBvProgram OpLean.Examples.WmmaGemmRdna3.compiled 200 wSt0
    | throw (IO.userError "WmmaGemmRdna3 runBvProgram timed out")
  for r in List.range 16 do
    for c in List.range 16 do
      let expSum := (List.range 16).foldl (fun acc k => acc + wA r k * wB k c) 0
      expectEq
        (wStF.hbm (wDPtr + BitVec.ofNat 64 (4 * (r * 16 + c)))).toNat
        (natToF32Bits expSum).toNat
        s!"WmmaGemmRdna3 ({r},{c})"
  expectEq (wStF.hbm 0x3000DEAD0#64).toNat (wHbm 0x3000DEAD0#64).toNat "WmmaGemmRdna3 sentinel frame"
  IO.println "[oplean_emit] self-test wmma_gemm_rdna3 (16x16x16 BF16->FP32 WMMA=256 elems) ... ok"

  -- 8. TiledWmmaGemmRdna3: multi-CTA double-buffered Wave32 GEMM on M=32, N=32, K=64 (k_loop=1) at CTA (ti=1, tj=1)
  let tAPtr : BitVec 64 := 0x400000000#64
  let tBPtr : BitVec 64 := 0x500000000#64
  let tCPtr : BitVec 64 := 0x600000000#64
  let tA (r k : Nat) : Nat := ((r * 5 + k * 3) % 7) + 1
  let tB (k c : Nat) : Nat := ((k * 2 + c * 7) % 5) + 1
  let tHbm (a : BitVec 64) : BitVec 32 :=
    let an := a.toNat
    if tAPtr.toNat ≤ an && an < tAPtr.toNat + 4096 && (an - tAPtr.toNat) % 4 == 0 then
      let idx := (an - tAPtr.toNat) / 4
      let r := idx / 32
      let p := idx % 32
      packBf16Pair (natToBf16Bits (tA r (2 * p))) (natToBf16Bits (tA r (2 * p + 1)))
    else if tBPtr.toNat ≤ an && an < tBPtr.toNat + 4096 && (an - tBPtr.toNat) % 4 == 0 then
      let idx := (an - tBPtr.toNat) / 4
      let c := idx / 32
      let p := idx % 32
      packBf16Pair (natToBf16Bits (tB (2 * p) c)) (natToBf16Bits (tB (2 * p + 1) c))
    else
      BitVec.ofNat 32 (((an / 4) % 31) + 1)
  let tKa := OpLean.Examples.TiledWmmaGemmRdna3.mkKernarg tAPtr tBPtr tCPtr 32#32 32#32 64#32 1#32
  let tSt0 := abiInitBvWaveState 32 OpLean.Examples.TiledWmmaGemmRdna3.kernel.abi tHbm tKa 1#32 1#32 0#32
  let some tStF := runBvProgram OpLean.Examples.TiledWmmaGemmRdna3.compiled 2000 tSt0
    | throw (IO.userError "TiledWmmaGemmRdna3 runBvProgram timed out")
  let some tOptStF := runBvFallthroughProgram OpLean.Examples.TiledWmmaGemmRdna3.verified.compiledOptimized 2000 tSt0
    | throw (IO.userError "TiledWmmaGemmRdna3 runBvFallthroughProgram timed out")
  for r in List.range 16 do
    for c in List.range 16 do
      let row := 16 + r
      let col := 16 + c
      let expSum := (List.range 64).foldl (fun acc k => acc + tA row k * tB k col) 0
      let cellAddr := tCPtr + BitVec.ofNat 64 (4 * (row * 32 + col))
      let expBits := (natToF32Bits expSum).toNat
      expectEq (tStF.hbm cellAddr).toNat expBits s!"TiledWmmaGemmRdna3 ({row},{col})"
      expectEq (tOptStF.hbm cellAddr).toNat expBits s!"TiledWmmaGemmRdna3 fallthrough-elided ({row},{col})"
  expectEq (tStF.hbm tCPtr).toNat (tHbm tCPtr).toNat "TiledWmmaGemmRdna3 untouched CTA (0,0) frame"
  expectEq (tStF.hbm 0x8000DEAD0#64).toNat (tHbm 0x8000DEAD0#64).toNat "TiledWmmaGemmRdna3 sentinel frame"
  expectEq (tOptStF.hbm 0x8000DEAD0#64).toNat (tHbm 0x8000DEAD0#64).toNat "TiledWmmaGemmRdna3 fallthrough sentinel frame"
  IO.println "[oplean_emit] self-test tiled_wmma_gemm_rdna3 (32x32x64 multi-CTA ping_pong BF16->FP32 CTA (1,1)=256 elems, raw+fallthrough) ... ok"

  -- 9. IndustrialWmmaGemmRdna3: 8-wave workgroup 128x128x32 (k_loop=0), forward [0..7] vs reverse [7..0] schedule confluence
  let iAPtr : BitVec 64 := 0x500000000#64
  let iBPtr : BitVec 64 := 0x600000000#64
  let iCPtr : BitVec 64 := 0x700000000#64
  let iA (r k : Nat) : Nat := ((r * 3 + k * 5) % 5) + 1
  let iB (k c : Nat) : Nat := ((k * 7 + c * 3) % 3) + 1
  let iHbm (a : BitVec 64) : BitVec 32 :=
    let an := a.toNat
    if iAPtr.toNat ≤ an && an < iAPtr.toNat + 8192 && (an - iAPtr.toNat) % 4 == 0 then
      let idx := (an - iAPtr.toNat) / 4
      let r := idx / 16
      let p := idx % 16
      packBf16Pair (natToBf16Bits (iA r (2 * p))) (natToBf16Bits (iA r (2 * p + 1)))
    else if iBPtr.toNat ≤ an && an < iBPtr.toNat + 8192 && (an - iBPtr.toNat) % 4 == 0 then
      let idx := (an - iBPtr.toNat) / 4
      let c := idx / 16
      let p := idx % 16
      packBf16Pair (natToBf16Bits (iB (2 * p) c)) (natToBf16Bits (iB (2 * p + 1) c))
    else
      BitVec.ofNat 32 (((an / 4) % 31) + 1)
  let iKa := OpLean.Examples.IndustrialWmmaGemmRdna3.mkKernarg iAPtr iBPtr iCPtr 128#32 128#32 32#32 0#32
  let iSt0 := abiInitBvWorkgroupState 8 32 OpLean.Examples.IndustrialWmmaGemmRdna3.kernel.abi iHbm iKa 0#32 0#32 0#32
  let some iStFwd := runBvWorkgroupProgram OpLean.Examples.IndustrialWmmaGemmRdna3.compiled 2000 (List.finRange 8) iSt0
    | throw (IO.userError "IndustrialWmmaGemmRdna3 forward schedule timed out")
  let some iStRev := runBvWorkgroupProgram OpLean.Examples.IndustrialWmmaGemmRdna3.compiled 2000 (List.finRange 8).reverse iSt0
    | throw (IO.userError "IndustrialWmmaGemmRdna3 reverse schedule timed out")
  let some iStOpt := runBvWgFallthroughProgram OpLean.Examples.IndustrialWmmaGemmRdna3.verified.compiledOptimized 2000 (List.finRange 8) iSt0
    | throw (IO.userError "IndustrialWmmaGemmRdna3 fallthrough execution timed out")
  for w in List.finRange 8 do
    for ms in List.finRange 2 do
      for ns in List.finRange 4 do
        let row := (w.val / 2) * 32 + ms.val * 16 + (w.val * 3 + ms.val * 5 + ns.val * 7) % 16
        let col := (w.val % 2) * 64 + ns.val * 16 + (w.val * 7 + ms.val * 3 + ns.val * 5) % 16
        let expSum := (List.range 32).foldl (fun acc k => acc + iA row k * iB k col) 0
        let cellAddr := iCPtr + BitVec.ofNat 64 (4 * (row * 128 + col))
        let expBits := (natToF32Bits expSum).toNat
        let gotFwd := (iStFwd.hbm cellAddr).toNat
        let gotRev := (iStRev.hbm cellAddr).toNat
        let gotOpt := (iStOpt.hbm cellAddr).toNat
        expectEq gotFwd expBits s!"IndustrialWmmaGemmRdna3 fwd ({row},{col})"
        expectEq gotRev expBits s!"IndustrialWmmaGemmRdna3 rev ({row},{col})"
        expectEq gotOpt expBits s!"IndustrialWmmaGemmRdna3 opt ({row},{col})"
        expectEq gotFwd gotRev s!"IndustrialWmmaGemmRdna3 fwd==rev ({row},{col})"
  expectEq (iStFwd.hbm 0x8000DEAD0#64).toNat (iHbm 0x8000DEAD0#64).toNat "IndustrialWmmaGemmRdna3 fwd sentinel frame"
  expectEq (iStRev.hbm 0x8000DEAD0#64).toNat (iHbm 0x8000DEAD0#64).toNat "IndustrialWmmaGemmRdna3 rev sentinel frame"
  expectEq (iStOpt.hbm 0x8000DEAD0#64).toNat (iHbm 0x8000DEAD0#64).toNat "IndustrialWmmaGemmRdna3 opt sentinel frame"
  IO.println "[oplean_emit] self-test industrial_wmma_gemm_rdna3 (128x128x32 8-wave fwd+rev+fallthrough confluence, 64 sub-tile reps) ... ok"

  -- 10. SwizzledTransposeMultiWaveRdna3: 4-wave workgroup 64x64 XOR-swizzled transpose on M=128,N=128 CTA (1,0)
  let t2InPtr : BitVec 64 := 0x800000000#64
  let t2OutPtr : BitVec 64 := 0x900000000#64
  let t2Bm := 2
  let t2Bn := 2
  let t2Ti := 1
  let t2Tj := 0
  let t2Hbm (a : BitVec 64) : BitVec 32 := BitVec.ofNat 32 (((a.toNat / 4) * 1315423911 + 17) % 1000003 + 1)
  let t2Ka := OpLean.Examples.SwizzledTransposeMultiWaveRdna3.mkKernarg t2InPtr t2OutPtr 128#32 128#32
  let t2St0 := abiInitBvWorkgroupState 4 32 OpLean.Examples.SwizzledTransposeMultiWaveRdna3.kernel.abi t2Hbm t2Ka
    (BitVec.ofNat 32 t2Tj) (BitVec.ofNat 32 t2Ti) 0#32
  let some t2StFwd := runBvWorkgroupProgram OpLean.Examples.SwizzledTransposeMultiWaveRdna3.compiled 4000 (List.finRange 4) t2St0
    | throw (IO.userError "SwizzledTransposeMultiWaveRdna3 forward schedule timed out")
  let some t2StRev := runBvWorkgroupProgram OpLean.Examples.SwizzledTransposeMultiWaveRdna3.compiled 4000 (List.finRange 4).reverse t2St0
    | throw (IO.userError "SwizzledTransposeMultiWaveRdna3 reverse schedule timed out")
  let some t2StOpt := runBvWgFallthroughProgram OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified.compiledOptimized 4000 (List.finRange 4) t2St0
    | throw (IO.userError "SwizzledTransposeMultiWaveRdna3 fallthrough execution timed out")
  let coords : List (Nat × Nat) :=
    [(0, 0), (0, 63), (63, 0), (63, 63)] ++ (List.range 64).map (fun r => (r, (r * 13 + 7) % 64))
  for (r, c) in coords do
    let outA := OpLean.Examples.SwizzledTransposeMultiWaveRdna3.outCellAddr64 t2OutPtr t2Bm t2Ti t2Tj c r
    let inA := OpLean.Examples.SwizzledTransposeMultiWaveRdna3.inCellAddr64 t2InPtr t2Bn t2Ti t2Tj r c
    let exp := (t2Hbm inA).toNat
    expectEq (t2StFwd.hbm outA).toNat exp s!"SwizzledTransposeMultiWaveRdna3 fwd ({r},{c})"
    expectEq (t2StRev.hbm outA).toNat exp s!"SwizzledTransposeMultiWaveRdna3 rev ({r},{c})"
    expectEq (t2StOpt.hbm outA).toNat exp s!"SwizzledTransposeMultiWaveRdna3 opt ({r},{c})"
  expectEq (t2StFwd.hbm 0x8000DEAD0#64).toNat (t2Hbm 0x8000DEAD0#64).toNat "SwizzledTransposeMultiWaveRdna3 fwd sentinel frame"
  expectEq (t2StRev.hbm 0x8000DEAD0#64).toNat (t2Hbm 0x8000DEAD0#64).toNat "SwizzledTransposeMultiWaveRdna3 rev sentinel frame"
  expectEq (t2StOpt.hbm 0x8000DEAD0#64).toNat (t2Hbm 0x8000DEAD0#64).toNat "SwizzledTransposeMultiWaveRdna3 opt sentinel frame"
  IO.println "[oplean_emit] self-test swizzled_transpose_64_rdna3 (64x64 4-wave fwd+rev+fallthrough confluence, 68 rep cells) ... ok"

  -- 11. FusedFmaReduceRdna3: 4-wave fused FMA + 128-lane butterfly reduction (mode=1 reduce & mode=0 elementwise)
  let fAPtr : BitVec 64 := 0xA00000000#64
  let fBPtr : BitVec 64 := 0xB00000000#64
  let fCPtr : BitVec 64 := 0xC00000000#64
  let fOutPtr : BitVec 64 := 0xD00000000#64
  let fG := 4
  let fWgX := 1
  let fA (j : Nat) : Nat := (j % 4) + 1
  let fB (j : Nat) : Nat := ((j * 3) % 3) + 1
  let fC (j : Nat) : Nat := ((j * 5) % 4) + 1
  let fHbm (a : BitVec 64) : BitVec 32 :=
    let an := a.toNat
    let offBase := 4 * (fWgX * 128)
    if fAPtr.toNat + offBase ≤ an && an < fAPtr.toNat + offBase + 512 && (an - (fAPtr.toNat + offBase)) % 4 == 0 then
      natToF32Bits (fA ((an - (fAPtr.toNat + offBase)) / 4))
    else if fBPtr.toNat + offBase ≤ an && an < fBPtr.toNat + offBase + 512 && (an - (fBPtr.toNat + offBase)) % 4 == 0 then
      natToF32Bits (fB ((an - (fBPtr.toNat + offBase)) / 4))
    else if fCPtr.toNat + offBase ≤ an && an < fCPtr.toNat + offBase + 512 && (an - (fCPtr.toNat + offBase)) % 4 == 0 then
      natToF32Bits (fC ((an - (fCPtr.toNat + offBase)) / 4))
    else
      BitVec.ofNat 32 (((an / 4) % 29) + 1)
  let fTotalSum := (List.range 128).foldl (fun acc j => acc + (fA j * fB j + fC j)) 0
  let fKa1 := OpLean.Examples.FusedFmaReduceRdna3.mkKernarg fAPtr fBPtr fCPtr fOutPtr 1#32 (BitVec.ofNat 32 fG)
  let fSt0M1 := abiInitBvWorkgroupState 4 32 OpLean.Examples.FusedFmaReduceRdna3.kernel.abi fHbm fKa1 (BitVec.ofNat 32 fWgX) 0#32 0#32
  let some fStFwd1 := runBvWorkgroupProgram OpLean.Examples.FusedFmaReduceRdna3.compiled 4000 (List.finRange 4) fSt0M1
    | throw (IO.userError "FusedFmaReduceRdna3 mode=1 forward schedule timed out")
  let some fStRev1 := runBvWorkgroupProgram OpLean.Examples.FusedFmaReduceRdna3.compiled 4000 (List.finRange 4).reverse fSt0M1
    | throw (IO.userError "FusedFmaReduceRdna3 mode=1 reverse schedule timed out")
  let some fStOpt1 := runBvWgFallthroughProgram OpLean.Examples.FusedFmaReduceRdna3.verified.compiledOptimized 4000 (List.finRange 4) fSt0M1
    | throw (IO.userError "FusedFmaReduceRdna3 mode=1 fallthrough execution timed out")
  let fExpSumBits := (natToF32Bits fTotalSum).toNat
  for w in List.range 4 do
    for l in [0, 7, 16, 31] do
      let t := w * 32 + l
      let cellAddr := OpLean.Examples.FusedFmaReduceRdna3.elemAddr64 fOutPtr fWgX t
      expectEq (fStFwd1.hbm cellAddr).toNat fExpSumBits s!"FusedFmaReduceRdna3 mode=1 fwd ({t})"
      expectEq (fStRev1.hbm cellAddr).toNat fExpSumBits s!"FusedFmaReduceRdna3 mode=1 rev ({t})"
      expectEq (fStOpt1.hbm cellAddr).toNat fExpSumBits s!"FusedFmaReduceRdna3 mode=1 opt ({t})"
  expectEq (fStFwd1.hbm 0x8000DEAD0#64).toNat (fHbm 0x8000DEAD0#64).toNat "FusedFmaReduceRdna3 mode=1 fwd sentinel frame"
  expectEq (fStRev1.hbm 0x8000DEAD0#64).toNat (fHbm 0x8000DEAD0#64).toNat "FusedFmaReduceRdna3 mode=1 rev sentinel frame"
  expectEq (fStOpt1.hbm 0x8000DEAD0#64).toNat (fHbm 0x8000DEAD0#64).toNat "FusedFmaReduceRdna3 mode=1 opt sentinel frame"
  let fKa0 := OpLean.Examples.FusedFmaReduceRdna3.mkKernarg fAPtr fBPtr fCPtr fOutPtr 0#32 (BitVec.ofNat 32 fG)
  let fSt0M0 := abiInitBvWorkgroupState 4 32 OpLean.Examples.FusedFmaReduceRdna3.kernel.abi fHbm fKa0 (BitVec.ofNat 32 fWgX) 0#32 0#32
  let some fStFwd0 := runBvWorkgroupProgram OpLean.Examples.FusedFmaReduceRdna3.compiled 2000 (List.finRange 4) fSt0M0
    | throw (IO.userError "FusedFmaReduceRdna3 mode=0 forward schedule timed out")
  let some fStOpt0 := runBvWgFallthroughProgram OpLean.Examples.FusedFmaReduceRdna3.verified.compiledOptimized 2000 (List.finRange 4) fSt0M0
    | throw (IO.userError "FusedFmaReduceRdna3 mode=0 fallthrough execution timed out")
  for t in List.range 128 do
    let cellAddr := OpLean.Examples.FusedFmaReduceRdna3.elemAddr64 fOutPtr fWgX t
    let expElemBits := (natToF32Bits (fA t * fB t + fC t)).toNat
    expectEq (fStFwd0.hbm cellAddr).toNat expElemBits s!"FusedFmaReduceRdna3 mode=0 fwd ({t})"
    expectEq (fStOpt0.hbm cellAddr).toNat expElemBits s!"FusedFmaReduceRdna3 mode=0 opt ({t})"
  expectEq (fStFwd0.hbm 0x8000DEAD0#64).toNat (fHbm 0x8000DEAD0#64).toNat "FusedFmaReduceRdna3 mode=0 fwd sentinel frame"
  expectEq (fStOpt0.hbm 0x8000DEAD0#64).toNat (fHbm 0x8000DEAD0#64).toNat "FusedFmaReduceRdna3 mode=0 opt sentinel frame"
  IO.println "[oplean_emit] self-test fused_fma_reduce_rdna3 (4-wave FMA+butterfly mode=1 16 rep lanes + mode=0 128 lanes, fwd+rev+fallthrough) ... ok"

private def printUsage : IO Unit := do
  IO.println "OpLean Proof-Gated Verified AMDGPU .co Binary Emitter"
  IO.println ""
  IO.println "Usage:"
  IO.println "  oplean_emit --list"
  IO.println "  oplean_emit --self-test"
  IO.println "  oplean_emit --all [--out DIR] [--manifest FILE] [--isa FILE]"
  IO.println "  oplean_emit <kernel_name> [--out FILE] [--manifest FILE] [--isa FILE]"

private def parseEmitArgs (args : List String) :
    Except String (Bool × Bool × Bool × Option String × Option String × Option String × Option String) := do
  let mut listFlag := false
  let mut allFlag := false
  let mut selfTestFlag := false
  let mut outOpt : Option String := none
  let mut isaOpt : Option String := none
  let mut manifestOpt : Option String := none
  let mut nameOpt : Option String := none
  let mut cur := args
  while !cur.isEmpty do
    let a := cur.head!
    cur := cur.tail!
    if a == "--list" then
      listFlag := true
    else if a == "--all" then
      allFlag := true
    else if a == "--self-test" then
      selfTestFlag := true
    else if a == "--out" then
      match cur with
      | [] => throw "Missing value for --out"
      | v :: rest => outOpt := some v; cur := rest
    else if a == "--isa" then
      match cur with
      | [] => throw "Missing value for --isa"
      | v :: rest => isaOpt := some v; cur := rest
    else if a == "--manifest" then
      match cur with
      | [] => throw "Missing value for --manifest"
      | v :: rest => manifestOpt := some v; cur := rest
    else if let some (_, v) := splitOnce? a "=" then
      if a.startsWith "--out=" then outOpt := some v
      else if a.startsWith "--isa=" then isaOpt := some v
      else if a.startsWith "--manifest=" then manifestOpt := some v
      else throw s!"Unknown flag: {a}"
    else if a.startsWith "-" then
      throw s!"Unknown flag: {a}"
    else if nameOpt.isNone then
      nameOpt := some a
    else
      throw s!"Unexpected positional argument: {a}"
  return (listFlag, allFlag, selfTestFlag, outOpt, isaOpt, manifestOpt, nameOpt)

private def printReport (slug : String) (vk : VerifiedKernel) (rep : CoEmitReport) : IO Unit := do
  let decPct := formatFixed (rep.decodeRate * 100.0) 2
  IO.println s!"[oplean_emit] VERIFIED & EMITTED: {slug} ({rep.kernelName}) -> {rep.outPath}"
  IO.println s!"  arch={rep.arch}, bytes={rep.bytesWritten}, instrs={rep.emittedInstrs} (decoded={rep.decodedInstrs}, decode={decPct}%, mnemonics_match={rep.mnemonicsMatch}, vendor_bytes_match={rep.vendorBytesMatch})"
  IO.println s!"  vgpr={rep.vgprCount}, agpr={rep.agprCount}, sgpr={rep.sgprCount}, lds={rep.ldsBytes}B, scratch={rep.scratchBytes}B, min_waves={vk.minWaves}"
  IO.println s!"  kernarg={rep.kernargBytes}B (args={rep.kernargArgCount}), rsrc2=0x{toHex rep.rsrc2}, props=0x{toHex rep.kernelCodeProperties}"
  IO.println s!"  proof=CfgSafe+CfgRegSafe+{hazardProofLabel vk}+ABIValid+ZeroSpill+LdsFit+CostBound+Spec"

private def mkManifestEntry (slug : String) (vk : VerifiedKernel) (rep : CoEmitReport) :
    IO Lean.Json := do
  let coBytes ← IO.FS.readBinFile rep.outPath
  let coSha := sha256Hex coBytes
  -- hash of the 64 descriptor bytes actually written to `.rodata` (with the real entry offset)
  let kdSha := sha256Hex (ByteArray.mk rep.kdBytes)
  let rawInstrs : Nat := vk.compiled.blocks.foldl (fun acc b => acc + b.instrs.length) 0
  return Lean.Json.mkObj [
    ("slug", Lean.Json.str slug),
    ("kernel_name", Lean.Json.str rep.kernelName),
    ("arch", Lean.Json.str rep.arch),
    ("out_path", Lean.Json.str rep.outPath.toString),
    ("co_bytes", Lean.Json.num rep.bytesWritten),
    ("co_sha256", Lean.Json.str coSha),
    ("kd_sha256", Lean.Json.str kdSha),
    ("raw_instrs", Lean.Json.num rawInstrs),
    ("opt_instrs", Lean.Json.num rep.emittedInstrs),
    ("decoded_instrs", Lean.Json.num rep.decodedInstrs),
    ("decode_rate", OpLeanTool.jsonFloat rep.decodeRate),
    ("mnemonics_match", Lean.Json.bool rep.mnemonicsMatch),
    ("vendor_bytes_match", Lean.Json.bool rep.vendorBytesMatch),
    ("vgpr", Lean.Json.num rep.vgprCount),
    ("agpr", Lean.Json.num rep.agprCount),
    ("sgpr", Lean.Json.num rep.sgprCount),
    ("lds_bytes", Lean.Json.num rep.ldsBytes),
    ("scratch_bytes", Lean.Json.num rep.scratchBytes),
    ("min_waves", Lean.Json.num vk.minWaves),
    ("kernarg_bytes", Lean.Json.num rep.kernargBytes),
    ("kernarg_args", Lean.Json.num rep.kernargArgCount),
    ("rsrc2", Lean.Json.str s!"0x{toHex rep.rsrc2}"),
    ("kernel_code_properties", Lean.Json.str s!"0x{toHex rep.kernelCodeProperties}"),
    ("proofs", Lean.Json.arr #[
      Lean.Json.str "CfgSafe",
      Lean.Json.str "CfgRegSafe",
      Lean.Json.str (hazardProofLabel vk),
      Lean.Json.str "ABIValid",
      Lean.Json.str "ZeroSpill",
      Lean.Json.str "LdsFit",
      Lean.Json.str "CostBound",
      Lean.Json.str "Spec"
    ])
  ]

private def writeManifest (mPath : System.FilePath) (entries : Array Lean.Json) : IO Unit := do
  if let some p := mPath.parent then
    IO.FS.createDirAll p
  let doc := Lean.Json.mkObj [
    ("schema_version", Lean.Json.num 1),
    ("kernel_count", Lean.Json.num entries.size),
    ("kernels", Lean.Json.arr entries)
  ]
  IO.FS.writeFile mPath (doc.pretty ++ "\n")
  IO.println s!"[oplean_emit] MANIFEST: wrote {entries.size} certified entries -> {mPath}"

end OpLean.EmitVerified

def main (args : List String) : IO UInt32 := do
  if args.isEmpty || args.contains "--help" || args.contains "-h" then
    OpLean.EmitVerified.printUsage
    return if args.isEmpty then 2 else 0
  let (listFlag, allFlag, selfTestFlag, outOpt, isaOpt, manifestOpt, nameOpt) ←
    match OpLean.EmitVerified.parseEmitArgs args with
    | .ok x => pure x
    | .error e =>
        (← IO.getStderr).putStrLn s!"[oplean_emit] ERROR: {e}"
        return 2
  if selfTestFlag then
    OpLean.EmitVerified.runSelfTests
    return 0
  if listFlag then
    for (slug, vk) in OpLean.EmitVerified.verifiedCatalog do
      IO.println s!"{slug}\t{vk.kernel.name}\tvgpr={vk.kernel.vgprCount}\tagpr={vk.kernel.agprCount}\tsgpr={vk.kernel.sgprCount}\tlds={vk.kernel.ldsBytes}B\tkargs={vk.kernel.abi.args.length}\tmin_waves={vk.minWaves}"
    return 0
  let repoRoot ← OpLeanTool.discoverRepoRoot
  let isaFor (vk : OpLean.Lang.VerifiedKernel) : System.FilePath :=
    match isaOpt with
    | some p => System.FilePath.mk p
    | none =>
        if vk.kernel.arch == "gfx1100" then
          repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
        else
          repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  if allFlag then
    let outDir := System.FilePath.mk (outOpt.getD "/tmp/oplean_verified_co")
    let mut entries : Array Lean.Json := #[]
    for (slug, vk) in OpLean.EmitVerified.verifiedCatalog do
      let outPath := outDir / s!"{slug}_verified.co"
      let rep ← OpLean.EmitVerified.emitVerifiedKernel vk (isaFor vk) outPath
      OpLean.EmitVerified.printReport slug vk rep
      if manifestOpt.isSome then
        entries := entries.push (← OpLean.EmitVerified.mkManifestEntry slug vk rep)
    if let some mp := manifestOpt then
      OpLean.EmitVerified.writeManifest (System.FilePath.mk mp) entries
    return 0
  match nameOpt with
  | none =>
      (← IO.getStderr).putStrLn "[oplean_emit] ERROR: specify --list, --self-test, --all, or <kernel_name>"
      OpLean.EmitVerified.printUsage
      return 2
  | some targetName =>
      let found? := OpLean.EmitVerified.verifiedCatalog.find? fun (slug, vk) =>
        slug == targetName || vk.kernel.name == targetName
      match found? with
      | none =>
          let avail := String.intercalate ", " (OpLean.EmitVerified.verifiedCatalog.map (·.1))
          (← IO.getStderr).putStrLn s!"[oplean_emit] ERROR: unknown verified kernel '{targetName}'. Available: {avail}"
          return 2
      | some (slug, vk) =>
          let defaultOut := System.FilePath.mk s!"/tmp/oplean_verified_co/{slug}_verified.co"
          let outPath := System.FilePath.mk (outOpt.getD defaultOut.toString)
          let rep ← OpLean.EmitVerified.emitVerifiedKernel vk (isaFor vk) outPath
          OpLean.EmitVerified.printReport slug vk rep
          if let some mp := manifestOpt then
            let entry ← OpLean.EmitVerified.mkManifestEntry slug vk rep
            OpLean.EmitVerified.writeManifest (System.FilePath.mk mp) #[entry]
          return 0
