/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import OpLean.AMDGPU.Rdna3DecodeCore
import OpLean.AMDGPU.EncodeSound
import OpLean.AMDGPU.EncodeCheck
import OpLean.AMDGPU.ElfDescriptorSound
import OpLean.AMDGPU.ElfCoSound
import OpLean.Lang.CompileCore
import OpLeanTool.AmdgpuCoDecoder

/-!
# Official-XML AMD CDNA3 (`gfx942`) Machine Code & AMDHSA ELF64 `.co` Binary Emitter

Pure Lean 4 encoder and ELF64 code-object linker that compiles `OpLean.Lang.Cdna3Program`
using AMD's official GPUOpen CDNA3 ISA XML specification (`cdna3_isa_table.json`),
and performs mandatory round-trip verification via `AmdgpuCoDecoder.decodeAmdgpuCo`.
-/

namespace OpLeanTool

open OpLean.AMDGPU
open OpLean.Lang

-- ---------------------------------------------------------------------------
-- ByteArray Little-Endian / Big-Endian Writers & Padding
-- ---------------------------------------------------------------------------

private def pushU8 (bs : ByteArray) (v : Nat) : ByteArray :=
  bs.push (UInt8.ofNat (v &&& 0xFF))

private def pushU16LE (bs : ByteArray) (v : Nat) : ByteArray :=
  (bs.push (UInt8.ofNat (v &&& 0xFF))).push (UInt8.ofNat ((v >>> 8) &&& 0xFF))

private def pushU32LE (bs : ByteArray) (v : Nat) : ByteArray :=
  let b0 := UInt8.ofNat (v &&& 0xFF)
  let b1 := UInt8.ofNat ((v >>> 8) &&& 0xFF)
  let b2 := UInt8.ofNat ((v >>> 16) &&& 0xFF)
  let b3 := UInt8.ofNat ((v >>> 24) &&& 0xFF)
  (((bs.push b0).push b1).push b2).push b3

private def pushU64LE (bs : ByteArray) (v : Nat) : ByteArray :=
  pushU32LE (pushU32LE bs (v &&& 0xFFFFFFFF)) ((v >>> 32) &&& 0xFFFFFFFF)

private def pushI64LE (bs : ByteArray) (v : Int) : ByteArray :=
  let u : Nat :=
    if v ≥ 0 then v.toNat
    else (1 <<< 64) - (-v).toNat
  pushU64LE bs u

private def pushZeros (bs : ByteArray) (n : Nat) : ByteArray := Id.run do
  let mut out := bs
  for _ in List.range n do
    out := out.push 0
  return out

private def alignByteArray (bs : ByteArray) (align : Nat) : ByteArray :=
  if align ≤ 1 then bs
  else
    let rem := bs.size % align
    if rem == 0 then bs else pushZeros bs (align - rem)

private def pushUIntBE (bs : ByteArray) (v len : Nat) : ByteArray := Id.run do
  let mut out := bs
  for i in List.range len do
    let sh := (len - 1 - i) * 8
    out := out.push (UInt8.ofNat ((v >>> sh) &&& 0xFF))
  return out

-- ---------------------------------------------------------------------------
-- MsgPack Encoder (exact dual of `AmdgpuCoDecoder.unpackMsgPack`)
-- ---------------------------------------------------------------------------

partial def packMsgPack (v : MsgPackVal) : ByteArray := Id.run do
  match v with
  | .nil => return ByteArray.mk #[0xC0]
  | .bool false => return ByteArray.mk #[0xC2]
  | .bool true => return ByteArray.mk #[0xC3]
  | .int iv =>
      if 0 ≤ iv && iv ≤ 127 then
        return ByteArray.mk #[UInt8.ofNat iv.toNat]
      else if -32 ≤ iv && iv < 0 then
        return ByteArray.mk #[UInt8.ofNat (256 - (-iv).toNat)]
      else if 0 ≤ iv && iv ≤ 0xFF then
        return pushU8 (ByteArray.mk #[0xCC]) iv.toNat
      else if 0 ≤ iv && iv ≤ 0xFFFF then
        return pushUIntBE (ByteArray.mk #[0xCD]) iv.toNat 2
      else if 0 ≤ iv && iv ≤ 0xFFFFFFFF then
        return pushUIntBE (ByteArray.mk #[0xCE]) iv.toNat 4
      else if 0 ≤ iv then
        return pushUIntBE (ByteArray.mk #[0xCF]) iv.toNat 8
      else
        let mag := (-iv).toNat
        if mag ≤ 128 then
          return pushU8 (ByteArray.mk #[0xD0]) (256 - mag)
        else if mag ≤ 32768 then
          return pushUIntBE (ByteArray.mk #[0xD1]) ((1 <<< 16) - mag) 2
        else if mag ≤ (1 <<< 31) then
          return pushUIntBE (ByteArray.mk #[0xD2]) ((1 <<< 32) - mag) 4
        else
          return pushUIntBE (ByteArray.mk #[0xD3]) ((1 <<< 64) - mag) 8
  | .str s =>
      let bytes := s.toUTF8
      let n := bytes.size
      let mut out := ByteArray.empty
      if n ≤ 31 then
        out := out.push (UInt8.ofNat (0xA0 ||| n))
      else if n ≤ 0xFF then
        out := pushU8 (ByteArray.mk #[0xD9]) n
      else if n ≤ 0xFFFF then
        out := pushUIntBE (ByteArray.mk #[0xDA]) n 2
      else
        out := pushUIntBE (ByteArray.mk #[0xDB]) n 4
      return out ++ bytes
  | .bin bytes =>
      let n := bytes.size
      let mut out := ByteArray.empty
      if n ≤ 0xFF then
        out := pushU8 (ByteArray.mk #[0xC4]) n
      else if n ≤ 0xFFFF then
        out := pushUIntBE (ByteArray.mk #[0xC5]) n 2
      else
        out := pushUIntBE (ByteArray.mk #[0xC6]) n 4
      return out ++ bytes
  | .arr items =>
      let n := items.size
      let mut out := ByteArray.empty
      if n ≤ 15 then
        out := out.push (UInt8.ofNat (0x90 ||| n))
      else if n ≤ 0xFFFF then
        out := pushUIntBE (ByteArray.mk #[0xDC]) n 2
      else
        out := pushUIntBE (ByteArray.mk #[0xDD]) n 4
      for it in items do
        out := out ++ packMsgPack it
      return out
  | .map pairs =>
      let n := pairs.size
      let mut out := ByteArray.empty
      if n ≤ 15 then
        out := out.push (UInt8.ofNat (0x80 ||| n))
      else if n ≤ 0xFFFF then
        out := pushUIntBE (ByteArray.mk #[0xDE]) n 2
      else
        out := pushUIntBE (ByteArray.mk #[0xDF]) n 4
      for (k, val) in pairs do
        out := out ++ packMsgPack k ++ packMsgPack val
      return out

-- ---------------------------------------------------------------------------
-- Official-XML CDNA3 Machine Instruction Encoder
-- ---------------------------------------------------------------------------

private def encodeSrc512 (r : GRegSpan) : Nat :=
  match r.kind with
  | .sgpr => r.base
  | .vgpr | .agpr => 256 + r.base

private def encodeValuSrc : GValuSrc → Nat
  | .reg r => encodeSrc512 r
  | .imm k => 128 + k

private def findSpecEncoding (dec : Cdna3XmlDecoder) (mnemonic : String) :
    Except String (SpecInstr × SpecInstrEnc × SpecEncoding) := do
  let some si := dec.instructions.get? mnemonic
    | throw s!"CDNA3 XML missing instruction mnemonic `{mnemonic}`"
  let some ie := si.encodings[0]?
    | throw s!"CDNA3 XML instruction `{mnemonic}` has no encodings"
  let some enc := dec.encMatchers.find? (·.name == ie.encodingName)
    | throw s!"CDNA3 XML missing encoding `{ie.encodingName}` for `{mnemonic}`"
  return (si, ie, enc)

private def setField (enc : SpecEncoding) (q : UInt64) (fname : String) (val : Nat) : UInt64 :=
  match enc.fields.get? fname with
  | some rngs => insertBitRanges q rngs val
  | none => q

def cdna3InstrByteSize (dec : Cdna3XmlDecoder) (arch : String) (ins : Cdna3Instr) :
    Except String Nat := do
  let (_, _, enc) ← findSpecEncoding dec (ins.mnemonicFor arch)
  return enc.bitCount / 8

def encodeCdna3Instr (dec : Cdna3XmlDecoder) (arch : String) (pc : Nat)
    (blockPc : Std.HashMap Nat Nat) (ins : Cdna3Instr) : Except String ByteArray := do
  let isGfx1100 := arch == "gfx1100"
  let (_, ie, enc) ← findSpecEncoding dec (ins.mnemonicFor arch)
  let baseId :=
    match enc.idsLo.find? (fun id => extractBitRanges (UInt64.ofNat id) enc.opRanges == ie.opcode) with
    | some id => id
    | none => enc.idsLo[0]?.getD 0
  let mut q : UInt64 := UInt64.ofNat baseId
  q := setField enc q "OP" ie.opcode
  match ins with
  | .bufferLoad _ vdata vaddr srsrc soffset =>
      q := setField enc q "OFFEN" 1
      q := setField enc q "IDXEN" 0
      q := setField enc q "VDATA" vdata.base
      q := setField enc q "VADDR" vaddr
      q := setField enc q "SRSRC" (srsrc >>> 2)
      q := setField enc q "SOFFSET" soffset
      q := setField enc q "ACC" (if vdata.kind == .agpr then 1 else 0)
  | .bufferLoadLds _ vaddr srsrc soffset _ =>
      q := setField enc q "OFFEN" 1
      q := setField enc q "IDXEN" 0
      q := setField enc q "LDS" 1
      q := setField enc q "VADDR" vaddr
      q := setField enc q "SRSRC" (srsrc >>> 2)
      q := setField enc q "SOFFSET" soffset
  | .bufferStore _ vdata vaddr srsrc soffset =>
      q := setField enc q "OFFEN" 1
      q := setField enc q "IDXEN" 0
      q := setField enc q "VDATA" vdata.base
      q := setField enc q "VADDR" vaddr
      q := setField enc q "SRSRC" (srsrc >>> 2)
      q := setField enc q "SOFFSET" soffset
      q := setField enc q "ACC" (if vdata.kind == .agpr then 1 else 0)
  | .globalLoad _ vdst vaddr saddr offset =>
      if isGfx1100 then
        q := setField enc q "SEG" 2
      q := setField enc q "SVE" 0
      q := setField enc q "OFFSET" (offset &&& 0x1FFF)
      q := setField enc q "ADDR" vaddr
      q := setField enc q "SADDR" saddr
      q := setField enc q "VDST" vdst.base
      q := setField enc q "ACC" (if vdst.kind == .agpr then 1 else 0)
  | .globalStore _ vsrc vaddr saddr offset =>
      if isGfx1100 then
        q := setField enc q "SEG" 2
      q := setField enc q "SVE" 0
      q := setField enc q "OFFSET" (offset &&& 0x1FFF)
      q := setField enc q "ADDR" vaddr
      q := setField enc q "DATA" vsrc.base
      q := setField enc q "SADDR" saddr
      q := setField enc q "ACC" (if vsrc.kind == .agpr then 1 else 0)
  | .sLoad _ sdst sbase offset =>
      q := setField enc q "SBASE" (sbase >>> 1)
      q := setField enc q "SDATA" sdst
      q := setField enc q "OFFSET" offset
      if isGfx1100 then
        q := setField enc q "SOFFSET" rdna3NullSgpr
      else
        q := setField enc q "IMM" 1
        q := setField enc q "SOFFSET_EN" 0
        q := setField enc q "SOFFSET" 0x7F
  | .dsRead _ vdst addr offset =>
      q := setField enc q "VDST" vdst.base
      q := setField enc q "ADDR" addr
      q := setField enc q "OFFSET0" (offset &&& 0xFF)
      q := setField enc q "OFFSET1" ((offset >>> 8) &&& 0xFF)
      q := setField enc q "ACC" (if vdst.kind == .agpr then 1 else 0)
  | .dsWrite _ addr src offset =>
      q := setField enc q "ADDR" addr
      q := setField enc q "DATA0" src.base
      q := setField enc q "OFFSET0" (offset &&& 0xFF)
      q := setField enc q "OFFSET1" ((offset >>> 8) &&& 0xFF)
      q := setField enc q "ACC" (if src.kind == .agpr then 1 else 0)
  | .dsSwizzle vdst addr offset =>
      q := setField enc q "VDST" vdst.base
      q := setField enc q "ADDR" addr
      q := setField enc q "OFFSET0" (offset &&& 0xFF)
      q := setField enc q "OFFSET1" ((offset >>> 8) &&& 0xFF)
      q := setField enc q "ACC" (if vdst.kind == .agpr then 1 else 0)
  | .vMfma _ vdst srcA srcB accSrc =>
      q := setField enc q "VDST" vdst.base
      q := setField enc q "SRC0" (encodeSrc512 srcA)
      q := setField enc q "SRC1" (encodeSrc512 srcB)
      q := setField enc q "SRC2" (encodeSrc512 accSrc)
      let accCd := if vdst.kind == .agpr then 1 else 0
      let accAb := (if srcA.kind == .agpr then 1 else 0) ||| (if srcB.kind == .agpr then 2 else 0)
      q := setField enc q "ACC_CD" accCd
      q := setField enc q "ACC" accAb
  | .vWmma _ vdst srcA srcB accSrc =>
      q := setField enc q "VDST" vdst.base
      q := setField enc q "SRC0" (encodeSrc512 srcA)
      q := setField enc q "SRC1" (encodeSrc512 srcB)
      q := setField enc q "SRC2" (encodeSrc512 accSrc)
      q := setField enc q "OP_SEL" 0
      -- OP_SEL_HI = 0, as in the verified encoder (`lowerCdna3InstrRdna3`). LLVM's canonical form
      -- for `v_wmma_f32_16x16x16_bf16` has OP_SEL_HI = [1,1,1] (bits 59, 60, 14); the field selects
      -- 16-bit halves of packed operands and has no effect on the f32-accumulating bf16 WMMA. The
      -- previous silicon runs (suite32 on the RX 7900 XT, 32/32 PASS) used OP_SEL_HI = 0.
      q := setField enc q "OP_SEL_HI" 0
      q := setField enc q "NEG" 0
      q := setField enc q "NEG_HI" 0
      q := setField enc q "CLAMP" 0
  | .vAlu op dst srcs =>
      q := setField enc q "VDST" dst.base
      let s0 := srcs[0]?.getD (GRegSpan.v 0)
      let s1 := srcs[1]?.getD (GRegSpan.v 0)
      let s2 := srcs[2]?.getD (GRegSpan.v 0)
      match op with
      | .mov | .exp | .frcp =>
          q := setField enc q "SRC0" (encodeSrc512 s0)
      | .add | .xor | .and_ | .shr | .shl
      | .fadd | .fsub | .fmul | .fmax =>
          q := setField enc q "SRC0" (encodeSrc512 s0)
          q := setField enc q "VSRC1" s1.base
      | .mulLo =>
          q := setField enc q "SRC0" (encodeSrc512 s0)
          q := setField enc q "SRC1" (encodeSrc512 s1)
      | .fma | .perm | .lshlAdd | .madU24 =>
          q := setField enc q "SRC0" (encodeSrc512 s0)
          q := setField enc q "SRC1" (encodeSrc512 s1)
          q := setField enc q "SRC2" (encodeSrc512 s2)
  | .vAluOp op dst srcs =>
      q := setField enc q "VDST" dst.base
      let s0 := srcs[0]?.getD (.imm 0)
      let s1 := srcs[1]?.getD (.imm 0)
      let s2 := srcs[2]?.getD (.imm 0)
      match op with
      | .mov | .exp | .frcp =>
          q := setField enc q "SRC0" (encodeValuSrc s0)
      | .add | .xor | .and_ | .shr | .shl
      | .fadd | .fsub | .fmul | .fmax =>
          q := setField enc q "SRC0" (encodeValuSrc s0)
          let v1 := match s1 with | .reg r => r.base | .imm _ => 0
          q := setField enc q "VSRC1" v1
      | .mulLo =>
          q := setField enc q "SRC0" (encodeValuSrc s0)
          q := setField enc q "SRC1" (encodeValuSrc s1)
      | .fma | .perm | .lshlAdd | .madU24 =>
          q := setField enc q "SRC0" (encodeValuSrc s0)
          q := setField enc q "SRC1" (encodeValuSrc s1)
          q := setField enc q "SRC2" (encodeValuSrc s2)
  | .sMovB32 dst src0 =>
      q := setField enc q "SDST" dst
      q := setField enc q "SSRC0" src0
  | .sMovkI32 dst imm16 =>
      q := setField enc q "SDST" dst
      q := setField enc q "SIMM16" (imm16 &&& 0xFFFF)
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      q := setField enc q "SDST" dst
      q := setField enc q "SSRC0" src0
      q := setField enc q "SSRC1" src1
  | .sAddImm1U32 dst src0 =>
      q := setField enc q "SDST" dst
      q := setField enc q "SSRC0" src0
      q := setField enc q "SSRC1" 129
  | .sLshlB32 dst src0 imm | .sAddImmU32 dst src0 imm =>
      q := setField enc q "SDST" dst
      q := setField enc q "SSRC0" src0
      q := setField enc q "SSRC1" (128 + imm)
  | .sCmpLtU32 src0 src1 =>
      q := setField enc q "SSRC0" src0
      q := setField enc q "SSRC1" src1
  | .sCmpLgZeroU32 src0 =>
      q := setField enc q "SSRC0" src0
      q := setField enc q "SSRC1" 128
  | .sCbranchScc1 targetBlock | .sCbranchScc0 targetBlock | .sBranch targetBlock =>
      let some targetPc := blockPc.get? targetBlock
        | throw s!"Branch references unknown block id {targetBlock}"
      let some rawSimm := encodeBranchSimm16 pc targetPc
        | throw s!"Branch offset out of range from 0x{toHex pc} to 0x{toHex targetPc}"
      q := setField enc q "SIMM16" rawSimm
  | .sWaitcnt vm lgkm =>
      let simm :=
        if isGfx1100 then encodeWaitcntSimm16Rdna3 vm lgkm 7
        else encodeWaitcntSimm16 vm lgkm 7
      q := setField enc q "SIMM16" simm
  | .sWaitcntVscnt vsc =>
      q := setField enc q "SDST" rdna3NullSgpr
      q := setField enc q "SIMM16" (encodeWaitcntVscntRdna3 vsc)
  | .sWaitcntDepctr simm =>
      q := setField enc q "SIMM16" (simm &&& 0xFFFF)
  | .sBarrier | .sEndpgm | .sNop | .vNop =>
      pure ()

  let lo := q.toNat &&& 0xFFFFFFFF
  let hi := (q.toNat >>> 32) &&& 0xFFFFFFFF
  if enc.bitCount == 64 then
    return pushU32LE (pushU32LE ByteArray.empty lo) hi
  else
    return pushU32LE ByteArray.empty lo

structure EncodedProgramBytes where
  textBytes : ByteArray
  blockOffsets : Array (String × Nat)
  instrCount : Nat
  mnemonics : Array String

def encodeCdna3Program (dec : Cdna3XmlDecoder) (prog : Cdna3Program) :
    Except String EncodedProgramBytes := do
  let mut blockPc : Std.HashMap Nat Nat := Std.HashMap.emptyWithCapacity prog.blocks.length
  let mut off := 0
  for blk in prog.blocks do
    blockPc := blockPc.insert blk.id off
    for ins in blk.instrs do
      let sz ← cdna3InstrByteSize dec prog.arch ins
      off := off + sz

  let mut textBytes := ByteArray.empty
  let mut blockOffsets : Array (String × Nat) := #[]
  let mut mnemonics : Array String := #[]
  let mut curPc := 0
  for blk in prog.blocks do
    blockOffsets := blockOffsets.push (blk.label, curPc)
    for ins in blk.instrs do
      let encBytes ← encodeCdna3Instr dec prog.arch curPc blockPc ins
      textBytes := textBytes ++ encBytes
      mnemonics := mnemonics.push (ins.mnemonicFor prog.arch)
      curPc := curPc + encBytes.size
  return {
    textBytes := textBytes
    blockOffsets := blockOffsets
    instrCount := mnemonics.size
    mnemonics := mnemonics
  }

/-- Encode an entire `Cdna3Program` (CDNA3 `gfx942` or RDNA3 `gfx1100`) using the formally
verified `EncodeSound` pure-Lean encoder and branch relocation resolver. -/
def encodeProgramWithVerifiedEncoder (prog : Cdna3Program) :
    Except String EncodedProgramBytes := do
  let mut mnemonics : Array String := #[]
  for blk in prog.blocks do
    for ins in blk.instrs do
      mnemonics := mnemonics.push (ins.mnemonicFor prog.arch)
  if prog.arch == "gfx1100" then
    match encodeProgramRdna3Verified prog with
    | some (bs, ws, offs) =>
        return {
          textBytes := bs
          blockOffsets := offs.toArray
          instrCount := ws.length
          mnemonics := mnemonics
        }
    | none =>
        throw s!"Verified RDNA3 encoder could not lower program `{prog.name}`"
  else
    match encodeProgramCdna3Verified prog with
    | some (bs, ws, offs) =>
        return {
          textBytes := bs
          blockOffsets := offs.toArray
          instrCount := ws.length
          mnemonics := mnemonics
        }
    | none =>
        throw s!"Verified CDNA3 encoder could not lower program `{prog.name}`"

-- ---------------------------------------------------------------------------
-- AMDHSA ELF64 `.co` Linker (delegated to formally verified `ElfCoSound`)
-- ---------------------------------------------------------------------------

private def encodeKernArgMeta (arg : GKernArg) : MsgPackVal :=
  match arg.kind with
  | .globalPtr readOnly =>
      .map #[
        (.str ".actual_access", .str (if readOnly then "read_only" else "read_write")),
        (.str ".address_space", .str "global"),
        (.str ".name", .str arg.name),
        (.str ".offset", .int (Int.ofNat arg.offset)),
        (.str ".size", .int (Int.ofNat arg.size)),
        (.str ".value_kind", .str "global_buffer")
      ]
  | .u32 =>
      .map #[
        (.str ".name", .str arg.name),
        (.str ".offset", .int (Int.ofNat arg.offset)),
        (.str ".size", .int (Int.ofNat arg.size)),
        (.str ".value_kind", .str "by_value"),
        (.str ".value_type", .str "u32")
      ]

def buildAmdgpuCoBytes (_dec : Cdna3XmlDecoder) (prog : Cdna3Program) :
    Except String (ByteArray × EncodedProgramBytes × ElfCoLayout) := do
  let encProg ← encodeProgramWithVerifiedEncoder prog

  let abi := prog.abi
  let isGfx1100 := prog.arch == "gfx1100"
  let accumAligned : Nat :=
    if prog.vgprCount == 0 then 4 else ((prog.vgprCount + 3) / 4) * 4
  let minTotalVec :=
    if prog.agprCount > 0 then max (prog.vgprCount + prog.agprCount) (accumAligned + prog.agprCount)
    else prog.vgprCount
  let totalVecAligned : Nat :=
    if minTotalVec == 0 then 8 else ((minTotalVec + 7) / 8) * 8
  let noteVgprMeta : Nat :=
    if isGfx1100 then prog.vgprCount
    else if prog.agprCount > 0 then totalVecAligned - prog.agprCount
    else prog.vgprCount
  let _ := (packRsrc3For prog, packRsrc1For prog, packRsrc2For prog, packKernelPropsFor prog)

  -- Note MsgPack AMDHSA metadata (emit first so we know exact .note / .dynsym / .rodata / .text addrs)
  let argsMeta : MsgPackVal := .arr (abi.args.toArray.map encodeKernArgMeta)
  let (reqX, reqY, reqZ) := abi.reqdWorkgroupSize
  let kernelBaseFields : Array (String × MsgPackVal) := #[
    (".args", argsMeta),
    (".group_segment_fixed_size", .int (Int.ofNat prog.ldsBytes)),
    (".kernarg_segment_align", .int 8),
    (".kernarg_segment_size", .int (Int.ofNat abi.kernargBytes)),
    (".max_flat_workgroup_size", .int (Int.ofNat prog.maxFlatWorkgroupSize)),
    (".name", .str prog.name),
    (".private_segment_fixed_size", .int (Int.ofNat prog.scratchBytes)),
    (".reqd_workgroup_size", .arr #[.int (Int.ofNat reqX), .int (Int.ofNat reqY), .int (Int.ofNat reqZ)]),
    (".sgpr_count", .int (Int.ofNat prog.sgprCount)),
    (".sgpr_spill_count", .int 0),
    (".symbol", .str s!"{prog.name}.kd"),
    (".uniform_work_group_size", .int 1),
    (".uses_dynamic_stack", .bool false),
    (".vgpr_count", .int (Int.ofNat noteVgprMeta)),
    (".vgpr_spill_count", .int 0),
    (".wavefront_size", .int (Int.ofNat prog.wavefrontSize))
  ]
  let kernelExtraFields : Array (String × MsgPackVal) :=
    if isGfx1100 then #[(".workgroup_processor_mode", .int 1)]
    else #[(".agpr_count", .int (Int.ofNat prog.agprCount))]
  let kernelMeta : MsgPackVal :=
    .map ((kernelBaseFields ++ kernelExtraFields).map fun (k, v) => (.str k, v))
  let rootMeta : MsgPackVal := .map #[
    (.str "amdhsa.kernels", .arr #[kernelMeta]),
    (.str "amdhsa.target", .str s!"amdgcn-amd-amdhsa--{prog.arch}"),
    (.str "amdhsa.version", .arr #[.int 1, .int 2])
  ]
  let metaDesc := packMsgPack rootMeta
  let noteName := ("AMDGPU".toUTF8).push 0
  let mut noteBytes := ByteArray.empty
  noteBytes := pushU32LE noteBytes noteName.size
  noteBytes := pushU32LE noteBytes metaDesc.size
  noteBytes := pushU32LE noteBytes ntAmdgpuMetadata
  noteBytes := alignByteArray (noteBytes ++ noteName) 4
  noteBytes := alignByteArray (noteBytes ++ metaDesc) 4

  -- Assemble complete ELF64 `.co` via formally verified pure `OpLean.AMDGPU.assembleAmdgpuCoBytes`
  let (out, lay) := assembleAmdgpuCoBytes prog noteBytes encProg.textBytes encProg.blockOffsets.toList
  return (out, encProg, lay)

structure CoEmitReport where
  outPath : System.FilePath
  kernelName : String
  arch : String
  bytesWritten : Nat
  emittedInstrs : Nat
  decodedInstrs : Nat
  decodeRate : Float
  scratchBytes : Nat
  ldsBytes : Nat
  vgprCount : Nat
  agprCount : Nat
  sgprCount : Nat
  kernargBytes : Nat
  kernargArgCount : Nat
  rsrc2 : Nat
  kernelCodeProperties : Nat
  mnemonicsMatch : Bool
  /-- The verified encoder's `.text` equals, byte for byte, the independent vendor-table encoder
  (`encodeCdna3Program`, field positions from AMD's machine-readable ISA XML) on every
  instruction: opcodes *and* all operand fields agree. -/
  vendorBytesMatch : Bool
  /-- The 64 `.rodata` descriptor bytes actually written to the `.co` (entry offset included). -/
  kdBytes : Array UInt8
  /-- `checkProgramEncodeBool` accepted the program: every instruction uses only operands whose
  meaning the model implements (`Cdna3InstrRdna3Ok` / `Cdna3InstrCdna3Ok`). -/
  encodeCheckOk : Bool
  deriving Repr

/-- Emit a compiled CDNA3 `.co` binary to disk and run mandatory round-trip decoding verification
against AMD's official GPUOpen CDNA3 ISA table. -/
def emitAndVerifyCo (prog : Cdna3Program) (isaTable outPath : System.FilePath)
    (requireEncodeCheck : Bool := true) :
    IO CoEmitReport := do
  -- Refuse to write bytes whose meaning the model does not implement: the program must pass the
  -- whole-program encoding check that `VerticalElfCoCert*` is built from (for `vk.emitted` this is
  -- already part of `vk.emitProof`; the run-time check also guards any other caller). Only the
  -- synthetic encoder-coverage tests opt out.
  let encOk := OpLean.High.checkProgramEncodeBool prog
  if requireEncodeCheck && !encOk then
    throw (IO.userError
      s!"checkProgramEncodeBool rejects `{prog.name}`: an instruction uses an operand or encoding outside the modelled subset (Cdna3InstrRdna3Ok / Cdna3InstrCdna3Ok)")
  let dec ← loadCdna3XmlDecoder isaTable
  let (coBytes, encProg, lay) ← match buildAmdgpuCoBytes dec prog with
    | .ok x => pure x
    | .error e => throw (IO.userError s!"CoEmitter failed for `{prog.name}`: {e}")
  -- Full operand-field cross-check: re-encode every instruction with the independent vendor-table
  -- encoder and require byte equality with the verified encoder's `.text`.
  let vendor ← match encodeCdna3Program dec prog with
    | .ok x => pure x
    | .error e => throw (IO.userError s!"Vendor-table encoder failed for `{prog.name}`: {e}")
  let vendorMatch := vendor.textBytes.data == encProg.textBytes.data
  if !vendorMatch then
    let n := min vendor.textBytes.size encProg.textBytes.size
    let firstDiff := (List.range n).find? (fun i => vendor.textBytes.get! i != encProg.textBytes.get! i)
    throw (IO.userError
      s!"Operand-field mismatch between verified encoder and vendor-table encoder in `{prog.name}`: sizes {encProg.textBytes.size}/{vendor.textBytes.size}, first differing byte offset {firstDiff}")
  let kdArr := (coBytes.extract lay.rodataOff (lay.rodataOff + 64)).data
  if let some parent := outPath.parent then
    IO.FS.createDirAll parent
  IO.FS.writeBinFile outPath coBytes
  let decodedKernels ← decodeAmdgpuCoWithDecoder dec outPath
  let some dk := decodedKernels[0]?
    | throw (IO.userError s!"Round-trip decode returned 0 kernels for `{outPath}`")
  if !dk.undecodedPcs.isEmpty then
    throw (IO.userError s!"Round-trip decode had {dk.undecodedPcs.size} undecoded instructions in `{outPath}`")
  if dk.scratchBytes != 0 then
    throw (IO.userError s!"Emitted `{outPath}` has nonzero scratchBytes={dk.scratchBytes}")
  if dk.kernargArgCount != prog.abi.args.length then
    throw (IO.userError s!"Emitted `{outPath}` ABI arg count mismatch: expected {prog.abi.args.length}, got {dk.kernargArgCount}")
  let decMnems := dk.decodedInstrs.map (·.mnemonic)
  let matchMnem := decMnems == encProg.mnemonics
  if !matchMnem then
    throw (IO.userError
      s!"Round-trip mnemonic mismatch in `{outPath}`: expected {encProg.mnemonics.size}, decoded {decMnems.size}")
  return {
    outPath := outPath
    kernelName := dk.kernelName
    arch := dk.targetArch
    bytesWritten := coBytes.size
    emittedInstrs := encProg.instrCount
    decodedInstrs := dk.decodedInstrs.size
    decodeRate := dk.decodeRate
    scratchBytes := dk.scratchBytes
    ldsBytes := dk.ldsBytes
    vgprCount := dk.elfVgprCount
    agprCount := dk.elfAgprCount
    sgprCount := dk.elfSgprCount
    kernargBytes := dk.kernargBytes
    kernargArgCount := dk.kernargArgCount
    rsrc2 := dk.rsrc2
    kernelCodeProperties := dk.kernelCodeProperties
    mnemonicsMatch := matchMnem
    vendorBytesMatch := vendorMatch
    kdBytes := kdArr
    encodeCheckOk := encOk
  }

end OpLeanTool
