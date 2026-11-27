/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import RoofLean.AMDGPU.Rdna3DecodeCore
import RoofLean.Lang.CompileCore
import RoofLeanTool.AmdgpuCoDecoder

/-!
# Official-XML AMD CDNA3 (`gfx942`) Machine Code & AMDHSA ELF64 `.co` Binary Emitter

Pure Lean 4 encoder and ELF64 code-object linker that compiles `RoofLean.Lang.Cdna3Program`
using AMD's official GPUOpen CDNA3 ISA XML specification (`cdna3_isa_table.json`),
and performs mandatory round-trip verification via `AmdgpuCoDecoder.decodeAmdgpuCo`.
-/

namespace RoofLeanTool

open RoofLean.AMDGPU
open RoofLean.Lang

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

private def cdna3InstrByteSize (dec : Cdna3XmlDecoder) (arch : String) (ins : Cdna3Instr) :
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
      | .mov | .exp =>
          q := setField enc q "SRC0" (encodeSrc512 s0)
      | .add | .xor | .and_ | .shr | .shl =>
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
      | .mov | .exp =>
          q := setField enc q "SRC0" (encodeValuSrc s0)
      | .add | .xor | .and_ | .shr | .shl =>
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
  | .sBarrier | .sEndpgm | .sNop =>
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

-- ---------------------------------------------------------------------------
-- AMDHSA ELF64 `.co` Linker
-- ---------------------------------------------------------------------------

private structure ElfStrTab where
  bytes : ByteArray := ByteArray.mk #[0]

private def ElfStrTab.intern (st : ElfStrTab) (s : String) : Nat × ElfStrTab :=
  let off := st.bytes.size
  let next := (st.bytes ++ s.toUTF8).push 0
  (off, { bytes := next })

private def pushShdr64 (bs : ByteArray) (nameIdx shType shFlags shAddr shOff shSize
    shLink shInfo shAlign shEntsize : Nat) : ByteArray :=
  let bs := pushU32LE bs nameIdx
  let bs := pushU32LE bs shType
  let bs := pushU64LE bs shFlags
  let bs := pushU64LE bs shAddr
  let bs := pushU64LE bs shOff
  let bs := pushU64LE bs shSize
  let bs := pushU32LE bs shLink
  let bs := pushU32LE bs shInfo
  let bs := pushU64LE bs shAlign
  pushU64LE bs shEntsize

private def pushSym64 (bs : ByteArray) (stName stInfo stOther stShndx stValue stSize : Nat) :
    ByteArray :=
  let bs := pushU32LE bs stName
  let bs := pushU8 bs stInfo
  let bs := pushU8 bs stOther
  let bs := pushU16LE bs stShndx
  let bs := pushU64LE bs stValue
  pushU64LE bs stSize

private def pushPhdr64 (bs : ByteArray) (pType pFlags pOffset pVaddr pPaddr pFilesz pMemsz pAlign : Nat) :
    ByteArray :=
  let bs := pushU32LE bs pType
  let bs := pushU32LE bs pFlags
  let bs := pushU64LE bs pOffset
  let bs := pushU64LE bs pVaddr
  let bs := pushU64LE bs pPaddr
  let bs := pushU64LE bs pFilesz
  let bs := pushU64LE bs pMemsz
  pushU64LE bs pAlign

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

def buildAmdgpuCoBytes (dec : Cdna3XmlDecoder) (prog : Cdna3Program) :
    Except String (ByteArray × EncodedProgramBytes) := do
  let encProg ← encodeCdna3Program dec prog
  let textBytes := encProg.textBytes

  let abi := prog.abi
  let hasKernargs := !abi.args.isEmpty
  let isGfx1100 := prog.arch == "gfx1100"
  let userSgprCnt : Nat := if hasKernargs then 2 else 0
  let accumAligned : Nat :=
    if prog.vgprCount == 0 then 4 else ((prog.vgprCount + 3) / 4) * 4
  let minTotalVec :=
    if prog.agprCount > 0 then max (prog.vgprCount + prog.agprCount) (accumAligned + prog.agprCount)
    else prog.vgprCount
  let totalVecAligned : Nat :=
    if minTotalVec == 0 then 8 else ((minTotalVec + 7) / 8) * 8
  let (rsrc3, rsrc1, kernelProps, noteVgprMeta, eFlagsVal) :=
    if isGfx1100 then
      let granule := rdna3VgprEncodingGranule prog.wavefrontSize
      let rsrc1Vec := if prog.vgprCount == 0 then 0 else ((prog.vgprCount - 1) / granule) &&& 0x3F
      let r1 := rsrc1Vec ||| 0x60AF0000
      let kp := (if hasKernargs then 0x0008 else 0) ||| (if prog.wavefrontSize == 32 then 0x0400 else 0)
      (0, r1, kp, prog.vgprCount, rdna3MachGfx1100)
    else
      let sgprAligned : Nat :=
        if prog.sgprCount == 0 then 8 else ((prog.sgprCount + 7) / 8) * 8
      let r3 : Nat := if accumAligned == 0 then 0 else (accumAligned / 4) - 1
      let r1v := if totalVecAligned == 0 then 0 else (totalVecAligned / 8) - 1
      let r1s := if sgprAligned == 0 then 0 else ((sgprAligned / 8) - 1) &&& 0xF
      let r1 : Nat := (r1v &&& 0x3F) ||| (r1s <<< 6) ||| 0x000C0000
      let kp : Nat := if hasKernargs then 0x0008 else 0
      let nv := if prog.agprCount > 0 then totalVecAligned - prog.agprCount else prog.vgprCount
      (r3, r1, kp, nv, 0x54c)
  let rsrc2 : Nat :=
    (userSgprCnt <<< 1) |||
    (if abi.enableWgIdX then 0x80 else 0) |||
    (if abi.enableWgIdY then 0x100 else 0) |||
    (if abi.enableWgIdZ then 0x200 else 0) |||
    ((abi.vgprWorkitemIdMode &&& 0x3) <<< 11)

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

  -- Dynamic string & hash tables so HSA/ROCclr dynamic loader resolves `<prog.name>.kd`
  let mut dynstr : ElfStrTab := {}
  let (dynKdSymName, d1) := dynstr.intern s!"{prog.name}.kd"
  let (dynFnSymName, d2) := d1.intern prog.name
  dynstr := d2

  let mut hashBytes := ByteArray.empty
  for w in #[1, 3, 1, 0, 2, 0] do
    hashBytes := pushU32LE hashBytes w

  -- Page-aligned ELF64 segment & section layout starting after 64B Ehdr + 6*56B Phdrs
  let phoff : Nat := 64
  let phnum : Nat := 6
  let noteOff : Nat := 512
  let dynsymOff : Nat := ((noteOff + noteBytes.size + 7) / 8) * 8
  let dynsymSize : Nat := 3 * 24
  let hashOff : Nat := dynsymOff + dynsymSize
  let dynstrOff : Nat := hashOff + hashBytes.size
  let rodataOff : Nat := ((dynstrOff + dynstr.bytes.size + 63) / 64) * 64
  let kdSize : Nat := 64
  let rodataEnd : Nat := rodataOff + kdSize
  let textOff : Nat := ((rodataEnd + 4095) / 4096) * 4096
  let dynOff : Nat := ((textOff + textBytes.size + 4095) / 4096) * 4096

  let rodataVaddr : Nat := rodataOff
  let textVaddr : Nat := textOff
  let dynVaddr : Nat := dynOff
  let kdDelta : Int := Int.ofNat textVaddr - Int.ofNat rodataVaddr

  let mut dynsym := ByteArray.empty
  dynsym := pushSym64 dynsym 0 0 0 0 0 0
  dynsym := pushSym64 dynsym dynKdSymName 0x11 0 5 rodataVaddr 64
  dynsym := pushSym64 dynsym dynFnSymName 0x12 0 6 textVaddr textBytes.size

  let pushDyn (bs : ByteArray) (tag val : Nat) : ByteArray :=
    pushU64LE (pushU64LE bs tag) val
  let mut dynBytes := ByteArray.empty
  dynBytes := pushDyn dynBytes 6 dynsymOff          -- DT_SYMTAB
  dynBytes := pushDyn dynBytes 11 24                -- DT_SYMENT
  dynBytes := pushDyn dynBytes 5 dynstrOff          -- DT_STRTAB
  dynBytes := pushDyn dynBytes 10 dynstr.bytes.size -- DT_STRSZ
  dynBytes := pushDyn dynBytes 4 hashOff            -- DT_HASH
  dynBytes := pushDyn dynBytes 0 0                  -- DT_NULL

  -- 64-byte amdhsa_kernel_descriptor_t
  let mut kdBytes := ByteArray.empty
  kdBytes := pushU32LE kdBytes prog.ldsBytes
  kdBytes := pushU32LE kdBytes prog.scratchBytes
  kdBytes := pushU32LE kdBytes abi.kernargBytes
  kdBytes := pushU32LE kdBytes 0
  kdBytes := pushI64LE kdBytes kdDelta
  kdBytes := pushZeros kdBytes 20
  kdBytes := pushU32LE kdBytes rsrc3
  kdBytes := pushU32LE kdBytes rsrc1
  kdBytes := pushU32LE kdBytes rsrc2
  kdBytes := pushU16LE kdBytes kernelProps
  kdBytes := pushZeros kdBytes 6

  -- Build .strtab & .symtab (LOCAL symbols first, GLOBAL symbols after; sec indices: .rodata=5, .text=6)
  let mut strtab : ElfStrTab := {}
  let mut symtab := ByteArray.empty
  symtab := pushSym64 symtab 0 0 0 0 0 0
  for (lbl, blkOff) in encProg.blockOffsets do
    let (lblIdx, stN) := strtab.intern lbl
    strtab := stN
    symtab := pushSym64 symtab lblIdx 0x00 0 6 (textVaddr + blkOff) 0
  let symLocalCount : Nat := 1 + encProg.blockOffsets.size
  let (kdSymName, st1) := strtab.intern s!"{prog.name}.kd"
  strtab := st1
  symtab := pushSym64 symtab kdSymName 0x11 0 5 rodataVaddr 64
  let (fnSymName, st2) := strtab.intern prog.name
  strtab := st2
  symtab := pushSym64 symtab fnSymName 0x12 0 6 textVaddr textBytes.size

  -- Build .shstrtab
  let mut shstrtab : ElfStrTab := {}
  let (shNmNote, sh1) := shstrtab.intern ".note"
  let (shNmDynsym, sh2) := sh1.intern ".dynsym"
  let (shNmHash, sh3) := sh2.intern ".hash"
  let (shNmDynstr, sh4) := sh3.intern ".dynstr"
  let (shNmRodata, sh5) := sh4.intern ".rodata"
  let (shNmText, sh6) := sh5.intern ".text"
  let (shNmDynamic, sh7) := sh6.intern ".dynamic"
  let (shNmSymtab, sh8) := sh7.intern ".symtab"
  let (shNmStrtab, sh9) := sh8.intern ".strtab"
  let (shNmShstrtab, sh10) := sh9.intern ".shstrtab"
  shstrtab := sh10

  let symtabOff : Nat := ((dynOff + dynBytes.size + 7) / 8) * 8
  let strtabOff := symtabOff + symtab.size
  let shstrtabOff := strtabOff + strtab.bytes.size
  let shoff := ((shstrtabOff + shstrtab.bytes.size + 7) / 8) * 8

  -- Construct ELF64 header (AMDGPU COv5: EI_OSABI=64, EI_ABIVERSION=3, ET_DYN)
  let mut out := ByteArray.empty
  out := out ++ ByteArray.mk #[0x7F, 69, 76, 70, 2, 1, 1, 64, 3, 0, 0, 0, 0, 0, 0, 0]
  out := pushU16LE out 3              -- e_type = ET_DYN
  out := pushU16LE out emAmdgpu       -- e_machine = 224
  out := pushU32LE out 1              -- e_version
  out := pushU64LE out 0              -- e_entry
  out := pushU64LE out phoff          -- e_phoff
  out := pushU64LE out shoff          -- e_shoff
  out := pushU32LE out eFlagsVal      -- e_flags = gfx1100 (0x41) or gfx942 + xnack_any + sramecc_any (0x54c)
  out := pushU16LE out 64             -- e_ehsize
  out := pushU16LE out 56             -- e_phentsize
  out := pushU16LE out phnum          -- e_phnum
  out := pushU16LE out 64             -- e_shentsize
  out := pushU16LE out 11             -- e_shnum
  out := pushU16LE out 10             -- e_shstrndx

  -- Program headers: PHDR, LOAD(R: hdr+.note+dyntables+.rodata), LOAD(R|X: .text), LOAD(R|W: .dynamic), DYNAMIC, NOTE
  out := pushPhdr64 out 6 4 64 64 64 (phnum * 56) (phnum * 56) 8
  out := pushPhdr64 out 1 4 0 0 0 rodataEnd rodataEnd 0x1000
  out := pushPhdr64 out 1 5 textOff textVaddr textVaddr textBytes.size textBytes.size 0x1000
  out := pushPhdr64 out 1 6 dynOff dynVaddr dynVaddr dynBytes.size dynBytes.size 0x1000
  out := pushPhdr64 out 2 6 dynOff dynVaddr dynVaddr dynBytes.size dynBytes.size 8
  out := pushPhdr64 out 4 4 noteOff noteOff noteOff noteBytes.size noteBytes.size 4

  out := pushZeros out (noteOff - out.size)
  out := out ++ noteBytes
  out := pushZeros out (dynsymOff - out.size)
  out := out ++ dynsym
  out := pushZeros out (hashOff - out.size)
  out := out ++ hashBytes
  out := pushZeros out (dynstrOff - out.size)
  out := out ++ dynstr.bytes
  out := pushZeros out (rodataOff - out.size)
  out := out ++ kdBytes
  out := pushZeros out (textOff - out.size)
  out := out ++ textBytes
  out := pushZeros out (dynOff - out.size)
  out := out ++ dynBytes
  out := pushZeros out (symtabOff - out.size)
  out := out ++ symtab
  out := out ++ strtab.bytes
  out := out ++ shstrtab.bytes
  out := pushZeros out (shoff - out.size)

  -- Section headers: 0=NULL, 1=.note, 2=.dynsym, 3=.hash, 4=.dynstr, 5=.rodata, 6=.text, 7=.dynamic, 8=.symtab, 9=.strtab, 10=.shstrtab
  out := pushShdr64 out 0 0 0 0 0 0 0 0 0 0
  out := pushShdr64 out shNmNote 7 2 noteOff noteOff noteBytes.size 0 0 4 0
  out := pushShdr64 out shNmDynsym 11 2 dynsymOff dynsymOff dynsym.size 4 1 8 24
  out := pushShdr64 out shNmHash 5 2 hashOff hashOff hashBytes.size 2 0 4 4
  out := pushShdr64 out shNmDynstr 3 2 dynstrOff dynstrOff dynstr.bytes.size 0 0 1 0
  out := pushShdr64 out shNmRodata 1 2 rodataVaddr rodataOff kdBytes.size 0 0 64 0
  out := pushShdr64 out shNmText 1 6 textVaddr textOff textBytes.size 0 0 256 0
  out := pushShdr64 out shNmDynamic 6 3 dynVaddr dynOff dynBytes.size 4 0 8 16
  out := pushShdr64 out shNmSymtab 2 0 0 symtabOff symtab.size 9 symLocalCount 8 24
  out := pushShdr64 out shNmStrtab 3 0 0 strtabOff strtab.bytes.size 0 0 1 0
  out := pushShdr64 out shNmShstrtab 3 0 0 shstrtabOff shstrtab.bytes.size 0 0 1 0

  return (out, encProg)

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
  deriving Repr

/-- Emit a compiled CDNA3 `.co` binary to disk and run mandatory round-trip decoding verification
against AMD's official GPUOpen CDNA3 ISA table. -/
def emitAndVerifyCo (prog : Cdna3Program) (isaTable outPath : System.FilePath) :
    IO CoEmitReport := do
  let dec ← loadCdna3XmlDecoder isaTable
  let (coBytes, encProg) ← match buildAmdgpuCoBytes dec prog with
    | .ok x => pure x
    | .error e => throw (IO.userError s!"CoEmitter failed for `{prog.name}`: {e}")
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
  }

end RoofLeanTool
