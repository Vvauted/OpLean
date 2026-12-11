/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import OpLean.AMDGPU.ScoreboardCore
import OpLean.AMDGPU.Cdna3DecodeCore
import OpLean.AMDGPU.Rdna3DecodeCore
import OpLeanTool.Common

namespace OpLeanTool

open OpLean.AMDGPU

-- `sbAgprOffset` / `sbSgprOffset`: the scoreboard register-class offsets of `OpLean.AMDGPU.HwTarget`.

def emAmdgpu : Nat := 224
def sttFunc : Nat := 2
def ntAmdgpuMetadata : Nat := 32
def cdna4MachGfx950 : Nat := 0x4f

private def extractBitRangesNat (word : Nat) (ranges : List (Nat × Nat)) : Nat :=
  (ranges.foldl
    (fun (acc : Nat × Nat) (rng : Nat × Nat) =>
      let val := acc.1
      let shift := acc.2
      let bitOff := rng.1
      let bitCnt := rng.2
      let part := (word >>> bitOff) &&& ((1 <<< bitCnt) - 1)
      (val ||| (part <<< shift), shift + bitCnt))
    (0, 0)).1

private def byteArrayContainsAscii (bs : ByteArray) (needle : String) : Bool := Id.run do
  let nb := needle.toUTF8
  if nb.size == 0 || nb.size > bs.size then return false
  let limit := bs.size - nb.size + 1
  for i in [0 : limit] do
    if bs.get! i == nb.get! 0 then
      let mut ok := true
      for j in [1 : nb.size] do
        if bs.get! (i + j) != nb.get! j then
          ok := false
          break
      if ok then return true
  return false

-- ---------------------------------------------------------------------------
-- Little/Big-Endian ByteArray Readers & MsgPack Decoder
-- ---------------------------------------------------------------------------

@[inline] private def readU16LE (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat ||| ((bs.get! (off + 1)).toNat <<< 8)

@[inline] private def readU32LE (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat |||
  ((bs.get! (off + 1)).toNat <<< 8) |||
  ((bs.get! (off + 2)).toNat <<< 16) |||
  ((bs.get! (off + 3)).toNat <<< 24)

@[inline] private def readU64LE (bs : ByteArray) (off : Nat) : Nat :=
  (readU32LE bs off) ||| ((readU32LE bs (off + 4)) <<< 32)

private def readI64LE (bs : ByteArray) (off : Nat) : Int :=
  let u := readU64LE bs off
  let signBit : Nat := 1 <<< 63
  if u ≥ signBit then
    Int.ofNat u - Int.ofNat (1 <<< 64)
  else
    Int.ofNat u

private def readUIntBE (bs : ByteArray) (off len : Nat) : Nat := Id.run do
  let mut v := 0
  for i in List.range len do
    v := (v <<< 8) ||| (bs.get! (off + i)).toNat
  return v

private def readCString (bs : ByteArray) (off : Nat) : String := Id.run do
  let mut p := off
  while p < bs.size && bs.get! p != 0 do
    p := p + 1
  let sub := bs.extract off p
  return (String.fromUTF8? sub).getD ""

inductive MsgPackVal where
  | nil
  | bool (v : Bool)
  | int (v : Int)
  | str (v : String)
  | bin (v : ByteArray)
  | arr (items : Array MsgPackVal)
  | map (pairs : Array (MsgPackVal × MsgPackVal))
  deriving Inhabited

namespace MsgPackVal

def asString? : MsgPackVal → Option String
  | .str s => some s
  | _ => none

def asInt? : MsgPackVal → Option Int
  | .int i => some i
  | _ => none

def asNat? : MsgPackVal → Option Nat
  | .int i => if i ≥ 0 then some i.toNat else none
  | _ => none

def asArray? : MsgPackVal → Option (Array MsgPackVal)
  | .arr xs => some xs
  | _ => none

def getKey? (m : MsgPackVal) (key : String) : Option MsgPackVal :=
  match m with
  | .map pairs =>
      (pairs.find? (fun (k, _) => k.asString? == some key)).map (·.2)
  | _ => none

end MsgPackVal

partial def unpackMsgPack (buf : ByteArray) (pos : Nat := 0) : Except String (MsgPackVal × Nat) := do
  if pos ≥ buf.size then
    throw "Unexpected EOF in MsgPack stream"
  let b := (buf.get! pos).toNat
  let p := pos + 1
  if b ≤ 0x7F then
    return (.int (Int.ofNat b), p)
  if b ≥ 0xE0 then
    return (.int (Int.ofNat b - 256), p)
  if (b &&& 0xF0) == 0x80 then
    let n := b &&& 0x0F
    let mut cur := p
    let mut out : Array (MsgPackVal × MsgPackVal) := Array.mkEmpty n
    for _ in List.range n do
      let (k, c1) ← unpackMsgPack buf cur
      let (v, c2) ← unpackMsgPack buf c1
      out := out.push (k, v)
      cur := c2
    return (.map out, cur)
  if (b &&& 0xF0) == 0x90 then
    let n := b &&& 0x0F
    let mut cur := p
    let mut out : Array MsgPackVal := Array.mkEmpty n
    for _ in List.range n do
      let (v, c1) ← unpackMsgPack buf cur
      out := out.push v
      cur := c1
    return (.arr out, cur)
  if (b &&& 0xE0) == 0xA0 then
    let n := b &&& 0x1F
    let s := (String.fromUTF8? (buf.extract p (p + n))).getD ""
    return (.str s, p + n)
  if b == 0xC0 then return (.nil, p)
  if b == 0xC2 then return (.bool false, p)
  if b == 0xC3 then return (.bool true, p)
  if b == 0xC4 || b == 0xC5 || b == 0xC6 then
    let sz := 1 <<< (b - 0xC4)
    let n := readUIntBE buf p sz
    let p2 := p + sz
    return (.bin (buf.extract p2 (p2 + n)), p2 + n)
  if b == 0xCA then
    return (.nil, p + 4) -- metadata floats not used numerically
  if b == 0xCB then
    return (.nil, p + 8)
  if b == 0xCC || b == 0xCD || b == 0xCE || b == 0xCF then
    let sz := 1 <<< (b - 0xCC)
    let u := readUIntBE buf p sz
    return (.int (Int.ofNat u), p + sz)
  if b == 0xD0 || b == 0xD1 || b == 0xD2 || b == 0xD3 then
    let sz := 1 <<< (b - 0xD0)
    let bits := sz * 8
    let u := readUIntBE buf p sz
    let signBit : Nat := 1 <<< (bits - 1)
    let iv : Int := if u ≥ signBit then Int.ofNat u - Int.ofNat (1 <<< bits) else Int.ofNat u
    return (.int iv, p + sz)
  if b == 0xD9 || b == 0xDA || b == 0xDB then
    let sz := 1 <<< (b - 0xD9)
    let n := readUIntBE buf p sz
    let p2 := p + sz
    let s := (String.fromUTF8? (buf.extract p2 (p2 + n))).getD ""
    return (.str s, p2 + n)
  if b == 0xDC || b == 0xDD then
    let sz := if b == 0xDC then 2 else 4
    let n := readUIntBE buf p sz
    let mut cur := p + sz
    let mut out : Array MsgPackVal := Array.mkEmpty n
    for _ in List.range n do
      let (v, c1) ← unpackMsgPack buf cur
      out := out.push v
      cur := c1
    return (.arr out, cur)
  if b == 0xDE || b == 0xDF then
    let sz := if b == 0xDE then 2 else 4
    let n := readUIntBE buf p sz
    let mut cur := p + sz
    let mut out : Array (MsgPackVal × MsgPackVal) := Array.mkEmpty n
    for _ in List.range n do
      let (k, c1) ← unpackMsgPack buf cur
      let (v, c2) ← unpackMsgPack buf c1
      out := out.push (k, v)
      cur := c2
    return (.map out, cur)
  throw s!"Unsupported MsgPack tag 0x{toHexPad b 2} at offset {pos}"

-- ---------------------------------------------------------------------------
-- ISA Table Specification Structures (loaded from cdna3_isa_table.json)
-- ---------------------------------------------------------------------------

inductive CondAst where
  | const (v : Bool)
  | lit (v : Int)
  | field (name : String)
  | arr (items : Array CondAst)
  | eq (a b : CondAst)
  | ne (a b : CondAst)
  | and (a b : CondAst)
  | or (a b : CondAst)
  | notwithin (a b : CondAst)
  | within (a b : CondAst)
  deriving Repr, Inhabited

private inductive CondVal where
  | b (v : Bool)
  | i (v : Int)
  | arr (xs : Array Int)
  deriving Inhabited

private def condValInt : CondVal → Int
  | .i v => v
  | .b true => 1
  | .b false => 0
  | .arr _ => 0

private def condValBool : CondVal → Bool
  | .b v => v
  | .i v => v != 0
  | .arr xs => !xs.isEmpty

partial def evalCondAst (node : CondAst) (getField : String → Nat) : Bool :=
  condValBool (evalRaw node)
where
  evalRaw : CondAst → CondVal
    | .const v => .b v
    | .lit v => .i v
    | .field nm => .i (Int.ofNat (getField nm))
    | .arr items => .arr (items.map fun it => condValInt (evalRaw it))
    | .eq a b => .b (condValInt (evalRaw a) == condValInt (evalRaw b))
    | .ne a b => .b (condValInt (evalRaw a) != condValInt (evalRaw b))
    | .and a b => .b (condValBool (evalRaw a) && condValBool (evalRaw b))
    | .or a b => .b (condValBool (evalRaw a) || condValBool (evalRaw b))
    | .notwithin a b =>
        let v := condValInt (evalRaw a)
        match evalRaw b with
        | .arr xs => .b (!(xs.contains v))
        | _ => .b true
    | .within a b =>
        let v := condValInt (evalRaw a)
        match evalRaw b with
        | .arr xs => .b (xs.contains v)
        | _ => .b false

partial def parseCondAstJson (j : Lean.Json) : CondAst :=
  let kind := ((j.getObjVal? "kind").toOption.bind fun x => (x.getStr?).toOption).getD ""
  if kind == "const" then
    let v := ((j.getObjVal? "value").toOption.bind fun x => (x.getBool?).toOption).getD true
    .const v
  else if kind == "lit" then
    let v := ((j.getObjVal? "value").toOption.bind fun x => (x.getInt?).toOption).getD 0
    .lit v
  else if kind == "field" then
    let nm := ((j.getObjVal? "name").toOption.bind fun x => (x.getStr?).toOption).getD ""
    .field nm
  else if kind == "array" then
    let items := ((j.getObjVal? "items").toOption.bind fun x => (x.getArr?).toOption).getD #[]
    .arr (items.map parseCondAstJson)
  else
    let args := ((j.getObjVal? "args").toOption.bind fun x => (x.getArr?).toOption).getD #[]
    let a0 := if args.size ≥ 1 then parseCondAstJson args[0]! else .const true
    let a1 := if args.size ≥ 2 then parseCondAstJson args[1]! else .const true
    if kind == "==" then .eq a0 a1
    else if kind == "!=" then .ne a0 a1
    else if kind == "&&" then .and a0 a1
    else if kind == "||" then .or a0 a1
    else if kind == ".notwithin" then .notwithin a0 a1
    else if kind == ".within" then .within a0 a1
    else .const true

structure SpecOperand where
  field? : Option String
  type : String
  sizeBits : Nat
  input : Bool
  output : Bool
  implicit : Bool
  deriving Repr, Inhabited

structure SpecInstrEnc where
  encodingName : String
  condition : String
  opcode : Nat
  operands : Array SpecOperand
  deriving Repr, Inhabited

structure SpecInstr where
  name : String
  cdna3Group : String
  counter : String
  readsLds : Bool
  writesLds : Bool
  writesHbm : Bool
  isScratch : Bool
  isBranch : Bool
  isCondBranch : Bool
  isIndBranch : Bool
  isTerminator : Bool
  isMfma : Bool
  isWaitcnt : Bool
  isBarrier : Bool
  isAtomicSubgroup : Bool
  encodings : Array SpecInstrEnc
  deriving Repr, Inhabited

structure SpecEncoding where
  name : String
  bitCount : Nat
  maskLo : Nat
  idsLo : Array Nat
  conditions : Std.HashMap String CondAst
  fields : Std.HashMap String (List (Nat × Nat))
  hasOpField : Bool
  opRanges : List (Nat × Nat)
  hasSimm16Field : Bool
  simm16Ranges : List (Nat × Nat)
  deriving Inhabited

structure Cdna3XmlDecoder where
  archName : String
  releaseDate : String
  instrCount : Nat
  encodingCount : Nat
  instructions : Std.HashMap String SpecInstr
  aliases : Std.HashMap String String
  encMatchers : Array SpecEncoding
  lookup : Std.HashMap (String × Nat) (Array (String × SpecInstr × SpecInstrEnc))

def SpecEncoding.getField (enc : SpecEncoding) (qword : Nat) (fname : String) : Nat :=
  match enc.fields.get? fname with
  | some rngs => extractBitRangesNat qword rngs
  | none => 0

private def jsonStrOr (j : Lean.Json) (key d : String) : String :=
  ((j.getObjVal? key).toOption.bind fun v => (v.getStr?).toOption).getD d

private def jsonBoolOr (j : Lean.Json) (key : String) (d : Bool) : Bool :=
  ((j.getObjVal? key).toOption.bind fun v => (v.getBool?).toOption).getD d

private def jsonNatOr (j : Lean.Json) (key : String) (d : Nat) : Nat :=
  ((j.getObjVal? key).toOption.bind fun v => (v.getNat?).toOption).getD d

def loadCdna3XmlDecoder (tablePath : System.FilePath) : IO Cdna3XmlDecoder := do
  let txt ← IO.FS.readFile tablePath
  let root ← match Lean.Json.parse txt with
    | .ok j => pure j
    | .error e => throw (IO.userError s!"Failed parsing {tablePath}: {e}")
  let provJ := (root.getObjVal? "provenance").toOption.getD (Lean.Json.mkObj [])
  let archName := jsonStrOr provJ "architecture_name" "AMD CDNA 3"
  let releaseDate := jsonStrOr provJ "release_date" ""
  let instrCountMeta := jsonNatOr provJ "instruction_count" 0
  let encCountMeta := jsonNatOr provJ "encoding_count" 0

  -- Encodings
  let encsArr := ((root.getObjVal? "encodings").toOption.bind fun v => (v.getArr?).toOption).getD #[]
  let mut encMatchers : Array SpecEncoding := Array.mkEmpty encsArr.size
  for ej in encsArr do
    let name := jsonStrOr ej "name" ""
    let bitCount := jsonNatOr ej "bit_count" 32
    let maskLoHex := jsonStrOr ej "mask_lo_hex" "0x0"
    let maskLo := (parseHexNat? maskLoHex).getD 0
    let idsArr := ((ej.getObjVal? "ids_lo").toOption.bind fun v => (v.getArr?).toOption).getD #[]
    let mut idsLo : Array Nat := Array.mkEmpty idsArr.size
    for idj in idsArr do
      if let .ok x := idj.getNat? then
        idsLo := idsLo.push (x &&& maskLo)
    let mut condMap : Std.HashMap String CondAst := Std.HashMap.emptyWithCapacity 4
    if let .ok cobj := ej.getObjVal? "conditions" then
      if let .ok cmap := cobj.getObj? then
        for (ck, cv) in cmap.toList do
          condMap := condMap.insert ck (parseCondAstJson cv)
    let mut fieldMap : Std.HashMap String (List (Nat × Nat)) := Std.HashMap.emptyWithCapacity 16
    if let .ok fobj := ej.getObjVal? "fields" then
      if let .ok fmap := fobj.getObj? then
        for (fk, fv) in fmap.toList do
          if let .ok rngArr := fv.getArr? then
            let mut rngs : List (Nat × Nat) := []
            for rj in rngArr do
              if let .ok pair := rj.getArr? then
                if pair.size ≥ 2 then
                  let bo := (pair[0]!.getNat?).toOption.getD 0
                  let bc := (pair[1]!.getNat?).toOption.getD 0
                  rngs := rngs ++ [(bo, bc)]
            fieldMap := fieldMap.insert fk rngs
    let opRanges := (fieldMap.get? "OP").getD []
    let simm16Ranges := (fieldMap.get? "SIMM16").getD []
    encMatchers := encMatchers.push {
      name, bitCount, maskLo, idsLo,
      conditions := condMap, fields := fieldMap,
      hasOpField := fieldMap.contains "OP", opRanges,
      hasSimm16Field := fieldMap.contains "SIMM16", simm16Ranges
    }

  -- Aliases
  let mut aliasMap : Std.HashMap String String := Std.HashMap.emptyWithCapacity 128
  if let .ok alObj := root.getObjVal? "aliases" then
    if let .ok alRaw := alObj.getObj? then
      for (ak, av) in alRaw.toList do
        if let .ok s := av.getStr? then
          aliasMap := aliasMap.insert ak s

  -- Instructions & opcode lookup
  let mut instrMap : Std.HashMap String SpecInstr := Std.HashMap.emptyWithCapacity 1200
  let mut lookup : Std.HashMap (String × Nat) (Array (String × SpecInstr × SpecInstrEnc)) :=
    Std.HashMap.emptyWithCapacity 1400
  if let .ok insObj := root.getObjVal? "instructions" then
    if let .ok insRaw := insObj.getObj? then
      for (ik, iv) in insRaw.toList do
        let nm := jsonStrOr iv "name" ik
        let sgs := ((iv.getObjVal? "subgroups").toOption.bind fun v => (v.getArr?).toOption).getD #[]
        let isAtomicSubgroup := sgs.any fun s => (s.getStr?).toOption == some "ATOMIC"
        let ieArr := ((iv.getObjVal? "encodings").toOption.bind fun v => (v.getArr?).toOption).getD #[]
        let mut ieList : Array SpecInstrEnc := Array.mkEmpty ieArr.size
        for iej in ieArr do
          let encNm := jsonStrOr iej "encoding_name" ""
          let condNm := jsonStrOr iej "condition" "default"
          let opcode := jsonNatOr iej "opcode" 0
          let opArr := ((iej.getObjVal? "operands").toOption.bind fun v => (v.getArr?).toOption).getD #[]
          let mut ops : Array SpecOperand := Array.mkEmpty opArr.size
          for oj in opArr do
            let fld? := match oj.getObjVal? "field" with
              | .ok .null => none
              | .ok fv => (fv.getStr?).toOption.bind fun s => if s.isEmpty then none else some s
              | .error _ => none
            ops := ops.push {
              field? := fld?
              type := jsonStrOr oj "type" ""
              sizeBits := jsonNatOr oj "size_bits" 32
              input := jsonBoolOr oj "input" false
              output := jsonBoolOr oj "output" false
              implicit := jsonBoolOr oj "implicit" false
            }
          ieList := ieList.push { encodingName := encNm, condition := condNm, opcode := opcode, operands := ops }

        let si : SpecInstr := {
          name := nm
          cdna3Group := jsonStrOr iv "cdna3_group" "other"
          counter := jsonStrOr iv "counter" "none"
          readsLds := jsonBoolOr iv "reads_lds" false
          writesLds := jsonBoolOr iv "writes_lds" false
          writesHbm := jsonBoolOr iv "writes_hbm" false
          isScratch := jsonBoolOr iv "is_scratch" false
          isBranch := jsonBoolOr iv "is_branch" false
          isCondBranch := jsonBoolOr iv "is_conditional_branch" false
          isIndBranch := jsonBoolOr iv "is_indirect_branch" false
          isTerminator := jsonBoolOr iv "is_terminator" false
          isMfma := jsonBoolOr iv "is_mfma" false
          isWaitcnt := jsonBoolOr iv "is_waitcnt" false
          isBarrier := jsonBoolOr iv "is_barrier" false
          isAtomicSubgroup := isAtomicSubgroup
          encodings := ieList
        }
        instrMap := instrMap.insert nm si
        for ie in ieList do
          let key := (ie.encodingName, ie.opcode)
          let prev := (lookup.get? key).getD #[]
          lookup := lookup.insert key (prev.push (ie.condition, si, ie))

  return {
    archName := archName
    releaseDate := releaseDate
    instrCount := instrCountMeta
    encodingCount := encCountMeta
    instructions := instrMap
    aliases := aliasMap
    encMatchers := encMatchers
    lookup := lookup
  }

-- ---------------------------------------------------------------------------
-- Decoded Machine Instruction & Register Decoding Rules
-- ---------------------------------------------------------------------------

structure DecodedInstr where
  pc : Nat
  size : Nat
  rawWords : Array Nat
  mnemonic : String
  encodingName : String
  opcode : Nat
  cdna3Group : String
  counter : String
  readsLds : Bool
  writesLds : Bool
  writesHbm : Bool
  isScratch : Bool
  isBranch : Bool
  isCondBranch : Bool
  isIndirectBranch : Bool
  isTerminator : Bool
  isMfma : Bool
  isWaitcnt : Bool
  isBarrier : Bool
  branchTarget : Option Nat
  waitVmcnt : Nat
  waitLgkmcnt : Nat
  waitExpcnt : Nat
  waitVscnt : Nat := 65535
  isWaitVscnt : Bool := false
  isRdna3 : Bool := false
  readSb : Array Nat
  writeSb : Array Nat
  readVgprs : Array Nat
  writeVgprs : Array Nat
  readAgprs : Array Nat
  writeAgprs : Array Nat
  readSgprs : Array Nat
  writeSgprs : Array Nat
  ldsBit : Bool := false
  ldsOffset : Nat := 0
  ldsWidthBytes : Nat := 0
  dsAddrVgpr : Option Nat := none
  decodedOk : Bool := true
  asmText : String := ""
  deriving Repr, Inhabited

def DecodedInstr.toSbOp (ins : DecodedInstr) : SbOp :=
  if ins.isWaitVscnt then
    .waitVscnt ins.waitVscnt
  else if ins.isWaitcnt then
    .waitcnt ins.waitVmcnt ins.waitLgkmcnt
  else if ins.isBarrier then
    .sBarrier
  else if ins.counter == "vmcnt" then
    if ins.ldsBit && ins.writeSb.isEmpty then
      .issueVmLds ins.readSb.toList
    else if ins.isRdna3 && ins.writesHbm && ins.writeSb.isEmpty then
      .issueVs ins.readSb.toList
    else
      .issueVm ins.readSb.toList ins.writeSb.toList ins.writesHbm
  else if ins.counter == "lgkmcnt" then
    let wSbLgkm :=
      if ins.cdna3Group == "smem" && ins.writeSgprs.isEmpty then
        ins.writeSb.toList ++ [sbSgprOffset + 511]
      else ins.writeSb.toList
    .issueLgkm ins.readSb.toList wSbLgkm ins.readsLds ins.writesLds
  else
    .valuOrMfma ins.readSb.toList ins.writeSb.toList

structure DecodedKernel where
  sourcePath : System.FilePath
  kernelName : String
  targetArch : String
  elfVgprCount : Nat
  elfAgprCount : Nat
  elfSgprCount : Nat
  accumOffset : Option Nat
  usedVgprs : Nat
  usedAgprs : Nat
  usedSgprs : Nat
  ldsBytes : Nat
  scratchBytes : Nat
  kernargBytes : Nat
  kernargArgCount : Nat := 0
  rsrc2 : Nat := 0
  kernelCodeProperties : Nat := 0
  wavefrontSize : Nat
  maxFlatWorkgroupSize : Nat
  textVaddr : Nat
  entryVaddr : Nat
  textFileOffset : Nat := 0
  funcSymVaddr : Option Nat := none
  codeSizeBytes : Nat
  rawTextWords : Array Nat := #[]
  decodedInstrs : Array DecodedInstr
  undecodedPcs : Array (Nat × Nat)
  labelNames : Std.HashMap Nat String
  decodeRate : Float
  deriving Inhabited

private def decodeSregCode (code count : Nat) (maxSgpr : Nat := 101) : List Nat :=
  if code ≤ maxSgpr then
    (List.range count).filterMap fun i =>
      if code + i ≤ maxSgpr then some (code + i) else none
  else []

private def decodeVsrcOrVdst (code count widthBits : Nat) (isAcc allowAcc512 : Bool)
    (maxSgpr : Nat := 101) :
    List Nat × List Nat × List Nat :=
  if allowAcc512 then
    if code ≤ maxSgpr && widthBits == 9 then
      ([], [], (List.range count).filterMap fun i => if code + i ≤ maxSgpr then some (code + i) else none)
    else if 256 ≤ code && code ≤ 511 && widthBits == 9 then
      let base := code - 256
      let xs := (List.range count).filterMap fun i => if base + i < 256 then some (base + i) else none
      if isAcc then ([], xs, []) else (xs, [], [])
    else if widthBits == 8 then
      let xs := (List.range count).filterMap fun i => if code + i < 256 then some (code + i) else none
      if isAcc then ([], xs, []) else (xs, [], [])
    else ([], [], [])
  else if widthBits == 8 then
    let xs := (List.range count).filterMap fun i => if code + i < 256 then some (code + i) else none
    if isAcc then ([], xs, []) else (xs, [], [])
  else if code ≤ maxSgpr then
    ([], [], (List.range count).filterMap fun i => if code + i ≤ maxSgpr then some (code + i) else none)
  else if 256 ≤ code && code ≤ 511 then
    let base := code - 256
    let xs := (List.range count).filterMap fun i => if base + i < 256 then some (base + i) else none
    if isAcc then ([], xs, []) else (xs, [], [])
  else ([], [], [])

private def isVop3Family (encName : String) : Bool :=
  encName == "ENC_VOP3" || encName == "ENC_VOP3P" ||
  encName == "VOP3_SDST_ENC" || encName == "VOP3P_MFMA" || encName == "ENC_VOP3PX2"

private structure DecodedOpInfo where
  readSb : Array Nat
  writeSb : Array Nat
  readVgprs : Array Nat
  writeVgprs : Array Nat
  readAgprs : Array Nat
  writeAgprs : Array Nat
  readSgprs : Array Nat
  writeSgprs : Array Nat
  ldsBit : Bool
  waitVmcnt : Nat
  waitLgkmcnt : Nat
  waitExpcnt : Nat
  waitVscnt : Nat
  isWaitVscnt : Bool
  ldsOffset : Nat
  ldsWidthBytes : Nat
  dsAddrVgpr : Option Nat

private def decodeOperands (enc : SpecEncoding) (qword : Nat)
    (ins : SpecInstr) (ie : SpecInstrEnc) (isRdna3 : Bool := false) : DecodedOpInfo := Id.run do
  let maxSgpr := if isRdna3 then 105 else 101
  let encName := enc.name
  let getField (fn : String) : Nat := enc.getField qword fn
  let accGlobal := getField "ACC"
  let accCd := if enc.fields.contains "ACC_CD" then getField "ACC_CD" else 0
  let ldsBit :=
    (encName == "ENC_MUBUF" || encName == "ENC_MTBUF") &&
    enc.fields.contains "LDS" && getField "LDS" != 0
  let glcOrSc0 :=
    if enc.fields.contains "GLC" then getField "GLC" != 0
    else if enc.fields.contains "SC0" then getField "SC0" != 0
    else false
  let m := ins.name
  let isAtomic := ins.isAtomicSubgroup || m.contains "_atomic_"
  let allow512 := isVop3Family encName

  let mut rVg : List Nat := []
  let mut wVg : List Nat := []
  let mut rAg : List Nat := []
  let mut wAg : List Nat := []
  let mut rSg : List Nat := []
  let mut wSg : List Nat := []

  for op in ie.operands do
    if op.implicit then continue
    let some fname := op.field? | continue
    let some rngs := enc.fields.get? fname | continue
    let fieldBits := rngs.foldl (fun acc (_, c) => acc + c) 0
    let sizeBits := if op.sizeBits == 0 then 32 else op.sizeBits
    let mut regCnt := max 1 ((sizeBits + 31) / 32)
    let mut skipOp := false
    if (encName == "ENC_MUBUF" || encName == "ENC_MTBUF") && fname == "VADDR" then
      let oBit := if getField "OFFEN" != 0 then 1 else 0
      let iBit := if getField "IDXEN" != 0 then 1 else 0
      regCnt := oBit + iBit
      if regCnt == 0 then skipOp := true
    else if (encName == "ENC_FLAT_GLBL" || encName == "ENC_FLAT_GLOBAL" ||
             encName == "ENC_FLAT_SCRATCH") && fname == "ADDR" then
      let saddr := if enc.fields.contains "SADDR" then getField "SADDR" else 0x7F
      if saddr != 0x7F && saddr != 0x7C then
        regCnt := 1
    if skipOp then continue

    let otype := op.type
    if fname == "LITERAL" || fname == "SIMM16" || fname == "SIMM32" ||
       otype == "OPR_LABEL" || otype == "OPR_SIMM16" || otype == "OPR_SIMM32" ||
       otype == "OPR_SIMM8" || otype == "OPR_SIMM4" || otype == "OPR_WAITCNT" ||
       otype == "OPR_SENDMSG" || otype == "OPR_HWREG" then
      continue

    let val := extractBitRangesNat qword rngs
    let mut curVg : List Nat := []
    let mut curAg : List Nat := []
    let mut curSg : List Nat := []

    if fname == "SBASE" && encName == "ENC_SMEM" then
      curSg := decodeSregCode (val <<< 1) (max 2 regCnt) maxSgpr
    else if fname == "SRSRC" && (encName == "ENC_MUBUF" || encName == "ENC_MTBUF") then
      curSg := decodeSregCode (val <<< 2) (max 4 regCnt) maxSgpr
    else if otype == "OPR_ACCVGPR" || otype == "OPR_SRC_ACCVGPR" then
      let (_, ag, _) := decodeVsrcOrVdst val regCnt fieldBits true true maxSgpr
      curAg := ag
    else if otype == "OPR_VGPR" || otype == "OPR_SRC_VGPR" || otype == "OPR_SRC_VGPR_OR_INLINE" then
      let (vg, _, _) := decodeVsrcOrVdst val regCnt fieldBits false allow512 maxSgpr
      curVg := vg
    else if otype == "OPR_VGPR_OR_ACCVGPR" || otype == "OPR_SRC_VGPR_OR_ACCVGPR" ||
            otype == "OPR_SRC_VGPR_OR_ACCVGPR_OR_CONST" then
      if ldsBit && fname == "VDATA" && op.output then
        continue
      let isAcc :=
        if encName == "VOP3P_MFMA" || encName == "ENC_VOP3PX2" then
          if fname == "VDST" || fname == "SRC2" then accCd != 0
          else if fname == "SRC0" then (accGlobal &&& 0x1) != 0
          else if fname == "SRC1" then (accGlobal &&& 0x2) != 0
          else false
        else if encName == "ENC_DS" || encName == "ENC_MUBUF" || encName == "ENC_MTBUF" ||
                encName == "ENC_FLAT" || encName == "ENC_FLAT_GLBL" ||
                encName == "ENC_FLAT_GLOBAL" || encName == "ENC_FLAT_SCRATCH" then
          (accGlobal != 0) && (fname == "VDST" || fname == "VDATA" || fname == "DATA" ||
                               fname == "DATA0" || fname == "DATA1")
        else false
      let (vg, ag, _) := decodeVsrcOrVdst val regCnt fieldBits isAcc allow512 maxSgpr
      curVg := vg
      curAg := ag
    else if otype == "OPR_VGPR_OR_LDS" then
      if !ldsBit then
        let (vg, _, _) := decodeVsrcOrVdst val regCnt fieldBits false false maxSgpr
        curVg := vg
    else if otype == "OPR_SDST" || otype == "OPR_SDST_NOVCC" || otype == "OPR_SREG" ||
            otype == "OPR_SREG_NOVCC" || otype == "OPR_SMEM_OFFSET" then
      if encName == "ENC_SMEM" && fname == "SOFFSET" &&
         enc.fields.contains "SOFFSET_EN" && getField "SOFFSET_EN" == 0 then
        curSg := []
      else
        curSg := decodeSregCode val regCnt maxSgpr
    else if otype == "OPR_SSRC" || otype == "OPR_SSRC_NOLIT" || otype == "OPR_SSRC_LANESEL" then
      if encName == "ENC_MUBUF" && fname == "SRSRC" then
        curSg := decodeSregCode (val <<< 2) (max 4 regCnt) maxSgpr
      else
        curSg := decodeSregCode val regCnt maxSgpr
    else if otype == "OPR_SRC" || otype == "OPR_SRC_NOLIT" ||
            otype == "OPR_SRC_SIMPLE" || otype == "OPR_SRC_NOLDS" then
      let (vg, ag, sg) := decodeVsrcOrVdst val regCnt fieldBits false allow512 maxSgpr
      curVg := vg; curAg := ag; curSg := sg
    else if otype == "OPR_SDST_EXEC" || otype == "OPR_SDST_M0" || otype == "OPR_SDST_NULL" ||
            otype == "OPR_VCC" || otype == "OPR_SSRC_SPECIAL_SCC" || otype == "OPR_PC" ||
            otype == "OPR_GPUMEM" || otype == "OPR_DSMEM" || otype == "OPR_FLAT_SCRATCH" then
      continue

    let mut opIn := op.input
    let mut opOut := op.output
    if isAtomic && !glcOrSc0 && (fname == "VDST" || fname == "VDATA" || fname == "SDATA" || fname == "DATA0") then
      opOut := false
      if fname == "VDST" || (encName == "ENC_SMEM" && (m.contains "_inc" || m.contains "_dec")) then
        opIn := false

    if opIn then
      rVg := rVg ++ curVg; rAg := rAg ++ curAg; rSg := rSg ++ curSg
    if opOut then
      wVg := wVg ++ curVg; wAg := wAg ++ curAg; wSg := wSg ++ curSg

  if (encName == "ENC_FLAT_GLBL" || encName == "ENC_FLAT_GLOBAL" ||
      encName == "ENC_FLAT_SCRATCH") && enc.fields.contains "SADDR" then
    let saddr := getField "SADDR"
    if saddr ≤ maxSgpr then
      rSg := rSg ++ [saddr, saddr + 1]

  let rv := dedupNat rVg
  let wv := dedupNat wVg
  let ra := dedupNat rAg
  let wa := dedupNat wAg
  let rs := dedupNat rSg
  let ws := dedupNat wSg

  let rSb := (rv ++ ra.map (· + sbAgprOffset) ++ rs.map (· + sbSgprOffset)).toArray
  let wSb := (wv ++ wa.map (· + sbAgprOffset) ++ ws.map (· + sbSgprOffset)).toArray

  let mut waitVm := 65535
  let mut waitLg := 65535
  let mut waitExp := 7
  let mut waitVs := 65535
  let mut isWaitVs := false
  if m == "s_waitcnt" && enc.hasSimm16Field then
    let (vm, lg, ex) :=
      if isRdna3 then decodeWaitcntSimm16Rdna3 (getField "SIMM16")
      else decodeWaitcntSimm16 (getField "SIMM16")
    waitVm := vm; waitLg := lg; waitExp := ex
  else if m == "s_waitcnt_vscnt" && enc.hasSimm16Field then
    waitVs := decodeWaitcntVscntRdna3 (getField "SIMM16")
    isWaitVs := true

  let mut ldsOff := 0
  let mut ldsWidth := 0
  let mut dsAddr : Option Nat := none
  if encName == "ENC_DS" then
    let off0 := getField "OFFSET0"
    let off1 := getField "OFFSET1"
    let isTwoOff := m.contains "read2" || m.contains "write2" || m.contains "wrxchg2"
    dsAddr := some (getField "ADDR")
    if m.contains "b128" || m.contains "b96" then ldsWidth := 16
    else if m.contains "b64" then ldsWidth := 8
    else if m.contains "b32" then ldsWidth := 4
    else if m.contains "b16" || m.contains "u16" || m.contains "i16" then ldsWidth := 2
    else if m.contains "b8" || m.contains "u8" || m.contains "i8" then ldsWidth := 1
    else ldsWidth := 4
    if isTwoOff then
      let scale := if m.contains "st64" then ldsWidth * 64 else ldsWidth
      ldsOff := off0 * scale
    else
      ldsOff := (off1 <<< 8) ||| off0

  return {
    readSb := rSb, writeSb := wSb
    readVgprs := rv.toArray, writeVgprs := wv.toArray
    readAgprs := ra.toArray, writeAgprs := wa.toArray
    readSgprs := rs.toArray, writeSgprs := ws.toArray
    ldsBit := ldsBit, waitVmcnt := waitVm, waitLgkmcnt := waitLg, waitExpcnt := waitExp
    waitVscnt := waitVs, isWaitVscnt := isWaitVs
    ldsOffset := ldsOff, ldsWidthBytes := ldsWidth, dsAddrVgpr := dsAddr
  }

def Cdna3XmlDecoder.decodeOne (dec : Cdna3XmlDecoder) (code : ByteArray) (offset baseVaddr : Nat) :
    DecodedInstr := Id.run do
  let pc := baseVaddr + offset
  if offset + 4 > code.size then
    return {
      pc := pc, size := code.size - offset, rawWords := #[]
      mnemonic := "unknown_trunc", encodingName := "UNKNOWN", opcode := 0
      cdna3Group := "other", counter := "none"
      readsLds := false, writesLds := false, writesHbm := false, isScratch := false
      isBranch := false, isCondBranch := false, isIndirectBranch := false, isTerminator := false
      isMfma := false, isWaitcnt := false, isBarrier := false
      branchTarget := none, waitVmcnt := 65535, waitLgkmcnt := 65535, waitExpcnt := 7
      readSb := #[], writeSb := #[], readVgprs := #[], writeVgprs := #[]
      readAgprs := #[], writeAgprs := #[], readSgprs := #[], writeSgprs := #[]
      decodedOk := false, asmText := ".long trunc"
    }

  let w0 := readU32LE code offset
  let w1 := if offset + 8 ≤ code.size then readU32LE code (offset + 4) else 0
  let w2 := if offset + 12 ≤ code.size then readU32LE code (offset + 8) else 0
  let w3 := if offset + 16 ≤ code.size then readU32LE code (offset + 12) else 0
  let qword64 : Nat := w0 ||| (w1 <<< 32)
  let qword128 : Nat := qword64 ||| (w2 <<< 64) ||| (w3 <<< 96)

  for enc in dec.encMatchers do
    if !(enc.idsLo.contains (w0 &&& enc.maskLo)) then
      continue
    if enc.bitCount == 64 && offset + 8 > code.size then
      continue
    if enc.bitCount == 128 && offset + 16 > code.size then
      continue
    if enc.bitCount == 128 && enc.name == "ENC_VOP3PX2" && ((w2 >>> 23) &&& 0x1FF) != 0x1A7 then
      continue
    if !enc.hasOpField then
      continue
    let q : Nat :=
      if enc.bitCount == 128 then qword128
      else if enc.bitCount == 64 then qword64
      else w0
    let opVal := extractBitRangesNat q enc.opRanges
    let some cands := dec.lookup.get? (enc.name, opVal) | continue

    let mut matched? : Option (SpecInstr × SpecInstrEnc) := none
    let mut condCache : List (String × Bool) := []
    for (condName, ins, ie) in cands do
      let mut passed := false
      match condCache.find? (·.1 == condName) with
      | some (_, b) => passed := b
      | none =>
          let res :=
            match enc.conditions.get? condName with
            | none => true
            | some expr => evalCondAst expr (enc.getField q)
          condCache := (condName, res) :: condCache
          passed := res
      if passed then
        matched? := some (ins, ie)
        break

    let some (ins, ie) := matched? | continue
    let size := enc.bitCount / 8
    let rawWords :=
      if size == 16 then #[w0, w1, w2, w3]
      else if size == 8 then #[w0, w1]
      else #[w0]
    let isRdna3 := dec.archName.contains "RDNA" || dec.archName.contains "rdna"
    let info := decodeOperands enc q ins ie isRdna3

    let branchTarget? : Option Nat :=
      if ins.isBranch && !ins.isIndBranch && enc.hasSimm16Field then
        let rawSimm := extractBitRangesNat q enc.simm16Ranges
        some (decodeBranchTarget pc rawSimm)
      else none

    let m := ins.name
    let asmText :=
      if m == "s_waitcnt" then Id.run do
        let mut parts : List String := []
        if info.waitVmcnt < 65535 then parts := parts ++ [s!"vmcnt({info.waitVmcnt})"]
        if info.waitExpcnt < 7 then parts := parts ++ [s!"expcnt({info.waitExpcnt})"]
        if info.waitLgkmcnt < 65535 then parts := parts ++ [s!"lgkmcnt({info.waitLgkmcnt})"]
        return "s_waitcnt " ++ (if parts.isEmpty then "0" else String.intercalate " " parts)
      else if m == "s_waitcnt_vscnt" && enc.hasSimm16Field then
        let vsc := decodeWaitcntVscntRdna3 (extractBitRangesNat q enc.simm16Ranges)
        s!"s_waitcnt_vscnt null, {vsc}"
      else
        match branchTarget? with
        | some bt => s!"{m} 0x{toHex bt}"
        | none => m

    return {
      pc := pc, size := size, rawWords := rawWords
      mnemonic := m, encodingName := enc.name, opcode := opVal
      cdna3Group := ins.cdna3Group, counter := ins.counter
      readsLds := ins.readsLds, writesLds := ins.writesLds
      writesHbm := ins.writesHbm, isScratch := ins.isScratch
      isBranch := ins.isBranch, isCondBranch := ins.isCondBranch
      isIndirectBranch := ins.isIndBranch, isTerminator := ins.isTerminator
      isMfma := ins.isMfma, isWaitcnt := ins.isWaitcnt, isBarrier := ins.isBarrier
      branchTarget := branchTarget?
      waitVmcnt := info.waitVmcnt, waitLgkmcnt := info.waitLgkmcnt, waitExpcnt := info.waitExpcnt
      waitVscnt := info.waitVscnt, isWaitVscnt := info.isWaitVscnt, isRdna3 := isRdna3
      readSb := info.readSb, writeSb := info.writeSb
      readVgprs := info.readVgprs, writeVgprs := info.writeVgprs
      readAgprs := info.readAgprs, writeAgprs := info.writeAgprs
      readSgprs := info.readSgprs, writeSgprs := info.writeSgprs
      ldsBit := info.ldsBit, ldsOffset := info.ldsOffset
      ldsWidthBytes := info.ldsWidthBytes, dsAddrVgpr := info.dsAddrVgpr
      decodedOk := true, asmText := asmText
    }

  return {
    pc := pc, size := 4, rawWords := #[w0]
    mnemonic := s!"unk_0x{toHexPad w0 8}", encodingName := "UNKNOWN", opcode := 0
    cdna3Group := "other", counter := "none"
    readsLds := false, writesLds := false, writesHbm := false, isScratch := false
    isBranch := false, isCondBranch := false, isIndirectBranch := false, isTerminator := false
    isMfma := false, isWaitcnt := false, isBarrier := false
    branchTarget := none, waitVmcnt := 65535, waitLgkmcnt := 65535, waitExpcnt := 7
    readSb := #[], writeSb := #[], readVgprs := #[], writeVgprs := #[]
    readAgprs := #[], writeAgprs := #[], readSgprs := #[], writeSgprs := #[]
    decodedOk := false, asmText := s!".long 0x{toHexPad w0 8}"
  }

-- ---------------------------------------------------------------------------
-- ELF64 Reader & `.co` Code Object Kernel Decoder
-- ---------------------------------------------------------------------------

private structure ElfShdr where
  nameIdx : Nat
  type : Nat
  addr : Nat
  offset : Nat
  size : Nat
  entsize : Nat
  deriving Inhabited

private def parseShdr (bs : ByteArray) (off : Nat) : ElfShdr :=
  {
    nameIdx := readU32LE bs off
    type := readU32LE bs (off + 4)
    addr := readU64LE bs (off + 16)
    offset := readU64LE bs (off + 24)
    size := readU64LE bs (off + 32)
    entsize := readU64LE bs (off + 56)
  }

private def maxRegUsed (instrs : Array DecodedInstr)
    (getR getW : DecodedInstr → Array Nat) : Nat := Id.run do
  let mut best : Option Nat := none
  for ins in instrs do
    for r in getR ins do
      best := some (match best with | some cur => max cur r | none => r)
    for w in getW ins do
      best := some (match best with | some cur => max cur w | none => w)
  return match best with | some m => m + 1 | none => 0

/-- Unwraps a `__CLANG_OFFLOAD_BUNDLE__` container (used e.g. by HIP fat binaries in `mla_opus`)
to its embedded `amdgcn` ELF64 code object slice and byte offset; returns `(raw, 0)` on plain ELF. -/
private def unwrapClangOffloadBundle (raw : ByteArray) : ByteArray × Nat := Id.run do
  let magic := "__CLANG_OFFLOAD_BUNDLE__".toUTF8
  if raw.size < 32 then return (raw, 0)
  for i in [0 : magic.size] do
    if raw.get! i != magic.get! i then return (raw, 0)
  let numBundles := readU64LE raw 24
  let mut off := 32
  for _ in [0 : numBundles] do
    if off + 24 > raw.size then break
    let boff := readU64LE raw off
    let bsz := readU64LE raw (off + 8)
    let tlen := readU64LE raw (off + 16)
    off := off + 24
    if off + tlen > raw.size then break
    let tripleBytes := raw.extract off (off + tlen)
    off := off + tlen
    if bsz ≥ 64 && boff + bsz ≤ raw.size && byteArrayContainsAscii tripleBytes "amdgcn" then
      return (raw.extract boff (boff + bsz), boff)
  return (raw, 0)

def decodeAmdgpuCoWithDecoder (dec : Cdna3XmlDecoder) (coPath : System.FilePath) :
    IO (Array DecodedKernel) := do
  let rawData ← IO.FS.readBinFile coPath
  let (data, bundleOff) := unwrapClangOffloadBundle rawData
  if data.size < 64 || data.get! 0 != 0x7F || data.get! 1 != 69 ||
     data.get! 2 != 76 || data.get! 3 != 70 || data.get! 4 != 2 || data.get! 5 != 1 then
    throw (IO.userError s!"{coPath} is not a 64-bit little-endian ELF binary")
  let eMachine := readU16LE data 0x12
  if eMachine != emAmdgpu then
    throw (IO.userError s!"{coPath} ELF e_machine={eMachine}, expected {emAmdgpu} (EM_AMDGPU)")
  let eFlags := readU32LE data 0x30
  let isGfx1100 := (eFlags &&& 0xFF) == rdna3MachGfx1100
  let mut isGfx950 := (eFlags &&& 0xFF) == cdna4MachGfx950

  let eShoff := readU64LE data 0x28
  let eShentsize := readU16LE data 0x3A
  let eShnum := readU16LE data 0x3C
  let eShstrndx := readU16LE data 0x3E
  let mut shdrs : Array ElfShdr := Array.mkEmpty eShnum
  for i in List.range eShnum do
    shdrs := shdrs.push (parseShdr data (eShoff + i * eShentsize))
  let shstr := shdrs[eShstrndx]!
  let mut secs : Std.HashMap String ElfShdr := Std.HashMap.emptyWithCapacity eShnum
  for sh in shdrs do
    let nm := readCString data (shstr.offset + sh.nameIdx)
    secs := secs.insert nm sh

  let some textSh := secs.get? ".text"
    | throw (IO.userError s!"{coPath} missing .text section")
  let textVaddr := textSh.addr
  let textBytes := data.extract textSh.offset (textSh.offset + textSh.size)

  -- Parse NT_AMDGPU_METADATA from .note
  let mut noteKernels : Array MsgPackVal := #[]
  if let some nsh := secs.get? ".note" then
    let ndata := data.extract nsh.offset (nsh.offset + nsh.size)
    if !isGfx950 && byteArrayContainsAscii ndata "gfx950" then
      isGfx950 := true
    let mut off := 0
    while off + 12 ≤ ndata.size do
      let namesz := readU32LE ndata off
      let descsz := readU32LE ndata (off + 4)
      let ntype := readU32LE ndata (off + 8)
      off := off + 12
      let nnameRaw := readCString ndata off
      off := off + ((namesz + 3) / 4) * 4
      let desc := ndata.extract off (off + descsz)
      off := off + ((descsz + 3) / 4) * 4
      if ntype == ntAmdgpuMetadata && nnameRaw.contains "AMDGPU" then
        match unpackMsgPack desc 0 with
        | .ok (meta_, _) =>
            if let some arr := (meta_.getKey? "amdhsa.kernels").bind (·.asArray?) then
              noteKernels := arr
        | .error e => throw (IO.userError s!"MsgPack error in {coPath}: {e}")
  let targetArch :=
    if isGfx1100 then "gfx1100"
    else if isGfx950 then "gfx950"
    else "gfx942"

  -- Parse .symtab symbols (.kd descriptors, FUNC entries, code labels)
  let mut kdBySym : Std.HashMap String (Nat × ElfShdr) := Std.HashMap.emptyWithCapacity 8
  let mut funcSyms : Std.HashMap String (Nat × Nat) := Std.HashMap.emptyWithCapacity 8
  let mut labelsByPc : Std.HashMap Nat String := Std.HashMap.emptyWithCapacity 32
  if let (some symsh, some strsh) := (secs.get? ".symtab", secs.get? ".strtab") then
    let entsz := if symsh.entsize == 0 then 24 else symsh.entsize
    let count := symsh.size / entsz
    for j in List.range count do
      let recOff := symsh.offset + j * entsz
      let stName := readU32LE data recOff
      let stInfo := (data.get! (recOff + 4)).toNat
      let stShndx := readU16LE data (recOff + 6)
      let stValue := readU64LE data (recOff + 8)
      let stSize := readU64LE data (recOff + 16)
      let nm := readCString data (strsh.offset + stName)
      if nm.isEmpty then continue
      let stype := stInfo &&& 0xF
      if nm.endsWith ".kd" && 0 < stShndx && stShndx < shdrs.size then
        kdBySym := kdBySym.insert nm (stValue, shdrs[stShndx]!)
      else if stype == sttFunc then
        funcSyms := funcSyms.insert nm (stValue, stSize)
      else if stype == 0 && textVaddr ≤ stValue && stValue < textVaddr + textBytes.size then
        labelsByPc := labelsByPc.insert stValue nm

  let stem := coPath.fileStem.getD "kernel"
  if noteKernels.isEmpty then
    noteKernels := #[.map #[(.str ".name", .str stem), (.str ".symbol", .str s!"{stem}.kd")]]

  let mut outKernels : Array DecodedKernel := Array.mkEmpty noteKernels.size
  for nk in noteKernels do
    let kname := (nk.getKey? ".name" |>.bind (·.asString?)).getD stem
    let ksym := (nk.getKey? ".symbol" |>.bind (·.asString?)).getD s!"{kname}.kd"
    let wf := (nk.getKey? ".wavefront_size" |>.bind (·.asNat?)).getD (if isGfx1100 then 32 else 64)

    let mut entryVaddr := textVaddr
    let mut accumOffset? : Option Nat := none
    let mut kdTotalVec? : Option Nat := none
    let mut rsrc2Val : Nat := 0
    let mut kpropsVal : Nat := 0
    if let some (kdVaddr, kdSh) := kdBySym.get? ksym then
      let kdOff := kdSh.offset + (kdVaddr - kdSh.addr)
      let entryDelta := readI64LE data (kdOff + 0x10)
      let rsrc3 := readU32LE data (kdOff + 0x2C)
      let rsrc1 := readU32LE data (kdOff + 0x30)
      rsrc2Val := readU32LE data (kdOff + 0x34)
      kpropsVal := readU16LE data (kdOff + 0x38)
      entryVaddr := Int.toNat (Int.ofNat kdVaddr + entryDelta)
      if isGfx1100 then
        accumOffset? := none
        kdTotalVec? := some (((rsrc1 &&& 0x3F) + 1) * rdna3VgprEncodingGranule wf)
      else
        accumOffset? := some (((rsrc3 &&& 0x3F) + 1) * 4)
        kdTotalVec? := some (((rsrc1 &&& 0x3F) + 1) * 8)
    else if let some (fv, _) := funcSyms.get? kname then
      entryVaddr := fv

    let noteArgCount :=
      (nk.getKey? ".args" |>.bind (·.asArray?) |>.map (·.size)).getD 0

    let funcSymVaddr? := (funcSyms.get? kname).map (·.1)
    let funcSize := (funcSyms.get? kname).map (·.2) |>.getD 0
    let startOff := if entryVaddr ≥ textVaddr then entryVaddr - textVaddr else 0
    let endOff :=
      if funcSize > 0 then min textBytes.size (startOff + funcSize)
      else textBytes.size

    let mut rawInstrs : Array DecodedInstr := #[]
    let mut off := startOff
    let mut seenTerm := false
    while off + 4 ≤ endOff do
      let w0 := readU32LE textBytes off
      if seenTerm && (w0 == 0x00000000 || w0 == 0xBF9F0000) then
        let mut allPad := true
        let mut p := off
        while p + 4 ≤ endOff do
          let rw := readU32LE textBytes p
          if rw != 0x00000000 && rw != 0xBF9F0000 then
            allPad := false
            break
          p := p + 4
        if allPad then break
      let ins := dec.decodeOne textBytes off textVaddr
      if ins.isTerminator then seenTerm := true
      rawInstrs := rawInstrs.push ins
      off := off + max 4 ins.size

    let wordCnt := (off - startOff) / 4
    let mut rawTextWords : Array Nat := Array.mkEmpty wordCnt
    for wi in List.range wordCnt do
      rawTextWords := rawTextWords.push (readU32LE textBytes (startOff + wi * 4))

    let usedV := maxRegUsed rawInstrs (·.readVgprs) (·.writeVgprs)
    let usedA := maxRegUsed rawInstrs (·.readAgprs) (·.writeAgprs)
    let usedS := maxRegUsed rawInstrs (·.readSgprs) (·.writeSgprs)

    let noteVgpr := (nk.getKey? ".vgpr_count" |>.bind (·.asNat?)).getD 0
    let noteAgpr := (nk.getKey? ".agpr_count" |>.bind (·.asNat?)).getD 0
    let noteSgpr := (nk.getKey? ".sgpr_count" |>.bind (·.asNat?)).getD 0
    let totalVec := max noteVgpr (kdTotalVec?.getD 0)

    let (elfVgpr, elfAgpr) :=
      if noteAgpr > 0 && totalVec ≥ noteAgpr then
        (max (totalVec - noteAgpr) (accumOffset?.getD 0), noteAgpr)
      else
        match accumOffset? with
        | some ao =>
            if totalVec ≥ ao then
              let ea := if usedA > 0 then totalVec - ao else 0
              let ev := if ea == 0 then totalVec else ao
              (ev, ea)
            else (totalVec, noteAgpr)
        | none => (totalVec, noteAgpr)

    let undec := rawInstrs.filterMap fun ins =>
      if !ins.decodedOk then some (ins.pc, ins.rawWords[0]?.getD 0) else none
    let decRate :=
      if rawInstrs.isEmpty then 1.0
      else ((rawInstrs.size - undec.size).toFloat) / (rawInstrs.size.toFloat)

    outKernels := outKernels.push {
      sourcePath := coPath
      kernelName := kname
      targetArch := targetArch
      elfVgprCount := elfVgpr
      elfAgprCount := elfAgpr
      elfSgprCount := noteSgpr
      accumOffset := accumOffset?
      usedVgprs := usedV
      usedAgprs := usedA
      usedSgprs := usedS
      ldsBytes := (nk.getKey? ".group_segment_fixed_size" |>.bind (·.asNat?)).getD 0
      scratchBytes := (nk.getKey? ".private_segment_fixed_size" |>.bind (·.asNat?)).getD 0
      kernargBytes := (nk.getKey? ".kernarg_segment_size" |>.bind (·.asNat?)).getD 0
      kernargArgCount := noteArgCount
      rsrc2 := rsrc2Val
      kernelCodeProperties := kpropsVal
      wavefrontSize := wf
      maxFlatWorkgroupSize := (nk.getKey? ".max_flat_workgroup_size" |>.bind (·.asNat?)).getD 256
      textVaddr := textVaddr
      entryVaddr := entryVaddr
      textFileOffset := bundleOff + textSh.offset + startOff
      funcSymVaddr := funcSymVaddr?
      codeSizeBytes := off - startOff
      rawTextWords := rawTextWords
      decodedInstrs := rawInstrs
      undecodedPcs := undec
      labelNames := labelsByPc
      decodeRate := decRate
    }

  return outKernels

def peekAmdgpuElfArch (coPath : System.FilePath) : IO String := do
  let rawData ← IO.FS.readBinFile coPath
  let (data, _) := unwrapClangOffloadBundle rawData
  if data.size < 64 || data.get! 0 != 0x7F || data.get! 1 != 69 ||
     data.get! 2 != 76 || data.get! 3 != 70 || data.get! 4 != 2 || data.get! 5 != 1 then
    throw (IO.userError s!"{coPath} is not a 64-bit little-endian ELF binary")
  let eMachine := readU16LE data 0x12
  if eMachine != emAmdgpu then
    throw (IO.userError s!"{coPath} ELF e_machine={eMachine}, expected {emAmdgpu} (EM_AMDGPU)")
  let eFlags := readU32LE data 0x30
  let low := eFlags &&& 0xFF
  if low == rdna3MachGfx1100 then return "gfx1100"
  if low == cdna4MachGfx950 then return "gfx950"
  if byteArrayContainsAscii data "gfx950" then return "gfx950"
  return "gfx942"

def decodeAmdgpuCo (coPath isaTable : System.FilePath) : IO (Array DecodedKernel) := do
  let dec ← loadCdna3XmlDecoder isaTable
  decodeAmdgpuCoWithDecoder dec coPath

end OpLeanTool
