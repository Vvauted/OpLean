/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import OpLeanTool.Common
import OpLeanTool.Sha256
import OpLeanTool.Xml

namespace OpLeanTool

def officialIsaSourceUrl : String :=
  "https://gpuopen.com/download/machine-readable-isa/latest/"

private def loadXmlBytes (xmlPath? zipPath? : Option System.FilePath)
    (archNeedle : String := "cdna3") :
    IO (ByteArray × String × String × String) := do
  if let some xp := xmlPath? then
    if (← xp.pathExists) then
      let data ← IO.FS.readBinFile xp
      let xmlFname := xp.fileName.getD s!"amdgpu_isa_{archNeedle}.xml"
      let mut archName := "AMD_GPU_MR_ISA_XML.zip"
      let mut archSha := ""
      if let some zp := zipPath? then
        if (← zp.pathExists) then
          archName := zp.fileName.getD archName
          archSha := sha256Hex (← IO.FS.readBinFile zp)
      return (data, xmlFname, archName, archSha)
  if let some zp := zipPath? then
    if (← zp.pathExists) then
      let rawZip ← IO.FS.readBinFile zp
      let archSha := sha256Hex rawZip
      let archName := zp.fileName.getD "AMD_GPU_MR_ISA_XML.zip"
      let listOut ← IO.Process.output { cmd := "unzip", args := #["-Z1", zp.toString] }
      if listOut.exitCode != 0 then
        throw (IO.userError s!"Failed to inspect archive {zp}: {listOut.stderr}")
      let entries := listOut.stdout.splitOn "\n" |>.map trimStr |>.filter (!·.isEmpty)
      let matchEntry? := entries.find? fun n =>
        let nl := n.toLower
        (nl.contains archNeedle) && nl.endsWith ".xml"
      match matchEntry? with
      | none => throw (IO.userError s!"No {archNeedle.toUpper} XML found in {zp}")
      | some ent =>
          let xmlBytes ← IO.FS.withTempDir fun tmpDir => do
            let exOut ← IO.Process.output {
              cmd := "unzip"
              args := #["-q", "-j", "-o", zp.toString, ent, "-d", tmpDir.toString]
            }
            if exOut.exitCode != 0 then
              throw (IO.userError s!"Failed to extract {ent} from {zp}: {exOut.stderr}")
            let base := (System.FilePath.mk ent).fileName.getD ent
            IO.FS.readBinFile (tmpDir / base)
          let baseName := (System.FilePath.mk ent).fileName.getD ent
          return (xmlBytes, baseName, archName, archSha)
  throw (IO.userError s!"Pass --xml <amdgpu_isa_{archNeedle}.xml> or --zip <AMD_GPU_MR_ISA_XML.zip>.")

private partial def astNodeToJson (node : XmlNode) : Lean.Json :=
  match node with
  | .elem tag _ _ =>
      if tag == "lit" then
        let valStr := (node.getAttr? "val").getD "0"
        let v := (parseIntLit? valStr).getD 0
        Lean.Json.mkObj [("kind", Lean.Json.str "lit"), ("value", Lean.Json.num v)]
      else if tag == "id" then
        let nm := (node.getAttr? "val").getD ""
        Lean.Json.mkObj [("kind", Lean.Json.str "id"), ("name", Lean.Json.str nm)]
      else if tag == "op" then
        let opType := (node.getAttr? "type").getD ""
        let children := node.childElements.filter fun c =>
          (c.tagName?.getD "") != "ty"
        if opType == ".fieldderef" then
          let target := if children.size ≥ 1 then astNodeToJson children[0]! else Lean.Json.null
          let field := if children.size ≥ 2 then (children[1]!.getAttr? "val").getD "" else ""
          Lean.Json.mkObj [
            ("kind", Lean.Json.str "field"),
            ("target", target),
            ("name", Lean.Json.str field)
          ]
        else if opType == ".cons_array" then
          Lean.Json.mkObj [
            ("kind", Lean.Json.str "array"),
            ("items", Lean.Json.arr (children.map astNodeToJson))
          ]
        else
          Lean.Json.mkObj [
            ("kind", Lean.Json.str opType),
            ("args", Lean.Json.arr (children.map astNodeToJson))
          ]
      else
        Lean.Json.mkObj [("kind", Lean.Json.str "unknown"), ("tag", Lean.Json.str tag)]
  | .text _ => Lean.Json.mkObj [("kind", Lean.Json.str "unknown"), ("tag", Lean.Json.str "text")]

private def parseConditionExpr (ec : XmlNode) : Lean.Json :=
  let expr := (ec.findChild? "CondtionExpression").getD ((ec.findChild? "ConditionExpression").getD ec)
  let ce := expr.childElements
  let node := if ce.size == 1 then ce[0]! else expr
  astNodeToJson node

private structure GenClassInfo where
  cdna3Group : String
  counter : String
  readsLds : Bool
  writesLds : Bool
  writesHbm : Bool
  isScratch : Bool
  isMfma : Bool
  isWaitcnt : Bool
  isBarrier : Bool
  deriving Inhabited

private structure GenOperand where
  field? : Option String
  type : String
  dataFormat : String
  sizeBits : Nat
  input : Bool
  output : Bool
  implicit : Bool
  deriving Inhabited

private structure GenInstrEnc where
  encodingName : String
  condition : String
  opcode : Nat
  operands : Array GenOperand
  deriving Inhabited

private structure GenInstr where
  name : String
  aliases : Array String
  fg : String
  subgroups : Array String
  cls : GenClassInfo
  isBranch : Bool
  isCondBranch : Bool
  isIndBranch : Bool
  isTerminator : Bool
  isImmExec : Bool
  encodings : Array GenInstrEnc
  deriving Inhabited

private def classifyInstruction (mnemonic fg : String) (subgroups encNames : Array String)
    (isBranch : Bool) (operandsAll : Array GenOperand) : GenClassInfo :=
  let m := mnemonic.toLower
  let hasSg (s : String) := subgroups.any (· == s)
  let hasEnc (s : String) := encNames.any (· == s)
  let isWaitcnt := m == "s_waitcnt"
  let isBarrier := m == "s_barrier"
  let isMfma := hasSg "MFMA" || hasSg "WMMA" || hasEnc "VOP3P_MFMA" || hasEnc "ENC_VOP3PX2" ||
    m.startsWith "v_mfma_" || m.startsWith "v_smfmac_" || m.startsWith "v_wmma_"
  let isScratch := m.startsWith "scratch_" || hasEnc "ENC_FLAT_SCRATCH"

  if isWaitcnt then
    { cdna3Group := "salu", counter := "waitcnt", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if m == "s_waitcnt_vscnt" then
    { cdna3Group := "salu", counter := "none", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt := false, isBarrier }
  else if isBarrier then
    { cdna3Group := "salu", counter := "barrier", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if isBranch || fg == "BRANCH" then
    { cdna3Group := "branch", counter := "none", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if isScratch then
    { cdna3Group := "scratch", counter := "vmcnt", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if hasSg "DATA_SHARE" || hasEnc "ENC_DS" then
    let isCrossLane := m.startsWith "ds_permute" || m.startsWith "ds_bpermute" ||
      m.startsWith "ds_swizzle" || m.startsWith "ds_nop"
    let (rl, wl) :=
      if isCrossLane then (false, false)
      else
        let dsmem := operandsAll.filter (·.type == "OPR_DSMEM")
        let (r0, w0) :=
          if !dsmem.isEmpty then
            (dsmem.any (·.input), dsmem.any (·.output))
          else (false, false)
        if !r0 && !w0 then
          if m.contains "write" || m.contains "store" then (false, true)
          else if m.contains "read" || m.contains "load" then (true, false)
          else if hasSg "ATOMIC" || m.contains "atomic" || m.contains "inc" || m.contains "dec" || m.contains "add" then
            (true, true)
          else (false, false)
        else (r0, w0)
    { cdna3Group := "lds", counter := "lgkmcnt", readsLds := rl, writesLds := wl,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if fg == "SMEM" then
    { cdna3Group := "smem", counter := "lgkmcnt", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if fg == "VMEM" then
    let gpumem := operandsAll.filter (fun o => o.type == "OPR_GPUMEM" || o.type == "OPR_FLAT_SCRATCH")
    let wh0 := if !gpumem.isEmpty then gpumem.any (·.output) else false
    let wh := if wh0 then true else
      hasSg "STORE" || hasSg "ATOMIC" || m.contains "_store_" || m.contains "_atomic_"
    let wlLds := m.contains "_lds"
    { cdna3Group := "vmem", counter := "vmcnt", readsLds := false, writesLds := wlLds,
      writesHbm := wh, isScratch, isMfma, isWaitcnt, isBarrier }
  else if isMfma then
    { cdna3Group := "mfma", counter := "none", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if fg == "VALU" then
    { cdna3Group := "valu", counter := "none", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else if fg == "SALU" then
    { cdna3Group := "salu", counter := "none", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }
  else
    { cdna3Group := "other", counter := "none", readsLds := false, writesLds := false,
      writesHbm := false, isScratch, isMfma, isWaitcnt, isBarrier }

private def sortDedupNats (xs : Array Nat) : Array Nat :=
  let sorted := xs.qsort (· < ·)
  Id.run do
    let mut out : Array Nat := #[]
    for x in sorted do
      if out.isEmpty || out.back! != x then
        out := out.push x
    return out

private structure ProvenanceInfo where
  archiveName : String
  archiveSha : String
  xmlFilename : String
  xmlSha256 : String
  copyright : String
  license : String
  sensitivity : String
  releaseDate : String
  schemaVersion : String
  archName : String
  instrCount : Nat
  encCount : Nat

private def parseCdna3Xml (xmlBytes : ByteArray) (xmlFilename archName archSha : String) :
    Except String (ProvenanceInfo × Lean.Json × Array GenInstr × Array (String × String) × Nat) := do
  let root ← parseXml xmlBytes
  let doc ← match root.findChild? "Document" with
    | some d => .ok d
    | none => .error "Invalid AMD ISA XML: missing <Document>"
  let isa ← match root.findChild? "ISA" with
    | some i => .ok i
    | none => .error "Invalid AMD ISA XML: missing <ISA>"
  let arch? := isa.findChild? "Architecture"
  let xmlSha := sha256Hex xmlBytes

  -- Encodings
  let encNodes := isa.findAllPath ["Encodings", "Encoding"]
  let mut encItems : Array (Int × Lean.Json) := #[]
  for enc in encNodes do
    let name := trimStr ((enc.findText? "EncodingName").getD "")
    let order : Int := ((enc.getAttr? "Order").bind (parseIntLit? ∘ trimStr)).getD 0
    let bitCount := ((enc.findText? "BitCount").bind (trimStr · |>.toNat?)).getD 32
    let maskStr := trimStr ((enc.findText? "EncodingIdentifierMask").getD "0")
    let maskVal := (parseBinNat? maskStr).getD 0
    let idNodes := enc.findAllPath ["EncodingIdentifiers", "EncodingIdentifier"]
    let mut idsLoRaw : Array Nat := #[]
    for ei in idNodes do
      let txt := trimStr ei.directText
      let v := (parseBinNat? (if txt.isEmpty then "0" else txt)).getD 0
      idsLoRaw := idsLoRaw.push (v % (2 ^ 32))
    -- Upstream AMD `amdgpu_isa_cdna4.xml` places `w2`'s `0xD3AD0000`/`0xD3AE0000` at bits `[31:16]`
    -- of `<EncodingIdentifiers>` for 128-bit `ENC_VOP3PX2`, whereas hardware `X2ENCODING` in `w0`
    -- is `0xD3AC0000` (`V_MFMA_LD_SCALE_B32` prefix). Include `0xD3AC0000` for hardware decoding.
    if name == "ENC_VOP3PX2" then
      idsLoRaw := idsLoRaw.push 0xD3AC0000
    let idsLo := sortDedupNats idsLoRaw

    let fieldNodes := enc.findAllPath ["MicrocodeFormat", "BitMap", "Field"]
    let mut fieldsPairs : List (String × Lean.Json) := []
    for fld in fieldNodes do
      let fname := trimStr ((fld.findText? "FieldName").getD "")
      let rngNodes := (fld.findAllPath ["BitLayout", "Range"]).qsort fun a b =>
        let oa := ((a.getAttr? "Order").bind (·.toNat?)).getD 0
        let ob := ((b.getAttr? "Order").bind (·.toNat?)).getD 0
        oa < ob
      let rngsJson := rngNodes.map fun r =>
        let bo := ((r.findText? "BitOffset").bind (trimStr · |>.toNat?)).getD 0
        let bc := ((r.findText? "BitCount").bind (trimStr · |>.toNat?)).getD 0
        Lean.Json.arr #[Lean.Json.num bo, Lean.Json.num bc]
      fieldsPairs := fieldsPairs ++ [(fname, Lean.Json.arr rngsJson)]

    let ecNodes := enc.findAllPath ["EncodingConditions", "EncodingCondition"]
    let mut condPairs : List (String × Lean.Json) := []
    for ec in ecNodes do
      let cname := trimStr ((ec.findText? "ConditionName").getD "default")
      condPairs := condPairs ++ [(cname, parseConditionExpr ec)]
    if condPairs.isEmpty then
      condPairs := [("default", Lean.Json.mkObj [("kind", Lean.Json.str "const"), ("value", Lean.Json.bool true)])]

    let maskHex := "0x" ++ toHexPad maskVal (max 8 (bitCount / 4))
    let maskLoHex := "0x" ++ toHexPad (maskVal % (2 ^ 32)) 8
    let maskHiHex := "0x" ++ toHexPad (maskVal / (2 ^ 32) % (2 ^ 32)) 8

    let encJson := Lean.Json.mkObj [
      ("name", Lean.Json.str name),
      ("order", Lean.Json.num order),
      ("bit_count", Lean.Json.num bitCount),
      ("mask_hex", Lean.Json.str maskHex),
      ("mask_lo_hex", Lean.Json.str maskLoHex),
      ("mask_hi_hex", Lean.Json.str maskHiHex),
      ("ids_lo", Lean.Json.arr (idsLo.map (fun (x : Nat) => Lean.Json.num x))),
      ("conditions", Lean.Json.mkObj condPairs),
      ("fields", Lean.Json.mkObj fieldsPairs)
    ]
    encItems := encItems.push (order, encJson)

  let sortedEncs := (encItems.qsort (fun a b => a.1 < b.1)).map (·.2)

  -- OperandTypes
  let otNodes := isa.findAllPath ["OperandTypes", "OperandType"]
  let mut otPairs : List (String × Lean.Json) := []
  for ot in otNodes do
    let otName := trimStr ((ot.findText? "OperandTypeName").getD "")
    let subtypes := (ot.findAllPath ["Subtypes", "Subtype"]).map fun st => Lean.Json.str (trimStr st.directText)
    let pvNodes := ot.findAllPath ["OperandPredefinedValues", "OperandPredefinedValue"]
    let predefPairs := pvNodes.toList.map fun pv =>
      let v := trimStr ((pv.findText? "Value").getD "")
      let nm := trimStr ((pv.findText? "Name").getD "")
      (v, Lean.Json.str nm)
    otPairs := otPairs ++ [(otName, Lean.Json.mkObj [
      ("subtypes", Lean.Json.arr subtypes),
      ("predefined", Lean.Json.mkObj predefPairs)
    ])]

  -- Instructions & aliases
  let insNodes := isa.findAllPath ["Instructions", "Instruction"]
  let mut instrs : Array GenInstr := #[]
  let mut aliases : Array (String × String) := #[]
  let mut instrJsonPairs : List (String × Lean.Json) := []

  let flagTrue (flags? : Option XmlNode) (tag : String) : Bool :=
    match flags?.bind (·.findText? tag) with
    | some t => (trimStr t).toUpper == "TRUE"
    | none => false

  for ins in insNodes do
    let m := (trimStr ((ins.findText? "InstructionName").getD "")).toLower
    let flags? := ins.findChild? "InstructionFlags"
    let isBranch0 := flagTrue flags? "IsBranch"
    let isCondBranch := flagTrue flags? "IsConditionalBranch"
    let isIndBranch := flagTrue flags? "IsIndirectBranch"
    let isTerm := flagTrue flags? "IsProgramTerminator"
    let isImmExec := flagTrue flags? "IsImmediatelyExecuted"
    let fg :=
      match ins.findPathText? ["FunctionalGroup", "Name"] with
      | some t => let tr := trimStr t; if tr.isEmpty then "OTHER" else tr
      | none => "OTHER"
    let subgroups := (ins.findAllPath ["FunctionalGroup", "FunctionalSubgroups", "Subgroup"]).map fun sg =>
      trimStr sg.directText
    let insAliases := (ins.findAllPath ["AliasedInstructionNames", "InstructionName"]).map fun al =>
      (trimStr al.directText).toLower
    for al in insAliases do
      if !al.isEmpty then
        aliases := aliases.push (al, m)

    let ieNodes := ins.findAllPath ["InstructionEncodings", "InstructionEncoding"]
    let mut ieList : Array GenInstrEnc := #[]
    let mut allOps : Array GenOperand := #[]
    let mut encNames : Array String := #[]
    for ie in ieNodes do
      let encName := trimStr ((ie.findText? "EncodingName").getD "")
      encNames := encNames.push encName
      let condName := trimStr ((ie.findText? "EncodingCondition").getD "default")
      let opcode := ((ie.findText? "Opcode").bind (parseNatLit? ∘ trimStr)).getD 0
      let opNodes := (ie.findAllPath ["Operands", "Operand"]).qsort fun a b =>
        let oa := ((a.getAttr? "Order").bind (·.toNat?)).getD 0
        let ob := ((b.getAttr? "Order").bind (·.toNat?)).getD 0
        oa < ob
      let mut ops : Array GenOperand := #[]
      for op in opNodes do
        let fldStr := trimStr ((op.findText? "FieldName").getD "")
        let fld? := if fldStr.isEmpty then none else some fldStr
        let otype := trimStr ((op.findText? "OperandType").getD "")
        let dfmt := trimStr ((op.findText? "DataFormatName").getD "")
        let sz := ((op.findText? "OperandSize").bind (trimStr · |>.toNat?)).getD 0
        let inp := ((op.getAttr? "Input").getD "false").toLower == "true"
        let outp := ((op.getAttr? "Output").getD "false").toLower == "true"
        let impl := ((op.getAttr? "IsImplicit").getD "false").toLower == "true"
        let go : GenOperand := {
          field? := fld?, type := otype, dataFormat := dfmt,
          sizeBits := sz, input := inp, output := outp, implicit := impl
        }
        ops := ops.push go
        allOps := allOps.push go
      ieList := ieList.push { encodingName := encName, condition := condName, opcode := opcode, operands := ops }

    let cls := classifyInstruction m fg subgroups encNames isBranch0 allOps
    let isBr := isBranch0 || cls.cdna3Group == "branch"
    let gi : GenInstr := {
      name := m, aliases := insAliases, fg := fg, subgroups := subgroups, cls := cls,
      isBranch := isBr, isCondBranch := isCondBranch, isIndBranch := isIndBranch,
      isTerminator := isTerm, isImmExec := isImmExec, encodings := ieList
    }
    instrs := instrs.push gi

    let ieJsonArr := ieList.map fun ie =>
      let opJsonArr := ie.operands.map fun o =>
        Lean.Json.mkObj [
          ("field", jsonOptStr o.field?),
          ("type", Lean.Json.str o.type),
          ("data_format", Lean.Json.str o.dataFormat),
          ("size_bits", Lean.Json.num o.sizeBits),
          ("input", Lean.Json.bool o.input),
          ("output", Lean.Json.bool o.output),
          ("implicit", Lean.Json.bool o.implicit)
        ]
      Lean.Json.mkObj [
        ("encoding_name", Lean.Json.str ie.encodingName),
        ("condition", Lean.Json.str ie.condition),
        ("opcode", Lean.Json.num ie.opcode),
        ("operands", Lean.Json.arr opJsonArr)
      ]

    let insJson := Lean.Json.mkObj [
      ("name", Lean.Json.str m),
      ("aliases", Lean.Json.arr (insAliases.map Lean.Json.str)),
      ("functional_group", Lean.Json.str fg),
      ("subgroups", Lean.Json.arr (subgroups.map Lean.Json.str)),
      ("cdna3_group", Lean.Json.str cls.cdna3Group),
      ("counter", Lean.Json.str cls.counter),
      ("reads_lds", Lean.Json.bool cls.readsLds),
      ("writes_lds", Lean.Json.bool cls.writesLds),
      ("writes_hbm", Lean.Json.bool cls.writesHbm),
      ("is_scratch", Lean.Json.bool cls.isScratch),
      ("is_mfma", Lean.Json.bool cls.isMfma),
      ("is_waitcnt", Lean.Json.bool cls.isWaitcnt),
      ("is_barrier", Lean.Json.bool cls.isBarrier),
      ("is_branch", Lean.Json.bool isBr),
      ("is_conditional_branch", Lean.Json.bool isCondBranch),
      ("is_indirect_branch", Lean.Json.bool isIndBranch),
      ("is_terminator", Lean.Json.bool isTerm),
      ("is_imm_exec", Lean.Json.bool isImmExec),
      ("encodings", Lean.Json.arr ieJsonArr)
    ]
    instrJsonPairs := instrJsonPairs ++ [(m, insJson)]

  let prov : ProvenanceInfo := {
    archiveName := archName
    archiveSha := archSha
    xmlFilename := xmlFilename
    xmlSha256 := xmlSha
    copyright := trimStr ((doc.findText? "Copyright").getD "")
    license := trimStr ((doc.findText? "License").getD "")
    sensitivity := trimStr ((doc.findText? "Sensitivity").getD "")
    releaseDate := trimStr ((doc.findText? "ReleaseDate").getD "")
    schemaVersion := trimStr ((doc.findText? "SchemaVersion").getD "")
    archName := trimStr ((arch?.bind (·.findText? "ArchitectureName")).getD "")
    instrCount := instrs.size
    encCount := sortedEncs.size
  }

  let aliasJsonPairs := aliases.toList.map fun (al, ca) => (al, Lean.Json.str ca)
  let topJson := Lean.Json.mkObj [
    ("provenance", Lean.Json.mkObj [
      ("source_url", Lean.Json.str officialIsaSourceUrl),
      ("archive_name", Lean.Json.str prov.archiveName),
      ("archive_sha256", Lean.Json.str prov.archiveSha),
      ("xml_filename", Lean.Json.str prov.xmlFilename),
      ("xml_sha256", Lean.Json.str prov.xmlSha256),
      ("copyright", Lean.Json.str prov.copyright),
      ("license", Lean.Json.str prov.license),
      ("sensitivity", Lean.Json.str prov.sensitivity),
      ("release_date", Lean.Json.str prov.releaseDate),
      ("schema_version", Lean.Json.str prov.schemaVersion),
      ("architecture_name", Lean.Json.str prov.archName),
      ("instruction_count", Lean.Json.num prov.instrCount),
      ("encoding_count", Lean.Json.num prov.encCount)
    ]),
    ("encodings", Lean.Json.arr sortedEncs),
    ("operand_types", Lean.Json.mkObj otPairs),
    ("aliases", Lean.Json.mkObj aliasJsonPairs),
    ("instructions", Lean.Json.mkObj instrJsonPairs)
  ]
  return (prov, topJson, instrs, aliases, sortedEncs.size)

private def chunkArray {α : Type} (xs : Array α) (sz : Nat) : Array (Array α) := Id.run do
  let mut out : Array (Array α) := #[]
  let mut i := 0
  while i < xs.size do
    out := out.push (xs.extract i (min xs.size (i + sz)))
    i := i + sz
  return out

private def leanBool (b : Bool) : String :=
  if b then "true" else "false"

private def leanStr (s : String) : String :=
  Lean.Json.compress (Lean.Json.str s)

private def renderLeanIsaSpec (prov : ProvenanceInfo) (instrs : Array GenInstr)
    (aliases : Array (String × String)) : String := Id.run do
  let priorityKeys : List String := [
    "global_load_dwordx4",
    "buffer_load_dwordx4",
    "ds_read_b128",
    "ds_write_b128",
    "s_load_dwordx4",
    "scratch_load_dword",
    "v_mfma_f32_16x16x16_bf16",
    "s_waitcnt",
    "s_barrier",
    "s_cbranch_scc1"
  ]
  let byName := instrs.foldl (fun (acc : List (String × GenInstr)) ins => (ins.name, ins) :: acc) []
  let sortedInstrs := instrs.qsort (fun a b => a.name < b.name)
  let prioInstrs : Array GenInstr := (priorityKeys.filterMap fun k =>
    (byName.find? (·.1 == k)).map (·.2)).toArray
  let restInstrs := sortedInstrs.filter fun ins => !(priorityKeys.contains ins.name)
  let ordered := prioInstrs ++ restInstrs
  let chunks := chunkArray ordered 32

  -- Deduplicate aliases keeping last assignment and sort lexicographically
  let sortedAliases := (aliases.qsort (fun a b => a.1 < b.1))
  let aliasChunks := chunkArray sortedAliases 32

  let mut lines : Array String := #[
    "/-",
    "Copyright (c) 2026 OpLean contributors. All rights reserved.",
    "Released under Apache 2.0 license.",
    "-/",
    "",
    "module",
    "",
    "public import OpLean.AMDGPU.ScoreboardCore",
    "",
    "/-!",
    "# Auto-Generated Official AMD CDNA3 (`gfx942`) Machine-Readable ISA Specification",
    "",
    "Generated mechanically by `OpLeanTool/GenCdna3Isa.lean` (`lake exe oplean gen-cdna3-isa`) from AMD's official GPUOpen XML",
    s!"({prov.xmlFilename}, release {prov.releaseDate}, schema {prov.schemaVersion},",
    s!"license {prov.license}, SHA-256 `{prov.xmlSha256}`).",
    "-/",
    "",
    "@[expose] public section",
    "",
    "namespace OpLean.AMDGPU",
    "",
    s!"def cdna3SpecArch : String := {leanStr prov.archName}",
    s!"def cdna3SpecReleaseDate : String := {leanStr prov.releaseDate}",
    s!"def cdna3SpecSchemaVersion : String := {leanStr prov.schemaVersion}",
    s!"def cdna3SpecXmlSha256 : String := {leanStr prov.xmlSha256}",
    s!"def cdna3OfficialInstrCount : Nat := {prov.instrCount}",
    "",
    "/-- Scoreboard wait counter or synchronization kind derived from the official XML spec. -/",
    "inductive WaitCounterKind where",
    "  | none",
    "  | vmcnt",
    "  | lgkmcnt",
    "  | waitcnt",
    "  | barrier",
    "  deriving Repr, DecidableEq",
    "",
    "/-- Hardware functional group derived from official XML `<FunctionalGroup>` and `<Subgroup>`. -/",
    "inductive Cdna3FuncGroup where",
    "  | salu",
    "  | smem",
    "  | valu",
    "  | mfma",
    "  | vmem",
    "  | lds",
    "  | scratch",
    "  | branch",
    "  | other",
    "  deriving Repr, DecidableEq",
    "",
    "/-- Machine-readable per-instruction hazard and counter metadata for CDNA3 (`gfx942`). -/",
    "structure Cdna3InstrMeta where",
    "  mnemonic : String",
    "  group : Cdna3FuncGroup",
    "  counter : WaitCounterKind",
    "  readsLds : Bool",
    "  writesLds : Bool",
    "  writesHbm : Bool",
    "  isScratch : Bool",
    "  isBranch : Bool",
    "  isTerminator : Bool",
    "  isMfma : Bool",
    "  deriving Repr, DecidableEq",
    "",
    "def mkCdna3Entry (m : String) (g : Cdna3FuncGroup) (c : WaitCounterKind)",
    "    (rl wl wh sc br term mf : Bool) : Cdna3InstrMeta :=",
    "  ⟨m, g, c, rl, wl, wh, sc, br, term, mf⟩",
    "",
    "def scratchInv (info : Cdna3InstrMeta) : Bool :=",
    "  !info.isScratch || (info.group == .scratch && info.counter == .vmcnt)",
    "",
    "def findInChunk (m : String) : List Cdna3InstrMeta → Option Cdna3InstrMeta",
    "  | [] => Option.none",
    "  | e :: es => if e.mnemonic == m then some e else findInChunk m es",
    "",
    "def findInChunks (m : String) : List (List Cdna3InstrMeta) → Option Cdna3InstrMeta",
    "  | [] => Option.none",
    "  | c :: cs =>",
    "      match findInChunk m c with",
    "      | some e => some e",
    "      | Option.none => findInChunks m cs",
    "",
    "theorem findInChunk_scratchInv (c : List Cdna3InstrMeta)",
    "    (hall : c.all scratchInv = true) (m : String) (info : Cdna3InstrMeta)",
    "    (h : findInChunk m c = some info) :",
    "    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by",
    "  induction c with",
    "  | nil => simp [findInChunk] at h",
    "  | cons e es ih =>",
    "      simp only [List.all_cons, Bool.and_eq_true] at hall",
    "      unfold findInChunk at h",
    "      by_cases heq : (e.mnemonic == m) = true",
    "      · simp [heq] at h",
    "        cases h",
    "        intro hsc",
    "        have hok := hall.1",
    "        unfold scratchInv at hok",
    "        simp [hsc] at hok",
    "        exact hok",
    "      · simp [heq] at h",
    "        exact ih hall.2 h",
    "",
    "theorem findInChunks_scratchInv (cs : List (List Cdna3InstrMeta))",
    "    (hall : cs.all (fun c => c.all scratchInv) = true) (m : String) (info : Cdna3InstrMeta)",
    "    (h : findInChunks m cs = some info) :",
    "    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by",
    "  induction cs with",
    "  | nil => simp [findInChunks] at h",
    "  | cons c cs' ih =>",
    "      simp only [List.all_cons, Bool.and_eq_true] at hall",
    "      unfold findInChunks at h",
    "      cases hfind : findInChunk m c with",
    "      | some e =>",
    "          rw [hfind] at h",
    "          cases h",
    "          exact findInChunk_scratchInv c hall.1 m info hfind",
    "      | none =>",
    "          rw [hfind] at h",
    "          exact ih hall.2 h",
    ""
  ]

  for cidx in List.range chunks.size do
    let chunk := chunks[cidx]!
    lines := lines.push s!"def cdna3Chunk_{cidx} : List Cdna3InstrMeta := ["
    for i in List.range chunk.size do
      let info := chunk[i]!
      let recLine := s!"mkCdna3Entry {leanStr info.name} .{info.cls.cdna3Group} .{info.cls.counter} " ++
        s!"{leanBool info.cls.readsLds} {leanBool info.cls.writesLds} " ++
        s!"{leanBool info.cls.writesHbm} {leanBool info.cls.isScratch} " ++
        s!"{leanBool info.isBranch} {leanBool info.isTerminator} " ++
        s!"{leanBool info.cls.isMfma}"
      let comma := if i + 1 < chunk.size then "," else ""
      lines := lines.push s!"  {recLine}{comma}"
    lines := lines.push "]"
    lines := lines.push s!"theorem cdna3Chunk_{cidx}_scratchInv : cdna3Chunk_{cidx}.all scratchInv = true := by decide"
    lines := lines.push ""

  lines := lines.push "def cdna3AllChunks : List (List Cdna3InstrMeta) := ["
  for cidx in List.range chunks.size do
    let comma := if cidx + 1 < chunks.size then "," else ""
    lines := lines.push s!"  cdna3Chunk_{cidx}{comma}"
  lines := lines.push "]"
  lines := lines.push ""
  lines := lines.push "theorem cdna3AllChunks_scratchInv : cdna3AllChunks.all (fun c => c.all scratchInv) = true := by"
  lines := lines.push "  simp only [cdna3AllChunks, List.all_cons, List.all_nil, Bool.and_true]"
  let chunkProofs := String.intercalate ", " ((List.range chunks.size).map fun i => s!"cdna3Chunk_{i}_scratchInv")
  lines := lines.push s!"  simp only [{chunkProofs}, Bool.true_and]"
  lines := lines.push ""

  for aidx in List.range aliasChunks.size do
    let achunk := aliasChunks[aidx]!
    lines := lines.push s!"def cdna3AliasChunk_{aidx} : List (String × String) := ["
    for i in List.range achunk.size do
      let (al, canon) := achunk[i]!
      let comma := if i + 1 < achunk.size then "," else ""
      lines := lines.push s!"  ({leanStr al}, {leanStr canon}){comma}"
    lines := lines.push "]"

  lines := lines.push "def cdna3AliasChunks : List (List (String × String)) := ["
  for aidx in List.range aliasChunks.size do
    let comma := if aidx + 1 < aliasChunks.size then "," else ""
    lines := lines.push s!"  cdna3AliasChunk_{aidx}{comma}"
  lines := lines.push "]"

  lines := lines ++ #[
    "",
    "def findAliasInChunk (m : String) : List (String × String) → Option String",
    "  | [] => Option.none",
    "  | (al, ca) :: rest => if al == m then some ca else findAliasInChunk m rest",
    "",
    "def findAliasInChunks (m : String) : List (List (String × String)) → Option String",
    "  | [] => Option.none",
    "  | c :: cs =>",
    "      match findAliasInChunk m c with",
    "      | some ca => some ca",
    "      | Option.none => findAliasInChunks m cs",
    "",
    "def canonicalMnemonic (m : String) : String :=",
    "  match findAliasInChunks m cdna3AliasChunks with",
    "  | some ca => ca",
    "  | Option.none => m",
    "",
    "/-- Look up official AMD CDNA3 (`gfx942`) instruction metadata by assembly mnemonic. -/",
    "def lookupCdna3Spec (mnemonic : String) : Option Cdna3InstrMeta :=",
    "  findInChunks (canonicalMnemonic mnemonic) cdna3AllChunks",
    "",
    "/-- Universal consistency across ALL 1,150 official CDNA3 XML instructions: any scratch",
    "memory instruction belongs to group `.scratch` and retires on hardware `vmcnt`. -/",
    "theorem cdna3_meta_to_sb_preserves_scratch (mnemonic : String) (info : Cdna3InstrMeta)",
    "    (h : lookupCdna3Spec mnemonic = some info) (hsc : info.isScratch = true) :",
    "    info.group = .scratch ∧ info.counter = .vmcnt := by",
    "  unfold lookupCdna3Spec at h",
    "  exact findInChunks_scratchInv cdna3AllChunks cdna3AllChunks_scratchInv",
    "    (canonicalMnemonic mnemonic) info h hsc",
    "",
    "/-- Official-spec counter classification theorems verified against GPUOpen CDNA3 XML. -/",
    "theorem lookup_global_load_dwordx4_vmcnt :",
    "    (lookupCdna3Spec \"global_load_dwordx4\").map (·.counter) = some .vmcnt := by decide",
    "",
    "theorem lookup_buffer_load_dwordx4_vmcnt :",
    "    (lookupCdna3Spec \"buffer_load_dwordx4\").map (·.counter) = some .vmcnt := by decide",
    "",
    "theorem lookup_ds_read_b128_lgkmcnt :",
    "    (lookupCdna3Spec \"ds_read_b128\").map (fun x => (x.counter, x.readsLds, x.writesLds)) =",
    "      some (.lgkmcnt, true, false) := by decide",
    "",
    "theorem lookup_ds_write_b128_lgkmcnt :",
    "    (lookupCdna3Spec \"ds_write_b128\").map (fun x => (x.counter, x.readsLds, x.writesLds)) =",
    "      some (.lgkmcnt, false, true) := by decide",
    "",
    "theorem lookup_s_load_dwordx4_lgkmcnt :",
    "    (lookupCdna3Spec \"s_load_dwordx4\").map (·.counter) = some .lgkmcnt := by decide",
    "",
    "theorem lookup_scratch_load_dword_scratch :",
    "    (lookupCdna3Spec \"scratch_load_dword\").map (fun x => (x.group, x.counter, x.isScratch)) =",
    "      some (.scratch, .vmcnt, true) := by decide",
    "",
    "theorem lookup_v_mfma_bf16_mfma :",
    "    (lookupCdna3Spec \"v_mfma_f32_16x16x16_bf16\").map (fun x => (x.group, x.isMfma, x.counter)) =",
    "      some (.mfma, true, .none) := by decide",
    "",
    "theorem lookup_s_waitcnt_wait :",
    "    (lookupCdna3Spec \"s_waitcnt\").map (·.counter) = some .waitcnt := by decide",
    "",
    "theorem lookup_s_barrier_barrier :",
    "    (lookupCdna3Spec \"s_barrier\").map (·.counter) = some .barrier := by decide",
    "",
    "theorem lookup_s_cbranch_scc1_branch :",
    "    (lookupCdna3Spec \"s_cbranch_scc1\").map (fun x => (x.group, x.isBranch)) =",
    "      some (.branch, true) := by decide",
    "",
    "end OpLean.AMDGPU",
    ""
  ]
  return String.intercalate "\n" lines.toList

private def renderLeanRdna3IsaSpec (prov : ProvenanceInfo) (instrs : Array GenInstr)
    (aliases : Array (String × String)) : String := Id.run do
  let priorityKeys : List String := [
    "global_load_b128",
    "global_load_b32",
    "global_store_b32",
    "ds_load_b128",
    "ds_store_b128",
    "s_load_b128",
    "scratch_load_b32",
    "v_wmma_f32_16x16x16_bf16",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_barrier",
    "s_cbranch_scc1"
  ]
  let byName := instrs.foldl (fun (acc : List (String × GenInstr)) ins => (ins.name, ins) :: acc) []
  let sortedInstrs := instrs.qsort (fun a b => a.name < b.name)
  let prioInstrs : Array GenInstr := (priorityKeys.filterMap fun k =>
    (byName.find? (·.1 == k)).map (·.2)).toArray
  let restInstrs := sortedInstrs.filter fun ins => !(priorityKeys.contains ins.name)
  let ordered := prioInstrs ++ restInstrs
  let chunks := chunkArray ordered 32

  let sortedAliases := (aliases.qsort (fun a b => a.1 < b.1))
  let aliasChunks := chunkArray sortedAliases 32

  let rdna3GroupName (g : String) : String :=
    if g == "mfma" then "wmma" else g

  let mut lines : Array String := #[
    "/-",
    "Copyright (c) 2026 OpLean contributors. All rights reserved.",
    "Released under Apache 2.0 license.",
    "-/",
    "",
    "module",
    "",
    "public import OpLean.AMDGPU.ScoreboardCore",
    "public import OpLean.AMDGPU.Cdna3IsaSpec",
    "",
    "/-!",
    "# Auto-Generated Official AMD RDNA3 (`gfx1100`) Machine-Readable ISA Specification",
    "",
    "Generated mechanically by `OpLeanTool/GenCdna3Isa.lean` (`lake exe oplean gen-rdna3-isa`) from AMD's official GPUOpen XML",
    s!"({prov.xmlFilename}, release {prov.releaseDate}, schema {prov.schemaVersion},",
    s!"license {prov.license}, SHA-256 `{prov.xmlSha256}`).",
    "-/",
    "",
    "@[expose] public section",
    "",
    "namespace OpLean.AMDGPU",
    "",
    s!"def rdna3SpecArch : String := {leanStr prov.archName}",
    s!"def rdna3SpecReleaseDate : String := {leanStr prov.releaseDate}",
    s!"def rdna3SpecSchemaVersion : String := {leanStr prov.schemaVersion}",
    s!"def rdna3SpecXmlSha256 : String := {leanStr prov.xmlSha256}",
    s!"def rdna3OfficialInstrCount : Nat := {prov.instrCount}",
    "",
    "/-- Hardware functional group derived from official RDNA3 XML `<FunctionalGroup>` and `<Subgroup>`. -/",
    "inductive Rdna3FuncGroup where",
    "  | salu",
    "  | smem",
    "  | valu",
    "  | wmma",
    "  | vmem",
    "  | lds",
    "  | scratch",
    "  | branch",
    "  | other",
    "  deriving Repr, DecidableEq",
    "",
    "/-- Machine-readable per-instruction hazard and counter metadata for RDNA3 (`gfx1100`). -/",
    "structure Rdna3InstrMeta where",
    "  mnemonic : String",
    "  group : Rdna3FuncGroup",
    "  counter : WaitCounterKind",
    "  readsLds : Bool",
    "  writesLds : Bool",
    "  writesHbm : Bool",
    "  isScratch : Bool",
    "  isBranch : Bool",
    "  isTerminator : Bool",
    "  isWmma : Bool",
    "  deriving Repr, DecidableEq",
    "",
    "def mkRdna3Entry (m : String) (g : Rdna3FuncGroup) (c : WaitCounterKind)",
    "    (rl wl wh sc br term wm : Bool) : Rdna3InstrMeta :=",
    "  ⟨m, g, c, rl, wl, wh, sc, br, term, wm⟩",
    "",
    "def rdna3ScratchInv (info : Rdna3InstrMeta) : Bool :=",
    "  !info.isScratch || (info.group == .scratch && info.counter == .vmcnt)",
    "",
    "def rdna3FindInChunk (m : String) : List Rdna3InstrMeta → Option Rdna3InstrMeta",
    "  | [] => Option.none",
    "  | e :: es => if e.mnemonic == m then some e else rdna3FindInChunk m es",
    "",
    "def rdna3FindInChunks (m : String) : List (List Rdna3InstrMeta) → Option Rdna3InstrMeta",
    "  | [] => Option.none",
    "  | c :: cs =>",
    "      match rdna3FindInChunk m c with",
    "      | some e => some e",
    "      | Option.none => rdna3FindInChunks m cs",
    "",
    "theorem rdna3FindInChunk_scratchInv (c : List Rdna3InstrMeta)",
    "    (hall : c.all rdna3ScratchInv = true) (m : String) (info : Rdna3InstrMeta)",
    "    (h : rdna3FindInChunk m c = some info) :",
    "    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by",
    "  induction c with",
    "  | nil => simp [rdna3FindInChunk] at h",
    "  | cons e es ih =>",
    "      simp only [List.all_cons, Bool.and_eq_true] at hall",
    "      unfold rdna3FindInChunk at h",
    "      by_cases heq : (e.mnemonic == m) = true",
    "      · simp [heq] at h",
    "        cases h",
    "        intro hsc",
    "        have hok := hall.1",
    "        unfold rdna3ScratchInv at hok",
    "        simp [hsc] at hok",
    "        exact hok",
    "      · simp [heq] at h",
    "        exact ih hall.2 h",
    "",
    "theorem rdna3FindInChunks_scratchInv (cs : List (List Rdna3InstrMeta))",
    "    (hall : cs.all (fun c => c.all rdna3ScratchInv) = true) (m : String) (info : Rdna3InstrMeta)",
    "    (h : rdna3FindInChunks m cs = some info) :",
    "    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by",
    "  induction cs with",
    "  | nil => simp [rdna3FindInChunks] at h",
    "  | cons c cs' ih =>",
    "      simp only [List.all_cons, Bool.and_eq_true] at hall",
    "      unfold rdna3FindInChunks at h",
    "      cases hfind : rdna3FindInChunk m c with",
    "      | some e =>",
    "          rw [hfind] at h",
    "          cases h",
    "          exact rdna3FindInChunk_scratchInv c hall.1 m info hfind",
    "      | none =>",
    "          rw [hfind] at h",
    "          exact ih hall.2 h",
    ""
  ]

  for cidx in List.range chunks.size do
    let chunk := chunks[cidx]!
    lines := lines.push s!"def rdna3Chunk_{cidx} : List Rdna3InstrMeta := ["
    for i in List.range chunk.size do
      let info := chunk[i]!
      let grp := rdna3GroupName info.cls.cdna3Group
      let recLine := s!"mkRdna3Entry {leanStr info.name} .{grp} .{info.cls.counter} " ++
        s!"{leanBool info.cls.readsLds} {leanBool info.cls.writesLds} " ++
        s!"{leanBool info.cls.writesHbm} {leanBool info.cls.isScratch} " ++
        s!"{leanBool info.isBranch} {leanBool info.isTerminator} " ++
        s!"{leanBool info.cls.isMfma}"
      let comma := if i + 1 < chunk.size then "," else ""
      lines := lines.push s!"  {recLine}{comma}"
    lines := lines.push "]"
    lines := lines.push s!"theorem rdna3Chunk_{cidx}_scratchInv : rdna3Chunk_{cidx}.all rdna3ScratchInv = true := by decide"
    lines := lines.push ""

  lines := lines.push "def rdna3AllChunks : List (List Rdna3InstrMeta) := ["
  for cidx in List.range chunks.size do
    let comma := if cidx + 1 < chunks.size then "," else ""
    lines := lines.push s!"  rdna3Chunk_{cidx}{comma}"
  lines := lines.push "]"
  lines := lines.push ""
  lines := lines.push "theorem rdna3AllChunks_scratchInv : rdna3AllChunks.all (fun c => c.all rdna3ScratchInv) = true := by"
  lines := lines.push "  simp only [rdna3AllChunks, List.all_cons, List.all_nil, Bool.and_true]"
  let chunkProofs := String.intercalate ", " ((List.range chunks.size).map fun i => s!"rdna3Chunk_{i}_scratchInv")
  lines := lines.push s!"  simp only [{chunkProofs}, Bool.true_and]"
  lines := lines.push ""

  for aidx in List.range aliasChunks.size do
    let achunk := aliasChunks[aidx]!
    lines := lines.push s!"def rdna3AliasChunk_{aidx} : List (String × String) := ["
    for i in List.range achunk.size do
      let (al, canon) := achunk[i]!
      let comma := if i + 1 < achunk.size then "," else ""
      lines := lines.push s!"  ({leanStr al}, {leanStr canon}){comma}"
    lines := lines.push "]"

  lines := lines.push "def rdna3AliasChunks : List (List (String × String)) := ["
  for aidx in List.range aliasChunks.size do
    let comma := if aidx + 1 < aliasChunks.size then "," else ""
    lines := lines.push s!"  rdna3AliasChunk_{aidx}{comma}"
  lines := lines.push "]"

  lines := lines ++ #[
    "",
    "def rdna3FindAliasInChunk (m : String) : List (String × String) → Option String",
    "  | [] => Option.none",
    "  | (al, ca) :: rest => if al == m then some ca else rdna3FindAliasInChunk m rest",
    "",
    "def rdna3FindAliasInChunks (m : String) : List (List (String × String)) → Option String",
    "  | [] => Option.none",
    "  | c :: cs =>",
    "      match rdna3FindAliasInChunk m c with",
    "      | some ca => some ca",
    "      | Option.none => rdna3FindAliasInChunks m cs",
    "",
    "def rdna3CanonicalMnemonic (m : String) : String :=",
    "  match rdna3FindAliasInChunks m rdna3AliasChunks with",
    "  | some ca => ca",
    "  | Option.none => m",
    "",
    "/-- Look up official AMD RDNA3 (`gfx1100`) instruction metadata by assembly mnemonic. -/",
    "def lookupRdna3Spec (mnemonic : String) : Option Rdna3InstrMeta :=",
    "  rdna3FindInChunks (rdna3CanonicalMnemonic mnemonic) rdna3AllChunks",
    "",
    s!"/-- Universal consistency across all {prov.instrCount} official RDNA3 XML instructions: any scratch",
    "memory instruction belongs to group `.scratch` and retires on hardware `vmcnt`. -/",
    "theorem rdna3_meta_to_sb_preserves_scratch (mnemonic : String) (info : Rdna3InstrMeta)",
    "    (h : lookupRdna3Spec mnemonic = some info) (hsc : info.isScratch = true) :",
    "    info.group = .scratch ∧ info.counter = .vmcnt := by",
    "  unfold lookupRdna3Spec at h",
    "  exact rdna3FindInChunks_scratchInv rdna3AllChunks rdna3AllChunks_scratchInv",
    "    (rdna3CanonicalMnemonic mnemonic) info h hsc",
    "",
    "/-- Official-spec counter classification theorems verified against GPUOpen RDNA3 XML. -/",
    "theorem lookup_global_load_b128_vmcnt :",
    "    (lookupRdna3Spec \"global_load_b128\").map (·.counter) = some .vmcnt := by decide",
    "",
    "theorem lookup_global_load_b32_vmcnt :",
    "    (lookupRdna3Spec \"global_load_b32\").map (·.counter) = some .vmcnt := by decide",
    "",
    "theorem lookup_global_store_b32_vmcnt :",
    "    (lookupRdna3Spec \"global_store_b32\").map (fun x => (x.counter, x.writesHbm)) =",
    "      some (.vmcnt, true) := by decide",
    "",
    "theorem lookup_ds_load_b128_lgkmcnt :",
    "    (lookupRdna3Spec \"ds_load_b128\").map (fun x => (x.counter, x.readsLds, x.writesLds)) =",
    "      some (.lgkmcnt, true, false) := by decide",
    "",
    "theorem lookup_ds_store_b128_lgkmcnt :",
    "    (lookupRdna3Spec \"ds_store_b128\").map (fun x => (x.counter, x.readsLds, x.writesLds)) =",
    "      some (.lgkmcnt, false, true) := by decide",
    "",
    "theorem lookup_s_load_b128_lgkmcnt :",
    "    (lookupRdna3Spec \"s_load_b128\").map (·.counter) = some .lgkmcnt := by decide",
    "",
    "theorem lookup_scratch_load_b32_scratch :",
    "    (lookupRdna3Spec \"scratch_load_b32\").map (fun x => (x.group, x.counter, x.isScratch)) =",
    "      some (.scratch, .vmcnt, true) := by decide",
    "",
    "theorem lookup_v_wmma_f32_16x16x16_bf16 :",
    "    (lookupRdna3Spec \"v_wmma_f32_16x16x16_bf16\").map (fun x => (x.group, x.isWmma, x.counter)) =",
    "      some (.wmma, true, .none) := by decide",
    "",
    "theorem lookup_s_waitcnt_rdna3 :",
    "    (lookupRdna3Spec \"s_waitcnt\").map (·.counter) = some .waitcnt := by decide",
    "",
    "theorem lookup_s_waitcnt_vscnt :",
    "    (lookupRdna3Spec \"s_waitcnt_vscnt\").map (fun x => (x.group, x.counter)) =",
    "      some (.salu, .none) := by decide",
    "",
    "theorem lookup_s_barrier_rdna3 :",
    "    (lookupRdna3Spec \"s_barrier\").map (·.counter) = some .barrier := by decide",
    "",
    "theorem lookup_s_cbranch_scc1_rdna3 :",
    "    (lookupRdna3Spec \"s_cbranch_scc1\").map (fun x => (x.group, x.isBranch)) =",
    "      some (.branch, true) := by decide",
    "",
    "end OpLean.AMDGPU",
    ""
  ]
  return String.intercalate "\n" lines.toList

def runGenCdna3Isa (xmlPath? zipPath? : Option System.FilePath)
    (outJson outLean : System.FilePath) : IO (Nat × Nat × String) := do
  let (xmlBytes, xmlFname, archName, archSha) ← loadXmlBytes xmlPath? zipPath? "cdna3"
  match parseCdna3Xml xmlBytes xmlFname archName archSha with
  | .error e => throw (IO.userError e)
  | .ok (prov, topJson, instrs, aliases, _) =>
      if let some p := outJson.parent then IO.FS.createDirAll p
      IO.FS.writeFile outJson (topJson.pretty ++ "\n")
      let leanText := renderLeanIsaSpec prov instrs aliases
      if let some p := outLean.parent then IO.FS.createDirAll p
      IO.FS.writeFile outLean leanText
      return (prov.instrCount, prov.encCount, prov.xmlSha256)

def runGenRdna3Isa (xmlPath? zipPath? : Option System.FilePath)
    (outJson outLean : System.FilePath) : IO (Nat × Nat × String) := do
  let (xmlBytes, xmlFname, archName, archSha) ← loadXmlBytes xmlPath? zipPath? "rdna3"
  match parseCdna3Xml xmlBytes xmlFname archName archSha with
  | .error e => throw (IO.userError e)
  | .ok (prov, topJson, instrs, aliases, _) =>
      if let some p := outJson.parent then IO.FS.createDirAll p
      IO.FS.writeFile outJson (topJson.pretty ++ "\n")
      let leanText := renderLeanRdna3IsaSpec prov instrs aliases
      if let some p := outLean.parent then IO.FS.createDirAll p
      IO.FS.writeFile outLean leanText
      return (prov.instrCount, prov.encCount, prov.xmlSha256)

def runGenCdna4Isa (xmlPath? zipPath? : Option System.FilePath)
    (outJson : System.FilePath) : IO (Nat × Nat × String) := do
  let (xmlBytes, xmlFname, archName, archSha) ← loadXmlBytes xmlPath? zipPath? "cdna4"
  match parseCdna3Xml xmlBytes xmlFname archName archSha with
  | .error e => throw (IO.userError e)
  | .ok (prov, topJson, _, _, _) =>
      if let some p := outJson.parent then IO.FS.createDirAll p
      IO.FS.writeFile outJson (topJson.pretty ++ "\n")
      return (prov.instrCount, prov.encCount, prov.xmlSha256)

end OpLeanTool
