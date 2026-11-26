#!/usr/bin/env python3
"""Generate specs/amdgpu/cdna3_isa_table.json and RoofLean/AMDGPU/Cdna3IsaSpec.lean
from AMD's official GPUOpen Machine-Readable CDNA3 ISA XML specification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_JSON = REPO_ROOT / "specs" / "amdgpu" / "cdna3_isa_table.json"
DEFAULT_OUT_LEAN = REPO_ROOT / "RoofLean" / "AMDGPU" / "Cdna3IsaSpec.lean"

OFFICIAL_SOURCE_URL = "https://gpuopen.com/download/machine-readable-isa/latest/"
KNOWN_SCRATCH_XML = Path(
    "/mnt/c/Users/vvauted/.gemini/antigravity/brain/1f546491-8d0b-4efa-bc6f-e187635dc484/scratch/amdgpu_isa_cdna3.xml"
)
KNOWN_SCRATCH_ZIP = Path(
    "/mnt/c/Users/vvauted/.gemini/antigravity/brain/1f546491-8d0b-4efa-bc6f-e187635dc484/scratch/AMD_GPU_MR_ISA_XML.zip"
)


def _load_xml_bytes(xml_path: Path | None, zip_path: Path | None) -> tuple[bytes, str, str | None, str | None]:
    if xml_path is not None and xml_path.exists():
        data = xml_path.read_bytes()
        arch_sha = None
        arch_name = "AMD_GPU_MR_ISA_XML_2026_08_06.zip"
        if zip_path is not None and zip_path.exists():
            arch_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
            arch_name = zip_path.name
        elif KNOWN_SCRATCH_ZIP.exists():
            arch_sha = hashlib.sha256(KNOWN_SCRATCH_ZIP.read_bytes()).hexdigest()
        return data, xml_path.name, arch_name, arch_sha

    if zip_path is not None and zip_path.exists():
        raw_zip = zip_path.read_bytes()
        arch_sha = hashlib.sha256(raw_zip).hexdigest()
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = [n for n in zf.namelist() if "cdna3" in n.lower() and n.lower().endswith(".xml")]
            if not names:
                raise FileNotFoundError(f"No CDNA3 XML found in {zip_path}")
            return zf.read(names[0]), Path(names[0]).name, zip_path.name, arch_sha

    raise FileNotFoundError("Could not find amdgpu_isa_cdna3.xml or AMD_GPU_MR_ISA_XML.zip; pass --xml or --zip.")


def _parse_condition_expr(elem: ET.Element | None) -> dict:
    """Translate XML <CondtionExpression> AST into a compact serializable dict."""
    if elem is None:
        return {"kind": "const", "value": True}
    expr = elem.find("CondtionExpression")
    if expr is None:
        expr = elem.find("ConditionExpression")
    if expr is None:
        expr = elem
    if len(list(expr)) == 1:
        node = list(expr)[0]
    else:
        node = expr
    return _ast_node(node)


def _ast_node(node: ET.Element) -> dict:
    if node.tag == "lit":
        return {"kind": "lit", "value": int(node.attrib["val"], 0)}
    if node.tag == "id":
        return {"kind": "id", "name": node.attrib["val"]}
    if node.tag == "op":
        op_type = node.attrib["type"]
        children = [c for c in node if c.tag != "ty"]
        if op_type == ".fieldderef":
            target = _ast_node(children[0])
            field = children[1].attrib["val"]
            return {"kind": "field", "target": target, "name": field}
        if op_type == ".cons_array":
            return {"kind": "array", "items": [_ast_node(c) for c in children]}
        return {"kind": op_type, "args": [_ast_node(c) for c in children]}
    return {"kind": "unknown", "tag": node.tag}


def _classify_instruction(
    mnemonic: str,
    fg: str,
    subgroups: list[str],
    enc_names: list[str],
    is_branch: bool,
    operands_all: list[dict],
) -> dict[str, object]:
    m = mnemonic.lower()
    sg_set = set(subgroups)
    enc_set = set(enc_names)

    is_waitcnt = m == "s_waitcnt"
    is_barrier = m == "s_barrier"
    is_mfma = ("MFMA" in sg_set) or ("WMMA" in sg_set) or ("VOP3P_MFMA" in enc_set) or m.startswith("v_mfma_")
    is_scratch = m.startswith("scratch_") or ("ENC_FLAT_SCRATCH" in enc_set)

    reads_lds = False
    writes_lds = False
    writes_hbm = False

    if is_waitcnt:
        cdna3_group = "salu"
        counter = "waitcnt"
    elif is_barrier:
        cdna3_group = "salu"
        counter = "barrier"
    elif is_branch or fg == "BRANCH":
        cdna3_group = "branch"
        counter = "none"
    elif is_scratch:
        cdna3_group = "scratch"
        counter = "vmcnt"
    elif "DATA_SHARE" in sg_set or "ENC_DS" in enc_set:
        cdna3_group = "lds"
        counter = "lgkmcnt"
        # Cross-lane register permutation/swizzle/nop instructions execute in the LDS pipe
        # (and retire via lgkmcnt) without reading or writing LDS memory banks.
        if m.startswith(("ds_permute", "ds_bpermute", "ds_swizzle", "ds_nop")):
            reads_lds = False
            writes_lds = False
        else:
            dsmem_ops = [o for o in operands_all if o.get("type") == "OPR_DSMEM"]
            if dsmem_ops:
                reads_lds = any(bool(o.get("input")) for o in dsmem_ops)
                writes_lds = any(bool(o.get("output")) for o in dsmem_ops)
            if not reads_lds and not writes_lds:
                if "write" in m or "store" in m:
                    writes_lds = True
                elif "read" in m or "load" in m:
                    reads_lds = True
                elif "ATOMIC" in sg_set or "atomic" in m or "inc" in m or "dec" in m or "add" in m:
                    reads_lds = True
                    writes_lds = True
    elif fg == "SMEM":
        cdna3_group = "smem"
        counter = "lgkmcnt"
    elif fg == "VMEM":
        cdna3_group = "vmem"
        counter = "vmcnt"
        gpumem_ops = [o for o in operands_all if o.get("type") in ("OPR_GPUMEM", "OPR_FLAT_SCRATCH")]
        if gpumem_ops:
            writes_hbm = any(bool(o.get("output")) for o in gpumem_ops)
        if not writes_hbm:
            writes_hbm = ("STORE" in sg_set) or ("ATOMIC" in sg_set) or ("_store_" in m) or ("_atomic_" in m)
    elif is_mfma:
        cdna3_group = "mfma"
        counter = "none"
    elif fg == "VALU":
        cdna3_group = "valu"
        counter = "none"
    elif fg == "SALU":
        cdna3_group = "salu"
        counter = "none"
    else:
        cdna3_group = "other"
        counter = "none"

    return {
        "cdna3_group": cdna3_group,
        "counter": counter,
        "reads_lds": reads_lds,
        "writes_lds": writes_lds,
        "writes_hbm": writes_hbm,
        "is_scratch": is_scratch,
        "is_mfma": is_mfma,
        "is_waitcnt": is_waitcnt,
        "is_barrier": is_barrier,
    }


def parse_cdna3_xml(xml_bytes: bytes, xml_filename: str, arch_name: str | None, arch_sha: str | None) -> dict:
    root = ET.fromstring(xml_bytes)
    doc = root.find("Document")
    isa = root.find("ISA")
    if doc is None or isa is None:
        raise ValueError("Invalid AMD ISA XML: missing <Document> or <ISA>")

    arch = isa.find("Architecture")
    xml_sha256 = hashlib.sha256(xml_bytes).hexdigest()

    encodings: list[dict] = []
    for enc in isa.findall("./Encodings/Encoding"):
        name = (enc.findtext("EncodingName") or "").strip()
        order = int(enc.attrib.get("Order", "0"))
        bit_count = int(enc.findtext("BitCount") or "32")
        mask_str = (enc.findtext("EncodingIdentifierMask") or "0").strip()
        mask_val = int(mask_str, 2)
        ids = sorted({int((ei.text or "0").strip(), 2) for ei in enc.findall("./EncodingIdentifiers/EncodingIdentifier")})
        ids_lo = sorted({x & 0xFFFFFFFF for x in ids})

        fields: dict[str, list[list[int]]] = {}
        for fld in enc.findall("./MicrocodeFormat/BitMap/Field"):
            fname = (fld.findtext("FieldName") or "").strip()
            rng_nodes = sorted(
                fld.findall("./BitLayout/Range"),
                key=lambda r: int(r.attrib.get("Order", "0")),
            )
            ranges = [
                [int(r.findtext("BitOffset") or "0"), int(r.findtext("BitCount") or "0")]
                for r in rng_nodes
            ]
            fields[fname] = ranges

        conds: dict[str, dict] = {}
        for ec in enc.findall("./EncodingConditions/EncodingCondition"):
            cname = (ec.findtext("ConditionName") or "default").strip()
            conds[cname] = _parse_condition_expr(ec)
        if not conds:
            conds["default"] = {"kind": "const", "value": True}

        encodings.append(
            {
                "name": name,
                "order": order,
                "bit_count": bit_count,
                "mask_hex": f"0x{mask_val:016x}" if bit_count == 64 else f"0x{mask_val:08x}",
                "mask_lo_hex": f"0x{mask_val & 0xFFFFFFFF:08x}",
                "mask_hi_hex": f"0x{(mask_val >> 32) & 0xFFFFFFFF:08x}",
                "ids_lo": ids_lo,
                "conditions": conds,
                "fields": fields,
            }
        )
    encodings.sort(key=lambda e: e["order"])

    operand_types: dict[str, dict] = {}
    for ot in isa.findall("./OperandTypes/OperandType"):
        ot_name = (ot.findtext("OperandTypeName") or "").strip()
        subtypes = [(st.text or "").strip() for st in ot.findall("./Subtypes/Subtype")]
        predefs = {
            (pv.findtext("Value") or "").strip(): (pv.findtext("Name") or "").strip()
            for pv in ot.findall("./OperandPredefinedValues/OperandPredefinedValue")
        }
        operand_types[ot_name] = {"subtypes": subtypes, "predefined": predefs}

    instructions: dict[str, dict] = {}
    aliases: dict[str, str] = {}

    for ins in isa.findall("./Instructions/Instruction"):
        raw_name = (ins.findtext("InstructionName") or "").strip()
        m = raw_name.lower()
        flags = ins.find("InstructionFlags")
        is_branch = (flags.findtext("IsBranch") or "FALSE").strip().upper() == "TRUE" if flags is not None else False
        is_cond_branch = (
            (flags.findtext("IsConditionalBranch") or "FALSE").strip().upper() == "TRUE" if flags is not None else False
        )
        is_ind_branch = (
            (flags.findtext("IsIndirectBranch") or "FALSE").strip().upper() == "TRUE" if flags is not None else False
        )
        is_terminator = (
            (flags.findtext("IsProgramTerminator") or "FALSE").strip().upper() == "TRUE" if flags is not None else False
        )
        is_imm_exec = (
            (flags.findtext("IsImmediatelyExecuted") or "FALSE").strip().upper() == "TRUE" if flags is not None else False
        )

        fg = (ins.findtext("./FunctionalGroup/Name") or "OTHER").strip()
        subgroups = [(sg.text or "").strip() for sg in ins.findall("./FunctionalGroup/FunctionalSubgroups/Subgroup")]

        ins_aliases = [(a.text or "").strip().lower() for a in ins.findall("./AliasedInstructionNames/InstructionName")]
        for al in ins_aliases:
            if al:
                aliases[al] = m

        ie_list: list[dict] = []
        all_operands: list[dict] = []
        for ie in ins.findall("./InstructionEncodings/InstructionEncoding"):
            enc_name = (ie.findtext("EncodingName") or "").strip()
            cond_name = (ie.findtext("EncodingCondition") or "default").strip()
            opcode = int(ie.findtext("Opcode") or "0")
            ops: list[dict] = []
            op_nodes = sorted(
                ie.findall("./Operands/Operand"),
                key=lambda o: int(o.attrib.get("Order", "0")),
            )
            for op in op_nodes:
                o_dict = {
                    "field": (op.findtext("FieldName") or "").strip() or None,
                    "type": (op.findtext("OperandType") or "").strip(),
                    "data_format": (op.findtext("DataFormatName") or "").strip(),
                    "size_bits": int(op.findtext("OperandSize") or "0"),
                    "input": op.attrib.get("Input", "false").lower() == "true",
                    "output": op.attrib.get("Output", "false").lower() == "true",
                    "implicit": op.attrib.get("IsImplicit", "false").lower() == "true",
                }
                ops.append(o_dict)
                all_operands.append(o_dict)
            ie_list.append(
                {
                    "encoding_name": enc_name,
                    "condition": cond_name,
                    "opcode": opcode,
                    "operands": ops,
                }
            )

        cls_info = _classify_instruction(
            mnemonic=m,
            fg=fg,
            subgroups=subgroups,
            enc_names=[ie["encoding_name"] for ie in ie_list],
            is_branch=is_branch,
            operands_all=all_operands,
        )

        instructions[m] = {
            "name": m,
            "aliases": ins_aliases,
            "functional_group": fg,
            "subgroups": subgroups,
            **cls_info,
            "is_branch": is_branch or cls_info["cdna3_group"] == "branch",
            "is_conditional_branch": is_cond_branch,
            "is_indirect_branch": is_ind_branch,
            "is_terminator": is_terminator,
            "is_imm_exec": is_imm_exec,
            "encodings": ie_list,
        }

    return {
        "provenance": {
            "source_url": OFFICIAL_SOURCE_URL,
            "archive_name": arch_name or "",
            "archive_sha256": arch_sha or "",
            "xml_filename": xml_filename,
            "xml_sha256": xml_sha256,
            "copyright": (doc.findtext("Copyright") or "").strip(),
            "license": (doc.findtext("License") or "").strip(),
            "sensitivity": (doc.findtext("Sensitivity") or "").strip(),
            "release_date": (doc.findtext("ReleaseDate") or "").strip(),
            "schema_version": (doc.findtext("SchemaVersion") or "").strip(),
            "architecture_name": (arch.findtext("ArchitectureName") if arch is not None else "") or "",
            "instruction_count": len(instructions),
            "encoding_count": len(encodings),
        },
        "encodings": encodings,
        "operand_types": operand_types,
        "aliases": aliases,
        "instructions": instructions,
    }


def _lean_bool(v: bool) -> str:
    return "true" if v else "false"


def _lean_str(s: str) -> str:
    return json.dumps(s)


def _lean_group(g: str) -> str:
    return f".{g}"


def _lean_counter(c: str) -> str:
    return f".{c}"


def render_lean_isa_spec(table: dict) -> str:
    prov = table["provenance"]
    instrs: dict[str, dict] = table["instructions"]

    # Partition sorted mnemonics into bounded chunks of <= 32 items each so Lean's elaborator and
    # kernel reduction never approach maxRecDepth=512. Put common critical instructions in chunk 0
    # or sort cleanly (total <= 36 chunks * 32 entries).
    priority_keys = [
        "global_load_dwordx4",
        "buffer_load_dwordx4",
        "ds_read_b128",
        "ds_write_b128",
        "s_load_dwordx4",
        "scratch_load_dword",
        "v_mfma_f32_16x16x16_bf16",
        "s_waitcnt",
        "s_barrier",
        "s_cbranch_scc1",
    ]
    sorted_keys = sorted(instrs.keys())
    ordered_keys = [k for k in priority_keys if k in instrs] + [k for k in sorted_keys if k not in priority_keys]

    chunk_size = 32
    chunks = [ordered_keys[i : i + chunk_size] for i in range(0, len(ordered_keys), chunk_size)]

    alias_items = sorted(table["aliases"].items())
    alias_chunks = [alias_items[i : i + 32] for i in range(0, len(alias_items), 32)]

    lines: list[str] = [
        "/-",
        "Copyright (c) 2026 RoofLean contributors. All rights reserved.",
        "Released under Apache 2.0 license.",
        "-/",
        "",
        "module",
        "",
        "public import RoofLean.AMDGPU.Scoreboard",
        "",
        "/-!",
        "# Auto-Generated Official AMD CDNA3 (`gfx942`) Machine-Readable ISA Specification",
        "",
        "Generated mechanically by `scripts/gen_cdna3_isa.py` from AMD's official GPUOpen XML",
        f"({prov['xml_filename']}, release {prov['release_date']}, schema {prov['schema_version']},",
        f"license {prov['license']}, SHA-256 `{prov['xml_sha256']}`).",
        "-/",
        "",
        "@[expose] public section",
        "",
        "namespace RoofLean.AMDGPU",
        "",
        f"def cdna3SpecArch : String := {_lean_str(prov['architecture_name'])}",
        f"def cdna3SpecReleaseDate : String := {_lean_str(prov['release_date'])}",
        f"def cdna3SpecSchemaVersion : String := {_lean_str(prov['schema_version'])}",
        f"def cdna3SpecXmlSha256 : String := {_lean_str(prov['xml_sha256'])}",
        f"def cdna3OfficialInstrCount : Nat := {prov['instruction_count']}",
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
        "lemma findInChunk_scratchInv (c : List Cdna3InstrMeta)",
        "    (hall : c.all scratchInv = true) (m : String) (info : Cdna3InstrMeta)",
        "    (h : findInChunk m c = some info) :",
        "    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by",
        "  induction c with",
        "  | nil => simp [findInChunk] at h",
        "  | cons e es ih =>",
        "      simp only [List.all_cons, Bool.and_eq_true] at hall",
        "      unfold findInChunk at h",
        "      split_ifs at h with heq",
        "      · cases h",
        "        intro hsc",
        "        have hok := hall.1",
        "        unfold scratchInv at hok",
        "        simp [hsc] at hok",
        "        exact hok",
        "      · exact ih hall.2 h",
        "",
        "lemma findInChunks_scratchInv (cs : List (List Cdna3InstrMeta))",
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
        "",
    ]

    for cidx, chunk in enumerate(chunks):
        lines.append(f"def cdna3Chunk_{cidx} : List Cdna3InstrMeta := [")
        for i, m in enumerate(chunk):
            info = instrs[m]
            rec = (
                f"mkCdna3Entry {_lean_str(m)} {_lean_group(info['cdna3_group'])} "
                f"{_lean_counter(info['counter'])} "
                f"{_lean_bool(info['reads_lds'])} {_lean_bool(info['writes_lds'])} "
                f"{_lean_bool(info['writes_hbm'])} {_lean_bool(info['is_scratch'])} "
                f"{_lean_bool(info['is_branch'])} {_lean_bool(info['is_terminator'])} "
                f"{_lean_bool(info['is_mfma'])}"
            )
            comma = "," if i + 1 < len(chunk) else ""
            lines.append(f"  {rec}{comma}")
        lines.append("]")
        lines.append(f"lemma cdna3Chunk_{cidx}_scratchInv : cdna3Chunk_{cidx}.all scratchInv = true := by decide")
        lines.append("")

    lines.append("def cdna3AllChunks : List (List Cdna3InstrMeta) := [")
    for cidx in range(len(chunks)):
        comma = "," if cidx + 1 < len(chunks) else ""
        lines.append(f"  cdna3Chunk_{cidx}{comma}")
    lines.append("]")
    lines.append("")
    lines.append("lemma cdna3AllChunks_scratchInv : cdna3AllChunks.all (fun c => c.all scratchInv) = true := by")
    lines.append("  simp only [cdna3AllChunks, List.all_cons, List.all_nil, Bool.and_true]")
    chunk_proofs = ", ".join(f"cdna3Chunk_{i}_scratchInv" for i in range(len(chunks)))
    lines.append(f"  simp only [{chunk_proofs}, Bool.true_and]")
    lines.append("")

    # Alias table in bounded chunks
    for aidx, achunk in enumerate(alias_chunks):
        lines.append(f"def cdna3AliasChunk_{aidx} : List (String × String) := [")
        for i, (al, canon) in enumerate(achunk):
            comma = "," if i + 1 < len(achunk) else ""
            lines.append(f"  ({_lean_str(al)}, {_lean_str(canon)}){comma}")
        lines.append("]")
    lines.append("def cdna3AliasChunks : List (List (String × String)) := [")
    for aidx in range(len(alias_chunks)):
        comma = "," if aidx + 1 < len(alias_chunks) else ""
        lines.append(f"  cdna3AliasChunk_{aidx}{comma}")
    lines.append("]")
    lines.extend(
        [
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
            '    (lookupCdna3Spec "global_load_dwordx4").map (·.counter) = some .vmcnt := by decide',
            "",
            "theorem lookup_buffer_load_dwordx4_vmcnt :",
            '    (lookupCdna3Spec "buffer_load_dwordx4").map (·.counter) = some .vmcnt := by decide',
            "",
            "theorem lookup_ds_read_b128_lgkmcnt :",
            '    (lookupCdna3Spec "ds_read_b128").map (fun x => (x.counter, x.readsLds, x.writesLds)) =',
            "      some (.lgkmcnt, true, false) := by decide",
            "",
            "theorem lookup_ds_write_b128_lgkmcnt :",
            '    (lookupCdna3Spec "ds_write_b128").map (fun x => (x.counter, x.readsLds, x.writesLds)) =',
            "      some (.lgkmcnt, false, true) := by decide",
            "",
            "theorem lookup_s_load_dwordx4_lgkmcnt :",
            '    (lookupCdna3Spec "s_load_dwordx4").map (·.counter) = some .lgkmcnt := by decide',
            "",
            "theorem lookup_scratch_load_dword_scratch :",
            '    (lookupCdna3Spec "scratch_load_dword").map (fun x => (x.group, x.counter, x.isScratch)) =',
            "      some (.scratch, .vmcnt, true) := by decide",
            "",
            "theorem lookup_v_mfma_bf16_mfma :",
            '    (lookupCdna3Spec "v_mfma_f32_16x16x16_bf16").map (fun x => (x.group, x.isMfma, x.counter)) =',
            "      some (.mfma, true, .none) := by decide",
            "",
            "theorem lookup_s_waitcnt_wait :",
            '    (lookupCdna3Spec "s_waitcnt").map (·.counter) = some .waitcnt := by decide',
            "",
            "theorem lookup_s_barrier_barrier :",
            '    (lookupCdna3Spec "s_barrier").map (·.counter) = some .barrier := by decide',
            "",
            "theorem lookup_s_cbranch_scc1_branch :",
            '    (lookupCdna3Spec "s_cbranch_scc1").map (fun x => (x.group, x.isBranch)) =',
            "      some (.branch, true) := by decide",
            "",
            "end RoofLean.AMDGPU",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate RoofLean CDNA3 JSON & Lean spec from AMD XML.")
    parser.add_argument("--xml", type=Path, default=KNOWN_SCRATCH_XML if KNOWN_SCRATCH_XML.exists() else None)
    parser.add_argument("--zip", type=Path, default=KNOWN_SCRATCH_ZIP if KNOWN_SCRATCH_ZIP.exists() else None)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-lean", type=Path, default=DEFAULT_OUT_LEAN)
    args = parser.parse_args()

    xml_bytes, xml_filename, arch_name, arch_sha = _load_xml_bytes(args.xml, args.zip)
    table = parse_cdna3_xml(xml_bytes, xml_filename, arch_name, arch_sha)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    lean_text = render_lean_isa_spec(table)
    args.out_lean.parent.mkdir(parents=True, exist_ok=True)
    args.out_lean.write_text(lean_text, encoding="utf-8")

    print(
        f"Generated {args.out_json} ({args.out_json.stat().st_size} bytes) and "
        f"{args.out_lean} ({len(lean_text.splitlines())} lines); "
        f"{table['provenance']['instruction_count']} instructions, "
        f"{table['provenance']['encoding_count']} encodings."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
