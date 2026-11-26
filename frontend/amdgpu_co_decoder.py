"""Official GPUOpen-XML-driven AMD CDNA3 (gfx942 / MI300X) .co HSA ELF & ISA decoder."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ISA_TABLE = REPO_ROOT / "specs" / "amdgpu" / "cdna3_isa_table.json"

SB_AGPR_OFFSET = 1000
SB_SGPR_OFFSET = 2000

EM_AMDGPU = 224
PT_NOTE = 4
SHT_NOTE = 7
SHT_SYMTAB = 2
SHT_STRTAB = 3
STT_FUNC = 2
NT_AMDGPU_METADATA = 32


@dataclass(frozen=True)
class DecodedInstr:
    """Single decoded native `gfx942` instruction with exact operand-derived scoreboard metadata."""

    pc: int
    size: int
    raw_words: tuple[int, ...]
    mnemonic: str
    encoding_name: str
    opcode: int
    cdna3_group: str
    counter: str
    reads_lds: bool
    writes_lds: bool
    writes_hbm: bool
    is_scratch: bool
    is_branch: bool
    is_cond_branch: bool
    is_indirect_branch: bool
    is_terminator: bool
    is_mfma: bool
    is_waitcnt: bool
    is_barrier: bool
    branch_target: int | None
    wait_vmcnt: int
    wait_lgkmcnt: int
    wait_expcnt: int
    read_sb: tuple[int, ...]
    write_sb: tuple[int, ...]
    read_vgprs: tuple[int, ...]
    write_vgprs: tuple[int, ...]
    read_agprs: tuple[int, ...]
    write_agprs: tuple[int, ...]
    read_sgprs: tuple[int, ...]
    write_sgprs: tuple[int, ...]
    lds_bit: bool = False
    lds_offset: int = 0
    lds_width_bytes: int = 0
    ds_addr_vgpr: int | None = None
    decoded_ok: bool = True
    asm_text: str = ""

    def to_sb_event(self) -> tuple[str, tuple[Any, ...], tuple[int, ...], tuple[int, ...]]:
        """Map decoded instruction to (`SbOp` constructor name, args, read_sb, write_sb)."""
        if self.is_waitcnt:
            return ("waitcnt", (self.wait_vmcnt, self.wait_lgkmcnt), (), ())
        if self.is_barrier:
            return ("sBarrier", (), (), ())
        if self.counter == "vmcnt":
            if self.lds_bit and not self.write_sb:
                return ("issueVmLds", (), self.read_sb, ())
            return ("issueVm", (self.writes_hbm,), self.read_sb, self.write_sb)
        if self.counter == "lgkmcnt":
            return ("issueLgkm", (self.reads_lds, self.writes_lds), self.read_sb, self.write_sb)
        return ("valuOrMfma", (), self.read_sb, self.write_sb)


@dataclass
class DecodedKernel:
    """Decoded CDNA3 HSA ELF kernel code object."""

    source_path: Path
    kernel_name: str
    target_arch: str
    elf_vgpr_count: int
    elf_agpr_count: int
    elf_sgpr_count: int
    accum_offset: int | None
    used_vgprs: int
    used_agprs: int
    used_sgprs: int
    lds_bytes: int
    scratch_bytes: int
    kernarg_bytes: int
    wavefront_size: int
    max_flat_workgroup_size: int
    text_vaddr: int
    entry_vaddr: int
    code_size_bytes: int
    decoded_instrs: list[DecodedInstr] = field(default_factory=list)
    undecoded_pcs: list[tuple[int, int]] = field(default_factory=list)
    label_names: dict[int, str] = field(default_factory=dict)
    decode_rate: float = 1.0


def unpack_msgpack(buf: bytes, pos: int = 0) -> tuple[Any, int]:
    """Pure-Python MsgPack decoder for AMDGPU `.note` `NT_AMDGPU_METADATA`."""
    if pos >= len(buf):
        raise ValueError("Unexpected EOF in MsgPack stream")
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if (b & 0xF0) == 0x80:
        n = b & 0x0F
        out: dict[Any, Any] = {}
        for _ in range(n):
            k, pos = unpack_msgpack(buf, pos)
            v, pos = unpack_msgpack(buf, pos)
            out[k] = v
        return out, pos
    if (b & 0xF0) == 0x90:
        n = b & 0x0F
        lst: list[Any] = []
        for _ in range(n):
            v, pos = unpack_msgpack(buf, pos)
            lst.append(v)
        return lst, pos
    if (b & 0xE0) == 0xA0:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        sz = 1 << (b - 0xC4)
        n = int.from_bytes(buf[pos : pos + sz], "big")
        pos += sz
        return buf[pos : pos + n], pos + n
    if b == 0xCA:
        (val,) = struct.unpack_from(">f", buf, pos)
        return val, pos + 4
    if b == 0xCB:
        (val,) = struct.unpack_from(">d", buf, pos)
        return val, pos + 8
    if b in (0xCC, 0xCD, 0xCE, 0xCF):
        sz = 1 << (b - 0xCC)
        return int.from_bytes(buf[pos : pos + sz], "big"), pos + sz
    if b in (0xD0, 0xD1, 0xD2, 0xD3):
        sz = 1 << (b - 0xD0)
        return int.from_bytes(buf[pos : pos + sz], "big", signed=True), pos + sz
    if b in (0xD9, 0xDA, 0xDB):
        sz = 1 << (b - 0xD9)
        n = int.from_bytes(buf[pos : pos + sz], "big")
        pos += sz
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b in (0xDC, 0xDD):
        sz = 2 if b == 0xDC else 4
        n = int.from_bytes(buf[pos : pos + sz], "big")
        pos += sz
        lst = []
        for _ in range(n):
            v, pos = unpack_msgpack(buf, pos)
            lst.append(v)
        return lst, pos
    if b in (0xDE, 0xDF):
        sz = 2 if b == 0xDE else 4
        n = int.from_bytes(buf[pos : pos + sz], "big")
        pos += sz
        out = {}
        for _ in range(n):
            k, pos = unpack_msgpack(buf, pos)
            v, pos = unpack_msgpack(buf, pos)
            out[k] = v
        return out, pos
    raise ValueError(f"Unsupported MsgPack tag 0x{b:02x} at offset {pos - 1}")


_ISA_TABLE_CACHE: dict[Path, "Cdna3XmlDecoder"] = {}


def _extract_field(qword: int, ranges: list[list[int]]) -> int:
    val = 0
    shift = 0
    for bit_off, bit_cnt in ranges:
        part = (qword >> bit_off) & ((1 << bit_cnt) - 1)
        val |= part << shift
        shift += bit_cnt
    return val


def _eval_cond_ast(node: dict[str, Any], field_fn: Any) -> Any:
    kind = node.get("kind")
    if kind == "const":
        return bool(node["value"])
    if kind == "lit":
        return int(node["value"])
    if kind == "field":
        return int(field_fn(node["name"]))
    if kind == "array":
        return [int(_eval_cond_ast(x, field_fn)) for x in node["items"]]
    if kind == "==":
        return int(_eval_cond_ast(node["args"][0], field_fn)) == int(_eval_cond_ast(node["args"][1], field_fn))
    if kind == "!=":
        return int(_eval_cond_ast(node["args"][0], field_fn)) != int(_eval_cond_ast(node["args"][1], field_fn))
    if kind == "&&":
        return bool(_eval_cond_ast(node["args"][0], field_fn)) and bool(_eval_cond_ast(node["args"][1], field_fn))
    if kind == "||":
        return bool(_eval_cond_ast(node["args"][0], field_fn)) or bool(_eval_cond_ast(node["args"][1], field_fn))
    if kind == ".notwithin":
        v = int(_eval_cond_ast(node["args"][0], field_fn))
        arr = _eval_cond_ast(node["args"][1], field_fn)
        return v not in arr
    return True


def _decode_sreg_code(code: int, count: int) -> list[int]:
    # User SGPRs occupy codes 0..101 on CDNA3 (102..105 flat_scratch/xnack, 106..107 vcc, etc.)
    if 0 <= code <= 101:
        return [code + i for i in range(count) if code + i <= 101]
    return []


def _decode_vsrc_or_vdst(code: int, count: int, width_bits: int, is_acc: bool, allow_acc_512: bool) -> tuple[list[int], list[int], list[int]]:
    """Return `(vgprs, agprs, sgprs)` for a register encoding code."""
    vg: list[int] = []
    ag: list[int] = []
    sg: list[int] = []
    if allow_acc_512:
        # In ENC_VOP3 / ENC_VOP3P / VOP3P_MFMA, 9-bit src codes 256..511 encode VGPR 0..255 (or AGPR when acc).
        if 0 <= code <= 101 and width_bits == 9:
            return [], [], [code + i for i in range(count) if code + i <= 101]
        if 256 <= code <= 511 and width_bits == 9:
            base = code - 256
            if is_acc:
                ag = [base + i for i in range(count) if base + i < 256]
            else:
                vg = [base + i for i in range(count) if base + i < 256]
            return vg, ag, sg
        if width_bits == 8:
            # VDST in VOP3P_MFMA or VOP3: 0..255 indexed directly.
            if is_acc:
                ag = [code + i for i in range(count) if code + i < 256]
            else:
                vg = [code + i for i in range(count) if code + i < 256]
        return vg, ag, sg

    # Non-VOP3/3P 8-bit VGPR/AGPR fields (DS, MUBUF, FLAT, GLOBAL, SCRATCH, VOP1/VOP2/VOPC)
    if width_bits == 8:
        if is_acc:
            ag = [code + i for i in range(count) if code + i < 256]
        else:
            vg = [code + i for i in range(count) if code + i < 256]
        return vg, ag, sg

    # 9-bit SRC0 in VOP1/VOP2/VOPC
    if 0 <= code <= 101:
        sg = [code + i for i in range(count) if code + i <= 101]
    elif 256 <= code <= 511:
        base = code - 256
        if is_acc:
            ag = [base + i for i in range(count) if base + i < 256]
        else:
            vg = [base + i for i in range(count) if base + i < 256]
    return vg, ag, sg


class Cdna3XmlDecoder:
    """Machine-code decoder driven strictly by `specs/amdgpu/cdna3_isa_table.json`."""

    def __init__(self, table_path: Path = DEFAULT_ISA_TABLE) -> None:
        raw = json.loads(table_path.read_text(encoding="utf-8"))
        self.provenance = raw["provenance"]
        self.instructions: dict[str, dict[str, Any]] = raw["instructions"]
        self.encodings: list[dict[str, Any]] = raw["encodings"]
        self.enc_by_name: dict[str, dict[str, Any]] = {e["name"]: e for e in self.encodings}

        # Map (enc_name, opcode) -> list of (cond_name, instr_dict, enc_entry_dict)
        self.lookup: dict[tuple[str, int], list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
        for ins in self.instructions.values():
            for ie in ins["encodings"]:
                key = (ie["encoding_name"], int(ie["opcode"]))
                self.lookup.setdefault(key, []).append((ie["condition"], ins, ie))

        # Precompute word0 mask/id sets for fast encoding matching
        self.enc_matchers: list[tuple[dict[str, Any], int, set[int]]] = []
        for enc in self.encodings:
            mask_lo = int(enc["mask_lo_hex"], 16)
            ids_lo = {x & mask_lo for x in enc["ids_lo"]}
            self.enc_matchers.append((enc, mask_lo, ids_lo))

    @classmethod
    def get(cls, table_path: Path = DEFAULT_ISA_TABLE) -> "Cdna3XmlDecoder":
        rp = table_path.resolve()
        if rp not in _ISA_TABLE_CACHE:
            _ISA_TABLE_CACHE[rp] = cls(rp)
        return _ISA_TABLE_CACHE[rp]

    def _decode_operands(
        self,
        enc_name: str,
        qword: int,
        fields_spec: dict[str, list[list[int]]],
        ins: dict[str, Any],
        ie: dict[str, Any],
    ) -> dict[str, Any]:
        def get_field(fname: str) -> int:
            rngs = fields_spec.get(fname)
            if not rngs:
                return 0
            return _extract_field(qword, rngs)

        r_vg: list[int] = []
        w_vg: list[int] = []
        r_ag: list[int] = []
        w_ag: list[int] = []
        r_sg: list[int] = []
        w_sg: list[int] = []

        acc_global = get_field("ACC")
        acc_cd = get_field("ACC_CD") if "ACC_CD" in fields_spec else 0
        lds_bit = bool(get_field("LDS")) if enc_name in ("ENC_MUBUF", "ENC_MTBUF") and "LDS" in fields_spec else False
        glc_or_sc0 = (
            bool(get_field("GLC"))
            if "GLC" in fields_spec
            else bool(get_field("SC0")) if "SC0" in fields_spec else False
        )
        is_atomic = ("ATOMIC" in ins.get("subgroups", [])) or ("_atomic_" in ins["name"])

        is_vop3_family = enc_name in (
            "ENC_VOP3",
            "ENC_VOP3P",
            "VOP3_SDST_ENC",
            "VOP3P_MFMA",
        )

        m = ins["name"]
        for op in ie["operands"]:
            if op["implicit"]:
                continue
            fname = op["field"]
            if not fname or fname not in fields_spec:
                continue
            rngs = fields_spec[fname]
            field_bits = sum(c for _, c in rngs)
            size_bits = op["size_bits"] or 32
            reg_cnt = max(1, (size_bits + 31) // 32)
            # Adjust dynamic hardware register widths mandated by CDNA3 encoding bits:
            if enc_name in ("ENC_MUBUF", "ENC_MTBUF") and fname == "VADDR":
                reg_cnt = int(bool(get_field("OFFEN"))) + int(bool(get_field("IDXEN")))
                if reg_cnt == 0:
                    continue
            elif enc_name in ("ENC_FLAT_GLBL", "ENC_FLAT_SCRATCH") and fname == "ADDR":
                saddr = get_field("SADDR") if "SADDR" in fields_spec else 0x7F
                if saddr != 0x7F and saddr != 0x7C:
                    reg_cnt = 1
            otype = op["type"]
            val = _extract_field(qword, rngs)

            # Determine VGPR vs AGPR vs SGPR
            cur_vg: list[int] = []
            cur_ag: list[int] = []
            cur_sg: list[int] = []

            if otype in ("OPR_LABEL", "OPR_SIMM16", "OPR_SIMM32", "OPR_SIMM8", "OPR_SIMM4", "OPR_WAITCNT", "OPR_SENDMSG", "OPR_HWREG"):
                continue

            if fname == "SBASE" and enc_name == "ENC_SMEM":
                cur_sg = _decode_sreg_code(val << 1, max(2, reg_cnt))
            elif fname == "SRSRC" and enc_name in ("ENC_MUBUF", "ENC_MTBUF"):
                cur_sg = _decode_sreg_code(val << 2, max(4, reg_cnt))
            elif otype == "OPR_ACCVGPR" or otype == "OPR_SRC_ACCVGPR":
                _, cur_ag, _ = _decode_vsrc_or_vdst(val, reg_cnt, field_bits, is_acc=True, allow_acc_512=True)
            elif otype in ("OPR_VGPR", "OPR_SRC_VGPR"):
                cur_vg, _, _ = _decode_vsrc_or_vdst(val, reg_cnt, field_bits, is_acc=False, allow_acc_512=is_vop3_family)
            elif otype in ("OPR_VGPR_OR_ACCVGPR", "OPR_SRC_VGPR_OR_ACCVGPR", "OPR_SRC_VGPR_OR_ACCVGPR_OR_CONST"):
                if lds_bit and fname == "VDATA" and op["output"]:
                    # Hardware MUBUF/MTBUF LDS=1 writes directly into LDS memory (via M0+offset)
                    # and ignores VDATA without writing any vector register.
                    continue
                if enc_name == "VOP3P_MFMA":
                    if fname in ("VDST", "SRC2"):
                        is_acc = bool(acc_cd)
                    elif fname == "SRC0":
                        is_acc = bool(acc_global & 0x1)
                    elif fname == "SRC1":
                        is_acc = bool(acc_global & 0x2)
                    else:
                        is_acc = False
                elif enc_name in ("ENC_DS", "ENC_MUBUF", "ENC_MTBUF", "ENC_FLAT", "ENC_FLAT_GLBL", "ENC_FLAT_SCRATCH"):
                    is_acc = bool(acc_global) and fname in ("VDST", "VDATA", "DATA", "DATA0", "DATA1")
                else:
                    is_acc = False
                cur_vg, cur_ag, _ = _decode_vsrc_or_vdst(val, reg_cnt, field_bits, is_acc=is_acc, allow_acc_512=is_vop3_family)
                # Note: MFMA immediate/const src2 does not read registers
                if cur_sg and otype == "OPR_SRC_VGPR_OR_ACCVGPR_OR_CONST":
                    cur_sg = []
            elif otype == "OPR_VGPR_OR_LDS":
                if not lds_bit:
                    cur_vg, _, _ = _decode_vsrc_or_vdst(val, reg_cnt, field_bits, is_acc=False, allow_acc_512=False)
            elif otype in ("OPR_SDST", "OPR_SDST_NOVCC", "OPR_SREG", "OPR_SREG_NOVCC", "OPR_SMEM_OFFSET"):
                if enc_name == "ENC_SMEM" and fname == "SOFFSET" and get_field("SOFFSET_EN") == 0:
                    cur_sg = []
                else:
                    cur_sg = _decode_sreg_code(val, reg_cnt)
            elif otype in ("OPR_SSRC", "OPR_SSRC_NOLIT", "OPR_SSRC_LANESEL"):
                if enc_name == "ENC_MUBUF" and fname == "SRSRC":
                    cur_sg = _decode_sreg_code(val << 2, max(4, reg_cnt))
                else:
                    cur_sg = _decode_sreg_code(val, reg_cnt)
            elif otype in ("OPR_SRC", "OPR_SRC_NOLIT", "OPR_SRC_SIMPLE", "OPR_SRC_NOLDS"):
                cur_vg, cur_ag, cur_sg = _decode_vsrc_or_vdst(
                    val, reg_cnt, field_bits, is_acc=False, allow_acc_512=is_vop3_family
                )
            elif otype in ("OPR_SDST_EXEC", "OPR_SDST_M0", "OPR_VCC", "OPR_SSRC_SPECIAL_SCC", "OPR_PC", "OPR_GPUMEM", "OPR_DSMEM", "OPR_FLAT_SCRATCH"):
                continue

            op_is_input = op["input"]
            op_is_output = op["output"]
            if is_atomic and not glc_or_sc0 and fname in ("VDST", "VDATA", "SDATA", "DATA0"):
                # Hardware atomics without GLC/SC0 execute fire-and-forget and never write dst reg.
                op_is_output = False
                if fname == "VDST" or (enc_name == "ENC_SMEM" and ("_inc" in m or "_dec" in m)):
                    op_is_input = False

            if op_is_input:
                r_vg.extend(cur_vg)
                r_ag.extend(cur_ag)
                r_sg.extend(cur_sg)
            if op_is_output:
                w_vg.extend(cur_vg)
                w_ag.extend(cur_ag)
                w_sg.extend(cur_sg)

        # FLAT_GLBL / FLAT_SCRATCH: if SADDR < 124 (not off 0x7f), reads 64-bit SADDR pair!
        if enc_name in ("ENC_FLAT_GLBL", "ENC_FLAT_SCRATCH") and "SADDR" in fields_spec:
            saddr = get_field("SADDR")
            if 0 <= saddr <= 101:
                r_sg.extend([saddr, saddr + 1])

        def dedup(xs: list[int]) -> tuple[int, ...]:
            return tuple(dict.fromkeys(xs))

        rv, wv = dedup(r_vg), dedup(w_vg)
        ra, wa = dedup(r_ag), dedup(w_ag)
        rs, ws = dedup(r_sg), dedup(w_sg)

        r_sb = rv + tuple(SB_AGPR_OFFSET + x for x in ra) + tuple(SB_SGPR_OFFSET + x for x in rs)
        w_sb = wv + tuple(SB_AGPR_OFFSET + x for x in wa) + tuple(SB_SGPR_OFFSET + x for x in ws)

        # Waitcnt & branch fields
        branch_target: int | None = None
        wait_vmcnt = 65535
        wait_lgkmcnt = 65535
        wait_expcnt = 7
        lds_offset = 0
        lds_width_bytes = 0
        ds_addr_vgpr: int | None = None

        if m == "s_waitcnt" and "SIMM16" in fields_spec:
            simm16 = get_field("SIMM16")
            vm = (simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4)
            exp = (simm16 >> 4) & 0x7
            lgkm = (simm16 >> 8) & 0xF
            wait_vmcnt = 65535 if vm == 63 else vm
            wait_lgkmcnt = 65535 if lgkm == 15 else lgkm
            wait_expcnt = exp

        if enc_name == "ENC_DS":
            off0 = get_field("OFFSET0")
            off1 = get_field("OFFSET1")
            lds_offset = (off1 << 8) | off0
            ds_addr_vgpr = get_field("ADDR")
            if "b128" in m or "b96" in m:
                lds_width_bytes = 16
            elif "b64" in m:
                lds_width_bytes = 8
            elif "b32" in m:
                lds_width_bytes = 4
            elif "b16" in m or "u16" in m or "i16" in m:
                lds_width_bytes = 2
            elif "b8" in m or "u8" in m or "i8" in m:
                lds_width_bytes = 1
            else:
                lds_width_bytes = 4

        return {
            "read_sb": r_sb,
            "write_sb": w_sb,
            "read_vgprs": rv,
            "write_vgprs": wv,
            "read_agprs": ra,
            "write_agprs": wa,
            "read_sgprs": rs,
            "write_sgprs": ws,
            "lds_bit": lds_bit,
            "wait_vmcnt": wait_vmcnt,
            "wait_lgkmcnt": wait_lgkmcnt,
            "wait_expcnt": wait_expcnt,
            "lds_offset": lds_offset,
            "lds_width_bytes": lds_width_bytes,
            "ds_addr_vgpr": ds_addr_vgpr,
            "branch_target": branch_target,
        }

    def decode_one(self, code: bytes, offset: int, base_vaddr: int) -> DecodedInstr:
        pc = base_vaddr + offset
        if offset + 4 > len(code):
            return DecodedInstr(
                pc=pc,
                size=len(code) - offset,
                raw_words=(),
                mnemonic="unknown_trunc",
                encoding_name="UNKNOWN",
                opcode=0,
                cdna3_group="other",
                counter="none",
                reads_lds=False,
                writes_lds=False,
                writes_hbm=False,
                is_scratch=False,
                is_branch=False,
                is_cond_branch=False,
                is_indirect_branch=False,
                is_terminator=False,
                is_mfma=False,
                is_waitcnt=False,
                is_barrier=False,
                branch_target=None,
                wait_vmcnt=65535,
                wait_lgkmcnt=65535,
                wait_expcnt=7,
                read_sb=(),
                write_sb=(),
                read_vgprs=(),
                write_vgprs=(),
                read_agprs=(),
                write_agprs=(),
                read_sgprs=(),
                write_sgprs=(),
                decoded_ok=False,
                asm_text=".long trunc",
            )

        (w0,) = struct.unpack_from("<I", code, offset)
        w1 = struct.unpack_from("<I", code, offset + 4)[0] if offset + 8 <= len(code) else 0
        qword64 = w0 | (w1 << 32)

        # Note: order checks XML encodings by XML Order; when a 32-bit base encoding condition
        # holds, accept immediately if (enc_name, op) exists; otherwise continue to 64-bit variants.
        for enc, mask_lo, ids_lo in self.enc_matchers:
            if (w0 & mask_lo) not in ids_lo:
                continue
            bit_count = enc["bit_count"]
            if bit_count == 64 and offset + 8 > len(code):
                continue
            q = qword64 if bit_count == 64 else w0
            fields_spec = enc["fields"]
            if "OP" not in fields_spec:
                continue
            op_val = _extract_field(q, fields_spec["OP"])
            cands = self.lookup.get((enc["name"], op_val))
            if not cands:
                continue

            def get_f(fn: str) -> int:
                rngs = fields_spec.get(fn)
                return _extract_field(q, rngs) if rngs else 0

            cond_cache: dict[str, bool] = {}
            matched_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
            for cond_name, ins, ie in cands:
                if cond_name not in cond_cache:
                    expr = enc["conditions"].get(cond_name)
                    cond_cache[cond_name] = True if expr is None else bool(_eval_cond_ast(expr, get_f))
                if cond_cache[cond_name]:
                    matched_pair = (ins, ie)
                    break

            if matched_pair is None:
                continue

            ins, ie = matched_pair
            size = bit_count // 8
            raw_words = (w0, w1) if size == 8 else (w0,)
            info = self._decode_operands(enc["name"], q, fields_spec, ins, ie)

            branch_target = None
            if ins["is_branch"] and not ins["is_indirect_branch"] and "SIMM16" in fields_spec:
                simm16_raw = _extract_field(q, fields_spec["SIMM16"])
                simm16 = simm16_raw - 65536 if (simm16_raw & 0x8000) else simm16_raw
                branch_target = pc + 4 + simm16 * 4

            m = ins["name"]
            if m == "s_waitcnt":
                parts_w = []
                if info["wait_vmcnt"] < 65535:
                    parts_w.append(f"vmcnt({info['wait_vmcnt']})")
                if info["wait_expcnt"] < 7:
                    parts_w.append(f"expcnt({info['wait_expcnt']})")
                if info["wait_lgkmcnt"] < 65535:
                    parts_w.append(f"lgkmcnt({info['wait_lgkmcnt']})")
                asm_text = "s_waitcnt " + (" ".join(parts_w) if parts_w else "0")
            elif branch_target is not None:
                asm_text = f"{m} 0x{branch_target:x}"
            else:
                asm_text = m

            return DecodedInstr(
                pc=pc,
                size=size,
                raw_words=raw_words,
                mnemonic=m,
                encoding_name=enc["name"],
                opcode=op_val,
                cdna3_group=ins["cdna3_group"],
                counter=ins["counter"],
                reads_lds=ins["reads_lds"],
                writes_lds=ins["writes_lds"],
                writes_hbm=ins["writes_hbm"],
                is_scratch=ins["is_scratch"],
                is_branch=ins["is_branch"],
                is_cond_branch=ins["is_conditional_branch"],
                is_indirect_branch=ins["is_indirect_branch"],
                is_terminator=ins["is_terminator"],
                is_mfma=ins["is_mfma"],
                is_waitcnt=ins["is_waitcnt"],
                is_barrier=ins["is_barrier"],
                branch_target=branch_target,
                decoded_ok=True,
                asm_text=asm_text,
                read_sb=info["read_sb"],
                write_sb=info["write_sb"],
                read_vgprs=info["read_vgprs"],
                write_vgprs=info["write_vgprs"],
                read_agprs=info["read_agprs"],
                write_agprs=info["write_agprs"],
                read_sgprs=info["read_sgprs"],
                write_sgprs=info["write_sgprs"],
                lds_bit=info["lds_bit"],
                wait_vmcnt=info["wait_vmcnt"],
                wait_lgkmcnt=info["wait_lgkmcnt"],
                wait_expcnt=info["wait_expcnt"],
                lds_offset=info["lds_offset"],
                lds_width_bytes=info["lds_width_bytes"],
                ds_addr_vgpr=info["ds_addr_vgpr"],
            )

        return DecodedInstr(
            pc=pc,
            size=4,
            raw_words=(w0,),
            mnemonic=f"unk_0x{w0:08x}",
            encoding_name="UNKNOWN",
            opcode=0,
            cdna3_group="other",
            counter="none",
            reads_lds=False,
            writes_lds=False,
            writes_hbm=False,
            is_scratch=False,
            is_branch=False,
            is_cond_branch=False,
            is_indirect_branch=False,
            is_terminator=False,
            is_mfma=False,
            is_waitcnt=False,
            is_barrier=False,
            branch_target=None,
            wait_vmcnt=65535,
            wait_lgkmcnt=65535,
            wait_expcnt=7,
            read_sb=(),
            write_sb=(),
            read_vgprs=(),
            write_vgprs=(),
            read_agprs=(),
            write_agprs=(),
            read_sgprs=(),
            write_sgprs=(),
            decoded_ok=False,
            asm_text=f".long 0x{w0:08x}",
        )


def decode_amdgpu_co(co_path: Path, isa_table: Path = DEFAULT_ISA_TABLE) -> list[DecodedKernel]:
    """Parse an AMDGPU ELF64 `.co` code object and decode every kernel against `cdna3_isa_table.json`."""
    data = co_path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"{co_path} is not a 64-bit little-endian ELF binary")
    (e_machine,) = struct.unpack_from("<H", data, 0x12)
    if e_machine != EM_AMDGPU:
        raise ValueError(f"{co_path} ELF e_machine={e_machine}, expected {EM_AMDGPU} (EM_AMDGPU)")

    (e_shoff,) = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    shstr_off, shstr_sz = shdrs[e_shstrndx][4], shdrs[e_shstrndx][5]
    shstr = data[shstr_off : shstr_off + shstr_sz]

    secs: dict[str, tuple[int, ...]] = {}
    for sh in shdrs:
        end = shstr.find(b"\x00", sh[0])
        nm = shstr[sh[0] : end].decode("utf-8", errors="replace")
        secs[nm] = sh

    if ".text" not in secs:
        raise ValueError(f"{co_path} missing .text section")
    text_sh = secs[".text"]
    text_vaddr = text_sh[3]
    text_bytes = data[text_sh[4] : text_sh[4] + text_sh[5]]

    # Parse NT_AMDGPU_METADATA from .note
    target_arch = "gfx942"
    note_kernels: list[dict[str, Any]] = []
    if ".note" in secs:
        nsh = secs[".note"]
        ndata = data[nsh[4] : nsh[4] + nsh[5]]
        off = 0
        while off + 12 <= len(ndata):
            namesz, descsz, ntype = struct.unpack_from("<III", ndata, off)
            off += 12
            nname = ndata[off : off + namesz].rstrip(b"\x00").decode("utf-8", errors="replace")
            off += (namesz + 3) & ~3
            desc = ndata[off : off + descsz]
            off += (descsz + 3) & ~3
            if ntype == NT_AMDGPU_METADATA and "AMDGPU" in nname:
                meta, _ = unpack_msgpack(desc, 0)
                note_kernels = meta.get("amdhsa.kernels", [])

    # Parse .symtab symbols (.kd descriptors, FUNC entries, and code labels)
    kd_by_sym: dict[str, tuple[int, tuple[int, ...]]] = {}
    func_syms: dict[str, tuple[int, int]] = {}
    labels_by_pc: dict[int, str] = {}
    if ".symtab" in secs and ".strtab" in secs:
        symsh, strsh = secs[".symtab"], secs[".strtab"]
        sdata = data[symsh[4] : symsh[4] + symsh[5]]
        stdata = data[strsh[4] : strsh[4] + strsh[5]]
        entsz = symsh[9] or 24
        for j in range(len(sdata) // entsz):
            st_name, st_info, _, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", sdata, j * entsz)
            end = stdata.find(b"\x00", st_name)
            nm = stdata[st_name:end].decode("utf-8", errors="replace")
            if not nm:
                continue
            stype = st_info & 0xF
            if nm.endswith(".kd") and 0 < st_shndx < len(shdrs):
                kd_by_sym[nm] = (st_value, shdrs[st_shndx])
            elif stype == STT_FUNC:
                func_syms[nm] = (st_value, st_size)
            elif stype == 0 and text_vaddr <= st_value < text_vaddr + len(text_bytes):
                labels_by_pc[st_value] = nm

    if not note_kernels:
        note_kernels = [{".name": co_path.stem, ".symbol": f"{co_path.stem}.kd"}]

    decoder = Cdna3XmlDecoder.get(isa_table)
    out_kernels: list[DecodedKernel] = []

    for nk in note_kernels:
        kname = str(nk.get(".name", co_path.stem))
        ksym = str(nk.get(".symbol", f"{kname}.kd"))

        entry_vaddr = text_vaddr
        accum_offset: int | None = None
        kd_total_vec: int | None = None
        if ksym in kd_by_sym:
            kd_vaddr, kd_sh = kd_by_sym[ksym]
            kd_off = kd_sh[4] + (kd_vaddr - kd_sh[3])
            (entry_delta,) = struct.unpack_from("<q", data, kd_off + 0x10)
            rsrc3, rsrc1 = struct.unpack_from("<II", data, kd_off + 0x2C)
            entry_vaddr = kd_vaddr + entry_delta
            accum_offset = ((rsrc3 & 0x3F) + 1) * 4
            kd_total_vec = ((rsrc1 & 0x3F) + 1) * 8
        elif kname in func_syms:
            entry_vaddr = func_syms[kname][0]

        func_size = func_syms.get(kname, (entry_vaddr, 0))[1]
        start_off = max(0, entry_vaddr - text_vaddr)
        end_off = min(len(text_bytes), start_off + func_size) if func_size > 0 else len(text_bytes)

        # Decode linear stream, trimming trailing s_code_end (0xbf9f0000) / zero padding
        raw_instrs: list[DecodedInstr] = []
        off = start_off
        while off + 4 <= end_off:
            (w0,) = struct.unpack_from("<I", text_bytes, off)
            # Check trailing padding (zero words or s_code_end 0xbf9f0000) if past at least one s_endpgm
            if w0 in (0x00000000, 0xBF9F0000) and any(ins.is_terminator for ins in raw_instrs):
                rest_words = struct.unpack_from(f"<{(end_off - off) // 4}I", text_bytes, off)
                if all(rw in (0x00000000, 0xBF9F0000) for rw in rest_words):
                    break
            ins = decoder.decode_one(text_bytes, off, text_vaddr)
            raw_instrs.append(ins)
            off += max(4, ins.size)

        used_v = max([max(ins.read_vgprs + ins.write_vgprs) + 1 for ins in raw_instrs if ins.read_vgprs or ins.write_vgprs], default=0)
        used_a = max([max(ins.read_agprs + ins.write_agprs) + 1 for ins in raw_instrs if ins.read_agprs or ins.write_agprs], default=0)
        used_s = max([max(ins.read_sgprs + ins.write_sgprs) + 1 for ins in raw_instrs if ins.read_sgprs or ins.write_sgprs], default=0)

        note_vgpr = int(nk.get(".vgpr_count") or 0)
        note_agpr = int(nk.get(".agpr_count") or 0)
        note_sgpr = int(nk.get(".sgpr_count") or 0)
        total_vec = max(note_vgpr, kd_total_vec or 0)
        if note_agpr > 0 and total_vec >= note_agpr:
            elf_agpr = note_agpr
            elf_vgpr = max(total_vec - note_agpr, accum_offset or 0)
        elif accum_offset is not None and total_vec >= accum_offset:
            elf_vgpr = accum_offset
            elf_agpr = total_vec - accum_offset if used_a > 0 else 0
            if elf_agpr == 0:
                elf_vgpr = total_vec
        else:
            elf_vgpr = total_vec
            elf_agpr = note_agpr

        undec = [(ins.pc, ins.raw_words[0] if ins.raw_words else 0) for ins in raw_instrs if not ins.decoded_ok]
        dec_rate = (len(raw_instrs) - len(undec)) / len(raw_instrs) if raw_instrs else 1.0

        out_kernels.append(
            DecodedKernel(
                source_path=co_path,
                kernel_name=kname,
                target_arch=target_arch,
                elf_vgpr_count=elf_vgpr,
                elf_agpr_count=elf_agpr,
                elf_sgpr_count=note_sgpr,
                accum_offset=accum_offset,
                used_vgprs=used_v,
                used_agprs=used_a,
                used_sgprs=used_s,
                lds_bytes=int(nk.get(".group_segment_fixed_size") or 0),
                scratch_bytes=int(nk.get(".private_segment_fixed_size") or 0),
                kernarg_bytes=int(nk.get(".kernarg_segment_size") or 0),
                wavefront_size=int(nk.get(".wavefront_size") or 64),
                max_flat_workgroup_size=int(nk.get(".max_flat_workgroup_size") or 256),
                text_vaddr=text_vaddr,
                entry_vaddr=entry_vaddr,
                code_size_bytes=off - start_off,
                decoded_instrs=raw_instrs,
                undecoded_pcs=undec,
                label_names=labels_by_pc,
                decode_rate=dec_rate,
            )
        )

    return out_kernels
