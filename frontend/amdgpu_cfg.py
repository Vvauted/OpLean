"""Unified AMD CDNA3 (gfx942) CFG abstract-interpretation scoreboard solver, waitcnt redundancy
scanner, multi-width LDS swizzle/conflict auditor, and Lean 4 certificate emitter.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from .amdgpu_co_decoder import (
    Cdna3XmlDecoder,
    DEFAULT_ISA_TABLE,
    DecodedInstr,
    DecodedKernel,
    SB_AGPR_OFFSET,
    SB_SGPR_OFFSET,
    decode_amdgpu_co,
)
from .amdgpu_parser import cdna3_waves_per_simd


MAX_VM_DEPTH = 64
MAX_LGKM_DEPTH = 16
MAX_BLOCK_OPS = 64


@dataclass(frozen=True)
class CfgInstr:
    """Single instruction in a normalized CDNA3 control-flow graph."""

    loc: int
    loc_label: str
    mnemonic: str
    asm_text: str
    sb_op: str
    sb_args: tuple[Any, ...]
    read_sb: tuple[int, ...]
    write_sb: tuple[int, ...]
    is_branch: bool = False
    is_cond_branch: bool = False
    is_indirect_branch: bool = False
    is_terminator: bool = False
    is_waitcnt: bool = False
    is_barrier: bool = False
    branch_target: int | str | None = None
    writes_lds: bool = False
    reads_lds: bool = False
    writes_hbm: bool = False
    is_lds_dma: bool = False
    wait_vmcnt: int = 65535
    wait_lgkmcnt: int = 65535
    wait_expcnt: int = 7
    ds_width_bytes: int = 0
    ds_offset: int = 0
    ds_addr_vgpr: int | None = None
    lds_conflict_ways: int = 0
    lds_swizzle_detected: bool = False
    raw_ops: tuple[str, ...] = ()

    def to_lean_sbop(self) -> str:
        r_lit = "[" + ", ".join(str(x) for x in self.read_sb) + "]"
        w_lit = "[" + ", ".join(str(x) for x in self.write_sb) + "]"
        if self.sb_op == "issueVm":
            (w_hbm,) = self.sb_args
            return f".issueVm {r_lit} {w_lit} {'true' if w_hbm else 'false'}"
        if self.sb_op == "issueVmLds":
            return f".issueVmLds {r_lit}"
        if self.sb_op == "issueLgkm":
            r_lds, w_lds = self.sb_args
            return (
                f".issueLgkm {r_lit} {w_lit} "
                f"{'true' if r_lds else 'false'} {'true' if w_lds else 'false'}"
            )
        if self.sb_op == "valuOrMfma":
            return f".valuOrMfma {r_lit} {w_lit}"
        if self.sb_op == "waitcnt":
            vm, lgkm = self.sb_args
            return f".waitcnt {vm} {lgkm}"
        if self.sb_op == "sBarrier":
            return ".sBarrier"
        raise ValueError(f"Unsupported SbOp: {self.sb_op}")


@dataclass
class AmdgpuCfgBlock:
    idx: int
    label: str
    start_loc: int
    instrs: list[CfgInstr] = field(default_factory=list)
    succs: list[int] = field(default_factory=list)


@dataclass
class AmdgpuCfgIR:
    source_path: Path
    source_kind: str
    kernel_name: str
    target_arch: str
    num_vgpr: int
    num_agpr: int
    num_sgpr: int
    elf_vgpr: int
    elf_agpr: int
    elf_sgpr: int
    used_vgprs: int
    used_agprs: int
    used_sgprs: int
    accum_offset: int | None
    lds_bytes: int
    scratch_bytes: int
    waves_per_simd: int
    waves_per_simd_used: int
    blocks: list[AmdgpuCfgBlock] = field(default_factory=list)
    back_edges: list[tuple[int, int]] = field(default_factory=list)
    loop_headers: list[int] = field(default_factory=list)
    decode_rate: float = 1.0
    undecoded_count: int = 0
    static_issues: list[dict[str, Any]] = field(default_factory=list)


def _reg_label(sb_id: int) -> str:
    if sb_id >= SB_SGPR_OFFSET:
        return f"s{sb_id - SB_SGPR_OFFSET}"
    if sb_id >= SB_AGPR_OFFSET:
        return f"a{sb_id - SB_AGPR_OFFSET}"
    return f"v{sb_id}"


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"k_{cleaned}"
    return cleaned


def _compute_back_edges(blocks: list[AmdgpuCfgBlock]) -> tuple[list[tuple[int, int]], list[int]]:
    if not blocks:
        return [], []
    color: dict[int, int] = {}  # 0=unvisited, 1=on_stack, 2=done
    back_edges: list[tuple[int, int]] = []
    stack: list[tuple[int, int]] = [(0, 0)]
    color[0] = 1
    while stack:
        u, si = stack[-1]
        succs = blocks[u].succs
        if si < len(succs):
            stack[-1] = (u, si + 1)
            v = succs[si]
            c = color.get(v, 0)
            if c == 1:
                back_edges.append((u, v))
            elif c == 0:
                color[v] = 1
                stack.append((v, 0))
        else:
            color[u] = 2
            stack.pop()
    headers = sorted({v for _, v in back_edges})
    return back_edges, headers


def _split_long_blocks(blocks: list[AmdgpuCfgBlock], max_ops: int = MAX_BLOCK_OPS) -> list[AmdgpuCfgBlock]:
    """Split oversized basic blocks at internal fallthrough points while preserving exact CFG paths."""
    if all(len(b.instrs) <= max_ops for b in blocks):
        return blocks

    new_blocks: list[AmdgpuCfgBlock] = []
    first_chunk_idx: dict[int, int] = {}
    chunks_per_orig: list[list[AmdgpuCfgBlock]] = []

    for b in blocks:
        first_chunk_idx[b.idx] = len(new_blocks)
        if len(b.instrs) <= max_ops:
            nb = AmdgpuCfgBlock(
                idx=len(new_blocks),
                label=b.label,
                start_loc=b.start_loc,
                instrs=list(b.instrs),
                succs=list(b.succs),
            )
            new_blocks.append(nb)
            chunks_per_orig.append([nb])
        else:
            local_chunks: list[AmdgpuCfgBlock] = []
            for ci in range(0, len(b.instrs), max_ops):
                sl = b.instrs[ci : ci + max_ops]
                nb = AmdgpuCfgBlock(
                    idx=len(new_blocks),
                    label=b.label if ci == 0 else f"{b.label}_p{ci // max_ops}",
                    start_loc=sl[0].loc if sl else b.start_loc,
                    instrs=sl,
                    succs=[],
                )
                new_blocks.append(nb)
                local_chunks.append(nb)
            chunks_per_orig.append(local_chunks)

    for orig_b, local_chunks in zip(blocks, chunks_per_orig):
        for i in range(len(local_chunks) - 1):
            local_chunks[i].succs = [local_chunks[i + 1].idx]
        local_chunks[-1].succs = [first_chunk_idx[s] for s in orig_b.succs]

    return new_blocks


def cfg_from_decoded_kernel(dk: DecodedKernel) -> AmdgpuCfgIR:
    """Construct `AmdgpuCfgIR` from a binary `.co` decoded kernel."""
    pc_to_idx = {ins.pc: idx for idx, ins in enumerate(dk.decoded_instrs)}
    leaders: set[int] = {0} if dk.decoded_instrs else set()
    for idx, ins in enumerate(dk.decoded_instrs):
        if ins.is_branch or ins.is_terminator:
            if idx + 1 < len(dk.decoded_instrs):
                leaders.add(idx + 1)
            if ins.branch_target is not None and ins.branch_target in pc_to_idx:
                leaders.add(pc_to_idx[ins.branch_target])

    sorted_leaders = sorted(leaders)
    leader_to_block = {l_idx: b_idx for b_idx, l_idx in enumerate(sorted_leaders)}

    blocks: list[AmdgpuCfgBlock] = []
    for b_idx, start_i in enumerate(sorted_leaders):
        end_i = sorted_leaders[b_idx + 1] if b_idx + 1 < len(sorted_leaders) else len(dk.decoded_instrs)
        slice_ins = dk.decoded_instrs[start_i:end_i]
        cfg_ins: list[CfgInstr] = []
        for ins in slice_ins:
            sb_op, sb_args, r_sb, w_sb = ins.to_sb_event()
            cfg_ins.append(
                CfgInstr(
                    loc=ins.pc,
                    loc_label=f"0x{ins.pc:x}",
                    mnemonic=ins.mnemonic,
                    asm_text=ins.asm_text,
                    sb_op=sb_op,
                    sb_args=sb_args,
                    read_sb=r_sb,
                    write_sb=w_sb,
                    is_branch=ins.is_branch,
                    is_cond_branch=ins.is_cond_branch,
                    is_indirect_branch=ins.is_indirect_branch,
                    is_terminator=ins.is_terminator,
                    is_waitcnt=ins.is_waitcnt,
                    is_barrier=ins.is_barrier,
                    branch_target=ins.branch_target,
                    writes_lds=ins.writes_lds or ins.lds_bit,
                    reads_lds=ins.reads_lds,
                    writes_hbm=ins.writes_hbm,
                    is_lds_dma=ins.lds_bit,
                    wait_vmcnt=ins.wait_vmcnt,
                    wait_lgkmcnt=ins.wait_lgkmcnt,
                    wait_expcnt=ins.wait_expcnt,
                    ds_width_bytes=ins.lds_width_bytes,
                    ds_offset=ins.lds_offset,
                    ds_addr_vgpr=ins.ds_addr_vgpr,
                )
            )
        succs: list[int] = []
        if slice_ins:
            last = slice_ins[-1]
            if last.is_terminator:
                succs = []
            elif last.is_branch:
                if last.branch_target is not None and last.branch_target in pc_to_idx:
                    tgt_blk = leader_to_block[pc_to_idx[last.branch_target]]
                    succs.append(tgt_blk)
                if last.is_cond_branch and end_i in leader_to_block:
                    ft_blk = leader_to_block[end_i]
                    if ft_blk not in succs:
                        succs.append(ft_blk)
            else:
                if end_i in leader_to_block:
                    succs.append(leader_to_block[end_i])

        start_pc = slice_ins[0].pc if slice_ins else dk.entry_vaddr
        lbl = dk.label_names.get(start_pc, f"BB_{b_idx}_{start_pc:x}")
        blocks.append(AmdgpuCfgBlock(idx=b_idx, label=lbl, start_loc=start_pc, instrs=cfg_ins, succs=succs))

    blocks = _split_long_blocks(blocks, MAX_BLOCK_OPS)
    back_edges, loop_headers = _compute_back_edges(blocks)

    static_issues: list[dict[str, Any]] = []
    if dk.lds_bytes > 65536:
        static_issues.append(
            {
                "loc": "metadata",
                "severity": "FAIL",
                "code": "AMDGPU_LDS_OVERFLOW",
                "message": f"LDS fixed allocation {dk.lds_bytes}B exceeds 65536B CU limit.",
            }
        )
    if dk.scratch_bytes > 0 or any(ins.is_scratch for ins in dk.decoded_instrs):
        static_issues.append(
            {
                "loc": "metadata",
                "severity": "FAIL",
                "code": "AMDGPU_REGISTER_SPILL",
                "message": f"Non-zero scratch usage detected ({dk.scratch_bytes}B private segment).",
            }
        )
    if dk.undecoded_pcs:
        static_issues.append(
            {
                "loc": f"0x{dk.undecoded_pcs[0][0]:x}",
                "severity": "FAIL",
                "code": "AMDGPU_DECODE_ERROR",
                "message": f"{len(dk.undecoded_pcs)} undecoded instruction(s); first at 0x{dk.undecoded_pcs[0][0]:x}.",
            }
        )
    if any(ins.is_indirect_branch for ins in dk.decoded_instrs):
        static_issues.append(
            {
                "loc": "cfg",
                "severity": "FAIL",
                "code": "AMDGPU_INDIRECT_BRANCH",
                "message": "Indirect branch present; static CFG may be incomplete.",
            }
        )
    if (dk.elf_vgpr_count + dk.elf_agpr_count > 512) or dk.elf_sgpr_count > 112 or dk.used_sgprs > 102:
        static_issues.append(
            {
                "loc": "metadata",
                "severity": "FAIL",
                "code": "AMDGPU_VGPR_OVERFLOW",
                "message": (
                    f"ELF resource overflow: v={dk.elf_vgpr_count}, a={dk.elf_agpr_count}, "
                    f"elf_s={dk.elf_sgpr_count}, used_s={dk.used_sgprs}."
                ),
            }
        )

    # For CDNA3 occupancy theorem `cdna3WavesPerSimd num_vgpr num_agpr num_sgpr`, use user SGPR
    # count (`used_sgprs`, capped <= 102 when ELF hardware sgpr granule <= 112) since ELF `.sgpr_count`
    # includes the 6 architectural registers (VCC + FLAT_SCRATCH + XNACK) rounded to multiples of 16.
    model_sgpr = dk.used_sgprs if dk.elf_sgpr_count <= 112 else dk.elf_sgpr_count
    waves_alloc = cdna3_waves_per_simd(dk.elf_vgpr_count, dk.elf_agpr_count, model_sgpr)
    waves_used = cdna3_waves_per_simd(dk.used_vgprs, dk.used_agprs, dk.used_sgprs)

    return AmdgpuCfgIR(
        source_path=dk.source_path,
        source_kind="co",
        kernel_name=dk.kernel_name,
        target_arch=dk.target_arch,
        num_vgpr=dk.elf_vgpr_count,
        num_agpr=dk.elf_agpr_count,
        num_sgpr=model_sgpr,
        elf_vgpr=dk.elf_vgpr_count,
        elf_agpr=dk.elf_agpr_count,
        elf_sgpr=dk.elf_sgpr_count,
        used_vgprs=dk.used_vgprs,
        used_agprs=dk.used_agprs,
        used_sgprs=dk.used_sgprs,
        accum_offset=dk.accum_offset,
        lds_bytes=dk.lds_bytes,
        scratch_bytes=dk.scratch_bytes,
        waves_per_simd=waves_alloc,
        waves_per_simd_used=waves_used,
        blocks=blocks,
        back_edges=back_edges,
        loop_headers=loop_headers,
        decode_rate=dk.decode_rate,
        undecoded_count=len(dk.undecoded_pcs),
        static_issues=static_issues,
    )


_REG_TOKEN_RE = re.compile(r"^([vasVAS])(?:\[(\d+):(\d+)\]|(\d+))$")
_MOD_TOKEN_RE = re.compile(
    r"^(?:off|lds|glc|slc|sc0|sc1|nt|dlc|offen|idxen|offset\d*:-?\d+|op_sel:\[[^\]]*\])$",
    re.IGNORECASE,
)


def _extract_asm_regs(tok: str) -> tuple[str | None, list[int]]:
    s = tok.strip()
    m = _REG_TOKEN_RE.match(s)
    if not m:
        return None, []
    k = m.group(1).lower()
    if m.group(2) is not None:
        lo, hi = int(m.group(2)), int(m.group(3))
        return k, list(range(lo, hi + 1)) if hi >= lo else []
    idx = int(m.group(4))
    return k, [idx]


def _regs_to_sb(kind: str | None, idxs: list[int]) -> list[int]:
    if kind == "v":
        return [x for x in idxs if 0 <= x < 256]
    if kind == "a":
        return [SB_AGPR_OFFSET + x for x in idxs if 0 <= x < 256]
    if kind == "s":
        return [SB_SGPR_OFFSET + x for x in idxs if 0 <= x <= 101]
    return []


def parse_amdgpu_cfg_asm(asm_path: Path, isa_table: Path = DEFAULT_ISA_TABLE) -> AmdgpuCfgIR:
    """Parse multi-block cyclic AMD CDNA3 `.s` assembly into `AmdgpuCfgIR`."""
    dec = Cdna3XmlDecoder.get(isa_table)
    raw = asm_path.read_text(encoding="utf-8")
    raw = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), raw, flags=re.S)

    kernel_name = asm_path.stem
    target_arch = "gfx942"
    next_free_vgpr: int | None = None
    next_free_sgpr: int | None = None
    accum_offset: int | None = None
    lds_bytes = 0
    scratch_bytes = 0
    yaml_agpr: int | None = None
    yaml_vgpr: int | None = None
    yaml_sgpr: int | None = None

    items: list[tuple[str, Any]] = []  # ("label", name) or ("instr", CfgInstr)
    static_issues: list[dict[str, Any]] = []
    max_v, max_a, max_s = -1, -1, -1

    def track_sb(sb_list: list[int]) -> None:
        nonlocal max_v, max_a, max_s
        for x in sb_list:
            if x >= SB_SGPR_OFFSET:
                max_s = max(max_s, x - SB_SGPR_OFFSET)
            elif x >= SB_AGPR_OFFSET:
                max_a = max(max_a, x - SB_AGPR_OFFSET)
            else:
                max_v = max(max_v, x)

    for line_no, orig_line in enumerate(raw.splitlines(), start=1):
        line = orig_line.split(";", 1)[0].split("//", 1)[0].strip()
        if not line:
            continue

        # Directives & metadata (supporting both .amdhsa_* and YAML .amdgpu_metadata)
        if m := re.match(r'^\.amdgcn_target\s+"([^"]+)"', line):
            target_arch = m.group(1).split("--")[-1]
            continue
        if m := re.match(r"^\.amdhsa_kernel\s+([A-Za-z0-9_$.]+)", line):
            kernel_name = m.group(1)
            continue
        if m := re.match(r"^\.amdhsa_next_free_vgpr\s+(\d+)", line):
            next_free_vgpr = int(m.group(1))
            continue
        if m := re.match(r"^\.amdhsa_next_free_sgpr\s+(\d+)", line):
            next_free_sgpr = int(m.group(1))
            continue
        if m := re.match(r"^\.amdhsa_accum_offset\s+(\d+)", line):
            accum_offset = int(m.group(1))
            continue
        if m := re.match(r"^\.amdhsa_group_segment_fixed_size\s+(\d+)", line):
            lds_bytes = int(m.group(1))
            continue
        if m := re.match(r"^\.amdhsa_private_segment_fixed_size\s+(\d+)", line):
            scratch_bytes = max(scratch_bytes, int(m.group(1)))
            continue
        if m := re.match(r"^\.vgpr_count:\s*(\d+)", line):
            yaml_vgpr = int(m.group(1))
            continue
        if m := re.match(r"^\.agpr_count:\s*(\d+)", line):
            yaml_agpr = int(m.group(1))
            continue
        if m := re.match(r"^\.sgpr_count:\s*(\d+)", line):
            yaml_sgpr = int(m.group(1))
            continue
        if m := re.match(r"^\.group_segment_fixed_size:\s*(\d+)", line):
            lds_bytes = int(m.group(1))
            continue
        if m := re.match(r"^\.private_segment_fixed_size:\s*(\d+)", line):
            scratch_bytes = max(scratch_bytes, int(m.group(1)))
            continue

        if line.endswith(":") and not line.startswith("."):
            lbl = line[:-1].strip()
            items.append(("label", lbl))
            continue
        if line.startswith("."):
            # Handle `.Lfoo:` labels
            if line.endswith(":"):
                items.append(("label", line[:-1].strip()))
            continue

        parts = line.split(None, 1)
        raw_op = parts[0].lower()
        base_op = re.sub(r"_(?:e32|e64)$", "", raw_op)
        arg_str = parts[1].strip() if len(parts) > 1 else ""
        comma_tokens = [a.strip() for a in arg_str.split(",") if a.strip()] if arg_str else []

        # Flatten space-separated trailing modifiers (`offset:16`, `offen`, `lds`, etc.)
        mods: list[str] = []
        clean_ops: list[str] = []
        for idx_tok, tok in enumerate(comma_tokens):
            sub = tok.split()
            kept: list[str] = []
            for st in sub:
                if _MOD_TOKEN_RE.match(st):
                    mods.append(st.lower())
                else:
                    kept.append(st)
            if kept:
                clean_ops.append(" ".join(kept))

        if base_op == "s_nop":
            continue

        if base_op == "s_waitcnt":
            vm_cnt, lgkm_cnt, exp_cnt = 65535, 65535, 7
            if re.fullmatch(r"(?:0x[0-9a-fA-F]+|\d+)", arg_str):
                if int(arg_str, 0) == 0:
                    vm_cnt, lgkm_cnt, exp_cnt = 0, 0, 0
            else:
                if m_vm := re.search(r"vmcnt\((\d+)\)", arg_str):
                    vm_cnt = int(m_vm.group(1))
                if m_lg := re.search(r"lgkmcnt\((\d+)\)", arg_str):
                    lgkm_cnt = int(m_lg.group(1))
                if m_ex := re.search(r"expcnt\((\d+)\)", arg_str):
                    exp_cnt = int(m_ex.group(1))
            items.append(
                (
                    "instr",
                    CfgInstr(
                        loc=line_no,
                        loc_label=f"L{line_no}",
                        mnemonic="s_waitcnt",
                        asm_text=line,
                        sb_op="waitcnt",
                        sb_args=(vm_cnt, lgkm_cnt),
                        read_sb=(),
                        write_sb=(),
                        is_waitcnt=True,
                        wait_vmcnt=vm_cnt,
                        wait_lgkmcnt=lgkm_cnt,
                        wait_expcnt=exp_cnt,
                    ),
                )
            )
            continue

        if base_op == "s_barrier":
            items.append(
                (
                    "instr",
                    CfgInstr(
                        loc=line_no,
                        loc_label=f"L{line_no}",
                        mnemonic="s_barrier",
                        asm_text=line,
                        sb_op="sBarrier",
                        sb_args=(),
                        read_sb=(),
                        write_sb=(),
                        is_barrier=True,
                    ),
                )
            )
            continue

        spec = dec.instructions.get(base_op)
        if spec is None:
            # Resolve alias or normalized name like v_add_u32 vs v_add_nc_u32
            norm_map = {"v_add_u32": "v_add_nc_u32", "v_sub_u32": "v_sub_nc_u32"}
            spec = dec.instructions.get(norm_map.get(base_op, base_op))

        is_branch = bool(spec["is_branch"]) if spec else (base_op == "s_branch" or base_op.startswith("s_cbranch"))
        is_cond = bool(spec["is_conditional_branch"]) if spec else base_op.startswith("s_cbranch")
        is_term = bool(spec["is_terminator"]) if spec else base_op in ("s_endpgm", "s_trap")

        if is_branch:
            tgt = clean_ops[0] if clean_ops else None
            items.append(
                (
                    "instr",
                    CfgInstr(
                        loc=line_no,
                        loc_label=f"L{line_no}",
                        mnemonic=base_op,
                        asm_text=line,
                        sb_op="valuOrMfma",
                        sb_args=(),
                        read_sb=(),
                        write_sb=(),
                        is_branch=True,
                        is_cond_branch=is_cond,
                        branch_target=tgt,
                    ),
                )
            )
            continue

        if is_term:
            items.append(
                (
                    "instr",
                    CfgInstr(
                        loc=line_no,
                        loc_label=f"L{line_no}",
                        mnemonic=base_op,
                        asm_text=line,
                        sb_op="valuOrMfma",
                        sb_args=(),
                        read_sb=(),
                        write_sb=(),
                        is_terminator=True,
                    ),
                )
            )
            continue

        lds_bit = ("lds" in mods) and (base_op.startswith("buffer_load_") or base_op.startswith("tbuffer_load_"))
        counter = str(spec["counter"]) if spec else (
            "vmcnt"
            if base_op.startswith(("global_", "buffer_", "flat_", "scratch_", "tbuffer_", "image_"))
            else "lgkmcnt"
            if base_op.startswith(("ds_", "s_load", "s_store", "s_buffer_load"))
            else "none"
        )
        reads_lds = bool(spec["reads_lds"]) if spec else base_op.startswith("ds_read")
        writes_lds = bool(spec["writes_lds"]) if spec else base_op.startswith("ds_write")
        writes_hbm = bool(spec["writes_hbm"]) if spec else ("_store" in base_op or "_atomic" in base_op)
        is_scratch = bool(spec["is_scratch"]) if spec else base_op.startswith("scratch_")

        if is_scratch:
            scratch_bytes = max(scratch_bytes, 256)
            static_issues.append(
                {
                    "loc": f"L{line_no}",
                    "severity": "FAIL",
                    "code": "AMDGPU_REGISTER_SPILL",
                    "message": f"Spill instruction {base_op} detected ({line}).",
                }
            )

        # Infer read_sb and write_sb from clean_ops + XML operand directions (or standard conventions)
        r_sb: list[int] = []
        w_sb: list[int] = []
        ds_offset = 0
        ds_width = 0
        ds_addr_vgpr: int | None = None
        for mt in mods:
            if m_off := re.match(r"offset\d*:(-?\d+)", mt):
                ds_offset += int(m_off.group(1))

        if lds_bit:
            # `buffer_load_* vaddr, s[0:3], s4 ... lds` -> ALL operands are read inputs; no VGPR written.
            for tok in clean_ops:
                k, idxs = _extract_asm_regs(tok)
                r_sb.extend(_regs_to_sb(k, idxs))
            writes_lds = True
        elif base_op.startswith("v_mfma_"):
            # d, a, b, c: writes d, reads a, b, c
            for i_op, tok in enumerate(clean_ops):
                k, idxs = _extract_asm_regs(tok)
                sbs = _regs_to_sb(k, idxs)
                if i_op == 0:
                    w_sb.extend(sbs)
                else:
                    r_sb.extend(sbs)
        elif spec and spec["encodings"]:
            # Pick encoding matching operand count cleanly
            chosen_ie = spec["encodings"][0]
            for ie in spec["encodings"]:
                expl = [o for o in ie["operands"] if not o["implicit"] and o.get("field") != "LITERAL"]
                if len(expl) == len(clean_ops):
                    chosen_ie = ie
                    break
            expl_ops = [o for o in chosen_ie["operands"] if not o["implicit"] and o.get("field") != "LITERAL"]
            if len(expl_ops) == len(clean_ops):
                for tok, o_meta in zip(clean_ops, expl_ops):
                    k, idxs = _extract_asm_regs(tok)
                    sbs = _regs_to_sb(k, idxs)
                    if o_meta["input"]:
                        r_sb.extend(sbs)
                    if o_meta["output"]:
                        w_sb.extend(sbs)
            else:
                # Fallback: stores read all operands; others write operand 0 and read 1..
                is_store = writes_lds or writes_hbm or base_op.startswith(("s_cmp", "v_cmp"))
                for i_op, tok in enumerate(clean_ops):
                    k, idxs = _extract_asm_regs(tok)
                    sbs = _regs_to_sb(k, idxs)
                    if is_store or i_op > 0:
                        r_sb.extend(sbs)
                    else:
                        w_sb.extend(sbs)
        else:
            is_store = writes_lds or writes_hbm or base_op.startswith(("s_cmp", "v_cmp"))
            for i_op, tok in enumerate(clean_ops):
                k, idxs = _extract_asm_regs(tok)
                sbs = _regs_to_sb(k, idxs)
                if is_store or i_op > 0:
                    r_sb.extend(sbs)
                else:
                    w_sb.extend(sbs)

        if base_op.startswith("ds_"):
            if "b128" in base_op or "b96" in base_op:
                ds_width = 16
            elif "b64" in base_op:
                ds_width = 8
            elif "b32" in base_op:
                ds_width = 4
            # Identify DS address VGPR
            addr_tok = clean_ops[0] if writes_lds and not reads_lds else (clean_ops[1] if len(clean_ops) > 1 else "")
            ak, aidxs = _extract_asm_regs(addr_tok)
            if ak == "v" and aidxs:
                ds_addr_vgpr = aidxs[0]

        r_sb_dedup = tuple(dict.fromkeys(r_sb))
        w_sb_dedup = tuple(dict.fromkeys(w_sb))
        track_sb(list(r_sb_dedup) + list(w_sb_dedup))

        if counter == "vmcnt":
            sb_op = "issueVmLds" if lds_bit else "issueVm"
            sb_args = () if lds_bit else (writes_hbm,)
        elif counter == "lgkmcnt":
            sb_op = "issueLgkm"
            sb_args = (reads_lds, writes_lds)
        else:
            sb_op = "valuOrMfma"
            sb_args = ()

        items.append(
            (
                "instr",
                CfgInstr(
                    loc=line_no,
                    loc_label=f"L{line_no}",
                    mnemonic=base_op,
                    asm_text=line,
                    sb_op=sb_op,
                    sb_args=sb_args,
                    read_sb=r_sb_dedup,
                    write_sb=w_sb_dedup,
                    writes_lds=writes_lds,
                    reads_lds=reads_lds,
                    writes_hbm=writes_hbm,
                    is_lds_dma=lds_bit,
                    ds_width_bytes=ds_width,
                    ds_offset=ds_offset,
                    ds_addr_vgpr=ds_addr_vgpr,
                    raw_ops=tuple(clean_ops),
                ),
            )
        )

    # Split flat item stream into basic blocks using label positions and branch/terminator boundaries
    instr_indices = [idx for idx, (kind, _) in enumerate(items) if kind == "instr"]
    label_to_item: dict[str, int] = {}
    for idx, (kind, val) in enumerate(items):
        if kind == "label":
            label_to_item[val] = idx

    # Map each item index (label or instr) to the next instruction index in flat instrs list
    flat_instrs: list[CfgInstr] = []
    item_to_instr_idx: dict[int, int] = {}
    for idx, (kind, val) in enumerate(items):
        if kind == "instr":
            item_to_instr_idx[idx] = len(flat_instrs)
            flat_instrs.append(val)
    for idx, (kind, _) in enumerate(items):
        if kind == "label":
            nxt = next((j for j in range(idx + 1, len(items)) if items[j][0] == "instr"), len(items) - 1)
            if nxt in item_to_instr_idx:
                item_to_instr_idx[idx] = item_to_instr_idx[nxt]

    label_to_instr_idx = {
        lbl: item_to_instr_idx[it_idx]
        for lbl, it_idx in label_to_item.items()
        if it_idx in item_to_instr_idx
    }

    leaders: set[int] = {0} if flat_instrs else set()
    for lbl_i in label_to_instr_idx.values():
        leaders.add(lbl_i)
    for i_idx, ins in enumerate(flat_instrs):
        if (ins.is_branch or ins.is_terminator) and i_idx + 1 < len(flat_instrs):
            leaders.add(i_idx + 1)
    sorted_leaders = sorted(leaders)
    leader_to_blk = {li: bi for bi, li in enumerate(sorted_leaders)}
    rev_lbl = {i_idx: lbl for lbl, i_idx in label_to_instr_idx.items()}

    blocks: list[AmdgpuCfgBlock] = []
    for bi, start_i in enumerate(sorted_leaders):
        end_i = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else len(flat_instrs)
        sl = flat_instrs[start_i:end_i]
        succs: list[int] = []
        if sl:
            last = sl[-1]
            if last.is_terminator:
                succs = []
            elif last.is_branch:
                if isinstance(last.branch_target, str) and last.branch_target in label_to_instr_idx:
                    succs.append(leader_to_blk[label_to_instr_idx[last.branch_target]])
                if last.is_cond_branch and end_i in leader_to_blk:
                    ft = leader_to_blk[end_i]
                    if ft not in succs:
                        succs.append(ft)
            elif end_i in leader_to_blk:
                succs.append(leader_to_blk[end_i])
        lbl = rev_lbl.get(start_i, f"BB_{bi}")
        start_loc = sl[0].loc if sl else 1
        blocks.append(AmdgpuCfgBlock(idx=bi, label=lbl, start_loc=start_loc, instrs=sl, succs=succs))

    blocks = _split_long_blocks(blocks, MAX_BLOCK_OPS)
    back_edges, loop_headers = _compute_back_edges(blocks)

    used_v = max_v + 1 if max_v >= 0 else 0
    used_a = max_a + 1 if max_a >= 0 else 0
    used_s = max_s + 1 if max_s >= 0 else 0

    if yaml_vgpr is not None or yaml_agpr is not None or yaml_sgpr is not None:
        num_vgpr = max(yaml_vgpr or 0, used_v)
        num_agpr = max(yaml_agpr or 0, used_a)
        num_sgpr = max(yaml_sgpr or 0, used_s)
    elif accum_offset is not None and next_free_vgpr is not None and next_free_vgpr >= accum_offset:
        num_vgpr = max(accum_offset, used_v)
        num_agpr = max(next_free_vgpr - accum_offset, used_a)
        num_sgpr = max(next_free_sgpr or 0, used_s)
    else:
        num_vgpr = max(next_free_vgpr or 0, used_v)
        num_agpr = used_a
        num_sgpr = max(next_free_sgpr or 0, used_s)

    waves_alloc = cdna3_waves_per_simd(num_vgpr, num_agpr, num_sgpr)
    waves_used = cdna3_waves_per_simd(used_v, used_a, used_s)
    if lds_bytes > 65536:
        static_issues.append(
            {
                "loc": "metadata",
                "severity": "FAIL",
                "code": "AMDGPU_LDS_OVERFLOW",
                "message": f"LDS allocation {lds_bytes}B exceeds 65536B CDNA3 CU limit.",
            }
        )
    if scratch_bytes > 0 and not any(iss["code"] == "AMDGPU_REGISTER_SPILL" for iss in static_issues):
        static_issues.append(
            {
                "loc": "metadata",
                "severity": "FAIL",
                "code": "AMDGPU_REGISTER_SPILL",
                "message": f"Private scratch allocation {scratch_bytes}B indicates register spilling.",
            }
        )
    if waves_alloc == 0:
        static_issues.append(
            {
                "loc": "metadata",
                "severity": "FAIL",
                "code": "AMDGPU_VGPR_OVERFLOW",
                "message": f"Zero occupancy (waves/SIMD=0): v={num_vgpr}, a={num_agpr}, s={num_sgpr}.",
            }
        )

    return AmdgpuCfgIR(
        source_path=asm_path,
        source_kind="asm",
        kernel_name=kernel_name,
        target_arch=target_arch,
        num_vgpr=num_vgpr,
        num_agpr=num_agpr,
        num_sgpr=num_sgpr,
        elf_vgpr=num_vgpr,
        elf_agpr=num_agpr,
        elf_sgpr=num_sgpr,
        used_vgprs=used_v,
        used_agprs=used_a,
        used_sgprs=used_s,
        accum_offset=accum_offset,
        lds_bytes=lds_bytes,
        scratch_bytes=scratch_bytes,
        waves_per_simd=waves_alloc,
        waves_per_simd_used=waves_used,
        blocks=blocks,
        back_edges=back_edges,
        loop_headers=loop_headers,
        decode_rate=1.0,
        undecoded_count=0,
        static_issues=static_issues,
    )


# ---------------------------------------------------------------------------
# Python mirror of `RoofLean.AMDGPU.CfgScoreboard` Abstract Domain & Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PyAbsSlot:
    written: frozenset[int]
    writes_lds: bool
    writes_hbm: bool

    def to_lean(self) -> str:
        regs = "[" + ", ".join(str(x) for x in sorted(self.written)) + "]"
        wl = "true" if self.writes_lds else "false"
        wh = "true" if self.writes_hbm else "false"
        return f"⟨{regs}, {wl}, {wh}⟩"


EMPTY_SLOT = PyAbsSlot(frozenset(), False, False)


def _slot_join(a: PyAbsSlot, b: PyAbsSlot) -> PyAbsSlot:
    if a == EMPTY_SLOT:
        return b
    if b == EMPTY_SLOT:
        return a
    return PyAbsSlot(a.written | b.written, a.writes_lds or b.writes_lds, a.writes_hbm or b.writes_hbm)


def _slot_le(a: PyAbsSlot, b: PyAbsSlot) -> bool:
    return (
        a.written <= b.written
        and (not a.writes_lds or b.writes_lds)
        and (not a.writes_hbm or b.writes_hbm)
    )


@dataclass(frozen=True)
class PyAbsQueue:
    front: tuple[PyAbsSlot, ...]
    overflow: PyAbsSlot
    max_depth: int

    def pending_regs(self) -> frozenset[int]:
        out = set(self.overflow.written)
        for s in self.front:
            out.update(s.written)
        return frozenset(out)

    def lds_pending(self) -> bool:
        return self.overflow.writes_lds or any(s.writes_lds for s in self.front)

    def push(self, slot: PyAbsSlot) -> "PyAbsQueue":
        new_front = (slot,) + self.front
        if len(new_front) <= self.max_depth:
            return PyAbsQueue(new_front, self.overflow, self.max_depth)
        kept = new_front[: self.max_depth]
        ov = self.overflow
        for extra in new_front[self.max_depth :]:
            ov = _slot_join(ov, extra)
        return PyAbsQueue(kept, ov, self.max_depth)

    def wait(self, k: int) -> "PyAbsQueue":
        if k <= len(self.front):
            return PyAbsQueue(self.front[:k], EMPTY_SLOT, self.max_depth)
        return self

    def le(self, other: "PyAbsQueue") -> bool:
        if not _slot_le(self.overflow, other.overflow):
            return False
        n = max(len(self.front), len(other.front))
        for i in range(n):
            sa = self.front[i] if i < len(self.front) else self.overflow
            sb = other.front[i] if i < len(other.front) else other.overflow
            if not _slot_le(sa, sb):
                return False
        return True

    def join(self, other: "PyAbsQueue") -> "PyAbsQueue":
        ov = _slot_join(self.overflow, other.overflow)
        n = max(len(self.front), len(other.front))
        front_list: list[PyAbsSlot] = []
        for i in range(n):
            sa = self.front[i] if i < len(self.front) else self.overflow
            sb = other.front[i] if i < len(other.front) else other.overflow
            joined = _slot_join(sa, sb)
            if i < self.max_depth:
                front_list.append(joined)
            else:
                ov = _slot_join(ov, joined)
        # Note: trim redundant trailing overflow-equal slots ONLY when overflow is empty and trailing slots empty?
        # Keep exact up to max_depth.
        return PyAbsQueue(tuple(front_list), ov, self.max_depth)

    def to_lean(self) -> str:
        if not self.front and self.overflow == EMPTY_SLOT:
            return "emptyAbsQueue"
        fr = "[" + ", ".join(s.to_lean() for s in self.front) + "]"
        ov = "emptyAbsSlot" if self.overflow == EMPTY_SLOT else self.overflow.to_lean()
        return f"⟨{fr}, {ov}⟩"


@dataclass(frozen=True)
class PyAbsState:
    vm: PyAbsQueue
    lgkm: PyAbsQueue

    @classmethod
    def empty(cls) -> "PyAbsState":
        return cls(
            PyAbsQueue((), EMPTY_SLOT, MAX_VM_DEPTH),
            PyAbsQueue((), EMPTY_SLOT, MAX_LGKM_DEPTH),
        )

    def pending_regs(self) -> frozenset[int]:
        return self.vm.pending_regs() | self.lgkm.pending_regs()

    def lds_write_pending(self) -> bool:
        return self.vm.lds_pending() or self.lgkm.lds_pending()

    def step_next(self, ins: CfgInstr) -> "PyAbsState":
        if ins.sb_op == "issueVm":
            (w_hbm,) = ins.sb_args
            return PyAbsState(
                self.vm.push(PyAbsSlot(frozenset(ins.write_sb), False, bool(w_hbm))),
                self.lgkm,
            )
        if ins.sb_op == "issueVmLds":
            return PyAbsState(self.vm.push(PyAbsSlot(frozenset(), True, False)), self.lgkm)
        if ins.sb_op == "issueLgkm":
            _, w_lds = ins.sb_args
            return PyAbsState(
                self.vm,
                self.lgkm.push(PyAbsSlot(frozenset(ins.write_sb), bool(w_lds), False)),
            )
        if ins.sb_op == "waitcnt":
            vm_k, lg_k = ins.sb_args
            return PyAbsState(self.vm.wait(vm_k), self.lgkm.wait(lg_k))
        return self

    def step_reg_safe(self, ins: CfgInstr) -> tuple[bool, list[int], list[int]]:
        if ins.sb_op in ("waitcnt", "sBarrier"):
            return True, [], []
        pend = self.pending_regs()
        bad_r = [r for r in ins.read_sb if r in pend]
        bad_w = [w for w in ins.write_sb if w in pend] if ins.sb_op != "issueVmLds" else []
        return (not bad_r and not bad_w), bad_r, bad_w

    def step_lds_safe(self, ins: CfgInstr) -> bool:
        if ins.sb_op == "issueLgkm":
            r_lds, _ = ins.sb_args
            return not (bool(r_lds) and self.lds_write_pending())
        if ins.sb_op == "sBarrier":
            return not self.lds_write_pending()
        return True

    def le(self, other: "PyAbsState") -> bool:
        return self.vm.le(other.vm) and self.lgkm.le(other.lgkm)

    def join(self, other: "PyAbsState") -> "PyAbsState":
        return PyAbsState(self.vm.join(other.vm), self.lgkm.join(other.lgkm))

    def to_lean(self) -> str:
        empty = PyAbsState.empty()
        if self == empty:
            return "emptyAbs"
        return f"{{ vm := {self.vm.to_lean()}, lgkm := {self.lgkm.to_lean()} }}"


def _shortest_path_to(blocks: list[AmdgpuCfgBlock], target_idx: int) -> list[int]:
    if target_idx == 0:
        return [0]
    parent: dict[int, int] = {0: -1}
    q = deque([0])
    while q:
        u = q.popleft()
        for v in blocks[u].succs:
            if v not in parent:
                parent[v] = u
                if v == target_idx:
                    path = [v]
                    cur = u
                    while cur != -1:
                        path.append(cur)
                        cur = parent[cur]
                    return list(reversed(path))
                q.append(v)
    return [target_idx]


@dataclass
class CfgSolveResult:
    inv: list[PyAbsState]
    reachable: list[bool]
    cfg_safe: bool
    cfg_reg_safe: bool
    reg_hazards: list[dict[str, Any]]
    lds_hazards: list[dict[str, Any]]


def solve_cfg_scoreboard(ir: AmdgpuCfgIR) -> CfgSolveResult:
    """Compute bounded newest-first loop invariants for `ir.blocks` via worklist fixpoint."""
    n = len(ir.blocks)
    if n == 0:
        return CfgSolveResult([], [], True, True, [], [])

    inv: list[PyAbsState] = [PyAbsState.empty() for _ in range(n)]
    reachable: list[bool] = [False for _ in range(n)]
    reachable[0] = True
    work = deque([0])
    in_q = {0}

    while work:
        b_idx = work.popleft()
        in_q.discard(b_idx)
        cur = inv[b_idx]
        for ins in ir.blocks[b_idx].instrs:
            cur = cur.step_next(ins)
        for s_idx in ir.blocks[b_idx].succs:
            if not reachable[s_idx]:
                reachable[s_idx] = True
                inv[s_idx] = cur
                work.append(s_idx)
                in_q.add(s_idx)
            elif not cur.le(inv[s_idx]):
                inv[s_idx] = inv[s_idx].join(cur)
                if s_idx not in in_q:
                    work.append(s_idx)
                    in_q.add(s_idx)

    # Second pass: verify step safety over converged invariants
    reg_hazards: list[dict[str, Any]] = []
    lds_hazards: list[dict[str, Any]] = []

    for b in ir.blocks:
        if not reachable[b.idx]:
            continue
        cur = inv[b.idx]
        for ins in b.instrs:
            reg_ok, bad_r, bad_w = cur.step_reg_safe(ins)
            if not reg_ok:
                path = _shortest_path_to(ir.blocks, b.idx)
                reg_hazards.append(
                    {
                        "block": b.idx,
                        "label": b.label,
                        "loc": ins.loc_label,
                        "mnemonic": ins.mnemonic,
                        "asm": ins.asm_text,
                        "read_hazards": [_reg_label(r) for r in bad_r],
                        "write_hazards": [_reg_label(w) for w in bad_w],
                        "path_blocks": path,
                        "code": "AMDGPU_WAITCNT_HAZARD",
                        "message": (
                            f"Hazard at block {b.idx} ({b.label}) {ins.loc_label} `{ins.asm_text}`: "
                            f"pending [{', '.join(_reg_label(x) for x in bad_r + bad_w)}] via path {path}."
                        ),
                    }
                )
            if not cur.step_lds_safe(ins):
                lds_hazards.append(
                    {
                        "block": b.idx,
                        "label": b.label,
                        "loc": ins.loc_label,
                        "mnemonic": ins.mnemonic,
                        "asm": ins.asm_text,
                        "code": "AMDGPU_BARRIER_LDS_HAZARD" if ins.is_barrier else "AMDGPU_LDS_ORDER_HAZARD",
                        "message": (
                            f"Pending LDS write (vm_lds={cur.vm.lds_pending()}, lgkm_lds={cur.lgkm.lds_pending()}) "
                            f"at block {b.idx} {ins.loc_label} `{ins.asm_text}`."
                        ),
                    }
                )
            cur = cur.step_next(ins)

    return CfgSolveResult(
        inv=inv,
        reachable=reachable,
        cfg_reg_safe=len(reg_hazards) == 0,
        cfg_safe=(len(reg_hazards) == 0 and len(lds_hazards) == 0),
        reg_hazards=reg_hazards,
        lds_hazards=lds_hazards,
    )


def _hbm_write_pending_count(q: PyAbsQueue) -> int:
    ov = 1000 if q.overflow.writes_hbm else 0
    return ov + sum(1 for s in q.front if s.writes_hbm)


def _lds_write_pending_count(st: PyAbsState) -> int:
    ov = 1000 if (st.vm.overflow.writes_lds or st.lgkm.overflow.writes_lds) else 0
    return ov + sum(1 for s in st.vm.front if s.writes_lds) + sum(1 for s in st.lgkm.front if s.writes_lds)


def _total_pending_count(q: PyAbsQueue) -> int:
    ov = 1000 if (q.overflow != EMPTY_SLOT) else 0
    return ov + len(q.front)


def _has_fence_store_drain_regression(
    orig_ir: AmdgpuCfgIR, orig_sol: CfgSolveResult, new_ir: AmdgpuCfgIR, new_sol: CfgSolveResult
) -> bool:
    """Prevent dropping a wait that drains HBM/LDS ops or reduces queue depth prior to a barrier/exit."""
    for b_orig, b_new in zip(orig_ir.blocks, new_ir.blocks):
        if not orig_sol.reachable[b_orig.idx]:
            continue
        cur_o = orig_sol.inv[b_orig.idx]
        cur_n = new_sol.inv[b_new.idx]
        for ins_o, ins_n in zip(b_orig.instrs, b_new.instrs):
            if ins_o.is_barrier or ins_o.is_terminator:
                if _hbm_write_pending_count(cur_n.vm) > _hbm_write_pending_count(cur_o.vm):
                    return True
                if _lds_write_pending_count(cur_n) > _lds_write_pending_count(cur_o):
                    return True
                if _total_pending_count(cur_n.vm) > _total_pending_count(cur_o.vm):
                    return True
                if _total_pending_count(cur_n.lgkm) > _total_pending_count(cur_o.lgkm):
                    return True
            if ins_o.reads_lds:
                if _lds_write_pending_count(cur_n) > _lds_write_pending_count(cur_o):
                    return True
            cur_o = cur_o.step_next(ins_o)
            cur_n = cur_n.step_next(ins_n)
    return False


def _replace_waitcnt_in_ir(ir: AmdgpuCfgIR, blk_idx: int, ins_idx: int, new_vm: int, new_lgkm: int) -> AmdgpuCfgIR:
    new_blocks: list[AmdgpuCfgBlock] = []
    for b in ir.blocks:
        if b.idx != blk_idx:
            new_blocks.append(b)
            continue
        new_ins_list: list[CfgInstr] = []
        for idx, ins in enumerate(b.instrs):
            if idx == ins_idx:
                parts = []
                if new_vm < 65535:
                    parts.append(f"vmcnt({new_vm})")
                if new_lgkm < 65535:
                    parts.append(f"lgkmcnt({new_lgkm})")
                txt = "s_waitcnt " + (" ".join(parts) if parts else "nop(65535)")
                new_ins_list.append(
                    CfgInstr(
                        loc=ins.loc,
                        loc_label=ins.loc_label,
                        mnemonic=ins.mnemonic,
                        asm_text=txt,
                        sb_op="waitcnt",
                        sb_args=(new_vm, new_lgkm),
                        read_sb=ins.read_sb,
                        write_sb=ins.write_sb,
                        is_waitcnt=True,
                        wait_vmcnt=new_vm,
                        wait_lgkmcnt=new_lgkm,
                        wait_expcnt=ins.wait_expcnt,
                    )
                )
            else:
                new_ins_list.append(ins)
        new_blocks.append(AmdgpuCfgBlock(b.idx, b.label, b.start_loc, new_ins_list, list(b.succs)))

    return AmdgpuCfgIR(
        source_path=ir.source_path,
        source_kind=ir.source_kind,
        kernel_name=ir.kernel_name,
        target_arch=ir.target_arch,
        num_vgpr=ir.num_vgpr,
        num_agpr=ir.num_agpr,
        num_sgpr=ir.num_sgpr,
        elf_vgpr=ir.elf_vgpr,
        elf_agpr=ir.elf_agpr,
        elf_sgpr=ir.elf_sgpr,
        used_vgprs=ir.used_vgprs,
        used_agprs=ir.used_agprs,
        used_sgprs=ir.used_sgprs,
        accum_offset=ir.accum_offset,
        lds_bytes=ir.lds_bytes,
        scratch_bytes=ir.scratch_bytes,
        waves_per_simd=ir.waves_per_simd,
        waves_per_simd_used=ir.waves_per_simd_used,
        blocks=new_blocks,
        back_edges=ir.back_edges,
        loop_headers=ir.loop_headers,
        decode_rate=ir.decode_rate,
        undecoded_count=ir.undecoded_count,
        static_issues=ir.static_issues,
    )


def scan_waitcnt_redundancies(
    ir: AmdgpuCfgIR,
    sol: CfgSolveResult,
    check_relax: bool = True,
) -> tuple[list[dict[str, Any]], AmdgpuCfgIR | None]:
    """Identify provably dead and conservatively relaxable `s_waitcnt` instructions across the CFG."""
    findings: list[dict[str, Any]] = []
    relaxed_ir: AmdgpuCfgIR | None = None
    require_full_safe = sol.cfg_safe

    for b in ir.blocks:
        if not sol.reachable[b.idx]:
            continue
        cur = sol.inv[b.idx]
        for ins_idx, ins in enumerate(b.instrs):
            if ins.is_waitcnt:
                vm_t, lg_t = ins.wait_vmcnt, ins.wait_lgkmcnt
                vm_ov = cur.vm.overflow != EMPTY_SLOT
                lg_ov = cur.lgkm.overflow != EMPTY_SLOT
                vm_depth = len(cur.vm.front)
                lg_depth = len(cur.lgkm.front)

                vm_noop = (not vm_ov) and (vm_depth <= vm_t)
                lg_noop = (not lg_ov) and (lg_depth <= lg_t)
                if (vm_t < 65535 or lg_t < 65535) and vm_noop and lg_noop and ins.wait_expcnt == 7:
                    findings.append(
                        {
                            "kind": "DEAD_WAITCNT",
                            "block": b.idx,
                            "loc": ins.loc_label,
                            "original": ins.asm_text,
                            "suggested": "remove (no-op: queues already drained below target)",
                            "vm_depth": vm_depth,
                            "lgkm_depth": lg_depth,
                        }
                    )
                elif check_relax and ((vm_t < 65535) or (lg_t < 65535)) and (sol.cfg_reg_safe or sol.cfg_safe):
                    best_vm = vm_t
                    best_lg = lg_t

                    # Probe relaxing vmcnt while keeping lgkmcnt fixed (order tight -> loose: vm_t+1 .. max, then 65535)
                    if vm_t < 65535 and not vm_noop:
                        cands_vm = list(range(vm_t + 1, min(vm_depth + 1, vm_t + 5))) + [65535]
                        for cand_vm in reversed(cands_vm):
                            cand_ir = _replace_waitcnt_in_ir(ir, b.idx, ins_idx, cand_vm, lg_t)
                            cand_sol = solve_cfg_scoreboard(cand_ir)
                            ok_level = cand_sol.cfg_safe if require_full_safe else cand_sol.cfg_reg_safe
                            if ok_level and not _has_fence_store_drain_regression(ir, sol, cand_ir, cand_sol):
                                best_vm = cand_vm
                                break

                    # Probe relaxing lgkmcnt while holding best_vm
                    if lg_t < 65535 and not lg_noop:
                        cands_lg = list(range(lg_t + 1, min(lg_depth + 1, lg_t + 5))) + [65535]
                        for cand_lg in reversed(cands_lg):
                            cand_ir = _replace_waitcnt_in_ir(ir, b.idx, ins_idx, best_vm, cand_lg)
                            cand_sol = solve_cfg_scoreboard(cand_ir)
                            ok_level = cand_sol.cfg_safe if require_full_safe else cand_sol.cfg_reg_safe
                            if ok_level and not _has_fence_store_drain_regression(ir, sol, cand_ir, cand_sol):
                                best_lg = cand_lg
                                break

                    if (best_vm, best_lg) != (vm_t, lg_t):
                        parts = []
                        if best_vm < 65535:
                            parts.append(f"vmcnt({best_vm})")
                        if ins.wait_expcnt < 7:
                            parts.append(f"expcnt({ins.wait_expcnt})")
                        if best_lg < 65535:
                            parts.append(f"lgkmcnt({best_lg})")
                        sug = "s_waitcnt " + (" ".join(parts) if parts else "nop")
                        findings.append(
                            {
                                "kind": "RELAXABLE_WAITCNT",
                                "block": b.idx,
                                "loc": ins.loc_label,
                                "original": ins.asm_text,
                                "suggested": sug,
                                "orig_vm": vm_t,
                                "orig_lgkm": lg_t,
                                "relaxed_vm": best_vm,
                                "relaxed_lgkm": best_lg,
                                "vm_depth": vm_depth,
                                "lgkm_depth": lg_depth,
                            }
                        )
                        if relaxed_ir is None:
                            relaxed_ir = _replace_waitcnt_in_ir(ir, b.idx, ins_idx, best_vm, best_lg)
            cur = cur.step_next(ins)

    return findings, relaxed_ir


# ---------------------------------------------------------------------------
# Multi-Width LDS Alignment & Bank-Conflict / Swizzle Audit
# ---------------------------------------------------------------------------


def audit_lds_patterns(ir: AmdgpuCfgIR) -> dict[str, Any]:
    """Audit LDS instructions across widths (b32/b64/b128) for alignment, swizzle, and conflicts."""
    width_counts: dict[str, int] = {"b32": 0, "b64": 0, "b128": 0, "other": 0}
    dma_lds_count = 0
    xor_swizzle_count = 0
    misaligned: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    for b in ir.blocks:
        # Intrablock symbolic tracker on VGPRs for textual .s (and partial register flow)
        # state[v_idx] = (has_lane_factor: bool, byte_stride: int, has_xor_swizzle: bool)
        sym: dict[int, tuple[bool, int, bool]] = {0: (True, 1, False)}
        for ins in b.instrs:
            if ins.is_lds_dma:
                dma_lds_count += 1
            if "xor" in ins.mnemonic:
                xor_swizzle_count += 1

            # Update symbolic VGPR lane-stride flow on textual ops
            if ins.raw_ops:
                ops = ins.raw_ops
                m = ins.mnemonic
                if m in ("v_and_b32",) and len(ops) >= 3:
                    _, d = _extract_asm_regs(ops[0])
                    if d:
                        s_info = None
                        for tok in ops[1:]:
                            k, rs = _extract_asm_regs(tok)
                            if k == "v" and rs and rs[0] in sym:
                                s_info = sym[rs[0]]
                        if s_info:
                            sym[d[0]] = s_info
                elif m == "v_lshlrev_b32" and len(ops) >= 3:
                    _, d = _extract_asm_regs(ops[0])
                    _, rs = _extract_asm_regs(ops[2])
                    if d and rs and rs[0] in sym and re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", ops[1]):
                        sh = int(ops[1], 0)
                        has_l, st, xsw = sym[rs[0]]
                        sym[d[0]] = (has_l, st * (1 << sh), xsw)
                elif m == "v_mul_lo_u32" and len(ops) >= 3:
                    _, d = _extract_asm_regs(ops[0])
                    k1, r1 = _extract_asm_regs(ops[1])
                    k2, r2 = _extract_asm_regs(ops[2])
                    if d and k1 == "v" and r1 and r1[0] in sym and re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", ops[2]):
                        c = abs(int(ops[2], 0))
                        has_l, st, xsw = sym[r1[0]]
                        sym[d[0]] = (has_l, st * c, xsw)
                    elif d and k2 == "v" and r2 and r2[0] in sym and re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", ops[1]):
                        c = abs(int(ops[1], 0))
                        has_l, st, xsw = sym[r2[0]]
                        sym[d[0]] = (has_l, st * c, xsw)
                    elif d:
                        sym.pop(d[0], None)
                elif m in ("v_add_u32", "v_add_nc_u32") and len(ops) >= 3:
                    _, d = _extract_asm_regs(ops[0])
                    _, r1 = _extract_asm_regs(ops[1])
                    _, r2 = _extract_asm_regs(ops[2])
                    s1 = sym.get(r1[0]) if r1 else None
                    s2 = sym.get(r2[0]) if r2 else None
                    if d and s1 and not s2:
                        sym[d[0]] = s1
                    elif d and s2 and not s1:
                        sym[d[0]] = s2
                    elif d and s1 and s2:
                        sym[d[0]] = (s1[0] or s2[0], max(s1[1], s2[1]), s1[2] or s2[2])
                elif m == "v_xor_b32" and len(ops) >= 3:
                    _, d = _extract_asm_regs(ops[0])
                    _, r1 = _extract_asm_regs(ops[1])
                    _, r2 = _extract_asm_regs(ops[2])
                    base = (r1 and sym.get(r1[0])) or (r2 and sym.get(r2[0]))
                    if d and base:
                        sym[d[0]] = (base[0], base[1], True)
                elif ins.write_sb:
                    for w in ins.write_sb:
                        if w < SB_AGPR_OFFSET:
                            sym.pop(w, None)

            if (ins.reads_lds or ins.writes_lds) and ins.mnemonic.startswith("ds_"):
                wb = ins.ds_width_bytes
                if wb == 16:
                    width_counts["b128"] += 1
                elif wb == 8:
                    width_counts["b64"] += 1
                elif wb == 4:
                    width_counts["b32"] += 1
                else:
                    width_counts["other"] += 1

                if wb in (4, 8, 16) and (ins.ds_offset % wb != 0):
                    misaligned.append(
                        {
                            "loc": ins.loc_label,
                            "mnemonic": ins.mnemonic,
                            "offset": ins.ds_offset,
                            "width_bytes": wb,
                            "code": "AMDGPU_LDS_MISALIGNED",
                            "message": f"LDS offset {ins.ds_offset}B not {wb}B-aligned at {ins.loc_label} `{ins.asm_text}`.",
                        }
                    )

                if ins.ds_addr_vgpr is not None and ins.ds_addr_vgpr in sym:
                    has_l, byte_stride, xsw = sym[ins.ds_addr_vgpr]
                    if has_l and not xsw and byte_stride >= 128 and (byte_stride % 128 == 0):
                        phase_lanes = 32 // max(1, (wb // 4))
                        conflicts.append(
                            {
                                "loc": ins.loc_label,
                                "mnemonic": ins.mnemonic,
                                "width_bytes": wb,
                                "byte_stride": byte_stride,
                                "conflict_ways": phase_lanes,
                                "code": "AMDGPU_LDS_BANK_CONFLICT",
                                "message": (
                                    f"Unswizzled {byte_stride}B per-lane LDS stride on {ins.mnemonic} "
                                    f"at {ins.loc_label} triggers {phase_lanes}-way bank conflict per phase."
                                ),
                            }
                        )

    return {
        "width_counts": width_counts,
        "dma_lds_count": dma_lds_count,
        "xor_swizzle_ops": xor_swizzle_count,
        "misaligned": misaligned,
        "conflicts": conflicts,
        "issues": misaligned + conflicts,
        "has_failures": bool(misaligned or conflicts),
    }


def emit_amdgpu_cfg_cert_lean(ir: AmdgpuCfgIR, sol: CfgSolveResult, out_path: Path) -> Path:
    """Emit a modular Lean 4 CFG scoreboard + occupancy + spill certificate."""
    ident = _sanitize_ident(f"{ir.kernel_name}_{ir.source_path.stem}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_full_safe = sol.cfg_safe
    check_blk_fn = "checkBlockInvariant" if use_full_safe else "checkBlockRegInvariant"
    comb_thm = "checkCfgInvariant_of_blocks" if use_full_safe else "checkCfgRegInvariant_of_blocks"
    goal_pred = "CfgSafe" if use_full_safe else "CfgRegSafe"

    lines: list[str] = [
        f"/- Auto-generated by RoofLean frontend/amdgpu_cfg.py from {ir.source_path.name} -/",
        "module",
        "",
        "public import RoofLean.AMDGPU.CfgScoreboard",
        "public import RoofLean.AMDGPU.Cdna3",
        "public import RoofLean.AMDGPU.LdsAudit",
        "",
        "@[expose] public section",
        "",
        f"namespace RoofLean.Generated.AMDGPUCfg.{ident}",
        "",
        "open RoofLean.AMDGPU",
        "",
    ]

    for b in ir.blocks:
        if b.instrs:
            ops_str = ",\n    ".join(ins.to_lean_sbop() for ins in b.instrs)
            ops_lit = f"[\n    {ops_str}\n  ]"
        else:
            ops_lit = "[]"
        succ_lit = "[" + ", ".join(str(s) for s in b.succs) + "]"
        lines.append(f"def blk_{b.idx} : BasicBlock where")
        lines.append(f"  ops := {ops_lit}")
        lines.append(f"  succs := {succ_lit}")
        lines.append("")
        lines.append(f"def inv_{b.idx} : AbsScoreboard :=")
        lines.append(f"  {sol.inv[b.idx].to_lean()}")
        lines.append("")

    blk_names = ", ".join(f"blk_{b.idx}" for b in ir.blocks)
    inv_names = ", ".join(f"inv_{b.idx}" for b in ir.blocks)
    n_blocks = len(ir.blocks)

    lines.extend(
        [
            f"def kernelCfg : SbCfg := [{blk_names}]",
            "",
            f"def kernelInv : List AbsScoreboard := [{inv_names}]",
            "",
            "theorem entry_ok : checkEntryInvariant kernelCfg kernelInv = true := by decide",
            "",
        ]
    )

    for b in ir.blocks:
        lines.append(f"private lemma blk_{b.idx}_ok : {check_blk_fn} kernelCfg kernelInv {b.idx} = true := by decide")
    lines.append("")

    # Combine all per-block lemmas cleanly without List.range recursion limits
    lines.extend(
        [
            f"theorem all_blocks_ok : ∀ pc, pc < kernelCfg.length → {check_blk_fn} kernelCfg kernelInv pc = true := by",
            "  intro pc hlt",
            "  change pc < " + str(n_blocks) + " at hlt",
            "  match pc with",
        ]
    )
    for b in ir.blocks:
        lines.append(f"  | {b.idx} => exact blk_{b.idx}_ok")
    lines.extend(
        [
            f"  | _ + {n_blocks} => omega",
            "",
            f"theorem cfg_certified : {goal_pred} kernelCfg :=",
            f"  {comb_thm} kernelCfg kernelInv entry_ok all_blocks_ok",
            "",
            f"theorem occupancy_certified : cdna3WavesPerSimd {ir.num_vgpr} {ir.num_agpr} {ir.num_sgpr} = {ir.waves_per_simd} := by decide",
            "",
            f"def ldsBytes : Nat := {ir.lds_bytes}",
            "theorem lds_within_cdna3_limit : ldsBytes ≤ cdna3LdsBytesMax := by decide",
            "",
            f"end RoofLean.Generated.AMDGPUCfg.{ident}",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def audit_amdgpu_target(
    target_path: Path,
    out_dir: Path,
    isa_table: Path = DEFAULT_ISA_TABLE,
    check_relax: bool = False,
) -> dict[str, Any]:
    """Audit either a binary `.co` kernel or textual `.s` kernel through CFG + LDS + occupancy checks."""
    if target_path.suffix.lower() == ".co":
        kernels = decode_amdgpu_co(target_path, isa_table=isa_table)
        ir = cfg_from_decoded_kernel(kernels[0])
    else:
        ir = parse_amdgpu_cfg_asm(target_path, isa_table=isa_table)

    sol = solve_cfg_scoreboard(ir)
    lds_audit = audit_lds_patterns(ir)
    wait_findings, relaxed_ir = scan_waitcnt_redundancies(ir, sol, check_relax=check_relax)

    issues = list(ir.static_issues) + list(sol.reg_hazards) + list(lds_audit["issues"])
    if not sol.cfg_reg_safe:
        # Also include LDS ordering hazards if register hazards failed
        pass

    has_fail = bool(ir.static_issues or not sol.cfg_reg_safe or lds_audit["has_failures"])
    total_instrs = sum(len(b.instrs) for b in ir.blocks)

    cert_path: Path | None = None
    relaxed_cert_path: Path | None = None
    if not ir.static_issues and sol.cfg_reg_safe:
        safe_stem = re.sub(r"[^A-Za-z0-9_]", "_", target_path.stem)
        cert_path = emit_amdgpu_cfg_cert_lean(ir, sol, out_dir / f"{safe_stem}_cfg_cert.lean")
        if relaxed_ir is not None:
            r_sol = solve_cfg_scoreboard(relaxed_ir)
            if r_sol.cfg_reg_safe:
                relaxed_cert_path = emit_amdgpu_cfg_cert_lean(
                    relaxed_ir, r_sol, out_dir / f"{safe_stem}_relaxed_cfg_cert.lean"
                )

    return {
        "source_path": str(target_path),
        "source_kind": ir.source_kind,
        "kernel_name": ir.kernel_name,
        "target_arch": ir.target_arch,
        "decode_rate": round(ir.decode_rate, 6),
        "undecoded_count": ir.undecoded_count,
        "instr_count": total_instrs,
        "block_count": len(ir.blocks),
        "loop_headers": ir.loop_headers,
        "back_edges": ir.back_edges,
        "num_vgpr": ir.num_vgpr,
        "num_agpr": ir.num_agpr,
        "num_sgpr": ir.num_sgpr,
        "elf_sgpr": ir.elf_sgpr,
        "used_vgprs": ir.used_vgprs,
        "used_agprs": ir.used_agprs,
        "used_sgprs": ir.used_sgprs,
        "waves_per_simd": ir.waves_per_simd,
        "waves_per_simd_used": ir.waves_per_simd_used,
        "lds_bytes": ir.lds_bytes,
        "scratch_bytes": ir.scratch_bytes,
        "cfg_safe": sol.cfg_safe,
        "cfg_reg_safe": sol.cfg_reg_safe,
        "proof_target": "CfgSafe" if sol.cfg_safe else ("CfgRegSafe" if sol.cfg_reg_safe else None),
        "reg_hazard_count": len(sol.reg_hazards),
        "lds_order_hazard_count": len(sol.lds_hazards),
        "lds_order_hazards": sol.lds_hazards,
        "lds_audit": lds_audit,
        "waitcnt_findings": wait_findings,
        "issues": issues,
        "cert_path": str(cert_path) if cert_path else None,
        "relaxed_cert_path": str(relaxed_cert_path) if relaxed_cert_path else None,
        "verdict": "FAIL" if has_fail else "EMITTED",
    }
