"""NVIDIA Hopper (SM90) PTX static analyzer and KernelIR extractor for RoofLean."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any


@dataclass
class PtxOp:
    """Single parsed PTX instruction with source line and attributes."""

    line: int
    kind: str
    opcode: str
    raw: str
    operands: list[str] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectedIssue:
    """Static verification finding with exact PTX line mapping."""

    line: int
    severity: str  # "FAIL" | "WARN"
    code: str
    message: str


@dataclass
class KernelIR:
    """Structured kernel representation extracted from compiled PTX."""

    source_path: str
    kernel_name: str
    target_sm: str
    shared_bytes: int = 0
    tile_m: int = 32
    tile_n: int = 32
    tile_k: int = 32
    stages: int = 0
    expect_tx_bytes: int | None = None
    tma_bytes: int | None = None
    uses_xor_swizzle: bool = False
    has_padding_stride: bool = False
    mbarrier_ops: list[PtxOp] = field(default_factory=list)
    tma_ops: list[PtxOp] = field(default_factory=list)
    wgmma_ops: list[PtxOp] = field(default_factory=list)
    global_ops: list[PtxOp] = field(default_factory=list)
    shared_ops: list[PtxOp] = field(default_factory=list)
    sync_ops: list[PtxOp] = field(default_factory=list)
    loop_ranges: list[tuple[str, int, int]] = field(default_factory=list)
    detected_issues: list[DetectedIssue] = field(default_factory=list)

    def has_failures(self) -> bool:
        return any(issue.severity == "FAIL" for issue in self.detected_issues)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TARGET_RE = re.compile(r"^\.target\s+(sm_\w+)")
_ENTRY_RE = re.compile(r"(?:\.visible\s+)?\.entry\s+([A-Za-z_.$][\w.$]*)")
_SHARED_DECL_RE = re.compile(
    r"^\.shared(?:\s+\.align\s+\d+)?\s+\.(b8|u8|b16|u16|f16|bf16|b32|u32|s32|f32|b64|u64)\s+"
    r"([A-Za-z_.$][\w.$]*)\s*(?:\[(\d+)\])?"
)
_LABEL_RE = re.compile(r"^([A-Za-z_.$][\w.$]*):\s*$")
_BRA_RE = re.compile(r"^(?:@!?%?\w+\s+)?bra(?:\.uni)?\s+([A-Za-z_.$][\w.$]*)\s*;")
_TILE_HINT_RE = re.compile(r"@rooflean\s+tile=(\d+)x(\d+)x(\d+)(?:\s+stages=(\d+))?")
_TMA_BYTES_HINT_RE = re.compile(r"(?:tma_bytes|bytes)\s*=\s*(\d+)")

_TYPE_BYTES = {
    "b8": 1,
    "u8": 1,
    "b16": 2,
    "u16": 2,
    "f16": 2,
    "bf16": 2,
    "b32": 4,
    "u32": 4,
    "s32": 4,
    "f32": 4,
    "b64": 8,
    "u64": 8,
}


def _strip_comment(line: str) -> tuple[str, str]:
    idx = line.find("//")
    if idx == -1:
        return line.strip(), ""
    return line[:idx].strip(), line[idx + 2 :].strip()


def _split_operands(stmt: str) -> tuple[str, list[str]]:
    clean = stmt.rstrip(";").strip()
    if clean.startswith("@"):
        parts = clean.split(None, 1)
        clean = parts[1].strip() if len(parts) > 1 else ""
    parts = clean.split(None, 1)
    if not parts:
        return "", []
    opcode = parts[0]
    if len(parts) == 1:
        return opcode, []
    ops = [o.strip() for o in parts[1].split(",") if o.strip()]
    return opcode, ops


def _parse_int_literal(token: str) -> int | None:
    tok = token.strip()
    if re.fullmatch(r"0x[0-9a-fA-F]+", tok):
        return int(tok, 16)
    if re.fullmatch(r"\d+", tok):
        return int(tok, 10)
    return None


def parse_ptx_text(text: str, source_path: str = "<memory>") -> KernelIR:
    """Parse Hopper SM90 PTX assembly text into a structured KernelIR and detect bugs."""
    lines = text.splitlines()
    target_sm = "unknown"
    kernel_name = "unnamed_kernel"
    shared_bytes = 0
    tile_m, tile_n, tile_k = 32, 32, 32
    hinted_stages = 0

    label_lines: dict[str, int] = {}
    loop_ranges: list[tuple[str, int, int]] = []
    mbarrier_ops: list[PtxOp] = []
    tma_ops: list[PtxOp] = []
    wgmma_ops: list[PtxOp] = []
    global_ops: list[PtxOp] = []
    shared_ops: list[PtxOp] = []
    sync_ops: list[PtxOp] = []

    uses_xor_swizzle = False
    has_padding_stride = False
    has_parity_xor_toggle = False
    mbarrier_init_slots: set[str] = set()
    mbarrier_array_sizes: list[int] = []
    stride32_shared_lines: list[int] = []

    for idx, raw_line in enumerate(lines, start=1):
        code, comment = _strip_comment(raw_line)

        if comment:
            tm = _TILE_HINT_RE.search(comment)
            if tm:
                tile_m, tile_n, tile_k = int(tm.group(1)), int(tm.group(2)), int(tm.group(3))
                if tm.group(4):
                    hinted_stages = int(tm.group(4))

        if not code:
            continue

        if m := _TARGET_RE.match(code):
            target_sm = m.group(1)
            continue

        if m := _ENTRY_RE.search(code):
            kernel_name = m.group(1)
            continue

        if m := _SHARED_DECL_RE.match(code):
            elem_ty, sym_name, count_str = m.group(1), m.group(2), m.group(3)
            count = int(count_str) if count_str else 1
            elem_bytes = _TYPE_BYTES.get(elem_ty, 1)
            shared_bytes += count * elem_bytes
            if "bar" in sym_name.lower() or "mbar" in sym_name.lower():
                mbarrier_array_sizes.append(count)
            if count_str and count % 33 == 0 and count >= 33:
                has_padding_stride = True
            continue

        if m := _LABEL_RE.match(code):
            label_lines[m.group(1)] = idx
            continue

        if m := _BRA_RE.match(code):
            target_lbl = m.group(1)
            if target_lbl in label_lines and label_lines[target_lbl] < idx:
                loop_ranges.append((target_lbl, label_lines[target_lbl], idx))
            continue

        opcode, operands = _split_operands(code)
        if not opcode:
            continue

        if opcode.startswith("xor."):
            if len(operands) >= 3 and _parse_int_literal(operands[-1]) == 1:
                has_parity_xor_toggle = True
            if "swiz" in comment.lower() or len(operands) >= 3:
                uses_xor_swizzle = True

        if opcode.startswith("mul.") and len(operands) >= 3:
            imm = _parse_int_literal(operands[-1])
            if imm in (33, 132):
                has_padding_stride = True

        if opcode.startswith("mbarrier.init"):
            slot = operands[0] if operands else f"bar_{idx}"
            mbarrier_init_slots.add(slot)
            mbarrier_ops.append(PtxOp(idx, "mbarrier_init", opcode, raw_line.strip(), operands))
        elif opcode.startswith("mbarrier.arrive.expect_tx"):
            tx_val = _parse_int_literal(operands[-1]) if operands else None
            mbarrier_ops.append(
                PtxOp(
                    idx,
                    "mbarrier_expect_tx",
                    opcode,
                    raw_line.strip(),
                    operands,
                    {"expect_tx_bytes": tx_val},
                )
            )
        elif opcode.startswith("mbarrier.arrive"):
            mbarrier_ops.append(PtxOp(idx, "mbarrier_arrive", opcode, raw_line.strip(), operands))
        elif opcode.startswith("mbarrier.try_wait.parity") or opcode.startswith("mbarrier.test_wait.parity"):
            parity_op = operands[-1] if operands else ""
            parity_imm = _parse_int_literal(parity_op)
            mbarrier_ops.append(
                PtxOp(
                    idx,
                    "mbarrier_wait_parity",
                    opcode,
                    raw_line.strip(),
                    operands,
                    {"parity_operand": parity_op, "parity_imm": parity_imm},
                )
            )
        elif opcode.startswith("cp.async.bulk.tensor") or opcode.startswith("cp.async.bulk"):
            tma_bytes: int | None = None
            if operands:
                tma_bytes = _parse_int_literal(operands[-1])
            if tma_bytes is None and comment:
                if bm := _TMA_BYTES_HINT_RE.search(comment):
                    tma_bytes = int(bm.group(1))
            tma_ops.append(
                PtxOp(
                    idx,
                    "tma_copy",
                    opcode,
                    raw_line.strip(),
                    operands,
                    {"tma_bytes": tma_bytes},
                )
            )
        elif opcode.startswith("wgmma.mma_async") or opcode.startswith("wgmma."):
            wgmma_ops.append(PtxOp(idx, "wgmma", opcode, raw_line.strip(), operands))
        elif opcode.startswith("bar.sync") or opcode.startswith("bar.arrive"):
            sync_ops.append(PtxOp(idx, "barrier", opcode, raw_line.strip(), operands))
        elif opcode.startswith("ld.global") or opcode.startswith("st.global"):
            global_ops.append(PtxOp(idx, "global_mem", opcode, raw_line.strip(), operands))
        elif opcode.startswith("ld.shared") or opcode.startswith("st.shared"):
            if "stride32" in comment.lower() or "bank_conflict" in comment.lower():
                stride32_shared_lines.append(idx)
            shared_ops.append(PtxOp(idx, "shared_mem", opcode, raw_line.strip(), operands))

    # Determine pipeline stages for Hopper TMA/mbarrier kernels
    stages = hinted_stages
    if stages == 0 and mbarrier_array_sizes:
        # Often full_bar[S] and empty_bar[S] are declared as S-element arrays.
        stages = max(mbarrier_array_sizes)
    if stages == 0 and mbarrier_ops:
        init_count = sum(1 for op in mbarrier_ops if op.kind == "mbarrier_init")
        if init_count >= 2:
            stages = max(1, init_count // 2) if init_count % 2 == 0 else init_count

    expect_vals = [
        op.attrs["expect_tx_bytes"]
        for op in mbarrier_ops
        if op.kind == "mbarrier_expect_tx" and op.attrs.get("expect_tx_bytes") is not None
    ]
    tma_vals = [
        op.attrs["tma_bytes"]
        for op in tma_ops
        if op.attrs.get("tma_bytes") is not None
    ]
    expect_tx_bytes = expect_vals[0] if expect_vals else None
    tma_bytes = tma_vals[0] if tma_vals else None

    issues: list[DetectedIssue] = []

    # 1. Check expect_tx vs TMA bytes mismatch
    if expect_vals and tma_vals:
        for op in mbarrier_ops:
            if op.kind == "mbarrier_expect_tx":
                ev = op.attrs.get("expect_tx_bytes")
                if ev is not None and any(tv != ev for tv in tma_vals):
                    mismatch_tv = next(tv for tv in tma_vals if tv != ev)
                    issues.append(
                        DetectedIssue(
                            line=op.line,
                            severity="FAIL",
                            code="MBARRIER_EXPECT_TX_MISMATCH",
                            message=(
                                f"mbarrier.arrive.expect_tx expects {ev} bytes, "
                                f"but cp.async.bulk transfers {mismatch_tv} bytes (violates expect_tx_matches_tma)."
                            ),
                        )
                    )

    # 2. Check stale constant parity in loops on mbarrier.try_wait.parity
    def _in_loop(ln: int) -> bool:
        return any(start <= ln <= end for _, start, end in loop_ranges)

    for op in mbarrier_ops:
        if op.kind == "mbarrier_wait_parity":
            p_imm = op.attrs.get("parity_imm")
            if p_imm is not None and _in_loop(op.line):
                issues.append(
                    DetectedIssue(
                        line=op.line,
                        severity="FAIL",
                        code="MBARRIER_STALE_PARITY",
                        message=(
                            f"mbarrier.try_wait.parity uses constant parity {p_imm} inside loop; "
                            "violates parity_flips_on_stage_reuse and deadlocks on stage wrap-around."
                        ),
                    )
                )
            elif p_imm is None and _in_loop(op.line) and not has_parity_xor_toggle:
                issues.append(
                    DetectedIssue(
                        line=op.line,
                        severity="FAIL",
                        code="MBARRIER_MISSING_PARITY_FLIP",
                        message=(
                            "mbarrier.try_wait.parity uses register parity inside loop without "
                            "an alternating xor ..., 1 phase toggle."
                        ),
                    )
                )

    # 3. Check pipeline stage count >= 2 for overlapping TMA + WGMMA pipelines
    if tma_ops and wgmma_ops and stages < 2:
        line_num = tma_ops[0].line
        issues.append(
            DetectedIssue(
                line=line_num,
                severity="FAIL",
                code="PIPELINE_INSUFFICIENT_STAGES",
                message=f"Hopper TMA+WGMMA pipeline declares stages={stages} < 2; cannot overlap without WAR hazard.",
            )
        )

    # 4. Check unordered shared memory reuse (st.shared before ld.shared with no barrier/wait in between)
    st_lines = [op.line for op in shared_ops if op.opcode.startswith("st.shared")]
    ld_lines = [op.line for op in shared_ops if op.opcode.startswith("ld.shared")]
    sync_lines = sorted(
        [op.line for op in sync_ops]
        + [op.line for op in mbarrier_ops if op.kind == "mbarrier_wait_parity"]
    )
    if st_lines and ld_lines:
        first_st = min(st_lines)
        for ld_ln in ld_lines:
            if ld_ln > first_st and not any(first_st < s_ln < ld_ln for s_ln in sync_lines):
                issues.append(
                    DetectedIssue(
                        line=ld_ln,
                        severity="FAIL",
                        code="UNORDERED_SHARED_REUSE",
                        message=(
                            f"ld.shared at line {ld_ln} reads after st.shared at line {first_st} "
                            "without an intervening bar.sync or mbarrier.try_wait."
                        ),
                    )
                )
                break

    # 5. Check explicit stride-32 unswizzled SMEM bank conflicts
    if stride32_shared_lines and not uses_xor_swizzle and not has_padding_stride:
        issues.append(
            DetectedIssue(
                line=stride32_shared_lines[0],
                severity="FAIL",
                code="SMEM_STRIDE32_BANK_CONFLICT",
                message=(
                    "Stride-32 shared memory access without XOR swizzle or +1 padding "
                    "(triggers 32-way bank conflicts = 31 extra replays)."
                ),
            )
        )

    return KernelIR(
        source_path=source_path,
        kernel_name=kernel_name,
        target_sm=target_sm,
        shared_bytes=shared_bytes,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        stages=stages,
        expect_tx_bytes=expect_tx_bytes,
        tma_bytes=tma_bytes,
        uses_xor_swizzle=uses_xor_swizzle,
        has_padding_stride=has_padding_stride,
        mbarrier_ops=mbarrier_ops,
        tma_ops=tma_ops,
        wgmma_ops=wgmma_ops,
        global_ops=global_ops,
        shared_ops=shared_ops,
        sync_ops=sync_ops,
        loop_ranges=loop_ranges,
        detected_issues=issues,
    )


def parse_ptx_file(path: str | Path) -> KernelIR:
    """Parse a `.ptx` file on disk into a `KernelIR`."""
    p = Path(path)
    return parse_ptx_text(p.read_text(encoding="utf-8"), source_path=str(p))
