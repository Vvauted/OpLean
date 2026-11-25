"""Open-source AMD CDNA3 (gfx942 / Instinct MI300X) LLVM .s assembly parser & Lean 4 certifier."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from .ptx_to_simt import _check_granlund_montgomery


SB_AGPR_OFFSET = 1000
SB_SGPR_OFFSET = 2000


@dataclass(frozen=True)
class AmdgpuIssue:
    """Single static or scoreboard hazard violation detected in AMDGPU assembly."""

    line: int
    severity: str
    code: str
    message: str


@dataclass(frozen=True)
class Cdna3InstrIR:
    """Single parsed `gfx942` instruction paired with its hardware `SbOp` event."""

    op: str
    args: tuple[Any, ...]
    sb_op: str
    sb_args: tuple[Any, ...]
    read_sb: tuple[int, ...]
    write_sb: tuple[int, ...]
    line_no: int
    raw_line: str

    def to_lean_instr(self) -> str:
        if self.op == "s_barrier":
            return ".s_barrier"
        if self.op == "s_waitcnt":
            vm, lgkm = self.args
            return f".s_waitcnt {vm} {lgkm}"
        if self.op in ("s_mov_b32", "v_mov_b32", "v_mul_hi_u32_imm", "v_lshrrev_b32_imm", "v_lshlrev_b32_imm", "v_xor_b32_imm"):
            if self.op in ("s_mov_b32", "v_mov_b32"):
                dst, imm = self.args
                return f".{self.op} ⟨{dst}, by decide⟩ {imm}"
            dst, src, val = self.args
            return f".{self.op} ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {val}"
        if self.op in ("v_add_u32", "v_sub_u32", "v_mul_lo_u32", "v_xor_b32"):
            dst, s1, s2 = self.args
            return f".{self.op} ⟨{dst}, by decide⟩ ⟨{s1}, by decide⟩ ⟨{s2}, by decide⟩"
        if self.op == "global_load_dword":
            dst, alo, ahi = self.args
            return f".global_load_dword ⟨{dst}, by decide⟩ ⟨{alo}, by decide⟩ ⟨{ahi}, by decide⟩"
        if self.op == "global_load_dwordx4":
            d0, d1, d2, d3, alo, ahi = self.args
            return (
                f".global_load_dwordx4 ⟨{d0}, by decide⟩ ⟨{d1}, by decide⟩ "
                f"⟨{d2}, by decide⟩ ⟨{d3}, by decide⟩ ⟨{alo}, by decide⟩ ⟨{ahi}, by decide⟩"
            )
        if self.op == "global_store_dword":
            alo, ahi, src = self.args
            return f".global_store_dword ⟨{alo}, by decide⟩ ⟨{ahi}, by decide⟩ ⟨{src}, by decide⟩"
        if self.op == "global_store_dwordx4":
            alo, ahi, s0, s1, s2, s3 = self.args
            return (
                f".global_store_dwordx4 ⟨{alo}, by decide⟩ ⟨{ahi}, by decide⟩ "
                f"⟨{s0}, by decide⟩ ⟨{s1}, by decide⟩ ⟨{s2}, by decide⟩ ⟨{s3}, by decide⟩"
            )
        if self.op in ("ds_read_b32", "ds_write_b32", "scratch_load_dword", "scratch_store_dword"):
            a, b = self.args
            return f".{self.op} ⟨{a}, by decide⟩ ⟨{b}, by decide⟩"
        if self.op == "ds_read_b128":
            d0, d1, d2, d3, addr = self.args
            return (
                f".ds_read_b128 ⟨{d0}, by decide⟩ ⟨{d1}, by decide⟩ "
                f"⟨{d2}, by decide⟩ ⟨{d3}, by decide⟩ ⟨{addr}, by decide⟩"
            )
        if self.op == "ds_write_b128":
            addr, s0, s1, s2, s3 = self.args
            return (
                f".ds_write_b128 ⟨{addr}, by decide⟩ ⟨{s0}, by decide⟩ "
                f"⟨{s1}, by decide⟩ ⟨{s2}, by decide⟩ ⟨{s3}, by decide⟩"
            )
        if self.op == "v_mfma_f32_16x16x16_bf16":
            da, sa, sb, sacc = self.args
            return (
                f".v_mfma_f32_16x16x16_bf16 ⟨{da}, by decide⟩ ⟨{sa}, by decide⟩ "
                f"⟨{sb}, by decide⟩ ⟨{sacc}, by decide⟩"
            )
        raise ValueError(f"Unsupported Cdna3InstrIR op: {self.op}")

    def to_lean_sbop(self) -> str:
        r_lit = "[" + ", ".join(str(x) for x in self.read_sb) + "]"
        w_lit = "[" + ", ".join(str(x) for x in self.write_sb) + "]"
        if self.sb_op == "issueVm":
            (w_hbm,) = self.sb_args
            return f".issueVm {r_lit} {w_lit} {'true' if w_hbm else 'false'}"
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
class AmdgpuKernelIR:
    """Structured IR + metadata + hardware checks extracted from an AMDGPU .s file."""

    source_path: Path
    kernel_name: str
    target_arch: str = "gfx942"
    num_vgpr: int = 0
    num_agpr: int = 0
    num_sgpr: int = 0
    accum_offset: int | None = None
    next_free_vgpr: int | None = None
    next_free_sgpr: int | None = None
    lds_bytes: int = 0
    scratch_bytes: int = 0
    waves_per_simd: int = 8
    n_s: int = 4
    n_v: int = 8
    n_a: int = 4
    instrs: list[Cdna3InstrIR] = field(default_factory=list)
    issues: list[AmdgpuIssue] = field(default_factory=list)

    def has_failures(self) -> bool:
        return any(iss.severity == "FAIL" for iss in self.issues)


def cdna3_waves_per_simd(num_vgpr: int, num_agpr: int, num_sgpr: int) -> int:
    tot = ((num_vgpr + num_agpr + 7) // 8) * 8
    if tot == 0:
        return 8
    if tot > 512 or num_sgpr > 102:
        return 0
    return min(8, 512 // tot)


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"k_{cleaned}"
    return cleaned


def _parse_int(tok: str) -> int:
    return int(tok.strip(), 0)


def _is_imm(tok: str) -> bool:
    return bool(re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", tok.strip()))


def _parse_reg_range(tok: str) -> tuple[str, list[int]]:
    """Parse `v0` / `v[0:3]` / `a[0:3]` / `s[0:1]` into `(kind, [indices])`."""
    s = tok.strip()
    m_range = re.fullmatch(r"([vasVAS])\[(\d+):(\d+)\]", s)
    if m_range:
        kind = m_range.group(1).lower()
        lo, hi = int(m_range.group(2)), int(m_range.group(3))
        if hi < lo:
            raise ValueError(f"Descending register range {tok}")
        return kind, list(range(lo, hi + 1))
    m_single = re.fullmatch(r"([vasVAS])(\d+)", s)
    if m_single:
        return m_single.group(1).lower(), [int(m_single.group(2))]
    raise ValueError(f"Unrecognized AMDGPU register operand: {tok}")


def _to_sb_ids(kind: str, idxs: list[int]) -> list[int]:
    if kind == "v":
        return list(idxs)
    if kind == "a":
        return [SB_AGPR_OFFSET + i for i in idxs]
    return [SB_SGPR_OFFSET + i for i in idxs]


def _reg_label(sb_id: int) -> str:
    if sb_id >= SB_SGPR_OFFSET:
        return f"s{sb_id - SB_SGPR_OFFSET}"
    if sb_id >= SB_AGPR_OFFSET:
        return f"a{sb_id - SB_AGPR_OFFSET}"
    return f"v{sb_id}"


def _simulate_scoreboard(ir: AmdgpuKernelIR) -> None:
    vm_q: list[tuple[list[int], bool, bool]] = []
    lgkm_q: list[tuple[list[int], bool, bool]] = []

    def pending_regs() -> set[int]:
        out: set[int] = set()
        for w, _, _ in vm_q:
            out.update(w)
        for w, _, _ in lgkm_q:
            out.update(w)
        return out

    def lds_write_pending() -> bool:
        return any(wl for _, wl, _ in lgkm_q)

    for ins in ir.instrs:
        pend = pending_regs()
        if ins.sb_op in ("issueVm", "valuOrMfma"):
            bad_r = [r for r in ins.read_sb if r in pend]
            bad_w = [w for w in ins.write_sb if w in pend]
            if bad_r:
                regs_str = ", ".join(_reg_label(r) for r in bad_r)
                ir.issues.append(
                    AmdgpuIssue(
                        line=ins.line_no,
                        severity="FAIL",
                        code="AMDGPU_WAITCNT_HAZARD",
                        message=f"RAW hazard on in-flight register(s) [{regs_str}] before {ins.op} ({ins.raw_line}).",
                    )
                )
            if bad_w:
                regs_str = ", ".join(_reg_label(w) for w in bad_w)
                ir.issues.append(
                    AmdgpuIssue(
                        line=ins.line_no,
                        severity="FAIL",
                        code="AMDGPU_WAITCNT_HAZARD",
                        message=f"WAW hazard on in-flight register(s) [{regs_str}] at {ins.op}.",
                    )
                )
            if ins.sb_op == "issueVm":
                (w_hbm,) = ins.sb_args
                vm_q.append((list(ins.write_sb), False, bool(w_hbm)))
        elif ins.sb_op == "issueLgkm":
            r_lds, w_lds = ins.sb_args
            bad_r = [r for r in ins.read_sb if r in pend]
            bad_w = [w for w in ins.write_sb if w in pend]
            if bad_r or bad_w or (r_lds and lds_write_pending()):
                ir.issues.append(
                    AmdgpuIssue(
                        line=ins.line_no,
                        severity="FAIL",
                        code="AMDGPU_WAITCNT_HAZARD",
                        message=f"LDS/lgkm hazard at {ins.op} ({ins.raw_line}).",
                    )
                )
            lgkm_q.append((list(ins.write_sb), bool(w_lds), False))
        elif ins.sb_op == "waitcnt":
            vm_keep, lgkm_keep = ins.sb_args
            drop_vm = max(0, len(vm_q) - vm_keep)
            drop_lg = max(0, len(lgkm_q) - lgkm_keep)
            vm_q = vm_q[drop_vm:]
            lgkm_q = lgkm_q[drop_lg:]
        elif ins.sb_op == "sBarrier":
            if lds_write_pending():
                ir.issues.append(
                    AmdgpuIssue(
                        line=ins.line_no,
                        severity="FAIL",
                        code="AMDGPU_BARRIER_LDS_HAZARD",
                        message="s_barrier reached with unawaited LDS write still in lgkmcnt queue.",
                    )
                )


def parse_amdgpu_asm(asm_path: Path) -> AmdgpuKernelIR:
    """Parse an LLVM `amdgcn-amd-amdhsa--gfx942` `.s` assembly file into `AmdgpuKernelIR`."""
    raw = asm_path.read_text(encoding="utf-8")
    raw = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), raw, flags=re.S)

    ir = AmdgpuKernelIR(source_path=asm_path, kernel_name=asm_path.stem)
    max_v = -1
    max_a = -1
    max_s = -1

    def track_v(idx: int) -> int:
        nonlocal max_v
        max_v = max(max_v, idx)
        return idx

    def track_a(idx: int) -> int:
        nonlocal max_a
        max_a = max(max_a, idx)
        return idx

    def track_s(idx: int) -> int:
        nonlocal max_s
        max_s = max(max_s, idx)
        return idx

    for line_no, orig_line in enumerate(raw.splitlines(), start=1):
        # Strip GNU/LLVM `;` and `//` comments.
        line = orig_line.split(";", 1)[0].split("//", 1)[0].strip()
        if not line:
            continue

        m_target = re.match(r"^\.amdgcn_target\s+\"([^\"]+)\"", line)
        if m_target:
            ir.target_arch = m_target.group(1).split("--")[-1]
            continue

        m_kname = re.match(r"^\.amdhsa_kernel\s+([A-Za-z0-9_$.]+)", line)
        if m_kname:
            ir.kernel_name = m_kname.group(1)
            continue

        m_vgpr = re.match(r"^\.amdhsa_next_free_vgpr\s+(\d+)", line)
        if m_vgpr:
            ir.next_free_vgpr = int(m_vgpr.group(1))
            continue

        m_sgpr = re.match(r"^\.amdhsa_next_free_sgpr\s+(\d+)", line)
        if m_sgpr:
            ir.next_free_sgpr = int(m_sgpr.group(1))
            continue

        m_acc_off = re.match(r"^\.amdhsa_accum_offset\s+(\d+)", line)
        if m_acc_off:
            ir.accum_offset = int(m_acc_off.group(1))
            continue

        m_lds = re.match(r"^\.amdhsa_group_segment_fixed_size\s+(\d+)", line)
        if m_lds:
            ir.lds_bytes = int(m_lds.group(1))
            if ir.lds_bytes > 65536:
                ir.issues.append(
                    AmdgpuIssue(
                        line=line_no,
                        severity="FAIL",
                        code="AMDGPU_LDS_OVERFLOW",
                        message=f"LDS allocation {ir.lds_bytes}B exceeds CDNA3 65536B CU limit.",
                    )
                )
            continue

        m_priv = re.match(r"^\.amdhsa_private_segment_fixed_size\s+(\d+)", line)
        if m_priv:
            ir.scratch_bytes = max(ir.scratch_bytes, int(m_priv.group(1)))
            if ir.scratch_bytes > 0:
                ir.issues.append(
                    AmdgpuIssue(
                        line=line_no,
                        severity="FAIL",
                        code="AMDGPU_REGISTER_SPILL",
                        message=f"Non-zero private scratch segment ({ir.scratch_bytes}B) indicates register spilling.",
                    )
                )
            continue

        if line.startswith(".") or line.endswith(":"):
            continue

        parts = line.split(None, 1)
        raw_op = parts[0].lower()
        base_op = re.sub(r"_(?:e32|e64)$", "", raw_op)
        arg_str = parts[1] if len(parts) > 1 else ""
        raw_args = [a.strip() for a in arg_str.split(",") if a.strip()] if arg_str else []

        if base_op in ("s_endpgm", "s_nop"):
            continue

        if base_op == "s_barrier":
            ir.instrs.append(
                Cdna3InstrIR("s_barrier", (), "sBarrier", (), (), (), line_no, orig_line.strip())
            )
            continue

        if base_op == "s_waitcnt":
            vm_cnt = 65535
            lgkm_cnt = 65535
            if _is_imm(arg_str):
                val = _parse_int(arg_str)
                if val == 0:
                    vm_cnt, lgkm_cnt = 0, 0
            else:
                m_vm = re.search(r"vmcnt\((\d+)\)", arg_str)
                m_lg = re.search(r"lgkmcnt\((\d+)\)", arg_str)
                if m_vm:
                    vm_cnt = int(m_vm.group(1))
                if m_lg:
                    lgkm_cnt = int(m_lg.group(1))
            ir.instrs.append(
                Cdna3InstrIR(
                    "s_waitcnt",
                    (vm_cnt, lgkm_cnt),
                    "waitcnt",
                    (vm_cnt, lgkm_cnt),
                    (),
                    (),
                    line_no,
                    orig_line.strip(),
                )
            )
            continue

        # Strip optional trailing modifiers like `off` / `offset:16` / `glc` / `slc` / `nt` on mem ops.
        clean_args = [
            a
            for a in raw_args
            if not re.fullmatch(r"(?:off|glc|slc|sc0|sc1|nt|offset:-?\d+)", a.lower())
        ]
        if base_op in (
            "global_load_dword",
            "global_load_dwordx4",
            "global_store_dword",
            "global_store_dwordx4",
            "ds_read_b32",
            "ds_write_b32",
            "ds_read_b128",
            "ds_write_b128",
            "scratch_load_dword",
            "scratch_store_dword",
        ):
            # Split trailing space-separated modifiers attached to last operand (`v[4:5] offset:16`).
            expanded: list[str] = []
            for tok in clean_args:
                sub = [
                    t
                    for t in tok.split()
                    if not re.fullmatch(r"(?:off|glc|slc|sc0|sc1|nt|offset:-?\d+)", t.lower())
                ]
                expanded.extend(sub)
            clean_args = expanded

        if base_op == "s_mov_b32" and len(clean_args) == 2 and _is_imm(clean_args[1]):
            k, idxs = _parse_reg_range(clean_args[0])
            dst = track_s(idxs[0])
            imm = _parse_int(clean_args[1]) & 0xFFFFFFFF
            ir.instrs.append(
                Cdna3InstrIR(
                    "s_mov_b32",
                    (dst, imm),
                    "valuOrMfma",
                    (),
                    (),
                    (SB_SGPR_OFFSET + dst,),
                    line_no,
                    orig_line.strip(),
                )
            )
            continue

        if base_op == "v_mov_b32" and len(clean_args) == 2 and _is_imm(clean_args[1]):
            _, idxs = _parse_reg_range(clean_args[0])
            dst = track_v(idxs[0])
            imm = _parse_int(clean_args[1]) & 0xFFFFFFFF
            ir.instrs.append(
                Cdna3InstrIR(
                    "v_mov_b32",
                    (dst, imm),
                    "valuOrMfma",
                    (),
                    (),
                    (dst,),
                    line_no,
                    orig_line.strip(),
                )
            )
            continue

        if base_op in ("v_add_u32", "v_add_nc_u32", "v_sub_u32", "v_mul_lo_u32") and len(clean_args) == 3:
            norm_op = "v_add_u32" if base_op == "v_add_nc_u32" else base_op
            _, d_idx = _parse_reg_range(clean_args[0])
            _, s1_idx = _parse_reg_range(clean_args[1])
            _, s2_idx = _parse_reg_range(clean_args[2])
            d, s1, s2 = track_v(d_idx[0]), track_v(s1_idx[0]), track_v(s2_idx[0])
            ir.instrs.append(
                Cdna3InstrIR(
                    norm_op,
                    (d, s1, s2),
                    "valuOrMfma",
                    (),
                    (s1, s2),
                    (d,),
                    line_no,
                    orig_line.strip(),
                )
            )
            continue

        if base_op == "v_mul_hi_u32" and len(clean_args) == 3:
            _, d_idx = _parse_reg_range(clean_args[0])
            d = track_v(d_idx[0])
            if _is_imm(clean_args[2]):
                _, s_idx = _parse_reg_range(clean_args[1])
                s = track_v(s_idx[0])
                m_imm = _parse_int(clean_args[2]) & 0xFFFFFFFF
            elif _is_imm(clean_args[1]):
                _, s_idx = _parse_reg_range(clean_args[2])
                s = track_v(s_idx[0])
                m_imm = _parse_int(clean_args[1]) & 0xFFFFFFFF
            else:
                continue
            ir.instrs.append(
                Cdna3InstrIR(
                    "v_mul_hi_u32_imm",
                    (d, s, m_imm),
                    "valuOrMfma",
                    (),
                    (s,),
                    (d,),
                    line_no,
                    orig_line.strip(),
                )
            )
            continue

        if base_op in ("v_lshrrev_b32", "v_lshlrev_b32") and len(clean_args) == 3:
            norm_op = f"{base_op}_imm"
            _, d_idx = _parse_reg_range(clean_args[0])
            d = track_v(d_idx[0])
            if _is_imm(clean_args[1]):
                sh = _parse_int(clean_args[1])
                _, s_idx = _parse_reg_range(clean_args[2])
                s = track_v(s_idx[0])
            elif _is_imm(clean_args[2]):
                sh = _parse_int(clean_args[2])
                _, s_idx = _parse_reg_range(clean_args[1])
                s = track_v(s_idx[0])
            else:
                continue
            ir.instrs.append(
                Cdna3InstrIR(
                    norm_op,
                    (d, s, sh),
                    "valuOrMfma",
                    (),
                    (s,),
                    (d,),
                    line_no,
                    orig_line.strip(),
                )
            )
            continue

        if base_op == "v_xor_b32" and len(clean_args) == 3:
            _, d_idx = _parse_reg_range(clean_args[0])
            d = track_v(d_idx[0])
            if _is_imm(clean_args[1]):
                imm = _parse_int(clean_args[1]) & 0xFFFFFFFF
                _, s_idx = _parse_reg_range(clean_args[2])
                s = track_v(s_idx[0])
                ir.instrs.append(
                    Cdna3InstrIR("v_xor_b32_imm", (d, s, imm), "valuOrMfma", (), (s,), (d,), line_no, orig_line.strip())
                )
            elif _is_imm(clean_args[2]):
                imm = _parse_int(clean_args[2]) & 0xFFFFFFFF
                _, s_idx = _parse_reg_range(clean_args[1])
                s = track_v(s_idx[0])
                ir.instrs.append(
                    Cdna3InstrIR("v_xor_b32_imm", (d, s, imm), "valuOrMfma", (), (s,), (d,), line_no, orig_line.strip())
                )
            else:
                _, s1_idx = _parse_reg_range(clean_args[1])
                _, s2_idx = _parse_reg_range(clean_args[2])
                s1, s2 = track_v(s1_idx[0]), track_v(s2_idx[0])
                ir.instrs.append(
                    Cdna3InstrIR("v_xor_b32", (d, s1, s2), "valuOrMfma", (), (s1, s2), (d,), line_no, orig_line.strip())
                )
            continue

        if base_op == "global_load_dword" and len(clean_args) == 2:
            _, d_idx = _parse_reg_range(clean_args[0])
            _, a_idx = _parse_reg_range(clean_args[1])
            d = track_v(d_idx[0])
            alo, ahi = track_v(a_idx[0]), track_v(a_idx[1] if len(a_idx) > 1 else a_idx[0] + 1)
            ir.instrs.append(
                Cdna3InstrIR("global_load_dword", (d, alo, ahi), "issueVm", (False,), (alo, ahi), (d,), line_no, orig_line.strip())
            )
            continue

        if base_op == "global_load_dwordx4" and len(clean_args) == 2:
            _, d_idx = _parse_reg_range(clean_args[0])
            _, a_idx = _parse_reg_range(clean_args[1])
            ds = tuple(track_v(x) for x in d_idx[:4])
            alo, ahi = track_v(a_idx[0]), track_v(a_idx[1] if len(a_idx) > 1 else a_idx[0] + 1)
            ir.instrs.append(
                Cdna3InstrIR("global_load_dwordx4", (*ds, alo, ahi), "issueVm", (False,), (alo, ahi), ds, line_no, orig_line.strip())
            )
            continue

        if base_op == "global_store_dword" and len(clean_args) == 2:
            _, a_idx = _parse_reg_range(clean_args[0])
            _, s_idx = _parse_reg_range(clean_args[1])
            alo, ahi = track_v(a_idx[0]), track_v(a_idx[1] if len(a_idx) > 1 else a_idx[0] + 1)
            src = track_v(s_idx[0])
            ir.instrs.append(
                Cdna3InstrIR("global_store_dword", (alo, ahi, src), "issueVm", (True,), (alo, ahi, src), (), line_no, orig_line.strip())
            )
            continue

        if base_op == "global_store_dwordx4" and len(clean_args) == 2:
            _, a_idx = _parse_reg_range(clean_args[0])
            _, s_idx = _parse_reg_range(clean_args[1])
            alo, ahi = track_v(a_idx[0]), track_v(a_idx[1] if len(a_idx) > 1 else a_idx[0] + 1)
            srcs = tuple(track_v(x) for x in s_idx[:4])
            ir.instrs.append(
                Cdna3InstrIR("global_store_dwordx4", (alo, ahi, *srcs), "issueVm", (True,), (alo, ahi, *srcs), (), line_no, orig_line.strip())
            )
            continue

        if base_op == "ds_read_b32" and len(clean_args) == 2:
            _, d_idx = _parse_reg_range(clean_args[0])
            _, a_idx = _parse_reg_range(clean_args[1])
            d, a = track_v(d_idx[0]), track_v(a_idx[0])
            ir.instrs.append(
                Cdna3InstrIR("ds_read_b32", (d, a), "issueLgkm", (True, False), (a,), (d,), line_no, orig_line.strip())
            )
            continue

        if base_op == "ds_write_b32" and len(clean_args) == 2:
            _, a_idx = _parse_reg_range(clean_args[0])
            _, s_idx = _parse_reg_range(clean_args[1])
            a, s = track_v(a_idx[0]), track_v(s_idx[0])
            ir.instrs.append(
                Cdna3InstrIR("ds_write_b32", (a, s), "issueLgkm", (False, True), (a, s), (), line_no, orig_line.strip())
            )
            continue

        if base_op == "ds_read_b128" and len(clean_args) == 2:
            _, d_idx = _parse_reg_range(clean_args[0])
            _, a_idx = _parse_reg_range(clean_args[1])
            ds = tuple(track_v(x) for x in d_idx[:4])
            a = track_v(a_idx[0])
            ir.instrs.append(
                Cdna3InstrIR("ds_read_b128", (*ds, a), "issueLgkm", (True, False), (a,), ds, line_no, orig_line.strip())
            )
            continue

        if base_op == "ds_write_b128" and len(clean_args) == 2:
            _, a_idx = _parse_reg_range(clean_args[0])
            _, s_idx = _parse_reg_range(clean_args[1])
            a = track_v(a_idx[0])
            srcs = tuple(track_v(x) for x in s_idx[:4])
            ir.instrs.append(
                Cdna3InstrIR("ds_write_b128", (a, *srcs), "issueLgkm", (False, True), (a, *srcs), (), line_no, orig_line.strip())
            )
            continue

        if base_op == "v_mfma_f32_16x16x16_bf16" and len(clean_args) == 4:
            kd, d_idxs = _parse_reg_range(clean_args[0])
            ka, a_idxs = _parse_reg_range(clean_args[1])
            kb, b_idxs = _parse_reg_range(clean_args[2])
            kc, c_idxs = _parse_reg_range(clean_args[3])
            for x in d_idxs + c_idxs:
                track_a(x)
            for x in a_idxs + b_idxs:
                track_v(x)
            reads = tuple(_to_sb_ids(ka, a_idxs) + _to_sb_ids(kb, b_idxs) + _to_sb_ids(kc, c_idxs))
            writes = tuple(_to_sb_ids(kd, d_idxs))
            ir.instrs.append(
                Cdna3InstrIR(
                    "v_mfma_f32_16x16x16_bf16",
                    (d_idxs[0], a_idxs[0], b_idxs[0], c_idxs[0]),
                    "valuOrMfma",
                    (),
                    reads,
                    writes,
                    line_no,
                    orig_line.strip(),
                )
            )
            continue

        if base_op in ("scratch_load_dword", "scratch_store_dword") and len(clean_args) >= 2:
            _, i0 = _parse_reg_range(clean_args[0])
            _, i1 = _parse_reg_range(clean_args[1])
            r0, r1 = track_v(i0[0]), track_v(i1[0])
            ir.scratch_bytes = max(ir.scratch_bytes, 256)
            ir.issues.append(
                AmdgpuIssue(
                    line=line_no,
                    severity="FAIL",
                    code="AMDGPU_REGISTER_SPILL",
                    message=f"Spill instruction {base_op} detected ({orig_line.strip()}).",
                )
            )
            r_sb = (r1,) if base_op == "scratch_load_dword" else (r0, r1)
            w_sb = (r0,) if base_op == "scratch_load_dword" else ()
            ir.instrs.append(
                Cdna3InstrIR(base_op, (r0, r1), "issueVm", (False,), r_sb, w_sb, line_no, orig_line.strip())
            )
            continue

    seen_v = max_v + 1 if max_v >= 0 else 0
    seen_a = max_a + 1 if max_a >= 0 else 0
    seen_s = max_s + 1 if max_s >= 0 else 0

    if ir.accum_offset is not None and ir.next_free_vgpr is not None and ir.next_free_vgpr >= ir.accum_offset:
        ir.num_vgpr = max(ir.accum_offset, seen_v)
        ir.num_agpr = max(ir.next_free_vgpr - ir.accum_offset, seen_a)
    else:
        ir.num_vgpr = max(ir.next_free_vgpr or 0, seen_v)
        ir.num_agpr = seen_a

    ir.num_sgpr = max(ir.next_free_sgpr or 0, seen_s)
    ir.waves_per_simd = cdna3_waves_per_simd(ir.num_vgpr, ir.num_agpr, ir.num_sgpr)
    if ir.waves_per_simd == 0:
        ir.issues.append(
            AmdgpuIssue(
                line=1,
                severity="FAIL",
                code="AMDGPU_VGPR_OVERFLOW",
                message=(
                    f"Zero occupancy (waves/SIMD=0): vgpr={ir.num_vgpr}, agpr={ir.num_agpr}, "
                    f"sgpr={ir.num_sgpr} exceeds CDNA3 512 vec / 102 SGPR limits."
                ),
            )
        )

    ir.n_s = max(4, ir.num_sgpr, seen_s)
    ir.n_v = max(12, ir.num_vgpr, seen_v)
    ir.n_a = max(8, ir.num_agpr, seen_a)

    _simulate_scoreboard(ir)
    return ir


def emit_amdgpu_cert_lean(ir: AmdgpuKernelIR, out_path: Path) -> Path:
    """Emit a Lean 4 certificate proving scoreboard safety, zero spills, occupancy, and exact count."""
    ident = _sanitize_ident(f"{ir.kernel_name}_{ir.source_path.stem}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    native_items = ",\n".join(f"    {ins.to_lean_instr()}" for ins in ir.instrs)
    sb_items = ",\n".join(f"    {ins.to_lean_sbop()}" for ins in ir.instrs)
    native_lit = "[]" if not native_items else f"[\n{native_items}\n  ]"
    sb_lit = "[]" if not sb_items else f"[\n{sb_items}\n  ]"

    lines = [
        "/- Auto-generated by RoofLean frontend/amdgpu_parser.py -/",
        "module",
        "",
        "public import RoofLean.AMDGPU.Cdna3",
        "",
        "@[expose] public section",
        "",
        f"namespace RoofLean.Generated.AMDGPU.{ident}",
        "",
        "open RoofLean.AMDGPU",
        "",
        f"def nativeProg : List (Cdna3Instr {ir.n_s} {ir.n_v} {ir.n_a}) :=",
        f"  {native_lit}",
        "",
        "def sbProg : List SbOp :=",
        f"  {sb_lit}",
        "",
        "theorem scoreboard_safe : ∃ stFinal, SbTraceSafe ⟨[], []⟩ sbProg stFinal :=",
        "  checkScoreboard_sound sbProg (by decide)",
        "",
        "theorem no_spills : zeroSpills nativeProg = true := by decide",
        "",
        "theorem no_spills_exec",
        f"    (s s' : Wave64State {ir.n_s} {ir.n_v} {ir.n_a}) (c : Cdna3Cost) (W : Set ℕ)",
        "    (h : Cdna3ProgExec nativeProg s s' c W) : c.scratchBytes = 0 :=",
        "  Cdna3ProgExec.zero_spills_sound no_spills h",
        "",
        f"theorem occupancy_certified : cdna3WavesPerSimd {ir.num_vgpr} {ir.num_agpr} {ir.num_sgpr} = {ir.waves_per_simd} := by decide",
        "",
        "theorem instr_count_exact",
        f"    (s s' : Wave64State {ir.n_s} {ir.n_v} {ir.n_a}) (c : Cdna3Cost) (W : Set ℕ)",
        f"    (h : Cdna3ProgExec nativeProg s s' c W) : c.instrCount = {len(ir.instrs)} :=",
        "  Cdna3ProgExec.instrCount_eq_length h",
        "",
        f"end RoofLean.Generated.AMDGPU.{ident}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _strip_matching_amdgpu_edges(
    a: list[Cdna3InstrIR], b: list[Cdna3InstrIR]
) -> tuple[list[Cdna3InstrIR], list[Cdna3InstrIR]]:
    key = lambda ins: (ins.op, ins.args)
    i = 0
    while i < len(a) and i < len(b) and key(a[i]) == key(b[i]):
        i += 1
    j = 0
    while j < len(a) - i and j < len(b) - i and key(a[len(a) - 1 - j]) == key(b[len(b) - 1 - j]):
        j += 1
    end_a = len(a) - j if j else len(a)
    end_b = len(b) - j if j else len(b)
    return a[i:end_a], b[i:end_b]


def verify_amdgpu_diff_opt(
    before_s: Path,
    after_s: Path,
    out_dir: Path,
    divisor: int | None = None,
) -> dict[str, Any]:
    """Verify differential optimization on AMD CDNA3 .s assembly (`dwordx4` or `fastDiv32`)."""
    before = parse_amdgpu_asm(before_s)
    after = parse_amdgpu_asm(after_s)
    n_s = max(before.n_s, after.n_s)
    n_v = max(before.n_v, after.n_v)
    n_a = max(before.n_a, after.n_a)

    ident = _sanitize_ident(f"{before_s.stem}_to_{after_s.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / f"{ident}_amdgpu_opt.lean"

    base_res: dict[str, Any] = {
        "before_asm": str(before_s),
        "after_asm": str(after_s),
        "n_s": n_s,
        "n_v": n_v,
        "n_a": n_a,
        "opt_kind": None,
        "cert_path": None,
        "verdict": "FAIL",
        "reason": "",
    }

    if before.has_failures() or after.has_failures():
        errs = [iss.message for iss in (before.issues + after.issues) if iss.severity == "FAIL"]
        base_res["reason"] = "; ".join(errs)
        return base_res

    # Fast DivMod mode (when --divisor D is given and target contains v_mul_hi_u32 + v_lshrrev_b32).
    if divisor is not None:
        base_res["opt_kind"] = "cdna3_fast_div32"
        pair: tuple[Cdna3InstrIR, Cdna3InstrIR] | None = None
        for idx in range(len(after.instrs) - 1):
            a0, a1 = after.instrs[idx], after.instrs[idx + 1]
            if a0.op == "v_mul_hi_u32_imm" and a1.op == "v_lshrrev_b32_imm":
                pair = (a0, a1)
                break
        if pair is None:
            base_res["reason"] = "Could not locate [v_mul_hi_u32_imm, v_lshrrev_b32_imm] in target assembly."
            return base_res
        dst, src, m = pair[0].args
        dst2, src2, shift = pair[1].args
        if (dst2, src2) != (dst, dst):
            base_res["reason"] = (
                f"Expected v_lshrrev_b32_imm dst=v{dst}, src=v{dst}, found dst=v{dst2}, src=v{src2}."
            )
            return base_res
        ok, msg = _check_granlund_montgomery(divisor, m, shift)
        if not ok:
            base_res["reason"] = msg
            return base_res

        lean_src = "\n".join(
            [
                "/- Auto-generated by RoofLean frontend/amdgpu_parser.py -/",
                "module",
                "",
                "public import RoofLean.AMDGPU.Cdna3",
                "",
                "@[expose] public section",
                "",
                f"namespace RoofLean.Generated.AMDGPUOpt.{ident}",
                "",
                "open RoofLean.AMDGPU",
                "",
                f"theorem verified_cdna3_div_pass (s : Wave64State {n_s} {n_v} {n_a}) :",
                "    ∃ sOut cNew,",
                f"      sOut = setVgprLane s ⟨{dst}, by decide⟩ (fun _ v => v ⟨{src}, by decide⟩ / {divisor}) ∧",
                f"      Cdna3ProgExec [.v_mul_hi_u32_imm ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {m},",
                f"                     .v_lshrrev_b32_imm ⟨{dst}, by decide⟩ ⟨{dst}, by decide⟩ {shift}] s sOut cNew ∅ ∧",
                "      cNew.instrCount = 2 ∧",
                "      cNew.cycles = 6 ∧",
                "      cNew.scratchBytes = 0 :=",
                "  cdna3_fastDiv32_certified",
                f"    ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {divisor} {m} {shift}",
                "    (by decide) (by decide) (by decide) s",
                "",
                f"end RoofLean.Generated.AMDGPUOpt.{ident}",
                "",
            ]
        )
        cert_path.write_text(lean_src, encoding="utf-8")
        base_res["cert_path"] = str(cert_path)
        base_res["verdict"] = "EMITTED"
        base_res["reason"] = f"Verified CDNA3 Wave64 fastDiv32 (d={divisor}, m={m}, shift={shift}, 6 cycles, 0 spills)"
        return base_res

    diff_a, diff_b = _strip_matching_amdgpu_edges(before.instrs, after.instrs)
    if (
        len(diff_a) == 4
        and len(diff_b) == 1
        and all(ins.op == "global_load_dword" for ins in diff_a)
        and diff_b[0].op == "global_load_dwordx4"
    ):
        (d0, a0lo, a0hi), (d1, a1lo, a1hi), (d2, a2lo, a2hi), (d3, a3lo, a3hi) = [
            ins.args for ins in diff_a
        ]
        (v0, v1, v2, v3, valo, vahi) = diff_b[0].args
        base_res["opt_kind"] = "cdna3_global_load_dwordx4"
        if (d0, d1, d2, d3, a0lo, a0hi) != (v0, v1, v2, v3, valo, vahi):
            base_res["reason"] = "Register operand mismatch between 4x global_load_dword and global_load_dwordx4."
            return base_res
        if (
            d0 in (a1lo, a1hi, a2lo, a2hi, a3lo, a3hi)
            or d1 in (a2lo, a2hi, a3lo, a3hi)
            or d2 in (a3lo, a3hi)
        ):
            base_res["reason"] = "Destination VGPR clobbers later scalar address register pair; vectorization unsound."
            return base_res

        lean_src = "\n".join(
            [
                "/- Auto-generated by RoofLean frontend/amdgpu_parser.py -/",
                "module",
                "",
                "public import RoofLean.AMDGPU.Cdna3",
                "",
                "@[expose] public section",
                "",
                f"namespace RoofLean.Generated.AMDGPUOpt.{ident}",
                "",
                "open RoofLean.Machine",
                "open RoofLean.AMDGPU",
                "",
                f"theorem verified_cdna3_dwordx4_pass (s : Wave64State {n_s} {n_v} {n_a})",
                f"    (hib : ∀ l : Fin 64, InBoundsHbm4 s.hbmSize (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)))",
                f"    (h1 : ∀ l : Fin 64, (pairAddr64 (s.vgpr l ⟨{a1lo}, by decide⟩) (s.vgpr l ⟨{a1hi}, by decide⟩)).toNat = (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)).toNat + 1)",
                f"    (h2 : ∀ l : Fin 64, (pairAddr64 (s.vgpr l ⟨{a2lo}, by decide⟩) (s.vgpr l ⟨{a2hi}, by decide⟩)).toNat = (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)).toNat + 2)",
                f"    (h3 : ∀ l : Fin 64, (pairAddr64 (s.vgpr l ⟨{a3lo}, by decide⟩) (s.vgpr l ⟨{a3hi}, by decide⟩)).toNat = (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)).toNat + 3) :",
                "    ∃ sOut cOld cNew,",
                "      Cdna3ProgExec",
                f"        [ .global_load_dword ⟨{d0}, by decide⟩ ⟨{a0lo}, by decide⟩ ⟨{a0hi}, by decide⟩,",
                f"          .global_load_dword ⟨{d1}, by decide⟩ ⟨{a1lo}, by decide⟩ ⟨{a1hi}, by decide⟩,",
                f"          .global_load_dword ⟨{d2}, by decide⟩ ⟨{a2lo}, by decide⟩ ⟨{a2hi}, by decide⟩,",
                f"          .global_load_dword ⟨{d3}, by decide⟩ ⟨{a3lo}, by decide⟩ ⟨{a3hi}, by decide⟩ ] s sOut cOld ∅ ∧",
                f"      Cdna3ProgExec [.global_load_dwordx4 ⟨{d0}, by decide⟩ ⟨{d1}, by decide⟩ ⟨{d2}, by decide⟩ ⟨{d3}, by decide⟩ ⟨{a0lo}, by decide⟩ ⟨{a0hi}, by decide⟩] s sOut cNew ∅ ∧",
                "      cNew.instrCount * 4 = cOld.instrCount ∧",
                "      cNew.cycles * 4 = cOld.cycles ∧",
                "      cNew.vmcntIssued * 4 = cOld.vmcntIssued ∧",
                "      cNew.hw.hbmReadElems = cOld.hw.hbmReadElems :=",
                "  cdna3_global_load_dwordx4_certified",
                f"    ⟨{d0}, by decide⟩ ⟨{d1}, by decide⟩ ⟨{d2}, by decide⟩ ⟨{d3}, by decide⟩",
                f"    ⟨{a0lo}, by decide⟩ ⟨{a0hi}, by decide⟩ ⟨{a1lo}, by decide⟩ ⟨{a1hi}, by decide⟩",
                f"    ⟨{a2lo}, by decide⟩ ⟨{a2hi}, by decide⟩ ⟨{a3lo}, by decide⟩ ⟨{a3hi}, by decide⟩",
                "    s hib h1 h2 h3",
                "    ⟨by decide, by decide⟩ ⟨by decide, by decide⟩ ⟨by decide, by decide⟩",
                "    ⟨by decide, by decide⟩ ⟨by decide, by decide⟩ ⟨by decide, by decide⟩",
                "",
                f"end RoofLean.Generated.AMDGPUOpt.{ident}",
                "",
            ]
        )
        cert_path.write_text(lean_src, encoding="utf-8")
        base_res["cert_path"] = str(cert_path)
        base_res["verdict"] = "EMITTED"
        base_res["reason"] = "Verified 4x global_load_dword -> global_load_dwordx4 (4x instr/cycles/vmcnt reduction)"
        return base_res

    base_res["reason"] = (
        f"Unrecognized AMDGPU optimization diff: before={[i.op for i in diff_a]}, "
        f"after={[i.op for i in diff_b]}"
    )
    return base_res
