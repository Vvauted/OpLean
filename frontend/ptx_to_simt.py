"""Instruction-level PTX -> RoofLean.Machine.SimtInstr lowering and differential optimizer verifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class SimtInstrIR:
    """Single lowered instruction mirroring `RoofLean.Machine.SimtInstr`."""

    op: str
    args: tuple[Any, ...]
    line_no: int
    raw_line: str

    def to_lean(self) -> str:
        """Render this instruction as a Lean `SimtInstr` constructor application."""
        if self.op == "barSync":
            return ".barSync"
        if self.op in ("mov32", "xor32Imm", "mulHi32Imm", "div32Imm"):
            if self.op == "mov32":
                dst, imm = self.args
                return f".mov32 ⟨{dst}, by decide⟩ {imm}"
            dst, src, val = self.args
            return f".{self.op} ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {val}"
        if self.op in ("add32", "sub32", "mul32", "mul32Mod", "xor32"):
            dst, s1, s2 = self.args
            return f".{self.op} ⟨{dst}, by decide⟩ ⟨{s1}, by decide⟩ ⟨{s2}, by decide⟩"
        if self.op in ("add32Imm", "shr32Imm", "shl32Imm"):
            dst, src, val = self.args
            return f".{self.op} ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {val}"
        if self.op == "madAddr64":
            dst64, base64, idx32, stride = self.args
            return f".madAddr64 ⟨{dst64}, by decide⟩ ⟨{base64}, by decide⟩ ⟨{idx32}, by decide⟩ {stride}"
        if self.op == "ldGlobal32":
            dst32, addr64 = self.args
            return f".ldGlobal32 ⟨{dst32}, by decide⟩ ⟨{addr64}, by decide⟩"
        if self.op == "stGlobal32":
            addr64, src32 = self.args
            return f".stGlobal32 ⟨{addr64}, by decide⟩ ⟨{src32}, by decide⟩"
        if self.op == "ldGlobal128":
            d0, d1, d2, d3, addr64 = self.args
            return (
                f".ldGlobal128 ⟨{d0}, by decide⟩ ⟨{d1}, by decide⟩ "
                f"⟨{d2}, by decide⟩ ⟨{d3}, by decide⟩ ⟨{addr64}, by decide⟩"
            )
        if self.op == "stGlobal128":
            addr64, s0, s1, s2, s3 = self.args
            return (
                f".stGlobal128 ⟨{addr64}, by decide⟩ ⟨{s0}, by decide⟩ "
                f"⟨{s1}, by decide⟩ ⟨{s2}, by decide⟩ ⟨{s3}, by decide⟩"
            )
        if self.op in ("ldShared32", "stShared32"):
            a, b = self.args
            return f".{self.op} ⟨{a}, by decide⟩ ⟨{b}, by decide⟩"
        raise ValueError(f"Unsupported SimtInstrIR op: {self.op}")


@dataclass(frozen=True)
class LoweredSimtProgram:
    """Lowered `SimtProg r32 r64 rp` extracted from a PTX file."""

    kernel_name: str
    r32: int
    r64: int
    rp: int
    instrs: list[SimtInstrIR]


class _RegAllocator:
    """Deterministic PTX register mapper supporting numeric (`%r0`, `%rd0`) and symbolic names."""

    def __init__(self) -> None:
        self.map32: dict[str, int] = {}
        self.map64: dict[str, int] = {}
        self.mapp: dict[str, int] = {}
        self._next32 = 0
        self._next64 = 0
        self._nextp = 0

    def _alloc(self, name: str, table: dict[str, int], kind: str) -> int:
        reg = name.strip()
        if reg in table:
            return table[reg]
        if kind == "64":
            m = re.fullmatch(r"%rd(\d+)", reg)
            idx = int(m.group(1)) if m else self._next64
            while idx in table.values() and not m:
                self._next64 += 1
                idx = self._next64
            self._next64 = max(self._next64, idx + 1)
            table[reg] = idx
            return idx
        if kind == "p":
            m = re.fullmatch(r"%p(\d+)", reg)
            idx = int(m.group(1)) if m else self._nextp
            self._nextp = max(self._nextp, idx + 1)
            table[reg] = idx
            return idx
        m = re.fullmatch(r"%[rf](\d+)", reg)
        idx = int(m.group(1)) if m else self._next32
        while idx in table.values() and not m:
            self._next32 += 1
            idx = self._next32
        self._next32 = max(self._next32, idx + 1)
        table[reg] = idx
        return idx

    def reg32(self, name: str) -> int:
        return self._alloc(name, self.map32, "32")

    def reg64(self, name: str) -> int:
        return self._alloc(name, self.map64, "64")

    def pred(self, name: str) -> int:
        return self._alloc(name, self.mapp, "p")

    @property
    def r32_count(self) -> int:
        return max([4] + [v + 1 for v in self.map32.values()])

    @property
    def r64_count(self) -> int:
        return max([4] + [v + 1 for v in self.map64.values()])

    @property
    def rp_count(self) -> int:
        return max([2] + [v + 1 for v in self.mapp.values()])


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"k_{cleaned}"
    return cleaned


def _parse_int(tok: str) -> int:
    s = tok.strip()
    return int(s, 0)


def _is_imm(tok: str) -> bool:
    s = tok.strip()
    return bool(re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", s))


def _split_top_args(arg_str: str) -> list[str]:
    """Split comma-separated PTX operands while keeping `{...}` and `[...]` intact."""
    parts: list[str] = []
    cur: list[str] = []
    depth_brace = 0
    depth_bracket = 0
    for ch in arg_str:
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        if ch == "," and depth_brace == 0 and depth_bracket == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _parse_mem_reg(operand: str) -> str:
    s = operand.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    if "+" in s:
        s = s.split("+", 1)[0].strip()
    return s


def _parse_vec4(operand: str) -> list[str]:
    s = operand.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()
    return [p.strip() for p in s.split(",") if p.strip()]


def parse_ptx_to_simt(ptx_path: Path) -> LoweredSimtProgram:
    """Parse PTX instructions into a `LoweredSimtProgram` aligned with `SimtInstr`."""
    raw = ptx_path.read_text(encoding="utf-8")
    # Remove C-style block comments while preserving line numbers.
    raw = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), raw, flags=re.S)

    kernel_name = ptx_path.stem
    alloc = _RegAllocator()
    instrs: list[SimtInstrIR] = []

    for line_no, orig_line in enumerate(raw.splitlines(), start=1):
        line = orig_line.split("//", 1)[0].strip()
        if not line:
            continue

        entry_m = re.search(r"\.entry\s+([A-Za-z0-9_$]+)", line)
        if entry_m:
            kernel_name = entry_m.group(1)
            continue

        # Skip assembler directives, braces, labels, returns.
        if line.startswith((".", "{", "}", "ret", "exit")):
            continue
        if line.endswith(":"):
            continue

        # Strip optional guard predicate `@%p0` / `@!%p0`.
        pred_m = re.match(r"^@!?(%p\d+)\s+(.*)$", line)
        if pred_m:
            alloc.pred(pred_m.group(1))
            line = pred_m.group(2).strip()

        stmt = line.rstrip(";").strip()
        if not stmt:
            continue

        parts = stmt.split(None, 1)
        opcode = parts[0]
        arg_str = parts[1] if len(parts) > 1 else ""
        args = _split_top_args(arg_str) if arg_str else []

        if opcode.startswith(("bar.sync", "barrier.sync")):
            instrs.append(SimtInstrIR("barSync", (), line_no, orig_line.strip()))
            continue

        base_op = opcode.lower()

        if re.match(r"^mov\.[usb]32$", base_op) and len(args) == 2:
            dst, src = args
            if _is_imm(src):
                instrs.append(SimtInstrIR("mov32", (alloc.reg32(dst), _parse_int(src) & 0xFFFFFFFF), line_no, orig_line.strip()))
            else:
                instrs.append(SimtInstrIR("add32Imm", (alloc.reg32(dst), alloc.reg32(src), 0), line_no, orig_line.strip()))
            continue

        if re.match(r"^add(\.cc)?\.[us]32$", base_op) and len(args) == 3:
            dst, s1, s2 = args
            if _is_imm(s2):
                instrs.append(SimtInstrIR("add32Imm", (alloc.reg32(dst), alloc.reg32(s1), _parse_int(s2) & 0xFFFFFFFF), line_no, orig_line.strip()))
            else:
                instrs.append(SimtInstrIR("add32", (alloc.reg32(dst), alloc.reg32(s1), alloc.reg32(s2)), line_no, orig_line.strip()))
            continue

        if re.match(r"^sub\.[us]32$", base_op) and len(args) == 3:
            dst, s1, s2 = args
            instrs.append(SimtInstrIR("sub32", (alloc.reg32(dst), alloc.reg32(s1), alloc.reg32(s2)), line_no, orig_line.strip()))
            continue

        if re.match(r"^mul\.lo\.[us]32$", base_op) and len(args) == 3:
            dst, s1, s2 = args
            if not _is_imm(s2):
                instrs.append(SimtInstrIR("mul32Mod", (alloc.reg32(dst), alloc.reg32(s1), alloc.reg32(s2)), line_no, orig_line.strip()))
                continue

        if re.match(r"^mul\.hi\.[us]32$", base_op) and len(args) == 3:
            dst, src, imm = args
            if _is_imm(imm):
                instrs.append(SimtInstrIR("mulHi32Imm", (alloc.reg32(dst), alloc.reg32(src), _parse_int(imm) & 0xFFFFFFFF), line_no, orig_line.strip()))
                continue

        if re.match(r"^div\.[us]32$", base_op) and len(args) == 3:
            dst, src, imm = args
            if _is_imm(imm):
                instrs.append(SimtInstrIR("div32Imm", (alloc.reg32(dst), alloc.reg32(src), _parse_int(imm) & 0xFFFFFFFF), line_no, orig_line.strip()))
                continue

        if re.match(r"^shr\.[usb]32$", base_op) and len(args) == 3:
            dst, src, imm = args
            if _is_imm(imm):
                instrs.append(SimtInstrIR("shr32Imm", (alloc.reg32(dst), alloc.reg32(src), _parse_int(imm)), line_no, orig_line.strip()))
                continue

        if re.match(r"^shl\.[usb]32$", base_op) and len(args) == 3:
            dst, src, imm = args
            if _is_imm(imm):
                instrs.append(SimtInstrIR("shl32Imm", (alloc.reg32(dst), alloc.reg32(src), _parse_int(imm)), line_no, orig_line.strip()))
                continue

        if re.match(r"^xor\.[usb]32$", base_op) and len(args) == 3:
            dst, s1, s2 = args
            if _is_imm(s2):
                instrs.append(SimtInstrIR("xor32Imm", (alloc.reg32(dst), alloc.reg32(s1), _parse_int(s2) & 0xFFFFFFFF), line_no, orig_line.strip()))
            else:
                instrs.append(SimtInstrIR("xor32", (alloc.reg32(dst), alloc.reg32(s1), alloc.reg32(s2)), line_no, orig_line.strip()))
            continue

        if re.match(r"^mad\.wide\.[us]32$", base_op) and len(args) == 4:
            dst64, idx32, stride_tok, base64 = args
            if _is_imm(stride_tok):
                instrs.append(SimtInstrIR("madAddr64", (alloc.reg64(dst64), alloc.reg64(base64), alloc.reg32(idx32), _parse_int(stride_tok)), line_no, orig_line.strip()))
                continue

        if re.match(r"^ld\.global(\.\w+)*\.v4\.[usbf]32$", base_op) and len(args) == 2:
            vec = _parse_vec4(args[0])
            addr = _parse_mem_reg(args[1])
            if len(vec) == 4:
                instrs.append(SimtInstrIR("ldGlobal128", (alloc.reg32(vec[0]), alloc.reg32(vec[1]), alloc.reg32(vec[2]), alloc.reg32(vec[3]), alloc.reg64(addr)), line_no, orig_line.strip()))
                continue

        if re.match(r"^st\.global(\.\w+)*\.v4\.[usbf]32$", base_op) and len(args) == 2:
            addr = _parse_mem_reg(args[0])
            vec = _parse_vec4(args[1])
            if len(vec) == 4:
                instrs.append(SimtInstrIR("stGlobal128", (alloc.reg64(addr), alloc.reg32(vec[0]), alloc.reg32(vec[1]), alloc.reg32(vec[2]), alloc.reg32(vec[3])), line_no, orig_line.strip()))
                continue

        if re.match(r"^ld\.global(\.\w+)*\.[usbf]32$", base_op) and len(args) == 2:
            dst, mem = args
            addr = _parse_mem_reg(mem)
            instrs.append(SimtInstrIR("ldGlobal32", (alloc.reg32(dst), alloc.reg64(addr)), line_no, orig_line.strip()))
            continue

        if re.match(r"^st\.global(\.\w+)*\.[usbf]32$", base_op) and len(args) == 2:
            mem, src = args
            addr = _parse_mem_reg(mem)
            instrs.append(SimtInstrIR("stGlobal32", (alloc.reg64(addr), alloc.reg32(src)), line_no, orig_line.strip()))
            continue

        if re.match(r"^ld\.shared(\.\w+)*\.[usbf]32$", base_op) and len(args) == 2:
            dst, mem = args
            addr = _parse_mem_reg(mem)
            instrs.append(SimtInstrIR("ldShared32", (alloc.reg32(dst), alloc.reg32(addr)), line_no, orig_line.strip()))
            continue

        if re.match(r"^st\.shared(\.\w+)*\.[usbf]32$", base_op) and len(args) == 2:
            mem, src = args
            addr = _parse_mem_reg(mem)
            instrs.append(SimtInstrIR("stShared32", (alloc.reg32(addr), alloc.reg32(src)), line_no, orig_line.strip()))
            continue

    return LoweredSimtProgram(
        kernel_name=kernel_name,
        r32=alloc.r32_count,
        r64=alloc.r64_count,
        rp=alloc.rp_count,
        instrs=instrs,
    )


def emit_lowered_lean(ptx_path: Path, out_path: Path) -> tuple[LoweredSimtProgram, Path]:
    """Emit a Lean 4 module lowering `ptx_path` to `SimtProg r32 r64 rp`."""
    prog = parse_ptx_to_simt(ptx_path)
    ident = _sanitize_ident(f"{prog.kernel_name}_{ptx_path.stem}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rendered = [f"    {ins.to_lean()}" for ins in prog.instrs]
    body = ",\n".join(rendered)
    list_literal = "[]" if not rendered else f"[\n{body}\n  ]"

    lines = [
        "/- Auto-generated by RoofLean frontend/ptx_to_simt.py -/",
        "module",
        "",
        "public import RoofLean.Machine.SimtMachine",
        "",
        "@[expose] public section",
        "",
        f"namespace RoofLean.Generated.Lowered.{ident}",
        "",
        "open RoofLean.Machine",
        "",
        f"def loweredProg : SimtProg {prog.r32} {prog.r64} {prog.rp} :=",
        f"  {list_literal}",
        "",
        f"theorem loweredProg_len : loweredProg.length = {len(prog.instrs)} := rfl",
        "",
        f"theorem loweredProg_exec_len (s s' : SimtState {prog.r32} {prog.r64} {prog.rp})",
        "    (c : SimtCost) (W : Set ℕ) (h : SimtProgExec loweredProg s s' c W) :",
        f"    c.instrCount = {len(prog.instrs)} :=",
        "  SimtProgExec.instrCount_eq_length h",
        "",
        f"end RoofLean.Generated.Lowered.{ident}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return prog, out_path


def _check_granlund_montgomery(d: int, m: int, shift: int) -> tuple[bool, str]:
    if d <= 0 or d >= (1 << 32):
        return False, f"divisor d={d} out of (0, 2^32)"
    if m < 0 or m >= (1 << 32):
        return False, f"magic m={m} out of [0, 2^32)"
    p = 1 << (32 + shift)
    prod = d * m
    if prod < p:
        return False, (
            f"Granlund-Montgomery lower bound violated: d*m = {prod} < 2^(32+{shift}) = {p} "
            f"(magic m={m} under-approximates ceil(2^{32 + shift}/{d}))"
        )
    err_term = ((1 << 32) - 1) * (prod - p)
    if err_term >= p:
        return False, (
            f"Granlund-Montgomery upper error bound violated: "
            f"(2^32 - 1)*(d*m - 2^{32 + shift}) = {err_term} >= 2^{32 + shift} = {p}"
        )
    return True, "ok"


def _strip_matching_edges(a: list[SimtInstrIR], b: list[SimtInstrIR]) -> tuple[list[SimtInstrIR], list[SimtInstrIR]]:
    """Strip identical prefix and suffix instructions (comparing `(op, args)`)."""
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


def verify_diff_opt(
    before_ptx: Path,
    after_ptx: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Compare lowered PTX instruction sequences and emit a Lean 4 optimization certificate."""
    before = parse_ptx_to_simt(before_ptx)
    after = parse_ptx_to_simt(after_ptx)
    r32 = max(before.r32, after.r32)
    r64 = max(before.r64, after.r64)
    rp = max(before.rp, after.rp)

    diff_a, diff_b = _strip_matching_edges(before.instrs, after.instrs)
    ident = _sanitize_ident(f"{before_ptx.stem}_to_{after_ptx.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / f"{ident}_diff_opt.lean"

    base_res: dict[str, Any] = {
        "before_ptx": str(before_ptx),
        "after_ptx": str(after_ptx),
        "r32": r32,
        "r64": r64,
        "rp": rp,
        "before_instrs": [i.op for i in before.instrs],
        "after_instrs": [i.op for i in after.instrs],
        "diff_before": [i.op for i in diff_a],
        "diff_after": [i.op for i in diff_b],
        "opt_kind": None,
        "cert_path": None,
        "verdict": "FAIL",
        "reason": "",
    }

    # Pattern 1: div32Imm dst src d -> [mulHi32Imm dst src m, shr32Imm dst dst shift]
    if (
        len(diff_a) == 1
        and len(diff_b) == 2
        and diff_a[0].op == "div32Imm"
        and diff_b[0].op == "mulHi32Imm"
        and diff_b[1].op == "shr32Imm"
    ):
        dst, src, d = diff_a[0].args
        dst_m, src_m, m = diff_b[0].args
        dst_s, src_s, shift = diff_b[1].args
        base_res["opt_kind"] = "fast_div32"
        if (dst, src) != (dst_m, src_m) or (dst_s, src_s) != (dst, dst):
            base_res["reason"] = (
                f"Register mismatch between div32Imm({dst}, {src}) and "
                f"mulHi32Imm({dst_m}, {src_m})/shr32Imm({dst_s}, {src_s})"
            )
            return base_res

        ok, msg = _check_granlund_montgomery(d, m, shift)
        if not ok:
            base_res["reason"] = msg
            return base_res

        lean_src = "\n".join(
            [
                "/- Auto-generated by RoofLean frontend/ptx_to_simt.py -/",
                "module",
                "",
                "public import RoofLean.Opt.ConstantOpt",
                "",
                "@[expose] public section",
                "",
                f"namespace RoofLean.Generated.DiffOpt.{ident}",
                "",
                "open RoofLean.Machine",
                "open RoofLean.Opt",
                "",
                f"theorem verified_div_pass (s : SimtState {r32} {r64} {rp}) :",
                "    ∃ sOut cOld cNew,",
                f"      SimtProgExec [.div32Imm ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {d}] s sOut cOld ∅ ∧",
                f"      SimtProgExec [.mulHi32Imm ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {m},",
                f"                    .shr32Imm ⟨{dst}, by decide⟩ ⟨{dst}, by decide⟩ {shift}] s sOut cNew ∅ ∧",
                "      cNew.cycles * 4 = cOld.cycles :=",
                "  simt_div32_to_fastDiv_certified",
                f"    ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {d} {m} {shift}",
                "    (by decide) (by decide) (by decide) s",
                "",
                f"end RoofLean.Generated.DiffOpt.{ident}",
                "",
            ]
        )
        cert_path.write_text(lean_src, encoding="utf-8")
        base_res["cert_path"] = str(cert_path)
        base_res["verdict"] = "EMITTED"
        base_res["reason"] = f"Verified Granlund-Montgomery fastDiv32 (d={d}, m={m}, shift={shift}, 4x cycle speedup)"
        return base_res

    # Pattern 2: 4x ldGlobal32 -> 1x ldGlobal128
    if (
        len(diff_a) == 4
        and len(diff_b) == 1
        and all(ins.op == "ldGlobal32" for ins in diff_a)
        and diff_b[0].op == "ldGlobal128"
    ):
        (r0, a0), (r1, a1), (r2, a2), (r3, a3) = [ins.args for ins in diff_a]
        v0, v1, v2, v3, va = diff_b[0].args
        base_res["opt_kind"] = "ldg128_vectorize"
        if (r0, r1, r2, r3, a0) != (v0, v1, v2, v3, va):
            base_res["reason"] = (
                f"Operand mismatch between 4x ldGlobal32 {[(r0, a0), (r1, a1), (r2, a2), (r3, a3)]} "
                f"and ldGlobal128 {(v0, v1, v2, v3, va)}"
            )
            return base_res

        lean_src = "\n".join(
            [
                "/- Auto-generated by RoofLean frontend/ptx_to_simt.py -/",
                "module",
                "",
                "public import RoofLean.Opt.ConstantOpt",
                "",
                "@[expose] public section",
                "",
                f"namespace RoofLean.Generated.DiffOpt.{ident}",
                "",
                "open RoofLean.Machine",
                "open RoofLean.Opt",
                "",
                f"theorem verified_ldg128_pass (s : SimtState {r32} {r64} {rp})",
                f"    (hib : ∀ l, InBoundsHbm4 s.hbmSize ((s.lanes l).regs64 ⟨{a0}, by decide⟩))",
                f"    (h1 : ∀ l, ((s.lanes l).regs64 ⟨{a1}, by decide⟩).toNat = ((s.lanes l).regs64 ⟨{a0}, by decide⟩).toNat + 1)",
                f"    (h2 : ∀ l, ((s.lanes l).regs64 ⟨{a2}, by decide⟩).toNat = ((s.lanes l).regs64 ⟨{a0}, by decide⟩).toNat + 2)",
                f"    (h3 : ∀ l, ((s.lanes l).regs64 ⟨{a3}, by decide⟩).toNat = ((s.lanes l).regs64 ⟨{a0}, by decide⟩).toNat + 3) :",
                "    ∃ sOut cOld cNew,",
                "      SimtProgExec",
                f"        [.ldGlobal32 ⟨{r0}, by decide⟩ ⟨{a0}, by decide⟩,",
                f"         .ldGlobal32 ⟨{r1}, by decide⟩ ⟨{a1}, by decide⟩,",
                f"         .ldGlobal32 ⟨{r2}, by decide⟩ ⟨{a2}, by decide⟩,",
                f"         .ldGlobal32 ⟨{r3}, by decide⟩ ⟨{a3}, by decide⟩] s sOut cOld ∅ ∧",
                "      SimtProgExec",
                f"        [.ldGlobal128 ⟨{r0}, by decide⟩ ⟨{r1}, by decide⟩ ⟨{r2}, by decide⟩ ⟨{r3}, by decide⟩ ⟨{a0}, by decide⟩]",
                "        s sOut cNew ∅ ∧",
                "      cNew.instrCount * 4 = cOld.instrCount ∧",
                "      cNew.cycles * 4 = cOld.cycles ∧",
                "      cNew.hw.hbmReadElems = cOld.hw.hbmReadElems :=",
                "  simt_ldg128_vectorize_certified",
                f"    ⟨{r0}, by decide⟩ ⟨{r1}, by decide⟩ ⟨{r2}, by decide⟩ ⟨{r3}, by decide⟩",
                f"    ⟨{a0}, by decide⟩ ⟨{a1}, by decide⟩ ⟨{a2}, by decide⟩ ⟨{a3}, by decide⟩",
                "    s hib h1 h2 h3",
                "",
                f"end RoofLean.Generated.DiffOpt.{ident}",
                "",
            ]
        )
        cert_path.write_text(lean_src, encoding="utf-8")
        base_res["cert_path"] = str(cert_path)
        base_res["verdict"] = "EMITTED"
        base_res["reason"] = "Verified 4x ldGlobal32 -> 1x ldGlobal128 vectorization (4x instr & cycle speedup)"
        return base_res

    base_res["reason"] = (
        f"Unrecognized differential optimization pattern: before={base_res['diff_before']}, "
        f"after={base_res['diff_after']}"
    )
    return base_res
