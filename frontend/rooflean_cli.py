"""RoofLean command-line interface for SM90 PTX verification and kernel complexity certification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from .amdgpu_parser import (
    emit_amdgpu_cert_lean,
    parse_amdgpu_asm,
    verify_amdgpu_diff_opt,
)
from .emit_lean import emit_kernel_certificate, emit_ptx_certificate
from .ptx_parser import KernelIR, parse_ptx_file
from .ptx_to_simt import emit_lowered_lean, verify_diff_opt


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_lake_lean(cert_path: Path, repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    proc = subprocess.run(
        ["lake", "env", "lean", str(cert_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output


def verify_ptx(
    ptx_path: Path,
    out_dir: Path,
    run_lean: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify a compiled PTX file and optionally machine-check an emitted Lean certificate."""
    ir: KernelIR = parse_ptx_file(ptx_path)
    result: dict[str, Any] = {
        "source_path": str(ptx_path),
        "kernel_name": ir.kernel_name,
        "target_sm": ir.target_sm,
        "stages": ir.stages,
        "shared_bytes": ir.shared_bytes,
        "expect_tx_bytes": ir.expect_tx_bytes,
        "tma_bytes": ir.tma_bytes,
        "uses_xor_swizzle": ir.uses_xor_swizzle,
        "issues": [
            {
                "line": iss.line,
                "severity": iss.severity,
                "code": iss.code,
                "message": iss.message,
            }
            for iss in ir.detected_issues
        ],
        "cert_path": None,
        "lean_checked": False,
        "lean_output": "",
        "verdict": "FAIL" if ir.has_failures() else "PASS",
    }

    if ir.has_failures():
        result["verdict"] = "FAIL"
        return result

    cert_file = out_dir / f"{ir.kernel_name}_Cert.lean"
    emit_ptx_certificate(ir, cert_file)
    result["cert_path"] = str(cert_file)

    if run_lean:
        ok, lean_out = _run_lake_lean(cert_file, repo_root=repo_root)
        result["lean_checked"] = True
        result["lean_output"] = lean_out
        result["verdict"] = "PROVED" if ok else "ERROR"
    else:
        result["verdict"] = "CHECKED_STATIC_ONLY"
    return result


def certify_kernel(
    spec_path: Path,
    out_dir: Path,
    run_lean: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Certify a parameterized kernel spec via RoofLean's universal Lean theorems."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    kind = spec["kernel"]
    cert_file = out_dir / f"{kind}_Cert.lean"
    _, summary = emit_kernel_certificate(spec, cert_file)

    result: dict[str, Any] = {
        "spec_path": str(spec_path),
        "cert_path": str(cert_file),
        "summary": summary,
        "lean_checked": False,
        "lean_output": "",
        "verdict": "EMITTED",
    }
    if run_lean:
        ok, lean_out = _run_lake_lean(cert_file, repo_root=repo_root)
        result["lean_checked"] = True
        result["lean_output"] = lean_out
        result["verdict"] = "PROVED" if ok else "ERROR"
    return result


def lower_ptx(
    ptx_path: Path,
    out_dir: Path,
    run_lean: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Lower PTX instructions into a Lean `SimtProg` module and type-check it."""
    cert_file = out_dir / f"{ptx_path.stem}_simt.lean"
    prog, cert_path = emit_lowered_lean(ptx_path, cert_file)
    result: dict[str, Any] = {
        "source_path": str(ptx_path),
        "kernel_name": prog.kernel_name,
        "r32": prog.r32,
        "r64": prog.r64,
        "rp": prog.rp,
        "instr_count": len(prog.instrs),
        "ops": [ins.op for ins in prog.instrs],
        "cert_path": str(cert_path),
        "lean_checked": False,
        "lean_output": "",
        "verdict": "EMITTED",
    }
    if run_lean:
        ok, lean_out = _run_lake_lean(cert_path, repo_root=repo_root)
        result["lean_checked"] = True
        result["lean_output"] = lean_out
        result["verdict"] = "PROVED" if ok else "ERROR"
    return result


def verify_opt(
    before_ptx: Path,
    after_ptx: Path,
    out_dir: Path,
    run_lean: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify differential constant-factor optimization between two PTX programs."""
    result = verify_diff_opt(before_ptx, after_ptx, out_dir)
    result["lean_checked"] = False
    result["lean_output"] = ""
    if result["verdict"] == "FAIL" or result["cert_path"] is None:
        return result
    if run_lean:
        ok, lean_out = _run_lake_lean(Path(result["cert_path"]), repo_root=repo_root)
        result["lean_checked"] = True
        result["lean_output"] = lean_out
        result["verdict"] = "PROVED" if ok else "ERROR"
    return result


def verify_amdgpu(
    asm_path: Path,
    out_dir: Path,
    run_lean: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify an LLVM AMDGPU CDNA3 .s file for scoreboard safety, zero spills, and occupancy."""
    ir = parse_amdgpu_asm(asm_path)
    result: dict[str, Any] = {
        "source_path": str(asm_path),
        "kernel_name": ir.kernel_name,
        "target_arch": ir.target_arch,
        "num_vgpr": ir.num_vgpr,
        "num_agpr": ir.num_agpr,
        "num_sgpr": ir.num_sgpr,
        "lds_bytes": ir.lds_bytes,
        "scratch_bytes": ir.scratch_bytes,
        "waves_per_simd": ir.waves_per_simd,
        "instr_count": len(ir.instrs),
        "issues": [
            {"line": iss.line, "severity": iss.severity, "code": iss.code, "message": iss.message}
            for iss in ir.issues
        ],
        "cert_path": None,
        "lean_checked": False,
        "lean_output": "",
        "verdict": "FAIL" if ir.has_failures() else "PASS",
    }
    if ir.has_failures():
        result["verdict"] = "FAIL"
        return result

    cert_file = out_dir / f"{ir.kernel_name}_AMDGPU_Cert.lean"
    emit_amdgpu_cert_lean(ir, cert_file)
    result["cert_path"] = str(cert_file)
    if run_lean:
        ok, lean_out = _run_lake_lean(cert_file, repo_root=repo_root)
        result["lean_checked"] = True
        result["lean_output"] = lean_out
        result["verdict"] = "PROVED" if ok else "ERROR"
    else:
        result["verdict"] = "CHECKED_STATIC_ONLY"
    return result


def verify_amdgpu_opt(
    before_s: Path,
    after_s: Path,
    out_dir: Path,
    divisor: int | None = None,
    run_lean: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify differential CDNA3 assembly optimizations (`dwordx4` or `fastDiv32`)."""
    result = verify_amdgpu_diff_opt(before_s, after_s, out_dir, divisor=divisor)
    result["lean_checked"] = False
    result["lean_output"] = ""
    if result["verdict"] == "FAIL" or result["cert_path"] is None:
        return result
    if run_lean:
        ok, lean_out = _run_lake_lean(Path(result["cert_path"]), repo_root=repo_root)
        result["lean_checked"] = True
        result["lean_output"] = lean_out
        result["verdict"] = "PROVED" if ok else "ERROR"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rooflean", description="RoofLean GPU kernel verifier CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ptx = sub.add_parser("verify-ptx", help="Analyze Hopper SM90 PTX and machine-check Lean certificate")
    p_ptx.add_argument("ptx_file", type=Path)
    p_ptx.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_ptx.add_argument("--json", action="store_true")
    p_ptx.add_argument("--no-lean", action="store_true")

    p_cert = sub.add_parser("certify-kernel", help="Certify kernel complexity spec in Lean 4")
    p_cert.add_argument("spec_json", type=Path)
    p_cert.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_cert.add_argument("--json", action="store_true")
    p_cert.add_argument("--no-lean", action="store_true")

    p_lower = sub.add_parser("lower-ptx", help="Lower PTX instructions to RoofLean SimtProg and check in Lean")
    p_lower.add_argument("ptx_file", type=Path)
    p_lower.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_lower.add_argument("--json", action="store_true")
    p_lower.add_argument("--no-lean", action="store_true")

    p_opt = sub.add_parser("verify-opt", help="Verify differential constant-factor optimization between two PTX files")
    p_opt.add_argument("before_ptx", type=Path)
    p_opt.add_argument("after_ptx", type=Path)
    p_opt.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_opt.add_argument("--json", action="store_true")
    p_opt.add_argument("--no-lean", action="store_true")

    p_amd = sub.add_parser("verify-amdgpu", help="Verify AMD CDNA3 (gfx942) assembly scoreboard, spills, and occupancy")
    p_amd.add_argument("asm_file", type=Path)
    p_amd.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_amd.add_argument("--json", action="store_true")
    p_amd.add_argument("--no-lean", action="store_true")

    p_amd_opt = sub.add_parser("verify-amdgpu-opt", help="Verify differential CDNA3 assembly opt (dwordx4 or fastDiv32)")
    p_amd_opt.add_argument("before_s", type=Path)
    p_amd_opt.add_argument("after_s", type=Path)
    p_amd_opt.add_argument("--divisor", type=int, default=None)
    p_amd_opt.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_amd_opt.add_argument("--json", action="store_true")
    p_amd_opt.add_argument("--no-lean", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "verify-ptx":
        res = verify_ptx(args.ptx_file, args.out, run_lean=not args.no_lean)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[rooflean] {res['verdict']}: {res['kernel_name']} ({res['target_sm']})")
            print(
                f"  stages={res['stages']}, shared_bytes={res['shared_bytes']}, "
                f"expect_tx={res['expect_tx_bytes']}, tma={res['tma_bytes']}, "
                f"xor_swizzle={res['uses_xor_swizzle']}"
            )
            for iss in res["issues"]:
                print(f"  [{iss['severity']}] {args.ptx_file}:{iss['line']} {iss['code']}: {iss['message']}")
            if res["cert_path"]:
                print(f"  lean_cert={res['cert_path']} (checked={res['lean_checked']})")
            if res["lean_output"]:
                print(f"  lean_output: {res['lean_output']}")
        if res["verdict"] in ("PROVED", "CHECKED_STATIC_ONLY"):
            return 0
        return 1 if res["verdict"] == "FAIL" else 2

    if args.cmd == "certify-kernel":
        try:
            res = certify_kernel(args.spec_json, args.out, run_lean=not args.no_lean)
        except Exception as exc:
            if args.json:
                print(json.dumps({"verdict": "ERROR", "error": str(exc)}, indent=2))
            else:
                print(f"[rooflean] ERROR: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            s = res["summary"]
            print(f"[rooflean] {res['verdict']}: {s['kernel']}")
            print(f"  certified_bounds={json.dumps(s)}")
            print(f"  lean_cert={res['cert_path']} (checked={res['lean_checked']})")
            if res["lean_output"]:
                print(f"  lean_output: {res['lean_output']}")
        return 0 if res["verdict"] in ("PROVED", "EMITTED") else 2

    if args.cmd == "lower-ptx":
        res = lower_ptx(args.ptx_file, args.out, run_lean=not args.no_lean)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[rooflean] {res['verdict']}: {res['kernel_name']} ({res['instr_count']} SimtInstr)")
            print(f"  ops={res['ops']}")
            print(f"  lean_cert={res['cert_path']} (checked={res['lean_checked']})")
            if res["lean_output"]:
                print(f"  lean_output: {res['lean_output']}")
        return 0 if res["verdict"] in ("PROVED", "EMITTED") else 2

    if args.cmd == "verify-opt":
        res = verify_opt(args.before_ptx, args.after_ptx, args.out, run_lean=not args.no_lean)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[rooflean] {res['verdict']}: {res['opt_kind'] or 'unknown'} -> {res['reason']}")
            if res["cert_path"]:
                print(f"  lean_cert={res['cert_path']} (checked={res['lean_checked']})")
            if res["lean_output"]:
                print(f"  lean_output: {res['lean_output']}")
        if res["verdict"] in ("PROVED", "EMITTED"):
            return 0
        return 1 if res["verdict"] == "FAIL" else 2

    if args.cmd == "verify-amdgpu":
        res = verify_amdgpu(args.asm_file, args.out, run_lean=not args.no_lean)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[rooflean] {res['verdict']}: {res['kernel_name']} ({res['target_arch']})")
            print(
                f"  vgpr={res['num_vgpr']}, agpr={res['num_agpr']}, sgpr={res['num_sgpr']}, "
                f"waves/simd={res['waves_per_simd']}, lds={res['lds_bytes']}B, "
                f"scratch={res['scratch_bytes']}B, instrs={res['instr_count']}"
            )
            for iss in res["issues"]:
                print(f"  [{iss['severity']}] {args.asm_file}:{iss['line']} {iss['code']}: {iss['message']}")
            if res["cert_path"]:
                print(f"  lean_cert={res['cert_path']} (checked={res['lean_checked']})")
            if res["lean_output"]:
                print(f"  lean_output: {res['lean_output']}")
        if res["verdict"] in ("PROVED", "CHECKED_STATIC_ONLY"):
            return 0
        return 1 if res["verdict"] == "FAIL" else 2

    if args.cmd == "verify-amdgpu-opt":
        res = verify_amdgpu_opt(
            args.before_s,
            args.after_s,
            args.out,
            divisor=args.divisor,
            run_lean=not args.no_lean,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[rooflean] {res['verdict']}: {res['opt_kind'] or 'unknown'} -> {res['reason']}")
            if res["cert_path"]:
                print(f"  lean_cert={res['cert_path']} (checked={res['lean_checked']})")
            if res["lean_output"]:
                print(f"  lean_output: {res['lean_output']}")
        if res["verdict"] in ("PROVED", "EMITTED"):
            return 0
        return 1 if res["verdict"] == "FAIL" else 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
