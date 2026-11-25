"""RoofLean command-line interface for SM90 PTX verification and kernel complexity certification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from .emit_lean import emit_kernel_certificate, emit_ptx_certificate
from .ptx_parser import KernelIR, parse_ptx_file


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

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
