"""RoofLean command-line interface for SM90 PTX verification and kernel complexity certification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from .amdgpu_cfg import audit_amdgpu_target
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


def audit_amdgpu(
    target_path: Path,
    out_dir: Path,
    run_lean: bool = True,
    check_relax: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Audit an AMD CDNA3 (gfx942) `.co` binary or cyclic `.s` file with CFG & LDS verification."""
    res = audit_amdgpu_target(target_path, out_dir, check_relax=check_relax)
    res["lean_checked"] = False
    res["lean_output"] = ""
    res["lean_elapsed_s"] = 0.0
    res["relaxed_lean_proved"] = False
    if res["verdict"] == "FAIL" or res["cert_path"] is None:
        return res
    if run_lean:
        t0 = time.monotonic()
        ok, lean_out = _run_lake_lean(Path(res["cert_path"]), repo_root=repo_root)
        res["lean_elapsed_s"] = round(time.monotonic() - t0, 3)
        res["lean_checked"] = True
        res["lean_output"] = lean_out
        res["verdict"] = "PROVED" if ok else "ERROR"
        if ok and res.get("relaxed_cert_path"):
            ok_r, out_r = _run_lake_lean(Path(res["relaxed_cert_path"]), repo_root=repo_root)
            res["relaxed_lean_proved"] = ok_r
            if not ok_r and out_r:
                res["lean_output"] = (res["lean_output"] + "\n[relaxed] " + out_r).strip()
    return res


def _render_corpus_markdown(corpus_dir: Path, results: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        f"# RoofLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report",
        "",
        f"- **Corpus directory**: `{corpus_dir}`",
        "- **ISA ground truth**: Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, 1,150 instructions, 32 encodings)",
        "",
        "## Summary Table",
        "",
        "| Kernel File | Decode | Instrs | Blocks (Loops) | ELF Regs (V/A/S) | Used Regs (V/A/S) | Occ (ELF / Used) | Scratch | CFG Proof | Waitcnt Opts | LDS Widths (b32/b64/b128/DMA) | Verdict (Lean s) |",
        "|---|---:|---:|---:|---|---|---|---:|---|---|---|---:|",
    ]
    for r in results:
        name = Path(r["source_path"]).name
        dec = f"{r['decode_rate']*100:.1f}%"
        blks = f"{r['block_count']} ({len(r['loop_headers'])})"
        elf_r = f"{r['num_vgpr']}/{r['num_agpr']}/{r['elf_sgpr']}"
        used_r = f"{r['used_vgprs']}/{r['used_agprs']}/{r['used_sgprs']}"
        occ = f"{r['waves_per_simd']} / {r['waves_per_simd_used']}"
        proof = r["proof_target"] or "NONE"
        n_dead = sum(1 for f in r["waitcnt_findings"] if f["kind"] == "DEAD_WAITCNT")
        n_rel = sum(1 for f in r["waitcnt_findings"] if f["kind"] == "RELAXABLE_WAITCNT")
        wopt = f"{n_dead} dead, {n_rel} relax"
        wc = r["lds_audit"]["width_counts"]
        lds_s = f"{wc['b32']}/{wc['b64']}/{wc['b128']} (DMA:{r['lds_audit']['dma_lds_count']})"
        verd = f"{r['verdict']} ({r['lean_elapsed_s']:.1f}s)" if r["lean_checked"] else r["verdict"]
        lines.append(
            f"| `{name}` | {dec} | {r['instr_count']} | {blks} | {elf_r} | {used_r} | {occ} | "
            f"{r['scratch_bytes']}B | `{proof}` | {wopt} | {lds_s} | `{verd}` |"
        )

    lines.extend(["", "## Detailed Findings per Kernel", ""])
    for r in results:
        name = Path(r["source_path"]).name
        lines.append(f"### `{name}` (`{r['kernel_name']}`)")
        lines.append(
            f"- **Decoded**: {r['instr_count'] - r['undecoded_count']}/{r['instr_count']} ({r['decode_rate']*100:.2f}%), "
            f"blocks={r['block_count']}, loop_headers={r['loop_headers']}, back_edges={r['back_edges']}"
        )
        lines.append(
            f"- **Resources**: ELF `(VGPR={r['num_vgpr']}, AGPR={r['num_agpr']}, SGPR={r['elf_sgpr']})` -> `{r['waves_per_simd']}` waves/SIMD; "
            f"live binary footprint `(VGPR={r['used_vgprs']}, AGPR={r['used_agprs']}, SGPR={r['used_sgprs']})` -> `{r['waves_per_simd_used']}` waves/SIMD potential; "
            f"LDS={r['lds_bytes']}B, scratch={r['scratch_bytes']}B"
        )
        lines.append(
            f"- **Scoreboard Certification**: `{r['verdict']}` (`{r['proof_target'] or 'FAIL'}`), "
            f"reg_hazards={r['reg_hazard_count']}, lds_order_hazards={r['lds_order_hazard_count']}"
        )
        if r["waitcnt_findings"]:
            lines.append(f"- **Dead / Relaxable `s_waitcnt` candidates ({len(r['waitcnt_findings'])})**:")
            for wf in r["waitcnt_findings"][:10]:
                lines.append(
                    f"  - `{wf['kind']}` at block {wf['block']} `{wf['loc']}`: "
                    f"`{wf['original']}` -> `{wf['suggested']}` (in-flight vm={wf['vm_depth']}, lgkm={wf['lgkm_depth']})"
                )
            if len(r["waitcnt_findings"]) > 10:
                lines.append(f"  - ... and {len(r['waitcnt_findings']) - 10} more candidate(s)")
        else:
            lines.append("- **Dead / Relaxable `s_waitcnt` candidates**: 0")
        if r["lds_bytes"] == 65536 and r["waves_per_simd_used"] > r["waves_per_simd"]:
            lines.append(
                "- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), "
                "which allows ELF metadata to reserve full 512 vector regs despite lower live register usage."
            )
        if r["lds_order_hazards"] and r["cfg_reg_safe"] and not r["cfg_safe"]:
            first_lds = r["lds_order_hazards"][0]
            lines.append(
                f"- **Note on `CfgRegSafe` vs `CfgSafe`**: ping-pong DMA/LDS overlap (`{first_lds['code']}` at `{first_lds['loc']}`); "
                "register RAW/WAW safety (`CfgRegSafe`) holds unconditionally across all blocks and loop back-edges."
            )
        if not r["cfg_reg_safe"]:
            lines.append(
                "- **Diagnostic Note**: Flagged hazards stem from path-insensitive joins across spin-poll / split-buffer conditional branches "
                "(e.g. merged `vmcnt` queues from asymmetric predecessor branches) requiring path-sensitive scalar predicates to refine."
            )
        if r["issues"]:
            lines.append("- **Static / Hazard Issues**:")
            for iss in r["issues"][:8]:
                lines.append(f"  - `{iss['code']}` ({iss.get('loc', '?')}): {iss['message']}")
        lines.append("")
    return "\n".join(lines)


def scan_amdgpu_corpus(
    corpus_dir: Path,
    out_dir: Path,
    report_path: Path | None = None,
    run_lean: bool = True,
    check_relax: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Scan all `.co` and `.s` kernels in `corpus_dir` and optionally write a Markdown report."""
    targets = sorted(
        [p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in (".co", ".s")],
        key=lambda p: p.name,
    )
    results = [
        audit_amdgpu(t, out_dir, run_lean=run_lean, check_relax=check_relax, repo_root=repo_root)
        for t in targets
    ]
    report_md = _render_corpus_markdown(corpus_dir, results)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")
    return {
        "corpus_dir": str(corpus_dir),
        "kernel_count": len(results),
        "proved_count": sum(1 for r in results if r["verdict"] == "PROVED"),
        "failed_count": sum(1 for r in results if r["verdict"] in ("FAIL", "ERROR")),
        "report_path": str(report_path) if report_path else None,
        "results": results,
    }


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


def audit_amdgpu(
    target_path: Path,
    out_dir: Path,
    run_lean: bool = True,
    check_relax: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Audit an AMD CDNA3 (gfx942) `.co` binary or cyclic `.s` file with CFG & LDS verification."""
    res = audit_amdgpu_target(target_path, out_dir, check_relax=check_relax)
    res["lean_checked"] = False
    res["lean_output"] = ""
    res["lean_elapsed_s"] = 0.0
    res["relaxed_lean_proved"] = False
    if res["verdict"] == "FAIL" or res["cert_path"] is None:
        return res
    if run_lean:
        t0 = time.monotonic()
        ok, lean_out = _run_lake_lean(Path(res["cert_path"]), repo_root=repo_root)
        res["lean_elapsed_s"] = round(time.monotonic() - t0, 3)
        res["lean_checked"] = True
        res["lean_output"] = lean_out
        res["verdict"] = "PROVED" if ok else "ERROR"
        if ok and res.get("relaxed_cert_path"):
            ok_r, out_r = _run_lake_lean(Path(res["relaxed_cert_path"]), repo_root=repo_root)
            res["relaxed_lean_proved"] = ok_r
            if not ok_r and out_r:
                res["lean_output"] = (res["lean_output"] + "\n[relaxed] " + out_r).strip()
    return res


def _render_corpus_markdown(corpus_dir: Path, results: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        f"# RoofLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report",
        "",
        f"- **Corpus directory**: `{corpus_dir}`",
        "- **ISA ground truth**: Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, 1,150 instructions, 32 encodings)",
        "",
        "## Summary Table",
        "",
        "| Kernel File | Decode | Instrs | Blocks (Loops) | ELF Regs (V/A/S) | Used Regs (V/A/S) | Occ (ELF / Used) | Scratch | CFG Proof | Waitcnt Opts | LDS Widths (b32/b64/b128/DMA) | Verdict (Lean s) |",
        "|---|---:|---:|---:|---|---|---|---:|---|---|---|---:|",
    ]
    for r in results:
        name = Path(r["source_path"]).name
        dec = f"{r['decode_rate']*100:.1f}%"
        blks = f"{r['block_count']} ({len(r['loop_headers'])})"
        elf_r = f"{r['num_vgpr']}/{r['num_agpr']}/{r['elf_sgpr']}"
        used_r = f"{r['used_vgprs']}/{r['used_agprs']}/{r['used_sgprs']}"
        occ = f"{r['waves_per_simd']} / {r['waves_per_simd_used']}"
        proof = r["proof_target"] or "NONE"
        n_dead = sum(1 for f in r["waitcnt_findings"] if f["kind"] == "DEAD_WAITCNT")
        n_rel = sum(1 for f in r["waitcnt_findings"] if f["kind"] == "RELAXABLE_WAITCNT")
        wopt = f"{n_dead} dead, {n_rel} relax"
        wc = r["lds_audit"]["width_counts"]
        lds_s = f"{wc['b32']}/{wc['b64']}/{wc['b128']} (DMA:{r['lds_audit']['dma_lds_count']})"
        verd = f"{r['verdict']} ({r['lean_elapsed_s']:.1f}s)" if r["lean_checked"] else r["verdict"]
        lines.append(
            f"| `{name}` | {dec} | {r['instr_count']} | {blks} | {elf_r} | {used_r} | {occ} | "
            f"{r['scratch_bytes']}B | `{proof}` | {wopt} | {lds_s} | `{verd}` |"
        )

    lines.extend(["", "## Detailed Findings per Kernel", ""])
    for r in results:
        name = Path(r["source_path"]).name
        lines.append(f"### `{name}` (`{r['kernel_name']}`)")
        lines.append(
            f"- **Decoded**: {r['instr_count'] - r['undecoded_count']}/{r['instr_count']} ({r['decode_rate']*100:.2f}%), "
            f"blocks={r['block_count']}, loop_headers={r['loop_headers']}, back_edges={r['back_edges']}"
        )
        lines.append(
            f"- **Resources**: ELF `(VGPR={r['num_vgpr']}, AGPR={r['num_agpr']}, SGPR={r['elf_sgpr']})` -> `{r['waves_per_simd']}` waves/SIMD; "
            f"live binary footprint `(VGPR={r['used_vgprs']}, AGPR={r['used_agprs']}, SGPR={r['used_sgprs']})` -> `{r['waves_per_simd_used']}` waves/SIMD potential; "
            f"LDS={r['lds_bytes']}B, scratch={r['scratch_bytes']}B"
        )
        lines.append(
            f"- **Scoreboard Certification**: `{r['verdict']}` (`{r['proof_target'] or 'FAIL'}`), "
            f"reg_hazards={r['reg_hazard_count']}, lds_order_hazards={r['lds_order_hazard_count']}"
        )
        if r["waitcnt_findings"]:
            lines.append(f"- **Dead / Relaxable `s_waitcnt` candidates ({len(r['waitcnt_findings'])})**:")
            for wf in r["waitcnt_findings"][:10]:
                lines.append(
                    f"  - `{wf['kind']}` at block {wf['block']} `{wf['loc']}`: "
                    f"`{wf['original']}` -> `{wf['suggested']}` (in-flight vm={wf['vm_depth']}, lgkm={wf['lgkm_depth']})"
                )
            if len(r["waitcnt_findings"]) > 10:
                lines.append(f"  - ... and {len(r['waitcnt_findings']) - 10} more candidate(s)")
        else:
            lines.append("- **Dead / Relaxable `s_waitcnt` candidates**: 0")
        if r["lds_bytes"] == 65536 and r["waves_per_simd_used"] > r["waves_per_simd"]:
            lines.append(
                "- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), "
                "which allows ELF metadata to reserve full 512 vector regs despite lower live register usage."
            )
        if r["lds_order_hazards"] and r["cfg_reg_safe"] and not r["cfg_safe"]:
            first_lds = r["lds_order_hazards"][0]
            lines.append(
                f"- **Note on `CfgRegSafe` vs `CfgSafe`**: ping-pong DMA/LDS overlap (`{first_lds['code']}` at `{first_lds['loc']}`); "
                "register RAW/WAW safety (`CfgRegSafe`) holds unconditionally across all blocks and loop back-edges."
            )
        if not r["cfg_reg_safe"]:
            lines.append(
                "- **Diagnostic Note**: Flagged hazards stem from path-insensitive joins across spin-poll / split-buffer conditional branches "
                "(e.g. merged `vmcnt` queues from asymmetric predecessor branches) requiring path-sensitive scalar predicates to refine."
            )
        if r["issues"]:
            lines.append("- **Static / Hazard Issues**:")
            for iss in r["issues"][:8]:
                lines.append(f"  - `{iss['code']}` ({iss.get('loc', '?')}): {iss['message']}")
        lines.append("")
    return "\n".join(lines)


def scan_amdgpu_corpus(
    corpus_dir: Path,
    out_dir: Path,
    report_path: Path | None = None,
    run_lean: bool = True,
    check_relax: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Scan all `.co` and `.s` kernels in `corpus_dir` and optionally write a Markdown report."""
    targets = sorted(
        [p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in (".co", ".s")],
        key=lambda p: p.name,
    )
    results = [
        audit_amdgpu(t, out_dir, run_lean=run_lean, check_relax=check_relax, repo_root=repo_root)
        for t in targets
    ]
    report_md = _render_corpus_markdown(corpus_dir, results)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")
    return {
        "corpus_dir": str(corpus_dir),
        "kernel_count": len(results),
        "proved_count": sum(1 for r in results if r["verdict"] == "PROVED"),
        "failed_count": sum(1 for r in results if r["verdict"] in ("FAIL", "ERROR")),
        "report_path": str(report_path) if report_path else None,
        "results": results,
    }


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

    p_audit = sub.add_parser("audit-amdgpu", help="Audit a real CDNA3 .co binary or cyclic .s kernel")
    p_audit.add_argument("target_file", type=Path)
    p_audit.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_audit.add_argument("--json", action="store_true")
    p_audit.add_argument("--no-lean", action="store_true")
    p_audit.add_argument("--check-relax", action="store_true")

    p_scan = sub.add_parser("scan-amdgpu-corpus", help="Batch-audit a directory of AMDGPU .co/.s kernels")
    p_scan.add_argument("corpus_dir", type=Path)
    p_scan.add_argument("--out", type=Path, default=Path("/tmp/rooflean_out"))
    p_scan.add_argument("--report", type=Path, default=None)
    p_scan.add_argument("--json", action="store_true")
    p_scan.add_argument("--no-lean", action="store_true")
    p_scan.add_argument("--check-relax", action="store_true")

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

    if args.cmd == "audit-amdgpu":
        res = audit_amdgpu(
            args.target_file,
            args.out,
            run_lean=not args.no_lean,
            check_relax=args.check_relax,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[rooflean] {res['verdict']}: {res['kernel_name']} ({res['source_kind']}, {res['proof_target'] or 'FAIL'})")
            print(
                f"  decode={res['decode_rate']*100:.2f}%, instrs={res['instr_count']}, blocks={res['block_count']}, "
                f"loops={len(res['loop_headers'])}, waves/simd={res['waves_per_simd']} (used_pot={res['waves_per_simd_used']}), "
                f"lds={res['lds_bytes']}B, scratch={res['scratch_bytes']}B"
            )
            for iss in res["issues"]:
                print(f"  [{iss['code']}] {iss.get('loc', '?')}: {iss['message']}")
            for wf in res["waitcnt_findings"][:6]:
                print(f"  [{wf['kind']}] blk={wf['block']} {wf['loc']}: {wf['original']} -> {wf['suggested']}")
            if res["cert_path"]:
                print(f"  lean_cert={res['cert_path']} (checked={res['lean_checked']}, {res['lean_elapsed_s']}s)")
            if res["lean_output"]:
                print(f"  lean_output: {res['lean_output']}")
        if res["verdict"] in ("PROVED", "EMITTED"):
            return 0
        return 1 if res["verdict"] == "FAIL" else 2

    if args.cmd == "scan-amdgpu-corpus":
        res = scan_amdgpu_corpus(
            args.corpus_dir,
            args.out,
            report_path=args.report,
            run_lean=not args.no_lean,
            check_relax=args.check_relax,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"[rooflean] scanned {res['kernel_count']} kernel(s): "
                f"proved={res['proved_count']}, failed={res['failed_count']}"
            )
            for r in res["results"]:
                print(
                    f"  - {Path(r['source_path']).name}: {r['verdict']} "
                    f"({r['proof_target'] or 'FAIL'}, {r['instr_count']} instrs, {r['block_count']} blks, "
                    f"waitcnt_opts={len(r['waitcnt_findings'])}, {r['lean_elapsed_s']}s)"
                )
            if res["report_path"]:
                print(f"  report={res['report_path']}")
        return 0 if res["failed_count"] == 0 else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
