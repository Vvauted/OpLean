"""Reconcile RoofLean Lean-certified bounds against H100 Nsight Compute (`ncu`) hardware counters."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


NCU_METRICS = [
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
]


@dataclass
class CertifiedBounds:
    kernel: str
    hbm_read_bytes: float
    hbm_write_bytes: float
    hbm_total_bytes: float
    expected_bank_conflicts: float


def compute_certified_bounds(spec: dict[str, Any]) -> CertifiedBounds:
    kind = spec["kernel"]
    if kind == "transpose":
        M = int(spec["M"])
        N = int(spec["N"])
        eb = int(spec.get("elem_bytes", 4))
        read_b = float(M * N * eb)
        write_b = float(M * N * eb)
        return CertifiedBounds("transpose", read_b, write_b, read_b + write_b, 0.0)
    if kind == "tiled_gemm":
        M = int(spec["M"])
        N = int(spec["N"])
        K = int(spec["K"])
        B = int(spec.get("B", 32))
        eb = int(spec.get("elem_bytes", 2))
        read_b = float((M // B) * (N // B) * (K // B) * (2 * B * B) * eb)
        write_b = float(M * N * eb)
        return CertifiedBounds("tiled_gemm", read_b, write_b, read_b + write_b, 0.0)
    if kind == "flash_attention":
        N = int(spec["N"])
        d = int(spec["d"])
        Br = int(spec.get("Br", 64))
        eb = int(spec.get("elem_bytes", 2))
        Tr = N // Br
        read_b = float((N * d + 2 * Tr * N * d) * eb)
        write_b = float(N * d * eb)
        return CertifiedBounds("flash_attention", read_b, write_b, read_b + write_b, 0.0)
    raise ValueError(f"Unsupported kernel in spec: {kind!r}")


def _parse_numeric(val: str) -> float:
    cleaned = val.strip().replace(",", "")
    if not cleaned:
        return 0.0
    return float(cleaned)


def _scale_unit(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("", "byte", "bytes"):
        return val
    if u in ("kbyte", "kb"):
        return val * 1024.0
    if u in ("mbyte", "mb"):
        return val * 1024.0 * 1024.0
    if u in ("gbyte", "gb"):
        return val * 1024.0 * 1024.0 * 1024.0
    return val


def parse_ncu_csv(csv_text: str) -> dict[str, float]:
    """Parse Nsight Compute `--csv` output into aggregated counter totals."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==PROF==")]
    if not lines:
        raise ValueError("Empty NCU CSV output.")

    header_idx = 0
    for idx, ln in enumerate(lines):
        if "Metric Name" in ln or "dram__bytes_read.sum" in ln:
            header_idx = idx
            break

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    if reader.fieldnames is None:
        raise ValueError("Missing CSV header in NCU output.")

    totals: dict[str, float] = {m: 0.0 for m in NCU_METRICS}
    if "Metric Name" in reader.fieldnames and "Metric Value" in reader.fieldnames:
        for row in reader:
            metric = (row.get("Metric Name") or "").strip()
            if metric in totals:
                val = _parse_numeric(row.get("Metric Value") or "0")
                unit = row.get("Metric Unit") or ""
                totals[metric] += _scale_unit(val, unit)
    else:
        # Wide CSV format: columns correspond directly to metric names.
        for row in reader:
            for m in NCU_METRICS:
                if m in row and row[m] is not None:
                    totals[m] += _parse_numeric(row[m])
    return totals


def reconcile(
    spec: dict[str, Any],
    counters: dict[str, float],
    max_hbm_overhead: float = 1.25,
    min_hbm_ratio: float = 0.85,
) -> dict[str, Any]:
    """Compare RoofLean certified bounds with measured H100 NCU counters."""
    bounds = compute_certified_bounds(spec)
    meas_read = counters.get("dram__bytes_read.sum", 0.0)
    meas_write = counters.get("dram__bytes_write.sum", 0.0)
    meas_total = meas_read + meas_write
    bc_ld = counters.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", 0.0)
    bc_st = counters.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", 0.0)
    meas_bc = bc_ld + bc_st

    checks: list[dict[str, Any]] = []
    passed = True

    bc_ok = meas_bc <= bounds.expected_bank_conflicts
    if not bc_ok:
        passed = False
    checks.append(
        {
            "metric": "smem_bank_conflicts",
            "certified": bounds.expected_bank_conflicts,
            "measured": meas_bc,
            "status": "PASS" if bc_ok else "FAIL",
        }
    )

    ratio = (meas_total / bounds.hbm_total_bytes) if bounds.hbm_total_bytes > 0 else 1.0
    hbm_ok = (min_hbm_ratio <= ratio <= max_hbm_overhead)
    if not hbm_ok:
        passed = False
    checks.append(
        {
            "metric": "hbm_total_bytes",
            "certified": bounds.hbm_total_bytes,
            "measured": meas_total,
            "ratio": ratio,
            "status": "PASS" if hbm_ok else "FAIL",
        }
    )

    return {
        "kernel": bounds.kernel,
        "verdict": "PASS" if passed else "FAIL",
        "certified": {
            "hbm_read_bytes": bounds.hbm_read_bytes,
            "hbm_write_bytes": bounds.hbm_write_bytes,
            "hbm_total_bytes": bounds.hbm_total_bytes,
            "expected_bank_conflicts": bounds.expected_bank_conflicts,
        },
        "measured": {
            "dram_read_bytes": meas_read,
            "dram_write_bytes": meas_write,
            "dram_total_bytes": meas_total,
            "smem_bank_conflicts_ld": bc_ld,
            "smem_bank_conflicts_st": bc_st,
            "smem_bank_conflicts_total": meas_bc,
        },
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reconcile RoofLean certified bounds with H100 NCU counters")
    parser.add_argument("--spec", type=Path, required=True, help="JSON spec describing kernel & dimensions")
    parser.add_argument("--from-csv", type=Path, help="Read pre-captured NCU CSV instead of invoking ncu")
    parser.add_argument("--max-hbm-overhead", type=float, default=1.25)
    parser.add_argument("--min-hbm-ratio", type=float, default=0.85)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Target command after `--` for live ncu")
    args = parser.parse_args(argv)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))

    if args.from_csv:
        csv_text = args.from_csv.read_text(encoding="utf-8")
    else:
        cmd = [c for c in args.target_cmd if c != "--"]
        if not cmd:
            print("Provide --from-csv <file.csv> or `-- <command>` to profile under ncu.", file=sys.stderr)
            return 2
        ncu_cmd = ["ncu", "--csv", "--metrics", ",".join(NCU_METRICS), *cmd]
        proc = subprocess.run(ncu_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stderr or proc.stdout, file=sys.stderr)
            return 2
        csv_text = proc.stdout

    counters = parse_ncu_csv(csv_text)
    report = reconcile(spec, counters, max_hbm_overhead=args.max_hbm_overhead, min_hbm_ratio=args.min_hbm_ratio)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[ncu_reconcile] {report['verdict']}: kernel={report['kernel']}")
        for chk in report["checks"]:
            extra = f" (ratio={chk['ratio']:.3f})" if "ratio" in chk else ""
            print(
                f"  [{chk['status']}] {chk['metric']}: certified={chk['certified']:.0f}, "
                f"measured={chk['measured']:.0f}{extra}"
            )
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
