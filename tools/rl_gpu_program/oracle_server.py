#!/usr/bin/env python3
"""
Dual-Mode Formal Verifier Oracle for Proof-Carrying `gpu_program` RL
(`tools/rl_gpu_program/oracle_server.py`)

Mode A (~15-30 ms): Invokes compiled `.lake/build/bin/oplean verify-cand` to validate
external `CompileConfig` / `RegAllocPlan` / `CfgSafeR` / `defUseOk` / `inflightCheck`
and emit `.co` with SHA-256 deduplication.

Mode B (~0.5-1.5 s): Typechecks arbitrary LLM-synthesized `(gpu_program, GpuTriple proof)`
Lean modules in Lean 4's kernel (pre-warmed `.olean` cache) with strict bans on `sorry`,
`admit`, `native_decide`, `bv_decide`, and `axiom` declarations.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
OPLEAN_BIN = REPO_ROOT / ".lake" / "build" / "bin" / "oplean"

FORBIDDEN_PATTERNS = [
    re.compile(r"\bsorry\b"),
    re.compile(r"\badmit\b"),
    re.compile(r"\bnative_decide\b"),
    re.compile(r"\bbv_decide\b"),
    re.compile(r"^\s*axiom\b", re.MULTILINE),
    re.compile(r"\bunsafe\b"),
    re.compile(r"\bimplemented_by\b"),
    re.compile(r"\bextern\b"),
]


def verify_schedule_cand(kernel_name: str, emit_co_path: Optional[Path] = None) -> Dict[str, Any]:
    """Mode A: Millisecond compiled `oplean verify-cand` oracle."""
    cmd = [str(OPLEAN_BIN), "verify-cand", kernel_name, "--json"]
    if emit_co_path is not None:
        cmd.extend(["--out", str(emit_co_path)])
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        return {
            "ok": False,
            "mode": "schedule",
            "kernel": kernel_name,
            "wallMs": round(wall_ms, 2),
            "error": proc.stderr.strip() or proc.stdout.strip(),
        }
    data = json.loads(proc.stdout)
    data["mode"] = "schedule"
    data["wallMs"] = round(wall_ms, 2)
    if emit_co_path is not None and emit_co_path.exists():
        data["coSha256"] = hashlib.sha256(emit_co_path.read_bytes()).hexdigest()
    return data


def verify_llm_gpu_program(lean_code: str, theorem_name: str, timeout_s: float = 30.0) -> Dict[str, Any]:
    """Mode B: Kernel-checked Lean 4 verification of an LLM-synthesized `(gpu_program, proof)`."""
    t0 = time.perf_counter()
    for pat in FORBIDDEN_PATTERNS:
        if pat.search(lean_code):
            return {
                "ok": False,
                "mode": "llm_proof",
                "reward": -1.0,
                "error": f"Forbidden token matched: {pat.pattern}",
                "wallMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    wrapper = (
        "import OpLean.Language.Syntax\n"
        "import OpLean.Compiler.Language.Realize\n\n"
        + lean_code
        + f"\n\n#print axioms {theorem_name}\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as tf:
        tf.write(wrapper)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(tmp_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            return {
                "ok": False,
                "mode": "llm_proof",
                "reward": 0.0,
                "error": combined[-2000:],
                "wallMs": round(wall_ms, 2),
            }
        if "sorryAx" in combined or "ofReduceBool" in combined:
            return {
                "ok": False,
                "mode": "llm_proof",
                "reward": -1.0,
                "error": "Prohibited axiom detected in #print axioms output",
                "wallMs": round(wall_ms, 2),
            }
        return {
            "ok": True,
            "mode": "llm_proof",
            "reward": 1.0,
            "axioms": [ln.strip() for ln in combined.splitlines() if "depends on axioms" in ln or "does not depend on any axioms" in ln],
            "wallMs": round(wall_ms, 2),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "mode": "llm_proof",
            "reward": 0.0,
            "error": f"Lean kernel timeout ({timeout_s}s)",
            "wallMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        r1 = verify_schedule_cand("multi_wave_wmma_gemm128_fast_rdna3")
        r2 = verify_schedule_cand("swiglu_bf16_rdna3")
        sample_llm = """
gpu_program DemoLlmCand where
def addOne (b : Buffer .u32) (i : Nat) : GpuM Unit := do
  let x ← Gpu.readBuf b i
  Gpu.writeBuf b i (x + 1#32)

theorem addOne_ok (b : Buffer .u32) (i : Nat) (arr : Array (BitVec 32)) (hi : i < b.len) :
    GpuTriple (fun h => b.Contents h arr) (addOne b i)
      (fun _ h' => ∃ v, arr[i]? = some v ∧ b.Contents h' (arr.set! i (v + 1#32))) := by
  unfold addOne
  refine gpuTriple_bind (R := fun v h => b.Contents h arr ∧ arr[i]? = some v)
    (Gpu.readBuf_spec b i arr hi) (fun v => ?_)
  intro h ⟨hc, hv⟩
  obtain ⟨⟨⟩, h', hr, hc'⟩ := Gpu.writeBuf_spec b i (v + 1#32) arr hi h hc
  exact ⟨(), h', hr, v, hv, hc'⟩
end_gpu_program
"""
        r3 = verify_llm_gpu_program(sample_llm, "DemoLlmCand.addOne_ok")
        print(json.dumps({"gemm128": r1, "swiglu": r2, "llm_proof": r3}, indent=2))
        sys.exit(0 if (r1["ok"] and r2["ok"] and r3["ok"]) else 1)
    print("Usage: oracle_server.py --self-test")
