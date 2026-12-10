#!/usr/bin/env python3
"""
GRPO Training Harness for Proof-Carrying `gpu_program` Superoptimization
(`tools/rl_gpu_program/grpo_train.py`)

Designed for SenseCore CCI multi-GPU containers (Stage A formal + derived-cost curriculum)
and live RX 7900 XT paired micro-racing (Stage B silicon reward via `rl_timer.py`).

Reward shaping:
  - Stage A (always available, zero GPU timing needed):
      R = 1.0 (Lean kernel proof valid, 0 sorry/native_decide)
        + 0.5 * (wavesPerSimd / 16.0)
        + 0.5 * (1.0 if smemExtraReplays == 0 else 0.0)
        + 0.25 * (1.0 if relaxLdsWaits else 0.0)
  - Stage B (when RX 7900 XT `100.119.164.46` is online):
      R = 1.0 + clip(tflops / baseline_tflops, 0.0, 2.5)   (targeting >72.2 TFLOPS vs hipBLASLt)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, List

from oracle_server import verify_llm_gpu_program, verify_schedule_cand


@dataclass
class GrpoTask:
    name: str
    spec_prompt: str
    theorem_name: str
    baseline_kernel: str
    baseline_tflops: float = 72.2


CURRICULUM_TASKS: List[GrpoTask] = [
    GrpoTask(
        name="gemm128_bf16",
        spec_prompt="Synthesize a cooperative BF16->FP32 GEMM tile gpu_program + GpuTriple proof.",
        theorem_name="CandGemm.gemm_total",
        baseline_kernel="multi_wave_wmma_gemm128_fast_rdna3",
        baseline_tflops=72.2,
    ),
    GrpoTask(
        name="flash_attn2_online",
        spec_prompt="Synthesize an online FlashAttention-2 gpu_program using Tile.mma & Tile.reduceRow + GpuTriple proof.",
        theorem_name="CandFa2.fa2_total",
        baseline_kernel="flash_attn2_rdna3",
        baseline_tflops=48.0,
    ),
    GrpoTask(
        name="fused_gemm_reduce",
        spec_prompt="Synthesize a barrier-synchronized fused GEMM + row reduction gpu_program with gpu_buffer_frame.",
        theorem_name="CandFused.fused_total",
        baseline_kernel="multi_wave_wmma_gemm128_fast_rdna3",
        baseline_tflops=72.2,
    ),
    GrpoTask(
        name="swiglu_shared_arena",
        spec_prompt="Synthesize a shared-Arena SwiGLU gpu_program preserving disjoint gate/up slices via gpu_buffer_frame.",
        theorem_name="CandSwiglu.swiglu_total",
        baseline_kernel="swiglu_bf16_rdna3",
        baseline_tflops=10.0,
    ),
]


def compute_stage_a_reward(schedule_res: Dict, proof_res: Dict) -> float:
    if not proof_res.get("ok", False):
        return float(proof_res.get("reward", 0.0))
    r = 1.0
    if schedule_res.get("ok", False):
        r += 0.5 * min(1.0, float(schedule_res.get("wavesPerSimd", 0)) / 16.0)
        if schedule_res.get("smemExtraReplays", 1) == 0:
            r += 0.5
    return round(r, 4)


def run_dry_check() -> None:
    results = []
    for task in CURRICULUM_TASKS:
        sres = verify_schedule_cand(task.baseline_kernel)
        results.append({"task": task.name, "baseline_oracle": sres})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Verify all curriculum baselines via compiled oplean oracle")
    args = ap.parse_args()
    if args.dry_run:
        run_dry_check()
    else:
        print("Use --dry-run locally or launch inside SenseCore CCI GPU container with TRL/verl GRPO backend.")
