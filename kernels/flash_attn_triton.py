"""Hopper H100 Triton FlashAttention benchmark reconciled with RoofLean I/O separation theorems.

Run on H100 container:
  python3 kernels/flash_attn_triton.py --N 4096 --d 128 --variant all
Profile with Nsight Compute:
  ncu --csv --metrics dram__bytes_read.sum,dram__bytes_write.sum python3 kernels/flash_attn_triton.py --variant flash --iters 1 --warmup 1
"""

from __future__ import annotations

import argparse
import math
import sys


def rooflean_flash_bounds(N: int, d: int, Br: int = 64, elem_bytes: int = 2) -> dict[str, float]:
    """Compute exact RoofLean certified bounds matching RoofLean.Kernels.FlashAttention."""
    Tr = N // Br
    std_reads = (3 * N * d + 2 * N * N) * elem_bytes
    std_writes = (N * d + 2 * N * N) * elem_bytes
    flash_reads = (N * d + 2 * Tr * N * d) * elem_bytes
    flash_writes = (N * d) * elem_bytes
    return {
        "std_hbm_total_bytes": float(std_reads + std_writes),
        "flash_hbm_read_bytes": float(flash_reads),
        "flash_hbm_write_bytes": float(flash_writes),
        "flash_hbm_total_bytes": float(flash_reads + flash_writes),
        "hbm_reduction_ratio": (std_reads + std_writes) / (flash_reads + flash_writes),
        "quadratic_writes_eliminated_bytes": float(2 * N * N * elem_bytes),
    }


def _run_triton(args: argparse.Namespace) -> None:
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def flash_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        stride_qn,
        stride_qd,
        stride_kn,
        stride_kd,
        stride_vn,
        stride_vd,
        stride_on,
        stride_od,
        sm_scale,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        q = tl.load(q_ptr + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd, mask=offs_m[:, None] < N, other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, N, BLOCK_N):
            cur_n = start_n + offs_n
            k = tl.load(k_ptr + cur_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=cur_n[:, None] < N, other=0.0)
            v = tl.load(v_ptr + cur_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=cur_n[:, None] < N, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            qk = tl.where(cur_n[None, :] < N, qk, -float("inf"))
            m_blk = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_blk)
            p = tl.exp(qk - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = alpha * l_i + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        out = acc / l_i[:, None]
        tl.store(o_ptr + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od, out.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < N)

    device = "cuda"
    q = torch.randn((args.N, args.d), device=device, dtype=torch.float16)
    k = torch.randn((args.N, args.d), device=device, dtype=torch.float16)
    v = torch.randn((args.N, args.d), device=device, dtype=torch.float16)
    scale = 1.0 / math.sqrt(args.d)

    def naive_attn():
        scores = torch.matmul(q, k.transpose(0, 1)) * scale
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)

    o_flash = torch.empty_like(q)

    def flash_attn():
        grid = (triton.cdiv(args.N, args.br),)
        flash_fwd_kernel[grid](
            q, k, v, o_flash,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            v.stride(0), v.stride(1),
            o_flash.stride(0), o_flash.stride(1),
            scale, args.N,
            BLOCK_M=args.br, BLOCK_N=args.bc, HEAD_DIM=args.d,
        )
        return o_flash

    ref = naive_attn()

    def bench(name: str, fn) -> None:
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.warmup):
            out = fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            out = fn()
        end.record()
        torch.cuda.synchronize()
        avg_ms = start.elapsed_time(end) / args.iters
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        max_err = (out - ref).abs().max().item()
        print(f"variant={name:<6} N={args.N} d={args.d} avg_ms={avg_ms:.4f} peak_MB={peak_mb:.2f} max_err={max_err:.3e}")

    if args.variant in ("all", "naive"):
        bench("naive", naive_attn)
    if args.variant in ("all", "flash"):
        bench("flash", flash_attn)

    bounds = rooflean_flash_bounds(args.N, args.d, args.br, elem_bytes=2)
    print(f"rooflean_certified={bounds}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hopper H100 Triton FlashAttention benchmark")
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--br", type=int, default=64)
    parser.add_argument("--bc", type=int, default=64)
    parser.add_argument("--variant", choices=["all", "naive", "flash"], default="all")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--dry-bounds", action="store_true", help="Print RoofLean certified bounds without GPU")
    args = parser.parse_args(argv)

    if args.dry_bounds:
        print(rooflean_flash_bounds(args.N, args.d, args.br, elem_bytes=2))
        return 0

    try:
        _run_triton(args)
    except ModuleNotFoundError as exc:
        print(f"Missing GPU runtime dependency ({exc}). Run on H100 container or pass --dry-bounds.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
