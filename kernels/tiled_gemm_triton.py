"""Hopper H100 Triton Tiled GEMM benchmark reconciled with RoofLean certified I/O bounds.

Run on H100 container:
  python3 kernels/tiled_gemm_triton.py --M 2048 --N 2048 --K 2048 --variant all
Profile with Nsight Compute:
  ncu --csv --metrics dram__bytes_read.sum,dram__bytes_write.sum python3 kernels/tiled_gemm_triton.py --variant tiled --iters 1 --warmup 1
"""

from __future__ import annotations

import argparse
import sys


def rooflean_gemm_bounds(M: int, N: int, K: int, B: int, elem_bytes: int = 2) -> dict[str, float]:
    """Compute exact RoofLean certified bounds matching RoofLean.Kernels.TiledGemm."""
    naive_reads = 2 * M * N * K * elem_bytes
    tiled_reads = (M // B) * (N // B) * (K // B) * (2 * B * B) * elem_bytes
    writes = M * N * elem_bytes
    flops = 2 * M * N * K
    return {
        "naive_hbm_read_bytes": float(naive_reads),
        "tiled_hbm_read_bytes": float(tiled_reads),
        "hbm_write_bytes": float(writes),
        "tiled_hbm_total_bytes": float(tiled_reads + writes),
        "flops": float(flops),
        "read_compression_factor": float(B),
        "naive_read_ai": flops / naive_reads,
        "tiled_read_ai": flops / tiled_reads,
    }


def _run_triton(args: argparse.Namespace) -> None:
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def naive_gemm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
    ):
        row = tl.program_id(0)
        col = tl.program_id(1)
        if row >= M or col >= N:
            return
        acc = 0.0
        for k in range(0, K):
            a_val = tl.load(a_ptr + row * stride_am + k * stride_ak).to(tl.float32)
            b_val = tl.load(b_ptr + k * stride_bk + col * stride_bn).to(tl.float32)
            acc += a_val * b_val
        tl.store(c_ptr + row * stride_cm + col * stride_cn, acc.to(tl.float16))

    @triton.jit
    def tiled_gemm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    device = "cuda"
    a = torch.randn((args.M, args.K), device=device, dtype=torch.float16)
    b = torch.randn((args.K, args.N), device=device, dtype=torch.float16)
    c = torch.empty((args.M, args.N), device=device, dtype=torch.float16)
    ref = torch.matmul(a.float(), b.float()).half()

    def bench(name: str, fn) -> None:
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        avg_ms = start.elapsed_time(end) / args.iters
        max_err = (c - ref).abs().max().item()
        tflops = (2.0 * args.M * args.N * args.K / 1e12) / (avg_ms / 1e3)
        print(f"variant={name:<8} M={args.M} N={args.N} K={args.K} avg_ms={avg_ms:.4f} TFLOPS={tflops:.2f} max_err={max_err:.3e}")

    if args.variant in ("all", "naive"):
        bench(
            "naive",
            lambda: naive_gemm_kernel[(args.M, args.N)](
                a, b, c, args.M, args.N, args.K,
                a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
            ),
        )

    if args.variant in ("all", "tiled"):
        bm, bn, bk = args.block_m, args.block_n, args.block_k
        grid = (triton.cdiv(args.M, bm), triton.cdiv(args.N, bn))
        bench(
            "tiled",
            lambda: tiled_gemm_kernel[grid](
                a, b, c, args.M, args.N, args.K,
                a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            ),
        )

    bounds = rooflean_gemm_bounds(args.M, args.N, args.K, args.block_m, elem_bytes=2)
    print(f"rooflean_certified={bounds}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hopper H100 Triton Tiled GEMM benchmark")
    parser.add_argument("--M", type=int, default=2048)
    parser.add_argument("--N", type=int, default=2048)
    parser.add_argument("--K", type=int, default=2048)
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--variant", choices=["all", "naive", "tiled"], default="all")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--dry-bounds", action="store_true", help="Print RoofLean certified bounds without GPU")
    args = parser.parse_args(argv)

    if args.dry_bounds:
        print(rooflean_gemm_bounds(args.M, args.N, args.K, args.block_m, elem_bytes=2))
        return 0

    try:
        _run_triton(args)
    except ModuleNotFoundError as exc:
        print(f"Missing GPU runtime dependency ({exc}). Run on H100 container or pass --dry-bounds.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
