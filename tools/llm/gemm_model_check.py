"""Which WMMA rounding model does the emulator implement? Random bf16 GEMM tile on the emitted fast GEMM."""
import sys, os, numpy as np
sys.path.insert(0, os.path.expanduser("~/audit2/emu"))
import emu
CO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "co")
k = emu.load_kernel(os.path.join(CO, "multi_wave_wmma_gemm128_fast_rdna3.co"))
args = sorted(k.args, key=lambda a: a[".offset"])
print([(a[".name"], a[".value_kind"]) for a in args])
rng = np.random.default_rng(1)
M = N = 128; K = 128
def bf(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF) >> 16).astype(np.uint16)
A = bf(rng.standard_normal((M, K))); B = bf(rng.standard_normal((N, K)))
Af = (A.astype(np.uint32) << 16).view(np.float32); Bf = (B.astype(np.uint32) << 16).view(np.float32)
p = [a for a in args if a[".value_kind"] == "global_buffer"]; s = [a for a in args if a[".value_kind"] == "by_value"]
bufs = {p[0][".name"]: A, p[1][".name"]: B, p[2][".name"]: np.zeros((M, N), np.float32)}
sc = {s[0][".name"]: K, s[1][".name"]: N, s[2][".name"]: K // 32 - 1}
out, errs, st = emu.dispatch(k, (1, 1, 1), bufs, sc)
C = out[p[2][".name"]]
seq = np.zeros((M, N), np.float32)
for kk in range(K):
    seq += Af[:, kk:kk+1] * Bf[None, :, kk]
blk = np.zeros((M, N), np.float32)
for t in range(K // 16):
    d = Af[:, 16*t:16*t+16].astype(np.float64) @ Bf[:, 16*t:16*t+16].astype(np.float64).T
    blk = (d + blk.astype(np.float64)).astype(np.float32)
print("emu errors", len(errs))
print("emu vs Lean sequential fold (wmmaBlockDotBv): differing", int((C.view(np.uint32) != seq.view(np.uint32)).sum()), "of", M*N,
      "max ulp", int(np.abs(C.view(np.int32).astype(np.int64) - seq.view(np.int32)).max()))
print("emu vs per-16 fused block model: differing", int((C.view(np.uint32) != blk.view(np.uint32)).sum()))
