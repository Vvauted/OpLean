"""V1 diagnosis for causal_softmax: emulator vs spec on scores whose exp2 underflows into denormals."""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.expanduser("~/audit2/emu"))
import emu, lanesem
from f32ops import f2u, fexp2, fsub, fmul
CO = os.path.join(os.path.dirname(HERE), "co")
k = emu.load_kernel(os.path.join(CO, "causal_softmax_bf16_c2_rdna3.co"))
args = sorted(k.args, key=lambda a: a[".offset"])
p = [a for a in args if a[".value_kind"] == "global_buffer"]; s = [a for a in args if a[".value_kind"] == "by_value"]
rng = np.random.default_rng(0)
T = 128
for spread in [4.0, 40.0, 120.0]:
    S = (rng.standard_normal((T, T)) * spread).astype(np.float32)
    scale = np.float32(1.0)
    u = [T, T // 2, int(f2u(scale)), 0xFF800000, 0xFFFFFFFF, 0x7FFF, 0x07060302, 0, T * T, T * T // 2]
    out, errs, _ = emu.dispatch(k, (1, T, 1), {p[0][".name"]: S, p[1][".name"]: np.zeros((T, T // 2), np.uint32)},
                                {a[".name"]: v for a, v in zip(s, u)})
    E = out[p[1][".name"]].ravel()
    arena = np.zeros(T * T + T * T // 2, dtype=np.uint32)
    arena[:T * T] = S.view(np.uint32).ravel()
    lanesem.run("causal_softmax_bf16_c2_rdna3", arena, [0, 4 * T * T], u, (1, T))
    R = arena[T * T:]
    d = np.nonzero(E != R)[0]
    # bf16 halves that differ: is the spec value a bf16 of a denormal fp32 (exponent field 0)?
    den = 0
    for i in d:
        for sh in (0, 16):
            a, b = (int(E[i]) >> sh) & 0xFFFF, (int(R[i]) >> sh) & 0xFFFF
            if a != b and (((b >> 7) & 0xFF) == 0 or ((a >> 7) & 0xFF) == 0):
                den += 1
    print(f"spread {spread}: emu errors {len(errs)}, differing words {len(d)} of {E.size}, "
          f"differing halves with a denormal operand {den}")
