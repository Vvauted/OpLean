"""Run an exported OpLean LLM plan on the GPU host (gfx1100, Windows PyTorch-ROCm, HIP ctypes).

Prepared, not yet run (GPU host offline). On the host:
  python gpu_run.py PLAN_DIR [--dump-every]
PLAN_DIR (from `model.py ... --export DIR`) holds plan.json, arena.bin (initial arena image incl. weights
and the one-hot token matrix) and co/*.co. Writes logits.bin (fp32 [Tp, Vp]) and, with --dump-every,
arena_<i>.bin after every launch (for per-launch V3 comparison against the spec backend).
Kernarg layout = HKernelKernargMatches: tensor pointers at 8*i, u32 parameters at 8*#tensors + 4*j.
"""
import sys, os, json, struct, time
import ctypes
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from hip_min import Hip  # copy of ~/frontier/litmus/remote/hip_min.py


def main():
    d = sys.argv[1]; dump = '--dump-every' in sys.argv
    plan = json.load(open(os.path.join(d, 'plan.json')))
    img = np.fromfile(os.path.join(d, 'arena.bin'), dtype=np.uint8)
    hip = Hip()
    dev = torch.from_numpy(img.copy()).to('cuda')
    base = dev.data_ptr()
    fns = {}
    for k, meta in plan['kernels'].items():
        fns[k] = hip.load(os.path.join(d, 'co', k + '.co'), k)
    torch.cuda.synchronize(); t0 = time.time()
    for i, ln in enumerate(plan['launches']):
        meta = plan['kernels'][ln['k']]
        ka = bytearray(meta['kernarg_bytes'])
        for j, p in enumerate(ln['ptrs']):
            struct.pack_into('<Q', ka, 8 * j, base + p)
        nt = len(ln['ptrs'])
        for j, u in enumerate(ln['u32']):
            struct.pack_into('<I', ka, 8 * nt + 4 * j, u & 0xFFFFFFFF)
        hip.launch(fns[ln['k']], (ln['grid'][0], ln['grid'][1], 1), tuple(meta['block']), bytes(ka))
        if dump:
            hip.sync()
            dev.cpu().numpy().tofile(os.path.join(d, f'arena_{i}.bin'))
    hip.sync(); dt = time.time() - t0
    out = dev.cpu().numpy()
    lo, n = plan['logits']
    out[lo:lo + n].tofile(os.path.join(d, 'logits.bin'))
    print(f'{len(plan["launches"])} launches in {dt * 1e3:.2f} ms')


if __name__ == '__main__':
    main()
