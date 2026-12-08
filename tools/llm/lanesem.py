"""Vectorized interpreter of OpLean lane-kernel statements (`LStmt.den`, OpLean/Llm/LaneExp.lean).

The statements are exported from Lean (kernels/*.json, scratch/Export.lean), so this interpreter runs
exactly the verified ASTs: per-lane values are uint32 arrays of shape [G, 32] over all workgroups of
the launch grid. Memory is a flat uint32 arena; tensor pointers are byte offsets into it.
"""
import json, os
import numpy as np
from f32ops import valu, MASK

HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def load_kernel(name):
    if name not in _cache:
        with open(os.path.join(HERE, 'kernels', name + '.json')) as f:
            _cache[name] = json.load(f)
    return _cache[name]


def swz_lane(off, l):
    return (((l & (off & 0x1F)) | ((off >> 5) & 0x1F)) ^ ((off >> 10) & 0x1F)) % 32


def run(name, arena, ptrs, u32s, grid, wgs=None):
    """Execute kernel `name` over `grid = (X, Y)` on `arena` (uint32 array, modified in place).
    ptrs: byte offsets per tensor; u32s: list of ints. Workgroups read the arena as it is at
    launch (no cross-workgroup dependences in our plans; asserted by disjoint write sets)."""
    k = load_kernel(name)
    X, Y = grid
    if wgs is None:
        wgx = np.repeat(np.arange(X, dtype=np.uint64), Y).astype(np.uint32)[:, None]
        wgy = np.tile(np.arange(Y, dtype=np.uint64), X).astype(np.uint32)[:, None]
    else:
        wgx = np.array([w[0] for w in wgs], dtype=np.uint32)[:, None]
        wgy = np.array([w[1] for w in wgs], dtype=np.uint32)[:, None]
    G = wgx.shape[0]
    lane = np.arange(32, dtype=np.uint32)[None, :]
    u = [np.uint32(x & 0xFFFFFFFF) for x in u32s]
    ctx = []
    writes = []

    def ev(e):
        tag = e[0]
        if tag == 'var':
            return ctx[e[1]]
        if tag == 'imm':
            return np.full((G, 32), e[1], dtype=np.uint32)
        if tag == 'u32':
            return np.full((G, 32), u[e[1]], dtype=np.uint32)
        if tag == 'lane':
            return np.broadcast_to(lane, (G, 32)).astype(np.uint32)
        if tag == 'wgx':
            return np.broadcast_to(wgx, (G, 32)).astype(np.uint32)
        if tag == 'wgy':
            return np.broadcast_to(wgy, (G, 32)).astype(np.uint32)
        if tag == 'op':
            args = [ev(a) for a in e[2:]]
            zero = np.zeros((G, 32), dtype=np.uint32)
            while len(args) < 3:
                args.append(zero)
            return valu(e[1], args[0], args[1], args[2])
        if tag == 'load':
            a = ev(e[2]).astype(np.uint64)
            byte = (np.uint64(ptrs[e[1]]) + a)
            assert np.all(byte % 4 == 0), 'misaligned load'
            idx = (byte >> np.uint64(2)).astype(np.int64)
            return cur[idx]
        if tag == 'swz':
            v = ev(e[2])
            src = np.array([swz_lane(e[1], l) for l in range(32)])
            return v[:, src]
        raise ValueError(tag)

    cur = arena
    for s in k['stmt']:
        if s[0] == 'bind':
            ctx.append(ev(s[1]))
        else:
            _, t, ae, ve = s
            a = ev(ae).astype(np.uint64)
            v = ev(ve)
            byte = np.uint64(ptrs[t]) + a
            assert np.all(byte % 4 == 0), 'misaligned store'
            idx = (byte >> np.uint64(2)).astype(np.int64).ravel()
            vals = v.ravel()
            # within a wave the lowest lane wins on collisions (bvWriteLanes uses find?)
            # we require collision-free stores across the whole launch
            assert len(np.unique(idx)) == len(idx), 'store collision in ' + name
            # per-workgroup semantics: later loads of the same workgroup see its own stores
            cur[idx] = vals
            writes.append(idx)
    ctx.clear()
    return writes
