"""Llama prefill on OpLean-verified kernels: weights layout, launch plan, executors.

Backends:
  spec : bit-exact specification (lane kernels: interpreter of the verified Lean ASTs, lanesem.py;
         GEMM: wmmaBlockDotBv, the RHS of multiWaveWmmaGemm128FastRdna3_inflight_refines_hbm_bv)
  emu  : the independent emulator ~/audit2/emu running the emitted .co files (V1 check)
  hip  : the GPU (gpu_run.py; host offline)

Usage:
  python -I model.py 260k [--gen N] [--backend spec|emu] [--check-emu]
  python -I model.py smol [--gen N] [--prompt "..."]
"""
import sys, os, json, struct, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lanesem  # noqa: E402
from f32ops import f2u  # noqa: E402

F32 = np.float32
DL = os.environ.get("OPLEAN_LLM_DL", os.path.expanduser("~/expansion/llm/dl"))
CO = os.environ.get("OPLEAN_LLM_CO", os.path.expanduser("~/expansion/llm/co"))
GEMM = 'multi_wave_wmma_gemm128_fast_rdna3'
C7FFF, SEL = 0x7FFF, 0x07060302


def ceil_to(x, m):
    return (x + m - 1) // m * m


def bf16_rne(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF) >> 16).astype(np.uint16)


def fbits(x):
    return int(np.array(x, dtype=np.float32).view(np.uint32))


# ----------------------------------------------------------------------------- models
def load_260k():
    raw = open(os.path.join(DL, 's260k', 'stories260K.bin'), 'rb').read()
    dim, hid, L, H, KV, V, S = struct.unpack('<7i', raw[:28])
    shared = V > 0; V = abs(V)
    a = np.frombuffer(raw[28:], dtype=np.float32); hs = dim // H; kvd = KV * hs; o = 0

    def take(*shape):
        nonlocal o
        n = int(np.prod(shape)); r = a[o:o + n].reshape(shape); o += n; return r
    w = dict(emb=take(V, dim), ra=take(L, dim), wq=take(L, dim, dim), wk=take(L, kvd, dim),
             wv=take(L, kvd, dim), wo=take(L, dim, dim), rf=take(L, dim), w1=take(L, hid, dim),
             w2=take(L, dim, hid), w3=take(L, hid, dim), rfin=take(dim))
    take(S * hs // 2); take(S * hs // 2)
    w['cls'] = w['emb'] if shared else take(V, dim)
    cfg = dict(D=dim, F=hid, L=L, H=H, KV=KV, V=V, hd=hs, eps=1e-5, theta=10000.0)
    W = dict(E=w['emb'], gfin=w['rfin'], layers=[])
    for l in range(L):
        W['layers'].append(dict(ga=w['ra'][l], gm=w['rf'][l], wq=w['wq'][l], wk=w['wk'][l], wv=w['wv'][l],
                                wo=w['wo'][l], wg=w['w1'][l], wu=w['w3'][l], wd=w['w2'][l]))
    return cfg, W


def load_tok260k(V):
    raw = open(os.path.join(DL, 's260k', 'tok512.bin'), 'rb').read(); o = 4; toks = []
    for _ in range(V):
        o += 4; n = struct.unpack('<i', raw[o:o + 4])[0]; o += 4
        toks.append(raw[o:o + n].decode('utf-8', 'replace')); o += n
    return toks


def load_smol():
    d = os.path.join(DL, 'smol2')
    c = json.load(open(os.path.join(d, 'config.json')))
    raw = open(os.path.join(d, 'model.safetensors'), 'rb').read()
    n = struct.unpack('<Q', raw[:8])[0]; hdr = json.loads(raw[8:8 + n]); base = 8 + n; t = {}
    for k, v in hdr.items():
        if k == '__metadata__':
            continue
        a, b = v['data_offsets']
        u = np.frombuffer(raw[base + a:base + b], dtype=np.uint16).astype(np.uint32) << 16
        t[k] = u.view(np.float32).reshape(v['shape'])
    D, H, KV = c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads']
    hd = D // H
    cfg = dict(D=D, F=c['intermediate_size'], L=c['num_hidden_layers'], H=H, KV=KV,
               V=c['vocab_size'], hd=hd, eps=c['rms_norm_eps'], theta=c['rope_theta'])

    def il(w, nh):  # inverse of HF permute: rotate_half pairs (j, j+hd/2) -> interleaved (2j, 2j+1)
        d1, d2 = w.shape
        return w.reshape(nh, 2, d1 // nh // 2, d2).transpose(0, 2, 1, 3).reshape(d1, d2)
    W = dict(E=t['model.embed_tokens.weight'], gfin=t['model.norm.weight'], layers=[])
    for i in range(cfg['L']):
        p = f'model.layers.{i}.'
        W['layers'].append(dict(
            ga=t[p + 'input_layernorm.weight'], gm=t[p + 'post_attention_layernorm.weight'],
            wq=il(t[p + 'self_attn.q_proj.weight'], H), wk=il(t[p + 'self_attn.k_proj.weight'], KV),
            wv=t[p + 'self_attn.v_proj.weight'], wo=t[p + 'self_attn.o_proj.weight'],
            wg=t[p + 'mlp.gate_proj.weight'], wu=t[p + 'mlp.up_proj.weight'], wd=t[p + 'mlp.down_proj.weight']))
    return cfg, W


# ----------------------------------------------------------------------------- arena + plan
class Arena:
    def __init__(self):
        self.bufs = {}; self.size = 0; self.mem = None

    def alloc(self, name, nbytes):
        off = ceil_to(self.size, 256)
        self.bufs[name] = (off, int(nbytes)); self.size = off + int(nbytes)
        return off

    def finalize(self):
        self.mem = np.zeros(ceil_to(self.size, 4) // 4, dtype=np.uint32)

    def off(self, name):
        return self.bufs[name][0]

    def put(self, name, arr):
        off, n = self.bufs[name]
        b = np.ascontiguousarray(arr).view(np.uint8).ravel()
        assert b.size <= n, (name, b.size, n)
        self.mem.view(np.uint8)[off:off + b.size] = b

    def get(self, name, dtype, shape):
        off, n = self.bufs[name]
        cnt = int(np.prod(shape))
        return self.mem.view(np.uint8)[off:off + cnt * np.dtype(dtype).itemsize].view(dtype).reshape(shape)


def pad2(a, r, c):
    out = np.zeros((r, c), dtype=np.float32); out[:a.shape[0], :a.shape[1]] = a; return out


class Plan:
    """Buffers and the launch list of one prefill of `T` tokens (padded to Tp)."""

    def __init__(self, cfg, W, Tp):
        c = cfg; self.cfg = c; self.Tp = Tp
        D, H, KV, hd, F, V, L = c['D'], c['H'], c['KV'], c['hd'], c['F'], c['V'], c['L']
        assert hd <= 64 and H % KV == 0
        self.Dp = Dp = ceil_to(D, 128); self.Fp = Fp = ceil_to(F, 128); self.Vp = Vp = ceil_to(V, 128)
        self.Hp = Hp = ceil_to(H, 2); self.KVp = KVp = ceil_to(KV, 2); G = H // KV
        A = self.ar = Arena(); bf, f4 = 2, 4
        # weights
        A.alloc('E', Vp * Dp * bf); A.alloc('ET', Dp * Vp * bf); A.alloc('gfin', Dp * f4)
        A.alloc('CS', Tp * 64 * f4)
        for l in range(L):
            for nm, n in [('ga', Dp * f4), ('gm', Dp * f4), ('wq', Hp * 64 * Dp * bf), ('wk', KVp * 64 * Dp * bf),
                          ('wv', KVp * 128 * Dp * bf), ('wo', Dp * Hp * 64 * bf), ('wg', Fp * Dp * bf),
                          ('wu', Fp * Dp * bf), ('wd', Dp * Fp * bf)]:
                A.alloc(f'{nm}{l}', n)
        # activations
        for nm, n in [('onehot', Tp * Vp * bf), ('xA', Tp * Dp * f4), ('xB', Tp * Dp * f4), ('zero', Tp * Dp * f4),
                      ('xn', Tp * Dp * bf), ('Q', Tp * Hp * 64 * f4), ('Kb', Tp * KVp * 64 * f4),
                      ('VT', KVp * 128 * Tp * f4), ('Qh', Hp * Tp * 64 * bf), ('Kh', KVp * Tp * 64 * bf),
                      ('VTh', KVp * 128 * Tp * bf), ('S', H * Tp * Tp * f4), ('P', H * Tp * Tp * bf),
                      ('O', H * Tp * 128 * f4), ('Ob', Tp * Hp * 64 * bf), ('o', Tp * Dp * f4),
                      ('a', Tp * Fp * f4), ('u', Tp * Fp * f4), ('act', Tp * Fp * bf), ('d', Tp * Dp * f4),
                      ('xnf', Tp * Dp * bf), ('logits', Tp * Vp * f4)]:
            A.alloc(nm, n)
        A.finalize()
        # weight upload (bf16 RNE for GEMM operands; gains fp32)
        E = pad2(W['E'], Vp, Dp)
        A.put('E', bf16_rne(E)); A.put('ET', bf16_rne(E.T.copy())); A.put('gfin', pad2(W['gfin'][None], 1, Dp))
        inv = 1.0 / c['theta'] ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
        ang = np.arange(Tp, dtype=np.float64)[:, None] * inv[None, :]
        cs = np.zeros((Tp, 32, 2), dtype=np.float32); cs[:, :, 0] = 1.0
        cs[:, :hd // 2, 0] = np.cos(ang); cs[:, :hd // 2, 1] = np.sin(ang)
        A.put('CS', cs)
        for l, w in enumerate(W['layers']):
            A.put(f'ga{l}', pad2(w['ga'][None], 1, Dp)); A.put(f'gm{l}', pad2(w['gm'][None], 1, Dp))
            wq = np.zeros((Hp * 64, Dp), np.float32); wk = np.zeros((KVp * 64, Dp), np.float32)
            wv = np.zeros((KVp * 128, Dp), np.float32); wo = np.zeros((Dp, Hp * 64), np.float32)
            for h in range(H):
                wq[h * 64:h * 64 + hd, :D] = w['wq'][h * hd:(h + 1) * hd]
                wo[:D, h * 64:h * 64 + hd] = w['wo'][:, h * hd:(h + 1) * hd]
            for g in range(KV):
                wk[g * 64:g * 64 + hd, :D] = w['wk'][g * hd:(g + 1) * hd]
                wv[g * 128:g * 128 + hd, :D] = w['wv'][g * hd:(g + 1) * hd]
            A.put(f'wq{l}', bf16_rne(wq)); A.put(f'wk{l}', bf16_rne(wk)); A.put(f'wv{l}', bf16_rne(wv))
            A.put(f'wo{l}', bf16_rne(wo))
            A.put(f'wg{l}', bf16_rne(pad2(w['wg'], Fp, Dp))); A.put(f'wu{l}', bf16_rne(pad2(w['wu'], Fp, Dp)))
            A.put(f'wd{l}', bf16_rne(pad2(w['wd'], Dp, Fp)))
        # launches
        self.launches = []
        o = A.off
        Lg = self.launches

        def gemm(a, b, cc, lda, N, K, grid, aoff=0, boff=0, coff=0):
            assert K % 32 == 0 and N % 128 == 0 and grid[0] * 128 <= N
            Lg.append(dict(kind='gemm', k=GEMM, grid=grid, ptrs=[o(a) + aoff, o(b) + boff, o(cc) + coff],
                           u32=[lda, N, K // 32 - 1], out=cc))

        def lane(k, grid, bufs, u32, out):
            Lg.append(dict(kind='lane', k=k, grid=grid, ptrs=[o(b) + off for b, off in bufs], u32=u32, out=out))
        Cn = Dp // 64; Cs = Tp // 64
        norm_k = f'res_rmsnorm_bf16_c{Cn}_rdna3'; sm_k = f'causal_softmax_bf16_c{Cs}_rdna3'
        nconst = [fbits(1.0 / D), fbits(c['eps']), 0x5F375A87, 0x3F000000, 0x3FC00000, 0xFFFFFFFF, C7FFF, SEL]

        def norm(h, r, g, hout, xn):
            lane(norm_k, (1, Tp), [(h, 0), (r, 0), (g, 0), (hout, 0), (xn, 0)], [Dp, Dp // 2] + nconst, [hout, xn])
        gemm('onehot', 'ET', 'xA', Vp, Dp, Vp, (Dp // 128, Tp // 128))
        cur, nxt, r = 'xA', 'xB', 'zero'
        scale = fbits(np.log2(np.e) / np.sqrt(hd))
        for l in range(L):
            norm(cur, r, f'ga{l}', nxt, 'xn'); cur, nxt = nxt, cur
            gemm('xn', f'wq{l}', 'Q', Dp, Hp * 64, Dp, (Hp * 64 // 128, Tp // 128))
            gemm('xn', f'wk{l}', 'Kb', Dp, KVp * 64, Dp, (KVp * 64 // 128, Tp // 128))
            gemm(f'wv{l}', 'xn', 'VT', Dp, Tp, Dp, (Tp // 128, KVp))
            lane('rope_bf16_rdna3', (H, Tp), [('Q', 0), ('CS', 0), ('Qh', 0)], [64, Hp * 64, 64, Tp * 32, 32, C7FFF, SEL], ['Qh'])
            lane('rope_bf16_rdna3', (KV, Tp), [('Kb', 0), ('CS', 0), ('Kh', 0)], [64, KVp * 64, 64, Tp * 32, 32, C7FFF, SEL], ['Kh'])
            lane('pack_bf16_rdna3', (Tp // 64, KVp * 128), [('VT', 0), ('VTh', 0)], [64, Tp, 32, Tp // 2, C7FFF, SEL], ['VTh'])
            for h in range(H):
                g = h // G
                gemm('Qh', 'Kh', 'S', 64, Tp, 64, (Tp // 128, Tp // 128), aoff=h * Tp * 64 * 2, boff=g * Tp * 64 * 2,
                     coff=h * Tp * Tp * 4)
            lane(sm_k, (H, Tp), [('S', 0), ('P', 0)],
                 [Tp, Tp // 2, scale, 0xFF800000, 0xFFFFFFFF, C7FFF, SEL, 0, Tp * Tp, Tp * Tp // 2], ['P'])
            for h in range(H):
                g = h // G
                gemm('P', 'VTh', 'O', Tp, 128, Tp, (1, Tp // 128), aoff=h * Tp * Tp * 2, boff=g * 128 * Tp * 2,
                     coff=h * Tp * 128 * 4)
            lane('pack_bf16_rdna3', (H, Tp), [('O', 0), ('Ob', 0)], [Tp * 128, 128, 32, Hp * 32, C7FFF, SEL], ['Ob'])
            gemm('Ob', f'wo{l}', 'o', Hp * 64, Dp, Hp * 64, (Dp // 128, Tp // 128))
            norm(cur, 'o', f'gm{l}', nxt, 'xn'); cur, nxt = nxt, cur
            gemm('xn', f'wg{l}', 'a', Dp, Fp, Dp, (Fp // 128, Tp // 128))
            gemm('xn', f'wu{l}', 'u', Dp, Fp, Dp, (Fp // 128, Tp // 128))
            lane('swiglu_bf16_rdna3', (Fp // 64, Tp), [('a', 0), ('u', 0), ('act', 0)],
                 [64, Fp, 32, Fp // 2, fbits(-np.log2(np.e)), 0x3F800000, C7FFF, SEL], ['act'])
            gemm('act', f'wd{l}', 'd', Fp, Dp, Fp, (Dp // 128, Tp // 128))
            r = 'd'
        norm(cur, r, 'gfin', nxt, 'xnf')
        gemm('xnf', 'E', 'logits', Dp, Vp, Dp, (Vp // 128, Tp // 128))

    def set_tokens(self, toks):
        oh = np.zeros((self.Tp, self.Vp), dtype=np.uint16)
        oh[np.arange(len(toks)), toks] = 0x3F80
        self.ar.put('onehot', oh)

    def logits(self, T):
        return self.ar.get('logits', np.float32, (self.Tp, self.Vp))[:T, :self.cfg['V']].copy()


# ----------------------------------------------------------------------------- executors
def gemm_spec(mem, ptrs, u32, grid):
    """wmmaBlockDotBv: C[r,c] = sequential fp32 fold over k < 32(KH+1) of bf16 A[r,k]·B[c,k]."""
    pA, pB, pC = ptrs; lda, N, KH = u32; K = 32 * (KH + 1); X, Y = grid
    m16 = mem.view(np.uint16)
    M, Nc = 128 * Y, 128 * X
    Araw = m16[pA // 2 + np.arange(M)[:, None] * lda + np.arange(K)[None, :]]
    nz = Araw != 0
    if np.all(nz.sum(1) <= 1) and np.all(Araw[nz] == 0x3F80):
        # one-hot rows (embedding): the sequential fold adds only signed zeros besides the single
        # 1.0 * B[c, k] term, so it equals that term exactly (+0 for an all-zero row)
        tok = np.where(nz.any(1), nz.argmax(1), -1)
        ib = pB // 2 + np.arange(Nc)[None, :] * lda + np.maximum(tok, 0)[:, None]
        val = (m16[ib].astype(np.uint32) << 16).view(np.float32)
        acc = np.where(tok[:, None] >= 0, val + np.float32(0), np.float32(0)).astype(np.float32)
        ic = pC // 4 + np.arange(M)[:, None] * N + np.arange(Nc)[None, :]
        mem[ic] = acc.view(np.uint32)
        return
    ia = pA // 2 + np.arange(M)[:, None] * lda + np.arange(K)[None, :]
    ib = pB // 2 + np.arange(Nc)[:, None] * lda + np.arange(K)[None, :]
    Am = (m16[ia].astype(np.uint32) << 16).view(np.float32)
    Bm = (m16[ib].astype(np.uint32) << 16).view(np.float32)
    acc = np.zeros((M, Nc), dtype=np.float32)
    with np.errstate(all='ignore'):
        for k in range(K):
            acc += Am[:, k:k + 1] * Bm[None, :, k]
    ic = pC // 4 + np.arange(M)[:, None] * N + np.arange(Nc)[None, :]
    mem[ic] = acc.view(np.uint32)


class EmuBackend:
    def __init__(self):
        sys.path.insert(0, os.path.expanduser('~/audit2/emu'))
        import emu
        self.emu = emu; self.kern = {}

    def k(self, name):
        if name not in self.kern:
            self.kern[name] = self.emu.load_kernel(os.path.join(CO, name + '.co'))
        return self.kern[name]

    def run(self, plan, ln):
        kern = self.k(ln['k']); ar = plan.ar
        args = sorted(kern.args, key=lambda a: a['.offset'])
        pargs = [a for a in args if a['.value_kind'] == 'global_buffer']
        sargs = [a for a in args if a['.value_kind'] == 'by_value']
        bufs, spans = {}, {}
        for a, p in zip(pargs, ln['ptrs']):
            # buffer = from pointer to the end of the arena allocation that contains it
            name = next(n for n, (off, sz) in ar.bufs.items() if off <= p < off + sz)
            off, sz = ar.bufs[name]
            bufs[a['.name']] = ar.mem.view(np.uint8)[p:off + sz].copy()
            spans[a['.name']] = (p, off + sz, a.get('.actual_access', 'read_write') != 'read_only')
        scal = {a['.name']: int(v) for a, v in zip(sargs, ln['u32'])}
        out, errs, stats = self.emu.dispatch(kern, (ln['grid'][0], ln['grid'][1], 1), bufs, scal)
        for nm, (p, e, wr) in spans.items():
            if wr:
                ar.mem.view(np.uint8)[p:e] = out[nm]
        return errs, stats


def run_launch(plan, ln, backend=None):
    if backend is not None:
        return backend.run(plan, ln)
    if ln['kind'] == 'gemm':
        gemm_spec(plan.ar.mem, ln['ptrs'], ln['u32'], ln['grid'])
    else:
        lanesem.run(ln['k'], plan.ar.mem, ln['ptrs'], ln['u32'], ln['grid'])
    return [], {}


def prefill(plan, toks, backend=None, check=None, log=None):
    plan.set_tokens(toks)
    for i, ln in enumerate(plan.launches):
        if check is not None:   # V1: run emulator and spec on the same input, compare outputs
            before = plan.ar.mem.copy()
            errs, _ = run_launch(plan, ln, check)
            emu_mem = plan.ar.mem.copy(); plan.ar.mem[:] = before
            run_launch(plan, ln, None)
            nd = int(np.count_nonzero(emu_mem != plan.ar.mem))
            if log is not None:
                log.append(dict(i=i, k=ln['k'], grid=ln['grid'], diff_words=nd, emu_errors=len(errs)))
            if nd or errs:
                print(f'  launch {i} {ln["k"]} grid={ln["grid"]}: {nd} differing words, {len(errs)} emu errors',
                      flush=True)
        else:
            run_launch(plan, ln, backend)
    return plan.logits(len(toks))


def export_plan(plan, toks, d):
    """Write plan.json + arena.bin + co/ for gpu_run.py (V3/V4 on the GPU host)."""
    import shutil
    os.makedirs(os.path.join(d, 'co'), exist_ok=True)
    plan.set_tokens(toks)
    plan.ar.mem.tofile(os.path.join(d, 'arena.bin'))
    kern = {}
    for ln in plan.launches:
        k = ln['k']
        if k not in kern:
            nt, nu = len(ln['ptrs']), len(ln['u32'])
            kern[k] = dict(kernarg_bytes=max(8, ceil_to(8 * nt + 4 * nu, 8)),
                           block=[256, 1, 1] if ln['kind'] == 'gemm' else [32, 1, 1])
            shutil.copy(os.path.join(CO, k + '.co'), os.path.join(d, 'co', k + '.co'))
    lo, n = plan.ar.bufs['logits']
    json.dump(dict(kernels=kern, launches=[dict(k=l['k'], grid=list(l['grid']), ptrs=l['ptrs'], u32=l['u32'])
                                           for l in plan.launches],
                   logits=[lo, n], Tp=plan.Tp, Vp=plan.Vp, T=len(toks)), open(os.path.join(d, 'plan.json'), 'w'))


# ----------------------------------------------------------------------------- references
def ref64_260k(cfg, W, toks):
    D, H, KV, hd = cfg['D'], cfg['H'], cfg['KV'], cfg['hd']; G = H // KV; T = len(toks)
    inv = 1.0 / 10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    ang = np.arange(T)[:, None] * inv[None, :]; cos, sin = np.cos(ang), np.sin(ang)

    def rope(x, nh):
        x = x.reshape(T, nh, hd // 2, 2); x0, x1 = x[..., 0], x[..., 1]; c, s = cos[:, None], sin[:, None]
        return np.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).reshape(T, nh * hd)

    def rms(x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
    x = W['E'][toks].astype(np.float64); mask = np.triu(np.full((T, T), -np.inf), 1)
    for w in W['layers']:
        w = {k: v.astype(np.float64) for k, v in w.items()}
        xb = rms(x, w['ga']); q = rope(xb @ w['wq'].T, H); k = rope(xb @ w['wk'].T, KV); v = xb @ w['wv'].T
        out = np.zeros((T, D))
        for h in range(H):
            g = h // G
            s = q[:, h * hd:(h + 1) * hd] @ k[:, g * hd:(g + 1) * hd].T / np.sqrt(hd) + mask
            p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
            out[:, h * hd:(h + 1) * hd] = p @ v[:, g * hd:(g + 1) * hd]
        x = x + out @ w['wo'].T
        xb = rms(x, w['gm']); a = xb @ w['wg'].T
        x = x + ((a / (1 + np.exp(-a))) * (xb @ w['wu'].T)) @ w['wd'].T
    return rms(x, W['gfin'].astype(np.float64)) @ W['E'].astype(np.float64).T


def compare(Lm, R):
    dd = Lm - R
    lq = Lm - Lm.max(-1, keepdims=True); lq -= np.log(np.exp(lq).sum(-1, keepdims=True))
    lr = R - R.max(-1, keepdims=True); lr -= np.log(np.exp(lr).sum(-1, keepdims=True))
    return dict(maxabs=float(np.abs(dd).max()), relL2=float(np.linalg.norm(dd) / np.linalg.norm(R)),
                top1=float(np.mean(np.argmax(Lm, -1) == np.argmax(R, -1))),
                kl=float(np.mean((np.exp(lr) * (lr - lq)).sum(-1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['260k', 'smol'])
    ap.add_argument('--gen', type=int, default=16)
    ap.add_argument('--backend', default='spec', choices=['spec', 'emu'])
    ap.add_argument('--check-emu', action='store_true')
    ap.add_argument('--prompt', default='The theory of relativity says that')
    ap.add_argument('--out', default=None)
    ap.add_argument('--export', default=None)
    a = ap.parse_args()
    rep = dict(model=a.model, backend=a.backend)
    if a.model == '260k':
        cfg, W = load_260k()
        vocab = load_tok260k(cfg['V'])
        prompt = [1]
        Tp = ceil_to(len(prompt) + a.gen, 128)
    else:
        cfg, W = load_smol()
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.path.join(DL, 'smol2'))
        prompt = tok(a.prompt)['input_ids']
        Tp = ceil_to(len(prompt) + a.gen, 128)
    t0 = time.time(); plan = Plan(cfg, W, Tp); rep['plan_s'] = time.time() - t0
    rep['launches'] = len(plan.launches); rep['Tp'] = Tp
    rep['launch_kinds'] = {}
    for ln in plan.launches:
        rep['launch_kinds'][ln['k']] = rep['launch_kinds'].get(ln['k'], 0) + 1
    print(f'plan: Tp={Tp}, {len(plan.launches)} launches, arena {plan.ar.size / 2**20:.1f} MiB', flush=True)
    backend = EmuBackend() if a.backend == 'emu' else None
    if a.export:
        export_plan(plan, np.array(prompt), a.export); print('exported', a.export); return
    seq = list(prompt)
    t0 = time.time()
    for i in range(a.gen):
        lg = prefill(plan, np.array(seq), backend)
        seq.append(int(np.argmax(lg[-1])))
        print(f'  token {i}: {seq[-1]}  ({time.time() - t0:.1f}s)', flush=True)
    rep['gen_s'] = time.time() - t0
    rep['tokens'] = seq
    if a.model == '260k':
        text = ''.join(vocab[t] for t in seq[1:])
        R = ref64_260k(cfg, W, np.array(seq))
        refseq = list(prompt)
        for i in range(a.gen):
            refseq.append(int(np.argmax(ref64_260k(cfg, W, np.array(refseq))[-1])))
        rep['ref_tokens'] = refseq
        rep['greedy_identical'] = (refseq == seq)
    else:
        text = tok.decode(seq)
        import torch
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(os.path.join(DL, 'smol2'), torch_dtype=torch.float32).eval()
        with torch.no_grad():
            refseq = model.generate(torch.tensor([prompt]), max_new_tokens=a.gen, do_sample=False)[0].tolist()
            R = model(torch.tensor([seq])).logits[0].double().numpy()
        rep['ref_tokens'] = refseq; rep['ref_text'] = tok.decode(refseq)
        rep['greedy_identical'] = (refseq == seq)
        rep['first_divergence'] = next((i for i, (x, y) in enumerate(zip(seq, refseq)) if x != y), None)
    rep['text'] = text
    lg = prefill(plan, np.array(seq), backend).astype(np.float64)
    rep['teacher_forced'] = compare(lg, R)
    if a.check_emu:
        log = []
        prefill(plan, np.array(seq), None, check=EmuBackend(), log=log)
        rep['v1'] = dict(launches=len(log), mismatched=sum(1 for x in log if x['diff_words']),
                         emu_errors=sum(x['emu_errors'] for x in log), detail=log)
    print(json.dumps({k: v for k, v in rep.items() if k != 'v1'}, indent=1))
    if 'v1' in rep:
        print('V1:', {k: v for k, v in rep['v1'].items() if k != 'detail'})
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
