"""Bit-exact numpy ports of OpLean's BitVec machine semantics (OpLean/Lang/BitVecMachineSem.lean).

All values are uint32 arrays (bit patterns). f32Add/f32Mul/f32Rcp are IEEE-754 binary32 RNE with the
model's canonical NaN 0x7FC00000; f32Exp2 is the model's integer polynomial (ported verbatim);
fma is the model's current `f32Add (f32Mul a b) c` (two roundings).
"""
import numpy as np

U32 = np.uint32
F32 = np.float32
QNAN = np.uint32(0x7FC00000)
MASK = np.uint64(0xFFFFFFFF)


def u32(x):
    return np.asarray(x).astype(np.uint32)


def _isnan(a):
    return ((a >> 23) & 0xFF == 0xFF) & ((a & 0x7FFFFF) != 0)


def _canon(r, *ins):
    bad = _isnan(r)
    for x in ins:
        bad = bad | _isnan(x)
    return np.where(bad, QNAN, r).astype(np.uint32)


def fadd(a, b):
    a = u32(a); b = u32(b)
    with np.errstate(all='ignore'):
        r = (a.view(F32) + b.view(F32)).astype(F32).view(np.uint32)
    return _canon(r, a, b)


def fmul(a, b):
    a = u32(a); b = u32(b)
    with np.errstate(all='ignore'):
        r = (a.view(F32) * b.view(F32)).astype(F32).view(np.uint32)
    return _canon(r, a, b)


def fsub(a, b):
    return fadd(a, u32(b) ^ np.uint32(0x80000000))


def fma(a, b, c):
    return fadd(fmul(a, b), c)


def frcp(a):
    a = u32(a)
    with np.errstate(all='ignore'):
        r = (F32(1.0) / a.view(F32)).astype(F32).view(np.uint32)
    return _canon(r, a)


def fmax(a, b):
    a = u32(a); b = u32(b)
    na, nb = _isnan(a), _isnan(b)
    sa, sb = (a >> 31) != 0, (b >> 31) != 0
    ma, mb = a & 0x7FFFFFFF, b & 0x7FFFFFFF
    both0 = (ma == 0) & (mb == 0)
    r = np.where(sa != sb, np.where(sa, b, a),
                 np.where(~sa, np.where(ma >= mb, a, b), np.where(ma <= mb, a, b)))
    r = np.where(both0, np.where(sa & sb, np.uint32(0x80000000), np.uint32(0)), r)
    r = np.where(nb, a, r)
    r = np.where(na, np.where(nb, QNAN, b), r)
    return r.astype(np.uint32)


def fexp2(a):
    """Port of f32Exp2 (degree-9 Q30 Horner on the fractional part, exact 2^n on integers)."""
    a = u32(a).astype(np.int64)
    out = np.zeros(a.shape, dtype=np.uint32)
    expb = (a >> 23) & 0xFF
    frac = a & 0x7FFFFF
    isnan = (expb == 0xFF) & (frac != 0)
    isinf = (expb == 0xFF) & (frac == 0)
    sign = (a >> 31) != 0
    zero = (a & 0x7FFFFFFF) == 0
    sig = np.where(expb == 0, frac, frac + (1 << 23))
    ea = np.where(expb == 0, -149, expb - 150)
    k = np.zeros_like(sig)
    nz = sig > 0
    k[nz] = np.floor(np.log2(sig[nz].astype(np.float64))).astype(np.int64)
    # guard exact log2 for powers near boundaries
    k = np.where(nz & ((1 << np.clip(k, 0, 62)) > sig), k - 1, k)
    k = np.where(nz & ((1 << np.clip(k + 1, 0, 62)) <= sig), k + 1, k)
    big = (8 <= ea + k)
    sh_up = np.clip(ea + 24, 0, 40)
    sh_dn = np.clip(-24 - ea, 0, 63)
    mag24 = np.where(-24 <= ea, sig << sh_up, np.where(-24 - ea < 32, sig >> sh_dn, 0))
    x24 = np.where(sign, -mag24, mag24)
    n = np.floor_divide(x24, 1 << 24)
    f24 = x24 - n * (1 << 24)
    acc = np.full(a.shape, 109, dtype=np.int64)
    for cst in (1419, 16377, 165394, 1431680, 10327387, 59597083, 257941248, 744261118, 1073741824):
        acc = cst + ((f24 * acc) >> 24)
    res = acc
    # f32FromDyadic(false, res, n-30) == float32(res * 2^(n-30)) since res < 2^53 (exact in f64)
    with np.errstate(all='ignore'):
        v_poly = np.ldexp(res.astype(np.float64), (n - 30).astype(np.int64)).astype(F32).view(np.uint32)
        v_int = np.ldexp(np.ones(a.shape), n.astype(np.int64)).astype(F32).view(np.uint32)
    gen = np.where(f24 == 0, v_int, v_poly)
    out = gen
    out = np.where(big, np.where(sign, np.uint32(0), np.uint32(0x7F800000)), out)
    out = np.where(zero, np.uint32(0x3F800000), out)
    out = np.where(isinf, np.where(sign, np.uint32(0), np.uint32(0x7F800000)), out)
    out = np.where(isnan, QNAN, out)
    return out.astype(np.uint32)


def vperm(s0, s1, s2):
    s0 = u32(s0).astype(np.int64); s1 = u32(s1).astype(np.int64); s2 = u32(s2).astype(np.int64)

    def byte(sel):
        s = sel & 0xFF
        r = np.zeros(np.broadcast(s0, s1, s).shape, dtype=np.int64)
        r = np.where(s < 4, (s1 >> (8 * np.minimum(s, 3))) & 0xFF, r)
        r = np.where((s >= 4) & (s < 8), (s0 >> (8 * (np.clip(s, 4, 7) - 4))) & 0xFF, r)
        r = np.where(s == 8, np.where(((s1 >> 15) & 1) == 1, 0xFF, 0), r)
        r = np.where(s == 9, np.where(((s1 >> 31) & 1) == 1, 0xFF, 0), r)
        r = np.where(s == 10, np.where(((s0 >> 15) & 1) == 1, 0xFF, 0), r)
        r = np.where(s == 11, np.where(((s0 >> 31) & 1) == 1, 0xFF, 0), r)
        r = np.where(s == 12, 0, r)
        r = np.where(s > 12, 0xFF, r)
        return r
    b0, b1, b2, b3 = byte(s2), byte(s2 >> 8), byte(s2 >> 16), byte(s2 >> 24)
    return (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).astype(np.uint32)


def valu(op, s0, s1, s2):
    """bvEvalValuOp."""
    if op == 'mov':
        return u32(s0)
    if op == 'add':
        return ((u32(s0).astype(np.uint64) + u32(s1)) & MASK).astype(np.uint32)
    if op == 'xor':
        return u32(s0) ^ u32(s1)
    if op == 'and':
        return u32(s0) & u32(s1)
    if op == 'shr':
        return u32(s1) >> (u32(s0) & 31)
    if op == 'shl':
        return ((u32(s1).astype(np.uint64) << (u32(s0) & 31).astype(np.uint64)) & MASK).astype(np.uint32)
    if op == 'mullo':
        return ((u32(s0).astype(np.uint64) * u32(s1)) & MASK).astype(np.uint32)
    if op == 'fma':
        return fma(s0, s1, s2)
    if op == 'exp':
        return fexp2(s0)
    if op == 'perm':
        return vperm(s0, s1, s2)
    if op == 'fadd':
        return fadd(s0, s1)
    if op == 'fsub':
        return fsub(s0, s1)
    if op == 'fmul':
        return fmul(s0, s1)
    if op == 'fmax':
        return fmax(s0, s1)
    if op == 'frcp':
        return frcp(s0)
    raise ValueError(op)


def f2u(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def u2f(x):
    return np.asarray(x, dtype=np.uint32).view(np.float32)


def bf16_rne_bits(x_u32):
    """High half of the kernel's RNE bias (x + 0x7FFF + ((x >> 16) & 1)) mod 2^32."""
    x = u32(x_u32).astype(np.uint64)
    return (((x + 0x7FFF + ((x >> 16) & 1)) & MASK) >> 16).astype(np.uint16)
