"""NumPy replicas of the SM61 (GP102 / Tesla P40) kernel pack, for
test_kernels_sm61.py.

The mathematical contract is the one reference_sm37.py states: each replica
does the FP32 operations of its kernel in the kernel's order — the same
multiplies, adds and fused multiply-adds, rounded the same way, and the same
butterfly reductions across lanes and warps. The rounding helpers below are
the SM37 pack's own (fma/mul/add/rsqrt/mufu from tools/sass-toolchain/
kepler_emu.py, copied here so this pack has no toolchain import): a * b is
exact in float64, the sum is rounded to odd in float64, which then rounds to
FP32 as one rounding — what FFMA does on hardware.

Where the SM61 kernels differ from the SM37/SM70 originals, the difference is
in the tolerance contract of test_kernels_sm61.py, not here: MUFU.RSQ/EX2/RCP
are approximate on Pascal (this pack models them as the float64 function, as
the SM37 emulator does), so rsqrt/swiglu/fused outputs are compared within
1e-5 relative, while the integer-driven paths (embed dequant, matvec, argmax)
are bitwise contracts and the kernels' accumulation order here is the order
the kernels use.
"""
import numpy as np

F32 = np.float32

CANONICAL_NAN = 0x7fffffff


def as_f32(u):
    return np.asarray(u, np.uint32).view(np.float32)


def as_u32(f):
    return np.asarray(f, np.float32).view(np.uint32)


def flush(u):
    """Denormal FP32 (as bits) to zero of the same sign."""
    u = np.asarray(u, np.uint32)
    denormal = (u & 0x7f800000 == 0) & (u & 0x7fffff != 0)
    return np.where(denormal, u & 0x80000000, u).astype(np.uint32)


def canonical(u):
    u = np.asarray(u, np.uint32)
    nan = (u & 0x7f800000 == 0x7f800000) & (u & 0x7fffff != 0)
    return np.where(nan, np.uint32(CANONICAL_NAN), u).astype(np.uint32)


def round_f32(x):
    """float64 values to FP32 bits, rounding to nearest even."""
    with np.errstate(over="ignore", invalid="ignore"):
        return as_u32(np.asarray(x, np.float64).astype(np.float32))


def fma(a, b, c):
    """a * b + c, rounded once, as FFMA. Operands are float32; the product is
    exact in float64 and the sum rounds to odd there, which rounds to FP32 as
    one rounding."""
    with np.errstate(over="ignore", invalid="ignore"):
        a64 = np.asarray(a, np.float32).astype(np.float64)
        b64 = np.asarray(b, np.float32).astype(np.float64)
        c64 = np.asarray(c, np.float32).astype(np.float64)
        p = a64 * b64
        s = p + c64
        bb = s - p
        e = (p - (s - bb)) + (c64 - bb)
        even = (s.view(np.uint64) & np.uint64(1)) == 0
        fix = np.isfinite(s) & (e != 0) & even
        s = np.where(fix, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    return as_f32(round_f32(s))


def mul(a, b):
    return as_f32(round_f32(np.asarray(a, F32).astype(np.float64)
                            * np.asarray(b, F32).astype(np.float64)))


def add(a, b):
    return as_f32(round_f32(np.asarray(a, F32).astype(np.float64)
                            + np.asarray(b, F32).astype(np.float64)))


def rsqrt(x):
    """1 / sqrt(x), correctly rounded. Pascal's MUFU.RSQ is approximate; the
    kernels' rsqrt consumers (k_rmsnorm, the fused kernel's norms) are
    compared within 1e-5 relative, so the correctly-rounded value is the
    contract. It also flushes denormals, which the inputs (a sum times
    inv_dim plus eps) never are."""
    x = np.asarray(x, F32).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return as_f32(round_f32(np.where(x == 0, np.copysign(np.inf, x),
                                         1.0 / np.sqrt(x))))


def mufu(fn, x):
    """MUFU as the float64 function of the input with denormals flushed,
    rounded to FP32, with a denormal result flushed. Pascal's MUFU is
    approximate; its error is inside the 1e-5 relative contract."""
    u = flush(as_u32(x))
    x64 = as_f32(u).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        v = {"EX2": np.exp2, "RCP": lambda t: 1.0 / t,
             "SIN": np.sin, "COS": np.cos}[fn](x64)
    return as_f32(flush(canonical(round_f32(v))))


def fmax(a, b):
    """max.f32: the larger, or the other operand when one is NaN."""
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.maximum(a, b))).astype(F32)


def fmin(a, b):
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.minimum(a, b))).astype(F32)


def butterfly(v, offsets, combine):
    """v[..., 32], one value per lane: v[l] = combine(v[l], v[l ^ off]) for
    each offset in turn, as SHFL.BFLY and an add."""
    lanes = np.arange(32)
    for off in offsets:
        v = combine(v, v[..., lanes ^ off])
    return v


def q8_rows(rng, rows, k):
    """Random Q8_0 rows as the kernels read them: k int8 weights, then one
    FP16 scale for each 32 of them. Returns (bytes [rows, k + k / 16], q, s)."""
    q = rng.integers(-128, 128, (rows, k), dtype=np.int8)
    s = (rng.standard_normal((rows, k // 32)) * 0.02).astype(np.float16)
    data = np.concatenate([q.view(np.uint8), s.view(np.uint8)], axis=1)
    return np.ascontiguousarray(data), q, s


def embed(q, s, token, dim):
    """k_embed_dequant: out[i] = q[token][i] * s[token][i / 32]."""
    w = q[token, :dim].astype(F32)
    sc = s[token, np.arange(dim) // 32].astype(F32)
    return mul(w, sc)


def rmsnorm(x, w, eps, inv_dim, threads=256):
    """k_rmsnorm: thread t sums x[4t..4t+3], then x[4t + 1024..], ... with one
    FMA each; each warp adds its 32 sums in a butterfly, then warp 0 adds the
    8 warp sums the same way."""
    dim = len(x)
    ss = np.zeros(threads, F32)
    for base in range(0, dim, 4 * threads):
        idx = base + 4 * np.arange(threads)
        live = idx < dim
        for j in range(4):
            v = np.where(live, x[np.minimum(idx + j, dim - 1)], F32(0))
            ss = np.where(live, fma(v, v, ss), ss)
    warps = butterfly(ss.reshape(threads // 32, 32), (16, 8, 4, 2, 1), add)[:, 0]
    total = butterfly(warps[np.arange(32) & 7], (4, 2, 1), add)[0]
    r = rsqrt(fma(total, inv_dim, eps))
    return mul(mul(x, r), w)


def matvec_lanes(q, s, x):
    """The per-lane sums of k_matvec_q8_0 before its butterfly: [rows, 32]."""
    rows, k = q.shape
    acc = np.zeros((rows, 32), F32)
    lanes = np.arange(32)
    for p in range(k // 256):
        kk = 256 * p + 8 * lanes[:, None] + np.arange(8)          # [32, 8]
        qv = q[:, kk].astype(F32)                                 # [rows, 32, 8]
        xv = x[kk]                                                # [32, 8]
        a = mul(qv[..., 0], xv[:, 0])
        b = mul(qv[..., 1], xv[:, 1])
        for j in range(2, 8, 2):
            a = fma(qv[..., j], xv[:, j], a)
            b = fma(qv[..., j + 1], xv[:, j + 1], b)
        scale = s[:, 8 * p + (lanes >> 2)].astype(F32)
        acc = fma(add(a, b), scale, acc)
    return acc


def matvec(q, s, x, y_old=None):
    """k_matvec_q8_0: each pass, lane l takes the 8 weights from
    256 * pass + 8 * l; two partial sums, a and b, alternate over the 8
    products, and (a + b) * scale is added to the lane's sum with one FMA
    (matvec_lanes). The warp then adds its 32 sums; add_res adds the old y
    last."""
    y = butterfly(matvec_lanes(q, s, x), (16, 8, 4, 2, 1), add)[:, 0]
    return y if y_old is None else add(y, y_old)


def matvec_4w(q, s, x, y_old=None):
    """k_matvec_q8_0_4w: the row's K weights, in passes of 1024, are split
    between four warps, warp w taking 256 * w .. 256 * w + 255 of each pass;
    each lane's sum is formed as in k_matvec_q8_0. Each warp adds its 32
    sums in a butterfly; the four warp sums are added as (s0 + s1) + (s2 + s3),
    then the old y when add_res is set."""
    rows, k = q.shape
    warps = []
    for w in range(4):
        cols = (np.arange(k).reshape(-1, 4, 256)[:, w, :]).ravel()   # this warp's weights
        lanes = matvec_lanes(q[:, cols], s[:, cols[::32] // 32], x[cols])
        warps.append(butterfly(lanes, (16, 8, 4, 2, 1), add)[:, 0])
    y = add(add(warps[0], warps[1]), add(warps[2], warps[3]))
    return y if y_old is None else add(y, y_old)


    return vals, idxs