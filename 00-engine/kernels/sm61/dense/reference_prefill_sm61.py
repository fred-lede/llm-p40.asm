#!/usr/bin/env python3
"""Pure-numpy references for the three SM61 DP4A prefill GEMM kernels.

Mirrors ptx/k_gemm_{q8_0,q4_k,q6_k}_dp4a.ptx op-for-op:
  * X quantization: per row b, per 32-element block, the Q8_1 contract from
    ptx/k_quant_q8_1_vec.ptx (amax serial max |x|; d_x = f32(f16(amax*(1/127)));
    inv = rcp.approx(amax)*127 (0 if amax==0); q = clamp(cvt.rni(v*inv),-127,127)).
    Quantization is per-block serial => deterministic and identical no matter
    which CTA computes it (different m-tiles re-quantize the same X blocks).
  * GEMM: per output (b,m): acc = 0; per chunk/block: acc = fma(xd, tail, acc)
    where tail is the exact integer dot scaled in f32 (tails below).
    Integer dots are exact (< 2^24), so only the f32 tail rounds.
  * add_res semantics (sm70-verified, EMIT_VOLTA_EP_ROW): the kernel READS
    Y[b,m] (which holds the residual), ADDS it onto the dot accumulator in the
    epilogue, and WRITES back (read-modify-write). add_res==0 => plain store.
  * X layout (verified in ptx/k_rmsnorm_batch_outf16.ptx): packed_f16 is
    row-major [B_pad, K], f16 elements, element (b,k) at byte (b*K+k)*2.
  * Y addressing: Y[b,m] at p_Y + (b*ldY_eff + m)*4, ldY_eff = ldY!=0 ? ldY : M.

Deviation from the decode kernels' magic-f32 scaling: the GEMM tails below use
exact f32 mul/sub/add/fma on the integer dot (task allows; simplest correct
approach preferred over bit-exact-vs-decode). The decode-style structure
(integer dot -> scaled contribution) is preserved.
"""

import numpy as np

from reference_q4k_sm61 import (F32, as_f32, as_u32, fma, mul, add, sub, fmax,
                                mufu, s32_wrap, i2f, s8_f32, f16u_to_f32, dp4a,
                                u16_le, _q4k_sc_m_bytes, _q6k_q6_from_ql_qh)

INV127 = as_f32(0x3C010204)          # f32 bits of 1/127
C127 = F32(127.0)


def _f16_round_bits(t):
    """cvt.rn.f16.f32 (RNE) -> raw u16 bits."""
    return int(np.array([np.float16(np.float32(t))], np.float16).view(np.uint16)[0])


def quant_block(vals):
    """Mirror of the kernel phase-1 quantization of one 32-element block.

    vals: 32 f32 values (f16-widened X). Returns (xd, xq, sx):
      xd  = f32(f16(amax * (1/127)))       (f16-rounded scale, widened exactly)
      xq  = list of 32 ints in [-127,127]
      sx  = sum(xq)  (exact integer sum)
    """
    av = [as_f32(as_u32(v) & 0x7FFFFFFF) for v in vals]
    amax = av[0]
    for e in range(1, 32):
        amax = fmax(amax, av[e])
    xd = f16u_to_f32(_f16_round_bits(mul(amax, INV127)))
    inv = mul(mufu("RCP", amax), C127)
    if not (amax > F32(0.0)):
        inv = F32(0.0)
    xq = []
    for v in vals:
        q = int(np.rint(np.float64(mul(v, inv))))
        q = min(max(q, -127), 127)
        xq.append(q)
    return xd, xq, sum(xq)


def _quant_row(X, b, K):
    """Quantize row b of X (packed_f16 bytes) -> list of (xd,xq,sx) per 32-block."""
    blocks = []
    for blk in range(K >> 5):
        vals = [f16u_to_f32(u16_le(X, (b * K + blk * 32 + e) * 2))
                for e in range(32)]
        blocks.append(quant_block(vals))
    return blocks


def ref_gemm_q8_0(W, X, B, M, K, W_row_stride, add_res, ldY, Y_in=None):
    """Reference for k_gemm_q8_0_dp4a (Q8_0: 34B blocks, f16 d + 32 s8 q).

    Per (b,m): acc=0; per 32-block (chunk): dot = sum dp4a((q+128)&0xff, xq)
    over 8 words (U8 weight bytes via the +128 offset trick);
    p = dot - 128*sx; acc = fma(i2f(p), mul(xd, d), acc).
    Epilogue: add_res -> acc = add(acc, Y_in[b,m]) (read-modify-write).
    """
    assert K % 32 == 0
    ldY_eff = ldY if ldY != 0 else M
    qx = [_quant_row(X, b, K) for b in range(B)]
    # per (b,m): accumulate over all 32-blocks (chunk order = ascending),
    # then epilogue (add_res -> RMW onto residual).
    Y = np.zeros((B, ldY_eff), np.float32)
    for b in range(B):
        for m in range(M):
            acc = F32(0.0)
            for blk in range(K >> 5):
                qrow = m * W_row_stride + blk * 34
                d = f16u_to_f32(u16_le(W, qrow))
                xd, xq, sx = qx[b][blk]
                dot = 0
                for wp in range(8):
                    a_bytes = [(int(W[qrow + 2 + 4 * wp + i]) + 128) & 0xFF
                               for i in range(4)]
                    dot = dp4a(a_bytes, xq[4 * wp:4 * wp + 4], dot)
                p = s32_wrap(dot - 128 * sx)
                acc = fma(i2f(p), mul(xd, d), acc)
            if add_res:
                acc = add(acc, F32(Y_in[b, m]))
            Y[b, m] = acc
    return Y


def ref_gemm_q4_k(W, X, B, M, K, W_row_stride, add_res, ldY, Y_in=None):
    """Reference for k_gemm_q4_k_dp4a (Q4_K: 144B superblock).

    Per (b,m): acc=0; per superblock sb (chunk) and subblock j (0..7):
    qs word w (elements 32j+4w..): nibble = high if j odd else low;
    dot = chain dp4a(nibble_bytes, xq[4w:4w+4]);
    A = mul(d, i2f(sc)), B = mul(dmin, i2f(m));
    acc = fma(xd, sub(mul(i2f(dot),A), mul(i2f(sx),B)), acc).
    Epilogue: add_res -> acc = add(acc, Y_in[b,m]) (RMW).
    """
    assert K % 256 == 0
    n_sb = K >> 8
    ldY_eff = ldY if ldY != 0 else M
    qx = [_quant_row(X, b, K) for b in range(B)]
    Y = np.zeros((B, ldY_eff), np.float32)
    for b in range(B):
        for m in range(M):
            acc = F32(0.0)
            for sb in range(n_sb):
                wrow = W[m * W_row_stride + sb * 144:
                          m * W_row_stride + sb * 144 + 144]
                d = f16u_to_f32(u16_le(wrow, 0))
                dmin = f16u_to_f32(u16_le(wrow, 2))
                for j in range(8):
                    blk = sb * 8 + j
                    xd, xq, sx = qx[b][blk]
                    sc, mm = _q4k_sc_m_bytes(wrow, j)
                    A = mul(d, i2f(sc))
                    Bm = mul(dmin, i2f(mm))
                    c = j >> 1
                    half = j & 1
                    dot = 0
                    for wp in range(8):
                        wv = int(wrow[16 + 32 * c + 4 * wp]) | \
                             (int(wrow[16 + 32 * c + 4 * wp + 1]) << 8) | \
                             (int(wrow[16 + 32 * c + 4 * wp + 2]) << 16) | \
                             (int(wrow[16 + 32 * c + 4 * wp + 3]) << 24)
                        nib = (wv >> 4) & 0x0F0F0F0F if half else wv & 0x0F0F0F0F
                        a_bytes = [(nib >> (8 * i)) & 0xFF for i in range(4)]
                        dot = dp4a(a_bytes, xq[4 * wp:4 * wp + 4], dot)
                    C = mul(i2f(dot), A)
                    D = mul(i2f(sx), Bm)
                    E = sub(C, D)
                    acc = fma(xd, E, acc)
            if add_res:
                acc = add(acc, F32(Y_in[b, m]))
            Y[b, m] = acc
    return Y


def ref_gemm_q6_k(W, X, B, M, K, W_row_stride, add_res, ldY, Y_in=None):
    """Reference for k_gemm_q6_k_dp4a (Q6_K: 210B superblock).

    Per (b,m): acc=0; per superblock sb and subblock j (0..7):
    h = j>>2, p1 = j&1, p2 = (j>>1)&1; q6 bytes from ql/qh via
    _q6k_q6_from_ql_qh; dot_lo over elements 32j..32j+15 (scale sc8[2j]),
    dot_hi over 32j+16..32j+31 (scale sc8[2j+1]);
    p_lo = dot_lo - 32*sx_lo, p_hi = dot_hi - 32*sx_hi (U8 q6 = q6u-32 trick);
    A = mul(d, s8_f32(sc8[2j])), B = mul(d, s8_f32(sc8[2j+1]));
    acc = fma(xd, add(mul(i2f(p_lo),A), mul(i2f(p_hi),B)), acc).
    Epilogue: add_res -> acc = add(acc, Y_in[b,m]) (RMW).
    """
    assert K % 256 == 0
    n_sb = K >> 8
    ldY_eff = ldY if ldY != 0 else M
    qx = [_quant_row(X, b, K) for b in range(B)]
    Y = np.zeros((B, ldY_eff), np.float32)
    for b in range(B):
        for m in range(M):
            acc = F32(0.0)
            for sb in range(n_sb):
                base = m * W_row_stride + sb * 210
                d = f16u_to_f32(u16_le(W, base + 208))
                for j in range(8):
                    blk = sb * 8 + j
                    xd, xq, sx = qx[b][blk]
                    sx_lo = sum(xq[:16])
                    sx_hi = sum(xq[16:])
                    A = mul(d, s8_f32(W[base + 192 + 2 * j]))
                    Bm = mul(d, s8_f32(W[base + 192 + 2 * j + 1]))
                    h = j >> 2
                    p1 = j & 1
                    p2 = (j >> 1) & 1
                    dot_lo = 0
                    dot_hi = 0
                    for wp in range(4):
                        a_lo = [_q6k_q6_from_ql_qh(
                                    int(W[base + h * 64 + p1 * 32 + 4 * wp + i]),
                                    int(W[base + 128 + h * 32 + 4 * wp + i]),
                                    p1, p2) for i in range(4)]
                        a_hi = [_q6k_q6_from_ql_qh(
                                    int(W[base + h * 64 + p1 * 32 + 16 + 4 * wp + i]),
                                    int(W[base + 128 + h * 32 + 16 + 4 * wp + i]),
                                    p1, p2) for i in range(4)]
                        dot_lo = dp4a(a_lo, xq[4 * wp:4 * wp + 4], dot_lo)
                        dot_hi = dp4a(a_hi, xq[16 + 4 * wp:16 + 4 * wp + 4],
                                      dot_hi)
                    p_lo = s32_wrap(dot_lo - 32 * sx_lo)
                    p_hi = s32_wrap(dot_hi - 32 * sx_hi)
                    C = mul(i2f(p_lo), A)
                    D = mul(i2f(p_hi), Bm)
                    E = add(C, D)
                    acc = fma(xd, E, acc)
            if add_res:
                acc = add(acc, F32(Y_in[b, m]))
            Y[b, m] = acc
    return Y


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------


def _rand_f16(rng, n, lo=-4.0, hi=4.0):
    v = rng.uniform(lo, hi, n).astype(np.float32)
    return v.astype(np.float16)


def _pack_f16(vals):
    return np.asarray(vals, np.float16).tobytes()


def main():
    rng = np.random.default_rng(0x5161)
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS" if cond else "FAIL"), name)
        ok = ok and cond

    # ---------------- quantization contract sanity ----------------
    z = quant_block([F32(0.0)] * 32)
    check("quant zero block", z[0] == F32(0.0) and z[1] == [0] * 32 and z[2] == 0)
    c = quant_block([F32(2.0)] * 32)
    check("quant constant block q=127", c[1] == [127] * 32)
    # determinism: same block quantized twice -> identical
    v = _rand_f16(rng, 32).astype(np.float32)
    q1 = quant_block(list(v))
    q2 = quant_block(list(v))
    check("quant deterministic", q1 == q2)

    # ---------------- Q8_0 GEMM ----------------
    B, M, K = 8, 128, 64
    n_blk = K // 32
    stride8 = n_blk * 34
    W8 = bytearray()
    for m in range(M):
        for blk in range(n_blk):
            d = _rand_f16(rng, 1, 0.05, 0.5)[0]
            W8 += np.array([d], np.float16).tobytes()
            W8 += rng.integers(-128, 128, 32).astype(np.int8).tobytes()
    W8 = np.frombuffer(bytes(W8), np.uint8)
    X8 = _pack_f16(_rand_f16(rng, B * K))
    qx8 = [_quant_row(np.frombuffer(X8, np.uint8), b, K) for b in range(B)]
    Y8 = ref_gemm_q8_0(W8, X8, B, M, K, stride8, 0, 0)
    # truth: exact dequant, same quantized X
    Yt = np.zeros((B, M), np.float64)
    for b in range(B):
        for m in range(M):
            acc = 0.0
            for blk in range(n_blk):
                d64 = float(f16u_to_f32(u16_le(W8, m * stride8 + blk * 34)))
                xd, xq, _ = qx8[b][blk]
                for e in range(32):
                    q64 = float(np.int8(W8[m * stride8 + blk * 34 + 2 + e]))
                    acc += float(xd) * d64 * q64 * float(xq[e])
            Yt[b, m] = acc
    err = np.max(np.abs(Y8 - Yt))
    scale = np.max(np.abs(Yt)) + 1.0
    check("q8_0 matches f64 truth (rel %.2e)" % (err / scale), err / scale < 1e-5)
    # add_res RMW + ldY
    ldY = 160
    Res = _rand_f16(rng, B * ldY, -1.0, 1.0).astype(np.float32).reshape(B, ldY)
    Y8r = ref_gemm_q8_0(W8, X8, B, M, K, stride8, 1, ldY, Y_in=Res)
    check("q8_0 add_res+ldY shape", Y8r.shape == (B, ldY))
    d_res = np.max(np.abs(Y8r[:, :M] - (Y8[:, :M] + Res[:, :M])))
    check("q8_0 add_res == plain + residual (tol)", d_res < 1e-4 * scale)
    # determinism / re-quantization invariance
    Y8b = ref_gemm_q8_0(W8, X8, B, M, K, stride8, 0, 0)
    check("q8_0 deterministic", np.array_equal(Y8, Y8b))

    # ---------------- Q4_K GEMM ----------------
    B, M, K = 8, 100, 512          # M not multiple of 64
    n_sb = K // 256
    stride4 = n_sb * 144
    W4 = bytearray()
    for m in range(M):
        for sb in range(n_sb):
            d = _rand_f16(rng, 1, 0.02, 0.3)[0]
            dmin = _rand_f16(rng, 1, 0.01, 0.2)[0]
            W4 += np.array([d], np.float16).tobytes()
            W4 += np.array([dmin], np.float16).tobytes()
            # 12 native scale bytes (any bytes are self-consistent: the
            # reference unpacks them with the same _q4k_sc_m_bytes the
            # kernel's wmeta unpack mirrors).
            W4 += rng.integers(0, 256, 12).astype(np.uint8).tobytes()
            W4 += rng.integers(0, 256, 128).astype(np.uint8).tobytes()
    W4 = np.frombuffer(bytes(W4), np.uint8)
    X4 = _pack_f16(_rand_f16(rng, B * K))
    qx4 = [_quant_row(np.frombuffer(X4, np.uint8), b, K) for b in range(B)]
    Y4 = ref_gemm_q4_k(W4, X4, B, M, K, stride4, 0, 0)
    # f64 truth using the native unpack conventions (element-wise dequant)
    Yt = np.zeros((B, M), np.float64)
    for b in range(B):
        for m in range(M):
            acc = 0.0
            for sb in range(n_sb):
                base = m * stride4 + sb * 144
                d64 = float(f16u_to_f32(u16_le(W4, base)))
                dm64 = float(f16u_to_f32(u16_le(W4, base + 2)))
                for j in range(8):
                    sc, mm = _q4k_sc_m_bytes(W4[base:base + 144], j)
                    xd, xq, _ = qx4[b][sb * 8 + j]
                    c = j >> 1
                    half = j & 1
                    for e in range(32):
                        wv = int(W4[base + 16 + 32 * c + e])
                        nib = (wv >> 4) & 0xF if half else wv & 0xF
                        w64 = d64 * sc * nib - dm64 * mm
                        acc += float(xd) * w64 * float(xq[e])
            Yt[b, m] = acc
    err = np.max(np.abs(Y4 - Yt))
    scale = np.max(np.abs(Yt)) + 1.0
    check("q4_k matches f64 truth (rel %.2e)" % (err / scale), err / scale < 1e-5)
    Y4r = ref_gemm_q4_k(W4, X4, B, M, K, stride4, 1, 0,
                        Y_in=_rand_f16(rng, B * M, -1, 1).astype(np.float32).reshape(B, M))
    check("q4_k add_res runs (M%64!=0 shape)", Y4r.shape == (B, M))
    check("q4_k deterministic",
          np.array_equal(Y4, ref_gemm_q4_k(W4, X4, B, M, K, stride4, 0, 0)))

    # ---------------- Q6_K GEMM ----------------
    B, M, K = 8, 128, 512
    stride6 = n_sb * 210
    W6 = bytearray()
    for m in range(M):
        for sb in range(n_sb):
            W6 += rng.integers(0, 256, 128).astype(np.uint8).tobytes()  # ql
            W6 += rng.integers(0, 256, 64).astype(np.uint8).tobytes()   # qh
            W6 += rng.integers(-128, 128, 16).astype(np.int8).tobytes()  # sc8
            d = _rand_f16(rng, 1, 0.02, 0.3)[0]
            W6 += np.array([d], np.float16).tobytes()
    W6 = np.frombuffer(bytes(W6), np.uint8)
    X6 = _pack_f16(_rand_f16(rng, B * K))
    qx6 = [_quant_row(np.frombuffer(X6, np.uint8), b, K) for b in range(B)]
    Y6 = ref_gemm_q6_k(W6, X6, B, M, K, stride6, 0, 0)
    Yt = np.zeros((B, M), np.float64)
    for b in range(B):
        for m in range(M):
            acc = 0.0
            for sb in range(n_sb):
                base = m * stride6 + sb * 210
                d64 = float(f16u_to_f32(u16_le(W6, base + 208)))
                for j in range(8):
                    h = j >> 2
                    p1 = j & 1
                    p2 = (j >> 1) & 1
                    sc_lo = float(np.int8(W6[base + 192 + 2 * j]))
                    sc_hi = float(np.int8(W6[base + 192 + 2 * j + 1]))
                    xd, xq, _ = qx6[b][sb * 8 + j]
                    for e in range(32):
                        q6 = _q6k_q6_from_ql_qh(
                            int(W6[base + h * 64 + p1 * 32 + e]),
                            int(W6[base + 128 + h * 32 + e]), p1, p2) - 32
                        w64 = q6 * (sc_lo if e < 16 else sc_hi) * d64
                        acc += float(xd) * w64 * float(xq[e])
            Yt[b, m] = acc
    err = np.max(np.abs(Y6 - Yt))
    scale = np.max(np.abs(Yt)) + 1.0
    check("q6_k matches f64 truth (rel %.2e)" % (err / scale), err / scale < 1e-5)
    Y6r = ref_gemm_q6_k(W6, X6, B, M, K, stride6, 1, 160,
                        Y_in=_rand_f16(rng, B * 160, -1, 1).astype(np.float32).reshape(B, 160))
    check("q6_k add_res+ldY=160 runs", Y6r.shape == (B, 160))
    check("q6_k deterministic",
          np.array_equal(Y6, ref_gemm_q6_k(W6, X6, B, M, K, stride6, 0, 0)))

    print("ALL OK" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())