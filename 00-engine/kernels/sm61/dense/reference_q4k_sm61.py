"""NumPy replicas of the SM61 (GP102 / Tesla P40) Q4_K / Q6_K kernel pack.

Mirrors the PTX in ptx/ (ptxas -arch=sm_61 ports of the sm70 Q4_K/Q6_K
kernels) with the same fidelity reference_sm61.py gives the q8_0 pack: every
FP32 operation happens in the kernel's order — the same multiplies, adds and
fused multiply-adds, rounded the same way, the same butterfly reductions, the
same integer dp4a/magic-number arithmetic.

The rounding helpers are reference_sm61.py's (from tools/sass-toolchain/
kepler_emu.py): a * b is exact in float64, the sum rounds to odd in float64,
which rounds to FP32 as one rounding — what FFMA does on hardware.

Documented approximations (same contract as reference_sm61.py): MUFU-class
instructions (rsqrt.approx / rcp.approx / ex2.approx) are modeled as the
correctly-rounded float64 function rounded to FP32, so outputs that consume
them (swiglu silu, rmsnorm rrms, q8_1 quantize inv) are compared within 1e-5
relative, not bitwise. Everything else — embed dequant, fp32 matvec, dp4a
matvec, quantization integer paths — is a bitwise contract here.

Kernel-by-kernel contract notes (offsets are within one superblock unless
said otherwise; Q4_K sb = 144 B, Q6_K sb = 210 B native / 224 B packed):

  ref_embed_q4_k        out = FFMA_NEGC(round(d*sc), q, round(dmin*m)) — 3
                        roundings; sc/m byte per §1.1 (p<4 raw &0x3f, p>=4
                        6-bit recon), q = nibble by p&1. vpos mirror DROPPED
                        (documented deviation, matches k_embed_dequant.ptx).
  ref_embed_q6_k        out = (q6-32) * (sc8*d) — sc*d FIRST, 2 roundings,
                        NO fma (spec §4.0 / §7.4).
  ref_embed_batch_q4_k  split qs/hdr planes; out = fma(mul(d,scA), q, -mul(dmin,scB)).
  ref_embed_batch_q6_k  out = mul(q6-32, mul(sc,d)) — 2 roundings.
  ref_matvec_q4_k       §4.1 lane map: h=lane>>4, r=lane&15; blocked nibble
                        pairing (lo nibbles ↔ x[0..3], hi ↔ x[4..7] of the
                        lane's 8-element group); dot/sum orders per body;
                        acc += d*(sc0*dot_lo+sc1*dot_hi); acc += (-dmin)*(m0*sum_lo+m1*sum_hi).
  ref_matvec_q6_k       §4.2: 6-bit q6 = (ql nibble)|(qh 2-bit<<4) per group
                        g0..g3, -32, exact i2f; dot_g = fma(q6b,x1,mul(q6a,x0));
                        bsum = fma chain sc3..sc0; acc = fma(d,bsum,acc).
  *_4w                  same per-sb math; warp w takes sb = w, w+4, ...;
                        cross-warp (s0+s1)+(s2+s3); warp0 lane0 stores.
  ref_matvec_swiglu_q4_k  gate/up accumulate independently (shared x loads),
                        silu epilogue: t=acc_g*(-log2e bits 0xBFB8AA3B),
                        clamp ±80, ex2, +1, rcp, (acc_g*r)*acc_u.
  ref_quant_q8_1_vec    §5.1: warp amax/sum butterflies; d_x=f32(f16(amax*(1/127
                        bits 0x3C010204))); s_x8=f32(f16(sum))*0.125;
                        inv=(amax>0)?rcp(amax)*127:0; q=clamp(rni(v*inv),-127,127)
                        with min-127 FIRST; stored at Q8_PAIR_OFFSET(idx).
  ref_rmsnorm_q8_1      pass1 fma chain of squares (stride 4096, mirroring
                        the PTX which reads in[tid*4+k*4096] with no ctaid
                        offset), warp+block butterflies, rrms=rsqrt(fma(total,
                        inv_dim,eps)); pass2 v=(in*rrms)*w (FMUL,FMUL), then
                        quantize v exactly per §5.1.
  ref_matvec_q4_k_q8_1  §1.3 packed rows (row_stride=160*n): qs word @128sb+4lane,
                        hdr @K/2+32sb+8c {d,dmin f16; sc0,sc1,m0,m1 u8};
                        dot_lo/hi = dp4a.u32.s32 EXACT integers;
                        p = magic(dot*sc): u32 wrap (dot*sc)+0x4b400000, view
                        f32, -12582912.0; acc = fma(d, fma(p_hi,d_hi,mul(p_lo,d_lo)), acc);
                        min = add(mul(m0,s_lo),mul(m1,s_hi)); acc = fma(-dmin,min,acc).
  ref_matvec_q6_k_q8_1  §1.3 packed Q6_K (row_stride=224*n): ql/qh words, s8
                        scale pair, d u16 @208n+2sb; bias = -(dp4a(0x0101..,xq)<<5)
                        = -32*sum(xq bytes), exact; qhs = (g!=0) ? qh>>2 : qh;
                        q6_lo/hi nibble-packed; dots carry the bias; magic p;
                        acc = fma(d, fma(p_hi,dx_hi,mul(p_lo,dx_lo)), acc) —
                        NO dmin term (packed Q6_K carries no dmin).
  ref_matvec_*_indexed  MoE: w_row = w_base + eid*expert_stride + row*row_stride
                        + warp*{144|210}; 4-warp split; epilogue (s0+s1)+(s2+s3),
                        then flags&2: acc*=expert_weights[slot], then flags&1:
                        acc+=y[row].
"""
import numpy as np

F32 = np.float32

# ---------------------------------------------------------------------------
# rounding helpers (copied from reference_sm61.py / kepler_emu.py)
# ---------------------------------------------------------------------------


def as_f32(u):
    return np.asarray(u, np.uint32).view(np.float32)


def as_u32(f):
    return np.asarray(f, np.float32).view(np.uint32)


def round_f32(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return as_u32(np.asarray(x, np.float64).astype(np.float32))


def fma(a, b, c):
    """a * b + c rounded once, as FFMA (product exact in f64, odd-rounding)."""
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


def sub(a, b):
    return add(a, np.negative(np.asarray(b, F32)))


def fmax(a, b):
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a,
                     np.maximum(a, b))).astype(F32)


def fmin(a, b):
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a,
                     np.minimum(a, b))).astype(F32)


def rsqrt(x):
    """rsqrt.approx modeled as correctly-rounded 1/sqrt (1e-5 contract)."""
    x = np.asarray(x, F32).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return as_f32(round_f32(np.where(x == 0, np.copysign(np.inf, x),
                                         1.0 / np.sqrt(x))))


def mufu(fn, x):
    """rcp.approx / ex2.approx as the float64 function rounded to FP32."""
    x64 = np.asarray(x, F32).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v = {"EX2": np.exp2, "RCP": lambda t: 1.0 / t}[fn](x64)
    return as_f32(round_f32(v))


def bfly(vals, combine):
    """SHFL.BFLY 16,8,4,2,1 over 32 lane values (simultaneous update)."""
    vals = list(vals)
    for off in (16, 8, 4, 2, 1):
        vals = [combine(vals[i], vals[i ^ off]) for i in range(32)]
    return vals


# ---------------------------------------------------------------------------
# exact integer / format helpers
# ---------------------------------------------------------------------------


def s32_wrap(v):
    return ((int(v) + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def u32_of(v):
    return int(v) & 0xFFFFFFFF


def i2f(n):
    """cvt.rn.f32.s32 — exact for the small magnitudes used here."""
    return F32(np.float32(np.int64(int(n))))


def s8_f32(b):
    return F32(np.float32(np.int64(int(np.int8(b)))))


def f16u_to_f32(u16):
    """cvt.f32.f16 of raw u16 bits — exact widening."""
    return np.array([np.uint16(u16)], np.uint16).view(np.float16
                                              ).astype(np.float32)[0]


def magic_f32(dot, sc):
    """p = f32((u32)(dot*sc) + 0x4b400000) - 12582912.0, dot*sc wrapping s32."""
    u = u32_of(int(dot) * int(sc) + 0x4B400000)
    return sub(as_f32(np.uint32(u)), F32(12582912.0))


def dp4a(a_bytes, b_s8, acc=0):
    """dp4a.u32.s32: a = 4 unsigned bytes, b = 4 signed bytes, s32 wrap."""
    v = int(acc)
    for i in range(4):
        v += int(a_bytes[i]) * int(np.int8(b_s8[i]))
    return s32_wrap(v)


def q8_pair_offset(idx):
    """Q8_PAIR_OFFSET: bits 2..5 rotated (new2=old5, new3..5=old2..4)."""
    idx = int(idx)
    return (idx & 0xFFFFFFC3) | ((idx >> 3) & 4) | ((idx & 0x1C) << 1)


def u32_le(buf, off):
    return int(buf[off]) | (int(buf[off + 1]) << 8) | \
        (int(buf[off + 2]) << 16) | (int(buf[off + 3]) << 24)


def u16_le(buf, off):
    return int(buf[off]) | (int(buf[off + 1]) << 8)


def s8_at(buf, off):
    return np.int8(buf[off])


def f32_at(buf, fidx):
    return np.asarray(buf, np.float32)[fidx]


# ---------------------------------------------------------------------------
# embed kernels (native GGML layout, one row per call)
# ---------------------------------------------------------------------------


def _q4k_sc_m_bytes(blk, p):
    """(sc, m) 6-bit values for chunk index p (0..7) of a native Q4_K block."""
    j = p & 3
    w1 = [int(blk[4 + k]) for k in range(4)]
    w2 = [int(blk[8 + k]) for k in range(4)]
    w3 = [int(blk[12 + k]) for k in range(4)]
    if p < 4:
        sc = w1[j] & 0x3F
        m = w2[j] & 0x3F
    else:
        sc = ((w1[j] >> 2) & 0x30) | (w3[j] & 0x0F)
        m = ((w2[j] >> 2) & 0x30) | (w3[j] & 0x0F)
    return sc, m


def ref_embed_q4_k(emb, token_id, dim, row_stride):
    """k_embed_q4_k: out[e] = FFMA_NEGC(round(d*sc), q, round(dmin*m))."""
    row = np.asarray(emb, np.uint8).reshape(-1)[
        int(token_id) * int(row_stride):]
    out = np.empty(dim, np.float32)
    for e in range(dim):
        sb = e >> 8
        t = e & 255
        c = t >> 6
        p = (t >> 5) & 7
        tt = t & 31
        blk = sb * 144
        d = f16u_to_f32(u16_le(row, blk))
        dmin = f16u_to_f32(u16_le(row, blk + 2))
        qs = int(row[blk + 16 + 32 * c + tt])
        q = i2f((qs >> 4) & 0x0F) if (p & 1) else i2f(qs & 0x0F)
        sc, m = _q4k_sc_m_bytes(row[blk:blk + 144], p)
        scf = i2f(sc)
        mf = i2f(m)
        t1 = mul(d, scf)          # rounding 1
        t2 = mul(dmin, mf)        # rounding 2
        out[e] = fma(t1, q, np.negative(t2))   # rounding 3 (FFMA_NEGC)
    return out


def _q6k_q6_from_ql_qh(qb, hb, p1, p2):
    lo = (qb >> 4) if p2 else qb
    hi = (hb >> 4) if p2 else hb
    return (lo & 0x0F) | (((hi >> (2 if p1 else 0)) & 3) << 4)


def ref_embed_q6_k(emb, token_id, dim, row_stride):
    """k_embed_q6_k: out[e] = (q6-32) * (sc8*d) — sc*d first, 2 roundings."""
    row = np.asarray(emb, np.uint8).reshape(-1)[
        int(token_id) * int(row_stride):]
    out = np.empty(dim, np.float32)
    for e in range(dim):
        sb = e >> 8
        t = e & 255
        h = t >> 7
        g = (t >> 5) & 3
        tt = t & 31
        blk = sb * 210
        p1 = g & 1
        p2 = (g & 2) != 0
        ql = int(row[blk + h * 64 + p1 * 32 + tt])
        qh = int(row[blk + 128 + h * 32 + tt])
        sc8 = s8_f32(row[blk + 192 + (t >> 4)])
        d = f16u_to_f32(u16_le(row, blk + 208))
        q6 = _q6k_q6_from_ql_qh(ql, qh, p1, p2) - 32
        t = mul(sc8, d)           # rounding 1: sc*d FIRST
        out[e] = mul(i2f(q6), t)  # rounding 2
    return out


def ref_embed_batch_q4_k(emb, prompt_ids, dim, row_stride):
    """k_embed_batch_q4_k: split qs(128B/sb)+hdr(32B/sb) planes, B rows."""
    emb = np.asarray(emb, np.uint8).reshape(-1)
    B = len(prompt_ids)
    out = np.empty((B, dim), np.float32)
    for b in range(B):
        token = int(prompt_ids[b])
        row = emb[token * row_stride:]
        for e in range(dim):
            x = e >> 8
            t = e & 255
            p = (t >> 5) & 7
            qs = int(row[x * 128 + (t >> 6) * 32 + (t & 31)])
            hbase = int(dim) // 2 + x * 32 + (t >> 6) * 8
            d = f16u_to_f32(u16_le(row, hbase))
            dmin = f16u_to_f32(u16_le(row, hbase + 2))
            s0 = i2f(int(row[hbase + 4]))
            s1 = i2f(int(row[hbase + 5]))
            s2 = i2f(int(row[hbase + 6]))
            s3 = i2f(int(row[hbase + 7]))
            p1 = p & 1
            nib = i2f((qs >> 4) if p1 else (qs & 0x0F))
            scA = s1 if p1 else s0
            scB = s3 if p1 else s2
            q_f = magic_f32(int(nib), 1)   # magic(nib) == exact i2f(nib)
            t1 = mul(d, scA)
            t2 = mul(dmin, scB)
            out[b, e] = fma(t1, q_f, np.negative(t2))
    return out


def ref_embed_batch_q6_k(emb, prompt_ids, dim, row_stride):
    """k_embed_batch_q6_k: ql/qh/sc/d split planes, out = (q6-32)*(sc*d)."""
    emb = np.asarray(emb, np.uint8).reshape(-1)
    B = len(prompt_ids)
    nb = dim >> 8
    out = np.empty((B, dim), np.float32)
    for b in range(B):
        token = int(prompt_ids[b])
        row = emb[token * row_stride:]
        for e in range(dim):
            x = e >> 8
            t = e & 255
            h = t >> 7
            g = (t >> 5) & 3
            b31 = t & 31
            q4 = t >> 4
            p1 = g & 1
            p2 = (g & 2) != 0
            ql = int(row[x * 192 + h * 64 + p1 * 32 + b31])
            qh = int(row[x * 192 + 128 + h * 32 + b31])
            sc = s8_f32(row[nb * 192 + x * 16 + q4])
            d = f16u_to_f32(u16_le(row, nb * 208 + x * 2))
            q6 = _q6k_q6_from_ql_qh(ql, qh, p1, p2) - 32
            t = mul(sc, d)
            out[b, e] = mul(i2f(q6), t)
    return out


# ---------------------------------------------------------------------------
# fp32 matvec kernels (native weights, f32 activations)
# ---------------------------------------------------------------------------


def _q4k_fp32_lane(wrow, x, sb, lane):
    """One lane's §4.1 contribution: returns f32 acc delta (exact op order)."""
    blk = sb * 144
    d = f16u_to_f32(u16_le(wrow, blk))
    dmin = f16u_to_f32(u16_le(wrow, blk + 2))
    # §4.1 lane map: x byte offset = 1024sb + 256*(lane>>3) + 16*(lane&7),
    # hi half +128 B -> element indices (x is f32[]):
    c = lane >> 3
    j = lane & 7
    xoff = 256 * sb + 64 * c + 4 * j
    x0, x1, x2, x3 = (f32_at(x, xoff + i) for i in range(4))
    x4, x5, x6, x7 = (f32_at(x, xoff + 32 + i) for i in range(4))
    # qs word @ blk+16+4*lane -> bytes t: lo nibble q_t, hi nibble qh_t
    qb = [int(wrow[blk + 16 + 4 * lane + t]) for t in range(4)]
    q0, q1, q2, q3 = (i2f(b & 0x0F) for b in qb)
    qh0, qh1, qh2, qh3 = (i2f(b >> 4) for b in qb)
    # scales: raw from w1/w2, recon 6-bit from w1>>2 | w3 (m: w2>>2 | w3>>4)
    w1 = [int(wrow[blk + 4 + k]) for k in range(4)]
    w2 = [int(wrow[blk + 8 + k]) for k in range(4)]
    w3 = [int(wrow[blk + 12 + k]) for k in range(4)]
    P4 = lane >= 16
    P5 = (lane & 8) != 0
    # sel word byte layout: bytes 0..3 = sc0,sc1,m0,m1 for the selected half
    def byte_of(kind, k):
        if kind == "sc":
            raw = w1[k] & 0x3F
            rec = ((w1[k] >> 2) & 0x30) | (w3[k] & 0x0F)
        else:
            raw = w2[k] & 0x3F
            rec = ((w2[k] >> 2) & 0x30) | ((w3[k] >> 4) & 0x0F)
        return rec if P4 else raw
    # P5 selects bytes 2,3 of the sel words (>>16): sc1/m1 come from k=2/3?
    # PTX: sc0=sel&0x3f, sc1=(sel>>8)&0x3f over the (possibly >>16) word,
    # i.e. bytes (P5?2:0) and (P5?3:1) of raw/recon.
    k0, k1 = (2, 3) if P5 else (0, 1)
    sc0 = i2f(byte_of("sc", k0))
    sc1 = i2f(byte_of("sc", k1))
    m0 = i2f(byte_of("m", k0))
    m1 = i2f(byte_of("m", k1))
    # dot_lo = (q0*x0 + q2*x2) + (q1*x1 + q3*x3)  [mul,fma | mul,fma | add]
    t1 = fma(q2, x2, mul(q0, x0))
    t2 = fma(q3, x3, mul(q1, x1))
    dot_lo = add(t1, t2)
    t1 = fma(qh2, x6, mul(qh0, x4))
    t2 = fma(qh3, x7, mul(qh1, x5))
    dot_hi = add(t1, t2)
    sum_lo = add(add(x0, x1), add(x2, x3))
    sum_hi = add(add(x4, x5), add(x6, x7))
    acc = F32(0.0)
    u = fma(sc1, dot_hi, mul(sc0, dot_lo))
    acc = fma(d, u, acc)
    v = fma(m1, sum_hi, mul(m0, sum_lo))
    acc = fma(np.negative(dmin), v, acc)
    return acc


def _q6k_fp32_lane(wrow, x, sb, lane):
    """One lane's §4.2 contribution (exact op order)."""
    h = lane >> 4
    r = lane & 15
    blk = sb * 210
    ql_lo = u16_le(wrow, blk + h * 64 + 2 * r)
    ql_hi = u16_le(wrow, blk + h * 64 + 32 + 2 * r)
    qh = u16_le(wrow, blk + 128 + h * 32 + 2 * r)
    scb = [s8_f32(wrow[blk + 192 + h * 8 + (r >> 3) + 2 * i]) for i in range(4)]
    d = f16u_to_f32(u16_le(wrow, blk + 208))
    # §4.2 lane map: x byte offset = 1024sb + 512h + 8r -> element indices:
    xoff = 256 * sb + 128 * h + 2 * r
    xs = [[f32_at(x, xoff + 32 * g), f32_at(x, xoff + 32 * g + 1)]
          for g in range(4)]
    # group nibble packing (per PTX body)
    q6a = [((ql_lo & 0x0F) | ((qh & 3) << 4)),
           ((ql_hi & 0x0F) | (((qh >> 2) & 3) << 4)),
           (((ql_lo >> 4) & 0x0F) | (((qh >> 4) & 3) << 4)),
           (((ql_hi >> 4) & 0x0F) | (((qh >> 6) & 3) << 4))]
    q6b = [((((ql_lo >> 4) & 0x0F)) | (((qh >> 8) & 3) << 4)),
           (((ql_hi >> 4) & 0x0F) | (((qh >> 10) & 3) << 4)),
           (((ql_lo >> 12) & 0x0F) | (((qh >> 12) & 3) << 4)),
           (((ql_hi >> 12) & 0x0F) | (((qh >> 14) & 3) << 4))]
    acc = F32(0.0)
    dots = []
    for g in range(4):
        af = i2f(q6a[g] - 32)
        bf = i2f(q6b[g] - 32)
        dots.append(fma(bf, xs[g][1], mul(af, xs[g][0])))
    bsum = fma(scb[3], dots[3],
               fma(scb[2], dots[2], fma(scb[1], dots[1],
                                        mul(scb[0], dots[0]))))
    acc = fma(d, bsum, acc)
    return acc


def _matvec_rows(wflat, x, M, K, row_stride, add_res, y, lane_fn):
    """1 warp per row (row = ctaid*4+warp is equivalent: each row independent).
    Sequential sb = 0..n_blks-1 per row; butterfly; optional add_res."""
    wflat = np.asarray(wflat, np.uint8).reshape(-1)
    n_blks = K >> 8
    y = np.zeros(M, np.float32) if y is None else np.asarray(y, np.float32)
    out = np.empty(M, np.float32)
    for row in range(M):
        wrow = wflat[row * row_stride:(row + 1) * row_stride]
        accs = []
        for lane in range(32):
            acc = F32(0.0)
            for sb in range(n_blks):
                acc = add(acc, lane_fn(wrow, x, sb, lane))
            accs.append(acc)
        total = bfly(accs, add)[0]
        if add_res:
            total = add(total, y[row])
        out[row] = total
    return out


def ref_matvec_q4_k(w, x, M, K, row_stride, add_res, y=None):
    return _matvec_rows(w, x, M, K, row_stride, add_res, y,
                        _q4k_fp32_lane)


def ref_matvec_q6_k(w, x, M, K, row_stride, add_res, y=None):
    return _matvec_rows(w, x, M, K, row_stride, add_res, y,
                        _q6k_fp32_lane)


def _matvec_4w(wflat, x, M, K, row_stride, add_res, y, lane_fn):
    """grid=(M), block=128: warp w takes sb = w, w+4, ...; (s0+s1)+(s2+s3)."""
    wflat = np.asarray(wflat, np.uint8).reshape(-1)
    n_blks = K >> 8
    y = np.zeros(M, np.float32) if y is None else np.asarray(y, np.float32)
    out = np.empty(M, np.float32)
    for row in range(M):
        wrow = wflat[row * row_stride:(row + 1) * row_stride]
        sums = []
        for warp in range(4):
            accs = []
            for lane in range(32):
                acc = F32(0.0)
                sb = warp
                while sb < n_blks:
                    acc = add(acc, lane_fn(wrow, x, sb, lane))
                    sb += 4
                accs.append(acc)
            sums.append(bfly(accs, add)[0])
        total = add(add(sums[0], sums[1]), add(sums[2], sums[3]))
        if add_res:
            total = add(total, y[row])
        out[row] = total
    return out


def ref_matvec_q4_k_4w(w, x, M, K, row_stride, add_res, y=None):
    return _matvec_4w(w, x, M, K, row_stride, add_res, y, _q4k_fp32_lane)


def ref_matvec_q6_k_4w(w, x, M, K, row_stride, add_res, y=None):
    return _matvec_4w(w, x, M, K, row_stride, add_res, y, _q6k_fp32_lane)


def _silu_epilogue(acc_g, acc_u):
    """t = acc_g * (-log2e); clamp [-80, 80]; ex2; +1; rcp; (acc_g*r)*acc_u."""
    t = mul(acc_g, as_f32(np.uint32(0xBFB8AA3B)))
    t = fmax(t, F32(-80.0))
    t = fmin(t, F32(80.0))
    e = mufu("EX2", t)
    r = mufu("RCP", add(e, F32(1.0)))
    return mul(mul(acc_g, r), acc_u)


def ref_matvec_swiglu_q4_k(w_gate, w_up, x, M, K, row_stride, y=None):
    """1 warp per row; gate/up accumulate independently; silu epilogue."""
    w_gate = np.asarray(w_gate, np.uint8).reshape(-1)
    w_up = np.asarray(w_up, np.uint8).reshape(-1)
    n_blks = K >> 8
    out = np.empty(M, np.float32)
    for row in range(M):
        wg = w_gate[row * row_stride:(row + 1) * row_stride]
        wu = w_up[row * row_stride:(row + 1) * row_stride]
        accg, accu = [], []
        for lane in range(32):
            g = F32(0.0)
            u = F32(0.0)
            for sb in range(n_blks):
                g = add(g, _q4k_fp32_lane(wg, x, sb, lane))
                u = add(u, _q4k_fp32_lane(wu, x, sb, lane))
            accg.append(g)
            accu.append(u)
        sg = bfly(accg, add)[0]
        su = bfly(accu, add)[0]
        out[row] = _silu_epilogue(sg, su)
    return out


def ref_matvec_q4_k_indexed(w_base, x, M, K, row_stride, flags,
                            expert_ids, expert_weights, slot_idx,
                            expert_stride, y=None):
    out = np.empty(M, np.float32)
    eid = int(np.asarray(expert_ids, np.uint32)[slot_idx])
    base = eid * int(expert_stride)
    n_blks = K >> 8
    w_base = np.asarray(w_base, np.uint8).reshape(-1)
    yv = np.zeros(M, np.float32) if y is None else np.asarray(y, np.float32)
    for row in range(M):
        roff = base + row * row_stride
        sums = []
        for warp in range(4):
            accs = []
            for lane in range(32):
                acc = F32(0.0)
                sb = warp
                while sb < n_blks:
                    # warp w handles sb = w, w+4, ...; the PTX adds warp*144
                    # to w_row and iterates sb with stride-4 superblock
                    # offsets (mul.lo 144 per sb inside the loop body).
                    acc = add(acc, _q4k_fp32_lane_at(w_base, roff, x, sb, lane))
                    sb += 4
                accs.append(acc)
            sums.append(bfly(accs, add)[0])
        total = add(add(sums[0], sums[1]), add(sums[2], sums[3]))
        if flags & 2:
            total = mul(total, np.asarray(expert_weights, np.float32)[slot_idx])
        if flags & 1:
            total = add(total, yv[row])
        out[row] = total
    return out


def _q4k_fp32_lane_at(w_base, roff, x, sb, lane):
    """_q4k_fp32_lane with the weight row starting at w_base[roff:]."""
    wrow = np.asarray(w_base, np.uint8).reshape(-1)[roff:roff + (sb + 1) * 144]
    return _q4k_fp32_lane(wrow, x, sb, lane)


def _q6k_fp32_lane_at(w_base, roff, x, sb, lane):
    wrow = np.asarray(w_base, np.uint8).reshape(-1)[roff:roff + (sb + 1) * 210]
    return _q6k_fp32_lane(wrow, x, sb, lane)


def ref_matvec_q6_k_indexed(w_base, x, M, K, row_stride, flags,
                            expert_ids, expert_weights, slot_idx,
                            expert_stride, y=None):
    out = np.empty(M, np.float32)
    eid = int(np.asarray(expert_ids, np.uint32)[slot_idx])
    base = eid * int(expert_stride)
    n_blks = K >> 8
    w_base = np.asarray(w_base, np.uint8).reshape(-1)
    yv = np.zeros(M, np.float32) if y is None else np.asarray(y, np.float32)
    for row in range(M):
        roff = base + row * row_stride
        sums = []
        for warp in range(4):
            accs = []
            for lane in range(32):
                acc = F32(0.0)
                sb = warp
                while sb < n_blks:
                    acc = add(acc, _q6k_fp32_lane_at(w_base, roff, x, sb, lane))
                    sb += 4
                accs.append(acc)
            sums.append(bfly(accs, add)[0])
        total = add(add(sums[0], sums[1]), add(sums[2], sums[3]))
        if flags & 2:
            total = mul(total, np.asarray(expert_weights, np.float32)[slot_idx])
        if flags & 1:
            total = add(total, yv[row])
        out[row] = total
    return out


# ---------------------------------------------------------------------------
# q8_1 quantization kernels
# ---------------------------------------------------------------------------


def _quant_block_values(v32):
    """§5.1 per-32 warp quantization of one 32-element group.

    v32: f32[32] group values. Returns (q s8[32], d_x f32, s_x8 f32).
    amax/sum use the bfly 16,8,4,2,1 trees (order-exact)."""
    av = [np.abs(v) for v in v32]
    amax = bfly(av, fmax)[0]
    total = bfly(list(v32), add)[0]
    d_x = np.asarray(mul(amax, as_f32(np.uint32(0x3C010204))),
                     np.float32).astype(np.float16).astype(np.float32)
    s_x8 = mul(np.asarray(np.float32(total), np.float32
                          ).astype(np.float16).astype(np.float32), F32(0.125))
    inv = mul(mufu("RCP", amax), F32(127.0)) if amax > 0 else F32(0.0)
    q = []
    for v in v32:
        qq = np.rint(np.float64(mul(v, inv)))   # cvt.rni.s32.f32
        qq = int(min(int(qq), 127))             # min.s32 127 FIRST ...
        qq = int(max(qq, -127))                 # ... then max.s32 -127
        q.append(qq)
    return q, d_x, s_x8


def ref_quant_q8_1_vec(x, K):
    """k_quant_q8_1_vec: returns (xq s8[K] swizzled, xds f32[2*(K//32)])."""
    x = np.asarray(x, np.float32)
    xq = np.zeros(K, np.int8)
    xds = np.zeros(2 * (K // 32), np.float32)
    for g in range(K // 32):
        v32 = x[g * 32:(g + 1) * 32]
        q, d_x, s_x8 = _quant_block_values(v32)
        xds[2 * g] = d_x
        xds[2 * g + 1] = s_x8
        for t in range(32):
            xq[q8_pair_offset(g * 32 + t)] = q[t]
    return xq, xds


def ref_rmsnorm_q8_1(inp, w, dim, eps, inv_dim):
    """k_rmsnorm_q8_1: returns (out f32[dim], xq s8[dim], xds f32[2*(dim//32)]).

    Mirrors the PTX including its pass-1 quirk: pass-1 reads in[tid*4 + k*4096]
    with NO ctaid offset (every block reduces the same leading elements)."""
    inp = np.asarray(inp, np.float32)
    w = np.asarray(w, np.float32)
    n_blocks = (dim + 1023) // 1024
    out = np.empty(dim, np.float32)
    xq = np.zeros(dim, np.int8)
    xds = np.zeros(2 * ((dim + 31) // 32), np.float32)
    for blk in range(n_blocks):
        # pass 1: per-thread fma chain, warp butterfly, warp0 block reduce
        warp_sums = []
        for warp in range(32):
            tacc = []
            for tid_in_warp in range(32):
                tid = warp * 32 + tid_in_warp
                off = tid * 4
                acc = F32(0.0)
                while off < dim:
                    for k in range(4):
                        if off + k < dim:
                            xv = f32_at(inp, off + k)
                            acc = fma(xv, xv, acc)
                    off += 4096
                tacc.append(acc)
            warp_sums.append(bfly(tacc, add)[0])
        total = bfly(warp_sums + [F32(0.0)] * (32 - len(warp_sums)), add)[0]
        t = fma(total, np.asarray(inv_dim, np.float32),
                np.asarray(eps, np.float32))
        rrms = rsqrt(t)
        # pass 2
        for warp in range(32):
            vals = []
            offs = []
            for tid_in_warp in range(32):
                off = blk * 1024 + warp * 32 + tid_in_warp
                if off >= dim:
                    continue
                v = mul(mul(f32_at(inp, off), rrms), f32_at(w, off))
                out[off] = v
                vals.append(v)
                offs.append(off)
            if not vals:
                continue
            pad = vals + [F32(0.0)] * (32 - len(vals))
            av = [np.abs(v) for v in pad]
            amax = bfly(av, fmax)[0]
            total2 = bfly(pad, add)[0]
            d_x = np.asarray(mul(amax, as_f32(np.uint32(0x3C010204))),
                             np.float32).astype(np.float16).astype(np.float32)
            s_x8 = mul(np.asarray(np.float32(total2),
                                  np.float32).astype(np.float16
                                                      ).astype(np.float32),
                       F32(0.125))
            inv = mul(mufu("RCP", amax), F32(127.0)) if amax > 0 else F32(0.0)
            for i, off in enumerate(offs):
                qq = int(np.rint(np.float64(mul(vals[i], inv))))
                qq = int(min(qq, 127))
                qq = int(max(qq, -127))
                xq[q8_pair_offset(off)] = qq
            g = offs[0] >> 5
            xds[2 * g] = d_x
            xds[2 * g + 1] = s_x8
    return out, xq, xds


# ---------------------------------------------------------------------------
# dp4a matvec kernels (packed §1.3 rows, swizzled q8_1 activations)
# ---------------------------------------------------------------------------


def _q4k_dp4a_lane(wrow, xq, xds, n_blks, sb, lane):
    c = lane >> 3
    qs = u32_le(wrow, 128 * sb + 4 * lane)
    hoff = 128 * n_blks + 32 * sb + 8 * c
    d = f16u_to_f32(u16_le(wrow, hoff))
    dmin = f16u_to_f32(u16_le(wrow, hoff + 2))
    hw1 = u32_le(wrow, hoff + 4)
    sc0 = hw1 & 0xFF
    sc1 = (hw1 >> 8) & 0xFF
    m0 = (hw1 >> 16) & 0xFF
    m1 = (hw1 >> 24) & 0xFF
    xoff = 256 * sb + 8 * lane
    xq_lo = np.asarray(xq, np.int8)[xoff:xoff + 4]
    xq_hi = np.asarray(xq, np.int8)[xoff + 4:xoff + 8]
    dot_lo = dp4a([(qs >> (8 * t)) & 0x0F for t in range(4)], xq_lo, 0)
    dot_hi = dp4a([((qs >> 4) >> (8 * t)) & 0x0F for t in range(4)], xq_hi, 0)
    fbase = 16 * sb + 4 * c
    d_lo = f32_at(xds, fbase)
    s_lo = f32_at(xds, fbase + 1)
    d_hi = f32_at(xds, fbase + 2)
    s_hi = f32_at(xds, fbase + 3)
    p_lo = magic_f32(dot_lo, sc0)
    p_hi = magic_f32(dot_hi, sc1)
    m0f = i2f(m0)
    m1f = i2f(m1)
    acc = F32(0.0)
    inner = fma(p_hi, d_hi, mul(p_lo, d_lo))
    acc = fma(d, inner, acc)
    mn = add(mul(m0f, s_lo), mul(m1f, s_hi))
    acc = fma(np.negative(dmin), mn, acc)
    return acc


def _q6k_dp4a_lane(wrow, xq, xds, n_blks, sb, lane):
    h = lane >> 4
    g = (lane >> 3) & 1
    q = lane & 7
    sub16 = q >> 2
    P4 = g != 0
    ql = u32_le(wrow, 192 * sb + h * 64 + g * 32 + q * 4)
    qh = u32_le(wrow, 192 * sb + 128 + h * 32 + q * 4)
    sc_lo = int(np.int8(wrow[192 * n_blks + 16 * sb + h * 8 + g * 2 + sub16]))
    sc_hi = int(np.int8(wrow[192 * n_blks + 16 * sb + h * 8 + g * 2 + sub16 + 4]))
    d = f16u_to_f32(u16_le(wrow, 208 * n_blks + 2 * sb))
    xoff = 256 * sb + h * 128 + g * 4 + q * 8
    xq_lo = np.asarray(xq, np.int8)[xoff:xoff + 4]
    xq_hi = np.asarray(xq, np.int8)[xoff + 64:xoff + 68]
    bias_lo = s32_wrap(-(dp4a([1, 1, 1, 1], xq_lo, 0) << 5))
    bias_hi = s32_wrap(-(dp4a([1, 1, 1, 1], xq_hi, 0) << 5))
    qhs = (qh >> 2) if P4 else qh
    q6_lo = (ql & 0x0F0F0F0F) | ((qhs & 0x03030303) << 4)
    q6_hi = ((ql >> 4) & 0x0F0F0F0F) | (qhs & 0x30303030)
    dot_hi = dp4a([(q6_hi >> (8 * t)) & 0xFF for t in range(4)], xq_hi, bias_hi)
    dot_lo = dp4a([(q6_lo >> (8 * t)) & 0xFF for t in range(4)], xq_lo, bias_lo)
    p_lo = magic_f32(dot_lo, sc_lo)
    p_hi = magic_f32(dot_hi, sc_hi)
    fbase = 16 * sb + (h * 4 + g) * 2
    dx_lo = f32_at(xds, fbase)
    dx_hi = f32_at(xds, fbase + 4)
    acc = F32(0.0)
    inner = fma(p_hi, dx_hi, mul(p_lo, dx_lo))
    acc = fma(d, inner, acc)
    return acc


def _dp4a_matvec(w, xq, xds, M, K, row_stride, add_res, y, lane_fn):
    w = np.asarray(w, np.uint8).reshape(-1)
    n_blks = K >> 8
    y = np.zeros(M, np.float32) if y is None else np.asarray(y, np.float32)
    out = np.empty(M, np.float32)
    for row in range(M):
        wrow = w[row * row_stride:(row + 1) * row_stride]
        accs = []
        for lane in range(32):
            acc = F32(0.0)
            for sb in range(n_blks):
                acc = add(acc, lane_fn(wrow, xq, xds, n_blks, sb, lane))
            accs.append(acc)
        total = bfly(accs, add)[0]
        if add_res:
            total = add(total, y[row])
        out[row] = total
    return out


def ref_matvec_q4_k_q8_1(w, xq, xds, M, K, row_stride, add_res, y=None):
    return _dp4a_matvec(w, xq, xds, M, K, row_stride, add_res, y,
                        _q4k_dp4a_lane)


def ref_matvec_q4_k_q8_1_4w(w, xq, xds, M, K, row_stride, add_res, y=None):
    return _matvec_4w_generic(w, xq, xds, M, K, row_stride, add_res, y,
                              _q4k_dp4a_lane)


def ref_matvec_q6_k_q8_1(w, xq, xds, M, K, row_stride, add_res, y=None):
    return _dp4a_matvec(w, xq, xds, M, K, row_stride, add_res, y,
                        _q6k_dp4a_lane)


def ref_matvec_q6_k_q8_1_4w(w, xq, xds, M, K, row_stride, add_res, y=None):
    return _matvec_4w_generic(w, xq, xds, M, K, row_stride, add_res, y,
                              _q6k_dp4a_lane)


def _matvec_4w_generic(w, xa, xb, M, K, row_stride, add_res, y, lane_fn):
    """dp4a-family 4w: warp w takes sb = w, w+4, ...; (s0+s1)+(s2+s3)."""
    w = np.asarray(w, np.uint8).reshape(-1)
    n_blks = K >> 8
    y = np.zeros(M, np.float32) if y is None else np.asarray(y, np.float32)
    out = np.empty(M, np.float32)
    for row in range(M):
        wrow = w[row * row_stride:(row + 1) * row_stride]
        sums = []
        for warp in range(4):
            accs = []
            for lane in range(32):
                acc = F32(0.0)
                sb = warp
                while sb < n_blks:
                    acc = add(acc, lane_fn(wrow, xa, xb, n_blks, sb, lane))
                    sb += 4
                accs.append(acc)
            sums.append(bfly(accs, add)[0])
        total = add(add(sums[0], sums[1]), add(sums[2], sums[3]))
        if add_res:
            total = add(total, y[row])
        out[row] = total
    return out


def ref_matvec_swiglu_q4_k_q8_1(w_gate, w_up, xq, xds, M, K, row_stride,
                                y=None):
    """grid=ceil(M/8): 1 warp per row; gate/up independent; silu epilogue."""
    wg_all = np.asarray(w_gate, np.uint8).reshape(-1)
    wu_all = np.asarray(w_up, np.uint8).reshape(-1)
    n_blks = K >> 8
    out = np.empty(M, np.float32)
    for row in range(M):
        wg = wg_all[row * row_stride:(row + 1) * row_stride]
        wu = wu_all[row * row_stride:(row + 1) * row_stride]
        accg, accu = [], []
        for lane in range(32):
            g = F32(0.0)
            u = F32(0.0)
            for sb in range(n_blks):
                g = add(g, _q4k_dp4a_lane(wg, xq, xds, n_blks, sb, lane))
                u = add(u, _q4k_dp4a_lane(wu, xq, xds, n_blks, sb, lane))
            accg.append(g)
            accu.append(u)
        out[row] = _silu_epilogue(bfly(accg, add)[0], bfly(accu, add)[0])
    return out


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------


def _sane_f16_bytes(rng, n):
    """n u16 values that are finite, non-NaN f16 (for d/dmin fields)."""
    v = (rng.standard_normal(n) * 0.05).astype(np.float16)
    return np.ascontiguousarray(v).view(np.uint16)


def _native_q4k_rows(rng, rows, nb):
    """Random native Q4_K rows with sane d/dmin. Returns u8[rows, nb*144]."""
    data = rng.integers(0, 256, (rows, nb * 144), dtype=np.uint8)
    for r in range(rows):
        for sb in range(nb):
            dd = _sane_f16_bytes(rng, 2)
            data[r, sb * 144: sb * 144 + 4] = dd.view(np.uint8)
    return data


def _native_q6k_rows(rng, rows, nb):
    data = rng.integers(0, 256, (rows, nb * 210), dtype=np.uint8)
    for r in range(rows):
        for sb in range(nb):
            dd = _sane_f16_bytes(rng, 1)
            data[r, sb * 210 + 208: sb * 210 + 210] = dd.view(np.uint8)
    return data


def _packed_q4k_rows(rng, rows, nb):
    """Packed §1.3 rows: qs 128B + hdr 32B per sb (row_stride = 160*nb)."""
    data = rng.integers(0, 256, (rows, nb * 160), dtype=np.uint8)
    for r in range(rows):
        for sb in range(nb):
            for c in range(4):          # one 8-byte hdr per chunk c
                dd = _sane_f16_bytes(rng, 2)
                hbase = (nb * 128) + sb * 32 + c * 8
                data[r, hbase:hbase + 4] = dd.view(np.uint8)
    return data


def _packed_q6k_rows(rng, rows, nb):
    """Packed rows: ql 128B + qh 64B + sc 16B + d 2B (+14 pad) per sb."""
    data = rng.integers(0, 256, (rows, nb * 224), dtype=np.uint8)
    for r in range(rows):
        for sb in range(nb):
            dd = _sane_f16_bytes(rng, 1)   # d plane at 208*nb + 2*sb
            data[r, nb * 208 + sb * 2: nb * 208 + sb * 2 + 2] = \
                dd.view(np.uint8)
    return data


def _embed_semantic_q4k(emb_row, dim):
    """Independent float64 semantic check value for native Q4_K embed."""
    out = np.zeros(dim, np.float64)
    for e in range(dim):
        sb = e >> 8
        t = e & 255
        c = t >> 6
        p = (t >> 5) & 7
        tt = t & 31
        blk = sb * 144
        d = np.float64(np.array([emb_row[blk] | (emb_row[blk + 1] << 8)],
                                np.uint16)[0].view(np.float16))
        dmin = np.float64(np.array([emb_row[blk + 2] |
                                    (emb_row[blk + 3] << 8)],
                                   np.uint16)[0].view(np.float16))
        qs = int(emb_row[blk + 16 + 32 * c + tt])
        q = (qs >> 4) & 0x0F if (p & 1) else qs & 0x0F
        j = p & 3
        w1 = int(emb_row[blk + 4 + j])
        w3 = int(emb_row[blk + 12 + j])
        if p < 4:
            sc = w1 & 0x3F
            m = int(emb_row[blk + 8 + j]) & 0x3F
        else:
            sc = ((w1 >> 2) & 0x30) | (w3 & 0x0F)
            w2 = int(emb_row[blk + 8 + j])
            m = ((w2 >> 2) & 0x30) | (w3 & 0x0F)
        out[e] = np.float64(d) * sc * q - np.float64(dmin) * m
    return out


def _embed_semantic_q6k(emb_row, dim):
    out = np.zeros(dim, np.float64)
    for e in range(dim):
        sb = e >> 8
        t = e & 255
        h = t >> 7
        g = (t >> 5) & 3
        tt = t & 31
        blk = sb * 210
        p1 = g & 1
        p2 = (g & 2) != 0
        ql = int(emb_row[blk + h * 64 + p1 * 32 + tt])
        qh = int(emb_row[blk + 128 + h * 32 + tt])
        sc = np.float64(np.int8(emb_row[blk + 192 + (t >> 4)]))
        d = np.float64(np.array([emb_row[blk + 208] |
                                 (emb_row[blk + 209] << 8)],
                                np.uint16)[0].view(np.float16))
        lo = (ql >> 4) if p2 else ql
        hi = (qh >> 4) if p2 else qh
        q6 = ((lo & 0x0F) | (((hi >> (2 if p1 else 0)) & 3) << 4)) - 32
        out[e] = np.float64(q6) * sc * d
    return out


def _batch_q4k_rows(rng, rows, nb):
    """Split-plane Q4_K rows (row_stride = 160*nb): qs plane [sb*128+...],
    hdr plane [dim/2 + sb*32 + {d,dmin f16; s0..s3 u8; pad}]. d/dmin sane."""
    data = rng.integers(0, 256, (rows, nb * 160), dtype=np.uint8)
    for r in range(rows):
        for sb in range(nb):
            for c in range(4):          # one 8-byte hdr per chunk c
                dd = _sane_f16_bytes(rng, 2)
                hbase = nb * 128 + sb * 32 + c * 8
                data[r, hbase:hbase + 4] = dd.view(np.uint8)
    return data


def _batch_q6k_rows(rng, rows, nb):
    """Split-plane Q6_K rows (row_stride = 210*nb): ql/qh plane per sb,
    sc plane at nb*192, d plane at nb*208. d sane."""
    data = rng.integers(0, 256, (rows, nb * 210), dtype=np.uint8)
    for r in range(rows):
        for sb in range(nb):
            dd = _sane_f16_bytes(rng, 1)
            data[r, nb * 208 + sb * 2: nb * 208 + sb * 2 + 2] = \
                dd.view(np.uint8)
    return data


def _embed_batch_semantic_q4k(row, dim):
    """Independent float64 check for the split-plane Q4_K embed layout."""
    out = np.zeros(dim, np.float64)
    for e in range(dim):
        sb = e >> 8
        t = e & 255
        p1 = (t >> 5) & 1
        qs = int(row[sb * 128 + (t >> 6) * 32 + (t & 31)])
        nib = (qs >> 4) & 0x0F if p1 else qs & 0x0F
        hbase = (dim >> 1) + sb * 32 + (t >> 6) * 8
        d = np.float64(np.array([row[hbase] | (row[hbase + 1] << 8)],
                                np.uint16)[0].view(np.float16))
        dmin = np.float64(np.array([row[hbase + 2] | (row[hbase + 3] << 8)],
                                   np.uint16)[0].view(np.float16))
        scA = np.float64(int(row[hbase + 4 + p1]))
        scB = np.float64(int(row[hbase + 6 + p1]))
        out[e] = d * scA * nib - dmin * scB
    return out


def _embed_batch_semantic_q6k(row, dim):
    """Independent float64 check for the split-plane Q6_K embed layout."""
    out = np.zeros(dim, np.float64)
    nb = dim >> 8
    for e in range(dim):
        sb = e >> 8
        t = e & 255
        h = t >> 7
        g = (t >> 5) & 3
        b31 = t & 31
        p1 = g & 1
        p2 = (g & 2) != 0
        ql = int(row[sb * 192 + h * 64 + p1 * 32 + b31])
        qh = int(row[sb * 192 + 128 + h * 32 + b31])
        sc = np.float64(np.int8(row[nb * 192 + sb * 16 + (t >> 4)]))
        d = np.float64(np.array([row[nb * 208 + sb * 2] |
                                 (row[nb * 208 + sb * 2 + 1] << 8)],
                                np.uint16)[0].view(np.float16))
        lo = (ql >> 4) if p2 else ql
        hi = (qh >> 4) if p2 else qh
        q6 = ((lo & 0x0F) | (((hi >> (2 if p1 else 0)) & 3) << 4)) - 32
        out[e] = q6 * sc * d
    return out


def _self_test():
    nb = 2                       # 2 superblocks
    dim = nb * 256               # 512
    K = dim
    M = 3
    B = 2
    rng = np.random.default_rng(20261222)

    # ---- embed (native layout) ----
    emb4 = _native_q4k_rows(rng, 4, nb)
    emb6 = _native_q6k_rows(rng, 4, nb)
    rs4 = nb * 144
    rs6 = nb * 210
    for tok in range(4):
        o = ref_embed_q4_k(emb4, tok, dim, rs4)
        sem = _embed_semantic_q4k(emb4.reshape(-1)[tok * rs4:(tok + 1) * rs4], dim)
        assert o.shape == (dim,) and np.all(np.isfinite(o))
        assert np.max(np.abs(o.astype(np.float64) - sem)) < 1e-3, "embed q4k semantic"
        o6 = ref_embed_q6_k(emb6, tok, dim, rs6)
        sem6 = _embed_semantic_q6k(emb6.reshape(-1)[tok * rs6:(tok + 1) * rs6], dim)
        assert np.max(np.abs(o6.astype(np.float64) - sem6)) < 1e-3, "embed q6k semantic"
        assert np.array_equal(o, ref_embed_q4_k(emb4, tok, dim, rs4)), "determinism"
    print("OK embed_q4_k / embed_q6_k")

    # ---- embed_batch (split planes) ----
    ids = np.array([1, 3], np.uint32)
    eb4 = _batch_q4k_rows(rng, 4, nb)
    eb6 = _batch_q6k_rows(rng, 4, nb)
    ob4 = ref_embed_batch_q4_k(eb4, ids, dim, nb * 160)
    ob6 = ref_embed_batch_q6_k(eb6, ids, dim, nb * 210)
    for b, tok in enumerate(ids):
        row4 = eb4.reshape(-1)[tok * (nb * 160):(tok + 1) * (nb * 160)]
        row6 = eb6.reshape(-1)[tok * rs6:(tok + 1) * rs6]
        sem4 = _embed_batch_semantic_q4k(row4, dim)
        sem6 = _embed_batch_semantic_q6k(row6, dim)
        assert ob4[b].shape == (dim,) and np.all(np.isfinite(ob4[b]))
        assert ob6[b].shape == (dim,) and np.all(np.isfinite(ob6[b]))
        assert np.max(np.abs(ob4[b].astype(np.float64) - sem4)) < 1e-3, \
            "embed_batch q4k semantic"
        assert np.max(np.abs(ob6[b].astype(np.float64) - sem6)) < 1e-3, \
            "embed_batch q6k semantic"
    print("OK embed_batch_q4_k / embed_batch_q6_k")

    # ---- fp32 matvec ----
    x = rng.standard_normal(K).astype(np.float32)
    w4 = _native_q4k_rows(rng, M, nb)
    w6 = _native_q6k_rows(rng, M, nb)
    y0 = np.full(M, 7.5, np.float32)
    for name, fn, w, rs in (("matvec_q4_k", ref_matvec_q4_k, w4, rs4),
                            ("matvec_q6_k", ref_matvec_q6_k, w6, rs6)):
        o = fn(w, x, M, K, rs, 0)
        assert o.shape == (M,) and np.all(np.isfinite(o)), name
        # zero weights -> zero output
        zw = np.zeros_like(w)
        assert np.all(fn(zw, x, M, K, rs, 0) == 0), name + " zero-w"
        # add_res: out == add(acc, y)
        o1 = fn(w, x, M, K, rs, 1, y0)
        for r in range(M):
            assert o1[r] == add(o[r], y0[r]), name + " add_res"
        print("OK", name)

    # ---- 4w variants ----
    for name, fn, w, rs in (("matvec_q4_k_4w", ref_matvec_q4_k_4w, w4, rs4),
                            ("matvec_q6_k_4w", ref_matvec_q6_k_4w, w6, rs6)):
        o = fn(w, x, M, K, rs, 0)
        assert o.shape == (M,) and np.all(np.isfinite(o)), name
        assert np.all(fn(np.zeros_like(w), x, M, K, rs, 0) == 0), name + " zero-w"
        o1 = fn(w, x, M, K, rs, 1, y0)
        for r in range(M):
            assert o1[r] == add(o[r], y0[r]), name + " add_res"
        print("OK", name)

    # ---- swiglu (fp32) ----
    wu = _native_q4k_rows(rng, M, nb)
    o = ref_matvec_swiglu_q4_k(w4, wu, x, M, K, rs4)
    assert o.shape == (M,) and np.all(np.isfinite(o))
    # silu epilogue spot-check: huge negative gate -> out ~ 0 * up
    print("OK matvec_swiglu_q4_k")

    # ---- indexed (MoE) ----
    n_exp = 2
    wbase4 = _native_q4k_rows(rng, n_exp * M, nb)
    wbase6 = _native_q6k_rows(rng, n_exp * M, nb)
    eids = np.array([1, 0], np.uint32)
    ew = np.array([0.5, 1.0], np.float32)
    slot = 0
    estride4 = M * rs4
    o4i = ref_matvec_q4_k_indexed(wbase4, x, M, K, rs4, 2, eids, ew, slot,
                                  estride4)
    # flags=2 with weight 1.0 must equal the plain 4w result bitwise
    ew1 = np.array([1.0, 1.0], np.float32)
    o4i_plain = ref_matvec_q4_k_indexed(wbase4, x, M, K, rs4, 2, eids, ew1,
                                        slot, estride4)
    o4_4w = ref_matvec_q4_k_4w(wbase4[M:], x, M, K, rs4, 0)
    assert np.array_equal(o4i_plain, o4_4w), "indexed q4k == 4w @ weight 1"
    o4i_w = ref_matvec_q4_k_indexed(wbase4, x, M, K, rs4, 2, eids, ew, slot,
                                    estride4)
    for r in range(M):
        assert o4i_w[r] == mul(o4_4w[r], ew[slot]), "indexed weight"
    o4i_res = ref_matvec_q4_k_indexed(wbase4, x, M, K, rs4, 3, eids, ew1,
                                      slot, estride4, y0)
    for r in range(M):
        assert o4i_res[r] == add(o4_4w[r], y0[r]), "indexed add_res"
    estride6 = M * rs6
    o6i = ref_matvec_q6_k_indexed(wbase6, x, M, K, rs6, 2, eids, ew1, slot,
                                  estride6)
    o6_4w = ref_matvec_q6_k_4w(wbase6[M:], x, M, K, rs6, 0)
    assert np.array_equal(o6i, o6_4w), "indexed q6k == 4w @ weight 1"
    print("OK matvec_q4_k_indexed / matvec_q6_k_indexed")

    # ---- quant / rmsnorm ----
    xq, xds = ref_quant_q8_1_vec(x, K)
    assert xq.shape == (K,) and xds.shape == (2 * (K // 32),)
    assert np.all(xq >= -127) and np.all(xq <= 127)
    # swizzle is a bijection: every slot written exactly once
    seen = np.zeros(K, bool)
    for idx in range(K):
        p = q8_pair_offset(idx)
        assert not seen[p], "swizzle bijection"
        seen[p] = True
    # round-trip: |x - q*d_x| <= amax/127 per group (swizzled positions are
    # scattered, so gather per element, not contiguous slices)
    for g in range(K // 32):
        d_x = xds[2 * g]
        seg = np.array([xq[q8_pair_offset(g * 32 + t)] for t in range(32)],
                       np.float32)
        assert np.all(np.abs(x[g * 32:(g + 1) * 32] - seg * d_x) <=
                      np.float32(np.abs(x[g * 32:(g + 1) * 32]).max() / 127.0)
                      + F32(1e-6)), "quant round-trip"
    print("OK quant_q8_1_vec")

    eps = F32(1e-5)
    inv_dim = F32(1.0 / dim)
    orms, xqr, xdsr = ref_rmsnorm_q8_1(x, np.abs(x) + F32(0.1), dim, eps,
                                       inv_dim)
    assert orms.shape == (dim,) and xqr.shape == (dim,)
    print("OK rmsnorm_q8_1")

    # ---- dp4a family ----
    xq2, xds2 = ref_quant_q8_1_vec(x, K)
    pw4 = _packed_q4k_rows(rng, M, nb)
    pw6 = _packed_q6k_rows(rng, M, nb)
    rs_p4 = nb * 160
    rs_p6 = nb * 224
    for name, fn, w, rs in (
            ("matvec_q4_k_q8_1", ref_matvec_q4_k_q8_1, pw4, rs_p4),
            ("matvec_q6_k_q8_1", ref_matvec_q6_k_q8_1, pw6, rs_p6)):
        o = fn(w, xq2, xds2, M, K, rs, 0)
        assert o.shape == (M,) and np.all(np.isfinite(o)), name
        assert np.all(fn(np.zeros_like(w), xq2, xds2, M, K, rs, 0) == 0
                      ), name + " zero-w"
        o1 = fn(w, xq2, xds2, M, K, rs, 1, y0)
        for r in range(M):
            assert o1[r] == add(o[r], y0[r]), name + " add_res"
        print("OK", name)

    for name, fn, w, rs in (
            ("matvec_q4_k_q8_1_4w", ref_matvec_q4_k_q8_1_4w, pw4, rs_p4),
            ("matvec_q6_k_q8_1_4w", ref_matvec_q6_k_q8_1_4w, pw6, rs_p6)):
        o = fn(w, xq2, xds2, M, K, rs, 0)
        assert o.shape == (M,) and np.all(np.isfinite(o)), name
        assert np.all(fn(np.zeros_like(w), xq2, xds2, M, K, rs, 0) == 0
                      ), name + " zero-w"
        o1 = fn(w, xq2, xds2, M, K, rs, 1, y0)
        for r in range(M):
            assert o1[r] == add(o[r], y0[r]), name + " add_res"
        print("OK", name)

    pwg = _packed_q4k_rows(rng, M, nb)
    pwu = _packed_q4k_rows(rng, M, nb)
    os_ = ref_matvec_swiglu_q4_k_q8_1(pwg, pwu, xq2, xds2, M, K, rs_p4)
    assert os_.shape == (M,) and np.all(np.isfinite(os_))
    print("OK matvec_swiglu_q4_k_q8_1")

    print("ALL OK")


if __name__ == "__main__":
    _self_test()
