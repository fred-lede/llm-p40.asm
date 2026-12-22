"""NumPy references for the SM61 decode-path kernels (Task 4), mirroring the
style and rounding contract of reference_sm61.py: each replica performs the
kernel's FP32 operations in the kernel's order (the same multiplies, adds and
fused multiply-adds, rounded the same way, the same butterfly reductions).

Covered kernels (PTX in ptx/ next to this file):
  k_rmsnorm_matvec_q8_0, k_rmsnorm_matvec_swiglu_q8_0   (sm70 fused GEMV)
  k_matvec_128, k_swiglu_128                            (sm86 K%256==128 path)
  k_sample_candidates                                   (sm70 sampling tail)
  k_fused_qk_rope_gqa_bias / _f16 / _bias_f16           (sm70 mega-fused, the
                                                         f32 base lives in
                                                         reference_sm61.py)

MUFU.RSQ/EX2/RCP are modeled as the float64 function (as reference_sm61.py
does); consumers are compared within the 1e-5 relative contract, integer-driven
paths (Q8_0 dequant) are exact.

Run `python3 reference_decode_sm61.py` for the self-test (no GPU needed).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reference_sm61 import (F32, add, as_f32, butterfly, dot128, fma, fmax,
                            fmin, LOG2E, LOG2E_NEG, mufu, mul, NEG_BIG,
                            norm_rope, q8_rows, rsqrt, softmax_weight,
                            fused_qk_rope_gqa, matvec_lanes, silu)


# ---------------------------------------------------------------------------
# k_rmsnorm_matvec_q8_0 / k_rmsnorm_matvec_swiglu_q8_0 (sm70 fused GEMV)
# ---------------------------------------------------------------------------

def fused_rmsnorm_1024(x, w, eps, inv_dim):
    """EMIT_FUSED_RMSNORM_1024 prefix (K = 1024 hardcoded, 128 threads):
    thread t owns x[8t..8t+7]; s1 = x0^2 + x2^2 + x4^2 + x6^2 and
    s2 = x1^2 + x3^2 + x5^2 + x7^2 as FMUL-seeded FMA chains; ss = s1 + s2;
    warp butterfly (16,8,4,2,1); warp 0 adds the four warp sums as
    (p0 + p1) + (p2 + p3); r = rsqrt(ss*inv_dim + eps); xb = (x*r)*w
    elementwise. x is one [1024] row."""
    x8 = x.reshape(128, 8)
    a = mul(x8[:, 0], x8[:, 0])
    b = mul(x8[:, 1], x8[:, 1])
    for j in (2, 4, 6):
        a = fma(x8[:, j], x8[:, j], a)
    for j in (3, 5, 7):
        b = fma(x8[:, j], x8[:, j], b)
    ss = add(a, b)                                    # [128] per thread
    warps = butterfly(ss.reshape(4, 32), (16, 8, 4, 2, 1), add)[:, 0]
    total = add(add(warps[0], warps[1]), add(warps[2], warps[3]))
    r = rsqrt(fma(total, inv_dim, eps))
    return mul(mul(x, r), w)


def rmsnorm_matvec_q8_0(x, w, q, s, eps, inv_dim):
    """k_rmsnorm_matvec_q8_0: q [rows, 1024] int8, s [rows, 32] f16 (one scale
    per 32 weights, Q8_0 planar layout). Each row: the fused RMSNorm above,
    then k_matvec_q8_0's dot (matvec_lanes + butterfly)."""
    xb = fused_rmsnorm_1024(x, w, eps, inv_dim)
    y = np.empty(q.shape[0], F32)
    for r in range(q.shape[0]):
        lanes = matvec_lanes(q[r:r + 1], s[r:r + 1], xb)[0]
        y[r] = butterfly(lanes, (16, 8, 4, 2, 1), add)[0]
    return y


def rmsnorm_matvec_swiglu_q8_0(x, w, qg, sg, qu, su, eps, inv_dim):
    """k_rmsnorm_matvec_swiglu_q8_0: same norm prefix, then silu(gate . xb) *
    (up . xb) with the reference_sm61.silu contract (clamped ex2 argument)."""
    xb = fused_rmsnorm_1024(x, w, eps, inv_dim)
    g = np.empty(qg.shape[0], F32)
    u = np.empty(qu.shape[0], F32)
    for r in range(qg.shape[0]):
        g[r] = butterfly(matvec_lanes(qg[r:r + 1], sg[r:r + 1], xb)[0],
                         (16, 8, 4, 2, 1), add)[0]
        u[r] = butterfly(matvec_lanes(qu[r:r + 1], su[r:r + 1], xb)[0],
                         (16, 8, 4, 2, 1), add)[0]
    return mul(silu(g), u)


# ---------------------------------------------------------------------------
# k_matvec_128 / k_swiglu_128 (sm86 K % 256 == 128 path)
# ---------------------------------------------------------------------------

def matvec_128_lanes(q, s, x):
    """Per-lane sums of k_matvec_128 before its butterfly: q [rows, K] int8
    (K % 128 == 0), s [rows, K/32] f16, x [K] f32. Each pass p, lane l takes
    the 4 weights at 128p + 4l and the scale at 4p + (l >> 3);
    a = w0*x0 seeded by FMUL then FMA w2*x2, b likewise over the odd j,
    partial = a + b, acc = fma(partial, scale, acc). Returns [rows, 32]."""
    rows, k = q.shape
    acc = np.zeros((rows, 32), F32)
    lanes = np.arange(32)
    for p in range(k // 128):
        kk = 128 * p + 4 * lanes[:, None] + np.arange(4)      # [32, 4]
        qv = q[:, kk].astype(F32)
        xv = x[kk]
        a = mul(qv[..., 0], xv[:, 0])
        b = mul(qv[..., 1], xv[:, 1])
        a = fma(qv[..., 2], xv[:, 2], a)
        b = fma(qv[..., 3], xv[:, 3], b)
        scale = s[:, 4 * p + (lanes >> 3)].astype(F32)
        acc = fma(add(a, b), scale, acc)
    return acc


def matvec_128(q, s, x, y_old=None):
    """k_matvec_128: butterfly over the lane sums; lane 0's result, adding the
    old y first when add_res is set (y_old given)."""
    y = butterfly(matvec_128_lanes(q, s, x), (16, 8, 4, 2, 1), add)[:, 0]
    return y if y_old is None else add(y, y_old)


def silu_unclamped(g):
    """The sm86 k_swiglu_128 epilogue: g * rcp(1 + ex2(g * -log2e)) with NO
    clamp on the ex2 argument (the source does not clamp here — a documented
    deviation from the sm70 silu contract)."""
    t = mul(g, LOG2E_NEG)
    return mul(g, mufu("RCP", add(mufu("EX2", t), F32(1.0))))


def swiglu_128(qg, sg, qu, su, x):
    """k_swiglu_128: two k_matvec_128 dots (gate then up, same lane layout),
    then the unclamped silu epilogue."""
    g = butterfly(matvec_128_lanes(qg, sg, x), (16, 8, 4, 2, 1), add)[:, 0]
    u = butterfly(matvec_128_lanes(qu, su, x), (16, 8, 4, 2, 1), add)[:, 0]
    return mul(silu_unclamped(g), u)


# ---------------------------------------------------------------------------
# k_sample_candidates (sm70 sampling tail)
# ---------------------------------------------------------------------------

def sample_candidates(logits, maxima, vocab, cap, mult, penalty):
    """k_sample_candidates: logits [vocab] f32, maxima [64] f32 (the k_argmax_p1
    partition maxima, values only), cap/mult/penalty f32 scalars.

    CTA c (0 .. ceil(vocab/1024)-1), warp w (0..7), lane l: the bound is the
    min over maxima[l], maxima[l+32] and the warp butterfly (16,8,4,2,1) with
    FMIN; bound *= (bound < 0 ? penalty : mult); bound = min(bound, cap).
    Each warp covers the four 32-element spans at base = (c*8 + w)*128:
    keep = (logit >= bound) and (idx < vocab) (invalid lanes carry -inf);
    VOTE.ANY -> a 0/1 flag per span stored by lane 0; kept logits are stored
    to scores at their token index. Returns (scores, masks): scores [vocab]
    (zeros where nothing was kept), masks [n_ctas*32] u32 — masks[c*32 + w]
    is the warp flag for w < 8; lanes 8..31 read shared memory the kernel
    never wrote (left 0 here, matching a zeroed host buffer)."""
    n_ctas = (vocab + 1023) // 1024
    scores = np.zeros(vocab, F32)
    masks = np.zeros(n_ctas * 32, np.uint32)
    lanes = np.arange(32)
    per_lane = fmin(maxima[lanes], maxima[lanes + 32])
    for c in range(n_ctas):
        bound = butterfly(per_lane, (16, 8, 4, 2, 1), fmin)[0]
        bound = fmin(mul(bound, penalty if bound < 0 else mult), cap)
        for w in range(8):
            base = (c * 8 + w) * 128
            flag = 0
            for v in range(4):
                idx = base + 32 * v + lanes
                live = idx < vocab
                val = np.where(live, logits[np.minimum(idx, vocab - 1)],
                               as_f32(0xff800000))
                keep = (val >= bound) & live
                if keep.any():
                    flag = 1
                    scores[idx[keep]] = val[keep]
            masks[c * 32 + w] = flag
    return scores, masks


# ---------------------------------------------------------------------------
# k_fused_qk_rope_gqa_bias / _f16 / _bias_f16
# ---------------------------------------------------------------------------

INV127 = as_f32(0x3C010204)      # the kernel's F32_INV_127 immediate
EIGHTH = F32(0.125)              # 0f3E000000
F127 = F32(127.0)                # 0f42FE0000


def _q8_1_pair_off(lane):
    """The kernel's Q8_PAIR_OFFSET for one lane of a head: ((lane&16)<<2)
    + ((lane>>1)&4) + ((lane&7)<<3)."""
    return ((lane & 16) << 2) + ((lane >> 1) & 4) + ((lane & 7) << 3)


def _q8_1_quant(s_out):
    """Model the fused Q8_1 quantized-output path the kernels take when
    p_px_q8 != 0 (sm70 .fqk_q8_out) on the per-head scaled attention
    outputs s_out [n_heads, 128] f32.

    8-lane sub-warp blocks of 32 outputs: per-component sums over the block
    via butterfly offsets 4, 2, 1, combined as (c0+c2)+(c1+c3); block amax;
    d_x = f32(f16(amax * (1/127))); s_x8 = f32(f16(sum)) * (1/8);
    mul_q = amax > 0 ? rcp(amax) * 127 : 0; q_j = clamp(rni(s_j * mul_q),
    -127, 127); the four int8 bytes are packed at the pair offset within
    xq[h*128 ...], and (d_x, s_x8) are the two f32s at xds[h*4 + lane>>3].
    Returns (xq u8 [n_heads, 128] two's-complement bytes, xds f32
    [n_heads*4, 2])."""
    n_heads = s_out.shape[0]
    xq = np.zeros((n_heads, 128), np.uint8)
    xds = np.zeros((n_heads * 4, 2), F32)
    lanes8 = np.arange(8)
    for h in range(n_heads):
        s4 = s_out[h].reshape(32, 4)
        for b in range(4):
            grp = s4[8 * b:8 * b + 8]
            csum = []
            for j in range(4):
                v = grp[:, j]
                for off in (4, 2, 1):
                    v = add(v, v[lanes8 ^ off])
                csum.append(v[0])
            total = add(add(csum[0], csum[2]), add(csum[1], csum[3]))
            amax = np.abs(grp).max()
            xds[h * 4 + b] = (np.float32(np.float16(mul(amax, INV127))),
                              mul(np.float32(np.float16(total)), EIGHTH))
            mulq = mul(mufu("RCP", amax), F127) if amax > 0 else F32(0.0)
            for li in range(8):
                l = 8 * b + li
                qs = np.clip(np.rint(mul(s4[l], mulq)), -127, 127)
                off = _q8_1_pair_off(l)
                xq[h, off:off + 4] = qs.astype(np.int8).view(np.uint8)
    return xq, xds


def _fused_gqa(q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin, pos,
               gqa_recip, gqa_group, att_scale, eps, inv_head_dim, has_norm,
               q_bias=None, k_bias=None, v_bias=None, cache_f16=False,
               q8_out=False):
    """The sm70 mega-fused kernel with the two variant switches. q
    [n_heads, 128], k/v [n_kv, 128], caches [n_kv, max_seq, 128] (f32, or f16
    when cache_f16), cos/sin [max_seq, 64], biases in projection order
    (Q [n_heads, 128], K/V [n_kv, 128]) added before norm/RoPE (Q, K) and
    before the smem_v/cache store (V). cache_f16 rounds the values stored at
    pos to f16 and reads past tokens back through f16; the warp-0 seed uses
    the unrounded f32 k/v, as the kernel does (it seeds from smem)."""
    if cache_f16:
        k_cache = k_cache.astype(np.float16)
        v_cache = v_cache.astype(np.float16)
    k_cache, v_cache = k_cache.copy(), v_cache.copy()
    n_heads = q.shape[0]
    kvh = (np.arange(n_heads) * gqa_recip & 0xffffffff) >> 16
    k_rot, v_rot = {}, {}
    out = np.empty((n_heads, 128), F32)
    for h in range(n_heads):
        g = kvh[h]
        qh = q[h] if q_bias is None else add(q[h], q_bias[h])
        kh = k[g] if k_bias is None else add(k[g], k_bias[g])
        vh = v[g] if v_bias is None else add(v[g], v_bias[g])
        qr = mul(norm_rope(qh, q_norm, cos[pos], sin[pos], has_norm, eps,
                           inv_head_dim), att_scale)
        kr = norm_rope(kh, k_norm, cos[pos], sin[pos], has_norm, eps,
                       inv_head_dim)
        if g * gqa_group == h:
            k_rot[g] = kr
            v_rot[g] = vh
        q4 = qr.reshape(32, 4)
        ms, ls, os_ = [], [], []
        for w in range(16):
            if w == 0:
                m, l, o = dot128(q4, kr.reshape(32, 4)), F32(1.0), \
                    vh.reshape(32, 4).copy()
            else:
                m, l, o = NEG_BIG, F32(0.0), np.zeros((32, 4), F32)
            for t in range(w, pos, 16):
                s = dot128(q4, k_cache[g, t].astype(F32).reshape(32, 4))
                m2 = fmax(m, s)
                a, b = softmax_weight(m, m2), softmax_weight(s, m2)
                m, l = m2, fma(l, a, b)
                o = fma(b, v_cache[g, t].astype(F32).reshape(32, 4),
                        mul(o, a))
            ms.append(m), ls.append(l), os_.append(o)
        big_m = butterfly(np.array(ms, F32)[np.arange(32) & 15], (8, 4, 2, 1),
                          fmax)[0]
        acc_l, acc_o = F32(0.0), np.zeros((32, 4), F32)
        for w in range(16):
            wt = softmax_weight(ms[w], big_m)
            acc_l = fma(ls[w], wt, acc_l)
            acc_o = fma(os_[w], wt, acc_o)
        out[h] = mul(acc_o, mufu("RCP", acc_l)).ravel()
    for g, kr in k_rot.items():
        k_cache[g, pos] = kr
        v_cache[g, pos] = v_rot[g]
    if q8_out:
        # the kernel stores only xq/xds on this path (att_out is not
        # written); out is returned for convenience / self-test compare
        xq, xds = _q8_1_quant(out)
        return out, k_cache, v_cache, xq, xds
    return out, k_cache, v_cache


def fused_qk_rope_gqa_bias(q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin,
                           pos, gqa_recip, gqa_group, att_scale, eps,
                           inv_head_dim, has_norm, q_bias, k_bias, v_bias,
                           q8_out=False):
    """k_fused_qk_rope_gqa_bias: reference_sm61.fused_qk_rope_gqa plus the
    Q/K/V biases (added before norm/RoPE and the V store). q8_out=True
    additionally returns the fused Q8_1 quantized outputs (xq, xds)."""
    return _fused_gqa(q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin, pos,
                      gqa_recip, gqa_group, att_scale, eps, inv_head_dim,
                      has_norm, q_bias, k_bias, v_bias, q8_out=q8_out)


def fused_qk_rope_gqa_f16(q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin,
                          pos, gqa_recip, gqa_group, att_scale, eps,
                          inv_head_dim, has_norm, q8_out=False):
    """k_fused_qk_rope_gqa_f16: the KV cache is FP16 (CACHE_HALF=1): values
    stored at pos are rounded to f16, past tokens read back through f16.
    q/k/v inputs, smem and att_out stay f32 (the sm70 macro loads them
    unconditionally as f32); kv_head_stride is passed in bytes by the caller
    (max_seq * 256 for f16)."""
    return _fused_gqa(q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin, pos,
                      gqa_recip, gqa_group, att_scale, eps, inv_head_dim,
                      has_norm, cache_f16=True, q8_out=q8_out)


def fused_qk_rope_gqa_bias_f16(q, k, v, q_norm, k_norm, k_cache, v_cache, cos,
                               sin, pos, gqa_recip, gqa_group, att_scale, eps,
                               inv_head_dim, has_norm, q_bias, k_bias, v_bias,
                               q8_out=False):
    """k_fused_qk_rope_gqa_bias_f16: both switches."""
    return _fused_gqa(q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin, pos,
                      gqa_recip, gqa_group, att_scale, eps, inv_head_dim,
                      has_norm, q_bias, k_bias, v_bias, cache_f16=True,
                      q8_out=q8_out)


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------

def _selftest():
    rng = np.random.default_rng(20261222)
    eps, inv1024, inv128 = F32(1e-6), F32(1.0 / 1024), F32(1.0 / 128)

    # --- fused RMSNorm + matvec (Q8_0), and the swiglu twin -------------
    M, K = 8, 1024
    x = rng.standard_normal(K).astype(F32)
    w = (rng.standard_normal(K) * 0.5 + 1.0).astype(F32)
    _, q, s = q8_rows(rng, M, K)
    _, qg, sg = q8_rows(rng, M, K)
    _, qu, su = q8_rows(rng, M, K)
    y = rmsnorm_matvec_q8_0(x, w, q, s, eps, inv1024)
    xb = fused_rmsnorm_1024(x, w, eps, inv1024)
    scale_e = s.astype(np.float64)[:, np.arange(K) // 32]
    naive = np.array([float(np.dot((q[r].astype(np.float64) * scale_e[r]),
                                   xb.astype(np.float64))) for r in range(M)],
                     dtype=np.float64)
    assert y.shape == (M,) and np.all(np.isfinite(y))
    assert np.allclose(y, naive, rtol=2e-4, atol=2e-4), "rmsnorm_matvec"
    ys = rmsnorm_matvec_swiglu_q8_0(x, w, qg, sg, qu, su, eps, inv1024)
    scale_eg = sg.astype(np.float64)[:, np.arange(K) // 32]
    scale_eu = su.astype(np.float64)[:, np.arange(K) // 32]
    ng = np.array([float(np.dot((qg[r].astype(np.float64) * scale_eg[r]),
                                xb.astype(np.float64))) for r in range(M)])
    nu = np.array([float(np.dot((qu[r].astype(np.float64) * scale_eu[r]),
                                xb.astype(np.float64))) for r in range(M)])
    assert np.allclose(ys, silu(ng.astype(F32)) * nu.astype(F32),
                       rtol=2e-4, atol=2e-4), "rmsnorm_matvec_swiglu"
    print("rmsnorm_matvec_q8_0 / _swiglu: ok")

    # --- k_matvec_128 / k_swiglu_128 ------------------------------------
    M2, K2 = 4, 256
    x2 = rng.standard_normal(K2).astype(F32)
    _, q2, s2 = q8_rows(rng, M2, K2)
    _, q3, s3 = q8_rows(rng, M2, K2)
    y2 = matvec_128(q2, s2, x2)
    naive2 = np.array([float(np.dot(q2[r].astype(np.float64) *
                                    s2[r, np.arange(K2) // 32]
                                    .astype(np.float64), x2.astype(np.float64)))
                       for r in range(M2)])
    assert np.allclose(y2, naive2, rtol=2e-4, atol=2e-4), "matvec_128"
    y_old = rng.standard_normal(M2).astype(F32)
    y2r = matvec_128(q2, s2, x2, y_old=y_old)
    assert np.allclose(y2r, y2 + y_old, rtol=1e-6, atol=1e-6), "matvec_128 add_res"
    ysw = swiglu_128(q2, s2, q3, s3, x2)
    g2 = np.array([float(np.dot((q2[r].astype(np.float64) *
                                 s2[r, np.arange(K2) // 32].astype(np.float64)),
                                x2.astype(np.float64))) for r in range(M2)])
    u2 = np.array([float(np.dot((q3[r].astype(np.float64) *
                                 s3[r, np.arange(K2) // 32].astype(np.float64)),
                                x2.astype(np.float64))) for r in range(M2)])
    assert np.allclose(ysw, silu_unclamped(g2.astype(F32)) * u2.astype(F32),
                       rtol=2e-4, atol=2e-4), "swiglu_128"
    print("matvec_128 / swiglu_128: ok")

    # --- k_sample_candidates --------------------------------------------
    vocab = 300
    logits = (rng.standard_normal(vocab) * 2.0).astype(F32)
    vals = (rng.standard_normal(64) * 2.0).astype(F32)   # 64 partition maxima
    cap = F32(float(vals.max()) * 1.5)
    mult, penalty = F32(0.5), F32(-0.25)
    scores, masks = sample_candidates(logits, vals.astype(F32), vocab, cap,
                                      mult, penalty)
    # independent expected set: keep = logit >= bound per (ctai, warp)
    n_ctas = (vocab + 1023) // 1024
    per_lane = fmin(vals[:32], vals[32:]).astype(F32)
    exp_scores = np.zeros(vocab, bool)
    for c in range(n_ctas):
        bound = butterfly(per_lane, (16, 8, 4, 2, 1), fmin)[0]
        bound = fmin(mul(bound, penalty if bound < 0 else mult), cap)
        for w in range(8):
            base = (c * 8 + w) * 128
            for v in range(4):
                for l in range(32):
                    idx = base + 32 * v + l
                    if idx < vocab and logits[idx] >= bound:
                        exp_scores[idx] = True
    got = scores != 0
    assert np.array_equal(got, exp_scores), "sample scores set"
    assert np.all(scores[exp_scores] == logits[exp_scores]), "sample values"
    assert masks[:8].sum() > 0 and masks.shape == (n_ctas * 32,), "masks"
    print("sample_candidates: ok")

    # --- fused QK-rope GQA variants --------------------------------------
    n_heads, n_kv, group, max_seq, pos = 4, 2, 2, 8, 3
    recip = int(np.ceil(65536.0 / group))   # u32 Q16.16 gqa_recip
    qf = rng.standard_normal((n_heads, 128)).astype(F32) * 0.5
    kf = rng.standard_normal((n_kv, 128)).astype(F32) * 0.5
    vf = rng.standard_normal((n_kv, 128)).astype(F32) * 0.5
    qn = (rng.standard_normal(128) * 0.2 + 1.0).astype(F32)
    kn = (rng.standard_normal(128) * 0.2 + 1.0).astype(F32)
    cs = rng.standard_normal((max_seq, 64)).astype(F32) * 0.1
    sn = rng.standard_normal((max_seq, 64)).astype(F32) * 0.1
    scale = F32(1.0 / np.sqrt(128.0))
    kc32 = np.zeros((n_kv, max_seq, 128), F32)
    vc32 = np.zeros((n_kv, max_seq, 128), F32)
    args = (qf, kf, vf, qn, kn, kc32, vc32, cs, sn, pos, recip, group, scale,
            eps, inv128, 1)

    out_b, kcb, vcb = fused_qk_rope_gqa_bias(
        *args, np.zeros_like(qf), np.zeros_like(kf), np.zeros_like(vf))
    out_ref, _, _ = fused_qk_rope_gqa(*args)
    assert np.array_equal(out_b, out_ref), "bias(zeros) == base"

    qb = (rng.standard_normal((n_heads, 128)) * 0.1).astype(F32)
    kb = (rng.standard_normal((n_kv, 128)) * 0.1).astype(F32)
    vb = (rng.standard_normal((n_kv, 128)) * 0.1).astype(F32)
    out_b2, kcb2, _ = fused_qk_rope_gqa_bias(*args, qb, kb, vb)
    assert out_b2.shape == (n_heads, 128) and np.all(np.isfinite(out_b2))
    # bias changes the result, and the cache row at pos holds the biased K
    assert not np.array_equal(out_b2, out_ref), "bias(q>0) differs"
    kr = norm_rope(add(kf[0], kb[0]), kn, cs[pos], sn[pos], 1, eps, inv128)
    assert np.allclose(kcb2[0, pos], kr, rtol=1e-5, atol=1e-6), "k cache write"

    kc16 = np.zeros((n_kv, max_seq, 128), np.float16)
    vc16 = np.zeros((n_kv, max_seq, 128), np.float16)
    out_f, kcf, vcf = fused_qk_rope_gqa_f16(
        qf, kf, vf, qn, kn, kc16, vc16, cs, sn, pos, recip, group, scale, eps,
        inv128, 1)
    assert kcf.dtype == np.float16 and out_f.shape == (n_heads, 128)
    assert np.all(np.isfinite(out_f))
    assert np.allclose(out_f, out_ref, rtol=2e-2, atol=2e-2), "f16 ~ f32"
    # the stored row is exactly the f32 K rounded to f16
    kr0 = norm_rope(kf[0], kn, cs[pos], sn[pos], 1, eps, inv128)
    assert np.array_equal(kcf[0, pos], kr0.astype(np.float16)), "f16 cache row"

    out_bf, kcbf, _ = fused_qk_rope_gqa_bias_f16(
        qf, kf, vf, qn, kn, kc16.copy(), vc16.copy(), cs, sn, pos, recip,
        group, scale, eps, inv128, 1, qb, kb, vb)
    assert out_bf.shape == (n_heads, 128) and np.all(np.isfinite(out_bf))
    kbf = norm_rope(add(kf[0], kb[0]), kn, cs[pos], sn[pos], 1, eps, inv128)
    assert np.array_equal(kcbf[0, pos], kbf.astype(np.float16)), "bias_f16 row"
    print("fused_qk_rope_gqa_bias / _f16 / _bias_f16: ok")

    # --- fused Q8_1 quantized-output path (p_px_q8 != 0) -----------------
    out_q, _, _, xq, xds = _fused_gqa(*args, q8_out=True)
    assert np.array_equal(out_q, out_ref), "q8: att path unchanged"
    assert xq.shape == (n_heads, 128) and xq.dtype == np.uint8
    assert xds.shape == (n_heads * 4, 2) and xds.dtype == F32
    lanes8 = np.arange(8)
    for h in range(n_heads):
        s4 = out_ref[h].reshape(32, 4)
        for b in range(4):
            grp = s4[8 * b:8 * b + 8]
            csum = []
            for j in range(4):
                v = grp[:, j]
                for off in (4, 2, 1):
                    v = add(v, v[lanes8 ^ off])
                csum.append(v[0])
            total = add(add(csum[0], csum[2]), add(csum[1], csum[3]))
            amax = np.abs(grp).max()
            d_exp = np.float32(np.float16(mul(amax, INV127)))
            sx_exp = mul(np.float32(np.float16(total)), EIGHTH)
            assert np.array_equal(xds[h * 4 + b],
                                  np.array([d_exp, sx_exp], F32)), "xds scales"
            mulq = mul(mufu("RCP", amax), F127) if amax > 0 else F32(0.0)
            for li in range(8):
                l = 8 * b + li
                q_exp = np.clip(np.rint(mul(s4[l], mulq)), -127,
                                127).astype(np.int8)
                off = _q8_1_pair_off(l)
                assert np.array_equal(xq[h, off:off + 4].view(np.int8), q_exp), \
                    "xq bytes"
                deq = q_exp.astype(F32) * d_exp
                assert np.all(np.abs(deq - s4[l]) <= amax / 127.0 + 1e-6), \
                    "dequant bound"
    out_f16q, _, _, xq16, xds16 = fused_qk_rope_gqa_f16(
        qf, kf, vf, qn, kn, kc16.copy(), vc16.copy(), cs, sn, pos, recip,
        group, scale, eps, inv128, 1, q8_out=True)
    assert xq16.shape == (n_heads, 128) and xds16.shape == (n_heads * 4, 2)
    print("fused q8_1 output path: ok")

    print("ALL SELF-TESTS PASSED")


if __name__ == "__main__":
    _selftest()