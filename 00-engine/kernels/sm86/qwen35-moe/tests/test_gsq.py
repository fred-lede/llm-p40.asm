"""Compare all 40 real routed expert blocks with llama.cpp CPU dequantization."""
import argparse
import ctypes as ct
import json
import mmap
import struct
import subprocess

import numpy as np


IQ = {16: ("iq2_xxs", 66), 17: ("iq2_xs", 74), 18: ("iq3_xxs", 98),
      21: ("iq3_s", 110), 22: ("iq2_s", 82), 29: ("iq1_m", 56)}
EXPERTS = [0, 1, 2, 3, 127, 128, 254, 255]


def q8_quant(values):
    rows = values.astype(np.float32).reshape(-1, 32)
    amax = np.max(abs(rows), axis=1, keepdims=True)
    d = amax * np.float32(1 / 127)
    inv = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
    z = rows * inv
    # roundf rounds half steps away from zero. Add 0.5 in double so
    # the FP32 predecessor of 0.5 does not round up as well.
    q = np.copysign(np.floor(np.abs(z).astype(np.float64) + 0.5), z)
    return q, d.astype(np.float16).astype(np.float32).ravel()


def q8_view(values):
    q, d = q8_quant(values)
    return (q * d[:, None]).ravel()


def mmvq_dot(W, buf, kind, x_raw):
    """Exact llama.cpp ggml-cuda/vecdotq.cuh MMVQ dot product for IQ2_* / IQ3_XXS."""
    q, dx = q8_quant(x_raw)
    if kind not in (16, 17, 18, 22):
        return W @ (q * dx[:, None]).ravel()
    n, k = W.shape
    nb = k // 256
    block_bytes = IQ[kind][1]
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n, nb, block_bytes)
    dw = raw[:, :, :2].copy().view(np.float16).astype(np.float64).reshape(n, nb)
    inv_dw = np.divide(1.0, dw, out=np.zeros_like(dw), where=dw != 0)
    W_norm = W.reshape(n, nb, 8, 32) * inv_dw[:, :, None, None]
    q8 = q.reshape(nb, 8, 32)
    dx8 = dx.astype(np.float64).reshape(nb, 8)
    if kind == 16:  # IQ2_XXS: vecdotq.cuh sumi = (sumi * (2*ls + 1)) / 8
        dot = np.einsum("nbsj,bsj->nbs", W_norm, q8)
        val = np.trunc(np.rint(dot * 8.0) / 8.0)
    elif kind == 18:  # IQ3_XXS: vecdotq.cuh sumi = (ls*sumi + sumi/2) / 2
        aux = raw[:, :, 66:98].copy().view(np.uint32)
        ls = (aux >> 28).astype(np.float64)
        dot = np.einsum("nbsj,bsj->nbs", W_norm, q8)
        sumi = np.rint(dot * 4.0) / (2.0 * ls + 1.0)
        sumi = np.rint(sumi)
        val = np.trunc((ls * sumi + np.trunc(sumi / 2.0)) / 2.0)
    else:  # IQ2_XS (17) / IQ2_S (22): (sumi0*ls0 + sumi1*ls1 + (sumi0+sumi1)/2) / 4
        sc_off = 66 if kind == 17 else 74
        sc = raw[:, :, sc_off:sc_off + 8]
        ls0 = (sc & 15).astype(np.float64)
        ls1 = (sc >> 4).astype(np.float64)
        dot0 = np.einsum("nbsj,bsj->nbs", W_norm[:, :, :, :16], q8[:, :, :16])
        dot1 = np.einsum("nbsj,bsj->nbs", W_norm[:, :, :, 16:], q8[:, :, 16:])
        sumi0 = np.rint(np.rint(dot0 * 8.0) / (2.0 * ls0 + 1.0))
        sumi1 = np.rint(np.rint(dot1 * 8.0) / (2.0 * ls1 + 1.0))
        val = np.trunc((sumi0 * ls0 + sumi1 * ls1 + np.trunc((sumi0 + sumi1) / 2.0)) / 4.0)
    return np.sum((dw[:, :, None] * dx8[None, :, :]) * val, axis=(1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe")
    parser.add_argument("model")
    parser.add_argument("ggml_base")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--q8", action="store_true", help="check Q8 activation build")
    parser.add_argument("--mmvq", action="store_true", help="match llama.cpp CUDA MMVQ integer scale truncation on GU+down")
    parser.add_argument("--mmvq-down", action="store_true", help="match llama.cpp CUDA MMVQ integer scale truncation on down only")
    args = parser.parse_args()
    lib = ct.CDLL(args.ggml_base)
    data = subprocess.check_output([args.probe, args.model, str(args.gpu)], timeout=180)
    stride = 40 + 6144*4
    if len(data) != stride*40:
        raise ValueError("truncated probe output")
    x_raw = ((np.arange(2048)*17 % 128 - 63)/64).astype(np.float64)
    x = q8_view(x_raw) if args.q8 else x_raw
    results = []
    with open(args.model, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as weights:
        def matrix_buf(start, kind, expert, n):
            name, block_bytes = IQ[kind]
            size = 2048*512
            span = block_bytes * (size//256)
            start += expert*span
            if start + span > len(weights):
                raise ValueError("expert outside mapping")
            buf = weights[start:start+span]
            out = np.empty(size, np.float32)
            decode = getattr(lib, "dequantize_row_" + name)
            decode.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int64]
            decode.restype = None
            decode(buf, out.ctypes.data, size)
            return out.reshape(n, -1).astype(np.float64), buf

        for layer in range(40):
            pos = layer*stride
            g, u, d, gu_type, down_type = struct.unpack_from("<5Q", data, pos)
            actual = np.frombuffer(data, "<f4", 6144, pos+40).astype(np.float64)
            gu = []
            down = np.zeros(2048)
            for rank, e in enumerate(EXPERTS):
                wg, bg = matrix_buf(g, gu_type, e, 512)
                wu, bu = matrix_buf(u, gu_type, e, 512)
                if args.mmvq:
                    gate = mmvq_dot(wg, bg, gu_type, x_raw)
                    up = mmvq_dot(wu, bu, gu_type, x_raw)
                else:
                    gate = wg @ x
                    up = wu @ x
                gu.append(up * gate / (1 + np.exp(-gate)))
                # Test down separately on its actual input. Small differences
                # in SiLU/FP32 reduction can change an integer at a half-step.
                wd, bd = matrix_buf(d, down_type, e, 2048)
                z_raw = actual[rank*512:(rank+1)*512]
                if args.mmvq or args.mmvq_down:
                    down += mmvq_dot(wd, bd, down_type, z_raw) / 8
                else:
                    z = q8_view(z_raw) if args.q8 else gu[-1]
                    down += (wd @ z) / 8
            row = dict(layer=layer, gate_up=IQ[gu_type][0], down=IQ[down_type][0])
            for name, gpu, cpu in [("gu", actual[:4096], np.concatenate(gu)),
                                   ("out", actual[4096:], down)]:
                if not np.isfinite(gpu).all() or not np.isfinite(cpu).all():
                    raise ValueError(f"nonfinite values: layer {layer}, {name}")
                row[name+"_rel_l2"] = float(np.linalg.norm(gpu-cpu)/np.linalg.norm(cpu))
                row[name+"_max_abs"] = float(np.max(np.abs(gpu-cpu)))
            results.append(row)
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(any(max(r["gu_rel_l2"], r["out_rel_l2"]) > 1e-5 for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
