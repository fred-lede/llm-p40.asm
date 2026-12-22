"""Check Qwen4 warp routing against a direct top-8 softmax and the CTA."""
import random
import struct
import sys

import numpy as np

from sass_emu import Kernels, Memory

SCALE = 0.73


def route(kernels, scores, name, threads):
    rows = len(scores) // 256
    mem = Memory()
    src = mem.alloc(len(scores) * 4)
    mem.write(src, struct.pack(f"<{len(scores)}f", *scores))
    size = rows * 8 * 4
    ids = mem.alloc(size)
    weights = mem.alloc(size)
    args = struct.pack("<3Q2If", src, ids, weights, 256, 8, SCALE)
    kernels.launch(name, (rows,), threads, args, mem, shmem=1024, regs=32)
    return (mem.get(ids, "<u4", rows * 8).reshape(rows, 8),
            mem.get(weights, "<f4", rows * 8).reshape(rows, 8))


def reference(rows):
    scores = np.asarray(rows, dtype=np.float32)
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :8]
    top = np.take_along_axis(scores, ids, axis=1)
    # Match warp FP32 rank-order accumulation and the emulator's MUFU.EX2.
    x = (top - top[:, :1]) * np.float32(np.log2(np.e))
    p = np.exp2(x.astype(np.float64)).astype(np.float32)
    total = np.cumsum(p, axis=1)[:, -1:]
    return ids, p * (np.reciprocal(total) * np.float32(SCALE))


def main():
    kernels = Kernels.from_object(sys.argv[1])
    rng = random.Random(9513)
    rows = [[0.0, -0.0] * 128, list(range(256)),
            [1000 if i % 7 == 0 else -1 for i in range(256)]]
    rows += [[rng.gauss(0, 1) for _ in range(256)] for _ in range(13)]
    for batch in (1, 2, 4, 16):
        scores = [x for row in rows[:batch] for x in row]
        ids, weights = route(kernels, scores, "k_q4_moe_warp", 32)
        cta_ids, cta_weights = route(kernels, scores, "k_moe_router_topk_256", 256)
        ref_ids, ref_weights = reference(rows[:batch])
        np.testing.assert_array_equal(ids, ref_ids)
        np.testing.assert_array_equal(cta_ids, ids)
        np.testing.assert_array_equal(weights.view("<u4"), ref_weights.view("<u4"))
        # The CTA softmaxes all 256 experts before renormalizing the top 8.
        # The extra FP32 rounding only affects weights on these fixtures.
        np.testing.assert_array_max_ulp(cta_weights, weights, maxulp=4)
    print("Qwen4 warp router: exact top-8 IDs and weights; CTA weights within 4 ULP")


if __name__ == "__main__":
    main()
