"""Compare assembled kernels in the SASS emulator.

    make SASS_DEFINES="-DSASS_SM120 -DFUSE_NORM_Q4"
    objcopy -O binary -j .rodata build/kernels_sm86.o k.bin
    nvdisasm -b SM120 -raw k.bin > k.dis
    nm -n build/kernels_sm86.o > k.nm
    python3 check_norm_q4.py k.dis k.nm
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35-moe/tests"))
from sass_emu import Kernels, Memory

kernels = Kernels(*sys.argv[1:3])
rng = np.random.default_rng(120)
mem = Memory()


def put(arr):
    ptr = mem.alloc(arr.nbytes)
    mem.put(ptr, arr)
    return ptr


for scale, rows in ((0, 13), (1, 13), (0.001, 13), (1, 32), (1, 1), (1, 8), (1, 9)):
    grid = ((rows + 7) // 8,)
    x = put((rng.normal(size=1024) * scale).astype(np.float32))
    w = put(rng.normal(size=1024).astype(np.float32))
    xb, q, ds = mem.alloc(4096), mem.alloc(1024), mem.alloc(256)
    norm = struct.pack("<QQQIff4xQQ", xb, x, w, 1024, 1e-6, 1/1024, q, ds)
    kernels.launch("k_rmsnorm_q8_1", (1,), 1024, norm, mem)
    weights = rng.integers(256, size=(2 * rows, 640), dtype=np.uint8)
    hdr = weights[:, 512:].reshape(2 * rows, -1, 8)
    hdr[:, :, :4] = np.array([0.001, 0.002], np.float16).view(np.uint8)
    hdr[:, :, 4:] &= 63
    gate = put(weights)
    out = mem.alloc(4 * rows)
    args = bytearray(112)
    struct.pack_into("<QQQIIIIQQ", args, 0, out, gate, q, rows, 1024, 640, 0, gate + rows * 640, ds)
    struct.pack_into("<QQff", args, 88, x, w, 1e-6, 1/1024)
    if rows == 32:
        # Four CTAs contribute to one Q8_1 block for the down projection.
        packed, scales, counter = mem.alloc(32), mem.alloc(8), mem.alloc(4)
        mem.write(counter, bytes(4))
        struct.pack_into("<I4xQQQ", args, 56, 1, packed, scales, counter)
    kernels.launch("k_matvec_swiglu_q4_k_q8_1", grid, 256, args, mem)
    expected = mem.get(out, np.float32, rows).copy()
    if rows == 32:
        ref_q = mem.read(packed, 32)
        ref_ds = mem.read(scales, 8)
        assert any(ref_q) and any(ref_ds) and mem.read(counter, 4) == bytes(4)
        mem.write(packed, bytes(32))
        mem.write(scales, bytes(8))
    mem.write(out, bytes([255]) * (4 * rows))
    mem.write(q, bytes(1024))
    mem.write(ds, bytes(256))
    # The QMD declares 80 registers. regs is the highest index, inclusive.
    usable = 80 - 4
    kernels.launch("k_norm_q4_gu", grid, 256, args, mem, shmem=1280, regs=usable - 1)
    if rows == 32:
        assert mem.read(packed, 32) == ref_q
        assert mem.read(scales, 8) == ref_ds
        assert mem.read(counter, 4) == bytes(4)
    actual = mem.get(out, np.float32, rows)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    print("PASS norm Q4_K", scale, rows, expected[:2])
