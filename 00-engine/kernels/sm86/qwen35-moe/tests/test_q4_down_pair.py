"""Compare routed Down outputs and activation reads against the stock SM86 kernel."""
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/sass-toolchain"))
import sm86_emu as emu
from sass_emu import Kernels as FunctionalKernels


class Activations(emu.Memory):
    start = end = 0

    def read(self, va, n):
        if self.start <= va < self.end:
            assert n == 16
            self.loads[va] += 1
        return super().read(va, n)


def check(kernels, batch, token, tile, regs=64):
    rng = np.random.default_rng(100 * batch + token)
    mem = Activations()
    ids = np.tile(np.array([255, 4, 0, 2, 9, 1, 17, 8], '<u4'), (batch, 1))
    if token or tile == 255:
        ids[token] = [0, 255, 4, 255, 1, 7, 4, 13]
    probs = rng.random((batch, 8), dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    sid, prob = mem.put(ids), mem.put(probs)
    row = tile * 8
    w = mem.alloc(256 * 2048 * 288)
    for expert in np.unique(ids[token]):
        data = rng.integers(256, size=(8, 2, 144), dtype=np.uint8)
        data[:, :, :4] = rng.uniform(.001, .02, size=(8, 2, 2)).astype('<f2').view('u1')
        mem.write(w + (int(expert) * 2048 + row) * 288, data)
    x = mem.put(rng.normal(size=(batch, 8, 512)).astype('<f4'))
    mem.start, mem.end = x, x + batch * 8 * 2048

    def run(name, rows):
        y = mem.zeros(batch * 2048 * 4, fill=255)
        args = struct.pack('<5Q5I', w, x, y, sid, prob, 2048, 512, 288, 8, 0)
        mem.loads = Counter()
        ctas = [(i, token, 0) for i in range(row // rows, (row + 8) // rows)]
        kernels.launch(name, (2048 // rows, batch), 128, args, mem, regs=regs, ctas=ctas)
        start = x + token * 8 * 2048
        assert mem.loads == {a: 32 // rows for a in range(start, start + 8 * 2048, 16)}
        result = mem.get(y, '<u4', batch * 2048)
        first = token * 2048 + row
        assert np.all(result[:first] == 0xffffffff) and np.all(result[first + 8:] == 0xffffffff)
        values = result[first:first + 8]
        assert np.isfinite(values.view('<f4')).all()
        return values

    reference = run('k_moe_down_q4k_accum', 4)
    actual = run('k_q4_down_pair', 8)
    np.testing.assert_array_equal(actual, reference)


if __name__ == '__main__':
    build = Path(sys.argv[1])
    # Check the public caller references the kernel we exercise, not just an unused definition.
    refs = subprocess.check_output(['nm', '-u', build / 'main.o'], text=True).split()
    assert {'k_q4_down_pair', 'k_moe_down_q4k_accum'} <= set(refs)
    kernels = emu.Kernels.from_object(build / 'kernels.o', emu.DENSE_MACRO_FILES)
    for case in [(2, 0, 0), (2, 1, 255), (5, 2, 127), (8, 7, 255)]:
        check(kernels, *case)

    # This emulator enforces the maximum usable register index. Retain
    # the SM86 launch margin (dense/README.md).
    bounded = FunctionalKernels.from_object(build / 'kernels.o')
    check(bounded, 2, 1, 255, regs=64 - 4)
    print('Q4_K Down: paired rows match stock bit for bit and halve activation loads')
