"""Check the SM61 (GP102 / Tesla P40) kernel pack and reference_sm61.py.

Run with `make test-core` in this directory (builds the objects first).

Offline, no GPU (default):
- KernelPackTests: every k_* stream of build/kernels_sm61.o round-trips
  through tools/sass-toolchain/pascal.py (decode -> text -> assemble) and
  matches the byte counts sass_sm61.inc declares.
- ReferenceTests: the reference_sm61.py replicas are self-consistent and
  equal reference_sm37.py (same names, same contract) — bitwise on the
  integer-driven paths (embed, matvec, 4w, argmax), within 1e-5 relative
  on the transcendental paths (rmsnorm, swiglu, norm_rope, fused), the
  tolerance contract of the task-3 brief.

GPU-compare tests (task-3 brief Steps 4/6) are WRITTEN and SKIP by
default: hardware gate deferred (GR ctxgen blocker, see task-2-report.md).
They compare kernel SASS output against reference_sm61.py with the same
tolerance contract. Set SM61_GPU_GATE_OK=1 to attempt them; they then
require the GPU launch harness (lands with the Task-4 engine) and FAIL
LOUDLY if it is absent — they never pass without running on the GPU.
"""
import os
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent.parent / "tools" / "sass-toolchain"
SM37 = HERE.parent.parent / "sm37"
BUILD = HERE / "build"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SM37))

from images import read_image  # noqa: E402
import pascal  # noqa: E402

try:
    import numpy as np
    import reference_sm61 as ref
    import reference_sm37 as ref37
except ImportError:          # NumPy missing: the reference tests skip
    np = None

KERNELS = ["k_embed_dequant", "k_rmsnorm", "k_matvec_q8_0", "k_matvec_q8_0_4w",
           "k_argmax_p1", "k_argmax_p2", "k_matvec_swiglu_q8_0",
           "k_fused_qk_rope_gqa"]
# Byte counts sass_sm61.inc declares per kernel (SM61_K_*_SIZE).
SIZES = {"k_embed_dequant": 448, "k_rmsnorm": 3712, "k_matvec_q8_0": 1664,
         "k_matvec_q8_0_4w": 1856, "k_argmax_p1": 1600, "k_argmax_p2": 640,
         "k_matvec_swiglu_q8_0": 2688, "k_fused_qk_rope_gqa": 6528,
         "k_smoke": 128}

# Task 4: parse the declared SASS streams straight out of the committed
# .inc files so the object's bytes can be checked against the source of
# truth (macro words), not just a size table. Spans may include 256-byte
# alignment padding after the declared stream (prefill kernels).
def declared_streams():
    """(streams, stub): {kernel_name: bytes} from the K_*_SASS macros of the
    committed .incs; stub = the shared EXIT-only stream (None if absent)."""
    import re
    streams, stub = {}, None
    for inc in ("sass_sm61.inc", "sass_prefill_sm61.inc", "sass_decode_sm61.inc"):
        text = (HERE / inc).read_text()
        for m in re.finditer(r"%macro (K_\w+?)_SASS 0\n(.*?)%endmacro", text, re.S):
            macro, body = m.group(1), m.group(2)
            data = b"".join(int(w, 16).to_bytes(8, "little")
                            for w in re.findall(r"dq (0x[0-9a-fA-F]{16})", body))
            if macro == "K_STUB":
                stub = data
            elif data:
                # macro group is e.g. "K_QK_NORM_ROPE_KV_BATCH" (no _SASS)
                streams["k_" + macro[len("K_"):].lower()] = data
    return streams, stub

GATE_MSG = "hardware gate deferred (GR ctxgen blocker, see task-2-report.md)"
GPU_OK = os.environ.get("SM61_GPU_GATE_OK") == "1"


def kernel_bytes():
    """{name: bytes} for each k_* entry of the NASM object, address order."""
    image = read_image(BUILD / "kernels_sm61.o")
    bounds = [start for start, _ in image.entries] + [len(image.data)]
    return {name: image.data[bounds[i]:bounds[i + 1]]
            for i, (_, name) in enumerate(image.entries)}


class KernelPackTests(unittest.TestCase):
    @unittest.skipUnless((BUILD / "kernels_sm61.o").exists(),
                         "run `make` first (make test-core does)")
    def test_all_kernels_present_and_sized(self):
        # Spans are >= the declared stream size: task-4 kernels are followed
        # by 256B alignment padding (align 256 before the next k_* label).
        # The EXACT byte contract is enforced by
        # test_streams_match_declared_macros against the committed .inc macros.
        ks = kernel_bytes()
        for name in SIZES:
            self.assertIn(name, ks)
            self.assertGreaterEqual(len(ks[name]), SIZES[name], name)
            self.assertEqual(len(ks[name]) % 8, 0, name)

    @unittest.skipUnless((BUILD / "kernels_sm61.o").exists(),
                         "run `make` first (make test-core does)")
    def test_streams_match_declared_macros(self):
        """Each object span begins with the exact byte stream the committed
        .inc macros declare (spans may carry 256B alignment padding after)."""
        streams, stub = declared_streams()
        self.assertTrue(streams)
        ks = kernel_bytes()
        checked = 0
        for name, data in streams.items():
            if name not in ks:
                continue
            self.assertEqual(ks[name][:len(data)], data, name)
            self.assertGreaterEqual(len(ks[name]), len(data), name)
            checked += 1
        if stub is not None:
            # every stub symbol's span starts with the stub stream; alias
            # pairs share one address, and read_image de-dups same-address
            # symbols (nm order decides which name survives) -> accept either
            stub_groups = [
                ("k_rmsnorm_quant_q8_batch",), ("k_quant_q8_batch",),
                ("k_swiglu_quant_q8_batch",), ("k_gemm_imma_q8_0",),
                ("k_gemm_imma_64x128_q8_0",), ("k_gemm_imma_16x16_sk4_q8_0",),
                ("k_causal_gqa_hmma_batch",), ("k_causal_gqa_hmma_batch_f16",),
                ("k_causal_gqa_hmma_batch_outf16",),
                ("k_causal_gqa_hmma_batch_f16_outf16",),
                ("k_gemm_q8_0_hmma_sm70",),
                ("k_gemm_q4_k_hmma_sm86", "k_gemm_q4_k_hmma_64x128"),
                ("k_gemm_q6_k_hmma_sm86", "k_gemm_q6_k_hmma_64x128"),
            ]
            for group in stub_groups:
                names = [n for n in group if n in ks]
                self.assertTrue(names, "no stub symbol of %s in object" % (group,))
                for name in names:
                    self.assertEqual(ks[name][:len(stub)], stub, name)
                checked += 1
        self.assertGreaterEqual(checked, len(streams))

    @unittest.skipUnless((BUILD / "kernels_sm61.o").exists(),
                         "run `make` first (make test-core does)")
    def test_streams_round_trip_through_pascal(self):
        for name, data in kernel_bytes().items():
            ops = list(pascal.instructions(data))
            self.assertTrue(ops, name)
            text = "\n".join(op.text() for op in ops)
            self.assertEqual(pascal.assemble(text), data,
                             "%s: textual round trip lost bits" % name)


@unittest.skipUnless(np, "NumPy is needed for the reference tests")
class ReferenceTests(unittest.TestCase):
    """reference_sm61.py self-consistency + equality with reference_sm37.py
    where the names match (the two packs share the mathematical contract)."""

    def test_embed_bitwise(self):
        rng = np.random.default_rng(7)
        data, q, s = ref.q8_rows(rng, 3, 512)
        self.assertEqual(data.shape, (3, 512 + 512 // 16))
        for t in range(3):
            for dim in (128, 512):
                a = ref.embed(q, s, t, dim)
                b = ref37.embed(q, s, t, dim)
                self.assertEqual(a.dtype, np.float32)
                self.assertEqual(a.tobytes(), b.tobytes())
                # contract: out[i] = q[token][i] * scale[i/32], one rounding
                w = q[t, :dim].astype(np.float32)
                sc = s[t, np.arange(dim) // 32].astype(np.float32)
                self.assertTrue(np.allclose(a, w * sc, rtol=0, atol=0)
                                or np.array_equal(ref.as_u32(a), ref.as_u32(ref.mul(w, sc))))

    def test_rmsnorm_rel_1e5(self):
        rng = np.random.default_rng(11)
        dim = 1024
        x = rng.standard_normal(dim).astype(np.float32)
        w = (1.0 + 0.1 * rng.standard_normal(dim)).astype(np.float32)
        a = ref.rmsnorm(x, w, 1e-6, np.float32(1.0 / dim))
        b = ref37.rmsnorm(x, w, 1e-6, np.float32(1.0 / dim))
        self.assertEqual(a.shape, (dim,))
        self.assertLessEqual(np.max(np.abs(a - b) / np.abs(b)), 1e-5)
        # self-consistency: constant input c -> out = w * sign(c) (within eps)
        c = np.float32(2.5)
        y = ref.rmsnorm(np.full(dim, c, np.float32), w, 1e-6, np.float32(1.0 / dim))
        self.assertLessEqual(np.max(np.abs(y - w * np.sign(c)) / np.abs(w)), 1e-3)

    def test_matvec_bitwise(self):
        rng = np.random.default_rng(13)
        for rows, k in ((2, 256), (1, 1024)):
            data, q, s = ref.q8_rows(rng, rows, k)
            x = rng.standard_normal(k).astype(np.float32)
            for y_old in (None, rng.standard_normal(rows).astype(np.float32)):
                a = ref.matvec(q, s, x, y_old)
                b = ref37.matvec(q, s, x, y_old)
                self.assertEqual(a.shape, (rows,))
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_matvec_4w_bitwise(self):
        rng = np.random.default_rng(17)
        rows, k = 2, 2048          # K multiple of 1024
        data, q, s = ref.q8_rows(rng, rows, k)
        x = rng.standard_normal(k).astype(np.float32)
        a = ref.matvec_4w(q, s, x)
        b = ref37.matvec_4w(q, s, x)
        self.assertEqual(a.shape, (rows,))
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_matvec_swiglu_rel_1e5(self):
        rng = np.random.default_rng(19)
        rows, k = 2, 512
        dg, qg, sg = ref.q8_rows(rng, rows, k)
        du, qu, su = ref.q8_rows(rng, rows, k)
        x = rng.standard_normal(k).astype(np.float32)
        a = ref.matvec_swiglu(qg, sg, qu, su, x)
        b = ref37.matvec_swiglu(qg, sg, qu, su, x)
        self.assertEqual(a.shape, (rows,))
        self.assertLessEqual(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30)), 1e-5)
        # silu sanity: silu(0) = 0, and silu(10) tracks 10 * sigmoid(10)
        self.assertEqual(float(ref.silu(np.float32(0.0))), 0.0)
        self.assertAlmostEqual(float(ref.silu(np.float32(10.0))),
                               float(10.0 / (1.0 + np.exp(-10.0))), delta=1e-4)

    def test_argmax_bitwise(self):
        rng = np.random.default_rng(23)
        cases = [rng.standard_normal(4096).astype(np.float32),
                 np.zeros(4096, np.float32),                       # all tied -> 0
                 np.concatenate([[-np.inf], np.ones(4095, np.float32)]),
                 np.array([1.0, np.nan, 3.0, np.nan, 3.0], np.float32)]  # NaN skip, tie -> smallest
        for logits in cases:
            self.assertEqual(ref.argmax(logits), ref37.argmax(logits))
            va, ia = ref.argmax_blocks(logits)
            vb, ib = ref37.argmax_blocks(logits)
            self.assertEqual(va.tobytes(), vb.tobytes())
            self.assertEqual(ia.tobytes(), ib.tobytes())
            self.assertEqual(va.shape, (64,))

    def test_norm_rope_rel_1e5(self):
        rng = np.random.default_rng(29)
        x = rng.standard_normal(128).astype(np.float32)
        w = (1.0 + 0.1 * rng.standard_normal(128)).astype(np.float32)
        cos, sin = np.cos(np.arange(64, dtype=np.float32)), np.sin(np.arange(64, dtype=np.float32))
        for has_norm in (False, True):
            a = ref.norm_rope(x, w, cos, sin, has_norm, 1e-6, np.float32(1 / 128))
            b = ref37.norm_rope(x, w, cos, sin, has_norm, 1e-6, np.float32(1 / 128))
            self.assertEqual(a.shape, (128,))
            self.assertLessEqual(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30)), 1e-5)

    def test_fused_rel_1e5(self):
        rng = np.random.default_rng(31)
        n_heads, n_kv, max_seq, pos, group = 4, 2, 8, 5, 2
        q = rng.standard_normal((n_heads, 128)).astype(np.float32)
        k = rng.standard_normal((n_kv, 128)).astype(np.float32)
        v = rng.standard_normal((n_kv, 128)).astype(np.float32)
        qn = (1.0 + 0.1 * rng.standard_normal(128)).astype(np.float32)
        kn = (1.0 + 0.1 * rng.standard_normal(128)).astype(np.float32)
        kc = rng.standard_normal((n_kv, max_seq, 128)).astype(np.float32) * 0.1
        vc = rng.standard_normal((n_kv, max_seq, 128)).astype(np.float32) * 0.1
        ang = np.arange(max_seq * 64, dtype=np.float32) * 0.01
        cos, sin = np.cos(ang).reshape(max_seq, 64), np.sin(ang).reshape(max_seq, 64)
        # gqa_recip is the kernel's 16.16 fixed-point reciprocal, as an int
        # (same contract as the SM37 replica: (h * recip & 0xffffffff) >> 16)
        recip = -(-65536 // group)
        args = (q, k, v, qn, kn, kc, vc, cos, sin, pos,
                recip, group, np.float32(0.125),
                np.float32(1e-6), np.float32(1 / 128), True)
        a_out, a_kc, a_vc = ref.fused_qk_rope_gqa(*args)
        b_out, b_kc, b_vc = ref37.fused_qk_rope_gqa(*args)
        self.assertEqual(a_out.shape, (n_heads, 128))
        self.assertLessEqual(np.max(np.abs(a_out - b_out) / np.maximum(np.abs(b_out), 1e-30)), 1e-5)
        self.assertEqual(a_kc.tobytes(), b_kc.tobytes())   # cache writes: integer-exact copy
        self.assertEqual(a_vc.tobytes(), b_vc.tobytes())
        # the primary head of each group wrote the rotated k at pos
        self.assertFalse(np.array_equal(a_kc[0, pos], kc[0, pos]))


class ReferenceDecodeTests(unittest.TestCase):
    """Task-4 decode-extra references: run reference_decode_sm61.py's own
    __main__ self-test as a subprocess (offline, no GPU needed)."""

    def test_reference_decode_self_test(self):
        import subprocess
        r = subprocess.run([sys.executable, "-B",
                            str(HERE / "reference_decode_sm61.py")],
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertIn("PASSED", r.stdout)


class PrefillGemmReferenceTests(unittest.TestCase):
    """Task-4 fix-round C1b: run reference_prefill_sm61.py's own __main__
    self-test as a subprocess (offline, no GPU needed). Covers the three
    DP4A prefill GEMM references (Q8_0/Q4_K/Q6_K) against f64 truth."""

    def test_reference_prefill_self_test(self):
        import subprocess
        r = subprocess.run([sys.executable, "-B",
                            str(HERE / "reference_prefill_sm61.py")],
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertIn("ALL OK", r.stdout)


class GpuKernelTests(unittest.TestCase):
    """Kernel SASS output vs reference_sm61.py on the GPU, per the brief's
    tolerance contract: bitwise for integer paths, <=1e-5 relative for
    transcendentals. GATED: skipped unless SM61_GPU_GATE_OK=1, because the
    hardware gate is deferred (GR ctxgen blocker, see task-2-report.md).
    When enabled they require the launch harness (Task-4 engine) and fail
    loudly without it — never a silent pass."""

    @staticmethod
    def run_gpu_kernel(name, params, grid, block, shmem, outputs):
        raise NotImplementedError(
            "GPU launch harness not implemented (lands with the Task-4 engine); "
            "refusing to fabricate a result")

    def _compare(self, gpu, want, bitwise):
        gpu = np.asarray(gpu, np.float32)
        self.assertEqual(gpu.shape, want.shape)
        if bitwise:
            self.assertEqual(ref.as_u32(gpu).tobytes(), ref.as_u32(want).tobytes())
        else:
            rel = np.abs(gpu - want) / np.maximum(np.abs(want), 1e-30)
            self.assertLessEqual(np.max(rel), 1e-5)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_embed_dequant(self):
        rng = np.random.default_rng(101)
        data, q, s = ref.q8_rows(rng, 1, 512)
        want = ref.embed(q, s, 0, 512)
        out = np.zeros(512, np.float32)
        self.run_gpu_kernel("k_embed_dequant", [data.ctypes.data, out.ctypes.data,
                                                np.array([0], np.uint32).ctypes.data,
                                                np.array([512], np.uint32).ctypes.data,
                                                np.array([len(data)], np.uint32).ctypes.data],
                            (2, 1, 1), (256, 1, 1), 0, out)
        self._compare(out, want, bitwise=True)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_rmsnorm(self):
        rng = np.random.default_rng(103)
        dim = 1024
        x = rng.standard_normal(dim).astype(np.float32)
        w = (1.0 + 0.1 * rng.standard_normal(dim)).astype(np.float32)
        want = ref.rmsnorm(x, w, 1e-6, np.float32(1.0 / dim))
        out = np.zeros(dim, np.float32)
        self.run_gpu_kernel("k_rmsnorm", [out.ctypes.data, x.ctypes.data, w.ctypes.data,
                                          np.array([dim], np.uint32).ctypes.data,
                                          np.array([1e-6], np.float32).ctypes.data,
                                          np.array([1.0 / dim], np.float32).ctypes.data],
                            (1, 1, 1), (256, 1, 1), 36, out)
        self._compare(out, want, bitwise=False)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_matvec_q8_0(self):
        rng = np.random.default_rng(107)
        rows, k = 4, 1024
        data, q, s = ref.q8_rows(rng, rows, k)
        x = rng.standard_normal(k).astype(np.float32)
        want = ref.matvec(q, s, x)
        out = np.zeros(rows, np.float32)
        self.run_gpu_kernel("k_matvec_q8_0",
                            [out.ctypes.data, data.ctypes.data, x.ctypes.data,
                             np.array([rows], np.uint32).ctypes.data,
                             np.array([k], np.uint32).ctypes.data,
                             np.array([len(data)], np.uint32).ctypes.data,
                             np.array([0], np.uint32).ctypes.data],
                            (1, 1, 1), (128, 1, 1), 0, out)
        self._compare(out, want, bitwise=True)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_matvec_q8_0_4w(self):
        rng = np.random.default_rng(109)
        rows, k = 2, 2048
        data, q, s = ref.q8_rows(rng, rows, k)
        x = rng.standard_normal(k).astype(np.float32)
        want = ref.matvec_4w(q, s, x)
        out = np.zeros(rows, np.float32)
        self.run_gpu_kernel("k_matvec_q8_0_4w",
                            [out.ctypes.data, data.ctypes.data, x.ctypes.data,
                             np.array([rows], np.uint32).ctypes.data,
                             np.array([k], np.uint32).ctypes.data,
                             np.array([len(data)], np.uint32).ctypes.data,
                             np.array([0], np.uint32).ctypes.data],
                            (rows, 1, 1), (128, 1, 1), 16, out)
        self._compare(out, want, bitwise=True)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_matvec_swiglu_q8_0(self):
        rng = np.random.default_rng(113)
        rows, k = 4, 512
        dg, qg, sg = ref.q8_rows(rng, rows, k)
        du, qu, su = ref.q8_rows(rng, rows, k)
        x = rng.standard_normal(k).astype(np.float32)
        want = ref.matvec_swiglu(qg, sg, qu, su, x)
        out = np.zeros(rows, np.float32)
        self.run_gpu_kernel("k_matvec_swiglu_q8_0",
                            [out.ctypes.data, dg.ctypes.data, x.ctypes.data,
                             np.array([rows], np.uint32).ctypes.data,
                             np.array([k], np.uint32).ctypes.data,
                             np.array([len(dg)], np.uint32).ctypes.data,
                             np.array([0], np.uint32).ctypes.data,
                             du.ctypes.data],
                            (1, 1, 1), (128, 1, 1), 0, out)
        self._compare(out, want, bitwise=False)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_argmax(self):
        rng = np.random.default_rng(127)
        logits = rng.standard_normal(4096).astype(np.float32)
        want = ref.argmax(logits)
        scratch = np.zeros((64, 2), np.float32)
        state = np.zeros(2, np.float32)
        self.run_gpu_kernel("k_argmax_p1",
                            [logits.ctypes.data, scratch.ctypes.data,
                             np.array([4096], np.uint32).ctypes.data],
                            (64, 1, 1), (256, 1, 1), 64, scratch)
        self.run_gpu_kernel("k_argmax_p2",
                            [scratch.ctypes.data, state.ctypes.data],
                            (1, 1, 1), (32, 1, 1), 0, state)
        self.assertEqual(int(np.asarray(state, np.uint32)[1]), want)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_fused_qk_rope_gqa(self):
        rng = np.random.default_rng(131)
        n_heads, n_kv, max_seq, pos, group = 4, 2, 8, 5, 2
        q = rng.standard_normal((n_heads, 128)).astype(np.float32)
        k = rng.standard_normal((n_kv, 128)).astype(np.float32)
        v = rng.standard_normal((n_kv, 128)).astype(np.float32)
        qn = (1.0 + 0.1 * rng.standard_normal(128)).astype(np.float32)
        kn = (1.0 + 0.1 * rng.standard_normal(128)).astype(np.float32)
        kc = rng.standard_normal((n_kv, max_seq, 128)).astype(np.float32) * 0.1
        vc = rng.standard_normal((n_kv, max_seq, 128)).astype(np.float32) * 0.1
        ang = np.arange(max_seq * 64, dtype=np.float32) * 0.01
        cos, sin = np.ascontiguousarray(np.cos(ang).reshape(max_seq, 64)), \
            np.ascontiguousarray(np.sin(ang).reshape(max_seq, 64))
        # gqa_recip is the kernel's 16.16 fixed-point reciprocal, as an int
        # (same contract as test_fused_rel_1e5 / reference_sm37)
        recip = -(-65536 // group)
        want, _, _ = ref.fused_qk_rope_gqa(q, k, v, qn, kn, kc, vc, cos, sin, pos,
                                           recip, group,
                                           np.float32(0.125), np.float32(1e-6),
                                           np.float32(1 / 128), True)
        out = np.zeros((n_heads, 128), np.float32)
        kc2, vc2 = kc.copy(), vc.copy()
        # state[0] = scratch u32, state[1] (byte +4) = pos u32 (kernel ABI)
        state = np.array([0, pos], np.uint32)
        # 20-param ABI (0x140..0x1d8, struct <11QIIfffIIQQ): pos lives in
        # state[1]; kv_head_stride = bytes per kv head = max_seq * 128 * 4;
        # p_px_q8/p_px_sc = 0 -> fp32 att_out path (task-4 fused Q8_1 out)
        self.run_gpu_kernel("k_fused_qk_rope_gqa",
                            [out.ctypes.data, q.ctypes.data, k.ctypes.data,
                             v.ctypes.data, qn.ctypes.data, kn.ctypes.data,
                             kc2.ctypes.data, vc2.ctypes.data,
                             cos.ctypes.data, sin.ctypes.data, state.ctypes.data,
                             np.array([max_seq * 128 * 4], np.uint32).ctypes.data,
                             np.array([recip], np.uint32).ctypes.data,
                             np.array([0.125], np.float32).ctypes.data,
                             np.array([1e-6], np.float32).ctypes.data,
                             np.array([1 / 128], np.float32).ctypes.data,
                             np.array([group], np.uint32).ctypes.data,
                             np.array([1], np.uint32).ctypes.data,
                             np.zeros(1, np.uint64).ctypes.data,
                             np.zeros(1, np.uint64).ctypes.data],
                            (n_heads, 1, 1), (512, 1, 1), 9856, out)
        self._compare(out, want, bitwise=False)

    # ---- Task-4 fix-round C1b: DP4A prefill GEMMs (gated like the rest) ----

    @staticmethod
    def _gemm_params(W, X, B, M, K, stride, add_res, ldY, out):
        return [out.ctypes.data, W.ctypes.data, X.ctypes.data,
                np.zeros(1, np.uint64).ctypes.data,
                np.array([M], np.uint32).ctypes.data,
                np.array([K], np.uint32).ctypes.data,
                np.array([stride], np.uint32).ctypes.data,
                np.array([add_res], np.uint32).ctypes.data,
                np.array([ldY], np.uint32).ctypes.data,
                np.array([1], np.uint32).ctypes.data]

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_gemm_q8_0_dp4a(self):
        import reference_prefill_sm61 as pf
        rng = np.random.default_rng(211)
        B, M, K = 4, 64, 128
        n_blk = K // 32
        stride = n_blk * 34
        W = bytearray()
        for m in range(M):
            for blk in range(n_blk):
                d = pf._rand_f16(rng, 1, 0.05, 0.5)[0]
                W += np.array([d], np.float16).tobytes()
                W += rng.integers(-128, 128, 32).astype(np.int8).tobytes()
        W = np.frombuffer(bytes(W), np.uint8)
        X = pf._pack_f16(pf._rand_f16(rng, B * K))
        want = pf.ref_gemm_q8_0(W, X, B, M, K, stride, 0, 0)
        out = np.zeros(B * M, np.float32)
        self.run_gpu_kernel("k_gemm_q8_0_dp4a",
                            self._gemm_params(W, X, B, M, K, stride, 0, 0, out),
                            ((B + 63) // 64, (M + 63) // 64, 1), (256, 1, 1), 5376, out)
        self._compare(out.reshape(B, M), want, bitwise=False)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_gemm_q4_k_dp4a(self):
        import reference_prefill_sm61 as pf
        rng = np.random.default_rng(212)
        B, M, K = 4, 100, 512          # M % 64 != 0: tail masking path
        n_sb = K // 256
        stride = n_sb * 144
        W = bytearray()
        for m in range(M):
            for sb in range(n_sb):
                W += np.array([pf._rand_f16(rng, 1, 0.02, 0.3)[0]], np.float16).tobytes()
                W += np.array([pf._rand_f16(rng, 1, 0.01, 0.2)[0]], np.float16).tobytes()
                W += rng.integers(0, 256, 12).astype(np.uint8).tobytes()
                W += rng.integers(0, 256, 128).astype(np.uint8).tobytes()
        W = np.frombuffer(bytes(W), np.uint8)
        X = pf._pack_f16(pf._rand_f16(rng, B * K))
        want = pf.ref_gemm_q4_k(W, X, B, M, K, stride, 0, 0)
        out = np.zeros(B * M, np.float32)
        self.run_gpu_kernel("k_gemm_q4_k_dp4a",
                            self._gemm_params(W, X, B, M, K, stride, 0, 0, out),
                            ((B + 63) // 64, (M + 63) // 64, 1), (256, 1, 1), 44800, out)
        self._compare(out.reshape(B, M), want, bitwise=False)

    @unittest.skipUnless(GPU_OK, GATE_MSG)
    def test_gpu_gemm_q6_k_dp4a(self):
        import reference_prefill_sm61 as pf
        rng = np.random.default_rng(213)
        B, M, K = 4, 64, 512
        n_sb = K // 256
        stride = n_sb * 210
        W = bytearray()
        for m in range(M):
            for sb in range(n_sb):
                W += rng.integers(0, 256, 128).astype(np.uint8).tobytes()   # ql
                W += rng.integers(0, 256, 64).astype(np.uint8).tobytes()    # qh
                W += rng.integers(-128, 128, 16).astype(np.int8).tobytes()  # int8 scales
                W += np.array([pf._rand_f16(rng, 1, 0.02, 0.3)[0]], np.float16).tobytes()
        W = np.frombuffer(bytes(W), np.uint8)
        X = pf._pack_f16(pf._rand_f16(rng, B * K))
        want = pf.ref_gemm_q6_k(W, X, B, M, K, stride, 0, 0)
        out = np.zeros(B * M, np.float32)
        self.run_gpu_kernel("k_gemm_q6_k_dp4a",
                            self._gemm_params(W, X, B, M, K, stride, 0, 0, out),
                            ((B + 63) // 64, (M + 63) // 64, 1), (256, 1, 1), 47104, out)
        self._compare(out.reshape(B, M), want, bitwise=False)


if __name__ == "__main__":
    unittest.main()