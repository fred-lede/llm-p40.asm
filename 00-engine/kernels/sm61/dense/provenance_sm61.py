"""Byte-exact ptxas provenance for the SM61 kernel streams (review I1).

`audit_sass_sm61.py` checks opcode legality through pascal.py, whose FORMS
table is incomplete on CUDA 12.0 (unmatched words fall back to `.ctrl`).
This script closes that gap for every PTX-derived kernel: rebuild the stream
offline (ptxas -arch=sm_61 [-O0] -> raw first .text* section of the cubin --
the .inc mixes two ptxas generations, so either is accepted and recorded) and
require the linked .rodata bytes at the kernel's symbol offset to match
BYTE-FOR-BYTE, with any trailing span padding being canonical NOP words
(0x50b0000000070f00) or assembler gap filler (0x9090909090909090).

Kernels without a ptx/<name>.ptx counterpart (hand-written k_smoke, EXIT-only
stubs, symbol aliases) are reported as skipped, never as failures.

Wired into `make audit` (Makefile) so opcode legality no longer rests on
pascal.py alone. The hard gate stays `sass.py verify --arch SM61` (test-core).
"""
import argparse
import re
import struct
import subprocess
import sys
from pathlib import Path

NOP_WORD = 0x50B0000000070F00
FILLER_WORD = 0x9090909090909090   # assembler gap filler between aligned streams


def run(args):
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed: {r.stderr.strip()[:400]}")
    return r.stdout


def kernel_symbols(obj):
    """(pc -> name) for unique kernel stream starts, in address order."""
    out = run(["nm", "-ng", "--defined-only", obj])
    syms = [(int(pc, 16), name) for pc, name in
            re.findall(r"^([\da-fA-F]+) R (k_\w+)$", out, re.M)]
    by_pc = {}
    for pc, name in sorted(syms):
        by_pc.setdefault(pc, name)          # first name wins; aliases share pc
    return by_pc


def rodata(obj):
    """(.rodata bytes, .rodata size) of the linked object."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp = tf.name
    run(["objcopy", "-O", "binary", "-j", ".rodata", obj, tmp])
    data = Path(tmp).read_bytes()
    Path(tmp).unlink()
    secs = run(["readelf", "-S", "-W", obj])
    m = re.search(r"\]\s+\.rodata\s+PROGBITS\s+\S+\s+[0-9a-f]+\s+([0-9a-f]+)", secs)
    size = int(m.group(1), 16) if m else len(data)
    return data, size


def ptx_stream(ptx, flags):
    """Raw bytes of the first .text* section of `ptxas -arch=sm_61 <flags>`."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
        cubin = tf.name
    r = subprocess.run(["ptxas", "-arch=sm_61", *flags, ptx, "-o", cubin],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ptxas {ptx.name}: {r.stderr.strip()[:400]}")
    errs = [l for l in r.stderr.splitlines() if "error" in l.lower()]
    if errs:
        raise RuntimeError(f"ptxas {ptx.name}: {errs[0][:200]}")
    secs = run(["readelf", "-S", "-W", cubin])
    for line in secs.splitlines():
        m = re.search(r"\[\s*\d+\]\s+(\.text\S*)\s+PROGBITS\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)", line)
        if m:
            off, size = int(m.group(2), 16), int(m.group(3), 16)
            data = Path(cubin).read_bytes()
            Path(cubin).unlink()
            return data[off:off + size]
    Path(cubin).unlink()
    raise RuntimeError(f"no .text section in cubin for {ptx.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("object", type=Path, default=Path("build/kernels_sm61.o"))
    ap.add_argument("--ptxdir", type=Path, default=Path("ptx"))
    args = ap.parse_args()

    by_pc = kernel_symbols(args.object)
    raw, raw_size = rodata(args.object)
    pcs = sorted(by_pc)
    next_pc = {pc: (pcs[i + 1] if i + 1 < len(pcs) else raw_size)
               for i, pc in enumerate(pcs)}

    ptx_files = sorted(args.ptxdir.glob("*.ptx"))
    checked = skipped_alias = 0
    counts = {}
    failures = []
    for ptx in ptx_files:
        sym = ptx.stem if ptx.stem.startswith("k_") else "k_" + ptx.stem
        # resolve the symbol name to a stream start pc (aliases share the
        # primary's pc; prefer the name that owns the stream)
        cand = [pc for pc in pcs if by_pc[pc] == sym]
        if not cand:
            out = run(["nm", "-ng", "--defined-only", str(args.object)])
            all_syms = {name: int(pc, 16) for pc, name in
                        re.findall(r"^([\da-fA-F]+) R (k_\w+)$", out, re.M)}
            if sym in all_syms and all_syms[sym] in next_pc:
                skipped_alias += 1
                continue
            if sym not in all_syms:
                failures.append(f"{ptx.name}: no kernel symbol {sym} in {args.object}")
                continue
        pc = cand[0] if cand else all_syms[sym]
        span = raw[pc:next_pc[pc]]
        # The .inc mixes two ptxas generations (early sections: default opt;
        # q4k/prefill/decode-extra sections: -O0). Accept a byte-exact match
        # against either, and record which family produced it.
        hit = None
        for flags in ((), ("-O0",)):
            try:
                blob = ptx_stream(ptx, flags)
            except RuntimeError:
                continue
            if len(blob) <= len(span) and span[:len(blob)] == blob:
                hit = flags
                break
        if hit is None:
            failures.append(f"{sym}: .rodata stream at {pc:#x} matches neither "
                            f"ptxas default nor -O0 output (span {len(span)}B)")
            continue
        checked += 1
        fam = "-O0" if hit else "default"
        counts[fam] = counts.get(fam, 0) + 1
        pad = span[len(blob):]
        if len(pad) % 8 or any(struct.unpack("<Q", pad[i:i + 8])[0] not in
                               (NOP_WORD, FILLER_WORD)
                               for i in range(0, len(pad), 8)):
            failures.append(f"{sym}: non-NOP padding after stream at {pc:#x} "
                            f"({len(pad)}B)")
    # report kernels in the object with no ptx counterpart
    covered = {p.stem if p.stem.startswith("k_") else "k_" + p.stem for p in ptx_files}
    no_ptx = sorted(n for p, n in by_pc.items() if n not in covered)
    print(f"provenance: {checked}/{len(ptx_files)} ptx streams byte-exact vs "
          f"{args.object} (families: "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + "); "
          f"{skipped_alias} alias-only names skipped; "
          f"{len(no_ptx)} object kernels without ptx (hand-written/stub/alias): "
          + (", ".join(no_ptx) if no_ptx else "-"))
    if failures:
        print("PROVENANCE FAILURES:", file=sys.stderr)
        for f in failures:
            print("  " + f, file=sys.stderr)
        sys.exit(1)
    print("PROVENANCE OK")


if __name__ == "__main__":
    main()
