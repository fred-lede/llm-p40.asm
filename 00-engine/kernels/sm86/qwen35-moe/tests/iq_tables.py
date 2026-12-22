"""Extract only the fixed GGML codebooks for an opt-in SM86 build.

Use ggml/src/ggml-common.h from llama.cpp (MIT, the ggml authors).
No compiler, generated CUDA, runtime file reads or function calls to GGML.
"""
import re
import sys
from pathlib import Path

TABLES = [
    ("ksigns_iq2xs", 128, 1),
    ("iq2xxs_grid", 256, 8),
    ("iq2xs_grid", 512, 8),
    ("iq2s_grid", 1024, 8),
    ("iq3xxs_grid", 256, 4),
    ("iq3s_grid", 512, 4),
    ("iq1s_grid", 2048, 8),
]


def tables(header):
    for name, count, width in TABLES:
        marker = f"GGML_TABLE_BEGIN(uint{width*8}_t, {name}, "
        body = header.split(marker, 1)[1].split(")", 1)[1].split("GGML_TABLE_END()", 1)[0]
        values = re.findall(r"0x[0-9a-fA-F]+|[0-9]+", body)
        if len(values) != count:
            raise ValueError(f"{name}: expected {count} entries, got {len(values)}")
        yield b"".join(int(v, 0).to_bytes(width, "little") for v in values)


if __name__ == "__main__":
    header = Path(sys.argv[1]).read_text()
    data = b"".join(tables(header))
    if "--xs" in sys.argv:
        # One little-endian pair for byte j: columns j and j+16 of a group.
        lut = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        data += bytes(z & 255 for high in lut for low in lut for z in (low, high))
        # Full eight-bit signs for IQ3_S, then the 128 parity-coded signs
        # from ksigns_iq2xs for the XXS and IQ2_XS grids.
        data += bytes(255 if mask & (1 << bit) else 0
                      for mask in [*range(256), *data[:128]] for bit in range(8))
    Path(sys.argv[2]).write_bytes(data)
