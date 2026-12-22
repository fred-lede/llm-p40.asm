"""Write a Qwen4-35B BF16 PLE companion GGUF without changing any weight bits.

Input is the standalone 128-shard ngram_embedding.safetensors, not the
FP8 checkpoint. Output goes beside a scratch copy of the original split 0.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def string(s):
    return struct.pack("<Q", len(s)) + s.encode("ascii")


def pack(source, first, output):
    with first.open("rb") as f:
        meta = f.read(1 << 20)
        magic, version, count = struct.unpack_from("<4sIQ", meta)
    if (magic, version, count) != (b"GGUF", 3, 911):
        raise ValueError("expected Qwen4-35B GSQ-RCO shard 0 with 911 tensors")
    with source.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if not 0 < size < 1 << 20:
            raise ValueError("invalid safetensors header length")
        data = json.loads(f.read(size))
        data.pop("__metadata__", None)
        start = f.tell()
        prefix = "model.language_model.layers.1.ple.ple_embedding."
        offsets = []
        width = 128
        rows = 1250028
        span = rows * width * 2
        for i in range(128):
            t = data.pop(f"{prefix}ngram_embedding.shard_{i}.weight")
            a, b = t["data_offsets"]
            if t["shape"] != [rows, width] or t["dtype"] != "BF16" or b-a != span:
                raise ValueError(f"invalid BF16 shard {i}")
            offsets.append(a)
        # Also bind the BF16 table to the original shard's hash function.
        end = 128 * span
        for key, n in (("head_offsets", 16), ("head_vocab_sizes", 16),
                       ("layer_multipliers", 3)):
            name = ("ngram_heads_" + key[5:]) if key.startswith("head_") else key
            t = data.pop(prefix + name)
            if (t["dtype"] != "I64" or t["shape"] != [n]
                    or t["data_offsets"] != [end, end+8*n]):
                raise ValueError(f"unexpected layout for {key}")
            f.seek(start + end)
            field = string("qwen4exp.ple." + key) + struct.pack("<IIQ", 9, 10, n)
            if field + f.read(8*n) not in meta:
                raise ValueError(f"PLE mismatch: {key}")
            end += 8*n
        if (data or sorted(offsets) != [i*span for i in range(128)]
                or source.stat().st_size != start + end):
            raise ValueError("expected a complete, contiguous BF16 table")
        header = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 3)
                  + string("split.no") + struct.pack("<IH", 2, 1)
                  + string("split.count") + struct.pack("<IH", 2, 2)
                  + string("split.tensors.count") + struct.pack("<Ii", 5, count+1)
                  + string("per_layer_token_embd.weight")
                  + struct.pack("<IQQIQ", 2, width, 128*rows, 30, 0))
        digest = hashlib.sha256()
        with output.open("xb") as out:
            out.write(header + bytes(-len(header) % 32))
            for off in offsets:
                f.seek(start + off)
                left = span
                while left:
                    chunk = f.read(min(left, 8 << 20))
                    if not chunk:
                        raise EOFError("short BF16 shard")
                    out.write(chunk)
                    digest.update(chunk)
                    left -= len(chunk)
        print(json.dumps(dict(rows=128*rows, row_bytes=256, type="BF16",
                              payload_sha256=digest.hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "first", "output"):
        parser.add_argument(arg, type=Path)
    pack(**vars(parser.parse_args()))
