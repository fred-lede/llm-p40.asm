"""Check the linked Pascal SM61 instruction stream layout and stubs.

Ported from kernels/sm70/dense/audit_sass_sm70.py (sm70 audit pattern,
brief Step 4), adapted to the SM61 toolchain model:

  - SM61 uses 8-byte instruction slots (pascal.py / sass.py verify
    --arch SM61), vs sm70's 16-byte; the sm70 scoreboard/stall/latency
    checks encode the Volta 16-byte control layout and are DROPPED here
    (SM61 scheduling is verified by ptxas + the sass-toolchain verify
    pass in `make test-core`).
  - nvdisasm -b SM61 runs on the WHOLE linked .rodata image (deterministic
    result). Its raw mode reports "Unrecognized operation for functional
    unit 'uC'" on some words of long runs of the canonical NOP padding
    0x50b0000000070f00 (the exact encoding ptxas emits and pascal.py
    decodes as NOP); nvdisasm slice mode on sub-ranges is NOT used
    because it aborts erratically ("Unaligned instruction found") even on
    tiny valid windows. The audit accepts an nvdisasm error ONLY at an
    address whose raw word is that NOP constant; every other word must
    decode cleanly.
  - Kept from sm70: linked-image containment, exported-symbol
    classification (real kernels vs EXIT-only stubs vs aliases), and
    illegal-opcode rejection via the pascal.py SM61 oracle.
"""
import argparse
from pathlib import Path
import glob
import os
import re
import shutil
import subprocess
import tempfile

NOP_WORD = 0x50B0000000070F00


def _find_nvdisasm():
    env = os.environ.get("NVDISASM")
    if env:
        return env
    found = shutil.which("nvdisasm")
    if found:
        return found
    for pat in ("/usr/local/cuda-12*/bin/nvdisasm", "/usr/local/cuda/bin/nvdisasm"):
        matches = sorted(glob.glob(pat), reverse=True)
        if matches:
            return matches[0]
    return "nvdisasm"


NVDISASM = _find_nvdisasm()


def output(*args):
    return subprocess.check_output(args, text=True)


def kernel_entries(obj):
    symbols = output("nm", "-ng", "--defined-only", obj)
    return [(int(pc, 16), name) for pc, name in
            re.findall(r"^([\da-fA-F]+) R (k_\w+)$", symbols, re.M)]


def audit(obj, executable):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "sass-toolchain"))
    import pascal

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rodata.bin"
        output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
        raw = path.read_bytes()
        output("objcopy", "-O", "binary", "-j", ".rodata", executable, path)
        if path.read_bytes().count(raw) != 1:
            raise ValueError("linked image does not contain the complete kernel section")
        path.write_bytes(raw)
        r = subprocess.run([NVDISASM, "-b", "SM61", str(path)],
                           capture_output=True, text=True)

    # 1) every nvdisasm error must sit on the canonical NOP padding word
    err_addrs = [int(a, 16) for a in re.findall(r"at address 0x([0-9a-f]+)", r.stderr)]
    for a in err_addrs:
        if int.from_bytes(raw[a:a + 8], "little") != NOP_WORD:
            raise ValueError(f"nvdisasm -b SM61 error at {a:#x} on a NON-NOP word: "
                             f"{raw[a:a + 8].hex()} :: " + r.stderr.strip()[:200])
    other_errs = [l for l in r.stderr.splitlines()
                  if ("error" in l.lower() or "Unaligned" in l)
                  and "at address" not in l]
    if other_errs:
        raise ValueError("nvdisasm -b SM61 errors not tied to an address: "
                         + other_errs[0][:200])

    # 2) decode the whole image through pascal.py (the SM61 oracle):
    #    slot coverage + illegal-opcode rejection + stub classification
    decoded = {}
    for ins in pascal.instructions(raw):
        decoded[ins.pc] = ins.text() if callable(ins.text) else ins.text
    entries = kernel_entries(obj)
    if not entries or entries[0][0]:
        raise ValueError("no kernel entries / bad layout")
    if set(range(0, len(raw), 8)) - set(decoded):
        raise ValueError("pascal.py did not decode every slot")

    by_pc = {}
    for pc, name in entries:
        by_pc.setdefault(pc, []).append(name)
    pcs = sorted(by_pc)
    ends = pcs[1:] + [len(raw)]

    real_kernels = []
    exit_stubs = []
    aliases = []
    real_slots = 0
    STUB_OPS = {"MOV R1, c[0x0][0x20]", "NOP", "EXIT"}
    for start, end in zip(pcs, ends):
        names = by_pc[start]
        primary = names[0]
        for alias_name in names[1:]:
            aliases.append((start, alias_name, primary))
        ops = [decoded.get(pc, "") for pc in range(start, end, 8)]
        for op in ops:
            if "?" in op or "INVALID" in op.upper():
                raise ValueError(f"illegal SM61 opcode in {primary}: {op}")
        # EXIT-only oracle stub (STUB_SM61_UNUSED / K_STUB_SASS): ctrl words,
        # MOV R1, c[0x0][0x20], NOPs, EXIT, BRA-self, NOP padding.
        body_ok = True
        saw_exit = False
        for pc, op in zip(range(start, end, 8), ops):
            if op.startswith(".ctrl"):
                continue
            if op in STUB_OPS:
                saw_exit = saw_exit or op == "EXIT"
                continue
            m = re.fullmatch(r"BRA 0x([0-9a-f]+)", op)
            if m and int(m.group(1), 16) == pc:
                continue
            body_ok = False
            break
        if body_ok and saw_exit:
            exit_stubs.append((start, primary))
        else:
            real_kernels.append((start, primary))
            real_slots += (end - start) // 8

    nop_slots = sum(1 for pc, op in decoded.items() if op == "NOP")
    print(
        f"{executable}: {len(real_kernels)} real kernels ({real_slots} slots), "
        f"{len(exit_stubs)} EXIT-only stubs, {len(aliases)} symbol aliases "
        f"({len(entries)} exported k_* symbols, {len(raw) // 8} total SM61 slots, "
        f"{len(raw)} bytes), 0 illegal opcodes, "
        f"{len(err_addrs)} nvdisasm NOP-run quirks (word-verified canonical NOP), "
        f"{nop_slots} NOP slots!"
    )
    if exit_stubs:
        print("  EXIT-only stubs: " + ", ".join(name for _, name in exit_stubs))
    if aliases:
        print("  Symbol aliases:  " + ", ".join(f"{alias} -> {target}" for _, alias, target in aliases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    audit(args.object, args.executable)
