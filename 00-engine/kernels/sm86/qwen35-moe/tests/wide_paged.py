"""Check the paged wide plan at the mock GPU doorbell."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def check_paged(binary, read_symbols):
    root = Path(__file__).resolve().parents[1]
    flags = '-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE -DQ4_BLOCKS -DQ4_RADIX'
    with tempfile.TemporaryDirectory(dir=binary.parent) as tmp:
        build = os.path.relpath(tmp, root)
        subprocess.run(['make', '-s', f'BUILD={build}', f'SASS_DEFINES={flags}',
                        f'{build}/slot-wide'], cwd=root, check=True)
        paged = Path(tmp) / 'slot-wide'
        check_submissions(paged, read_symbols(paged))


def check_submissions(binary, symbols):
    record = '<Q6I256s'
    order = (7, 10, 15, 4)
    plane_bytes = 256 * 512 * 2
    mask = sum(1 << slot for slot in order)
    start = struct.pack('<4I', mask, 5 | (16 << 8), 4, 0)
    steps = struct.pack('<3I', 2, 0, 0)*2 + struct.pack('<3I', 3, 7, 0)
    result = subprocess.run([binary], input=start + steps,
                            capture_output=True, timeout=20)
    assert result.returncode == 0, (result.returncode, result.stdout[-100:])
    replies = [(-1, mask)]
    for tick, slots in enumerate((order, sorted(order)), 1):
        replies.extend((slot, slot + 100 + tick) for slot in reversed(slots))
        replies.append((-1, mask))
    replies.append((-1, mask & ~(1 << 7)))
    assert list(struct.iter_unpack('<iI', result.stdout)) == replies
    plans = memoryview(result.stderr)

    def submit(signal):
        nonlocal plans
        count, live, seq = struct.unpack_from('<IIQ', plans)
        assert (live, seq) == (mask, signal)
        end = 16 + count * struct.calcsize(record)
        ops = list(struct.iter_unpack(record, plans[16:end]))
        tables = plans[end:end+8+65536]
        plans = plans[end+8+65536:]
        return ops, tables

    shared, copied = {}, {}
    for i, slot in enumerate(order):
        ops, _ = submit(2*i+1)
        (pc, *_, args), = ops
        assert pc == symbols['k_vram_copy_128']
        dst, src, words = struct.unpack_from('<QQI', args)
        assert words*4 == 20*plane_bytes
        assert src == shared.setdefault(slot % 2, src)
        copied[slot] = dst

    used = set(shared.values())
    assert len(used) == 2
    for tick, signal in enumerate((8, 12)):
        ops, tables = submit(signal)
        qks = [op for op in ops if op[0] == symbols['k_qk_rope_wide']]
        assert len(qks) == 10
        base, = struct.unpack_from('<Q', tables)
        for index, (_, _, rows, *_, args) in enumerate(qks):
            layer = 4*index + 3
            assert rows == len(order) and struct.unpack_from('<Q', args, 72)[0] == base + layer*1024
            for j, row in enumerate((1, 3, 2, 0)):
                slot = order[row]
                state, _, k, v, dense = struct.unpack_from('<4QI', tables, 8+layer*1024+j*64)
                assert state == symbols['test_states'] + slot*256 and dense == row
                assert k == symbols['test_tables'] + (slot*40+layer)*4096 and v == k+2048
                pos, kp, vp = struct.unpack_from('<IQQ', args, 128+j*20)
                assert pos == 255 + 1024*(slot % 2) + tick
                assert vp == kp + plane_bytes
                if not index:
                    assert kp and kp not in used
                    used.add(kp)
                    if not tick:
                        assert kp == copied[slot]
                    copied[slot] = kp
                assert kp == copied[slot] + index*2*plane_bytes
    assert not plans
    print('wide radix: sparse slots, private tails before submit, cached reorder at 256/1280, cancel OK')
