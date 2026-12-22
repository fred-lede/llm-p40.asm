"""Run the real stream loop with one ID per byte and a relaxed context cap."""
import struct
import subprocess
import sys


def cmd(op, slot, data=b''):
    return struct.pack('<III', op, slot, len(data)) + data


def pair(slot, value):
    return struct.pack('<II', slot, value)


def done(mask):
    return pair(0xffffffff, mask)


def check(tx, expected, width=16):
    result = subprocess.run([sys.argv[1], '--slot-stream', '--wide-context', '--slots', str(width)], input=tx,
                            capture_output=True, timeout=10)
    assert result.returncode == 0, (result.returncode, result.stderr)
    assert result.stdout == done(0) + expected, result.stdout


for slot in (0, 15):
    peer = slot ^ 15
    live = 1 << peer
    tx = cmd(1, peer, b'P')
    rx = done(live)
    for op, index, payload in [(1, slot, b'x' * 65537), (1, peer, b'busy'),
                               (1, 16, b'index'), (1, slot, b''),
                               (1, slot, b'x' * 262145), (3, 16, b''),
                               (2, 0, b'bad'), (99, 1, b'unknown')]:
        tx += cmd(op, index, payload)
        rx += pair(0xfffffffe, index) + done(live)
    tx += cmd(2, 0) + cmd(3, peer) + cmd(1, slot, b'z' * 65536)
    rx += pair(peer, ord('P')) + done(live) + done(0) + done(1 << slot)
    check(tx, rx)
print('slot ID bounds, error framing, peer token and reuse matched')

# A full first chunk must not peel a single token off the other prompt.
for size in (2, 512):
    tx = cmd(1, 0, b'A' * 512) + cmd(1, 1, b'B' * size) + cmd(2, 0)
    check(tx, done(1) + done(3) + pair(0, ord('A')) + pair(1, ord('B')) + done(3), width=2)
print('both one-chunk prompts complete in one step')
