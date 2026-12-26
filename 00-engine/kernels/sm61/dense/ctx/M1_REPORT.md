# M1 Report — nouveau compute dispatch probe on GPU0 (04:00.0, GP102/P40)

Date: 2026-12-26 · Kernel: 7.0.0-44-generic · Node: /dev/dri/renderD131
Probe: `m1_compute_probe.c` (this directory; build:
`gcc -Wall -Wextra -O2 -o m1_compute_probe m1_compute_probe.c`)

## Verdict: **NO-GO / BLOCKED** (Phase 1 not proven; Phase 2 not attempted)

The decisive gate is **not** passed. No Xid 13 appeared, but that is not a
success signal here: the modern submission path is not implemented in this
kernel's nouveau, and the legacy pushbuf path kills the channel.

## Measured results (verbatim probe output)

```
[m1] node=/dev/dri/renderD131
[m1] CHANNEL_ALLOC: ret=0 errno=2 (ok) channel=3 pushbuf_domains=0x6 nr_subchan=0
[m1] VM_INIT: ret=-1 errno=38 (Function not implemented)
[m1] GEM_NEW(pushbuf): ret=0 errno=38 (ok) handle=2 offset=0x15000 map_handle=0x1083d0000
[m1] pushbuf dwords: 60012000 0000c0c0 600120a6 00001011 600120ad 00000000 600120af 00000003
[m1] GEM_PUSHBUF: ret=0 errno=38 (ok)
[m1] EXEC: ret=-1 errno=38 (Function not implemented)
```

Notes on the printout: `errno` shown is captured immediately after each
ioctl; where `ret=0` the printed errno is stale from a previous call (the
probe prints it for diagnostics only). The load-bearing values are `ret`.

## What this proves / does not prove

- **CHANNEL_ALLOC works** (GR selector `fb_ctxdma_handle=~0`,
  `tt_ctxdma_handle=0x01`): channel=3, `pushbuf_domains=0x6` (VRAM|GART).
  `nr_subchan=0` — the kernel did **not** fill `subchan[]` (it is kernel
  output per `nouveau_abi16_ioctl_channel_alloc`, not a userspace binding;
  the brief's "set subchan[0].grclass" model is wrong for this driver).
  Order matters: a prior `VM_INIT` makes CHANNEL_ALLOC fail ENOSPC.
- **VM_INIT is not implemented** (`ENOSYS`, 38) on this kernel's nouveau.
  The `DRM_IOCTL_NOUVEAU_VM_INIT`/`EXEC` uapi structs exist in the header
  but the driver does not register handlers for them.
- **EXEC is not implemented** (`ENOSYS`, 38) — the modern push path cannot
  be used at all. The brief's "VM_INIT before EXEC" prerequisite is moot.
- **GEM_PUSHBUF (legacy) returns 0** but the kernel log shows the channel
  being killed with GR errors (see below) — the pushbuffer was not cleanly
  accepted as a compute binding. No semaphore release was observed.
- **No Xid 13** in `journalctl -k` during the run — but with EXEC/VM_INIT
  unimplemented, absence of Xid 13 is not evidence that compute-class
  binding works; it only shows the legacy pushbuf faulted as a channel
  error, not as an Xid.

## Kernel log (verbatim, `journalctl -k`, 18:38:48–49)

```
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 502000 - stat 00000001 00000000 00000001 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 502000 - stat 00000ab0 00000000 00000000 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 50a000 - done 00000300
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 50a000 - stat 00000001 00000000 00000001 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 50a000 - stat 00000ab0 00000000 00000000 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 512000 - done 00000300
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 512000 - stat 00000001 00000000 00000001 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 512000 - stat 00000ab0 00000000 00000000 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 51a000 - done 00000300
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 51a000 - stat 00000001 00000000 00000001 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 51a000 - stat 00000ab0 00000000 00000000 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 522000 - done 00000300
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 522000 - stat 00000001 00000000 00000001 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 522000 - stat 00000ab0 00000000 00000000 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 52a000 - done 00000300
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 52a000 - stat 00000001 00000000 00000001 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: gr: 52a000 - stat 00000ab0 00000000 00000000 00000000
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: fifo:000000:0003:0003:[m1_compute_prob[3279145]] errored - disabling channel
Dec 26 18:38:48 NucBox-K9 kernel: nouveau 0000:04:00.0: m1_compute_prob[3279145]: channel 3 killed!
Dec 26 18:38:49 NucBox-K9 kernel: nouveau 0000:04:00.0: bus: MMIO read of 00000000 FAULT at 122124 [ PRIVRING ]
```

## Phase 2 (real k_smoke dispatch): NOT attempted

Phase 1's primary criterion (compute-class binding accepted via a clean
submission) is not met, so the QMD/SEND_PCAS dispatch was not run. No
output values were produced; no numeric pass/fail exists.

## Corrections to the brief / prior claims

1. `ctx/m0_probe.c` does not exist at repo root; it is at
   `00-engine/kernels/sm61/dense/ctx/m0_probe.c` (untracked). This probe
   lives alongside it.
2. `CHANNEL_ALLOC` `subchan[]` is kernel-filled output, not a userspace
   binding (see `nouveau_abi16_ioctl_channel_alloc` in the local nouveau
   tree). `grclass` values are not settable by the caller.
3. `VM_INIT` and `EXEC` return `ENOSYS` on kernel 7.0.0-44's nouveau —
   the uapi header alone does not imply implementation.
4. `CHANNEL_ALLOC` must precede `VM_INIT`; doing VM_INIT first makes it
   fail `ENOSPC` (measured).
5. The pushbuffer dword layout used (`NVM_HDR61` + payload dwords) is
   taken from `test_hello.asm` / `nvrm_consts.inc`; it is the prop-RM
   shape and is not proven to be the nouveau GPFIFO format.

## Next steps (not done here)

- Determine whether a newer nouveau (with VM_INIT/EXEC handlers) is
  available, or whether the legacy GEM_PUSHBUF path can carry a valid
  GR context for 0xc0c0 (the channel-kill log suggests the current
  pushbuffer is not valid for this channel).
- Do not claim a compute GO until a pushbuf submission returns cleanly
  with a semaphore release and no channel-kill/GR errors in the log.
