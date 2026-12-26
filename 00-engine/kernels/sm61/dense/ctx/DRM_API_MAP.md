# DRM API Map — nouveau driver layer on GP102 (Tesla P40, SM61)

Date: 2026-12-26 · Kernel: 7.0.0-44-generic · Authoritative uapi:
`/usr/src/linux-headers-7.0.0-44-generic/include/uapi/drm/nouveau_drm.h`
(userspace twin: `/usr/include/drm/nouveau_drm.h`, used by `m0_probe.c`)

Plan A replaces the proprietary-RM driver layer (`nvrm.asm`, NV_ESC_RM_* ioctls,
HARDWARE-BLOCKED at Xid 13 / closed Pascal ctxgen) with the open **nouveau** DRM
driver. GPU0 (04:00.0) is on nouveau; GPU1 (aa:00.0) stays on nvidia — never touch.

> **Provenance discipline:** every claim below is tagged **[V]** = verified against
> kernel source / uapi header / live probe run, or **[U]** = UNVERIFIED (carried from
> the M0 research subagent, must be confirmed before M1 depends on it). Do not build
> on [U] items without source confirmation.

---

## (a) GO / NO-GO

- **Basic DRM path (GEM alloc + mmap + CPU clear): GO — [V] M0 probe PASS.**
  `m0_probe.c` on `/dev/dri/renderD131` (nouveau, GPU0): GEM_NEW(GART) → mmap →
  memset → verify, exit 0. Render node works, BO clears. M0 gate met.
- **Compute / GPFIFO dispatch on GP102: UNRESOLVED [U] — M1 gate.** The research
  subagent claimed GO by citing `PASCAL_CHANNEL_GPFIFO_A` in the class table, but
  that is the *channel* class (0xC06F), not proof that a *compute* class (0xC1C0)
  can be bound to a subchannel and dispatched. The subagent's `grclass` value
  (0x906f) is **wrong/unfounded** (see (d)). M1 must verify compute-channel binding
  from `nvif`/`nouveau_channel.c` + an actual EXEC dispatch before committing.

## (b) ioctl table — [V] uapi header

All `DRM_COMMAND_BASE`-relative, `DRM_RENDER_ALLOW`.

| ioctl | nr | struct |
|---|---|---|
| GETPARAM | 0x00 | param id |
| CHANNEL_ALLOC | 0x02 | `drm_nouveau_channel_alloc` |
| CHANNEL_FREE | 0x03 | channel id |
| SVM_INIT / SVM_BIND | 0x08 / 0x09 | — |
| VM_INIT | 0x10 | `drm_nouveau_vm_init` |
| VM_BIND | 0x11 | `drm_nouveau_vm_bind` |
| EXEC | 0x12 | `drm_nouveau_exec` |
| GEM_NEW | 0x40 | `drm_nouveau_gem_new` |
| GEM_PUSHBUF | 0x41 | `drm_nouveau_gem_pushbuf` (legacy bo+reloc+push) |
| CPU_PREP / CPU_FINI | 0x42 / 0x43 | handle |
| GEM_INFO | 0x44 | `drm_nouveau_gem_info` |

## (c) structs — [V] uapi header (note `map_handle` is `__u64`, not `__u32`)

```c
struct drm_nouveau_gem_info { __u32 handle; __u32 domain; __u64 size;
    __u64 offset; __u64 map_handle; __u32 tile_mode; __u32 tile_flags; };
struct drm_nouveau_gem_new { struct drm_nouveau_gem_info info;
    __u32 channel_hint; __u32 align; };
struct drm_nouveau_channel_alloc { __u32 fb_ctxdma_handle, tt_ctxdma_handle;
    __s32 channel; __u32 pushbuf_domains, notifier_handle;
    struct { __u32 handle; __u32 grclass; } subchan[8]; __u32 nr_subchan; };
struct drm_nouveau_exec { __u32 channel, push_count, wait_count, sig_count;
    __u64 wait_ptr, sig_ptr, push_ptr; };
struct drm_nouveau_exec_push { __u64 va; __u32 va_len, flags; }; /* NO_PREFETCH=0x1 */
struct drm_nouveau_vm_init { __u64 kernel_managed_addr, kernel_managed_size; };
```

## (d) GEM domain — [V] kernel source `nouveau_gem_new`

- `nouveau_gem_new`: `if (!(domain & (VRAM|GART))) domain |= CPU;` then nv50+
  restricts `valid_domains`. **CPU-only domain is rejected (EINVAL) on nv50+.**
  GEM_NEW requires **VRAM (1<<1) or GART (1<<2)**. (M0: domain=CPU → EINVAL; GART → OK.)
- **GART** = CPU-mappable + GPU-accessible → the engine's choice for pushbuf/QMD.
- **VRAM** = GPU-local; CPU access needs BAR (ReBAR). Output readback candidate.
- mmap: `.mmap = drm_gem_ttm_mmap`; `rep->map_handle = drm_vma_node_offset_addr(vma_node)`
  (`nouveau_gem.c:334`) → **`mmap(fd, ..., offset = info.map_handle)`** [V, M0 probe].

## (e) grclass (subchannel class binding) — **[U] UNVERIFIED, subagent value WRONG**

The research subagent claimed `subchan[].grclass = 0x906f`. **This is unfounded:**
`0x906f` is not a Pascal class (PASCAL_CHANNEL_GPFIFO_A = **0xC06F**,
PASCAL_COMPUTE_B = **0xC1C0**), and `nouveau_drm.c` contains **no** `grclass`/
`subchan`/`nr_subchan` code at all (grep: zero hits). The `grclass` field is either
consumed via the `nvif` interface or is vestigial in this kernel.
**M1 must determine** the exact integer + semantics (raw NVIDIA class? nvif oclass?)
from `nouveau_channel.c` / `nvkm` / `include/nvif/` before any compute-channel alloc.

## (f) EXEC ring semantics — **[U] UNVERIFIED (subagent claim, plausible)**

Subagent: kernel builds the GPFIFO ring via `nvif_chan_gpfifo_push`; userspace
`push_ptr` = VA/len of BOs holding the method stream; userspace does NOT own the ring.
Plausible (matches `nouveau_exec.c` pushbuf handling) but **not confirmed against
source**. M1 must confirm from `nouveau_exec.c` + how Mesa nvk submits.

## (g) VM ordering — [V] uapi + [U] EXEC dependency

- VM_INIT is required **only** to use the VM_BIND uAPI ("must be called before any
  BOs/channels are created; else -ENOSYS" — uapi header). **Classic GEM_NEW does NOT
  need VM_INIT** [V — M0 probe did GEM_NEW with no VM_INIT].
- Whether EXEC (0x12) requires VM_INIT+VM_BIND first: **[U]** — M1 must confirm.

## (h) M0 probe — [V] PASS

`ctx/m0_probe.c` (build `gcc -O2 -Wall -o m0_probe m0_probe.c`; run `./m0_probe
[/dev/dri/renderD131]`): open render node → GEM_NEW(GART|MAPPABLE, 4096B) →
mmap(map_handle) → memset(0xAA) → verify. Result: `handle=1 offset=0x1000
map_handle=0x1083bc000`, PASS, exit 0.

## (i) render node + environment — [V]

- nouveau render node = **`/dev/dri/renderD131`** (card3, 226:131; sysfs driver
  symlink → nouveau → 0000:04:00.0 = GPU0; created at insmod time). GPU0 was moved
  to nouveau by owner via `insmod nouveau.ko.zst modeset=1` (see swap script note below).
- Non-fatal at init: `pmu: firmware unavailable`, `Cannot find any crtc` (P40 headless),
  and `MMIO read of 00000000 FAULT at 6013d4 [PRIVRING]` (PMU register, init-time).
  None block GEM.
- **swap-script gotcha [V]:** `modprobe <full-path> modeset=1` silently DROPS the
  modeset param (loads modeset=0 → no PCI driver registration). Use module-name form
  `modprobe nouveau modeset=1`, or `insmod <path> modeset=1` (proven).

## (j) open risks

- **R1 (M1 decisive):** nouveau compute-channel binding on GP102 unproven — grclass
  semantics [U], EXEC dependency [U]. If nouveau cannot bind/dispatch a compute class
  on GP102, Plan A's compute path dies (basic GEM still works → fallback = graphics-class
  or declare blocked). M1 is the real gate.
- **R2:** gnome-remote-desktop/rustdesk may grab the render node → stop during dev.
- **R3:** nouveau on GP102 kernel 7.0 may hit firmware/ACR issues (pmu already
  unavailable); M0 probe passed, so basic path is clear.
