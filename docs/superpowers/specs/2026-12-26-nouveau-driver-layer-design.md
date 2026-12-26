# Nouveau Driver-Layer Rewrite for P40 (sm61) — Design

Date: 2026-12-26
Status: APPROVED by owner (m03314: Q1 driver-swap script OK, Q2 GPU0 unavailable to Strata during dev OK). M0 scripts: /tmp/opencode/nouveau_swap/{swap_gpu0.sh,restore_gpu0.sh} (owner-run).
Supersedes for hardware path: docs/superpowers/specs/2026-12-26-nouveau-gf100-grctx-design.md (closed — all 5 Task B candidates failed, commits 0da35f1/4ef68f4/e758793/d474ca3)

## 1. Problem

The proprietary RM on driver 580.196.07 allocates a channel whose GR context class is fixed at 0xc197 (PASCAL_B 3D) at alloc time (engineType=GRAPHICS is the only client-reachable value). Compute class 0xc1c0 cannot dispatch on that channel — Xid 13 "Class 0xc1c0 Subchannel 0x1 Mismatch" at every dispatch. 12+ investigation rounds (E1–E11, R1–R9, CUDA ioctl trace, RM-control battery, unified-channel battery) proved no client-reachable fix exists: ctxgen is closed CPU-RM binary, no client bind control, no ctx-buffer injection path. Evidence: 00-engine/kernels/sm61/dense/README.md hardware-status section (commit 3e192dc).

## 2. Direction

Replace the proprietary RM driver layer with the open-source **nouveau kernel driver** on one P40, and rewrite `00-engine/kernels/sm61/dense/nvrm.asm`'s driver-facing layer against the DRM API.

Why this works:
- Pascal has no GSP-RM → NVK cannot drive it. Nouveau (non-GSP) is the ONLY open driver for GP102.
- Nouveau implements its own open-source ctxgen including GP102 compute (`engine/gr/gp102.c`, sclass includes PASCAL_COMPUTE_B) — the exact closed-binary blocker disappears.
- Kernel 7.0.0-44-generic on this host ships nouveau.ko with gp100/gm200 firmware paths present.

Constraints inherited (unchanged):
- Zero libc / zero libcuda, Linux-static, NASM elf64, raw syscalls (ioctls) — same style as current nvrm.asm.
- Kernel pack (SASS, QMD, kernels_sm61.asm, gpu_model.asm) is REUSED as-is; only the driver layer changes.
- GPU1 (aa:00.0) stays on proprietary nvidia for Strata/ollama/AetherMesh. GPU0 (04:00.0) is the nouveau dev card (owner decision m03304: GPU0 faster link).

## 3. Driver swap (M0, owner-run — irreversible-ish, needs explicit authorization)

Subagents cannot sudo; the swap is delivered as an owner-run script under /tmp/opencode/:

1. Stop any process holding GPU0 (currently ~453 MiB: rustdesk/gnome-remote-desktop residue).
2. `echo 0000:04:00.0 > /sys/bus/pci/drivers/nvidia/unbind` (GPU0 only; nvidia_uvm refcount on GPU0 must be 0).
3. `echo nouveau > /sys/bus/pci/devices/0000:04:00.0/driver_override`
4. `echo 0000:04:00.0 > /sys/bus/pci/drivers/nouveau/bind` (modprobe nouveau first if not loaded).
5. Verify: `/sys/bus/pci/devices/0000:04:00.0/driver` → nouveau; new `/dev/dri/renderD*` node appears; `dmesg` shows nouveau GP102 init, no errors.

Reversibility: unbind nouveau → driver_override empty → rebind nvidia. Strata on GPU0 returns after rebind (no persistent state lost; VRAM contents are per-driver anyway).

Risk register:
- R1: nouveau on GP102 under kernel 7.0 may hit firmware/ACR issues → M0 gates everything; fallback = keep proprietary on GPU0, declare hardware-blocked permanently (current state).
- R2: gnome-remote-desktop/rustdesk may grab the new render node → stop them during dev.
- R3: if nouveau refuses bind (GP102GL variant), investigate `config=...` module params / `nouveau.runpm`-style switches; escalate to owner with evidence before any kernel-level workaround.

## 4. New driver layer (M1–M2): DRM API surface

`nvrm.asm` rewrite scope — replace RM ioctl layer, keep the same internal ABI used by gpu_model.asm/test_hello.asm:

| Current (proprietary RM) | Nouveau/DRM replacement (M0 research confirms exact ioctls) |
|---|---|
| NV_ESC_RM_ALLOC 0xC1C0/0xC06F/0xC0B5 channel+ctx | GEM object alloc (DRM_IOCTL_NOUVEAU_GEM_NEW or vendor-neutral path — M0 must confirm; nouveau uapi lives in drm/nouveau) |
| NV_ESC_RM_ALLOC_MEMORY + MapToCpu | GEM exec/BO mapping + mmap of render node |
| GPFIFO ring write + USERD.GPPut | execbuffer submission (M0: confirm whether nouveau exposes an execbuffer ioctl or Mesa writes command rings directly — this determines M1 design) |
| NVC06F semaphore release + gpu_wait_u64 | DRM syncobj / fence wait, or kept raw if ring access is preserved |
| gpu_alloc/gpu_free | DRM_IOCTL_GEM/NOUVEAU_GEM equivalents |

Hard invariant: `gpu_model.asm`, `kernels_sm61.asm`, `sass_sm61.inc`, QMD bake logic, sampling, gguf loader — ZERO changes. The driver layer must present the same entry points (gpu_init, gpu_alloc, gpu_map_to_cpu, gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_dma_copy, rm_alloc shim where needed).

M0 research deliverable: `00-engine/kernels/sm61/dense/ctx/DRM_API_MAP.md` — exact ioctl numbers/structs from kernel source (match kernel 7.0.0-44 in /usr/src or kernel.org), plus a minimal C probe (owner-run) that allocates a BO, maps it, and clears it via the render node, proving the path before any NASM work.

## 5. Milestones

- **M0** — driver swap + nouveau basic validation + DRM API map + C probe PASS. Gate: render node works, no dmesg errors, probe clears a BO.
- **M1** — minimal compute: k_smoke (or the simplest kernel nouveau's submission path accepts) dispatches and returns correct data via DRM path. Gate: numeric PASS, no Xid.
- **M2** — full driver-layer port: nvrm.asm rewritten, existing test suite green offline (make audit, test-core CPU checks), test_hello PASS on hardware.
- **M3** — end-to-end: Qwen3-4B/8B Q8_0/Q4_K_M on GPU0 under nouveau, same acceptance as the original plan (docs/superpowers/specs/2026-12-22-pascal-sm61-p40-design.md).

## 6. Out of scope

- GPU1 / dual-card PP (v2, unchanged).
- Bare-metal (Linux-static only, unchanged).
- Any change to kernel pack / SASS / model code.
- NVK (impossible: no GSP on Pascal).

## 7. Owner decisions (resolved)

1. M0 driver-swap script: APPROVED (owner-run, GPU0 only, reversible via restore_gpu0.sh).
2. GPU0 unavailable to Strata during nouveau dev: ACCEPTED (GPU1 remains available to it).