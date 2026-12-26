# P40 (GP102, SM61) nouveau gf100_grctx Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the proprietary RM ioctl context-gen path in `gpu_init` with a client-controlled BAR0 MMIO `gf100_grctx` context build, so `k_smoke` (`out[i]=i*3+base`) passes numerically on GPU0 (04:00.0).

**Architecture:** New `00-engine/kernels/sm61/dense/ctx/` subdir holds BAR0 MMIO context build (power/SCC/channel-current/unload + golden context image generation). `gpu_init` calls it after GPFIFO channel creation; `gpu_submit_compute` / `gpu_wait_u64` / `gpu_dma_copy` semantics unchanged.

**Tech Stack:** x86-64 NASM (`nasm -Werror -f elf64`), Linux-static, zero libc/libcuda; driver 580.196.07; CUDA 12.0 V12.0.140 oracle (`nvdisasm`/`ptxas`).

**Spec:** `docs/superpowers/specs/2026-12-26-nouveau-gf100-grctx-design.md` (approved 2026-12-26); parent spec `docs/superpowers/specs/2026-12-22-pascal-sm61-p40-design.md`.

## Global Constraints

- GPU0 only (04:00.0); GPU1 (aa:00.0) untouched. Gate: ≥10 GB free on GPU0 before any hardware run.
- `journalctl -k` is the sole Xid truth; any Xid 13 = fail.
- Zero libc/libcuda; `make audit` must stay green (PROVENANCE OK 51/51).
- M1 PASS = `out[0..255]` numerically correct, not merely sem arrival.
- `gpu_submit_compute(rdi=pushbuf_va, rsi=num_dwords)` and `gpu_wait_u64(rdi=cpu_ptr_to_sem, rsi=target_val)` signatures unchanged.
- New files under `00-engine/kernels/sm61/dense/ctx/`; `nvrm_consts.inc` includes `ctx_consts.inc`.

## Review Focus

1. BAR0 MMIO context vs RM channel sharing — if unshared, dispatch faults; M0 must confirm before M1.
2. `0xC1C0` SET_OBJECT Xid 13 — must disappear once `ctx/` path replaces RM ctxgen; if it persists, `ctx/` insertion point is wrong.
3. `gpu_wait_u64` 3 s timeout — `gpu_init` must not latch `g_gpu_poisoned` on ctx build failure.
4. `make audit` provenance — new `ctx/` files must not break `audit_sass_sm61.py` containment.
5. GPU1 isolation — no code path may open GPU1; `gpu_init` index argument must stay 0 in tests.

---

### Task 1: M0 — Confirm BAR0/RM channel sharing (offline research)

**Files:**
- Create: `00-engine/kernels/sm61/dense/ctx/RESEARCH.md`
- Test: `make audit` (offline)

**Interfaces:**
- Consumes: `00-engine/kernels/sm61/dense/nvrm.asm` (`gpu_init`, `gpu_submit_compute`), `00-engine/kernels/sm61/dense/nvrm_consts.inc`
- Produces: `ctx/RESEARCH.md` with confirmed register map + sharing verdict (shared / unshared / unknown)

- [ ] **Step 1: Write RESEARCH.md skeleton with register table**

Create `00-engine/kernels/sm61/dense/ctx/RESEARCH.md` listing BAR0 registers from the design doc (`0x404170`, `0x408004/08`, `0x40800c/10`, `0x40802c`, `0x409500/04`, `0x409800`, `0x409840`, `0x409b00/04`, `0x408060`, `0x408700~70c`) and the `ctxgf100.c` function table (`main`/`unkn`/`hub`/`gpc`/`tpc`/`ppc`/`icmd`/`mthd`/`bundle`/`pagepool`/`attrib`/`sm_id`/`tpc_nr`/`r4060a8`/`rop_mapping`/`alpha_beta_tables`/`max_ways_evict`/`r419cb8`).

- [ ] **Step 2: Verify offline gate**

Run: `cd 00-engine/kernels/sm61/dense && make audit`
Expected: PROVENANCE OK 51/51 (unchanged).

- [ ] **Step 3: Record sharing verdict**

Append to `RESEARCH.md`: verdict on whether RM GPFIFO channel (`0xC06F`) and BAR0 "channel current" share one hardware channel, with evidence (source reading / prior Xid 13 evidence). If verdict is "unshared", stop and escalate — do not start Task 2.

- [ ] **Step 4: Commit**

```bash
git add 00-engine/kernels/sm61/dense/ctx/RESEARCH.md
git commit -m "docs(sm61): M0 research — BAR0/RM channel sharing verdict"
```

### Task 2: ctx_consts.inc — BAR0 register constants

**Files:**
- Create: `00-engine/kernels/sm61/dense/ctx/ctx_consts.inc`
- Modify: `00-engine/kernels/sm61/dense/nvrm_consts.inc` (add `%include "ctx/ctx_consts.inc"`)

**Interfaces:**
- Consumes: `nvrm_consts.inc` naming style (`NVC0C0_*` prefix)
- Produces: `CTX_*` defines for all BAR0 registers in Task 1 table

- [ ] **Step 1: Write failing check**

Run: `grep -q "CTX_FECS_BIND" 00-engine/kernels/sm61/dense/ctx/ctx_consts.inc`
Expected: FAIL (file missing).

- [ ] **Step 2: Create ctx_consts.inc**

Define `CTX_PWR_MODE_FORCE_ON 0x404170`, `CTX_SCC_RAM 0x40802c`, `CTX_BUNDLE_LO 0x408004`, `CTX_BUNDLE_HI 0x408008`, `CTX_PAGEPOOL_LO 0x40800c`, `CTX_PAGEPOOL_HI 0x408010`, `CTX_CHAN_ADDR 0x409500`, `CTX_CHAN_START 0x409504`, `CTX_CHAN_STATUS 0x409800`, `CTX_FECS_BIND 0x409840`, `CTX_UNLOAD_STATUS 0x409b00`, `CTX_UNLOAD_CTRL 0x409b04`, `CTX_CTXSW_INT 0x409000`, `CTX_CB_RESERVED 0x80000`, `CTX_INST_PTR_LO 0x0210`, `CTX_INST_PTR_HI 0x0214`.

- [ ] **Step 3: Include from nvrm_consts.inc**

Add `%include "ctx/ctx_consts.inc"` at the end of `nvrm_consts.inc`.

- [ ] **Step 4: Verify build**

Run: `cd 00-engine/kernels/sm61/dense && make audit`
Expected: PROVENANCE OK 51/51.

- [ ] **Step 5: Commit**

```bash
git add 00-engine/kernels/sm61/dense/ctx/ctx_consts.inc 00-engine/kernels/sm61/dense/nvrm_consts.inc
git commit -m "feat(sm61): add BAR0 GR register constants for gf100_grctx"
```

### Task 3: ctx_init.asm — power/SCC/channel-current/unload

**Files:**
- Create: `00-engine/kernels/sm61/dense/ctx/ctx_init.asm`
- Modify: `00-engine/kernels/sm61/dense/nvrm.asm` (`gpu_init`: call `ctx_init` after GPFIFO channel creation, before Step 13)

**Interfaces:**
- Consumes: `ctx_consts.inc` defines; `gpu_init` register state (`rbx` = `g_gpu` pointer)
- Produces: `ctx_init(rbx=g_gpu) -> rax` (0 ok, <0 err step); `ctx_generate(rbx=g_gpu) -> rax` (0 ok, <0 err step)

- [ ] **Step 1: Write failing test**

Run: `cd 00-engine/kernels/sm61/dense && make test-hello 2>&1 | grep -q "CTX OK"`
Expected: FAIL (no `ctx_init` yet).

- [ ] **Step 2: Implement ctx_init.asm**

`ctx_init`: force-on `CTX_PWR_MODE_FORCE_ON` (bit31), poll PENDING clear; write `CTX_SCC_RAM=1`; bind channel via `CTX_FECS_BIND` + `CTX_CHAN_ADDR` + `CTX_CHAN_START`; poll `CTX_CHAN_STATUS`. `ctx_generate`: write golden context image (per-TPC/GPC/attrib) into the context buffer, then trigger unload via `CTX_UNLOAD_CTRL` bit31 clear + `CTX_CTXSW_INT=0x100`, poll `CTX_UNLOAD_STATUS`.

- [ ] **Step 3: Wire into gpu_init**

In `nvrm.asm` `gpu_init`, after GPFIFO channel creation and before Step 13, `call ctx_init` then `call ctx_generate`; on error jump to `.err` with negative step code (do not latch `g_gpu_poisoned`).

- [ ] **Step 4: Verify hardware gate**

Run: `nvidia-smi --query-gpu=memory.free --format=csv,noheader -i 0` (expect ≥10 GB), then `cd 00-engine/kernels/sm61/dense && make test-hello`
Expected: `[S14] subch1 SET_OBJECT landed`, `gpu_init ok`, no Xid 13 in `journalctl -k --since "30 seconds ago"`.

- [ ] **Step 5: Commit**

```bash
git add 00-engine/kernels/sm61/dense/ctx/ctx_init.asm 00-engine/kernels/sm61/dense/nvrm.asm
git commit -m "feat(sm61): BAR0 MMIO gf100_grctx init in gpu_init"
```

### Task 4: M1 acceptance — k_smoke numeric PASS

**Files:**
- Modify: `00-engine/kernels/sm61/dense/test_hello.asm` (only if needed; dispatch pushbuffer already 8-dword PCAS)

**Interfaces:**
- Consumes: `gpu_init` (Task 3), `gpu_submit_compute`, `gpu_wait_u64`
- Produces: `make test-hello` exit 0 with `out[0..255]` verified

- [ ] **Step 1: Run test-hello**

Run: `cd 00-engine/kernels/sm61/dense && make test-hello`
Expected: exit 0; `out[tid]==tid*3+0x1000` for all 256 tids; `journalctl -k` shows no Xid 13.

- [ ] **Step 2: If timeout, bisect**

If `gpu_wait_u64` times out, check in order: (a) `ctx_init` error path, (b) Step 14 header (`NVM_HDR61` vs `NVM_HDR2`), (c) dispatch pushbuffer `esi=8`. Record findings in `ctx/RESEARCH.md`.

- [ ] **Step 3: Commit**

```bash
git add 00-engine/kernels/sm61/dense/test_hello.asm
git commit -m "test(sm61): k_smoke numeric PASS on P40 via gf100_grctx"
```

### Task 5: M2/M3 — 8-kernel core + 4B/8B acceptance (deferred)

**Files:**
- Modify: `00-engine/kernels/sm61/dense/` (decode kernels, per parent spec M2/M3)

**Interfaces:**
- Consumes: Task 4 PASS
- Produces: `make test-core` green; Qwen3-4B/8B end-to-end

- [ ] **Step 1: Implement 8-kernel core against `reference_sm61.py`**

- [ ] **Step 2: Verify**

Run: `cd 00-engine/kernels/sm61/dense && make audit && make test-core`
Expected: PROVENANCE OK 51/51; `test-core` green (2 pre-existing numpy failures allowed).

- [ ] **Step 3: Commit**

```bash
git commit -m "feat(sm61): 8-kernel decode core on gf100_grctx path"
```

## Self-Review

- Spec coverage: Tasks 1–5 cover M0 research, BAR0 constants, `ctx_init`/`ctx_generate`, M1 numeric PASS, M2/M3 acceptance. Design doc decisions (replace RM, strict M1, `ctx/` subdir) all mapped.
- Type consistency: `ctx_init`/`ctx_generate` signatures defined in Task 3, consumed in Task 3 Step 3 and Task 4.
- Review Focus: Task 1 gates the sharing assumption; Task 3 Step 4 checks Xid 13 disappearance; Task 4 Step 1 pins numeric PASS.
