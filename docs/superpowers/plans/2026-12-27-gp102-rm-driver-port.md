# Implementation Plan: Adopt GP102 RM Driver from feat/gtx-1080-ti (REVISED + controller fixes)

> For agentic workers: execute tasks IN ORDER. Each task ends at its commit point.
> Do not skip verification steps. Do not fabricate results — only real command output counts.
> If a hardware step fails: STOP, capture `journalctl -k` verbatim, report. Do not thrash.

**Goal:** Replace our broken sm61 RM driver (Xid-13, QMD v01_07, no PROGRAM_REGION, DMA_COPY_A, wrong SCHEDULE opcode) with the proven GP102 driver from `feat/gtx-1080-ti` @ a8b22d1 (5/5 stages PASS on our Tesla P40, verified 2026-12-27), keeping our Qwen3 sm61 kernels.

**Architecture:** Their driver = sm70 shared includes (nvrm_rm/nvrm_card/nvrm_dma/nvrm_defs/pb + sm86 nvrm_print) + GP102 overlay (sm61/dense/nvrm.asm 585L: gpu_open/gpu_open_compute/gpu_start_compute/gpu_open_copy/rm_control + v02_01 gpu_fill_qmd_base + find_copy_engine). Base API names MATCH ours (gpu_init/gpu_alloc/gpu_fill_qmd_base/gpu_dma_copy/gpu_wait_u64/gpu_submit_compute/gpu_submit_copy/sys_write_str/sys_print_u64/sys_print_hex64 — verified: their sm70/dense/nvrm_rm.inc:46-55 declares these globals; GP102 bodies live in their sm61 overlay). Both macro systems coexist: their `sm61/sass_sm61.inc` (operand macros) vendored as `sm61/sass_sm61_ops.inc`; our `sm61/dense/sass_sm61.inc` (word constants) untouched.

**Tech Stack:** nasm 2.16.01 + ld (zero libc); gcc for tests/; CUDA 12.0 /usr/bin/nvdisasm + ptxas (SM61 oracle); journalctl -k sole GPU-fault truth.

**Spec:** docs/superpowers/specs/2026-12-22-pascal-sm61-p40-design.md (v1 scope) + owner decision 2026-12-27: adopt their driver + keep our kernels.

**Source tree (read-only reference):** `/home/fred/.local/share/opencode/worktree/gtx1080ti` (detached a8b22d1, `make stages` builds, 5/5 PASS card 0).

**Global Constraints (binding):**
- GPU0 = 0000:04:00.0 = Tesla P40 = stage/test card number 0. GPU1 = aa:00.0 — NEVER TOUCH.
- NO nvidia-smi (hangs host). GPU state via /proc/driver/nvidia/gpus/ + sysfs only.
- journalctl -k after EVERY hardware run; no Xid allowed; capture verbatim on failure.
- Zero libc/libcuda dependency; build = nasm + ld only.
- Commit style: conventional commits (`feat(sm61): ...`), direct to main.
- UNCOMMITTED ctx/ nouveau artifacts in repo root worktree are DEPRECATED — never `git add -A`; only add files this plan names.
- Our sm70/dense/nvrm_consts.inc (Volta, upstream) and sm70/dense/{nvrm_consts.inc} must NEVER be overwritten.

**Review Focus:** (1) include-shadowing regressions (our dense sass_sm61.inc / nvrm_consts.inc vs their vendored files), (2) 4GiB PROGRAM_REGION VA compliance for all baked SASS, (3) QMD v01_07→v02_01 field migration completeness at every bake site, (4) no accidental GPU1 touch, (5) k_smoke numeric acceptance out[tid]==tid*3+0x1000.

---

## Task 1 — Vendor their driver stack (rename-on-collision)

**Copy** from `/home/fred/.local/share/opencode/worktree/gtx1080ti/00-engine/kernels/` → same relative paths under ours:

| Source (theirs) | Dest (ours) | Note |
|---|---|---|
| sm70/dense/nvrm_consts.inc | sm70/dense/**nvrm_consts_theirs.inc** | COLLISION w/ our Volta file — rename, never overwrite |
| sm70/dense/nvrm_defs.inc | sm70/dense/nvrm_defs.inc | new (verified absent in our tree) |
| sm70/dense/nvrm_dma.inc | sm70/dense/nvrm_dma.inc | new |
| sm70/dense/nvrm_rm.inc | sm70/dense/nvrm_rm.inc | new |
| sm70/dense/nvrm_card.inc | sm70/dense/nvrm_card.inc | new |
| sm70/dense/pb.inc | sm70/dense/pb.inc | new |
| sm86/dense/nvrm_print.inc | sm86/dense/nvrm_print.inc | new |
| sm61/dense/nvrm.asm | sm61/dense/**nvrm_theirs.asm** | COLLISION w/ our 1866L driver — rename |
| sm61/dense/nvrm_consts_sm61.inc | sm61/dense/nvrm_consts_sm61.inc | new |
| sm61/dense/pb_sm61.inc | sm61/dense/pb_sm61.inc | new |
| sm61/dense/const_kernel.inc | sm61/dense/const_kernel.inc | new |
| sm61/dense/dot_kernel.inc | sm61/dense/dot_kernel.inc | new |
| sm61/dense/README.md | sm61/dense/README_theirs.md | COLLISION — rename |
| sm61/dense/Makefile | sm61/dense/**Makefile.stages** | COLLISION — rename |
| sm61/dense/tests/ (entire dir) | sm61/dense/tests/ | new |
| sm61/sass_sm61.inc | sm61/**sass_sm61_ops.inc** | RENAMED (shadow-avoidance vs our dense sass_sm61.inc) |
| sm61/reference_sm61.ptx | sm61/reference_sm61.ptx | new |
| sm61/test_sass_sm61.py | sm61/test_sass_sm61.py | new |
| sm61/Makefile | sm61/Makefile | new |
| sm61/README.md | sm61/README.md | new |
| sm61/tools/cu2inc.py | sm61/tools/cu2inc.py | new |

DO NOT copy: sm61/qwen35/.

**Patch include lines (shadowing fixes — verified required):**
1. `sm61/dense/nvrm_theirs.asm:15`: `%include "nvrm_consts.inc"` → `%include "nvrm_consts_theirs.inc"`
2. `sm61/dense/const_kernel.inc:5`: `%include "sass_sm61.inc"` → `%include "sass_sm61_ops.inc"`
3. `sm61/dense/dot_kernel.inc:6`: `%include "sass_sm61.inc"` → `%include "sass_sm61_ops.inc"`
4. `sm61/dense/tests/stage.inc:7`: `%include "nvrm_consts.inc"` → `%include "nvrm_consts_theirs.inc"`
5. `sm61/dense/Makefile.stages`: CONSTS `$(SM70)/nvrm_consts.inc` → `$(SM70)/nvrm_consts_theirs.inc`; nvrm.o rule `nvrm.asm` → `nvrm_theirs.asm`; stage rule dep `../sass_sm61.inc` → `../sass_sm61_ops.inc`.

Include closure (verified): their nvrm.asm includes {nvrm_consts_theirs.inc, nvrm_consts_sm61.inc, pb_sm61.inc, nvrm_rm.inc, nvrm_dma.inc, nvrm_card.inc, nvrm_print.inc}; nvrm_rm.inc → nvrm_defs.inc (only transitive). pb_sem.inc NOT in closure — do not vendor.

**Verify:**
```bash
cd 00-engine/kernels/sm61/dense
make -f Makefile.stages clean && make -f Makefile.stages stages
```
Expected: build/stage{1_card,2_memory,3_channel,4_copy,5_shader} all link. (If a missing-include error appears, the closure list above is incomplete — find the includer with grep, vendor the missing file, re-verify. Do NOT patch around it by editing unrelated files.)

**Commit:** only the vendored+patched files → `feat(sm61): vendor GP102 RM driver stack from feat/gtx-1080-ti`

**Risk:** Low (additive; build fails loudly on missed deps).

---

## Task 2 — In-tree regression: reproduce 5/5 PASS on card 0

1. `head -5 tests/run_stages.sh` — confirm arg convention (card number passed via "$@").
2. `ls /tmp/opencode/open-gpu-kernel-modules /tmp/opencode/open-gpu-doc` — if absent (reboot wiped /tmp), SKIP test-fake (needs NVSRC/NVCLASS); real stages are the gate.
3. `make -f Makefile.stages clean && make -f Makefile.stages stages` (fresh build in our tree).
4. `sh tests/run_stages.sh 0` → expect all five stages PASS. On ANY failure: STOP, `journalctl -k --since "2 minutes ago"` verbatim, report.
5. `journalctl -k --since "1 minute ago" | grep -iE "nvrm|nvidia|xid|gpu"` → no Xid/fault lines.

**Commit:** none (verification-only; evidence goes in the task report).

**Risk:** Low (driver proven on this exact card today).

---

## Task 3 — Our engine still builds + offline gates green

1. `make clean && make all` → build/asm-llm-gpu links (our engine still uses OLD nvrm.asm — untouched by Task 1).
2. `make audit` → audit_sass_sm61.py + provenance_sm61.py 51/51, 0 errors.
3. `make test-core` → 2 pre-existing numpy failures known-OK; nothing new.
4. `make test-toolchain` → 77 ran / 65 pass / 12 skip / 0 fail baseline.

**Commit:** none (verification-only).

**Risk:** Low.

---

## Task 4 — Adapt gpu_model.asm + test_hello.asm to their driver

### Prerequisite A — enumerate their full API (run first, real output)
```bash
grep -n '^global' ../../sm70/dense/nvrm_rm.inc nvrm_theirs.asm
```
Verified surface: nvrm_rm.inc exports base API (gpu_init, gpu_alloc, gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_fill_qmd_base, gpu_dma_copy, sys_write_str, sys_print_u64, sys_print_hex64, g_gpu, g_gpu_poisoned); nvrm_theirs.asm adds gpu_open, gpu_open_compute, gpu_start_compute, gpu_open_copy, rm_control, g_last_call, g_last_args, g_last_errno, g_gpu_rc, g_ce_caps. Their GP102 `gpu_fill_qmd_base(rdi=qmd_ptr, rsi=prog_va, rdx=prog_sz, rcx=cbuf_ptr, r8d, r9d)` validates prog within PROGRAM_REGION (GPU_LOW_VA_BASE) first-4GiB → GPU_ERR_QMD (-40) violation. stage4 uses gpu_dma_copy (same name as ours) — read their signature before adapting.

### Prerequisite B — 4GiB PROGRAM_REGION VA audit (design decision BEFORE edits)
Their QMD dw8 = PROGRAM_OFFSET (32-bit, rel PROGRAM_REGION). Our engine allocs weights (2.5–8GB) + code from one low-VA arena; any SASS/prog VA ≥ PROGRAM_REGION+4GiB → dispatch fails.
1. Read their pattern: `grep -n "GPU_LOW_VA\|PROGRAM_REGION\|REBASE\|alloc" ../../sm61/qwen35/graph.asm` (their 35B model proves the pattern works — sizes-first-then-addresses, one-kind-one-allocation).
2. Audit ours: `grep -n "GPU_ALLOC_\|GPU_LOW_VA\|alloc_qmd_slot\|get_kernel_va\|dma_upload_cpu_to_vram" gpu_model.asm`.
3. Decide + record in task report: allocate code/SASS/QMD/cbuf/pushbuf FIRST (low VAs) so they land < 4GiB, or cap the code sub-window. Mirror their ordering if feasible.

### Mapping table (our call sites → their API)
| Ours (gpu_model.asm) | Their API | Change |
|---|---|---|
| :1364 gpu_init | gpu_open(card) + gpu_open_compute + gpu_start_compute (+ gpu_open_copy where copy needed) | replace init sequence; card num from argv/default 0 |
| :324 gpu_dma_copy | gpu_dma_copy (name matches) | verify signature, adapt args |
| :434 gpu_fill_qmd_base | gpu_fill_qmd_base(rdi,rsi,rdx,rcx,r8d,r9d) | adapt to new signature + v02_01 semantics |
| gpu_alloc ×7 (:1371/:1383/:1389/:1417/:1423/:1472/:1477) | gpu_alloc (name matches) | flag mapping GPU_ALLOC_* vs theirs |
| local alloc_qmd_slot :467/:479/:901/:922/:1043/:1101 | keep local; internal calls per new API | |
| local dma_upload_cpu_to_vram :1431/:1485 | keep local; internal calls per new API | |
| local get_kernel_va :418 | keep local | |
| baked QMD fields (bake_packed_chain ~:3072 .qmd_direct, QMD_REL0_*, dw4/dw6) | v02_01 layout: dw18=(1<<16)\|0x21, dw8=PROGRAM_OFFSET, dw29=(1<<27), dw30=regs<<24, dw31=0x800, dw32/33=cbuf0, dw33\|=(0x30<<19) | grep every bake site: `grep -n "QMD_DW\|\.qmd_direct\|QMD_REL0\|dw4[567]\|dw29\|dw30" gpu_model.asm` |
| semaphore helpers (NVA06C 0xa06c0101 etc.) | theirs: NVA06F_CTRL_CMD_BIND 0xa06f0104, GPFIFO_SCHEDULE 0xa06f0103 | handled inside their driver; remove our stale sem-method code paths if bypassed |

test_hello.asm: same mapping; ADD argv card-number parsing (mirror their tests/stage.inc:88-110 pattern) so `./build/test_hello 0` works.

### Verification (build + offline gates ONLY — hardware is Task 5)
```bash
make clean && make all && make audit && make test-core && make test-toolchain
```
All green (same baselines as Task 3).

**Commit:** `feat(sm61): adapt engine to GP102 RM driver API (QMD v02_01, open-compute sequence)`

**Risk:** Medium (3677L file; QMD migration error-prone). Mitigation: one gate pass after each major edit; record Prerequisite-B decision in report.

---

## Task 5 — Hardware verify: k_smoke numeric PASS

1. `make clean && make test-hello` → build/test_hello links.
2. `./build/test_hello 0` → k_smoke PASS: out[tid]==tid*3+0x1000 for tid<128, sem released.
3. `journalctl -k --since "1 minute ago" | grep -iE "nvrm|xid|gpu"` → clean.
4. FAIL → STOP, capture journal verbatim, report exact error. Do not thrash. Do not attempt hardware fixes (out of scope).

**Commit:** none (evidence in report).

**Risk:** Medium. This is the acceptance gate for the whole port.

---

## Task 6 — Cleanup: canonical names, Makefile, README verdict

1. Pre-check references: `grep -rn "nvrm\.asm\|nvrm_consts\.inc\|nvrm_theirs" ../../sm61/ ../../sm70/dense/Makefile Makefile` — list every consumer.
2. `rm nvrm.asm nvrm_consts.inc` (our old driver; ONLY after Task 5 passed).
3. `mv nvrm_theirs.asm nvrm.asm`; update Makefile nvrm.o rule deps + **CONTROLLER FIX: add `SM70 := ../../sm70/dense` and `-I$(SM70)` to that rule's NASMFLAGS** (their nvrm.asm includes plain names resolving into sm70/dense: nvrm_consts_theirs.inc, nvrm_defs.inc, nvrm_rm.inc, nvrm_card.inc, nvrm_dma.inc; nvrm_print.inc via existing -I$(BASE)).
4. **CONTROLLER FIX — do NOT rename nvrm_consts_theirs.inc back**: our sm70/dense/nvrm_consts.inc (Volta/upstream) still exists and must not be overwritten; the _theirs name + patched include lines (nvrm.asm:15, stage.inc:7, Makefile.stages CONSTS) stay PERMANENT. Only nvrm_theirs.asm→nvrm.asm renames back.
5. Keep Makefile.stages as a separate file (do NOT merge into main Makefile); fix its `nvrm_theirs.asm` refs → `nvrm.asm`. Re-run `make -f Makefile.stages stages` + `sh tests/run_stages.sh 0` → still 5/5.
6. Patch any remaining-file %include of old dense nvrm_consts.inc found in step 1 (e.g. gpu_model.asm/test_hello.asm if present) to their vendored equivalent or remove dead defines.
7. Rewrite sm61/dense/README.md: remove the WRONG "RM dead end / Xid-13 structural" verdict; new Hardware-status section: "GP102 RM driver adopted from feat/gtx-1080-ti (a8b22d1). 5/5 stages PASS on Tesla P40 (card 0) 2026-12-27, dmesg clean; stage5 = numeric verification (SASS stores 0x12345678 to sysmem, sem-gated). k_smoke: <Task-5 result>." Merge useful bits of README_theirs.md; keep our kernel/audit docs.
8. Full regression: `make clean && make all && make audit && make test-core && make test-toolchain && make -f Makefile.stages stages && sh tests/run_stages.sh 0`.

**Commit:** `feat(sm61): cleanup old driver, canonical names, correct README hardware verdict`

**Risk:** Low.

---

## Rollback
Per-task commits; rollback = `git revert <task commit>`. Task 6 deletes files — its revert restores them.

## Failure protocol
Any hardware fail → STOP + journalctl verbatim + report to owner. Never fabricate output. Never touch GPU1. Never nvidia-smi.