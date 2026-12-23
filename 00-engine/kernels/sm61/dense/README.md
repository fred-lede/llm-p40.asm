# Pascal `SM61` (`GP102` / Tesla P40, P4) Pure-NASM Single-GPU Engine

Pure Linux x86-64 NASM + hand-assembled NVIDIA Pascal `SM61` SASS LLM inference engine for **Tesla P40 24GB and Tesla P4 (GP102 family)** — built with **only `nasm` and `ld`** (zero C/C++, zero `libc`, zero `libcuda.so`, zero `nvcc` at runtime; `ptxas`/`nvdisasm` are offline SASS-source tooling only).

> **Hardware status: BLOCKED — init/upload PASS, inference dispatch blocked by RM-internal GR ctxgen.** On the reference host's Tesla P40 (GP102, driver 580.196.07) the engine now passes device init, VRAM model load, 311-QMD graph bake, and prompt-token upload end-to-end (E6 MapToCpu fix: `length=0x200 KeplerAControlGPFifo`, mirror GPPut into RM-allocated USERD). The remaining blocker is a **context-class mismatch at the FIFO engine**: the channel's GR context is `0xC197` (PASCAL_B 3D) while compute methods dispatch as `0xC1C0`/`0x8060` → deterministic `Xid 13 Graphics Exception: Class 0xc1c0 Subchannel 0x1 Mismatch` before QMD dispatch. Rounds 7–9 proved this is **not client-fixable**: no COMPUTE engineType exists in the RM API (`NV2080_ENGINE_TYPE`/`RM_ENGINE_TYPE`: NULL/GRAPHICS/GR1-7/COPY only — Pascal compute runs on GR), `SET_OBJECT` subchannel rebind cannot change the channel context class, and the Volta-proven QMD dispatch delta (`0x0060`+`0x02b4`/`0x02bc`+`0x1698` on subch1) still faults identically. A final unified-channel battery (single multi-class channel with compute/copy children — libcuda's own topology — plus its no-`SET_OBJECT` variant) reproduced the byte-identical fault: the multi-class hypothesis is refuted (the channel context stays `0xC197` regardless of child topology) and the compute-dispatch catch-22 is confirmed (subch1 is not compute-bound without `SET_OBJECT`, and `SET_OBJECT(0xC1C0)` mismatches the GR context with it) — every client-reachable channel configuration is exhausted. A final lead battery (non-NULL `NV_GR_ALLOCATION_PARAMETERS` for the compute child — the struct's only open-source consumer is the vGPU RPC path, and libcuda's own alloc passes an all-zero 16-byte blob; plus per-channel `GR_GET_CTX_BUFFER_SIZE` wiring — the query returns `0xbf5000` for our channel, identical to all eight of libcuda's, and no control can pass a ctx buffer to RM because `kernel_channel.c:224-225` shows libcuda `flags=0` → RM allocates ctx buffers internally at channel creation) also faults byte-identically: client-side ctx-class construction is fully exhausted, and under the proprietary RM (`580.x`) the ctx image is kernel-internal with no client injection path. A fix requires the RM-internal GR ctxgen context image (nouveau `gf100_grctx` port — large, unverifiable against the proprietary RM); the only coherent alternative is a nouveau driver-layer rewrite, where ctxgen is client-controlled. A static field-by-field diff against the verified sm86 Linux-static reference (`PORTING_SM89.md`: compute dispatch works on Ada/Ampere with the same alloc shape) confirms the sm61 sequence is shape-identical once chip-mandated differences are removed — neither path allocates a 3D object, the `0xC197` GR context is built entirely inside RM ctxgen on both, and the R580 368 B `NV_CHANNEL_ALLOC_PARAMS` layout is compliant — so the identical client inputs that yield a compute-capable context on Ampere/Ada yield only the `0xC197` 3D context on GP102: chip-generation RM behaviour, not a fork divergence (and R580 is the last Pascal driver branch, so no driver update can change this). End-to-end generation, server, and dual-card runs (Task 4 Steps 7–8, Task 5 Step 1) remain deferred to this hardware gate. Everything verified in this README is **offline-only** (build, static SASS audits, byte-exact provenance, CPU test suites); no hardware generation PASS is claimed anywhere.

## Key Capabilities

- **Pascal `GP102` (`SM61`) Direct NVRM/UVM Driver (`nvrm.asm`, `nvrm_consts.inc`):**
  - Talks directly to `/dev/nvidiactl`, `/dev/nvidia<N>`, and `/dev/nvidia-uvm` on proprietary NVIDIA `580.x` drivers (cross-checked against `580.196.07` DKMS headers).
  - Uses Pascal hardware classes: `PASCAL_CHANNEL_GPFIFO_A (0xC06F)`, `PASCAL_COMPUTE_A (0xC0C0)`, `PASCAL_DMA_COPY_A (0xC0B5)`, with `QMDv01_07` launches and the `c[0x0][0x140+]` param-block ABI.
  - Single-GPU device selection (`--gpu N`, validated `0..63`) and sticky timeout/poisoning propagation (`GPU_ERR_TIMEOUT = -110`, `g_gpu_poisoned`).
- **Kernel inventory (`make -C kernels/sm61/dense audit`): 52 real + 13 `EXIT`-only stubs + 2 symbol aliases = 67 exported `k_*` symbols / 45152 SM61 slots / 361216 B `.rodata`; 0 illegal opcodes.** Hard gates: `sass.py verify --arch SM61` (65 entries / 45152 instructions / 0 errors / 0 warnings) and byte-exact ptxas provenance for **51/51** PTX-derived streams (`provenance_sm61.py`, wired into `make audit`).
- **Decode:** `Q8_0`/`Q4_K`/`Q6_K` `IDP.4A` (`dp4a`) matvecs with split-K `4w` dispatch, compacted SwiGLU, `Q8_1` quantized-decode family, and fused `k_fused_qk_rope_gqa` (RMSNorm + RoPE + causal GQA + KV write) with a fused 8-lane sub-warp `Q8_1` output epilogue (`p_px_q8`/`p_px_sc` at `0x1d0`/`0x1d8`).
- **Prefill (Qwen3-4B path): DP4A SIMT GEMM family** — `k_gemm_q8_0_dp4a` / `k_gemm_q4_k_dp4a` / `k_gemm_q6_k_dp4a` (block 256, CTA 64b×64m, in-kernel per-32-block `Q8_1` X-quant, static shmem ≤ 48 KB). **No HMMA/IMMA anywhere on the live path**: GP102 has no tensor cores; the 13 `EXIT`-only stubs (HMMA/IMMA/quantizer trio) are unreachable, and `stub_guard` makes the host fail loudly (`sys_exit_group(1)`) if a stub is ever baked or re-patched onto a live path.
- **Audit transparency:** `audit_sass_sm61.py` separates real kernels from stubs/aliases, word-verifies nvdisasm NOP-run quirks against canonical `0x50B0000000070F00`, and checks containment in the linked image; `provenance_sm61.py` recompiles every `ptx/*.ptx` and compares against the linked `.rodata` byte-for-byte (dual ptxas generations: `-O0` = 44 streams, default-opt = 7).
- Shared host helpers (`sampling.asm`, `tokenizer_gguf.asm`, `chat_io.inc`, `gguf_consts.inc`, pretokenizer) and verifiers are reused from `../../sm86/dense` via `BASE`.

> **Scope note:** Linux Static ELF engine only (`bin/asm-llm-gpu`, `bin/asm-llm-server`, `bin/llm-asm`). UEFI bare-metal is excluded (P40 lacks GSP-RM). Single-GPU build: `--pp`/`--tp` > 1 and `--kv-fp16` are rejected during argument parsing, **before any `/dev/nvidia*` open** (`main.asm:390-392`/`:533` gpu-range, `:213`/`:567-572` kv-fp16; `gpu_init` is only reached from `gpu_model.asm:1343` after parsing). Out of scope by spec: 32B+ models, MoE, TP/PP, Maxwell, FP16 KV cache.

## Build & Verify (offline)

```bash
cd 00-engine

# Build and verify static zero-libc ELF binaries
make TARGET=nvidia-p40 verify-static

# SM61 SASS audit (inventory + illegal-opcode + byte-exact provenance), CPU suites
make -C kernels/sm61/dense audit test-gguf-cpu test-sampling test-core
python3 -m unittest discover -s tools/sass-toolchain -v

# Differential SASS verification against nvdisasm — CURRENTLY BLOCKED on
# CUDA 12.0.140: `nvdisasm -b SM61` misdecodes control words on the full
# image, so this command fails deterministically (Makefile:116 Error 2) on
# this host. Kept here as the intended differential (it works on Volta, where
# the sm70 README borrowed it from); pending toolchain work. Use a CUDA 12.x
# nvdisasm when retried (CUDA 13.x dropped Pascal/SM61 support).
# Working differential today: byte-exact ptxas provenance via `make audit`
# above (PROVENANCE OK, 51/51 streams) + the audit's word-verified NOP checks.
make TARGET=nvidia-p40 verify-sass NVDISASM=/usr/bin/nvdisasm
```

Notes:

- `test-hello` (hardware smoke) is **not** part of the offline suite and is currently blocked by the bring-up issue above.
- CUDA 12.0's `nvdisasm -b SM61` misdecodes some control words on full images ("Unrecognized operation for functional unit 'uC'"); the pack's provenance path therefore uses `nvdisasm --print-instruction-encoding` **without** `-b`, and the audit cross-checks any error address against the word-verified canonical NOP.
- `make TARGET=nvidia-p40 test-cpu`'s baremetal-ISO step is a known pre-existing failure on hosts without `/mnt/ssd` (host-artifact dependency, unrelated to this pack).

## Host notes (attach quirks & cooling)

- Reference host: two Tesla P40 (`GP102GL`) at `04:00.0` / `aa:00.0`, driver `580.196.07`, Ubuntu 24.04. Both cards are passively cooled datacenter parts — **directed airflow is mandatory** for sustained inference (owner's responsibility; thermal throttling/shutdown under load is expected without it).
- TB4-externalized cards must be authorized with `bolt` before they appear on the PCIe bus.
- Cards in NVMe-adapter slots may need a PCIe bus rescan to enumerate.
- Every hardware run must be gated on `nvidia-smi` with ≥ 10 GB free on the chosen card; both cards shared other workloads during development.

## Run (awaiting hardware gate)

```bash
# Single P40 (Qwen3-4B dense; --kv-fp16 is rejected on this pack)
./bin/asm-llm-gpu -m Qwen3-4B-Q4_K_M.gguf --gpu 0 -p "Explain Pascal DP4A in one sentence." -n 64

# OpenAI-compatible HTTP server backed by a single P40
./bin/asm-llm-server --engine ./bin/asm-llm-gpu --engine-arg -m --engine-arg Qwen3-4B-Q4_K_M.gguf --engine-arg --serve-abi --model qwen3-4b --template qwen3 --host 127.0.0.1 --port 8080
```

Out-of-range device indices are rejected cleanly before any device open, e.g. `--gpu 99` → `[ERR] Invalid or out-of-range --gpu index (expected 0..63): 99` (exit 1; verified by safe run — rejection is in argument parsing, `gpu_init` is unreachable before it).