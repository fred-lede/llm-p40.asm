# Design: Tesla P40 (Pascal GP102, SM61) Linux-static support for llm.asm

Date: 2026-12-22
Status: approved-pending-owner-review (builder-check incorporated)

## Intent and why

Run the `llm.asm` zero-libc Linux-static LLM inference engine on an NVIDIA
Tesla P40 (Pascal GP102, compute capability 6.1 / `sm_61`, 24 GB GDDR5,
347 GB/s, no display outputs, passive cooling).

The owner has **two P40s**, externally attached to an Intel Ultra 5 machine
(no spare PCIe slot): one through an NVMe-to-PCIe adapter, one through a
Thunderbolt 4 enclosure. Host: **Ubuntu 24.04**, proprietary NVIDIA driver
**580.196.07** (CUDA 13.0 runtime).

Why P40: 24 GB of VRAM at low cost is enough for 14B–32B-class Q4/Q8 GGUF
models. The repo currently has **zero Pascal support** — the oldest NVIDIA
packs are `sm70` (Volta, Linux-static verified) and `sm37` (Kepler, kernel
pack only, never ran on hardware, no driver path).

## Path decision (settled)

**Linux-static only. No bare-metal UEFI path.**

- Pascal, like Volta GV100, predates NVIDIA's GSP-RM firmware; the existing
  bare-metal NVIDIA drivers (ga10x/gb20x) are built on GSP bring-up. The
  sm70 target explicitly excludes bare-metal for exactly this reason
  (`targets/nvidia-gv100.mk`: "UEFI bare-metal excluded: GV100 lacks GSP-RM").
- Both cards are externally attached hot-plug devices (NVMe adapter / TB4);
  a UEFI boot path is not applicable.
- The Linux-static pattern is proven: `nvrm.asm` talks directly to
  `/dev/nvidiactl`, `/dev/nvidia<N>`, `/dev/nvidia-uvm` on the proprietary
  580.x driver with zero libc/libcuda. Driver 580.196.07 is the last NVIDIA
  branch supporting Pascal, so the runtime side is safe.

## Goals (v1 — end-to-end, full host-required pack)

**Scope decision (owner, 2026-12-22): v1 is end-to-end, not a demo pack.**
The authoritative v1 kernel set is **the surface the reused dense host
actually dispatches**, audited from `kernels/sm70/dense/gpu_model.asm`
(~70 `k_*` symbols including format and precision variants) — NOT the
literal eight-kernel sm37-style list. The eight-kernel set survives only as
the M2 CPU-verifiable checkpoint on the way to M3.

1. `00-engine/targets/nvidia-p40.mk` target manifest (naming per repo
   convention; builder may prefer `nvidia-gp102` — settle by convention).
2. SM61 SASS encoding support, verified by differential decode against
   CUDA 12.x `nvdisasm -b SM61` (CUDA 13 dropped SM61 tooling; sm70 set the
   precedent of pinning a 12.x nvdisasm for offline verification).
3. `00-engine/kernels/sm61/` kernel pack covering the host-required decode
   surface for Qwen3 dense GGUF, reusing the sm70/sm86 dense host stack
   (GGUF loader, sampling, tokenizer, serve ABI) via the existing `BASE`
   reuse pattern:
   - `k_smoke` (`out[i] = i*3 + base`) — first real-hardware PASS gate
   - embedding dequant: Q8_0, Q4_K, Q6_K (single + batch variants as the
     host dispatches them)
   - matvec: Q8_0, Q4_K (+4w split), Q6_K, SwiGLU fused gate+up — all on
     **DP4A `IDP.4A`** (sm_61 INT8 dot4). GP102 has **no Tensor Cores** and
     FP16 runs at 1/64 rate, so every matmul path is DP4A/FP32 SIMT.
   - argmax two-stage
   - `k_fused_qk_rope_gqa` — one decode step of attention, head_dim 128,
     **FP32 KV cache** (v1), same parameter contract as the sm37/sm86
     counterparts (`c[0x0][0x140]`)
   - **Prefill without Tensor Cores:** DP4A GEMM and/or FP32 SIMT chunked
     matvec. The sm70 `k_gemm_imma_*` / `k_*_hmma_*` symbols become
     EXIT-only stubs or host-guarded dispatch (sm70 audit precedent: 9
     EXIT-only stubs already exist there). Strategy decided at M3 with
     measurements.
4. Pascal NVRM adaptation of `nvrm.asm`: compute / copy / GPFIFO / usermode
   hardware classes, QMD version and layout delta vs Volta `QMDv02_02`, RM
   control commands. Exact IDs are an M0 research item.
5. End-to-end generation of **Qwen3-4B and Qwen3-8B** (Q8_0 and Q4_K_M) on
   one P40 with **FP32 KV**, plus the OpenAI-compatible HTTP server path.
6. Differential verification against llama.cpp using the existing
   `verify_gguf.py` harness pattern.
7. Second P40 usable as an independent second instance via `--gpu N`.

## Non-goals (v1)

- Bare-metal UEFI (see path decision).
- Tensor Core prefill — GP102 has none; no HMMA/IMMA tiles.
- HFMA2/FP16 compute paths — GP102 FP16 is 1/64 of FP32 rate.
- **FP16 KV cache** — v1 is FP32-KV only. The host already exposes
  `--kv-fp16`; the sm61 attention kernel ships the FP32 contract (sm37
  style) and `--kv-fp16` is rejected on this target until a later phase.
  FP16 KV becomes mandatory only if/when 32B-on-one-card is pursued.
- **32B acceptance** — not a v1 target (~20 GB Q4_K on 24 GB is tight and
  forces FP16 KV). 32B belongs to v2 dual-card PP territory (48 GB).
- Qwen3.5 MoE / DeltaNet pack — dense Qwen3 only.
- Multi-GPU tensor parallelism — deferred; see v2.
- Other Pascal SKUs (P100 etc.) — P40 is the verification target; anything
  else is "should work, untested".
- Maxwell sm_5x (GTX 850M question) — separate, larger, likely not worth
  it; not this document.

## v2 (post-v1, owner-approved direction)

**Dual-card pipeline parallel (PP), layer-split.** Card 0 runs the first
half of the layers, card 1 the second half; hidden state (~20 KB/token)
crosses via host RAM — negligible against decode compute. Both cards share
the one SM61 kernel pack; the work is a second NVRM channel plus host-side
layer-split orchestration. Purpose: 24+24 = 48 GB capacity → 32B/70B-class
models that a single P40 cannot hold. The two cards ride different links
(NVMe adapter, TB4; no NVLink, P2P likely blocked by ACS/root-port
separation) — PP is immune to the asymmetry because it only passes one
hidden-state buffer per boundary. TP (tensor split, ~2x decode) stays
deferred until v2 PP measurements justify it; the slower link would cap it.

## Constraints

- Host: Intel Ultra 5, Ubuntu 24.04, driver 580.196.07, CUDA 13.0 toolkit
  present. SM61 verification requires a side-installed CUDA 12.x
  `nvdisasm`/`ptxas` (offline tools only; same situation sm70 documents).
- Zero libc / libcuda / cuBLAS at build and run time (repo-wide rule).
- P40 is passively cooled: the owner must provide forced airflow. Hardware
  note for the README, not a code concern.
- External attach quirks documented in the pack README: TB4 needs `bolt`
  authorization before the GPU enumerates; the NVMe-adapter card needs a
  PCIe rescan/hotplug note. Neither changes code paths.
- Repo license is MITNC-1.0 (MIT + NO CLAUDE). Whether this work is offered
  upstream as a PR is the owner's call; v1 lands in the owner's fork.

## Milestones

- **M0 — Research.** Pascal RM hardware classes (compute/copy/GPFIFO/
  usermode), QMD version + field delta vs Volta `QMDv02_02` (256 B),
  SASS encoding delta vs SM70 (no uniform register file, no HMMA, DP4A
  forms), the authoritative host-dispatched symbol list from
  `gpu_model.asm`, verified against CUDA 12.x `nvdisasm -b SM61` and the
  open-gpu-kernel-modules GP102 headers. Output: findings note in the pack
  README.
- **M1 — Toolchain + smoke.** SM61 encoding support + `k_smoke`; first
  PASS on the real P40.
- **M2 — Decode checkpoint.** The eight-kernel core set matches an
  independent NumPy CPU reference (`reference_sm61.py`, sm37 pattern)
  on-host.
- **M3 — End-to-end v1.** Qwen3-4B and Qwen3-8B (Q8_0 + Q4_K_M, FP32 KV)
  generate on one P40; HTTP server path works; llama.cpp differential via
  `verify_gguf.py`; prefill strategy fixed with measurements.
- **M4 — Second card + docs.** `--gpu 1` instance verified; README +
  target docs updated.
- **v2 — Dual-card PP** (separate phase, see above).

## Decisions made during design review (owner may veto)

1. **Authoritative v1 kernel set = host-required surface** (builder-check
   finding: the eight-kernel list cannot reach end-to-end; `gpu_model.asm`
   references ~70 `k_*` symbols). The eight-kernel set is demoted to the M2
   CPU checkpoint. Rationale: owner chose end-to-end (option A) over
   demo-only (option B).
2. **Prefill = DP4A/FP32 SIMT**, HMMA/IMMA symbols stubbed or guarded —
   GP102 has no Tensor Cores; this is forced by hardware, not a choice.
3. **v1 KV = FP32 only**; `--kv-fp16` rejected on sm61 until a later
   phase. Rationale: acceptance is 4B/8B where FP32 KV fits comfortably;
   FP16 KV only becomes mandatory for 32B-on-one-card, which moved to v2.
4. **Acceptance = Qwen3-4B/8B** (owner: "先用小模型驗收").
5. **Dual-card PP = v2** (owner agreed to the staged proposal); TP deferred
   behind v2 measurements.
6. **Toolchain mechanism** (extend `sass-toolchain` with `--arch SM61`,
   sm70 precedent, vs standalone NASM macros, sm37 precedent) stays with
   the builder — prefer whichever verifies cleanly against 12.x nvdisasm
   with least risk.

## Left to the builder

- Exact Pascal class IDs / QMD layout (M0 research; do not guess into code
  without a differential check).
- Prefill kernel structure (DP4A GEMM tiles vs chunked FP32 SIMT matvec) —
  decide at M3 with measurements; v1 ships whatever verifies.
- Quant coverage polish beyond what the 4B/8B acceptance needs (Q6_K
  included only if the DP4A encoding work is shared; else defer).
- Kernel parameter ABI details: mirror the sm37/sm86 contract so host code
  is reusable verbatim.