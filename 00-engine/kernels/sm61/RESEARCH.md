# RESEARCH.md — Tesla P40 (GP102, SM61) bring-up research

Task 1 of the SM61 project. Target: 2× Tesla P40 (GP102GL), driver 580.196.07,
CUDA 12.0 V12.0.140 (`/usr/bin/ptxas`, `/usr/bin/nvdisasm` — last CUDA release
with SM61; CUDA 13 dropped it). All empirical values below were produced on
this machine; every claim cites a header path+line, an exact command + observed
output, or a repo file+line. Where sources disagree, both are recorded.

Method notes:
- Open-source headers: `NVIDIA/open-gpu-doc` shallow clone at
  `/tmp/opencode/open-gpu-doc` (Pascal class headers under `classes/`);
  `NVIDIA/open-gpu-kernel-modules` at `/tmp/opencode/open-gpu-kernel-modules`.
- Driver cross-check: proprietary DKMS source `/usr/src/nvidia-580.196.07`
  (has its own `nvidia-uvm/clc06f.h`, `nvidia-uvm/clc36f.h`).
- Empirical SASS: PTX stubs → `ptxas -arch=sm_61` → cubin → extract `.text*`
  section (ELF walk, `/tmp/opencode/sass61/disasm.py`) →
  `nvdisasm -b SM61 --print-instruction-encoding <raw.bin>`.
  Lesson: `nvdisasm -b` accepts RAW instruction binaries only (its help:
  "the input file is assumed to contain a raw instruction binary"); passing a
  cubin ELF to `-b` yields `nvdisasm error : Unrecognized operation for
  functional unit 'uC'`. For ELF cubins use `cuobjdump -sass` (works, no
  encodings in the per-word form needed here) or the extract+raw pipeline.
- Full encoding dump: `/tmp/opencode/sass61/matrix.txt` (SM61+SM70 per stub).

## §1 RM classes, channels, submission (Pascal vs the repo's Volta path)

Class IDs (open-gpu-doc unless noted; 580-driver copy in parens where checked):

| Class | ID | Source |
|---|---|---|
| PASCAL_CHANNEL_GPFIFO_A | 0xC06F | `classes/host/clc06f.h:42` (580: `/usr/src/nvidia-580.196.07/nvidia-uvm/clc06f.h:43`) |
| PASCAL_COMPUTE_A | 0xC0C0 | `classes/compute/clc0c0.h:31` (A-series = GP100 only) |
| PASCAL_DMA_COPY_A | 0xC0B5 | `classes/dma-copy/clc0b5.h:33` (580: `clc0b5.h:33` per earlier grep) |
| PASCAL_A (generic pre-Volta 3D class; informational only — GP102 uses the C06F channel + B-series IDs above) | 0xC097 | `classes/3d/clc097.h:32` (verified: `#define PASCAL_A 0xC097`) |
| PASCAL_B / PASCAL_COMPUTE_B | 0xC197 / 0xC1C0 | `classes/3d/clc197.h:32` / `classes/compute/clc1c0.h:31` (B-series — GP102/GP104/GP106 are B-series; GP102/P40 compute = PASCAL_COMPUTE_B 0xC1C0 per nouveau `nvkm/engine/gr/gp102.c:125-129` sclass `{-1, -1, PASCAL_COMPUTE_B}`) |
| USERMODE_A | 0xC361 = Volta+ ONLY | no USERMODE class exists for Pascal (grep of open-gpu-doc `classes/` finds USERMODE only under c361/c461/c561/c661/c761) |

Series mapping (corrected 2026-12-22): GP100 = A-series (PASCAL_COMPUTE_A
0xC0C0); GP102/GP104/GP106 = B-series (PASCAL_COMPUTE_B 0xC1C0 — citations:
`classes/compute/clc1c0.h:31`, nouveau `nvkm/engine/gr/gp102.c:125-129`).
Consequence: the observed `NV_ERR_NOT_SUPPORTED` (0x56) on attaching 0xC0C0
to the GP102 compute channel (task-2 report, E-series runs) is CORRECT
expected behavior — GP102 is not A-series; 0xC1C0 allocates OK on this
machine's GP102GL.

Compute-channel methods — NVC0C0 offsets are IDENTICAL to NVC3C0 (Volta) for
everything the repo uses (verified side by side):

| Method | Offset | NVC0C0 / NVC3C0 |
|---|---|---|
| SET_OBJECT | 0x0000 | `clc0c0.h:33` / `clc3c0.h` same |
| WAIT_FOR_IDLE | 0x0110 | `clc0c0.h:51` |
| SET_QMD_VERSION | 0x0288 | `clc0c0.h:322` (CURRENT 15:0, OLDEST_SUPPORTED 31:16) |
| CHECK_QMD_VERSION | 0x0290 | `clc0c0.h:331` |
| SET_SHADER_SHARED_MEMORY_WINDOW_A | 0x02a0 | `clc0c0.h:346` / `clc3c0.h:310` |
| SEND_PCAS_A | 0x02b4 | `clc0c0.h:355` (QMD_ADDRESS_SHIFTED8 31:0) / `clc3c0.h:327` |
| SEND_SIGNALING_PCAS_B | 0x02bc | `clc0c0.h:362` / `clc3c0.h:334` |
| SET_INLINE_QMD_ADDRESS_A | 0x0318 | `clc0c0.h:392` |
| SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A | 0x02e4 | `clc0c0.h:370` |
| SET_SHADER_LOCAL_MEMORY_A | 0x0790 | `clc0c0.h:500` |
| SET_SHADER_LOCAL_MEMORY_WINDOW_A | 0x07b0 | `clc0c0.h:506` |
| INVALIDATE_SHADER_CACHES_NO_WFI | 0x1698 | `clc0c0.h:652` |

DMA-copy channel methods (NVC0B5, PASCAL_DMA_COPY_A 0xC0B5) — identical
offsets to the repo's Volta usage: SET_SEMAPHORE_A 0x240
(`clc0b5.h:39`), LAUNCH_DMA 0x300 (`clc0b5.h:66`), OFFSET_IN_UPPER 0x400
(`clc0b5.h:126`), OFFSET_IN_LOWER 0x404 (`clc0b5.h:128`), LINE_LENGTH_IN
0x418 (`clc0b5.h:138`).

Deltas Task 2 must handle (§1 findings):

1. **No USERMODE / no BAR0 doorbell on Pascal.** The repo's Volta flow maps a
   usermode BAR0 doorbell (`nvrm_consts.inc:215` `USERMODE_DOORBELL_OFF 0x90`;
   `nvrm.asm:626` writes GPPut then doorbell). Pascal notification = write
   `USERD.GPPut` only (PBDMA polls it). USERD offsets are the same:
   GPGet 0x88 / GPPut 0x8C (repo `nvrm_consts.inc:211-212`; NVC06F control
   object GPGet@0x88/GPPut@0x8C per 580 `clc06f.h` grep). Drop the doorbell
   write (`nvrm.asm:628-630`).
2. **USERD/GPFIFO placement:** repo keeps rings+USERD in VRAM
   (`nvrm.asm:62` `GPU_GPFIFO_VA` = 3 MiB contiguous VRAM). Pre-Volta
   PBDMA reading USERD from VRAM is UNVERIFIED — hardware-verification item
   for Task 2 (driver may require sysmem).
3. **Channel semaphores:** NVC06F_SEMAPHOREA-D at 0x10/0x14/0x18/0x1C
   (`clc06f.h:75`, 580 copy `clc06f.h:76`) — same slot numbers as NVC36F.
   Volta-only: SEM_ADDR_LO 0x5c / SEM_EXECUTE 0x6c are ABSENT from
   `clc06f.h` (grep). Repo has 4 SEM_ADDR_LO usage sites (b3 grep of
   `nvrm.asm`) → replace with SEMAPHOREA-D + LAUNCH_DMA semaphore ops.
   Semaphore payload is 32-bit (SEMAPHOREC payload 31:0); repo's `gpu_wait_u64`
   polls u64 — adapt to 32-bit + ACQ_GEQ (op codes: ACQUIRE=1, RELEASE=2,
   ACQ_GEQ=4 per `clc06f.h` semaphore D field, b3 grep).
4. **GPFIFO entry format is IDENTICAL** pre/post Volta: NVC06F_GP_ENTRY
   `clc06f.h:207-233` (ENTRY0.GET 31:2, ENTRY1: GET_HI 7:0, PRIV 8, LEVEL 9,
   LENGTH 30:10, SYNC 31) == NVC36F `clc36f.h:266-278` (b3 comparison).
   Repo's entry builder (`nvrm.asm:614-621`) carries over unchanged.
5. **DMA method header format — one real delta.** NVC06F new-style header:
   DMA_METHOD_ADDRESS 11:0 (`clc06f.h:232`), SUBCHANNEL 15:13, SEC_OP 31:29
   (`clc06f.h:244`); legacy style: DMA_ADDRESS 12:2, SUBCH 15:13, OPCODE3
   17:16, COUNT 28:18, OPCODE 31:29 (METHOD=0, NONINC=2) (`clc06f.h:297-304`).
   Repo NVM_HDR = `(2<<28)|(cnt<<16)|(subc<<13)|(mthd>>2)` — i.e. count occupies
   28:16 (13 bits), which OVERLAPS NVC06F's OPCODE3 17:16 field. Volta
   (NVC36F) count layout differs (13-bit count, no OPCODE3). Task 2 must
   re-split the count field for Pascal (SEC_OP/address/subchannel match;
   count bits do NOT — recorded both formats, do not guess).
6. **Channel group:** KEPLER_CHANNEL_GROUP_A / NVA06C is chip-agnostic;
   GPFIFO_SCHEDULE ctrl 0xa06c0101 (`ctrla06c.h:97`) — repo's usage carries
   over (b3 grep).
7. **WORK_SUBMIT_TOKEN is Volta-only** (NVC36F ctrlc36f.h:79; `nvrm.asm:1344`
   and `:1432` call NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN) → remove
   token machinery for Pascal (b3 finding).
8. **GP102 is outside the open driver's supported matrix (Turing+)**
   (`open-gpu-kernel-modules` `src/common/inc/swref/.../rmconfig.h:135` per b3
   grep) — irrelevant to the host (proprietary 580 driver is what runs). The
   tree nevertheless ships Pascal arch code incl. the GP102 FIFO HAL
   `src/nvidia/src/kernel/gpu/fifo/arch/pascal/kernel_fifo_gp102.c` (runqueue
   rules :84-116, SCG rule :52-59) and
   `src/nvidia/src/kernel/gpu/mem_sys/arch/pascal/kern_mem_sys_gp102.c`;
   Pascal values come from the generic Pascal-era (C06F/C0C0/C0B5) headers.

## §2 QMD — PASCAL_COMPUTE_A (0xC0C0), NVC0C0 QMD layouts

Authoritative source: `/tmp/opencode/open-gpu-doc/classes/compute/clc0c0qmd.h`
(Pascal compute QMD; contains QMDV01_07, QMDV02_00, QMDV02_01 layouts).

Version situation (recorded per "sources disagree" rule):
- The header defines three versions: V01_07 (from line 44), V02_00 (~273),
  V02_01 (~474). Max field bit for V01_07 = MW(2047:2016) DEBUG_ID_LOWER →
  2048 bits = 64 dwords = **256 bytes** — same size as the repo's Volta QMD
  (`nvrm_consts.inc:323` `QMD_SIZE 256`).
- Secondary source (TheTom/pascal-egpu RESEARCH.md, via b2/b3 web research)
  claims the 580 driver uses QMD_VERSION=7, MAJOR=1 (V01_07) on Pascal.
- The driver selects the expected version per channel via SET_QMD_VERSION
  (0x0288) / CHECK_QMD_VERSION (0x0290) — `clc0c0.h:322,331`.
- **Decision for Task 2:** target **V01_07** as primary (most-documented,
  matches the external claim); keep V02_01 positions as the Volta-aligned
  fallback (V02_01 matches the repo's Volta dw layout for every field the repo
  touches EXCEPT it has no PROGRAM_ADDRESS, no REGISTER_COUNT_V, and no
  L1_CONFIGURATION — dw20[31:8] is reserved in V02_01; b3 analysis).
  Hardware validation on the P40 is the final arbiter.

Key V01_07 fields (MW bit ranges from `clc0c0qmd.h`; dw = bit/32):

| Field | MW | dw:bits | Repo Volta equivalent (`nvrm_consts.inc`) | Match? |
|---|---|---|---|---|
| OUTER_PUT/GET, INNER_GET/PUT | MW(30:0)/(62:32)/(94:64)/(126:96) | dw0-3 | (repo leaves zero) | n/a |
| DEPENDENT_QMD_POINTER | MW(191:160) | dw5[31:0] | `QMD_DEP0_PTR_OFF` = dw15 (`nvrm_consts.inc:331`) | **DIFF dw** |
| QMD_GROUP_ID | MW(197:192) | dw6[5:0] | `QMD_DW4_FLAGS` dw4[6:0] (`nvrm_consts.inc:325`) | **DIFF** |
| SM_GLOBAL_CACHING_ENABLE | MW(198:198) | dw6[6] | dw4[7] (`nvrm_consts.inc:325`) | **DIFF** |
| RUN_CTA_IN_ONE_SM_PARTITION / IS_QUEUE / ADD_TO_HEAD | MW(199)/(200)/(201) | dw6[7]/[8]/[9] | — | n/a |
| SEMAPHORE_RELEASE_ENABLE0/1 | MW(202)/(203) | dw6[10]/[11] | `QMD_DW4_REL0_EN` dw4[10] (`nvrm_consts.inc:326`) | same bit, **DIFF dw** |
| REQUIRE_SCHEDULING_PCAS | MW(204) | dw6[12] | — | n/a |
| DEPENDENT_QMD_SCHEDULE_ENABLE / TYPE | MW(205)/(206) | dw6[13]/[14] | `QMD_DW4_DEP_LINK` dw4[13:14] (`nvrm_consts.inc:327`) | same bits, **DIFF dw** |
| DEPENDENT_QMD_FIELD_COPY | MW(207) | dw6[15] | — | n/a |
| CIRCULAR_QUEUE_SIZE | MW(248:224) | dw7[24:0] | — | n/a |
| INVALIDATE_TEXTURE_HEADER/SAMPLER/DATA/SHADER_DATA/INSTR/CONSTANT_CACHE | MW(250)-(255) | dw7[31:26] | `QMD_DW5_INVALIDATE` dw5[29] (`nvrm_consts.inc:328`) | **DIFF dw+bit** (shader-data = MW(253) = dw7[29]) |
| **PROGRAM_OFFSET** | MW(287:256) | **dw8[31:0]** | Volta `PROGRAM_ADDRESS` 64-bit dw48/49 | **DIFF — no 64-bit program address on Pascal; semantics OPEN (see below)** |
| CIRCULAR_QUEUE_ADDR_LOWER/UPPER/ENTRY_SIZE | MW(319:288)/(327:320)/(351:336) | dw9 / dw10[7:0] / dw10[31:16] | — | n/a (candidate program-base mechanism, OPEN) |
| RELEASE_MEMBAR_TYPE | MW(366) | dw11[14] | `QMD_DW11_FLAGS` bit14 (`nvrm_consts.inc:329`) | SAME |
| CWD_MEMBAR_TYPE | MW(369:368) | dw11[17:16] | dw11[17:16] (`nvrm_consts.inc:329`) | SAME |
| CWD_REFERENCE_COUNT_ID | MW(357:352) | dw11[5:0] | — | n/a |
| API_VISIBLE_CALL_LIMIT | MW(378) | dw11[26] | dw11[26] (`nvrm_consts.inc:329`) | SAME |
| SAMPLER_INDEX | MW(382) | dw11[30] | dw11[30] (`nvrm_consts.inc:329`) | SAME |
| CTA_RASTER_WIDTH/HEIGHT/DEPTH | MW(415:384)/(431:416)/(447:432) | dw12/dw13/dw13[31:16] | grid W dw12, H dw13, D dw14 (`nvrm.asm:827`) | **DIFF for DEPTH** (W/H SAME; Pascal packs D into dw13[31:16], Volta into dw14) |
| CTA_RASTER_*_RESUME | MW(479:448)-(511:496) | W dw14 / H dw15[15:0] / D dw15[31:16] | — | n/a |
| SHARED_MEMORY_SIZE | MW(561:544) | dw17[17:0] | dw17[17:0] (`nvrm_consts.inc:341` area) | SAME |
| (Volta SMEM_CFG/MAX_SMEM_CFG dw17[31:18]) | absent in V01_07 | — | `QMD_MAX_SMEM_CFG_VOLTA` dw17[31:25] (`nvrm_consts.inc:341`) | **DIFF — Pascal uses L1_CONFIGURATION instead** |
| QMD_VERSION (minor) | MW(579:576) | dw18[3:0] | `QMD_VERSION_V02_02 0x22` dw18[7:0] (`nvrm_consts.inc:339`) | **SAME position** (Pascal minor[3:0] + major[7:4] = dw18[7:0], as Volta's 0x22); **value differs: Pascal 0x17 (minor=7, major=1)** |
| QMD_MAJOR_VERSION | MW(583:580) | dw18[7:4] | (major=2 occupies dw18[7:4] within `0x22`) | **SAME position; value differs (1 vs 2)** |
| CTA_THREAD_DIMENSION0/1/2 | MW(607:592)/(623:608)/(639:624) | dw18[31:16] / dw19[15:0] / dw19[31:16] | block_x dw18[31:16], block_yz dw19 | SAME |
| CONSTANT_BUFFER_VALID(i) | MW(640+i) | dw20[i] | cb_valid dw20 | SAME |
| L1_CONFIGURATION | MW(671:669) | dw20[31:29] | (Volta: none — SMEM_CFG instead) | **Pascal-only carveout knob** |
| SM_DISABLE_MASK_LOWER/UPPER | MW(703:672)/(735:704) | dw21 / dw22 | — | n/a |
| RELEASE0_ADDRESS_LOWER/UPPER | MW(767:736)/(775:768) | dw23 / dw24[7:0] | `QMD_REL0_ADDR_LO_OFF` dw23 / `QMD_REL0_ADDR_HI_OFF` dw24[7:0] (`nvrm_consts.inc:334-335`) | SAME |
| RELEASE0_STRUCTURE_SIZE | MW(799) | dw24[31] | `QMD_REL0_STRUCT_1W/4W` (`nvrm_consts.inc:337-338`) | SAME |
| RELEASE0_PAYLOAD | MW(831:800) | dw25[31:0] | `QMD_REL0_PAYLOAD_OFF` dw25 (`nvrm_consts.inc:336`) | SAME |
| RELEASE1_* | MW(863:832)-(927:896) | dw26-28 | (repo unused) | n/a |
| CONSTANT_BUFFER_ADDR_LOWER(i)/UPPER(i) | MW(959+64i:928+64i)/(967+64i:960+64i) | i=0: dw29 / dw30[7:0] | repo CB0 = dw32/33 | **DIFF dw** |
| CONSTANT_BUFFER_INVALIDATE(0) | MW(974) | dw30[14] | — | n/a |
| CONSTANT_BUFFER_SIZE(0) | MW(991:975) | dw30[31:15] | — | n/a (CB slots i=0..7, stride 64 bits) |
| SHADER_LOCAL_MEMORY_LOW_SIZE | MW(1463:1440) | dw45[23:0] | (Volta: dw29 area per b3) | **DIFF dw** |
| BARRIER_COUNT | MW(1471:1467) | dw45[31:27] | — | n/a |
| SHADER_LOCAL_MEMORY_HIGH_SIZE | MW(1495:1472) | dw46[23:0] | — | n/a |
| REGISTER_COUNT | MW(1503:1496) | dw46[31:24] | (Volta: dw30 per b3) | **DIFF dw** |
| SHADER_LOCAL_MEMORY_CRS_SIZE | MW(1527:1504) | dw47[23:0] | — | n/a |
| SASS_VERSION | MW(1535:1528) | dw47[31:24] | `QMD_SASS_SM70 0x70` dw31[31:24] (`nvrm_consts.inc:340`) | **DIFF dw; SM61 value 0x61 by pattern — VERIFY on hardware** |
| QMD_SPARE_E..N | MW(1695:1664)-(1983:1952) | dw52-61 | — | n/a |
| DEBUG_ID_UPPER/LOWER | MW(2015:1984)/(2047:2016) | dw62/dw63 | — | n/a |

OPEN for Task 2 (do not guess): **PROGRAM_OFFSET semantics.** V01_07 has no
64-bit PROGRAM_ADDRESS; only dw8 32-bit offset plus CIRCULAR_QUEUE_ADDR/
ENTRY_SIZE fields (dw9/dw10). The mechanism by which standalone dispatch
(locates SASS the engine DMA'd itself) resolves program address must be
determined in Task 2 — candidate: CIRCULAR_QUEUE_ADDR = SASS buffer base and
PROGRAM_OFFSET = offset within it; hardware-verify on the P40.

## §3 SASS encodings — SM61 vs SM70 (empirical)

Format facts (from cubin inspection, `/tmp/opencode/sass61/matrix.txt`):
- **SM61: 64-bit instruction words at 8-byte stride + SPARSE 64-bit control
  words.** A control word is emitted (as its own 8-byte slot) immediately
  before the instruction(s) it controls; instructions without an overriding
  control use the default. Dual-issue pairs are shown `{ A ; B }` sharing one
  control. Size evidence: `fp32_sm_61_text.bin` = 384 B vs
  `fp32_sm_70_text.bin` = 640 B (40 slots × 16 B); 384/8 = 48 words ≈ 40
  insns + 8 ctrl.
- **SM70: fixed 128-bit slots** (insn@A, ctrl@A+8) — the repo's existing
  `sass_sm70.inc` model.
- SM61 long-latency waits use `DEPBAR.LE SB5, 0x1` = `0xf0f0000034170000`
  (Volta-style scoreboard/`BSYNC` machinery absent).
- Sample SM61 ctrl words (full decode = Task 3): `0x001c4400fe0007f6`,
  `0x001ffc00ffe007ed`, `0x001fc400fe2007f1`, `0x001ec800f62007b1`,
  `0x005c4001fe420150`, `0x081fc000fe400271`, `0x001fbc00fde007f6`.

Instruction encodings observed (SM61 insn64; every line from
`nvdisasm -b SM61 --print-instruction-encoding` over ptxas-generated stubs —
commands and stubs in `/tmp/opencode/sass61/`, full dump `matrix.txt`):

FP32 (stub `fp32.ptx`):
- FFMA `0x3282014000070000`; FADD `0x3858003f80070004`; FSUB → FADD with
  negated imm `0x3958003f80070005`; FMUL `0x3868004b80090000`
- FMNMX max `0x386007bf80070007` / min `0x386003bf80070008` (operand order
  selects max/min)
- FSETP.GT.AND `0x36b403bf80070007`; FSETP.GEU.AND `0x36be03808007008f`
- SEL (f32) `0x4ca0000800070009` (c[0x2][0x0] operand form)
- MUFU.RSQ `0x508000000057000b`; MUFU.RCP `0x508000000047000c`;
  MUFU.LG2 `0x508000000037000f`; MUFU.EX2 `0x5080000000270d0d` — **requires
  RRO.EX2 prefix `0x5c9000800007000d`**; MUFU.SQRT `0x5080000000870010`
- PTX note: `rsq.approx.f32` does NOT exist — use `rsqrt.approx.f32`
  (ptxas error otherwise).

INT/ALU (stubs `int_alu.ptx`, `alu2.ptx`):
- IADD `0x5c1000000197040a`; ISUB → IADD -Rb `0x5c1100000197040b`
- IADD32I Rd.CC, Ra, imm `0x1c10000000f70404`; IADD3 `0x5cc0028000470604`;
  IADD.X `0x4c1008000517ff05`; IADD3.RS `0x5cc0002001570215`
- IMAD → **XMAD family** (no plain IMAD mnemonic): XMAD lo `0x5b007f800197040e`;
  XMAD.CHI (mad.hi) `0x5b28070001970402`; XMAD R4.H1,R25.H1 `0x5b207f8801970400`;
  XMAD.U16.S16 `0x5b027f8801970416`; XMAD.S16.S16.CSFU `0x5b2f09080197041b`;
  XMAD.S16.U16.CHI `0x5b2907000197041a`; XMAD.MRG `0x5b007fa801970411`
- 64-bit mul (`mul.wide.u32`) = MULTI-INSTRUCTION on Pascal:
  XMAD.PSL.CBCC + XMAD.MRG + IADD3.RS + IADD.X sequence
  (`0x5b30071801170414`, `0x4f107f800027000a`, `0x5b30049800a70000`,
  `0x4c1008000517ff05`) — vs SM70 single IMAD.WIDE (`0x...7225`)
- SHL `0x5c48000001970406` (imm form `0x3848000000270006`); SHR.U32
  `0x5c28000001970407`; SHR signed `0x5c29000001970408` (SM70: SHF.L.U32 /
  SHF.R.U32.HI `0x...7219`)
- LOP.AND `0x5c47000001970409`; LOP.OR `0x5c4702000197040c`; LOP.XOR
  `0x5c4704000197040d` — **2-input LOP only, NO LOP3 on SM61** (SM70:
  LOP3.LUT `0x...7212`; repo LOP3 macros `sass_sm70.inc` need LOP decomposition)
- PRMT `0x5bc00c800127041c`
- ISETP.GE.U32.AND `0x5b6c038001970417`; ISETP.GE.AND s32 `0x5b6d038001970407`;
  ISETP.NE.AND `0x5b6b03800197041f`; SEL `0x5ca005000197041d` (!P form
  `0x5ca005800197040f`); SEL imm `0x38a004800017ff11`
- POPC `0x5c08000000470010`; I2F.F32.S32 `0x5cb8000000472a05`;
  F2I.S32.F32.TRUNC `0x5cb0018000571a17`; F2F.F16.F32 `0x5ca8000000570900`;
  F2F.F32.F16.RZ `0x5ca8018000070618`
- DP4A: **IDP.4A.U8.S8 = `0x53f8890001970419`** (stub `alu2.ptx`; SM70
  `0x...7226`) — DP4A IS available on SM61 (nvdisasm names it IDP.4A)
- MOV: reg-reg `0x5c980780008700xx`; MOV Rd, c[0x0][off] `0x4c98078000870001`
  (param `c[0x0][0x140+]`); **MOV32I Rd, imm32 = `0x0100000002b7f000`**
  (SM61-new form; SM70 uses IMAD.MOV.U32 `0x...7424`)

FP16 (stub `f16x2.ptx`):
- HADD2 `0x7a01003c0f070500` / `0x5d11000020470504`; HMUL2
  `0x7801003c0f070505` — SM61 HAS HADD2/HMUL2. HFMA2 not observed (ptxas
  folded it in the stub; not needed by the 46 implementable kernels).

Special registers (stub `ctrl.ptx`, `v4.ptx`, `v6.ptx`; SM70 SR defines at
`00-engine/kernels/sm70/dense/sass_sm70.inc:63-70` use the SAME numbering):
- S2R SR_TID.X `0xf0c8000002170000` (also `...02170006` predicated);
  SR_CTAID.X `0xf0c8000002570005`; SR_LANEID `0xf0c8000000070000` (works on
  sm_61)
- **SR_NTID.X not observed: ptxas lowers `%ntid.x` to a constant-bank load
  `c[0x0][0x8]`** (e.g. `XMAD R9, R0, c[0x0][0x8], RZ`). Kernels only use
  TID_X/CTAID_X/LANEID (grep: `q4k/kernels_q4k_dp4a_sm70.asm:54-56,124-125,
  188,391-392,463-464`) — no NTID dependency in the 46 kernels.

Shuffle (stub `ctrl.ptx`): SHFL.BFLY PT `0xef17007cf0170600`; SHFL.IDX
`0xef17007c20070604`; SHFL.UP `0xef17007c70470605` (SM70 placeholder
`@!PT SHFL.IDX` = `0x000000fffffff389`). PTX form: `shfl.sync.mode.b32 d, a,
b, c, membermask` (5-operand) compiles for sm_61.

Memory (stubs `mem.ptx`, `mem2.ptx`, `v4.ptx`):
- LDG.E `0xeed4200000070619` (imm offset folded into addr); LDG.E.U8
  `0xeed0200000070200`; LDG.E.U16 `0xeed2200000070208`; LDG.E.U.128
  `0xeed7200000070204`; LDG.E.cs (streaming) observed via `mem2`
- STG.E `0xeedc200000070204`; STG.E.U8 `0xeed8...`; STG.E.U16 `0xeeda...`;
  STG.E.64 `0xeedd...`; STG.E.128 `0xeede...`
- STS `0xef5c00000007ff08`; STS.128 `0xef5e00000007ff08`; LDS.U.32
  `0xef4c100000070600`; **LDS.U.128 `0xef4e100000070504`** (stub `v5.ptx`)
- SM70 comparisons: LDG.E.SYS `0x...7381`, STG.E.SYS `0x...7386`, STS
  `0x...7388`
- **No PTX-level L2 evict-first on SM61:** `.L2::evict_first` /
  `.L1::evict_first` require PTX ISA 7.4+/sm_70+ (ptxas error: "Modifier
  '.evict_first' on 'ld' requires PTX ISA .version 7.4 or later"). Nearest
  legacy hint = `ld.global.cs`. The sm70 pack's EF loads have NO sm61 PTX
  equivalent — Task 3 must decide (cs hint or plain LDG).
- PTX syntax lessons: shared-array register indexing `[sbuf+%r3]` is a parse
  error — use `mov.u64 %rd, sbuf` + `mul.wide.u32` + `add.u64` then
  `[rd4]`; `mul.wide.u32` takes 3 operands (use `mad.wide` for the 4-op form).

Control (stub `ctrl.ptx`): BAR.SYNC 0x0 `0xf0a81b8000070000`; MEMBAR.CTA
`0xef98000000070000`; BRA self `0xe2400fffff87000f`; BRA target
`0xe2400fffff07000f`; EXIT `0xe30000000007000f`; NOP `0x50b0000000070f00`;
VOTE.ANY `0x50d90380000700ff` (`0x50d92500000700ff` with !P input);
DEPBAR.LE `0xf0f0000034170000`.

## §4 Kernel inventory — every k_* extern in `sm70/dense/gpu_model.asm:13-85`

Counts: **61 unique k_* externs** (verified against the extern list; the brief
estimated ~52 real + 9 stubs + 2 aliases = ~63 — the inventory wins: actual
50 real + 9 stubs + 2 aliases = 61; the brief's "52" evidently counted the 2
alias names as real). Classification basis: body scan of the defining source
(comment-stripped, substring HMMA/IMMA/IDP|DP4A) — script output preserved in
b4 research (`/tmp/opencode/kexterns2.txt` = extern list).

- stubs = EXIT-only in the sm70 pack (`kernels_prefill_sm70.asm:98-107`)
- aliases `k_gemm_q4_k_hmma_sm86` / `k_gemm_q6_k_hmma_sm86` = fall-through
  labels onto the real 64x128 HMMA bodies (`q4k/kernels_q4k_prefill_sm70.asm:488,659`)
- `k_matvec_128` / `k_swiglu_128` defined in shared `../../sm86/dense/matvec_128.inc:90,92`
  (sm70 Makefile:6 `BASE := ../../sm86/dense`) — scalar (IMAD/PRMT/F16↔F32/I2F)
- SM61 disposition: scalar+DP4A → implement-SIMT (46); HMMA (no SM61 tensor
  cores) → EXIT-only stub, DP4A fallback needed from Tasks 3/4; existing
  stubs → EXIT-only stub.

| # | kernel | class | SM61 disposition | defining file |
|---|---|---|---|---|
| 1 | k_argmax_p1 | scalar | implement-SIMT | kernels_sm70.asm |
| 2 | k_argmax_p2 | scalar | implement-SIMT | kernels_sm70.asm |
| 3 | k_causal_gqa_batch | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 4 | k_causal_gqa_batch_f16 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 5 | k_causal_gqa_batch_f16_outf16 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 6 | k_causal_gqa_batch_outf16 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 7 | k_causal_gqa_hmma_batch | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 8 | k_causal_gqa_hmma_batch_f16 | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 9 | k_causal_gqa_hmma_batch_f16_outf16 | HMMA | EXIT-only stub (DP4A fallback T3/T4) | q4k/kernels_gqa_hmma_sm70.asm |
| 10 | k_causal_gqa_hmma_batch_outf16 | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 11 | k_copy_last_x | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 12 | k_embed_batch | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 13 | k_embed_batch_q4_k | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 14 | k_embed_batch_q6_k | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 15 | k_embed_dequant | scalar | implement-SIMT | kernels_sm70.asm |
| 16 | k_embed_q4_k | scalar | implement-SIMT | q4k/kernels_q4k_sm70.asm |
| 17 | k_embed_q6_k | scalar | implement-SIMT | q4k/kernels_q4k_sm70.asm |
| 18 | k_fused_qk_rope_gqa | scalar | implement-SIMT | kernels_sm70.asm |
| 19 | k_fused_qk_rope_gqa_bias | scalar | implement-SIMT | kernels_sm70.asm |
| 20 | k_fused_qk_rope_gqa_bias_f16 | scalar | implement-SIMT | kernels_sm70.asm |
| 21 | k_fused_qk_rope_gqa_f16 | scalar | implement-SIMT | kernels_sm70.asm |
| 22 | k_gemm_imma_16x16_sk4_q8_0 | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 23 | k_gemm_imma_64x128_q8_0 | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 24 | k_gemm_imma_q8_0 | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 25 | k_gemm_q4_k_hmma_64x128 | HMMA | EXIT-only stub (DP4A fallback T3/T4) | q4k/kernels_q4k_prefill_sm70.asm:488 |
| 26 | k_gemm_q4_k_hmma_sm86 | alias→HMMA | EXIT-only stub (= #25 body) | q4k/kernels_q4k_prefill_sm70.asm:488 |
| 27 | k_gemm_q6_k_hmma_64x128 | HMMA | EXIT-only stub (DP4A fallback T3/T4) | q4k/kernels_q4k_prefill_sm70.asm:659 |
| 28 | k_gemm_q6_k_hmma_sm86 | alias→HMMA | EXIT-only stub (= #27 body) | q4k/kernels_q4k_prefill_sm70.asm:659 |
| 29 | k_gemm_q8_0_hmma_sm70 | HMMA | EXIT-only stub (DP4A fallback T3/T4) | q4k/kernels_q4k_prefill_sm70.asm |
| 30 | k_matvec_128 | scalar | implement-SIMT | ../../sm86/dense/matvec_128.inc:90 |
| 31 | k_matvec_q4_k | scalar | implement-SIMT | q4k/kernels_q4k_sm70.asm |
| 32 | k_matvec_q4_k_4w | scalar | implement-SIMT | q4k/kernels_q4k_sm70.asm |
| 33 | k_matvec_q4_k_q8_1 | DP4A | implement-SIMT | q4k/kernels_q4k_dp4a_sm70.asm |
| 34 | k_matvec_q4_k_q8_1_4w | DP4A | implement-SIMT | q4k/kernels_q4k_dp4a_sm70.asm |
| 35 | k_matvec_q6_k | scalar | implement-SIMT | q4k/kernels_q4k_sm70.asm |
| 36 | k_matvec_q6_k_4w | scalar | implement-SIMT | q4k/kernels_q4k_sm70.asm |
| 37 | k_matvec_q6_k_q8_1 | DP4A | implement-SIMT | q4k/kernels_q4k_dp4a_sm70.asm |
| 38 | k_matvec_q6_k_q8_1_4w | DP4A | implement-SIMT | q4k/kernels_q4k_dp4a_sm70.asm |
| 39 | k_matvec_q8_0 | scalar | implement-SIMT | kernels_sm70.asm |
| 40 | k_matvec_q8_0_4w | scalar | implement-SIMT | kernels_sm70.asm |
| 41 | k_matvec_swiglu_q4_k | scalar | implement-SIMT | q4k/kernels_q4k_sm70.asm |
| 42 | k_matvec_swiglu_q4_k_q8_1 | DP4A | implement-SIMT | q4k/kernels_q4k_dp4a_sm70.asm |
| 43 | k_matvec_swiglu_q8_0 | scalar | implement-SIMT | kernels_sm70.asm |
| 44 | k_qk_norm_rope_kv_batch | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 45 | k_qk_norm_rope_kv_batch_bias | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 46 | k_qk_norm_rope_kv_batch_bias_f16 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 47 | k_qk_norm_rope_kv_batch_f16 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 48 | k_quant_q8_1_vec | scalar | implement-SIMT | q4k/kernels_q4k_dp4a_sm70.asm |
| 49 | k_quant_q8_batch | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 50 | k_rmsnorm | scalar | implement-SIMT | kernels_sm70.asm |
| 51 | k_rmsnorm_batch_outf16 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 52 | k_rmsnorm_matvec_q8_0 | scalar | implement-SIMT | kernels_sm70.asm |
| 53 | k_rmsnorm_matvec_swiglu_q8_0 | scalar | implement-SIMT | kernels_sm70.asm |
| 54 | k_rmsnorm_q8_1 | DP4A | implement-SIMT | q4k/kernels_q4k_dp4a_sm70.asm |
| 55 | k_rmsnorm_quant_q8_batch | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 56 | k_sample_candidates | scalar | implement-SIMT | kernels_sample_sm70.inc |
| 57 | k_swiglu_128 | scalar | implement-SIMT | ../../sm86/dense/matvec_128.inc:92 |
| 58 | k_swiglu_batch_f32 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 59 | k_swiglu_batch_outf16 | scalar | implement-SIMT | kernels_prefill_sm70.asm |
| 60 | k_swiglu_quant_q8_batch | stub | EXIT-only stub | kernels_prefill_sm70.asm:98-107 |
| 61 | k_swiglu_vec | scalar | implement-SIMT | kernels_sm70.asm |

Tally: implement-SIMT 46 (40 scalar + 6 DP4A) · EXIT-only stub 15 (9 existing
stubs + 4 HMMA + 2 aliases) · total 61.

## §5 Toolchain decision + Step-6 oracle

**Decision: pack-local NASM macros (`sm61/dense/sass_sm61.inc`) emitting raw
SM61 word streams (64-bit insn + sparse 64-bit ctrl), validated 1:1 against
`nvdisasm -b SM61` — the sm70-pack pattern, not kepler.py, not isa.py.**

Evidence:
- SM61 words are 64-bit (§3) — same width as Kepler, so the brief's default
  expectation (64-bit → kepler.py path) is half-right on width.
- But kepler.py's layout model does NOT fit: Kepler packs code as dense
  64-byte groups = 1 control word + 7 instructions with one schedule byte per
  instruction (`00-engine/tools/sass-toolchain/kepler.py:23-24`,
  `GROUP=7`, `CONTROL_TAG=0b000010<<58`). SM61 control is SPARSE — emitted
  only before insns/groups needing non-default scheduling (§3; `matrix.txt`)
  — and SM61 opcodes/fields differ from SM37 throughout (§3 XMAD/LOP/IADD
  families vs kepler.py's SM37 forms). Extending kepler.py = rewriting its
  core grouping model; rejected.
- isa.py covers 128-bit SM70/86/89 only (`ALL_ARCHES = ("SM70","SM86","SM89")`,
  `00-engine/tools/sass-toolchain/isa.py`) — wrong word width for SM61;
  rejected as-is. (If `verify-sass --arch SM61` is later wanted, an SM61 form
  set would be a new addition, not an extension of existing ones.)
- Precedent: the sm70 pack already does exactly this — "all 128-bit Volta SM70
  SASS instructions are directly encoded by NASM macros and verified 1:1
  against CUDA 12.9.2 nvdisasm" (`sm70/dense/sass_sm70.inc` header comment) —
  and `sm37/` proves 64-bit packs work in this repo. SM61 = same approach with
  `[insn64][ctrl64?]` emission and the §3 encodings.
- Verification path proven: `nvdisasm -b SM61 --print-instruction-encoding`
  over the extracted raw `.text` works on this machine's CUDA 12.0 (oracle
  below). Caveat for Tasks 2-4: `-b` requires a RAW binary — extract the
  `.text*` section from the cubin first (`/tmp/opencode/sass61/disasm.py`).

**Step-6 oracle (exact commands, reuse verbatim):**

```sh
mkdir -p /tmp/opencode/sm61-oracle-final && cd /tmp/opencode/sm61-oracle-final
cat > oracle.ptx <<'EOF'
.version 6.5
.target sm_61
.address_size 64
.visible .entry k_oracle(.param .u64 p0)
{
    .reg .u64 %rd<2>;
    .reg .u32 %r<3>;
    ld.param.u64 %rd1, [p0];
    mov.u32 %r1, 42;
    add.u32 %r2, %r1, 1;
    st.global.u32 [%rd1], %r2;
    ret;
}
EOF
ptxas -arch=sm_61 oracle.ptx -o oracle.cubin          # → PTXAS_OK
cp /tmp/opencode/sass61/disasm.py .
python3 disasm.py oracle.cubin SM61                    # → nvdisasm -b SM61 raw dump
```

Observed output (round trip works):

```
	.headerflags	@"EF_CUDA_SM61 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM61)"
                                                            /* 0x001fc400fe2007f6 */
        /*0008*/                   MOV R1, c[0x0][0x20] ;   /* 0x4c98078000870001 */
        /*0010*/                   MOV32I R0, 0x2b ;        /* 0x0100000002b7f000 */
        /*0018*/                   MOV R2, c[0x0][0x140] ;  /* 0x4c98078005070002 */
                                                            /* 0x001fbc00fe2007f2 */
        /*0028*/                   MOV R3, c[0x0][0x144] ;  /* 0x4c98078005170003 */
        /*0030*/                   STG.E [R2], R0 ;         /* 0xeedc200000070200 */
        ...
        /*0058*/                   EXIT ;                   /* 0xe30000000007000f */
```

(ptxas constant-folded `42+1` into `MOV32I R0, 0x2b` — expected; the oracle
validates the ptxas→cubin→raw→nvdisasm round trip, which is what Tasks 2-4
reuse.)

Notes for later tasks:
- ptxas DCE defeats unobservable bodies: stubs must `st.global` results
  (pattern proven across all §3 stubs).
- `.version 6.5` + `.target sm_61` is the accepted stub combo (CUDA 12.0);
  `.version 8.0` also assembles for sm_61 but 6.5 is what the matrix used.
- PTX ISA limits hit on sm_61: no `.L1/L2::evict_first` (needs 7.4/sm_70),
  no LOP3, no HMMA/IMMA, no IMAD.WIDE single-insn, no SHF (use SHL/SHR),
  `rsq.approx` → `rsqrt.approx`.