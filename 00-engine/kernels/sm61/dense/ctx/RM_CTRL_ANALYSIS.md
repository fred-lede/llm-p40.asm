# RM CTRL / ALLOC 靜態分析 — 未用機制盤點（Task A）

> 狀態：Task A（靜態分析 only）。不跑硬體、不跑 `make test-hello`、不碰 GPU0/GPU1。
> 目標：找出 sm61 `gpu_init` 尚未使用的 ctrl/alloc 機制，評估能否讓 channel GR
> context 變成 `0xC1C0`（PASCAL_B compute）而非固定的 `0xC197`（PASCAL_B 3D）。
> 底線事實（既有證據）：Step 10 `rm_alloc 0xC1C0` 本身成功，但 channel ctx
> 固定 `0xC197`；SET_OBJECT payload 觸發 Xid 13；`0xC0C0` 失敗
> `NV_ERR_NOT_SUPPORTED 0x56`（`nvrm.asm:1388-1393` 註解，driver 580.196.07 /
> GP102/P40 實測）。

## 方法與證據來源

- `00-engine/kernels/sm61/dense/nvrm.asm`（`gpu_init` Steps 1–13、
  `rm_alloc`/`rm_control`/`gpu_alloc`/`gpu_map_to_cpu`）、
  `00-engine/kernels/sm61/dense/nvrm_consts.inc`。
- 參考：`00-engine/kernels/sm86/dense/nvrm.asm` +
  `00-engine/kernels/sm86/dense/nvrm_consts.inc`（已驗證的 Ampere/Ada 序列）。
- `00-engine/kernels/sm61/RESEARCH.md` §1（RM classes/channels）。
- 驅動頭檔：`/usr/src/nvidia-580.196.07` **存在**（DKMS source），但
  `grep -rn` 全樹查 `NVA06F_CTRL_CMD` / `NVA06C_CTRL_CMD` /
  `NV_CHANNEL_ALLOC_PARAMS` / `NV_GR_ALLOCATION_PARAMETERS` /
  `NV_CHANNEL_GROUP_ALLOCATION` **無任何定義命中**；只找到
  `nvidia-uvm/uvm_channel.c:2349,2397` 的 `UvmGpuChannelAllocParams` /
  `UvmGpuPagingChannelAllocParams`（UVM 內部，非 RM channel alloc）與
  `nvidia-uvm/cla06fsubch.h:27-31` 的 subchannel 定義（3D=0、compute=1、
  2D=3、copy engine=4、I2M=2）。`clc06f.h:43`（`PASCAL_CHANNEL_GPFIFO_A
  0xC06F`）、`clc0b5.h:33`（`PASCAL_DMA_COPY_A 0xC0B5`）、
  `clc1b5.h:33`（`PASCAL_DMA_COPY_B 0xC1B5`）存在。
  `/tmp/opencode/open-gpu-doc` clone 同樣查無 `ctrla06f*`/`ctrla06c*` 命中。
  **結論：本機沒有可查的 NVA06F/NVA06C ctrl 定義頭檔與
  `NV_CHANNEL_ALLOC_PARAMS` / `NV_GR_ALLOCATION_PARAMETERS` 結構定義；
  下文「已用/未用」以 asm 實際呼叫點為準，結構欄位以
  `nvrm_consts.inc` 的 offset 定義為準，推論標註為推論。**

## 1. NVA06F / NVA06C ctrl commands：已用 vs 未用

### 已用（sm61 `nvrm.asm` 實際呼叫點）

| 命令 | 值 | 呼叫點 | 備註 |
|---|---|---|---|
| `NVA06F` BIND（inline，未命名常數） | `0xa06f0104` | `nvrm.asm:1408`（compute channel）、`nvrm.asm:1512`（copy channel） | params 僅 `dword [rdx] = ENGINE_TYPE_GRAPHICS`（`nvrm.asm:1406`、`1510`），`ecx=4`。註解引 `ctrla06fgpfifo.h:96-102`（該頭檔本機不存在，見上）。status 被忽略（probe 仲裁）。 |
| `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE` | `0xa06c0101` | `nvrm.asm:1555`（Step 12，`edi = GPU_HCHGRP`，`ecx = CTRL_SCHED_ACTUAL_SIZE`（3），params `dword 1`） | 對 **channel group** 排程，非 per-channel。 |

### 已定義但未用

| 命令 | 值 | 定義 | 狀態 |
|---|---|---|---|
| `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE` | `0xa06f0103` | `nvrm_consts.inc:90` | **定義但全檔零呼叫**。sm86 `nvrm_consts.inc` 同樣只定義、不呼叫（sm86 排程也走 `0xa06c0101`）。per-channel schedule 是未用機制。 |
| `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE` | `0xa06c0101` | `nvrm_consts.inc:89` | 已用（見上）；其餘 NVA06C 命令在本機頭檔/consts 中**無任何定義**，無法盤點。 |

### 未定義 / 無法盤點

- 除 `0xa06f0104`（BIND）與 `0xa06f0103`（SCHEDULE）外，NVA06F 的其他
  ctrl 命令（若有）在 `nvrm_consts.inc` 與本機驅動頭檔中皆無定義。
- `0xa06f0104` 的編碼推論：`0xa06f` = NVA06F class、`0104` = subcommand
  4（BIND）；`0xa06f0103` = subcommand 3（SCHEDULE）。此解讀來自 consts
  命名與 asm 註解，**非頭檔驗證**。

## 2. `NV_CHANNEL_ALLOC_PARAMS`（368 B，`NVCHAN_*`）：已用 vs 未用

`nvrm_consts.inc:192-204` 定義 layout B（GP102 legacy CPU-RM，sm70-proven）：
`NVCHAN_SIZE 368`、`HOBJ_ERR@0`、`HOBJ_BUF@4`、`GPFIFO_OFF@8`、
`GPFIFO_ENT@16`、`FLAGS@20`、`HCTXSHARE@24`、`HVASPACE@28`、
`HUSERD_MEM@32`、`USERD_OFF@64`、`ENGINETYPE@128`。

### Compute channel（`nvrm.asm:1330-1350`）— 已寫入

`zero_mem` 後寫入：`HOBJ_ERR`（notifier handle）、`HOBJ_BUF`、
`HUSERD_MEM`、`GPFIFO_OFF`（`GPU_GPFIFO_VA + GPFIFO_COMP_OFF`）、
`GPFIFO_ENT`、`HCTXSHARE`、`USERD_OFF`（`GPFIFO_COMP_USERD`）、
`ENGINETYPE = ENGINE_TYPE_GRAPHICS`。其餘位元組（含 `FLAGS@20`、
`HVASPACE@28`、136..368）維持零值。

### Copy channel（`nvrm.asm:1454-1474`）— 已寫入（與 compute 有一處差異）

同上寫入 `HOBJ_ERR`/`HOBJ_BUF`/`HUSERD_MEM`/`GPFIFO_OFF`/
`GPFIFO_ENT`/`HCTXSHARE`/`USERD_OFF`，但**刻意不寫 `ENGINETYPE`**
（`nvrm.asm:1470` 註解：「NO NVCHAN_ENGINETYPE write — sm70-proven:
leave 0 (group carries engine affinity)」）。`FLAGS@20`、`HVASPACE@28`
同樣維持零值。

### 未用 / 未寫入（兩 channel 皆然）

- `NVCHAN_FLAGS@20`：從未寫入（零值）。欄位語義本機無頭檔可查。
- `NVCHAN_HVASPACE@28`：從未寫入（零值）；只寫 `HCTXSHARE@24`。
- `NVCHAN_ENGINETYPE` 在 copy channel：未寫入（見上）。
- `NVCHAN_SIZE` 之外的 376 B layout（`HUSERD_MEM@36`、`USERD_OFF@72`、
  `ENGINETYPE@136`）：sm61 **從不嘗試**；sm86 有 R595/R610 雙 layout
  偵測（`alloc_gpfifo_channel`，`sm86/nvrm.asm:1063-1145`），sm61 沒有
  等價 fallback。

## 3. `NV_GR_ALLOCATION_PARAMETERS`：已用 vs 未用

- **全 repo 無定義、無使用**：`nvrm_consts.inc`（sm61/sm86）與
  `nvrm.asm`（sm61/sm86）中 grep `NV_GR_ALLOCATION` / `GR_ALLOCATION` /
  `NV_GR` 零命中；本機驅動頭檔亦無定義。
- sm61 附加 `0xC1C0` 時傳 `edx=0, ecx=0`（`nvrm.asm:1394-1396`）——
  即 **NULL params、paramsSize 0**。`0xC0B5` 附加同樣傳 NULL/0
  （`nvrm.asm:1499-1501`）。
- `00-engine/kernels/sm61/dense/README.md`（Hardware status）記載一輪
  lead battery 曾試過「non-NULL `NV_GR_ALLOCATION_PARAMETERS` for the
  compute child」並 byte-identically fault，但該實驗不在目前
  `nvrm.asm` 序列中（目前序列仍是 NULL/0），且結構大小/欄位未記錄。
  **此項在目前程式碼中屬未用；歷史上是否已排除，README 語氣為
  「已試過仍 fault」，需 Task B 前先確認該 battery 的確切參數再決定
  是否重試。**

## 4. sm61 vs sm86 alloc 序列差異（chip-specific）

| 面 | sm61（GP102/P40） | sm86（Ampere/Ada） |
|---|---|---|
| Channel class | `PASCAL_CHANNEL_GPFIFO_A 0xC06F`（`nvrm_consts.inc:80`） | `AMPERE_CHANNEL_GPFIFO_A 0xC56F`（`sm86/nvrm_consts.inc:67`） |
| Compute class | `0xC1C0`（`PASCAL_COMPUTE_B`；`0xC0C0` 失敗 0x56） | `0xC7C0`（`AMPERE_COMPUTE_B`）/ `0xC9C0`（`ADA_COMPUTE_A`，優先嘗試） |
| Copy class | `PASCAL_DMA_COPY_A 0xC0B5` | `AMPERE_DMA_COPY_B 0xC7B5` |
| USERMODE / doorbell | 無（PBDMA 輪詢 `USERD.GPPut`；`nvrm.asm:1181-1182`） | 有 `TURING_USERMODE_A 0xc461` + BAR0 doorbell |
| Work-submit token | 無（Volta+ only） | 有 `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN` |
| `NV_CHANNEL_ALLOC_PARAMS` | 固定 368 B layout B | 先試 368 B（R595），失敗且錯誤為 `NV_ERR_INVALID_ARGUMENT`/`NV_ERR_INVALID_PARAM_STRUCT` 時 fallback 376 B（R610） |
| 排程 | `0xa06c0101` on group（Step 12） | 同 `0xa06c0101` on group（Step 12） |
| BIND | `0xa06f0104` per channel（compute + copy） | 無對應 BIND（sm86 序列無 `0xa06f0104`） |
| QMD | v01_07（0x17） | v03_00（0x30） |

共同點（非 chip-specific）：`rm_alloc`/`rm_control` 封裝、Steps 1–9
（root client、UVM init、card info、device/subdevice、memory virtual、
VASPACE、UUID、channel group、context share）、Step 12 group schedule、
`NVCHAN_*` 欄位寫入子集（除 copy `ENGINETYPE` 外相同）、
`NV_GR_ALLOCATION_PARAMETERS` 皆未用。**sm61 序列在「形狀」上已與
sm86 對齊；差異只在 chip 強制項（class ID、USERMODE、token、QMD
版本）與 sm61 額外的 BIND。**

## 5. Task B 硬體驗證候選機制（依優先序）

1. **Per-channel `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE`（`0xa06f0103`）**
   — 已定義未用。候選：在 BIND（`0xa06f0104`）之後、group schedule
   （`0xa06c0101`）之前，對 compute channel 單獨排程。sm86 從未用過，
   sm61 也未用；若 channel 需先個別啟用才會建 GR ctx，此為最直接的
   未用機制。需先確認 params 格式（目前無頭檔；可對照 group schedule
   的 `dword 1` 假設，但屬推論）。
2. **Copy channel 寫入 `NVCHAN_ENGINETYPE = ENGINE_TYPE_GRAPHICS`**
   — compute channel 已寫、copy 刻意留 0（`nvrm.asm:1470`）。候選：
   對齊兩 channel 的寫入；若 group affinity 假設錯誤，copy channel
   可能以錯誤 affinity 建 ctx。低成本、可逆。
3. **376 B layout fallback** — sm61 只用 368 B；sm86 在特定錯誤碼下
   fallback 376 B（`HUSERD_MEM@36`、`USERD_OFF@72`、
   `ENGINETYPE@136`）。候選：若 368 B alloc 成功但 ctx 仍 0xC197，
   嘗試 376 B 驗證 layout 是否影響 ctx 建構。注意 sm86 註解警告
   R580 上 376 B 會讓 `hUserdMemory[0]@32 == 0` 被靜默接受為內部
   USERD，須以錯誤碼判斷而非只看成功。
4. **`NV_GR_ALLOCATION_PARAMETERS` non-NULL 附加 `0xC1C0`** — 目前
   傳 NULL/0。README 記載歷史 battery 曾試過仍 fault，但參數細節未
   記錄；若要重試，須先從外部來源（vGPU RPC path）取得結構定義，
   不可憑空填值。優先序最低。
5. **`NVCHAN_FLAGS@20` / `NVCHAN_HVASPACE@28` 寫入** — 兩 channel
   皆留零。無頭檔可查語義，屬高不確定性；僅在 1–3 皆失敗後才值得
   探索，且需先取得欄位定義。

**不列為候選（已有負面證據）**：`0xC0C0` 附加（0x56）、SET_OBJECT
subchannel rebind（Xid 13）、USERMODE/doorbell（Pascal 無此 class）、
work-submit token（Volta+ only）、`NVCHAN_ENGINETYPE` 設為非
GRAPHICS 值（RM engine type 只有 NULL/GRAPHICS/GR1-7/COPY，compute
跑在 GR 上，見 README Hardware status）。

## 驗證

- `cd 00-engine/kernels/sm61/dense && make audit`：**通過**（exit 0）：
  `audit_sass_sm61.py` 52 real kernels / 13 EXIT-only stubs / 2 aliases
  （67 exported `k_*` symbols，0 illegal opcodes）；
  `provenance_sm61.py` **51/51** ptx streams byte-exact，`PROVENANCE OK`。
- 未跑 `make test-hello`、未碰硬體。
