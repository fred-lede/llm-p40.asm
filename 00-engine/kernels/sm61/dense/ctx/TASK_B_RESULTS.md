# Task B 硬體驗證結果 — 候選 1、2、3、4、5（GPU0 only）

> 日期：2026-12-26。候選 1–4 於先前 session 完成；候選 5 於本 session 完成。
> GPU0 gate：`nvidia-smi` index 0 free = 22454 MiB（≥10 GB ✓）；GPU1 未碰。
> 備份：`/tmp/opencode/nvrm.asm.taskB.bak`、`/tmp/opencode/nvrm_consts.inc.taskB.bak`；
> 候選 3 備份：`/tmp/opencode/nvrm.asm.taskB3.bak`、`/tmp/opencode/nvrm_consts.inc.taskB3.bak`；
> 候選 4 備份：`/tmp/opencode/nvrm.asm.taskB4.bak`、`/tmp/opencode/nvrm_consts.inc.taskB4.bak`。
> 判定：`journalctl -k` 為 Xid 唯一真相；成功需無 Xid 13 且 `make test-hello` dispatch 通過。

## Baseline（未改動）

- `make test-hello`：`gpu_init ok`，但 `launching k_smoke...` 後
  `[ERR] GPU wait timeout (3s)!` / `TIMEOUT, sem=0x0000000000000000`，exit 99。
- `make audit`：通過（exit 0），`PROVENANCE OK`（51/51 byte-exact）。

## 候選 1：per-channel `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE` (0xa06f0103)

- 檢查：`nvrm_consts.inc:90` 已定義 `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE 0xa06f0103`，
  `nvrm.asm` 零呼叫（已確認）。
- 嘗試：在 Step 12 group schedule（`NVA06C_CTRL_CMD_GPFIFO_SCHEDULE`）之後、
  Step 13 之前，對 compute channel（`GPU_HCH_COMP`）呼叫
  `rm_control(esi=0xa06f0103, ecx=CTRL_SCHED_ACTUAL_SIZE, params dword 1)`，
  status 不檢查（沿用 per-channel BIND 模式）。
- 結果：**失敗**。`make test-hello` 仍 `GPU wait timeout (3s)!` / exit 99；
  `journalctl -k` 仍有 Xid 13（16:18:44，`Class 0x1011 Subchannel 0x1 Mismatch` /
  `channel 0x00000020, Class 0000c197`）。
- 處置：立即 `git checkout` 回滾 `nvrm.asm`。

## 候選 2：copy channel 寫入 `NVCHAN_ENGINETYPE = ENGINE_TYPE_GRAPHICS`

- 檢查：copy channel 刻意不寫（原 `nvrm.asm:1470` 註解：
  `NO NVCHAN_ENGINETYPE write — sm70-proven: leave 0`）。
- 嘗試：補上 `mov dword [rdx + NVCHAN_ENGINETYPE], ENGINE_TYPE_GRAPHICS`
  （與 compute channel 對齊）。
- 結果：**失敗**。`make test-hello` 仍 `GPU wait timeout (3s)!` / exit 99；
  `journalctl -k` 仍有 Xid 13（16:18:57，同 Class 0x1011 / channel 0x20 / 0xc197）。
- 處置：立即 `git checkout` 回滾 `nvrm.asm` / `nvrm_consts.inc` 到 HEAD。

## 候選 3：376 B layout fallback（368 B → 376 B）

- 檢查：`nvrm_consts.inc` 原 `NVCHAN_SIZE 368`（`HUSERD_MEM@32`、
  `USERD_OFF@64`、`ENGINETYPE@128`）；sm86 `alloc_gpfifo_channel`
  （`sm86/nvrm.asm:1063-1145`）在 368 B 失敗且錯誤為
  `NV_ERR_INVALID_ARGUMENT`（0x1f）/ `NV_ERR_INVALID_PARAM_STRUCT`
  （0x20）時 fallback 376 B（`HUSERD_MEM@36`、`USERD_OFF@72`、
  `ENGINETYPE@136`）。
- 嘗試（僅 1 次）：新增 `alloc_gpfifo_channel` helper（368 B 先試，
  錯誤 0x1f/0x20 時改用 376 B 重試，`GPU_CHAN_LAYOUT` 記錄 1/2），
  compute / copy 兩處 channel 建立改呼叫 helper；`nvrm_consts.inc`
  新增 `NVCHAN_376_*` 與 `NV_ERR_*` 常數。
- 結果：**失敗**。`make test-hello` 仍 `gpu_init ok` 後
  `[ERR] GPU wait timeout (3s)!` / `TIMEOUT, sem=0x0000000000000000`，
  exit 99；`journalctl -k` 仍有 Xid 13（16:23:23，`Class 0x1011
  Subchannel 0x1 Mismatch` / `channel 0x00000020, Class 0000c197`）。
- 處置：立即 `git checkout` 回滾 `nvrm.asm` / `nvrm_consts.inc` 到 HEAD；
  回滾後 `make audit` 通過（exit 0，`PROVENANCE OK` 51/51）。

## 候選 4：Non-NULL `NV_GR_ALLOCATION_PARAMETERS` 附加 `0xC1C0`

- 檢查：`nvrm.asm` 0xC1C0 附加原傳 `edx=0, ecx=0`（NULL/0）；本機驅動頭檔
  （`/usr/src/nvidia-580.196.07`）與 sm86 參考均無 `NV_GR_ALLOCATION_PARAMETERS`
  結構定義。假設（記錄）：依 README 記載 libcuda 傳 all-zero 16-byte blob，
  寫入最小合法結構：專用 `g_gr_alloc_params` 16 B 全零，`paramsSize=16`。
- 嘗試（僅 1 次）：`nvrm_consts.inc` 新增 `NVGRALLOC_SIZE 16`；`nvrm.asm` 0xC1C0
  附加前 `zero_mem` 清零 16 B 並傳入其指標（保留 channel handle 跨 `zero_mem`）。
- 結果：**失敗**。`make test-hello` 仍 `gpu_init ok` 後
  `[ERR] GPU wait timeout (3s)!` / `TIMEOUT, sem=0x0000000000000000`，exit 99；
  `journalctl -k` 新增 Xid 13（16:35:39，`Class 0x1011 Subchannel 0x1 Mismatch` /
  `channel 0x00000020, Class 0000c197`；Xid 行數 349 → 353）。
- 處置：立即 `git checkout` 回滾 `nvrm.asm` / `nvrm_consts.inc` 到 HEAD
  （0xC1C0 恢復 `edx=0, ecx=0`，`NVGRALLOC_SIZE` / `g_gr_alloc_params` 已移除）；
  回滾後 `make audit` 通過（exit 0，`PROVENANCE OK` 51/51）。

## 候選 5：`NVCHAN_FLAGS@20` / `NVCHAN_HVASPACE@28` 寫入

- 檢查：兩 channel 皆留零（compute：原 `nvrm.asm:1342-1345` 只寫
  `HCTXSHARE`/`USERD_OFF`/`ENGINETYPE`；copy：原 `nvrm.asm:1467-1469` 同
  樣只寫 `HCTXSHARE`/`USERD_OFF`）。全 repo grep `NVCHAN_FLAGS` /
  `NVCHAN_HVASPACE` 僅命中 consts 定義與 RM_CTRL_ANALYSIS.md，無任何
  寫入；sm86 `nvrm.asm` / `nvrm_consts.inc` 亦無寫入（同樣只寫
  `HCTXSHARE`），無頭檔定義可查。
- 假設（明確標註）：`NVCHAN_FLAGS@20` = `1`（最小假設）；`NVCHAN_HVASPACE@28`
  = `[rbx + GPU_HVASPACE]`（Step 8 已建立的 handle，與 `NVCTXSHARE_HVASPACE`
  寫入同一 handle）。
- 嘗試（僅 1 次）：compute 與 copy 兩處 channel alloc 皆補上上述兩行。
  備份：`/tmp/opencode/nvrm.asm.taskB5.bak`、
  `/tmp/opencode/nvrm_consts.inc.taskB5.bak`（md5 與 HEAD 一致）。
- 結果：**失敗**。`make test-hello` 未到 dispatch：
  `gpu_init failed, err=23 rmStatus=0x0000000000000056`（compute channel
  `rm_alloc` 失敗，`NV_ERR_NOT_SUPPORTED`），make exit 1。`journalctl -k`
  Xid 行數 353 → 353（無新增 Xid 13，但 `gpu_init` 失敗即判定失敗）。
- 處置：立即 `git checkout` 回滾 `nvrm.asm` / `nvrm_consts.inc` 到 HEAD
  （md5 驗證與備份一致）；回滾後 `make audit` 通過（exit 0，
  `PROVENANCE OK` 51/51）。

## 結論

- 候選 1、2、3、4、5 皆未消除 Xid 13、未讓 dispatch 通過；已回滾到 HEAD。
- 回滾後 `make audit` 通過（exit 0，`PROVENANCE OK` 51/51）。
