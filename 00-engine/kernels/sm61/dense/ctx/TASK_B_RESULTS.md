# Task B 硬體驗證結果 — 候選 1、2（GPU0 only）

> 日期：2026-12-26。只做候選 1、2，未做候選 3、4、5。
> GPU0 gate：`nvidia-smi` index 0 free = 22454 MiB（≥10 GB ✓）；GPU1 未碰。
> 備份：`/tmp/opencode/nvrm.asm.taskB.bak`、`/tmp/opencode/nvrm_consts.inc.taskB.bak`。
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

## 結論

- 候選 1、2 皆未消除 Xid 13、未讓 dispatch 通過；已回滾到 HEAD。
- 回滾後 `make audit` 通過（exit 0，`PROVENANCE OK` 51/51）。
- 候選 3、4、5 未嘗試（依指示）。
