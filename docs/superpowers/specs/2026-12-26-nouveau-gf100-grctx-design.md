# P40 (GP102, SM61) nouveau `gf100_grctx` 移植設計

**Status:** APPROVED（使用者 2026-12-26 拍板）
**前置文件:** `docs/superpowers/specs/2026-12-22-pascal-sm61-p40-design.md`（Linux-static only、v1 完整 pack、Qwen3-4B/8B 驗收、DP4A prefill）

## 決策（使用者拍板）

1. **取代 RM 路徑**：nouveau `gf100_grctx` 以 BAR0 MMIO 直接建立 compute context，繞開 proprietary RM 的封閉 ctxgen（現有 RM ioctl 路徑在 Pascal 上固定產生 `0xC197` 3D context，`SET_OBJECT` payload 無法重新綁定，Xid 13 每次必現）。
2. **M1 嚴格驗收**：`k_smoke` 的 `out[0..255]` 數值正確才算 PASS（不是僅 sem 信號到達）。
3. **獨立 `ctx/` 子目錄**：新程式碼放 `00-engine/kernels/sm61/dense/ctx/`，不塞進 `nvrm_ctx.asm` 單檔。

## 目標與非目標

**目標：**
- 建立 client-controlled 的 compute context（golden context image 由本專案產生並載入）。
- `k_smoke`（`out[i]=i*3+base`）在 P40 (GPU0, 04:00.0) 上數值正確 PASS。
- 保持 host 介面不變：`gpu_init` / `gpu_submit_compute` / `gpu_wait_u64` / `gpu_dma_copy` 語義不變；介面邊界畫在 `gpu_init` 內部。

**非目標：** FP16 KV、32B、MoE、TP/PP、bare-metal/UEFI、GPU1 (aa:00.0)。

## 架構

nouveau `ctxgf100.c` 機制（BAR0 MMIO，非 RM ioctl）：

| 步驟 | 動作 | 關鍵暫存器 |
|---|---|---|
| ① 電源/重置 | `FE_PWR_MODE_FORCE_ON`，等 PENDING 清除 | `0x404170` |
| ② SCC RAM init | 寫 `0x40802c=1` | `0x40802c` |
| ③ 配 context buffer | `nvkm_memory_new(INST, CB_RESERVED 0x80000 + size)` | — |
| ④ 指 context pointer | `inst+0x0210/0x0214` = context addr | instance block |
| ⑤ 讓 channel current | `0x409840` (FECS bind)、`0x409500` (channel addr)、`0x409504` (start bit)；等 `0x409800` status | FECS/FUC |
| ⑥ 產生 context | `grctx->main(chan)` 等子函數寫入 per-TPC/GPC/attrib 暫存 | — |
| ⑦ 觸發 unload | 清 `0x409b04` bit31、fake context-switch interrupt (`0x409000=0x100`)，等 `0x409b00` status | `0x409b00/04` |
| ⑧ 存結果 | 生成的 context image 存入 `gr->data` | — |

**移植點：** `gpu_init` 建完 GPFIFO channel 之後，插入 BAR0 MMIO context 建立（`ctx/` 子目錄），`gpu_submit_compute` / `gpu_wait_u64` 不動。

## 檔案佈局

```
00-engine/kernels/sm61/dense/ctx/
  ctx_init.asm      # ①~⑧ 步驟：電源、SCC、channel current、unload
  ctx_generate.asm  # golden context image 產生（main/unkn/hub/gpc/tpc/ppc/icmd/mthd/bundle/pagepool/attrib）
  ctx_consts.inc    # BAR0 GR 暫存器常數（0x404170/0x408004/0x40802c/0x409500/0x409504/0x409800/0x409840/0x409b00/0x409b04 等）
00-engine/kernels/sm61/dense/nvrm.asm      # gpu_init 插入 ctx/ 呼叫（不動 submit/wait）
00-engine/kernels/sm61/dense/nvrm_consts.inc  # 引用 ctx_consts.inc
00-engine/kernels/sm61/dense/test_hello.asm   # 不動（k_smoke 8-dword PCAS pushbuffer）
```

## 里程碑

| 里程碑 | 內容 | 驗證 |
|---|---|---|
| M0 研究 | 確認 BAR0 MMIO context 與 RM channel 是否共享硬體通道；盤點 `ctxgf100.c` 函數表 | 離線：源碼閱讀 + `make audit` |
| M1 k_smoke PASS | 實作 `ctx/` 並插入 `gpu_init` | 硬體：`make test-hello`（GPU0，`journalctl -k` 無 Xid 13，`out[0..255]` 數值正確） |
| M2 8-kernel core | decode 8 kernel 接上新 context 路徑 | `make audit` + `make test-core` + `test-hello` |
| M3 4B/8B 驗收 | 完整 pack + 端到端 Qwen3-4B/8B (Q8_0/Q4_K_M, FP32 KV) + HTTP server | 端到端生成 + `verify_gguf.py` 差分 |

## 風險

- **最高風險（M0 硬閘）：** BAR0 MMIO context 與 RM channel 是否共享同一個硬體通道。若不相通，混用會產生「RM 以為 0xC197、BAR0 以為自己建的」分裂，dispatch 仍 fault。M0 需先確認，確認不了不進 M1。
- BAR0 暫存器語義在 driver 580.196.07（Pascal 最後分支）的實際行為需硬體實測。
- `make audit`（`audit_sass_sm61.py` / `provenance_sm61.py`）為離線 gate；`journalctl -k` 為 Xid 唯一真相。
